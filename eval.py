#!/usr/bin/env python3
import os
import sys
import time
import json
import csv
import shutil
import argparse
import subprocess
from collections import defaultdict

import yaml

import torch
import torchaudio
import numpy as np
import jiwer
from torch.utils.data import Dataset, DataLoader
from transformers import (
    WhisperProcessor,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperForConditionalGeneration,
)
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import logging as hf_logging
from tqdm import tqdm

from mer import highlight_differences

hf_logging.set_verbosity_error()


# ===================== 路徑與參數設定 =====================
def resolve_default_model_path(base_model_name: str) -> str:
    default_train_dir = "./outputs/whisper-formosan"
    final_model_dir = os.path.join(default_train_dir, "final_model")
    if os.path.exists(final_model_dir):
        return final_model_dir

    if os.path.isdir(default_train_dir):
        last_ckpt = get_last_checkpoint(default_train_dir)
        if last_ckpt is not None and os.path.exists(last_ckpt):
            return last_ckpt

    return base_model_name


def _load_eval_yaml_defaults(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    defaults = {}
    if isinstance(raw.get("eval"), dict):
        defaults.update(raw["eval"])
    else:
        for k, v in raw.items():
            if not isinstance(v, dict):
                defaults[k] = v
    return defaults


def parse_args(argv=None):
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    pre_args, _ = pre_parser.parse_known_args(argv)

    parser = argparse.ArgumentParser(
        description="Multi-GPU Streaming Whisper Inference & Per-Record WER/CER/MER Evaluation on JSONL Dataset",
        parents=[pre_parser],
    )
    parser.add_argument(
        "--jsonl_file",
        "--test_file",
        dest="jsonl_file",
        type=str,
        default="./data/splits/test.jsonl",
        help="Input JSONL file path (default: ./data/splits/test.jsonl)",
    )
    parser.add_argument(
        "--output_jsonl",
        "--output_file",
        dest="output_jsonl",
        type=str,
        default=None,
        help="Output inferenced JSONL path (default: <input_dir>/<stem>_inferenced[_<lang>].jsonl)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./eval_outputs",
        help="Directory for summary CSVs and local shard files (default: ./eval_outputs)",
    )
    parser.add_argument(
        "--shard_dir",
        type=str,
        default=None,
        help="Directory for temporary per-GPU shard JSONL files (default: <output_dir>/shards)",
    )
    parser.add_argument(
        "--results_csv",
        type=str,
        default=None,
        help="Output summary evaluation CSV path (default: <output_dir>/eval_results_jsonl[_<lang>].csv)",
    )
    parser.add_argument(
        "--language_group",
        "--language_id",
        dest="language_group",
        type=str,
        default="all",
        help="Target language ID group matching the 'lang' field in JSONL (e.g. 'ami', 'ami,trv'). Set to 'all' for all languages.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Model directory or checkpoint path",
    )
    parser.add_argument(
        "--base_model_name",
        type=str,
        default="openai/whisper-large-v3-turbo",
        help="Fallback base model for processor/feature_extractor",
    )
    parser.add_argument(
        "--target_language",
        type=str,
        default="<|formosan|>",
        help="Whisper target decoding language token or code (default: '<|formosan|>')",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0,1,2,3,4,5,6,7",
        help="Comma-separated GPU IDs to use (default: '0,1,2,3,4,5,6,7')",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size per GPU for inference (default: 32)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of CPU DataLoader workers per GPU process (default: 4)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Floating point precision for model inference (default: bf16)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Max samples to infer across the dataset (default: None for all)",
    )
    parser.add_argument(
        "--include_diff",
        action="store_true",
        help="Include 'highlighted_diff' field in each output JSONL record",
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Disable resuming from existing shard files and overwrite from scratch",
    )
    parser.add_argument(
        "--keep_shards",
        action="store_true",
        help="Keep per-GPU shard files after merging into final output_jsonl",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip GPU inference and only compute overall/per-language summary CSV from an existing output_jsonl",
    )

    # Internal arguments for spawned per-GPU worker processes
    parser.add_argument("--worker_rank", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--world_size", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shard_file", type=str, default=None, help=argparse.SUPPRESS)

    if pre_args.config is not None:
        cfg_defaults = _load_eval_yaml_defaults(pre_args.config)
        valid_dests = {action.dest for action in parser._actions}
        filtered_defaults = {k: v for k, v in cfg_defaults.items() if k in valid_dests}
        parser.set_defaults(**filtered_defaults)

    parsed = parser.parse_known_args(argv)[0]

    group_slug = (
        parsed.language_group.replace(",", "_").replace(" ", "_")
        if parsed.language_group and parsed.language_group.lower() != "all"
        else "all"
    )
    suffix = f"_{group_slug}" if group_slug != "all" else ""

    if parsed.model_path is None:
        parsed.model_path = resolve_default_model_path(parsed.base_model_name)

    if parsed.output_jsonl is None:
        in_dir = os.path.dirname(os.path.abspath(parsed.jsonl_file))
        in_base = os.path.splitext(os.path.basename(parsed.jsonl_file))[0]
        default_out_dir = in_dir if os.access(in_dir, os.W_OK) else parsed.output_dir
        parsed.output_jsonl = os.path.join(default_out_dir, f"{in_base}_inferenced{suffix}.jsonl")

    if parsed.shard_dir is None:
        parsed.shard_dir = os.path.join(parsed.output_dir, "shards")

    if parsed.results_csv is None:
        parsed.results_csv = os.path.join(parsed.output_dir, f"eval_results_jsonl{suffix}.csv")

    return parsed


# ===================== 模型與 Processor 載入 =====================
def load_processor(model_path: str, base_model_name: str) -> WhisperProcessor:
    try:
        return WhisperProcessor.from_pretrained(model_path)
    except Exception:
        print(
            f"[提示] 從 {model_path} 直接載入完整 Processor 失敗，嘗試組合 checkpoint tokenizer 與 base feature_extractor..."
        )
        try:
            feature_extractor = WhisperFeatureExtractor.from_pretrained(model_path)
        except Exception:
            feature_extractor = WhisperFeatureExtractor.from_pretrained(base_model_name)
        try:
            tokenizer = WhisperTokenizer.from_pretrained(model_path)
        except Exception:
            tokenizer = WhisperTokenizer.from_pretrained(base_model_name)
        return WhisperProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)


def build_generation_kwargs(model, processor, target_language: str):
    """設定 Whisper 推論時的語言與 task 參數，支援自訂語言 token (如 <|formosan|>)。"""
    gen_kwargs = {"task": "transcribe"}
    if not target_language:
        return gen_kwargs

    lang_str = target_language.strip()
    lang_token = lang_str if lang_str.startswith("<|") else f"<|{lang_str}|>"

    if (
        hasattr(model.generation_config, "lang_to_id")
        and model.generation_config.lang_to_id
        and lang_token in model.generation_config.lang_to_id
    ):
        gen_kwargs["language"] = lang_token
    else:
        token_id = processor.tokenizer.convert_tokens_to_ids(lang_token)
        if token_id != processor.tokenizer.unk_token_id:
            if not hasattr(model.generation_config, "lang_to_id") or model.generation_config.lang_to_id is None:
                model.generation_config.lang_to_id = {}
            model.generation_config.lang_to_id[lang_token] = token_id
            gen_kwargs["language"] = lang_token
        else:
            try:
                raw_code = lang_str.strip("<|>")
                forced_decoder_ids = processor.get_decoder_prompt_ids(language=raw_code, task="transcribe")
                gen_kwargs["forced_decoder_ids"] = forced_decoder_ids
            except Exception:
                pass
    return gen_kwargs


def get_torch_dtype(dtype_str: str):
    if dtype_str == "bf16":
        return torch.bfloat16
    elif dtype_str == "fp16":
        return torch.float16
    return torch.float32


# ===================== 資料集與單筆評估指標計算 =====================
def load_Indexed_jsonl_records(
    jsonl_file: str,
    language_group: str = "all",
    max_samples: int = None,
    worker_rank: int = 0,
    world_size: int = 1,
    completed_indices: set = None,
):
    """
    載入 JSONL 資料並加上 0-based 全域 index。
    若設定 world_size > 1，僅保留 global_idx % world_size == worker_rank 的資料分片，
    並自動跳過已在 completed_indices 中的紀錄以支援斷點續傳 (Resume)。
    """
    if not os.path.exists(jsonl_file):
        raise FileNotFoundError(f"找不到 JSONL 檔案: {jsonl_file}")

    target_langs = None
    if language_group and language_group.lower() != "all":
        target_langs = {g.strip() for g in language_group.split(",") if g.strip()}

    completed_indices = completed_indices or set()
    records = []
    global_idx = 0

    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if target_langs is not None:
                lang = str(item.get("lang", "")).strip()
                if lang not in target_langs:
                    continue

            if global_idx % world_size == worker_rank and global_idx not in completed_indices:
                records.append((global_idx, item))

            global_idx += 1
            if max_samples is not None and global_idx >= max_samples:
                break

    return records, global_idx


class ShardedAudioJSONLDataset(Dataset):
    def __init__(self, indexed_records, feature_extractor, sr_target=16000):
        self.indexed_records = indexed_records
        self.feature_extractor = feature_extractor
        self.sr_target = sr_target

    def __len__(self):
        return len(self.indexed_records)

    def __getitem__(self, i):
        global_idx, record = self.indexed_records[i]
        audio_path = record.get("audio_path", "")
        try:
            if not audio_path or not os.path.exists(audio_path):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")

            speech_array, sr_orig = torchaudio.load(audio_path)
            if speech_array.ndim > 1 and speech_array.shape[0] > 1:
                speech_array = speech_array.mean(dim=0, keepdim=True)
            if sr_orig != self.sr_target:
                resampler = torchaudio.transforms.Resample(sr_orig, self.sr_target)
                speech_array = resampler(speech_array)

            speech_np = speech_array.squeeze().numpy().astype(np.float32)
            if speech_np.ndim == 0 or len(speech_np) == 0:
                raise ValueError(f"Empty audio array in file: {audio_path}")

            input_features = self.feature_extractor(
                speech_np, sampling_rate=self.sr_target, return_tensors="pt"
            ).input_features[0]
            return {
                "idx": global_idx,
                "record": record,
                "input_features": input_features,
                "error": None,
            }
        except Exception as e:
            return {
                "idx": global_idx,
                "record": record,
                "input_features": None,
                "error": str(e),
            }


def collate_fn(batch):
    return batch


def compute_utterance_metrics(ref: str, hyp: str, error_msg: str = None, include_diff: bool = False) -> dict:
    """
    計算單筆紀錄 (Utterance-level) 的錯誤率指標：
    - wer: Word Error Rate ((S + D + I) / N_ref_words)
    - cer: Character Error Rate ((S_c + D_c + I_c) / N_ref_chars)
    - mer: Match Error Rate ((S + D + I) / (S + D + I + H)), 範圍固定在 [0.0, 1.0]，極適合用於篩選高錯誤率樣本
    - substitutions, deletions, insertions, hits, ref_words, ref_chars, char_edits
    """
    ref = str(ref or "").strip()
    hyp = str(hyp or "").strip()

    if error_msg is not None:
        res = {
            "prediction": "",
            "wer": None,
            "cer": None,
            "mer": None,
            "substitutions": None,
            "deletions": None,
            "insertions": None,
            "hits": None,
            "ref_words": len(ref.split()) if ref else 0,
            "error": str(error_msg),
        }
        if include_diff:
            res["highlighted_diff"] = f"ERROR: {error_msg}"
        return res

    try:
        if not ref and not hyp:
            wer, cer, mer = 0.0, 0.0, 0.0
            substitutions, deletions, insertions, hits, ref_words = 0, 0, 0, 0, 0
            char_edits, ref_chars = 0, 0
        elif not ref:
            wer, cer, mer = 1.0, 1.0, 1.0
            substitutions, deletions = 0, 0
            insertions = len(hyp.split())
            hits, ref_words = 0, 0
            char_edits, ref_chars = len(hyp), 0
        else:
            word_out = jiwer.process_words(ref, hyp)
            wer = round(float(word_out.wer), 4)
            mer = round(float(word_out.mer), 4)
            substitutions = int(word_out.substitutions)
            deletions = int(word_out.deletions)
            insertions = int(word_out.insertions)
            hits = int(word_out.hits)
            ref_words = int(hits + substitutions + deletions)

            char_out = jiwer.process_characters(ref, hyp)
            cer = round(float(char_out.cer), 4)
            char_edits = int(char_out.substitutions + char_out.deletions + char_out.insertions)
            ref_chars = int(char_out.hits + char_out.substitutions + char_out.deletions)
    except Exception as e:
        res = {
            "prediction": hyp,
            "wer": None,
            "cer": None,
            "mer": None,
            "substitutions": None,
            "deletions": None,
            "insertions": None,
            "hits": None,
            "ref_words": len(ref.split()) if ref else 0,
            "error": f"Metric computation error: {e}",
        }
        if include_diff:
            res["highlighted_diff"] = f"ERROR: {e}"
        return res

    res = {
        "prediction": hyp,
        "wer": wer,
        "cer": cer,
        "mer": mer,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "hits": hits,
        "ref_words": ref_words,
        "char_edits": char_edits,
        "ref_chars": ref_chars,
        "error": None,
    }

    if include_diff:
        highlighted_ref, highlighted_hyp = highlight_differences(ref, hyp)
        res["highlighted_diff"] = (
            f"Ref: {highlighted_ref} | Hyp: {highlighted_hyp}"
            if (highlighted_ref != highlighted_hyp)
            else "Match"
        )

    return res


# ===================== 斷點續傳 (Resume) 與分片清理 =====================
def load_completed_indices_from_shard(
    shard_file: str,
    output_jsonl: str = None,
    rank: int = 0,
    world_size: int = 1,
) -> set:
    """
    讀取已完成的分片 JSONL (若分片不存在但最終 output_jsonl 已存在，則自動從 output_jsonl 載入對應 rank 的已完成紀錄)，
    若有因中斷產生的損毀尾行則自動修復，並回傳已完成的 index 集合。
    """
    completed = set()
    if not os.path.exists(shard_file) and output_jsonl and os.path.exists(output_jsonl) and shard_file != output_jsonl:
        seeded_lines = []
        with open(output_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    idx = int(obj["index"])
                    if obj.get("error") is None and (idx % world_size == rank):
                        completed.add(idx)
                        seeded_lines.append(stripped)
                except Exception:
                    continue
        if seeded_lines:
            if os.path.dirname(shard_file):
                os.makedirs(os.path.dirname(shard_file), exist_ok=True)
            with open(shard_file, "w", encoding="utf-8") as wf:
                for sl in seeded_lines:
                    wf.write(sl + "\n")
        return completed

    if not os.path.exists(shard_file):
        return completed

    valid_lines = []
    needs_rewrite = False
    with open(shard_file, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                if "index" in obj and obj.get("error") is None:
                    completed.add(int(obj["index"]))
                    valid_lines.append(stripped)
                else:
                    needs_rewrite = True
            except Exception:
                needs_rewrite = True

    if needs_rewrite:
        tmp_path = shard_file + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as wf:
            for vl in valid_lines:
                wf.write(vl + "\n")
        os.replace(tmp_path, shard_file)

    return completed


# ===================== 單一 GPU Worker 執行邏輯 =====================
def run_worker(args):
    rank = args.worker_rank if args.worker_rank is not None else 0
    world_size = args.world_size if args.world_size is not None else 1
    shard_file = args.shard_file or args.output_jsonl

    if args.no_resume and os.path.exists(shard_file):
        os.remove(shard_file)

    completed_indices = (
        set()
        if args.no_resume
        else load_completed_indices_from_shard(
            shard_file=shard_file,
            output_jsonl=args.output_jsonl,
            rank=rank,
            world_size=world_size,
        )
    )

    indexed_records, total_dataset_records = load_Indexed_jsonl_records(
        args.jsonl_file,
        language_group=args.language_group,
        max_samples=args.max_samples,
        worker_rank=rank,
        world_size=world_size,
        completed_indices=completed_indices,
    )

    prefix = f"[GPU Worker {rank}/{world_size}]"
    if completed_indices:
        print(f"{prefix} 偵測到已完成 {len(completed_indices)} 筆紀錄，剩餘 {len(indexed_records)} 筆待推論。")
    else:
        print(f"{prefix} 分配到 {len(indexed_records)} / {total_dataset_records} 筆紀錄。")

    if not indexed_records:
        print(f"{prefix} 所有分配紀錄皆已完成，無須額外推論。")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = get_torch_dtype(args.dtype) if device == "cuda" else torch.float32

    processor = load_processor(args.model_path, args.base_model_name)
    try:
        model = WhisperForConditionalGeneration.from_pretrained(
            args.model_path,
            torch_dtype=torch_dtype,
            attn_implementation="sdpa",
        ).to(device)
    except Exception:
        model = WhisperForConditionalGeneration.from_pretrained(
            args.model_path,
            torch_dtype=torch_dtype,
        ).to(device)

    # 關鍵最佳化：訓練時因開啟 gradient_checkpointing 會將 config.json 的 use_cache 設為 False，
    # 推論時必須強制開啟 KV Cache，否則每生成一個 token 都會重算整個序列，速度慢 3~5 倍
    model.config.use_cache = True
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.use_cache = True

    model.eval()
    gen_kwargs = build_generation_kwargs(model, processor, args.target_language)

    dataset = ShardedAudioJSONLDataset(indexed_records, processor.feature_extractor, sr_target=16000)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0),
    )

    if os.path.dirname(shard_file):
        os.makedirs(os.path.dirname(shard_file), exist_ok=True)

    start_time = time.time()
    processed_count = 0

    with open(shard_file, "a", encoding="utf-8") as fout:
        pbar = tqdm(
            dataloader,
            desc=f"Worker {rank} (bs={args.batch_size}, {args.dtype})",
            position=rank if world_size <= 8 else 0,
            leave=True,
        )
        for batch in pbar:
            valid_items = [item for item in batch if item["error"] is None and item["input_features"] is not None]
            predictions_by_idx = {}
            errors_by_idx = {}

            if valid_items:
                try:
                    batch_features = torch.stack([item["input_features"] for item in valid_items]).to(
                        device, dtype=torch_dtype, non_blocking=True
                    )
                    with torch.inference_mode():
                        predicted_ids = model.generate(batch_features, **gen_kwargs)
                    decoded = processor.batch_decode(predicted_ids, skip_special_tokens=True)
                    for item, text in zip(valid_items, decoded):
                        predictions_by_idx[item["idx"]] = text.strip()
                except Exception:
                    # 若整批推論發生異常，退回逐筆推論以隔離問題樣本
                    for item in valid_items:
                        try:
                            single_feat = (
                                item["input_features"].unsqueeze(0).to(device, dtype=torch_dtype)
                            )
                            with torch.inference_mode():
                                pred_ids = model.generate(single_feat, **gen_kwargs)
                            text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
                            predictions_by_idx[item["idx"]] = text.strip()
                        except Exception as single_err:
                            errors_by_idx[item["idx"]] = str(single_err)

            lines_to_write = []
            for item in batch:
                idx = item["idx"]
                rec = item["record"]
                ref_text = rec.get("clean_text") if rec.get("clean_text") is not None else rec.get("ground_truth", "")

                err_msg = item["error"] or errors_by_idx.get(idx)
                pred_text = predictions_by_idx.get(idx, "")

                metrics = compute_utterance_metrics(
                    ref=ref_text,
                    hyp=pred_text,
                    error_msg=err_msg,
                    include_diff=args.include_diff,
                )

                out_record = {"index": idx}
                out_record.update(rec)
                out_record.update(metrics)
                lines_to_write.append(json.dumps(out_record, ensure_ascii=False))

            fout.write("\n".join(lines_to_write) + "\n")
            fout.flush()

            processed_count += len(batch)
            elapsed = max(time.time() - start_time, 1e-6)
            pbar.set_postfix(samples=processed_count, sps=f"{processed_count / elapsed:.1f}")

    total_elapsed = max(time.time() - start_time, 1e-6)
    print(
        f"✅ {prefix} 完成！本次推論 {processed_count} 筆，耗時 {total_elapsed:.1f}s "
        f"({processed_count / total_elapsed:.2f} samples/s)，已寫入: {shard_file}"
    )


# ===================== 合併分片與計算整體 / 分語言指標 =====================
def evaluate_and_summarize_jsonl(output_jsonl: str, results_csv: str):
    """
    從最終的 inferenced JSONL 讀取每筆紀錄的預計算編輯距離計數 (若無則即時用 jiwer 計算)，
    輸出整體 (OVERALL) 與各語言 (per-lang) 的 WER / CER / MER 統計表至 results_csv。
    """
    if not os.path.exists(output_jsonl):
        raise FileNotFoundError(f"找不到輸出 JSONL 檔案: {output_jsonl}")

    stats = defaultdict(
        lambda: {
            "samples": 0,
            "error_samples": 0,
            "subs": 0,
            "dels": 0,
            "ins": 0,
            "hits": 0,
            "ref_words": 0,
            "char_edits": 0,
            "ref_chars": 0,
        }
    )

    with open(output_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            lang_id = str(row.get("lang", "") or "UNKNOWN").strip()

            if row.get("error") is not None or row.get("wer") is None:
                stats["OVERALL"]["error_samples"] += 1
                stats[lang_id]["error_samples"] += 1
                continue

            s = int(row.get("substitutions", 0) or 0)
            d = int(row.get("deletions", 0) or 0)
            i = int(row.get("insertions", 0) or 0)
            h = int(row.get("hits", 0) or 0)
            rw = int(row.get("ref_words", h + s + d) or 0)

            if "char_edits" in row and "ref_chars" in row and row["char_edits"] is not None:
                ce = int(row["char_edits"])
                rc = int(row["ref_chars"])
            else:
                ref = str(row.get("clean_text", "") or "").strip()
                hyp = str(row.get("prediction", "") or "").strip()
                if ref:
                    c_out = jiwer.process_characters(ref, hyp)
                    ce = int(c_out.substitutions + c_out.deletions + c_out.insertions)
                    rc = int(c_out.hits + c_out.substitutions + c_out.deletions)
                else:
                    ce = len(hyp)
                    rc = 0

            for key in ("OVERALL", lang_id):
                st = stats[key]
                st["samples"] += 1
                st["subs"] += s
                st["dels"] += d
                st["ins"] += i
                st["hits"] += h
                st["ref_words"] += rw
                st["char_edits"] += ce
                st["ref_chars"] += rc

    def build_summary_row(lang_key: str, st: dict) -> dict:
        rw = st["ref_words"]
        rc = st["ref_chars"]
        word_errs = st["subs"] + st["dels"] + st["ins"]
        total_align = word_errs + st["hits"]

        wer = (word_errs / rw) if rw > 0 else 0.0
        cer = (st["char_edits"] / rc) if rc > 0 else 0.0
        mer = (word_errs / total_align) if total_align > 0 else 0.0

        return {
            "lang": lang_key,
            "total_samples": st["samples"],
            "error_samples": st["error_samples"],
            "wer": f"{wer:.4f}",
            "cer": f"{cer:.4f}",
            "mer": f"{mer:.4f}",
            "substitutions": st["subs"],
            "deletions": st["dels"],
            "insertions": st["ins"],
            "hits": st["hits"],
        }

    summary_rows = []
    if "OVERALL" in stats:
        overall_row = build_summary_row("OVERALL", stats["OVERALL"])
        summary_rows.append(overall_row)

        print("\n" + "=" * 35 + " Overall Summary " + "=" * 35)
        print(f"   Total Valid Samples    : {overall_row['total_samples']} (Errors: {overall_row['error_samples']})")
        print(f"   Overall WER            : {overall_row['wer']} ({float(overall_row['wer']) * 100:.2f}%)")
        print(f"   Overall CER            : {overall_row['cer']} ({float(overall_row['cer']) * 100:.2f}%)")
        print(f"   Overall MER            : {overall_row['mer']} ({float(overall_row['mer']) * 100:.2f}%)")
        print(f"   Word Substitutions (S) : {overall_row['substitutions']}")
        print(f"   Word Deletions (D)     : {overall_row['deletions']}")
        print(f"   Word Insertions (I)    : {overall_row['insertions']}")
        print(f"   Word Hits (H)          : {overall_row['hits']}")
        print("=" * 87 + "\n")

    for l_id in sorted(k for k in stats.keys() if k != "OVERALL"):
        summary_rows.append(build_summary_row(l_id, stats[l_id]))

    summary_fieldnames = [
        "lang",
        "total_samples",
        "error_samples",
        "wer",
        "cer",
        "mer",
        "substitutions",
        "deletions",
        "insertions",
        "hits",
    ]

    if os.path.dirname(results_csv):
        os.makedirs(os.path.dirname(results_csv), exist_ok=True)

    with open(results_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"✅ 整體與各語言評估摘要已儲存至: {results_csv}")


def merge_shards_to_final_jsonl(shard_files: list, output_jsonl: str, keep_shards: bool = False):
    """
    將所有 GPU 分片 JSONL 按原始紀錄 index 排序並合併寫入最終的 output_jsonl。
    """
    print(f"\n正在合併 {len(shard_files)} 個分片檔案至: {output_jsonl} ...")
    records_by_idx = {}
    for sf in shard_files:
        if not os.path.exists(sf):
            continue
        with open(sf, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    idx = int(obj["index"])
                    records_by_idx[idx] = stripped
                except Exception:
                    continue

    if os.path.dirname(output_jsonl):
        os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)

    tmp_output = output_jsonl + ".merging.tmp"
    with open(tmp_output, "w", encoding="utf-8") as wf:
        for idx in sorted(records_by_idx.keys()):
            wf.write(records_by_idx[idx] + "\n")

    shutil.move(tmp_output, output_jsonl)
    print(f"✅ 合併完成！共寫入 {len(records_by_idx)} 筆完整紀錄至: {output_jsonl}")

    if not keep_shards:
        for sf in shard_files:
            if os.path.exists(sf):
                try:
                    os.remove(sf)
                except OSError:
                    pass


# ===================== 主程式入口 (Multi-GPU 協調器) =====================
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.shard_dir, exist_ok=True)

    # 若為子程序 Worker 模式，直接執行單卡推論
    if args.worker_rank is not None:
        run_worker(args)
        return

    if args.eval_only:
        print(f"執行純評估摘要模式 (--eval_only)，讀取: {args.output_jsonl}")
        evaluate_and_summarize_jsonl(args.output_jsonl, args.results_csv)
        return

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpu_list:
        gpu_list = ["0"]
    world_size = len(gpu_list)

    print("=" * 80)
    print("🚀 Whisper Multi-GPU Streaming JSONL Inference & Utterance-Level MER/WER/CER")
    print("-" * 80)
    print(f"  輸入 JSONL 檔案 : {args.jsonl_file}")
    print(f"  輸出 JSONL 檔案 : {args.output_jsonl}")
    print(f"  評估摘要 CSV    : {args.results_csv}")
    print(f"  分片暫存目錄    : {args.shard_dir}")
    print(f"  模型路徑        : {args.model_path}")
    print(f"  目標語言組      : {args.language_group} (Token: {args.target_language})")
    print(f"  使用 GPUs       : {gpu_list} (共 {world_size} 張 GPU)")
    print(f"  單卡 Batch Size : {args.batch_size} (DataLoader Workers/GPU: {args.num_workers})")
    print(f"  數值精度 (Dtype): {args.dtype} (KV Cache: Enabled)")
    print(f"  斷點續傳模式    : {'Disabled (--no_resume)' if args.no_resume else 'Enabled'}")
    if args.max_samples:
        print(f"  最大推論筆數    : {args.max_samples}")
    print("=" * 80)

    out_base = os.path.splitext(os.path.basename(args.output_jsonl))[0]
    shard_files = [
        os.path.join(args.shard_dir, f"{out_base}.rank{rank}_of_{world_size}.jsonl")
        for rank in range(world_size)
    ]

    overall_start = time.time()

    if world_size == 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_list[0]
        args.worker_rank = 0
        args.world_size = 1
        args.shard_file = shard_files[0]
        run_worker(args)
    else:
        processes = []
        for rank, gpu_id in enumerate(gpu_list):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["TOKENIZERS_PARALLELISM"] = "false"

            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--jsonl_file", args.jsonl_file,
                "--output_jsonl", args.output_jsonl,
                "--output_dir", args.output_dir,
                "--shard_dir", args.shard_dir,
                "--results_csv", args.results_csv,
                "--language_group", args.language_group,
                "--model_path", args.model_path,
                "--base_model_name", args.base_model_name,
                "--target_language", args.target_language,
                "--batch_size", str(args.batch_size),
                "--num_workers", str(args.num_workers),
                "--dtype", args.dtype,
                "--worker_rank", str(rank),
                "--world_size", str(world_size),
                "--shard_file", shard_files[rank],
            ]
            if args.max_samples is not None:
                cmd.extend(["--max_samples", str(args.max_samples)])
            if args.include_diff:
                cmd.append("--include_diff")
            if args.no_resume:
                cmd.append("--no_resume")

            p = subprocess.Popen(cmd, env=env)
            processes.append((rank, gpu_id, p))

        failed_workers = []
        for rank, gpu_id, p in processes:
            ret_code = p.wait()
            if ret_code != 0:
                failed_workers.append((rank, gpu_id, ret_code))

        if failed_workers:
            raise RuntimeError(
                f"以下 GPU Worker 發生錯誤退出: {failed_workers}。已完成的分片已保留於 {args.shard_dir}，直接重跑即可續傳！"
            )

    merge_shards_to_final_jsonl(
        shard_files=shard_files,
        output_jsonl=args.output_jsonl,
        keep_shards=args.keep_shards,
    )

    total_wall_time = max(time.time() - overall_start, 1e-6)
    print(f"⏱️ 總執行時間 (Wall-clock): {total_wall_time:.1f} 秒 ({total_wall_time / 60:.2f} 分鐘)")

    evaluate_and_summarize_jsonl(
        output_jsonl=args.output_jsonl,
        results_csv=args.results_csv,
    )


if __name__ == "__main__":
    main()
