#!/usr/bin/env python3
import os
import sys
import json
import csv
import argparse
from pathlib import Path
import torch
import torchaudio
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import (
    WhisperProcessor,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperForConditionalGeneration,
)
from transformers.trainer_utils import get_last_checkpoint
from tqdm import tqdm

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mer import JSONL_FIELDS, evaluate_transcriptions_csv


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Whisper Batch Inference on JSONL Dataset with Automatic MER/WER/CER Evaluation"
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
        "--output_dir",
        type=str,
        default=".",
        help="Output directory for transcriptions.csv, eval_details.csv, and eval_results.csv (default: current directory)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Output transcriptions CSV path (default: <output_dir>/transcriptions[_<lang>].csv)",
    )
    parser.add_argument(
        "--details_csv",
        type=str,
        default=None,
        help="Output detailed evaluation CSV path (default: <output_dir>/eval_details[_<lang>].csv)",
    )
    parser.add_argument(
        "--results_csv",
        type=str,
        default=None,
        help="Output summary evaluation CSV path (default: <output_dir>/eval_results[_<lang>].csv)",
    )
    parser.add_argument(
        "--target_language",
        type=str,
        default="<|formosan|>",
        help="Whisper target decoding language token or code (default: '<|formosan|>')",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for GPU inference (default: 16)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of CPU workers for audio loading (default: 4)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Max samples to infer (default: None for all)",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        help="Skip running mer.py evaluation after inference",
    )
    parsed = parser.parse_known_args()[0]

    group_slug = (
        parsed.language_group.replace(",", "_").replace(" ", "_")
        if parsed.language_group and parsed.language_group.lower() != "all"
        else "all"
    )
    suffix = f"_{group_slug}" if group_slug != "all" else ""

    if parsed.model_path is None:
        parsed.model_path = resolve_default_model_path(parsed.base_model_name)

    os.makedirs(parsed.output_dir, exist_ok=True)

    if parsed.output_file is None:
        parsed.output_file = os.path.join(parsed.output_dir, f"transcriptions{suffix}.csv")
    if parsed.details_csv is None:
        parsed.details_csv = os.path.join(parsed.output_dir, f"eval_details{suffix}.csv")
    if parsed.results_csv is None:
        parsed.results_csv = os.path.join(parsed.output_dir, f"eval_results{suffix}.csv")

    return parsed


def load_processor(model_path: str, base_model_name: str) -> WhisperProcessor:
    """
    載入 WhisperProcessor。
    支援直接由 final_model 載入，也支援由中途的 checkpoint-* 載入
    (當 checkpoint 內僅存有 tokenizer 而無 preprocessor_config.json 時，
    自動從 base_model_name 載入 feature_extractor 並保留 checkpoint 的自訂 tokenizer)。
    """
    try:
        return WhisperProcessor.from_pretrained(model_path)
    except Exception:
        print(f"[提示] 從 {model_path} 直接載入完整 Processor 失敗，嘗試組合 checkpoint tokenizer 與 base feature_extractor...")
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


def load_jsonl_records(jsonl_file: str, language_group: str = "all", max_samples: int = None):
    if not os.path.exists(jsonl_file):
        raise FileNotFoundError(f"找不到 JSONL 檔案: {jsonl_file}")

    target_langs = None
    if language_group and language_group.lower() != "all":
        target_langs = {g.strip() for g in language_group.split(",") if g.strip()}

    records = []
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
            records.append(item)
            if max_samples is not None and len(records) >= max_samples:
                break
    return records


class AudioJSONLDataset(Dataset):
    def __init__(self, records, feature_extractor, sr_target=16000):
        self.records = records
        self.feature_extractor = feature_extractor
        self.sr_target = sr_target

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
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
                "idx": idx,
                "record": record,
                "input_features": input_features,
                "error": None,
            }
        except Exception as e:
            return {
                "idx": idx,
                "record": record,
                "input_features": None,
                "error": str(e),
            }


def collate_fn(batch):
    return batch


def main():
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"正在使用裝置: {device}")
    print(f"讀取 JSONL 檔案: {args.jsonl_file}")
    print(f"篩選目標語言組 (language_group): '{args.language_group}'")
    print(f"目標語言 Token (target_language): '{args.target_language}'")
    print(f"模型路徑 (model_path): {args.model_path}")
    print(f"推論結果輸出檔案 (output_file): {args.output_file}")

    # 1. 載入資料集
    records = load_jsonl_records(
        args.jsonl_file,
        language_group=args.language_group,
        max_samples=args.max_samples,
    )
    if not records:
        raise ValueError(
            f"在 {args.jsonl_file} 中找不到符合 language_group='{args.language_group}' 的資料筆數。"
        )

    lang_counts = {}
    for r in records:
        l_id = r.get("lang", "") or "UNKNOWN"
        lang_counts[l_id] = lang_counts.get(l_id, 0) + 1
    print(f"成功載入 {len(records)} 筆資料，涵蓋 {len(lang_counts)} 種語言: {lang_counts}")

    # 2. 載入 Processor 與模型
    processor = load_processor(args.model_path, args.base_model_name)
    print(f"正在載入模型: {args.model_path} ...")
    model = WhisperForConditionalGeneration.from_pretrained(args.model_path).to(device)
    model.eval()
    gen_kwargs = build_generation_kwargs(model, processor, args.target_language)
    print(f"模型載入成功！Generation 參數: {gen_kwargs}")

    # 3. 建立 DataLoader 進行批次推論
    dataset = AudioJSONLDataset(records, processor.feature_extractor, sr_target=16000)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )

    csv_columns = ["index"] + JSONL_FIELDS + ["prediction"]
    if os.path.dirname(args.output_file):
        os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    with open(args.output_file, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=csv_columns)
        writer.writeheader()

        for batch in tqdm(dataloader, desc=f"Inferring ({len(records)} samples, batch_size={args.batch_size})"):
            valid_items = [item for item in batch if item["error"] is None and item["input_features"] is not None]
            predictions_by_idx = {}

            if valid_items:
                try:
                    batch_features = torch.stack([item["input_features"] for item in valid_items]).to(device)
                    with torch.no_grad():
                        predicted_ids = model.generate(batch_features, **gen_kwargs)
                    decoded = processor.batch_decode(predicted_ids, skip_special_tokens=True)
                    for item, text in zip(valid_items, decoded):
                        predictions_by_idx[item["idx"]] = text.strip()
                except Exception as batch_err:
                    # 若整批推論發生異常，退回逐筆推論以隔離問題樣本
                    for item in valid_items:
                        try:
                            single_feat = item["input_features"].unsqueeze(0).to(device)
                            with torch.no_grad():
                                pred_ids = model.generate(single_feat, **gen_kwargs)
                            text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
                            predictions_by_idx[item["idx"]] = text.strip()
                        except Exception as single_err:
                            predictions_by_idx[item["idx"]] = f"ERROR: {single_err}"

            for item in batch:
                idx = item["idx"]
                rec = item["record"]
                if item["error"] is not None:
                    pred_str = f"ERROR: {item['error']}"
                else:
                    pred_str = predictions_by_idx.get(idx, "ERROR: Unknown inference failure")

                row_dict = {"index": idx}
                for field in JSONL_FIELDS:
                    row_dict[field] = rec.get(field, "") if rec.get(field) is not None else ""
                row_dict["prediction"] = pred_str
                writer.writerow(row_dict)

    print(f"✅ 推論完成，共處理 {len(records)} 筆資料，結果已儲存到: {args.output_file}")

    # 4. 自動呼叫 mer.py 進行評估 (計算 WER & CER，無額外文字正規化)
    if not args.skip_eval:
        print("\n開始執行評估 (mer.py)...")
        evaluate_transcriptions_csv(
            input_csv=args.output_file,
            details_csv=args.details_csv,
            results_csv=args.results_csv,
        )


if __name__ == "__main__":
    main()
