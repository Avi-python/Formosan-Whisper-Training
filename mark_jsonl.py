#!/usr/bin/env python3
"""
ASR Dataset Indicator Marking Script (mark_jsonl.py)
====================================================
Reads an inferenced JSONL file (default: `fb_nchc_clean_filtered_inferenced.jsonl`),
computes and appends 5 indicator fields to every record without dropping any records,
and writes `<stem>_mark.jsonl` (default: `fb_nchc_clean_filtered_inferenced_mark.jsonl`).

Added Fields (5 total):
1. `cps`: `len(clean_text_without_spaces) / duration`
2. `ref_cer`: `(S_char + D_char) / N_ref_chars` (character-level substitutions + deletions over ref length)
3. `ins_ratio`: `I_char / N_ref_chars` (character-level insertions over ref length; `ref_cer + ins_ratio == cer`)
4. `gzip_ratio`: UTF-8 byte length / gzip compressed byte length (for `len(prediction) >= 20`, else `0.0`)
5. `is_loop`: `True` if `gzip_ratio > 2.4` OR 4+ consecutive repeated word n-grams (n=1..5)
"""

import os
import gzip
import json
import time
import argparse
from difflib import SequenceMatcher
from multiprocessing import Pool, cpu_count

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

try:
    import jiwer
    HAS_JIWER = True
except ImportError:
    HAS_JIWER = False


# ===================== Core Indicator Functions =====================
def compute_gzip_ratio(text: str, min_chars: int = 20) -> float:
    """
    Compute uncompressed UTF-8 byte length / gzip compressed byte length.
    Returns 0.0 for short strings (< min_chars) to avoid false positives.
    """
    if not text or len(text) < min_chars:
        return 0.0
    raw_bytes = text.encode("utf-8")
    comp_bytes = gzip.compress(raw_bytes, compresslevel=6)
    if not comp_bytes:
        return 0.0
    return round(len(raw_bytes) / len(comp_bytes), 4)


def detect_ngram_loop(hyp: str, min_repeats: int = 4) -> bool:
    """
    Detect if hypothesis contains consecutive repetitive word n-grams (n=1..5 repeated >= min_repeats).
    """
    words = hyp.split()
    if len(words) < min_repeats:
        return False
    for n in range(1, 6):
        if len(words) < n * min_repeats:
            continue
        for start in range(len(words) - n * min_repeats + 1):
            pattern = words[start : start + n]
            repeat_count = 1
            pos = start + n
            while pos + n <= len(words) and words[pos : pos + n] == pattern:
                repeat_count += 1
                pos += n
                if repeat_count >= min_repeats:
                    return True
    return False


def compute_char_sdi(ref: str, hyp: str):
    """
    Compute character-level (S_char, D_char, I_char) directly on `ref` and `hyp`.
    """
    if not ref and not hyp:
        return 0, 0, 0
    if not ref:
        return 0, 0, len(hyp)
    if not hyp:
        return 0, len(ref), 0
    if ref == hyp:
        return 0, 0, 0

    if HAS_JIWER:
        out = jiwer.process_characters(ref, hyp)
        return int(out.substitutions), int(out.deletions), int(out.insertions)

    matcher = SequenceMatcher(None, ref, hyp)
    s_char = d_char = i_char = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            r_len = i2 - i1
            h_len = j2 - j1
            s_char += min(r_len, h_len)
            if r_len > h_len:
                d_char += (r_len - h_len)
            elif h_len > r_len:
                i_char += (h_len - r_len)
        elif tag == "delete":
            d_char += (i2 - i1)
        elif tag == "insert":
            i_char += (j2 - j1)
    return s_char, d_char, i_char


# ===================== Multiprocessing Worker =====================
_WORKER_CFG = {}


def _init_worker(cfg: dict):
    global _WORKER_CFG
    _WORKER_CFG = cfg


def _process_line(line_and_idx):
    line_idx, raw_line = line_and_idx
    stripped = raw_line.strip()
    if not stripped:
        return None

    item = json.loads(stripped)
    if "index" not in item or item["index"] is None:
        item["index"] = line_idx

    ref = str(item.get("clean_text") or "").strip()
    hyp = str(item.get("prediction") or "").strip()
    duration = float(item.get("duration") or 0.0)
    error_val = item.get("error")

    n_ref_chars = len(ref)
    n_ref_no_space = len(ref.replace(" ", ""))
    cps = round(n_ref_no_space / duration, 4) if duration > 0 else 0.0

    if error_val is not None or n_ref_chars == 0:
        ref_cer = 1.0 if n_ref_chars > 0 else 0.0
        ins_ratio = 0.0
    elif item.get("char_edits") == 0 and len(hyp) == n_ref_chars:
        # Fast-path for exact character matches (~65% of dataset)
        ref_cer = 0.0
        ins_ratio = 0.0
    else:
        s_char, d_char, i_char = compute_char_sdi(ref, hyp)
        ref_cer = round((s_char + d_char) / n_ref_chars, 4)
        ins_ratio = round(i_char / n_ref_chars, 4)

    gzip_ratio = compute_gzip_ratio(hyp, min_chars=_WORKER_CFG["min_gz_chars"])
    is_loop = bool(
        (gzip_ratio > _WORKER_CFG["max_gz_ratio"])
        or detect_ngram_loop(hyp, min_repeats=_WORKER_CFG["min_loop_repeats"])
    )

    item.update({
        "cps": cps,
        "ref_cer": ref_cer,
        "ins_ratio": ins_ratio,
        "gzip_ratio": gzip_ratio,
        "is_loop": is_loop,
    })
    return item


# ===================== Unit Self-Test =====================
def run_self_test():
    print("🧪 Running Self-Tests...")
    _init_worker({"max_gz_ratio": 2.4, "min_gz_chars": 20, "min_loop_repeats": 4})

    r1 = _process_line((1, json.dumps({
        "index": 1,
        "duration": 4.0,
        "clean_text": "isi eʼtʉi to iesu ʼo emucu to oko",
        "prediction": "isi eʼtʉi to iesu ʼo emucu to oka",
        "error": None,
    }, ensure_ascii=False)))
    assert set(r1.keys()) >= {"cps", "ref_cer", "ins_ratio", "gzip_ratio", "is_loop"}
    assert r1["cps"] == 6.5 and r1["ins_ratio"] == 0.0 and r1["is_loop"] is False

    r2 = _process_line((2, json.dumps({
        "index": 2,
        "duration": 5.0,
        "clean_text": "isi eʼtʉi to iesu ʼo emucu to oko zozoya yainca",
        "prediction": "isi eʼtʉi to iesu ʼo emucu to oko zozoya yainca " + " ".join(["zou siya suu"] * 30),
        "error": None,
    }, ensure_ascii=False)))
    assert r2["ref_cer"] == 0.0 and r2["ins_ratio"] > 5.0 and r2["gzip_ratio"] > 2.4 and r2["is_loop"] is True
    print(f"  ✅ Clean sample : cps={r1['cps']}, ref_cer={r1['ref_cer']}, ins_ratio={r1['ins_ratio']}, gzip_ratio={r1['gzip_ratio']}, is_loop={r1['is_loop']}")
    print(f"  ✅ Looped sample: cps={r2['cps']}, ref_cer={r2['ref_cer']}, ins_ratio={r2['ins_ratio']}, gzip_ratio={r2['gzip_ratio']}, is_loop={r2['is_loop']}")
    print("🎉 All self-tests passed!\n")


def compute_quantiles(sorted_vals: list, probs=(0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)) -> dict:
    if not sorted_vals:
        return {p: 0.0 for p in probs}
    n = len(sorted_vals)
    return {p: sorted_vals[min(max(int(round(p * (n - 1))), 0), n - 1)] for p in probs}


def default_mark_path(input_jsonl: str) -> str:
    abs_in = os.path.abspath(input_jsonl)
    stem, ext = os.path.splitext(abs_in)
    return f"{stem}_mark{ext or '.jsonl'}"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add 5 indicator fields (cps, ref_cer, ins_ratio, gzip_ratio, is_loop) to <stem>_mark.jsonl."
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/nfs/DGX2/Workspace/avi/fb_nchc/fb_nchc_clean_filtered_inferenced.jsonl",
        help="Input inferenced JSONL path (default: /nfs/DGX2/Workspace/avi/fb_nchc/fb_nchc_clean_filtered_inferenced.jsonl)",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default=None,
        help="Output marked JSONL path (default: <input_stem>_mark.jsonl)",
    )
    parser.add_argument(
        "--max_gz_ratio",
        type=float,
        default=2.4,
        help="Gzip ratio threshold for is_loop (default: 2.4)",
    )
    parser.add_argument(
        "--min_gz_chars",
        type=int,
        default=20,
        help="Minimum prediction character length to compute gzip_ratio (default: 20)",
    )
    parser.add_argument(
        "--min_loop_repeats",
        type=int,
        default=4,
        help="Minimum consecutive n-gram repeats for is_loop (default: 4)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(16, max(1, cpu_count())),
        help="Number of CPU worker processes (default: min(16, cpu_count))",
    )
    parser.add_argument(
        "--self_test",
        action="store_true",
        help="Run built-in unit self-tests and exit",
    )
    args = parser.parse_args()
    if args.output_jsonl is None:
        args.output_jsonl = default_mark_path(args.input_jsonl)
    return args


def main():
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    if not os.path.exists(args.input_jsonl):
        raise FileNotFoundError(f"Input JSONL not found: {args.input_jsonl}")

    out_dir = os.path.dirname(os.path.abspath(args.output_jsonl))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    worker_cfg = {
        "max_gz_ratio": args.max_gz_ratio,
        "min_gz_chars": args.min_gz_chars,
        "min_loop_repeats": args.min_loop_repeats,
    }

    print("=" * 90)
    print("🏷️  ASR Dataset Indicator Marking (mark_jsonl.py)")
    print("=" * 90)
    print(f"  Input JSONL       : {args.input_jsonl}")
    print(f"  Output Mark JSONL : {args.output_jsonl}")
    print(f"  Added Fields (5)  : cps, ref_cer, ins_ratio, gzip_ratio, is_loop")
    print(f"  Workers / Backend : {args.num_workers} CPU workers (jiwer={'yes' if HAS_JIWER else 'fallback'})")
    print("=" * 90)

    t0 = time.time()
    total_records = 0
    loop_records = 0
    total_sec = 0.0

    cps_vals = []
    ref_cer_vals = []
    ins_ratio_vals = []
    gzip_ratio_vals = []

    def line_generator(filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                yield (idx, line)

    with open(args.output_jsonl, "w", encoding="utf-8") as fout:
        with Pool(processes=args.num_workers, initializer=_init_worker, initargs=(worker_cfg,)) as pool:
            iterator = pool.imap(_process_line, line_generator(args.input_jsonl), chunksize=512)
            for rec in tqdm(iterator, desc="Marking JSONL", unit="rec"):
                if rec is None:
                    continue

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

                total_records += 1
                total_sec += float(rec.get("duration") or 0.0)
                if rec["is_loop"]:
                    loop_records += 1

                if rec.get("error") is None:
                    cps_vals.append(rec["cps"])
                    ref_cer_vals.append(rec["ref_cer"])
                    ins_ratio_vals.append(rec["ins_ratio"])
                    if rec["gzip_ratio"] > 0:
                        gzip_ratio_vals.append(rec["gzip_ratio"])

    elapsed = time.time() - t0
    print(f"\n✅ Marked {total_records:,} records in {elapsed:.1f}s ({total_records/max(elapsed, 1e-6):,.0f} rec/s).")
    print(f"📁 Output saved to: {args.output_jsonl}")

    for arr in (cps_vals, ref_cer_vals, ins_ratio_vals, gzip_ratio_vals):
        arr.sort()

    q_map = {
        "cps": compute_quantiles(cps_vals),
        "ref_cer": compute_quantiles(ref_cer_vals),
        "ins_ratio": compute_quantiles(ins_ratio_vals),
        "gzip_ratio": compute_quantiles(gzip_ratio_vals),
    }

    print("\n" + "=" * 90)
    print(f"📊 INDICATOR QUANTILES (Total: {total_records:,} | {total_sec/3600:.2f} hrs | is_loop=True: {loop_records:,})")
    print("-" * 90)
    print(f"  {'Indicator':<12} | {'P10':>8} | {'P25':>8} | {'P50':>8} | {'P75':>8} | {'P90':>8} | {'P95':>8} | {'P99':>8}")
    print("-" * 90)
    for name, q in q_map.items():
        print(
            f"  {name:<12} | {q[0.10]:>8.4f} | {q[0.25]:>8.4f} | {q[0.50]:>8.4f} | "
            f"{q[0.75]:>8.4f} | {q[0.90]:>8.4f} | {q[0.95]:>8.4f} | {q[0.99]:>8.4f}"
        )
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
