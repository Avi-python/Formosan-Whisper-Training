#!/usr/bin/env python3
import os
import json
import csv
import argparse
from collections import defaultdict
from difflib import SequenceMatcher


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze inferenced JSONL for a specific language ID and list Top-N worst WER/CER/MER/Total-Error records."
    )
    parser.add_argument(
        "--jsonl_file",
        type=str,
        default="/nfs/DGX2/Workspace/avi/fb_nchc/fb_nchc_clean_filtered_inferenced.jsonl",
        help="Input inferenced JSONL file path",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="tsu",
        help="Target language ID to analyze (e.g., 'tsu', 'ami', 'sxr', or 'all')",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=["all", "total_errors", "insertions", "deletions", "wer", "cer", "mer"],
        default="all",
        help="Metric to rank worst records by (default: 'all' to generate Top-N across key metrics)",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=20,
        help="Number of worst records to list per metric (default: 20)",
    )
    parser.add_argument(
        "--min_ref_words",
        type=int,
        default=1,
        help="Minimum number of reference words required to include in ranking (default: 1)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/mnt/usr1/avi/Projects/formosan/SARC_Rookie_Code/eval_outputs",
        help="Output directory for generated JSONL, Markdown, and CSV reports",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default=None,
        help="Explicit output JSONL file path (default: <output_dir>/analysis_<lang>_top<N>.jsonl)",
    )
    return parser.parse_args()


def highlight_differences(ref: str, hyp: str):
    ref_words = ref.split()
    hyp_words = hyp.split()
    matcher = SequenceMatcher(None, ref_words, hyp_words)
    highlighted_ref = []
    highlighted_hyp = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            highlighted_ref.extend(ref_words[i1:i2])
            highlighted_hyp.extend(hyp_words[j1:j2])
        elif tag == "replace":
            rw_slice = ref_words[i1:i2]
            hw_slice = hyp_words[j1:j2]
            min_len = min(len(rw_slice), len(hw_slice))
            for rw, hw in zip(rw_slice[:min_len], hw_slice[:min_len]):
                highlighted_ref.append(f"[SUB: {rw}->{hw}]")
                highlighted_hyp.append(f"[SUB: {hw}]")
            for rw in rw_slice[min_len:]:
                highlighted_ref.append(f"[DEL: {rw}]")
            for hw in hw_slice[min_len:]:
                highlighted_hyp.append(f"[INS: {hw}]")
        elif tag == "delete":
            for rw in ref_words[i1:i2]:
                highlighted_ref.append(f"[DEL: {rw}]")
        elif tag == "insert":
            for hw in hyp_words[j1:j2]:
                highlighted_hyp.append(f"[INS: {hw}]")

    return " ".join(highlighted_ref), " ".join(highlighted_hyp)


def detect_repetition_loop(hyp: str, min_repeats: int = 4) -> bool:
    """Detect if hypothesis contains repetitive n-gram loops (n=1..5 repeated >= min_repeats times)."""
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


def make_group_dict():
    return {
        "samples": 0,
        "error_samples": 0,
        "duration_sec": 0.0,
        "subs": 0,
        "dels": 0,
        "ins": 0,
        "hits": 0,
        "ref_words": 0,
        "char_edits": 0,
        "ref_chars": 0,
        "loop_samples": 0,
        "empty_pred_samples": 0,
        "zero_wer_samples": 0,
    }


def update_group(st: dict, item: dict, is_loop: bool):
    st["samples"] += 1
    st["duration_sec"] += float(item.get("duration") or 0.0)
    if item.get("error") is not None or item.get("wer") is None:
        st["error_samples"] += 1
        return
    s = int(item.get("substitutions") or 0)
    d = int(item.get("deletions") or 0)
    i = int(item.get("insertions") or 0)
    h = int(item.get("hits") or 0)
    rw = int(item.get("ref_words") or (h + s + d))
    ce = int(item.get("char_edits") or 0)
    rc = int(item.get("ref_chars") or 0)

    st["subs"] += s
    st["dels"] += d
    st["ins"] += i
    st["hits"] += h
    st["ref_words"] += rw
    st["char_edits"] += ce
    st["ref_chars"] += rc
    if is_loop:
        st["loop_samples"] += 1
    if not str(item.get("prediction") or "").strip() and str(item.get("clean_text") or "").strip():
        st["empty_pred_samples"] += 1
    if (s + d + i) == 0:
        st["zero_wer_samples"] += 1


def format_group_metrics(st: dict) -> dict:
    rw = st["ref_words"]
    rc = st["ref_chars"]
    word_errs = st["subs"] + st["dels"] + st["ins"]
    total_align = word_errs + st["hits"]
    wer = (word_errs / rw) if rw > 0 else 0.0
    cer = (st["char_edits"] / rc) if rc > 0 else 0.0
    mer = (word_errs / total_align) if total_align > 0 else 0.0
    hours = st["duration_sec"] / 3600.0
    return {
        "samples": st["samples"],
        "hours": hours,
        "wer": wer,
        "cer": cer,
        "mer": mer,
        "subs": st["subs"],
        "dels": st["dels"],
        "ins": st["ins"],
        "hits": st["hits"],
        "ref_words": rw,
        "word_errs": word_errs,
        "loop_samples": st["loop_samples"],
        "empty_pred_samples": st["empty_pred_samples"],
        "zero_wer_samples": st["zero_wer_samples"],
    }


def sort_key_for_metric(metric_name: str):
    if metric_name == "total_errors":
        return lambda r: (r["total_errors"], r["wer"], r["ref_words"])
    elif metric_name == "insertions":
        return lambda r: (r["insertions"], r["total_errors"], r["wer"])
    elif metric_name == "deletions":
        return lambda r: (r["deletions"], r["total_errors"], r["wer"])
    elif metric_name == "wer":
        return lambda r: (r["wer"], r["total_errors"], r["ref_words"])
    elif metric_name == "cer":
        return lambda r: (r["cer"], r["char_edits"], r["ref_chars"])
    elif metric_name == "mer":
        # Break MER=1.0 ties by total_errors so the most impactful complete failures appear first
        return lambda r: (r["mer"], r["total_errors"], r["ref_words"])
    raise ValueError(f"Unknown metric: {metric_name}")


def main():
    args = parse_args()
    if not os.path.exists(args.jsonl_file):
        raise FileNotFoundError(f"JSONL file not found: {args.jsonl_file}")

    os.makedirs(args.output_dir, exist_ok=True)
    target_lang = args.lang.strip()

    overall_stats = make_group_dict()
    corpus_stats = defaultdict(make_group_dict)
    dialect_stats = defaultdict(make_group_dict)
    level_stats = defaultdict(make_group_dict)

    records = []

    print(f"🔍 Reading {args.jsonl_file} for lang='{target_lang}' ...")
    with open(args.jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            lang = str(item.get("lang") or "").strip()
            if target_lang.lower() != "all" and lang != target_lang:
                continue

            hyp = str(item.get("prediction") or "").strip()
            ref = str(item.get("clean_text") or "").strip()
            is_loop = detect_repetition_loop(hyp)

            update_group(overall_stats, item, is_loop)
            update_group(corpus_stats[str(item.get("corpus") or "UNKNOWN")], item, is_loop)
            update_group(dialect_stats[str(item.get("dialect") or "UNKNOWN")], item, is_loop)
            update_group(level_stats[str(item.get("level") or "UNKNOWN")], item, is_loop)

            if item.get("error") is not None or item.get("wer") is None:
                continue

            s = int(item.get("substitutions") or 0)
            d = int(item.get("deletions") or 0)
            i = int(item.get("insertions") or 0)
            h = int(item.get("hits") or 0)
            rw = int(item.get("ref_words") or (h + s + d))

            if rw < args.min_ref_words:
                continue

            records.append({
                "index": item.get("index"),
                "audio_path": item.get("audio_path", ""),
                "duration": float(item.get("duration") or 0.0),
                "lang": lang,
                "dialect": str(item.get("dialect") or ""),
                "corpus": str(item.get("corpus") or ""),
                "level": str(item.get("level") or ""),
                "speaker": str(item.get("speaker") or ""),
                "clean_text": ref,
                "ortho113_text": str(item.get("ortho113_text") or ""),
                "translation": str(item.get("translation") or ""),
                "prediction": hyp,
                "wer": float(item.get("wer") or 0.0),
                "cer": float(item.get("cer") or 0.0),
                "mer": float(item.get("mer") or 0.0),
                "substitutions": s,
                "deletions": d,
                "insertions": i,
                "hits": h,
                "total_errors": s + d + i,
                "ref_words": rw,
                "char_edits": int(item.get("char_edits") or 0),
                "ref_chars": int(item.get("ref_chars") or 0),
                "is_loop": is_loop,
            })

    if overall_stats["samples"] == 0:
        print(f"⚠️ No records found for lang='{target_lang}'.")
        return

    ov = format_group_metrics(overall_stats)

    # Print Terminal Summary
    print("\n" + "=" * 95)
    print(f"📊 LANGUAGE DIAGNOSTIC SUMMARY: lang='{target_lang}'")
    print("=" * 95)
    print(f"  Total Samples         : {ov['samples']:,} ({ov['hours']:.2f} hours)")
    print(f"  Perfect Match (WER=0) : {ov['zero_wer_samples']:,} ({ov['zero_wer_samples']/ov['samples']*100:.2f}%)")
    print(f"  Repetition Loops      : {ov['loop_samples']:,} ({ov['loop_samples']/ov['samples']*100:.2f}%)")
    print(f"  Empty Predictions     : {ov['empty_pred_samples']:,}")
    print(f"  Overall WER           : {ov['wer']:.4f} ({ov['wer']*100:.2f}%)")
    print(f"  Overall CER           : {ov['cer']:.4f} ({ov['cer']*100:.2f}%)")
    print(f"  Overall MER           : {ov['mer']:.4f} ({ov['mer']*100:.2f}%)")
    if ov["word_errs"] > 0:
        print(
            f"  Total Word Errors     : {ov['word_errs']:,} "
            f"[S: {ov['subs']:,} ({ov['subs']/ov['word_errs']*100:.1f}%), "
            f"D: {ov['dels']:,} ({ov['dels']/ov['word_errs']*100:.1f}%), "
            f"I: {ov['ins']:,} ({ov['ins']/ov['word_errs']*100:.1f}%)]"
        )
    print("-" * 95)
    print(f"  {'Corpus':<22} | {'Samples':>8} | {'Hours':>7} | {'WER':>7} | {'CER':>7} | {'MER':>7} | {'Subs':>7} | {'Dels':>7} | {'Ins':>7} | {'Loops':>6}")
    print("-" * 95)
    for c_name, c_raw in sorted(corpus_stats.items(), key=lambda x: x[1]["samples"], reverse=True):
        cm = format_group_metrics(c_raw)
        print(
            f"  {c_name:<22} | {cm['samples']:>8,} | {cm['hours']:>6.1f}h | "
            f"{cm['wer']*100:>6.2f}% | {cm['cer']*100:>6.2f}% | {cm['mer']*100:>6.2f}% | "
            f"{cm['subs']:>7,} | {cm['dels']:>7,} | {cm['ins']:>7,} | {cm['loop_samples']:>6,}"
        )
    print("=" * 95)

    metrics_to_run = (
        ["total_errors", "insertions", "deletions", "wer", "cer", "mer"]
        if args.metric == "all"
        else [args.metric]
    )

    md_path = os.path.join(args.output_dir, f"analysis_{target_lang}_top{args.top_n}.md")
    csv_path = os.path.join(args.output_dir, f"analysis_{target_lang}_top{args.top_n}.csv")
    jsonl_out_path = args.output_jsonl or os.path.join(
        args.output_dir, f"analysis_{target_lang}_top{args.top_n}.jsonl"
    )

    csv_rows = []
    combined_jsonl_records = []
    seen_indices_in_combined = set()
    per_metric_jsonl_paths = []

    md_lines = [
        f"# Error Analysis Report for Language: `{target_lang}`",
        "",
        "## 1. Overall Summary",
        "",
        f"- **Input JSONL**: `{args.jsonl_file}`",
        f"- **Total Samples**: `{ov['samples']:,}` (**{ov['hours']:.2f} hours**)",
        f"- **Perfect Transcriptions (`WER = 0`)**: `{ov['zero_wer_samples']:,}` ({ov['zero_wer_samples']/ov['samples']*100:.2f}%)",
        f"- **Detected Repetition/Hallucination Loops**: `{ov['loop_samples']:,}` ({ov['loop_samples']/ov['samples']*100:.2f}%)",
        f"- **Overall WER**: **{ov['wer']*100:.2f}%** (`{ov['wer']:.4f}`)",
        f"- **Overall CER**: **{ov['cer']*100:.2f}%** (`{ov['cer']:.4f}`)",
        f"- **Overall MER**: **{ov['mer']*100:.2f}%** (`{ov['mer']:.4f}`)",
        f"- **Word Error Breakdown**: Total `{ov['word_errs']:,}` errors — Substitutions: `{ov['subs']:,}`, Deletions: `{ov['dels']:,}`, Insertions: `{ov['ins']:,}`",
        "",
        "## 2. Breakdown by Corpus",
        "",
        "| Corpus | Samples | Hours | WER | CER | MER | Substitutions | Deletions | Insertions | Loop Samples |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for c_name, c_raw in sorted(corpus_stats.items(), key=lambda x: x[1]["samples"], reverse=True):
        cm = format_group_metrics(c_raw)
        md_lines.append(
            f"| `{c_name}` | {cm['samples']:,} | {cm['hours']:.2f}h | **{cm['wer']*100:.2f}%** | "
            f"{cm['cer']*100:.2f}% | {cm['mer']*100:.2f}% | {cm['subs']:,} | {cm['dels']:,} | {cm['ins']:,} | {cm['loop_samples']:,} |"
        )

    md_lines.extend([
        "",
        "## 3. Breakdown by Dialect",
        "",
        "| Dialect | Samples | Hours | WER | CER | MER | Substitutions | Deletions | Insertions |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for d_name, d_raw in sorted(dialect_stats.items(), key=lambda x: x[1]["samples"], reverse=True):
        dm = format_group_metrics(d_raw)
        md_lines.append(
            f"| `{d_name}` | {dm['samples']:,} | {dm['hours']:.2f}h | **{dm['wer']*100:.2f}%** | "
            f"{dm['cer']*100:.2f}% | {dm['mer']*100:.2f}% | {dm['subs']:,} | {dm['dels']:,} | {dm['ins']:,} |"
        )

    metric_titles = {
        "total_errors": "Total Word Errors (S + D + I) — Recommended Primary Ranking (Biggest Corpus WER Impact)",
        "insertions": "Insertions (I) — Hallucination & Repetition Loop Ranking",
        "deletions": "Deletions (D) — Missed Speech / Truncation Ranking",
        "wer": "Word Error Rate (WER)",
        "cer": "Character Error Rate (CER)",
        "mer": "Match Error Rate (MER, tie-broken by Total Errors)",
    }

    for m_name in metrics_to_run:
        top_records = sorted(records, key=sort_key_for_metric(m_name), reverse=True)[: args.top_n]
        title = metric_titles[m_name]

        print(f"\n🔥 TOP {len(top_records)} WORST RECORDS BY: {title}")
        print("-" * 95)
        for rank_idx, r in enumerate(top_records, 1):
            ref_preview = r["clean_text"][:70] + ("..." if len(r["clean_text"]) > 70 else "")
            hyp_preview = r["prediction"][:70] + ("..." if len(r["prediction"]) > 70 else "")
            print(
                f"#{rank_idx:02d} [idx={r['index']}] ({r['corpus']}/{r['dialect']}, {r['duration']:.1f}s) "
                f"Err={r['total_errors']} (S={r['substitutions']}, D={r['deletions']}, I={r['insertions']}) | "
                f"WER={r['wer']:.2f} | CER={r['cer']:.2f} | MER={r['mer']:.2f} | Loop={r['is_loop']}"
            )
            print(f"    Audio: {r['audio_path']}")
            print(f"    Ref  : {ref_preview}")
            print(f"    Hyp  : {hyp_preview}")

        md_lines.extend([
            "",
            f"## Top {len(top_records)} Worst Records by {title}",
            "",
            "| Rank | Index | Corpus | Duration | Total Err (S/D/I) | WER | CER | MER | Loop | Audio File |",
            "| ---: | ---: | :--- | ---: | :--- | ---: | ---: | ---: | :---: | :--- |",
        ])

        for rank_idx, r in enumerate(top_records, 1):
            base_audio = os.path.basename(r["audio_path"])
            md_lines.append(
                f"| {rank_idx} | `{r['index']}` | `{r['corpus']}` | {r['duration']:.1f}s | "
                f"**{r['total_errors']}** ({r['substitutions']}/{r['deletions']}/{r['insertions']}) | "
                f"{r['wer']:.4f} | {r['cer']:.4f} | {r['mer']:.4f} | {'Yes' if r['is_loop'] else 'No'} | "
                f"`{base_audio}` |"
            )

        md_lines.append("")
        md_lines.append(f"### Detailed Text & Diffs ({m_name})")
        md_lines.append("")

        for rank_idx, r in enumerate(top_records, 1):
            h_ref, h_hyp = highlight_differences(r["clean_text"], r["prediction"])
            md_lines.extend([
                f"#### #{rank_idx} — Record `{r['index']}` (`WER={r['wer']:.4f}`, `CER={r['cer']:.4f}`, `MER={r['mer']:.4f}`, `S={r['substitutions']}, D={r['deletions']}, I={r['insertions']}`)",
                f"- **Audio Path**: `{r['audio_path']}` ({r['duration']:.2f}s, Corpus: `{r['corpus']}`, Dialect: `{r['dialect']}`)",
                f"- **Translation**: {r['translation']}",
                f"- **Ground Truth (`clean_text`)**: `{r['clean_text']}`",
                f"- **Prediction**: `{r['prediction']}`",
                f"- **Diff (Ref)**: `{h_ref}`",
                f"- **Diff (Hyp)**: `{h_hyp}`",
                "",
            ])

            row_out = dict(r)
            row_out["ranking_category"] = m_name
            row_out["rank"] = rank_idx
            row_out["diff_ref"] = h_ref
            row_out["diff_hyp"] = h_hyp
            csv_rows.append(row_out)

            if r["index"] not in seen_indices_in_combined:
                seen_indices_in_combined.add(r["index"])
                combined_jsonl_records.append(row_out)

        # Also save per-metric JSONL so the user can inspect a specific ranking directly in web_inspector.py
        metric_jsonl_path = os.path.join(
            args.output_dir, f"analysis_{target_lang}_top{args.top_n}_{m_name}.jsonl"
        )
        with open(metric_jsonl_path, "w", encoding="utf-8") as mjf:
            for rank_idx, r in enumerate(top_records, 1):
                h_ref, h_hyp = highlight_differences(r["clean_text"], r["prediction"])
                rec_copy = dict(r)
                rec_copy["ranking_category"] = m_name
                rec_copy["rank"] = rank_idx
                rec_copy["diff_ref"] = h_ref
                rec_copy["diff_hyp"] = h_hyp
                mjf.write(json.dumps(rec_copy, ensure_ascii=False) + "\n")
        per_metric_jsonl_paths.append((m_name, metric_jsonl_path))

    # Write combined deduplicated JSONL file
    with open(jsonl_out_path, "w", encoding="utf-8") as jf:
        for rec in combined_jsonl_records:
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(md_lines) + "\n")

    if csv_rows:
        fieldnames = [
            "ranking_category",
            "rank",
            "index",
            "lang",
            "corpus",
            "dialect",
            "level",
            "duration",
            "total_errors",
            "substitutions",
            "deletions",
            "insertions",
            "hits",
            "ref_words",
            "wer",
            "cer",
            "mer",
            "is_loop",
            "audio_path",
            "clean_text",
            "prediction",
            "translation",
            "diff_ref",
            "diff_hyp",
        ]
        with open(csv_path, "w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(csv_rows)

    print("\n" + "=" * 95)
    print(f"✅ Combined Top-N JSONL saved to : {jsonl_out_path} ({len(combined_jsonl_records)} unique records)")
    for m_name, m_path in per_metric_jsonl_paths:
        print(f"   ├─ [{m_name:<12}] JSONL       : {m_path}")
    print(f"✅ Markdown Report saved to      : {md_path}")
    print(f"✅ CSV Report saved to           : {csv_path}")
    print("=" * 95)


if __name__ == "__main__":
    main()
