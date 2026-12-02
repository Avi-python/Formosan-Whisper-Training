#!/usr/bin/env python3
import os
import json
import time
import glob
import mimetypes
import argparse
from collections import Counter
from difflib import SequenceMatcher
from typing import Optional, List, Dict, Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from pydantic import BaseModel


# ===================== Diff & Text Utilities =====================
def compute_word_diff(ref: str, hyp: str) -> List[Dict[str, str]]:
    """
    Compute structured word-level diff ops between reference and hypothesis
    for color-coded frontend rendering.
    Returns list of dicts: {"type": "equal"|"sub"|"del"|"ins", "ref": ..., "hyp": ...}
    """
    ref_words = ref.split()
    hyp_words = hyp.split()
    matcher = SequenceMatcher(None, ref_words, hyp_words)
    ops = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for w in ref_words[i1:i2]:
                ops.append({"type": "equal", "ref": w, "hyp": w})
        elif tag == "replace":
            rw_slice = ref_words[i1:i2]
            hw_slice = hyp_words[j1:j2]
            min_len = min(len(rw_slice), len(hw_slice))
            for rw, hw in zip(rw_slice[:min_len], hw_slice[:min_len]):
                ops.append({"type": "sub", "ref": rw, "hyp": hw})
            for rw in rw_slice[min_len:]:
                ops.append({"type": "del", "ref": rw, "hyp": ""})
            for hw in hw_slice[min_len:]:
                ops.append({"type": "ins", "ref": "", "hyp": hw})
        elif tag == "delete":
            for rw in ref_words[i1:i2]:
                ops.append({"type": "del", "ref": rw, "hyp": ""})
        elif tag == "insert":
            for hw in hyp_words[j1:j2]:
                ops.append({"type": "ins", "ref": "", "hyp": hw})
    return ops


# ===================== Lightweight Offset Indexer =====================
class JSONLIndexEngine:
    """
    Indexes any arbitrary .jsonl file by storing byte offsets and compact filter/sort keys
    in memory. Supports O(1) random record retrieval on 750,000+ records while staying
    completely decoupled from specific schemas (works on raw datasets or inferenced outputs).
    """

    def __init__(self):
        self.jsonl_path: str = ""
        self.entries: List[Dict[str, Any]] = []
        self.record_idx_to_pos: Dict[int, int] = {}
        self.lang_counts: Counter = Counter()
        self.corpus_counts: Counter = Counter()
        self.dialect_counts: Counter = Counter()
        self.status_counts: Counter = Counter()
        self.detected_fields: set = set()
        self.has_prediction: bool = False
        self.has_metrics: bool = False
        self.has_stage2: bool = False
        self.load_time_sec: float = 0.0

    def load_file(self, path: str):
        path = os.path.abspath(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"JSONL file not found: {path}")

        t0 = time.time()
        entries = []
        idx_map = {}
        lang_c = Counter()
        corpus_c = Counter()
        dialect_c = Counter()
        status_c = Counter()
        fields = set()
        has_pred = False
        has_met = False
        has_s2 = False

        print(f"📂 Indexing JSONL file: {path} ...")
        with open(path, "rb") as f:
            line_num = 0
            while True:
                offset = f.tell()
                raw_line = f.readline()
                if not raw_line:
                    break
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped.decode("utf-8"))
                except Exception:
                    continue

                if line_num < 50:
                    fields.update(obj.keys())

                rec_idx = int(obj.get("index", line_num))
                lang = str(obj.get("lang") or obj.get("language_id") or "").strip()
                corpus = str(obj.get("corpus") or "").strip()
                dialect = str(obj.get("dialect") or "").strip()
                filter_status = str(obj.get("filter_status") or "").strip()
                duration = float(obj.get("duration") or 0.0)

                if "prediction" in obj:
                    has_pred = True
                if "wer" in obj or "mer" in obj or "cer" in obj:
                    has_met = True
                if "ref_cer" in obj or "filter_status" in obj:
                    has_s2 = True

                wer = float(obj["wer"]) if obj.get("wer") is not None else -1.0
                cer = float(obj["cer"]) if obj.get("cer") is not None else -1.0
                mer = float(obj["mer"]) if obj.get("mer") is not None else -1.0
                cps = float(obj["cps"]) if obj.get("cps") is not None else -1.0
                ref_cer = float(obj["ref_cer"]) if obj.get("ref_cer") is not None else -1.0
                ins_ratio = float(obj["ins_ratio"]) if obj.get("ins_ratio") is not None else -1.0
                gzip_ratio = float(obj["gzip_ratio"]) if obj.get("gzip_ratio") is not None else 0.0
                is_loop = bool(obj.get("is_loop", False))

                s = int(obj.get("substitutions") or 0)
                d = int(obj.get("deletions") or 0)
                i = int(obj.get("insertions") or 0)
                h = int(obj.get("hits") or 0)
                total_err = s + d + i if has_met else 0
                ref_words = int(
                    obj.get("ref_words")
                    or (h + s + d)
                    or len(str(obj.get("clean_text") or obj.get("text") or "").split())
                )

                if lang:
                    lang_c[lang] += 1
                if corpus:
                    corpus_c[corpus] += 1
                if dialect:
                    dialect_c[dialect] += 1
                if filter_status:
                    status_c[filter_status] += 1

                pos = len(entries)
                idx_map[rec_idx] = pos
                entries.append({
                    "pos": pos,
                    "offset": offset,
                    "index": rec_idx,
                    "lang": lang,
                    "corpus": corpus,
                    "dialect": dialect,
                    "filter_status": filter_status,
                    "duration": duration,
                    "wer": wer,
                    "cer": cer,
                    "mer": mer,
                    "cps": cps,
                    "ref_cer": ref_cer,
                    "ins_ratio": ins_ratio,
                    "gzip_ratio": gzip_ratio,
                    "is_loop": is_loop,
                    "total_errors": total_err,
                    "insertions": i,
                    "deletions": d,
                    "ref_words": ref_words,
                })
                line_num += 1

        self.jsonl_path = path
        self.entries = entries
        self.record_idx_to_pos = idx_map
        self.lang_counts = lang_c
        self.corpus_counts = corpus_c
        self.dialect_counts = dialect_c
        self.status_counts = status_c
        self.detected_fields = fields
        self.has_prediction = has_pred
        self.has_metrics = has_met
        self.has_stage2 = has_s2
        self.load_time_sec = time.time() - t0
        print(
            f"✅ Indexed {len(self.entries):,} records in {self.load_time_sec:.2f}s "
            f"(has_prediction={self.has_prediction}, has_metrics={self.has_metrics}, has_stage2={self.has_stage2})"
        )

    def read_record_at_offset(self, offset: int, fallback_index: int = 0) -> Dict[str, Any]:
        with open(self.jsonl_path, "rb") as f:
            f.seek(offset)
            raw_line = f.readline()
            obj = json.loads(raw_line.decode("utf-8"))

        if "index" not in obj:
            obj["index"] = fallback_index

        ref = str(
            obj.get("clean_text")
            if obj.get("clean_text") is not None
            else (obj.get("text") if obj.get("text") is not None else obj.get("ground_truth", ""))
        ).strip()
        obj["_display_ref"] = ref

        if "prediction" in obj and obj.get("prediction") is not None:
            hyp = str(obj.get("prediction") or "").strip()
            obj["_display_hyp"] = hyp
            obj["_word_diff"] = compute_word_diff(ref, hyp)
        else:
            obj["_display_hyp"] = None
            obj["_word_diff"] = []

        return obj


ENGINE = JSONLIndexEngine()
app = FastAPI(title="Formosan JSONL & Audio Inspector")


class SwitchFileRequest(BaseModel):
    jsonl_path: str


def discover_candidate_jsonl_files() -> List[str]:
    candidates = []
    search_patterns = [
        "/nfs/DGX2/Workspace/avi/fb_nchc/*.jsonl",
        "/nfs/DGX2/Workspace/avi/fb_nchc/splits/*.jsonl",
        "/mnt/usr1/avi/Projects/formosan/SARC_Rookie_Code/eval_outputs/*.jsonl",
        "/mnt/usr1/avi/Projects/formosan/SARC_Rookie_Code/eval_outputs/stage2_filter/*.jsonl",
    ]
    for pat in search_patterns:
        for p in sorted(glob.glob(pat)):
            if os.path.isfile(p) and not p.endswith(".tmp"):
                candidates.append(os.path.abspath(p))
    if ENGINE.jsonl_path and ENGINE.jsonl_path not in candidates:
        candidates.insert(0, ENGINE.jsonl_path)
    return candidates


# ===================== REST API Endpoints =====================
@app.get("/api/info")
def get_info():
    return {
        "jsonl_path": ENGINE.jsonl_path,
        "total_records": len(ENGINE.entries),
        "load_time_sec": round(ENGINE.load_time_sec, 2),
        "has_prediction": ENGINE.has_prediction,
        "has_metrics": ENGINE.has_metrics,
        "has_stage2": ENGINE.has_stage2,
        "detected_fields": sorted(ENGINE.detected_fields),
        "languages": [
            {"id": k, "count": v}
            for k, v in sorted(ENGINE.lang_counts.items(), key=lambda x: (-x[1], x[0]))
        ],
        "corpora": [
            {"id": k, "count": v}
            for k, v in sorted(ENGINE.corpus_counts.items(), key=lambda x: (-x[1], x[0]))
        ],
        "dialects": [
            {"id": k, "count": v}
            for k, v in sorted(ENGINE.dialect_counts.items(), key=lambda x: (-x[1], x[0]))
        ],
        "statuses": [
            {"id": k, "count": v}
            for k, v in sorted(ENGINE.status_counts.items(), key=lambda x: (-x[1], x[0]))
        ],
        "candidate_files": discover_candidate_jsonl_files(),
    }


@app.post("/api/switch_file")
def switch_file(req: SwitchFileRequest):
    path = req.jsonl_path.strip()
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=400, detail=f"File not found: {path}")
    try:
        ENGINE.load_file(path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return get_info()


@app.get("/api/records")
def get_records(
    lang: str = Query("all"),
    corpus: str = Query("all"),
    dialect: str = Query("all"),
    filter_status: str = Query("all"),
    sort_by: str = Query("index_asc"),
    min_ref_words: int = Query(0),
    min_wer: Optional[float] = Query(None),
    max_wer: Optional[float] = Query(None),
    min_cer: Optional[float] = Query(None),
    max_cer: Optional[float] = Query(None),
    min_cps: Optional[float] = Query(None),
    max_cps: Optional[float] = Query(None),
    min_ref_cer: Optional[float] = Query(None),
    max_ref_cer: Optional[float] = Query(None),
    min_ins_ratio: Optional[float] = Query(None),
    max_ins_ratio: Optional[float] = Query(None),
    min_gzip_ratio: Optional[float] = Query(None),
    max_gzip_ratio: Optional[float] = Query(None),
    is_loop: str = Query("all"),
    record_index: Optional[int] = Query(None),
    search: str = Query(""),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
):
    # Direct O(1) lookup if record_index is specified
    if record_index is not None:
        pos = ENGINE.record_idx_to_pos.get(record_index)
        if pos is None:
            return {"total": 0, "page": 1, "page_size": page_size, "records": []}
        entry = ENGINE.entries[pos]
        rec = ENGINE.read_record_at_offset(entry["offset"], entry["index"])
        return {"total": 1, "page": 1, "page_size": page_size, "records": [rec]}

    filtered = ENGINE.entries
    if lang and lang != "all":
        filtered = [e for e in filtered if e["lang"] == lang]
    if corpus and corpus != "all":
        filtered = [e for e in filtered if e["corpus"] == corpus]
    if dialect and dialect != "all":
        filtered = [e for e in filtered if e["dialect"] == dialect]
    if filter_status and filter_status != "all":
        filtered = [e for e in filtered if e["filter_status"] == filter_status]
    if min_ref_words > 0:
        filtered = [e for e in filtered if e["ref_words"] >= min_ref_words]
    if min_wer is not None:
        filtered = [e for e in filtered if e["wer"] >= min_wer and e["wer"] >= 0.0]
    if max_wer is not None:
        filtered = [e for e in filtered if 0.0 <= e["wer"] <= max_wer]
    if min_cer is not None:
        filtered = [e for e in filtered if e["cer"] >= min_cer and e["cer"] >= 0.0]
    if max_cer is not None:
        filtered = [e for e in filtered if 0.0 <= e["cer"] <= max_cer]

    # 5-Indicator Multi-Selection Filters (cps, ref_cer, ins_ratio, gzip_ratio, is_loop)
    if min_cps is not None:
        filtered = [e for e in filtered if e["cps"] >= min_cps]
    if max_cps is not None:
        filtered = [e for e in filtered if 0.0 <= e["cps"] <= max_cps]
    if min_ref_cer is not None:
        filtered = [e for e in filtered if e["ref_cer"] >= min_ref_cer]
    if max_ref_cer is not None:
        filtered = [e for e in filtered if 0.0 <= e["ref_cer"] <= max_ref_cer]
    if min_ins_ratio is not None:
        filtered = [e for e in filtered if e["ins_ratio"] >= min_ins_ratio]
    if max_ins_ratio is not None:
        filtered = [e for e in filtered if 0.0 <= e["ins_ratio"] <= max_ins_ratio]
    if min_gzip_ratio is not None:
        filtered = [e for e in filtered if e["gzip_ratio"] >= min_gzip_ratio]
    if max_gzip_ratio is not None:
        filtered = [e for e in filtered if 0.0 <= e["gzip_ratio"] <= max_gzip_ratio]
    if is_loop == "true":
        filtered = [e for e in filtered if e["is_loop"] is True]
    elif is_loop == "false":
        filtered = [e for e in filtered if e["is_loop"] is False]

    # Sort before pagination
    if sort_by == "ref_cer_desc":
        filtered = sorted(filtered, key=lambda e: (e["ref_cer"], e["ins_ratio"], e["total_errors"]), reverse=True)
    elif sort_by == "ins_ratio_desc":
        filtered = sorted(filtered, key=lambda e: (e["ins_ratio"], e["ref_cer"], e["total_errors"]), reverse=True)
    elif sort_by == "cps_desc":
        filtered = sorted(filtered, key=lambda e: e["cps"], reverse=True)
    elif sort_by == "cps_asc":
        filtered = sorted(filtered, key=lambda e: e["cps"] if e["cps"] >= 0 else 999999.0)
    elif sort_by == "gzip_ratio_desc":
        filtered = sorted(filtered, key=lambda e: e["gzip_ratio"], reverse=True)
    elif sort_by == "total_errors_desc":
        filtered = sorted(filtered, key=lambda e: (e["total_errors"], e["wer"], e["ref_words"]), reverse=True)
    elif sort_by == "insertions_desc":
        filtered = sorted(filtered, key=lambda e: (e["insertions"], e["total_errors"], e["wer"]), reverse=True)
    elif sort_by == "deletions_desc":
        filtered = sorted(filtered, key=lambda e: (e["deletions"], e["total_errors"], e["wer"]), reverse=True)
    elif sort_by == "wer_desc":
        filtered = sorted(filtered, key=lambda e: (e["wer"], e["total_errors"], e["ref_words"]), reverse=True)
    elif sort_by == "cer_desc":
        filtered = sorted(filtered, key=lambda e: (e["cer"], e["total_errors"]), reverse=True)
    elif sort_by == "mer_desc":
        filtered = sorted(filtered, key=lambda e: (e["mer"], e["total_errors"], e["ref_words"]), reverse=True)
    elif sort_by == "duration_desc":
        filtered = sorted(filtered, key=lambda e: e["duration"], reverse=True)
    elif sort_by == "duration_asc":
        filtered = sorted(filtered, key=lambda e: e["duration"])
    elif sort_by == "index_desc":
        filtered = sorted(filtered, key=lambda e: e["index"], reverse=True)
    elif sort_by == "index_asc":
        filtered = sorted(filtered, key=lambda e: e["index"])
    else:
        # file_order: preserve exact line order in the loaded .jsonl file
        pass

    search_q = search.strip().lower()
    if not search_q:
        total = len(filtered)
        start = (page - 1) * page_size
        end = start + page_size
        page_entries = filtered[start:end]
        records = [ENGINE.read_record_at_offset(e["offset"], e["index"]) for e in page_entries]
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "records": records,
        }
    else:
        # Stream search through filtered candidates (capped at 500 matches for speed)
        matched_records = []
        max_matches = 500
        start = (page - 1) * page_size
        end = start + page_size
        with open(ENGINE.jsonl_path, "rb") as f:
            for e in filtered:
                f.seek(e["offset"])
                raw_line = f.readline().decode("utf-8", errors="ignore")
                if search_q in raw_line.lower():
                    matched_records.append(e)
                    if len(matched_records) >= max_matches:
                        break
        total = len(matched_records)
        page_entries = matched_records[start:end]
        records = [ENGINE.read_record_at_offset(e["offset"], e["index"]) for e in page_entries]
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "records": records,
            "search_capped": total >= max_matches,
        }


@app.get("/api/audio")
def stream_audio(path: str = Query(..., description="Absolute path to audio file")):
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Audio file not found: {path}")
    mime_type, _ = mimetypes.guess_type(path)
    return FileResponse(path, media_type=mime_type or "audio/wav")


# ===================== Single-Page Application HTML =====================
FRONTEND_HTML = r"""<!DOCTYPE html>
<html lang="en" class="bg-slate-950 text-slate-100">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>JSONL Audio & ASR Inspector</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #0f172a; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #475569; }
  </style>
</head>
<body class="min-h-screen flex flex-col font-sans antialiased">

  <!-- Top Header & Dataset Switcher -->
  <header class="bg-slate-900 border-b border-slate-800 px-6 py-3 flex flex-wrap items-center justify-between gap-4 sticky top-0 z-30">
    <div class="flex items-center gap-3">
      <div class="w-3 h-3 rounded-full bg-emerald-400 animate-pulse"></div>
      <h1 class="text-lg font-bold tracking-tight text-white">Formosan JSONL & Audio Inspector</h1>
      <span id="badgeTotal" class="text-xs bg-slate-800 text-slate-300 px-2.5 py-1 rounded-full border border-slate-700">Loading...</span>
    </div>

    <div class="flex items-center gap-2 flex-1 max-w-2xl">
      <select id="candidateSelect" class="bg-slate-800 text-xs text-slate-200 border border-slate-700 rounded px-2.5 py-1.5 max-w-xs truncate" title="Quick switch discovered JSONL files">
        <option value="">-- Discovered JSONL Files --</option>
      </select>
      <input id="customPathInput" type="text" placeholder="/path/to/any_dataset.jsonl"
             class="flex-1 bg-slate-950 text-xs text-slate-200 border border-slate-700 rounded px-3 py-1.5 focus:outline-none focus:border-indigo-500 font-mono" />
      <button id="btnLoadFile" class="bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium px-3 py-1.5 rounded transition">
        Load JSONL
      </button>
      <button id="btnExportFlags" class="bg-amber-600 hover:bg-amber-500 text-white text-xs font-medium px-3 py-1.5 rounded transition flex items-center gap-1">
        <span>★ Flagged (<span id="flagCount">0</span>)</span>
      </button>
    </div>
  </header>

  <!-- Filter & Sorting Bar -->
  <section class="bg-slate-900/70 border-b border-slate-800 px-6 py-3 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 items-end">
    <div>
      <label class="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">Language (lang)</label>
      <select id="filterLang" class="w-full bg-slate-950 text-xs border border-slate-700 rounded px-2.5 py-1.5 text-slate-100">
        <option value="all">All Languages</option>
      </select>
    </div>
    <div>
      <label class="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">Corpus</label>
      <select id="filterCorpus" class="w-full bg-slate-950 text-xs border border-slate-700 rounded px-2.5 py-1.5 text-slate-100">
        <option value="all">All Corpora</option>
      </select>
    </div>
    <div>
      <label class="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">Dialect</label>
      <select id="filterDialect" class="w-full bg-slate-950 text-xs border border-slate-700 rounded px-2.5 py-1.5 text-slate-100">
        <option value="all">All Dialects</option>
      </select>
    </div>
    <div>
      <label class="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">Sort By</label>
      <select id="sortBy" class="w-full bg-slate-950 text-xs border border-slate-700 rounded px-2.5 py-1.5 text-slate-100">
        <option value="file_order">File Order (As-Is in JSONL)</option>
        <option value="ref_cer_desc">ref_cer (S+D)/N ↓</option>
        <option value="ins_ratio_desc">ins_ratio (I/N) ↓</option>
        <option value="cps_desc">CPS (Highest) ↓</option>
        <option value="cps_asc">CPS (Lowest) ↑</option>
        <option value="gzip_ratio_desc">gzip_ratio (Loop) ↓</option>
        <option value="total_errors_desc">Total Errors (S+D+I) ↓</option>
        <option value="insertions_desc">Insertions (Loops/Halluc.) ↓</option>
        <option value="deletions_desc">Deletions (Missed Speech) ↓</option>
        <option value="wer_desc">WER (High → Low) ↓</option>
        <option value="cer_desc">CER (High → Low) ↓</option>
        <option value="mer_desc">MER (High → Low) ↓</option>
        <option value="index_asc">Record Index (0 → N) ↑</option>
        <option value="duration_desc">Duration (Longest) ↓</option>
        <option value="duration_asc">Duration (Shortest) ↑</option>
      </select>
    </div>
    <div>
      <label class="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">Min Ref Words</label>
      <input id="minRefWords" type="number" min="0" value="0"
             class="w-full bg-slate-950 text-xs border border-slate-700 rounded px-2.5 py-1.5 text-slate-100" />
    </div>
    <div>
      <label class="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">Jump to Index #</label>
      <input id="jumpIndex" type="number" min="0" placeholder="e.g. 631371"
             class="w-full bg-slate-950 text-xs border border-slate-700 rounded px-2.5 py-1.5 text-slate-100 font-mono" />
    </div>
    <div class="col-span-2 flex gap-2">
      <div class="flex-1">
        <label class="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">Text / Path Search</label>
        <input id="searchInput" type="text" placeholder="Search text, prediction, translation..."
               class="w-full bg-slate-950 text-xs border border-slate-700 rounded px-2.5 py-1.5 text-slate-100" />
      </div>
      <button id="btnApplyFilters" class="bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold px-4 py-1.5 rounded h-[30px] self-end transition">
        Apply
      </button>
    </div>
  </section>

  <!-- Metric & Indicator Interval Bar (WER, CER, CPS, ref_cer, ins_ratio, gzip_ratio, is_loop) -->
  <section class="bg-slate-900/40 border-b border-slate-800 px-6 py-2.5 flex flex-wrap items-end gap-4">
    <!-- wer interval -->
    <div class="flex flex-col">
      <label class="text-[11px] font-mono text-amber-400 mb-1">wer [min, max]</label>
      <div class="flex items-center gap-1">
        <input id="minWer" type="number" step="0.01" placeholder="min (e.g. 0.0)"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-amber-500 focus:outline-none" />
        <span class="text-slate-500 text-xs">~</span>
        <input id="maxWer" type="number" step="0.01" placeholder="max (e.g. 0.5)"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-amber-500 focus:outline-none" />
      </div>
    </div>

    <!-- cer interval -->
    <div class="flex flex-col">
      <label class="text-[11px] font-mono text-cyan-400 mb-1">cer [min, max]</label>
      <div class="flex items-center gap-1">
        <input id="minCer" type="number" step="0.01" placeholder="min (e.g. 0.0)"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-cyan-500 focus:outline-none" />
        <span class="text-slate-500 text-xs">~</span>
        <input id="maxCer" type="number" step="0.01" placeholder="max (e.g. 0.3)"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-cyan-500 focus:outline-none" />
      </div>
    </div>

    <!-- cps interval -->
    <div class="flex flex-col">
      <label class="text-[11px] font-mono text-indigo-400 mb-1">cps [min, max]</label>
      <div class="flex items-center gap-1">
        <input id="minCps" type="number" step="0.1" placeholder="min"
               class="w-20 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-indigo-500 focus:outline-none" />
        <span class="text-slate-500 text-xs">~</span>
        <input id="maxCps" type="number" step="0.1" placeholder="max"
               class="w-20 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-indigo-500 focus:outline-none" />
      </div>
    </div>

    <!-- ref_cer interval -->
    <div class="flex flex-col">
      <label class="text-[11px] font-mono text-rose-400 mb-1">ref_cer [min, max]</label>
      <div class="flex items-center gap-1">
        <input id="minRefCer" type="number" step="0.01" placeholder="min (e.g. 0.3)"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-rose-500 focus:outline-none" />
        <span class="text-slate-500 text-xs">~</span>
        <input id="maxRefCer" type="number" step="0.01" placeholder="max (e.g. 1.0)"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-rose-500 focus:outline-none" />
      </div>
    </div>

    <!-- ins_ratio interval -->
    <div class="flex flex-col">
      <label class="text-[11px] font-mono text-emerald-400 mb-1">ins_ratio [min, max]</label>
      <div class="flex items-center gap-1">
        <input id="minInsRatio" type="number" step="0.01" placeholder="min (e.g. 0.5)"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-emerald-500 focus:outline-none" />
        <span class="text-slate-500 text-xs">~</span>
        <input id="maxInsRatio" type="number" step="0.01" placeholder="max"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-emerald-500 focus:outline-none" />
      </div>
    </div>

    <!-- gzip_ratio interval -->
    <div class="flex flex-col">
      <label class="text-[11px] font-mono text-purple-400 mb-1">gzip_ratio [min, max]</label>
      <div class="flex items-center gap-1">
        <input id="minGzipRatio" type="number" step="0.1" placeholder="min (e.g. 2.4)"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-purple-500 focus:outline-none" />
        <span class="text-slate-500 text-xs">~</span>
        <input id="maxGzipRatio" type="number" step="0.1" placeholder="max"
               class="w-24 bg-slate-950 text-xs border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono focus:border-purple-500 focus:outline-none" />
      </div>
    </div>

    <!-- is_loop click on/off buttons -->
    <div class="flex flex-col">
      <label class="text-[11px] font-mono text-amber-400 mb-1">is_loop (Click On/Off)</label>
      <div class="flex items-center gap-1.5">
        <button id="btnLoopTrue" type="button" onclick="toggleLoopFilter('true')"
                class="px-2.5 py-1 rounded text-xs font-mono border transition bg-slate-950 text-slate-400 border-slate-700 hover:border-amber-600">
          is_loop: True
        </button>
        <button id="btnLoopFalse" type="button" onclick="toggleLoopFilter('false')"
                class="px-2.5 py-1 rounded text-xs font-mono border transition bg-slate-950 text-slate-400 border-slate-700 hover:border-slate-500">
          is_loop: False
        </button>
      </div>
    </div>

    <!-- Clear Indicators Button -->
    <div class="flex items-center gap-2 ml-auto">
      <button id="btnResetIndicators" type="button" onclick="resetIndicatorFilters()"
              class="px-3 py-1 rounded text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition">
        Clear Indicators
      </button>
    </div>
  </section>

  <!-- Main Split View: Left Record List + Right Detailed Audio & Diff Inspector -->
  <main class="flex-1 grid grid-cols-1 lg:grid-cols-12 overflow-hidden">

    <!-- Left Column: Paginated Record List (5 cols) -->
    <div class="lg:col-span-5 border-r border-slate-800 flex flex-col h-[calc(100vh-125px)]">
      <div class="px-4 py-2.5 bg-slate-900/50 border-b border-slate-800 flex items-center justify-between text-xs text-slate-400">
        <span id="resultsSummary">Showing 0 records</span>
        <div class="flex items-center gap-1.5">
          <button id="btnPrevPage" class="px-2 py-1 bg-slate-800 hover:bg-slate-700 rounded text-slate-200 disabled:opacity-40">&larr; Prev</button>
          <span id="pageIndicator" class="px-2 font-mono">Page 1</span>
          <button id="btnNextPage" class="px-2 py-1 bg-slate-800 hover:bg-slate-700 rounded text-slate-200 disabled:opacity-40">Next &rarr;</button>
        </div>
      </div>

      <div id="recordList" class="flex-1 overflow-y-auto divide-y divide-slate-800/70"></div>
    </div>

    <!-- Right Column: Active Record Inspector (7 cols) -->
    <div class="lg:col-span-7 flex flex-col h-[calc(100vh-125px)] overflow-y-auto p-6 space-y-5" id="inspectorPane">
      <div class="text-slate-500 text-sm italic">Select a record on the left to inspect audio and transcriptions.</div>
    </div>
  </main>

  <script>
    const state = {
      info: null,
      records: [],
      selectedIdx: 0,
      page: 1,
      pageSize: 20,
      total: 0,
      isLoopFilter: 'all', // 'all' | 'true' | 'false'
      flagged: JSON.parse(localStorage.getItem('formosan_flagged_records') || '{}'),
      autoPlay: false,
    };

    function updateLoopFilterButtons() {
      const btnTrue = document.getElementById('btnLoopTrue');
      const btnFalse = document.getElementById('btnLoopFalse');
      if (state.isLoopFilter === 'true') {
        btnTrue.className = 'px-2.5 py-1 rounded text-xs font-mono font-bold border transition bg-amber-600 text-white border-amber-400 shadow-sm';
        btnFalse.className = 'px-2.5 py-1 rounded text-xs font-mono border transition bg-slate-950 text-slate-400 border-slate-700 hover:border-slate-500';
      } else if (state.isLoopFilter === 'false') {
        btnTrue.className = 'px-2.5 py-1 rounded text-xs font-mono border transition bg-slate-950 text-slate-400 border-slate-700 hover:border-amber-600';
        btnFalse.className = 'px-2.5 py-1 rounded text-xs font-mono font-bold border transition bg-emerald-700 text-white border-emerald-400 shadow-sm';
      } else {
        btnTrue.className = 'px-2.5 py-1 rounded text-xs font-mono border transition bg-slate-950 text-slate-400 border-slate-700 hover:border-amber-600';
        btnFalse.className = 'px-2.5 py-1 rounded text-xs font-mono border transition bg-slate-950 text-slate-400 border-slate-700 hover:border-slate-500';
      }
    }

    function toggleLoopFilter(targetState) {
      // Clicking the already-active state turns it OFF (back to 'all')
      if (state.isLoopFilter === targetState) {
        state.isLoopFilter = 'all';
      } else {
        state.isLoopFilter = targetState;
      }
      updateLoopFilterButtons();
      state.page = 1;
      fetchRecords();
    }

    function resetIndicatorFilters() {
      ['minWer', 'maxWer', 'minCer', 'maxCer', 'minCps', 'maxCps', 'minRefCer', 'maxRefCer', 'minInsRatio', 'maxInsRatio', 'minGzipRatio', 'maxGzipRatio'].forEach(id => {
        document.getElementById(id).value = '';
      });
      state.isLoopFilter = 'all';
      updateLoopFilterButtons();
      state.page = 1;
      fetchRecords();
    }

    function updateFlagCount() {
      document.getElementById('flagCount').textContent = Object.keys(state.flagged).length;
      localStorage.setItem('formosan_flagged_records', JSON.stringify(state.flagged));
    }

    function escapeHtml(str) {
      if (str === null || str === undefined) return '';
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    async function loadDatasetInfo() {
      const res = await fetch('/api/info');
      const info = await res.json();
      state.info = info;

      document.getElementById('customPathInput').value = info.jsonl_path || '';
      document.getElementById('badgeTotal').textContent = `${info.total_records.toLocaleString()} records (${info.load_time_sec}s)`;

      const candSel = document.getElementById('candidateSelect');
      candSel.innerHTML = '<option value="">-- Discovered JSONL Files --</option>';
      (info.candidate_files || []).forEach(p => {
        const opt = document.createElement('option');
        opt.value = p;
        opt.textContent = p.split('/').slice(-2).join('/');
        if (p === info.jsonl_path) opt.selected = true;
        candSel.appendChild(opt);
      });

      const langSel = document.getElementById('filterLang');
      const prevLang = langSel.value;
      langSel.innerHTML = '<option value="all">All Languages</option>';
      (info.languages || []).forEach(l => {
        const opt = document.createElement('option');
        opt.value = l.id;
        opt.textContent = `${l.id} (${l.count.toLocaleString()})`;
        langSel.appendChild(opt);
      });
      if ([...langSel.options].some(o => o.value === prevLang)) langSel.value = prevLang;

      const corpSel = document.getElementById('filterCorpus');
      corpSel.innerHTML = '<option value="all">All Corpora</option>';
      (info.corpora || []).forEach(c => {
        const opt = document.createElement('option');
        opt.value = c.id;
        opt.textContent = `${c.id} (${c.count.toLocaleString()})`;
        corpSel.appendChild(opt);
      });

      const dialSel = document.getElementById('filterDialect');
      const prevDial = dialSel.value;
      dialSel.innerHTML = '<option value="all">All Dialects</option>';
      (info.dialects || []).forEach(d => {
        const opt = document.createElement('option');
        opt.value = d.id;
        opt.textContent = `${d.id} (${d.count.toLocaleString()})`;
        dialSel.appendChild(opt);
      });
      if ([...dialSel.options].some(o => o.value === prevDial)) dialSel.value = prevDial;

      if (!info.has_metrics && !info.has_stage2) {
        document.getElementById('sortBy').value = 'file_order';
      }
      updateFlagCount();
    }

    async function fetchRecords() {
      const lang = document.getElementById('filterLang').value;
      const corpus = document.getElementById('filterCorpus').value;
      const dialect = document.getElementById('filterDialect').value;
      const sortBy = document.getElementById('sortBy').value;
      const minRefWords = document.getElementById('minRefWords').value || 0;
      const jumpIndex = document.getElementById('jumpIndex').value.trim();
      const search = document.getElementById('searchInput').value.trim();

      const params = new URLSearchParams({
        lang,
        corpus,
        dialect,
        sort_by: sortBy,
        min_ref_words: minRefWords,
        is_loop: state.isLoopFilter,
        search,
        page: state.page,
        page_size: state.pageSize,
      });
      if (jumpIndex !== '') {
        params.set('record_index', jumpIndex);
      }

      const numFilters = [
        ['min_wer', 'minWer'],
        ['max_wer', 'maxWer'],
        ['min_cer', 'minCer'],
        ['max_cer', 'maxCer'],
        ['min_cps', 'minCps'],
        ['max_cps', 'maxCps'],
        ['min_ref_cer', 'minRefCer'],
        ['max_ref_cer', 'maxRefCer'],
        ['min_ins_ratio', 'minInsRatio'],
        ['max_ins_ratio', 'maxInsRatio'],
        ['min_gzip_ratio', 'minGzipRatio'],
        ['max_gzip_ratio', 'maxGzipRatio'],
      ];
      for (const [paramKey, inputId] of numFilters) {
        const val = document.getElementById(inputId).value.trim();
        if (val !== '') {
          params.set(paramKey, val);
        }
      }

      const res = await fetch(`/api/records?${params.toString()}`);
      const data = await res.json();
      state.records = data.records || [];
      state.total = data.total || 0;
      state.selectedIdx = 0;

      renderRecordList();
      renderInspector();
    }

    function renderRecordList() {
      const listEl = document.getElementById('recordList');
      const totalPages = Math.max(1, Math.ceil(state.total / state.pageSize));
      document.getElementById('resultsSummary').textContent = `${state.total.toLocaleString()} matching records`;
      document.getElementById('pageIndicator').textContent = `Page ${state.page} / ${totalPages}`;
      document.getElementById('btnPrevPage').disabled = state.page <= 1;
      document.getElementById('btnNextPage').disabled = state.page >= totalPages;

      if (state.records.length === 0) {
        listEl.innerHTML = `<div class="p-6 text-xs text-slate-500 text-center">No matching records found.</div>`;
        return;
      }

      listEl.innerHTML = state.records.map((r, i) => {
        const isSelected = i === state.selectedIdx;
        const isFlagged = Boolean(state.flagged[r.index]);
        const hasMetrics = r.wer !== undefined && r.wer !== null;
        const totalErr = (r.substitutions || 0) + (r.deletions || 0) + (r.insertions || 0);
        const werBadge = hasMetrics
          ? `<span class="px-1.5 py-0.5 rounded text-[11px] font-mono ${r.wer > 0.5 ? 'bg-rose-950 text-rose-300 border border-rose-800' : r.wer > 0 ? 'bg-amber-950 text-amber-300 border border-amber-800' : 'bg-emerald-950 text-emerald-300 border border-emerald-800'}">WER ${(r.wer * 100).toFixed(1)}%</span>`
          : '';
        const errCountBadge = hasMetrics
          ? `<span class="px-1.5 py-0.5 rounded text-[11px] font-mono bg-slate-800 text-slate-300">Err:${totalErr} (S:${r.substitutions||0} D:${r.deletions||0} I:${r.insertions||0})</span>`
          : '';

        const hasStage2 = r.ref_cer !== undefined && r.ref_cer !== null;
        const loopBadge = r.is_loop
          ? `<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-amber-950 text-amber-300 border border-amber-800">LOOP (gz:${Number(r.gzip_ratio||0).toFixed(2)})</span>`
          : '';
        const stage2Badge = hasStage2
          ? `<span class="px-1.5 py-0.5 rounded text-[11px] font-mono bg-indigo-950 text-indigo-200 border border-indigo-800">ref_cer:${(r.ref_cer * 100).toFixed(0)}% ins:${(r.ins_ratio * 100).toFixed(0)}% cps:${Number(r.cps||0).toFixed(1)} gz:${Number(r.gzip_ratio||0).toFixed(2)}</span>`
          : '';

        return `
          <div onclick="selectRecord(${i})"
               class="p-3.5 cursor-pointer transition hover:bg-slate-900/90 ${isSelected ? 'bg-indigo-950/50 border-l-4 border-l-indigo-500' : ''}">
            <div class="flex items-center justify-between gap-2 mb-1.5">
              <div class="flex items-center gap-1.5 flex-wrap">
                <span class="text-xs font-mono font-bold text-indigo-400">#${r.index}</span>
                ${loopBadge}
                ${r.ranking_category ? `<span class="px-1.5 py-0.5 bg-purple-950 text-purple-300 border border-purple-800 rounded text-[10px] font-mono">${escapeHtml(r.ranking_category)} #${r.rank || ''}</span>` : ''}
                ${r.lang ? `<span class="px-1.5 py-0.5 bg-slate-800 text-slate-200 rounded text-[10px] font-semibold">${escapeHtml(r.lang)}</span>` : ''}
                ${r.corpus ? `<span class="px-1.5 py-0.5 bg-slate-800/70 text-slate-400 rounded text-[10px]">${escapeHtml(r.corpus)}</span>` : ''}
                ${r.duration ? `<span class="text-[11px] text-slate-400 font-mono">${Number(r.duration).toFixed(1)}s</span>` : ''}
                ${isFlagged ? `<span class="text-amber-400 text-xs">★</span>` : ''}
              </div>
              <div class="flex items-center gap-1 flex-wrap justify-end">
                ${stage2Badge || errCountBadge}
                ${werBadge}
              </div>
            </div>
            <div class="text-xs text-slate-200 truncate font-medium">${escapeHtml(r._display_ref || '(empty reference)')}</div>
            ${r._display_hyp !== null ? `<div class="text-xs text-slate-400 truncate mt-0.5 font-mono">Hyp: ${escapeHtml(r._display_hyp || '(empty prediction)')}</div>` : ''}
          </div>
        `;
      }).join('');
    }

    function selectRecord(idx) {
      if (idx < 0 || idx >= state.records.length) return;
      state.selectedIdx = idx;
      renderRecordList();
      renderInspector();
    }

    function toggleFlagCurrent() {
      const r = state.records[state.selectedIdx];
      if (!r) return;
      if (state.flagged[r.index]) {
        delete state.flagged[r.index];
      } else {
        const note = prompt('Optional note for this flagged record (e.g., truncated audio, repetition loop):', '');
        if (note === null) return;
        const copy = Object.assign({}, r);
        delete copy._word_diff;
        delete copy._display_ref;
        delete copy._display_hyp;
        copy.flag_note = note;
        state.flagged[r.index] = copy;
      }
      updateFlagCount();
      renderRecordList();
      renderInspector();
    }

    function renderDiffPills(diffOps) {
      if (!diffOps || diffOps.length === 0) return '';
      return diffOps.map(op => {
        if (op.type === 'equal') {
          return `<span class="px-1.5 py-0.5 rounded bg-slate-900 text-slate-200 text-sm">${escapeHtml(op.ref)}</span>`;
        } else if (op.type === 'sub') {
          return `<span class="px-2 py-0.5 rounded bg-amber-950/90 border border-amber-700 text-amber-200 text-sm font-mono" title="Substitution"><del class="text-rose-400 mr-1">${escapeHtml(op.ref)}</del>&rarr; <ins class="no-underline text-amber-200 font-semibold">${escapeHtml(op.hyp)}</ins></span>`;
        } else if (op.type === 'del') {
          return `<span class="px-2 py-0.5 rounded bg-rose-950/90 border border-rose-700 text-rose-300 text-sm font-mono" title="Deleted in prediction">[DEL: ${escapeHtml(op.ref)}]</span>`;
        } else if (op.type === 'ins') {
          return `<span class="px-2 py-0.5 rounded bg-emerald-950/90 border border-emerald-700 text-emerald-300 text-sm font-mono" title="Inserted in prediction">[INS: ${escapeHtml(op.hyp)}]</span>`;
        }
        return '';
      }).join(' ');
    }

    function renderInspector() {
      const pane = document.getElementById('inspectorPane');
      const r = state.records[state.selectedIdx];
      if (!r) {
        pane.innerHTML = `<div class="text-slate-500 text-sm italic">No record selected.</div>`;
        return;
      }

      const isFlagged = Boolean(state.flagged[r.index]);
      const audioUrl = r.audio_path ? `/api/audio?path=${encodeURIComponent(r.audio_path)}` : '';
      const hasMetrics = r.wer !== undefined && r.wer !== null;
      const totalErr = (r.substitutions || 0) + (r.deletions || 0) + (r.insertions || 0);

      // Collect additional custom metadata fields cleanly
      const coreFields = new Set([
        'index', 'audio_path', 'clean_text', 'ortho113_text', 'prediction', 'translation',
        'wer', 'cer', 'mer', 'substitutions', 'deletions', 'insertions', 'hits', 'ref_words',
        'char_edits', 'ref_chars', 'error', '_display_ref', '_display_hyp', '_word_diff'
      ]);
      const extraMeta = Object.entries(r).filter(([k, v]) => !coreFields.has(k) && v !== null && v !== '');

      pane.innerHTML = `
        <!-- Header & Actions -->
        <div class="flex flex-wrap items-center justify-between gap-3 bg-slate-900 p-4 rounded-lg border border-slate-800">
          <div>
            <div class="flex items-center gap-2">
              <span class="text-lg font-bold font-mono text-indigo-400">Record #${r.index}</span>
              ${r.lang ? `<span class="px-2 py-0.5 bg-indigo-950 text-indigo-300 border border-indigo-800 rounded text-xs font-semibold">lang: ${escapeHtml(r.lang)}</span>` : ''}
              ${r.corpus ? `<span class="px-2 py-0.5 bg-slate-800 text-slate-300 rounded text-xs">corpus: ${escapeHtml(r.corpus)}</span>` : ''}
              ${r.dialect ? `<span class="px-2 py-0.5 bg-slate-800 text-slate-300 rounded text-xs">dialect: ${escapeHtml(r.dialect)}</span>` : ''}
              ${r.duration ? `<span class="px-2 py-0.5 bg-slate-800 text-slate-300 rounded text-xs font-mono">${Number(r.duration).toFixed(2)}s</span>` : ''}
            </div>
            <div class="text-xs font-mono text-slate-400 mt-1 break-all">${escapeHtml(r.audio_path || 'No audio_path field')}</div>
          </div>

          <div class="flex items-center gap-2">
            <label class="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer mr-2">
              <input type="checkbox" id="chkAutoPlay" ${state.autoPlay ? 'checked' : ''} onchange="state.autoPlay = this.checked" class="rounded bg-slate-800 border-slate-700" />
              Auto-play on select
            </label>
            <button onclick="toggleFlagCurrent()"
                    class="px-3 py-1.5 rounded text-xs font-semibold border transition ${isFlagged ? 'bg-amber-600 text-white border-amber-500' : 'bg-slate-800 text-slate-200 border-slate-700 hover:bg-slate-700'}">
              ${isFlagged ? '★ Flagged' : '☆ Flag Record (F)'}
            </button>
          </div>
        </div>

        <!-- Audio Player Card -->
        <div class="bg-slate-900 p-4 rounded-lg border border-slate-800 space-y-2">
          <div class="flex items-center justify-between text-xs text-slate-400">
            <span class="font-semibold uppercase tracking-wider text-slate-300">Audio Playback</span>
            <span>Shortcuts: <kbd class="px-1.5 py-0.5 bg-slate-800 rounded">Space</kbd> Play/Pause · <kbd class="px-1.5 py-0.5 bg-slate-800 rounded">J</kbd>/<kbd class="px-1.5 py-0.5 bg-slate-800 rounded">K</kbd> Next/Prev · <kbd class="px-1.5 py-0.5 bg-slate-800 rounded">[</kbd>/<kbd class="px-1.5 py-0.5 bg-slate-800 rounded">]</kbd> Seek ±2s</span>
          </div>
          ${audioUrl
            ? `<audio id="audioPlayer" controls ${state.autoPlay ? 'autoplay' : ''} src="${audioUrl}" class="w-full h-10"></audio>`
            : `<div class="text-xs text-rose-400">No audio file available</div>`
          }
        </div>

        <!-- Indicator Cards (Shown if marked by mark_jsonl.py) -->
        ${r.ref_cer !== undefined && r.ref_cer !== null ? `
          <div class="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-indigo-400 uppercase">cps</div>
              <div class="text-base font-bold font-mono text-white">${Number(r.cps || 0).toFixed(2)} <span class="text-xs font-normal text-slate-400">c/s</span></div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-rose-400 uppercase">ref_cer (S+D)/N</div>
              <div class="text-base font-bold font-mono text-rose-300">${(r.ref_cer * 100).toFixed(2)}% <span class="text-xs font-normal text-slate-400">(${r.ref_cer.toFixed(4)})</span></div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-emerald-400 uppercase">ins_ratio (I/N)</div>
              <div class="text-base font-bold font-mono text-emerald-300">${(r.ins_ratio * 100).toFixed(2)}% <span class="text-xs font-normal text-slate-400">(${r.ins_ratio.toFixed(4)})</span></div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-purple-400 uppercase">gzip_ratio</div>
              <div class="text-base font-bold font-mono text-purple-300">${Number(r.gzip_ratio || 0).toFixed(4)}</div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-amber-400 uppercase">is_loop</div>
              <div class="text-base font-bold font-mono ${r.is_loop ? 'text-amber-300' : 'text-slate-400'}">${r.is_loop ? 'true (Loop)' : 'false'}</div>
            </div>
          </div>
        ` : ''}

        <!-- Error Metric Cards (Only shown if metrics exist in JSONL) -->
        ${hasMetrics ? `
          <div class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5">
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-slate-400 uppercase">WER</div>
              <div class="text-base font-bold font-mono text-white">${(r.wer * 100).toFixed(2)}% <span class="text-xs font-normal text-slate-400">(${r.wer.toFixed(4)})</span></div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-slate-400 uppercase">CER</div>
              <div class="text-base font-bold font-mono text-white">${r.cer !== null && r.cer !== undefined ? (r.cer * 100).toFixed(2) + '%' : 'N/A'}</div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-slate-400 uppercase">MER</div>
              <div class="text-base font-bold font-mono text-white">${r.mer !== null && r.mer !== undefined ? (r.mer * 100).toFixed(2) + '%' : 'N/A'}</div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-slate-400 uppercase">Total Errors</div>
              <div class="text-base font-bold font-mono text-rose-400">${totalErr} <span class="text-xs text-slate-400">/ ${r.ref_words || 0}w</span></div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-amber-400 uppercase">Substitutions</div>
              <div class="text-base font-bold font-mono text-amber-300">${r.substitutions ?? 0}</div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-rose-400 uppercase">Deletions</div>
              <div class="text-base font-bold font-mono text-rose-300">${r.deletions ?? 0}</div>
            </div>
            <div class="bg-slate-900 p-3 rounded-lg border border-slate-800">
              <div class="text-[11px] text-emerald-400 uppercase">Insertions</div>
              <div class="text-base font-bold font-mono text-emerald-300">${r.insertions ?? 0}</div>
            </div>
          </div>
        ` : ''}

        <!-- Ground Truth & Prediction Side-by-Side / Stacked -->
        <div class="grid grid-cols-1 gap-4">
          <div class="bg-slate-900 p-4 rounded-lg border border-slate-800">
            <div class="text-xs uppercase tracking-wider text-indigo-400 font-semibold mb-1.5">Ground Truth (clean_text)</div>
            <div class="text-base text-slate-100 font-mono leading-relaxed select-all">${escapeHtml(r._display_ref || '(empty)')}</div>
            ${r.ortho113_text ? `<div class="mt-2 pt-2 border-t border-slate-800/80 text-xs text-slate-400"><span class="font-semibold text-slate-300">ortho113_text:</span> ${escapeHtml(r.ortho113_text)}</div>` : ''}
            ${r.translation ? `<div class="mt-1 text-xs text-slate-400"><span class="font-semibold text-slate-300">Translation:</span> ${escapeHtml(r.translation)}</div>` : ''}
          </div>

          ${r._display_hyp !== null ? `
            <div class="bg-slate-900 p-4 rounded-lg border border-slate-800">
              <div class="text-xs uppercase tracking-wider text-emerald-400 font-semibold mb-1.5">ASR Prediction (prediction)</div>
              <div class="text-base text-slate-100 font-mono leading-relaxed select-all break-words">${escapeHtml(r._display_hyp || '(empty prediction)')}</div>
            </div>

            <div class="bg-slate-900 p-4 rounded-lg border border-slate-800">
              <div class="flex items-center justify-between mb-2">
                <span class="text-xs uppercase tracking-wider text-amber-400 font-semibold">Word-Level Alignment Diff</span>
                <div class="flex items-center gap-2 text-[11px]">
                  <span class="px-1.5 py-0.5 rounded bg-amber-950 border border-amber-700 text-amber-200">Substitution</span>
                  <span class="px-1.5 py-0.5 rounded bg-rose-950 border border-rose-700 text-rose-300">Deletion</span>
                  <span class="px-1.5 py-0.5 rounded bg-emerald-950 border border-emerald-700 text-emerald-300">Insertion</span>
                </div>
              </div>
              <div class="flex flex-wrap gap-1.5 leading-relaxed">${renderDiffPills(r._word_diff)}</div>
            </div>
          ` : ''}
        </div>

        <!-- Raw JSON & Extra Metadata -->
        <details class="bg-slate-900 rounded-lg border border-slate-800 p-3 text-xs">
          <summary class="cursor-pointer font-semibold text-slate-300">Raw JSONL Fields (${extraMeta.length} extra fields)</summary>
          <pre class="mt-2 p-3 bg-slate-950 rounded overflow-x-auto text-slate-300 font-mono text-[11px]">${escapeHtml(JSON.stringify(Object.fromEntries(Object.entries(r).filter(([k]) => !k.startsWith('_'))), null, 2))}</pre>
        </details>
      `;
    }

    // Event Listeners
    document.getElementById('candidateSelect').addEventListener('change', (e) => {
      if (e.target.value) {
        document.getElementById('customPathInput').value = e.target.value;
      }
    });

    document.getElementById('btnLoadFile').addEventListener('click', async () => {
      const path = document.getElementById('customPathInput').value.trim();
      if (!path) return;
      const btn = document.getElementById('btnLoadFile');
      btn.textContent = 'Indexing...';
      btn.disabled = true;
      try {
        const res = await fetch('/api/switch_file', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ jsonl_path: path }),
        });
        if (!res.ok) {
          const err = await res.json();
          alert('Error loading file: ' + (err.detail || res.statusText));
        } else {
          state.page = 1;
          await loadDatasetInfo();
          await fetchRecords();
        }
      } finally {
        btn.textContent = 'Load JSONL';
        btn.disabled = false;
      }
    });

    document.getElementById('btnApplyFilters').addEventListener('click', () => {
      state.page = 1;
      fetchRecords();
    });

    ['filterLang', 'filterCorpus', 'filterDialect', 'sortBy'].forEach(id => {
      document.getElementById(id).addEventListener('change', () => {
        state.page = 1;
        fetchRecords();
      });
    });

    [
      'searchInput', 'jumpIndex', 'minRefWords',
      'minWer', 'maxWer', 'minCer', 'maxCer',
      'minCps', 'maxCps', 'minRefCer', 'maxRefCer',
      'minInsRatio', 'maxInsRatio', 'minGzipRatio', 'maxGzipRatio'
    ].forEach(id => {
      document.getElementById(id).addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          state.page = 1;
          fetchRecords();
        }
      });
    });

    document.getElementById('btnPrevPage').addEventListener('click', () => {
      if (state.page > 1) {
        state.page--;
        fetchRecords();
      }
    });

    document.getElementById('btnNextPage').addEventListener('click', () => {
      const totalPages = Math.ceil(state.total / state.pageSize);
      if (state.page < totalPages) {
        state.page++;
        fetchRecords();
      }
    });

    document.getElementById('btnExportFlags').addEventListener('click', () => {
      const items = Object.values(state.flagged);
      if (items.length === 0) {
        alert('No records flagged yet. Press "F" or click "Flag Record" while inspecting records.');
        return;
      }
      const jsonlContent = items.map(x => JSON.stringify(x)).join('\n') + '\n';
      const blob = new Blob([jsonlContent], { type: 'application/x-jsonlines' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `flagged_records_${items.length}.jsonl`;
      a.click();
      URL.revokeObjectURL(url);
    });

    // Global Keyboard Shortcuts
    window.addEventListener('keydown', (e) => {
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
      const audio = document.getElementById('audioPlayer');
      if (e.code === 'Space') {
        e.preventDefault();
        if (audio) {
          audio.paused ? audio.play() : audio.pause();
        }
      } else if (e.key === 'j' || e.key === 'J') {
        e.preventDefault();
        selectRecord(Math.min(state.records.length - 1, state.selectedIdx + 1));
      } else if (e.key === 'k' || e.key === 'K') {
        e.preventDefault();
        selectRecord(Math.max(0, state.selectedIdx - 1));
      } else if (e.key === '[') {
        if (audio) audio.currentTime = Math.max(0, audio.currentTime - 2);
      } else if (e.key === ']') {
        if (audio) audio.currentTime = Math.min(audio.duration || 0, audio.currentTime + 2);
      } else if (e.key === 'f' || e.key === 'F') {
        e.preventDefault();
        toggleFlagCurrent();
      }
    });

    // Initialize
    (async () => {
      await loadDatasetInfo();
      await fetchRecords();
    })();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index_page():
    return FRONTEND_HTML


def parse_args():
    default_jsonl = "/nfs/DGX2/Workspace/avi/fb_nchc/fb_nchc_clean_filtered_inferenced_mark.jsonl"
    if not os.path.exists(default_jsonl):
        default_jsonl = "/nfs/DGX2/Workspace/avi/fb_nchc/fb_nchc_clean_filtered_inferenced.jsonl"

    parser = argparse.ArgumentParser(
        description="General-Purpose Decoupled Web Audio & JSONL Inspector"
    )
    parser.add_argument(
        "--jsonl_file",
        type=str,
        default=default_jsonl,
        help="Initial JSONL file to load (can be switched dynamically in the web UI)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host interface to bind (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to serve the web UI on (default: 8080)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ENGINE.load_file(args.jsonl_file)
    print(f"🌐 Starting Web Audio & JSONL Inspector at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
