# Formosan Whisper ASR Fine-Tuning & Diagnostics Toolkit (`SARC_Rookie_Code`)

台灣原住民族語 **Whisper Large V3 Turbo** 多卡微調、串流 JSONL 推論評測與錯誤診斷工具箱。

> **歷史版本說明**：本倉庫最初衍生自 NYCU ML2025 HW3 台語 ASR 作業（Ethan 學長留下來的原始腳本、舊版 `README.md` 與資料）。所有原始文件與歷史實作皆完整保留於 **`ethan` 分支**；`main` 分支則專注於族語多語種／單語種 Whisper 微調與診斷流程。

---

## 專案結構

```text
SARC_Rookie_Code/
├── train.py                  # 多 GPU Whisper Full-FT 主程式（支援 --config YAML + CLI 覆寫）
├── eval.py                   # 多 GPU 串流 JSONL 推論與逐筆 MER/WER/CER 評測（支援斷點續傳）
├── mer.py                    # 核心 WER / CER / MER 與逐字 diff 計算模組
├── configs/
│   ├── default.yaml          # 標準訓練與評測設定範本（預留 LoRA 擴充結構）
│   └── smoke_test.yaml       # 5-step 快速冒煙測試設定（openai/whisper-tiny）
├── scripts/
│   ├── run_train.sh          # 單卡／多卡 torchrun 訓練啟動腳本
│   ├── run_eval.sh           # eval.py 啟動腳本
│   └── run_eval_csv.sh       # 舊版單卡 CSV 推論與 mer.py 評測啟動腳本
├── tools/
│   ├── mark_jsonl.py         # 標記 5 項異常指標（cps, ref_cer, ins_ratio, gzip_ratio, is_loop）
│   ├── analyze_lang.py       # 依語種匯出 Top-N 最差樣本報表（JSONL / Markdown / CSV）
│   ├── web_inspector.py      # FastAPI 網頁逐字 diff + 音檔播放檢視器
│   ├── plot_loss.py          # 從 trainer_state.json 繪製 Train / Eval Loss 曲線
│   ├── inference.py          # 單檔或麥克風即時測試推論
│   └── inference_all.py      # 單卡 JSONL -> transcriptions.csv 推論工具
├── requirements.txt
└── README.md
```

---

## 環境安裝

建議使用 Python >= 3.10（例如 `whisper_ft` conda 環境）：

```bash
pip install -r requirements.txt
```

---

## 輸入資料格式（JSONL）

訓練與評測皆以標準 UTF-8 JSON Lines 作為輸入（如 `train.jsonl` / `dev.jsonl` / `test.jsonl`），每行包含以下欄位：

```json
{"audio_path": "/path/to/audio.wav", "clean_text": "muwi nanak su ku", "lang": "trv", "duration": 2.84}
```

- `audio_path`：音訊檔路徑（讀取時自動轉單聲道並重採樣至 16 kHz）。
- `clean_text`：經文字正規化後的標準目標轉寫。
- `lang`：語種代碼（供 `eval.py` 與 `analyze_lang.py` 分語種統計與過濾）。

---

## Quickstart

### 1. 設定檔與參數覆寫

建議先複製一份本機設定檔（已被 `.gitignore` 忽略），再依需求修改資料與輸出路徑：

```bash
cp configs/default.yaml configs/local.yaml
```

所有參數皆可透過 YAML 設定並由 CLI 直接覆寫（**CLI 優先於 YAML**）：

```bash
python train.py --config configs/local.yaml --learning_rate 5e-6 --epochs 4
```

### 2. Smoke Test（5 步快速驗證）

用來快速確認環境套件、自訂語言 token (`<|formosan|>`) embedding 擴充與 checkpoint 儲存皆正常：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/smoke_test.yaml \
  --data_dir /path/to/your/splits
```

若想拉長到 60 步觀察收斂曲線：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/smoke_test.yaml \
  --data_dir /path/to/your/splits \
  --max_train_samples 1000 \
  --max_eval_samples 200 \
  --max_steps 60 \
  --eval_steps 15 \
  --save_steps 15 \
  --output_dir ./outputs/smoke-test-60steps
```

### 3. 正式多卡訓練（8-GPU `torchrun`）

建議搭配 `tmux` 於背景執行：

```bash
tmux new -s whisper_ft

GPUS="0,1,2,3,4,5,6,7" CONFIG="configs/local.yaml" \
  ./scripts/run_train.sh > train.log 2>&1 &
```

或直接呼叫 `torchrun`：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 \
  train.py --config configs/local.yaml > train.log 2>&1 &
```

> 若需要關閉自動從最新 checkpoint 續訓，可加上 `--no_resume_from_checkpoint`；若要開啟訓練時動態 SpecAugment，請加上 `--use_spec_augment`。

### 4. 多卡 JSONL 推論與評測（`eval.py`）

支援多卡分片平行推論、斷點續傳與依語種計算整體／各語種 WER / CER / MER：

```bash
# 8-GPU 推論整份測試集
python eval.py \
  --config configs/local.yaml \
  --gpus 0,1,2,3,4,5,6,7 \
  --model_path ./outputs/whisper-formosan/final_model \
  --jsonl_file /path/to/test.jsonl

# 只針對特定語種推論（例如 ami 與 trv）
python eval.py \
  --model_path ./outputs/whisper-formosan/final_model \
  --jsonl_file /path/to/test.jsonl \
  --language_group "ami,trv" \
  --gpus 0,1

# 僅從既有的 inferenced.jsonl 重新統計摘要 CSV（不重跑推論）
python eval.py \
  --eval_only \
  --output_jsonl ./eval_outputs/test_inferenced.jsonl
```

---

## 錯誤診斷與訓練視覺化工具（`tools/`）

### 1. 診斷資料流：`eval.py` → `mark_jsonl.py` → `analyze_lang.py` → `web_inspector.py`

```bash
# Step 1: 標記 5 項異常指標（cps, ref_cer, ins_ratio, gzip_ratio, is_loop）
python tools/mark_jsonl.py --input_jsonl ./eval_outputs/test_inferenced.jsonl

# Step 2: 匯出指定語種 Top-20 最差樣本報表
python tools/analyze_lang.py --jsonl_file ./eval_outputs/test_inferenced_mark.jsonl --lang trv --top_n 20

# Step 3: 啟動 FastAPI 網頁檢視器（可邊聽音檔邊看逐字紅綠 diff）
python tools/web_inspector.py --jsonl_file ./eval_outputs/test_inferenced_mark.jsonl --port 8080
```

### 2. 繪製 Loss 曲線與即時監控

Training 完成或存檔後，可直接從 `trainer_state.json` 繪製訓練／驗證 Loss 曲線：

```bash
python tools/plot_loss.py --model_path ./outputs/whisper-formosan/final_model
```

若需要即時圖表（TensorBoard / Weights & Biases），可將 `train.py` 中 `TrainingArguments` 的 `report_to="none"` 改為 `"tensorboard"` 或 `"wandb"`：

```bash
tensorboard --logdir ./outputs/whisper-formosan/runs --port 6006
```

### 3. 單檔／麥克風測試

```bash
python tools/inference.py --model_path ./outputs/whisper-formosan/final_model --audio_path sample.wav
```
