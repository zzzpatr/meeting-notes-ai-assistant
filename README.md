# Meeting Notes AI Assistant

這是一個本機版會議筆記助手。它可以用 Whisper 將語音轉文字，再用 LLM 整理成摘要、決議與待辦事項；也支援透過 WebSocket 做即時麥克風轉錄。

## 功能

- Streamlit Web UI
- Whisper ASR 語音轉文字
- Hotword 功能自動辨識專有名詞/人名
- LLM 產生會議摘要、決議、待辦事項
- RAG 輔助整理補充資料
- FastAPI WebSocket 即時 ASR
- 支援 GPU / CPU 執行

## 使用流程

### 1. 開始會議轉錄

設定 ASR / LLM 模型與 hotword 後，點擊麥克風開始錄音。系統會自動將會議語音轉成文字，並顯示在 Transcript 區塊。

![開始會議轉錄畫面](picture/1.png)

### 2. 產生會議紀錄

會議結束後，可先檢查並修正 Transcript。確認內容無誤後，點擊 `Generate meeting notes` 產生整理後的會議紀錄。

![產生會議紀錄畫面](picture/2.png)

### 3. 詢問會議內容

若需要查詢會議細節，可透過 `Ask about this meeting` 提問。系統會根據會議內容回答，並使用 RAG 提供最相關的三段參考對話。

![詢問會議內容畫面](picture/3.png)


## 專案結構

```text
meeting-notes-ai-assistant/
├── streamlit_app.py        # 主要 Streamlit 介面
├── asr_service.py          # Whisper ASR
├── llm_service.py          # LLM 載入與生成
├── rag_service.py          # 簡易 RAG 檢索
├── websocket_asr_app.py    # FastAPI WebSocket ASR server
└── requirements.txt
```

## 安裝

建議使用 Python 3.12 虛擬環境，如果要處理 `m4a`、`webm`、`mp3` 等音訊格式，請先安裝 `ffmpeg`。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

介面提供兩種錄音模式：

- `HARK silence-detected recording`：偵測停頓後轉錄一段完整音訊。
- `Live microphone over WebSocket`：將麥克風音訊串流到 WebSocket ASR server。

## 啟動 WebSocket ASR

若要使用即時麥克風模式，請另外開一個 terminal 執行：

```powershell
uvicorn websocket_asr_app:app --host 127.0.0.1 --port 8000
```

## 預設模型

ASR：

```text
openai/whisper-large-v3-turbo
```

LLM：

```text
meta-llama/Meta-Llama-3.1-8B-Instruct
```

如果 LLM 是 Hugging Face gated model，請先設定 token

## 注意事項

- 第一次啟動會下載模型，時間會比較久。
- Whisper large 與 Llama 8B 建議使用 GPU。
- WebSocket 模式的逐字稿因為是 sliding window 的轉錄會有重複的部分，LLM 會自動整理這一塊。
