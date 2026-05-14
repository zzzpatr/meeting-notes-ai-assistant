# Meeting Notes - AI 會議紀錄工具

把會議錄音轉成逐字稿，再透過 LLM 整理成結構化會議紀錄，並支援針對會議內容進行問答。

專案重點不是單純呼叫模型，而是把 ASR、LLM 摘要、RAG 檢索與 Streamlit 介面串成一個可操作的端到端流程，模擬實際工作中「開會後快速產出重點與待辦事項」的使用情境。

## 功能特色

- 麥克風錄音轉文字：支援 Streamlit 內建錄音流程，也支援 WebSocket 即時麥克風串流。
- Whisper ASR：使用 Hugging Face Transformers 載入 `openai/whisper-large-v3-turbo` 進行中文或英文語音辨識。
- 逐字稿整理：透過 LLM 清理 ASR 常見問題，例如重複片段、口語停頓與不自然語句。
- 會議紀錄摘要：將逐字稿整理成 JSON 結構，包含 `summary`、`decisions`、`action_items`。
- 會議內容問答：使用簡單 RAG 流程，先從逐字稿取出相關片段，再讓 LLM 根據會議內容回答問題。
- 本機執行：主要模型與推論流程在本機執行，保密也不需使用付費 API，可依硬體環境選擇 GPU 或 CPU。

## 專案展示重點

- 能把 AI 模型整合成實際使用流程，而不是只有單次 prompt demo。
- 有處理 ASR 常見問題：音訊格式轉換、即時串流、低音量過濾、重複片段清理。
- 會議摘要採用固定 JSON schema，方便後續接資料庫、任務管理或 Email 通知。
- RAG 問答限制在會議內容內，降低 LLM hallucination。
- 程式有拆分 service layer，讓 ASR、LLM、RAG、Web UI 各自維持清楚責任。

## 使用到的工具與技術

| 類別 | 工具 / 套件 | 用途 |
| --- | --- | --- |
| Web UI | Streamlit | 建立操作介面、錄音、逐字稿編輯、摘要與問答區塊 |
| ASR | Hugging Face Transformers + Whisper | 將音訊轉成文字 |
| LLM | Hugging Face Transformers + Llama Instruct model | 清理逐字稿、產生會議摘要、回答問題 |
| Realtime API | FastAPI + WebSocket | 接收瀏覽器麥克風串流並回傳 partial / final transcript |
| Audio | pydub、ffmpeg、numpy | 音訊格式轉換、PCM 處理與音量門檻判斷 |
| RAG | Python Counter + cosine similarity | 將逐字稿切塊，依問題檢索相關會議片段 |
| 中文處理 | OpenCC | 將中文輸出轉為繁體中文 |
| Runtime | PyTorch | 模型推論與 GPU / CPU 裝置選擇 |

## 系統流程

1. 使用者透過 Streamlit 錄音，或使用 WebSocket 即時傳送麥克風音訊。
2. ASR 服務使用 Whisper 將音訊轉成逐字稿。
3. 使用者可以在介面中手動修正逐字稿。
4. LLM 先清理逐字稿，再輸出結構化會議紀錄。
5. 使用者輸入問題時，RAG 服務會從逐字稿找出相關段落。
6. LLM 根據檢索到的內容與會議紀錄回答問題，避免憑空產生資訊。

## 專案結構

```text
llm_test/
├── streamlit_app.py          # 主要 Streamlit 介面
├── asr_service.py            # Whisper ASR 載入、音訊轉錄與時間戳格式化
├── llm_service.py            # LLM 載入、prompt 包裝與文字生成
├── rag_service.py            # 逐字稿切塊、向量化與相似度檢索
├── websocket_asr_app.py      # FastAPI WebSocket 即時 ASR 服務
└── requirements.txt          # Python 相依套件
```

## 安裝

建議使用 Python 3.12 與虛擬環境。

```powershell
cd C:\Users\User\handover\llm_test
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果要處理 `m4a`、`webm`、`mp3` 等音訊格式，系統需要先安裝 `ffmpeg`，並確保可以在命令列執行。

## 執行 Streamlit 會議紀錄工具

```powershell
cd C:\Users\User\handover\llm_test
.\.venv\Scripts\Activate.ps1
streamlit run streamlit_app.py
```

開啟頁面後可以使用兩種錄音模式：

- `HARK silence-detected recording`：偵測停頓後送出完整音訊，適合短句或段落式錄音。
- `Live microphone over WebSocket`：瀏覽器直接串流麥克風音訊到 WebSocket ASR server，適合接近即時的轉錄展示。

## 執行 WebSocket ASR Server

若要使用即時麥克風串流，請另外開一個 terminal 啟動 ASR server：

```powershell
cd C:\Users\User\handover\llm_test
.\.venv\Scripts\Activate.ps1
uvicorn websocket_asr_app:app --host 127.0.0.1 --port 8000
```

服務啟動後提供：

- `GET /health`
- `WS /ws/asr`

Streamlit sidebar 的 WebSocket URL 預設為：

```text
ws://127.0.0.1:8000/ws/asr
```

## WebSocket 音訊格式

WebSocket server 接收 raw PCM binary chunks：

- Encoding：signed 16-bit little-endian PCM (`pcm_s16le`)
- Sample rate：`16000 Hz`
- Channels：`1` mono

文字指令：

- `flush`：轉錄目前 buffer，回傳 `partial`
- `end`：最後一次轉錄，回傳 `final` 後關閉連線

回傳格式範例：

```json
{
  "type": "partial",
  "text": "今天會議主要討論專案時程。",
  "timestamped": "[00:00 - 00:02] 今天會議主要討論專案時程。"
}
```

## 使用 WAV 檔測試 WebSocket

測試 client 預期輸入 `16kHz mono 16-bit PCM WAV`：

```powershell
python websocket_asr_client.py sample_16k_mono.wav
```

如果音訊不是這個格式，可以先用 ffmpeg 轉檔：

```powershell
ffmpeg -i sample.m4a -ac 1 -ar 16000 -sample_fmt s16 sample_16k_mono.wav
```

## 模型設定

預設 ASR 模型：

```text
openai/whisper-large-v3-turbo
```

預設 LLM：

```text
meta-llama/Meta-Llama-3.1-8B-Instruct
```

如果使用 Llama 這類 gated Hugging Face model，需要先取得模型存取權限，並設定環境變數：

```powershell
$env:HF_TOKEN="你的 Hugging Face token"
streamlit run streamlit_app.py
```

也可以在 Streamlit sidebar 中改成其他 Hugging Face causal LM / instruct model。

## 注意事項

- 第一次執行會下載模型，時間取決於網路與硬體環境。
- Whisper large 與 Llama 8B 對記憶體需求較高，建議使用 GPU；CPU 也可執行但速度會慢很多。
- WebSocket 即時轉錄仍是近即時展示，準確度會受麥克風品質、環境噪音與 chunk 設定影響。
