import base64
import io
import json
import re

import streamlit as st
import streamlit.components.v1 as components
from pydub import AudioSegment
from streamlit_realtime_audio_recorder import audio_recorder

import asr_service
import llm_service
import rag_service


DEFAULT_LIVE_MIN_RMS = 0.008


@st.cache_resource
def load_model_and_tokenizer(model_name: str):
    return llm_service.load_model_and_tokenizer(model_name)


@st.cache_resource
def load_asr_pipeline(model_name: str):
    return asr_service.build_asr_pipeline(model_name)



def asr_fix_prompt(transcript):
    return f"""
    You are a real-time ASR transcript cleanup assistant.

    Your task is to clean and refine raw ASR (Automatic Speech Recognition) transcripts into the final correct version.

    Rules:
    1. Remove duplicated sentences, repeated fragments, stuttering, and filler words.
    2. Merge duplicated content caused by websocket, sliding window, or chunk overlap.
    3. Correct obvious ASR recognition errors and unnatural phrasing.
    4. Preserve the original language, which may include Traditional Chinese, English, or mixed-language content.
    5. Preserve the original meaning without adding new information.
    6. Make the output natural, concise, and fluent.
    7. Do not summarize, explain, or use bullet points.
    8. Output only the final cleaned transcript.

    Input:
    {transcript}

    Output:
    """



def build_meeting_json_prompt(transcript: str) -> str:
    return f"""
You are a meeting-notes assistant. Summarize the transcript into structured meeting notes.

Output rules:
- Output valid JSON only.
- Do not output Markdown.
- Do not wrap the response in a ```json code block.
- Do not add explanations outside JSON.
- Every key must exist. Use [] when there is no content.
- Write all generated content in Traditional Chinese.

The JSON shape must be exactly:
{{
  "summary": [
    "meeting key point 1",
    "meeting key point 2",
    "meeting key point 3"
  ],
  "decisions": [
    "decision 1"
  ],
  "action_items": [
    {{
      "task": "action item",
      "owner": "owner, or Unspecified when unknown",
      "deadline": "deadline, or Unspecified when unknown"
    }}
  ]
}}

Transcript:
{transcript}
""".strip()


def build_meeting_qa_prompt(transcript: str, meeting_notes: str, question: str) -> str:
    return f"""
You are a meeting Q&A assistant.
Answer the user's question using only the meeting content below.

Rules:
- Write the answer in Traditional Chinese.
- If the meeting content does not contain enough information, say: "會議內容沒有提到這件事。"
- Do not invent facts, names, dates, decisions, or action items.
- Keep the answer concise.

Meeting notes:
{meeting_notes or "No meeting notes generated yet."}

Transcript:
{transcript}

Question:
{question}
""".strip()


def parse_meeting_notes_json(text: str) -> dict | None:
    cleaned_text = text.strip()
    if cleaned_text.startswith("```"):
        cleaned_text = re.sub(r"^```(?:json)?\s*", "", cleaned_text, flags=re.IGNORECASE)
        cleaned_text = re.sub(r"\s*```$", "", cleaned_text)

    try:
        parsed = json.loads(cleaned_text)
    except json.JSONDecodeError:
        return None

    return parsed if isinstance(parsed, dict) else None


def format_json_value(value) -> str:
    if not value:
        return ""

    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, dict):
                task = item.get("task", "")
                owner = item.get("owner", "Unspecified")
                deadline = item.get("deadline", "Unspecified")
                lines.append(f"- {task} (owner: {owner}, deadline: {deadline})")
            else:
                lines.append(f"- {item}")
        return "\n".join(lines)

    return str(value)



def extract_section(text: str, section_name: str) -> str:
    pattern = rf"{section_name}\s*:\s*(.*?)(?=\n\s*(summary|decision|action_items)\s*:|\Z)"
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""


def transcribe_audio(audio_bytes: bytes, file_name: str, asr_model_name: str, language: str) -> tuple[str, str]:
    asr_pipeline = load_asr_pipeline(asr_model_name)
    result = asr_service.transcribe_audio_bytes(
        asr_pipeline,
        file_name,
        audio_bytes,
        language=language,
        task="transcribe",
    )
    return (
        asr_service.get_transcript_text(result, language),
        asr_service.format_timestamped_chunks(result, language),
    )


def render_websocket_live_mic(websocket_url: str, language: str, min_rms: float) -> None:
    separator = "&" if "?" in websocket_url else "?"
    resolved_url = f"{websocket_url}{separator}language={language}&min_rms={min_rms}"
    html = f"""
    <div class="mic-card">
      <div class="title">WebSocket Live Mic</div>
      <div class="hint">Direct browser microphone streaming to <code>{resolved_url}</code></div>
      <div class="controls">
        <button id="startBtn">Start live mic</button>
        <button id="stopBtn" disabled>Stop</button>
        <button id="copyBtn">Copy transcript</button>
      </div>
      <div id="status" class="status">Idle</div>
    </div>
    <script>
    const wsUrl = {json.dumps(resolved_url)};
    const startBtn = document.getElementById("startBtn");
    const stopBtn = document.getElementById("stopBtn");
    const copyBtn = document.getElementById("copyBtn");
    const statusEl = document.getElementById("status");

    let socket = null;
    let audioContext = null;
    let processor = null;
    let source = null;
    let stream = null;
    let accumulatedTranscript = "";

    function setStatus(text) {{
      statusEl.textContent = text;
    }}

    function getParentTranscriptArea() {{
      try {{
        return window.parent.document.querySelector('textarea[aria-label="Edit the transcript before summarizing"]');
      }} catch (error) {{
        return null;
      }}
    }}

    function setNativeValue(element, value) {{
      const prototype = Object.getPrototypeOf(element);
      const descriptor = Object.getOwnPropertyDescriptor(prototype, "value");
      if (descriptor && descriptor.set) {{
        descriptor.set.call(element, value);
      }} else {{
        element.value = value;
      }}
    }}

    function syncTranscriptToStreamlit() {{
      const transcriptArea = getParentTranscriptArea();
      if (!transcriptArea) {{
        setStatus("Transcript updated, but Streamlit textarea could not be reached.");
        return;
      }}
      setNativeValue(transcriptArea, accumulatedTranscript);
      transcriptArea.dispatchEvent(new Event("input", {{ bubbles: true }}));
      transcriptArea.dispatchEvent(new Event("change", {{ bubbles: true }}));
    }}

    function isIgnoredForCompare(char) {{
      return /[\\s，。！？、,.!?;；:：「」『』（）()【】\\[\\]"'\\-]/.test(char);
    }}

    function normalizeForCompare(text) {{
      return (text || "")
        .toLowerCase()
        .split("")
        .filter(char => !isIgnoredForCompare(char))
        .join("");
    }}

    function findOverlapLength(leftText, rightText) {{
      const left = normalizeForCompare(leftText);
      const right = normalizeForCompare(rightText);
      const maxLength = Math.min(left.length, right.length);
      for (let length = maxLength; length >= 1; length--) {{
        if (left.slice(-length) === right.slice(0, length)) return length;
      }}
      return 0;
    }}

    function sliceByNormalizedLength(text, normalizedLength) {{
      if (normalizedLength <= 0) return text;
      let seen = 0;
      for (let index = 0; index < text.length; index++) {{
        if (!isIgnoredForCompare(text[index])) seen++;
        if (seen >= normalizedLength) return text.slice(index + 1);
      }}
      return "";
    }}

    function appendTranscriptUpdate(text) {{
      const incoming = (text || "").trim();
      if (!incoming) return;

      if (!accumulatedTranscript) {{
        accumulatedTranscript = incoming;
      }} else if (!normalizeForCompare(accumulatedTranscript).includes(normalizeForCompare(incoming))) {{
        const overlapLength = findOverlapLength(accumulatedTranscript, incoming);
        const suffix = sliceByNormalizedLength(incoming, overlapLength).trim();
        if (suffix) {{
          accumulatedTranscript = `${{accumulatedTranscript}}\\n${{suffix}}`;
        }}
      }}

      syncTranscriptToStreamlit();
    }}

    function downsampleTo16k(buffer, inputSampleRate) {{
      if (inputSampleRate === 16000) return buffer;
      const ratio = inputSampleRate / 16000;
      const newLength = Math.round(buffer.length / ratio);
      const result = new Float32Array(newLength);
      let offsetResult = 0;
      let offsetBuffer = 0;
      while (offsetResult < result.length) {{
        const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
        let accum = 0;
        let count = 0;
        for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {{
          accum += buffer[i];
          count++;
        }}
        result[offsetResult] = count ? accum / count : 0;
        offsetResult++;
        offsetBuffer = nextOffsetBuffer;
      }}
      return result;
    }}

    function floatTo16BitPcm(float32Array) {{
      const output = new Int16Array(float32Array.length);
      for (let i = 0; i < float32Array.length; i++) {{
        const sample = Math.max(-1, Math.min(1, float32Array[i]));
        output[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
      }}
      return output;
    }}

    async function startMic() {{
      try {{
        accumulatedTranscript = "";
        syncTranscriptToStreamlit();
        setStatus("Requesting microphone...");
        stream = await navigator.mediaDevices.getUserMedia({{ audio: true }});
        socket = new WebSocket(wsUrl);
        socket.binaryType = "arraybuffer";

        socket.onopen = async () => {{
          setStatus("Connected. Streaming microphone audio...");
          audioContext = new AudioContext();
          source = audioContext.createMediaStreamSource(stream);
          processor = audioContext.createScriptProcessor(4096, 1, 1);
          processor.onaudioprocess = (event) => {{
            if (!socket || socket.readyState !== WebSocket.OPEN) return;
            const input = event.inputBuffer.getChannelData(0);
            const downsampled = downsampleTo16k(input, audioContext.sampleRate);
            const pcm = floatTo16BitPcm(downsampled);
            socket.send(pcm.buffer);
          }};
          source.connect(processor);
          processor.connect(audioContext.destination);
          startBtn.disabled = true;
          stopBtn.disabled = false;
        }};

        socket.onmessage = (event) => {{
          const data = JSON.parse(event.data);
          if (data.type === "ready") setStatus("Ready. Speak into the microphone.");
          if (data.filtered) {{
            setStatus(`Filtered: ${{data.reason}}`);
            return;
          }}
          if (data.type === "partial" && data.text) {{
            appendTranscriptUpdate(data.text);
            setStatus("Transcript updated from partial.");
          }}
          if (data.type === "final") {{
            appendTranscriptUpdate(data.text);
            setStatus("Final transcript received.");
          }}
          if (data.type === "error") setStatus(`Server error: ${{data.message}}`);
        }};

        socket.onerror = () => setStatus("WebSocket error. Is the ASR server running?");
        socket.onclose = () => {{
          startBtn.disabled = false;
          stopBtn.disabled = true;
        }};
      }} catch (error) {{
        setStatus(`Microphone error: ${{error.message}}`);
      }}
    }}

    async function stopMic() {{
      if (processor) processor.disconnect();
      if (source) source.disconnect();
      if (audioContext) await audioContext.close();
      if (stream) stream.getTracks().forEach(track => track.stop());
      if (socket && socket.readyState === WebSocket.OPEN) socket.send("end");
      setStatus("Stopping. Waiting for final transcript...");
      processor = null;
      source = null;
      audioContext = null;
      stream = null;
    }}

    startBtn.onclick = startMic;
    stopBtn.onclick = stopMic;
    copyBtn.onclick = async () => {{
      await navigator.clipboard.writeText(accumulatedTranscript || "");
      setStatus("Transcript copied.");
    }};
    </script>
    <style>
      .mic-card {{
        border: 1px solid #d6dde8;
        border-radius: 16px;
        padding: 18px;
        background: linear-gradient(135deg, #f8fbff, #eef5f1);
        font-family: ui-sans-serif, system-ui, sans-serif;
      }}
      .title {{ font-size: 22px; font-weight: 800; margin-bottom: 4px; }}
      .hint {{ color: #42526b; font-size: 13px; margin-bottom: 14px; }}
      .controls {{ display: flex; gap: 10px; margin-bottom: 12px; }}
      button {{
        border: 0;
        border-radius: 999px;
        padding: 10px 14px;
        background: #17324d;
        color: white;
        font-weight: 700;
        cursor: pointer;
      }}
      button:disabled {{ background: #9aa8b8; cursor: not-allowed; }}
      .status {{ color: #17324d; font-weight: 700; margin-bottom: 12px; }}
    </style>
    """
    components.html(html, height=250)

st.set_page_config(page_title="Meeting Notes", page_icon="MN", layout="wide")
st.title("Meeting Notes")
st.caption("Record audio, transcribe it, then summarize it with an LLM.")

for key, default_value in {
    "transcript": "",
    "timestamped_transcript": "",
    "meeting_notes": "",
    "meeting_question": "",
    "meeting_answer": "",
    "rag_context": "",
    "last_audio": None,
    "all_meeting_transcript": ""
}.items():
    if key not in st.session_state:
        st.session_state[key] = default_value

with st.sidebar:
    st.header("Settings")
    asr_model_name = st.text_input("ASR model", value=asr_service.DEFAULT_ASR_MODEL)
    websocket_url = st.text_input("WebSocket URL", value="ws://127.0.0.1:8000/ws/asr")
    llm_model_name = st.text_input("LLM model", value=llm_service.get_default_model())
    language = st.selectbox("Language", options=["zh", "en"], index=0)
    max_new_tokens = st.slider("Max new tokens", min_value=256, max_value=1024, value=512, step=128)

    device = llm_service.get_best_device()
    if device == "cuda":
        st.success(f"GPU: {llm_service.get_gpu_name()}")
    else:
        st.warning("Using CPU")

st.subheader("1. Record audio")
recording_mode = st.radio(
    "Recording mode",
    options=["HARK silence-detected recording", "Live microphone over WebSocket"],
    horizontal=True,
)

if recording_mode == "HARK silence-detected recording":
    st.caption("Record until a pause is detected, then transcribe the completed clip locally without WebSocket.")
    recorder_result = audio_recorder(
        interval=100,
        threshold=-40,
        silenceTimeout=1000,
    )

    if recorder_result and recorder_result != st.session_state["last_audio"]:
        st.session_state["last_audio"] = recorder_result
        audio_b64 = recorder_result.get("audioData")

        if audio_b64:
            try:
                audio_bytes = base64.b64decode(audio_b64)
                segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format="webm")

                if len(segment) < 1000:
                    st.info("Recording is too short. Please record at least 1 second.")
                else:
                    mp3_buffer = io.BytesIO()
                    segment.export(mp3_buffer, format="mp3", bitrate="64k")
                    with st.spinner(f"Transcribing HARK clip locally with ASR model: {asr_model_name}"):
                        transcript, timestamped = transcribe_audio(
                            mp3_buffer.getvalue(),
                            "recorded_audio.mp3",
                            asr_model_name,
                            language,
                        )

                    st.session_state["timestamped_transcript"] = timestamped
                    st.session_state["meeting_notes"] = ""
                    if transcript:
                        if st.session_state["all_meeting_transcript"]:
                            st.session_state["all_meeting_transcript"] += f"\n{transcript}"
                        else:
                            st.session_state["all_meeting_transcript"] = transcript
                        st.session_state["transcript"] = st.session_state["all_meeting_transcript"]
            except Exception as error:
                st.error(str(error))
                st.exception(error)

if recording_mode == "Live microphone over WebSocket":
    st.caption("Stream browser microphone audio to the WebSocket ASR server. The accumulated transcript is written into section 2 automatically.")
    render_websocket_live_mic(websocket_url, language, DEFAULT_LIVE_MIN_RMS)

st.divider()
# st.subheader("Upload audio")
# uploaded_audio = st.file_uploader("Audio file", type=asr_service.SUPPORTED_AUDIO_TYPES, label_visibility="collapsed")

# if uploaded_audio is not None:
#     st.audio(uploaded_audio)

# if st.button("Transcribe uploaded audio", type="primary", disabled=uploaded_audio is None):
#     try:
#         with st.spinner(f"Transcribing uploaded audio locally with ASR model: {asr_model_name}"):
#             transcript, timestamped = transcribe_audio(
#                 uploaded_audio.getvalue(),
#                 uploaded_audio.name,
#                 asr_model_name,
#                 language,
#             )

#         st.session_state["transcript"] = transcript
#         st.session_state["timestamped_transcript"] = timestamped
#         st.session_state["meeting_notes"] = ""
#         st.session_state["all_meeting_transcript"] = transcript
#     except Exception as error:
#         st.error(str(error))
#         st.exception(error)

# st.divider()
st.subheader("2. Transcript")
st.text_area(
    "Edit the transcript before summarizing",
    key="transcript",
    height=260,
)


st.divider()
st.subheader("3. LLM summary")

if st.button("Generate meeting notes", type="primary", disabled=not st.session_state["transcript"].strip()):
    resolved_model_name = llm_service.resolve_model_name(llm_model_name)

    try:
        with st.spinner(f"Loading LLM: {resolved_model_name}"):
            model, tokenizer, device = load_model_and_tokenizer(resolved_model_name)
        fix_transcript = llm_service.generate_text(
                        model,
                        tokenizer,
                        device,
                        asr_fix_prompt(st.session_state["transcript"]),
                        max_new_tokens=max_new_tokens,
                    )
        prompt = build_meeting_json_prompt(fix_transcript)

        with st.spinner("Generating meeting notes..."):
            st.session_state["meeting_notes"] = llm_service.generate_text(
                model,
                tokenizer,
                device,
                prompt,
                max_new_tokens=max_new_tokens,
            )
    except Exception as error:
        st.error(llm_service.build_model_load_error_message(resolved_model_name, error))
        st.exception(error)

notes = st.session_state["meeting_notes"]
if notes:
    parsed_notes = parse_meeting_notes_json(notes)
    if parsed_notes:
        summary = format_json_value(parsed_notes.get("summary"))
        decision = format_json_value(parsed_notes.get("decisions"))
        action_items = format_json_value(parsed_notes.get("action_items"))
    else:
        summary = extract_section(notes, "summary")
        decision = extract_section(notes, "decision")
        action_items = extract_section(notes, "action_items")

    col1, col2, col3 = st.columns(3)
    col1.markdown("**summary**")
    col1.write(summary or "No content")
    col2.markdown("**decision**")
    col2.write(decision or "No content")
    col3.markdown("**action_items**")
    col3.write(action_items or "No content")

    with st.expander("Raw LLM output"):
        st.text(notes)

st.divider()
st.subheader("4. Ask about this meeting")
st.session_state["meeting_question"] = st.text_input(
    "Question",
    value=st.session_state["meeting_question"],
    placeholder="例如：這次會議決定了什麼？下一步誰負責？",
)

if st.button(
    "Answer question",
    type="primary",
    disabled=not st.session_state["transcript"].strip() or not st.session_state["meeting_question"].strip(),
):
    resolved_model_name = llm_service.resolve_model_name(llm_model_name)

    try:
        with st.spinner(f"Loading LLM: {resolved_model_name}"):
            model, tokenizer, device = load_model_and_tokenizer(resolved_model_name)

        with st.spinner("Retrieving relevant meeting context..."):
            retrieved_chunks = rag_service.retrieve_relevant_chunks(
                st.session_state["transcript"],
                st.session_state["meeting_question"],
            )
            st.session_state["rag_context"] = rag_service.format_retrieved_context(retrieved_chunks)

        qa_prompt = build_meeting_qa_prompt(
            st.session_state["rag_context"],
            st.session_state["meeting_notes"],
            st.session_state["meeting_question"],
        )

        with st.spinner("Answering from meeting content..."):
            st.session_state["meeting_answer"] = llm_service.generate_text(
                model,
                tokenizer,
                device,
                qa_prompt,
                max_new_tokens=max_new_tokens,
            )
    except Exception as error:
        st.error(llm_service.build_model_load_error_message(resolved_model_name, error))
        st.exception(error)

if st.session_state["meeting_answer"]:
    st.markdown("**Answer**")
    st.write(st.session_state["meeting_answer"])

if st.session_state["rag_context"]:
    with st.expander("RAG retrieved context"):
        st.text(st.session_state["rag_context"])
