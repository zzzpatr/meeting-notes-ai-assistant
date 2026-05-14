import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from transformers import pipeline


DEFAULT_ASR_MODEL = "openai/whisper-large-v3-turbo"
SUPPORTED_AUDIO_TYPES = ["wav", "flac", "mp3", "m4a", "mp4", "mpeg", "ogg", "webm"]
DEFAULT_HOTWORD_PROMPT = ""
WHISPER_GENERATE_OPTIONS = {
    # Reduces hallucinations where Whisper carries text from one audio chunk into
    # the next chunk, especially around silence or background noise.
    "condition_on_prev_tokens": False,
    "temperature": 0.0,
    "compression_ratio_threshold": 1.35,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
    "max_new_tokens": 128,
}


@lru_cache(maxsize=1)
def get_simplified_to_traditional_converter():
    try:
        from opencc import OpenCC
    except ImportError:
        return None

    return OpenCC("s2t")


def convert_text_for_language(text: str, language: str) -> str:
    text = text.strip()
    if language != "zh" or not text:
        return text

    converter = get_simplified_to_traditional_converter()
    return converter.convert(text) if converter else text


def get_asr_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def get_asr_torch_dtype():
    return torch.float16 if torch.cuda.is_available() else torch.float32


def build_asr_pipeline(model_id: str = DEFAULT_ASR_MODEL):
    return pipeline(
        task="automatic-speech-recognition",
        model=model_id,
        device=get_asr_device(),
        dtype=get_asr_torch_dtype(),
    )


def prepare_audio_file(audio_path: Path):
    suffix = audio_path.suffix.lower()
    if suffix in {".wav", ".flac"}:
        return str(audio_path), None

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError(
            "This audio format usually needs ffmpeg to decode. "
            "Please install ffmpeg or convert the file to .wav first."
        )

    temp_dir = tempfile.TemporaryDirectory()
    temp_wav = Path(temp_dir.name) / f"{audio_path.stem}.wav"

    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-i",
            str(audio_path),
            str(temp_wav),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return str(temp_wav), temp_dir


def build_generate_kwargs(asr_pipeline, language: str, task: str, hotword_prompt: str = DEFAULT_HOTWORD_PROMPT) -> dict:
    generate_kwargs = {
        "language": language,
        "task": task,
        **WHISPER_GENERATE_OPTIONS,
    }

    if hotword_prompt.strip():
        prompt_ids = asr_pipeline.tokenizer.get_prompt_ids(
            hotword_prompt,
            return_tensors="pt",
        )
        generate_kwargs["prompt_ids"] = prompt_ids.to(asr_pipeline.model.device)

    return generate_kwargs


def transcribe_audio_file(
    asr_pipeline,
    audio_path: Path,
    language: str = "zh",
    task: str = "transcribe",
    hotword_prompt: str = DEFAULT_HOTWORD_PROMPT,
) -> dict:
    prepared_audio_path = None
    temp_dir = None

    try:
        prepared_audio_path, temp_dir = prepare_audio_file(audio_path)
        return asr_pipeline(
            prepared_audio_path,
            generate_kwargs=build_generate_kwargs(asr_pipeline, language, task, hotword_prompt),
            return_timestamps=True,
        )
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def transcribe_audio_bytes(
    asr_pipeline,
    file_name: str,
    audio_bytes: bytes,
    language: str = "zh",
    task: str = "transcribe",
    hotword_prompt: str = DEFAULT_HOTWORD_PROMPT,
) -> dict:
    suffix = Path(file_name).suffix or ".wav"
    temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_path = Path(temp_audio.name)

    try:
        with temp_audio:
            temp_audio.write(audio_bytes)
        return transcribe_audio_file(
            asr_pipeline,
            temp_path,
            language=language,
            task=task,
            hotword_prompt=hotword_prompt,
        )
    finally:
        temp_path.unlink(missing_ok=True)


def transcribe_audio_array(
    asr_pipeline,
    audio_array: np.ndarray,
    sampling_rate: int = 16000,
    language: str = "zh",
    task: str = "transcribe",
    hotword_prompt: str = DEFAULT_HOTWORD_PROMPT,
) -> dict:
    if audio_array.size == 0:
        return {"text": "", "chunks": []}

    return asr_pipeline(
        {"array": audio_array.astype(np.float32), "sampling_rate": sampling_rate},
        generate_kwargs=build_generate_kwargs(asr_pipeline, language, task, hotword_prompt),
        return_timestamps=True,
    )


def get_transcript_text(result: dict, language: str | None = None) -> str:
    text = (result.get("text") or "").strip()
    return convert_text_for_language(text, language) if language else text


def format_timestamp(seconds) -> str:
    if seconds is None:
        return "--:--"

    total_seconds = int(seconds)
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_timestamped_chunks(result: dict, language: str | None = None) -> str:
    lines = []
    for chunk in result.get("chunks") or []:
        start, end = chunk.get("timestamp") or (None, None)
        text = (chunk.get("text") or "").strip()
        if text:
            if language:
                text = convert_text_for_language(text, language)
            lines.append(f"[{format_timestamp(start)} - {format_timestamp(end)}] {text}")
    return "\n".join(lines)
