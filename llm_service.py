import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DEFAULT_PROMPT = "List 3 things a large language model can do."
MODEL_ALIASES = {
    "meta-llama/Llama-3.1-8B-Instruct": "meta-llama/Meta-Llama-3.1-8B-Instruct",
}


def get_best_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_gpu_name() -> str | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(0)


def get_hf_token() -> str | None:
    return os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")


def get_default_model() -> str:
    return os.getenv("HF_MODEL", DEFAULT_MODEL)


def resolve_model_name(model_name: str) -> str:
    return MODEL_ALIASES.get(model_name, model_name)


def build_model_load_error_message(model_name: str, error: Exception) -> str:
    raw_message = str(error)
    normalized = raw_message.lower()

    if "gated repo" in normalized or "access to model" in normalized or "401" in normalized:
        return (
            f"Unable to load `{model_name}` because it is a gated Hugging Face model.\n\n"
            "Make sure you have been granted access on the model page and that this app is "
            "running with a valid `HF_TOKEN`."
        )

    if "couldn't connect" in normalized or "could not connect" in normalized:
        if model_name.startswith("meta-llama/"):
            return (
                f"Unable to download `{model_name}` from Hugging Face.\n\n"
                "Because general access to `huggingface.co` is working, this often means the app "
                "is missing a valid `HF_TOKEN` for a gated model rather than a full network outage."
            )
        return (
            f"Unable to download `{model_name}` from Hugging Face.\n\n"
            "Check your internet connection, proxy or firewall settings, or switch to a model that "
            "already exists in the local Hugging Face cache."
        )

    return f"Failed to load `{model_name}`.\n\n{raw_message}"


def load_model_and_tokenizer(model_name: str):
    model_name = resolve_model_name(model_name)
    device = get_best_device()
    token = get_hf_token()
    shared_kwargs = {"token": token} if token else {}

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, **shared_kwargs)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, **shared_kwargs)

    model_kwargs = dict(shared_kwargs)

    if device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device)
    model.eval()
    return model, tokenizer, device


def build_inputs(tokenizer, prompt: str, device: str):
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt}]
        rendered = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        if rendered.endswith("<think>\n"):
            rendered = rendered[: -len("<think>\n")]
        return tokenizer(rendered, return_tensors="pt", truncation=True).to(device)

    return tokenizer(prompt, return_tensors="pt", truncation=True).to(device)


def preview_prompt(tokenizer, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt}]
        rendered = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        if rendered.endswith("<think>\n"):
            rendered = rendered[: -len("<think>\n")]
        return rendered
    return prompt


def clean_generated_text(text: str) -> str:
    text = text.replace("?", " ").replace("?", "\n")
    text = re.sub(r"^\s*</think>\s*", "", text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("簸?贍蘇", "").strip()
    return text


def generate_text(model, tokenizer, device: str, prompt: str, max_new_tokens: int) -> str:
    model_inputs = build_inputs(tokenizer, prompt, device)
    input_ids = model_inputs["input_ids"]

    with torch.no_grad():
        outputs = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][input_ids.shape[1]:]
    decoded = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )
    return clean_generated_text(decoded)
