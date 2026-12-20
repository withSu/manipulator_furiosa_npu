"""Exact prompt token counts (text + image tokens) for Qwen3-VL requests, computed offline with the HF processor.

The server's usage.prompt_tokens leaves out image tokens on SDK 2026.3, and the RNGD buckets are chosen by the
total prompt length, so bucket analysis needs the exact count. Qwen3-VL 2B and 32B share the tokenizer and chat
template, so the local 2B checkpoint serves both.
"""
from __future__ import annotations

import base64
import io
import os
from functools import lru_cache

from PIL import Image

# local 2B checkpoint on the NPU server; elsewhere (GPU machine) set QWEN_PROCESSOR=Qwen/Qwen3-VL-2B-Instruct
PROCESSOR_PATH = os.environ.get("QWEN_PROCESSOR", "Qwen/Qwen3-VL-2B-Instruct")


@lru_cache(maxsize=1)
def processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(PROCESSOR_PATH)


def _image(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def count_tokens(messages: list[dict]) -> int:
    """Prompt tokens of OpenAI-style chat messages (data-URL images), including the generation prompt."""
    hf, images = [], []
    for m in messages:
        parts = [{"type": "text", "text": m["content"]}] if isinstance(m["content"], str) else []
        for c in m["content"] if not isinstance(m["content"], str) else []:
            if c["type"] == "text":
                parts.append({"type": "text", "text": c["text"]})
            else:
                parts.append({"type": "image"})
                images.append(_image(c["image_url"]["url"]))
        hf.append({"role": m["role"], "content": parts})
    p = processor()
    if not hasattr(p, "image_processor"):   # text-only model (e.g. QWEN_PROCESSOR=furiosa-ai/Qwen3-8B-FP8): plain strings
        assert not images, "image in a request to a text-only tokenizer"
        hf = [{"role": m["role"], "content": "".join(c["text"] for c in m["content"])} for m in hf]
        return len(p.encode(p.apply_chat_template(hf, add_generation_prompt=True, tokenize=False), add_special_tokens=False))
    text = p.apply_chat_template(hf, add_generation_prompt=True, tokenize=False)
    return int(p(text=[text], images=images or None, return_tensors="pt")["input_ids"].shape[1])


@lru_cache(maxsize=1)
def single_token_words() -> list[str]:
    """Common words that are exactly one token with a leading space: random sequences of them make filler text of
    an exact length that never repeats between requests (no prefix-cache or tokenizer surprises)."""
    words = ("apple river stone house green table light water music paper window garden market yellow silver "
             "orange planet forest summer winter morning evening friend family letter number simple little "
             "people school travel animal flower bridge circle camera doctor engine finger island kitchen "
             "mountain pencil rabbit rocket shadow spring street ticket valley wallet butter castle cotton "
             "dinner energy farmer guitar hammer jacket leader mirror nature office pocket rubber silent "
             "sister tunnel violin wonder bottle candle carpet coffee desert dragon feather forest hunter").split()
    tok = getattr(processor(), "tokenizer", processor())   # processor (VL) or plain tokenizer (text-only)
    return sorted({w for w in words if len(tok.encode(" " + w, add_special_tokens=False)) == 1})
