"""Streaming client for `furiosa-llm serve` (OpenAI-compatible) that records per-request timing.

Timeline of one request (all perf_counter seconds, client side):
    t_start --encode--> t_sent --TTFT--> t_first --decode--> t_end
TTFT here includes HTTP, server-side image preprocessing, vision encoder, and prefill.
"""
from __future__ import annotations

import base64
import io
import time
from dataclasses import asdict, dataclass

from openai import OpenAI
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize


def image_tokens(w: int, h: int) -> int:
    """LLM image tokens for a w x h image under the Qwen3-VL processor defaults (patch 16, merge 2).
    The server's usage.prompt_tokens does not count image tokens on SDK 2026.3, so compute them here."""
    rh, rw = smart_resize(h, w, factor=32, min_pixels=256 * 256, max_pixels=4096 * 4096)
    return (rh // 32) * (rw // 32)


def encode_image(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"


@dataclass
class Result:
    text: str
    prompt_tokens: int
    completion_tokens: int
    t_start: float
    t_sent: float
    t_first: float
    t_end: float

    @property
    def encode_s(self) -> float:
        return self.t_sent - self.t_start

    @property
    def ttft_s(self) -> float:
        return self.t_first - self.t_sent

    @property
    def decode_s(self) -> float:
        return self.t_end - self.t_first

    @property
    def tpot_s(self) -> float:
        """Time per output token after the first one."""
        return self.decode_s / max(self.completion_tokens - 1, 1)

    @property
    def e2e_s(self) -> float:
        return self.t_end - self.t_start

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("encode_s", "ttft_s", "decode_s", "tpot_s", "e2e_s"):
            d[k] = getattr(self, k)
        return d


class VLMClient:
    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str | None = None):
        self.client = OpenAI(base_url=base_url, api_key="EMPTY")
        self.model = model or self.client.models.list().data[0].id

    def chat(
        self,
        messages: list[dict],
        *,
        json_schema: dict | None = None,
        max_tokens: int = 128,
        mm_processor_kwargs: dict | None = None,
        t_start: float | None = None,
    ) -> Result:
        """Send pre-built messages; `t_start` lets the caller include its own encoding time."""
        kwargs: dict = {}
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "decision", "schema": json_schema},
            }
        extra_body = {"mm_processor_kwargs": mm_processor_kwargs} if mm_processor_kwargs else None

        t_sent = time.perf_counter()
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.0,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=extra_body,
            **kwargs,
        )
        t_first = None
        parts: list[str] = []
        usage = None
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                if t_first is None:
                    t_first = time.perf_counter()
                parts.append(chunk.choices[0].delta.content)
            if chunk.usage is not None:
                usage = chunk.usage
        t_end = time.perf_counter()

        return Result(
            text="".join(parts),
            prompt_tokens=usage.prompt_tokens if usage else -1,
            completion_tokens=usage.completion_tokens if usage else -1,
            t_start=t_start if t_start is not None else t_sent,
            t_sent=t_sent,
            t_first=t_first if t_first is not None else t_end,
            t_end=t_end,
        )

    def ask(self, image: Image.Image, prompt: str, *, system: str | None = None,
            image_fmt: str = "PNG", **kwargs) -> Result:
        """Single image + text question. Encoding time is included in the result."""
        t_start = time.perf_counter()
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": encode_image(image, image_fmt)}},
                {"type": "text", "text": prompt},
            ],
        })
        return self.chat(messages, t_start=t_start, **kwargs)
