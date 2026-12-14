"""Model backends. Hugging Face vision-language models only.

  vllm          a Hub model served by vLLM (Gemma, Nemotron, ...), over plain
                HTTP. The default. See serve_vllm.sh.
  hf_inference  huggingface_hub.InferenceClient: HF Inference Providers, a
                dedicated HF Inference Endpoint, or a TGI server (base_url).
  transformers  load the Hub model locally with transformers (GPU advised).
  mock          canned answers, for tests and offline dry runs.

Every agent talks to a `VisionLM`: give it a prompt plus zero or more images,
get text back. `ask_json` adds the "human" habit of re-reading its own answer:
if the output is not valid JSON it is told what was wrong and asked again.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image

log = logging.getLogger(__name__)

# Qwen-VL processors resize to multiples of 28 px. Resizing ourselves to such a
# size means the model sees exactly the pixels we sent, so absolute bbox
# answers map straight back to our page coordinates.
PATCH = 28


class ModelSetupError(RuntimeError):
    """The model cannot be used at all (credentials, missing package, bad
    config): retrying or skipping regions would only hide it."""


def prepare_image(path_or_img: Any, max_pixels: int = 1280 * 28 * 28,
                  min_pixels: int = 256 * 28 * 28) -> Image.Image:
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    img = img.convert("RGB")
    w, h = img.size
    scale = 1.0
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
    elif w * h < min_pixels:
        scale = math.sqrt(min_pixels / (w * h))
    nw = max(PATCH, round(w * scale / PATCH) * PATCH)
    nh = max(PATCH, round(h * scale / PATCH) * PATCH)
    return img.resize((nw, nh), Image.LANCZOS) if (nw, nh) != (w, h) else img


def _data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of model text (fences, chatter,
    trailing commas tolerated). Raises ValueError when there is none."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON object found")
    start = min(starts)
    opener = t[start]
    closer = "}" if opener == "{" else "]"
    depth, in_str, esc = 0, False, False
    end = -1
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        raise ValueError("JSON is not closed (output cut off?)")
    chunk = t[start:end + 1]
    try:
        return json.loads(chunk)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", chunk)
        return json.loads(repaired)


class VisionLM:
    name = "base"

    def __init__(self, model: str, max_pixels: int = 1280 * 28 * 28, temperature: float = 0.1,
                 max_tokens: int = 4096, cache_dir: Optional[str] = None):
        self.model = model
        self.max_pixels = max_pixels
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    # -- to implement -----------------------------------------------------
    def _generate(self, prompt: str, images: list[Image.Image], system: Optional[str],
                  max_tokens: int) -> str:
        raise NotImplementedError

    retry_attempts = 4
    retry_backoff = 2.0
    fallback: Optional["VisionLM"] = None

    def _generate_retrying(self, prompt, imgs, system, max_tokens) -> str:
        """Transient failures (rate limits, 5xx, timeouts, cold-starting
        endpoints) are retried with exponential backoff; if the model still
        fails, the fallback model (if configured) answers instead."""
        import random
        import time
        last: Optional[Exception] = None
        for attempt in range(self.retry_attempts):
            try:
                return self._generate(prompt, imgs, system, max_tokens)
            except ModelSetupError:
                raise
            except Exception as e:  # noqa: BLE001 - backends raise many kinds
                if _is_auth_error(e):
                    raise ModelSetupError(f"{self.name}: {e}") from e
                if _is_permanent(e):
                    # a malformed or refused request fails the same way every time:
                    # fail this region now and let the document go on
                    raise RuntimeError(f"model refused the request: {e}") from e
                last = e
                if attempt + 1 < self.retry_attempts:
                    wait = self.retry_backoff * (2 ** attempt) * (0.75 + random.random() / 2)
                    log.warning("%s call failed (%s); retry %d in %.1fs", self.name, e, attempt + 1, wait)
                    time.sleep(wait)
        if self.fallback is not None:
            log.warning("%s gave up (%s); using fallback model %s", self.name, last, self.fallback.model)
            return self.fallback._generate_retrying(prompt, imgs, system, max_tokens)
        raise RuntimeError(f"model call failed after {self.retry_attempts} attempts: {last}") from last

    # -- public -----------------------------------------------------------
    def chat(self, prompt: str, images: Optional[list] = None, system: Optional[str] = None,
             max_tokens: Optional[int] = None) -> str:
        imgs = [prepare_image(i, self.max_pixels) for i in (images or [])]
        key = None
        if self.cache_dir:
            h = hashlib.sha256()
            h.update(f"{self.name}|{self.model}|{system}|{prompt}".encode())
            for im in imgs:
                h.update(im.tobytes())
            key = self.cache_dir / f"{h.hexdigest()[:32]}.txt"
            if key.exists():
                return key.read_text(encoding="utf-8")
        self.calls += 1
        out = self._generate_retrying(prompt, imgs, system, max_tokens or self.max_tokens)
        if key:
            key.write_text(out, encoding="utf-8")
        return out

    def ask_json(self, prompt: str, images: Optional[list] = None, system: Optional[str] = None,
                 retries: int = 2, validate: Optional[Callable[[Any], Optional[str]]] = None,
                 max_tokens: Optional[int] = None) -> Any:
        """Ask for JSON. On a parse error or a `validate` complaint, show the
        model its own answer and the problem, and ask again."""
        text = self.chat(prompt, images, system, max_tokens)
        last_err = ""
        for attempt in range(retries + 1):
            try:
                data = extract_json(text)
                problem = validate(data) if validate else None
                if not problem:
                    return data
                last_err = problem
            except (ValueError, json.JSONDecodeError) as e:
                last_err = f"not valid JSON: {e}"
            if attempt == retries:
                break
            log.info("JSON retry %d: %s", attempt + 1, last_err)
            fix = (f"{prompt}\n\nYour previous answer was:\n{text[:6000]}\n\n"
                   f"Problem: {last_err}\nReturn the corrected answer as JSON only.")
            text = self.chat(fix, images, system, max_tokens)
        raise ValueError(f"model did not return usable JSON: {last_err}")

    @staticmethod
    def image_size(path_or_img: Any, max_pixels: int) -> tuple[int, int]:
        return prepare_image(path_or_img, max_pixels).size


class HFInferenceVLM(VisionLM):
    """Any Hub VLM behind huggingface_hub.InferenceClient (Inference Providers,
    Inference Endpoints, or a self-hosted TGI/vLLM server via base_url)."""
    name = "hf_inference"

    def __init__(self, model: str, token: Optional[str] = None, provider: Optional[str] = None,
                 base_url: Optional[str] = None, timeout: float = 300, **kw):
        super().__init__(model, **kw)
        from huggingface_hub import InferenceClient
        if base_url:
            self.client = InferenceClient(base_url=base_url, token=token, timeout=timeout)
        else:
            self.client = InferenceClient(model=model, token=token, provider=provider or "auto",
                                          timeout=timeout)

    def _generate(self, prompt, images, system, max_tokens):
        content: list[dict] = [{"type": "image_url", "image_url": {"url": _data_uri(i)}} for i in images]
        content.append({"type": "text", "text": prompt})
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        resp = self.client.chat_completion(messages=messages, model=self.model, max_tokens=max_tokens,
                                           temperature=self.temperature)
        return resp.choices[0].message.content or ""


def _status(e: Exception) -> Optional[int]:
    """HTTP status of an API error, also when a wrapper hides it."""
    seen = 0
    while e is not None and seen < 5:
        st = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
        if isinstance(st, int):
            return st
        e, seen = e.__cause__ or e.__context__, seen + 1
    return None


def _is_permanent(e: Exception) -> bool:
    """400/422: bad parameters, content filter, unreadable image. Not worth retrying."""
    return _status(e) in (400, 413, 422) or isinstance(e, PermanentModelError)


class PermanentModelError(RuntimeError):
    """An answer that retrying cannot fix (e.g. the token budget ran out)."""


def _is_auth_error(e: Exception) -> bool:
    """401/403, unknown model, missing package: permanent, not transient."""
    status = _status(e)
    if status in (401, 403, 404):
        return True
    msg = str(e).lower()
    if status == 400 and ("not a multimodal model" in msg or
                          ("image" in msg and ("not support" in msg or "invalid content type" in msg))):
        return True   # the model cannot take images at all
    name = type(e).__name__
    return name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "ModuleNotFoundError",
                    "ImportError")


class VLLMError(RuntimeError):
    """An HTTP error from a vLLM server, with the server's own explanation."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


class VLLMServer:
    """The few HTTP calls we need from a vLLM server."""

    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: float = 600):
        import httpx
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.Client(timeout=httpx.Timeout(timeout, connect=10), headers=headers)

    def _json(self, resp) -> dict:
        if resp.status_code >= 400:
            try:
                d = resp.json()
                err = d.get("error", d) if isinstance(d, dict) else d
                msg = err.get("message") if isinstance(err, dict) else None
                msg = msg or str(err)
            except ValueError:
                msg = resp.text
            raise VLLMError(resp.status_code, str(msg)[:600])
        return resp.json()

    def models(self) -> list[dict]:
        return self._json(self.http.get(f"{self.base_url}/models")).get("data", [])

    def resolve(self, wanted: list[str]) -> dict:
        """The served model that is one of `wanted` (served name or Hub id).
        Never falls back to "whatever is running": results would be credited
        to the wrong model."""
        import httpx
        try:
            served = self.models()
        except httpx.TransportError as e:
            raise ModelSetupError(f"no vLLM server at {self.base_url} ({type(e).__name__}). Start it with "
                                  "serve_vllm.sh, or set base_url") from e
        except VLLMError as e:
            raise ModelSetupError(f"vLLM server at {self.base_url}: {e}") from e
        names = [w for w in wanted if w]
        for m in served:
            if m.get("id") in names or m.get("root") in names:
                return m
        raise ModelSetupError(f"the server at {self.base_url} serves {[m.get('id') for m in served]}, "
                              f"not {' / '.join(names)}. Start the right model or change served_name / model")

    def chat(self, body: dict) -> dict:
        return self._json(self.http.post(f"{self.base_url}/chat/completions", json=body))


_THINK = re.compile(r"<think>.*?</think>|<\|channel>thought.*?<channel\|>", re.S)


def strip_thinking(text: str) -> str:
    """Remove reasoning that a server without a reasoning parser leaves in the
    answer: Nemotron <think>...</think>, Gemma <|channel>thought...<channel|>."""
    text = _THINK.sub("", text or "")
    for end in ("</think>", "<channel|>"):      # the opening tag was part of the prompt
        if end in text:
            text = text.rsplit(end, 1)[1]
    return text.strip()


class VLLMVisionLM(VisionLM):
    """A Hub VLM behind vLLM's chat endpoint."""
    name = "vllm"

    def __init__(self, model: str, base_url: str = "http://localhost:8001/v1", served_name: Optional[str] = None,
                 api_key: Optional[str] = None, thinking: bool = False, thinking_tokens: int = 8000,
                 extra_body: Optional[dict] = None, timeout: float = 600, **kw):
        super().__init__(model, **kw)
        self.server = VLLMServer(base_url, api_key, timeout)
        info = self.server.resolve([served_name, model])
        self.served = info["id"]
        self.weights = info.get("root") or model
        self.thinking = bool(thinking)
        self.thinking_tokens = int(thinking_tokens)
        self.extra_body = dict(extra_body or {})
        self.tokens = {"input": 0, "output": 0}
        self._lock = __import__("threading").Lock()

    def request(self, prompt, images, system, max_tokens) -> dict:
        content: list[dict] = [{"type": "image_url", "image_url": {"url": _data_uri(i)}} for i in images]
        content.append({"type": "text", "text": prompt})
        messages: list[dict] = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": content})
        return {"model": self.served, "messages": messages, "temperature": self.temperature,
                # thinking is paid from the same budget as the answer
                "max_tokens": max_tokens + (self.thinking_tokens if self.thinking else 0),
                "chat_template_kwargs": {"enable_thinking": self.thinking}, **self.extra_body}

    def _generate(self, prompt, images, system, max_tokens):
        d = self.server.chat(self.request(prompt, images, system, max_tokens))
        use = d.get("usage") or {}
        with self._lock:
            self.tokens["input"] += int(use.get("prompt_tokens") or 0)
            self.tokens["output"] += int(use.get("completion_tokens") or 0)
        choice = d["choices"][0]
        text = strip_thinking(choice["message"].get("content") or "")
        if not text and choice.get("finish_reason") == "length":
            raise PermanentModelError("the model used its whole token budget before answering; raise "
                                      "model.max_tokens (or model.thinking_tokens)")
        return text


class TransformersVLM(VisionLM):
    """Hub VLM loaded locally with transformers (Qwen2.5-VL, Qwen3-VL, ...)."""
    name = "transformers"

    def __init__(self, model: str, device_map: str = "auto", dtype: str = "auto",
                 attn_implementation: Optional[str] = None, **kw):
        super().__init__(model, **kw)
        import torch  # noqa: F401
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model)
        extra = {"attn_implementation": attn_implementation} if attn_implementation else {}
        self.lm = AutoModelForImageTextToText.from_pretrained(model, torch_dtype=dtype,
                                                              device_map=device_map, **extra)

    def _generate(self, prompt, images, system, max_tokens):
        import torch
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        messages = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else [])
        messages.append({"role": "user", "content": content})
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images or None, return_tensors="pt").to(self.lm.device)
        with torch.inference_mode():
            out = self.lm.generate(**inputs, max_new_tokens=max_tokens,
                                   do_sample=self.temperature > 0,
                                   temperature=self.temperature if self.temperature > 0 else None)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0]


class MockVLM(VisionLM):
    """Offline stand-in. `responder(prompt, n_images)` returns the text; by
    default every prompt gets an answer that says "nothing found"."""
    name = "mock"

    def __init__(self, model: str = "mock", responder: Optional[Callable[[str, int], str]] = None, **kw):
        super().__init__(model, **kw)
        self.responder = responder or (lambda p, n: '{"regions": [], "text": "", "verdict": "pass", "issues": []}')
        self.log: list[str] = []

    def _generate(self, prompt, images, system, max_tokens):
        self.log.append(prompt.split("\n", 1)[0])
        return self.responder(prompt, len(images))


_BUILD_LOCK = __import__("threading").Lock()


class LazyVLM(VisionLM):
    """Builds the real backend only when a model call is actually needed, so
    native DOCX/PPTX files with nothing to look at never load a model."""
    name = "lazy"

    def __init__(self, cfg: dict):
        super().__init__(cfg.get("model", ""), max_pixels=cfg.get("max_pixels", 1280 * 28 * 28),
                         temperature=cfg.get("temperature", 0.1), max_tokens=cfg.get("max_tokens", 4096),
                         cache_dir=cfg.get("cache_dir"))
        self._cfg = {k: v for k, v in cfg.items() if k != "cache_dir"}
        self._inner: Optional[VisionLM] = None
        self.name = f"lazy:{cfg.get('backend')}" + (":thinking" if cfg.get("thinking") else "")   # cache key

    def ready(self) -> VisionLM:
        """Build the backend now: raises ModelSetupError when it cannot be used."""
        if self._inner is None:
            with _BUILD_LOCK:
                if self._inner is None:
                    if getattr(self, "_setup_error", None):
                        raise self._setup_error
                    try:
                        self._inner = build_vlm(self._cfg)
                    except ModelSetupError as e:
                        self._setup_error = e
                        raise
                    except Exception as e:  # noqa: BLE001
                        self._setup_error = ModelSetupError(
                            f"cannot start the {self._cfg.get('backend')} model: {type(e).__name__}: {e}")
                        raise self._setup_error from e
        return self._inner

    def _generate(self, prompt, images, system, max_tokens):
        return self.ready()._generate(prompt, images, system, max_tokens)

    def chat(self, prompt, images=None, system=None, max_tokens=None) -> str:
        if self.cache_dir and self._cfg.get("backend", "vllm") == "vllm":
            # the weights behind a served name can change: cache answers per weights
            self.model = getattr(self.ready(), "weights", self.model)
        return super().chat(prompt, images, system, max_tokens)

    @property
    def tokens(self) -> dict:
        return getattr(self._inner, "tokens", {}) if self._inner is not None else {}

    def _generate_retrying(self, prompt, imgs, system, max_tokens) -> str:
        self.retry_attempts = int(self._cfg.get("retry_attempts", 4))
        self.retry_backoff = float(self._cfg.get("retry_backoff", 2.0))
        if self.fallback is None and self._cfg.get("fallback"):
            self.fallback = LazyVLM({**{k: v for k, v in self._cfg.items() if k != "fallback"}, **self._cfg["fallback"]})
        return super()._generate_retrying(prompt, imgs, system, max_tokens)


def build_vlm(cfg: dict) -> VisionLM:
    import os
    backend = cfg.get("backend", "vllm")
    common = {k: cfg[k] for k in ("max_pixels", "temperature", "max_tokens", "cache_dir") if k in cfg}
    model = cfg.get("model") or "google/gemma-4-31B-it-qat-w4a16-ct"
    if backend == "vllm":
        return VLLMVisionLM(model, base_url=cfg.get("base_url") or "http://localhost:8001/v1",
                            served_name=cfg.get("served_name"),
                            api_key=cfg.get("api_key") or os.environ.get("VLLM_API_KEY"),
                            thinking=cfg.get("thinking", False), thinking_tokens=cfg.get("thinking_tokens", 8000),
                            extra_body=cfg.get("extra_body"), timeout=cfg.get("timeout", 600), **common)
    if backend == "hf_inference":
        return HFInferenceVLM(model, token=cfg.get("token") or os.environ.get("HF_TOKEN"),
                              provider=cfg.get("provider"), base_url=cfg.get("base_url"), **common)
    if backend == "transformers":
        return TransformersVLM(model, device_map=cfg.get("device_map", "auto"),
                               dtype=cfg.get("dtype", "auto"),
                               attn_implementation=cfg.get("attn_implementation"), **common)
    if backend == "mock":
        return MockVLM(model, **common)
    raise ValueError(f"unknown backend {backend!r}")
