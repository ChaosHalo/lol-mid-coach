from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

from lol_coach.config import LLMConfig


PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "gemini": {
        "id": "gemini",
        "label": "Google Gemini（推荐 · 支持主画面视觉）",
        "protocol": "gemini",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "default_model": "gemini-3.5-flash-lite",
        "suggested_models": ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest", "gemini-3.1-pro-preview"],
        "supports_vision": True,
        "requires_key": True,
        "note": "原生 Gemini REST 接口，支持看主画面血蓝/兵线；如使用中转站可直接替换 Base URL。",
    },
    "qwen": {
        "id": "qwen",
        "label": "阿里云百炼 / 通义千问（国内直连极快）",
        "protocol": "openai",
        "default_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-vl-plus",
        "suggested_models": ["qwen-vl-plus", "qwen2.5-vl-7b-instruct", "qwen-plus", "qwen-turbo"],
        "supports_vision": True,
        "requires_key": True,
        "note": "国内免代理直连；qwen-vl-* 系列支持直接看主画面截图。",
    },
    "deepseek": {
        "id": "deepseek",
        "label": "DeepSeek（纯文本超低成本）",
        "protocol": "openai",
        "default_base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "suggested_models": ["deepseek-chat", "deepseek-reasoner"],
        "supports_vision": False,
        "requires_key": True,
        "note": "国内直连；纯文本深度分析双方阵容与实时战绩/小地图坐标数据。",
    },
    "zhipu": {
        "id": "zhipu",
        "label": "智谱清言 GLM（支持多模态视觉）",
        "protocol": "openai",
        "default_base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4v-flash",
        "suggested_models": ["glm-4v-flash", "glm-4v-plus", "glm-4-flash"],
        "supports_vision": True,
        "requires_key": True,
        "note": "国内直连；glm-4v-flash 免费/极低成本支持看主画面。",
    },
    "doubao": {
        "id": "doubao",
        "label": "火山方舟 / 豆包（国内直连）",
        "protocol": "openai",
        "default_base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "default_model": "doubao-1-5-vision-pro-32k-250115",
        "suggested_models": ["doubao-1-5-vision-pro-32k-250115", "doubao-1-5-pro-32k-250115"],
        "supports_vision": True,
        "requires_key": True,
        "note": "在模型栏填入你的火山方舟推理接入点 ID 或模型名。",
    },
    "openai": {
        "id": "openai",
        "label": "OpenAI / OpenRouter / 通用中转站",
        "protocol": "openai",
        "default_base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "suggested_models": ["gpt-4o-mini", "gpt-4.1-mini", "claude-sonnet-4-20250514", "gemini-2.5-flash"],
        "supports_vision": True,
        "requires_key": True,
        "note": "兼容 OpenAI、OpenRouter、OneAPI/NewAPI 等任意第三方聚合中转站。",
    },
    "ollama": {
        "id": "ollama",
        "label": "本地 Ollama / LM Studio（完全免费离线）",
        "protocol": "openai",
        "default_base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen2.5vl:7b",
        "suggested_models": ["qwen2.5vl:7b", "llama3.2-vision", "qwen2.5:7b"],
        "supports_vision": True,
        "requires_key": False,
        "note": "零费用离线运行，API Key 可留空。",
    },
    "custom": {
        "id": "custom",
        "label": "自定义 OpenAI 兼容接口",
        "protocol": "openai",
        "default_base_url": "",
        "default_model": "",
        "suggested_models": [],
        "supports_vision": True,
        "requires_key": False,
        "note": "可接入任意私有 AI 助手网关或自定义兼容接口。",
    },
}


@dataclass
class LLMResponse:
    ok: bool
    text: str = ""
    parsed_json: Optional[Dict[str, Any]] = None
    latency_ms: int = 0
    provider: str = ""
    model: str = ""
    used_screenshot: bool = False
    error: str = ""


def parse_json_from_text(raw: str) -> Optional[Dict[str, Any]]:
    """Robustly extract a JSON object even if the model wraps it in markdown fences or prose."""
    if not raw:
        return None
    s = raw.strip()
    # Direct parse
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fenced ```json ... ```
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Outermost { ... }
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def mask_api_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:4]}...{k[-4:]}"


class LLMClient:
    """Zero-SDK universal client supporting native Gemini REST and OpenAI-compatible endpoints."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._session = requests.Session()

    def _preset(self) -> Dict[str, Any]:
        return PROVIDER_PRESETS.get(self.config.provider, PROVIDER_PRESETS["custom"])

    def supports_vision(self) -> bool:
        preset = self._preset()
        if not self.config.send_screenshot:
            return False
        if not preset.get("supports_vision", True):
            return False
        # Avoid sending images to known text-only models under multi-model providers
        low = (self.config.model or "").lower()
        if any(tok in low for tok in ("deepseek-chat", "deepseek-reasoner", "qwen-turbo", "qwen-plus", "glm-4-flash")):
            if "vl" not in low and "vision" not in low:
                return False
        return True

    def is_ready(self) -> bool:
        preset = self._preset()
        if not self.config.model.strip():
            return False
        if not self.config.base_url.strip():
            return False
        if preset.get("requires_key", True) and not self.config.api_key.strip():
            return False
        return True

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: Optional[bytes] = None,
        max_tokens: int = 380,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        preset = self._preset()
        provider_id = self.config.provider
        model = self.config.model.strip()

        if not self.is_ready():
            return LLMResponse(
                ok=False,
                provider=provider_id,
                model=model,
                error="尚未完整配置模型地址、模型名称或 API Key",
            )

        use_img = bool(image_jpeg and self.supports_vision())
        protocol = preset.get("protocol", "openai")
        # If user selected gemini preset but pointed to an OpenAI-style /v1 proxy, auto-route to OpenAI protocol!
        base = self.config.base_url.strip().rstrip("/")
        if protocol == "gemini" and base.endswith("/v1") and "generativelanguage.googleapis.com" not in base:
            protocol = "openai"

        # Bypass system proxy only for localhost Ollama / local gateways
        self._session.trust_env = not ("127.0.0.1" in base or "localhost" in base)

        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                if protocol == "gemini":
                    text = self._call_gemini_native(
                        base=base,
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        image_jpeg=image_jpeg if use_img else None,
                        max_tokens=max_tokens,
                    )
                else:
                    text = self._call_openai_compat(
                        base=base,
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        image_jpeg=image_jpeg if use_img else None,
                        max_tokens=max_tokens,
                    )
                latency_ms = int((time.perf_counter() - t0) * 1000)
                parsed = parse_json_from_text(text)
                return LLMResponse(
                    ok=True,
                    text=text,
                    parsed_json=parsed,
                    latency_ms=latency_ms,
                    provider=provider_id,
                    model=model,
                    used_screenshot=use_img,
                )
            except requests.HTTPError as exc:
                status_code = exc.response.status_code if exc.response is not None else 0
                if status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(0.6)
                    continue
                latency_ms = int((time.perf_counter() - t0) * 1000)
                body = ""
                if exc.response is not None:
                    body = (exc.response.text or "")[:240]
                return LLMResponse(
                    ok=False,
                    latency_ms=latency_ms,
                    provider=provider_id,
                    model=model,
                    error=f"HTTP {status_code or ''}: {body or exc}",
                )
            except requests.RequestException as exc:
                # Retry once on transient proxy SSL EOF / connection reset
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.35)
                    continue
            except Exception as exc:
                last_exc = exc
                break

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return LLMResponse(
            ok=False,
            latency_ms=latency_ms,
            provider=provider_id,
            model=model,
            error=str(last_exc or "Unknown LLM error"),
        )

    def _call_gemini_native(
        self,
        base: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: Optional[bytes],
        max_tokens: int,
    ) -> str:
        # Handle both .../v1beta and bare host
        if not base.endswith(("v1beta", "v1")):
            base = f"{base}/v1beta"
        url = f"{base}/models/{model}:generateContent"
        parts: List[Dict[str, Any]] = [{"text": user_prompt}]
        if image_jpeg:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(image_jpeg).decode("ascii"),
                    }
                }
            )
        payload: Dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.25,
                "maxOutputTokens": max(max_tokens, 600),
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.config.api_key.strip(),
        }
        resp = self._session.post(url, json=payload, headers=headers, timeout=self.config.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini 未返回候选内容: {str(data)[:200]}")
        out_parts = (candidates[0].get("content") or {}).get("parts") or []
        # Skip internal thought parts if returned by thinking-capable Gemini 3.x models
        answer_parts = [p for p in out_parts if not p.get("thought")]
        chosen = answer_parts or out_parts
        return "".join(str(p.get("text", "")) for p in chosen).strip()

    def _call_openai_compat(
        self,
        base: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: Optional[bytes],
        max_tokens: int,
    ) -> str:
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        if image_jpeg:
            b64 = base64.b64encode(image_jpeg).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}},
            ]
        else:
            user_content = user_prompt

        payload: Dict[str, Any] = {
            "model": model,
            "temperature": 0.25,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key.strip():
            headers["Authorization"] = f"Bearer {self.config.api_key.strip()}"

        resp = self._session.post(url, json=payload, headers=headers, timeout=self.config.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"模型未返回内容: {str(data)[:200]}")
        msg = choices[0].get("message") or {}
        content = msg.get("content", "")
        if isinstance(content, list):
            return "".join(str(c.get("text", "")) for c in content if isinstance(c, dict)).strip()
        return str(content).strip()

    def test_connection(self) -> LLMResponse:
        return self.complete_json(
            system_prompt="You are a concise LoL coach. Reply ONLY with valid JSON.",
            user_prompt='请返回JSON：{"status":"ok","reply":"连接成功，中单AI慢脑已就绪"}',
            image_jpeg=None,
            max_tokens=80,
        )
