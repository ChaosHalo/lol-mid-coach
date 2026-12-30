from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests

from lol_coach.config import LLMConfig


PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "gemini": {
        "id": "gemini",
        "label": "Google Gemini（含 Gemini 4 Neon / Carbon / Hydrogen / 3.8）",
        "protocol": "gemini",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "default_model": "gemini-3.5-flash-lite",
        "suggested_models": [
            "gemini-4-neon",
            "gemini-4-helium",
            "gemini-4-carbon",
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-pro-preview",
            "gemini-pro-latest",
            "gemini-flash-latest",
        ],
        "supports_vision": True,
        "requires_key": True,
        "note": "支持原生 Gemini 4 Neon/Helium/Carbon/Hydrogen 与 3.x 全系列；点击下方「拉取可用模型」可获取你当前 Key 的实时模型列表（注：Neon/Carbon/Pro 在官方 API 需开通付费计费，免费 Key 易报 429）。",
    },
    "qwen": {
        "id": "qwen",
        "label": "阿里云百炼 / 通义千问（国内直连极快）",
        "protocol": "openai",
        "default_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-vl-max",
        "suggested_models": ["qwen-vl-max", "qwen-vl-plus", "qwen2.5-vl-72b-instruct", "qwen2.5-vl-7b-instruct", "qwen-max", "qwen-plus", "qwen-turbo"],
        "supports_vision": True,
        "requires_key": True,
        "note": "国内免代理直连；qwen-vl-max / qwen-vl-plus 支持直接看游戏主画面与 Tab 截图。",
    },
    "deepseek": {
        "id": "deepseek",
        "label": "DeepSeek（R1 深度推理 / V3 超低成本）",
        "protocol": "openai",
        "default_base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-reasoner",
        "suggested_models": ["deepseek-reasoner", "deepseek-chat"],
        "supports_vision": False,
        "requires_key": True,
        "note": "国内直连；deepseek-reasoner (R1) 逻辑推理强，适合高置信度宏观决策分析。",
    },
    "zhipu": {
        "id": "zhipu",
        "label": "智谱清言 GLM（支持多模态视觉）",
        "protocol": "openai",
        "default_base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4v-plus",
        "suggested_models": ["glm-4.5v", "glm-4v-plus", "glm-4v-flash", "glm-4.5", "glm-4-plus", "glm-4-flash"],
        "supports_vision": True,
        "requires_key": True,
        "note": "国内直连；glm-4.5v / glm-4v-plus 支持看主画面与 Tab 面板。",
    },
    "doubao": {
        "id": "doubao",
        "label": "火山方舟 / 豆包（国内直连）",
        "protocol": "openai",
        "default_base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "default_model": "doubao-1-5-vision-pro-32k-250115",
        "suggested_models": ["doubao-1-5-vision-pro-32k-250115", "doubao-1-5-thinking-pro-250415", "doubao-1-5-pro-32k-250115"],
        "supports_vision": True,
        "requires_key": True,
        "note": "在模型栏填入你的火山方舟推理接入点 ID 或模型名。",
    },
    "openai": {
        "id": "openai",
        "label": "OpenAI / OpenRouter / 通用中转站（可填 Neon/Claude/GPT）",
        "protocol": "openai",
        "default_base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4.1",
        "suggested_models": [
            "gpt-5",
            "gpt-4.1",
            "gpt-4o",
            "gpt-4o-mini",
            "claude-sonnet-4-5",
            "claude-opus-4-1",
            "gemini-4-neon",
            "gemini-3.5-flash",
            "o4-mini",
        ],
        "supports_vision": True,
        "requires_key": True,
        "note": "兼容 OpenAI、OpenRouter、OneAPI/NewAPI 等任意第三方聚合中转站；点击「拉取可用模型」可自动读取中转站全部模型。",
    },
    "ollama": {
        "id": "ollama",
        "label": "本地 Ollama / LM Studio（完全免费离线）",
        "protocol": "openai",
        "default_base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen2.5vl:7b",
        "suggested_models": ["qwen2.5vl:7b", "gemma4:26b", "llama3.2-vision", "deepseek-r1:14b", "qwen2.5:14b"],
        "supports_vision": True,
        "requires_key": False,
        "note": "零费用离线运行，API Key 可留空；点击「拉取可用模型」自动扫描本机已下载模型。",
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
        "note": "可接入任意私有 AI 助手网关或自定义兼容接口，支持自动拉取模型列表。",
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

    def list_models(self) -> Dict[str, Any]:
        """Fetch live selectable model IDs from the configured Gemini or OpenAI-compatible endpoint."""
        preset = self._preset()
        base = (self.config.base_url or preset.get("default_base_url", "")).strip().rstrip("/")
        if not base:
            return {"ok": False, "models": [], "error": "请先填写接口 Base URL"}

        protocol = preset.get("protocol", "openai")
        if protocol == "gemini" and base.endswith("/v1") and "generativelanguage.googleapis.com" not in base:
            protocol = "openai"

        self._session.trust_env = not ("127.0.0.1" in base or "localhost" in base)
        try:
            if protocol == "gemini":
                if not self.config.api_key.strip():
                    return {"ok": False, "models": [], "error": "请先填写 Gemini API Key"}
                gbase = base if base.endswith(("v1beta", "v1")) else f"{base}/v1beta"
                url = f"{gbase}/models"
                resp = self._session.get(
                    url,
                    headers={"x-goog-api-key": self.config.api_key.strip()},
                    timeout=min(12.0, float(self.config.timeout_sec or 12.0)),
                )
                resp.raise_for_status()
                items = resp.json().get("models") or []
                out: List[str] = []
                for m in items:
                    methods = m.get("supportedGenerationMethods") or []
                    if "generateContent" not in methods:
                        continue
                    mid = str(m.get("name", "")).replace("models/", "").strip()
                    low = mid.lower()
                    # Exclude non-chat specialized image/tts/music/robotics models
                    if any(skip in low for skip in ("-tts", "-image", "nano-banana", "lyria", "transcribe", "robotics", "computer-use")):
                        continue
                    if mid:
                        out.append(mid)
                # Put Gemini 4 & newest 3.x models first
                priority = [
                    "gemini-4-neon", "gemini-4-helium", "gemini-4-carbon", "gemini-4-hydrogen",
                    "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash",
                    "gemini-3.5-flash", "gemini-3.5-flash-lite",
                    "gemini-3.1-pro-preview", "gemini-pro-latest", "gemini-flash-latest",
                ]
                rank = {m: i for i, m in enumerate(priority)}
                out = sorted(set(out), key=lambda x: (rank.get(x, 999), x))
                return {"ok": True, "models": out, "count": len(out)}
            else:
                url = base[:-len("/chat/completions")] + "/models" if base.endswith("/chat/completions") else f"{base}/models"
                headers = {}
                if self.config.api_key.strip():
                    headers["Authorization"] = f"Bearer {self.config.api_key.strip()}"
                resp = self._session.get(url, headers=headers, timeout=min(12.0, float(self.config.timeout_sec or 12.0)))
                resp.raise_for_status()
                data = resp.json()
                raw_list = data.get("data") if isinstance(data, dict) else (data if isinstance(data, list) else [])
                out = sorted({str(item.get("id", "")).strip() for item in (raw_list or []) if isinstance(item, dict) and item.get("id")})
                return {"ok": True, "models": out, "count": len(out)}
        except requests.HTTPError as exc:
            sc = exc.response.status_code if exc.response is not None else 0
            return {"ok": False, "models": [], "error": f"拉取模型列表失败 (HTTP {sc})"}
        except Exception as exc:
            return {"ok": False, "models": [], "error": f"拉取模型列表失败: {exc}"}

    def _complete_single_model(
        self,
        protocol: str,
        base: str,
        provider_id: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: Optional[bytes],
        use_img: bool,
        max_tokens: int,
    ) -> Tuple[LLMResponse, int]:
        t0 = time.perf_counter()
        last_exc: Optional[Exception] = None
        last_status = 0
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
                return (
                    LLMResponse(
                        ok=True,
                        text=text,
                        parsed_json=parsed,
                        latency_ms=latency_ms,
                        provider=provider_id,
                        model=model,
                        used_screenshot=use_img,
                    ),
                    200,
                )
            except requests.HTTPError as exc:
                status_code = exc.response.status_code if exc.response is not None else 0
                last_status = status_code
                if status_code in (500, 502, 503, 504) and attempt == 0:
                    time.sleep(0.6)
                    continue
                latency_ms = int((time.perf_counter() - t0) * 1000)
                body = ""
                if exc.response is not None:
                    body = (exc.response.text or "")[:240]
                friendly = f"HTTP {status_code or ''}: {body or exc}"
                if status_code == 429:
                    friendly = f"HTTP 429 ({model} 额度不足/需付费计费或限流): {body or exc}"
                elif status_code == 503:
                    friendly = f"HTTP 503 ({model} 官方服务高负载，可重试或配置备用模型): {body or exc}"
                return (
                    LLMResponse(
                        ok=False,
                        latency_ms=latency_ms,
                        provider=provider_id,
                        model=model,
                        error=friendly,
                    ),
                    status_code,
                )
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.35)
                    continue
            except Exception as exc:
                last_exc = exc
                break

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return (
            LLMResponse(
                ok=False,
                latency_ms=latency_ms,
                provider=provider_id,
                model=model,
                error=str(last_exc or "Unknown LLM error"),
            ),
            last_status,
        )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: Optional[bytes] = None,
        max_tokens: int = 380,
        allow_fallback: bool = True,
    ) -> LLMResponse:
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
        base = self.config.base_url.strip().rstrip("/")
        if protocol == "gemini" and base.endswith("/v1") and "generativelanguage.googleapis.com" not in base:
            protocol = "openai"

        self._session.trust_env = not ("127.0.0.1" in base or "localhost" in base)

        res, status = self._complete_single_model(
            protocol=protocol,
            base=base,
            provider_id=provider_id,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_jpeg=image_jpeg,
            use_img=use_img,
            max_tokens=max_tokens,
        )
        fb = (self.config.fallback_model or "").strip() if allow_fallback else ""
        if not res.ok and fb and fb != model and status in (0, 429, 500, 502, 503, 504):
            res_fb, _ = self._complete_single_model(
                protocol=protocol,
                base=base,
                provider_id=provider_id,
                model=fb,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_jpeg=image_jpeg,
                use_img=use_img,
                max_tokens=max_tokens,
            )
            if res_fb.ok:
                return res_fb
        return res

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
        gen_cfg: Dict[str, Any] = {
            "temperature": 0.2,
            "maxOutputTokens": max(max_tokens, 2048),
            "responseMimeType": "application/json",
        }
        tl = (self.config.thinking_level or "low").strip().upper()
        if tl in ("LOW", "MEDIUM", "HIGH") and "gemini-" in model.lower() and "lite" not in model.lower():
            gen_cfg["thinkingConfig"] = {"thinkingLevel": tl}
        payload: Dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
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
            allow_fallback=False,
        )
