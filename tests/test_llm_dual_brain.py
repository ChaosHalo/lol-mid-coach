from __future__ import annotations

import json
from typing import Any, Dict, List
from unittest.mock import MagicMock

from lol_coach.capture.screen import DemoScenarioProvider
from lol_coach.config import AppConfig, LLMConfig
from lol_coach.engine.coordinator import CoachCoordinator
from lol_coach.llm.brain import DualBrainCoach
from lol_coach.llm.providers import PROVIDER_PRESETS, LLMClient, mask_api_key, parse_json_from_text
from lol_coach.models import OpeningMatchupPlan, VoiceAlert
from lol_coach.vision.minimap_tracker import MinimapTracker


def test_provider_presets_cover_gemini_and_all_major_providers() -> None:
    for pid in ("gemini", "qwen", "deepseek", "zhipu", "doubao", "openai", "ollama", "custom"):
        assert pid in PROVIDER_PRESETS
    assert PROVIDER_PRESETS["gemini"]["protocol"] == "gemini"
    assert PROVIDER_PRESETS["gemini"]["supports_vision"] is True
    assert PROVIDER_PRESETS["ollama"]["requires_key"] is False
    assert PROVIDER_PRESETS["deepseek"]["supports_vision"] is False


def test_json_extraction_handles_fences_and_prose() -> None:
    raw = '好的，以下是分析：\n```json\n{"wave_action": "强推", "confidence": 88}\n```'
    parsed = parse_json_from_text(raw)
    assert parsed == {"wave_action": "强推", "confidence": 88}
    assert mask_api_key("AIzaSy1234567890abcd") == "AIza...abcd"


def test_gemini_native_request_format_with_vision() -> None:
    cfg = LLMConfig(
        enabled=True,
        provider="gemini",
        api_key="test-gemini-key",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-flash",
        send_screenshot=True,
    )
    client = LLMClient(cfg)
    assert client.is_ready() is True
    assert client.supports_vision() is True

    captured: Dict[str, Any] = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": '{"wave_action":"强推","priority_call":"推完进河道跳大抓下","reasoning":["下路压深"],"confidence":90}'}
                        ]
                    }
                }
            ]
        }
        return resp

    client._session.post = fake_post  # type: ignore[method-assign]
    out = client.complete_json("sys", "user", image_jpeg=b"\xff\xd8\xffdemo")
    assert out.ok is True
    assert out.used_screenshot is True
    assert "models/gemini-2.5-flash:generateContent" in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "test-gemini-key"
    parts = captured["json"]["contents"][0]["parts"]
    assert len(parts) == 2 and "inline_data" in parts[1]
    assert out.parsed_json["wave_action"] == "强推"


def test_openai_compat_provider_and_deepseek_text_only_guard() -> None:
    # DeepSeek text-only must skip screenshot even when send_screenshot=True
    ds_cfg = LLMConfig(
        enabled=True,
        provider="deepseek",
        api_key="sk-test",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        send_screenshot=True,
    )
    ds_client = LLMClient(ds_cfg)
    assert ds_client.supports_vision() is False

    # Ollama local does NOT require an API key
    ol_cfg = LLMConfig(
        enabled=True,
        provider="ollama",
        api_key="",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5vl:7b",
        send_screenshot=True,
    )
    ol_client = LLMClient(ol_cfg)
    assert ol_client.is_ready() is True
    assert ol_client.supports_vision() is True

    captured: Dict[str, Any] = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "choices": [
                {"message": {"content": '{"wave_action":"控线","priority_call":"控线防盲僧","reasoning":["打野消失"],"confidence":82}'}}
            ]
        }
        return resp

    ol_client._session.post = fake_post  # type: ignore[method-assign]
    res = ol_client.complete_json("sys", "usr", image_jpeg=b"\xff\xd8img")
    assert res.ok is True
    assert res.used_screenshot is True
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert "Authorization" not in captured["headers"]
    assert res.parsed_json["priority_call"] == "控线防盲僧"


def test_dual_brain_opening_bias_and_manual_analysis_voice_hook() -> None:
    cfg = AppConfig()
    cfg.vision.use_ddragon_icons = False
    cfg.llm = LLMConfig(
        enabled=False,  # Manual trigger only in test
        provider="gemini",
        api_key="dummy-key",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-flash",
        send_screenshot=False,
        voice_announce=True,
    )

    spoken: List[VoiceAlert] = []
    brain = DualBrainCoach(cfg.llm, on_voice_alert=spoken.append)
    # Inject a precomputed opening plan with +12 gank bias
    brain._opening_plan = OpeningMatchupPlan(
        lane_plan="三级前抢线权",
        jg_warning="盲僧速三抓中",
        roam_target="优先抓下",
        gank_bias=12.0,
        roam_bot_bias=10.0,
    )

    demo = DemoScenarioProvider(size=280, demo_champion="Pantheon")
    tracker = MinimapTracker(cfg.vision)
    tracker.register_custom_templates(demo.get_synthetic_templates())
    gs, frame = demo.build_at_time(DemoScenarioProvider.START_TIME + 55.0)

    coord_plain = CoachCoordinator(cfg, tracker, dual_brain=None)
    snap_plain, _ = coord_plain.process_tick(gs, frame, include_preview=False)

    coord_dual = CoachCoordinator(cfg, tracker, dual_brain=brain)
    snap_dual, _ = coord_dual.process_tick(gs, frame, include_preview=False)
    assert snap_dual.gank.probability > snap_plain.gank.probability
    assert snap_dual.roam_bot.score > snap_plain.roam_bot.score
    assert snap_dual.opening_plan is not None and snap_dual.opening_plan.roam_target == "优先抓下"

    # Mock LLMClient response for manual tactical callout
    fake_resp = MagicMock()
    fake_resp.ok = True
    fake_resp.parsed_json = {
        "wave_action": "推线游走",
        "priority_call": "潘森快推线去河道跳大抓下",
        "reasoning": ["敌方下路压深", "血量优势明显"],
        "confidence": 91,
    }
    fake_resp.used_screenshot = False
    fake_resp.provider = "gemini"
    fake_resp.model = "gemini-2.5-flash"
    fake_resp.latency_ms = 420
    brain.client.complete_json = MagicMock(return_value=fake_resp)  # type: ignore[method-assign]

    advice = brain.trigger_manual_analysis(
        gs, snap_dual.minimap, snap_dual.wave_clock, snap_dual.gank, snap_dual.wave, snap_dual.roam_top, snap_dual.roam_bot
    )
    assert advice.wave_action == "推线游走"
    assert advice.confidence == 91
    assert len(spoken) == 1 and "跳大抓下" in spoken[0].text


def test_secrets_isolated_from_config_json(tmp_path) -> None:
    cfg = AppConfig()
    cfg.llm.api_key = "SUPER-SECRET-KEY-9999"
    cfg_path = tmp_path / "config.json"
    cfg.save(cfg_path)

    # config.json itself must NOT contain the raw secret!
    raw_cfg_text = cfg_path.read_text(encoding="utf-8")
    assert "SUPER-SECRET-KEY-9999" not in raw_cfg_text
    assert (tmp_path / "secrets.local.json").exists()

    # Loading config.json automatically restores the secret from secrets.local.json
    reloaded = AppConfig.load(cfg_path)
    assert reloaded.llm.api_key == "SUPER-SECRET-KEY-9999"


def test_gemini_4_neon_thinking_config_list_models_and_fallback() -> None:
    import requests

    assert "gemini-4-neon" in PROVIDER_PRESETS["gemini"]["suggested_models"]
    assert "gemini-4-carbon" in PROVIDER_PRESETS["gemini"]["suggested_models"]
    assert "gemini-4-hydrogen" in PROVIDER_PRESETS["gemini"]["suggested_models"]

    cfg = LLMConfig(
        enabled=True,
        provider="gemini",
        api_key="test-key",
        model="gemini-4-neon",
        thinking_level="low",
        fallback_model="gemini-3.5-flash-lite",
    )
    client = LLMClient(cfg)

    # 1) Verify list_models sorts Gemini 4 Neon first and filters out non-chat TTS/image models
    mock_list_resp = MagicMock()
    mock_list_resp.raise_for_status.return_value = None
    mock_list_resp.json.return_value = {
        "models": [
            {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-2.5-flash-preview-tts", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-4-neon", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-4-hydrogen", "supportedGenerationMethods": ["generateContent"]},
        ]
    }
    client._session.get = MagicMock(return_value=mock_list_resp)
    listed = client.list_models()
    assert listed["ok"] is True
    assert listed["models"][0] == "gemini-4-neon"
    assert all("-tts" not in m for m in listed["models"])

    # 2) Verify primary 429 triggers automatic fallback_model & sends thinkingConfig for Neon
    called_payloads = []

    def fake_post(url, json=None, headers=None, timeout=None):
        called_payloads.append(json)
        if "gemini-4-neon" in url:
            err_resp = MagicMock()
            err_resp.status_code = 429
            err_resp.text = "quota exceeded"
            raise requests.HTTPError("429", response=err_resp)
        ok_resp = MagicMock()
        ok_resp.raise_for_status.return_value = None
        ok_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": '{"priority_call":"推线控河道","confidence":89}'}]}}]
        }
        return ok_resp

    client._session.post = fake_post
    res = client.complete_json("sys", "usr")
    assert res.ok is True
    assert res.model == "gemini-3.5-flash-lite"
    assert res.parsed_json["confidence"] == 89
    assert called_payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}
    assert called_payloads[0]["generationConfig"]["maxOutputTokens"] >= 2048

    # test_connection() must NOT mask primary failure via fallback
    res_test = client.test_connection()
    assert res_test.ok is False
    assert "429" in res_test.error

