from __future__ import annotations

import functools
import http.server
import json
import threading
import zipfile
from pathlib import Path

import pytest

from lol_coach.config import UpdateConfig
from lol_coach.updater import (
    AppUpdater,
    _expand_candidate_urls,
    _safe_extract_zip,
    is_newer_version,
    sha256_file,
)


def _start_static_server(directory: Path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))

    class QuietServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    # Suppress noisy stderr access logs during tests
    class SilentHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, format, *args):  # noqa: A002
            pass

    srv = QuietServer(("127.0.0.1", 0), SilentHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def _make_valid_patch_zip(zip_path: Path, version: str = "0.2.0") -> str:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("run.py", "print('new version')\n")
        zf.writestr("lol_coach/__init__.py", f"__version__ = '{version}'\n")
        zf.writestr(
            "version.json",
            json.dumps({"version": version, "runtime_version": 1, "notes": "test"}),
        )
    return sha256_file(zip_path)


def test_semver_comparison() -> None:
    assert is_newer_version("0.2.0", "0.1.0") is True
    assert is_newer_version("0.10.0", "0.2.0") is True
    assert is_newer_version("v1.0.0", "0.9.9") is True
    assert is_newer_version("0.1.0", "0.1.0") is False
    assert is_newer_version("0.1.0", "0.2.0") is False


def test_github_mirror_url_expansion() -> None:
    urls = _expand_candidate_urls(
        "https://raw.githubusercontent.com/Foo/Bar/main/releases/manifest.json",
        ["", "https://gh-proxy.com/"],
    )
    assert urls == [
        "https://raw.githubusercontent.com/Foo/Bar/main/releases/manifest.json",
        "https://gh-proxy.com/https://raw.githubusercontent.com/Foo/Bar/main/releases/manifest.json",
        "https://cdn.jsdelivr.net/gh/Foo/Bar@main/releases/manifest.json",
        "https://fastly.jsdelivr.net/gh/Foo/Bar@main/releases/manifest.json",
    ]
    # Non-GitHub custom URL should not get GitHub proxy prepended
    custom = _expand_candidate_urls("https://cdn.example.com/manifest.json", ["", "https://gh-proxy.com/"])
    assert custom == ["https://cdn.example.com/manifest.json"]


def test_safe_extract_blocks_zipslip(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe zip entry"):
        _safe_extract_zip(bad_zip, tmp_path / "out")


def test_portable_hot_update_end_to_end_preserves_config(tmp_path: Path) -> None:
    # 1) Create fake portable install layout
    portable_root = tmp_path / "LoL中单助手"
    app_dir = portable_root / "app"
    rt_dir = portable_root / "runtime"
    (app_dir / "lol_coach").mkdir(parents=True)
    rt_dir.mkdir(parents=True)
    (rt_dir / "runtime_version.txt").write_text("1", encoding="utf-8")
    (app_dir / "version.json").write_text(json.dumps({"version": "0.1.0", "runtime_version": 1}), encoding="utf-8")
    (app_dir / "run.py").write_text("print('old')\n", encoding="utf-8")
    user_cfg = portable_root / "config.json"
    user_cfg.write_text('{"custom_roi": 2180}', encoding="utf-8")

    # 2) Serve v0.2.0 patch & manifest over local HTTP
    release_dir = tmp_path / "release_host"
    release_dir.mkdir()
    patch_zip = release_dir / "update_v0.2.0.zip"
    sha = _make_valid_patch_zip(patch_zip, version="0.2.0")

    srv, base_url = _start_static_server(release_dir)
    try:
        (release_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "version": "0.2.0",
                    "min_runtime_version": 1,
                    "changelog": "优化克烈6级游走提示",
                    "zip_url": f"{base_url}/update_v0.2.0.zip",
                    "zip_size": patch_zip.stat().st_size,
                    "sha256": sha,
                }
            ),
            encoding="utf-8",
        )

        updater = AppUpdater(
            UpdateConfig(manifest_url=f"{base_url}/manifest.json", timeout_sec=5.0),
            app_dir=app_dir,
        )
        assert updater.portable_mode is True

        check = updater.check_for_updates()
        assert check.ok is True
        assert check.update_available is True
        assert check.latest_version == "0.2.0"
        assert check.requires_full_reinstall is False

        stage = updater.stage_update(check)
        assert stage["ok"] is True
        assert stage["staged"] is True
        assert stage["restart_required"] is True
        assert (portable_root / "app.new" / "run.py").exists()
        assert (portable_root / ".pending_update").exists()
        # User config outside app/ MUST remain untouched!
        assert user_cfg.read_text(encoding="utf-8") == '{"custom_roi": 2180}'
    finally:
        srv.shutdown()
        srv.server_close()


def test_corrupted_sha256_is_rejected(tmp_path: Path) -> None:
    portable_root = tmp_path / "portable"
    app_dir = portable_root / "app"
    (portable_root / "runtime").mkdir(parents=True)
    app_dir.mkdir(parents=True)
    (app_dir / "version.json").write_text(json.dumps({"version": "0.1.0", "runtime_version": 1}), encoding="utf-8")

    release_dir = tmp_path / "host"
    release_dir.mkdir()
    patch_zip = release_dir / "update_v0.2.0.zip"
    _make_valid_patch_zip(patch_zip, version="0.2.0")

    srv, base_url = _start_static_server(release_dir)
    try:
        (release_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "version": "0.2.0",
                    "min_runtime_version": 1,
                    "zip_url": f"{base_url}/update_v0.2.0.zip",
                    "sha256": "0" * 64,  # Wrong hash!
                }
            ),
            encoding="utf-8",
        )
        updater = AppUpdater(UpdateConfig(manifest_url=f"{base_url}/manifest.json"), app_dir=app_dir)
        check = updater.check_for_updates()
        with pytest.raises(RuntimeError, match="SHA-256"):
            updater.stage_update(check)
        assert not (portable_root / "app.new").exists()
    finally:
        srv.shutdown()
        srv.server_close()


def test_runtime_version_bump_requires_full_reinstall(tmp_path: Path) -> None:
    portable_root = tmp_path / "portable"
    app_dir = portable_root / "app"
    rt_dir = portable_root / "runtime"
    rt_dir.mkdir(parents=True)
    app_dir.mkdir(parents=True)
    (rt_dir / "runtime_version.txt").write_text("1", encoding="utf-8")
    (app_dir / "version.json").write_text(json.dumps({"version": "0.1.0", "runtime_version": 1}), encoding="utf-8")

    release_dir = tmp_path / "host"
    release_dir.mkdir()
    srv, base_url = _start_static_server(release_dir)
    try:
        (release_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "version": "1.0.0",
                    "min_runtime_version": 2,
                    "zip_url": f"{base_url}/update_v1.0.0.zip",
                    "full_bundle_url": "https://github.com/Foo/Bar/releases/latest",
                }
            ),
            encoding="utf-8",
        )
        updater = AppUpdater(UpdateConfig(manifest_url=f"{base_url}/manifest.json"), app_dir=app_dir)
        check = updater.check_for_updates()
        assert check.update_available is True
        assert check.requires_full_reinstall is True
        with pytest.raises(RuntimeError, match="底层运行库"):
            updater.stage_update(check)
    finally:
        srv.shutdown()
        srv.server_close()


def test_scheduled_auto_idle_defers_during_match_then_applies_when_idle(tmp_path: Path) -> None:
    import time
    from lol_coach.config import AppConfig
    from lol_coach.models import GameState
    from lol_coach.output.server import CoachRuntime, UpdateConfigRequest

    # Create simulated portable root
    portable_root = tmp_path / "LoL-Mid-Coach"
    app_dir = portable_root / "app"
    rt_dir = portable_root / "runtime"
    (app_dir / "lol_coach").mkdir(parents=True)
    rt_dir.mkdir(parents=True)
    (rt_dir / "runtime_version.txt").write_text("1", encoding="utf-8")
    (app_dir / "version.json").write_text(json.dumps({"version": "0.1.0", "runtime_version": 1}), encoding="utf-8")
    (app_dir / "run.py").write_text("print('old')\n", encoding="utf-8")

    # Serve v0.2.1 over local HTTP
    host_dir = tmp_path / "host"
    host_dir.mkdir()
    patch_zip = host_dir / "update_v0.2.1.zip"
    sha = _make_valid_patch_zip(patch_zip, version="0.2.1")
    srv, base_url = _start_static_server(host_dir)

    restart_called = {"count": 0}
    try:
        (host_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "version": "0.2.1",
                    "min_runtime_version": 1,
                    "changelog": "scheduled idle test",
                    "zip_url": f"{base_url}/update_v0.2.1.zip",
                    "zip_size": patch_zip.stat().st_size,
                    "sha256": sha,
                }
            ),
            encoding="utf-8",
        )

        cfg = AppConfig()
        cfg.voice.enabled = False
        cfg.vision.use_ddragon_icons = False
        cfg.update.policy = "scheduled_auto_idle"
        cfg.update.check_interval_min = 15
        cfg.update.manifest_url = f"{base_url}/manifest.json"
        cfg_path = portable_root / "config.json"
        cfg.save(cfg_path)

        runtime = CoachRuntime(
            cfg,
            cfg_path,
            mode="live",
            app_dir=app_dir,
            on_request_restart=lambda: restart_called.__setitem__("count", restart_called["count"] + 1),
        )
        # 1) Simulate player inside an ACTIVE live match -> must DEFER, never interrupt!
        runtime._cached_live_state = GameState(game_time=300.0, source="live", connected=True)
        runtime._run_scheduled_check_once()
        assert runtime._deferred_auto_update is True
        assert not (portable_root / "app.new").exists()
        assert restart_called["count"] == 0

        # 2) Simulate match ended (back in lobby / idle) -> must stage & request restart!
        runtime._cached_live_state = None
        runtime._maybe_auto_apply(runtime._last_update_check)
        time.sleep(0.8)
        assert runtime._deferred_auto_update is False
        assert (portable_root / "app.new" / "run.py").exists()
        assert restart_called["count"] == 1

        # 3) Test updating policy via API request persists cleanly
        res = runtime.update_source_config(UpdateConfigRequest(policy="manual", check_interval_min=60))
        assert res["policy"] == "manual"
        assert res["check_interval_min"] == 60
        assert AppConfig.load(cfg_path).update.policy == "manual"
    finally:
        srv.shutdown()
        srv.server_close()

