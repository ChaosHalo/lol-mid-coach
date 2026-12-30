from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from lol_coach.config import UpdateConfig

logger = logging.getLogger(__name__)

# Special exit code recognized by 启动中单助手.bat to perform atomic app.new -> app swap & relaunch.
RESTART_FOR_UPDATE_EXIT_CODE = 42


def parse_semver(version_str: str) -> Tuple[int, ...]:
    """Parse semantic version strings like 'v0.2.1' or '0.10.0' into comparable integer tuples."""
    cleaned = (version_str or "0.0.0").strip().lstrip("vV")
    nums = [int(x) for x in re.findall(r"\d+", cleaned)]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:4])


def is_newer_version(remote_ver: str, local_ver: str) -> bool:
    return parse_semver(remote_ver) > parse_semver(local_ver)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def load_local_version(app_dir: Path) -> Dict[str, Any]:
    vpath = app_dir / "version.json"
    if vpath.exists():
        try:
            data = json.loads(vpath.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("version"):
                return data
        except Exception:
            pass
    return {"version": "0.1.0", "runtime_version": 1, "build_date": "", "notes": ""}


def load_runtime_version(root_dir: Path, fallback: int = 1) -> int:
    rt_file = root_dir / "runtime" / "runtime_version.txt"
    if rt_file.exists():
        try:
            return int(rt_file.read_text(encoding="utf-8").strip())
        except Exception:
            pass
    return fallback


@dataclass
class UpdateCheckResult:
    ok: bool
    current_version: str
    latest_version: str
    update_available: bool
    requires_full_reinstall: bool = False
    changelog: str = ""
    zip_url: str = ""
    zip_size: int = 0
    sha256: str = ""
    full_bundle_url: str = ""
    source_used: str = ""
    portable_mode: bool = False
    configured: bool = True
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _expand_candidate_urls(url: str, mirror_prefixes: List[str]) -> List[str]:
    """Build ordered download URLs with verified China direct/CDN fallbacks for GitHub URLs."""
    raw = (url or "").strip()
    if not raw:
        return []

    urls: List[str] = []

    def _add(u: str) -> None:
        if u and u not in urls:
            urls.append(u)

    # raw.githubusercontent.com/<owner>/<repo>/<branch>/<path> -> also add jsDelivr China/edge CDNs!
    m = re.match(
        r"^https://raw\.githubusercontent\.com/([^/]+)/([^/]+)/([^/]+)/(.+)$",
        raw,
    )
    if m:
        owner, repo, branch, rel_path = m.groups()
        for prefix in mirror_prefixes:
            p = (prefix or "").strip()
            _add(f"{p.rstrip('/')}/{raw}" if p else raw)
        _add(f"https://cdn.jsdelivr.net/gh/{owner}/{repo}@{branch}/{rel_path}")
        _add(f"https://fastly.jsdelivr.net/gh/{owner}/{repo}@{branch}/{rel_path}")
        return urls

    if "github.com/" in raw:
        for prefix in mirror_prefixes:
            p = (prefix or "").strip()
            _add(f"{p.rstrip('/')}/{raw}" if p else raw)
        _add(raw)
        return urls

    return [raw]


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract zip safely while blocking ZipSlip path traversal entries."""
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe zip entry blocked: {member.filename}")
            target = (dest_resolved / member_path).resolve()
            if dest_resolved != target and dest_resolved not in target.parents:
                raise ValueError(f"Unsafe zip destination blocked: {member.filename}")
        zf.extractall(dest_resolved)


class AppUpdater:
    """Handles GitHub Releases + China mirror hot-update check, SHA-256 verification, and staging.

    In Portable Friend Mode:
      root_dir/
        启动中单助手.bat
        config.json          <-- Never touched by updates!
        runtime/             <-- Heavy Python + OpenCV runtime (kept untouched)
        app/                 <-- Current live code
        app.new/             <-- Staged verified update; swapped atomically by launcher on exit code 42
        app.bak/             <-- Previous version backup for automatic crash rollback
    """

    def __init__(self, config: UpdateConfig, app_dir: Path) -> None:
        self.config = config
        self.app_dir = Path(app_dir).resolve()
        # Detect portable layout: <root>/app alongside <root>/runtime
        if self.app_dir.name == "app" and (self.app_dir.parent / "runtime").exists():
            self.portable_mode = True
            self.root_dir = self.app_dir.parent
        else:
            self.portable_mode = False
            self.root_dir = self.app_dir

        self._session = requests.Session()
        self._last_check: Optional[UpdateCheckResult] = None

    def current_version_info(self) -> Dict[str, Any]:
        info = load_local_version(self.app_dir)
        rt_ver = load_runtime_version(self.root_dir, fallback=int(info.get("runtime_version", 1)))
        return {
            "version": str(info.get("version", "0.1.0")),
            "runtime_version": rt_ver,
            "build_date": str(info.get("build_date", "")),
            "notes": str(info.get("notes", "")),
            "portable_mode": self.portable_mode,
        }

    def resolve_manifest_url(self) -> str:
        if self.config.manifest_url.strip():
            return self.config.manifest_url.strip()
        repo = self.config.github_repo.strip().strip("/")
        if repo:
            branch = (self.config.github_branch or "main").strip()
            return f"https://raw.githubusercontent.com/{repo}/{branch}/releases/manifest.json"
        return ""

    def clear_just_updated_flag(self) -> None:
        """Called once the FastAPI app boots cleanly, confirming the update succeeded (disables rollback)."""
        flag = self.root_dir / ".just_updated"
        if flag.exists():
            try:
                flag.unlink()
            except Exception:
                pass

    def check_for_updates(self) -> UpdateCheckResult:
        local = self.current_version_info()
        cur_ver = local["version"]
        cur_rt = int(local["runtime_version"])

        manifest_base = self.resolve_manifest_url()
        if not manifest_base:
            res = UpdateCheckResult(
                ok=False,
                current_version=cur_ver,
                latest_version=cur_ver,
                update_available=False,
                portable_mode=self.portable_mode,
                configured=False,
                error="尚未配置更新源（请在设置中填写 GitHub 仓库名如 Owner/lol-mid-coach 或自定义 manifest.json 地址）",
            )
            self._last_check = res
            return res

        candidates = _expand_candidate_urls(manifest_base, self.config.mirror_prefixes)
        last_err = ""
        manifest: Optional[Dict[str, Any]] = None
        used_url = ""

        for url in candidates:
            try:
                # Allow local file:// or localhost test URLs without proxy interference
                use_trust_env = not ("127.0.0.1" in url or "localhost" in url)
                self._session.trust_env = use_trust_env
                resp = self._session.get(url, timeout=self.config.timeout_sec)
                resp.raise_for_status()
                manifest = resp.json()
                used_url = url
                break
            except Exception as exc:
                last_err = str(exc)
                logger.debug("Manifest fetch failed for %s: %s", url, exc)

        if manifest is None:
            res = UpdateCheckResult(
                ok=False,
                current_version=cur_ver,
                latest_version=cur_ver,
                update_available=False,
                portable_mode=self.portable_mode,
                configured=True,
                error=f"检查更新失败（所有镜像均无法连接）: {last_err}",
            )
            self._last_check = res
            return res

        latest_ver = str(manifest.get("version", cur_ver))
        min_rt = int(manifest.get("min_runtime_version", 1) or 1)
        available = is_newer_version(latest_ver, cur_ver)
        requires_full = available and (min_rt > cur_rt)

        res = UpdateCheckResult(
            ok=True,
            current_version=cur_ver,
            latest_version=latest_ver,
            update_available=available,
            requires_full_reinstall=requires_full,
            changelog=str(manifest.get("changelog", "")),
            zip_url=str(manifest.get("zip_url", "")),
            zip_size=int(manifest.get("zip_size", 0) or 0),
            sha256=str(manifest.get("sha256", "")).strip().lower(),
            full_bundle_url=str(manifest.get("full_bundle_url", "")),
            source_used=used_url,
            portable_mode=self.portable_mode,
            configured=True,
        )
        self._last_check = res
        return res

    def stage_update(self, check_result: Optional[UpdateCheckResult] = None) -> Dict[str, Any]:
        """Download, SHA-256 verify, and stage the new code into app.new/ ready for atomic swap."""
        info = check_result or self._last_check or self.check_for_updates()
        if not info.ok:
            raise RuntimeError(info.error or "检查更新失败")
        if not info.update_available:
            return {"ok": True, "already_latest": True, "version": info.current_version}
        if info.requires_full_reinstall:
            raise RuntimeError(
                f"新版本 v{info.latest_version} 升级了底层运行库，请下载新版完整便携包：{info.full_bundle_url or 'GitHub Releases'}"
            )
        if not info.zip_url:
            raise RuntimeError("manifest.json 中缺少 zip_url")

        tmp_dir = self.root_dir / "_update_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        zip_path = tmp_dir / f"update_v{info.latest_version}.zip"

        # 1) Download zip with mirror fallback
        candidates = _expand_candidate_urls(info.zip_url, self.config.mirror_prefixes)
        downloaded = False
        last_err = ""
        used_url = ""
        for url in candidates:
            try:
                self._session.trust_env = not ("127.0.0.1" in url or "localhost" in url)
                with self._session.get(url, stream=True, timeout=max(15.0, self.config.timeout_sec * 2)) as r:
                    r.raise_for_status()
                    with zip_path.open("wb") as f:
                        for chunk in r.iter_content(chunk_size=65536):
                            if chunk:
                                f.write(chunk)
                downloaded = True
                used_url = url
                break
            except Exception as exc:
                last_err = str(exc)
                logger.debug("Update zip download failed for %s: %s", url, exc)

        if not downloaded or not zip_path.exists():
            raise RuntimeError(f"下载更新包失败: {last_err}")

        # 2) Strict SHA-256 verification
        actual_sha = sha256_file(zip_path)
        if info.sha256 and actual_sha != info.sha256:
            zip_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"更新包 SHA-256 校验不通过（期望 {info.sha256[:12]}...，实际 {actual_sha[:12]}...），已取消更新"
            )

        # 3) Safe extraction into staging directory
        staging_dir = self.root_dir / "app.new"
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        _safe_extract_zip(zip_path, staging_dir)

        # Validate required entry points exist in extracted bundle
        for required_rel in ("run.py", "version.json", "lol_coach/__init__.py"):
            if not (staging_dir / required_rel).exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise RuntimeError(f"更新包结构不完整，缺少必要文件: {required_rel}")

        # Clean temp zip
        shutil.rmtree(tmp_dir, ignore_errors=True)

        if self.portable_mode:
            # Write pending marker; launcher swaps app.new -> app cleanly once Python exits with code 42
            marker = self.root_dir / ".pending_update"
            marker.write_text(
                json.dumps(
                    {
                        "from_version": info.current_version,
                        "to_version": info.latest_version,
                        "source": used_url,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            return {
                "ok": True,
                "staged": True,
                "portable_mode": True,
                "target_version": info.latest_version,
                "restart_required": True,
                "message": f"v{info.latest_version} 已校验完成，正在自动应用更新并重启...",
            }

        # Non-portable dev checkout: apply in-place safely by copying files from app.new -> app_dir
        # (preserves config.json and .venv untouched)
        self._apply_inplace_dev(staging_dir)
        shutil.rmtree(staging_dir, ignore_errors=True)
        return {
            "ok": True,
            "staged": False,
            "portable_mode": False,
            "target_version": info.latest_version,
            "restart_required": True,
            "message": f"v{info.latest_version} 代码已更新，请重启程序生效（便携版可自动重启）",
        }

    def _apply_inplace_dev(self, staging_dir: Path) -> None:
        protected = {"config.json", ".venv", "assets", "dist", "build_cache"}
        for item in staging_dir.iterdir():
            if item.name in protected:
                continue
            dest = self.app_dir / item.name
            if item.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)
