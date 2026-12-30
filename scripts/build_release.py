from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import date
from pathlib import Path
from typing import Iterable, List, Optional

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "dist"
RELEASES_DIR = ROOT_DIR / "releases"
CACHE_DIR = ROOT_DIR / "build_cache"

EMBED_PY_VERSION = "3.9.13"
EMBED_ZIP_NAME = f"python-{EMBED_PY_VERSION}-embed-amd64.zip"
EMBED_URLS = [
    f"https://mirrors.huaweicloud.com/python/{EMBED_PY_VERSION}/{EMBED_ZIP_NAME}",
    f"https://www.python.org/ftp/python/{EMBED_PY_VERSION}/{EMBED_ZIP_NAME}",
]

# Heavy dev-only packages excluded from the friend portable bundle to keep zip size lean.
EXCLUDED_SITE_PREFIXES = (
    "pip",
    "setuptools",
    "pkg_resources",
    "wheel",
    "pytest",
    "_pytest",
    "pluggy",
    "iniconfig",
    "pygments",
    "colorama",
    "_distutils_hack",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def iter_app_files(base_dir: Path) -> Iterable[Path]:
    """Yield all runtime Python/web/version source files belonging to app/."""
    for top_file in ("run.py", "version.json", "requirements.txt"):
        p = base_dir / top_file
        if p.exists():
            yield p
    pkg_dir = base_dir / "lol_coach"
    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        yield p


def build_patch_zip(version: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"update_v{version}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src in iter_app_files(ROOT_DIR):
            rel = src.relative_to(ROOT_DIR).as_posix()
            zf.write(src, arcname=rel)
    return zip_path


def download_embed_python() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = CACHE_DIR / EMBED_ZIP_NAME
    if cached.exists() and cached.stat().st_size > 4_000_000:
        print(f"[缓存] 使用已缓存的嵌入式 Python: {cached}")
        return cached

    session = requests.Session()
    last_err = ""
    for url in EMBED_URLS:
        print(f"[下载] 正在获取 Windows 嵌入式 Python ({url}) ...")
        try:
            with session.get(url, stream=True, timeout=30) as resp:
                resp.raise_for_status()
                tmp = cached.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                tmp.replace(cached)
            print(f"[完成] 已下载 {cached.name} ({cached.stat().st_size / 1024 / 1024:.1f} MB)")
            return cached
        except Exception as exc:
            last_err = str(exc)
            print(f"[重试] 下载失败: {exc}")

    raise RuntimeError(f"无法下载嵌入式 Python: {last_err}")


def _should_skip_site_entry(name: str) -> bool:
    low = name.lower()
    if low == "__pycache__" or low.endswith((".pyc", ".pyo")):
        return True
    for pref in EXCLUDED_SITE_PREFIXES:
        if low == pref or low.startswith(pref + "-") or low.startswith(pref + "."):
            return True
    return False


def build_portable_bundle(
    version: str,
    runtime_version: int,
    github_repo: str,
    manifest_url: str,
    out_dir: Path,
) -> Path:
    embed_zip = download_embed_python()
    venv_site = ROOT_DIR / ".venv" / "Lib" / "site-packages"
    if not venv_site.exists():
        raise RuntimeError(f"未找到虚拟环境依赖目录: {venv_site}，请先安装 requirements.txt")

    staging_root = CACHE_DIR / f"portable_v{version}"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    portable_dir = staging_root / f"LoL-Mid-Coach-v{version}"
    runtime_dir = portable_dir / "runtime"
    app_dir = portable_dir / "app"
    site_dest = runtime_dir / "Lib" / "site-packages"

    runtime_dir.mkdir(parents=True, exist_ok=True)
    app_dir.mkdir(parents=True, exist_ok=True)
    site_dest.mkdir(parents=True, exist_ok=True)

    # 1) Unpack embeddable Python into runtime/
    with zipfile.ZipFile(embed_zip, "r") as zf:
        zf.extractall(runtime_dir)

    # Configure python39._pth so runtime\python.exe finds site-packages AND ..\app
    pth_files = list(runtime_dir.glob("python*._pth"))
    if not pth_files:
        raise RuntimeError("嵌入式 Python 缺少 ._pth 配置文件")
    pth_file = pth_files[0]
    py_zip_name = next((p.name for p in runtime_dir.glob("python*.zip")), "python39.zip")
    pth_file.write_text(
        f"{py_zip_name}\n.\nLib\\site-packages\n..\\app\nimport site\n",
        encoding="utf-8",
    )
    (runtime_dir / "runtime_version.txt").write_text(str(runtime_version), encoding="utf-8")

    # 2) Copy pruned site-packages from .venv
    print("[打包] 正在复制纯 CPU 运行依赖到 runtime/Lib/site-packages ...")
    for item in venv_site.iterdir():
        if _should_skip_site_entry(item.name):
            continue
        dst = site_dest / item.name
        if item.is_dir():
            shutil.copytree(
                item,
                dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "tests", "test"),
            )
        else:
            shutil.copy2(item, dst)

    # 3) Copy clean app/ code
    for src in iter_app_files(ROOT_DIR):
        dst = app_dir / src.relative_to(ROOT_DIR)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # 4) Write friend-ready root config.json (outside app/ so updates never overwrite settings!)
    # SECURITY: Always strip personal API keys before packing for friends!
    base_cfg = json.loads((ROOT_DIR / "config.json").read_text(encoding="utf-8"))
    base_cfg.setdefault("voice", {})["enabled"] = True
    base_cfg.setdefault("update", {})["enabled"] = True
    base_cfg["update"]["auto_check_on_startup"] = True
    if github_repo:
        base_cfg["update"]["github_repo"] = github_repo
    if manifest_url:
        base_cfg["update"]["manifest_url"] = manifest_url
    base_cfg.setdefault("llm", {})["api_key"] = ""
    base_cfg["llm"]["enabled"] = False
    (portable_dir / "config.json").write_text(
        json.dumps(base_cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 5) Copy Windows launchers (enforce CRLF for .bat compatibility) & guide
    launcher_dir = ROOT_DIR / "launcher"
    for fname in ("启动中单助手.bat", "演示模式体验.bat", "使用说明.txt"):
        src = launcher_dir / fname
        if src.exists():
            text = src.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", "\r\n")
            (portable_dir / fname).write_bytes(text.encode("utf-8"))

    # 6) Pack final portable zip (ASCII filename so GitHub Releases URLs stay exact)
    bundle_name = f"LoL-Mid-Coach-v{version}-Portable.zip"
    bundle_zip = out_dir / bundle_name
    print(f"[压缩] 正在生成便携完整包 {bundle_name} ...")
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(portable_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(staging_root).as_posix()
                zf.write(file_path, arcname=rel)

    return bundle_zip


def write_manifest(
    version: str,
    runtime_version: int,
    changelog: str,
    patch_zip: Path,
    github_repo: str,
    github_branch: str,
    base_url: str,
    full_bundle_name: str,
    out_dir: Path,
) -> Path:
    patch_sha = sha256_file(patch_zip)
    patch_size = patch_zip.stat().st_size

    if base_url:
        b = base_url.rstrip("/")
        zip_url = f"{b}/{patch_zip.name}"
        full_url = f"{b}/{full_bundle_name}"
    elif github_repo:
        repo = github_repo.strip().strip("/")
        zip_url = f"https://raw.githubusercontent.com/{repo}/{github_branch}/releases/{patch_zip.name}"
        full_url = f"https://github.com/{repo}/releases/download/v{version}/{full_bundle_name}"
    else:
        zip_url = f"https://raw.githubusercontent.com/<OWNER>/<REPO>/{github_branch}/releases/{patch_zip.name}"
        full_url = f"https://github.com/<OWNER>/<REPO>/releases/download/v{version}/{full_bundle_name}"

    manifest = {
        "version": version,
        "min_runtime_version": runtime_version,
        "published_at": date.today().isoformat(),
        "changelog": changelog,
        "zip_filename": patch_zip.name,
        "zip_size": patch_size,
        "sha256": patch_sha,
        "zip_url": zip_url,
        "full_bundle_url": full_url,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="打包 LoL 中单助手发布产物：50KB 增量热更新包 + manifest.json + 免安装便携完整包"
    )
    parser.add_argument("--version", type=str, required=True, help="发布版本号，例如 0.1.0 或 0.1.1")
    parser.add_argument("--notes", type=str, default="优化中单决策策略与小地图识别体验", help="更新说明（会显示在朋友的更新弹窗里）")
    parser.add_argument("--repo", type=str, default="", help="GitHub 仓库（Owner/Repo），用于自动生成高速直连/CDN更新地址")
    parser.add_argument("--branch", type=str, default="main", help="Git 分支名（默认 main）")
    parser.add_argument("--base-url", type=str, default="", help="可选：自定义静态托管前缀 URL（如阿里云 OSS/腾讯云 COS）")
    parser.add_argument("--runtime-version", type=int, default=1, help="底座版本号（新增重型第三方库时才需 +1）")
    parser.add_argument("--patch-only", action="store_true", help="仅生成 ~50KB 增量更新包和 manifest.json（日常发版最快）")
    parser.add_argument("--no-bump", action="store_true", help="不改写源码目录里的 version.json")
    args = parser.parse_args(argv)

    version = args.version.strip().lstrip("vV")
    if not args.no_bump:
        ver_data = {
            "version": version,
            "runtime_version": args.runtime_version,
            "build_date": date.today().isoformat(),
            "notes": args.notes,
        }
        (ROOT_DIR / "version.json").write_text(
            json.dumps(ver_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    RELEASES_DIR.mkdir(parents=True, exist_ok=True)
    patch_zip = build_patch_zip(version, DIST_DIR)
    full_bundle_name = f"LoL-Mid-Coach-v{version}-Portable.zip"
    manifest_path = write_manifest(
        version=version,
        runtime_version=args.runtime_version,
        changelog=args.notes,
        patch_zip=patch_zip,
        github_repo=args.repo,
        github_branch=args.branch,
        base_url=args.base_url,
        full_bundle_name=full_bundle_name,
        out_dir=DIST_DIR,
    )

    # Sync tiny 65KB patch + manifest into tracked releases/ folder so a 2-second `git push` publishes immediately!
    shutil.copy2(patch_zip, RELEASES_DIR / patch_zip.name)
    shutil.copy2(manifest_path, RELEASES_DIR / "manifest.json")

    print(f"\n[增量包] {patch_zip} ({patch_zip.stat().st_size / 1024:.1f} KB)")
    print(f"[清单]   {manifest_path}")
    print(f"[已同步] {RELEASES_DIR}（直接 git push 即可生效，国内 1 秒热更新）")

    bundle_zip: Optional[Path] = None
    if not args.patch_only:
        bundle_zip = build_portable_bundle(
            version=version,
            runtime_version=args.runtime_version,
            github_repo=args.repo,
            manifest_url="",
            out_dir=DIST_DIR,
        )
        print(f"[便携包] {bundle_zip} ({bundle_zip.stat().st_size / 1024 / 1024:.1f} MB)")

    print("\n=== 极速发布步骤（仅需 3 秒）===")
    print("1. git add releases/ version.json && git commit -m \"release v" + version + "\" && git push")
    print("2. 朋友打开看板点「检查更新 -> 一键更新并重启」，走国内直连/jsDelivr CDN 1 秒更新！")


if __name__ == "__main__":
    main()
