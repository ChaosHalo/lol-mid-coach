from __future__ import annotations

import argparse
import logging
import sys
import time
import webbrowser
from pathlib import Path

import uvicorn

from lol_coach.config import AppConfig
from lol_coach.output.server import CoachRuntime, create_app
from lol_coach.updater import RESTART_FOR_UPDATE_EXIT_CODE
from lol_coach.vision.auto_calibrate import enable_windows_dpi_awareness


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoL 中单实时宏观助手（纯 CPU 小地图视觉 + 本地语音 + 副屏看板）"
    )
    parser.add_argument(
        "--mode",
        choices=("live", "video", "demo"),
        default="live",
        help="运行模式：live=实时对局自动监听（默认），video=离线录像分析",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="当 --mode video 时指定游戏录屏或小地图视频路径",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="配置文件路径（默认 config.json；便携版由启动脚本指向根目录 config.json）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="副屏 Web 看板端口（默认读取 config.json 中的 8765）",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="启动时关闭本地语音播报（仍可在看板随时开启）",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="启动后不自动打开浏览器看板",
    )
    return parser.parse_args()


def main() -> None:
    enable_windows_dpi_awareness()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    app_dir = Path(__file__).resolve().parent
    config_path = Path(args.config)
    if not config_path.is_absolute():
        # In portable mode (<root>/app/run.py), prefer root/config.json if present
        portable_cfg = app_dir.parent / config_path
        if app_dir.name == "app" and (app_dir.parent / "runtime").exists():
            config_path = portable_cfg
        else:
            config_path = app_dir / config_path

    if args.mode == "video" and not args.video:
        raise SystemExit("错误：--mode video 必须同时提供 --video <视频文件路径>")

    opened_browser = False
    while True:
        cfg = AppConfig.load(config_path)
        if args.port is not None:
            cfg.server.port = args.port
        if args.no_voice:
            cfg.voice.enabled = False

        restart_flag = {"requested": False}
        server_holder: dict = {"server": None}

        def request_restart() -> None:
            restart_flag["requested"] = True
            srv = server_holder.get("server")
            if srv is not None:
                srv.should_exit = True

        runtime = CoachRuntime(
            config=cfg,
            config_path=config_path,
            mode=args.mode,
            video_path=args.video,
            app_dir=app_dir,
            on_request_restart=request_restart,
            auto_switch_live=True,
        )
        app = create_app(runtime)
        url = f"http://{cfg.server.host}:{cfg.server.port}"
        ver = runtime.updater.current_version_info()["version"]
        logging.info("中单宏观助手 v%s 已启动 [%s] -> 副屏看板地址: %s", ver, args.mode.upper(), url)

        if not args.no_browser and not opened_browser:
            opened_browser = True
            webbrowser.open(url)

        uv_config = uvicorn.Config(
            app,
            host=cfg.server.host,
            port=cfg.server.port,
            log_level="warning",
        )
        server = uvicorn.Server(uv_config)
        server_holder["server"] = server
        server.run()

        if restart_flag["requested"]:
            if runtime.updater.portable_mode:
                logging.info("正在通知启动器重启/应用更新 (exit %d)...", RESTART_FOR_UPDATE_EXIT_CODE)
                sys.exit(RESTART_FOR_UPDATE_EXIT_CODE)
            logging.info("正在热重启中单宏观助手服务...")
            time.sleep(0.35)
            continue
        break


if __name__ == "__main__":
    main()
