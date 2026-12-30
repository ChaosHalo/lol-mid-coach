# LoL 中单实时宏观助手（MVP）

面向**中单位置**的纯 CPU 轻量实时宏观辅助原型：通过**官方本地 Live Client Data API (`127.0.0.1:2999`)** + **纯屏幕小地图视觉追踪（OpenCV，不读内存、不注入进程）**，提供：

1. **实时小地图追踪与迷雾记忆**：基于本局 10 英雄定向特征匹配敌方头像，记录消失时长与最后现身点，同时提取上/中/下三路兵线交汇点。
2. **被 Gank 概率与左右选边站位**：结合双方阵容 Gank/留人/位移系数、敌方打野/辅助消失后的可达半径、首轮刷野/6 级时间窗以及己方打野反蹲位置，输出 0–100% 风险值与「靠上半区/靠下半区」站位指引。
3. **每波兵线推 / 控线决策**：精确同步中路 30 秒波次时钟、炮车波节点与河蟹/小龙/巢虫刷新倒计时，给出 `强推抢线权`、`控线防 Gank`、`慢推囤线`、`推线回城补装`、`快推游走抓边` 等建议。
4. **抓边线（Roam）机会评分**：实时评估上路与下路敌方是否过河道压深、己方打野是否在同半区联动、敌方中单状态及阵容控制链，及时提示抓上/抓下窗口。
5. **本地中文短句语音 + 独立副屏 Web 看板**：使用 Windows 原生 SAPI 语音（无网可用、带冷却防刷屏），看板运行在独立浏览器窗口（可拖到副屏，零游戏窗口侵入）。
6. **可选双脑 AI 大模型教练（支持所有主流模型自由切换）**：默认预置 **Google Gemini（`gemini-2.5-flash`）**，同时内置 **通义千问 Qwen-VL、DeepSeek、智谱 GLM-4V、火山豆包、OpenAI/OpenRouter/任意中转站、本地 Ollama** 一键切换。支持开局 0:00 自动生成本局阵容剧本并微调快脑权重，以及局内定时/手动截取主画面血蓝与兵数差给高分段精细决策（API Key 仅存本机 `config.json`，打包分享自动清空）。

---

## 快速启动

```powershell
cd d:\project\lol-mid-coach

# 1) 演示模式（无需开游戏，直接看中单全流程模拟 + 语音 + 副屏看板）
.\.venv\Scripts\python.exe run.py --mode demo

# 2) 实时对局模式（进入英雄联盟对局/训练模式后自动连接 127.0.0.1:2999）
.\.venv\Scripts\python.exe run.py --mode live

# 3) 离线录像验证模式（用自己的中单录屏视频调优识别与决策）
.\.venv\Scripts\python.exe run.py --mode video --video "D:\replays\mid_game.mp4"
```

启动后浏览器会自动打开副屏看板：`http://127.0.0.1:8765`。

### 小地图区域（ROI）校准
在副屏看板左下角可直接选择 `1080p / 2K / 4K` 预设，或微调 `Left / Top / Width / Height` 并点击「保存并立即生效」（会自动写回 `config.json`）。建议先在游戏**训练模式**里对照看板中的小地图实时预览把框对齐。

---

## 目录结构

```text
lol-mid-coach/
├── config.json                     # 截屏 ROI、轮询频率、语音冷却配置
├── run.py                          # CLI 启动入口（demo / live / video）
├── lol_coach/
│   ├── config.py                   # 配置模型与持久化
│   ├── models.py                   # 全链路强类型数据结构
│   ├── data/champions.py           # 中单/打野/辅助/边路英雄属性库 + Data Dragon 头像缓存
│   ├── capture/
│   │   ├── live_api.py             # Riot Live Client Data API 客户端与位置推断
│   │   └── screen.py               # mss 截屏 / OpenCV 视频读取 / 中单模拟演示器
│   ├── vision/minimap_tracker.py   # 纯 CPU OpenCV 圆框检测 + 10 英雄定向匹配 + 兵线提取
│   ├── engine/
│   │   ├── wave_clock.py           # 中路波次、炮车波与河蟹/小龙/巢虫时钟
│   │   ├── gank_model.py           # 被 Gank 概率与选边站位引擎
│   │   ├── wave_advisor.py         # 每波推/控/回城决策引擎
│   │   ├── roam_advisor.py         # 上/下路抓边线评分引擎
│   │   └── coordinator.py          # 主调度器与防刷屏事件触发器
│   ├── output/
│   │   ├── voice.py                # Windows SAPI 非阻塞优先级语音引擎
│   │   └── server.py               # FastAPI + WebSocket 独立看板后端
│   └── web/index.html              # 副屏实时可视化看板
└── tests/                          # 单元测试与端到端测试
```

---

## 分享给朋友 & 一键在线热更新

本项目采用 **「独立运行底座（`runtime/`）+ 轻量业务代码（`app/`）分离」** 结构：
* 朋友只需**首次**解压一次免安装便携包（无需安装 Python），个人配置 `config.json` 保存在根目录，**更新永不丢失设置**。
* 你以后每次改代码/调算法，只需生成约 **40–50 KB** 的代码更新包上传到 GitHub Release；朋友打开看板点击 **「检查更新 → 一键更新并重启」** 即可完成 SHA-256 校验、原子替换、自动重启（新版本启动异常时还会自动回滚到上一稳定版）。

### 打包与发版命令

```powershell
cd d:\project\lol-mid-coach

# 1) 首次发版：生成「免安装便携完整包 + 50KB 增量包 + manifest.json」
.\.venv\Scripts\python.exe scripts\build_release.py --version 0.1.0 --repo "你的GitHub用户名/lol-mid-coach" --notes "首个内测版"

# 2) 日常小更新：只需 0.2 秒，仅生成 50KB 增量包 + manifest.json
.\.venv\Scripts\python.exe scripts\build_release.py --version 0.1.1 --repo "你的GitHub用户名/lol-mid-coach" --notes "优化克烈6级游走策略" --patch-only
```

生成产物都在 `dist/` 目录下：
* 首次发给朋友：发 `dist/LoL中单助手_v0.1.0_便携版.zip`（同时把 `manifest.json` 和 `update_v0.1.0.zip` 上传到 GitHub Release `v0.1.0`）。
* 以后每次更新：在 GitHub 仓库新建 Release（Tag 如 `v0.1.1`），只需上传 **`dist/manifest.json`** 和 **`dist/update_v0.1.1.zip`**，点发布后朋友侧立即就能收到更新提示（内置多条国内 GitHub 加速镜像兜底）。

---

## 运行测试

```powershell
cd d:\project\lol-mid-coach
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 合规与安全提示

本工具采用纯屏幕读取与官方本地 API，**不读取游戏内存、不修改客户端、不在游戏窗口叠加 Overlay**。但拳头（Riot Games）对局内实时辅助类工具仍有严格的第三方政策限制，本项目仅建议用于**个人学习、录像复盘分析与训练模式研究**，请勿依赖其在排位赛中违规使用。
