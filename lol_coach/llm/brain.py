from __future__ import annotations

import logging
import threading
import time
from typing import Callable, List, Optional, Tuple

import cv2
import mss
import numpy as np

from lol_coach.config import LLMConfig
from lol_coach.data.matchups import get_matchup_guide
from lol_coach.engine.pro_ml_model import get_pro_ml_models
from lol_coach.llm.providers import LLMClient
from lol_coach.models import (
    AITacticalAdvice,
    BattlefieldState,
    EnemyFlashTimer,
    GankAssessment,
    GameState,
    HUDSnapshot,
    MinimapSnapshot,
    OpeningMatchupPlan,
    RoamOpportunity,
    VoiceAlert,
    WaveClockState,
    WaveDecision,
)

logger = logging.getLogger(__name__)


_OPENING_SYSTEM_PROMPT = (
    "你是英雄联盟王者段位中单教练。根据双方10人阵容，只输出严格 JSON（不要多余文字），字段如下：\n"
    '{"lane_plan":"1-3级对线权与核心换血思路(<=38字)",'
    '"jg_warning":"敌方打野开野节奏与高危抓中节点(<=38字)",'
    '"roam_target":"优先抓上还是抓下及原因(<=38字)",'
    '"gank_bias":-15到15整数(正数表示本局更易被抓),'
    '"roam_top_bias":-15到15整数(正数表示抓上收益高),'
    '"roam_bot_bias":-15到15整数(正数表示抓下收益高)}'
)

_TACTICAL_SYSTEM_PROMPT = (
    "你是英雄联盟峡谷之巅/王者段位全阶段中单实时宏观教练。你必须严格以提供的【官方实时对局数据】为唯一事实依据"
    "（严禁违背己方等级、R技能学习状态、双方装备/KDA、血蓝金币、双方存活人数与敌方闪现CD；未学R绝不建议开大；"
    "严禁重复推荐我方装备栏里已经拥有的成装），"
    "给出一条极简、无矛盾、立刻可执行的单一核心行动指令（不要同时让玩家既控线又游走）。\n"
    "分阶段原则：\n"
    "- 【对线期(<14分钟且未破3塔)】：聚焦兵线推控、换血、防敌方打野抓中与游走抓边。\n"
    "- 【中后期运营期(>=14分钟或已破3塔)】：严禁再说“中路控线/吃镀层”！必须围绕大龙/远古龙/龙魂团提前落位、"
    "1-3-1边带牵制与防多人包夹抓单、敌方减员时直接逼大龙或推高地、我方减员时守塔清线绝不接团、抓敌方无闪落单C位。\n"
    "评分准则：当关键敌人位置与双方装备/存活人数明确时 confidence 给 82-95；关键敌人在迷雾信息不全时给 60-80。\n"
    "只输出严格 JSON（不要多余文字）：\n"
    '{"wave_action":"强推|控线|慢推|推线回城|推线游走|防抓后撤|抢资源线权|抱团逼龙|边带牵制|抓单开团|推塔推进|守塔止损",'
    '"priority_call":"一句极简精准的核心行动指令(<=24字，只给1个明确动作+目标/方向)",'
    '"reasoning":["量化依据1(引用具体人数/大龙小龙/装备/位置/闪现CD，<=32字)","量化依据2(<=32字)","量化依据3(<=32字)"],'
    '"confidence":0到100整数}'
)


def _clamp_bias(val: object) -> float:
    try:
        return max(-15.0, min(15.0, float(val)))
    except Exception:
        return 0.0


def capture_main_screen_jpeg(monitor_index: int = 1, max_width: int = 768) -> Optional[bytes]:
    """Capture a lightweight JPEG of the main game screen for VLM analysis (HP/mana bars & lane wave)."""
    try:
        with mss.mss() as sct:
            monitors = sct.monitors
            idx = monitor_index if 0 < monitor_index < len(monitors) else 1
            mon = monitors[idx]
            # Focus slightly inward to trim taskbars while keeping lane, HUD, and minimap visible
            raw = sct.grab(mon)
            frame = np.asarray(raw, dtype=np.uint8)
            bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            h, w = bgr.shape[:2]
            if w > max_width:
                scale = max_width / float(w)
                bgr = cv2.resize(bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            return buf.tobytes() if ok else None
    except Exception as exc:
        logger.debug("Main screen capture failed: %s", exc)
        return None


def encode_frame_jpeg(frame: Optional[np.ndarray], max_width: int = 512) -> Optional[bytes]:
    if frame is None or frame.size == 0:
        return None
    try:
        h, w = frame.shape[:2]
        img = frame
        if w > max_width:
            scale = max_width / float(w)
            img = cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return buf.tobytes() if ok else None
    except Exception:
        return None


class DualBrainCoach:
    """Asynchronous Slow-Brain LLM/VLM Coach that enriches the 2ms local Fast Brain.

    - Never blocks the main 4 FPS vision/decision tick.
    - Generates a 1x Opening Matchup Plan per match and feeds bias adjustments into Fast Brain.
    - Runs periodic or on-demand multimodal tactical analysis with main-screen screenshots.
    """

    def __init__(
        self,
        config: LLMConfig,
        monitor_index: int = 1,
        on_voice_alert: Optional[Callable[[VoiceAlert], None]] = None,
    ) -> None:
        self.config = config
        self.monitor_index = monitor_index
        self.on_voice_alert = on_voice_alert
        self.client = LLMClient(config)

        self._lock = threading.Lock()
        self._match_signature: str = ""
        self._opening_plan: Optional[OpeningMatchupPlan] = None
        self._opening_in_flight: bool = False
        self._latest_advice: Optional[AITacticalAdvice] = None
        self._tactical_in_flight: bool = False
        self._last_tactical_mono: float = 0.0

    def update_config(self, config: LLMConfig) -> None:
        with self._lock:
            self.config = config
            self.client = LLMClient(config)

    def reset_match(self) -> None:
        with self._lock:
            self._match_signature = ""
            self._opening_plan = None
            self._opening_in_flight = False
            self._latest_advice = None
            self._tactical_in_flight = False
            self._last_tactical_mono = 0.0

    def get_state(self) -> Tuple[Optional[OpeningMatchupPlan], Optional[AITacticalAdvice], bool]:
        with self._lock:
            busy = self._opening_in_flight or self._tactical_in_flight
            return self._opening_plan, self._latest_advice, busy

    def get_fast_brain_biases(self) -> Tuple[float, float, float]:
        """Return (gank_bias, roam_top_bias, roam_bot_bias) from the opening matchup plan."""
        with self._lock:
            if self._opening_plan is None:
                return 0.0, 0.0, 0.0
            return (
                self._opening_plan.gank_bias,
                self._opening_plan.roam_top_bias,
                self._opening_plan.roam_bot_bias,
            )

    def maybe_schedule(
        self,
        game_state: GameState,
        minimap: MinimapSnapshot,
        wave_clock: WaveClockState,
        gank: GankAssessment,
        wave: WaveDecision,
        roam_top: RoamOpportunity,
        roam_bot: RoamOpportunity,
        fallback_frame: Optional[np.ndarray] = None,
        hud: Optional[HUDSnapshot] = None,
        enemy_flashes: Optional[List[EnemyFlashTimer]] = None,
        tab_jpeg_bytes: Optional[bytes] = None,
        battlefield: Optional[BattlefieldState] = None,
    ) -> None:
        """Non-blocking hook called every Fast-Brain tick to trigger opening plan / periodic / event-driven analysis."""
        if not self.config.enabled or not self.client.is_ready():
            return

        sig = self._build_match_signature(game_state)
        now = time.monotonic()
        trigger_opening = False
        trigger_tactical = False

        with self._lock:
            if sig != self._match_signature:
                self._match_signature = sig
                self._opening_plan = None
                self._latest_advice = None
                self._last_tactical_mono = 0.0

            if self.config.opening_plan_enabled and self._opening_plan is None and not self._opening_in_flight:
                self._opening_in_flight = True
                trigger_opening = True

            interval = float(self.config.auto_interval_sec or 0.0)
            urgent_due = bool(
                battlefield is not None
                and battlefield.urgent_ai_trigger
                and (now - self._last_tactical_mono) >= 12.0
            )
            periodic_due = bool(interval >= 10.0 and (now - self._last_tactical_mono) >= interval)
            if not self._tactical_in_flight and (urgent_due or periodic_due):
                self._tactical_in_flight = True
                self._last_tactical_mono = now
                trigger_tactical = True

        if trigger_opening:
            threading.Thread(
                target=self._run_opening_plan,
                args=(game_state,),
                name="llm-opening",
                daemon=True,
            ).start()

        if trigger_tactical:
            threading.Thread(
                target=self._run_tactical_analysis,
                args=(
                    game_state,
                    minimap,
                    wave_clock,
                    gank,
                    wave,
                    roam_top,
                    roam_bot,
                    fallback_frame,
                    hud,
                    enemy_flashes,
                    tab_jpeg_bytes,
                    battlefield,
                ),
                name="llm-tactical",
                daemon=True,
            ).start()

    def trigger_manual_analysis(
        self,
        game_state: GameState,
        minimap: MinimapSnapshot,
        wave_clock: WaveClockState,
        gank: GankAssessment,
        wave: WaveDecision,
        roam_top: RoamOpportunity,
        roam_bot: RoamOpportunity,
        fallback_frame: Optional[np.ndarray] = None,
        hud: Optional[HUDSnapshot] = None,
        enemy_flashes: Optional[List[EnemyFlashTimer]] = None,
        tab_jpeg_bytes: Optional[bytes] = None,
        battlefield: Optional[BattlefieldState] = None,
    ) -> AITacticalAdvice:
        """Run an immediate synchronous tactical analysis (invoked by the dashboard '立即AI决策' button)."""
        if not self.client.is_ready():
            return AITacticalAdvice(
                game_time=game_state.game_time,
                error="请先在「AI 模型设置」中选择模型并填写 API Key",
            )
        with self._lock:
            self._tactical_in_flight = True
            self._last_tactical_mono = time.monotonic()
        return self._run_tactical_analysis(
            game_state,
            minimap,
            wave_clock,
            gank,
            wave,
            roam_top,
            roam_bot,
            fallback_frame,
            hud,
            enemy_flashes,
            tab_jpeg_bytes,
            battlefield,
        )

    @staticmethod
    def _build_match_signature(gs: GameState) -> str:
        ids = sorted(f"{p.team}:{p.role}:{p.champ_id}" for p in gs.players)
        return f"{gs.source}|{gs.ally_team}|" + ",".join(ids)

    def _run_opening_plan(self, gs: GameState) -> None:
        try:
            ally_mid = gs.active_player()
            enemy_team = "CHAOS" if gs.ally_team == "ORDER" else "ORDER"
            enemy_mid = gs.get_by_role(enemy_team, "MIDDLE")
            mg = get_matchup_guide(ally_mid.champ_id, enemy_mid.champ_id) if (ally_mid and enemy_mid) else None
            rag_txt = ""
            if mg is not None:
                rag_txt = (
                    f"\n【中单对位知识库RAG ({mg.ally_zh} vs {mg.enemy_zh} · {mg.difficulty})】\n"
                    f"- 1-3级思路：{mg.lv1_3_plan}\n"
                    f"- 斩杀窗口：{mg.kill_window}\n"
                    f"- 敌方关键CD：{mg.enemy_key_cd}\n"
                    f"- 推荐出装：{mg.item_rush}\n"
                    f"- 6级游走思路：{mg.roam_plan}\n"
                )
            allies_str = ", ".join(f"{p.role}:{p.zh_name}({'/'.join(p.summoner_spells)})" for p in gs.allies())
            enemies_str = ", ".join(f"{p.role}:{p.zh_name}({'/'.join(p.summoner_spells)})" for p in gs.enemies())
            side_zh = "蓝色方" if gs.ally_team == "ORDER" else "红色方"
            prompt = (
                f"我方({side_zh})，我玩中单：{ally_mid.zh_name if ally_mid else '中单'}。\n"
                f"我方阵容：{allies_str}\n"
                f"敌方阵容：{enemies_str}"
                f"{rag_txt}\n"
                "请结合对位知识库与双方阵容，生成本局中单开局剧本 JSON。"
            )
            resp = self.client.complete_json(_OPENING_SYSTEM_PROMPT, prompt, image_jpeg=None, max_tokens=320)
            if resp.ok and resp.parsed_json:
                d = resp.parsed_json
                plan = OpeningMatchupPlan(
                    lane_plan=str(d.get("lane_plan", "")),
                    jg_warning=str(d.get("jg_warning", "")),
                    roam_target=str(d.get("roam_target", "")),
                    gank_bias=_clamp_bias(d.get("gank_bias", 0.0)),
                    roam_top_bias=_clamp_bias(d.get("roam_top_bias", 0.0)),
                    roam_bot_bias=_clamp_bias(d.get("roam_bot_bias", 0.0)),
                    provider=resp.provider,
                    model=resp.model,
                    latency_ms=resp.latency_ms,
                )
                with self._lock:
                    self._opening_plan = plan
        except Exception as exc:
            logger.debug("Opening plan error: %s", exc)
        finally:
            with self._lock:
                self._opening_in_flight = False

    def _run_tactical_analysis(
        self,
        gs: GameState,
        mm: MinimapSnapshot,
        wc: WaveClockState,
        gank: GankAssessment,
        wave: WaveDecision,
        roam_top: RoamOpportunity,
        roam_bot: RoamOpportunity,
        fallback_frame: Optional[np.ndarray],
        hud: Optional[HUDSnapshot] = None,
        enemy_flashes: Optional[List[EnemyFlashTimer]] = None,
        tab_jpeg_bytes: Optional[bytes] = None,
        battlefield: Optional[BattlefieldState] = None,
    ) -> AITacticalAdvice:
        try:
            ally_mid = gs.active_player()
            v = gs.active_vitals
            enemy_lines: List[str] = []
            for p in gs.enemies():
                tr = mm.champions.get(p.champ_id)
                if p.is_dead:
                    st = "阵亡"
                elif tr and tr.visible:
                    st = f"可见({tr.zone})"
                elif tr and tr.last_seen_time is not None:
                    st = f"迷雾消失{int(tr.missing_seconds(gs.game_time))}秒(最后在{tr.zone})"
                else:
                    st = "未露头"
                items_str = f" 装备[{','.join(p.items[:3])}]" if p.items else ""
                ks_str = f"({p.keystone})" if p.keystone else ""
                enemy_lines.append(
                    f"{p.role}:{p.zh_name}{ks_str} Lv.{p.level} {p.kills}/{p.deaths}/{p.assists} {p.cs}刀{items_str} {st}"
                )

            ally_tab_lines: List[str] = []
            for p in gs.allies():
                items_str = f" 装备[{','.join(p.items[:3])}]" if p.items else ""
                ks_str = f"({p.keystone})" if p.keystone else ""
                ally_tab_lines.append(
                    f"{p.role}:{p.zh_name}{ks_str} Lv.{p.level} {p.kills}/{p.deaths}/{p.assists} {p.cs}刀{items_str}"
                )

            hud_section = ""
            if hud is not None:
                ab_parts: List[str] = []
                for slot in ("Q", "W", "E", "R", "D", "F"):
                    ab = hud.abilities.get(slot)
                    if ab is None:
                        continue
                    if ab.status == "UNLEARNED":
                        st = "未学"
                    elif ab.status == "ON_COOLDOWN":
                        st = f"冷却中(约剩{int(ab.estimated_remaining)}s)"
                    elif ab.status == "READY":
                        st = "就绪"
                    else:
                        st = "未知"
                    ab_parts.append(f"{ab.label}={st}")

                tm_parts: List[str] = []
                for tm in hud.teammates:
                    if tm.is_dead:
                        tm_parts.append(f"{tm.role}:{tm.zh_name} Lv.{tm.level} 阵亡({int(tm.respawn_timer)}s)")
                    else:
                        u_txt = "R就绪" if tm.ult_ready is True else ("R未就绪" if tm.ult_ready is False else "R未知")
                        tm_parts.append(
                            f"{tm.role}:{tm.zh_name} Lv.{tm.level} HP{int(tm.hp_ratio*100)}%({tm.status_zh},{u_txt})"
                        )
                hud_section = (
                    f"自身技能冷却: {', '.join(ab_parts)}\n"
                    f"我方队友状态: {'; '.join(tm_parts)}\n"
                )

            flash_section = ""
            if enemy_flashes:
                down_list = [
                    f"{ef.role_zh}{ef.zh_name}(剩{int(ef.remaining_sec)}s{' 即将转好!' if ef.status == 'SOON_READY' else ''})"
                    for ef in enemy_flashes
                    if ef.status in ("ON_COOLDOWN", "SOON_READY")
                ]
                if down_list:
                    flash_section = f"敌方闪现冷却中: {', '.join(down_list)}\n"

            m = int(gs.game_time // 60)
            s = int(gs.game_time % 60)
            eff_lv = gs.effective_active_level()
            ab_lvs = v.ability_levels or {}
            skills_lv_str = f"Q{ab_lvs.get('Q', 0)}/W{ab_lvs.get('W', 0)}/E{ab_lvs.get('E', 0)}/R{ab_lvs.get('R', 0)}"
            ult_guard = (
                f"自身技能加点: {skills_lv_str}（大招R已学习）。\n"
                if gs.is_ult_learned()
                else f"重要限制：我方当前仅Lv.{eff_lv}，技能加点 {skills_lv_str}，大招R尚未学习(0级)，严禁建议开大/跳大/英雄登场！\n"
            )
            my_items_str = ",".join(ally_mid.items[:5]) if (ally_mid and ally_mid.items) else "初始装"
            ally_pow = sum(p.power_score for p in gs.allies())
            enemy_pow = sum(p.power_score for p in gs.enemies())
            pow_diff = round(ally_pow - enemy_pow, 1)
            enemy_team = "CHAOS" if gs.ally_team == "ORDER" else "ORDER"
            enemy_mid = gs.get_by_role(enemy_team, "MIDDLE")
            mg = get_matchup_guide(ally_mid.champ_id, enemy_mid.champ_id) if (ally_mid and enemy_mid) else None
            rag_section = ""
            if mg is not None:
                rag_section = (
                    f"中单对位知识库({mg.ally_zh} vs {mg.enemy_zh} · {mg.difficulty}): "
                    f"关键CD[{mg.enemy_key_cd}] | 斩杀[{mg.kill_window}] | 出装[{mg.item_rush}]\n"
                )
            pro_win = get_pro_ml_models().predict_win_probability(gs)
            win_str = f" | 职业模型胜率预测:{pro_win:.1f}%" if pro_win is not None else ""
            obj_score = (
                f" | 资源对比 塔{gs.ally_towers}:{gs.enemy_towers} 龙{gs.ally_dragons}:{gs.enemy_dragons} "
                f"大龙{gs.ally_barons}:{gs.enemy_barons} 巢虫{gs.ally_grubs}:{gs.enemy_grubs}"
            )
            bf_section = ""
            if battlefield is not None:
                bf_extras = [x for x in (battlefield.carry_lane_zh, battlefield.fed_enemy_label) if x]
                trig_str = f" | 触发事件:{battlefield.urgent_ai_trigger}" if battlefield.urgent_ai_trigger else ""
                bf_section = (
                    f"实时战场态势: 【{battlefield.regime_zh}】({battlefield.regime_reason}) | "
                    f"近90s爆发{battlefield.kills_last_90s}杀 1分钟胜率变动{battlefield.win_prob_delta_60s:+.1f}%"
                    f"{(' | ' + ', '.join(bf_extras)) if bf_extras else ''}{trig_str}\n"
                )
            ally_alive_cnt = sum(1 for p in gs.allies() if not p.is_dead)
            enemy_alive_cnt = sum(1 for p in gs.enemies() if not p.is_dead)
            phase_zh = "中后期运营/团战期" if gs.is_mid_late_game() else "前期对线期"
            baron_buff_str = (
                " | 【我方大龙Buff推进中】"
                if gs.ally_has_baron_buff()
                else (" | 【敌方大龙Buff推进中】" if gs.enemy_has_baron_buff() else "")
            )
            prompt = (
                f"阶段:【{phase_zh}】 | 时间 {m:02d}:{s:02d} | 存活人数 我方{ally_alive_cnt} vs 敌方{enemy_alive_cnt}{baron_buff_str} | "
                f"即将刷新资源:{wc.upcoming_objective or '无'}({wc.seconds_to_objective}s) | 团队战力差:{pow_diff:+.1f}{win_str}{obj_score}\n"
                f"{bf_section}"
                f"我方中单:{ally_mid.zh_name if ally_mid else ''} Lv.{eff_lv} "
                f"战绩{ally_mid.kills if ally_mid else 0}/{ally_mid.deaths if ally_mid else 0}/{ally_mid.assists if ally_mid else 0} "
                f"装备[{my_items_str}] 血量{int(v.hp_ratio*100)}% 资源{int(v.resource_ratio*100)}%({v.resource_type}) 金币{int(v.current_gold)}g\n"
                f"{ult_guard}"
                f"{rag_section}"
                f"{hud_section}"
                f"{flash_section}"
                f"三路兵线进度(0己方塔~100敌方塔): 上{int(mm.waves.top*100)}% 中{int(mm.waves.mid*100)}% 下{int(mm.waves.bot*100)}%\n"
                f"我方Tab阵容战绩: {'; '.join(ally_tab_lines)}\n"
                f"敌方Tab阵容战绩与动向: {'; '.join(enemy_lines)}\n"
                f"本地快脑参考: {'防抓单/包夹风险' if gs.is_mid_late_game() else '被Gank风险'}{int(gank.probability)}%({gank.lean_label}), "
                f"核心行动={wave.label}, {'上半区抓单/团战' if gs.is_mid_late_game() else '抓上'}{int(roam_top.score)}分/"
                f"{'下半区抓单/团战' if gs.is_mid_late_game() else '抓下'}{int(roam_bot.score)}分。\n"
                "请结合画面（如有）与当前阶段（对线期 vs 中后期运营期）、双方存活人数/大龙小龙节奏与装备战绩，给出当前最精准的决策 JSON。"
            )

            img_bytes: Optional[bytes] = None
            if self.client.supports_vision():
                if tab_jpeg_bytes:
                    img_bytes = tab_jpeg_bytes
                elif gs.source == "live":
                    img_bytes = capture_main_screen_jpeg(self.monitor_index)
                if img_bytes is None:
                    img_bytes = encode_frame_jpeg(fallback_frame)

            resp = self.client.complete_json(_TACTICAL_SYSTEM_PROMPT, prompt, image_jpeg=img_bytes, max_tokens=280)
            if resp.ok and resp.parsed_json:
                d = resp.parsed_json
                raw_reasons = d.get("reasoning")
                reasons = [str(x) for x in raw_reasons] if isinstance(raw_reasons, list) else ([str(raw_reasons)] if raw_reasons else [])
                advice = AITacticalAdvice(
                    game_time=round(gs.game_time, 1),
                    wave_action=str(d.get("wave_action", "")),
                    priority_call=str(d.get("priority_call", "")),
                    reasoning=reasons[:3],
                    confidence=int(max(0, min(100, int(d.get("confidence", 75) or 75)))),
                    used_screenshot=resp.used_screenshot,
                    provider=resp.provider,
                    model=resp.model,
                    latency_ms=resp.latency_ms,
                )
                with self._lock:
                    self._latest_advice = advice
                if (
                    self.config.voice_announce
                    and advice.priority_call
                    and self.on_voice_alert is not None
                ):
                    self.on_voice_alert(
                        VoiceAlert(
                            category="ai",
                            priority=72,
                            text=advice.priority_call,
                            game_time=gs.game_time,
                        )
                    )
                return advice

            err_advice = AITacticalAdvice(
                game_time=round(gs.game_time, 1),
                provider=resp.provider,
                model=resp.model,
                latency_ms=resp.latency_ms,
                error=resp.error or f"模型未返回有效 JSON: {resp.text[:120]}",
            )
            with self._lock:
                self._latest_advice = err_advice
            return err_advice
        except Exception as exc:
            err_advice = AITacticalAdvice(game_time=round(gs.game_time, 1), error=str(exc))
            with self._lock:
                self._latest_advice = err_advice
            return err_advice
        finally:
            with self._lock:
                self._tactical_in_flight = False
