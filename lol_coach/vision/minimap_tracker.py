from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from lol_coach.config import VisionConfig
from lol_coach.data.champions import DataDragonIconCache
from lol_coach.models import (
    GameState,
    LaneWavePositions,
    MinimapSnapshot,
    PlayerInfo,
    TrackedChampion,
)
from lol_coach.vision.yolo_minimap import YOLOMinimapDetector


def classify_zone(x: float, y: float, ally_team: str = "ORDER") -> str:
    """Map normalized minimap coordinates (0..1, 0..1) into coarse Summoner's Rift zones."""
    # Corners: bottom-left = ORDER base, top-right = CHAOS base
    if x < 0.22 and y > 0.78:
        return "ALLY_BASE" if ally_team == "ORDER" else "ENEMY_BASE"
    if x > 0.78 and y < 0.22:
        return "ENEMY_BASE" if ally_team == "ORDER" else "ALLY_BASE"

    # Outer lanes
    if x < 0.17 or y < 0.17:
        return "TOP_LANE"
    if x > 0.83 or y > 0.83:
        return "BOT_LANE"

    # Mid lane diagonal: x + y ≈ 1.0
    dist_mid = abs((x + y) - 1.0) / math.sqrt(2.0)
    if dist_mid < 0.085:
        return "MID_LANE"

    # River diagonal: x ≈ y
    dist_river = abs(x - y) / math.sqrt(2.0)
    if dist_river < 0.09:
        return "TOP_RIVER" if (x + y) < 1.0 else "BOT_RIVER"

    # Jungle quadrants split by mid diagonal
    return "TOP_JG" if (x + y) < 1.0 else "BOT_JG"


def _extract_feature(bgr_patch: np.ndarray, size: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    """Return (normalized HSV color histogram, resized grayscale circular patch) for fast CPU matching."""
    resized = cv2.resize(bgr_patch, (size, size), interpolation=cv2.INTER_AREA)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), max(4, size // 2 - 3), 255, -1)

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = gray[mask > 0]
    mean = float(valid.mean()) if valid.size > 0 else 0.0
    std = float(valid.std()) + 1e-5
    norm_gray = (gray - mean) / std
    norm_gray[mask == 0] = 0.0
    return hist.flatten(), norm_gray


def _feature_similarity(
    feat_a: Tuple[np.ndarray, np.ndarray],
    feat_b: Tuple[np.ndarray, np.ndarray],
) -> float:
    hist_a, gray_a = feat_a
    hist_b, gray_b = feat_b
    hist_corr = float(
        cv2.compareHist(
            hist_a.astype(np.float32),
            hist_b.astype(np.float32),
            cv2.HISTCMP_CORREL,
        )
    )
    # Cosine similarity on zero-mean circular grayscale patches
    denom = float(np.linalg.norm(gray_a) * np.linalg.norm(gray_b)) + 1e-6
    struct_corr = float(np.sum(gray_a * gray_b)) / denom
    # Normalize both from [-1, 1] -> [0, 1] and blend
    h_score = 0.5 * (hist_corr + 1.0)
    s_score = 0.5 * (struct_corr + 1.0)
    return 0.60 * h_score + 0.40 * s_score


class MinimapTracker:
    """Pure-CPU OpenCV minimap tracker using 10-champion constrained matching + fog-of-war memory."""

    def __init__(
        self,
        config: VisionConfig,
        icon_cache: Optional[DataDragonIconCache] = None,
        yolo_model_path: Optional[Path] = None,
        auto_download_yolo: bool = False,
    ) -> None:
        self.config = config
        self.icon_cache = icon_cache
        self._templates: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._tracks: Dict[str, TrackedChampion] = {}
        self._loaded_match_champs: set = set()
        self._yolo: Optional[YOLOMinimapDetector] = (
            YOLOMinimapDetector(model_path=yolo_model_path, auto_download=auto_download_yolo)
            if config.use_yolo_minimap
            else None
        )
        self.yolo_active: bool = bool(self._yolo and self._yolo.ready)

    def register_custom_templates(self, templates: Dict[str, np.ndarray]) -> None:
        """Register pre-generated BGR portrait patches (used in Demo mode or custom tests)."""
        for cid, img in templates.items():
            self._templates[cid] = _extract_feature(img)

    def _ensure_match_templates(self, players: List[PlayerInfo]) -> None:
        champ_ids = {p.champ_id for p in players}
        missing = champ_ids - self._loaded_match_champs
        if not missing:
            return
        if self.icon_cache is not None and self.config.use_ddragon_icons:
            fetched = self.icon_cache.prefetch(missing, size=24)
            for cid, img in fetched.items():
                if cid not in self._templates:
                    self._templates[cid] = _extract_feature(img)
        self._loaded_match_champs.update(missing)

    def reset(self) -> None:
        """Clear all tracked champions and loaded templates (called on mode switch or new match)."""
        self._tracks.clear()
        self._templates.clear()
        self._loaded_match_champs.clear()

    def update(self, frame: Optional[np.ndarray], game_state: GameState) -> MinimapSnapshot:
        t0 = time.perf_counter()
        self._ensure_match_templates(game_state.players)

        # Prune stale tracks from previous demo/matches so ghost champions never linger!
        active_ids = {p.champ_id for p in game_state.players}
        for stale_cid in [cid for cid in self._tracks if cid not in active_ids]:
            del self._tracks[stale_cid]

        # Initialize tracks and synchronize death status from official Live API
        for p in game_state.players:
            tr = self._tracks.get(p.champ_id)
            if tr is None:
                tr = TrackedChampion(
                    champ_id=p.champ_id,
                    zh_name=p.zh_name,
                    team=p.team,
                    role=p.role,
                )
                self._tracks[p.champ_id] = tr
            tr.team = p.team
            tr.role = p.role
            tr.is_dead = p.is_dead
            if p.is_dead:
                tr.visible = False
                tr.x = None
                tr.y = None
                tr.vx = 0.0
                tr.vy = 0.0

        if frame is None or frame.size == 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return MinimapSnapshot(
                game_time=game_state.game_time,
                champions=self._snapshot_tracks(),
                frame_ms=elapsed_ms,
            )

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        cv_enemies = self._detect_ring_candidates(frame, hsv, team_color="RED")
        cv_allies = self._detect_ring_candidates(frame, hsv, team_color="BLUE")

        if self._yolo is not None and self._yolo.ready and game_state.source != "demo":
            alive_ids = [p.champ_id for p in game_state.players if not p.is_dead]
            y_enemies, y_allies = self._detect_yolo_candidates(frame, game_state, alive_ids)
            enemy_circles = self._merge_candidates(y_enemies, cv_enemies)
            ally_circles = self._merge_candidates(y_allies, cv_allies)
            self.yolo_active = True
        else:
            enemy_circles = cv_enemies
            ally_circles = cv_allies
            self.yolo_active = False

        allies = [p for p in game_state.allies() if not p.is_dead]
        enemies = [p for p in game_state.enemies() if not p.is_dead]

        # In LoL, enemy icons always have RED rings and ally icons have BLUE/CYAN rings
        # regardless of whether you are ORDER or CHAOS side (unless colorblind swaps slightly).
        matched_enemies = self._assign_candidates(enemy_circles, enemies, game_state)
        matched_allies = self._assign_candidates(ally_circles, allies, game_state)

        waves = self._detect_lane_waves(
            hsv,
            ally_team=game_state.ally_team,
            ignore_circles=enemy_circles + ally_circles,
            tracks=self._tracks,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MinimapSnapshot(
            game_time=game_state.game_time,
            champions=self._snapshot_tracks(),
            waves=waves,
            detected_enemies=matched_enemies,
            detected_allies=matched_allies,
            frame_ms=round(elapsed_ms, 2),
        )

    def _detect_ring_candidates(
        self,
        frame: np.ndarray,
        hsv: np.ndarray,
        team_color: str,
    ) -> List[Tuple[float, float, float, np.ndarray]]:
        """Detect circular champion portrait rings by HSV color + distance-transform overlap splitting.

        Handles both isolated icons and overlapping portraits (e.g., Bot ADC + Support standing together).
        Returns list of (norm_x, norm_y, norm_radius, interior_bgr_patch).
        """
        h, w = frame.shape[:2]
        min_dim = float(min(h, w))
        # Champion portraits on LoL minimap are ~8-11% diameter (radius ~0.036..0.062);
        # turret icons are smaller solid blobs (~0.020..0.028 radius).
        min_r = max(8.0, min_dim * 0.034)
        single_max_r = max(13.0, min_dim * 0.064)

        if team_color == "RED":
            m1 = cv2.inRange(hsv, np.array([0, 125, 110]), np.array([10, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([169, 125, 110]), np.array([180, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)
        else:
            # Ally blue/cyan border ring
            mask = cv2.inRange(hsv, np.array([88, 115, 110]), np.array([128, 255, 255]))

        # Bridge thin gaps caused by the white camera viewport rectangle crossing a champion ring
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_circles: List[Tuple[float, float, float]] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < math.pi * (min_r * 0.65) ** 2:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            _, _, bw, bh = cv2.boundingRect(cnt)
            aspect = float(bw) / max(float(bh), 1.0)

            # Isolated single circular icon
            if min_r <= radius <= single_max_r and 0.72 <= aspect <= 1.38:
                raw_circles.append((cx, cy, radius))
                continue

            # Overlapping icons (e.g. ADC + Support or Top + JG):
            # Fill the contour silhouette and locate individual circle centers via distance transform peaks!
            if radius > single_max_r * 0.85 and radius <= single_max_r * 2.8:
                x0, y0, rw, rh = cv2.boundingRect(cnt)
                pad = 4
                sub_filled = np.zeros((rh + 2 * pad, rw + 2 * pad), dtype=np.uint8)
                shifted = cnt - np.array([[[x0 - pad, y0 - pad]]])
                cv2.drawContours(sub_filled, [shifted], -1, 255, thickness=-1)

                dist_map = cv2.distanceTransform(sub_filled, cv2.DIST_L2, 5)
                peak_k = max(5, int(min_r * 1.1) | 1)
                dilated = cv2.dilate(dist_map, np.ones((peak_k, peak_k), np.uint8))
                peaks_y, peaks_x = np.where((dist_map == dilated) & (dist_map >= min_r * 0.72))
                for py, px in zip(peaks_y, peaks_x):
                    pr = float(min(single_max_r, dist_map[py, px]))
                    raw_circles.append((float(x0 - pad + px), float(y0 - pad + py), pr))

        candidates: List[Tuple[float, float, float, np.ndarray]] = []
        for cx, cy, radius in raw_circles:
            nx, ny = cx / float(w), cy / float(h)
            # Ignore false positives sitting on the outer minimap bezel/frame
            if nx < 0.035 or nx > 0.965 or ny < 0.035 or ny > 0.965:
                continue

            # Hollow-ring check: real champion portraits have a textured face inside the border ring,
            # whereas turret/inhibitor/minion icons are SOLID red or blue blobs!
            core_r = max(3, int(radius * 0.52))
            core_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(core_mask, (int(cx), int(cy)), core_r, 255, -1)
            core_pixels = int(np.count_nonzero(core_mask))
            if core_pixels > 0:
                ring_inside_core = int(np.count_nonzero(cv2.bitwise_and(mask, core_mask)))
                if (ring_inside_core / float(core_pixels)) > 0.55:
                    continue

            ir = max(4, int(radius * 0.80))
            x1, y1 = max(0, int(cx - ir)), max(0, int(cy - ir))
            x2, y2 = min(w, int(cx + ir)), min(h, int(cy + ir))
            if (x2 - x1) < 6 or (y2 - y1) < 6:
                continue
            patch = frame[y1:y2, x1:x2]
            candidates.append((nx, ny, radius / min_dim, patch))

        # Non-max deduplication for closely spaced peaks (6-tuple with optional YOLO cid & conf)
        deduped: List[Tuple[float, float, float, np.ndarray, Optional[str], float]] = []
        for cand in sorted(candidates, key=lambda c: c[2], reverse=True):
            if all(math.hypot(cand[0] - d[0], cand[1] - d[1]) > 0.022 for d in deduped):
                deduped.append((cand[0], cand[1], cand[2], cand[3], None, 0.0))
        return deduped[:7]

    def _detect_yolo_candidates(
        self,
        frame: np.ndarray,
        game_state: GameState,
        alive_champ_ids: List[str],
    ) -> Tuple[
        List[Tuple[float, float, float, np.ndarray, Optional[str], float]],
        List[Tuple[float, float, float, np.ndarray, Optional[str], float]],
    ]:
        """Run 10-champion-constrained YOLOv11-ONNX minimap detection and preserve exact predicted champ IDs."""
        if self._yolo is None or not self._yolo.ready:
            return [], []
        h, w = frame.shape[:2]
        min_dim = float(min(h, w))
        ap_now = game_state.active_player()
        ap_cid = ap_now.champ_id if (ap_now is not None and not ap_now.is_dead) else None
        dets = self._yolo.detect_champions(frame, active_champ_ids=alive_champ_ids, priority_champ_id=ap_cid)
        ally_ids = {p.champ_id for p in game_state.allies() if not p.is_dead}
        enemy_ids = {p.champ_id for p in game_state.enemies() if not p.is_dead}
        enemies: List[Tuple[float, float, float, np.ndarray, Optional[str], float]] = []
        allies: List[Tuple[float, float, float, np.ndarray, Optional[str], float]] = []
        for cx, cy, r, conf, norm_cid in dets:
            nx, ny = cx / float(w), cy / float(h)
            if nx < 0.03 or nx > 0.97 or ny < 0.03 or ny > 0.97:
                continue
            # Prefer exact champion-team membership when unique (no mirror); use border ring HSV for mirrors!
            is_ally_only = (norm_cid in ally_ids) and (norm_cid not in enemy_ids)
            is_enemy_only = (norm_cid in enemy_ids) and (norm_cid not in ally_ids)
            if is_enemy_only:
                is_enemy = True
            elif is_ally_only:
                is_enemy = False
            else:
                team_ring = YOLOMinimapDetector.classify_ring_team(frame, cx, cy, r)
                if team_ring is None:
                    continue
                is_enemy = team_ring == "CHAOS"

            ir = max(4, int(r * 0.80))
            x1, y1 = max(0, cx - ir), max(0, cy - ir)
            x2, y2 = min(w, cx + ir), min(h, cy + ir)
            if (x2 - x1) < 6 or (y2 - y1) < 6:
                continue
            patch = frame[y1:y2, x1:x2]
            # Reject flat solid-color turret/inhibitor blobs (real champion portraits have facial texture!)
            core = patch[max(0, (y2 - y1) // 4) : max(2, (y2 - y1) * 3 // 4), max(0, (x2 - x1) // 4) : max(2, (x2 - x1) * 3 // 4)]
            if core.size > 0 and float(cv2.cvtColor(core, cv2.COLOR_BGR2GRAY).std()) < 10.0:
                continue
            item = (nx, ny, r / min_dim, patch, norm_cid, float(conf))
            if is_enemy:
                enemies.append(item)
            else:
                allies.append(item)
        return enemies[:7], allies[:7]

    @staticmethod
    def _merge_candidates(
        primary: List[Tuple[float, float, float, np.ndarray, Optional[str], float]],
        secondary: List[Tuple[float, float, float, np.ndarray, Optional[str], float]],
    ) -> List[Tuple[float, float, float, np.ndarray, Optional[str], float]]:
        """Fuse YOLOv11 high-precision boxes with OpenCV fallback without duplicating overlapping circles."""
        merged = list(primary)
        for cand in secondary:
            if all(math.hypot(cand[0] - m[0], cand[1] - m[1]) > 0.028 for m in merged):
                merged.append(cand)
        return merged[:7]

    def _assign_candidates(
        self,
        candidates: List[Tuple[float, float, float, np.ndarray, Optional[str], float]],
        team_players: List[PlayerInfo],
        game_state: GameState,
    ) -> int:
        """Assign detected circular icons to the up to 5 alive players on that team."""
        # Mark all players on this team temporarily invisible before matching
        for p in team_players:
            tr = self._tracks[p.champ_id]
            tr.visible = False
            tr.confidence = 0.0

        if not candidates or not team_players:
            return 0

        cand_feats = [_extract_feature(c[3]) for c in candidates]
        scores: List[Tuple[float, int, PlayerInfo]] = []

        for ci, (nx, ny, _, _, yolo_cid, yolo_conf) in enumerate(candidates):
            zone = classify_zone(nx, ny, game_state.ally_team)
            for p in team_players:
                tr = self._tracks[p.champ_id]
                # 1) Exact YOLOv11 champion-ID match (massive reliability even with white move lines across portrait!)
                if yolo_cid is not None:
                    if yolo_cid == p.champ_id:
                        yolo_bonus = 0.58 * max(0.45, yolo_conf)
                    else:
                        yolo_bonus = -0.30
                else:
                    yolo_bonus = 0.0

                # 2) Appearance similarity (when template icon is available)
                if p.champ_id in self._templates:
                    app_score = _feature_similarity(cand_feats[ci], self._templates[p.champ_id])
                else:
                    app_score = 0.45

                # 3) Temporal spatial continuity bonus (rewards staying close to last known position)
                spatial_bonus = 0.0
                if tr.last_seen_x is not None and tr.last_seen_y is not None and tr.last_seen_time is not None:
                    dt = max(0.2, game_state.game_time - tr.last_seen_time)
                    dist = math.hypot(nx - tr.last_seen_x, ny - tr.last_seen_y)
                    max_reach = min(0.65, 0.09 + dt * 0.036)
                    if dist <= max_reach:
                        spatial_bonus = 0.16 * (1.0 - dist / max_reach)
                    else:
                        spatial_bonus = -0.08

                # 4) Mild lane-role prior (especially helpful early game or offline without icons)
                role_bonus = self._role_zone_bonus(p.role, zone)

                total = app_score + yolo_bonus + spatial_bonus + role_bonus
                scores.append((total, ci, p))

        # Greedy best-first 1-to-1 matching
        scores.sort(key=lambda item: item[0], reverse=True)
        used_cands: set = set()
        used_champs: set = set()
        matched = 0

        def _commit_match(ci_idx: int, pl: PlayerInfo, match_score: float) -> None:
            nonlocal matched
            used_cands.add(ci_idx)
            used_champs.add(pl.champ_id)
            nx, ny, _, _, _, _ = candidates[ci_idx]
            tr = self._tracks[pl.champ_id]
            now = game_state.game_time
            if tr.last_seen_x is not None and tr.last_seen_y is not None and tr.last_seen_time is not None:
                dt = now - tr.last_seen_time
                if 0.10 <= dt <= 4.0:
                    tr.vx = 0.5 * tr.vx + 0.5 * ((nx - tr.last_seen_x) / dt)
                    tr.vy = 0.5 * tr.vy + 0.5 * ((ny - tr.last_seen_y) / dt)
                else:
                    tr.vx, tr.vy = 0.0, 0.0
                # Active player gets near-raw instant position (0.90) so arrow origin never lags behind you!
                alpha = (0.90 if pl.is_active_player else 0.78) if dt < 1.5 else 1.0
                nx = alpha * nx + (1.0 - alpha) * tr.last_seen_x
                ny = alpha * ny + (1.0 - alpha) * tr.last_seen_y

            tr.visible = True
            tr.x = round(nx, 4)
            tr.y = round(ny, 4)
            tr.last_seen_x = tr.x
            tr.last_seen_y = tr.y
            tr.last_seen_time = now
            tr.confidence = round(min(1.0, max(0.0, match_score)), 3)
            tr.zone = classify_zone(tr.x, tr.y, game_state.ally_team)
            matched += 1

        for score, ci, p in scores:
            if ci in used_cands or p.champ_id in used_champs:
                continue
            if score < self.config.min_match_confidence:
                continue
            _commit_match(ci, p, score)

        # Active-player rescue: our own alive champion is NEVER in fog of war!
        # 1) If 1+ ally circles went unmatched, assign the best remaining ally circle to our active player cleanly.
        rem_players = [p for p in team_players if p.champ_id not in used_champs]
        rem_cands = [ci for ci in range(len(candidates)) if ci not in used_cands]
        ap = next((p for p in rem_players if p.is_active_player), None)
        if ap is not None and rem_cands:
            best_ap = max(
                ((sc, ci) for sc, ci, p in scores if p.champ_id == ap.champ_id and ci in rem_cands),
                default=None,
            )
            if best_ap is not None and (best_ap[0] >= 0.22 or (len(rem_players) == 1 and len(rem_cands) == 1)):
                _commit_match(best_ap[1], ap, max(0.55, best_ap[0]))
                ap = None

        # 2) Short 1.5s occlusion coasting ONLY for our alive active player (handles teammate stacking / camera box crossing)
        if ap is not None and not ap.is_dead:
            tr_ap = self._tracks.get(ap.champ_id)
            if (
                tr_ap is not None
                and tr_ap.last_seen_x is not None
                and tr_ap.last_seen_y is not None
                and tr_ap.last_seen_time is not None
            ):
                dt_miss = game_state.game_time - tr_ap.last_seen_time
                if 0.0 <= dt_miss <= 1.5:
                    tr_ap.visible = True
                    tr_ap.x = round(max(0.03, min(0.97, tr_ap.last_seen_x + tr_ap.vx * min(dt_miss, 0.35))), 4)
                    tr_ap.y = round(max(0.03, min(0.97, tr_ap.last_seen_y + tr_ap.vy * min(dt_miss, 0.35))), 4)
                    tr_ap.confidence = 0.45
                    matched += 1

        return matched

    @staticmethod
    def _role_zone_bonus(role: str, zone: str) -> float:
        if role == "TOP" and zone == "TOP_LANE":
            return 0.08
        if role == "MIDDLE" and zone == "MID_LANE":
            return 0.08
        if role in ("BOTTOM", "UTILITY") and zone == "BOT_LANE":
            return 0.07
        if role == "JUNGLE" and zone in ("TOP_JG", "BOT_JG", "TOP_RIVER", "BOT_RIVER"):
            return 0.07
        return 0.0

    def _detect_lane_waves(
        self,
        hsv: np.ndarray,
        ally_team: str,
        ignore_circles: List[Tuple],
        tracks: Optional[Dict[str, TrackedChampion]] = None,
    ) -> LaneWavePositions:
        """Detect rough minion wave clash fronts along Top, Mid, and Bot lanes from minimap pixels."""
        h, w = hsv.shape[:2]

        # Bright minion dots mask (red enemies + blue/cyan allies)
        red1 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([12, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([168, 120, 120]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red1, red2)
        blue_mask = cv2.inRange(hsv, np.array([88, 110, 120]), np.array([128, 255, 255]))

        # Erase champion icon circles so champion rings don't pollute minion wave estimation
        min_dim = float(min(h, w))
        max_erase_r = int(min_dim * 0.065)
        for cand in ignore_circles:
            nx, ny, nr = cand[0], cand[1], cand[2]
            cx, cy = int(nx * w), int(ny * h)
            rad = min(max_erase_r, int(nr * min_dim * 1.12) + 1)
            cv2.circle(red_mask, (cx, cy), rad, 0, -1)
            cv2.circle(blue_mask, (cx, cy), rad, 0, -1)

        combined = cv2.bitwise_or(red_mask, blue_mask)
        ys, xs = np.where(combined > 0)

        top_prog: Optional[float] = None
        mid_prog: Optional[float] = None
        bot_prog: Optional[float] = None
        if xs.size > 0:
            nxs = xs.astype(np.float32) / float(w)
            nys = ys.astype(np.float32) / float(h)
            is_blue = (blue_mask[ys, xs] > 0)
            top_prog = self._estimate_lane_front(nxs, nys, is_blue, "TOP", ally_team)
            mid_prog = self._estimate_lane_front(nxs, nys, is_blue, "MID", ally_team)
            bot_prog = self._estimate_lane_front(nxs, nys, is_blue, "BOT", ally_team)

        # Fallback: if champions are standing directly on top of the minion wave (occluding minion dots),
        # estimate that lane's wave front from visible laners currently standing in that lane.
        if tracks:
            if top_prog is None:
                top_prog = self._fallback_wave_from_laners(tracks, "TOP", ally_team)
            if mid_prog is None:
                mid_prog = self._fallback_wave_from_laners(tracks, "MID", ally_team)
            if bot_prog is None:
                bot_prog = self._fallback_wave_from_laners(tracks, "BOT", ally_team)

        valid_count = sum(1 for v in (top_prog, mid_prog, bot_prog) if v is not None)
        return LaneWavePositions(
            top=round(top_prog if top_prog is not None else 0.5, 3),
            mid=round(mid_prog if mid_prog is not None else 0.5, 3),
            bot=round(bot_prog if bot_prog is not None else 0.5, 3),
            confidence=round(valid_count / 3.0, 2),
        )

    @staticmethod
    def _fallback_wave_from_laners(
        tracks: Dict[str, TrackedChampion],
        lane: str,
        ally_team: str,
    ) -> Optional[float]:
        zone_target = f"{lane}_LANE"
        progs: List[float] = []
        for tr in tracks.values():
            if not tr.visible or tr.x is None or tr.y is None or tr.zone != zone_target:
                continue
            if lane == "MID":
                p = ((tr.x - 0.16) + (0.84 - tr.y)) / (2.0 * 0.68)
            elif lane == "TOP":
                p = 0.5 * (0.84 - tr.y) / 0.75 if tr.x < tr.y else 0.5 + 0.5 * (tr.x - 0.09) / 0.75
            else:
                p = 0.5 * (tr.x - 0.16) / 0.75 if tr.y > tr.x else 0.5 + 0.5 * (0.91 - tr.y) / 0.75
            p = max(0.0, min(1.0, p))
            progs.append(p if ally_team == "ORDER" else (1.0 - p))
        if not progs:
            return None
        return float(sum(progs) / len(progs))

    @staticmethod
    def _estimate_lane_front(
        nxs: np.ndarray,
        nys: np.ndarray,
        is_blue: np.ndarray,
        lane: str,
        ally_team: str,
    ) -> Optional[float]:
        """Project minion pixels onto a lane's [0..1] progress axis (0=ORDER base, 1=CHAOS base)."""
        if lane == "MID":
            dist = np.abs((nxs + nys) - 1.0) / math.sqrt(2.0)
            in_lane = (dist < 0.065) & (nxs > 0.16) & (nxs < 0.84) & (nys > 0.16) & (nys < 0.84)
            progs = ((nxs[in_lane] - 0.16) + (0.84 - nys[in_lane])) / (2.0 * 0.68)
        elif lane == "TOP":
            left_leg = (nxs < 0.15) & (nys >= 0.05) & (nys <= 0.84)
            top_leg = (nys < 0.15) & (nxs >= 0.05) & (nxs <= 0.84)
            in_lane = left_leg | top_leg
            sub_x = nxs[in_lane]
            sub_y = nys[in_lane]
            progs = np.where(
                sub_x < sub_y,
                0.5 * (0.84 - sub_y) / 0.75,
                0.5 + 0.5 * (sub_x - 0.09) / 0.75,
            )
        else:  # BOT
            bot_leg = (nys > 0.85) & (nxs >= 0.16) & (nxs <= 0.95)
            right_leg = (nxs > 0.85) & (nys >= 0.16) & (nys <= 0.95)
            in_lane = bot_leg | right_leg
            sub_x = nxs[in_lane]
            sub_y = nys[in_lane]
            progs = np.where(
                sub_y > sub_x,
                0.5 * (sub_x - 0.16) / 0.75,
                0.5 + 0.5 * (0.91 - sub_y) / 0.75,
            )

        if progs.size < 4:
            return None

        sub_blue = is_blue[in_lane]
        blue_progs = progs[sub_blue]
        red_progs = progs[~sub_blue]

        if blue_progs.size >= 2 and red_progs.size >= 2:
            # Wave clash front lies between the leading ally minion and leading enemy minion
            front = 0.5 * (float(np.percentile(blue_progs, 85)) + float(np.percentile(red_progs, 15)))
        else:
            front = float(np.median(progs))

        front = max(0.0, min(1.0, front))
        # Convert from ORDER-perspective to ally-perspective
        return front if ally_team == "ORDER" else (1.0 - front)

    def _snapshot_tracks(self) -> Dict[str, TrackedChampion]:
        return {
            cid: TrackedChampion(
                champ_id=tr.champ_id,
                zh_name=tr.zh_name,
                team=tr.team,
                role=tr.role,
                visible=tr.visible,
                x=tr.x,
                y=tr.y,
                last_seen_x=tr.last_seen_x,
                last_seen_y=tr.last_seen_y,
                last_seen_time=tr.last_seen_time,
                vx=round(tr.vx, 4),
                vy=round(tr.vy, 4),
                confidence=tr.confidence,
                is_dead=tr.is_dead,
                zone=tr.zone,
            )
            for cid, tr in self._tracks.items()
        }
