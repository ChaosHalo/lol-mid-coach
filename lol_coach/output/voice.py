from __future__ import annotations

import base64
import heapq
import logging
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

from lol_coach.config import VoiceConfig
from lol_coach.models import VoiceAlert

logger = logging.getLogger(__name__)


_PS_SAPI_LOOP = r"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$zhVoice = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'zh*' } | Select-Object -First 1
if ($zhVoice) {
    $synth.SelectVoice($zhVoice.VoiceInfo.Name)
}
$synth.Rate = __RATE__
$synth.Volume = __VOLUME__
while (($line = [Console]::In.ReadLine()) -ne $null) {
    $b64 = $line.Trim()
    if ($b64.Length -gt 0) {
        try {
            $bytes = [System.Convert]::FromBase64String($b64)
            $text = [System.Text.Encoding]::UTF8.GetString($bytes)
            if ($text.Length -gt 0) {
                $synth.Speak($text)
            }
        } catch {
            # Ignore transient audio or decode errors
        }
    }
}
"""


class VoiceAlertEngine:
    """Non-blocking, priority-queued local Chinese TTS speaker with cooldown anti-spam."""

    def __init__(self, config: VoiceConfig) -> None:
        self.config = config
        self._enabled = config.enabled and config.backend != "disabled"
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: List[Tuple[int, int, VoiceAlert]] = []  # min-heap on (-priority, seq, alert)
        self._seq = 0
        self._last_spoken_at: float = 0.0
        self._last_cat_spoken: Dict[str, float] = {}
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._ps_proc: Optional[subprocess.Popen] = None
        self.spoken_history: List[str] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, flag: bool) -> None:
        with self._lock:
            self._enabled = bool(flag)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, name="voice-tts", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        with self._cv:
            self._cv.notify_all()
        if self._ps_proc is not None:
            try:
                if self._ps_proc.stdin:
                    self._ps_proc.stdin.close()
                self._ps_proc.terminate()
                self._ps_proc.wait(timeout=2.0)
            except Exception:
                pass
            self._ps_proc = None

    def _build_ps_script(self) -> str:
        return (
            _PS_SAPI_LOOP
            .replace("__RATE__", str(max(-10, min(10, int(self.config.rate)))))
            .replace("__VOLUME__", str(max(0, min(100, int(self.config.volume)))))
        )

    def _start_ps_worker(self) -> None:
        script = self._build_ps_script()
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._ps_proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except Exception as exc:
            logger.warning("Windows SAPI worker failed to start, falling back to console: %s", exc)
            self._ps_proc = None

    def enqueue(self, alert: VoiceAlert) -> bool:
        """Queue a voice alert if cooldowns allow. Returns True if accepted."""
        if not alert.text.strip():
            return False
        now = time.monotonic()
        with self._cv:
            if not self._enabled:
                return False

            # Critical alerts (priority >= 90) bypass normal global cooldown after 2.5s
            global_cd = 2.5 if alert.priority >= 90 else self.config.global_cooldown_sec
            if (now - self._last_spoken_at) < global_cd:
                return False

            cat_cd = self.config.category_cooldowns.get(alert.category, 12.0)
            last_cat = self._last_cat_spoken.get(alert.category, 0.0)
            if (now - last_cat) < cat_cd and alert.priority < 95:
                return False

            # Keep queue small so stale callouts never pile up
            if len(self._queue) >= 3:
                heapq.heappop(self._queue)
            self._seq += 1
            heapq.heappush(self._queue, (-alert.priority, self._seq, alert))
            self._last_spoken_at = now
            self._last_cat_spoken[alert.category] = now
            self._cv.notify()
            return True

    def speak_now(self, text: str) -> None:
        """Immediately speak a manual/test phrase regardless of cooldowns."""
        cleaned = text.strip()
        if not cleaned:
            return
        with self._cv:
            self._seq += 1
            alert = VoiceAlert(category="test", priority=100, text=cleaned, game_time=0.0)
            heapq.heappush(self._queue, (-100, self._seq, alert))
            self._cv.notify()

    def _worker_loop(self) -> None:
        while self._running:
            alert: Optional[VoiceAlert] = None
            with self._cv:
                while self._running and not self._queue:
                    self._cv.wait(timeout=0.5)
                if not self._running:
                    break
                if self._queue:
                    _, _, alert = heapq.heappop(self._queue)
            if alert is not None:
                try:
                    self._speak_blocking(alert.text)
                except Exception as exc:
                    logger.warning("Voice worker error (continuing): %s", exc)

    def _speak_blocking(self, text: str) -> None:
        clean = text.replace("\n", " ").replace("\r", " ").strip()
        if not clean:
            return
        self.spoken_history.append(clean)
        if len(self.spoken_history) > 50:
            self.spoken_history.pop(0)

        if self.config.backend == "console":
            logger.info("[VOICE] %s", clean)
            return

        if (
            self.config.backend == "windows_sapi"
            and sys.platform == "win32"
            and (self._ps_proc is None or self._ps_proc.poll() is not None)
        ):
            self._start_ps_worker()

        if self._ps_proc is not None and self._ps_proc.poll() is None and self._ps_proc.stdin:
            try:
                encoded = base64.b64encode(clean.encode("utf-8")).decode("ascii")
                self._ps_proc.stdin.write((encoded + "\n").encode("ascii"))
                self._ps_proc.stdin.flush()
                return
            except Exception as exc:
                logger.debug("SAPI write failed, restarting worker: %s", exc)
                self._ps_proc = None

        logger.info("[VOICE-FALLBACK] %s", clean)
