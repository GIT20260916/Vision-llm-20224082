#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
drowsy_copilot.py - Jetson Orin 8GB 실시간 졸음·부주의 감지 멀티모달 코파일럿
저장소 기준: Vision-llm-20224082 (STT.py / TTS.py / STT+TTS.py / hand2.py / mp_pose_basic.py 경로 일치)

사용 예시:
  python3 drowsy_copilot.py --selftest
  python3 drowsy_copilot.py --check
  python3 drowsy_copilot.py --audio-test
  python3 drowsy_copilot.py --demo-fast
  python3 drowsy_copilot.py --camera 0 --flip 1 --demo-fast
  python3 drowsy_copilot.py --backend mock --text-io --no-vision --demo-fast

단축키 (OpenCV 창 활성화 상태):
  q : 종료 및 세션 요약 출력
  t : 각성 퀴즈 즉시 테스트
  w : 주의 경고 TTS 테스트
  r : 휴식 모드 토글 / 현재 경고 해제
  c : 정자세 기준선 재보정
  h : 도움말 표시 토글
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (BASE_DIR / path)


# 선택 의존성 안전 임포트 (Jetson 외부에서도 --check / --selftest 가능)
try:
    import numpy as np

    NUMPY_AVAILABLE = True
except Exception:
    np = None  # type: ignore[assignment]
    NUMPY_AVAILABLE = False

try:
    import cv2

    CV2_AVAILABLE = True
except Exception:
    cv2 = None  # type: ignore[assignment]
    CV2_AVAILABLE = False

try:
    from PIL import Image, ImageDraw, ImageFont

    PIL_AVAILABLE = True
except Exception:
    Image = ImageDraw = ImageFont = None  # type: ignore[assignment]
    PIL_AVAILABLE = False

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    MEDIAPIPE_AVAILABLE = True
except Exception:
    mp = mp_python = mp_vision = None  # type: ignore[assignment]
    MEDIAPIPE_AVAILABLE = False

try:
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except Exception:
    YOLO = None  # type: ignore[assignment]
    YOLO_AVAILABLE = False


# ============================================================
# 1. 저장소 실제 경로 및 상수
# ============================================================
DEFAULT_MIC_DEVICE = "plughw:2,0"          # STT.py 기본값
FALLBACK_MIC_DEVICES = ("plughw:0,0",)     # STT+TTS.py 기본값
AUDIO_FILE = "src/audio/input.wav"
OUTPUT_FILE = "src/audio/response.wav"
WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
DEFAULT_RECORD_SECONDS = 3                 # STT.py 기본값
DEFAULT_STT_PRE_DELAY_SEC = 0.25           # TTS 직후 에코 유입 방지 대기

PIPER_PYTHON = ".piper_venv/bin/python"
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"

FACE_TASK_PATH = "src/models/MediaPipe/face_landmarker.task"
POSE_TASK_PATH = "src/models/MediaPipe/pose_landmarker_full.task"
HAND_TASK_PATH = "src/models/MediaPipe/hand_landmarker.task"
YOLO_FALLBACK_PATHS = (
    "src/models/YOLO/yolo11n.pt",
    "src/models/YOLO/yolov8n.pt",
    "yolo11n.pt",
    "yolov8n.pt",
)

# hand2.py에서 검증된 관절 각도 포인트 (160도 기준)
FINGER_ANGLE_POINTS = (
    (1, 2, 3),    # 엄지
    (5, 6, 7),    # 검지
    (9, 10, 11),  # 중지
    (13, 14, 15), # 약지
    (17, 18, 19), # 소지
)
HAND_ANGLE_THRESHOLD = 160.0

# FaceLandmarker 478점 기준 EAR / MAR 인덱스
LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)
MOUTH_LEFT = 78
MOUTH_RIGHT = 308
MOUTH_VERT_PAIRS = ((13, 14), (82, 87), (312, 317))

POSE_NOSE = 0
POSE_L_SHOULDER = 11
POSE_R_SHOULDER = 12

REST_VOICE_KEYWORDS = ("휴식", "쉬어", "쉴게", "쉬고", "잠깐")
CANCEL_VOICE_KEYWORDS = ("해제", "그만", "멈춰", "꺼줘", "괜찮아", "알겠어", "깨어")

FALLBACK_QUIZZES = (
    ("17 더하기 26은 얼마일까요?", ("43", "사십삼")),
    ("35에서 18을 빼면 얼마일까요?", ("17", "십칠")),
    ("신호등이 빨간불일 때 정지라면, 초록불일 때는 무엇일까요?", ("출발", "직진", "가", "진행")),
    ("1년은 몇 개월일까요?", ("12", "십이", "열두")),
    ("4 곱하기 9는 얼마일까요?", ("36", "삼십육")),
)


# ============================================================
# 2. 설정 및 이벤트 모델
# ============================================================
@dataclass
class Config:
    backend: str = "ollama"                # ollama | hf | mock
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:4b"
    hf_model: str = "google/gemma-3-4b-it"
    num_ctx: int = 1024
    keep_alive: str = "5m"
    llm_timeout: float = 25.0

    camera: str = "csi"                    # csi | csi:0 | csi:1 | 0 | 1 | <video> | mock
    flip: str = "0"                        # 0 | 1 | -1 | none
    width: int = 640
    height: int = 360
    fps: int = 30

    mic_device: str = DEFAULT_MIC_DEVICE
    record_seconds: int = DEFAULT_RECORD_SECONDS
    stt_delay: float = DEFAULT_STT_PRE_DELAY_SEC
    text_io: bool = False
    no_vision: bool = False
    no_gui: bool = False
    demo_fast: bool = False

    yolo_path: Optional[str] = None
    yolo_imgsz: int = 320
    yolo_conf: float = 0.45
    yolo_every: int = 4

    ear_thr: float = 0.21
    mar_thr: float = 0.60
    eye_warn_sec: float = 1.2
    eye_alert_sec: float = 2.2
    yawn_min_sec: float = 0.8
    yawn_window_sec: float = 60.0
    yawn_alert_count: int = 2
    shoulder_tilt_deg: float = 18.0
    slouch_drop_ratio: float = 0.22
    nod_alert_sec: float = 1.8
    phone_warn_sec: float = 1.2
    score_warn: float = 45.0
    score_alert: float = 75.0
    alert_cooldown_sec: float = 16.0
    rest_mode_sec: float = 180.0
    palm_hold_sec: float = 1.0
    fist_hold_sec: float = 1.2


@dataclass
class FrameMetrics:
    now: float
    face_found: bool = False
    ear: float = 0.0
    mar: float = 0.0
    pose_found: bool = False
    shoulder_tilt_deg: float = 0.0
    slouch_ratio: float = 0.0
    phone_detected: bool = False
    cup_detected: bool = False


@dataclass
class CopilotEvent:
    kind: str       # WARNING | DISTRACTION_PHONE | ALERT_QUIZ | MANUAL_QUIZ
    reason: str
    score: float
    metrics: Dict[str, Any]


# ============================================================
# 3. 기하 계산 (EAR / MAR / 자세 / 손가락 각도 / 제스처)
# ============================================================
def _dist2(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def compute_ear(eye_pts_6: List[Tuple[float, float]]) -> float:
    if len(eye_pts_6) != 6:
        return 0.0
    p1, p2, p3, p4, p5, p6 = eye_pts_6
    horiz = _dist2(p1, p4)
    if horiz < 1e-6:
        return 0.0
    return (_dist2(p2, p6) + _dist2(p3, p5)) / (2.0 * horiz)


def compute_mar(
    vert_pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    left_corner: Tuple[float, float],
    right_corner: Tuple[float, float],
) -> float:
    horiz = _dist2(left_corner, right_corner)
    if horiz < 1e-6 or not vert_pairs:
        return 0.0
    return sum(_dist2(a, b) for a, b in vert_pairs) / (float(len(vert_pairs)) * horiz)


def compute_upper_body_metrics(
    nose: Tuple[float, float],
    l_shoulder: Tuple[float, float],
    r_shoulder: Tuple[float, float],
) -> Tuple[float, float]:
    ls, rs = (r_shoulder, l_shoulder) if l_shoulder[0] > r_shoulder[0] else (l_shoulder, r_shoulder)
    dx = rs[0] - ls[0]
    dy = rs[1] - ls[1]
    width = math.hypot(dx, dy)
    if width < 1e-5:
        return 0.0, 0.0
    tilt_deg = math.degrees(math.atan2(dy, dx))
    mid_y = 0.5 * (ls[1] + rs[1])
    slouch_ratio = (mid_y - nose[1]) / width
    return float(tilt_deg), float(slouch_ratio)


def calculate_angle(
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
    p3: Tuple[float, float, float],
) -> float:
    """hand2.py와 동일한 3점 관절 각도 계산 (도)"""
    v1 = (p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2])
    v2 = (p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2])
    m1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
    m2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2)
    if m1 < 1e-6 or m2 < 1e-6:
        return 0.0
    cos_v = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (m1 * m2)))
    return math.degrees(math.acos(cos_v))


def count_fingers_hand2(hand_lms: List[Tuple[float, float, float]]) -> int:
    """hand2.py 각도 임계값(160도) 계승 + 엄지 손바닥 거리 보정"""
    if len(hand_lms) != 21:
        return 0
    cnt = 0
    for i1, i2, i3 in FINGER_ANGLE_POINTS:
        ang = calculate_angle(hand_lms[i1], hand_lms[i2], hand_lms[i3])
        if i1 == 1:
            palm_w = max(_dist2((hand_lms[5][0], hand_lms[5][1]), (hand_lms[17][0], hand_lms[17][1])), 1e-4)
            thumb_gap = _dist2((hand_lms[4][0], hand_lms[4][1]), (hand_lms[17][0], hand_lms[17][1]))
            if ang >= 155.0 and thumb_gap > palm_w * 0.90:
                cnt += 1
        elif ang >= HAND_ANGLE_THRESHOLD:
            cnt += 1
    return cnt


class GestureController:
    """
    - 손바닥 좌우 흔들기(WAVE) 또는 손바닥 1초 유지(PALM_HOLD) -> 경고/퀴즈 해제
    - 주먹 1.2초 유지(FIST_HOLD) -> 휴식 모드 토글
    """

    def __init__(self, palm_hold_sec: float = 1.0, fist_hold_sec: float = 1.2) -> None:
        self.palm_hold_sec = palm_hold_sec
        self.fist_hold_sec = fist_hold_sec
        self._palm_start: Optional[float] = None
        self._fist_start: Optional[float] = None
        self._hist: Deque[Tuple[float, float]] = deque(maxlen=25)
        self._last_cancel_ts = -999.0
        self._last_fist_ts = -999.0

    def update(self, fingers: Optional[int], palm_x: Optional[float], now: float) -> Optional[str]:
        if fingers is None or palm_x is None:
            self._palm_start = None
            self._fist_start = None
            return None

        # 주먹 유지 -> 휴식 모드 토글
        if fingers == 0:
            self._palm_start = None
            if self._fist_start is None:
                self._fist_start = now
            elif (now - self._fist_start) >= self.fist_hold_sec and (now - self._last_fist_ts) >= 3.0:
                self._last_fist_ts = now
                self._fist_start = None
                self._hist.clear()
                return "FIST_HOLD"
            return None

        self._fist_start = None

        # 손바닥 4~5손가락 펼침 -> 1초 유지 또는 좌우 스와이프
        if fingers >= 4:
            if self._palm_start is None:
                self._palm_start = now
            elif (now - self._palm_start) >= self.palm_hold_sec and (now - self._last_cancel_ts) >= 2.0:
                self._last_cancel_ts = now
                self._palm_start = None
                self._hist.clear()
                return "PALM_HOLD"

            self._hist.append((now, palm_x))
            while self._hist and (now - self._hist[0][0]) > 0.7:
                self._hist.popleft()
            if len(self._hist) >= 4 and (now - self._last_cancel_ts) >= 2.0:
                t0, x0 = self._hist[0]
                if (now - t0) >= 0.12 and abs(palm_x - x0) >= 0.22:
                    self._last_cancel_ts = now
                    self._palm_start = None
                    self._hist.clear()
                    return "PALM_SWIPE"
        else:
            self._palm_start = None
            if self._hist and (now - self._hist[-1][0]) > 0.35:
                self._hist.clear()
        return None


# ============================================================
# 4. 졸음·부주의 상태 머신 (스레드 안전)
# ============================================================
class DrowsinessStateEngine:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self.state = "NORMAL"   # NORMAL | WARNING | ALERT_QUIZ | REST_MODE
        self.rest_until = 0.0
        self.score = 0.0

        self.smooth_ear: Optional[float] = None
        self.smooth_mar: Optional[float] = None
        self._slouch_samples: List[float] = []
        self.baseline_slouch: Optional[float] = None

        self.eye_closed_sec = 0.0
        self.yawn_active_sec = 0.0
        self._yawn_counted = False
        self.yawn_times: Deque[float] = deque()
        self.nod_sec = 0.0
        self.phone_sec = 0.0

        self._last_ts: Optional[float] = None
        self._last_alert_ts = -999.0
        self._last_warn_ts = -999.0
        self._last_phone_ts = -999.0

    def reset_calibration(self) -> None:
        with self.lock:
            self._slouch_samples.clear()
            self.baseline_slouch = None

    def get_snapshot(self) -> Tuple[str, float, float, float, int, float]:
        with self.lock:
            return (
                self.state,
                self.score,
                self.smooth_ear or 0.0,
                self.smooth_mar or 0.0,
                len(self.yawn_times),
                self.rest_until,
            )

    def enter_rest_mode(self, now: float, duration: Optional[float] = None) -> None:
        with self.lock:
            self.state = "REST_MODE"
            self.rest_until = now + (self.cfg.rest_mode_sec if duration is None else duration)
            self.score = 0.0
            self.eye_closed_sec = 0.0
            self.nod_sec = 0.0
            self.phone_sec = 0.0

    def exit_rest_mode(self) -> None:
        with self.lock:
            if self.state == "REST_MODE":
                self.state = "NORMAL"
                self.rest_until = 0.0

    def toggle_rest_mode(self, now: float) -> str:
        with self.lock:
            if self.state == "REST_MODE":
                self.state = "NORMAL"
                self.rest_until = 0.0
                return "NORMAL"
            self.state = "REST_MODE"
            self.rest_until = now + self.cfg.rest_mode_sec
            self.score = 0.0
            self.eye_closed_sec = 0.0
            self.nod_sec = 0.0
            self.phone_sec = 0.0
            return "REST_MODE"

    def clear_alert(self) -> None:
        with self.lock:
            if self.state in ("WARNING", "ALERT_QUIZ"):
                self.state = "NORMAL"
                self.score = min(self.score, 20.0)
                self.eye_closed_sec = 0.0
                self.nod_sec = 0.0

    def update(self, m: FrameMetrics) -> Optional[CopilotEvent]:
        with self.lock:
            dt_sec = 0.05 if self._last_ts is None else max(0.0, min(0.5, m.now - self._last_ts))
            self._last_ts = m.now

            if self.state == "REST_MODE":
                if m.now >= self.rest_until:
                    self.state = "NORMAL"
                else:
                    return None

            while self.yawn_times and (m.now - self.yawn_times[0]) > self.cfg.yawn_window_sec:
                self.yawn_times.popleft()

            alpha = 0.35
            if m.face_found:
                self.smooth_ear = m.ear if self.smooth_ear is None else (alpha * m.ear + (1 - alpha) * self.smooth_ear)
                self.smooth_mar = m.mar if self.smooth_mar is None else (alpha * m.mar + (1 - alpha) * self.smooth_mar)
            else:
                self.eye_closed_sec = max(0.0, self.eye_closed_sec - dt_sec * 0.5)
                self.yawn_active_sec = 0.0
                self._yawn_counted = False

            if m.pose_found and m.slouch_ratio > 0.1 and len(self._slouch_samples) < 25:
                self._slouch_samples.append(m.slouch_ratio)
                if len(self._slouch_samples) == 25:
                    sorted_s = sorted(self._slouch_samples)
                    self.baseline_slouch = sorted_s[len(sorted_s) // 2]

            reasons: List[str] = []
            delta = -12.0 * dt_sec

            if m.face_found and self.smooth_ear is not None and self.smooth_mar is not None:
                if self.smooth_ear < self.cfg.ear_thr:
                    self.eye_closed_sec += dt_sec
                    delta += 45.0 * dt_sec
                    if self.eye_closed_sec >= self.cfg.eye_warn_sec:
                        reasons.append(f"눈 감김 {self.eye_closed_sec:.1f}초")
                else:
                    self.eye_closed_sec = max(0.0, self.eye_closed_sec - dt_sec * 2.5)

                if self.smooth_mar > self.cfg.mar_thr:
                    self.yawn_active_sec += dt_sec
                    if self.yawn_active_sec >= self.cfg.yawn_min_sec and not self._yawn_counted:
                        self.yawn_times.append(m.now)
                        self._yawn_counted = True
                        delta += 28.0
                else:
                    self.yawn_active_sec = 0.0
                    self._yawn_counted = False

                if len(self.yawn_times) >= self.cfg.yawn_alert_count:
                    reasons.append(f"하품 {len(self.yawn_times)}회")

            # Pose만으로 졸음 끄덕임/기울임 감지 가능 (face_landmarker.task 미설치 시에도 동작)
            if m.pose_found:
                if abs(m.shoulder_tilt_deg) > self.cfg.shoulder_tilt_deg:
                    delta += 20.0 * dt_sec
                    reasons.append(f"상체 기울임 {abs(m.shoulder_tilt_deg):.0f}도")
                if self.baseline_slouch is not None and m.slouch_ratio < self.baseline_slouch * (1.0 - self.cfg.slouch_drop_ratio):
                    self.nod_sec += dt_sec
                    delta += 32.0 * dt_sec
                    if self.nod_sec >= self.cfg.nod_alert_sec:
                        reasons.append(f"고개 숙임/처짐 {self.nod_sec:.1f}초")
                else:
                    self.nod_sec = max(0.0, self.nod_sec - dt_sec * 2.0)

            if m.phone_detected:
                self.phone_sec += dt_sec
                delta += 26.0 * dt_sec
                if self.phone_sec >= self.cfg.phone_warn_sec:
                    reasons.append("휴대폰 사용")
            else:
                self.phone_sec = max(0.0, self.phone_sec - dt_sec * 2.0)

            self.score = max(0.0, min(100.0, self.score + delta))
            snap = {
                "ear": round(self.smooth_ear or 0.0, 3),
                "mar": round(self.smooth_mar or 0.0, 3),
                "eye_closed_sec": round(self.eye_closed_sec, 1),
                "yawn_count": len(self.yawn_times),
                "nod_sec": round(self.nod_sec, 1),
                "phone": m.phone_detected,
            }

            severe = (
                self.score >= self.cfg.score_alert
                or self.eye_closed_sec >= self.cfg.eye_alert_sec
                or self.nod_sec >= self.cfg.nod_alert_sec * 1.5
                or len(self.yawn_times) >= self.cfg.yawn_alert_count + 1
            )
            if severe and (m.now - self._last_alert_ts) >= self.cfg.alert_cooldown_sec:
                self.state = "ALERT_QUIZ"
                self._last_alert_ts = m.now
                return CopilotEvent("ALERT_QUIZ", ", ".join(reasons) or "졸음 위험 상승", round(self.score, 1), snap)

            if m.phone_detected and self.phone_sec >= self.cfg.phone_warn_sec and (m.now - self._last_phone_ts) >= 12.0:
                self._last_phone_ts = m.now
                if self.state == "NORMAL":
                    self.state = "WARNING"
                return CopilotEvent("DISTRACTION_PHONE", "휴대폰 사용 감지", round(self.score, 1), snap)

            if (self.score >= self.cfg.score_warn or self.eye_closed_sec >= self.cfg.eye_warn_sec) and (m.now - self._last_warn_ts) >= 10.0:
                self._last_warn_ts = m.now
                if self.state == "NORMAL":
                    self.state = "WARNING"
                return CopilotEvent("WARNING", ", ".join(reasons) or "초기 피로 징후", round(self.score, 1), snap)

            if self.score < 25.0 and self.state == "WARNING":
                self.state = "NORMAL"
            return None


# ============================================================
# 5. STT (whisper.cpp) / TTS (Piper) - STT.py / TTS.py 그대로 연동
# ============================================================
class AudioIO:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.audio_in = resolve_path(AUDIO_FILE)
        self.audio_out = resolve_path(OUTPUT_FILE)
        self.whisper_bin = resolve_path(WHISPER_PATH)
        self.whisper_model = resolve_path(WHISPER_MODEL)
        self.piper_py = resolve_path(PIPER_PYTHON)
        self.piper_model = resolve_path(PIPER_MODEL)
        self.has_arecord = shutil.which("arecord") is not None
        self.has_aplay = shutil.which("aplay") is not None
        self.has_pasuspender = shutil.which("pasuspender") is not None

    def _run_cancellable(self, cmd: List[str], cancel_event: threading.Event, timeout: float = 20.0) -> int:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        start = time.monotonic()
        while proc.poll() is None:
            if cancel_event.is_set() or (time.monotonic() - start) > timeout:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return -1
            time.sleep(0.08)
        return proc.returncode

    def speak(self, text: str, cancel_event: threading.Event) -> None:
        msg = text.strip()
        if not msg or cancel_event.is_set():
            return
        print(f"[TTS] {msg}")
        if self.cfg.text_io or self.cfg.backend == "mock":
            return
        if not (self.piper_py.exists() and self.piper_model.exists() and self.has_aplay):
            return
        self.audio_out.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                [str(self.piper_py), "-m", "piper", "-m", str(self.piper_model), "-f", str(self.audio_out), "--", msg],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=25,
                check=True,
            )
            self._run_cancellable(["aplay", str(self.audio_out)], cancel_event, timeout=25.0)
        except Exception as e:
            print(f"[WARN] Piper/aplay 오류: {e}")

    def listen(self, cancel_event: threading.Event) -> str:
        if cancel_event.is_set():
            return ""
        if self.cfg.text_io or self.cfg.backend == "mock":
            if self.cfg.text_io:
                try:
                    return input("[음성 대신 입력] > ").strip()
                except EOFError:
                    return ""
            return "네, 괜찮습니다. 잘 들립니다."

        if not (self.whisper_bin.exists() and self.whisper_model.exists() and self.has_arecord):
            return ""

        if self.cfg.stt_delay > 0:
            time.sleep(self.cfg.stt_delay)
        if cancel_event.is_set():
            return ""

        self.audio_in.parent.mkdir(parents=True, exist_ok=True)
        devices = [self.cfg.mic_device] + [d for d in FALLBACK_MIC_DEVICES if d != self.cfg.mic_device]
        recorded = False
        for dev in devices:
            base_cmd = [
                "arecord", "-D", dev,
                "-f", "S16_LE", "-r", "16000", "-c", "1",
                "-d", str(max(1, self.cfg.record_seconds)),
                str(self.audio_in),
            ]
            cmd = (["pasuspender", "--"] + base_cmd) if self.has_pasuspender else base_cmd
            rc = self._run_cancellable(cmd, cancel_event, timeout=self.cfg.record_seconds + 5.0)
            if rc == 0 and self.audio_in.exists() and self.audio_in.stat().st_size > 1000:
                recorded = True
                break
            if cancel_event.is_set():
                return ""
        if not recorded:
            print(f"[WARN] 마이크 녹음 실패 (시도 장치: {devices})")
            return ""

        try:
            res = subprocess.run(
                [
                    str(self.whisper_bin),
                    "-m", str(self.whisper_model),
                    "-f", str(self.audio_in),
                    "-l", "ko",
                    "--no-timestamps",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                errors="ignore",
            )
            lines = [re.sub(r"\[[^\]]*\]", "", ln).strip() for ln in (res.stdout or "").splitlines()]
            return " ".join(ln for ln in lines if ln and not ln.startswith("whisper_")).strip()
        except Exception as e:
            print(f"[WARN] whisper-cli 오류: {e}")
            return ""


# ============================================================
# 6. LLM (Gemma 3 4B: Ollama / Hugging Face / Mock)
# ============================================================
class GemmaClient:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.active_backend = "mock"
        self.active_model = "fallback-quiz"
        self._hf_pipe: Any = None
        self._setup()

    def _setup(self) -> None:
        if self.cfg.backend == "mock":
            return
        if self.cfg.backend == "ollama":
            try:
                with urllib.request.urlopen(self.cfg.ollama_url.rstrip("/") + "/api/tags", timeout=3.0) as r:
                    models = [m.get("name", "") for m in json.loads(r.read().decode("utf-8")).get("models", [])]
                if self.cfg.ollama_model in models:
                    self.active_backend = "ollama"
                    self.active_model = self.cfg.ollama_model
                    return
                for m in models:
                    if "gemma3" in m.lower() or "gemma" in m.lower():
                        self.active_backend = "ollama"
                        self.active_model = m
                        return
                print(f"[WARN] Ollama에 {self.cfg.ollama_model} 모델 없음 (설치됨: {models}) -> 폴백 퀴즈 사용")
            except Exception as e:
                print(f"[WARN] Ollama 연결 실패({e}) -> 폴백 퀴즈 사용")
            return
        if self.cfg.backend == "hf":
            try:
                import torch
                from transformers import pipeline

                kw: Dict[str, Any] = {"model": self.cfg.hf_model}
                if torch.cuda.is_available():
                    kw["device_map"] = "auto"
                    kw["torch_dtype"] = torch.bfloat16
                self._hf_pipe = pipeline("text-generation", **kw)
                self.active_backend = "hf"
                self.active_model = self.cfg.hf_model
            except Exception as e:
                print(f"[WARN] Hugging Face 로드 실패({e}) -> 폴백 퀴즈 사용")

    def _chat(self, sys_p: str, usr_p: str, max_tokens: int = 80) -> Optional[str]:
        if self.active_backend == "ollama":
            ka: Any = 0 if self.cfg.keep_alive == "0" else self.cfg.keep_alive
            body = {
                "model": self.active_model,
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                "stream": False,
                "keep_alive": ka,
                "options": {"num_ctx": self.cfg.num_ctx, "num_predict": max_tokens, "temperature": 0.6},
            }
            req = urllib.request.Request(
                self.cfg.ollama_url.rstrip("/") + "/api/chat",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.llm_timeout) as r:
                    txt = json.loads(r.read().decode("utf-8")).get("message", {}).get("content", "").strip()
                    return re.sub(r"[*_`#]", "", txt).strip() or None
            except Exception as e:
                print(f"[WARN] Ollama 응답 오류: {e}")
                return None
        if self.active_backend == "hf" and self._hf_pipe is not None:
            try:
                out = self._hf_pipe(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=0.6,
                )
                gen = out[0]["generated_text"]
                txt = str(gen[-1].get("content", "") if isinstance(gen, list) else gen)
                return re.sub(r"[*_`#]", "", txt).strip() or None
            except Exception as e:
                print(f"[WARN] HF 추론 오류: {e}")
        return None

    def make_quiz(self, reason: str, metrics: Dict[str, Any]) -> Tuple[str, Optional[Tuple[str, ...]]]:
        sys_p = (
            "너는 졸음 운전을 막는 한국어 AI 코파일럿이다. 마크다운과 이모지 없이 존댓말 1~2문장으로 "
            "간단한 암산 또는 상식 각성 퀴즈를 딱 1문제만 출제해라."
        )
        usr_p = f"감지 상황: {reason}, 지표: {json.dumps(metrics, ensure_ascii=False)}. 짧은 경고와 퀴즈 1문제만 말해줘."
        resp = self._chat(sys_p, usr_p, max_tokens=85)
        if resp:
            return resp, None
        q, ans_keys = random.choice(FALLBACK_QUIZZES)
        return f"잠깐만요, {reason} 신호가 감지됐습니다. 정신 깨우게 문제 하나 드릴게요. {q}", ans_keys

    def feedback(self, quiz: str, answer: str, reason: str) -> str:
        sys_p = "너는 한국어 차량 AI 코파일럿이다. 이모지·마크다운 없이 존댓말 1~2문장으로 답변에 반응하고 안전 운전을 당부해라."
        usr_p = f"퀴즈: {quiz}\n운전자 답변: {answer}\n감지 상황: {reason}\n짧게 피드백해줘."
        resp = self._chat(sys_p, usr_p, max_tokens=75)
        if resp:
            return resp
        return f"'{answer}' 답변 확인했습니다. 피곤하시면 가까운 졸음쉼터에서 꼭 쉬어가세요."


# ============================================================
# 7. 오케스트레이터 (비동기 STT/TTS/LLM 워커)
# ============================================================
class CopilotOrchestrator:
    def __init__(self, cfg: Config, engine: DrowsinessStateEngine, gemma: GemmaClient, audio: AudioIO) -> None:
        self.cfg = cfg
        self.engine = engine
        self.gemma = gemma
        self.audio = audio
        self.stats = {
            "alerts_triggered": 0,
            "quiz_pass": 0,
            "quiz_cancel": 0,
            "quiz_fail": 0,
            "escalations": 0,
            "rest_entries": 0,
        }
        self.events: "queue.Queue[Optional[CopilotEvent]]" = queue.Queue(maxsize=4)
        self.stop_event = threading.Event()
        self.cancel_event = threading.Event()
        self.lock = threading.Lock()
        self.hud = {"phase": "모니터링 중", "subtitle": ""}
        self._worker = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._worker.start()

    def submit(self, ev: CopilotEvent) -> None:
        try:
            self.events.put_nowait(ev)
        except queue.Full:
            pass

    def set_hud(self, phase: str, subtitle: str) -> None:
        with self.lock:
            self.hud["phase"] = phase
            self.hud["subtitle"] = subtitle

    def get_hud(self) -> Tuple[str, str]:
        with self.lock:
            return self.hud["phase"], self.hud["subtitle"]

    def cancel_by_gesture(self, msg: str = "손바닥 해제 확인. 감시를 재개합니다.") -> None:
        self.cancel_event.set()
        self.engine.clear_alert()
        self.stats["quiz_cancel"] += 1
        self.set_hud("대기 복귀", msg)
        threading.Thread(target=self.audio.speak, args=(msg, threading.Event()), daemon=True).start()

    def stop(self) -> None:
        self.stop_event.set()
        self.cancel_event.set()
        try:
            self.events.put_nowait(None)
        except queue.Full:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                ev = self.events.get(timeout=0.3)
            except queue.Empty:
                continue
            if ev is None:
                break

            self.cancel_event.clear()
            if ev.kind == "DISTRACTION_PHONE":
                msg = "운전 중 휴대폰 사용이 감지되었습니다. 전방을 주시해 주세요."
                self.set_hud("부주의 경고", msg)
                self.audio.speak(msg, self.cancel_event)
                continue

            if ev.kind == "WARNING":
                msg = f"주의하세요. {ev.reason} 신호가 감지됐습니다. 창문을 열어 환기해 보세요."
                self.set_hud("주의 경고", msg)
                self.audio.speak(msg, self.cancel_event)
                continue

            # ALERT_QUIZ / MANUAL_QUIZ
            self.stats["alerts_triggered"] += 1
            self.set_hud("퀴즈 생성 중", ev.reason)
            quiz, ans_keys = self.gemma.make_quiz(ev.reason, ev.metrics)
            if self.cancel_event.is_set():
                continue

            self.set_hud("각성 퀴즈 출제", quiz)
            self.audio.speak(quiz, self.cancel_event)
            if self.cancel_event.is_set():
                continue

            self.set_hud("음성 응답 대기", quiz)
            heard = self.audio.listen(self.cancel_event)
            if self.cancel_event.is_set():
                continue

            if not heard:
                self.stats["quiz_fail"] += 1
                self.stats["escalations"] += 1
                esc = "위험 경고입니다. 응답이 확인되지 않았습니다. 안전한 곳에 정차하세요. 해제하려면 손을 좌우로 흔들거나 손바닥을 1초간 보여 주세요."
                self.set_hud("위험 에스컬레이션", esc)
                self.audio.speak(esc, self.cancel_event)
                continue

            if any(k in heard for k in REST_VOICE_KEYWORDS):
                self.engine.enter_rest_mode(time.monotonic())
                self.stats["rest_entries"] += 1
                msg = "휴식 모드로 전환합니다."
                self.set_hud("휴식 모드", msg)
                self.audio.speak(msg, self.cancel_event)
                continue

            if any(k in heard for k in CANCEL_VOICE_KEYWORDS):
                self.stats["quiz_pass"] += 1
                msg = "확인했습니다. 계속 안전 운전하세요."
                self.set_hud("대기 복귀", msg)
                self.audio.speak(msg, self.cancel_event)
                self.engine.clear_alert()
                continue

            if ans_keys and any(k in heard.replace(" ", "") for k in ans_keys):
                self.stats["quiz_pass"] += 1
                msg = "정답입니다! 정신이 좀 드셨나요? 안전 운전 이어가세요."
            else:
                self.stats["quiz_pass"] += 1
                msg = self.gemma.feedback(quiz, heard, ev.reason)
            self.set_hud("피드백 안내", msg)
            self.audio.speak(msg, self.cancel_event)
            self.engine.clear_alert()


# ============================================================
# 8. 카메라 & 비전(MediaPipe Tasks / YOLO) & 한글 HUD
# ============================================================
def build_csi_pipeline(sensor_id: int, width: int, height: int, fps: int) -> str:
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=1280, height=720, framerate={fps}/1 ! "
        f"nvvidconv ! video/x-raw, width={width}, height={height}, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! "
        f"queue leaky=downstream max-size-buffers=1 ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


def open_camera(cfg: Config) -> Tuple[Optional[Any], str]:
    if not CV2_AVAILABLE or cfg.no_vision or cfg.camera == "mock":
        return None, "mock"
    cam = cfg.camera.strip()
    if cam.startswith("csi"):
        sid = int(cam.split(":")[1]) if ":" in cam else 0
        pipe = build_csi_pipeline(sid, cfg.width, cfg.height, cfg.fps)
        cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            return cap, f"csi:{sid}"
        cap.release()
        print("[WARN] CSI GStreamer 열기 실패 -> USB(0) 시도")
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            return cap, "usb:0"
        cap.release()
        return None, "mock"
    if cam.isdigit():
        idx = int(cam)
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
            return cap, f"usb:{idx}"
        cap.release()
        return None, "mock"
    cap = cv2.VideoCapture(cam)
    if cap.isOpened():
        return cap, f"file:{cam}"
    cap.release()
    return None, "mock"


def apply_flip(frame: Any, flip_opt: str) -> Any:
    if flip_opt == "none":
        return frame
    return cv2.flip(frame, int(flip_opt))


class KoreanHUD:
    FONTS = (
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    )

    def __init__(self) -> None:
        self.font_path: Optional[str] = None
        self._cache: Dict[int, Any] = {}
        if PIL_AVAILABLE:
            for p in self.FONTS:
                if Path(p).exists():
                    self.font_path = p
                    break

    def draw(self, frame: Any, items: List[Tuple[str, int, int, int, Tuple[int, int, int]]]) -> Any:
        if self.font_path and PIL_AVAILABLE:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(img)
            for text, x, y, size, bgr in items:
                if size not in self._cache:
                    self._cache[size] = ImageFont.truetype(self.font_path, size)
                dr.text((x, y), text, font=self._cache[size], fill=(bgr[2], bgr[1], bgr[0]))
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        for text, x, y, size, bgr in items:
            safe = text.encode("ascii", errors="ignore").decode("ascii").strip()
            if safe:
                cv2.putText(frame, safe, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, max(0.4, size / 34.0), bgr, 1, cv2.LINE_AA)
        return frame


def resolve_yolo_path(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        p = resolve_path(explicit)
        return p if p.exists() else None
    for cand in YOLO_FALLBACK_PATHS:
        p = resolve_path(cand)
        if p.exists():
            return p
    return None


# ============================================================
# 9. 진단(--check), 오디오 테스트(--audio-test), 자가 테스트(--selftest)
# ============================================================
def run_check(cfg: Config) -> int:
    print(f"=== 환경 / 파일 점검 (--check) | 기준 폴더: {BASE_DIR} ===")
    print(f" - 기본 카메라: {cfg.camera} (flip={cfg.flip})")
    print(f" - 오디오 설정: mic={cfg.mic_device} (fallback={', '.join(FALLBACK_MIC_DEVICES)}), record={cfg.record_seconds}s, delay={cfg.stt_delay}s")
    for name, ok in (
        ("numpy", NUMPY_AVAILABLE),
        ("opencv", CV2_AVAILABLE),
        ("pillow", PIL_AVAILABLE),
        ("mediapipe", MEDIAPIPE_AVAILABLE),
        ("ultralytics", YOLO_AVAILABLE),
    ):
        print(f" - {name:11s}: {'OK' if ok else 'MISSING'}")
    print(f" - DISPLAY    : {os.environ.get('DISPLAY', '(미설정 - GUI 창 불가 시 --no-gui)')}")
    for cli in ("arecord", "aplay", "pasuspender"):
        print(f" - CLI {cli:11s}: {'OK' if shutil.which(cli) else '없음'}")
    for label, p in (
        ("Face .task (정밀 눈감김)", resolve_path(FACE_TASK_PATH)),
        ("Pose .task (기본 자세)", resolve_path(POSE_TASK_PATH)),
        ("Hand .task (제스처)", resolve_path(HAND_TASK_PATH)),
        ("YOLO 가중치", resolve_yolo_path(cfg.yolo_path) or resolve_path(YOLO_FALLBACK_PATHS[0])),
        ("whisper-cli", resolve_path(WHISPER_PATH)),
        ("whisper 모델", resolve_path(WHISPER_MODEL)),
        ("Piper venv Python", resolve_path(PIPER_PYTHON)),
        ("Piper 한국어 모델", resolve_path(PIPER_MODEL)),
    ):
        print(f" - {label:22s}: {'OK' if p.exists() else '없음'} ({p})")
    try:
        with urllib.request.urlopen(cfg.ollama_url.rstrip("/") + "/api/tags", timeout=2.5) as r:
            names = [m.get("name", "") for m in json.loads(r.read().decode("utf-8")).get("models", [])]
            print(f" - Ollama 연결            : OK (설치 모델: {', '.join(names) if names else '없음'})")
    except Exception as e:
        print(f" - Ollama 연결            : 실패 ({e})")
    return 0


def run_audio_test(cfg: Config) -> int:
    audio = AudioIO(cfg)
    ev = threading.Event()
    audio.speak("오디오 테스트입니다. 마이크 테스트를 시작합니다. 말씀해 주세요.", ev)
    heard = audio.listen(ev)
    print(f"[AUDIO TEST STT]: {heard or '(인식 결과 없음)'}")
    audio.speak(f"인식된 내용입니다. {heard}" if heard else "음성이 인식되지 않았습니다.", ev)
    return 0


def run_selftest() -> int:
    print("=== Jetson 없는 로직 자가 테스트 (--selftest) ===")
    assert compute_ear([(0, 0), (1, 1), (3, 1), (4, 0), (3, -1), (1, -1)]) > 0.4
    assert compute_ear([(0, 0), (1, 0.1), (3, 0.1), (4, 0), (3, -0.1), (1, -0.1)]) < 0.1
    assert compute_mar([((2, 1.8), (2, -1.8))], (0, 0), (4, 0)) > 0.7
    tilt_flat, slouch_flat = compute_upper_body_metrics((320, 120), (260, 220), (380, 220))
    assert abs(tilt_flat) < 1.0 and slouch_flat > 0.7

    gc = GestureController(palm_hold_sec=0.8, fist_hold_sec=0.8)
    assert gc.update(0, 0.5, 0.0) is None
    assert gc.update(0, 0.5, 0.9) == "FIST_HOLD"
    assert gc.update(5, 0.5, 2.0) is None
    assert gc.update(5, 0.5, 2.9) == "PALM_HOLD"

    cfg = Config(backend="mock", demo_fast=True, eye_warn_sec=0.5, eye_alert_sec=1.2, alert_cooldown_sec=5.0)
    eng = DrowsinessStateEngine(cfg)
    kinds = []
    for i in range(20):
        ev = eng.update(FrameMetrics(now=i * 0.1, face_found=True, ear=0.14, mar=0.15))
        if ev:
            kinds.append(ev.kind)
    assert "ALERT_QUIZ" in kinds, f"ALERT_QUIZ 미발생: {kinds}"
    eng.enter_rest_mode(2.5, duration=10.0)
    assert eng.state == "REST_MODE" and eng.update(FrameMetrics(now=3.0, face_found=True, ear=0.10)) is None

    g = GemmaClient(cfg)
    q, _ = g.make_quiz("눈 감김 2.0초", {"ear": 0.14})
    assert len(q) > 5
    print(f"모든 자가 테스트 통과! (events={kinds})")
    return 0


# ============================================================
# 10. 메인 루프
# ============================================================
def run_app(cfg: Config) -> int:
    if cfg.demo_fast:
        cfg.eye_warn_sec = min(cfg.eye_warn_sec, 0.7)
        cfg.eye_alert_sec = min(cfg.eye_alert_sec, 1.4)
        cfg.yawn_alert_count = 1
        cfg.nod_alert_sec = min(cfg.nod_alert_sec, 1.2)
        cfg.alert_cooldown_sec = min(cfg.alert_cooldown_sec, 8.0)
        cfg.score_warn = min(cfg.score_warn, 30.0)
        cfg.score_alert = min(cfg.score_alert, 55.0)

    engine = DrowsinessStateEngine(cfg)
    gestures = GestureController(cfg.palm_hold_sec, cfg.fist_hold_sec)
    gemma = GemmaClient(cfg)
    audio = AudioIO(cfg)
    orch = CopilotOrchestrator(cfg, engine, gemma, audio)
    orch.start()

    cap, cam_mode = open_camera(cfg)
    face_lm = pose_lm = hand_lm = yolo = None
    hud = KoreanHUD()

    if MEDIAPIPE_AVAILABLE and not cfg.no_vision and cam_mode != "mock":
        fp, pp, hp = resolve_path(FACE_TASK_PATH), resolve_path(POSE_TASK_PATH), resolve_path(HAND_TASK_PATH)
        if fp.exists():
            face_lm = mp_vision.FaceLandmarker.create_from_options(
                mp_vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(fp)), num_faces=1)
            )
        if pp.exists():
            pose_lm = mp_vision.PoseLandmarker.create_from_options(
                mp_vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(pp)), num_poses=1)
            )
        if hp.exists():
            hand_lm = mp_vision.HandLandmarker.create_from_options(
                mp_vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(hp)), num_hands=1)
            )

    if YOLO_AVAILABLE and not cfg.no_vision and cam_mode != "mock":
        yp = resolve_yolo_path(cfg.yolo_path)
        if yp is not None:
            try:
                yolo = YOLO(str(yp))
                print(f"[INFO] YOLO 로드 완료: {yp.name}")
            except Exception as e:
                print(f"[WARN] YOLO 로드 실패: {e}")

    print(
        f"[READY] cam={cam_mode} | flip={cfg.flip} | llm={gemma.active_backend}:{gemma.active_model} | "
        f"MP(F/P/H)={face_lm is not None}/{pose_lm is not None}/{hand_lm is not None} | YOLO={yolo is not None}"
    )

    stop_flag = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop_flag.set())
    signal.signal(signal.SIGTERM, lambda *_: stop_flag.set())

    gui_ok = CV2_AVAILABLE and (not cfg.no_gui) and (bool(os.environ.get("DISPLAY")) or not sys.platform.startswith("linux"))
    if cfg.no_vision or cam_mode == "mock":
        print("[INFO] 카메라 비활성 모드입니다. Enter=퀴즈 테스트, r=휴식 토글, q=종료")
        try:
            while not stop_flag.is_set():
                try:
                    cmd = input("> ").strip().lower()
                except EOFError:
                    break
                if cmd == "q":
                    break
                if cmd == "r":
                    st = engine.toggle_rest_mode(time.monotonic())
                    print(f"[STATE] {st}")
                else:
                    orch.submit(CopilotEvent("MANUAL_QUIZ", "수동 퀴즈 테스트", 80.0, {"manual": True}))
        finally:
            orch.stop()
            print(f"[SESSION SUMMARY] {orch.stats}")
        return 0

    frame_idx = 0
    t_fps = time.monotonic()
    fps_cnt = 0
    fps_val = 0.0
    show_help = True
    last_yolo: Tuple[bool, bool, List[Tuple[int, int, int, int, str, float]]] = (False, False, [])

    try:
        while not stop_flag.is_set():
            ok, frame = cap.read() if cap is not None else (False, None)
            if not ok or frame is None:
                print("[CAM] 프레임 읽기 실패")
                break
            now = time.monotonic()
            frame_idx += 1
            fps_cnt += 1
            if (now - t_fps) >= 0.5:
                fps_val = fps_cnt / (now - t_fps)
                fps_cnt = 0
                t_fps = now

            frame = apply_flip(frame, cfg.flip)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) if MEDIAPIPE_AVAILABLE else None

            face_found = False
            ear = mar = 0.0
            if face_lm is not None and mp_img is not None:
                fr = face_lm.detect(mp_img)
                if fr.face_landmarks:
                    pts = [(lm.x * w, lm.y * h) for lm in fr.face_landmarks[0]]
                    ear = 0.5 * (compute_ear([pts[i] for i in LEFT_EYE_IDX]) + compute_ear([pts[i] for i in RIGHT_EYE_IDX]))
                    mar = compute_mar([(pts[a], pts[b]) for a, b in MOUTH_VERT_PAIRS], pts[MOUTH_LEFT], pts[MOUTH_RIGHT])
                    face_found = True

            pose_found = False
            tilt_deg = slouch_ratio = 0.0
            if pose_lm is not None and mp_img is not None and (frame_idx % 2 == 1):
                pr = pose_lm.detect(mp_img)
                if pr.pose_landmarks:
                    pl = pr.pose_landmarks[0]
                    tilt_deg, slouch_ratio = compute_upper_body_metrics(
                        (pl[POSE_NOSE].x * w, pl[POSE_NOSE].y * h),
                        (pl[POSE_L_SHOULDER].x * w, pl[POSE_L_SHOULDER].y * h),
                        (pl[POSE_R_SHOULDER].x * w, pl[POSE_R_SHOULDER].y * h),
                    )
                    pose_found = True

            if hand_lm is not None and mp_img is not None:
                hr = hand_lm.detect(mp_img)
                if hr.hand_landmarks:
                    hl = [(lm.x, lm.y, lm.z) for lm in hr.hand_landmarks[0]]
                    fc = count_fingers_hand2(hl)
                    px = (hl[0][0] + hl[9][0]) * 0.5
                    g_ev = gestures.update(fc, px, now)
                    if g_ev == "FIST_HOLD":
                        st = engine.toggle_rest_mode(now)
                        if st == "REST_MODE":
                            orch.stats["rest_entries"] += 1
                            orch.set_hud("휴식 모드", "휴식 모드로 전환합니다.")
                            threading.Thread(target=audio.speak, args=("휴식 모드로 전환합니다.", threading.Event()), daemon=True).start()
                        else:
                            orch.set_hud("모니터링 중", "감시를 재개합니다.")
                            threading.Thread(target=audio.speak, args=("감시를 재개합니다.", threading.Event()), daemon=True).start()
                    elif g_ev in ("PALM_HOLD", "PALM_SWIPE"):
                        orch.cancel_by_gesture()

            if yolo is not None and (frame_idx % cfg.yolo_every == 1):
                ph = cp = False
                boxes: List[Tuple[int, int, int, int, str, float]] = []
                res = yolo.predict(frame, imgsz=cfg.yolo_imgsz, conf=cfg.yolo_conf, verbose=False)
                if res:
                    r0 = res[0]
                    for b in r0.boxes:
                        cid = int(b.cls[0].item())
                        sc = float(b.conf[0].item())
                        lb = str(r0.names.get(cid, cid)).lower()
                        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                        boxes.append((x1, y1, x2, y2, lb, sc))
                        if "phone" in lb or "cell" in lb:
                            ph = True
                        if lb in ("cup", "bottle"):
                            cp = True
                last_yolo = (ph, cp, boxes)
            phone_det, cup_det, boxes = last_yolo

            ev = engine.update(FrameMetrics(now, face_found, ear, mar, pose_found, tilt_deg, slouch_ratio, phone_det, cup_det))
            if ev is not None:
                orch.submit(ev)

            if gui_ok:
                st, sc, s_ear, s_mar, yawns, rest_until = engine.get_snapshot()
                for x1, y1, x2, y2, lb, conf_v in boxes:
                    col = (0, 60, 255) if ("phone" in lb or "cell" in lb) else (80, 200, 120)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(frame, f"{lb} {conf_v:.2f}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

                bar_col = {"NORMAL": (45, 130, 55), "WARNING": (0, 165, 240), "ALERT_QUIZ": (40, 40, 215), "REST_MODE": (180, 110, 40)}.get(st, (60, 60, 60))
                ov = frame.copy()
                cv2.rectangle(ov, (0, 0), (w, 44), bar_col, -1)
                cv2.rectangle(ov, (0, h - 58), (w, h), (18, 22, 28), -1)
                frame = cv2.addWeighted(ov, 0.72, frame, 0.28, 0)
                st_ko = "휴식 모드" if st == "REST_MODE" else {"NORMAL": "정상", "WARNING": "주의", "ALERT_QUIZ": "졸음 위험"}.get(st, st)
                phase, sub = orch.get_hud()
                items = [
                    (f"상태: {st_ko} | 위험도: {sc:.0f}/100 | FPS: {fps_val:.1f}", 10, 8, 16, (255, 255, 255)),
                    (f"EAR {s_ear:.2f} | MAR {s_mar:.2f} | 하품 {yawns}회 | {cam_mode}", 10, h - 52, 13, (210, 225, 240)),
                    (f"[{phase}] {sub[:52]}", 10, h - 30, 14, (255, 245, 190)),
                ]
                if show_help:
                    items.append(("[q]종료 [t]퀴즈 [w]경고 [r]휴식 [c]재보정 | 제스처: 손바닥유지/스와이프, 주먹유지", 10, 50, 12, (230, 230, 230)))
                frame = hud.draw(frame, items)
                cv2.imshow("Drowsy Driving Copilot", frame)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                elif k == ord("t"):
                    orch.submit(CopilotEvent("MANUAL_QUIZ", "수동 퀴즈 테스트", round(sc, 1), {"manual": True}))
                elif k == ord("w"):
                    orch.submit(CopilotEvent("WARNING", "수동 경고 테스트", round(sc, 1), {"manual": True}))
                elif k == ord("r"):
                    ns = engine.toggle_rest_mode(now)
                    orch.set_hud("휴식 모드" if ns == "REST_MODE" else "모니터링 중", f"키보드 r -> {ns}")
                elif k == ord("c"):
                    engine.reset_calibration()
                    orch.set_hud("재보정", "정자세로 전방을 봐주세요.")
                elif k == ord("h"):
                    show_help = not show_help
    finally:
        orch.stop()
        for det in (face_lm, pose_lm, hand_lm):
            if det is not None:
                try:
                    det.close()
                except Exception:
                    pass
        if cap is not None:
            cap.release()
        if gui_ok:
            cv2.destroyAllWindows()
        print(f"[SESSION SUMMARY] {orch.stats}")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> Config:
    p = argparse.ArgumentParser(description="Jetson Orin 8GB 졸음·부주의 감지 멀티모달 코파일럿")
    p.add_argument("--check", action="store_true")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--audio-test", action="store_true")
    p.add_argument("--backend", choices=("ollama", "hf", "mock"), default="ollama")
    p.add_argument("--ollama-model", default="gemma3:4b")
    p.add_argument("--num-ctx", type=int, default=1024)
    p.add_argument("--keep-alive", default="5m")
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--text-io", action="store_true")
    p.add_argument("--demo-fast", action="store_true")
    p.add_argument("--camera", default="csi")
    p.add_argument("--flip", choices=("0", "1", "-1", "none"), default="0")
    p.add_argument("--mic-device", default=DEFAULT_MIC_DEVICE)
    p.add_argument("--record-seconds", type=int, default=DEFAULT_RECORD_SECONDS)
    p.add_argument("--stt-delay", type=float, default=DEFAULT_STT_PRE_DELAY_SEC)
    p.add_argument("--yolo", default=None)
    p.add_argument("--yolo-imgsz", type=int, default=320)
    p.add_argument("--no-gui", action="store_true")
    args = p.parse_args(argv)
    return Config(
        backend=args.backend,
        ollama_model=args.ollama_model,
        num_ctx=args.num_ctx,
        keep_alive=args.keep_alive,
        no_vision=args.no_vision,
        text_io=args.text_io,
        demo_fast=args.demo_fast,
        camera=args.camera,
        flip=args.flip,
        mic_device=args.mic_device,
        record_seconds=args.record_seconds,
        stt_delay=args.stt_delay,
        yolo_path=args.yolo,
        yolo_imgsz=args.yolo_imgsz,
        no_gui=args.no_gui,
    ), args


def main(argv: Optional[List[str]] = None) -> int:
    cfg, args = parse_args(argv)
    if args.selftest:
        return run_selftest()
    if args.check:
        return run_check(cfg)
    if args.audio_test:
        return run_audio_test(cfg)
    return run_app(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
