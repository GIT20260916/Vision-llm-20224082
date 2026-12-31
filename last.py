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
            if self.state ==
