from collections import deque
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 설정 ---
MODEL_PATH = "/home/user/vision-llm/src/models/MediaPipe/hand_landmarker.task"   # 터미널에서 찾은 .task 경로로 수정
CODE = ["3", "1", "5"]      # 정답 비밀번호 (1~5)
TIME_LIMIT = 15.0           # 제한시간 (초)
HOLD_SEC = 0.6              # 숫자 입력 확정용 유지 시간 (초)
UNDO_COOLDOWN = 1.0         # 스와이프 취소 쿨다운 (초)
SWIPE_WINDOW = 0.45         # 스와이프 판정 시간 창 (초)
SWIPE_DIST_RATIO = 0.18     # 화면 너비 대비 좌우 이동 비율
MAX_FAILS = 3               # 최대 실패 허용 횟수
LOCKOUT_SEC = 30.0          # 최대 실패 시 잠금 시간 (초)
UNLOCK_HOLD_SEC = 1.5       # UNLOCK 배너 유지 시간 (초)
WELCOME_HOLD_SEC = 2.5      # WELCOME 화면 유지 후 화면 끄기까지 시간 (초)
EXIT_ON_SCREEN_OFF = False  # True면 화면 꺼질 때 프로그램 자체 종료


def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    cosine = np.dot(vector1, vector2) / (magnitude1 * magnitude2)
    cosine = np.clip(cosine, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def is_fist(hand):
    """각도가 흔들려도 주먹(0)을 안정적으로 잡기 위한 거리 보조 판별"""
    wrist = hand[0]
    palm_size = np.hypot(hand[9].x - wrist.x, hand[9].y - wrist.y)
    if palm_size == 0:
        return False

    tips = (8, 12, 16, 20)
    dists = [np.hypot(hand[t].x - wrist.x, hand[t].y - wrist.y) / palm_size for t in tips]
    return all(d < 1.15 for d in dists)


def draw_hand_skeleton(img, hand_landmarks, conns, tips):
    h, w = img.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

    for conn in conns:
        try:
            p1, p2 = pts[conn.start], pts[conn.end]
        except AttributeError:
            p1, p2 = pts[conn[0]], pts[conn[1]]
        cv2.line(img, p1, p2, (0, 255, 0), 2)

    for idx, (x, y) in enumerate(pts):
        color = (0, 0, 255) if idx in tips else (255, 0, 0)
        radius = 6 if idx in tips else 4
        cv2.circle(img, (x, y), radius, color, -1)


base_option = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_option,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)
hand_detector = vision.HandLandmarker.create_from_options(options)

connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
finger_tips = (4, 8, 12, 16, 20)
finger_angle_points = (
    (1, 2, 3),    # 엄지
    (5, 6, 7),    # 검지
    (9, 10, 11),  # 중지
    (13, 14, 15), # 약지
    (17, 18, 19), # 소지
)

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-size-buffers=1 sync=false"
)
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

# --- 상태 변수 ---
entered = []
status = "RUNNING"          # RUNNING / UNLOCK / WELCOME / SCREEN_OFF / FAILED
start_t = time.time()
unlock_t = 0.0
welcome_t = 0.0
raw_state = None
raw_start_t = 0.0
last_confirmed = None
last_undo_t = 0.0
feedback_text = ""
feedback_until = 0.0

fail_count = 0
lockout_until = 0.0
palm_history = deque()      # (timestamp, x_norm)


def trigger_fail(now):
    global status, fail_count, lockout_until
    status = "FAILED"
    fail_count += 1
    if fail_count >= MAX_FAILS:
        lockout_until = now + LOCKOUT_SEC


def reset_game(now=None, force=False):
    global entered, status, start_t, unlock_t, welcome_t, raw_state, raw_start_t
    global last_confirmed, last_undo_t, feedback_text, feedback_until, fail_count

    if now is None:
        now = time.time()

    if not force and now < lockout_until:
        return False

    if now >= lockout_until and fail_count >= MAX_FAILS:
        fail_count = 0

    entered = []
    status = "RUNNING"
    start_t = now
    unlock_t = 0.0
    welcome_t = 0.0
    raw_state = None
    raw_start_t = 0.0
    last_confirmed = None
    last_undo_t = 0.0
    feedback_text = ""
    feedback_until = 0.0
    palm_history.clear()
    return True


def trigger_undo(now):
    global last_confirmed, last_undo_t, feedback_text, feedback_until
    if not entered or (now - last_undo_t) < UNDO_COOLDOWN:
        return False
    entered.pop()
    last_confirmed = None
    last_undo_t = now
    feedback_text = "UNDO! (SWIPE)"
    feedback_until = now + 0.7
    palm_history.clear()
    return True


def on_confirmed_gesture(g, now):
    global entered, status, unlock_t, last_confirmed, feedback_text, feedback_until
    if status != "RUNNING":
        return

    # 1~5만 비밀번호 입력 (주먹/0은 취소에서 제외)
    if g not in {"1", "2", "3", "4", "5"}:
        return
    if g == last_confirmed:
        return

    last_confirmed = g
    entered.append(g)
    feedback_text = f"INPUT: {g}"
    feedback_until = now + 0.5

    if len(entered) == len(CODE):
        if entered == CODE:
            status = "UNLOCK"
            unlock_t = now
            fail_count = 0
        else:
            trigger_fail(now)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()
    remaining = max(0.0, TIME_LIMIT - (now - start_t))

    if status == "RUNNING" and remaining <= 0.0:
        trigger_fail(now)
    elif status == "UNLOCK" and (now - unlock_t) >= UNLOCK_HOLD_SEC:
        status = "WELCOME"
        welcome_t = now
    elif status == "WELCOME" and (now - welcome_t) >= WELCOME_HOLD_SEC:
        if EXIT_ON_SCREEN_OFF:
            break
        status = "SCREEN_OFF"

    frame = cv2.flip(frame, 0)  # 원래 코드와 같은 상하 반전 (좌우 반전은 1)
    h, w = frame.shape[:2]

    detected = "NONE"
    hand_count = 0
    total_finger_count = 0
    hold_progress = 0.0
    swipe_ready = False

    if status == "RUNNING":
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = hand_detector.detect(mp_image)

        if result.hand_landmarks:
            hand_count = len(result.hand_landmarks)
            hand = result.hand_landmarks[0]
            draw_hand_skeleton(frame, hand, connections, finger_tips)

            angle_count = 0
            for i, (p1_idx, p2_idx, p3_idx) in enumerate(finger_angle_points):
                angle = calculate_angle(hand[p1_idx], hand[p2_idx], hand[p3_idx])
                th = 172 if i == 0 else 160
                if angle >= th:
                    angle_count += 1

            total_finger_count = 0 if is_fist(hand) else angle_count
            detected = "FIST" if total_finger_count == 0 else str(total_finger_count)

            # 손바닥 편 상태(4~5개)에서 옆으로 쓸어 넘기면 1칸 취소
            if total_finger_count >= 4:
                swipe_ready = True
                palm_x = hand[9].x  # 중지 뿌리 기준 손바닥 중심 x
                palm_history.append((now, palm_x))
                while palm_history and (now - palm_history[0][0]) > SWIPE_WINDOW:
                    palm_history.popleft()

                if len(palm_history) >= 2:
                    xs = [x for _, x in palm_history]
                    if (max(xs) - min(xs)) >= SWIPE_DIST_RATIO:
                        trigger_undo(now)
            else:
                palm_history.clear()
        else:
            palm_history.clear()

        # 스와이프 취소 중에는 숫자 홀드 입력 잠시 보류
        if swipe_ready:
            raw_state = None
            hold_progress = 0.0
        elif detected == "NONE":
            raw_state = None
            last_confirmed = None
            hold_progress = 0.0
        elif detected != raw_state:
            raw_state = detected
            raw_start_t = now
            hold_progress = 0.0
        else:
            elapsed_hold = now - raw_start_t
            hold_progress = min(1.0, elapsed_hold / HOLD_SEC)
            if elapsed_hold >= HOLD_SEC:
                on_confirmed_gesture(raw_state, now)

    # --- 화면 출력 ---
    if status == "FAILED":
        display = np.zeros((h, w, 3), dtype=np.uint8)
        lock_left = max(0.0, lockout_until - now)

        cv2.putText(display, "CAMERA OFF / LOCKED", (w // 2 - 260, h // 2 - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
        cv2.putText(display, f"FAILS: {fail_count}/{MAX_FAILS}", (w // 2 - 115, h // 2 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 180, 255), 2)

        if lock_left > 0:
            cv2.putText(display, f"COOLDOWN LOCK: {lock_left:4.1f}s", (w // 2 - 205, h // 2 + 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 100, 255), 2)
        else:
            cv2.putText(display, "Press 'r' to retry  |  'q' to quit", (w // 2 - 230, h // 2 + 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (200, 200, 200), 2)

    elif status == "WELCOME":
        left_sec = max(0.0, WELCOME_HOLD_SEC - (now - welcome_t))
        display = np.full((h, w, 3), (20, 45, 25), dtype=np.uint8)
        cv2.rectangle(display, (60, h // 2 - 130), (w - 60, h // 2 + 130), (0, 150, 60), 3)
        cv2.putText(display, "WELCOME!", (w // 2 - 190, h // 2 - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, (120, 255, 150), 5)
        cv2.putText(display, f"SCREEN OFF IN {left_sec:3.1f}s", (w // 2 - 185, h // 2 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 255, 220), 2)
        cv2.putText(display, "Press 'r' to reset  |  'q' to quit", (w // 2 - 220, h // 2 + 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 220, 180), 2)

    elif status == "SCREEN_OFF":
        display = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(display, "SCREEN OFF", (w // 2 - 155, h // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (90, 90, 90), 3)
        cv2.putText(display, "Press 'r' to restart  |  'q' to quit", (w // 2 - 235, h // 2 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (70, 70, 70), 2)

    else:
        display = frame
        cv2.rectangle(display, (0, 0), (w, 65), (30, 30, 30), -1)

        t_color = (0, 255, 0) if remaining > 5 else (0, 100, 255)
        cv2.putText(display, f"TIME: {remaining:4.1f}s", (20, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, t_color, 2)
        cv2.putText(display, f"Hands: {hand_count}  Fingers: {total_finger_count}", (235, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        cv2.putText(display, f"FAIL:{fail_count}/{MAX_FAILS}", (w - 375, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 180, 255), 2)
        cv2.putText(display, f"STATE: {detected}", (w - 205, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

        bar_x, bar_y, bar_w, bar_h = 20, 74, w - 40, 16
        cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
        fill_w = int(bar_w * hold_progress)
        bar_color = (0, 255, 0) if hold_progress >= 1.0 else (0, 215, 255)
        if fill_w > 0:
            cv2.rectangle(display, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
        cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (220, 220, 220), 1)

        slots = [entered[i] if i < len(entered) else "_" for i in range(len(CODE))]
        cv2.putText(display, f"CODE: [ {'  '.join(slots)} ]", (w // 2 - 170, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        if swipe_ready:
            cv2.putText(display, "PALM READY: SWIPE L/R TO UNDO", (25, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 200, 0), 2)
        elif status == "UNLOCK":
            cv2.rectangle(display, (w // 2 - 220, h // 2 - 65), (w // 2 + 220, h // 2 + 65), (0, 160, 0), -1)
            cv2.putText(display, "UNLOCK", (w // 2 - 135, h // 2 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
        elif now < feedback_until:
            cv2.putText(display, feedback_text, (25, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    cv2.imshow("MediaPipe Hand Detection", display)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        if not reset_game(now):
            feedback_text = "LOCKED! WAIT COOLDOWN"
            feedback_until = now + 0.8

cap.release()
cv2.destroyAllWindows()
