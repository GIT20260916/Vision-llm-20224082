import time
import cv2
import numpy as np
import mediapipe as mp

# --- 설정 ---
CODE = ["3", "1", "5"]      # 정답 비밀번호 (1~5)
TIME_LIMIT = 15.0           # 제한시간 (초)
HOLD_SEC = 0.6              # 오인식 방지용 유지 시간 (초)
UNDO_COOLDOWN = 1.0         # 주먹 취소 쿨다운 (초)

# --- MediaPipe 초기화 ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# --- 상태 변수 ---
entered = []
status = "RUNNING"          # RUNNING / UNLOCK / FAILED
start_t = time.time()
raw_state = None
raw_start_t = 0.0
confirmed = None
last_confirmed = None
last_undo_t = 0.0
feedback_text = ""
feedback_until = 0.0


def reset_game():
    global entered, status, start_t, raw_state, raw_start_t
    global confirmed, last_confirmed, last_undo_t, feedback_text, feedback_until
    entered = []
    status = "RUNNING"
    start_t = time.time()
    raw_state = None
    raw_start_t = 0.0
    confirmed = None
    last_confirmed = None
    last_undo_t = 0.0
    feedback_text = ""
    feedback_until = 0.0


def classify_gesture(hand_landmarks, handedness_label):
    """21개 랜드마크로 FIST(0) 또는 1~5 손가락 개수 판별"""
    lm = hand_landmarks.landmark
    count = 0

    # 엄지 판별 (좌우 손 구분)
    if handedness_label == "Right":
        if lm[4].x < lm[3].x:
            count += 1
    else:
        if lm[4].x > lm[3].x:
            count += 1

    # 나머지 4개 손가락 (검지~소지)
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    for tip, pip in zip(tips, pips):
        if lm[tip].y < lm[pip].y:
            count += 1

    return "FIST" if count == 0 else str(count)


def on_confirmed_gesture(g, now):
    global entered, status, last_confirmed, last_undo_t, feedback_text, feedback_until
    if status != "RUNNING":
        return

    # 1. 주먹: 직전 1칸 취소
    if g == "FIST":
        if now - last_undo_t >= UNDO_COOLDOWN and entered:
            entered.pop()
            last_confirmed = None
            last_undo_t = now
            feedback_text = "UNDO!"
            feedback_until = now + 0.6
        return

    # 2. 1~5만 비밀번호 입력으로 처리
    if g not in {"1", "2", "3", "4", "5"}:
        return
    if g == last_confirmed:
        return  # 같은 손가락 유지로 중복 입력되는 것 방지

    last_confirmed = g
    entered.append(g)
    feedback_text = f"INPUT: {g}"
    feedback_until = now + 0.5

    # 3. 3개 다 모였을 때만 최종 판정
    if len(entered) == len(CODE):
        status = "UNLOCK" if entered == CODE else "FAILED"


def main():
    global status, raw_state, raw_start_t, confirmed

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        now = time.time()
        remaining = max(0.0, TIME_LIMIT - (now - start_t))

        # 시간 초과 체크
        if status == "RUNNING" and remaining <= 0.0:
            status = "FAILED"

        # 실행 중일 때만 손가락 인식 수행
        detected = "NONE"
        if status == "RUNNING":
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks and result.multi_handedness:
                hand_lm = result.multi_hand_landmarks[0]
                label = result.multi_handedness[0].classification[0].label
                mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
                detected = classify_gesture(hand_lm, label)

            # 홀드(유지) 판별
            if detected == "NONE":
                raw_state = None
                confirmed = None
            elif detected != raw_state:
                raw_state = detected
                raw_start_t = now
            elif now - raw_start_t >= HOLD_SEC:
                confirmed = raw_state
                on_confirmed_gesture(confirmed, now)

        # --- 화면 출력 ---
        h, w = frame.shape[:2]

        if status == "FAILED":
            # 실패/시간초과: 카메라 화면 꺼짐(블랙아웃)
            display = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(display, "CAMERA OFF / LOCKED", (90, h // 2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.putText(display, "Press 'r' to retry  |  'q' to quit", (130, h // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        else:
            display = frame
            # 상단 바
            cv2.rectangle(display, (0, 0), (w, 60), (30, 30, 30), -1)
            timer_color = (0, 255, 0) if remaining > 5 else (0, 100, 255)
            cv2.putText(display, f"TIME: {remaining:4.1f}s", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, timer_color, 2)
            cv2.putText(display, f"HAND: {detected}", (w - 200, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # 하단 비밀번호 슬롯
            slots = [entered[i] if i < len(entered) else "_" for i in range(len(CODE))]
            cv2.putText(display, f"CODE: [ {'  '.join(slots)} ]", (160, h - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

            # UNLOCK 배너
            if status == "UNLOCK":
                cv2.rectangle(display, (80, h // 2 - 55), (w - 80, h // 2 + 55), (0, 160, 0), -1)
                cv2.putText(display, "UNLOCK", (200, h // 2 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
            elif now < feedback_until:
                cv2.putText(display, feedback_text, (20, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        cv2.imshow("Finger Lock", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            reset_game()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()