import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/pose_landmarker_full.task")  # 모델 경로 지정하는 옵션
options = vision.PoseLandmarkerOptions(base_options=base_option, num_poses=1)                        # 모델 경로와 최대 인원 수 지정
pose_detector = vision.PoseLandmarker.create_from_options(options)                                   # 해당 옵션으로 신체 검출하는 객체 생성
connections = vision.PoseLandmarksConnections.POSE_LANDMARKS                                         # 각 landmark를 잇는 연결선 정보

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame = cv2.flip(frame, 0)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = pose_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if result.pose_landmarks:
        h, w = frame.shape[:2]

        for pose in result.pose_landmarks:
            points = [(int(p.x * w), int(p.y * h)) for p in pose]

            for c in connections:
                cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)

            for point in points:
                cv2.circle(frame, point, 5, (255, 0, 0), -1)

    detected_count = len(result.pose_landmarks) if result.pose_landmarks else 0

    cv2.putText(frame, f"Persons: {detected_count}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("MediaPipe Pose Detection", frame)

pose_detector.close()
cap.release()
cv2.destroyAllWindows()