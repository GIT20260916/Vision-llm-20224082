import cv2
import numpy as np
import matplotlib.pyplot as plt

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No Signal")
    exit()

lower_orange_lab = np.array([20, 140, 140])
upper_orange_lab = np.array([255,255,2555])

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))

while True:
    ret, frame = cap.read()
    if not ret:
        break
    blurred = cv2.GaussianBlur(frame, (5,5),0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    mask_lab = cv2.inRange(lab, lower_orange_lab, upper_orange_lab)

    ball_mask_opend2 = cv2.morphologyEx(mask_lab, cv2.MORPH_OPEN, kernel, iterations=2)

# TODO: 최종 binary mask
final_ball_mask = ball_mask_opened2

contours,_=cv2.findContours(
    final_ball_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPBOX_SIMPLE
)

# Contour 및 무게중심 기준 원을 그릴 원본 이미지 copy
final_img_enhanced = frame.copy()

if len(contours) > 0:
    # 가장 큰 contour
    largest_contour = max(contours, key=cv2.contourArea)

    # 가장 큰 contour만 채운 binary mask 생성
    largest_mask = np.zeros_like(final_ball_mask)
    cv2.drawContours(
        largest_mask,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    # 가장 큰 contour만 채운 binary mask를 반투명 빨간색으로 overlay
    mask_color = np.zeros_like(final_img_enhanced)
    mask_color[:, :, 2] = largest_mask
    alpha = 0.15
    final_img_enhanced = cv2.addWeighted(final_img_enhanced, 1.0, mask_color, alpha, 0)

    # Contour 그리기 (빨간색 외곽선)
    cv2.drawContours(final_img_enhanced, [largest_contour], -1, (0,0,255), 2)

    # 최소 외접원 중심 및 반지름
    (x, y), radius = cv2.minEnclosingCircle(largest_contour)
    center_circle = (int(x), int(y))
    radius = int(radius)

    # Moments를 통해 무게중심 (Centroid) 산출
    M = cv2.moments(largest_contour)

    if M["m00"] != 0:
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
    else:
        cX, cY = center_circle

    centroid = (cX, cY)

cv2.circle(final_img_enhanced, centroid, radius, (0,255,255), 3)
cv2.circle(final_img_enhanced, centroid, 5, (0,255,255), -1)

cv2.imshow("Object Detection", final_img_enhanced)
cv2.imshow("MASK", final_ball_mask)

if cv2.waitkey(1) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllwindows()
  