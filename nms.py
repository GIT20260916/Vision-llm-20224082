# TODO: NMS 함수 정의
# TODO: np.sort() 함수를 사용하면 1차원 배열을 정렬
# TODO: np.argsort() 함수를 사용하면 1차원 배열의 정렬된 인덱스를 반환

def apply_nms(boxes, scores, iou_threshold=0.5):
    """
    NMS 적용

    Parameters
    ----------
    boxes : list
        Bounding Box 목록
        각 박스는 (x1, y1, x2, y2) 형식

    scores : list
        각 Bounding Box의 Confidence Score

    iou_threshold : float
        중복 Bounding Box를 제거할 IoU 기준값

    Returns
    -------
    nms_boxes : list
        NMS 적용 후 유지된 Bounding Box 목록

    nms_scores : list
        NMS 적용 후 유지된 Bounding Box의 Confidence Score 목록
    """
    nms_boxes = []
    nms_scores = []

    order = np.argsort(scores)[::-1]

    while len(order) > 0:
        best_idx = order[0]
        best_box = boxes[best_idx]

        nms_boxes.append(best_box)
        nms_scores.append(scores[best_idx])

        ax1, ay1, ax2, ay2 = best_box
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)

        remaining_order = []
        for idx in order[1:]:
            bx1, by1, bx2, by2 = boxes[idx]

            inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
            inter_h = max(0, min(ay2, by2) - max(ay1, by1))
            inter_area = inter_w * inter_h

            area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
            union_area = area_a + area_b - inter_area
            iou = inter_area / union_area if union_area > 0 else 0.0

            if iou <= iou_threshold:
                remaining_order.append(idx)

        order = remaining_order

    return nms_boxes, nms_scores