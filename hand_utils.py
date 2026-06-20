import cv2
import numpy as np


HANDS_AVAILABLE = True


def _skin_mask(frame):
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 3000:
        return None

    return contour


def _is_thumbs_up_contour(contour):
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3 or len(contour) < 4:
        return False

    defects = cv2.convexityDefects(contour, hull)
    defect_count = 0

    if defects is not None:
        for i in range(defects.shape[0]):
            start_index, end_index, far_index, depth = defects[i, 0]
            start = contour[start_index][0]
            end = contour[end_index][0]
            far = contour[far_index][0]

            a = float(np.linalg.norm(end - start))
            b = float(np.linalg.norm(far - start))
            c = float(np.linalg.norm(end - far))
            if b == 0.0 or c == 0.0:
                continue

            angle = np.degrees(np.arccos(np.clip((b * b + c * c - a * a) / (2 * b * c), -1.0, 1.0)))
            if angle < 90.0 and depth > 1000:
                defect_count += 1

    x, y, w, h = cv2.boundingRect(contour)
    contour_area = float(cv2.contourArea(contour))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = contour_area / hull_area if hull_area else 0.0
    aspect_ratio = h / float(w or 1)
    topmost = contour[:, :, 1].min()
    center_y = y + (h * 0.45)

    return defect_count <= 1 and solidity > 0.80 and aspect_ratio > 0.75 and topmost < center_y


def detect_hand_status(frame):
    height = frame.shape[0]
    width = frame.shape[1]
    roi_start = int(height * 0.5)
    roi = frame[roi_start:height, 0:width]

    if roi.size == 0:
        return False, False

    mask = _skin_mask(roi)
    contour = _largest_contour(mask)

    if contour is None:
        return False, False

    frame_area = float(roi.shape[0] * roi.shape[1])
    hand_area = float(cv2.contourArea(contour))
    if hand_area / frame_area < 0.01:
        return False, False

    return True, _is_thumbs_up_contour(contour)


def detect_hand(frame):
    hand_present, _ = detect_hand_status(frame)
    return hand_present