import cv2
import os
import numpy as np
from collections import deque

# ── YOLOv8 for person detection ───────────────────────────────────────────────
# Install once with:  pip install ultralytics
from ultralytics import YOLO

# Ask user for video filename
video_name = input("Enter video filename (e.g. video1, video2): ").strip()

if not video_name.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
    video_name += ".mp4"

script_dir = os.path.dirname(os.path.abspath(__file__))
video_path = os.path.join(script_dir, "video files", video_name)

if not os.path.exists(video_path):
    print(f"Error: File '{video_path}' not found.")
    exit(1)

print(f"Loading video: {video_path}")

# ─────────────────────────────────────────
#  TUNABLE PARAMETERS
# ─────────────────────────────────────────

# YOLO person detection
YOLO_MODEL          = "yolov8n.pt"   # nano = fastest; use yolov8s.pt for better accuracy
YOLO_CONF           = 0.35           # confidence threshold (lower = more detections)
YOLO_IOU            = 0.45           # NMS IoU threshold inside YOLO

# Motion thresholds
PIXEL_DIFF_THRESH    = 25
MIN_CONTOUR_AREA     = 2500
MOTION_SUM_THRESHOLD = 4_000_000

# Optical-flow / acceleration
FLOW_MAG_MEAN_THRESH = 2.0
ACCEL_WINDOW         = 5
ACCEL_SPIKE_RATIO    = 1.6

# Direction entropy threshold
ENTROPY_THRESH       = 1.4

# Temporal smoothing
ALERT_FRAME_STREAK   = 5
STREAK_DECAY         = 2

# Multi-class score thresholds (out of 7)
SCORE_SUSPICIOUS     = 2
SCORE_VIOLENCE       = 4

# Person-count smoothing window (frames)
PEOPLE_SMOOTH_WINDOW = 15

# ─────────────────────────────────────────

def classify_violence(score, cond_motion, cond_people):
    """3-class classifier: Normal / Suspicious / Violence."""
    if not cond_people:
        return "Normal"
    if not cond_motion:
        return "Suspicious" if score >= SCORE_SUSPICIOUS else "Normal"
    if score >= SCORE_VIOLENCE:
        return "Violence"
    if score >= SCORE_SUSPICIOUS:
        return "Suspicious"
    return "Normal"


def detect_people_yolo(model, frame):
    """
    Run YOLOv8 on a frame and return:
      boxes      — list of (x, y, w, h) in pixel coords
      num_people — count of detected persons
    YOLO class 0 = person.
    """
    results = model(frame, classes=[0], conf=YOLO_CONF, iou=YOLO_IOU, verbose=False)
    boxes = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            boxes.append((x1, y1, x2 - x1, y2 - y1))   # convert to (x,y,w,h)
    return boxes, len(boxes)


# ── Load YOLO model (downloads yolov8n.pt automatically on first run) ─────────
print("Loading YOLO model...")
yolo_model = YOLO(YOLO_MODEL)
print("YOLO ready.")

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Could not open video file.")
    exit(1)

prev_gray        = None
flow_mag_history = deque(maxlen=ACCEL_WINDOW)
alert_streak     = 0
alert_level      = "Normal"
people_history   = deque(maxlen=PEOPLE_SMOOTH_WINDOW)

frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    frame = cv2.resize(frame, (640, 480))
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ── YOLO people detection ─────────────────────────────────────────────────
    boxes, num_people_raw = detect_people_yolo(yolo_model, frame)

    # Smooth person count over rolling window to reduce per-frame flicker
    people_history.append(num_people_raw)
    num_people_smooth = int(round(np.mean(people_history)))

    # Draw bounding boxes
    for (x, y, w, h) in boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # ── Motion + violence logic ───────────────────────────────────────────────
    score       = 0
    mean_mag    = 0.0
    accel_ratio = 0.0
    entropy     = 0.0
    motion_sum  = 0
    large_blobs = 0
    frame_label = "Normal"

    if prev_gray is not None:

        # 1. Frame-difference motion
        diff = cv2.absdiff(prev_gray, gray)
        _, thresh = cv2.threshold(diff, PIXEL_DIFF_THRESH, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        motion_sum  = int(thresh.sum())
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large_blobs = sum(1 for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA)

        # 2. Dense optical flow
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=13,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mean_mag  = float(np.mean(mag))
        flow_mag_history.append(mean_mag)

        # 3. Acceleration
        if len(flow_mag_history) == ACCEL_WINDOW:
            baseline    = np.mean(list(flow_mag_history)[:-1])
            accel_ratio = mean_mag / (baseline + 1e-5)

        # 4. Direction entropy
        angle_deg  = np.degrees(ang) % 360
        hist, _    = np.histogram(angle_deg, bins=8, range=(0, 360), weights=mag)
        hist_norm  = hist / (hist.sum() + 1e-5)
        entropy    = -np.sum(hist_norm * np.log(hist_norm + 1e-9))
        high_chaos = entropy > ENTROPY_THRESH

        # ── Hard gates ───────────────────────────────────────────────────────
        cond_motion = motion_sum > MOTION_SUM_THRESHOLD and large_blobs >= 2
        empty_scene = (num_people_smooth == 0 and motion_sum < 500_000)
        cond_people = not empty_scene

        # ── Soft score (0–7) ─────────────────────────────────────────────────
        score += 2 if mean_mag    > FLOW_MAG_MEAN_THRESH        else 0
        score += 1 if mean_mag    > FLOW_MAG_MEAN_THRESH * 2    else 0
        score += 1 if accel_ratio > ACCEL_SPIKE_RATIO           else 0
        score += 1 if high_chaos                                 else 0
        score += 1 if mean_mag    > 8.0                         else 0
        score += 1 if large_blobs >= 4                          else 0

        # ── 3-class per-frame label ───────────────────────────────────────────
        frame_label = classify_violence(score, cond_motion, cond_people)

        if frame_idx % 30 == 0:
            print(
                f"[{frame_idx:05d}] motion={motion_sum:>10,} blobs={large_blobs} "
                f"flow={mean_mag:.2f} accel={accel_ratio:.2f} entropy={entropy:.2f} "
                f"score={score}/7  people_raw={num_people_raw}  "
                f"people_avg={num_people_smooth}  label={frame_label}"
            )

    # ── Temporal smoothing ────────────────────────────────────────────────────
    label_level   = {"Normal": 0, "Suspicious": 1, "Violence": 2}
    current_level = label_level[frame_label]

    if current_level > 0:
        alert_streak += current_level      # Suspicious +1/frame, Violence +2/frame
    else:
        alert_streak = max(0, alert_streak - STREAK_DECAY)

    if alert_streak >= ALERT_FRAME_STREAK * 2:
        alert_level = "Violence"
    elif alert_streak >= ALERT_FRAME_STREAK:
        alert_level = "Suspicious"
    else:
        alert_level = "Normal"

    # ── Overlay ───────────────────────────────────────────────────────────────
    color_map = {
        "Normal":     (0, 200, 0),
        "Suspicious": (0, 165, 255),
        "Violence":   (0, 0, 255),
    }
    status_color = color_map[alert_level]

    cv2.putText(frame, alert_level, (20, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)
    cv2.putText(frame,
                f"People (avg {PEOPLE_SMOOTH_WINDOW}f): {num_people_smooth}  (raw: {num_people_raw})",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame,
                f"Flow:{mean_mag:.1f} Accel:{accel_ratio:.1f} Entr:{entropy:.1f} Score:{score}/7",
                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, f"Motion:{motion_sum:,}  Streak:{alert_streak}",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    prev_gray = gray

    cv2.imshow("Crowd Violence Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:   # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
