import cv2
import mediapipe as mp
import os
import json
import csv
import numpy as np
from datetime import datetime

# =========================================================
# CONFIG
# =========================================================
VIDEO_SOURCE = 0  # Webcam
FPS = 30
WARMUP_FRAMES = 15  # First N frames ignored (model not stable)
VIS_THRESHOLD = 0.5  # Below this → unreliable joint
SMOOTH_FACTOR = 0.7  # Blend with previous frame if confidence low

DATA_DIR_JSON = "data/keypoints_json"
DATA_DIR_CSV = "data/keypoints_csv"
CSV_FILENAME = "poses_raw.csv"

# =========================================================
# PREPARE DIRECTORIES
# =========================================================
os.makedirs(DATA_DIR_JSON, exist_ok=True)
os.makedirs(DATA_DIR_CSV, exist_ok=True)

csv_path = os.path.join(DATA_DIR_CSV, CSV_FILENAME)
csv_file_exists = os.path.isfile(csv_path)
csv_file = open(csv_path, "a", newline="", encoding="utf-8")
csv_writer = csv.writer(csv_file)

# =========================================================
# MEDIAPIPE SETUP
# =========================================================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

POSE_LM = list(mp_pose.PoseLandmark)
LM_NAMES = [lm.name for lm in POSE_LM]
NUM_LM = len(LM_NAMES)  # 33

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =========================================================
# CSV HEADER
# =========================================================
def build_csv_header():
    header = []
    for name in LM_NAMES:
        header += [f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_visibility"]
    for name in LM_NAMES:
        header += [f"{name}_world_x", f"{name}_world_y", f"{name}_world_z"]
    header += ["frame_idx", "timestamp"]
    return header

if not csv_file_exists:
    csv_writer.writerow(build_csv_header())

# =========================================================
# UTILITY: Apply Confidence-Aware Stabilization
# =========================================================
def stabilize_landmarks(prev, curr, vis):
    """
    prev: (33,4) numpy array
    curr: (33,4) numpy array
    vis:  (33,) visibility array

    Returns stabilized version of curr.
    """
    if prev is None:
        return curr.copy()

    output = curr.copy()
    for i in range(NUM_LM):
        if np.isnan(curr[i]).any():  # Missing entire joint
            output[i] = prev[i]
            continue

        if vis[i] < VIS_THRESHOLD:
            # Blend with previous frame
            output[i] = SMOOTH_FACTOR * prev[i] + (1 - SMOOTH_FACTOR) * curr[i]

    return output

# =========================================================
# START VIDEO CAPTURE
# =========================================================
cap = cv2.VideoCapture(VIDEO_SOURCE)
cap.set(cv2.CAP_PROP_FPS, FPS)

frame_idx = 0
saved_frames = 0
prev_landmarks = None

print("Starting capture... Press ESC to stop.")

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        timestamp = datetime.now().isoformat()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        display = frame.copy()

        if result.pose_landmarks:
            mp_drawing.draw_landmarks(
                display, result.pose_landmarks, mp_pose.POSE_CONNECTIONS
            )
            cv2.putText(display, "Detected", (10,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        else:
            cv2.putText(display, "NO Detection", (10,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow("Pose2Avatar Capture", display)

        # ---------------------------------------------------
        # Process landmarks only if detection exists
        # ---------------------------------------------------
        if not result.pose_landmarks:
            frame_idx += 1
            continue

        raw = np.zeros((NUM_LM, 4), dtype=np.float32)
        vis = np.zeros(NUM_LM, dtype=np.float32)

        # Fill 2D landmarks
        for i in range(NUM_LM):
            lm = result.pose_landmarks.landmark[i]
            raw[i] = [lm.x, lm.y, lm.z, lm.visibility]
            vis[i] = lm.visibility

        # Skip warm-up frames
        if frame_idx < WARMUP_FRAMES:
            prev_landmarks = raw.copy()
            frame_idx += 1
            continue

        # Stabilize current frame
        stabilized = stabilize_landmarks(prev_landmarks, raw, vis)
        prev_landmarks = stabilized.copy()

        # ====================================================
        # SAVE TO JSON
        # ====================================================
        json_frame = {
            "frame_idx": frame_idx,
            "timestamp": timestamp,
            "landmarks": {},
            "world_landmarks": {}
        }

        # Landmarks 2D
        for i, name in enumerate(LM_NAMES):
            json_frame["landmarks"][name] = {
                "x": float(stabilized[i][0]),
                "y": float(stabilized[i][1]),
                "z": float(stabilized[i][2]),
                "visibility": float(stabilized[i][3])
            }

        # World landmarks (if available)
        if result.pose_world_landmarks:
            for i, name in enumerate(LM_NAMES):
                lm = result.pose_world_landmarks.landmark[i]
                json_frame["world_landmarks"][name] = {
                    "x": float(lm.x),
                    "y": float(lm.y),
                    "z": float(lm.z)
                }
        else:
            for name in LM_NAMES:
                json_frame["world_landmarks"][name] = {
                    "x": np.nan, "y": np.nan, "z": np.nan
                }

        # Save JSON
        out_json_path = os.path.join(
            DATA_DIR_JSON, f"frame_{frame_idx:06d}.json")
        with open(out_json_path, "w", encoding="utf-8") as jf:
            json.dump(json_frame, jf, indent=2)

        # ====================================================
        # SAVE TO CSV
        # ====================================================
        row = []
        for i in range(NUM_LM):
            row += list(stabilized[i])  # x,y,z,vis
        if result.pose_world_landmarks:
            for i in range(NUM_LM):
                lm = result.pose_world_landmarks.landmark[i]
                row += [lm.x, lm.y, lm.z]
        else:
            row += [np.nan] * (NUM_LM * 3)

        row += [frame_idx, timestamp]
        csv_writer.writerow(row)

        saved_frames += 1
        frame_idx += 1

        # ESC to quit
        if cv2.waitKey(int(1000 / FPS)) & 0xFF == 27:
            break

finally:
    cap.release()
    csv_file.close()
    cv2.destroyAllWindows()
    print(f"[DONE] Saved {saved_frames} frames.")
