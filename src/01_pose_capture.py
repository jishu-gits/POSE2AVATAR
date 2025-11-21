import cv2
import mediapipe as mp
import os
import json
import csv
import numpy as np
from datetime import datetime

# --- Paths & Configuration ---
VIDEO_SOURCE = 0  # Change this to filename or device index as needed
DATA_DIR_JSON = "data/keypoints_json"
DATA_DIR_CSV = "data/keypoints_csv"
CSV_FILENAME = "poses_raw.csv"
FPS = 30

# --- Directory Preparation ---
os.makedirs(DATA_DIR_JSON, exist_ok=True)
os.makedirs(DATA_DIR_CSV, exist_ok=True)

csv_path = os.path.join(DATA_DIR_CSV, CSV_FILENAME)

# --- MediaPipe Setup ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

landmark_names = [lm.name for lm in mp_pose.PoseLandmark]
num_landmarks = len(landmark_names)

# --- CSV Header Setup ---
def csv_header():
    header = []
    for name in landmark_names:
        header += [f'{name}_x', f'{name}_y', f'{name}_z', f'{name}_visibility']
    for name in landmark_names:
        header += [f'{name}_world_x', f'{name}_world_y', f'{name}_world_z']
    header += ['frame_idx', 'timestamp']
    return header

csv_file_exists = os.path.isfile(csv_path)
csv_file = open(csv_path, 'a', newline='', encoding='utf-8')
csv_writer = csv.writer(csv_file)
if not csv_file_exists:
    csv_writer.writerow(csv_header())

# --- Video Capture ---
cap = cv2.VideoCapture(VIDEO_SOURCE)
cap.set(cv2.CAP_PROP_FPS, FPS)

frame_idx = 0
captured_frames = 0

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        timestamp = datetime.now().isoformat()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        data_row = []
        frame_landmarks = {}

        # Save 2D landmarks (via mp_pose.PoseLandmark order)
        if results.pose_landmarks:
            for i, lm_name in enumerate(landmark_names):
                try:
                    lm = results.pose_landmarks.landmark[i]
                    values = [lm.x, lm.y, lm.z, lm.visibility]
                except Exception:
                    values = [np.nan, np.nan, np.nan, np.nan]
                data_row.extend(values)
                frame_landmarks[lm_name] = {
                    'x': values[0],
                    'y': values[1],
                    'z': values[2],
                    'visibility': values[3]
                }
        else:
            for lm_name in landmark_names:
                values = [np.nan, np.nan, np.nan, np.nan]
                data_row.extend(values)
                frame_landmarks[lm_name] = {
                    'x': np.nan,
                    'y': np.nan,
                    'z': np.nan,
                    'visibility': np.nan
                }

        # Save normalized 3D world landmarks
        world_landmarks_json = {}
        if results.pose_world_landmarks:
            for i, lm_name in enumerate(landmark_names):
                try:
                    lm = results.pose_world_landmarks.landmark[i]
                    values = [lm.x, lm.y, lm.z]
                except Exception:
                    values = [np.nan, np.nan, np.nan]
                data_row.extend(values)
                world_landmarks_json[lm_name] = {
                    'world_x': values[0],
                    'world_y': values[1],
                    'world_z': values[2]
                }
        else:
            for lm_name in landmark_names:
                values = [np.nan, np.nan, np.nan]
                data_row.extend(values)
                world_landmarks_json[lm_name] = {
                    'world_x': np.nan,
                    'world_y': np.nan,
                    'world_z': np.nan
                }

        data_row.extend([frame_idx, timestamp])
        # Write JSON
        json_data = {
            "frame_idx": frame_idx,
            "timestamp": timestamp,
            "landmarks": frame_landmarks,
            "world_landmarks": world_landmarks_json
        }
        json_file = os.path.join(DATA_DIR_JSON, f"frame_{frame_idx:06d}.json")
        with open(json_file, 'w', encoding='utf-8') as f_json:
            json.dump(json_data, f_json, ensure_ascii=False, indent=2)

        # Write CSV
        csv_writer.writerow(data_row)

        captured_frames += 1
        frame_idx += 1

        # Optional: show FPS limit
        cv2.waitKey(int(1000 / FPS))
        # Optional: show video stream
        # cv2.imshow('Pose Capture', frame)
        # if cv2.waitKey(1) & 0xFF == 27:
        #     break

finally:
    cap.release()
    csv_file.close()
    # cv2.destroyAllWindows()
    print(f"Total frames captured: {captured_frames}")

