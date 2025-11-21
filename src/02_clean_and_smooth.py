import os
import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# --- Configuration ---
INPUT_DIR = "data/keypoints_json"
OUTPUT_NPY = "data/keypoints_json/poses_clean.npy"
OUTPUT_CSV = "data/keypoints_csv/poses_clean.csv"
NUM_LANDMARKS = 33
COORDS = ['x', 'y', 'z']

# --- Landmark indices by name for smoothing ---
# MediaPipe ordering: https://google.github.io/mediapipe/solutions/pose.html#pose-landmark-model-blazepose-ghum-3d
JOINTS_EMA = ['LEFT_HIP', 'RIGHT_HIP', 'LEFT_SHOULDER', 'RIGHT_SHOULDER', 'LEFT_UPPER_ARM', 'RIGHT_UPPER_ARM', 'LEFT_UPPER_LEG', 'RIGHT_UPPER_LEG', 'CHEST']
JOINTS_SAVGOL = ['LEFT_WRIST', 'RIGHT_WRIST', 'LEFT_ELBOW', 'RIGHT_ELBOW',
                 'LEFT_ANKLE', 'RIGHT_ANKLE']
JOINT_NAME_TO_IDX = {
    k: v for v, k in enumerate([
        'NOSE', 'LEFT_EYE_INNER','LEFT_EYE','LEFT_EYE_OUTER','RIGHT_EYE_INNER','RIGHT_EYE','RIGHT_EYE_OUTER',
        'LEFT_EAR','RIGHT_EAR','MOUTH_LEFT','MOUTH_RIGHT','LEFT_SHOULDER','RIGHT_SHOULDER','LEFT_ELBOW',
        'RIGHT_ELBOW','LEFT_WRIST','RIGHT_WRIST','LEFT_PINKY','RIGHT_PINKY','LEFT_INDEX','RIGHT_INDEX',
        'LEFT_THUMB','RIGHT_THUMB','LEFT_HIP','RIGHT_HIP','LEFT_KNEE','RIGHT_KNEE','LEFT_ANKLE',
        'RIGHT_ANKLE','LEFT_HEEL','RIGHT_HEEL','LEFT_FOOT_INDEX','RIGHT_FOOT_INDEX','CHEST'
    ])
}

# -- Helper Functions --
def list_json_files(directory):
    return sorted([os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.json')])

def interpolate_nans(arr):
    # Interpolates over NaNs per landmark and coordinate
    for l in range(arr.shape[1]):
        for c in range(arr.shape[2]):
            series = arr[:, l, c]
            nans = np.isnan(series)
            if nans.all():
                continue
            idx = np.arange(len(series))
            if nans[0]:
                # Forward-fill at start
                first_valid = np.where(~nans)[0][0]
                series[:first_valid] = series[first_valid]
            arr[:, l, c] = pd.Series(series).interpolate(method='linear', limit_direction='both').to_numpy()
    return arr

def exponential_moving_average(series, alpha=0.3):
    # Deterministic forward EMA (no NaN)
    ema = np.copy(series)
    for i in range(1, len(series)):
        ema[i] = alpha * ema[i] + (1 - alpha) * ema[i-1]
    return ema

def smooth_joints(arr):
    # Adaptive smoothing by joint
    arr_smoothed = arr.copy()
    # EMA smoothing
    for joint in JOINTS_EMA:
        if joint not in JOINT_NAME_TO_IDX: continue
        idx = JOINT_NAME_TO_IDX[joint]
        for c in range(3):
            arr_smoothed[:, idx, c] = exponential_moving_average(arr[:, idx, c])
    # Savitzky–Golay smoothing
    for joint in JOINTS_SAVGOL:
        if joint not in JOINT_NAME_TO_IDX: continue
        idx = JOINT_NAME_TO_IDX[joint]
        for c in range(3):
            # Only apply if frames >= window size
            if arr.shape[0] >= 5:
                arr_smoothed[:, idx, c] = savgol_filter(arr[:, idx, c], window_length=5, polyorder=2, mode='nearest')
    return arr_smoothed

def print_summary(arr):
    nan_count = np.isnan(arr).sum()
    print(f"Array shape: {arr.shape}")
    print(f"Total NaNs: {nan_count}")
    print(f"Min: {np.nanmin(arr)}, Max: {np.nanmax(arr)}")

# --- Main Processing ---
json_files = list_json_files(INPUT_DIR)
num_frames = len(json_files)
if num_frames == 0:
    raise RuntimeError(f"No JSON files found in {INPUT_DIR}")

data = np.full((num_frames, NUM_LANDMARKS, 3), np.nan, dtype=np.float32)

for i, f in enumerate(json_files):
    with open(f, 'r', encoding='utf-8') as file:
        obj = json.load(file)
        for idx in range(NUM_LANDMARKS):
            landmark_name = list(JOINT_NAME_TO_IDX.keys())[idx]
            coords = obj.get("landmarks", {}).get(landmark_name, None)
            if coords:
                for j, key in enumerate(COORDS):
                    v = coords.get(key, None)
                    if v is not None:
                        data[i, idx, j] = float(v)
                    else:
                        data[i, idx, j] = np.nan
            else:
                data[i, idx] = np.nan

# 1. Interpolate NaNs (after forward-fill on early missing)
data = interpolate_nans(data)

# 2. Smoothing by joint
data_cleaned = smooth_joints(data)

# 3. Output
np.save(OUTPUT_NPY, data_cleaned)
# Flat csv saving
frames, landmarks, coords = data_cleaned.shape
flat = data_cleaned.reshape(frames, landmarks * coords)
columns = [f"{ln}_{c}" for ln in list(JOINT_NAME_TO_IDX.keys()) for c in COORDS]
df = pd.DataFrame(flat, columns=columns)
df.to_csv(OUTPUT_CSV, index=False)

# 4. Print summary
print_summary(data_cleaned)
