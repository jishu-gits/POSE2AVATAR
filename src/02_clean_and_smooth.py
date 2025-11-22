import os
import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ===========================================================
# CONFIG
# ===========================================================
INPUT_DIR = "data/keypoints_json"
OUTPUT_NPY = "data/keypoints_json/poses_clean.npy"
OUTPUT_CSV = "data/keypoints_csv/poses_clean.csv"

NUM_LANDMARKS = 33
LM_NAMES = [
    'NOSE','LEFT_EYE_INNER','LEFT_EYE','LEFT_EYE_OUTER',
    'RIGHT_EYE_INNER','RIGHT_EYE','RIGHT_EYE_OUTER',
    'LEFT_EAR','RIGHT_EAR',
    'MOUTH_LEFT','MOUTH_RIGHT',
    'LEFT_SHOULDER','RIGHT_SHOULDER',
    'LEFT_ELBOW','RIGHT_ELBOW',
    'LEFT_WRIST','RIGHT_WRIST',
    'LEFT_PINKY','RIGHT_PINKY',
    'LEFT_INDEX','RIGHT_INDEX',
    'LEFT_THUMB','RIGHT_THUMB',
    'LEFT_HIP','RIGHT_HIP',
    'LEFT_KNEE','RIGHT_KNEE',
    'LEFT_ANKLE','RIGHT_ANKLE',
    'LEFT_HEEL','RIGHT_HEEL',
    'LEFT_FOOT_INDEX','RIGHT_FOOT_INDEX'
]

LM_TO_IDX = {name:i for i,name in enumerate(LM_NAMES)}

HIP_L = LM_TO_IDX["LEFT_HIP"]
HIP_R = LM_TO_IDX["RIGHT_HIP"]
SH_L = LM_TO_IDX["LEFT_SHOULDER"]
SH_R = LM_TO_IDX["RIGHT_SHOULDER"]

# ===========================================================
# LOADING JSON
# ===========================================================
def load_frames():
    files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith(".json")])
    if not files:
        raise RuntimeError("No JSON frames found.")

    poses = []
    vis = []

    for fname in files:
        path = os.path.join(INPUT_DIR, fname)
        obj = json.load(open(path, "r"))

        frame_xyz = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
        frame_vis = np.zeros(NUM_LANDMARKS, dtype=np.float32)

        for i, lm in enumerate(LM_NAMES):
            d = obj["landmarks"][lm]
            frame_xyz[i] = [d["x"], d["y"], d["z"]]
            frame_vis[i] = d["visibility"]

        poses.append(frame_xyz)
        vis.append(frame_vis)

    poses = np.array(poses)         # (N,33,3)
    vis = np.array(vis)             # (N,33)
    return poses, vis

# ===========================================================
# REMOVE BAD FRAMES
# ===========================================================
def remove_bad_frames(poses, vis):
    good = []
    for i in range(len(poses)):
        hip_dist = np.linalg.norm(poses[i, HIP_L] - poses[i, HIP_R])
        sh_dist  = np.linalg.norm(poses[i, SH_L] - poses[i, SH_R])

        if hip_dist < 0.05 or hip_dist > 0.40:     # unrealistic
            continue
        if sh_dist < 0.05 or sh_dist > 0.40:
            continue

        good.append(i)

    poses = poses[good]
    vis = vis[good]
    return poses, vis

# ===========================================================
# ADAPTIVE SMOOTHING
# ===========================================================
def adaptive_smooth(poses, vis):
    N = len(poses)
    smoothed = poses.copy()

    # EASIER JOINT GROUPS
    ema_joints = [HIP_L, HIP_R, SH_L, SH_R]
    sg_joints  = [LM_TO_IDX["LEFT_WRIST"], LM_TO_IDX["RIGHT_WRIST"],
                  LM_TO_IDX["LEFT_ELBOW"], LM_TO_IDX["RIGHT_ELBOW"],
                  LM_TO_IDX["LEFT_ANKLE"], LM_TO_IDX["RIGHT_ANKLE"]]

    # --- EMA ---
    def ema(series, alpha=0.3):
        out = series.copy()
        for i in range(1, len(series)):
            out[i] = alpha*out[i] + (1-alpha)*out[i-1]
        return out

    # Apply EMA
    for j in ema_joints:
        for c in range(3):
            smoothed[:, j, c] = ema(poses[:, j, c])

    # --- Savitzky-Golay ---
    if N >= 5:
        for j in sg_joints:
            for c in range(3):
                smoothed[:, j, c] = savgol_filter(
                    smoothed[:, j, c], window_length=5, polyorder=2, mode="nearest"
                )

    return smoothed

# ===========================================================
# SCALE NORMALIZATION (SHOULDER WIDTH)
# ===========================================================
def normalize_scale(poses):
    normalized = poses.copy()

    for i in range(len(normalized)):
        sh_dist = np.linalg.norm(normalized[i, SH_L] - normalized[i, SH_R])
        if sh_dist < 1e-5:
            continue
        normalized[i] /= sh_dist

    return normalized

# ===========================================================
# ROOT STABILIZATION
# ===========================================================
def stabilize_root(poses):
    out = poses.copy()
    for i in range(len(out)):
        hip_center = (out[i, HIP_L] + out[i, HIP_R]) / 2
        out[i] -= hip_center  # Make pelvis origin
    return out

# ===========================================================
# SAVE CLEAN DATA
# ===========================================================
def save_outputs(poses):
    np.save(OUTPUT_NPY, poses)

    flat = poses.reshape(poses.shape[0], NUM_LANDMARKS * 3)
    columns = [f"{ln}_{c}" for ln in LM_NAMES for c in ["x","y","z"]]
    df = pd.DataFrame(flat, columns=columns)
    df.to_csv(OUTPUT_CSV, index=False)

# ===========================================================
# MAIN
# ===========================================================
if __name__ == "__main__":
    print("Loading...")
    poses, vis = load_frames()

    print("Removing unrealistic frames...")
    poses, vis = remove_bad_frames(poses, vis)

    print("Adaptive smoothing...")
    poses = adaptive_smooth(poses, vis)

    print("Scale normalization...")
    poses = normalize_scale(poses)

    print("Root stabilization...")
    poses = stabilize_root(poses)

    # Final NaN removal safeguard
    poses = np.nan_to_num(poses)

    print("Saving...")
    save_outputs(poses)

    print("Done.")
    print("Final shape:", poses.shape)
