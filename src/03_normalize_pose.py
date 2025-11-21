import numpy as np
import os

# --- Configuration ---
INPUT_NPY = "data/keypoints_json/poses_clean.npy"
OUTPUT_NPY = "data/keypoints_json/poses_normalized.npy"
NUM_LANDMARKS = 33

# MediaPipe landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24

def mp_to_blender_axes(arr):
    # Convert (x, y, z) -> (x, z, -y)
    arr_out = np.zeros_like(arr)
    arr_out[..., 0] = arr[..., 0]           # x stays
    arr_out[..., 1] = arr[..., 2]           # y' = z
    arr_out[..., 2] = -arr[..., 1]          # z' = -y
    return arr_out

def normalize_scale(arr, left_shoulder_idx=LEFT_SHOULDER, right_shoulder_idx=RIGHT_SHOULDER):
    # Skeleton scale = distance between shoulders in first frame
    left = arr[0, left_shoulder_idx]
    right = arr[0, right_shoulder_idx]
    shoulder_width = np.linalg.norm(left - right)
    if shoulder_width == 0 or np.isnan(shoulder_width):
        raise ValueError("Shoulder width is zero or NaN, cannot normalize scale.")
    arr_normalized = arr / shoulder_width
    return arr_normalized

def stabilize_root(arr, left_hip_idx=LEFT_HIP, right_hip_idx=RIGHT_HIP):
    # Root = pelvis center = midpoint between hips, for each frame
    arr_out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        pelvis = 0.5 * (arr[i, left_hip_idx] + arr[i, right_hip_idx])
        arr_out[i] = arr[i] - pelvis
    return arr_out

def nan_check_and_fill(arr):
    # Check for NaNs and fill if any
    if np.isnan(arr).any():
        raise ValueError("NaNs detected after normalization. Please check input data integrity.")

# --- Main Execution ---
if not os.path.exists(INPUT_NPY):
    raise FileNotFoundError(f"Input file '{INPUT_NPY}' not found.")

poses = np.load(INPUT_NPY)        # (frames, 33, 3)

# 1. Blender axes conversion
poses_blender = mp_to_blender_axes(poses)

# 2. Normalize scale (shoulder width, in first frame)
poses_scaled = normalize_scale(poses_blender)

# 3. Stabilize root to pelvis (hip center = origin per frame)
poses_normalized = stabilize_root(poses_scaled)

# 4. Final NaN check (should be zero NaNs)
nan_check_and_fill(poses_normalized)

# 5. Output
np.save(OUTPUT_NPY, poses_normalized)

print(f"Normalized pose array saved to: {OUTPUT_NPY}")
print(f"Shape: {poses_normalized.shape}, Min: {poses_normalized.min():.3f}, Max: {poses_normalized.max():.3f}, NaNs: {np.isnan(poses_normalized).sum()}")
