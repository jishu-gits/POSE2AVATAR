import numpy as np
import os
from scipy.signal import savgol_filter

# ============================================================
# CONFIG
# ============================================================
INPUT_NPY = "data/keypoints_json/poses_clean.npy"
OUTPUT_NPY = "data/keypoints_json/poses_normalized.npy"

NUM_LANDMARKS = 33

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24

# ============================================================
# AXIS CONVERSION (MediaPipe → Blender)
# ============================================================
def mp_to_blender_axes(arr):
    """
    MediaPipe coordinates: (x, y, z)
        x = left/right
        y = up/down
        z = depth (negative = forward)

    Blender coordinates (OpenGL style): (x, y, z)
        x = left/right
        y = depth-forward
        z = up
    """
    arr_out = np.zeros_like(arr)
    arr_out[..., 0] = arr[..., 0]       # x stays
    arr_out[..., 1] = -arr[..., 2]      # y = forward ← -z_mp
    arr_out[..., 2] = -arr[..., 1]      # z = up      ← -y_mp
    return arr_out

# ============================================================
# STEP 1 — ROOT STABILIZATION (before scale normalizing)
# ============================================================
def stabilize_root(arr):
    out = arr.copy()
    for i in range(len(out)):
        hip_center = 0.5 * (out[i, LEFT_HIP] + out[i, RIGHT_HIP])
        out[i] -= hip_center
    return out

# ============================================================
# STEP 2 — SCALE NORMALIZATION (shoulder width)
# ============================================================
def normalize_scale(arr):
    first = arr[0]
    sh_l = first[LEFT_SHOULDER]
    sh_r = first[RIGHT_SHOULDER]

    shoulder_width = np.linalg.norm(sh_l - sh_r)
    if shoulder_width < 1e-5:
        raise ValueError("Shoulder width too small — cannot normalize scale.")

    return arr / shoulder_width

# ============================================================
# STEP 3 — ORIENT MODEL FORWARD
# ============================================================
def global_orientation_fix(arr):
    """
    MediaPipe orientation w.r.t camera varies with user angle.
    We align shoulders to face forward consistently.
    """

    out = arr.copy()

    # Compute average shoulder direction in frame 0
    sh_l = out[0, LEFT_SHOULDER]
    sh_r = out[0, RIGHT_SHOULDER]
    shoulder_vec = sh_r - sh_l

    # Face direction = perpendicular to shoulder vector in XZ plane
    forward = np.array([0, 1, 0], dtype=np.float32)  # +Y is forward in Blender

    # shoulder perpendicular (torso forward direction)
    torso_forward = np.cross(shoulder_vec, np.array([0, 1, 0]))
    if np.linalg.norm(torso_forward) > 1e-5:
        torso_forward /= np.linalg.norm(torso_forward)

    # Rotation needed: align torso_forward → +Y
    # Compute angle
    target = np.array([0, 1, 0])
    dot = np.clip(np.dot(torso_forward, target), -1, 1)
    angle = np.arccos(dot)

    # Axis of rotation
    axis = np.cross(torso_forward, target)
    if np.linalg.norm(axis) < 1e-5:
        return out  # no need to rotate
    axis /= np.linalg.norm(axis)

    # Build rotation matrix (Rodrigues)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    R = np.eye(3) + np.sin(angle)*K + (1-np.cos(angle))*(K @ K)

    # Apply rotation
    for i in range(len(out)):
        out[i] = out[i] @ R.T

    return out

# ============================================================
# STEP 4 — SMOOTH ROOT TRAJECTORY (Z and Y drifts)
# ============================================================
def smooth_root_motion(arr):
    out = arr.copy()
    N = len(out)

    root_y = out[:, LEFT_HIP, 1]  # depth-forward
    root_z = out[:, LEFT_HIP, 2]  # vertical

    if N >= 7:
        root_y_s = savgol_filter(root_y, 7, 3)
        root_z_s = savgol_filter(root_z, 7, 3)
    else:
        root_y_s = root_y
        root_z_s = root_z

    for i in range(N):
        dy = root_y_s[i] - out[i, LEFT_HIP, 1]
        dz = root_z_s[i] - out[i, LEFT_HIP, 2]
        out[i, :, 1] += dy
        out[i, :, 2] += dz

    return out

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":

    if not os.path.exists(INPUT_NPY):
        raise FileNotFoundError(f"{INPUT_NPY} not found.")

    poses = np.load(INPUT_NPY)   # (N,33,3)

    # 1. Convert to Blender axes
    poses = mp_to_blender_axes(poses)

    # 2. Root stabilization BEFORE scale normalization
    poses = stabilize_root(poses)

    # 3. Normalize skeleton scale by shoulder width
    poses = normalize_scale(poses)

    # 4. Fix global orientation
    poses = global_orientation_fix(poses)

    # 5. Smooth unwanted root drift
    poses = smooth_root_motion(poses)

    poses = np.nan_to_num(poses)

    np.save(OUTPUT_NPY, poses)

    print("Saved:", OUTPUT_NPY)
    print("Shape:", poses.shape)
    print("Range:", poses.min(), poses.max())
