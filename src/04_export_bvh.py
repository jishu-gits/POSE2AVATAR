import numpy as np
import os
from scipy.spatial.transform import Rotation as R

# -------- BVH Skeleton Hierarchy Definition -------
# Joint name: (parent, mediapipe index, [child])
BVH_JOINTS = [
    # Name           Parent         MP idx           Children
    ('Hips',         None,          0,               ['LeftHip','RightHip','Spine']),
    ('LeftHip',      'Hips',        23,              ['LeftKnee']),
    ('LeftKnee',     'LeftHip',     25,              ['LeftAnkle']),
    ('LeftAnkle',    'LeftKnee',    27,              []),
    ('RightHip',     'Hips',        24,              ['RightKnee']),
    ('RightKnee',    'RightHip',    26,              ['RightAnkle']),
    ('RightAnkle',   'RightKnee',   28,              []),
    ('Spine',        'Hips',        0,               ['Chest']),           # Approximated at Pelvis center, then Chest
    ('Chest',        'Spine',       32,              ['Neck']),
    ('Neck',         'Chest',       0,               ['Head']),
    ('Head',         'Neck',        0,               []),
    ('LeftShoulder', 'Chest',       11,              ['LeftElbow']),
    ('LeftElbow',    'LeftShoulder',13,              ['LeftWrist']),
    ('LeftWrist',    'LeftElbow',   15,              []),
    ('RightShoulder','Chest',       12,              ['RightElbow']),
    ('RightElbow',   'RightShoulder',14,             ['RightWrist']),
    ('RightWrist',   'RightElbow',  16,              []),
]

# Map joint names for lookup
JOINT_IDX = {joint: i for i,(joint,_,_,_) in enumerate(BVH_JOINTS)}
MP_IDX = {joint: mp_idx for joint, _, mp_idx, _ in BVH_JOINTS}

# For Spine, Neck, Head joints, we'll estimate positions by averaging mediapipe joints as there are no direct equivalents.
def compute_virtual_joints(frame):
    # Uses mediapipe indices:
    LEFT_HIP, RIGHT_HIP = 23, 24
    MID_HIPS = (frame[LEFT_HIP] + frame[RIGHT_HIP]) / 2
    CHEST = frame[32]                     # CHEST in MediaPipe GHUM
    LEFT_SHOULDER, RIGHT_SHOULDER = 11,12
    MID_SHOULDERS = (frame[LEFT_SHOULDER] + frame[RIGHT_SHOULDER]) / 2
    NOSE = 0
    HEAD = MID_SHOULDERS + (frame[NOSE] - MID_SHOULDERS) * 1.8  # approximate head top above neck
    
    # Hierarchical positions per frame
    joints = {}
    joints['Hips']   = MID_HIPS
    joints['Spine']  = MID_HIPS + 0.4*(CHEST - MID_HIPS)
    joints['Chest']  = CHEST
    joints['Neck']   = MID_SHOULDERS
    joints['Head']   = HEAD
    # Shoulders, elbows, wrists, hips, knees, ankles direct from MP index
    for name, parent, mp_idx, _ in BVH_JOINTS:
        if name not in joints and mp_idx >= 0:
            joints[name] = frame[mp_idx]
    return joints

# -------- BVH Writing Utility ----------

def bvh_write_header(f):
    f.write("HIERARCHY\n")
    # Skeleton layout, indentation for hierarchy
    def joint_str(joint, joints, indent=0):
        name, parent, mp_idx, children = [j for j in joints if j[0]==joint][0]
        s = "  "*indent
        if parent is None:
            s += f"ROOT {joint}\n"
            s += "  "*indent + "{\n"
            s += "  "*(indent+1) + "OFFSET 0 0 0\n"
            s += "  "*(indent+1) + "CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation\n"
        else:
            s += f"JOINT {joint}\n"
            s += "  "*indent + "{\n"
            s += "  "*(indent+1) + "OFFSET 0 0 0\n"
            s += "  "*(indent+1) + "CHANNELS 3 Xrotation Yrotation Zrotation\n"
        for child in children:
            s += joint_str(child, joints, indent+1)
        if len(children) == 0:
            s += "  "*(indent+1) + "End Site\n"
            s += "  "*(indent+1) + "{\n"
            s += "  "*(indent+2) + "OFFSET 0 0 0\n"
            s += "  "*(indent+1) + "}\n"
        s += "  "*indent + "}\n"
        return s
    f.write(joint_str('Hips', BVH_JOINTS))

def bvh_write_motion(f, rotations, root_trans, nframes, fps):
    f.write("MOTION\n")
    f.write(f"Frames: {nframes}\n")
    f.write(f"Frame Time: {1.0/fps:.6f}\n")
    # Each frame: root (6) + all children (3 each, consistent order)
    for i in range(nframes):
        line_data = []
        # Root translation (Blender world: assume XYZ meters)
        line_data.extend(root_trans[i].tolist())
        # Root rotation
        line_data.extend(rotations[i][0].tolist())
        # Rest joint rotations (by BVH hierarchy order, omit root)
        for j in range(1, len(BVH_JOINTS)):
            line_data.extend(rotations[i][j].tolist())
        line = " ".join(f"{v:.6f}" for v in line_data)
        f.write(line + "\n")

# -------- Quaternion-to-Euler XYZ function --------
def vec_to_quat(parent_dir, child_dir):
    # Returns quaternion rotation from parent_dir (default = [0,1,0]) to child_dir
    # Both should be normalized
    ref = np.array([0,1,0])
    if np.linalg.norm(parent_dir) > 1e-6:
        ref = parent_dir / np.linalg.norm(parent_dir)
    child = child_dir / np.linalg.norm(child_dir)
    # Compute axis/angle
    v = np.cross(ref, child)
    s = np.linalg.norm(v)
    c = np.dot(ref, child)
    if s < 1e-6:
        if c > 0:
            return R.from_quat([0,0,0,1])
        else:
            # Opposite vectors
            orth = np.array([1,0,0]) if abs(ref[0]) < 0.99 else np.array([0,1,0])
            axis = np.cross(ref, orth)
            axis = axis / np.linalg.norm(axis)
            return R.from_rotvec(axis * np.pi)
    axis = v / (s+1e-8)
    angle = np.arctan2(s, c)
    return R.from_rotvec(axis * angle)

def bone_euler(parent_p, this_p, child_p):
    # Given this joint, parent, child positions, get (X,Y,Z) Euler for BVH
    # Default rest bone: along positive Y (BVH), so get rot from +Y to bone dir
    vec = child_p - this_p
    if np.linalg.norm(vec) < 1e-6:
        return [0.0, 0.0, 0.0]
    q = vec_to_quat(np.array([0,1,0]), vec)
    euler = q.as_euler('XYZ', degrees=True)
    return euler.tolist()

def safe(arr): return np.nan_to_num(arr, nan=0.0)

# ----- Main Processing -----
INPUT = "data/keypoints_json/poses_normalized.npy"
OUTPUT = "data/animations/output_motion.bvh"
FPS = 30

if not os.path.exists(INPUT):
    raise FileNotFoundError(f"Input file '{INPUT}' not found.")
poses = np.load(INPUT) # (frames, 33, 3), Blender axes, unitless, root at 0

nframes = poses.shape[0]

rotations = []   # shape (nframes, n_joints, 3)
root_trans = []  # shape (nframes, 3)

for i in range(nframes):
    frame = safe(poses[i])
    joints = compute_virtual_joints(frame)
    # Compute per joint rotation:
    frame_rot = []
    # Hips: ROOT, need translation and rotation from rest pose (global), by default identity
    root_pos = joints['Hips']
    root_trans.append(root_pos)  # Typically already origin by preprocessing
    # Hips orientation: compute from vector to Chest
    hips_dir = joints['Chest'] - joints['Hips']
    if np.linalg.norm(hips_dir) < 1e-6:     # fallback
        hips_dir = np.array([0,1,0])
    q_root = vec_to_quat(np.array([0,1,0]), hips_dir)
    root_euler = q_root.as_euler('XYZ', degrees=True)
    frame_rot.append(root_euler)
    # Rest of joints
    for joint_i in range(1, len(BVH_JOINTS)):
        name, parent, mp_idx, children = BVH_JOINTS[joint_i]
        this_p = joints[name]
        parent_p = joints[parent] if parent else np.zeros(3)
        # If this joint has a child, average direction (for spine, etc)
        if children:
            child_p = np.mean([joints[child] for child in children], axis=0)
        else:
            child_p = this_p + (this_p - parent_p)  # extrapolate
        euler = bone_euler(parent_p, this_p, child_p)
        frame_rot.append(euler)
rotations.append(frame_rot)

root_trans = np.array(root_trans)
# Stabilize root translation to 0 mean (centered on first frame)
root_trans -= root_trans[0]

rotations = np.array(rotations)    # shape (nframes, n_joints, 3)

# Replace ALL NaNs with 0 (stuency)
rotations = np.nan_to_num(rotations, nan=0.0)
root_trans = np.nan_to_num(root_trans, nan=0.0)

# ---- Write BVH ----
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
with open(OUTPUT, 'w') as f:
    bvh_write_header(f)
    bvh_write_motion(f, rotations, root_trans, nframes, FPS)

print(f"BVH exported: {OUTPUT}\nFrames: {nframes}, FPS: {FPS}, Joints: {len(BVH_JOINTS)}")
