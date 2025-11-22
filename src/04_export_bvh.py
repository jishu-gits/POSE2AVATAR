import numpy as np
import os
from scipy.spatial.transform import Rotation as R

INPUT_NPY = "data/keypoints_json/poses_normalized.npy"
OUTPUT_BVH = "data/animations/output_motion.bvh"
FPS = 30

# ============================================================
# BVH SKELETON (15 JOINTS)
# ============================================================
BVH_JOINTS = [
    ("Hips",        None,           []),
    ("Spine",       "Hips",         []),
    ("Chest",       "Spine",        []),
    ("Neck",        "Chest",        []),
    ("Head",        "Neck",         []),

    ("LeftShoulder","Chest",        []),
    ("LeftElbow",   "LeftShoulder", []),
    ("LeftWrist",   "LeftElbow",    []),

    ("RightShoulder","Chest",       []),
    ("RightElbow",   "RightShoulder", []),
    ("RightWrist",   "RightElbow",    []),

    ("LeftHip",     "Hips",         []),
    ("LeftKnee",    "LeftHip",      []),
    ("LeftAnkle",   "LeftKnee",     []),

    ("RightHip",    "Hips",         []),
    ("RightKnee",   "RightHip",     []),
    ("RightAnkle",  "RightKnee",    []),
]

# MediaPipe indices
MP = {
    "NOSE":0,
    "LEFT_SHOULDER":11, "RIGHT_SHOULDER":12,
    "LEFT_ELBOW":13, "RIGHT_ELBOW":14,
    "LEFT_WRIST":15, "RIGHT_WRIST":16,
    "LEFT_HIP":23, "RIGHT_HIP":24,
    "LEFT_KNEE":25, "RIGHT_KNEE":26,
    "LEFT_ANKLE":27, "RIGHT_ANKLE":28
}

# ============================================================
# CREATE VIRTUAL JOINTS PER FRAME
# ============================================================
def compute_skeleton(frame):
    f = frame

    joints = {}

    # ROOT
    left_hip = f[MP["LEFT_HIP"]]
    right_hip = f[MP["RIGHT_HIP"]]
    hips = (left_hip + right_hip) * 0.5
    joints["Hips"] = hips

    # SPINE = halfway from hips to shoulders
    left_sh = f[MP["LEFT_SHOULDER"]]
    right_sh = f[MP["RIGHT_SHOULDER"]]
    chest = (left_sh + right_sh) * 0.5
    spine = hips + 0.4 * (chest - hips)

    joints["Spine"] = spine
    joints["Chest"] = chest

    # NECK = closer to shoulders
    neck = chest + 0.15 * (chest - spine)
    joints["Neck"] = neck

    # HEAD = extrapolate nose upward
    nose = f[MP["NOSE"]]
    head = neck + 0.5 * (nose - neck)
    joints["Head"] = head

    # LIMBS
    joints["LeftShoulder"] = left_sh
    joints["LeftElbow"] = f[MP["LEFT_ELBOW"]]
    joints["LeftWrist"] = f[MP["LEFT_WRIST"]]

    joints["RightShoulder"] = right_sh
    joints["RightElbow"] = f[MP["RIGHT_ELBOW"]]
    joints["RightWrist"] = f[MP["RIGHT_WRIST"]]

    joints["LeftHip"] = left_hip
    joints["LeftKnee"] = f[MP["LEFT_KNEE"]]
    joints["LeftAnkle"] = f[MP["LEFT_ANKLE"]]

    joints["RightHip"] = right_hip
    joints["RightKnee"] = f[MP["RIGHT_KNEE"]]
    joints["RightAnkle"] = f[MP["RIGHT_ANKLE"]]

    return joints

# ============================================================
# ROTATION UTILITIES
# ============================================================
def bone_direction(a, b):
    v = b - a
    n = np.linalg.norm(v)
    if n < 1e-6:
        return np.array([0,1,0])
    return v / n

def dir_to_euler(dir_vec):
    q = R.align_vectors([dir_vec], [[0,1,0]])[0]
    return q.as_euler("XYZ", degrees=True)

# ============================================================
# BVH EXPORT HELPERS
# ============================================================
def write_bvh_header(f):
    f.write("HIERARCHY\n")

    def write_joint(name, parent, indent=0):
        sp = "  " * indent
        if parent is None:
            f.write(f"{sp}ROOT {name}\n")
            f.write(f"{sp}{{\n")
            f.write(f"{sp}  OFFSET 0 0 0\n")
            f.write(f"{sp}  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation\n")
        else:
            f.write(f"{sp}JOINT {name}\n")
            f.write(f"{sp}{{\n")
            f.write(f"{sp}  OFFSET 0 0 0\n")
            f.write(f"{sp}  CHANNELS 3 Xrotation Yrotation Zrotation\n")

        # recurse
        children = [j for j in BVH_JOINTS if j[1] == name]
        for cname, _, _ in children:
            write_joint(cname, name, indent+1)

        if len(children) == 0:
            f.write(f"{sp}  End Site\n")
            f.write(f"{sp}  {{\n")
            f.write(f"{sp}    OFFSET 0 0 0\n")
            f.write(f"{sp}  }}\n")

        f.write(f"{sp}}}\n")

    write_joint("Hips", None)

def write_bvh_motion(f, rotations, translations, fps):
    nframes = len(rotations)
    f.write("MOTION\n")
    f.write(f"Frames: {nframes}\n")
    f.write(f"Frame Time: {1/fps:.6f}\n")

    for i in range(nframes):
        row = []
        # ROOT
        row.extend(translations[i])
        row.extend(rotations[i][0])

        # OTHER JOINTS
        for j in range(1, len(BVH_JOINTS)):
            row.extend(rotations[i][j])

        f.write(" ".join(f"{x:.6f}" for x in row) + "\n")

# ============================================================
# MAIN EXPORT PIPELINE
# ============================================================
if __name__ == "__main__":
    if not os.path.exists(INPUT_NPY):
        raise FileNotFoundError(INPUT_NPY)

    poses = np.load(INPUT_NPY)
    nframes = poses.shape[0]

    rot_all = np.zeros((nframes, len(BVH_JOINTS), 3))
    trans_all = np.zeros((nframes, 3))

    for i in range(nframes):
        joints = compute_skeleton(poses[i])

        # root translation
        trans_all[i] = joints["Hips"]

        # compute all rotations
        for j, (name, parent, _) in enumerate(BVH_JOINTS):
            if parent is None:
                # root orientation → direction to chest
                child = joints["Chest"]
                root_dir = bone_direction(joints["Hips"], child)
                rot_all[i, j] = dir_to_euler(root_dir)
            else:
                parent_pos = joints[parent]
                this_pos = joints[name]
                child_candidates = [joints[c] for c in [cj for cj,p in [(cj,p) for cj,p,_ in BVH_JOINTS] if p == name]]
                child = child_candidates[0] if child_candidates else this_pos + (this_pos - parent_pos)

                vec = bone_direction(this_pos, child)
                rot_all[i, j] = dir_to_euler(vec)

    # Remove root drift
    trans_all -= trans_all[0]

    # Write BVH
    os.makedirs(os.path.dirname(OUTPUT_BVH), exist_ok=True)
    with open(OUTPUT_BVH, "w") as f:
        write_bvh_header(f)
        write_bvh_motion(f, rot_all, trans_all, FPS)

    print("BVH exported:", OUTPUT_BVH)
    print("Frames:", nframes)
    print("Joints:", len(BVH_JOINTS))
