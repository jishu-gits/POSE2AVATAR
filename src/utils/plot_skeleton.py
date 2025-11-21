import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
import os

# --- Configuration ---
POSES_PATH = "data/keypoints_json/poses_normalized.npy"
DEFAULT_FRAME = 0

# MediaPipe Pose adjacency connections (33 points)
# https://google.github.io/mediapipe/solutions/pose.html#pose-landmark-model-blazepose-ghum-3d
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),
    (0,4),(4,5),(5,6),(6,8),
    (9,10),
    (11,12),(11,13),(13,15),(15,17),(15,19),(15,21),
    (17,19),(12,14),(14,16),(16,18),(16,20),(16,22),
    (18,20),(11,23),(12,24),(23,24), (23,25),(24,26),
    (25,27),(27,29),(27,31),(29,31), (26,28),(28,30),
    (28,32),(30,32)
]

def plot_skeleton(arr, frame_id=0, save_path=None):
    # arr: (frames, 33, 3)
    xyz = arr[frame_id]  # (33, 3)
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    # Draw joints
    ax.scatter(xyz[:,0], xyz[:,1], xyz[:,2], c='r', s=20)
    # Draw bones
    for i, j in POSE_CONNECTIONS:
        line = np.vstack([xyz[i], xyz[j]])
        ax.plot(line[:,0], line[:,1], line[:,2], 'b')
    ax.set_title(f'Frame {frame_id} Skeleton')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    # Equal aspect
    max_range = (xyz.max() - xyz.min())
    mid_x = (xyz[:,0].max() + xyz[:,0].min()) * 0.5
    mid_y = (xyz[:,1].max() + xyz[:,1].min()) * 0.5
    mid_z = (xyz[:,2].max() + xyz[:,2].min()) * 0.5
    ax.set_xlim(mid_x - max_range/2, mid_x + max_range/2)
    ax.set_ylim(mid_y - max_range/2, mid_y + max_range/2)
    ax.set_zlim(mid_z - max_range/2, mid_z + max_range/2)
    ax.view_init(azim=120, elev=20)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

if __name__ == "__main__":
    # --- Command line: python plot_skeleton.py [frame_number]
    if not os.path.exists(POSES_PATH):
        print(f"File not found: {POSES_PATH}")
        sys.exit(1)
    arr = np.load(POSES_PATH)
    frame_id = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FRAME
    if frame_id < 0 or frame_id >= arr.shape[0]:
        print(f"Frame number must be in 0..{arr.shape[0]-1}")
        sys.exit(1)
    plot_skeleton(arr, frame_id)
