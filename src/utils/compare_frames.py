import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# --- Config ---
RAW_PATH = "data/keypoints_csv/poses_raw.csv"
CLEAN_PATH = "data/keypoints_csv/poses_clean.csv"
NORM_PATH = "data/keypoints_json/poses_normalized.npy"
FRAME_ID = 0
NUM_LANDMARKS = 33

# MediaPipe adjacency same as plot_skeleton.py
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

COORDS = ['x','y','z']

def load_csv_frame(path, frame_id):
    import pandas as pd
    df = pd.read_csv(path)
    start = NUM_LANDMARKS*3*frame_id
    arr = df.iloc[frame_id].values
    arr = arr.astype(np.float32).reshape(NUM_LANDMARKS,3)
    return arr

def load_npy_frame(path, frame_id):
    arr = np.load(path)
    return arr[frame_id]

def plot_pose(ax, frame, title):
    ax.scatter(frame[:,0], frame[:,1], frame[:,2], c='r', s=20)
    for i, j in POSE_CONNECTIONS:
        line = np.vstack([frame[i], frame[j]])
        ax.plot(line[:,0], line[:,1], line[:,2], 'b')
    ax.set_title(title)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.grid(True)
    # Set axis for comparable views
    max_range = (frame.max() - frame.min())
    mid_x = (frame[:,0].max() + frame[:,0].min()) * 0.5
    mid_y = (frame[:,1].max() + frame[:,1].min()) * 0.5
    mid_z = (frame[:,2].max() + frame[:,2].min()) * 0.5
    ax.set_xlim(mid_x - max_range/2, mid_x + max_range/2)
    ax.set_ylim(mid_y - max_range/2, mid_y + max_range/2)
    ax.set_zlim(mid_z - max_range/2, mid_z + max_range/2)
    ax.view_init(azim=120, elev=20)

if __name__ == "__main__":
    # Usage: python src/utils/compare_frames.py [FRAME_ID]
    frame_id = int(sys.argv[1]) if len(sys.argv) > 1 else FRAME_ID
    # --- Load frames ---
    if not os.path.exists(RAW_PATH):
        print(f"{RAW_PATH} not found"); sys.exit(1)
    if not os.path.exists(CLEAN_PATH):
        print(f"{CLEAN_PATH} not found"); sys.exit(1)
    if not os.path.exists(NORM_PATH):
        print(f"{NORM_PATH} not found"); sys.exit(1)

    raw_frame = load_csv_frame(RAW_PATH, frame_id)
    clean_frame = load_csv_frame(CLEAN_PATH, frame_id)
    norm_frame = load_npy_frame(NORM_PATH, frame_id)

    # --- Plot all ---
    fig = plt.figure(figsize=(16,5))
    titles = ["Raw Noisy", "Cleaned", "Normalized"]
    frames = [raw_frame, clean_frame, norm_frame]
    for i, (title, frame) in enumerate(zip(titles, frames)):
        ax = fig.add_subplot(1, 3, i+1, projection='3d')
        plot_pose(ax, frame, title)
    plt.tight_layout()
    plt.show()
