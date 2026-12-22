"""TRUMI recordings: poses, IMU and frames rectified from the fisheye model to a 640x480 pinhole camera."""
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

from . import paths


SEQS = {
    "mapping": "mapping_C3535424688550_2026.09.24_16.40.51.199542_mapping.MP4",
    "demo_L":  "demo_C3535424688550_2026.09.24_17.20.14.185167_GX010048.MP4",
    "demo_R":  "demo_C3535424692702_2026.09.24_17.20.09.105092_GX010029.MP4",
}


K_KB_960 = np.array([
    [336.626, 0.0,     480.635],
    [0.0,     336.626, 358.192],
    [0.0,     0.0,     1.0],
], dtype=np.float64)


D_KB = np.array([-0.0560438, -0.0599787, 0.0694283, -0.0286672], dtype=np.float64)


RECT_W, RECT_H = 640, 480


RECT_F = 220.0


K_RECT = np.array([
    [RECT_F, 0.0,    RECT_W / 2.0],
    [0.0,    RECT_F, RECT_H / 2.0],
    [0.0,    0.0,    1.0],
], dtype=np.float64)


def make_rectify_maps_and_mask(slam_mask_path: Path):
    """Build Kannala-Brandt -> 640x480 pinhole remap tables and valid-scene uint8 mask (255=valid)."""
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K_KB_960, D_KB, np.eye(3), K_RECT, (RECT_W, RECT_H), cv2.CV_32FC1
    )
    mask_full = cv2.imread(str(slam_mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_full is None:
        raise FileNotFoundError(slam_mask_path)
    mask960 = cv2.resize(mask_full, (960, 720), interpolation=cv2.INTER_NEAREST)
    # In TRUMI slam_mask.png: 0 = valid scene, 255 = masked gripper/mirrors
    scene960 = (mask960 == 0).astype(np.uint8) * 255
    mask_r = cv2.remap(scene960, map1, map2, cv2.INTER_NEAREST, borderValue=0)
    src_r = np.hypot(map1 - K_KB_960[0, 2], map2 - K_KB_960[1, 2])
    in_bounds = (
        (map1 >= 2.0) & (map1 < 957.0)
        & (map2 >= 2.0) & (map2 < 717.0)
        & (src_r <= 350.0)
    )
    valid_mask = ((mask_r > 127) & in_bounds).astype(np.uint8) * 255
    # 8-px border margin
    valid_mask[:8, :] = 0
    valid_mask[-8:, :] = 0
    valid_mask[:, :8] = 0
    valid_mask[:, -8:] = 0
    return map1, map2, valid_mask


def load_sequence_meta(seq_name: str):
    """Load 29.97 Hz (stride-2 of 59.94 Hz SLAM = stride-4 of 119.88 Hz raw video) poses + 200 Hz IMU."""
    d = paths.TRUMI / SEQS[seq_name]
    df = pd.read_csv(d / "camera_trajectory.csv")
    df30 = df.iloc[::2].reset_index(drop=True)
    with open(d / "imu_data.json") as f:
        imu = json.load(f)

    img_t = np.asarray(imu["img_timestamps_s"], dtype=np.float64)
    # Use exact raw video timestamps for frame k (raw_idx = 4*k) so lost SLAM frames still have a valid monotonic t
    raw_idx = np.arange(len(df30)) * 4
    assert raw_idx[-1] < len(img_t), f"raw_idx {raw_idx[-1]} >= len(img_t) {len(img_t)}"
    t_frames = img_t[raw_idx].copy()

    lost = df30["is_lost"].values.astype(bool)
    p_raw = df30[["x", "y", "z"]].values.astype(np.float64)
    q_raw = df30[["q_x", "q_y", "q_z", "q_w"]].values.astype(np.float64)
    valid_pose = (~lost) & (np.linalg.norm(q_raw, axis=1) > 0.5)

    # Sanity check: for all valid_pose frames, camera_trajectory.csv timestamp matches img_t[4*k]
    ts_diff = np.max(np.abs(df30["timestamp"].values[valid_pose] - t_frames[valid_pose]))
    assert ts_diff < 1e-4, f"{seq_name}: timestamp mismatch {ts_diff}"

    R_raw = np.zeros((len(df30), 3, 3), dtype=np.float64)
    R_raw[valid_pose] = Rot.from_quat(q_raw[valid_pose]).as_matrix()
    p_raw[~valid_pose] = np.nan
    R_raw[~valid_pose] = np.nan

    t_imu = np.asarray(imu["ACCL"]["timestamps_s"], dtype=np.float64)
    acc = np.asarray(imu["ACCL"]["data"], dtype=np.float64)
    gyro = np.asarray(imu["GYRO"]["data"], dtype=np.float64)
    assert np.max(np.abs(t_imu - np.asarray(imu["GYRO"]["timestamps_s"], dtype=np.float64))) < 1e-9

    return dict(
        seq_name=seq_name,
        dir=d,
        n=len(df30),
        raw_idx=raw_idx,
        t_frames=t_frames,
        dt=float(np.median(np.diff(t_frames))),
        p_slam=p_raw,
        R_slam=R_raw,
        valid_pose=valid_pose,
        t_imu=t_imu,
        acc=acc,
        gyro=gyro,
    )


def load_or_build_rect_frames(seq_name: str):
    """Decode raw_video.mp4 sequentially via PyAV at raw_idx=4*k, rectify to 640x480 gray, cache to disk."""
    (paths.CACHE / "trumi").mkdir(parents=True, exist_ok=True)
    f_frames = (paths.CACHE / "trumi") / f"{seq_name}_rect640x480_gray.npy"
    f_mask = (paths.CACHE / "trumi") / f"{seq_name}_valid_mask.npy"
    if f_frames.exists() and f_mask.exists():
        return np.load(f_frames, mmap_mode="r"), np.load(f_mask)

    meta = load_sequence_meta(seq_name)
    d = meta["dir"]
    map1, map2, valid_mask = make_rectify_maps_and_mask(d / "slam_mask.png")
    n = meta["n"]
    max_raw = int(meta["raw_idx"][-1])
    out = np.empty((n, RECT_H, RECT_W), dtype=np.uint8)

    container = av.open(str(d / "raw_video.mp4"))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    k_got = 0
    for ridx, frame in enumerate(container.decode(stream)):
        if ridx > max_raw:
            break
        if (ridx & 3) == 0:
            k = ridx >> 2
            if k < n:
                bgr = frame.to_ndarray(format="bgr24")
                g960 = cv2.cvtColor(
                    cv2.resize(bgr, (960, 720), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                out[k] = cv2.remap(g960, map1, map2, cv2.INTER_LINEAR)
                k_got += 1
    container.close()
    assert k_got == n, f"{seq_name}: decoded {k_got} != {n}"
    np.save(f_frames, out)
    np.save(f_mask, valid_mask)
    return np.load(f_frames, mmap_mode="r"), valid_mask
