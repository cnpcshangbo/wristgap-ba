"""TUM-VI room1 to room6 (512 x 512, EuRoC export): poses, IMU and cam0 images rectified to a pinhole camera."""
import tarfile

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot, Slerp

from . import paths

F_RECT, W_RECT, H_RECT = 190.0, 640, 480
K_RECT = np.array([[F_RECT, 0, W_RECT / 2.0], [0, F_RECT, H_RECT / 2.0], [0, 0, 1.0]])
MAX_REFERENCE_GAP_S = 0.05          # a frame is valid only if the motion-capture samples around it are this close


def unpack(seq):
    """Read cam0, IMU, motion capture and calibration from the tar archive into the cache. Nothing is extracted by path."""
    d = paths.CACHE / "tumvi" / seq
    if (d / "DONE").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    raw = {}
    with tarfile.open(paths.TUMVI / f"dataset-{seq}_512_16.tar") as t:
        for m in t:
            parts = m.name.split("/")
            if not m.isfile():
                continue
            if parts[1:] == ["dso", "camchain.yaml"]:
                (d / "camchain.yaml").write_bytes(t.extractfile(m).read())
            elif len(parts) >= 4 and parts[1] == "mav0":
                if parts[2] == "cam0" and parts[-1].endswith(".png"):
                    im = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), cv2.IMREAD_UNCHANGED)
                    raw[int(parts[-1][:-4])] = (im >> 8).astype(np.uint8) if im.dtype == np.uint16 else im
                elif parts[-1] == "data.csv" and parts[2] in ("imu0", "mocap0"):
                    (d / f"{parts[2]}.csv").write_bytes(t.extractfile(m).read())
    ts = np.array(sorted(raw), np.int64)
    np.save(d / "cam0_ts.npy", ts)
    np.save(d / "cam0_raw8.npy", np.stack([raw[k] for k in ts]))
    (d / "DONE").write_text("ok")
    return d


def calibration(seq):
    q = yaml.safe_load((unpack(seq) / "camchain.yaml").read_text())["cam0"]
    assert q["distortion_model"] == "equidistant"
    fx, fy, cx, cy = q["intrinsics"]
    return dict(K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), D=np.array(q["distortion_coeffs"], float),
                T_BS=np.linalg.inv(np.array(q["T_cam_imu"], float)))


class TumviIO:
    K_RECT = K_RECT

    def __init__(self):
        self._meta = {}

    def load_sequence_meta(self, seq):
        if seq in self._meta:
            return self._meta[seq]
        d = unpack(seq)
        T_BS = calibration(seq)["T_BS"]
        load = lambda name, **kw: np.loadtxt(d / f"{name}.csv", delimiter=",", comments="#", **kw)
        ts = np.load(d / "cam0_ts.npy")
        imu, gt = load("imu0"), load("mocap0")
        t0 = ts[0]
        t_frames = (ts - t0) * 1e-9
        t_imu = (load("imu0", usecols=0, dtype=np.int64) - t0) * 1e-9
        t_gt = (load("mocap0", usecols=0, dtype=np.int64) - t0) * 1e-9
        n = len(t_frames)
        j = np.searchsorted(t_gt, t_frames)
        ok = (j > 0) & (j < len(t_gt))
        j = np.clip(j, 1, len(t_gt) - 1)
        ok &= (t_gt[j] - t_gt[j - 1]) <= MAX_REFERENCE_GAP_S
        ok &= (t_frames > t_imu[0] + 0.1) & (t_frames < t_imu[-1] - 0.1)
        p_wb, R_wb = np.full((n, 3), np.nan), np.full((n, 3, 3), np.nan)
        for k in range(3):
            p_wb[ok, k] = np.interp(t_frames[ok], t_gt, gt[:, 1 + k])
        R_wb[ok] = Slerp(t_gt, Rot.from_quat(gt[:, [5, 6, 7, 4]]))(t_frames[ok]).as_matrix()
        m = dict(seq_name=seq, n=n, t_frames=t_frames, dt=float(np.median(np.diff(t_frames))),
                 p_slam=p_wb + np.einsum("nij,j->ni", R_wb, T_BS[:3, 3]), R_slam=np.einsum("nij,jk->nik", R_wb, T_BS[:3, :3]),
                 valid_pose=ok.copy(), t_imu=t_imu, gyro=imu[:, 1:4], acc=imu[:, 4:7])
        self._meta[seq] = m
        return m

    def load_or_build_rect_frames(self, seq):
        d = unpack(seq)
        f, fm = d / "cam0_undist640x480.npy", d / "valid_mask.npy"
        if not (f.exists() and fm.exists()):
            c = calibration(seq)
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(c["K"], c["D"], np.eye(3), K_RECT, (W_RECT, H_RECT), cv2.CV_32FC1)
            raw = np.load(d / "cam0_raw8.npy")
            valid = cv2.remap(np.full(raw.shape[1:], 255, np.uint8), m1, m2, cv2.INTER_NEAREST, borderValue=0)
            valid = cv2.erode(valid, np.ones((9, 9), np.uint8), borderValue=0)
            np.save(f, np.stack([cv2.remap(im, m1, m2, cv2.INTER_LINEAR) for im in raw]))
            np.save(fm, valid)
        return np.load(f), np.load(fm)
