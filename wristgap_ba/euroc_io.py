"""EuRoC MH_01 to MH_05: poses, IMU and undistorted cam0 images, read from the per-sequence zip archives."""
import io
import zipfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

from . import paths

ARCHIVES = {"MH_01": "MH_01_easy.zip", "MH_02": "MH_02_easy.zip", "MH_03": "MH_03_medium.zip",
            "MH_04": "MH_04_difficult.zip", "MH_05": "MH_05_difficult.zip"}


def _yaml_list(text, key):
    return [float(x) for x in text.split(key)[1].split("]")[0].split("[")[1].replace("\n", " ").split(",")]


class EurocIO:
    def __init__(self):
        self._meta = {}
        self.K_RECT = None

    def _zip(self, seq):
        return zipfile.ZipFile(paths.EUROC / ARCHIVES[seq])

    def load_sequence_meta(self, seq):
        if seq in self._meta:
            return self._meta[seq]
        z = self._zip(seq)
        csv = lambda name, **kw: np.loadtxt(io.StringIO(z.read(f"mav0/{name}/data.csv").decode()), delimiter=",", skiprows=1, **kw)
        sensor = z.read("mav0/cam0/sensor.yaml").decode()
        T_BS = np.array(_yaml_list(sensor, "data:")).reshape(4, 4)
        fx, fy, cx, cy = _yaml_list(sensor, "intrinsics:")
        dist = np.array(_yaml_list(sensor, "distortion_coefficients:"))
        cam = csv("cam0", dtype=str)
        imu, gt = csv("imu0"), csv("state_groundtruth_estimate0")
        t_ns = cam[:, 0].astype(np.int64)
        t0 = t_ns[0]
        t_frames = (t_ns - t0) * 1e-9
        t_imu = (imu[:, 0].astype(np.int64) - t0) * 1e-9
        t_gt = (gt[:, 0].astype(np.int64) - t0) * 1e-9
        inside = (t_frames >= t_gt[0]) & (t_frames <= t_gt[-1])
        n = len(t_frames)
        p_wb, R_wb = np.full((n, 3), np.nan), np.full((n, 3, 3), np.nan)
        for k in range(3):
            p_wb[inside, k] = np.interp(t_frames[inside], t_gt, gt[:, 1 + k])
        R_wb[inside] = Slerp(t_gt, Rot.from_quat(gt[:, [5, 6, 7, 4]]))(t_frames[inside]).as_matrix()
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        self.K_RECT = K.copy()          # images are undistorted to the same camera matrix
        m = dict(seq_name=seq, n=n, t_frames=t_frames, dt=float(np.median(np.diff(t_frames))),
                 p_slam=p_wb + np.einsum("nij,j->ni", R_wb, T_BS[:3, 3]), R_slam=np.einsum("nij,jk->nik", R_wb, T_BS[:3, :3]),
                 valid_pose=inside.copy(), t_imu=t_imu, gyro=imu[:, 1:4], acc=imu[:, 4:7], K_raw=K, D_raw=dist, names=cam[:, 1])
        self._meta[seq] = m
        return m

    def load_or_build_rect_frames(self, seq):
        d = paths.CACHE / "euroc"
        f, fm = d / f"{seq}_undist_gray.npy", d / f"{seq}_valid_mask.npy"
        m = self.load_sequence_meta(seq)
        if not (f.exists() and fm.exists()):
            d.mkdir(parents=True, exist_ok=True)
            z = self._zip(seq)
            W, H = 752, 480
            m1, m2 = cv2.initUndistortRectifyMap(m["K_raw"], m["D_raw"], np.eye(3), m["K_raw"], (W, H), cv2.CV_32FC1)
            valid = cv2.remap(np.full((H, W), 255, np.uint8), m1, m2, cv2.INTER_NEAREST, borderValue=0)
            valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
            out = np.empty((m["n"], H, W), np.uint8)
            for i, name in enumerate(m["names"]):
                im = cv2.imdecode(np.frombuffer(z.read(f"mav0/cam0/data/{name.strip()}"), np.uint8), cv2.IMREAD_GRAYSCALE)
                out[i] = cv2.remap(im, m1, m2, cv2.INTER_LINEAR)
            np.save(f, out)
            np.save(fm, valid)
        return np.load(f, mmap_mode="r"), np.load(fm)
