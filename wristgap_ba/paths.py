"""Locations of raw data and caches.

WRISTGAP_DATA   root of the downloaded datasets (default: ./data)
WRISTGAP_CACHE  decoded frames, tracks and front ends (default: <data root>/cache); allow about 30 GB for all datasets
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config"
RESULTS = REPO / "results"
UMI_SESSIONS = {"ep1": "mumi_mobile_umi_test_3_ep1", "ep2": "mumi_mobile_umi_test_3_ep2"}


def set_data_root(root, cache=None):
    global DATA, CACHE, UMI_DATASET, UMI_SAMPLES, TRUMI, EUROC, TUMVI
    DATA = Path(root).expanduser().resolve()
    CACHE = Path(cache).expanduser().resolve() if cache else DATA / "cache"
    UMI_DATASET = DATA / "umi" / "mobile_umi_test_3"
    UMI_SAMPLES = DATA / "umi" / "starpilot-mobile-umi-samples"
    TRUMI = DATA / "trumi" / "demos"
    EUROC = DATA / "euroc"
    TUMVI = DATA / "tumvi"


def episode_dir(ep):
    return UMI_SAMPLES / UMI_SESSIONS[ep]


set_data_root(os.environ.get("WRISTGAP_DATA", "data"), os.environ.get("WRISTGAP_CACHE"))
