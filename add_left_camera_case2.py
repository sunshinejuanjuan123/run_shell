#!/usr/bin/env python3
"""Add left_camera_fov195 to case_2 metadata and image symlinks for 11v colmap."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

DATA_ROOT = Path("/mnt/iag/yuanweizhong/datasets/case_2")
GS_ROOT = DATA_ROOT / "3dgs_format_v1"
CLIP_LEFT = Path("/mnt/iag/yuanweizhong/datasets/clip_M18-2_07_20251223101256_DF/left_camera_fov200")
REF_PROTO = Path(
    "/mnt/iag/yuanweizhong/datasets/pvb_delivery_11v_86125_uniscene/"
    "2026_03_07_14_11_11_dlp_pilotGtParser/"
    "2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000/"
    "plannerGt/unisceneproto.json"
)
LEFT_SENSOR_ID = 10


def _nearest_left_image(ts_ms: int, left_index: dict[int, str]) -> str:
    if ts_ms in left_index:
        return left_index[ts_ms]
    keys = sorted(left_index)
    best = min(keys, key=lambda k: abs(k - ts_ms))
    return left_index[best]


def add_left_camera_to_uniscene() -> None:
    proto_path = DATA_ROOT / "plannerGt" / "unisceneproto.json"
    uniscene = json.loads(proto_path.read_text(encoding="utf-8"))
    if any(c["camera_name"] == "left_camera_fov195" for c in uniscene["cameras"]):
        print("left_camera_fov195 already in unisceneproto")
        return

    ref = json.loads(REF_PROTO.read_text(encoding="utf-8"))
    left_cam = copy.deepcopy(next(c for c in ref["cameras"] if c["camera_name"] == "left_camera_fov195"))
    left_cam["camera_id"] = LEFT_SENSOR_ID
    uniscene["cameras"].append(left_cam)

    left_index: dict[int, str] = {}
    for name in os.listdir(CLIP_LEFT):
        if not name.endswith(".jpg"):
            continue
        left_index[int(Path(name).stem)] = name

    out_cam_dir = DATA_ROOT / "pvbGt" / "camera" / "left_camera_fov195"
    out_cam_dir.mkdir(parents=True, exist_ok=True)
    gs_cam_dir = GS_ROOT / "images" / "left_camera_fov195"
    gs_cam_dir.mkdir(parents=True, exist_ok=True)

    for sf in uniscene["sensor_frames"]:
        ts = int(round(sf["timestamp"], 3) * 1000)
        clip_name = _nearest_left_image(ts, left_index)
        clip_stem = int(Path(clip_name).stem)
        pvb_name = f"{clip_stem}000.jpg"
        rel = f"pvbGt/camera/left_camera_fov195/{pvb_name}"
        src_link = out_cam_dir / pvb_name
        if src_link.exists() or src_link.is_symlink():
            pass
        else:
            os.symlink(str((CLIP_LEFT / clip_name).resolve()), src_link)
        gs_dst = gs_cam_dir / f"{ts}.jpg"
        if os.path.lexists(gs_dst):
            pass
        else:
            os.symlink(src_link.resolve(), gs_dst)
        sf["camera_data"].append({"sensor_id": LEFT_SENSOR_ID, "file_path": rel})

    proto_path.write_text(json.dumps(uniscene, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("added left_camera_fov195 to unisceneproto and symlinks")


if __name__ == "__main__":
    add_left_camera_to_uniscene()
