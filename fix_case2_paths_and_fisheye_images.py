#!/usr/bin/env python3
"""Fix case_2 gt/uniscene paths and create fisheye images for add_fisheye_to_colmap_sparse."""

from __future__ import annotations

import json
import os
from pathlib import Path

DATA_ROOT = Path("/mnt/iag/yuanweizhong/datasets/case_2")
GS_ROOT = DATA_ROOT / "3dgs_format_v1"
FISHEYE_CAMS = ("front_camera_fov195", "rear_camera_fov195", "right_camera_fov195", "left_camera_fov195")
EXTRA_CAMS = ("center_camera_fov120",) + FISHEYE_CAMS


def fix_gt_jsonl() -> None:
    gt_path = DATA_ROOT / "pvbGt" / "gt.jsonl"
    lines = gt_path.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        for cam_info in rec.get("sensors", {}).get("cameras", {}).values():
            dp = cam_info.get("data_path", "")
            if dp.startswith("camera/"):
                cam_info["data_path"] = "pvbGt/" + dp
            elif dp.startswith("pilotGtParser/camera/"):
                cam_info["data_path"] = "pvbGt/camera/" + dp.split("camera/", 1)[1]
        out.append(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
    gt_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"fixed gt.jsonl ({len(out)} lines)")


def fix_unisceneproto() -> None:
    proto_path = DATA_ROOT / "plannerGt" / "unisceneproto.json"
    uniscene = json.loads(proto_path.read_text(encoding="utf-8"))
    changed = 0
    for sf in uniscene.get("sensor_frames", []):
        for cd in sf.get("camera_data", []):
            fp = cd.get("file_path", "")
            if fp.startswith("camera/"):
                cd["file_path"] = "pvbGt/" + fp
                changed += 1
            elif fp.startswith("pilotGtParser/camera/"):
                cd["file_path"] = "pvbGt/camera/" + fp.split("camera/", 1)[1]
                changed += 1
    proto_path.write_text(json.dumps(uniscene, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"fixed unisceneproto.json ({changed} file_path entries)")


def create_extra_images() -> None:
    proto_path = DATA_ROOT / "plannerGt" / "unisceneproto.json"
    uniscene = json.loads(proto_path.read_text(encoding="utf-8"))
    cam_id_2_name = {c["camera_id"]: c["camera_name"] for c in uniscene["cameras"]}
    created = {cam: 0 for cam in EXTRA_CAMS}
    skipped = 0
    for sf in uniscene["sensor_frames"]:
        ts = int(round(sf["timestamp"], 3) * 1000)
        for cd in sf["camera_data"]:
            cam = cam_id_2_name.get(cd["sensor_id"])
            if cam not in EXTRA_CAMS:
                continue
            src = DATA_ROOT / cd["file_path"]
            if not src.is_file():
                raise FileNotFoundError(f"missing source image: {src}")
            suffix = Path(cd["file_path"]).suffix or ".jpg"
            dst_dir = GS_ROOT / "images" / cam
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"{ts}{suffix}"
            if dst.lexists():
                skipped += 1
                continue
            os.symlink(src.resolve(), dst)
            created[cam] += 1
    print("created extra camera symlinks:", created, "skipped existing:", skipped)


def main() -> None:
    fix_gt_jsonl()
    fix_unisceneproto()
    create_extra_images()


if __name__ == "__main__":
    main()
