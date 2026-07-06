#!/usr/bin/env python3
"""本地 papgt2uniscene 转换（不依赖 AOSS / logxmining）。

用法:
  python run_papgt2uniscene_local.py --scene-root /path/to/scene
  python run_papgt2uniscene_local.py --scene-root /path/to/scene --productline papgt_prelabel
"""
from __future__ import annotations

import argparse
import os
import sys
from unittest.mock import MagicMock, patch


def _install_offline_mocks() -> None:
    """屏蔽专有云不可用的内部依赖（AOSS / logxmining / mapxtoolkit.mapquery）。"""
    for name in (
        "aoss_client",
        "aoss_client.client",
        "logxmining",
        "logxmining.miner",
        "logxmining.config",
        "logxmining.config.common",
        "mapxtoolkit.mapquery",
        "mapxtoolkit.mapquery.strtreeimpl",
        "mapxtoolkit.mapeditor",
        "mapxtoolkit.mapparser",
        "mapxtoolkit.config",
        "mapxtoolkit.config.common",
    ):
        sys.modules.setdefault(name, MagicMock())


def _load_convert_module():
    """直接加载 convert.py，避免 papgt2uniscene/__init__.py 拉起 download(AOSS)。"""
    import importlib.util
    from pathlib import Path

    convert_py = (
        Path(__file__).resolve().parent
        / "scenextoolkit/scenextoolkit/sceneconverter/papgt2uniscene/convert.py"
    )
    if not convert_py.is_file():
        # editable install: scenextoolkit 在 code/scenextoolkit 下
        for root in Path(__file__).resolve().parents:
            candidate = root / "scenextoolkit/scenextoolkit/sceneconverter/papgt2uniscene/convert.py"
            if candidate.is_file():
                convert_py = candidate
                break
    spec = importlib.util.spec_from_file_location("papgt2uniscene_convert_offline", convert_py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["papgt2uniscene_convert_offline"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description="papgt2uniscene local convert (no AOSS)")
    parser.add_argument("--scene-root", required=True, help="场景根目录，含 pilotGtParser/ 与 pvbGt/")
    parser.add_argument(
        "--productline",
        default="papgt_prelabel",
        choices=["", "default", "papgt_prelabel", "zhiji_papgt", "zhiji_papgt_prelabel", "zhiji_papgt_prelabel_old"],
    )
    parser.add_argument("--use-global-hdmap", action="store_true")
    parser.add_argument("--skip-dist-mask", action="store_true", help="跳过畸变掩码（默认：无 calib 时自动跳过）")
    parser.add_argument(
        "--pose-source",
        default="auto",
        choices=["auto", "backend_pose", "bynav_inspva"],
        help="ego 位姿来源：auto（默认优先 backend-pose.txt）、backend_pose、bynav_inspva",
    )
    args = parser.parse_args()

    scene_root = os.path.abspath(args.scene_root)
    pilot = os.path.join(scene_root, "pilotGtParser")
    pvb = os.path.join(scene_root, "pvbGt", "gt.jsonl")
    if not os.path.isdir(pilot):
        sys.exit(f"错误: 缺少 {pilot}")
    if not os.path.isfile(pvb):
        sys.exit(f"错误: 缺少 {pvb}，请先运行 build_pvbgt_from_vd_parser.py")

    calib_dir = os.path.join(pilot, "calib")
    skip_mask = args.skip_dist_mask or not os.path.isdir(calib_dir)

    _install_offline_mocks()

    from scenextoolkit.config.sceneconverter import PapGt2UnisceneConfig, update_productline
    import scenextoolkit.utils.miner as miner_module

    convert_module = _load_convert_module()
    process_one_scene_papgt2uniscene = convert_module.process_one_scene_papgt2uniscene
    convert_module.POSE_SOURCE = args.pose_source

    update_productline(args.productline, ["no_lidar_pose"])
    PapGt2UnisceneConfig.USE_GLOBAL_HDMAP = args.use_global_hdmap

    print(f"[CONFIG] scene_root={scene_root}")
    print(f"[CONFIG] productline={args.productline}")
    print(f"[CONFIG] pose_source={args.pose_source}")
    print(f"[CONFIG] skip_dist_mask={skip_mask}")
    print(f"[CONFIG] mapxtoolkit={__import__('mapxtoolkit').__file__}")

    patchers = [patch.object(miner_module, "generate_e2e_uniscene")]
    if skip_mask:
        patchers.append(patch.object(convert_module, "generate_dist_mask"))
    for p in patchers:
        p.start()
    try:
        ok = process_one_scene_papgt2uniscene(scene_root)
    finally:
        for p in patchers:
            p.stop()

    proto = os.path.join(scene_root, "plannerGt", "unisceneproto.json")
    if not ok or not os.path.isfile(proto):
        sys.exit(f"转换失败: {proto}")
    size_mb = os.path.getsize(proto) / (1024 * 1024)
    print(f"[OK] {proto} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
