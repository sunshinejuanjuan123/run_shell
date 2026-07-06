#!/usr/bin/env python3
"""Generate COLMAP points3D.txt and points3D.ply from lidar points projected
onto camera images for RGB coloring.

Reference: code/sfm_tools/sfm_tools/combine_lidar_sfm_points.py (lines 295-358).

Usage example:
    python gen_lidar_points3d.py \
        --data_root /mnt/iag/yuanweizhong/datasets/2026_04_17_12_12_37_scene \
        --gs_data_root /mnt/iag/yuanweizhong/datasets/2026_04_17_12_12_37_scene/3dgs_format_v1 \
        --project_cameras center_camera_fov30 rear_camera \
        --max_points_per_lidar 10000 \
        --export_ply
"""

import argparse
import os
import sys
import json
import random
from collections import defaultdict

import numpy as np
import open3d as o3d
import cv2
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

# reuse the read_write_model helpers from sfm_tools
_RWM_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sfm_tools", "sfm_tools", "feature_extract_match", "model",
)
sys.path.insert(0, _RWM_DIR)
from read_write_model import read_model, read_points3D_text  # noqa: E402


def resolve_sparse_enu_dir(gs_data_root):
    for name in ("sparse_sfm_enu", "sparse_sfm_enu_no_opt"):
        path = os.path.join(gs_data_root, "colmap", name)
        if os.path.isfile(os.path.join(path, "cameras.bin")):
            return path
    raise FileNotFoundError(
        f"No sparse SfM ENU model under {gs_data_root}/colmap "
        "(expected sparse_sfm_enu or sparse_sfm_enu_no_opt)"
    )


def build_image_index(images):
    """cam_name -> {timestamp_ms_str: image_id}"""
    index = defaultdict(dict)
    for img_id, img in images.items():
        cam_name, image_name = img.name.split("/")
        ts, _ = os.path.splitext(image_name)
        index[cam_name][ts] = img_id
    return index


def build_pose_info(uniscene):
    """timestamp_ms -> 4x4 ego2enu matrix."""
    pose_info = {}
    for ego_info in tqdm(uniscene["ego_status"], desc="ego poses"):
        timestamp = int(round(ego_info["timestamp"], 3) * 1000)
        quat = ego_info["ego_orientation"]
        trsl = ego_info["ego_position"]
        mat = np.eye(4)
        mat[:3, :3] = R.from_quat(
            [quat["x"], quat["y"], quat["z"], quat["w"]]
        ).as_matrix()
        mat[:3, 3] = np.array([trsl["x"], trsl["y"], trsl["z"]])
        pose_info[timestamp] = mat
    return pose_info


def project_points_to_image(transformed_positions, intrinsic_matrix, w2c):
    """Return (u, v, depth) arrays for the given world points."""
    N = transformed_positions.shape[0]
    if N == 0:
        return np.empty((0,)), np.empty((0,)), np.empty((0,))
    homo = np.hstack([transformed_positions, np.ones((N, 1))])
    uv_h = intrinsic_matrix @ w2c @ homo.T  # (4, N)
    depth = uv_h[2]
    u = (uv_h[0] / depth).astype(int)
    v = (uv_h[1] / depth).astype(int)
    return u, v, depth


def main():
    parser = argparse.ArgumentParser(
        description="Generate points3D.txt and points3D.ply from lidar projected onto cameras"
    )
    parser.add_argument(
        "--data_root",
        default="/mnt/iag/yuanweizhong/datasets/2026_04_17_12_12_37_scene",
        help="path to scene data containing plannerGt/unisceneproto.json and pvbGt/lidar",
    )
    parser.add_argument(
        "--gs_data_root",
        default="/mnt/iag/yuanweizhong/datasets/2026_04_17_12_12_37_scene/3dgs_format_v1",
        help="path to 3dgs format results (colmap + images)",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="directory for points3D.txt / points3D.ply; default: <gs_data_root>/colmap/lidar_points",
    )
    parser.add_argument(
        "--project_cameras",
        nargs="+",
        default=["center_camera_fov30", "rear_camera"],
        help="camera folders whose images are used to colorize lidar points",
    )
    parser.add_argument(
        "--lidar_index",
        type=int,
        default=0,
        help="which entry of sensor_frames[i]['lidar_data'] to use (0=top_center_lidar)",
    )
    parser.add_argument(
        "--max_points_per_lidar",
        type=int,
        default=10000,
        help="random subsample cap per lidar frame (<=0 to disable)",
    )
    parser.add_argument(
        "--export_ply",
        action="store_true",
        help="also write points3D.ply next to points3D.txt",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for reproducible subsampling",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    data_root = args.data_root
    gs_data_root = args.gs_data_root

    uniscene_path = os.path.join(data_root, "plannerGt", "unisceneproto.json")
    with open(uniscene_path, "r") as f:
        uniscene = json.load(f)

    sparse_dir = resolve_sparse_enu_dir(gs_data_root)
    cameras, images, points3D = read_model(sparse_dir, ext=".bin")
    print(f"[info] loaded {len(cameras)} cameras, {len(images)} images, "
          f"{len(points3D)} SfM points from {sparse_dir}")

    image_index = build_image_index(images)

    output_dir = args.output_dir or os.path.join(gs_data_root, "colmap", "lidar_points")
    os.makedirs(output_dir, exist_ok=True)
    points3D_txt_path = os.path.join(output_dir, "points3D.txt")
    points3D_ply_path = os.path.join(output_dir, "points3D.ply")

    pose_info = build_pose_info(uniscene)

    # cache loaded RGB images to avoid repeated cv2.imread for the same file
    rgb_cache = {}

    point_id = 1
    n_written = 0
    n_frames = 0

    with open(points3D_txt_path, "w") as fout:
        for sensor_info in tqdm(uniscene["sensor_frames"], desc="lidar frames"):
            timestamp = int(round(sensor_info["timestamp"], 3) * 1000)
            if timestamp not in pose_info:
                continue
            lidar2enu = pose_info[timestamp]

            lidar_entries = sensor_info.get("lidar_data", [])
            if args.lidar_index >= len(lidar_entries):
                continue
            lidar_rel = lidar_entries[args.lidar_index]["file_path"]
            lidar_abs_path = os.path.join(data_root, lidar_rel)
            if not os.path.isfile(lidar_abs_path):
                continue

            pcd_data = o3d.io.read_point_cloud(lidar_abs_path)
            points = np.array(pcd_data.points)
            nan_rows = np.isnan(points).any(axis=1)
            points = points[~nan_rows]
            if points.shape[0] == 0:
                continue
            if args.max_points_per_lidar > 0 and points.shape[0] > args.max_points_per_lidar:
                idx = np.random.choice(points.shape[0], args.max_points_per_lidar, replace=False)
                points = points[idx]

            homo = np.hstack([points, np.ones((points.shape[0], 1))])
            transformed = (lidar2enu @ homo.T).T[:, :3]
            n_frames += 1

            for cam in args.project_cameras:
                ts_key = str(timestamp)
                img_id = image_index.get(cam, {}).get(ts_key)
                if img_id is None:
                    continue
                img = images[img_id]

                K = cameras[img.camera_id].params
                fx, fy, cx, cy = K[0], K[1], K[2], K[3]
                intrinsic_matrix = np.array([
                    [fx, 0, cx, 0],
                    [0, fy, cy, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ])
                w2c = np.eye(4)
                w2c[:3, :3] = img.qvec2rotmat()
                w2c[:3, 3] = img.tvec

                img_abs_path = os.path.join(gs_data_root, "images", img.name)
                if img_abs_path not in rgb_cache:
                    rgb = cv2.imread(img_abs_path)
                    if rgb is None:
                        rgb_cache[img_abs_path] = None
                    else:
                        rgb_cache[img_abs_path] = rgb
                rgb = rgb_cache[img_abs_path]
                if rgb is None:
                    continue
                h, w, _ = rgb.shape

                u, v, depth = project_points_to_image(transformed, intrinsic_matrix, w2c)

                for k in range(transformed.shape[0]):
                    m = transformed[k]
                    if abs(m[0]) > 100000:
                        continue
                    dk = depth[k]
                    if dk <= 0:
                        continue
                    uk, vk = u[k], v[k]
                    if 0 < uk < w and 0 < vk < h:
                        b, g, r_rgb = rgb[vk, uk]
                        error = random.uniform(0, 1)
                        fout.write(
                            f"{point_id} {m[0]:.3f} {m[1]:.3f} {m[2]:.3f} "
                            f"{int(b)} {int(g)} {int(r_rgb)} {error:.3f} "
                            f"1 1 2 2 {random.randint(1, 300)} {random.randint(1, 2000)}\n"
                        )
                        point_id += 1
                        n_written += 1

    print(f"[info] processed {n_frames} lidar frames")
    print(f"[info] wrote {n_written} lidar points to {points3D_txt_path}")

    # verify by re-reading
    lidar_points = read_points3D_text(points3D_txt_path)
    print(f"[info] re-read {len(lidar_points)} points from {points3D_txt_path}")

    if args.export_ply:
        if not lidar_points:
            print("[warn] no points to write to ply; skipping")
        else:
            xyz = np.array([p.xyz for p in lidar_points.values()], dtype=np.float64)
            rgb = np.array([p.rgb for p in lidar_points.values()], dtype=np.float64) / 255.0
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)
            pcd.colors = o3d.utility.Vector3dVector(rgb)
            o3d.io.write_point_cloud(points3D_ply_path, pcd, write_ascii=False)
            print(f"[info] wrote {len(lidar_points)} points to {points3D_ply_path}")


if __name__ == "__main__":
    main()
