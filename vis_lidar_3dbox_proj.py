#!/usr/bin/env python3
"""将 top_center_lidar 点云与 3D box (ego 及场景 tracks) 投影到 center_camera_fov30 图像。

数据布局 ( SenseCore pilotGtParser / pvbGt / plannerGt ):
  scene_root/pilotGtParser/lidar/top_center_lidar/<ts>.pcd
  scene_root/pilotGtParser/camera/center_camera_fov30/<ts>.jpg
  scene_root/pvbGt/gt.jsonl                       # 每帧 sensor extrinsic (4x4, T_ego_sensor)
  scene_root/plannerGt/unisceneproto.json         # tracks (3D box) + cameras/lidars 标定

约定: gt.jsonl 中的 extrinsic 为 T_ego_sensor, 即 p_ego = T_ego_sensor @ p_sensor。
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


# ----------------------------- IO helpers ----------------------------- #

def load_gt_frame(gt_jsonl_path: str, frame_idx: int) -> dict:
    with open(gt_jsonl_path, "r") as f:
        for i, line in enumerate(f):
            if i == frame_idx:
                return json.loads(line)
    raise IndexError(f"frame {frame_idx} out of range")


def load_uniscene(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def load_lidar_pcd(pcd_path: str) -> np.ndarray:
    """返回 (N,4) [x,y,z,intensity] - lidar 坐标系下。"""
    pcd = o3d.io.read_point_cloud(pcd_path)
    pts = np.asarray(pcd.points, dtype=np.float64)  # (N,3)
    # intensity 字段需要单独读
    # open3d 默认不会读自定义字段；用 read_point_cloud 时 colors 为空。
    # 我们再读一次 binary 中的 intensity（若需要），此处先用 0。
    intensity = np.zeros((pts.shape[0], 1), dtype=np.float64)
    # 尝试从 pcd 文件直接解析 intensity
    try:
        import struct
        with open(pcd_path, "rb") as f:
            header = {}
            while True:
                line = f.readline().decode("ascii", errors="replace").strip()
                if line.startswith("#") or not line:
                    continue
                if line == "DATA binary_compressed" or line == "DATA binary":
                    data_section = line
                    break
                k, v = line.split(" ", 1)
                header[k] = v
            fields = header["FIELDS"].split()
            sizes = list(map(int, header["SIZE"].split()))
            types = header["TYPE"].split()
            counts = list(map(int, header["COUNT"].split()))
            n_points = int(header["POINTS"])
            point_size = sum(s * c for s, c in zip(sizes, counts))
            raw = f.read(point_size * n_points)
            if data_section == "DATA binary_compressed":
                import lz4.block
                compressed_size = int.from_bytes(raw[:4], "little")
                uncompressed_size = int.from_bytes(raw[4:8], "little")
                compressed = raw[8:8 + compressed_size]
                buf = lz4.block.decompress(compressed, uncompressed_size=uncompressed_size)
            else:
                buf = raw
            # 按列组织 (binary_compressed 是 column-major / ldb)
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, n_points)  # (point_size_bytes, N) for compressed
            # 按 field offset 抽取
            dtype_list = []
            for fname, s, t in zip(fields, sizes, types):
                np_dtype = {"F": "f4", "U": "u4", "I": "i4"}.get(t, "f4")
                dtype_list.append((fname, np_dtype, s // np.dtype(np_dtype).itemsize))
            # 解析 intensity
            offset = 0
            col_idx = {}
            cur = 0
            for fname, s in zip(fields, sizes):
                col_idx[fname] = (cur, s)
                cur += s
            if "intensity" in col_idx:
                o, s = col_idx["intensity"]
                # 取对应行
                intensity = arr[o:o + s].view(np.float32).astype(np.float64).reshape(-1, 1)
            # 用更稳健方式重新解析 xyz 也行，但 o3d 已经给了，跳过。
    except Exception as e:
        print(f"[warn] parse intensity failed: {e}", file=sys.stderr)

    return np.hstack([pts, intensity])  # (N,4)


# ----------------------------- geometry ----------------------------- #

def mat_from_json(extrinsic_list) -> np.ndarray:
    """4x4 list -> np.float64 4x4."""
    T = np.array(extrinsic_list, dtype=np.float64)
    assert T.shape == (4, 4)
    return T


def lidar_to_camera(T_ego_lidar: np.ndarray, T_ego_cam: np.ndarray) -> np.ndarray:
    """p_cam = inv(T_ego_cam) @ T_ego_lidar @ p_lidar."""
    return np.linalg.inv(T_ego_cam) @ T_ego_lidar


def project_points(pts_cam: np.ndarray, K: np.ndarray, dist: np.ndarray,
                   img_w: int, img_h: int) -> tuple:
    """投影 3D 相机坐标点 -> 像素 (含畸变)。返回 uv (N,2), mask (N,)。

    使用 cv2.projectPoints，dist 长度 4 视作 (k1,k2,p1,p2) 普通针孔模型；
    长度 5 视作 (k1,k2,p1,p2,k3)。
    """
    valid = pts_cam[:, 2] > 0.5  # 前向点
    uv = np.full((pts_cam.shape[0], 2), -1.0)
    if not np.any(valid):
        return uv, valid
    p = pts_cam[valid].astype(np.float64).reshape(-1, 1, 3)
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    # cv2.projectPoints 接受 4/5/8/12/14 参数畸变模型
    img_pts, _ = cv2.projectPoints(p, rvec, tvec, K, dist.reshape(-1, 1))
    uv_valid = img_pts.reshape(-1, 2)
    uv[valid, 0] = uv_valid[:, 0]
    uv[valid, 1] = uv_valid[:, 1]
    in_img = (uv[:, 0] >= 0) & (uv[:, 0] < img_w) & (uv[:, 1] >= 0) & (uv[:, 1] < img_h)
    return uv, in_img


def box_corners_ego(cx: float, cy: float, cz: float,
                    length: float, width: float, height: float,
                    heading: float) -> np.ndarray:
    """返回 8 个角点 (8,3) - ego 坐标系。heading 绕 z 轴。"""
    dx, dy, dz = length / 2.0, width / 2.0, height / 2.0
    x = np.array([+dx, +dx, -dx, -dx, +dx, +dx, -dx, -dx])
    y = np.array([+dy, -dy, -dy, +dy, +dy, -dy, -dy, +dy])
    z = np.array([+dz, +dz, +dz, +dz, -dz, -dz, -dz, -dz])
    c, s = np.cos(heading), np.sin(heading)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pts = np.stack([x, y, z], axis=1)
    pts = pts @ Rz.T + np.array([cx, cy, cz])
    return pts


def draw_box(img, corners_img, color=(0, 255, 0), thickness=4):
    """corners_img: (8,2) 像素坐标。按车辆 8 角点连接。"""
    # 底面 0,1,2,3 ; 顶面 4,5,6,7 (按 box_corners_ego 顺序)
    # 顺序: +x+y+z, +x-y+z, -x-y+z, -x+y+z, +x+y-z, +x-y-z, -x-y-z, -x+y-z
    bottom = [0, 1, 2, 3, 0]
    top = [4, 5, 6, 7, 4]
    pillars = [(0, 4), (1, 5), (2, 6), (3, 7)]
    for a, b in zip(bottom[:-1], bottom[1:]):
        cv2.line(img, tuple(corners_img[a].astype(int)), tuple(corners_img[b].astype(int)), color, thickness)
    for a, b in zip(top[:-1], top[1:]):
        cv2.line(img, tuple(corners_img[a].astype(int)), tuple(corners_img[b].astype(int)), color, thickness)
    for a, b in pillars:
        cv2.line(img, tuple(corners_img[a].astype(int)), tuple(corners_img[b].astype(int)), color, thickness)


# ----------------------------- main ----------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="/mnt/iag/yuanweizhong/datasets/2026_04_17_12_12_37_scene")
    ap.add_argument("--camera", default="center_camera_fov30")
    ap.add_argument("--lidar", default="top_center_lidar")
    ap.add_argument("--frame", type=int, default=0, help="gt.jsonl 帧索引")
    ap.add_argument("--out", default="/mnt/iag/yuanweizhong/code/vis_lidar_3dbox_proj_out")
    ap.add_argument("--max-depth", type=float, default=80.0, help="点云深度上限 (m)")
    args = ap.parse_args()

    scene = Path(args.scene)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 读取 gt.jsonl 帧
    frame = load_gt_frame(str(scene / "pvbGt" / "gt.jsonl"), args.frame)
    cam_info = frame["sensors"]["cameras"][args.camera]
    lidar_info = frame["sensors"]["lidar"][args.lidar]

    K = np.array(cam_info["camera_intrinsic"], dtype=np.float64)
    dist = np.array(cam_info["camera_dist"], dtype=np.float64).reshape(-1)
    T_ego_cam = np.linalg.inv(mat_from_json(cam_info["extrinsic"]))
    T_ego_lidar = mat_from_json(lidar_info["extrinsic"])
    # T_ego_lidar = np.eye(4)
    T_cam_lidar = lidar_to_camera(T_ego_lidar, (T_ego_cam))

    img_path = scene / "pilotGtParser" / cam_info["data_path"]
    if not img_path.exists():
        # 回退到 3dgs_format_v1 (但尺寸不同，需要缩放)
        ts_sec = cam_info["timestamp"] / 1000.0
        cand = scene / "3dgs_format_v1" / "images" / args.camera / f"{int(round(ts_sec))}.jpg"
        if cand.exists():
            img_path = cand
        else:
            raise FileNotFoundError(f"image not found: {img_path}")
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"cannot read image: {img_path}")
    H, W = img.shape[:2]

    # 若用 3dgs 缩放图，调整 K
    orig_w, orig_h = 3840, 2160
    if W != orig_w or H != orig_h:
        sx, sy = W / orig_w, H / orig_h
        K = K.copy()
        K[0, 0] *= sx; K[0, 2] *= sx
        K[1, 1] *= sy; K[1, 2] *= sy
        print(f"[info] image resized to {W}x{H}, K rescaled: sx={sx:.4f}, sy={sy:.4f}")

    print(f"[info] frame {args.frame}, ts={frame['timestamp']}")
    print(f"[info] image: {img_path} ({W}x{H})")
    print(f"[info] K=\n{K}")
    print(f"[info] dist={dist}")
    print(f"[info] T_cam_lidar=\n{T_cam_lidar}")

    # 2. 读取 lidar 点云
    pcd_path = scene / "pilotGtParser" / lidar_info["data_path"]
    pts_lidar = load_lidar_pcd(str(pcd_path))  # (N,4)
    print(f"[info] lidar points: {pts_lidar.shape[0]}")

    # 3. 投影
    N = pts_lidar.shape[0]
    pts_h = np.hstack([pts_lidar[:, :3], np.ones((N, 1))])
    pts_cam = (T_cam_lidar @ pts_h.T).T[:, :3]
    uv, mask = project_points(pts_cam, K, dist, W, H)
    depth = pts_cam[:, 2]
    print(f"[info] projected in-image points: {int(mask.sum())} / {N}")

    # 4. 画点云
    img_pts = img.copy()
    d = depth[mask]
    d_norm = np.clip(d / args.max_depth, 0, 1)
    radius = 4
    # 颜色: 近红远蓝 (BGR)
    for i, idx in enumerate(np.where(mask)[0]):
        t = d_norm[i]
        b = int(255 * (1 - t))      # 近 -> 黄/红
        g = int(255 * (1 - abs(t - 0.5) * 2))
        r = int(255 * t)
        cv2.circle(img_pts, (int(uv[idx, 0]), int(uv[idx, 1])), radius, (b, g, r), -1)

    cv2.imwrite(str(out_dir / f"lidar_proj_{args.camera}_f{args.frame}.jpg"), img_pts,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[out] lidar projection -> {out_dir / f'lidar_proj_{args.camera}_f{args.frame}.jpg'}")

    # 5. 3D box: 从 unisceneproto.json 取对应 timestamp 的 track states
    uni = load_uniscene(str(scene / "plannerGt" / "unisceneproto.json"))
    ts_target = frame["timestamp"] / 1e9  # ns -> s
    tracks = uni.get("tracks", [])
    print(f"[info] uniscene tracks: {len(tracks)}, target ts={ts_target:.6f}")

    img_box = img.copy()
    n_drawn = 0
    for tr in tracks:
        if tr["object_id"] == uni.get("sdc_track_index", 0):
            # ego 车 box (画自车框)
            color = (0, 0, 255)  # 红
            label = "ego"
        else:
            color = (0, 255, 0)
            label = f"id{tr['object_id']}"
        # 取最近 state
        states = tr["object_states"]
        st = min(states, key=lambda s: abs(s["timestamp"] - ts_target))
        if not st.get("valid", True):
            continue
        # ego 坐标系下的 box 中心: track 在 ego/global? unisceneproto coordinate_system=1 通常为 ego-relative
        cx, cy, cz = st["center_x"], st["center_y"], st.get("center_z", 0.0)
        L, Wd, Hh = st["length"], st["width"], st["height"]
        heading = st["heading"]
        # 把 box 中心 z 抬到地面以上 Hh/2 (如果 center_z=0 表示地面)
        if abs(cz) < 1e-3:
            cz = Hh / 2.0
        corners_ego = box_corners_ego(cx, cy, cz, L, Wd, Hh, heading)  # (8,3)
        corners_h = np.hstack([corners_ego, np.ones((8, 1))])
        corners_cam = (np.linalg.inv(T_ego_cam) @ corners_h.T).T[:, :3]
        uv_box, m = project_points(corners_cam, K, dist, W, H)
        if m.sum() < 2:
            continue
        draw_box(img_box, uv_box, color=color, thickness=6)
        # 标签
        center_uv, _ = project_points(corners_cam.mean(axis=0, keepdims=True), K, dist, W, H)
        if np.all(center_uv >= 0):
            cv2.putText(img_box, label, (int(center_uv[0, 0]) - 30, int(center_uv[0, 1]) - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        n_drawn += 1
        print(f"  -> draw {label}: center=({cx:.2f},{cy:.2f},{cz:.2f}) LWH=({L:.2f},{Wd:.2f},{Hh:.2f}) h={heading:.2f}")

    cv2.imwrite(str(out_dir / f"box_proj_{args.camera}_f{args.frame}.jpg"), img_box,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[info] drawn {n_drawn} boxes")
    print(f"[out] box projection -> {out_dir / f'box_proj_{args.camera}_f{args.frame}.jpg'}")

    # 6. 合并图 (lidar + box)
    img_both = img_pts.copy()
    for tr in tracks:
        if tr["object_id"] == uni.get("sdc_track_index", 0):
            color = (0, 0, 255); label = "ego"
        else:
            color = (0, 255, 0); label = f"id{tr['object_id']}"
        states = tr["object_states"]
        st = min(states, key=lambda s: abs(s["timestamp"] - ts_target))
        if not st.get("valid", True):
            continue
        cx, cy, cz = st["center_x"], st["center_y"], st.get("center_z", 0.0)
        L, Wd, Hh = st["length"], st["width"], st["height"]
        heading = st["heading"]
        if abs(cz) < 1e-3:
            cz = Hh / 2.0
        corners_ego = box_corners_ego(cx, cy, cz, L, Wd, Hh, heading)
        corners_h = np.hstack([corners_ego, np.ones((8, 1))])
        corners_cam = (np.linalg.inv(T_ego_cam) @ corners_h.T).T[:, :3]
        uv_box, m = project_points(corners_cam, K, dist, W, H)
        if m.sum() < 2:
            continue
        draw_box(img_both, uv_box, color=color, thickness=6)
    cv2.imwrite(str(out_dir / f"lidar_box_proj_{args.camera}_f{args.frame}.jpg"), img_both,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[out] combined -> {out_dir / f'lidar_box_proj_{args.camera}_f{args.frame}.jpg'}")


if __name__ == "__main__":
    main()
