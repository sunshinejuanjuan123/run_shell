#!/usr/bin/env python3
"""将 mask_combine 以颜色+透明度叠加到 images 上，可视化 mask 质量。

用法:
    # 默认: 所有相机, 每相机均匀采样 8 帧, 红色半透明叠加, 同时生成总览大图
    python vis_mask_overlay.py \
        --root /mnt/iag/yuanweizhong/datasets/2026_04_17_12_12_37_scene/3dgs_format_v1

    # 指定相机/帧数/颜色/透明度
    python vis_mask_overlay.py --root <ROOT> --cam center_camera_fov30 \
        --num 16 --color 0 255 0 --alpha 0.4

    # 处理全部帧(不采样)
    python vis_mask_overlay.py --root <ROOT> --num -1

输出:
    <ROOT>/mask_overlay_vis/<cam>/<frame>.jpg   单帧叠加图(左原图 | 右叠加)
    <ROOT>/mask_overlay_vis/_overview.jpg       总览大图(行=相机, 列=采样帧)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load_image(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def overlay_mask(image: np.ndarray, mask: np.ndarray,
                 color: tuple, alpha: float) -> np.ndarray:
    """将二值 mask 区域以 color/alpha 叠加到 image 上。"""
    img = image.astype(np.float32)
    m = (mask > 0).astype(np.float32)[..., None]
    rgb = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    out = img * (1 - alpha * m) + rgb * (alpha * m)
    return np.clip(out, 0, 255).astype(np.uint8)


def hconcat(images: list[np.ndarray], gap: int = 4,
            bg: int = 0) -> np.ndarray:
    """横向拼接等高图, 中间留 gap。"""
    h = max(im.shape[0] for im in images)
    w = sum(im.shape[1] for im in images) + gap * (len(images) - 1)
    canvas = np.full((h, w, 3), bg, dtype=np.uint8)
    x = 0
    for im in images:
        canvas[:, x:x + im.shape[1]] = im
        x += im.shape[1] + gap
    return canvas


def vconcat(images: list[np.ndarray], gap: int = 4,
            bg: int = 0) -> np.ndarray:
    """纵向拼接等宽图, 中间留 gap。"""
    w = max(im.shape[1] for im in images)
    h = sum(im.shape[0] for im in images) + gap * (len(images) - 1)
    canvas = np.full((h, w, 3), bg, dtype=np.uint8)
    y = 0
    for im in images:
        canvas[y:y + im.shape[0]] = im
        y += im.shape[0] + gap
    return canvas


def sample_frames(frames: list[str], num: int) -> list[str]:
    if num < 0 or num >= len(frames):
        return frames
    if num <= 0:
        return []
    idx = np.linspace(0, len(frames) - 1, num).round().astype(int)
    idx = sorted(set(idx.tolist()))
    return [frames[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="3dgs_format_v1 根目录")
    ap.add_argument("--cam", default="all", help="相机名, 默认 all")
    ap.add_argument("--num", type=int, default=8,
                    help="每相机均匀采样帧数, -1 表示全部")
    ap.add_argument("--color", type=int, nargs=3, default=[255, 0, 0],
                    help="叠加颜色 RGB, 默认 255 0 0 (红)")
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="叠加透明度 0-1, 默认 0.5")
    ap.add_argument("--overview", type=int, default=1,
                    help="是否生成总览大图 1/0, 默认 1")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="输出缩放比例, 默认 1.0")
    args = ap.parse_args()

    root = Path(args.root)
    img_dir = root / "images"
    mask_dir = root / "mask_combine"
    out_dir = root / "mask_overlay_vis"
    out_dir.mkdir(exist_ok=True)

    if args.cam == "all":
        cams = sorted([d.name for d in img_dir.iterdir() if d.is_dir()])
    else:
        cams = [args.cam]

    color = tuple(args.color)
    overview_rows: list[np.ndarray] = []
    overview_labels: list[str] = []

    for cam in cams:
        idir = img_dir / cam
        mdir = mask_dir / cam
        if not idir.exists() or not mdir.exists():
            print(f"[skip] {cam}: 目录不存在", file=sys.stderr)
            continue

        frames = sorted(f.stem for f in idir.glob("*.jpg"))
        sampled = sample_frames(frames, args.num)
        print(f"[{cam}] 共 {len(frames)} 帧, 采样 {len(sampled)} 帧")

        odir = out_dir / cam
        odir.mkdir(exist_ok=True)

        row_panels: list[np.ndarray] = []
        for stem in sampled:
            ipath = idir / f"{stem}.jpg"
            mpath = mdir / f"{stem}.png"
            if not mpath.exists():
                print(f"  [warn] 缺 mask: {mpath}", file=sys.stderr)
                continue
            img = load_image(str(ipath))
            msk = np.array(Image.open(str(mpath)))
            if msk.ndim == 3:
                msk = msk[..., 0]
            ov = overlay_mask(img, msk, color, args.alpha)
            panel = hconcat([img, ov], gap=6, bg=255)
            if args.scale != 1.0:
                nh = int(panel.shape[0] * args.scale)
                nw = int(panel.shape[1] * args.scale)
                panel = np.array(
                    Image.fromarray(panel).resize((nw, nh),
                                                  Image.LANCZOS))
            Image.fromarray(panel).save(str(odir / f"{stem}.jpg"))
            row_panels.append(panel)

        if args.overview and row_panels:
            # 等高拼接为一行
            h = min(p.shape[0] for p in row_panels)
            row = hconcat([
                np.array(Image.fromarray(p).resize(
                    (int(p.shape[1] * h / p.shape[0]), h),
                    Image.LANCZOS)) for p in row_panels
            ], gap=8, bg=255)
            overview_rows.append(row)
            overview_labels.append(cam)

    if args.overview and overview_rows:
        # 等宽拼接各相机行
        w = min(r.shape[1] for r in overview_rows)
        rows = [
            np.array(Image.fromarray(r).resize(
                (w, int(r.shape[0] * w / r.shape[1])),
                Image.LANCZOS)) for r in overview_rows
        ]
        grid = vconcat(rows, gap=10, bg=255)
        # 加上相机标签列
        label_w = 220
        labels = np.full((grid.shape[0], label_w, 3), 255, dtype=np.uint8)
        y = 0
        from PIL import ImageDraw, ImageFont
        li = Image.fromarray(labels)
        draw = ImageDraw.Draw(li)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/dejavu/DejaVuSans.ttf", 24)
        except Exception:
            font = ImageFont.load_default()
        for lab, r in zip(overview_labels, rows):
            draw.text((10, y + r.shape[0] // 2 - 12), lab, fill=0, font=font)
            y += r.shape[0] + 10
        labels = np.array(li)
        final = hconcat([labels, grid], gap=0, bg=255)
        opath = out_dir / "_overview.jpg"
        Image.fromarray(final).save(str(opath), quality=90)
        print(f"\n总览图: {opath}")
        print(f"  尺寸: {final.shape[1]} x {final.shape[0]}")

    print(f"\n叠加图输出目录: {out_dir}")
    print(f"  颜色: RGB{color}, 透明度: {args.alpha}")


if __name__ == "__main__":
    main()
