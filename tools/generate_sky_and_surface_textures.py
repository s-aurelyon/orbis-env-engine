#!/usr/bin/env python3
"""
Generates painterly Genshin Impact / DragonSword-style supporting textures:
1. sky_cloud_cards_rgba.png (1024x1024 2x2 atlas of luminous cumulus cloud cards)
2. stylized_bark.png (512x512 seamless stylized tree bark texture)
3. stylized_stone.png (512x512 seamless painterly ancient ruin stone & cliff texture)
"""

import math
import os
import random
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_TEX_DIR = os.path.join(REPO_ROOT, "public", "assets", "textures")
os.makedirs(OUT_TEX_DIR, exist_ok=True)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_col(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(lerp(c1[i], c2[i], t))) for i in range(len(c1)))


def paint_cloud_card(canvas, box, seed=1, style="tower"):
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = x0 + w * 0.5, y0 + h * 0.56

    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    if style == "tower":
        puffs = [
            (-0.26, 0.14, 0.16), (-0.10, 0.16, 0.19), (0.09, 0.16, 0.19), (0.26, 0.14, 0.15),
            (-0.18, 0.02, 0.17), (0.00, 0.00, 0.21), (0.18, 0.03, 0.16),
            (-0.08, -0.14, 0.16), (0.07, -0.11, 0.15),
            (0.00, -0.24, 0.12),
        ]
    elif style == "wide":
        puffs = [
            (-0.31, 0.10, 0.13), (-0.18, 0.11, 0.17), (-0.02, 0.10, 0.19), (0.15, 0.11, 0.17), (0.30, 0.10, 0.12),
            (-0.22, -0.02, 0.14), (-0.06, -0.06, 0.17), (0.11, -0.04, 0.15),
            (-0.01, -0.14, 0.12),
        ]
    elif style == "wisp":
        puffs = [
            (-0.30, 0.08, 0.11), (-0.16, 0.04, 0.14), (0.0, 0.02, 0.16), (0.16, 0.05, 0.14), (0.29, 0.08, 0.10),
            (-0.07, -0.07, 0.12), (0.08, -0.05, 0.11),
        ]
    else:
        puffs = [
            (-0.22, 0.14, 0.16), (0.0, 0.14, 0.20), (0.22, 0.12, 0.16),
            (-0.14, -0.02, 0.17), (0.12, -0.04, 0.18),
            (0.02, -0.18, 0.15),
        ]

    # Cool blue-lavender base shadow + warm sunlit cream-white top puffs
    shadow_col = (168, 198, 232)
    mid_col = (232, 240, 248)
    sun_col = (255, 252, 242)
    gold_rim = (255, 244, 214)

    # Render RGB on a luminous cloud-colored background so GaussianBlur never pulls black fringe
    rgb_layer = Image.new("RGB", canvas.size, mid_col)
    alpha_mask = Image.new("L", canvas.size, 0)
    rgb_draw = ImageDraw.Draw(rgb_layer)
    mask_draw = ImageDraw.Draw(alpha_mask)

    # 1) Soft shadow silhouette base
    for px, py, pr in puffs:
        rx = pr * w * 1.06
        ry = pr * h * 0.90
        ex = cx + px * w
        ey = cy + py * h + h * 0.02
        rgb_draw.ellipse((ex - rx, ey - ry, ex + rx, ey + ry), fill=shadow_col)
        mask_draw.ellipse((ex - rx, ey - ry, ex + rx, ey + ry), fill=255)

    # 2) Painterly scalloped mid-volume
    for px, py, pr in puffs:
        for _ in range(5):
            ox = rng.uniform(-0.04, 0.04) * w
            oy = rng.uniform(-0.04, 0.02) * h
            rx = pr * w * rng.uniform(0.75, 0.98)
            ry = pr * h * rng.uniform(0.70, 0.90)
            ex = cx + px * w + ox
            ey = cy + py * h + oy - h * 0.015
            t_height = max(0.0, min(1.0, 0.5 - py * 1.8))
            col = lerp_col(mid_col, sun_col, t_height)
            rgb_draw.ellipse((ex - rx, ey - ry, ex + rx, ey + ry), fill=col)
            mask_draw.ellipse((ex - rx, ey - ry, ex + rx, ey + ry), fill=255)

    # 3) Sunlit warm crown highlights on upper-left of puffs
    for px, py, pr in puffs:
        if py < 0.12:
            rx = pr * w * 0.72
            ry = pr * h * 0.62
            ex = cx + px * w - w * 0.018
            ey = cy + py * h - h * 0.032
            col = gold_rim if py < -0.04 else sun_col
            rgb_draw.ellipse((ex - rx, ey - ry, ex + rx, ey + ry), fill=col)

    rgb_layer = rgb_layer.filter(ImageFilter.GaussianBlur(radius=6.0))
    alpha_mask = alpha_mask.filter(ImageFilter.GaussianBlur(radius=4.0))
    layer = rgb_layer.convert("RGBA")
    layer.putalpha(alpha_mask)
    canvas.alpha_composite(layer)


def generate_clouds():
    S = 2048
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    half = S // 2
    pad = 48
    paint_cloud_card(img, (pad, pad, half - pad, half - pad), seed=1, style="tower")
    paint_cloud_card(img, (half + pad, pad, S - pad, half - pad), seed=2, style="wide")
    paint_cloud_card(img, (pad, half + pad, half - pad, S - pad), seed=3, style="wisp")
    paint_cloud_card(img, (half + pad, half + pad, S - pad, S - pad), seed=4, style="billow")
    out = img.resize((1024, 1024), Image.Resampling.LANCZOS)
    path = os.path.join(OUT_TEX_DIR, "sky_cloud_cards_rgba.png")
    out.save(path)
    print("Saved", path)


def generate_bark():
    S = 512
    img = Image.new("RGB", (S, S), (104, 78, 58))
    draw = ImageDraw.Draw(img)
    rng = random.Random(77)

    # Stylized painterly vertical bark grooves (tileable vertically & horizontally)
    for _ in range(140):
        x = rng.uniform(0, S)
        y = rng.uniform(0, S)
        bh = rng.uniform(60, 190)
        bw = rng.uniform(6, 18)
        tone = rng.choice([(76, 54, 40), (92, 68, 50), (124, 96, 70), (138, 108, 78)])
        for dx in (-S, 0, S):
            for dy in (-S, 0, S):
                pts = [
                    (x + dx, y + dy),
                    (x + dx + bw * 0.6, y + dy + bh * 0.35),
                    (x + dx + bw * 0.2, y + dy + bh * 0.72),
                    (x + dx - bw * 0.3, y + dy + bh),
                    (x + dx - bw * 0.7, y + dy + bh * 0.6),
                    (x + dx - bw * 0.4, y + dy + bh * 0.25),
                ]
                draw.polygon(pts, fill=tone)

    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    path = os.path.join(OUT_TEX_DIR, "stylized_bark.png")
    img.save(path)
    print("Saved", path)


def generate_stone():
    S = 512
    img = Image.new("RGB", (S, S), (168, 174, 168))
    draw = ImageDraw.Draw(img)
    rng = random.Random(88)

    # Painterly limestone/granite facets for ancient ruins & cliffs
    for _ in range(220):
        x = rng.uniform(0, S)
        y = rng.uniform(0, S)
        rx = rng.uniform(18, 64)
        ry = rng.uniform(12, 40)
        tone = rng.choice([
            (142, 150, 148),
            (158, 166, 162),
            (182, 186, 178),
            (196, 198, 188),
            (126, 138, 136),
        ])
        for dx in (-S, 0, S):
            for dy in (-S, 0, S):
                pts = [
                    (x + dx - rx * 0.5, y + dy - ry * 0.3),
                    (x + dx + rx * 0.3, y + dy - ry * 0.5),
                    (x + dx + rx * 0.6, y + dy + ry * 0.2),
                    (x + dx - rx * 0.2, y + dy + ry * 0.5),
                ]
                draw.polygon(pts, fill=tone)

    # Subtle cracks
    for _ in range(36):
        x = rng.uniform(0, S)
        y = rng.uniform(0, S)
        pts = [(x, y)]
        for _ in range(4):
            x += rng.uniform(-35, 35)
            y += rng.uniform(-22, 22)
            pts.append((x, y))
        draw.line(pts, fill=(104, 114, 116), width=2)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    path = os.path.join(OUT_TEX_DIR, "stylized_stone.png")
    img.save(path)
    print("Saved", path)


if __name__ == "__main__":
    generate_clouds()
    generate_bark()
    generate_stone()
