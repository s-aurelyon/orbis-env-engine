#!/usr/bin/env python3
"""
Procedurally paints stylized anime foliage card atlases (Genshin Impact / DragonSword style)
with true RGBA alpha channels for 3D game engine billboard/crossed-card foliage systems,
plus labeled dark-backdrop preview sheets for visual inspection.
"""

import math
import os
import random
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "docs")
WS_ASSETS_DIR = os.path.join(REPO_ROOT, "public", "assets", "textures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(WS_ASSETS_DIR, exist_ok=True)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(lerp(c1[i], c2[i], t))) for i in range(len(c1)))


def multi_ramp(colors, t):
    t = max(0.0, min(1.0, t))
    n = len(colors) - 1
    scaled = t * n
    idx = min(int(scaled), n - 1)
    frac = scaled - idx
    return lerp_color(colors[idx], colors[idx + 1], frac)


def rot_pt(x, y, cx, cy, angle):
    ca, sa = math.cos(angle), math.sin(angle)
    dx, dy = x - cx, y - cy
    return cx + dx * ca - dy * sa, cy + dx * sa + dy * ca


def leaf_polygon(cx, cy, length, width, angle, curl=0.0, pointed=1.0, steps=14):
    """Generate an organic anime-style leaf polygon with subtle curvature."""
    pts_left = []
    pts_right = []
    for i in range(steps + 1):
        t = i / steps
        # Teardrop / ovate stylized leaf profile
        w_profile = math.sin(math.pi * (t ** (0.72 if pointed > 0.5 else 0.9)))
        if pointed > 0.8:
            w_profile *= (1.0 - 0.18 * t)
        w = width * 0.5 * w_profile
        lx = (t - 0.5) * length
        bend = curl * (t - 0.5) ** 2 * length * 0.35
        pts_left.append(rot_pt(cx + lx, cy - w + bend, cx, cy, angle))
        pts_right.append(rot_pt(cx + lx, cy + w + bend, cx, cy, angle))
    return pts_left + list(reversed(pts_right))


def maple_leaf_polygon(cx, cy, size, angle):
    """5-lobed stylized anime maple/fantasy autumn leaf."""
    # Polar shape with 5 lobes
    pts = []
    steps = 40
    for i in range(steps):
        theta = (i / steps) * 2 * math.pi
        # Base radius modulated by 5 lobes pointing mostly upward/outward
        a = theta - math.pi * 0.5
        lobe = (
            0.55
            + 0.42 * max(0.0, math.cos(2.5 * a)) ** 1.4
            + 0.15 * math.cos(5.0 * a)
        )
        # Stem notch at bottom
        if abs(math.atan2(math.sin(a - math.pi), math.cos(a - math.pi))) < 0.45:
            lobe *= 0.42
        r = size * 0.5 * lobe
        px = cx + r * math.cos(theta)
        py = cy + r * math.sin(theta)
        pts.append(rot_pt(px, py, cx, cy, angle))
    return pts


def draw_cel_leaf(draw, poly, base_col, hi_col, edge_col=None, highlight_shift=0.0):
    """Draw a crisp stylized leaf with optional soft rim/vein highlight."""
    draw.polygon(poly, fill=base_col)
    if edge_col:
        draw.line(poly + [poly[0]], fill=edge_col, width=2)
    if highlight_shift > 0 and len(poly) >= 8:
        # Subtle inner sunlit facet on upper half
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        inner = [
            (lerp(cx, p[0], 0.58), lerp(cy - highlight_shift, p[1], 0.58))
            for p in poly[: len(poly) // 2 + 1]
        ]
        if len(inner) >= 3:
            draw.polygon(inner, fill=hi_col)


def paint_broadleaf_cluster(img, box, palette, seed=1, shape="cloud", leaf_style="ovate"):
    """
    Paint a lush stylized tree canopy card (Genshin/Ghibli cloud-leaf cluster)
    within box=(x0, y0, x1, y1). Uses layered back-to-front directional shading
    so each card reads as a painterly sunlit foliage clump.
    """
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = x0 + w * 0.5, y0 + h * 0.52

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    # Sub-puffs forming an organic fluffy silhouette (like Genshin canopy clumps)
    if shape == "cloud":
        puffs = [
            (0.0, -0.14, 0.25),
            (-0.20, -0.02, 0.21),
            (0.21, -0.03, 0.22),
            (-0.11, 0.14, 0.20),
            (0.12, 0.13, 0.19),
            (0.0, 0.02, 0.26),
        ]
    elif shape == "autumn":
        puffs = [
            (-0.18, -0.12, 0.21),
            (0.16, -0.14, 0.22),
            (0.0, -0.02, 0.25),
            (-0.22, 0.08, 0.18),
            (0.22, 0.09, 0.19),
            (0.0, 0.16, 0.20),
        ]
    elif shape == "blossom":
        puffs = [
            (0.0, -0.16, 0.23),
            (-0.22, -0.04, 0.20),
            (0.22, -0.05, 0.20),
            (-0.12, 0.13, 0.20),
            (0.14, 0.12, 0.20),
            (0.0, 0.0, 0.24),
        ]
    else:
        puffs = [(0.0, 0.0, 0.28)]

    # Build list of individual leaves sorted back-to-front (bottom/dark to top/sunlit)
    leaves = []
    # Layer 0: deep interior core blobs to prevent ugly pinholes inside the cluster
    for px, py, pr in puffs:
        for _ in range(18):
            ang = rng.uniform(0, 2 * math.pi)
            rad = pr * w * (rng.random() ** 0.65)
            lx = cx + px * w + math.cos(ang) * rad
            ly = cy + py * h + math.sin(ang) * rad
            # Sun comes from upper-left (-0.35, -0.9)
            sun_score = (
                0.55
                - ((ly - cy) / (h * 0.42)) * 0.48
                - ((lx - cx) / (w * 0.45)) * 0.20
                + rng.uniform(-0.12, 0.12)
            )
            leaves.append((0, sun_score, lx, ly, ang, rng.uniform(0.11, 0.16) * w))

    # Layer 1: mid-body painterly leaves
    for px, py, pr in puffs:
        for _ in range(28):
            ang = rng.uniform(0, 2 * math.pi)
            rad = pr * w * (0.25 + 0.85 * (rng.random() ** 0.7))
            lx = cx + px * w + math.cos(ang) * rad
            ly = cy + py * h + math.sin(ang) * rad
            sun_score = (
                0.55
                - ((ly - cy) / (h * 0.40)) * 0.52
                - ((lx - cx) / (w * 0.45)) * 0.22
                + rng.uniform(-0.14, 0.14)
            )
            leaf_ang = math.atan2(ly - (cy + py * h), lx - (cx + px * w)) + rng.uniform(-0.55, 0.55)
            leaves.append((1, sun_score, lx, ly, leaf_ang, rng.uniform(0.09, 0.145) * w))

    # Layer 2: outer sunlit rim leaves & crisp silhouette breaks
    for px, py, pr in puffs:
        for _ in range(14):
            ang = rng.uniform(0, 2 * math.pi)
            rad = pr * w * rng.uniform(0.65, 1.15)
            lx = cx + px * w + math.cos(ang) * rad
            ly = cy + py * h + math.sin(ang) * rad
            sun_score = (
                0.62
                - ((ly - cy) / (h * 0.38)) * 0.55
                - ((lx - cx) / (w * 0.42)) * 0.24
                + rng.uniform(-0.08, 0.16)
            )
            leaf_ang = ang + rng.uniform(-0.4, 0.4)
            leaves.append((2, sun_score, lx, ly, leaf_ang, rng.uniform(0.075, 0.12) * w))

    # Sort so darker / lower leaves draw first, sunlit upper leaves draw on top
    leaves.sort(key=lambda item: (item[0], item[1]))

    for layer_idx, sun, lx, ly, lang, lsize in leaves:
        # Quantize slightly for crisp anime cel-shaded painterly bands
        cel_t = (math.floor(max(0.0, min(0.999, sun)) * 5.0) + 0.5 * (sun * 5.0 - math.floor(sun * 5.0))) / 5.0
        col = multi_ramp(palette, cel_t) + (255,)
        hi_col = multi_ramp(palette, min(1.0, cel_t + 0.22)) + (255,)
        edge_col = multi_ramp(palette, max(0.0, cel_t - 0.18)) + (220,)

        if leaf_style == "maple":
            poly = maple_leaf_polygon(lx, ly, lsize * 1.18, lang)
        elif leaf_style == "petal":
            poly = leaf_polygon(lx, ly, lsize * 1.05, lsize * 0.78, lang, curl=rng.uniform(-0.2, 0.2), pointed=0.35)
        else:
            poly = leaf_polygon(lx, ly, lsize * 1.25, lsize * 0.68, lang, curl=rng.uniform(-0.25, 0.25), pointed=1.0)

        draw_cel_leaf(
            draw,
            poly,
            col,
            hi_col,
            edge_col=edge_col if layer_idx >= 1 else None,
            highlight_shift=lsize * 0.12 if (layer_idx == 2 and sun > 0.58) else 0.0,
        )

    # For blossom cluster, sprinkle tiny warm-white flower centers and sunlit petal flecks
    if leaf_style == "petal":
        for _ in range(28):
            ang = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(0.05, 0.34) * w
            fx = cx + math.cos(ang) * rad
            fy = cy - 0.03 * h + math.sin(ang) * rad * 0.85
            r = rng.uniform(0.008, 0.015) * w
            draw.ellipse((fx - r, fy - r, fx + r, fy + r), fill=(255, 245, 200, 255))

    img.alpha_composite(layer)


def paint_pine_bough_card(img, box, seed=3):
    """Paint a stylized anime conifer/cypress bough fan card."""
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = x0 + w * 0.5, y0 + h * 0.52

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    palette = [
        (19, 64, 62),    # cool deep pine shadow
        (33, 102, 78),   # mid teal-green
        (68, 148, 86),   # vibrant jade green
        (132, 194, 88),  # sunlit lime-sage
        (206, 232, 128), # crisp warm rim tip
    ]

    # Subtle woody twig spine in center
    draw.line(
        [(cx, cy + h * 0.30), (cx, cy - h * 0.24)],
        fill=(78, 56, 42, 255),
        width=max(4, int(w * 0.018)),
    )

    # Sweeping fan sub-branches (tiered conifer silhouette)
    tiers = [
        (-0.24, 0.14, 7),
        (-0.12, 0.26, 11),
        (0.02, 0.34, 15),
        (0.16, 0.36, 15),
        (0.26, 0.24, 9),
    ]

    needles = []
    for ty, spread, count in tiers:
        for i in range(count):
            u = (i / max(1, count - 1)) * 2.0 - 1.0  # -1 to 1
            bx = cx + u * spread * w + rng.uniform(-0.02, 0.02) * w
            by = cy + ty * h + abs(u) * 0.05 * h + rng.uniform(-0.015, 0.015) * h
            # Fan outward and slightly downward/upward
            base_ang = -math.pi * 0.5 + u * 1.15 + rng.uniform(-0.18, 0.18)
            for k in range(5):
                sub_ang = base_ang + (k - 2) * 0.22 + rng.uniform(-0.06, 0.06)
                sun = 0.62 - (ty + 0.24) * 1.1 - abs(u) * 0.18 + (k == 2) * 0.12 + rng.uniform(-0.08, 0.1)
                nlen = rng.uniform(0.12, 0.19) * w * (1.0 - 0.18 * abs(u))
                needles.append((sun, bx, by, sub_ang, nlen))

    needles.sort(key=lambda item: item[0])
    for sun, bx, by, ang, nlen in needles:
        cel_t = max(0.0, min(1.0, sun))
        col = multi_ramp(palette, cel_t) + (255,)
        hi = multi_ramp(palette, min(1.0, cel_t + 0.25)) + (255,)
        edge = multi_ramp(palette, max(0.0, cel_t - 0.2)) + (210,)
        # Tapered needle cluster wedge
        mx = bx + math.cos(ang) * nlen * 0.45
        my = by + math.sin(ang) * nlen * 0.45
        poly = leaf_polygon(mx, my, nlen, nlen * 0.34, ang, curl=rng.uniform(-0.15, 0.15), pointed=1.0)
        draw_cel_leaf(draw, poly, col, hi, edge_col=edge, highlight_shift=nlen * 0.06 if cel_t > 0.6 else 0.0)

    img.alpha_composite(layer)


def draw_curved_blade(draw, bx, by, height, width, lean, base_col, tip_col, steps=16):
    """Draw a smooth painterly tapered grass blade with vertical color ramp."""
    for i in range(steps):
        t0 = i / steps
        t1 = (i + 1) / steps
        # Quadratic curve for natural wind bend
        x0 = bx + lean * (t0 ** 1.8)
        y0 = by - height * t0
        x1 = bx + lean * (t1 ** 1.8)
        y1 = by - height * t1

        w0 = width * 0.5 * ((1.0 - t0) ** 0.85)
        w1 = width * 0.5 * ((1.0 - t1) ** 0.85)

        # Normal perpendicular to blade direction
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy) + 1e-6
        nx, ny = -dy / seg_len, dx / seg_len

        poly = [
            (x0 - nx * w0, y0 - ny * w0),
            (x0 + nx * w0, y0 + ny * w0),
            (x1 + nx * w1, y1 + ny * w1),
            (x1 - nx * w1, y1 - ny * w1),
        ]
        col = lerp_color(base_col, tip_col, (t0 + t1) * 0.5) + (255,)
        draw.polygon(poly, fill=col)


def paint_grass_tuft(img, box, style="meadow", seed=10):
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, base_y = x0 + w * 0.5, y1 - h * 0.10

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    if style == "windswept":
        count = 18
        base_cols = [(38, 108, 56), (48, 128, 62)]
        tip_cols = [(164, 218, 76), (210, 236, 108)]
        wind_bias = 0.14 * w
        h_range = (0.44, 0.72)
        w_range = (0.042, 0.066)
    elif style == "broad":
        count = 15
        base_cols = [(28, 96, 62), (38, 118, 68)]
        tip_cols = [(134, 204, 78), (186, 228, 98)]
        wind_bias = 0.0
        h_range = (0.42, 0.70)
        w_range = (0.055, 0.082)
    else:  # highland turf
        count = 22
        base_cols = [(44, 112, 54), (56, 132, 60)]
        tip_cols = [(182, 224, 82), (224, 240, 120)]
        wind_bias = -0.02 * w
        h_range = (0.28, 0.56)
        w_range = (0.036, 0.056)

    blades = []
    for i in range(count):
        u = (i / (count - 1)) * 2.0 - 1.0
        bx = cx - (0.06 * w if style == "windswept" else 0.0) + u * w * 0.21 + rng.uniform(-0.02, 0.02) * w
        bh = h * rng.uniform(*h_range) * (1.0 - 0.22 * abs(u))
        bw = w * rng.uniform(*w_range)
        lean = wind_bias + u * w * rng.uniform(0.08, 0.16) + rng.uniform(-0.03, 0.03) * w
        # Clamp tip inside cell padding
        max_right = (x1 - w * 0.06) - bx
        max_left = (x0 + w * 0.06) - bx
        lean = max(max_left, min(max_right, lean))
        depth = rng.random()
        blades.append((depth, bx, bh, bw, lean))

    blades.sort(key=lambda b: b[0])
    for depth, bx, bh, bw, lean in blades:
        bc = lerp_color(base_cols[0], base_cols[1], depth)
        tc = lerp_color(tip_cols[0], tip_cols[1], depth)
        draw_curved_blade(draw, bx, base_y, bh, bw, lean, bc, tc)

    img.alpha_composite(layer)


def paint_fern_card(img, box, seed=20):
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, base_y = x0 + w * 0.5, y1 - h * 0.10

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    palette = [(26, 86, 56), (48, 134, 68), (118, 190, 74), (186, 226, 108)]

    fronds = [
        (-0.34, 0.68, -0.78, 0.15),
        (0.32, 0.66, 0.74, 0.25),
        (-0.18, 0.78, -0.36, 0.55),
        (0.18, 0.76, 0.34, 0.62),
        (0.0, 0.80, 0.04, 0.88),
    ]

    for lean_u, fh_ratio, angle_off, bright in fronds:
        fh = h * fh_ratio
        # Stem + paired leaflets
        pts = []
        steps = 12
        for i in range(steps + 1):
            t = i / steps
            px = cx + lean_u * w * (t ** 1.45)
            py = base_y - fh * t
            pts.append((px, py))

        stem_col = multi_ramp(palette, max(0.0, bright - 0.25)) + (255,)
        draw.line(pts, fill=stem_col, width=max(3, int(w * 0.012)))

        for i in range(2, steps):
            t = i / steps
            px, py = pts[i]
            dx = pts[i][0] - pts[i - 1][0]
            dy = pts[i][1] - pts[i - 1][1]
            tang = math.atan2(dy, dx)
            pinna_len = w * 0.155 * math.sin(math.pi * (t ** 0.78))
            col = multi_ramp(palette, min(1.0, bright * 0.65 + t * 0.45)) + (255,)
            hi = multi_ramp(palette, min(1.0, bright * 0.65 + t * 0.45 + 0.2)) + (255,)
            for side in (-1, 1):
                pang = tang + side * 1.02
                lx = px + math.cos(pang) * pinna_len * 0.5
                ly = py + math.sin(pang) * pinna_len * 0.5
                poly = leaf_polygon(lx, ly, pinna_len, pinna_len * 0.44, pang, pointed=0.9)
                draw_cel_leaf(draw, poly, col, hi)

    img.alpha_composite(layer)


def paint_clover_patch(img, box, seed=21):
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, base_y = x0 + w * 0.5, y1 - h * 0.14

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    palette = [(30, 96, 58), (54, 146, 72), (118, 196, 80), (192, 232, 114)]

    stems = []
    for i in range(13):
        u = (i / 12) * 2.0 - 1.0
        sx = cx + u * w * 0.30 + rng.uniform(-0.03, 0.03) * w
        sh = h * rng.uniform(0.24, 0.62) * (1.0 - 0.18 * abs(u))
        tx = sx + u * w * 0.10 + rng.uniform(-0.04, 0.04) * w
        ty = base_y - sh
        stems.append((sh, sx, tx, ty))
    stems.sort(key=lambda s: s[0])

    for idx, (sh, sx, tx, ty) in enumerate(stems):
        t_val = idx / len(stems)
        draw.line([(sx, base_y), (tx, ty)], fill=multi_ramp(palette, 0.25 + t_val * 0.3) + (255,), width=max(3, int(w * 0.012)))
        # 3 rounded clover leaves
        lsize = w * rng.uniform(0.085, 0.125)
        col = multi_ramp(palette, 0.35 + t_val * 0.55) + (255,)
        hi = multi_ramp(palette, min(1.0, 0.55 + t_val * 0.5)) + (255,)
        edge = multi_ramp(palette, max(0.0, 0.15 + t_val * 0.4)) + (210,)
        rot0 = rng.uniform(0, 2 * math.pi)
        for k in range(3):
            a = rot0 + k * (2 * math.pi / 3)
            lx = tx + math.cos(a) * lsize * 0.42
            ly = ty + math.sin(a) * lsize * 0.42
            poly = leaf_polygon(lx, ly, lsize, lsize * 0.85, a, pointed=0.25)
            draw_cel_leaf(draw, poly, col, hi, edge_col=edge, highlight_shift=lsize * 0.08)

    img.alpha_composite(layer)


def paint_flower_card(img, box, flower_type="sky", seed=30):
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, base_y = x0 + w * 0.5, y1 - h * 0.10

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    # First draw lush leafy base blades
    for i in range(11):
        u = (i / 10) * 2.0 - 1.0
        bx = cx + u * w * 0.22
        bh = h * rng.uniform(0.32, 0.56) * (1.0 - 0.15 * abs(u))
        lean = u * w * rng.uniform(0.12, 0.24)
        bc = (32, 102, 62) if flower_type != "mana" else (24, 92, 86)
        tc = (132, 202, 82) if flower_type != "mana" else (78, 212, 186)
        draw_curved_blade(draw, bx, base_y, bh, w * 0.048, lean, bc, tc)

    # Flower blooms
    if flower_type == "sky":
        petal_col = (128, 206, 255, 255)
        petal_hi = (232, 248, 255, 255)
        center_col = (255, 224, 96, 255)
        blooms = [(-0.20, 0.52, 0.095), (0.21, 0.49, 0.092), (-0.06, 0.65, 0.112), (0.10, 0.60, 0.102), (0.0, 0.43, 0.088)]
    elif flower_type == "gold":
        petal_col = (255, 192, 46, 255)
        petal_hi = (255, 242, 148, 255)
        center_col = (214, 106, 28, 255)
        blooms = [(-0.22, 0.48, 0.095), (0.20, 0.52, 0.10), (-0.04, 0.66, 0.115), (0.12, 0.59, 0.095), (-0.12, 0.41, 0.085)]
    else:  # glowing cyan mana-blossom (matches glowing ruins in concept art)
        petal_col = (72, 232, 245, 255)
        petal_hi = (224, 255, 255, 255)
        center_col = (255, 255, 255, 255)
        blooms = [(-0.18, 0.50, 0.105), (0.19, 0.48, 0.10), (0.0, 0.64, 0.125)]

    # Draw stems to blooms
    for ux, vh, rad in blooms:
        bx = cx + ux * w * 0.45
        tx = cx + ux * w
        ty = base_y - vh * h
        draw.line([(bx, base_y), (tx, ty)], fill=(54, 138, 74, 255), width=max(3, int(w * 0.013)))

    # Soft glow pass for mana flowers
    if flower_type == "mana":
        glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glow)
        for ux, vh, rad in blooms:
            tx = cx + ux * w
            ty = base_y - vh * h
            gr = rad * w * 1.45
            gdraw.ellipse((tx - gr, ty - gr, tx + gr, ty + gr), fill=(72, 240, 255, 125))
        glow = glow.filter(ImageFilter.GaussianBlur(radius=w * 0.045))
        layer.alpha_composite(glow)
        draw = ImageDraw.Draw(layer)

    # Draw stylized 5- or 6-petal anime blooms
    for ux, vh, rad in blooms:
        tx = cx + ux * w
        ty = base_y - vh * h
        pcount = 6 if flower_type == "mana" else 5
        rot0 = rng.uniform(0, math.pi)
        pr = rad * w
        for k in range(pcount):
            a = rot0 + k * (2 * math.pi / pcount)
            px = tx + math.cos(a) * pr * 0.55
            py = ty + math.sin(a) * pr * 0.55
            poly = leaf_polygon(px, py, pr * 0.95, pr * (0.48 if flower_type == "mana" else 0.62), a, pointed=1.0 if flower_type == "mana" else 0.4)
            draw_cel_leaf(draw, poly, petal_col, petal_hi, highlight_shift=pr * 0.08)
        cr = pr * 0.24
        draw.ellipse((tx - cr, ty - cr, tx + cr, ty + cr), fill=center_col)

    img.alpha_composite(layer)


def make_preview(atlas_img, grid_cols, grid_rows, labels, title):
    """Compose a presentation preview sheet on dark slate with subtle checkerboard & labels."""
    w, h = atlas_img.size
    header_h = 64
    out = Image.new("RGBA", (w, h + header_h), (20, 25, 34, 255))
    draw = ImageDraw.Draw(out)

    # Subtle checkerboard in the atlas area to clearly show real alpha transparency
    sq = 24
    for y in range(header_h, h + header_h, sq):
        for x in range(0, w, sq):
            c = (28, 34, 46, 255) if ((x // sq + (y - header_h) // sq) % 2 == 0) else (22, 27, 37, 255)
            draw.rectangle((x, y, x + sq - 1, y + sq - 1), fill=c)

    out.alpha_composite(atlas_img, (0, header_h))
    draw = ImageDraw.Draw(out)

    # Grid lines
    cw = w // grid_cols
    ch = h // grid_rows
    for c in range(1, grid_cols):
        draw.line([(c * cw, header_h), (c * cw, header_h + h)], fill=(70, 86, 110, 140), width=2)
    for r in range(1, grid_rows):
        draw.line([(0, header_h + r * ch), (w, header_h + r * ch)], fill=(70, 86, 110, 140), width=2)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        font_label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()

    draw.text((24, 18), title, fill=(235, 242, 252, 255), font=font_title)

    for idx, label in enumerate(labels):
        r = idx // grid_cols
        c = idx % grid_cols
        lx = c * cw + 14
        ly = header_h + r * ch + 12
        # Pill badge
        bbox = draw.textbbox((lx, ly), label, font=font_label)
        pad = 6
        draw.rounded_rectangle(
            (bbox[0] - pad, bbox[1] - 3, bbox[2] + pad, bbox[3] + 4),
            radius=6,
            fill=(15, 20, 28, 200),
            outline=(90, 115, 145, 160),
            width=1,
        )
        draw.text((lx, ly), label, fill=(224, 236, 250, 255), font=font_label)

    return out


def main():
    # Render at 2x (2048x2048) and Lanczos-downsample to 1024x1024 for razor-sharp AA
    S = 2048

    # ---------------------------------------------------------
    # 1) TREE CANOPY FOLIAGE CARD ATLAS (2x2)
    # ---------------------------------------------------------
    canopy = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    half = S // 2
    pad = 40

    # Emerald Oak / Highland Broadleaf (Genshin Mondstadt / DragonSword Orbis)
    paint_broadleaf_cluster(
        canopy,
        (pad, pad, half - pad, half - pad),
        palette=[
            (26, 84, 68),    # cool deep teal shadow
            (42, 126, 72),   # rich emerald mid
            (86, 174, 72),   # bright sunlit green
            (158, 214, 78),  # warm lime highlight
            (220, 240, 124), # golden-sun rim
        ],
        seed=101,
        shape="cloud",
        leaf_style="ovate",
    )

    # Golden Autumn Maple / Liyue Canopy
    paint_broadleaf_cluster(
        canopy,
        (half + pad, pad, S - pad, half - pad),
        palette=[
            (132, 42, 34),   # warm crimson shadow
            (194, 78, 32),   # burnt vermilion
            (236, 134, 34),  # vibrant amber
            (252, 192, 58),  # sunlit marigold
            (255, 236, 142), # bright cream-gold rim
        ],
        seed=202,
        shape="autumn",
        leaf_style="maple",
    )

    # Stylized Pine / Cypress Bough Fan
    paint_pine_bough_card(
        canopy,
        (pad, half + pad, half - pad, S - pad),
        seed=303,
    )

    # Sacred Blossom / Sakura Canopy
    paint_broadleaf_cluster(
        canopy,
        (half + pad, half + pad, S - pad, S - pad),
        palette=[
            (148, 68, 108),  # cool rose-violet shadow
            (208, 108, 146), # rich blossom pink
            (242, 158, 186), # soft pastel pink
            (254, 206, 222), # luminous petal light
            (255, 244, 246), # warm ivory-white rim
        ],
        seed=404,
        shape="blossom",
        leaf_style="petal",
    )

    canopy_1k = canopy.resize((1024, 1024), Image.Resampling.LANCZOS)
    canopy_raw_path = os.path.join(WS_ASSETS_DIR, "tree_canopy_cards_rgba.png")
    canopy_1k.save(canopy_raw_path)

    canopy_preview = make_preview(
        canopy_1k,
        2,
        2,
        [
            "01 Emerald Broadleaf",
            "02 Golden Autumn Maple",
            "03 Highland Pine Fan",
            "04 Sacred Blossom Cluster",
        ],
        "Tree Canopy Foliage Card Atlas (1024x1024 True-RGBA)",
    )
    canopy_prev_path = os.path.join(OUT_DIR, "tree_canopy_cards_preview.png")
    canopy_preview.save(canopy_prev_path)

    # ---------------------------------------------------------
    # 2) MEADOW & GROUND FOLIAGE CARD ATLAS (3x3)
    # ---------------------------------------------------------
    meadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    cell = S // 3
    mpad = 28

    def cbox(col, row):
        return (col * cell + mpad, row * cell + mpad, (col + 1) * cell - mpad, (row + 1) * cell - mpad)

    # Row 0: Grass Tufts
    paint_grass_tuft(meadow, cbox(0, 0), style="windswept", seed=11)
    paint_grass_tuft(meadow, cbox(1, 0), style="broad", seed=12)
    paint_grass_tuft(meadow, cbox(2, 0), style="turf", seed=13)

    # Row 1: Ferns, Clover, Bush Card
    paint_fern_card(meadow, cbox(0, 1), seed=21)
    paint_clover_patch(meadow, cbox(1, 1), seed=22)
    paint_broadleaf_cluster(
        meadow,
        cbox(2, 1),
        palette=[
            (24, 82, 60),
            (46, 132, 68),
            (98, 184, 74),
            (172, 222, 92),
            (222, 242, 136),
        ],
        seed=23,
        shape="cloud",
        leaf_style="ovate",
    )

    # Row 2: Wildflowers & Glowing Mana-Herb
    paint_flower_card(meadow, cbox(0, 2), flower_type="sky", seed=31)
    paint_flower_card(meadow, cbox(1, 2), flower_type="gold", seed=32)
    paint_flower_card(meadow, cbox(2, 2), flower_type="mana", seed=33)

    meadow_1k = meadow.resize((1024, 1024), Image.Resampling.LANCZOS)
    meadow_raw_path = os.path.join(WS_ASSETS_DIR, "meadow_foliage_cards_rgba.png")
    meadow_1k.save(meadow_raw_path)

    meadow_preview = make_preview(
        meadow_1k,
        3,
        3,
        [
            "01 Windswept Grass",
            "02 Broad Meadow Clump",
            "03 Highland Turf",
            "04 Forest Fern",
            "05 Clover Patch",
            "06 Shrub Canopy Card",
            "07 Sky Wildflowers",
            "08 Golden Buttercups",
            "09 Mana-Rune Blossoms",
        ],
        "Ground & Meadow Foliage Card Atlas (1024x1024 True-RGBA)",
    )
    meadow_prev_path = os.path.join(OUT_DIR, "meadow_foliage_cards_preview.png")
    meadow_preview.save(meadow_prev_path)

    print("Saved:")
    print(" ", canopy_raw_path)
    print(" ", canopy_prev_path)
    print(" ", meadow_raw_path)
    print(" ", meadow_prev_path)


if __name__ == "__main__":
    main()
