#!/usr/bin/env python3
"""
ORBIS Genshin Impact / Studio Ghibli Painterly Texture & Foliage Card Synthesis Pipeline (v2 Art-Directed).

Generates 2x-supersampled (2048 -> 1024 Lanczos) hand-painted textures locked to the
warm golden-hour palette of `docs/concept_sunlit_highlands.jpg`:

1. painterly_grass_albedo.png       (1024x1024 seamless RGB)
2. painterly_cliff_albedo.png       (1024x1024 seamless RGB)
   painterly_cliff_normal.png       (1024x1024 seamless RGB tangent-space normal map)
3. painterly_cobble_albedo.png      (1024x1024 seamless RGB)
4. painterly_ruin_stone.png         (1024x1024 seamless RGB)
5. stylized_bark.png                (1024x1024 seamless RGB)
6. tree_canopy_cards_rgba.png       (1024x1024 true-RGBA 2x2 atlas, EDT alpha-dilated, lineless)
7. meadow_foliage_cards_rgba.png    (1024x1024 true-RGBA 3x3 atlas, strictly zero cross-cell bleed)
8. sky_cloud_cards_rgba.png         (1024x1024 true-RGBA 2x2 atlas, raymarched Shinkai cumulus, zero halo)
"""

import math
import os
import random
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "public", "assets", "textures")
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# Core Math, Color, Seamless Noise & Alpha Dilation Utilities
# ==============================================================================

def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def clamp01_scalar(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_col(c1, c2, t):
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(len(c1)))


def ramp_col(colors, t):
    t = max(0.0, min(1.0, float(t)))
    n = len(colors) - 1
    s = t * n
    i = min(int(s), n - 1)
    return lerp_col(colors[i], colors[i + 1], s - i)


def ramp_array(colors, t_arr):
    """Vectorized color ramp over float array t_arr in [0, 1] -> (H, W, 3) float32."""
    t = np.clip(t_arr, 0.0, 1.0)
    cols = np.array(colors, dtype=np.float32)
    n = len(cols) - 1
    s = t * n
    idx = np.minimum(s.astype(np.int32), n - 1)
    frac = (s - idx)[..., None]
    return cols[idx] * (1.0 - frac) + cols[idx + 1] * frac


def periodic_value_noise(size, freq_x, freq_y=None, seed=0):
    """Exact seamlessly tiling periodic smooth value noise in [0, 1] of shape (size, size)."""
    if freq_y is None:
        freq_y = freq_x
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)

    ys = np.linspace(0.0, freq_y, size, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, freq_x, size, endpoint=False, dtype=np.float32)

    iy0 = np.floor(ys).astype(np.int32) % freq_y
    ix0 = np.floor(xs).astype(np.int32) % freq_x
    iy1 = (iy0 + 1) % freq_y
    ix1 = (ix0 + 1) % freq_x

    fy = ys - np.floor(ys)
    fx = xs - np.floor(xs)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)

    c00 = grid[iy0[:, None], ix0[None, :]]
    c10 = grid[iy0[:, None], ix1[None, :]]
    c01 = grid[iy1[:, None], ix0[None, :]]
    c11 = grid[iy1[:, None], ix1[None, :]]

    nx0 = c00 + (c10 - c00) * ux[None, :]
    nx1 = c01 + (c11 - c01) * ux[None, :]
    return (nx0 + (nx1 - nx0) * uy[:, None]).astype(np.float32)


def periodic_fbm(size, base_freq_x, base_freq_y=None, octaves=5, persistence=0.5, lacunarity=2, seed=0):
    """Multi-octave seamless periodic FBM normalized to [0, 1]."""
    if base_freq_y is None:
        base_freq_y = base_freq_x
    total = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    fx, fy = base_freq_x, base_freq_y
    for o in range(octaves):
        total += amp * periodic_value_noise(size, int(fx), int(fy), seed=seed + o * 131)
        norm += amp
        amp *= persistence
        fx = max(1, int(round(fx * lacunarity)))
        fy = max(1, int(round(fy * lacunarity)))
    return total / norm


def sample_periodic(arr, u, v):
    """Bilinear sample of a periodic 2D array with u, v in [0, 1)."""
    h, w = arr.shape[:2]
    x = (u % 1.0) * w
    y = (v % 1.0) * h
    x0 = np.floor(x).astype(np.int32) % w
    y0 = np.floor(y).astype(np.int32) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    fx = (x - np.floor(x)).astype(np.float32)
    fy = (y - np.floor(y)).astype(np.float32)
    if arr.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    c00 = arr[y0, x0]
    c10 = arr[y0, x1]
    c01 = arr[y1, x0]
    c11 = arr[y1, x1]
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def periodic_voronoi(size, nx, ny, jitter=0.80, seed=0, warp_u=None, warp_v=None, stagger=0.0, anisotropic=True):
    """
    Fast periodic Voronoi distance field on a (nx, ny) cell grid.
    When anisotropic=True, distances are measured in grid-cell space (so nx=14, ny=3
    creates genuinely tall stretched vertical bark ridges!).
    When anisotropic=False, distances are normalized isotropically in UV space.
    """
    rng = np.random.default_rng(seed)
    px = rng.uniform(0.5 - 0.5 * jitter, 0.5 + 0.5 * jitter, size=(ny, nx)).astype(np.float32)
    py = rng.uniform(0.5 - 0.5 * jitter, 0.5 + 0.5 * jitter, size=(ny, nx)).astype(np.float32)
    if stagger != 0.0:
        row_shift = (np.arange(ny) % 2) * stagger
        px = (px + row_shift[:, None]) % 1.0

    u = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    if warp_u is not None:
        u = (u + warp_u) % 1.0
    if warp_v is not None:
        v = (v + warp_v) % 1.0

    gx = u * nx
    gy = v * ny
    cx = np.floor(gx).astype(np.int32) % nx
    cy = np.floor(gy).astype(np.int32) % ny
    fx = gx - np.floor(gx)
    fy = gy - np.floor(gy)

    f1 = np.full((size, size), 1e9, dtype=np.float32)
    f2 = np.full((size, size), 1e9, dtype=np.float32)
    best_id = np.zeros((size, size), dtype=np.int32)
    best_dx = np.zeros((size, size), dtype=np.float32)
    best_dy = np.zeros((size, size), dtype=np.float32)

    sx = 1.0 if anisotropic else (1.0 / nx) * math.sqrt(nx * ny)
    sy = 1.0 if anisotropic else (1.0 / ny) * math.sqrt(nx * ny)

    for oy in (-1, 0, 1):
        ny_idx = (cy + oy) % ny
        for ox in (-1, 0, 1):
            nx_idx = (cx + ox) % nx
            rx = ox + px[ny_idx, nx_idx] - fx
            ry = oy + py[ny_idx, nx_idx] - fy
            ax = rx * sx
            ay = ry * sy
            d = np.sqrt(ax * ax + ay * ay)

            cid = ny_idx * nx + nx_idx
            m1 = d < f1
            f2 = np.where(m1, f1, np.minimum(f2, d))
            f1 = np.where(m1, d, f1)
            best_id = np.where(m1, cid, best_id)
            best_dx = np.where(m1, rx, best_dx)
            best_dy = np.where(m1, ry, best_dy)

    return f1, f2, best_id, best_dx, best_dy


def dilate_rgba_rgb(rgba_img, alpha_thresh=16):
    """
    Exact Euclidean Distance Transform nearest-opaque-pixel RGB dilation.
    Eliminates ALL dark/black mipmap fringes behind transparent alpha while
    preserving the exact alpha channel.
    """
    arr = np.array(rgba_img, dtype=np.uint8)
    alpha = arr[..., 3]
    opaque = alpha >= alpha_thresh
    if not np.any(opaque) or np.all(opaque):
        return rgba_img

    _, (iy, ix) = distance_transform_edt(~opaque, return_indices=True)
    dilated = arr.copy()
    dilated[..., 0] = arr[iy, ix, 0]
    dilated[..., 1] = arr[iy, ix, 1]
    dilated[..., 2] = arr[iy, ix, 2]
    dilated[..., 3] = alpha
    return Image.fromarray(dilated, mode="RGBA")


def enforce_cell_safe_margin(cell_rgba, pad_lr=14, pad_top=14, pad_bot=10):
    """
    Guarantees alpha smoothly drops to strictly 0 inside the outer safety ring of a cell,
    preventing any possibility of cross-cell bleed in texture atlases even across mip levels.
    """
    arr = np.array(cell_rgba, dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx = smoothstep(pad_lr * 0.5, pad_lr, xx) * smoothstep(pad_lr * 0.5, pad_lr, (w - 1) - xx)
    my = smoothstep(pad_top * 0.5, pad_top, yy) * smoothstep(pad_bot * 0.45, pad_bot, (h - 1) - yy)
    arr[..., 3] *= (mx * my)
    # Hard zero on outermost 4 pixels at 2x (= 2px at 1x)
    arr[:4, :, 3] = 0.0
    arr[-4:, :, 3] = 0.0
    arr[:, :4, 3] = 0.0
    arr[:, -4:, 3] = 0.0
    return Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8), mode="RGBA")


def downsample_cell_clean(cell_2x, target_w, target_h, alpha_thresh=18, pad_lr=14, pad_top=14, pad_bot=10):
    """
    Enforces strict zero-alpha cell border, EDT-dilates RGB at 2x, downsamples RGB and Alpha
    independently with Lanczos so RGB NEVER blends with zero-alpha black pixels, then performs
    a final 1x EDT dilation so transparent pixels carry exact edge colors for GPU mipmapping.
    """
    safe_2x = enforce_cell_safe_margin(cell_2x, pad_lr=pad_lr, pad_top=pad_top, pad_bot=pad_bot)
    dilated_2x = dilate_rgba_rgb(safe_2x, alpha_thresh=alpha_thresh)
    rgb_2x = dilated_2x.convert("RGB")
    a_2x = dilated_2x.getchannel("A")

    rgb_1x = rgb_2x.resize((target_w, target_h), Image.Resampling.LANCZOS)
    a_1x = a_2x.resize((target_w, target_h), Image.Resampling.LANCZOS)

    # Hard zero outermost 2px ring of alpha at 1x to guarantee strictly zero divider alpha
    a_arr = np.array(a_1x, dtype=np.uint8)
    a_arr[:2, :] = 0
    a_arr[-2:, :] = 0
    a_arr[:, :2] = 0
    a_arr[:, -2:] = 0

    out = rgb_1x.convert("RGBA")
    out.putalpha(Image.fromarray(a_arr, mode="L"))
    return dilate_rgba_rgb(out, alpha_thresh=12)


def rot_pt(x, y, cx, cy, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    dx, dy = x - cx, y - cy
    return cx + dx * ca - dy * sa, cy + dx * sa + dy * ca


def save_rgb_2x_to_1k(rgb_2x_arr, filename):
    if rgb_2x_arr.dtype != np.uint8:
        arr = np.clip(np.round(rgb_2x_arr), 0, 255).astype(np.uint8)
    else:
        arr = rgb_2x_arr
    img = Image.fromarray(arr, mode="RGB")
    img_1k = img.resize((1024, 1024), Image.Resampling.LANCZOS)
    path = os.path.join(OUT_DIR, filename)
    img_1k.save(path, optimize=True)
    return path


def draw_wrapped_poly(draw, pts, fill, size):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    dx_list = [0]
    if min_x < 0:
        dx_list.append(size)
    if max_x >= size:
        dx_list.append(-size)

    dy_list = [0]
    if min_y < 0:
        dy_list.append(size)
    if max_y >= size:
        dy_list.append(-size)

    for dx in dx_list:
        for dy in dy_list:
            if dx == 0 and dy == 0:
                draw.polygon(pts, fill=fill)
            else:
                draw.polygon([(p[0] + dx, p[1] + dy) for p in pts], fill=fill)


def draw_wrapped_ellipse(draw, cx, cy, rx, ry, fill, size):
    dx_list = [0]
    if cx - rx < 0:
        dx_list.append(size)
    if cx + rx >= size:
        dx_list.append(-size)
    dy_list = [0]
    if cy - ry < 0:
        dy_list.append(size)
    if cy + ry >= size:
        dy_list.append(-size)
    for dx in dx_list:
        for dy in dy_list:
            draw.ellipse((cx + dx - rx, cy + dy - ry, cx + dx + rx, cy + dy + ry), fill=fill)


# ==============================================================================
# 1. PAINTERLY GRASS ALBEDO (1024x1024 seamless RGB)
# ==============================================================================

def generate_painterly_grass():
    """
    Studio Ghibli / Genshin Mondstadt gouache meadow ground texture:
    Layered directional brushstroke grass tufts in warm emerald, olive-jade,
    and sunlit chartreuse-gold without harsh static noise or visible tiling grid.
    """
    S = 2048
    w_u = (periodic_fbm(S, 3, 3, octaves=3, seed=101) - 0.5) * 0.10
    w_v = (periodic_fbm(S, 3, 3, octaves=3, seed=102) - 0.5) * 0.10
    base_raw = periodic_fbm(S, 4, 4, octaves=4, persistence=0.52, seed=103)
    u = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[:, None]
    macro = sample_periodic(base_raw, u + w_u, v + w_v)
    macro = smoothstep(0.18, 0.84, macro)

    base_colors = [
        (68, 124, 62),    # cool emerald shadow wash
        (92, 148, 66),    # rich Mondstadt meadow emerald
        (124, 174, 73),   # warm sunlit olive-green
        (158, 196, 82),   # golden-hour chartreuse wash
    ]
    base_rgb = ramp_array(base_colors, macro)

    wind_field = (periodic_fbm(S, 3, 3, octaves=3, seed=109) - 0.5) * 0.42
    sun_field = smoothstep(0.32, 0.78, macro)

    img = Image.fromarray(np.clip(base_rgb, 0, 255).astype(np.uint8), mode="RGB")
    rng = random.Random(4211)

    def blade_stroke_poly(bx, by, length, width, angle, curve):
        steps = 7
        left, right = [], []
        for i in range(steps + 1):
            t = i / steps
            w_env = math.sin(math.pi * (t ** 0.65)) * (1.0 - 0.25 * t)
            w = width * 0.5 * w_env
            lx = (t - 0.15) * length
            ly = curve * (t * t) * length * 0.28
            left.append(rot_pt(bx + lx, by + ly - w, bx, by, angle))
            right.append(rot_pt(bx + lx, by + ly + w, bx, by, angle))
        return left + list(reversed(right))

    # Pass 1: Broad soft underlayer gouache tufts
    p1 = img.copy()
    d1 = ImageDraw.Draw(p1)
    under_cols = [(56, 110, 58), (67, 125, 62), (78, 138, 65), (86, 144, 64)]
    for _ in range(950):
        tx, ty = rng.uniform(0, S), rng.uniform(0, S)
        ix, iy = int(tx) % S, int(ty) % S
        w_ang = float(wind_field[iy, ix])
        sun = float(sun_field[iy, ix])
        base_col = rng.choice(under_cols)
        if sun > 0.55:
            base_col = lerp_col(base_col, (108, 160, 68), (sun - 0.55) * 0.9)
        for _b in range(rng.randint(3, 5)):
            ang = -math.pi * 0.52 + w_ang + rng.uniform(-0.38, 0.38)
            pts = blade_stroke_poly(tx + rng.uniform(-18, 18), ty + rng.uniform(-10, 10),
                                    rng.uniform(46, 92), rng.uniform(14, 26), ang, rng.uniform(-0.7, 0.9))
            draw_wrapped_poly(d1, pts, base_col, S)

    p1_arr = np.array(p1, dtype=np.float32)
    p1_soft = np.stack([gaussian_filter(p1_arr[..., c], sigma=2.2, mode="wrap") for c in range(3)], axis=-1)
    img = Image.fromarray(np.clip(lerp(p1_arr, p1_soft, 0.55), 0, 255).astype(np.uint8), mode="RGB")

    # Pass 2: Expressive painterly midtone tufts
    p2 = img.copy()
    d2 = ImageDraw.Draw(p2)
    mid_cols = [(84, 144, 64), (100, 158, 68), (114, 170, 72), (128, 180, 74), (94, 152, 66)]
    for _ in range(1350):
        tx, ty = rng.uniform(0, S), rng.uniform(0, S)
        ix, iy = int(tx) % S, int(ty) % S
        w_ang = float(wind_field[iy, ix])
        sun = float(sun_field[iy, ix])
        col = lerp_col(rng.choice(mid_cols), (152, 194, 80), sun * 0.42)
        for _b in range(rng.randint(3, 5)):
            ang = -math.pi * 0.48 + w_ang + rng.uniform(-0.34, 0.34)
            pts = blade_stroke_poly(tx + rng.uniform(-15, 15), ty + rng.uniform(-8, 8),
                                    rng.uniform(36, 76), rng.uniform(9, 17), ang, rng.uniform(-0.65, 1.05))
            draw_wrapped_poly(d2, pts, col, S)

    p2_arr = np.array(p2, dtype=np.float32)
    p2_soft = np.stack([gaussian_filter(p2_arr[..., c], sigma=1.1, mode="wrap") for c in range(3)], axis=-1)
    img = Image.fromarray(np.clip(lerp(p2_arr, p2_soft, 0.32), 0, 255).astype(np.uint8), mode="RGB")

    # Pass 3: Sunlit chartreuse-gold highlight strokes
    d3 = ImageDraw.Draw(img)
    hi_cols = [(148, 192, 78), (166, 204, 84), (182, 214, 92), (194, 222, 102)]
    for _ in range(950):
        tx, ty = rng.uniform(0, S), rng.uniform(0, S)
        ix, iy = int(tx) % S, int(ty) % S
        w_ang = float(wind_field[iy, ix])
        sun = float(sun_field[iy, ix])
        if rng.random() > 0.35 + 0.65 * sun:
            continue
        col = lerp_col((136, 184, 76), rng.choice(hi_cols), 0.45 + 0.55 * sun)
        for _b in range(rng.randint(2, 4)):
            ang = -math.pi * 0.46 + w_ang + rng.uniform(-0.28, 0.28)
            pts = blade_stroke_poly(tx + rng.uniform(-12, 12), ty + rng.uniform(-7, 7),
                                    rng.uniform(28, 62), rng.uniform(6.5, 12.5), ang, rng.uniform(-0.4, 1.05))
            draw_wrapped_poly(d3, pts, col, S)

    for _ in range(160):
        tx, ty = rng.uniform(0, S), rng.uniform(0, S)
        r = rng.uniform(2.4, 4.8)
        c = rng.choice([(206, 226, 114), (220, 232, 134), (176, 208, 96)])
        draw_wrapped_ellipse(d3, tx, ty, r * 1.2, r * 0.85, c, S)

    arr = np.array(img, dtype=np.float32)
    soft = np.stack([gaussian_filter(arr[..., c], sigma=0.8, mode="wrap") for c in range(3)], axis=-1)
    return save_rgb_2x_to_1k(lerp(arr, soft, 0.25), "painterly_grass_albedo.png")


# ==============================================================================
# 2. PAINTERLY CLIFF ALBEDO & NORMAL MAP (1024x1024 seamless RGB)
# ==============================================================================

def generate_painterly_cliff():
    """
    Genshin-style stylized stratified cliff rock (matching the sculpted sunlit cliffs
    on the right side of concept_sunlit_highlands.jpg):
    - Non-uniform horizontal & gently tilted geological rock strata shelves
    - Crisp chiseled angular rock facets & diagonal/vertical cliff shear planes
    - Warm pale-limestone + sunlit ochre highlights + cool slate-lavender crevices
    - Matching tangent-space normal map derived directly from the strata heightfield.
    """
    S = 2048
    u = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[:, None]

    # Angular geological warp fields (faceted drift, not soft sine waves)
    warp_y_macro = (periodic_fbm(S, 3, 2, octaves=4, persistence=0.52, seed=201) - 0.5) * 0.14
    warp_x_macro = (periodic_fbm(S, 2, 3, octaves=4, persistence=0.52, seed=202) - 0.5) * 0.12
    warp_detail = (periodic_fbm(S, 8, 6, octaves=3, persistence=0.50, seed=203) - 0.5) * 0.028

    # 1) Non-uniform Horizontal Geological Strata Benches (thick massive cliffs + thin ledges!)
    # Combine two incommensurate-feeling warped strata phase curves + subtle diagonal bedding
    v_bed = (v + warp_y_macro + warp_detail) % 1.0
    # Non-uniform strata warp creates thick & thin beds instead of uniform brick rows!
    bed_stretch = v_bed + 0.055 * np.sin(v_bed * math.tau * 2.0 + 0.6) + 0.028 * np.sin(v_bed * math.tau * 5.0 + 1.4)
    bed_phase = (bed_stretch * 5.0) % 1.0
    # Crisp terraced overhang shelf: sunlit top lip -> broad vertical rock face -> deep undercut
    ledge_lip = smoothstep(0.02, 0.13, bed_phase)
    ledge_face = 1.0 - 0.38 * smoothstep(0.15, 0.92, bed_phase)
    ledge_undercut = 1.0 - smoothstep(0.0, 0.06, bed_phase)
    strata_major = ledge_lip * ledge_face - 0.36 * ledge_undercut

    # Secondary irregular sedimentary sub-strata (intermittent horizontal bedding lines)
    sub_mask = smoothstep(0.32, 0.72, periodic_fbm(S, 4, 4, octaves=3, seed=208))
    sub_phase = ((v + warp_y_macro * 1.25 + warp_detail * 0.7) * 11.0 + 0.4 * np.sin(v * math.tau * 3.0)) % 1.0
    strata_sub = smoothstep(0.03, 0.16, sub_phase) * (1.0 - 0.25 * smoothstep(0.18, 0.94, sub_phase))
    sub_crev = (1.0 - smoothstep(0.0, 0.045, sub_phase)) * sub_mask * 0.42

    # 2) Broad Angular Faceted Rock Planes & Chiseled Cliff Buttresses (NO brick grid, NO spiderwebs!)
    # Build crisp angular chiseled planes by combining large-scale tilted ridged noise & terrace quantization
    n_mass = periodic_fbm(S, 4, 3, octaves=4, persistence=0.52, seed=215)
    n_shear = periodic_fbm(S, 5, 4, octaves=4, persistence=0.50, seed=216)
    mass_w = sample_periodic(n_mass, u + warp_x_macro, v + warp_y_macro * 0.6)
    shear_w = sample_periodic(n_shear, u - warp_x_macro * 0.8, v + warp_y_macro * 0.5)

    # Sharp angular ridge/valley creases (creates chiseled anime rock planes & crisp diagonal fissures!)
    ridge_a = 1.0 - np.abs(mass_w * 2.0 - 1.0)
    ridge_b = 1.0 - np.abs(shear_w * 2.0 - 1.0)

    # Smoothly quantized rock terraces / planar cliff shelves (gives bold faceted Genshin cel-planes!)
    def soft_terraces(f, steps=5.0, sharpness=0.28):
        sf = f * steps
        fl = np.floor(sf)
        fr = sf - fl
        return (fl + smoothstep(0.5 - sharpness, 0.5 + sharpness, fr)) / steps

    facets_a = soft_terraces(ridge_a, steps=4.5, sharpness=0.22)
    facets_b = soft_terraces(shear_w, steps=5.0, sharpness=0.25)

    # Intermittent sharp vertical/diagonal geological shear cracks (deep crevices where ridges meet!)
    shear_crack_a = smoothstep(0.11, 0.0, np.abs(mass_w * 2.0 - 1.0)) * smoothstep(0.35, 0.72, periodic_fbm(S, 3, 5, octaves=3, seed=221))
    shear_crack_b = smoothstep(0.08, 0.0, np.abs(shear_w * 2.0 - 1.0)) * smoothstep(0.45, 0.78, periodic_fbm(S, 5, 3, octaves=3, seed=222))
    shear_crevice = clamp01(shear_crack_a * 0.85 + shear_crack_b * 0.65)

    # Fine sedimentary striations & chiseled rock grain
    striations = periodic_fbm(S, 5, 26, octaves=3, persistence=0.54, seed=230)
    chisel_fine = periodic_fbm(S, 12, 10, octaves=3, persistence=0.50, seed=231)

    # Cohesive geological cliff heightfield H
    H = (
        0.34 * strata_major
        + 0.28 * facets_a
        + 0.18 * facets_b
        + 0.10 * strata_sub
        + 0.06 * striations
        + 0.04 * chisel_fine
        - 0.22 * shear_crevice
        - 0.14 * ledge_undercut
        - 0.06 * sub_crev
    )
    H = gaussian_filter(H, sigma=1.6, mode="wrap")
    H = (H - H.min()) / (H.max() - H.min() + 1e-6)

    # Exact periodic Sobel gradients for tangent-space normal map
    hx = (
        (np.roll(H, -1, axis=1) - np.roll(H, 1, axis=1)) * 0.5
        + (np.roll(H, -2, axis=1) - np.roll(H, 2, axis=1)) * 0.25
    )
    hy_img = (
        (np.roll(H, -1, axis=0) - np.roll(H, 1, axis=0)) * 0.5
        + (np.roll(H, -2, axis=0) - np.roll(H, 2, axis=0)) * 0.25
    )

    strength = 20.0
    nx_n = -hx * strength
    ny_n = hy_img * strength  # +Y up in OpenGL
    nz_n = np.ones_like(H, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx_n * nx_n + ny_n * ny_n + nz_n * nz_n + 1e-8)
    nx_n *= inv_len
    ny_n *= inv_len
    nz_n *= inv_len

    def resize_f32(ch):
        im = Image.fromarray(((ch * 0.5 + 0.5) * 65535.0).clip(0, 65535).astype(np.uint16))
        im_1k = im.resize((1024, 1024), Image.Resampling.LANCZOS)
        return (np.array(im_1k, dtype=np.float32) / 65535.0) * 2.0 - 1.0

    nx_1k = resize_f32(nx_n)
    ny_1k = resize_f32(ny_n)
    nz_1k = resize_f32(nz_n)
    inv_1k = 1.0 / np.sqrt(nx_1k * nx_1k + ny_1k * ny_1k + nz_1k * nz_1k + 1e-8)
    nx_1k *= inv_1k
    ny_1k *= inv_1k
    nz_1k *= inv_1k

    normal_rgb = np.stack([
        (nx_1k * 0.5 + 0.5) * 255.0,
        (ny_1k * 0.5 + 0.5) * 255.0,
        (nz_1k * 0.5 + 0.5) * 255.0,
    ], axis=-1)
    normal_path = os.path.join(OUT_DIR, "painterly_cliff_normal.png")
    Image.fromarray(np.clip(np.round(normal_rgb), 0, 255).astype(np.uint8), mode="RGB").save(normal_path, optimize=True)

    # ---- PAINTERLY GENSHIN CLIFF ALBEDO (locked to concept art limestone + ochre + slate-lavender) ----
    up_facing = clamp01(ny_n * 0.92 + 0.20)
    sun_plane = clamp01(nx_n * 0.42 + ny_n * 0.78 + 0.46)
    crevice_ao = clamp01(
        ledge_undercut * 0.82
        + shear_crevice * 0.85
        + sub_crev * 0.45
        + smoothstep(0.05, 0.46, -ny_n) * 0.52
    )

    ochre_band = periodic_fbm(S, 3, 6, octaves=3, seed=241)

    col_crevice = np.array([80, 90, 118], dtype=np.float32)       # cool slate-lavender deep shadow crevice
    col_cool_plane = np.array([134, 140, 154], dtype=np.float32)  # cool lavender-slate shaded rock facet
    col_warm_plane = np.array([178, 170, 154], dtype=np.float32)  # warm pale limestone vertical face
    col_ochre_ledge = np.array([208, 190, 152], dtype=np.float32) # warm sunlit ochre mineral highlight
    col_ivory_lip = np.array([228, 220, 198], dtype=np.float32)   # crisp sunlit limestone shelf catchlight

    # Clean painterly cel-stepped angular rock facets
    face_t = clamp01(0.26 + 0.48 * sun_plane + 0.24 * (facets_a - 0.45) + 0.14 * (facets_b - 0.45))
    cel_t = smoothstep(0.35, 0.56, face_t) * 0.60 + face_t * 0.40
    albedo = lerp(col_cool_plane[None, None, :], col_warm_plane[None, None, :], cel_t[..., None])

    # Warm ochre geological mineral strata & sunlit angled ledges
    ochre_w = clamp01(smoothstep(0.46, 0.80, ochre_band) * 0.52 + smoothstep(0.42, 0.82, up_facing) * 0.68)
    albedo = lerp(albedo, col_ochre_ledge[None, None, :], ochre_w[..., None] * 0.72)

    # Crisp sunlit pale-limestone highlights along sharp upper strata rims
    lip_mask = smoothstep(0.56, 0.88, up_facing) * (1.0 - crevice_ao * 0.85)
    albedo = lerp(albedo, col_ivory_lip[None, None, :], lip_mask[..., None] * 0.72)

    # Delicate sedimentary striations
    albedo *= (0.95 + 0.10 * striations[..., None])

    # Cool slate-lavender undercut crevices & diagonal fracture cracks
    albedo = lerp(albedo, col_crevice[None, None, :], clamp01(crevice_ao * 0.88)[..., None])

    # Hand-painted broad gouache rock-plane strokes following strata contours
    cliff_img = Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(cliff_img)
    py_rng = random.Random(262)
    for _ in range(560):
        cx, cy = py_rng.uniform(0, S), py_rng.uniform(0, S)
        ix, iy = int(cx) % S, int(cy) % S
        bc = albedo[iy, ix]
        d_val = py_rng.uniform(-15, 16)
        c = tuple(max(0, min(255, int(bc[k] + d_val + (3 if k == 0 else (-2 if k == 2 else 0))))) for k in range(3))
        rx = py_rng.uniform(34, 105)
        ry = py_rng.uniform(9, 24)
        ang = py_rng.uniform(-0.14, 0.14)
        pts = [
            rot_pt(cx - rx, cy - ry * 0.55, cx, cy, ang),
            rot_pt(cx + rx, cy - ry * 0.30, cx, cy, ang),
            rot_pt(cx + rx * 0.90, cy + ry * 0.55, cx, cy, ang),
            rot_pt(cx - rx * 0.88, cy + ry * 0.45, cx, cy, ang),
        ]
        draw_wrapped_poly(draw, pts, c, S)

    arr = np.array(cliff_img, dtype=np.float32)
    soft = np.stack([gaussian_filter(arr[..., c], sigma=1.1, mode="wrap") for c in range(3)], axis=-1)
    blended = lerp(albedo, soft, 0.36)
    albedo_path = save_rgb_2x_to_1k(blended, "painterly_cliff_albedo.png")
    return albedo_path, normal_path


# ==============================================================================
# 3. PAINTERLY COBBLE / FLAGSTONE ALBEDO (1024x1024 seamless RGB)
# ==============================================================================

def generate_painterly_cobble():
    """
    Warm sunlit ancient hand-laid stone flagstone trail (matching the stone path
    under the arch in concept_sunlit_highlands.jpg): rounded rectangular weathered
    limestone slabs, soft sandy-ochre mortar crevices, and delicate mossy seams.
    """
    S = 2048
    u = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[:, None]

    # Hand-hewn organic wobble on flagstone contours
    wu = (periodic_fbm(S, 9, 9, octaves=4, persistence=0.52, seed=301) - 0.5) * 0.026
    wv = (periodic_fbm(S, 9, 9, octaves=4, persistence=0.52, seed=302) - 0.5) * 0.026
    uw = (u + wu) % 1.0
    vw = (v + wv) % 1.0

    # 7 horizontal staggered courses of broad ancient rectangular flagstones
    rows = 7
    row_f = vw * rows
    row_idx = np.floor(row_f).astype(np.int32) % rows
    row_t = row_f - np.floor(row_f)

    # Varied slab counts & stagger per row so it looks authentically hand-laid (no rigid grid!)
    row_cols = np.array([5, 4, 5, 4, 5, 4, 5], dtype=np.int32)
    row_off = np.array([0.00, 0.37, 0.14, 0.62, 0.28, 0.81, 0.52], dtype=np.float32)

    cols_map = row_cols[row_idx].astype(np.float32)
    col_f = ((uw + row_off[row_idx]) % 1.0) * cols_map
    col_idx = np.floor(col_f).astype(np.int32) % row_cols[row_idx]
    col_t = col_f - np.floor(col_f)

    # Rounded-rectangle signed distance inside each flagstone (pillow-rounded corners!)
    # Normalize distances to uniform world scale
    aspect = cols_map / float(rows)  # width / height ratio inverse
    dx_edge = np.minimum(col_t, 1.0 - col_t) / aspect
    dy_edge = np.minimum(row_t, 1.0 - row_t)

    # Smooth rounded corner metric (L2 rounding inside corners!)
    corner_r = 0.19
    qx = np.maximum(0.0, corner_r - dx_edge)
    qy = np.maximum(0.0, corner_r - dy_edge)
    d_round = corner_r - np.sqrt(qx * qx + qy * qy)
    # Use straight edge distance away from corners, rounded distance in corners
    in_corner = (dx_edge < corner_r) & (dy_edge < corner_r)
    d_stone = np.where(in_corner, d_round, np.minimum(dx_edge, dy_edge))

    # Slight organic width variation on sandy mortar gaps
    gap_var = (periodic_fbm(S, 6, 6, octaves=3, seed=306) - 0.5) * 0.025
    d_stone = d_stone + gap_var

    # Mortar mask & soft hand-worn beveled flagstone edge
    mortar_mask = 1.0 - smoothstep(0.048, 0.095, d_stone)
    bevel = smoothstep(0.055, 0.22, d_stone)

    # Unique per-stone ID & warm pale-limestone/travertine tones
    stone_id = row_idx * 6 + col_idx
    rng = np.random.default_rng(311)
    stone_pal = np.array([
        [218, 210, 189],  # warm sunlit ivory flagstone
        [206, 197, 175],  # pale weathered travertine
        [196, 188, 170],  # soft warm grey-limestone
        [222, 208, 180],  # golden-ochre limestone slab
        [202, 195, 178],  # classic pale flagstone
        [190, 184, 171],  # slightly cooler weathered slab
    ], dtype=np.float32)
    stone_base = stone_pal[rng.integers(0, len(stone_pal), size=rows * 6)]
    st_tx = rng.uniform(-0.14, 0.14, size=rows * 6).astype(np.float32)
    st_ty = rng.uniform(-0.14, 0.14, size=rows * 6).astype(np.float32)

    grain = periodic_fbm(S, 10, 10, octaves=4, persistence=0.52, seed=312)
    dust = periodic_fbm(S, 5, 5, octaves=3, seed=313)
    fine = periodic_fbm(S, 28, 28, octaves=3, seed=314)

    # Heightfield for sunlit top-left stone bevels
    h_stone = bevel * (0.86 + 0.14 * grain) + (st_tx[stone_id] * (col_t - 0.5) + st_ty[stone_id] * (row_t - 0.5)) * 0.25 * bevel
    h_stone = gaussian_filter(h_stone, sigma=1.5, mode="wrap")
    gx = (np.roll(h_stone, -2, axis=1) - np.roll(h_stone, 2, axis=1)) * 7.2
    gy = (np.roll(h_stone, -2, axis=0) - np.roll(h_stone, 2, axis=0)) * 7.2
    sun_bevel = clamp01(0.5 + (-gx * 0.62 - gy * 0.78) * 0.85)

    stone_rgb = stone_base[stone_id].copy()
    stone_rgb *= (0.93 + 0.14 * grain[..., None]) * (0.97 + 0.06 * fine[..., None])
    stone_rgb = lerp(stone_rgb, np.array([236, 228, 206], dtype=np.float32)[None, None, :], smoothstep(0.60, 0.94, sun_bevel)[..., None] * 0.48)
    stone_rgb = lerp(stone_rgb, np.array([134, 132, 130], dtype=np.float32)[None, None, :], smoothstep(0.38, 0.06, sun_bevel)[..., None] * 0.44)

    # Warm sandy-ochre dirt/mortar crevices (concept art sunlit dirt path!)
    mortar_dark = np.array([144, 115, 76], dtype=np.float32)
    mortar_warm = np.array([192, 162, 114], dtype=np.float32)
    mortar_hi = np.array([212, 186, 138], dtype=np.float32)
    mortar_rgb = lerp(mortar_dark[None, None, :], mortar_warm[None, None, :], clamp01(0.35 + 0.65 * dust)[..., None])
    mortar_rgb = lerp(mortar_rgb, mortar_hi[None, None, :], smoothstep(0.55, 0.86, grain)[..., None] * 0.48)
    seam_ao = 1.0 - smoothstep(0.015, 0.065, d_stone)
    mortar_rgb *= (1.0 - 0.22 * seam_ao[..., None])

    rgb = lerp(stone_rgb, mortar_rgb, mortar_mask[..., None])
    # Warm sandy dust softly encroaching onto flagstone borders
    edge_dust = (1.0 - smoothstep(0.05, 0.24, d_stone)) * smoothstep(0.42, 0.78, dust) * 0.42
    rgb = lerp(rgb, mortar_hi[None, None, :], edge_dust[..., None])

    # Delicate mossy edges nestled into damp mortar crevices
    moss_f = periodic_fbm(S, 5, 5, octaves=4, seed=320)
    moss_micro = periodic_fbm(S, 22, 22, octaves=3, seed=321)
    moss_seam = (1.0 - smoothstep(0.03, 0.16, d_stone)) * smoothstep(0.54, 0.74, moss_f) * smoothstep(0.32, 0.68, moss_micro)
    moss_col = lerp(
        np.array([82, 130, 60], dtype=np.float32)[None, None, :],
        np.array([146, 182, 76], dtype=np.float32)[None, None, :],
        moss_micro[..., None]
    )
    rgb = lerp(rgb, moss_col, clamp01(moss_seam * 0.90)[..., None])

    # Hand-painted mortar pebbles & tiny moss tufts
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    py_rng = random.Random(334)
    for _ in range(420):
        px, py = py_rng.uniform(0, S), py_rng.uniform(0, S)
        ix, iy = int(px) % S, int(py) % S
        if mortar_mask[iy, ix] > 0.52:
            r = py_rng.uniform(3.2, 8.5)
            if moss_f[iy, ix] > 0.56:
                c = py_rng.choice([(96, 146, 64), (126, 170, 72), (74, 120, 56)])
            else:
                c = py_rng.choice([(200, 174, 130), (168, 140, 98), (216, 196, 156)])
            draw_wrapped_ellipse(draw, px, py, r * 1.15, r * 0.85, c, S)

    return save_rgb_2x_to_1k(np.array(img, dtype=np.float32), "painterly_cobble_albedo.png")


# ==============================================================================
# 4. PAINTERLY RUIN STONE (1024x1024 seamless RGB)
# ==============================================================================

def generate_painterly_ruin_stone():
    """
    Weathered ancient temple limestone (warm pale ivory-grey) with subtle carved
    bevel panel seams, cool slate-blue recessed shadows, soft lichen speckles,
    and mossy upper weathering.
    """
    S = 2048
    u = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[:, None]

    chip_u = (periodic_fbm(S, 14, 14, octaves=4, persistence=0.55, seed=401) - 0.5) * 0.011
    chip_v = (periodic_fbm(S, 14, 14, octaves=4, persistence=0.55, seed=402) - 0.5) * 0.011
    uw = (u + chip_u) % 1.0
    vw = (v + chip_v) % 1.0

    rows, cols = 4, 3
    row_f = vw * rows
    row_idx = np.floor(row_f).astype(np.int32) % rows
    row_local = row_f - np.floor(row_f)

    row_offsets = np.array([0.0, 0.5, 0.25, 0.75], dtype=np.float32)
    col_f = (uw + row_offsets[row_idx]) * cols
    col_idx = np.floor(col_f).astype(np.int32) % cols
    col_local = col_f - np.floor(col_f)

    dh = np.minimum(row_local, 1.0 - row_local)
    dv = np.minimum(col_local, 1.0 - col_local) * (rows / cols)
    d_seam = np.minimum(dh, dv)

    d_panel_h = np.abs(dh - 0.13)
    d_panel_v = np.abs(dv - 0.13)
    inside_panel = (dh > 0.11) & (dv > 0.11)
    panel_groove = np.where(inside_panel, np.minimum(d_panel_h, d_panel_v), 1.0)
    carved_groove = 1.0 - smoothstep(0.008, 0.022, panel_groove)
    wear = periodic_fbm(S, 6, 6, octaves=4, seed=405)
    carved_groove *= smoothstep(0.28, 0.62, wear) * 0.55

    seam_depth = 1.0 - smoothstep(0.012, 0.042, d_seam)
    bevel_h = smoothstep(0.018, 0.085, d_seam)
    stone_grain = periodic_fbm(S, 8, 8, octaves=5, persistence=0.52, seed=408)
    pits = smoothstep(0.76, 0.90, periodic_fbm(S, 24, 24, octaves=3, seed=409))

    h = bevel_h * (0.88 + 0.12 * stone_grain) - 0.35 * seam_depth - 0.08 * carved_groove - 0.06 * pits
    h = gaussian_filter(h, sigma=1.3, mode="wrap")
    gx = (np.roll(h, -2, axis=1) - np.roll(h, 2, axis=1)) * 8.0
    gy = (np.roll(h, -2, axis=0) - np.roll(h, 2, axis=0)) * 8.0

    rng = np.random.default_rng(412)
    block_id = row_idx * cols + col_idx
    block_pal = np.array([
        [218, 214, 198],
        [208, 205, 191],
        [200, 198, 187],
        [222, 216, 197],
        [194, 194, 186],
    ], dtype=np.float32)
    rgb = block_pal[rng.integers(0, len(block_pal), size=rows * cols)][block_id].copy()

    wash = periodic_fbm(S, 4, 4, octaves=4, seed=415)
    rgb = lerp(rgb, np.array([216, 204, 178], dtype=np.float32)[None, None, :], smoothstep(0.52, 0.85, wash)[..., None] * 0.25)
    rgb = lerp(rgb, np.array([164, 172, 180], dtype=np.float32)[None, None, :], smoothstep(0.45, 0.14, wash)[..., None] * 0.24)
    rgb *= (0.94 + 0.12 * stone_grain[..., None])

    lit = clamp01(0.5 - gx * 0.55 - gy * 0.80)
    rgb = lerp(rgb, np.array([238, 234, 218], dtype=np.float32)[None, None, :], smoothstep(0.60, 0.92, lit)[..., None] * 0.50)
    rgb = lerp(rgb, np.array([118, 129, 142], dtype=np.float32)[None, None, :], smoothstep(0.38, 0.08, lit)[..., None] * 0.55)

    crevice_col = np.array([96, 108, 122], dtype=np.float32)
    rgb = lerp(rgb, crevice_col[None, None, :], clamp01(seam_depth * 0.82 + carved_groove * 0.42 + pits * 0.25)[..., None])

    moss_macro = periodic_fbm(S, 5, 4, octaves=4, seed=420)
    moss_drip = periodic_fbm(S, 14, 5, octaves=3, seed=421)
    upper_ledge = smoothstep(0.24, 0.01, row_local)
    moss_mask = upper_ledge * smoothstep(0.44, 0.72, moss_macro * 0.65 + moss_drip * 0.35) * (1.0 - seam_depth * 0.4)
    moss_col = lerp(
        np.array([86, 126, 62], dtype=np.float32)[None, None, :],
        np.array([142, 174, 78], dtype=np.float32)[None, None, :],
        smoothstep(0.3, 0.78, moss_drip)[..., None]
    )
    rgb = lerp(rgb, moss_col, clamp01(moss_mask * 0.85)[..., None])

    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    py_rng = random.Random(430)
    for _ in range(340):
        px, py = py_rng.uniform(0, S), py_rng.uniform(0, S)
        ix, iy = int(px) % S, int(py) % S
        if seam_depth[iy, ix] < 0.3 and wear[iy, ix] > 0.46:
            r = py_rng.uniform(3.5, 11.0)
            c = py_rng.choice([(166, 184, 144), (184, 198, 158), (148, 168, 122), (204, 206, 184)])
            draw_wrapped_ellipse(draw, px, py, r * py_rng.uniform(0.8, 1.4), r * py_rng.uniform(0.7, 1.2), c, S)

    return save_rgb_2x_to_1k(lerp(rgb, np.array(img, dtype=np.float32), 0.55), "painterly_ruin_stone.png")


# ==============================================================================
# 5. STYLIZED GNARLED OAK BARK (1024x1024 seamless RGB)
# ==============================================================================

def generate_stylized_bark():
    """
    Upgraded warm hand-painted gnarled oak bark with expressive vertical painted
    wood ridges (true vertically elongated anisotropic plates & flowing bark grain!),
    warm umber highlights, and cool brown-olive bark crevices.
    """
    S = 2048
    # Flowing sinusoidal gnarled bark warp (horizontal twist flowing along Y)
    wu = (periodic_fbm(S, 3, 2, octaves=4, persistence=0.52, seed=501) - 0.5) * 0.085
    wv = (periodic_fbm(S, 4, 2, octaves=3, persistence=0.50, seed=502) - 0.5) * 0.035

    # TRUE anisotropic vertically stretched bark ridges (anisotropic=True with nx=14, ny=3!)
    f1, f2, cid, dx_r, dy_r = periodic_voronoi(
        S, nx=14, ny=3, jitter=0.72, seed=505, warp_u=wu, warp_v=wv, stagger=0.45, anisotropic=True
    )
    edge = f2 - f1

    # Secondary fine vertical wood bark furrows
    sf1, sf2, _, _, _ = periodic_voronoi(
        S, nx=28, ny=5, jitter=0.76, seed=506, warp_u=wu * 1.15, warp_v=wv, anisotropic=True
    )
    s_edge = sf2 - sf1

    # Flowing vertical wood fiber striations
    fibers = periodic_fbm(S, 36, 4, octaves=4, persistence=0.55, seed=510)
    macro_flow = periodic_fbm(S, 8, 3, octaves=3, seed=511)

    ridge_h = (
        0.54 * smoothstep(0.04, 0.34, edge)
        + 0.22 * smoothstep(0.05, 0.30, s_edge)
        + 0.16 * fibers
        + 0.08 * macro_flow
    )
    ridge_h = gaussian_filter(ridge_h, sigma=1.6, mode="wrap")
    gx = (np.roll(ridge_h, -3, axis=1) - np.roll(ridge_h, 3, axis=1)) * 6.0

    crevice = 1.0 - smoothstep(0.02, 0.20, edge)
    sub_crevice = 1.0 - smoothstep(0.02, 0.14, s_edge)

    # Concept-art locked gnarled oak bark palette (warm sunlit umber ridges + cool olive-brown crevices)
    col_deep = np.array([50, 46, 36], dtype=np.float32)       # cool dark brown-olive crevice
    col_shadow = np.array([78, 63, 46], dtype=np.float32)     # deep umber shadow
    col_mid = np.array([116, 87, 60], dtype=np.float32)       # warm oak umber
    col_hi = np.array([152, 118, 82], dtype=np.float32)       # sunlit warm sienna ridge
    col_crest = np.array([178, 144, 102], dtype=np.float32)   # crisp golden-umber highlight

    t_tone = clamp01(ridge_h * 0.85 + 0.15 * macro_flow)
    rgb = ramp_array([col_deep, col_shadow, col_mid, col_hi], t_tone)

    # Directional ridge catchlight (expressive left-lit painted wood ridges!)
    catch = smoothstep(0.06, 0.42, -gx) * (1.0 - crevice * 0.85)
    rgb = lerp(rgb, col_crest[None, None, :], catch[..., None] * 0.65)

    # Cool brown-olive crevices & subtle moss tint in deepest fissures
    olive_crevice = np.array([62, 66, 44], dtype=np.float32)
    moss_var = periodic_fbm(S, 5, 3, octaves=3, seed=518)
    crev_col = lerp(col_deep[None, None, :], olive_crevice[None, None, :], smoothstep(0.45, 0.78, moss_var)[..., None])
    rgb = lerp(rgb, crev_col, clamp01(crevice * 0.86 + sub_crevice * 0.35)[..., None])

    # Subtle hand-painted vertical gouache brush strokes (softly blended along the ridge flow!)
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    py_rng = random.Random(526)
    for _ in range(750):
        px, py = py_rng.uniform(0, S), py_rng.uniform(0, S)
        ix, iy = int(px) % S, int(py) % S
        bc = rgb[iy, ix]
        is_ridge = ridge_h[iy, ix] > 0.52
        shift = py_rng.uniform(6, 22) if is_ridge else py_rng.uniform(-18, -4)
        c = tuple(max(0, min(255, int(bc[k] + shift))) for k in range(3))
        w = py_rng.uniform(8, 20)
        h_len = py_rng.uniform(95, 260)
        lean = float(wu[iy, ix]) * 2.8
        steps = 8
        left, right = [], []
        for i in range(steps + 1):
            t = i / steps
            env = math.sin(math.pi * t)
            sw = w * 0.5 * (0.20 + 0.80 * env)
            sy = py + (t - 0.5) * h_len
            sx = px + math.sin(t * math.pi) * lean * h_len * 0.25
            left.append((sx - sw, sy))
            right.append((sx + sw, sy))
        draw_wrapped_poly(draw, left + list(reversed(right)), c, S)

    arr = np.array(img, dtype=np.float32)
    soft = np.stack([gaussian_filter(arr[..., c], sigma=1.4, mode="wrap") for c in range(3)], axis=-1)
    blended = lerp(rgb, soft, 0.40)
    return save_rgb_2x_to_1k(blended, "stylized_bark.png")


# ==============================================================================
# 6. TREE CANOPY CARDS ATLAS (1024x1024 true-RGBA 2x2, NO DARK OUTLINES!)
# ==============================================================================

def painter_leaf_poly(cx, cy, length, width, angle, curl=0.0, pointed=0.8):
    steps = 10
    left, right = [], []
    for i in range(steps + 1):
        t = i / steps
        w_env = math.sin(math.pi * (t ** (0.68 if pointed > 0.5 else 0.85)))
        if pointed > 0.7:
            w_env *= (1.0 - 0.16 * t)
        w = width * 0.5 * w_env
        lx = (t - 0.5) * length
        bend = curl * ((t - 0.5) ** 2) * length * 0.32
        left.append(rot_pt(cx + lx, cy - w + bend, cx, cy, angle))
        right.append(rot_pt(cx + lx, cy + w + bend, cx, cy, angle))
    return left + list(reversed(right))


def maple_leaf_poly(cx, cy, size, angle):
    """Lush full 5-lobed painterly autumn maple leaf."""
    pts = []
    steps = 36
    for i in range(steps):
        th = (i / steps) * 2.0 * math.pi
        a = th - math.pi * 0.5
        lobe = 0.58 + 0.40 * (max(0.0, math.cos(2.5 * a)) ** 1.25) + 0.13 * math.cos(5.0 * a)
        diff = math.atan2(math.sin(a - math.pi), math.cos(a - math.pi))
        if abs(diff) < 0.44:
            lobe *= 0.42
        r = size * 0.5 * lobe
        pts.append(rot_pt(cx + r * math.cos(th), cy + r * math.sin(th), cx, cy, angle))
    return pts


def sakura_petal_poly(cx, cy, length, width, angle):
    pts = []
    steps = 18
    for i in range(steps):
        th = (i / steps) * 2.0 * math.pi
        x = math.cos(th)
        y = math.sin(th)
        rx = width * 0.5 * (0.72 + 0.28 * max(0.0, y))
        ry = length * 0.5
        notch = 0.16 * (max(0.0, y) ** 5) * (1.0 - min(1.0, abs(x) * 3.5))
        pts.append(rot_pt(cx + x * rx, cy + (y - notch) * ry, cx, cy, angle))
    return pts


def draw_painterly_leaf(draw, poly, base_col, hi_col=None, hi_strength=0.45):
    draw.polygon(poly, fill=base_col + (255,))
    if hi_col is not None and len(poly) >= 8:
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        inner = [(lerp(cx, p[0], 0.56), lerp(cy - 3.5, p[1], 0.56)) for p in poly[: len(poly) // 2 + 1]]
        if len(inner) >= 3:
            draw.polygon(inner, fill=lerp_col(base_col, hi_col, hi_strength) + (255,))


def paint_canopy_broadleaf_cell(cell_size, palette, seed=100, style="emerald"):
    """
    Lush, luminous, lineless Genshin/Ghibli canopy foliage cluster with generous UV padding.
    """
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cx, cy = cell_size * 0.5, cell_size * 0.51
    scale = cell_size * 0.80
    margin = cell_size * 0.085

    puffs = [
        (-0.24,  0.14, 0.21, 0.18),
        ( 0.24,  0.13, 0.21, 0.22),
        ( 0.00,  0.17, 0.23, 0.15),
        (-0.27, -0.02, 0.20, 0.46),
        ( 0.26, -0.04, 0.20, 0.50),
        (-0.12, -0.15, 0.22, 0.74),
        ( 0.14, -0.13, 0.21, 0.76),
        ( 0.00,  0.00, 0.24, 0.54),
        ( 0.00, -0.24, 0.18, 0.92),
    ]

    leaves = []
    for px, py, pr, lb in puffs:
        px_c = cx + px * scale
        py_c = cy + py * scale
        r_px = pr * scale

        # Layer 0: Clean jewel-like shadow foliage (tucked tighter for autumn maple!)
        r_mul0 = 0.96 if style == "autumn" else 1.05
        c0 = 28 if style != "autumn" else 24
        for _ in range(c0):
            ang_p = rng.uniform(0, math.tau)
            dist = (rng.random() ** 0.58) * r_px * r_mul0
            lx = max(margin, min(cell_size - margin, px_c + math.cos(ang_p) * dist))
            ly = max(margin, min(cell_size - margin, py_c + math.sin(ang_p) * dist))
            leaf_ang = math.atan2(ly - cy, lx - cx) + rng.uniform(-0.75, 0.75)
            y_light = clamp01_scalar(0.45 - (ly - cy) / (scale * 0.85) + lb * 0.22 + rng.uniform(-0.08, 0.08))
            t_col = clamp01_scalar(y_light * 0.38)
            leaves.append((0, ly, lx, ly, leaf_ang, t_col, rng.uniform(0.95, 1.32)))

        # Layer 1: Vibrant overlapping midtone brushstroke puffs
        c1 = 36 if style != "autumn" else 30
        for _ in range(c1):
            ang_p = rng.uniform(0, math.tau)
            dist = (rng.random() ** 0.62) * r_px * 0.96
            lx = max(margin, min(cell_size - margin, px_c + math.cos(ang_p) * dist))
            ly = max(margin, min(cell_size - margin, py_c + math.sin(ang_p) * dist - scale * 0.015))
            leaf_ang = math.atan2(ly - py_c, lx - px_c) + rng.uniform(-0.8, 0.8)
            local_top = clamp01_scalar(0.52 - (ly - py_c) / (r_px * 1.65))
            y_light = clamp01_scalar(0.45 - (ly - cy) / (scale * 0.80) * 0.55 + local_top * 0.38 + lb * 0.25)
            t_col = clamp01_scalar(0.24 + y_light * 0.54 + rng.uniform(-0.08, 0.08))
            leaves.append((1, t_col, lx, ly, leaf_ang, t_col, rng.uniform(0.82, 1.16)))

        # Layer 2: Sunlit crown highlight clusters
        if lb >= 0.30:
            c2 = int(22 * lb) + 8
            for _ in range(c2):
                ang_p = rng.uniform(-math.pi * 1.18, math.pi * 0.22)
                dist = (rng.random() ** 0.64) * r_px * 0.84
                lx = max(margin, min(cell_size - margin, px_c - scale * 0.014 + math.cos(ang_p) * dist))
                ly = max(margin, min(cell_size - margin, py_c - scale * 0.032 + math.sin(ang_p) * dist))
                leaf_ang = math.atan2(ly - py_c, lx - px_c) + rng.uniform(-0.65, 0.65)
                t_col = clamp01_scalar(0.64 + lb * 0.34 + rng.uniform(-0.08, 0.08))
                leaves.append((2, t_col, lx, ly, leaf_ang, t_col, rng.uniform(0.68, 1.00)))

    leaves.sort(key=lambda item: (item[0], item[1]))

    for layer_idx, _, lx, ly, leaf_ang, t_col, sz_mul in leaves:
        col = ramp_col(palette, t_col)
        hi_col = ramp_col(palette, min(1.0, t_col + 0.22)) if layer_idx >= 1 else None

        if style == "emerald":
            poly = painter_leaf_poly(lx, ly, cell_size * 0.095 * sz_mul, cell_size * 0.056 * sz_mul,
                                     leaf_ang, curl=rng.uniform(-0.35, 0.35), pointed=0.82)
            draw_painterly_leaf(draw, poly, col, hi_col, hi_strength=0.45)
        elif style == "autumn":
            poly = maple_leaf_poly(lx, ly, cell_size * 0.118 * sz_mul, leaf_ang)
            draw_painterly_leaf(draw, poly, col, hi_col, hi_strength=0.42)
        else:  # blossom
            if rng.random() < 0.42 and layer_idx >= 1:
                r_pet = cell_size * 0.044 * sz_mul
                base_a = rng.uniform(0, math.tau)
                for k in range(5):
                    pa = base_a + k * (math.tau / 5.0)
                    poly = sakura_petal_poly(lx + math.cos(pa) * r_pet * 0.58,
                                             ly + math.sin(pa) * r_pet * 0.58,
                                             r_pet * 1.15, r_pet * 0.85, pa - math.pi * 0.5)
                    p_col = ramp_col(palette, clamp01_scalar(t_col + rng.uniform(-0.05, 0.07)))
                    draw.polygon(poly, fill=p_col + (255,))
                cr = max(2.5, r_pet * 0.20)
                c_dot = (255, 220, 138, 255) if t_col > 0.55 else (238, 152, 168, 255)
                draw.ellipse((lx - cr, ly - cr, lx + cr, ly + cr), fill=c_dot)
            else:
                poly = sakura_petal_poly(lx, ly, cell_size * 0.082 * sz_mul, cell_size * 0.062 * sz_mul, leaf_ang)
                draw_painterly_leaf(draw, poly, col, hi_col, hi_strength=0.38)

    # Sunlit rim dabs at upper crown
    for _ in range(30):
        ang_p = rng.uniform(-math.pi * 0.92, -math.pi * 0.08)
        rad = rng.uniform(0.15, 0.33) * scale
        lx, ly = cx + math.cos(ang_p) * rad, cy + math.sin(ang_p) * rad * 0.92
        col = ramp_col(palette, rng.uniform(0.84, 1.0))
        if style == "autumn":
            poly = maple_leaf_poly(lx, ly, cell_size * rng.uniform(0.068, 0.095), rng.uniform(0, math.tau))
        elif style == "blossom":
            poly = sakura_petal_poly(lx, ly, cell_size * 0.065, cell_size * 0.048, rng.uniform(0, math.tau))
        else:
            poly = painter_leaf_poly(lx, ly, cell_size * 0.072, cell_size * 0.042, rng.uniform(0, math.tau), pointed=0.8)
        draw.polygon(poly, fill=col + (255,))

    return canvas


def paint_canopy_pine_cell(cell_size, seed=303):
    """
    Organic, cohesive, tiered sweeping Highland Pine / Cypress Bough Fan:
    Overlapping lush jade/sage conifer bough clusters with feathery sunlit needle tips
    and zero gaps or mechanical arcs!
    """
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cx, cy = cell_size * 0.50, cell_size * 0.54
    scale = cell_size * 0.78
    margin = cell_size * 0.085

    palette = [
        (30, 88, 76),    # deep clean pine-teal shadow
        (46, 118, 88),   # rich highland pine jade
        (72, 148, 96),   # vibrant conifer sage-emerald
        (124, 186, 102), # sunlit sage needle green
        (182, 222, 124), # luminous golden-sage tip
    ]

    # Asymmetrical organic conifer bough pads (x, y, rx, ry, light_bias, sweep_dir)
    boughs = [
        # Lower broad sweeping tier
        (-0.27,  0.18, 0.17, 0.11, 0.16, -1.0),
        ( 0.27,  0.17, 0.17, 0.11, 0.18,  1.0),
        (-0.09,  0.21, 0.18, 0.12, 0.14, -0.4),
        ( 0.10,  0.20, 0.18, 0.12, 0.18,  0.4),
        # Mid-lower overlapping lush tier
        (-0.29,  0.04, 0.16, 0.11, 0.42, -1.0),
        ( 0.28,  0.03, 0.16, 0.11, 0.45,  1.0),
        ( 0.00,  0.07, 0.22, 0.13, 0.40,  0.0),
        # Upper-mid sweeping tier
        (-0.18, -0.09, 0.17, 0.11, 0.68, -0.7),
        ( 0.18, -0.10, 0.17, 0.11, 0.72,  0.7),
        ( 0.00, -0.06, 0.19, 0.12, 0.66,  0.0),
        # Sunlit conical pine crown apex
        (-0.08, -0.20, 0.14, 0.10, 0.88, -0.4),
        ( 0.08, -0.21, 0.14, 0.10, 0.90,  0.4),
        ( 0.00, -0.27, 0.12, 0.09, 0.98,  0.0),
    ]

    def paint_needle_sprig(sx, sy, base_ang, length, t_col, n_needles=7):
        for i in range(n_needles):
            f = (i / max(1, n_needles - 1)) - 0.5
            ang = base_ang + f * 1.15 + rng.uniform(-0.08, 0.08)
            nl = length * (1.0 - 0.28 * abs(f)) * rng.uniform(0.85, 1.15)
            nw = nl * rng.uniform(0.24, 0.34)
            mx = max(margin, min(cell_size - margin, sx + math.cos(ang) * nl * 0.48))
            my = max(margin, min(cell_size - margin, sy + math.sin(ang) * nl * 0.48))
            col = ramp_col(palette, clamp01_scalar(t_col + (0.14 if abs(f) < 0.25 else -0.05) + rng.uniform(-0.05, 0.05)))
            poly = painter_leaf_poly(mx, my, nl, nw, ang, curl=f * 0.2, pointed=0.92)
            draw.polygon(poly, fill=col + (255,))

    # 3 back-to-front lush passes so boughs overlap organically with zero holes!
    for layer_i in range(3):
        for bx, by, rx, ry, lb, sdir in boughs:
            if layer_i == 2 and lb < 0.34:
                continue
            bx_c = cx + bx * scale
            by_c = cy + by * scale - layer_i * 0.018 * scale
            n_sprigs = 14 if layer_i < 2 else 9
            for _ in range(n_sprigs):
                ang_p = rng.uniform(0, math.tau)
                dist = (rng.random() ** 0.55)
                px = bx_c + math.cos(ang_p) * rx * scale * dist
                py = by_c + math.sin(ang_p) * ry * scale * dist
                # Sweeping pine bough direction (outward & gently drooping at outer tips)
                if abs(sdir) > 0.2:
                    sprig_ang = math.atan2(0.32 - layer_i * 0.22 + rng.uniform(-0.2, 0.2), sdir * 1.15)
                else:
                    sprig_ang = -math.pi * 0.5 + rng.uniform(-0.75, 0.75) if by < -0.15 else math.pi * 0.5 + rng.uniform(-0.9, 0.9)

                if layer_i == 0:
                    t_c = clamp01_scalar(lb * 0.42)
                    slen = scale * rng.uniform(0.11, 0.16)
                elif layer_i == 1:
                    t_c = clamp01_scalar(0.24 + lb * 0.56)
                    slen = scale * rng.uniform(0.095, 0.145)
                else:
                    t_c = clamp01_scalar(0.62 + lb * 0.36)
                    slen = scale * rng.uniform(0.075, 0.115)

                paint_needle_sprig(px, py, sprig_ang, slen, t_c, n_needles=7 if layer_i < 2 else 5)

    return canvas


def generate_tree_canopy_atlas():
    C2X, C1X = 1024, 512
    atlas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))

    c_emerald = paint_canopy_broadleaf_cell(
        C2X,
        palette=[
            (38, 104, 72),
            (62, 138, 68),
            (104, 174, 72),
            (168, 210, 82),
            (218, 238, 126),
        ],
        seed=601,
        style="emerald",
    )
    atlas.paste(downsample_cell_clean(c_emerald, C1X, C1X, pad_lr=20, pad_top=20, pad_bot=20), (0, 0))

    c_autumn = paint_canopy_broadleaf_cell(
        C2X,
        palette=[
            (156, 46, 42),
            (204, 88, 36),
            (236, 138, 38),
            (250, 194, 58),
            (255, 240, 152),
        ],
        seed=602,
        style="autumn",
    )
    atlas.paste(downsample_cell_clean(c_autumn, C1X, C1X, pad_lr=20, pad_top=20, pad_bot=20), (C1X, 0))

    c_pine = paint_canopy_pine_cell(C2X, seed=603)
    atlas.paste(downsample_cell_clean(c_pine, C1X, C1X, pad_lr=20, pad_top=20, pad_bot=20), (0, C1X))

    c_blossom = paint_canopy_broadleaf_cell(
        C2X,
        palette=[
            (208, 106, 136),
            (234, 144, 170),
            (248, 184, 204),
            (255, 218, 228),
            (255, 246, 248),
        ],
        seed=604,
        style="blossom",
    )
    atlas.paste(downsample_cell_clean(c_blossom, C1X, C1X, pad_lr=20, pad_top=20, pad_bot=20), (C1X, C1X))

    path = os.path.join(OUT_DIR, "tree_canopy_cards_rgba.png")
    atlas.save(path, optimize=True)
    return path


# ==============================================================================
# 7. MEADOW FOLIAGE CARDS ATLAS (1024x1024 true-RGBA 3x3, ZERO CROSS-CELL BLEED)
# ==============================================================================

def draw_tapered_blade(draw, x0, y0, x1, y1, ctrl_x, ctrl_y, base_w, col_base, col_tip, steps=28):
    """Smoothly graded curved feathery grass blade (28 micro-segments -> zero visible banding!)."""
    pts_c = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        pts_c.append((
            mt * mt * x0 + 2 * mt * t * ctrl_x + t * t * x1,
            mt * mt * y0 + 2 * mt * t * ctrl_y + t * t * y1,
        ))

    for i in range(steps):
        t0 = i / steps
        t1 = (i + 1) / steps
        p0, p1 = pts_c[i], pts_c[i + 1]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dist = math.hypot(dx, dy) + 1e-6
        nx, ny = -dy / dist, dx / dist

        w0 = base_w * ((1.0 - t0) ** 0.88)
        w1 = base_w * ((1.0 - t1) ** 0.88)
        # Overlap slightly (+0.6px along tangent) to prevent sub-pixel seam slits
        ox, oy = (dx / dist) * 0.6, (dy / dist) * 0.6
        seg = [
            (p0[0] - nx * w0 - ox, p0[1] - ny * w0 - oy),
            (p0[0] + nx * w0 - ox, p0[1] + ny * w0 - oy),
            (p1[0] + nx * w1 + ox, p1[1] + ny * w1 + oy),
            (p1[0] - nx * w1 + ox, p1[1] - ny * w1 + oy),
        ]
        col = lerp_col(col_base, col_tip, ((t0 + t1) * 0.5) ** 0.92)
        draw.polygon(seg, fill=col + (255,))


def paint_meadow_grass_cell(cell_size, style="windswept", seed=11):
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    pad_x = cell_size * 0.085
    pad_top = cell_size * 0.085
    base_y = cell_size * 0.960
    cx = cell_size * 0.50

    n_blades = 28 if style == "windswept" else (24 if style == "broad" else 26)

    for i in range(n_blades):
        depth = i / max(1, n_blades - 1)
        spread = rng.uniform(-0.27, 0.27)
        bx = cx + spread * cell_size

        if style == "windswept":
            h = cell_size * rng.uniform(0.45, 0.80)
            lean = cell_size * rng.uniform(0.15, 0.34)
            x1 = max(pad_x, min(cell_size - pad_x, bx + lean))
            y1 = max(pad_top, base_y - h)
            ctrl_x = bx + lean * 0.24
            ctrl_y = base_y - h * 0.64
            bw = cell_size * rng.uniform(0.013, 0.022)
        elif style == "broad":
            h = cell_size * rng.uniform(0.44, 0.78)
            fan = spread * cell_size * rng.uniform(0.95, 1.48) + rng.uniform(-0.05, 0.05) * cell_size
            x1 = max(pad_x, min(cell_size - pad_x, bx + fan))
            y1 = max(pad_top, base_y - h)
            ctrl_x = bx + fan * 0.30
            ctrl_y = base_y - h * 0.68
            bw = cell_size * rng.uniform(0.020, 0.032)
        else:  # highland
            h = cell_size * rng.uniform(0.42, 0.74)
            fan = spread * cell_size * rng.uniform(0.82, 1.32) + rng.uniform(-0.06, 0.10) * cell_size
            x1 = max(pad_x, min(cell_size - pad_x, bx + fan))
            y1 = max(pad_top, base_y - h)
            ctrl_x = bx + fan * 0.28
            ctrl_y = base_y - h * 0.64
            bw = cell_size * rng.uniform(0.013, 0.023)

        if depth < 0.36:
            c_base, c_tip = (46, 102, 54), (118, 174, 68)
        elif depth < 0.70:
            c_base, c_tip = (64, 128, 60), (168, 208, 80)
        else:
            c_base, c_tip = (82, 148, 64), (210, 232, 104)

        draw_tapered_blade(draw, bx, base_y, x1, y1, ctrl_x, ctrl_y, bw, c_base, c_tip, steps=26)

    if style == "highland":
        for k in range(4):
            bx = cx + (k - 1.5) * cell_size * 0.092
            lean = (k - 1.5) * cell_size * 0.095 + cell_size * 0.04
            h = cell_size * rng.uniform(0.68, 0.80)
            x1 = max(pad_x + 14, min(cell_size - pad_x - 14, bx + lean))
            y1 = max(pad_top + 14, base_y - h)
            ctrl_x = bx + lean * 0.30
            ctrl_y = base_y - h * 0.66
            draw_tapered_blade(draw, bx, base_y, x1, y1, ctrl_x, ctrl_y, cell_size * 0.008, (76, 136, 64), (186, 212, 92), steps=20)
            for s in range(7):
                t = 0.72 + (s / 6.0) * 0.28
                mt = 1.0 - t
                sx = mt * mt * bx + 2 * mt * t * ctrl_x + t * t * x1
                sy = mt * mt * base_y + 2 * mt * t * ctrl_y + t * t * y1
                for side in (-1, 1):
                    ang = -math.pi * 0.5 + side * 0.52 + lean / cell_size * 0.5
                    poly = painter_leaf_poly(sx + side * 5.5, sy, cell_size * 0.034, cell_size * 0.013, ang, pointed=0.9)
                    col = lerp_col((206, 224, 114), (242, 236, 154), s / 6.0)
                    draw.polygon(poly, fill=col + (255,))

    return canvas


def paint_meadow_fern_cell(cell_size, seed=21):
    """Gracefully arching woodland fern fronds drooping naturally outward at tips."""
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cx = cell_size * 0.50
    base_y = cell_size * 0.955
    pad = cell_size * 0.095

    # 5 sweeping arching fern fronds (graceful parabola droop at outer tips!)
    # (tip_x_off, tip_y_h, ctrl_x_off, ctrl_y_h, bright)
    fronds = [
        (-0.37, 0.52, -0.22, 0.80, 0.18),
        ( 0.37, 0.50,  0.22, 0.78, 0.24),
        (-0.24, 0.72, -0.10, 0.88, 0.58),
        ( 0.25, 0.70,  0.11, 0.86, 0.64),
        ( 0.04, 0.80, -0.02, 0.86, 0.92),
    ]

    for tx_o, th_o, cx_o, ch_o, bright in fronds:
        x0 = cx + tx_o * cell_size * 0.10
        y0 = base_y
        x1 = max(pad, min(cell_size - pad, cx + tx_o * cell_size))
        y1 = max(pad, base_y - th_o * cell_size)
        ctrl_x = cx + cx_o * cell_size
        ctrl_y = max(pad, base_y - ch_o * cell_size)

        stem_base = lerp_col((36, 94, 54), (62, 130, 62), bright)
        stem_tip = lerp_col((104, 168, 72), (174, 216, 94), bright)
        draw_tapered_blade(draw, x0, y0, x1, y1, ctrl_x, ctrl_y, cell_size * 0.011, stem_base, stem_tip, steps=20)

        n_pairs = 14
        for i in range(n_pairs):
            t = 0.14 + (i / (n_pairs - 1)) * 0.84
            mt = 1.0 - t
            px = mt * mt * x0 + 2 * mt * t * ctrl_x + t * t * x1
            py = mt * mt * y0 + 2 * mt * t * ctrl_y + t * t * y1
            tx = 2 * mt * (ctrl_x - x0) + 2 * t * (x1 - ctrl_x)
            ty = 2 * mt * (ctrl_y - y0) + 2 * t * (y1 - ctrl_y)
            tang = math.atan2(ty, tx)

            env = math.sin(math.pi * ((t - 0.08) / 0.95)) ** 0.72
            plen = cell_size * (0.036 + 0.080 * env)
            pw = cell_size * (0.015 + 0.020 * env)

            for side in (-1, 1):
                pang = tang + side * (1.10 - 0.34 * t)
                lx = px + math.cos(pang) * plen * 0.46
                ly = py + math.sin(pang) * plen * 0.46
                if lx < pad * 0.85 or lx > cell_size - pad * 0.85 or ly < pad * 0.85 or ly > base_y:
                    continue
                lt = clamp01_scalar(bright * 0.44 + t * 0.56 + rng.uniform(-0.06, 0.06))
                col = ramp_col([(34, 98, 60), (64, 142, 66), (118, 184, 76), (182, 222, 98)], lt)
                poly = painter_leaf_poly(lx, ly, plen, pw, pang, curl=side * 0.24, pointed=0.88)
                draw.polygon(poly, fill=col + (255,))

    return canvas


def paint_meadow_clover_cell(cell_size, seed=22):
    """Lush dense low clover & wild leaf groundcover mound (full leafy carpet, no leggy sticks!)."""
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cx = cell_size * 0.50
    base_y = cell_size * 0.955
    pad = cell_size * 0.09

    # Low curving broad meadow leaves anchoring the groundcover base
    for i in range(18):
        bx = cx + rng.uniform(-0.30, 0.30) * cell_size
        h = cell_size * rng.uniform(0.16, 0.36)
        x1 = max(pad, min(cell_size - pad, bx + rng.uniform(-0.14, 0.14) * cell_size))
        draw_tapered_blade(draw, bx, base_y, x1, base_y - h, (bx + x1) * 0.5, base_y - h * 0.65,
                           cell_size * 0.015, (38, 96, 56), (98, 158, 66), steps=12)

    # 38 lush overlapping 3-leaf clover rosettes packed into a charming rounded mound
    rosettes = []
    for _ in range(38):
        rx = cx + rng.uniform(-0.34, 0.34) * cell_size
        arch = max(0.0, 1.0 - ((rx - cx) / (cell_size * 0.39)) ** 2)
        ry = base_y - cell_size * (0.06 + arch * rng.uniform(0.05, 0.44) + rng.uniform(0.0, 0.10))
        ry = max(pad + cell_size * 0.24, min(base_y - cell_size * 0.05, ry))
        light = clamp01_scalar((base_y - ry) / (cell_size * 0.52) + rng.uniform(-0.10, 0.12))
        rosettes.append((light, rx, ry, rng.uniform(0.052, 0.082) * cell_size, rng.uniform(0, math.tau)))

    rosettes.sort(key=lambda r: r[0])

    for light, rx, ry, r_sz, ang0 in rosettes:
        # Short curving stem tucked naturally beneath leaves
        draw_tapered_blade(draw, rx + rng.uniform(-18, 18), base_y, rx, ry + r_sz * 0.2,
                           rx + rng.uniform(-12, 12), (base_y + ry) * 0.55,
                           cell_size * 0.008, (40, 98, 54), (86, 144, 64), steps=8)
        base_col = ramp_col([(36, 102, 60), (68, 144, 66), (114, 182, 74), (172, 216, 92)], light)
        chevron_col = lerp_col(base_col, (226, 240, 148), 0.52)

        for k in range(3):
            a = ang0 + k * (math.tau / 3.0)
            lx = max(pad, min(cell_size - pad, rx + math.cos(a) * r_sz * 0.54))
            ly = max(pad, min(base_y - 6, ry + math.sin(a) * r_sz * 0.54))
            poly = sakura_petal_poly(lx, ly, r_sz * 1.06, r_sz * 0.98, a - math.pi * 0.5)
            draw.polygon(poly, fill=base_col + (255,))
            inner = sakura_petal_poly(
                rx + math.cos(a) * r_sz * 0.40,
                ry + math.sin(a) * r_sz * 0.40,
                r_sz * 0.44, r_sz * 0.44, a - math.pi * 0.5
            )
            draw.polygon(inner, fill=chevron_col + (255,))

    # 4 charming white-cream clover blossoms peeking just above the leafy cushion
    for bx_off, by_off in [(-0.18, 0.42), (-0.02, 0.54), (0.14, 0.48), (0.24, 0.34)]:
        fx = cx + bx_off * cell_size
        fy = base_y - by_off * cell_size
        draw_tapered_blade(draw, fx + 8, base_y, fx, fy, fx - 6, (base_y + fy) * 0.55,
                           cell_size * 0.007, (54, 118, 58), (124, 178, 74), steps=8)
        for p in range(9):
            pa = p * (math.tau / 9.0)
            pr = cell_size * 0.024
            ex = fx + math.cos(pa) * pr * 0.62
            ey = fy + math.sin(pa) * pr * 0.62
            c = (252, 250, 236, 255) if p % 2 == 0 else (238, 242, 214, 255)
            draw.ellipse((ex - pr * 0.56, ey - pr * 0.56, ex + pr * 0.56, ey + pr * 0.56), fill=c)
        draw.ellipse((fx - 7, fy - 7, fx + 7, fy + 7), fill=(248, 224, 134, 255))

    return canvas


def paint_meadow_bush_cell(cell_size, seed=23):
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cx = cell_size * 0.50
    base_y = cell_size * 0.945
    margin = cell_size * 0.105  # strictly safe margin so zero divider touch!

    palette = [
        (36, 98, 66),
        (60, 134, 66),
        (106, 174, 72),
        (168, 210, 84),
        (218, 238, 128),
    ]

    puffs = [
        (-0.24, 0.79, 0.15, 0.15),
        ( 0.24, 0.79, 0.15, 0.18),
        ( 0.00, 0.81, 0.18, 0.14),
        (-0.22, 0.60, 0.16, 0.44),
        ( 0.22, 0.60, 0.16, 0.48),
        ( 0.00, 0.62, 0.19, 0.52),
        (-0.13, 0.43, 0.16, 0.76),
        ( 0.13, 0.44, 0.15, 0.78),
        ( 0.00, 0.35, 0.14, 0.94),
    ]

    leaves = []
    for px, py, pr, lb in puffs:
        px_c = cx + px * cell_size
        py_c = py * cell_size
        r_px = pr * cell_size
        for layer_i, count, t_lo, t_hi, sz_lo, sz_hi in [
            (0, 18, 0.0, 0.35, 0.082, 0.110),
            (1, 24, 0.25, 0.75, 0.070, 0.096),
            (2, 14, 0.65, 1.00, 0.054, 0.078),
        ]:
            if layer_i == 2 and lb < 0.35:
                continue
            for _ in range(count):
                ang = rng.uniform(0, math.tau)
                dist = (rng.random() ** 0.58) * r_px
                lx = max(margin, min(cell_size - margin, px_c + math.cos(ang) * dist))
                ly = max(margin, min(base_y - margin * 0.3, py_c + math.sin(ang) * dist - layer_i * 0.012 * cell_size))
                leaf_ang = math.atan2(ly - py_c, lx - px_c) + rng.uniform(-0.7, 0.7)
                t_col = clamp01_scalar(lerp(t_lo, t_hi, lb) + rng.uniform(-0.08, 0.08))
                leaves.append((layer_i, t_col, lx, ly, leaf_ang, rng.uniform(sz_lo, sz_hi) * cell_size))

    leaves.sort(key=lambda x: (x[0], x[1]))
    for layer_i, t_col, lx, ly, leaf_ang, sz in leaves:
        col = ramp_col(palette, t_col)
        hi = ramp_col(palette, min(1.0, t_col + 0.20)) if layer_i >= 1 else None
        poly = painter_leaf_poly(lx, ly, sz, sz * 0.62, leaf_ang, curl=rng.uniform(-0.25, 0.25), pointed=0.78)
        draw_painterly_leaf(draw, poly, col, hi, hi_strength=0.42)

    return canvas


def paint_meadow_lupine_daisy_cell(cell_size, seed=31):
    """
    Purple Lupine (with painterly teardrop florets) & Crisp White Daisy Wildflower Cluster
    matching the foreground of concept_sunlit_highlands.jpg.
    """
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cx = cell_size * 0.50
    base_y = cell_size * 0.955
    pad = cell_size * 0.09

    for i in range(18):
        bx = cx + rng.uniform(-0.26, 0.26) * cell_size
        h = cell_size * rng.uniform(0.32, 0.56)
        x1 = max(pad, min(cell_size - pad, bx + rng.uniform(-0.18, 0.18) * cell_size))
        c_b = (44, 102, 56) if i < 9 else (64, 132, 62)
        c_t = (116, 174, 70) if i < 9 else (172, 212, 84)
        draw_tapered_blade(draw, bx, base_y, x1, base_y - h, (bx + x1) * 0.5, base_y - h * 0.62,
                           cell_size * 0.015, c_b, c_t, steps=16)

    lupine_pal = [
        (102, 68, 172),
        (140, 98, 212),
        (178, 138, 240),
        (220, 192, 254),
    ]
    spikes = [
        (-0.16, 0.74, -0.05),
        ( 0.02, 0.83,  0.02),
        ( 0.18, 0.67,  0.06),
    ]
    for sx_off, sh, lean in spikes:
        x0 = cx + sx_off * cell_size * 0.62
        x1 = cx + (sx_off + lean) * cell_size
        y1 = max(pad + 14, base_y - sh * cell_size)
        ctrl_x = (x0 + x1) * 0.5 + lean * cell_size * 0.2
        ctrl_y = (base_y + y1) * 0.5

        draw_tapered_blade(draw, x0, base_y, x1, y1 + cell_size * 0.05, ctrl_x, ctrl_y,
                           cell_size * 0.011, (48, 108, 56), (104, 162, 68), steps=14)

        # Painterly teardrop lupine florets arranged in graceful ascending whorls
        n_tiers = 12
        for tier in range(n_tiers):
            f = tier / (n_tiers - 1)
            t = 0.45 + f * 0.55
            mt = 1.0 - t
            px = mt * mt * x0 + 2 * mt * t * ctrl_x + t * t * x1
            py = mt * mt * base_y + 2 * mt * t * ctrl_y + t * t * y1
            spread_r = cell_size * (0.048 * (1.0 - f * 0.75) + 0.006)
            n_fl = 5 if f < 0.70 else 3
            for k in range(n_fl):
                u_fl = (k / max(1, n_fl - 1)) * 2.0 - 1.0  # -1..1
                ox = u_fl * spread_r
                oy = rng.uniform(-3, 3)
                fl_len = cell_size * (0.040 * (1.0 - f * 0.48) + 0.016)
                fl_w = fl_len * 0.68
                fl_ang = -math.pi * 0.5 + u_fl * 0.72
                col = ramp_col(lupine_pal, clamp01_scalar(0.14 + f * 0.66 + (0.16 if u_fl < 0 else -0.06)))
                hi = ramp_col(lupine_pal, min(1.0, 0.50 + f * 0.50))
                poly = painter_leaf_poly(px + ox, py + oy, fl_len, fl_w, fl_ang, pointed=0.65)
                draw_painterly_leaf(draw, poly, col, hi, hi_strength=0.45)

    daisies = [
        (-0.27, 0.46, 0.060),
        (-0.10, 0.35, 0.056),
        ( 0.14, 0.39, 0.062),
        ( 0.27, 0.48, 0.054),
        ( 0.01, 0.47, 0.054),
    ]
    for dx_off, dh, d_rad in daisies:
        fx = cx + dx_off * cell_size
        fy = base_y - dh * cell_size
        r_px = d_rad * cell_size
        draw_tapered_blade(draw, fx - dx_off * cell_size * 0.24, base_y, fx, fy,
                           fx - dx_off * cell_size * 0.1, (base_y + fy) * 0.5,
                           cell_size * 0.008, (54, 118, 58), (118, 174, 72), steps=10)
        n_pet = 9
        ang0 = rng.uniform(0, math.tau)
        for p in range(n_pet):
            pa = ang0 + p * (math.tau / n_pet)
            poly = painter_leaf_poly(fx + math.cos(pa) * r_px * 0.58,
                                     fy + math.sin(pa) * r_px * 0.58,
                                     r_px * 0.95, r_px * 0.38, pa, pointed=0.45)
            p_col = (254, 253, 246) if math.sin(pa) < 0.2 else (232, 236, 234)
            draw.polygon(poly, fill=p_col + (255,))
        cr = r_px * 0.29
        draw.ellipse((fx - cr, fy - cr, fx + cr, fy + cr), fill=(236, 178, 36, 255))
        draw.ellipse((fx - cr * 0.72, fy - cr * 0.76, fx + cr * 0.48, fy + cr * 0.44), fill=(254, 226, 92, 255))

    return canvas


def paint_meadow_buttercup_cell(cell_size, seed=32):
    """Golden Buttercup & Fluffy Warm Dandelion Cluster."""
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cx = cell_size * 0.50
    base_y = cell_size * 0.955
    pad = cell_size * 0.09

    for i in range(18):
        bx = cx + rng.uniform(-0.27, 0.27) * cell_size
        h = cell_size * rng.uniform(0.32, 0.60)
        x1 = max(pad, min(cell_size - pad, bx + rng.uniform(-0.18, 0.18) * cell_size))
        c_b = (48, 108, 58) if i < 9 else (68, 136, 64)
        c_t = (132, 184, 74) if i < 9 else (184, 218, 92)
        draw_tapered_blade(draw, bx, base_y, x1, base_y - h, (bx + x1) * 0.5, base_y - h * 0.62,
                           cell_size * 0.015, c_b, c_t, steps=16)

    # 2 Radiant Painterly Dandelion Blooms (multi-layered serrated golden-sunburst petals!)
    for dx_off, dh, dr in [(-0.19, 0.74, 0.070), (0.21, 0.70, 0.064)]:
        fx = cx + dx_off * cell_size
        fy = base_y - dh * cell_size
        r_px = dr * cell_size
        draw_tapered_blade(draw, fx - dx_off * cell_size * 0.22, base_y, fx, fy,
                           fx - dx_off * cell_size * 0.08, (base_y + fy) * 0.5,
                           cell_size * 0.008, (64, 128, 60), (144, 192, 80), steps=12)
        # Outer warm dandelion-gold ray florets
        for k in range(18):
            ka = k * (math.tau / 18.0) + rng.uniform(-0.04, 0.04)
            poly = painter_leaf_poly(fx + math.cos(ka) * r_px * 0.58,
                                     fy + math.sin(ka) * r_px * 0.58,
                                     r_px * 0.88, r_px * 0.22, ka, pointed=0.85)
            col = (242, 184, 34) if k % 2 == 0 else (255, 216, 68)
            draw.polygon(poly, fill=col + (255,))
        # Inner bright cream-yellow ray ring
        for k in range(12):
            ka = k * (math.tau / 12.0) + 0.15
            poly = painter_leaf_poly(fx + math.cos(ka) * r_px * 0.36,
                                     fy + math.sin(ka) * r_px * 0.36,
                                     r_px * 0.55, r_px * 0.18, ka, pointed=0.8)
            draw.polygon(poly, fill=(255, 240, 124, 255))
        draw.ellipse((fx - r_px * 0.22, fy - r_px * 0.22, fx + r_px * 0.22, fy + r_px * 0.22), fill=(224, 146, 22, 255))

    buttercups = [
        (-0.26, 0.50, 0.058),
        (-0.08, 0.66, 0.068),
        ( 0.08, 0.76, 0.072),
        ( 0.25, 0.52, 0.060),
        (-0.14, 0.40, 0.054),
        ( 0.11, 0.44, 0.060),
        ( 0.00, 0.54, 0.066),
    ]
    for bx_off, bh, b_rad in buttercups:
        fx = cx + bx_off * cell_size
        fy = base_y - bh * cell_size
        r_px = b_rad * cell_size
        draw_tapered_blade(draw, fx - bx_off * cell_size * 0.24, base_y, fx, fy,
                           fx - bx_off * cell_size * 0.1, (base_y + fy) * 0.52,
                           cell_size * 0.009, (52, 118, 58), (126, 182, 74), steps=10)
        ang0 = rng.uniform(0, math.tau)
        for p in range(5):
            pa = ang0 + p * (math.tau / 5.0)
            poly = sakura_petal_poly(fx + math.cos(pa) * r_px * 0.52,
                                     fy + math.sin(pa) * r_px * 0.52,
                                     r_px * 0.98, r_px * 0.90, pa - math.pi * 0.5)
            t_p = clamp01_scalar(0.55 - math.sin(pa) * 0.38)
            p_col = ramp_col([(232, 152, 26), (248, 198, 42), (255, 228, 86), (255, 246, 152)], t_p)
            draw.polygon(poly, fill=p_col + (255,))
            in_poly = sakura_petal_poly(fx + math.cos(pa) * r_px * 0.58,
                                        fy + math.sin(pa) * r_px * 0.58,
                                        r_px * 0.52, r_px * 0.48, pa - math.pi * 0.5)
            draw.polygon(in_poly, fill=(255, 242, 138, 255))
        cr = r_px * 0.24
        draw.ellipse((fx - cr, fy - cr, fx + cr, fy + cr), fill=(214, 126, 22, 255))
        draw.ellipse((fx - cr * 0.55, fy - cr * 0.55, fx + cr * 0.55, fy + cr * 0.55), fill=(252, 206, 62, 255))

    return canvas


def paint_meadow_mana_cell(cell_size, seed=33):
    """
    Delicate Glowing Cyan Mana-Rune Blossom Cluster with strictly contained cyan aura
    so zero alpha ever reaches cell dividers!
    """
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cx = cell_size * 0.50
    base_y = cell_size * 0.955
    pad = cell_size * 0.10

    for i in range(16):
        bx = cx + rng.uniform(-0.23, 0.23) * cell_size
        h = cell_size * rng.uniform(0.30, 0.56)
        x1 = max(pad, min(cell_size - pad, bx + rng.uniform(-0.16, 0.16) * cell_size))
        c_b = (22, 82, 78) if i < 8 else (34, 108, 96)
        c_t = (56, 152, 136) if i < 8 else (88, 188, 174)
        draw_tapered_blade(draw, bx, base_y, x1, base_y - h, (bx + x1) * 0.5, base_y - h * 0.62,
                           cell_size * 0.014, c_b, c_t, steps=16)

    # Kept cleanly within bh <= 0.77 so soft cyan halo never nears top divider!
    blooms = [
        (-0.22, 0.56, 0.064),
        (-0.08, 0.69, 0.076),
        ( 0.06, 0.76, 0.080),
        ( 0.21, 0.60, 0.068),
        ( 0.11, 0.49, 0.062),
        (-0.04, 0.52, 0.060),
    ]

    halo_layer = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
    h_draw = ImageDraw.Draw(halo_layer)
    for bx_off, bh, b_rad in blooms:
        fx = cx + bx_off * cell_size
        fy = base_y - bh * cell_size
        hr = b_rad * cell_size * 1.25
        h_draw.ellipse((fx - hr, fy - hr, fx + hr, fy + hr), fill=(72, 232, 255, 130))
    halo_layer = halo_layer.filter(ImageFilter.GaussianBlur(radius=cell_size * 0.016))

    for bx_off, bh, _ in blooms:
        fx = cx + bx_off * cell_size
        fy = base_y - bh * cell_size
        draw_tapered_blade(draw, cx + bx_off * cell_size * 0.44, base_y, fx, fy,
                           fx - bx_off * cell_size * 0.14, (base_y + fy) * 0.52,
                           cell_size * 0.009, (26, 94, 88), (74, 198, 206), steps=14)

    canvas = Image.alpha_composite(canvas, halo_layer)
    draw = ImageDraw.Draw(canvas)

    for bx_off, bh, b_rad in blooms:
        fx = cx + bx_off * cell_size
        fy = base_y - bh * cell_size
        r_px = b_rad * cell_size
        ang0 = -math.pi * 0.5 + rng.uniform(-0.25, 0.25)

        for p in range(5):
            pa = ang0 + p * (math.tau / 5.0)
            poly = painter_leaf_poly(fx + math.cos(pa) * r_px * 0.56,
                                     fy + math.sin(pa) * r_px * 0.56,
                                     r_px * 1.08, r_px * 0.50, pa, pointed=0.92)
            draw.polygon(poly, fill=(68, 224, 255, 255))
            in_poly = painter_leaf_poly(fx + math.cos(pa) * r_px * 0.46,
                                        fy + math.sin(pa) * r_px * 0.46,
                                        r_px * 0.72, r_px * 0.28, pa, pointed=0.92)
            draw.polygon(in_poly, fill=(182, 250, 255, 255))

        cr = r_px * 0.26
        draw.ellipse((fx - cr, fy - cr, fx + cr, fy + cr), fill=(244, 255, 255, 255))

    for _ in range(12):
        mx = cx + rng.uniform(-0.28, 0.28) * cell_size
        my = base_y - rng.uniform(0.48, 0.80) * cell_size
        mr = cell_size * rng.uniform(0.008, 0.014)
        draw.ellipse((mx - mr, my - mr, mx + mr, my + mr), fill=(198, 252, 255, 255))

    return canvas


def generate_meadow_foliage_atlas():
    S = 1024
    xs = [0, 341, 683, 1024]
    ys = [0, 341, 683, 1024]
    C2X = 684

    atlas = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    builders = [
        (0, 0, lambda: paint_meadow_grass_cell(C2X, style="windswept", seed=701)),
        (1, 0, lambda: paint_meadow_grass_cell(C2X, style="broad", seed=702)),
        (2, 0, lambda: paint_meadow_grass_cell(C2X, style="highland", seed=703)),
        (0, 1, lambda: paint_meadow_fern_cell(C2X, seed=711)),
        (1, 1, lambda: paint_meadow_clover_cell(C2X, seed=712)),
        (2, 1, lambda: paint_meadow_bush_cell(C2X, seed=713)),
        (0, 2, lambda: paint_meadow_lupine_daisy_cell(C2X, seed=721)),
        (1, 2, lambda: paint_meadow_buttercup_cell(C2X, seed=722)),
        (2, 2, lambda: paint_meadow_mana_cell(C2X, seed=723)),
    ]

    for col, row, fn in builders:
        x0, x1 = xs[col], xs[col + 1]
        y0, y1 = ys[row], ys[row + 1]
        cell_2x = fn()
        cell_1x = downsample_cell_clean(cell_2x, x1 - x0, y1 - y0, alpha_thresh=16, pad_lr=16, pad_top=16, pad_bot=10)
        atlas.paste(cell_1x, (x0, y0))

    path = os.path.join(OUT_DIR, "meadow_foliage_cards_rgba.png")
    atlas.save(path, optimize=True)
    return path


# ==============================================================================
# 8. SKY CUMULUS CLOUD CARDS ATLAS (1024x1024 true-RGBA 2x2, RAYMARCHED SHINKAI)
# ==============================================================================

def paint_shinkai_cumulus_cell(cell_size, seed=1, style="tower"):
    """
    Monumental Makoto Shinkai / Genshin Impact sculpted cumulus clouds!
    Uses smooth union of dozens of multi-tiered cloud billows + FBM cauliflower edge ruffling
    + 12-step volumetric directional self-shadowing toward the golden-hour sun!
    Produces authentic painterly cel-sculpted billows:
      - Crisp warm sunlit ivory-gold top-right rims
      - Luminous creamy white sunlit cloud domes
      - Soft lavender-cerulean mid-shadows sculpted organically into billow crevices
      - Integrated cool azure flat undersides (NO detached blue bar, NO bubble seams, ZERO dark halo!)
    """
    rng = random.Random(seed)
    N = cell_size
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / float(N)

    # Primary sculpted cumulus structure: (cx, cy, rx, ry, weight)
    if style == "tower":
        # Monumental asymmetric towering cumulus (matching left-center cloud in concept art!)
        lobes = [
            # Broad cumulus base
            (0.22, 0.72, 0.14, 0.10, 0.80),
            (0.37, 0.71, 0.18, 0.12, 0.92),
            (0.54, 0.71, 0.19, 0.12, 0.95),
            (0.70, 0.72, 0.16, 0.10, 0.84),
            (0.82, 0.74, 0.10, 0.07, 0.65),
            # Mid towering billows
            (0.28, 0.59, 0.16, 0.14, 0.88),
            (0.44, 0.56, 0.20, 0.17, 1.00),
            (0.62, 0.58, 0.18, 0.15, 0.96),
            (0.75, 0.62, 0.12, 0.11, 0.78),
            # Upper cauliflower tower
            (0.36, 0.43, 0.15, 0.15, 0.92),
            (0.52, 0.40, 0.19, 0.18, 1.05),
            (0.66, 0.46, 0.14, 0.14, 0.88),
            # High sunlit summit
            (0.45, 0.27, 0.14, 0.14, 0.96),
            (0.57, 0.24, 0.15, 0.15, 1.02),
            (0.51, 0.17, 0.11, 0.10, 0.94),
        ]
        flat_base_y = 0.77
    elif style == "bank":
        # Wide sweeping horizon cumulus bank
        lobes = [
            (0.15, 0.71, 0.11, 0.08, 0.72),
            (0.28, 0.69, 0.16, 0.11, 0.90),
            (0.44, 0.68, 0.19, 0.12, 0.96),
            (0.61, 0.69, 0.19, 0.12, 0.94),
            (0.76, 0.70, 0.15, 0.10, 0.84),
            (0.86, 0.73, 0.09, 0.07, 0.65),
            (0.24, 0.57, 0.14, 0.13, 0.88),
            (0.39, 0.51, 0.18, 0.16, 1.02),
            (0.56, 0.53, 0.17, 0.15, 0.98),
            (0.71, 0.59, 0.14, 0.12, 0.85),
            (0.35, 0.39, 0.13, 0.13, 0.95),
            (0.48, 0.35, 0.15, 0.14, 1.02),
            (0.61, 0.42, 0.12, 0.12, 0.90),
        ]
        flat_base_y = 0.75
    elif style == "twin":
        # Sculpted diagonal twin-peak highland cumulus
        lobes = [
            (0.21, 0.72, 0.14, 0.09, 0.78),
            (0.38, 0.71, 0.18, 0.11, 0.92),
            (0.56, 0.71, 0.19, 0.12, 0.95),
            (0.74, 0.72, 0.16, 0.10, 0.86),
            (0.29, 0.57, 0.16, 0.14, 0.90),
            (0.34, 0.44, 0.14, 0.13, 0.94),
            (0.38, 0.35, 0.10, 0.10, 0.88),
            (0.52, 0.55, 0.18, 0.16, 0.98),
            (0.68, 0.56, 0.16, 0.14, 0.94),
            (0.60, 0.41, 0.17, 0.15, 1.02),
            (0.71, 0.40, 0.14, 0.13, 0.96),
            (0.64, 0.27, 0.14, 0.13, 1.00),
        ]
        flat_base_y = 0.77
    else:  # wisp
        # Breezy fair-weather cumulus puff cluster
        lobes = [
            (0.18, 0.65, 0.12, 0.07, 0.72),
            (0.33, 0.63, 0.16, 0.10, 0.90),
            (0.50, 0.62, 0.18, 0.11, 0.96),
            (0.67, 0.63, 0.16, 0.10, 0.88),
            (0.81, 0.66, 0.11, 0.07, 0.70),
            (0.28, 0.54, 0.11, 0.10, 0.82),
            (0.41, 0.49, 0.15, 0.13, 0.96),
            (0.57, 0.48, 0.16, 0.14, 1.00),
            (0.49, 0.37, 0.13, 0.12, 0.96),
        ]
        flat_base_y = 0.69

    # Layer dozens of scalloped cauliflower sub-billows around the silhouette & face!
    all_lobes = list(lobes)
    for (lx, ly, rx, ry, wt) in lobes:
        for _ in range(5):
            ang = rng.uniform(-math.pi * 1.08, math.pi * 0.18)
            dist = rng.uniform(0.42, 0.84)
            sx = lx + math.cos(ang) * rx * dist
            sy = ly + math.sin(ang) * ry * dist
            if sy > flat_base_y - 0.03:
                sy = flat_base_y - rng.uniform(0.03, 0.06)
            sr = rng.uniform(0.38, 0.64)
            all_lobes.append((sx, sy, rx * sr, ry * sr, wt * rng.uniform(0.75, 0.98)))

    # Multi-scale FBM for scalloped brushstroke cloud edges & billowing internal texture
    n_macro = periodic_fbm(N, 5, 5, octaves=4, persistence=0.52, seed=seed + 11)
    n_caul = periodic_fbm(N, 11, 11, octaves=4, persistence=0.52, seed=seed + 22)
    n_fine = periodic_fbm(N, 22, 22, octaves=3, persistence=0.50, seed=seed + 33)

    # Crisp union heightfield strictly masked to lobes so sky outside cloud is 100% zero!
    max_raw = np.zeros((N, N), dtype=np.float32)
    sum_soft = np.zeros((N, N), dtype=np.float32)
    # Also accumulate per-puff dome height & crisp backlit internal puff sculpting!
    lobe_lit = np.zeros((N, N), dtype=np.float32)
    sun_dx, sun_dy = 0.58, -0.76

    for (lx, ly, rx, ry, wt) in all_lobes:
        dx = (xx - lx) / (rx + 1e-6)
        dy = (yy - ly) / (ry + 1e-6)
        r2 = dx * dx + dy * dy
        inside = r2 < 1.0
        if not np.any(inside):
            continue
        h_lobe = np.sqrt(np.maximum(0.0, 1.0 - r2)) * wt
        # Local 3D spherical lighting on this individual billow dome!
        nz = np.maximum(0.10, np.sqrt(np.maximum(0.0, 1.0 - r2)))
        inv_l = 1.0 / np.sqrt(dx * dx + dy * dy + nz * nz + 1e-6)
        ndotl = (dx * sun_dx + dy * sun_dy + nz * 0.42) * inv_l

        # Smooth billow blend where higher/foreground dome dominates cleanly
        blend = smoothstep(-0.10, 0.10, h_lobe - max_raw) * inside
        lobe_lit = lerp(lobe_lit, ndotl, blend)
        max_raw = np.maximum(max_raw, h_lobe)
        sum_soft += np.maximum(0.0, 1.0 - r2) * wt * 0.16

    # Combine crisp silhouette lobes with cohesive interior volume (strictly 0 where max_raw == 0!)
    cloud_h = np.where(max_raw > 0.001, np.minimum(1.25, max_raw + sum_soft * 0.35), 0.0)

    # Crisp atmospheric flat condensation base
    base_line = flat_base_y + (n_macro - 0.5) * 0.036 + (n_caul - 0.5) * 0.014
    base_cut = 1.0 - smoothstep(base_line - 0.068, base_line + 0.012, yy)

    # Cauliflower scalloped edge displacement ONLY inside/near actual cloud mass (zero sky haze!)
    ruffle = ((n_caul - 0.5) * 0.28 + (n_fine - 0.5) * 0.10) * smoothstep(0.05, 0.28, max_raw)
    vol = np.maximum(0.0, (cloud_h + ruffle) * base_cut) * smoothstep(0.02, 0.10, max_raw)

    # Crisp Makoto Shinkai alpha silhouette with clean soft AA edge
    alpha = smoothstep(0.14, 0.25, vol)
    border_x = smoothstep(0.03, 0.085, xx) * smoothstep(0.03, 0.085, 1.0 - xx)
    border_y = smoothstep(0.03, 0.085, yy) * smoothstep(0.03, 0.085, 1.0 - yy)
    alpha *= border_x * border_y

    # ---- BALANCED VOLUMETRIC SHINKAI CLOUD LIGHTING ----
    # Short-range raymarch toward upper-right sun carves realistic lavender-blue pockets
    # behind protruding sunlit billows WITHOUT turning the whole cloud dark blue!
    vol_smooth = gaussian_filter(vol, sigma=3.0)
    occ = np.zeros((N, N), dtype=np.float32)
    step_sizes = [0.008, 0.016, 0.026, 0.038, 0.052, 0.068, 0.086, 0.108]
    weights =    [1.00,  0.92,  0.84,  0.74,  0.64,  0.54,  0.44,  0.34]
    w_sum = sum(weights)

    for st, wt_s in zip(step_sizes, weights):
        sx = np.clip((xx + sun_dx * st) * (N - 1), 0, N - 1).astype(np.int32)
        sy = np.clip((yy + sun_dy * st) * (N - 1), 0, N - 1).astype(np.int32)
        occ += wt_s * np.maximum(0.0, vol_smooth[sy, sx] - vol_smooth * 0.88)
    occ = clamp01((occ / w_sum) * 1.45)

    # Macro surface gradient for crisp sculptural sunlit billow domes
    gx = (np.roll(vol_smooth, -4, axis=1) - np.roll(vol_smooth, 4, axis=1)) * 5.2
    gy = (np.roll(vol_smooth, -4, axis=0) - np.roll(vol_smooth, 4, axis=0)) * 5.2
    surf_lit = clamp01(0.54 + (-gx * sun_dx - gy * sun_dy) * 0.72)

    # Height inside cloud formation + cool atmospheric flat underside
    y_norm = clamp01((base_line - yy) / np.maximum(0.28, base_line - 0.14))
    underside = smoothstep(base_line - 0.16, base_line - 0.01, yy)

    # Luminous sunlit illumination field (~70% bright creamy sunlit white billows, ~30% cool lavender/azure depth!)
    illum = clamp01(
        0.34 * (1.0 - occ)
        + 0.30 * (lobe_lit * 0.5 + 0.5)
        + 0.18 * surf_lit
        + 0.28 * y_norm
        + (n_caul - 0.5) * 0.14
        - underside * 0.38
    )

    # Painterly stepped-soft Makoto Shinkai cel bands!
    t_mid = smoothstep(0.22, 0.44, illum)
    t_sun = smoothstep(0.42, 0.62, illum)
    t_hi  = smoothstep(0.68, 0.88, illum)

    # Concept-art locked sunlit cumulus palette!
    col_azure_under = np.array([138, 166, 210], dtype=np.float32)  # cool azure flat underside
    col_lavender_sh = np.array([192, 206, 232], dtype=np.float32)  # soft lavender-cerulean mid-shadow
    col_cream_white = np.array([250, 248, 241], dtype=np.float32)  # luminous creamy white sunlit billow
    col_pure_sun    = np.array([255, 253, 246], dtype=np.float32)  # radiant sunlit cloud crest
    col_gold_rim    = np.array([255, 241, 204], dtype=np.float32)  # warm golden-hour ivory-gold rim!

    rgb = lerp(col_azure_under[None, None, :], col_lavender_sh[None, None, :], t_mid[..., None])
    rgb = lerp(rgb, col_cream_white[None, None, :], t_sun[..., None])
    rgb = lerp(rgb, col_pure_sun[None, None, :], t_hi[..., None] * 0.70)

    # Crisp golden-ivory sunlit silver lining along upper-right sunlit edges!
    rim_zone = smoothstep(0.55, 0.16, vol) * smoothstep(0.28, 0.78, y_norm) * smoothstep(0.35, 0.75, lobe_lit * 0.5 + 0.5)
    rgb = lerp(rgb, col_gold_rim[None, None, :], clamp01(rim_zone * 0.88 + t_hi * 0.24)[..., None])

    rgba = np.zeros((N, N, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)

    return Image.fromarray(rgba, mode="RGBA")


def generate_sky_clouds_atlas():
    C2X, C1X = 1024, 512
    atlas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))

    specs = [
        (0, 0, "tower", 801),
        (1, 0, "bank",  802),
        (0, 1, "twin",  803),
        (1, 1, "wisp",  804),
    ]
    for col, row, style, seed in specs:
        c2x = paint_shinkai_cumulus_cell(C2X, seed=seed, style=style)
        c1x = downsample_cell_clean(c2x, C1X, C1X, alpha_thresh=18, pad_lr=18, pad_top=18, pad_bot=18)
        atlas.paste(c1x, (col * C1X, row * C1X))

    path = os.path.join(OUT_DIR, "sky_cloud_cards_rgba.png")
    atlas.save(path, optimize=True)
    return path


# ==============================================================================
# Verification & Diagnostics
# ==============================================================================

def verify_atlas_isolation(path, grid_n):
    im = Image.open(path).convert("RGBA")
    arr = np.array(im)
    h, w, _ = arr.shape
    a = arr[..., 3]
    rgb = arr[..., :3]

    xs = [int(round(i * w / grid_n)) for i in range(grid_n + 1)]
    ys = [int(round(i * h / grid_n)) for i in range(grid_n + 1)]

    max_border_alpha = 0
    for x in xs[1:-1]:
        max_border_alpha = max(max_border_alpha, int(a[:, x - 1:x + 2].max()))
    for y in ys[1:-1]:
        max_border_alpha = max(max_border_alpha, int(a[y - 1:y + 2, :].max()))
    # Also check outer border of atlas
    max_outer = max(int(a[0, :].max()), int(a[-1, :].max()), int(a[:, 0].max()), int(a[:, -1].max()))

    trans = a < 10
    dark_trans_pct = float(np.mean((rgb[trans].sum(axis=-1) < 30))) * 100.0 if np.any(trans) else 0.0
    print(f"  [QA] {os.path.basename(path)} ({w}x{h} {grid_n}x{grid_n}): "
          f"max_divider_alpha={max_border_alpha}, max_outer_alpha={max_outer}, dark_rgb_in_alpha0={dark_trans_pct:.2f}%")


def verify_seamless(path):
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32)
    lr_diff = float(np.mean(np.abs(arr[:, 0, :] - arr[:, -1, :])))
    tb_diff = float(np.mean(np.abs(arr[0, :, :] - arr[-1, :, :])))
    print(f"  [QA] {os.path.basename(path)} ({arr.shape[1]}x{arr.shape[0]}): "
          f"edge_diff LR={lr_diff:.2f}, TB={tb_diff:.2f}")


def main():
    t0 = time.time()
    print("=== ORBIS Genshin / Ghibli Texture & Foliage Card Synthesis (v2) ===")

    p = generate_painterly_grass()
    print(f"[1/8] Generated {p}")
    verify_seamless(p)

    p_ca, p_cn = generate_painterly_cliff()
    print(f"[2/8] Generated {p_ca} & {p_cn}")
    verify_seamless(p_ca)
    verify_seamless(p_cn)

    p = generate_painterly_cobble()
    print(f"[3/8] Generated {p}")
    verify_seamless(p)

    p = generate_painterly_ruin_stone()
    print(f"[4/8] Generated {p}")
    verify_seamless(p)

    p = generate_stylized_bark()
    print(f"[5/8] Generated {p}")
    verify_seamless(p)

    p = generate_tree_canopy_atlas()
    print(f"[6/8] Generated {p}")
    verify_atlas_isolation(p, 2)

    p = generate_meadow_foliage_atlas()
    print(f"[7/8] Generated {p}")
    verify_atlas_isolation(p, 3)

    p = generate_sky_clouds_atlas()
    print(f"[8/8] Generated {p}")
    verify_atlas_isolation(p, 2)

    print(f"=== Done in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
