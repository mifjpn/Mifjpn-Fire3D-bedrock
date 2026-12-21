import warnings
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

def make_gauss_kernel_1d(sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float32)
    r = max(1, int(np.ceil(sigma * 2.5)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / np.sum(k)).astype(np.float32)

def blur_2d_pad(arr: np.ndarray, sigma: float, wrap_x: bool = False, wrap_y: bool = False) -> np.ndarray:
    arr3 = np.atleast_3d(arr.astype(np.float32))
    kernel = make_gauss_kernel_1d(sigma)
    r = len(kernel) // 2
    if r == 0:
        return arr3
    h, w, c = arr3.shape
    mx = "wrap" if wrap_x else "edge"
    my = "wrap" if wrap_y else "edge"
    px = np.pad(arr3, pad_width=((0, 0), (r, r), (0, 0)), mode=mx)
    ox = np.zeros((h, w, c), dtype=np.float32)
    for i, wt in enumerate(kernel):
        ox += wt * px[:, i:i + w, :]
    py = np.pad(ox, pad_width=((r, r), (0, 0), (0, 0)), mode=my)
    oy = np.zeros((h, w, c), dtype=np.float32)
    for i, wt in enumerate(kernel):
        oy += wt * py[i:i + h, :, :]
    return oy

def hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    n = (ix * 73856093) ^ (iy * 19349663) ^ (seed * 83492791)
    n = (n ^ (n >> 13)) * 1274126177
    n = (n ^ (n >> 16)) & 0x7FFFFFFF
    return n.astype(np.float32) / 2147483647.0

def value_noise_2d(x: np.ndarray, y: np.ndarray, seed: int, period_x: int = 0, period_y: int = 0) -> np.ndarray:
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    xf = (x - np.floor(x)).astype(np.float32)
    yf = (y - np.floor(y)).astype(np.float32)
    u = xf * xf * (3.0 - 2.0 * xf)
    v = yf * yf * (3.0 - 2.0 * yf)
    x0 = np.mod(xi, period_x) if period_x > 0 else xi
    x1 = np.mod(xi + 1, period_x) if period_x > 0 else xi + 1
    y0 = np.mod(yi, period_y) if period_y > 0 else yi
    y1 = np.mod(yi + 1, period_y) if period_y > 0 else yi + 1
    c00, c10 = hash2(x0, y0, seed), hash2(x1, y0, seed)
    c01, c11 = hash2(x0, y1, seed), hash2(x1, y1, seed)
    return (c00 * (1.0 - u) + c10 * u) * (1.0 - v) + (c01 * (1.0 - u) + c11 * u) * v

def fbm_periodic(x: np.ndarray, y: np.ndarray, octaves: int, seed: int, px: int, py: int) -> np.ndarray:
    val = np.zeros_like(x, dtype=np.float32)
    amp, freq = 0.5, 1.0
    cpx, cpy = px, py
    for i in range(octaves):
        val += amp * value_noise_2d(x * freq, y * freq, seed + i * 43, period_x=cpx, period_y=cpy)
        freq *= 2.0
        amp *= 0.5
        cpx = cpx * 2 if cpx > 0 else 0
        cpy = cpy * 2 if cpy > 0 else 0
    return val

def palette_fire(temp: np.ndarray, soul: bool = False) -> np.ndarray:
    t = np.clip(temp, 0.0, 1.0)
    if not soul:
        r = np.clip(t * 2.35, 0.0, 1.0)
        g = np.clip((t - 0.22) * 1.55, 0.0, 1.0) ** 1.15
        b = np.clip((t - 0.62) * 2.45, 0.0, 1.0) ** 1.35
    else:
        r = np.clip((t - 0.48) * 1.95, 0.0, 1.0) ** 1.25
        g = np.clip((t - 0.14) * 1.42, 0.0, 1.0) ** 1.05
        b = np.clip(t * 2.25, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)

def height_to_normal_dx(height: np.ndarray, strength: float = 3.2, wrap_x: bool = False) -> np.ndarray:
    h = blur_2d_pad(height[..., None], sigma=0.75, wrap_x=wrap_x, wrap_y=False)[..., 0]
    if wrap_x:
        dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    else:
        hp = np.pad(h, ((0, 0), (1, 1)), mode="edge")
        dx = (hp[:, 2:] - hp[:, :-2]) * 0.5
    vp = np.pad(h, ((1, 1), (0, 0)), mode="edge")
    dy = (vp[2:, :] - vp[:-2, :]) * 0.5

    nx = -dx * strength
    ny = dy * strength
    nz = np.ones_like(h, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-8))
    n_rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    u8 = np.clip(np.rint(n_rgb * 255.0), 0, 255).astype(np.uint8)
    return np.concatenate([u8, np.full((*h.shape, 1), 255, dtype=np.uint8)], axis=-1)

def synthesize_flame_strip(
    res: int = 128,
    frames: int = 32,
    soul: bool = False,
    seed: int = 71,
    sway_amp: float = 0.42,
    camp_wide: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ux = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(vy, ux, indexing="ij")
    height_from_base = 1.0 - yy

    strip_rgba = np.zeros((res * frames, res, 4), dtype=np.uint8)
    strip_norm = np.zeros((res * frames, res, 4), dtype=np.uint8)
    strip_mer = np.zeros((res * frames, res, 4), dtype=np.uint8)

    width_profile = 0.46 if camp_wide else 0.38
    px_base, py_base = 4, 8

    for f in range(frames):
        phase = (f / float(frames)) * (2.0 * np.pi)
        t_scroll = (f / float(frames)) * py_base

        sway = sway_amp * (height_from_base ** 1.25) * (
            0.65 * np.sin(phase + height_from_base * 5.2)
            + 0.35 * np.cos(2.0 * phase - height_from_base * 8.4 + 0.7)
        )

        gx = xx * px_base + sway
        gy = yy * py_base + t_scroll

        warp1 = fbm_periodic(gx, gy, octaves=4, seed=seed, px=px_base, py=py_base)
        warp2 = fbm_periodic(gx * 2.0 + 3.1, gy * 2.0 + t_scroll, octaves=4, seed=seed + 19, px=px_base * 2, py=py_base * 2)
        turb = fbm_periodic(
            gx + (warp1 - 0.5) * 1.45,
            gy + (warp2 - 0.5) * 1.35,
            octaves=5,
            seed=seed + 53,
            px=px_base,
            py=py_base,
        )

        center_dist = np.abs(xx - 0.5 + sway * 0.08)
        taper = np.clip(1.0 - (center_dist / (width_profile * (1.08 - 0.58 * height_from_base))) ** 2.1, 0.0, 1.0)
        vertical_cooling = np.power(np.clip(1.06 - height_from_base * 0.96, 0.0, 1.0), 0.78)

        raw_energy = taper * vertical_cooling * (0.44 + 0.88 * turb)
        licks = np.clip((warp2 - 0.64) * 3.1, 0.0, 1.0) * np.clip(1.15 - center_dist * 2.6, 0.0, 1.0) * (1.0 - height_from_base * 0.65)
        energy = np.clip(raw_energy + licks * 0.34, 0.0, 1.25)

        alpha = np.clip((energy - 0.24) * 3.6, 0.0, 1.0)
        alpha = blur_2d_pad(alpha[..., None], sigma=0.55)[..., 0]
        temp = np.clip((energy - 0.18) * 1.18, 0.0, 1.0)
        rgb = palette_fire(temp, soul=soul)

        cyl_dome = np.sqrt(np.clip(1.0 - (center_dist / 0.48) ** 2, 0.0, 1.0)) * 0.55
        relief = cyl_dome * alpha + energy * 0.45
        norm_frame = height_to_normal_dx(relief, strength=3.4, wrap_x=False)

        emissive = np.where(alpha > 0.04, np.clip(110.0 + temp * 145.0, 0.0, 255.0), 0.0)
        rough = np.clip(92.0 - temp * 64.0, 20.0, 120.0)
        mer_frame = np.stack([
            np.zeros_like(emissive, dtype=np.uint8),
            np.rint(emissive).astype(np.uint8),
            np.rint(rough).astype(np.uint8),
            np.full_like(emissive, 255, dtype=np.uint8),
        ], axis=-1)

        rgba_frame = np.concatenate([
            np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8),
            np.clip(np.rint(alpha[..., None] * 255.0), 0, 255).astype(np.uint8),
        ], axis=-1)

        y0, y1 = f * res, (f + 1) * res
        strip_rgba[y0:y1] = rgba_frame
        strip_norm[y0:y1] = norm_frame
        strip_mer[y0:y1] = mer_frame

    return strip_rgba, strip_norm, strip_mer
