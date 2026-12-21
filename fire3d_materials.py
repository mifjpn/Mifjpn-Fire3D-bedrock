import json
from pathlib import Path
import numpy as np
from PIL import Image

from fire3d_solver import (
    fbm_periodic, palette_fire,
    height_to_normal_dx, synthesize_flame_strip,
)

def write_json_nobom(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")

def save_pbr_triplet(blocks_dir: Path, stem: str, rgba: np.ndarray, norm: np.ndarray, mer: np.ndarray):
    blocks_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(blocks_dir / f"{stem}.png", format="PNG", compress_level=5)
    Image.fromarray(norm, mode="RGBA").save(blocks_dir / f"{stem}_normal.png", format="PNG", compress_level=5)
    Image.fromarray(mer, mode="RGBA").save(blocks_dir / f"{stem}_mer.png", format="PNG", compress_level=5)
    write_json_nobom(blocks_dir / f"{stem}.texture_set.json", {
        "format_version": "1.16.100",
        "minecraft:texture_set": {
            "color": stem,
            "metalness_emissive_roughness": f"{stem}_mer",
            "normal": f"{stem}_normal"
        }
    })

def build_sculpted_campfire_logs(blocks_dir: Path, res: int = 128):
    ux = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(vy, ux, indexing="ij")

    grain = fbm_periodic(xx * 6.0, yy * 24.0, octaves=5, seed=211, px=6, py=24)
    cracks = fbm_periodic(xx * 16.0, yy * 16.0, octaves=4, seed=257, px=16, py=16)
    bark_ridge = np.sin(yy * np.pi * 16.0 + grain * 4.2) * 0.5 + 0.5

    band_v = np.mod(yy * 4.0, 1.0)
    cyl_arch = np.sqrt(np.clip(1.0 - (band_v * 2.0 - 1.0) ** 2, 0.0, 1.0))

    base_wood = (
        np.array([0.23, 0.14, 0.08], np.float32) * (0.65 + 0.55 * grain[..., None])
        + np.array([0.11, 0.07, 0.04], np.float32) * bark_ridge[..., None] * 0.45
    ) * (0.62 + 0.46 * cyl_arch[..., None])

    height_unlit = cyl_arch * 0.65 + bark_ridge * 0.22 + grain * 0.13
    rgba_unlit = np.concatenate([
        np.clip(np.rint(np.clip(base_wood, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8),
        np.full((res, res, 1), 255, dtype=np.uint8)
    ], axis=-1)
    norm_unlit = height_to_normal_dx(height_unlit, strength=4.2, wrap_x=True)
    mer_unlit = np.stack([
        np.zeros((res, res), dtype=np.uint8),
        np.zeros((res, res), dtype=np.uint8),
        np.clip(np.rint(205.0 - bark_ridge * 32.0), 140, 240).astype(np.uint8),
        np.full((res, res), 255, dtype=np.uint8),
    ], axis=-1)
    save_pbr_triplet(blocks_dir, "campfire_log", rgba_unlit, norm_unlit, mer_unlit)

    for stem, is_soul in [("campfire_log_lit", False), ("soul_campfire_log_lit", True)]:
        frames = 8
        s_rgba = np.zeros((res * frames, res, 4), dtype=np.uint8)
        s_norm = np.zeros((res * frames, res, 4), dtype=np.uint8)
        s_mer = np.zeros((res * frames, res, 4), dtype=np.uint8)

        fissure_mask = np.clip((cracks - 0.46) * 3.8, 0.0, 1.0)
        inner_core = np.exp(-((xx - 0.5) ** 2) / 0.11)
        charred = base_wood * 0.36

        for f in range(frames):
            ph = (f / float(frames)) * (2.0 * np.pi)
            pulse = 0.78 + 0.22 * np.sin(ph + cracks * 5.0)
            ember_t = np.clip((fissure_mask * 0.75 + inner_core * 0.48) * pulse, 0.0, 1.0)
            ember_rgb = palette_fire(ember_t, soul=is_soul)

            blend = np.clip(ember_t * 1.15, 0.0, 1.0)[..., None]
            lit_rgb = charred * (1.0 - blend) + ember_rgb * blend
            h_lit = height_unlit - fissure_mask * 0.28

            y0, y1 = f * res, (f + 1) * res
            s_rgba[y0:y1] = np.concatenate([
                np.clip(np.rint(np.clip(lit_rgb, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8),
                np.full((res, res, 1), 255, dtype=np.uint8),
            ], axis=-1)
            s_norm[y0:y1] = height_to_normal_dx(h_lit, strength=4.5, wrap_x=True)
            s_mer[y0:y1] = np.stack([
                np.zeros((res, res), dtype=np.uint8),
                np.clip(np.rint(ember_t * 245.0), 0, 255).astype(np.uint8),
                np.clip(np.rint(215.0 - ember_t * 130.0), 60, 235).astype(np.uint8),
                np.full((res, res), 255, dtype=np.uint8),
            ], axis=-1)

        save_pbr_triplet(blocks_dir, stem, s_rgba, s_norm, s_mer)

def build_3d_relief_torches(blocks_dir: Path, res: int = 128):
    ux = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(vy, ux, indexing="ij")

    in_stick_x = (xx >= 7.0 / 16.0) & (xx < 9.0 / 16.0)
    in_stick_y = yy >= 6.0 / 16.0
    in_head_x = (xx >= 6.5 / 16.0) & (xx < 9.5 / 16.0)
    in_head_y = (yy >= 4.5 / 16.0) & (yy < 7.5 / 16.0)

    wood_n = fbm_periodic(xx * 16.0, yy * 32.0, octaves=4, seed=313, px=16, py=32)
    stick_cx = (xx - 0.5) / (1.0 / 16.0)
    stick_cyl = np.sqrt(np.clip(1.0 - stick_cx * stick_cx, 0.0, 1.0))

    for stem, is_soul in [("torch_on", False), ("soul_torch", True)]:
        wood_col = np.array([0.36, 0.23, 0.12], np.float32) * (0.72 + 0.45 * wood_n[..., None]) * (0.65 + 0.45 * stick_cyl[..., None])
        iron_band = (yy >= 7.0 / 16.0) & (yy < 7.8 / 16.0) & in_stick_x

        head_r = np.sqrt(((xx - 0.5) / (1.6 / 16.0)) ** 2 + ((yy - 5.8 / 16.0) / (1.5 / 16.0)) ** 2)
        flame_halo = np.exp(-(head_r ** 2) * 1.35) * ((yy >= 3.0 / 16.0) & (yy < 7.6 / 16.0) & (np.abs(xx - 0.5) < 2.3 / 16.0))

        coal_t = np.clip(1.15 - head_r * 0.72 + (wood_n - 0.5) * 0.35, 0.0, 1.0)
        head_col = palette_fire(coal_t, soul=is_soul)

        mask = (in_stick_x & in_stick_y) | (in_head_x & in_head_y) | (flame_halo > 0.28)
        rgb = np.zeros((res, res, 3), dtype=np.float32)
        rgb = np.where((in_stick_x & in_stick_y)[..., None], wood_col, rgb)
        rgb = np.where(iron_band[..., None], np.array([0.24, 0.25, 0.28], np.float32), rgb)
        rgb = np.where((in_head_x & in_head_y)[..., None], head_col, rgb)
        rgb = np.where(((flame_halo > 0.28) & ~(in_head_x & in_head_y))[..., None], palette_fire(np.clip(flame_halo, 0.0, 1.0), soul=is_soul), rgb)

        alpha = np.where(mask, 255, 0).astype(np.uint8)
        height = np.where(in_stick_x & in_stick_y, stick_cyl * 0.65 + wood_n * 0.15, 0.0)
        height = np.where(iron_band, stick_cyl * 0.85, height)
        height = np.where(in_head_x & in_head_y, 0.92 - head_r * 0.25, height)

        emissive = np.where((in_head_x & in_head_y) | (flame_halo > 0.28), np.clip(np.rint(coal_t * 255.0), 140, 255), 0).astype(np.uint8)
        metal = np.where(iron_band, 210, 0).astype(np.uint8)
        rough = np.where(iron_band, 75, np.where(emissive > 0, 45, 195)).astype(np.uint8)

        rgba = np.concatenate([np.clip(np.rint(np.clip(rgb, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), alpha[..., None]], axis=-1)
        norm = height_to_normal_dx(height, strength=3.8, wrap_x=False)
        mer = np.stack([metal, emissive, rough, np.full((res, res), 255, dtype=np.uint8)], axis=-1)
        save_pbr_triplet(blocks_dir, stem, rgba, norm, mer)

def build_pack_icon(dst_png: Path):
    res = 128
    f_std, _, _ = synthesize_flame_strip(res=res, frames=1, soul=False, seed=83, sway_amp=0.35, camp_wide=True)
    f_soul, _, _ = synthesize_flame_strip(res=res, frames=1, soul=True, seed=97, sway_amp=0.35, camp_wide=True)

    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, res, dtype=np.float32), np.linspace(0.0, 1.0, res, dtype=np.float32), indexing="ij")
    bg = np.stack([
        0.06 + 0.05 * (1.0 - yy),
        0.05 + 0.06 * (1.0 - yy),
        0.09 + 0.10 * (1.0 - yy),
    ], axis=-1)

    split = np.clip((xx - 0.5) * 14.0 + np.sin(yy * 9.0) * 0.45 + 0.5, 0.0, 1.0)[..., None]
    fl_rgb = (f_std[..., :3].astype(np.float32) * (1.0 - split) + f_soul[..., :3].astype(np.float32) * split) / 255.0
    fl_a = (f_std[..., 3:4].astype(np.float32) * (1.0 - split) + f_soul[..., 3:4].astype(np.float32) * split) / 255.0

    out = bg * (1.0 - fl_a) + fl_rgb * fl_a
    u8 = np.concatenate([np.clip(np.rint(np.clip(out, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="RGBA").save(dst_png, format="PNG", compress_level=5)
