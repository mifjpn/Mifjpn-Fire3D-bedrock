import uuid
import time
import shutil
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image

from fire3d_solver import synthesize_flame_strip
from fire3d_materials import (
    write_json_nobom, save_pbr_triplet,
    build_sculpted_campfire_logs, build_3d_relief_torches, build_pack_icon,
)

BASE_DIR = Path.cwd()
PACK_DIR = BASE_DIR / "Mifjpn-Fire3D-Bedrock"
MCPACK_PATH = BASE_DIR / "Mifjpn-Fire3D-Bedrock.mcpack"

def build_ember_particle_texture(dst_png: Path, size: int = 32):
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, size, dtype=np.float32), np.linspace(-1.0, 1.0, size, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    core = np.exp(-(r ** 2) * 5.5)
    halo = np.exp(-r * 2.8) * 0.55
    e = np.clip(core + halo, 0.0, 1.0)
    rgb = np.stack([np.clip(e * 1.4, 0.0, 1.0), np.clip(e * 0.95, 0.0, 1.0), np.clip((e - 0.45) * 1.8, 0.0, 1.0)], axis=-1)
    u8 = np.concatenate([
        np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.rint(e[..., None] * 255.0), 0, 255).astype(np.uint8),
    ], axis=-1)
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="RGBA").save(dst_png, format="PNG", compress_level=5)

def build_3d_vortex_particles(pack_root: Path):
    build_ember_particle_texture(pack_root / "textures" / "particle" / "mifjpn_ember.png", size=32)

    for fname, pid, tint in [
        ("basic_flame_particle.json", "minecraft:basic_flame_particle", [1.0, 0.78, 0.42, 1.0]),
        ("soul_particle.json", "minecraft:soul_particle", [0.42, 0.90, 1.0, 1.0]),
        ("campfire_smoke_particle.json", "minecraft:campfire_tall_smoke_particle", [1.0, 0.62, 0.28, 0.85]),
    ]:
        write_json_nobom(pack_root / "particles" / fname, {
            "format_version": "1.10.0",
            "particle_effect": {
                "description": {
                    "identifier": pid,
                    "basic_render_parameters": {
                        "material": "particles_blend",
                        "texture": "textures/particle/mifjpn_ember"
                    }
                },
                "components": {
                    "minecraft:emitter_rate_instant": {"num_particles": 1},
                    "minecraft:emitter_lifetime_once": {"active_time": 0.05},
                    "minecraft:emitter_shape_sphere": {
                        "radius": 0.14,
                        "direction": [
                            "math.random(-0.28, 0.28)",
                            "math.random(0.65, 1.15)",
                            "math.random(-0.28, 0.28)"
                        ]
                    },
                    "minecraft:particle_lifetime_expression": {
                        "max_lifetime": "math.random(0.65, 1.35)"
                    },
                    "minecraft:particle_initial_speed": "math.random(0.45, 1.05)",
                    "minecraft:particle_motion_dynamic": {
                        "linear_acceleration": [
                            "math.sin(variable.particle_age * 9.5 + variable.particle_random_1 * 6.28) * 0.85",
                            0.55,
                            "math.cos(variable.particle_age * 9.5 + variable.particle_random_2 * 6.28) * 0.85"
                        ],
                        "linear_drag_coefficient": 1.6
                    },
                    "minecraft:particle_appearance_billboard": {
                        "size": [
                            "0.095 * (1.0 - variable.particle_age / variable.particle_lifetime)",
                            "0.095 * (1.0 - variable.particle_age / variable.particle_lifetime)"
                        ],
                        "facing_camera_mode": "rotate_xyz"
                    },
                    "minecraft:particle_appearance_tinting": {
                        "color": tint
                    }
                }
            }
        })

def build_flipbook_textures_json(pack_root: Path):
    write_json_nobom(pack_root / "textures" / "flipbook_textures.json", [
        {"flipbook_texture": "textures/blocks/fire_0", "atlas_tile": "fire_0", "ticks_per_frame": 1, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/fire_1", "atlas_tile": "fire_1", "ticks_per_frame": 1, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/soul_fire_0", "atlas_tile": "soul_fire_0", "ticks_per_frame": 1, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/soul_fire_1", "atlas_tile": "soul_fire_1", "ticks_per_frame": 1, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/campfire_fire", "atlas_tile": "campfire_fire", "ticks_per_frame": 1, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/soul_campfire_fire", "atlas_tile": "soul_campfire_fire", "ticks_per_frame": 1, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/campfire_log_lit", "atlas_tile": "campfire_log_lit", "ticks_per_frame": 4, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/soul_campfire_log_lit", "atlas_tile": "soul_campfire_log_lit", "ticks_per_frame": 4, "blend_frames": True}
    ])

def package_mcpack(src_dir: Path, mcpack_path: Path):
    if mcpack_path.exists():
        mcpack_path.unlink()
    with zipfile.ZipFile(mcpack_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(src_dir.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(src_dir).as_posix())

def main():
    t0 = time.perf_counter()
    if PACK_DIR.exists():
        shutil.rmtree(PACK_DIR)
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    blocks_dir = PACK_DIR / "textures" / "blocks"

    print("[1/4] Synthesizing phase-jittered 32-frame 128x turbulent flames + 3D relief PBR (_normal / _mer)...")
    flame_specs = [
        ("fire_0", False, 71, 0.42, False),
        ("fire_1", False, 137, -0.46, False),
        ("soul_fire_0", True, 193, 0.38, False),
        ("soul_fire_1", True, 269, -0.41, False),
        ("campfire_fire", False, 311, 0.44, True),
        ("soul_campfire_fire", True, 379, -0.40, True),
    ]
    for stem, is_soul, seed, sway, wide in flame_specs:
        rgba, norm, mer = synthesize_flame_strip(res=128, frames=32, soul=is_soul, seed=seed, sway_amp=sway, camp_wide=wide)
        save_pbr_triplet(blocks_dir, stem, rgba, norm, mer)

    print("[2/4] Synthesizing 3D sculpted campfire logs, pulsing ember fissures & 3D relief torches...")
    build_sculpted_campfire_logs(blocks_dir, res=128)
    build_3d_relief_torches(blocks_dir, res=128)

    print("[3/4] Generating flipbook blending definitions, 3D helical vortex ember particles & pack icon...")
    build_flipbook_textures_json(PACK_DIR)
    build_3d_vortex_particles(PACK_DIR)
    build_pack_icon(PACK_DIR / "pack_icon.png")

    print("[4/4] Writing manifest.json (min_engine_version: [1, 26, 0]) & packaging Mifjpn-Fire3D-Bedrock.mcpack...")
    write_json_nobom(PACK_DIR / "manifest.json", {
        "format_version": 2,
        "header": {
            "name": "Mifjpn Fire3D PBR (Bedrock)",
            "description": "3D Relief PBR Flames, Counter-Sway Turbulent Advection, Pulsing Campfire Logs & Helical Ember Particles for Bedrock 26.0+",
            "uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.fire3d.bedrock.pbr.header.v1")),
            "version": [1, 0, 0],
            "min_engine_version": [1, 26, 0]
        },
        "modules": [{
            "type": "resources",
            "uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.fire3d.bedrock.pbr.module.v1")),
            "version": [1, 0, 0]
        }],
        "capabilities": ["pbr"]
    })

    package_mcpack(PACK_DIR, MCPACK_PATH)
    elapsed = time.perf_counter() - t0
    print(f"[OK] Built {PACK_DIR.name} in {elapsed:.2f}s -> {MCPACK_PATH.name} ({MCPACK_PATH.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    main()
