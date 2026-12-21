# Mifjpn Fire3D PBR — Bedrock Edition

![Bedrock](https://img.shields.io/badge/Bedrock_Edition-26.0%2B-0078D4?style=flat-square)
![Engine](https://img.shields.io/badge/min__engine__version-1.26.0-1f6feb?style=flat-square)
![Resolution](https://img.shields.io/badge/Resolution-128x128_32fps-ff6a00?style=flat-square)
![Pipeline](https://img.shields.io/badge/RenderDragon-Vibrant_Visuals_PBR-8957e5?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2ea043?style=flat-square)

Procedural **128x128 3D-Relief PBR Fire, Campfire & Torch Overlay (`Mifjpn-Fire3D-Bedrock.mcpack`)** engineered for **Minecraft Bedrock Edition 26.0+** (`min_engine_version: 1.26.0`, RenderDragon / Vibrant Visuals).

外部画像を使用せず、流体乱流ドメインワープ・逆位相ボルテックス揺らぎ・立体曲率法線（`_normal`）・黒体放射発光マップ（`_mer`）・3D螺旋火の粉パーティクルを `NumPy` + `Pillow` から自動合成する、統合版 **Minecraft Bedrock Edition 26.0+** 向けの立体炎＆焚き火 PBR オーバーレイパック（MITライセンス）です。

---

## Key Features / 技術仕様

* **Counter-Phase Turbulent Advection (`fire_0/1`, `soul_fire_0/1`, `campfire_fire`)**
  * **32-Frame Looping Fluid Solver**: Time-periodic domain-warped fBm convection paired with Karman-vortex lateral sway perturbation.
  * **Cross-Plane 3D Parallax**: `fire_0` and `fire_1` oscillate in counter-phase with `blend_frames: true`, breaking flat billboard symmetry on intersecting flame planes.
* **RenderDragon 3D-Relief PBR (`_normal` + `_mer` + `.texture_set.json`)**
  * **Volumetric Lobe Normals (`_normal`)**: DirectX (`-Y`) cylindrical & thermal-gradient relief normals that catch surrounding specular highlights.
  * **Blackbody & Copper-Chloride Spectral Emissive (`_mer`)**: High-dynamic-range emissive core channels calibrated for Mifjpn-PT `#FF8538` / `#56D4FF` point-light temperatures.
* **Sculpted Pulsing Campfire Logs & 3D-Relief Torches**
  * **8-Frame Breathing Ember Logs (`campfire_log_lit`, `soul_campfire_log_lit`)**: Deep bark/fissure normal relief with pulsing thermal cracks.
  * **3D Helical Ember Particles**: 3-axis sinusoidal vortex acceleration on flame & campfire spark emitters.

---

## Architecture / モジュール構成

| Path | Description |
| :--- | :--- |
| **`Mifjpn-Fire3D-Bedrock.mcpack`** | Compiled Bedrock 26.0+ 128x 3D-relief fire, campfire & torch PBR overlay |
| `Mifjpn-Fire3D-Bedrock/` | Unpacked textures, `.texture_set.json`, `flipbook_textures.json` & 3D vortex particles |
| `fire3d_solver.py` | Periodic turbulent advection, lateral sway perturbation & DirectX normal/MER solver |
| `fire3d_materials.py` | Sculpted campfire logs, 8-frame breathing ember cracks, 3D torches & split-flame icon |
| `build_fire3d_bedrock.py` | Flipbook/particle pipeline generator & `.mcpack` packager |

---

## Installation & Load Order / 導入と推奨ロード順

Import `Mifjpn-Fire3D-Bedrock.mcpack` into Minecraft Bedrock Edition 26.0+ and place it **above** your base texture pack in **Active Resource Packs**:
（`.mcpack` を開くと、統合版へのインポートができます。リソースパック画面でベーステクスチャより**上**に配置してください）

1. **[`Mifjpn-PT-Clouds-Refurbish-Bedrock-Shader.mcpack`](https://github.com/mifjpn/mifjpn-pt-clouds-refurbish-addon)** *(or Clouds / Standard PT shader)*
2. **`Mifjpn-Fire3D-Bedrock.mcpack`** — *3D-relief fire, pulsing campfire & torch PBR overlay*
3. **[`Mifjpn-x128-FastLeaves.mcpack`](https://github.com/mifjpn/Mifjpn-x128-bedrock-texture)** *(Optional opaque foliage overlay)*
4. **[`Mifjpn-x128-Texture.mcpack`](https://github.com/mifjpn/Mifjpn-x128-bedrock-texture)** *(Base 128x128 PBR material pack)*

---

## License

MIT License
