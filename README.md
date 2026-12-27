# ORBIS — Stylized 3D Environment Engine

A production-quality, real-time **Genshin Impact / DragonSword: Awakening**-inspired 3D stylized environment engine and interactive world editor built with **TypeScript, Vite 6, Three.js r174, custom GLSL shaders**, and a **100% CPU-only procedural painterly texture pipeline**.

![ORBIS Stylized Environment Engine — Editor HUD & Hero Vista](docs/engine_preview.png)

---

## Visual Showcase (Captured from Live WebGL Engine)

| Hero Vista (Golden Hour) | Ancient Wind-Temple Rune Archway |
| :---: | :---: |
| ![Hero Vista](docs/preview_vista.png) | ![Rune Archway](docs/preview_archway.png) |

| Arched Bridge & Terraced Waterfalls | Organic Canopies & Sakura Shrine Tree |
| :---: | :---: |
| ![Waterfalls & Bridge](docs/preview_waterfall.png) | ![Organic Canopies](docs/preview_canopy.png) |

| Amber Sunset Lighting Preset | Original Concept Art Direction |
| :---: | :---: |
| ![Amber Sunset](docs/preview_sunset.png) | ![Concept Art](docs/concept_sunlit_highlands.jpg) |

---

## Key Features & Rendering Architecture

- **Unified Genshin 3-Band Cel Lighting & Real Cast Shadows (`src/engine/shaders/genshinLighting.ts`)**
  - Custom 3-band stylized cel ramp with cool blue-teal shadows (`uShadowTint`), sky-to-ground hemisphere bounce GI (`uBounceColor`), warm terminator subsurface shift, Fresnel sun rims, and **9-tap Interleaved-Gradient-Noise (IGN) Poisson PCF** real directional shadow maps.
  - Height-aware **3-stop aerial perspective fog** with forward Mie sun-scatter glow.
- **Post-Processing Pipeline (`src/engine/shaders/PostProcessing.ts`)**
  - Half-resolution `UnrealBloomPass` calibrated for HDR cyan runes, sun disc, and delicate water sparkles + 12-sample radial volumetric god-rays + anime filmic grading.
- **CPU-Only Painterly Texture & Card Atlas Pipeline (`tools/generate_genshin_textures.py`)**
  - Generates seamless painterly grass, stratified cliffs + normal maps, cobblestones, weathered limestone, stylized bark, a **2×2 lineless tree canopy atlas** (Emerald Oak, Autumn Maple, Highland Pine, Sakura Blossom), a **3×3 meadow foliage atlas** (grass tufts, ferns, clover, shrubs, purple lupines, buttercups, glowing mana blossoms), and a **2×2 cumulus cloud atlas** with **Euclidean Distance Transform (EDT) alpha-color bleed** for fringe-free mipmapping.
- **Sculpted Procedural 3D World Assets (`src/engine/assets/`)**
  - **`StratifiedCliffsAndRocks.ts`**: Log-sum-exp faceted Genshin boulders (with baked moss, crevice AO, and bevel highlights) and multi-tiered stratified canyon mesas with overhanging emerald turf caps.
  - **`SculptedArchwayAndRuins.ts`**: Chamfered Wind-Temple Rune Archway with recessed glowing cyan rune inlays, 13 beveled arch voussoirs, fractured flanking pillars, 6 Catmull-Rom 3D hanging ivy garlands, stepped flagstones, 4 wayshrine lanterns, and an arched stone-and-timber river footbridge.
  - **`OrganicTreeGenerator.ts` & `StylizedTreeSystem.ts`**: Tapered Catmull-Rom trunks/boughs with spherical-normal instanced canopy cards, highlight shoulder rolloff, and alpha-tested dappled shadow casting.
- **Interactive World Editor HUD (`src/ui/EditorHUD.ts`)**
  - Live terrain sculpting (`Raise`, `Lower`, `Smooth`), splat & foliage painting (`Path`, `Grass`, `Wildflowers`, `Mana Herbs`), tree stamping across 4 species, 4 time-of-day presets (`Golden Hour`, `Crisp Midday`, `Amber Sunset`, `Twilight`), real-time sun/cel/bloom/wind/fog sliders, 4 camera bookmarks, and full JSON world save/load.

---

## Project Structure

```text
orbis-env-engine/
├── public/assets/textures/        # Generated painterly textures & RGBA card atlases
├── src/
│   ├── engine/
│   │   ├── EnvironmentEngine.ts   # Main WebGL orchestrator, camera bookmarks, brushes & save/load
│   │   ├── Atmosphere.ts          # 3-stop sky dome, hero cumulus clouds, sun light & time presets
│   │   ├── TerrainSystem.ts       # 192×192 heightmap, triplanar cliffs, splat blending & sculpting
│   │   ├── FoliageCardSystem.ts   # 21,500+ instanced meadow cards with terrain root-blend & LOD fade
│   │   ├── StylizedTreeSystem.ts  # Spherical-normal canopy billboards + alpha-tested cast shadows
│   │   ├── StylizedWater.ts       # Depth-tinted turquoise river, sparkles, waterfalls & plunge mist
│   │   ├── assets/
│   │   │   ├── OrganicTreeGenerator.ts
│   │   │   ├── SculptedArchwayAndRuins.ts
│   │   │   └── StratifiedCliffsAndRocks.ts
│   │   └── shaders/
│   │       ├── types.ts
│   │       ├── genshinLighting.ts
│   │       ├── genshinMaterials.ts
│   │       └── PostProcessing.ts
│   └── ui/EditorHUD.ts            # Studio glassmorphic editor HUD
├── tools/
│   ├── generate_genshin_textures.py  # Reproducible CPU painterly texture & atlas generator
│   └── capture_views.py              # Deterministic headless Playwright multi-angle QC capture
└── docs/
    ├── RND_NOTES.md               # Detailed R&D log, shader experiments & v1→v4 visual QC notes
    └── preview_*.png              # Curated multi-angle WebGL renders
```

---

## Quick Start

```bash
# Install dependencies
npm install

# Run live interactive dev server (http://localhost:5173)
npm run dev

# Type-check & build optimized production bundle
npm run build

# Regenerate all painterly textures & RGBA foliage atlases (CPU-only: Python + Pillow/NumPy/SciPy)
npm run gen:textures

# Capture deterministic 1600×900 multi-angle QC screenshots (requires Playwright)
python3 tools/capture_views.py --out docs/qc_shots
```

### Controls
- **Orbit / Paint**: Left-click drag (depending on active brush in the left toolbar)
- **Fly Navigation**: `W A S D` + `Q` / `E` elevation (`Shift` to boost)
- **Toggle HUD**: `H` (or bottom-right button)
- **Camera Bookmarks**: Top-right bar (`Vista`, `Rune Arch`, `Waterfalls`, `Tree Canopy`)

For full technical breakdowns, shader research, and iterative visual QC logs, see [`docs/RND_NOTES.md`](docs/RND_NOTES.md).
