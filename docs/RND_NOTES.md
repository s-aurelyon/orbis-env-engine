# ORBIS Environment Engine — Genshin Impact Visual Quality R&D Notes

This document records the artistic research, technical shader experiments, procedural 3D geometry pipelines, iterative visual QC findings, performance optimizations, and remaining limitations discovered while developing the **ORBIS Stylized Environment Engine** on a 100% CPU-only, free & open-source toolchain.

---

## 1. Visual Identity & Core Pillars (Genshin Impact / HoYoverse Study)

Analyzing Genshin Impact's Mondstadt & Liyue highlands alongside our reference concept art (`docs/concept_sunlit_highlands.jpg`) revealed six pillars that separate AAA stylized anime worlds from generic low-poly or realistic PBR scenes:

1. **Unified 3-Band Cel Lighting with Colored Cast Shadows**: Shadows are never desaturated grey or black. Both self-shadowing (`dot(N, L)`) and real directional cast shadows push surfaces into a luminous cool blue-teal shadow band (`uShadowTint`), lifted by sky-to-ground hemisphere bounce GI (`uBounceColor`) and warm subsurface shift right along the cel terminator.
2. **Painterly, Lineless Foliage Atlases**: Hard black outlines on distant vegetation cards create noisy aliasing and muddy canopies. Instead, hand-painted brush clusters with internal hue/value gradients (warm sunlit crown highlights → saturated midtones → cool teal-shadowed interiors) and **Euclidean Distance Transform (EDT) alpha-color bleed** eliminate dark mipmap fringes.
3. **Spherical-Normal Canopy Lighting**: Tree canopy billboards use transferred normals pointing outward from each canopy lobe's center (`aSphereNormal`) rather than flat camera-facing quad normals, making clusters read as cohesive, sculptural painted clouds.
4. **Seamless Terrain-to-Grass Root Blending**: Grass tufts blend their bottom ~44% directly into the underlying terrain albedo sampled at spawn time, removing harsh intersection lines between grass cards and rolling hills.
5. **Height-Aware 3-Stop Aerial Perspective**: Distance fog transitions from warm sunlit valley mist (`uFogNearColor`) → luminous mid-distance veil → cool cerulean mountain haze (`uFogFarColor`) with forward Mie sun-scatter glow, separating foreground, midground, and background silhouettes.
6. **Curated Environmental Composition & Storytelling**: Intentional framing—hero foreground oak, 3/4-angled Ancient Wind-Temple Rune Archway with hanging ivy vines, stepped cobblestone flagstones, wayshrine lanterns, winding turquoise river, arched timber footbridge, and terraced waterfall canyons.

---

## 2. Technical Architecture & Experiments

### 2.1 CPU-Only Painterly Texture Pipeline (`tools/generate_genshin_textures.py`)
- **Stack**: Python 3.12 + Pillow + NumPy + SciPy (`scipy.ndimage.distance_transform_edt`).
- **Key Breakthrough — EDT Alpha Bleed**: Standard alpha-masked PNGs bleed black `(0,0,0)` into transparent pixels during bilinear filtering and mipmapping, creating dark halos around tree leaves and clouds. Running `distance_transform_edt` to propagate nearest-opaque RGB values into transparent regions eliminated fringe artifacts completely.
- **Generated Assets (`public/assets/textures/`)**:
  - `painterly_grass_albedo.png`, `painterly_cliff_albedo.png`, `painterly_cliff_normal.png`, `painterly_cobble_albedo.png`, `painterly_ruin_stone.png`, `stylized_bark.png`
  - `tree_canopy_cards_rgba.png` (2×2 atlas: Emerald Oak, Golden Autumn, Highland Pine, Sakura Blossom)
  - `meadow_foliage_cards_rgba.png` (3×3 atlas: 3 painterly grass tufts, fern, clover, miniature bush, purple lupine/daisy, golden buttercup, glowing cyan mana blossom)
  - `sky_cloud_cards_rgba.png` (2×2 cumulus cloud atlas)

### 2.2 Unified Shader & Real Shadow Pipeline (`src/engine/shaders/`)
- **Three.js r174 Shadow Map Decoding (`genshinLighting.ts`)**: Verified against Three.js r174 `packing.glsl.js` (`RGBADepthPacking`, MSB in `.r`, LSB in `.a`). `DirectionalLight.shadow.matrix` already includes the `[0.5, 0.5, 0.5]` bias matrix.
- **Soft Penumbras without Banding**: 9-tap Poisson disk rotated per-pixel via **Interleaved Gradient Noise (IGN)** with slope-scaled normal-offset bias and smooth orthographic frustum edge fading.
- **Alpha-Tested Canopy Cast Shadows**: `StylizedTreeSystem.ts` attaches a custom `RGBADepthPacking` alpha-tested `customDepthMaterial` to the instanced canopy mesh so sunlight casts authentic dappled leaf shadows onto the flagstones, archway, and meadow.
- **Post-Processing (`PostProcessing.ts`)**: Half-resolution `UnrealBloomPass` (threshold `0.94`, controlled strength) + 12-sample radial volumetric god-rays + subtle anime filmic S-curve grading.

### 2.3 Procedural 3D Asset Generators (`src/engine/assets/`)
- **`StratifiedCliffsAndRocks.ts`**:
  - *Faceted Boulders*: Log-sum-exp smooth minimum intersection of a subdivided welded icosphere against 13 directional cleavage planes + tilted strata grooves, baking moss (`r`), crevice AO (`g`), and chiseled bevel highlights (`b`) into vertex colors.
  - *Terraced Cliff Mesas*: 14-ring sculpted geological strata profiles with overhanging emerald turf caps and subterranean base skirts to prevent floating on steep slopes.
- **`SculptedArchwayAndRuins.ts`**:
  - Chamfered `ExtrudeGeometry` masonry blocks, fluted rune columns with recessed glowing cyan rune inlays, 13 individually beveled trapezoidal voussoirs + crest keystone, leaning fractured flanking pillars, 6 Catmull-Rom 3D hanging ivy vine garlands, stepped cobblestone flagstones, 4 pagoda-roofed wayshrine lanterns, and an arched stone-and-timber valley footbridge.
- **`OrganicTreeGenerator.ts`**:
  - Tapered Catmull-Rom trunks with buttress root flares, organic primary/secondary boughs, and structured `CanopyLobeSpec` anchors for multi-tier spherical-normal foliage placement.

---

## 3. Iterative Visual QC Log (v1 → v4)

All iterations were evaluated using automated 1600×900 multi-angle headless WebGL captures (`tools/capture_views.py`) across 4 camera bookmarks (`vista`, `archway`, `waterfall`, `canopy`) and multiple time-of-day presets (`golden`, `sunset`, `midday`).

| Iteration | Issues Found in Visual QC | Fixes Implemented |
| :--- | :--- | :--- |
| **v1 → v2** | Generic v1 textures, dark cloud alpha fringes, no real cast shadows, blocky ruins/trees, missing post-processing. | Built full painterly Python texture suite with EDT bleed, unified Genshin cel lighting + 9-tap real shadow sampling, sculpted archway/cliffs/organic trees, and bloom + god-ray post-processing. |
| **v2 → v3** | 1) Archway rotated 90° edge-on to vista camera.<br>2) Narrow vertical cliff cylinders blocked central valley & sky.<br>3) Blown-out solid white specular patch on river under bridge.<br>4) Bright pink sakura blossoms clipping to pure white.<br>5) Grass obscuring cobblestone path & excessive neon cyan flowers.<br>6) Dark grey cloud undersides. | 1) Rotated archway to `-π·0.22` (heroic 3/4 framing).<br>2) Widened eastern cliffs into terraced mesas & opened northern valley sightline.<br>3) Tightened water specular (`pow 160`) + ripple sparkle modulation.<br>4) Added soft highlight shoulder rolloff on canopies & raised `bloomThreshold` to `0.94`.<br>5) Tightened path clearance (`>0.22`) & rebalanced foreground meadow ratios.<br>6) Lifted cloud shadow undersides to luminous sky-periwinkle & warmed bridge timber albedo. |
| **v3 → v4** | 1) Corner of widened cliff `seed: 4104` poked slightly through middle waterfall ribbon.<br>2) Upper eastern plateau slightly high against skyline.<br>3) Waterfalls needed softer plunge-pool mist transition. | 1) Repositioned flanking cliff clear of waterfall & moved main waterfall forward 1.1m.<br>2) Lowered upper plateau shelves for expansive azure sky & cumulus clouds.<br>3) Added dual horizontal foam ring + rising vertical spray mist plumes at each plunge pool. |

---

## 4. Performance Optimization Pipeline

Following the quality-first workflow, optimizations were applied after visual benchmarks were locked:

- **Shadow Map Caching**: `shadowMap.autoUpdate = false` with on-demand `requestShadowUpdate()` triggered only on terrain sculpting, tree stamping, or lighting/preset changes.
- **Fast 1-Tap Grass Shadows**: Uses 1-tap shadow lookup on 21,500+ grass cards while reserving 9-tap IGN Poisson PCF for terrain, cliffs, ruins, and trees.
- **Distance-Based Grass LOD**: Vertex shader smoothly scales distant meadow cards to zero between `72m` and `118m`, sinking them invisibly into matching terrain grass albedo and eliminating far-field alpha-test overdraw.
- **Software WebGL Resilience**: Auto-detects SwiftShader/llvmpipe renderers to disable MSAA, cap DPR at `1.0`, and yield cleanly between heavy frames; `setPaused()` + `renderSingleFrame()` enables deterministic headless screenshot verification.
- **Bundle Splitting**: Vite splits `three` into a dedicated `three-vendor` chunk (`~131 kB` gzipped), keeping app code lean (`~54 kB` gzipped) with zero build warnings.

---

## 5. Remaining Limitations & Future R&D Directions

- **Single-Cascade Orthographic Shadow Frustum**: Distant mountains beyond `±78m` fade smoothly out of the shadow frustum; a 2-cascade CSM would extend crisp directional shadows to the far horizon.
- **Dynamic Water Reflections**: River reflections currently use stylized Fresnel + sky/fog tinting rather than planar reflections or screen-space reflections (SSR).
- **Procedural Fauna & Ambient Life**: Adding boid-flocking distant birds, fluttering meadow butterflies, and glTF export of the procedural cliffs/archway/trees for external engines (Godot, Blender, Unity) are natural next milestones.
