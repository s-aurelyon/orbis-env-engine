# ORBIS — Stylized Anime Environment Engine & World Editor

A lightweight, environment-focused 3D rendering engine and interactive world author inspired by **Genshin Impact** and **DragonSword : Awakening**. Built with **TypeScript, Three.js, and custom GLSL shaders** — stripped of RPG/combat bloat so every subsystem focuses purely on creating vibrant, painterly anime open-world landscapes.

### Live 3D Engine & World Editor
![ORBIS Live Stylized Engine Screenshot](docs/engine_preview.png)

### Concept Art Direction
![Sunlit Highlands Concept Art](docs/concept_sunlit_highlands.jpg)

---

## Key Stylized Rendering Features

- **Spherical Normal Transfer on Tree Canopy Cards (`src/engine/StylizedTreeSystem.ts`):**
  Tree canopies are assembled from GPU-instanced alpha cards (`tree_canopy_cards_rgba.png`) arranged in cloud-like lobes around sculpted trunks. Each card's lighting normal radiates outward from its canopy lobe center rather than its flat quad face, producing cohesive Ghibli/Genshin-style cel-shaded foliage volumes with sunlit Fresnel rim glow.
- **GPU-Instanced Meadow Foliage Cards (`src/engine/FoliageCardSystem.ts`):**
  Renders 18,000–26,000 crossed-quad grass tufts, ferns, clover, wildflowers, shrubs, and glowing mana-rune blossoms from a single 3×3 true-RGBA atlas (`meadow_foliage_cards_rgba.png`) with terrain-matched root color blending and two-layer world-space rolling wind waves.
- **Cel-Shaded Heightmap & Triplanar Cliff Terrain (`src/engine/TerrainSystem.ts`):**
  4-channel splatmap terrain (emerald meadow, sunlit highland turf, warm cobblestone paths, and triplanar pale-stone cliffs) lit by a stepped half-Lambert cel ramp with cool blue-teal sky-tinted shadows and height-aware aerial perspective fog.
- **Stylized Turquoise River & Cascading Waterfalls (`src/engine/StylizedWater.ts`):**
  Depth-tinted turquoise-to-cerulean water shader with animated shoreline foam waves, specular sun glints, and cascading foam waterfall curtains.
- **Painterly Anime Sky & Drifting Cloud Cards (`src/engine/Atmosphere.ts`):**
  Gradient sky dome with sun scattering halo, drifting cumulus cloud cards (`sky_cloud_cards_rgba.png`), floating sunlit pollen/mana motes, and 4 instant Time-of-Day moods (*Golden Hour*, *Crisp Midday*, *Amber Sunset*, *Twilight*).
- **Interactive World Authoring Editor (`src/ui/EditorHUD.ts`):**
  Real-time terrain sculpting (Raise, Carve, Smooth), splatmap path painting, live foliage/wildflower/mana-herb brushes, 4-species stylized tree stamping (*Emerald Broadleaf*, *Golden Autumn Maple*, *Highland Pine*, *Sacred Blossom*), cinematic camera bookmarks, and JSON world export/import.

---

## Foliage & Sky Card Atlases

All texture cards are true-RGBA PNG atlases with mipmap-safe UV margins, generated via reproducible Python scripts in `tools/`:

| Atlas | Grid | Contents |
| :--- | :--- | :--- |
| `public/assets/textures/tree_canopy_cards_rgba.png` | 2×2 | Emerald Broadleaf, Golden Autumn Maple, Highland Pine Fan, Sacred Blossom |
| `public/assets/textures/meadow_foliage_cards_rgba.png` | 3×3 | 3 Grass Tufts, Fern, Clover, Shrub Card, Sky Wildflowers, Golden Buttercups, Glowing Mana-Rune Blossoms |
| `public/assets/textures/sky_cloud_cards_rgba.png` | 2×2 | 4 Painterly Cumulus Cloud Cards (alpha-bleed safe, zero dark halo) |

---

## Quick Start

```bash
npm install
npm run dev
```

Open the local URL printed by Vite (default `http://localhost:5173`).

### Controls
- **Orbit / Inspect:** Left-drag to orbit, scroll to zoom, right-drag to pan
- **Free-Fly Navigation:** `W A S D` + `Q`/`E` for elevation (`Shift` to boost)
- **Sculpt & Paint:** Pick any brush from the left dock and click/drag on the terrain
- **Clean Screenshot Mode:** Press `H` to toggle the editor HUD

### Regenerate Procedural Texture Atlases
```bash
npm run gen:textures
```

### Production Build
```bash
npm run build
```
