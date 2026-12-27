import * as THREE from 'three';
import { clamp, fbm2D, mulberry32 } from './noise';
import type { SharedUniforms } from './Atmosphere';
import { TerrainSystem, WATER_LEVEL, WORLD_SIZE } from './TerrainSystem';

export type MeadowPaintCategory = 'grass' | 'wildflowers' | 'mana';

const MAX_INSTANCES = 26000;

/**
 * GPU-Instanced Meadow Foliage Card System.
 * Renders 15,000–26,000 crossed-quad alpha cards from `meadow_foliage_cards_rgba.png` (3x3 atlas)
 * with terrain-matched root color blending, 2-layer world-space wind waves, and live brush painting.
 */
export class FoliageCardSystem {
  public readonly mesh: THREE.InstancedMesh;
  public readonly material: THREE.ShaderMaterial;
  public activeCount = 0;
  public densityScale = 1.0;

  private basePositions: Float32Array; // x, z pairs
  private atlasCells: Float32Array;    // col, row in 3x3 atlas
  private terrainColors: Float32Array; // r, g, b ground tint
  private scaleRotPhase: Float32Array; // scaleX, scaleY, rotY, windPhase
  private totalPopulated = 0;

  private readonly dummy = new THREE.Object3D();

  constructor(
    scene: THREE.Scene,
    private terrain: TerrainSystem,
    shared: SharedUniforms,
    meadowAtlas: THREE.Texture
  ) {
    meadowAtlas.colorSpace = THREE.SRGBColorSpace;
    meadowAtlas.minFilter = THREE.LinearMipmapLinearFilter;
    meadowAtlas.magFilter = THREE.LinearFilter;

    // Crossed two-plane tuft geometry (bottom anchored at y=0, height=1)
    const geo = this.createCrossedCardGeometry();

    this.basePositions = new Float32Array(MAX_INSTANCES * 2);
    this.atlasCells = new Float32Array(MAX_INSTANCES * 2);
    this.terrainColors = new Float32Array(MAX_INSTANCES * 3);
    this.scaleRotPhase = new Float32Array(MAX_INSTANCES * 4);

    geo.setAttribute('aAtlasCell', new THREE.InstancedBufferAttribute(this.atlasCells, 2));
    geo.setAttribute('aGroundCol', new THREE.InstancedBufferAttribute(this.terrainColors, 3));
    geo.setAttribute('aPhase', new THREE.InstancedBufferAttribute(this.scaleRotPhase, 4));

    this.material = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: {
        uMap: { value: meadowAtlas },
        uTime: shared.uTime,
        uSunDir: shared.uSunDir,
        uSunColor: shared.uSunColor,
        uShadowTint: shared.uShadowTint,
        uFogColor: shared.uFogColor,
        uFogDensity: shared.uFogDensity,
        uWindStrength: shared.uWindStrength,
        uCelSoftness: shared.uCelSoftness,
      },
      vertexShader: /* glsl */ `
        attribute vec2 aAtlasCell;
        attribute vec3 aGroundCol;
        attribute vec4 aPhase; // x: unused, y: unused, z: unused, w: wind phase

        uniform float uTime;
        uniform float uWindStrength;

        varying vec2 vAtlasUv;
        varying float vBladeY;
        varying vec3 vGroundCol;
        varying vec3 vWorldPos;
        varying float vWindWave;
        varying float vIsMana;

        void main() {
          vBladeY = clamp(uv.y, 0.0, 1.0);
          vGroundCol = aGroundCol;
          // Cell (col=2, row=2) is the glowing Mana-Rune Blossom card
          vIsMana = step(1.5, aAtlasCell.x) * step(1.5, aAtlasCell.y);

          // Map quad UV into exact 3x3 atlas cell with slight inset to avoid mipmap bleed
          float cellSize = 1.0 / 3.0;
          float pad = 0.008;
          vec2 localUv = mix(vec2(pad), vec2(1.0 - pad), uv);
          // row 0 is top of image (v = 0.666..1.0), row 2 is bottom (v = 0.0..0.333)
          float uBase = aAtlasCell.x * cellSize;
          float vBase = (2.0 - aAtlasCell.y) * cellSize;
          vAtlasUv = vec2(uBase + localUv.x * cellSize, vBase + localUv.y * cellSize);

          vec3 pos = position;
          vec4 worldOrigin = instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);

          // Two-layer anime meadow wind: sweeping macro gust wave + per-tuft tip flutter
          float gust = sin(worldOrigin.x * 0.075 + worldOrigin.z * 0.045 - uTime * 1.9) * 0.5 + 0.5;
          float gust2 = sin(worldOrigin.x * 0.03 - worldOrigin.z * 0.08 - uTime * 1.15) * 0.5 + 0.5;
          vWindWave = gust * 0.65 + gust2 * 0.35;

          float bend = (0.14 + vWindWave * 0.38) * uWindStrength * (vBladeY * vBladeY);
          float flutter = sin(uTime * 3.6 + aPhase.w * 6.2831) * 0.06 * uWindStrength * vBladeY;

          vec4 wp = instanceMatrix * vec4(pos, 1.0);
          wp.x += bend + flutter;
          wp.z += (bend * 0.55) - flutter * 0.5;
          // Slight natural vertical dip when wind bends tall blades over
          wp.y -= abs(bend) * 0.14;

          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uMap;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uShadowTint;
        uniform vec3 uFogColor;
        uniform float uFogDensity;

        varying vec2 vAtlasUv;
        varying float vBladeY;
        varying vec3 vGroundCol;
        varying vec3 vWorldPos;
        varying float vWindWave;
        varying float vIsMana;

        void main() {
          vec4 tex = texture2D(uMap, vAtlasUv);
          if (tex.a < 0.38) discard;

          // Blend lower 42% of foliage tuft smoothly into terrain color below it
          float rootBlend = smoothstep(0.0, 0.44, vBladeY);
          vec3 col = mix(vGroundCol * 0.94, tex.rgb, rootBlend);

          // Sunlit rolling wind-wave sheen (classic Genshin / BotW golden meadow shimmer)
          vec3 L = normalize(uSunDir);
          vec3 V = normalize(cameraPosition - vWorldPos);
          float sunUp = clamp(L.y * 1.6, 0.25, 1.0);
          float waveHighlight = smoothstep(0.52, 0.95, vWindWave) * vBladeY * 0.22;

          // Subtle backlit translucency when looking toward the sun
          float backLight = pow(max(dot(-V, L), 0.0), 3.0) * vBladeY * 0.32;

          col *= mix(uShadowTint * 1.15, uSunColor * 1.08, 0.38 + 0.62 * sunUp);
          col += uSunColor * (waveHighlight + backLight);

          // Soft emissive cyan bloom on Mana-Rune Blossom petals
          if (vIsMana > 0.5 && vBladeY > 0.45) {
            float lum = dot(tex.rgb, vec3(0.2, 0.5, 0.8));
            col += vec3(0.25, 0.88, 1.0) * smoothstep(0.55, 0.95, lum) * 0.65;
          }

          // Match terrain height-aware aerial perspective fog
          float dist = length(cameraPosition - vWorldPos);
          float heightAtten = exp(-max(0.0, vWorldPos.y + 4.0) * 0.018);
          float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.55) * (0.72 + 0.45 * heightAtten));
          col = mix(col, uFogColor, clamp(fogFactor, 0.0, 0.92));

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    this.mesh = new THREE.InstancedMesh(geo, this.material, MAX_INSTANCES);
    this.mesh.frustumCulled = false;
    this.mesh.name = 'MeadowFoliageCards';
    scene.add(this.mesh);

    this.populateInitialMeadow();
  }

  private createCrossedCardGeometry(): THREE.BufferGeometry {
    // 2 crossed quads (at 0° and 65°) anchored at bottom y=0, height=1, width=1.15
    const w = 0.58;
    const h = 1.0;
    const angles = [0, Math.PI * 0.36, -Math.PI * 0.32];
    const positions: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];

    angles.forEach((ang, planeIdx) => {
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const baseV = planeIdx * 4;

      // 4 corners: BL, BR, TL, TR
      positions.push(
        -w * ca, 0, -w * sa,
         w * ca, 0,  w * sa,
        -w * ca, h, -w * sa,
         w * ca, h,  w * sa
      );
      uvs.push(0, 0, 1, 0, 0, 1, 1, 1);
      indices.push(baseV + 0, baseV + 1, baseV + 2, baseV + 2, baseV + 1, baseV + 3);
    });

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return geo;
  }

  private populateInitialMeadow(): void {
    const rng = mulberry32(9001);
    const target = 18500;
    let attempts = 0;

    while (this.totalPopulated < target && attempts < target * 4) {
      attempts++;
      // Concentrate richly in foreground/midground highlands (-85..75)
      const wx = (rng() - 0.52) * (WORLD_SIZE * 0.78);
      const wz = (rng() - 0.44) * (WORLD_SIZE * 0.78);

      const y = this.terrain.getHeightAt(wx, wz);
      if (y < WATER_LEVEL + 0.55 || y > 21.0) continue;

      const normal = this.terrain.getNormalAt(wx, wz);
      if (normal.y < 0.78) continue; // Keep off steep vertical cliffs

      const pathW = this.terrain.getPathWeightAt(wx, wz);
      if (pathW > 0.35 && rng() < 0.88) continue; // Keep stone paths mostly clear

      // Natural clumping via noise
      const clump = fbm2D(wx * 0.06 + 3.1, wz * 0.06 - 2.4, 3);
      if (clump < 0.25 && rng() < 0.65) continue;

      // Choose card cell from our 3x3 meadow atlas:
      // Row 0: Grass tufts (0,0), (1,0), (2,0)
      // Row 1: Fern (0,1), Clover (1,1), Shrub (2,1)
      // Row 2: Sky wildflowers (0,2), Golden buttercups (1,2), Mana-rune blossoms (2,2)
      let col = 0;
      let row = 0;
      let scale = 0.85 + rng() * 0.75;

      const archDist = Math.hypot(wx - -22, wz - 26);
      const roll = rng();
      if (archDist < 22 && roll < 0.14) {
        // Glowing Mana-Rune Blossoms & wildflowers around the ancient archway ruins!
        col = rng() < 0.45 ? 2 : rng() < 0.5 ? 0 : 1;
        row = 2;
        scale = 0.95 + rng() * 0.65;
      } else if (roll < 0.70) {
        col = Math.floor(rng() * 3);
        row = 0;
        scale = 0.8 + rng() * 0.85;
      } else if (roll < 0.82) {
        col = rng() < 0.55 ? 0 : 1; // Fern or clover
        row = 1;
        scale = 0.9 + rng() * 0.7;
      } else if (roll < 0.87) {
        col = 2; // Lush mini shrub card
        row = 1;
        scale = 1.35 + rng() * 1.1;
      } else {
        col = rng() < 0.52 ? 0 : 1; // Sky blue or golden wildflowers
        row = 2;
        scale = 0.9 + rng() * 0.65;
      }

      this.addInstance(wx, wz, col, row, scale, rng() * Math.PI * 2, rng());
    }

    this.flushBuffers();
  }

  private addInstance(
    wx: number,
    wz: number,
    col: number,
    row: number,
    scale: number,
    rotY: number,
    phase: number
  ): void {
    if (this.totalPopulated >= MAX_INSTANCES) return;
    const i = this.totalPopulated++;

    const y = this.terrain.getHeightAt(wx, wz);
    const groundCol = this.terrain.getGroundColorAt(wx, wz);

    this.basePositions[i * 2 + 0] = wx;
    this.basePositions[i * 2 + 1] = wz;
    this.atlasCells[i * 2 + 0] = col;
    this.atlasCells[i * 2 + 1] = row;
    this.terrainColors[i * 3 + 0] = groundCol.r;
    this.terrainColors[i * 3 + 1] = groundCol.g;
    this.terrainColors[i * 3 + 2] = groundCol.b;
    this.scaleRotPhase[i * 4 + 0] = scale;
    this.scaleRotPhase[i * 4 + 1] = scale * (0.85 + (phase % 0.35));
    this.scaleRotPhase[i * 4 + 2] = rotY;
    this.scaleRotPhase[i * 4 + 3] = phase;

    this.dummy.position.set(wx, y - 0.08, wz);
    this.dummy.rotation.set(0, rotY, 0);
    this.dummy.scale.set(scale, this.scaleRotPhase[i * 4 + 1], scale);
    this.dummy.updateMatrix();
    this.mesh.setMatrixAt(i, this.dummy.matrix);
  }

  /** Interactive foliage brush: scatter new grass, wildflowers, or glowing mana-herbs. */
  public paintFoliage(wx: number, wz: number, radius: number, category: MeadowPaintCategory): void {
    const count = category === 'grass' ? 42 : 24;
    for (let k = 0; k < count; k++) {
      if (this.totalPopulated >= MAX_INSTANCES) break;
      const a = Math.random() * Math.PI * 2;
      const r = Math.sqrt(Math.random()) * radius;
      const px = wx + Math.cos(a) * r;
      const pz = wz + Math.sin(a) * r;
      const y = this.terrain.getHeightAt(px, pz);
      if (y < WATER_LEVEL + 0.35) continue;

      let col = 0;
      let row = 0;
      let scale = 1.0;

      if (category === 'grass') {
        const pick = Math.random();
        if (pick < 0.75) {
          col = Math.floor(Math.random() * 3);
          row = 0;
          scale = 0.85 + Math.random() * 0.85;
        } else {
          col = Math.random() < 0.5 ? 0 : 1;
          row = 1;
          scale = 0.95 + Math.random() * 0.65;
        }
      } else if (category === 'wildflowers') {
        col = Math.random() < 0.5 ? 0 : 1;
        row = 2;
        scale = 1.0 + Math.random() * 0.7;
      } else {
        col = 2;
        row = 2;
        scale = 1.1 + Math.random() * 0.75;
      }

      this.addInstance(px, pz, col, row, scale, Math.random() * Math.PI * 2, Math.random());
    }
    this.flushBuffers();
  }

  /** Re-snap foliage instances in an edited region when terrain is sculpted. */
  public syncHeightsInRadius(wx: number, wz: number, radius: number): void {
    const rSq = (radius + 2.0) ** 2;
    let changed = false;

    for (let i = 0; i < this.totalPopulated; i++) {
      const px = this.basePositions[i * 2 + 0];
      const pz = this.basePositions[i * 2 + 1];
      const dx = px - wx;
      const dz = pz - wz;
      if (dx * dx + dz * dz > rSq) continue;

      const y = this.terrain.getHeightAt(px, pz);
      const scaleX = this.scaleRotPhase[i * 4 + 0];
      const scaleY = this.scaleRotPhase[i * 4 + 1];
      const rotY = this.scaleRotPhase[i * 4 + 2];
      const hide = y < WATER_LEVEL + 0.25 ? 0.0001 : 1.0;

      this.dummy.position.set(px, y - 0.08, pz);
      this.dummy.rotation.set(0, rotY, 0);
      this.dummy.scale.set(scaleX * hide, scaleY * hide, scaleX * hide);
      this.dummy.updateMatrix();
      this.mesh.setMatrixAt(i, this.dummy.matrix);

      const gc = this.terrain.getGroundColorAt(px, pz);
      this.terrainColors[i * 3 + 0] = gc.r;
      this.terrainColors[i * 3 + 1] = gc.g;
      this.terrainColors[i * 3 + 2] = gc.b;
      changed = true;
    }

    if (changed) {
      this.mesh.instanceMatrix.needsUpdate = true;
      (this.mesh.geometry.attributes.aGroundCol as THREE.InstancedBufferAttribute).needsUpdate = true;
    }
  }

  public setDensityScale(scale: number): void {
    this.densityScale = clamp(scale, 0.1, 1.0);
    this.activeCount = Math.floor(this.totalPopulated * this.densityScale);
    this.mesh.count = this.activeCount;
  }

  private flushBuffers(): void {
    this.activeCount = Math.floor(this.totalPopulated * this.densityScale);
    this.mesh.count = this.activeCount;
    this.mesh.instanceMatrix.needsUpdate = true;
    (this.mesh.geometry.attributes.aAtlasCell as THREE.InstancedBufferAttribute).needsUpdate = true;
    (this.mesh.geometry.attributes.aGroundCol as THREE.InstancedBufferAttribute).needsUpdate = true;
    (this.mesh.geometry.attributes.aPhase as THREE.InstancedBufferAttribute).needsUpdate = true;
  }
}
