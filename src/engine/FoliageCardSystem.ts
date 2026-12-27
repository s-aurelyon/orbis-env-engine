import * as THREE from 'three';
import { clamp, fbm2D, mulberry32 } from './noise';
import type { SharedUniforms } from './shaders/types';
import {
  GENSHIN_FOG_FUNCS_GLSL,
  GENSHIN_LIGHTING_FUNCS_GLSL,
  GENSHIN_SHARED_UNIFORMS_GLSL,
  createGenshinUniformRefs,
} from './shaders/genshinLighting';
import { TerrainSystem, WATER_LEVEL, WORLD_SIZE } from './TerrainSystem';

export type MeadowPaintCategory = 'grass' | 'wildflowers' | 'mana';

const MAX_INSTANCES = 28000;

/**
 * GPU-Instanced Genshin Meadow Foliage Card System.
 * Renders up to 28,000 crossed-quad alpha cards from `meadow_foliage_cards_rgba.png` (3x3 atlas)
 * with terrain-matched root color blending, real directional cast shadow reception,
 * 2-layer sunlit wind-gust waves, purple lupine/wildflower foreground storytelling, and live brush painting.
 */
export class FoliageCardSystem {
  public readonly mesh: THREE.InstancedMesh;
  public readonly material: THREE.ShaderMaterial;
  public activeCount = 0;
  public densityScale = 1.0;

  private basePositions: Float32Array;
  private atlasCells: Float32Array;
  private terrainColors: Float32Array;
  private scaleRotPhase: Float32Array;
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
    meadowAtlas.anisotropy = 4;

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
        ...createGenshinUniformRefs(shared),
        uMap: { value: meadowAtlas },
      },
      vertexShader: /* glsl */ `
        attribute vec2 aAtlasCell;
        attribute vec3 aGroundCol;
        attribute vec4 aPhase;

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
          vIsMana = step(1.5, aAtlasCell.x) * step(1.5, aAtlasCell.y);

          // Exact 3x3 atlas mapping with mipmap safety inset
          float cellSize = 1.0 / 3.0;
          float pad = 0.008;
          vec2 localUv = mix(vec2(pad), vec2(1.0 - pad), uv);
          float uBase = aAtlasCell.x * cellSize;
          float vBase = (2.0 - aAtlasCell.y) * cellSize;
          vAtlasUv = vec2(uBase + localUv.x * cellSize, vBase + localUv.y * cellSize);

          vec3 pos = position;
          vec4 worldOrigin = instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);

          // Distance-based LOD scale-down: smoothly sinks far grass into matching terrain albedo to cut overdraw
          float camDist = length(worldOrigin.xyz - cameraPosition);
          float lodScale = 1.0 - smoothstep(72.0, 118.0, camDist);
          pos *= lodScale;

          // Rolling golden Genshin meadow wind waves + fine per-blade tip flutter
          float gust = sin(worldOrigin.x * 0.072 + worldOrigin.z * 0.044 - uTime * 1.85) * 0.5 + 0.5;
          float gust2 = sin(worldOrigin.x * 0.028 - worldOrigin.z * 0.078 - uTime * 1.1) * 0.5 + 0.5;
          vWindWave = gust * 0.65 + gust2 * 0.35;

          float bend = (0.14 + vWindWave * 0.40) * uWindStrength * (vBladeY * vBladeY) * lodScale;
          float flutter = sin(uTime * 3.5 + aPhase.w * 6.2831) * 0.065 * uWindStrength * vBladeY * lodScale;

          vec4 wp = instanceMatrix * vec4(pos, 1.0);
          wp.x += bend + flutter;
          wp.z += (bend * 0.55) - flutter * 0.45;
          wp.y -= abs(bend) * 0.14;

          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        ${GENSHIN_SHARED_UNIFORMS_GLSL}
        uniform sampler2D uMap;

        varying vec2 vAtlasUv;
        varying float vBladeY;
        varying vec3 vGroundCol;
        varying vec3 vWorldPos;
        varying float vWindWave;
        varying float vIsMana;

        ${GENSHIN_LIGHTING_FUNCS_GLSL}
        ${GENSHIN_FOG_FUNCS_GLSL}

        void main() {
          vec4 tex = texture2D(uMap, vAtlasUv);
          if (tex.a < 0.36) discard;

          // Blend lower 44% of grass tuft into underlying terrain color for zero hard seams
          float rootBlend = smoothstep(0.0, 0.44, vBladeY);
          vec3 albedo = mix(vGroundCol * 0.96, tex.rgb, rootBlend);

          // Fast 1-tap directional shadow map lookup on grass blades (cuts 9x fragment cost on 21k cards)
          float shadowFactor = 1.0;
          if (uShadowEnabled > 0.5) {
            vec4 sc = uShadowMatrix * vec4(vWorldPos + vec3(0.0, 0.25, 0.0), 1.0);
            vec3 sp = sc.xyz / max(sc.w, 0.0001);
            if (sp.x > 0.01 && sp.x < 0.99 && sp.y > 0.01 && sp.y < 0.99 && sp.z > 0.0 && sp.z < 1.0) {
              shadowFactor = genshinShadowCompare(sp.xy, sp.z - 0.0012);
            }
          }

          vec3 L = normalize(uSunDir);
          vec3 V = normalize(cameraPosition - vWorldPos);
          // Upward-biased normal gives soft lush meadow illumination without harsh card creases
          vec3 softN = normalize(vec3(0.0, 1.0, 0.0) + L * 0.25);

          float ao = mix(0.76, 1.0, smoothstep(0.0, 0.55, vBladeY));
          vec3 col = applyGenshinLighting(albedo, softN, V, shadowFactor, ao, 0.0, 0.18 * vBladeY);

          // Sweeping sunlit wind-wave sheen & translucent backlit meadow glow (only where lit by sun!)
          float waveHighlight = smoothstep(0.52, 0.96, vWindWave) * vBladeY * 0.22 * shadowFactor;
          float backLight = pow(max(dot(-V, L), 0.0), 2.8) * vBladeY * 0.30 * shadowFactor;
          col += uSunColor * (waveHighlight + backLight);

          // Soft emissive cyan bloom on Mana-Rune Blossom petals (feeds subtle UnrealBloom!)
          if (vIsMana > 0.5 && vBladeY > 0.45) {
            float lum = dot(tex.rgb, vec3(0.2, 0.5, 0.8));
            col += vec3(0.25, 0.92, 1.05) * smoothstep(0.50, 0.92, lum) * 0.85;
          }

          col = applyGenshinFog(col, vWorldPos, cameraPosition, uSunDir);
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

    // 1. Curated lush foreground floral meadow border framing the Vista & Rune Archway
    // (Purple lupines, golden buttercups, feathery grass, and lush shrubs like concept_sunlit_highlands.jpg!)
    let fgAdded = 0;
    let fgTries = 0;
    while (fgAdded < 3200 && fgTries < 9000) {
      fgTries++;
      const wx = -44 + rng() * 52;
      const wz = 14 + rng() * 34;
      const y = this.terrain.getHeightAt(wx, wz);
      if (y < WATER_LEVEL + 0.6 || y > 20.0) continue;
      if (this.terrain.getNormalAt(wx, wz).y < 0.78) continue;
      if (this.terrain.getPathWeightAt(wx, wz) > 0.22) continue;

      const roll = rng();
      let col = 0;
      let row = 0;
      let scale = 0.85 + rng() * 0.75;

      if (roll < 0.68) {
        col = Math.floor(rng() * 3);
        row = 0;
        scale = 0.84 + rng() * 0.72;
      } else if (roll < 0.79) {
        col = 0; // Purple Lupines & White Daisies (signature foreground detail in concept art!)
        row = 2;
        scale = 0.88 + rng() * 0.56;
      } else if (roll < 0.91) {
        col = 1; // Golden Buttercups
        row = 2;
        scale = 0.82 + rng() * 0.52;
      } else if (roll < 0.965) {
        col = rng() < 0.55 ? 0 : 1; // Ferns & Clover
        row = 1;
        scale = 0.90 + rng() * 0.65;
      } else if (roll < 0.99) {
        col = 2; // Painterly Miniature Bush Clump
        row = 1;
        scale = 1.25 + rng() * 0.95;
      } else {
        col = 2; // Rare Glowing Cyan Mana-Rune Blossoms as magical accents
        row = 2;
        scale = 1.05 + rng() * 0.55;
      }

      this.addInstance(wx, wz, col, row, scale, rng() * Math.PI * 2, rng());
      fgAdded++;
    }

    // 2. Expansive rolling valley & highland meadow scatter
    const target = 21500;
    let attempts = 0;
    while (this.totalPopulated < target && attempts < target * 4) {
      attempts++;
      const wx = (rng() - 0.5) * (WORLD_SIZE * 0.82);
      const wz = (rng() - 0.44) * (WORLD_SIZE * 0.82);

      const y = this.terrain.getHeightAt(wx, wz);
      if (y < WATER_LEVEL + 0.55 || y > 22.0) continue;

      const normal = this.terrain.getNormalAt(wx, wz);
      if (normal.y < 0.78) continue;

      const pathW = this.terrain.getPathWeightAt(wx, wz);
      if (pathW > 0.34 && rng() < 0.90) continue;

      const clump = fbm2D(wx * 0.055 + 3.1, wz * 0.055 - 2.4, 3);
      if (clump < 0.24 && rng() < 0.62) continue;

      let col = 0;
      let row = 0;
      let scale = 0.85 + rng() * 0.8;

      const roll = rng();
      if (roll < 0.72) {
        col = Math.floor(rng() * 3);
        row = 0;
        scale = 0.82 + rng() * 0.88;
      } else if (roll < 0.83) {
        col = rng() < 0.55 ? 0 : 1;
        row = 1;
        scale = 0.9 + rng() * 0.72;
      } else if (roll < 0.88) {
        col = 2; // Bush card
        row = 1;
        scale = 1.3 + rng() * 1.15;
      } else if (roll < 0.97) {
        col = rng() < 0.52 ? 0 : 1; // Lupines/Daisies & Buttercups
        row = 2;
        scale = 0.92 + rng() * 0.65;
      } else {
        col = 2; // Rare glowing mana blossom
        row = 2;
        scale = 1.0 + rng() * 0.55;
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

  public paintFoliage(wx: number, wz: number, radius: number, category: MeadowPaintCategory): void {
    const count = category === 'grass' ? 46 : 26;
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
        col = Math.random() < 0.52 ? 0 : 1;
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
