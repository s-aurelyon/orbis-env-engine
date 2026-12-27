import * as THREE from 'three';
import { clamp, fbm2D, lerp, ridgedFbm2D, smoothstep } from './noise';
import type { SharedUniforms } from './shaders/types';
import {
  GENSHIN_FOG_FUNCS_GLSL,
  GENSHIN_LIGHTING_FUNCS_GLSL,
  GENSHIN_SHARED_UNIFORMS_GLSL,
  createGenshinUniformRefs,
} from './shaders/genshinLighting';

export const WORLD_SIZE = 220;
export const GRID_RES = 192; // 193 x 193 vertices for crisp hills & riverbanks
export const WATER_LEVEL = 0.0;

export interface TerrainTextures {
  grassAlbedo: THREE.Texture;
  cliffAlbedo: THREE.Texture;
  cliffNormal: THREE.Texture;
  cobbleAlbedo: THREE.Texture;
}

/**
 * High-resolution editable Genshin Impact stylized terrain system.
 * Combines hand-painted gouache grass, sunlit ridge meadows, ancient cobblestone trails,
 * triplanar stratified cliff rock + normal mapping, real 9-tap soft directional cast shadows,
 * cool blue-teal shadows + bounce GI, and 3-stop height-aware aerial perspective fog.
 */
export class TerrainSystem {
  public readonly mesh: THREE.Mesh;
  public readonly geometry: THREE.PlaneGeometry;
  public readonly material: THREE.ShaderMaterial;
  public readonly heights: Float32Array;
  public readonly splatData: Uint8Array; // RGBA: R=lush grass, G=sunlit meadow, B=cobble path, A=cliff rock
  public readonly splatTexture: THREE.DataTexture;

  private readonly vertsPerSide = GRID_RES + 1;

  constructor(
    scene: THREE.Scene,
    shared: SharedUniforms,
    textures: TerrainTextures
  ) {
    for (const tex of [textures.grassAlbedo, textures.cliffAlbedo, textures.cobbleAlbedo]) {
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = 8;
    }
    textures.cliffNormal.wrapS = THREE.RepeatWrapping;
    textures.cliffNormal.wrapT = THREE.RepeatWrapping;
    textures.cliffNormal.anisotropy = 8;

    this.heights = new Float32Array(this.vertsPerSide * this.vertsPerSide);
    this.splatData = new Uint8Array(this.vertsPerSide * this.vertsPerSide * 4);

    this.geometry = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, GRID_RES, GRID_RES);
    this.geometry.rotateX(-Math.PI / 2);

    this.generateInitialLandscape();

    this.splatTexture = new THREE.DataTexture(
      this.splatData,
      this.vertsPerSide,
      this.vertsPerSide,
      THREE.RGBAFormat
    );
    this.splatTexture.magFilter = THREE.LinearFilter;
    this.splatTexture.minFilter = THREE.LinearFilter;
    this.splatTexture.wrapS = THREE.ClampToEdgeWrapping;
    this.splatTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.splatTexture.needsUpdate = true;

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        ...createGenshinUniformRefs(shared),
        uSplatMap: { value: this.splatTexture },
        uGrassMap: { value: textures.grassAlbedo },
        uCliffMap: { value: textures.cliffAlbedo },
        uCliffNormal: { value: textures.cliffNormal },
        uCobbleMap: { value: textures.cobbleAlbedo },
        uWorldSize: { value: WORLD_SIZE },
        uWaterLevel: { value: WATER_LEVEL },
      },
      vertexShader: /* glsl */ `
        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying vec2 vUv;

        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vWorldNormal = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        ${GENSHIN_SHARED_UNIFORMS_GLSL}
        uniform sampler2D uSplatMap;
        uniform sampler2D uGrassMap;
        uniform sampler2D uCliffMap;
        uniform sampler2D uCliffNormal;
        uniform sampler2D uCobbleMap;
        uniform float uWorldSize;
        uniform float uWaterLevel;

        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying vec2 vUv;

        ${GENSHIN_LIGHTING_FUNCS_GLSL}
        ${GENSHIN_FOG_FUNCS_GLSL}

        float hash21(vec2 p) {
          p = fract(p * vec2(123.34, 456.21));
          p += dot(p, p + 45.32);
          return fract(p.x * p.y);
        }

        float vnoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
            mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
            f.y
          );
        }

        void main() {
          vec3 N = normalize(vWorldNormal);
          vec3 V = normalize(cameraPosition - vWorldPos);

          vec2 splatUv = vec2(vUv.x, 1.0 - vUv.y);
          vec4 splat = texture2D(uSplatMap, splatUv);

          // Multi-scale painterly macro variation breaks up any repetition across huge meadows
          float macro1 = vnoise(vWorldPos.xz * 0.038);
          float macro2 = vnoise(vWorldPos.xz * 0.11 + vec2(17.3, -9.1));
          float macro = macro1 * 0.68 + macro2 * 0.32;

          // 1. Hand-painted gouache meadow grass (dual-scale UV blend eliminates tiling!)
          vec3 gNear = texture2D(uGrassMap, vWorldPos.xz * 0.095).rgb;
          vec3 gFar  = texture2D(uGrassMap, vWorldPos.xz * 0.028 + vec2(0.37, 0.61)).rgb;
          vec3 grassTex = mix(gNear, gFar, 0.42);
          vec3 emeraldGrass = grassTex * mix(vec3(0.84, 0.98, 0.80), vec3(1.12, 1.10, 0.84), macro);

          // 2. Warm sunlit chartreuse-gold highland meadow
          vec3 sunlitGrass = grassTex * mix(vec3(1.08, 1.12, 0.78), vec3(1.26, 1.22, 0.86), macro);

          // 3. Hand-hewn ancient cobblestone & warm sunlit dirt trail
          vec3 cobbleTex = texture2D(uCobbleMap, vWorldPos.xz * 0.14).rgb;
          vec3 pathCol = cobbleTex * mix(vec3(0.95, 0.92, 0.86), vec3(1.10, 1.05, 0.95), macro2);

          // 4. Triplanar stratified cliff rock + tangent-normal perturbation for crisp chiseled ledges
          vec3 triW = pow(abs(N), vec3(4.0));
          triW /= max(0.001, triW.x + triW.y + triW.z);
          vec2 uvX = vWorldPos.zy * 0.068;
          vec2 uvY = vWorldPos.xz * 0.068;
          vec2 uvZ = vWorldPos.xy * 0.068;

          vec3 cliffTex = texture2D(uCliffMap, uvX).rgb * triW.x
                        + texture2D(uCliffMap, uvY).rgb * triW.y
                        + texture2D(uCliffMap, uvZ).rgb * triW.z;

          vec3 cnX = texture2D(uCliffNormal, uvX).xyz * 2.0 - 1.0;
          vec3 cnZ = texture2D(uCliffNormal, uvZ).xyz * 2.0 - 1.0;
          vec3 worldCliffN = normalize(N + vec3(cnZ.x * triW.z, (cnX.y * triW.x + cnZ.y * triW.z) * 0.85, cnX.x * triW.x) * 0.58);

          // Slope-driven automatic cliff exposure with crisp anime moss transition lip
          float slopeRock = smoothstep(0.60, 0.80, 1.0 - N.y);
          float wSum = max(0.001, splat.r + splat.g + splat.b + splat.a);
          vec4 w = splat / wSum;

          vec3 albedo = emeraldGrass * w.r + sunlitGrass * w.g + pathCol * w.b + cliffTex * w.a;
          float rockMask = clamp(max(slopeRock * 1.12, w.a), 0.0, 1.0);
          albedo = mix(albedo, cliffTex * vec3(0.96, 0.98, 1.02), rockMask);
          vec3 shadingN = normalize(mix(N, worldCliffN, rockMask));

          // Warm pebble/sandy turquoise riverbanks right along the shoreline
          float shoreBand = 1.0 - smoothstep(uWaterLevel - 0.5, uWaterLevel + 1.4, vWorldPos.y);
          vec3 bankCol = mix(vec3(0.56, 0.66, 0.56), vec3(0.76, 0.72, 0.58), macro2);
          albedo = mix(albedo, bankCol, shoreBand * 0.72);

          // Distant alpine snow-mist tint on tallest peaks (> 27m)
          float peakTint = smoothstep(26.0, 44.0, vWorldPos.y) * smoothstep(0.45, 0.85, N.y);
          albedo = mix(albedo, vec3(0.72, 0.81, 0.88), peakTint * 0.50);

          // Real 9-tap soft directional cast shadow from trees, cliffs, & ancient archway!
          float shadowFactor = sampleGenshinShadow(vWorldPos, shadingN);

          // Subtle crevice AO along steep cliff bases and river cuts
          float terrainAo = mix(0.84, 1.0, smoothstep(-2.5, 4.0, vWorldPos.y));

          vec3 lit = applyGenshinLighting(
            albedo,
            shadingN,
            V,
            shadowFactor,
            terrainAo,
            rockMask * 0.14,
            0.22 + rockMask * 0.12
          );

          vec3 finalCol = applyGenshinFog(lit, vWorldPos, cameraPosition, uSunDir);
          gl_FragColor = vec4(finalCol, 1.0);
        }
      `,
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.receiveShadow = true;
    this.mesh.castShadow = true; // Steep hills & cliffs cast real shadows into the valley!
    this.mesh.name = 'OrbisTerrain';
    scene.add(this.mesh);
  }

  /** River centerline X coordinate for a given world Z (winds gracefully across the valley). */
  public static getRiverCenterX(z: number): number {
    return 18.0 + Math.sin(z * 0.036 + 0.5) * 14.0 + Math.cos(z * 0.017) * 6.0;
  }

  /** River half-width at a given world Z. */
  public static getRiverHalfWidth(z: number): number {
    return 11.2 + Math.sin(z * 0.05) * 2.4 + smoothstep(-20, 65, z) * 4.5;
  }

  /**
   * Sculpt the Sunlit Highlands & Turquoise Valley matching `concept_sunlit_highlands.jpg`:
   * - Elevated Southwest foreground ridge (`-22, 26`) holding the Ancient Rune Archway
   * - Clear descending sunlit meadow slope opening directly onto the winding Turquoise River!
   * - Dramatic Eastern Terraced Waterfall Cliffs (`x ≈ 38..68`)
   * - Layered jagged alpine mountain silhouettes across the North/Northeast horizon
   */
  private generateInitialLandscape(): void {
    const pos = this.geometry.attributes.position as THREE.BufferAttribute;

    for (let iz = 0; iz < this.vertsPerSide; iz++) {
      const wz = (iz / GRID_RES - 0.5) * WORLD_SIZE;
      const riverX = TerrainSystem.getRiverCenterX(wz);
      const riverW = TerrainSystem.getRiverHalfWidth(wz);

      for (let ix = 0; ix < this.vertsPerSide; ix++) {
        const wx = (ix / GRID_RES - 0.5) * WORLD_SIZE;
        const idx = iz * this.vertsPerSide + ix;

        // Gentle rolling emerald highland base
        const rolling = (fbm2D((wx + 120) * 0.012, (wz + 120) * 0.012, 5) - 0.42) * 13.5;
        const microHills = (fbm2D((wx - 40) * 0.042, (wz + 60) * 0.042, 3) - 0.5) * 2.4;
        let h = 3.8 + rolling + microHills;

        // Foreground Sunlit Ridge (Southwest overlook where the Ancient Rune Archway stands)
        const archDist = Math.hypot(wx - -22, wz - 26);
        const ridgeLift = (1.0 - smoothstep(10, 42, archDist)) * 8.2;
        h += ridgeLift;
        // Gently terraced flat plateau directly around the archway ruins
        const archFlat = 1.0 - smoothstep(5.5, 13.0, archDist);
        h = lerp(h, 11.2, archFlat * 0.88);

        // Open sightline amphitheater sloping smoothly from the archway ridge down to the turquoise river
        const vistaBowl = Math.exp(-(((wx - -2) ** 2) / 520 + ((wz - 12) ** 2) / 480));
        h = lerp(h, 2.4, vistaBowl * 0.65);

        // Eastern Terraced Waterfall Cliffs (concept art right-hand terraced rock ledges!)
        const eastCliff = smoothstep(32, 52, wx) * (1.0 - smoothstep(58, 102, Math.abs(wz + 6)));
        const cliffTerrace = Math.floor(eastCliff * 3.0) / 3.0;
        const cliffBlend = lerp(eastCliff, cliffTerrace, 0.42);
        h += cliffBlend * 19.5;

        // Multi-layer Jagged Alpine Mountain Range across the North / Northeast horizon
        const northDist = smoothstep(-26, -98, wz);
        const ridgePeaks = ridgedFbm2D((wx + 30) * 0.023, (wz - 20) * 0.023, 5);
        // Iconic central-right jagged hero peak (mirrors concept art's soaring azure peak!)
        const heroPeak = Math.exp(-(((wx - 24) ** 2) / 760 + ((wz + 84) ** 2) / 680)) * 41.0;
        const twinPeak = Math.exp(-(((wx - 5) ** 2) / 620 + ((wz + 76) ** 2) / 560)) * 27.0;
        const westRange = Math.exp(-(((wx + 52) ** 2) / 1400 + ((wz + 80) ** 2) / 860)) * 26.0;
        h += northDist * (13.0 + ridgePeaks * 24.0) + heroPeak + twinPeak + westRange;

        // Carve the winding Turquoise River Gorge
        const distToRiver = Math.abs(wx - riverX);
        const riverCarve = 1.0 - smoothstep(riverW * 0.52, riverW * 1.85, distToRiver);
        h = lerp(h, -3.6, riverCarve);

        this.heights[idx] = h;
        pos.setY(idx, h);

        // Compute initial 4-channel splatmap weights
        let r = 0.60; // lush emerald grass
        let g = 0.40; // warm sunlit meadow grass
        let b = 0.0;  // cobblestone / dirt path
        let a = 0.0;  // cliff rock

        const sunMeadow = smoothstep(4.0, 12.0, h) * fbm2D(wx * 0.032 + 9, wz * 0.032 + 9, 3);
        g = clamp(0.24 + sunMeadow * 0.85, 0, 1);
        r = clamp(1.0 - g * 0.72, 0.12, 1);

        // Cobblestone trail winding from foreground ridge through Rune Archway down to valley bridge
        const p1 = this.distToSegment(wx, wz, -36, 38, -22, 26);
        const p2 = this.distToSegment(wx, wz, -22, 26, -6, 14);
        const p3 = this.distToSegment(wx, wz, -6, 14, 10, 4);
        const minPath = Math.min(p1, p2, p3);
        b = 1.0 - smoothstep(1.9, 4.2, minPath);

        if (h > 19.0) {
          a = smoothstep(19.0, 29.0, h);
        }

        const total = r + g + b + a || 1;
        this.splatData[idx * 4 + 0] = Math.round((r / total) * 255);
        this.splatData[idx * 4 + 1] = Math.round((g / total) * 255);
        this.splatData[idx * 4 + 2] = Math.round((b / total) * 255);
        this.splatData[idx * 4 + 3] = Math.round((a / total) * 255);
      }
    }

    pos.needsUpdate = true;
    this.geometry.computeVertexNormals();
  }

  private distToSegment(px: number, pz: number, x1: number, z1: number, x2: number, z2: number): number {
    const dx = x2 - x1;
    const dz = z2 - z1;
    const lenSq = dx * dx + dz * dz;
    if (lenSq < 1e-6) return Math.hypot(px - x1, pz - z1);
    const t = clamp(((px - x1) * dx + (pz - z1) * dz) / lenSq, 0, 1);
    return Math.hypot(px - (x1 + t * dx), pz - (z1 + t * dz));
  }

  /** Bilinear height query at any world (x, z). */
  public getHeightAt(wx: number, wz: number): number {
    const u = clamp((wx / WORLD_SIZE + 0.5) * GRID_RES, 0, GRID_RES - 0.001);
    const v = clamp((wz / WORLD_SIZE + 0.5) * GRID_RES, 0, GRID_RES - 0.001);
    const ix = Math.floor(u);
    const iz = Math.floor(v);
    const fx = u - ix;
    const fz = v - iz;

    const i00 = iz * this.vertsPerSide + ix;
    const i10 = i00 + 1;
    const i01 = i00 + this.vertsPerSide;
    const i11 = i01 + 1;

    const h0 = lerp(this.heights[i00], this.heights[i10], fx);
    const h1 = lerp(this.heights[i01], this.heights[i11], fx);
    return lerp(h0, h1, fz);
  }

  /** Approximate surface normal at world (x, z). */
  public getNormalAt(wx: number, wz: number): THREE.Vector3 {
    const e = 0.75;
    const hL = this.getHeightAt(wx - e, wz);
    const hR = this.getHeightAt(wx + e, wz);
    const hD = this.getHeightAt(wx, wz - e);
    const hU = this.getHeightAt(wx, wz + e);
    return new THREE.Vector3(hL - hR, 2 * e, hD - hU).normalize();
  }

  /** Sample the approximate ground grass color for seamless grass-root blending. */
  public getGroundColorAt(wx: number, wz: number): THREE.Color {
    const u = clamp(Math.round((wx / WORLD_SIZE + 0.5) * GRID_RES), 0, GRID_RES);
    const v = clamp(Math.round((wz / WORLD_SIZE + 0.5) * GRID_RES), 0, GRID_RES);
    const idx = (v * this.vertsPerSide + u) * 4;
    const r = this.splatData[idx] / 255;
    const g = this.splatData[idx + 1] / 255;
    const b = this.splatData[idx + 2] / 255;
    const macro = fbm2D(wx * 0.038, wz * 0.038, 2);

    const cR = new THREE.Color().setRGB(
      lerp(0.28, 0.44, macro),
      lerp(0.56, 0.70, macro),
      lerp(0.24, 0.28, macro)
    );
    const cG = new THREE.Color().setRGB(
      lerp(0.48, 0.65, macro),
      lerp(0.71, 0.80, macro),
      lerp(0.26, 0.33, macro)
    );
    const cB = new THREE.Color(0.70, 0.65, 0.52);

    const sum = Math.max(0.01, r + g + b);
    return new THREE.Color(
      (cR.r * r + cG.r * g + cB.r * b) / sum,
      (cR.g * r + cG.g * g + cB.g * b) / sum,
      (cR.b * r + cG.b * g + cB.b * b) / sum
    );
  }

  /** Return path weight (0..1) so foliage avoids growing densely through stone paths. */
  public getPathWeightAt(wx: number, wz: number): number {
    const u = clamp(Math.round((wx / WORLD_SIZE + 0.5) * GRID_RES), 0, GRID_RES);
    const v = clamp(Math.round((wz / WORLD_SIZE + 0.5) * GRID_RES), 0, GRID_RES);
    return this.splatData[(v * this.vertsPerSide + u) * 4 + 2] / 255;
  }

  /** Real-time brush sculpting (raise, lower, or smooth terrain heightmap). */
  public sculpt(
    wx: number,
    wz: number,
    radius: number,
    strength: number,
    mode: 'raise' | 'lower' | 'smooth'
  ): void {
    const pos = this.geometry.attributes.position as THREE.BufferAttribute;
    const cellSize = WORLD_SIZE / GRID_RES;
    const rCells = Math.ceil(radius / cellSize) + 1;
    const cx = Math.round((wx / WORLD_SIZE + 0.5) * GRID_RES);
    const cz = Math.round((wz / WORLD_SIZE + 0.5) * GRID_RES);

    const minX = Math.max(1, cx - rCells);
    const maxX = Math.min(GRID_RES - 1, cx + rCells);
    const minZ = Math.max(1, cz - rCells);
    const maxZ = Math.min(GRID_RES - 1, cz + rCells);

    const tempHeights = mode === 'smooth' ? new Float32Array(this.heights) : null;

    for (let iz = minZ; iz <= maxZ; iz++) {
      const vz = (iz / GRID_RES - 0.5) * WORLD_SIZE;
      for (let ix = minX; ix <= maxX; ix++) {
        const vx = (ix / GRID_RES - 0.5) * WORLD_SIZE;
        const d = Math.hypot(vx - wx, vz - wz);
        if (d > radius) continue;

        const falloff = Math.pow(1.0 - d / radius, 2.0);
        const idx = iz * this.vertsPerSide + ix;

        if (mode === 'raise') {
          this.heights[idx] = clamp(this.heights[idx] + strength * falloff * 0.45, -8, 52);
        } else if (mode === 'lower') {
          this.heights[idx] = clamp(this.heights[idx] - strength * falloff * 0.45, -8, 52);
        } else if (mode === 'smooth' && tempHeights) {
          const avg =
            (tempHeights[idx - 1] +
              tempHeights[idx + 1] +
              tempHeights[idx - this.vertsPerSide] +
              tempHeights[idx + this.vertsPerSide]) *
            0.25;
          this.heights[idx] = lerp(this.heights[idx], avg, clamp(falloff * strength * 0.35, 0, 0.8));
        }

        pos.setY(idx, this.heights[idx]);
      }
    }

    pos.needsUpdate = true;
    this.geometry.computeVertexNormals();
  }

  /** Real-time splatmap painting (0=Emerald Grass, 1=Sunlit Meadow, 2=Cobble Path, 3=Cliff Stone). */
  public paintSplat(wx: number, wz: number, radius: number, strength: number, channel: 0 | 1 | 2 | 3): void {
    const cellSize = WORLD_SIZE / GRID_RES;
    const rCells = Math.ceil(radius / cellSize) + 1;
    const cx = Math.round((wx / WORLD_SIZE + 0.5) * GRID_RES);
    const cz = Math.round((wz / WORLD_SIZE + 0.5) * GRID_RES);

    const minX = Math.max(0, cx - rCells);
    const maxX = Math.min(GRID_RES, cx + rCells);
    const minZ = Math.max(0, cz - rCells);
    const maxZ = Math.min(GRID_RES, cz + rCells);

    for (let iz = minZ; iz <= maxZ; iz++) {
      const vz = (iz / GRID_RES - 0.5) * WORLD_SIZE;
      for (let ix = minX; ix <= maxX; ix++) {
        const vx = (ix / GRID_RES - 0.5) * WORLD_SIZE;
        const d = Math.hypot(vx - wx, vz - wz);
        if (d > radius) continue;

        const falloff = Math.pow(1.0 - d / radius, 1.6) * clamp(strength * 0.3, 0.05, 0.9);
        const base = (iz * this.vertsPerSide + ix) * 4;

        const cur = [
          this.splatData[base] / 255,
          this.splatData[base + 1] / 255,
          this.splatData[base + 2] / 255,
          this.splatData[base + 3] / 255,
        ];
        for (let c = 0; c < 4; c++) {
          cur[c] = lerp(cur[c], c === channel ? 1.0 : 0.0, falloff);
        }
        const sum = cur[0] + cur[1] + cur[2] + cur[3] || 1;
        for (let c = 0; c < 4; c++) {
          this.splatData[base + c] = Math.round((cur[c] / sum) * 255);
        }
      }
    }

    this.splatTexture.needsUpdate = true;
  }

  public serializeHeights(): number[] {
    return Array.from(this.heights, (v) => Math.round(v * 100) / 100);
  }

  public deserializeHeights(arr: number[]): void {
    if (arr.length !== this.heights.length) return;
    const pos = this.geometry.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < arr.length; i++) {
      this.heights[i] = arr[i];
      pos.setY(i, arr[i]);
    }
    pos.needsUpdate = true;
    this.geometry.computeVertexNormals();
  }
}
