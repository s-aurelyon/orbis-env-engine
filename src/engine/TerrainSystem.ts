import * as THREE from 'three';
import { clamp, fbm2D, lerp, ridgedFbm2D, smoothstep } from './noise';
import type { SharedUniforms } from './Atmosphere';

export const WORLD_SIZE = 220;
export const GRID_RES = 160; // 161 x 161 vertices
export const WATER_LEVEL = 0.0;

/**
 * Editable stylized anime heightmap + 4-layer splatmap terrain system.
 * Features custom cel-shaded ramp lighting, cool sky-tinted shadows,
 * triplanar cliff rock shading, and height-aware aerial perspective fog.
 */
export class TerrainSystem {
  public readonly mesh: THREE.Mesh;
  public readonly geometry: THREE.PlaneGeometry;
  public readonly material: THREE.ShaderMaterial;
  public readonly heights: Float32Array;
  public readonly splatData: Uint8Array; // RGBA: R=lush grass, G=sunlit meadow, B=path, A=cliff rock
  public readonly splatTexture: THREE.DataTexture;

  private readonly vertsPerSide = GRID_RES + 1;

  constructor(
    scene: THREE.Scene,
    shared: SharedUniforms,
    stoneTexture: THREE.Texture
  ) {
    stoneTexture.wrapS = THREE.RepeatWrapping;
    stoneTexture.wrapT = THREE.RepeatWrapping;
    stoneTexture.colorSpace = THREE.SRGBColorSpace;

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
        uTime: shared.uTime,
        uSunDir: shared.uSunDir,
        uSunColor: shared.uSunColor,
        uShadowTint: shared.uShadowTint,
        uFogColor: shared.uFogColor,
        uFogDensity: shared.uFogDensity,
        uCelSoftness: shared.uCelSoftness,
        uSplatMap: { value: this.splatTexture },
        uStoneMap: { value: stoneTexture },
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
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uShadowTint;
        uniform vec3 uFogColor;
        uniform float uFogDensity;
        uniform float uCelSoftness;
        uniform sampler2D uSplatMap;
        uniform sampler2D uStoneMap;
        uniform float uWorldSize;
        uniform float uWaterLevel;

        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying vec2 vUv;

        float hash21(vec2 p) {
          p = fract(p * vec2(123.34, 456.21));
          p += dot(p, p + 45.32);
          return fract(p.x * p.y);
        }

        float vnoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          float a = hash21(i);
          float b = hash21(i + vec2(1.0, 0.0));
          float c = hash21(i + vec2(0.0, 1.0));
          float d = hash21(i + vec2(1.0, 1.0));
          return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
        }

        void main() {
          vec3 N = normalize(vWorldNormal);
          vec3 L = normalize(uSunDir);
          vec3 V = normalize(cameraPosition - vWorldPos);

          // Sample editable splatmap (flip Y for DataTexture alignment with PlaneGeometry)
          vec2 splatUv = vec2(vUv.x, 1.0 - vUv.y);
          vec4 splat = texture2D(uSplatMap, splatUv);

          // Stylized painterly macro-variation so hills never look tiled or flat
          float macro = vnoise(vWorldPos.xz * 0.045);
          float micro = vnoise(vWorldPos.xz * 0.28);

          // 1. Lush emerald meadow grass (matches sunlit_highlands concept)
          vec3 emeraldGrass = mix(vec3(0.24, 0.56, 0.25), vec3(0.42, 0.72, 0.29), macro);
          // 2. Warm sunlit lime-gold highland grass
          vec3 sunlitGrass = mix(vec3(0.46, 0.73, 0.27), vec3(0.66, 0.82, 0.34), macro * 0.7 + micro * 0.3);
          // 3. Warm earthy path / cobblestone trail
          vec3 stoneSample = texture2D(uStoneMap, vWorldPos.xz * 0.09).rgb;
          vec3 pathCol = mix(vec3(0.68, 0.60, 0.45), vec3(0.79, 0.73, 0.58), micro) * (0.85 + 0.25 * stoneSample.r);
          // 4. Triplanar stylized pale-ivory/slate cliff rock
          vec3 triX = texture2D(uStoneMap, vWorldPos.zy * 0.055).rgb;
          vec3 triZ = texture2D(uStoneMap, vWorldPos.xy * 0.055).rgb;
          vec3 triW = abs(N);
          vec3 cliffTex = (triX * triW.x + triZ * triW.z) / max(0.001, triW.x + triW.z);
          vec3 cliffCol = mix(vec3(0.48, 0.54, 0.57), vec3(0.74, 0.77, 0.74), cliffTex.r);

          // Automatic slope-driven cliff reveal + sandy turquoise shoreline near water
          float slopeRock = smoothstep(0.66, 0.85, 1.0 - N.y);
          float wSum = max(0.001, splat.r + splat.g + splat.b + splat.a);
          vec4 w = splat / wSum;

          vec3 albedo = emeraldGrass * w.r + sunlitGrass * w.g + pathCol * w.b + cliffCol * w.a;
          albedo = mix(albedo, cliffCol, clamp(slopeRock * 1.15, 0.0, 1.0));

          // Sandy pebble bank right along the turquoise river edge
          float shoreBand = 1.0 - smoothstep(uWaterLevel - 0.6, uWaterLevel + 1.35, vWorldPos.y);
          vec3 bankCol = mix(vec3(0.55, 0.64, 0.54), vec3(0.74, 0.72, 0.58), micro);
          albedo = mix(albedo, bankCol, shoreBand * 0.78);

          // Subtle snow/mist brightening on distant high mountain peaks
          float peakHighlight = smoothstep(26.0, 44.0, vWorldPos.y);
          albedo = mix(albedo, vec3(0.64, 0.74, 0.79), peakHighlight * 0.55);

          // Stepped anime cel-shading ramp with soft painterly terminator
          float ndl = dot(N, L);
          float halfLambert = ndl * 0.5 + 0.5;
          float band1 = smoothstep(0.44 - uCelSoftness, 0.44 + uCelSoftness, halfLambert);
          float band2 = smoothstep(0.72 - uCelSoftness, 0.72 + uCelSoftness, halfLambert);

          // Cool blue-teal shadow -> lush midtone -> warm golden sunlit top
          vec3 shadowCol = albedo * mix(vec3(0.55), uShadowTint * 1.15, 0.68);
          vec3 midCol = albedo * mix(vec3(0.95), uSunColor, 0.25);
          vec3 litCol = albedo * mix(vec3(1.06), uSunColor * 1.16, 0.45);

          vec3 shaded = mix(shadowCol, midCol, band1);
          shaded = mix(shaded, litCol, band2 * 0.55);

          // Soft Fresnel rim along sunlit hill silhouettes
          float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.4);
          shaded += uSunColor * fresnel * band1 * 0.14;

          // Height-aware aerial perspective fog (luminous blue-cyan distance mist)
          float dist = length(cameraPosition - vWorldPos);
          float heightAtten = exp(-max(0.0, vWorldPos.y + 4.0) * 0.018);
          float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.55) * (0.72 + 0.45 * heightAtten));
          vec3 finalCol = mix(shaded, uFogColor, clamp(fogFactor, 0.0, 0.92));

          gl_FragColor = vec4(finalCol, 1.0);
        }
      `,
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.receiveShadow = true;
    this.mesh.name = 'OrbisTerrain';
    scene.add(this.mesh);
  }

  /** River centerline X coordinate for a given world Z (winds gently through the valley). */
  public static getRiverCenterX(z: number): number {
    return 18.0 + Math.sin(z * 0.036 + 0.5) * 14.0 + Math.cos(z * 0.017) * 6.0;
  }

  /** River half-width at a given world Z. */
  public static getRiverHalfWidth(z: number): number {
    return 10.5 + Math.sin(z * 0.05) * 2.5 + smoothstep(-20, 65, z) * 4.5;
  }

  /** Sculpt the initial Genshin / DragonSword highlands vista matching our concept art. */
  private generateInitialLandscape(): void {
    const pos = this.geometry.attributes.position as THREE.BufferAttribute;

    for (let iz = 0; iz < this.vertsPerSide; iz++) {
      const wz = (iz / GRID_RES - 0.5) * WORLD_SIZE;
      const riverX = TerrainSystem.getRiverCenterX(wz);
      const riverW = TerrainSystem.getRiverHalfWidth(wz);

      for (let ix = 0; ix < this.vertsPerSide; ix++) {
        const wx = (ix / GRID_RES - 0.5) * WORLD_SIZE;
        const idx = iz * this.vertsPerSide + ix;

        // Rolling emerald highland base
        const rolling = (fbm2D((wx + 120) * 0.013, (wz + 120) * 0.013, 5) - 0.35) * 16.0;
        const microHills = (fbm2D((wx - 40) * 0.04, (wz + 60) * 0.04, 3) - 0.5) * 3.0;
        let h = 4.6 + rolling + microHills;

        // Foreground Sunlit Ridge (Southwest plateau where the Ancient Rune Archway sits)
        const archDist = Math.hypot(wx - -22, wz - 26);
        const ridgeLift = (1.0 - smoothstep(10, 44, archDist)) * 6.8;
        h += ridgeLift;
        // Gently level the immediate archway terrace so ruins sit naturally
        const archFlat = 1.0 - smoothstep(5.5, 13.5, archDist);
        h = lerp(h, 10.2, archFlat * 0.85);

        // Eastern Terraced Waterfall Cliffs (concept art right-hand cliffs!)
        const eastCliff = smoothstep(32, 54, wx) * (1.0 - smoothstep(60, 105, Math.abs(wz + 6)));
        const cliffTerrace = Math.floor(eastCliff * 3.0) / 3.0;
        const cliffBlend = lerp(eastCliff, cliffTerrace, 0.35);
        h += cliffBlend * 18.5;

        // Distant Jagged Blue Mountain Range in the North / Northeast backdrop
        const northDist = smoothstep(-28, -96, wz);
        const ridgePeaks = ridgedFbm2D((wx + 30) * 0.022, (wz - 20) * 0.022, 4);
        const heroPeak = Math.exp(-((wx - 20) ** 2 / 900 + (wz + 82) ** 2 / 750)) * 34.0;
        const sidePeak = Math.exp(-((wx + 55) ** 2 / 1400 + (wz + 80) ** 2 / 900)) * 24.0;
        h += northDist * (14.0 + ridgePeaks * 24.0) + heroPeak + sidePeak;

        // Carve the winding Turquoise River Valley
        const distToRiver = Math.abs(wx - riverX);
        const riverCarve = 1.0 - smoothstep(riverW * 0.55, riverW * 1.95, distToRiver);
        h = lerp(h, -3.4, riverCarve);

        this.heights[idx] = h;
        pos.setY(idx, h);

        // Compute initial 4-channel splatmap weights
        let r = 0.65; // lush emerald grass
        let g = 0.35; // warm sunlit meadow grass
        let b = 0.0;  // cobblestone / dirt path
        let a = 0.0;  // cliff rock

        // Sunlit warm-lime patches on upper ridges
        const sunMeadow = smoothstep(5.0, 11.0, h) * fbm2D(wx * 0.03 + 9, wz * 0.03 + 9, 3);
        g = clamp(0.2 + sunMeadow * 0.85, 0, 1);
        r = clamp(1.0 - g * 0.75, 0.1, 1);

        // Cobblestone path passing through the Ancient Rune Archway down toward the valley bridge
        const pathDist1 = this.distToSegment(wx, wz, -36, 38, -22, 26);
        const pathDist2 = this.distToSegment(wx, wz, -22, 26, -6, 12);
        const pathDist3 = this.distToSegment(wx, wz, -6, 12, 8, 4);
        const minPath = Math.min(pathDist1, pathDist2, pathDist3);
        b = 1.0 - smoothstep(1.9, 4.4, minPath);

        // High mountain rock bias
        if (h > 20.0) {
          a = smoothstep(20.0, 30.0, h);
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
    const e = 0.8;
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
    const macro = fbm2D(wx * 0.045, wz * 0.045, 2);

    const cR = new THREE.Color().setRGB(
      lerp(0.24, 0.42, macro),
      lerp(0.56, 0.72, macro),
      lerp(0.25, 0.29, macro)
    );
    const cG = new THREE.Color().setRGB(
      lerp(0.46, 0.66, macro),
      lerp(0.73, 0.82, macro),
      lerp(0.27, 0.34, macro)
    );
    const cB = new THREE.Color(0.72, 0.66, 0.50);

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
