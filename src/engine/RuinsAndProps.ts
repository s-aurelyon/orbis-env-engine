import * as THREE from 'three';
import { mulberry32 } from './noise';
import type { SharedUniforms } from './Atmosphere';
import { TerrainSystem, WATER_LEVEL } from './TerrainSystem';

/**
 * Builds the hero Ancient Pale-Stone Rune Archway Ruins (matching our concept art),
 * broken mossy columns, cobblestone flagstones, mossy highland boulders,
 * and a stylized wooden footbridge spanning the turquoise river valley.
 */
export class RuinsAndProps {
  public readonly group: THREE.Group;

  constructor(
    scene: THREE.Scene,
    terrain: TerrainSystem,
    shared: SharedUniforms,
    stoneTexture: THREE.Texture,
    barkTexture: THREE.Texture
  ) {
    this.group = new THREE.Group();
    this.group.name = 'AncientRuinsAndProps';

    const stoneMat = this.createCelStoneMaterial(shared, stoneTexture, false);
    const runeStoneMat = this.createCelStoneMaterial(shared, stoneTexture, true);
    const woodMat = this.createCelWoodMaterial(shared, barkTexture);

    // 1. Hero Ancient Rune Archway on the Southwest Sunlit Ridge (-22, 26)
    this.buildRuneArchway(-22, 26, terrain, stoneMat, runeStoneMat);

    // 2. Rustic Timber & Stone Footbridge spanning the Turquoise River near (18, 4)
    this.buildValleyBridge(4, terrain, stoneMat, woodMat);

    // 3. Mossy Highland Boulders scattered naturally around the ruins, cliffs & meadow
    this.scatterMossyBoulders(terrain, stoneMat);

    scene.add(this.group);
  }

  private createCelStoneMaterial(
    shared: SharedUniforms,
    stoneTexture: THREE.Texture,
    glowingRunes: boolean
  ): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      uniforms: {
        uTime: shared.uTime,
        uMap: { value: stoneTexture },
        uSunDir: shared.uSunDir,
        uSunColor: shared.uSunColor,
        uShadowTint: shared.uShadowTint,
        uFogColor: shared.uFogColor,
        uFogDensity: shared.uFogDensity,
        uCelSoftness: shared.uCelSoftness,
        uHasRunes: { value: glowingRunes ? 1.0 : 0.0 },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        varying vec3 vWorldNormal;
        varying vec3 vWorldPos;
        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vWorldNormal = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform sampler2D uMap;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uShadowTint;
        uniform vec3 uFogColor;
        uniform float uFogDensity;
        uniform float uCelSoftness;
        uniform float uHasRunes;

        varying vec2 vUv;
        varying vec3 vWorldNormal;
        varying vec3 vWorldPos;

        void main() {
          vec3 N = normalize(vWorldNormal);
          vec3 L = normalize(uSunDir);
          vec3 V = normalize(cameraPosition - vWorldPos);

          vec3 tex = texture2D(uMap, vUv * 2.0).rgb;
          vec3 stoneBase = mix(vec3(0.68, 0.72, 0.70), vec3(0.86, 0.87, 0.82), tex.r);

          // Lush moss growing on upward-facing stone ledges
          float moss = smoothstep(0.55, 0.85, N.y) * smoothstep(0.35, 0.7, tex.g);
          vec3 albedo = mix(stoneBase, vec3(0.32, 0.62, 0.28), moss * 0.72);

          // Anime 2-band cel shading with cool shadows + warm stone rim
          float hl = dot(N, L) * 0.5 + 0.5;
          float band1 = smoothstep(0.45 - uCelSoftness, 0.45 + uCelSoftness, hl);
          float band2 = smoothstep(0.75 - uCelSoftness, 0.75 + uCelSoftness, hl);

          vec3 shadowCol = albedo * mix(vec3(0.52), uShadowTint * 1.12, 0.64);
          vec3 litCol = albedo * mix(vec3(1.0), uSunColor * 1.1, 0.35);
          vec3 col = mix(shadowCol, litCol, band1);
          col = mix(col, litCol * 1.12, band2 * 0.4);

          float rim = pow(1.0 - max(dot(N, V), 0.0), 3.4) * band1;
          col += uSunColor * rim * 0.18;

          // Delicate pulsing ancient cyan rune carvings along center band of hero archway stones
          if (uHasRunes > 0.5) {
            float centerBand = 1.0 - smoothstep(0.18, 0.28, abs(vUv.x - 0.5));
            float gx = abs(fract(vUv.x * 4.0) - 0.5);
            float gy = abs(fract(vUv.y * 6.0) - 0.5);
            float diamond = 1.0 - smoothstep(0.015, 0.045, abs((gx + gy) - 0.34));
            float bar = (1.0 - smoothstep(0.012, 0.032, abs(vUv.x - 0.5))) * step(0.12, gy);
            float runeMask = clamp((diamond + bar * 0.65) * centerBand, 0.0, 1.0);
            float pulse = 0.65 + 0.35 * sin(uTime * 2.1 + vWorldPos.y * 0.7);
            col = mix(col, vec3(0.32, 0.92, 1.0), runeMask * 0.72 * pulse);
            col += vec3(0.16, 0.75, 0.95) * runeMask * pulse * 0.45;
          }

          float dist = length(cameraPosition - vWorldPos);
          float heightAtten = exp(-max(0.0, vWorldPos.y + 4.0) * 0.018);
          float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.55) * (0.72 + 0.45 * heightAtten));
          col = mix(col, uFogColor, clamp(fogFactor, 0.0, 0.92));

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
  }

  private createCelWoodMaterial(shared: SharedUniforms, barkTexture: THREE.Texture): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      uniforms: {
        uMap: { value: barkTexture },
        uSunDir: shared.uSunDir,
        uSunColor: shared.uSunColor,
        uShadowTint: shared.uShadowTint,
        uFogColor: shared.uFogColor,
        uFogDensity: shared.uFogDensity,
        uCelSoftness: shared.uCelSoftness,
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        varying vec3 vWorldNormal;
        varying vec3 vWorldPos;
        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vWorldNormal = normalize(mat3(modelMatrix) * normal);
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
        uniform float uCelSoftness;
        varying vec2 vUv;
        varying vec3 vWorldNormal;
        varying vec3 vWorldPos;

        void main() {
          vec3 N = normalize(vWorldNormal);
          vec3 L = normalize(uSunDir);
          vec3 albedo = texture2D(uMap, vUv * 2.0).rgb * vec3(1.18, 1.06, 0.92);
          float hl = dot(N, L) * 0.5 + 0.5;
          float band = smoothstep(0.45 - uCelSoftness, 0.45 + uCelSoftness, hl);
          vec3 col = mix(albedo * mix(vec3(0.5), uShadowTint, 0.58), albedo * mix(vec3(1.0), uSunColor, 0.32), band);

          float dist = length(cameraPosition - vWorldPos);
          float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.55) * 0.9);
          col = mix(col, uFogColor, clamp(fogFactor, 0.0, 0.92));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
  }

  private buildRuneArchway(
    x: number,
    z: number,
    terrain: TerrainSystem,
    stoneMat: THREE.ShaderMaterial,
    runeStoneMat: THREE.ShaderMaterial
  ): void {
    const y = terrain.getHeightAt(x, z);
    const archGroup = new THREE.Group();
    archGroup.position.set(x, y - 0.15, z);
    // Orient archway so looking through it frames the turquoise river valley & mountains!
    archGroup.rotation.y = Math.PI * 0.24;

    // Left & Right carved plinths + rune columns
    for (const side of [-1, 1]) {
      const px = side * 2.7;

      const plinth = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.85, 1.7), stoneMat);
      plinth.position.set(px, 0.42, 0);
      plinth.castShadow = true;
      archGroup.add(plinth);

      const pillar = new THREE.Mesh(new THREE.BoxGeometry(1.22, 4.6, 1.22), runeStoneMat);
      pillar.position.set(px, 3.1, 0);
      pillar.castShadow = true;
      archGroup.add(pillar);

      const capital = new THREE.Mesh(new THREE.BoxGeometry(1.62, 0.52, 1.62), stoneMat);
      capital.position.set(px, 5.55, 0);
      archGroup.add(capital);
    }

    // Semicircular segmented stone arch with glowing rune voussoirs
    const segs = 11;
    const archRadius = 2.7;
    for (let i = 0; i < segs; i++) {
      const t = (i + 0.5) / segs;
      const ang = Math.PI * (1.0 - t);
      const vx = Math.cos(ang) * archRadius;
      const vy = 5.65 + Math.sin(ang) * archRadius;
      const isKeystone = i === Math.floor(segs / 2);
      const block = new THREE.Mesh(
        new THREE.BoxGeometry(isKeystone ? 1.35 : 0.95, isKeystone ? 1.55 : 1.15, isKeystone ? 1.55 : 1.28),
        isKeystone || i % 2 === 1 ? runeStoneMat : stoneMat
      );
      block.position.set(vx, vy, 0);
      block.rotation.z = ang - Math.PI * 0.5;
      block.castShadow = true;
      archGroup.add(block);
    }

    // Flanking broken ancient pillars (left leaning pillar + right weathered stub)
    const leftBroken = new THREE.Mesh(new THREE.BoxGeometry(0.95, 3.4, 0.95), stoneMat);
    leftBroken.position.set(-5.2, 1.55, 0.6);
    leftBroken.rotation.z = 0.08;
    leftBroken.rotation.y = 0.25;
    leftBroken.castShadow = true;
    archGroup.add(leftBroken);

    const rightStub = new THREE.Mesh(new THREE.BoxGeometry(0.92, 2.1, 0.92), stoneMat);
    rightStub.position.set(5.1, 0.95, -0.4);
    rightStub.rotation.z = -0.14;
    rightStub.rotation.y = -0.35;
    rightStub.castShadow = true;
    archGroup.add(rightStub);

    // Ancient stepped stone flagstones leading through the archway
    const rng = mulberry32(5511);
    for (let i = 0; i < 16; i++) {
      const fw = 0.85 + rng() * 0.9;
      const fd = 0.65 + rng() * 0.7;
      const slab = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.22, fd), stoneMat);
      slab.position.set((rng() - 0.5) * 3.8, 0.06, (i - 7.5) * 0.72);
      slab.rotation.y = (rng() - 0.5) * 0.25;
      archGroup.add(slab);
    }

    this.group.add(archGroup);
  }

  private buildValleyBridge(
    wz: number,
    terrain: TerrainSystem,
    stoneMat: THREE.ShaderMaterial,
    woodMat: THREE.ShaderMaterial
  ): void {
    const riverX = TerrainSystem.getRiverCenterX(wz);
    const span = TerrainSystem.getRiverHalfWidth(wz) * 2.3;
    const bridgeGroup = new THREE.Group();
    bridgeGroup.position.set(riverX, WATER_LEVEL + 1.3, wz);

    // Arched timber deck planks
    const plankCount = 24;
    for (let i = 0; i < plankCount; i++) {
      const t = i / (plankCount - 1) - 0.5; // -0.5 .. 0.5
      const px = t * span;
      const archY = Math.cos(t * Math.PI) * 1.45;
      const plank = new THREE.Mesh(new THREE.BoxGeometry(span / plankCount * 0.9, 0.22, 3.6), woodMat);
      plank.position.set(px, archY, 0);
      plank.rotation.z = -Math.sin(t * Math.PI) * 0.14;
      bridgeGroup.add(plank);
    }

    // Wooden railing posts & beams
    for (const side of [-1, 1]) {
      for (let i = 0; i <= 6; i++) {
        const t = i / 6 - 0.5;
        const px = t * span;
        const archY = Math.cos(t * Math.PI) * 1.45;
        const post = new THREE.Mesh(new THREE.BoxGeometry(0.24, 1.4, 0.24), woodMat);
        post.position.set(px, archY + 0.65, side * 1.72);
        bridgeGroup.add(post);
      }
      // Stone abutment piers at both riverbanks
      const pier = new THREE.Mesh(new THREE.BoxGeometry(2.4, 3.2, 4.4), stoneMat);
      pier.position.set(side * (span * 0.48), -1.1, 0);
      bridgeGroup.add(pier);
    }

    void terrain;
    this.group.add(bridgeGroup);
  }

  private scatterMossyBoulders(terrain: TerrainSystem, stoneMat: THREE.ShaderMaterial): void {
    const rng = mulberry32(8421);
    const rockGeo = new THREE.DodecahedronGeometry(1.0, 1);

    // Subtle organic vertex perturbation so boulders read as sculpted anime rocks
    const pos = rockGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i);
      const vy = pos.getY(i);
      const vz = pos.getZ(i);
      const n = 0.85 + 0.30 * Math.abs(Math.sin(vx * 3.1 + vy * 2.4 + vz * 1.9));
      pos.setXYZ(i, vx * n, vy * n * 0.72, vz * n);
    }
    rockGeo.computeVertexNormals();

    // Hero boulders framing the Rune Archway + scattered boulders across hills & riverbanks
    const fixedRocks = [
      { x: -16.5, z: 29.0, s: 1.65 },
      { x: -27.5, z: 29.5, s: 1.25 },
      { x: -12.0, z: 22.0, s: 1.15 },
      { x: -29.0, z: 20.0, s: 1.40 },
    ];

    for (const r of fixedRocks) {
      const m = new THREE.Mesh(rockGeo, stoneMat);
      m.position.set(r.x, terrain.getHeightAt(r.x, r.z) - 0.15, r.z);
      m.scale.set(r.s * 1.25, r.s * 0.85, r.s);
      m.rotation.set(rng() * 0.4, rng() * Math.PI * 2, rng() * 0.4);
      this.group.add(m);
    }

    for (let i = 0; i < 65; i++) {
      const wx = (rng() - 0.5) * 165;
      const wz = (rng() - 0.45) * 155;
      const y = terrain.getHeightAt(wx, wz);
      if (y < WATER_LEVEL - 0.5 || y > 26) continue;
      if (terrain.getPathWeightAt(wx, wz) > 0.32) continue;

      const s = 0.65 + rng() * 1.85;
      const m = new THREE.Mesh(rockGeo, stoneMat);
      m.position.set(wx, y - 0.25 * s, wz);
      m.scale.set(s * (0.9 + rng() * 0.6), s * (0.65 + rng() * 0.45), s * (0.9 + rng() * 0.5));
      m.rotation.set(rng() * 0.5, rng() * Math.PI * 2, rng() * 0.5);
      this.group.add(m);
    }
  }
}
