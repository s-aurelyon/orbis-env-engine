import * as THREE from 'three';
import { mulberry32 } from './noise';
import type { SharedUniforms } from './Atmosphere';
import { TerrainSystem, WATER_LEVEL } from './TerrainSystem';

export type TreeSpecies = 'emerald' | 'autumn' | 'pine' | 'blossom';

export interface PlacedTree {
  x: number;
  z: number;
  species: TreeSpecies;
  scale: number;
  rotY: number;
}

const SPECIES_ATLAS: Record<TreeSpecies, [number, number]> = {
  emerald: [0, 0], // Top-left in 2x2 atlas
  autumn: [1, 0],  // Top-right
  pine: [0, 1],    // Bottom-left
  blossom: [1, 1], // Bottom-right
};

const MAX_CANOPY_CARDS = 6000;

/**
 * Volumetric Stylized Tree Engine.
 * Builds sculpted wooden trunks & branches and populates puffy Ghibli/Genshin canopies
 * using `tree_canopy_cards_rgba.png` with SPHERICAL NORMAL TRANSFER + camera-facing billboard tilt,
 * so overlapping foliage cards shade as one cohesive painted volume.
 */
export class StylizedTreeSystem {
  public readonly trunkGroup: THREE.Group;
  public readonly canopyMesh: THREE.InstancedMesh;
  public readonly canopyMaterial: THREE.ShaderMaterial;
  public readonly trees: PlacedTree[] = [];

  private readonly barkMaterial: THREE.ShaderMaterial;
  private cardCount = 0;

  // Per-instance attributes for canopy cards
  private cardCenters = new Float32Array(MAX_CANOPY_CARDS * 3);
  private cardSphereNormals = new Float32Array(MAX_CANOPY_CARDS * 3); // Transferred spherical normal!
  private cardAtlasCell = new Float32Array(MAX_CANOPY_CARDS * 2);
  private cardParams = new Float32Array(MAX_CANOPY_CARDS * 4); // size, rollAngle, windPhase, lobeY

  private readonly dummy = new THREE.Object3D();

  constructor(
    scene: THREE.Scene,
    private terrain: TerrainSystem,
    shared: SharedUniforms,
    canopyAtlas: THREE.Texture,
    barkTexture: THREE.Texture
  ) {
    canopyAtlas.colorSpace = THREE.SRGBColorSpace;
    canopyAtlas.minFilter = THREE.LinearMipmapLinearFilter;
    canopyAtlas.magFilter = THREE.LinearFilter;

    barkTexture.colorSpace = THREE.SRGBColorSpace;
    barkTexture.wrapS = THREE.RepeatWrapping;
    barkTexture.wrapT = THREE.RepeatWrapping;

    this.trunkGroup = new THREE.Group();
    this.trunkGroup.name = 'StylizedTreeTrunks';
    scene.add(this.trunkGroup);

    // Cel-shaded stylized bark material
    this.barkMaterial = new THREE.ShaderMaterial({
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
          vec3 albedo = texture2D(uMap, vUv * vec2(1.5, 3.0)).rgb;

          float hl = dot(N, L) * 0.5 + 0.5;
          float lit = smoothstep(0.45 - uCelSoftness, 0.45 + uCelSoftness, hl);
          vec3 col = mix(albedo * mix(vec3(0.45), uShadowTint, 0.6), albedo * mix(vec3(1.0), uSunColor, 0.35), lit);

          float dist = length(cameraPosition - vWorldPos);
          float heightAtten = exp(-max(0.0, vWorldPos.y + 4.0) * 0.018);
          float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.55) * (0.72 + 0.45 * heightAtten));
          col = mix(col, uFogColor, clamp(fogFactor, 0.0, 0.92));

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    // Canopy Card Billboard Geometry with Spherical Normal Transfer Shader
    const cardGeo = new THREE.PlaneGeometry(1, 1);
    cardGeo.setAttribute('aCenter', new THREE.InstancedBufferAttribute(this.cardCenters, 3));
    cardGeo.setAttribute('aSphereNormal', new THREE.InstancedBufferAttribute(this.cardSphereNormals, 3));
    cardGeo.setAttribute('aAtlasCell', new THREE.InstancedBufferAttribute(this.cardAtlasCell, 2));
    cardGeo.setAttribute('aParams', new THREE.InstancedBufferAttribute(this.cardParams, 4));

    this.canopyMaterial = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: {
        uMap: { value: canopyAtlas },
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
        attribute vec3 aCenter;
        attribute vec3 aSphereNormal;
        attribute vec2 aAtlasCell;
        attribute vec4 aParams; // x: size, y: roll, z: windPhase, w: heightBias

        uniform float uTime;
        uniform float uWindStrength;

        varying vec2 vAtlasUv;
        varying vec3 vSphereNormal;
        varying vec3 vWorldPos;
        varying vec2 vLocalUv;
        varying float vHeightBias;

        void main() {
          vLocalUv = uv;
          vHeightBias = aParams.w;

          // Map into 2x2 canopy card atlas with padding
          float pad = 0.012;
          vec2 luv = mix(vec2(pad), vec2(1.0 - pad), uv);
          float uBase = aAtlasCell.x * 0.5;
          float vBase = (1.0 - aAtlasCell.y) * 0.5;
          vAtlasUv = vec2(uBase + luv.x * 0.5, vBase + luv.y * 0.5);

          // Organic canopy wind sway + gentle per-card flutter
          float sway = sin(uTime * 1.45 + aCenter.x * 0.14 + aCenter.z * 0.11 + aParams.z * 6.28) * 0.24 * uWindStrength;
          float bob = cos(uTime * 2.1 + aParams.z * 12.0) * 0.08 * uWindStrength;
          vec3 center = aCenter + vec3(sway, bob, sway * 0.45);

          // Camera-facing billboard vectors with subtle card roll for painterly silhouettes
          vec3 camRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
          vec3 camUp    = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
          vec3 camFwd   = normalize(cameraPosition - center);

          float roll = aParams.y + sin(uTime * 1.9 + aParams.z * 8.0) * 0.055 * uWindStrength;
          float cr = cos(roll);
          float sr = sin(roll);
          vec2 localCorner = position.xy * aParams.x;
          vec2 rotCorner = vec2(
            localCorner.x * cr - localCorner.y * sr,
            localCorner.x * sr + localCorner.y * cr
          );

          // Push card slightly toward camera along its spherical normal for clean depth layering
          vec3 wp = center
            + camRight * rotCorner.x
            + camUp * rotCorner.y
            + camFwd * (aParams.x * 0.12);

          vWorldPos = wp;
          // Blend transferred spherical normal with slight corner curvature for ultra-soft anime shading
          vSphereNormal = normalize(aSphereNormal + (camRight * position.x + camUp * position.y) * 0.35);

          gl_Position = projectionMatrix * viewMatrix * vec4(wp, 1.0);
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

        varying vec2 vAtlasUv;
        varying vec3 vSphereNormal;
        varying vec3 vWorldPos;
        varying vec2 vLocalUv;
        varying float vHeightBias;

        void main() {
          vec4 tex = texture2D(uMap, vAtlasUv);
          if (tex.a < 0.42) discard;

          vec3 N = normalize(vSphereNormal);
          vec3 L = normalize(uSunDir);
          vec3 V = normalize(cameraPosition - vWorldPos);

          // Spherical normal cel-shading: whole tree shades like one painterly Ghibli/Genshin cloud!
          float hl = dot(N, L) * 0.5 + 0.5;
          // Slight vertical crown bias so upper canopy puffs always catch warm sunlight
          float shaped = clamp(hl * 0.82 + vHeightBias * 0.24, 0.0, 1.0);

          float band1 = smoothstep(0.42 - uCelSoftness, 0.42 + uCelSoftness, shaped);
          float band2 = smoothstep(0.70 - uCelSoftness, 0.70 + uCelSoftness, shaped);

          vec3 shadowCol = tex.rgb * mix(vec3(0.48), uShadowTint * 1.15, 0.62);
          vec3 midCol = tex.rgb * mix(vec3(0.96), uSunColor, 0.20);
          vec3 crownLit = tex.rgb * mix(vec3(1.10), uSunColor * 1.20, 0.42);

          vec3 col = mix(shadowCol, midCol, band1);
          col = mix(col, crownLit, band2 * 0.62);

          // Translucent sunlit Fresnel rim on outer canopy puffs
          float rim = pow(1.0 - max(dot(N, V), 0.0), 2.8) * band1;
          float backlit = pow(max(dot(-V, L), 0.0), 3.0) * 0.25;
          col += uSunColor * (rim * 0.24 + backlit * 0.22);

          // Aerial perspective fog matching terrain
          float dist = length(cameraPosition - vWorldPos);
          float heightAtten = exp(-max(0.0, vWorldPos.y + 4.0) * 0.018);
          float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.55) * (0.72 + 0.45 * heightAtten));
          col = mix(col, uFogColor, clamp(fogFactor, 0.0, 0.92));

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    this.canopyMesh = new THREE.InstancedMesh(cardGeo, this.canopyMaterial, MAX_CANOPY_CARDS);
    this.canopyMesh.frustumCulled = false;
    this.canopyMesh.name = 'StylizedTreeCanopies';
    scene.add(this.canopyMesh);

    this.populateInitialForest();
  }

  private populateInitialForest(): void {
    // Hero framing trees matching our Sunlit Highlands & Rune Archway concept art!
    const heroTrees: PlacedTree[] = [
      // Iconic grand emerald oak framing the far left of the Rune Archway (matching concept art)
      { x: -39, z: 22, species: 'emerald', scale: 1.45, rotY: 0.4 },
      // Midground sunlit oak down the slope overlooking the turquoise valley
      { x: -7, z: 16, species: 'emerald', scale: 1.08, rotY: 1.8 },
      // Foreground far-right framing emerald oak
      { x: 14, z: 36, species: 'emerald', scale: 1.22, rotY: 2.5 },
      // Sacred Blossom shrine tree on the left hillside overlooking the river (clear of camera!)
      { x: -33, z: 4, species: 'blossom', scale: 1.18, rotY: 0.9 },
      // Warm Golden Autumn accents across the valley & eastern terrace
      { x: -12, z: -8, species: 'autumn', scale: 1.22, rotY: 1.2 },
      { x: 43, z: 14, species: 'autumn', scale: 1.18, rotY: 3.1 },
      { x: -46, z: 4, species: 'emerald', scale: 1.24, rotY: 0.7 },
      { x: -36, z: -18, species: 'pine', scale: 1.28, rotY: 2.0 },
      { x: -24, z: -28, species: 'pine', scale: 1.38, rotY: 0.3 },
      { x: 48, z: -10, species: 'pine', scale: 1.34, rotY: 1.5 },
      { x: 38, z: 28, species: 'emerald', scale: 1.15, rotY: 2.9 },
      { x: 4, z: -16, species: 'emerald', scale: 1.12, rotY: 0.2 },
      { x: -2, z: -30, species: 'autumn', scale: 1.20, rotY: 2.1 },
      { x: 54, z: 6, species: 'emerald', scale: 1.15, rotY: 1.1 },
      { x: 48, z: -26, species: 'pine', scale: 1.28, rotY: 0.8 },
      { x: -50, z: 30, species: 'emerald', scale: 1.20, rotY: 2.4 },
    ];

    for (const t of heroTrees) {
      this.spawnTree(t.x, t.z, t.species, t.scale, t.rotY);
    }

    // Scatter additional natural grove trees across the highlands & valley banks
    const rng = mulberry32(7331);
    let added = 0;
    let tries = 0;
    while (added < 38 && tries < 600) {
      tries++;
      const wx = (rng() - 0.5) * 155;
      const wz = (rng() - 0.45) * 145;
      const y = this.terrain.getHeightAt(wx, wz);
      if (y < WATER_LEVEL + 1.2 || y > 23.0) continue;

      const normal = this.terrain.getNormalAt(wx, wz);
      if (normal.y < 0.82) continue;

      // Keep clear of the immediate rune archway courtyard, camera sightline, & cobblestone road
      if (Math.hypot(wx - -22, wz - 26) < 13.0) continue;
      if (Math.hypot(wx - -32, wz - 38) < 12.0) continue;
      if (this.terrain.getPathWeightAt(wx, wz) > 0.28) continue;

      // Avoid crowding existing trees
      if (this.trees.some((t) => Math.hypot(t.x - wx, t.z - wz) < 8.5)) continue;

      let species: TreeSpecies = 'emerald';
      const roll = rng();
      if (y > 12.5 && roll < 0.55) species = 'pine';
      else if (roll < 0.64) species = 'emerald';
      else if (roll < 0.82) species = 'autumn';
      else if (roll < 0.93) species = 'pine';
      else species = 'blossom';

      this.spawnTree(wx, wz, species, 0.82 + rng() * 0.55, rng() * Math.PI * 2);
      added++;
    }
  }

  /** Build a stylized trunk + boughs and emit spherical-normal canopy foliage cards. */
  public spawnTree(
    x: number,
    z: number,
    species: TreeSpecies,
    scale = 1.0,
    rotY = Math.random() * Math.PI * 2
  ): void {
    const y = this.terrain.getHeightAt(x, z);
    if (y < WATER_LEVEL + 0.3) return;

    this.trees.push({ x, z, species, scale, rotY });

    const rng = mulberry32(Math.floor(Math.abs(x * 73856093 ^ z * 19349663)) + this.trees.length * 17);
    const treeRoot = new THREE.Group();
    treeRoot.position.set(x, y - 0.35, z);
    treeRoot.rotation.y = rotY;

    const isPine = species === 'pine';
    const trunkH = (isPine ? 8.8 : 6.4) * scale;
    const baseR = (isPine ? 0.38 : 0.54) * scale;
    const topR = (isPine ? 0.10 : 0.22) * scale;

    // Slightly curved tapered stylized trunk
    const trunkGeo = new THREE.CylinderGeometry(topR, baseR, trunkH, 7, 5);
    const pos = trunkGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const vy = pos.getY(i) + trunkH * 0.5;
      const t = vy / trunkH;
      // Gentle S-curve + root flare at base
      const flare = 1.0 + Math.pow(1.0 - t, 4.0) * 0.45;
      const bendX = Math.sin(t * Math.PI) * 0.38 * scale * (isPine ? 0.25 : 1.0);
      pos.setX(i, pos.getX(i) * flare + bendX);
      pos.setZ(i, pos.getZ(i) * flare);
      pos.setY(i, vy);
    }
    trunkGeo.computeVertexNormals();
    const trunkMesh = new THREE.Mesh(trunkGeo, this.barkMaterial);
    trunkMesh.castShadow = true;
    treeRoot.add(trunkMesh);

    // Build spreading primary boughs & canopy lobe definitions
    const lobes: { center: THREE.Vector3; radius: number; cardCount: number }[] = [];

    if (isPine) {
      // Tiered conifer canopy cones (4 lush layered tiers)
      const tiers = [
        { y: 3.0, r: 2.9, cards: 14 },
        { y: 4.9, r: 2.3, cards: 12 },
        { y: 6.6, r: 1.65, cards: 9 },
        { y: 8.2, r: 1.0, cards: 6 },
      ];
      for (const tier of tiers) {
        lobes.push({
          center: new THREE.Vector3(0, tier.y * scale, 0),
          radius: tier.r * scale,
          cardCount: tier.cards,
        });
      }
    } else {
      // Broadleaf / Autumn / Blossom: 4–5 spreading branches topped with puffy cloud-like lobes
      const branchCount = 4 + Math.floor(rng() * 2);
      // Central crown lobe
      lobes.push({
        center: new THREE.Vector3(0.2 * scale, trunkH * 1.12, 0),
        radius: 2.75 * scale,
        cardCount: 16,
      });

      for (let b = 0; b < branchCount; b++) {
        const ang = (b / branchCount) * Math.PI * 2 + rng() * 0.45;
        const bLen = (2.2 + rng() * 1.2) * scale;
        const bStartH = trunkH * (0.56 + rng() * 0.25);
        const tilt = 0.62 + rng() * 0.34;

        const bGeo = new THREE.CylinderGeometry(topR * 0.48, topR * 0.95, bLen, 5, 1);
        bGeo.translate(0, bLen * 0.5, 0);
        const bMesh = new THREE.Mesh(bGeo, this.barkMaterial);
        bMesh.position.set(0.18 * scale, bStartH, 0);
        bMesh.rotation.z = Math.cos(ang) * tilt;
        bMesh.rotation.x = Math.sin(ang) * tilt;
        treeRoot.add(bMesh);

        // Compute branch tip in local space to place a puffy foliage lobe
        const dir = new THREE.Vector3(
          -Math.sin(bMesh.rotation.z),
          Math.cos(bMesh.rotation.z) * Math.cos(bMesh.rotation.x),
          Math.sin(bMesh.rotation.x)
        ).normalize();
        const tip = bMesh.position.clone().addScaledVector(dir, bLen * 0.95);
        tip.y += 0.55 * scale;

        lobes.push({
          center: tip,
          radius: (1.95 + rng() * 0.75) * scale,
          cardCount: 11,
        });
      }
    }

    this.trunkGroup.add(treeRoot);
    treeRoot.updateMatrixWorld(true);

    // Emit canopy foliage cards for every lobe with SPHERICAL NORMAL TRANSFER!
    const [atlasCol, atlasRow] = SPECIES_ATLAS[species];
    const overallCenter = new THREE.Vector3(x, y + trunkH * 0.85, z);

    for (const lobe of lobes) {
      const worldLobeCenter = lobe.center.clone().applyMatrix4(treeRoot.matrixWorld);

      for (let k = 0; k < lobe.cardCount; k++) {
        if (this.cardCount >= MAX_CANOPY_CARDS) break;
        const idx = this.cardCount++;

        // Distribute cards across a slightly squashed sphere shell around the lobe
        const u = rng();
        const v = rng();
        const theta = u * Math.PI * 2;
        const phi = Math.acos(2 * v - 1);
        const shellR = lobe.radius * (0.38 + 0.62 * Math.pow(rng(), 0.55));

        const ox = Math.sin(phi) * Math.cos(theta) * shellR;
        const oy = Math.cos(phi) * shellR * (isPine ? 0.52 : 0.76);
        const oz = Math.sin(phi) * Math.sin(theta) * shellR;

        const wx = worldLobeCenter.x + ox;
        const wy = worldLobeCenter.y + oy;
        const wz = worldLobeCenter.z + oz;

        // SPHERICAL NORMAL TRANSFER:
        // Blend lobe radial normal + whole-canopy radial normal so the entire tree
        // shades as a soft continuous cel-shaded anime cloud volume!
        const lobeNorm = new THREE.Vector3(ox, oy * 1.25 + 0.35, oz).normalize();
        const treeNorm = new THREE.Vector3(
          wx - overallCenter.x,
          (wy - overallCenter.y) * 1.2 + 0.8,
          wz - overallCenter.z
        ).normalize();
        const finalNorm = lobeNorm.lerp(treeNorm, 0.52).normalize();

        const heightBias = THREE.MathUtils.clamp((wy - (y + trunkH * 0.45)) / (trunkH * 0.95), 0, 1);
        const cardSize = (isPine ? 2.6 : 2.95) * scale * (0.78 + rng() * 0.44);

        this.cardCenters[idx * 3 + 0] = wx;
        this.cardCenters[idx * 3 + 1] = wy;
        this.cardCenters[idx * 3 + 2] = wz;

        this.cardSphereNormals[idx * 3 + 0] = finalNorm.x;
        this.cardSphereNormals[idx * 3 + 1] = finalNorm.y;
        this.cardSphereNormals[idx * 3 + 2] = finalNorm.z;

        this.cardAtlasCell[idx * 2 + 0] = atlasCol;
        this.cardAtlasCell[idx * 2 + 1] = atlasRow;

        this.cardParams[idx * 4 + 0] = cardSize;
        this.cardParams[idx * 4 + 1] = isPine ? (rng() - 0.5) * 0.35 : (rng() - 0.5) * Math.PI * 1.4;
        this.cardParams[idx * 4 + 2] = rng();
        this.cardParams[idx * 4 + 3] = heightBias;

        this.dummy.position.set(wx, wy, wz);
        this.dummy.scale.set(1, 1, 1);
        this.dummy.updateMatrix();
        this.canopyMesh.setMatrixAt(idx, this.dummy.matrix);
      }
    }

    this.flushCanopyBuffers();
  }

  public getCanopyCardCount(): number {
    return this.cardCount;
  }

  public clearAndReload(trees: PlacedTree[]): void {
    while (this.trunkGroup.children.length > 0) {
      this.trunkGroup.remove(this.trunkGroup.children[0]);
    }
    this.trees.length = 0;
    this.cardCount = 0;
    for (const t of trees) {
      this.spawnTree(t.x, t.z, t.species, t.scale, t.rotY);
    }
    this.flushCanopyBuffers();
  }

  private flushCanopyBuffers(): void {
    this.canopyMesh.count = this.cardCount;
    this.canopyMesh.instanceMatrix.needsUpdate = true;
    (this.canopyMesh.geometry.attributes.aCenter as THREE.InstancedBufferAttribute).needsUpdate = true;
    (this.canopyMesh.geometry.attributes.aSphereNormal as THREE.InstancedBufferAttribute).needsUpdate = true;
    (this.canopyMesh.geometry.attributes.aAtlasCell as THREE.InstancedBufferAttribute).needsUpdate = true;
    (this.canopyMesh.geometry.attributes.aParams as THREE.InstancedBufferAttribute).needsUpdate = true;
  }
}
