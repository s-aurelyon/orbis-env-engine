import * as THREE from 'three';
import { mulberry32 } from './noise';
import type { SharedUniforms } from './shaders/types';
import {
  GENSHIN_FOG_FUNCS_GLSL,
  GENSHIN_LIGHTING_FUNCS_GLSL,
  GENSHIN_SHARED_UNIFORMS_GLSL,
  createGenshinUniformRefs,
} from './shaders/genshinLighting';
import { buildOrganicTreeGeometry, type TreeSpecies } from './assets/OrganicTreeGenerator';
import { TerrainSystem, WATER_LEVEL } from './TerrainSystem';

export type { TreeSpecies };

export interface PlacedTree {
  x: number;
  z: number;
  species: TreeSpecies;
  scale: number;
  rotY: number;
}

const SPECIES_ATLAS: Record<TreeSpecies, [number, number]> = {
  emerald: [0, 0], // Top-left
  autumn: [1, 0],  // Top-right
  pine: [0, 1],    // Bottom-left
  blossom: [1, 1], // Bottom-right
};

const MAX_CANOPY_CARDS = 8500;

/**
 * Volumetric Genshin Stylized Tree Engine.
 * Combines Catmull-Rom organic multi-level branching trees (`OrganicTreeGenerator`) with
 * GPU-instanced lineless painterly canopy cards using SPHERICAL NORMAL TRANSFER,
 * backlit subsurface leaf translucency, and real alpha-tested shadow map casting so every
 * tree paints dappled cool blue-teal shadows across the meadow!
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
  private cardSphereNormals = new Float32Array(MAX_CANOPY_CARDS * 3);
  private cardAtlasCell = new Float32Array(MAX_CANOPY_CARDS * 2);
  private cardParams = new Float32Array(MAX_CANOPY_CARDS * 4); // size, rollAngle, windPhase, sunWeight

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
    canopyAtlas.anisotropy = 4;

    barkTexture.colorSpace = THREE.SRGBColorSpace;
    barkTexture.wrapS = THREE.RepeatWrapping;
    barkTexture.wrapT = THREE.RepeatWrapping;
    barkTexture.anisotropy = 4;

    this.trunkGroup = new THREE.Group();
    this.trunkGroup.name = 'StylizedTreeTrunks';
    scene.add(this.trunkGroup);

    // Unified Genshin cel-shaded bark shader utilizing baked vertex color (R=moss, G=AO, B=edge)
    this.barkMaterial = new THREE.ShaderMaterial({
      uniforms: {
        ...createGenshinUniformRefs(shared),
        uMap: { value: barkTexture },
      },
      vertexShader: /* glsl */ `
        attribute vec3 color;
        varying vec2 vUv;
        varying vec3 vWorldNormal;
        varying vec3 vWorldPos;
        varying vec3 vColor;
        void main() {
          vUv = uv;
          vColor = color;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vWorldNormal = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        ${GENSHIN_SHARED_UNIFORMS_GLSL}
        uniform sampler2D uMap;

        varying vec2 vUv;
        varying vec3 vWorldNormal;
        varying vec3 vWorldPos;
        varying vec3 vColor;

        ${GENSHIN_LIGHTING_FUNCS_GLSL}
        ${GENSHIN_FOG_FUNCS_GLSL}

        void main() {
          vec3 N = normalize(vWorldNormal);
          vec3 V = normalize(cameraPosition - vWorldPos);
          vec3 barkTex = texture2D(uMap, vUv * vec2(1.2, 0.85)).rgb;

          // Subtle upward moss on root flare & lower branches from vertex color.r
          vec3 mossCol = vec3(0.32, 0.56, 0.25);
          vec3 albedo = mix(barkTex, mossCol, clamp(vColor.r * 0.55, 0.0, 0.6));
          albedo *= (0.94 + vColor.b * 0.14);

          float shadowFactor = sampleGenshinShadow(vWorldPos, N);
          vec3 col = applyGenshinLighting(albedo, N, V, shadowFactor, vColor.g, 0.05, 0.16);
          col = applyGenshinFog(col, vWorldPos, cameraPosition, uSunDir);

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    // Canopy Card Billboard Geometry with Spherical Normal Transfer
    const cardGeo = new THREE.PlaneGeometry(1, 1);
    cardGeo.setAttribute('aCenter', new THREE.InstancedBufferAttribute(this.cardCenters, 3));
    cardGeo.setAttribute('aSphereNormal', new THREE.InstancedBufferAttribute(this.cardSphereNormals, 3));
    cardGeo.setAttribute('aAtlasCell', new THREE.InstancedBufferAttribute(this.cardAtlasCell, 2));
    cardGeo.setAttribute('aParams', new THREE.InstancedBufferAttribute(this.cardParams, 4));

    const canopyVertexChunk = /* glsl */ `
      attribute vec3 aCenter;
      attribute vec3 aSphereNormal;
      attribute vec2 aAtlasCell;
      attribute vec4 aParams; // x: size, y: roll, z: windPhase, w: sunWeight

      uniform float uTime;
      uniform float uWindStrength;
    `;

    this.canopyMaterial = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: {
        ...createGenshinUniformRefs(shared),
        uMap: { value: canopyAtlas },
      },
      vertexShader: /* glsl */ `
        ${canopyVertexChunk}

        varying vec2 vAtlasUv;
        varying vec3 vSphereNormal;
        varying vec3 vWorldPos;
        varying float vSunWeight;
        varying float vCardSeed;

        void main() {
          vSunWeight = aParams.w;
          vCardSeed = aParams.z;

          // 2x2 canopy atlas mapping with safety inset
          float pad = 0.012;
          vec2 luv = mix(vec2(pad), vec2(1.0 - pad), uv);
          float uBase = aAtlasCell.x * 0.5;
          float vBase = (1.0 - aAtlasCell.y) * 0.5;
          vAtlasUv = vec2(uBase + luv.x * 0.5, vBase + luv.y * 0.5);

          // Gentle organic canopy breathing & breeze flutter
          float sway = sin(uTime * 1.35 + aCenter.x * 0.14 + aCenter.z * 0.11 + aParams.z * 6.28) * 0.22 * uWindStrength;
          float bob = cos(uTime * 1.95 + aParams.z * 11.0) * 0.07 * uWindStrength;
          vec3 center = aCenter + vec3(sway, bob, sway * 0.42);

          // Camera-aligned painterly billboard with organic leaf cluster roll
          vec3 camRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
          vec3 camUp    = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
          vec3 camFwd   = normalize(cameraPosition - center);

          float roll = aParams.y + sin(uTime * 1.8 + aParams.z * 8.0) * 0.05 * uWindStrength;
          float cr = cos(roll);
          float sr = sin(roll);
          vec2 localCorner = position.xy * aParams.x;
          vec2 rotCorner = vec2(
            localCorner.x * cr - localCorner.y * sr,
            localCorner.x * sr + localCorner.y * cr
          );

          vec3 wp = center
            + camRight * rotCorner.x
            + camUp * rotCorner.y
            + camFwd * (aParams.x * 0.12);

          vWorldPos = wp;
          // Blend transferred spherical normal with slight corner curvature for soft cloud-like volume
          vSphereNormal = normalize(aSphereNormal + (camRight * position.x + camUp * position.y) * 0.28);

          gl_Position = projectionMatrix * viewMatrix * vec4(wp, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        ${GENSHIN_SHARED_UNIFORMS_GLSL}
        uniform sampler2D uMap;

        varying vec2 vAtlasUv;
        varying vec3 vSphereNormal;
        varying vec3 vWorldPos;
        varying float vSunWeight;
        varying float vCardSeed;

        ${GENSHIN_LIGHTING_FUNCS_GLSL}
        ${GENSHIN_FOG_FUNCS_GLSL}

        void main() {
          vec4 tex = texture2D(uMap, vAtlasUv);
          if (tex.a < 0.42) discard;

          vec3 N = normalize(vSphereNormal);
          vec3 L = normalize(uSunDir);
          vec3 V = normalize(cameraPosition - vWorldPos);

          // Subtle warm-cool artistic leaf cluster variation per card so canopies feel richly hand-painted
          vec3 cardTint = mix(vec3(0.94, 0.99, 1.02), vec3(1.06, 1.03, 0.92), vCardSeed);
          vec3 albedo = tex.rgb * cardTint;

          // Bias spherical normal gently upward based on lobe crown sunWeight
          vec3 crownN = normalize(mix(N, vec3(0.0, 1.0, 0.0), vSunWeight * 0.22));
          float canopyAo = mix(0.74, 1.0, vSunWeight);

          // Use unified Genshin cel lighting (keep shadow factor soft so canopies never self-darken muddy)
          float rawShadow = sampleGenshinShadow(vWorldPos + crownN * 0.65, crownN);
          float softShadow = mix(0.55, 1.0, rawShadow);

          vec3 col = applyGenshinLighting(albedo, crownN, V, softShadow, canopyAo, 0.0, 0.26);

          // Sun-through-leaves subsurface scattering glow when backlit or on outer sunlit crowns
          float backlit = pow(max(dot(-V, L), 0.0), 2.8) * (0.30 + 0.70 * vSunWeight);
          float crownSun = smoothstep(0.48, 0.95, dot(crownN, L) * 0.5 + 0.5) * vSunWeight;
          col += albedo * uSunColor * (backlit * 0.24 + crownSun * 0.09);

          // Soft painterly shoulder rolloff prevents pastel blossoms & sunlit crowns from clipping to white
          vec3 over = max(col - vec3(0.78), vec3(0.0));
          col = col - over + over / (vec3(1.0) + over * 1.6);

          col = applyGenshinFog(col, vWorldPos, cameraPosition, uSunDir);
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    this.canopyMesh = new THREE.InstancedMesh(cardGeo, this.canopyMaterial, MAX_CANOPY_CARDS);
    this.canopyMesh.frustumCulled = false;
    this.canopyMesh.castShadow = true; // Casts dappled leafy shadows onto the sunlit grass & ruins!
    this.canopyMesh.name = 'StylizedTreeCanopies';

    // Custom RGBA-packed alpha-tested depth material matching billboard orientation for shadow map pass
    this.canopyMesh.customDepthMaterial = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: {
        uMap: { value: canopyAtlas },
        uTime: shared.uTime,
        uWindStrength: shared.uWindStrength,
      },
      vertexShader: /* glsl */ `
        ${canopyVertexChunk}
        varying vec2 vAtlasUv;
        varying vec2 vHighPrecisionZW;
        void main() {
          float pad = 0.012;
          vec2 luv = mix(vec2(pad), vec2(1.0 - pad), uv);
          float uBase = aAtlasCell.x * 0.5;
          float vBase = (1.0 - aAtlasCell.y) * 0.5;
          vAtlasUv = vec2(uBase + luv.x * 0.5, vBase + luv.y * 0.5);

          float sway = sin(uTime * 1.35 + aCenter.x * 0.14 + aCenter.z * 0.11 + aParams.z * 6.28) * 0.22 * uWindStrength;
          vec3 center = aCenter + vec3(sway, 0.0, sway * 0.42);

          // Align shadow card to the directional shadow light's orthographic camera axes
          vec3 lightRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
          vec3 lightUp    = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
          vec2 localCorner = position.xy * (aParams.x * 0.88);
          vec3 wp = center + lightRight * localCorner.x + lightUp * localCorner.y;

          gl_Position = projectionMatrix * viewMatrix * vec4(wp, 1.0);
          vHighPrecisionZW = gl_Position.zw;
        }
      `,
      fragmentShader: /* glsl */ `
        #include <packing>
        uniform sampler2D uMap;
        varying vec2 vAtlasUv;
        varying vec2 vHighPrecisionZW;
        void main() {
          vec4 tex = texture2D(uMap, vAtlasUv);
          if (tex.a < 0.45) discard;
          float fragCoordZ = 0.5 * vHighPrecisionZW.x / vHighPrecisionZW.y + 0.5;
          gl_FragColor = packDepthToRGBA(fragCoordZ);
        }
      `,
    });

    scene.add(this.canopyMesh);

    this.populateInitialForest();
  }

  private populateInitialForest(): void {
    // Artistically composed hero trees matching `concept_sunlit_highlands.jpg`!
    // Keeps a sweeping open vista from the Rune Archway (-22, 26) down to the Turquoise River & Waterfalls!
    const heroTrees: PlacedTree[] = [
      // Iconic grand gnarled Mondstadt oak framing the left of the Rune Archway (casts dappled shadows onto foreground!)
      { x: -37.5, z: 24.5, species: 'emerald', scale: 1.48, rotY: 0.45 },
      // Midground sunlit emerald oak resting on the gentle valley shoulder (just right of the archway in concept art!)
      { x: -6.5, z: 18.0, species: 'emerald', scale: 1.05, rotY: 1.9 },
      // Right foreground framing emerald oak overlooking the river bend
      { x: 18.5, z: 36.5, species: 'emerald', scale: 1.28, rotY: 2.6 },
      // Sacred Blossom shrine tree on the scenic left ridge above the river valley
      { x: -35.0, z: 2.0, species: 'blossom', scale: 1.22, rotY: 0.9 },
      // Golden Autumn Maple accents dotting the distant valley banks & eastern cliff terrace
      { x: -16.0, z: -12.0, species: 'autumn', scale: 1.24, rotY: 1.2 },
      { x: 48.0, z: 16.0, species: 'autumn', scale: 1.18, rotY: 3.1 },
      { x: -48.0, z: 8.0, species: 'emerald', scale: 1.26, rotY: 0.7 },
      // Alpine conifer pines framing the mountain foothills & high eastern cliff skyline
      { x: -34.0, z: -24.0, species: 'pine', scale: 1.32, rotY: 2.0 },
      { x: -20.0, z: -34.0, species: 'pine', scale: 1.42, rotY: 0.3 },
      { x: 52.0, z: -10.0, species: 'pine', scale: 1.36, rotY: 1.5 },
      { x: 46.0, z: -30.0, species: 'pine', scale: 1.32, rotY: 0.8 },
      { x: 40.0, z: 30.0, species: 'emerald', scale: 1.16, rotY: 2.9 },
      { x: -2.0, z: -28.0, species: 'emerald', scale: 1.14, rotY: 0.2 },
      { x: 6.0, z: -42.0, species: 'autumn', scale: 1.22, rotY: 2.1 },
      { x: 58.0, z: 6.0, species: 'emerald', scale: 1.18, rotY: 1.1 },
      { x: -52.0, z: 32.0, species: 'emerald', scale: 1.22, rotY: 2.4 },
    ];

    for (const t of heroTrees) {
      this.spawnTree(t.x, t.z, t.species, t.scale, t.rotY);
    }

    // Natural background & valley grove scatter while keeping the hero Vista corridor crystal clear!
    const rng = mulberry32(7331);
    let added = 0;
    let tries = 0;
    while (added < 34 && tries < 700) {
      tries++;
      const wx = (rng() - 0.5) * 165;
      const wz = (rng() - 0.45) * 155;
      const y = this.terrain.getHeightAt(wx, wz);
      if (y < WATER_LEVEL + 1.1 || y > 22.0) continue;

      const normal = this.terrain.getNormalAt(wx, wz);
      if (normal.y < 0.82) continue;

      // Preserve clean sightlines around camera, Rune Archway, and the open valley corridor to the river/waterfalls
      if (Math.hypot(wx - -22, wz - 26) < 13.5) continue;
      if (Math.hypot(wx - -34, wz - 42) < 15.0) continue;
      if (wx > -14 && wx < 34 && wz > -10 && wz < 26) continue;
      if (this.terrain.getPathWeightAt(wx, wz) > 0.25) continue;

      if (this.trees.some((t) => Math.hypot(t.x - wx, t.z - wz) < 10.0)) continue;

      let species: TreeSpecies = 'emerald';
      const roll = rng();
      if (y > 12.5 && roll < 0.55) species = 'pine';
      else if (roll < 0.62) species = 'emerald';
      else if (roll < 0.80) species = 'autumn';
      else if (roll < 0.92) species = 'pine';
      else species = 'blossom';

      this.spawnTree(wx, wz, species, 0.85 + rng() * 0.55, rng() * Math.PI * 2);
      added++;
    }
  }

  /** Build an organic multi-level branching tree and emit spherical-normal canopy foliage cards. */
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

    const seed = Math.floor(Math.abs((x * 73856093) ^ (z * 19349663))) + this.trees.length * 19;
    const rng = mulberry32(seed);
    const { woodGeometry, canopyLobes } = buildOrganicTreeGeometry(species, scale, seed);

    const treeMesh = new THREE.Mesh(woodGeometry, this.barkMaterial);
    treeMesh.position.set(x, y - 0.18, z);
    treeMesh.rotation.y = rotY;
    treeMesh.castShadow = true;
    treeMesh.receiveShadow = true;
    this.trunkGroup.add(treeMesh);
    treeMesh.updateMatrixWorld(true);

    // Compute approximate overall crown center for macro spherical normal transfer
    const overallCenter = new THREE.Vector3();
    for (const lobe of canopyLobes) {
      overallCenter.add(lobe.center);
    }
    if (canopyLobes.length > 0) {
      overallCenter.divideScalar(canopyLobes.length);
    }
    overallCenter.applyMatrix4(treeMesh.matrixWorld);

    const [atlasCol, atlasRow] = SPECIES_ATLAS[species];
    const isPine = species === 'pine';

    for (const lobe of canopyLobes) {
      const worldLobeCenter = lobe.center.clone().applyMatrix4(treeMesh.matrixWorld);

      for (let k = 0; k < lobe.cardCount; k++) {
        if (this.cardCount >= MAX_CANOPY_CARDS) break;
        const idx = this.cardCount++;

        const u = rng();
        const v = rng();
        const theta = u * Math.PI * 2;
        const phi = Math.acos(2 * v - 1);
        const shell = 0.34 + 0.66 * Math.pow(rng(), 0.55);

        const ox = Math.sin(phi) * Math.cos(theta) * lobe.radiusX * shell;
        const oy = Math.cos(phi) * lobe.radiusY * shell;
        const oz = Math.sin(phi) * Math.sin(theta) * lobe.radiusZ * shell;

        const wx = worldLobeCenter.x + ox;
        const wy = worldLobeCenter.y + oy;
        const wz = worldLobeCenter.z + oz;

        // SPHERICAL NORMAL TRANSFER: blend lobe radial normal + whole-crown radial normal
        const lobeNorm = new THREE.Vector3(
          ox / Math.max(0.2, lobe.radiusX),
          (oy / Math.max(0.2, lobe.radiusY)) * 1.2 + 0.35,
          oz / Math.max(0.2, lobe.radiusZ)
        ).normalize();
        const treeNorm = new THREE.Vector3(
          wx - overallCenter.x,
          (wy - overallCenter.y) * 1.15 + 1.0,
          wz - overallCenter.z
        ).normalize();
        const finalNorm = lobeNorm.lerp(treeNorm, 0.50).normalize();

        const avgRad = (lobe.radiusX + lobe.radiusZ) * 0.5;
        const cardSize = Math.max(1.55, avgRad * (isPine ? 1.08 : 1.15)) * (0.76 + rng() * 0.44);

        this.cardCenters[idx * 3 + 0] = wx;
        this.cardCenters[idx * 3 + 1] = wy;
        this.cardCenters[idx * 3 + 2] = wz;

        this.cardSphereNormals[idx * 3 + 0] = finalNorm.x;
        this.cardSphereNormals[idx * 3 + 1] = finalNorm.y;
        this.cardSphereNormals[idx * 3 + 2] = finalNorm.z;

        this.cardAtlasCell[idx * 2 + 0] = atlasCol;
        this.cardAtlasCell[idx * 2 + 1] = atlasRow;

        this.cardParams[idx * 4 + 0] = cardSize;
        this.cardParams[idx * 4 + 1] = isPine ? (rng() - 0.5) * 0.3 : (rng() - 0.5) * Math.PI * 1.5;
        this.cardParams[idx * 4 + 2] = rng();
        this.cardParams[idx * 4 + 3] = lobe.sunWeight;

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
      const child = this.trunkGroup.children[0] as THREE.Mesh;
      child.geometry?.dispose();
      this.trunkGroup.remove(child);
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
