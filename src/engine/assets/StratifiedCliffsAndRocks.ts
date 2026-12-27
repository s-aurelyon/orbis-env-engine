import * as THREE from 'three';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { clamp, lerp, mulberry32, smoothstep } from '../noise';
import { TerrainSystem, WATER_LEVEL } from '../TerrainSystem';

interface CleavagePlane {
  normal: THREE.Vector3;
  dist: number;
}

interface CliffPlacement {
  x: number;
  z: number;
  width: number;
  height: number;
  depth: number;
  rotY: number;
  seed: number;
  /** Optional explicit base elevation offset relative to sampled minimum terrain height. */
  baseOffset?: number;
  /** Whether to attach a scalloped emerald turf cap mesh on top of this cliff. */
  withTurfCap?: boolean;
}

interface BoulderClusterSpec {
  x: number;
  z: number;
  mainScale: [number, number, number];
  companions: number;
  spread: number;
  seed: number;
  rotY?: number;
}

/**
 * Generates deterministic angular cleavage planes for sculpting Mondstadt/Liyue-style
 * faceted anime boulders with crisp flat faces and smooth beveled ridges.
 */
function buildCleavagePlanes(seed: number): CleavagePlane[] {
  const rng = mulberry32(seed);
  const planes: CleavagePlane[] = [];

  // 1. Primary flat-ish top table facet (collects lush anime moss in sunlit highlands)
  const topTiltX = (rng() - 0.5) * 0.34;
  const topTiltZ = (rng() - 0.5) * 0.34;
  planes.push({
    normal: new THREE.Vector3(topTiltX, 1.0, topTiltZ).normalize(),
    dist: 0.72 + rng() * 0.14,
  });

  // 2. Secondary beveled top shoulder facet for asymmetric silhouette
  const shAng = rng() * Math.PI * 2;
  planes.push({
    normal: new THREE.Vector3(Math.cos(shAng) * 0.62, 0.78, Math.sin(shAng) * 0.62).normalize(),
    dist: 0.76 + rng() * 0.14,
  });

  // 3. Grounding underside plane so the rock seats cleanly into slopes
  planes.push({
    normal: new THREE.Vector3((rng() - 0.5) * 0.25, -1.0, (rng() - 0.5) * 0.25).normalize(),
    dist: 0.66 + rng() * 0.12,
  });

  // 4. 7 unevenly spaced lateral cleavage walls (crisp angular perimeter)
  const lateralCount = 7;
  let angleAcc = rng() * Math.PI * 2;
  for (let i = 0; i < lateralCount; i++) {
    angleAcc += (Math.PI * 2) / lateralCount + (rng() - 0.5) * 0.34;
    const pitch = (rng() - 0.45) * 0.36;
    const n = new THREE.Vector3(
      Math.cos(angleAcc) * Math.cos(pitch),
      Math.sin(pitch),
      Math.sin(angleAcc) * Math.cos(pitch)
    ).normalize();
    planes.push({
      normal: n,
      dist: 0.72 + rng() * 0.24,
    });
  }

  // 5. 3 dramatic diagonal corner shear planes (heroic chiseled wedges)
  for (let i = 0; i < 3; i++) {
    const ang = (i / 3) * Math.PI * 2 + rng() * 0.7;
    const up = i < 2 ? 0.55 + rng() * 0.2 : -(0.45 + rng() * 0.2);
    const n = new THREE.Vector3(Math.cos(ang), up, Math.sin(ang)).normalize();
    planes.push({
      normal: n,
      dist: 0.78 + rng() * 0.18,
    });
  }

  return planes;
}

/**
 * Sculpts an artistically faceted, beveled Genshin Impact-style anime boulder by smoothly
 * intersecting a subdivided icosphere against curated directional cleavage planes with
 * soft log-sum-exp bevel transitions and subtle layered geological strata grooves.
 *
 * Vertex color channels:
 * - `r`: upward moss mask [0..1] (1 = lush mossy top facet)
 * - `g`: ambient occlusion crevice mask [0..1] (1 = exposed face, lower = strata grooves & base AO)
 * - `b`: edge highlight mask [0..1] (1 = crisp sunlit chiseled bevel ridge)
 */
export function createFacetedGenshinRockGeometry(
  seed: number,
  radiusX: number,
  radiusY: number,
  radiusZ: number
): THREE.BufferGeometry {
  const rng = mulberry32(seed ^ 0x51f29a);
  const planes = buildCleavagePlanes(seed);

  // Subdivided & welded icosphere gives smooth shared-vertex bevel normals across flat cleavage facets
  const rawGeo = new THREE.IcosahedronGeometry(1.0, 4);
  rawGeo.deleteAttribute('normal');
  rawGeo.deleteAttribute('uv');
  const geo = mergeVertices(rawGeo, 1e-4);
  rawGeo.dispose();
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const vCount = pos.count;

  // Gently tilted geological bedding plane direction for strata grooves
  const strataDir = new THREE.Vector3(
    (rng() - 0.5) * 0.26,
    1.0,
    (rng() - 0.5) * 0.26
  ).normalize();
  const strataFreq = 4.6 + rng() * 2.4;
  const strataPhase = rng() * Math.PI * 2;
  const bevelSharpness = 18.5; // Controls bevel width between flat cleavage facets

  // Slight artistic directional lean so rocks feel tectonically thrust from the hillside
  const shearX = (rng() - 0.5) * 0.16;
  const shearZ = (rng() - 0.5) * 0.16;

  const edgeMask = new Float32Array(vCount);
  const grooveMask = new Float32Array(vCount);
  const grooveLipMask = new Float32Array(vCount);
  const dir = new THREE.Vector3();

  for (let i = 0; i < vCount; i++) {
    dir.set(pos.getX(i), pos.getY(i), pos.getZ(i)).normalize();

    // Exact ray-plane intersection distances along unit sphere direction
    let r1 = 2.4;
    let r2 = 2.4;
    const candidates: number[] = [];

    for (let p = 0; p < planes.length; p++) {
      const d = dir.dot(planes[p].normal);
      if (d > 0.08) {
        const ri = Math.min(2.4, planes[p].dist / d);
        candidates.push(ri);
        if (ri < r1) {
          r2 = r1;
          r1 = ri;
        } else if (ri < r2) {
          r2 = ri;
        }
      }
    }

    // Order-independent log-sum-exp smooth minimum produces crisp flat facets + soft bevels
    let sumExp = 0.0;
    for (let c = 0; c < candidates.length; c++) {
      sumExp += Math.exp(-bevelSharpness * (candidates[c] - r1));
    }
    const rSmooth = Math.max(0.28, r1 - Math.log(Math.max(1.0, sumExp)) / bevelSharpness);

    // Subtle geological strata grooves along tilted bedding planes
    const sCoord = dir.dot(strataDir) * rSmooth * strataFreq + strataPhase;
    const wave = Math.sin(sCoord);
    const groove = smoothstep(0.84, 0.99, Math.abs(wave));
    const grooveLip = smoothstep(0.62, 0.84, Math.abs(wave)) * (1.0 - groove);
    const rFinal = rSmooth * (1.0 - groove * 0.038);

    const lx = dir.x * rFinal * radiusX;
    const ly = dir.y * rFinal * radiusY;
    const lz = dir.z * rFinal * radiusZ;

    pos.setXYZ(i, lx + ly * shearX, ly, lz + ly * shearZ);

    // Analytical chiseled bevel highlight where two cleavage planes converge
    const edgeGap = r2 - r1;
    edgeMask[i] = smoothstep(0.18, 0.015, edgeGap);
    grooveMask[i] = groove;
    grooveLipMask[i] = grooveLip;
  }

  pos.needsUpdate = true;
  geo.computeVertexNormals();

  // Compute seamless box-projected UVs and baked vertex colors (moss, AO, edge highlight)
  const norm = geo.attributes.normal as THREE.BufferAttribute;
  const uvs = new Float32Array(vCount * 2);
  const colors = new Float32Array(vCount * 3);
  const uvScale = 0.45 / Math.max(0.5, (radiusX + radiusY + radiusZ) / 3);

  for (let i = 0; i < vCount; i++) {
    const px = pos.getX(i);
    const py = pos.getY(i);
    const pz = pos.getZ(i);
    const nx = norm.getX(i);
    const ny = norm.getY(i);
    const nz = norm.getZ(i);

    const ax = Math.abs(nx);
    const ay = Math.abs(ny);
    const az = Math.abs(nz);
    if (ay >= ax && ay >= az) {
      uvs[i * 2 + 0] = px * uvScale + 0.5;
      uvs[i * 2 + 1] = pz * uvScale + 0.5;
    } else if (ax >= az) {
      uvs[i * 2 + 0] = pz * uvScale + 0.5;
      uvs[i * 2 + 1] = py * uvScale + 0.5;
    } else {
      uvs[i * 2 + 0] = px * uvScale + 0.5;
      uvs[i * 2 + 1] = py * uvScale + 0.5;
    }

    const normY = py / Math.max(0.25, radiusY);
    // R: upward-facing lush moss mask
    const moss = clamp(
      smoothstep(0.46, 0.82, ny) * smoothstep(-0.35, 0.22, normY) * (1.0 - grooveMask[i] * 0.45),
      0.0,
      1.0
    );
    // G: ambient occlusion crevice mask (lower at bottom skirt, underside, and strata grooves)
    const baseAo = smoothstep(-0.95, 0.35, normY);
    const upAo = smoothstep(-0.65, 0.25, ny);
    const ao = clamp(0.32 + 0.68 * (baseAo * 0.65 + upAo * 0.35) - grooveMask[i] * 0.36, 0.16, 1.0);
    // B: beveled chiseled edge highlight mask
    const highlight = clamp(edgeMask[i] * 0.92 + grooveLipMask[i] * 0.34, 0.0, 1.0);

    colors[i * 3 + 0] = moss;
    colors[i * 3 + 1] = ao;
    colors[i * 3 + 2] = highlight;
  }

  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeBoundingSphere();
  geo.computeBoundingBox();

  return geo;
}

interface CliffFootprintSample {
  x: number;
  z: number;
  crackDepth: number; // 0 = exposed pilaster face, 1 = deep vertical fracture cleft
  cornerSharpness: number; // 1 = sharp vertical ridge corner
  arcU: number;
}

/**
 * Generates an angular faceted polygonal footprint with vertical fracture clefts
 * shared between the stratified cliff body and its overhanging emerald turf cap.
 */
function buildCliffFootprint(
  seed: number,
  width: number,
  depth: number,
  segments = 32
): CliffFootprintSample[] {
  const rng = mulberry32(seed ^ 0x9e3779b9);

  // Define 6..8 major angular wall facets around the perimeter
  const facetCount = 6 + Math.floor(rng() * 3);
  const facetAngles: number[] = [];
  const facetRadii: number[] = [];
  let acc = rng() * Math.PI * 2;
  for (let f = 0; f < facetCount; f++) {
    acc += (Math.PI * 2) / facetCount + (rng() - 0.5) * 0.28;
    facetAngles.push(acc);
    facetRadii.push(0.84 + rng() * 0.28);
  }

  // Choose 3..5 vertical geological fracture clefts carved into the cliff faces
  const cleftCount = 3 + Math.floor(rng() * 3);
  const clefts: { angle: number; width: number; depth: number }[] = [];
  for (let c = 0; c < cleftCount; c++) {
    clefts.push({
      angle: (c / cleftCount) * Math.PI * 2 + rng() * 0.65,
      width: 0.12 + rng() * 0.1,
      depth: 0.1 + rng() * 0.1,
    });
  }

  const samples: CliffFootprintSample[] = [];
  const halfW = width * 0.5;
  const halfD = depth * 0.5;
  let arcAccum = 0;

  for (let i = 0; i < segments; i++) {
    const theta = (i / segments) * Math.PI * 2;
    const dx = Math.cos(theta);
    const dz = Math.sin(theta);

    // Smooth-min across planar 2D cliff faces for crisp angular rock bastions
    let r1 = 2.0;
    let r2 = 2.0;
    const ds: number[] = [];
    for (let f = 0; f < facetCount; f++) {
      const dot = dx * Math.cos(facetAngles[f]) + dz * Math.sin(facetAngles[f]);
      if (dot > 0.12) {
        const rf = Math.min(2.0, facetRadii[f] / dot);
        ds.push(rf);
        if (rf < r1) {
          r2 = r1;
          r1 = rf;
        } else if (rf < r2) {
          r2 = rf;
        }
      }
    }
    let sumExp = 0;
    const k = 16.0;
    for (let j = 0; j < ds.length; j++) {
      sumExp += Math.exp(-k * (ds[j] - r1));
    }
    let r = r1 - Math.log(Math.max(1.0, sumExp)) / k;
    const cornerSharpness = smoothstep(0.16, 0.015, r2 - r1);

    // Carve crisp vertical fracture seams
    let crack = 0;
    for (let c = 0; c < clefts.length; c++) {
      let diff = Math.abs(theta - clefts[c].angle) % (Math.PI * 2);
      if (diff > Math.PI) diff = Math.PI * 2 - diff;
      const notch = 1.0 - smoothstep(0, clefts[c].width, diff);
      if (notch > 0) {
        r *= 1.0 - notch * clefts[c].depth;
        crack = Math.max(crack, notch);
      }
    }

    const x = dx * r * halfW;
    const z = dz * r * halfD;

    if (i > 0) {
      arcAccum += Math.hypot(x - samples[i - 1].x, z - samples[i - 1].z);
    }

    samples.push({ x, z, crackDepth: crack, cornerSharpness, arcU: arcAccum });
  }

  return samples;
}

/**
 * Sculpts a multi-tiered angular cliff wall formation with stepped horizontal rock ledges,
 * chiseled vertical fracture faces, a flared subterranean base skirt (for seamless terrain
 * embedding on steep canyon slopes), and an overhanging emerald turf cap region encoded
 * cleanly in vertex color channel `r`.
 *
 * Local origin sits at ground level (`y = 0`), base skirt extends to `-0.25 * height`,
 * and plateau rim rises to `+height`.
 *
 * Vertex color channels:
 * - `r`: overhanging emerald turf / moss cap mask [0..1]
 * - `g`: ambient occlusion crevice & undercut mask [0..1]
 * - `b`: chiseled vertical ridge & ledge highlight mask [0..1]
 */
export function createStratifiedCliffOutcropGeometry(
  seed: number,
  width: number,
  height: number,
  depth: number
): THREE.BufferGeometry {
  const rng = mulberry32(seed ^ 0x3c6ef372);
  const segments = 32;
  const footprint = buildCliffFootprint(seed, width, depth, segments);

  // Subtle macro lean & twist across vertical strata tiers
  const tierLeanX = (rng() - 0.5) * width * 0.08;
  const tierLeanZ = (rng() - 0.5) * depth * 0.08;
  const midLedgeY = 0.44 + (rng() - 0.5) * 0.08;
  const upperGrooveY = 0.72 + (rng() - 0.5) * 0.05;

  interface RingSpec {
    yFrac: number;
    radialScale: number;
    strataIndent: number;
    mossBias: number;
    aoBias: number;
    edgeBias: number;
  }

  // 15 architectural geological elevation rings from buried base skirt to overhanging cap
  const rings: RingSpec[] = [
    { yFrac: -0.25, radialScale: 1.24, strataIndent: 0.0, mossBias: 0.0, aoBias: 0.22, edgeBias: 0.0 },
    { yFrac: -0.04, radialScale: 1.13, strataIndent: 0.0, mossBias: 0.05, aoBias: 0.42, edgeBias: 0.1 },
    { yFrac: 0.10, radialScale: 1.05, strataIndent: 0.02, mossBias: 0.04, aoBias: 0.68, edgeBias: 0.25 },
    { yFrac: 0.26, radialScale: 1.02, strataIndent: 0.04, mossBias: 0.02, aoBias: 0.78, edgeBias: 0.32 },
    { yFrac: midLedgeY - 0.04, radialScale: 0.99, strataIndent: 0.08, mossBias: 0.05, aoBias: 0.55, edgeBias: 0.25 },
    // Stepped horizontal rock ledge lip + terrace shelf
    { yFrac: midLedgeY, radialScale: 1.03, strataIndent: 0.0, mossBias: 0.45, aoBias: 0.88, edgeBias: 0.92 },
    { yFrac: midLedgeY + 0.045, radialScale: 0.86, strataIndent: 0.04, mossBias: 0.82, aoBias: 0.52, edgeBias: 0.35 },
    // Upper chiseled vertical tier
    { yFrac: midLedgeY + 0.12, radialScale: 0.85, strataIndent: 0.01, mossBias: 0.08, aoBias: 0.78, edgeBias: 0.38 },
    { yFrac: upperGrooveY - 0.025, radialScale: 0.84, strataIndent: 0.06, mossBias: 0.05, aoBias: 0.48, edgeBias: 0.22 },
    { yFrac: upperGrooveY + 0.02, radialScale: 0.86, strataIndent: 0.0, mossBias: 0.28, aoBias: 0.86, edgeBias: 0.78 },
    { yFrac: 0.86, radialScale: 0.82, strataIndent: 0.03, mossBias: 0.06, aoBias: 0.65, edgeBias: 0.30 },
    // Undercut shadow recess right beneath the overhanging turf cap cornice
    { yFrac: 0.91, radialScale: 0.79, strataIndent: 0.06, mossBias: 0.12, aoBias: 0.34, edgeBias: 0.20 },
    // Overhanging rocky cornice + emerald turf lip
    { yFrac: 0.96, radialScale: 0.89, strataIndent: 0.0, mossBias: 0.85, aoBias: 0.92, edgeBias: 0.98 },
    { yFrac: 1.00, radialScale: 0.83, strataIndent: 0.0, mossBias: 1.0, aoBias: 0.98, edgeBias: 0.65 },
  ];

  const cols = segments + 1; // Extra column closes UV seam cleanly
  const ringCount = rings.length;
  const sideVertCount = ringCount * cols;

  // Top plateau cap: outer rim + inner terrace ring + center apex
  const capInnerStart = sideVertCount;
  const capCenterIdx = sideVertCount + cols;
  const totalVerts = sideVertCount + cols + 1;

  const positions = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const colors = new Float32Array(totalVerts * 3);

  const perimeterLen =
    footprint[segments - 1].arcU +
    Math.hypot(footprint[0].x - footprint[segments - 1].x, footprint[0].z - footprint[segments - 1].z);
  const uvScale = 0.12;

  for (let r = 0; r < ringCount; r++) {
    const spec = rings[r];
    const yBase = spec.yFrac * height;
    const tPos = clamp(spec.yFrac, 0, 1);

    for (let s = 0; s < cols; s++) {
      const fi = s % segments;
      const fp = footprint[fi];
      const idx = r * cols + s;

      // Per-column angular height undulation so strata lines feel geological, never mechanical
      const strataJitter = Math.sin(fi * 0.95 + seed * 0.13) * 0.018 * height * (1.0 - Math.abs(tPos - 0.5));
      const crackScale = 1.0 - fp.crackDepth * (0.08 + spec.strataIndent * 1.4);
      const radScale = spec.radialScale * crackScale * (1.0 - spec.strataIndent * 0.45);

      const vx = fp.x * radScale + tierLeanX * tPos;
      const vz = fp.z * radScale + tierLeanZ * tPos;
      const vy = yBase + strataJitter;

      positions[idx * 3 + 0] = vx;
      positions[idx * 3 + 1] = vy;
      positions[idx * 3 + 2] = vz;

      const uCoord = (s === segments ? perimeterLen : fp.arcU) * uvScale;
      uvs[idx * 2 + 0] = uCoord;
      uvs[idx * 2 + 1] = vy * uvScale;

      const moss = clamp(spec.mossBias * (1.0 - fp.crackDepth * 0.35), 0.0, 1.0);
      const ao = clamp(spec.aoBias * (1.0 - fp.crackDepth * 0.52), 0.14, 1.0);
      const edge = clamp(
        Math.max(spec.edgeBias, fp.cornerSharpness * (0.65 + 0.35 * tPos)) * (1.0 - fp.crackDepth * 0.7),
        0.0,
        1.0
      );

      colors[idx * 3 + 0] = moss;
      colors[idx * 3 + 1] = ao;
      colors[idx * 3 + 2] = edge;
    }
  }

  // Top plateau inner ring (gentle grassy mounding on the cliff summit)
  for (let s = 0; s < cols; s++) {
    const fi = s % segments;
    const fp = footprint[fi];
    const idx = capInnerStart + s;
    const vx = fp.x * 0.44 + tierLeanX;
    const vz = fp.z * 0.44 + tierLeanZ;
    const vy = height * (1.018 + Math.sin(fi * 0.7 + seed) * 0.008);

    positions[idx * 3 + 0] = vx;
    positions[idx * 3 + 1] = vy;
    positions[idx * 3 + 2] = vz;

    uvs[idx * 2 + 0] = vx * uvScale + 0.5;
    uvs[idx * 2 + 1] = vz * uvScale + 0.5;

    colors[idx * 3 + 0] = 1.0;
    colors[idx * 3 + 1] = 0.98;
    colors[idx * 3 + 2] = 0.15;
  }

  // Top plateau center vertex
  positions[capCenterIdx * 3 + 0] = tierLeanX;
  positions[capCenterIdx * 3 + 1] = height * 1.028;
  positions[capCenterIdx * 3 + 2] = tierLeanZ;
  uvs[capCenterIdx * 2 + 0] = 0.5;
  uvs[capCenterIdx * 2 + 1] = 0.5;
  colors[capCenterIdx * 3 + 0] = 1.0;
  colors[capCenterIdx * 3 + 1] = 1.0;
  colors[capCenterIdx * 3 + 2] = 0.08;

  // Build outward-facing CCW triangles (note: theta increases from +X toward +Z, which is clockwise from +Y)
  const indices: number[] = [];
  for (let r = 0; r < ringCount - 1; r++) {
    for (let s = 0; s < segments; s++) {
      const a = r * cols + s;
      const b = a + 1;
      const c = (r + 1) * cols + s;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  // Stitch top rim ring to inner plateau ring, then inner ring to center apex (upward +Y normal)
  const topRimStart = (ringCount - 1) * cols;
  for (let s = 0; s < segments; s++) {
    const o0 = topRimStart + s;
    const o1 = topRimStart + s + 1;
    const i0 = capInnerStart + s;
    const i1 = capInnerStart + s + 1;
    indices.push(o0, i0, o1);
    indices.push(o1, i0, i1);
    indices.push(i0, capCenterIdx, i1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  // Refine upward moss mask using computed surface normals so ledges catch crisp green moss
  const norm = geo.attributes.normal as THREE.BufferAttribute;
  const colAttr = geo.attributes.color as THREE.BufferAttribute;
  for (let i = 0; i < totalVerts; i++) {
    const ny = norm.getY(i);
    const py = positions[i * 3 + 1];
    if (py > height * 0.15) {
      const slopeMoss = smoothstep(0.42, 0.78, ny);
      colAttr.setX(i, clamp(Math.max(colAttr.getX(i), slopeMoss * 0.92), 0.0, 1.0));
    }
  }
  colAttr.needsUpdate = true;

  geo.computeBoundingSphere();
  geo.computeBoundingBox();
  return geo;
}

/**
 * Sculpts a matching thick beveled overhanging emerald turf cap crown that drapes
 * cleanly over the upper rim of a `createStratifiedCliffOutcropGeometry` formation,
 * recreating the iconic verdant grass-capped cliffs in Genshin Impact.
 */
export function createCliffTurfCapGeometry(
  seed: number,
  width: number,
  height: number,
  depth: number
): THREE.BufferGeometry {
  const rng = mulberry32(seed ^ 0x3c6ef372);
  const segments = 32;
  const footprint = buildCliffFootprint(seed, width, depth, segments);

  // Match the parent cliff's upper lean exactly so the turf cap hugs the rim seamlessly
  const tierLeanX = (rng() - 0.5) * width * 0.08;
  const tierLeanZ = (rng() - 0.5) * depth * 0.08;

  const cols = segments + 1;
  const capThickness = Math.max(0.55, Math.min(1.25, height * 0.065));

  // 4 rings: underside tuck -> hanging scalloped grass lip -> beveled upper shoulder -> inner meadow mound + center
  const ringDefs = [
    { yOff: -capThickness * 0.78, scale: 0.80, drape: 0.0, ao: 0.35, moss: 0.65 },
    { yOff: -capThickness * 0.42, scale: 0.945, drape: 1.0, ao: 0.62, moss: 0.92 },
    { yOff: capThickness * 0.12, scale: 0.915, drape: 0.35, ao: 0.92, moss: 1.0 },
    { yOff: capThickness * 0.46, scale: 0.52, drape: 0.0, ao: 1.0, moss: 1.0 },
  ];

  const ringCount = ringDefs.length;
  const centerIdx = ringCount * cols;
  const totalVerts = centerIdx + 1;

  const positions = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const colors = new Float32Array(totalVerts * 3);
  const uvScale = 0.14;

  for (let r = 0; r < ringCount; r++) {
    const def = ringDefs[r];
    for (let s = 0; s < cols; s++) {
      const fi = s % segments;
      const fp = footprint[fi];
      const idx = r * cols + s;

      // Scalloped hanging grass fringe along the overhanging cliff lip
      const scallop = Math.sin(fi * 1.85 + seed * 0.7) * 0.24 + Math.cos(fi * 3.1 - seed) * 0.14;
      const drapeDrop = def.drape * (0.28 + Math.max(0, scallop) * 0.55) * capThickness;
      const crackScale = 1.0 - fp.crackDepth * 0.06;

      const vx = fp.x * def.scale * crackScale + tierLeanX;
      const vz = fp.z * def.scale * crackScale + tierLeanZ;
      const vy = height + def.yOff - drapeDrop;

      positions[idx * 3 + 0] = vx;
      positions[idx * 3 + 1] = vy;
      positions[idx * 3 + 2] = vz;

      uvs[idx * 2 + 0] = vx * uvScale + 0.5;
      uvs[idx * 2 + 1] = vz * uvScale + 0.5;

      colors[idx * 3 + 0] = def.moss;
      colors[idx * 3 + 1] = def.ao;
      colors[idx * 3 + 2] = r === 2 ? 0.65 : 0.15;
    }
  }

  positions[centerIdx * 3 + 0] = tierLeanX;
  positions[centerIdx * 3 + 1] = height + capThickness * 0.56;
  positions[centerIdx * 3 + 2] = tierLeanZ;
  uvs[centerIdx * 2 + 0] = 0.5;
  uvs[centerIdx * 2 + 1] = 0.5;
  colors[centerIdx * 3 + 0] = 1.0;
  colors[centerIdx * 3 + 1] = 1.0;
  colors[centerIdx * 3 + 2] = 0.12;

  const indices: number[] = [];
  for (let r = 0; r < ringCount - 1; r++) {
    for (let s = 0; s < segments; s++) {
      const a = r * cols + s;
      const b = a + 1;
      const c = (r + 1) * cols + s;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }
  const innerStart = (ringCount - 1) * cols;
  for (let s = 0; s < segments; s++) {
    indices.push(innerStart + s, centerIdx, innerStart + s + 1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  geo.computeBoundingBox();

  return geo;
}

/**
 * Scene manager that populates the ORBIS highlands with sculpted Genshin-style
 * multi-tiered stratified cliff buttresses (framing the 3 eastern waterfalls & northern
 * valley canyon walls) and curated artistic boulder clusters nestled cleanly into slopes.
 */
export class StratifiedCliffsAndRocks {
  public readonly group: THREE.Group;
  public readonly cliffGroup: THREE.Group;
  public readonly turfCapGroup: THREE.Group;
  public readonly boulderGroup: THREE.Group;

  private readonly rockGeometryPool: THREE.BufferGeometry[] = [];
  private readonly managedGeometries: THREE.BufferGeometry[] = [];

  constructor(
    scene: THREE.Scene,
    terrain: TerrainSystem,
    cliffMaterial: THREE.Material,
    grassCapMaterial: THREE.Material
  ) {
    this.group = new THREE.Group();
    this.group.name = 'StratifiedCliffsAndRocks';

    this.cliffGroup = new THREE.Group();
    this.cliffGroup.name = 'StratifiedCliffButtresses';
    this.turfCapGroup = new THREE.Group();
    this.turfCapGroup.name = 'CliffEmeraldTurfCaps';
    this.boulderGroup = new THREE.Group();
    this.boulderGroup.name = 'CuratedFacetedBoulders';

    this.group.add(this.cliffGroup);
    this.group.add(this.turfCapGroup);
    this.group.add(this.boulderGroup);

    // Pre-sculpt a diverse gallery of 9 bespoke faceted anime rock templates
    for (let i = 0; i < 9; i++) {
      const geo = createFacetedGenshinRockGeometry(
        1301 + i * 277,
        1.0 + (i % 3) * 0.14,
        0.72 + ((i * 5) % 4) * 0.11,
        0.92 + ((i * 7) % 3) * 0.13
      );
      this.rockGeometryPool.push(geo);
      this.managedGeometries.push(geo);
    }

    this.buildEasternWaterfallCanyon(terrain, cliffMaterial, grassCapMaterial);
    this.buildNorthernValleyCanyonWalls(terrain, cliffMaterial, grassCapMaterial);
    this.buildCuratedBoulderClusters(terrain, cliffMaterial);

    scene.add(this.group);
  }

  /**
   * Samples minimum terrain height across a footprint so cliffs & boulders embed solidly
   * into steep slopes with zero floating edges.
   */
  private sampleFootprintMinHeight(
    terrain: TerrainSystem,
    x: number,
    z: number,
    halfW: number,
    halfD: number
  ): number {
    const hCenter = terrain.getHeightAt(x, z);
    const h1 = terrain.getHeightAt(x - halfW, z);
    const h2 = terrain.getHeightAt(x + halfW, z);
    const h3 = terrain.getHeightAt(x, z - halfD);
    const h4 = terrain.getHeightAt(x, z + halfD);
    return Math.min(hCenter, h1, h2, h3, h4);
  }

  private placeStratifiedCliff(
    spec: CliffPlacement,
    terrain: TerrainSystem,
    cliffMaterial: THREE.Material,
    grassCapMaterial: THREE.Material
  ): void {
    const cliffGeo = createStratifiedCliffOutcropGeometry(
      spec.seed,
      spec.width,
      spec.height,
      spec.depth
    );
    this.managedGeometries.push(cliffGeo);

    const minH = this.sampleFootprintMinHeight(
      terrain,
      spec.x,
      spec.z,
      spec.width * 0.32,
      spec.depth * 0.32
    );
    const baseY = Math.max(WATER_LEVEL - 2.2, minH) + (spec.baseOffset ?? -0.45);

    const cliffMesh = new THREE.Mesh(cliffGeo, cliffMaterial);
    cliffMesh.position.set(spec.x, baseY, spec.z);
    cliffMesh.rotation.y = spec.rotY;
    cliffMesh.castShadow = true;
    cliffMesh.receiveShadow = true;
    this.cliffGroup.add(cliffMesh);

    if (spec.withTurfCap !== false) {
      const turfGeo = createCliffTurfCapGeometry(
        spec.seed,
        spec.width,
        spec.height,
        spec.depth
      );
      this.managedGeometries.push(turfGeo);

      const turfMesh = new THREE.Mesh(turfGeo, grassCapMaterial);
      turfMesh.position.set(spec.x, baseY, spec.z);
      turfMesh.rotation.y = spec.rotY;
      turfMesh.castShadow = true;
      turfMesh.receiveShadow = true;
      this.turfCapGroup.add(turfMesh);
    }
  }

  /**
   * Builds multi-tiered sculpted cliff buttresses lining the eastern waterfall canyon
   * (`x ≈ 36..58`), framing all 3 waterfalls cleanly without occluding their ribbons:
   * - Main Waterfall: (40.5, -2.0), width 4.8, height 15.5
   * - North Waterfall: (45.0, -26.0), width 3.8, height 18.0
   * - South Waterfall: (38.0, 18.0), width 3.2, height 12.0
   */
  private buildEasternWaterfallCanyon(
    terrain: TerrainSystem,
    cliffMaterial: THREE.Material,
    grassCapMaterial: THREE.Material
  ): void {
    const easternCliffs: CliffPlacement[] = [
      // --- South Waterfall (38.0, 18.0) flanking bastions ---
      { x: 40.5, z: 26.5, width: 13.5, height: 12.8, depth: 12.0, rotY: 0.25, seed: 4101, baseOffset: -0.6 },
      { x: 39.8, z: 10.2, width: 12.5, height: 14.2, depth: 11.2, rotY: -0.18, seed: 4102, baseOffset: -0.6 },
      // Recessed rock headwall behind South Waterfall curtain
      { x: 47.5, z: 18.2, width: 12.0, height: 14.8, depth: 11.5, rotY: 0.08, seed: 4103, baseOffset: -0.8 },

      // --- Main Center Waterfall (40.5, -2.0) grand terraced flanking cliffs ---
      { x: 43.2, z: 4.8, width: 11.5, height: 15.8, depth: 8.8, rotY: 0.32, seed: 4104, baseOffset: -0.6 },
      { x: 43.8, z: -10.5, width: 14.0, height: 17.6, depth: 11.5, rotY: -0.22, seed: 4105, baseOffset: -0.7 },
      // Recessed headwall notch directly behind Main Waterfall
      { x: 50.5, z: -2.0, width: 12.5, height: 16.5, depth: 13.0, rotY: 0.14, seed: 4106, baseOffset: -1.0 },

      // --- North Waterfall (45.0, -26.0) dramatic upper canyon flanks ---
      { x: 46.8, z: -18.5, width: 12.5, height: 18.8, depth: 10.2, rotY: 0.42, seed: 4107, baseOffset: -0.7 },
      { x: 48.5, z: -34.5, width: 15.0, height: 21.0, depth: 13.0, rotY: -0.35, seed: 4108, baseOffset: -0.8 },
      // Recessed headwall behind North Waterfall
      { x: 54.5, z: -26.0, width: 13.0, height: 19.5, depth: 12.0, rotY: 0.11, seed: 4109, baseOffset: -1.0 },

      // --- Second-tier high eastern plateau walls (iconic stepped double-cliff skyline!) ---
      { x: 56.5, z: 12.5, width: 17.5, height: 22.5, depth: 18.0, rotY: 0.18, seed: 4110, baseOffset: -1.5 },
      { x: 58.0, z: -8.5, width: 18.5, height: 25.0, depth: 19.5, rotY: -0.14, seed: 4111, baseOffset: -1.6 },
      { x: 53.5, z: 34.0, width: 16.0, height: 17.0, depth: 15.0, rotY: 0.55, seed: 4112, baseOffset: -1.0 },
    ];

    for (const spec of easternCliffs) {
      this.placeStratifiedCliff(spec, terrain, cliffMaterial, grassCapMaterial);
    }
  }

  /**
   * Builds sculpted canyon walls along the northern valley gorge and midground cliff
   * promontory (matching the verdant stepped rock bluff visible beyond the archway in
   * `concept_sunlit_highlands.jpg`).
   */
  private buildNorthernValleyCanyonWalls(
    terrain: TerrainSystem,
    cliffMaterial: THREE.Material,
    grassCapMaterial: THREE.Material
  ): void {
    const northernCliffs: CliffPlacement[] = [
      // Midground green-topped cliff bluff on the far western valley wall (visible through the archway!)
      { x: -19.5, z: -16.5, width: 14.0, height: 11.8, depth: 11.0, rotY: 0.52, seed: 5201, baseOffset: -0.8 },
      { x: -33.5, z: -24.0, width: 16.5, height: 15.2, depth: 13.5, rotY: 0.28, seed: 5202, baseOffset: -1.0 },

      // Northern gorge western canyon walls
      { x: -16.0, z: -43.5, width: 19.0, height: 19.5, depth: 15.0, rotY: 0.15, seed: 5203, baseOffset: -1.2 },
      { x: -36.0, z: -46.0, width: 21.0, height: 22.0, depth: 16.5, rotY: -0.32, seed: 5204, baseOffset: -1.4 },
      { x: -2.0, z: -55.0, width: 18.5, height: 21.5, depth: 14.5, rotY: 0.44, seed: 5205, baseOffset: -1.5 },

      // Northern gorge eastern canyon buttresses linking to the waterfall rim
      { x: 34.5, z: -44.5, width: 17.5, height: 20.5, depth: 14.0, rotY: -0.45, seed: 5206, baseOffset: -1.2 },
      { x: 46.5, z: -52.5, width: 20.0, height: 24.5, depth: 16.5, rotY: -0.18, seed: 5207, baseOffset: -1.5 },
      { x: 18.0, z: -63.0, width: 22.0, height: 26.0, depth: 16.0, rotY: 0.22, seed: 5208, baseOffset: -1.8 },
    ];

    for (const spec of northernCliffs) {
      this.placeStratifiedCliff(spec, terrain, cliffMaterial, grassCapMaterial);
    }
  }

  /**
   * Places a single faceted boulder nestled cleanly into the terrain slope with zero floating.
   */
  private placeSingleBoulder(
    terrain: TerrainSystem,
    material: THREE.Material,
    x: number,
    z: number,
    sx: number,
    sy: number,
    sz: number,
    rotY: number,
    geoIndex: number,
    rng: () => number
  ): void {
    const geo = this.rockGeometryPool[geoIndex % this.rockGeometryPool.length];
    const minH = this.sampleFootprintMinHeight(terrain, x, z, sx * 0.55, sz * 0.55);
    const centerH = terrain.getHeightAt(x, z);
    const slopeNormal = terrain.getNormalAt(x, z);

    // Embed bottom ~38% below the lowest perimeter height so steep slopes never expose undersides
    const embedY = Math.min(minH, centerH) + sy * 0.24;

    const mesh = new THREE.Mesh(geo, material);
    mesh.position.set(x, embedY, z);
    mesh.scale.set(sx, sy, sz);

    // Subtle organic alignment to local hillside slope + artistic yaw
    const tiltX = clamp(slopeNormal.z * 0.35 + (rng() - 0.5) * 0.16, -0.38, 0.38);
    const tiltZ = clamp(-slopeNormal.x * 0.35 + (rng() - 0.5) * 0.16, -0.38, 0.38);
    mesh.rotation.set(tiltX, rotY, tiltZ);

    mesh.castShadow = true;
    mesh.receiveShadow = true;
    this.boulderGroup.add(mesh);
  }

  /**
   * Places a primary sculpted boulder flanked by naturally nestled companion rocks.
   */
  private placeBoulderCluster(
    spec: BoulderClusterSpec,
    terrain: TerrainSystem,
    material: THREE.Material
  ): void {
    const rng = mulberry32(spec.seed);
    const [mx, my, mz] = spec.mainScale;
    const baseRot = spec.rotY ?? rng() * Math.PI * 2;

    this.placeSingleBoulder(
      terrain,
      material,
      spec.x,
      spec.z,
      mx,
      my,
      mz,
      baseRot,
      Math.floor(rng() * this.rockGeometryPool.length),
      rng
    );

    for (let i = 0; i < spec.companions; i++) {
      const ang = (i / Math.max(1, spec.companions)) * Math.PI * 2 + rng() * 0.9;
      const dist = (0.65 + rng() * 0.65) * spec.spread;
      const cx = spec.x + Math.cos(ang) * dist;
      const cz = spec.z + Math.sin(ang) * dist;

      // Keep companion stones off the middle of the cobblestone road
      if (terrain.getPathWeightAt(cx, cz) > 0.45) continue;

      const ratio = 0.32 + rng() * 0.42;
      this.placeSingleBoulder(
        terrain,
        material,
        cx,
        cz,
        mx * ratio * (0.85 + rng() * 0.35),
        my * ratio * (0.75 + rng() * 0.4),
        mz * ratio * (0.85 + rng() * 0.35),
        rng() * Math.PI * 2,
        Math.floor(rng() * this.rockGeometryPool.length),
        rng
      );
    }
  }

  /**
   * Scatters curated artistic boulder clusters framing the Rune Archway ridge,
   * cobblestone path turns, waterfall plunge pools, and winding turquoise riverbanks.
   */
  private buildCuratedBoulderClusters(
    terrain: TerrainSystem,
    cliffMaterial: THREE.Material
  ): void {
    // 1. Hero framing boulder clusters around the Rune Archway ridge (matching concept art!)
    const heroClusters: BoulderClusterSpec[] = [
      // Foreground left wedge boulder in wildflower meadow (signature concept art rock)
      { x: -26.8, z: 31.4, mainScale: [2.05, 1.18, 1.55], companions: 3, spread: 2.3, seed: 7001, rotY: 0.48 },
      // Mid-right angled outcrop stones beside the archway slope
      { x: -16.4, z: 29.2, mainScale: [1.85, 1.25, 1.4], companions: 3, spread: 2.2, seed: 7002, rotY: -0.62 },
      // Far-left flanking boulder cluster behind broken pillar
      { x: -29.2, z: 22.8, mainScale: [1.7, 1.15, 1.45], companions: 2, spread: 2.0, seed: 7003, rotY: 1.1 },
      // Path descent turn markers overlooking the valley
      { x: -12.6, z: 21.8, mainScale: [1.55, 0.98, 1.3], companions: 2, spread: 1.9, seed: 7004, rotY: 2.2 },
      { x: -11.4, z: 11.2, mainScale: [1.75, 1.05, 1.45], companions: 3, spread: 2.2, seed: 7005, rotY: 0.85 },
      { x: -1.8, z: 14.5, mainScale: [1.45, 0.92, 1.25], companions: 2, spread: 1.8, seed: 7006, rotY: -1.3 },
      // Path approach bend toward valley bridgehead
      { x: 4.5, z: 9.2, mainScale: [1.8, 1.15, 1.5], companions: 3, spread: 2.3, seed: 7007, rotY: 0.35 },
      { x: 5.8, z: -1.2, mainScale: [1.65, 1.1, 1.4], companions: 2, spread: 2.0, seed: 7008, rotY: 1.9 },
      // Foreground lower-right meadow framing boulder
      { x: -9.5, z: 34.5, mainScale: [1.75, 1.0, 1.4], companions: 2, spread: 2.1, seed: 7009, rotY: -0.4 },
    ];

    for (const c of heroClusters) {
      this.placeBoulderCluster(c, terrain, cliffMaterial);
    }

    // 2. Waterfall plunge-pool boulder groups anchoring the 3 eastern waterfalls
    const plungeClusters: BoulderClusterSpec[] = [
      { x: 35.8, z: 2.4, mainScale: [2.4, 1.65, 2.0], companions: 3, spread: 2.8, seed: 7101 },
      { x: 36.2, z: -6.2, mainScale: [2.6, 1.8, 2.1], companions: 3, spread: 2.9, seed: 7102 },
      { x: 40.5, z: -21.8, mainScale: [2.5, 1.75, 2.1], companions: 3, spread: 2.7, seed: 7103 },
      { x: 40.8, z: -30.2, mainScale: [2.8, 1.95, 2.3], companions: 3, spread: 3.0, seed: 7104 },
      { x: 33.8, z: 14.2, mainScale: [2.1, 1.4, 1.8], companions: 3, spread: 2.4, seed: 7105 },
      { x: 34.5, z: 22.0, mainScale: [2.3, 1.55, 1.9], companions: 2, spread: 2.5, seed: 7106 },
    ];

    for (const c of plungeClusters) {
      this.placeBoulderCluster(c, terrain, cliffMaterial);
    }

    // 3. Curated riverbank boulder clusters along both shorelines of the turquoise river
    const bankRng = mulberry32(8429);
    const bankZStops = [-46, -34, -22, -12, -3, 12, 24, 36, 48];
    for (let i = 0; i < bankZStops.length; i++) {
      const bz = bankZStops[i] + (bankRng() - 0.5) * 4.0;
      const riverX = TerrainSystem.getRiverCenterX(bz);
      const riverW = TerrainSystem.getRiverHalfWidth(bz);

      for (const side of [-1, 1]) {
        // Leave clear space right at the valley bridge crossing (z ≈ 4)
        if (Math.abs(bz - 4) < 7.5) continue;
        // Skip alternating banks so the shoreline rhythm stays natural and painterly
        if ((i + (side > 0 ? 1 : 0)) % 3 === 0) continue;

        const bx = riverX + side * (riverW * (0.94 + bankRng() * 0.28));
        if (Math.abs(bx) > 88) continue;
        const h = terrain.getHeightAt(bx, bz);
        if (h < WATER_LEVEL - 1.4 || h > 16.0) continue;

        const s = lerp(1.15, 2.15, bankRng());
        this.placeBoulderCluster(
          {
            x: bx,
            z: bz,
            mainScale: [s * 1.18, s * 0.78, s],
            companions: 2 + Math.floor(bankRng() * 2),
            spread: s * 1.35,
            seed: 7300 + i * 31 + (side > 0 ? 13 : 0),
          },
          terrain,
          cliffMaterial
        );
      }
    }
  }

  public dispose(): void {
    for (const geo of this.managedGeometries) {
      geo.dispose();
    }
    this.managedGeometries.length = 0;
  }
}
