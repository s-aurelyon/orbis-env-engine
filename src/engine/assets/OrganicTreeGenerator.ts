import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { clamp, lerp, mulberry32, smoothstep } from '../noise';

export type TreeSpecies = 'emerald' | 'autumn' | 'pine' | 'blossom';

/**
 * Asymmetric ellipsoidal foliage cloud specification positioned organically over
 * the sculpted primary & secondary limbs of a procedurally generated tree.
 */
export interface CanopyLobeSpec {
  center: THREE.Vector3;
  radiusX: number;
  radiusY: number;
  radiusZ: number;
  cardCount: number;
  /** Artistic sunlit exposure bias [0..1] (higher on crown domes & outer tips, lower on shaded under-boughs). */
  sunWeight: number;
}

export interface OrganicTreeGeometryResult {
  woodGeometry: THREE.BufferGeometry;
  canopyLobes: CanopyLobeSpec[];
}

interface SplineTubeOptions {
  points: THREE.Vector3[];
  startRadius: number;
  endRadius: number;
  tubularSegments: number;
  radialSegments: number;
  /** Optional smooth root flare multiplier at t = 0 (e.g. 0.45 swells base by +45%). */
  baseFlare?: number;
  /** Number of organic root-fluting ribs around the base circumference. */
  fluteCount?: number;
  /** Subtle bark knobbiness / radial gnarl amplitude [0..0.15]. */
  gnarlAmp?: number;
  /** Starting V texture coordinate for continuous bark UVs across forks. */
  uvVOffset?: number;
  /** Mossiness weight near base / upward surfaces [0..1]. */
  mossBias?: number;
  /** Base ambient occlusion at t = 0 (lower inside root crevices & branch forks). */
  startAo?: number;
  /** Tip ambient occlusion at t = 1. */
  endAo?: number;
  seed: number;
  capEnd?: boolean;
}

/**
 * Builds a twist-free tapered organic wooden tube along a Catmull-Rom spline using
 * parallel-transport (Bishop) frames, continuous arc-length bark UVs, radial gnarl
 * variation, and baked vertex colors (`r = moss`, `g = AO`, `b = sunlit bark edge`).
 */
function buildOrganicSplineTube(opts: SplineTubeOptions): THREE.BufferGeometry {
  const {
    points,
    startRadius,
    endRadius,
    tubularSegments,
    radialSegments,
    baseFlare = 0.0,
    fluteCount = 0,
    gnarlAmp = 0.06,
    uvVOffset = 0.0,
    mossBias = 0.35,
    startAo = 0.55,
    endAo = 0.95,
    seed,
    capEnd = true,
  } = opts;

  const curve = new THREE.CatmullRomCurve3(points, false, 'centripetal', 0.5);
  const rings = tubularSegments + 1;
  const cols = radialSegments + 1;

  // Sample spline positions, tangents & cumulative arc-length
  const spinePts: THREE.Vector3[] = [];
  const tangents: THREE.Vector3[] = [];
  const arcLens: number[] = [0];

  for (let i = 0; i < rings; i++) {
    const t = i / tubularSegments;
    const p = curve.getPointAt(t);
    const tan = curve.getTangentAt(t).normalize();
    spinePts.push(p);
    tangents.push(tan);
    if (i > 0) {
      arcLens.push(arcLens[i - 1] + p.distanceTo(spinePts[i - 1]));
    }
  }

  // Parallel-transport (Bishop) frame propagation guarantees zero Frenet twist flips!
  const normals: THREE.Vector3[] = [];
  const binormals: THREE.Vector3[] = [];

  const t0 = tangents[0];
  const ref = Math.abs(t0.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const b0 = new THREE.Vector3().crossVectors(t0, ref).normalize();
  const n0 = new THREE.Vector3().crossVectors(b0, t0).normalize();
  normals.push(n0);
  binormals.push(b0);

  const stepQuat = new THREE.Quaternion();
  for (let i = 1; i < rings; i++) {
    stepQuat.setFromUnitVectors(tangents[i - 1], tangents[i]);
    const ni = normals[i - 1].clone().applyQuaternion(stepQuat);
    // Re-orthogonalize against current tangent
    ni.addScaledVector(tangents[i], -ni.dot(tangents[i])).normalize();
    const bi = new THREE.Vector3().crossVectors(tangents[i], ni).normalize();
    normals.push(ni);
    binormals.push(bi);
  }

  const sideVertCount = rings * cols;
  const tipCenterIdx = sideVertCount;
  const totalVerts = capEnd ? sideVertCount + 1 : sideVertCount;

  const positions = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const colors = new Float32Array(totalVerts * 3);
  const phase = (seed % 997) * 0.037;

  const vPos = new THREE.Vector3();
  const radialDir = new THREE.Vector3();

  for (let i = 0; i < rings; i++) {
    const t = i / tubularSegments;
    const center = spinePts[i];
    const N = normals[i];
    const B = binormals[i];

    // Smooth non-linear organic taper + optional lower buttress flare
    const taperT = Math.pow(t, 0.86);
    const flare = 1.0 + baseFlare * Math.pow(1.0 - t, 3.2);
    const baseR = lerp(startRadius, endRadius, taperT) * flare;

    // Continuous arc-length V coordinate scaled inversely by average radius for crisp bark grain
    const avgCirc = Math.max(0.45, Math.PI * (startRadius + endRadius));
    const vCoord = uvVOffset + arcLens[i] / Math.max(0.85, avgCirc * 0.72);

    for (let j = 0; j < cols; j++) {
      const uFrac = j / radialSegments;
      const theta = uFrac * Math.PI * 2;
      const ct = Math.cos(theta);
      const st = Math.sin(theta);

      radialDir.set(0, 0, 0).addScaledVector(N, ct).addScaledVector(B, st);

      // Organic bark gnarl + lower buttress fluting
      const gnarl =
        1.0 +
        gnarlAmp *
          (Math.sin(theta * 2.0 + t * 5.2 + phase) * 0.55 +
            Math.cos(theta * 3.0 - t * 8.4 + phase * 1.7) * 0.45);
      const flute =
        fluteCount > 0
          ? 1.0 + Math.pow(1.0 - t, 2.6) * 0.16 * Math.cos(theta * fluteCount + phase)
          : 1.0;

      const r = Math.max(0.015, baseR * gnarl * flute);
      vPos.copy(center).addScaledVector(radialDir, r);

      const idx = i * cols + j;
      positions[idx * 3 + 0] = vPos.x;
      positions[idx * 3 + 1] = vPos.y;
      positions[idx * 3 + 2] = vPos.z;

      uvs[idx * 2 + 0] = uFrac * Math.max(1.0, Math.round(startRadius * 3.2));
      uvs[idx * 2 + 1] = vCoord;

      // Vertex colors: R = moss (root collar + upward bough tops), G = AO, B = sunlit upper bark
      const upDot = clamp(radialDir.y, -1, 1);
      const rootMoss = (1.0 - smoothstep(0.0, 0.32, t)) * mossBias;
      const topBarkMoss = smoothstep(0.48, 0.88, upDot) * mossBias * 0.65;
      const moss = clamp(Math.max(rootMoss, topBarkMoss), 0, 1);

      const ao = clamp(lerp(startAo, endAo, smoothstep(0.0, 0.45, t)) * lerp(0.76, 1.0, upDot * 0.5 + 0.5), 0.2, 1.0);
      const edge = clamp(smoothstep(0.15, 0.85, upDot) * (0.35 + 0.45 * t), 0, 1);

      colors[idx * 3 + 0] = moss;
      colors[idx * 3 + 1] = ao;
      colors[idx * 3 + 2] = edge;
    }
  }

  // Build outward-facing CCW triangles: (N, B, T) is right-handed => (a, b, c) & (b, d, c)
  const indices: number[] = [];
  for (let i = 0; i < tubularSegments; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = i * cols + j;
      const b = a + 1;
      const c = (i + 1) * cols + j;
      const d = c + 1;
      indices.push(a, b, c);
      indices.push(b, d, c);
    }
  }

  if (capEnd) {
    const tip = spinePts[rings - 1];
    positions[tipCenterIdx * 3 + 0] = tip.x;
    positions[tipCenterIdx * 3 + 1] = tip.y;
    positions[tipCenterIdx * 3 + 2] = tip.z;
    uvs[tipCenterIdx * 2 + 0] = 0.5;
    uvs[tipCenterIdx * 2 + 1] = uvVOffset + arcLens[rings - 1];
    colors[tipCenterIdx * 3 + 0] = 0.1;
    colors[tipCenterIdx * 3 + 1] = endAo;
    colors[tipCenterIdx * 3 + 2] = 0.5;

    const lastRing = (rings - 1) * cols;
    for (let j = 0; j < radialSegments; j++) {
      indices.push(tipCenterIdx, lastRing + j, lastRing + j + 1);
    }
  }

  const indexed = new THREE.BufferGeometry();
  indexed.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  indexed.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  indexed.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  indexed.setIndex(indices);
  indexed.computeVertexNormals();

  // Convert to non-indexed so `mergeGeometries` merges all roots/trunks/branches cleanly
  const nonIndexed = indexed.toNonIndexed();
  indexed.dispose();
  return nonIndexed;
}

/**
 * Builds 4..6 flared buttress root fingers radiating from the lower trunk collar and
 * gripping firmly below `y = 0` so trees sit naturally even on steep highland slopes.
 */
function buildButtressRoots(
  trunkCurve: THREE.CatmullRomCurve3,
  baseRadius: number,
  rootCount: number,
  scale: number,
  rng: () => number,
  seed: number
): THREE.BufferGeometry[] {
  const roots: THREE.BufferGeometry[] = [];
  const angleOffset = rng() * Math.PI * 2;

  for (let i = 0; i < rootCount; i++) {
    const ang = angleOffset + (i / rootCount) * Math.PI * 2 + (rng() - 0.5) * 0.42;
    const dirX = Math.cos(ang);
    const dirZ = Math.sin(ang);
    const perpX = -dirZ;
    const perpZ = dirX;

    const attachT = 0.14 + rng() * 0.08;
    const attachPt = trunkCurve.getPointAt(attachT);
    const reach = (1.15 + rng() * 0.65) * scale * (baseRadius / (0.48 * scale));
    const wiggle = (rng() - 0.5) * 0.32 * scale;

    // Root emerges embedded inside lower trunk, arches cleanly outward, and plunges underground
    const p0 = new THREE.Vector3(
      attachPt.x + dirX * baseRadius * 0.25,
      attachPt.y,
      attachPt.z + dirZ * baseRadius * 0.25
    );
    const p1 = new THREE.Vector3(
      attachPt.x + dirX * (baseRadius * 0.85 + reach * 0.32) + perpX * wiggle * 0.4,
      attachPt.y * 0.48,
      attachPt.z + dirZ * (baseRadius * 0.85 + reach * 0.32) + perpZ * wiggle * 0.4
    );
    const p2 = new THREE.Vector3(
      attachPt.x + dirX * (baseRadius * 0.95 + reach * 0.72) + perpX * wiggle,
      0.04 * scale,
      attachPt.z + dirZ * (baseRadius * 0.95 + reach * 0.72) + perpZ * wiggle
    );
    const p3 = new THREE.Vector3(
      attachPt.x + dirX * (baseRadius + reach) + perpX * wiggle * 1.15,
      -0.55 * scale,
      attachPt.z + dirZ * (baseRadius + reach) + perpZ * wiggle * 1.15
    );

    roots.push(
      buildOrganicSplineTube({
        points: [p0, p1, p2, p3],
        startRadius: baseRadius * (0.46 + rng() * 0.12),
        endRadius: baseRadius * 0.11,
        tubularSegments: 6,
        radialSegments: 6,
        gnarlAmp: 0.09,
        mossBias: 0.72,
        startAo: 0.42,
        endAo: 0.28,
        seed: seed + i * 41,
        capEnd: true,
      })
    );
  }

  return roots;
}

/**
 * Helper to generate a gnarled secondary limb forking smoothly off a primary bough spline.
 */
function buildSecondaryLimb(
  parentCurve: THREE.CatmullRomCurve3,
  forkT: number,
  parentRadiusAtFork: number,
  sideSign: number,
  length: number,
  upLift: number,
  droopTip: number,
  scale: number,
  rng: () => number,
  seed: number
): { geometry: THREE.BufferGeometry; tip: THREE.Vector3 } {
  const origin = parentCurve.getPointAt(forkT);
  const parentTan = parentCurve.getTangentAt(forkT).normalize();

  // Horizontal side vector perpendicular to parent bough direction
  const side = new THREE.Vector3(-parentTan.z, 0, parentTan.x);
  if (side.lengthSq() < 0.01) side.set(1, 0, 0);
  side.normalize().multiplyScalar(sideSign);

  const yawBlend = 0.55 + rng() * 0.35;
  const dir = new THREE.Vector3()
    .addScaledVector(parentTan, 0.72)
    .addScaledVector(side, yawBlend)
    .setY(parentTan.y * 0.5 + upLift)
    .normalize();

  // Slight organic gnarled bend mid-limb
  const bendDir = new THREE.Vector3(-dir.z, 0.25, dir.x).normalize();
  const bendAmt = (rng() - 0.5) * 0.42 * length;

  const p0 = origin.clone().addScaledVector(parentTan, -parentRadiusAtFork * 0.35);
  const p1 = origin
    .clone()
    .addScaledVector(dir, length * 0.42)
    .addScaledVector(bendDir, bendAmt * 0.65);
  p1.y += 0.14 * scale;

  const p2 = origin
    .clone()
    .addScaledVector(dir, length * 0.78)
    .addScaledVector(bendDir, bendAmt);
  p2.y += (upLift * 0.25 - droopTip * 0.35) * scale;

  const p3 = origin
    .clone()
    .addScaledVector(dir, length)
    .addScaledVector(bendDir, bendAmt * 0.75);
  p3.y -= droopTip * scale;

  const geometry = buildOrganicSplineTube({
    points: [p0, p1, p2, p3],
    startRadius: Math.max(0.05 * scale, parentRadiusAtFork * 0.68),
    endRadius: Math.max(0.025 * scale, parentRadiusAtFork * 0.22),
    tubularSegments: 6,
    radialSegments: 5,
    gnarlAmp: 0.08,
    mossBias: 0.22,
    startAo: 0.62,
    endAo: 0.96,
    seed,
    capEnd: true,
  });

  return { geometry, tip: p3 };
}

/**
 * Builds a Mondstadt Highland Oak (`emerald`): broad, sweeping windswept silhouette with
 * dramatic lower bough overhangs & airy sunlit crown tiers (matching the hero foreground
 * oak on the left of `concept_sunlit_highlands.jpg`).
 */
function buildEmeraldOak(scale: number, seed: number): OrganicTreeGeometryResult {
  const rng = mulberry32(seed ^ 0x1a2b3c);
  const woodParts: THREE.BufferGeometry[] = [];
  const canopyLobes: CanopyLobeSpec[] = [];

  const trunkH = 5.45 * scale;
  const baseR = 0.52 * scale;
  const topR = 0.24 * scale;
  const sweepAng = rng() * Math.PI * 2;
  const sx = Math.cos(sweepAng);
  const sz = Math.sin(sweepAng);

  // Gnarled, gently sweeping S-curved oak trunk (starts below y=0 for seamless grounding)
  const trunkPts = [
    new THREE.Vector3(0, -0.45 * scale, 0),
    new THREE.Vector3(sx * 0.22 * scale, trunkH * 0.28, sz * 0.22 * scale),
    new THREE.Vector3(sx * 0.58 * scale, trunkH * 0.62, sz * 0.48 * scale),
    new THREE.Vector3(sx * 0.35 * scale, trunkH * 0.88, sz * 0.28 * scale),
    new THREE.Vector3(sx * 0.22 * scale, trunkH, sz * 0.16 * scale),
  ];
  const trunkCurve = new THREE.CatmullRomCurve3(trunkPts, false, 'centripetal', 0.5);

  woodParts.push(
    buildOrganicSplineTube({
      points: trunkPts,
      startRadius: baseR,
      endRadius: topR,
      tubularSegments: 12,
      radialSegments: 9,
      baseFlare: 0.42,
      fluteCount: 5,
      gnarlAmp: 0.075,
      mossBias: 0.58,
      startAo: 0.42,
      endAo: 0.9,
      seed: seed + 1,
      capEnd: true,
    })
  );

  // 5 flared buttress root fingers gripping the ground
  woodParts.push(...buildButtressRoots(trunkCurve, baseR, 5, scale, rng, seed + 100));

  // 5 sweeping primary boughs + 11 secondary gnarled limbs
  const primaryCount = 5;
  const startAngle = rng() * Math.PI * 2;

  for (let b = 0; b < primaryCount; b++) {
    const isLowerOverhang = b < 2;
    const isHeroCrownArm = b === primaryCount - 1;
    const ang = startAngle + (b / primaryCount) * Math.PI * 2 + (rng() - 0.5) * 0.38;
    const dx = Math.cos(ang);
    const dz = Math.sin(ang);

    const forkT = isLowerOverhang
      ? 0.58 + rng() * 0.1
      : isHeroCrownArm
        ? 0.92
        : 0.74 + rng() * 0.14;
    const forkPt = trunkCurve.getPointAt(forkT);
    const boughLen = (isLowerOverhang ? 3.85 + rng() * 0.85 : 2.95 + rng() * 0.75) * scale;
    const bStartR = lerp(baseR, topR, forkT) * (isLowerOverhang ? 0.68 : 0.62);
    const bEndR = bStartR * 0.26;

    // Dramatic sweeping oak gesture: arches outward, slight mid-droop, then lifts toward sunlight!
    const p0 = forkPt.clone().add(new THREE.Vector3(-dx * bStartR * 0.4, -0.08 * scale, -dz * bStartR * 0.4));
    const p1 = forkPt.clone().add(new THREE.Vector3(dx * boughLen * 0.38, (isLowerOverhang ? 0.55 : 0.95) * scale, dz * boughLen * 0.38));
    const p2 = forkPt.clone().add(new THREE.Vector3(dx * boughLen * 0.74, (isLowerOverhang ? 0.62 : 1.55) * scale, dz * boughLen * 0.74));
    const p3 = forkPt.clone().add(new THREE.Vector3(dx * boughLen, (isLowerOverhang ? 1.15 : 2.15) * scale, dz * boughLen));

    const boughCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3], false, 'centripetal', 0.5);
    woodParts.push(
      buildOrganicSplineTube({
        points: [p0, p1, p2, p3],
        startRadius: bStartR,
        endRadius: bEndR,
        tubularSegments: 8,
        radialSegments: 7,
        gnarlAmp: 0.08,
        mossBias: 0.42,
        startAo: 0.55,
        endAo: 0.92,
        seed: seed + 200 + b * 17,
        capEnd: true,
      })
    );

    // Primary bough foliage cloud (broad horizontal oak overhang!)
    canopyLobes.push({
      center: p3.clone().add(new THREE.Vector3(dx * 0.35 * scale, 0.55 * scale, dz * 0.35 * scale)),
      radiusX: (isLowerOverhang ? 2.65 : 2.25) * scale,
      radiusY: (isLowerOverhang ? 1.48 : 1.62) * scale,
      radiusZ: (isLowerOverhang ? 2.45 : 2.15) * scale,
      cardCount: isLowerOverhang ? 9 : 8,
      sunWeight: isLowerOverhang ? 0.62 : 0.84,
    });

    // 2..3 secondary gnarled limbs per primary bough (11 total)
    const secCount = b === 0 ? 3 : 2;
    for (let s = 0; s < secCount; s++) {
      const sForkT = lerp(0.42, 0.78, s / Math.max(1, secCount - 1));
      const sideSign = s % 2 === 0 ? 1 : -1;
      const limb = buildSecondaryLimb(
        boughCurve,
        sForkT,
        lerp(bStartR, bEndR, sForkT),
        sideSign,
        (1.45 + rng() * 0.65) * scale,
        isLowerOverhang ? 0.32 : 0.55,
        0.05,
        scale,
        rng,
        seed + 400 + b * 29 + s * 7
      );
      woodParts.push(limb.geometry);

      // Add asymmetric companion cloud puffs on outer secondary limbs
      if (s === 0 || isLowerOverhang) {
        canopyLobes.push({
          center: limb.tip.clone().add(new THREE.Vector3(0, 0.38 * scale, 0)),
          radiusX: (1.75 + rng() * 0.35) * scale,
          radiusY: (1.15 + rng() * 0.25) * scale,
          radiusZ: (1.65 + rng() * 0.35) * scale,
          cardCount: 5,
          sunWeight: isLowerOverhang ? 0.52 : 0.76,
        });
      }
    }
  }

  // Grand sunlit upper oak crown dome + secondary airy upper tier
  const topPt = trunkCurve.getPointAt(1.0);
  canopyLobes.push({
    center: topPt.clone().add(new THREE.Vector3(sx * 0.35 * scale, 2.25 * scale, sz * 0.25 * scale)),
    radiusX: 3.15 * scale,
    radiusY: 2.05 * scale,
    radiusZ: 2.85 * scale,
    cardCount: 13,
    sunWeight: 1.0,
  });
  canopyLobes.push({
    center: topPt.clone().add(new THREE.Vector3(-sx * 1.1 * scale, 1.65 * scale, -sz * 0.85 * scale)),
    radiusX: 2.25 * scale,
    radiusY: 1.48 * scale,
    radiusZ: 2.15 * scale,
    cardCount: 8,
    sunWeight: 0.9,
  });

  const merged = mergeGeometries(woodParts, false);
  for (const p of woodParts) p.dispose();
  if (!merged) throw new Error('OrganicTreeGenerator: failed to merge emerald oak geometry');
  merged.computeBoundingSphere();
  merged.computeBoundingBox();

  return { woodGeometry: merged, canopyLobes };
}

/**
 * Builds a Liyue Golden Maple (`autumn`): sculptural leaning windswept trunk with
 * tiered horizontal pagoda-like golden canopies.
 */
function buildAutumnMaple(scale: number, seed: number): OrganicTreeGeometryResult {
  const rng = mulberry32(seed ^ 0x4d5e6f);
  const woodParts: THREE.BufferGeometry[] = [];
  const canopyLobes: CanopyLobeSpec[] = [];

  const trunkH = 5.15 * scale;
  const baseR = 0.46 * scale;
  const topR = 0.18 * scale;
  const leanAng = rng() * Math.PI * 2;
  const lx = Math.cos(leanAng);
  const lz = Math.sin(leanAng);
  const px = -lz;
  const pz = lx;

  // Expressive sculptural leaning S-curved Liyue maple trunk
  const trunkPts = [
    new THREE.Vector3(0, -0.45 * scale, 0),
    new THREE.Vector3(lx * 0.45 * scale, trunkH * 0.26, lz * 0.45 * scale),
    new THREE.Vector3((lx * 1.15 + px * 0.25) * scale, trunkH * 0.56, (lz * 1.15 + pz * 0.25) * scale),
    new THREE.Vector3((lx * 1.45 - px * 0.15) * scale, trunkH * 0.82, (lz * 1.45 - pz * 0.15) * scale),
    new THREE.Vector3(lx * 1.28 * scale, trunkH, lz * 1.28 * scale),
  ];
  const trunkCurve = new THREE.CatmullRomCurve3(trunkPts, false, 'centripetal', 0.5);

  woodParts.push(
    buildOrganicSplineTube({
      points: trunkPts,
      startRadius: baseR,
      endRadius: topR,
      tubularSegments: 12,
      radialSegments: 8,
      baseFlare: 0.4,
      fluteCount: 5,
      gnarlAmp: 0.085,
      mossBias: 0.46,
      startAo: 0.44,
      endAo: 0.92,
      seed: seed + 11,
      capEnd: true,
    })
  );

  woodParts.push(...buildButtressRoots(trunkCurve, baseR, 5, scale, rng, seed + 120));

  // 5 horizontal pagoda-tiered primary boughs + 10 secondary sweeping limbs
  const tierDefs = [
    { forkT: 0.52, angleOff: 0.15, len: 3.65, rise: 0.28, lobeR: 2.55, lobeY: 0.98, cards: 14, sun: 0.58 },
    { forkT: 0.64, angleOff: 2.25, len: 3.25, rise: 0.36, lobeR: 2.35, lobeY: 0.92, cards: 13, sun: 0.68 },
    { forkT: 0.74, angleOff: -1.85, len: 3.10, rise: 0.45, lobeR: 2.25, lobeY: 0.90, cards: 12, sun: 0.78 },
    { forkT: 0.84, angleOff: 0.85, len: 2.65, rise: 0.62, lobeR: 2.10, lobeY: 0.88, cards: 12, sun: 0.88 },
    { forkT: 0.94, angleOff: -0.65, len: 2.20, rise: 0.85, lobeR: 2.05, lobeY: 0.86, cards: 11, sun: 0.94 },
  ];

  for (let b = 0; b < tierDefs.length; b++) {
    const td = tierDefs[b];
    const ang = leanAng + td.angleOff + (rng() - 0.5) * 0.25;
    const dx = Math.cos(ang);
    const dz = Math.sin(ang);

    const forkPt = trunkCurve.getPointAt(td.forkT);
    const bLen = td.len * scale;
    const bStartR = lerp(baseR, topR, td.forkT) * 0.65;
    const bEndR = bStartR * 0.24;

    // Graceful horizontal maple pad sweep (slight dip then crisp upturned pagoda tip)
    const p0 = forkPt.clone().add(new THREE.Vector3(-dx * bStartR * 0.35, -0.05 * scale, -dz * bStartR * 0.35));
    const p1 = forkPt.clone().add(new THREE.Vector3(dx * bLen * 0.40, td.rise * 0.35 * scale, dz * bLen * 0.40));
    const p2 = forkPt.clone().add(new THREE.Vector3(dx * bLen * 0.76, (td.rise * 0.55 - 0.12) * scale, dz * bLen * 0.76));
    const p3 = forkPt.clone().add(new THREE.Vector3(dx * bLen, (td.rise + 0.14) * scale, dz * bLen));

    const bCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3], false, 'centripetal', 0.5);
    woodParts.push(
      buildOrganicSplineTube({
        points: [p0, p1, p2, p3],
        startRadius: bStartR,
        endRadius: bEndR,
        tubularSegments: 8,
        radialSegments: 6,
        gnarlAmp: 0.08,
        mossBias: 0.35,
        startAo: 0.56,
        endAo: 0.94,
        seed: seed + 240 + b * 19,
        capEnd: true,
      })
    );

    // Sleek horizontal pagoda-tier golden maple canopy pad
    canopyLobes.push({
      center: p3.clone().add(new THREE.Vector3(dx * 0.22 * scale, 0.42 * scale, dz * 0.22 * scale)),
      radiusX: td.lobeR * scale,
      radiusY: td.lobeY * scale,
      radiusZ: td.lobeR * 0.9 * scale,
      cardCount: td.cards,
      sunWeight: td.sun,
    });

    // 2 horizontal fanning secondary limbs per primary bough (10 total)
    for (let s = 0; s < 2; s++) {
      const sForkT = s === 0 ? 0.46 : 0.72;
      const limb = buildSecondaryLimb(
        bCurve,
        sForkT,
        lerp(bStartR, bEndR, sForkT),
        s === 0 ? 1 : -1,
        (1.35 + rng() * 0.45) * scale,
        0.16,
        0.04,
        scale,
        rng,
        seed + 500 + b * 23 + s * 9
      );
      woodParts.push(limb.geometry);

      if (s === 0 && b < 3) {
        canopyLobes.push({
          center: limb.tip.clone().add(new THREE.Vector3(0, 0.34 * scale, 0)),
          radiusX: 1.75 * scale,
          radiusY: 0.78 * scale,
          radiusZ: 1.62 * scale,
          cardCount: 8,
          sunWeight: td.sun * 0.92,
        });
      }
    }
  }

  // Crowning golden pagoda canopy tier atop the leaning apex
  const apex = trunkCurve.getPointAt(1.0);
  canopyLobes.push({
    center: apex.clone().add(new THREE.Vector3(lx * 0.3 * scale, 1.25 * scale, lz * 0.3 * scale)),
    radiusX: 2.75 * scale,
    radiusY: 1.18 * scale,
    radiusZ: 2.55 * scale,
    cardCount: 16,
    sunWeight: 1.0,
  });

  const merged = mergeGeometries(woodParts, false);
  for (const p of woodParts) p.dispose();
  if (!merged) throw new Error('OrganicTreeGenerator: failed to merge autumn maple geometry');
  merged.computeBoundingSphere();
  merged.computeBoundingBox();

  return { woodGeometry: merged, canopyLobes };
}

/**
 * Builds a Graceful Sweeping Alpine Conifer (`pine`): tall slightly curved tapered trunk
 * with layered upswept bough fans and cascading alpine needle shelves.
 */
function buildAlpinePine(scale: number, seed: number): OrganicTreeGeometryResult {
  const rng = mulberry32(seed ^ 0x7b8c9d);
  const woodParts: THREE.BufferGeometry[] = [];
  const canopyLobes: CanopyLobeSpec[] = [];

  const trunkH = 8.65 * scale;
  const baseR = 0.38 * scale;
  const topR = 0.055 * scale;
  const curveAng = rng() * Math.PI * 2;
  const cx = Math.cos(curveAng);
  const cz = Math.sin(curveAng);

  // Tall proud gently-curved conifer trunk
  const trunkPts = [
    new THREE.Vector3(0, -0.45 * scale, 0),
    new THREE.Vector3(cx * 0.14 * scale, trunkH * 0.25, cz * 0.14 * scale),
    new THREE.Vector3(cx * 0.28 * scale, trunkH * 0.55, cz * 0.28 * scale),
    new THREE.Vector3(cx * 0.16 * scale, trunkH * 0.80, cz * 0.16 * scale),
    new THREE.Vector3(cx * 0.08 * scale, trunkH, cz * 0.08 * scale),
  ];
  const trunkCurve = new THREE.CatmullRomCurve3(trunkPts, false, 'centripetal', 0.5);

  woodParts.push(
    buildOrganicSplineTube({
      points: trunkPts,
      startRadius: baseR,
      endRadius: topR,
      tubularSegments: 14,
      radialSegments: 8,
      baseFlare: 0.38,
      fluteCount: 4,
      gnarlAmp: 0.055,
      mossBias: 0.42,
      startAo: 0.45,
      endAo: 0.94,
      seed: seed + 21,
      capEnd: true,
    })
  );

  woodParts.push(...buildButtressRoots(trunkCurve, baseR, 4, scale, rng, seed + 140));

  // 6 primary upswept alpine conifer boughs arranged across layered spiral tiers + 12 secondary fan shoots
  const primaryCount = 6;
  const baseAng = rng() * Math.PI * 2;

  for (let b = 0; b < primaryCount; b++) {
    const tierFrac = b / (primaryCount - 1); // 0 bottom skirt .. 1 upper tier
    const forkT = lerp(0.32, 0.78, tierFrac);
    const forkPt = trunkCurve.getPointAt(forkT);
    const ang = baseAng + b * 2.18 + (rng() - 0.5) * 0.28; // Golden-spiral spacing
    const dx = Math.cos(ang);
    const dz = Math.sin(ang);

    const bLen = lerp(2.85, 1.35, tierFrac) * scale;
    const bStartR = lerp(baseR * 0.48, topR * 1.45, tierFrac);
    const bEndR = bStartR * 0.22;

    // Classic alpine conifer swoop: dips gracefully downward under snow weight then sweeps UP at tip!
    const p0 = forkPt.clone().add(new THREE.Vector3(-dx * bStartR * 0.3, 0, -dz * bStartR * 0.3));
    const p1 = forkPt.clone().add(new THREE.Vector3(dx * bLen * 0.38, -0.32 * scale * (1.0 - tierFrac * 0.5), dz * bLen * 0.38));
    const p2 = forkPt.clone().add(new THREE.Vector3(dx * bLen * 0.74, -0.18 * scale * (1.0 - tierFrac * 0.6), dz * bLen * 0.74));
    const p3 = forkPt.clone().add(new THREE.Vector3(dx * bLen, 0.28 * scale, dz * bLen));

    const bCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3], false, 'centripetal', 0.5);
    woodParts.push(
      buildOrganicSplineTube({
        points: [p0, p1, p2, p3],
        startRadius: bStartR,
        endRadius: bEndR,
        tubularSegments: 7,
        radialSegments: 5,
        gnarlAmp: 0.06,
        mossBias: 0.24,
        startAo: 0.52,
        endAo: 0.9,
        seed: seed + 280 + b * 13,
        capEnd: true,
      })
    );

    // Sweeping upswept bough fan lobe
    const fanR = lerp(2.15, 1.25, tierFrac) * scale;
    canopyLobes.push({
      center: p2.clone().lerp(p3, 0.65).add(new THREE.Vector3(0, 0.32 * scale, 0)),
      radiusX: fanR,
      radiusY: fanR * 0.52,
      radiusZ: fanR * 0.92,
      cardCount: Math.round(lerp(11, 7, tierFrac)),
      sunWeight: lerp(0.45, 0.88, tierFrac),
    });

    // 2 fanning lateral shoots per bough (12 total secondary limbs)
    for (let s = 0; s < 2; s++) {
      const limb = buildSecondaryLimb(
        bCurve,
        s === 0 ? 0.42 : 0.68,
        lerp(bStartR, bEndR, s === 0 ? 0.42 : 0.68),
        s === 0 ? 1 : -1,
        bLen * 0.48,
        0.18,
        -0.14, // Slightly upswept shoot tips!
        scale,
        rng,
        seed + 560 + b * 19 + s * 5
      );
      woodParts.push(limb.geometry);
    }
  }

  // Layered central conifer crown tiers tapering crisply to a sunlit alpine spire!
  const crownTiers = [
    { t: 0.44, rx: 2.75, ry: 1.15, rz: 2.65, cards: 13, sun: 0.55 },
    { t: 0.64, rx: 2.25, ry: 1.05, rz: 2.15, cards: 11, sun: 0.72 },
    { t: 0.84, rx: 1.55, ry: 0.95, rz: 1.50, cards: 9, sun: 0.88 },
    { t: 1.02, rx: 0.92, ry: 1.05, rz: 0.92, cards: 7, sun: 1.0 },
  ];
  for (const tier of crownTiers) {
    const pt = trunkCurve.getPointAt(clamp(tier.t, 0, 1));
    const extraY = tier.t > 1 ? (tier.t - 1) * trunkH : 0;
    canopyLobes.push({
      center: pt.clone().add(new THREE.Vector3(0, extraY + 0.35 * scale, 0)),
      radiusX: tier.rx * scale,
      radiusY: tier.ry * scale,
      radiusZ: tier.rz * scale,
      cardCount: tier.cards,
      sunWeight: tier.sun,
    });
  }

  const merged = mergeGeometries(woodParts, false);
  for (const p of woodParts) p.dispose();
  if (!merged) throw new Error('OrganicTreeGenerator: failed to merge alpine pine geometry');
  merged.computeBoundingSphere();
  merged.computeBoundingBox();

  return { woodGeometry: merged, canopyLobes };
}

/**
 * Builds an Elegant Spreading Shrine Sakura (`blossom`): low-forking leaning gnarled trunk
 * with sweeping overarching umbrella arms and cascading petal-cloud tiers.
 */
function buildShrineSakura(scale: number, seed: number): OrganicTreeGeometryResult {
  const rng = mulberry32(seed ^ 0x91a2b3);
  const woodParts: THREE.BufferGeometry[] = [];
  const canopyLobes: CanopyLobeSpec[] = [];

  const trunkH = 4.45 * scale;
  const baseR = 0.48 * scale;
  const topR = 0.22 * scale;
  const leanAng = rng() * Math.PI * 2;
  const lx = Math.cos(leanAng);
  const lz = Math.sin(leanAng);

  // Expressive gnarled leaning shrine sakura trunk
  const trunkPts = [
    new THREE.Vector3(0, -0.45 * scale, 0),
    new THREE.Vector3(lx * 0.38 * scale, trunkH * 0.30, lz * 0.38 * scale),
    new THREE.Vector3(lx * 0.88 * scale, trunkH * 0.65, lz * 0.88 * scale),
    new THREE.Vector3(lx * 0.68 * scale, trunkH, lz * 0.68 * scale),
  ];
  const trunkCurve = new THREE.CatmullRomCurve3(trunkPts, false, 'centripetal', 0.5);

  woodParts.push(
    buildOrganicSplineTube({
      points: trunkPts,
      startRadius: baseR,
      endRadius: topR,
      tubularSegments: 11,
      radialSegments: 8,
      baseFlare: 0.44,
      fluteCount: 5,
      gnarlAmp: 0.085,
      mossBias: 0.52,
      startAo: 0.44,
      endAo: 0.9,
      seed: seed + 31,
      capEnd: true,
    })
  );

  woodParts.push(...buildButtressRoots(trunkCurve, baseR, 5, scale, rng, seed + 160));

  // 5 spreading overarching sakura boughs + 12 cascading secondary limbs
  const primaryCount = 5;
  const startAng = leanAng + 0.35;

  for (let b = 0; b < primaryCount; b++) {
    const ang = startAng + (b / primaryCount) * Math.PI * 2 + (rng() - 0.5) * 0.32;
    const dx = Math.cos(ang);
    const dz = Math.sin(ang);
    const forkT = lerp(0.56, 0.94, b / (primaryCount - 1));
    const forkPt = trunkCurve.getPointAt(forkT);
    const bLen = (3.35 + rng() * 0.95) * scale;
    const bStartR = lerp(baseR, topR, forkT) * 0.66;
    const bEndR = bStartR * 0.22;

    // Iconic sakura umbrella arch: rises gracefully then sweeps wide and gently cascades at tip!
    const p0 = forkPt.clone().add(new THREE.Vector3(-dx * bStartR * 0.35, -0.06 * scale, -dz * bStartR * 0.35));
    const p1 = forkPt.clone().add(new THREE.Vector3(dx * bLen * 0.35, 1.15 * scale, dz * bLen * 0.35));
    const p2 = forkPt.clone().add(new THREE.Vector3(dx * bLen * 0.74, 1.55 * scale, dz * bLen * 0.74));
    const p3 = forkPt.clone().add(new THREE.Vector3(dx * bLen, 1.12 * scale, dz * bLen));

    const bCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3], false, 'centripetal', 0.5);
    woodParts.push(
      buildOrganicSplineTube({
        points: [p0, p1, p2, p3],
        startRadius: bStartR,
        endRadius: bEndR,
        tubularSegments: 8,
        radialSegments: 6,
        gnarlAmp: 0.08,
        mossBias: 0.38,
        startAo: 0.56,
        endAo: 0.94,
        seed: seed + 320 + b * 23,
        capEnd: true,
      })
    );

    // Wide cascading petal-cloud tier draping off the arched bough
    canopyLobes.push({
      center: p2.clone().lerp(p3, 0.7).add(new THREE.Vector3(dx * 0.3 * scale, 0.35 * scale, dz * 0.3 * scale)),
      radiusX: (2.45 + rng() * 0.35) * scale,
      radiusY: (1.35 + rng() * 0.22) * scale,
      radiusZ: (2.35 + rng() * 0.35) * scale,
      cardCount: 10,
      sunWeight: lerp(0.68, 0.92, b / (primaryCount - 1)),
    });

    // 2..3 cascading weeping sakura secondary limbs per primary bough (12 total)
    const secCount = b < 2 ? 3 : 2;
    for (let s = 0; s < secCount; s++) {
      const sForkT = lerp(0.42, 0.80, s / Math.max(1, secCount - 1));
      const limb = buildSecondaryLimb(
        bCurve,
        sForkT,
        lerp(bStartR, bEndR, sForkT),
        s % 2 === 0 ? 1 : -1,
        (1.45 + rng() * 0.55) * scale,
        0.25,
        0.38, // Graceful downward cascade at outer sakura branch tips!
        scale,
        rng,
        seed + 620 + b * 31 + s * 11
      );
      woodParts.push(limb.geometry);

      if (s === secCount - 1) {
        canopyLobes.push({
          center: limb.tip.clone().add(new THREE.Vector3(0, 0.22 * scale, 0)),
          radiusX: 1.75 * scale,
          radiusY: 1.15 * scale,
          radiusZ: 1.65 * scale,
          cardCount: 6,
          sunWeight: 0.64,
        });
      }
    }
  }

  // Luminous upper sakura petal-cloud dome crowning the shrine tree
  const apex = trunkCurve.getPointAt(1.0);
  canopyLobes.push({
    center: apex.clone().add(new THREE.Vector3(lx * 0.35 * scale, 2.05 * scale, lz * 0.35 * scale)),
    radiusX: 3.05 * scale,
    radiusY: 1.72 * scale,
    radiusZ: 2.95 * scale,
    cardCount: 14,
    sunWeight: 1.0,
  });

  const merged = mergeGeometries(woodParts, false);
  for (const p of woodParts) p.dispose();
  if (!merged) throw new Error('OrganicTreeGenerator: failed to merge shrine sakura geometry');
  merged.computeBoundingSphere();
  merged.computeBoundingBox();

  return { woodGeometry: merged, canopyLobes };
}

/**
 * Procedural Catmull-Rom Spline Multi-Level Branching Tree Geometry Builder.
 *
 * Generates a single merged, draw-call-optimized `woodGeometry` (flared buttress roots +
 * gnarled sweeping tapered trunk + 4..6 primary forking boughs + 8..14 secondary limbs)
 * with continuous bark UVs and baked AO/moss vertex colors, paired with asymmetric
 * species-tailored `canopyLobes` for spherical-normal foliage card scattering.
 */
export function buildOrganicTreeGeometry(
  species: TreeSpecies,
  scale: number,
  seed: number
): OrganicTreeGeometryResult {
  const safeScale = Math.max(0.25, scale);
  switch (species) {
    case 'emerald':
      return buildEmeraldOak(safeScale, seed);
    case 'autumn':
      return buildAutumnMaple(safeScale, seed);
    case 'pine':
      return buildAlpinePine(safeScale, seed);
    case 'blossom':
      return buildShrineSakura(safeScale, seed);
  }
}
