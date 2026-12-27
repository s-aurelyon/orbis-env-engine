import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { clamp, lerp, mulberry32, smoothstep } from '../noise';
import { TerrainSystem, WATER_LEVEL } from '../TerrainSystem';

/**
 * Normalizes a BufferGeometry to non-indexed form with guaranteed `position`, `normal`,
 * `uv`, and `color` attributes so `mergeGeometries` always succeeds reliably.
 */
function normalizeGeometryForMerge(
  raw: THREE.BufferGeometry,
  options?: {
    uvScale?: number;
    useBoxUv?: boolean;
    mossStrength?: number;
    baseAo?: number;
    edgeBoost?: number;
    yMin?: number;
    yMax?: number;
  }
): THREE.BufferGeometry {
  const geo = raw.index ? raw.toNonIndexed() : raw.clone();
  if (!geo.attributes.normal) {
    geo.computeVertexNormals();
  }

  // Strip any unexpected extra attributes so merged buffers share identical schemas
  for (const key of Object.keys(geo.attributes)) {
    if (key !== 'position' && key !== 'normal' && key !== 'uv' && key !== 'color') {
      geo.deleteAttribute(key);
    }
  }

  const pos = geo.attributes.position as THREE.BufferAttribute;
  const norm = geo.attributes.normal as THREE.BufferAttribute;
  const count = pos.count;

  const uvScale = options?.uvScale ?? 0.42;
  const useBoxUv = options?.useBoxUv ?? true;
  if (useBoxUv || !geo.attributes.uv) {
    const uvs = new Float32Array(count * 2);
    for (let i = 0; i < count; i++) {
      const px = pos.getX(i);
      const py = pos.getY(i);
      const pz = pos.getZ(i);
      const ax = Math.abs(norm.getX(i));
      const ay = Math.abs(norm.getY(i));
      const az = Math.abs(norm.getZ(i));
      if (ay >= ax && ay >= az) {
        uvs[i * 2 + 0] = px * uvScale;
        uvs[i * 2 + 1] = pz * uvScale;
      } else if (ax >= az) {
        uvs[i * 2 + 0] = pz * uvScale;
        uvs[i * 2 + 1] = py * uvScale;
      } else {
        uvs[i * 2 + 0] = px * uvScale;
        uvs[i * 2 + 1] = py * uvScale;
      }
    }
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  }

  if (!geo.attributes.color) {
    geo.computeBoundingBox();
    const bb = geo.boundingBox!;
    const yMin = options?.yMin ?? bb.min.y;
    const yMax = options?.yMax ?? Math.max(bb.max.y, yMin + 0.01);
    const mossStrength = options?.mossStrength ?? 0.85;
    const baseAo = options?.baseAo ?? 0.55;
    const edgeBoost = options?.edgeBoost ?? 0.45;

    const colors = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const py = pos.getY(i);
      const nx = norm.getX(i);
      const ny = norm.getY(i);
      const nz = norm.getZ(i);
      const ht = clamp((py - yMin) / Math.max(0.01, yMax - yMin), 0, 1);

      // R: upward moss mask on horizontal tops & ledges
      const moss = clamp(smoothstep(0.52, 0.86, ny) * mossStrength, 0, 1);
      // G: vertical & underside ambient occlusion
      const ao = clamp(lerp(baseAo, 1.0, smoothstep(0.0, 0.45, ht)) * lerp(0.68, 1.0, smoothstep(-0.6, 0.25, ny)), 0.18, 1.0);
      // B: chamfered edge / corner highlight proxy (diagonal normals catch crisp bevel highlights)
      const diag = 1.0 - Math.max(Math.abs(nx), Math.max(Math.abs(ny), Math.abs(nz)));
      const edge = clamp(smoothstep(0.06, 0.36, diag) * edgeBoost, 0, 1);

      colors[i * 3 + 0] = moss;
      colors[i * 3 + 1] = ao;
      colors[i * 3 + 2] = edge;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }

  return geo;
}

/**
 * Safely merges a list of BufferGeometries and disposes temporary inputs.
 */
function mergeNormalized(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  if (parts.length === 0) {
    return new THREE.BufferGeometry();
  }
  const merged = mergeGeometries(parts, false);
  for (const p of parts) {
    p.dispose();
  }
  if (!merged) {
    throw new Error('SculptedArchwayAndRuins: failed to merge geometries');
  }
  merged.computeBoundingSphere();
  merged.computeBoundingBox();
  return merged;
}

/**
 * Creates a chamfered & beveled stone or timber masonry block using ExtrudeGeometry
 * (replacing plain cubes with sculpted architectural profiles).
 */
function createChamferedBlockGeometry(
  width: number,
  height: number,
  depth: number,
  chamfer = 0.08,
  bevel = 0.035,
  mossStrength = 0.82
): THREE.BufferGeometry {
  const hw = Math.max(0.04, width * 0.5 - bevel);
  const hd = Math.max(0.04, depth * 0.5 - bevel);
  const c = Math.min(chamfer, hw * 0.45, hd * 0.45);
  const extrudeH = Math.max(0.02, height - bevel * 2);

  const shape = new THREE.Shape();
  shape.moveTo(-hw + c, -hd);
  shape.lineTo(hw - c, -hd);
  shape.lineTo(hw, -hd + c);
  shape.lineTo(hw, hd - c);
  shape.lineTo(hw - c, hd);
  shape.lineTo(-hw + c, hd);
  shape.lineTo(-hw, hd - c);
  shape.lineTo(-hw, -hd + c);
  shape.closePath();

  const raw = new THREE.ExtrudeGeometry(shape, {
    depth: extrudeH,
    bevelEnabled: bevel > 0.002,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
    curveSegments: 2,
  });
  // Extrude runs along +Z; rotate so extrusion runs along +Y and center at origin
  raw.rotateX(-Math.PI / 2);
  raw.translate(0, -extrudeH * 0.5, 0);

  const norm = normalizeGeometryForMerge(raw, { mossStrength, baseAo: 0.58, edgeBoost: 0.65 });
  raw.dispose();
  return norm;
}

/**
 * Creates a regular octagonal/hexagonal beveled architectural tier (for shrine lanterns & plinths).
 */
function createPolygonalBevelTierGeometry(
  sides: number,
  radius: number,
  height: number,
  bevel = 0.03,
  mossStrength = 0.85
): THREE.BufferGeometry {
  const r = Math.max(0.03, radius - bevel);
  const shape = new THREE.Shape();
  for (let i = 0; i < sides; i++) {
    const a = (i / sides) * Math.PI * 2 + Math.PI / sides;
    const x = Math.cos(a) * r;
    const y = Math.sin(a) * r;
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  shape.closePath();

  const extrudeH = Math.max(0.02, height - bevel * 2);
  const raw = new THREE.ExtrudeGeometry(shape, {
    depth: extrudeH,
    bevelEnabled: bevel > 0.002,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
  });
  raw.rotateX(-Math.PI / 2);
  raw.translate(0, -extrudeH * 0.5, 0);

  const norm = normalizeGeometryForMerge(raw, { mossStrength, baseAo: 0.55, edgeBoost: 0.7 });
  raw.dispose();
  return norm;
}

/**
 * Sculpts a fluted & chamfered weathered stone column shaft with crisp recessed vertical
 * rune channels carved into both front (+Z) and back (-Z) faces.
 */
function createFlutedRuneColumnGeometry(
  width: number,
  height: number,
  depth: number,
  channelWidth = 0.36,
  channelDepth = 0.085
): THREE.BufferGeometry {
  const hw = width * 0.5;
  const hd = depth * 0.5;
  const ch = Math.min(0.14, hw * 0.24);
  const cw = Math.min(channelWidth * 0.5, hw - ch - 0.08);
  const cd = Math.min(channelDepth, hd * 0.22);
  const fluteW = Math.min(0.12, (hd - ch) * 0.25);
  const fluteD = 0.04;

  // 2D cross-section (in XY, rotated to XZ after extrusion along Y)
  const shape = new THREE.Shape();
  // Bottom edge (-Y in shape => +Z front face after rotateX(-PI/2)) with recessed rune channel
  shape.moveTo(-hw + ch, -hd);
  shape.lineTo(-cw, -hd);
  shape.lineTo(-cw, -hd + cd);
  shape.lineTo(cw, -hd + cd);
  shape.lineTo(cw, -hd);
  shape.lineTo(hw - ch, -hd);
  // Front-right chamfer + fluted right face (+X)
  shape.lineTo(hw, -hd + ch);
  shape.lineTo(hw, -fluteW * 1.4);
  shape.lineTo(hw - fluteD, -fluteW * 1.1);
  shape.lineTo(hw - fluteD, -fluteW * 0.2);
  shape.lineTo(hw, -fluteW * 0.05);
  shape.lineTo(hw, fluteW * 0.05);
  shape.lineTo(hw - fluteD, fluteW * 0.2);
  shape.lineTo(hw - fluteD, fluteW * 1.1);
  shape.lineTo(hw, fluteW * 1.4);
  shape.lineTo(hw, hd - ch);
  // Back edge (+Y in shape => -Z back face) with matching recessed rune channel
  shape.lineTo(hw - ch, hd);
  shape.lineTo(cw, hd);
  shape.lineTo(cw, hd - cd);
  shape.lineTo(-cw, hd - cd);
  shape.lineTo(-cw, hd);
  shape.lineTo(-hw + ch, hd);
  // Back-left chamfer + fluted left face (-X)
  shape.lineTo(-hw, hd - ch);
  shape.lineTo(-hw, fluteW * 1.4);
  shape.lineTo(-hw + fluteD, fluteW * 1.1);
  shape.lineTo(-hw + fluteD, fluteW * 0.2);
  shape.lineTo(-hw, fluteW * 0.05);
  shape.lineTo(-hw, -fluteW * 0.05);
  shape.lineTo(-hw + fluteD, -fluteW * 0.2);
  shape.lineTo(-hw + fluteD, -fluteW * 1.1);
  shape.lineTo(-hw, -fluteW * 1.4);
  shape.lineTo(-hw, -hd + ch);
  shape.closePath();

  const bevel = 0.025;
  const extrudeH = Math.max(0.1, height - bevel * 2);
  const raw = new THREE.ExtrudeGeometry(shape, {
    depth: extrudeH,
    steps: 4,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
  });
  raw.rotateX(-Math.PI / 2);
  raw.translate(0, bevel, 0);

  const norm = normalizeGeometryForMerge(raw, {
    mossStrength: 0.45,
    baseAo: 0.48,
    edgeBoost: 0.72,
    yMin: 0,
    yMax: height,
  });
  raw.dispose();
  return norm;
}

/**
 * Sculpts a beveled trapezoidal arch voussoir stone using ExtrudeGeometry.
 */
function createVoussoirGeometry(
  innerWidth: number,
  outerWidth: number,
  radialHeight: number,
  depth: number,
  bevel = 0.04
): THREE.BufferGeometry {
  const hi = Math.max(0.05, innerWidth * 0.5 - bevel);
  const ho = Math.max(0.06, outerWidth * 0.5 - bevel);
  const hh = Math.max(0.06, radialHeight * 0.5 - bevel);
  const extrudeD = Math.max(0.04, depth - bevel * 2);

  const shape = new THREE.Shape();
  shape.moveTo(-hi, -hh);
  shape.lineTo(hi, -hh);
  shape.lineTo(ho, hh);
  shape.lineTo(-ho, hh);
  shape.closePath();

  const raw = new THREE.ExtrudeGeometry(shape, {
    depth: extrudeD,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
  });
  raw.translate(0, 0, -extrudeD * 0.5);

  const norm = normalizeGeometryForMerge(raw, { mossStrength: 0.9, baseAo: 0.56, edgeBoost: 0.78 });
  raw.dispose();
  return norm;
}

/**
 * Helper to create a crisp 3D glowing rune stroke bar between two 2D points (x0,y0)->(x1,y1)
 * in the XY plane with small thickness along Z.
 */
function createRuneStrokeSegment(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  strokeWidth: number,
  thickness = 0.032
): THREE.BufferGeometry {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  const angle = Math.atan2(dy, dx);
  const raw = new THREE.BoxGeometry(len + strokeWidth * 0.45, strokeWidth, thickness);
  raw.rotateZ(angle);
  raw.translate((x0 + x1) * 0.5, (y0 + y1) * 0.5, 0);
  const norm = normalizeGeometryForMerge(raw, {
    useBoxUv: false,
    mossStrength: 0.0,
    baseAo: 1.0,
    edgeBoost: 1.0,
  });
  raw.dispose();
  return norm;
}

/**
 * Sculpts crisp Wind-Temple vertical cyan rune glyph inlay geometry seated inside a column's
 * recessed rune channel (interlocking diamonds, wing chevrons, and central runic staves).
 */
function createVerticalRuneInlayGeometry(height: number, channelWidth: number): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const w = channelWidth * 0.4;
  const sw = 0.032;
  const margin = 0.24;
  const usableH = Math.max(0.6, height - margin * 2);
  const motifCount = Math.max(3, Math.round(usableH / 0.88));
  const stepH = usableH / motifCount;

  // Slender border rails framing the glyph sequence
  parts.push(createRuneStrokeSegment(-w * 0.92, margin, -w * 0.92, height - margin, sw * 0.62));
  parts.push(createRuneStrokeSegment(w * 0.92, margin, w * 0.92, height - margin, sw * 0.62));

  for (let i = 0; i < motifCount; i++) {
    const cy = margin + (i + 0.5) * stepH;
    const dh = stepH * 0.34;
    const dw = w * 0.72;

    if (i % 2 === 0) {
      // Celestial Diamond + Inner Runic Core
      parts.push(createRuneStrokeSegment(0, cy + dh, dw, cy, sw));
      parts.push(createRuneStrokeSegment(dw, cy, 0, cy - dh, sw));
      parts.push(createRuneStrokeSegment(0, cy - dh, -dw, cy, sw));
      parts.push(createRuneStrokeSegment(-dw, cy, 0, cy + dh, sw));
      // Inner vertical stave & cross pips
      parts.push(createRuneStrokeSegment(0, cy - dh * 0.45, 0, cy + dh * 0.45, sw * 0.85));
    } else {
      // Twin Wind-Temple Chevrons + Vertical Spine
      parts.push(createRuneStrokeSegment(-dw * 0.85, cy + dh * 0.55, 0, cy + dh * 0.08, sw));
      parts.push(createRuneStrokeSegment(0, cy + dh * 0.08, dw * 0.85, cy + dh * 0.55, sw));
      parts.push(createRuneStrokeSegment(-dw * 0.85, cy - dh * 0.08, 0, cy - dh * 0.58, sw));
      parts.push(createRuneStrokeSegment(0, cy - dh * 0.58, dw * 0.85, cy - dh * 0.08, sw));
      parts.push(createRuneStrokeSegment(0, cy - dh * 0.88, 0, cy + dh * 0.88, sw * 0.75));
    }

    // Horizontal separator bar between motifs
    if (i < motifCount - 1) {
      const sepY = margin + (i + 1) * stepH;
      parts.push(createRuneStrokeSegment(-dw * 0.55, sepY, dw * 0.55, sepY, sw * 0.75));
    }
  }

  return mergeNormalized(parts);
}

/**
 * Sculpts the oversized crest keystone's recessed glowing Wind-Temple V-chevron & diamond emblem
 * (matching the hero archway keystone in `concept_sunlit_highlands.jpg`).
 */
function createKeystoneRuneEmblemGeometry(scale = 1.0): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const sw = 0.048 * scale;

  // Outer carved V-chevron emblem
  parts.push(createRuneStrokeSegment(-0.46 * scale, 0.34 * scale, 0, -0.36 * scale, sw, 0.04));
  parts.push(createRuneStrokeSegment(0, -0.36 * scale, 0.46 * scale, 0.34 * scale, sw, 0.04));

  // Inner nested V-chevron
  parts.push(createRuneStrokeSegment(-0.26 * scale, 0.28 * scale, 0, -0.10 * scale, sw * 0.85, 0.04));
  parts.push(createRuneStrokeSegment(0, -0.10 * scale, 0.26 * scale, 0.28 * scale, sw * 0.85, 0.04));

  // Crown diamond gem at top center
  const d = 0.13 * scale;
  const cy = 0.34 * scale;
  parts.push(createRuneStrokeSegment(0, cy + d, d, cy, sw * 0.8, 0.04));
  parts.push(createRuneStrokeSegment(d, cy, 0, cy - d, sw * 0.8, 0.04));
  parts.push(createRuneStrokeSegment(0, cy - d, -d, cy, sw * 0.8, 0.04));
  parts.push(createRuneStrokeSegment(-d, cy, 0, cy + d, sw * 0.8, 0.04));

  return mergeNormalized(parts);
}

/**
 * Sculpts a compact glowing rune sigil placed on alternating arch voussoirs.
 */
function createVoussoirRuneGlyphGeometry(variant: number, scale = 1.0): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const sw = 0.036 * scale;
  const w = 0.24 * scale;
  const h = 0.28 * scale;

  if (variant % 2 === 0) {
    // Diamond + wing ticks
    parts.push(createRuneStrokeSegment(0, h, w, 0, sw, 0.035));
    parts.push(createRuneStrokeSegment(w, 0, 0, -h, sw, 0.035));
    parts.push(createRuneStrokeSegment(0, -h, -w, 0, sw, 0.035));
    parts.push(createRuneStrokeSegment(-w, 0, 0, h, sw, 0.035));
    parts.push(createRuneStrokeSegment(-w * 0.45, 0, w * 0.45, 0, sw * 0.8, 0.035));
  } else {
    // Double chevron arch glyph
    parts.push(createRuneStrokeSegment(-w, -h * 0.45, 0, h * 0.65, sw, 0.035));
    parts.push(createRuneStrokeSegment(0, h * 0.65, w, -h * 0.45, sw, 0.035));
    parts.push(createRuneStrokeSegment(-w * 0.62, -h * 0.8, 0, -h * 0.12, sw * 0.85, 0.035));
    parts.push(createRuneStrokeSegment(0, -h * 0.12, w * 0.62, -h * 0.8, sw * 0.85, 0.035));
  }

  return mergeNormalized(parts);
}

/**
 * Sculpts a weathered broken ancient column with a jagged diagonal fractured top
 * (replaces flat-topped rectangular prisms).
 */
function createFracturedPillarGeometry(
  width: number,
  height: number,
  depth: number,
  seed: number
): THREE.BufferGeometry {
  const rng = mulberry32(seed);
  const hw = width * 0.5;
  const hd = depth * 0.5;
  const ch = Math.min(0.11, hw * 0.24);

  const shape = new THREE.Shape();
  shape.moveTo(-hw + ch, -hd);
  shape.lineTo(hw - ch, -hd);
  shape.lineTo(hw, -hd + ch);
  shape.lineTo(hw, hd - ch);
  shape.lineTo(hw - ch, hd);
  shape.lineTo(-hw + ch, hd);
  shape.lineTo(-hw, hd - ch);
  shape.lineTo(-hw, -hd + ch);
  shape.closePath();

  const raw = new THREE.ExtrudeGeometry(shape, {
    depth: height,
    steps: 6,
    bevelEnabled: false,
  });
  raw.rotateX(-Math.PI / 2);

  // Sculpt a jagged diagonal weathered fracture plane across the upper 30% of the column
  const slopeX = (rng() > 0.5 ? 1 : -1) * (0.28 + rng() * 0.22);
  const slopeZ = (rng() - 0.5) * 0.25;
  const pos = raw.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const px = pos.getX(i);
    const py = pos.getY(i);
    const pz = pos.getZ(i);
    const t = clamp(py / height, 0, 1);

    if (t > 0.65) {
      const topBlend = smoothstep(0.65, 1.0, t);
      const chip = Math.sin(px * 7.5 + seed) * 0.09 + Math.cos(pz * 6.8 - seed * 0.7) * 0.08;
      const diagDrop = (px * slopeX + pz * slopeZ) * 0.85;
      const newY = py + (diagDrop + chip) * topBlend;
      pos.setY(i, Math.max(height * 0.45, newY));
    }
    // Subtle aged stone course indentation mid-shaft
    const joint = smoothstep(0.92, 1.0, Math.abs(Math.sin(t * Math.PI * 3.0)));
    if (joint > 0.01) {
      pos.setX(i, px * (1.0 - joint * 0.035));
      pos.setZ(i, pz * (1.0 - joint * 0.035));
    }
  }
  pos.needsUpdate = true;
  raw.computeVertexNormals();

  const norm = normalizeGeometryForMerge(raw, {
    mossStrength: 0.92,
    baseAo: 0.5,
    edgeBoost: 0.75,
    yMin: 0,
    yMax: height,
  });
  raw.dispose();
  return norm;
}

/**
 * Sculpts a beveled irregular polygonal cobblestone flagstone slab.
 */
function createFlagstoneGeometry(
  width: number,
  depth: number,
  thickness: number,
  seed: number
): THREE.BufferGeometry {
  const rng = mulberry32(seed);
  const verts = 6 + Math.floor(rng() * 3);
  const shape = new THREE.Shape();
  for (let i = 0; i < verts; i++) {
    const a = (i / verts) * Math.PI * 2 + (rng() - 0.5) * 0.28;
    const r = 0.78 + rng() * 0.28;
    const x = Math.cos(a) * width * 0.5 * r;
    const y = Math.sin(a) * depth * 0.5 * r;
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  shape.closePath();

  const bevel = Math.min(0.045, thickness * 0.35);
  const raw = new THREE.ExtrudeGeometry(shape, {
    depth: Math.max(0.04, thickness - bevel * 2),
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
  });
  raw.rotateX(-Math.PI / 2);
  raw.translate(0, -thickness * 0.5, 0);

  const norm = normalizeGeometryForMerge(raw, {
    uvScale: 0.55,
    mossStrength: 0.65,
    baseAo: 0.68,
    edgeBoost: 0.55,
  });
  raw.dispose();
  return norm;
}

/**
 * Builds a tapered Catmull-Rom spline vine stem + studded 3D alpha-masked ivy leaf cards.
 */
function buildHangingVineGarland(
  points: THREE.Vector3[],
  startRadius: number,
  endRadius: number,
  leafCount: number,
  seed: number
): { stemGeo: THREE.BufferGeometry; leafGeo: THREE.BufferGeometry } {
  const rng = mulberry32(seed);
  const curve = new THREE.CatmullRomCurve3(points);
  const tubularSegs = Math.max(12, Math.round(curve.getLength() * 5));
  const radialSegs = 5;

  const frames = curve.computeFrenetFrames(tubularSegs, false);
  const cols = radialSegs + 1;
  const vCount = (tubularSegs + 1) * cols;
  const positions = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  const colors = new Float32Array(vCount * 3);
  const indices: number[] = [];

  const pt = new THREE.Vector3();
  const v = new THREE.Vector3();

  for (let i = 0; i <= tubularSegs; i++) {
    const t = i / tubularSegs;
    curve.getPointAt(t, pt);
    const radius = lerp(startRadius, endRadius, t);
    const N = frames.normals[i];
    const B = frames.binormals[i];

    for (let j = 0; j <= radialSegs; j++) {
      const ang = (j / radialSegs) * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      v.copy(pt).addScaledVector(N, ca * radius).addScaledVector(B, sa * radius);

      const idx = i * cols + j;
      positions[idx * 3 + 0] = v.x;
      positions[idx * 3 + 1] = v.y;
      positions[idx * 3 + 2] = v.z;

      uvs[idx * 2 + 0] = j / radialSegs;
      uvs[idx * 2 + 1] = t * curve.getLength() * 1.4;

      colors[idx * 3 + 0] = 0.75;
      colors[idx * 3 + 1] = lerp(0.65, 0.92, 1.0 - t * 0.4);
      colors[idx * 3 + 2] = 0.25;
    }
  }

  for (let i = 0; i < tubularSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * cols + j;
      const b = a + 1;
      const c = (i + 1) * cols + j;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  const rawStem = new THREE.BufferGeometry();
  rawStem.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  rawStem.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  rawStem.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  rawStem.setIndex(indices);
  rawStem.computeVertexNormals();
  const stemGeo = normalizeGeometryForMerge(rawStem, { useBoxUv: false });
  rawStem.dispose();

  // Stud the vine spline with gently bent alpha-masked leaf cluster cards
  const leafParts: THREE.BufferGeometry[] = [];
  const tan = new THREE.Vector3();
  const side = new THREE.Vector3();
  const out = new THREE.Vector3();
  const mat4 = new THREE.Matrix4();
  const basis = new THREE.Matrix4();

  for (let k = 0; k < leafCount; k++) {
    const t = clamp((k + 0.35 + (rng() - 0.5) * 0.5) / leafCount, 0.04, 0.98);
    curve.getPointAt(t, pt);
    curve.getTangentAt(t, tan);

    const cardSize = lerp(0.52, 0.30, t) * (0.82 + rng() * 0.42);
    const phi = k * 2.39996 + rng() * 0.5; // Golden angle distribution around vine stem

    // Build orthonormal frame around vine tangent
    const upRef = Math.abs(tan.y) > 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
    side.crossVectors(tan, upRef).normalize();
    out.crossVectors(side, tan).normalize();

    const radialDir = new THREE.Vector3()
      .addScaledVector(side, Math.cos(phi))
      .addScaledVector(out, Math.sin(phi))
      .normalize();

    // Gently folded 2-segment leaf card for rich 3D volume from all viewing angles
    const card = new THREE.PlaneGeometry(cardSize, cardSize, 2, 1);
    const cp = card.attributes.position as THREE.BufferAttribute;
    for (let vi = 0; vi < cp.count; vi++) {
      const cx = cp.getX(vi);
      const cy = cp.getY(vi);
      // Slight cup bend + droop along card length
      const bend = -Math.abs(cx) * 0.22 - (cy / cardSize) * 0.12;
      cp.setZ(vi, bend);
    }
    card.computeVertexNormals();

    // Orient card outward from vine stem with natural flutter roll
    const cardRight = new THREE.Vector3().crossVectors(radialDir, new THREE.Vector3(0, 1, 0));
    if (cardRight.lengthSq() < 0.01) cardRight.set(1, 0, 0);
    cardRight.normalize();
    const cardUp = new THREE.Vector3().crossVectors(cardRight, radialDir).normalize();

    basis.makeBasis(cardRight, cardUp, radialDir);
    mat4.makeTranslation(
      pt.x + radialDir.x * (cardSize * 0.28),
      pt.y + radialDir.y * (cardSize * 0.28),
      pt.z + radialDir.z * (cardSize * 0.28)
    );
    mat4.multiply(basis);
    mat4.multiply(new THREE.Matrix4().makeRotationZ((rng() - 0.5) * 0.95));
    mat4.multiply(new THREE.Matrix4().makeRotationX((rng() - 0.5) * 0.55));
    card.applyMatrix4(mat4);

    // Preserve exact [0..1] card UVs for alpha-masked leaf atlas texture!
    const cNorm = normalizeGeometryForMerge(card, {
      useBoxUv: false,
      mossStrength: 1.0,
      baseAo: lerp(0.68, 0.95, 1.0 - t * 0.35),
      edgeBoost: 0.35,
    });
    card.dispose();
    leafParts.push(cNorm);
  }

  return {
    stemGeo,
    leafGeo: mergeNormalized(leafParts),
  };
}

/**
 * Sculpts a Genshin-style Ancient Wayshrine Stone Lantern with stepped octagonal plinth,
 * tapered chamfered shaft, open four-pillar light chamber, floating faceted cyan crystal
 * core, and sweeping curved temple roof eaves.
 */
function buildShrineLanternGeometries(compactPierMount = false): {
  stoneGeo: THREE.BufferGeometry;
  crystalGeo: THREE.BufferGeometry;
} {
  const stoneParts: THREE.BufferGeometry[] = [];
  let y = 0;

  // 1. Stepped octagonal pedestal base (embedded deep if standalone)
  const footH = compactPierMount ? 0.22 : 0.62;
  const foot = createPolygonalBevelTierGeometry(8, compactPierMount ? 0.54 : 0.66, footH, 0.035, 0.85);
  foot.translate(0, compactPierMount ? footH * 0.5 : footH * 0.5 - 0.32, 0);
  stoneParts.push(foot);
  y = compactPierMount ? footH : footH - 0.32;

  const baseStep = createPolygonalBevelTierGeometry(8, compactPierMount ? 0.44 : 0.52, 0.24, 0.03, 0.88);
  baseStep.translate(0, y + 0.12, 0);
  stoneParts.push(baseStep);
  y += 0.24;

  // 2. Tapered chamfered stone shaft
  const shaftH = compactPierMount ? 0.82 : 1.38;
  const rawShaft = new THREE.CylinderGeometry(0.18, 0.26, shaftH, 8, 2);
  rawShaft.translate(0, y + shaftH * 0.5, 0);
  stoneParts.push(normalizeGeometryForMerge(rawShaft, { mossStrength: 0.45, baseAo: 0.58, edgeBoost: 0.65 }));
  rawShaft.dispose();
  y += shaftH;

  // 3. Flared hearth platform supporting the lantern chamber
  const collar = createPolygonalBevelTierGeometry(8, 0.32, 0.14, 0.025, 0.65);
  collar.translate(0, y + 0.07, 0);
  stoneParts.push(collar);
  y += 0.14;

  const hearth = createPolygonalBevelTierGeometry(6, 0.50, 0.18, 0.03, 0.92);
  hearth.translate(0, y + 0.09, 0);
  stoneParts.push(hearth);
  y += 0.18;

  // 4. Four slender carved corner struts framing the glowing crystal chamber
  const chamberH = 0.66;
  const strutOffset = 0.28;
  for (let c = 0; c < 4; c++) {
    const ang = (c / 4) * Math.PI * 2 + Math.PI * 0.25;
    const strut = createChamferedBlockGeometry(0.085, chamberH, 0.085, 0.02, 0.012, 0.25);
    strut.translate(Math.cos(ang) * strutOffset, y + chamberH * 0.5, Math.sin(ang) * strutOffset);
    stoneParts.push(strut);
  }
  const crystalCenterY = y + chamberH * 0.5;
  y += chamberH;

  // 5. Sweeping curved temple roof eaves + sculpted finial spire
  const eaveBase = createPolygonalBevelTierGeometry(6, 0.68, 0.16, 0.035, 0.95);
  eaveBase.translate(0, y + 0.08, 0);
  stoneParts.push(eaveBase);

  const rawRoof = new THREE.ConeGeometry(0.64, 0.48, 6, 3);
  const rp = rawRoof.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < rp.count; i++) {
    const py = rp.getY(i);
    const t = clamp((py + 0.24) / 0.48, 0, 1);
    // Concave pagoda flare along roof slope
    const flare = 1.0 + Math.pow(1.0 - t, 2.2) * 0.18;
    rp.setX(i, rp.getX(i) * flare);
    rp.setZ(i, rp.getZ(i) * flare);
  }
  rawRoof.computeVertexNormals();
  rawRoof.translate(0, y + 0.38, 0);
  stoneParts.push(normalizeGeometryForMerge(rawRoof, { mossStrength: 0.95, baseAo: 0.68, edgeBoost: 0.72 }));
  rawRoof.dispose();

  const rawFinial = new THREE.OctahedronGeometry(0.11, 0);
  rawFinial.scale(0.9, 1.65, 0.9);
  rawFinial.translate(0, y + 0.68, 0);
  stoneParts.push(normalizeGeometryForMerge(rawFinial, { mossStrength: 0.4, baseAo: 0.85, edgeBoost: 0.9 }));
  rawFinial.dispose();

  // 6. Floating faceted glowing cyan crystal core suspended inside the open chamber
  const rawCrystal = new THREE.OctahedronGeometry(0.17, 0);
  rawCrystal.scale(0.78, 1.48, 0.78);
  rawCrystal.translate(0, crystalCenterY, 0);
  const crystalGeo = normalizeGeometryForMerge(rawCrystal, {
    useBoxUv: false,
    mossStrength: 0.0,
    baseAo: 1.0,
    edgeBoost: 1.0,
  });
  rawCrystal.dispose();

  return {
    stoneGeo: mergeNormalized(stoneParts),
    crystalGeo,
  };
}

/**
 * Museum-grade Ancient Wind-Temple Rune Archway, draping 3D hanging ivy garlands,
 * curved stepped cobblestone flagstones, 4 carved Ancient Wayshrine Stone Lanterns,
 * and an arched Stone-and-Timber Valley Footbridge spanning the turquoise river.
 *
 * All meshes use caller-injected unified Genshin cel-shaded & shadow-receiving materials.
 */
export class SculptedArchwayAndRuins {
  public readonly group: THREE.Group;
  public readonly archwayGroup: THREE.Group;
  public readonly flagstoneGroup: THREE.Group;
  public readonly lanternGroup: THREE.Group;
  public readonly bridgeGroup: THREE.Group;
  public readonly vineGroup: THREE.Group;

  private readonly managedGeometries: THREE.BufferGeometry[] = [];

  constructor(
    scene: THREE.Scene,
    terrain: TerrainSystem,
    stoneMat: THREE.Material,
    runeEmissiveMat: THREE.Material,
    woodMat: THREE.Material,
    vineLeafMat: THREE.Material
  ) {
    this.group = new THREE.Group();
    this.group.name = 'SculptedArchwayAndRuins';

    this.archwayGroup = new THREE.Group();
    this.archwayGroup.name = 'AncientWindTempleArchway';
    this.flagstoneGroup = new THREE.Group();
    this.flagstoneGroup.name = 'SteppedCobblestoneFlagstones';
    this.lanternGroup = new THREE.Group();
    this.lanternGroup.name = 'AncientWayshrineLanterns';
    this.bridgeGroup = new THREE.Group();
    this.bridgeGroup.name = 'ValleyStoneAndTimberBridge';
    this.vineGroup = new THREE.Group();
    this.vineGroup.name = 'HangingIvyGarlands';

    this.group.add(this.archwayGroup);
    this.group.add(this.flagstoneGroup);
    this.group.add(this.lanternGroup);
    this.group.add(this.bridgeGroup);
    this.group.add(this.vineGroup);

    // 1. Hero Ancient Wind-Temple Rune Archway on the Southwest Sunlit Ridge (-22, 26)
    this.buildWindTempleArchway(-22, 26, terrain, stoneMat, runeEmissiveMat, woodMat, vineLeafMat);

    // 2. Curved stepped weathered cobblestone flagstones winding through the archway down the slope
    this.buildCurvedFlagstones(terrain, stoneMat);

    // 3. Four carved Ancient Wayshrine Stone Lanterns lining the ruin approach & valley descent
    this.buildApproachWayshrineLanterns(terrain, stoneMat, runeEmissiveMat);

    // 4. Arched Stone-and-Timber Valley Footbridge spanning the turquoise river at z = 4
    this.buildValleyFootbridge(4, terrain, stoneMat, runeEmissiveMat, woodMat);

    scene.add(this.group);
  }

  /**
   * Builds the monumental Ancient Wind-Temple Rune Archway matching `concept_sunlit_highlands.jpg`:
   * - Multi-tiered stepped & beveled plinth bases
   * - Fluted & chamfered stone columns with recessed front/back vertical rune channels
   * - Crisp separate glowing cyan rune glyph inlay geometry
   * - Carved flared capitals, stepped architrave cornice mouldings & haunch wing shoulders
   * - 13 individually beveled trapezoidal arch voussoirs + oversized sculpted crest keystone
   * - Leaning broken weathered flanking pillars with jagged fractured tops + mossy rubble
   * - Draping 3D hanging ivy vine garlands with alpha-masked leaf cards
   */
  private buildWindTempleArchway(
    x: number,
    z: number,
    terrain: TerrainSystem,
    stoneMat: THREE.Material,
    runeEmissiveMat: THREE.Material,
    woodMat: THREE.Material,
    vineLeafMat: THREE.Material
  ): void {
    const baseH = Math.min(
      terrain.getHeightAt(x, z),
      terrain.getHeightAt(x - 2.6, z + 2.0),
      terrain.getHeightAt(x + 2.6, z - 2.0)
    );

    const root = new THREE.Group();
    root.position.set(x, baseH - 0.12, z);
    // Orient archway so looking through it from the vista frames the turquoise river valley & mountains at a heroic 3/4 angle!
    root.rotation.y = -Math.PI * 0.22;

    const stoneParts: THREE.BufferGeometry[] = [];
    const runeParts: THREE.BufferGeometry[] = [];
    const rng = mulberry32(4409);

    const pierHalfSpan = 2.75;
    const columnBaseY = 1.05;
    const columnHeight = 4.25;
    const columnTopY = columnBaseY + columnHeight; // 5.30
    const archSpringY = columnTopY + 0.52; // 5.82

    // --- A. Left & Right Multi-Tiered Stepped Plinths, Fluted Rune Columns & Carved Capitals ---
    for (const side of [-1, 1]) {
      const px = side * pierHalfSpan;

      // 4-tier stepped & beveled plinth base (deep footing prevents any slope gap!)
      const footing = createChamferedBlockGeometry(2.15, 0.75, 2.15, 0.16, 0.04, 0.88);
      footing.translate(px, -0.18, 0);
      stoneParts.push(footing);

      const lowerPlinth = createChamferedBlockGeometry(1.88, 0.44, 1.88, 0.15, 0.045, 0.85);
      lowerPlinth.translate(px, 0.40, 0);
      stoneParts.push(lowerPlinth);

      const collarBand = createChamferedBlockGeometry(1.56, 0.22, 1.56, 0.12, 0.035, 0.72);
      collarBand.translate(px, 0.72, 0);
      stoneParts.push(collarBand);

      const upperDie = createChamferedBlockGeometry(1.42, 0.24, 1.42, 0.11, 0.03, 0.65);
      upperDie.translate(px, 0.94, 0);
      stoneParts.push(upperDie);

      // Fluted & chamfered stone column shaft with recessed front/back vertical rune channels
      const colW = 1.24;
      const colD = 1.24;
      const colGeo = createFlutedRuneColumnGeometry(colW, columnHeight, colD, 0.38, 0.09);
      colGeo.translate(px, columnBaseY, 0);
      stoneParts.push(colGeo);

      // Dedicated crisp etched vertical cyan rune inlays seated inside front & back channels
      for (const faceSign of [-1, 1]) {
        const inlay = createVerticalRuneInlayGeometry(columnHeight - 0.16, 0.36);
        inlay.translate(px, columnBaseY + 0.08, faceSign * (colD * 0.5 - 0.068));
        runeParts.push(inlay);
      }

      // Carved flared capital + stepped architrave cornice mouldings
      const necking = createChamferedBlockGeometry(1.38, 0.16, 1.38, 0.1, 0.025, 0.55);
      necking.translate(px, columnTopY + 0.08, 0);
      stoneParts.push(necking);

      const echinus = createChamferedBlockGeometry(1.66, 0.24, 1.62, 0.14, 0.04, 0.78);
      echinus.translate(px, columnTopY + 0.26, 0);
      stoneParts.push(echinus);

      const cornice = createChamferedBlockGeometry(1.94, 0.26, 1.82, 0.14, 0.045, 0.94);
      cornice.translate(px, columnTopY + 0.48, 0);
      stoneParts.push(cornice);

      // Iconic stepped outer haunch shoulder masonry blocks framing the arch spring (matching concept art!)
      const shoulderLower = createChamferedBlockGeometry(0.76, 1.05, 1.32, 0.08, 0.04, 0.92);
      shoulderLower.translate(px + side * 0.54, archSpringY + 0.54, 0);
      stoneParts.push(shoulderLower);

      const shoulderCap = createChamferedBlockGeometry(0.92, 0.28, 1.44, 0.09, 0.04, 0.96);
      shoulderCap.translate(px + side * 0.58, archSpringY + 1.18, 0);
      stoneParts.push(shoulderCap);

      // Low ruined wing-wall masonry blocks extending outward from the plinths
      for (let w = 0; w < 2; w++) {
        const wb = createChamferedBlockGeometry(
          0.95 - w * 0.12,
          0.52 + (1 - w) * 0.22,
          0.92,
          0.08,
          0.035,
          0.92
        );
        wb.rotateY((rng() - 0.5) * 0.14);
        wb.translate(px + side * (1.25 + w * 0.72), 0.24 + (1 - w) * 0.14, side * 0.12);
        stoneParts.push(wb);
      }
    }

    // --- B. 13 Individually Beveled Trapezoidal Arch Voussoirs + Oversized Sculpted Crest Keystone ---
    const voussoirCount = 13;
    const archRadius = pierHalfSpan;
    const keystoneIdx = Math.floor(voussoirCount / 2); // 6

    for (let i = 0; i < voussoirCount; i++) {
      const t = (i + 0.5) / voussoirCount;
      const ang = Math.PI * (1.0 - t); // Left (PI) -> Top (PI/2) -> Right (0)
      const isKeystone = i === keystoneIdx;

      const radialH = isKeystone ? 1.56 : 1.08 + (rng() - 0.5) * 0.05;
      const innerW = isKeystone ? 0.92 : 0.58;
      const outerW = isKeystone ? 1.48 : 0.86;
      const depth = isKeystone ? 1.56 : 1.24 + (rng() - 0.5) * 0.04;

      const vx = Math.cos(ang) * archRadius;
      const vy = archSpringY + Math.sin(ang) * archRadius + (isKeystone ? 0.14 : 0);

      const vGeo = createVoussoirGeometry(innerW, outerW, radialH, depth, isKeystone ? 0.055 : 0.042);
      vGeo.rotateZ(ang - Math.PI * 0.5);
      vGeo.translate(vx, vy, 0);
      stoneParts.push(vGeo);

      if (isKeystone) {
        // Stepped crown crest cap atop the oversized keystone (signature silhouette from concept art!)
        const crownPlinth = createChamferedBlockGeometry(1.58, 0.34, 1.66, 0.12, 0.045, 0.96);
        crownPlinth.translate(0, vy + radialH * 0.5 + 0.12, 0);
        stoneParts.push(crownPlinth);

        const crownCrest = createChamferedBlockGeometry(1.16, 0.24, 1.38, 0.1, 0.04, 0.98);
        crownCrest.translate(0, vy + radialH * 0.5 + 0.38, 0);
        stoneParts.push(crownCrest);

        // Recessed glowing V-chevron & diamond Wind-Temple emblem on both front & back faces
        for (const faceSign of [-1, 1]) {
          const emblem = createKeystoneRuneEmblemGeometry(1.02);
          emblem.translate(0, vy + 0.02, faceSign * (depth * 0.5 - 0.015));
          runeParts.push(emblem);
        }
      } else if (i >= 2 && i <= 10 && i % 2 === 1) {
        // Crisp glowing rune glyphs etched onto alternating inner voussoirs (front & back)
        for (const faceSign of [-1, 1]) {
          const glyph = createVoussoirRuneGlyphGeometry(i, 0.92);
          glyph.rotateZ(ang - Math.PI * 0.5);
          glyph.translate(vx, vy, faceSign * (depth * 0.5 - 0.015));
          runeParts.push(glyph);
        }
      }
    }

    // --- C. Leaning Broken Weathered Flanking Pillars (with Jagged Fractured Tops!) ---
    // Left taller leaning broken pillar (matching concept art left ruin column)
    const leftPlinthBase = createChamferedBlockGeometry(1.48, 0.56, 1.48, 0.12, 0.04, 0.9);
    leftPlinthBase.rotateY(0.22);
    leftPlinthBase.translate(-5.15, 0.08, 0.62);
    stoneParts.push(leftPlinthBase);

    const leftBrokenShaft = createFracturedPillarGeometry(0.98, 3.55, 0.98, 8101);
    leftBrokenShaft.rotateZ(0.085);
    leftBrokenShaft.rotateY(0.22);
    leftBrokenShaft.translate(-5.15, 0.26, 0.62);
    stoneParts.push(leftBrokenShaft);

    // Right weathered shorter fractured stub column
    const rightPlinthBase = createChamferedBlockGeometry(1.38, 0.52, 1.38, 0.11, 0.04, 0.9);
    rightPlinthBase.rotateY(-0.32);
    rightPlinthBase.translate(5.05, 0.02, -0.35);
    stoneParts.push(rightPlinthBase);

    const rightBrokenShaft = createFracturedPillarGeometry(0.92, 2.25, 0.92, 8102);
    rightBrokenShaft.rotateZ(-0.13);
    rightBrokenShaft.rotateY(-0.32);
    rightBrokenShaft.translate(5.05, 0.18, -0.35);
    stoneParts.push(rightBrokenShaft);

    // --- D. Fallen Stone Blocks & Mossy Rubble Chunks around the Ruin Base ---
    const rubbleSpecs = [
      { x: -6.35, y: 0.14, z: 1.25, w: 1.15, h: 0.58, d: 0.85, ry: 0.55, rx: 0.12, rz: -0.08 },
      { x: -4.25, y: 0.08, z: 1.55, w: 0.82, h: 0.44, d: 0.72, ry: -0.42, rx: 0.05, rz: 0.14 },
      { x: -5.85, y: 0.04, z: -0.45, w: 0.74, h: 0.42, d: 0.66, ry: 1.15, rx: -0.08, rz: 0.12 },
      { x: 4.15, y: 0.08, z: 0.75, w: 0.88, h: 0.46, d: 0.74, ry: 0.82, rx: 0.1, rz: -0.15 },
      { x: 5.95, y: 0.12, z: -1.15, w: 1.05, h: 0.52, d: 0.82, ry: -0.75, rx: -0.06, rz: 0.18 },
      { x: 6.45, y: 0.02, z: 0.25, w: 0.68, h: 0.36, d: 0.62, ry: 0.35, rx: 0.15, rz: 0.08 },
      { x: -3.55, y: 0.05, z: -1.25, w: 0.78, h: 0.38, d: 0.68, ry: -1.1, rx: 0.08, rz: -0.09 },
    ];
    for (const r of rubbleSpecs) {
      const blk = createChamferedBlockGeometry(r.w, r.h, r.d, 0.09, 0.035, 0.94);
      blk.rotateX(r.rx);
      blk.rotateZ(r.rz);
      blk.rotateY(r.ry);
      blk.translate(r.x, r.y, r.z);
      stoneParts.push(blk);
    }

    // Merge archway stonework & rune inlays into two ultra-clean draw calls
    const mergedArchStone = mergeNormalized(stoneParts);
    this.managedGeometries.push(mergedArchStone);
    const stoneMesh = new THREE.Mesh(mergedArchStone, stoneMat);
    stoneMesh.castShadow = true;
    stoneMesh.receiveShadow = true;
    root.add(stoneMesh);

    const mergedRunes = mergeNormalized(runeParts);
    this.managedGeometries.push(mergedRunes);
    const runeMesh = new THREE.Mesh(mergedRunes, runeEmissiveMat);
    runeMesh.castShadow = false;
    runeMesh.receiveShadow = false;
    root.add(runeMesh);

    // --- E. Draping 3D Hanging Ivy Vine Garlands (Catmull-Rom Splines + Alpha-Masked Leaf Cards) ---
    const vineSpecs: { pts: THREE.Vector3[]; r0: number; r1: number; leaves: number; seed: number }[] = [
      // 1. Cascading right-arch garland draping from keystone down the right column
      {
        pts: [
          new THREE.Vector3(0.45, 9.25, 0.72),
          new THREE.Vector3(1.65, 8.72, 0.74),
          new THREE.Vector3(2.65, 7.65, 0.68),
          new THREE.Vector3(3.12, 6.25, 0.64),
          new THREE.Vector3(2.82, 4.75, 0.70),
          new THREE.Vector3(2.45, 3.25, 0.66),
          new THREE.Vector3(2.68, 1.85, 0.68),
        ],
        r0: 0.068,
        r1: 0.022,
        leaves: 34,
        seed: 9101,
      },
      // 2. Iconic hanging swag loop suspended gracefully inside the upper arch opening!
      {
        pts: [
          new THREE.Vector3(-1.45, 8.28, 0.42),
          new THREE.Vector3(-0.75, 7.25, 0.25),
          new THREE.Vector3(0.15, 7.05, 0.15),
          new THREE.Vector3(1.05, 7.45, 0.28),
          new THREE.Vector3(1.75, 8.15, 0.45),
        ],
        r0: 0.044,
        r1: 0.024,
        leaves: 22,
        seed: 9102,
      },
      // 3. Left arch shoulder garland trailing down the left rune pillar
      {
        pts: [
          new THREE.Vector3(-0.65, 9.15, -0.55),
          new THREE.Vector3(-1.85, 8.45, 0.55),
          new THREE.Vector3(-2.95, 7.25, 0.68),
          new THREE.Vector3(-3.18, 5.75, 0.66),
          new THREE.Vector3(-2.65, 4.15, 0.68),
          new THREE.Vector3(-2.95, 2.45, 0.64),
        ],
        r0: 0.062,
        r1: 0.022,
        leaves: 30,
        seed: 9103,
      },
      // 4. Hanging trailing tendril dropping from left inner arch intrados
      {
        pts: [
          new THREE.Vector3(-1.75, 7.95, -0.18),
          new THREE.Vector3(-1.55, 6.85, -0.12),
          new THREE.Vector3(-1.68, 5.85, -0.05),
        ],
        r0: 0.036,
        r1: 0.014,
        leaves: 12,
        seed: 9104,
      },
      // 5. Ivy wrapping diagonally around the left leaning broken pillar (matching concept art!)
      {
        pts: [
          new THREE.Vector3(-5.55, 0.45, 1.05),
          new THREE.Vector3(-4.62, 1.35, 1.12),
          new THREE.Vector3(-4.72, 2.35, 0.15),
          new THREE.Vector3(-5.55, 3.15, 0.55),
          new THREE.Vector3(-4.95, 3.65, 0.92),
        ],
        r0: 0.052,
        r1: 0.02,
        leaves: 24,
        seed: 9105,
      },
      // 6. Mossy vine creeping up the right fractured pillar stub
      {
        pts: [
          new THREE.Vector3(4.55, 0.35, 0.15),
          new THREE.Vector3(5.42, 1.15, 0.12),
          new THREE.Vector3(5.32, 1.95, -0.78),
          new THREE.Vector3(4.78, 2.35, -0.35),
        ],
        r0: 0.044,
        r1: 0.018,
        leaves: 16,
        seed: 9106,
      },
    ];

    const vineStemParts: THREE.BufferGeometry[] = [];
    const vineLeafParts: THREE.BufferGeometry[] = [];
    for (const vs of vineSpecs) {
      const { stemGeo, leafGeo } = buildHangingVineGarland(vs.pts, vs.r0, vs.r1, vs.leaves, vs.seed);
      vineStemParts.push(stemGeo);
      vineLeafParts.push(leafGeo);
    }

    const mergedVineStems = mergeNormalized(vineStemParts);
    const mergedVineLeaves = mergeNormalized(vineLeafParts);
    this.managedGeometries.push(mergedVineStems, mergedVineLeaves);

    const vineRoot = new THREE.Group();
    vineRoot.position.copy(root.position);
    vineRoot.rotation.copy(root.rotation);

    const stemMesh = new THREE.Mesh(mergedVineStems, woodMat);
    stemMesh.castShadow = true;
    stemMesh.receiveShadow = true;
    vineRoot.add(stemMesh);

    const leafMesh = new THREE.Mesh(mergedVineLeaves, vineLeafMat);
    leafMesh.castShadow = true;
    leafMesh.receiveShadow = true;
    vineRoot.add(leafMesh);

    this.archwayGroup.add(root);
    this.vineGroup.add(vineRoot);
  }

  /**
   * Builds curved stepped weathered cobblestone flagstones winding smoothly along the
   * hillside trail through the Rune Archway down toward the valley footbridge, conformed
   * directly to the terrain height and surface normal so zero corners float.
   */
  private buildCurvedFlagstones(terrain: TerrainSystem, stoneMat: THREE.Material): void {
    const pathCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-33.5, 0, 35.8),
      new THREE.Vector3(-27.2, 0, 30.2),
      new THREE.Vector3(-22.0, 0, 26.0), // Exact archway threshold
      new THREE.Vector3(-16.4, 0, 20.8),
      new THREE.Vector3(-10.2, 0, 15.2),
      new THREE.Vector3(-4.2, 0, 10.6),
      new THREE.Vector3(2.8, 0, 6.8),
      new THREE.Vector3(10.5, 0, 4.4),
    ]);

    const rng = mulberry32(5527);
    const parts: THREE.BufferGeometry[] = [];
    const up = new THREE.Vector3(0, 1, 0);
    const quat = new THREE.Quaternion();
    const yawQuat = new THREE.Quaternion();
    const mat4 = new THREE.Matrix4();
    const scaleOne = new THREE.Vector3(1, 1, 1);

    const rowCount = 34;
    for (let i = 0; i < rowCount; i++) {
      const t = i / (rowCount - 1);
      const center = pathCurve.getPointAt(t);
      const tangent = pathCurve.getTangentAt(t).normalize();
      const perp = new THREE.Vector3(-tangent.z, 0, tangent.x).normalize();

      // Denser double-course stepping stones right through the archway threshold
      const nearArch = Math.hypot(center.x - -22, center.z - 26) < 9.5;
      const stonesInRow = nearArch ? 3 : i % 2 === 0 ? 2 : 1;

      for (let s = 0; s < stonesInRow; s++) {
        const lateralFrac =
          stonesInRow === 1
            ? (rng() - 0.5) * 0.65
            : (s / (stonesInRow - 1) - 0.5) * (nearArch ? 2.45 : 1.55) + (rng() - 0.5) * 0.28;
        const alongJitter = (rng() - 0.5) * 0.42;

        const wx = center.x + perp.x * lateralFrac + tangent.x * alongJitter;
        const wz = center.z + perp.z * lateralFrac + tangent.z * alongJitter;
        const wy = terrain.getHeightAt(wx, wz);
        if (wy < WATER_LEVEL + 0.35) continue;

        const normal = terrain.getNormalAt(wx, wz);
        const w = (nearArch ? 0.95 : 0.85) + rng() * 0.55;
        const d = (nearArch ? 0.72 : 0.65) + rng() * 0.42;
        const thickness = 0.26;

        const slab = createFlagstoneGeometry(w, d, thickness, 6100 + i * 17 + s);

        // Align flagstone flush with terrain slope normal + natural trail heading
        quat.setFromUnitVectors(up, normal);
        const pathYaw = Math.atan2(tangent.x, tangent.z) + (rng() - 0.5) * 0.28;
        yawQuat.setFromAxisAngle(up, pathYaw);
        quat.multiply(yawQuat);

        mat4.compose(new THREE.Vector3(wx, wy + 0.015, wz), quat, scaleOne);
        slab.applyMatrix4(mat4);
        parts.push(slab);
      }
    }

    const mergedFlags = mergeNormalized(parts);
    this.managedGeometries.push(mergedFlags);
    const mesh = new THREE.Mesh(mergedFlags, stoneMat);
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    this.flagstoneGroup.add(mesh);
  }

  /**
   * Places 4 carved Ancient Wayshrine Stone Lanterns with glowing cyan crystal cores
   * lining the ruin approach and hillside trail toward the valley bridge.
   */
  private buildApproachWayshrineLanterns(
    terrain: TerrainSystem,
    stoneMat: THREE.Material,
    runeEmissiveMat: THREE.Material
  ): void {
    const template = buildShrineLanternGeometries(false);
    this.managedGeometries.push(template.stoneGeo, template.crystalGeo);

    const lanternSpots = [
      // 1. West approach lantern greeting travelers before the Rune Archway
      { x: -28.6, z: 29.8, rotY: 0.65 },
      // 2. East overlook lantern just past the archway framing the descent
      { x: -14.8, z: 20.6, rotY: -0.45 },
      // 3. Mid-slope curve lantern beside the cobblestone turn
      { x: -4.8, z: 13.6, rotY: 0.95 },
      // 4. Valley bridgehead approach lantern near the western river meadow
      { x: 11.2, z: 7.4, rotY: -0.25 },
    ];

    for (const spot of lanternSpots) {
      const minY = Math.min(
        terrain.getHeightAt(spot.x, spot.z),
        terrain.getHeightAt(spot.x - 0.45, spot.z),
        terrain.getHeightAt(spot.x + 0.45, spot.z),
        terrain.getHeightAt(spot.x, spot.z - 0.45),
        terrain.getHeightAt(spot.x, spot.z + 0.45)
      );
      const y = Math.max(WATER_LEVEL + 0.4, minY);

      const lanternRoot = new THREE.Group();
      lanternRoot.position.set(spot.x, y, spot.z);
      lanternRoot.rotation.y = spot.rotY;

      const stoneMesh = new THREE.Mesh(template.stoneGeo, stoneMat);
      stoneMesh.castShadow = true;
      stoneMesh.receiveShadow = true;
      lanternRoot.add(stoneMesh);

      const crystalMesh = new THREE.Mesh(template.crystalGeo, runeEmissiveMat);
      crystalMesh.castShadow = false;
      crystalMesh.receiveShadow = false;
      lanternRoot.add(crystalMesh);

      this.lanternGroup.add(lanternRoot);
    }
  }

  /**
   * Builds an arched Stone-and-Timber Valley Footbridge spanning the turquoise river
   * with beveled stone abutments, curved masonry stone arch supports, timber cross-braces,
   * chamfered handrail posts, continuous curved rails, and twin bridgehead stone lanterns!
   */
  private buildValleyFootbridge(
    wz: number,
    terrain: TerrainSystem,
    stoneMat: THREE.Material,
    runeEmissiveMat: THREE.Material,
    woodMat: THREE.Material
  ): void {
    const riverX = TerrainSystem.getRiverCenterX(wz);
    const halfW = TerrainSystem.getRiverHalfWidth(wz);
    const span = halfW * 2.28;
    const halfSpan = span * 0.5;
    const deckWidth = 4.1;
    const archRise = 1.95;
    const baseDeckY = WATER_LEVEL + 1.45;

    const root = new THREE.Group();
    root.position.set(riverX, baseDeckY, wz);

    const stoneParts: THREE.BufferGeometry[] = [];
    const woodParts: THREE.BufferGeometry[] = [];
    const crystalParts: THREE.BufferGeometry[] = [];

    const archHeightAt = (u: number): number => Math.cos(u * Math.PI) * archRise;
    const archSlopeAt = (u: number): number => -Math.sin(u * Math.PI) * (archRise * Math.PI / span);

    // --- A. Heavy Beveled Stone Abutment Piers & Wing Walls on Both Riverbanks ---
    const pierLanternTemplate = buildShrineLanternGeometries(true);

    for (const side of [-1, 1]) {
      const ax = side * (halfSpan - 0.6);
      const bankWorldX = riverX + side * (halfSpan + 1.4);
      const bankH = terrain.getHeightAt(bankWorldX, wz);
      const localBankY = bankH - baseDeckY;

      // Deep submerged masonry pier body (reaches well below riverbed y = -4.5)
      const pierH = 6.2;
      const pierBody = createChamferedBlockGeometry(3.2, pierH, deckWidth + 1.35, 0.18, 0.055, 0.72);
      pierBody.translate(ax, -pierH * 0.5 + 0.12, 0);
      stoneParts.push(pierBody);

      // Projecting beveled stone coping cap on abutment
      const coping = createChamferedBlockGeometry(3.55, 0.34, deckWidth + 1.68, 0.16, 0.045, 0.92);
      coping.translate(ax, 0.18, 0);
      stoneParts.push(coping);

      // Stepped stone wing walls & approach ramp connecting bridge deck smoothly to riverbank
      for (const zSide of [-1, 1]) {
        const parapet = createChamferedBlockGeometry(1.18, 0.92, 0.95, 0.1, 0.035, 0.88);
        parapet.translate(ax + side * 0.55, 0.68, zSide * (deckWidth * 0.5 + 0.18));
        stoneParts.push(parapet);
      }

      // 4 stepped approach stones sloping gently toward local bank terrain elevation
      for (let st = 0; st < 4; st++) {
        const frac = (st + 1) / 4;
        const stepX = ax + side * (1.75 + st * 0.92);
        const stepY = lerp(-0.08, Math.min(0.15, localBankY - 0.12), frac);
        const stepH = Math.max(0.55, 1.4 - st * 0.2);
        const stepSlab = createChamferedBlockGeometry(1.05, stepH, deckWidth + 0.3 - st * 0.15, 0.1, 0.04, 0.85);
        stepSlab.translate(stepX, stepY - stepH * 0.5 + 0.12, 0);
        stoneParts.push(stepSlab);
      }

      // Twin Bridgehead Stone Lanterns mounted on the upstream (+Z / vista-facing) stone abutments!
      const lanternStone = pierLanternTemplate.stoneGeo.clone();
      lanternStone.translate(ax + side * 0.55, 1.12, deckWidth * 0.5 + 0.18);
      stoneParts.push(lanternStone);

      const lanternCrystal = pierLanternTemplate.crystalGeo.clone();
      lanternCrystal.translate(ax + side * 0.55, 1.12, deckWidth * 0.5 + 0.18);
      crystalParts.push(lanternCrystal);
    }

    pierLanternTemplate.stoneGeo.dispose();
    pierLanternTemplate.crystalGeo.dispose();

    // --- B. Twin Curved Stone Arch Support Ribs Spanning Under the Bridge ---
    const archSegs = 15;
    const archClearSpan = span - 3.0;
    for (const zSide of [-1, 1]) {
      const zPos = zSide * (deckWidth * 0.42);
      for (let i = 0; i < archSegs; i++) {
        const u = (i + 0.5) / archSegs - 0.5;
        const vx = u * archClearSpan;
        const vy = archHeightAt(u) - 0.82 - (1.0 - Math.cos(u * Math.PI)) * 0.95;
        const slope = -Math.sin(u * Math.PI) * ((archRise + 0.95) * Math.PI / archClearSpan);
        const segLen = (archClearSpan / archSegs) * 1.08;

        const ribVoussoir = createVoussoirGeometry(segLen * 0.88, segLen * 1.04, 0.72, 0.62, 0.035);
        ribVoussoir.rotateZ(Math.atan(slope));
        ribVoussoir.translate(vx, vy, zPos);
        stoneParts.push(ribVoussoir);
      }
    }

    // --- C. Timber Stringer Beams & Diagonal Timber Cross-Braces ---
    const trussBays = 10;
    for (const zSide of [-1, 1]) {
      const zPos = zSide * (deckWidth * 0.42);

      for (let i = 0; i < trussBays; i++) {
        const u0 = i / trussBays - 0.5;
        const u1 = (i + 1) / trussBays - 0.5;
        const x0 = u0 * (span - 1.4);
        const x1 = u1 * (span - 1.4);
        const y0 = archHeightAt(u0) - 0.24;
        const y1 = archHeightAt(u1) - 0.24;

        // Curved main deck timber stringer beam
        const dx = x1 - x0;
        const dy = y1 - y0;
        const len = Math.hypot(dx, dy);
        const beam = createChamferedBlockGeometry(len + 0.08, 0.30, 0.28, 0.03, 0.015, 0.25);
        beam.rotateZ(Math.atan2(dy, dx));
        beam.translate((x0 + x1) * 0.5, (y0 + y1) * 0.5, zPos);
        woodParts.push(beam);

        // Diagonal timber cross-braces & vertical spandrel struts tying deck stringers to stone arch
        const midU = (u0 + u1) * 0.5;
        const midX = (x0 + x1) * 0.5;
        const deckMidY = archHeightAt(midU) - 0.30;
        const archMidY = archHeightAt(midU) - 0.75 - (1.0 - Math.cos(midU * Math.PI)) * 0.95;
        const strutH = Math.max(0.32, deckMidY - archMidY);

        if (strutH > 0.45) {
          // X-brace diagonals inside outer spandrel bays
          const diagLen = Math.hypot(dx * 0.85, strutH);
          const diagAng = Math.atan2(strutH, dx * 0.85);
          const d1 = createChamferedBlockGeometry(diagLen, 0.14, 0.16, 0.02, 0.01, 0.2);
          d1.rotateZ(diagAng);
          d1.translate(midX, (deckMidY + archMidY) * 0.5, zPos);
          woodParts.push(d1);

          const d2 = createChamferedBlockGeometry(diagLen, 0.14, 0.16, 0.02, 0.01, 0.2);
          d2.rotateZ(-diagAng);
          d2.translate(midX, (deckMidY + archMidY) * 0.5, zPos);
          woodParts.push(d2);
        }
      }
    }

    // Lateral cross-tie beams linking left & right stringers under the bridge deck
    for (let i = 1; i < trussBays; i++) {
      const u = i / trussBays - 0.5;
      const cx = u * (span - 1.4);
      const cy = archHeightAt(u) - 0.32;
      const tie = createChamferedBlockGeometry(0.24, 0.24, deckWidth * 0.92, 0.03, 0.015, 0.2);
      tie.translate(cx, cy, 0);
      woodParts.push(tie);
    }

    // --- D. Individually Chamfered Arched Timber Deck Planks ---
    const plankCount = 28;
    const rng = mulberry32(9904);
    for (let i = 0; i < plankCount; i++) {
      const u = i / (plankCount - 1) - 0.5;
      const px = u * (span - 1.2);
      const py = archHeightAt(u);
      const slope = archSlopeAt(u);
      const pw = ((span - 1.2) / plankCount) * 0.88;

      const plank = createChamferedBlockGeometry(
        pw,
        0.18 + (rng() - 0.5) * 0.02,
        deckWidth + (rng() - 0.5) * 0.14,
        0.03,
        0.018,
        0.35
      );
      plank.rotateZ(Math.atan(slope));
      plank.translate(px, py, 0);
      woodParts.push(plank);
    }

    // --- E. Chamfered Handrail Newel Posts, Balusters & Continuous Curved Handrails ---
    const postCount = 9;
    for (const zSide of [-1, 1]) {
      const railZ = zSide * (deckWidth * 0.5 - 0.14);

      for (let i = 0; i < postCount; i++) {
        const u = i / (postCount - 1) - 0.5;
        const px = u * (span - 1.8);
        const py = archHeightAt(u);
        const isEndPost = i === 0 || i === postCount - 1;
        const postH = isEndPost ? 1.42 : 1.24;
        const postW = isEndPost ? 0.28 : 0.22;

        // Chamfered timber post shaft
        const post = createChamferedBlockGeometry(postW, postH, postW, 0.04, 0.015, 0.32);
        post.translate(px, py + postH * 0.5 - 0.05, railZ);
        woodParts.push(post);

        // Sculpted pyramid finial cap atop each post
        const cap = createChamferedBlockGeometry(postW + 0.07, 0.12, postW + 0.07, 0.04, 0.02, 0.55);
        cap.translate(px, py + postH + 0.01, railZ);
        woodParts.push(cap);

        // Connect adjacent posts with upper curved handrail, lower kneerail & intermediate baluster
        if (i < postCount - 1) {
          const uNext = (i + 1) / (postCount - 1) - 0.5;
          const nx = uNext * (span - 1.8);
          const ny = archHeightAt(uNext);
          const dx = nx - px;
          const dy = ny - py;
          const segLen = Math.hypot(dx, dy);
          const ang = Math.atan2(dy, dx);

          const topRail = createChamferedBlockGeometry(segLen + 0.06, 0.14, 0.18, 0.03, 0.015, 0.5);
          topRail.rotateZ(ang);
          topRail.translate((px + nx) * 0.5, (py + ny) * 0.5 + 1.08, railZ);
          woodParts.push(topRail);

          const midRail = createChamferedBlockGeometry(segLen + 0.04, 0.10, 0.13, 0.02, 0.01, 0.3);
          midRail.rotateZ(ang);
          midRail.translate((px + nx) * 0.5, (py + ny) * 0.5 + 0.54, railZ);
          woodParts.push(midRail);

          // Twin slender vertical balusters between main newel posts
          for (const bFrac of [0.33, 0.67]) {
            const bx = lerp(px, nx, bFrac);
            const by = lerp(py, ny, bFrac);
            const bal = createChamferedBlockGeometry(0.09, 0.96, 0.09, 0.018, 0.01, 0.25);
            bal.translate(bx, by + 0.56, railZ);
            woodParts.push(bal);
          }
        }
      }
    }

    const mergedBridgeStone = mergeNormalized(stoneParts);
    const mergedBridgeWood = mergeNormalized(woodParts);
    const mergedBridgeCrystals = mergeNormalized(crystalParts);
    this.managedGeometries.push(mergedBridgeStone, mergedBridgeWood, mergedBridgeCrystals);

    const bridgeStoneMesh = new THREE.Mesh(mergedBridgeStone, stoneMat);
    bridgeStoneMesh.castShadow = true;
    bridgeStoneMesh.receiveShadow = true;
    root.add(bridgeStoneMesh);

    const bridgeWoodMesh = new THREE.Mesh(mergedBridgeWood, woodMat);
    bridgeWoodMesh.castShadow = true;
    bridgeWoodMesh.receiveShadow = true;
    root.add(bridgeWoodMesh);

    const bridgeCrystalMesh = new THREE.Mesh(mergedBridgeCrystals, runeEmissiveMat);
    bridgeCrystalMesh.castShadow = false;
    bridgeCrystalMesh.receiveShadow = false;
    root.add(bridgeCrystalMesh);

    this.bridgeGroup.add(root);
  }

  public dispose(): void {
    for (const geo of this.managedGeometries) {
      geo.dispose();
    }
    this.managedGeometries.length = 0;
  }
}
