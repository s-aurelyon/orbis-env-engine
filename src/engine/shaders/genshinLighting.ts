import * as THREE from 'three';
import type { SharedUniforms } from './types';

/**
 * Uniform declarations for the real directional shadow map sampling pipeline.
 * Include alongside your material uniforms (or use `GENSHIN_SHARED_UNIFORMS_GLSL`
 * to declare the entire `SharedUniforms` block at once).
 */
export const GENSHIN_SHADOW_UNIFORMS_GLSL = /* glsl */ `
uniform sampler2D uShadowMap;
uniform mat4 uShadowMatrix;
uniform float uShadowTexelSize;
uniform float uShadowEnabled;
`;

/**
 * Convenience GLSL declaration block matching every field of `SharedUniforms`.
 * Use this at the top of custom fragment shaders to avoid repeating uniform declarations.
 */
export const GENSHIN_SHARED_UNIFORMS_GLSL = /* glsl */ `
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uShadowTint;
uniform vec3 uBounceColor;
uniform vec3 uFogNearColor;
uniform vec3 uFogFarColor;
uniform float uFogDensity;
uniform float uWindStrength;
uniform float uCelSoftness;
${GENSHIN_SHADOW_UNIFORMS_GLSL}
`;

/**
 * Core Genshin-style lighting & real directional shadow map GLSL functions.
 *
 * Expects these uniforms to be declared in the fragment shader:
 * - Shadow uniforms (`GENSHIN_SHADOW_UNIFORMS_GLSL`):
 *   `uShadowMap`, `uShadowMatrix`, `uShadowTexelSize`, `uShadowEnabled`
 * - Lighting uniforms:
 *   `uSunDir`, `uSunColor`, `uShadowTint`, `uBounceColor`, `uCelSoftness`
 *
 * Shadow depth unpacking matches Three.js r174 `WebGLShadowMap` (`RGBADepthPacking`
 * in `MeshDepthMaterial` + `packing.glsl.js` `UnpackFactors4`, MSB in `.r`, LSB in `.a`).
 */
export const GENSHIN_LIGHTING_FUNCS_GLSL = /* glsl */ `
// Three.js r174 RGBADepthPacking unpack constants (verified against three.module.js packing chunk)
const float GENSHIN_UNPACK_DOWNSCALE = 255.0 / 256.0;
const vec4 GENSHIN_PACK_FACTORS = vec4(1.0, 256.0, 65536.0, 16777216.0);
const vec4 GENSHIN_UNPACK_FACTORS4 = vec4(
  GENSHIN_UNPACK_DOWNSCALE / GENSHIN_PACK_FACTORS.rgb,
  1.0 / GENSHIN_PACK_FACTORS.a
);

float genshinUnpackRGBAToDepth(const in vec4 v) {
  return dot(v, GENSHIN_UNPACK_FACTORS4);
}

float genshinShadowCompare(vec2 uv, float compareDepth) {
  vec2 clampedUv = clamp(uv, vec2(0.001), vec2(0.999));
  float storedDepth = genshinUnpackRGBAToDepth(texture2D(uShadowMap, clampedUv));
  return step(compareDepth, storedDepth);
}

/**
 * 9-tap Interleaved-Gradient-Noise rotated Poisson/PCF soft directional shadow sampling.
 * Uses slope-scaled normal-offset bias to prevent shadow acne without Peter Panning,
 * plus smooth shadow frustum edge fading so shadows never hard-clip or pop.
 *
 * Returns 1.0 when fully lit, 0.0 when fully occluded by a cast shadow.
 */
float sampleGenshinShadow(vec3 worldPos, vec3 worldNormal) {
  if (uShadowEnabled < 0.5) {
    return 1.0;
  }

  vec3 N = normalize(worldNormal);
  vec3 L = normalize(uSunDir);
  float ndl = clamp(dot(N, L), 0.0, 1.0);

  // Slope-scaled normal-offset bias eliminates acne on hills, cliffs, and stone edges
  float normalBias = 0.08 + 0.24 * (1.0 - ndl);
  vec3 biasedPos = worldPos + N * normalBias;

  // Three.js DirectionalLight.shadow.matrix already includes the [0.5, 0.5, 0.5] bias transform
  vec4 shadowCoord = uShadowMatrix * vec4(biasedPos, 1.0);
  vec3 proj = shadowCoord.xyz / max(shadowCoord.w, 0.0001);

  if (
    proj.x <= 0.0 || proj.x >= 1.0 ||
    proj.y <= 0.0 || proj.y >= 1.0 ||
    proj.z <= 0.0 || proj.z >= 1.0
  ) {
    return 1.0;
  }

  // Smoothly fade shadows toward lit (1.0) near the orthographic shadow frustum borders
  float edgeX = smoothstep(0.0, 0.08, proj.x) * (1.0 - smoothstep(0.92, 1.0, proj.x));
  float edgeY = smoothstep(0.0, 0.08, proj.y) * (1.0 - smoothstep(0.92, 1.0, proj.y));
  float edgeZ = 1.0 - smoothstep(0.94, 1.0, proj.z);
  float frustumFade = edgeX * edgeY * edgeZ;

  // Small constant + slope depth bias against remaining quantization acne
  float compareDepth = proj.z - (0.0006 + 0.0009 * (1.0 - ndl));

  // Interleaved Gradient Noise per-pixel rotation removes regular PCF banding
  float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  float angle = ign * 6.2831853;
  float ca = cos(angle);
  float sa = sin(angle);
  mat2 rot = mat2(ca, -sa, sa, ca);

  // Filter radius scaled by shadow map texel size for soft stylized penumbras
  float radius = max(uShadowTexelSize, 0.00025) * 1.9;

  // Unrolled 9-tap Poisson disk (GLSL ES 1.00 & WebGL2 compatible)
  float sum = 0.0;
  sum += genshinShadowCompare(proj.xy + rot * vec2( 0.0000,  0.0000) * radius, compareDepth);
  sum += genshinShadowCompare(proj.xy + rot * vec2( 0.4210,  0.1180) * radius, compareDepth);
  sum += genshinShadowCompare(proj.xy + rot * vec2(-0.3780,  0.2410) * radius, compareDepth);
  sum += genshinShadowCompare(proj.xy + rot * vec2( 0.0940, -0.4620) * radius, compareDepth);
  sum += genshinShadowCompare(proj.xy + rot * vec2( 0.8420, -0.3410) * radius, compareDepth);
  sum += genshinShadowCompare(proj.xy + rot * vec2(-0.8150, -0.4120) * radius, compareDepth);
  sum += genshinShadowCompare(proj.xy + rot * vec2(-0.2140,  0.8860) * radius, compareDepth);
  sum += genshinShadowCompare(proj.xy + rot * vec2( 0.5680,  0.7420) * radius, compareDepth);
  sum += genshinShadowCompare(proj.xy + rot * vec2(-0.6920,  0.6140) * radius, compareDepth);

  float shadow = sum / 9.0;
  return mix(1.0, shadow, frustumFade);
}

/**
 * Unified Genshin Impact 3-band cel-shading + colored cast shadows + sky-to-ground bounce GI
 * + crisp Fresnel sun rim + subtle stylized specular sheen.
 *
 * @param albedo       Base surface color
 * @param N            World-space surface normal
 * @param V            World-space view direction (normalize(cameraPosition - worldPos))
 * @param shadowFactor Cast shadow visibility from sampleGenshinShadow() [0..1]
 * @param ao           Ambient occlusion / crevice grounding [0..1] (1.0 = unoccluded)
 * @param specStrength Stylized specular sheen strength [0..1]
 * @param rimStrength  Fresnel sun rim highlight strength [0..1]
 */
vec3 applyGenshinLighting(
  vec3 albedo,
  vec3 N,
  vec3 V,
  float shadowFactor,
  float ao,
  float specStrength,
  float rimStrength
) {
  vec3 n = normalize(N);
  vec3 v = normalize(V);
  vec3 l = normalize(uSunDir);

  float clampedShadow = clamp(shadowFactor, 0.0, 1.0);
  float clampedAO = clamp(ao, 0.0, 1.0);
  float softness = max(uCelSoftness, 0.015);

  // Soft half-Lambert cel ramp modulated by cast shadow & AO so cast shadows fall into
  // the lush cool blue-teal uShadowTint band rather than multiplying to harsh black
  float ndl = dot(n, l);
  float halfLambert = ndl * 0.5 + 0.5;
  float directTerm = halfLambert * mix(0.28, 1.0, clampedShadow) * mix(0.68, 1.0, clampedAO);

  float band1 = smoothstep(0.45 - softness, 0.45 + softness, directTerm);
  float band2 = smoothstep(0.74 - softness * 0.85, 0.74 + softness * 0.85, directTerm) * clampedShadow;

  // 3-band palette: cool blue-teal shadow -> rich sunlit midtone -> luminous golden highlight
  vec3 shadowTone = mix(vec3(0.46, 0.56, 0.68), uShadowTint * 1.22, 0.72);
  vec3 shadowCol = albedo * shadowTone;
  vec3 midCol = albedo * mix(vec3(0.96), uSunColor * 1.02, 0.24);
  vec3 litCol = albedo * mix(vec3(1.06), uSunColor * 1.18, 0.46);

  vec3 shaded = mix(shadowCol, midCol, band1);
  shaded = mix(shaded, litCol, band2 * 0.60);

  // Painterly warm subsurface shift right along the cel shadow terminator
  float terminator = 4.0 * band1 * (1.0 - band1) * clampedShadow;
  shaded += albedo * uSunColor * terminator * 0.075;

  // Sky-to-ground hemisphere bounce GI so shadow undersides glow with warm grass / sky fill
  float hemiUp = smoothstep(-0.65, 0.75, n.y);
  vec3 skyFill = mix(uShadowTint * 1.32, vec3(0.58, 0.82, 0.98), 0.42);
  vec3 hemiBounce = mix(uBounceColor, skyFill, hemiUp);
  float shadowRegion = 1.0 - band1 * 0.74;
  shaded += albedo * hemiBounce * shadowRegion * (0.26 + 0.22 * clampedAO);

  // Crisp view-dependent Fresnel sun rim on sunlit silhouettes
  if (rimStrength > 0.001) {
    float ndv = clamp(dot(n, v), 0.0, 1.0);
    float fresnel = pow(1.0 - ndv, 3.2);
    float rimMask = smoothstep(0.18, 0.72, fresnel) * mix(0.18, 1.0, band1) * mix(0.28, 1.0, clampedShadow);
    shaded += uSunColor * rimMask * rimStrength * 0.52;
  }

  // Controlled stylized Blinn-Phong specular sheen
  if (specStrength > 0.001) {
    vec3 h = normalize(l + v);
    float ndh = max(dot(n, h), 0.0);
    float rawSpec = pow(ndh, 36.0);
    float stylizedSpec = smoothstep(0.22, 0.52, rawSpec) * 0.72 + rawSpec * 0.28;
    shaded += uSunColor * stylizedSpec * specStrength * clampedShadow * band1 * 0.55;
  }

  // Gentle AO grounding in crevices
  shaded *= mix(0.76, 1.0, clampedAO);
  return shaded;
}
`;

/**
 * Height-aware 3-stop aerial perspective fog GLSL function.
 *
 * Expects these uniforms to be declared in the fragment shader:
 * `uFogNearColor`, `uFogFarColor`, `uFogDensity`, `uSunColor`
 */
export const GENSHIN_FOG_FUNCS_GLSL = /* glsl */ `
/**
 * Height-aware 3-stop Genshin aerial perspective fog:
 * Blends smoothly from near sunlit warm valley mist (uFogNearColor)
 * -> luminous azure mid-distance veil -> far cerulean mountain haze (uFogFarColor),
 * with subtle forward Mie sun-scatter glow when looking toward the sun.
 */
vec3 applyGenshinFog(vec3 color, vec3 worldPos, vec3 camPos, vec3 sunDir) {
  vec3 toFrag = worldPos - camPos;
  float dist = length(toFrag);
  vec3 viewDir = toFrag / max(dist, 0.0001);
  vec3 sunD = normalize(sunDir);

  // Lower valley floors gather slightly richer sunlit mist; high peaks sit in cleaner air
  float valleyMist = exp(-max(0.0, worldPos.y + 4.0) * 0.020);
  float heightScale = 0.68 + 0.52 * valleyMist;
  float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.52) * heightScale);
  fogFactor = clamp(fogFactor, 0.0, 0.94);

  // 3-stop aerial perspective color ramp: near warm valley mist -> luminous mid veil -> far cerulean haze
  float distT = smoothstep(26.0, 175.0, dist);
  float stop1 = smoothstep(0.0, 0.52, distT);
  float stop2 = smoothstep(0.38, 1.0, distT);

  vec3 midFogColor = mix(uFogNearColor, uFogFarColor, 0.46) * 1.04;
  vec3 fogColor = mix(uFogNearColor, midFogColor, stop1);
  fogColor = mix(fogColor, uFogFarColor, clamp(stop2 + (1.0 - valleyMist) * 0.20, 0.0, 1.0));

  // Subtle forward Mie sun-scatter glow when gazing toward the sun
  float sunAlign = max(dot(viewDir, sunD), 0.0);
  float sunAboveHorizon = smoothstep(-0.08, 0.16, sunD.y);
  float mieGlow = (pow(sunAlign, 5.0) * 0.36 + pow(sunAlign, 18.0) * 0.32) * sunAboveHorizon;
  fogColor += uSunColor * mieGlow * (0.30 + 0.70 * distT);

  return mix(color, fogColor, fogFactor);
}
`;

/**
 * Mapped uniform dictionary type assignable directly to Three.js `ShaderMaterial` uniforms
 * while preserving exact strongly-typed `.value` accessors.
 */
export type GenshinUniformRefs = {
  [K in keyof SharedUniforms]: SharedUniforms[K];
};

/**
 * Constructs a fresh `SharedUniforms` block initialized to the default Golden Hour
 * Genshin Impact highlands lighting, bounce GI, 3-stop aerial fog, and shadow map state.
 */
export function createSharedUniforms(): SharedUniforms {
  return {
    uTime: { value: 0 },
    uSunDir: { value: new THREE.Vector3(0.6, 0.45, 0.5).normalize() },
    uSunColor: { value: new THREE.Color('#fff2c6') },
    uShadowTint: { value: new THREE.Color('#3d6a8c') },
    uBounceColor: { value: new THREE.Color('#5a8f63') },
    uFogNearColor: { value: new THREE.Color('#dcefd8') },
    uFogFarColor: { value: new THREE.Color('#8ec8e8') },
    uFogDensity: { value: 0.0038 },
    uWindStrength: { value: 1.0 },
    uCelSoftness: { value: 0.14 },
    uShadowMap: { value: null },
    uShadowMatrix: { value: new THREE.Matrix4() },
    uShadowTexelSize: { value: 1 / 2048 },
    uShadowEnabled: { value: 0 },
  };
}

/**
 * Returns a plain uniform dictionary referencing the exact live `{ value }` objects
 * from `shared`, ready to spread into any `THREE.ShaderMaterial`'s `uniforms` option:
 *
 * ```ts
 * new THREE.ShaderMaterial({
 *   uniforms: {
 *     ...createGenshinUniformRefs(shared),
 *     uMap: { value: albedoTex },
 *   },
 * });
 * ```
 */
export function createGenshinUniformRefs(shared: SharedUniforms): GenshinUniformRefs {
  return {
    uTime: shared.uTime,
    uSunDir: shared.uSunDir,
    uSunColor: shared.uSunColor,
    uShadowTint: shared.uShadowTint,
    uBounceColor: shared.uBounceColor,
    uFogNearColor: shared.uFogNearColor,
    uFogFarColor: shared.uFogFarColor,
    uFogDensity: shared.uFogDensity,
    uWindStrength: shared.uWindStrength,
    uCelSoftness: shared.uCelSoftness,
    uShadowMap: shared.uShadowMap,
    uShadowMatrix: shared.uShadowMatrix,
    uShadowTexelSize: shared.uShadowTexelSize,
    uShadowEnabled: shared.uShadowEnabled,
  };
}

/**
 * Synchronizes the directional shadow map texture, matrix, texel size, and enabled flag
 * on `shared` from a Three.js `DirectionalLight`. Call each frame after rendering (or
 * after `sunLight.shadow.updateMatrices(sunLight)`) once `sunLight.shadow.map` is allocated.
 */
export function syncDirectionalShadowUniforms(
  shared: SharedUniforms,
  sunLight: THREE.DirectionalLight
): void {
  const shadow = sunLight.shadow;
  if (sunLight.castShadow && shadow.map !== null) {
    shared.uShadowMap.value = shadow.map.texture;
    shared.uShadowMatrix.value.copy(shadow.matrix);
    const maxDim = Math.max(shadow.mapSize.x, shadow.mapSize.y, 1);
    shared.uShadowTexelSize.value = 1 / maxDim;
    shared.uShadowEnabled.value = 1;
  } else {
    shared.uShadowEnabled.value = 0;
  }
}
