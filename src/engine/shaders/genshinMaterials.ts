import * as THREE from 'three';
import type { SharedUniforms } from './types';
import {
  GENSHIN_FOG_FUNCS_GLSL,
  GENSHIN_LIGHTING_FUNCS_GLSL,
  GENSHIN_SHARED_UNIFORMS_GLSL,
  createGenshinUniformRefs,
} from './genshinLighting';

export interface GenshinAssetMaterials {
  cliffMaterial: THREE.ShaderMaterial;
  grassCapMaterial: THREE.ShaderMaterial;
  ruinStoneMaterial: THREE.ShaderMaterial;
  runeEmissiveMaterial: THREE.ShaderMaterial;
  ruinWoodMaterial: THREE.ShaderMaterial;
  vineLeafMaterial: THREE.ShaderMaterial;
}

/**
 * Factory creating unified Genshin Impact cel-shaded, real-shadow-receiving materials
 * for sculpted cliffs, boulders, overhanging cliff turf caps, Wind-Temple ruins,
 * glowing etched cyan runes, arched timber bridge, and draping 3D ivy vines.
 */
export function createGenshinAssetMaterials(
  shared: SharedUniforms,
  textures: {
    grassAlbedo: THREE.Texture;
    cliffAlbedo: THREE.Texture;
    cliffNormal: THREE.Texture;
    ruinStone: THREE.Texture;
    bark: THREE.Texture;
    canopyAtlas: THREE.Texture;
  }
): GenshinAssetMaterials {
  for (const t of [textures.grassAlbedo, textures.cliffAlbedo, textures.ruinStone, textures.bark]) {
    t.wrapS = THREE.RepeatWrapping;
    t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 8;
  }
  textures.cliffNormal.wrapS = THREE.RepeatWrapping;
  textures.cliffNormal.wrapT = THREE.RepeatWrapping;

  const baseRefs = createGenshinUniformRefs(shared);

  // 1. Stratified Cliff & Faceted Genshin Boulder Material (triplanar strata + normal map + vertex moss/AO/bevel)
  const cliffMaterial = new THREE.ShaderMaterial({
    uniforms: {
      ...baseRefs,
      uCliffMap: { value: textures.cliffAlbedo },
      uCliffNormal: { value: textures.cliffNormal },
      uGrassMap: { value: textures.grassAlbedo },
    },
    vertexShader: /* glsl */ `
      attribute vec3 color;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vColor;
      void main() {
        vColor = color;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      ${GENSHIN_SHARED_UNIFORMS_GLSL}
      uniform sampler2D uCliffMap;
      uniform sampler2D uCliffNormal;
      uniform sampler2D uGrassMap;

      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vColor;

      ${GENSHIN_LIGHTING_FUNCS_GLSL}
      ${GENSHIN_FOG_FUNCS_GLSL}

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);

        // Triplanar stratified cliff mapping so boulders & giant cliff bastions never stretch!
        vec3 triW = pow(abs(N), vec3(4.0));
        triW /= max(0.001, triW.x + triW.y + triW.z);
        vec2 uvX = vWorldPos.zy * 0.085;
        vec2 uvY = vWorldPos.xz * 0.085;
        vec2 uvZ = vWorldPos.xy * 0.085;

        vec3 cliffCol = texture2D(uCliffMap, uvX).rgb * triW.x
                      + texture2D(uCliffMap, uvY).rgb * triW.y
                      + texture2D(uCliffMap, uvZ).rgb * triW.z;

        vec3 cnX = texture2D(uCliffNormal, uvX).xyz * 2.0 - 1.0;
        vec3 cnZ = texture2D(uCliffNormal, uvZ).xyz * 2.0 - 1.0;
        vec3 shadingN = normalize(N + vec3(cnZ.x * triW.z, (cnX.y * triW.x + cnZ.y * triW.z) * 0.85, cnX.x * triW.x) * 0.52);

        // Painterly emerald moss on upward faces (driven by baked vertex color.r + normal.y)
        vec3 grassCol = texture2D(uGrassMap, vWorldPos.xz * 0.11).rgb * vec3(0.95, 1.08, 0.84);
        float mossMask = clamp(vColor.r * smoothstep(0.45, 0.82, N.y) * 0.92, 0.0, 0.88);
        vec3 albedo = mix(cliffCol, grassCol, mossMask);

        // Crisp anime sculpted bevel highlight on chiseled rock edges (vertex color.b)
        albedo += vec3(0.11, 0.12, 0.09) * vColor.b * (1.0 - mossMask);

        float shadowFactor = sampleGenshinShadow(vWorldPos, shadingN);
        vec3 lit = applyGenshinLighting(albedo, shadingN, V, shadowFactor, vColor.g, 0.14 * (1.0 - mossMask), 0.30);
        lit = applyGenshinFog(lit, vWorldPos, cameraPosition, uSunDir);

        gl_FragColor = vec4(lit, 1.0);
      }
    `,
  });

  // 2. Overhanging Emerald Cliff Turf Cap Material (matches terrain gouache meadow seamlessly!)
  const grassCapMaterial = new THREE.ShaderMaterial({
    uniforms: {
      ...baseRefs,
      uGrassMap: { value: textures.grassAlbedo },
    },
    vertexShader: /* glsl */ `
      attribute vec3 color;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vColor;
      void main() {
        vColor = color;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      ${GENSHIN_SHARED_UNIFORMS_GLSL}
      uniform sampler2D uGrassMap;

      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vColor;

      ${GENSHIN_LIGHTING_FUNCS_GLSL}
      ${GENSHIN_FOG_FUNCS_GLSL}

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 g1 = texture2D(uGrassMap, vWorldPos.xz * 0.10).rgb;
        vec3 g2 = texture2D(uGrassMap, vWorldPos.xz * 0.032 + vec2(0.3, 0.6)).rgb;
        vec3 albedo = mix(g1, g2, 0.4) * vec3(1.04, 1.12, 0.84);

        float shadowFactor = sampleGenshinShadow(vWorldPos, N);
        vec3 lit = applyGenshinLighting(albedo, N, V, shadowFactor, vColor.g, 0.04, 0.25);
        lit = applyGenshinFog(lit, vWorldPos, cameraPosition, uSunDir);

        gl_FragColor = vec4(lit, 1.0);
      }
    `,
  });

  // 3. Ancient Wind-Temple Weathered Limestone Material (Archway, Lanterns, Bridge Piers, Flagstones)
  const ruinStoneMaterial = new THREE.ShaderMaterial({
    uniforms: {
      ...baseRefs,
      uStoneMap: { value: textures.ruinStone },
      uGrassMap: { value: textures.grassAlbedo },
    },
    vertexShader: /* glsl */ `
      attribute vec3 color;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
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
      uniform sampler2D uStoneMap;
      uniform sampler2D uGrassMap;

      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vColor;

      ${GENSHIN_LIGHTING_FUNCS_GLSL}
      ${GENSHIN_FOG_FUNCS_GLSL}

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);

        vec3 stoneTex = texture2D(uStoneMap, vUv * 0.72).rgb;
        // Warm weathered Mondstadt pale ivory-limestone tone
        vec3 baseStone = mix(vec3(0.76, 0.78, 0.74), vec3(0.94, 0.92, 0.86), stoneTex.r) * (0.88 + 0.18 * stoneTex.g);

        // Lush moss clinging to upward stone ledges & weathered caps (vertex color.r)
        vec3 mossTex = texture2D(uGrassMap, vWorldPos.xz * 0.16).rgb * vec3(0.92, 1.06, 0.78);
        float mossAmt = clamp(vColor.r * smoothstep(0.45, 0.82, N.y) * 0.76, 0.0, 0.76);
        vec3 albedo = mix(baseStone, mossTex, mossAmt);

        // Crisp bevel highlights on carved architectural edges (vertex color.b)
        albedo += vec3(0.09, 0.09, 0.07) * vColor.b;

        float shadowFactor = sampleGenshinShadow(vWorldPos, N);
        vec3 lit = applyGenshinLighting(albedo, N, V, shadowFactor, vColor.g, 0.16 * (1.0 - mossAmt), 0.28);
        lit = applyGenshinFog(lit, vWorldPos, cameraPosition, uSunDir);

        gl_FragColor = vec4(lit, 1.0);
      }
    `,
  });

  // 4. Recessed Ancient Cyan Rune Inlay & Wayshrine Crystal Emissive Material
  const runeEmissiveMaterial = new THREE.ShaderMaterial({
    uniforms: {
      ...baseRefs,
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      ${GENSHIN_SHARED_UNIFORMS_GLSL}
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;

      ${GENSHIN_FOG_FUNCS_GLSL}

      void main() {
        float pulse = 0.82 + 0.24 * sin(uTime * 2.2 + vWorldPos.y * 0.85 + vWorldPos.x * 0.2);
        // Subtle HDR intensity (> 1.0) so UnrealBloomPass wraps the etched runes in a dreamy cyan halo
        vec3 col = vec3(0.32, 0.96, 1.15) * (1.18 * pulse);
        col = applyGenshinFog(col, vWorldPos, cameraPosition, uSunDir);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });

  // 5. Timber Bridge & Hanging Vine Stem Material
  const ruinWoodMaterial = new THREE.ShaderMaterial({
    uniforms: {
      ...baseRefs,
      uBarkMap: { value: textures.bark },
    },
    vertexShader: /* glsl */ `
      attribute vec3 color;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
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
      uniform sampler2D uBarkMap;

      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vColor;

      ${GENSHIN_LIGHTING_FUNCS_GLSL}
      ${GENSHIN_FOG_FUNCS_GLSL}

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 barkTex = texture2D(uBarkMap, vUv * 1.3).rgb;
        vec3 albedo = mix(vec3(0.48, 0.35, 0.24), barkTex * vec3(1.48, 1.28, 1.04), 0.70);

        float shadowFactor = sampleGenshinShadow(vWorldPos, N);
        vec3 lit = applyGenshinLighting(albedo, N, V, shadowFactor, vColor.g, 0.08, 0.22);
        lit = applyGenshinFog(lit, vWorldPos, cameraPosition, uSunDir);

        gl_FragColor = vec4(lit, 1.0);
      }
    `,
  });

  // 6. Draping 3D Hanging Ivy Vine Leaf Material (samples emerald canopy card cell with gentle breeze sway)
  const vineLeafMaterial = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {
      ...baseRefs,
      uMap: { value: textures.canopyAtlas },
    },
    vertexShader: /* glsl */ `
      uniform float uTime;
      uniform float uWindStrength;
      varying vec2 vAtlasUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      void main() {
        // Sample top-left emerald broadleaf cell (u: 0..0.5, v: 0.5..1.0)
        vAtlasUv = vec2(mix(0.02, 0.48, uv.x), mix(0.52, 0.98, uv.y));
        vec4 wp = modelMatrix * vec4(position, 1.0);
        float sway = sin(uTime * 2.1 + wp.x * 0.9 + wp.y * 0.6) * 0.055 * uWindStrength;
        wp.x += sway;
        wp.z += sway * 0.6;
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      ${GENSHIN_SHARED_UNIFORMS_GLSL}
      uniform sampler2D uMap;

      varying vec2 vAtlasUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;

      ${GENSHIN_LIGHTING_FUNCS_GLSL}
      ${GENSHIN_FOG_FUNCS_GLSL}

      void main() {
        vec4 tex = texture2D(uMap, vAtlasUv);
        if (tex.a < 0.42) discard;

        vec3 N = normalize(vWorldNormal);
        if (!gl_FrontFacing) N = -N;
        vec3 V = normalize(cameraPosition - vWorldPos);

        float shadowFactor = sampleGenshinShadow(vWorldPos, N);
        vec3 lit = applyGenshinLighting(tex.rgb * vec3(1.04, 1.08, 0.92), N, V, mix(0.55, 1.0, shadowFactor), 0.92, 0.0, 0.28);
        lit = applyGenshinFog(lit, vWorldPos, cameraPosition, uSunDir);
        gl_FragColor = vec4(lit, 1.0);
      }
    `,
  });

  return {
    cliffMaterial,
    grassCapMaterial,
    ruinStoneMaterial,
    runeEmissiveMaterial,
    ruinWoodMaterial,
    vineLeafMaterial,
  };
}
