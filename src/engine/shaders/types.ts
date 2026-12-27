import * as THREE from 'three';

/**
 * Shared uniform block synchronized across every stylized shader in the ORBIS engine,
 * including real directional shadow map sampling and 3-stop aerial perspective fog.
 */
export interface SharedUniforms {
  uTime: { value: number };
  uSunDir: { value: THREE.Vector3 };
  uSunColor: { value: THREE.Color };
  uShadowTint: { value: THREE.Color };
  uBounceColor: { value: THREE.Color };
  uFogNearColor: { value: THREE.Color };
  uFogFarColor: { value: THREE.Color };
  uFogDensity: { value: number };
  uWindStrength: { value: number };
  uCelSoftness: { value: number };
  // Real directional shadow map bound directly into custom GLSL shaders
  uShadowMap: { value: THREE.Texture | null };
  uShadowMatrix: { value: THREE.Matrix4 };
  uShadowTexelSize: { value: number };
  uShadowEnabled: { value: number };
}
