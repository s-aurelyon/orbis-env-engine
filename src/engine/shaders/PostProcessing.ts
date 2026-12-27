import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';

export interface GenshinPostOptions {
  bloomStrength?: number;
  bloomRadius?: number;
  bloomThreshold?: number;
  godRayStrength?: number;
  sunColor?: THREE.ColorRepresentation;
  vignetteStrength?: number;
  saturation?: number;
  contrast?: number;
  msaaSamples?: number;
}

/**
 * Shader definition for `GenshinGradingAndGodRaysPass`:
 * - Screen-space radial volumetric sunbeams / god rays streaming from `uSunScreenPos`
 *   with smooth off-screen / behind-camera visibility fade (`uSunVisibility`)
 * - Genshin Impact filmic color grading: gentle S-curve contrast, soft highlight roll-off,
 *   warm sunlit highlight lift, rich cool-teal shadow preservation, slight vibrance boost,
 *   and ultra-subtle cinematic edge vignette.
 */
export const GenshinGradingAndGodRaysShader = {
  name: 'GenshinGradingAndGodRaysShader',
  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    uSunScreenPos: { value: new THREE.Vector2(0.75, 0.78) },
    uSunVisibility: { value: 0.0 },
    uSunColor: { value: new THREE.Color('#fff2c6') },
    uGodRayStrength: { value: 0.24 },
    uGodRayDecay: { value: 0.94 },
    uGodRayDensity: { value: 0.72 },
    uAspect: { value: 16 / 9 },
    uContrast: { value: 0.13 },
    uSaturation: { value: 1.09 },
    uVignetteStrength: { value: 0.14 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform vec2 uSunScreenPos;
    uniform float uSunVisibility;
    uniform vec3 uSunColor;
    uniform float uGodRayStrength;
    uniform float uGodRayDecay;
    uniform float uGodRayDensity;
    uniform float uAspect;
    uniform float uContrast;
    uniform float uSaturation;
    uniform float uVignetteStrength;

    varying vec2 vUv;

    const int GOD_RAY_SAMPLES = 12;

    float genshinIGN(vec2 fragCoord) {
      return fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    }

    float genshinLuma(vec3 c) {
      return dot(c, vec3(0.2126, 0.7152, 0.0722));
    }

    void main() {
      vec4 baseSample = texture2D(tDiffuse, vUv);
      vec3 col = baseSample.rgb;

      // 1. Subtle radial volumetric sunbeams / god rays streaming from projected sun UV
      if (uGodRayStrength > 0.001 && uSunVisibility > 0.001) {
        vec2 toSun = vUv - uSunScreenPos;
        vec2 aspectDelta = toSun * vec2(uAspect, 1.0);
        float distToSun = length(aspectDelta);

        // Clamp max march span so wide-angle screen corners stay smooth and artifact-free
        float maxSpan = 0.85;
        vec2 clampedDelta = toSun * min(1.0, maxSpan / max(length(toSun), 0.0001));
        vec2 stepUv = clampedDelta * (uGodRayDensity / float(GOD_RAY_SAMPLES));

        // Interleaved gradient noise jitter removes radial banding across 20 taps
        float jitter = genshinIGN(gl_FragCoord.xy);
        vec2 sampleUv = vUv - stepUv * jitter;

        float decay = 1.0;
        float rayAccum = 0.0;
        float weightSum = 0.0;

        for (int i = 0; i < GOD_RAY_SAMPLES; i++) {
          sampleUv -= stepUv;
          // Softly mask samples that exit the viewport
          float inBounds =
            step(0.0, sampleUv.x) * step(sampleUv.x, 1.0) *
            step(0.0, sampleUv.y) * step(sampleUv.y, 1.0);

          vec3 tap = texture2D(tDiffuse, clamp(sampleUv, vec2(0.001), vec2(0.999))).rgb;
          float lum = genshinLuma(tap);
          float maxCh = max(tap.r, max(tap.g, tap.b));
          // Sky & sunlit gaps pass bright light; darker arches, cliffs, and trees occlude shafts
          float brightMask = smoothstep(0.62, 1.06, mix(lum, maxCh, 0.35));

          rayAccum += brightMask * decay * inBounds;
          weightSum += decay;
          decay *= uGodRayDecay;
        }

        float normalizedRay = rayAccum / max(weightSum, 0.0001);
        float radialFalloff = exp(-distToSun * 1.45);
        vec3 rayTint = mix(vec3(1.0, 0.96, 0.86), uSunColor * 1.15, 0.65);
        vec3 rays = rayTint * normalizedRay * radialFalloff * uGodRayStrength * uSunVisibility;

        // Soft additive knee prevents blowing out already-bright sky clouds
        col += rays * (1.0 - smoothstep(0.75, 1.45, genshinLuma(col)) * 0.55);
      }

      // 2. Soft filmic highlight shoulder roll-off (preserves authored midtones & darks,
      //    smoothly tames HDR bloom/sparkle/sun peaks without harsh digital clipping)
      vec3 shoulder = max(col - vec3(0.80), vec3(0.0));
      col = min(col, vec3(0.80)) + shoulder / (vec3(1.0) + shoulder * 1.15);

      // 3. Genshin Filmic Color Grading
      // 3a. Gentle S-curve contrast around midtones
      vec3 clamped01 = clamp(col, 0.0, 1.0);
      vec3 sCurve = clamped01 * clamped01 * (3.0 - 2.0 * clamped01);
      col = mix(col, sCurve, uContrast);

      // 3b. Warm sunlit highlight lift + rich cool-teal shadow preservation
      float luma = genshinLuma(col);
      float shadowMask = pow(1.0 - clamp(luma, 0.0, 1.0), 2.1);
      float highlightMask = smoothstep(0.45, 1.0, luma);

      // Preserve luminous cool-teal shadows instead of muddy gray
      col *= mix(vec3(1.0), vec3(0.955, 1.01, 1.055), shadowMask * 0.36);
      // Warm sunlit golden lift on upper midtones & highlights
      col *= mix(vec3(1.0), vec3(1.035, 1.015, 0.965), highlightMask * 0.34);

      // 3c. Vibrance-aware subtle saturation boost
      float postLuma = genshinLuma(col);
      float maxC = max(col.r, max(col.g, col.b));
      float minC = min(col.r, min(col.g, col.b));
      float sat = maxC - minC;
      float vibranceGain = mix(uSaturation, 1.0 + (uSaturation - 1.0) * 0.35, clamp(sat * 1.35, 0.0, 1.0));
      col = mix(vec3(postLuma), col, vibranceGain);

      // 3d. Ultra-subtle cinematic edge vignette (tinted gently cool-blue, never muddy black)
      vec2 centered = (vUv - 0.5) * vec2(1.12, 1.0);
      float vig = smoothstep(0.54, 1.32, length(centered));
      col = mix(col, col * vec3(0.84, 0.88, 0.94), vig * uVignetteStrength);

      gl_FragColor = vec4(clamp(col, 0.0, 1.0), baseSample.a);
    }
  `,
};

/**
 * Custom `ShaderPass` implementing Genshin Impact screen-space radial god rays
 * and filmic anime color grading.
 */
export class GenshinGradingAndGodRaysPass extends ShaderPass {
  constructor(options: GenshinPostOptions = {}) {
    super(GenshinGradingAndGodRaysShader);

    if (options.godRayStrength !== undefined) {
      this.uniforms.uGodRayStrength.value = options.godRayStrength;
    }
    if (options.sunColor !== undefined) {
      (this.uniforms.uSunColor.value as THREE.Color).set(options.sunColor);
    }
    if (options.vignetteStrength !== undefined) {
      this.uniforms.uVignetteStrength.value = options.vignetteStrength;
    }
    if (options.saturation !== undefined) {
      this.uniforms.uSaturation.value = options.saturation;
    }
    if (options.contrast !== undefined) {
      this.uniforms.uContrast.value = options.contrast;
    }
  }
}

/**
 * Full-screen Genshin Impact post-processing pipeline wrapping Three.js `EffectComposer`:
 * 1. `RenderPass` into a HalfFloat (and MSAA-enabled on WebGL2) HDR render target
 * 2. Calibrated `UnrealBloomPass` for subtle glow on golden cloud rims, water sparkles, and cyan runes
 * 3. `GenshinGradingAndGodRaysPass` for radial sunbeams & Genshin filmic color grading
 */
export class GenshinPostPipeline {
  public readonly composer: EffectComposer;
  public readonly renderPass: RenderPass;
  public readonly bloomPass: UnrealBloomPass;
  public readonly gradingPass: GenshinGradingAndGodRaysPass;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly tmpCamForward = new THREE.Vector3();
  private readonly tmpSunDir = new THREE.Vector3();
  private readonly tmpSunPoint = new THREE.Vector3();

  constructor(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.Camera,
    options: GenshinPostOptions = {}
  ) {
    this.renderer = renderer;

    const size = renderer.getSize(new THREE.Vector2());
    const pixelRatio = renderer.getPixelRatio();
    const width = Math.max(1, Math.floor(size.x * pixelRatio));
    const height = Math.max(1, Math.floor(size.y * pixelRatio));

    const requestedSamples = options.msaaSamples ?? 4;
    const samples = renderer.capabilities.isWebGL2
      ? Math.min(requestedSamples, renderer.capabilities.maxSamples)
      : 0;

    const renderTarget = new THREE.WebGLRenderTarget(width, height, {
      type: THREE.HalfFloatType,
      samples,
    });
    renderTarget.texture.name = 'GenshinPostPipeline.hdrTarget';

    this.composer = new EffectComposer(renderer, renderTarget);
    this.composer.setPixelRatio(pixelRatio);
    this.composer.setSize(size.x, size.y);

    // 1. Main scene pass
    this.renderPass = new RenderPass(scene, camera);
    this.composer.addPass(this.renderPass);

    // 2. Calibrated UnrealBloomPass: subtle luminous glow on bright sun rims, water glints, & cyan runes
    const bloomStrength = options.bloomStrength ?? 0.24;
    const bloomRadius = options.bloomRadius ?? 0.52;
    const bloomThreshold = options.bloomThreshold ?? 0.86;
    this.bloomPass = new UnrealBloomPass(
      new THREE.Vector2(Math.max(1, Math.floor(width * 0.5)), Math.max(1, Math.floor(height * 0.5))),
      bloomStrength,
      bloomRadius,
      bloomThreshold
    );
    this.composer.addPass(this.bloomPass);

    // 3. Radial volumetric sunbeams + Genshin filmic color grading final pass
    this.gradingPass = new GenshinGradingAndGodRaysPass(options);
    this.gradingPass.uniforms.uAspect.value = size.x / Math.max(size.y, 1);
    this.composer.addPass(this.gradingPass);
  }

  /** Renders the full post-processed frame. */
  public render(deltaTime?: number): void {
    this.composer.render(deltaTime);
  }

  /** Updates render target, bloom mip chain, and aspect uniforms on viewport resize. */
  public setSize(w: number, h: number): void {
    const safeW = Math.max(1, w);
    const safeH = Math.max(1, h);
    const pixelRatio = this.renderer.getPixelRatio();
    this.composer.setPixelRatio(pixelRatio);
    this.composer.setSize(safeW, safeH);
    this.gradingPass.uniforms.uAspect.value = safeW / safeH;
  }

  /**
   * Projects the world-space directional sun vector into screen UV `[0..1]` for radial god rays
   * and computes a smooth visibility factor that fades gracefully as the sun moves off-screen,
   * below the horizon, or behind the camera.
   */
  public updateSunScreenPos(camera: THREE.Camera, sunDir: THREE.Vector3): void {
    this.tmpSunDir.copy(sunDir).normalize();
    camera.getWorldDirection(this.tmpCamForward);

    const facing = this.tmpCamForward.dot(this.tmpSunDir);

    // Fade smoothly to 0 well before facing <= 0 so behind-camera projection never flips rays
    const facingFade = smoothstepJS(0.05, 0.42, facing);
    // Fade gracefully if the sun sinks below the horizon
    const elevationFade = smoothstepJS(-0.04, 0.14, this.tmpSunDir.y);

    if (facingFade <= 0.0001 || elevationFade <= 0.0001) {
      this.gradingPass.uniforms.uSunVisibility.value = 0.0;
      return;
    }

    // Project a far point along sun direction relative to camera world position
    camera.getWorldPosition(this.tmpSunPoint);
    this.tmpSunPoint.addScaledVector(this.tmpSunDir, 350.0);
    this.tmpSunPoint.project(camera);

    const u = this.tmpSunPoint.x * 0.5 + 0.5;
    const v = this.tmpSunPoint.y * 0.5 + 0.5;

    // Allow sunbeams entering gently from just outside viewport borders, then fade smoothly
    const offscreenDist = Math.max(Math.abs(u - 0.5) - 0.5, Math.abs(v - 0.5) - 0.5, 0.0);
    const edgeFade = 1.0 - smoothstepJS(0.18, 0.88, offscreenDist);

    const sunUv = this.gradingPass.uniforms.uSunScreenPos.value as THREE.Vector2;
    sunUv.set(clampJS(u, -0.5, 1.5), clampJS(v, -0.5, 1.5));
    this.gradingPass.uniforms.uSunVisibility.value = facingFade * elevationFade * edgeFade;
  }

  /** Sets the UnrealBloomPass intensity (clamped >= 0). */
  public setBloomStrength(v: number): void {
    this.bloomPass.strength = Math.max(0, v);
  }

  /** Sets the radial volumetric god-ray intensity (clamped >= 0). */
  public setGodRayStrength(v: number): void {
    this.gradingPass.uniforms.uGodRayStrength.value = Math.max(0, v);
  }

  /** Sets the UnrealBloomPass luminance threshold. */
  public setBloomThreshold(v: number): void {
    this.bloomPass.threshold = Math.max(0, v);
  }

  /** Updates the sunbeam tint color to match time-of-day lighting presets. */
  public setSunColor(color: THREE.ColorRepresentation): void {
    (this.gradingPass.uniforms.uSunColor.value as THREE.Color).set(color);
  }

  /** Releases GPU render targets and pass materials. */
  public dispose(): void {
    this.bloomPass.dispose();
    this.gradingPass.dispose();
    this.composer.dispose();
  }
}

function clampJS(x: number, minVal: number, maxVal: number): number {
  return Math.max(minVal, Math.min(maxVal, x));
}

function smoothstepJS(edge0: number, edge1: number, x: number): number {
  const t = clampJS((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}
