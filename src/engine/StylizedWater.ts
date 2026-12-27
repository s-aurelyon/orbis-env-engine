import * as THREE from 'three';
import type { SharedUniforms } from './Atmosphere';
import { TerrainSystem, WATER_LEVEL, WORLD_SIZE } from './TerrainSystem';

/**
 * Stylized Genshin / DragonSword Turquoise River & Cascading Waterfalls.
 * Features translucent turquoise-to-cerulean water tinting, animated shoreline foam,
 * sparkling sun reflections, and cascading waterfall ribbons down the eastern cliffs.
 */
export class StylizedWater {
  public readonly riverMesh: THREE.Mesh;
  public readonly waterfallGroup: THREE.Group;

  constructor(
    scene: THREE.Scene,
    terrain: TerrainSystem,
    shared: SharedUniforms
  ) {
    // High-subdivision water plane storing underlying terrain depth in vertex attribute
    // so the shader can paint crisp shoreline foam & turquoise shallows without a second depth pass!
    const segs = 120;
    const waterGeo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, segs, segs);
    waterGeo.rotateX(-Math.PI / 2);

    const pos = waterGeo.attributes.position as THREE.BufferAttribute;
    const depths = new Float32Array(pos.count);
    for (let i = 0; i < pos.count; i++) {
      const wx = pos.getX(i);
      const wz = pos.getZ(i);
      const groundY = terrain.getHeightAt(wx, wz);
      depths[i] = WATER_LEVEL - groundY;
    }
    waterGeo.setAttribute('aDepth', new THREE.BufferAttribute(depths, 1));

    const waterMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        uTime: shared.uTime,
        uSunDir: shared.uSunDir,
        uSunColor: shared.uSunColor,
        uFogColor: shared.uFogColor,
        uFogDensity: shared.uFogDensity,
      },
      vertexShader: /* glsl */ `
        attribute float aDepth;
        uniform float uTime;
        varying vec3 vWorldPos;
        varying float vDepth;
        void main() {
          vDepth = aDepth;
          vec3 p = position;
          p.y += sin(p.x * 0.35 + uTime * 2.0) * 0.045 + cos(p.z * 0.28 - uTime * 1.7) * 0.045;
          vec4 wp = modelMatrix * vec4(p, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uFogColor;
        uniform float uFogDensity;

        varying vec3 vWorldPos;
        varying float vDepth;

        float hash(vec2 p) {
          return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
        }

        float noise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
            mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
            f.y
          );
        }

        void main() {
          if (vDepth < -0.15) discard;

          // Scrolling stylized water ripples
          vec2 flowUv1 = vWorldPos.xz * 0.16 + vec2(0.0, -uTime * 0.52);
          vec2 flowUv2 = vWorldPos.xz * 0.28 + vec2(uTime * 0.14, -uTime * 0.36);
          float r1 = noise(flowUv1);
          float r2 = noise(flowUv2);
          float ripple = r1 * 0.6 + r2 * 0.4;

          // Luminous Genshin turquoise shallows -> deep cerulean river channel
          float depthT = clamp(vDepth / 3.2, 0.0, 1.0);
          vec3 shallowCol = vec3(0.24, 0.80, 0.78);
          vec3 deepCol    = vec3(0.08, 0.44, 0.66);
          vec3 col = mix(shallowCol, deepCol, smoothstep(0.0, 1.0, depthT));

          // Stylized caustics / flowing light streaks
          float streak = smoothstep(0.66, 0.84, ripple);
          col = mix(col, vec3(0.65, 0.95, 0.96), streak * 0.32);

          // Crisp anime white shoreline foam wave
          float shoreWave = sin(vDepth * 8.0 - uTime * 3.0 + ripple * 4.5) * 0.5 + 0.5;
          float shoreFoam = (1.0 - smoothstep(0.0, 0.85, vDepth)) * smoothstep(0.32, 0.68, shoreWave + (0.45 - vDepth));
          col = mix(col, vec3(0.95, 0.99, 1.0), clamp(shoreFoam, 0.0, 1.0));

          // Sun specular sparkles across the river surface
          vec3 N = normalize(vec3((r1 - 0.5) * 0.28, 1.0, (r2 - 0.5) * 0.28));
          vec3 V = normalize(cameraPosition - vWorldPos);
          vec3 H = normalize(normalize(uSunDir) + V);
          float spec = pow(max(dot(N, H), 0.0), 72.0);
          col += uSunColor * smoothstep(0.22, 0.65, spec) * 0.95;

          // Sky Fresnel reflection tint
          float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
          col = mix(col, mix(uFogColor, vec3(0.75, 0.94, 1.0), 0.5), fresnel * 0.36);

          float dist = length(cameraPosition - vWorldPos);
          float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.55) * 1.15);
          col = mix(col, uFogColor, clamp(fogFactor, 0.0, 0.92));

          float alpha = smoothstep(-0.08, 0.35, vDepth) * 0.88;
          gl_FragColor = vec4(col, clamp(alpha + shoreFoam * 0.4, 0.0, 0.96));
        }
      `,
    });

    this.riverMesh = new THREE.Mesh(waterGeo, waterMat);
    this.riverMesh.position.y = WATER_LEVEL;
    this.riverMesh.name = 'TurquoiseRiver';
    scene.add(this.riverMesh);

    // Cascading Eastern Cliff Waterfalls (matching the concept art's right-hand cliffs!)
    this.waterfallGroup = new THREE.Group();
    this.waterfallGroup.name = 'StylizedWaterfalls';

    const waterfallMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: shared.uTime,
        uSunColor: shared.uSunColor,
        uFogColor: shared.uFogColor,
        uFogDensity: shared.uFogDensity,
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        varying vec3 vWorldPos;
        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform vec3 uSunColor;
        uniform vec3 uFogColor;
        uniform float uFogDensity;
        varying vec2 vUv;
        varying vec3 vWorldPos;

        float hash(vec2 p) {
          return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
        }
        float noise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
            mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
            f.y
          );
        }

        void main() {
          // Fast vertical scrolling anime foam ribbons
          float n1 = noise(vec2(vUv.x * 7.5, vUv.y * 5.0 + uTime * 2.8));
          float n2 = noise(vec2(vUv.x * 14.0, vUv.y * 8.0 + uTime * 4.4));
          float edgeFade = smoothstep(0.0, 0.16, vUv.x) * smoothstep(1.0, 0.84, vUv.x);

          float foam = smoothstep(0.38, 0.72, n1 * 0.65 + n2 * 0.35);
          // Heavy bright foam at top crest and bottom plunge splash
          float crest = smoothstep(0.78, 1.0, vUv.y);
          float plunge = 1.0 - smoothstep(0.0, 0.24, vUv.y);

          vec3 waterCol = vec3(0.36, 0.84, 0.90);
          vec3 foamCol = mix(vec3(0.92, 0.98, 1.0), uSunColor, 0.15);
          vec3 col = mix(waterCol, foamCol, clamp(foam * 0.75 + crest + plunge, 0.0, 1.0));

          float dist = length(cameraPosition - vWorldPos);
          float fogFactor = 1.0 - exp(-pow(dist * uFogDensity, 1.55) * 0.95);
          col = mix(col, uFogColor, clamp(fogFactor, 0.0, 0.9));

          float alpha = edgeFade * (0.62 + 0.35 * max(foam, max(crest, plunge)));
          gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.95));
        }
      `,
    });

    const falls = [
      { x: 40.5, z: -2.0, width: 4.8, height: 15.5, rotY: -Math.PI * 0.52 },
      { x: 45.0, z: -26.0, width: 3.8, height: 18.0, rotY: -Math.PI * 0.45 },
      { x: 38.0, z: 18.0, width: 3.2, height: 12.0, rotY: -Math.PI * 0.58 },
    ];

    for (const f of falls) {
      // Gently curved waterfall curtain
      const geo = new THREE.PlaneGeometry(f.width, f.height, 8, 16);
      const gp = geo.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < gp.count; i++) {
        const ny = (gp.getY(i) / f.height) + 0.5; // 0 bottom .. 1 top
        const arc = Math.sin(ny * Math.PI * 0.85) * 1.6;
        gp.setZ(i, arc);
      }
      geo.computeVertexNormals();
      const mesh = new THREE.Mesh(geo, waterfallMat);
      mesh.position.set(f.x, WATER_LEVEL + f.height * 0.48, f.z);
      mesh.rotation.y = f.rotY;
      this.waterfallGroup.add(mesh);

      // Luminous mist ring at the waterfall base
      const splashGeo = new THREE.CircleGeometry(f.width * 1.05, 20);
      splashGeo.rotateX(-Math.PI / 2);
      const splashMat = new THREE.MeshBasicMaterial({
        color: 0xdff8ff,
        transparent: true,
        opacity: 0.48,
        depthWrite: false,
      });
      const splash = new THREE.Mesh(splashGeo, splashMat);
      splash.position.set(f.x - 1.2, WATER_LEVEL + 0.14, f.z);
      this.waterfallGroup.add(splash);
    }

    scene.add(this.waterfallGroup);
  }
}
