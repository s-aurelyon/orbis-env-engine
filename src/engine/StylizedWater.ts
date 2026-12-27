import * as THREE from 'three';
import type { SharedUniforms } from './shaders/types';
import {
  GENSHIN_FOG_FUNCS_GLSL,
  GENSHIN_SHARED_UNIFORMS_GLSL,
  createGenshinUniformRefs,
} from './shaders/genshinLighting';
import { TerrainSystem, WATER_LEVEL, WORLD_SIZE } from './TerrainSystem';

/**
 * Stylized Genshin / DragonSword Turquoise River & Cascading Waterfalls.
 * Features depth-tinted emerald-to-cerulean water, animated anime shoreline foam,
 * shimmering sun sparkles, cascading waterfall curtains, and rising mist plunge halos.
 */
export class StylizedWater {
  public readonly riverMesh: THREE.Mesh;
  public readonly waterfallGroup: THREE.Group;

  constructor(
    scene: THREE.Scene,
    terrain: TerrainSystem,
    shared: SharedUniforms
  ) {
    const segs = 136;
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
        ...createGenshinUniformRefs(shared),
      },
      vertexShader: /* glsl */ `
        attribute float aDepth;
        uniform float uTime;
        varying vec3 vWorldPos;
        varying float vDepth;
        void main() {
          vDepth = aDepth;
          vec3 p = position;
          p.y += sin(p.x * 0.35 + uTime * 2.1) * 0.045 + cos(p.z * 0.28 - uTime * 1.7) * 0.045;
          vec4 wp = modelMatrix * vec4(p, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        ${GENSHIN_SHARED_UNIFORMS_GLSL}
        varying vec3 vWorldPos;
        varying float vDepth;

        ${GENSHIN_FOG_FUNCS_GLSL}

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

          vec2 flowUv1 = vWorldPos.xz * 0.16 + vec2(0.0, -uTime * 0.54);
          vec2 flowUv2 = vWorldPos.xz * 0.30 + vec2(uTime * 0.14, -uTime * 0.38);
          float r1 = noise(flowUv1);
          float r2 = noise(flowUv2);
          float ripple = r1 * 0.58 + r2 * 0.42;

          // Luminous Genshin turquoise shallows -> rich sapphire-cerulean river channel
          float depthT = clamp(vDepth / 3.2, 0.0, 1.0);
          vec3 shallowCol = vec3(0.24, 0.84, 0.80);
          vec3 deepCol    = vec3(0.08, 0.46, 0.68);
          vec3 col = mix(shallowCol, deepCol, smoothstep(0.0, 1.0, depthT));

          // Stylized flowing caustics & shimmering water bands
          float streak = smoothstep(0.64, 0.84, ripple);
          col = mix(col, vec3(0.66, 0.96, 0.98), streak * 0.36);

          // Crisp animated anime white shoreline foam waves
          float shoreWave = sin(vDepth * 8.5 - uTime * 3.1 + ripple * 4.5) * 0.5 + 0.5;
          float shoreFoam = (1.0 - smoothstep(0.0, 0.90, vDepth)) * smoothstep(0.30, 0.68, shoreWave + (0.48 - vDepth));
          col = mix(col, vec3(0.96, 0.99, 1.0), clamp(shoreFoam, 0.0, 1.0));

          // Crisp sunlit specular sparkles (delicate glints without blowing out into a white blotch)
          vec3 N = normalize(vec3((r1 - 0.5) * 0.36, 1.0, (r2 - 0.5) * 0.36));
          vec3 V = normalize(cameraPosition - vWorldPos);
          vec3 H = normalize(normalize(uSunDir) + V);
          float spec = pow(max(dot(N, H), 0.0), 160.0);
          float sparkleNoise = smoothstep(0.54, 0.82, noise(vWorldPos.xz * 1.45 + vec2(uTime * 0.4, -uTime * 0.7)));
          col += uSunColor * smoothstep(0.22, 0.65, spec) * (0.28 + 0.42 * sparkleNoise);

          // Luminous sky Fresnel reflection
          float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.4);
          col = mix(col, mix(uFogNearColor, vec3(0.68, 0.90, 0.99), 0.55), fresnel * 0.28);

          col = applyGenshinFog(col, vWorldPos, cameraPosition, uSunDir);

          float alpha = smoothstep(-0.08, 0.35, vDepth) * 0.90;
          gl_FragColor = vec4(col, clamp(alpha + shoreFoam * 0.42, 0.0, 0.97));
        }
      `,
    });

    this.riverMesh = new THREE.Mesh(waterGeo, waterMat);
    this.riverMesh.position.y = WATER_LEVEL;
    this.riverMesh.name = 'TurquoiseRiver';
    scene.add(this.riverMesh);

    // Cascading Eastern Cliff Waterfalls with animated plunge mist clouds
    this.waterfallGroup = new THREE.Group();
    this.waterfallGroup.name = 'StylizedWaterfalls';

    const waterfallMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        ...createGenshinUniformRefs(shared),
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
        ${GENSHIN_SHARED_UNIFORMS_GLSL}
        varying vec2 vUv;
        varying vec3 vWorldPos;

        ${GENSHIN_FOG_FUNCS_GLSL}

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
          float n1 = noise(vec2(vUv.x * 8.0, vUv.y * 5.0 + uTime * 3.0));
          float n2 = noise(vec2(vUv.x * 16.0, vUv.y * 9.0 + uTime * 4.6));
          float edgeFade = smoothstep(0.0, 0.16, vUv.x) * smoothstep(1.0, 0.84, vUv.x);

          float foam = smoothstep(0.36, 0.70, n1 * 0.65 + n2 * 0.35);
          float crest = smoothstep(0.78, 1.0, vUv.y);
          float plunge = 1.0 - smoothstep(0.0, 0.28, vUv.y);

          vec3 waterCol = vec3(0.32, 0.84, 0.90);
          vec3 foamCol = mix(vec3(0.95, 0.99, 1.0), uSunColor, 0.14);
          vec3 col = mix(waterCol, foamCol, clamp(foam * 0.78 + crest + plunge, 0.0, 1.0));

          col = applyGenshinFog(col, vWorldPos, cameraPosition, uSunDir);

          float alpha = edgeFade * (0.64 + 0.34 * max(foam, max(crest, plunge)));
          gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.96));
        }
      `,
    });

    const mistMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: shared.uTime,
        uSunColor: shared.uSunColor,
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform vec3 uSunColor;
        varying vec2 vUv;
        void main() {
          vec2 p = vUv - 0.5;
          float r = length(p);
          float ripple = sin(r * 18.0 - uTime * 3.2) * 0.15 + 0.85;
          float soft = smoothstep(0.5, 0.08, r) * ripple;
          vec3 col = mix(vec3(0.84, 0.97, 1.0), uSunColor, 0.18);
          gl_FragColor = vec4(col, soft * 0.58);
        }
      `,
    });

    const falls = [
      { x: 39.4, z: -2.0, width: 5.2, height: 15.8, rotY: -Math.PI * 0.52 },
      { x: 44.5, z: -26.0, width: 4.2, height: 17.5, rotY: -Math.PI * 0.45 },
      { x: 37.6, z: 18.0, width: 3.8, height: 12.4, rotY: -Math.PI * 0.58 },
    ];

    for (const f of falls) {
      const geo = new THREE.PlaneGeometry(f.width, f.height, 8, 16);
      const gp = geo.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < gp.count; i++) {
        const ny = gp.getY(i) / f.height + 0.5;
        const arc = Math.sin(ny * Math.PI * 0.85) * 1.8;
        gp.setZ(i, arc);
      }
      geo.computeVertexNormals();
      const mesh = new THREE.Mesh(geo, waterfallMat);
      mesh.position.set(f.x, WATER_LEVEL + f.height * 0.48, f.z);
      mesh.rotation.y = f.rotY;
      this.waterfallGroup.add(mesh);

      // Horizontal water-surface foam ring
      const splashGeo = new THREE.PlaneGeometry(f.width * 3.0, f.width * 3.0);
      splashGeo.rotateX(-Math.PI / 2);
      const splash = new THREE.Mesh(splashGeo, mistMat);
      splash.position.set(f.x - 1.6, WATER_LEVEL + 0.16, f.z);
      this.waterfallGroup.add(splash);

      // Rising soft vertical spray mist plume at the plunge base
      const plumeGeo = new THREE.PlaneGeometry(f.width * 2.3, f.width * 1.35);
      const plume = new THREE.Mesh(plumeGeo, mistMat);
      plume.position.set(f.x - 1.4, WATER_LEVEL + f.width * 0.45, f.z);
      plume.rotation.y = f.rotY;
      this.waterfallGroup.add(plume);
    }

    scene.add(this.waterfallGroup);
  }
}
