import * as THREE from 'three';
import { mulberry32 } from './noise';

export type TimePresetId = 'golden' | 'midday' | 'sunset' | 'twilight';

export interface AtmosphereSettings {
  preset: TimePresetId;
  sunElevation: number; // degrees 6..75
  sunAzimuth: number;   // degrees 0..360
  skyZenith: THREE.Color;
  skyHorizon: THREE.Color;
  sunColor: THREE.Color;
  shadowTint: THREE.Color;
  fogColor: THREE.Color;
  fogDensity: number;
  celSoftness: number;
  windStrength: number;
}

export const ATMOSPHERE_PRESETS: Record<TimePresetId, Omit<AtmosphereSettings, 'preset'>> = {
  golden: {
    sunElevation: 26,
    sunAzimuth: 52,
    skyZenith: new THREE.Color('#2d74c8'),
    skyHorizon: new THREE.Color('#d8eef8'),
    sunColor: new THREE.Color('#fff2c6'),
    shadowTint: new THREE.Color('#3d6a8c'),
    fogColor: new THREE.Color('#b8dfea'),
    fogDensity: 0.0038,
    celSoftness: 0.14,
    windStrength: 1.0,
  },
  midday: {
    sunElevation: 56,
    sunAzimuth: 38,
    skyZenith: new THREE.Color('#216bd1'),
    skyHorizon: new THREE.Color('#bce6fc'),
    sunColor: new THREE.Color('#fffbe8'),
    shadowTint: new THREE.Color('#3b6d96'),
    fogColor: new THREE.Color('#b6e2f5'),
    fogDensity: 0.0030,
    celSoftness: 0.12,
    windStrength: 0.85,
  },
  sunset: {
    sunElevation: 12,
    sunAzimuth: 74,
    skyZenith: new THREE.Color('#385796'),
    skyHorizon: new THREE.Color('#f6b786'),
    sunColor: new THREE.Color('#ffbe78'),
    shadowTint: new THREE.Color('#4d5382'),
    fogColor: new THREE.Color('#e3b393'),
    fogDensity: 0.0046,
    celSoftness: 0.16,
    windStrength: 1.15,
  },
  twilight: {
    sunElevation: 18,
    sunAzimuth: 295,
    skyZenith: new THREE.Color('#13244a'),
    skyHorizon: new THREE.Color('#4b79a8'),
    sunColor: new THREE.Color('#a8dcff'),
    shadowTint: new THREE.Color('#1f345c'),
    fogColor: new THREE.Color('#3b658f'),
    fogDensity: 0.0052,
    celSoftness: 0.18,
    windStrength: 0.65,
  },
};

export interface SharedUniforms {
  uTime: { value: number };
  uSunDir: { value: THREE.Vector3 };
  uSunColor: { value: THREE.Color };
  uShadowTint: { value: THREE.Color };
  uFogColor: { value: THREE.Color };
  uFogDensity: { value: number };
  uWindStrength: { value: number };
  uCelSoftness: { value: number };
}

/**
 * Renders the stylized anime sky dome, drifting painterly cumulus cloud cards,
 * sun disc halo, directional + hemisphere lighting, and drifting sunlit pollen/mana motes.
 */
export class Atmosphere {
  public settings: AtmosphereSettings;
  public sunLight: THREE.DirectionalLight;
  public hemiLight: THREE.HemisphereLight;
  private skyMesh: THREE.Mesh;
  private skyMat: THREE.ShaderMaterial;
  private cloudGroup: THREE.Group;
  private cloudEntries: { mesh: THREE.Mesh; angle: number; radius: number; speed: number; baseY: number }[] = [];
  private cloudMat: THREE.ShaderMaterial;
  private motesPoints: THREE.Points;
  private motesMat: THREE.ShaderMaterial;

  constructor(
    scene: THREE.Scene,
    private shared: SharedUniforms,
    cloudAtlas: THREE.Texture
  ) {
    this.settings = {
      preset: 'golden',
      ...this.clonePreset('golden'),
    };

    // Directional Sun Light (casts soft shadows for arches & trunks)
    this.sunLight = new THREE.DirectionalLight(0xfff2c6, 2.2);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 10;
    this.sunLight.shadow.camera.far = 260;
    const d = 88;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0005;
    scene.add(this.sunLight);

    this.hemiLight = new THREE.HemisphereLight(0x9ed8ff, 0x4b7d54, 1.0);
    scene.add(this.hemiLight);

    // Procedural Anime Sky Dome Shader
    this.skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {
        uZenithColor: { value: this.settings.skyZenith.clone() },
        uHorizonColor: { value: this.settings.skyHorizon.clone() },
        uSunColor: { value: this.settings.sunColor.clone() },
        uSunDir: this.shared.uSunDir,
      },
      vertexShader: /* glsl */ `
        varying vec3 vWorldDir;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldDir = normalize(wp.xyz);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uZenithColor;
        uniform vec3 uHorizonColor;
        uniform vec3 uSunColor;
        uniform vec3 uSunDir;
        varying vec3 vWorldDir;

        void main() {
          vec3 dir = normalize(vWorldDir);
          float h = clamp(dir.y, 0.0, 1.0);
          // Smooth anime sky gradient with subtle luminous horizon band
          vec3 col = mix(uHorizonColor, uZenithColor, pow(h, 0.52));
          float horizonBand = exp(-abs(dir.y) * 9.0);
          col = mix(col, mix(uHorizonColor, uSunColor, 0.35), horizonBand * 0.45);

          // Warm atmospheric scattering around the sun + crisp stylized sun disc
          float sunAmt = max(dot(dir, normalize(uSunDir)), 0.0);
          col += uSunColor * pow(sunAmt, 10.0) * 0.32;
          col += uSunColor * pow(sunAmt, 96.0) * 0.55;
          float sunDisc = smoothstep(0.9982, 0.9992, sunAmt);
          col = mix(col, vec3(1.0, 0.99, 0.92), sunDisc);

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    this.skyMesh = new THREE.Mesh(new THREE.SphereGeometry(520, 32, 20), this.skyMat);
    this.skyMesh.frustumCulled = false;
    scene.add(this.skyMesh);

    // Painterly Cumulus Cloud Cards ringing the horizon
    cloudAtlas.colorSpace = THREE.SRGBColorSpace;
    cloudAtlas.wrapS = THREE.ClampToEdgeWrapping;
    cloudAtlas.wrapT = THREE.ClampToEdgeWrapping;

    this.cloudMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uMap: { value: cloudAtlas },
        uSunColor: this.shared.uSunColor,
        uHorizonColor: { value: this.settings.skyHorizon.clone() },
        uSunDir: this.shared.uSunDir,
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
        uniform sampler2D uMap;
        uniform vec3 uSunColor;
        uniform vec3 uHorizonColor;
        uniform vec3 uSunDir;
        varying vec2 vUv;
        varying vec3 vWorldPos;

        void main() {
          vec4 tex = texture2D(uMap, vUv);
          if (tex.a < 0.02) discard;

          vec3 dir = normalize(vWorldPos);
          float sunAlign = max(dot(dir, normalize(uSunDir)), 0.0);
          // Warm golden rim tint on clouds near the sun, soft horizon tint on far clouds
          vec3 col = tex.rgb * mix(vec3(0.95, 0.97, 1.0), uSunColor * 1.08, pow(sunAlign, 2.2) * 0.65);
          col = mix(col, uHorizonColor * 1.05, 0.14);

          gl_FragColor = vec4(col, tex.a * 0.94);
        }
      `,
    });

    this.cloudGroup = new THREE.Group();
    const rng = mulberry32(4211);
    const cloudCount = 26;
    for (let i = 0; i < cloudCount; i++) {
      const cellCol = i % 2;
      const cellRow = Math.floor(i / 2) % 2;
      const geo = new THREE.PlaneGeometry(1, 1);
      const uvAttr = geo.attributes.uv;
      const u0 = cellCol * 0.5 + 0.01;
      const u1 = (cellCol + 1) * 0.5 - 0.01;
      const v0 = (1 - cellRow) * 0.5 - 0.5 + 0.01;
      const v1 = (1 - cellRow) * 0.5 - 0.01;
      // Map cellRow 0 -> top half (0.5..1.0), cellRow 1 -> bottom half (0.0..0.5)
      const rv0 = cellRow === 0 ? 0.51 : 0.01;
      const rv1 = cellRow === 0 ? 0.99 : 0.49;
      uvAttr.setXY(0, u0, rv1);
      uvAttr.setXY(1, u1, rv1);
      uvAttr.setXY(2, u0, rv0);
      uvAttr.setXY(3, u1, rv0);
      void v0;
      void v1;

      const mesh = new THREE.Mesh(geo, this.cloudMat);
      const angle = (i / cloudCount) * Math.PI * 2 + rng() * 0.25;
      const radius = 250 + rng() * 140;
      const scaleW = 75 + rng() * 80;
      const scaleH = scaleW * (0.62 + rng() * 0.30);
      const baseY = 44 + rng() * 68;
      mesh.scale.set(scaleW, scaleH, 1);
      mesh.position.set(Math.cos(angle) * radius, baseY, Math.sin(angle) * radius);
      mesh.lookAt(0, baseY * 0.6, 0);
      this.cloudGroup.add(mesh);
      this.cloudEntries.push({
        mesh,
        angle,
        radius,
        speed: (0.0028 + rng() * 0.0038) * (rng() > 0.2 ? 1 : -1),
        baseY,
      });
    }
    scene.add(this.cloudGroup);

    // Floating sunlit pollen & mana motes in the foreground valley
    const moteCount = 340;
    const motePos = new Float32Array(moteCount * 3);
    const moteSeed = new Float32Array(moteCount * 2);
    for (let i = 0; i < moteCount; i++) {
      motePos[i * 3 + 0] = (rng() - 0.5) * 140;
      motePos[i * 3 + 1] = 2.0 + rng() * 26.0;
      motePos[i * 3 + 2] = (rng() - 0.5) * 140;
      moteSeed[i * 2 + 0] = rng() * Math.PI * 2;
      moteSeed[i * 2 + 1] = rng(); // <0.35 cyan mana mote, else golden pollen
    }
    const moteGeo = new THREE.BufferGeometry();
    moteGeo.setAttribute('position', new THREE.BufferAttribute(motePos, 3));
    moteGeo.setAttribute('aSeed', new THREE.BufferAttribute(moteSeed, 2));

    this.motesMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: this.shared.uTime,
        uSunColor: this.shared.uSunColor,
      },
      vertexShader: /* glsl */ `
        attribute vec2 aSeed;
        uniform float uTime;
        varying float vKind;
        varying float vAlpha;
        void main() {
          vec3 p = position;
          float t = uTime * 0.45 + aSeed.x;
          p.x += sin(t * 0.9) * 2.2;
          p.y += sin(t * 1.3 + aSeed.x) * 1.1;
          p.z += cos(t * 0.7) * 2.2;
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_Position = projectionMatrix * mv;
          gl_PointSize = clamp(28.0 / max(1.0, -mv.z), 2.5, 9.0);
          vKind = aSeed.y;
          vAlpha = 0.45 + 0.45 * sin(uTime * 1.8 + aSeed.x * 3.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uSunColor;
        varying float vKind;
        varying float vAlpha;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          if (d > 0.5) discard;
          float soft = smoothstep(0.5, 0.08, d);
          vec3 col = vKind < 0.35 ? vec3(0.45, 0.95, 1.0) : mix(uSunColor, vec3(1.0, 0.98, 0.8), 0.5);
          gl_FragColor = vec4(col, soft * vAlpha * 0.85);
        }
      `,
    });

    this.motesPoints = new THREE.Points(moteGeo, this.motesMat);
    scene.add(this.motesPoints);

    this.applySettings();
  }

  private clonePreset(id: TimePresetId) {
    const p = ATMOSPHERE_PRESETS[id];
    return {
      sunElevation: p.sunElevation,
      sunAzimuth: p.sunAzimuth,
      skyZenith: p.skyZenith.clone(),
      skyHorizon: p.skyHorizon.clone(),
      sunColor: p.sunColor.clone(),
      shadowTint: p.shadowTint.clone(),
      fogColor: p.fogColor.clone(),
      fogDensity: p.fogDensity,
      celSoftness: p.celSoftness,
      windStrength: p.windStrength,
    };
  }

  public setPreset(id: TimePresetId): void {
    this.settings = { preset: id, ...this.clonePreset(id) };
    this.applySettings();
  }

  public applySettings(): void {
    const elev = THREE.MathUtils.degToRad(this.settings.sunElevation);
    const azim = THREE.MathUtils.degToRad(this.settings.sunAzimuth);
    const dir = new THREE.Vector3(
      Math.cos(elev) * Math.cos(azim),
      Math.sin(elev),
      Math.cos(elev) * Math.sin(azim)
    ).normalize();

    this.shared.uSunDir.value.copy(dir);
    this.shared.uSunColor.value.copy(this.settings.sunColor);
    this.shared.uShadowTint.value.copy(this.settings.shadowTint);
    this.shared.uFogColor.value.copy(this.settings.fogColor);
    this.shared.uFogDensity.value = this.settings.fogDensity;
    this.shared.uCelSoftness.value = this.settings.celSoftness;
    this.shared.uWindStrength.value = this.settings.windStrength;

    this.sunLight.position.copy(dir).multiplyScalar(120);
    this.sunLight.color.copy(this.settings.sunColor);
    this.sunLight.intensity = this.settings.preset === 'twilight' ? 1.35 : 2.3;

    this.hemiLight.color.copy(this.settings.skyHorizon);
    this.hemiLight.groundColor.copy(this.settings.shadowTint);
    this.hemiLight.intensity = this.settings.preset === 'twilight' ? 0.75 : 1.05;

    this.skyMat.uniforms.uZenithColor.value.copy(this.settings.skyZenith);
    this.skyMat.uniforms.uHorizonColor.value.copy(this.settings.skyHorizon);
    this.skyMat.uniforms.uSunColor.value.copy(this.settings.sunColor);
    this.cloudMat.uniforms.uHorizonColor.value.copy(this.settings.skyHorizon);
  }

  public update(dt: number, cameraPos: THREE.Vector3): void {
    this.skyMesh.position.copy(cameraPos);
    this.cloudGroup.position.set(cameraPos.x * 0.15, 0, cameraPos.z * 0.15);

    for (const c of this.cloudEntries) {
      c.angle += c.speed * dt * (0.4 + this.settings.windStrength * 0.6);
      c.mesh.position.set(
        Math.cos(c.angle) * c.radius,
        c.baseY + Math.sin(this.shared.uTime.value * 0.15 + c.angle * 3.0) * 1.4,
        Math.sin(c.angle) * c.radius
      );
      c.mesh.lookAt(cameraPos.x, c.baseY * 0.55, cameraPos.z);
    }
  }
}
