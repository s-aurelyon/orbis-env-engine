import * as THREE from 'three';
import { mulberry32 } from './noise';
import type { SharedUniforms } from './shaders/types';
import { syncDirectionalShadowUniforms } from './shaders/genshinLighting';

export type TimePresetId = 'golden' | 'midday' | 'sunset' | 'twilight';

export interface AtmosphereSettings {
  preset: TimePresetId;
  sunElevation: number; // degrees 6..75
  sunAzimuth: number;   // degrees 0..360
  skyZenith: THREE.Color;
  skyHorizon: THREE.Color;
  sunColor: THREE.Color;
  shadowTint: THREE.Color;
  bounceColor: THREE.Color;
  fogNearColor: THREE.Color;
  fogFarColor: THREE.Color;
  fogDensity: number;
  celSoftness: number;
  windStrength: number;
  bloomStrength: number;
  godRayStrength: number;
}

export const ATMOSPHERE_PRESETS: Record<TimePresetId, Omit<AtmosphereSettings, 'preset'>> = {
  golden: {
    sunElevation: 24,
    sunAzimuth: 332, // Upper-right sun streaming diagonally across the valley & archway like concept art!
    skyZenith: new THREE.Color('#276ec9'),
    skyHorizon: new THREE.Color('#d7eef9'),
    sunColor: new THREE.Color('#fff0bd'),
    shadowTint: new THREE.Color('#3b6a94'),
    bounceColor: new THREE.Color('#4a7f52'),
    fogNearColor: new THREE.Color('#daf0ec'),
    fogFarColor: new THREE.Color('#9cd0ee'),
    fogDensity: 0.0044,
    celSoftness: 0.14,
    windStrength: 1.0,
    bloomStrength: 0.18,
    godRayStrength: 0.24,
  },
  midday: {
    sunElevation: 54,
    sunAzimuth: 325,
    skyZenith: new THREE.Color('#1d66d2'),
    skyHorizon: new THREE.Color('#bde8fd'),
    sunColor: new THREE.Color('#fffbe8'),
    shadowTint: new THREE.Color('#3a6e9c'),
    bounceColor: new THREE.Color('#4e8755'),
    fogNearColor: new THREE.Color('#cbeaf8'),
    fogFarColor: new THREE.Color('#7dbbe8'),
    fogDensity: 0.0029,
    celSoftness: 0.12,
    windStrength: 0.85,
    bloomStrength: 0.18,
    godRayStrength: 0.16,
  },
  sunset: {
    sunElevation: 11,
    sunAzimuth: 342,
    skyZenith: new THREE.Color('#355294'),
    skyHorizon: new THREE.Color('#f7b482'),
    sunColor: new THREE.Color('#ffba70'),
    shadowTint: new THREE.Color('#4c5086'),
    bounceColor: new THREE.Color('#6f6346'),
    fogNearColor: new THREE.Color('#f0c49a'),
    fogFarColor: new THREE.Color('#b490a8'),
    fogDensity: 0.0044,
    celSoftness: 0.16,
    windStrength: 1.15,
    bloomStrength: 0.30,
    godRayStrength: 0.34,
  },
  twilight: {
    sunElevation: 18,
    sunAzimuth: 298,
    skyZenith: new THREE.Color('#112248'),
    skyHorizon: new THREE.Color('#4979aa'),
    sunColor: new THREE.Color('#a4dcff'),
    shadowTint: new THREE.Color('#1e335c'),
    bounceColor: new THREE.Color('#284b61'),
    fogNearColor: new THREE.Color('#426f99'),
    fogFarColor: new THREE.Color('#233f6b'),
    fogDensity: 0.0048,
    celSoftness: 0.17,
    windStrength: 0.65,
    bloomStrength: 0.34,
    godRayStrength: 0.18,
  },
};

/**
 * Renders the stylized Genshin anime sky dome, towering Makoto Shinkai cumulus cloud cards,
 * sun scattering halo, high-resolution shadow-casting directional sun, and floating sunlit pollen/mana motes.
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

    // High-resolution shadow-casting directional sun focused over the hero valley & ridge
    this.sunLight = new THREE.DirectionalLight(0xfff0bd, 2.2);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 10;
    this.sunLight.shadow.camera.far = 280;
    const d = 78;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0004;
    this.sunLight.target.position.set(-4, 6, 8);
    scene.add(this.sunLight);
    scene.add(this.sunLight.target);

    this.hemiLight = new THREE.HemisphereLight(0x9ed8ff, 0x4b7d54, 1.0);
    scene.add(this.hemiLight);

    // Procedural Genshin Sky Dome Shader (3-stop gradient + horizon glow + crisp sun halo)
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

          // Rich cerulean zenith -> luminous pastel sky -> warm glowing horizon band
          vec3 midSky = mix(uHorizonColor, uZenithColor, 0.45) * 1.04;
          vec3 col = mix(uHorizonColor, midSky, smoothstep(0.0, 0.28, h));
          col = mix(col, uZenithColor, smoothstep(0.18, 0.85, h));

          float horizonGlow = exp(-abs(dir.y) * 8.5);
          col = mix(col, mix(uHorizonColor, uSunColor, 0.42), horizonGlow * 0.48);

          // Forward Mie sun glow & crisp anime sun disc
          float sunAmt = max(dot(dir, normalize(uSunDir)), 0.0);
          col += uSunColor * pow(sunAmt, 7.0) * 0.34;
          col += uSunColor * pow(sunAmt, 48.0) * 0.45;
          float sunDisc = smoothstep(0.9978, 0.9991, sunAmt);
          col = mix(col, vec3(1.0, 0.99, 0.94) * 1.25, sunDisc);

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    this.skyMesh = new THREE.Mesh(new THREE.SphereGeometry(560, 36, 24), this.skyMat);
    this.skyMesh.frustumCulled = false;
    scene.add(this.skyMesh);

    // Towering Painterly Cumulus Cloud Cards ringing the sky (with curated hero cloud towers!)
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
        uShadowTint: this.shared.uShadowTint,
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
        uniform vec3 uShadowTint;
        uniform vec3 uSunDir;
        varying vec2 vUv;
        varying vec3 vWorldPos;

        void main() {
          vec4 tex = texture2D(uMap, vUv);
          if (tex.a < 0.015) discard;

          vec3 dir = normalize(vWorldPos);
          float sunAlign = max(dot(dir, normalize(uSunDir)), 0.0);
          float luma = dot(tex.rgb, vec3(0.299, 0.587, 0.114));

          // Silver/golden sunlit rim boost on bright cloud crowns + atmospheric horizon blend at bottom
          vec3 col = tex.rgb;
          vec3 sunTint = mix(vec3(1.0), uSunColor * 1.18, pow(sunAlign, 1.8) * 0.72 + 0.12);
          col *= sunTint;
          // Lift darker underside billows toward luminous Genshin sky-periwinkle rather than dark grey
          vec3 cloudShadow = mix(vec3(0.76, 0.85, 0.96), uShadowTint * 1.62, 0.34);
          col = mix(col * cloudShadow, col, smoothstep(0.45, 0.88, luma));
          col = mix(col, uHorizonColor * 1.05, 0.14);

          gl_FragColor = vec4(col, tex.a * 0.95);
        }
      `,
    });

    this.cloudGroup = new THREE.Group();
    const rng = mulberry32(4211);

    // Hero curated towering cumulus formations matching concept_sunlit_highlands.jpg skyline
    const curatedClouds: { angle: number; radius: number; y: number; w: number; h: number; cell: [number, number]; speed: number }[] = [
      // Left monumental cumulus spire rising above the Rune Archway
      { angle: -1.62, radius: 290, y: 82, w: 175, h: 132, cell: [0, 0], speed: 0.0018 },
      // Mid-left broad sunlit horizon bank
      { angle: -1.18, radius: 320, y: 58, w: 160, h: 98, cell: [1, 0], speed: 0.0015 },
      // Upper-right golden-lit twin cumulus peaks behind the mountains (catches sunbeams!)
      { angle: -0.45, radius: 275, y: 78, w: 185, h: 128, cell: [0, 1], speed: 0.0017 },
      // Far right sunlit cloud shelf
      { angle: -0.10, radius: 310, y: 66, w: 150, h: 105, cell: [1, 1], speed: 0.0020 },
    ];

    const addCloudCard = (
      angle: number,
      radius: number,
      baseY: number,
      scaleW: number,
      scaleH: number,
      cellCol: number,
      cellRow: number,
      speed: number
    ) => {
      const geo = new THREE.PlaneGeometry(1, 1);
      const uvAttr = geo.attributes.uv;
      const u0 = cellCol * 0.5 + 0.01;
      const u1 = (cellCol + 1) * 0.5 - 0.01;
      const rv0 = cellRow === 0 ? 0.51 : 0.01;
      const rv1 = cellRow === 0 ? 0.99 : 0.49;
      uvAttr.setXY(0, u0, rv1);
      uvAttr.setXY(1, u1, rv1);
      uvAttr.setXY(2, u0, rv0);
      uvAttr.setXY(3, u1, rv0);

      const mesh = new THREE.Mesh(geo, this.cloudMat);
      mesh.scale.set(scaleW, scaleH, 1);
      mesh.position.set(Math.cos(angle) * radius, baseY, Math.sin(angle) * radius);
      mesh.lookAt(0, baseY * 0.5, 0);
      this.cloudGroup.add(mesh);
      this.cloudEntries.push({ mesh, angle, radius, speed, baseY });
    };

    for (const c of curatedClouds) {
      addCloudCard(c.angle, c.radius, c.y, c.w, c.h, c.cell[0], c.cell[1], c.speed);
    }

    // Ring of 22 additional drifting anime clouds around the 360-degree horizon
    const extraCount = 22;
    for (let i = 0; i < extraCount; i++) {
      const cellCol = i % 2;
      const cellRow = Math.floor(i / 2) % 2;
      const angle = (i / extraCount) * Math.PI * 2 + rng() * 0.22;
      const radius = 290 + rng() * 125;
      const scaleW = 95 + rng() * 88;
      const scaleH = scaleW * (0.64 + rng() * 0.26);
      const baseY = 52 + rng() * 72;
      const speed = (0.0014 + rng() * 0.0022) * (rng() > 0.15 ? 1 : -1);
      addCloudCard(angle, radius, baseY, scaleW, scaleH, cellCol, cellRow, speed);
    }
    scene.add(this.cloudGroup);

    // Floating sunlit dandelion/pollen & glowing cyan mana motes drifting across the highlands
    const moteCount = 420;
    const motePos = new Float32Array(moteCount * 3);
    const moteSeed = new Float32Array(moteCount * 2);
    for (let i = 0; i < moteCount; i++) {
      motePos[i * 3 + 0] = (rng() - 0.5) * 145;
      motePos[i * 3 + 1] = 2.0 + rng() * 24.0;
      motePos[i * 3 + 2] = (rng() - 0.5) * 145;
      moteSeed[i * 2 + 0] = rng() * Math.PI * 2;
      moteSeed[i * 2 + 1] = rng();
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
          float t = uTime * 0.42 + aSeed.x;
          p.x += sin(t * 0.9) * 2.4;
          p.y += sin(t * 1.25 + aSeed.x) * 1.25;
          p.z += cos(t * 0.72) * 2.4;
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_Position = projectionMatrix * mv;
          gl_PointSize = clamp(32.0 / max(1.0, -mv.z), 2.5, 9.5);
          vKind = aSeed.y;
          vAlpha = 0.45 + 0.50 * sin(uTime * 1.9 + aSeed.x * 3.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uSunColor;
        varying float vKind;
        varying float vAlpha;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          if (d > 0.5) discard;
          float soft = smoothstep(0.5, 0.06, d);
          vec3 col = vKind < 0.34 ? vec3(0.45, 0.95, 1.0) : mix(uSunColor, vec3(1.0, 0.98, 0.82), 0.5);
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
      bounceColor: p.bounceColor.clone(),
      fogNearColor: p.fogNearColor.clone(),
      fogFarColor: p.fogFarColor.clone(),
      fogDensity: p.fogDensity,
      celSoftness: p.celSoftness,
      windStrength: p.windStrength,
      bloomStrength: p.bloomStrength,
      godRayStrength: p.godRayStrength,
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
    this.shared.uBounceColor.value.copy(this.settings.bounceColor);
    this.shared.uFogNearColor.value.copy(this.settings.fogNearColor);
    this.shared.uFogFarColor.value.copy(this.settings.fogFarColor);
    this.shared.uFogDensity.value = this.settings.fogDensity;
    this.shared.uCelSoftness.value = this.settings.celSoftness;
    this.shared.uWindStrength.value = this.settings.windStrength;

    const target = this.sunLight.target.position;
    this.sunLight.position.copy(target).addScaledVector(dir, 125);
    this.sunLight.color.copy(this.settings.sunColor);
    this.sunLight.intensity = this.settings.preset === 'twilight' ? 1.4 : 2.3;

    this.hemiLight.color.copy(this.settings.skyHorizon);
    this.hemiLight.groundColor.copy(this.settings.bounceColor);
    this.hemiLight.intensity = this.settings.preset === 'twilight' ? 0.78 : 1.05;

    this.skyMat.uniforms.uZenithColor.value.copy(this.settings.skyZenith);
    this.skyMat.uniforms.uHorizonColor.value.copy(this.settings.skyHorizon);
    this.skyMat.uniforms.uSunColor.value.copy(this.settings.sunColor);
    this.cloudMat.uniforms.uHorizonColor.value.copy(this.settings.skyHorizon);
  }

  public syncShadowUniforms(): void {
    syncDirectionalShadowUniforms(this.shared, this.sunLight);
  }

  public update(dt: number, cameraPos: THREE.Vector3): void {
    this.skyMesh.position.copy(cameraPos);
    this.cloudGroup.position.set(cameraPos.x * 0.12, 0, cameraPos.z * 0.12);

    for (const c of this.cloudEntries) {
      c.angle += c.speed * dt * (0.4 + this.settings.windStrength * 0.6);
      c.mesh.position.set(
        Math.cos(c.angle) * c.radius,
        c.baseY + Math.sin(this.shared.uTime.value * 0.12 + c.angle * 3.0) * 1.2,
        Math.sin(c.angle) * c.radius
      );
      c.mesh.lookAt(cameraPos.x, c.baseY * 0.45, cameraPos.z);
    }
  }
}
