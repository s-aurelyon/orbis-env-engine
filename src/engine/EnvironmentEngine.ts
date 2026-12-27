import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { SharedUniforms } from './shaders/types';
import { createSharedUniforms } from './shaders/genshinLighting';
import { createGenshinAssetMaterials } from './shaders/genshinMaterials';
import { GenshinPostPipeline } from './shaders/PostProcessing';
import { Atmosphere, type TimePresetId } from './Atmosphere';
import { TerrainSystem } from './TerrainSystem';
import { FoliageCardSystem } from './FoliageCardSystem';
import { StylizedTreeSystem, type PlacedTree, type TreeSpecies } from './StylizedTreeSystem';
import { StylizedWater } from './StylizedWater';
import { StratifiedCliffsAndRocks } from './assets/StratifiedCliffsAndRocks';
import { SculptedArchwayAndRuins } from './assets/SculptedArchwayAndRuins';

export type BrushTool =
  | 'orbit'
  | 'raise'
  | 'lower'
  | 'smooth'
  | 'paint_grass'
  | 'paint_path'
  | 'paint_flowers'
  | 'paint_mana'
  | 'stamp_tree';

export type CameraBookmarkId = 'vista' | 'archway' | 'waterfall' | 'canopy';

export interface EngineStats {
  fps: number;
  meadowCards: number;
  canopyCards: number;
  trees: number;
}

export interface WorldSaveData {
  version: number;
  preset: TimePresetId;
  sunElevation: number;
  sunAzimuth: number;
  windStrength: number;
  fogDensity: number;
  celSoftness: number;
  bloomStrength?: number;
  godRayStrength?: number;
  heights: number[];
  trees: PlacedTree[];
}

/**
 * Curated cinematic camera presets reproducing our concept art composition
 * and showcasing every sculpted landmark (Archway, Turquoise River & Waterfalls, Organic Canopies).
 */
const CAMERA_BOOKMARKS: Record<CameraBookmarkId, { pos: THREE.Vector3; target: THREE.Vector3 }> = {
  // Hero Vista: mirrors concept_sunlit_highlands.jpg — left Emerald Oak + 3/4 Ancient Rune Archway
  // overlooking the sunlit meadow, winding Turquoise River, bridge, terraced waterfalls, and distant peaks!
  vista: {
    pos: new THREE.Vector3(-34.0, 19.6, 40.5),
    target: new THREE.Vector3(6.0, 10.5, -10.0),
  },
  // Close-up architectural hero shot of the Ancient Wind-Temple Rune Archway & draping ivy vines
  archway: {
    pos: new THREE.Vector3(-30.5, 16.0, 35.5),
    target: new THREE.Vector3(-19.5, 14.5, 22.5),
  },
  // Midground river valley view framing the Arched Footbridge & 3 Stratified Cliff Waterfalls
  waterfall: {
    pos: new THREE.Vector3(2.0, 12.2, 23.0),
    target: new THREE.Vector3(36.0, 8.8, -4.0),
  },
  // Organic branching tree & spherical-normal canopy study (Gnarled Emerald Oak + Blossom shrine tree)
  canopy: {
    pos: new THREE.Vector3(-22.0, 16.0, 18.5),
    target: new THREE.Vector3(-35.5, 13.8, 4.5),
  },
};

export class EnvironmentEngine {
  public readonly renderer: THREE.WebGLRenderer;
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly controls: OrbitControls;

  public readonly shared: SharedUniforms;
  public post!: GenshinPostPipeline;
  public atmosphere!: Atmosphere;
  public terrain!: TerrainSystem;
  public cliffs!: StratifiedCliffsAndRocks;
  public ruins!: SculptedArchwayAndRuins;
  public foliage!: FoliageCardSystem;
  public trees!: StylizedTreeSystem;
  public water!: StylizedWater;

  // Interactive Editor State
  public activeTool: BrushTool = 'orbit';
  public brushRadius = 7.5;
  public brushStrength = 0.8;
  public activeTreeSpecies: TreeSpecies = 'emerald';

  private readonly isSoftwareRenderer: boolean;
  private brushRing: THREE.Mesh;
  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2();
  private isPainting = false;
  private lastTreeStampAt = 0;

  // Smooth camera transition
  private camLerpTarget: { pos: THREE.Vector3; target: THREE.Vector3 } | null = null;
  private pressedKeys = new Set<string>();

  // Stats
  private clock = new THREE.Clock();
  private frameCounter = 0;
  private fpsAccum = 0;
  private currentFps = 60;
  private paused = false;
  private onStats?: (stats: EngineStats) => void;

  constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    const gl = this.renderer.getContext();
    const debugExt = gl.getExtension('WEBGL_debug_renderer_info');
    const rendererStr = debugExt
      ? String(gl.getParameter(debugExt.UNMASKED_RENDERER_WEBGL) ?? '')
      : String(gl.getParameter(gl.RENDERER) ?? '');
    this.isSoftwareRenderer = /swiftshader|llvmpipe|software|angle.*basic/i.test(rendererStr);

    this.renderer.setPixelRatio(this.isSoftwareRenderer ? 1 : Math.min(window.devicePixelRatio, 1.75));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.02;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.needsUpdate = true;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.3, 980);
    this.camera.position.copy(CAMERA_BOOKMARKS.vista.pos);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(CAMERA_BOOKMARKS.vista.target);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 180;
    this.controls.update();

    this.shared = createSharedUniforms();

    // Sculpting/Painting cursor reticle ring on the terrain
    const ringGeo = new THREE.RingGeometry(0.92, 1.0, 48);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xffdf7a,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
      depthTest: false,
    });
    this.brushRing = new THREE.Mesh(ringGeo, ringMat);
    this.brushRing.visible = false;
    this.brushRing.renderOrder = 999;
    this.scene.add(this.brushRing);
  }

  public async init(onStats?: (stats: EngineStats) => void): Promise<void> {
    this.onStats = onStats;
    const loader = new THREE.TextureLoader();

    const [
      grassAlbedo,
      cliffAlbedo,
      cliffNormal,
      cobbleAlbedo,
      ruinStone,
      barkTex,
      canopyAtlas,
      meadowAtlas,
      cloudAtlas,
    ] = await Promise.all([
      loader.loadAsync('./assets/textures/painterly_grass_albedo.png'),
      loader.loadAsync('./assets/textures/painterly_cliff_albedo.png'),
      loader.loadAsync('./assets/textures/painterly_cliff_normal.png'),
      loader.loadAsync('./assets/textures/painterly_cobble_albedo.png'),
      loader.loadAsync('./assets/textures/painterly_ruin_stone.png'),
      loader.loadAsync('./assets/textures/stylized_bark.png'),
      loader.loadAsync('./assets/textures/tree_canopy_cards_rgba.png'),
      loader.loadAsync('./assets/textures/meadow_foliage_cards_rgba.png'),
      loader.loadAsync('./assets/textures/sky_cloud_cards_rgba.png'),
    ]);

    this.atmosphere = new Atmosphere(this.scene, this.shared, cloudAtlas);
    this.terrain = new TerrainSystem(this.scene, this.shared, {
      grassAlbedo,
      cliffAlbedo,
      cliffNormal,
      cobbleAlbedo,
    });

    const assetMats = createGenshinAssetMaterials(this.shared, {
      grassAlbedo,
      cliffAlbedo,
      cliffNormal,
      ruinStone,
      bark: barkTex,
      canopyAtlas,
    });

    this.cliffs = new StratifiedCliffsAndRocks(
      this.scene,
      this.terrain,
      assetMats.cliffMaterial,
      assetMats.grassCapMaterial
    );

    this.ruins = new SculptedArchwayAndRuins(
      this.scene,
      this.terrain,
      assetMats.ruinStoneMaterial,
      assetMats.runeEmissiveMaterial,
      assetMats.ruinWoodMaterial,
      assetMats.vineLeafMaterial
    );

    this.water = new StylizedWater(this.scene, this.terrain, this.shared);
    this.trees = new StylizedTreeSystem(this.scene, this.terrain, this.shared, canopyAtlas, barkTex);
    this.foliage = new FoliageCardSystem(this.scene, this.terrain, this.shared, meadowAtlas);

    // Calibrated Genshin Bloom + Radial Volumetric God-Rays + Anime Filmic Grading Pipeline
    this.post = new GenshinPostPipeline(this.renderer, this.scene, this.camera, {
      bloomStrength: this.atmosphere.settings.bloomStrength,
      bloomRadius: 0.48,
      bloomThreshold: 0.94,
      godRayStrength: this.atmosphere.settings.godRayStrength,
      sunColor: this.atmosphere.settings.sunColor,
      msaaSamples: this.isSoftwareRenderer ? 0 : 2,
    });

    // Bake initial directional shadow map cleanly so frame 0 already has dappled shadows
    this.renderer.shadowMap.needsUpdate = true;
    this.renderer.compile(this.scene, this.camera);

    // Expose read-only reference for camera/screenshot automation & debugging
    (window as unknown as { __ORBIS_ENGINE__?: EnvironmentEngine }).__ORBIS_ENGINE__ = this;

    this.bindEvents();
    this.animate();
  }

  public requestShadowUpdate(): void {
    this.renderer.shadowMap.needsUpdate = true;
  }

  public syncAtmosphereToPost(): void {
    if (!this.post) return;
    this.post.setBloomStrength(this.atmosphere.settings.bloomStrength);
    this.post.setGodRayStrength(this.atmosphere.settings.godRayStrength);
    this.post.setSunColor(this.atmosphere.settings.sunColor);
    this.requestShadowUpdate();
  }

  public setTool(tool: BrushTool): void {
    this.activeTool = tool;
    this.controls.enabled = tool === 'orbit';
    if (tool === 'orbit') {
      this.brushRing.visible = false;
      this.isPainting = false;
    }
  }

  public goToCamera(id: CameraBookmarkId, instant = false): void {
    const bm = CAMERA_BOOKMARKS[id];
    if (instant) {
      this.camLerpTarget = null;
      this.camera.position.copy(bm.pos);
      this.controls.target.copy(bm.target);
      this.controls.update();
      return;
    }
    this.camLerpTarget = {
      pos: bm.pos.clone(),
      target: bm.target.clone(),
    };
  }

  public exportWorldJSON(): string {
    const payload: WorldSaveData = {
      version: 2,
      preset: this.atmosphere.settings.preset,
      sunElevation: this.atmosphere.settings.sunElevation,
      sunAzimuth: this.atmosphere.settings.sunAzimuth,
      windStrength: this.atmosphere.settings.windStrength,
      fogDensity: this.atmosphere.settings.fogDensity,
      celSoftness: this.atmosphere.settings.celSoftness,
      bloomStrength: this.atmosphere.settings.bloomStrength,
      godRayStrength: this.atmosphere.settings.godRayStrength,
      heights: this.terrain.serializeHeights(),
      trees: this.trees.trees,
    };
    return JSON.stringify(payload);
  }

  public importWorldJSON(raw: string): void {
    const data = JSON.parse(raw) as WorldSaveData;
    if (data.preset) this.atmosphere.setPreset(data.preset);
    if (typeof data.sunElevation === 'number') this.atmosphere.settings.sunElevation = data.sunElevation;
    if (typeof data.sunAzimuth === 'number') this.atmosphere.settings.sunAzimuth = data.sunAzimuth;
    if (typeof data.windStrength === 'number') this.atmosphere.settings.windStrength = data.windStrength;
    if (typeof data.fogDensity === 'number') this.atmosphere.settings.fogDensity = data.fogDensity;
    if (typeof data.celSoftness === 'number') this.atmosphere.settings.celSoftness = data.celSoftness;
    if (typeof data.bloomStrength === 'number') this.atmosphere.settings.bloomStrength = data.bloomStrength;
    if (typeof data.godRayStrength === 'number') this.atmosphere.settings.godRayStrength = data.godRayStrength;
    this.atmosphere.applySettings();
    this.syncAtmosphereToPost();

    if (Array.isArray(data.heights)) {
      this.terrain.deserializeHeights(data.heights);
      this.foliage.syncHeightsInRadius(0, 0, 200);
    }
    if (Array.isArray(data.trees)) {
      this.trees.clearAndReload(data.trees);
    }
  }

  private bindEvents(): void {
    window.addEventListener('resize', () => {
      this.camera.aspect = window.innerWidth / window.innerHeight;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(window.innerWidth, window.innerHeight);
      this.post.setSize(window.innerWidth, window.innerHeight);
    });

    window.addEventListener('keydown', (e) => {
      this.pressedKeys.add(e.key.toLowerCase());
    });
    window.addEventListener('keyup', (e) => {
      this.pressedKeys.delete(e.key.toLowerCase());
    });

    this.canvas.addEventListener('pointerdown', (e) => {
      this.camLerpTarget = null;
      if (this.activeTool === 'orbit' || e.button !== 0) return;
      this.isPainting = true;
      this.updatePointer(e);
      this.applyBrushAtPointer(true);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      this.updatePointer(e);
      if (this.activeTool !== 'orbit') {
        const hit = this.raycastTerrain();
        if (hit) {
          this.brushRing.visible = true;
          this.brushRing.position.set(hit.x, hit.y + 0.18, hit.z);
          this.brushRing.scale.setScalar(this.activeTool === 'stamp_tree' ? 2.4 : this.brushRadius);
        } else {
          this.brushRing.visible = false;
        }
        if (this.isPainting) {
          this.applyBrushAtPointer(false);
        }
      }
    });

    window.addEventListener('pointerup', () => {
      this.isPainting = false;
    });
  }

  private updatePointer(e: PointerEvent): void {
    const rect = this.canvas.getBoundingClientRect();
    this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  }

  private raycastTerrain(): THREE.Vector3 | null {
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const hits = this.raycaster.intersectObject(this.terrain.mesh, false);
    return hits.length > 0 ? hits[0].point : null;
  }

  private applyBrushAtPointer(isClickDown: boolean): void {
    const hit = this.raycastTerrain();
    if (!hit) return;

    const r = this.brushRadius;
    const s = this.brushStrength;

    switch (this.activeTool) {
      case 'raise':
      case 'lower':
      case 'smooth':
        this.terrain.sculpt(hit.x, hit.z, r, s, this.activeTool);
        this.foliage.syncHeightsInRadius(hit.x, hit.z, r);
        this.requestShadowUpdate();
        break;
      case 'paint_path':
        this.terrain.paintSplat(hit.x, hit.z, r, s, 2);
        break;
      case 'paint_grass':
        this.terrain.paintSplat(hit.x, hit.z, r, s, 1);
        this.foliage.paintFoliage(hit.x, hit.z, r, 'grass');
        break;
      case 'paint_flowers':
        this.foliage.paintFoliage(hit.x, hit.z, r, 'wildflowers');
        break;
      case 'paint_mana':
        this.foliage.paintFoliage(hit.x, hit.z, r, 'mana');
        break;
      case 'stamp_tree': {
        const now = performance.now();
        if (isClickDown || now - this.lastTreeStampAt > 380) {
          this.lastTreeStampAt = now;
          const scale = 0.85 + Math.random() * 0.55;
          this.trees.spawnTree(hit.x, hit.z, this.activeTreeSpecies, scale);
          this.requestShadowUpdate();
        }
        break;
      }
    }
  }

  private handleFlyNavigation(dt: number): void {
    const speed = (this.pressedKeys.has('shift') ? 44 : 20) * dt;
    const forward = new THREE.Vector3();
    this.camera.getWorldDirection(forward);
    forward.y = 0;
    if (forward.lengthSq() > 0.001) forward.normalize();
    const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();

    const move = new THREE.Vector3();
    if (this.pressedKeys.has('w')) move.add(forward);
    if (this.pressedKeys.has('s')) move.sub(forward);
    if (this.pressedKeys.has('d')) move.add(right);
    if (this.pressedKeys.has('a')) move.sub(right);
    if (this.pressedKeys.has('e')) move.y += 0.8;
    if (this.pressedKeys.has('q')) move.y -= 0.8;

    if (move.lengthSq() > 0) {
      this.camLerpTarget = null;
      move.normalize().multiplyScalar(speed);
      this.camera.position.add(move);
      this.controls.target.add(move);
    }
  }

  public setPaused(paused: boolean): void {
    const wasPaused = this.paused;
    this.paused = paused;
    if (wasPaused && !paused) {
      this.clock.getDelta();
      requestAnimationFrame(this.animate);
    }
  }

  public renderSingleFrame(dt = 0.016): void {
    this.shared.uTime.value += dt;
    this.controls.update();
    this.atmosphere.update(dt, this.camera.position);
    this.atmosphere.syncShadowUniforms();
    this.post.updateSunScreenPos(this.camera, this.shared.uSunDir.value);
    this.post.render(dt);
    if (this.shared.uShadowEnabled.value < 0.5 && this.atmosphere.sunLight.shadow.map) {
      this.atmosphere.syncShadowUniforms();
    }
  }

  private animate = (): void => {
    if (this.paused) return;
    const frameStart = performance.now();
    const dt = Math.min(this.clock.getDelta(), 0.05);
    this.shared.uTime.value += dt;

    this.handleFlyNavigation(dt);

    if (this.camLerpTarget) {
      const k = 1.0 - Math.exp(-dt * 4.5);
      this.camera.position.lerp(this.camLerpTarget.pos, k);
      this.controls.target.lerp(this.camLerpTarget.target, k);
      if (this.camera.position.distanceTo(this.camLerpTarget.pos) < 0.12) {
        this.camLerpTarget = null;
      }
    }

    this.controls.update();
    this.atmosphere.update(dt, this.camera.position);

    // Keep real directional shadow map & projected god-ray sun UV synchronized
    this.atmosphere.syncShadowUniforms();
    this.post.updateSunScreenPos(this.camera, this.shared.uSunDir.value);
    this.post.render(dt);

    // After the very first render allocates sunLight.shadow.map, immediately sync shadow uniforms
    if (this.shared.uShadowEnabled.value < 0.5 && this.atmosphere.sunLight.shadow.map) {
      this.atmosphere.syncShadowUniforms();
    }

    this.frameCounter++;
    this.fpsAccum += dt;
    if (this.fpsAccum >= 0.5) {
      this.currentFps = Math.round(this.frameCounter / this.fpsAccum);
      this.frameCounter = 0;
      this.fpsAccum = 0;
      this.onStats?.({
        fps: this.currentFps,
        meadowCards: this.foliage.activeCount,
        canopyCards: this.trees.getCanopyCardCount(),
        trees: this.trees.trees.length,
      });
    }

    const elapsed = performance.now() - frameStart;
    if (this.isSoftwareRenderer && elapsed > 35) {
      // Yield cleanly to browser UI/compositor on software WebGL renderers
      window.setTimeout(() => requestAnimationFrame(this.animate), 28);
    } else {
      requestAnimationFrame(this.animate);
    }
  };
}
