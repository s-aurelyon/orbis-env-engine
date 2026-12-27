import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Atmosphere, type SharedUniforms, type TimePresetId } from './Atmosphere';
import { TerrainSystem } from './TerrainSystem';
import { FoliageCardSystem } from './FoliageCardSystem';
import { StylizedTreeSystem, type PlacedTree, type TreeSpecies } from './StylizedTreeSystem';
import { StylizedWater } from './StylizedWater';
import { RuinsAndProps } from './RuinsAndProps';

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
  heights: number[];
  trees: PlacedTree[];
}

const CAMERA_BOOKMARKS: Record<CameraBookmarkId, { pos: THREE.Vector3; target: THREE.Vector3 }> = {
  // Iconic elevated framing matching our Sunlit Highlands & Rune Archway concept art!
  vista: {
    pos: new THREE.Vector3(-34, 21.5, 42),
    target: new THREE.Vector3(10, 8.0, -6),
  },
  archway: {
    pos: new THREE.Vector3(-30.5, 14.5, 36.5),
    target: new THREE.Vector3(-18, 13.0, 22),
  },
  waterfall: {
    pos: new THREE.Vector3(6, 13.5, 22),
    target: new THREE.Vector3(38, 8.5, -2),
  },
  canopy: {
    pos: new THREE.Vector3(-22, 16.5, 18),
    target: new THREE.Vector3(-33, 13.5, 4),
  },
};

export class EnvironmentEngine {
  public readonly renderer: THREE.WebGLRenderer;
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly controls: OrbitControls;

  public readonly shared: SharedUniforms;
  public atmosphere!: Atmosphere;
  public terrain!: TerrainSystem;
  public foliage!: FoliageCardSystem;
  public trees!: StylizedTreeSystem;
  public water!: StylizedWater;
  public ruins!: RuinsAndProps;

  // Interactive Editor State
  public activeTool: BrushTool = 'orbit';
  public brushRadius = 7.5;
  public brushStrength = 0.8;
  public activeTreeSpecies: TreeSpecies = 'emerald';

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
  private onStats?: (stats: EngineStats) => void;

  constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.3, 950);
    this.camera.position.copy(CAMERA_BOOKMARKS.vista.pos);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(CAMERA_BOOKMARKS.vista.target);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 175;
    this.controls.update();

    this.shared = {
      uTime: { value: 0 },
      uSunDir: { value: new THREE.Vector3(0.6, 0.45, 0.5).normalize() },
      uSunColor: { value: new THREE.Color('#fff2c6') },
      uShadowTint: { value: new THREE.Color('#3d6a8c') },
      uFogColor: { value: new THREE.Color('#b8dfea') },
      uFogDensity: { value: 0.0038 },
      uWindStrength: { value: 1.0 },
      uCelSoftness: { value: 0.14 },
    };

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

    const [canopyAtlas, meadowAtlas, cloudAtlas, barkTex, stoneTex] = await Promise.all([
      loader.loadAsync('./assets/textures/tree_canopy_cards_rgba.png'),
      loader.loadAsync('./assets/textures/meadow_foliage_cards_rgba.png'),
      loader.loadAsync('./assets/textures/sky_cloud_cards_rgba.png'),
      loader.loadAsync('./assets/textures/stylized_bark.png'),
      loader.loadAsync('./assets/textures/stylized_stone.png'),
    ]);

    this.atmosphere = new Atmosphere(this.scene, this.shared, cloudAtlas);
    this.terrain = new TerrainSystem(this.scene, this.shared, stoneTex);
    this.water = new StylizedWater(this.scene, this.terrain, this.shared);
    this.ruins = new RuinsAndProps(this.scene, this.terrain, this.shared, stoneTex, barkTex);
    this.trees = new StylizedTreeSystem(this.scene, this.terrain, this.shared, canopyAtlas, barkTex);
    this.foliage = new FoliageCardSystem(this.scene, this.terrain, this.shared, meadowAtlas);

    this.bindEvents();
    this.animate();
  }

  public setTool(tool: BrushTool): void {
    this.activeTool = tool;
    this.controls.enabled = tool === 'orbit';
    if (tool === 'orbit') {
      this.brushRing.visible = false;
      this.isPainting = false;
    }
  }

  public goToCamera(id: CameraBookmarkId): void {
    const bm = CAMERA_BOOKMARKS[id];
    this.camLerpTarget = {
      pos: bm.pos.clone(),
      target: bm.target.clone(),
    };
  }

  public exportWorldJSON(): string {
    const payload: WorldSaveData = {
      version: 1,
      preset: this.atmosphere.settings.preset,
      sunElevation: this.atmosphere.settings.sunElevation,
      sunAzimuth: this.atmosphere.settings.sunAzimuth,
      windStrength: this.atmosphere.settings.windStrength,
      fogDensity: this.atmosphere.settings.fogDensity,
      celSoftness: this.atmosphere.settings.celSoftness,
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
    this.atmosphere.applySettings();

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

  private animate = (): void => {
    requestAnimationFrame(this.animate);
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
    this.renderer.render(this.scene, this.camera);

    // Update FPS & stats roughly twice a second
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
  };
}
