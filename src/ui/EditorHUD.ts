import type { BrushTool, CameraBookmarkId, EngineStats, EnvironmentEngine } from '../engine/EnvironmentEngine';
import type { TimePresetId } from '../engine/Atmosphere';
import type { TreeSpecies } from '../engine/StylizedTreeSystem';

/**
 * Interactive Environment Authoring Studio HUD.
 * Provides live terrain sculpting, foliage/tree card brushes, camera landmarks,
 * time-of-day atmosphere sliders, and JSON world export/import.
 */
export class EditorHUD {
  private statsEl!: HTMLElement;
  private hudVisible = true;

  constructor(private root: HTMLElement, private engine: EnvironmentEngine) {
    this.render();
    this.bindControls();
  }

  public updateStats(stats: EngineStats): void {
    if (!this.statsEl) return;
    this.statsEl.innerHTML = `
      <span><strong>${stats.fps}</strong> FPS</span>
      <span><strong>${stats.meadowCards.toLocaleString()}</strong> Meadow Cards</span>
      <span><strong>${stats.canopyCards.toLocaleString()}</strong> Canopy Cards</span>
      <span><strong>${stats.trees}</strong> Trees</span>
    `;
  }

  private render(): void {
    this.root.innerHTML = `
      <header class="hud-topbar">
        <div class="brand-plate">
          <div>
            <h1 class="brand-title">ORBIS</h1>
            <div class="brand-sub">Stylized Environment Engine</div>
          </div>
          <div class="stats-strip" id="engine-stats">
            <span><strong>60</strong> FPS</span>
            <span><strong>--</strong> Meadow Cards</span>
            <span><strong>--</strong> Canopy Cards</span>
          </div>
        </div>

        <nav class="hud-topbar-controls" aria-label="Camera and World Controls">
          <button class="btn btn-compact active" data-cam="vista">Vista</button>
          <button class="btn btn-compact" data-cam="archway">Rune Arch</button>
          <button class="btn btn-compact" data-cam="waterfall">Waterfalls</button>
          <button class="btn btn-compact" data-cam="canopy">Tree Canopy</button>
          <span class="divider" style="width:1px;height:18px;margin:0 2px;"></span>
          <button class="btn btn-compact" id="btn-export-world">Export JSON</button>
          <button class="btn btn-compact" id="btn-import-world">Load JSON</button>
          <input type="file" id="file-import-world" accept=".json" style="display:none" />
        </nav>
      </header>

      <aside class="hud-panel left-dock" aria-label="Terrain and Foliage Brushes">
        <div>
          <div class="panel-heading">World Brushes</div>
          <div class="tool-grid" id="tool-grid">
            <button class="btn active" data-tool="orbit">Orbit View</button>
            <button class="btn" data-tool="raise">Raise Hill</button>
            <button class="btn" data-tool="lower">Carve Valley</button>
            <button class="btn" data-tool="smooth">Smooth</button>
            <button class="btn" data-tool="paint_path">Paint Path</button>
            <button class="btn" data-tool="paint_grass">Paint Grass</button>
            <button class="btn" data-tool="paint_flowers">Wildflowers</button>
            <button class="btn" data-tool="paint_mana">Mana Herbs</button>
            <button class="btn" data-tool="stamp_tree" style="grid-column: span 2;">Stamp Stylized Tree</button>
          </div>
        </div>

        <div id="tree-species-box">
          <div class="panel-heading">Tree Canopy Species</div>
          <div class="species-row" id="species-grid">
            <button class="btn active" data-species="emerald"><span class="swatch" style="background:#5ec458"></span>Emerald</button>
            <button class="btn" data-species="autumn"><span class="swatch" style="background:#f09c35"></span>Autumn</button>
            <button class="btn" data-species="pine"><span class="swatch" style="background:#2d8b6b"></span>Pine Fan</button>
            <button class="btn" data-species="blossom"><span class="swatch" style="background:#f5a2be"></span>Blossom</button>
          </div>
        </div>

        <div class="divider"></div>

        <div class="slider-field">
          <div class="slider-header"><span>Brush Radius</span><span id="val-radius">7.5 m</span></div>
          <input type="range" id="sl-radius" min="2" max="22" step="0.5" value="7.5" />
        </div>

        <div class="slider-field">
          <div class="slider-header"><span>Brush Strength</span><span id="val-strength">0.80</span></div>
          <input type="range" id="sl-strength" min="0.15" max="2.0" step="0.05" value="0.8" />
        </div>

        <div class="divider"></div>

        <div>
          <div class="panel-heading">Active Card Atlases (RGBA)</div>
          <div class="card-preview-strip">
            <div class="atlas-thumb">
              <img src="./assets/textures/tree_canopy_cards_rgba.png" alt="Tree canopy card atlas" />
              <span>Canopy (2×2)</span>
            </div>
            <div class="atlas-thumb">
              <img src="./assets/textures/meadow_foliage_cards_rgba.png" alt="Meadow foliage card atlas" />
              <span>Meadow (3×3)</span>
            </div>
          </div>
        </div>
      </aside>

      <aside class="hud-panel right-dock" aria-label="Atmosphere and Shader Controls">
        <div>
          <div class="panel-heading">Time of Day</div>
          <div class="preset-row" id="preset-grid">
            <button class="btn btn-compact active" data-preset="golden">Golden Hour</button>
            <button class="btn btn-compact" data-preset="midday">Crisp Midday</button>
            <button class="btn btn-compact" data-preset="sunset">Amber Sunset</button>
            <button class="btn btn-compact" data-preset="twilight">Twilight</button>
          </div>
        </div>

        <div class="divider"></div>

        <div class="panel-heading">Lighting &amp; Cel Shading</div>

        <div class="slider-field">
          <div class="slider-header"><span>Sun Elevation</span><span id="val-elev">24°</span></div>
          <input type="range" id="sl-elev" min="6" max="75" step="1" value="24" />
        </div>

        <div class="slider-field">
          <div class="slider-header"><span>Sun Azimuth</span><span id="val-azim">332°</span></div>
          <input type="range" id="sl-azim" min="0" max="360" step="2" value="332" />
        </div>

        <div class="slider-field">
          <div class="slider-header"><span>Cel Terminator Softness</span><span id="val-cel">0.14</span></div>
          <input type="range" id="sl-cel" min="0.02" max="0.35" step="0.01" value="0.14" />
        </div>

        <div class="slider-field">
          <div class="slider-header"><span>Bloom &amp; God Rays</span><span id="val-godrays">0.26</span></div>
          <input type="range" id="sl-godrays" min="0" max="0.6" step="0.02" value="0.26" />
        </div>

        <div class="divider"></div>

        <div class="panel-heading">Wind, Foliage &amp; Mist</div>

        <div class="slider-field">
          <div class="slider-header"><span>Meadow Wind Wave</span><span id="val-wind">1.00×</span></div>
          <input type="range" id="sl-wind" min="0" max="2.4" step="0.05" value="1.0" />
        </div>

        <div class="slider-field">
          <div class="slider-header"><span>Meadow Card Density</span><span id="val-density">100%</span></div>
          <input type="range" id="sl-density" min="15" max="100" step="5" value="100" />
        </div>

        <div class="slider-field">
          <div class="slider-header"><span>Aerial Perspective Mist</span><span id="val-fog">0.0036</span></div>
          <input type="range" id="sl-fog" min="0.001" max="0.009" step="0.0002" value="0.0036" />
        </div>
      </aside>

      <div class="hud-panel bottom-hint">
        <span><kbd>Drag</kbd> Orbit / Paint</span>
        <span><kbd>WASD</kbd> Fly</span>
        <span><kbd>Q</kbd>/<kbd>E</kbd> Elevation</span>
        <span><kbd>H</kbd> Toggle HUD</span>
      </div>

      <button class="hud-toggle-fab" id="btn-toggle-hud">Hide UI (H)</button>
    `;

    this.statsEl = this.root.querySelector('#engine-stats')!;
  }

  private bindControls(): void {
    // Camera bookmark buttons
    this.root.querySelectorAll<HTMLButtonElement>('[data-cam]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.root.querySelectorAll('[data-cam]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.engine.goToCamera(btn.dataset.cam as CameraBookmarkId);
      });
    });

    // Brush tool buttons
    this.root.querySelectorAll<HTMLButtonElement>('[data-tool]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.root.querySelectorAll('[data-tool]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.engine.setTool(btn.dataset.tool as BrushTool);
      });
    });

    // Tree species selector
    this.root.querySelectorAll<HTMLButtonElement>('[data-species]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.root.querySelectorAll('[data-species]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.engine.activeTreeSpecies = btn.dataset.species as TreeSpecies;
        // Automatically switch to Stamp Stylized Tree brush for zero-friction authoring
        this.root.querySelectorAll('[data-tool]').forEach((b) => b.classList.remove('active'));
        this.root.querySelector('[data-tool="stamp_tree"]')?.classList.add('active');
        this.engine.setTool('stamp_tree');
      });
    });

    // Time-of-day presets
    const slElev = this.root.querySelector<HTMLInputElement>('#sl-elev')!;
    const slAzim = this.root.querySelector<HTMLInputElement>('#sl-azim')!;
    const slCel = this.root.querySelector<HTMLInputElement>('#sl-cel')!;
    const slGodRays = this.root.querySelector<HTMLInputElement>('#sl-godrays')!;
    const slWind = this.root.querySelector<HTMLInputElement>('#sl-wind')!;
    const slFog = this.root.querySelector<HTMLInputElement>('#sl-fog')!;

    const syncAtmosphereUI = () => {
      const s = this.engine.atmosphere.settings;
      slElev.value = String(s.sunElevation);
      slAzim.value = String(s.sunAzimuth);
      slCel.value = String(s.celSoftness);
      slGodRays.value = String(s.godRayStrength);
      slWind.value = String(s.windStrength);
      slFog.value = String(s.fogDensity);
      this.root.querySelector('#val-elev')!.textContent = `${s.sunElevation}°`;
      this.root.querySelector('#val-azim')!.textContent = `${s.sunAzimuth}°`;
      this.root.querySelector('#val-cel')!.textContent = s.celSoftness.toFixed(2);
      this.root.querySelector('#val-godrays')!.textContent = s.godRayStrength.toFixed(2);
      this.root.querySelector('#val-wind')!.textContent = `${s.windStrength.toFixed(2)}×`;
      this.root.querySelector('#val-fog')!.textContent = s.fogDensity.toFixed(4);
    };

    this.root.querySelectorAll<HTMLButtonElement>('[data-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.root.querySelectorAll('[data-preset]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.engine.atmosphere.setPreset(btn.dataset.preset as TimePresetId);
        this.engine.syncAtmosphereToPost();
        syncAtmosphereUI();
      });
    });

    slGodRays.addEventListener('input', () => {
      const v = parseFloat(slGodRays.value);
      this.engine.atmosphere.settings.godRayStrength = v;
      this.engine.atmosphere.settings.bloomStrength = Math.min(0.45, v * 0.9);
      this.engine.syncAtmosphereToPost();
      this.root.querySelector('#val-godrays')!.textContent = v.toFixed(2);
    });

    // Sliders
    this.root.querySelector<HTMLInputElement>('#sl-radius')!.addEventListener('input', (e) => {
      const v = parseFloat((e.target as HTMLInputElement).value);
      this.engine.brushRadius = v;
      this.root.querySelector('#val-radius')!.textContent = `${v.toFixed(1)} m`;
    });

    this.root.querySelector<HTMLInputElement>('#sl-strength')!.addEventListener('input', (e) => {
      const v = parseFloat((e.target as HTMLInputElement).value);
      this.engine.brushStrength = v;
      this.root.querySelector('#val-strength')!.textContent = v.toFixed(2);
    });

    slElev.addEventListener('input', () => {
      const v = parseFloat(slElev.value);
      this.engine.atmosphere.settings.sunElevation = v;
      this.engine.atmosphere.applySettings();
      this.engine.requestShadowUpdate();
      this.root.querySelector('#val-elev')!.textContent = `${v}°`;
    });

    slAzim.addEventListener('input', () => {
      const v = parseFloat(slAzim.value);
      this.engine.atmosphere.settings.sunAzimuth = v;
      this.engine.atmosphere.applySettings();
      this.engine.requestShadowUpdate();
      this.root.querySelector('#val-azim')!.textContent = `${v}°`;
    });

    slCel.addEventListener('input', () => {
      const v = parseFloat(slCel.value);
      this.engine.atmosphere.settings.celSoftness = v;
      this.engine.atmosphere.applySettings();
      this.root.querySelector('#val-cel')!.textContent = v.toFixed(2);
    });

    slWind.addEventListener('input', () => {
      const v = parseFloat(slWind.value);
      this.engine.atmosphere.settings.windStrength = v;
      this.engine.atmosphere.applySettings();
      this.root.querySelector('#val-wind')!.textContent = `${v.toFixed(2)}×`;
    });

    this.root.querySelector<HTMLInputElement>('#sl-density')!.addEventListener('input', (e) => {
      const v = parseFloat((e.target as HTMLInputElement).value);
      this.engine.foliage.setDensityScale(v / 100);
      this.root.querySelector('#val-density')!.textContent = `${Math.round(v)}%`;
    });

    slFog.addEventListener('input', () => {
      const v = parseFloat(slFog.value);
      this.engine.atmosphere.settings.fogDensity = v;
      this.engine.atmosphere.applySettings();
      this.root.querySelector('#val-fog')!.textContent = v.toFixed(4);
    });

    // Export / Import World JSON
    this.root.querySelector('#btn-export-world')!.addEventListener('click', () => {
      const json = this.engine.exportWorldJSON();
      const blob = new Blob([json], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'orbis-world.json';
      a.click();
      URL.revokeObjectURL(url);
    });

    const fileInput = this.root.querySelector<HTMLInputElement>('#file-import-world')!;
    this.root.querySelector('#btn-import-world')!.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', async () => {
      const file = fileInput.files?.[0];
      if (!file) return;
      const text = await file.text();
      this.engine.importWorldJSON(text);
      syncAtmosphereUI();
    });

    // Hide/Show HUD toggle (button + H hotkey)
    const toggleBtn = this.root.querySelector<HTMLButtonElement>('#btn-toggle-hud')!;
    const toggleHud = () => {
      this.hudVisible = !this.hudVisible;
      this.root.classList.toggle('hud-hidden', !this.hudVisible);
      toggleBtn.textContent = this.hudVisible ? 'Hide UI (H)' : 'Show UI (H)';
    };
    toggleBtn.addEventListener('click', toggleHud);
    window.addEventListener('keydown', (e) => {
      if (e.key.toLowerCase() === 'h' && !(e.target instanceof HTMLInputElement)) {
        toggleHud();
      }
    });
  }
}
