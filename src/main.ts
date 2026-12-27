import './styles/editor.css';
import { EnvironmentEngine } from './engine/EnvironmentEngine';
import { EditorHUD } from './ui/EditorHUD';

async function bootstrap(): Promise<void> {
  const canvas = document.getElementById('viewport') as HTMLCanvasElement;
  const hudRoot = document.getElementById('hud-root') as HTMLElement;

  const engine = new EnvironmentEngine(canvas);
  const hud = new EditorHUD(hudRoot, engine);

  await engine.init((stats) => hud.updateStats(stats));
}

bootstrap().catch((err) => {
  console.error('Failed to initialize ORBIS Environment Engine:', err);
});
