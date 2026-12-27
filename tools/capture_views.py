#!/usr/bin/env python3
"""
Headless Playwright screenshot capture for ORBIS Environment Engine visual QC.
Captures multiple camera viewpoints and lighting presets at 1600x900 using SwiftShader WebGL.
"""
import argparse
import os
import sys
import time
from playwright.sync_api import sync_playwright

VIEWS = [
    ("vista_hud", "vista", "golden", True),
    ("vista", "vista", "golden", False),
    ("archway", "archway", "golden", False),
    ("waterfall", "waterfall", "golden", False),
    ("canopy", "canopy", "golden", False),
    ("vista_sunset", "vista", "sunset", False),
    ("vista_midday", "vista", "midday", False),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:5173/")
    parser.add_argument("--out", default="docs/qc_shots")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--only", nargs="*", help="Subset of view names to capture")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    selected = [v for v in VIEWS if not args.only or v[0] in args.only]

    console_errors = []
    page_errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--no-sandbox",
            ],
        )
        page = browser.new_page(viewport={"width": args.width, "height": args.height})
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        print(f"Loading {args.url} ...")
        page.goto(args.url, wait_until="domcontentloaded", timeout=60000)

        # Wait for engine init
        page.wait_for_function(
            "() => window.__ORBIS_ENGINE__ && window.__ORBIS_ENGINE__.post",
            timeout=60000,
        )
        # Pause the continuous RAF loop so SwiftShader compositor is immediately free for screenshots
        page.evaluate(
            """() => {
                const eng = window.__ORBIS_ENGINE__;
                eng.setPaused(true);
                eng.requestShadowUpdate();
                eng.renderSingleFrame(0.016);
                eng.renderSingleFrame(0.016);
            }"""
        )

        for name, cam_id, preset, show_hud in selected:
            page.evaluate(
                """([camId, preset, showHud]) => {
                    const eng = window.__ORBIS_ENGINE__;
                    if (eng.atmosphere.settings.preset !== preset) {
                        eng.atmosphere.setPreset(preset);
                        eng.syncAtmosphereToPost();
                    }
                    eng.goToCamera(camId, true);
                    eng.requestShadowUpdate();
                    document.querySelectorAll('#hud, .hud-panel, .top-bar, .bottom-bar, .hud-root, aside, header, .hud-dock, .hud-topbar, button').forEach(el => {
                        el.style.display = showHud ? '' : 'none';
                    });
                    // Two frames: first updates directional shadow map, second samples it cleanly
                    eng.renderSingleFrame(0.016);
                    eng.renderSingleFrame(0.016);
                }""",
                [cam_id, preset, show_hud],
            )
            page.wait_for_timeout(120)
            out_path = os.path.join(args.out, f"{name}.png")
            page.screenshot(path=out_path, timeout=30000)
            print(f"Captured {out_path}")

        browser.close()

    if console_errors or page_errors:
        print("ERRORS DETECTED:")
        for e in console_errors:
            print("  [console.error]", e)
        for e in page_errors:
            print("  [pageerror]", e)
        sys.exit(1)
    else:
        print("All views captured with 0 console/page errors.")


if __name__ == "__main__":
    main()
