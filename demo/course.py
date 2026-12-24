# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender-only entry point. Use the procedural materials, never pack local photos."""
from pathlib import Path
import sys


def build(track, output=None):
    import bpy
    sys.path.insert(0, str(track))
    from collect import prepare_sample
    from cycles_runtime import runtime
    from geometry import load_config, sample_layout
    from renderer import render_sensor_rgb, setup_viewport, write_png

    config = load_config(track / "config.json")
    config["appearance"]["mode"] = "procedural"
    config["render"].update(engine="CYCLES", samples=3)
    if output is not None:
        runtime.configure("CPU")
    layout = sample_layout(config, 42)
    for scenario, seed in (("on_track", 23), ("heading_error", 240), ("obstacle", 45)):
        frame = prepare_sample(config, layout, scenario, seed)
        if output is None:
            if not bpy.app.background:
                setup_viewport(config)
                for screen in bpy.data.screens:
                    for area in screen.areas:
                        if area.type == "VIEW_3D":
                            area.spaces.active.region_3d.view_distance = 1.65
                            area.spaces.active.show_region_ui = False
            print("JETANK course ready", flush=True)
            return
        scene = bpy.context.scene
        _, image, _ = render_sensor_rgb(scene, frame, config, scratch=str(output))
        write_png(output / (scenario + ".png"), image)
        print("JETANK rendered", scenario, flush=True)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    build(Path(args[0]), Path(args[1]) if len(args) > 1 else None)
