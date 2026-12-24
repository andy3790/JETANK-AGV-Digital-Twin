# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-process Cycles selection for factory-startup batch jobs only."""
import json

CHOICES = ("AUTO", "OPTIX", "CUDA", "CPU")


def select(prefs, requested, skip=()):
    if requested not in CHOICES:
        raise ValueError(requested)
    failures = []
    for backend in (CHOICES[1:] if requested == "AUTO" else (requested,)):
        if backend in skip:
            continue
        if backend == "CPU":
            return backend, ["CPU"], failures
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            names = [d.name for d in prefs.devices if d.type == backend]
            if names:
                for d in prefs.devices:
                    d.use = d.type == backend
                return backend, names, failures
            failures.append(backend + " unavailable")
        except (TypeError, AttributeError, RuntimeError, ValueError) as exc:
            failures.append(str(exc))
    raise RuntimeError("Cycles " + requested + " unavailable. Try AUTO or CPU. " + str(failures))


class Cycles:
    def __init__(self):
        self.info = None
        self.failed = []

    def configure(self, requested):
        import bpy
        prefs = bpy.context.preferences.addons["cycles"].preferences
        backend, names, warnings = select(prefs, requested, self.failed)
        self.info = dict(requested=requested, backend=backend, devices=names,
                         warnings=warnings, failed=list(self.failed))
        print("JETANK_CYCLES " + json.dumps(self.info), flush=True)

    def apply(self, scene):
        gpu = self.info and self.info["backend"] != "CPU"
        scene.cycles.device = "GPU" if gpu else "CPU"
        if self.info:
            scene.render.use_persistent_data = bool(gpu)
            if hasattr(scene.cycles, "denoising_use_gpu"):
                scene.cycles.denoising_use_gpu = bool(gpu)

    def render(self, scene, operation):
        while True:
            try:
                if "FINISHED" not in operation(write_still=True):
                    raise RuntimeError("Cycles render cancelled")
                return
            except RuntimeError as exc:
                if not self.info or self.info["requested"] != "AUTO" or self.info["backend"] == "CPU":
                    raise
                if not any(k in str(exc).lower() for k in ("optix", "cuda", "device", "out of memory")):
                    raise
                print("Cycles fallback:", exc, flush=True)
                self.failed.append(self.info["backend"])
                self.configure("AUTO")
                self.apply(scene)


runtime = Cycles()
