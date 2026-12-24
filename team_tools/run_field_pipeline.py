"""From registered physical runs to a GPU-trained candidate and a matched original-mat comparison."""
import argparse
from pathlib import Path
from field_recordings import ROOT, load, save, sha
from calibrate_field import fit_manifest
from field_dataset import generate
from train_field_mask import train
from field_trials import simulated
from build_field_kit import build
from field_incident import compare as compare_incident


def run(manifest, out, kit, edge, prior, epochs=25):
    manifest = manifest.resolve()
    out = out.resolve()
    original = kit / "JETANK_Yellow_Outer"
    base = edge / "models/road_following.pt"
    net = edge / "models/road_field_fp32.onnx"
    source = load(manifest)
    fingerprint = dict(manifest=sha(manifest), inputs=[{k: sha(manifest.parent / r[k]) for k in ("log", "clips", "video")} for r in source["runs"]],
                     base=sha(base), old_model=sha(net), old_release=sha(original / "road_field_fp32.reference.json"),
                     prior=sha(prior) if prior else None, epochs=epochs)
    out.mkdir(parents=True, exist_ok=True)
    identity = out / "pipeline_inputs.json"
    if identity.is_file() and load(identity) != fingerprint:
        raise ValueError("Different recordings or settings; use a new experiment folder")
    save(identity, fingerprint)
    calibration = out / "calibration"
    profile = calibration / "field_profile.json"
    if not (calibration / "calibration_comparison.json").is_file():
        fit_manifest(manifest, calibration, prior)
    if load(profile)["status"] != "heldout_pass":
        save(out / "status.json", dict(stage="calibration_failed", criteria=load(profile)["heldout"]))
        return 2
    data = out / "dataset"
    candidate = out / "candidate"
    trials = out / "simulation"
    if not (data / "dataset.json").is_file():
        generate(profile, manifest, data)
    if not (candidate / "auto_candidate.json").is_file():
        train(base, profile, data / "dataset.json", candidate, epochs)
    archive = kit.parent / "Road_Head_Lab/logs"
    if archive.is_dir() and (kit / "reports/actual_outer_annotation.json").is_file():
        compare_incident(candidate, archive, kit / "reports/actual_outer_annotation.json", out / "historical_incident.json")
    if not (trials / "sim_acceptance.json").is_file():
        simulated(profile, candidate, original, net, trials)
    sim = load(trials / "sim_acceptance.json")
    if not (sim["all_laps"] and sim["all_merges"]):
        save(out / "status.json", dict(stage="simulation_failed", criteria=sim))
        return 3
    delivery = out / "JETANK_Field_Candidate.zip"
    if not delivery.exists():
        build(original, delivery, candidate)
    save(out / "status.json", dict(stage="ready_for_independent_physical_trials", zip_sha256=sha(delivery)))
    return 0


if __name__ == "__main__":
    home = ROOT.parent / "pjt8_road_head"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--previous", type=Path, default=home / "JETANK_YellowJunction_2026-11-24")
    parser.add_argument("--edge", type=Path, default=home / "JETANK_EdgeCorner_2026-11-23")
    parser.add_argument("--epochs", type=int, default=25)
    a = parser.parse_args()
    raise SystemExit(run(a.measurements, a.out, a.previous, a.edge, a.prior, a.epochs))
