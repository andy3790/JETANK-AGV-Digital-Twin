import copy
import json
from pathlib import Path

from jetank_ml.collection_report import gallery_payload, write_gallery
from jetank_ml.common import read_jsonl, write_jsonl
from jetank_ml.workflow import readiness


def test_review_uses_canonical_states_and_hides_unobserved_coordinates(tmp_path, spec, photo_root):
    source = photo_root / "mobilenetv2_tools/data/photo_v2_outer_split.jsonl"
    report = readiness(source, spec)
    rows = read_jsonl(source)
    row = copy.deepcopy(rows[0])
    # Global scene knowledge must not turn an unknown training label into clear.
    row["id"] = "</script><script>bad()</script>"
    row["labels"]["collision"] = [2, 2, 2]
    row["labels"]["collision_valid"] = [True, True, True]
    row["labels"]["waypoint_valid"] = [False] * 3
    row["labels"]["waypoints_m"] = [None] * 3
    row["annotation_audit"] = {"waypoint_uv_px": [[10, 20]] * 3,
                               "waypoint_visibility_reason": ["behind_camera"] * 3,
                               "ground_coverage": [.63, .94, .62],
                               "omniscient_blocked_for_audit_only": [False] * 3}
    path = tmp_path / "dataset.jsonl"
    write_jsonl(path, [row])
    payload = gallery_payload(path, report, spec)
    shown = payload["frames"][0]
    assert shown["labels"]["collision"] == [2, 2, 2]
    assert shown["pixels"] == [None] * 3
    assert "annotation_audit" not in shown
    assert shown["diagnostics"]["waypoint_visibility_reason"] == ["behind_camera"] * 3
    assert shown["diagnostics"]["ground_coverage"] == [.63, .94, .62]
    assert "omniscient_blocked_for_audit_only" not in shown["diagnostics"]
    page = write_gallery(path, report, spec).read_text(encoding="utf-8")
    assert row["id"] not in page and "__COLLECTION_DATA__" not in page
    embedded = page.split('<script id="collection-data" type="application/json">', 1)[1].split('</script>', 1)[0]
    assert json.loads(embedded) == payload


def test_prepared_data_registers_portable_paths_and_label_report(tmp_path, monkeypatch, spec, photo_root):
    from jetank_ml import workflow
    # Exercise the real converter, session split, readiness gate and report on
    # existing RGB/depth/masks, without rendering or changing the source data.
    root = tmp_path / "toolkit"
    root.mkdir()
    monkeypatch.setattr(workflow, "ROOT", root)
    output = root / "runs/automatic/prepared"
    report = workflow.prepare_dataset(photo_root / "virtual_track/datasets/jetank_photo_v2_80", output, spec)
    pointer = json.loads((root / "data/latest_collection.json").read_text())
    assert not Path(pointer["manifest"]).is_absolute()
    assert (root / pointer["manifest"]).resolve() == output / "dataset.jsonl"
    assert (root / pointer["gallery"]).is_file()
    assert report["source_frames"] == 80 and report["audit"]["rows"] == 32
    assert report["training_allowed"] is False and pointer["training_allowed"] is False
