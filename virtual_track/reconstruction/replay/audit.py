"""Diagnostics from the original order and a single pass over the PNGs."""

import json
from collections import Counter
from itertools import pairwise

from ._images import Images, image_name
from ._session import IMAGE_KINDS, Session


def _order(rows, field, *, sequence=False):
    values = [r[field] for r in rows if r[field] is not None]
    if sequence:
        values = [v for v in values if type(v) is int]
    unique = set(values)
    bounds = [min(values), max(values)] if values else None
    result = dict(range=bounds, absent=len(rows) - len(values),
                  backwards=sum(a > b for a, b in pairwise(values)),
                  duplicates=len(values) - len(unique))
    if sequence:
        result["gaps"] = bounds[1] - bounds[0] + 1 - len(unique) if bounds else 0
    return result


def _backwards(rows, field):
    return Counter(
        f"{a['kind']}->{b['kind']}" for a, b in pairwise(rows)
        if a[field] is not None and b[field] is not None and a[field] > b[field])


def _images(session, rows):
    invalid = Counter()
    samples = Counter()
    ids = {r["frame_id"] for r in rows if r["frame_id"] is not None}
    expected = {image_name(uid) for uid in ids}
    with Images(session) as images:
        for row in rows:
            frame = images.frame(row)
            if not frame["valid"]:
                invalid[frame["reason"]] += 1
            if frame["bgr"] is None or row["kind"] != "frame":
                continue
            sample = row["raw"].get("sampled_image")
            rgb = sample.get("mean_rgb") if isinstance(sample, dict) else None
            if rgb is None:
                samples["missing"] += 1
            else:
                # The recorder sampled the unannotated RGB grid from pixel (0, 0).
                actual = frame["bgr"][::8, ::8, ::-1].mean(axis=(0, 1)).tolist()
                samples["match" if actual == rgb else "mismatch"] += 1
        manifest = images.manifest
        return dict(
            archive_error=images.error, manifest_error=images.manifest_error,
            capture_all=(manifest or {}).get("capture_all"), window_s=(manifest or {}).get("window_s"),
            manifest_events=(manifest or {}).get("events"),
            dropped_frame_ranges=(manifest or {}).get("dropped_frame_ranges"),
            png=sum(images.names.values()), duplicate_png=sum(images.names.values()) - len(images.names),
            orphan_png=len(images.names.keys() - expected),
            missing_png=len(expected - images.names.keys()),
            manifest_frames=len(manifest["frames"]) if manifest is not None else None,
            manifest_missing_ids=len(ids - images.metadata.keys()) if manifest is not None else None,
            manifest_extra_ids=len(images.metadata.keys() - ids),
            manifest_duplicate_ids=len(images.duplicates),
            valid=len(rows) - sum(invalid.values()), invalid=invalid, sampled_rgb=samples,
        )


def audit(session_key, *, root=None):
    """Return a JSON-compatible report. No expected session totals are imposed."""
    session = Session(session_key, root=root)
    rows = session.records
    frames = [r for r in rows if r["kind"] == "frame"]
    motors = [r for r in rows if r["kind"] == "motor"]
    events = [r for r in rows if r["kind"] == "event"]
    pictures = [r for r in rows if r["kind"] in IMAGE_KINDS]
    picture_ids = sorted({r["frame_id"] for r in pictures if r["frame_id"] is not None})
    all_frames = _order(pictures, "frame_id", sequence=True)
    all_frames["gap_ranges"] = [[a + 1, b - 1] for a, b in pairwise(picture_ids) if b > a + 1]
    end = next((r["raw"] for r in reversed(rows) if r["kind"] == "end"), {})
    ids = {r["frame_id"] for r in frames}
    missing = Counter(f"{r['kind']}.{field}" for r in rows for field in r["missing_fields"])
    missing_landmark = Counter()
    for frame in frames:
        if "track_observation.landmark" in frame["missing_fields"]:
            obs = frame["raw"].get("track_observation")
            cause = obs.get("reason", "key_absent") if isinstance(obs, dict) else "no_observation"
            missing_landmark[cause] += 1
    return dict(
        session_key=session.key, version=session.entry.get("version"),
        counts=Counter(r["kind"] for r in rows),
        source_mono_backwards=_backwards(rows, "mono_s"),
        source_timeline_backwards=_backwards(rows, "timeline_s"),
        frame_id=_order(frames, "frame_id", sequence=True),
        all_frame_id=all_frames,
        capture_mono_s=_order(frames, "capture_mono_s"),
        motor_seq=_order(motors, "seq", sequence=True),
        motor_mono_s=_order(motors, "mono_s"),
        event_mono_s_logged=_order(events, "mono_s"),
        duplicate_events=len(events) - len({json.dumps(r["raw"], sort_keys=True) for r in events}),
        missing_fields=missing, missing_landmark=missing_landmark,
        empty_path=sum(r["path_px"] == [] for r in frames),
        motor_reports=Counter(f"{r['action']}/{r['reason']}" for r in motors),
        motor_unknown_frame=sum(r["frame_id"] is not None and r["frame_id"] not in ids for r in motors),
        pipe_dropped_max=max((r["raw"].get("pipe_dropped") or 0 for r in motors), default=None),
        queue_dropped=end.get("queue_dropped"), clips=end.get("clips"),
        images=_images(session, pictures),
    )
