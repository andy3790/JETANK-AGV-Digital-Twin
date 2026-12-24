"""Generate a self-contained local HTML annotator; no server/account/upload."""
import base64
import json
from pathlib import Path

from .common import ROOT, digest, read_jsonl, require_new, resolve_image
from .data import metadata


def annotation_page(manifest, output, spec):
    require_new(output)
    metadata(manifest, spec)
    rows = read_jsonl(manifest)
    frames = []
    for row in rows:
        path = resolve_image(manifest, row)
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        frames.append({"row": row, "image": "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()})
    payload = json.dumps({"contract_hash": digest(spec), "contract": spec, "frames": frames}, ensure_ascii=False).replace("<", "\\u003c")
    html = (ROOT / "templates" / "annotator.html").read_text(encoding="utf-8").replace("__JETANK_DATA__", payload)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(html, encoding="utf-8")
    return {"images": len(frames), "page": str(Path(output).resolve()), "export": "Only edited rows are exported; apply with apply-annotations"}
