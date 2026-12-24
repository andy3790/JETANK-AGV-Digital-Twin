"""Reproducible pixel-road training and non-deployable merged-pipeline check.

The road head trains normally. Collision and joint stages use one batch only
because the supplied pilot lacks clear examples; they do not establish driving
quality. No hardware is imported or accessed.
"""
import argparse
from pathlib import Path

import torch

from jetank_ml.artifacts import compare_packs, export_onnx, merge_heads, reference_pack, run_onnx
from jetank_ml.common import ROOT, digest, file_hash, pixel_waypoints, require_new, write_json
from jetank_ml.data import dataset_contract
from jetank_ml.learning import evaluate, train
from jetank_ml.model import init_backbone
from jetank_ml.notebook import resolve_manifest
from jetank_ml.workflow import readiness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='latest')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    torch.set_num_threads(4)
    manifest = resolve_manifest(args.manifest)
    spec = dataset_contract(manifest)
    if not pixel_waypoints(spec):
        raise ValueError('Prepare a pixel v3 dataset first')
    root = args.output.resolve()
    require_new(root)
    root.mkdir(parents=True)
    report = {'scope': 'synthetic_road_training_and_pipeline_smoke_only', 'deployment_ready': False,
              'manifest': str(manifest), 'manifest_sha256': file_hash(manifest),
              'contract_hash': digest(spec), 'readiness': readiness(manifest, spec)}
    backbone = ROOT / 'artifacts' / ('backbone_' + digest(spec)[:16] + '.pt')
    if not backbone.exists():
        init_backbone(backbone, spec)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    report.update(device=device, backbone=str(backbone), backbone_sha256=file_hash(backbone))
    report['road'] = train('road', backbone, manifest, spec, root / 'road', epochs=args.epochs,
                           batch_size=8, device=device, seed=20261116)
    road = report['road']['candidate'] or report['road']['last']
    report['road_selection'] = 'validation_candidate' if report['road']['candidate'] else 'last_for_evaluation_only'
    report['road_evaluation'] = {}
    for split in ('val', 'test'):
        report['road_evaluation'][split] = {
            'before': evaluate(backbone, manifest, spec, split, device, root / ('before_' + split + '.json')),
            'after': evaluate(road, manifest, spec, split, device, root / ('road_' + split + '.json'), root / ('predictions_' + split + '.jsonl'))}
    report['collision_smoke'] = train('collision', backbone, manifest, spec, root / 'collision_smoke',
                                      epochs=1, batch_size=8, device=device, seed=20261116, max_batches=1)
    merged = root / 'merged_smoke.pt'
    report['merge'] = merge_heads(backbone, report['collision_smoke']['last'], road, merged, spec, manifest)
    report['joint_smoke'] = train('joint', merged, manifest, spec, root / 'joint_smoke',
                                  epochs=1, batch_size=8, device=device, seed=20261116, max_batches=1)
    export = root / 'export'
    onnx, reference, candidate = export / 'jetank.onnx', export / 'reference.npz', export / 'onnx_outputs.npz'
    report['export'] = export_onnx(merged, onnx, spec)
    reference_pack(merged, manifest, reference, spec)
    run_onnx(onnx, reference, candidate)
    report['onnx_image_parity'] = compare_packs(reference, candidate, spec, manifest, logit_atol=1e-4, coordinate_atol=.001)
    report['onnx'] = str(onnx)
    report['onnx_sha256'] = file_hash(onnx)
    report['passed'] = report['merge']['passed'] and report['export']['passed'] and report['onnx_image_parity']['passed']
    write_json(root / 'verification.json', report)
    print('PIXEL_PIPELINE passed={} report={}'.format(report['passed'], root / 'verification.json'), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
