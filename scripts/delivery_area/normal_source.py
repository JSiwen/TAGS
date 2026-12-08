"""Depth-derived target-normal ablation, reusing the completed Delivery Area protocol."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path('/autodl-fs/data/tags_architecture_ablation_20261112')
OLD = ROOT / 'audit/delivery_area_projection_v2_confirm_20261128'
OUT = ROOT / 'audit/delivery_area_normal_source_20261201'
TARGET = OUT / 'target_normals'
os.environ.update(ROOT=str(ROOT), FOLLOW=str(ROOT / 'audit/followup_20261116'))
spec = importlib.util.spec_from_file_location('delivery_protocol', str(Path(__file__).with_name('pipeline.py')))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
original_gate = p.gate


def models(seeds):
    return [OUT / 'garden' / ('tags_depth_fromprior_seed%d' % s) for s in seeds]


def commands(seeds):
    for seed, model in zip(seeds, models(seeds)):
        ref = OLD / 'garden' / ('tags_depth_dsine_w1_seed%d' % seed)
        manifest = p.load(ref / 'experiment_manifest.json')
        assert manifest['status'] == 'trained'
        command = list(manifest['command'])
        for flag, value in [('-m', model), ('--normal_maps_dir', TARGET)]:
            command[command.index(flag) + 1] = str(value)
        yield model, ref, command


def gate():
    current_output = p.OUT
    try:
        p.OUT = OLD
        original_gate()
    finally:
        p.OUT = current_output
    p.verify_files(p.load(OUT / 'frozen.json')['files'])


def generate():
    original_gate()
    generate_targets(p, TARGET)


def generate_targets(p, target):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    sys.path.insert(0, str(p.CODE))
    from utils.normal_utils import camera_z_to_normals
    if (target / 'manifest.json').exists():
        p.verify_files(p.load(target / 'manifest.json')['files'])
        return
    assert not target.exists(), 'Partial target output exists; inspect it before retry.'
    target.mkdir(parents=True)
    cams, images, _ = p.model()
    params = p.load(p.DEPTH / 'depth_params_corrected.json')
    files = [p.DEPTH / 'depth_params_corrected.json', p.CODE / 'utils/normal_utils.py']
    rows = []
    # Numerical sign/calibration check for a fronto-parallel plane.
    test, mask = camera_z_to_normals(torch.ones(1, 9, 9) * 2,
                                   torch.tensor([[10., 0, 4], [0, 10, 4], [0, 0, 1.]]))
    assert torch.allclose(test[:, 4, 4], torch.tensor([0., 0., 1.]), atol=1e-5)
    for im in sorted(images.values(), key=lambda x: x.name):
        src = p.DEPTH / 'scalar' / (Path(im.name).stem + '.png')
        a = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        assert a is not None and a.dtype == np.uint16
        width, height = Image.open(str(p.SCENE / 'images_4' / im.name)).size
        assert a.shape == (height, width)
        param = params[Path(im.name).stem]
        raw = torch.from_numpy(a.astype(np.float32) / 65535)
        inverse = raw * param['scale'] + param['offset']
        # A positive offset must not promote zero-filled DA-V2 pixels into
        # depth-derived normal targets.
        valid = torch.isfinite(raw) & (raw > 0) & torch.isfinite(inverse) & (inverse > 1e-6)
        z = torch.where(valid, inverse.clamp_min(1e-6).reciprocal(), torch.zeros_like(inverse))
        cam = cams[im.camera_id]
        fx, fy, cx, cy = cam.params
        k = torch.tensor([[fx*width/cam.width, 0, cx*width/cam.width-.5],
                          [0, fy*height/cam.height, cy*height/cam.height-.5], [0, 0, 1]], dtype=torch.float32)
        normal, mask = camera_z_to_normals(z, k, valid.float())
        normal = torch.where(mask.bool(), normal, torch.zeros_like(normal))
        dest = target / (Path(im.name).stem + '.npy')
        np.save(str(dest), normal.permute(1, 2, 0).numpy())
        rows.append(dict(image=im.name, coverage=float(mask.mean())))
        files.extend([src, dest])
    p.save(target / 'manifest.json', dict(rows=rows, files=p.files_hashes(files),
           source='SfM-calibrated DA-V2 inverse depth -> camera Z -> K backprojection normals',
           invalid='zero vector, handled by existing external-normal loader', scan_used=False))


def freeze():
    original_gate()
    targets = p.load(TARGET / 'manifest.json')
    p.verify_files(targets['files'])
    paths = [Path(__file__).resolve(), Path(__file__).with_name('pipeline.py').resolve(), TARGET / 'manifest.json']
    paths += [ref / 'experiment_manifest.json' for _, ref, _ in commands([0, 1, 2])]
    paths += [p.FOLLOW / 'a800_followup.py', p.FOLLOW / 'evaluate_normals.py']
    frozen = dict(files=dict(targets['files'], **p.files_hashes(paths)),
                  commands=[cmd for _, _, cmd in commands([0, 1, 2])],
                  note='Exploratory normal-source ablation after Delivery Area confirmation.')
    if (OUT / 'frozen.json').exists():
        assert p.load(OUT / 'frozen.json') == frozen
    else:
        p.save(OUT / 'frozen.json', frozen)
    snapshot = OUT / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for source in paths:
        if source.suffix == '.py':
            destination = snapshot / source.name
            if destination.exists():
                assert destination.read_bytes() == source.read_bytes()
            else:
                destination.write_bytes(source.read_bytes())
    for cmd in frozen['commands']:
        print(' '.join(__import__('shlex').quote(x) for x in cmd))


def diagnostics(include_new):
    if include_new:
        gate()
    else:
        original_gate()
    dest = OUT / ('diagnostics_all' if include_new else 'diagnostics_existing')
    assert not dest.exists(), 'Preserve existing diagnostic output.'
    dest.mkdir(parents=True)
    names = [OLD / 'garden' / ('%s_seed%d' % (g, s)) for s in range(3)
             for g in ['tags_depth_only', 'tags_depth_dsine_w1']]
    if include_new:
        names += models([0, 1, 2])
    p.save(dest / 'models.json', list(map(str, names)))
    source = (p.FOLLOW / 'evaluate_normals.py').read_text()
    condition = 'if args.diagnostic_dir and view_index in (0, 5, 10, 15, 20, len(views)-1):'
    assert source.count(condition) == 1, 'Evaluator changed; inspect diagnostics interface.'
    source = source.replace(condition, 'if args.diagnostic_dir:')
    script = dest / 'evaluate_normals_all_views.py'
    script.write_text(source)
    p.run([p.PY, script, '--code', p.CODE, '--models', dest / 'models.json', '--iteration', '30000',
           '--output', dest / 'normal_angles.json', '--diagnostic-dir', dest / 'arrays'], dest / 'evaluate.log')


def summarize():
    gate()
    rows = []
    for seed in range(3):
        for group, model in [('depth', OLD / 'garden' / ('tags_depth_only_seed%d' % seed)),
                             ('dsine', OLD / 'garden' / ('tags_depth_dsine_w1_seed%d' % seed)),
                             ('fromprior', models([seed])[0])]:
            base = OLD if group != 'fromprior' else OUT
            metric = p.load(model / 'followup_eval_30000/complete.json')
            text = (base / 'geometry' / model.name / 'scan.log').read_text()
            values = {label:100*float(__import__('re').search('^'+label+': (.*)$', text, __import__('re').M)[1].split()[1])
                      for label in ['Accuracies', 'Completenesses', 'F1-scores']}
            rows.append(dict(group=group, seed=seed, **metric['rgb'], **values,
                        minutes=p.load(model / 'experiment_manifest.json')['wall_seconds']/60))
    keys = ['PSNR', 'SSIM', 'LPIPS', 'Accuracies', 'Completenesses', 'F1-scores', 'minutes']
    groups = {g:{k:dict(mean=statistics.mean(r[k] for r in rows if r['group']==g),
                       sd=statistics.stdev(r[k] for r in rows if r['group']==g)) for k in keys}
              for g in ['depth', 'dsine', 'fromprior']}
    p.save(OUT / 'comparison.json', dict(rows=rows, groups=groups))
    print(json.dumps(groups, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['generate', 'freeze', 'train', 'evaluate', 'geometry', 'diagnostics-existing', 'diagnostics', 'summarize'])
    parser.add_argument('--seeds', nargs='+', type=int, choices=[0, 1, 2], default=[0, 1, 2])
    args = parser.parse_args()
    if args.stage in ['generate', 'freeze', 'diagnostics-existing', 'diagnostics', 'summarize']:
        return {'generate':generate, 'freeze':freeze, 'diagnostics-existing':lambda:diagnostics(False),
                'diagnostics':lambda:diagnostics(True), 'summarize':summarize}[args.stage]()
    gate()
    if args.stage == 'train':
        module = p.launcher()
        module['train'].__globals__['make_plan'] = lambda unused: list(commands(args.seeds))
        module['train'](argparse.Namespace(execute=True, late_normal=False, batch='garden'))
    elif args.stage == 'evaluate':
        p.launcher()['evaluate'](argparse.Namespace(scene='garden', step=30000, models=list(map(str, models(args.seeds)))))
    else:
        p.OUT, p.models, p.gate = OUT, models, gate
        p.run(['cp', OLD / 'surface_config.json', OUT / 'surface_config.json'])
        p.geometry(args.seeds)


if __name__ == '__main__':
    main()
