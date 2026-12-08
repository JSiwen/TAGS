"""Measure Delivery Area training cost and run the frozen Electro validation."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

import normal_source as delivery
import pipeline as p


AUDIT = p.ROOT / 'audit'
WORK = AUDIT / 'geometry_efficiency_20261205'
CONFIRM = WORK / 'electro'
DEV = WORK / 'delivery_speed'
RECON_GROUPS = ('3dgs', 'tags_depth_only', 'tags_depth_fromprior')
GROUPS = RECON_GROUPS + ('tags_depth_dsine_w1',)
DEV_GROUPS = ('replay', 'less_logging', 'less_densify', 'tv_off')
SCAN_LABELS = ('Accuracies', 'Completenesses', 'F1-scores')
STEPS = (28500, 30000)
EVALUATOR = AUDIT / ('paper_review_20261117T112522Z/geometry_trial_playground/tools/'
                     'multi-view-evaluation/build/ETH3DMultiViewEvaluation')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def freeze_file(path, value):
    if path.exists():
        require(p.load(path) == value, 'Frozen record differs: ' + str(path))
    else:
        p.save(path, value)


def ply_at(model, step=30000):
    return model / 'point_cloud' / ('iteration_%d' % step) / 'point_cloud.ply'


def select_scene(scene):
    if scene == 'electro':
        p.DATA = Path('/autodl-fs/data/eth3d_electro')
        p.RAW = p.DATA / 'raw/electro'
        p.SCENE = p.DATA / 'tags_electro'
        p.DEPTH = p.DATA / 'electro_mono_prior'
        p.OUT, p.EXPECTED_IMAGES = CONFIRM, 45
        # Keep corrected depth-derived normals separate from any pre-fix output.
        return CONFIRM / 'target_normals_rawvalid_20261208'
    p.OUT = DEV
    return delivery.TARGET


def completed_source(group, seed):
    root = delivery.OUT if group == 'tags_depth_fromprior' else delivery.OLD
    model = root / 'garden' / ('%s_seed%d' % (group, seed))
    manifest = p.load(model / 'experiment_manifest.json')
    require(manifest['status'] == 'trained' and manifest['exit_code'] == 0, str(model))
    return model, manifest.get('executed_command', manifest['command'])


def replace(command, flag, value):
    command[command.index(flag) + 1] = str(value)


def make_command(scene, group, seed, target, interval):
    source_group = group if scene == 'electro' else 'tags_depth_fromprior'
    reference, source_command = completed_source(source_group, seed)
    model = p.OUT / 'garden' / ('%s_seed%d' % (group, seed))
    # Preserve the optimizer, loss schedule, internal validation and stop/save rules.
    command = list(source_command)
    replace(command, '-m', model)
    replace(command, '-s', p.SCENE)
    if '--depths' in command:
        replace(command, '--depths', p.DEPTH / 'scalar')
        replace(command, '--depth_params_path', p.DEPTH / 'depth_params_corrected.json')
    if '--normal_maps_dir' in command:
        normals = p.SCENE / 'normals_dsine' if group == 'tags_depth_dsine_w1' else target
        replace(command, '--normal_maps_dir', normals)
    if '--live_loss_log_interval' in command:
        replace(command, '--live_loss_log_interval', interval if scene == 'electro' else 100 if group == 'less_logging' else 1)
    if group == 'tv_off':
        replace(command, '--normal_prior_tv_weight', 0)
    env = {'TAGGS_CPU_KNN_INIT': '1', 'TAGGS_DENSIFY_INTERVAL_MULT_FULLRES': '1',
           'TAGGS_DENSIFY_INTERVAL_POINT_THRESHOLD': '0'}
    if group == 'less_densify':
        env.update(TAGGS_DENSIFY_INTERVAL_MULT_FULLRES='2', TAGGS_DENSIFY_INTERVAL_POINT_THRESHOLD='2000000')
    return dict(model=str(model), reference=str(reference), command=command, env=env, group=group, seed=seed)


def check_log_flag():
    # Only the current engine's assignment and snapshot guard may read this flag.
    # Require a manual source re-audit if the frozen checkout uses it elsewhere.
    uses = []
    for path in [p.CODE / 'train_optimized.py'] + sorted((p.CODE / 'experiments').glob('*.py')):
        source = path.read_text(encoding='utf-8')
        for line in source.splitlines():
            if 'live_loss_log_interval' in line:
                uses.append((path.name, line.strip()))
    valid = {'config.py': ('live_loss_log_interval: int', 'live_loss_log_interval=args.live_loss_log_interval'),
             'training_engine.py': ('self.live_loss_log_interval = max(', 'f"[LiveLog] Enabled:',
                                    'if iteration % self.live_loss_log_interval != 0:')}
    require(uses and all(any(line.startswith(start) for start in valid.get(name, ())) for name, line in uses)
            and any(line.startswith('if iteration %') for _, line in uses),
            'Live logging flag needs a fresh source audit: ' + repr(uses))
    return uses


def engine_supports_densify_interval():
    path = p.CODE / 'experiments/training_engine.py'
    source = path.read_text(encoding='utf-8')
    require(all(key in source for key in ('TAGGS_DENSIFY_INTERVAL_MULT_FULLRES',
                                        'TAGGS_DENSIFY_INTERVAL_POINT_THRESHOLD', 'densify_interval *= fullres_densify_mult')),
            'Full resolution interval control is absent in the verified remote engine.')


def freeze(scene, target, interval):
    identity = p.identity()
    if scene == 'electro' and interval == 100:
        check_log_flag()
    if scene == 'electro':
        audit = p.load(p.OUT / 'audit/input_audit.json')
        require(audit['passed'] and (audit['train'], audit['test']) == (39, 6), 'Electro input audit failed')
        require(p.load(p.OUT / 'audit/delivery_area_projection.json')['passed'], 'Electro projection audit failed')
        groups = GROUPS
        inputs = dict(audit['files'], **p.load(target / 'manifest.json')['files'])
    else:
        require(interval == 1, 'Delivery speed experiments freeze their logging interval per group')
        delivery.gate()
        groups = DEV_GROUPS
        inputs = dict(p.load(delivery.OUT / 'frozen.json')['files'])
    rows = [make_command(scene, group, seed, target, interval) for seed in range(3) for group in groups]
    config = p.load(delivery.OLD / 'surface_config.json')
    config.update(source_path=str(p.SCENE), max_views=p.EXPECTED_IMAGES, output=str(p.OUT / 'geometry'))
    surface_config = p.OUT / 'surface_config.json'
    freeze_file(surface_config, config)
    sources = [Path(__file__).resolve(), Path(__file__).with_suffix('.sh'), Path(p.__file__), Path(delivery.__file__), surface_config,
               EVALUATOR, p.CODE / 'scripts/geometry_debug.py', p.CODE / 'render.py', p.CODE / 'metrics.py',
               p.CODE / 'scripts/evaluate_depth_per_view.py', p.CODE / 'experiments/training_engine.py',
               *[Path(row['reference']) / 'experiment_manifest.json' for row in rows]]
    if scene == 'electro':
        sources += [p.OUT / 'audit/input_audit.json', p.OUT / 'audit/delivery_area_projection.json', target / 'manifest.json']
    for subdir in ('dslr_scan_eval', 'occlusion'):
        sources += [file for file in (p.RAW / subdir).rglob('*') if file.is_file()]
    require((p.RAW / 'dslr_scan_eval/scan_alignment.mlp').is_file(), 'Scan alignment missing')
    inputs.update(p.files_hashes(sources))
    p.verify_files(inputs)
    freeze_file(p.OUT / 'frozen.json', dict(scene=scene, primary='scan F1 at 2 cm', log_interval=interval,
                projection=identity, commands=rows, files=inputs))
    print(p.OUT / 'frozen.json')


def gate():
    record = p.load(p.OUT / 'frozen.json')
    require(p.identity() == record['projection'], 'Projection identity changed')
    p.verify_files(record['files'])
    return record


def plan_rows(args, record):
    groups = args.groups or (RECON_GROUPS if args.scene == 'electro' else ('replay', 'less_logging'))
    valid = GROUPS if args.scene == 'electro' else DEV_GROUPS
    require(set(groups) <= set(valid), 'Valid groups: ' + ', '.join(valid))
    return [row for row in record['commands'] if row['seed'] in args.seeds and row['group'] in groups]


def assert_finished(row):
    model = Path(row['model'])
    run = p.load(model / 'experiment_manifest.json')
    require(run['status'] == 'trained' and run['exit_code'] == 0 and run['planned'] == row,
            'Run is incomplete or differs from the frozen command: ' + str(model))
    require(all(ply_at(model, step).stat().st_size > 0 for step in STEPS), 'Incomplete point clouds: ' + str(model))
    return run


def train(rows):
    for row in rows:
        model = Path(row['model'])
        if model.exists():
            assert_finished(row)
            print('SKIP', model)
            continue
        if row['group'] == 'less_logging':
            check_log_flag()
        if row['group'] == 'less_densify':
            engine_supports_densify_interval()
        require(shutil.disk_usage(p.OUT).free >= 8 * 2**30, 'Need 8 GiB free to start this run; check your quota too.')
        command = row['command']
        repo = Path(command[1]).parent
        model.mkdir(parents=True)
        git = ['git', '-C', str(repo)]
        (model / 'training_code.patch').write_bytes(subprocess.check_output(git + ['diff', 'HEAD']))
        device = os.environ['CUDA_VISIBLE_DEVICES']
        record = dict(status='running', planned=row, commit=subprocess.check_output(git + ['rev-parse', 'HEAD']).decode().strip(),
                      gpu=subprocess.check_output(['nvidia-smi', '-i', device, '--query-gpu=name,uuid,driver_version,power.limit', '--format=csv']).decode())
        marker = model / 'experiment_manifest.json'
        p.save(marker, record)
        env = dict(os.environ, **row['env'])
        monitor = ['nvidia-smi', '-i', device, '--query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm,power.draw',
                   '--format=csv', '-l', '2']
        with (model / 'gpu.csv').open('w') as gpu_log, (model / 'train.log').open('w') as log:
            with subprocess.Popen(monitor, stdout=gpu_log) as process:
                start = time.monotonic()
                try:
                    code = subprocess.call(command, cwd=str(repo), stdout=log, stderr=subprocess.STDOUT, env=env)
                finally:
                    wall_seconds = time.monotonic() - start
                    process.terminate()
        ok = code == 0 and all(ply_at(model, step).is_file() and ply_at(model, step).stat().st_size > 0 for step in STEPS)
        record.update(status='trained' if ok else 'failed', exit_code=code, wall_seconds=wall_seconds)
        p.save(marker, record)
        require(ok, 'Training failed, inspect ' + str(model / 'train.log'))


def evaluate(rows):
    from plyfile import PlyData

    names = p.load(p.SCENE / 'preparation.json')['test']
    for row in rows:
        assert_finished(row)
        model = Path(row['model'])
        folder = model / 'followup_eval_30000'
        marker = folder / 'complete.json'
        if marker.exists():
            p.verify_files(p.load(marker)['files'])
            continue
        folder.mkdir()
        link = folder / 'point_cloud'
        link.symlink_to(model / 'point_cloud', target_is_directory=True)
        shutil.copyfile(str(model / 'cfg_args'), str(folder / 'cfg_args'))
        common = ['-m', folder, '-s', p.SCENE, '--images', 'images_4', '--depths', p.DEPTH / 'scalar',
                  '--depth_input_encoding', 'monocular_inverse', '--depth_params_path', p.DEPTH / 'depth_params_corrected.json',
                  '--normal_maps_dir', '', '--resolution', '1', '--eval', '--llffhold', '8', '--iteration', '30000']
        start = time.monotonic()
        p.run([p.PY, p.CODE / 'render.py', *common, '--skip_train'], folder / 'render.log', cwd=str(p.CODE))
        p.run([p.PY, p.CODE / 'metrics.py', '-m', folder, '--split', 'test'], folder / 'rgb.log', cwd=str(p.CODE))
        p.run([p.PY, p.CODE / 'scripts/evaluate_depth_per_view.py', *common, '--split', 'test'],
              folder / 'depth.log', cwd=str(p.CODE))
        rgb = p.load(folder / 'results.json')['ours_30000']
        per_view = p.load(folder / 'per_view.json')['ours_30000']
        mapping = {'%05d.png' % i: name for i, name in enumerate(names)}
        require(all(set(per_view[key]) == set(mapping) for key in rgb), 'RGB view inventory mismatch')
        depth = p.load(folder / 'depth_per_view.json')
        depth_names = [view['image_name'] for view in depth['views']]
        require(bool(depth_names) and len(set(depth_names)) == len(depth_names) and set(depth_names) <= set(names)
                and depth['iteration'] == 30000, 'Unexpected depth-prior view inventory')
        p.save(folder / 'camera_index.json', mapping)
        points = PlyData.read(str(ply_at(model)), mmap=True)['vertex'].count
        evidence = [folder / name for name in ('results.json', 'per_view.json', 'depth_per_view.json', 'camera_index.json')]
        p.save(marker, dict(rgb=rgb, views=len(names), depth_views=depth_names, depth=depth['summary'], points=points,
               bytes=ply_at(model).stat().st_size, seconds=time.monotonic() - start,
               files=p.files_hashes([ply_at(model)] + evidence)))


def scan_values(path):
    values = {}
    for label in (*SCAN_LABELS, 'Tolerances'):
        match = re.findall('^' + label + r':\s*(.+)$', path.read_text(), re.MULTILINE)
        require(len(match) == 1, 'Missing or repeated ' + label + ' in ' + str(path))
        values[label] = list(map(float, match[0].split()))
    require(values.pop('Tolerances') == [.01, .02, .05, .1, .2, .5], 'Unexpected tolerances')
    require(all(len(v) == 6 and all(0 <= x <= 1 for x in v) for v in values.values()), 'Invalid scan scores')
    return {key: [100*x for x in scores] for key, scores in values.items()}


def geometry(rows):
    p.gate = gate
    for row in rows:
        assert_finished(row)
    p.models = lambda _: [Path(row['model']) for row in rows]
    p.geometry([])


def summarize(rows):
    results = []
    for row in rows:
        model = Path(row['model'])
        run = assert_finished(row)
        rgb = p.load(model / 'followup_eval_30000/complete.json')
        p.verify_files(rgb['files'])
        scan_path = p.OUT / 'geometry' / model.name / 'scan.log'
        p.verify_files(p.load(scan_path.with_name('complete.json'))['files'])
        scores = scan_values(scan_path)
        results.append(dict(group=row['group'], seed=row['seed'], minutes=run['wall_seconds']/60,
                            gpu=run['gpu'],
                            points=rgb['points'], ply_bytes=rgb['bytes'], evaluation_seconds=rgb['seconds'],
                            **rgb['rgb'], **{key: values[1] for key, values in scores.items()}, scan_thresholds=scores))
    # The previously completed controls can support the TV quality comparison.
    # Their historical wall-clock belongs only to the original experiment.
    if any(row['group'] == 'tv_off' for row in rows):
        for seed in sorted({row['seed'] for row in rows if row['group'] == 'tv_off'}):
            for group in ('tags_depth_only', 'tags_depth_fromprior'):
                model, _ = completed_source(group, seed)
                base = delivery.OUT if group == 'tags_depth_fromprior' else delivery.OLD
                path = base / 'geometry' / model.name / 'scan.log'
                p.verify_files(p.load(path.with_name('complete.json'))['files'])
                scores = scan_values(path)
                rgb = p.load(model / 'followup_eval_30000/complete.json')
                results.append(dict(group=group, seed=seed, points=rgb['points'], ply_bytes=rgb['bytes'], source='historical',
                                    **rgb['rgb'], **{key: values[1] for key, values in scores.items()}, scan_thresholds=scores))
    by_group = {group: {r['seed']: r for r in results if r['group'] == group} for group in {r['group'] for r in results}}
    metrics = ['minutes', 'points', 'PSNR', 'SSIM', 'LPIPS', *SCAN_LABELS]
    names = [('tags_depth_fromprior', base) for base in GROUPS if base != 'tags_depth_fromprior']
    names += [(group, 'replay') for group in ('less_logging', 'less_densify')]
    names += [('tv_off', base) for base in ('tags_depth_fromprior', 'tags_depth_only')]
    paired = {}
    for cand, base in names:
        if cand not in by_group or base not in by_group:
            continue
        seeds = sorted(set(by_group[cand]) & set(by_group[base]))
        if not seeds:
            continue
        pair = {}
        for metric in metrics:
            if not all(metric in by_group[name][seed] for seed in seeds for name in (cand, base)):
                continue
            deltas = [by_group[cand][seed][metric] - by_group[base][seed][metric] for seed in seeds]
            pair[metric] = dict(deltas=deltas, mean=statistics.mean(deltas), sd=statistics.stdev(deltas) if len(deltas)>1 else None)
        paired[cand + '_minus_' + base] = dict(seeds=seeds, metrics=pair)
        if base == 'replay':
            paired[cand + '_minus_' + base]['timing'] = [
                dict(seed=seed, same_gpu_driver_and_power_limit=by_group[cand][seed]['gpu'] == by_group[base][seed]['gpu'],
                     wall_reduction_percent=100*(1-by_group[cand][seed]['minutes']/by_group[base][seed]['minutes']))
                for seed in seeds]
    destination = p.OUT / ('summary_' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_%d.json' % os.getpid())
    p.save(destination, dict(rows=results, paired=paired))
    print(destination)


def timing():
    rows = []
    for seed in range(3):
        model, _ = completed_source('tags_depth_fromprior', seed)
        progress = (model / 'train.log').read_text(errors='replace')
        seconds = {}
        for step, timestamp in re.findall(r'(?<!\d)(\d+)/30000\s+\[([0-9:]+)<', progress):
            seconds.setdefault(int(step), sum(int(value)*60**i for i, value in enumerate(reversed(timestamp.split(':')))))
        checkpoints = [0, 2320, 7760, 18000, 24000, 28000, 30000]
        require(all(step in seconds for step in checkpoints[1:]), 'Missing tqdm timestamps: ' + str(model))
        seconds[0] = 0
        rows.append(dict(seed=seed, phase_seconds={'%d-%d' % (a, b): seconds[b]-seconds[a]
                         for a, b in zip(checkpoints, checkpoints[1:])},
                         process_seconds=p.load(model / 'experiment_manifest.json')['wall_seconds']))
    output = WORK / ('delivery_timing_' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_%d.json' % os.getpid())
    p.save(output, {'method': 'Elapsed progress timestamps; includes any internal reporting between milestones.', 'rows': rows})
    print(json.dumps(rows, indent=2))
    print(output)


def diagnostics(scan_maps):
    delivery.gate()
    saved = delivery.OUT / 'diagnostics_all'
    require((saved / 'normal_angles.json').exists(), 'Run the existing tagsdan diagnostics first if this directory is absent.')
    models = [Path(path) for path in p.load(saved / 'models.json')]
    require(len(models) == 9, 'Expected nine diagnostic models')
    arrays = saved / 'arrays'
    if not all(len(list((arrays / model.name).glob('*.npz'))) == 6 for model in models):
        dest = WORK / ('diagnostics_' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_%d' % os.getpid())
        dest.mkdir(parents=True)
        p.run([p.PY, saved / 'evaluate_normals_all_views.py', '--code', p.CODE, '--models', saved / 'models.json',
               '--iteration', '30000', '--output', dest / 'normal_angles.json', '--diagnostic-dir', dest / 'arrays'],
              dest / 'evaluate.log')
        arrays = dest / 'arrays'
        require(all(len(list((arrays / model.name).glob('*.npz'))) == 6 for model in models), 'Incomplete diagnostic export')
    print('RGB/GT/error, depth, predicted and DSINE normals, angle, mask:', arrays, flush=True)
    print('Depth-derived targets:', delivery.TARGET, flush=True)
    if scan_maps:
        for model in models:
            base = delivery.OUT if model.name.startswith('tags_depth_fromprior') else delivery.OLD
            marker = p.load(base / 'geometry' / model.name / 'complete.json')
            inputs = marker['files']
            p.verify_files(inputs)
            surface, = [path for path in inputs if path.endswith('/surface_samples.ply')]
            for threshold in ('0.02', '0.05', '0.1', '0.2') if model.name.endswith('seed2') else ('0.02',):
                dest = WORK / 'delivery_scan_maps' / model.name / threshold
                if (dest / 'complete.json').exists():
                    p.verify_files(p.load(dest / 'complete.json')['files'])
                    continue
                dest.mkdir(parents=True)
                p.run([EVALUATOR, '--reconstruction_ply_path', surface, '--ground_truth_mlp_path',
                       p.RAW / 'dslr_scan_eval/scan_alignment.mlp', '--tolerances', threshold, '--voxel_size', '0.01',
                       '--accuracy_cloud_output_path', dest / 'accuracy', '--completeness_cloud_output_path', dest / 'completeness'], dest / 'scan.log')
                files = list(dest.glob('accuracy*.ply')) + list(dest.glob('completeness*.ply'))
                require(len(files) == 2, 'Missing colored scan outputs: ' + str(dest))
                p.save(dest / 'complete.json', dict(files=p.files_hashes([*files, dest / 'scan.log'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['identity', 'prepare', 'depth', 'calibrate', 'normals', 'audit', 'projection',
                                          'targets', 'freeze', 'timing', 'diagnostics', 'scan-maps', 'train', 'evaluate', 'geometry', 'summarize'])
    parser.add_argument('--scene', choices=['electro', 'delivery'], default='electro')
    parser.add_argument('--groups', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int, choices=[0, 1, 2], default=[0, 1, 2])
    parser.add_argument('--log-interval', type=int, choices=[1, 100], default=1)
    args = parser.parse_args()
    target = select_scene(args.scene)
    prep = {'prepare': p.prepare, 'depth': p.depth, 'calibrate': p.calibrate, 'normals': p.normals,
            'audit': p.audit, 'projection': p.projection}
    if args.stage in prep or args.stage == 'targets':
        require(args.scene == 'electro', 'Preparation only applies to the new scene')
        require(not (p.OUT / 'frozen.json').exists(), 'Scene already frozen')
        # A changed source must pass projection validation before identity()
        # can accept its new commit/patch fingerprint.
        if args.stage == 'projection':
            prep[args.stage]()
            return
        p.identity()
        if args.stage == 'targets':
            p.verify_files(p.load(p.OUT / 'audit/input_audit.json')['files'])
            delivery.generate_targets(p, target)
        else:
            prep[args.stage]()
        return
    if args.stage == 'identity':
        print(json.dumps(p.identity(), indent=2))
    elif args.stage == 'freeze':
        freeze(args.scene, target, args.log_interval)
    elif args.stage in ('timing', 'diagnostics', 'scan-maps'):
        require(args.scene == 'delivery', 'Pass --scene delivery for existing-model diagnostics')
        timing() if args.stage == 'timing' else diagnostics(args.stage == 'scan-maps')
    else:
        rows = plan_rows(args, gate())
        actions = dict(train=train, evaluate=evaluate, geometry=geometry, summarize=summarize)
        actions[args.stage](rows)


if __name__ == '__main__':
    main()
