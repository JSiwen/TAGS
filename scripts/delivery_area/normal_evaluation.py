"""Evaluate the paper's orientation metric without changing frozen training tools."""
import argparse
import ast
from pathlib import Path
import statistics
import tempfile

import efficiency_plan as plan

p = plan.p
GROUPS = ('tags_depth_only', 'tags_depth_dsine_w1', 'tags_depth_fromprior')


def summarize(report, cohort):
    if set(report['models']) != set(cohort) or report['iteration'] != 30000:
        raise ValueError('Report does not match the requested 30k cohort')
    groups = {}
    for model, (group, seed) in cohort.items():
        views = report['models'][model]['views']
        if len({row['image_name'] for row in views}) != 6 or len(views) != 6:
            raise ValueError('Expected six distinct test views for ' + model)
        groups.setdefault(group, {})[seed] = statistics.mean(row['mean_degrees'] for row in views)
    return {group: {'seed_degrees': scores, 'mean_degrees': statistics.mean(scores.values()),
                    'sample_sd_degrees': statistics.stdev(scores.values()) if len(scores) > 1 else None}
            for group, scores in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, choices=['delivery', 'electro'])
    parser.add_argument('--seeds', nargs='+', type=int, choices=[0, 1, 2], default=[0, 1, 2])
    parser.add_argument('--include-tv-off', action='store_true')
    args = parser.parse_args()
    if args.include_tv_off and args.scene != 'delivery':
        parser.error('--include-tv-off requires Delivery Area')
    plan.select_scene(args.scene)
    groups = GROUPS + (('tv_off',) if args.include_tv_off else ())
    if args.scene == 'electro' or args.include_tv_off:
        frozen = {(r['group'], r['seed']): r for r in plan.gate()['commands']}
    else:
        plan.delivery.gate()
    cohort = {}
    for group in groups:
        for seed in sorted(set(args.seeds)):
            if args.scene == 'delivery' and group != 'tv_off':
                model, _ = plan.completed_source(group, seed)
            else:
                row = frozen[group, seed]
                plan.assert_finished(row)
                model = Path(row['model'])
            cfg = ast.parse((model / 'cfg_args').read_text(), mode='eval').body
            source = next(ast.literal_eval(k.value) for k in cfg.keywords if k.arg == 'source_path')
            if Path(source).resolve() != p.SCENE.resolve() or not plan.ply_at(model).is_file():
                raise ValueError('Wrong scene or missing 30k checkpoint: ' + str(model))
            cohort[str(model)] = (group, seed)
    if not (p.SCENE / 'normals_dsine').is_dir():
        raise FileNotFoundError(p.SCENE / 'normals_dsine')
    parent = p.OUT / 'normal_evaluation'
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='run_', dir=str(parent)))
    p.save(out / 'models.json', list(cohort))
    evaluator = Path(__file__).with_name('evaluate_normals_all_views.py')
    p.run([p.PY, evaluator, '--code', p.CODE, '--iteration', '30000', '--models',
           out / 'models.json', '--output', out / 'normal_angles.json'], out / 'evaluate.log')
    report = p.load(out / 'normal_angles.json')
    p.save(out / 'summary.json', dict(scene=args.scene, iteration=30000, reference=report['reference'],
                                      evaluator_sha256=p.digest(evaluator), groups=summarize(report, cohort)))
    print(out / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
