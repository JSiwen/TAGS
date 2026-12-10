"""Compare selected checkpoints to DSINE on the intersection of valid pixels."""
import argparse
import json
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code', required=True)
    parser.add_argument('--models', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--iteration', default=28500, type=int)
    parser.add_argument('--diagnostic-dir', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, args.code)
    import numpy as np
    import torch
    from argparse import Namespace
    from arguments import ModelParams, PipelineParams
    from gaussian_renderer import GaussianModel, render
    from scene import Scene
    from utils.normal_utils import camera_z_to_normals
    from utils.general_utils import safe_state

    safe_state(False)
    models = json.loads(Path(args.models).read_text())
    defaults = argparse.ArgumentParser()
    model_params = ModelParams(defaults)
    pipeline_params = PipelineParams(defaults)
    common_masks = {}
    camera_names = None
    report = {'iteration': args.iteration, 'reference': 'DSINE predicted normals',
              'note': 'Prior consistency; signed angles; equal view weighting; common pixel intersection across every listed model.',
              'models': {}}
    with tempfile.TemporaryDirectory(prefix='tags_normal_angles_') as temporary:
        cache = Path(temporary)
        for index, model in enumerate(models):
            namespace = defaults.parse_args([])
            import ast
            call = ast.parse((Path(model) / 'cfg_args').read_text(), mode='eval').body
            vars(namespace).update({item.arg: ast.literal_eval(item.value) for item in call.keywords})
            namespace.model_path = model
            namespace.resolution = 1
            namespace.eval = True
            namespace.llffhold = 8
            namespace.normal_maps_dir = str(Path(namespace.source_path) / 'normals_dsine')
            dataset = model_params.extract(namespace)
            gaussian = GaussianModel(dataset.sh_degree)
            scene = Scene(dataset, gaussian, load_iteration=args.iteration, shuffle=False)
            views = scene.getTestCameras()
            names = [view.image_name for view in views]
            if camera_names is None:
                camera_names = names
            if names != camera_names or not names:
                raise RuntimeError('Test cameras differ or are empty')
            background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
            coverage = {}
            with torch.no_grad():
                for view_index, view in enumerate(views):
                    package = render(view, gaussian, pipeline_params.extract(namespace), background,
                                     compute_alpha=True, use_trained_exp=dataset.train_test_exp)
                    alpha, inverse = package['alpha'], package['depth']
                    valid = torch.isfinite(alpha) & torch.isfinite(inverse) & (alpha > 1e-3) & (inverse > 1e-8)
                    z = torch.where(valid, alpha / inverse.clamp_min(1e-8), torch.zeros_like(inverse))
                    predicted, mask = camera_z_to_normals(z, view.intrinsics.cuda(), valid.float())
                    reference = view.normal_map.cuda()
                    reference_length = torch.linalg.vector_norm(reference, dim=0)
                    reference = reference / reference_length.clamp_min(1e-8).unsqueeze(0)
                    mask = mask[0].bool() & view.normal_mask.cuda().squeeze().bool()
                    mask &= torch.isfinite(reference).all(dim=0) & (reference_length > 1e-8)
                    cosine = (predicted * reference).sum(dim=0).clamp(-1, 1)
                    angles = torch.rad2deg(torch.acos(cosine))
                    mask &= torch.isfinite(angles)
                    array_mask = mask.cpu().numpy()
                    if args.diagnostic_dir:
                        folder = args.diagnostic_dir / Path(model).name
                        folder.mkdir(parents=True, exist_ok=True)
                        rgb = package['render'].clamp(0, 1)
                        target = view.original_image[:3].cuda().clamp(0, 1)
                        rgb_error = (rgb - target).abs().mean(0)
                        np.savez_compressed(
                            str(folder / (view.image_name + '.npz')),
                            rgb=rgb.cpu().numpy(), target=target.cpu().numpy(),
                            rgb_error=rgb_error.cpu().numpy(), z=z.cpu().numpy(),
                            normals=predicted.cpu().numpy(), reference=reference.cpu().numpy(),
                            angle=angles.cpu().numpy(), mask=array_mask,
                        )
                    coverage[view.image_name] = float(array_mask.mean())
                    if view.image_name in common_masks:
                        common_masks[view.image_name] &= array_mask
                    else:
                        common_masks[view.image_name] = array_mask.copy()
                    np.save(str(cache / '{}_{}.npy'.format(index, view_index)), angles.cpu().numpy())
            report['models'][model] = {'individual_coverage': coverage, 'views': []}
            del scene, gaussian, views, package, predicted, reference, angles, z
            torch.cuda.empty_cache()
            print('Rendered normals', model, flush=True)
        for index, model in enumerate(models):
            rows = report['models'][model]['views']
            for view_index, name in enumerate(camera_names):
                mask = common_masks[name]
                if not mask.any():
                    raise RuntimeError('Empty common normal mask: ' + name)
                angles = np.load(str(cache / '{}_{}.npy'.format(index, view_index)))[mask]
                rows.append({'image_name': name, 'coverage': float(mask.mean()),
                             'mean_degrees': float(angles.mean()), 'median_degrees': float(np.median(angles)),
                             'below_11_25': float((angles < 11.25).mean()),
                             'below_22_5': float((angles < 22.5).mean()),
                             'below_30': float((angles < 30).mean())})
            report['models'][model]['summary'] = {
                key: float(np.mean([row[key] for row in rows]))
                for key in rows[0] if key != 'image_name'}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
    temporary.replace(output)
    print('Wrote', output)


if __name__ == '__main__':
    main()

