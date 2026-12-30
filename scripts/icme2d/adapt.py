"""Apply once to disposable, pinned 2DGS and diff-surfel source copies."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent.parent


def edit(name, before, after):
    path = root / name
    src = path.read_text()
    if src.count(after) == 1:
        return
    if src.count(before) != 1:
        raise ValueError(f"Unexpected upstream code in {name}: {before}")
    path.write_text(src.replace(before, after))


if __name__ == "__main__":
    for filename, sha in {
        "2dsrc.tar.gz": "c6ad636cd2451d01084b40823ec750ce164061ddce8660cabf89198a45ad9fca",
        "surf.tar.gz": "8521374bdff37d9f856d4393c4dcf99d3e6348613729dc36e4b26ea9f962cfc1",
        "glm.tar.gz": "d93f55fe6bc9dd9159dfde2c6181c504e15ce2d220e20e3ca653012154e9696b",
    }.items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != sha:
            raise ValueError(filename)
    # Keep the original seven channels, including both training depths.
    # Channel eight is a measurement only. It has no backward formula.
    edit("surf/rasterize_points.cu", "{3+3+1, H, W}", "{3+3+2, H, W}")
    cu = "surf/cuda_rasterizer/forward.cu"
    edit(cu, "float distortion = {0};",
         "float distortion = {0}; float weighted_inv_z = 0.f;")
    edit(cu, "D  += depth * w;", "D  += depth * w; weighted_inv_z += w / depth;")
    edit(cu, "out_others[pix_id + DEPTH_OFFSET * H * W] = D;",
         "out_others[pix_id + DEPTH_OFFSET * H * W] = D;\n"
         "        out_others[pix_id + 7 * H * W] = weighted_inv_z;")
    edit("official/gaussian_renderer/__init__.py", "'rend_alpha': render_alpha,",
         "'rend_alpha': render_alpha, 'weighted_inv_z': allmap[7:8].detach(),")
    # Pixel centers in the rasterizer are integer array coordinates.
    for axis in ("W", "H"):
        edit("official/utils/point_utils.py", f"({axis}) / 2]",
             f"({axis} - 1) / 2]")
    train = "official/train.py"
    edit(train, "    args = parser.parse_args(sys.argv[1:])",
         "    parser.add_argument('--seed', type=int, choices=(0,1,2), required=True)\n"
         "    args = parser.parse_args(sys.argv[1:])")
    edit(train, "    network_gui.init(args.ip, args.port)",
         "    from protocol import seed_all\n    seed_all(args.seed)")
    edit(train, "if network_gui.conn == None:", "if False:  # headless")
    edit(train, "    gaussians.training_setup(opt)",
         "    from protocol import register\n"
         "    register(scene, dataset.source_path, scene.model_path)\n"
         "    gaussians.training_setup(opt)")
    edit(train, "        total_loss.backward()",
         "        if iteration in (1, 3001, 7001, opt.iterations):\n"
         "            print('ICME_EFFECT', iteration, lambda_dist, lambda_normal, "
         "dist_loss.item(), normal_loss.item(), total_loss.item(), flush=True)\n"
         "        total_loss.backward()")
