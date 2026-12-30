import json, math, torch
from types import SimpleNamespace
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.graphics_utils import getProjectionMatrix

def run(zs, opacities):
    device="cuda"
    n=len(zs)
    pc=GaussianModel(0)
    pc._xyz=torch.tensor([[0.,0.,z] for z in zs],device=device)
    pc._scaling=torch.log(torch.tensor([[.25,.25,.001]]*n,device=device))
    pc._rotation=torch.tensor([[1.,0.,0.,0.]]*n,device=device)
    pc._opacity=torch.logit(torch.tensor(opacities,device=device).reshape(n,1))
    pc._features_dc=torch.zeros(n,1,3,device=device)
    pc._features_rest=torch.zeros(n,0,3,device=device)
    fov=math.pi/2
    view=torch.eye(4,device=device)
    proj=getProjectionMatrix(.01,100.,fov,fov).transpose(0,1).cuda()
    cam=SimpleNamespace(FoVx=fov,FoVy=fov,image_height=65,image_width=65,
        world_view_transform=view,full_proj_transform=proj,camera_center=torch.zeros(3,device=device))
    pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,debug=False)
    kw=dict(return_depth_normal=False)
    with torch.no_grad():
        baseline=render(cam,pc,pipe,torch.zeros(3,device=device),**kw)
        out=render(cam,pc,pipe,torch.zeros(3,device=device),icme_export=True,**kw)
    assert torch.equal(baseline["render"],out["render"])
    assert torch.equal(baseline["plane_depth"],out["plane_depth"])
    return out

results={}
for z in [1.,2.,4.]:
    out=run([z],[.8])
    valid=out["icme_valid"]
    err=(out["icme_depth_z"][valid]-z).abs().max().item()
    assert err<1e-4,(z,err)
    results[str(z)]=dict(max_depth_error=err,valid_pixels=int(valid.sum()))
out=run([2.,4.],[.8,.5])
a=float(out["icme_alpha"][0,32,32])
q=float(out["icme_weighted_inverse"][0,32,32])
z=float(out["icme_depth_z"][0,32,32])
assert abs(a-.9)<1e-4,(a,q,z)
assert abs(q-(.8/2+.1/4))<1e-4,(a,q,z)
assert abs(z-.9/.425)<1e-4
results["occlusion"]=dict(alpha=a,weighted_inverse=q,depth=z)
out=run([2.],[.0001])
assert not out["icme_valid"].any()
results["low_opacity"]="PASS"
print(json.dumps(results,indent=2))
