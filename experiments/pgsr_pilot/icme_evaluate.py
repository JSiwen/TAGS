import json,hashlib,sys,math
from pathlib import Path
from argparse import ArgumentParser
import torch,numpy as np
from arguments import ModelParams,PipelineParams
from scene import Scene,GaussianModel
from gaussian_renderer import render
from scene.cameras import Camera
from torchvision.utils import save_image
from plyfile import PlyData,PlyElement
base=Path(__file__).resolve().parent.parent
parser=ArgumentParser();mp=ModelParams(parser);pp=PipelineParams(parser)
args=parser.parse_args(["-s",str(base/"inputs/delivery"),"-m",str(base/"pilot/delivery/seed0"),"--eval","-r","1"])
g=GaussianModel(3)
scene=Scene(mp.extract(args),g,load_iteration=7052,shuffle=False)
out=base/"pilot_evaluation";out.mkdir(exist_ok=True)
rgb=out/"test/ours_7052"
for sub in ["gt","renders"]:(rgb/sub).mkdir(parents=True,exist_ok=True)
points=[];rows=[]
for cam in scene.getTrainCameras()+scene.getTestCameras():
    # Independent projection check using camera-space points.
    xyz=torch.tensor([[.1,.2,2.,1.],[-.2,.1,3.,1.]],device="cuda")
    clip=xyz@cam.projection_matrix
    uv=(clip[:,:2]/clip[:,3:4]+1)*torch.tensor([cam.image_width,cam.image_height],device="cuda")/2-.5
    expected=torch.stack([cam.Fx*xyz[:,0]/xyz[:,2]+cam.Cx,cam.Fy*xyz[:,1]/xyz[:,2]+cam.Cy],-1)
    err=float((uv-expected).abs().max())
    assert err<.001,(cam.image_name,err)
    scale=1600/max(cam.image_width,cam.image_height)
    w,h=round(cam.image_width*scale),round(cam.image_height*scale)
    sx,sy=w/cam.image_width,h/cam.image_height
    small=Camera(cam.colmap_id,cam.R,cam.T,2*math.atan(w/(2*cam.Fx*sx)),2*math.atan(h/(2*cam.Fy*sy)),w,h,cam.image_path,cam.image_name,cam.uid,preload_img=False,calibrated_K=(cam.Fx*sx,cam.Fy*sy,(cam.Cx+.5)*sx-.5,(cam.Cy+.5)*sy-.5))
    with torch.no_grad():
        result=render(small,g,pp.extract(args),torch.zeros(3,device="cuda"),return_depth_normal=False,icme_export=True)
        z=result["icme_depth_z"][0,::2,::2]
        a=result["icme_alpha"][0,::2,::2]
        yy,xx=torch.meshgrid(torch.arange(0,h,2,device="cuda"),torch.arange(0,w,2,device="cuda"),indexing="ij")
        valid=torch.isfinite(z)&(z>0)&(a>=.5)
        local=torch.stack([(xx-small.Cx)/small.Fx*z,(yy-small.Cy)/small.Fy*z,z],-1)[valid]
        c2w=small.world_view_transform.inverse()
        world=local@c2w[:3,:3]+c2w[3,:3]
        points.append(world.cpu().numpy())
        if cam in scene.getTestCameras():
            native=render(cam,g,pp.extract(args),torch.zeros(3,device="cuda"),return_depth_normal=False)
            gt,_=cam.get_image()
            save_image(gt.clamp(0,1),str(rgb/"gt"/(cam.image_name+".png")))
            save_image(native["render"].clamp(0,1),str(rgb/"renders"/(cam.image_name+".png")))
    rows.append(dict(name=cam.image_name,projection_error_px=err,points=int(valid.sum()),width=w,height=h))
    print(cam.image_name,rows[-1],flush=True)
pts=np.concatenate(points).astype("float32")
v=np.empty(len(pts),dtype=[("x","f4"),("y","f4"),("z","f4")])
for i,k in enumerate(["x","y","z"]):v[k]=pts[:,i]
PlyData([PlyElement.describe(v,"vertex")],text=False).write(str(out/"surface_samples.ply"))
model=base/"pilot/delivery/seed0/point_cloud/iteration_7052/point_cloud.ply"
(out/"manifest.json").write_text(json.dumps(dict(iteration=7052,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),views=rows,total_points=len(pts)),indent=2))
