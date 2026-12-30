import os,sys,json,random,runpy
from pathlib import Path
import numpy as np,torch
from utils import general_utils
from scene import Scene
base=Path(__file__).resolve().parent.parent
job=base/"pilot/delivery/seed0"
mode=sys.argv[1]
scene_name=sys.argv[2]
assert scene_name in ["playground","courtyard"]
if mode not in ["check","pilot"]:raise ValueError(mode)
original=Scene.__init__
def audited(self,*args,**kwargs):
    original(self,*args,**kwargs)
    train=self.getTrainCameras(); test=self.getTestCameras()
    expected=json.loads((base/("inputs/"+scene_name+"/split.json")).read_text())
    names={c.image_name for c in train}
    assert names==set(expected["train"]) and {c.image_name for c in test}==set(expected["test"])
    assert not names & {c.image_name for c in test}
    rows=[]
    for c in train:
        assert set(c.nearest_names)<=names
        rows.append(dict(name=c.image_name,K=[c.Fx,c.Fy,c.Cx,c.Cy],neighbors=c.nearest_names))
    assert any(c.nearest_names for c in train)
    print("NEIGHBOR_COVERAGE",sum(bool(c.nearest_names) for c in train),len(train))
    (Path(self.model_path)/"camera_audit.json").write_text(json.dumps(rows,indent=2))
Scene.__init__=audited
seed_original=general_utils.safe_state
def seeded(*a,**k):
    seed_original(*a,**k)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
general_utils.safe_state=seeded
if mode=="check":
    from argparse import ArgumentParser
    from arguments import ModelParams
    from scene import GaussianModel
    output=base/("camera_check_"+scene_name)
    output.mkdir(exist_ok=True)
    parser=ArgumentParser();params=ModelParams(parser)
    args=parser.parse_args(["-s",str(base/("inputs/"+scene_name)),"-m",str(output),"--eval","-r","1"])
    Scene(params.extract(args),GaussianModel(3))
    print("CAMERA AND NEIGHBOR AUDIT PASS")
else:
    if job.exists():raise RuntimeError("Refusing duplicate pilot")
    job.mkdir(parents=True)
    sys.argv=["train.py","-s",str(base/("inputs/"+scene_name)),"-m",str(job),"--eval","-r","1","--iterations","7052","--save_iterations","7052","--test_iterations","-1"]
    (job/"argv.json").write_text(json.dumps(sys.argv))
    runpy.run_path("train.py",run_name="__main__")
