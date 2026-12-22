#!/usr/bin/env bash
# AutoDL Terrains. Requires the frozen ICME 1218 session, M4 references and Lagged25.
set -euo pipefail
mode=${1:-check}
seed=${2:-all}
case "$mode" in check|run|eval) ;; *) echo 'Usage: bash icme_m5_terrains.sh [check|run|eval] [all|0|1|2]' >&2; exit 2;; esac
case "$seed" in all) seeds=(0 1 2);; 0|1|2) seeds=("$seed");; *) exit 2;; esac
T=/root/autodl-tmp
export ICME_HOME="$T/icme_cmd_zomKYx"
export SCENE=terrains DATA=/autodl-fs/data/icme_frozen/terrains
export FROZEN_SHA=10c16ced63ec3ca75d921e7f9c07c7d5805f2e88f7086c91c898167fec967cf5
variant="$T/icme_boundary_7KZfp6/prepare_lagged_control.py"
export BASE=/autodl-fs/data/icme_next_20261218
export LAG="$BASE/lagged25" REF="$T/M4_eval_v1rU3B5Q"
export B="$LAG/isolated/terrains" EV="$T/M5_eval_lagged25"
gt=/autodl-fs/data/eth3d_terrains/raw/terrains/dslr_scan_eval/scan_alignment.mlp
exec 9>"$T/.icme_m5_terrains.lock"
flock -n 9 || { echo 'M5 already running' >&2; exit 1; }
cd "$ICME_HOME"
sha256sum -c SHA256SUMS
sha256sum -c - <<EOF
16291205dbf1dcbbbfb6089e7e35506d54c7eebd5a94179d6fca14d5771e8492  session.bash.txt
5356724212f318665f0efc25117c58d20bfde626628cb79186077239fa6f734c  $variant
25d6995fb98857300736e4b9bd62fad4588e26aff915c72e57af49902a97186e  $LAG/clean_code/lagged.json
$FROZEN_SHA  $DATA/frozen.json
EOF
# Preserve the signed plan. Change only stdout suppression in the command before
# the original launcher writes argv.json and trained.json.
test "$(grep -c '^    dst=(Path' session.bash.txt)" = 1
source <(sed '/^    dst=(Path/i\    if key in ("fixed0","fixed1","fixed2"): a.remove("--quiet")' session.bash.txt)
test "$OUT" = "$BASE"
test "$(git -C "$CODE" rev-parse HEAD)" = 94cd6b1903ca8e102eb34d70cf58cb27aac3f558
test "$(git -C "$CODE" diff HEAD | sha256sum | cut -d' ' -f1)" = e9b58bf82896a3486cc7e61db4c5763ef214e05f95f6f34d9188727a3af4aeab
"$PY" "$variant" verify "$BASE/clean_code" "$LAG/clean_code"
test -s "$gt"
export OUT="$LAG"
cd "$DATA"
"$PY" - <<'PY'
import os,json,hashlib
from pathlib import Path
f=json.loads(Path('frozen.json').read_text())
assert f['scene']=='terrains' and f['primary_cm']==2 and f['seeds']==[0,1,2]
assert len(f['train'])==36 and len(f['test'])==6 and len(f['files'])==183
for name,h in f['files'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
p=json.loads(Path(os.environ['PLAN']).read_text())
for path,h in [(p['evaluator'],p['evaluator_reference']),
               (Path(os.environ['CODE'])/'scripts/geometry_debug.py',p['export_sha'])]:
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
print('183 frozen inputs, evaluator and exporter verified')
PY

# Test the full scoring parser on M4 before training, then use the same checks on M5.
validate() {
  "$PY" - "$@" <<'PY'
import ast,hashlib,json,os,re,statistics,sys
from pathlib import Path
from PIL import Image
stage,seed=sys.argv[1:3]
key='fixed_seed'+seed
env=lambda k: Path(os.environ[k])
base=env('BASE')/'isolated/terrains'
b=base if stage=='reference' else env('B')
d=b/key
r=b/'receipts'/key
load=lambda p: json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(4194304),b''):h.update(block)
    return h.hexdigest()
receipt=load(r/'trained.json')
ply=d/'point_cloud/iteration_30000/point_cloud.ply'
assert receipt['exit_code']==0 and (r/'train.exit').read_text().strip()=='0'
assert str(ply)==receipt['model'] and sha(ply)==receipt['sha256']
assert load(d/'runtime.json')['iterations']==30000
assert load(d/'camera_manifest.json')==load(base/key/'camera_manifest.json')
assert load(d/'schedule_plan.json')==load(base/key/'schedule_plan.json')
def config(p):
    return {i.arg:ast.literal_eval(i.value) for i in ast.parse(p.read_text(),mode='eval').body.keywords}
cfg=config(d/'cfg_args')
refcfg=config(base/key/'cfg_args')
assert cfg['seed']==int(seed) and cfg['iterations']==30000 and cfg['eval'] and cfg['llffhold']==8
assert not cfg['enable_adaptive_stage_controller']
if stage!='reference':
    expected=[a.replace(str(env('BASE'))+'/',str(env('LAG'))+'/') for a in
              load(base/'receipts'/key/'argv.json') if a!='--quiet']
    assert expected==receipt['command']==load(r/'argv.json')
    refcfg.update(model_path=str(d),quiet=False)
    assert cfg==refcfg,[k for k in set(cfg)|set(refcfg) if cfg.get(k)!=refcfg.get(k)]
    assert (d/'point_cloud/iteration_28500/point_cloud.ply').stat().st_size>0
    marker='LAGGED_NORMAL_ACTIVE '+str(env('LAG')/'clean_code/experiments/geo_prior.py')
    log=(r/'train.log').read_text(errors='replace')
    assert marker in log,'Missing previous-visit marker'
    print(next(line for line in log.splitlines() if marker in line)[-240:])
    count=0
    with (d/'live_logs/train_iter_metrics.jsonl').open() as f:
        for i,line in enumerate(f,1):
            row=json.loads(line)
            assert row['iteration']==i
            count+=row['stats'].get('geo/normal_weight',0)>0
    assert i==30000 and count>0
    print(key,'normal steps',count,'verified',receipt['sha256'])
if stage=='trained':sys.exit(0)
ref,=[x.parent for x in env('REF').glob('eval_*/model.json')
      if load(x)['model']==str(base/key/'point_cloud/iteration_30000/point_cloud.ply')]
e=ref if stage=='reference' else Path(sys.argv[3])
assert load(e/'model.json')==receipt and config(e/'cfg_args')==cfg
def export(e):
    p,=(e/'export').glob('*/manifest.json')
    return p.parent,load(p)
p,m=export(e)
_,m4=export(ref)
assert m['checkpoint']==str(ply) and m['checkpoint_sha256']==receipt['sha256']
assert m['views']==m4['views'] and len(m['views'])==42 and m['script_sha256']==m4['script_sha256']
assert load(p/'run_status.json')['status']=='ok' and load(p/'summary.json')['metrics']['views']==42
assert (p/'surface_samples.ply').stat().st_size>0
rgb=load(e/'results.json')['ours_30000']
per=load(e/'per_view.json')['ours_30000']
names={'%05d.png'%i for i in range(6)}
for k in ('PSNR','LPIPS','SSIM'):
    assert set(per[k])==names and abs(statistics.mean(per[k].values())-rgb[k])<1e-5
for name in names:
    rel=Path('test/ours_30000/gt')/name
    assert sha(e/rel)==sha(ref/rel)
    with Image.open(e/rel) as a,Image.open(e/'test/ours_30000/renders'/name) as b:
        assert a.size==b.size
def scan(root):
    t=(root/'scan.log').read_text()
    rows={k:list(map(float,v.split())) for k,v in re.findall(
        r'^(Tolerances|Completenesses|Accuracies|F1-scores): (.+)$',t,re.M)}
    assert rows['Tolerances']==[.01,.02,.05,.1,.2,.5] and len(rows)==4
    assert all(len(v)==6 and all(0<=x<=1 for x in v) for v in rows.values())
    for a,c,f in zip(rows['Accuracies'],rows['Completenesses'],rows['F1-scores']):
        assert abs(2*a*c/(a+c)-f)<2e-6
    return rows
scores=scan(e)
delta=100*(scores['F1-scores'][1]-scan(ref)['F1-scores'][1])
print(stage,key,'F1@2cm (%)',scores['F1-scores'][1]*100,'delta (pp)',delta,rgb)
if stage=='evaluated':
    record=dict(seed=int(seed),model=str(ply),sha256=receipt['sha256'],evaluation=str(e),
                surface_sha256=sha(p/'surface_samples.ply'),scores=scores,rgb=rgb,delta_pp=delta)
    dest=env('EV')/(key+'.json')
    if dest.exists():assert load(dest)==record
    else:
        with dest.open('x') as f:json.dump(record,f,indent=2)
PY
}

df -h "$LAG" "$T"
nvidia-smi --query-gpu=name,memory.used --format=csv
for s in "${seeds[@]}"; do
  cmd=$(icme_run_1218 show "fixed$s")
  [[ "$cmd" == *"$B/fixed_seed$s"* && "$cmd" != *"--quiet"* ]]
  echo "$cmd"
  validate reference "$s"
done
if [[ "$mode" == check ]]; then echo 'PREFLIGHT OK (no training)'; exit 0; fi
mkdir -p "$EV"
for s in "${seeds[@]}"; do
  key="fixed_seed$s"
  model="$B/$key"
  rec="$B/receipts/$key"
  donefile="$EV/$key.json"
  if [[ -f "$donefile" ]]; then
    prev=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["evaluation"])' "$donefile")
    validate evaluated "$s" "$prev"
    continue
  fi
  test "$(df -B1 --output=avail "$T" | tail -1)" -gt 3221225472
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$busy" ]]; then echo "GPU in use by $busy" >&2; exit 1; fi
  if [[ ! -e "$model" && ! -e "$rec" && "$mode" == run ]]; then
    test "$(df -B1 --output=avail "$LAG" | tail -1)" -gt 2147483648
    echo "Training $key. Progress: tail -f $rec/train.log"
    icme_run_1218 train "fixed$s"
  fi
  test -s "$rec/trained.json" || { echo "No completed receipt: $rec. Inspect before retry." >&2; exit 1; }
  validate trained "$s"
  # OUT is scoped to this call. The evaluator always reads the original training receipt.
  stage=$(mktemp -d "$EV/seed${s}_XXXXXXXX")
  echo "Evaluating $model under $stage"
  OUT="$stage" icme_evaluate_1218 "$model" "$gt" 42 2>&1 | tee "$stage/evaluate.log"
  result=("$stage"/eval_*)
  test "${#result[@]}" = 1
  validate evaluated "$s" "${result[0]}"
  echo "ACCEPTED seed $s"
done
"$PY" - <<'PY'
import os,json,statistics
from pathlib import Path
p=Path(os.environ['EV'])
files=[p/('fixed_seed%d.json'%i) for i in range(3)]
if all(f.is_file() for f in files):
    d=[json.loads(f.read_text())['delta_pp'] for f in files]
    print('Lagged25 minus Fixed, F1@2cm (pp):',d,'mean',statistics.mean(d),'sample SD',statistics.stdev(d))
print('Records:',p)
PY
