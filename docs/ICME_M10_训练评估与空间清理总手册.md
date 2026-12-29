# M10-A 与 AGS-Mesh 全流程及空间清理手册

> **2026-12-29 更新**　GS-D 和 AGS 各九次均已评测。旧 AGS 掩膜方向不一致，第一批仅作诊断。请使用[独立目录的方向修正与验收命令](ICME_M10_AGS_V2.md)。以下为历史快照，旧版启动器、空间和待办状态均需重新核对。

现场核查日期为 2026-12-26，约北京时间 20:26。以下为可复制的命令手册，本轮未执行训练、停止进程或清理。所有状态都是该次快照，重新登录后先查状态。采用 TAGS 实验阶段核验流程。

## 0. 当前进度和执行顺序

|任务|状态|现在如何操作|
|---|---|---|
|M10-A 输入、100 步预检、冻结|已完成|直接加载现有会话，勿重复 prepare、probe、freeze|
|M10-A Delivery seed 0|训练、扫描、RGB、accept 均成功|保留，不能重复训练|
|M10-A Delivery seed 1|PID 13399 正在训练|等待组合流程结束，检查 accepted.json|
|M10-A Delivery seed 2、Playground/Courtyard 各三次|未见输出|按下文逐条执行|
|AGS-Mesh|未准备、未预检、未训练|M10-A 完成或暂停后再执行，单卡逐条|
|磁盘|数据盘约 23 GiB 可用，临时盘约 11.6 GiB|运行前重新 df，优先使用数据盘|

Delivery seed 0 已验收的 2 cm 几何为 A=4.15404%、C=18.5247%、F1=6.78630%，PSNR=21.11978、SSIM=0.867788、LPIPS=0.246322。此处仅记录首种子，不据此调整配方。

注意远端工具已追加训练活动日志解析修复，当前 icme_m10.py 的 SHA-256 为 448cc434e66675d47aa2e36b79de2ce6bcef1eb605c0765278a391719c6d17c6。当前 SHA256SUMS 也已更新。不要把早先的压缩包直接解压覆盖当前 KIT。日志解析修复不改变优化损失，适用于后续两种方法。此前的 Python 兼容和 OpenCV 标定形状修复也已部署。

已删除的 12 份旧 DN-Splatter 最终 ckpt 不再占空间。旧 DN 的配置、评估结果和点云仍保留。它们没有本地权重备份，不能依赖它们重新渲染。M10 的训练和评估将使用新模型。

## 1. 每次登录先执行，AutoDL Bash

以下所有训练、评估和清理块均为 AutoDL Bash。除注明为 PowerShell 的传输命令外，不在本地 PowerShell 直接运行。

```bash
source /root/autodl-tmp/icme_m10_tools_f7a7a91b/icme_m10.bash
export M10=/autodl-fs/data/icme_m10_A_ready_20261226
export CUDA_VISIBLE_DEVICES=0
cd "$KIT"
sha256sum -c SHA256SUMS
sha256sum icme_m10.py
date -u
df -h "$M10" /root/autodl-tmp /dev/shm
nvidia-smi
ps -eo pid,etime,args | grep -E '[t]rain.py|[n]s-train|[g]eometry_debug.py|[m]etrics.py'
```

TP 为 TAGS Python 3.7，GP 为 gs_env Python 3.8、PyTorch 2.1.0+cu118，DP 为 DN Pixi Python。gs 训练调用 GP，几何和 RGB 指标调用 TP。AGS 训练调用 DP。输入、配置和代码指纹均由包装函数校验。

查看每次已存在的状态，不会启动任务。

```bash
for method in gs ags; do
 for scene in delivery playground courtyard; do
  for seed in 0 1 2; do
   run="$M10/$method/$scene/seed$seed"
   test -d "$run" || continue
   echo "$method $scene $seed"
   for record in train.exit.json pass.json scan.exit.json rgb.exit.json metrics.exit.json accepted.json; do
    test ! -s "$run/$record" || cat "$run/$record"
   done
  done
 done
done
```

## 2. M10-A 当前接续指令

### 2.1 等待 Delivery seed 1 完整验收

若在第 1 节看到 seed1 的训练或后续评估仍在运行，先等其退出。原先的 icme10_run 会继续执行 scan、rgb、accept，勿另外启动同模型的评估。

```bash
run="$M10/gs/delivery/seed1"
tail -c 1200 "$run/train.log"
test ! -s "$run/accepted.json" || cat "$run/accepted.json"
df -h "$M10"
```

seed1 成功后，检查下列四个阶段 exit=0 及 accepted.json。某文件不存在时说明尚未完成或对应阶段失败。

```bash
cat "$run/train.exit.json" "$run/scan.exit.json" "$run/rgb.exit.json" "$run/metrics.exit.json"
cat "$run/accepted.json"
```

### 2.2 其余七次逐条执行

每条命令按训练、几何、RGB、验收顺序运行，单卡前台。完成一条后读对应 accepted.json 和 df。第一条已存在目录时先查状态，不要重跑。

```bash
icme10_run gs delivery 2
```

```bash
icme10 summary gs delivery 0
cat "$M10/gs/delivery/summary.json"
```

```bash
icme10_run gs playground 0
```

```bash
icme10_run gs playground 1
```

```bash
icme10_run gs playground 2
```

```bash
icme10 summary gs playground 0
cat "$M10/gs/playground/summary.json"
```

```bash
icme10_run gs courtyard 0
```

```bash
icme10_run gs courtyard 1
```

```bash
icme10_run gs courtyard 2
```

```bash
icme10 summary gs courtyard 0
cat "$M10/gs/courtyard/summary.json"
find "$M10/gs" -name accepted.json -print
df -h "$M10"
```

### 2.3 从头流程记录，仅用于新实验目录

当前 gs 已准备、预检和冻结，不执行本节。若将来复现实验，先独立创建新 M10 目录，保留当前 KIT 及其哈希、源码、输入和评估器。下列为历史入口，不能在当前 root 重复调用。

```bash
icme10 prepare gs delivery 0
icme10 probe gs delivery 0
cat "$M10/gs/delivery/probe/train.exit.json" "$M10/gs/delivery/probe/pass.json"
head -60 "$M10/gs/delivery/probe/activity.json"
icme10 prepare gs playground 0
icme10 prepare gs courtyard 0
icme10_freeze gs
icme10_reviewed gs
icme10_run gs delivery 0
icme10_run gs delivery 1
```

原始 A 数据采用 scalar 16 位逆深度，官方读取除以 65536，使用自己的 depth_params 标定。正式训练 seed 0/1/2、30k、原生 images_4、间隔 8 划分。gs 三场原始深度和相机已检查，不再生成先验。

## 3. AGS-Mesh 准备、预检和正式训练

本节方法键为 ags。训练器使用 ags-mesh，M8 的对齐 Z 深度和 DSINE 输入、深度权重 0.2、单目法线监督。3DGS 与 AGS 的深度预处理不同，按系统对照解释。每次一个 A800 任务。停止或完成当前 GPU 任务后再进入 AGS 预检。

### 3.1 容量与输入准备

使用相同 M10 根目录下的 ags 子目录，与 gs 输出独立。ags 会复制三场输入，并生成置信掩膜。先查原输入体积，数据盘应能容纳其副本、掩膜、预检模型和首个正式模型/评估峰值。若空间不足，先执行第 6 节。不要将所有 9 次输出体积视为仅 checkpoint 体积。

```bash
df -h "$M10"
du -sh /autodl-fs/data/icme_dn_inputs/{delivery,playground,courtyard}_xyfix
test ! -d "$M10/ags/delivery" && echo 'Delivery AGS 尚未准备'
```

准备 Delivery，一次即可。该步骤 CPU 生成 200 近邻法线估计掩膜，可能较慢，不做训练。

```bash
icme10 prepare ags delivery 0
cat "$M10/ags/delivery/split.json"
cat "$M10/ags/delivery/input/mask_counts.json"
du -sh "$M10/ags/delivery"
```

应有 38/6 划分。mask_counts 每图为有效深度数和通过一致性掩膜的像素数。PNG 0 表示保留，255 表示拒绝。采用相机系法线、20° 阈值，无效深度拒绝。coolermap 适配副本按训练/测试图名接入 confidence_filenames，不能只改成 ags-mesh 而不加载掩膜。此适配对单目 ETH3D 输入尚需下面 GPU 预检。

### 3.2 预检必须跨过第 7,000 步

AGS 到 7000 步后启用深度过滤，所以预检为 7052 步。会实际训练，输出在 ags/delivery/probe，独立于正式 seed0。

```bash
icme10 probe ags delivery 0
```

```bash
cat "$M10/ags/delivery/probe/train.exit.json"
cat "$M10/ags/delivery/probe/pass.json"
head -80 "$M10/ags/delivery/probe/activity.json"
tail -c 2000 "$M10/ags/delivery/probe/train.log"
df -h "$M10"
```

验收 exit=0、steps=7052、唯一 step-000007051.ckpt、配置 regularization_strategy=ags-mesh。activity 每行依次为步数、原有效深度数、被拒的有效深度数、置信度最小值、最大值。必须在 >=7000 步看到部分有效像素被拒，且非零监督和损失均有限。失败先定位，不能按测试效果修改阈值。7052 步预检输出仍是实验记录，不计入正式三种子。

### 3.3 其余输入与冻结

```bash
icme10 prepare ags playground 0 &&
icme10 prepare ags courtyard 0
```

```bash
cat "$M10/ags/playground/split.json" "$M10/ags/courtyard/split.json"
cat "$M10/ags/playground/input/mask_counts.json" "$M10/ags/courtyard/input/mask_counts.json"
icme10_freeze ags
cat "$M10/ags/commands.txt"
```

核对三场相机、mask、原始命令和数据哈希后确认冻结。每个方法只确认一次。

```bash
icme10_reviewed ags
```

### 3.4 AGS 正式九次，逐条执行

```bash
icme10_run ags delivery 0
```

完成首个正式模型后先测磁盘体积，再安排其余种子。steps=30000 对应 step-000029999.ckpt。

```bash
run="$M10/ags/delivery/seed0"
cat "$run/train.exit.json" "$run/pass.json"
cat "$run/scan.json" "$run/accepted.json"
du -sh "$run" "$run/model" "$run/export" "$run/rgb_native"
df -h "$M10"
```

```bash
icme10_run ags delivery 1
```

```bash
icme10_run ags delivery 2
```

```bash
icme10 summary ags delivery 0
cat "$M10/ags/delivery/summary.json"
```

```bash
icme10_run ags playground 0
```

```bash
icme10_run ags playground 1
```

```bash
icme10_run ags playground 2
```

```bash
icme10 summary ags playground 0
cat "$M10/ags/playground/summary.json"
```

```bash
icme10_run ags courtyard 0
```

```bash
icme10_run ags courtyard 1
```

```bash
icme10_run ags courtyard 2
```

```bash
icme10 summary ags courtyard 0
cat "$M10/ags/courtyard/summary.json"
find "$M10/ags" -name accepted.json -print
df -h "$M10"
```

## 4. 评估规范和单阶段补评

每方法九份 accepted.json、54 行阈值结果、48 个种子/测试图组合。全部相机 44/38/38，测试相机 6/5/5。统一表面反投影 stride=2、alpha>=0.5、长边上限1600，ETH3D 体素1cm，距离阈值1/2/5/10/20/50cm。A、C、F1 单位为%，RGB 用同版 PSNR/SSIM/LPIPS。AGS 先还原 Nerfstudio 变换，再作扫描。保存原生模型和 RGB，原生 mesh 如果另提取则单列。

一条组合命令成功后查看该 run 的 pass.json、scan.json、accepted.json、四个 exit.json。监控在 scene/gpu_seed*.csv。

如果训练成功而评估失败，不重训。先确认组合任务已经退出，指定真实方法、场景、种子。以下示例只设置变量，不执行工作。

```bash
method=gs
scene=delivery
seed=1
run="$M10/$method/$scene/seed$seed"
ls -lh "$run"
cat "$run/train.exit.json" "$run/pass.json"
ps -eo pid,args | grep -E '[t]rain.py|[n]s-train|[g]eometry_debug.py|[m]etrics.py'
```

只选择缺失或失败的阶段。日志采用拒绝覆盖模式，失败日志须先原地改名保存。不完整 export 或 rgb_native 目录也要单独留档再重试，否则存在旧产物冲突。scan/metrics 重试前不要删除成功模型。空间不足时留档也占空间，先用第6节释放可再生缓存。具体需改名的路径取决于哪一步失败，禁止对整个 seed 目录删除重跑。

```bash
icme10 scan "$method" "$scene" "$seed"
```

```bash
icme10 rgb "$method" "$scene" "$seed"
```

```bash
icme10 accept "$method" "$scene" "$seed"
cat "$run/accepted.json"
```

## 5. 空间不足时的决策顺序

|顺序|目标|前提|影响|
|---|---|---|---|
|1|已验收 run 的 export/<唯一运行目录>/*.npz 和 surface_samples.npy|保留最终模型、scan.json、surface_samples.ply 和 accepted.json|删除可再生逐相机深度/alpha 与重复数组，后续法线分析需重新导出|
|2|同一 run 的 surface_samples.ply 压缩存储|压缩后解压哈希与 scan.json 一致|保留点云内容，以后评分前解压|
|3|预检模型、失败重复输出|先留存预检/失败源码、输入、配置和日志，确认不再调试|可按其原命令再生成，但本手册不提供整目录盲删命令|
|4|已验收最终 ckpt 或 PLY|先在另一存储上校验同哈希完整副本|删除工作盘单个权重，后续补评需恢复|
|保留|相机、先验、掩膜、冻结清单、配置、训练日志、summary/scan/accepted、逐图指标、扫描参考、未完成权重|始终保留，或先另存再按具体用途处理|这些是追溯、复现或续训的依据|

当前 seed1 在跑，不能清理 seed1 或它共享的 input/code。旧 DN 12 个 ckpt 已删除，勿重复尝试。不要清理 /root/.cache/torch 下的网络权重、CUDA 扩展或当前 Pixi 环境。使用 du 查看真实输出峰值，不把临时盘与数据盘的余量相加后当作同一目录可用空间。

先查空间和实际目录体积。

```bash
df -h "$M10" /root/autodl-tmp /dev/shm
du -h --max-depth=3 "$M10" | sort -h | tail -30
ps -eo pid,etime,args | grep -E '[t]rain.py|[n]s-train|[g]eometry_debug.py|[m]etrics.py'
```
## 6. 清理命令，先预览再执行

以下定义函数只创建内存中的 Bash 函数，不删除文件。它仅处理当前 M10 目录内已验收的单个 seed，并验证模型哈希、扫描点云哈希和退出码。它不接受其他历史实验路径。模式 preview 为列出缓存，cache 为删除可再生成缓存，surface 为压缩点云后删除未压缩副本。每次指定一个 run。

```bash
icme10_space() (
 set -euo pipefail
 local method=$1 scene=$2 seed=$3 mode=$4
 [[ "$method" == gs || "$method" == ags ]]
 [[ "$scene" == delivery || "$scene" == playground || "$scene" == courtyard ]]
 [[ "$seed" =~ ^[012]$ ]]
 [[ "$mode" == preview || "$mode" == cache || "$mode" == surface ]]
 "$TP" -B - "$M10" "$method" "$scene" "$seed" "$mode" <<'PY'
from pathlib import Path
import sys,os,json,hashlib,gzip,shutil,time
root=Path(sys.argv[1]).resolve()
method,scene,seed,mode=sys.argv[2:]
run=(root/method/scene/('seed'+seed)).resolve()
assert root in run.parents and not run.is_symlink()
def read(p):return json.loads(p.read_text())
def digest(p,compressed=False):
    h=hashlib.sha256()
    with (gzip.open(p,'rb') if compressed else p.open('rb')) as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
    try:
        cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
    except (FileNotFoundError,PermissionError,ProcessLookupError):continue
    if str(run) in cmd and any(k in cmd for k in ['train.py','ns-train','geometry_debug.py','metrics.py','icme_m8_rgb.py']):
        raise RuntimeError('目标 run 仍有活动任务 '+cmd)
accepted=read(run/'accepted.json')
info=read(run/'pass.json')
model=Path(info['model'])
assert model.is_file() and digest(model)==info['sha']==accepted['model']
for stage in ['train','scan','rgb','metrics']:
    assert read(run/(stage+'.exit.json'))['exit']==0
scan=read(run/'scan.json')
exports=list((run/'export').glob('*/manifest.json'))
assert len(exports)==1
folder=exports[0].parent
surface=folder/'surface_samples.ply'
archive=folder/'surface_samples.ply.gz'
if surface.exists():
    assert digest(surface)==scan['surface']
else:
    assert archive.exists() and digest(archive,True)==scan['surface']
candidates=sorted(folder.glob('*.npz'))
if (folder/'surface_samples.npy').is_file():candidates.append(folder/'surface_samples.npy')
assert all(p.is_file() and not p.is_symlink() and p.parent==folder for p in candidates)
total=sum(p.stat().st_size for p in candidates)
print('可再生缓存 GiB',total/1024**3)
for p in candidates:print(p.stat().st_size,str(p))
if mode=='preview':raise SystemExit(0)
record={'run':str(run),'mode':mode,'free_before':shutil.disk_usage(root).free,'deleted':[]}
audit=run/('cleanup_'+mode+'_'+str(time.time_ns())+'.json')
def save():audit.write_text(json.dumps(record,indent=2))
save()
if mode=='cache':
    for p in candidates:
        item={'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)}
        record['deleted'].append(item)
        save()
        p.unlink()
elif mode=='surface':
    if not surface.exists():
        print('点云已压缩且哈希通过，无需重复处理')
    else:
        assert shutil.disk_usage(folder).free > surface.stat().st_size*1.1+64*1024**2, '压缩暂存空间不足'
        assert not archive.exists(), '已有压缩文件，请先检查其来源'
        with surface.open('rb') as src, gzip.open(archive,'xb',compresslevel=3) as dst:
            shutil.copyfileobj(src,dst,4*1024**2)
        assert digest(archive,True)==scan['surface']
        record['archive']={'path':str(archive),'sha256':digest(archive),'raw_sha256':scan['surface']}
        record['deleted'].append({'path':str(surface),'bytes':surface.stat().st_size,'sha256':scan['surface']})
        save()
        surface.unlink()
os.sync()
record['free_after']=shutil.disk_usage(root).free
record['freed_bytes']=record['free_after']-record['free_before']
save()
print(json.dumps(record,indent=2))
PY
 df -h "$M10"
)
```

当前 Delivery seed0 已完成，可先预览。若执行前它已进入额外分析任务则先等待分析结束。其他 run 同理，换参数即可。

```bash
icme10_space gs delivery 0 preview
```

确认删除对象为该模型的逐视角缓存和重复 NPY 后执行。

```bash
icme10_space gs delivery 0 cache
```

如还不够，将它的点云无损压缩存储。解压校验成功后仅删除原始 PLY。模型、RGB 和指标继续保留。

```bash
icme10_space gs delivery 0 surface
```

AGS 已完成的 run 同样适用，未完成时函数会拒绝。以下仅为之后的例子，现在不要运行。

```bash
icme10_space ags delivery 0 preview
icme10_space ags delivery 0 cache
icme10_space ags delivery 0 surface
```

压缩点云将来需要恢复时，指定实际 run。命令在新文件名不存在时解压，校验与 scan.json 一致后才可使用。不要在空间不足时恢复。

```bash
method=gs
scene=delivery
seed=0
run="$M10/$method/$scene/seed$seed"
"$TP" -B - "$run" <<'PY'
from pathlib import Path
import sys,json,gzip,hashlib,shutil
run=Path(sys.argv[1])
folder,=[p.parent for p in (run/'export').glob('*/manifest.json')]
src=folder/'surface_samples.ply.gz';dst=folder/'surface_samples.ply'
assert not dst.exists()
with gzip.open(src,'rb') as a, dst.open('xb') as b:shutil.copyfileobj(a,b,4194304)
h=hashlib.sha256()
with dst.open('rb') as f:
    for b in iter(lambda:f.read(4194304),b''):h.update(b)
assert h.hexdigest()==json.loads((run/'scan.json').read_text())['surface']
print('恢复并校验通过',dst)
PY
```

## 7. 仍然不足时，将最终模型移到独立存储再释放工作盘

先准备另一真实存储路径，保留该盘可访问性。不要把 /autodl-fs/data 内另一个目录当作新增容量。以下只处理一个已验收的最终权重，保留配置、日志、指标、RGB 和扫描点云。未备份时不执行删除。如果以后决定无备份删除新模型，需要接受重新训练的成本，并重新明确删除范围；旧 DN 的授权不自动扩展到新模型。

先交互选择当前已完成的方法、场景、种子和实际备份盘。

```bash
read -r -p '方法 gs 或 ags ' method
read -r -p '场景 delivery/playground/courtyard ' scene
read -r -p '种子 0/1/2 ' seed
read -r -p '另一存储的绝对路径 ' backup
export method scene seed backup
df -h "$M10" "$backup"
```

单文件复制和校验，不删除原文件。失败保留原模型。

```bash
"$TP" -B - "$M10" "$method" "$scene" "$seed" "$backup" <<'PY'
from pathlib import Path
import sys,json,hashlib,shutil
root=Path(sys.argv[1]).resolve()
method,scene,seed=sys.argv[2:5]
assert method in ['gs','ags'] and scene in ['delivery','playground','courtyard'] and seed in ['0','1','2']
run=root/method/scene/('seed'+seed)
info=json.loads((run/'pass.json').read_text())
ok=json.loads((run/'accepted.json').read_text())
src=Path(info['model'])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
assert sha(src)==info['sha']==ok['model']
destroot=Path(sys.argv[5]).resolve()
assert destroot.is_dir() and destroot!=root and root not in destroot.parents
assert shutil.disk_usage(destroot).free>src.stat().st_size+1024**3
dst=destroot/('M10_'+method+'_'+scene+'_seed'+seed+'_'+info['sha'][:12]+src.suffix)
with src.open('rb') as a,dst.open('xb') as b:shutil.copyfileobj(a,b,4194304)
assert sha(dst)==info['sha']
(run/'model_backup.json').write_text(json.dumps({'source':str(src),'backup':str(dst),'sha256':info['sha'],'bytes':src.stat().st_size},indent=2))
print('备份验证成功，原模型尚未删除',dst)
PY
```

确认备份可持续访问后，以下会删除工作盘的单个最终权重。它再次校验两份文件。整个模型目录、相机和配置都不会删除。只能用于没有活动任务的已验收 run。

```bash
"$TP" -B - "$M10" "$method" "$scene" "$seed" <<'PY'
from pathlib import Path
import sys,json,hashlib,shutil,os
root=Path(sys.argv[1]).resolve()
m,s,i=sys.argv[2:]
assert m in ['gs','ags'] and s in ['delivery','playground','courtyard'] and i in ['0','1','2']
run=root/m/s/('seed'+i)
info=json.loads((run/'pass.json').read_text())
ok=json.loads((run/'accepted.json').read_text())
j=json.loads((run/'model_backup.json').read_text())
src=Path(j['source']).resolve();dst=Path(j['backup']).resolve()
assert run.resolve() in src.parents and src!=dst and not src.is_symlink()
assert str(src)==info['model'] and j['sha256']==info['sha']==ok['model']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
assert sha(src)==sha(dst)==j['sha256']
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
    try:cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
    except (FileNotFoundError,PermissionError,ProcessLookupError):continue
    assert not (str(run) in cmd and any(k in cmd for k in ['train.py','ns-train','geometry_debug.py','metrics.py','icme_m8_rgb.py'])), '目标仍有活动任务'
before=shutil.disk_usage(root).free
n=src.stat().st_size
src.unlink()
os.sync()
j['removed_source']=True
j['freed_file_bytes']=n
j['free_after']=shutil.disk_usage(root).free
j['free_before']=before
(run/'model_backup.json').write_text(json.dumps(j,indent=2))
print(json.dumps(j,indent=2))
PY
df -h "$M10"
```

以后补评前恢复至 pass.json 的原路径，确认备份摘要后复制。若删除后只做 summary，汇总不依赖权重，但必须保留 accepted.json 和三场 inputs/code 清单。

## 8. 元数据小包、完整归档和回填论文

元数据小包不含数据、checkpoint、点云和 RGB PNG，适合每完成一场就取回。命令保留所有 JSON、YAML、日志、CSV、文本与 Bash/Python 源码。工具 KIT 包括现场日志解析修复，必须一起归档。

```bash
(
 set -euo pipefail
 meta=$(mktemp /root/autodl-tmp/M10_metadata_XXXXXXXX.tar.gz)
 "$TP" -B - "$M10" "$KIT" "$meta" <<'PY'
from pathlib import Path
import sys,tarfile,hashlib
root,kit,out=map(Path,sys.argv[1:])
with tarfile.open(out,'w:gz') as t:
    for base,prefix in [(root,'runs'),(kit,'tools')]:
        for p in base.rglob('*'):
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in ['.json','.yml','.yaml','.log','.csv','.txt','.py','.bash']:
                t.add(p,arcname=str(Path(prefix)/p.relative_to(base)))
h=hashlib.sha256()
with out.open('rb') as f:
    for b in iter(lambda:f.read(4194304),b''):h.update(b)
Path(str(out)+'.sha256').write_text(h.hexdigest()+'  '+out.name+'\n')
print(out)
print(h.hexdigest())
PY
)
```

本地 PowerShell 下载时交互填上刚打印出的远端绝对路径，命令中不含示例占位符。下载后比较远端打印的 SHA-256。原始数据、权重、PLY 和 PNG 如需完整离线恢复，必须另做完整备份。

```powershell
Set-Location D:/TAGSs/TAGSs_core
$remoteFile=Read-Host '远端元数据 tar.gz 的绝对路径'
$localDir='output/icme2027_first_draft/M10_new_records'
New-Item -ItemType Directory -Force $localDir | Out-Null
scp -P 38636 -i "$HOME/.ssh/id_ed25519_tags_autodl_20261112" -o IdentitiesOnly=yes -o UserKnownHostsFile=output/tags_architecture_ablation_20261111/autodl_38636_known_hosts -o StrictHostKeyChecking=yes "root@connect.nma1.seetacloud.com:$remoteFile" $localDir
Get-FileHash (Join-Path $localDir (Split-Path $remoteFile -Leaf))
```

每方法每场三份 accepted.json 齐全后使用 summary.json 回填论文。报告原始三种子、均值、样本标准差与新增方法减 Fixed 的配对差。保留 DN 和 DSINE 有利结果、不利的完整率变化、不同先验和训练器的差异。未完成 AGS 预检前不能写“过滤已生效”。最后按正式投稿模板复排，保留完整证据并说明阶段独立性。
