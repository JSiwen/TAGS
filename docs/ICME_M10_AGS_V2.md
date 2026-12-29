# M10-B · AGS-Mesh 单目适配版方向复核与第二批命令

2026-12-29。第一批 GS 和 AGS 各 9 个正式模型均已完成训练、扫描和 RGB 评估。保留 GS。第一批 AGS 的筛选方向相反，只能作为诊断。新批仅用于需要有效外部对照的论文版本。当前未启动新训练。

## 1　先选定协议

对 104 张训练图按横纵 16 像素抽样，657,410 个解码 DSINE 法线与相机到像素的射线点积均为正。第一批 Open3D 邻域法线朝向相机，20° 比较时直接使用原 DSINE。旧版日志在三场的平均有效深度保留率均小于 0.05%。V2 只在掩膜计算中取反 DSINE 向量，等价于把邻域法线转向外侧。不得改动正常监督输入 PNG、训练器的 normal_format、阈值、近邻数、深度尺度或测试划分。先审查轴向与训练图，不能按测试 F1 选择符号。

|训练图|旧掩膜保留|统一方向后保留|有效深度|
|---|---:|---:|---:|
|Delivery 0676|0|1,230,844|1,604,768|
|Playground 0568|570|780,071|1,385,365|
|Courtyard 0287|232|1,339,244|1,603,733|

只复算了每场按文件名排序的第一张训练图，旧掩膜在有效区域逐像素一致。三图结果用于检查实现。新的三场全量掩膜、GPU 预检与正式结果均待测。法线损失自身的向量约定需从真实加载器与渲染器再确认，不能从此表推出。

## 2　AutoDL Bash · 新建独立目录，CPU

从同一实例已核对的 12 月 28 日工具副本构造新版本。使用同一个 Bash 会话，每块成功后再执行下一块。先看可写挂载、GPU 和已有进程。数据盘审计时仅余约 35 GiB，临时盘约 12 GiB。不能假定可存下九份权重、输入、转换点云和中间缓存。优先选能保留整批的扩容盘。首次 probe 和正式 seed 0 后各实测一次空间，再决定后续是否可继续。不要清理旧证据。

~~~bash
df -h /autodl-fs/data /root/autodl-tmp /dev/shm
nvidia-smi
ps -eo pid,etime,args | grep -E '[n]s-train|[g]eometry_debug|[i]cme_m10.py' || true
read -r -p '输入容量已核实的可写挂载目录绝对路径 ' STORE
[[ "$STORE" = /* && "$STORE" != *" "* && -d "$STORE" && -w "$STORE" ]] &&
M10=$(mktemp -d "$STORE/icme_ags_v2_XXXXXXXX") &&
export M10 && printf 'M10=%s\n' "$M10"
~~~

以下只复制六个指定文件，在新目录内生成启动脚本。哈希不符就停，不能直接用旧版 icme10_run。

~~~bash
(
 set -euo pipefail
 src=/autodl-fs/data/icme_m10_tools_restore_20261228
 cd "$src"
 sha256sum -c SHA256SUMS
 dest="${M10:?}/kit"
 mkdir "$dest"
 cp icme_m10.py icme_m10.bash icme_m8_scan.py icme_m8_rgb.py ICME_plan_20261218.json fixed.json "$dest/"
 cd "$dest"
 /root/miniconda3/envs/TAGS/bin/python - icme_m10.py <<'PY'
import hashlib,sys
from pathlib import Path
p=Path(sys.argv[1])
raw=p.read_bytes()
if hashlib.sha256(raw).hexdigest()!="cdd86315e781c0cf620823fd29a56cf98103d43b2260322b33b040a3239c793e":
    raise SystemExit("unexpected launcher")
s=raw.decode()
def change(old,new):
    global s
    if s.count(old)!=1: raise SystemExit(old)
    s=s.replace(old,new)
change("        target = normal[good]", """        # V2: align the depth normal with the outward DSINE convention.
        # Only the gate changes. Keep the original supervision tensor intact.
        outward = (normal[good] * xyz).sum(1) > 0
        check(outward.mean() > 0.5, "unexpected normal orientation " + stem)
        target = -normal[good]""")
change('    save(data / "mask_counts.json", summary)', '''    save(data / "mask_counts.json", summary)
    for n in sorted(set(names) - set(names[::8])):
        a, b = summary[n]
        check(0 < b < a, "inspect mask " + n)
    print("V2 mask fractions", {k: round(b / max(a,1), 5) for k,(a,b) in summary.items()})''')
change('        save(run / "activity.json", audit)', '''        save(run / "activity.json", audit)
        if m == "ags":
            check(audit and int(audit[0][0]) == 7000, "missing gate")
            check(max(int(x[0]) for x in audit) >= (7050 if act == "probe" else 29000), "short log")
            check(all(0 < int(x[2]) < int(x[1]) and float(x[3]) == 0 and float(x[4]) == 1
                      for x in audit), "inspect degenerate filter")
            print("V2 logged retained fraction", 1 - sum(int(x[2]) for x in audit)/sum(int(x[1]) for x in audit))''')
compile(s,str(p),"exec")
p.write_bytes(s.encode())
print(hashlib.sha256(p.read_bytes()).hexdigest())
PY
 cat > SHA256SUMS <<'HASH'
a3407454af4bc0f6055895a6614548c910f01169215bb05234617ef0acccc127  icme_m10.py
da40ba298353c3c3dc45cc1af7324bfb8313e0e9403282ea8ded8d700fb61a91  icme_m10.bash
c518335b999c4dc745193820d46c2cbcfd24db516685a05b841162540de7c6ec  icme_m8_scan.py
0934a7208289c784fd4caf960afb8868d96dc0a8e94d612cbda256c4927988c5  icme_m8_rgb.py
c273b347b14bdb5483af60a1ae7d0c9d7d5b37664537b69339ee30205938695f  ICME_plan_20261218.json
80970cc081293325ab53316f478a52a7d579c5276b08d7558f2d0c674b77f8de  fixed.json
HASH
 sha256sum -c SHA256SUMS
)
~~~

## 3　恢复环境并准备输入，CPU

断线后先用打印的路径恢复 M10，执行环境块，跳过成功步骤。准备使用 Pixi 的 Open3D 和 CPU 生成全分辨率掩膜，每张取 200 近邻，有一定耗时。三个场景逐一完成。

~~~bash
if [[ -z "${M10:-}" ]]; then read -r -p 'V2 的 M10 绝对路径 ' M10; fi
export M10 CUDA_VISIBLE_DEVICES=0
(cd "${M10:?}/kit" && sha256sum -c SHA256SUMS &&
 echo 'a3407454af4bc0f6055895a6614548c910f01169215bb05234617ef0acccc127  icme_m10.py' | sha256sum -c -) &&
source "$M10/kit/icme_m10.bash" &&
test -x "$DP" && test -x "$TP" &&
"$DP" -c 'import torch,open3d; print(torch.__version__,torch.version.cuda,open3d.__version__)' &&
"$DN/.pixi/envs/default/bin/ns-train" ags-mesh --help > "$M10/ags-help.txt"
~~~

~~~bash
icme10 prepare ags delivery 0
~~~

~~~bash
icme10 prepare ags playground 0
~~~

~~~bash
icme10 prepare ags courtyard 0
~~~

逐图比对旧输入与源码。脚本将空保留或完全不筛选视作需人工检查的异常，属于本次预检规则。检查掩膜预览与保留分布，尤其是极端视图。保留率无预设优化目标。

~~~bash
"$TP" - "$M10" <<'PY'
from pathlib import Path
import json,sys,statistics
old=Path('/autodl-fs/data/icme_m10_A_ready_20261226/ags')
new=Path(sys.argv[1])/'ags'
read=lambda p:json.loads(p.read_text())
for s,n in [('delivery',1230844),('playground',780071),('courtyard',1339244)]:
    a,b=old/s,new/s
    assert read(a/'split.json')==read(b/'split.json')
    for f in ['code.json','inputs.json']:
        def normalized(r):
            return {str(Path(k).relative_to(r)):v for k,v in read(r/f).items() if '/depth_normals_mask/' not in k}
        assert normalized(a)==normalized(b), (s,f)
    names=read(b/'split.json')['train']
    counts=read(b/'input/mask_counts.json')
    assert counts[names[0]][1]==n, (s,names[0],counts[names[0]])
    rates=[counts[x][1]/counts[x][0] for x in names]
    print(s,len(names),min(rates),statistics.median(rates),max(rates))
    assert 0<min(rates)<=max(rates)<1
PY
~~~

## 4　单卡预检，确实会训练 7,052 步

在确认没有其他任务占用且空间足够后才执行。先查看参数，随后逐块运行。检查实际加载的 normal_format、正反面朝向和 confidence。PNG 为 0 时保留，为 255 时舍弃。对正面平面核对渲染法线及监督方向，查 7,000 前后损失和有限性。记录含评估调用的抽样，不能当作每个训练步的统计。若信号仍退化、梯度或损失异常，停止正式队列，先核对转换。

~~~bash
icme10 preview ags delivery 0
df -h "$M10" /root/autodl-tmp
nvidia-smi
~~~

~~~bash
icme10 probe ags delivery 0
~~~

~~~bash
(
 set -eu
 cd "$M10/ags/delivery/probe"
 cat train.exit.json pass.json
 grep 'M10_FILTER' train.log | tail -8
 grep -nE 'normal_format|normal_supervision|regularization_strategy|depth_lambda|normal_lambda' model/*/*/*/config.yml
 "$TP" - <<'PY'
import json
a=json.load(open('activity.json'))
assert json.load(open('pass.json'))['steps']==7052 and json.load(open('train.exit.json'))['exit']==0
assert min(int(x[0]) for x in a)==7000 and max(int(x[0]) for x in a)>=7050
print(len(a),1-sum(int(x[2]) for x in a)/sum(int(x[1]) for x in a))
PY
 du -sh "$M10"
 df -h "$M10"
)
~~~

## 5　先冻结，再逐项验收

~~~bash
icme10_freeze ags
~~~

人工核对 9 行参数，3 场 × seed 0/1/2，30,000 步，单目深度 0.2，DSINE 0.1，原始协议不变。保留 freeze.sha256、命令、代码摘要、环境和预检记录，确认后再签认一次。

~~~bash
icme10_reviewed ags
~~~

每行独立。一次仅选一行。每行依次执行 train、scan、rgb 和 accept。跑完先执行下一节核对，再进行下一行。不可对旧 M10 目录调用。

~~~bash
icme10_run ags delivery 0
icme10_run ags delivery 1
icme10_run ags delivery 2
icme10_run ags playground 0
icme10_run ags playground 1
icme10_run ags playground 2
icme10_run ags courtyard 0
icme10_run ags courtyard 1
icme10_run ags courtyard 2
~~~

## 6　每次验收、补评与归档

~~~bash
read -r -p '已完成场景 delivery/playground/courtyard ' scene
read -r -p '已完成种子 0/1/2 ' seed
(
 set -eu
 [[ "$scene" =~ ^(delivery|playground|courtyard)$ && "$seed" =~ ^[012]$ ]]
 cd "${M10:?}/ags/$scene/seed$seed"
 "$TP" - <<'PY'
from pathlib import Path
import json,hashlib
j=lambda f:json.loads(Path(f+'.json').read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(8388608),b''): h.update(chunk)
    return h.hexdigest()
for name in ['train','export','scan','rgb','metrics']:assert j(name+'.exit')['exit']==0
p=j('pass')
assert p['steps']==30000 and p['sha']==j('accepted')['model']==sha(p['model'])
assert j('rgb_native/parser_split')['step']==29999
assert j('rgb_native/parser_split')['test']==j('../split')['test']
z=j('scan')
assert [x[0] for x in z['rows']]==[.01,.02,.05,.1,.2,.5]
ply,=Path('export').glob('*/surface_samples.ply')
assert sha(ply)==z['surface']
print(j('accepted'),z['gaussians'])
PY
 du -sh . "$M10/ags/$scene/input"
 df -h "$M10" /root/autodl-tmp
)
~~~

每次另存激活日志、完整命令、监控、模型、表面、配置、相机及逐图结果。建议在独立挂载上留完整副本，校验后再决定空间管理。下段按刚验收的场景与种子操作。保留输入与工具才能还原训练条件。

~~~bash
(
 set -euo pipefail
 read -r -p '独立备份盘的现有目录绝对路径 ' backup
 [[ "$backup" = /* && -w "$backup" && -d "$backup" ]]
 [[ "$scene" =~ ^(delivery|playground|courtyard)$ && "$seed" =~ ^[012]$ ]]
 cd "${M10:?}"
 test "$(stat -c %d .)" != "$(stat -c %d "$backup")"
 target=$(mktemp -d "$backup/ags_v2_${scene}_${seed}_XXXXXXXX")
 printf '%s\n' "$target"
 items=(kit "ags/$scene/seed$seed" "ags/$scene/input" "ags/$scene/code" "ags/$scene/"*.json "ags/$scene/gpu_seed${seed}_"*.csv ags/{freeze.sha256,commands.txt,reviewed.txt} ags/delivery/probe)
 find "${items[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > "$target/files.sha256"
 tar -cf "$target/run.tar" "${items[@]}"
 cd "$target"
 sha256sum run.tar > run.tar.sha256
 sha256sum -c run.tar.sha256
 tar -tf run.tar > inventory.txt
)
~~~

备份仅限有权保存的私有存储。异地恢复后从解包根目录运行 `sha256sum -c /实际备份目录/files.sha256` 验证内容，收集完整三场目录方可复用冻结清单。若训练成功、评估失败，先核对模型哈希，保留失败产物到独立目录。只执行缺失阶段，已有同名输出会冲突。先设 scene 和 seed，以下同样逐行选用。

~~~bash
icme10 scan ags "${scene:?}" "${seed:?}"
icme10 rgb ags "${scene:?}" "${seed:?}"
icme10 accept ags "${scene:?}" "${seed:?}"
~~~

同一场景 3 个 accepted.json 通过后再汇总。检查六阈值、A/C/F1、三项 RGB、法线/深度有效性、训练耗时、高斯数与同种子差。三个种子的样本标准差使用 n−1。第一批诊断结果禁止混入。

~~~bash
icme10 summary ags delivery 0
icme10 summary ags playground 0
icme10 summary ags courtyard 0
~~~
