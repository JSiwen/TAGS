# ICME 2027 新增几何监督对照计划

> **2026-12-29 更新**　GS-D 和 AGS 各九次均已评测。旧 AGS 掩膜方向不一致，第一批仅作诊断。请使用[独立目录的方向修正与验收命令](ICME_M10_AGS_V2.md)。以下为历史快照，旧版启动器、空间和待办状态均需重新核对。

2026-12-26 · RQ6 扩展，代号 M10。所有新结果均待测。保留已经完成的 DN-Splatter、Depth、Fixed 和 DSINE，现有 3DGS 无深度行也保留。

本轮已验证远端 gs 和 ags 帮助入口、三场数据文件名与本地命令生成。工具尚未在 GPU 上执行预检或正式训练。P2、P3 的命令为上游适配参考。

## 1. 冻结问题与预算

|批次|新增对照|问题与比较对象|本次排期|
|---|---|---|---|
|P1a · gs|[Graphdeco 深度正则化](https://github.com/graphdeco-inria/gaussian-splatting#depth-regularization)，本机相机与种子适配版|与 Fixed、Depth 共用原始 16 位单目逆深度，独立拟合深度参数。检验跨训练器的差距。仅 Depth 对 Fixed 可用于同配方增量解释。|先 100 步预检，再 9 次|
|P1b · ags|[AGS-Mesh](https://github.com/maturk/dn-splatter#usage)，ETH3D 单目输入适配版|以已有 DN-Splatter 为近邻对照，比较过滤策略与完整系统相对 Fixed 的表现。沿用 M8 的对齐单目深度和 DSINE，不与 gs 共用深度。|先 7,052 步预检，再 9 次|
|P2|[2DGS](https://github.com/hbb1/2d-gaussian-splatting)、[PGSR](https://github.com/zju3dv/PGSR)|无外部法线目标的表示与内部一致性比较。先核对无界深度、曝光和深度过滤。|各 1 次适配，通过后各 9 次|
|P2 独立|[DNGaussian](https://github.com/Fictionarry/DNGaussian)|全局与局部深度归一化。稀疏划分须另配同视角 Fixed。|先做官方样例，不计入 18 次|
|P3|[RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS)|光栅化深度和法线一致性。|1 次适配，通过后 9 次|

**当前主计划为 18 次 30k 正式训练，外加两次预检，共 547,152 个名义迭代。** P2/P3 是有条件的扩展。Electro 先追溯法线 X 符号，Terrains 先核对选型历史。如决定纳入，必须在看新增结果前独立登记协议，每场每方法另加 3 次。旧 M8 无须重训。

AutoDL 38636 实查为 A800 80 GB，检查时显存使用 0 MiB。数据盘余约 3.0 GiB，临时盘约 3.3 GiB。**当前停在资源检查。** 可以上传小工具和预览命令。准备大输入或启动训练前需扩容或挂载独立可写盘。不要覆盖旧数据。容量应包含输入副本、环境、模型、日志、PLY、逐图输出和下一次峰值。第一份正式模型完成后用实际占用估算后续空间。

## 2. 部署和盘点

以下路径与 12 月 26 日实例对应。仅使用可信输入与 checkpoint。先在本地 PowerShell 项目根目录执行。已有配套工具压缩包时可以跳过第一行打包。脚本打包依赖当前论文目录下的原冻结计划及 M8 配对表。

~~~powershell
python scripts/package_icme_m10.py
$kit='output/icme2027_first_draft/ICME_M10_tools.tar.gz'
Get-FileHash $kit
scp -P 38636 -i "$HOME/.ssh/id_ed25519_tags_autodl_20261112" -o IdentitiesOnly=yes -o UserKnownHostsFile=output/tags_architecture_ablation_20261111/autodl_38636_known_hosts -o StrictHostKeyChecking=yes $kit root@connect.nma1.seetacloud.com:/root/autodl-tmp/ICME_M10_tools.tar.gz
~~~

其余命令均在 AutoDL Bash 中运行。下段只查资源、解包并加载函数。核对上传前后哈希。后续每个代码块依赖本会话的环境变量。

~~~bash
date -u
nvidia-smi
df -h /autodl-fs/data /root/autodl-tmp /dev/shm
ps -eo pid,etime,args | grep -E '[n]s-train|[t]rain.py|[g]eometry_debug.py'
pkg=/root/autodl-tmp/ICME_M10_tools.tar.gz
sha256sum "$pkg"
toolsdir=$(mktemp -d /root/autodl-tmp/m10_tools_XXXXXXXX) &&
tar -xzf "$pkg" -C "$toolsdir" &&
(cd "$toolsdir" && sha256sum -c SHA256SUMS) &&
source "$toolsdir/icme_m10.bash"
echo "$KIT"
~~~

选择扩容后的根目录。若选择另挂磁盘，输入实际挂载路径。记下打印出的 KIT 和 M10。目录名不能包含空格。

~~~bash
read -r -p '实验存储根目录绝对路径 ' storage
test -d "$storage" && test -w "$storage" && df -h "$storage" &&
export M10="$(mktemp -d "$storage/icme_m10_XXXXXXXX")"
printf 'source %q/icme_m10.bash\nexport M10=%q\n' "$KIT" "$M10"
~~~

断线后仅恢复已有会话，按上面打印的两行执行。也可使用以下交互命令。

~~~bash
read -r -p '原 KIT 路径 ' oldkit
read -r -p '原 M10 路径 ' oldout
test -d "$oldout" && source "$oldkit/icme_m10.bash" && export M10="$oldout"
~~~

记录源码、环境、许可证与命令行。gs 预期提交 d8ded116e5a93415fa1aee131ba461290c30f8fa，工作树补丁摘要 28c3542c18f1c1f866e3ac298a7aa9c7fca76685bbb992ed5c7e2502631e6bca。本机为实验快照，不能声称与上游 HEAD 一致。DN 安装树缺 Git 元数据，保留源码哈希和 lock。核实使用条款后仅在许可范围内运行和分发。

~~~bash
(
 set -euo pipefail
 G=/autodl-fs/data/tags_architecture_ablation_20261112/3dgs_seeded
 C=/autodl-fs/data/tags_architecture_ablation_20261112/code
 mkdir "$M10/audit"
 cd "$M10/audit"
 nvidia-smi > gpu.txt
 for r in "$G" "$C"; do
   git -C "$r" rev-parse HEAD
   git -C "$r" status --short
   git -C "$r" diff HEAD | sha256sum
 done | tee revisions.txt
 git -C "$G" diff HEAD > gs.patch
 git -C "$C" diff HEAD > eval.patch
 sha256sum "$DN"/{pixi.lock,pyproject.toml,LICENSE} "$G"/LICENSE* "$C"/{metrics.py,scripts/geometry_debug.py} > files.sha256
 find "$DN/dn_splatter" -name '*.py' -print0 | sort -z | xargs -0 sha256sum >> files.sha256
 "$GP" -m pip freeze > gs.txt
 "$TP" -m pip freeze > tags.txt
 "$DP" -m pip freeze > ags.txt
 "$GP" "$G/train.py" --help > gs_help.txt
 export PATH="$DN/.pixi/envs/default/bin:$CUDA_HOME/bin:$PATH"
 "$DN/.pixi/envs/default/bin/ns-train" ags-mesh coolermap --help > ags_help.txt
)
~~~

预览全部命令，不产生训练输出。若 CLI 缺少参数、模型插件未注册、源码或扫描路径不同，先解决对应差异再继续。

~~~bash
for method in gs ags; do
 for scene in delivery playground courtyard; do
  for seed in 0 1 2; do icme10 preview "$method" "$scene" "$seed"; done
 done
done
~~~

## 3. 一次只做一个方法的预检

顺序为 gs 完成第 3 至 6 节，然后 ags 重走第 3 至 6 节。工具在新目录写入源码副本，原有训练器保持原样。用下面命令选择一次方法。

~~~bash
read -r -p '输入 gs 或 ags ' method
[[ "$method" == gs || "$method" == ags ]]
~~~

先准备 Delivery Area。gs 调用原版入口 utils/make_depth_scale.py，拟合结果写到隔离的 sparse/0/depth_params.json。ags 准备会在 CPU 端使用 Open3D，逐像素 200 近邻估计较慢。

~~~bash
time icme10 prepare "$method" delivery 0
cat "$M10/$method/delivery/split.json"
du -sh "$M10/$method/delivery"
if [[ "$method" == gs ]]; then
 cat "$M10/gs/delivery/input/sparse/0/depth_params.json"
else
 cat "$M10/ags/delivery/input/mask_counts.json"
fi
~~~

检查 38/6，测试相机编号为 0675、0683、0691、0699、0707、0715。保持原图与逐相机内参，采样使用 images_4 的原生尺寸。只按接口正确性作决定。

- gs 使用 scalar 下 16 位逆深度。核对读入值、除数 65536、scale、offset、深度门控和零值区域。保留上游无效值处理，在日志说明差异。检测到 8 位截断、相机错配或异常量纲时停止。活动日志依次为步数、相机、加载后最小值、最大值、掩膜和、未加权损失。
- ags 使用 M8 的 sparse_4_xyfixed、已对齐 Z 深度和相机系 DSINE。在相机系使用像素中心、200 近邻、朝相机定向与 20° 阈值，PNG 0 表示保留、255 表示拒绝。无效深度拒绝。与仓库传感器数据脚本的区别为单目输入、逐相机 K、有效点集合与无损 PNG。现有 coolermap 没有 load-depth-confidence-masks 参数，工具在副本中按划分后图名挂接 confidence_filenames。核对相机轴向和 normal_format，若出现全拒绝或全保留，需要解释原因。过滤日志依次为步数、原有效数、被拒有效数、置信度最小值和最大值。

单卡预检会实际执行短训练。仅在空间充足后运行。要求 gs 至少出现一个有效非零深度损失，ags 在第 7000 步后看到有效像素部分被过滤，且模型保存成功。检查 loss、正常退出、可用深度与法线数值，禁止根据测试得分改阈值。预检失败保留本次目录，修改后换新根目录。

~~~bash
icme10 probe "$method" delivery 0 &&
cat "$M10/$method/delivery/probe/pass.json" &&
head -45 "$M10/$method/delivery/probe/activity.json"
tail -c 1200 "$M10/$method/delivery/probe/train.log"
~~~

## 4. 补齐输入并冻结

~~~bash
time icme10 prepare "$method" playground 0 &&
time icme10 prepare "$method" courtyard 0 &&
cat "$M10/$method/"{playground,courtyard}/split.json &&
icme10_freeze "$method"
~~~

Playground 测试编号 0567、0575、0583、0591、0599，Courtyard 为 0286、0294、0302、0310、0318。各 33/5。复核九行预览、代码与输入哈希、划分、校准或掩膜，确定配置后才记录验收。此命令不会训练。

~~~bash
icme10_reviewed "$method"
~~~

## 5. 正式运行与验收

每个命令在单卡前台顺序执行训练、几何、RGB 和验收。先单独做 Delivery seed 0，检查最终模型、真实加载的相机和评估，再按表逐行执行。一行出错就停。勿把 18 行拼成无条件队列。

|顺序|场景|种子|gs 命令|ags 命令|
|---|---|---|---|---|
|1|delivery|0|`icme10_run gs delivery 0`|`icme10_run ags delivery 0`|
|2|delivery|1|`icme10_run gs delivery 1`|`icme10_run ags delivery 1`|
|3|delivery|2|`icme10_run gs delivery 2`|`icme10_run ags delivery 2`|
|4|playground|0|`icme10_run gs playground 0`|`icme10_run ags playground 0`|
|5|playground|1|`icme10_run gs playground 1`|`icme10_run ags playground 1`|
|6|playground|2|`icme10_run gs playground 2`|`icme10_run ags playground 2`|
|7|courtyard|0|`icme10_run gs courtyard 0`|`icme10_run ags courtyard 0`|
|8|courtyard|1|`icme10_run gs courtyard 1`|`icme10_run ags courtyard 1`|
|9|courtyard|2|`icme10_run gs courtyard 2`|`icme10_run ags courtyard 2`|

以下是拆分命令，用于手动分步或定位首次未完成环节。已成功的步骤应跳过。命令拒绝覆盖同名日志，重试前先归档并隔离对应失败阶段目录或文件，保留成功权重和上游收据。

~~~bash
scene=delivery
seed=0
run="$M10/$method/$scene/seed$seed"
icme10 train "$method" "$scene" "$seed"
~~~

~~~bash
cat "$run/train.exit.json" "$run/pass.json"
icme10 scan "$method" "$scene" "$seed" && cat "$run/scan.json"
~~~

~~~bash
icme10 rgb "$method" "$scene" "$seed" &&
icme10 accept "$method" "$scene" "$seed" &&
cat "$run/accepted.json"
~~~

- 训练成功必须有退出码 0、有效监督、模型 SHA-256。gs 看 iteration_30000，ags 看 step-000029999。记录真实优化器行为，实际优化器更新次数和算力可能不同。
- 统一扫描使用冻结的 TAGS 渲染器。gs 直接读 PLY，ags 反变换中心、旋转和对数尺度。检查相机 44/38/38、长边上限 1600、步长 2、alpha ≥ 0.5、1 cm 体素和 1/2/5/10/20/50 cm 的 A、C、F1。主表为 2 cm 百分数。逐行复算调和均值。使用原生 checkpoint 输出测试 RGB，配对 GT 后同一 metrics.py 计算 PSNR、SSIM、LPIPS。原生 mesh 不纳入该表。
- 归档前核对实际命令和配置、点数、分辨率、耗时、显存和异常。每场景的三个种子都需通过。Depth、DSINE、Fixed 仍引用主表，外部配对差定义为新增方法减 Fixed。原 DN 的 Electro 继续暂列。当前只安排扫描几何和 RGB，不推断新增方法的扫描法线角度。

## 6. 每个方法汇总与归档

~~~bash
for scene in delivery playground courtyard; do
 icme10 summary "$method" "$scene" 0 || break
done
du -sh "$M10/$method"/*
df -h "$M10"
~~~

检查每个 summary.json 的三次原始值、均值、样本标准差和三个配对差。每种方法预期 9 份 accepted.json、54 组扫描指标、48 个种子与测试视角组合。完整保留差异反转和失败记录。只有合格结果可将 RQ6 中的计划段替换为实测表。以下将工作目录备份到另一个真实挂载点并校验，包含模型和点云，执行前查容量。不得公开分发受许可限制的数据或源码。

~~~bash
(
 set -euo pipefail
 read -r -p '另一备份盘路径 ' backup
 df -h "$backup"
 cd "$M10"
 test "$(find "$method" -name accepted.json | wc -l)" = 9
 dest=$(mktemp -d "$backup/m10_${method}_XXXXXXXX")
 find "$method" audit -type f -print0 | sort -z | xargs -0 sha256sum > "$dest/files.sha256"
 rsync -a "$method" audit "$dest/"
 (cd "$dest" && sha256sum -c files.sha256 --quiet)
 echo "$dest"
)
~~~

gs 的原始图像和深度通过符号链接读取，需要另存目标文件并对照 inputs.json。若无 rsync，可使用支持保留目录及链接的复制工具。全过程禁止删除历史模型。

## 7. P2 与 P3 候选的独立适配清单

以下为上游入口和验收计划，未接入 P1 运行器。每个项目先核对许可、依赖和 CUDA 版本，在隔离的环境运行。没有种子接口或深度导出器时保留为适配项。禁止用未改动的默认 seed 0 命令重复三遍。

### 7.1 拉取并冻结源代码

~~~bash
(
 set -euo pipefail
 mkdir "$M10/research"
 cd "$M10/research"
 for repo in Fictionarry/DNGaussian hbb1/2d-gaussian-splatting zju3dv/PGSR HKUST-SAIL/RaDe-GS; do
  git clone --recursive "https://github.com/$repo.git"
  d=${repo##*/}
  git -C "$d" rev-parse HEAD > "$d.commit"
  git -C "$d" submodule status --recursive > "$d.modules"
  find "$d" -maxdepth 2 -iname 'license*' -o -iname 'requirements*.txt' -o -iname 'environment*.yml'
 done
)
~~~

### 7.2 逐个项目核对接口

每次选择一个项目并切换到按其 README 创建的独立环境。保留版本记录。先用 Delivery Area 的独立副本。原生样例指令可能启动完整训练，未查清划分和步数前只执行帮助命令。

~~~bash
read -r -p '输入项目目录名 ' project
cd "$M10/research/$project" &&
cat README.md
read -r -p '输入该项目独立解释器绝对路径 ' extpy
test -x "$extpy" && "$extpy" -m pip freeze > "$M10/research/$project.pip"
export PATH="$(dirname "$extpy"):$PATH"
grep -RnE 'llffhold|test_cam|random.seed|manual_seed|depth_ratio|lambda_normal|lambda_distortion|alpha|exposure|n_views' train*.py arguments scene gaussian_renderer | head -100
test ! -f train.py || "$extpy" train.py --help
~~~

对 2DGS、PGSR、RaDe-GS 各自在对应项目会话执行以下准备。仅复制训练输入与相机，不复制评估扫描。确认图片原生读取，删除需求通过新目录避免。

~~~bash
case "$project" in
 2d-gaussian-splatting|PGSR|RaDe-GS)
  root=$(mktemp -d "$M10/research/${project}_delivery_XXXXXXXX")
  src="$root/source"
  dst="$root/model"
  orig=/autodl-fs/data/eth3d_delivery_area/tags_delivery_area
  mkdir "$src" && cp -a "$orig/sparse" "$src/" && cp -aL "$orig/images_4" "$src/images"
  find "$src/images" -name '*.JPG' -printf '%f\n' | sort | sed -n '1~8p'
  ;;
esac
~~~

### 7.3 各候选的训练与原生输出入口

以下每组只在对应仓库根目录单独执行。先查参数是否存在，记录实际默认值。原生评估不替代统一协议。

**2DGS**　按无界场景先固定平均深度，核验 distortion 与 normal 的权重及启用步数。保留 surfel 表示标签。若默认 distortion 为零，应在预检前登记非零配置，零权重运行不能解释为同时启用了两项约束。

~~~bash
test "$project" = 2d-gaussian-splatting &&
"$extpy" train.py -s "$src" -m "$dst" --eval -r 1 --iterations 30000 --depth_ratio 0 &&
"$extpy" render.py -s "$src" -m "$dst" --depth_ratio 0 --unbounded --mesh_res 1024
~~~

**PGSR**　记录平面高斯、曝光补偿、邻视角与过滤开关，邻居不能包含测试图。上游网格示例 10 m 截断值需按场景量纲先复核。单独存档。

~~~bash
test "$project" = PGSR &&
"$extpy" train.py -s "$src" -m "$dst" --eval -r 1 --iterations 30000 --max_abs_split_points 0 --opacity_cull_threshold 0.05 &&
"$extpy" render.py -m "$dst" --max_depth 10.0 --voxel_size 0.01
~~~

**RaDe-GS**　保留 3D 表示及外观模型配置。原生 geometry_metric.py 需要独立核对支持的数据集，不可直接写进 ETH3D 表。

~~~bash
test "$project" = RaDe-GS &&
"$extpy" train.py -s "$src" -m "$dst" --eval -r 1 --iterations 30000 &&
"$extpy" render.py -m "$dst" &&
"$extpy" metrics.py -m "$dst"
~~~

**DNGaussian**　先查官方 LLFF 脚本及预处理要求。数据就绪后才执行样例，此命令仅验证上游管线。若改变了稀疏视角、优化预算或归一化的关键机制，单列为不同协议。

~~~bash
test "$project" = DNGaussian && cat scripts/run_llff.sh
read -r -p '官方流程准备好的 LLFF 场景绝对路径 ' llff
test "$project" = DNGaussian && test -d "$llff" &&
bash scripts/run_llff.sh "$llff" "$M10/research/dng_llff_seed0" 0
~~~

### 7.4 转入 ETH3D 前的检查与统一评分

需补齐逐方法的种子控制、全相机深度及 alpha 导出、原生尺度到 COLMAP 的变换和 GT 对齐。每方法先核对全部相机、同一 K、Z 深度、背景，以及遮挡和无效像素。用已知 Z 平面检验反投影。统一渲染后按 1600 长边、stride 2、alpha ≥ 0.5 反投影，不得把原生 mesh 传入下方 PLY 参数。下列命令仅供导出器通过验收后对 Delivery Area 评分，其他场景用对应扫描路径。若某方法只能导出 mesh，单列并注明采样协议。其余候选的正式 ETH3D 三种子启动器仍待开发。

~~~bash
read -r -p '统一反投影 surface_samples.ply 绝对路径 ' ply
read -r -p '含 test/ours_30000/{renders,gt} 的 RGB 目录 ' rgb
ev=$("$TP" -c 'import json,sys; print(json.load(open(sys.argv[1]))["evaluator"])' "$KIT/ICME_plan_20261218.json")
gt=/autodl-fs/data/eth3d_delivery_area/raw/delivery_area/dslr_scan_eval/scan_alignment.mlp
test -s "$ply" && test -s "$gt" &&
"$ev" --reconstruction_ply_path "$ply" --ground_truth_mlp_path "$gt" --voxel_size 0.01 --tolerances 0.01,0.02,0.05,0.1,0.2,0.5 > "$rgb/scan.log" &&
(cd /autodl-fs/data/tags_architecture_ablation_20261112/code && "$TP" metrics.py -m "$rgb" --split test)
~~~

## 8. 回填与交付

本地 PowerShell 从论文目录核对清单和结果。待每个方法的三份 summary.json 与逐种子证据取回后，核对配对方向及不利结果。回填表 VI 时保留原始 DN 行和 Electro 限制，删除已完成的方法对应的计划文字。对原生 mesh、不同预算和稀疏划分另表报告。

~~~powershell
Set-Location D:/TAGSs/TAGSs_core/output/icme2027_first_draft
Import-Csv M10_matrix.csv | Group-Object method,scene
Get-FileHash M10/fixed.json,ICME_M10_tools.tar.gz
tectonic --only-cached --keep-logs manuscript.tex
pdfinfo manuscript.pdf | Select-String Pages
Select-String -Path manuscript.log -Pattern 'Overfull|Missing character|undefined references'
~~~
