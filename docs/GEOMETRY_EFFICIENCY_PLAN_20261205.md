# TAGS 几何验证与训练耗时优化执行手册

2026-12-05。Delivery Area 已有的三种子结果继续作为开发证据。下一阶段用新增场景确认固定方法，同时用 Delivery Area 做计时对照。正式模型仍从头训练 30k，使用完整内参、固定测试相机与同一套扫描评测。

| 顺序 | 任务 | 新增正式训练 | 回答的问题 |
|---|---|---:|---|
| 1 | Delivery Area 分段计时、空间诊断、归档现有结果 | 0 | 时间主要花在哪些阶段，几何和画质变化出现在哪里 |
| 2 | 需要量化提速时才做同机 A/B | 首轮 2，可逐步补 | 降低写日志频率，或降低全分辨率增密调用频率，能否节省实际墙钟 |
| 3 | Electro 独立确认 | **9** | 自计算法线相对 depth-only 在新场景是否仍提高扫描 F1，3DGS 提供整体参考 |
| 4 | 有对应论文主张时才扩展 | DSINE +3，TV-off +3 | 新场景是否也优于 DSINE，收益是否依赖 TV |

9 次正式矩阵比原计划 12 次少 3 次 DSINE 训练。按 Delivery Area 同组均值粗估，**训练机时从 31.3 小时减到 20.9 小时**，另计先验生成、GPU 评测及可选 A/B。Electro 的实际耗时用该场景首批完成结果更新。少跑三组节省的是总实验时间，不能写成模型训练加速。仅当论文明确需要证明自计算法线跨场景优于 DSINE 时，追加已提前冻结的三个 DSINE 对照。

## 0. 一次部署与环境检查

下面的 PowerShell 命令在本机执行。服务器使用新工具目录，不替换原 `tagsda` / `tagsdan`。使用当前 AutoDL 控制台连接信息。下面是前期使用过的 SSH 地址与端口。

```powershell
Set-Location 'D:\TAGSs\TAGSs_core'
$planHost = 'root@connect.nma1.seetacloud.com'
$planKey = 'C:\Users\yori\.ssh\id_ed25519_tags_autodl_20261112'
$planKnown = 'UserKnownHostsFile=D:\TAGSs\TAGSs_core\output\tags_architecture_ablation_20261111\autodl_38636_known_hosts'
$planDir = '/autodl-fs/data/eth3d_delivery_area/tools/geometry_efficiency_20261205'
ssh -p 38636 -i $planKey -o IdentitiesOnly=yes -o $planKnown -o StrictHostKeyChecking=yes $planHost "mkdir -p '$planDir'"
if ($LASTEXITCODE -ne 0) { throw 'SSH 连接失败' }
scp -P 38636 -i $planKey -o IdentitiesOnly=yes -o $planKnown -o StrictHostKeyChecking=yes scripts/delivery_area/efficiency_plan.py scripts/delivery_area/efficiency_plan.sh scripts/delivery_area/pipeline.py scripts/delivery_area/normal_source.py "${planHost}:${planDir}/"
if ($LASTEXITCODE -ne 0) { throw '工具上传失败' }
ssh -p 38636 -i $planKey -o IdentitiesOnly=yes -o $planKnown -o StrictHostKeyChecking=yes $planHost
```

之后在服务器 Linux 执行。若实例的 SSH 地址变了，仅替换连接参数。重建容器后可从持久盘重新创建入口。

```bash
sed -i 's/\r$//' /autodl-fs/data/eth3d_delivery_area/tools/geometry_efficiency_20261205/efficiency_plan.sh
printf '%s\n' '#!/usr/bin/env bash' 'exec bash /autodl-fs/data/eth3d_delivery_area/tools/geometry_efficiency_20261205/efficiency_plan.sh "$@"' > /usr/local/bin/tagsfast
chmod +x /usr/local/bin/tagsfast
tagsfast preflight
```

检查实际 GPU 为 A800、挂载余量与个人配额，并查看返回的原始 3DGS/TAGS commit 与补丁身份。新场景模型、两份 PLY 和导出表面会占用较大空间，建议先预留 60 GiB，再根据首个实际产物更新。入口会检查每次训练前的最低余量，个人配额需要另看。若当前环境与原协议的投影校验记录不一致，先核对变更并重新做投影验收。

## 1. 用旧模型定位慢点、补空间证据

```bash
tagsfast timing --scene delivery
tagsfast diagnostics --scene delivery
```

`timing` 用三个旧训练的进度时间生成分段 JSON，包含 0–2.32k、2.32k–7.76k、7.76k–18k、18k–24k、24k–28k、28k–30k。区间时间包含阶段内评测与 I/O，只用来定位慢段。`diagnostics` 优先复用九模型×六视角已有数组。若 `diagnostics_all` 存在但数组不全，它会在新目录重渲染。若整个旧目录都不存在，先运行旧入口 `tagsdan diagnostics` 生成，随后再运行上条命令。

对扫描误差进行 3D 空间定位时，再生成着色点云。可在确认训练之外执行这一步。它复用扫描完成清单绑定的表面，默认生成九模型的 2 cm 图，另为 seed2 生成 5、10、20 cm 图。将每种方法的 accuracy/completeness PLY 在同一世界坐标、同一裁剪范围打开比较。参见 [ETH3D 评测器说明](https://github.com/ETH3D/multi-view-evaluation#eth3d-multi-view-evaluation-program)。

```bash
tagsfast scan-maps --scene delivery
```

优先查看第一张图的 PSNR 增益、`00004.png` 的退化、`DSC_0683.JPG` 高角误差和 seed2 的阈值反向区域。诊断 NPZ 保留相机名、RGB、GT、深度、预测法线和 DSINE 参考。自计算目标从旧 `target_normals` 按同名 `.npy` 读取，法线以 DSINE 作参考的角度仍作为先验一致性。扫描着色点云可直接查看精度与完整度的变化，若要逐像素比较扫描法线，还需另行对齐可见性、原始畸变模型和扫描法线估计。

## 2. 先保留训练反馈，再择需做同机速度 A/B

最快的主线是直接进入第 3 节。低频纯日志选项只减少 `train_iter_metrics.jsonl` 写入，仍保留影响自适应增密反馈的训练内评测、30k 主终点和 28.5k/30k 两份 PLY。入口在冻结低频方案前检查远端源码是否只把该参数用于写日志。历史结果无法量化这项改动能节省多少时间。

如果论文需要**实测训练加速**，先在 Delivery Area 局部验证。两个新运行均从头训练，单卡顺序执行，避免把不同日期的旧训练时间当成严格基线。先固定同一实例、卡号、电源上限、挂载与环境。`gpu.csv` 记录 GPU 负载、时钟、显存与功耗，`experiment_manifest.json` 记录精确命令和墙钟。每个 30k 对照都保留画质与几何评测。

```bash
tagsfast freeze --scene delivery
tagsfast train --scene delivery --groups replay less_logging --seeds 0
tagsfast evaluate --scene delivery --groups replay less_logging --seeds 0
tagsfast geometry --scene delivery --groups replay less_logging --seeds 0
tagsfast summarize --scene delivery --groups replay less_logging --seeds 0
```

`replay` 使用原每步日志。`less_logging` 改为每 100 步写一条，两组使用同一份训练命令模板与显式环境。尽量比较 RGB、扫描、点数与实际 `schedule_plan.json` 触发记录。若只希望优化运行而无需论文宣称提速，这一对可以跳过，直接采用源码验收通过的低频日志。

如果日志差异很小，而且仍有加速预算，才增加一个有更明确作用点的筛选。`less_densify` 仅在全分辨率且至少 200 万高斯时把常规增密间隔从 100 步改到 200 步。训练引擎缺少相应入口时会拒绝执行。这个改动会影响点云轨迹，因此单独报告为算法变体。

```bash
tagsfast train --scene delivery --groups replay less_densify --seeds 0
tagsfast evaluate --scene delivery --groups replay less_densify --seeds 0
tagsfast geometry --scene delivery --groups replay less_densify --seeds 0
tagsfast summarize --scene delivery --groups replay less_densify --seeds 0
```

先看 seed0 是否达到实用门槛。建议提前记录 **墙钟至少减少 15%、PSNR 损失≤0.10 dB、SSIM 损失≤0.002、LPIPS 相对恶化≤2%、F1@2cm 与 Completeness@2cm 分别下降≤0.25 和 ≤0.50 个百分点**。这些是工程取舍门槛。记录没通过的配置。一个种子通过后，如要写训练提速结论，再补同机 seed1、2。以下以增密变体为例，若要量化日志提速，将 `less_densify` 换成 `less_logging`。

```bash
tagsfast train --scene delivery --groups replay less_densify --seeds 1 2
tagsfast evaluate --scene delivery --groups replay less_densify --seeds 1 2
tagsfast geometry --scene delivery --groups replay less_densify --seeds 1 2
tagsfast summarize --scene delivery --groups replay less_densify --seeds 0 1 2
```

配对时间、质量和点数一起报告。CPU 负载、GPU 时钟或共享盘明显异常时保留原 run，另外标注重测。A/B 可与独立验证分开排，避免浪费有限 GPU 预算。切换 Sparse Adam、提前 SPA 或砍反馈评测点留到后续独立实验，当前入口不将其混入正式验证。如果选择用加速变体替换论文方法，须在看到该确认场景的分数前冻结对应配方，再用独立数据验证。

## 3. Electro 固定方法独立确认

Electro 官方列为 45 张室外图像，有独立激光扫描。按历史方法准备 `images_4`，同一相机名单排序每八张留一张，共 39 训练 / 6 测试。确认 Electro 此前未用于项目的方案筛选。扫描与遮挡数据只用于评价。首批复用训练方案，目标法线在场景预处理时计算一次，供三种子共享。提前准备 DSINE 图用于诊断和可能的追加对照，生成先验无需再训练任何重建模型。[ETH3D 官方数据目录](https://www.eth3d.net/datasets)

```bash
tagsfast download
tagsfast prepare
tagsfast depth
tagsfast calibrate
tagsfast normals
tagsfast audit
tagsfast projection
tagsfast targets
```

核对 45 图、现场图像尺寸、完整 K、训练/测试 ID、深度可靠性、各法线目标单位化与覆盖率。DSINE 与深度导出法线使用同一外部目标接口。投影冒烟覆盖 TAGS 和 3DGS。数据审计若报错，先看具体图像和校准参数，再决定如何修正输入，避免用组间不一致的修正。冷启动从相同 SfM 资产初始化，两种代码入口的默认初始化时机可能不同。训练实际读取的 `cameras.json`、`cfg_args` 和调度须保留。若发现相机名单或尺度不一致，先修评测和配置。

源码确认低频选项只控制逐步日志时，执行下列冻结。若远端源码检查不通过且暂时保持历史记录策略，同一命令改为 `--log-interval 1`。冻结文件包含主矩阵九条与可选 DSINE 三条命令、哈希和场景协议，之后不得按 Electro 已看到的分数修改。

```bash
tagsfast freeze --log-interval 100
cat /autodl-fs/data/tags_architecture_ablation_20261112/audit/geometry_efficiency_20261205/electro/frozen.json
tmux new -s tags_electro_confirm
```

进入 tmux 后分两批执行。seed0 的作用是确认输入、训练完成、30k PLY、六视角 RGB 和扫描链路，技术验收之后就按预定计划完成 seed1/2。已完整且命令匹配的模型会跳过，未完成模型先核对日志，保留原目录证据后再处理。

```bash
tagsfast train --seeds 0
tagsfast evaluate --seeds 0
tagsfast geometry --seeds 0
tagsfast summarize --seeds 0
```

```bash
tagsfast train --seeds 1 2
tagsfast evaluate --seeds 1 2
tagsfast geometry --seeds 1 2
tagsfast summarize --seeds 0 1 2
```

RGB 主表采用 30k 的 PSNR、SSIM、LPIPS，几何主终点是扫描 F1@2cm，附 Accuracy、Completeness 和六阈值；并列点数、PLY 大小、训练墙钟和评价耗时。深度一致性按实际通过 reliable 检查的视角报告，和 RGB 的六视角分开记。对新场景优先判读候选相对 depth-only 的配对差、方向与波动，可同时保留低分种子和取舍。表中三种子是重复证据，阈值和相机不能当成额外独立种子。新场景若反向，按场景依赖报告。

## 4. 仅在论文需要时增加对照

需要写“新场景也优于 DSINE”时运行这三组。没有这项主张时，保留 Delivery Area 已有法线来源消融即可。

```bash
tagsfast train --groups tags_depth_dsine_w1 --seeds 0 1 2
tagsfast evaluate --groups tags_depth_dsine_w1 --seeds 0 1 2
tagsfast geometry --groups tags_depth_dsine_w1 --seeds 0 1 2
tagsfast summarize --groups 3dgs tags_depth_only tags_depth_fromprior tags_depth_dsine_w1 --seeds 0 1 2
```

需要把新增几何收益归因到法线方向约束时补 TV-off。其余权重和调度沿用冻结候选。产物与原 30k 模型按种子配对，旧结果是质量对照，计时仍以同机 replay 为参考。完整的深度×法线交互、外部同类方法、额外 Mip-NeRF 360 与匹配点预算实验应按论文选定的主张另行冻结，暂不占用本轮 GPU 排期。原报告中的那些工作仍是对应论文主张的证据缺口，本手册没有把尚未验收的外部方法接口当成可运行训练入口。

```bash
tagsfast freeze --scene delivery
tagsfast train --scene delivery --groups tv_off --seeds 0 1 2
tagsfast evaluate --scene delivery --groups tv_off --seeds 0 1 2
tagsfast geometry --scene delivery --groups tv_off --seeds 0 1 2
tagsfast summarize --scene delivery --groups tv_off --seeds 0 1 2
```

如果只需要先看第五章的纯渲染性能，可复用现有 30k 模型，固定六视角、分辨率和设备。需要确认服务器当前代码包含该基准脚本。以下记录 GPU 同步后的纯渲染吞吐和渲染显存，交互 UI 端到端延迟仍需在实际系统里单测。

```bash
plan_root=/autodl-fs/data/tags_architecture_ablation_20261112
plan_tools="$plan_root/audit/geometry_efficiency_20261205/system"
plan_py=/root/miniconda3/envs/TAGS/bin/python
mkdir -p "$plan_tools"
cd "$plan_root/code"
test -f scripts/benchmark_render_fps.py
plan_model="$plan_root/audit/delivery_area_normal_source_20261201/garden/tags_depth_fromprior_seed0"
CUDA_VISIBLE_DEVICES=0 "$plan_py" scripts/benchmark_render_fps.py -m "$plan_model" --resolution 1 --iteration 30000 --split test --warmup 5 --repeats 30 --json-out "$plan_tools/fromprior_seed0_$(date -u +%Y%m%dT%H%M%SZ).json"
stat -c '%s %n' "$plan_model/point_cloud/iteration_30000/point_cloud.ply"
```

## 5. 归档并下载

此命令打包本轮日志、配置、指标、计时和哈希，保留 PLY、诊断 NPZ 和训练数据在服务器。所有组完成后再生成论文归档。可选诊断大文件需要时单独导出明确目录。

```bash
cd /autodl-fs/data/tags_architecture_ablation_20261112/audit/geometry_efficiency_20261205
plan_stamp=$(date -u +%Y%m%dT%H%M%SZ)
plan_archive="../geometry_efficiency_20261205_${plan_stamp}_evaluations.tar.gz"
set -o pipefail
find . -type f -not -path '*/live_logs/*' \( -name '*.json' -o -name '*.log' -o -name '*.csv' -o -name '*.patch' -o -name '*.txt' -o -name cfg_args \) -print0 | sort -z | tar --null -T - -czf "$plan_archive"
sha256sum "$plan_archive"
tar -tzf "$plan_archive" | tail -n 12
```

本机 PowerShell 下载时，把 `$planArchiveName` 改为服务器实际生成的包名。连接参数与第 0 节相同。

```powershell
$planArchiveName = Read-Host '输入服务器生成的 .tar.gz 文件名'
scp -P 38636 -i $planKey -o IdentitiesOnly=yes -o $planKnown -o StrictHostKeyChecking=yes "${planHost}:/autodl-fs/data/tags_architecture_ablation_20261112/audit/$planArchiveName" 'C:\Users\yori\Desktop\test\'
if ($LASTEXITCODE -ne 0) { throw '下载失败' }
Get-FileHash -Algorithm SHA256 (Join-Path 'C:\Users\yori\Desktop\test' $planArchiveName)
```

远端数据、个人配额和 GPU 实际运行由第 0–3 节验收。本次交付的是计划与入口，本地完成的验证另见提交说明。未由本次操作启动训练。
