# Delivery Area 法线来源消融执行计划

2026-12-01。当前四组×三种子已完成。新实验复用现有depth-only和DSINE三种子，只新增“深度监督＋标定深度导出法线”三个30k模型。

## 实验依据与固定条件

DSINE相对depth-only的平均F1@2cm增加1.059个百分点，Accuracy增加0.949个百分点，Completeness下降2.500个百分点，PSNR下降0.401dB，训练进程平均增加63.65分钟。下一轮检验这些取舍是否与法线来源有关。

新目标法线由现有uint16单目逆深度、原SfM标定及完整相机K计算。恢复Z后调用与预测端相同的camera_z_to_normals，方向为du×dv。使用external接口和相同法线损失/TV/调度，仅替换normal_maps_dir。无效目标为零向量，由现有加载器生成mask，保存覆盖率。不要使用旧normal_prior_source=depth分支替代本轮定义。

这是在Delivery Area结果已知后开展的探索性消融。原12个模型保留。主终点30k、seed0/1/2，按配对seed比较三组的RGB、Accuracy/Completeness/F1及耗时。主F1阈值2cm，同时保留扫描六阈值。相同自适应规则允许实际触发次数不同。

## 一次安装（本机Windows PowerShell）

以下是已有服务器路径的执行方案。本次没有在线核实或部署服务器。安装使用新的工具目录和命令tagsdan，后续任何新终端都不需要重复设置路径。复用旧pipeline.py的输入验收、模型评价和扫描导出代码。

```powershell
$normalKey = 'C:\Users\yori\.ssh\id_ed25519_tags_autodl_20261112'
$normalKnown = 'UserKnownHostsFile=D:\TAGSs\TAGSs_core\output\tags_architecture_ablation_20261111\autodl_38636_known_hosts'
ssh -p 38636 -i $normalKey -o IdentitiesOnly=yes -o $normalKnown -o StrictHostKeyChecking=yes root@connect.nma1.seetacloud.com 'mkdir -p /autodl-fs/data/eth3d_delivery_area/tools/normal_source_20261201'
if ($LASTEXITCODE -ne 0) { throw '连接失败' }
scp -P 38636 -i $normalKey -o IdentitiesOnly=yes -o $normalKnown -o StrictHostKeyChecking=yes 'D:\TAGSs\TAGSs_core\scripts\delivery_area\pipeline.py' 'D:\TAGSs\TAGSs_core\scripts\delivery_area\normal_source.py' 'D:\TAGSs\TAGSs_core\scripts\delivery_area\normal_source.sh' root@connect.nma1.seetacloud.com:/autodl-fs/data/eth3d_delivery_area/tools/normal_source_20261201/
if ($LASTEXITCODE -ne 0) { throw '上传失败' }
ssh -p 38636 -i $normalKey -o IdentitiesOnly=yes -o $normalKnown -o StrictHostKeyChecking=yes root@connect.nma1.seetacloud.com
```

## 安装命令入口（服务器Linux，只执行一次）

```bash
cat > /usr/local/bin/tagsdan <<'SH'
#!/usr/bin/env bash
exec bash /autodl-fs/data/eth3d_delivery_area/tools/normal_source_20261201/normal_source.sh "$@"
SH
chmod +x /usr/local/bin/tagsdan
```

数据位于原eth3d_delivery_area目录。新输出固定为`/autodl-fs/data/tags_architecture_ablation_20261112/audit/delivery_area_normal_source_20261201`。新增模型名称为tags_depth_fromprior_seed0/1/2。

## 先补已有模型六视角诊断（新增训练0次）

```bash
tagsdan diagnostics-existing
```

对已有depth-only和DSINE共6个模型保存全部六个测试视角的RGB/GT、RGB绝对误差、Z、预测法线、DSINE参考、角度和mask到`diagnostics_existing/arrays`。这次用6模型共同交集，原12模型评价保留；对比覆盖率时注明集合不同。优先检查DSC_0707（旧12模型交集覆盖52.99%）、DSC_0683（seed0 DSINE角度约69.57°）。这些数组用于定位先验一致性和RGB退化；独立扫描区域误差需要进一步投影GT，不能把角度图当独立GT。

入口拒绝覆写已有诊断目录。失败时保留目录和日志，核对原因后为重评使用单独目录，避免删除唯一证据。

## 生成固定目标并冻结完整命令

```bash
tagsdan generate
tagsdan freeze
```

generate在CPU运行，先检查正面平面应得到+Z法线，再生成44份目标，记录输入/算法/目标哈希及逐图覆盖率。原始深度和DSINE图不变。freeze打印三个实际训练命令，并保存到新输出的frozen.json；新命令从同seed已完成DSINE清单复制，只改模型输出目录和法线目标目录。原协议gate继续检查旧输入与代码身份。

冻结前检查目标manifest中44张覆盖率，确认法线有限、单位长度、无效位置置零。生成中断会保留部分目录并停止，不能将部分文件视为完整目标。

```bash
cat /autodl-fs/data/tags_architecture_ablation_20261112/audit/delivery_area_normal_source_20261201/target_normals/manifest.json
cat /autodl-fs/data/tags_architecture_ablation_20261112/audit/delivery_area_normal_source_20261201/frozen.json
```

## 三种子训练及评价

先用tmux保持进程。训练前查看GPU任务和个人磁盘配额，已有模型、先验和日志保留。参考已有DSINE训练总耗时约10.37小时，新条件需据seed0更新。

```bash
tmux new -s tags_normal_source
tagsdan train --seeds 0
tagsdan evaluate --seeds 0
tagsdan geometry --seeds 0
```

技术核验包括训练读取external目标、法线loss在启用阶段非零、有限梯度、原相机/分辨率/30k终点一致。查看完整train.log与training_curves.csv，最终退火后loss为零不代表未启用。只凭seed0分数不改变权重或取消后续种子。

```bash
tagsdan train --seeds 1 2
tagsdan evaluate --seeds 1 2
tagsdan geometry --seeds 1 2
tagsdan diagnostics
tagsdan summarize
```

Ctrl+B再按D脱离，重新登录用`tmux attach -t tags_normal_source`。tagsdan自动保存每阶段日志；具体模型日志在新输出garden/组名/train.log。已有完整同命令训练可以跳过，失败运行需先检查，不支持自动断点恢复。

diagnostics对三种法线条件共9模型统一共同掩膜重评，并保存全部视角数组；保持DSINE参考作为先验一致性辅助指标。summarize生成comparison.json，包含九个运行和三组均值/样本标准差。独立几何仍以扫描日志为准。

## 打包并下载

以下Linux命令导出新实验指标、配置、源码身份与日志，避免把大PLY和诊断数组混入小证据包。诊断数组仍保留服务器，若需查看再单独下载。

```bash
cd /autodl-fs/data/tags_architecture_ablation_20261112/audit/delivery_area_normal_source_20261201
find . -type f \( -name '*.json' -o -name '*.log' -o -name '*.csv' -o -name '*.patch' -o -name '*.py' -o -name cfg_args \) -print0 | sort -z | xargs -0 sha256sum > evidence.sha256
test ! -e ../delivery_area_normal_source_20261201_evaluations.tar.gz
find . -type f \( -name '*.json' -o -name '*.log' -o -name '*.csv' -o -name '*.patch' -o -name '*.py' -o -name cfg_args -o -name evidence.sha256 \) -print0 | tar --null -T - -czf ../delivery_area_normal_source_20261201_evaluations.tar.gz
sha256sum ../delivery_area_normal_source_20261201_evaluations.tar.gz
```

Windows PowerShell下载。

```powershell
scp -P 38636 -i 'C:\Users\yori\.ssh\id_ed25519_tags_autodl_20261112' -o IdentitiesOnly=yes -o 'UserKnownHostsFile=D:\TAGSs\TAGSs_core\output\tags_architecture_ablation_20261111\autodl_38636_known_hosts' -o StrictHostKeyChecking=yes root@connect.nma1.seetacloud.com:/autodl-fs/data/tags_architecture_ablation_20261112/audit/delivery_area_normal_source_20261201_evaluations.tar.gz 'C:\Users\yori\Desktop\test\'
Get-FileHash 'C:\Users\yori\Desktop\test\delivery_area_normal_source_20261201_evaluations.tar.gz' -Algorithm SHA256
```

## 根据结果确定后续工作

逐seed比较三组Accuracy、Completeness、F1、RGB与运行耗时；不按各组最佳seed拼表。自计算目标如果接近DSINE几何且保留更多画质/覆盖，则考虑低成本来源。DSINE若仍稳定提高扫描F1，则报告外部法线的额外价值及成本。两类法线都退化时，再安排TV-off或匹配TV对照，每次仅改变一个因素。

当前depth-only和DSINE已有明确用途，不需重训原12组。外部方法对照、独立扫描法线与未调参新场景作为后续阶段，完成本轮后再冻结各自接口和训练矩阵。

本地已通过Python3.7语法、Bash语法、三个seed仅修改normal_maps_dir和模型输出的命令检查，以及新旧输出目录切换时原协议gate隔离检查。几何法线生成中的平面检查将在服务器generate时实际执行。远端模型加载、GPU法线损失、训练和扫描评价仍须按上述入口实际验收。
