# M10-A 从预检到正式训练

> **2026-12-29 更新**　GS-D 和 AGS 各九次均已评测。旧 AGS 掩膜方向不一致，第一批仅作诊断。请使用[独立目录的方向修正与验收命令](ICME_M10_AGS_V2.md)。以下为历史快照，旧版启动器、空间和待办状态均需重新核对。

2026-12-26 服务器核查。M10-A 为带深度正则化的 3DGS 相机适配版，三场景各三个种子，30,000 步。本轮仅检查环境、修复工具并在 CPU 上准备输入，没有启动预检或正式训练。

## 已验证与空间判断

三场输入准备完成后数据盘可用约 24.83 GiB，临时盘约 11.58 GiB，A800 80 GB 空闲。足够先做 100 步预检及一份正式模型和评估。九次完整输出需要保留最终 PLY、RGB 和扫描表面，实际高斯数及评估缓存尚未测得，因此不承诺当前空间能同时存下全部九套。先完成 Delivery seed 0，记录实际占用和剩余空间后逐次运行。

修复两处旧工具包问题。启动器改为兼容 Python 3.7/3.8 的文件上下文语法。标定工具在隔离副本内把 OpenCV 采样结果展开为 N 个值，避免旧脚本对 1×N 输出取第一列造成无穷大 scale。拟合公式仍为原版中位数与平均绝对偏差。标定源码指纹纳入冻结检查。

远端 gs_env 为 Python 3.8.20、PyTorch 2.1.0+cu118，CUDA 可用。TAGS 为 Python 3.7.13。gs 源码提交 d8ded116e5a93415fa1aee131ba461290c30f8fa，工作树补丁摘要 28c3542c18f1c1f866e3ac298a7aa9c7fca76685bbb992ed5c7e2502631e6bca。工具副本记录代码摘要，原数据及源码未覆盖。旧 732e25dc、0cd3fcb3 包已被本页修正版取代。旧准备失败目录保留供追溯。

三场共 120 张深度图已全部生成有限正标定参数，划分为 38/6、33/5、33/5。九条正式命令均在远端通过预览。

## 1. 加载已部署的会话

下面全部在 AutoDL Bash 执行。同一会话按序运行。每次重新登录只需重跑此段。源码和三场输入已准备，不要重复执行 prepare。

```bash
source /root/autodl-tmp/icme_m10_tools_f7a7a91b/icme_m10.bash
export M10=/autodl-fs/data/icme_m10_A_ready_20261226
export CUDA_VISIBLE_DEVICES=0
cd "$KIT"
echo 'f7a7a91b71500207355cea5aee4c998f434ebef3e159facd84b2a74d1f53f30f  /root/autodl-tmp/ICME_M10_tools_f7a7a91b.tar.gz' | sha256sum -c -
sha256sum -c SHA256SUMS
df -h "$M10" /root/autodl-tmp
nvidia-smi
ps -eo pid,etime,args | grep -E '[t]rain.py|[n]s-train|[g]eometry_debug.py'
```

记录环境与评估器身份，只需执行一次，不占训练 GPU。

```bash
(
 set -euo pipefail
 mkdir -p "$M10/audit"
 cd "$M10/audit"
 G=/autodl-fs/data/tags_architecture_ablation_20261112/3dgs_seeded
 C=/autodl-fs/data/tags_architecture_ablation_20261112/code
 "$GP" --version
 "$TP" --version
 "$GP" -m pip freeze > gs.pip.txt
 "$TP" -m pip freeze > tags.pip.txt
 git -C "$G" rev-parse HEAD > gs.commit
 git -C "$G" diff HEAD > gs.patch
 sha256sum gs.patch "$C/metrics.py" "$C/scripts/geometry_debug.py" > code.sha256
 nvidia-smi > gpu.txt
 "$GP" "$G/train.py" -h > gs.help.txt
)
```

## 2. 核查三场输入及正式命令预览

```bash
for scene in delivery playground courtyard; do
  cat "$M10/gs/$scene/split.json"
  cat "$M10/gs/$scene/scale.exit.json"
  for seed in 0 1 2; do icme10 preview gs "$scene" "$seed"; done
done
```

验收为 Delivery 38/6，Playground、Courtyard 各 33/5。输入为 images_4，深度为原始 16 位 scalar 逆深度，通过自己的 depth_params.json 标定。官方加载端除以 65536，不能将已对齐 Z 深度替换进去。保留深度可靠性门控及默认损失权重，正式训练不做中间测试选型。

## 3. 执行 100 步预检

此段开始会真正训练，本轮助手没有执行。只运行一次，单卡前台。输出在 gs/delivery/probe，不会占用正式 seed0 目录。

```bash
icme10 probe gs delivery 0
```

执行完成后核查退出码、深度活动记录、模型与哈希。若失败，不执行冻结和正式训练，先根据 train.log 定位问题。

```bash
cat "$M10/gs/delivery/probe/train.exit.json"
cat "$M10/gs/delivery/probe/pass.json"
head -60 "$M10/gs/delivery/probe/activity.json"
tail -c 1800 "$M10/gs/delivery/probe/train.log"
df -h "$M10"
```

应有 exit=0、steps=100 和非空 PLY。activity.json 每行依次为步数、相机名、已加载逆深度最小值、最大值、深度掩膜像素数、未加权深度损失。至少一项有有效掩膜和有限正损失，尺度应合理。100 步尚未进入增密阶段，只验证输入、监督和保存链路。

## 4. 冻结正式方案

预检通过并核对上一步日志后执行。第一次生成九次正式命令与输入、代码指纹，第二次确认这份冻结记录。不要依据测试结果修改配方。

```bash
icme10_freeze gs &&
cat "$M10/gs/commands.txt" &&
icme10_reviewed gs
```

## 5. Delivery seed 0 的正式训练和评估

此段会实际执行 30k 训练、统一扫描、原生 RGB 和指标验收。单张 A800 前台运行。

```bash
icme10_run gs delivery 0
```

完成后检查一整套结果与占用。训练是 iteration_30000，不是 DN 的 step_29999。扫描应包含六个阈值，accepted.json 包含 A、C、F1、PSNR、SSIM、LPIPS 和模型摘要。

```bash
run="$M10/gs/delivery/seed0"
cat "$run/train.exit.json" "$run/pass.json"
cat "$run/export.exit.json" "$run/scan.exit.json" "$run/scan.json"
cat "$run/rgb.exit.json" "$run/metrics.exit.json" "$run/accepted.json"
du -sh "$run" "$run/model" "$run/export"
df -h "$M10" /root/autodl-tmp
```

扫描读取全部 44 个相机，按 alpha ≥ 0.5、stride 2、长边上限 1600 反投影，用 ETH3D 评估 1/2/5/10/20/50 cm。RGB 为六张测试图、同版 TAGS metrics.py。保留表面点云与模型。以 seed0 运行目录体积估算同场剩余两份需求，同时考虑下一次表面导出的峰值空间。其他场景的高斯数可能不同。

## 6. 其余八次，逐条执行并验收

每条命令结束后读取对应 accepted.json，并运行 df -h "$M10"。一条失败时停止，修复或恢复该环节后再继续。不要整体粘贴为无条件队列。

```bash
icme10_run gs delivery 1
```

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

预期九份 accepted.json。每场汇总三个种子的均值、样本标准差及新方法减 Fixed 的配对差。九次训练、54 组几何阈值、48 个测试视角。三场在同一行预算上比较，模型容量和先验处理差异仍需披露。

## 7. 如果训练成功但评估失败

不要重新训练。加载第 1 节会话，指定实际场景和种子，先检查已有阶段收据。每次仅执行首次未成功的阶段。脚本对同名日志采用拒绝覆盖模式，若某阶段已经写了失败日志，应先保留并改名该阶段日志及其对应不完整产物，再恢复；不要直接再次执行整条组合命令。GPU 指标日志独立记录，评估重试应另开 nvidia-smi 监控。

```bash
scene=delivery
seed=0
run="$M10/gs/$scene/seed$seed"
cat "$run/train.exit.json" "$run/pass.json"
ls -lh "$run"
```

训练完成后，单独的后续入口如下。只执行缺失环节。

```bash
icme10 scan gs "$scene" "$seed"
```

```bash
icme10 rgb gs "$scene" "$seed"
```

```bash
icme10 accept gs "$scene" "$seed"
cat "$run/accepted.json"
```
