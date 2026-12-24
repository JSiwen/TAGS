# ICME M8 评估复现

本页仅适用于 2026-12-24 的 AutoDL 布局，使用可信的 DN-Splatter checkpoint 与其原生 YAML。两个脚本只评估已有模型。不要在冻结的 TAGS 目录里更新代码。将这两个脚本单独放在 /root/autodl-tmp/icme_m8_tools，或把下方 TOOLS 指向它们所在目录。

## 运行条件

- 单张 CUDA GPU。TAGS 环境提供 PyTorch、SciPy、plyfile 和项目的光栅器，另需原 DN 的 Pixi 环境、Ninja、CUDA 11.8 及可写的扩展缓存。确认 VGG/LPIPS 权重在本机。先查空间，/dev/shm 保存未压缩表面和中间文件，退出容器前需独立备份。
- 入口校验 /root/autodl-tmp/icme_cmd_zomKYx/ICME_plan_20261218.json 的 SHA-256 和对应 ETH3D 可执行文件、geometry_debug.py。保留冻结代码 /autodl-fs/data/tags_architecture_ablation_20261112/code、各场景扫描、TAGS 输入、DN 输入及原训练目录结构。当前分支的 geometry_debug.py 可能不同。
- 默认从 /root/autodl-tmp/icme_m8_batch_20261223/logs 读取收据，沿其 checkpoint 路径定位已迁移输出。electro0 读取 /root/autodl-tmp/icme_m8_20261223_retry1，原退出码未知。确认输入版本时另查训练时保存的先验清单。当前路径的文件不能证明训练时读到的内容。

## AutoDL Bash

在同一会话定义一次。按需运行一个键，例如 playground0。另可选 courtyard、electro 加 0、1、2。使用新输出根目录。复核已完成的结果时先读原始记录，避免重复执行。

~~~bash
export TOOLS=/root/autodl-tmp/icme_m8_tools
export TAGS=/autodl-fs/data/tags_architecture_ablation_20261112/code
export TPY=/root/miniconda3/envs/TAGS/bin/python
export DN=/autodl-fs/data/dn-splatter-install/dn-splatter
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$DN/.pixi/envs/default/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
df -h /root/autodl-tmp /dev/shm /autodl-fs/data
nvidia-smi
export EVAL_ROOT
EVAL_ROOT=$(mktemp -d /autodl-fs/data/icme_m8_eval_XXXXXXXX) && echo "$EVAL_ROOT"
icme_eval_m8() (
  set -euo pipefail
  local key=$1
  shift
  test -d "${EVAL_ROOT:?}"
  local run="$EVAL_ROOT/$key"
  test ! -e "$run"
  cd "$TAGS"
  echo "e355d9166dfd8eb44c3b0dff7295faea3a3bf050295585899833b514d08cfb8e  $TAGS/metrics.py" | sha256sum -c -
  "$TPY" -u "$TOOLS/icme_m8_scan.py" "$key" "$EVAL_ROOT" "$@" 2>&1 | tee "$EVAL_ROOT/$key.log"
  test -s "$run/scan_record.json"
  cd "$DN"
  "$DN/.pixi/envs/default/bin/python" -u "$TOOLS/icme_m8_rgb.py" "$run" >"$run/rgb_native.log" 2>&1
  cd "$TAGS"
  "$TPY" metrics.py -m "$run/rgb_native" --split test >"$run/rgb.log" 2>&1
  test -s "$run/rgb_native/results.json" && test -s "$run/rgb_native/per_view.json"
  cat "$run/scan_record.json" "$run/rgb_native/results.json"
)
~~~

复测原始模型的例子

~~~bash
icme_eval_m8 playground0
~~~

后续若独立生成同号 Electro 收据，保持训练时的 OUT 指向原目录。例如评估 seed 1

~~~bash
icme_eval_m8 electro1 --trained "${OUT:?}/dn/electro/receipts/electro_dn_seed1_xyfix_dl02_noflip/trained.json"
~~~

## 核验

- 训练 30,000 次对应 step 29,999。按 identity.json、conversion.json 和 export_manifest.json 匹配源权重、转换文件、相机、数量。反变换中心、旋转及对数尺度。零 SH 的 PLY 仅供几何使用。
- 检查 scan.log 的 1、2、5、10、20、50 cm 结果及调和均值。分数乘 100 得百分比，主指标为 2 cm。保留 scan_record.json 中路径对应的原始表面并按 surface_sha256 校验。
- RGB 使用原模型和原生相机。检查 rgb_native/parser_split.json 的位姿、内参、训练和测试图像名、PNG 摘要，再检查每张测试图的三项指标。Electro 为 39/6，其余为 33/5。与同场原 Fixed 分种子比较。训练先验或输入版本未确认时保留单次分数，禁止据此选择法线方向。
- 本地测试用 python -m unittest discover -s tests -p test_icme_m8_scan.py -v。测试覆盖坐标反解和扫描日志检查。归档内保留现场脚本，仓库版本增加收据支持，后续收据分支尚无 GPU 实测。
