# ICME 2027 · 2DGS 三场训练与统一几何评估

本轮只比较 Delivery Area、Playground、Courtyard。Office 和其他新场景暂停。全部命令在 **AutoDL Bash 前台** 执行。先做预检，人工确认探针的损失和相机记录后才冻结。每次只给一个种子分配 GPU。本文的“探针”也会训练，不能当作只读检查。

## 1　恢复会话与预检（无训练）

服务器上已经配置好专用环境和脚本。重连后先执行本段。切勿重新运行旧手册的克隆或默认 train.py 命令。

~~~bash
export TWO_ROOT=/autodl-fs/data/icme_2dgs_20261230
cd "$TWO_ROOT" && source "$TWO_ROOT/kit/env.bash"
sha256sum -c kit/SHA256SUMS
df -h "$TWO_ROOT" /root/autodl-tmp /dev/shm
nvidia-smi
icme2d status
icme2d preview
~~~

首次实验前执行一次下面的检查。它使用 GPU 加载三场初始点、校验所有相机、做合成与真实前向、测试 PLY 读写，并用上游解析器检查十套命令。不调用训练函数。已有正式任务时先查状态，无需反复预检。

~~~bash
icme2d check && test -s "$TWO_ROOT/checked.json"
~~~

应打印 CHECK PASS，训练/测试相机分别为 38/6、33/5、33/5。合成平面在 2 m 与 4 m，透明度各 0.5，像素 (42,29) 的累计 alpha、评估 Z、训练 Z 应分别为 0.75、2.4、2.66667。检查输出位于 preflight_*/各场/check.log 与 preflight.json。只读查看已经完成的端到端诊断可执行以下命令。

~~~bash
find "$TWO_ROOT" -maxdepth 2 -name diagnostic.json -print -exec cat {} \;
~~~

## 2　Delivery 的独立探针（从这里开始才会训练）

需要 1 张空闲 GPU。确认原终端没有排队任务。单独运行 7,052 步，检查 3,001 步的 distortion 与 7,001 步的 normal 项。探针不计入论文，不从探针续训。仅在本人决定开跑时使用下段。

~~~bash
icme2d pilot delivery 0
~~~

~~~bash
p="$TWO_ROOT/pilot/delivery/seed0"
cat "$p/train.exit.json" "$p/pass.json" "$p/model/registered.json"
grep -a -o 'ICME_EFFECT [^[]*' "$p/train.log" | tail -4
tail -5 "$p/gpu.csv"
df -h "$TWO_ROOT"
~~~

核对 train.exit.json 的 exit 为 0，pass.json 有模型摘要，实际训练相机 38、测试相机 6，种子 0。effects 每行依次为两项权重、两项加权损失和总损失。权重应从 (0,0) 变为 (10,0) 再到 (10,0.05)。检查两项都激活、有效且非零，没有非有限值、OOM、磁盘错误和越界。记录是否有非预期异常。通过后仅执行一次冻结。冻结会重新校验探针权重、脚本、输入、工具、环境和正式命令。

~~~bash
icme2d freeze && sha256sum "$TWO_ROOT/frozen.json"
~~~

## 3　正式三场 × 三种子

每条命令从头训练至 30,000，随后用该次最终模型导出几何及测试 RGB、调用 ETH3D、计算 RGB 指标、校验并写 accepted.json。**一次复制一行**，看到 ACCEPT 后核查第 4 节，再进入下一行。脚本检查固定顺序，已有目录不会覆盖。没有自动清理或自动提交下一次的行为。

~~~bash
icme2d train delivery 0
icme2d train delivery 1
icme2d train delivery 2
~~~

~~~bash
icme2d train playground 0
icme2d train playground 1
icme2d train playground 2
~~~

~~~bash
icme2d train courtyard 0
icme2d train courtyard 1
icme2d train courtyard 2
~~~

## 4　查询、验收与失败恢复

以下命令在同一终端执行。新终端先执行第 1 节的会话恢复段。按实际任务修改 s、i。

~~~bash
s=delivery
i=0
p="$TWO_ROOT/formal/$s/seed$i"
icme2d status
nvidia-smi
df -h "$TWO_ROOT"
tail -c 1300 "$p/train.log"
find "$p" -name '*.exit.json' -print -exec cat {} \;
test ! -f "$p/accepted.json" || cat "$p/accepted.json"
~~~

每个正式运行要求训练、render、scan、metrics 均退出 0，模型 SHA 与渲染记录一致，扫描表面摘要一致。检查六档阈值、逐视角和逐相机对 CSV、测试图名称和数量、GT、原生 RGB 尺寸及均值。确认后在 accepted.json 的 evaluation 路径查看导出。出现 inspect 表示目录已存在，须结合进程和日志判断进行中或异常。若有进程在跑就等待。若训练已通过且仅评估失败，排查原因，保留原失败目录后执行下段。它复用通过校验的模型，新建 eval_* 子目录重做评估，不重新训练。

~~~bash
test -s "$p/pass.json" && test ! -e "$p/accepted.json" && icme2d evaluate "$s" "$i"
~~~

若训练失败或缺 pass.json，停止后续种子并检查日志。先保留失败材料，不绕过冻结或覆盖已有输出。容量保护为探针至少 4 GiB、正式训练或补评至少 8 GiB，这是启动下限，不能据此保证九次都能放下。每次看数据盘实际余量，优先保全原模型、评测表面、全部指标与配置。需要释放空间时先核验归档，再处理已验收任务的可重建缓存。勿清理 AGS 输入、冻结记录或原指标。无需下载任何点云。

## 5　汇总

~~~bash
icme2d summary && cat "$TWO_ROOT/formal/summary.json"
~~~

应有 9 份正式记录、54 行六阈值结果、48 个种子与测试视角组合。按场景列三个种子的原始值、均值、样本标准差和 2DGS 减同种子 Fixed 的差。A、C、F1 用百分数，差值单位为百分点。附训练时间、峰值显存、基元数及输入预处理开销。原生 mesh 如另做必须单列。

## 6　实现与复现边界

- 依据 [官方 2DGS](https://github.com/hbb1/2d-gaussian-splatting/tree/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678)。主程序版本 f3e3b9fa67bbd1c75e05167ff37391d8dab2a678，光栅化 e0ed0207b3e0669960cfad70852200a4a5847f61，GLM 5c46b9c07008ae65cb81ab79cd677ecc1934b903。保留上游许可，正式使用前核对用途。专用 venv 使用原 gs_env 的系统包与已安装 simple_knn，PyTorch 2.1.0+cu118、CUDA 11.8、SM 80。没有修改共享训练环境。原生 Open3D 网格提取不在本次统一评分范围内。
- 独立工作目录内的 official 与 surf 是适配副本。使用 images_4 的原生像素、修正后的 sparse_4_xyfixed/0，持有每八幅留一的名单。校验原图及二进制输入摘要并对照原始几何相机。将主点写入训练和渲染投影，按整像素中心修正深度转法线。关闭 GUI 和测试反馈。上游 safe_state 会初始化为 0，随后按指定种子重新初始化 Python、NumPy、PyTorch、CUDA，再构建场景。三种子不保证 GPU 位级确定性。
- 实验选择 depth_ratio=0，lambda_normal=0.05，lambda_dist=10。最后一项是本轮预先指定的非零权重，上游默认值为 0。损失实现保留原训练的算术期望 Z。评估额外累加逐像素的 Σ(Tα/Z)，第八通道只读并脱离梯度。用累计 alpha 除以该量得到评估深度。每次扫描沿用冻结导出器的相机、K、位姿、长边 1,600、步长 2、alpha ≥ 0.5、体素 1 cm，评估 1/2/5/10/20/50 cm。以 2 cm 为主指标。
- 服务器工作目录依赖原有 AGS V2 的 kit、各场 input、split.json、inputs.json、seed0 的相机与评估参数，及旧 TAGS 仓库、扫描、LPIPS 权重和 ETH3D 可执行文件。保留上述依赖。正式运行前需确认 AGS_ROOT、脚本和环境未变化。训练日志、命令、GPU、配置、种子、最终模型与评估记录均留在独立目录。不能从手册或脚本压缩包恢复数据集与已训练模型。

### 仅在新建环境时重建

当前服务器已安装，**不要在当前实验目录覆盖重建**。以下供同一平台、相同依赖的新目录恢复。先将本轮工作目录保留的 2dsrc.tar.gz、surf.tar.gz、glm.tar.gz、kit2.tar.gz 放到新目录。旧版工具包、不同版本源码会被校验拒绝。

~~~bash
(
 set -euo pipefail
 test ! -e env && test ! -e official && test ! -e surf || exit 1
 export CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4
 export PATH="$CUDA_HOME/bin:$PATH"
 mkdir official surf tmp
 export TMPDIR="$PWD/tmp"
 /root/miniconda3/envs/gs_env/bin/python -m venv --system-site-packages --without-pip env
 tar xzf kit2.tar.gz
 sha256sum -c kit/SHA256SUMS
 tar xzf 2dsrc.tar.gz -C official
 tar xzf surf.tar.gz --strip-components=1 -C surf
 mkdir -p surf/third_party/glm
 tar xzf glm.tar.gz --strip-components=1 -C surf/third_party/glm
 env/bin/python kit/adapt.py
 (cd surf && ../env/bin/python setup.py build_ext --inplace)
 source kit/env.bash
 icme2d check
)
~~~
