# 固定法线的局部误差与更新对照

两个独立命令都不启动训练。需要 Python 3、NumPy、OpenCV，生成的法线更新分支训练时需要 PyTorch。在本仓库运行 python tests/test_normal_boundary.py -v 可用合成输入检查形状、方向、尺度、掩膜和隔离副本。

## 比较先验与扫描

在场景目录设好 SCAN、FIXED、DSINE、PRIOR 和结果目录 SAVE 后，从项目根目录执行。扫描和先验文件需在同一分辨率、同一相机系下，右、下、前为正，法线朝视线正方向。必须逐图核验相机、掩膜、原图和生成记录。训练时使用的图像及先验不得按测试结果调整。

~~~bash
python scripts/normal_boundary.py --manifest "$SCAN/reference_manifest.json" \
  --scan "$SCAN" --fixed "$FIXED" --dsine "$DSINE" \
  --prior "$PRIOR" --out "$SAVE/targets.json"
~~~

- manifest 的 views 每项含 view（原图名含扩展名）、shape_hw、K（fx、fy、cx、cy，整数像素中心）、mask_pixels 和 sha256。SCAN 下图名.npz 包含 ref（H×W×3）与 mask（H×W）。FIXED 和 DSINE 用去扩展名的 stem.npy，均为 float32 H×W×3。无效向量用零表示。
- 可省略 --prior 单独比较目标。指定后读取 scalar/stem.png（uint16）、depth_params_corrected.json 的 scale 和 offset，以及存在时的 calibration_audit.json。深度分区按每图有效域上的先验 Z 和 log Z 梯度分别取三分位，不把先验边缘当扫描真值。扰动仅看内部有效像素，偏移为正负 5% 的有效逆深度中位数，另测整体乘二。使用共同支持域，缓存目标与重建基准的平均差超过 0.25 度即停查。
- 同时指定 --predictions 和 --pred-manifest 可比较九个模型。清单有 models（目录）、views（顺序匹配）与 predictions（path、sha256）。路径按 predictions/模型目录名/图名.npz 组织，内含 normals（3×H×W）和 z。输出 targets 仅取扫描及两套目标的交集，rendered_only 取扫描与九个预测的交集，joint 要求以上全部有效。regions 在当前共同域上再取有效深度。统计以视角等权，不能把像素数当样本量。
- 每次使用新输出名。对照两次运行的 inputs_sha256。目标残差与 SfM 拟合内误差的 Pearson 相关只供探索，五张图不足以说明因果。

## 严格扫描域和交叉分组

M7a 和 M6a 使用带有额外布尔数组 strict 的扫描 NPZ，清单的每个视角须有 strict_pixels 和新文件摘要。strict 必须是原 mask 的子集。原扫描点、可见性和法线方向保持一致。收紧局部平面筛选时，5×5 窗口至少有 16 个采样，拟合 RMS 不超过 0.0015 + 0.00025 Z 米，最小与次小特征值之比不超过 0.05，Z 是相机深度（米）。不具备拟合统计量的旧 NPZ 需从原始扫描重建，不能只从法线值推断通过与否。

设 PRED 为含 predictions 子目录与 prediction_manifest.json 的目录，其他变量同上。

~~~bash
python scripts/normal_boundary.py --manifest "$SCAN/reference_manifest.json" \
  --scan "$SCAN" --fixed "$FIXED" --dsine "$DSINE" --prior "$PRIOR" \
  --predictions "$PRED/predictions" --pred-manifest "$PRED/prediction_manifest.json" \
  --stratify --out "$SAVE/stratified.json"
~~~

regions 使用原域三分位，strict_fixed 只收紧支持域并冻结切点，strict_refit 在严格域重取切点。三套结果都提供九个 z_LEVEL_grad_LEVEL 单元，LEVEL 为 low、mid 或 high。每个单元取同一视角两种边际分组的交集。并列切点归中组，空单元仅输出 pixels=0。九格之和应等于 prior_support，严格域两种分组的总体误差应相同。逐图等权后按同种子相减，报告种子间样本标准差。真实训练掩膜需另查训练日志。

## 隔离的更新目标对照

需已创建独立实验的 clean_code（含禁用测试评估的 train_optimized.py、experiments、protocol.json 和 base.patch）。LAG 指向新建的独立运行根目录。此操作只复制、检查并修改目标副本，保留完整前后摘要。

~~~bash
python scripts/prepare_lagged_control.py prepare "$CLEAN" "$LAG/clean_code"
python scripts/prepare_lagged_control.py verify "$CLEAN" "$LAG/clean_code"
~~~

使用相同固定法线训练参数和相同数据，入口指向 LAG/clean_code/train_optimized.py，模型输出与原批次隔离。新副本每次访问训练相机时缓存该图像同一分辨率上已脱离梯度的预测，下一次访问按 0.75 固定加 0.25 上次预测归一化。首次或上次预测无效时沿用原目标，保留原损失掩膜。不使用当前步预测作目标。只检验这一更新规则，不代表所有动态方法。日志必须出现 LAGGED_NORMAL_ACTIVE 并核对实际导入路径。CPU 缓存和传输会增加开销，不用于推断速度。缓存不随 checkpoint 保存，正式配对使用从头完整运行，禁止跨中断拼接。

训练前固定三种子与主要终点，全部配对模型训练通过后再比较 2 cm F1、完整率、准确率、RGB 和同域扫描角度。保留运行日程与退出码。未实测远端 GPU。
