# AutoDL 法线角度评估

将包中的三个脚本解压到现有 `efficiency_plan.py` 旁边。训练冻结记录包含旧脚本的哈希，因此评估使用独立入口。

```bash
cd /autodl-fs/data/eth3d_delivery_area/tools/geometry_efficiency_20261205
bash tagsfast-normal.sh --scene electro --seeds 0
bash tagsfast-normal.sh --scene electro --seeds 0 1 2
bash tagsfast-normal.sh --scene delivery --include-tv-off --seeds 0 1 2
```

每条独立执行，所选组与种子的 30k 模型须先训练完成。Electro 评估 depth-only、DSINE、固定法线。Delivery 加 TV-off 后四组共同评分。省略 `--include-tv-off` 可复现原三组协议。每个视角先取本次所有模型的有效像素交集，再算相对 DSINE 的平均夹角，对六个视角等权平均。不同批次可能使用不同掩膜，论文采用一次包含全部配对种子的正式运行。

结果写入实验根目录下 `audit/geometry_efficiency_20261205/{electro,delivery_speed}/normal_evaluation/run_*/`。models.json 记录模型路径，normal_angles.json 含逐视角覆盖率和角度，summary.json 含逐种子度数、均值及样本标准差。单种子标准差为 null。环境沿用现有 TAGS Python 和 GPU 0。
