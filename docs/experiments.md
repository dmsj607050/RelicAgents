# 训练和对照评测

以下命令在工程根目录执行。先激活已安装依赖的 Python 环境。自行设置 CUDA_VISIBLE_DEVICES 选择空闲卡。默认单卡。外部官方数据集由 RELIC_BREAKING_BAD 指定，评测只读取原数据。

```bash
export RELIC_BREAKING_BAD=/path/to/breaking_bad_original
python relic.py evaluate geometry artifact --workers 4
python relic.py evaluate v1.0 artifact
python relic.py evaluate v2.0 everyday --cpu-workers 8 --shard-id 0 --num-shards 1
```

后两条默认读取已复制的 datasets/geometry 下的参考结果，分别可通过 --cpu-jsonl、--geometry-jsonl 指定其他文件。重新跑几何不会覆盖参考记录。若更改划分或随机种子，必须同步生成匹配的几何记录。v2.0 支持分片续跑，换配置时请选择新 --out-dir。开发版仅提供 pilot，对照实验未扩展到全量评测。

## 角色训练

```bash
python relic.py trajectories --subset artifact --out-dir outputs/artifact_traj --max-cases 100 --workers 4
python relic.py train --role policy --traj-json outputs/artifact_traj/decision_trajectories.json --img-dir outputs/artifact_traj/images --out-dir outputs/artifact_policy
python relic.py train --role verifier --traj-json outputs/artifact_traj/decision_trajectories.json --img-dir outputs/artifact_traj/images --out-dir outputs/artifact_verifier
```

同域训练与评价。训练命令不自动替换稳定版适配器。复评新权重可在 evaluate v2.0 后显式传 --policy-adapter 和 --verifier-adapter。train-static 和 build-kb 的历史训练参数见对应 --help。build-kb 为早期知识库实验，独立输出，不自动用于正式评测。

## 开发版

用已保存的反事实训练反馈重现两个价值头。输出默认在 outputs/trained_heads。环境变量 RELIC_HEADS 同时控制拟合写入和推理读取，复现实验时使用全新目录。

```bash
export RELIC_FEEDBACK="$PWD/datasets/feedback"
export RELIC_HEADS="$PWD/outputs/trained_heads"
python relic.py fit artifact
python relic.py fit everyday
python relic.py audit
unset RELIC_FEEDBACK RELIC_HEADS
```

重新生成数据时，先准备数据，再执行操作矩阵、观察采集和独立核验。示例使用官方训练划分中的开发样本。两个域分别训练，不用官方 val 拟合。prepare 不带参数将生成 90 个缓存。matrix 参数为最大片数，mine 数值是按片数排序的样本前缀。快路径及缺少完整矩阵的状态不参与拟合。

```bash
python relic.py prepare
python relic.py matrix 8
python relic.py mine everyday 21
python relic.py credit everyday
python relic.py fit everyday
RELIC_HEADS="$PWD/outputs/trained_heads" python relic.py pilot everyday v2.0,direct,v3.0-dev 2
```

pilot 仅在 dev_val 中每域选取至少三片的慢路径样本。不同模式共用环境步数上限，视觉模型调用次数可能不同。变更策略或配置前设置新的 RELIC_RUNS 路径并重建缓存，以免复用已有的同名结果。默认加载 checkpoints/v3-dev 的冻结价值头。

## 资产核验

python relic.py check 校验两个域的知识库、适配器、价值头、开发清单和静态观察文件，并计算公共文件树摘要。--strict 要求存在基座。--weights 单独核对四个大模型分片。docs/source_baseline.sha256 保留旧版来源清单，需在原 RelicWorldV4 下核对。运行结果、旧工程记录和外部官方原始数据不计入新工程公共文件树。
