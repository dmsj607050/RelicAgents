# RelicAgents

三维碎片刚体重组工程。默认使用 **RelicAgents v2.0**。RelicGeometry 是几何底座，RelicWorld 是交互环境。两者随工程发布。

| 命令中的版本 | 用途 | 旧工程对应名称 |
| --- | --- | --- |
| geometry | RelicGeometry 几何基线 | V5 Stage 1 |
| v1.0 | 从固定候选中进行视觉筛选，仅保留训练与基准复评入口 | V5 Stage 2 |
| v2.0 | 双 LoRA 闭环推理，默认稳定版 | BronzeWorld V3 |
| v3.0-dev | 根据观察价值选择接缝，实验版 | RelicWorld V4 |

版本映射见 [configs/releases.json](configs/releases.json)。历史日志沿用生成时的名称。开发版在初步实验中尚未证明精度增益。

## 快速开始

本仓库发布源码、配置、测试和文档。模型基座、LoRA 适配器、求解器知识库、价值头、数据集和实验结果需另行准备。仅克隆源码即可查看命令与版本。安装几何依赖后，可用自己的三角网格运行纯几何初解。

```bash
cd RelicAgents
python relic.py versions
python relic.py --help
python -m pip install numpy scipy trimesh pillow rtree
python relic.py assemble --mode geometry --domain artifact --out outputs/demo piece1.ply piece2.ply
```

8B 推理需要兼容的 CUDA 和量化环境，依赖版本见 requirements.txt。默认离线加载 models/Qwen3-VL-8B-Instruct，也可设置 RELIC_BASE。v2.0 需要 checkpoints/v2/ 下对应域的 policy 与 verifier 适配器，例如 artifact_policy 和 artifact_verifier。v3.0-dev 还需 checkpoints/v3-dev/ 下对应的 artifact.json 或 everyday.json。以下完整性检查和集成测试需要相应资产与开发数据。

### 拼接自己的碎片

输入为明确列出的三角网格。文件顺序对应从 1 开始的碎片编号。请另外保存完整器物，不将其加入输入。选择 artifact 或 everyday 对应的适配器。输出目录需为新路径。

```bash
python relic.py assemble --mode v2.0 --domain artifact --out outputs/my_object piece1.ply piece2.ply piece3.ply
```

可切换为 geometry 或 v3.0-dev。direct 和 primary 分别是开发版直接选观察、限制首接缝的实验对照。输出包含 model.ply、poses.json 和 trace.json。geometry 在这个入口只返回交互环境的几何初解。复现官方几何基准请用 evaluate geometry。

### 验证工程

```bash
python relic.py prepare everyday_dev_train_002 everyday_dev_train_011
python relic.py smoke
python relic.py test
python relic.py test-model
```

smoke 用快速路径检查模型与位姿导出。test 含环境、观察、回退和监督一致性测试。test-model 在同一慢路径快照上调用两种真实策略，需要空闲 GPU。模型测试前使用 CUDA_VISIBLE_DEVICES 选择设备。缓存只用于本机生成的可信快照。旧工程 pickle 中保留了原包名，需重新 prepare。

## 工程目录

| 目录 | 主要内容 |
| --- | --- |
| agents | 开发版观察控制器、区域及模态选择 |
| relicworld | 环境、状态、动作、渲染、基础策略与双 LoRA 调度 |
| geometry | RelicGeometry 断口分析、配准、位姿图和求解器 |
| learning | 轨迹挖掘、策略训练、反事实反馈、价值拟合 |
| evaluation | 指标、几何基线、静态复评、稳定版全量入口和开发版小样本评测 |
| models | 本地视觉语言模型及加载工具 |
| checkpoints | 几何知识库、两套静态适配器、四套双角色适配器、两份开发版价值头 |
| datasets | 开发样本、19 份训练反馈、官方几何记录与静态评测图像 |
| configs | 版本和路径解析 |
| scripts、tests | 数据准备、重组、完整性检查和回归测试 |
| outputs | 新实验的独立输出和缓存 |

## 训练、评测与历史记录

详见 [实验命令](docs/experiments.md)。默认输出写入当前工程的 outputs。旧工程、在跑任务、历史缓存和论文不由此入口维护。目录表中的运行资产由使用者在本地配置。
