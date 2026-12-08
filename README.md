# GNN Learning Lab · 从零到 Agent 信息诊断

一个 CPU 优先、可离线学习的图神经网络教学仓库。代码是小规模实验实现，不是生产训练框架，也不是任何论文的官方复现。核心模型直接使用 PyTorch；真实公开数据集和官方算子对照可选用 PyTorch Geometric (PyG)。不调用任何 LLM、不需要 API key。

## 1. 五分钟开始

推荐 Python 3.10–3.12。在解压后的 `gnn-lab` 目录执行：

```bash
python -m venv .venv
source .venv/bin/activate  # macOS / Linux; Windows: .venv\Scripts\activate
python -m pip install -e .
python -m gnn_lab.cli --help
python -m gnn_lab.cli demo
python -m gnn_lab.cli node --model gcn
python -m gnn_lab.cli trace --seed 42
```

已安装兼容 PyTorch 的 Conda 环境也可以直接 `pip install -e .`，无需重装 CUDA。PyTorch GPU 版请按 [官方安装指南](https://pytorch.org/get-started/locally/) 选择；`--device cpu` 强制 CPU，`--device cuda` 显式使用 CUDA。默认自动选择 CUDA 或 CPU，不自动使用 MPS。依赖首次安装需要联网；Karate Club 数据由 NetworkX 提供，运行基础实验无需再联网。每个实验建议使用不同 `--out`，同目录会覆盖旧结果。

**不安装任何依赖也能玩：双击 `playground.html`。** 里面可以选择 GCN/SAGE 的简化固定权重消息传递、改变传播层数、改变输入；还能对一个有真实结构方程的合成 DAG 进行单节点干预，观察下游错误变化。网页是独立教学演示，不加载训练权重，不等于模型实验。

## 2. 学习路线

| 课 | 目标 | 实验 |
|---|---|---|
| 01 | Graph、邻接、方向、Message Passing | `demo` / playground |
| 02 | GCN、GraphSAGE、GAT、GIN | `node`：真实 Karate Club，选做 Cora |
| 03 | 链路预测与潜变量 | `link --kind gae` / `vgae` |
| 04 | Graph-level 表示与 pooling | `graph --model gin`：MUTAG（需 PyG） |
| 05 | 关系类型、方向、时序与诊断 | `agent --model rgcn` / `transformer` / `temporal` |
| 06 | 因果干预、验证收益、OOD、消融 | `trace` / `examples/compare.py` |

中文逐课讲解见 [lessons/GUIDE.md](lessons/GUIDE.md)，研究边界见 [lessons/RESEARCH.md](lessons/RESEARCH.md)。Notebook [notebooks/01_walkthrough.ipynb](notebooks/01_walkthrough.ipynb) 可直接运行：

```bash
pip install -e '.[dev]'
jupyter lab
python -m pytest -q
```

## 3. 常见模型与实际代码

| 模型 | 原生 | PyG 对照 | 学习重点 |
|---|---|---|---|
| MLP | 是 | 是 | 无图基线 |
| GCN | 是 | GCNConv | 自环与度归一化 |
| GraphSAGE | 是 | SAGEConv | self + mean neighbor；未实现采样 |
| GAT | 是 | GATConv | multi-head additive attention |
| GATv2 | 否 | GATv2Conv | 动态注意力 |
| GIN | 是 | GINConv | sum + MLP 与图分类 |
| R-GCN | 是 | RGCNConv | 多关系；无 basis decomposition |
| Local Graph Transformer | 是 | TransformerConv | Q/K/V、邻居 attention；两实现并不完全等价 |
| GAE / VGAE | 是 | 未封装 | inner-product decoder、KL |
| 时序图模型 | R-GCN + GRU | 否 | 只看在线 prefix 的时序 readout；非 TGN 复现 |

Agent 实验使用单一 claim 节点类型、多种有向关系，是异构关系图的入门，而不是完整 HGT/HeteroData 多节点类型架构。

## 4. 实际实验命令

```bash
# 真实社交网络，34 节点（小样本教学，不做 SOTA 对比）
python -m gnn_lab.cli node --model mlp --out runs/karate-mlp
python -m gnn_lab.cli node --model gat --out runs/karate-gat
python -m gnn_lab.cli node --model sage --out runs/karate-sage
python -m gnn_lab.cli node --model gcn --depth 6 --out runs/deep-gcn
# 真实图的链路预测，训练邻接中没有验证/测试正边
python -m gnn_lab.cli link --kind gae --out runs/gae
python -m gnn_lab.cli link --kind vgae --out runs/vgae
# 公共数据集与 PyG 对照：首次下载需要网络
pip install -e '.[pyg]'
python -m gnn_lab.cli node --dataset cora --model gcn --backend pyg --epochs 150 --out runs/cora
python -m gnn_lab.cli node --dataset cora --model gatv2 --backend pyg --out runs/cora-gatv2
python -m gnn_lab.cli graph --model gin --backend pyg --out runs/mutag
# 合成 Agent 图：在线当前节点的错误概率与 oracle 纠正价值
python -m gnn_lab.cli agent --model rgcn --out runs/agent-rgcn
python -m gnn_lab.cli agent --model temporal --out runs/agent-temporal
python -m gnn_lab.cli agent --model rgcn --ablation shuffle --out runs/agent-shuffle
# 多 seed 实验：8 个预定义对比 x 3 seeds。可先用小参数体验
python examples/compare.py --seeds 42 --epochs 3 --train-size 48 --eval-size 24 --repeats 4 --out runs/quick-compare
python examples/compare.py --out runs/full-compare
```

每次训练保存 `result.json`（参数、环境、学习曲线原始数据、测试指标）、`learning.png`、`model.pt`（state_dict）。节点实验保存 `embeddings.npz`，GAT 额外保存注意力权重。链路实验保存划分和 latent embedding。Agent 实验保存预测数组和域外 OOD 指标。不要加载不可信的 `.pt` 文件。测试集只用于选定 checkpoint 后的评估，不用于选择 epoch；比较模型如需调参，应另设验证协议。

## 5. 代码地图

```
gnn_lab/
  layers.py       # 手写 sparse message passing, 7 kinds
  pyg_models.py   # 可选官方 PyG 算子对照
  data.py         # Karate Club / Planetoid 数据
  agent.py        # SCM 模拟器、配对 replay、prefix、batch、双任务模型
  experiments.py  # 训练、验证、测试、GAE/VGAE、MUTAG
  play.py         # 可视化传播与反事实轨迹
  cli.py          # 命令行入口
  utils.py        # seed、指标、结果保存
examples/compare.py
lessons/          # 教程、练习、研究边界、阅读资料
notebooks/        # 逐步运行的 notebook
tests/            # 单测
verified_examples/ # 当前交付环境真实运行的输出（非 benchmark）
playground.html   # 独立互动网页
```

## 6. 可信度和边界

- Karate 是真实数据，Cora/CiteSeer/PubMed 和 MUTAG 是可选真实数据；Agent 图为明确标注的合成 SCM，不是真实 LLM/AIOps 轨迹。
- 有向边约定 `edge_index[0]=source, edge_index[1]=destination`；R-GCN 不自动加反向边，在线模型不会读取未来节点。
- Agent label 依赖已知模拟方程，修正为 oracle 介入。真实系统有错误检测失败、误纠正、环境变化等风险，不能照搬。
- 默认模拟器的影响标签稀疏，学不到有效政策是正常且值得研究的结果。不要用低 MAE 直接宣称有效，也不要调测试集直到出现正收益。
- PyG 未安装在交付验证环境中，真实数据下载及可选 PyG 运行路径未执行；请在联网环境使用官方安装指南验证。见 `verified_examples/README.md`。
- CPU 复现以固定 seed 为主；CUDA scatter 操作可能非确定性，跨 PyTorch/硬件不保证逐位一致。

## 7. 参考文献

见 [lessons/REFERENCES.md](lessons/REFERENCES.md)。本项目为独立教学代码，不是这些论文的官方实现。
