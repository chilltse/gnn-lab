# 阅读资料与实现对应

以下是学习入口，不是代码的复现声明。

- GCN: Kipf & Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907).
- GraphSAGE: Hamilton et al., [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216).
- GAT: Veličković et al., [Graph Attention Networks](https://arxiv.org/abs/1710.10903); GATv2: [How Attentive are Graph Attention Networks?](https://arxiv.org/abs/2105.14491).
- GIN: Xu et al., [How Powerful are Graph Neural Networks?](https://arxiv.org/abs/1810.00826).
- R-GCN: Schlichtkrull et al., [Modeling Relational Data with Graph Convolutional Networks](https://arxiv.org/abs/1703.06103).
- Graph TransformerConv: [Masked Label Prediction](https://arxiv.org/abs/2009.03509).
- VGAE: Kipf & Welling, [Variational Graph Auto-Encoders](https://arxiv.org/abs/1611.07308).
- TGN (进阶，未实现): [Temporal Graph Networks](https://arxiv.org/abs/2006.10637).
- 官方算子 API: [PyG nn](https://pytorch-geometric.readthedocs.io/en/stable/modules/nn.html); [Planetoid](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.datasets.Planetoid.html); [TUDataset](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.datasets.TUDataset.html).
- Karate 数据：[NetworkX Zachary's Karate Club graph](https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.karate_club_graph.html).
- Agent failure attribution: [AFANet](https://arxiv.org/abs/2608.18575)（图模型，错误归因）；[GraphTracer](https://arxiv.org/abs/2510.10581)（信息依赖图，区别于 GNN 分类器）；[EIB-Learner](https://aclanthology.org/2025.emnlp-main.623/)（GNN 模拟通信传播、优化拓扑）；[G-Designer](https://proceedings.mlr.press/v267/zhang25cu.html)（图生成、通信拓扑）。
