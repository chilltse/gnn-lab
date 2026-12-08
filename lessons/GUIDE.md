# 六课：从原理、代码到实验

## 01 · 一条边到底发生了什么？

打开 `layers.py`。每条有向边 `(j,i)` 表示 j 向 i 发送消息；`x[src]` 取得发送者表示，`index_add_(0,dst,...)` 把消息累加到接收者。`edges` 是 `[2,E]`，`x` 是 `[N,d]`，输出 `[N,h]`。没有 `N×N` 的邻接矩阵。

运行 `python -m gnn_lab.cli demo --steps 8`。输出是路径图上固定权重为 1 的 GCN，每层实际执行一遍图卷积。第 k 层节点最多获得 k-hop 信息（在有向图遵守边方向）。图像横轴节点、纵轴层数。这里没有训练，便于隔离传播机制。

试试看：改 `play.py` 的 `nx.path_graph` 为 `nx.star_graph(6)`，或改变初始激活位置；比较传播速度。再写一个稠密版 `D^-1/2 A D^-1/2 X W`，用 `test_gcn_matches_dense` 检查相等。注意 directed GCN 是本实验的扩展，而非原论文无向谱推导的直接结论。

## 02 · 不同聚合方式有什么实际区别？

**GCN**：加自环后，对每条边乘 `1/sqrt(deg(src)*deg(dst))`，再累加线性变换后的特征。图结构决定权重。

**GraphSAGE**：`W_self x_i + W_neighbor mean(x_j)`。区别在于自己的特征与邻居特征经过不同权重矩阵。此处完整聚合邻居，生产大图才需要采样；模型参数可跨新图共享，但本节点实验仍是 transductive。

**GAT**：`a_ij = softmax_j(LeakyReLU(a_s·Wh_j + a_d·Wh_i))`，每个 head 的入边系数总和为 1。`last_alpha` 只是聚合权重，不是因果贡献；在 GAT 中本身也有静态注意力限制。比较 PyG 的 GATv2。

**GIN**：`MLP((1+eps)x_i+sum_j x_j)`。与 mean 不同，sum 可保留邻居数量信息。GIN 表达性结论需要相应的单射等理论条件，并不意味着小网络总是能区分所有图。

**R-GCN**：不同关系使用不同的 W，关系内 mean，外部求和。适合 consumes / checks 等语义差异。当前没有 basis decomposition；关系很多时参数会变大。

**Local Graph Transformer**：用接收节点 Q、发送节点 K/V 做 scaled dot product，加入关系 bias，只在已有边上注意；不同于全局图 Transformer（Graphormer 等）。

练习：Karate 数据是 Zachary 的真实社交网络，目标为俱乐部派别，节点特征为度、聚类系数、邻居平均度、常数。它太小，不足以证明模型优劣。用 `node --model mlp/gcn/gat/sage/gin` 分别运行 3 个 seed。对 Cora 使用公开 mask，避免把 validation 和 test 混用。试 `--depth 2/4/8`，查看过平滑：计算 embedding 节点间平均 cosine similarity，并与分类性能对照。过平滑不是深层必然结果，观察后再下结论。

## 03 · 从节点分类到 link prediction

`experiments.py: link_split` 按无向无序对拆分，避免 (u,v) 与 (v,u) 跨集合；负样本来自全图非边并分开；训练 encoder 仅看到训练正边。使用 identity 特征而非由完整邻接计算的度，防止泄漏。因节点 ID 特征，这是 transductive 玩具实验，不是 inductive 泛化。

GAE：GCN encoder -> z；decoder `logit(u,v)=z_u^T z_v`。VGAE：输出 mu 和 logstd，训练使用 `mu+eps*exp(logstd)`，加 KL(q||N(0,I))，评估用 mu。这里固定负采样，KL 权重可调整，不是论文超参复现。Karate 补图枚举 O(N²)，只适合小图。

练习：比较 `--kind gae/vgae`，`--beta .001/.01/.1`，观察 AP/AUC 和 latent embedding。Agent 依赖图通常是有向图，内积对称 decoder 不适用；尝试 `z_src^T W z_dst`，仅从时间合法候选边采负样本，并将任务拆分为依赖可见性预测和因果影响预测。

## 04 · Graph Classification

`graph` 使用 MUTAG 公共分子数据集（188 个小图），图级标签、节点原子特征，图级 stratified split 70/15/15，非标准十折 benchmark。PyG DataLoader 通过不相交并图 batch，`d.batch` 标明每个节点属于哪个图。`global_add_pool` 用于 GIN，其余 mean。没有使用键特征；是教学选择。

练习：统一 pooling 再比较 GIN 和 GCN，隔离 pooling 的影响；加入键类型做 R-GCN；改为 stratified 多折并报告平均和标准差。小数据不能单 seed 宣称 SOTA。

## 05 · Agent 图：关系和时间

`agent.py` 先生成有向 DAG，每个节点都是一条 claim。`consumes` 表示上游信息被消费，`checks` 表示有检查作用的上游信息。第三类 `temporal` 用于消融实验。模拟器根据 parent 错误状态和 relation 计算当前错误概率，用统一随机数采样；真实错误状态不作为 feature。当前时刻 t 只能输入节点 0..t 及其已有边。

模型 `Diagnoser` 用共享 encoder 与两个 head：BCE 对当前 claim 错误分类、MSE 对反事实 benefit 回归。`temporal` 将 R-GCN 得到的可见节点表示按顺序送入 GRU，从而读取整个 prefix，不是实现 TGN 的事件 memory architecture。可对照非时序 R-GCN。不同参数量需匹配后才能归因收益。

运行 `trace`，虚线左边是模型可见范围，图右侧未来结果仅供离线实验解释。绿色正确、红色错误、黄边是干预节点、虚线边表示 checks。将 `--target` 改成其他节点，观察修正错误是否真的有帮助。

## 06 · 研究实验而不是玩具准确率

运行 `examples/compare.py`。查看同一 seed 下的 full、none、time、collapse、shuffle。所有关系消融复用相同样本、标签和 split；shuffle 只保持入度与 relation multiset，不保证出度。MLP、R-GCN、GRU 等模型参数量不同，因此报告参数、尝试匹配隐藏维度。当前 attention 类要求 hidden 是 4 的倍数。

重点读 `lessons/RESEARCH.md`，不要仅根据 AUC 或 MAE 选模型；看实际干预净收益、验证率、随机标签与分布移位。先定义实验假设，后运行 test。模型选择应使用新的验证设计，不从比较脚本的 test 结果反复选择。可做下一步：增加可见证据质量、改为有向依赖预测、引入实际 verifier 的误纠正、给相同任务多个候选节点做预算排序。
