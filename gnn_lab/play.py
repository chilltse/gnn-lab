"""可视化教学实验，无需服务器、API Key 或 LLM。

demo：信息在图神经网络中是如何传播的？
trace：错误信息在 Agent 系统中是如何传播的，纠正某个错误有没有价值？

这只是一个message passing的简单demo，没有反向传播


看demo结果：
uv run python -m gnn_lab.cli demo --steps 8 --out runs/demo

看trace结果：
uv run python -m gnn_lab.cli trace --seed 2 --target 5 --out runs/trace

"""

from pathlib import Path
import json
import numpy as np
import networkx as nx
import torch

from .agent import generate_episode, example
from .layers import GCN


def demo(args):
    """实验一：观察 GCN 的逐层信息传播，不涉及模型训练。"""

    import matplotlib
    matplotlib.use("Agg")  # 非交互式绘图，直接保存图片
    import matplotlib.pyplot as plt

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. 创建包含 7 个节点的链式图
    # 0 -- 1 -- 2 -- 3 -- 4 -- 5 -- 6
    g = nx.path_graph(7)

    # 将无向边转换为两条方向相反的有向边
    # edges.shape = [2, 12]
    # 第一行：消息发送者，第二行：消息接收者
    edges = torch.tensor([
        (a, b)
        for u, v in g.edges
        for a, b in [(u, v), (v, u)]
    ]).T

    # 2. 创建 GCN 层：输入和输出特征维度均为 1
    layer = GCN(1, 1)

    # 本实验不训练模型，因此不记录梯度
    with torch.no_grad():

        # 固定权重为 1、偏置为 0
        # 排除可学习参数的影响，主要观察图上的信息传播
        layer.linear.weight.fill_(1.)
        layer.bias.zero_()

        # 初始化节点特征，shape = [7, 1]
        # 只有节点 0 持有初始信号
        x = torch.zeros(7, 1)
        x[0] = 1.

        # 保存第 0 层（传播前）的节点状态
        values = [x.squeeze(-1).tolist()]

        # 3. 反复执行同一个 GCN 层
        # 每次传播最多扩展一个 hop
        for _ in range(args.steps):

            # 消息传递 + 邻居聚合 + 特征变换
            x = layer(x, edges)

            # 保存当前传播深度下所有节点的特征
            values.append(x.squeeze(-1).tolist())

    # 4. 绘制信息传播热力图
    # 横轴：节点编号
    # 纵轴：传播层数
    # 颜色：节点特征值
    fig, ax = plt.subplots(figsize=(7, 3))

    im = ax.imshow(
        values,
        aspect="auto",
        vmin=0,
        vmax=1
    )

    ax.set(
        xlabel="Node",
        ylabel="Layer",
        title="GCN diffusion (fixed weight = 1)"
    )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "diffusion.png", dpi=150)
    plt.close(fig)

    # 保存每一层的节点特征，方便进一步分析
    (out / "values.json").write_text(
        json.dumps(values, indent=2)
    )

    print(f"Wrote {out}/diffusion.png")


def trace(args):
    """实验二：观察 Agent 图中的错误传播与反事实干预。"""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. 生成可复现的模拟 Agent 交互过程
    rng = np.random.default_rng(args.seed)

    ep = generate_episode(rng, args.nodes)

    # 评估纠正目标节点的收益、成本等信息
    # repeats 控制重复评估次数
    s = example(ep, args.target, rng, args.repeats)

    # 2. 对比两种执行情况

    # Factual：按照原有机制执行，保留自然产生的错误
    before = ep.replay()

    # Counterfactual：对目标节点进行理想化纠错后重新执行
    # 用于观察纠正该节点是否能够减少后续错误
    after = ep.replay(intervention=args.target)

    # 3. 根据节点依赖关系构建有向图
    g = nx.DiGraph()
    g.add_nodes_from(range(args.nodes))

    # ep.parents[i]：节点 i 的所有上游依赖
    # j：上游节点
    # i：下游节点
    # r：关系类型（relation type）
    g.add_edges_from(
        (j, i, {"rel": r})
        for i, ps in enumerate(ep.parents)
        for j, r in ps
    )

    # 节点绘图坐标
    # 横坐标：节点编号
    # 纵坐标：节点的第 3 个特征值，加少量偏移避免重叠
    pos = {
        i: (i, int(ep.x[i, 2]) + .13 * (i % 3))
        for i in g
    }

    # 4. 分别绘制原始执行和干预后的执行结果
    fig, axes = plt.subplots(
        2, 1,
        figsize=(max(10, args.nodes * .7), 5.5)
    )

    titles = (
        "Factual replay",
        "Oracle correction at node " + str(args.target)
    )

    for ax, y, title in zip(axes, (before, after), titles):

        # 红色：错误节点
        # 青色：正确节点
        # 黄色边框：被干预的目标节点
        nx.draw_networkx_nodes(
            g, pos,
            ax=ax,
            node_color=[
                "#dc2626" if e else "#0d9488"
                for e in y
            ],
            node_size=430,
            edgecolors=[
                "#eab308" if i == args.target else "#ffffff"
                for i in g
            ],
            linewidths=2.5
        )

        nx.draw_networkx_labels(
            g, pos,
            ax=ax,
            font_color="white",
            font_size=9
        )

        # 不同关系类型使用不同线条
        # relation 0：实线
        # relation 1：虚线
        for r, style in [(0, "solid"), (1, "dashed")]:

            nx.draw_networkx_edges(
                g, pos,
                ax=ax,
                edgelist=[
                    (j, i)
                    for j, i, a in g.edges(data=True)
                    if a["rel"] == r
                ],
                style=style,
                connectionstyle="arc3,rad=0.14",
                arrows=True,
                alpha=.65
            )

        # 在线决策时的信息可见边界
        # 目标节点之后的执行结果尚不可知
        ax.axvline(
            args.target + .5,
            linestyle=":",
            color="gray"
        )

        ax.set_title(
            title + " | dotted boundary = online visibility"
        )
        ax.axis("off")

    # 保存可视化结果
    fig.tight_layout()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fig.savefig(out / "trace.png", dpi=150)
    plt.close(fig)

    # 5. 保存实验指标，供后续分析或监督学习使用
    result = {
        "seed": args.seed,
        "target": args.target,

        # 决策时可观察到的前缀节点数量
        "observed_prefix_nodes": args.target + 1,

        # 两种执行情况下各节点的错误状态
        "factual_errors": before.tolist(),
        "intervened_errors": after.tolist(),

        # 干预前后的估计失败概率
        "estimated_failure_before": s.failure_before,
        "estimated_failure_after": s.failure_after,

        # 理想纠错带来的收益
        "oracle_benefit": s.benefit,

        # 干预成本及净收益
        "cost": s.cost,
        "net_benefit": s.benefit - s.cost,

        # 完整图的边及其关系类型
        "edges": [
            [j, i, r]
            for i, ps in enumerate(ep.parents)
            for j, r in ps
        ]
    }

    (out / "trace.json").write_text(
        json.dumps(result, indent=2)
    )

    print(json.dumps(result, indent=2))