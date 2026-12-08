"""Training loops, validation selection, held-out evaluation, runnable on CPU

正式的模型训练模块。
之前play.py中的 demo() 和 trace() 只是演示信息传播、模拟错误和生成监督信号，而从这个文件开始，才真正涉及：
- 模型参数初始化。
- GNN 前向传播。
- Loss Function。
- Backpropagation。
- Optimizer 参数更新。
- 验证集模型选择与测试集评估。


函数	学习任务	输入	预测目标
node()	Node Classification	一张图	每个节点的类别
link()	Link Prediction	一张不完整的图	两个节点之间是否存在边
graph()	Graph Classification	多张图	每张图的类别
agent()	Agent Diagnosis	Agent 信息依赖图	节点错误概率、干预收益


"""
"""GNN 教学实验：训练、验证集选模、独立测试（支持 CPU）。"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
from .layers import Encoder, GCN, LAYERS
from .data import load_node, require_pyg
from .utils import seed_all, device_for, save_run, snapshot, binary_metrics
from .agent import make_samples, collate, Diagnoser


# ==================== 公共编码器 ====================
def build_encoder(args, in_dim):
    """根据 CLI 参数选择手写 GNN 或 PyG 实现。"""
    if args.backend == 'native':
        return Encoder(
            args.model, in_dim, args.hidden, args.depth, args.dropout
        )
    require_pyg()
    from .pyg_models import PyGEncoder
    return PyGEncoder(
        args.model, in_dim, args.hidden, args.depth, args.dropout
    )


# ==================== 1. 节点分类 ====================
class NodeModel(nn.Module):
    def __init__(self, encoder, hidden, classes):
        super().__init__()
        self.encoder = encoder
        # 将每个节点的 hidden 维表示映射为各类别的 logits。
        self.head = nn.Linear(hidden, classes)

    def forward(self, x, e):
        # x: [N, F]，e: [2, E]；输出: [N, classes]。
        return self.head(self.encoder(x, e))


def node(args):
    seed_all(args.seed)
    dev = device_for(args.device)
    d = load_node(args.dataset, args.seed, args.data)

    # x: 节点特征；e: 边；y: 类别标签；tr/va/te: 数据集索引或掩码。
    x, e, y, tr, va, te = [
        getattr(d, k).to(dev)
        for k in ('x', 'edges', 'y', 'train', 'val', 'test')
    ]
    model = NodeModel(
        build_encoder(args, x.shape[1]), args.hidden, int(y.max()) + 1
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)

    # 保存验证损失最低的模型，而不是直接使用最后一轮的模型。
    best = float('inf')
    state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        # 整张图参与前向传播，但只有训练节点的标签参与 Loss。
        loss = F.cross_entropy(model(x, e)[tr], y[tr])
        loss.backward()
        opt.step()

        # 验证阶段：关闭 dropout 等训练行为，不记录梯度。
        model.eval()
        with torch.no_grad():
            pred = model(x, e)
            vl = F.cross_entropy(pred[va], y[va]).item()
        if vl < best:
            best = vl
            state = snapshot(model)
            best_epoch = epoch
        history.append({'epoch': epoch, 'train_loss': loss.item(), 'val_loss': vl})

    # 恢复最佳模型，再评估测试集；argmax 选择得分最高的类别。
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        z = model.encoder(x, e)
        pred = model.head(z).argmax(-1)
    metrics = {
        'test_accuracy': (pred[te] == y[te]).float().mean().item(),
        'val_accuracy': (pred[va] == y[va]).float().mean().item(),
        'best_epoch': best_epoch,
        'parameters': sum(p.numel() for p in model.parameters()),
    }
    save_run(args.out, args, metrics, history)
    torch.save(model.state_dict(), Path(args.out) / 'model.pt')
    # 导出学习后的节点表示、真实类别和预测类别。
    np.savez(
        Path(args.out) / 'embeddings.npz',
        z=z.cpu().numpy(), y=y.cpu().numpy(), prediction=pred.cpu().numpy()
    )
    if args.model == 'gat' and args.backend == 'native':
        # 额外保存最后一个 GAT 层的注意力系数。
        edges, alpha = model.encoder.layers[-1].last_alpha
        np.savez(
            Path(args.out) / 'attention.npz',
            edges=edges.cpu().numpy(), alpha=alpha.cpu().numpy()
        )


# ==================== 2. 链接预测：GAE / VGAE ====================
class Autoencoder(nn.Module):
    def __init__(self, in_dim, hidden, variational):
        super().__init__()
        self.enc = GCN(in_dim, hidden)
        self.mu = GCN(hidden, 16)
        # VGAE 额外预测 log(sigma)；普通 GAE 不需要分布参数。
        self.logstd = GCN(hidden, 16) if variational else None

    def forward(self, x, e):
        h = F.relu(self.enc(x, e))
        mu = self.mu(h, e)
        if self.logstd is None:
            # GAE：直接使用 16 维节点向量，KL 正则为 0。
            return mu, mu.new_zeros(())

        # VGAE：重参数化采样，限制 logstd 的数值范围。
        ls = self.logstd(h, e).clamp(-6, 2)
        z = mu + torch.randn_like(mu) * ls.exp() if self.training else mu
        # KL(q(z|x,e) || N(0,I))：按节点求和后取均值。
        kl = -.5 * (1 + 2 * ls - mu.square() - (2 * ls).exp()).sum(-1).mean()
        return z, kl

    @staticmethod
    def decode(z, e):
        # 对每条候选边，计算两个端点的向量内积，返回边的 logits。
        return (z[e[0]] * z[e[1]]).sum(-1)


def link_split(edges, n, seed):
    """无向边划分：去除反向边重复，负样本不能是真实边。"""
    rng = np.random.default_rng(seed)
    # (i,j) 和 (j,i) 统一为较小编号在前；排除自环。
    pos = sorted({
        tuple(sorted((int(i), int(j))))
        for i, j in edges.T.tolist() if i != j
    })
    allpos = set(pos)
    # 枚举所有不存在的无向边；只适用于这里的小图。
    neg = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in allpos]
    if len(neg) < len(pos):
        raise ValueError('graph too dense for this teaching split')
    rng.shuffle(pos)
    rng.shuffle(neg)
    neg = neg[:len(pos)]
    # 正负样本分别按约 70% / 15% / 15% 划分。
    a, b = int(.7 * len(pos)), int(.85 * len(pos))

    def tens(x):
        return torch.tensor(x, dtype=torch.long).reshape(-1, 2).T.contiguous()

    p = [tens(pos[:a]), tens(pos[a:b]), tens(pos[b:])]
    q = [tens(neg[:a]), tens(neg[a:b]), tens(neg[b:])]
    return p, q