"""Readable sparse message passing using only PyTorch. No dense N x N adjacency."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def aggregate(x, dst, n):
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, dst, x)


def degree(dst, n, dtype):
    return torch.bincount(dst, minlength=n).to(dtype=dtype)


def self_loops(edges, n):
    edges = edges[:, edges[0] != edges[1]]
    ids = torch.arange(n, device=edges.device)
    return torch.cat([edges, torch.stack([ids, ids])], dim=1)


def segment_softmax(scores, dst, n):
    """Stable softmax over incoming edges independently for each attention head."""
    if scores.shape[0] == 0:
        return scores
    index = dst[:, None].expand_as(scores)
    maxima = scores.new_full((n, scores.shape[1]), -torch.inf)
    maxima.scatter_reduce_(0, index, scores.detach(), reduce="amax", include_self=True)
    exp = (scores - maxima[dst]).exp()
    return exp / aggregate(exp, dst, n)[dst].clamp_min(1e-12)


class GCN(nn.Module):
    """Kipf-Welling normalization. Exact standard operator on undirected graphs.
    On directed graphs, use incoming-degree normalization as an explicit extension.
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, edges, edge_type=None):
        src, dst = self_loops(edges, len(x))
        inv = degree(dst, len(x), x.dtype).clamp_min(1).rsqrt()
        messages = self.linear(x)[src] * (inv[src] * inv[dst])[:, None]
        return aggregate(messages, dst, len(x)) + self.bias


class SAGE(nn.Module):
    """Full-neighborhood mean GraphSAGE (no sampling in this small lab)."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.root = nn.Linear(in_dim, out_dim)
        self.neighbor = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edges, edge_type=None):
        src, dst = edges
        mean = aggregate(x[src], dst, len(x)) / degree(dst, len(x), x.dtype).clamp_min(1)[:, None]
        return self.root(x) + self.neighbor(mean)


class GAT(nn.Module):
    """Original additive GAT, multi-head concatenation; inspect last_alpha in eval."""
    def __init__(self, in_dim, out_dim, heads=4):
        super().__init__()
        if out_dim % heads:
            raise ValueError("out_dim must be divisible by heads")
        self.heads, self.dim = heads, out_dim // heads
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.dim))
        self.a_dst = nn.Parameter(torch.empty(heads, self.dim))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.last_alpha = None

    def forward(self, x, edges, edge_type=None):
        src, dst = self_loops(edges, len(x))
        z = self.linear(x).reshape(len(x), self.heads, self.dim)
        scores = F.leaky_relu((z[src] * self.a_src).sum(-1) + (z[dst] * self.a_dst).sum(-1), 0.2)
        alpha = segment_softmax(scores, dst, len(x))
        self.last_alpha = (torch.stack([src, dst]).detach(), alpha.detach())
        return aggregate(z[src] * alpha[..., None], dst, len(x)).flatten(1) + self.bias


class GIN(nn.Module):
    """Sum aggregation + learnable epsilon + MLP (GIN)."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))

    def forward(self, x, edges, edge_type=None):
        src, dst = edges
        return self.mlp((1 + self.eps) * x + aggregate(x[src], dst, len(x)))


class RGCN(nn.Module):
    """Relation-specific mean aggregation + root transform; no basis decomposition."""
    def __init__(self, in_dim, out_dim, relations=3):
        super().__init__()
        self.root = nn.Linear(in_dim, out_dim)
        self.transforms = nn.ModuleList(nn.Linear(in_dim, out_dim, bias=False) for _ in range(relations))

    def forward(self, x, edges, edge_type=None):
        src, dst = edges
        if edge_type is None:
            edge_type = torch.zeros_like(src)
        out = self.root(x)
        for r, transform in enumerate(self.transforms):
            mask = edge_type == r
            s, d = src[mask], dst[mask]
            out = out + aggregate(transform(x[s]), d, len(x)) / degree(d, len(x), x.dtype).clamp_min(1)[:, None]
        return out


class GraphAttention(nn.Module):
    """Local dot-product graph transformer-style operator, not full Graphormer."""
    def __init__(self, in_dim, out_dim, heads=4, relations=3):
        super().__init__()
        if out_dim % heads:
            raise ValueError("out_dim must be divisible by heads")
        self.heads, self.dim = heads, out_dim // heads
        self.q, self.k, self.v = (nn.Linear(in_dim, out_dim) for _ in range(3))
        self.root = nn.Linear(in_dim, out_dim)
        self.edge_bias = nn.Embedding(relations, heads)

    def forward(self, x, edges, edge_type=None):
        src, dst = edges
        q, k, v = [m(x).reshape(len(x), self.heads, self.dim) for m in (self.q, self.k, self.v)]
        if edge_type is None:
            edge_type = torch.zeros_like(src)
        score = (q[dst] * k[src]).sum(-1) / math.sqrt(self.dim) + self.edge_bias(edge_type)
        alpha = segment_softmax(score, dst, len(x))
        return self.root(x) + aggregate(v[src] * alpha[..., None], dst, len(x)).flatten(1)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, edges, edge_type=None):
        return self.linear(x)


LAYERS = {"mlp": MLP, "gcn": GCN, "sage": SAGE, "gat": GAT, "gin": GIN, "rgcn": RGCN, "transformer": GraphAttention}


class Encoder(nn.Module):
    def __init__(self, name, in_dim, hidden=32, depth=2, dropout=0.2, relations=3):
        super().__init__()
        layer = LAYERS[name]
        self.layers = nn.ModuleList(layer(in_dim if i == 0 else hidden, hidden, **({"relations": relations} if name in {"rgcn", "transformer"} else {})) for i in range(depth))
        self.dropout = dropout

    def forward(self, x, edges, edge_type=None):
        for layer in self.layers:
            x = F.dropout(F.relu(layer(x, edges, edge_type)), self.dropout, self.training)
        return x
