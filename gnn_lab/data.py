from dataclasses import dataclass
from pathlib import Path
import networkx as nx
import numpy as np
import torch

@dataclass
class NodeData:
    x: torch.Tensor
    edges: torch.Tensor
    y: torch.Tensor
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


def karate(seed=42):
    """Zachary's real friendship network, 34 people; structural features only.
    Stratified teaching split, not a standardized benchmark. No club labels in x.
    """
    g = nx.karate_club_graph()
    pairs = [(u,v) for u,v in g.edges for u,v in [(u,v),(v,u)]]
    edges = torch.tensor(pairs, dtype=torch.long).T.contiguous()
    x = torch.tensor([[g.degree(i)/33, nx.clustering(g,i), nx.average_neighbor_degree(g)[i]/33, 1.0] for i in g], dtype=torch.float)
    y = torch.tensor([int(g.nodes[i]['club'] == 'Officer') for i in g])
    rng = np.random.default_rng(seed)
    splits = [[], [], []]
    for c in (0,1):
        ids = rng.permutation(np.flatnonzero(y.numpy()==c))
        for dest, part in zip(splits, [ids[:4], ids[4:8], ids[8:]]):
            dest.extend(part.tolist())
    masks = [torch.tensor(s, dtype=torch.long) for s in splits]
    return NodeData(x, edges, y, *masks)


def require_pyg():
    try:
        import torch_geometric
    except ImportError as exc:
        raise SystemExit('Install optional dependencies: pip install -e ".[pyg]"') from exc


def load_node(name, seed, root):
    if name == 'karate':
        return karate(seed)
    require_pyg()
    from torch_geometric.datasets import Planetoid
    from torch_geometric.transforms import NormalizeFeatures
    d = Planetoid(str(Path(root)/name), name={'cora':'Cora','citeseer':'CiteSeer','pubmed':'PubMed'}[name], transform=NormalizeFeatures())[0]
    return NodeData(d.x, d.edge_index, d.y, *[m.nonzero(as_tuple=True)[0] for m in (d.train_mask,d.val_mask,d.test_mask)])
