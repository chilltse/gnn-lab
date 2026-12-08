"""Production library equivalents. Local transformer differs from scratch variant."""
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, GATv2Conv, GINConv, RGCNConv, TransformerConv

class PyGEncoder(nn.Module):
    def __init__(self,name,in_dim,hidden=32,depth=2,dropout=.2,relations=3):
        super().__init__(); self.name=name; self.dropout=dropout; self.layers=nn.ModuleList()
        for i in range(depth):
            d=in_dim if i==0 else hidden
            if name=='gcn': layer=GCNConv(d,hidden)
            elif name=='sage': layer=SAGEConv(d,hidden)
            elif name in ('gat','gatv2'): layer=(GATConv if name=='gat' else GATv2Conv)(d,hidden//4,heads=4)
            elif name=='gin': layer=GINConv(nn.Sequential(nn.Linear(d,hidden),nn.ReLU(),nn.Linear(hidden,hidden)),train_eps=True)
            elif name=='rgcn': layer=RGCNConv(d,hidden,relations)
            elif name=='transformer': layer=TransformerConv(d,hidden//4,heads=4)
            elif name=='mlp': layer=nn.Linear(d,hidden)
            else: raise ValueError(name)
            self.layers.append(layer)
    def forward(self,x,edges,edge_type=None):
        import torch
        for layer in self.layers:
            if self.name=='rgcn': x=layer(x,edges,edge_type if edge_type is not None else torch.zeros_like(edges[0]))
            elif self.name=='mlp': x=layer(x)
            else: x=layer(x,edges)
            x=F.dropout(F.relu(x),self.dropout,self.training)
        return x
