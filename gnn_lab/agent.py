"""A controlled synthetic information-flow SCM, NOT an LLM benchmark.

A task is a DAG of claims. Edges are actual simulator dependencies, which in
real agents would need to be estimated. A claim is erroneous if a shared
uniform draw is below its conditional error probability. Correcting a claim
intervenes on that variable; all descendants are then recomputed with the same
exogenous noise. Online examples expose a prefix, never its future graph.
"""
from dataclasses import dataclass
import numpy as np
import torch
from .layers import Encoder
from torch import nn

RELATIONS = ('consumes', 'checks', 'temporal')
FEATURES = ('source_risk_proxy', 'confidence_proxy', 'check_role', 'time_scaled', 'observed_cost')

@dataclass
class Episode:
    parents: list
    base: np.ndarray
    noise: np.ndarray
    x: np.ndarray
    costs: np.ndarray

    def replay(self, noise=None, intervention=None):
        """Return 0/1 error states in topological order, with optional do(error=0)."""
        noise = self.noise if noise is None else noise
        errors = np.zeros(len(self.base), dtype=np.int64)
        for i, parents in enumerate(self.parents):
            if intervention == i:
                continue
            # Wrong evidence can propagate via consumes. Check edges mitigate
            # only when the checking information is correct. Multiple parents
            # interact; these are stipulated simulator equations, not evidence.
            risk = self.base[i]
            for j, r in parents:
                risk += (0.38*errors[j] if r == 0 else -0.20*(1-errors[j])+0.12*errors[j])
            errors[i] = noise[i] < np.clip(risk, .02, .95)
        return errors


def generate_episode(rng, n=16, shift=False):
    if n < 6:
        raise ValueError('need >=6 nodes')
    parents = [[] for _ in range(n)]
    roles = rng.binomial(1, .28 if not shift else .45, n)
    for i in range(3,n):
        k = min(i, int(rng.integers(1, 4)))
        candidates = rng.choice(i, k, replace=False)
        parents[i] = [(int(j), int(roles[j])) for j in sorted(candidates)]
        # Give the terminal decision a path from the late prefix.
        if i == n-1 and i-1 not in candidates:
            parents[i].append((i-1, int(roles[i-1])))
    base = rng.beta(1.5, 5 if not shift else 3, n) * .8
    noise = rng.random(n)
    costs = rng.uniform(.02, .16, n)
    source_proxy = np.clip(base + rng.normal(0,.15,n),0,1)
    confidence = np.clip(1-base + rng.normal(0,.22,n),0,1)
    # Confidence is deliberately not ground-truth correctness. Node features
    # contain only contemporaneously available noisy proxies and metadata.
    x = np.column_stack([source_proxy,confidence,roles,np.arange(n)/32,costs]).astype(np.float32)
    return Episode(parents,base,noise,x,costs)


@dataclass
class Sample:
    x: torch.Tensor
    edges: torch.Tensor
    types: torch.Tensor
    error: float
    benefit: float
    cost: float
    target: int
    failure_before: float
    failure_after: float


def example(ep, t, rng, repeats=24, ablation='full'):
    """Online snapshot at t. Estimate intervention benefit by paired future draws.

    Prefix exogenous noise is fixed (including current latent error). Future
    draws vary; the sampled future topology is fixed but not shown to model.
    Labels use an oracle correction of the current node only, not a realistic
    fallible verifier. Benefit = P(failure before)-P(failure after).
    """
    if not 0 <= t < len(ep.x)-1 or repeats < 1:
        raise ValueError('invalid prefix or repeats')
    before, after = [], []
    for _ in range(repeats):
        u = ep.noise.copy()
        u[t+1:] = rng.random(len(u)-t-1)
        before.append(ep.replay(u)[-1])
        after.append(ep.replay(u, intervention=t)[-1])
    pairs = [(j,i,r) for i in range(t+1) for j,r in ep.parents[i]]
    if ablation == 'none':
        pairs = []
    elif ablation == 'time':
        pairs = [(i-1,i,2) for i in range(1,t+1)]
    elif ablation == 'collapse':
        pairs = [(j,i,0) for j,i,r in pairs]
    elif ablation == 'shuffle':
        # Rewire within each destination's preceding nodes, preserving its
        # in-degree and relation multiset. Not preserving out-degree.
        new = []
        for i in range(1,t+1):
            rs = [r for j,d,r in pairs if d == i]
            for j,r in zip(rng.choice(i,len(rs),replace=False), rs):
                new.append((int(j),i,r))
        pairs = new
    e = torch.tensor([(j,i) for j,i,r in pairs],dtype=torch.long).reshape(-1,2).T.contiguous()
    types = torch.tensor([r for j,i,r in pairs],dtype=torch.long)
    b,a = float(np.mean(before)),float(np.mean(after))
    return Sample(torch.from_numpy(ep.x[:t+1].copy()),e,types,float(ep.replay()[t]),b-a,float(ep.costs[t]),t,b,a)


def make_samples(seed, count, repeats, ablation='full', shift=False):
    # Separate RNG for graph rewiring prevents labels from changing across ablations.
    result=[]
    for i in range(count):
        ss = np.random.SeedSequence([seed,i])
        rng = np.random.default_rng(ss)
        ep = generate_episode(rng,int(rng.integers(12,21)) if shift else int(rng.integers(10,17)),shift)
        t=int(rng.integers(3,len(ep.x)-1))
        # Label RNG starts at same state for every ablation; rewiring is after replay.
        result.append(example(ep,t,rng,repeats,ablation))
    return result


def collate(samples, device):
    xs,es,rs,targets=[],[],[],[]
    offset=0
    for s in samples:
        xs.append(s.x); es.append(s.edges+offset); rs.append(s.types); targets.append(s.target+offset); offset+=len(s.x)
    return (torch.cat(xs).to(device),torch.cat(es,dim=1).to(device),torch.cat(rs).to(device),
            torch.tensor(targets,device=device),torch.tensor([s.error for s in samples],device=device),
            torch.tensor([s.benefit for s in samples],device=device),torch.tensor([s.cost for s in samples],device=device))


class Diagnoser(nn.Module):
    def __init__(self, model='rgcn', hidden=32, depth=2, dropout=.1):
        super().__init__()
        self.temporal = model == "temporal"
        self.encoder=Encoder("rgcn" if self.temporal else model,len(FEATURES),hidden,depth,dropout)
        if self.temporal:
            self.gru=nn.GRU(hidden,hidden,batch_first=True)
        self.error=nn.Linear(hidden,1)
        self.benefit=nn.Linear(hidden,1)

    def forward(self,x,edges,types,targets):
        h=self.encoder(x,edges,types)
        if self.temporal:
            # Each disconnected graph is a chronological prefix. GRU reads
            # only its observed nodes, not future nodes or other episodes.
            ends=targets.tolist()
            starts=[0]+[e+1 for e in ends[:-1]]
            seqs=[h[a:b+1] for a,b in zip(starts,ends)]
            packed=nn.utils.rnn.pack_sequence(seqs,enforce_sorted=False)
            _,last=self.gru(packed)
            z=last[-1]
        else:
            z=h[targets]
        return self.error(z).squeeze(-1),self.benefit(z).squeeze(-1).tanh()
