import argparse
from . import experiments
from .layers import LAYERS
from .play import demo, trace


def main(argv=None):
    p=argparse.ArgumentParser(prog='gnn-lab',description='Graph learning lab: real graphs + controlled agent simulation')
    sub=p.add_subparsers(dest='command',required=True)
    def common(name,func,model=True):
        q=sub.add_parser(name); q.set_defaults(func=func)
        q.add_argument('--seed',type=int,default=42); q.add_argument('--out',default=f'runs/{name}')
        if model:
            q.add_argument('--epochs',type=int,default=60); q.add_argument('--hidden',type=int,default=32); q.add_argument('--lr',type=float,default=.01); q.add_argument('--device',default='auto'); q.add_argument('--data',default='data')
        return q
    def enc(q,names,default):
        q.add_argument('--model',choices=names,default=default); q.add_argument('--depth',type=int,default=2); q.add_argument('--dropout',type=float,default=.2)
    q=common('node',experiments.node); enc(q,[*LAYERS,'gatv2'],'gcn'); q.add_argument('--backend',choices=['native','pyg'],default='native'); q.add_argument('--dataset',choices=['karate','cora','citeseer','pubmed'],default='karate')
    q=common('graph',experiments.graph); enc(q,[*LAYERS,'gatv2'],'gin'); q.add_argument('--backend',choices=['native','pyg'],default='native'); q.add_argument('--batch',type=int,default=32)
    q=common('link',experiments.link); q.add_argument('--kind',choices=['gae','vgae'],default='vgae'); q.add_argument('--beta',type=float,default=.01)
    q=common('agent',experiments.agent); enc(q,[*LAYERS,'temporal'],'rgcn'); q.add_argument('--train-size',type=int,default=256); q.add_argument('--eval-size',type=int,default=96); q.add_argument('--repeats',type=int,default=16); q.add_argument('--batch',type=int,default=32); q.add_argument('--impact-weight',type=float,default=5.); q.add_argument('--ablation',choices=['full','none','time','collapse','shuffle'],default='full')
    q=common('demo',demo,False); q.add_argument('--steps',type=int,default=5)
    q=common('trace',trace,False); q.add_argument('--nodes',type=int,default=12); q.add_argument('--target',type=int,default=7); q.add_argument('--repeats',type=int,default=128)
    a=p.parse_args(argv)
    for k in ['epochs','hidden','depth','batch','train_size','eval_size','repeats','steps']:
        if hasattr(a,k) and getattr(a,k)<1: p.error(f'--{k.replace("_","-")} must be positive')
    if hasattr(a,'seed') and a.seed<0: p.error('--seed must be nonnegative')
    if hasattr(a,'dropout') and not 0<=a.dropout<1: p.error('--dropout must be in [0,1)')
    if getattr(a,'model',None) in ('gat','gatv2','transformer') and a.hidden%4: p.error('--hidden must be divisible by 4')
    if getattr(a,'model',None)=='gatv2' and a.backend!='pyg': p.error('gatv2 requires --backend pyg')
    if hasattr(a,'lr') and a.lr<=0: p.error('--lr must be positive')
    if a.command=='trace' and not 6<=a.nodes<=32: p.error('--nodes must be between 6 and 32')
    if a.command=='trace' and not 0<=a.target<a.nodes-1: p.error('--target must precede the terminal decision')
    a.func(a)

if __name__=='__main__': main()
