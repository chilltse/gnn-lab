"""Run a fixed, predeclared multi-seed comparison. Do not choose models by test score."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='runs/compare'); p.add_argument('--epochs',type=int,default=30); p.add_argument('--train-size',type=int,default=160); p.add_argument('--eval-size',type=int,default=64); p.add_argument('--repeats',type=int,default=12); p.add_argument('--seeds',type=int,nargs='+',default=[42,123,3407]); a=p.parse_args()
    variants=[('mlp','full'),('gcn','full'),('rgcn','full'),('rgcn','none'),('rgcn','time'),('rgcn','shuffle'),('rgcn','collapse'),('temporal','full')]
    rows=[]; out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for model,ablation in variants:
        for seed in a.seeds:
            dest=out/f'{model}-{ablation}-{seed}'
            subprocess.run([sys.executable,'-m','gnn_lab.cli','agent','--model',model,'--ablation',ablation,'--seed',str(seed),'--epochs',str(a.epochs),'--train-size',str(a.train_size),'--eval-size',str(a.eval_size),'--repeats',str(a.repeats),'--out',str(dest)],check=True)
            r=json.loads((dest/'result.json').read_text()); rows.append({'model':model,'ablation':ablation,'seed':seed,'parameters':r['metrics']['parameters'],**{f'{split}_{k}':v for split in ['test','ood'] for k,v in r['metrics'][split].items()}})
    with (out/'runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary=[]
    for model,ablation in variants:
        group=[r for r in rows if r['model']==model and r['ablation']==ablation]; row={'model':model,'ablation':ablation}
        for k in ['test_auc','test_benefit_mae','test_policy_net_gain','ood_auc','ood_policy_net_gain']:
            v=[r[k] for r in group if r[k] is not None]; row[k+'_mean']=statistics.mean(v) if v else None; row[k+'_sd']=statistics.stdev(v) if len(v)>1 else None
        summary.append(row)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print('Saved',out/'summary.csv')

if __name__=='__main__': main()
