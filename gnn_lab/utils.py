import json
import random
import platform
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Small CPU graphs are often slower with many BLAS threads.
    torch.set_num_threads(1)


def device_for(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def binary_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {'auc': float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            'ap': float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
            'brier': float(np.mean((y-p)**2))}


def save_run(out, args, metrics, history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    record = {'config': {k:v for k,v in vars(args).items() if k != 'func'}, 'environment': {'python':platform.python_version(), 'torch':torch.__version__}, 'metrics':metrics,'history':history}
    (out/'result.json').write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    if history:
        fig, ax = plt.subplots(figsize=(6,3.4))
        for key in history[0]:
            if key != 'epoch':
                ax.plot([h['epoch'] for h in history], [h[key] for h in history], label=key)
        ax.set_xlabel('Epoch'); ax.legend(); fig.tight_layout(); fig.savefig(out/'learning.png',dpi=150); plt.close(fig)
    print(json.dumps(metrics, indent=2, allow_nan=False))


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
