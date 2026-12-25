"""Controlled one-factor-at-a-time checks on the packaged ZKC graph."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import yaml
from .dataset import load,distances,scores
from .evaluate import metrics
from .model import MEGA,decode


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='config.yaml')
    parser.add_argument('--out',type=Path,default=Path('runs/sensitivity.csv'))
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    x,y,_=load('zkc',cfg)
    spec=cfg['datasets']['zkc']
    m=cfg['mega']
    d=distances(x,spec['metric'])
    trials=[('default',{}),('frozen',dict(schedule='frozen')),
            ('row softmax',dict(init='row')),('uniform',dict(init='uniform')),
            ('smaller scale',dict(tau=.1)),('larger scale',dict(tau=2.)),
            ('positive preference',dict(preference=.01)),
            ('negative preference',dict(preference=-.01))]
    trials.extend(('random',dict(init='random',seed=seed))
                  for seed in [cfg['seed']]+cfg['sensitivity_seeds'])
    rows=[]
    for tag,opts in trials:
        conf=dict(m,seed=cfg['seed'])
        conf.update(opts)
        s=scores(d,conf['preference'],conf['tau'])
        model=MEGA(max_iter=spec['iterations'],init=conf['init'],schedule=conf['schedule'],
                   tol=conf['tol'],delta=conf['delta'],self_assign=conf['self_assign'],
                   random_state=conf['seed']).fit(s)
        diag=model.marginals_.diagonal()
        for k in [None,2]:
            idx,z=decode(model.marginals_,conf['delta'],k,conf['self_assign'])
            rows.append(dict(trial=tag,seed=conf['seed'],mode='threshold' if k is None else 'top2',
                iterations=model.n_iter_,exemplars=len(idx),ids=' '.join(map(str,idx)),
                span=float(np.ptp(diag)),**metrics(y,z)))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out,index=False)


if __name__=='__main__':
    main()
