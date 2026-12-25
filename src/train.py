"""Execution and checkpointing for MEGA. Run with python -m src.train."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
import yaml
from threadpoolctl import threadpool_limits
from .dataset import load, distances, scores
from .model import MEGA


def options(evaluation=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='config.yaml')
    p.add_argument('--dataset',default='zkc')
    p.add_argument('--dummy',action='store_true')
    p.add_argument('--limit',type=int)
    p.add_argument('--seed',type=int)
    p.add_argument('--iterations',type=int)
    p.add_argument('--schedule',choices=['inplace','frozen','native'])
    p.add_argument('--out',type=Path,default=Path('runs/eval' if evaluation else 'runs/fit'))
    if evaluation:
        p.add_argument('--experiments',default='1,2,3,4,5')
        p.add_argument('--quick',action='store_true')
    else:
        p.add_argument('--resume',action='store_true')
        p.add_argument('--scores',type=Path)
        p.add_argument('--k',type=int)
    a=p.parse_args()
    os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
    cfg=yaml.safe_load(Path(a.config).read_text())
    if a.seed is not None:
        cfg['seed']=a.seed
    if a.schedule:
        cfg['mega']['schedule']=a.schedule
    if a.iterations:
        for spec in cfg['datasets'].values():
            spec['iterations']=a.iterations
    a.out.mkdir(parents=True,exist_ok=True)
    return a,cfg


def preflight(n,cfg):
    estimate=24*8*n*n/1e9
    if estimate>cfg['memory_gb']:
        raise MemoryError(f'Dense working estimate {estimate:.2f} GB exceeds budget. '
                          'Use --limit for a labeled subset or provision more memory.')


def estimator(cfg,name,k=None,init=None):
    m=cfg['mega']
    return MEGA(max_iter=cfg['datasets'][name]['iterations'],init=init or m['init'],
                schedule=m['schedule'],tol=m['tol'],delta=m['delta'],k=k,
                self_assign=m['self_assign'],random_state=cfg['seed'])


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()


def fit_saved(s,model,out,resume=False,every=25):
    path=out/'checkpoint.npz'
    params=model.get_params()
    params.pop('max_iter')
    key=digest(s)+json.dumps(params,sort_keys=True)
    state=None
    log=out/'iterations.jsonl'
    if resume:
        with np.load(path,allow_pickle=False) as f:
            if str(f['key'])!=key:
                raise ValueError('Checkpoint input or parameters differ')
            state=(f['b'],int(f['step']),int(f['first']),float(f['residual']))
        lines=log.read_text().splitlines() if log.exists() else []
        log.write_text(''.join(v+'\n' for v in lines if json.loads(v)['step']<=state[1]))
    else:
        log.write_text('')
        path.unlink(missing_ok=True)

    def save(m):
        temp=out/'checkpoint.tmp.npz'
        np.savez(temp,key=key,b=m.marginals_,step=m.n_iter_,
                 first=m.first_convergence_,residual=m.residual_)
        os.replace(temp,path)

    start=time.perf_counter()
    def record(m):
        row=dict(step=m.n_iter_,residual=m.residual_,changes=m.changes_,
                 count=len(m.exemplars_),session_seconds=time.perf_counter()-start)
        with log.open('a') as handle:
            handle.write(json.dumps(row)+'\n')
        if every and m.n_iter_%every==0:
            save(m)
    model.fit(s,state=state,callback=record)
    save(model)
    np.savez(out/'labels.npz',labels=model.labels_,exemplars=model.exemplars_)
    return model


def main():
    a,cfg=options()
    name=a.dataset
    spec=cfg['datasets'][name]
    m=cfg['mega']
    if a.scores:
        s=np.load(a.scores,mmap_mode='r',allow_pickle=False)
        preflight(len(s),cfg)
        ids=np.arange(len(s))
    else:
        x,y,ids=load(name,cfg,a.dummy,a.limit)
        preflight(len(x),cfg)
        s=scores(distances(x,spec['metric']),m['preference'],m['tau'])
    with threadpool_limits(cfg['threads']):
        model=fit_saved(s,estimator(cfg,name,a.k),a.out,a.resume,m['checkpoint_every'])
    np.save(a.out/'row_ids.npy',ids)
    summary=dict(iterations=model.n_iter_,converged=bool(model.converged_),
                 exemplars=len(model.exemplars_),residual=model.residual_,
                 input_sha256=digest(s),python=platform.python_version())
    print(json.dumps(summary))
    (a.out/'run.json').write_text(json.dumps(dict(summary=summary,config=cfg,
                                                  args=vars(a)),default=str,indent=2))


if __name__=='__main__':
    main()
