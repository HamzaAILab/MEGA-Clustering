"""Experiments I–V, Eqs. 56–58 and Figures 5–9."""
import json
import platform
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics.cluster import contingency_matrix
from threadpoolctl import threadpool_limits
from .dataset import load, distances, scores
from .model import decode
from .train import options, estimator, preflight, digest
from .baselines import candidates, ap, offdiag


def metrics(y,z):
    """Weighted best-cluster F1 (56), unordered pair FMI (57), arithmetic NMI (58)."""
    if np.all(z==-1):
        return dict(f1=np.nan,fmi=np.nan,nmi=np.nan)
    cm=contingency_matrix(y,z,sparse=True).tocoo()
    a=np.asarray(cm.sum(1)).ravel().astype(float)
    b=np.asarray(cm.sum(0)).ravel().astype(float)
    i,j,v=cm.row,cm.col,cm.data.astype(float)
    n=len(y)
    best=np.zeros(len(a))
    np.maximum.at(best,i,2*v/(a[i]+b[j]))
    f1=a@best/n
    def pairs(c):
        return c@(c-1)/2
    denom=np.sqrt(pairs(a)*pairs(b))
    fmi=pairs(v)/denom if denom else np.nan
    mi=v@np.log(v*n/(a[i]*b[j]))
    norm=-(a@np.log(a/n)+b@np.log(b/n))
    nmi=2*mi/norm if norm else 1.
    if f1+1e-12<2/(len(a)+len(b)):
        raise ArithmeticError('Eq. 56 bound violated')
    return dict(f1=f1,fmi=fmi,nmi=nmi)


def run(name,cfg,args,experiments):
    spec=cfg['datasets'][name]
    m,e=cfg['mega'],cfg['experiments']
    x,y,ids=load(name,cfg,args.dummy,args.limit)
    preflight(len(x),cfg)
    if experiments.intersection({2,3}) and max(e['counts'])>len(x):
        raise ValueError('Reduce counts or increase sample size')
    start=time.perf_counter()
    steps=spec['iterations']
    out=args.out/name
    out.mkdir(exist_ok=True)
    np.save(out/'row_ids.npy',ids)
    rows,grid,checks=[],[],[]
    def row(exp,method,axis,z,**extra):
        return dict(dataset=name,experiment=exp,method=method,axis=axis,
                    achieved=len(np.unique(z[z>=0])),unassigned=int((z<0).sum()),
                    **metrics(y,z),**extra)
    def kernel(d):
        return scores(d,m['preference'],m['tau'])
    d=distances(x,spec['metric'])
    s=kernel(d)
    def fit(tag,sim,init=None,initial=None,trace=False):
        model=estimator(cfg,name,init=init)
        def record(a):
            diag=a.marginals_.diagonal()
            checks.append(dict(run=tag,iteration=a.n_iter_,residual=a.residual_,
                 changed=a.changes_,count=len(a.exemplars_),ties=len(diag)-len(np.unique(diag)),
                 diag_min=diag.min(),diag_max=diag.max()))
            if trace:
                rows.append(row(1,'MEGA',a.n_iter_,a.labels_))
        model.fit(sim,initial_scores=initial,callback=record,full=trace)
        b=model.marginals_
        neg=1-b.copy()
        np.fill_diagonal(neg,1)
        for axis,label in [(1,'row'),(0,'column')]:
            prod=np.prod(neg,axis=axis)
            checks[-1].update({label+'_min':prod.min(),label+'_max':prod.max(),
                               label+'_zeros':int((prod==0).sum())})
        np.savez(out/f'{tag}.npz',diagonal=b.diagonal(),labels=model.labels_,
                 exemplars=model.exemplars_,first=model.first_convergence_)
        return b
    def partition(b,k=None,delta=None):
        return decode(b,m['delta'] if delta is None else delta,k,m['self_assign'])[1]
    if 1 in experiments:
        fit('trace',s,trace=True)
        p=np.median(offdiag(s))
        for eta in e['damping']:
            for t,z in enumerate(ap(s,p,eta,steps,e['ap_indexing']),1):
                rows.append(row(1,f'AP {eta:g}',t,z))
    if 2 in experiments:
        b=fit('main',s)
        for k in e['counts']:
            rows.append(row(2,'MEGA',k,partition(b,k)))
        best={}
        for method,z,params,cost in candidates(x,d,s,cfg,steps):
            k=len(np.unique(z[z>=0]))
            r=row(2,method,k,z,parameters=json.dumps(params))
            if method=='HDP proxy':
                cost=-r['f1']
            r['cost']=cost
            grid.append(r)
            if k not in e['counts'] or params.get('k',k)!=k:
                continue
            if (method,k) not in best or best[method,k]['cost']>cost:
                best[method,k]=r
        for method in sorted(set(r['method'] for r in grid)):
            for k in e['counts']:
                rows.append(best.get((method,k),dict(dataset=name,experiment=2,
                    method=method,axis=k,parameters='unattained')))
        pd.DataFrame(grid).to_csv(out/'candidates.csv',index=False)
    if 3 in experiments:
        for metric in e['metrics']:
            sim=s if metric==spec['metric'] else kernel(distances(x,metric))
            b=fit('distance_'+metric,sim)
            for k in e['counts']:
                rows.append(row(3,metric,k,partition(b,k)))
    if experiments.intersection({4,5}):
        init_metric=e['init_metric']
        initial=s if init_metric in (None,spec['metric']) else kernel(distances(x,init_metric))
        for init in e['initializations']:
            b=fit('init_'+init,s,init,initial)
            if 4 in experiments:
                rows.append(row(4,init,0,partition(b)))
            if 5 in experiments:
                for delta in e['thresholds']:
                    rows.append(row(5,init,delta,partition(b,delta=delta)))
    pd.DataFrame(checks).to_csv(out/'diagnostics.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
    meta=dict(name=name,shape=x.shape,classes=np.bincount(y).tolist(),sha256=digest(x),
              labels_sha256=digest(y),seconds=time.perf_counter()-start,
              dummy=args.dummy,limit=args.limit,seed=cfg['seed'])
    (out/'data.json').write_text(json.dumps(meta,indent=2))
    print(name,x.shape,len(rows),'rows',round(meta['seconds'],2),'s',flush=True)
    return rows


def plots(df,out,title):
    for exp,sub in df.groupby('experiment'):
        names=sub.dataset.unique()
        cols={1:['fmi','nmi'],2:['f1','nmi'],3:['f1'],4:['fmi'],5:['f1']}[exp]
        if exp<=2:
            fig,axes=plt.subplots(len(names),2,figsize=(12,3*len(names)+1.5),squeeze=False)
        elif exp==3:
            h,w=(2,2) if len(names)>1 else (1,1)
            fig,axes=plt.subplots(h,w,figsize=(6*w,3*h+1.5),squeeze=False)
        else:
            fig,ax=plt.subplots(figsize=(8,5))
            axes=np.array([[ax]])
        if exp==4:
            sub.pivot(index='dataset',columns='method',values='fmi').reindex(names).plot.bar(
                ax=ax,rot=0,color=['#ec9a29','#3066be','#058c79'])
            ax.get_legend().remove()
            ax.set_ylabel('FMI')
        elif exp==5:
            avg=sub.groupby(['dataset','axis']).f1.agg(['mean','count','size']).reset_index()
            avg.loc[avg['count']!=avg['size'],'mean']=np.nan
            avg.to_csv(out/'threshold_means.csv',index=False)
            for name,g in avg.groupby('dataset'):
                ax.plot(g.axis,g['mean'],marker='o',label=name)
            ax.set_xticks(sorted(sub.axis.unique()))
            if avg['mean'].isna().any():
                ax.text(.98,.96,'Gaps indicate undefined partitions',transform=ax.transAxes,
                        ha='right',va='top',fontsize=9,color='#555555')
            ax.set(xlabel='Magnetization threshold δ',ylabel='Mean of average F1')
        else:
            for i,name in enumerate(names):
                for j,col in enumerate(cols):
                    ax=axes[i,j] if exp<=2 else axes.flat[i]
                    for method,g in sub[sub.dataset==name].groupby('method',sort=False):
                        ax.plot(g.axis,g[col],label=method,marker=None if exp==1 else 'o',
                                markersize=3,linewidth=1.5)
                    ax.set(title=name.upper(),xlabel='Iteration' if exp==1 else 'Cluster count',
                           ylabel='Average F1' if col=='f1' else col.upper())
            if exp==3:
                for ax in list(axes.flat)[len(names):]:
                    ax.set_visible(False)
        for ax in axes.flat:
            ax.set_ylim(-.03,1.04)
            ax.grid(axis='y',alpha=.22)
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
        fig.suptitle(f'Figure {exp+4}  |  {title}',fontweight='bold')
        fig.tight_layout(rect=[0,1.0/fig.get_figheight(),1,.97])
        fig.savefig(out/f'figure_{exp+4}.png',dpi=160)
        plt.close(fig)


def main():
    a,cfg=options(True)
    if a.quick:
        cfg['experiments'].update(counts=[2,3,4],preference_steps=5,refine_rounds=0,
            min_samples=[3],radius_steps=3,spectral_steps=2,concentrations=[1.5],
            hdp_sweeps=4,hdp_burn=2,kmeans_restarts=2)
        for spec in cfg['datasets'].values():
            spec['iterations']=min(8,spec['iterations'])
    names=list(cfg['datasets']) if a.dataset=='all' else [a.dataset]
    experiments=set(map(int,a.experiments.split(',')))
    if not experiments or not experiments<=set(range(1,6)):
        raise ValueError('Use experiment numbers 1 to 5')
    (a.out/'run.json').write_text(json.dumps(dict(config=cfg,args=vars(a),
        python=platform.python_version(),platform=platform.platform()),default=str,indent=2))
    rows=[]
    with threadpool_limits(cfg['threads']):
        for name in names:
            rows.extend(run(name,cfg,a,experiments))
    df=pd.DataFrame(rows)
    df.to_csv(a.out/'scores.csv',index=False)
    title='Synthetic' if a.dummy else 'Reconstruction'
    if a.limit:
        title+=f' · limit {a.limit}'
    if a.quick:
        title+=' · quick check'
    plots(df,a.out,title)


if __name__=='__main__':
    main()
