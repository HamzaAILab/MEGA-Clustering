"""Section 4.2 comparators. Reconstructed choices are documented in README."""
import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.mixture import GaussianMixture


def ap(s, preference, damping, steps, indexing='standard'):
    """Eqs. 3–10. Yield every partition without post-hoc exemplar refinement."""
    sim=s.copy()
    np.fill_diagonal(sim,preference)
    n=len(sim)
    ix=np.arange(n)
    a=np.zeros_like(sim)
    r=np.zeros_like(sim)
    for _ in range(steps):
        u=a+sim
        j=u.argmax(1)
        best=u[ix,j].copy()
        u[ix,j]=-np.inf
        new=sim-best[:,None]
        new[ix,j]=sim[ix,j]-u.max(1)
        r=damping*r+(1-damping)*new
        pos=np.maximum(r,0)
        np.fill_diagonal(pos,0)
        totals=pos.sum(0)
        if indexing=='standard':
            avail=np.minimum(0,r.diagonal()+totals-pos)
            np.fill_diagonal(avail,totals)
        elif indexing=='printed':
            avail=np.minimum(0,r+totals-pos)
            np.fill_diagonal(avail,pos.sum(1))
        else:
            raise ValueError(indexing)
        a=damping*a+(1-damping)*avail
        idx=np.flatnonzero(a.diagonal()+r.diagonal()>0)
        labels=np.full(n,-1,int)
        if len(idx):
            labels=idx[sim[:,idx].argmax(1)]
            labels[idx]=idx
        yield labels


def offdiag(s):
    return s[~np.eye(len(s),dtype=bool)]


def ap_grid(s,eta,steps,e):
    prefs=np.unique(np.quantile(offdiag(s),np.linspace(0,1,e['preference_steps'])))
    tried={}
    for _ in range(e['refine_rounds']+1):
        for p in prefs:
            if p in tried:
                continue
            for labels in ap(s,p,eta,steps,e['ap_indexing']):
                pass
            tried[p]=len(np.unique(labels[labels>=0]))
            yield labels,dict(preference=float(p),damping=eta)
        ordered=sorted(tried)
        prefs=[(a+b)/2 for a,b in zip(ordered,ordered[1:])
               if abs(tried[a]-tried[b])>1]


def weak_hdp(x,alpha,e,seed,groups=None):
    """Finite weak-limit HDP sensitivity model, NOT the unavailable bnpy variant.

    Global beta ~ Dirichlet(gamma/K). Local proportions ~ Dirichlet(alpha*beta).
    Gaussian means and observations have identity prior/noise covariance.
    Gibbs updates use auxiliary restaurant table counts for global weights.
    """
    rng=np.random.default_rng(seed)
    n,d=x.shape
    k=e['hdp_truncation']
    g=np.zeros(n,int) if groups is None else np.unique(groups,return_inverse=True)[1]
    ng=g.max()+1
    x=(x-x.mean(0))/np.maximum(x.std(0),1e-8)
    z=rng.integers(k,size=n)
    beta=np.full(k,1/k)
    if not 0<=e['hdp_burn']<e['hdp_sweeps']:
        raise ValueError('Invalid Gibbs burn-in')
    for t in range(e['hdp_sweeps']):
        counts=np.zeros((ng,k),int)
        np.add.at(counts,(g,z),1)
        tables=np.zeros(k)
        for h,j in zip(*np.nonzero(counts)):
            a=alpha*beta[j]
            tables[j]+=np.sum(rng.random(counts[h,j])<a/(a+np.arange(counts[h,j])))
        beta=np.maximum(rng.dirichlet(tables+e['hdp_global']/k),1e-12)
        beta/=beta.sum()
        pi=np.array([rng.dirichlet(c+alpha*beta) for c in counts])
        precision=1.+counts.sum(0)[:,None]
        sums=np.zeros((k,d))
        np.add.at(sums,z,x)
        mu=sums/precision+rng.normal(size=(k,d))/np.sqrt(precision)
        logits=x@mu.T-.5*(mu**2).sum(1)+np.log(np.maximum(pi[g],1e-300))
        cdf=softmax(logits,axis=1).cumsum(1)
        z=np.minimum(k-1,(rng.random((n,1))>cdf).sum(1))
        if t>=e['hdp_burn']:
            yield z.copy()


def candidates(x,d,s,cfg,steps):
    """Yield (method, labels, tuning parameters, selection cost)."""
    e=cfg['experiments']
    seed=cfg['seed']
    ks=e['counts']
    for eta in e['compare_damping']:
        for labels,params in ap_grid(s,eta,steps,e):
            yield f'AP {eta:g}',labels,params,0.
    for m in e['min_samples']:
        if m>len(d):
            continue
        radii=np.partition(d,m-1,axis=1)[:,m-1]
        qs=np.linspace(.05,.95,e['radius_steps'])
        for eps in np.unique(np.quantile(radii,qs)):
            if eps>0:
                labels=DBSCAN(eps=eps,min_samples=m,metric='precomputed').fit_predict(d)
                yield 'DBSCAN',labels,dict(eps=float(eps),min_samples=m),0.
    for k in ks:
        ag=AgglomerativeClustering(n_clusters=k,linkage='average',metric='precomputed')
        yield 'Average link',ag.fit_predict(d),dict(k=k),0.
        km=KMeans(n_clusters=k,n_init=e['kmeans_restarts'],max_iter=steps,random_state=seed)
        yield 'K-means++',km.fit_predict(x),dict(k=k),0.
        gm=GaussianMixture(k,reg_covar=e['gmm_reg'],n_init=e['gmm_restarts'],
                           random_state=seed,max_iter=steps)
        try:
            labels=gm.fit_predict(x)
            yield 'EM-GMM',labels,dict(k=k,converged=bool(gm.converged_)),0.
        except (ValueError,np.linalg.LinAlgError) as exc:
            yield 'EM-GMM',np.full(len(x),-1),dict(k=k,error=str(exc)),0.
    for sigma in np.linspace(.05,1,e['spectral_steps']):
        w=np.exp(-.5*(d/sigma)**2)
        np.fill_diagonal(w,0)
        degree=w.sum(1)
        if np.any(degree==0):
            yield 'NJW',np.full(len(x),-1),dict(sigma=float(sigma),error='zero degree'),0.
            continue
        scale=1/np.sqrt(degree)
        w*=scale[:,None]
        w*=scale[None,:]
        vectors=eigh(w,subset_by_index=[len(x)-max(ks),len(x)-1])[1][:,::-1]
        for k in ks:
            u=vectors[:,:k]
            u=u/np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-100)
            km=KMeans(n_clusters=k,n_init=e['kmeans_restarts'],max_iter=steps,
                      random_state=seed).fit(u)
            yield 'NJW',km.labels_,dict(k=k,sigma=float(sigma)),km.inertia_
    for alpha in e['concentrations']:
        for t,z in enumerate(weak_hdp(x,alpha,e,seed),start=e['hdp_burn']+1):
            yield 'HDP proxy',z,dict(alpha=alpha,sweep=t),0.
