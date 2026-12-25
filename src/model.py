"""MEGA, Ibrahim & Missaoui (2021), Table 1 and Algorithm 1."""
import math
import numpy as np
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClusterMixin


def initialize(s, init, seed):
    """Algorithm 1, lines 1–3. Alternative interpretations of lambda_s."""
    if init=='similarity':
        return expit(s)
    if init=='row':
        return softmax(s,axis=1)
    if init=='uniform':
        return np.full(s.shape,.5)
    if init=='random':
        return np.random.default_rng(seed).random(s.shape)
    raise ValueError(init)


def weights(r, c, m, diag, score, diagonal):
    """Eqs. 48c, 49c, 50d, 51c. Scalar or vector arguments."""
    if diagonal:
        return r+(1-c)+score, (1-r)+c
    return r+diag+score, (1-r)+(1-diag)+diag*m


def direct(b,s,schedule='inplace'):
    """Slow oracle. Re-evaluate products (42), (45), (51c) per cell."""
    out = b.copy()
    a = out if schedule=='inplace' else b
    for i,j in np.ndindex(b.shape):
        r = np.prod(1-np.delete(a[i],j))
        c = np.prod(1-np.delete(a[:,j],j))
        v = np.delete(a[:,j], [i,j])
        m = np.prod(np.maximum(v,1-v))
        p,q = weights(r,c,m,a[j,j],s[i,j],i==j)
        if min(p,q)<0 or p+q<=0:
            raise ValueError((i,j,p,q))
        out[i,j] = p/(p+q)
    return out


def sweep(b,s,schedule='inplace'):
    """O(N²) sweep. Cache excluded products with explicit zero multiplicities."""
    n = len(b)
    if schedule=='native':
        from .native import fast_sweep
        return fast_sweep(b,s)
    if schedule not in ('inplace','frozen'):
        raise ValueError(schedule)
    out = b.copy()
    neg = 1-b
    logneg = np.log(neg, where=neg>0, out=np.zeros_like(b))
    logmode = np.log(np.maximum(b,neg))
    cols = logneg.sum(0)-logneg.diagonal()
    zeros = (neg==0).sum(0)-(neg.diagonal()==0)
    modes = logmode.sum(0)-logmode.diagonal()
    if schedule=='frozen':
        r = np.where((neg==0).sum(1)[:,None]>(neg==0),0.,
                     np.exp(np.minimum(0,logneg.sum(1)[:,None]-logneg)))
        c = np.where(zeros,0.,np.exp(np.minimum(0,cols)))
        m = np.exp(np.minimum(0,modes-logmode))
        p,q = weights(r,c,m,b.diagonal(),s,False)
        ix = np.diag_indices(n)
        p[ix],q[ix] = weights(r[ix],c,0,0,s[ix],True)
        bad = (p<0)|(q<0)|(p+q<=0)
        if bad.any():
            raise ValueError(f'Invalid weights at {np.argwhere(bad)[0]}')
        return p/(p+q)
    # Each (i,j) is visited once. Earlier rows are already in the column caches.
    for i in range(n):
        row = float(logneg[i].sum())
        z = int((neg[i]==0).sum())
        for j in range(n):
            old = logneg[i,j]
            z -= int(neg[i,j]==0)
            row -= old
            r = 0. if z else math.exp(min(0.,row))
            if i==j:
                c = 0. if zeros[j] else math.exp(min(0.,cols[j]))
                p,q = weights(r,c,0,0,s[i,j],True)
            else:
                m = math.exp(min(0.,modes[j]-logmode[i,j]))
                p,q = weights(r,0,m,out[j,j],s[i,j],False)
            if p<0 or q<0 or p+q<=0:
                raise ValueError(f'Invalid weights at {(i,j)}: {p}, {q}')
            val = p/(p+q)
            out[i,j] = val
            lognew = math.log1p(-val) if val<1 else 0.
            row += lognew
            z += int(val==1)
            if i!=j:
                cols[j] += lognew-old
                zeros[j] += int(val==1)-int(neg[i,j]==0)
                modes[j] += math.log(max(val,1-val))-logmode[i,j]
    return out


def decode(b,delta=.5,k=None,self_assign=True):
    """Algorithm 1, lines 13–22. -1 denotes an undefined partition."""
    if k is not None and not 1<=k<=len(b):
        raise ValueError('Invalid exemplar count')
    diag = b.diagonal()
    idx = (np.flatnonzero(diag>=delta) if k is None else
           np.sort(np.argsort(-diag,kind='stable')[:k]))
    labels = np.full(len(b),-1,dtype=int)
    if idx.size:
        labels = idx[b[:,idx].argmax(1)]
        if self_assign:
            labels[idx] = idx
    return idx,labels


class MEGA(ClusterMixin,BaseEstimator):
    """Fit a precomputed similarity matrix with preferences already on its diagonal."""
    def __init__(self,max_iter=200,init='similarity',schedule='inplace',tol=1e-8,
                 delta=.5,k=None,self_assign=True,random_state=42):
        self.max_iter=max_iter
        self.init=init
        self.schedule=schedule
        self.tol=tol
        self.delta=delta
        self.k=k
        self.self_assign=self_assign
        self.random_state=random_state

    def fit(self,X,y=None,*,initial_scores=None,state=None,callback=None,full=False):
        s = np.asarray(X,dtype=float)
        if s.ndim!=2 or len(s)<2 or s.shape[1]!=len(s) or not np.isfinite(s).all():
            raise ValueError('Expected a finite square similarity matrix, N >= 2')
        if self.max_iter<1 or self.tol<0 or not 0<=self.delta<=1:
            raise ValueError('Invalid solver settings')
        self.n_features_in_ = len(s)
        initial = s if initial_scores is None else np.asarray(initial_scores,float)
        if initial.shape!=s.shape or not np.isfinite(initial).all():
            raise ValueError('Invalid initialization scores')
        if state is None:
            b = initialize(initial,self.init,self.random_state)
            self.n_iter_, self.first_convergence_, self.residual_ = 0,0,np.inf
        else:
            b,self.n_iter_,self.first_convergence_,self.residual_ = state
            if b.shape!=s.shape or not ((b>=0)&(b<=1)).all() or self.n_iter_>self.max_iter:
                raise ValueError('Invalid checkpoint')
        self.marginals_ = b
        self.exemplars_,self.labels_ = decode(b,self.delta,self.k,self.self_assign)
        while self.n_iter_<self.max_iter and (full or self.residual_>self.tol):
            try:
                new = sweep(b,s,self.schedule)
            except ValueError as err:
                raise ValueError(f'Sweep {self.n_iter_+1}: {err}') from err
            if not ((new>=0)&(new<=1)).all():
                raise ArithmeticError('Invalid marginal')
            self.n_iter_ += 1
            self.residual_ = float(np.max(np.abs(new-b)))
            self.marginals_ = b = new
            old = self.labels_
            self.exemplars_,self.labels_ = decode(b,self.delta,self.k,self.self_assign)
            self.changes_ = int(np.sum(old!=self.labels_))
            if self.residual_<=self.tol and not self.first_convergence_:
                self.first_convergence_=self.n_iter_
            if callback:
                callback(self)
        self.converged_ = self.residual_<=self.tol
        return self
