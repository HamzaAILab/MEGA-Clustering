"""Section 4.1. Labels are returned separately from the clustering features."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def synthetic(name, spec, seed, n=36):
    rng = np.random.default_rng(seed)
    d, k = spec['width'], spec['classes']
    if name == 'zkc':
        n = 34
    y = rng.permutation(np.arange(n) % k)
    if name == 'zkc':
        i, j = np.triu_indices(n, 1)
        p = np.where(y[i] == y[j], 8., 1.)
        idx = rng.choice(len(i), 78, replace=False, p=p/p.sum())
        x = np.zeros((n,n))
        x[i[idx], j[idx]] = 1
        return x+x.T, y
    return rng.normal(size=(k,d))[y] + rng.normal(scale=.45, size=(n,d)), y


def diabetes(path):
    df = pd.read_csv(path, na_values=['?'], low_memory=False)
    y = df.pop('readmitted')
    df = df.drop(columns=['patient_nbr','encounter_id'], errors='ignore')
    for col in df:
        if col.endswith('_id') or not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype('string').fillna('missing')
        else:
            df[col] = df[col].fillna(df[col].median() if df[col].count() else 0)
    return pd.get_dummies(df, dtype=float).to_numpy(float), y.to_numpy()


def load(name, cfg, dummy=False, limit=None):
    spec = cfg['datasets'][name]
    root = Path(cfg['data_dir'])
    if dummy:
        x, y = synthetic(name, spec, cfg['seed'])
    elif (root/f'{name}.npz').exists():
        with np.load(root/f'{name}.npz', allow_pickle=False) as data:
            x, y = data['X'], data['y']
    elif name == 'zkc':
        edges = np.loadtxt(root/'zkc.edges', dtype=int)
        x = np.zeros((34,34))
        x[tuple(edges.T)] = 1
        x += x.T.copy()
        y = np.loadtxt(root/'zkc.labels', dtype=int)
        if x.sum()!=156 or x.max()!=1 or x.trace():
            raise ValueError('Expected 78 unique undirected edges without self-loops')
    elif name == 'har':
        folder = root/'UCI HAR Dataset'
        x,y = [np.concatenate([np.loadtxt(folder/s/f'{v}_{s}.txt')
                                for s in ('train','test')]) for v in ('X','y')]
    elif name == 'wfrn':
        df = pd.read_csv(root/'sensor_readings_24.data', header=None)
        x,y = df.iloc[:,:-1].to_numpy(), df.iloc[:,-1].to_numpy()
    else:
        x,y = diabetes(root/'diabetic_data.csv')
    x,y = np.asarray(x,float), np.asarray(y).reshape(-1)
    if x.ndim!=2 or len(x)!=len(y) or not np.isfinite(x).all() or pd.isna(y).any():
        raise ValueError('Invalid input or misaligned labels')
    if name!='diabetes' and x.shape[1]!=spec['width']:
        raise ValueError('Unexpected feature count')
    ids = np.arange(len(x))
    if limit and limit<len(x):
        ids = np.sort(np.random.default_rng(cfg['seed']).choice(ids,limit,replace=False))
        x,y = x[ids], y[ids]
    if len(x)<2:
        raise ValueError('At least two rows required')
    return x, np.unique(y, return_inverse=True)[1], ids


def distances(x, metric):
    if metric=='jaccard':
        binary = ((x==0)|(x==1)).all(axis=0)
        x = x > np.where(binary, 0, np.median(x,axis=0))
    d = cdist(x,x,metric)
    if metric=='cosine':
        empty = ~(x!=0).any(axis=1)
        d[empty,:] = d[:,empty] = 1
        d[np.ix_(empty,empty)] = 0
    np.fill_diagonal(d,0)
    if not np.isfinite(d).all():
        raise ValueError('Nonfinite distances')
    return d


def scores(d, preference=0., tau=None):
    """Proposed exponential kernel. The publication leaves the transform open."""
    if tau is None:
        positive = d[d>0]
        tau = np.median(positive) if positive.size else 1.
    if tau<=0:
        raise ValueError('tau must be positive')
    s = np.exp(-d/tau)
    s[np.diag_indices(len(s))] = preference
    return s
