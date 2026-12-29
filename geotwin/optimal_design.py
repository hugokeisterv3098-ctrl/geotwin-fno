"""Bayesian design for thermometry. Train-only linear Gaussian joint field prior."""
import numpy as np
from .experiment import cases
from .thm_solver import Case, HOT, solve, geology, wells

NOISE = 3.


def greedy(h,k):
    cov = np.eye(h.shape[1])
    choices = []
    for _ in range(k):
        gains = np.log1p(np.sum((h@cov)*h,axis=1))
        gains[choices] = -np.inf
        idx = int(gains.argmax())
        choices.append(idx)
        v = cov@h[idx]
        cov -= np.outer(v,v)/(1+h[idx]@v)
    return choices


def design(k=9, training=None):
    cs = cases("train")
    n = cs[0].n
    def field(c):
        return np.r_[solve(c)["t"].ravel(), np.log(geology(c)).ravel()]
    if training is None:
        train = np.stack([field(c) for c in cs])
    else:
        # Only the independent single-well training fields, never the test cohorts.
        x,y,_ = training
        train = np.stack([np.r_[(HOT-(HOT-c.tin)*y[i,...,1]).ravel(),
                                x[i,...,0].ravel()+np.log(45)] for i,c in enumerate(cs)])
    mean = train.mean(0)
    basis = (train-mean).T/np.sqrt(len(train)-1)
    temp,perm = np.split(basis,2)
    h = temp/NOISE
    allowed = np.flatnonzero(wells(n,1.).ravel()==0)
    if not 1 <= k <= len(allowed):
        raise ValueError("invalid sensor count")
    rng = np.random.default_rng(886)
    side = int(np.ceil(np.sqrt(k)))
    grid = np.floor((np.arange(side)+.5)*n/side).astype(int)
    uniform = []
    for point in (grid[:,None]*n+grid).ravel()[:k]:
        free = np.setdiff1d(allowed,uniform)
        distance = (free//n-point//n)**2+(free%n-point%n)**2
        uniform.append(int(free[distance.argmin()]))
    layouts = {"Random":rng.choice(allowed,k,replace=False).tolist(),"Uniform":uniform,
               "D-opt":allowed[greedy(h[allowed],k)].tolist()}
    seeds = list(range(500,516))
    truth = np.stack([field(Case(seed=i)) for i in seeds])-mean
    obs = truth[:,:n*n]+rng.normal(0,NOISE,(len(truth),n*n))
    out = dict(noise=NOISE,gain=np.log1p((h*h).sum(1)).reshape(n,n),layouts={},
               test_seeds=seeds,train_count=len(cs),sensors=k)
    for name,idx in layouts.items():
        curves = {j:[] for j in ("logdet_gain","trace_t","trace_k","rmse_t","rmse_k")}
        for i in range(k+1):
            a = h[idx[:i]]
            fim = np.eye(h.shape[1])+a.T@a
            cov = np.linalg.inv(fim)
            z = obs[:,idx[:i]]/NOISE@a@cov
            curves["logdet_gain"].append(np.linalg.slogdet(fim)[1])
            for key,b,actual in zip(("t","k"),(temp,perm),np.split(truth,2,axis=1)):
                curves["trace_"+key].append(np.sum((b@cov)*b))
                curves["rmse_"+key].append(np.sqrt(np.mean((z@b.T-actual)**2)))
        out["layouts"][name] = dict(indices=idx,**curves)
    return out
