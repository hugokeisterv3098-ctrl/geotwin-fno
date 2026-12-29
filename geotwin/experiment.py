"""Predeclared splits, fixed physical units and paired benchmark timings."""
from dataclasses import asdict
from time import perf_counter
import numpy as np
from .thm_solver import Case, HOT, solve, pressure, advance, geology, wells
from .features import GREEN_STEPS, features, encode, scales
from .fno_sciml import targets, physics, train, PI_WEIGHT, STEPS, BATCH, learning_rate

WEIGHTS = (0., .002, .01, .05)
TRAIN_COUNT = 96
TRAIN_LO = (30, .18, 42, 26, .004)
TRAIN_HI = (65, .76, 68, 53, .01)
HORIZONS = (3, 6, 9)
REPEATS = 5


def cases(split):
    start,count,n = {"train":(100,TRAIN_COUNT,16),"ID":(200,8,16),
                     "OOD":(300,8,16),"SR":(400,5,24)}[split]
    out = []
    for seed in range(start,start+count):
        rng = np.random.default_rng(seed+7000)
        if split == "train":
            k,sigma,tin,q,alpha = rng.uniform(TRAIN_LO, TRAIN_HI)
        else:
            k,sigma,tin,q,alpha = rng.uniform([32,.25,42,30,.004],[60,.65,68,50,.01])
        if split == "OOD":
            sigma = rng.uniform(.8,1.1)
            q = rng.uniform(55,66)
        out.append(Case(seed,n,k,sigma,tin,q,alpha))
    return out


def dataset(cs):
    x,y,ms = [],[],[]
    for c in cs:
        start = perf_counter()
        result = solve(c)
        ms.append(1000*(perf_counter()-start))
        x.append(encode(c))
        y.append(targets(c,result))
    return np.stack(x),np.stack(y),ms


def control_samples(cs):
    """Supervised transitions on training geology only, under switched well controls."""
    xs, ys, records = [], [], []
    for c in cs:
        rng = np.random.default_rng(9300+c.seed)
        k = geology(c)
        t = np.full_like(k, HOT)
        for year, duration in enumerate(rng.permutation(HORIZONS)):
            split = float(rng.choice([.1,.3,.5,.7,.9]))
            q = rng.uniform(28, 45)
            s = wells(c.n, q, split)
            xs.append(features(c, k, t, [s], [q], int(duration))[0])
            for _ in range(duration):
                _, fx, fy = pressure(k*np.exp(c.alpha*(HOT-t)), s)
                previous = t
                t, _, _ = advance(t,fx,fy,s,c.tin,1)
            p, _, _ = pressure(k*np.exp(c.alpha*(HOT-t)), s)
            ys.append(targets(c, dict(p=p,t=t,previous=previous)))
            records.append(dict(seed=c.seed, block=year, years=int(duration), split=split, q=q))
    return np.stack(xs),np.stack(ys),records


def training_data():
    cs = cases("train")
    x,y,_ = dataset(cs)
    inputs,outputs,records = control_samples(cs[::3])
    return np.concatenate((x,inputs)), np.concatenate((y,outputs)), records


def relative(a,b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)


def infer(net,c):
    y = net.forward(encode(c)[None])[0]
    return y[...,0],HOT-(HOT-c.tin)*y[...,1]


def evaluate(net,cs,data,timing=True):
    x,y,ms = data
    pred = net.forward(x)
    residuals = physics(pred,x,False)
    mass,energy = residuals.mean(0)
    temp = lambda a: HOT-a[...,1]*np.array([HOT-c.tin for c in cs])[:,None,None]
    p,t = pred[...,0],temp(pred)
    truth = temp(y)
    per_case = [dict(seed=c.seed, pressure=relative(p[i],y[i,...,0]),
                     temperature=relative(t[i],truth[i]),cooling=relative(HOT-t[i],HOT-truth[i]),
                     mass=residuals[i,0],energy=residuals[i,1])
                for i,c in enumerate(cs)]
    metrics = {k:np.mean([v[k] for v in per_case]) for k in ("pressure","temperature","cooling")}
    metrics.update(mass=mass,energy=energy,pde=mass+energy,per_case=per_case)
    if timing:
        times = []
        for c in cs:
            start = perf_counter()
            for _ in range(REPEATS):
                infer(net,c)
            times.append((perf_counter()-start)*1000/REPEATS)
        metrics.update(fvm_ms=np.median(ms),model_ms=np.median(times),
                       speedup=np.median(ms)/np.median(times),times_ms=times)
    return metrics,t[0],truth[0]


def experiment(path,training=None):
    cohorts = {name:cases(name) for name in ("train","ID","OOD","SR")}
    x,y,records = training_data() if training is None else training
    trained = {w:train(x,y,w) for w in WEIGHTS}
    trained[PI_WEIGHT][0].save(path)
    result = dict(cases={k:list(map(asdict,v)) for k,v in cohorts.items()},
                  weight=PI_WEIGHT,history={},metrics={},maps={},ablation=[],repeats=REPEATS,
                  training=dict(controls=records,steps=STEPS,batch=BATCH,
                                lr=[learning_rate(i, STEPS) for i in range(STEPS)],
                                low=TRAIN_LO,high=TRAIN_HI,green_steps=GREEN_STEPS,
                                ood_sigma=(.8,1.1),ood_q=(55,66),
                                width=trained[PI_WEIGHT][0].params["lift.b"].size,
                                modes=trained[PI_WEIGHT][0].layers[0].m,
                                depth=len(trained[PI_WEIGHT][0].layers)))
    for label,w in (("Data",0.),("PI",PI_WEIGHT)):
        result["history"][label] = trained[w][1]
    for split in ("ID","OOD","SR"):
        cs = cohorts[split]
        data = dataset(cs)
        a = result["metrics"][split] = dict(fvm_times_ms=data[2])
        maps = result["maps"][split] = {}
        for label,w in (("Data",0.),("PI",PI_WEIGHT)):
            a[label],maps[label],maps["FVM"] = evaluate(trained[w][0],cs,data)
        a["reduction"] = {k:1-a["PI"][k]/a["Data"][k] for k in ("mass","energy","pde")}
        a["reference_pde"] = physics(data[1],data[0],False).mean(0)
        # Include the fixed input features as a baseline for the learned correction.
        prior_p = data[0][...,11]*scales(data[0])
        prior_c = data[0][...,10]
        dt = np.array([HOT-c.tin for c in cs])[:,None,None]
        a["prior"] = {
            key: np.mean([relative(i,j) for i,j in zip(guess,truth)])
            for key,guess,truth in (("pressure",prior_p,data[1][...,0]),
                                    ("cooling",prior_c,data[1][...,1]),
                                    ("temperature",HOT-prior_c*dt,HOT-data[1][...,1]*dt))
        }
        if split == "ID":
            for w,(net,_) in trained.items():
                result["ablation"].append(dict(weight=w,**evaluate(net,cs,data,False)[0]))
    return result
