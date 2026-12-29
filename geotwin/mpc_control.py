"""Finite-control-set MPC with full-order thermal state feedback and discounted cash flows."""
from time import perf_counter
import numpy as np
from .features import features, green
from .thm_solver import TRANS
from .thm_solver import Case, HOT, YEAR, CW, geology, pressure, advance, wells, breakthrough

HOURS = 8760.
HEAT_CAP = 4.5e6
COAL = .82  # assumed displaced tCO2/MWh
CAPEX, OPEX, RATE = 12e6, 320000., .07


def orc(temp,q,tin,lift):
    mwth = q*4.18*max(0,temp-tin)/1000
    efficiency = .36*max(0,1-298.15/(temp+273.15))
    return max(0.,mwth*efficiency-q*lift/720.)


def economics(power,thermal,price=110.,carbon=30.,discount=RATE,capex=CAPEX,opex=OPEX):
    e = np.asarray(power)*HOURS
    factors = (1+discount)**(-np.arange(1.,len(e)+1))
    costs = capex+opex*factors.sum()
    pv = e@factors
    heat = np.asarray(thermal)@factors
    net_pv = np.cumsum((e*(price+COAL*carbon)-opex)*factors)-capex
    return dict(mwh=e.sum(),gwh=e.sum()/1000,heat_mwh=sum(thermal),co2_t=e.sum()*COAL,
                cumulative_npv=net_pv,
                lcoe=costs/pv if pv>0 else None,lcoh=costs/heat if heat>0 else None,
                npv=pv*(price+COAL*carbon)-costs)


def rollout(c,k,t,frac,back,limit,years,budget):
    """Productivity q=12*(22-BHP). Choke to obey pressure and remaining heat budget."""
    rows = []
    unit = wells(c.n,1.,frac)
    for _ in range(years):
        p,fx,fy = pressure(k*np.exp(c.alpha*(HOT-t)),unit)
        # psi includes lumped injection skin. Max BHP = 22 + (psi-1/12)*q.
        lifts = p[unit>0]-p[unit<0].item()+.14*unit[unit>0]
        psi = lifts.max()
        max_q = (limit-22)/max(psi-1/12,1e-9)
        heat_per_lps = (HOT-c.tin)*4.18*HOURS/1000
        q = min(12*(22-back),max_q,max(0,budget)/heat_per_lps)
        bhp = 22-q/12
        t,heat,_ = advance(t,q*fx,q*fy,unit*q,c.tin,1.)
        heat *= YEAR*CW/3.6e12
        budget -= heat
        avg = c.tin+heat*1000/(HOURS*4.18*q) if q>0 else c.tin
        net = orc(avg,q,c.tin,q*(lifts@unit[unit>0]))
        rows.append(dict(temp=t[unit<0].item(),mw=net,heat=heat,q1=q*frac,
                         q2=q*(1-frac),back=bhp,pinj=bhp+q*psi))
    return t,rows,budget



YEARS, INTERVAL, LOOKAHEAD = 30, 3, 9
THRESHOLD, PENALTY = 160., 20000.
MENU = tuple((f,22-q/12) for f in (.1,.3,.5,.7,.9) for q in (32.,40.))
FIXED = (.5,22-40/12)
STRATEGIES = ("Fixed","FVM-MPC","PI-FNO-MPC")


def score(mw, temp, price, carbon):
    """Common discounted objective on end temperatures and mean annual power."""
    factors = (1+RATE)**(-np.arange(1.,mw.shape[-1]+1))
    return (mw*HOURS*(price+COAL*carbon)-PENALTY*np.maximum(THRESHOLD-temp,0))@factors


def fvm_candidates(c,k,t,limit,horizon,budget,price,carbon):
    predictions = [rollout(c,k,t,*action,limit,horizon,budget)[1] for action in MENU]
    def series(key):
        return np.array([[row[key] for row in path] for path in predictions])
    return score(series("mw"),series("temp"),price,carbon)


def pi_candidates(net,c,k,t,limit,horizon,budget,price,carbon):
    """One action-conditioned PI-FNO batch. No full-order pressure or thermal steps."""
    if budget <= 0:
        return np.zeros(len(MENU))
    unit = np.stack([wells(c.n,1.,f) for f,_ in MENU])
    producers = unit[0] < 0
    injectors = unit[0] > 0
    weights = unit[:,injectors]
    # The initial Green feature depends only on the split, not on total rate.
    perm = k/c.k*np.exp(c.alpha*(HOT-t))
    p0 = np.repeat(green(np.broadcast_to(perm,unit[::2].shape),unit[::2]),2,axis=0)
    def lifts(p):
        return p[:,injectors]-p[:,producers]+.14*weights

    start = lifts(p0/(TRANS*c.k))
    requested = np.array([12*(22-back) for _,back in MENU])
    q = np.minimum(requested,(limit-22)/np.maximum(start.max(1)-1/12,1e-9))
    x = features(c,k,t,unit*q[:,None,None],q,horizon,p0)
    y = net.forward(x)
    end = lifts(y[...,0]/q[:,None,None])
    # Reconstruct a monotone quadratic producer curve from the two forecast
    # temperatures and the observed initial value. Approximate lift linearly.
    hot = t[producers].item()
    final,previous = np.clip(HOT-(HOT-c.tin)*y[:,producers,1:].reshape(-1,2).T,c.tin,HOT)
    delta = final-hot
    curvature = np.clip((final-previous)*horizon-delta,-abs(delta),abs(delta))
    u = np.arange(horizon+1)/horizon
    temps = hot+delta[:,None]*u+curvature[:,None]*u*(u-1)
    avg = (temps[:,1:]+temps[:,:-1])/2
    heads = start[:,None,:]+u[None,:-1,None]*(end-start)[:,None,:]
    max_q = (limit-22)/np.maximum(heads.max(2)-1/12,1e-9)
    flow = np.minimum(requested[:,None],max_q)
    heat_per_lps = (HOT-c.tin)*4.18*HOURS/1000
    remaining = np.full(len(MENU),float(budget))
    for j in range(horizon):
        flow[:,j] = np.minimum(flow[:,j],np.maximum(0,remaining)/heat_per_lps)
        remaining -= flow[:,j]*4.18*(avg[:,j]-c.tin)*HOURS/1000
    lift = flow*(heads*weights[:,None,:]).sum(2)
    efficiency = .36*np.maximum(0,1-298.15/(avg+273.15))
    mw = np.maximum(0,flow*(4.18*(avg-c.tin)*efficiency/1000-lift/720))
    return score(mw,temps[:,1:],price,carbon)


def closed_loop(label,net,c,k,price,carbon,limit):
    t = np.full_like(k,HOT)
    rows,decisions = [],[]
    budget = HEAT_CAP
    for year in range(0,YEARS,INTERVAL):
        horizon = min(LOOKAHEAD,YEARS-year)
        args = c,k,t,limit,horizon,budget,price,carbon
        if label == "Fixed":
            best,elapsed,scores = FIXED,0.,[]
        else:
            start = perf_counter()
            scores = (pi_candidates(net,*args) if label == "PI-FNO-MPC"
                      else fvm_candidates(*args))
            best = MENU[int(np.argmax(scores))]
            elapsed = 1000*(perf_counter()-start)
        decisions.append(dict(year=year,horizon=horizon,action=best,scores=scores,ms=elapsed))
        # Sole state update for all policies. Candidate states are discarded.
        t,actual,budget = rollout(c,k,t,*best,limit,INTERVAL,budget)
        rows.extend(actual)
    series = {key:[r[key] for r in rows] for key in rows[0]}
    series["temp"].insert(0,HOT)
    series.update(breakthrough=breakthrough(series["temp"],THRESHOLD),decisions=decisions,
                  optimization_ms=sum(d["ms"] for d in decisions),
                  **economics(series["mw"],series["heat"],price,carbon))
    return series


def simulate(price=110.,carbon=30.,limit=30.,net=None):
    if limit <= 22:
        raise ValueError("pressure ceiling must exceed reservoir reference")
    if net is None:
        from . import ROOT
        from .fno_sciml import FNO
        checkpoint = ROOT/"results/pi_fno.npz"
        if checkpoint.exists():
            net = FNO.load(checkpoint)
        else:
            from .experiment import training_data, train, PI_WEIGHT
            net = train(*training_data()[:2],PI_WEIGHT)[0]
    c = Case(seed=0,n=12,sigma=.85,alpha=.009)
    k = geology(c)
    result = dict(price=price,carbon=carbon,limit=limit,capex=CAPEX,opex=OPEX,
                  coal=COAL,discount=RATE,heat_cap=HEAT_CAP,threshold=THRESHOLD,
                  horizon=LOOKAHEAD,interval=INTERVAL,years=YEARS,penalty=PENALTY,
                  hours=HOURS,plant=vars(c),menu=MENU,strategies=STRATEGIES)
    for label in STRATEGIES:
        a = result[label] = closed_loop(label,net,c,k,price,carbon,limit)
        base,bt = result["Fixed"]["breakthrough"],a["breakthrough"]
        a["delay"] = bt-base if None not in (base,bt) else None
    fvm,pi = (result[k] for k in STRATEGIES[1:])
    result["speedup"] = fvm["optimization_ms"]/pi["optimization_ms"]
    # Backwards-compatible v1 API aliases.
    result.update(MPC=fvm,delay=fvm["delay"])
    return result
