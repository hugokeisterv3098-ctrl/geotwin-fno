"""Cell-centred finite volumes. Temperatures in degC, gauge pressures in MPa."""
from dataclasses import dataclass
from math import erfc, exp, sqrt
import numpy as np

YEAR = 365 * 86400
HOT, LENGTH, HEIGHT = 190., 1200., 80.
CW, BULK, KTH = 4.18e6, .12*4.18e6 + .88*2.3e6, 2.6
TRANS = 9.869233e-16 * HEIGHT / .0004 * 1e9  # mD to L/s/MPa
COND = KTH * HEIGHT / CW * 1000  # equivalent water flow in L/s


@dataclass(frozen=True)
class Case:
    seed: int = 0
    n: int = 16
    k: float = 45.  # geometric mean, mD
    sigma: float = .5
    tin: float = 55.
    q: float = 40.
    alpha: float = .007


def coords(n):
    y, x = np.mgrid[:n, :n]
    return (x+.5)/n, (y+.5)/n


def geology(case):
    rng = np.random.default_rng(case.seed)
    x, y = coords(case.n)
    z = sum(np.cos(2*np.pi*(i*x+j*y)+rng.uniform(0, 2*np.pi))
            / (i*i+j*j)**.65
            for i in range(4) for j in range(-3, 4) if i or j > 0)
    z += 2.5*np.exp(-((y-.5-.04*np.sin(6*x))/.08)**2)
    return case.k*np.exp(case.sigma*(z-z.mean())/z.std())


def wells(n, q, split=None):
    s = np.zeros((n, n))
    if split is None:
        s[n//2, n//6] = q
    else:
        s[n//2, n//6] = q*split
        s[n//5, n//6] = q*(1-split)
    s[n//2, -1-n//6] = -q
    return s


def capacity(n):
    return BULK*(LENGTH/n)**2*HEIGHT/CW*1000/YEAR  # L/s times years


def faces(k):
    r = 1/k
    return 2*TRANS/(r[..., 1:]+r[..., :-1]), 2*TRANS/(r[..., 1:, :]+r[..., :-1, :])


def div(fx, fy):
    out = np.zeros((*fx.shape[:-1], fx.shape[-1]+1))
    out[..., :-1] += fx
    out[..., 1:] -= fx
    out[..., :-1, :] += fy
    out[..., 1:, :] -= fy
    return out


def pressure(k, s):
    """No-flow boundaries, balanced sources. Pin one cell then remove mean."""
    if abs(s.sum()) > 1e-8 or np.min(k) <= 0:
        raise ValueError("unbalanced flow or nonpositive permeability")
    tx, ty = faces(k)
    a = np.zeros((s.size, s.size))
    ids = np.arange(s.size).reshape(s.shape)
    for i, j, t in [(ids[:, :-1], ids[:, 1:], tx), (ids[:-1], ids[1:], ty)]:
        a[i, j] = a[j, i] = -t
    np.fill_diagonal(a, -a.sum(1))
    a[0, 0] += tx.mean()
    p = np.linalg.solve(a, s.ravel()).reshape(s.shape)
    p -= p.mean()
    return p, tx*(p[:, :-1]-p[:, 1:]), ty*(p[:-1]-p[1:])


def face_coeff(f):
    return np.maximum(f, 0)+COND, np.minimum(f, 0)-COND


def advance(t, fx, fy, s, tin, years):
    """Frozen Darcy flux over a splitting interval, exact time-integrated heat ledger."""
    ax, bx = face_coeff(fx)
    ay, by = face_coeff(fy)
    sink = np.maximum(-s, 0)
    out = sink.copy()
    out[:, :-1] += ax
    out[:, 1:] -= bx
    out[:-1] += ay
    out[1:] -= by
    cap = capacity(len(t))
    steps = max(1, int(np.ceil(years*out.max()/(.86*cap))))
    dt = years/steps
    source = np.maximum(s, 0)*tin
    heat = 0.
    for _ in range(steps):
        x = ax*t[:, :-1]+bx*t[:, 1:]
        y = ay*t[:-1]+by*t[1:]
        heat += np.sum(sink*(t-tin))*dt
        t = t + dt/cap*(source-sink*t-div(x, y))
    return t, heat, steps


def stress(t):
    return 30000.*9e-6/(1-.24)*(HOT-t)


def fault_screen(t,p):
    """45-degree plane under uniaxial unloading, compression positive. MPa."""
    shear = .5*stress(t)
    normal = 55.-(22.+p)-shear
    margin = .65*normal-shear
    return dict(min_effective_normal_mpa=normal.min(),min_margin_mpa=margin.min(),
                nonpositive_margin_fraction=np.mean(margin<=0))


def breakthrough(temps, threshold=160.):
    for i, v in enumerate(temps[1:], 1):
        if v <= threshold:
            return i-1+(temps[i-1]-threshold)/(temps[i-1]-v)
    return None


def solve(c, years=30):
    k = geology(c)
    s = wells(c.n, c.q)
    t = np.full_like(k, HOT)
    temps, drops, steps, heat = [HOT], [0.], [], 0.
    fields = {}
    for year in range(years+1):
        p, x, y = pressure(k*np.exp(c.alpha*(HOT-t)), s)
        if year in (5, 15, years-1, years):
            fields[year] = t
        if year == years:
            break
        t, h, count = advance(t, x, y, s, c.tin, 1)
        heat += h
        steps.append(count)
        temps.append(float(t[s < 0].item()))
        drops.append(float(stress(t).mean()))
    return dict(p=p, t=t, previous=fields[years-1], temps=temps, stress=drops,
                peak_mpa=stress(t).max(), shear_proxy_mpa=.5*stress(t).max(),
                fields=fields, breakthrough=breakthrough(temps), steps=steps, fault=fault_screen(t,p),
                heat_mwh=heat*YEAR*CW/3.6e12,
                energy_error=abs(capacity(c.n)*(HOT-t).sum()-heat)/max(heat, 1e-12))


def ogata_banks(n=800):
    """Unit step Dirichlet inlet, zero-gradient distant outflow."""
    u, d, end = .45, .025, 1.
    dx = 1.6/n
    x = (np.arange(n)+.5)*dx
    exact = np.array([.5*(erfc((v-u*end)/sqrt(4*d*end))+
                      exp(u*v/d)*erfc((v+u*end)/sqrt(4*d*end))) for v in x])
    steps = int(np.ceil(end*(u/dx+3*d/dx**2)/.84))
    c = np.zeros(n)
    f = np.empty(n+1)
    for _ in range(steps):
        f[0] = u+2*d/dx*(1-c[0])
        f[-1] = u*c[-1]
        f[1:-1] = u*c[:-1]-d/dx*np.diff(c)
        c -= end/(steps*dx)*np.diff(f)
    return dict(x=x, exact=exact, numerical=c,
                relative_l2=np.linalg.norm(c-exact)/np.linalg.norm(exact))
