"""Fixed, label-free inputs for the residual operator. No full-order solves."""
from functools import lru_cache
import numpy as np
from .thm_solver import HOT, TRANS, COND, capacity, coords, div, faces, geology, wells

CHANNELS = 13
GREEN_STEPS = 12


def darcy_scale(c):
    """Characteristic pressure in MPa for a square reservoir, Q μ / (H k_g)."""
    if c.q <= 0 or c.k <= 0:
        raise ValueError("Darcy scales require positive rate and permeability")
    return c.q/(TRANS*c.k)


def scales(x):
    # The producer carries the total flow even for multiple injectors.
    return (40+15*x[..., 5])/(45*TRANS*np.exp(x[..., 8]))


@lru_cache(maxsize=8)
def _cosine_basis(n):
    i = np.arange(n)
    basis = np.sqrt(2/n)*np.cos(np.pi/n*(i[:, None]+.5)*i)
    basis[:, 0] /= np.sqrt(2)
    eigen = 4*np.sin(np.pi*i/(2*n))**2
    denom = eigen[:, None]+eigen
    denom[0, 0] = np.inf
    return basis, 1/denom


def green(k, source):
    """Truncated cosine expansion with diagonal scaling and fixed Krylov budget.

    k and source are dimensionless. Works on a batch of square grids. Removing
    the mean at each application leaves the constant Neumann mode untouched.
    """
    basis, inverse = _cosine_basis(k.shape[-1])
    tx, ty = faces(k/TRANS)
    scale = k**(-.5)
    p = np.zeros_like(k)
    r = source
    def inner(a, b):
        return (a*b).sum((-2, -1), keepdims=True)

    for step in range(GREEN_STEPS):
        z = basis.T @ (scale*r) @ basis
        z = scale*(basis @ (z*inverse) @ basis.T)
        z -= z.mean((-2, -1), keepdims=True)
        rz = inner(r, z)
        direction = z if not step else z+(rz/np.maximum(last, 1e-28))*direction
        action = div(tx*(direction[..., :-1]-direction[..., 1:]),
                     ty*(direction[..., :-1, :]-direction[..., 1:, :]))
        size = rz/np.maximum(inner(direction, action), 1e-28)
        p += size*direction
        r = r-size*action
        last = rz
    return p


def _mix(cold, k, p, source, q, years):
    """Frozen upstream graph filter. Cap local mixing at one per sweep.

    This cheap feature uses neither pressure updates nor adaptive transport
    substeps. It is not conservative and is never used to score the plant.
    """
    tx, ty = faces(k/TRANS)
    fx = q*tx*(p[..., :-1]-p[..., 1:])
    fy = q*ty*(p[..., :-1, :]-p[..., 1:, :])
    rates = np.zeros((*cold.shape, 4))
    rates[..., 1:, 0] = np.maximum(fx, 0)+COND
    rates[..., :-1, 1] = np.maximum(-fx, 0)+COND
    rates[..., 1:, :, 2] = np.maximum(fy, 0)+COND
    rates[..., :-1, :, 3] = np.maximum(-fy, 0)+COND
    inject = q*np.maximum(source, 0)
    total = rates.sum(-1)+inject
    sweeps = 2*years
    dt = 1/np.maximum(2*capacity(cold.shape[-1]), total)
    left, right, up, down = np.moveaxis(rates*dt[..., None], -1, 0)
    stay = 1-total*dt
    inlet = inject*dt
    for _ in range(sweeps):
        z = inlet+stay*cold
        z[..., 1:] += left[..., 1:]*cold[..., :-1]
        z[..., :-1] += right[..., :-1]*cold[..., 1:]
        z[..., 1:, :] += up[..., 1:, :]*cold[..., :-1, :]
        z[..., :-1, :] += down[..., :-1, :]*cold[..., 1:, :]
        cold = z
    return cold


def features(c, k, initial, sources, rates, years, p0=None):
    """Encode a batch with shared geology and current temperature, no future data."""
    q = np.asarray(rates, dtype=float)[:, None, None]
    source = np.asarray(sources)/q
    start = (HOT-initial)/(HOT-c.tin)
    beta = c.alpha*(HOT-c.tin)
    perm = k/c.k*np.exp(beta*start)
    if p0 is None:
        p0 = green(np.broadcast_to(perm, source.shape), source)
    cold = _mix(np.broadcast_to(start, source.shape), perm, p0, source, q, years)
    p1 = green(k/c.k*np.exp(beta*cold), source)
    x, y = coords(c.n)
    channels = [np.log(k/45), source*q/40, 2*x-1, 2*y-1, p0, (q-40)/15,
                (c.tin-55)/20, (c.alpha-.007)/.004, np.log(c.k/45),
                start, cold, p1, years/30]
    return np.stack(np.broadcast_arrays(*channels), -1)


def encode(c):
    darcy_scale(c)
    k = geology(c)
    return features(c, k, np.full_like(k, HOT), [wells(c.n, c.q)], [c.q], 30)[0]
