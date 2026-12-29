"""Channels-last real FNO, complex Fourier multipliers and explicit vector-Jacobian products."""
import numpy as np
from .thm_solver import HOT, capacity, div, faces, face_coeff
from .features import CHANNELS, darcy_scale, encode, scales

PI_WEIGHT = .01
STEPS = 260
BATCH = 8
TOLERANCE = 1e-5


def targets(c, result):
    return np.stack([result["p"], (HOT-result["t"])/(HOT-c.tin),
                     (HOT-result["previous"])/(HOT-c.tin)], -1)


def physics(y, x, backward=True):
    """Terminal finite-volume residuals. Return per-sample squared norms and gradient of mean sum."""
    p, c, old = np.moveaxis(y, -1, 0)
    s = 40*x[..., 1]
    q = -s.min((1,2), keepdims=True)
    beta = (.007+.004*x[..., 7])*(HOT-55-20*x[..., 6])
    k = 45*np.exp(x[..., 0]+beta*c)
    cap = capacity(c.shape[-1])
    edges = []
    for axis, tr in zip((2,1), faces(k)):
        l, r = [tuple(slice(None) if j != axis else sl for j in range(3))
                for sl in (slice(None,-1), slice(1,None))]
        flow = tr*(p[l]-p[r])
        a, b = face_coeff(flow)
        edges.append((l,r,tr,flow,a,b))
    mass = div(*(f for _,_,_,f,_,_ in edges))-s
    sink = np.maximum(-s, 0)
    energy = cap*(c-old)+sink*c-np.maximum(s,0)
    energy += div(*(a*c[l]+b*c[r] for l,r,_,_,a,b in edges))
    losses = np.stack([np.sum((v/q)**2, axis=(1,2)) for v in (mass, energy)], -1)
    if not backward:
        return losses
    dm, de = (2*v/(len(y)*q*q) for v in (mass, energy))
    dc = de*(cap+sink)
    dp = np.zeros_like(p)
    for l,r,tr,f,a,b in edges:
        dh = de[l]-de[r]
        df = dm[l]-dm[r]+dh*np.where(f>0,c[l],c[r])
        dp[l] += df*tr
        dp[r] -= df*tr
        # Derivative of harmonic transmissibility via local log permeability.
        w = df*f/(k[l]+k[r])
        dc[l] += dh*a+w*k[r]*beta[l]
        dc[r] += dh*b+w*k[l]*beta[r]
    return losses, np.stack([dp,dc,-cap*de], -1)


class SpectralConv2d:
    def __init__(self, rng, width, modes):
        self.m = modes
        self.weight = rng.normal(0,.55/np.sqrt(width),(2,2*modes,modes,width,width))

    def forward(self, x):
        h,w = x.shape[1:3]
        if 2*self.m > min(h,w):
            raise ValueError("insufficient grid for retained modes")
        rows = np.arange(-self.m,self.m)
        z = np.fft.rfft2(x,axes=(1,2),norm="ortho")
        low = z[:,rows,:self.m]
        mat = self.weight[0]+1j*self.weight[1]
        z.fill(0)
        z[:,rows,:self.m] = np.einsum("...hwi,...hwio->...hwo",low,mat)
        out = np.fft.irfft2(z,s=(h,w),axes=(1,2),norm="ortho")
        return out, (low,mat,rows)

    def backward(self, dy, cache):
        low,mat,rows = cache
        h,w = dy.shape[1:3]
        z = np.fft.rfft2(dy,axes=(1,2),norm="ortho")
        g = z[:,rows,:self.m]
        # irfft adjoint doubles interior columns. rfft adjoint halves them
        # on the dx path, so they cancel there. Nyquist is never retained.
        dw = np.einsum("bhwi,bhwo->hwio",low.conj(),g)
        dw[:,1:] *= 2
        z.fill(0)
        z[:,rows,:self.m] = np.einsum("bhwo,hwio->bhwi",g,mat.conj())
        dx = np.fft.irfft2(z,s=(h,w),axes=(1,2),norm="ortho")
        return dx,np.stack((dw.real,dw.imag))


def outer(x,g):
    return x.reshape(-1,x.shape[-1]).T @ g.reshape(-1,g.shape[-1])


class FNO:
    def __init__(self, width=8, modes=3, depth=2, seed=32):
        rng = np.random.default_rng(seed)
        self.params = {}
        self.layers = []
        for name,i,j in [("lift",CHANNELS,width),("pressure",width,1),("thermal",width,2)]+[
                (str(d),width,width) for d in range(depth)]:
            self.params[name+".W"] = rng.normal(0,.8/i**.5,(i,j))
            self.params[name+".b"] = np.zeros(j)
        for d in range(depth):
            layer = SpectralConv2d(rng,width,modes)
            self.layers.append(layer)
            self.params[f"{d}.fft"] = layer.weight

    def forward(self,x,training=False):
        p = self.params
        z = x@p["lift.W"]+p["lift.b"]
        tape = []
        for i,layer in enumerate(self.layers):
            spectral,cache = layer.forward(z)
            a = np.tanh(spectral+z@p[f"{i}.W"]+p[f"{i}.b"])
            if training:
                tape.append((z,cache,a))
            z = a
        # Two separate projections in physical similarity coordinates. The
        # pressure intercept scales a nonconstant basis, so it survives gauge fixing.
        ps = x[..., 11:12]*(1+.2*p["pressure.b"]) + .04*(z@p["pressure.W"])
        ps -= ps.mean((1,2), keepdims=True)
        thermal = z@p["thermal.W"]+p["thermal.b"]
        cold = x[..., 10:11]+.15*thermal[..., :1]
        old = cold+.02*thermal[..., 1:]
        y = np.concatenate([ps*scales(x)[..., None], cold, old], -1)
        return (y,(x,tape,z)) if training else y

    def backward(self,g,cache):
        x,tape,z = cache
        gp = g[..., :1]*scales(x)[..., None]
        gp -= gp.mean((1,2), keepdims=True)
        gt = np.stack([.15*(g[..., 1]+g[..., 2]), .02*g[..., 2]], -1)
        grads = {"pressure.W": outer(z,.04*gp),
                 "pressure.b": (.2*gp*x[..., 11:12]).sum((0,1,2)),
                 "thermal.W": outer(z,gt), "thermal.b": gt.sum((0,1,2))}
        g = .04*gp@self.params["pressure.W"].T+gt@self.params["thermal.W"].T
        for i in reversed(range(len(tape))):
            z,state,a = tape[i]
            g *= 1-a*a
            grads[f"{i}.W"] = outer(z,g)
            grads[f"{i}.b"] = g.sum((0,1,2))
            dz,grads[f"{i}.fft"] = self.layers[i].backward(g,state)
            g = dz+g@self.params[f"{i}.W"].T
        grads["lift.W"] = outer(x,g)
        grads["lift.b"] = g.sum((0,1,2))
        return grads

    def loss(self,x,target,lam):
        y,cache = self.forward(x,True)
        delta = y-target
        scale = scales(x)
        delta[..., 0] /= scale
        data = np.mean(delta**2)
        delta[..., 0] /= scale
        residual,grad = physics(y,x)
        pde = residual.sum(1).mean()
        return data, pde, self.backward(2*delta/delta.size+lam*grad,cache)

    def save(self,path):
        np.savez(path,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as state:
            net = cls(state["lift.b"].size,state["0.fft"].shape[2],
                      sum(k.endswith(".fft") for k in state))
            for k,v in net.params.items():
                v[:] = state[k]
        return net


class Adam:
    def __init__(self,p):
        self.p = p
        self.t = 0
        self.m = {k:np.zeros_like(v) for k,v in p.items()}
        self.v = {k:np.zeros_like(v) for k,v in p.items()}

    def step(self,g,lr):
        self.t += 1
        for k,v in self.p.items():
            self.m[k] = .9*self.m[k]+.1*g[k]
            self.v[k] = .999*self.v[k]+.001*g[k]**2
            v -= lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-8)


def learning_rate(i, steps):
    return .01*(.05+.95*(1+np.cos(np.pi*i/max(1, steps-1)))/2)


def train(x,y,lam,steps=STEPS):
    net = FNO()
    opt = Adam(net.params)
    rng = np.random.default_rng(48)
    history = []
    for i in range(steps):
        idx = rng.choice(len(x),min(BATCH,len(x)),replace=False)
        mse,pde,g = net.loss(x[idx],y[idx],lam)
        opt.step(g,learning_rate(i,steps))
        history.append([mse,pde])
    return net,history


def gradient_check(eps=1e-5):
    from .thm_solver import Case
    rng = np.random.default_rng(6)
    net = FNO()
    x = encode(Case(seed=90,n=8))[None]
    target = rng.normal(size=(*x.shape[:-1],3))
    lam = PI_WEIGHT
    _,_,grads = net.loss(x,target,lam)
    def objective(batch=1):
        inputs = np.broadcast_to(x,(batch,*x.shape[1:]))
        y = net.forward(inputs)
        diff = y-target
        diff[..., 0] /= scales(inputs)
        return np.mean(diff**2,axis=(1,2,3))+lam*physics(y,inputs,False).sum(1)
    errors = {}
    for k,v in net.params.items():
        fd = np.zeros_like(v)
        if k.endswith(".fft"):
            # Batch independent ±epsilon weight copies to check every real scalar.
            layer = net.layers[int(k.split(".")[0])]
            for start in range(0,v.size,32):
                idx = np.arange(start,min(start+32,v.size))
                count = len(idx)
                copies = np.broadcast_to(v,(2*count,*v.shape)).copy()
                copies.reshape(2*count,-1)[np.arange(2*count),np.repeat(idx,2)] += np.tile([eps,-eps],count)
                layer.weight = copies.swapaxes(0,1)
                losses = objective(2*count)
                fd.flat[idx] = (losses[::2]-losses[1::2])/(2*eps)
            layer.weight = v
        else:
            for idx in np.ndindex(v.shape):
                base = v[idx]
                v[idx] = base+eps
                hi = objective()[0]
                v[idx] = base-eps
                lo = objective()[0]
                v[idx] = base
                fd[idx] = (hi-lo)/(2*eps)
        a = grads[k]
        errors[k] = np.linalg.norm(fd-a)/max(np.linalg.norm(fd)+np.linalg.norm(a),1e-12)
    return dict(errors=errors, count=sum(v.size for v in net.params.values()),
                eps=eps, tolerance=TOLERANCE, grid=x.shape[1], weight=lam)
