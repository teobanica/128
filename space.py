"""The same energy as in cloud.py, in 3 dimensions and without any symmetry.
Cartesian Hermite functions with nx+ny+nz <= cut (in units of the 3 trap frequencies)."""
import numpy as np
from scipy.special import roots_hermite
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
from cloud import hermite


def ap(A, T, ax):
    return np.moveaxis(np.tensordot(A, T, axes=(1, ax)), 0, ax)


class Space:
    def __init__(self, s=6, om=(1., 1., 1.), cut=12, ng=None, nk=20, kmax=8.0):
        self.s, self.om, self.cut = s, om, cut
        self.ms = np.arange(s, -s - 1, -1.0)
        m = self.ms[1:]
        self.sp = np.sqrt(s * (s + 1) - m * (m + 1))
        ng = ng or int(1.4 * cut) + 12
        y, v = roots_hermite(ng)
        self.x, self.wx, self.h, self.Fk, self.k, self.wk = [], [], [], [], [], []
        t, u = leggauss(nk)
        self.n = [int(cut / o) + 1 for o in om]
        for o, n in zip(om, self.n):
            x = y / np.sqrt(2 * o)
            w = np.exp(np.log(v) + y * y) / np.sqrt(2 * o)
            self.x.append(x); self.wx.append(w)
            self.h.append(hermite(n, np.sqrt(o) * x) * o ** 0.25)
            K = kmax * max(1, np.sqrt(o))
            k = K * (t + 1) / 2; wk = K * u / 2
            self.k.append(np.concatenate([-k[::-1], k])); self.wk.append(np.concatenate([wk[::-1], wk]))
        # last direction: k>0 only
        self.k[2] = self.k[2][nk:]; self.wk[2] = 2 * self.wk[2][nk:]
        for i in range(3):
            self.Fk.append(np.exp(-1j * np.outer(self.k[i], self.x[i])))
        self.W = np.einsum('i,j,k->ijk', *self.wx)
        self.WK = np.einsum('i,j,k->ijk', *self.wk) / (2 * np.pi) ** 3
        kk = np.meshgrid(*self.k, indexing='ij')
        self.kk = kk; self.K2 = sum(q * q for q in kk)
        N = np.meshgrid(*[o * (np.arange(n) + .5) for o, n in zip(om, self.n)], indexing='ij')
        self.E0 = sum(N); self.mask = self.E0 <= cut + sum(om) / 2 + 1e-9
        self.FW = [self.Fk[i] * self.wx[i] for i in range(3)]

    def fields(self, c):
        p = c
        for i in range(3):
            p = ap(self.h[i].T, p, i + 1)
        return p

    def longitudinal(self, M):
        D = 0
        for a in range(3):
            T = M[a]
            for i in range(3):
                T = ap(self.FW[i], T, i)
            D = D + self.kk[a] * T
        en = (self.WK * abs(D) ** 2 / self.K2).sum()
        G = D / self.K2 * self.WK
        P = []
        for a in range(3):
            T = self.kk[a] * G
            for i in range(3):
                T = ap(self.Fk[i].conj().T, T, i)
            P.append(T.real)
        return np.array(P), en

    def energy(self, c, par, full=False):
        a, b, ad, pz = par
        s = self.s
        psi = self.fields(c)
        d = abs(psi) ** 2
        rho = d.sum(0)
        Mp = np.einsum('i,ijkl,ijkl->jkl', self.sp, psi[:-1].conj(), psi[1:]) / s
        Mz = np.einsum('i,ijkl->jkl', self.ms, d) / s
        M = np.array([Mp.real, Mp.imag, Mz])
        P, lon = self.longitudinal(M)
        M2 = (M ** 2).sum(0)
        E = (self.E0 * abs(c) ** 2).sum() + 2 * np.pi * (a - b) * (self.W * rho ** 2).sum() \
            + 2 * np.pi * (b - ad) * (self.W * M2).sum() + 6 * np.pi * ad * lon - pz * s * (self.W * Mz).sum()
        if full:
            return dict(E=E, rho=rho, M=M, psi=psi, I2=(self.W * rho ** 2).sum(), M2=(self.W * M2).sum(), L2=lon,
                        S=[s * (self.W * q).sum() for q in M])
        V = 4 * np.pi * (b - ad) * M + 12 * np.pi * ad * P
        V[2] -= pz * s
        Vp = V[0] + 1j * V[1]
        h = (4 * np.pi * (a - b) * rho + self.ms[:, None, None, None] / s * V[2]) * psi
        sp = self.sp[:, None, None, None] / (2 * s)
        h[:-1] += sp * Vp.conj() * psi[1:]
        h[1:] += sp * Vp * psi[:-1]
        h = h * self.W
        for i in range(3):
            h = ap(self.h[i], h, i + 1)
        return E, 2 * (self.E0 * c + h) * self.mask

    def minimize(self, c, par, norm, maxiter=400, tol=1e-8):
        sh = c.shape; d = c.size
        P = (self.mask / np.sqrt(self.E0))[None]
        def fun(y):
            v = (y[:d] + 1j * y[d:]).reshape(sh) * P
            n = np.sqrt((abs(v) ** 2).sum()); u = v * np.sqrt(norm) / n
            E, g = self.energy(u, par)
            g = g - u * np.real(np.vdot(u, g)) / norm
            g = (g * P / n / np.sqrt(norm)).ravel()
            return E / norm, np.concatenate([g.real, g.imag])
        c = c * self.mask; c = c / np.linalg.norm(c)
        y = (c * np.sqrt(self.E0)[None]).ravel(); y /= np.linalg.norm(y)
        r = minimize(fun, np.concatenate([y.real, y.imag]), jac=True, method='L-BFGS-B',
                     options=dict(maxiter=maxiter, maxfun=2 * maxiter, maxcor=15, ftol=1e-14, gtol=tol, maxls=40))
        v = (r.x[:d] + 1j * r.x[d:]).reshape(sh) * P
        return r.fun, v * np.sqrt(norm) / np.linalg.norm(v), r.nit

    def random(self, rng, noise=1.0):
        """random spinor in the lowest state, plus noise in the excited ones"""
        c = noise * (rng.standard_normal((2 * self.s + 1, *self.n)) + 1j * rng.standard_normal((2 * self.s + 1, *self.n)))
        c = c / (self.E0 / self.E0.min()) ** 2.5
        return c * self.mask
