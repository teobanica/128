"""Critical magnetic coupling of the unmagnetized cloud: lowest eigenvalue kappa of
(L - kappa f^2) u = 0 on functions u = u(r,z) exp(i phi), where L = -Delta/2 + U + g f^2 - mu, L f = 0."""
import numpy as np, scipy.linalg as sl
from cloud import radial, hermite
from scipy.special import roots_laguerre, roots_hermite


class Scalar:
    def __init__(self, lam=1.0, cut=30, nr=None, nz=None):
        nr = nr or cut + 12
        nz = nz or 2 * cut + 20
        x, w = roots_laguerre(nr)
        self.r = np.sqrt(x / 2); wr = np.exp(np.log(np.maximum(w, 1e-300)) + x) / 4
        y, v = roots_hermite(nz)
        self.z = y / np.sqrt(2 * lam); wz = np.exp(np.log(np.maximum(v, 1e-300)) + y * y) / np.sqrt(2 * lam)
        self.w = 2 * np.pi * np.outer(wr, wz)
        self.lam, self.cut = lam, cut
        self.B, self.e = {}, {}
        for l in (0, 1, 2):
            fs, es = [], []
            Nk = int(cut / min(lam, 1)) + 1
            h = hermite(Nk, np.sqrt(lam) * self.z) * lam ** 0.25
            R = radial(l, cut // 2 + 1, self.r) / np.sqrt(2 * np.pi)
            for n in range(cut // 2 + 1):
                for k in range(0, Nk):
                    if 2 * n + l + lam * k <= cut:
                        fs.append(np.outer(R[n], h[k])); es.append(2 * n + l + 1 + lam * (k + .5))
            self.B[l] = np.array([(f * np.sqrt(self.w)).ravel() for f in fs]); self.e[l] = np.array(es)
            # parity in z of each function
            self.B[l, 'k'] = np.array([k for n in range(cut // 2 + 1) for k in range(0, Nk) if 2 * n + l + lam * k <= cut])

    def ground(self, G, norm):
        """ground state f of the scalar gas with coupling G (energy int G rho^2/2), returns c, mu, rho, energy per atom"""
        ev = self.B[0, 'k'] % 2 == 0
        B, e = self.B[0][ev], self.e[0][ev]
        from scipy.optimize import minimize
        P = 1 / np.sqrt(e)
        def fun(y):
            v = y * P; n = np.sqrt(v @ v); u = v * np.sqrt(norm) / n
            p = u @ B; rw = p * p                                     # rho * w
            w = self.w.ravel()
            E = (e * u * u).sum() + G / 2 * (rw ** 2 / w).sum()
            g = 2 * (e * u + G * (B @ (p * rw / w)))
            g = g - u * (u @ g) / norm
            return E / norm, g * P / n / np.sqrt(norm)
        y = np.zeros(len(e)); y[0] = 1; y += 1e-3 / (1 + np.arange(len(e))) ** 2
        s = minimize(fun, y, jac=True, method='L-BFGS-B', options=dict(ftol=1e-16, gtol=1e-11, maxiter=3000, maxcor=20))
        v = s.x * P; c = v * np.sqrt(norm) / np.linalg.norm(v)
        p = c @ B; w = self.w.ravel(); rho = p * p / w
        mu = ((e * c * c).sum() + G * (rho ** 2 * w).sum()) / norm
        return c, mu, rho, s.fun

    def kappa(self, G, norm, l=1, nev=1, odd=False):
        c, mu, rho, en = self.ground(G, norm)
        sel = self.B[l, 'k'] % 2 == (1 if odd else 0)
        B, e = self.B[l][sel], self.e[l][sel]
        F = (B * rho) @ B.T
        L = np.diag(e - mu) + G * F
        val = 1 / sl.eigvalsh(F, L, subset_by_index=[len(e) - nev, len(e) - 1])[::-1]
        w = self.w.ravel()
        r2 = np.repeat(self.r ** 2, len(self.z))
        up = norm / (2 * (r2 / 2 * rho ** 2 * w).sum())
        lo = np.sqrt(G * G + 1 / rho.max() ** 2) - G
        return dict(kappa=val if nev > 1 else val[0], mu=mu, rho0=rho.max(), upper=up, lower=lo, e=en, I=(rho ** 2 * w).sum())
