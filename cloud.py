"""Condensates of atoms of spin s with magnetic forces, in an axisymmetric harmonic trap.

Units: hbar = m = 1, transverse trap frequency 1, axial frequency lam.
psi_m(r,phi,z) = exp(i(J-m)phi) sum c_{m,n,k} R_{n,|J-m|}(r) h_k(z) / sqrt(2 pi).
Energy: kinetic + trap + 2 pi (a-b) int rho^2 + 2 pi b int |M|^2 + 2 pi ad int (3|Pi M|^2-|M|^2) - p s int M_z,
with M = <S psi,psi>/s, and Pi the projection on longitudinal fields.
"""
import numpy as np
from scipy.special import roots_laguerre, roots_hermite, jv, gammaln
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss


def radial(l, N, r):
    """functions R_{n,l}(r), n<N, normalized for r dr"""
    x = r * r
    P = np.zeros((N, len(r)))
    f = np.exp(-x / 2 + l * np.log(r) + 0.5 * (np.log(2.0) - gammaln(l + 1)))
    P[0] = f
    if N > 1:
        P[1] = f * (1 + l - x) / np.sqrt(l + 1)
    for n in range(1, N - 1):
        P[n + 1] = ((2 * n + 1 + l - x) * P[n] - np.sqrt(n * (n + l)) * P[n - 1]) / np.sqrt((n + 1) * (n + 1 + l))
    return P


def hermite(N, z):
    P = np.zeros((N, len(z)))
    P[0] = np.pi ** -0.25 * np.exp(-z * z / 2)
    if N > 1:
        P[1] = np.sqrt(2.0) * z * P[0]
    for k in range(1, N - 1):
        P[k + 1] = np.sqrt(2.0 / (k + 1)) * z * P[k] - np.sqrt(k / (k + 1)) * P[k - 1]
    return P


class Cloud:
    def __init__(self, s=6, J=0, lam=1.0, cut=20, nr=40, nz=56, nk=60, nq=60, kmax=9.0):
        self.s, self.J, self.lam, self.cut = s, J, lam, cut
        self.ms = np.arange(s, -s - 1, -1)
        x, w = roots_laguerre(nr)
        self.r = np.sqrt(x / 2)
        self.wr = np.exp(np.log(np.maximum(w, 1e-300)) + x) / 4        # int f r dr
        y, v = roots_hermite(nz)
        self.sl = np.sqrt(lam)
        self.z = y / np.sqrt(2) / self.sl
        self.wz = np.exp(np.log(np.maximum(v, 1e-300)) + y * y) / np.sqrt(2) / self.sl
        self.w = 2 * np.pi * np.outer(self.wr, self.wz)                # int d^3x
        # basis for each component, cut on the energy
        self.R, self.H, self.mask, self.e0 = [], [], [], []
        self.nn = [max(1, (cut - abs(J - m)) // 2 + 1) for m in self.ms]
        self.Nz = int(cut / max(lam, 1.0)) + 1 if lam > 1 else int(cut / lam) + 1
        self.hz = hermite(self.Nz, self.sl * self.z) * np.sqrt(self.sl)
        self.slices, pos = [], 0
        for m, N in zip(self.ms, self.nn):
            l = abs(J - m)
            self.R.append(radial(l, N, self.r) / np.sqrt(2 * np.pi))
            n = np.arange(N)[:, None]
            k = np.arange(self.Nz)[None, :]
            e = 2 * n + l + 1 + lam * (k + 0.5)
            self.e0.append(e)
            self.slices.append((pos, pos + N * self.Nz, N))
            pos += N * self.Nz
        self.dim = pos
        self.E0 = np.concatenate([e.ravel() for e in self.e0])
        # Fourier space
        t, u = leggauss(nk)
        self.k = kmax * (t + 1) / 2
        self.wk = kmax * u / 2
        t, u = leggauss(nq)
        self.q = kmax * max(1, np.sqrt(lam)) * (t + 1) / 2
        self.wq = kmax * max(1, np.sqrt(lam)) * u / 2
        self.J0 = jv(0, np.outer(self.k, self.r)) * self.wr
        self.J1 = jv(1, np.outer(self.k, self.r)) * self.wr
        self.Fz = np.exp(-1j * np.outer(self.z, self.q)) * self.wz[:, None]
        self.FzH = np.exp(1j * np.outer(self.q, self.z))
        self.j0 = jv(0, np.outer(self.r, self.k))
        self.j1 = jv(1, np.outer(self.r, self.k))
        self.K2 = self.k[:, None] ** 2 + self.q[None, :] ** 2
        self.WK = 2 * np.outer(self.wk * self.k, self.wq)               # q<0 by reality
        m = self.ms[1:]
        self.sp = np.sqrt(s * (s + 1) - m * (m + 1))                   # <m+1|S+|m>

    def fields(self, c):
        psi = np.empty((2 * self.s + 1, len(self.r), len(self.z)), complex)
        for i, (a, b, N) in enumerate(self.slices):
            psi[i] = self.R[i].T @ (c[a:b].reshape(N, self.Nz) @ self.hz)
        return psi

    def magnet(self, psi):
        rho = (abs(psi) ** 2).sum(0)
        Mp = np.einsum('i,ijk,ijk->jk', self.sp, psi[:-1].conj(), psi[1:]) / self.s
        Mz = np.einsum('i,ijk->jk', self.ms.astype(float), abs(psi) ** 2) / self.s
        return rho, Mp, Mz

    def longitudinal(self, Mr, Mz):
        """Pi M, for a field with components Mr, Mz independent of phi, and int |Pi M|^2"""
        A = self.J1 @ Mr @ self.Fz
        B = self.J0 @ Mz @ self.Fz
        D = -1j * self.k[:, None] * A + self.q[None, :] * B
        en = (self.WK * abs(D) ** 2 / self.K2).sum()
        G = D / self.K2 * self.WK / 2                                   # q>0 half, twice the real part
        Pr = 2 * np.real(1j * self.j1 @ (self.k[:, None] * G) @ self.FzH) / (2 * np.pi)
        Pz = 2 * np.real(self.j0 @ (self.q[None, :] * G) @ self.FzH) / (2 * np.pi)
        return Pr, Pz, en

    def energy(self, c, par, grad=True, full=False):
        """energy of the vector c (any norm: the norm is int |psi|^2)"""
        a, b, ad, p = par
        psi = self.fields(c)
        rho, Mp, Mz = self.magnet(psi)
        Mr = Mp.real
        Pr, Pz, lon = self.longitudinal(Mr, Mz)
        M2 = abs(Mp) ** 2 + Mz ** 2
        kin = (self.E0 * abs(c) ** 2).sum()
        e1 = 2 * np.pi * (a - b) * (self.w * rho ** 2).sum()
        e2 = 2 * np.pi * (b - ad) * (self.w * M2).sum()
        e3 = 6 * np.pi * ad * lon
        e4 = -p * self.s * (self.w * Mz).sum()
        E = kin + e1 + e2 + e3 + e4
        if full:
            return dict(E=E, kin=kin, contact=e1, spin=e2, lon=e3, zeeman=e4, rho=rho, Mp=Mp, Mz=Mz, psi=psi,
                        I2=(self.w * rho ** 2).sum(), M2=(self.w * M2).sum(), L2=lon)
        if not grad:
            return E
        Vp = 4 * np.pi * (b - ad) * Mp + 12 * np.pi * ad * Pr           # field conjugate to (Mr,Mphi)
        Vz = 4 * np.pi * (b - ad) * Mz + 12 * np.pi * ad * Pz - p * self.s
        h = 4 * np.pi * (a - b) * rho * psi + self.ms[:, None, None] / self.s * Vz * psi
        # (V_r S_r + V_phi S_phi) = (conj(V+) S+ + V+ S-)/2
        h[:-1] += 0.5 / self.s * self.sp[:, None, None] * Vp.conj() * psi[1:]
        h[1:] += 0.5 / self.s * self.sp[:, None, None] * Vp * psi[:-1]
        g = self.E0 * c
        hw = h * self.w
        for i, (x, y, N) in enumerate(self.slices):
            g[x:y] += (self.R[i] @ hw[i] @ self.hz.T).ravel()
        return E, 2 * g

    def minimize(self, c, par, norm, tol=1e-9, maxiter=1500, shift=None, verbose=False):
        """minimal energy per atom for `norm` atoms, starting from c"""
        shift = shift or 1.0
        P = 1 / np.sqrt(self.E0 + shift)
        d = self.dim

        def fun(y):
            v = (y[:d] + 1j * y[d:]) * P
            n = np.sqrt((abs(v) ** 2).sum())
            u = v * np.sqrt(norm) / n
            E, g = self.energy(u, par)
            g = g - u * np.real(np.vdot(u, g)) / norm
            g = g * np.sqrt(norm) / n * P / norm
            return E / norm, np.concatenate([g.real, g.imag])
        c = c / np.linalg.norm(c)
        y = c / P
        y = y / np.linalg.norm(y)
        sol = minimize(fun, np.concatenate([y.real, y.imag]), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=maxiter, maxfun=2 * maxiter, maxcor=20, ftol=1e-15, gtol=tol, maxls=40))
        v = (sol.x[:d] + 1j * sol.x[d:]) * P
        v = v * np.sqrt(norm) / np.linalg.norm(v)
        if verbose:
            print(sol.message, sol.nit, sol.fun)
        return sol.fun, v, sol.nit

    def index(self, m, n=0, k=0):
        i = self.s - m
        return self.slices[i][0] + n * self.Nz + k

    def seed(self, comps, noise=0.02, rng=None):
        rng = rng or np.random.default_rng(1)
        c = noise * (rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)) / self.E0 ** 2
        for m, v in comps.items():
            c[self.index(m)] += v
        return c

    def convert(self, other, c):
        """coefficients of c (for the object other) in this basis"""
        d = np.zeros(self.dim, complex)
        for (a, b, N), (x, y, M) in zip(self.slices, other.slices):
            A = np.zeros((N, self.Nz), complex)
            B = c[x:y].reshape(M, other.Nz)
            n, k = min(N, M), min(self.Nz, other.Nz)
            A[:n, :k] = B[:n, :k]
            d[a:b] = A.ravel()
        return d
