"""Growth of the vortex from the state |0> in a magnetic field along the axis, for europium in the trap 110, 110, 130 Hz,
b = 55 a0. The linear equation i d/dt delta = E''(f|0>) delta / 2 - mu delta is written as a real matrix, on the components
m = 1 and m = -1 with total angular momentum 0 and even in z, by differences of the gradient of the energy in cloud.py."""
import sys, numpy as np
from cloud import Cloud
from europium import u, a, lam

nT = 6.759; b = 55 / 60; unit = 1e3 / (2 * np.pi * 110)            # field for p = 1, and time in ms


def rates(N, cut, fields):
    C = Cloud(s=6, J=0, lam=lam, cut=cut, nr=cut + 30, nz=2 * cut + 40, nk=80, nq=80, kmax=12)
    r = C.minimize(C.seed({0: 1}, 0., None), (a - b, 0., 0., 0.), N * u, maxiter=4000, tol=1e-11); c = r[1]
    g0 = C.energy(c, (a, b, 1., 0.))[1] / 2; mu = np.real(np.vdot(c, g0)) / (N * u)
    idx = [C.index(m, n, k) for m in (1, -1) for n in range(cut // 2 + 1) for k in range(0, C.Nz, 2) if 2 * n + 1 + lam * k <= cut and n < C.nn[6 - m]]
    d = len(idx); h = 1e-4; out = []
    def matrix(p):
        A = np.zeros((2 * d, 2 * d))
        for j in range(2 * d):
            v = np.zeros(C.dim, complex); v[idx[j % d]] = 1 if j < d else 1j
            y = (C.energy(c + h * v, (a, b, 1., p))[1] - C.energy(c - h * v, (a, b, 1., p))[1])[idx] / 4 / h - mu * v[idx]
            y = -1j * y; A[:, j] = np.concatenate([y.real, y.imag])
        return A
    A0, A1 = matrix(0.), matrix(1.)                                 # linear in p
    for B in fields:
        p = B / nT; w, V = np.linalg.eig(A0 + p * (A1 - A0)); i = np.argmax(w.real)
        z = V[:d * 2, i]; z = z.real if abs(z.real).max() > 1e-8 else z.imag; x = np.zeros(C.dim, complex); x[idx] = z[:d] + 1j * z[d:]
        M = [C.energy(c + s * h * x, (a, b, 1., 0.), full=True)['Mp'] for s in (1, -1)]; M = (M[0] - M[1]) / 2 / h
        share = (C.w * M.imag ** 2).sum() / (C.w * abs(M) ** 2).sum()
        out.append((B, w[i].real, unit / w[i].real if w[i].real > 1e-3 else np.inf, share))
    return out


if __name__ == '__main__':
    for cut in (20, 26):
        for N in (5000, 15000, 50000):
            for B, g, t, s in rates(N, cut, (0., 1., 2.6, 4.)):
                print("cut %d  N %6d  field %.1f nT   " % (cut, N, B) + ("growth time %.2f ms, circulating part of the magnetization %.4f" % (t, s) if g > 1e-3 else "no growth"), flush=True)
