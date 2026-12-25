"""The states with total angular momentum 0 (Section 5). Tests of the inequality
  E - E0 >= (kappa1-kappa) int f^2 Y + g/2 int (rho-f^2-kappa Y/g)^2 + kappa (d-kappa/2g) int Y^2 ,
where Y is the density of the atoms outside |0>, on random states; and the norm of Y in the ground state against the bound
|Y| <= (kappa-kappa1) |f^2| / (kappa (d-kappa/2g)), when kappa grows at fixed N and g."""
import numpy as np
from cloud import Cloud
from threshold import Scalar

rng = np.random.default_rng(8)


def test(s, lam, a, b, x, cut=20, n=400):
    C = Cloud(s=s, J=0, lam=lam, cut=cut, nr=44, nz=64, nk=70, nq=70, kmax=10); P = Scalar(lam=lam, cut=cut)
    g, kap = 4 * np.pi * (a - b), 4 * np.pi * (s + 1) / s * (1 - b); d = .5 + .5 / s / (s + 1)
    k1 = P.kappa(g, x)['kappa']; _, mu, f2, e0 = P.ground(g, x); f2 = f2.reshape(P.w.shape)
    # the density of the unmagnetized cloud on the grid of C
    u = C.minimize(C.seed({0: 1}, 0., rng), (a - b, 0., 0., 0.), x, maxiter=2000); f2 = C.energy(u[1], (a, b, 1, 0), full=True)['rho']; E0 = x * u[0]
    worst = 1e9
    for _ in range(n):
        c = rng.standard_normal(C.dim) + 1j * rng.standard_normal(C.dim); c = c / C.E0 ** rng.uniform(1, 4)
        c = u[1] / np.linalg.norm(u[1]) + 10 ** rng.uniform(-2, 1) * c / np.linalg.norm(c); c *= np.sqrt(x) / np.linalg.norm(c)
        F = C.energy(c, (a, b, 1., 0.), full=True); Y = F['rho'] - abs(F['psi'][s]) ** 2; I = lambda q: (C.w * q).sum()
        low = (k1 - kap) * I(f2 * Y) + g / 2 * I((F['rho'] - f2 - kap / g * Y) ** 2) + kap * (d - kap / 2 / g) * I(Y * Y)
        worst = min(worst, (F['E'] - E0 - low) / max(I(Y), 1e-12))
    return k1, kap, g, worst


if __name__ == '__main__':
    for s, lam, a, b, x in ((6, 1., 11 / 6, .6, 4.), (6, 1., 11 / 6, .6, 9.), (6, 13 / 11, 11 / 6, 0., 3.), (1, .7, 1.4, .3, 6.), (2, 1.5, 1.2, .5, 3.)):
        print("s %d lam %.2f a %.3f b %.2f x %.1f   kappa1 %.4f kappa %.4f g %.4f   smallest (E - E0 - bound)/int Y: %.4f" % ((s, lam, a, b, x) + test(s, lam, a, b, x)), flush=True)
    s, x, c = 6, 6., 1.3                                          # fixed N and a-b = c, b varies
    P = Scalar(cut=24); C = Cloud(s=6, J=0, cut=20, nr=50, nz=74, nk=70, nq=70, kmax=10); g = 4 * np.pi * c; d = .5 + .5 / 42
    k1 = P.kappa(g, x)['kappa']; e0 = P.ground(g, x)[3]
    print("fixed x = %g and a-b = %g: kappa1 %.5f, kappa1/g %.4f" % (x, c, k1, k1 / g))
    for r in (.9, .99, 1.01, 1.03, 1.1, 1.2):
        b = 1 - r * k1 * s / (s + 1) / 4 / np.pi; par = (c + b, b, 1., 0.); kap = r * k1
        q = min((C.minimize(C.seed({0: 1, 1: .4, -1: -.4, 2: .1, 3: .1j}, .2, rng), par, x, maxiter=3000) for _ in range(3)), key=lambda q: q[0])
        F = C.energy(q[1], par, full=True); Y = F['rho'] - abs(F['psi'][6]) ** 2; n = lambda y: np.sqrt((C.w * y * y).sum())
        f2 = n(P.ground(g, x)[2].reshape(P.w.shape)) if C.w.shape == P.w.shape else np.sqrt(P.kappa(g, x)['I'])
        print("kappa/kappa1 %.2f   E-E0 %.3e   |Y| %.4f   bound %.4f" % (r, q[0] - e0, n(Y), max(0, r - 1) * k1 * f2 / (kap * (d - kap / 2 / g))), flush=True)
