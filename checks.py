"""3-dimensional minimization without symmetry (space.py) from random states, against the states with symmetry."""
import sys, numpy as np
from space import Space
from cloud import Cloud
from shape import state, SX, SZ
from threshold import Scalar

a = 11 / 6; rng = np.random.default_rng(12)


def seeded(S, z, eps=.4):
    """the internal state z in the lowest trap state, with a loop of magnetization (z,0,-x)"""
    c = np.zeros((13, *S.n), complex); c[:, 0, 0, 0] = z
    c[:, 0, 0, 1] += eps * (SX @ z) / np.linalg.norm(SX @ z); c[:, 1, 0, 0] -= eps * (SZ @ z) / np.linalg.norm(SZ @ z)
    return c


if __name__ == '__main__':
    print("spherical trap: x = N ad/l, b/ad; lowest energies per atom with J = 6 and J = 0; then 3 random starts and one start with a loop, in 3D")
    for b, x, cut in ((0, 1., 10), (0, 3.5, 12), (0, 4., 12), (.3, 2.7, 12), (.3, 3.3, 12), (.6, 5., 12), (.6, 6.5, 12), (.3, 10., 14),
                      (-.3, 10., 14), (0, 20., 16), (.6, 20., 16), (11 / 12, 30., 16), (11 / 12, 45., 18), (-.3, 40., 18)):
        S = Space(cut=cut, nk=22, kmax=8.5)
        C6, C0 = (Cloud(s=6, J=J, cut=cut, nr=44, nz=70, nk=70, nq=70, kmax=10) for J in (6, 0))
        e6 = C6.minimize(C6.seed({6: 1}, .05, rng), (a, b, 1, 0), x, maxiter=2000)[0]
        e0 = C0.minimize(C0.seed({0: 1, 1: .5, -1: -.5}, .1, rng), (a, b, 1, 0), x, maxiter=2000)[0]
        res = []
        for i in range(4):
            c0 = S.random(rng) if i < 3 else seeded(S, state(np.pi / 4)[0]) + .01 * S.random(rng)
            r = S.minimize(c0, (a, b, 1., 0.), x, maxiter=500); F = S.energy(r[1], (a, b, 1., 0.), full=True)
            res.append((r[0], F['M2'] / F['I2'], np.linalg.norm(F['S']) / x))
        print("b %.3f x %5.1f  J=6 %.5f  J=0 %.5f  3D:" % (b, x, e6, e0), '; '.join("%.5f M2 %.3f spin %.3f" % r for r in res), flush=True)
    print("trap with axial frequency 1/2, b/ad = 0.8: starts from the states of shape.py; K/K1 is the ratio to the threshold of the curl around z")
    lam, b = .5, .8
    P = Scalar(lam=lam, cut=26); S = Space(cut=12, om=(1, 1, lam), nk=22, kmax=8)
    for x in (12., 12.5, 13., 13.5, 14., 17.):
        k = P.kappa(4 * np.pi * (a - b), x); best = None
        for t in (.79, .867, .95):
            r = S.minimize(seeded(S, state(t)[0]) + .01 * S.random(rng), (a, b, 1., 0.), x, maxiter=300)
            if best is None or r[0] < best[0]: best = r
        F = S.energy(best[1], (a, b, 1., 0.), full=True)
        print("x %.1f  K/K1 %.3f  E-E0 %.2e  M2 along x,y,z: %s" % (x, 4 * np.pi * 7 / 6 * (1 - b) / k['kappa'], best[0] - k['e'],
              ' '.join('%.4f' % ((S.W * q * q).sum() / F['I2']) for q in F['M'])), flush=True)
