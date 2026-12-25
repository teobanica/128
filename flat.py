"""Europium with b = 0 in the trap 110, 110, 130 Hz: the magnet with nearly parallel spins lies in the plane of the
2 weak directions. Its energy (3 dimensions, space.py) against the vortex, and the number of atoms where they cross."""
import numpy as np
from scipy.optimize import brentq
from europium import lam, u, a, Cloud
from space import Space
rng = np.random.default_rng(3)
S = Space(cut=12, om=(1, 1, lam), nk=22, kmax=8.5)
C0 = Cloud(s=6, J=0, lam=lam, cut=12, nr=44, nz=70, nk=70, nq=70, kmax=10)
from shape import SX
w, v = np.linalg.eigh(SX); top = v[:, -1]                              # spin 6 along x


def flat(x):
    c = np.zeros((13, *S.n), complex); c[:, 0, 0, 0] = top
    r = S.minimize(c + .01 * S.random(rng), (a, 0., 1., 0.), x, maxiter=1500, tol=1e-9)
    F = S.energy(r[1], (a, 0., 1., 0.), full=True)
    return r[0], np.array(F['S']) / x


def vortex(x): return C0.minimize(C0.seed({0: 1, 1: .5, -1: -.5}, .1, rng), (a, 0, 1, 0), x, maxiter=2000)[0]


for x in (2., 3., 3.8, 4., 4.2):
    e, sv = flat(x); print("x %.2f N %.0f  flat %.6f  vortex %.6f  spin %s" % (x, x / u, e, vortex(x), np.round(sv, 3)), flush=True)
x = brentq(lambda x: flat(x)[0] - vortex(x), 3.6, 4.4, xtol=1e-3); print("crossing x %.3f, N = %.0f" % (x, x / u))
