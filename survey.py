"""Search for other ground states, in 3 dimensions and without symmetry: for each point (x, b/ad) the lowest energy
from 11 starts of different kinds, against the 4 known states."""
import sys, numpy as np
from space import Space
from cloud import Cloud
from threshold import Scalar
from shape import state as inner, SX, SZ

a = 11 / 6; part = int(sys.argv[1]); rng = np.random.default_rng(20 + part)
points = [(x, b) for x in (1., 2., 3., 4., 6., 10., 20.) for b in (-.5, -.1, 0., .1, .2, .3, .5, .7, .9)][part::2]


def starts(S):
    z = lambda v: _put(S, v)
    e = np.eye(13)
    yield 'random', S.random(rng); yield 'random', S.random(rng)
    yield 'mixture', z(np.cos(.3) * e[0] + np.sin(.3) * e[12]) + .02 * S.random(rng)
    yield 'mixture', z(np.cos(.6) * e[0] + np.sin(.6) * e[12]) + .02 * S.random(rng)
    yield 'polarized', z(e[0]) + .05 * S.random(rng)
    for t in (.785, .95, 1.4):
        v = inner(t)[0]; c = z(v)
        c[:, 0, 0, 1] += .4 * (SX @ v) / np.linalg.norm(SX @ v); c[:, 1, 0, 0] -= .4 * (SZ @ v) / np.linalg.norm(SZ @ v)
        yield 'loop', c + .02 * S.random(rng)
    v = np.cos(.4) * e[0] + np.sin(.4) * e[12]; c = z(v)
    c[:, 0, 0, 1] += .3 * (SX @ v) / np.linalg.norm(SX @ v); c[:, 1, 0, 0] -= .3 * (SZ @ v) / np.linalg.norm(SZ @ v)
    yield 'mixture with loop', c + .02 * S.random(rng)
    v = rng.standard_normal(13) + 1j * rng.standard_normal(13); yield 'inner', z(v / np.linalg.norm(v)) + .1 * S.random(rng)
    v = .7 * e[3] + .7 * e[9]; yield 'inner', z(v) + .1 * S.random(rng)


def _put(S, v):
    c = np.zeros((13, *S.n), complex); c[:, 0, 0, 0] = v
    return c


if __name__ == '__main__':
    for x, b in points:
        cut = 10 if x < 5 else (12 if x < 15 else 14)
        S = Space(cut=cut, nk=20, kmax=8 if x < 15 else 8.5)
        C6, C0 = (Cloud(s=6, J=J, cut=cut, nr=44, nz=70, nk=70, nq=70, kmax=10) for J in (6, 0))
        P = Scalar(cut=cut)
        known = dict(flower=C6.minimize(C6.seed({6: 1}, .05, rng), (a, b, 1, 0), x, maxiter=2000)[0],
                     vortex=C0.minimize(C0.seed({0: 1, 1: .5, -1: -.5}, .1, rng), (a, b, 1, 0), x, maxiter=2000)[0],
                     none=P.ground(4 * np.pi * (a - b), x)[3])
        if 0 < b < .17 and x < 3.72:                              # the region of the mixture, see mixture.py
            c = _put(S, np.cos(.5) * np.eye(13)[0] + np.sin(.5) * np.eye(13)[12]) + .003 * S.random(rng)
            known['mixture'] = S.minimize(c, (a, b, 1., 0.), x, maxiter=2500, tol=1e-9)[0]
        res = []
        for name, c in starts(S):
            r = S.minimize(c, (a, b, 1., 0.), x, maxiter=700, tol=1e-8); F = S.energy(r[1], (a, b, 1., 0.), full=True)
            res.append((r[0], name, np.linalg.norm(F['S']) / x, F['M2'] / F['I2'], F['L2'] / F['I2']))
        res.sort(); k = min(known, key=known.get)
        print("x %4.1f b %+.1f  known: %s %.6f   3D: %.6f from '%s' (spin %.3f M2 %.3f long %.4f)  difference %+.1e%s"
              % (x, b, k, known[k], *res[0], res[0][0] - known[k], '   <-- lower' if res[0][0] < known[k] - 1e-5 else ''), flush=True)
