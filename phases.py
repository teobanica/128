"""The phase diagram in a spherical trap, spin 6, a/ad = 11/6. Variables: x = N ad/l and b/ad.
Lines where the energies of the flower and of the unmagnetized cloud are equal (inside the region of the mixture,
see mixture.py), where the vortex is born (threshold.py), and where the flower and the vortex have equal energies."""
import json, numpy as np
from scipy.optimize import brentq
from cloud import Cloud
from threshold import Scalar

s, a = 6, 11 / 6
rng = np.random.default_rng(3)
S = Scalar(cut=24)
S2 = Scalar(cut=40)
tf = lambda x, ae: 0.5 * (15 * x * ae) ** 0.4


def make(J, x):
    cut = int(14 + 1.8 * tf(x, a)); cut += cut % 2
    return Cloud(s=s, J=J, cut=cut, nr=30 + cut, nz=40 + 2 * cut, nk=70, nq=70, kmax=8.5 + cut / 8)


def flower(x, b, C):
    return C.minimize(C.seed({s: 1}, .05, rng), (a, b, 1, 0), x, maxiter=1500)


def vortex(x, b, C):
    return C.minimize(C.seed({0: 1, 1: .5, -1: -.5}, .1, rng), (a, b, 1, 0), x, maxiter=1500)


def scalar(x, b, S=S):
    return S.ground(4 * np.pi * (a - b), x)[3]


def onset(x):
    """b on the line between the unmagnetized state and the vortex"""
    Q = S2 if x > 25 else S
    return brentq(lambda b: Q.kappa(4 * np.pi * (a - b), x)['kappa'] - 4 * np.pi * (s + 1) / s * (1 - b), -8., .9999, xtol=1e-9)


if __name__ == '__main__':
    out = dict(first=[], second=[], third=[])
    C = {x: make(6, x) for x in (2.2,)}
    f = lambda x: flower(x, onset(x), make(6, x))[0] - scalar(x, onset(x))
    xt = brentq(f, 2.0, 2.5, xtol=1e-6); bt = onset(xt)
    print("flower, unmagnetized cloud and vortex with equal energies: x = %.4f  b/ad = %.4f" % (xt, bt), flush=True)
    out['triple'] = (xt, bt)
    for x in (.01, .02, .05, .1, .2, .3, .5, .7, 1, 1.3, 1.6, 1.9, 2.1, xt):
        D = make(6, x); b = .1 * x
        for _ in range(3):
            e = flower(x, b, D)[0]; b = brentq(lambda q: scalar(x, q) - e, -.5, .9, xtol=1e-9)
        out['first'].append((x, b)); print("flower/unmagnetized x %.3f b %.5f  b/x %.5f" % (x, b, b / x), flush=True)
    for x in (xt, 2.4, 2.7, 3, 3.5, 4, 5, 6, 8, 10, 14, 20, 30, 40, 60, 100, 150, 200, 300):
        b = onset(x); out['second'].append((x, b)); print("unmagnetized/vortex x %.3f b %.5f" % (x, b), flush=True)
    for x in (xt + 1e-4, 2.4, 2.6, 2.8, 3, 3.3, 3.6, 4, 4.5, 5, 5.5, 6, 6.5, 7):
        A, B = make(6, x), make(0, x)
        b = brentq(lambda q: flower(x, q, A)[0] - vortex(x, q, B)[0], -3, .2, xtol=1e-5)
        out['third'].append((x, b)); print("flower/vortex x %.3f b %.5f" % (x, b), flush=True)
    x0 = brentq(lambda x: flower(x, 0, make(6, x))[0] - vortex(x, 0, make(0, x))[0], 3, 4.5, xtol=1e-5)
    print("flower/vortex at b = 0: x = %.4f" % x0); out['zero'] = x0
    # the vortex above the threshold: continuous transition
    for b in (.3, .6, 11 / 12):
        xc = np.exp(brentq(lambda L: onset(np.exp(L)) - b, np.log(2.3), np.log(150)))
        G = 4 * np.pi * (a - b)
        for r in (1.02, 1.05, 1.1, 1.2, 1.5, 2):
            D = make(0, xc * r); q = vortex(xc * r, b, D); F = D.energy(q[1], (a, b, 1, 0), full=True)
            print("b %.3f xc %.4f  x/xc %.2f  E-E0 %.3e  (E-E0)/(x/xc-1)^2 %.4f  int M^2/int rho^2 %.4f  longitudinal %.1e"
                  % (b, xc, r, q[0] - scalar(xc * r, b, S2), (q[0] - scalar(xc * r, b, S2)) / (r - 1) ** 2, F['M2'] / F['I2'], F['L2'] / F['I2']), flush=True)
    json.dump(out, open('phases.json', 'w'))
