"""The mixtures of spins up and down in small clouds: spherical trap, spin 6, a/ad = 11/6, b/ad small and positive.
Minimization in 3 dimensions (space.py) from cos t |6> + sin t |-6>. Lines of the phase diagram around this state."""
import json, numpy as np
from space import Space
from cloud import Cloud
from threshold import Scalar

a = 11 / 6; rng = np.random.default_rng(2)
S = Space(cut=10, nk=20, kmax=8)
C0 = Cloud(s=6, J=0, cut=10, nr=44, nz=70, nk=70, nq=70, kmax=10)
P = Scalar(cut=10)


def mix(t):
    c = np.zeros((13, *S.n), complex); c[0, 0, 0, 0] = np.cos(t); c[12, 0, 0, 0] = np.sin(t)
    return c


def state(x, b, t=.4, start=None):
    """energy, spin per atom, int |M|^2/int rho^2 and coefficients of the lowest state reached from the mixture"""
    c = mix(t) + .003 * S.random(rng) if start is None else start
    r = S.minimize(c, (a, b, 1., 0.), x, maxiter=4000, tol=1e-11)
    F = S.energy(r[1], (a, b, 1., 0.), full=True)
    return r[0], np.linalg.norm(F['S']) / x, F['M2'] / F['I2'], r[1]


def none(x, b): return P.ground(4 * np.pi * (a - b), x)[3]
def vortex(x, b): return C0.minimize(C0.seed({0: 1, 1: .5, -1: -.5}, .1, rng), (a, b, 1, 0), x, maxiter=2000)[0]


def end(x, l, u, top):
    """The end of the mixture where M2 = int |M|^2/int rho^2 goes to 1 (top False) or to 0 (top True): b as a function
    of M2, extrapolated from 4 points close to this end, inside the estimated interval (l, u). 2 rounds."""
    for f in 2 * ((.08, .17, .27, .4),):
        q, start = [], None
        for t in f:
            b = u - t * (u - l) if top else l + t * (u - l)
            r = state(x, b, t=.65 if top else .15, start=start); q.append((r[2], b))
        q = [p for p in q if .02 < p[0] < .98]
        if len(q) < 3 or np.ptp([p[0] for p in q]) < .02:
            raise ValueError("no mixture close to the end, x = %g: %s" % (x, q))
        z = np.polyval(np.polyfit(*np.array(q).T, 2), 0. if top else 1.)
        if top: u = z
        else: l = z
    return z


if __name__ == '__main__':
    out = dict(lower=[], upper=[], vortex=[], sample=[])
    guess = {.05: (.00637, .00666), .1: (.01178, .01281), .25: (.0238, .029), .5: (.0357, .0512), .75: (.0417, .0698), 1.: (.0443, .0862), 1.5: (.0434, .1149),
             2.: (.0376, .1405), 2.35: (.0316, .1585), 2.7: (.0245, .17), 3.: (.0175, .18), 3.3: (.0098, .19), 3.6: (.0016, .2)}
    for x, (l, u) in guess.items():
        l = end(x, l, u, False); out['lower'].append((x, l)); line = "x %.2f  flower ends at b = %.5f (b/x %.4f)" % (x, l, l / x)
        if x < 2.6:                                               # above this size the vortex comes first
            u = end(x, l, u, True); out['upper'].append((x, u))
            line += "   magnetization vanishes at b = %.5f (b/x %.4f)   distance/x^2 %.4f" % (u, u / x, (u - l) / x ** 2)
        print(line, flush=True)
    # first order line with the vortex
    from scipy.optimize import brentq
    for x in (2.35, 2.5, 2.7, 3., 3.3, 3.6):
        f = lambda b: state(x, b, t=.5)[0] - vortex(x, b)
        lo, hi = {2.35: (.12, .165), 2.5: (.10, .15), 2.7: (.08, .13), 3.: (.05, .11), 3.3: (.02, .075), 3.6: (-.005, .04)}[x]
        try:
            b = brentq(f, lo, hi, xtol=1e-4); r = state(x, b, t=.5)
            out['vortex'].append((x, b)); print("mixture/vortex x %.2f b %.4f  spin there %.3f" % (x, b, r[1]), flush=True)
        except ValueError:
            print("mixture/vortex x %.2f: values" % x, f(lo), f(hi), flush=True)
    for b in np.arange(.03, .15, .01):
        r = state(2., b, t=.3 + 3 * (b - .03)); out['sample'].append((b, r[1], r[2], r[0] - none(2., b)))
        print("x 2, b %.3f: spin %.3f  M2 %.4f  E-E0 %.2e" % (b, r[1], r[2], r[0] - none(2., b)), flush=True)
    json.dump(out, open('mixture.json', 'w'))
