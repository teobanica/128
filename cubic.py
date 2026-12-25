"""The third order in small clouds, in a spherical trap with l = 1: which mixtures cos t |s> + sin t |-s> win when
b/ad = t_s X + tau X^2, with X = N ad.  The energy per atom is, up to a constant, X^3 ((C2 + sigma tau) q^2 + C4 q^4),
where q is the polarization cos 2t and sigma = 1/sqrt(2 pi).  Everything is computed on the coefficients of
space.py, with the quartic functionals F and G and with the first correction w of the state.
Also: C4 from the formula in the paper, by quadrature on the Laguerre series of the function d."""
import numpy as np
from space import Space
from scipy.special import eval_genlaguerre, erf
from scipy.integrate import quad

sigma = 1 / np.sqrt(2 * np.pi)
ts = lambda s: 2 * np.sqrt(2) / (15 * np.sqrt(np.pi)) * (8 * np.sqrt(3) - 4 * np.pi - 1) * (4 * s + 3) / s


def cubic(s, A, cut, qs):
    S = Space(s=s, cut=cut, nk=16 + cut, kmax=7 + cut / 5)
    F = lambda c: S.energy(c, (A, 0., 1., 0.), full=True)['E'] - (S.E0 * abs(c) ** 2).sum()
    def G(c):                                                     # 2 pi int |M|^2 - rho^2
        f = S.energy(c, (A, 0., 1., 0.), full=True); return 2 * np.pi * (f['M2'] - f['I2'])
    out = []
    for q in qs:
        t = np.arccos(q) / 2
        e = np.zeros((2 * s + 1, *S.n), complex); e[0, 0, 0, 0] = np.cos(t); e[-1, 0, 0, 0] = np.sin(t)
        g = (S.energy(e, (A, 0., 1., 0.))[1] - 2 * S.E0 * e) / 2   # derivative of F at e
        R = np.zeros_like(S.E0); ok = S.E0 > 1.6; R[ok] = 1 / (S.E0[ok] - 1.5)
        w = -g * R * S.mask
        # F(e + h w) is a polynomial of degree 4 in h
        h = np.array([-2, -1, 0, 1, 2.]); p = np.polyfit(h, [F(e + x * w) for x in h], 4)[::-1]
        r = np.polyfit(h, [G(e + x * w) for x in h], 4)[::-1]
        n2 = (abs(w) ** 2).sum()
        # order 2: <w,(H-3/2)w> + F'(e)w = F'(e)w/2, plus t_s G(e); order 3
        out.append((p[1] / 2 + ts(s) * r[0], p[2] - 2 * p[0] * n2 + ts(s) * r[1]))
    return np.array(out)


def quartic(s, A, n=40):
    """C4 = 4 pi int d^2 (8A/5 rho0 + (16+12K)/35 D0)"""
    K = (3 * s - 1) / (2 * s * s)
    r0 = lambda r: np.pi ** -1.5 * np.exp(-r * r)
    D0 = lambda r: r0(r) - 3 * (np.sqrt(np.pi) / 4 * erf(r) - r / 2 * np.exp(-r * r)) * np.pi ** -1.5 / r ** 3
    d = lambda r: sigma * r * r * np.sqrt(r0(r)) * sum(2 / (2. ** k * (2 * k + 2) * (2 * k + 5)) * eval_genlaguerre(k, 2.5, r * r) for k in range(n))
    return 16 * np.pi ** 2 * quad(lambda r: r * r * d(r) ** 2 * (8 * A / 5 * r0(r) + (16 + 12 * K) / 35 * D0(r)), 1e-3, 9, limit=300, epsabs=1e-13)[0]


if __name__ == '__main__':
    qs = np.array([0, .3, .5, .7, .9, 1.])
    for s, A in ((6, 11 / 6), (2, 1.2), (3, 1.05)):
        for cut in (8, 14, 20):
            y = cubic(s, A, cut, qs)
            c, res = np.polynomial.polynomial.polyfit(qs ** 2, y[:, 1], 2, full=True)
            print("s %d a/ad %.4f cut %d  order 2, spread over q: %.1e   C2 %.7f  C4 %.7f  fit error %.1e" % (s, A, cut, np.ptp(y[:, 0]), c[1], c[2], abs(np.polynomial.polynomial.polyval(qs ** 2, c) - y[:, 1]).max()), flush=True)
        print("     C4 from the formula %.7f    flower ends at tau %.5f, magnetization ends at tau %.5f" % (quartic(s, A), -(c[1] + 2 * c[2]) / sigma, -c[1] / sigma), flush=True)
