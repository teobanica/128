"""Exact constants of the paper.
1) t_s, the slope at the origin of the line between magnetized and unmagnetized small clouds.
2) Lambda, the lowest number in -div((1-|x|^2) grad u) = Lambda (1-|x|^2)^2 u, for u = x h(|x|^2) in the ball,
   and the same number for the disc. Exact rational enclosures: a Rayleigh quotient from above, and from below
   a polynomial h > 0 with T h >= Lambda' (1-s)^2 h on [0,1], checked with Sturm sequences.
"""
from fractions import Fraction as Fr
import numpy as np, sympy as sp
from scipy.optimize import linprog
import scipy.linalg as sl
from mpmath import mp, nsum, fac2, factorial, inf, mpf, sqrt, pi

mp.dps = 25
S = nsum(lambda n: fac2(2 * n + 3) / (mpf(2) ** n * factorial(n) * mpf(4) ** (n + 1) * (2 * n + 5) * (2 * n + 2)), [0, inf])
print("series", S, " closed form", (8 * sqrt(3) - 4 * pi - 1) / 3)
for s in (1, 2, 3, 4, 6, 8, 10 ** 9):
    print("t_s for s = %d:" % s, 2 * sqrt(2) / (15 * sqrt(pi)) * (8 * sqrt(3) - 4 * pi - 1) * (4 * s + 3) / s)

s = sp.symbols('s')


def T(h, d):
    """-div((1-r^2) grad(x h)) = x T h, in dimension d, with s = r^2"""
    return sp.expand(-(1 - s) * (4 * s * sp.diff(h, s, 2) + (2 * d + 4) * sp.diff(h, s)) + 2 * h + 4 * s * sp.diff(h, s))


def quotient(h, d):
    """Rayleigh quotient of x h: int s^(d/2) T(h) h ds / int s^(d/2) (1-s)^2 h^2 ds"""
    def integral(p):
        return sum(c * sp.Rational(1, 1) / (k[0] + sp.Rational(d, 2) + 1) for k, c in sp.Poly(sp.expand(p), s).terms())
    return integral(T(h, d) * h) / integral((1 - s) ** 2 * h * h)


def upper(d, n):
    """best polynomial of degree < n, rounded to rational coefficients"""
    A = np.zeros((n, n)); B = np.zeros((n, n))
    for i in range(n):
        Ti = sp.Poly(T(s ** i, d), s)
        for j in range(n):
            A[i, j] = sum(float(c) / (k[0] + j + d / 2 + 1) for k, c in Ti.terms())
            B[i, j] = 1 / (i + j + d / 2 + 1) - 2 / (i + j + d / 2 + 2) + 1 / (i + j + d / 2 + 3)
    w, v = sl.eigh((A + A.T) / 2, B)
    v = v[:, 0] / v[0, 0]
    h = sum(sp.Rational(Fr(float(c)).limit_denominator(10 ** 7)) * s ** i for i, c in enumerate(v))
    return h, quotient(h, d)


def lower(d, n, L):
    """a rational polynomial h, h(0) = 1, with h > 0 and T h - L (1-s)^2 h > 0 on [0,1], or None"""
    g = np.concatenate([np.linspace(0, 1, 400), 1 - np.logspace(-6, -2, 60)])
    basis = [sp.lambdify(s, sp.expand(T(s ** i, d) - L * (1 - s) ** 2 * s ** i), 'numpy') for i in range(n)]
    M = np.array([np.ones_like(g) * b(g) for b in basis]).T
    # maximize the margin e in M c >= e
    r = linprog(np.r_[np.zeros(n - 1), -1], A_ub=np.c_[-M[:, 1:], np.ones(len(g))], b_ub=M[:, 0],
                bounds=[(None, None)] * (n - 1) + [(None, 1)], method='highs')
    if r.x is None or r.x[-1] <= 0:
        return None
    h = 1 + sum(sp.Rational(Fr(float(c)).limit_denominator(10 ** 7)) * s ** (i + 1) for i, c in enumerate(r.x[:-1]))
    q = sp.Poly(sp.expand(T(h, d) - L * (1 - s) ** 2 * h), s)
    p = sp.Poly(h, s)
    ok = p.count_roots(0, 1) == 0 and q.count_roots(0, 1) == 0 and q.eval(0) > 0
    return h if ok else None


for d, n, lo in ((3, 7, sp.Rational(12883, 1000)), (2, 7, sp.Rational(9868, 1000))):
    h, q = upper(d, n)
    print("dimension", d, " upper bound", sp.N(q, 12))
    print("   trial x:", quotient(sp.Integer(1), d), "  two terms:", sp.N(upper(d, 2)[1], 10))
    k = lower(d, n, lo)
    print("   lower bound", lo, "proved" if k is not None else "failed")
    if k is not None:
        print("   h =", k)
