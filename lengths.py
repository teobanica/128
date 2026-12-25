"""All the 7 scattering lengths a_0,a_2,...,a_12 of 2 atoms of spin 6. Contact energy density 2 pi rho^2 A(z), where
A(z) = sum_J a_J |P_J(z x z)|^2 for a unit vector z. For the birth of the vortex from |0> only 2 combinations count:
A(cos t |0> + sin t S_y|0>/|..|) = A0 + B0 |M|^2 + O(t^4), so a-b is replaced by A0 and b by B0."""
import numpy as np, sympy as sp
from sympy.physics.quantum.cg import CG

s = 6; Js = range(0, 2 * s + 1, 2)
cg = lambda m, k, J: CG(s, m, s, k, J, m + k).doit()
p = [cg(0, 0, J) ** 2 for J in Js]; lam = [sp.Rational(J * (J + 1), 2) - s * (s + 1) for J in Js]
w = [2 * l * q / (s + 1) ** 2 for l, q in zip(lam, p)]
T = {J: np.array([[float(cg(m, k, J)) if abs(m + k) <= J else 0. for k in range(s, -s - 1, -1)] for m in range(s, -s - 1, -1)]) for J in Js}


def A(z, a):
    """sum over J and over the total projection"""
    n = 2 * s + 1; zz = np.outer(z, z); out = 0
    for J, x in zip(Js, a):
        Q = np.fliplr(T[J] * zz); out += x * sum(abs(np.trace(Q, k)) ** 2 for k in range(-n + 1, n))
    return out


if __name__ == '__main__':
    print("J      ", *["%8d" % J for J in Js]); print("A0     ", *["%8.4f" % q for q in p]); print("B0     ", *["%8.4f" % q for q in w])
    print("sums", sum(p), sum(w), "  for a_J = a-b+b lam_J/36:", sp.simplify(sum(l * q for l, q in zip(lam, p)) / 36), sum(l * q for l, q in zip(lam, w)) / 36)
    rng = np.random.default_rng(1); ms = np.arange(s, -s - 1, -1.); P = np.diag(np.sqrt(s * (s + 1) - ms[1:] * (ms[1:] + 1)), 1)
    Sx, Sy, Sz = (P + P.T) / 2, (P - P.T) / 2j, np.diag(ms); e = np.zeros(13, complex); e[6] = 1; c = Sy @ e; c /= np.linalg.norm(c)
    for _ in range(3):
        a = rng.uniform(-50, 150, 7); t = 1e-3; z = np.cos(t) * e + np.sin(t) * c
        M2 = sum(np.vdot(z, S @ z).real ** 2 for S in (Sx, Sy, Sz)) / 36
        print("random lengths: B0 = %.5f, from the energy %.5f" % (sum(float(q) * x for q, x in zip(w, a)), (A(z, a) - A(e, a)) / M2))
    y = np.zeros(13); y[4], y[10] = np.sqrt(2 / 3), np.sqrt(1 / 3)     # sqrt(2/3)|2> + sqrt(1/3)|-4>
    print("sqrt(2/3)|2>+sqrt(1/3)|-4>: spin", *["%.1e" % abs(np.vdot(y, S @ y)) for S in (Sx, Sy, Sz)], " weight on J = 0: %.1e" % A(y, [1] + 6 * [0]), "  for |0>: %.5f" % A(e, [1] + 6 * [0]))
