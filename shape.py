"""Large clouds in a trap of axial frequency lam: the number Lambda(lam) in the formula for the critical size.
Scaled coordinates X = (x, y, lam z), rho = 1-|X|^2. Fields m, odd polynomials with div(rho m) = 0, and an
internal state with <S> = 0 and inertia N_a = |S_a zeta|^2: minimize (s(s+1)/2) sum int rho |grad m_a|^2/N_a
over int rho^2 |m|^2. For the state |0> along z, N = (21,21,0), the minimum is a curl around z."""
import itertools, json, numpy as np, scipy.linalg as sl
from math import gamma

s = 6
ms = np.arange(s, -s - 1, -1.)
SZ = np.diag(ms); SP = np.diag(np.sqrt(s * (s + 1) - ms[1:] * (ms[1:] + 1)), 1); SX = (SP + SP.T) / 2
SX2, SZ2 = SX @ SX, SZ @ SZ


def state(t):
    """top eigenvector of cos t Sx^2 + sin t Sz^2, and its N"""
    w, v = np.linalg.eigh(np.cos(t) * SX2 + np.sin(t) * SZ2); z = v[:, -1]
    x, y = z @ SX2 @ z, z @ SZ2 @ z
    return z, (x, max(s * (s + 1) - x - y, 1e-3), y)


def ball(e, p):
    """integral of X^e (1-|X|^2)^p over the unit ball"""
    if any(k % 2 for k in e): return 0.
    n = sum(e)
    return np.prod([gamma((k + 1) / 2) for k in e]) * gamma(p + 1) / gamma((n + 3) / 2 + p + 1)


class Limit:
    def __init__(self, degree=7):
        self.ms = [e for d in range(1, degree + 1, 2) for e in itertools.product(range(d + 1), repeat=3) if sum(e) == d]
        n = self.n = len(self.ms)
        self.A = np.zeros((3, n, n)); self.B = np.zeros((n, n))
        for i, e in enumerate(self.ms):
            for j, f in enumerate(self.ms):
                self.B[i, j] = ball(np.add(e, f), 2)
                for a in range(3):
                    if e[a] and f[a]:
                        g = np.add(e, f); g[a] -= 2; self.A[a, i, j] = e[a] * f[a] * ball(g, 1)

    def fields(self, lam):
        """basis of the fields with (1-|X|^2) div m = 2 X.m, divergence in the original coordinates"""
        out, rows = {}, []
        def add(col, e, v): rows.append((out.setdefault(tuple(e), len(out)), col, v))
        for a, g in enumerate((1, 1, lam)):
            for i, e in enumerate(self.ms):
                c = a * self.n + i
                if e[a]:
                    h = list(e); h[a] -= 1; add(c, h, g * e[a])
                    for b in range(3):
                        k = list(h); k[b] += 2; add(c, k, -g * e[a])
                k = list(e); k[a] += 1; add(c, k, -2 * g)
        M = np.zeros((len(out), 3 * self.n))
        for r, c, v in rows: M[r, c] += v
        return sl.null_space(M, rcond=1e-10)

    def lowest(self, lam, N, Z):
        A = self.A[0] + self.A[1] + lam ** 2 * self.A[2]
        K = sl.block_diag(*[A / q for q in N]); W = sl.block_diag(self.B, self.B, self.B)
        return s * (s + 1) / 2 * sl.eigvalsh(Z.T @ K @ Z, Z.T @ W @ Z, subset_by_index=[0, 0])[0]


def axial(lam, n=14):
    """Lambda(lam) for u = (x+iy) h(r^2, z^2), h of degree n: the vortex around the axis"""
    from mpmath import mp, beta, matrix, mpf, inverse
    mp.dps = 60; L2 = mpf(lam) ** 2; I = {}
    def J(a, b, c):                                               # int r^(2a) z^(2b) (1-|x|^2)^c, up to a constant
        if a < 0 or b < 0: return mpf(0)
        if (a, b, c) not in I: I[a, b, c] = beta(a + 1, c + 1) * beta(b + mpf(1) / 2, a + c + 2)
        return I[a, b, c]
    e = [(i, k - i) for k in range(n + 1) for i in range(k + 1)]; N = len(e)
    A = matrix(N, N); B = matrix(N, N)
    for i, (a, b) in enumerate(e):
        for j, (c, d) in enumerate(e):
            B[i, j] = J(a + c + 1, b + d, 2)
            A[i, j] = ((1 + 2 * a) * (1 + 2 * c) + 1) * J(a + c, b + d, 1) + 4 * L2 * b * d * J(a + c + 1, b + d - 1, 1)
    v = matrix([1] + [0] * (N - 1)); H = inverse(A) * B
    for _ in range(80):
        v = H * v; v = v / v[0]
    return float((v.T * A * v)[0] / (v.T * B * v)[0])


if __name__ == '__main__':
    P = Limit(9); q = np.pi / 4
    th = np.unique(np.concatenate([np.linspace(.02, q - .05, 12), q + np.linspace(-.05, .06, 45), np.linspace(q + .05, np.pi / 2, 30)]))
    fam = [(t, state(t)[1]) for t in th]; rows = []
    print("lam -> 0: at most %.4f (2 opposite halves), %.4f (curl)" % (9.8684583 * (s + 1) / (2 * s), 9.8684583))
    for lam in (.05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.1, 130 / 110, 1.3, 1.5, 2, 3, 5, 10):
        Z = P.fields(lam); curl = axial(lam, 10 if lam < .15 else 8)
        if lam <= 1.5:
            loop, t, N = min((P.lowest(lam, N, Z), t, N) for t, N in fam)
        else:
            loop, t, N = None, None, (0, 0, 0)
        rows.append((lam, curl, loop, N)); print("lam %.3f  curl around z %.4f   loops along z %s   N = (%.2f, %.2f, %.2f)" % (lam, curl, '%.4f' % loop if loop else '-', *N), flush=True)
    # all the internal states with N diagonal, in the spherical trap
    Z = P.fields(1.); worst = 1e9
    rng = np.random.default_rng(0)
    for _ in range(300):
        v = rng.standard_normal(13) + 1j * rng.standard_normal(13)
        w, U = np.linalg.eigh(sum(c * M for c, M in zip(rng.standard_normal(3), (SX2, SZ2, SX2 @ SZ2 + SZ2 @ SX2))))
        z = U[:, rng.integers(13)]; x, y = z @ SX2 @ z, z @ SZ2 @ z
        N = [max(k, 1e-3) for k in (x, s * (s + 1) - x - y, y)]; worst = min(worst, P.lowest(1., N, Z))
    print("spherical trap, 300 other internal states: smallest value %.4f" % worst)
    json.dump(rows, open('shape.json', 'w'))
