"""The spherical cloud with high precision: Chebyshev points on [-R,R], with the even function f(r).
Prints 4 mu^2/g times kappa1, times the minimum and times the mean value of phi = -f'/(r f^3)."""
import numpy as np, scipy.linalg as sl


def cheb(N, R):
    x = np.cos(np.pi * np.arange(N + 1) / N); c = np.r_[2, np.ones(N - 1), 2] * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T; D = np.outer(c, 1 / c) / (X - X.T + np.eye(N + 1)); D -= np.diag(D.sum(1))
    # weights of Clenshaw and Curtis
    v = np.ones(N + 1); w = np.zeros(N + 1); th = np.pi * np.arange(N + 1) / N
    for k in range(1, N // 2 + 1):
        v -= (1 if 2 * k == N else 2) * np.cos(2 * k * th) / (4 * k * k - 1)
    w = 2 * v / N; w[0] = w[-1] = 1 / (N * N - 1)
    return x * R, D / R, w * R


def cloud(mu, g=1., N=300):
    """f with -f''/2 - f'/r + r^2 f/2 + g f^3 = mu f, by Newton's method; g is only a scale here"""
    R = np.sqrt(2 * mu) + 4.5; x, D, w = cheb(N, R)
    i = np.arange(1, N)                                               # u = r f, odd, u(+-R) = 0
    D2 = (D @ D)[np.ix_(i, i)]; r = x[i]; r[abs(r) < 1e-13] = 1e-13
    u = r * np.sqrt(np.maximum(mu - r * r / 2, 0) / g + .02 * np.exp(-np.maximum(r * r / 2 - mu, 0)))
    for _ in range(60):
        F = -.5 * D2 @ u + (r * r / 2 - mu) * u + g * u ** 3 / r ** 2
        J = -.5 * D2 + np.diag(r * r / 2 - mu + 3 * g * u ** 2 / r ** 2)
        d = np.linalg.solve(J, -F); u = u + d * min(1, .5 / max(1e-9, abs(d).max() / abs(u).max())); u = (u - u[::-1]) / 2
        if abs(d).max() < 1e-13 * abs(u).max(): break
    return r, u, D, D2, w, i


if __name__ == '__main__':
    a, b, c = [], [], []
    for mu in (2.8, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15, 18, 21):
        r, u, D, D2, w, i = cloud(mu); g = 1.; N = len(r) + 1
        f = u / r; m = N // 2 - 1; f[m] = (4 * (f[m - 1] + f[m + 1]) - f[m - 2] - f[m + 2]) / 6
        low = 2 / 3 * (mu / f[m] ** 2 - g)
        # degree 1: u = r^2 h ... radial function q = r u1, -q''/2 + q/r^2 + (r^2/2+g f^2-mu) q = kappa f^2 q
        A = -.5 * D2 + np.diag(1 / np.where(abs(r) < 1e-12, 1e-6, r) ** 2 + r * r / 2 + g * f * f - mu)
        k = [j for j in range(len(r)) if j != m]
        e = sl.eigvals(A[np.ix_(k, k)], np.diag(np.maximum(f[k] ** 2, 1e-250))); e = np.sort(e.real[(abs(e.imag) < 1e-6) & (e.real > 0)])
        ww = w[i]; mean = (ww * r ** 2 * f ** 2).sum() / (2 / 3 * (ww * r ** 4 * f ** 4).sum())
        n = 4 * mu ** 2 / g; a.append((mu, n * e[0])); b.append((mu, n * low)); c.append((mu, n * mean))
        print("mu %5.1f  exact %.4f  minimum %.4f  mean %.4f" % (mu, n * e[0], n * low, n * mean))
    for t, q in zip(('exact', 'minimum', 'mean'), (a, b, c)): print(t, ' '.join("(%g,%.4g)" % p for p in q))
