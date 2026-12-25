"""The sector of total angular momentum J = 6, where the experiment starts: spin and orbital angular momentum
of the state of lowest energy, for europium in the trap 110, 110, 130 Hz."""
import json, numpy as np
from europium import make, data, u, a, Cloud, lam
rng = np.random.default_rng(7)
out = {}
for bb in (0, 55):
    b = bb / 60; rows = []; last = None
    for N in (100000, 70000, 50000, 35000, 25000, 20000, 17000, 14000, 12000, 11000, 10000, 9000, 8000, 7000, 6000, 5000, 4000, 3000, 2000, 1000):
        x = N * u; C = make(6, x); best = None
        seeds = [C.seed({6: 1}, .05, rng), C.seed({6: 1, 5: .5, 4: .4, 3: .3}, .3, rng), C.seed({6: 1, 5: .5j, 4: -.4, 3: -.3j}, .1, rng)]
        if last is not None:
            seeds.append(C.convert(last[0], last[1]))
        for sd in seeds:
            q = C.minimize(sd, (a, b, 1, 0), x, maxiter=4000)
            if best is None or q[0] < best[0]:
                best = q
        last = (C, best[1])
        d = data(C, best[1], (a, b, 1, 0), x); d['N'] = N; rows.append(d)
        print("b = %d a0, N = %6d: E = %.5f, spin %.4f, orbital %.4f, curl %.5f, M2 %.4f, longitudinal %.4f, populations %s"
              % (bb, N, d['E'], d['Sz'], 6 - d['Sz'], d['curl'], d['M2'], d['L2'], ' '.join('%.3f' % p for p in d['pop'])), flush=True)
    out[str(bb)] = rows
json.dump(out, open('rotation.json', 'w'))
