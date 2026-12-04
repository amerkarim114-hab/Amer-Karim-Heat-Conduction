import random
from heat import simulate, steady
# long run converges to the linear steady profile
T = simulate(11, 1.0, 1e-2, 200, 100.0, 20.0)
S = steady(11, 100.0, 20.0)
assert max(abs(a - b) for a, b in zip(T, S)) < 0.5, (T, S)
# ends are held fixed, no overshoot beyond boundary values (maximum principle)
random.seed(4)
for _ in range(200):
    n = random.randint(3, 20); l, r = random.uniform(0, 100), random.uniform(0, 100)
    T = simulate(n, 1.0, 1e-3, random.uniform(0, 500), l, r, init=min(l, r))
    assert T[0] == l and T[-1] == r
    assert all(min(l, r, min(l, r)) - 1e-9 <= x <= max(l, r) + 1e-9 for x in T)
for bad in [(2,1,1,1,0,0),(5,-1,1,1,0,0),(5,1,0,1,0,0),(5,1,1,-1,0,0)]:
    try: simulate(*bad); assert False
    except ValueError: pass
print("heat tests passed")
