import sys
from math import factorial, prod
from collections import Counter
def delta2(N):
    poly = {tuple([0] * N): 1}
    for i in range(N):
        for j in range(i + 1, N):
            new = {}
            for e, c in poly.items():
                for (a, b, cc) in ((2, 0, 1), (1, 1, -2), (0, 2, 1)):
                    f = list(e); f[i] += a; f[j] += b; f = tuple(f)
                    new[f] = new.get(f, 0) + c * cc
            poly = {e: c for e, c in new.items() if c}
    return poly
def vp(n, p):
    s = 0
    while n % p == 0 and n: n //= p; s += 1
    return s
for N in range(2, int(sys.argv[1]) + 1):
    P = delta2(N)
    lam = {}
    for e, c in P.items():
        l = tuple(sorted(e, reverse=True))
        lam.setdefault(l, c)
    sf = prod(factorial(k) for k in range(N)); D = sf * sf
    tot = 0; bad = []
    for l, c in lam.items():
        m = Counter(l); num = c * c * prod(factorial(x) for x in l); den = prod(factorial(v) for v in m.values())
        assert num % den == 0
        t = num // den; tot += t
        if t % D: bad.append((l, c, t))
    G = sum(c * c * prod(factorial(x) for x in e) for e, c in P.items())
    print(f'N={N}: partitions {len(lam)}, sum check {tot * factorial(N) == G}, terms NOT divisible by sf^2: {len(bad)}')
    for l, c, t in bad[:4]:
        print('    ', l, 'C =', c, ' term/sf^2 =', t / D)

print('--- components ---')
for N in range(2, int(sys.argv[1]) + 1):
    P = delta2(N); lam = {}
    for e, c in P.items(): lam.setdefault(tuple(sorted(e, reverse=True)), c)
    sf = prod(factorial(k) for k in range(N))
    f1 = [l for l in lam if prod(factorial(x) for x in l) % (sf * sf)]
    f2 = [l for l, c in lam.items() if c % prod(factorial(v) for v in Counter(l).values())]
    f3 = [l for l in lam if prod(factorial(x) for x in l) % (sf * sf * prod(factorial(v) for v in Counter(l).values()))]
    print(f'N={N}: (i) prod lam! not div by sf^2: {len(f1)}   (ii) C not div by prod m!: {len(f2)}   (iii) prod lam! not div by sf^2*prod m!: {len(f3)}', f1[:2], f2[:2])
