from math import factorial, prod
def deltam(N, m):
    poly = {tuple([0] * N): 1}
    for i in range(N):
        for j in range(i + 1, N):
            new = {}
            for e, c in poly.items():
                for a in range(m + 1):
                    f = list(e); f[i] += a; f[j] += m - a; f = tuple(f)
                    cc = c * (factorial(m) // (factorial(a) * factorial(m - a))) * (-1) ** (m - a)
                    new[f] = new.get(f, 0) + cc
            poly = {e: c for e, c in new.items() if c}
    return poly
for m in (1, 2, 3, 4):
    for N in range(2, 7 if m <= 2 else (6 if m == 3 else 5)):
        P = deltam(N, m)
        for s in (0, 1, 3):
            G = sum(c * c * prod(factorial(x + s) for x in e) for e, c in P.items())
            d = factorial(N) * prod(factorial(k + s) for k in range(N)) * prod(factorial(k) for k in range(N)) ** (m - 1)
            print(f'Gamma={2*m} N={N} s={s}: G divisible by N! prod(k+s)! sf^(m-1): {G % d == 0}' + ('' if G % d == 0 else f'  ratio {G/d}'))
