import json, sympy
from math import factorial, prod
P = json.load(open('/home/claude/work/ocp/direct/P_polys.json')); V = {int(n): int(c[0]) for n, c in P.items()}
for k, v in json.load(open('/home/claude/work/ocp/mps/G_Gamma4.json'))['values'].items(): V[int(k)] = int(v)
sf = lambda n: prod(factorial(k) for k in range(n))
R = {N: V[N] // (factorial(N) * sf(N) ** 2) for N in range(1, 21)}
hits = 0; expect = 0.0; rows = []
for N in range(3, 21):
    ps = list(sympy.primerange(N + 1, 4 * N + 1))
    z = [p for p in ps if R[N] % p == 0]
    hits += len(z); expect += sum(1 / p for p in ps)
    rows.append(f'N={N}: {z}')
print('primes p in (N, 4N] dividing R_N:'); print('  ' + '; '.join(rows))
print(f'total hits {hits}, expected for random integers {expect:.1f}')
# special primes 2N-1, 2N+1, 2N-3 (natural for a degree-2N-2 problem)
for off in (-3, -1, 1, 3):
    vals = [(N, R[N] % (2 * N + off)) for N in range(3, 21) if sympy.isprime(2 * N + off)]
    print(f'R_N mod (2N{off:+d}) for prime moduli:', vals)
# R_N mod small primes: look for periodicity / Lucas-type behaviour of the unit part
for p in (3, 5, 7):
    u = []
    for N in range(1, 21):
        x = R[N]; e = 0
        while x % p == 0: x //= p; e += 1
        u.append((e, x % p))
    print(f'p={p}: (v_p, unit mod p) for N=1..20:', u)
