import json, numpy as np, itertools
D = json.load(open('/tmp/qsmooth.json'))
def vp_fact(n, p):
    s = 0
    while n: n //= p; s += n
    return s
def vp(n, p):
    s = 0
    while n % p == 0: n //= p; s += 1
    return s
primes = [2, 3, 5, 7, 11, 13]
Ns = list(range(6, 21))
E = {(N, p): D[str(N)]['small'].get(str(p), 0) for N in Ns for p in primes}
blocks = {
 'prod k! (k<=N-1)': lambda N, p: sum(vp_fact(k, p) for k in range(1, N)),
 'prod (2k)! (k<=N-1)': lambda N, p: sum(vp_fact(2*k, p) for k in range(1, N)),
 'prod (2k+1)! (k<=N-1)': lambda N, p: sum(vp_fact(2*k+1, p) for k in range(0, N)),
 'prod (2k-1)!! (k<=N)': lambda N, p: sum(vp_fact(2*k, p) - vp_fact(k, p) - (k if p == 2 else 0) for k in range(1, N+1)),
 'N!': lambda N, p: vp_fact(N, p),
 '(2N)!': lambda N, p: vp_fact(2*N, p),
 'prod k^k (k<=N)': lambda N, p: sum(k * vp(k, p) for k in range(1, N+1)),
 '2^C(N,2)': lambda N, p: N*(N-1)//2 if p == 2 else 0,
}
names = list(blocks)
X = np.array([[blocks[b](N, p) for b in names] for N in Ns for p in primes], float)
y = np.array([E[(N, p)] for N in Ns for p in primes], float)
# exhaustive small-integer search over combinations of up to 3 blocks, coefficients in -3..3; score = residual pattern
best = []
for r in (1, 2, 3):
    for combo in itertools.combinations(range(len(names)), r):
        for coefs in itertools.product([c for c in range(-3, 4) if c], repeat=r):
            pred = sum(c * X[:, j] for c, j in zip(coefs, combo))
            res = y - pred
            neg = (res < 0).sum()
            score = np.abs(res).sum()
            best.append((neg, score, combo, coefs, res))
best.sort(key=lambda t: (t[0], t[1]))
for neg, score, combo, coefs, res in best[:8]:
    print(f'neg {neg:2d} |res|sum {score:5.0f} :', ' + '.join(f'{c}*[{names[j]}]' for c, j in zip(coefs, combo)), '| max res', res.max())
# real least squares for reference
c, *_ = np.linalg.lstsq(X, y, rcond=None)
print('least squares:', {n: round(v, 3) for n, v in zip(names, c)})
