import sys, json, sympy
from math import factorial, prod
sys.path.insert(0, '/tmp'); exec(open('/tmp/termwise.py').read().split('for N in range(2, int(sys.argv[1]) + 1):')[0])
out = {}
for N in range(2, int(sys.argv[1]) + 1):
    P = delta2(N); sf = prod(factorial(k) for k in range(N)); D = factorial(N) * sf * sf
    for l in (N - 1, N):
        sec = {}
        for e, c in P.items():
            M = sum(1 for x in e if x < l)
            sec[M] = sec.get(M, 0) + c * c * prod(factorial(x) for x in e)
        assert all(v % D == 0 for v in sec.values())
        r = {M: v // D for M, v in sorted(sec.items())}
        out[f'{N},{l}'] = {str(k): str(v) for k, v in r.items()}
        print(f'N={N} cut l={l}: R^(M) =', ' + '.join(str(v) for v in r.values()), '=', sum(r.values()))
        if N >= 4:
            print('      factored:', ' | '.join(str(sympy.factorint(v)) for v in r.values()))
json.dump(out, open('/tmp/sectors.json', 'w'))
