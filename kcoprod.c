/* Coproduct of a Schur function, written straight into arrays of canonical keys (see kmat.cmask). Uses liblrcalc
   (A. S. Buch, Littlewood-Richardson Calculator), already loaded with RTLD_GLOBAL by kmat.py; no Python objects
   are created per term. Returns the number of terms, -needed if cap is too small, or -1 on a mask overflow. */
#include <stdint.h>
typedef struct { uint32_t length; int32_t array[1]; } ivector;
typedef struct ivlincomb ivlincomb;
typedef struct { ivlincomb *ht; uint32_t index; uint32_t i; } ivlc_iter;
ivector *iv_new(uint32_t length);
void iv_free(ivector *v);
ivlincomb *schur_coprod(ivector *sh, int rows, int cols, int partsz, int all);
void ivlc_free_all(ivlincomb *lc);
void ivlc_first(ivlincomb *lc, ivlc_iter *itr);
int ivlc_good(ivlc_iter *itr);
void ivlc_next(ivlc_iter *itr);
ivector *ivlc_key(ivlc_iter *itr);
int32_t ivlc_value(ivlc_iter *itr);

static int pmask(const int32_t *p, int n, uint64_t *m) {   /* p decreasing, n parts > 0 */
    uint64_t r = 0;
    for (int i = 0; i < n; i++) { int b = p[i] + n - 1 - i; if (b >= 32) return -1; r |= (uint64_t)1 << b; }
    *m = r; return 0;
}

static int pmask_conj(const int32_t *p, int n, uint64_t *m) {   /* mask of the conjugate partition */
    int32_t c[64]; int nc = n ? p[0] : 0; if (nc > 64) return -1;
    for (int j = 0; j < nc; j++) { int cnt = 0; for (int i = 0; i < n; i++) if (p[i] > j) cnt++; c[j] = cnt; }
    return pmask(c, nc, m);
}

/* keysc (may be NULL): keys of the coproduct of the CONJUGATE partition, from the same lrcalc call
   (c^{p'}_{a'b'} = c^{p}_{ab}), in the same order as keys/vals. */
int64_t kcoprod2(const int32_t *part, int n, int64_t *keys, int64_t *keysc, int64_t *vals, int64_t cap);
int64_t kcoprod(const int32_t *part, int n, int64_t *keys, int64_t *vals, int64_t cap) { return kcoprod2(part, n, keys, 0, vals, cap); }
int64_t kcoprod2(const int32_t *part, int n, int64_t *keys, int64_t *keysc, int64_t *vals, int64_t cap) {
    int rows = n; while (rows > 0 && part[rows - 1] == 0) rows--;
    int cols = rows ? part[0] : 0;
    ivector *sh = iv_new(rows > 0 ? rows : 1);
    if (rows == 0) sh->array[0] = 0; else for (int i = 0; i < rows; i++) sh->array[i] = part[i];
    if (rows == 0) sh->length = 0;
    ivlincomb *lc = schur_coprod(sh, rows, cols, -1, 0);
    union { ivlc_iter it; char pad[512]; } U; ivlc_iter *itp = &U.it; int64_t k = 0; int err = 0;
    int32_t p1[64], p2[64];
    for (ivlc_first(lc, itp); ivlc_good(itp); ivlc_next(itp)) {
        if (k < cap) {
            ivector *v = ivlc_key(itp); int n1 = 0, n2 = 0;
            for (int i = 0; i < rows && i < (int)v->length; i++) if (v->array[i] != cols) p1[n1++] = v->array[i] - cols;
            for (int i = rows; i < (int)v->length; i++) if (v->array[i] != 0) p2[n2++] = v->array[i];
            uint64_t ma, mb;
            if (pmask(p1, n1, &ma) || pmask(p2, n2, &mb)) { err = 1; break; }
            keys[k] = (int64_t)(ma <= mb ? ((ma << 32) | mb) : ((mb << 32) | ma));
            if (keysc) {
                if (pmask_conj(p1, n1, &ma) || pmask_conj(p2, n2, &mb)) { err = 1; break; }
                keysc[k] = (int64_t)(ma <= mb ? ((ma << 32) | mb) : ((mb << 32) | ma));
            }
            vals[k] = ivlc_value(itp);
        }
        k++;
    }
    ivlc_free_all(lc); iv_free(sh);
    if (err) return -1;
    return k <= cap ? k : -k;
}

/* ---- v6.4: one pass, buffers grown in C, optional split of the coproduct over the left factor ----
   Delta s_lam = sum_alpha s_alpha (x) s_{lam/alpha}. With split=1 each unordered pair {alpha,beta} is produced once by
   taking |alpha| > d/2, or |alpha| = d/2 with mask(alpha) <= mask(beta); lrcalc then holds only one skew at a time.
   With split=0, schur_coprod(..., all=0) is used as before, but in a single pass.
   Results are left in *pk, *pkc, *pv (malloc'd here; free with kfree); returns the count, -1 on mask overflow, -2 on
   out of memory. */
#include <stdlib.h>
ivlincomb *schur_skew(ivector *outer, ivector *inner, int rows, int partsz);
typedef struct { int64_t *k, *kc, *v; int64_t n, cap; int conj, err; } kbuf;
static int kb_push(kbuf *b, const int32_t *p1, int n1, const int32_t *p2, int n2, int64_t val) {
    if (b->n == b->cap) {
        int64_t nc = b->cap ? b->cap + b->cap / 2 : (1 << 16);
        int64_t *k = realloc(b->k, nc * 8), *v = realloc(b->v, nc * 8), *kc = b->conj ? realloc(b->kc, nc * 8) : 0;
        if (!k || !v || (b->conj && !kc)) { if (k) b->k = k; if (v) b->v = v; if (kc) b->kc = kc; b->err = -2; return -2; }
        b->k = k; b->v = v; if (b->conj) b->kc = kc; b->cap = nc;
    }
    uint64_t ma, mb;
    if (pmask(p1, n1, &ma) || pmask(p2, n2, &mb)) { b->err = -1; return -1; }
    b->k[b->n] = (int64_t)(ma <= mb ? ((ma << 32) | mb) : ((mb << 32) | ma));
    if (b->conj) {
        if (pmask_conj(p1, n1, &ma) || pmask_conj(p2, n2, &mb)) { b->err = -1; return -1; }
        b->kc[b->n] = (int64_t)(ma <= mb ? ((ma << 32) | mb) : ((mb << 32) | ma));
    }
    b->v[b->n++] = val; return 0;
}
static void sub_rec(const int32_t *lam, int rows, int i, int32_t *al, int asum, int d, ivector *outer, kbuf *b) {
    if (b->err) return;
    if (i == rows) {
        if (2 * asum < d) return;
        int na = rows; while (na > 0 && al[na - 1] == 0) na--;
        ivector *inner = iv_new(na > 0 ? na : 1);
        if (na == 0) { inner->array[0] = 0; inner->length = 0; } else for (int j = 0; j < na; j++) inner->array[j] = al[j];
        ivlincomb *lc = schur_skew(outer, inner, -1, -1);
        union { ivlc_iter it; char pad[512]; } U; ivlc_iter *itp = &U.it; int32_t p2[64];
        uint64_t ma = 0; int half = (2 * asum == d);
        if (half && pmask(al, na, &ma)) { b->err = -1; }
        for (ivlc_first(lc, itp); !b->err && ivlc_good(itp); ivlc_next(itp)) {
            ivector *v = ivlc_key(itp); int n2 = 0;
            for (int j = 0; j < (int)v->length; j++) if (v->array[j] != 0) p2[n2++] = v->array[j];
            if (half) { uint64_t mb; if (pmask(p2, n2, &mb)) { b->err = -1; break; } if (ma > mb) continue; }
            kb_push(b, al, na, p2, n2, ivlc_value(itp));
        }
        ivlc_free_all(lc); iv_free(inner); return;
    }
    /* remaining rows can add at most sum of min(lam_j, al_{i-1}) for j >= i: prune if |alpha| cannot reach d/2 */
    int top = i ? al[i - 1] : lam[0];
    int lim = lam[i] < top ? lam[i] : top;
    for (int a = lim; a >= 0; a--) {
        int rest = 0; for (int j = i + 1; j < rows; j++) rest += (lam[j] < a ? lam[j] : a);
        if (2 * (asum + a + rest) < d) break;          /* smaller a only lowers the reachable size */
        al[i] = a; sub_rec(lam, rows, i + 1, al, asum + a, d, outer, b);
        if (b->err) return;
    }
    al[i] = 0;
}
int64_t kcoprod3(const int32_t *part, int n, int split, int conj, int64_t **pk, int64_t **pkc, int64_t **pv) {
    int rows = n; while (rows > 0 && part[rows - 1] == 0) rows--;
    int cols = rows ? part[0] : 0, d = 0; for (int i = 0; i < rows; i++) d += part[i];
    kbuf b = {0, 0, 0, 0, 0, conj, 0};
    ivector *sh = iv_new(rows > 0 ? rows : 1);
    if (rows == 0) { sh->array[0] = 0; sh->length = 0; } else for (int i = 0; i < rows; i++) sh->array[i] = part[i];
    if (split && rows > 0) {
        int32_t al[64] = {0}; sub_rec(part, rows, 0, al, 0, d, sh, &b);
    } else {
        ivlincomb *lc = schur_coprod(sh, rows, cols, -1, 0);
        union { ivlc_iter it; char pad[512]; } U; ivlc_iter *itp = &U.it; int32_t p1[64], p2[64];
        for (ivlc_first(lc, itp); !b.err && ivlc_good(itp); ivlc_next(itp)) {
            ivector *v = ivlc_key(itp); int n1 = 0, n2 = 0;
            for (int i = 0; i < rows && i < (int)v->length; i++) if (v->array[i] != cols) p1[n1++] = v->array[i] - cols;
            for (int i = rows; i < (int)v->length; i++) if (v->array[i] != 0) p2[n2++] = v->array[i];
            kb_push(&b, p1, n1, p2, n2, ivlc_value(itp));
        }
        ivlc_free_all(lc);
    }
    iv_free(sh);
    *pk = b.k; *pkc = b.kc; *pv = b.v;
    return b.err ? b.err : b.n;
}
void kfree(void *p) { free(p); }
