#include <stdint.h>
#include <string.h>
/* D[nr x nc] += X[nr x K] (CSR) * Yt[K x nc] (CSR, i.e. Y transposed), int64, dense row-major output */
void kdense(int64_t nr, const int64_t *xp, const int32_t *xj, const int64_t *xv,
            const int64_t *yp, const int32_t *yj, const int64_t *yv, int64_t nc, int64_t *D) {
    for (int64_t r = 0; r < nr; r++) {
        int64_t *row = D + r * nc;
        for (int64_t a = xp[r]; a < xp[r + 1]; a++) {
            int64_t k = xj[a], x = xv[a];
            const int32_t *cj = yj + yp[k]; const int64_t *cv = yv + yp[k]; int64_t n = yp[k + 1] - yp[k];
            for (int64_t b = 0; b < n; b++) row[cj[b]] += x * cv[b];
        }
    }
}

/* v6.7.1: same, but skip keys k with skip[k] != 0 (those go to the dense BLAS path) */
void kdense_mask(int64_t nr, const int64_t *xp, const int32_t *xj, const int64_t *xv,
                 const int64_t *yp, const int32_t *yj, const int64_t *yv, int64_t nc, int64_t *D,
                 const uint8_t *skip) {
    for (int64_t r = 0; r < nr; r++) {
        int64_t *row = D + r * nc;
        for (int64_t a = xp[r]; a < xp[r + 1]; a++) {
            int64_t k = xj[a]; if (skip[k]) continue;
            int64_t x = xv[a];
            const int32_t *cj = yj + yp[k]; const int64_t *cv = yv + yp[k]; int64_t n = yp[k + 1] - yp[k];
            for (int64_t b = 0; b < n; b++) row[cj[b]] += x * cv[b];
        }
    }
}
