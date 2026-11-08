/* TISE path of the runtime (spec 3.5.7, 5.2.2) */

#include "bessel_runtime.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Fortran routines (ARPACK, LAPACK) */
/* gfortran passes the length of every character argument as a hidden
 * size_t argument at the end. */
extern void dsaupd_(int *ido, const char *bmat, int *n, const char *which, int *nev,
                    double *tol, double *resid, int *ncv, double *v, int *ldv,
                    int *iparam, int *ipntr, double *workd, double *workl,
                    int *lworkl, int *info, size_t bmat_len, size_t which_len);

extern void dseupd_(int *rvec, const char *howmny, int *select, double *d,
                    double *z, int *ldz, double *sigma, const char *bmat, int *n,
                    const char *which, int *nev, double *tol, double *resid,
                    int *ncv, double *v, int *ldv, int *iparam, int *ipntr,
                    double *workd, double *workl, int *lworkl, int *info,
                    size_t howmny_len, size_t bmat_len, size_t which_len);

extern void dsyev_(const char *jobz, const char *uplo, int *n, double *a, int *lda,
                   double *w, double *work, int *lwork, int *info,
                   size_t jobz_len, size_t uplo_len);

/* below this many unknowns we use the dense LAPACK solver */
#define TISE_DENSE_MAX 64

/* ---------------- memref descriptor helpers ---------------- */
/* ranked descriptor: { allocated, aligned, offset, sizes[r], strides[r] } */
static double *mr_data(const void *d) { return (double *)((void *const *)d)[1]; }
static int64_t mr_offset(const void *d) { return ((const int64_t *)d)[2]; }
static const int64_t *mr_sizes(const void *d) { return (const int64_t *)d + 3; }
static const int64_t *mr_strides(const void *d, int64_t rank) {
    return (const int64_t *)d + 3 + rank;
}

static void tise_fail(const char *msg) {
    fprintf(stderr, "bessel runtime: TISE: %s\n", msg);
    exit(EXIT_FAILURE);
}

/* ---------------- sparse matrix in CSR form ---------------- */
typedef struct {
    int n;         /* number of rows (unknowns) */
    int *rowptr;   /* n + 1 entries */
    int *col;      /* column of each stored entry */
    double *val;   /* value of each stored entry */
} Csr;

static void csr_free(Csr *a) {
    free(a->rowptr);
    free(a->col);
    free(a->val);
}

/* y = A x */
static void csr_matvec(const Csr *a, const double *x, double *y) {
    for (int r = 0; r < a->n; r++) {
        double s = 0.0;
        for (int k = a->rowptr[r]; k < a->rowptr[r + 1]; k++)
            s += a->val[k] * x[a->col[k]];
        y[r] = s;
    }
}

/* ---------------- grid bookkeeping ---------------- */
typedef struct {
    int d;            /* number of axes */
    int periodic;     /* 1 periodic, 0 dirichlet */
    int64_t N[3];     /* grid points per axis */
    int64_t lo[3];    /* first unknown point per axis (0 or 1) */
    int64_t nu[3];    /* unknowns per axis */
    double h[3];      /* spacing per axis */
} Grid;

/* unknown number -> grid point (i0, i1, i2) */
static void unknown_to_point(const Grid *g, int64_t j, int64_t *i) {
    for (int a = 0; a < g->d; a++) {
        i[a] = g->lo[a] + j % g->nu[a];
        j /= g->nu[a];
    }
}

/* grid point -> unknown number, or -1 if the point is on a dirichlet edge */
static int64_t point_to_unknown(const Grid *g, const int64_t *i) {
    int64_t j = 0, mul = 1;
    for (int a = 0; a < g->d; a++) {
        int64_t u = i[a] - g->lo[a];
        if (u < 0 || u >= g->nu[a]) return -1;
        j += u * mul;
        mul *= g->nu[a];
    }
    return j;
}

/* element index of grid point i (component 0) inside a field memref */
static int64_t point_elem(const void *desc, int64_t rank, int d, const int64_t *i) {
    const int64_t *st = mr_strides(desc, rank);
    int64_t e = mr_offset(desc);
    for (int a = 0; a < d; a++)
        e += i[a] * st[d - 1 - a];
    return e;
}

/* Build H. Off diagonal: kinetic / h^2 for each neighbour along each axis.
 * Diagonal: sum over axes of -2 kinetic / h^2, plus V once. */
static void build_hamiltonian(const Grid *g, double kinetic, const void *vdesc,
                              int64_t vrank, int64_t n, Csr *a) {
    const double *vdata = mr_data(vdesc);
    int per_row = 1 + 2 * g->d;
    a->n = (int)n;
    a->rowptr = malloc((size_t)(n + 1) * sizeof(int));
    a->col = malloc((size_t)(n * per_row) * sizeof(int));
    a->val = malloc((size_t)(n * per_row) * sizeof(double));
    if (!a->rowptr || !a->col || !a->val) tise_fail("out of memory");

    double diag_kin = 0.0;
    for (int ax = 0; ax < g->d; ax++)
        diag_kin += -2.0 * kinetic / (g->h[ax] * g->h[ax]);

    int nnz = 0;
    for (int64_t r = 0; r < n; r++) {
        int64_t i[3] = {0, 0, 0};
        unknown_to_point(g, r, i);
        a->rowptr[r] = nnz;

        /* diagonal entry first */
        a->col[nnz] = (int)r;
        a->val[nnz] = diag_kin + vdata[point_elem(vdesc, vrank, g->d, i)];
        nnz++;

        /* the two neighbours along every axis */
        for (int ax = 0; ax < g->d; ax++) {
            double off = kinetic / (g->h[ax] * g->h[ax]);
            for (int s = -1; s <= 1; s += 2) {
                int64_t nb[3] = {i[0], i[1], i[2]};
                nb[ax] += s;
                if (g->periodic) {
                    if (nb[ax] < 0) nb[ax] += g->N[ax];
                    if (nb[ax] >= g->N[ax]) nb[ax] -= g->N[ax];
                }
                int64_t c = point_to_unknown(g, nb);
                if (c < 0) continue; /* dirichlet edge, psi = 0 there */
                a->col[nnz] = (int)c;
                a->val[nnz] = off;
                nnz++;
            }
        }
    }
    a->rowptr[n] = nnz;
}

/* ---------------- eigensolvers ---------------- */

/* Small systems: dense H and LAPACK dsyev. Eigenvalues come out sorted,
 * so column 0 is the ground state. */
static double lowest_dense(const Csr *a, double *x) {
    int n = a->n, lda = a->n, info = 0, lwork = -1;
    double *m = calloc((size_t)n * n, sizeof(double));
    double *w = malloc((size_t)n * sizeof(double));
    double wq = 0.0;
    if (!m || !w) tise_fail("out of memory");
    for (int r = 0; r < n; r++)
        for (int k = a->rowptr[r]; k < a->rowptr[r + 1]; k++)
            m[(size_t)a->col[k] * n + r] += a->val[k]; /* column major */

    dsyev_("V", "U", &n, m, &lda, w, &wq, &lwork, &info, 1, 1); /* size query */
    lwork = (int)wq;
    double *work = malloc((size_t)lwork * sizeof(double));
    if (!work) tise_fail("out of memory");
    dsyev_("V", "U", &n, m, &lda, w, work, &lwork, &info, 1, 1);
    if (info != 0) tise_fail("LAPACK dsyev failed");

    double e0 = w[0];
    for (int r = 0; r < n; r++) x[r] = m[r];
    free(m);
    free(w);
    free(work);
    return e0;
}

/* Large systems: ARPACK, symmetric driver, which = "SA" (smallest
 * algebraic), nev = 1. Every off diagonal entry of H is <= 0, so the
 * ground state has one sign. Any start vector with all entries > 0 has a
 * part along it. We do not use exactly all ones: for a periodic grid with
 * constant V that vector already is the ground state and ARPACK stops
 * with error -9, so a small fixed wiggle is added (still all > 0, and the
 * same every run, so results are repeatable). */
static double lowest_arpack(const Csr *a, double *x) {
    int n = a->n;
    int nev = 1;
    int ncv = n - 1 < 30 ? n - 1 : 30;
    int ldv = n;
    int lworkl = ncv * (ncv + 8);
    int ido = 0, info = 1; /* info = 1: use resid as the start vector */
    double tol = 0.0;      /* 0 means machine precision */
    int iparam[11] = {0}, ipntr[11] = {0};

    double *resid = malloc((size_t)n * sizeof(double));
    double *v = malloc((size_t)n * ncv * sizeof(double));
    double *workd = malloc((size_t)3 * n * sizeof(double));
    double *workl = malloc((size_t)lworkl * sizeof(double));
    if (!resid || !v || !workd || !workl) tise_fail("out of memory");
    for (int r = 0; r < n; r++) resid[r] = 1.0 + 0.5 * (double)((r * 7919) % 101) / 101.0;

    iparam[0] = 1;                            /* exact shifts */
    iparam[2] = 100 * n > 3000 ? 100 * n : 3000; /* max restarts */
    iparam[6] = 1;                            /* mode 1: A x = lambda x */

    /* reverse communication: ARPACK asks for y = H x until it is done */
    for (;;) {
        dsaupd_(&ido, "I", &n, "SA", &nev, &tol, resid, &ncv, v, &ldv, iparam,
                ipntr, workd, workl, &lworkl, &info, 1, 2);
        if (ido != -1 && ido != 1) break;
        csr_matvec(a, workd + ipntr[0] - 1, workd + ipntr[1] - 1);
    }
    if (info < 0) {
        fprintf(stderr, "bessel runtime: TISE: ARPACK dsaupd error %d\n", info);
        exit(EXIT_FAILURE);
    }
    if (iparam[4] < 1) tise_fail("ARPACK did not converge to the lowest eigenvalue");

    int rvec = 1, ldz = n;
    int *select = malloc((size_t)ncv * sizeof(int));
    double d = 0.0, sigma = 0.0;
    if (!select) tise_fail("out of memory");
    dseupd_(&rvec, "A", select, &d, x, &ldz, &sigma, "I", &n, "SA", &nev, &tol,
            resid, &ncv, v, &ldv, iparam, ipntr, workd, workl, &lworkl, &info,
            1, 1, 2);
    if (info != 0) {
        fprintf(stderr, "bessel runtime: TISE: ARPACK dseupd error %d\n", info);
        exit(EXIT_FAILURE);
    }
    free(resid);
    free(v);
    free(workd);
    free(workl);
    free(select);
    return d;
}

/* entry point called by the compiled program */
/*
 * v_desc     : V as a real field, memref<N(d-1) x .. x N0 x 1 x f64>
 * psi_desc   : the output field, same shape, element f64 or complex<f64>
 * steps_desc : memref<d x f64>, step of axis a (declared order) at index a
 * kinetic    : c in H = c * laplacian + V, must be < 0 (c = -hbar^2 / 2m)
 * bnd_kind   : 1 periodic, 2 dirichlet (same numbers as bessel_frontend.h)
 * psi_complex: 1 if psi is complex<f64> (then imag parts are set to 0)
 * returns E0, the lowest eigenvalue.
 */
double bessel_tise_lowest_mr(int64_t v_rank, void *v_desc, int64_t psi_rank,
                             void *psi_desc, int64_t steps_rank, void *steps_desc,
                             double kinetic, int64_t bnd_kind, int64_t psi_complex) {
    (void)steps_rank;
    Grid g;
    memset(&g, 0, sizeof g);
    g.d = (int)psi_rank - 1;
    if (g.d < 1 || g.d > 3) tise_fail("field must have 1 to 3 axes");
    if (v_rank != psi_rank) tise_fail("potential and field have different ranks");
    if (!(kinetic < 0.0)) tise_fail("kinetic coefficient must be negative");
    if (bnd_kind != 1 && bnd_kind != 2)
        tise_fail("only periodic and dirichlet(0) boundaries are supported");
    g.periodic = (bnd_kind == 1);

    const int64_t *psz = mr_sizes(psi_desc);
    const int64_t *vsz = mr_sizes(v_desc);
    const double *steps = mr_data(steps_desc) + mr_offset(steps_desc);
    int64_t n = 1;
    for (int a = 0; a < g.d; a++) {
        g.N[a] = psz[g.d - 1 - a];
        if (vsz[g.d - 1 - a] != g.N[a])
            tise_fail("potential and field have different grid shapes");
        g.h[a] = steps[a];
        if (!(g.h[a] > 0.0)) tise_fail("grid spacing must be positive");
        g.lo[a] = g.periodic ? 0 : 1;
        g.nu[a] = g.periodic ? g.N[a] : g.N[a] - 2;
        if (g.N[a] < 3) tise_fail("every axis needs at least 3 grid points");
        n *= g.nu[a];
    }
    if (n > 0x7fffffff / (1 + 2 * g.d)) tise_fail("grid too large");

    /* sparse Hamiltonian */
    Csr H;
    build_hamiltonian(&g, kinetic, v_desc, v_rank, n, &H);

    /* lowest eigenpair */
    double *x = malloc((size_t)n * sizeof(double));
    if (!x) tise_fail("out of memory");
    double e0 = (n <= TISE_DENSE_MAX) ? lowest_dense(&H, x) : lowest_arpack(&H, x);

    /* fix the sign (sum of psi positive) and normalize sum psi^2 dV = 1 */
    double dV = 1.0, sum = 0.0, norm2 = 0.0;
    for (int a = 0; a < g.d; a++) dV *= g.h[a];
    for (int64_t r = 0; r < n; r++) {
        sum += x[r];
        norm2 += x[r] * x[r];
    }
    norm2 *= dV;
    if (!(norm2 > 0.0)) tise_fail("eigenvector is zero");
    double scale = (sum < 0.0 ? -1.0 : 1.0) / sqrt(norm2);

    /* write psi: zero everywhere (dirichlet edges stay 0), then the unknowns */
    double *pdata = mr_data(psi_desc);
    int64_t total = 1;
    for (int a = 0; a < g.d; a++) total *= g.N[a];
    for (int64_t p = 0; p < total; p++) {
        int64_t i[3] = {0, 0, 0}, q = p;
        for (int a = 0; a < g.d; a++) {
            i[a] = q % g.N[a];
            q /= g.N[a];
        }
        int64_t e = point_elem(psi_desc, psi_rank, g.d, i);
        int64_t r = point_to_unknown(&g, i);
        double val = (r >= 0) ? x[r] * scale : 0.0;
        if (psi_complex) {
            pdata[2 * e] = val;
            pdata[2 * e + 1] = 0.0;
        } else {
            pdata[e] = val;
        }
    }

    csr_free(&H);
    free(x);
    return e0;
}