// CBLAS for MLX on Linux from the BLAS this computer has (OpenBLAS by
// default), loaded at first use: the tools link none, so they start without.
// The bundle links OpenBLAS in instead (SEYIR_BLAS_STATIC).
#include <dlfcn.h>
#if defined(__x86_64__)
#include <cpuid.h>
#endif
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "cblas.h"
#include "lapack.h"

typedef void (*sgemm_fn)(enum CBLAS_ORDER, enum CBLAS_TRANSPOSE, enum CBLAS_TRANSPOSE, int, int, int, float, const float*, int, const float*, int, float, float*, int);
typedef void (*dgemm_fn)(enum CBLAS_ORDER, enum CBLAS_TRANSPOSE, enum CBLAS_TRANSPOSE, int, int, int, double, const double*, int, const double*, int, double, double*, int);
typedef void (*cgemm_fn)(enum CBLAS_ORDER, enum CBLAS_TRANSPOSE, enum CBLAS_TRANSPOSE, int, int, int, const void*, const void*, int, const void*, int, const void*, void*, int);

static struct {
  sgemm_fn sgemm;
  dgemm_fn dgemm;
  cgemm_fn cgemm;
} blas;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void fail(const char* msg) {
  fputs(msg, stderr);
  _exit(1);
}

// OpenBLAS picks its kernels by CPU model and reads some virtual CPUs wrong
// (QEMU's as an Opteron, whose kernels crash): name them by what the CPU does.
// CPUID itself: __builtin_cpu_supports is always false with Zig's compiler-rt.
static void coretype(void) {
#if defined(__x86_64__)
  if (getenv("OPENBLAS_CORETYPE")) return;
  unsigned a, b, c1, c, d, b7 = 0;
  if (!__get_cpuid(1, &a, &b, &c1, &d) || !(c1 >> 27 & 1)) return;
  unsigned lo, hi;
  __asm__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  if (__get_cpuid_max(0, NULL) >= 7) __cpuid_count(7, 0, a, b7, c, d);
  const int avx = (c1 >> 28 & 1) && (lo & 6) == 6;
  const char* t = NULL;
  if (avx && (lo & 0xe0) == 0xe0 && (b7 >> 16 & 1) && (b7 >> 17 & 1) && (b7 >> 30 & 1) && (b7 >> 31 & 1))
    t = "SkylakeX";
  else if (avx && (b7 >> 5 & 1) && (c1 >> 12 & 1))
    t = "Haswell";
  else if (avx)
    t = "Sandybridge";
  if (t) setenv("OPENBLAS_CORETYPE", t, 0);
#endif
}

#if defined(SEYIR_BLAS_STATIC)
void gotoblas_init(void);

// Ubuntu's x86-64 OpenBLAS puts gotoblas_init in .ctors, which nothing runs once Zig links it.
__attribute__((constructor(101))) static void early(void) {
  coretype();
  setenv("OPENBLAS_NUM_THREADS", "1", 0);
  gotoblas_init();
}
#else
static void load(void) {
  coretype();
  // MLX's CPU work is one thread; OpenBLAS's own gain 7% for ten times the CPU.
  setenv("OPENBLAS_NUM_THREADS", "1", 0);
  const char* names[] = {getenv("SEYIR_BLAS"), "libopenblas.so.0", "libopenblas.so", "libblas.so.3", "libmkl_rt.so.2", "libmkl_rt.so"};
  for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
    if (!names[i]) continue;
    void* h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!h) continue;
    blas.sgemm = (sgemm_fn)dlsym(h, "cblas_sgemm");
    blas.dgemm = (dgemm_fn)dlsym(h, "cblas_dgemm");
    blas.cgemm = (cgemm_fn)dlsym(h, "cblas_cgemm");
    if (blas.sgemm && blas.dgemm && blas.cgemm) return;
    dlclose(h);
  }
  fail("seyir's models on the CPU need a BLAS: install OpenBLAS (libopenblas0 on Debian and Ubuntu, openblas elsewhere), or name its library in SEYIR_BLAS.\n");
}

void cblas_sgemm(enum CBLAS_ORDER o, enum CBLAS_TRANSPOSE ta, enum CBLAS_TRANSPOSE tb, int m, int n, int k, float alpha, const float* a, int lda, const float* b, int ldb, float beta, float* c, int ldc) {
  pthread_once(&once, load);
  blas.sgemm(o, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void cblas_dgemm(enum CBLAS_ORDER o, enum CBLAS_TRANSPOSE ta, enum CBLAS_TRANSPOSE tb, int m, int n, int k, double alpha, const double* a, int lda, const double* b, int ldb, double beta, double* c, int ldc) {
  pthread_once(&once, load);
  blas.dgemm(o, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void cblas_cgemm(enum CBLAS_ORDER o, enum CBLAS_TRANSPOSE ta, enum CBLAS_TRANSPOSE tb, int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb, const void* beta, void* c, int ldc) {
  pthread_once(&once, load);
  blas.cgemm(o, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
#endif

#define SEYIR_LAPACK_STUB(f) \
  void f(void) { fail("seyir's MLX has no LAPACK (" #f "): its linear algebra is left out.\n"); }
SEYIR_LAPACK(SEYIR_LAPACK_STUB)
