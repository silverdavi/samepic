// samepic matching engine. Level 2: features vote for candidate photos. Level 3: full check of each candidate.
// Built as a small Python extension, but called through ctypes so the GIL is released.
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#define POP(x) ((int)__popcnt64(x))
#else
#define POP(x) __builtin_popcountll(x)
#endif
#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#define MT 32
typedef struct { int n, nimg, T, B; uint32_t mask; const uint64_t *d; const float *kp; const int32_t *off; int32_t *img; uint8_t bits[MT][32]; uint32_t *st[MT], *id[MT]; } Ix;
static inline int ham(const uint64_t *a, const uint64_t *b) { return POP(a[0]^b[0])+POP(a[1]^b[1])+POP(a[2]^b[2])+POP(a[3]^b[3]); }
static inline uint32_t key(const Ix *x, const uint64_t *d, int t) { uint32_t k = 0; for (int b = 0; b < x->B; b++) { int i = x->bits[t][b]; k = k<<1 | ((d[i>>6]>>(i&63))&1); } return (k*2654435761u) >> 7 & x->mask; }
API Ix *ix_new(int nimg, const uint64_t *d, const float *kp, const int32_t *off, int T, int B) {
  Ix *x = calloc(1, sizeof *x); x->nimg = nimg; x->n = off[nimg]; x->d = d; x->kp = kp; x->off = off; x->T = T; x->B = B; uint32_t want = x->n > 8000000 ? (uint32_t)x->n/2 : (uint32_t)x->n; x->mask = 1023; while (x->mask < want && x->mask < (1u<<25)-1) x->mask = x->mask*2+1;
  x->img = malloc(4*(size_t)(x->n+1)); for (int i = 0; i < nimg; i++) for (int j = off[i]; j < off[i+1]; j++) x->img[j] = i;
  uint32_t s = 12345; for (int t = 0; t < T; t++) for (int b = 0; b < B; b++) { s = s*1664525u+1013904223u; x->bits[t][b] = s>>24; } return x; }
API void ix_table(Ix *x, int t) { size_t m = (size_t)x->mask+1; uint32_t *s = calloc(m+2, 4), *k = malloc(4*(size_t)(x->n+1)), *id = malloc(4*(size_t)(x->n+1));
  for (int i = 0; i < x->n; i++) { k[i] = key(x, x->d+4*(size_t)i, t); s[k[i]+2]++; } for (size_t i = 2; i < m+2; i++) s[i] += s[i-1];
  for (int i = 0; i < x->n; i++) id[s[k[i]+1]++] = i; free(k); x->st[t] = s; x->id[t] = id; }
API void ix_free(Ix *x) { for (int t = 0; t < x->T; t++) { free(x->st[t]); free(x->id[t]); } free(x->img); free(x); }

typedef struct { float qx, qy, qs, qa, rx, ry, rs, ra; int h; } M;
static int bydist(const void *a, const void *b) { return ((const M *)a)->h - ((const M *)b)->h; }
static int solve3(double A[3][4]) { for (int i = 0; i < 3; i++) { int p = i; for (int r = i+1; r < 3; r++) if (fabs(A[r][i]) > fabs(A[p][i])) p = r; if (fabs(A[p][i]) < 1e-9) return 0;
    for (int c = 0; c < 4; c++) { double t = A[i][c]; A[i][c] = A[p][c]; A[p][c] = t; } for (int r = 0; r < 3; r++) if (r != i) { double f = A[r][i]/A[i][i]; for (int c = i; c < 4; c++) A[r][c] -= f*A[i][c]; } } return 1; }
static int spots(const M *m, int n, const uint8_t *in) { uint64_t a[64] = {0}, b[64] = {0}; int x = 0, y = 0; for (int i = 0; i < n; i++) if (in[i]) { a[(int)m[i].ry/6&63] |= 1ull<<((int)m[i].rx/6&63); b[(int)m[i].qy/6&63] |= 1ull<<((int)m[i].qx/6&63); }
  for (int i = 0; i < 64; i++) x += POP(a[i]), y += POP(b[i]); return x < y ? x : y; }
static void hams(const uint64_t *q, const uint64_t *r, int n, uint16_t *o) {   // one feature against n
#if defined(__ARM_NEON)
  uint8x16_t a = vld1q_u8((const uint8_t *)q), b = vld1q_u8((const uint8_t *)(q+2));
  for (int j = 0; j < n; j++) { uint8x16_t c = vcntq_u8(veorq_u8(a, vld1q_u8((const uint8_t *)(r+4*j)))), d = vcntq_u8(veorq_u8(b, vld1q_u8((const uint8_t *)(r+4*j+2)))); o[j] = vaddlvq_u8(vaddq_u8(c, d)); }
#else
  for (int j = 0; j < n; j++) o[j] = ham(q, r+4*j);
#endif
}
// Full comparison of two photos: best partner per feature, then the largest group that agrees on one position.
API int check(int nq, const uint64_t *q, const float *qk, int nr, const uint64_t *r, const float *rk, int maxd, float ratio, float tol, int guesses, float *T) {   // T: x,y of a -> x,y of b
  memset(T, 0, 6 * sizeof *T); if (nq < 4 || nr < 4) return 0; M *m = malloc(nq * sizeof *m); uint16_t *H = malloc(2*nr); int n = 0;
  for (int i = 0; i < nq; i++) { int d1 = 999, d2 = 999, b = 0; hams(q+4*i, r, nr, H); for (int j = 0; j < nr; j++) { int h = H[j]; if (h >= d2) continue; if (h < d1) { const float *u = rk+4*b, *v = rk+4*j; if (hypotf(u[0]-v[0], u[1]-v[1]) > 8) d2 = d1; d1 = h; b = j; } else if (h < d2) { const float *u = rk+4*b, *v = rk+4*j; if (hypotf(u[0]-v[0], u[1]-v[1]) > 8) d2 = h; } }
    if (d1 <= maxd && d1 < ratio*d2) { const float *a = qk+4*i, *c = rk+4*b; m[n++] = (M){a[0],a[1],a[2],a[3],c[0],c[1],c[2],c[3],d1}; } }
  qsort(m, n, sizeof *m, bydist);   // try the closest pairs as position guesses first
  free(H); int best = 0; float P6[6] = {0}; uint8_t *in = malloc(n+1), *bi = malloc(n+1);
  for (int h = 0; h < n && h < guesses; h++) { float s = m[h].rs/m[h].qs, an = m[h].ra-m[h].qa, co = s*cosf(an), si = s*sinf(an); int c = 0;
    for (int j = 0; j < n; j++) { float dx = m[j].qx-m[h].qx, dy = m[j].qy-m[h].qy, ex = m[h].rx+co*dx-si*dy-m[j].rx, ey = m[h].ry+si*dx+co*dy-m[j].ry, l = tol+.2f*s*sqrtf(dx*dx+dy*dy), sr = m[j].rs/m[j].qs/s;
      in[j] = ex*ex+ey*ey < l*l && sr > .55f && sr < 1.8f && fabsf(remainderf(m[j].ra-m[j].qa-an, 6.2831853f)) < .6f; c += in[j]; }
    if (c <= best || c < 4) continue;
    // refine with a stretch-and-skew fit, twice
    for (int it = 0; it < 2; it++) { double N[3][3] = {{0}}, X[3] = {0}, Y[3] = {0}; for (int j = 0; j < n; j++) if (in[j]) { double v[3] = {m[j].qx, m[j].qy, 1}; for (int a = 0; a < 3; a++) { X[a] += v[a]*m[j].rx; Y[a] += v[a]*m[j].ry; for (int b = 0; b < 3; b++) N[a][b] += v[a]*v[b]; } }
      double A[3][4], B[3][4]; for (int a = 0; a < 3; a++) { for (int b = 0; b < 3; b++) A[a][b] = B[a][b] = N[a][b]; A[a][3] = X[a]; B[a][3] = Y[a]; } if (!solve3(A) || !solve3(B)) { c = 0; break; }
      double p[6]; for (int a = 0; a < 3; a++) p[a] = A[a][3]/A[a][a], p[3+a] = B[a][3]/B[a][a]; double det = p[0]*p[4]-p[1]*p[3], nm = p[0]*p[0]+p[1]*p[1]+p[3]*p[3]+p[4]*p[4]; if (det < .02 || det > 50 || nm > 3.2*det) { c = 0; break; }
      float l = tol*(it ? 1.f : 1.6f)*fmaxf(1.f, sqrtf(det)); c = 0; for (int j = 0; j < n; j++) { float ex = p[0]*m[j].qx+p[1]*m[j].qy+p[2]-m[j].rx, ey = p[3]*m[j].qx+p[4]*m[j].qy+p[5]-m[j].ry; in[j] = ex*ex+ey*ey < l*l && fabsf(remainderf(m[j].ra-m[j].qa-an, 6.2831853f)) < .7f; c += in[j]; } if (c < 4) break; for (int a = 0; a < 6; a++) P6[a] = (float)p[a]; }
    if (c > best) { best = c; memcpy(bi, in, n); memcpy(T, P6, sizeof P6); } }
  int out = best >= 4 ? spots(m, n, bi) : 0; free(m); free(in); free(bi); return out; }
// Votes: each feature gives each image at most one vote, sorted into rough rotation x scale bins.
API int ix_shortlist(const Ix *x, int nq, const uint64_t *q, const float *qk, int nv, int maxd, int cap, int K, int self, int32_t *out, int32_t *votes) {
  int nt = 0, room = 1024; uint8_t *v = calloc((size_t)room*32, 1); int32_t *seen = calloc((size_t)x->nimg+1, 4), *last = malloc(4*(size_t)room), *tl = malloc(4*(size_t)room);   // seen[g] = slot + 1
  if (nv > nq) nv = nq;
  for (int i = 0; i < nv; i++) for (int t = 0; t < x->T; t++) { uint32_t k = key(x, q+4*i, t), a = x->st[t][k], b = x->st[t][k+1]; if (b-a > (uint32_t)cap) continue;
    for (; a < b; a++) { int r = x->id[t][a], g = x->img[r]; int z = seen[g]-1; if (g == self || (z >= 0 && last[z] == i)) continue; if (ham(q+4*i, x->d+4*(size_t)r) > maxd) continue;
      if (z < 0) { if (nt == room) { room *= 2; v = realloc(v, (size_t)room*32); memset(v+(size_t)nt*32, 0, (size_t)nt*32); last = realloc(last, 4*(size_t)room); tl = realloc(tl, 4*(size_t)room); } z = nt; tl[nt++] = g; seen[g] = nt; } last[z] = i;
      const float *p = qk+4*i, *R = x->kp+4*(size_t)r; int an = (int)(remainderf(R[3]-p[3], 6.2831853f)/6.2831853f*8+8.5f)&7, s = (int)floorf(log2f(R[2]/p[2])/1.0f+2.f); s = s < 0 ? 0 : s > 3 ? 3 : s; uint8_t *c = v+(size_t)z*32+s*8+an; if (*c < 255) ++*c; } }
  for (int i = 0; i < K; i++) out[i] = -1, votes[i] = 0;
  for (int i = 0; i < nt; i++) { int g = tl[i], m = 0; const uint8_t *c = v+(size_t)i*32; for (int s = 0; s < 4; s++) for (int a = 0; a < 8; a++) { int u = c[s*8+a]+c[s*8+((a+1)&7)]; if (s < 3) u += c[s*8+8+a]+c[s*8+8+((a+1)&7)]; if (u > m) m = u; }
    if (m < 2 || m <= votes[K-1]) continue; int j = K-1; while (j > 0 && votes[j-1] < m) { votes[j] = votes[j-1]; out[j] = out[j-1]; j--; } votes[j] = m; out[j] = g; }
  free(v); free(seen); free(last); free(tl); return nt; }
API void ix_check(const Ix *x, int nq, const uint64_t *q, const float *qk, int K, const int32_t *c, int maxd, float ratio, float tol, int guesses, const int32_t *votes, int minv, int32_t *score, float *T) {
  for (int i = 0; i < K; i++) score[i] = c[i] < 0 || (votes && votes[i] < minv) ? 0 : check(nq, q, qk, x->off[c[i]+1]-x->off[c[i]], x->d+4*(size_t)x->off[c[i]], x->kp+4*(size_t)x->off[c[i]], maxd, ratio, tol, guesses, T + 6*i); }
// Strongest corners shared over a G x G grid, strongest-first so a prefix is a good small set.
API int spread(int n, const float *xy, const float *resp, float w, float h, int G, int nf, int32_t *out) {
  int32_t cnt[256] = {0}, st[257] = {0}, *c = malloc(4*n+4), *o = malloc(4*n+4); int k = 0;
  for (int i = 0; i < n; i++) { int a = xy[2*i]*G/w, b = xy[2*i+1]*G/h; a = a < 0 ? 0 : a >= G ? G-1 : a; b = b < 0 ? 0 : b >= G ? G-1 : b; c[i] = b*G+a; cnt[c[i]]++; } for (int i = 0; i < G*G; i++) st[i+1] = st[i]+cnt[i];
  int p[256]; for (int i = 0; i < G*G; i++) p[i] = st[i]; for (int i = 0; i < n; i++) { int g = c[i], j = p[g]++; while (j > st[g] && resp[o[j-1]] < resp[i]) { o[j] = o[j-1]; j--; } o[j] = i; }
  for (int r = 0; k < nf; r++) { int any = 0; for (int g = 0; g < G*G && k < nf; g++) if (r < cnt[g]) { out[k++] = o[st[g]+r]; any = 1; } if (!any) break; } free(c); free(o); return k; }
// The k largest numbers in a row, best first, and every position at or above cut. Returns how many of those there are.
API int scan(int n, const float *s, int skip, float cut, int k, int32_t *near, int32_t *hits, int cap) {
  int h = 0, have = 0; float low = -2.f; float best[64]; if (k > 64) k = 64;
  for (int i = 0; i < n; i++) { float v = s[i]; if (v < cut && v <= low) continue; if (i == skip) continue; if (v >= cut) { if (h < cap) hits[h] = i; h++; }
    if (k > 0 && (have < k || v > low)) { int j = have < k ? have++ : k-1; while (j > 0 && best[j-1] < v) { best[j] = best[j-1]; near[j] = near[j-1]; j--; } best[j] = v; near[j] = i; if (have == k) low = best[k-1]; } }
  return h; }

static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_engine", "samepic matching engine", -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__engine(void) { return PyModule_Create(&mod); }
