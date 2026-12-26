// samepic matching engine. Level 2: features vote for candidate photos. Level 3: full check of each candidate.
// Built as a small Python extension, but called through ctypes so the GIL is released.
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#include <stddef.h>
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
static int spread(int n, const float *xy, const float *resp, float w, float h, int G, int nf, int32_t *out) {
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

// ---------------------------------------------------------------------------------------------------------
// JPEG at 1/8 size, for `flash`. A JPEG stores the average of every 8 x 8 block first, then its fine detail.
// This keeps the averages and skips the detail codes several at a time, without working out their values.
// Anything unusual returns 0, and the caller opens the file the normal way.
#define LK 12
typedef struct { int ok; int32_t top[18], off[17]; uint8_t val[256]; uint16_t one[1<<LK]; uint32_t many[1<<LK]; } Huff;   // one: length << 8 | symbol; many: bits | coefficients << 8 | end << 16
typedef struct { const uint8_t *p, *end; uint64_t buf; int n, pad; } Bits;
static inline uint64_t be64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8);
#if defined(_MSC_VER)
  return _byteswap_uint64(v);
#else
  return __builtin_bswap64(v);
#endif
}
static inline void fill(Bits *b) {   // at least 57 bits afterwards; zeros past the end, counted in pad
  if (b->end - b->p >= 8) { uint64_t v = be64(b->p); if (!((~v - 0x0101010101010101ull) & v & 0x8080808080808080ull)) { b->buf |= v >> b->n; b->p += (63 - b->n) >> 3; b->n |= 56; return; } }
  while (b->n <= 56) { uint64_t c = 0;
    if (b->p < b->end && *b->p != 0xFF) c = *b->p++;
    else if (b->end - b->p >= 2 && b->p[1] == 0) { c = 0xFF; b->p += 2; }
    else b->pad += 8;
    b->buf |= c << (56 - b->n); b->n += 8; } }
static inline void drop(Bits *b, int k) { b->buf <<= k; b->n -= k; }
static int huff(Huff *h, const uint8_t *cnt, const uint8_t *val, int total, int ac) {
  int code = 0, k = 0; memset(h->one, 0, sizeof h->one); memcpy(h->val, val, total);
  for (int l = 1; l <= 16; l++) { h->off[l] = k - code; for (int i = 0; i < cnt[l-1]; i++, k++, code++) { if (code >= 1<<l) return 0; if (l <= LK) for (int j = 0; j < 1<<(LK-l); j++) h->one[(code << (LK-l)) + j] = (uint16_t)(l << 8 | val[k]); }
    h->top[l] = cnt[l-1] ? code << (16-l) : 0; code <<= 1; }
  if (ac) for (int i = 0; i < 1<<LK; i++) { int bits = 0, adv = 0, end = 0;
    while (bits < LK) { int e = h->one[(i << bits) & ((1<<LK)-1)], l = e >> 8, r = e >> 4 & 15, z = e & 15; if (!l || bits+l > LK) break; if (!(e & 255)) { bits += l; end = 1; break; } if (!z && r != 15) break; bits += l+z; adv += r+1; }
    h->many[i] = (uint32_t)(bits | adv << 8 | end << 16); }
  return h->ok = 1; }
static inline int symbol(const Huff *h, Bits *b) {   // needs 16 bits; -1 if the code does not exist
  int e = h->one[b->buf >> (64-LK)]; if (e) { drop(b, e >> 8); return e & 255; }
  int c = (int)(b->buf >> 48); for (int l = LK+1; l <= 16; l++) if (c < h->top[l]) { int k = (c >> (16-l)) + h->off[l]; if (k < 0 || k > 255) return -1; drop(b, l); return h->val[k]; } return -1; }
static int turned(const uint8_t *b, int n) {   // orientation 1..8 from an Exif block
  if (n < 14 || memcmp(b, "Exif\0\0", 6)) return 0; b += 6; n -= 6; int le = b[0] == 'I';
#define U16(o) (le ? b[o] | b[(o)+1] << 8 : b[o] << 8 | b[(o)+1])
  uint32_t o = le ? (uint32_t)U16(4) | (uint32_t)U16(6) << 16 : (uint32_t)U16(4) << 16 | (uint32_t)U16(6); if (o > (uint32_t)n - 2) return 0; int c = U16(o); o += 2;
  for (; c-- > 0 && o + 12 <= (uint32_t)n; o += 12) if (U16(o) == 0x112) { int v = U16(o+8); return v >= 1 && v <= 8 ? v : 0; } return 0; }
#undef U16
API int jpeg8_room(void) { return (int)(8*sizeof(Huff)); }
API int jpeg8(const uint8_t *b, int64_t len, uint8_t *out, int cap, int32_t *info, void *room) {   // info: width, height, orientation. 1 done, 0 not for us, -1 out too small
  if (len < 4 || b[0] != 0xFF || b[1] != 0xD8) return 0; const uint8_t *p = b+2, *end = b+len; Huff *h = room; int done = 0; for (int i = 0; i < 8; i++) h[i].ok = 0;
  int quant[4] = {0}, W = 0, H = 0, nf = 0, prog = 0, every = 0, id[3] = {0}, fh[3] = {0}, fv[3] = {0}, fq[3] = {0}; info[2] = 1;
  while (end-p >= 4) { if (p[0] != 0xFF) goto out; if (p[1] == 0xFF) { p++; continue; } int m = p[1], l = p[2] << 8 | p[3]; if (l < 2 || end-p < l+2) goto out; const uint8_t *q = p+4, *e = p+2+l; p = e;
    if (m == 0xDB) while (q < e) { int w = *q >> 4, t = *q & 15; if (t > 3 || w > 1 || e-q < 1+64*(w+1)) goto out; quant[t] = w ? q[1] << 8 | q[2] : q[1]; q += 1+64*(w+1); }
    else if (m == 0xC4) while (q < e) { if (e-q < 17) goto out; int t = *q & 15, ac = *q >> 4, n = 0; for (int i = 1; i <= 16; i++) n += q[i]; if (t > 3 || ac > 1 || n > 256 || e-q < 17+n || !huff(h+ac*4+t, q+1, q+17, n, ac)) goto out; q += 17+n; }
    else if (m == 0xDD) { if (e-q < 2) goto out; every = q[0] << 8 | q[1]; }
    else if (m == 0xE1) { int t = turned(q, (int)(e-q)); if (t) info[2] = t; }
    else if (m == 0xEE) { if (e-q >= 12 && !memcmp(q, "Adobe", 5) && q[11] != 1) goto out; }
    else if (m == 0xC0 || m == 0xC1 || m == 0xC2) { if (nf || e-q < 6 || q[0] != 8) goto out; prog = m == 0xC2; H = q[1] << 8 | q[2]; W = q[3] << 8 | q[4]; nf = q[5]; if ((nf != 1 && nf != 3) || e-q < 6+3*nf || !W || !H) goto out;
      for (int i = 0; i < nf; i++) { id[i] = q[6+3*i]; fh[i] = q[7+3*i] >> 4; fv[i] = q[7+3*i] & 15; fq[i] = q[8+3*i]; if (!fh[i] || !fv[i] || fh[i] > 4 || fv[i] > 4 || fq[i] > 3 || fh[i] > fh[0] || fv[i] > fv[0]) goto out; }
      if (nf == 3 && id[0] == 'R' && id[1] == 'G' && id[2] == 'B') goto out; }
    else if (m == 0xDA) { if (!nf || e-q < 1) goto out; int ns = q[0], c[3], dc[3], ac[3], pred[3] = {0}; if (ns < 1 || ns > nf || e-q < 4+2*ns) goto out;
      for (int i = 0; i < ns; i++) { c[i] = -1; for (int j = 0; j < nf; j++) if (id[j] == q[1+2*i]) { c[i] = j; break; } dc[i] = q[2+2*i] >> 4; ac[i] = q[2+2*i] & 15; if (c[i] < 0 || dc[i] > 3 || ac[i] > 3 || !h[dc[i]].ok || (!prog && !h[4+ac[i]].ok)) goto out; }
      q += 1+2*ns; int shift = prog ? q[2] & 15 : 0; if (c[0] != 0 || !quant[fq[0]] || shift > 13 || (prog ? q[0] || q[1] || q[2] >> 4 : q[0] || q[1] != 63)) goto out; for (int i = 1; i < ns; i++) if (c[i] == 0) goto out;
      int w = (W+7)/8, hh = (H+7)/8; info[0] = w; info[1] = hh; if ((int64_t)w*hh > cap) { done = -1; goto out; }
      int bh = ns > 1 ? fh[0] : 1, bv = ns > 1 ? fv[0] : 1, mw = (w+bh-1)/bh, mh = (hh+bv-1)/bv, Q = quant[fq[0]], left = every; Bits z = {p, end, 0, 0, 0};
      for (int my = 0; my < mh; my++) for (int mx = 0; mx < mw; mx++) {
        if (every && !left--) { if (z.n < z.pad || end-z.p < 2 || z.p[0] != 0xFF || (z.p[1] & 0xF8) != 0xD0) goto out; z.p += 2; z.buf = 0; z.n = z.pad = 0; memset(pred, 0, sizeof pred); left = every-1; }
        for (int i = 0; i < ns; i++) { int nb = ns > 1 ? fh[c[i]]*fv[c[i]] : 1; const Huff *D = h+dc[i], *A = h+4+ac[i];
          for (int j = 0; j < nb; j++) { if (z.n < 32) fill(&z); int s = symbol(D, &z); if (s < 0 || s > 15) goto out; if (s) { int v = (int)(z.buf >> (64-s)); drop(&z, s); pred[i] += v < 1<<(s-1) ? v-(1<<s)+1 : v; if (pred[i] > 1<<20 || pred[i] < -(1<<20)) goto out; }
            if (i == 0) { int x = mx*bh+j%bh, y = my*bv+j/bh; if (x < w && y < hh) { int64_t v = (((int64_t)pred[0]*(1<<shift)*Q+4) >> 3)+128; out[(size_t)y*w+x] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); } }
            if (!prog) for (int k = 1; k < 64;) {   // one fill always covers two steps of at most 27 bits, so there is no "enough bits?" test to mispredict
              fill(&z); uint32_t t = A->many[z.buf >> (64-LK)]; int adv = t >> 8 & 255;
              if (t && k+adv < 64) { drop(&z, t & 255); if (t >> 16) break; k += adv; t = A->many[z.buf >> (64-LK)]; adv = t >> 8 & 255; if (t && k+adv < 64) { drop(&z, t & 255); if (t >> 16) break; k += adv; continue; } fill(&z); }
              s = symbol(A, &z); if (s < 0) goto out; if (!s) break; if (!(s & 15) && s != 0xF0) goto out; drop(&z, s & 15); k += (s >> 4)+1; if (k > 64) goto out; } } }
        if (z.n < z.pad) goto out; }
      done = 1; goto out; }
    else if ((m >= 0xC3 && m <= 0xCF && m != 0xC8 && m != 0xCC) || m == 0xD8 || m == 0xD9 || m == 0xCC) goto out; }
out: return done; }

// ---------------------------------------------------------------------------------------------------------
// The very small network behind `flash`: a 64 x 64 grey picture in, 64 numbers out. Plain loops, channels last.
#if defined(_MSC_VER)
#define RS __restrict
#else
#define RS restrict
#endif
enum { NA = 16, NB = 32, NC = 64, NOUT = 64 };
typedef struct { float in[34*34*NC], t[32*32*NC], x[32*32*NC], y[32*32*NC]; } Net;
static void deep(const float *RS x, int s, int c, int step, const float *RS w, float *RS pad, float *RS o) {   // 3 x 3 per channel, then drop negatives; w: 9 taps, bias
  int S = s+2; memset(pad, 0, sizeof(float)*(size_t)S*S*c); for (int y = 0; y < s; y++) memcpy(pad+((size_t)(y+1)*S+1)*c, x+(size_t)y*s*c, sizeof(float)*(size_t)s*c);
  const float *b = w+9*c; for (int y = 0; y < s; y += step) for (int i = 0; i < s; i += step, o += c) { const float *p = pad+((size_t)y*S+i)*c, *q = p+(size_t)S*c, *r = q+(size_t)S*c;
    for (int k = 0; k < c; k++) { float v = b[k]+w[k]*p[k]+w[c+k]*p[c+k]+w[2*c+k]*p[2*c+k]+w[3*c+k]*q[k]+w[4*c+k]*q[c+k]+w[5*c+k]*q[2*c+k]+w[6*c+k]*r[k]+w[7*c+k]*r[c+k]+w[8*c+k]*r[2*c+k]; o[k] = v > 0 ? v : 0; } } }
static void mix(const float *RS x, int n, int ci, int co, const float *RS w, float *RS o) {   // every input channel to every output channel, then drop negatives; w: ci rows of co, bias
  const float *b = w+(size_t)ci*co; for (int i = 0; i < n; i++, x += ci, o += co) { float a[NC]; for (int k = 0; k < co; k++) a[k] = b[k];
    for (int j = 0; j < ci; j += 4) { const float *u = w+(size_t)j*co; float p = x[j], q = x[j+1], r = x[j+2], s = x[j+3]; for (int k = 0; k < co; k++) a[k] += p*u[k]+q*u[co+k]+r*u[2*co+k]+s*u[3*co+k]; }
    for (int k = 0; k < co; k++) o[k] = a[k] > 0 ? a[k] : 0; } }
static const float *block(float *x, int s, int ci, int co, int step, const float *w, Net *z) {
  int n = s/step; deep(x, s, ci, step, w, z->in, z->t); w += 10*ci; mix(z->t, n*n, ci, co, w, z->y); w += (size_t)(ci+1)*co;
  if (step == 1) for (int i = 0; i < n*n*co; i++) x[i] += z->y[i]; else memcpy(x, z->y, sizeof(float)*(size_t)n*n*co); return w; }
API int net_room(void) { return (int)sizeof(Net); }
API int net_size(void) { return 10*NA + 10*NA+(NA+1)*NB + 10*NB+(NB+1)*NB + 10*NB+(NB+1)*NC + 2*(10*NC+(NC+1)*NC) + (5*NC+1)*NOUT; }
static void net(const float *g, const float *w, Net *z, float *out) {   // g: 64 x 64, already evened out
  float pad[66*66] = {0}; for (int y = 0; y < 64; y++) memcpy(pad+(y+1)*66+1, g+y*64, 64*sizeof(float));
  float *o = z->x; for (int y = 0; y < 64; y += 2) for (int i = 0; i < 64; i += 2, o += NA) { const float *p = pad+y*66+i; float a[NA]; for (int k = 0; k < NA; k++) a[k] = w[9*NA+k];
    for (int t = 0; t < 9; t++) { float v = p[t/3*66+t%3]; for (int k = 0; k < NA; k++) a[k] += v*w[t*NA+k]; } for (int k = 0; k < NA; k++) o[k] = a[k] > 0 ? a[k] : 0; }
  w += 10*NA; w = block(z->x, 32, NA, NB, 2, w, z); w = block(z->x, 16, NB, NB, 1, w, z); w = block(z->x, 16, NB, NC, 2, w, z); w = block(z->x, 8, NC, NC, 1, w, z); w = block(z->x, 8, NC, NC, 1, w, z);
  float q[4][NC] = {{0}}, m[5*NC]; for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) { const float *v = z->x+(y*8+x)*NC; float *t = q[y/4*2+x/4]; for (int k = 0; k < NC; k++) { float u = v[k] > 1e-4f ? v[k] : 1e-4f; t[k] += u*u*u; } }
  for (int k = 0; k < NC; k++) { m[k] = cbrtf((q[0][k]+q[1][k]+q[2][k]+q[3][k])/64); for (int i = 0; i < 4; i++) m[NC+4*k+i] = cbrtf(q[i][k]/16); }
  float s = 0; for (int k = 0; k < NOUT; k++) out[k] = w[5*NC*NOUT+k]; for (int i = 0; i < 5*NC; i++) for (int k = 0; k < NOUT; k++) out[k] += m[i]*w[i*NOUT+k];
  for (int k = 0; k < NOUT; k++) s += out[k]*out[k]; s = 1/sqrtf(s > 1e-12f ? s : 1e-12f); for (int k = 0; k < NOUT; k++) out[k] *= s; }
static void squash(const uint8_t *g, int w, int h, int turn, float *o) {   // any size to 64 x 64: every new pixel is the average of the area it covers
  float row[64*64] = {0}; double fx = w/64., fy = h/64.; int a[64], n[64]; float first[64], last[64];
  for (int x = 0; x < 64; x++) { double l = x*fx, r = l+fx; a[x] = (int)l; int e = (int)ceil(r-1e-9); if (e > w) e = w; n[x] = e-a[x]; first[x] = (float)((a[x]+1 < r ? a[x]+1 : r)-l); last[x] = (float)(r-(e-1)); }
  for (int y = 0; y < 64; y++) { double t = y*fy, b = t+fy; int e = (int)ceil(b-1e-9); if (e > h) e = h; for (int i = (int)t; i < e; i++) { float k = (float)((i+1 < b ? i+1 : b)-(i > t ? i : t)); const uint8_t *p = g+(size_t)i*w;
      for (int x = 0; x < 64; x++) { const uint8_t *q = p+a[x]; float v; if (n[x] == 1) v = first[x]*q[0]; else { int s = 0; for (int j = 1; j < n[x]-1; j++) s += q[j]; v = first[x]*q[0]+s+last[x]*q[n[x]-1]; } row[y*64+x] += k*v; } } }
  float c = (float)(1/(fx*fy*255)); for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) { int i = y, j = x, X = 63-x, Y = 63-y;
    switch (turn) { case 2: j = X; break; case 3: i = Y; j = X; break; case 4: i = Y; break; case 5: i = x; j = y; break; case 6: i = X; j = y; break; case 7: i = X; j = Y; break; case 8: i = x; j = Y; break; }
    o[y*64+x] = c*row[i*64+j]; } }
static void soften(const float *in, float *out) {   // 32 x 32, average of 5 x 5, edges repeated
  float t[32*32]; for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) { float s = 0; for (int i = -2; i <= 2; i++) { int k = x+i; s += in[y*32+(k < 0 ? 0 : k > 31 ? 31 : k)]; } t[y*32+x] = s; }
  for (int y = 0; y < 32; y++) { const float *r[5]; for (int i = -2; i <= 2; i++) { int k = y+i; r[i+2] = t+32*(k < 0 ? 0 : k > 31 ? 31 : k); } for (int x = 0; x < 32; x++) out[y*32+x] = (r[0][x]+r[1][x]+r[2][x]+r[3][x]+r[4][x])/25; } }
static void details(const float *x, int8_t *out) {   // what is left at 32 x 32 without the smooth parts, with strong spots held back
  float s[1024], b[1024], c[1024]; double v = 0, m = 0; for (int y = 0; y < 32; y++) for (int i = 0; i < 32; i++) { const float *p = x+y*128+i*2; s[y*32+i] = (p[0]+p[1]+p[64]+p[65])/4; }
  soften(s, b); soften(b, c); for (int i = 0; i < 1024; i++) { s[i] -= c[i]; m += s[i]; v += s[i]*s[i]; } m /= 1024; float k = (float)(1/(sqrt(fmax(0, v/1024-m*m))+.02)); m = 0;
  for (int i = 0; i < 1024; i++) { s[i] *= k; s[i] /= 1+fabsf(s[i]); m += s[i]; } m /= 1024; for (int i = 0; i < 1024; i++) { float q = (s[i]-(float)m)*100; out[i] = (int8_t)(q > 127 ? 127 : q < -127 ? -127 : lrintf(q)); } }
API int flash_grey(const uint8_t *g, int w, int h, int turn, const float *weights, void *room, float *out, int8_t *fine) {   // 1 done, 2 nothing in the picture
  float x[64*64]; double m = 0, s = 0; squash(g, w, h, turn, x); for (int i = 0; i < 4096; i++) m += x[i]; m /= 4096; for (int i = 0; i < 4096; i++) s += (x[i]-m)*(x[i]-m); s = sqrt(s/4095);
  float k = (float)(1/(s+.05)); for (int i = 0; i < 4096; i++) x[i] = (x[i]-(float)m)*k; details(x, fine); net(x, weights, room, out); return s < 6/255. ? 2 : 1; }
#include <stdio.h>
#if defined(_WIN32)
typedef wchar_t Path; static FILE *open_(const Path *p) { return _wfopen(p, L"rb"); }
#else
typedef char Path; static FILE *open_(const Path *p) { return fopen(p, "rb"); }
#endif
// A batch of JPEG files, from disk to fingerprints. done[i]: 1 yes, 2 nothing in the picture, 0 open it the normal way.
API void flash_files(const Path *const *path, int n, const float *weights, float *out, int8_t *fine, uint8_t *done) {
  size_t room = 1<<20; int cap = 1<<18; uint8_t *f = malloc(room), *g = malloc((size_t)cap); Huff *h = malloc(8*sizeof *h); Net *z = malloc(sizeof *z); memset(done, 0, (size_t)n);
  if (f && g && h && z) for (int i = 0; i < n; i++) { FILE *in = open_(path[i]); if (!in) continue; setvbuf(in, NULL, _IONBF, 0); size_t len = 0, got; int32_t info[3]; int bad = 0;
    while ((got = fread(f+len, 1, room-len, in)) > 0) { len += got; if (len >= 2 && (f[0] != 0xFF || f[1] != 0xD8)) { bad = 1; break; } if (len == room) { uint8_t *q = room < (size_t)1<<30 ? realloc(f, room*2) : NULL; if (!q) { bad = 1; break; } f = q; room *= 2; } }
    fclose(in); if (bad) continue; int r = jpeg8(f, (int64_t)len, g, cap, info, h);
    if (r < 0) { int want = info[0]*info[1]; uint8_t *q = realloc(g, (size_t)want); if (!q) continue; g = q; cap = want; r = jpeg8(f, (int64_t)len, g, cap, info, h); }
    if (r > 0 && info[0] >= 32 && info[1] >= 32) done[i] = (uint8_t)flash_grey(g, info[0], info[1], info[2], weights, z, out+(size_t)i*NOUT, fine+(size_t)i*1024); }
  free(f); free(g); free(h); free(z); }

// ---------------------------------------------------------------------------------------------------------
// Opening pictures for the other modes: everything around OpenCV's decoder and network, so that Python's lock is rarely needed.
API int jpeg_side(const uint8_t *b, int64_t n) {   // longest edge from a JPEG header, without decoding it; 0 if unknown
  if (n < 2 || b[0] != 0xFF || b[1] != 0xD8) return 0;
  for (int64_t i = 2; i+9 < n;) { if (b[i] != 0xFF) return 0; int m = b[i+1]; if (m == 0xFF) { i++; continue; }
    if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) { int h = b[i+5] << 8 | b[i+6], w = b[i+7] << 8 | b[i+8]; return h > w ? h : w; }
    i += 2+(b[i+2] << 8 | b[i+3]); } return 0; }
// Several whole files, one after the other in buf. Returns how many were dealt with before it was full. len -1: open that one the normal way.
API int read_files(const Path *const *path, int n, uint8_t *buf, int64_t cap, int64_t *len, int32_t *side) {
  int64_t at = 0; for (int i = 0; i < n; i++) { len[i] = -1; side[i] = 0; FILE *in = open_(path[i]); if (!in) continue; setvbuf(in, NULL, _IONBF, 0);
    int64_t size = fseek(in, 0, SEEK_END) ? -1 : (int64_t)ftell(in); if (size > cap-at && size <= cap) { fclose(in); return i; }
    if (size > 0 && size <= cap && !fseek(in, 0, SEEK_SET) && (int64_t)fread(buf+at, 1, (size_t)size, in) == size) { len[i] = size; side[i] = jpeg_side(buf+at, size); at += size; }
    fclose(in); } return n; }
typedef struct { int from, n; float first, mid, last; } Span;   // the source pixels under one new pixel, and their weights
static void spans(int s, int d, double k, Span *o) { for (int i = 0; i < d; i++) { double l = i*k, r = l+k, c = k < s-l ? k : s-l; int a = (int)ceil(l), b = (int)floor(r); if (b > s-1) b = s-1; if (a > b) a = b;
    int pre = a-l > 1e-3, post = r-b > 1e-3; double e = r-b < 1 ? r-b : 1; if (e > c) e = c; o[i].from = a-pre; o[i].n = b-a+pre+post; o[i].mid = (float)(1/c); o[i].first = pre ? (float)((a-l)/c) : o[i].mid; o[i].last = post ? (float)(e/c) : o[i].mid; if (post && b == a && !pre) o[i].first = o[i].last; } }
static inline uint8_t near8(float v) { int i = (int)lrintf(v); return (uint8_t)(i < 0 ? 0 : i > 255 ? 255 : i); }
API int shrink(const uint8_t *RS g, int w, int h, int W, int H, uint8_t *RS out) {   // shrink by averaging, like OpenCV's INTER_AREA; 0 if it does not shrink both ways
  if (W < 1 || H < 1 || W > w || H > h) return 0; if (W == w && H == h) { memcpy(out, g, (size_t)w*h); return 1; }
  double kx = 1/((double)W/w), ky = 1/((double)H/h); int ix = (int)lrint(kx), iy = (int)lrint(ky);
  if (fabs(kx-ix) < 2.3e-16 && fabs(ky-iy) < 2.3e-16) { float k = 1.f/(ix*iy);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { int t = 0; for (int j = 0; j < iy; j++) { const uint8_t *p = g+(size_t)(y*iy+j)*w+(size_t)x*ix; for (int i = 0; i < ix; i++) t += p[i]; }
      *out++ = ix == 2 && iy == 2 ? (uint8_t)((t+2) >> 2) : near8(t*k); }
    return 1; }
  Span *X = malloc(sizeof(Span)*((size_t)W+H)), *Y = X+W; float *row = malloc(sizeof(float)*2*(size_t)W), *sum = row+W; if (!X || !row) { free(X); free(row); return 0; } spans(w, W, kx, X); spans(h, H, ky, Y);
  for (int y = 0; y < H; y++, out += W) { const Span *v = Y+y;
    for (int j = 0; j < v->n; j++) { const uint8_t *p = g+(size_t)(v->from+j)*w; float b = !j ? v->first : j < v->n-1 ? v->mid : v->last;
      for (int x = 0; x < W; x++) { const Span *u = X+x; const uint8_t *q = p+u->from; float a = q[0]*u->first; int m = u->n-1; if (m > 0) { for (int i = 1; i < m; i++) a += q[i]*u->mid; a += q[m]*u->last; } row[x] = a; }
      if (j) for (int x = 0; x < W; x++) sum[x] += b*row[x]; else for (int x = 0; x < W; x++) sum[x] = b*row[x]; }
    for (int x = 0; x < W; x++) out[x] = near8(sum[x]); }
  free(X); free(row); return 1; }
API int look(const uint8_t *g, int w, int h, int t, uint8_t *thumb, int s, float *x, double *contrast) {   // t x t thumb, s x s for the network, contrast; 0 if too narrow
  uint64_t a = 0, b = 0; for (int y = 0; y < h; y++) { uint32_t c = 0, d = 0; const uint8_t *p = g+(size_t)y*w; for (int i = 0; i < w; i++) { c += p[i]; d += (uint32_t)p[i]*p[i]; } a += c; b += d; }
  double k = 1/((double)w*h), m = a*k, v = b*k-m*m; *contrast = sqrt(v > 0 ? v : 0);
  if (w < s || h < s || w < t || h < t) return 0; uint8_t *u = malloc((size_t)s*s); int ok = u && shrink(g, w, h, t, t, thumb) && shrink(g, w, h, s, s, u);
  if (ok) for (int i = 0; i < s*s; i++) x[i] = u[i]/255.f; free(u); return ok; }

// ---------------------------------------------------------------------------------------------------------
// Features: ORB, giving the same points and descriptions as OpenCV's, in one call that never holds Python's lock.
// 16 numbers at a time. Spelled out because not every compiler works this out by itself.
#if defined(__ARM_NEON)
typedef uint8x16_t V;
#define LD(p) vld1q_u8(p)
#define ST(p, a) vst1q_u8(p, a)
#define LESS(a, b) vqsubq_u8(a, b)   // a-b, but never below 0
#define MIN(a, b) vminq_u8(a, b)
#define MAX(a, b) vmaxq_u8(a, b)
#define ALL(x) vdupq_n_u8(x)
#elif defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
typedef __m128i V;
#define LD(p) _mm_loadu_si128((const __m128i *)(p))
#define ST(p, a) _mm_storeu_si128((__m128i *)(p), a)
#define LESS(a, b) _mm_subs_epu8(a, b)
#define MIN(a, b) _mm_min_epu8(a, b)
#define MAX(a, b) _mm_max_epu8(a, b)
#define ALL(x) _mm_set1_epi8((char)(x))
#else
typedef struct { uint8_t a[16]; } V;
#define EACH(e) V o; for (int i = 0; i < 16; i++) o.a[i] = (uint8_t)(e); return o
static V LD(const uint8_t *p) { V o; memcpy(&o, p, 16); return o; }
static void ST(uint8_t *p, V a) { memcpy(p, &a, 16); }
static V LESS(V a, V b) { EACH(a.a[i] > b.a[i] ? a.a[i]-b.a[i] : 0); }
static V MIN(V a, V b) { EACH(a.a[i] < b.a[i] ? a.a[i] : b.a[i]); }
static V MAX(V a, V b) { EACH(a.a[i] > b.a[i] ? a.a[i] : b.a[i]); }
static V ALL(int x) { EACH(x); }
#endif
enum { LV = 8, PAD = 32, EDGE = 15, SIDE = 2048 };   // levels, spare pixels round each, how near the edge a point may be, longest side taken
typedef struct { int x, y, l; float r; } Pt;
typedef struct { uint8_t *im, *soft; int w, h, s; } Level;
static float kth(float *a, int n, int k) {   // the k-th largest
  int l = 0, r = n-1; while (l < r) { float p = a[(l+r)/2]; int i = l, j = r; while (i <= j) { while (a[i] > p) i++; while (a[j] < p) j--; if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } } if (k <= j) r = j; else if (k >= i) l = i; else break; } return a[k]; }
static void mirror(uint8_t *a, int w, int h, int s) {   // continue the picture past its edges
  for (int y = 0; y < h; y++) { uint8_t *r = a+(size_t)y*s; for (int i = 1; i <= PAD; i++) { r[-i] = r[i < w ? i : w-1]; r[w-1+i] = r[w-1-i > 0 ? w-1-i : 0]; } }
  uint8_t *t = a-PAD; for (int i = 1; i <= PAD; i++) { memcpy(t-(ptrdiff_t)i*s, t+(ptrdiff_t)(i < h ? i : h-1)*s, (size_t)s); memcpy(t+(ptrdiff_t)(h-1+i)*s, t+(ptrdiff_t)(h-1-i > 0 ? h-1-i : 0)*s, (size_t)s); } }
static void smaller(const Level *a, Level *b) {
  int xi[SIDE], W = b->w, H = b->h, have[2] = {-1, -1}; uint16_t xf[SIDE], r[2][SIDE]; double fx = (double)a->w/W, fy = (double)a->h/H;
  for (int x = 0; x < W; x++) { double v = (x+.5)*fx-.5; v = v < 0 ? 0 : v; int i = (int)v; i = i > a->w-2 ? a->w-2 : i; int f = (int)lrint((v-i)*256); xi[x] = i; xf[x] = (uint16_t)(f > 256 ? 256 : f); }
  for (int y = 0; y < H; y++) { double v = (y+.5)*fy-.5; v = v < 0 ? 0 : v; int i = (int)v; i = i > a->h-2 ? a->h-2 : i; int f = (int)lrint((v-i)*256); f = f > 256 ? 256 : f;
    for (int k = i; k < i+2; k++) if (have[k&1] != k) { const uint8_t *p = a->im+(size_t)k*a->s; uint16_t *t = r[k&1]; for (int x = 0; x < W; x++) t[x] = (uint16_t)(p[xi[x]]*(256-xf[x])+p[xi[x]+1]*xf[x]); have[k&1] = k; }
    const uint16_t *p = r[i&1], *q = r[(i+1)&1]; uint8_t *d = b->im+(size_t)y*b->s; for (int x = 0; x < W; x++) d[x] = (uint8_t)(((uint32_t)p[x]*(uint32_t)(256-f)+(uint32_t)q[x]*(uint32_t)f+32768) >> 16); } }
static void across(const uint8_t *RS p, int s, uint16_t *RS u, int n) { for (int x = 0; x < n; x++) u[x] = (uint16_t)(56*p[x]+49*(p[x-s]+p[x+s])+34*(p[x-2*s]+p[x+2*s])+17*(p[x-3*s]+p[x+3*s])); }
static void along(const uint16_t *RS u, uint8_t *RS d, int n) { for (int x = 3; x < n-3; x++) d[x] = (uint8_t)((56u*u[x]+49u*(u[x-1]+u[x+1])+34u*(u[x-2]+u[x+2])+17u*(u[x-3]+u[x+3])+32768u) >> 16); }
static void soften7(const Level *a) {   // 7 x 7, sigma 2, a little past the edges
  uint16_t t[SIDE+40]; for (int y = -20; y < a->h+20; y++) { ptrdiff_t o = (ptrdiff_t)y*a->s-20; across(a->im+o, a->s, t, a->w+40); along(t, a->soft+o, a->w+40); } }
static V nine(const V *d) {   // the weakest of 9 neighbours on the ring, for the best place to start
  V m[24], u = ALL(0); for (int k = 0; k < 24; k++) m[k] = MIN(d[k], d[k+1]); for (int k = 0; k < 22; k++) m[k] = MIN(m[k], m[k+2]); for (int k = 0; k < 16; k++) u = MAX(u, MIN(MIN(m[k], m[k+4]), d[k+8])); return u; }
static int corners(const Level *a, int T, uint8_t *sc, Pt *out, int l) {   // FAST: 9 of the 16 pixels on a ring all lighter or all darker; keeps the strongest of each 3 x 3
  static const int8_t R[16][2] = {{0,3},{1,3},{2,2},{3,1},{3,0},{3,-1},{2,-2},{1,-3},{0,-3},{-1,-3},{-2,-2},{-3,-1},{-3,0},{-3,1},{-2,2},{-1,3}};
  ptrdiff_t of[16]; int n = 0, w = a->w, m = w-2*EDGE+2; uint8_t line[SIDE+16]; V one = ALL(1), least = ALL(T); for (int k = 0; k < 16; k++) of[k] = R[k][0]+(ptrdiff_t)R[k][1]*a->s;
  for (int y = EDGE-1; y < a->h-EDGE+1; y++) { const uint8_t *c = a->im+(size_t)y*a->s+EDGE-1; for (int x = 0; x < m; x += 16, c += 16) { V v = LD(c), up[25], dn[25]; for (int k = 0; k < 16; k++) { V p = LD(c+of[k]); up[k] = LESS(p, v); dn[k] = LESS(v, p); }
      for (int k = 16; k < 25; k++) up[k] = up[k-16], dn[k] = dn[k-16]; ST(line+x, LESS(MAX(MAX(nine(up), nine(dn)), least), one)); } memcpy(sc+(size_t)y*w+EDGE-1, line, (size_t)m); }
  m = w-2*EDGE; for (int y = EDGE; y < a->h-EDGE; y++) { const uint8_t *r = sc+(size_t)y*w+EDGE; for (int x = 0; x < m; x += 16) { const uint8_t *c = r+x, *p = c-w, *q = c+w;
      V o = MAX(MAX(MAX(LD(p-1), LD(p)), MAX(LD(p+1), LD(c-1))), MAX(MAX(LD(c+1), LD(q-1)), MAX(LD(q), LD(q+1)))); uint8_t yes[16]; uint64_t z[2]; ST(yes, LESS(LD(c), o)); memcpy(z, yes, 16); if (!(z[0]|z[1])) continue;
      for (int i = 0; i < 16 && x+i < m; i++) if (yes[i]) out[n++] = (Pt){EDGE+x+i, y, l, (float)c[i]}; } } return n; }
static float harris(const uint8_t *p, int s) {
  int a = 0, b = 0, c = 0; for (int y = -3; y <= 3; y++) { const uint8_t *q = p+(ptrdiff_t)y*s-3; for (int x = 0; x < 7; x++) { int ix = (q[x+1]-q[x-1])*2+(q[x+1-s]-q[x-1-s])+(q[x+1+s]-q[x-1+s]), iy = (q[x+s]-q[x-s])*2+(q[x+s-1]-q[x-s-1])+(q[x+s+1]-q[x-s+1]); a += ix*ix; b += iy*iy; c += ix*iy; } }
  float k = 1.f/(4*7*255.f), A = (float)a, B = (float)b, C = (float)c; return (A*B-C*C-.04f*(A+B)*(A+B))*k*k*k*k; }
static float facing(const uint8_t *p, int s) {   // which way the brightness leans
  static const int U[16] = {15,15,15,15,14,14,14,13,13,12,11,10,9,8,6,3}; int mx = 0, my = 0; for (int x = -15; x <= 15; x++) mx += x*p[x];
  for (int v = 1; v <= 15; v++) { int t = 0, m = 0; const uint8_t *a = p+(ptrdiff_t)v*s, *b = p-(ptrdiff_t)v*s; for (int x = -U[v]; x <= U[v]; x++) { t += a[x]-b[x]; m += x*(a[x]+b[x]); } my += v*t; mx += m; } float r = atan2f((float)my, (float)mx); return r < 0 ? r+6.2831853f : r; }
// The 256 pairs of points ORB compares. From OpenCV, see LICENSE-ORB.txt.
static const int8_t PAIRS[256][4] = {
  {8,-3,9,5}, {4,2,7,-12}, {-11,9,-8,2}, {7,-12,12,-13}, {2,-13,2,12}, {1,-7,1,6}, {-2,-10,-2,-4}, {-13,-13,-11,-8}, {-13,-3,-12,-9}, {10,4,11,9}, {-13,-8,-8,-9},
  {-11,7,-9,12}, {7,7,12,6}, {-4,-5,-3,0}, {-13,2,-12,-3}, {-9,0,-7,5}, {12,-6,12,-1}, {-3,6,-2,12}, {-6,-13,-4,-8}, {11,-13,12,-8}, {4,7,5,1}, {5,-3,10,-3}, {3,-7,6,12},
  {-8,-7,-6,-2}, {-2,11,-1,-10}, {-13,12,-8,10}, {-7,3,-5,-3}, {-4,2,-3,7}, {-10,-12,-6,11}, {5,-12,6,-7}, {5,-6,7,-1}, {1,0,4,-5}, {9,11,11,-13}, {4,7,4,12}, {2,-1,4,4},
  {-4,-12,-2,7}, {-8,-5,-7,-10}, {4,11,9,12}, {0,-8,1,-13}, {-13,-2,-8,2}, {-3,-2,-2,3}, {-6,9,-4,-9}, {8,12,10,7}, {0,9,1,3}, {7,-5,11,-10}, {-13,-6,-11,0}, {10,7,12,1},
  {-6,-3,-6,12}, {10,-9,12,-4}, {-13,8,-8,-12}, {-13,0,-8,-4}, {3,3,7,8}, {5,7,10,-7}, {-1,7,1,-12}, {3,-10,5,6}, {2,-4,3,-10}, {-13,0,-13,5}, {-13,-7,-12,12},
  {-13,3,-11,8}, {-7,12,-4,7}, {6,-10,12,8}, {-9,-1,-7,-6}, {-2,-5,0,12}, {-12,5,-7,5}, {3,-10,8,-13}, {-7,-7,-4,5}, {-3,-2,-1,-7}, {2,9,5,-11}, {-11,-13,-5,-13},
  {-1,6,0,-1}, {5,-3,5,2}, {-4,-13,-4,12}, {-9,-6,-9,6}, {-12,-10,-8,-4}, {10,2,12,-3}, {7,12,12,12}, {-7,-13,-6,5}, {-4,9,-3,4}, {7,-1,12,2}, {-7,6,-5,1}, {-13,11,-12,5},
  {-3,7,-2,-6}, {7,-8,12,-7}, {-13,-7,-11,-12}, {1,-3,12,12}, {2,-6,3,0}, {-4,3,-2,-13}, {-1,-13,1,9}, {7,1,8,-6}, {1,-1,3,12}, {9,1,12,6}, {-1,-9,-1,3}, {-13,-13,-10,5},
  {7,7,10,12}, {12,-5,12,9}, {6,3,7,11}, {5,-13,6,10}, {2,-12,2,3}, {3,8,4,-6}, {2,6,12,-13}, {9,-12,10,3}, {-8,4,-7,9}, {-11,12,-4,-6}, {1,12,2,-8}, {6,-9,7,-4},
  {2,3,3,-2}, {6,3,11,0}, {3,-3,8,-8}, {7,8,9,3}, {-11,-5,-6,-4}, {-10,11,-5,10}, {-5,-8,-3,12}, {-10,5,-9,0}, {8,-1,12,-6}, {4,-6,6,-11}, {-10,12,-8,7}, {4,-2,6,7},
  {-2,0,-2,12}, {-5,-8,-5,2}, {7,-6,10,12}, {-9,-13,-8,-8}, {-5,-13,-5,-2}, {8,-8,9,-13}, {-9,-11,-9,0}, {1,-8,1,-2}, {7,-4,9,1}, {-2,1,-1,-4}, {11,-6,12,-11},
  {-12,-9,-6,4}, {3,7,7,12}, {5,5,10,8}, {0,-4,2,8}, {-9,12,-5,-13}, {0,7,2,12}, {-1,2,1,7}, {5,11,7,-9}, {3,5,6,-8}, {-13,-4,-8,9}, {-5,9,-3,-3}, {-4,-7,-3,-12},
  {6,5,8,0}, {-7,6,-6,12}, {-13,6,-5,-2}, {1,-10,3,10}, {4,1,8,-4}, {-2,-2,2,-13}, {2,-12,12,12}, {-2,-13,0,-6}, {4,1,9,3}, {-6,-10,-3,-5}, {-3,-13,-1,1}, {7,5,12,-11},
  {4,-2,5,-7}, {-13,9,-9,-5}, {7,1,8,6}, {7,-8,7,6}, {-7,-4,-7,1}, {-8,11,-7,-8}, {-13,6,-12,-8}, {2,4,3,9}, {10,-5,12,3}, {-6,-5,-6,7}, {8,-3,9,-8}, {2,-12,2,8},
  {-11,-2,-10,3}, {-12,-13,-7,-9}, {-11,0,-10,-5}, {5,-3,11,8}, {-2,-13,-1,12}, {-1,-8,0,9}, {-13,-11,-12,-5}, {-10,-2,-10,11}, {-3,9,-2,-13}, {2,-3,3,2}, {-9,-13,-4,0},
  {-4,6,-3,-10}, {-4,12,-2,-7}, {-6,-11,-4,9}, {6,-3,6,11}, {-13,11,-5,5}, {11,11,12,6}, {7,-5,12,-2}, {-1,12,0,7}, {-4,-8,-3,-2}, {-7,1,-6,7}, {-13,-12,-8,-13},
  {-7,-2,-6,-8}, {-8,5,-6,-9}, {-5,-1,-4,5}, {-13,7,-8,10}, {1,5,5,-13}, {1,0,10,-13}, {9,12,10,-1}, {5,-8,10,-9}, {-1,11,1,-13}, {-9,-3,-6,2}, {-1,-10,1,12},
  {-13,1,-8,-10}, {8,-11,10,-6}, {2,-13,3,-6}, {7,-13,12,-9}, {-10,-10,-5,-7}, {-10,-8,-8,-13}, {4,-6,8,5}, {3,12,8,-13}, {-4,2,-3,-3}, {5,-13,10,-12}, {4,-13,5,-1},
  {-9,9,-4,3}, {0,3,3,-9}, {-12,1,-6,1}, {3,2,4,-8}, {-10,-10,-10,9}, {8,-13,12,12}, {-8,-12,-6,-5}, {2,2,3,7}, {10,6,11,-8}, {6,8,8,-12}, {-7,10,-6,5}, {-3,-9,-3,9},
  {-1,-13,-1,5}, {-3,-7,-3,4}, {-8,-2,-8,3}, {4,2,12,12}, {2,-5,3,11}, {6,-9,11,-13}, {3,-1,7,12}, {11,-1,12,4}, {-3,0,-3,6}, {4,-11,4,12}, {2,-4,2,1}, {-10,-6,-8,1},
  {-13,7,-11,1}, {-13,12,-11,-13}, {6,0,11,-13}, {0,-1,1,4}, {-13,3,-9,-2}, {-9,8,-6,-3}, {-13,-6,-8,-2}, {5,-9,8,10}, {2,7,3,-9}, {-1,-6,-1,-1}, {9,5,11,-2},
  {11,-3,12,-8}, {3,0,3,5}, {-1,4,0,10}, {3,-6,4,5}, {-13,0,-10,5}, {5,8,12,11}, {8,9,9,-6}, {7,-4,8,-12}, {-10,4,-10,9}, {7,3,12,4}, {9,-7,10,-2}, {7,0,12,-2},
  {-1,-6,0,-11}
};
static void describe(const uint8_t *p, int s, float angle, uint64_t *bits) {
  float c = cosf(angle), z = sinf(angle); for (int q = 0; q < 4; q++) { uint64_t v = 0; for (int j = 0; j < 64; j++) { const int8_t *t = PAIRS[q*64+j];
      int a = (int)lrintf(t[0]*z+t[1]*c)*s+(int)lrintf(t[0]*c-t[1]*z), b = (int)lrintf(t[2]*z+t[3]*c)*s+(int)lrintf(t[2]*c-t[3]*z); v |= (uint64_t)(p[a] < p[b])<<j; } bits[q] = v; } }
static int levels(int w, int h, Level *L) { double k = 1; int n = 0; for (; n < LV; n++, k *= 1.2) { int W = (int)lrint(w/k), H = (int)lrint(h/k); if (W < 2*EDGE+2 || H < 2*EDGE+2) break; L[n].w = W; L[n].h = H; L[n].s = W+2*PAD; } return n; }
static size_t area(const Level *a) { return (size_t)a->s*(size_t)(a->h+2*PAD); }
API int64_t orb_room(int w, int h, int most) {   // bytes of working memory; 0 if the picture is too thin or too large
  Level L[LV]; if (w > SIDE || h > SIDE || w < 1 || h < 1) return 0; int n = levels(w, h, L); size_t t = 0; for (int l = 0; l < n; l++) t += 2*area(L+l);
  return n ? (int64_t)(t+64+((size_t)w*h+16)+((size_t)(w/2+1)*(size_t)(h/2+1))*(sizeof(Pt)+4)+(size_t)most*(sizeof(Pt)+16)) : 0; }
// Up to `want` points out of the `most` strongest. bits: 4 numbers each; spots: x, y, size, angle. room: orb_room bytes, aligned to 8.
API int orb(const uint8_t *g, int w, int h, int most, int want, void *room, uint64_t *bits, float *spots) {
  Level L[LV]; if (w > SIDE || h > SIDE || w < 1 || h < 1) return 0; int n = levels(w, h, L), total = 0, left = most, used[LV] = {0}; if (!n) return 0;
  size_t peaks = (size_t)(w/2+1)*(size_t)(h/2+1); Pt *P = room, *K = P+peaks; float *tmp = (float *)(K+most), *xy = tmp+peaks, *str = xy+2*(size_t)most; int32_t *pick = (int32_t *)(str+most); uint8_t *m = (uint8_t *)(pick+most);
  for (int l = 0; l < n; l++) { L[l].im = m+PAD+(size_t)PAD*L[l].s; m += area(L+l); L[l].soft = m+PAD+(size_t)PAD*L[l].s; m += area(L+l); }
  double f = 1/1.2, per = most*(1-f)/(1-pow(f, LV)); float S[LV] = {1}; for (int l = 1; l < LV; l++) S[l] = S[l-1]*1.2f;
  for (int l = 0; l < n; l++, per *= f) { Level *a = L+l; if (l) smaller(a-1, a); else for (int y = 0; y < h; y++) memcpy(a->im+(size_t)y*a->s, g+(size_t)y*w, (size_t)w); mirror(a->im, a->w, a->h, a->s);
    int need = l == LV-1 ? left : (int)lrint(per); left -= need; if (need < 1) continue; int c = corners(a, 7, m, P, l), j = 0;
    if (c > 2*need) { int hist[256] = {0}, sum = 0, t = 255; for (int i = 0; i < c; i++) hist[(int)P[i].r]++; for (; t > 0; t--) if ((sum += hist[t]) >= 2*need) break; for (int i = 0; i < c; i++) if (P[i].r >= t) P[j++] = P[i]; c = j; }
    for (int i = 0; i < c; i++) tmp[i] = P[i].r = harris(a->im+(size_t)P[i].y*a->s+P[i].x, a->s);
    float t = c > need ? kth(tmp, c, need-1) : -INFINITY; for (int i = 0; i < c && total < most; i++) if (P[i].r >= t) K[total++] = P[i]; }
  if (!total) return 0; for (int i = 0; i < total; i++) { xy[2*i] = K[i].x*S[K[i].l]; xy[2*i+1] = K[i].y*S[K[i].l]; str[i] = K[i].r; }
  // share the strongest corners over a grid, so lettering in one place can't take them all
  int c = spread(total, xy, str, (float)w, (float)h, 5, want < total ? want : total, pick); for (int i = 0; i < c; i++) used[K[pick[i]].l] = 1; for (int l = 0; l < n; l++) if (used[l]) soften7(L+l);
  for (int i = 0; i < c; i++) { Pt k = K[pick[i]]; Level *a = L+k.l; size_t at = (size_t)k.y*a->s+k.x; float r = facing(a->im+at, a->s), *o = spots+4*i; describe(a->soft+at, a->s, r, bits+4*i); o[0] = xy[2*pick[i]]; o[1] = xy[2*pick[i]+1]; o[2] = 31*S[k.l]; o[3] = r; } return c; }

static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_engine", "samepic matching engine", -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__engine(void) { return PyModule_Create(&mod); }
