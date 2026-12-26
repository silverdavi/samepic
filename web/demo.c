// samepic.compare(a, b) for the browser. The engine is the package's own file; this adds the steps that the
// Python side does with NumPy and OpenCV. web/check.py compares the two.
#include "../src/samepic/_engine.c"
enum { FIT = 320, TH = 96, IN = 128, GR = 48, TL = 8, TS = GR/TL, NF = 500 };
#define ALIKE .90f
#define EVIDENCE 6.5
typedef struct { uint8_t *g; int w, h, flat, n; uint8_t thumb[TH*TH]; float z[64]; uint64_t bits[NF*4]; float spots[NF*4]; } Pic;
static Pic pic[2];
static float weights[111201], pad[66*66*16], one[64*64*48], two[64*64*48];

API void *room(int n) { return malloc((size_t)n); }
API float *weights_at(void) { return weights; }
API int weights_size(void) { return (int)sizeof weights; }
API const uint8_t *grey_at(int k) { return pic[k].g; }

// The tiny network: 128 x 128 in, 64 numbers out. Channels last.
static const float *deepw(float *x, int s, int ci, int c, int step, const float *w, float *o) {   // 3 x 3; ci 1: every output sees the one input channel, else one each
  int S = s+2, n = s/step; memset(pad, 0, sizeof(float)*(size_t)S*S*ci); for (int y = 0; y < s; y++) memcpy(pad+((size_t)(y+1)*S+1)*ci, x+(size_t)y*s*ci, sizeof(float)*(size_t)s*ci);
  for (int y = 0; y < n; y++) for (int i = 0; i < n; i++, o += c) { memcpy(o, w+9*c, sizeof(float)*(size_t)c); const float *p = pad+((size_t)y*step*S+i*step)*ci;
    for (int t = 0; t < 9; t++) { const float *q = p+(size_t)(t/3*S+t%3)*ci, *u = w+t*c; if (ci == 1) for (int k = 0; k < c; k++) o[k] += q[0]*u[k]; else for (int k = 0; k < c; k++) o[k] += q[k]*u[k]; }
    for (int k = 0; k < c; k++) o[k] = o[k] > 0 ? o[k] : 0; }
  return w+10*c; }
static const float *point(const float *x, int n, int ci, int co, const float *w, float *o) {
  for (int i = 0; i < n; i++, x += ci, o += co) { memcpy(o, w+(size_t)ci*co, sizeof(float)*(size_t)co); for (int j = 0; j < ci; j++) { const float *u = w+(size_t)j*co; float v = x[j]; if (v != 0) for (int k = 0; k < co; k++) o[k] += v*u[k]; }
    for (int k = 0; k < co; k++) o[k] = o[k] > 0 ? o[k] : 0; }
  return w+(size_t)(ci+1)*co; }
static void tiny(float *x, float *out) {
  const float *w = weights; double m = 0, v = 0; int N = IN*IN; for (int i = 0; i < N; i++) m += x[i]; m /= N; for (int i = 0; i < N; i++) v += (x[i]-m)*(x[i]-m);
  float k = (float)(1/(sqrt(v/(N-1))+.05)); for (int i = 0; i < N; i++) x[i] = (x[i]-(float)m)*k;
  // the first layer is 128 wide: its own loop, as pad only holds 64
  static float p[130*130]; memset(p, 0, sizeof p); for (int y = 0; y < IN; y++) memcpy(p+(y+1)*130+1, x+y*IN, sizeof(float)*IN);
  float *o = one; for (int y = 0; y < IN; y += 2) for (int i = 0; i < IN; i += 2, o += 16) { memcpy(o, w+144, 64); for (int t = 0; t < 9; t++) { float a = p[(y+t/3)*130+i+t%3]; for (int c = 0; c < 16; c++) o[c] += a*w[t*16+c]; } for (int c = 0; c < 16; c++) o[c] = o[c] > 0 ? o[c] : 0; }
  w += 160; static const uint8_t plan[][3] = {{16, 48, 2}, {48, 48, 1}, {48, 96, 2}, {96, 96, 1}, {96, 96, 1}, {96, 160, 2}, {160, 160, 1}, {160, 160, 1}}; int s = 64; static float t[32*32*160];
  for (int l = 0; l < 8; l++) { int a = plan[l][0], b = plan[l][1], step = plan[l][2]; w = deepw(one, s, a, a, step, w, t); s /= step; w = point(t, s*s, a, b, w, two); if (step == 1) for (int i = 0; i < s*s*b; i++) one[i] += two[i]; else memcpy(one, two, sizeof(float)*(size_t)s*s*b); }
  float P = *w++, g[160], n = 0; for (int c = 0; c < 160; c++) { double a = 0; for (int i = 0; i < 64; i++) a += pow(one[i*160+c] > 1e-4f ? one[i*160+c] : 1e-4f, P); g[c] = (float)pow(a/64, 1/P); }
  for (int i = 0; i < 64; i++) { float a = w[160*64+i]; for (int c = 0; c < 160; c++) a += g[c]*w[c*64+i]; out[i] = a; n += a*a; } n = sqrtf(n > 1e-24f ? n : 1e-24f); for (int i = 0; i < 64; i++) out[i] /= n; }

static void stretch(const uint8_t *g, int w, int h, int W, int H, int area_, uint8_t *o) {   // OpenCV's linear resize, and what its INTER_AREA does when a side grows
  double kx = (double)w/W, ky = (double)h/H; for (int y = 0; y < H; y++) { double fy; int sy; if (area_) { sy = (int)floor(y*ky); fy = (y+1)-(sy+1)/ky; fy = fy <= 0 ? 0 : fy-floor(fy); } else { fy = (y+.5)*ky-.5; sy = (int)floor(fy); fy -= sy; }
    if (sy < 0) sy = 0, fy = 0; if (sy >= h-1) sy = h-1, fy = 0; const uint8_t *p = g+(size_t)sy*w, *q = sy+1 < h ? p+w : p;
    for (int x = 0; x < W; x++) { double fx; int sx; if (area_) { sx = (int)floor(x*kx); fx = (x+1)-(sx+1)/kx; fx = fx <= 0 ? 0 : fx-floor(fx); } else { fx = (x+.5)*kx-.5; sx = (int)floor(fx); fx -= sx; }
      if (sx < 0) sx = 0, fx = 0; if (sx >= w-1) sx = w-1, fx = 0; int e = sx+1 < w ? sx+1 : sx; o[y*W+x] = near8((float)((p[sx]*(1-fx)+p[e]*fx)*(1-fy)+(q[sx]*(1-fx)+q[e]*fx)*fy)); } } }
static void sized(const uint8_t *g, int w, int h, int W, int H, uint8_t *o) { if (!shrink(g, w, h, W, H, o)) stretch(g, w, h, W, H, 1, o); }

API int open_rgba(int k, uint8_t *rgba, int w, int h) {   // 1 ready, 2 nothing in the picture. Frees rgba.
  Pic *p = pic+k; uint8_t *g = malloc((size_t)w*h); for (size_t i = 0; i < (size_t)w*h; i++) { const uint8_t *q = rgba+4*i; g[i] = (uint8_t)((q[0]*9798+q[1]*19235+q[2]*3735+16384) >> 15); } free(rgba);
  double f = (double)FIT/(w > h ? w : h); p->w = (int)lrint(w*f); p->h = (int)lrint(h*f); if (p->w < 1) p->w = 1; if (p->h < 1) p->h = 1; free(p->g); p->g = malloc((size_t)p->w*p->h); p->n = -1;
  if (f == 1) memcpy(p->g, g, (size_t)w*h); else if (f < 1) sized(g, w, h, p->w, p->h, p->g); else stretch(g, w, h, p->w, p->h, 0, p->g); free(g);
  static float x[IN*IN]; static uint8_t u[IN*IN]; double c; if (!look(p->g, p->w, p->h, TH, p->thumb, IN, x, &c)) { sized(p->g, p->w, p->h, TH, TH, p->thumb); sized(p->g, p->w, p->h, IN, IN, u); for (int i = 0; i < IN*IN; i++) x[i] = u[i]/255.f; }
  tiny(x, p->z); p->flat = c < 2; return 1+p->flat; }
static void feats(Pic *p) { if (p->n >= 0) return; int64_t r = orb_room(p->w, p->h, 3*NF); p->n = 0; if (r) { void *m = malloc((size_t)r+8); p->n = orb(p->g, p->w, p->h, 3*NF, NF, m, p->bits, p->spots); free(m); } if (p->n < 4) p->n = 0; }

// Lay one thumb over the other: _overlay.py
static int mir(int i) { while (i < 0 || i >= TH) i = i < 0 ? -i : 2*TH-2-i; return i; }
static double det2(const double m[6]) { return m[0]*m[4]-m[1]*m[3]; }
static void draw(const uint8_t *t, const double m[6], float *o) {
  double s = sqrt(fabs(det2(m)))-.7, sg = .5+.5*(s > 0 ? s : 0), k[256], sum = 0; int n = (int)lrint(sg*6+1)|1, r = n/2; if (r > 127) r = 127; for (int i = -r; i <= r; i++) sum += k[i+r] = exp(-i*i/(2*sg*sg));
  static float a[TH*TH]; static uint8_t b[TH*TH]; for (int y = 0; y < TH; y++) for (int x = 0; x < TH; x++) { double v = 0; for (int i = -r; i <= r; i++) v += k[i+r]*t[y*TH+mir(x+i)]; a[y*TH+x] = (float)(v/sum); }
  for (int y = 0; y < TH; y++) for (int x = 0; x < TH; x++) { double v = 0; for (int i = -r; i <= r; i++) v += k[i+r]*a[mir(y+i)*TH+x]; b[y*TH+x] = near8((float)(v/sum)); }
#define AT(y, x) b[((y) < 0 ? 0 : (y) >= TH ? TH-1 : (y))*TH+((x) < 0 ? 0 : (x) >= TH ? TH-1 : (x))]
  for (int y = 0; y < GR; y++) for (int x = 0; x < GR; x++) { double u = m[0]*x+m[1]*y+m[2], v = m[3]*x+m[4]*y+m[5]; u = fmin(fmax(u, -1e6), 1e6); v = fmin(fmax(v, -1e6), 1e6); int i = (int)floor(u), j = (int)floor(v); double p = u-i, q = v-j;
    o[y*GR+x] = near8((float)((AT(j, i)*(1-p)+AT(j, i+1)*p)*(1-q)+(AT(j+1, i)*(1-p)+AT(j+1, i+1)*p)*q)); } }
static int up(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y)-(x < y); }
static double median(const double *v, const uint8_t *use) { double t[TS*TS]; int n = 0; for (int i = 0; i < TS*TS; i++) if (use[i]) t[n++] = v[i]; qsort(t, (size_t)n, sizeof *t, up); return n ? n&1 ? t[n/2] : (t[n/2-1]+t[n/2])/2 : 0; }
static double overlay(const Pic *A, const Pic *B, const float *M, int by, int *tiles) {   // share of the busy tiles that look the same
  *tiles = 0; double ka[2] = {(double)TH/A->w, (double)TH/A->h}, kb[2] = {(double)TH/B->w, (double)TH/B->h}, m[6]; for (int i = 0; i < 2; i++) { for (int j = 0; j < 2; j++) m[3*i+j] = M[3*i+j]*kb[i]/ka[j]; m[3*i+2] = M[3*i+2]*kb[i]; }
  double d = det2(m); if (fabs(d) < 1e-4) return 0; double lo[2] = {1e9, 1e9}, hi[2] = {-1e9, -1e9};
  for (int c = 0; c < 4; c++) { double x = (c == 1 || c == 2)*TH-m[2], y = (c >= 2)*TH-m[5], p[2] = {(m[4]*x-m[1]*y)/d, (m[0]*y-m[3]*x)/d}; for (int i = 0; i < 2; i++) { if (p[i] < lo[i]) lo[i] = p[i]; if (p[i] > hi[i]) hi[i] = p[i]; } }
  double st[2]; for (int i = 0; i < 2; i++) { lo[i] = fmin(fmax(lo[i], 0), TH); hi[i] = fmin(fmax(hi[i], 0), TH); if (hi[i]-lo[i] < 6) return 0; st[i] = (hi[i]-lo[i])/GR; }
  double ga[6] = {st[0], 0, lo[0]+st[0]/2-.5, 0, st[1], lo[1]+st[1]/2-.5}, gb[6]; for (int i = 0; i < 2; i++) { gb[3*i] = m[3*i]*st[0]; gb[3*i+1] = m[3*i+1]*st[1]; gb[3*i+2] = m[3*i]*(lo[0]+st[0]/2)+m[3*i+1]*(lo[1]+st[1]/2)+m[3*i+2]-.5; }
  static float a[GR*GR], b[GR*GR]; draw(A->thumb, ga, a); draw(B->thumb, gb, b); double sa[TS*TS], sb[TS*TS], cc[TS*TS]; uint8_t ok[TS*TS];
  for (int t = 0; t < TS*TS; t++) { double ma = 0, mb = 0, aa = 0, bb = 0, ab = 0; int in = 0, q[TL*TL]; for (int i = 0; i < TL*TL; i++) { int x = t%TS*TL+i%TL, y = t/TS*TL+i/TL; q[i] = y*GR+x; double u = gb[0]*x+gb[1]*y+gb[2], v = gb[3]*x+gb[4]*y+gb[5]; in += u > -1 && v > -1 && u < TH && v < TH; ma += a[q[i]]; mb += b[q[i]]; }
    ma /= TL*TL; mb /= TL*TL; for (int i = 0; i < TL*TL; i++) { double u = a[q[i]]-ma, v = b[q[i]]-mb; aa += u*u; bb += v*v; ab += u*v; } sa[t] = sqrt(aa/(TL*TL)); sb[t] = sqrt(bb/(TL*TL)); cc[t] = ab/(TL*TL); ok[t] = in > .7*TL*TL; }
  double la = fmax(2, .15*median(sa, ok)), lb = fmax(2, .15*median(sb, ok)), same = 0, all = 0; for (int t = 0; t < TS*TS; t++) if (ok[t] && (sa[t] > la || sb[t] > lb)) { double w = by ? fmax(sa[t], sb[t]) : 1; ++*tiles; all += w; if (cc[t]/(sa[t]*sb[t]+1) > .8) same += w; }
  return *tiles ? same/all : 0; }

static double moved(const Pic *a, const Pic *b, int n, const float *m) { if (n < 5) return 0; int t; double s = overlay(a, b, m, 0, &t), e = s*t/(t+1); e = n*e*e; return e < EVIDENCE ? 50*e/EVIDENCE : 100-50*exp(-(e-EVIDENCE)/25); }
static double result[16];
API double *compare(void) {   // score, how (0 no, 1 first look, 2 a found in b, 3 b found in a, 4 blank), likeness, matching details, map (2 x 3, at 320 wide), sizes
  Pic *a = pic, *b = pic+1; double *r = result; memset(r, 0, sizeof result); r[10] = a->w; r[11] = a->h; r[12] = b->w; r[13] = b->h; for (int i = 0; i < 64; i++) r[2] += a->z[i]*b->z[i];
  if (a->flat || b->flat) { r[1] = 4; r[0] = a->flat && b->flat && a->w == b->w && a->h == b->h && !memcmp(a->g, b->g, (size_t)a->w*a->h) ? 100 : 0; return r; }
  float still[6] = {1, 0, 0, 0, 1, 0}, m[2][6]; int t; Pic A = *a, B = *b; A.w = A.h = B.w = B.h = TH;
  if ((float)r[2] >= ALIKE && overlay(&A, &B, still, 1, &t) >= .5) { r[0] = 50+50*fmin((r[2]-(double)ALIKE)/(1-(double)ALIKE), 1); r[1] = 1; r[4] = (double)b->w/a->w; r[8] = (double)b->h/a->h; return r; }
  feats(a); feats(b); for (int k = 0; k < 2; k++) { Pic *p = pic+k, *q = pic+1-k; int n = check(p->n, p->bits, p->spots, q->n, q->bits, q->spots, 72, .9f, 3.5f, 60, m[k]); double s = moved(p, q, n, m[k]); if (n > r[3]) r[3] = n; if (s > r[0]) { r[0] = s; r[1] = 2+k; for (int i = 0; i < 6; i++) r[4+i] = m[k][i]; } }
  return r; }
