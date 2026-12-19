#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
using namespace std;
using u8 = uint8_t;
using fp = _Float16;
struct Block {
  fp d, dm;
  u8 scales[12], w[128];
};
static_assert(sizeof(Block) == 144);
// Fit a small set of candidate 4->3 bit maps using the actual histogram.
// Each assignment is refitted by least squares, allowing a fractional zero.
struct Map {
  int v[16];
};
static vector<Map> grids() {
  vector<Map> out;
  for (int span = 7; span <= 15; span++)
    for (int l = 0; l <= 15 - span; l++) {
      Map m;
      for (int i = 0; i < 16; ++i)
        m.v[i] = clamp(int(floor((i - l) * 7.f / span + 0.5f)), 0, 7);
      out.push_back(m);
    }
  return out;
}
static const vector<Map> candidates = grids();
template <int G>
static void fit(const u8 *x, u8 *w, fp *s, fp *b, float d, float bias) {
  int h[16] = {}, sum = 0;
  for (int i = 0; i < G; ++i) {
    h[x[i]]++;
    sum += x[i];
  }
  float best = -1, scale = 0, off = sum / float(G);
  const Map *map = &candidates[0];
  for (auto &m : candidates) {
    int sy = 0, xy = 0, yy = 0;
    for (int j = 0; j < 16; ++j) {
      int y = m.v[j], t = h[j] * y;
      sy += t;
      xy += t * j;
      yy += t * y;
    }
    int den = G * yy - sy * sy;
    if (!den)
      continue;
    float num = G * xy - sum * sy, a = num / den, score = a * num;
    if (score > best) {
      best = score;
      scale = a;
      off = (sum - sy * a) / G;
      map = &m;
    }
  }
  *s = scale * d;
  *b = off * d + bias;
  for (int i = 0; i < G; i += 8) {
    unsigned v = 0;
    for (int j = 0; j < 8; j++)
      v |= map->v[x[i + j]] << (3 * j);
    *w++ = v;
    *w++ = v >> 8;
    *w++ = v >> 16;
  }
}
extern "C" int pack(const Block *src, u8 *dst, fp *sc, fp *bs, int n, int bits,
                    int group) {
  atomic<int> bad = 0;
  auto run = [&](int begin, int end) {
    for (int i = begin; i < end; i++) {
      const Block &z = src[i];
      int a = z.scales[0] & 63, c = z.scales[4] & 63;
      for (int j = 0; j < 4; j++) {
        if ((z.scales[j] & 63) != a || (z.scales[4 + j] & 63) != c ||
            ((z.scales[8 + j] & 15) | ((z.scales[j] >> 6) << 4)) != a ||
            ((z.scales[8 + j] >> 4) | ((z.scales[4 + j] >> 6) << 4)) != c) {
          bad = 1;
          return;
        }
      }
      float d = float(z.d) * a, bias = -float(z.dm) * c;
      u8 x[256];
      for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 32; ++k) {
          u8 t = z.w[32 * j + k];
          x[j * 64 + k] = t & 15;
          x[j * 64 + 32 + k] = t >> 4;
        }
      u8 *w = dst + i * 32 * bits;
      int at = i * (256 / group);
      if (bits == 4) {
        for (int j = 0; j < 128; j++)
          w[j] = x[2 * j] | (x[2 * j + 1] << 4);
        for (int j = 0; j < 256 / group; j++) {
          sc[at + j] = d;
          bs[at + j] = bias;
        }
      } else
        for (int j = 0; j < 256 / group; j++) {
          if (group == 64)
            fit<64>(x + j * 64, w + j * 24, sc + at + j, bs + at + j, d, bias);
          else
            fit<128>(x + j * 128, w + j * 48, sc + at + j, bs + at + j, d,
                     bias);
        }
    }
  };
  vector<thread> ts;
  for (int i = 0; i < 5; i++)
    ts.emplace_back(run, n * i / 5, n * (i + 1) / 5);
  for (auto &t : ts)
    t.join();
  return bad.load();
}
