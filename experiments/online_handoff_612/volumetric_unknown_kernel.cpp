// Native inner loops for the D0 5 mm evidence and URDF-volume replay.
#include <Eigen/Core>
#include <ccd/ccd.h>
#include <zlib.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <limits>

using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
using I = Eigen::Vector3i;
constexpr double fine = .005, coarse = .05, epsilon = 2.e-10;
constexpr int bins = 10;
const V lower(-.975, -.975, -.025);
const I shape(38, 38, 23);
const int coarse_count = shape.prod();
constexpr double tight = .00025;

struct Solid {
  int kind, link, id;
  V center = V::Zero(), size = V::Zero();
  M rot = M::Identity();
  V local(const V& x) const { return rot.transpose() * (x - center); }
  double signed_distance(const V& p) const {
    if (kind == 0) {
      const V d = p.cwiseAbs() - size;
      return d.cwiseMax(0).norm() + std::min(0., d.maxCoeff());
    }
    const double radial = p.head<2>().norm();
    if (kind == 2) return p.norm() - size.x();
    const double a = radial - size.x(), b = std::abs(p.z()) - size.z();
    return std::hypot(std::max(a, 0.), std::max(b, 0.)) + std::min(0., std::max(a, b));
  }
  // A point on the actual box faces, cylindrical caps/wall or sphere.
  V surface_local(const V& p) const {
    if (kind == 0) {
      V result = p.cwiseMax(-size).cwiseMin(size);
      if ((p.cwiseAbs().array() <= size.array()).all()) {
        Eigen::Index ax;
        (p.cwiseAbs() - size).maxCoeff(&ax);
        result[ax] = std::copysign(size[ax], p[ax]);
      }
      return result;
    }
    if (kind == 2) {
      double n = p.norm();
      return n ? V(p * (size.x() / n)) : V(size.x(), 0, 0);
    }
    V result = p;
    const double r = p.head<2>().norm(), side = r - size.x(), cap = std::abs(p.z()) - size.z();
    if (side >= 0. || (cap <= 0. && side >= cap)) {
      if (r > 0)
        result.head<2>() *= size.x() / r;
      else {
        result.x() = size.x();
        result.y() = 0;
      }
    }
    if (cap >= 0. || (side <= 0. && cap >= side)) result.z() = std::copysign(size.z(), p.z());
    return result;
  }
  V extent() const {
    if (kind == 0) return rot.cwiseAbs() * size;
    if (kind == 2) return V::Constant(size.x());
    V e;
    for (int i = 0; i < 3; i++)
      e[i] = std::hypot(rot(i, 0), rot(i, 1)) * size.x() + std::abs(rot(i, 2)) * size.z();
    return e;
  }
};
struct Aabb {
  V c, h;
};
void support(const void* ptr, const ccd_vec3_t* dir, ccd_vec3_t* out) {
  const Solid& p = *(const Solid*)ptr;
  V d = p.rot.transpose() * V(ccdVec3X(dir), ccdVec3Y(dir), ccdVec3Z(dir)), v;
  if (p.kind == 0)
    for (int j = 0; j < 3; j++) v[j] = std::copysign(p.size[j], d[j]);
  else if (p.kind == 2) {
    v = d.norm() ? V(d.normalized() * p.size.x()) : V(p.size.x(), 0, 0);
  } else {
    double r = d.head<2>().norm();
    v = r ? V(d.x() / r * p.size.x(), d.y() / r * p.size.x(), 0) : V(0, 0, 0);
    v.z() = std::copysign(p.size.z(), d.z());
  }
  v = p.rot * v + p.center;
  ccdVec3Set(out, v.x(), v.y(), v.z());
}
void support_box(const void* ptr, const ccd_vec3_t* dir, ccd_vec3_t* out) {
  const Aabb& p = *(const Aabb*)ptr;
  ccdVec3Set(out, p.c.x() + std::copysign(p.h.x(), ccdVec3X(dir)),
             p.c.y() + std::copysign(p.h.y(), ccdVec3Y(dir)),
             p.c.z() + std::copysign(p.h.z(), ccdVec3Z(dir)));
}
inline bool in_box(const V& p, const Aabb& b) {
  return ((p - b.c).cwiseAbs().array() <= b.h.array() + epsilon).all();
}
inline V corner(const Aabb& b, int k) {
  return b.c + V((k & 1) ? b.h.x() : -b.h.x(), (k & 2) ? b.h.y() : -b.h.y(),
                 (k & 4) ? b.h.z() : -b.h.z());
}
bool intersects(const Solid& p, const Aabb& b, double sd, const V& x) {
  if (sd <= b.h.minCoeff() + epsilon) return true;
  if (sd > b.h.norm() + epsilon) return false;
  V nearest = p.rot * p.surface_local(x) + p.center;
  if (in_box(nearest, b)) return true;
  V n = (b.c - nearest) / sd;
  if (sd > n.cwiseAbs().dot(b.h) + epsilon) return false;
  V witness = b.c;
  for (int i = 0; i < 3; i++) witness[i] -= std::copysign(b.h[i], n[i]);
  if (p.signed_distance(p.local(witness)) <= epsilon) return true;
  ccd_t gjk;
  CCD_INIT(&gjk);
  gjk.support1 = support;
  gjk.support2 = support_box;
  gjk.max_iterations = 100;
  gjk.dist_tolerance = 1.e-12;
  return ccdGJKIntersect(&p, &b, &gjk) != 0;
}
inline double depth(const V& w, const V& cc) {
  return std::max(0., .025 - (w - cc).cwiseAbs().maxCoeff());
}
inline bool exposed(const std::vector<Solid>& ps, const Solid& p, const V& wp) {
  for (const auto& r : ps)
    if (r.link == p.link && r.id != p.id && r.signed_distance(r.local(wp)) < -1.e-9) return false;
  return true;
}
inline double link_sdf(const std::vector<Solid>& ps, int l, const V& point) {
  double d = 1.;
  for (const auto& r : ps)
    if (r.link == l) d = std::min(d, r.signed_distance(r.local(point)));
  return d;
}
// Returns one of proven-empty (0), verified exterior surface (1), unresolved (2).
int surface_in(const std::vector<Solid>& ps, const Solid& p, const Aabb& b, V& witness) {
  const V x = p.local(b.c);
  const double sd = p.signed_distance(x), dn = b.h.norm();
  if (std::abs(sd) > dn + epsilon) return 0;
  if (!intersects(p, b, sd, x)) return 0;
  V w = p.rot * p.surface_local(x) + p.center;
  if (in_box(w, b) && exposed(ps, p, w)) {
    witness = w;
    return 1;
  }
  V in = b.c, out = b.c;
  bool found_in = sd <= 0., found_out = false, all_inside_primitive = true;
  for (int i = 0; i < 8; i++) {
    w = corner(b, i);
    const double d = p.signed_distance(p.local(w));
    all_inside_primitive &= d < -epsilon;
    if (d <= 0.) {
      in = w;
      found_in = true;
    }
    if (d >= 0. && link_sdf(ps, p.link, w) >= 0.) {
      out = w;
      found_out = true;
    }
  }
  if (all_inside_primitive) return 0;
  // Convex primitive penetration may occur without an interior corner.
  if (!found_in && found_out) {
    w = b.c;
    for (int i = 0; i < 12; i++) {
      V a = p.local(w);
      if (p.signed_distance(a) <= 1.e-10) {
        in = w;
        found_in = true;
        break;
      }
      w = p.rot * p.surface_local(a) + p.center;
      w = w.cwiseMin(b.c + b.h).cwiseMax(b.c - b.h);
    }
  }
  if (found_in && found_out) {
    for (int j = 0; j < 24; j++) {
      V mid = (in + out) * .5;
      if (link_sdf(ps, p.link, mid) < 0)
        in = mid;
      else
        out = mid;
    }
    witness = (in + out) * .5;
    return 1;
  }
  for (const auto& r : ps)
    if (r.link == p.link && r.id != p.id && r.signed_distance(r.local(b.c)) < -dn - epsilon)
      return 0;
  return 2;
}
struct Result {
  int count = 0, primitive = -1;
  double low = 0, upper = 0;
  V xyz = V::Zero();
};
struct TimeNode {
  int lo, hi, left = -1, right = -1;
  Solid ref;
  double bound = 0;
};
struct History {
  std::vector<std::vector<TimeNode>> nodes;
  struct Geometry {
    M r;
    V x;
  };
  int build(std::vector<TimeNode>& tree, const std::vector<Geometry>& poses, const Solid& model,
            int l, int h) {
    int id = tree.size(), mid = (l + h) / 2;
    TimeNode n;
    n.lo = l;
    n.hi = h;
    n.ref = model;
    n.ref.rot = poses[mid].r;
    n.ref.center = poses[mid].x;
    double rad = model.kind == 0
                     ? model.size.norm()
                     : std::hypot(model.size.x(), model.kind == 1 ? model.size.z() : 0.);
    for (int i = l; i < h; i++)
      n.bound = std::max(
          n.bound, (poses[i].x - n.ref.center).norm() + (poses[i].r - n.ref.rot).norm() * rad);
    tree.push_back(n);
    if (h - l > 1) {
      int a = build(tree, poses, model, l, mid), b = build(tree, poses, model, mid, h);
      tree[id].left = a;
      tree[id].right = b;
    }
    return id;
  }
  History(const std::vector<Solid>& models, const double* tf, int n) : nodes(models.size()) {
    for (size_t k = 0; k < models.size(); k++) {
      std::vector<Geometry> poses(n);
      for (int i = 0; i < n; i++) {
        const double* d = tf + ((size_t)i * models.size() + k) * 12;
        for (int a = 0; a < 3; a++) {
          for (int b = 0; b < 3; b++) poses[i].r(a, b) = d[4 * a + b];
          poses[i].x[a] = d[4 * a + 3];
        }
      }
      nodes[k].reserve(n * 2);
      build(nodes[k], poses, models[k], 0, n);
    }
  }
  bool any(const std::vector<TimeNode>& tree, int idx, int limit, const V& w) const {
    const auto& n = tree[idx];
    if (n.lo >= limit) return false;
    double d = n.ref.signed_distance(n.ref.local(w));
    if (d > n.bound + epsilon) return false;
    if (d <= epsilon && ((n.lo + n.hi) / 2 < limit || d + n.bound <= epsilon)) return true;
    return n.left >= 0 && (any(tree, n.right, limit, w) || any(tree, n.left, limit, w));
  }
  bool occupied(const V& w, int limit, int first) const {
    if (any(nodes[first], 0, limit, w)) return true;
    for (size_t i = 0; i < nodes.size(); i++)
      if ((int)i != first && any(nodes[i], 0, limit, w)) return true;
    return false;
  }
};
void improve(const std::vector<Solid>& ps, const Solid& p, const Aabb& cell, const V& cc,
             Result& result, const History* history, int limit, bool require_old) {
  double hi = .025 - ((cell.c - cc).cwiseAbs() - cell.h).cwiseMax(0).maxCoeff();
  if (hi <= result.low + tight) {
    result.upper = std::max(result.upper, hi);
    return;
  }
  V w;
  auto candidate = [&](const Aabb& shape) {
    int v = surface_in(ps, p, shape, w);
    return v == 1 && history && history->occupied(w, limit, p.id) != require_old ? 2 : v;
  };
  auto accept = [&](const V& w) {
    double nd = depth(w, cc);
    if (nd <= result.low) return;
    result.low = nd;
    result.xyz = w;
    result.primitive = p.id;
    double closest = std::abs(p.signed_distance(p.local(w)));
    for (const auto& r : ps)
      if (r.link == p.link && r.id != p.id) {
        const double d = std::abs(r.signed_distance(r.local(w)));
        if (d < closest) {
          result.primitive = r.id;
          closest = d;
        }
      }
  };
  const int all = candidate(cell);
  if (!all) return;
  if (all == 1) accept(w);
  double probe_lo = result.low;
  for (int k = 0; k < 8 && hi - probe_lo > tight; k++) {
    const double m = (hi + probe_lo) * .5, half = .025 - m;
    const V lo = (cell.c - cell.h).cwiseMax(cc - V::Constant(half)),
            up = (cell.c + cell.h).cwiseMin(cc + V::Constant(half));
    if ((up.array() < lo.array()).any()) {
      hi = m;
      continue;
    }
    const Aabb cut{(up + lo) * .5, (up - lo) * .5};
    const int picked = candidate(cut);
    if (picked == 0)
      hi = m;
    else {
      probe_lo = m;
      if (picked == 1) {
        accept(w);
        probe_lo = std::max(probe_lo, result.low);
      }
    }
  }
  result.upper = std::max(result.upper, hi);
}
int coarse_index(int i, int j, int k) { return (i * shape.y() + j) * shape.z() + k; }
int sub_index(int i, int j, int k) { return (i * 10 + j) * 10 + k; }
I grid(const V& p, double size) { return ((p - lower) / size).array().floor().cast<int>(); }
// Positive-length segment traversal. Axes that cross a grid edge at exactly the
// same parameter advance together. This records the interior traversed by a ray.
extern "C" void d0_ray_first(const double* ray, int nr, const uint16_t* packet,
                             const uint8_t* relevant, uint16_t* earliest) {
  const I limit = shape * 10;
  const V high = lower + limit.cast<double>() * fine;
  for (int n = 0; n < nr; n++) {
    const V o = Eigen::Map<const V>(ray + n * 6), e = Eigen::Map<const V>(ray + n * 6 + 3),
            d = e - o;
    double begin = 0., end = 1.;
    bool outside = false;
    for (int k = 0; k < 3; k++) {
      if (std::abs(d[k]) < 1.e-15) {
        outside |= o[k] < lower[k] || o[k] >= high[k];
        continue;
      }
      double a = (lower[k] - o[k]) / d[k], b = (high[k] - o[k]) / d[k];
      if (a > b) std::swap(a, b);
      begin = std::max(begin, a);
      end = std::min(end, b);
    }
    if (outside || begin >= end) continue;
    // First traverse the coarse grid. Only robot-relevant UNKNOWN boxes require fine DDA.
    I c = grid(o + d * (begin + std::min(1.e-11, (end - begin) * .25)), coarse)
              .cwiseMax(0)
              .cwiseMin(shape - I::Ones());
    I sign;
    V next, step;
    for (int k = 0; k < 3; k++) {
      sign[k] = (d[k] > 0) - (d[k] < 0);
      step[k] = sign[k] ? coarse / std::abs(d[k]) : 1.e100;
      next[k] = sign[k] ? (lower[k] + coarse * (c[k] + (sign[k] > 0)) - o[k]) / d[k] : 1.e100;
    }
    double pos = begin;
    while (pos < end - 1.e-14) {
      const double to = std::min(end, next.minCoeff());
      const int cid = coarse_index(c.x(), c.y(), c.z());
      if (relevant[cid] && to > pos + 1.e-14) {
        const V cmin = lower + c.cast<double>() * coarse;
        I f = ((o + d * (pos + std::min(1.e-11, (to - pos) * .25)) - cmin) / fine)
                  .array()
                  .floor()
                  .cast<int>();
        f = f.cwiseMax(0).cwiseMin(9);
        V fn;
        for (int k = 0; k < 3; k++)
          fn[k] = sign[k] ? (cmin[k] + fine * (f[k] + (sign[k] > 0)) - o[k]) / d[k] : 1.e100;
        double cur = pos;
        while (cur < to - 1.e-14) {
          double next_f = std::min(to, fn.minCoeff());
          if (next_f > cur + 1.e-14) {
            uint16_t& stamp = earliest[cid * 1000 + sub_index(f.x(), f.y(), f.z())];
            if (!stamp) stamp = packet[n];
          }
          if (next_f >= to - 1.e-14) break;
          for (int k = 0; k < 3; k++)
            if (fn[k] <= next_f + 1.e-13) {
              f[k] += sign[k];
              fn[k] += step[k] / 10;
            }
          if ((f.array() < 0).any() || (f.array() > 9).any()) break;
          cur = next_f;
        }
      }
      if (to >= end - 1.e-14) break;
      for (int k = 0; k < 3; k++)
        if (next[k] <= to + 1.e-13) {
          c[k] += sign[k];
          next[k] += step[k];
        }
      if ((c.array() < 0).any() || (c.array() >= shape.array()).any()) break;
      pos = to;
    }
  }
}
#pragma pack(push, 1)
struct Record {
  uint16_t frame;
  uint8_t link, cls;
  uint32_t cell;
  uint16_t n, p;
  float low, upper, x, y, z;
};
#pragma pack(pop)
using Triple = std::array<Result, 3>;
struct Cell {
  int generation = -1;
  Triple results;
};
extern "C" int d0_replay(int nt, int nh, int np, int nl, const int* kind, const int* links,
                         const double* sizes, const double* tf, const int64_t* stamps,
                         const int64_t* unknown_end, const uint16_t* ears,
                         const uint16_t* available, uint16_t* first, uint16_t* center_first,
                         uint16_t* full_first, const uint16_t* previous_limit, int past_n,
                         const double* past_tf, double* agg, const char* output) {
  if (nt > 65530 || nl > 200 || np > 65530 || nh > nt) return -1;
  gzFile log = nullptr;
  if (output && *output) {
    log = gzopen(output, "wb1");
    if (!log) return -2;
    gzbuffer(log, 1024 * 1024);
  }
  std::vector<uint16_t> robot_counted(coarse_count * 1000, 0);
  std::vector<uint32_t> counted(coarse_count * 1000, 0);
  std::vector<Cell> state(nl * coarse_count);
  std::vector<int> active;
  std::vector<Record> records;
  std::vector<Solid> objects(np);
  for (int k = 0; k < np; k++) {
    auto& p = objects[k];
    p.kind = kind[k];
    p.link = links[k];
    p.id = k;
    p.size = Eigen::Map<const V>(sizes + 3 * k);
  }
  const History history_tree(objects, past_tf, past_n);
  for (int t = 0; t < nt; t++) {
    const bool history = t < nh;
    active.clear();
    records.clear();
    for (int k = 0; k < np; k++) {
      auto& p = objects[k];
      const double* T = tf + ((size_t)t * np + k) * 12;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) p.rot(i, j) = T[i * 4 + j];
        p.center[i] = T[i * 4 + 3];
      }
    }
    for (const auto& p : objects) {
      bool same_pose = false;
      if (previous_limit[t])
        for (int index : {0, (int)previous_limit[t] - 1}) {
          const double* old = past_tf + ((size_t)index * np + p.id) * 12;
          const double* now = tf + ((size_t)t * np + p.id) * 12;
          bool equal = true;
          for (int i = 0; i < 12; i++) equal &= std::abs(old[i] - now[i]) <= 1.e-13;
          if (equal) {
            same_pose = true;
            break;
          }
        }
      const V extent = p.extent(), hs = V::Constant(.5 * fine);
      const I flo = grid(p.center - extent, fine).cwiseMax(0),
              fhi = grid(p.center + extent, fine).cwiseMin(shape * 10 - I::Ones());
      if ((flo.array() > fhi.array()).any()) continue;
      const I cl = flo / 10, ch = fhi / 10;
      for (int x = cl.x(); x <= ch.x(); x++)
        for (int y = cl.y(); y <= ch.y(); y++)
          for (int z = cl.z(); z <= ch.z(); z++) {
            const int cid = coarse_index(x, y, z);
            if (stamps[t] >= unknown_end[cid]) continue;
            const I base(x * 10, y * 10, z * 10), lo = flo.cwiseMax(base),
                                                  hi = fhi.cwiseMin(base + I::Constant(9));
            const V cc = lower + (I(x, y, z).cast<double>() + V::Constant(.5)) * coarse;
            const Aabb big{cc, V::Constant(.025)};
            V lc = p.local(cc);
            if (!intersects(p, big, p.signed_distance(lc), lc)) continue;
            const int slot = p.link < 0 ? -1 : p.link * coarse_count + cid;
            if (slot >= 0 && state[slot].generation != t) {
              state[slot].generation = t;
              state[slot].results = Triple();
              active.push_back(slot);
            }
            for (int i = lo.x(); i <= hi.x(); i++)
              for (int j = lo.y(); j <= hi.y(); j++)
                for (int k = lo.z(); k <= hi.z(); k++) {
                  const int fid = cid * 1000 + sub_index(i - base.x(), j - base.y(), k - base.z());
                  const V fc = lower + (I(i, j, k).cast<double>() + V::Constant(.5)) * fine;
                  V q = p.local(fc);
                  const double sd = p.signed_distance(q);
                  if (sd > 0.004330127019 + epsilon) continue;
                  const Aabb sub{fc, hs};
                  const bool old = first[fid] && first[fid] <= previous_limit[t];
                  const bool old_center =
                      center_first[fid] && center_first[fid] <= previous_limit[t];
                  const bool old_full = full_first[fid] && full_first[fid] <= previous_limit[t];
                  if (sd > 0 && !intersects(p, sub, sd, q)) continue;
                  if (history && first[fid] == 0) first[fid] = t + 1;
                  if (history && sd <= epsilon && !center_first[fid]) center_first[fid] = t + 1;
                  if (history && !full_first[fid] && sd < 0) {
                    bool inside = true;
                    if (sd >= -.004330127020)
                      for (int k = 0; k < 8 && inside; k++)
                        inside = p.signed_distance(p.local(corner(sub, k))) <= epsilon;
                    if (inside) full_first[fid] = t + 1;
                  }
                  if (slot < 0 || !t) continue;
                  const int missing = ears[fid] && ears[fid] <= available[t] ? 1 : 2;
                  const int cls = old_center ? 0 : missing;
                  if (sd <= 0) {
                    uint32_t key = (t + 1) * (nl + 1) + p.link;
                    if (counted[fid] != key) {
                      state[slot].results[cls].count++;
                      counted[fid] = key;
                    }
                    if (robot_counted[fid] != t + 1) {
                      agg[(((size_t)t * (nl + 1) + nl) * 3 + cls) * 8]++;
                      robot_counted[fid] = t + 1;
                    }
                  }
                  if (std::abs(sd) <= .004330127019 + epsilon) {
                    if (old_full || same_pose || !old)
                      improve(objects, p, sub, cc,
                              state[slot].results[(old_full || same_pose) ? 0 : missing], nullptr,
                              0, false);
                    else {
                      improve(objects, p, sub, cc, state[slot].results[0], &history_tree,
                              previous_limit[t], true);
                      improve(objects, p, sub, cc, state[slot].results[missing], &history_tree,
                              previous_limit[t], false);
                    }
                  }
                }
          }
    }
    if (!t) continue;
    for (int slot : active) {
      const int li = slot / coarse_count, cid = slot % coarse_count;
      for (int c = 0; c < 3; c++) {
        const Result& r = state[slot].results[c];
        if (!r.count && r.upper <= 0) continue;
        double* row = agg + (((size_t)t * (nl + 1) + li) * 3 + c) * 8;
        row[0] += r.count;
        row[2] = std::max(row[2], r.upper);
        if (r.low > row[1]) {
          row[1] = r.low;
          row[3] = r.xyz.x();
          row[4] = r.xyz.y();
          row[5] = r.xyz.z();
          row[6] = cid;
          row[7] = r.primitive;
        }
        if (log)
          records.push_back({(uint16_t)t, (uint8_t)li, (uint8_t)c, (uint32_t)cid, (uint16_t)r.count,
                             (uint16_t)(r.primitive + 1), (float)r.low, (float)r.upper,
                             (float)r.xyz.x(), (float)r.xyz.y(), (float)r.xyz.z()});
      }
    }
    if (log && !records.empty() &&
        gzwrite(log, records.data(), records.size() * sizeof(Record)) !=
            int(records.size() * sizeof(Record))) {
      gzclose(log);
      return -3;
    }
  }
  return log ? gzclose(log) : 0;
}
