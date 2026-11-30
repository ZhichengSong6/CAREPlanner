// Offline finite-depth rendering and the deployed confidence-map sampling lattice.
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();

struct Vector {
  double x, y, z;
};

Vector rotate(const double *matrix, Vector v) {
  return {matrix[0]*v.x + matrix[1]*v.y + matrix[2]*v.z,
          matrix[4]*v.x + matrix[5]*v.y + matrix[6]*v.z,
          matrix[8]*v.x + matrix[9]*v.y + matrix[10]*v.z};
}

Vector translation(const double *matrix) {
  return {matrix[3], matrix[7], matrix[11]};
}

double norm(Vector v) {
  return std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
}

Vector point(Vector origin, Vector direction, double time) {
  return {origin.x + time*direction.x, origin.y + time*direction.y,
          origin.z + time*direction.z};
}

Vector difference(Vector a, Vector b) {
  return {a.x-b.x, a.y-b.y, a.z-b.z};
}

// PointCloud2 stores coordinates as binary32 both before and after the adapter.
Vector wire(Vector v) {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}

bool clipAxis(double origin, double direction, double half, double &lo, double &hi) {
  if (std::abs(direction) < 1e-12) return std::abs(origin) <= half;
  const double a = (-half-origin)/direction;
  const double b = (half-origin)/direction;
  lo = std::max(lo, std::min(a, b));
  hi = std::min(hi, std::max(a, b));
  return lo <= hi;
}

double enter(int kind, const double *half, Vector origin, Vector direction) {
  if (kind == 3) { // One-sided ground visual.
    return direction.z < 0 ? -origin.z/direction.z : infinity;
  }
  double lo = -infinity, hi = infinity;
  if (!clipAxis(origin.z, direction.z, half[2], lo, hi)) return infinity;
  if (kind == 1) {
    if (!clipAxis(origin.x, direction.x, half[0], lo, hi) ||
        !clipAxis(origin.y, direction.y, half[1], lo, hi)) return infinity;
    return lo;
  }

  // Finite cylinder z interval already intersects the ray. Clip its radial span.
  const double a = direction.x*direction.x + direction.y*direction.y;
  const double b = origin.x*direction.x + origin.y*direction.y;
  const double c = origin.x*origin.x + origin.y*origin.y - half[0]*half[0];
  if (a < 1e-20) return c <= 0 ? lo : infinity;
  const double disc = b*b - a*c;
  if (disc < 0) return infinity;
  const double root = std::sqrt(disc);
  lo = std::max(lo, (-b-root)/a);
  hi = std::min(hi, (-b+root)/a);
  return lo <= hi ? lo : infinity;
}

double signedDistance(int kind, const double *half, Vector p) {
  double x = std::abs(p.x)-half[0], y = std::abs(p.y)-half[1];
  const double z = std::abs(p.z)-half[2];
  if (kind == 2) {
    x = std::hypot(p.x, p.y)-half[0];
    y = -infinity;
  }
  return norm({std::max(0., x), std::max(0., y), std::max(0., z)}) +
         std::min(0., std::max(x, std::max(y, z)));
}

int cell(Vector p, const double *origin, const int *dims, double resolution) {
  const int x = std::floor((p.x-origin[0])/resolution+.5);
  const int y = std::floor((p.y-origin[1])/resolution+.5);
  const int z = std::floor((p.z-origin[2])/resolution+.5);
  if (x < 0 || y < 0 || z < 0 || x >= dims[0] || y >= dims[1] || z >= dims[2]) return -1;
  return (x*dims[1] + y)*dims[2] + z;
}
} // namespace

// Local-from-optical transforms are row-major 3x4. Optical directions have z=1,
// hence the intersection parameter is forward depth, not distance along the ray.
extern "C" void oracle_rays(const double *transforms, const int *kinds, const double *sizes,
                            int nbody, int nsolid, const double *pixels, int nrays,
                            double near, double far, double *depths, int *surface,
                            unsigned char *hit) {
  for (int i=0; i<nrays; ++i) {
    const Vector ray{pixels[2*i], pixels[2*i+1], 1.};
    double closest = far;
    int object = -1;
    for (int s=0; s<nsolid; ++s) {
      const double *transform = transforms + 12*s;
      const double depth = enter(kinds[s], sizes+3*s, translation(transform), rotate(transform, ray));
      // A front face behind the near clip does not occlude a farther visible face.
      if (depth > near && depth < closest) {
        closest = depth;
        object = s;
      }
    }
    surface[i] = object;
    depths[i] = object < 0 ? infinity : closest;
    int kind = object < 0 ? 0 : (object < nbody ? 2 : 1);
    if (kind == 1) {
      // External hits within 1 mm of any robot solid also use self clipping.
      for (int s=0; s<nbody; ++s) {
        const double *transform = transforms + 12*s;
        const Vector p = point(translation(transform), rotate(transform, ray), closest);
        if (signedDistance(kinds[s], sizes+3*s, p) <= .001) {
          kind = 2;
          break;
        }
      }
    }
    hit[i] = kind;
  }
}

void adapt_and_map(const double *optical, const double *pixels, int nrays,
                           const double *depths, const int *surface, const unsigned char *classes,
                           double near, double far, double step, double guard, double min_range,
                           double max_range, const double *grid_origin, const int *dims,
                           double resolution, unsigned char *state, int *pixel, int *object,
                           unsigned char *no_return_state) {
  const Vector camera = translation(optical);
  const Vector measured_origin = wire(camera);
  for (int i=0; i<nrays; ++i) {
    const int hit = classes[i];
    if (!hit && !no_return_state) continue;
    const double axial = hit ? depths[i] : far;
    const Vector p{pixels[2*i]*axial, pixels[2*i+1]*axial, axial};
    const Vector world_hit = wire(point(camera, rotate(optical, hit ? wire(p) : p), 1.));
    const Vector delta = difference(world_hit, measured_origin);
    const double range = norm(delta);
    const double depth = optical[2]*delta.x + optical[6]*delta.y + optical[10]*delta.z;
    if (depth < near || (hit ? depth > far : std::abs(depth-far) > .0001) ||
        range <= 0 || range-guard <= near*range/depth) continue;

    Vector start = point(measured_origin, delta, near/depth);
    const Vector end = hit != 1 ? wire(point(world_hit, delta, -guard/range)) : world_hit;
    if (norm(difference(end, start)) < min_range) continue;
    start = wire(start);
    const Vector segment = difference(end, start);
    const double length = norm(segment);
    if (length < min_range || length > max_range) continue;
    const double free_end = hit == 1 ? std::max(0., length-guard) : length;
    auto mark = [&](Vector p, unsigned char value) {
      const int id = cell(p, grid_origin, dims, resolution);
      if (id < 0) return;
      if (!hit) { no_return_state[id] = 1; return; }
      if (value > state[id]) {
        state[id] = value;
        pixel[id] = i;
        object[id] = surface[i];
      }
    };
    for (double d=0.; d<free_end; d+=step) mark(point(start, segment, d/length), 1);
    if (hit) mark(end, hit == 1 ? 2 : 1);
  }
}

extern "C" void oracle_map(const double *optical, const double *pixels, int nrays,
                           const double *depths, const int *surface, const unsigned char *classes,
                           double near, double far, double step, double guard, double min_range,
                           double max_range, const double *grid_origin, const int *dims,
                           double resolution, unsigned char *state, int *pixel, int *object) {
  adapt_and_map(optical,pixels,nrays,depths,surface,classes,near,far,step,guard,min_range,
                max_range,grid_origin,dims,resolution,state,pixel,object,nullptr);
}

extern "C" void oracle_map_round12(const double *optical, const double *pixels, int nrays,
                           const double *depths, const int *surface, const unsigned char *classes,
                           double near, double far, double step, double guard, double min_range,
                           double max_range, const double *grid_origin, const int *dims,
                           double resolution, unsigned char *state, int *pixel, int *object,
                           unsigned char *no_return_state) {
  adapt_and_map(optical,pixels,nrays,depths,surface,classes,near,far,step,guard,min_range,
                max_range,grid_origin,dims,resolution,state,pixel,object,no_return_state);
}
