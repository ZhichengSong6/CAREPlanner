// Measure physical native free samples near target cells in the actual base yaw.
#include "h4_optical.cpp"

extern "C" void j4_aperture_nearest(
    const double* body, const double* heads, const int* kind, const double* size,
    int body_count, const double* ground, const double* pixels, int pixel_count,
    int pose_count, const double* centers, int target_count, double pad,
    double* best, int* labels) {
  std::vector<Vector> local_origins(body_count + 1);
  std::vector<int> eligible(target_count);
  const double padded_half = 0.025 + pad + 0.00001;
  for (int q = 0; q < pose_count; ++q) {
    const double* objects = body + q * body_count * 16;
    for (int h = 0; h < 8; ++h) {
      const double* head = heads + (q * 8 + h) * 16;
      const Vector camera = translation(head);
      const Vector origin = wire(camera);
      const int first = (q * 8 + h) * target_count;
      for (int j = 0; j <= body_count; ++j) {
        const double* tf = j == body_count ? ground : objects + j * 16;
        local_origins[j] = into(tf, camera, true);
      }
      for (int j = 0; j < 2 * target_count; ++j)
        best[(2 * first + j) * 4] = -infinity;
      for (int i = 0; i < pixel_count; ++i) {
        const Vector pixel{pixels[2 * i], pixels[2 * i + 1], 1.0};
        const Vector direction = rotate(head, pixel);
        int count = 0;
        for (int c = 0; c < target_count; ++c) {
          const double* center = centers + 3 * c;
          double lo = 0.15, hi = 0.75;
          if (clipAxis(camera.x - center[0], direction.x, padded_half, lo, hi) &&
              clipAxis(camera.y - center[1], direction.y, padded_half, lo, hi) &&
              clipAxis(camera.z - center[2], direction.z, padded_half, lo, hi))
            eligible[count++] = c;
        }
        if (count == 0) continue;
        int object = -1;
        double depth = 0.75;
        for (int j = 0; j <= body_count; ++j) {
          const double* tf = j == body_count ? ground : objects + j * 16;
          const double value = enter(kind[j], size + 3 * j, local_origins[j],
                                     into(tf, direction, false));
          if (value > 0.15 && value < depth) {
            depth = value;
            object = j;
          }
        }
        if (object < 0) continue;
        bool self = object < body_count;
        const Vector hit = point(camera, direction, depth);
        for (int j = 0; j < body_count && !self; ++j)
          self = signedDistance(kind[j], size + 3 * j,
                                into(objects + 16 * j, hit, true)) <= 0.001;
        const Vector local = wire({pixel.x * depth, pixel.y * depth, depth});
        const Vector measured = wire(point(camera, rotate(head, local), 1.0));
        const Vector delta = difference(measured, origin);
        const double length = norm(delta);
        const double z = head[2] * delta.x + head[6] * delta.y + head[10] * delta.z;
        if (z < 0.15 || z > 0.75 || length <= 0 || length - 0.025 <= 0.15 * length / z)
          continue;
        const Vector start = wire(point(origin, delta, 0.15 / z));
        const Vector end = self ? wire(point(measured, delta, -0.025 / length)) : measured;
        const Vector segment = difference(end, start);
        const double span = norm(segment);
        if (span < 0.05 || span > 1.5) continue;
        const double limit = self ? span : std::max(0.0, span - 0.025);
        for (int j = 0; j < count; ++j) {
          const int target = eligible[j];
          const double* center = centers + 3 * target;
          const int slot = (first + target) * 2 + static_cast<int>(self);
          auto sample = [&](const Vector& p, int k) {
            const double spare = 0.025 - std::max({std::abs(p.x - center[0]),
                std::abs(p.y - center[1]), std::abs(p.z - center[2])});
            if (spare <= best[4 * slot]) return;
            best[4 * slot] = spare;
            best[4 * slot + 1] = p.x;
            best[4 * slot + 2] = p.y;
            best[4 * slot + 3] = p.z;
            labels[3 * slot] = i;
            labels[3 * slot + 1] = object;
            labels[3 * slot + 2] = k;
          };
          double lo = 0.0, hi = limit;
          if (clipAxis(start.x - center[0], segment.x / span, padded_half, lo, hi) &&
              clipAxis(start.y - center[1], segment.y / span, padded_half, lo, hi) &&
              clipAxis(start.z - center[2], segment.z / span, padded_half, lo, hi)) {
            const int first_k = std::max(0, int(std::floor(lo / 0.025)) - 1);
            const int last_k = int(std::ceil(hi / 0.025)) + 1;
            for (int k = first_k; k <= last_k && k * 0.025 < limit; ++k)
              sample(point(start, segment, (k * 0.025) / span), k);
          }
          if (self) sample(end, -1);
        }
      }
    }
  }
}
