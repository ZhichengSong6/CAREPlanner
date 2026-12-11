// Batched O3 for retained decision-start map points; use the same Mesh::cast.
extern "C" void etp_o3_labels_batch(const void* const* handles,
    const double* bodies, const double* heads, const double* points,
    const double* scene_boxes, int candidates, int n, int meshes, int box_count,
    double tan_h, double tan_v, unsigned char* output) {
  #pragma omp parallel for collapse(2) schedule(dynamic,64)
  for (int i = 0; i < candidates; ++i) {
    for (int j = 0; j < n; ++j) {
      for (int s = 0; s < 8; ++s) {
        auto* out = output + (i*n+j)*8+s;
        *out = 0;
        const auto* H = heads+(i*8+s)*16;
        const V start = {{H[3], H[7], H[11]}};
        const V target = {{points[j*3],points[j*3+1],points[j*3+2]}};
        V delta = sub(target,start);
        double local[3] = {};
        for (int k=0; k<3; ++k)
          for (int m=0; m<3; ++m)
            local[k] += H[m*4+k]*delta[m];
        const double z=local[2];
        if (z < .02 || z > .75 || std::abs(local[0]) > z*tan_h ||
            std::abs(local[1]) > z*tan_v) continue;
        const double near=.02/z;
        constexpr double far=1.-1e-9;
        const double ground=std::abs(delta[2]) > 1e-15
            ? -start[2]/delta[2] : 1e100;
        if (ground>near && ground<far) continue;
        bool blocked=false;
        for (int b=0; b<box_count; ++b) {
          const auto* box=scene_boxes+6*b;
          double entry=-1e100, exit=1e100;
          bool outside=false;
          for (int k=0; k<3; ++k) {
            if (std::abs(delta[k])<1e-15) {
              if (start[k]<box[k] || start[k]>box[k+3]) outside=true;
            } else {
              const double a=(box[k]-start[k])/delta[k], z=(box[k+3]-start[k])/delta[k];
              entry=std::max(entry,std::min(a,z));
              exit=std::min(exit,std::max(a,z));
            }
          }
          if (!outside && entry<=exit && exit>=near && entry<far) {blocked=true;break;}
        }
        if (blocked) continue;
        double best=far;
        for (int part=0; part<meshes; ++part) {
          const auto* T=bodies+(i*meshes+part)*16;
          V o={}, d={};
          for (int k=0; k<3; ++k)
            for (int m=0; m<3; ++m) {
              o[k]+=T[m*4+k]*(start[m]-T[m*4+3]);
              d[k]+=T[m*4+k]*delta[m];
            }
          static_cast<const Mesh*>(handles[part])->cast(0,o,d,near,best);
          if (best<far) break;
        }
        *out=best>=far;
      }
    }
  }
}
