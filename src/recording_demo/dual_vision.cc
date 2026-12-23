#include "dual_vision.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fire {
Model Model::invalid() { throw std::invalid_argument("unsupported fire tensor ABI"); }

void Model::preprocess(const unsigned char *rgb, size_t bytes, unsigned char *dst, size_t capacity) const {
    if (!rgb || !dst || bytes!=3*1280*720 || capacity<input_bytes())
        throw std::invalid_argument("VI1 RGB planar buffer");
    for (unsigned c=0; c<3; ++c) {
        auto *plane=dst+c*640*rows_;
        for (unsigned y=0; y<360; ++y) {
            const auto *p=rgb+c*1280*720+y*2560;
            for (unsigned x=0; x<640; ++x, p+=2)
                plane[y*640+x]=(p[0]+p[1]+p[1280]+p[1281]+2)/4;
        }
        std::fill(plane+640*360, plane+640*rows_, 114);
    }
}

static float area(const Box &b) { return (b.x2-b.x1)*(b.y2-b.y1); }
static bool overlaps(const Box &b, const Box &k) {
    const float w=std::min(b.x2,k.x2)-std::max(b.x1,k.x1);
    const float h=std::min(b.y2,k.y2)-std::max(b.y1,k.y1);
    if (w<=0 || h<=0) return false;
    const float intersection=w*h, total=area(b)+area(k)-intersection;
    return total>0 && intersection/total>.6f;
}

std::vector<Box> Model::decode(const float *raw, size_t count, Geometry g, float floor) const {
    if (!raw || count!=floats() || !g.width || !g.height || !g.resized_w || !g.resized_h ||
        g.resized_w>640 || g.resized_h>rows_ || !(floor>=.25f && floor<=1))
        throw std::invalid_argument("invalid fire output or geometry");
    const float sx=float(g.width)/g.resized_w, sy=float(g.height)/g.resized_h;
    const auto n=anchors_;
    std::vector<Box> candidates, kept;
    candidates.reserve(301);
    for (unsigned i=0; i<n; ++i) {
        const float score=raw[fire_*n+i];
        if (!std::isfinite(score) || score<floor || score>1) continue;
        const float x=raw[i], y=raw[n+i], w=raw[2*n+i], h=raw[3*n+i];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) ||
            !std::isfinite(h) || w<=0 || h<=0) continue;
        Box b{std::clamp((x-w/2)*sx,0.f,float(g.width)), std::clamp((y-h/2)*sy,0.f,float(g.height)),
              std::clamp((x+w/2)*sx,0.f,float(g.width)), std::clamp((y+h/2)*sy,0.f,float(g.height)), score};
        if (b.x2<=b.x1 || b.y2<=b.y1) continue;
        // Upper bound preserves anchor order on ties. Keep memory bounded even on dense outputs.
        auto pos=std::upper_bound(candidates.begin(), candidates.end(), score,
                                  [](float s, const Box &v){ return s>v.score; });
        candidates.insert(pos,b);
        if (candidates.size()>300) candidates.pop_back();
    }
    for (const auto &b:candidates) {
        if (std::none_of(kept.begin(),kept.end(),[&](const Box &k){return overlaps(b,k);}))
            kept.push_back(b);
        if (kept.size()==100) break;
    }
    return kept;
}

SrtpVisionV2 packet(uint64_t session, uint64_t seq, uint64_t ms, const char (&prefix)[17],
                    const std::vector<Box> &boxes, Geometry g) {
    SrtpVisionV2 v{};
    if (!srtp_vis2_pack(&v,session,seq,ms,g.width,g.height,prefix,boxes.data(),boxes.size()))
        throw std::invalid_argument("unrepresentable VIS2 record");
    return v;
}
} // namespace fire
