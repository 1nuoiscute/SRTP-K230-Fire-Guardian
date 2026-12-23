#pragma once
#include "vis2_telemetry_emitter.h"
#include <vector>

namespace fire {
struct Box { float x1, y1, x2, y2, score; };
struct Geometry { unsigned width, height, resized_w, resized_h; };
constexpr Geometry vi1{1280, 720, 640, 360};

class Model {
    unsigned rows_, channels_, anchors_, fire_;
    Model(unsigned rows, unsigned channels, unsigned anchors, unsigned fire)
        : rows_(rows), channels_(channels), anchors_(anchors), fire_(fire) {}
public:
    // Validate full shapes before creating or mapping either runtime tensor.
    template<class Shape>
    static Model identify(const Shape &in, const Shape &out, bool u8, bool f32) {
        if (u8 && f32 && in.size()==4 && out.size()==3 && in[0]==1 &&
            in[1]==3 && in[3]==640 && out[0]==1) {
            if (in[2]==640 && out[1]==84 && out[2]==8400) return {640,84,8400,7};
            if (in[2]==384 && out[1]==5 && out[2]==5040) return {384,5,5040,4};
        }
        return invalid();
    }
    size_t input_bytes() const { return 3u*640*rows_; }
    size_t floats() const { return channels_*anchors_; }
    const char *name() const { return rows_==640 ? "vendor80_640" : "native1_640x384"; }
    void preprocess(const unsigned char *rgb, size_t bytes, unsigned char *dst, size_t capacity) const;
    std::vector<Box> decode(const float *raw, size_t count, Geometry g=vi1, float floor=.25f) const;
private:
    static Model invalid();
};

SrtpVisionV2 packet(uint64_t session, uint64_t seq, uint64_t ms, const char (&prefix)[17],
                    const std::vector<Box> &boxes, Geometry g=vi1);
} // namespace fire
