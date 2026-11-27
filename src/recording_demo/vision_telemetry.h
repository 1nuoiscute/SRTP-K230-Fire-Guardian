#ifndef SRTP_VISION_TELEMETRY_H
#define SRTP_VISION_TELEMETRY_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstddef>

// Original VI1 RGB coordinates, before the LCD rotation or data-page overlay.
template<class Boxes>
void emit_vision(unsigned seq, double captured_at, unsigned width, unsigned height,
                 const Boxes &boxes)
{
    constexpr std::size_t max_boxes = 12;
    char record[1024];
    int used = std::snprintf(record, sizeof record, "SRTP_VIS1 %u %llu %u %u %u",
                             seq, static_cast<unsigned long long>(captured_at * 1000),
                             width, height, static_cast<unsigned>(boxes.size()));
    if (used < 0 || static_cast<std::size_t>(used) >= sizeof record) return;
    for (std::size_t i = 0; i < std::min(boxes.size(), max_boxes); ++i) {
        const auto &b = boxes[i];
        const auto left = static_cast<unsigned>(std::floor(b.x1));
        const auto top = static_cast<unsigned>(std::floor(b.y1));
        const auto right = static_cast<unsigned>(std::ceil(b.x2));
        const auto bottom = static_cast<unsigned>(std::ceil(b.y2));
        const auto size = sizeof record - static_cast<std::size_t>(used);
        const int written = std::snprintf(record + used, size, " %u %u %u %u %.4f",
                                          left, top, right, bottom, static_cast<double>(b.score));
        if (written < 0 || static_cast<std::size_t>(written) >= size) return;
        used += written;
    }
    std::puts(record);
}
#endif
