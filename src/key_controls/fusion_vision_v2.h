#ifndef SRTP_FUSION_VISION_V2_H
#define SRTP_FUSION_VISION_V2_H
/* Keep the original producer API on a single, allocation-free wire implementation. */
#include "../recording_demo/vis2_telemetry_emitter.h"
static inline int srtp_vision_publish(const char *path, const SrtpVisionV2 *v)
{
    return srtp_vis2_publish(path, v);
}
#endif
