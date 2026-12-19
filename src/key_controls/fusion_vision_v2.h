#ifndef SRTP_FUSION_VISION_V2_H
#define SRTP_FUSION_VISION_V2_H
/* Optional producer-side contract; independent of the KPU and display headers.
 * The wire format is one ASCII line, never a dump of a compiler-padded struct.
 * Call from a sole writer worker, not from the render/capture loop. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define SRTP_VIS_MAX 12
typedef struct {
    uint32_t x1, y1, x2, y2, score; /* normalized millionths, VI1 orientation */
} SrtpBoxV2;

typedef struct {
    uint64_t session, seq, ts_ms;
    uint32_t width, height, box_count, max_conf;
    char model_sha_prefix[17];
    SrtpBoxV2 boxes[SRTP_VIS_MAX]; /* descending score; count before truncation */
} SrtpVisionV2;

static inline int srtp_vision_publish(const char *path, const SrtpVisionV2 *v)
{
    char tmp[512];
    if (!path || !v || !v->session || !v->seq || !v->width || !v->height ||
        v->width > 4096 || v->height > 4096 || v->box_count > 100 ||
        v->model_sha_prefix[16] || strspn(v->model_sha_prefix, "0123456789abcdef") != 16 ||
        v->max_conf != (v->box_count ? v->boxes[0].score : 0)) return -1;
    uint32_t prev = 1000000;
    for (unsigned i = 0; i < v->box_count && i < SRTP_VIS_MAX; ++i) {
        const SrtpBoxV2 *b = &v->boxes[i];
        if (b->x1 >= b->x2 || b->x2 > 1000000 || b->y1 >= b->y2 || b->y2 > 1000000 ||
            b->score < 250000 || b->score > prev) return -1;
        prev = b->score;
    }
    int n = snprintf(tmp, sizeof tmp, "%s.next", path);
    if (n < 0 || (size_t)n >= sizeof tmp) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int good = fprintf(f, "SRTP_VIS2 %" PRIu64 " %" PRIu64 " %" PRIu64
                       " %" PRIu32 " %" PRIu32 " %" PRIu32 " %" PRIu32 " %s",
                       v->session, v->seq, v->ts_ms, v->width, v->height, v->box_count,
                       v->max_conf, v->model_sha_prefix) > 0;
    for (unsigned i = 0; good && i < v->box_count && i < SRTP_VIS_MAX; ++i) {
        const SrtpBoxV2 *b = &v->boxes[i];
        good = fprintf(f, " %" PRIu32 " %" PRIu32 " %" PRIu32 " %" PRIu32 " %" PRIu32,
                       b->x1, b->y1, b->x2, b->y2, b->score) > 0;
    }
    if (fputc('\n', f) == EOF) good = 0;
    if (fclose(f) == 0 && good && rename(tmp, path) == 0) return 0;
    (void)remove(tmp);
    return -1;
}
#endif
