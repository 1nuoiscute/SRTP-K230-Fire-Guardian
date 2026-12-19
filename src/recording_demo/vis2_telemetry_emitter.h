#ifndef SRTP_VIS2_TELEMETRY_EMITTER_H
#define SRTP_VIS2_TELEMETRY_EMITTER_H
/* Optional sole-writer adapter. No KPU, UI, allocator, stdio stream or locale.
 * The capture thread passes a bounded value copy to a worker. Only that worker
 * calls publish. This provides atomic visibility, not durability or a deadline. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h> /* rename */
#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#define SRTP_VIS_MAX 12
#define SRTP_VIS2_BUFFER 768
typedef struct {
    uint32_t x1, y1, x2, y2, score; /* millionths, original unrotated VI1 frame */
} SrtpBoxV2;

typedef struct {
    uint64_t session, seq, ts_ms;
    uint32_t width, height, box_count, max_conf;
    char model_sha_prefix[17];
    SrtpBoxV2 boxes[SRTP_VIS_MAX]; /* descending score, count before truncation */
} SrtpVisionV2;

static inline int srtp_vis2_box(SrtpBoxV2 *out, uint32_t width, uint32_t height,
                                 double x1, double y1, double x2, double y2, double score)
{
    if (!out || width > 4096 || height > 4096 ||
        !(0 <= x1 && x1 < x2 && x2 <= width && 0 <= y1 && y1 < y2 && y2 <= height &&
          .25 <= score && score <= 1)) return -1;
    SrtpBoxV2 b = {(uint32_t)(x1 * 1000000 / width + .5), (uint32_t)(y1 * 1000000 / height + .5),
                   (uint32_t)(x2 * 1000000 / width + .5), (uint32_t)(y2 * 1000000 / height + .5),
                   (uint32_t)(score * 1000000 + .5)};
    if (b.x1 >= b.x2 || b.y1 >= b.y2) return -1;
    *out = b;
    return 0;
}

static inline char *srtp_vis2_number(char *p, uint64_t n)
{
    char digits[20];
    size_t k = 0;
    do {
        digits[k++] = (char)('0' + n % 10);
        n /= 10;
    } while (n);
    *p++ = ' ';
    while (k) *p++ = digits[--k];
    return p;
}

#ifdef __cplusplus
/* Accept single_owner_vision.cc's Box array without adding any C++ library dependency.
 * "out" is unchanged on failure. A successful copy owns no pointers to the source. */
template<class Detection>
static inline bool srtp_vis2_pack(SrtpVisionV2 *out, uint64_t session, uint64_t seq, uint64_t ts_ms,
                                  uint32_t w, uint32_t h, const char (&prefix)[17],
                                  const Detection *detections, size_t count)
{
    if (!out || !session || !seq || !w || !h || w > 4096 || h > 4096 ||
        count > 100 || (count && !detections) || prefix[16] ||
        strspn(prefix, "0123456789abcdef") != 16) return false;
    SrtpVisionV2 next{};
    next.session = session;
    next.seq = seq;
    next.ts_ms = ts_ms;
    next.width = w;
    next.height = h;
    next.box_count = (uint32_t)count;
    memcpy(next.model_sha_prefix, prefix, 17);
    for (size_t i = 0; i < count && i < SRTP_VIS_MAX; ++i) {
        const Detection &b = detections[i];
        if (srtp_vis2_box(&next.boxes[i], w, h, b.x1, b.y1, b.x2, b.y2, b.score) ||
            (i && next.boxes[i].score > next.boxes[i-1].score)) return false;
    }
    next.max_conf = count ? next.boxes[0].score : 0;
    *out = next;
    return true;
}
#endif

/* Upper bound 9 + 3*21 + 4*11 + 17 + 12*5*8 + LF + NUL = 615. */
static inline size_t srtp_vis2_encode(char *out, size_t capacity, const SrtpVisionV2 *v)
{
    if (!out || capacity < SRTP_VIS2_BUFFER || !v || !v->session || !v->seq ||
        !v->width || !v->height || v->width > 4096 || v->height > 4096 || v->box_count > 100 ||
        v->model_sha_prefix[16] || strspn(v->model_sha_prefix, "0123456789abcdef") != 16 ||
        v->max_conf != (v->box_count ? v->boxes[0].score : 0)) return 0;
    memcpy(out, "SRTP_VIS2", 9);
    char *p = out + 9;
    p = srtp_vis2_number(p, v->session);
    p = srtp_vis2_number(p, v->seq);
    p = srtp_vis2_number(p, v->ts_ms);
    p = srtp_vis2_number(p, v->width);
    p = srtp_vis2_number(p, v->height);
    p = srtp_vis2_number(p, v->box_count);
    p = srtp_vis2_number(p, v->max_conf);
    *p++ = ' ';
    memcpy(p, v->model_sha_prefix, 16);
    p += 16;
    uint32_t prev = 1000000;
    for (unsigned i = 0; i < v->box_count && i < SRTP_VIS_MAX; ++i) {
        const SrtpBoxV2 *b = &v->boxes[i];
        if (b->x1 >= b->x2 || b->x2 > 1000000 || b->y1 >= b->y2 || b->y2 > 1000000 ||
            b->score < 250000 || b->score > prev) return 0;
        prev = b->score;
        p = srtp_vis2_number(p, b->x1);
        p = srtp_vis2_number(p, b->y1);
        p = srtp_vis2_number(p, b->x2);
        p = srtp_vis2_number(p, b->y2);
        p = srtp_vis2_number(p, b->score);
    }
    *p++ = '\n';
    *p = '\0';
    return (size_t)(p-out);
}

static inline int srtp_vis2_publish(const char *path, const SrtpVisionV2 *v)
{
    char tmp[512], line[SRTP_VIS2_BUFFER];
    const size_t n = srtp_vis2_encode(line, sizeof line, v);
    if (!path || !*path || !n) return -1;
    const size_t len = strlen(path);
    if (len > sizeof tmp - sizeof ".next") return -1;
    memcpy(tmp, path, len);
    memcpy(tmp + len, ".next", sizeof ".next");
    /* Refuse a symlink, foreign writer or stale temporary left by a crash. */
#ifdef _WIN32
    const int fd = _open(tmp, _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
    const int fd = open(tmp, O_CREAT | O_EXCL | O_WRONLY, 0640);
#endif
    if (fd < 0) return -1;
    size_t done = 0;
    while (done < n) {
#ifdef _WIN32
        const int part = _write(fd, line+done, (unsigned)(n-done));
#else
        const ssize_t part = write(fd, line+done, n-done);
#endif
        if (part < 0 && errno == EINTR) continue;
        if (part <= 0) break;
        done += (size_t)part;
    }
#ifdef _WIN32
    if (!_close(fd) && done == n && MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING)) return 0;
    (void)_unlink(tmp);
#else
    if (!close(fd) && done == n && !rename(tmp, path)) return 0;
    (void)unlink(tmp);
#endif
    return -1;
}
#endif
