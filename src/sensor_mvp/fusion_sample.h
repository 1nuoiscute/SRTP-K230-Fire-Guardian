#ifndef SRTP_FUSION_SAMPLE_H
#define SRTP_FUSION_SAMPLE_H

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

/* Same Linux clock domain as /proc/uptime, including suspend time. */
static uint64_t fusion_boot_ns(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_BOOTTIME, &now) != 0) return 0;
    return (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_nsec;
}

/* One writer, RAM only. Preserve the last complete publication on failure. */
static int fusion_publish(const char *path, uint64_t producer,
                          uint64_t temp_seq, uint64_t temp_ms, int temp_ok, double temp_c,
                          uint64_t mq_seq, uint64_t mq_ms, int mq_ok, int mq_mv)
{
    char next[256];
    int length = snprintf(next, sizeof next, "%s.next", path);
    if (length < 0 || (size_t)length >= sizeof next) return -1;
    FILE *file = fopen(next, "w");
    if (!file) return -1;
    int written = fprintf(file, "v1 %" PRIu64 " %" PRIu64 " %" PRIu64 " %d %.2f "
                          "%" PRIu64 " %" PRIu64 " %d %d\n",
                          producer, temp_seq, temp_ms, !!temp_ok, temp_ok ? temp_c : 0,
                          mq_seq, mq_ms, !!mq_ok, mq_ok ? mq_mv : 0);
    int closed = fclose(file);
    if (written > 0 && closed == 0 && rename(next, path) == 0) return 0;
    (void)unlink(next);
    return -1;
}
#endif
