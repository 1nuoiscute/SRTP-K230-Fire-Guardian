/* Host test with real BGRA assets. Link with -Wl,--wrap=clock_gettime. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "../status_cache.h"

int panel_init(const char *);
void panel_close(void);
int panel_update(void);
void panel_paint(unsigned char *);

static const char *line;
static long now = 100;
static unsigned char image[536 * 348 * 4], previous[sizeof(image)];

int __wrap_clock_gettime(clockid_t id, struct timespec *ts)
{
    assert(id == CLOCK_MONOTONIC);
    ts->tv_sec = now;
    ts->tv_nsec = 0;
    return 0;
}

int demo_status_snapshot(char *dst, size_t capacity)
{
    if (!line) return -1;
    return snprintf(dst, capacity, "%s", line);
}

static void check(long t, const char *status, int changed)
{
    now = t;
    line = status;
    assert(panel_update() == changed);
    memset(image, 0, sizeof(image));
    panel_paint(image);
    assert((memcmp(previous, image, sizeof(image)) != 0) == changed);
    memcpy(previous, image, sizeof(image));
}

int main(int argc, char **argv)
{
    assert(argc == 2 && panel_init(argv[1]) == 0);
    check(100, NULL, 1);
    check(101, NULL, 0);
    check(102, "v2 1 1 25.11 60 1 1013 0 -1 -1", 1);
    check(107, "v2 2 1 25.12 60 1 1013 0 -1 -1", 0);
    check(110, NULL, 0);
    check(111, "v2 3 1 25.21 60 1 1013 0 -1 -1", 1);
    check(112, "v2 4 1 25.21 60 1 1013 1 -1 -1", 1);
    check(113, "v2 5 1 25.21 60 1 1013 1 375 600", 1);
    check(118, "v2 5 1 25.21 60 1 1013 1 375 600", 0);
    check(119, "invalid", 1);
    check(120, NULL, 0);
    check(121, "v1 6 1 25 60 1 1013 1", 1);
    panel_close();
    puts("Panel updates match visible pixels");
}
