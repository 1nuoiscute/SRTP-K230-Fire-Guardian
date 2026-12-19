#ifndef SRTP_MQ2_CONFIG_H
#define SRTP_MQ2_CONFIG_H
#include <stdio.h>
#include <string.h>

/* Same decimal keys as fire_guard.sh. No shell execution in the readers. */
#define SRTP_GUARD_CONFIG "/etc/srtp_fireguard.conf"
#define SRTP_MQ2_DISPLAY "/sharefs/srtp_clean/ui_overlay/status_ram/status.txt.mq2"

typedef struct { int base, clear, alarm; } Mq2Config;

static inline int mq2_valid(Mq2Config c)
{
    return 0 <= c.base && c.base <= c.clear && c.clear < c.alarm && c.alarm <= 5000;
}

static inline Mq2Config mq2_load(const char *path)
{
    Mq2Config c = {-1, -1, -1}, invalid = {-1, -1, -1};
    FILE *f = fopen(path, "r");
    if (!f) return invalid;
    char line[256];
    int bad = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strchr(line, '\n') && !feof(f)) { bad = 1; break; }
        char *p = line + strspn(line, " \t");
        if (strncmp(p, "MQ2_", 4)) continue;
        char *eq = strchr(p, '=');
        if (!eq) { bad = 1; break; }
        *eq++ = '\0';
        int *target = !strcmp(p, "MQ2_ALARM_MV") ? &c.alarm :
                      !strcmp(p, "MQ2_CLEAR_MV") ? &c.clear :
                      !strcmp(p, "MQ2_BASE_MV") ? &c.base : NULL;
        size_t digits = strspn(eq, "0123456789");
        const char *end = eq + digits;
        end += strspn(end, " \t\r\n");
        if (!target || *target != -1 || digits == 0 || digits > 4 ||
            (*end && *end != '#')) { bad = 1; break; }
        *target = 0;
        for (size_t i = 0; i < digits; ++i) *target = 10 * *target + eq[i] - '0';
    }
    if (ferror(f)) bad = 1;
    if (fclose(f) || bad || !mq2_valid(c)) return invalid;
    return c;
}

static inline int mq2_alarm(Mq2Config c, int mv, int previous)
{
    return mq2_valid(c) && (previous ? mv > c.clear : mv >= c.alarm);
}

static inline int mq2_percent(Mq2Config c, int mv)
{
    if (!mq2_valid(c) || mv < 0 || mv > 5000) return -1;
    if (mv <= c.base) return 0;
    if (mv >= c.alarm) return 100;
    return (mv - c.base) * 100 / (c.alarm - c.base);
}

/* Linux bridge publishes a read-only copy before its first v2 status line.
 * Empty sidecar explicitly invalidates a previously configured display. */
static inline int mq2_publish(const char *status_path, Mq2Config c)
{
    char dest[512], tmp[520];
    int n = snprintf(dest, sizeof dest, "%s.mq2", status_path);
    if (n < 0 || (size_t)n >= sizeof dest) return -1;
    n = snprintf(tmp, sizeof tmp, "%s.next", dest);
    if (n < 0 || (size_t)n >= sizeof tmp) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int ok = !mq2_valid(c) || fprintf(f, "MQ2_BASE_MV=%d\nMQ2_CLEAR_MV=%d\nMQ2_ALARM_MV=%d\n",
                                     c.base, c.clear, c.alarm) > 0;
    if (fclose(f) == 0 && ok && rename(tmp, dest) == 0) return 0;
    (void)remove(tmp);
    return -1;
}
#endif
