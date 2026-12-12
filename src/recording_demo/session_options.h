#ifndef SRTP_SESSION_OPTIONS_H
#define SRTP_SESSION_OPTIONS_H
#include <string.h>

struct session_options {
    int profile;
    int camera_only;
    unsigned seconds;
};

static inline int session_profile(const char *mhz)
{
    if (!strcmp(mhz, "200")) return 2;
    if (!strcmp(mhz, "400")) return 1;
    if (!strcmp(mhz, "800")) return 0;
    return -1;
}

/* Both sides parse the same argv suffix. Legacy control stays at 200 MHz.
 * Timed runs are explicit so a typo cannot accidentally select profile 0. */
static inline int session_options_parse(int count, char **args, struct session_options *out)
{
    if (count != 1 && count != 3) return -1;
    out->camera_only = strcmp(args[0], "camera-only") == 0;
    out->profile = 2;
    out->seconds = 0;
    if (count == 1)
        return strcmp(args[0], "control") && strcmp(args[0], "selftest") ? -1 : 0;
    if (!out->camera_only && strcmp(args[0], "control")) return -1;
    out->profile = session_profile(args[1]);
    if (out->profile < 0) return -1;
    for (const char *p = args[2]; *p; ++p) {
        if (*p < '0' || *p > '9') return -1;
        out->seconds = out->seconds * 10 + (unsigned)(*p - '0');
        if (out->seconds > 7200) return -1;
    }
    return out->seconds ? 0 : -1;
}
#endif
