/* Linux host only. Link with --wrap to run the real launcher without a board. */
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include "k_pm_ioctl.h"

int __real_open(const char *, int, ...);
int __wrap_open(const char *path, int flags, ...)
{
    if (strcmp(path, "/dev/pm")) abort();
    return __real_open("/dev/null", flags);
}

int __wrap_ioctl(int fd, unsigned long op, ...)
{
    static int profile, writes;
    (void)fd;
    va_list ap;
    va_start(ap, op);
    int rc = 0;
    switch (op) {
    case K_IOC_PM_GET_PROFILE:
        va_arg(ap, _k_pm_domain_profile *)->index =
            writes == 1 && getenv("BAD_READBACK") ? -1 : profile;
        break;
    case K_IOC_PM_GET_GOVERNOR:
        va_arg(ap, _k_pm_domain_governor *)->governor = PM_GOVERNOR_MANUAL;
        break;
    case K_IOC_PM_GET_PROFILES: {
        _k_pm_domain_profiles *table = va_arg(ap, _k_pm_domain_profiles *);
        table->number = 4;
        for (int i = 0; i < 4; ++i) {
            table->profiles[i].freq = 800000000 >> i;
            table->profiles[i].volt = 800000;
        }
        break;
    }
    case K_IOC_PM_SET_PROFILE:
        profile = va_arg(ap, _k_pm_domain_profile *)->index;
        if (++writes == 2 && getenv("BAD_RESTORE")) rc = -1;
        break;
    default:
        abort();
    }
    va_end(ap);
    return rc;
}
