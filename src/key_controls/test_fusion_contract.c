/* Host-only fixture. Writes to a new private test directory, never to board paths. */
#include <assert.h>
#include "fusion_vision_v2.h"
#include "mq2_config.h"

int main(int argc, char **argv)
{
    assert(argc == 2);
    Mq2Config c = mq2_load(argv[1]);
    assert(mq2_valid(c));
    assert(mq2_percent(c, -1) == -1 && mq2_percent(c, 5001) == -1);
    assert(mq2_percent(c, c.base) == 0);
    assert(mq2_percent(c, c.alarm) == 100);
    assert(mq2_percent(c, c.alarm - 1) < 100);
    assert(!mq2_alarm(c, c.alarm - 1, 0));
    assert(mq2_alarm(c, c.alarm, 0));
    assert(mq2_alarm(c, c.clear + 1, 1));
    assert(!mq2_alarm(c, c.clear, 1));
    assert(!mq2_valid(mq2_load("missing.conf")));
    assert(mq2_publish("status.txt", c) == 0);
    Mq2Config copy = mq2_load("status.txt.mq2");
    assert(copy.base == c.base && copy.clear == c.clear && copy.alarm == c.alarm);

    SrtpVisionV2 v;
    memset(&v, 0, sizeof v);
    v.session = 199;
    v.seq = 999;
    v.ts_ms = UINT64_C(12345678901234);
    v.width = 1280;
    v.height = 720;
    memcpy(v.model_sha_prefix, "abcdef0123456789", 17);
    assert(srtp_vision_publish("empty.v2", &v) == 0);
    ++v.seq;
    v.box_count = 15;
    v.max_conf = 920000;
    for (unsigned i = 0; i < SRTP_VIS_MAX; ++i) {
        SrtpBoxV2 box = {10000, 20000, 300000, 350000, v.max_conf - i};
        v.boxes[i] = box;
    }
    assert(srtp_vision_publish("snapshot.v2", &v) == 0);
    v.boxes[0].x2 = 10000;
    assert(srtp_vision_publish("snapshot.v2", &v) < 0);
    return 0;
}
