/* Host-only fixture, no output outside the caller's private temporary directory. */
#include "vis2_telemetry_emitter.h"
#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (0)

int main(void)
{
    SrtpVisionV2 v;
    char line[SRTP_VIS2_BUFFER], long_path[520];
    memset(&v, 0, sizeof v);
    memset(long_path, 'x', sizeof long_path);
    long_path[sizeof long_path-1] = 0;
    v.width = 1280;
    v.height = 720;
    v.session = UINT64_MAX;
    v.seq = 1;
    memcpy(v.model_sha_prefix, "ea58a3f3dd33a3e3", 17);
    CHECK(!srtp_vis2_encode(line, 64, &v));
    CHECK(srtp_vis2_encode(line, sizeof line, &v) == strlen(
        "SRTP_VIS2 18446744073709551615 1 0 1280 720 0 0 ea58a3f3dd33a3e3\n"));
    CHECK(!strcmp(line, "SRTP_VIS2 18446744073709551615 1 0 1280 720 0 0 ea58a3f3dd33a3e3\n"));
    CHECK(!srtp_vis2_publish("empty.v2", &v));
    CHECK(!srtp_vis2_publish("latest.v2", &v));
    CHECK(srtp_vis2_publish(long_path, &v) < 0);
    CHECK(srtp_vis2_publish(NULL, &v) < 0 && srtp_vis2_publish("", &v) < 0);
    CHECK(srtp_vis2_publish("blocked.v2", &v) < 0);
    CHECK(srtp_vis2_publish("is_directory", &v) < 0);
    CHECK(srtp_vis2_box(v.boxes, 1280, 720, -1, 0, 6, 7, .8) < 0);
    CHECK(srtp_vis2_box(v.boxes, 1280, 720, 0, 0, .00001, 7, .8) < 0);
    CHECK(srtp_vis2_box(v.boxes, 1280, 720, 0, 0, 6, 7, .249999) < 0);
    CHECK(!srtp_vis2_box(v.boxes, 1280, 720, 0, 0, 1280, 720, 1));
    v.seq = 2;
    v.ts_ms = 111;
    v.box_count = 1;
    v.max_conf = 1000000;
    CHECK(!srtp_vis2_publish("latest.v2", &v));
    v.box_count = 12;
    for (unsigned i = 1; i < 12; ++i)
        CHECK(!srtp_vis2_box(&v.boxes[i], 1280, 720, 64, 72, 128, 144, i == 11 ? .25 : .75));
    CHECK(!srtp_vis2_publish("twelve.v2", &v));
    v.seq = UINT64_MAX;
    v.ts_ms = UINT64_MAX;
    v.box_count = 100;
    CHECK(!srtp_vis2_publish("truncated.v2", &v));
    v.box_count = 101;
    CHECK(srtp_vis2_publish("latest.v2", &v) < 0);
    v.box_count = 12;
    v.boxes[11].score = 750001;
    CHECK(srtp_vis2_publish("latest.v2", &v) < 0);
    v.boxes[11].score = 249999;
    CHECK(srtp_vis2_publish("latest.v2", &v) < 0);
    v.boxes[11].score = 250000;
    v.boxes[11].x2 = 1000001;
    CHECK(srtp_vis2_publish("latest.v2", &v) < 0);
    v.box_count = 1;
    v.max_conf--;
    CHECK(srtp_vis2_publish("latest.v2", &v) < 0);
    v.max_conf++;
    v.model_sha_prefix[1] = 'A';
    CHECK(srtp_vis2_publish("latest.v2", &v) < 0);
#ifdef __cplusplus
    struct Box { float x1, y1, x2, y2, score; };
    Box detections[2] = {{64, 72, 128, 144, .875f}, {63, 71, 125, 140, .25f}};
    const char model[17] = "ea58a3f3dd33a3e3";
    CHECK(srtp_vis2_pack(&v, 8, 9, 10, 1280, 720, model, detections, 2));
    detections[1].score = 1;
    CHECK(!srtp_vis2_pack(&v, 8, 10, 11, 1280, 720, model, detections, 2));
    CHECK(v.seq == 9 && v.boxes[1].score == 250000);
    CHECK(!srtp_vis2_publish("draft.v2", &v));
    CHECK(srtp_vis2_pack<Box>(&v, 8, 10, 11, 1280, 720, model, nullptr, 0));
    CHECK(v.box_count == 0 && v.max_conf == 0);
#endif
    return 0;
}
