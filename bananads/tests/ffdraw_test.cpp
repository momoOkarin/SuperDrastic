// Which frames fast-forward draws (src/ffdraw.h, kms.ff_draw): every frame at normal speed and with "every"; one a
// refresh (or every two, or every N) while fast-forwarding, whatever the frames' own length; always the first frame, a
// forced one and one a display capture reads.
#include <cstdio>
#include <string>

#include "ffdraw.h"

using namespace bananads;

static int fails = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            fails++;                                                     \
        }                                                                \
    } while (0)

// The frames a run draws: one every `frame_us`, starting a second into the run (the clock is never 0 there, as
// "no frame drawn yet" is 0), `frames` of them.
static int drawn(FfDraw mode, bool ff, long long frame_us, int frames, double period_us = 16666.7, bool capture = false,
                double refreshes = 0) {
    const long long every = ff_draw_every_us(mode, period_us, refreshes);
    const long long t0 = 1000000;
    long long last = 0;
    int n = 0;
    for (int i = 0; i < frames; i++) {
        const long long now = t0 + (long long)i * frame_us;
        if (ff_draw_frame(mode, ff, now, last, every, false, capture)) {
            n++;
            last = now;
        }
    }
    return n;
}

int main() {
    // the setting's text
    CHECK(ff_draw_of("every") == FfDraw::Every);
    CHECK(ff_draw_of("half") == FfDraw::Half);
    CHECK(ff_draw_of("refresh") == FfDraw::Refresh);
    CHECK(ff_draw_of("") == FfDraw::Refresh);
    CHECK(ff_draw_of("1") == FfDraw::Refresh);
    // ...or a number of refreshes: 1 is a refresh, anything more draws as "half" does, at its own interval
    CHECK(ff_draw_refreshes("3") == 3);
    CHECK(ff_draw_refreshes("2.5") == 2.5);
    CHECK(ff_draw_refreshes("half") == 0);
    CHECK(ff_draw_refreshes("0") == 0);
    CHECK(ff_draw_refreshes("3x") == 0);
    CHECK(ff_draw_of("2") == FfDraw::Half);
    CHECK(ff_draw_of("3") == FfDraw::Half);
    CHECK(ff_draw_of("0") == FfDraw::Refresh);

    // how long after a drawn frame the next one may be drawn
    CHECK(ff_draw_every_us(FfDraw::Every, 16666.7) == 0);
    CHECK(ff_draw_every_us(FfDraw::Refresh, 16666.7) == 15000);
    CHECK(ff_draw_every_us(FfDraw::Half, 16666.7) == 30000);
    CHECK(ff_draw_every_us(FfDraw::Half, 16666.7, 3) == 45000);
    CHECK(ff_draw_every_us(FfDraw::Half, 16666.7, 2) == 30000);
    CHECK(ff_draw_every_us(FfDraw::Refresh, 16666.7, 1) == 15000);

    // normal speed: every frame, whatever the setting
    for (FfDraw m : {FfDraw::Every, FfDraw::Refresh, FfDraw::Half}) {
        CHECK(drawn(m, false, 16666, 60) == 60);
        CHECK(drawn(m, false, 5555, 60) == 60);
    }

    // "every": as before
    CHECK(drawn(FfDraw::Every, true, 5555, 60) == 60);

    // 3x (a frame every 5.56 ms): one in three, 60 a second; 2x: one in two; Max at Mario Kart DS's 8.7 ms a frame:
    // one in two
    CHECK(drawn(FfDraw::Refresh, true, 5555, 60) == 20);
    CHECK(drawn(FfDraw::Refresh, true, 8333, 60) == 30);
    CHECK(drawn(FfDraw::Refresh, true, 8700, 60) == 30);
    // ...and one a refresh either way, whatever the frames' own length (the threshold is nine tenths of one, so a
    // frame a little under a third of a refresh doesn't beat between two and three frames)
    CHECK(drawn(FfDraw::Refresh, true, 5000, 60) == 20);
    CHECK(drawn(FfDraw::Refresh, true, 6000, 60) == 20);

    // "half": one every two refreshes (30 a second: 1 in 6 at 3x, 1 in 4 at 2x)
    CHECK(drawn(FfDraw::Half, true, 5555, 60) == 10);
    CHECK(drawn(FfDraw::Half, true, 8333, 60) == 15);

    // one every three refreshes (20 a second: 1 in 9 at 3x, 1 in 6 at 2x)
    CHECK(drawn(FfDraw::Half, true, 5555, 60, 16666.7, false, 3) == 7);
    CHECK(drawn(FfDraw::Half, true, 8333, 60, 16666.7, false, 3) == 10);

    // a run barely faster than real time draws every frame (15.1 ms a frame is over the threshold)
    CHECK(drawn(FfDraw::Refresh, true, 15100, 60) == 60);

    // the first frame, a forced one and a captured one are always drawn
    const long long every = ff_draw_every_us(FfDraw::Refresh, 16666.7);
    CHECK(ff_draw_frame(FfDraw::Refresh, true, 1000000, 0, every, false, false));
    CHECK(ff_draw_frame(FfDraw::Refresh, true, 1005000, 0, every, true, false));
    CHECK(ff_draw_frame(FfDraw::Refresh, true, 1005000, 0, every, false, true));
    // ...and one that is none of them, 5 ms after a drawn frame, is not; 16 ms after one, it is
    CHECK(!ff_draw_frame(FfDraw::Refresh, true, 1005000, 1000000, every, false, false));
    CHECK(ff_draw_frame(FfDraw::Refresh, true, 1016000, 1000000, every, false, false));
    // a capture in every frame draws every frame, whatever the speed
    CHECK(drawn(FfDraw::Refresh, true, 5555, 60, 16666.7, true) == 60);

    if (fails) {
        fprintf(stderr, "%d check(s) failed\n", fails);
        return 1;
    }
    printf("ffdraw: all checks passed\n");
    return 0;
}
