// The FPS counter's reading (src/ratefit.h): a game at a steady rate reads that rate and keeps it, where doubling the
// frames of the last half second swung by two frames a second either way; a changed rate is the counter's within its
// two seconds; a tenth of what it shows changes by two tenths at a time.
#include "ratefit.h"
#include <cstdio>
#include <random>

using namespace bananads;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        fails++;
        std::printf("FAIL: %s\n", what);
    }
}

// A game at `fps`: its k-th frame starts k / fps seconds in, `jitter_us` late at the most, each on its own (the emulator
// is paced to the panels, and notes the start). The counter reads every `every_us`, its first reading `phase` frames
// after the start, each reading `loop_jitter_us` late at the most; a reading is (when the last frame started, how many
// frames by then). Reported once the fit's window is full, over 40 s: the fit's least and greatest rate, and the old
// reading's (the frames of the last half second, doubled).
static void steady(double fps, long long jitter_us, long long every_us, long long loop_jitter_us, double phase,
                   double* fit_min, double* fit_max, double* old_min, double* old_max) {
    std::mt19937_64 rng(20261219);
    std::uniform_int_distribution<long long> j(0, jitter_us), l(0, loop_jitter_us);
    RateFit fit;
    const double frame = 1e6 / fps;
    long long k = 0;                        // frames started so far
    double end = 0, next_end = frame + j(rng);   // when the last of them started; when the next one will
    double lo = 1e9, hi = 0, olo = 1e9, ohi = 0;
    long long ht[3] = {0, 0, 0}, hc[3] = {0, 0, 0};   // the last three readings' times and counts, the oldest first
    for (long long i = 0; i < 160; i++) {
        const double read = frame * phase + i * (double)every_us + l(rng);
        while (next_end <= read) {
            end = next_end;
            k++;
            next_end = (k + 1) * frame + j(rng);
        }
        if (i == 0) fit.reset((long long)end, k); else fit.add((long long)end, k);
        if (fit.size() == RateFit::N + 1) {
            const double r = fit.per_second();
            if (r < lo) lo = r;
            if (r > hi) hi = r;
        }
        ht[0] = ht[1]; hc[0] = hc[1];
        ht[1] = ht[2]; hc[1] = hc[2];
        ht[2] = (long long)read; hc[2] = k;
        if (i >= 2 && fit.size() == RateFit::N + 1) {   // two readings back to now: half a second
            const double old = (double)(hc[2] - hc[0]) * 1e6 / (double)(ht[2] - ht[0]);
            if (old < olo) olo = old;
            if (old > ohi) ohi = old;
        }
    }
    *fit_min = lo;
    *fit_max = hi;
    *old_min = olo;
    *old_max = ohi;
}

int main() {
    double lo, hi, olo, ohi;
    // Pokémon White at normal speed on the RG DS Plus: the panels' 59.999 Hz, a frame starting within half a
    // millisecond of its time, read every quarter second as the main loop gets round to it. First with the readings
    // falling just after a frame's start, where the loop's jitter moves a frame from one half second into the next
    steady(59.999, 500, 250000, 5000, 1.02, &lo, &hi, &olo, &ohi);
    std::printf("59.999 fps, read just after a frame: the fit %.3f-%.3f; the half second's frames doubled %.1f-%.1f\n",
                lo, hi, olo, ohi);
    check(lo > 59.95 && hi < 60.05, "59.999 fps reads 60.0");
    check(ohi - olo >= 2.0, "the old reading swings by two frames a second at least (the case this replaces)");
    // ...then between two frames' starts, where the old reading happened to stand still
    steady(59.999, 500, 250000, 5000, 1.5, &lo, &hi, &olo, &ohi);
    std::printf("59.999 fps, read between frames' starts: the fit %.3f-%.3f; the old %.1f-%.1f\n", lo, hi, olo, ohi);
    check(lo > 59.95 && hi < 60.05, "60.0 here too");

    // the loop is late by more than a frame (the menu open, a savestate)
    steady(59.999, 500, 250000, 20000, 1.02, &lo, &hi, &olo, &ohi);
    std::printf("59.999 fps, a reading within 20 ms: the fit %.3f-%.3f\n", lo, hi);
    check(lo > 59.95 && hi < 60.05, "still 60.0");

    steady(150.0, 500, 250000, 5000, 1.02, &lo, &hi, &olo, &ohi);
    std::printf("150 fps: the fit %.3f-%.3f\n", lo, hi);
    check(lo > 149.9 && hi < 150.1, "150 fps reads 150.0");

    steady(29.9995, 500, 250000, 5000, 1.02, &lo, &hi, &olo, &ohi);   // SoulSilver's map: a 3D frame every other one
    std::printf("30 fps: the fit %.3f-%.3f\n", lo, hi);
    check(lo > 29.9 && hi < 30.1, "30 fps reads 30.0");

    // the rate changes (fast-forward on: 60 -> 150): the fit's reading is the new one within its two seconds
    {
        RateFit fit;
        const long long step = 100000;   // a reading every 100 ms: two seconds is 21 readings
        long long t = 0, count = 0;
        for (int i = 0; i <= 100; i++) {
            const double fps = i < 20 ? 60.0 : 150.0;
            if (i) count += (long long)(fps * step / 1e6);   // (whole frames a reading: 6, then 15)
            if (i) fit.add(t, count); else fit.reset(t, count);
            t += step;
            if (i == 40) check(std::abs(fit.per_second() - 150.0) < 1e-6, "150 within two seconds of the change");
        }
        std::printf("60 -> 150: two seconds after the change the fit reads %.2f\n", fit.per_second());
    }

    // before two readings there is no slope; a reset starts over
    {
        RateFit fit;
        fit.reset(1000, 100);
        check(fit.size() == 1 && fit.per_second() == 0.0, "no rate from one reading");
        fit.add(401000, 124);
        check(std::abs(fit.per_second() - 60.0) < 1e-9, "two readings 400 ms apart, 24 frames: 60 a second");
        fit.reset(900000, 200);
        check(fit.size() == 1, "a reset keeps one reading");
        for (int i = 0; i < 100; i++) fit.add(900000 + (i + 1) * 250000, 200 + 30 * (i + 1));
        check(fit.size() == RateFit::N + 1 && std::abs(fit.per_second() - 120.0) < 1e-6, "nine readings kept: 120 a second");
        fit.reset(5000000000000LL, 5);   // a clock 58 days old
        fit.add(5000000250000LL, 20);
        check(std::abs(fit.per_second() - 60.0) < 1e-6, "old timestamps: 60 a second all the same");
    }

    // the tenth shown changes by two at a time
    check(rate_tenths(60.04, 600) == 600 && rate_tenths(60.04, -1) == 600, "60.04 shown as 60.0");
    check(rate_tenths(60.12, 600) == 600, "within a tenth of what is shown: left as it is");
    check(rate_tenths(60.16, 600) == 602, "a tenth and a half off: the new tenth");
    check(rate_tenths(59.84, 600) == 598, "the other way");
    check(rate_tenths(151.96, 1500) == 1520, "fast-forward's number moves");
    check(rate_tenths(0.0, 600) == 0 && rate_tenths(-1.0, 600) == -10, "a stopped count reads 0.0; a negative rate is shown");

    if (fails) {
        std::printf("%d failed\n", fails);
        return 1;
    }
    std::printf("ratefit: all passed\n");
    return 0;
}
