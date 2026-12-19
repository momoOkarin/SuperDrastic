// The FPS counter's reading (bmenu_fps, menu.c): frames a second as the straight line through the last two seconds of
// "at this time the count of frames was this" readings, taken by the counter four times a second. A count over a short
// time is whole frames, and its times are the counter's own: until 2026-12-19 the frames of the last half second were
// doubled, so a game running at a steady 59.999 read 60.0 (30 frames), and 58.0 or 62.0 (29 or 31) every other reading
// as the two clocks drifted past each other. Here each reading's time is the emulator's thread's own: when the frame
// it last counted started (Display::frame_us), so the line's slope does not depend on where a reading falls among the
// frames: at nine readings over two seconds its error is a few hundredths of a frame a second.
#pragma once
#include <cmath>

namespace bananads {

class RateFit {
public:
    // the readings kept: one a quarter second for two seconds
    static constexpr int N = 8;

    // starts over at a reading: `t_us` when the frame `count` was counted
    void reset(long long t_us, long count) {
        n_ = 0;
        add(t_us, count);
    }
    void add(long long t_us, long count) {
        if (n_ == N + 1) {
            for (int i = 0; i < N; i++) {
                t_[i] = t_[i + 1];
                c_[i] = c_[i + 1];
            }
            n_ = N;
        }
        t_[n_] = t_us;
        c_[n_] = count;
        n_++;
    }
    int size() const { return n_; }

    // frames a second: the least squares slope of the count over the readings' times. 0 before two readings
    double per_second() const {
        if (n_ < 2) return 0.0;
        double st = 0, sc = 0, stt = 0, stc = 0;
        const long long t0 = t_[0];   // (the times are microseconds of a clock days old: taken from the first reading)
        for (int i = 0; i < n_; i++) {
            const double t = (double)(t_[i] - t0), c = (double)c_[i];
            st += t;
            sc += c;
            stt += t * t;
            stc += t * c;
        }
        const double k = n_, d = k * stt - st * st;
        return d > 0 ? (k * stc - st * sc) / d * 1e6 : 0.0;
    }

private:
    long long t_[N + 1] = {};
    long c_[N + 1] = {};
    int n_ = 0;
};

// The counter's number, in tenths of a frame a second: the rate rounded to a tenth, only a tenth does not change by
// less than two tenths while `shown` is what it shows: a rate within a tenth of it leaves it as it is (a number that
// stands still while the game does, and moves when the rate does).
inline int rate_tenths(double per_second, int shown) {
    const int r = (int)lround(per_second * 10.0);
    if (shown >= 0 && r >= 0 && std::abs(r - shown) < 2) return shown;
    return r;
}

}  // namespace bananads
