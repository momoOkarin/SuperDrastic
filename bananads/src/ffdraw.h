// kms.ff_draw: which frames fast-forward draws. While fast-forwarding the emulator runs n frames for every one the
// panels could show, and drawing each of them costs what drawing at normal speed costs (at 3x/4x the render threads,
// not the emulator's thread, are what a frame waits for): only the frame that is about to be shown is drawn, at most
// one a refresh (the default), one every two refreshes, one every N of them, or every frame as before. The frames in
// between are emulated with their memory changes kept: the 2D engine's copies and the 3D layer's picture are brought up
// to date by the next drawn frame (Emu::set_draw_frame), which draws from memory as it is then. A frame is always drawn
// when something reads its picture back: a savestate, the in-game menu. A display capture is one too, unless
// render.cap_native makes the captured lines on the emulator's thread whatever is drawn (the caller says so by
// `capture` false): then the frame is drawn like any other.
#pragma once
#include <cstdlib>
#include <string>

namespace bananads {

enum class FfDraw { Every, Refresh, Half };

// the setting's text as a number of refreshes: 2 is "half", 3 one frame in three, ...; 0 when the text is not a number
// of at least one
inline double ff_draw_refreshes(const std::string& v) {
    char* end;
    const double d = strtod(v.c_str(), &end);
    return (*end || d < 1.0) ? 0 : d;
}

// the setting's text: "every" (as before), "refresh" (the default), "half", or a number of refreshes; anything else is
// Refresh. A number other than 1 draws as Half does, at its own interval (ff_draw_every_us)
inline FfDraw ff_draw_of(const std::string& v) {
    if (v == "every") return FfDraw::Every;
    if (v == "half") return FfDraw::Half;
    if (ff_draw_refreshes(v) > 1.0) return FfDraw::Half;
    return FfDraw::Refresh;
}

// How long after the last drawn frame the next one may be drawn, in microseconds of the panels' refresh: 0 for every
// frame. Refresh is nine tenths of one, so a frame that takes a third of a refresh (3x) or half of one (2x) is drawn
// every third or every second frame instead of beating between two and three of them; a number of refreshes is nine
// tenths of that many.
inline long long ff_draw_every_us(FfDraw mode, double period_us, double refreshes = 0) {
    switch (mode) {
        case FfDraw::Every: return 0;
        case FfDraw::Half: return (long long)(period_us * (refreshes > 0 ? 0.9 * refreshes : 1.8));
        default: return (long long)(period_us * 0.9);
    }
}

// The frame about to run is drawn or not. `ff`: fast-forward is on; `last_draw_us`: when the last frame was drawn
// (0: none yet); `force`: something reads this frame's picture (a savestate, the menu, another output format);
// `capture`: the game has a display capture running or armed, which reads the frame's lines back into its VRAM.
inline bool ff_draw_frame(FfDraw mode, bool ff, long long now_us, long long last_draw_us, long long every_us,
                          bool force, bool capture) {
    if (!ff || mode == FfDraw::Every || every_us <= 0) return true;
    if (force || capture || last_draw_us == 0) return true;
    return now_us - last_draw_us >= every_us;
}

}  // namespace bananads
