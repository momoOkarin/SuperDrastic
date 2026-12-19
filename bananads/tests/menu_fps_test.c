/* The FPS counter (bmenu_overlay's, src/menu.c): its words alone over the game's picture, each with a dark outline;
 * no card. Until 2026-12-19 it had a card of a fixed length whatever the numbers (118 at a 640-wide panel for
 * "60.0 FPS", 210 with the fast-forward's mark at its far end, 280 with both rates: a 336-pixel black bar on the RG DS
 * Plus's 1024-wide panel); as long as its words from then, until 2026-12-20; nothing around them since (the owner asked
 * for the background and the border transparent). Both rates always, "30 FPS  emu 60": the game's own 3D frames a second
 * when the frontend tells them apart, else the emulator's stands for them (the owner read each missing word as a counter
 * that failed: "sometimes emu isn't shown" with "60.0 FPS" alone, "fps often isn't shown" with "emu 60.0" alone), every
 * digit in a cell of the widest (ov_text_cells: the words after a number keep their place as the digits change). Draws
 * the counter into a panel-sized picture and measures it, at the RG DS Plus's 1024-wide panel and at 640. Needs a TTF
 * font ($BANANADS_MENU_FONT, else DejaVuSans in one of the usual places); exits 77 (skipped) without one. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "menu.h"
#include "ra.h"

/* ra.c, as stubs */
int ra_progress(unsigned *unlocked, unsigned *total) { *unlocked = *total = 0; return 0; }
int ra_recent(ra_recent_t *out, int max) { (void)out; (void)max; return 0; }
int ra_popup_take(char *l1, int n1, char *l2, int n2, char *badge, int nb, uint32_t *accent, int *ms) {
    (void)l1; (void)n1; (void)l2; (void)n2; (void)badge; (void)nb; (void)accent; (void)ms; return 0;
}

static uint32_t *pic;
static int W, H;       /* the panel's width and height */
static float k;        /* its pixels per one of a 640-wide panel (menu.c's S) */
static int S(int v) { return (int)lroundf((float)v * k); }

static int fails;
static void expect(int ok, const char *what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) fails++;
}

/* the top-left of the picture as a BMP, to look at: run with MENU_FPS_DUMP=<a folder> */
static void dump(const char *name) {
    const char *dir = getenv("MENU_FPS_DUMP");
    if (!dir || !*dir) return;
    char p[600];
    snprintf(p, sizeof p, "%s/%s-%d.bmp", dir, name, W);
    FILE *f = fopen(p, "wb");
    if (!f) return;
    const int cw = W < 560 ? W : 560, ch = H < 110 ? H : 110, row = (cw * 3 + 3) & ~3;
    unsigned char h[54] = { 'B', 'M' };
    const unsigned size = 54 + (unsigned)row * (unsigned)ch;
    for (int i = 0; i < 4; i++) { h[2 + i] = (unsigned char)(size >> (8 * i)); h[18 + i] = (unsigned char)(cw >> (8 * i)); h[22 + i] = (unsigned char)(ch >> (8 * i)); }
    h[10] = 54; h[14] = 40; h[26] = 1; h[28] = 24;
    fwrite(h, 1, 54, f);
    for (int y = ch - 1; y >= 0; y--) {
        unsigned char line[560 * 3 + 3] = { 0 };
        for (int x = 0; x < cw; x++) {
            const uint32_t px = pic[(size_t)y * W + x];
            line[x * 3] = (unsigned char)(px & 255); line[x * 3 + 1] = (unsigned char)((px >> 8) & 255); line[x * 3 + 2] = (unsigned char)(px >> 16 & 255);
        }
        fwrite(line, 1, (size_t)row, f);
    }
    fclose(f);
}

/* the counter over a plain picture. Returns where anything drawn ends (0: nothing drawn): the words' outline included.
 * ink_left, ink_right: where the accent-coloured words' ink begins and ends (-1: none; the accent colour has red well
 * above blue, the outline is dark and neutral; the fast-forward's mark is light, not accent). share: how much of the
 * strip the counter's box would cover is changed at all (a card: nearly all of it; words alone: a third at most) */
static int extent(int *ink_left, int *ink_right, int *share) {
    const char *bgenv = getenv("MENU_FPS_BG");   /* (to look at it over another picture: MENU_FPS_BG=ffffff) */
    const uint32_t bg = bgenv ? (uint32_t)strtoul(bgenv, 0, 16) : 0x556677;
    for (int i = 0; i < W * H; i++) pic[i] = bg;
    const int drew = bmenu_overlay(pic, W, W, H);
    int right = -1, il = -1, ir = -1, changed = 0;
    const int bx = S(6), by = S(6), bh = S(34);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const uint32_t p = pic[(size_t)y * W + x];
            if (p == bg) continue;
            if (x > right) right = x;
            if (y >= by && y < by + bh && x >= bx) changed++;
            if ((int)((p >> 16) & 255) - (int)(p & 255) > 40) { if (il < 0 || x < il) il = x; if (x > ir) ir = x; }
        }
    *ink_left = il;
    *ink_right = ir;
    *share = right < bx ? 0 : 100 * changed / ((right + 1 - bx) * bh);
    return drew && right >= 0 ? right + 1 : 0;
}

static void at_width(int w) {
    W = w; H = w * 3 / 4; k = w / 640.0f;
    free(pic);
    if (!(pic = malloc((size_t)W * H * 4))) { perror("malloc"); exit(2); }
    const int o = S(1) < 1 ? 1 : S(1);   /* the outline's reach (menu.c's ov_text_outlined) */
    printf("at %d wide (a pixel of the 640-wide design is %.2f here; the outline reaches %d px):\n", w, k, o);
    int il, ir, share;
    bmenu_fps_game(-1);
    bmenu_fps(600, 0);   /* "60 FPS  emu 60": the game's own rate not told apart, the emulator's stands for it */
    int c = extent(&il, &ir, &share), c0 = c, il0 = il;
    dump("fps");
    printf("  \"60 FPS  emu 60\": drawn to %d, its words from %d to %d; %d%% of the strip changed\n", c, il, ir, share);
    expect(c > 0 && il > 0 && ir > il, "drawn");
    expect(c - 1 - ir >= o && c - 1 - ir <= o + 1, "the words end where their outline does: no card after them");
    expect(share < 40, "no card: words alone over the picture");
    expect(c > S(100), "both rates: more than one number's words (\"emu 60.0\" alone was 100 at 640)");
    bmenu_fps(599, 0);
    c = extent(&il, &ir, &share);
    printf("  \"59 FPS  emu 60\": drawn to %d (%d from \"60 FPS  emu 60\")\n", c, c - c0);
    expect(il == il0 && c == c0, "other digits: the same length from the same place (each digit at the widest)");
    bmenu_fps(110, 0);
    c = extent(&il, &ir, &share);
    printf("  \"11 FPS  emu 11\": drawn to %d (%d from \"60 FPS  emu 60\")\n", c, c - c0);
    expect(il >= il0 && il - il0 < S(10) && c <= c0 && c0 - c <= o + 2, "narrow digits: in their cells (their ink inside), as long");
    bmenu_fps(600, 0);
    bmenu_fps_game(300);   /* "30 FPS  emu 60": the game's own rate told apart */
    c = extent(&il, &ir, &share);
    dump("fps-emu");
    printf("  \"30 FPS  emu 60\": drawn to %d, its words from %d to %d; %d%% of the strip changed\n", c, il, ir, share);
    expect(c == c0 && il - il0 <= 2 && il0 - il <= 2, "the game's own rate told apart: the same places");
    expect(share < 40, "no card with both rates either");
    expect(c < S(188), "shorter than the fixed 188 it was");
    bmenu_fps_game(297);   /* 29.7: "30 FPS  emu 60" all the same (the game's own rate in whole frames) */
    const int c_low = extent(&il, &ir, &share);
    bmenu_fps_game(303);
    const int c_high = extent(&il, &ir, &share);
    expect(c_low == c && c_high == c, "the game's own 29.7 and 30.3: \"30 FPS\", the same words");
    bmenu_fps_game(300);
    bmenu_fps_game(-1);
    bmenu_fps(1519, 3);   /* "152 FPS  emu 152" and ">> 3x" */
    c = extent(&il, &ir, &share);
    dump("fps-ff");
    printf("  \"152 FPS  emu 152  >> 3x\": drawn to %d, the accent words end at %d\n", c, ir);
    expect(c - 1 - ir >= S(14) + S(20), "the fast-forward's mark after a gap, not at a fixed far end");
    expect(c < S(210), "shorter than the fixed 210 it was");
    expect(share < 40, "no card with the mark");
    bmenu_fps(600, 99);   /* "60 FPS  emu 60  >> Max" */
    c = extent(&il, &ir, &share);
    printf("  \"60 FPS  emu 60  >> Max\": drawn to %d\n", c);
    expect(c > c0 && c < S(280), "\"Max\" too");
    bmenu_fps_game(300);
    c = extent(&il, &ir, &share);
    printf("  \"30 FPS  emu 60  >> Max\": drawn to %d\n", c);
    expect(c < S(280), "with both rates and the mark: shorter than the fixed 280 it was");
    bmenu_fps(-1, 0);
    c = extent(&il, &ir, &share);
    expect(c == 0, "hidden: nothing drawn");
}

int main(void) {
    if (!getenv("BANANADS_MENU_FONT")) {
        const char *const fonts[] = { "/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf" };
        for (int i = 0; i < 3; i++) if (!access(fonts[i], R_OK)) { setenv("BANANADS_MENU_FONT", fonts[i], 1); break; }
        if (!getenv("BANANADS_MENU_FONT")) { puts("SKIP: no TTF font (set BANANADS_MENU_FONT)"); return 77; }
    }
    setenv("BANANA_LANGUAGE", "en", 1);
    at_width(1024);
    at_width(640);
    printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
