/* The FPS counter's card (bmenu_overlay's, src/menu.c) is as long as its words. Until 2026-12-19 it had a fixed length
 * whatever the numbers: 118 at a 640-wide panel for "60.0 FPS", 210 with the fast-forward's mark at its far end, 280
 * with both rates: a 336-pixel bar on the RG DS Plus's 1024-wide panel, over the game's own top-left corner. Now it
 * ends a padding after the last letter's ink, and keeps its length as the digits change. Draws the counter into a
 * panel-sized picture and measures it, at the RG DS Plus's 1024-wide panel and at 640. Needs a TTF font
 * ($BANANADS_MENU_FONT, else DejaVuSans in one of the usual places); exits 77 (skipped) without one. */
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
            line[x * 3] = (unsigned char)(px & 255); line[x * 3 + 1] = (unsigned char)((px >> 8) & 255); line[x * 3 + 2] = (unsigned char)((px >> 16) & 255);
        }
        fwrite(line, 1, (size_t)row, f);
    }
    fclose(f);
}

/* the counter over a plain picture: the card's width in pixels (0: nothing drawn), and where the words' ink ends
 * (the accent colour: red well above blue; the card's border is neutral) */
static int card(int *ink_right) {
    const uint32_t bg = 0x556677;
    for (int i = 0; i < W * H; i++) pic[i] = bg;
    const int drew = bmenu_overlay(pic, W, W, H);
    int right = -1, ink = -1;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const uint32_t p = pic[(size_t)y * W + x];
            if (p == bg) continue;
            if (x > right) right = x;
            if ((int)((p >> 16) & 255) - (int)(p & 255) > 40 && x > ink) ink = x;
        }
    *ink_right = ink;
    return drew && right >= 0 ? right + 1 : 0;
}

static void at_width(int w) {
    W = w; H = w * 3 / 4; k = w / 640.0f;
    free(pic);
    if (!(pic = malloc((size_t)W * H * 4))) { perror("malloc"); exit(2); }
    const int pad = S(12);
    printf("at %d wide (a pixel of the 640-wide design is %.2f here; the padding is %d px):\n", w, k, pad);
    int ink;
    bmenu_fps_game(-1);
    bmenu_fps(600, 0);   /* "60.0 FPS" */
    int c = card(&ink), c0 = c;
    dump("fps");
    printf("  \"60.0 FPS\": the card %d px, its words end at %d: %d px after them\n", c, ink, c - 1 - ink);
    expect(c > 0 && ink > 0, "drawn");
    expect(c - 1 - ink >= pad - 2 && c - 1 - ink <= pad + 8, "the card ends a padding after the words");
    expect(c < S(118), "shorter than the fixed 118 (of a 640-wide panel) it was");
    bmenu_fps(599, 0);
    c = card(&ink);
    printf("  \"59.9 FPS\": the card %d px\n", c);
    expect(c == c0, "the same length with other digits");
    bmenu_fps(110, 0);
    c = card(&ink);
    printf("  \"11.0 FPS\": the card %d px\n", c);
    expect(c == c0, "the same length with narrow digits");
    bmenu_fps(600, 0);
    bmenu_fps_game(300);   /* "30 FPS  emu 60" */
    c = card(&ink);
    dump("fps-emu");
    printf("  \"30 FPS  emu 60\": the card %d px, its words end at %d: %d px after them\n", c, ink, c - 1 - ink);
    expect(c - 1 - ink >= pad - 2 && c - 1 - ink <= pad + 8, "with both rates too");
    expect(c <= S(188), "shorter than the fixed 188 it was");
    bmenu_fps_game(297);   /* 29.7: "30 FPS  emu 60" all the same (the game's own rate in whole frames) */
    const int c_low = card(&ink);
    bmenu_fps_game(303);
    const int c_high = card(&ink);
    expect(c_low == c && c_high == c, "the game's own 29.7 and 30.3: \"30 FPS\", the same card");
    bmenu_fps_game(300);
    bmenu_fps_game(-1);
    bmenu_fps(1519, 3);   /* "151.9 FPS" and ">> 3x" */
    c = card(&ink);
    dump("fps-ff");
    printf("  \"151.9 FPS  >> 3x\": the card %d px (%d more than the words alone)\n", c, c - c0);
    expect(c > c0 && c - c0 < S(86), "the fast-forward's mark after a gap, not at a fixed far end");
    expect(c < S(210), "shorter than the fixed 210 it was");
    bmenu_fps(600, 99);   /* ">> Max" */
    c = card(&ink);
    printf("  \"60.0 FPS  >> Max\": the card %d px\n", c);
    expect(c > c0 && c < S(210), "\"Max\" too");
    bmenu_fps_game(300);
    c = card(&ink);
    printf("  \"30 FPS  emu 60  >> Max\": the card %d px\n", c);
    expect(c < S(280), "with both rates and the mark: shorter than the fixed 280 it was");
    bmenu_fps(-1, 0);
    c = card(&ink);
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
