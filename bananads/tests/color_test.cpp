// kms.color_cpu's scalar pipeline (gpu2d/GPU_Banana.cpp BananaColorPx, the proof's form) against the shader's
// formula in double precision, for every colour the DS can hold (the 64^3 triples of 6-bit channels, expanded as
// the frame's bytes are). The tables' own encode is exact against the formula by construction (BananaColorBuild
// checks all 65536 v16 values a channel and refuses the colour otherwise), so the count printed here is the fixed
// point's own v16 quantisation flipping a rounding boundary of the ideal formula: the darkest levels move ~0.1
// byte a Q16 unit and the mix's Q14 coefficients add up to ~2 more units, so colours whose ideal byte sits that
// close to a boundary come out one level off (about 0.3% of evaluations, never more). Never worse than one level
// passes; any worse difference fails. On the device the proof against the GPU's own bytes decides, and Mali's
// pow is why kms.color_cpu=near exists
#include <cmath>
#include <cstdio>

#include "GPU_Banana.h"

int main()
{
    using namespace melonDS;
    if (!BananaColorBuild())
    {
        printf("color: the tables didn't build\n");
        return 1;
    }
    // (the engine's own check of its writers against this scalar form — the portable ZipNLine/RepLine paths
    // here, the NEON ones on the device; on means every one of the 64^3 triples came out the same)
    BananaSetColor(true);
    if (!BananaColorOn())
    {
        printf("color: the engine's writers DISAGREE with the scalar form\n");
        return 1;
    }
    printf("color: the writers passed their self-test against the scalar form\n");
    // (the writers' cost, one 1024x768 frame's output stage for both screens, as this machine runs them: on x86
    // the portable path, whose colour is the scalar pipeline a pixel at a time — the device runs the NEON
    // writers, a 16-pixel pipeline; its number comes from the same test built for aarch64)
    BananaSetColor(false);
    const unsigned long long off = BananaColorBenchFrame(20);
    BananaSetColor(true);
    const unsigned long long on = BananaColorBenchFrame(20);
    printf("color: one 1024x768 frame's output stage, both screens: %llu ns without the colour, %llu ns with "
        "(%llu ns a colour frame extra, this machine's %s writers)\n", off, on, on - off,
#if defined(__aarch64__)
        "NEON");
#else
        "portable");
#endif
    // lcd1x-nds-color's numbers, here independently of the engine's own copies (gamma 1.91, lum 0.89, the 3x3
    // channel mix with rows summing to 1 and the one column-negative pair)
    static const double mix[3][3] = {
        { 0.87,  0.255, -0.125 },
        { 0.10,  0.645,  0.255 },
        { 0.10,  0.17,   0.73  },
    };
    long d1 = 0, worse = 0, worst = 0;
    for (int t = 0; t < 64 * 64 * 64; t++)
    {
        const int c[3] = { t & 63, (t >> 6) & 63, (t >> 12) & 63 };
        const u8 in[4] = { (u8)((c[0] << 2) | (c[0] >> 4)), (u8)((c[1] << 2) | (c[1] >> 4)),
                           (u8)((c[2] << 2) | (c[2] >> 4)), 255 };
        u8 out[3];
        BananaColorPx(in, out);
        double L[3];
        for (int j = 0; j < 3; j++)
        {
            L[j] = pow(in[j] / 255.0, 1.91) * 0.89;
            if (L[j] > 1.0) L[j] = 1.0;
        }
        for (int o = 0; o < 3; o++)
        {
            double s = mix[o][0] * L[0] + mix[o][1] * L[1] + mix[o][2] * L[2];
            if (s < 0.0) s = 0.0;
            if (s > 1.0) s = 1.0;
            const int want = (int)lround(255.0 * pow(s, 1.0 / 1.91));
            int d = want - out[o];
            if (d < 0) d = -d;
            if (d == 1) d1++;
            else if (d > 1) { worse++; if (d > worst) worst = d; }
        }
    }
    printf("color: 262144 colours against the formula in double precision: %ld off by one (%.2f%%, the fixed "
        "point's rounding boundaries), %ld worse (worst %ld levels)\n", d1, 100.0 * d1 / (3.0 * 64 * 64 * 64), worse, worst);
    return worse == 0 ? 0 : 1;
}
