# G2 perf round (branch mk4x/G2-perf, 2026-12-20, not yet run on a device)

Continues G2's handoff (docs of the round live on the pin's tree; the numbers below are g2-a3's). Three changes
aimed at the remaining cost - the opaque pass's 20 ms; the read-back is already the heap's 0.16 ms - two of them
from that handoff's own next-steps list:

1. **One draw per key** (`render.gpu3d_sort`, on; `=0` off; next-step (b)): Prepare stable-sorts the opaque
   polys by RenderKey before GlRender. The key already carries the polyid, the depth-test bit, the alpha-test
   bits and the texture, so a batch keeps one stencil ref and one depth func; the repeat bits of untextured
   polys are zeroed so they can't split a batch. g2-a3's ~900 polys drew in hundreds of draws; the count is now
   in the stats line (`%u draws`). Translucent polys keep DS order (their blending is order-bound) and the
   stable sort keeps same-key order, so equal-depth ties keep their winner.
2. **The attribute target only while a final pass reads it** (next-step (c)): edge marking and fog off
   (DispCnt 0x00A0 clear - Mario Kart DS, Super Mario 64 DS) drops the RGBA8 MRT: a second framebuffer without
   it and NO_ATTR variants of the clear and render shaders. Saves the attr writes of every pass and the MRT
   blend bandwidth of the translucent pass.
3. **Fast-forward releases the rows without drawing**: `GpuRenderer3D::FastForward`, set by the frontend's FF
   poll through `Emu::gpu3d_ff`. RenderFrame kicks a skip job that marks the chunks done at once; the rows keep
   the last drawn frame's picture and the emulator's thread never waits the GPU's ~35 ms. This was FF's blocker:
   at 4x fast-forward the emu thread would have ridden the GPU's frame time and dropped to ~25 fps of emulation.
   The FF screen shows fewer 3D updates, as kms.ff_draw's frames do; emulation itself is untouched.

The stats line also says `wbuffer %d` now, which answers next-step (d)'s first question (does MKDS use
W-buffer) from one device run.

## Integration and where the queue stands

The branch now merges mk4x/integ (cb3cb69: M2 gengis units/keyskip/vbwait, M4 kms.grid_cpu + kms.commit_thread,
M5 the cpugov thermal cap and sched.emu_share, M6, the mkbench tools) - auto-merge clean, the gpu3d hooks
re-checked in the merged files. The four patches of this round still apply on origin/mk4x/G2 in series; on the
branch they sit under the integ merge.

The CPU side's own queue, from docs/PERF.md after J3/J4 (both device-gated, which is why they are not here):
the JIT's cycle budget in a register (0007+0009, -15-20% of JIT code), VRAM/OAM/palette stores inline
(~150k/frame on cpubench), the divider's five StartDiv per divide, an adaptive scheduler slice; JIT exits are
done (J3 0341-0346, J4 0361, gains measured small), superblocks measured not worth it. FF is emulation
throughput, so those JIT items are FF items too - the first on-device bench session should run the ablation
benchmark (`--benchmark N`) once with this branch to pick which of them pays for the next round.

## First device runs (2026-12-20 night, Pokémon White in-game, RG DS Plus, this branch)

The branch built for aarch64 on a WSL cross rig (bootlin stable-2025.08 gcc, a64root/a64libs sysroot, real Khronos
EGL/GLES headers; the distro cross gcc's glibc 2.43 libm was too new for the device's 2.41 - bootlin's is fine)
and ran on the handheld over SSH (logs: g2-perf-patches/device-logs/ next to the patches):

- **The whole GL path works on the device**: surfaceless EGL 1.5 on Panfrost (GLES 3.1, Mesa 25.0.7), the
  dma-heap zero-copy rows (read-back 0.4-0.7 ms), 4x, and the game boots straight into gameplay from its
  resume state.
- **The FF skip works**: `emu wait 0.001 ms` - the emulator's thread never touches the GPU while FF runs.
- **Sort A/B (same scene, gpu3d_finish=1)**: opaque **41.2-49.7 ms -> 29.7-33.5 ms (-25-35 %)**, draws
  **75-117 -> 26-63**. `wbuffer 1` - Pokémon White uses W-buffering, so the fragment's gl_FragDepth kills
  early-Z and the opaque phase is almost certainly dominated by that (next-step (d) confirmed as the lever).
- Pokémon White at 4x is otherwise **CPU-bound at ~15 fps**: the Banana 2D engine's per-frame 4x work is the
  limit, not the GPU (gpu wait 41-48 ms < the 67 ms frame). The GPU phase lines also sit well over g2-a3's
  scene, so MKDS's race (the mkbench game) remains the comparable benchmark.
- FF at Max reached only the emulation's own ceiling (~15 fps) here, because the draw-skipping rules
  (kms.ff_render/ff_draw/autoskip, the 0.8.0.5 BananaOS-side patches) are **not in this branch** - with them,
  the FF loop skips most of the 4x 2D work, which is exactly the part that binds. Bringing that patch series
  onto this branch is the next step for the FF target.

## Device matrix results (2026-12-20, Pokémon White pinned scene, floor 800 MHz, FF off)

Pinned scene: the game's own resume + sav copied to an ASCII-path scratch (/data/mk4x/pin/), SAVE_DIR/STATE_DIR
pointed there, so every run replays the same gameplay frame (the first v2 attempts drifted because each run quit
into a new resume; also learned: busybox `ls` mangles non-ASCII names to literal `?` through a pipe - capture
paths with `printf '%s\n' <glob>` instead). UI neutralized with `mount -o bind /dev/null` over the respawn
targets (chmod is impossible: /usr is a read-only squashfs).

| run (45 s, in-game) | opaque | translucent | clear | draws | polys |
|---|---|---|---|---|---|
| sort off, floor 800 | 44.2-44.5 ms | 64.0-64.5 ms | 4.93 | 296-308 | 1018-1020 |
| sort on, floor 800 | 41.7-43.3 ms | 64.2-64.5 ms | 4.95 | 102-104 | 1018-1020 |

- The sort is real and stable: **draws -66 %** (300 -> 103), but opaque improves only **-4 %** -> the opaque pass
  is **fragment/fill-bound, not draw-bound** on this Mali at 4x. (b) is answered: batching alone does not reach
  60 fps at 4x on Panfrost.
- **`wbuffer 1` confirmed for Pokémon White**: the W depth is the perspective-correct per-pixel W (melonDS's
  interpolator comment documents the DS's factor-then-linear form; the GL smooth varying of the vertex W is its
  faithful form), so the per-pixel gl_FragDepth write is **structurally required for exact W-buffer depth** -
  fixed-function depth can only interpolate z_ndc affinely. Early-Z is therefore unavailable for W-buffer games
  on GLES **on any driver**, libmali included; the opaque fill floor for W games stands.
- Translucent is the bigger phase here (64 ms): B/W's UI is translucent-heavy, drawn per polygon in DS order
  (blending is order-bound), also late-Z (wbuffer). Same structural conclusion.
- FF Max through the proper numeric path (`kms.ff_speed=99`): FF engages (`fast-forward max`), and the
  emulation ceiling for this scene is **66-68 fps (1.1x)** - the emulator thread's own 4x 2D + snapshot cost
  binds FF, exactly the part the 0.8.0.5 draw-skipping rules (kms.ff_render/ff_draw/autoskip, the BananaOS-side
  patch series) remove. That series is the FF lever, not the GPU.
- Non-FF (paced): panels and emu hold 60.00/60.00 with 0 dropped - full speed at 4x with the GPU 3D path, for
  this scene, on this device, from this branch.

## Not run yet - the measurement plan

g2-a3's: mkbench MKDS 4x none with gpu3d=gl and gpu3d_finish=1 (with `render.gpu3d_mesa_debug=perf` Mesa's
shader-compile and pass-timing output lands in `<logdir>/gpu3d-mesa.log`: stderr is redirected at GL setup),
`render.gpu3d_sort=0` as the A/B, LOOKED at the
race grid + translucent item boxes + kart shadows, HG grass and Golden Sun pictures, the tap gate (mktap 4x vs
tapref-2x), and a 3-minute thermal with FF held (FF throughput target: 2.5-3x emulation speed at 4x, which is
what GammaOS's melonDS-nano shows on Zelda). Expected signal: opaque well under 10 ms with draws in the tens.
If it stalls: step (e) (3x) says whether the rest is fill, and that is a driver question - see below.

## The driver A/B (new, from the GammaOS comparison)

GammaOS's melonDS-nano holds 4x at 60 fps on this SoC on Android's libmali (ARM's blob; this repo's own
shader.c already prefers /usr/lib/mali where a firmware provides it) - not Panfrost. g2-a3's 35 ms of GPU time
is a Panfrost number; the same binary against libmali is the missing datapoint, and it may be worth 2-4x on
this workload. BananaOS already swaps drivers per game for the Easy runtimes (Panfrost out, mali_kbase.ko in),
so the plumbing exists; what is missing is a GL libmali and a kbase built for BananaOS's kernel (the Easy one
is Vulkan-usecase and kernel-pinned). If the A/B halves the phases, the renderer is right and the driver is the
project; if not, it is the shaders, and the W-buffer early-Z question and the AFBC scanout carry the rest.
libmali is a vendor blob - whether BananaOS ships it at all is an owner decision, not a code one.
