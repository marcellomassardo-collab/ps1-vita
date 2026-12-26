<p align="center"><img src="docs/banner.png" alt="PS1 Vita"></p>

# PS1 Vita

Your PlayStation games on the PS Vita, sharper than the original and at 60 fps.

## Install

1. Download `ps1-vita.vpk` from the [latest release](../../releases/latest) and install it with VitaShell.
2. Put your games in `ux0:data/ps1v/games` (`.cue`, `.chd`, `.pbp`) and your own BIOS in `ux0:data/ps1v/bios`.

You need a Vita with HENkaku or Enso, and `libshacccg.suprx` installed. No BIOS and no games are included.

## What it does

A standalone PlayStation emulator for the PS Vita, built on the PCSX-ReARMed
core (linked in directly through its libretro entry points, no RetroArch).

- Renderer on the Vita GPU (sceGxm): the PS1 VRAM lives in a GPU render
  target at up to 2x (native Vita resolution), with an automatic resolution
  (2x, 1.5x, 1.25x, 1x) that keeps 60 fps.
  A file `ux0:data/ps1v/saves/<game>.res` with 0, 1, 2 or 3 fixes the
  resolution of that game (0 = 2x ... 3 = 1x).
- PGXP (exact vertex positions), bilinear / anisotropic texture filter;
  4-bit textures are decoded once into a cache and filtered by the GPU
  itself. Bilinear switches off by itself in scenes that would drop frames.
- DualShock pad: analog games use the sticks, L + R + START is the ANALOG
  button, the left stick works as the d-pad in digital games.
- L2, R2, L3 and R3 of a gamepad connected to the PC (with
  [Vita on the PC](https://github.com/marcellomassardo-collab/vita-pc)). On the Vita alone, L2 and R2 are SELECT + L and SELECT + R.
- Second player: buttons sent from a PC as player 2 through [vitacompanion](https://github.com/marcellomassardo-collab/vitacompanion) (`press p2-cross`), or controller port 1 on a PS TV.
- 16:9 and 60 fps patches (DuckStation cheat database format), a 60 fps
  patch that slows a game down is taken back by itself.
- Menu text in the Vita's own system font.
- Pause menu (tap the screen): save/load state, settings, back to the list.
- Games on several discs: "Disc in the console" in the pause menu. Works with an m3u, a PBP with all the discs, files named
  `... (Disc 1)`, `... (Disc 2)`, and Adrenaline games with the same title. All the discs share the first one's memory card.
- A PSVshell profile `ur0:data/PSVshell/profiles/PS1VITA01` can run the CPU
  at 500 MHz (the log shows the clocks).
- Game list as an icon grid: `ux0:data/ps1v/previews/<name>.png` if present (the EBOOT.PBP folder name, or the file name without extension), else ICON0.PNG of PBP files, or `<game>.png` next to the game.

Games go in `ux0:data/ps1v/games`, the BIOS in `ux0:data/ps1v/bios`.

## Build

Needs VitaSDK and the core from
https://github.com/marcellomassardo-collab/pcsx_rearmed (branch `vita-gxm`)
next to this folder as `../pcsx_rearmed`:

    make -f Makefile.libretro platform=vita BUILTIN_GPU=gxm USE_ASYNC_GPU=0   # in ../pcsx_rearmed
    cmake -S . -B b -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build b

License: GPLv2 (as PCSX-ReARMed).

---

With the help of [Claude Code](https://claude.com/claude-code) (Claude Opus) :)
