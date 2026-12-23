// PS1 Vita: PS1 GPU renderer on the Vita's GPU (sceGxm), plugged into PCSX-ReARMed's gpulib (renderer_* entry points).
//
// The PS1's 1024x512 16-bit VRAM lives in a GPU render target scaled S times (RGBA8, CDRAM): polygons, sprites, lines,
// fills, copies and CPU uploads are all drawn into it, so the picture has S times the PS1's resolution and is shown from
// there (frontend: gxr_display). Textures are sampled from the same render target: the fragment shaders rebuild the raw
// 16-bit VRAM words (5-bit channels + mask bit in alpha) and do the PS1's 4/8-bit palette lookups themselves.
//
// GXM is tile based: what a scene draws reaches memory when the scene ends. A draw that samples VRAM written earlier in
// the same scene (uploaded or rendered texture) ends the scene first (dirty rectangles, gxr_hazard).
//
// gpulib keeps its own CPU copy of VRAM (gpu.vram): CPU uploads land there first (then renderer_update_caches sends them
// here); when the PS1 reads VRAM back (GP0 C0), the render target is copied back into it (renderer_flush_queues).
#include <stdint.h>
#include <string.h>
#include <arm_neon.h>
#include <stdio.h>
#include <psp2/gxm.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/cpu.h>
#include "video/gx.h"
#include "platform/log.h"
#include "gpu_gxm.h"
#include <psp2/kernel/dmac.h>
#include "../../pcsx_rearmed/plugins/gpulib/gpu.h"
#include "../../pcsx_rearmed/plugins/gpulib/gpu_timing.h"

int gxr_scale = 2; // VRAM scale (2 = 2048x1024: 640x480 for a 320x240 game)
int gxr_test_flat; // test: trivial fragment shader

// ------------------------------------------------------------------ state
// automatic resolution: levels 3x, 2x, 1.5x, 1x; the VRAM render target of each level is made the first time it's used
static const float k_scale[GXR_LEVELS] = { 2.0f, 1.5f, 1.25f, 1.0f }; // (2x at most: on the Vita GPU, targets wider than 2048 came out corrupted, measured at 2.5x and 3x)
int gxr_level = 1, gxr_level_max = 1, gxr_start_level = -1; // current level, best level allowed
// [1]: "tall" targets for the 480-line modes (Tekken 3's fights): the full width, but at most 1x high. 960 lines
// at 2x went into a 544-line screen, and the GPU drew twice the pixels for nothing
static GxTex *s_rt[2][GXR_LEVELS];
static GxTex s_rt_lin[2][GXR_LEVELS];
static int s_tall;
static GxTex *s_vram;       // the scaled VRAM of the current level (render target + point-sampled texture)
static int s_open;          // VRAM scene open
static int s_splits, s_scenes_frame;
unsigned long long gxr_t_cmd, gxr_t_flush;
static unsigned dbg_v[2][2], dbg_semi, dbg_pmem, dbg_phash;
static unsigned dbg_lists, dbg_prims, dbg_blits, dbg_draws, dbg_cut, dbg_frames;
static unsigned s_fprims; // (polygons and sprites since the last display change: 0 = a picture only uploaded)

static int s_area[4] = { 0, 0, 1024, 512 }; // draw area [x0, y0, x1, y1)
static int s_offx, s_offy;
static uint32_t s_tpage;    // E1 bits 0-8 (+ flip bits 12/13)
static uint32_t s_win;      // E2
static int s_mask_set, s_mask_check;

static struct { int sx, sy, x, y, w, h, hres, vres, valid; } s_disp;
static int s_hw_frame; // the last frame came from the GPU (15-bit); 0 = software frame (24-bit video) through video_cb

// ------------------------------------------------------------------ shaders
static const char *vs_prim_body =
	"void main(float3 position, float2 texcoord, float4 color, float4 tp, float4 win,\n"
	"  float4 out vPosition : POSITION, float2 out vTex : TEXCOORD0, half4 out vCol : TEXCOORD1\n"
	"#if KIND && KIND < 4\n"
	"  , half4 out vTp : TEXCOORD2\n"
	"#endif\n"
	"#if KIND\n"
	"  , float2 out vVp : TEXCOORD5\n"
	"#endif\n"
	"#if WIN\n"
	"  , float4 out vWin : TEXCOORD3\n"
	"#elif CLAMP\n"
	"  , half4 out vWin : TEXCOORD3\n"
	"#endif\n"
	"#if CLIP\n"
	"  , float3 out vPos : TEXCOORD4\n"
	"#endif\n"
	"  )\n"
	"{\n"
	"  float w = position.z;\n" // (PS1 depth: 1 = flat, as the PS1 draws; else the GPU interpolates with perspective)
	"  vPosition = float4((position.x * (1.0 / 512.0) - 1.0) * w, (position.y * (1.0 / 256.0) - 1.0) * w, 0.5 * w, w);\n"
	"  vTex = texcoord; vCol = color;\n"
	"#if KIND && KIND < 4\n"
	"  vTp = tp;\n"
	"#endif\n"
	"#if KIND\n"
	"  vVp = position.xy;\n"
	"#endif\n"
	"#if WIN || CLAMP\n"
	"  vWin = win;\n"
	"#endif\n"
	"#if CLIP\n"
	"  vPos = float3(position.xy * w, w);\n" // (perspective-interpolated: x*w / w gives the screen position back)
	"#endif\n"
	"}\n";

// KIND: 0 no texture, 1 4-bit, 2 8-bit, 3 15-bit, 4 decoded (texture cache), 5 the same filtered in the shader. FILT: 0 all texels, 1 only opaque ones (bit 15 clear), 2 only semi ones.
// cfg: x alpha out for semi pixels (<0: opaque program, alpha = mask bit), y alpha out for opaque texels, z colour scale of
// semi pixels (0.25 = mode 3), w force mask bit (E6)
static const char *fs_prim_body =
	"float4 fetch(sampler2D vram, float2 p) { return tex2D(vram, (p + 0.5) * float2(1.0 / 1024.0, 1.0 / 512.0)); }\n"
	// the 5-bit channels of a VRAM word split at the 4/8-bit boundaries: lo = R&15, G&7, B&3; hi = R>>4, G>>3, B>>2
	// (no divisions or exp2: they are slow on this GPU)
	// (inline: functions with out parameters came out wrong on the Vita compiler)
	"#define SPLIT(c) float3 k5 = floor((c).rgb * 31.0 + 0.5); float3 hi = floor(k5 * float3(1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0)); \\\n"
	"  float3 lo = k5 - hi * float3(16.0, 8.0, 4.0); float abit = (c).a > 0.5 ? 1.0 : 0.0;\n"
	// texture window: the bits of the mask (3..7) cleared in u, then the offset. Unrolled, multiplications by powers of two
	// only (exact): the loop with exp2/fmod was slow and came out wrong on the Vita compiler (garbled tiles: GitS, Klonoa)
	"#define WBIT(P, I, I2) r -= (floor(m * I) - 2.0 * floor(m * I2)) * (floor(u * I) - 2.0 * floor(u * I2)) * P;\n"
	// (m and o arrive interpolated like any varying: 247.9999 instead of 248 flipped a mask bit -> garbled tiles. Rounded)
	"float win1(float u, float m, float o)\n"
	"{\n"
	"  m = floor(m + 0.5); o = floor(o + 0.5);\n"
	"  float r = u;\n"
	"  WBIT(8.0, 0.125, 0.0625) WBIT(16.0, 0.0625, 0.03125) WBIT(32.0, 0.03125, 0.015625)\n"
	"  WBIT(64.0, 0.015625, 0.0078125) WBIT(128.0, 0.0078125, 0.00390625)\n"
	"  return r + o;\n"
	"}\n"
	"#if KIND\n"
	// one texel (integer texture coordinates): rgb, a = bit 15 (1 semi-transparent), -1 = transparent (raw 0x0000)
	"float4 texel(sampler2D vram, float2 uv, float4 vTp, float4 vWin)\n"
	"{\n"
	"#if KIND == 4 && SPR && !WIN && !BILIN\n"
	"  float4 s_ = tex2D(vram, (uv + 0.5) * (1.0 / 256.0));\n" // (whole uv, the page wraps by itself: no decode arithmetic)
	"  return float4(s_.rgb, step(0.5, s_.a) * (2.0 - step(0.998, s_.a)) - 1.0);\n"
	"#endif\n"
	"  uv = uv - 256.0 * floor(uv * (1.0 / 256.0));\n"
	"#if WIN == 1\n"
	// tiles of a power-of-two size (the usual mask): u mod size + offset. (u + 0.5): u is a whole texel, so the
	// quotient never sits on an integer and a rounding of the reciprocal can't move it
	"  float2 sz = floor(vWin.xy + 0.5);\n"
	"  uv = uv - sz * floor((uv + 0.5) / sz) + floor(vWin.zw + 0.5);\n"
	"#elif WIN\n"
	"  uv.x = win1(uv.x, vWin.x, vWin.z); uv.y = win1(uv.y, vWin.y, vWin.w);\n"
	"#endif\n"
	"#if KIND == 1\n"
	"  float qx = floor(uv.x * 0.25);\n"
	"  float4 w16 = fetch(vram, float2(vTp.x + qx, vTp.y + uv.y));\n"
	"  SPLIT(w16)\n"
	"  float sub = uv.x - qx * 4.0;\n"
	"  float idx = sub < 1.5 ? (sub < 0.5 ? lo.x : hi.x + lo.y * 2.0) : (sub < 2.5 ? hi.y + lo.z * 4.0 : hi.z + abit * 8.0);\n"
	"  float4 t = fetch(vram, float2(vTp.z + idx, vTp.w));\n"
	"#elif KIND == 2\n"
	"  float qx = floor(uv.x * 0.5);\n"
	"  float4 w16 = fetch(vram, float2(vTp.x + qx, vTp.y + uv.y));\n"
	"  SPLIT(w16)\n"
	"  float idx = uv.x - qx * 2.0 < 0.5 ? (lo.x + hi.x * 16.0) + lo.y * 32.0 : hi.y + (lo.z + hi.z * 4.0) * 4.0 + abit * 128.0;\n"
	"  float4 t = fetch(vram, float2(vTp.z + idx, vTp.w));\n"
	"#elif KIND == 4\n"
	// 4-bit, decoded by the CPU (256 x 256 RGBA8: alpha 0 transparent, 254 semi-transparent, 255 opaque). The texel picked
	// with comparisons, like the VRAM decode: plain uv (or min()/floor() arithmetic) garbled FF9's menu text
	"  float qx = floor(uv.x * 0.25); float sub = uv.x - qx * 4.0;\n"
	"  float ux = qx * 4.0 + (sub < 1.5 ? (sub < 0.5 ? 0.0 : 1.0) : (sub < 2.5 ? 2.0 : 3.0));\n"
	"  float4 t = tex2D(vram, (float2(ux, floor(uv.y + 0.5)) + 0.5) * (1.0 / 256.0));\n" // (repeat: the page wraps, as u and v do)
	"  return float4(t.rgb, step(0.5, t.a) * (2.0 - step(0.998, t.a)) - 1.0);\n"
	"#elif KIND == 5\n"
	"  float4 t = tex2D(vram, (uv + 0.5) * (1.0 / 256.0));\n"
	"  return float4(t.rgb, step(0.5, t.a) * (2.0 - step(0.998, t.a)) - 1.0);\n"
	"#else\n"
	"  float4 t = fetch(vram, vTp.xy + uv);\n"
	"#endif\n"
	// the transparency code by arithmetic only (step), no selects: written as (...) ? -1.0 : m the Vita compiler gave 3 of
	// each 2x2 pixels a black texel at 2x (a grid of dots over FF9's 15-bit pictures, over Tomb Raider's text and walls)
	"  float m = step(0.5, t.a);\n"
	"  return float4(t.rgb, m - (1.0 - m) * (1.0 - step(0.5 / 31.0, t.r + t.g + t.b)));\n"
	"}\n"
	"#endif\n"
	"float4 main(float2 vTex : TEXCOORD0, half4 vCol : TEXCOORD1\n"
	"#if KIND\n"
	"#if KIND < 4\n"
	"  , half4 vTp0 : TEXCOORD2\n"
	"#endif\n"
	"#if !BILIN && !SPR\n"
	"  , float2 vVp : TEXCOORD5\n"
	"#endif\n"
	"#endif\n"
	"#if WIN\n"
	"  , float4 vWin : TEXCOORD3\n"
	"#elif CLAMP\n"
	"  , half4 vWin0 : TEXCOORD3\n" // (whole texels, -256..512: exact in half, and half the interpolation work)
	"#endif\n"
	"#if CLIP\n"
	"  , float3 vPos3 : TEXCOORD4\n"
	"#endif\n"

	"#if KIND == 4 && BILIN\n"
	"  , uniform sampler2D vlin\n"
	"#endif\n"
	"  , uniform sampler2D vram, uniform float4 area, uniform float4 cfg) : COLOR\n"
	"{\n"
	"#if FLAT\n"
	"  return float4(vCol.rgb, cfg.x < 0.0 ? 0.0 : 0.5);\n"
	"#endif\n"
	// what isn't drawn (kill < 0, outside the draw area) goes in one discard on the last line. With discards on the way
	// the GPU also dropped good pixels, 3 of each 2x2 in whole 32x32 screen tiles: black dots over Crash 2's logos and
	// islands, Tomb Raider's text, wherever a texture was filtered. (Without the filter it doesn't happen, and discarding at
	// once is faster: Rayman 2's title 36 fps against 35)
	// So also without the filter when only the opaque or only the semi texels are drawn (FILT), which discards twice: FF9's
	// first room under a grid of black dots. (Not everywhere: Tekken 3's fights lose 1.5 fps)
	"#define ONCE (BILIN || FILT)\n"
	"#if ONCE\n"
	"  float kill = 1.0;\n"
	"#define DROP(k) kill = min(kill, k);\n"
	"#else\n"
	"#define DROP(k) if ((k) < 0.0) discard;\n"
	"#endif\n"
	"#if CLIP\n"
	"  float2 vPos = vPos3.xy / vPos3.z;\n"
	"#if !ONCE\n"
	"  if (vPos.x < area.x || vPos.y < area.y || vPos.x >= area.z || vPos.y >= area.w) discard;\n"
	"#endif\n"
	"#endif\n"
	"#if KIND == 0\n"
	"  float semi = 1.0;\n"
	"  float3 rgb = vCol.rgb;\n"
	"  float mbit = 0.0;\n"
	"#else\n"
	"#if KIND < 4\n"
	"  float4 vTp = floor((float4)vTp0 + 0.5);\n" // (half: integers up to 2048 exact; rounded against interpolation noise)
	"#else\n"
	"  float4 vTp = float4(0.0, 0.0, 0.0, 0.0);\n" // (a copied page: not read, nothing to interpolate)
	"#endif\n"
	"#if !WIN && !CLAMP\n"
	"  float4 vWin = float4(0.0, 0.0, 0.0, 0.0);\n"
	"#elif !WIN\n"
	// (rounded: interpolated in half precision the bounds arrive a hair under the integer, 207.9 for 208, and a clamp
	// to that picked the texel before: sand-coloured patches in Tekken 3's sky, u = 208 read as 207)
	"  float4 vWin = floor((float4)vWin0 + 0.5);\n"
	"#endif\n"
	// filtered without a texture window: the sample point kept half a texel inside the primitive's own texels (vWin =
	// u, v min and max), or the filter blends in the next tile of the page: FF9's backgrounds showed a grid at 1.5x
	"#if CLAMP\n"
	"#define CL(s) clamp(s, vWin.xy + 0.5, max(vWin.xy + 0.5, vWin.zw - 0.5))\n"
	"#define CLP(s) clamp(s, vWin.xy, max(vWin.xy, vWin.zw - 1.0))\n"
	"#else\n"
	"#define CL(s) (s)\n"
	"#define CLP(s) (s)\n"
	"#endif\n"
	"#if BILIN\n"
	// (KIND 4 with bilinear always comes from the RGBA cache: the GPU's filter on palette textures blends the indices)
	"#if KIND == 4\n"
	// decoded texture: the GPU's own bilinear filter, one fetch. Transparent texels are 0 in all four channels, so the
	// filtered alpha is the covered share and rgb / alpha the average of the covered texels (as the shader version below);
	// the semi-transparency flag from the nearest texel (the same memory with point sampling). At the edge of a shape that
	// texel can be a transparent one: 0.6 = blended like the rest, mask bit clear (as opaque it would cover the background)
	// OPQ (an opaque polygon, most of a 3D picture): the flag only goes into the mask bit, so the filtered alpha tells it
	// (254 / 255 where the texels around are all semi) and the second fetch goes away; at the edge of a shape: clear
	"#if OPQ\n"
	"#define BILSAMP(ST, T, WW) { float4 c_ = tex2D(vlin, (ST) * (1.0 / 256.0)); \\\n"
	"  WW = c_.a; T = float4(c_.rgb / max(c_.a, 0.0001), step(0.994, c_.a) * (1.0 - step(0.998, c_.a))); }\n"
	"#else\n"
	"#define BILSAMP(ST, T, WW) { float4 c_ = tex2D(vlin, (ST) * (1.0 / 256.0)); float pa_ = tex2D(vram, (ST) * (1.0 / 256.0)).a; \\\n"
	"  WW = c_.a; T = float4(c_.rgb / max(c_.a, 0.0001), (0.6 + 0.4 * step(0.5, pa_)) * (1.0 - step(0.998, pa_))); }\n"
	"#endif\n"
	"#else\n"
	// bilinear between the 4 texels around (transparent ones left out; less than half covered = transparent)
	"#define BILSAMP(ST, T, WW) { float2 st_ = (ST) - 0.5; float2 b0 = floor(st_); float2 f = st_ - b0; \\\n"
	"  float4 t00 = texel(vram, b0, vTp, vWin); float4 t10 = texel(vram, b0 + float2(1.0, 0.0), vTp, vWin); \\\n"
	"  float4 t01 = texel(vram, b0 + float2(0.0, 1.0), vTp, vWin); float4 t11 = texel(vram, b0 + float2(1.0, 1.0), vTp, vWin); \\\n"
	"  float4 wv = float4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y); \\\n"
	"  wv *= float4(step(0.0, t00.a), step(0.0, t10.a), step(0.0, t01.a), step(0.0, t11.a)); \\\n"
	"  WW = wv.x + wv.y + wv.z + wv.w; T = (t00 * wv.x + t10 * wv.y + t01 * wv.z + t11 * wv.w) / max(WW, 0.0001); }\n"
	"#endif\n"
	"#if BILIN == 2\n"
	// anisotropic (2 taps): two bilinear samples along the direction the texture is squeezed most on screen
	"  float2 dx = ddx(vTex), dy = ddy(vTex);\n"
	"  float2 ax = dot(dx, dx) > dot(dy, dy) ? dx : dy;\n"
	"  float4 ta; float Wa; float4 tb; float Wb;\n"
	"  BILSAMP(CL(vTex - 0.25 * ax), ta, Wa)\n"
	"  BILSAMP(CL(vTex + 0.25 * ax), tb, Wb)\n"
	"  DROP(Wa + Wb - 1.0)\n"
	"  float4 t = (ta * Wa + tb * Wb) / max(Wa + Wb, 0.0001);\n"
	"#else\n"
	"  float4 t; float W;\n"
	"  BILSAMP(CL(vTex), t, W)\n"
	"  DROP(W - 0.5)\n"
	"#endif\n"
	"  float semi = step(0.5, t.a);\n"
	"#else\n"
	// the PS1 takes the texel nearest to the value at the pixel's corner (half a texel added, Mednafen-exact), not the
	// one under the centre truncated: the same for 1:1 sprites, but a sky polygon with u going 208 -> 209 (two colours of
	// a palette) showed 208 nearly everywhere: sand-coloured holes in Tekken 3's sky. (vVp: the PS1 position, for the change
	// per PS1 pixel at any scale and either axis direction)
	"#if SPR\n"
	"  float4 t = texel(vram, CLP(floor(vTex)), vTp, vWin);\n"
	"#else\n"
	"  float4 t = texel(vram, CLP(floor(vTex - 0.5 * (ddx(vTex) / ddx(vVp.x) + ddy(vTex) / ddy(vVp.y)) + 0.5)), vTp, vWin);\n"
	"#endif\n"
	"  DROP(t.a)\n"
	"  float semi = t.a;\n"
	"#endif\n"
	"#if KIND == 4 && BILIN\n"
	"  float mbit = step(0.8, t.a);\n"
	"#else\n"
	"  float mbit = semi;\n"
	"#endif\n"
	"#if FILT == 1\n"
	"  DROP(0.5 - semi)\n"
	"#elif FILT == 2\n"
	"  DROP(semi - 0.5)\n"
	"#endif\n"
	"  float3 rgb = min(t.rgb * vCol.rgb * (255.0 / 128.0), 1.0);\n"
	"#endif\n"
	"#if OPQ\n"
	"  float a = max(mbit, cfg.w);\n"
	"#else\n"
	"  float a = cfg.x < 0.0 ? max(mbit, cfg.w) : (semi > 0.5 ? cfg.x : cfg.y);\n"
	"  if (semi > 0.5) rgb *= cfg.z;\n"
	"#endif\n"
	"#if ONCE && CLIP\n"
	"  if (kill < 0.0 || vPos.x < area.x || vPos.y < area.y || vPos.x >= area.z || vPos.y >= area.w) discard;\n"
	"#elif ONCE\n"
	"  if (kill < 0.0) discard;\n"
	"#endif\n"
	"  return float4(rgb, a);\n"
	"}\n";

// uploads and VRAM copies: a texture drawn 1:1 (point) into the scaled VRAM
static const char *vs_blit =
	"void main(float2 position, float2 texcoord, float4 out vPosition : POSITION, float2 out vTex : TEXCOORD0)\n"
	"{ vPosition = float4(position.x * (1.0 / 512.0) - 1.0, position.y * (1.0 / 256.0) - 1.0, 0.5, 1.0); vTex = texcoord; }\n";
static const char *fs_blit =
	"float4 main(float2 vTex : TEXCOORD0, uniform sampler2D src, uniform float4 cfg) : COLOR\n"
	// cfg.xy (VRAM copies at a fractional scale): the texel snapped to the centre of its 1x texel. A PS1 texel is 1.5 or 1.25
	// target pixels there, so an odd shift would read the edge pixels of the neighbour texel (garbled text)
	"{ float2 uv = cfg.x > 0.0 ? (floor(vTex * cfg.xy) + 0.5) / cfg.xy : vTex;\n"
	"  float4 t = tex2D(src, uv); return float4(t.rgb, max(t.a, cfg.w)); }\n";

typedef struct {
	float x, y, w;
	int16_t u, v;    // texel coordinates (integers; the sprite flip makes them negative)
	uint32_t col;
	uint16_t tp[4];  // texture page x, y, palette x, y (VRAM pixels)
	uint16_t win[4]; // texture window mask x, y, offset x, y (texels); 36 bytes a vertex
} GV;

enum { B_NONE, B_HALF, B_ADD, B_SUB, B_MASK };
typedef struct {
	GxProg *p;
	GxParam vram, area, cfg, vlin; // (vlin: kind 4 with bilinear, the decoded texture with the GPU's filter)
	int failed;
} PrimProg;
static PrimProg s_pp[6][3][5][2][4][3]; // [kind][filt][blend][clip][win: 0 none, 1 power-of-two tiles, 2 any mask, 3 none and a sprite][bilinear: 0 no, 1 bilinear, 2 anisotropic]
static GxProg *s_blit;
static GxParam s_blit_src, s_blit_cfg;

unsigned gxr_compile_us; // time spent compiling programs (the first use of each variant: a hitch the governor ignores)
static PrimProg *prim_prog(int kind, int filt, int blend, int clip, int win, int bil)
{
	PrimProg *pp = &s_pp[kind][filt][blend][clip][win][bil];
	// (a sprite maps its texels 1:1 and straight: the texel under the pixel's centre, without the corner rule's derivatives)
	const int spr = win == 3;
	if (spr) win = 0;
	if (!pp->p) {
		static char src[12288], vsrc[2048];
		snprintf(src, sizeof(src), "#define KIND %d\n#define FILT %d\n#define CLIP %d\n#define WIN %d\n#define FLAT %d\n#define BILIN %d\n#define CLAMP %d\n#define SPR %d\n#define OPQ %d\n%s", kind, filt, clip, win, gxr_test_flat, bil, kind && !win && (!spr || bil), spr, blend == B_NONE && !filt, fs_prim_body);
		// (a point-sampled sprite needs no clamp: its pixel centres are inside it, and it takes the texel under the centre)
		snprintf(vsrc, sizeof(vsrc), "#define KIND %d\n#define CLIP %d\n#define WIN %d\n#define CLAMP %d\n%s", kind, clip, win, kind && !win && (!spr || bil), vs_prim_body);
		GxAttr a[5] = {
			{ "position", SCE_GXM_ATTRIBUTE_FORMAT_F32, 3, 0 },
			{ "texcoord", SCE_GXM_ATTRIBUTE_FORMAT_S16, 2, 12 },
			{ "color", SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4, 16 },
		};
		int na = 3; // (the attributes a variant doesn't read are dropped by the compiler)
		if (kind && kind < 4) a[na++] = (GxAttr){ "tp", SCE_GXM_ATTRIBUTE_FORMAT_U16, 4, 20 };
		if (win) a[na++] = (GxAttr){ "win", SCE_GXM_ATTRIBUTE_FORMAT_U16, 4, 28 };
		else if (kind && (!spr || bil)) a[na++] = (GxAttr){ "win", SCE_GXM_ATTRIBUTE_FORMAT_S16, 4, 28 }; // (the clamp rectangle: signed, flipped sprites go below 0)
		static const int bl[5] = { GX_BLEND_NONE, GX_BLEND_PSX_HALF, GX_BLEND_PSX_ADD, GX_BLEND_PSX_SUB, GX_BLEND_PSX_MASK };
		if (pp->failed)
			return NULL;
		const uint64_t c0 = sceKernelGetProcessTimeWide();
		pp->p = gx_prog(vsrc, src, a, na, sizeof(GV), bl[blend]);
		gxr_compile_us += (unsigned)(sceKernelGetProcessTimeWide() - c0);
		if (!pp->p) {
			RSTV_LOG("gxr: program %d/%d/%d/%d/%d/%d FAILED", kind, filt, blend, clip, win, bil);
			pp->failed = 1;
			return NULL;
		}
		pp->vram = gx_param(pp->p, "vram");
		pp->area = gx_param(pp->p, "area");
		pp->cfg = gx_param(pp->p, "cfg");
		if (kind == 4 && bil)
			pp->vlin = gx_param(pp->p, "vlin");
	}
	return pp;
}

// ------------------------------------------------------------------ batches
#define MAXV 6144
static GV s_v[MAXV];
static int s_nv;
static struct {
	int kind, filt, blend, clip, win, bil;
	float cfg[4];
	int area[4];
	const GxTex *ctex; // kinds 4 and 5: the decoded texture
} s_cur;
static const GxTex *s_next_ctex; // (the decoded texture of the next primitive, kind 4)

static const PrimProg *s_last_pp; // (the program and uniforms of the last draw in this scene: a change of decoded
static float s_last_cfg[4];       //  texture alone needs only the texture and the draw)
static int s_last_area[4];

static void scene_open(void)
{
	if (s_open)
		return;
	s_last_pp = NULL;
	gx_begin(s_vram);
	s_open = 1;
	s_scenes_frame++;
}

static inline int diff16(const void *a, const void *b) // (inline: memcmp is a call, and there were several a polygon)
{
	const uint32_t *p = (const uint32_t *)a, *q = (const uint32_t *)b;
	return ((p[0] ^ q[0]) | (p[1] ^ q[1]) | (p[2] ^ q[2]) | (p[3] ^ q[3])) != 0;
}
static void batch_flush(void)
{
	if (!s_nv)
		return;
	PrimProg *pp = prim_prog(s_cur.kind, s_cur.filt, s_cur.blend, s_cur.clip, s_cur.win, s_cur.bil);
	GV *v = pp ? (GV *)gx_temp(s_nv * (int)sizeof(GV)) : NULL;
	if (v) {
		memcpy(v, s_v, s_nv * sizeof(GV));
		scene_open();
		if (pp != s_last_pp || diff16(s_last_cfg, s_cur.cfg) || diff16(s_last_area, s_cur.area)) {
			gx_use(pp->p);
			const float ar[4] = { (float)s_cur.area[0], (float)s_cur.area[1], (float)s_cur.area[2], (float)s_cur.area[3] };
			gx_set4(pp->area, ar);
			gx_set4(pp->cfg, s_cur.cfg);
			s_last_pp = pp;
			memcpy(s_last_cfg, s_cur.cfg, sizeof(s_last_cfg));
			memcpy(s_last_area, s_cur.area, sizeof(s_last_area));
		}
		gx_set_tex(pp->vram, s_cur.kind >= 4 ? s_cur.ctex : s_vram);
		if (s_cur.kind == 4 && s_cur.bil)
			gx_set_tex(pp->vlin, s_cur.ctex + 1); // (the same texels, linear filter: TcEnt.t[1], RGBA cache only)
		gx_draw(SCE_GXM_PRIMITIVE_TRIANGLES, v, gx_seq_indices(s_nv), s_nv);
		dbg_draws++;
		dbg_v[s_cur.clip][s_cur.win == 1 || s_cur.win == 2] += s_nv; // (win 3 = a sprite without a window)
		dbg_semi += s_cur.blend != B_NONE ? s_nv : 0;
	}
	s_nv = 0;
}

// the batch state a primitive needs; flushes on a change
static void batch_state(int kind, int filt, int blend, int clip, int win, int bil, const float *cfg, const int *area)
{
	if (s_nv && ((kind >= 4 && s_cur.ctex != s_next_ctex) || s_cur.kind != kind || s_cur.filt != filt || s_cur.blend != blend || s_cur.clip != clip || s_cur.win != win || s_cur.bil != bil
			|| diff16(s_cur.cfg, cfg) || (clip && diff16(s_cur.area, area))))
		batch_flush();
	s_cur.clip = clip;
	s_cur.win = win;
	s_cur.bil = bil;
	if (s_nv + 6 > MAXV)
		batch_flush();
	s_cur.kind = kind;
	s_cur.ctex = s_next_ctex;
	s_cur.filt = filt;
	s_cur.blend = blend;
	memcpy(s_cur.cfg, cfg, sizeof(s_cur.cfg));
	memcpy(s_cur.area, area, sizeof(s_cur.area));
}

static void scene_close(void)
{
	batch_flush();
	if (s_open) {
		gx_end();
		s_open = 0;
	}
}

// ------------------------------------------------------------------ dirty rectangles (written in the open scene)
#define MAXD 16
static int s_dirty[MAXD][4], s_nd;
static int s_dunion[4]; // all of them together (quick test first)

static void dirty_add(int x0, int y0, int x1, int y1)
{
	if (x0 < 0) x0 = 0;
	if (y0 < 0) y0 = 0;
	if (x1 > 1024) x1 = 1024;
	if (y1 > 512) y1 = 512;
	if (x0 >= x1 || y0 >= y1)
		return;
	for (int i = 0; i < s_nd; i++) { // inside one already?
		int *d = s_dirty[i];
		if (x0 >= d[0] && y0 >= d[1] && x1 <= d[2] && y1 <= d[3])
			return;
	}
	if (s_nd == MAXD) { // merge all into one
		for (int i = 1; i < s_nd; i++) {
			if (s_dirty[i][0] < s_dirty[0][0]) s_dirty[0][0] = s_dirty[i][0];
			if (s_dirty[i][1] < s_dirty[0][1]) s_dirty[0][1] = s_dirty[i][1];
			if (s_dirty[i][2] > s_dirty[0][2]) s_dirty[0][2] = s_dirty[i][2];
			if (s_dirty[i][3] > s_dirty[0][3]) s_dirty[0][3] = s_dirty[i][3];
		}
		s_nd = 1;
	}
	s_dirty[s_nd][0] = x0;
	s_dirty[s_nd][1] = y0;
	s_dirty[s_nd][2] = x1;
	s_dirty[s_nd][3] = y1;
	if (!s_nd) {
		s_dunion[0] = x0; s_dunion[1] = y0; s_dunion[2] = x1; s_dunion[3] = y1;
	} else {
		if (x0 < s_dunion[0]) s_dunion[0] = x0;
		if (y0 < s_dunion[1]) s_dunion[1] = y0;
		if (x1 > s_dunion[2]) s_dunion[2] = x1;
		if (y1 > s_dunion[3]) s_dunion[3] = y1;
	}
	s_nd++;
}

// 32x32 blocks drawn by the GPU since gpulib's copy was last brought up to date (uploads and fills are in both copies)
static uint32_t s_gpu_blk[16]; // row = 16 blocks of 32 lines, bit = 32 blocks of 32 columns
static uint32_t s_gen[16][32], s_gen_now = 1; // (texture cache: see below)
// in a marked block, the lines gpulib's copy still has right (not drawn on, or uploaded again since), for its left and right
// 16 columns. Without this a block stayed marked for good: Tekken 3's menus drew where its fights keep their textures, and
// no fight texture was ever decoded (the slow shader, 40 fps)
static uint32_t s_cov[16][32][2];
static uint32_t s_cov_any[16]; // (the marked blocks with any such line)
static uint32_t line_mask(int y0, int y1) // lines [y0, y1) of a block, 0..32
{
	return (y1 >= 32 ? 0xffffffffu : (1u << y1) - 1) & ~((1u << y0) - 1);
}
static void gpu_mark(int x0, int y0, int x1, int y1)
{
	if (x0 < 0) x0 = 0;
	if (y0 < 0) y0 = 0;
	if (x1 > 1024) x1 = 1024;
	if (y1 > 512) y1 = 512;
	if (x0 >= x1 || y0 >= y1)
		return;
	const int bx0 = x0 >> 5, bx1 = (x1 - 1) >> 5;
	const uint32_t bits = (bx1 - bx0 == 31) ? 0xffffffffu : (((1u << (bx1 - bx0 + 1)) - 1) << bx0);
	int bumped = 0;
	for (int by = y0 >> 5; by <= (y1 - 1) >> 5; by++) {
		const uint32_t todo = bits & (~s_gpu_blk[by] | s_cov_any[by]); // (the others have nothing left to lose)
		if (!todo)
			continue;
		const uint32_t m = line_mask(y0 > by * 32 ? y0 - by * 32 : 0, y1 < by * 32 + 32 ? y1 - by * 32 : 32);
		for (int bx = bx0; bx <= bx1; bx++) {
			if (!(todo >> bx & 1))
				continue;
			uint32_t *c = s_cov[by][bx];
			if (!(s_gpu_blk[by] >> bx & 1))
				c[0] = c[1] = 0xffffffffu;
			const uint32_t m0 = x0 < bx * 32 + 16 ? m : 0, m1 = x1 > bx * 32 + 16 ? m : 0;
			if ((c[0] & m0) | (c[1] & m1)) {
				if (!bumped) { s_gen_now++; bumped = 1; }
				s_gen[by][bx] = s_gen_now;
				c[0] &= ~m0;
				c[1] &= ~m1;
			}
			if (c[0] | c[1]) s_cov_any[by] |= 1u << bx;
			else s_cov_any[by] &= ~(1u << bx);
		}
		s_gpu_blk[by] |= bits;
	}
}
// [x0,x1) x [y0,y1) was written in gpulib's copy too (an upload, a fill): right there again
static void cpu_right(int x0, int y0, int x1, int y1)
{
	if (x0 < 0) x0 = 0;
	if (y0 < 0) y0 = 0;
	if (x1 > 1024) x1 = 1024;
	if (y1 > 512) y1 = 512;
	if (x0 >= x1 || y0 >= y1)
		return;
	for (int by = y0 >> 5; by <= (y1 - 1) >> 5; by++) {
		if (!s_gpu_blk[by])
			continue;
		const uint32_t m = line_mask(y0 > by * 32 ? y0 - by * 32 : 0, y1 < by * 32 + 32 ? y1 - by * 32 : 32);
		for (int bx = x0 >> 5; bx <= (x1 - 1) >> 5; bx++) {
			if (!(s_gpu_blk[by] >> bx & 1))
				continue;
			uint32_t *c = s_cov[by][bx];
			if (x0 <= bx * 32 && x1 >= bx * 32 + 16) c[0] |= m;
			if (x0 <= bx * 32 + 16 && x1 >= bx * 32 + 32) c[1] |= m;
			if ((c[0] & c[1]) == 0xffffffffu) {
				s_gpu_blk[by] &= ~(1u << bx);
				s_cov_any[by] &= ~(1u << bx);
			} else if (c[0] | c[1])
				s_cov_any[by] |= 1u << bx;
		}
	}
}

// ------------------------------------------------------------------ decoded texture cache
// 4/8-bit textures cost most of the GPU time of a 2D screen: the shader split the VRAM word into the index and read the
// palette, per pixel (4 times with bilinear). The CPU decodes a page + palette once from gpulib's VRAM copy into 16-bit
// palette colours, and the shader reads that. Only while gpulib's copy is right there (no GPU drawing on those blocks)
// and nothing wrote them since: else the old way. Writes are tracked per 32x32 block with a generation number
static void gen_bump(int x0, int y0, int x1, int y1)
{
	if (x0 < 0) x0 = 0;
	if (y0 < 0) y0 = 0;
	if (x1 > 1024) x1 = 1024;
	if (y1 > 512) y1 = 512;
	if (x0 >= x1 || y0 >= y1)
		return;
	s_gen_now++;
	for (int by = y0 >> 5; by <= (y1 - 1) >> 5; by++)
		for (int bx = x0 >> 5; bx <= (x1 - 1) >> 5; bx++)
			s_gen[by][bx] = s_gen_now;
}
static void gen_bump_wrap(int x, int y, int w, int h) // (a rectangle that may wrap at the right/bottom edges)
{
	for (int py = 0; py < 2; py++)
		for (int px = 0; px < 2; px++) {
			gen_bump(px ? 0 : x, py ? 0 : y, px ? x + w - 1024 : x + w, py ? y + h - 512 : y + h);
			cpu_right(px ? 0 : x, py ? 0 : y, px ? x + w - 1024 : x + w, py ? y + h - 512 : y + h);
		}
}

int gxr_tcache = 1; // (flag file notc: off)
#define TC_N 64
// (one 2048 x 3072 atlas instead, to keep batches whole: stripes at the page edges and slower; 4096 wide: black)
typedef struct { uint32_t key, stamp, checked, used; GxTex t[2]; } TcEnt; // t[0] point, t[1] linear (same memory)
static TcEnt s_tc[TC_N];
static uint32_t s_tc_key[TC_N]; // (the keys alone, for a quick search; ~0 = empty)
static uint8_t s_tc_hint[256];  // (the slot a key hashed here was last found in)
static int s_tc_state; // 0 not made, 1 ready, -1 no memory
static unsigned dbg_tc_hit, dbg_tc_dec, dbg_tc_no;
// the blocks of [x0, x0+w) x [y0, y0+h) (x wraps) unchanged since stamp and right in gpulib's copy
static int tc_region_ok(int x0, int y0, int w, int h, uint32_t stamp)
{
	for (int by = y0 >> 5; by <= (y0 + h - 1) >> 5; by++)
		for (int x = x0; x < x0 + w; x = (x | 31) + 1) {
			const int bx = (x & 1023) >> 5;
			if (s_gen[by][bx] > stamp)
				return 0;
			if (s_gpu_blk[by] >> bx & 1) {
				const uint32_t m = line_mask(y0 > by * 32 ? y0 - by * 32 : 0, y0 + h < by * 32 + 32 ? y0 + h - by * 32 : 32);
				const int c0 = x & 31, c1 = x0 + w - x + c0; // (the columns of this block asked for)
				if ((c0 < 16 && (s_cov[by][bx][0] & m) != m) || (c1 > 16 && (s_cov[by][bx][1] & m) != m))
					return 0;
			}
		}
	return 1;
}
static const GxTex *tc_get(int depth, uint32_t tpage, int clx, int cly)
{
	if (s_tc_state <= 0) {
		if (s_tc_state < 0 || !gpu.vram)
			return NULL;
		uint8_t *m = (uint8_t *)gx_gpu_mem(TC_N * 256 * 256 * 4);
		if (!m) {
			s_tc_state = -1;
			RSTV_LOG("gxr: texture cache: no memory");
			return NULL;
		}
		for (int i = 0; i < TC_N; i++) {
			TcEnt *e = &s_tc[i];
			memset(e, 0, sizeof(*e));
			e->key = s_tc_key[i] = ~0u;
			for (int k = 0; k < 2; k++) {
				GxTex *t = &e->t[k];
				t->data = m + i * 256 * 256 * 4;
				t->w = t->h = 256;
				t->stride = 1024;
				t->bpp = 32;
				sceGxmTextureInitLinear(&t->tex, t->data, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 256, 256, 0);
				const SceGxmTextureFilter fl = k ? SCE_GXM_TEXTURE_FILTER_LINEAR : SCE_GXM_TEXTURE_FILTER_POINT;
				sceGxmTextureSetMinFilter(&t->tex, fl);
				sceGxmTextureSetMagFilter(&t->tex, fl);
			}
		}
		s_tc_state = 1;
	}
	const uint32_t key = (uint32_t)depth << 20 | (tpage & 31) << 15 | (uint32_t)(clx >> 4) << 9 | (uint32_t)cly;
	const int px = (tpage & 15) * 64, py = ((tpage >> 4) & 1) * 256, pw = depth ? 128 : 64, cw = depth ? 256 : 16;
	const unsigned now = gx_frame_next(), done = gx_frame_done();
	const unsigned h = (key ^ (key >> 8) ^ (key >> 16)) & 255;
	TcEnt *e = s_tc_key[s_tc_hint[h]] == key ? &s_tc[s_tc_hint[h]] : NULL;
	if (!e)
		for (int i = 0; i < TC_N; i++)
			if (s_tc_key[i] == key) {
				e = &s_tc[i];
				s_tc_hint[h] = (uint8_t)i;
				break;
			}
	if (e) {
		if (e->checked == s_gen_now || (tc_region_ok(px, py, pw, 256, e->stamp) && tc_region_ok(clx, cly, cw, 1, e->stamp))) {
			e->checked = s_gen_now;
			e->used = now;
			dbg_tc_hit++;
			return &e->t[0];
		}
		e->key = s_tc_key[e - s_tc] = ~0u; // (stale)
		e = NULL; // another slot: the GPU may still read this one, or hold its old texels in its texture cache
	}
	// pages rewritten all the time (sprite animation: Mega Man X4 decoded 11 pages a frame, 23 fps): the old way for a while.
	// Decodes per page, halved every 30 VRAM scenes (about half a second; no clock read: this runs for every primitive)
	static uint8_t churn[32];
	static unsigned churn_t;
	if (now - churn_t >= 30) {
		churn_t = now;
		for (int i = 0; i < 32; i++)
			churn[i] >>= 1;
	}
	if (churn[tpage & 31] >= 6) {
		dbg_tc_no++;
		return NULL;
	}
	if (!tc_region_ok(px, py, pw, 256, s_gen_now) || !tc_region_ok(clx, cly, cw, 1, s_gen_now)) {
		dbg_tc_no++;
		return NULL; // (drawn by the GPU: gpulib's copy is out of date there)
	}
	if (!e) { // the least recently used slot the GPU is done with
		for (int i = 0; i < TC_N; i++)
			if (done >= s_tc[i].used && (!e || s_tc[i].used < e->used))
				e = &s_tc[i];
		if (!e) {
			dbg_tc_no++;
			return NULL;
		}
		s_tc_hint[h] = (uint8_t)(e - s_tc);
	}
	// RGBA8: the 5-bit channels widened, alpha 0 for the transparent colour (0x0000), 254 semi-transparent, 255 opaque
	uint32_t pal[256];
	const uint16_t *cl = gpu.vram + cly * 1024;
	for (int i = 0; i < cw; i++) {
		const unsigned c = cl[(clx + i) & 1023];
		const unsigned r = c & 31, g = (c >> 5) & 31, b = (c >> 10) & 31;
		pal[i] = !c ? 0 : (uint32_t)(((r << 3) | (r >> 2)) | ((g << 3) | (g >> 2)) << 8 | ((b << 3) | (b >> 2)) << 16 | (c & 0x8000 ? 254u : 255u) << 24);
	}
	static uint32_t row[256];
	for (int y = 0; y < 256; y++) {
		const uint16_t *src = gpu.vram + (py + y) * 1024;
		if (!depth)
			for (int i = 0; i < 64; i++) {
				const uint16_t w = src[(px + i) & 1023];
				row[i * 4] = pal[w & 15];
				row[i * 4 + 1] = pal[(w >> 4) & 15];
				row[i * 4 + 2] = pal[(w >> 8) & 15];
				row[i * 4 + 3] = pal[w >> 12];
			}
		else
			for (int i = 0; i < 128; i++) {
				const uint16_t w = src[(px + i) & 1023];
				row[i * 2] = pal[w & 255];
				row[i * 2 + 1] = pal[w >> 8];
			}
		memcpy(e->t[0].data + y * 1024, row, 1024);
	}
	if (churn[tpage & 31] < 255)
		churn[tpage & 31]++;
	e->key = s_tc_key[e - s_tc] = key;
	e->stamp = e->checked = s_gen_now;
	e->used = now;
	dbg_tc_dec++;
	return &e->t[0];
}

// The same cache with the GPU's own palette textures (P4/P8): the page's index bytes are copied as they are (a row is one
// memcpy, no texel decoding), and the palettes live apart (16 or 256 colours). One page with many palettes (Tekken 3's
// fighters) is copied once; 8-bit pages fit as well. The shader is the same: the palette carries the alpha codes
int gxr_tcpal = 1; // (flag file tcrgba: the RGBA decode above instead)
#define IX_N 48
#define PL_N 512 // (128 ran out in Tekken 3's fights)
#define CB_N 128
typedef struct { uint32_t key, stamp, checked, partial, used; uint8_t *data; } IxEnt; // (partial: the generation at which the whole page was found not right)
typedef struct { uint32_t key, stamp, checked, used; uint32_t *pal; } PlEnt;
typedef struct { int ix, pl; uint32_t ixs, pls; GxTex t[2]; } CbEnt;
static IxEnt s_ix[IX_N];
static PlEnt s_pl[PL_N];
static uint8_t s_ix_at[64];    // the slot each page (depth, tpage) was last put in
static uint16_t s_pl_at[1024]; // the slot a palette hashed here was last found in
static CbEnt s_cb[CB_N];
static int s_tcp_state;
// uv: the texels the primitive uses (u, v min and max). A page with a wrong part (Tekken 3: its screen reaches into one) is
// good for the primitives that stay out of it
static const GxTex *tcp_get(int depth, uint32_t tpage, int clx, int cly, const int *uv)
{
	if (s_tcp_state <= 0) {
		if (s_tcp_state < 0 || !gpu.vram)
			return NULL;
		uint8_t *m = (uint8_t *)gx_gpu_mem(IX_N * 65536 + PL_N * 1024);
		if (!m) {
			s_tcp_state = -1;
			RSTV_LOG("gxr: palette texture cache: no memory");
			return NULL;
		}
		for (int i = 0; i < IX_N; i++) { memset(&s_ix[i], 0, sizeof(IxEnt)); s_ix[i].key = ~0u; s_ix[i].data = m + i * 65536; }
		for (int i = 0; i < PL_N; i++) { memset(&s_pl[i], 0, sizeof(PlEnt)); s_pl[i].key = ~0u; s_pl[i].pal = (uint32_t *)(m + IX_N * 65536 + i * 1024); }
		for (int i = 0; i < CB_N; i++) s_cb[i].ix = -1;
		s_tcp_state = 1;
	}
	const unsigned now = gx_frame_next(), done = gx_frame_done();
	// the same page and palette as the last primitive, nothing changed since: the same texture
	static struct { uint32_t tp, cl, gen; unsigned now; const GxTex *t; } last;
	const uint32_t ltp = (uint32_t)depth << 5 | (tpage & 31), lcl = (uint32_t)cly << 16 | (uint32_t)clx;
	if (last.t && last.tp == ltp && last.cl == lcl && last.gen == s_gen_now && last.now == now) {
		dbg_tc_hit++;
		return last.t;
	}
	const int px = (tpage & 15) * 64, py = ((tpage >> 4) & 1) * 256, pw = depth ? 128 : 64, cw = depth ? 256 : 16;
	// the page's indices
	const uint32_t ik = (uint32_t)depth << 5 | (tpage & 31);
	IxEnt *xe = NULL;
	if (s_ix[s_ix_at[ik & 63]].key == ik)
		xe = &s_ix[s_ix_at[ik & 63]];
	static uint8_t churn[32];
	static unsigned churn_t;
	if (now - churn_t >= 30) {
		churn_t = now;
		for (int i = 0; i < 32; i++)
			churn[i] >>= 1;
	}
	const int us = depth ? 1 : 2, sx = px + (uv[0] >> us), sw = (uv[1] >> us) - (uv[0] >> us) + 1, sy = py + uv[2], sh = uv[3] - uv[2] + 1;
	if (xe && xe->checked != s_gen_now) {
		if (xe->partial != s_gen_now && tc_region_ok(px, py, pw, 256, xe->stamp))
			xe->checked = s_gen_now;
		else if (xe->partial = s_gen_now, tc_region_ok(sx, sy, sw, sh, xe->stamp))
			;
		else if (!tc_region_ok(sx, sy, sw, sh, s_gen_now)) {
			dbg_tc_no++; // (those texels are drawn by the GPU; the rest of the page stays good)
			return NULL;
		} else {
			xe->key = ~0u; // (rewritten: a new slot, the GPU may still read this one)
			xe = NULL;
			if (churn[tpage & 31] < 255) churn[tpage & 31]++;
		}
	}
	if (!xe) {
		if (churn[tpage & 31] >= 6 || !tc_region_ok(sx, sy, sw, sh, s_gen_now)) {
			dbg_tc_no++;
			return NULL;
		}
		for (int i = 0; i < IX_N; i++)
			if (done >= s_ix[i].used && (!xe || s_ix[i].used < xe->used))
				xe = &s_ix[i];
		if (!xe) {
			dbg_tc_no++;
			return NULL;
		}
		// (always P8: 4-bit pages one byte a texel, low nibble first as in the PS1's VRAM; the GPU's P4 came out garbled)
		static uint16_t ex[256];
		if (!ex[1]) for (int i = 0; i < 256; i++) ex[i] = (uint16_t)((i & 15) | (i >> 4) << 8);
		static uint8_t row[256];
		for (int y = 0; y < 256; y++) {
			const uint16_t *src = gpu.vram + (py + y) * 1024;
			if (depth)
				for (int i = 0; i < 128; i++) { const uint16_t w = src[(px + i) & 1023]; row[i * 2] = (uint8_t)w; row[i * 2 + 1] = (uint8_t)(w >> 8); }
			else
				for (int i = 0; i < 64; i++) { const uint16_t w = src[(px + i) & 1023]; const uint16_t a = ex[w & 255], b = ex[w >> 8]; row[i * 4] = (uint8_t)a; row[i * 4 + 1] = (uint8_t)(a >> 8); row[i * 4 + 2] = (uint8_t)b; row[i * 4 + 3] = (uint8_t)(b >> 8); }
			memcpy(xe->data + y * 256, row, 256);
		}
		xe->key = ik;
		s_ix_at[ik & 63] = (uint8_t)(xe - s_ix);
		xe->stamp = s_gen_now;
		xe->checked = xe->partial = 0;
		dbg_tc_dec++;
	}
	xe->used = now;
	// the palette
	const uint32_t pk = (uint32_t)depth << 20 | (uint32_t)(clx >> 4) << 9 | (uint32_t)cly;
	PlEnt *pe = NULL;
	uint16_t *at = &s_pl_at[(pk ^ pk >> 7 ^ pk >> 13) & 1023];
	if (s_pl[*at].key == pk)
		pe = &s_pl[*at];
	else
		for (int i = 0; i < PL_N; i++)
			if (s_pl[i].key == pk) { pe = &s_pl[i]; *at = (uint16_t)i; break; }
	if (pe && pe->checked != s_gen_now) {
		if (tc_region_ok(clx, cly, cw, 1, pe->stamp))
			pe->checked = s_gen_now;
		else {
			pe->key = ~0u;
			pe = NULL;
		}
	}
	if (!pe) {
		if (!tc_region_ok(clx, cly, cw, 1, s_gen_now)) {
			dbg_tc_no++;
			return NULL;
		}
		for (int i = 0; i < PL_N; i++)
			if (done >= s_pl[i].used && (!pe || s_pl[i].used < pe->used))
				pe = &s_pl[i];
		if (!pe) {
			dbg_tc_no++;
			return NULL;
		}
		// RGBA8: the 5-bit channels widened, alpha 0 for the transparent colour (0x0000), 254 semi-transparent, 255 opaque
		const uint16_t *cl = gpu.vram + cly * 1024;
		for (int i = 0; i < cw; i++) {
			const unsigned c = cl[(clx + i) & 1023];
			const unsigned r = c & 31, g = (c >> 5) & 31, b = (c >> 10) & 31;
			pe->pal[i] = !c ? 0 : (uint32_t)(((r << 3) | (r >> 2)) | ((g << 3) | (g >> 2)) << 8 | ((b << 3) | (b >> 2)) << 16 | (c & 0x8000 ? 254u : 255u) << 24);
		}
		pe->key = pk;
		*at = (uint16_t)(pe - s_pl);
		pe->stamp = pe->checked = s_gen_now;
	}
	pe->used = now;
	// the texture header for this page + palette
	const int xi = (int)(xe - s_ix), pi = (int)(pe - s_pl);
	const unsigned h = ((unsigned)xi * 31u + (unsigned)pi * 7u) & (CB_N - 1);
	CbEnt *c = &s_cb[h];
	if (c->ix != xi || c->pl != pi || c->ixs != xe->stamp || c->pls != pe->stamp) {
		if (s_nv && s_cur.ctex == &c->t[0])
			batch_flush(); // (the batch drawn with the old header goes first)
		for (int k = 0; k < 2; k++) {
			GxTex *t = &c->t[k];
			t->data = xe->data;
			t->w = t->h = 256;
			t->stride = 256;
			t->bpp = 8;
			sceGxmTextureInitLinear(&t->tex, xe->data, SCE_GXM_TEXTURE_FORMAT_P8_ABGR, 256, 256, 0);
			sceGxmTextureSetPalette(&t->tex, pe->pal);
			const SceGxmTextureFilter fl = k ? SCE_GXM_TEXTURE_FILTER_LINEAR : SCE_GXM_TEXTURE_FILTER_POINT;
			sceGxmTextureSetMinFilter(&t->tex, fl);
			sceGxmTextureSetMagFilter(&t->tex, fl);
		}
		c->ix = xi; c->pl = pi; c->ixs = xe->stamp; c->pls = pe->stamp;
	}
	dbg_tc_hit++;
	last.t = xe->checked == s_gen_now ? &c->t[0] : NULL; // (a page with a wrong part is looked at primitive by primitive)
	last.tp = ltp; last.cl = lcl; last.gen = s_gen_now; last.now = now;
	return &c->t[0];
}

// a read of [x0,x1) x [y0,y1) (VRAM wraps around): ends the scene when it was written in this scene
static void hazard(int x0, int y0, int x1, int y1)
{
	if (!s_nd)
		return;
	if (x1 <= 1024 && y1 <= 512 && (x0 >= s_dunion[2] || x1 <= s_dunion[0] || y0 >= s_dunion[3] || y1 <= s_dunion[1]))
		return; // (no wrap and outside everything written: the usual case)
	const int nwx = x1 > 1024 ? 2 : 1, nwy = y1 > 512 ? 2 : 1;
	for (int wy = 0; wy < nwy; wy++)
		for (int wx = 0; wx < nwx; wx++) {
			const int ox = wx ? -1024 : 0, oy = wy ? -512 : 0;
			const int a0 = x0 + ox, a1 = x1 + ox, b0 = y0 + oy, b1 = y1 + oy;
			if (a1 <= 0 || b1 <= 0)
				continue;
			for (int i = 0; i < s_nd; i++) {
				const int *d = s_dirty[i];
				if (a0 < d[2] && a1 > d[0] && b0 < d[3] && b1 > d[1]) {
					scene_close();
					s_nd = 0;
					s_splits++;
					return;
				}
			}
		}
}

// ------------------------------------------------------------------ primitives
typedef struct {
	float x, y, w;
	int u, v;
	uint32_t col;
} PV;

// exact projected vertices recorded by the GTE (gte.c pgxp_put)
typedef struct { uint32_t key, frame, seq; float x, y, z; } PS1VPgxp; // (same as in the core, gte.c)
PS1VPgxp ps1v_pgxp[16384]; // (4096 filled up in busy scenes: neighbours fell back to whole pixels, gaps)
uint32_t ps1v_pgxp_frame = 1;
// PGXP memory mode: the GTE screen registers stored to RAM (SWC2) keep their exact value by address; the GPU reads
// its commands straight from RAM, so each vertex finds its own (no collisions between vertices on the same pixel)
typedef struct { uint32_t word; int ok; float x, y, z; } PS1VFifo;
PS1VFifo ps1v_fifo[3];
typedef struct { uint32_t addr, word, frame; float x, y, z; } PS1VMem;
#define PGXP_MEM 65536
extern PS1VMem ps1v_pmem[PGXP_MEM]; // (in the core, gte.c: its store hook is called from the ARM code of the dynarec)
uint8_t *ps1v_ram; // (set by the core: psxmem.c)
int ps1v_pgxp_mem = 1;
int gxr_pgxp = 1;
static int s_depth_by_pos; // (this polygon's depth came by position: perspective, but no bilinear, which costs: FF9 59 -> 50 fps)
int gxr_bilinear = 1; // 3D polygons (exact depth known): bilinear texture filtering
int gxr_bil_all; // ... and every textured primitive (2D backgrounds, sprites, text too)
int gxr_aniso; // 3D polygons: anisotropic (2 bilinear taps) instead of bilinear


static inline int sext11(uint32_t v) { return (int)((int32_t)(v << 21) >> 21); }

// the state the drawing side works with (a second thread: see the queue below), apart from the one the commands set
static int b_area[4], b_mask, b_sprite, b_dpos;
static uint32_t b_win;
// texture footprint of a primitive (texels used, VRAM coordinates) -> hazard check
static void tex_hazard(int depth, int tpx, int tpy, int clutx, int cluty, int umin, int umax, int vmin, int vmax)
{
	if (b_win & 0x3ff) { // texture window: the whole 256x256 page
		umin = vmin = 0;
		umax = vmax = 255;
	}
	// the right and bottom edge coordinates aren't sampled (the PS1 draws up to max - 1): without this a 64 wide
	// page at x 960 reached 1025 and wrapped onto the frame at x 0, a scene split every frame (SotN)
	if (umax > umin) umax--;
	if (vmax > vmin) vmax--;
	if (umin < 0) umin = 0;
	if (vmin < 0) vmin = 0;
	if (umax > 255) umax = 255;
	if (vmax > 255) vmax = 255;
	const int sh = depth == 0 ? 2 : depth == 1 ? 1 : 0;
	hazard(tpx + (umin >> sh), tpy + vmin, tpx + (umax >> sh) + 1, tpy + vmax + 1);
	if (depth < 2)
		hazard(clutx, cluty, clutx + (depth == 0 ? 16 : 256), cluty + 1);
}

// draws n (3 or 4) vertices: a triangle or a quad (0 1 2, 1 2 3)
// tex: 0 or 1; tpage: E1 bits; clut: the clut half word; semi: semi-transparent; raw: no colour modulation
// the PS1 skips a triangle with an edge too long (x >= 1024, y >= 512), each triangle of a quad on its own. ixy: the
// integer positions of the command (the check is on those: a PGXP position a fraction past them turned a 511-pixel sky
// polygon into a 512 one, dropped: holes in Tekken 3's sky); NULL = the positions of pv
static int tri_big(const int *ixy, int a, int b, int c)
{
	const int t[3] = { a, b, c };
	for (int i = 0; i < 3; i++) {
		const int p = t[i], q = t[(i + 1) % 3];
		const int dx = ixy[p * 2] - ixy[q * 2], dy = ixy[p * 2 + 1] - ixy[q * 2 + 1];
		if (dx >= 1024 || -dx >= 1024 || dy >= 512 || -dy >= 512)
			return 1;
	}
	return 0;
}
static void poly_out(const PV *pv, int n, int tex, uint32_t tpage, uint32_t clut, int semi, int raw)
{
	const int depth = (tpage >> 7) & 3;
	const int mode = (tpage >> 5) & 3;
	const uint16_t tpx = (uint16_t)((tpage & 15) * 64), tpy = (uint16_t)(((tpage >> 4) & 1) * 256);
	const uint16_t clx = (uint16_t)((clut & 63) * 16), cly = (uint16_t)((clut >> 6) & 511);
	// (4-bit only: 8-bit decoded textures left black dots in Crash 2's warp room portal, cause not found)
	// filtered primitives: the RGBA cache (the GPU's own bilinear); the others: native palettes (no decoding at all)
	int pbil = !(tex && gxr_bilinear && (gxr_bil_all || (pv[0].w != 1.0f && !b_dpos))) || (b_win & 0x3ff) ? 0 : gxr_aniso && pv[0].w != 1.0f ? 2 : 1;
	// (the RGBA cache stays 4-bit only: 8-bit decoded there came out garbled, cause not found; the palette textures are right)
	int uv[4] = { 255, 0, 255, 0 };
	if (tex && depth <= 1) {
		for (int i = 0; i < n; i++) {
			const int u = pv[i].u < 0 ? 0 : pv[i].u > 255 ? 255 : pv[i].u, v = pv[i].v < 0 ? 0 : pv[i].v > 255 ? 255 : pv[i].v;
			if (pv[i].u < 0 || pv[i].u > 256 || pv[i].v < 0 || pv[i].v > 256) { uv[0] = uv[2] = 0; uv[1] = uv[3] = 255; break; } // (it wraps)
			if (u < uv[0]) uv[0] = u;
			if (u > uv[1]) uv[1] = u;
			if (v < uv[2]) uv[2] = v;
			if (v > uv[3]) uv[3] = v;
		}
		if (b_win & 0x3ff) { uv[0] = uv[2] = 0; uv[1] = uv[3] = 255; } // (a texture window: anywhere)
	}
	const GxTex *ct = !tex || !gxr_tcache || depth > 1 ? NULL : !pbil && gxr_tcpal ? tcp_get(depth, tpage, clx, cly, uv)
	                : depth == 0 ? tc_get(depth, tpage, clx, cly) : NULL;
	// 4-bit and 8-bit pages filtered in the shader straight from VRAM cost 8 reads a pixel (FF9's text boxes: 20 fps): 8-bit
	// ones are filtered from the palette texture (kind 5, 4 reads instead of 8), and what has no copy (a page rewritten every frame) is drawn point-sampled
	int k5 = 0;
	if (pbil && depth <= 1 && !ct) {
		if (gxr_tcache && gxr_tcpal) ct = tcp_get(depth, tpage, clx, cly, uv);
		k5 = ct && depth == 1;
		pbil = k5;
	}
	s_next_ctex = ct;
	const int kind = ct ? 4 + k5 : tex ? (depth == 0 ? 1 : depth == 1 ? 2 : 3) : 0;
	uint16_t win[4] = { 0, 0, 0, 0 };
	int winmode = 0;
	if (tex && (b_win & 0x3ff)) {
		const int mx = b_win & 31, my = (b_win >> 5) & 31, ox = (b_win >> 10) & 31, oy = (b_win >> 15) & 31;
		// the cleared bits a power-of-two tile size leaves (all the bits from the size up): the fast shader
		const int szx = 256 - mx * 8, szy = 256 - my * 8;
		if (!(szx & (szx - 1)) && !(szy & (szy - 1))) {
			winmode = 1;
			win[0] = (uint16_t)szx;
			win[1] = (uint16_t)szy;
		} else {
			winmode = 2;
			win[0] = (uint16_t)(mx * 8);
			win[1] = (uint16_t)(my * 8);
		}
		win[2] = (uint16_t)((ox & mx) * 8);
		win[3] = (uint16_t)((oy & my) * 8);
	}
	if (tex && !winmode) { // the clamp rectangle (CL/CLP in the shader): min texel, and the edge after the last one
		int umin = 32767, umax = -32768, vmin = 32767, vmax = -32768;
		for (int i = 0; i < n; i++) {
			if (pv[i].u < umin) umin = pv[i].u;
			if (pv[i].u > umax) umax = pv[i].u;
			if (pv[i].v < vmin) vmin = pv[i].v;
			if (pv[i].v > vmax) vmax = pv[i].v;
		}
		win[0] = (uint16_t)(int16_t)umin; win[1] = (uint16_t)(int16_t)vmin;
		// (a sprite's u + w is already past its last texel; a polygon's vertices name texels, the last one included)
		win[2] = (uint16_t)(int16_t)(umax + !b_sprite); win[3] = (uint16_t)(int16_t)(vmax + !b_sprite);
	}
	if (tex && !ct) { // (a decoded texture is a copy: drawing over its VRAM in this scene doesn't matter)
		int umin = 255, umax = 0, vmin = 255, vmax = 0;
		for (int i = 0; i < n; i++) {
			if (pv[i].u < umin) umin = pv[i].u;
			if (pv[i].u > umax) umax = pv[i].u;
			if (pv[i].v < vmin) vmin = pv[i].v;
			if (pv[i].v > vmax) vmax = pv[i].v;
		}
		tex_hazard(depth == 3 ? 2 : depth, (int)tpx, (int)tpy, (int)clx, (int)cly, umin, umax, vmin, vmax);
	}
	// passes: opaque; semi: one blended pass, or (mode 2, subtract, textured) opaque texels then semi texels
	int passes[3][3], np = 0; // filt, blend, cfg set
	if (!semi) {
		passes[np][0] = 0; passes[np][1] = B_NONE; passes[np][2] = 0; np++;
	} else if (mode == 2) {
		if (tex) { passes[np][0] = 1; passes[np][1] = B_NONE; passes[np][2] = 0; np++; }
		passes[np][0] = tex ? 2 : 0; passes[np][1] = B_SUB; passes[np][2] = 2; np++;
	} else {
		passes[np][0] = 0; passes[np][1] = mode == 0 ? B_HALF : B_ADD; passes[np][2] = mode == 0 ? 1 : mode == 1 ? 3 : 4; np++;
	}
	// a semi-transparent pixel takes the texel's bit 15 (or the forced one) like any other: the blended pass leaves the
	// alpha channel alone, so a second pass writes it. Without it the bit of whatever was there before stayed, and a
	// game drawing its last frame back over the new one (Ghost in the Shell) turned it into noise
	if (semi) { passes[np][0] = mode == 2 && tex ? 2 : 0; passes[np][1] = B_MASK; passes[np][2] = 0; np++; }
	// (NEON, and whole numbers after: a float compare stalls the Cortex-A9 ~20 cycles, and there were 24 a polygon)
	float32x2_t lo = vld1_f32(&pv[0].x), hi = lo;
	for (int i = 1; i < n; i++) {
		const float32x2_t q = vld1_f32(&pv[i].x);
		lo = vmin_f32(lo, q);
		hi = vmax_f32(hi, q);
	}
	int32_t bb[4]; // minx miny maxx maxy, in 1/256 of a pixel
	vst1q_s32(bb, vcvtq_n_s32_f32(vcombine_f32(lo, hi), 8));
	dbg_prims++;
	if (bb[2] < b_area[0] * 256 || bb[3] < b_area[1] * 256 || bb[0] >= b_area[2] * 256 || bb[1] >= b_area[3] * 256) {
		dbg_cut++;
		return;
	}
	// the draw-area test per pixel only for primitives that cross its edge (at 2x the pixel centres are
	// x + 0.25 and x + 0.75, and PGXP edges are not whole: a polygon ending at 228.3 filled half of line 228)
	const int clip = bb[0] < b_area[0] * 256 || bb[1] < b_area[1] * 256 || bb[2] > b_area[2] * 256 || bb[3] > b_area[3] * 256;
	for (int p = 0; p < np; p++) {
		float cfg[4];
		switch (passes[p][2]) {
		case 0: cfg[0] = -1; cfg[1] = -1; cfg[2] = 1; break; // opaque
		case 1: cfg[0] = 0.5f; cfg[1] = 1; cfg[2] = 1; break;  // B/2 + F/2
		case 2: cfg[0] = 1; cfg[1] = 1; cfg[2] = 1; break;     // B - F (semi texels only)
		case 3: cfg[0] = 1; cfg[1] = 0; cfg[2] = 1; break;     // B + F
		default: cfg[0] = 1; cfg[1] = 0; cfg[2] = 0.25f; break; // B + F/4
		}
		cfg[3] = (float)b_mask;
		batch_state(kind, passes[p][0], passes[p][1], clip, winmode ? winmode : b_sprite && tex ? 3 : 0, pbil, cfg, b_area); // (no filtering with a texture window: tiles repeat, and that shader is too big for the compiler)
		static const int tri[2][3] = { { 0, 1, 2 }, { 1, 2, 3 } };
		for (int t = 0; t < n - 2; t++)
			for (int k = 0; k < 3; k++) {
				const PV *q = &pv[tri[t][k]];
				GV *g = &s_v[s_nv++];
				g->x = q->x;
				g->y = q->y;
				g->w = q->w;
				g->u = (int16_t)q->u;
				g->v = (int16_t)q->v;
				g->col = raw && tex ? 0x808080 : q->col;
				g->tp[0] = tpx;
				g->tp[1] = tpy;
				g->tp[2] = clx;
				g->tp[3] = cly;
				memcpy(g->win, win, sizeof(win));
			}
	}
	{
		const int ix0 = bb[0] >> 8, iy0 = bb[1] >> 8, ix1 = (bb[2] >> 8) + 1, iy1 = (bb[3] >> 8) + 1;
		const int dx0 = ix0 < b_area[0] ? b_area[0] : ix0, dy0 = iy0 < b_area[1] ? b_area[1] : iy0;
		const int dx1 = ix1 > b_area[2] ? b_area[2] : ix1, dy1 = iy1 > b_area[3] ? b_area[3] : iy1;
		dirty_add(dx0, dy0, dx1, dy1);
		gpu_mark(dx0, dy0, dx1, dy1);
	}
}

// ------------------------------------------------------------------ the drawing thread
// The emulation thread only reads the commands and finds the vertices; textures, batches and the GXM calls (most of the
// work: Tekken 3's fights, 6 ms a frame) go through this queue to a thread on another core, in order, each polygon with the
// state it was given. Whatever else touches the VRAMs, the caches or GXM calls gq_sync() first: the queue empty, one thread
typedef struct {
	PV v[4];
	int16_t area[4];
	uint32_t win;
	uint16_t tpage, clut;
	uint8_t n, tex, semi, raw, mask, sprite, dpos, fill;
} Job;
#define GQ_N 2048
static Job s_gq[GQ_N];
static uint32_t s_gq_head, s_gq_tail; // (head: next to draw, tail: next free)
static int s_gq_sleep;
static SceUID s_gq_sema = -1;
static int s_gq_on;
int gxr_thread = 1; // (flag file nogpt: off)
static void draw_fill(int x, int y, int w, int h, uint32_t col);
static void job_run(const Job *j)
{
	if (j->fill) {
		draw_fill(j->v[0].u, j->v[0].v, j->v[1].u, j->v[1].v, j->v[0].col);
		return;
	}
	for (int i = 0; i < 4; i++) b_area[i] = j->area[i];
	b_win = j->win;
	b_mask = j->mask;
	b_sprite = j->sprite;
	b_dpos = j->dpos;
	poly_out(j->v, j->n, j->tex, j->tpage, j->clut, j->semi, j->raw);
}
static int gq_thread(SceSize a, void *b)
{
	(void)a; (void)b;
	uint32_t h = 0;
	for (;;) {
		int spin = 0;
		while (__atomic_load_n(&s_gq_tail, __ATOMIC_ACQUIRE) == h) {
			if (++spin < 2000)
				continue;
			__atomic_store_n(&s_gq_sleep, 1, __ATOMIC_SEQ_CST);
			if (__atomic_load_n(&s_gq_tail, __ATOMIC_SEQ_CST) == h)
				sceKernelWaitSema(s_gq_sema, 1, NULL);
			__atomic_store_n(&s_gq_sleep, 0, __ATOMIC_SEQ_CST);
			spin = 0;
		}
		job_run(&s_gq[h & (GQ_N - 1)]);
		h++;
		__atomic_store_n(&s_gq_head, h, __ATOMIC_RELEASE);
	}
	return 0;
}
static void gq_wake(void)
{
	if (__atomic_load_n(&s_gq_sleep, __ATOMIC_SEQ_CST))
		sceKernelSignalSema(s_gq_sema, 1); // (one already pending: an error, no harm)
}
static void gq_wait(uint32_t left) // until at most that many are left
{
	int spin = 0;
	while (s_gq_tail - __atomic_load_n(&s_gq_head, __ATOMIC_ACQUIRE) > left) {
		if (!(spin & 255))
			gq_wake();
		if (++spin > 4000)
			sceKernelDelayThread(50);
	}
}
static void gq_sync(void)
{
	if (s_gq_on)
		gq_wait(0);
}
static void gq_start(void)
{
	static int tried;
	if (tried || !gxr_thread)
		return;
	tried = 1;
	s_gq_sema = sceKernelCreateSema("ps1v_gpu", 0, 0, 1, NULL);
	const SceUID t = s_gq_sema < 0 ? -1 : sceKernelCreateThread("ps1v_gpu", gq_thread, 0x10000100 - 10, 0x40000, 0, SCE_KERNEL_CPU_MASK_USER_1 | SCE_KERNEL_CPU_MASK_USER_2, NULL);
	s_gq_on = t >= 0 && sceKernelStartThread(t, 0, NULL) >= 0;
	RSTV_LOG("gxr: drawing thread %s (%08x)", s_gq_on ? "on" : "FAILED", (unsigned)t);
}
static Job *job_new(void)
{
	static Job own; // (no thread: drawn at once)
	if (!s_gq_on)
		return &own;
	if (s_gq_tail - __atomic_load_n(&s_gq_head, __ATOMIC_ACQUIRE) >= GQ_N)
		gq_wait(GQ_N - 64);
	return &s_gq[s_gq_tail & (GQ_N - 1)];
}
static void job_put(const Job *j)
{
	if (!s_gq_on) {
		job_run(j);
		return;
	}
	__atomic_store_n(&s_gq_tail, s_gq_tail + 1, __ATOMIC_SEQ_CST);
	if (!(s_gq_tail & 15))
		gq_wake();
}
static int s_in_sprite;
static void draw_poly(const PV *pv, int n, int tex, uint32_t tpage, uint32_t clut, int semi, int raw, const int *ixy)
{
	int own[8];
	if (!ixy) {
		for (int i = 0; i < n; i++) { own[i * 2] = (int)pv[i].x; own[i * 2 + 1] = (int)pv[i].y; }
		ixy = own;
	}
	const int big0 = tri_big(ixy, 0, 1, 2), big1 = n == 4 && tri_big(ixy, 1, 2, 3);
	if (big0 && (n == 3 || big1))
		return;
	if (big0 || big1) { // a quad with one triangle too big: the other one alone
		draw_poly(pv + big0, 3, tex, tpage, clut, semi, raw, ixy + big0 * 2);
		return;
	}
	s_fprims++;
	Job *j = job_new();
	for (int i = 0; i < n; i++) j->v[i] = pv[i];
	for (int i = 0; i < 4; i++) j->area[i] = (int16_t)s_area[i];
	j->win = s_win;
	j->tpage = (uint16_t)tpage; j->clut = (uint16_t)clut;
	j->n = (uint8_t)n; j->tex = tex != 0; j->semi = semi != 0; j->raw = raw != 0;
	j->mask = (uint8_t)s_mask_set; j->sprite = (uint8_t)s_in_sprite; j->dpos = (uint8_t)s_depth_by_pos;
	j->fill = 0;
	job_put(j);
}

static void draw_line(int x0, int y0, uint32_t c0, int x1, int y1, uint32_t c1, int semi)
{
	const int dx = x1 - x0, dy = y1 - y0;
	if (dx >= 1024 || -dx >= 1024 || dy >= 512 || -dy >= 512)
		return;
	PV q[4];
	// a 1-pixel wide quad along the major axis, covering both end pixels
	const float ax = (float)x0 + 0.5f, ay = (float)y0 + 0.5f, bx = (float)x1 + 0.5f, by = (float)y1 + 0.5f;
	const float adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
	const float len = adx > ady ? adx : ady;
	float ex = 0, ey = 0; // half a pixel beyond the ends
	if (len > 0) { ex = 0.5f * dx / len; ey = 0.5f * dy / len; }
	else ex = 0.5f;
	float px, py;
	if (adx >= ady) { px = 0; py = 0.5f; } else { px = 0.5f; py = 0; }
	q[0].x = ax - ex - px; q[0].y = ay - ey - py; q[0].col = c0;
	q[1].x = ax - ex + px; q[1].y = ay - ey + py; q[1].col = c0;
	q[2].x = bx + ex - px; q[2].y = by + ey - py; q[2].col = c1;
	q[3].x = bx + ex + px; q[3].y = by + ey + py; q[3].col = c1;
	for (int i = 0; i < 4; i++) { q[i].u = q[i].v = 0; q[i].w = 1; }
	draw_poly(q, 4, 0, s_tpage, 0, semi, 0, NULL);
}

static void draw_sprite(int x, int y, int w, int h, uint32_t col, int tex, int u, int v, uint32_t clut, int semi, int raw)
{
	if (w <= 0 || h <= 0)
		return;
	PV q[4];
	const int fx = (s_tpage >> 12) & 1, fy = (s_tpage >> 13) & 1;
	const int u0 = fx ? u + 1 : u, u1 = fx ? u + 1 - w : u + w;
	const int v0 = fy ? v + 1 : v, v1 = fy ? v + 1 - h : v + h;
	q[0].x = (float)x; q[0].y = (float)y; q[0].u = u0; q[0].v = v0;
	q[1].x = (float)(x + w); q[1].y = (float)y; q[1].u = u1; q[1].v = v0;
	q[2].x = (float)x; q[2].y = (float)(y + h); q[2].u = u0; q[2].v = v1;
	q[3].x = (float)(x + w); q[3].y = (float)(y + h); q[3].u = u1; q[3].v = v1;
	for (int i = 0; i < 4; i++) { q[i].col = col; q[i].w = 1; }
	s_in_sprite = 1;
	draw_poly(q, 4, tex, s_tpage, clut, semi, raw, NULL);
	s_in_sprite = 0;
}

static void draw_fill(int x, int y, int w, int h, uint32_t col)
{
	x &= 0x3f0;
	y &= 0x1ff;
	w = ((w & 0x3ff) + 15) & ~15;
	h &= 0x1ff;
	if (!w || !h)
		return;
	static const int full[4] = { 0, 0, 1024, 512 };
	const float cfg[4] = { -1, -1, 1, 0 };
	// (VRAM wraps: split at the right and bottom edges)
	for (int py = 0; py < 2; py++)
		for (int px = 0; px < 2; px++) {
			int x0 = px ? 0 : x, x1 = px ? x + w - 1024 : (x + w > 1024 ? 1024 : x + w);
			int y0 = py ? 0 : y, y1 = py ? y + h - 512 : (y + h > 512 ? 512 : y + h);
			if (x1 <= x0 || y1 <= y0)
				continue;
			batch_state(0, 0, B_NONE, 0, 0, 0, cfg, full);
			const float X0 = (float)x0, Y0 = (float)y0, X1 = (float)x1, Y1 = (float)y1;
			const float c[6][2] = { { X0, Y0 }, { X1, Y0 }, { X0, Y1 }, { X1, Y0 }, { X0, Y1 }, { X1, Y1 } };
			for (int k = 0; k < 6; k++) {
				GV *g = &s_v[s_nv++];
				memset(g, 0, sizeof(*g));
				g->x = c[k][0];
				g->y = c[k][1];
				g->w = 1;
				g->col = col;
			}
			dirty_add(x0, y0, x1, y1);
			gen_bump(x0, y0, x1, y1);
			if (gpu.vram) { // (gpulib's copy too: no read back needed for filled areas)
				const uint16_t c15 = (uint16_t)(((col >> 3) & 31) | ((col >> 11) & 31) << 5 | ((col >> 19) & 31) << 10);
				for (int yy = y0; yy < y1; yy++) {
					uint16_t *d = gpu.vram + yy * 1024;
					for (int xx = x0; xx < x1; xx++)
						d[xx] = c15;
				}
				cpu_right(x0, y0, x1, y1);
			}
		}
}

// a textured rectangle copied 1:1 (point) into VRAM [dx,dx+w) x [dy,dy+h); src texture coords u0..u1, v0..v1
static int s_blit_snap; // (set around a VRAM copy at a fractional scale)
static void blit(const SceGxmTexture *src, int dx, int dy, int w, int h, float u0, float v0, float u1, float v1, int mask)
{
	batch_flush();
	dbg_blits++;
	float *v = (float *)gx_temp(16 * sizeof(float));
	if (!v || !s_blit)
		return;
	const float X0 = (float)dx, Y0 = (float)dy, X1 = (float)(dx + w), Y1 = (float)(dy + h);
	const float d[16] = { X0, Y0, u0, v0, X1, Y0, u1, v0, X0, Y1, u0, v1, X1, Y1, u1, v1 };
	memcpy(v, d, sizeof(d));
	scene_open();
	gx_use(s_blit);
	s_last_pp = NULL;
	const float cfg[4] = { s_blit_snap ? 1024.0f : 0.0f, 512.0f, 0, (float)mask };
	gx_set4(s_blit_cfg, cfg);
	if (s_blit_src.p)
		sceGxmSetFragmentTexture(gx_context(), s_blit_src.index, src);
	gx_draw(SCE_GXM_PRIMITIVE_TRIANGLE_STRIP, v, gx_seq_indices(4), 4);
	dirty_add(dx, dy, dx + w, dy + h);
}

// ------------------------------------------------------------------ init
static GxTex *level_rt(int l)
{
	const int T = s_tall && k_scale[l] > 1.0f;
	if (!s_rt[T][l]) {
		const int w = (int)(1024 * k_scale[l]), h = T ? 512 : (int)(512 * k_scale[l]);
		GxTex *t = gx_tex(w, h, GX_RGBA8 | GX_CDRAM, 0, 48 + 4 * T + l);
		if (!t) {
			RSTV_LOG("gxr: VRAM render target %dx%d FAILED", w, h);
			return NULL;
		}
		gx_tex_repeat(t);
		s_rt_lin[T][l] = *t;
		gx_tex_filter(&s_rt_lin[T][l], 1);
		sceGxmTextureSetUAddrMode(&s_rt_lin[T][l].tex, SCE_GXM_TEXTURE_ADDR_CLAMP);
		sceGxmTextureSetVAddrMode(&s_rt_lin[T][l].tex, SCE_GXM_TEXTURE_ADDR_CLAMP);
		s_rt[T][l] = t;
	}
	return s_rt[T][l];
}

static int init_gpu_side(void)
{
	if (s_vram)
		return 1;
	gxr_level = gxr_level_max = gxr_start_level >= 0 && gxr_start_level < GXR_LEVELS ? gxr_start_level
	                          : gxr_scale <= 1 ? GXR_LEVELS - 1 : 0; // (default: the best, 2x; the governor goes down to 1x when needed)
	s_vram = level_rt(gxr_level);
	if (!s_vram)
		return 0;
	const GxAttr ba[2] = { { "position", SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, 0 }, { "texcoord", SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, 8 } };
	s_blit = gx_prog(vs_blit, fs_blit, ba, 2, 16, GX_BLEND_NONE);
	if (s_blit) {
		s_blit_src = gx_param(s_blit, "src");
		s_blit_cfg = gx_param(s_blit, "cfg");
	}
	// compile the common programs now (not in the middle of a game)
	for (int k = 0; k < 4; k++)
		for (int c = 0; c < 2; c++) {
			prim_prog(k, 0, B_NONE, c, 0, 0);
			prim_prog(k, 0, B_HALF, c, 0, 0);
			prim_prog(k, 0, B_ADD, c, 0, 0);
			if (k && gxr_bilinear)
				prim_prog(k, 0, B_NONE, c, 0, 1);
		}
	RSTV_LOG("gxr: VRAM %dx%d ready", s_vram->w, s_vram->h);
	return 1;
}

// ------------------------------------------------------------------ gpulib entry points
int renderer_init(void)
{
	return 0;
}

void renderer_finish(void)
{
	gq_sync();
}

void renderer_set_config(const struct rearmed_cbs *config)
{
	(void)config;
}

void renderer_notify_screen_change(const struct psx_gpu_screen *screen)
{
	(void)screen;
}

void renderer_set_interlace(int enable, int is_odd)
{
	(void)enable;
	(void)is_odd;
}

static void set_e(uint32_t w)
{
	switch (w >> 24) {
	case 0xe1: s_tpage = w & 0x3fff; break;
	case 0xe2: s_win = w & 0xfffff; break;
	case 0xe3: s_area[0] = w & 0x3ff; s_area[1] = (w >> 10) & 0x1ff; break;
	case 0xe4: s_area[2] = (w & 0x3ff) + 1; s_area[3] = ((w >> 10) & 0x1ff) + 1; break;
	case 0xe5: s_offx = sext11(w); s_offy = sext11(w >> 11); break;
	case 0xe6: s_mask_set = w & 1; s_mask_check = (w >> 1) & 1; break;
	}
}

void renderer_sync_ecmds(uint32_t *ecmds)
{
	for (int i = 1; i <= 6; i++)
		if (ecmds[i])
			set_e(ecmds[i]);
}

// CPU -> VRAM (from gpu.vram, already written by gpulib): drawn into the scaled VRAM
// 24-bit videos: the frames the CPU decodes (MDEC) go straight to the screen from gpulib's copy; drawing each into the
// scaled VRAM too cost ~1 ms a frame in the videos for nothing. Postponed: copied in once the screen is 15-bit again
static int s_vid_skip[4], s_vid_pending;
static int vid_skip(int x, int y, int w, int h)
{
	if (!(gpu.status & PSX_GPU_STATUS_RGB24) || w <= 0 || h <= 0)
		return 0;
	const int sx = gpu.screen.src_x, sy = gpu.screen.src_y, sw = gpu.screen.hres * 3 / 2 + 16, sh = gpu.screen.vres;
	if (x < sx || y < sy || x + w > sx + sw || y + h > sy + sh || x + w > 1024 || y + h > 512)
		return 0;
	if (!s_vid_pending) {
		s_vid_skip[0] = x; s_vid_skip[1] = y; s_vid_skip[2] = x + w; s_vid_skip[3] = y + h;
		s_vid_pending = 1;
	} else {
		if (x < s_vid_skip[0]) s_vid_skip[0] = x;
		if (y < s_vid_skip[1]) s_vid_skip[1] = y;
		if (x + w > s_vid_skip[2]) s_vid_skip[2] = x + w;
		if (y + h > s_vid_skip[3]) s_vid_skip[3] = y + h;
	}
	return 1;
}

void renderer_update_caches(int x, int y, int w, int h, int state_changed)
{
	gq_sync();
	(void)state_changed;
	if (!init_gpu_side() || !gpu.vram)
		return;
	gen_bump_wrap(x, y, w, h); // (gpulib's copy changed there)
	if (vid_skip(x, y, w, h))
		return;
	for (int py = 0; py < 2; py++)
		for (int px = 0; px < 2; px++) { // wrap at the right/bottom edges
			const int x0 = px ? 0 : x, x1 = px ? x + w - 1024 : (x + w > 1024 ? 1024 : x + w);
			const int y0 = py ? 0 : y, y1 = py ? y + h - 512 : (y + h > 512 ? 512 : y + h);
			const int ww = x1 - x0, hh = y1 - y0;
			if (ww <= 0 || hh <= 0)
				continue;
			const int stride = (ww + 7) & ~7;
			uint16_t *t = (uint16_t *)gx_temp(stride * hh * 2);
			if (!t)
				return;
			for (int r = 0; r < hh; r++)
				memcpy(t + r * stride, gpu.vram + (y0 + r) * 1024 + x0, ww * 2);
			SceGxmTexture tex;
			sceGxmTextureInitLinear(&tex, t, SCE_GXM_TEXTURE_FORMAT_U1U5U5U5_ABGR, stride, hh, 0);
			sceGxmTextureSetMinFilter(&tex, SCE_GXM_TEXTURE_FILTER_POINT);
			sceGxmTextureSetMagFilter(&tex, SCE_GXM_TEXTURE_FILTER_POINT);
			blit(&tex, x0, y0, ww, hh, 0, 0, (float)ww / stride, 1, 0);
		}
}

// GP0 80: VRAM -> VRAM, in the scaled VRAM
void renderer_vram_copy(int sx, int sy, int dx, int dy, int w, int h, int msb)
{
	gq_sync();
	if (!init_gpu_side())
		return;
	if (w > 1024 - dx) w = 1024 - dx; // (no wrap at the destination; rare)
	if (h > 512 - dy) h = 512 - dy;
	if (w <= 0 || h <= 0)
		return;
	hazard(sx, sy, sx + w, sy + h);
	// a source gpulib's copy has right (nothing drawn there by the GPU): the copy is made there too, so the destination stays
	// right in it (the texture cache can decode it; games move their textures around with copies)
	int src_ok = gpu.vram != NULL;
	for (int by = dy >> 5; src_ok && by <= (dy + h - 1) >> 5; by++) // (into blocks the GPU draws on anyway: no use, and slow)
		for (int x = dx; x < dx + w; x = (x | 31) + 1)
			if (s_gpu_blk[by] >> (x >> 5) & 1) { src_ok = 0; break; }
	for (int by = sy >> 5; src_ok && by <= (sy + h - 1) >> 5; by++)
		for (int x = sx; x < sx + w; x = (x | 31) + 1)
			if (s_gpu_blk[by & 15] >> ((x & 1023) >> 5) & 1) { src_ok = 0; break; }
	if (src_ok) {
		static uint16_t line[1024];
		const uint16_t m = msb ? 0x8000 : 0;
		for (int y = 0; y < h; y++) {
			const uint16_t *src = gpu.vram + ((sy + y) & 511) * 1024;
			for (int x = 0; x < w; x++)
				line[x] = src[(sx + x) & 1023] | m;
			memcpy(gpu.vram + (dy + y) * 1024 + dx, line, w * 2);
		}
		gen_bump(dx, dy, dx + w, dy + h);
	} else
		gpu_mark(dx, dy, dx + w, dy + h);
	SceGxmTexture tex = s_vram->tex; // point, repeat (the source wraps)
	s_blit_snap = k_scale[gxr_level] != (float)(int)k_scale[gxr_level];
	blit(&tex, dx, dy, w, h, sx / 1024.0f, sy / 512.0f, (sx + w) / 1024.0f, (sy + h) / 512.0f, msb);
	s_blit_snap = 0;
}

// the scaled VRAM -> gpulib's VRAM copy, for [x,x+w) x [y,y+h) (wraps)
static void readback(int x0, int y0, int w, int h)
{
	gq_sync();
	if (!s_vram || !gpu.vram || w <= 0 || h <= 0)
		return;
	if (w > 1024) w = 1024;
	if (h > 512) h = 512;
	// the blocks touched (wrapping), and among them the ones the GPU drew on
	uint32_t need[16] = { 0 };
	int any = 0;
	for (int by = 0; by < 16; by++) {
		const int ly0 = by * 32, ly1 = ly0 + 32;
		int hit = 0;
		for (int k = 0; k < 2 && !hit; k++) {
			const int a0 = y0 - k * 512, a1 = a0 + h;
			hit = a0 < ly1 && a1 > ly0;
		}
		if (!hit)
			continue;
		uint32_t cols = 0;
		for (int bx = 0; bx < 32; bx++) {
			const int lx0 = bx * 32, lx1 = lx0 + 32;
			for (int k = 0; k < 2; k++) {
				const int a0 = x0 - k * 1024, a1 = a0 + w;
				if (a0 < lx1 && a1 > lx0)
					cols |= 1u << bx;
			}
		}
		need[by] = cols & s_gpu_blk[by];
		any |= need[by] != 0;
	}
	if (!any)
		return;
	scene_close();
	s_nd = 0;
	gx_wait_offscreen(); // (not gx_finish: it waits for the display queue too)
	static uint16_t lut[3][256];
	if (!lut[0][255])
		for (int i = 0; i < 256; i++) {
			const uint16_t v = (uint16_t)((i * 31 + 127) / 255);
			lut[0][i] = v;
			lut[1][i] = v << 5;
			lut[2][i] = v << 10;
		}
	const float S = s_vram->w / 1024.0f, SY = s_vram->h / 512.0f; // (columns, rows: tall targets are 1x high)
	const uint32_t *src = (const uint32_t *)s_vram->data;
	const int sw = s_vram->stride / 4;
	// whole blocks (the rest of a block is up to date too afterwards). The scaled VRAM is GPU memory the CPU reads
	// uncached: each row's span comes over by DMA into normal memory first (pixel by pixel it was ~17 ms a frame in
	// MediEvil's videos, which the GPU draws over every frame)
	static uint32_t rowbuf[2048 + 16];
	for (int by = 0; by < 16; by++) {
		if (!need[by])
			continue;
		int b0 = 0, b1 = 31;
		while (!(need[by] >> b0 & 1)) b0++;
		while (!(need[by] >> b1 & 1)) b1--;
		const int p0 = (int)((b0 * 32 + 0.5f) * S), p1 = (int)((b1 * 32 + 31 + 0.5f) * S) + 1;
		static uint16_t xi[1024]; // (the source pixel of each PS1 column, in rowbuf)
		for (int x = b0 * 32; x < b1 * 32 + 32; x++)
			xi[x] = (uint16_t)((int)((x + 0.5f) * S) - p0);
		for (int y = by * 32; y < by * 32 + 32; y++) {
			sceDmacMemcpy(rowbuf, src + (int)((y + 0.5f) * SY) * sw + p0, (p1 - p0) * 4);
			for (int bx = b0; bx <= b1; bx++) {
				if (!(need[by] >> bx & 1))
					continue;
				uint16_t *dst = gpu.vram + y * 1024 + bx * 32;
				const uint16_t *xs = xi + bx * 32;
				for (int c = 0; c < 32; c++) {
					const uint32_t p = rowbuf[xs[c]];
					dst[c] = lut[0][p & 0xff] | lut[1][(p >> 8) & 0xff] | lut[2][(p >> 16) & 0xff] | (uint16_t)((p >> 31) << 15);
				}
			}
		}
		s_gpu_blk[by] &= ~need[by];
		s_cov_any[by] &= ~need[by];
		s_gen_now++; // (their texels changed in gpulib's copy)
		for (int bx = 0; bx < 32; bx++)
			if (need[by] >> bx & 1) s_gen[by][bx] = s_gen_now;
	}
}

// before gpulib touches its VRAM copy: for a read (GP0 C0) the rectangle is copied back from the scaled VRAM
void renderer_flush_queues(void)
{
	gq_sync();
	if (gpu.dma.h > 0 && gpu.dma.is_read)
		readback(gpu.dma.x, gpu.dma.y, gpu.dma.w, gpu.dma.h);
}

void ps1v_gpu_sync(int x, int y, int w, int h)
{
	readback(x, y, w, h);
}

int renderer_do_cmd_list(uint32_t *list, int count, uint32_t *ex_regs, int *cycles_sum_out, int *cycles_last, int *last_cmd)
{
	if (!init_gpu_side()) {
		*last_cmd = -1;
		return count;
	}
	gq_start();
	dbg_lists++;
	int cycles_sum = 0, cycles = *cycles_last;
	int pos = 0, cmd = 0;
	while (pos < count) {
		const uint32_t *w = list + pos;
		cmd = w[0] >> 24;
		int len = 1 + cmd_lengths[cmd];
		if (pos + len > count) {
			cmd = -1;
			break;
		}
		if (cmd >= 0x80 && cmd < 0xe0)
			break; // copies, CPU transfers: gpulib
		if (cmd == 0x1f)
			break;
		switch (cmd) {
		case 0x02:
			{
				Job *j = job_new();
				j->fill = 1;
				j->v[0].u = w[1] & 0xffff; j->v[0].v = w[1] >> 16; j->v[1].u = w[2] & 0xffff; j->v[1].v = w[2] >> 16;
				j->v[0].col = w[0] & 0xffffff;
				job_put(j);
			}
			gput_sum(cycles_sum, cycles, gput_fill(w[2] & 0x3ff, (w[2] >> 16) & 0x1ff));
			break;
		case 0x20 ... 0x3f: {
			const int gour = (cmd & 0x10) != 0, quad = (cmd & 8) != 0, tex = (cmd & 4) != 0, semi = (cmd & 2) != 0, raw = cmd & 1;
			const int n = quad ? 4 : 3;
			PV v[4];
			uint32_t clut = 0, tpage = s_tpage;
			int k = 0, found = 0, fpos = 0; uint32_t smin = ~0u, smax = 0; // (found: vertices whose depth is certain, from the RAM address)
			float pz[4];
			// the by-address table is big (a cache miss a vertex): looked at only in games where it finds a fair part of the
			// vertices (some copy nearly all of theirs by the CPU: Tekken 3, 2%), and in one frame of 16 to measure that
			static uint32_t mem_f, mem_look, mem_hit, mem_on = 1;
			if (ps1v_pgxp_frame != mem_f) {
				if (mem_look >= 64)
					mem_on = mem_hit * 10 >= mem_look;
				mem_f = ps1v_pgxp_frame;
				mem_look = mem_hit = 0;
			}
			const int by_mem = mem_on || !(ps1v_pgxp_frame & 15);
			if (by_mem) mem_look += n;
			if (gxr_pgxp) { // (the by-position entries on their way from memory)
				const int st = 1 + gour + tex;
				for (int i = 0, q = 1; i < n; i++, q += st)
					__builtin_prefetch(&ps1v_pgxp[(w[q] * 2654435761u) >> 18]);
			}
			int ixy[8]; // (the command's integer positions, for the size check)
			uint32_t col = w[0] & 0xffffff;
			for (int i = 0; i < n; i++) {
				if (gour && i > 0)
					col = w[k] & 0xffffff;
				if (i == 0 || gour) k++;
				const uint32_t xy = w[k++];
				v[i].x = (float)(sext11(xy) + s_offx);
				v[i].y = (float)(sext11(xy >> 16) + s_offy);
				ixy[i * 2] = sext11(xy); ixy[i * 2 + 1] = sext11(xy >> 16);
				v[i].w = 1;
				if (gxr_pgxp) {
					// first by RAM address (the list is read in place), then by screen position
					const uint32_t ra = (uint32_t)((const uint8_t *)&w[k - 1] - ps1v_ram);
					const PS1VMem *m = by_mem && ra < 0x200000 ? &ps1v_pmem[(ra >> 2) & (PGXP_MEM - 1)] : NULL;
					const uint32_t eh = (xy * 2654435761u) >> 18;
					const PS1VPgxp *e = &ps1v_pgxp[eh];
					for (int q = 1; q < 4 && e->key != xy; q++) // (four places: see pgxp_put in the core)
						e = &ps1v_pgxp[(eh + q) & 16383];
					if (m && m->addr == ra && m->word == xy && ps1v_pgxp_frame - m->frame <= 3) {
						v[i].x = m->x + s_offx;
						v[i].y = m->y + s_offy;
						pz[i] = m->z;
						found++;
						mem_hit++;
						dbg_pmem++;
					} else if (e->key == xy && ps1v_pgxp_frame - e->frame <= 3) { // (3 frames: FF9 builds its lists 2-3 frames before they are drawn: nothing matched, characters wobbled)
						// the exact position per vertex (a vertex shared by two polygons lands in the same place in both: no gaps)
						v[i].x = e->x + s_offx;
						v[i].y = e->y + s_offy;
						pz[i] = e->z;
						if (e->seq < smin) smin = e->seq;
						if (e->seq > smax) smax = e->seq;
						fpos++;
						dbg_phash++; // (by screen position: the position only. A 2D quad - CTR's letters - whose corners fall on
						// pixels of a 3D mesh drawn just before took that mesh's depth: perspective on a flat letter, pieces out of place)
					}
				}
				v[i].col = col;
				v[i].u = v[i].v = 0;
				if (tex) {
					const uint32_t uv = w[k++];
					v[i].u = uv & 0xff;
					v[i].v = (uv >> 8) & 0xff;
					if (i == 0) clut = uv >> 16;
					if (i == 1) tpage = (uv >> 16) & 0x9ff;
				}
			}
			// the vertices found by position only (the game copied them through the CPU or the scratchpad: Lara in Tomb
			// Raider, whole models elsewhere) have their depth too, when they were all made close together by the GTE, as
			// a model's are: a flat 2D quad whose corners happen to fall on a mesh's vertices takes them from all over
			// (CTR's letters got perspective from a by-position depth before)
			s_depth_by_pos = found < n && found + fpos == n && smax - smin < 1024;
			if (s_depth_by_pos)
				found = n;
			if (found == n) // all the depths certain: perspective (else flat, as the PS1)
				for (int i = 0; i < n; i++)
					v[i].w = pz[i] * (1.0f / 4096.0f);
			if (tex) {
				s_tpage = (s_tpage & ~0x9ffu) | tpage;
				ex_regs[1] = (ex_regs[1] & ~0x1ffu) | (tpage & 0x1ff);
			}
			draw_poly(v, n, tex, tex ? tpage : s_tpage, clut, semi, raw, ixy);
			gput_sum(cycles_sum, cycles, gour ? (tex ? gput_poly_base_gt() : gput_poly_base_g()) : (tex ? gput_poly_base_t() : gput_poly_base()));
			break;
		}
		case 0x40 ... 0x5f: {
			const int gour = (cmd & 0x10) != 0, poly = (cmd & 8) != 0, semi = (cmd & 2) != 0;
			if (!poly) {
				const uint32_t c0 = w[0] & 0xffffff, xy0 = w[1];
				const uint32_t c1 = gour ? w[2] & 0xffffff : c0, xy1 = gour ? w[3] : w[2];
				draw_line(sext11(xy0) + s_offx, sext11(xy0 >> 16) + s_offy, c0, sext11(xy1) + s_offx, sext11(xy1 >> 16) + s_offy, c1, semi);
				gput_sum(cycles_sum, cycles, gput_line(0));
				break;
			}
			// polyline: up to the 0x5xxx5xxx terminator
			int k = 1, done = 0;
			uint32_t c0 = w[0] & 0xffffff, xy0 = w[k++];
			for (;;) {
				if (pos + k >= count) break;
				uint32_t c1 = c0;
				if (gour) {
					if ((w[k] & 0xf000f000) == 0x50005000) { done = 1; k++; break; }
					c1 = w[k++] & 0xffffff;
					if (pos + k >= count) break;
				}
				const uint32_t xy1 = w[k];
				if (!gour && (xy1 & 0xf000f000) == 0x50005000) { done = 1; k++; break; }
				k++;
				draw_line(sext11(xy0) + s_offx, sext11(xy0 >> 16) + s_offy, c0, sext11(xy1) + s_offx, sext11(xy1 >> 16) + s_offy, c1, semi);
				gput_sum(cycles_sum, cycles, gput_line(0));
				xy0 = xy1;
				c0 = c1;
			}
			if (!done) {
				cmd = -1;
				goto out;
			}
			len = k;
			break;
		}
		case 0x60 ... 0x7f: {
			const int tex = (cmd & 4) != 0, semi = (cmd & 2) != 0, raw = cmd & 1, sz = (cmd >> 3) & 3;
			int k = 1;
			const uint32_t xy = w[k++];
			uint32_t uv = 0;
			if (tex) uv = w[k++];
			int ww, hh;
			if (sz == 0) { ww = w[k] & 0x3ff; hh = (w[k] >> 16) & 0x1ff; }
			else if (sz == 1) ww = hh = 1;
			else if (sz == 2) ww = hh = 8;
			else ww = hh = 16;
			draw_sprite(sext11(xy) + s_offx, sext11(xy >> 16) + s_offy, ww, hh, w[0] & 0xffffff, tex, uv & 0xff, (uv >> 8) & 0xff,
				uv >> 16, semi, raw);
			gput_sum(cycles_sum, cycles, gput_sprite(ww, hh));
			break;
		}
		case 0xe1 ... 0xe6:
			set_e(w[0]);
			ex_regs[cmd & 7] = w[0];
			break;
		default:
			break;
		}
		pos += len;
	}
out:
	*cycles_sum_out += cycles_sum;
	*cycles_last = cycles;
	*last_cmd = cmd;
	return pos;
}

// ------------------------------------------------------------------ frontend side

unsigned gxr_game_frames; // (display address changes: the pictures the game itself makes; a 30 fps game shows each twice)
// a picture the game only uploaded (no polygon or sprite drawn since the last one: 15-bit movies, pictures shown whole):
// the super resolution mode sends it 1:1 from gpulib's copy, not grown in the scaled VRAM first (2 in a row to start)
static int s_upl_run;
int gxr_native_frame(uint32_t *dst, int stride, int maxw, int maxh, int *pw, int *ph)
{
	gq_sync();
	if (s_upl_run < 2 || !s_hw_frame || !s_disp.valid || !gpu.vram || (gpu.status & PSX_GPU_STATUS_RGB24))
		return 0;
	const int w = s_disp.w < maxw ? s_disp.w : maxw, h = s_disp.h < maxh ? s_disp.h : maxh;
	if (w <= 0 || h <= 0)
		return 0;
	for (int y = 0; y < h; y++) {
		const uint16_t *s = gpu.vram + ((s_disp.sy + y) & 511) * 1024;
		uint32_t *d = dst + y * stride;
		for (int x = 0; x < w; x++) {
			const uint32_t c = s[(s_disp.sx + x) & 1023], r = c & 31, g = (c >> 5) & 31, b = (c >> 10) & 31;
			d[x] = ((r << 3 | r >> 2) << 16) | ((g << 3 | g >> 2) << 8) | (b << 3 | b >> 2);
		}
		if (w < maxw) d[w] = d[w - 1]; // (the bilinear filter reads one past the edge)
	}
	if (h < maxh) memcpy(dst + h * stride, dst + (h - 1) * stride, (w < maxw ? w + 1 : w) * 4);
	*pw = w; *ph = h;
	return 1;
}
void ps1v_gpu_flip(int src_x, int src_y, int x, int y, int w, int h, int hres, int vres)
{
	if (src_x != s_disp.sx || src_y != s_disp.sy) {
		gxr_game_frames++;
		s_upl_run = s_fprims ? 0 : s_upl_run + 1;
		s_fprims = 0;
	} else if (s_fprims)
		s_upl_run = 0; // (Tekken 3 draws every picture at the same address: after its movie the uploaded one stayed, black)
	s_disp.sx = src_x; s_disp.sy = src_y;
	s_disp.x = x; s_disp.y = y; s_disp.w = w; s_disp.h = h;
	s_disp.hres = hres; s_disp.vres = vres;
	s_disp.valid = 1;
	s_hw_frame = 1;
}

void gxr_sw_frame(void) { s_hw_frame = 0; }
int gxr_hw_frame(void) { return s_hw_frame; }

// end of the emulated frame: the VRAM scene goes to the GPU (before the display scene samples it)
void gxr_end_frame(int *splits, int *scenes)
{
	gq_sync();
	if (s_vid_pending && !(gpu.status & PSX_GPU_STATUS_RGB24)) { // (the video is over: its last frames into the scaled VRAM)
		s_vid_pending = 0;
		const int *r = s_vid_skip;
		for (int by = (r[1] + 31) >> 5; by < r[3] >> 5; by++) // (blocks wholly inside: gpulib's copy is the newer one)
			for (int bx = (r[0] + 31) >> 5; bx < r[2] >> 5; bx++)
				s_gpu_blk[by] &= ~(1u << bx), s_cov_any[by] &= ~(1u << bx);
		renderer_update_caches(r[0], r[1], r[2] - r[0], r[3] - r[1], 0);
	}
	scene_close();
	s_nd = 0;
	ps1v_pgxp_frame++;
	if (ps1v_pgxp_frame % 300 == 0) {
		RSTV_LOG("gxr: vertices plain %u clip %u win %u clip+win %u, semi %u | exact by address %u by position %u", dbg_v[0][0], dbg_v[1][0], dbg_v[0][1], dbg_v[1][1], dbg_semi, dbg_pmem, dbg_phash);
		RSTV_LOG("gxr: texture cache hits %u decodes %u not usable %u", dbg_tc_hit, dbg_tc_dec, dbg_tc_no);
		dbg_tc_hit = dbg_tc_dec = dbg_tc_no = 0;
		dbg_pmem = dbg_phash = 0;
		memset(dbg_v, 0, sizeof(dbg_v));
		dbg_semi = 0;
	}
	if (++dbg_frames % 300 == 0)
		RSTV_LOG("gxr: lists %u prims %u cut %u draws %u blits %u | disp %d,%d %dx%d at %d,%d of %dx%d hw %d area %d %d %d %d off %d %d",
			dbg_lists, dbg_prims, dbg_cut, dbg_draws, dbg_blits, s_disp.sx, s_disp.sy, s_disp.w, s_disp.h, s_disp.x, s_disp.y,
			s_disp.hres, s_disp.vres, s_hw_frame, s_area[0], s_area[1], s_area[2], s_area[3], s_offx, s_offy);
	if (splits) *splits = s_splits;
	if (scenes) *scenes = s_scenes_frame;
	s_splits = 0;
	s_scenes_frame = 0;
}

// what the frontend shows: the bilinear VRAM texture and the frame's rectangle in it (native coordinates); 0 = software frame
int gxr_display(const GxTex **tex, float *sx, float *sy, float *w, float *h, float *ox, float *oy, float *fw, float *fh)
{
	if (!s_hw_frame || !s_disp.valid || !s_vram)
		return 0;
	*tex = &s_rt_lin[s_tall && k_scale[gxr_level] > 1.0f][gxr_level];
	*sx = (float)s_disp.sx; *sy = (float)s_disp.sy;
	*w = (float)s_disp.w; *h = (float)s_disp.h;
	*ox = (float)s_disp.x; *oy = (float)s_disp.y;
	*fw = (float)(s_disp.hres > 0 ? s_disp.hres : s_disp.w);
	*fh = (float)(s_disp.vres > 0 ? s_disp.vres : s_disp.h);
	return 1;
}

// savestates: before saving, what the GPU drew goes into gpulib's copy (the one the state stores);
// after loading, gpulib's copy is the truth and the old GPU-drawn blocks must not be read back over it
void gxr_sync_all(void)
{
	gq_sync();
	if (s_vram)
		readback(0, 0, 1024, 512);
}

void gxr_state_loaded(void)
{
	gq_sync();
	memset(s_gpu_blk, 0, sizeof(s_gpu_blk));
	memset(s_cov_any, 0, sizeof(s_cov_any));
	gen_bump(0, 0, 1024, 512);
}

// after a savestate is loaded: the scaled VRAM rebuilt from gpulib's copy, in a scene of its own (as at a change of level)
void gxr_state_reload(void)
{
	gq_sync();
	if (!s_vram || !gpu.vram)
		return;
	scene_close();
	s_nd = 0;
	memset(s_gpu_blk, 0, sizeof(s_gpu_blk));
	memset(s_cov_any, 0, sizeof(s_cov_any));
	renderer_update_caches(0, 0, 1024, 512, 0);
	scene_close();
	s_nd = 0;
}

static void rebuild_on(GxTex *n, int l);
// change of resolution level (between frames)
int gxr_set_level(int l)
{
	gq_sync();
	if (l < gxr_level_max) l = gxr_level_max;
	if (l > GXR_LEVELS - 1) l = GXR_LEVELS - 1;
	if (!s_vram || l == gxr_level)
		return gxr_level;
	GxTex *n = level_rt(l);
	if (!n)
		return gxr_level;
	rebuild_on(n, l);
	return l;
}

// how many render target pixels per PS1 one at level l, across (y = 0) or down (y = 1; the tall targets of the 480-line modes are 1x high)
float gxr_level_scale(int l, int y) { return y && s_tall ? 1.0f : k_scale[l < 0 ? 0 : l >= GXR_LEVELS ? GXR_LEVELS - 1 : l]; }
// the 480-line modes on the tall targets (between frames; the main loop asks when the display has changed for a while)
int gxr_want_tall(void) { return s_disp.valid && s_disp.vres > 256; }
int gxr_is_tall(void) { return s_tall; }
void gxr_set_tall(int tall)
{
	gq_sync();
	if (!s_vram || tall == s_tall)
		return;
	const int old = s_tall;
	s_tall = tall;
	GxTex *n = level_rt(gxr_level);
	if (!n) { s_tall = old; return; }
	if (n != s_vram) rebuild_on(n, gxr_level);
}

static void rebuild_on(GxTex *n, int l)
{
	scene_close();
	s_nd = 0;
	// the new target is rebuilt from gpulib's exact 1x copy, never by scaling the old one: a scaled copy
	// garbled the texture data that lives in VRAM (fonts, palettes) until the game uploaded it again
	readback(0, 0, 1024, 512); // (what the GPU drew -> gpulib's copy, at the old scale)
	s_vram = n;
	gxr_level = l;
	renderer_update_caches(0, 0, 1024, 512, 0);
	scene_close();
	s_nd = 0;
	RSTV_LOG("gxr: resolution %.2fx (%dx%d)", k_scale[l], n->w, n->h);
}
