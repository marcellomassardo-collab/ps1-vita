// PS1 Vita: standalone PlayStation emulator for the PS Vita on the PCSX-ReARMed core (GPLv2).
// The core is linked in directly (its libretro entry points, no RetroArch): video through sceGxm (video/gx.c), audio through
// sceAudioOut on its own thread, controls through sceCtrl. Speed: as fast as the console allows, at most the 60 Hz of the
// screen (vsync); the audio buffer paces PAL games.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <ctype.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/io/fcntl.h>
#include <psp2/io/stat.h>
#include <psp2/io/dirent.h>
#include <psp2/ctrl.h>
#include <psp2/audioout.h>
#include <psp2/power.h>
#include <psp2/touch.h>
#include <psp2/appmgr.h>
#include <psp2/apputil.h>
#include "libretro.h"
#include "video/gx.h"
#include "platform/log.h"
#include <psp2/pvf.h>
// menu text: the Vita's own system font (Latin, always in the firmware), drawn once into a cell atlas
#define FONT_W 8   // layout cell at size 1
#define FONT_H 16
#define FCW 16     // atlas cell: 2x the layout cell, sharp at the menu sizes
#define FCH 32
static void *pvf_alloc(void *u, unsigned n) { (void)u; return malloc(n); }
static void *pvf_realloc(void *u, void *p, unsigned n) { (void)u; return realloc(p, n); }
static void pvf_free(void *u, void *p) { (void)u; free(p); }
static int font_draw(unsigned char *px, int stride)
{
	ScePvfError e = 0;
	ScePvfInitRec ir = { 0, 4, NULL, NULL, pvf_alloc, pvf_realloc, pvf_free };
	ScePvfLibId lib = scePvfNewLib(&ir, &e);
	if (!lib || e) return 0;
	ScePvfFontId f = scePvfOpenDefaultLatinFontOnSharedMemory(lib, &e);
	if (!f || e) { scePvfDoneLib(lib); return 0; }
	scePvfSetEmboldenRate(f, 0.6f);
	for (int ch = 33; ch < 127; ch++) {
		ScePvfCharInfo ci;
		for (float sz = 13.0f; sz >= 7.0f; sz -= 0.5f) { // narrower for the wide letters (M, W): one cell each, same height
			scePvfSetCharSize(f, sz, 13.0f);
			if (scePvfGetCharInfo(f, ch, &ci) == 0 && ci.glyphMetrics.width64 <= (FCW - 1) * 64) break;
		} // (bitmapWidth/Left come back 0 here: the glyph metrics instead)
		ScePvfUserImageBufferRec ib;
		memset(&ib, 0, sizeof(ib));
		ib.pixelFormat = SCE_PVF_USERIMAGE_DIRECT8;
		ib.rect.width = FCW; ib.rect.height = FCH;
		ib.bytesPerLine = stride;
		ib.buffer = px + (ch - 32) * FCW;
		ib.xPos64 = (FCW * 64 - (int)ci.glyphMetrics.width64) / 2 - ci.glyphMetrics.horizontalBearingX64; // centred in the cell
		ib.yPos64 = 24 * 64; // baseline
		scePvfGetCharGlyphImage(f, ch, &ib);
	}
	scePvfClose(f);
	scePvfDoneLib(lib);
	return 1;
}

#define DATA "ux0:data/ps1v"
#define GAMES DATA "/games"
#define BIOS DATA "/bios"
#define SAVES DATA "/saves"

// ---------------------------------------------------------------- memory
// heap and the dynarec code block: src/sbrk.c

// ---------------------------------------------------------------- log
static FILE *s_log;
void ps1v_log(const char *fmt, ...)
{
	if (!s_log) s_log = fopen(DATA "/log.txt", "w");
	if (!s_log) return;
	va_list a;
	va_start(a, fmt);
	vfprintf(s_log, fmt, a);
	va_end(a);
	fputc('\n', s_log);
	fflush(s_log);
}
static void core_log(enum retro_log_level level, const char *fmt, ...)
{
	if (!s_log) s_log = fopen(DATA "/log.txt", "w");
	if (!s_log) return;
	va_list a;
	va_start(a, fmt);
	fprintf(s_log, "[core %d] ", (int)level);
	vfprintf(s_log, fmt, a);
	va_end(a);
	fflush(s_log);
}
static int file_exists(const char *p)
{
	SceIoStat st;
	return sceIoGetstat(p, &st) >= 0;
}

// ---------------------------------------------------------------- video
static GxProg *s_img, *s_txt, *s_fill, *s_vramp;
static GxParam u_vram_scale, u_vram_tex, u_img_scale, u_img_tex, u_txt_scale, u_txt_tex, u_txt_color, u_fill_scale, u_fill_color;
#define NTEX 3
static GxTex *s_tex[NTEX], *s_font;
static int s_cur = 0, s_fw = 320, s_fh = 240, s_have = 0;
static GxTex *s_ntex[2]; static int s_ncur; // (uploaded pictures 1:1 for the super resolution mode: two, the GPU may still read the other)
static int s_xrgb = 0; // core pixel format: 1 = XRGB8888, 0 = RGB565

static const char *vs_img =
	"void main(float2 position, float2 texcoord, uniform float4 scale,\n"
	"  float4 out vPosition : POSITION, float2 out vTex : TEXCOORD0)\n"
	"{ vPosition = float4(position * scale.xy - 1.0, 0.0, 1.0); vTex = texcoord; }\n";
// the frame is XRGB8888 in memory (B, G, R, X): the texture reads it as R, G, B, A, so the shader swaps
static const char *fs_img =
	"float4 main(float2 vTex : TEXCOORD0, uniform sampler2D tex) : COLOR\n"
	"{ float4 c = tex2D(tex, vTex); return float4(c.z, c.y, c.x, 1.0); }\n";
// the GPU's VRAM (RGBA8, already in R, G, B order)
static const char *fs_vram =
	"float4 main(float2 vTex : TEXCOORD0, uniform sampler2D tex) : COLOR\n"
	"{ return float4(tex2D(tex, vTex).rgb, 1.0); }\n";
static const char *fs_txt =
	"float4 main(float2 vTex : TEXCOORD0, uniform sampler2D tex, uniform float4 color) : COLOR\n"
	"{ return float4(color.xyz, color.w * tex2D(tex, vTex).x); }\n";
static const char *vs_fill =
	"void main(float2 position, uniform float4 scale, float4 out vPosition : POSITION)\n"
	"{ vPosition = float4(position * scale.xy - 1.0, 0.0, 1.0); }\n";
static const char *fs_fill = "float4 main(uniform float4 color) : COLOR { return color; }\n";

static uint16_t *s_quad_idx; // 0 1 2  1 3 2 (GPU memory)
static const float SC[4] = { 2.0f / 960.0f, 2.0f / 544.0f, 0, 0 };

static void video_init(void)
{
	gx_init(1);
	const GxAttr ia[2] = { { "position", SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, 0 }, { "texcoord", SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, 8 } };
	const GxAttr fa[1] = { { "position", SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, 0 } };
	s_img = gx_prog(vs_img, fs_img, ia, 2, 16, GX_BLEND_NONE);
	s_txt = gx_prog(vs_img, fs_txt, ia, 2, 16, GX_BLEND_ALPHA);
	s_fill = gx_prog(vs_fill, fs_fill, fa, 1, 8, GX_BLEND_ALPHA);
	s_vramp = gx_prog(vs_img, fs_vram, ia, 2, 16, GX_BLEND_NONE);
	if (s_vramp) { u_vram_scale = gx_param(s_vramp, "scale"); u_vram_tex = gx_param(s_vramp, "tex"); }
	if (s_img) { u_img_scale = gx_param(s_img, "scale"); u_img_tex = gx_param(s_img, "tex"); }
	if (s_txt) { u_txt_scale = gx_param(s_txt, "scale"); u_txt_tex = gx_param(s_txt, "tex"); u_txt_color = gx_param(s_txt, "color"); }
	if (s_fill) { u_fill_scale = gx_param(s_fill, "scale"); u_fill_color = gx_param(s_fill, "color"); }
	s_quad_idx = (uint16_t *)gx_static(16);
	{ const uint16_t q[6] = { 0, 1, 2, 1, 3, 2 }; memcpy(s_quad_idx, q, sizeof(q)); }
	for (int i = 0; i < NTEX; i++)
		s_tex[i] = gx_tex(1024, 512, GX_RGBA8, 1, 0); // bilinear; up to the core's enhanced 2x resolution
	for (int i = 0; i < 2; i++)
		s_ntex[i] = gx_tex(1024, 512, GX_RGBA8, 1, 0);
	s_font = gx_tex(FCW * 96, FCH, GX_L8, 1, 0);
	if (s_font) {
		memset(s_font->data, 0, s_font->stride * FCH);
		ps1v_log("video: system font %s", font_draw(s_font->data, s_font->stride) ? "ok" : "FAILED");
	}
	ps1v_log("video: programs %s", s_img && s_txt && s_fill ? "ok" : "FAILED");
}

static void quad(GxParam scale, float x0, float y0, float x1, float y1, float u0, float v0, float u1, float v1)
{
	float *v = (float *)gx_temp(16 * sizeof(float));
	if (!v) return;
	const float d[16] = { x0, y0, u0, v0, x1, y0, u1, v0, x0, y1, u0, v1, x1, y1, u1, v1 };
	memcpy(v, d, sizeof(d));
	gx_set4(scale, SC);
	gx_draw(SCE_GXM_PRIMITIVE_TRIANGLES, v, s_quad_idx, 6);
}
static void fill(float x0, float y0, float x1, float y1, float r, float g, float b, float a)
{
	float *v = (float *)gx_temp(8 * sizeof(float));
	if (!v) return;
	const float d[8] = { x0, y0, x1, y0, x0, y1, x1, y1 };
	memcpy(v, d, sizeof(d));
	gx_use(s_fill);
	gx_set4(u_fill_scale, SC);
	const float c[4] = { r, g, b, a };
	gx_set4(u_fill_color, c);
	gx_draw(SCE_GXM_PRIMITIVE_TRIANGLES, v, s_quad_idx, 6);
}
// text at (x, y), size = pixel scale (1 = 8x16)
static void text(float x, float y, float size, const char *s, float r, float g, float b, float a)
{
	const float c[4] = { r, g, b, a };
	for (; *s; s++, x += FONT_W * size) {
		int ch = (unsigned char)*s;
		if (ch < 32 || ch > 126) ch = '?';
		if (ch == ' ') continue;
		gx_use(s_txt);
		gx_set4(u_txt_color, c);
		gx_set_tex(u_txt_tex, s_font);
		const float u0 = (float)((ch - 32) * FONT_W) / (FONT_W * 96), u1 = (float)((ch - 31) * FONT_W) / (FONT_W * 96);
		quad(u_txt_scale, x, y, x + FONT_W * size, y + FONT_H * size, u0, 0, u1, 1);
	}
}

// 16:9 (default; ux0:data/ps1v/4_3 turns it off): the core squeezes the 3D world's X to 3/4 (GTE hack), the frame fills
// the screen. 4:3: full height (725x544), centred
static char s_osd_fps[8];
static int s_splits, s_scn;
static unsigned long long t_core, t_disp, t_audio, t_end, t_swap, t_vend, t_core_h; // (t_core_h: core time in the current half second)
unsigned gx_gpu_wait_us(void);
extern unsigned long long gxr_t_cmd, gxr_t_flush;

static int s_show_fps, s_no60;
extern int ps1v_widescreen;
static int s_wide;
static const char *s_psxclock; // emulated CPU clock (%), set by a 60 fps patch that needs it
static bool s_opt_update; // 16:9 picture (ps1v_widescreen = the GTE stretch; off when the game has its own widescreen patch)
#include "gpu_gxm.h"
// The viewer on the PC (vita_pc) touches ux0:data/vita_pc/vsr every 2 s while its window is open. Then the picture goes out
// 1:1 as the GPU drew it (made smaller only if it does not fit), and row 0 carries where it is and its shape: the viewer cuts it
// out for its super resolution, which then enlarges the real picture instead of the squares of a stretched one
static int s_vsr_w, s_vsr_h, s_vsr_fix; // (the PS1 picture's size, in PS1 pixels: the level that fits the screen 1:1)
static int vsr_on(void)
{
	static int on;
	static uint64_t last_check, last_change;
	static SceDateTime seen;
	const uint64_t now = sceKernelGetProcessTimeWide();
	if (now - last_check < 1000000u) return on;
	last_check = now;
	SceIoStat st;
	if (sceIoGetstat("ux0:data/vita_pc/vsr", &st) < 0) return on = 0;
	if (memcmp(&st.st_mtime, &seen, sizeof(seen))) {
		const int first = !seen.year;
		seen = st.st_mtime;
		if (!first) last_change = now, on = 1;
	}
	if (on && now - last_change > 6000000u) on = 0; // (the viewer closed: back to the full screen)
	return on;
}
// row 0-1: 80 cells of 4 pixels, dark gray = 1: A5 5A, x y w h (11 bits), shape an:ad (6 bits, 0:0 = the picture's own), sum of the bytes
static void vsr_mark(int x, int y, int w, int h, int an, int ad)
{
	uint8_t b[10];
	const uint64_t q = ((uint64_t)x << 53) | ((uint64_t)y << 42) | ((uint64_t)w << 31) | ((uint64_t)h << 20) | ((uint64_t)an << 14) | ((uint64_t)ad << 8);
	b[0] = 0xA5; b[1] = 0x5A; b[9] = 0;
	for (int i = 0; i < 7; i++) b[2 + i] = (uint8_t)(q >> (56 - 8 * i));
	for (int i = 0; i < 9; i++) b[9] += b[i];
	for (int i = 0; i < 80; i++)
		if (b[i / 8] & (0x80 >> (i % 8))) fill(4.0f * i, 0, 4.0f * i + 4, 2, 0.25f, 0.25f, 0.25f, 1); // (dark gray: easy on the OLED)
}
// where the picture goes for the PC: pw x ph pixels, 1:1 if it fits (k = 1), else made smaller to fit
static void vsr_place(float pw, float ph, float *x0, float *y0, float *x1, float *y1)
{
	const float f = pw <= 960 && ph <= 540 ? 1.0f : (960.0f / pw < 540.0f / ph ? 960.0f / pw : 540.0f / ph);
	const int w = (int)(pw * f), h = (int)(ph * f), x = ((960 - w) / 2) & ~1, y = ((544 - h) / 2) & ~1;
	*x0 = (float)x; *y0 = (float)(y < 2 ? 2 : y); *x1 = *x0 + w; *y1 = *y0 + h;
}
static void draw_game(void)
{
	const float bw = s_wide ? 960.0f : 544.0f * 4.0f / 3.0f, bx = (960.0f - bw) / 2.0f;
	const GxTex *vt;
	float sx, sy, w, h, ox, oy, fw, fh;
	if (s_vramp && gxr_display(&vt, &sx, &sy, &w, &h, &ox, &oy, &fw, &fh)) {
		// the PS1 frame (fw x fh, the picture at ox, oy) fills the box; bilinear from the scaled VRAM
		const float kx = bw / fw, ky = 544.0f / fh;
		gx_use(s_vramp);
		gx_set_tex(u_vram_tex, vt);
		if (vsr_on()) { // (the VRAM texture is scaled: vt->w / 1024 of its pixels for each PS1 one across, vt->h / 512 down)
			s_vsr_w = (int)w; s_vsr_h = (int)h;
			float x0, y0, x1, y1;
			GxTex *nt = s_ntex[s_ncur ^ 1]; int nw, nh;
			if (nt && s_img && gxr_native_frame((uint32_t *)nt->data, nt->stride / 4, nt->w - 1, nt->h - 1, &nw, &nh)) {
				// (an uploaded picture, from its own exact pixels, grown smooth (bilinear) to the 3D's size: super resolution
				// works only from about 360 lines, so 1:1 (240) turned it off, and the scaled VRAM had it grown in squares)
				s_ncur ^= 1;
				vsr_place(nw * vt->w / 1024.0f, nh * vt->h / 512.0f, &x0, &y0, &x1, &y1);
				gx_use(s_img);
				gx_set_tex(u_img_tex, nt);
				quad(u_img_scale, x0, y0, x1, y1, 0, 0, (float)nw / nt->w, (float)nh / nt->h);
				vsr_mark((int)x0, (int)y0, (int)(x1 - x0), (int)(y1 - y0), s_wide ? 16 : 4, s_wide ? 9 : 3);
				return;
			}
			vsr_place(w * vt->w / 1024.0f, h * vt->h / 512.0f, &x0, &y0, &x1, &y1);
			quad(u_vram_scale, x0, y0, x1, y1, sx / 1024.0f, sy / 512.0f, (sx + w) / 1024.0f, (sy + h) / 512.0f);
			vsr_mark((int)x0, (int)y0, (int)(x1 - x0), (int)(y1 - y0), s_wide ? 16 : 4, s_wide ? 9 : 3);
			return;
		}
		quad(u_vram_scale, bx + ox * kx, oy * ky, bx + (ox + w) * kx, (oy + h) * ky, sx / 1024.0f, sy / 512.0f, (sx + w) / 1024.0f, (sy + h) / 512.0f);
		return;
	}
	if (!s_have || !s_img) return;
	// software frames = 24-bit videos: always 4:3 with black bars (no stretching the already low resolution videos)
	const GxTex *t = s_tex[s_cur];
	const float vw = 544.0f * 4.0f / 3.0f, vx = (960.0f - vw) / 2.0f;
	gx_use(s_img);
	gx_set_tex(u_img_tex, t);
	if (vsr_on()) {
		float x0, y0, x1, y1;
		const float k = s_fh < 360 ? 2.0f : 1.0f; // (super resolution works only from about 360 lines: grown smooth to twice first)
		vsr_place(s_fw * k, s_fh * k, &x0, &y0, &x1, &y1);
		quad(u_img_scale, x0, y0, x1, y1, 0, 0, (float)s_fw / t->w, (float)s_fh / t->h);
		vsr_mark((int)x0, (int)y0, (int)(x1 - x0), (int)(y1 - y0), 4, 3);
		return;
	}
	quad(u_img_scale, vx, 0, vx + vw, 544, 0, 0, (float)s_fw / t->w, (float)s_fh / t->h);
}

static int s_fixres; // (flag file fixres: the resolution never changes by itself)
static int s_gov_reset; static uint64_t s_gov_calm; // (the automatic quality starts over after the pause menu)
static unsigned long long t_vcb; // (time in video_cb: software frames copied into a texture)
static void video_cb(const void *data, unsigned w, unsigned h, size_t pitch)
{
	const unsigned long long tv0 = sceKernelGetProcessTimeWide();
	if (data && data != RETRO_HW_FRAME_BUFFER_VALID && w && h) {
		s_cur = (s_cur + 1) % NTEX;
		GxTex *t = s_tex[s_cur];
		if (w > (unsigned)t->w) w = t->w;
		if (h > (unsigned)t->h) h = t->h;
		if (s_xrgb) {
			for (unsigned y = 0; y < h; y++)
				memcpy(t->data + y * t->stride, (const uint8_t *)data + y * pitch, w * 4);
		} else {
			for (unsigned y = 0; y < h; y++) {
				const uint16_t *src = (const uint16_t *)((const uint8_t *)data + y * pitch);
				uint32_t *dst = (uint32_t *)(t->data + y * t->stride);
				for (unsigned x = 0; x < w; x++) {
					const uint32_t p = src[x];
					const uint32_t r = (p >> 11) & 31, g = (p >> 5) & 63, b = p & 31;
					dst[x] = ((r << 3 | r >> 2) << 16) | ((g << 2 | g >> 4) << 8) | (b << 3 | b >> 2);
				}
			}
		}
		// the bilinear filter also reads the texel past the last column and row: repeat the frame's edge there, or
		// what an older, larger frame left in the texture shows as a line (the right edge of Tekken 3's movies)
		if (w < (unsigned)t->w)
			for (unsigned y = 0; y < h; y++) {
				uint32_t *row = (uint32_t *)(t->data + y * t->stride);
				row[w] = row[w - 1];
			}
		if (h < (unsigned)t->h)
			memcpy(t->data + h * t->stride, t->data + (h - 1) * t->stride, (w < (unsigned)t->w ? w + 1 : w) * 4);
		s_fw = w; s_fh = h; s_have = 1;
		gxr_sw_frame();
	}
	t_vcb += sceKernelGetProcessTimeWide() - tv0;
}

// ---------------------------------------------------------------- audio
#define RING 16384 // stereo frames
static int16_t s_ring[RING * 2];
static volatile unsigned s_wr, s_rd;
static volatile int s_audio_run;
static int s_rate = 44100;
static int audio_thread(SceSize a, void *b)
{
	(void)a; (void)b;
	const int grain = 512;
	int port = sceAudioOutOpenPort(SCE_AUDIO_OUT_PORT_TYPE_BGM, grain, s_rate, SCE_AUDIO_OUT_MODE_STEREO);
	if (port < 0) { ps1v_log("audio: open port %08x", port); return 0; }
	int vol[2] = { SCE_AUDIO_VOLUME_0DB, SCE_AUDIO_VOLUME_0DB };
	sceAudioOutSetVolume(port, SCE_AUDIO_VOLUME_FLAG_L_CH | SCE_AUDIO_VOLUME_FLAG_R_CH, vol);
	static int16_t buf[512 * 2];
	while (s_audio_run) {
		const unsigned avail = s_wr - s_rd;
		if (avail >= (unsigned)grain) {
			__sync_synchronize();
			for (int i = 0; i < grain; i++) {
				const unsigned k = (s_rd + i) % RING;
				buf[i * 2] = s_ring[k * 2];
				buf[i * 2 + 1] = s_ring[k * 2 + 1];
			}
			s_rd += grain;
		} else
			memset(buf, 0, sizeof(buf));
		sceAudioOutOutput(port, buf);
	}
	sceAudioOutReleasePort(port);
	return 0;
}
static size_t audio_batch(const int16_t *d, size_t frames)
{
	// pacing: the emulator waits while more than ~46 ms of sound is queued (PAL games run at their 50 Hz this way)
	int guard = 0;
	while (s_wr - s_rd > 2048 && guard++ < 100)
		{ const unsigned long long a = sceKernelGetProcessTimeWide(); sceKernelDelayThread(1000); t_audio += sceKernelGetProcessTimeWide() - a; }
	unsigned wr = s_wr;
	for (size_t i = 0; i < frames; i++) {
		if (wr - s_rd >= RING) break;
		const unsigned k = wr % RING;
		s_ring[k * 2] = d[i * 2];
		s_ring[k * 2 + 1] = d[i * 2 + 1];
		wr++;
	}
	__sync_synchronize(); // (the samples first, then their count: the other core reads them)
	s_wr = wr;
	return frames;
}
static void audio_sample(int16_t l, int16_t r)
{
	const int16_t d[2] = { l, r };
	audio_batch(d, 1);
}

// ---------------------------------------------------------------- input
// the pad: a DualShock. Games that know it switch it to analog themselves (or the core's list does); L + R + START switches
// it by hand, like the ANALOG button. In digital mode the left stick also works as the d-pad (games without analog support)
// The second player: controller port 1 where it exists (PS TV), and the buttons sent from the PC as player 2
// (vitacompanion: a handheld Vita has no port 1, so the plugin hands them over directly; weak import, optional).
int vitaCompanionKernelGetPlayer2(void);
static SceCtrlData s_pads[2];
extern int padAnalogMode(unsigned int index);
static unsigned shoulders(unsigned b) // L and R of the plain calls to L1 and R1
{
	return (b & ~(SCE_CTRL_LTRIGGER | SCE_CTRL_RTRIGGER)) | (b & SCE_CTRL_LTRIGGER ? SCE_CTRL_L1 : 0) | (b & SCE_CTRL_RTRIGGER ? SCE_CTRL_R1 : 0);
}
static void input_poll(void)
{
	// the "2" calls tell the console's L and R (L1/R1) from a pad's L2/R2, and have L3 and R3: a pad over Bluetooth or the
	// PC's, through vitacompanion
	if (sceCtrlPeekBufferPositive2(0, &s_pads[0], 1) < 0) {
		sceCtrlPeekBufferPositive(0, &s_pads[0], 1);
		s_pads[0].buttons = shoulders(s_pads[0].buttons);
	}
	if (sceCtrlPeekBufferPositiveExt2(1, &s_pads[1], 1) < 0) {
		memset(&s_pads[1], 0, sizeof(s_pads[1]));
		s_pads[1].lx = s_pads[1].ly = s_pads[1].rx = s_pads[1].ry = 128;
	}
	const int p2 = vitaCompanionKernelGetPlayer2(); // (from the PC, through vitacompanion; an error without it)
	if (p2 > 0) s_pads[1].buttons |= shoulders((unsigned)p2);
	for (int i = 0; i < 2; i++) {
		SceCtrlData *p = &s_pads[i];
		if (padAnalogMode(i)) continue;
		const int dx = (int)p->lx - 128, dy = (int)p->ly - 128, T = 64; // (half way)
		if (dx < -T) p->buttons |= SCE_CTRL_LEFT;
		if (dx > T) p->buttons |= SCE_CTRL_RIGHT;
		if (dy < -T) p->buttons |= SCE_CTRL_UP;
		if (dy > T) p->buttons |= SCE_CTRL_DOWN;
	}
}
static int16_t input_state(unsigned port, unsigned device, unsigned index, unsigned id)
{
	if (port > 1) return 0;
	const SceCtrlData *pad = &s_pads[port];
	const unsigned b = pad->buttons;
	if (device == RETRO_DEVICE_JOYPAD) {
		if (id == RETRO_DEVICE_ID_JOYPAD_MASK) {
			int16_t m = 0;
			for (unsigned i = 0; i < 16; i++)
				if (input_state(port, RETRO_DEVICE_JOYPAD, 0, i)) m |= 1 << i;
			return m;
		}
		switch (id) {
		case RETRO_DEVICE_ID_JOYPAD_B: return !!(b & SCE_CTRL_CROSS);
		case RETRO_DEVICE_ID_JOYPAD_A: return !!(b & SCE_CTRL_CIRCLE);
		case RETRO_DEVICE_ID_JOYPAD_Y: return !!(b & SCE_CTRL_SQUARE);
		case RETRO_DEVICE_ID_JOYPAD_X: return !!(b & SCE_CTRL_TRIANGLE);
		case RETRO_DEVICE_ID_JOYPAD_UP: return !!(b & SCE_CTRL_UP);
		case RETRO_DEVICE_ID_JOYPAD_DOWN: return !!(b & SCE_CTRL_DOWN);
		case RETRO_DEVICE_ID_JOYPAD_LEFT: return !!(b & SCE_CTRL_LEFT);
		case RETRO_DEVICE_ID_JOYPAD_RIGHT: return !!(b & SCE_CTRL_RIGHT);
		case RETRO_DEVICE_ID_JOYPAD_START: return !!(b & SCE_CTRL_START);
		case RETRO_DEVICE_ID_JOYPAD_SELECT: return !!(b & SCE_CTRL_SELECT);
		// L1/R1 on L/R; L2/R2 = a pad's own, or L/R with SELECT held (the Vita has no second pair)
		case RETRO_DEVICE_ID_JOYPAD_L: return (b & SCE_CTRL_L1) && !(b & SCE_CTRL_SELECT);
		case RETRO_DEVICE_ID_JOYPAD_R: return (b & SCE_CTRL_R1) && !(b & SCE_CTRL_SELECT);
		case RETRO_DEVICE_ID_JOYPAD_L2: return (b & SCE_CTRL_LTRIGGER) || ((b & SCE_CTRL_L1) && (b & SCE_CTRL_SELECT));
		case RETRO_DEVICE_ID_JOYPAD_R2: return (b & SCE_CTRL_RTRIGGER) || ((b & SCE_CTRL_R1) && (b & SCE_CTRL_SELECT));
		case RETRO_DEVICE_ID_JOYPAD_L3: return !!(b & SCE_CTRL_L3);
		case RETRO_DEVICE_ID_JOYPAD_R3: return !!(b & SCE_CTRL_R3);
		}
		return 0;
	}
	if (device == RETRO_DEVICE_ANALOG) {
		const int v = (index == RETRO_DEVICE_INDEX_ANALOG_LEFT)
			? (id == RETRO_DEVICE_ID_ANALOG_X ? pad->lx : pad->ly)
			: (id == RETRO_DEVICE_ID_ANALOG_X ? pad->rx : pad->ry);
		const int c = (v - 128) * 256;
		return (int16_t)(c > 32767 ? 32767 : c < -32768 ? -32768 : c);
	}
	return 0;
}

// ---------------------------------------------------------------- core environment
static const struct { const char *k, *v; } s_opt[] = {
	{ "pcsx_rearmed_drc", "enabled" },
	{ "pcsx_rearmed_spu_thread", "enabled" },          // the sound chip on another core
	{ "pcsx_rearmed_gpu_thread_rendering", "disabled" }, // the renderer is on the Vita's GPU (gpu_gxm.c), main thread only
	{ "pcsx_rearmed_rgb32_output", "enabled" },
	{ "pcsx_rearmed_frameskip_type", "disabled" },
	{ "pcsx_rearmed_dithering", "disabled" },
	{ "pcsx_rearmed_show_bios_bootlogo", "disabled" },
	{ "pcsx_rearmed_spu_interpolation", "simple" },
	{ "pcsx_rearmed_memcard1", "libretro" }, // (missing until 12/12: card 1 was empty, no game could save)
	{ "pcsx_rearmed_memcard2", "disabled" },
	{ "pcsx_rearmed_analog_combo", "l1+r1+start" }, // (the DualShock's ANALOG button)
	{ NULL, NULL }
};
static struct retro_disk_control_ext_callback s_disk; // (games on several discs)
static bool environment(unsigned cmd, void *data)
{
	switch (cmd) {
	case RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY: *(const char **)data = BIOS; return true;
	case RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY: *(const char **)data = SAVES; return true;
	case RETRO_ENVIRONMENT_SET_PIXEL_FORMAT: {
		const enum retro_pixel_format f = *(const enum retro_pixel_format *)data;
		if (f == RETRO_PIXEL_FORMAT_XRGB8888) { s_xrgb = 1; return true; }
		if (f == RETRO_PIXEL_FORMAT_RGB565) { s_xrgb = 0; return true; }
		return false;
	}
	case RETRO_ENVIRONMENT_GET_VARIABLE: {
		struct retro_variable *v = (struct retro_variable *)data;
		v->value = NULL;
		// test flags: ux0:data/ps1v/noenh = native resolution
		if (!strcmp(v->key, "pcsx_rearmed_drc") && file_exists(DATA "/nodrc")) { v->value = "disabled"; return true; }
		if (!strcmp(v->key, "pcsx_rearmed_spu_thread") && file_exists(DATA "/nothr")) { v->value = "disabled"; return true; }
		if (!strcmp(v->key, "pcsx_rearmed_psxclock") && s_psxclock) { v->value = s_psxclock; return true; }
		for (int i = 0; s_opt[i].k; i++)
			if (!strcmp(v->key, s_opt[i].k)) { v->value = s_opt[i].v; return true; }
		return false;
	}
	case RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE: *(bool *)data = s_opt_update; s_opt_update = false; return true;
	case RETRO_ENVIRONMENT_GET_LOG_INTERFACE: ((struct retro_log_callback *)data)->log = core_log; return true;
	case RETRO_ENVIRONMENT_GET_CAN_DUPE: *(bool *)data = true; return true;
	case RETRO_ENVIRONMENT_GET_DISK_CONTROL_INTERFACE_VERSION: *(unsigned *)data = 1; return true;
	case RETRO_ENVIRONMENT_SET_DISK_CONTROL_EXT_INTERFACE: s_disk = *(const struct retro_disk_control_ext_callback *)data; return true;
	case RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION: *(unsigned *)data = 0; return true;
	case RETRO_ENVIRONMENT_SET_VARIABLES: case RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS: case RETRO_ENVIRONMENT_SET_CONTROLLER_INFO:
	case RETRO_ENVIRONMENT_SET_PERFORMANCE_LEVEL: case RETRO_ENVIRONMENT_SET_SUPPORT_ACHIEVEMENTS: case RETRO_ENVIRONMENT_SET_GEOMETRY:
	case RETRO_ENVIRONMENT_SET_SYSTEM_AV_INFO: case RETRO_ENVIRONMENT_SET_MESSAGE:
		return true;
	}
	return false;
}

// ---------------------------------------------------------------- game list
#define MAXG 512
typedef struct { char path[256]; char name[112]; short icon; } Game; // icon: slot in the atlas, -1 none, 0 not looked for yet (slots from 1)
static Game s_games[MAXG];
static int s_ng;
static int is_game(const char *n)
{
	const char *e = strrchr(n, '.');
	if (!e) return 0;
	char x[8] = { 0 };
	for (int i = 0; i < 7 && e[i + 1]; i++) x[i] = tolower((unsigned char)e[i + 1]);
	return !strcmp(x, "cue") || !strcmp(x, "ccd") || !strcmp(x, "chd") || !strcmp(x, "pbp") || !strcmp(x, "m3u") || !strcmp(x, "iso");
}
static const char *base_name(const char *p, char *out, int n);
// an Adrenaline game (PSP/GAME/<ID>/EBOOT.PBP): its title from the PARAM.SFO inside the PBP
static int pbp_sfo(const char *path, const char *key, char *out, int n)
{
	FILE *f = fopen(path, "rb");
	if (!f) return 0;
	uint32_t h[10], sh[5];
	int ok = 0;
	if (fread(h, 4, 10, f) == 10 && h[0] == 0x50425000 && !fseek(f, h[2], SEEK_SET) && fread(sh, 4, 5, f) == 5 && sh[0] == 0x46535000) {
		for (uint32_t i = 0; i < sh[4] && i < 64 && !ok; i++) {
			uint16_t ko; uint32_t e[3];
			fseek(f, h[2] + 20 + i * 16, SEEK_SET);
			if (fread(&ko, 2, 1, f) != 1) break;
			fseek(f, 2, SEEK_CUR);
			if (fread(e, 4, 3, f) != 3) break;
			char k[16] = { 0 };
			fseek(f, h[2] + sh[2] + ko, SEEK_SET);
			if (fread(k, 1, 15, f) < 6 || strcmp(k, key)) continue;
			const int len = e[0] < (uint32_t)n ? (int)e[0] : n - 1;
			fseek(f, h[2] + sh[3] + e[2], SEEK_SET);
			ok = fread(out, 1, len, f) == (size_t)len;
			out[len] = 0;
			for (char *c = out; *c; c++) if (*c == '\n' || *c == '\r') *c = ' ';
		}
	}
	fclose(f);
	return ok && out[0];
}
// ---------------------------------------------------------------- game icons
// one 1024x1536 atlas of 96x96 icons (up to 159): DATA/previews/<folder or file name>.png, else ICON0.PNG of an Adrenaline EBOOT.PBP, or <game name>.png next to the game file
#include <png.h>
static int is_eboot(const char *p);
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define ICON 96 // (the covers are larger, the PS1 icons are 80x80)
#define ATLAS 1024
#define ATLAS_H 1536
#define ICON_PER_ROW (ATLAS / ICON)
#define ICON_ROWS (ATLAS_H / ICON)
static GxTex *s_icons;
static int s_nicons;
static int load_icon(Game *g)
{
	if (!s_icons) {
		s_icons = gx_tex(ATLAS, ATLAS_H, GX_RGBA8, 1, 0);
		if (!s_icons) return -1;
	}
	if (s_nicons + 1 >= ICON_PER_ROW * ICON_ROWS) return -1;
	uint8_t *buf = NULL;
	long len = 0;
	FILE *f;
	{ // a picture in DATA/previews comes first: <folder>.png for an EBOOT.PBP, else <file name without extension>.png
		char p[300], key[256];
		snprintf(key, sizeof(key), "%s", g->path);
		char *e = strrchr(key, '/');
		if (is_eboot(g->path) && e) { *e = 0; e = strrchr(key, '/'); }
		char *dot = strrchr(key, '.');
		if (!is_eboot(g->path) && dot && (!e || dot > e)) *dot = 0;
		snprintf(p, sizeof(p), DATA "/previews/%s.png", e ? e + 1 : key);
		f = fopen(p, "rb");
		if (f) {
			fseek(f, 0, SEEK_END);
			len = ftell(f);
			fseek(f, 0, SEEK_SET);
			if (len > 0 && len < 4 * 1024 * 1024) {
				buf = (uint8_t *)malloc(len);
				if (buf && fread(buf, 1, len, f) != (size_t)len) { free(buf); buf = NULL; }
			}
			fclose(f);
		}
	}
	if (buf) {
		// (found)
	} else if (is_eboot(g->path)) {
		uint32_t h[10];
		f = fopen(g->path, "rb");
		if (!f) return -1;
		if (fread(h, 4, 10, f) == 10 && h[0] == 0x50425000 && h[4] > h[3] && h[4] - h[3] < 512 * 1024) {
			len = (long)(h[4] - h[3]);
			buf = (uint8_t *)malloc(len);
			if (buf && (fseek(f, h[3], SEEK_SET) || fread(buf, 1, len, f) != (size_t)len)) { free(buf); buf = NULL; }
		}
		fclose(f);
	} else {
		char p[300];
		snprintf(p, sizeof(p), "%s", g->path);
		char *dot = strrchr(p, '.');
		if (dot) strcpy(dot, ".png");
		f = fopen(p, "rb");
		if (!f) return -1;
		fseek(f, 0, SEEK_END);
		len = ftell(f);
		fseek(f, 0, SEEK_SET);
		if (len > 0 && len < 4 * 1024 * 1024) {
			buf = (uint8_t *)malloc(len);
			if (buf && fread(buf, 1, len, f) != (size_t)len) { free(buf); buf = NULL; }
		}
		fclose(f);
	}
	if (!buf) return -1;
	png_image im;
	memset(&im, 0, sizeof(im));
	im.version = PNG_IMAGE_VERSION;
	int slot = -1;
	if (png_image_begin_read_from_memory(&im, buf, len)) {
		im.format = PNG_FORMAT_BGRA; // (the image program swaps to RGB)
		uint8_t *px = (uint8_t *)malloc(PNG_IMAGE_SIZE(im));
		if (px && png_image_finish_read(&im, NULL, px, 0, NULL)) {
			slot = ++s_nicons;
			const int ox = (slot % ICON_PER_ROW) * ICON, oy = (slot / ICON_PER_ROW) * ICON;
			// fitted into the square (aspect kept), box-averaged; transparent parts become the list's background
			const int W = (int)im.width, H = (int)im.height, M = W > H ? W : H;
			for (int y = 0; y < ICON; y++)
				for (int x = 0; x < ICON; x++) {
					const int sx0 = x * M / ICON - (M - W) / 2, sx1 = MAX((x + 1) * M / ICON - (M - W) / 2, sx0 + 1);
					const int sy0 = y * M / ICON - (M - H) / 2, sy1 = MAX((y + 1) * M / ICON - (M - H) / 2, sy0 + 1); // (at least one pixel: small icons are enlarged)
					unsigned a[4] = { 0, 0, 0, 0 }, n = 0;
					for (int yy = sy0; yy < sy1; yy++)
						for (int xx = sx0; xx < sx1; xx++) {
							n++;
							if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
							const uint8_t *q = px + (yy * W + xx) * 4;
							for (int k = 0; k < 3; k++) a[k] += q[k] * q[3] / 255 + (255 - q[3]) * (k == 0 ? 31 : k == 1 ? 18 : 15) / 255;
						}
					uint8_t *d = s_icons->data + (oy + y) * s_icons->stride + (ox + x) * 4;
					for (int k = 0; k < 3; k++) d[k] = (uint8_t)(n ? a[k] / n : 0);
					d[3] = 255;
				}
		}
		free(px);
		png_image_free(&im);
	}
	free(buf);
	return slot;
}

static int is_eboot(const char *p)
{
	const char *s = strrchr(p, '/');
	return s && !strcasecmp(s + 1, "EBOOT.PBP");
}
static void scan(const char *dir, int depth)
{
	SceUID d = sceIoDopen(dir);
	if (d < 0) return;
	SceIoDirent e;
	while (sceIoDread(d, &e) > 0 && s_ng < MAXG) {
		char p[256];
		snprintf(p, sizeof(p), "%s/%s", dir, e.d_name);
		if (SCE_S_ISDIR(e.d_stat.st_mode)) { if (depth < 2) scan(p, depth + 1); }
		else if (is_game(e.d_name)) {
			Game *g = &s_games[s_ng++];
			strcpy(g->path, p);
			char t[96];
			if (is_eboot(p)) {
				char c[8];
				if (!pbp_sfo(p, "CATEGORY", c, sizeof(c)) || strcmp(c, "ME")) { // (ME = a PS1 game; the rest is PSP)
					s_ng--;
					continue;
				}
				int ok = pbp_sfo(p, "TITLE", t, sizeof(t));
				for (const unsigned char *q = (const unsigned char *)t; ok && *q; q++)
					if (*q >= 0x80) ok = 0; // (Japanese titles: the font has no such letters, the game's code instead)
				snprintf(g->name, sizeof(g->name), "%s  (Adrenaline)", ok ? t : dir);
			}
			else
				base_name(p, g->name, sizeof(g->name));
		}
	}
	sceIoDclose(d);
}
static int cmp_name(const void *a, const void *b)
{
	return strcasecmp(((const Game *)a)->name, ((const Game *)b)->name);
}
static const char *base_name(const char *p, char *out, int n)
{
	const char *s = strrchr(p, '/');
	snprintf(out, n, "%s", s ? s + 1 : p);
	char *e = strrchr(out, '.');
	if (e) *e = 0;
	return out;
}

static unsigned pressed(unsigned *old)
{
	SceCtrlData c;
	sceCtrlPeekBufferPositive(0, &c, 1);
	const unsigned p = c.buttons & ~*old;
	*old = c.buttons;
	return p;
}

static int pause_menu(int in_game);
static char s_game_title[112]; // (shown in the pause menu)
// a game's name for the grid: without "(Adrenaline)" and the [..] tags, on two lines of 16 letters at most
static void grid_name(const char *name, char *l1, char *l2)
{
	char t[112];
	int n = 0;
	for (const char *c = name; *c && n < 110; c++) {
		if (*c == '[') { while (*c && *c != ']') c++; if (!*c) break; continue; }
		if (!strncmp(c, "(Adrenaline)", 12)) break;
		t[n++] = *c;
	}
	while (n && t[n - 1] == ' ') n--;
	t[n] = 0;
	const int W = 16;
	int cut = n <= W ? n : W;
	if (n > W) { for (int i = W; i > 4; i--) if (t[i] == ' ') { cut = i; break; } }
	snprintf(l1, 20, "%.*s", cut, t);
	const char *r = t + cut;
	while (*r == ' ') r++;
	if ((int)strlen(r) > W) snprintf(l2, 20, "%.*s..", W - 2, r);
	else snprintf(l2, 20, "%s", r);
}

// the game list: a grid of icons with the names under them
static int menu(void)
{
	static int sel = 0;
	unsigned old = ~0u;
	int top = 0, rep = 0;
	enum { COLS = 6, ROWS = 3, CW = 154, CH = 151, GX = 18, GY = 36 };
	const float TS = 1.15f; // names and help lines
	for (;;) {
		SceCtrlData c;
		sceCtrlPeekBufferPositive(0, &c, 1);
		const unsigned p = c.buttons & ~old;
		old = c.buttons;
		const unsigned dirs = SCE_CTRL_UP | SCE_CTRL_DOWN | SCE_CTRL_LEFT | SCE_CTRL_RIGHT;
		if (c.buttons & dirs) rep++; else rep = 0;
		const unsigned held = (rep > 20 && rep % 4 == 0) ? c.buttons : 0;
		const unsigned k = p | held;
		if (k & SCE_CTRL_RIGHT) sel++;
		if (k & SCE_CTRL_LEFT) sel--;
		if (k & SCE_CTRL_DOWN) sel += COLS;
		if (k & SCE_CTRL_UP) sel -= COLS;
		if (p & SCE_CTRL_RTRIGGER) sel += COLS * ROWS;
		if (p & SCE_CTRL_LTRIGGER) sel -= COLS * ROWS;
		if (sel >= s_ng) sel = s_ng - 1;
		if (sel < 0) sel = 0;
		if ((p & SCE_CTRL_CROSS) && s_ng) return sel;
		if (p & SCE_CTRL_START) { // the settings (the same as in the pause menu)
			if (pause_menu(0) == 2) sceKernelExitProcess(0);
			old = ~0u;
			continue;
		}
		const int row = sel / COLS;
		if (row < top) top = row;
		if (row >= top + ROWS) top = row - ROWS + 1;
		gx_frame_begin();
		gx_begin(NULL);
		fill(0, 0, 960, 544, 0.06f, 0.07f, 0.12f, 1);
		text(24, 10, 1.5f, "PS1 Vita", 0.6f, 0.8f, 1, 1);
		if (!s_ng)
			text(24, 60, 1, "No games in " GAMES " (cue, ccd, chd, pbp, m3u)", 1, 1, 1, 1);
		for (int i = top * COLS; i < s_ng && i < (top + ROWS) * COLS; i++) {
			const int cx = GX + (i % COLS) * CW, cy = GY + (i / COLS - top) * CH;
			Game *g = &s_games[i];
			if (i == sel) fill(cx + 2, cy, cx + CW - 2, cy + CH - 6, 0.2f, 0.35f, 0.6f, 1);
			const float ix = cx + (CW - ICON) / 2.0f, iy = cy + 5;
			if (!g->icon) g->icon = (short)load_icon(g); // (only the games shown, once)
			if (g->icon > 0 && s_icons) {
				const float u = (float)((g->icon % ICON_PER_ROW) * ICON) / ATLAS, v = (float)((g->icon / ICON_PER_ROW) * ICON) / ATLAS_H;
				gx_use(s_img);
				gx_set_tex(u_img_tex, s_icons);
				quad(u_img_scale, ix, iy, ix + ICON, iy + ICON, u, v, u + (float)ICON / ATLAS, v + (float)ICON / ATLAS_H);
			} else { // no icon: a plain tile
				fill(ix, iy, ix + ICON, iy + ICON, 0.16f, 0.18f, 0.26f, 1);
				text(ix + (ICON - 3 * FONT_W * 1.5f) / 2, iy + ICON / 2 - 12, 1.5f, "PS1", 0.5f, 0.55f, 0.7f, 1);
			}
			char l1[20], l2[20];
			grid_name(g->name, l1, l2);
			text(cx + (CW - strlen(l1) * FONT_W * TS) / 2, iy + ICON + 4, TS, l1, 1, 1, 1, 1);
			text(cx + (CW - strlen(l2) * FONT_W * TS) / 2, iy + ICON + 22, TS, l2, 1, 1, 1, 1);
		}
		if (s_ng) {
			char h[140];
			snprintf(h, sizeof(h), "%.96s", s_games[sel].name);
			text(24, 493, TS, h, 0.85f, 0.9f, 1, 1);
		}
		text(24, 517, TS, "X start game   START settings   L/R page   in game: tap the screen for the pause menu", 0.6f, 0.65f, 0.75f, 1);
		gx_end();
		gx_swap();
	}
}

// ---------------------------------------------------------------- games on several discs
// An m3u and a PBP with several discs inside tell the core themselves. Discs kept as separate files ("... (Disc 2).cue") or
// folders (EBOOT.PBP with the same title) are found here and given to the core as an m3u, always in the same order: a
// saved state remembers the disc by its place in it
#define DISCS DATA "/discs.m3u"
static int s_disc_want = -1; // chosen in the pause menu, changed when the game goes on
static const char *disc_digit(const char *path) // the number in "(Disc 1)", "(Disk 1", "[CD1]"..., in the file's name
{
	const char *s = strrchr(path, '/');
	static const char *const w[] = { "disc", "disk", "cd" };
	for (s = s ? s + 1 : path; *s; s++)
		if (*s == '(' || *s == '[')
			for (int i = 0; i < 3; i++)
				if (!strncasecmp(s + 1, w[i], strlen(w[i]))) {
					const char *d = s + 1 + strlen(w[i]);
					while (*d == ' ' || *d == '_') d++;
					if (*d >= '1' && *d <= '8' && !isdigit((unsigned char)d[1])) return d;
				}
	return NULL;
}
static int same_game(const Game *a, const Game *b)
{
	const char *x = strrchr(a->path, '.'), *y = strrchr(b->path, '.');
	if (!x || !y || strcasecmp(x, y)) return 0;
	if (is_eboot(a->path)) { // (the same title; without one the name is the folder: never the same)
		return is_eboot(b->path) && !strcmp(a->name, b->name);
	}
	const char *i = disc_digit(a->path), *j = disc_digit(b->path);
	if (!i || !j) return 0;
	const char *na = strrchr(a->path, '/') + 1, *nb = strrchr(b->path, '/') + 1; // (the file's name: each disc may have its folder)
	if (i - na != j - nb || strncasecmp(na, nb, i - na)) return 0;
	if (a != b && *i == *j) return 0; // (the same disc twice)
	return !strncmp(i + 1, j + 1, strcspn(i + 1, ")]")); // (after the bracket: a disc's own title may follow)
}
static int cmp_path(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }
static char s_first_disc[256]; // (its memory card serves all of them)
static int discs_find(const char *game) // how many; more than one: written to DISCS
{
	const Game *me = NULL;
	const char *d[8];
	int n = 0;
	for (int i = 0; i < s_ng && !me; i++) if (!strcmp(s_games[i].path, game)) me = &s_games[i];
	for (int i = 0; me && i < s_ng && n < 8; i++) if (&s_games[i] == me || same_game(me, &s_games[i])) d[n++] = s_games[i].path;
	if (n < 2) return n;
	qsort(d, n, sizeof(d[0]), cmp_path);
	FILE *f = fopen(DISCS, "w");
	if (!f) return 1;
	for (int i = 0; i < n; i++) {
		fprintf(f, "%s\n", d[i]);
		ps1v_log("disc %d: %s", i + 1, d[i]);
		if (!strcmp(d[i], game) && s_disk.set_initial_image) s_disk.set_initial_image(i, game);
	}
	fclose(f);
	snprintf(s_first_disc, sizeof(s_first_disc), "%s", d[0]);
	return n;
}
static int disc_count(void) { return s_disk.get_num_images ? (int)s_disk.get_num_images() : 0; }
static void disc_change(void) // the lid opened, the disc changed, the lid closed (the core keeps it open two seconds)
{
	if (s_disc_want < 0 || s_disc_want == (int)s_disk.get_image_index()) return;
	s_disk.set_eject_state(true);
	const int ok = s_disk.set_image_index(s_disc_want);
	s_disk.set_eject_state(false);
	ps1v_log("disc %d: %s", s_disc_want + 1, ok ? "in" : "FAILED");
}

// ---------------------------------------------------------------- memory card
static char s_srm[300];
static int s_exit_to; // 1 = game list, 2 = close
static uint32_t s_srm_sum;
static uint32_t sum(const uint8_t *p, size_t n)
{
	uint32_t h = 2166136261u;
	const uint32_t *w = (const uint32_t *)p; // (whole words: it runs every second)
	for (size_t i = 0; i < n / 4; i++) h = (h ^ w[i]) * 16777619u, h ^= h >> 15;
	return h;
}
static void srm_load(void)
{
	uint8_t *m = retro_get_memory_data(RETRO_MEMORY_SAVE_RAM);
	const size_t n = retro_get_memory_size(RETRO_MEMORY_SAVE_RAM);
	if (!m || !n) return;
	FILE *f = fopen(s_srm, "rb");
	if (!f) { // (switched off between the two steps of srm_save: the new card is whole, under the other name)
		char tmp[310];
		snprintf(tmp, sizeof(tmp), "%s.tmp", s_srm);
		SceIoStat st;
		if (sceIoGetstat(tmp, &st) >= 0 && st.st_size == (SceOff)n) { sceIoRename(tmp, s_srm); f = fopen(s_srm, "rb"); }
	}
	if (f) { fread(m, 1, n, f); fclose(f); }
	s_srm_sum = sum(m, n);
}
static void srm_save(int force)
{
	uint8_t *m = retro_get_memory_data(RETRO_MEMORY_SAVE_RAM);
	const size_t n = retro_get_memory_size(RETRO_MEMORY_SAVE_RAM);
	if (!m || !n) return;
	const uint32_t h = sum(m, n);
	static uint32_t before;
	const int still = h == before; // (a game writes its card over many frames: once it has finished)
	before = h;
	if (h == s_srm_sum || (!force && !still)) return;
	char tmp[310];
	snprintf(tmp, sizeof(tmp), "%s.tmp", s_srm);
	FILE *f = fopen(tmp, "wb");
	if (!f) return;
	int ok = fwrite(m, 1, n, f) == n;
	ok &= !fclose(f);
	if (ok) { sceIoRemove(s_srm); sceIoRename(tmp, s_srm); s_srm_sum = h; }
}

// ---------------------------------------------------------------- main
// The core's frame with d8-d15 saved around it: they are callee-saved by the ARM ABI, but the core's native code (dynarec /
// NEON GTE) does not keep them, and the compiler holds our floats there across the call (the screen quad came out broken:
// half the picture black along the diagonal)
__attribute__((naked, noinline)) static void run_core(void)
{
	__asm__ volatile("push {r4, lr}\n vpush {d8-d15}\n bl retro_run\n vpop {d8-d15}\n pop {r4, pc}\n");
}
// per-game patches: ux0:data/ps1v/patch/<serial>.cht (GameShark codes from DuckStation's chtdb, sections [widescreen] and [60fps]).
// widescreen: the game draws 16:9 itself (also what it used to cut at the sides), the GTE stretch goes off.
// 60fps: games made for 30 run at 60 (ux0:data/ps1v/no60 = off); "Overclock = 1" = faster emulated CPU, as the code needs
extern char CdromId[10];
// a 60 fps patch that breaks the game (Parasite Eve 2: the menu went to 8 fps, the emulated frame took 120 ms) is
// taken back by itself (switched off, the cheat engine writes the old values back) and the game remembered
static int s_p60_idx = -1; // the cheat slot of the 60 fps codes
static char s_p60_mark[96];
static const char *s_p60_codes;
static void p60_off(void)
{
	if (s_p60_idx < 0)
		return;
	retro_cheat_set(s_p60_idx, false, s_p60_codes); // (same codes, switched off)
	FILE *f = fopen(s_p60_mark, "w");
	if (f) fclose(f);
	ps1v_log("patch: the 60 fps codes slowed the game down: taken back");
	s_p60_idx = -1;
}
static void load_patch(void)
{
	char serial[16], path[96];
	if (strlen(CdromId) < 9)
		return;
	snprintf(serial, sizeof(serial), "%.4s-%.5s", CdromId, CdromId + 4);
	snprintf(path, sizeof(path), DATA "/patch/%s.cht", serial);
	FILE *f = fopen(path, "r");
	if (!f) {
		ps1v_log("patch: none for %s", serial);
		return;
	}
	static char codes[2][4096];
	int n[2] = { 0, 0 }, sec = -1, gte_off = 1, oc = 0;
	codes[0][0] = codes[1][0] = 0;
	char line[160];
	while (fgets(line, sizeof(line), f)) {
		unsigned a, v;
		if (!strncmp(line, "[widescreen]", 12)) { sec = 0; continue; }
		if (!strncmp(line, "[60fps]", 7)) { sec = 1; continue; }
		if (line[0] == '[') { sec = -1; continue; } // (any other section: switched off, e.g. [60fps-off])
		if (sec < 0)
			continue;
		if (sec == 0 && !strncmp(line, "DisableWidescreenRendering", 26) && strstr(line, "False"))
			gte_off = 0;
		if (sec == 1 && !strncmp(line, "Overclock", 9))
			oc = 1;
		if (sscanf(line, "%8x %8x", &a, &v) == 2 && strlen(codes[sec]) + 24 < sizeof(codes[sec])) {
			line[strcspn(line, "\r\n;")] = 0;
			if (n[sec]++) strcat(codes[sec], "+");
			strcat(codes[sec], line);
		}
	}
	fclose(f);
	int idx = 0;
	if (s_wide && n[0]) {
		retro_cheat_set(idx++, true, codes[0]);
		if (gte_off)
			ps1v_widescreen = 0;
	}
	snprintf(s_p60_mark, sizeof(s_p60_mark), DATA "/patch/%s.no60", serial);
	const int want60 = n[1] && !file_exists(DATA "/no60") && !file_exists(s_p60_mark);
	if (want60) {
		s_p60_idx = idx;
		s_p60_codes = codes[1];
		retro_cheat_set(idx++, true, codes[1]);

		if (oc) {
			s_psxclock = "100";
			s_opt_update = true;
		}
	}
	ps1v_log("patch: %s, widescreen %d codes (GTE stretch %s), 60fps %d codes%s", serial, s_wide ? n[0] : 0,
		ps1v_widescreen ? "on" : "off", want60 ? n[1] : 0, want60 && oc ? " + overclock" : "");
}

// ---------------------------------------------------------------- pause menu (touch the front screen during the game)
static int s_bil_user = -1; // smoothing as the user wants it (the automatic quality may turn it off for a while)
static void flag_file(const char *name, int on) // a setting remembered as an empty file
{
	char p[96];
	snprintf(p, sizeof(p), DATA "/%s", name);
	if (on) {
		FILE *f = fopen(p, "w");
		if (f) fclose(f);
	} else
		sceIoRemove(p);
}
static const char *k_res_name[GXR_LEVELS] = { "2x (Vita native)", "1.5x", "1.25x", "1x (original)" };
// returns 1 to quit the game
// savestate: one per game, next to the memory card (SAVES/<game>.state)
static void state_path(char *out, int n)
{
	snprintf(out, n, "%s", s_srm);
	char *dot = strrchr(out, '.');
	if (dot) snprintf(dot, n - (dot - out), ".state");
}

static int state_save(void)
{
	char path[320];
	state_path(path, sizeof(path));
	gxr_sync_all();
	const size_t sz = retro_serialize_size();
	void *buf = sz ? malloc(sz) : NULL;
	int ok = buf && retro_serialize(buf, sz);
	if (ok) {
		char tmp[330];
		snprintf(tmp, sizeof(tmp), "%s.tmp", path); // (the old one stays until the new one is whole)
		FILE *f = fopen(tmp, "wb");
		ok = f && fwrite(buf, 1, sz, f) == sz;
		if (f) ok &= !fclose(f);
		if (ok) { sceIoRemove(path); ok = sceIoRename(tmp, path) >= 0; } else sceIoRemove(tmp);
	}
	free(buf);
	ps1v_log("state save %s: %s (%u bytes)", path, ok ? "ok" : "FAILED", (unsigned)sz);
	return ok;
}

void renderer_update_caches(int x, int y, int w, int h, int state_changed);
static int state_load(void)
{
	char path[320];
	state_path(path, sizeof(path));
	FILE *f = fopen(path, "rb");
	if (!f)
		return 0;
	fseek(f, 0, SEEK_END);
	const long sz = ftell(f);
	fseek(f, 0, SEEK_SET);
	void *buf = sz > 0 ? malloc(sz) : NULL;
	int ok = buf && fread(buf, 1, sz, f) == (size_t)sz;
	fclose(f);
	if (ok) {
		gxr_state_loaded();
		ok = retro_unserialize(buf, sz);
		gxr_state_loaded();
		gxr_state_reload(); // (the core copies the saved VRAM in after the GPU plugin's own reload)
	}
	free(buf);
	ps1v_log("state load %s: %s", path, ok ? "ok" : "FAILED");
	return ok;
}

// 0 = resume, 1 = back to the game list, 2 = close the app
// in_game 0: the settings from the game list (no states, no game to stop)
// The look of Flycast's pause screen: the game dimmed behind a dark full-screen window, big buttons in a grid of three,
// then the settings as rows (name left, value in a box right). Arrows move, X presses / changes, left/right change values
static int pause_menu(int in_game)
{
	enum { M_RESUME, M_SAVE, M_LOAD, M_LIST, M_QUIT, M_DISC, M_FPS, M_60, M_WIDE, M_BIL, M_RES, M_N };
	enum { NB = M_QUIT + 1 }; // (the first NB items are buttons)
	int vis[M_N], nv = 0, nbv = 0;
	for (int i = 0; i < M_N; i++)
		if (i == M_DISC ? in_game && disc_count() > 1 : in_game || (i != M_SAVE && i != M_LOAD && i != M_LIST)) {
			vis[nv++] = i;
			if (i < NB) nbv++;
		}
	char msg[64] = "";
	s_disc_want = vis[nbv] == M_DISC ? (int)s_disk.get_image_index() : -1;
	int sel = 0, wide_next = !file_exists(DATA "/4_3"), no60 = s_no60;
	unsigned old = ~0u;
	int was_touch = 1; // (the finger that opened the menu is still down)
	const float TS = 1.15f; // text size (8 x 16 at 1)
	const int nrows_b = (nbv + 2) / 3;
	for (;;) {
		SceCtrlData c;
		sceCtrlPeekBufferPositive(0, &c, 1);
		const unsigned p = c.buttons & ~old;
		old = c.buttons;
		SceTouchData td;
		sceTouchPeek(SCE_TOUCH_PORT_FRONT, &td, 1);
		const int touch = td.reportNum > 0, tap = touch && !was_touch;
		was_touch = touch;
		const int on_btn = sel < nbv;
		if (p & SCE_CTRL_DOWN) {
			if (on_btn && sel + 3 < nbv) sel += 3;
			else if (on_btn) sel = sel / 3 == nrows_b - 1 ? nbv : (sel + 3 < nbv ? sel + 3 : nbv - 1);
			else sel = sel + 1 < nv ? sel + 1 : 0;
		}
		if (p & SCE_CTRL_UP) {
			if (on_btn) sel = sel >= 3 ? sel - 3 : nv - 1;
			else sel = sel == nbv ? (nrows_b - 1) * 3 : sel - 1;
		}
		if (on_btn && (p & SCE_CTRL_LEFT)) sel = sel % 3 ? sel - 1 : sel;
		if (on_btn && (p & SCE_CTRL_RIGHT)) sel = sel % 3 < 2 && sel + 1 < nbv ? sel + 1 : sel;
		const int item = vis[sel];
		if ((p & SCE_CTRL_CIRCLE) || tap || (p & SCE_CTRL_START) || ((p & SCE_CTRL_CROSS) && item == M_RESUME))
			return 0;
		const int dir = on_btn ? 0 : (p & SCE_CTRL_LEFT) ? -1 : (p & (SCE_CTRL_RIGHT | SCE_CTRL_CROSS)) ? 1 : 0;
		if (dir) switch (item) {
		case M_DISC:
			s_disc_want = (s_disc_want + dir + disc_count()) % disc_count();
			break;
		case M_FPS:
			s_show_fps = !s_show_fps;
			if (!s_show_fps) s_osd_fps[0] = 0;
			flag_file("nofps", !s_show_fps);
			break;
		case M_60:
			no60 = !no60;
			s_no60 = no60;
			flag_file("no60", no60);
			break;
		case M_WIDE:
			wide_next = !wide_next;
			flag_file("4_3", !wide_next);
			break;
		case M_BIL:
			s_bil_user = (s_bil_user + (dir > 0 ? 1 : 3)) % 4; // off, bilinear 3D, anisotropic 3D, bilinear everything
			gxr_bilinear = s_bil_user != 0;
			gxr_aniso = s_bil_user == 2;
			gxr_bil_all = s_bil_user == 3;
			flag_file("nobil", s_bil_user == 0);
			flag_file("aniso", s_bil_user == 2);
			flag_file("bilall", s_bil_user == 3);
			break;
		case M_RES: { // best resolution allowed (2x at most)
			int l = gxr_level_max - dir;
			if (l < 0) l = 0;
			if (l > GXR_LEVELS - 1) l = GXR_LEVELS - 1;
			gxr_level_max = l;
			gxr_start_level = l; // (from the game list: the game starts there)
			if (gxr_level != l) gxr_set_level(l);
			FILE *f = fopen(DATA "/lvl", "w");
			if (f) { fprintf(f, "%d", l); fclose(f); }
			break;
		}
		}
		if (on_btn && (p & SCE_CTRL_CROSS)) switch (item) {
		case M_SAVE:
			snprintf(msg, sizeof(msg), state_save() ? "State saved" : "Saving the state FAILED");
			break;
		case M_LOAD:
			if (state_load()) { s_disc_want = -1; return 0; } // (the state's own disc is in now)
			snprintf(msg, sizeof(msg), "No saved state for this game");
			break;
		case M_LIST:
			return 1;
		case M_QUIT:
			return 2;
		}
		gx_frame_begin();
		gx_begin(NULL);
		fill(0, 0, 960, 544, 0, 0, 0, 1);
		if (in_game) draw_game();
		fill(0, 0, 960, 544, 0.06f, 0.06f, 0.06f, 0.8f); // (Flycast: window background, 80 %)
		// title
		text(24, 16, TS * 1.3f, in_game ? (s_game_title[0] ? s_game_title : "Pause") : "Settings", 1, 1, 1, 1);
		fill(24, 50, 936, 51, 0.43f, 0.43f, 0.5f, 0.5f);
		// buttons: 3 a row
		static const char *bname[NB] = { "Resume", "Save state", "Load state", "Game list", "Quit" };
		const float bw = 296, bh = 50, bx0 = 24, by0 = 64, gap = 12;
		for (int i = 0; i < nbv; i++) {
			const float x = bx0 + (i % 3) * (bw + gap), y = by0 + (i / 3) * (bh + gap);
			const int hi = i == sel;
			if (hi) fill(x, y, x + bw, y + bh, 0.26f, 0.59f, 0.98f, 1);
			else fill(x, y, x + bw, y + bh, 0.26f, 0.59f, 0.98f, 0.4f);
			const char *name = vis[i] == M_RESUME && !in_game ? "Back to the game list" : bname[vis[i]];
			text(x + 16, y + (bh - FONT_H * TS) / 2, TS, name, 1, 1, 1, 1);
		}
		// settings
		const float sy0 = by0 + nrows_b * (bh + gap) + 8;
		text(24, sy0, TS, "Settings", 0.6f, 0.8f, 1, 1);
		fill(24, sy0 + 22, 936, sy0 + 23, 0.43f, 0.43f, 0.5f, 0.5f);
		char val[M_N][64];
		static const char *sname[M_N] = { [M_DISC] = "Disc in the console", [M_FPS] = "FPS counter", [M_60] = "60 fps patches (next start)", [M_WIDE] = "Screen (next start)",
			[M_BIL] = "Texture filter", [M_RES] = "Max resolution" };
		snprintf(val[M_DISC], 64, "%d of %d", s_disc_want + 1, disc_count());
		snprintf(val[M_FPS], 64, "%s", s_show_fps ? "On" : "Off");
		snprintf(val[M_60], 64, "%s", no60 ? "Off" : "On");
		snprintf(val[M_WIDE], 64, "%s", wide_next ? "16:9" : "4:3");
		snprintf(val[M_BIL], 64, "%s", s_bil_user == 3 ? "Bilinear, everything" : s_bil_user == 2 ? "Anisotropic, 3D" : s_bil_user ? "Bilinear, 3D" : "Off");
		snprintf(val[M_RES], 64, "%s", k_res_name[gxr_level_max]);
		for (int i = nbv; i < nv; i++) {
			const float y = sy0 + 32 + (i - nbv) * 34.0f;
			const int it = vis[i];
			if (i == sel) fill(24, y - 3, 936, y + 27, 0.26f, 0.59f, 0.98f, 0.31f); // (Flycast: header/selection)
			text(36, y + (24 - FONT_H * TS) / 2, TS, sname[it], 1, 1, 1, 1);
			const float vw = 300; // value box (Flycast: frame background)
			fill(936 - 12 - vw, y - 1, 936 - 12, y + 25, 0.16f, 0.29f, 0.48f, i == sel ? 1.0f : 0.54f);
			const float tw = strlen(val[it]) * FONT_W * TS;
			text(936 - 12 - vw / 2 - tw / 2, y + (24 - FONT_H * TS) / 2, TS, val[it], 1, 1, 1, 1);
			if (i == sel) {
				text(936 - 12 - vw + 8, y + (24 - FONT_H * TS) / 2, TS, "<", 0.6f, 0.8f, 1, 1);
				text(936 - 12 - 8 - FONT_W * TS, y + (24 - FONT_H * TS) / 2, TS, ">", 0.6f, 0.8f, 1, 1);
			}
		}
		text(24, 512, TS, msg[0] ? msg : in_game ? "X select   Arrows move / change   O or tap: resume" : "X select   Arrows move / change   O: back",
			msg[0] ? 1 : 0.6f, msg[0] ? 0.9f : 0.65f, msg[0] ? 0.4f : 0.75f, 1);
		gx_end();
		gx_swap();
	}
}

static void card_name(const char *game, char *bn, int n)
{
	if (is_eboot(game)) { // EBOOT.PBP: the save takes the folder's name (the game's code)
		snprintf(bn, n, "%s", game);
		*strrchr(bn, '/') = 0;
		const char *id = strrchr(bn, '/');
		memmove(bn, id + 1, strlen(id));
	} else
		base_name(game, bn, n);
}

int main(void)
{
	scePowerSetArmClockFrequency(444);
	scePowerSetBusClockFrequency(222);
	scePowerSetGpuClockFrequency(222);
	scePowerSetGpuXbarClockFrequency(166);
	sceIoMkdir(DATA, 0777);
	sceIoRename(DATA "/giochi", GAMES); // (first versions: Italian folder names)
	sceIoRename(DATA "/salvataggi", SAVES);
	sceIoMkdir(GAMES, 0777); sceIoMkdir(BIOS, 0777); sceIoMkdir(SAVES, 0777);
	sceCtrlSetSamplingMode(SCE_CTRL_MODE_ANALOG_WIDE);
	ps1v_log("PS1 Vita start");
	video_init();

	scan(GAMES, 0);
	scan("ux0:data/retroarch/roms/psx", 0);
	scan("ux0:pspemu/PSP/GAME", 0); // Adrenaline's PS1 games (one folder per game, EBOOT.PBP)
	qsort(s_games, s_ng, sizeof(s_games[0]), cmp_name);

	s_show_fps = !file_exists(DATA "/nofps");
	s_no60 = file_exists(DATA "/no60");
	if (file_exists(DATA "/nopgxp")) gxr_pgxp = 0;
	{ extern int gxr_thread; if (file_exists(DATA "/nogpt")) gxr_thread = 0; }
	{ extern int gxr_tcache; if (file_exists(DATA "/notc")) gxr_tcache = 0; }
	{ extern int gxr_tcpal; if (file_exists(DATA "/tcrgba")) gxr_tcpal = 0; }
	{ extern int ps1v_pgxp_mem; if (file_exists(DATA "/nopmem")) ps1v_pgxp_mem = 0; }
	s_fixres = file_exists(DATA "/fixres");
	if (file_exists(DATA "/nobil")) gxr_bilinear = 0;
	{ extern int gxr_test_flat; if (file_exists(DATA "/flat")) gxr_test_flat = 1; }
	if (file_exists(DATA "/s1")) gxr_scale = 1;
	// (default: bilinear on 3D only. On 2D it costs a lot and the tiles of backgrounds show their seams)
	if (gxr_bilinear && file_exists(DATA "/bilall")) gxr_bil_all = 1;
	else if (gxr_bilinear && file_exists(DATA "/aniso")) gxr_aniso = 1;
	s_bil_user = !gxr_bilinear ? 0 : gxr_bil_all ? 3 : gxr_aniso ? 2 : 1;
	{
		FILE *f = fopen(DATA "/lvl", "r");
		if (f) { if (fscanf(f, "%d", &gxr_start_level) != 1) gxr_start_level = -1; fclose(f); }
		if (gxr_start_level < 0 || gxr_start_level >= GXR_LEVELS) gxr_start_level = -1;
		gxr_level_max = gxr_start_level >= 0 ? gxr_start_level : 0; // (shown in the settings before a game starts)
	}
	// the game: ux0:data/ps1v/autostart (a path, from the PC) or the list
	char game[256] = { 0 };
	FILE *af = fopen(DATA "/autostart", "r");
	if (af) {
		if (fgets(game, sizeof(game), af)) game[strcspn(game, "\r\n")] = 0;
		fclose(af);
		sceIoRemove(DATA "/autostart");
	}
	if (!game[0] || !file_exists(game))
		strcpy(game, s_games[menu()].path);
	ps1v_log("game: %s", game);
	ps1v_log("clock: CPU %d MHz, GPU %d MHz (PSVshell profile PS1VITA01 can raise the CPU to 500)", scePowerGetArmClockFrequency(), scePowerGetGpuClockFrequency());
	for (int i = 0; i < s_ng && !s_game_title[0]; i++)
		if (!strcmp(s_games[i].path, game))
			snprintf(s_game_title, sizeof(s_game_title), "%s", s_games[i].name);

	ps1v_widescreen = s_wide = !file_exists(DATA "/4_3"); // (settings changed in the list apply here)
	sceTouchSetSamplingState(SCE_TOUCH_PORT_FRONT, SCE_TOUCH_SAMPLING_STATE_START);
	retro_set_environment(environment);
	retro_set_video_refresh(video_cb);
	retro_set_audio_sample(audio_sample);
	retro_set_audio_sample_batch(audio_batch);
	retro_set_input_poll(input_poll);
	retro_set_input_state(input_state);
	retro_init();
	struct retro_game_info gi = { discs_find(game) > 1 ? DISCS : game, NULL, 0, NULL };
	if (!retro_load_game(&gi)) {
		ps1v_log("load failed");
		for (int i = 0; i < 300; i++) {
			gx_frame_begin(); gx_begin(NULL);
			fill(0, 0, 960, 544, 0.1f, 0, 0, 1);
			text(24, 40, 1, "Could not start (BIOS in " BIOS "?)", 1, 1, 1, 1);
			text(24, 70, 1, game, 1, 1, 1, 1);
			gx_end(); gx_swap();
		}
		sceKernelExitProcess(0);
	}
	struct retro_system_av_info av;
	retro_get_system_av_info(&av);
	s_rate = (int)(av.timing.sample_rate + 0.5);
	ps1v_log("av: %ux%u fps %.3f rate %d", av.geometry.base_width, av.geometry.base_height, av.timing.fps, s_rate);
	retro_set_controller_port_device(0, RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_ANALOG, 1)); // (DualShock)
	retro_set_controller_port_device(1, RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_ANALOG, 1)); // (the second player, port 1)

	load_patch();

	char bn[200];
	card_name(game, bn, sizeof(bn));
	snprintf(s_srm, sizeof(s_srm), SAVES "/%s.srm", bn);
	if (s_first_disc[0] && strcmp(s_first_disc, game) && !file_exists(s_srm)) { // (another disc: the card of the first, unless it has its own)
		card_name(s_first_disc, bn, sizeof(bn));
		snprintf(s_srm, sizeof(s_srm), SAVES "/%s.srm", bn);
	}
	ps1v_log("memory card: %s", s_srm);
	srm_load();
	{ // fixed resolution for this game (SAVES/<game>.res: 0 = 2x, 1 = 1.5x, 2 = 1.25x, 3 = 1x): the governor leaves it alone
		char rp[256];
		snprintf(rp, sizeof(rp), SAVES "/%s.res", bn);
		FILE *f = fopen(rp, "r");
		int l;
		if (f) {
			if (fscanf(f, "%d", &l) == 1 && l >= 0 && l < GXR_LEVELS) {
				gxr_level_max = gxr_start_level = l; // (the renderer starts after this: it reads gxr_start_level)
				gxr_set_level(l);
				s_fixres = 1;
				ps1v_log("fixed resolution for this game: level %d", l);
			}
			fclose(f);
		}
	}

	s_audio_run = 1;
	const SceUID at = sceKernelCreateThread("ps1v_audio", audio_thread, 64, 0x4000, 0, 0, NULL);
	sceKernelStartThread(at, 0, NULL);

	unsigned frame = 0, quit = 0;
	for (;;) {
		// the frame the core made last time goes to the GPU first, then the core runs (GPU and CPU in parallel).
		// Speed: vsync caps at 60; below that, as fast as the console goes
		const unsigned long long td = sceKernelGetProcessTimeWide();
		gx_frame_begin();
		gx_begin(NULL);
		t_disp += sceKernelGetProcessTimeWide() - td;
		fill(0, 0, 960, 544, 0, 0, 0, 1);
		draw_game();
		if (s_osd_fps[0]) text(4, 2, 1, s_osd_fps, 0.85f, 0.85f, 0.85f, 0.9f); // small fps counter (ux0:data/ps1v/nofps hides it)
		{
			const unsigned long long a = sceKernelGetProcessTimeWide();
			gx_end();
			const unsigned long long b = sceKernelGetProcessTimeWide();
			gx_max_pending(gxr_hw_frame() ? 2 : 3); // (3 for software frames = videos: see gx.c)
			gx_swap();
			t_end += b - a;
			t_swap += sceKernelGetProcessTimeWide() - b;
		}
		{
			const unsigned long long a = sceKernelGetProcessTimeWide();
			run_core();
			const unsigned long long dc = sceKernelGetProcessTimeWide() - a;
			t_core += dc;
			t_core_h += dc;
		}
		{
			int sp, sc;
			const unsigned long long a = sceKernelGetProcessTimeWide();
			gxr_end_frame(&sp, &sc);
			t_vend += sceKernelGetProcessTimeWide() - a;
			s_splits += sp; s_scn += sc;
			{ // 480-line modes held for half a second: the full width but 1x high (gpu_gxm.c, tall targets)
				static int tall_n;
				const int want = gxr_want_tall();
				if (want != gxr_is_tall()) {
					if (++tall_n >= 30) {
						gxr_set_tall(want);
						tall_n = 0;
						s_gov_calm = sceKernelGetProcessTimeWide() + 1000000; // (the rebuild's own hitch is no slow frame)
					}
				} else
					tall_n = 0;
			}
			{ // the viewer on the PC open
				static int saved = -1;
				// fixed 2x (1x if 2x doesn't fit the 960x544 screen): what the GPU draws goes out as it is, never stretched here,
				// at a whole size (at 1.5x the 2D pictures get pixels of two widths, the uneven squares super resolution sharpens);
				// the regulator doesn't move it (s_vsr_fix)
				if (vsr_on() && s_vsr_w > 0 && !s_fixres) { // (a game's own fixed resolution, saves/<game>.res, wins)
					// (with bilinear everything the 2D pictures are smooth at any size: then the largest level that fits, 1.5x for a
					// 512-wide picture instead of 1x; point-sampled, only the whole sizes)
					int m = GXR_LEVELS - 1;
					for (int l = 0; l < GXR_LEVELS - 1; l++)
						if ((l == 0 || gxr_bil_all) && gxr_level_scale(l, 0) * s_vsr_w <= 960.5f && gxr_level_scale(l, 1) * s_vsr_h <= 540.5f) { m = l; break; }
					if (saved < 0) saved = gxr_level_max;
					gxr_level_max = m; s_vsr_fix = 1;
					if (gxr_level != m) { gxr_set_level(m); s_gov_calm = sceKernelGetProcessTimeWide() + 1000000; }
				} else if (saved >= 0) {
					s_vsr_fix = 0;
					gxr_level_max = saved; // (the viewer closed: the levels as before; the regulator goes back up by itself)
					saved = -1;
				}
			}
		}
		frame++;
		if ((frame & 63) == 0)
			sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT); // (resets every timer: no standby, no screen off) // (no standby while playing: films and demos have no input)
		{ // fps counter on screen, refreshed every half second
			static uint64_t t1; static unsigned f1;
			const uint64_t t = sceKernelGetProcessTimeWide();
			if (!t1 || s_gov_reset) { t1 = t; f1 = frame; t_core_h = 0; }
			if (s_gov_reset) { s_gov_reset = 0; s_gov_calm = t + 1000000; }
			if (t - t1 >= 500000) {
				const double fps = (frame - f1) * 1e6 / (double)(t - t1);
				const double core_ms = frame > f1 ? t_core_h / 1000.0 / (frame - f1) : 0;
				{ // a 60 fps patch with the emulated frame far over its time (4 half-seconds in a row): taken back
					static int heavy;
					heavy = s_p60_idx >= 0 && core_ms > 40.0 ? heavy + 1 : 0;
					if (heavy >= 4) { p60_off(); heavy = 0; }
				}
				// (frame time - core time alone misleads with vsync: a frame that misses the vblank waits one more whole vblank.
				// The time spent waiting for the GPU tells it. Videos (software frames) don't use the resolution at all)
				static unsigned gw_h;
				const unsigned gw = gx_gpu_wait_us();
				const double gpu_ms = frame > f1 ? (gw - gw_h) / 1000.0 / (frame - f1) : 0;
				gw_h = gw;
				// (the core's time includes waits for the GPU's VRAM scenes, for readbacks: GPU time, taken out below)
				static unsigned ow_h;
				const unsigned ow = gx_off_wait_us();
				const double off_ms = frame > f1 ? (ow - ow_h) / 1000.0 / (frame - f1) : 0;
				ow_h = ow;
				t_core_h = 0;
				if (s_show_fps) snprintf(s_osd_fps, sizeof(s_osd_fps), "%.0f", fps);
				t1 = t; f1 = frame;
				// automatic quality (rule: as many fps as possible, at most 60). Two slow half-seconds: first bilinear filtering
				// goes off, then the resolution steps down (2x, 1.5x, 1x). Going back up is tried later, waiting longer each time it fails
				static int slow, fast;
				static uint64_t retry_bil, retry_up, up_at, calm, bil_on_at;
				static unsigned bil_wait = 3;
				static unsigned up_wait = 20;
				// slow because of the GPU only: the frame waits for it (frame time - core time over 3 ms). When the CPU alone is the
				// limit, a lower picture wouldn't help
				const double core_cpu = core_ms - off_ms;
				const double wait_ms = 1000.0 / (fps > 1 ? fps : 1) - core_cpu;
				// GPU-bound: the core is light (under 14.5 ms; GitS sits at 13.7 with the texture cache) and the frame still slow. A heavy core (videos, CPU-bound games)
				// misses vblanks on its own: a lower picture wouldn't help there
				(void)gpu_ms;
				slow = fps < 57.5 && wait_ms > 3.0 && core_cpu < 14.5 && gxr_hw_frame() ? slow + 1 : 0;
				fast = fps >= 59.0 ? fast + 1 : 0;
				{ // a half-second with programs compiled (first use of a shader variant, often right after loading): its hitch isn't the GPU
					extern unsigned gxr_compile_us;
					static unsigned comp_h;
					if (gxr_compile_us != comp_h) {
						comp_h = gxr_compile_us;
						slow = fast = 0;
					}
				}
				if (s_fixres || t < calm || t < s_gov_calm) // (with the viewer open the resolution stays, the filter still follows the scene) (the second after a change or the menu: its own hitch doesn't count)
					slow = fast = 0;
				else if (slow >= 1 && gxr_bilinear) {
					// texture smoothing follows the scene: off at the first slow half-second (it costs nothing to switch, unlike
					// the resolution), back on after 2 s at 60. A scene that slows down again at once waits longer for the next try
					// (3 s, doubling up to 60 s); one that held 20 s starts again from 3 s
					slow = 0;
					gxr_bilinear = 0;
					if (bil_on_at && t - bil_on_at < 5000000) {
						if (bil_wait < 60) bil_wait *= 2;
					} else if (!bil_on_at || t - bil_on_at > 20000000)
						bil_wait = 3;
					retry_bil = t + (uint64_t)bil_wait * 1000000;
					bil_on_at = 0;
					calm = t + 500000;
					ps1v_log("bilinear off (%.1f fps, next try in %u s)", fps, bil_wait);
				} else if (slow >= 2 && !s_vsr_fix) {
					slow = 0;
					if (gxr_level < GXR_LEVELS - 1) {
						if (up_at && t - up_at < 10000000 && up_wait < 600) up_wait *= 2; // the last step up didn't hold
						gxr_set_level(gxr_level + 1);
						calm = t + 1000000;
						retry_up = t + (uint64_t)up_wait * 1000000;
						up_at = 0;
					}
				} else if (fast >= 4) {
					if (gxr_level > gxr_level_max && t >= retry_up) {
						gxr_set_level(gxr_level - 1);
						calm = t + 1000000;
						up_at = t;
						fast = 0;
					} else if (s_bil_user && !gxr_bilinear && gxr_level == gxr_level_max && t >= retry_bil) {
						gxr_bilinear = 1;
						bil_on_at = t;
						calm = t + 500000;
						fast = 0;
					}
				}
			}
		}
		{ // fps in the log every 5 s (+ the core's frame size)
			static uint64_t t0; static unsigned f0;
			const uint64_t t = sceKernelGetProcessTimeWide();
			if (!t0) { t0 = t; f0 = frame; }
			if (t - t0 >= 5000000) {
				const double nf = (double)(frame - f0);
				ps1v_log("fps %.1f  %dx%d  scenes/frame %.1f splits/frame %.1f  ms/frame core %.2f (cmd %.2f flush %.2f) rest %.2f", nf * 1e6 / (double)(t - t0), s_fw, s_fh,
					(double)s_scn / nf, (double)s_splits / nf, t_core / nf / 1000, gxr_t_cmd / nf / 1000, gxr_t_flush / nf / 1000,
					((double)(t - t0) - t_core) / nf / 1000);
				{ // the game's own frame rate (30 = it draws every other frame: a 60 fps patch that works doubles it)
					extern unsigned gxr_game_frames;
					static unsigned gf0;
					ps1v_log("   game pictures %.1f/s", (gxr_game_frames - gf0) * 1e6 / (double)(t - t0));
					gf0 = gxr_game_frames;
				}
				static unsigned gw0;
				const unsigned gw = gx_gpu_wait_us();
				ps1v_log("   video copy %.2f  audio wait %.2f  gpu wait %.2f  display begin %.2f end %.2f swap %.2f vram end %.2f (ms/frame)", t_vcb / nf / 1000, t_audio / nf / 1000,
					(gw - gw0) / nf / 1000, t_disp / nf / 1000, t_end / nf / 1000, t_swap / nf / 1000, t_vend / nf / 1000);
				gw0 = gw; t_audio = t_disp = t_end = t_swap = t_vend = t_vcb = 0;
				t_core = 0; gxr_t_cmd = gxr_t_flush = 0;
				t0 = t; f0 = frame; s_scn = s_splits = 0;
			}
		}
		{ // the pause menu: a touch on the front screen (PS1 games don't use it)
			static int was_touch = 1;
			SceTouchData td;
			sceTouchPeek(SCE_TOUCH_PORT_FRONT, &td, 1);
			const int touch = td.reportNum > 0;
			if (touch && !was_touch) {
				const int q = pause_menu(1);
				s_gov_reset = 1; // (the time in the menu is no slow frame)
				was_touch = 1;
				if (q) { s_exit_to = q; break; }
				disc_change();
			} else
				was_touch = touch;
		}
		if ((s_pads[0].buttons & (SCE_CTRL_SELECT | SCE_CTRL_START)) == (SCE_CTRL_SELECT | SCE_CTRL_START)) {
			if (++quit > 30) break;
		} else
			quit = 0;
		if (frame % 60 == 0) srm_save(0); // (a second or two after the game saved: the app can be closed at any moment)
	}
	srm_save(1);
	s_audio_run = 0;
	sceKernelWaitThreadEnd(at, NULL, NULL);
	retro_unload_game();
	retro_deinit();
	gx_finish();
	if (s_exit_to == 1) // back to the game list: the app starts again (a clean emulator for the next game)
		sceAppMgrLoadExec("app0:eboot.bin", NULL, NULL);
	sceKernelExitProcess(0);
	return 0;
}
