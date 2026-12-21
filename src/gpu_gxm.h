#ifndef PS1V_GPU_GXM_H
#define PS1V_GPU_GXM_H
#include "video/gx.h"
extern int gxr_scale, gxr_pgxp, gxr_bilinear, gxr_bil_all, gxr_aniso;
void gxr_sw_frame(void);
#define GXR_LEVELS 4 // 2x 1.5x 1.25x 1x
extern int gxr_level, gxr_level_max, gxr_start_level; // (start: the best level chosen in the pause menu, file lvl)
int gxr_set_level(int l);
float gxr_level_scale(int l, int y);
int gxr_want_tall(void), gxr_is_tall(void); void gxr_set_tall(int tall); // (480-line modes: 1x high targets)
void gxr_sync_all(void);
void gxr_state_loaded(void);
void gxr_state_reload(void);
int gxr_hw_frame(void);
void gxr_end_frame(int *splits, int *scenes);
int gxr_native_frame(uint32_t *dst, int stride, int maxw, int maxh, int *pw, int *ph); // (an uploaded picture, its exact pixels, for the super resolution mode)
int gxr_display(const GxTex **tex, float *sx, float *sy, float *w, float *h, float *ox, float *oy, float *fw, float *fh);
#endif
