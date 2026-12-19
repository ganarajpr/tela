#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tela_rtx_finish tela_rtx_finish;

typedef struct tela_rtx_finish_config {
  int out_width;
  int out_height;
  int source_fps;
  int fps_multiplier;  // 1 or 2
  int hdr_single_run;  // 1: one TrueHDR run per frame (faster, may repeat a neighbouring frame)
  int hdr;             // 1: TrueHDR + HDR10, 0: SDR BT.709
  int crop_top_left;   // 0: centred crop, 1: crop from the top-left
  int nits;
  uint32_t bitrate_bps;
  uint32_t max_bitrate_bps;
  int gop_frames;
  int segment_frames;
  int encode_lanes;
  int lookahead_frames;
  int hold_last_frame;
  int max_cll_nits;
  int max_fall_nits;
  int device;
  const char* workdir;
  const char* ffmpeg;
  const char* vfx_dir;
} tela_rtx_finish_config;

enum tela_rtx_pixel_layout { TELA_RTX_RGB_U8_PACKED = 0, TELA_RTX_RGB_F32_PLANAR = 1, TELA_RTX_RGB_BF16_PLANAR = 2,
                              TELA_RTX_RGB_BF16_NHWC_SIGNED = 3 /* H x W x 3 bf16 in [-1,1] */ };

// Every call returns 0 on success; on failure it returns -1 and writes a message into `error` (may be NULL).
tela_rtx_finish_config tela_rtx_finish_default_config(void);
int tela_rtx_finish_open(const tela_rtx_finish_config* config, tela_rtx_finish** out, char* error, size_t error_bytes);
int tela_rtx_finish_push(tela_rtx_finish* finish, const void* device_rgb, int layout, int width, int height, size_t pitch_bytes,
                         void* cuda_stream, char* error, size_t error_bytes);
int tela_rtx_finish_close(tela_rtx_finish* finish, const char* mp4_path, const char* audio_from_path, int* frames_out, char* error,
                          size_t error_bytes);
void tela_rtx_finish_destroy(tela_rtx_finish* finish);

#ifdef __cplusplus
}
#endif
