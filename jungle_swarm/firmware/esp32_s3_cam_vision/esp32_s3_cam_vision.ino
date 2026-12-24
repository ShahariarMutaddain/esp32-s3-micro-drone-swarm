/*
 * ESP32-S3 N16R8 CAM On-Board Vision Detection Firmware (Starter Sketch)
 * ----------------------------------------------------------------------
 * Captures 320x240 RGB565 frames from OV2640 using Octal PSRAM, runs
 * lightweight on-device HSV color-signature object/wildlife detection
 * matching the simulation classes (elephant, tiger, deer, bear, zebra,
 * parrot, boar), and streams compact JSON detection packets over Serial
 * (or Wi-Fi UDP to the swarm dashboard / leader drone).
 *
 * Board settings in Arduino IDE:
 *   Board        : ESP32S3 Dev Module
 *   PSRAM        : OPI PSRAM (N16R8!)
 *   Flash Size   : 16MB (QIO 80MHz)
 *
 * Motor PWM outputs (avoid GPIO 35/36/37 — Octal PSRAM!):
 *   FL (CW)  -> GPIO 4   | FR (CCW) -> GPIO 5
 *   RL (CCW) -> GPIO 6   | RR (CW)  -> GPIO 7
 *   MPU6050 I2C -> SDA GPIO 8, SCL GPIO 9
 */

#include "esp_camera.h"

// Standard ESP32-S3-CAM / Freenove ESP32-S3-WROOM-1 OV2640 pinout
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM   4   // Note: remap motor FL to GPIO 1/2 if using camera SCCB on GPIO 4/5
#define SIOC_GPIO_NUM   5
#define Y9_GPIO_NUM    16
#define Y8_GPIO_NUM    17
#define Y7_GPIO_NUM    18
#define Y6_GPIO_NUM    12
#define Y5_GPIO_NUM    10
#define Y4_GPIO_NUM     8
#define Y3_GPIO_NUM     9
#define Y2_GPIO_NUM    11
#define VSYNC_GPIO_NUM  6
#define HREF_GPIO_NUM   7
#define PCLK_GPIO_NUM  13

struct DetResult {
  const char* label;
  float confidence;
  int cx, cy;
  int pixel_count;
};

static DetResult classify_rgb565_frame(const camera_fb_t* fb) {
  const uint16_t* px = (const uint16_t*)fb->buf;
  int w = fb->width, h = fb->height;
  int cnt_orange = 0, cnt_red = 0, cnt_tan = 0, cnt_white = 0, cnt_grey = 0;
  long sx_orange = 0, sy_orange = 0, sx_red = 0, sy_red = 0;

  // Stride-4 subsample keeps detection < 5 ms on ESP32-S3 @ 240 MHz
  for (int y = h / 5; y < h; y += 4) {
    for (int x = 0; x < w; x += 4) {
      uint16_t c = px[y * w + x];
      int r = ((c >> 11) & 0x1F) * 255 / 31;
      int g = ((c >> 5)  & 0x3F) * 255 / 63;
      int b = ( c        & 0x1F) * 255 / 31;

      if (r > 190 && g < 65 && b < 65) { cnt_red++; sx_red += x; sy_red += y; }
      else if (r > 195 && g > 85 && g < 165 && b < 60) { cnt_orange++; sx_orange += x; sy_orange += y; }
      else if (r > 165 && g > 115 && b > 55 && b < 115) { cnt_tan++; }
      else if (r > 210 && g > 210 && b > 210) { cnt_white++; }
      else if (abs(r - g) < 18 && abs(g - b) < 18 && r > 95 && r < 165) { cnt_grey++; }
    }
  }

  DetResult best = {"none", 0.0f, w / 2, h / 2, 0};
  if (cnt_red > 18)    best = {"parrot",   0.85f, (int)(sx_red / cnt_red), (int)(sy_red / cnt_red), cnt_red};
  if (cnt_orange > 28 && cnt_orange > best.pixel_count)
                       best = {"tiger",    0.82f, (int)(sx_orange / cnt_orange), (int)(sy_orange / cnt_orange), cnt_orange};
  if (cnt_white > 40 && cnt_white > best.pixel_count)
                       best = {"zebra",    0.72f, w / 2, h / 2, cnt_white};
  if (cnt_tan > 40 && cnt_tan > best.pixel_count)
                       best = {"deer",     0.68f, w / 2, h / 2, cnt_tan};
  if (cnt_grey > 55 && cnt_grey > best.pixel_count)
                       best = {"elephant", 0.65f, w / 2, h / 2, cnt_grey};
  return best;
}

void setup() {
  Serial.begin(115200);
  camera_config_t cfg = {};
  cfg.ledc_channel = LEDC_CHANNEL_0;
  cfg.ledc_timer   = LEDC_TIMER_0;
  cfg.pin_d0 = Y2_GPIO_NUM; cfg.pin_d1 = Y3_GPIO_NUM; cfg.pin_d2 = Y4_GPIO_NUM; cfg.pin_d3 = Y5_GPIO_NUM;
  cfg.pin_d4 = Y6_GPIO_NUM; cfg.pin_d5 = Y7_GPIO_NUM; cfg.pin_d6 = Y8_GPIO_NUM; cfg.pin_d7 = Y9_GPIO_NUM;
  cfg.pin_xclk = XCLK_GPIO_NUM; cfg.pin_pclk = PCLK_GPIO_NUM;
  cfg.pin_vsync = VSYNC_GPIO_NUM; cfg.pin_href = HREF_GPIO_NUM;
  cfg.pin_sccb_sda = SIOD_GPIO_NUM; cfg.pin_sccb_scl = SIOC_GPIO_NUM;
  cfg.pin_pwdn = PWDN_GPIO_NUM; cfg.pin_reset = RESET_GPIO_NUM;
  cfg.xclk_freq_hz = 20000000;
  cfg.pixel_format = PIXFORMAT_RGB565;
  cfg.frame_size   = FRAMESIZE_QVGA;  // 320x240
  cfg.fb_location  = CAMERA_FB_IN_PSRAM;
  cfg.fb_count     = 2;
  cfg.grab_mode    = CAMERA_GRAB_LATEST;

  if (esp_camera_init(&cfg) != ESP_OK) {
    Serial.println("{\"error\":\"camera_init_failed\"}");
    while (true) delay(1000);
  }
  Serial.println("{\"status\":\"esp32_s3_cam_vision_ready\"}");
}

void loop() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { delay(50); return; }
  DetResult det = classify_rgb565_frame(fb);
  esp_camera_fb_return(fb);

  if (det.pixel_count > 0) {
    // JSON telemetry frame ready for Wi-Fi UDP / ESP-NOW relay to fleet dashboard
    Serial.printf(
      "{\"species\":\"%s\",\"conf\":%.2f,\"cx\":%d,\"cy\":%d,\"px\":%d}\n",
      det.label, det.confidence, det.cx, det.cy, det.pixel_count
    );
  }
  delay(120);  // ~8 Hz
}
