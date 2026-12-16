// Image decoding and Gemma 4 preprocessing (CPU). Mirrors transformers: load_image (EXIF
// orientation applied), convert_to_rgb (transparency composited onto white with PIL's integer
// formula) and Gemma4ImageProcessor (aspect-preserving resize to whole 48-px cells, torchvision's
// uint8 antialiased bicubic, /255, 16×16 patches). tools/check_preprocess.py compares the result with
// tools/reference.py: bit-identical for PNG; JPEG decoders differ by ~1 level (ImageIO vs libjpeg).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace g4 {

struct VisionConfig;

struct RgbImage {
  int w = 0, h = 0;
  std::vector<uint8_t> px;  // row-major RGB8, w * h * 3
};

// Decode PNG / JPEG / WebP / GIF (first frame) / HEIC / ... with ImageIO. Throws std::runtime_error
// on data that is not a decodable image or larger than 100 megapixels.
RgbImage decode_image(const uint8_t* data, size_t n);
RgbImage load_image(const std::string& path);

// Pure steps (exposed for tests).
// PIL Image.alpha_composite onto opaque white, per pixel.
void composite_on_white(const uint8_t* rgba, int n_px, uint8_t* rgb);
// Apply EXIF orientation 1..8 (PIL ImageOps.exif_transpose) to an image with `ch` channels.
std::vector<uint8_t> apply_orientation(const std::vector<uint8_t>& px, int w, int h, int ch, int orientation,
                                       int* out_w, int* out_h);
// get_aspect_ratio_preserving_size; throws for degenerate sizes.
void image_target_size(int h, int w, int patch, int max_soft_tokens, int pool, int* th, int* tw);
// torchvision resize(uint8, BICUBIC, antialias=True): horizontal pass, then vertical.
RgbImage resize_bicubic_aa(const RgbImage& in, int th, int tw);

struct ImagePatches {
  int ph = 0, pw = 0;  // patch grid (rows, cols); patches are row-major, position = (col, row)
  int n_soft = 0;      // soft tokens = ph * pw / pool²
  RgbImage resized;    // the image the patches are cut from
  int n_patches() const { return ph * pw; }
};

// Resize to the patch budget of `max_soft_tokens` soft tokens.
ImagePatches preprocess_image(const RgbImage& img, const VisionConfig& vc, int max_soft_tokens);

// Patch values as the model reads them: [ph*pw][patch*patch*3] floats x * (1/255) (before the
// model's own 2(x - 0.5)), (row, col, channel) order within a patch.
std::vector<float> patch_values(const ImagePatches& p, int patch);

}  // namespace g4
