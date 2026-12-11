#pragma once

#include "models/h3/stages.h"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace h3::engine {

struct Encoders {
  std::function<void(const h3_inputs&, const Geometry&, bool need_prompt, bool need_sheet, bool need_guide,
                     bool need_sound, bool need_keyframes)>
      prepare;
  std::function<bool()> should_overlap;
  std::function<void(bool)> set_overlap;
  std::function<Prompt(const h3_inputs&, const Geometry&)> prompt;
  std::function<std::vector<Sheet>(const h3_inputs&, const Geometry&)> sheets;
  std::function<std::vector<Guide>(const h3_inputs&, const Geometry&)> guides;
  std::function<Sound(const h3_inputs&, const Geometry&)> sound;
  std::function<std::vector<Keyframe>(const KeyframeInputs&, const Geometry&)> keyframes;
  std::function<std::vector<AudioKeyframe>(const KeyframeInputs&, const Geometry&)> context_audio;
};

struct PromptCacheKey {
  int prompt_frames = 0;
  bool use_gazes = false;
  bool capture_saliency = false;
};

class Cache {
 public:

  explicit Cache(std::string identity = {}, Encoders encoders = {}) : identity_(std::move(identity)), encoders_(std::move(encoders)) {}

  struct Result {
    const Encoded& encoded;
    bool is_hit;
    double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0, keyframe_ms = 0;
  };

  Result refresh(const h3_inputs& inputs, const Geometry& geometry, bool is_bypass = false,
                 const KeyframeInputs* keyframes = nullptr, PromptCacheKey prompt_key = {},
                 const Encoders* encoders = nullptr);

 private:
  enum Piece { prompt, sheet, guide, sound, keyframes, piece_count };
  using Digest = std::array<std::uint8_t, 32>;
  std::array<Digest, piece_count> compute_piece_digests(const h3_inputs& in, const Geometry& g,
                                                        const std::vector<h3_picture>& pics,
                                                        const std::vector<h3_video>& guides_in,
                                                        const std::vector<h3_audio_ref>& audios_in,
                                                        const KeyframeInputs* kf,
                                                        PromptCacheKey pk) const;
  std::array<double, piece_count> load_or_encode_pieces(const h3_inputs& in, const Geometry& g,
                                                        const KeyframeInputs* kf,
                                                        const std::array<bool, piece_count>& need_piece,
                                                        const std::array<bool, piece_count>& cached,
                                                        const std::array<Digest, piece_count>& wanted,
                                                        bool is_bypass, bool run_overlap,
                                                        const Encoders& enc);
  std::string identity_;
  Encoders encoders_;
  Encoded encoded_;
  std::array<std::optional<Digest>, piece_count> keys_;
};

}
