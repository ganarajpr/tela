#include "check.h"
#include "core/safetensors.h"
#include "models/h3/config.h"
#include "models/h3/video_h_dump.h"

#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

using namespace tela;
using check::require;

int main() {
  return check::run("model_video_h_dump", [] {
    constexpr int t = 2, lh = 4, lw = 6;
    constexpr std::size_t rows = std::size_t(t) * (lh / 2) * (lw / 2);
    std::vector<std::uint16_t> vh(rows * model::hidden);
    for (std::size_t i = 0; i < vh.size(); ++i) vh[i] = std::uint16_t(i * 7 + 1);
    std::vector<float> te(model::curve_dim);
    for (std::size_t i = 0; i < te.size(); ++i) te[i] = 0.25f * float(i) - 1.f;
    const auto file = check::scratch("video_h_dump/dump.safetensors");
    model::write_video_h_dump(file, {.video_h_bf16 = vh, .t_emb = te, .video_t = t, .latent_h = lh, .latent_w = lw,
                                     .sigma_last = 0.5f, .checkpoint = "ckpt.safetensors"});

    const Safetensors st(file);
    const TensorView& v = st.at("video_h");
    require(v.dtype == Dtype::bf16, "video_h is BF16");
    require(v.shape == std::vector<std::int64_t>({t, lh / 2, lw / 2, std::int64_t(model::hidden)}), "video_h shape is [t, ph, pw, hidden]");
    require(v.bytes == vh.size() * sizeof(std::uint16_t) && std::memcmp(v.data, vh.data(), v.bytes) == 0, "video_h bytes round-trip");
    const TensorView& e = st.at("t_emb");
    require(e.dtype == Dtype::f32 && e.shape == std::vector<std::int64_t>({std::int64_t(model::curve_dim)}), "t_emb is F32 [curve_dim]");
    require(std::memcmp(e.data, te.data(), e.bytes) == 0, "t_emb bytes round-trip");
    const auto& md = st.metadata();
    for (const char* k : {"video_t", "video_h_lat", "video_w_lat", "ph", "pw", "sigma_last", "checkpoint"})
      require(md.count(k) == 1, std::string("metadata has ") + k);
    require(md.at("video_t") == "2" && md.at("ph") == "2" && md.at("pw") == "3" && md.at("checkpoint") == "ckpt.safetensors",
            "metadata values");

    require(!check::error_of([&] {
              model::write_video_h_dump(file, {.video_h_bf16 = std::span<const std::uint16_t>(vh).first(vh.size() - 1),
                                               .t_emb = te, .video_t = t, .latent_h = lh, .latent_w = lw});
            }).empty(), "a wrong-sized video_h is rejected");
  });
}
