#include "check.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/h3/baked_dwd.h"
#include "models/h3/lora_policy.h"
#include "models/h3/options.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace tela;

namespace {

using Tensors = std::vector<std::pair<std::string, TensorView>>;

TensorView view_of(const std::vector<__half>& data) {
  return {.dtype = Dtype::f16, .shape = {std::int64_t(data.size())},
          .data = reinterpret_cast<const std::byte*>(data.data()), .bytes = data.size() * sizeof(__half)};
}

void write_adapter(const std::filesystem::path& path, float value, bool with_dit) {
  const std::vector<__half> w(16, __float2half(value));
  const std::vector<__half> dwd(16, __float2half(0.5f));
  Tensors t{{"dwd_norm_out.linear.weight", view_of(dwd)}};
  if (with_dit) {
    t.push_back({"blocks.46.adaln_proj.linear.weight", view_of(w)});
    t.push_back({"final_layer.video_out.weight", view_of(w)});
  }
  write_safetensors(path, t);
}

}

int main() {
  return check::run("model_baked_dwd", [] {
    const std::filesystem::path a = check::scratch("baked_dwd_a.safetensors");
    const std::filesystem::path a_renamed = check::scratch("baked_dwd_a_copy.safetensors");
    const std::filesystem::path b = check::scratch("baked_dwd_b.safetensors");
    const std::filesystem::path head_only = check::scratch("baked_dwd_head.safetensors");
    write_adapter(a, 1.f, true);
    write_adapter(a_renamed, 1.f, true);
    write_adapter(b, 2.f, true);
    write_adapter(head_only, 1.f, false);

    const model::BakedDwd da = model::describe_adapter(a);
    const model::BakedDwd db = model::describe_adapter(b);
    check::require(da.name == a.filename().string() && da.size == std::filesystem::file_size(a) && da.hash.size() == 16,
                   "describe_adapter records file name, size and a 16 hex digit hash");
    check::require(da.size == db.size && da.hash != db.hash, "same-size adapters with different tensor data hash differently");
    check::require(model::describe_adapter(a_renamed).hash == da.hash, "the hash follows content, not the file name");

    const std::string encoded = model::encode_baked_dwd(da);
    const auto parsed = model::parse_baked_dwd(encoded, "true");
    check::require(parsed && parsed->name == da.name && parsed->size == da.size && parsed->hash == da.hash && parsed->has_f1_ref,
                   "encode/parse round trip keeps name, size, hash and the F1 flag");
    check::require(!model::parse_baked_dwd(encoded)->has_f1_ref, "the F1 flag defaults to false");
    check::require(!model::parse_baked_dwd("").has_value(), "empty metadata means no baked DWD");
    check::require(!check::error_of([] { (void)model::parse_baked_dwd("name=x;size=abc;hash=1"); }).empty(),
                   "a non-numeric size is refused");
    check::require(!check::error_of([] { (void)model::parse_baked_dwd("garbage"); }).empty(), "malformed metadata is refused");

    const std::filesystem::path baked = check::scratch("baked_dwd_ckpt.safetensors");
    const std::filesystem::path plain = check::scratch("baked_dwd_plain.safetensors");
    const std::vector<__half> one(4, __float2half(1.f));
    const Tensors ckpt_t{{"model.diffusion_model.adaln_t_table", view_of(one)}};
    const std::vector<std::pair<std::string, std::string>> meta{
        {std::string(model::k_baked_dwd_key), encoded}, {std::string(model::k_baked_f1_key), "true"}};
    write_safetensors(baked, ckpt_t, meta);
    write_safetensors(plain, ckpt_t);
    const auto read_back = model::read_baked_dwd(baked);
    check::require(read_back && read_back->hash == da.hash && read_back->has_f1_ref, "read_baked_dwd reads the metadata back");
    check::require(!model::read_baked_dwd(plain).has_value(), "a checkpoint without the metadata reports no baked DWD");


    const auto rows_parsed = model::parse_baked_dwd(encoded, "true", "1");
    check::require(rows_parsed && rows_parsed->is_rows && !model::parse_baked_dwd(encoded, "true")->is_rows,
                   "the rows flag is read from tela.baked_dwd_rows and defaults to false");
    const std::filesystem::path rows_ckpt = check::scratch("baked_dwd_rows_ckpt.safetensors");
    const std::vector<std::pair<std::string, std::string>> rows_meta{
        {std::string(model::k_baked_dwd_key), encoded}, {std::string(model::k_baked_f1_key), "true"},
        {std::string(model::k_baked_rows_key), "1"}};
    write_safetensors(rows_ckpt, ckpt_t, rows_meta);
    const auto rows_read = model::read_baked_dwd(rows_ckpt);
    check::require(rows_read && rows_read->is_rows && !read_back->is_rows, "read_baked_dwd reads the rows-bake flag back");
    const std::string no_rows = check::error_of([&] { model::check_baked_dwd_rows_mode(*rows_read, false, true, rows_ckpt); });
    check::require(no_rows.find("rows bake") != std::string::npos && no_rows.find("--dwd-adapter-rows") != std::string::npos,
                   "a rows bake rendered without --dwd-adapter-rows is refused, got: " + no_rows);
    const std::string no_adapter = check::error_of([&] { model::check_baked_dwd_rows_mode(*rows_read, true, false, rows_ckpt); });
    check::require(no_adapter.find("--dwd-adapter") != std::string::npos, "a rows bake rendered without --dwd-adapter is refused");
    const std::string folded = check::error_of([&] { model::check_baked_dwd_rows_mode(*read_back, true, true, baked); });
    check::require(folded.find("rows bake") != std::string::npos && folded.find("folded") != std::string::npos,
                   "an ordinary folded NVFP4 bake rendered with --dwd-adapter-rows is refused, got: " + folded);
    model::check_baked_dwd_rows_mode(*rows_read, true, true, rows_ckpt);
    model::check_baked_dwd_rows_mode(*read_back, false, true, baked);
    check::require(model::k_baked_rows_prefix == "tela_rows_base." && model::k_baked_rows_key == "tela.baked_dwd_rows",
                   "rows bake tensor prefix and metadata key are stable");
    std::filesystem::remove(rows_ckpt);

    model::check_baked_dwd_matches(*read_back, a, baked);
    model::check_baked_dwd_matches(*read_back, a_renamed, baked);
    const std::string mismatch = check::error_of([&] { model::check_baked_dwd_matches(*read_back, b, baked); });
    check::require(mismatch.find("DWD adapter mismatch") != std::string::npos &&
                       mismatch.find(da.name) != std::string::npos && mismatch.find(b.filename().string()) != std::string::npos &&
                       mismatch.find("tela quantize") != std::string::npos,
                   "a different adapter is refused with both names and the fix, got: " + mismatch);

    check::require(model::plan_dwd_load(true, true, false).fold_adapter && model::plan_dwd_load(true, true, false).overlay_adapter,
                   "INT8/BF16 base: a pi-H3 adapter is folded and overlaid, as before");
    check::require(model::plan_dwd_load(true, false, false).fold_adapter && !model::plan_dwd_load(true, false, false).overlay_adapter,
                   "INT8/BF16 base: a LoRA-only adapter is folded without an overlay, as before");
    check::require(!model::plan_dwd_load(false, false, false).fold_adapter && !model::plan_dwd_load(false, false, false).overlay_adapter,
                   "a head-only adapter touches no DiT weights");
    check::require(!model::plan_dwd_load(true, true, true).fold_adapter && !model::plan_dwd_load(true, true, true).overlay_adapter,
                   "a baked checkpoint skips both the fold and the overlay");

    model::Options int8;
    int8.dwd_adapter = a;
    const std::filesystem::path other_lora = check::scratch("baked_dwd_other_lora.safetensors");
    write_adapter(other_lora, 3.f, false);
    int8.loras.push_back({.path = other_lora, .strength = 0.5f, .apply = lora::Apply::branch});
    const std::vector<lora::File> eff = model::effective_loras(int8, model::has_dit_adapter_tensors(a));
    check::require(eff.size() == 2 && eff[0].path == other_lora && eff[1].path == a && eff[1].apply == lora::Apply::fold &&
                       eff[1].strength == 1.f,
                   "INT8 path: the adapter is appended after the user's LoRAs as a :fold LoRA at strength 1");
    check::require(model::resolve_adapter_overlay(int8) == a, "INT8 path: the adapter is the overlay");

    model::Options already = int8;
    already.loras = {{.path = a, .strength = 1.f, .apply = lora::Apply::fold}};
    check::require(model::effective_loras(already, true).size() == 1, "INT8 path: an adapter already given as :fold is not added twice");

    model::Options head;
    head.dwd_adapter = head_only;
    check::require(model::effective_loras(head, model::has_dit_adapter_tensors(head_only)).empty() &&
                       model::resolve_adapter_overlay(head).empty(),
                   "head-only adapter: no fold, no overlay");

    model::Options nv = int8;
    nv.is_dwd_baked = true;
    const std::vector<lora::File> nv_eff = model::effective_loras(nv, model::has_dit_adapter_tensors(a));
    check::require(nv_eff.size() == 1 && nv_eff[0].path == other_lora && nv_eff[0].apply == lora::Apply::branch,
                   "baked: the adapter fold is dropped and the user's LoRAs are kept");
    check::require(model::resolve_adapter_overlay(nv).empty(), "baked: no overlay is applied");

    for (const auto& p : {a, a_renamed, b, head_only, baked, plain, other_lora}) std::filesystem::remove(p);
  });
}
