#include "models/recavsr/finish/nvenc.h"

#include "models/recavsr/finish/compat.h"

#include "nv-codec-headers/nvEncodeAPI.h"

#include <cuda.h>

#include <cstring>
#include <map>
#include <utility>
#include <stdexcept>
#include <string>

namespace recavsr::finish::nvenc {

namespace {

constexpr int k_pipeline_margin = 3;

using CreateInstanceFn = NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*);
using CtxGetCurrentFn = CUresult(CUDAAPI*)(CUcontext*);

const NV_ENCODE_API_FUNCTION_LIST& api() {
  static const NV_ENCODE_API_FUNCTION_LIST list = [] {
#ifdef _WIN32
    void* lib = os::load_library("nvEncodeAPI64.dll");
#else
    void* lib = os::load_library("libnvidia-encode.so.1");
#endif
    if (!lib) throw std::runtime_error("nvenc: cannot load the NVENC runtime library");
    auto create = reinterpret_cast<CreateInstanceFn>(os::load_symbol(lib, "NvEncodeAPICreateInstance"));
    if (!create) throw std::runtime_error("nvenc: NvEncodeAPICreateInstance missing");
    NV_ENCODE_API_FUNCTION_LIST fl{};
    fl.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    if (create(&fl) != NV_ENC_SUCCESS) throw std::runtime_error("nvenc: NvEncodeAPICreateInstance failed (driver older than the NVENC API headers?)");
    return fl;
  }();
  return list;
}

CUcontext current_context() {
  static const CtxGetCurrentFn get = [] {
    void* lib = os::load_library(os::cuda_driver_library_name());
    return reinterpret_cast<CtxGetCurrentFn>(os::load_symbol(lib, "cuCtxGetCurrent"));
  }();
  CUcontext ctx = nullptr;
  if (!get || get(&ctx) != CUDA_SUCCESS || !ctx) throw std::runtime_error("nvenc: no current CUDA context");
  return ctx;
}

}  // namespace

int in_flight_frames(const Params& params) noexcept { return params.lookahead + k_pipeline_margin; }

struct Encoder::Impl {
  struct Pending {
    NV_ENC_INPUT_PTR mapped;
    NV_ENC_OUTPUT_PTR output;
    std::uint64_t tag;
  };

  const NV_ENCODE_API_FUNCTION_LIST& fn = api();
  Params params;
  std::FILE* out;
  void* session = nullptr;
  std::map<void*, NV_ENC_REGISTERED_PTR> registered;
  std::vector<NV_ENC_OUTPUT_PTR> outputs;
  std::deque<Pending> pending;
  std::vector<std::uint64_t> released;
  std::uint64_t submitted = 0;

  NV_ENC_BUFFER_FORMAT buffer_format() const { return params.hdr10 ? NV_ENC_BUFFER_FORMAT_YUV420_10BIT : NV_ENC_BUFFER_FORMAT_NV12; }
  void check(NVENCSTATUS status, const char* what) const {
    if (status == NV_ENC_SUCCESS) return;
    const char* detail = session ? fn.nvEncGetLastErrorString(session) : "";
    throw std::runtime_error(std::string("nvenc: ") + what + " failed (" + std::to_string(int(status)) + ") " + (detail ? detail : ""));
  }

  void open();
  void configure();
  NV_ENC_REGISTERED_PTR register_frame(void* frame, std::size_t pitch_bytes);
  void drain(std::size_t keep);
  void write_oldest();
  void destroy() noexcept;
};

void Encoder::Impl::open() {
  NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open{};
  open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
  open.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
  open.device = current_context();
  open.apiVersion = NVENCAPI_VERSION;
  check(fn.nvEncOpenEncodeSessionEx(&open, &session), "open session");
}

void Encoder::Impl::configure() {
  NV_ENC_PRESET_CONFIG preset{};
  preset.version = NV_ENC_PRESET_CONFIG_VER;
  preset.presetCfg.version = NV_ENC_CONFIG_VER;
  check(fn.nvEncGetEncodePresetConfigEx(session, NV_ENC_CODEC_HEVC_GUID, NV_ENC_PRESET_P7_GUID, NV_ENC_TUNING_INFO_HIGH_QUALITY, &preset), "get preset");
  NV_ENC_CONFIG config = preset.presetCfg;
  config.version = NV_ENC_CONFIG_VER;
  config.profileGUID = params.hdr10 ? NV_ENC_HEVC_PROFILE_MAIN10_GUID : NV_ENC_HEVC_PROFILE_MAIN_GUID;
  config.gopLength = std::uint32_t(params.gop);
  config.frameIntervalP = 1;
  NV_ENC_RC_PARAMS& rc = config.rcParams;
  rc.rateControlMode = NV_ENC_PARAMS_RC_VBR;
  rc.averageBitRate = params.bitrate_bps;
  rc.maxBitRate = params.max_bitrate_bps;
  rc.vbvBufferSize = 2 * params.max_bitrate_bps;
  rc.vbvInitialDelay = rc.vbvBufferSize;
  rc.multiPass = NV_ENC_TWO_PASS_FULL_RESOLUTION;
  rc.enableAQ = 1;
  rc.enableTemporalAQ = 1;
  rc.enableLookahead = 1;
  rc.lookaheadDepth = std::uint16_t(params.lookahead);
  NV_ENC_CONFIG_HEVC& hevc = config.encodeCodecConfig.hevcConfig;
  hevc.chromaFormatIDC = 1;
  hevc.inputBitDepth = params.hdr10 ? NV_ENC_BIT_DEPTH_10 : NV_ENC_BIT_DEPTH_8;
  hevc.outputBitDepth = hevc.inputBitDepth;
  hevc.idrPeriod = std::uint32_t(params.gop);
  hevc.repeatSPSPPS = 1;
  NV_ENC_CONFIG_HEVC_VUI_PARAMETERS& vui = hevc.hevcVUIParameters;
  vui.videoSignalTypePresentFlag = 1;
  vui.videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
  vui.videoFullRangeFlag = 0;
  vui.colourDescriptionPresentFlag = 1;
  vui.colourPrimaries = params.hdr10 ? NV_ENC_VUI_COLOR_PRIMARIES_BT2020 : NV_ENC_VUI_COLOR_PRIMARIES_BT709;
  vui.transferCharacteristics = params.hdr10 ? NV_ENC_VUI_TRANSFER_CHARACTERISTIC_SMPTE2084 : NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
  vui.colourMatrix = params.hdr10 ? NV_ENC_VUI_MATRIX_COEFFS_BT2020_NCL : NV_ENC_VUI_MATRIX_COEFFS_BT709;

  NV_ENC_INITIALIZE_PARAMS init{};
  init.version = NV_ENC_INITIALIZE_PARAMS_VER;
  init.encodeGUID = NV_ENC_CODEC_HEVC_GUID;
  init.presetGUID = NV_ENC_PRESET_P7_GUID;
  init.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY;
  init.encodeWidth = std::uint32_t(params.width);
  init.encodeHeight = std::uint32_t(params.height);
  init.maxEncodeWidth = init.encodeWidth;
  init.maxEncodeHeight = init.encodeHeight;
  init.darWidth = init.encodeWidth;
  init.darHeight = init.encodeHeight;
  init.frameRateNum = std::uint32_t(params.fps);
  init.frameRateDen = 1;
  init.enablePTD = 1;
  init.bufferFormat = buffer_format();
  init.encodeConfig = &config;
  check(fn.nvEncInitializeEncoder(session, &init), "initialize encoder");

  const int count = in_flight_frames(params) + 1;
  for (int i = 0; i < count; ++i) {
    NV_ENC_CREATE_BITSTREAM_BUFFER buffer{};
    buffer.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    check(fn.nvEncCreateBitstreamBuffer(session, &buffer), "create bitstream buffer");
    outputs.push_back(buffer.bitstreamBuffer);
  }
}

NV_ENC_REGISTERED_PTR Encoder::Impl::register_frame(void* frame, std::size_t pitch_bytes) {
  if (const auto it = registered.find(frame); it != registered.end()) return it->second;
  NV_ENC_REGISTER_RESOURCE reg{};
  reg.version = NV_ENC_REGISTER_RESOURCE_VER;
  reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
  reg.width = std::uint32_t(params.width);
  reg.height = std::uint32_t(params.height);
  reg.pitch = std::uint32_t(pitch_bytes);
  reg.resourceToRegister = frame;
  reg.bufferFormat = buffer_format();
  reg.bufferUsage = NV_ENC_INPUT_IMAGE;
  check(fn.nvEncRegisterResource(session, &reg), "register frame");
  registered[frame] = reg.registeredResource;
  return reg.registeredResource;
}

void Encoder::Impl::write_oldest() {
  const Pending item = pending.front();
  pending.pop_front();
  NV_ENC_LOCK_BITSTREAM lock{};
  lock.version = NV_ENC_LOCK_BITSTREAM_VER;
  lock.outputBitstream = item.output;
  check(fn.nvEncLockBitstream(session, &lock), "lock bitstream");
  const std::size_t written = std::fwrite(lock.bitstreamBufferPtr, 1, lock.bitstreamSizeInBytes, out);
  check(fn.nvEncUnlockBitstream(session, item.output), "unlock bitstream");
  check(fn.nvEncUnmapInputResource(session, item.mapped), "unmap frame");
  if (written != lock.bitstreamSizeInBytes) throw std::runtime_error("nvenc: short write to the segment file");
  released.push_back(item.tag);
}

void Encoder::Impl::drain(std::size_t keep) {
  while (pending.size() > keep) write_oldest();
}

void Encoder::Impl::destroy() noexcept {
  if (!session) return;
  for (auto& [ptr, handle] : registered) fn.nvEncUnregisterResource(session, handle);
  for (auto output : outputs) fn.nvEncDestroyBitstreamBuffer(session, output);
  fn.nvEncDestroyEncoder(session);
  session = nullptr;
}

Encoder::Encoder(const Params& params, std::FILE* out) : impl_(new Impl{.params = params, .out = out}) {
  try {
    impl_->open();
    impl_->configure();
  } catch (...) {
    impl_->destroy();
    delete impl_;
    throw;
  }
}

Encoder::~Encoder() {
  impl_->destroy();
  delete impl_;
}

void Encoder::submit(void* frame, std::size_t pitch_bytes, std::uint64_t tag) {
  Impl& s = *impl_;
  NV_ENC_REGISTERED_PTR reg = s.register_frame(frame, pitch_bytes);
  NV_ENC_MAP_INPUT_RESOURCE map{};
  map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
  map.registeredResource = reg;
  s.check(s.fn.nvEncMapInputResource(s.session, &map), "map frame");

  NV_ENC_PIC_PARAMS pic{};
  pic.version = NV_ENC_PIC_PARAMS_VER;
  pic.inputWidth = std::uint32_t(s.params.width);
  pic.inputHeight = std::uint32_t(s.params.height);
  pic.inputPitch = std::uint32_t(pitch_bytes);
  pic.inputBuffer = map.mappedResource;
  pic.bufferFmt = map.mappedBufferFmt;
  pic.outputBitstream = s.outputs[s.submitted % s.outputs.size()];
  pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
  pic.inputTimeStamp = s.submitted;
  if (s.submitted == 0) pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
  s.pending.push_back({map.mappedResource, pic.outputBitstream, tag});
  ++s.submitted;
  const NVENCSTATUS status = s.fn.nvEncEncodePicture(s.session, &pic);
  if (status != NV_ENC_SUCCESS && status != NV_ENC_ERR_NEED_MORE_INPUT) s.check(status, "encode picture");
  s.drain(std::size_t(in_flight_frames(s.params)));
}

void Encoder::flush() {
  Impl& s = *impl_;
  NV_ENC_PIC_PARAMS eos{};
  eos.version = NV_ENC_PIC_PARAMS_VER;
  eos.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
  s.check(s.fn.nvEncEncodePicture(s.session, &eos), "flush");
  s.drain(0);
}

std::vector<std::uint64_t> Encoder::take_released() { return std::exchange(impl_->released, {}); }

}  // namespace recavsr::finish::nvenc
