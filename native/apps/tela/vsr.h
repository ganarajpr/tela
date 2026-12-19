#pragma once

#include <string>
#include <vector>

namespace tela::cli::vsr {

// tela vsr --in <video> -o <out.mp4> [--scale 3] [--fps48] [--hdr] [--seed n] [--quant int8|bf16] [--frames n]
int run(const std::vector<std::string>& args);

}
