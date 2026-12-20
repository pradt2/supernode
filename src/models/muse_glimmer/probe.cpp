#include "models/muse_glimmer/probe.h"

#include "models/common/probe_helpers.h"
#include "models/muse_glimmer/prompt_format.h"

namespace seppia::models::muse_glimmer {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("muse-glimmer") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::muse_glimmer_1_5_30b(); }

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    cfg.num_visits = cfg.num_layers;
    cfg.full_attn_interval = 4;
    cfg.sliding_window = gguf_int(file, pfx, "attention.sliding_window", cfg.sliding_window);
    cfg.rope_theta = gguf_float(file, pfx, "rope.freq_base", cfg.rope_theta);
    cfg.rope_theta_swa = gguf_float(file, pfx, "rope.freq_base_swa", cfg.rope_theta);
    cfg.final_logit_softcapping = gguf_float(file, pfx, "final_logit_softcapping", 0.0f);
    cfg.logit_scale = gguf_float(file, pfx, "logit_scale", 1.0f);
    cfg.post_norm_eps = 1e-8f;
    finalize_standard_transformer(nullptr, cfg);
}

}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::muse_glimmer,
        .name = "muse-glimmer",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
    };
    return k_family;
}

}
