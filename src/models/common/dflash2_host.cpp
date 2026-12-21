#include "models/common/dflash2.h"

#include "core/host/check.h"
#include "core/host/checkpoint.h"
#include "core/host/gguf.h"
#include "core/host/os.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace seppia::dflash2 {
namespace {

bool is_dflash2_arch_name(std::string_view arch) noexcept {
    return arch == "DFlash2DraftModel" || arch == "DFlash2BeamDraftModel" ||
           arch == "MiniMaxDFlash2DraftModel";
}

int gguf_int(const gguf::File& file, std::string_view key, int fallback = 0) {
    const auto value = file.kv_i64(key);
    if (!value) return fallback;
    if (*value < 0 || *value > INT32_MAX) {
        throw std::runtime_error("dflash2: invalid GGUF integer metadata " + std::string(key));
    }
    return static_cast<int>(*value);
}

float gguf_float(const gguf::File& file, std::string_view key, float fallback) {
    return static_cast<float>(file.kv_f64(key).value_or(static_cast<double>(fallback)));
}

int gguf_mask_token(const gguf::File& file, int vocab) {
    for (const std::string_view key : {"tokenizer.ggml.mask_token_id", "dflash.mask_token_id"}) {
        if (const auto id = file.kv_i64(key); id && *id >= 0 && *id < vocab) {
            return static_cast<int>(*id);
        }
    }
    if (const auto* tokens = file.kv_string_array("tokenizer.ggml.tokens")) {
        for (const std::string_view candidate : {"<|mask|>", "<|mask_token|>", "<|dflash_mask|>"}) {
            const auto it = std::find(tokens->begin(), tokens->end(), candidate);
            if (it != tokens->end()) return static_cast<int>(it - tokens->begin());
        }
    }
    // The exported Muse Glimmer DFlash2 checkpoint uses this tokenizer mask id.
    return 201818;
}

Config parse_gguf_config(const gguf::File& file) {
    const std::string_view arch = file.kv_string("general.architecture").value_or("");
    if (arch != "dflash") throw std::invalid_argument("dflash2: GGUF architecture is not dflash");
    Config cfg{};
    cfg.num_layers = gguf_int(file, "dflash.block_count");
    cfg.hidden_size = gguf_int(file, "dflash.embedding_length");
    cfg.intermediate_size = gguf_int(file, "dflash.feed_forward_length");
    cfg.num_attention_heads = gguf_int(file, "dflash.attention.head_count");
    cfg.num_kv_heads = gguf_int(file, "dflash.attention.head_count_kv", cfg.num_attention_heads);
    cfg.head_dim = gguf_int(file, "dflash.attention.key_length",
                            cfg.num_attention_heads > 0
                                ? cfg.hidden_size / cfg.num_attention_heads
                                : 0);
    cfg.vocab_size = gguf_int(file, "dflash.vocab_size", 0);
    if (cfg.vocab_size <= 0) {
        if (const auto* tokens = file.kv_string_array("tokenizer.ggml.tokens")) {
            cfg.vocab_size = static_cast<int>(tokens->size());
        }
    }
    if (cfg.vocab_size <= 0) cfg.vocab_size = 202048;
    cfg.block_size = gguf_int(file, "dflash.block_size", 8);
    cfg.mask_token_id = gguf_mask_token(file, cfg.vocab_size);
    cfg.conv_kernel_size = gguf_int(file, "dflash.conv_kernel_size");
    cfg.conv_group_size = gguf_int(file, "dflash.conv_group_size");
    cfg.selector_rank = gguf_int(file, "dflash.selector_rank");
    cfg.selector_top_k = gguf_int(file, "dflash.selector_top_k", 16);
    cfg.num_target_layers = cfg.num_layers;
    cfg.sliding_window = gguf_int(file, "dflash.attention.sliding_window");
    cfg.use_sliding_window = cfg.sliding_window > 0;
    cfg.is_causal = file.kv_bool("dflash.attention.causal").value_or(false);
    cfg.rms_norm_eps = gguf_float(file, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.rope_theta = gguf_float(file, "dflash.rope.freq_base", 10000.0f);
    if (const auto* layers = file.kv_i32_array("dflash.target_layers")) {
        cfg.target_layer_ids.assign(layers->begin(), layers->end());
    }
    if (cfg.target_layer_ids.empty()) {
        for (int i = 0; i < cfg.num_layers; ++i) cfg.target_layer_ids.push_back(i);
    }
    cfg.validate();
    return cfg;
}

template <class T>
T json_opt(const nlohmann::json& obj, const char* key, T fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return fallback;
    return it->get<T>();
}

}

int Config::effective_ring_slots(int max_ctx_tokens) const noexcept {
    const int base = std::max(max_ctx_tokens, block_size);
    if (use_sliding_window && sliding_window > 0) return sliding_window;
    return base;
}

void Config::validate() const {
    SEPPIA_CHECK(hidden_size > 0 && (hidden_size % 8) == 0,
                 "dflash2: hidden_size must be positive and divisible by 8");
    SEPPIA_CHECK(intermediate_size > 0, "dflash2: intermediate_size must be positive");
    SEPPIA_CHECK(num_layers > 0, "dflash2: num_layers must be positive");
    SEPPIA_CHECK(num_attention_heads > 0 && num_kv_heads > 0 &&
                     (num_attention_heads % num_kv_heads) == 0,
                 "dflash2: invalid attention head counts");
    SEPPIA_CHECK(head_dim == 64 || head_dim == 128,
                 "dflash2: head_dim must be 64 or 128");
    SEPPIA_CHECK(vocab_size > 0, "dflash2: vocab_size must be positive");
    SEPPIA_CHECK(block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2: block_size out of supported range [2, 16]");
    SEPPIA_CHECK(mask_token_id >= 0 && mask_token_id < vocab_size,
                 "dflash2: mask_token_id out of vocab range");
    SEPPIA_CHECK(rms_norm_eps > 0.0f, "dflash2: rms_norm_eps must be positive");
    SEPPIA_CHECK(rope_theta > 1.0f, "dflash2: rope_theta must be > 1");
    SEPPIA_CHECK(!target_layer_ids.empty(), "dflash2: target_layer_ids must not be empty");
    if (conv_kernel_size > 0) {
        SEPPIA_CHECK(conv_kernel_size <= k_max_conv_taps,
                     "dflash2: conv_kernel_size exceeds max supported taps");
        SEPPIA_CHECK(conv_group_size > 0 && (hidden_size % conv_group_size) == 0,
                     "dflash2: conv_group_size must divide hidden_size");
    }
    SEPPIA_CHECK(selector_rank > 0 && selector_rank <= k_max_selector_rank,
                 "dflash2: selector_rank out of supported range");
    SEPPIA_CHECK(selector_top_k >= 1 && selector_top_k <= k_max_top_k,
                 "dflash2: selector_top_k out of supported range");
}

Config parse_config_json(std::string_view json_text) {
    const nlohmann::json j = nlohmann::json::parse(json_text.begin(), json_text.end());
    Config cfg{};
    cfg.hidden_size = j.at("hidden_size").get<int>();
    cfg.intermediate_size = j.at("intermediate_size").get<int>();
    cfg.num_layers = j.at("num_hidden_layers").get<int>();
    cfg.num_attention_heads = j.at("num_attention_heads").get<int>();
    cfg.num_kv_heads = json_opt<int>(j, "num_key_value_heads", cfg.num_attention_heads);
    cfg.head_dim =
        json_opt<int>(j, "head_dim", cfg.hidden_size / std::max(cfg.num_attention_heads, 1));
    cfg.vocab_size = j.at("vocab_size").get<int>();
    cfg.num_target_layers = json_opt<int>(j, "num_target_layers", 0);
    cfg.sliding_window = json_opt<int>(j, "sliding_window", 0);
    cfg.use_sliding_window = json_opt<bool>(j, "use_sliding_window", cfg.sliding_window > 0);
    cfg.is_causal = json_opt<bool>(j, "is_causal", false);
    cfg.rms_norm_eps = json_opt<float>(j, "rms_norm_eps", 1e-6f);

    if (j.contains("rope_parameters") && j["rope_parameters"].is_object() &&
        j["rope_parameters"].contains("rope_theta") &&
        !j["rope_parameters"]["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_parameters"]["rope_theta"].get<float>();
    } else if (j.contains("rope_theta") && !j["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_theta"].get<float>();
    }

    const nlohmann::json& dc = j.at("dflash_config");
    cfg.block_size = json_opt<int>(dc, "block_size", json_opt<int>(j, "block_size", 8));
    cfg.mask_token_id = dc.at("mask_token_id").get<int32_t>();
    cfg.conv_kernel_size = json_opt<int>(dc, "conv_kernel_size", 0);
    cfg.conv_group_size = json_opt<int>(dc, "conv_group_size", 0);
    cfg.selector_rank = json_opt<int>(dc, "selector_rank", 0);
    cfg.selector_top_k = json_opt<int>(dc, "selector_top_k", 16);
    cfg.final_logit_softcapping = json_opt<float>(dc, "final_logit_softcapping", 0.0f);
    cfg.output_multiplier = json_opt<float>(dc, "output_multiplier", 1.0f);
    cfg.shift_label = json_opt<bool>(dc, "shift_label", false);
    cfg.valid_vocab_size = json_opt<int>(dc, "valid_vocab_size", 0);
    if (cfg.num_target_layers == 0) {
        cfg.num_target_layers = json_opt<int>(dc, "num_target_layers", 0);
    }
    const std::string mode =
        json_opt<std::string>(dc, "selector_softcap_mode", std::string("before_correction"));
    if (mode == "after_correction") {
        cfg.softcap_mode = SoftcapMode::after_correction;
    } else if (mode == "before_correction") {
        cfg.softcap_mode = SoftcapMode::before_correction;
    } else {
        throw std::invalid_argument("dflash2: unknown selector_softcap_mode: " + mode);
    }
    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
        cfg.target_layer_ids = dc["target_layer_ids"].get<std::vector<int>>();
    }
    cfg.validate();
    return cfg;
}

Config load_config(const std::filesystem::path& checkpoint_dir) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(checkpoint_dir, ec)) {
        checkpoint::Bundle bundle(checkpoint_dir);
        if (bundle.container() == weights::Container::gguf && bundle.gguf() != nullptr) {
            return parse_gguf_config(*bundle.gguf());
        }
    }
    return parse_config_json(os::read_text(checkpoint_dir / "config.json"));
}

std::optional<std::filesystem::path> resolve_checkpoint_dir(const std::filesystem::path& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) return std::nullopt;
    if (std::filesystem::is_regular_file(path, ec)) {
        if (path.extension() == ".gguf") {
            try {
                checkpoint::Bundle bundle(path);
                if (bundle.container() == weights::Container::gguf && bundle.gguf() != nullptr &&
                    bundle.gguf()->kv_string("general.architecture").value_or("") == "dflash") {
                    return path;
                }
            } catch (...) {
            }
        } else if (path.filename() == "config.json") {
            const std::filesystem::path dir = path.parent_path();
            if (!dir.empty() && std::filesystem::is_regular_file(dir / "config.json", ec)) {
                return dir;
            }
        }
        return std::nullopt;
    }
    if (!std::filesystem::is_directory(path, ec)) return std::nullopt;
    if (!std::filesystem::is_regular_file(path / "config.json", ec)) return std::nullopt;
    return path;
}

bool is_dflash2_checkpoint(const std::filesystem::path& path) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(path, ec) && path.extension() == ".gguf") {
        try {
            checkpoint::Bundle bundle(path);
            return bundle.container() == weights::Container::gguf && bundle.gguf() != nullptr &&
                   bundle.gguf()->kv_string("general.architecture").value_or("") == "dflash";
        } catch (...) {
            return false;
        }
    }
    const auto dir = resolve_checkpoint_dir(path);
    if (!dir.has_value()) return false;
    try {
        const nlohmann::json j = nlohmann::json::parse(os::read_text(*dir / "config.json"));
        if (j.contains("architectures") && j["architectures"].is_array()) {
            for (const auto& a : j["architectures"]) {
                if (a.is_string() && is_dflash2_arch_name(a.get<std::string>())) return true;
            }
        }
        if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
            const auto& dc = j["dflash_config"];
            if (json_opt<int>(dc, "selector_rank", 0) > 0) return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

}
