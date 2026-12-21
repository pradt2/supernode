#pragma once

#include "core/cuda/heap.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "kernels/attn/muse_glimmer.h"
#include "models/common/model.h"
#include "models/common/graph.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "seppia/engine.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace seppia::models::muse_glimmer {

inline constexpr int k_hidden = 6656;
inline constexpr int k_layers = 52;
inline constexpr int k_q_heads = 32;
inline constexpr int k_kv_heads = 2;
inline constexpr int k_head_dim = 128;
inline constexpr int k_q_dim = k_q_heads * k_head_dim;
inline constexpr int k_kv_dim = k_kv_heads * k_head_dim;
inline constexpr int k_qkvg_rows = k_q_dim + 2 * k_kv_dim + k_q_dim;
inline constexpr int k_gate_offset = k_q_dim + 2 * k_kv_dim;
inline constexpr int k_inter = 19968;
inline constexpr int k_vocab = 202048;
inline constexpr int k_local_window = 2048;
inline constexpr float k_post_norm_eps = 1e-8f;
inline constexpr float k_output_scale = 0.1961161345243454f;
inline constexpr float k_output_softcap = 20.0f;
inline constexpr int k_max_chunk = 256;

struct LayerWeights {
    nn::RmsNorm<__nv_bfloat16, float> attn_norm{};
    nn::RmsNorm<__nv_bfloat16, float> q_norm{};
    nn::RmsNorm<__nv_bfloat16, float> k_norm{};
    nn::RmsNorm<__nv_bfloat16, float> attn_post_norm{};
    nn::RmsNorm<__nv_bfloat16, float> ffn_norm{};
    nn::RmsNorm<__nv_bfloat16, float> ffn_post_norm{};
    nn::Linear qkvg{};
    nn::Linear attn_out{};
    nn::Linear ffn_gate_up{};
    nn::Linear ffn_down{};
};

struct DecodeGraphKey {
    int split_bucket = 1;
    bool operator==(const DecodeGraphKey&) const noexcept = default;
};

struct Weights {
    std::array<LayerWeights, k_layers> layers{};
    weights::Dense embed{};
    weights::Dense unembed{};
    nn::RmsNorm<__nv_bfloat16, float> embed_norm{};
    nn::RmsNorm<__nv_bfloat16, float> final_norm{};
    weights::Policy policy{};
    uint64_t hash = 0;
    cuda::Heap heap;
};

class MuseGlimmerRuntime final : public ModelRuntime {
  public:
    MuseGlimmerRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~MuseGlimmerRuntime() override;

    const ModelConfig& config() const noexcept override { return cfg_.model; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override { return weights_->policy; }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "muse-glimmer"; }
    int vocab_size() const noexcept override { return k_vocab; }
    int max_ctx_tokens() const noexcept override { return cfg_.max_ctx_tokens; }
    kv::Format kv_format() const noexcept override { return kv::Format::bf16; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override;
    std::span<const int> verify_widths() const noexcept override;

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    void bind_drafter(draft::Drafter* drafter) override;
    void finalize_ctx_and_graphs(int fitted_ctx_tokens) override;
    void reset_state() override;
    void set_inputs(std::span<const int32_t> tokens, int position) override;

    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter) override;
    SpecStats run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                               const Sampling& sampling, std::span<const int32_t> stop_ids,
                               const std::function<bool(std::span<const int32_t>)>& on_tokens,
                               CancelToken cancel,
                               std::span<const int32_t> prompt_ids = {}) override;
    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel,
                              std::span<const int32_t> prompt_ids = {}) override;

    std::size_t checkpoint_bytes() const noexcept override { return 0; }
    std::size_t full_rows_bytes(int) const noexcept override { return 0; }
    void save_device_checkpoint() override {}
    void restore_device_checkpoint() override {}
    std::vector<ConstDeviceSpan> park_read_spans(int) const override { return {}; }
    std::vector<DeviceSpan> park_write_spans(int) override { return {}; }
    const float* checkpoint_logits_dev() const noexcept override { return last_logits_; }
    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;

  private:
    void upload_tokens(std::span<const int32_t> tokens);
    bool ensure_cache_capacity(int required_tokens);
    void upload_position(int position);
    int decode_split_bucket(int position) const noexcept;
    const float* forward_tokens(const int32_t* token_ids_dev, int tokens, int pos0,
                                bool emit_logits, bool emit_all_logits = false,
                                uint16_t* taps_out = nullptr);
    void sample_one(const float* logits, const Sampling& sampling,
                    kernels::head::SamplerRng& rng, int32_t& token);

    RuntimeConfig cfg_;
    edit::Plan edit_plan_;
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::array<cuda::DeviceBuffer, k_layers> k_cache_{};
    std::array<cuda::DeviceBuffer, k_layers> v_cache_{};
    std::array<int, k_layers> cache_capacity_{};
    int cache_limit_ = 0;
    cuda::DeviceBuffer scratch_;
    cuda::DeviceBuffer attention_scratch_;
    cuda::DeviceBuffer token_ids_dev_;
    cuda::PinnedHost token_stage_;
    bool profile_decode_enabled_ = false;
    bool profile_verify_enabled_ = false;
    cuda::Event token_copy_done_;
    cuda::DeviceBuffer sample_scratch_;
    cuda::DeviceBuffer sampled_dev_;
    cuda::DeviceBuffer verify_logits_;
    cuda::DeviceBuffer verify_taps_;
    cuda::DeviceBuffer verify_result_;
    cuda::DeviceBuffer prefill_taps_;
    cuda::DeviceBuffer position_dev_;
    cuda::PinnedHost position_stage_;
    cuda::Event position_copy_done_;
    bool position_copy_pending_ = false;
    model::GraphCache<DecodeGraphKey, const float*, 1> decode_graph_;
    const float* decode_logits_ = nullptr;
    bool token_copy_pending_ = false;
    std::vector<int32_t> input_tokens_;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    draft::Drafter* drafter_ = nullptr;
    const uint16_t* last_taps_ = nullptr;
    int input_pos_ = 0;
    int state_length_ = 0;
    float logit_scale_ = k_output_scale;
    float logit_softcap_ = k_output_softcap;
    const float* last_logits_ = nullptr;
};

}  // namespace seppia::models::muse_glimmer

