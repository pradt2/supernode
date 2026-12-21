#include "models/muse_glimmer/internal.h"

#include "core/cuda/check.h"
#include "core/cuda/uploader.h"
#include "core/host/check.h"
#include "core/host/os.h"
#include "core/host/checkpoint.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "models/common/registry.h"
#include "models/common/spec_helpers.h"
#include "models/common/graph.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

namespace dense = kernels::dense;
namespace head = kernels::head;
constexpr int k_min_decode_splits = 32;

int decode_splits_for_active(int active) noexcept {
    const int needed = std::max(1, (active + 63) / 64);
    const int target = std::max(k_min_decode_splits, needed);
    int bucket = 1;
    while (bucket < target && bucket < 128) bucket <<= 1;
    while (bucket > active && bucket > 1) bucket >>= 1;
    return bucket;
}

std::filesystem::path resolve_gguf_path(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (fs::is_regular_file(path)) return path;
    if (!fs::is_directory(path)) {
        throw std::runtime_error("muse-glimmer: model path is not a file or directory");
    }
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
            files.push_back(entry.path());
        }
    }
    if (files.size() != 1) {
        throw std::runtime_error("muse-glimmer: expected one GGUF in model directory");
    }
    return files.front();
}

const checkpoint::TensorInfo& require_q4k(const checkpoint::Bundle& bundle,
                                           std::string_view name, int rows, int cols) {
    const checkpoint::TensorInfo& t = bundle.require(name);
    SEPPIA_CHECK(t.storage == weights::Storage::q4_k,
                 "muse-glimmer: expected Q4_K tensor " + std::string(name));
    SEPPIA_CHECK(t.shape.size() == 2 && t.shape[0] == cols && t.shape[1] == rows,
                 "muse-glimmer: tensor shape mismatch for " + std::string(name));
    const std::size_t need = weights::storage_bytes(t.storage, static_cast<std::size_t>(cols),
                                                    static_cast<std::size_t>(rows)).value_or(0);
    SEPPIA_CHECK(need == t.bytes, "muse-glimmer: quant byte size mismatch for " + std::string(name));
    return t;
}

void queue_upload(cuda::Uploader& uploader, const checkpoint::TensorInfo& t, void* dst,
                  Stream stream) {
    const cuda::UploadSlice slice{t.mapped, t.file_offset, t.bytes, dst,
                                  t.mapped == nullptr ? t.data : nullptr};
    uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
}

weights::Dense load_q4k(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                         cuda::Heap& heap, Stream stream, std::string_view name,
                         int rows, int cols) {
    const checkpoint::TensorInfo& t = require_q4k(bundle, name, rows, cols);
    void* data = heap.alloc(t.bytes, 256);
    queue_upload(uploader, t, data, stream);
    return weights::Dense{.data = data, .rows = rows, .cols = cols,
                          .format = weights::DenseFormat::q4_k};
}

weights::Dense load_q4k_stacked(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                                 cuda::Heap& heap, Stream stream,
                                 std::span<const std::pair<std::string, int>> parts,
                                 int cols, int total_rows) {
    std::vector<const checkpoint::TensorInfo*> tensors;
    tensors.reserve(parts.size());
    std::size_t total_bytes = 0;
    for (const auto& [name, rows] : parts) {
        const auto& t = require_q4k(bundle, name, rows, cols);
        tensors.push_back(&t);
        total_bytes += t.bytes;
    }
    std::vector<cuda::UploadSlice> slices;
    slices.reserve(tensors.size());
    std::size_t offset = 0;
    void* raw = heap.alloc(total_bytes, 256);
    for (const checkpoint::TensorInfo* t : tensors) {
        slices.push_back(cuda::UploadSlice{t->mapped, t->file_offset, t->bytes,
                                           static_cast<std::byte*>(raw) + offset,
                                           t->mapped == nullptr ? t->data : nullptr});
        offset += t->bytes;
    }
    uploader.upload(slices, stream);
    return weights::Dense{.data = raw, .rows = total_rows, .cols = cols,
                          .format = weights::DenseFormat::q4_k};
}

const float* load_f32(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                      cuda::Heap& heap, Stream stream, std::string_view name, int count) {
    const std::vector<float> vals = bundle.read_f32(name);
    SEPPIA_CHECK(static_cast<int>(vals.size()) == count,
                 "muse-glimmer: norm shape mismatch for " + std::string(name));
    auto* data = static_cast<float*>(heap.alloc(static_cast<std::size_t>(count) * sizeof(float), 256));
    const cuda::UploadSlice slice{nullptr, 0, static_cast<std::size_t>(count) * sizeof(float), data,
                                  reinterpret_cast<const std::byte*>(vals.data())};
    uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
    return data;
}

nn::Linear make_linear(weights::Dense w, const RuntimeConfig& cfg) {
    nn::Linear out{};
    out.w = w;
    out.facts = &cfg.facts;
    out.paths = &cfg.profile.precision.paths;
    out.chunk_rows = k_max_chunk;
    return out;
}

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, Stream stream,
                                      float& logit_scale, float& softcap) {
    const std::filesystem::path path = resolve_gguf_path(cfg.model_path);
    checkpoint::Bundle bundle(path);
    SEPPIA_CHECK(bundle.container() == weights::Container::gguf && bundle.gguf() != nullptr,
                 "muse-glimmer: only GGUF checkpoints are supported");
    const gguf::File& gguf = *bundle.gguf();
    SEPPIA_CHECK(gguf.kv_string("general.architecture").value_or("") == "muse-glimmer",
                 "muse-glimmer: GGUF architecture is not muse-glimmer");
    logit_scale = static_cast<float>(gguf.kv_f64("muse-glimmer.logit_scale").value_or(k_output_scale));
    softcap = static_cast<float>(gguf.kv_f64("muse-glimmer.final_logit_softcapping")
                                     .value_or(k_output_softcap));

    auto out = std::make_unique<Weights>();
    cuda::Uploader uploader;
    const int hidden = cfg.model.hidden;
    const int inter = cfg.model.inter_size;
    const int vocab = cfg.model.vocab_size;
    const int q_dim = cfg.model.q_heads * cfg.model.head_dim;
    const int kv_dim = cfg.model.kv_heads * cfg.model.head_dim;
    SEPPIA_CHECK(hidden == k_hidden && cfg.model.num_layers == k_layers &&
                     cfg.model.q_heads == k_q_heads && cfg.model.kv_heads == k_kv_heads &&
                     cfg.model.head_dim == k_head_dim && inter == k_inter && vocab == k_vocab,
                 "muse-glimmer: unsupported dense model geometry");
    SEPPIA_CHECK(q_dim == k_q_dim && kv_dim == k_kv_dim,
                 "muse-glimmer: invalid Q/K/V dimensions");

    out->embed = load_q4k(bundle, uploader, out->heap, stream, "token_embd.weight",
                          vocab, hidden);
    out->unembed = load_q4k(bundle, uploader, out->heap, stream, "output.weight",
                            vocab, hidden);
    out->embed_norm = nn::RmsNorm<__nv_bfloat16, float>{nullptr, cfg.model.rms_norm_eps};
    out->final_norm = nn::RmsNorm<__nv_bfloat16, float>{
        load_f32(bundle, uploader, out->heap, stream, "output_norm.weight", hidden),
        cfg.model.rms_norm_eps};

    for (int i = 0; i < k_layers; ++i) {
        const std::string pfx = "blk." + std::to_string(i) + ".";
        LayerWeights& lw = out->layers[static_cast<std::size_t>(i)];

        lw.attn_norm = nn::RmsNorm<__nv_bfloat16, float>{
            load_f32(bundle, uploader, out->heap, stream, pfx + "attn_norm.weight", hidden),
            cfg.model.rms_norm_eps};
        lw.q_norm = nn::RmsNorm<__nv_bfloat16, float>{
            load_f32(bundle, uploader, out->heap, stream, pfx + "attn_q_norm.weight", k_head_dim),
            cfg.model.rms_norm_eps};
        lw.k_norm = nn::RmsNorm<__nv_bfloat16, float>{
            load_f32(bundle, uploader, out->heap, stream, pfx + "attn_k_norm.weight", k_head_dim),
            cfg.model.rms_norm_eps};
        lw.attn_post_norm = nn::RmsNorm<__nv_bfloat16, float>{
            load_f32(bundle, uploader, out->heap, stream, pfx + "post_attention_norm.weight", hidden),
            k_post_norm_eps};
        lw.ffn_norm = nn::RmsNorm<__nv_bfloat16, float>{
            load_f32(bundle, uploader, out->heap, stream, pfx + "ffn_norm.weight", hidden),
            cfg.model.rms_norm_eps};
        lw.ffn_post_norm = nn::RmsNorm<__nv_bfloat16, float>{
            load_f32(bundle, uploader, out->heap, stream, pfx + "post_ffw_norm.weight", hidden),
            k_post_norm_eps};

        const std::array<std::pair<std::string, int>, 4> qkvg_parts{{
            {pfx + "attn_q.weight", q_dim},
            {pfx + "attn_k.weight", kv_dim},
            {pfx + "attn_v.weight", kv_dim},
            {pfx + "attn_gate.weight", q_dim},
        }};
        const std::array<std::pair<std::string, int>, 2> ffn_parts{{
            {pfx + "ffn_gate.weight", inter},
            {pfx + "ffn_up.weight", inter},
        }};
        lw.qkvg = make_linear(load_q4k_stacked(bundle, uploader, out->heap, stream,
                                                qkvg_parts, hidden, k_qkvg_rows), cfg);
        lw.attn_out = make_linear(load_q4k(bundle, uploader, out->heap, stream,
                                            pfx + "attn_output.weight", hidden, q_dim), cfg);
        lw.ffn_gate_up = make_linear(load_q4k_stacked(bundle, uploader, out->heap, stream,
                                                       ffn_parts, hidden, 2 * inter), cfg);
        lw.ffn_down = make_linear(load_q4k(bundle, uploader, out->heap, stream,
                                            pfx + "ffn_down.weight", hidden, inter), cfg);
    }
    uploader.drain();
    cuda::sync_setup(stream);

    const uint64_t path_hash = static_cast<uint64_t>(std::hash<std::string>{}(path.string()));
    out->hash = path_hash ^ static_cast<uint64_t>(std::filesystem::file_size(path));
    return out;
}

bool is_global_layer(int layer) noexcept { return ((layer + 1) % 4) == 0; }

constexpr std::array<int, 16> k_verify_widths{1,  2,  3,  4,  5,  6,  7,  8,
                                               9,  10, 11, 12, 13, 14, 15, 16};

}  // namespace

MuseGlimmerRuntime::MuseGlimmerRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)) {
    if (edit_plan_.is_active()) {
        throw std::invalid_argument("muse-glimmer: model editing is not implemented");
    }
    if (cfg_.model.hidden == 0) cfg_.model = ModelConfig::muse_glimmer_1_5_30b();
    if (cfg_.max_ctx_tokens < 16 || cfg_.max_ctx_tokens > cfg_.cap_ctx_tokens) {
        throw std::invalid_argument("muse-glimmer: max context is outside its configured cap");
    }
    if (cfg_.cap_ctx_tokens > 1048576) {
        throw std::invalid_argument("muse-glimmer: context exceeds the model's trained length");
    }

    weights_ = load_weights(cfg_, stream_.get(), logit_scale_, logit_softcap_);
}

MuseGlimmerRuntime::~MuseGlimmerRuntime() {
    cuda::drain_teardown(stream_.get());
}

draft::SharedWeights MuseGlimmerRuntime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->embed;
        sw.unembed = weights_->unembed;
        sw.valid_vocab_size = k_vocab;
    }
    return sw;
}

void MuseGlimmerRuntime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    tap_slot_.assign(k_layers, -1);
    num_taps_ = 0;
    last_taps_ = nullptr;
    if (drafter_ == nullptr) return;
    if (!drafter_->has_taps()) {
        throw std::invalid_argument("muse-glimmer: DFlash2 requires target layer taps");
    }
    const std::span<const int> ids = drafter_->requested_tap_layers();
    if (ids.empty()) {
        throw std::invalid_argument("muse-glimmer: drafter did not specify target tap layers");
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int layer = ids[i];
        SEPPIA_CHECK(layer >= 0 && layer < k_layers,
                     "muse-glimmer: drafter tap layer is out of range");
        SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer)] < 0,
                     "muse-glimmer: drafter tap layer is duplicated");
        tap_slot_[static_cast<std::size_t>(layer)] = static_cast<int>(i);
    }
    num_taps_ = static_cast<int>(ids.size());
}

bool MuseGlimmerRuntime::has_width(int m) const noexcept {
    return m >= 1 && m <= (drafter_ != nullptr ? static_cast<int>(k_verify_widths.size()) : 1);
}

std::span<const int> MuseGlimmerRuntime::verify_widths() const noexcept {
    return drafter_ != nullptr ? std::span<const int>(k_verify_widths) : std::span<const int>{};
}

void MuseGlimmerRuntime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    SEPPIA_CHECK(fitted_ctx_tokens >= 16 && fitted_ctx_tokens <= cfg_.cap_ctx_tokens,
                 "muse-glimmer: fitted context is out of range");
    cfg_.max_ctx_tokens = fitted_ctx_tokens;

    // Prefill's dense fallback dequantizes the largest Q4_K FFN matrix to BF16.
    scratch_ = cuda::DeviceBuffer(std::size_t{1} << 30);
    const std::size_t attn_need = kernels::attn::muse_attention_scratch_bytes(
        k_max_chunk, 1, k_q_heads, k_head_dim);
    attention_scratch_ = cuda::DeviceBuffer(attn_need);
    token_ids_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_max_chunk) * sizeof(int32_t));
    const std::size_t token_stage_bytes = static_cast<std::size_t>(k_max_chunk) * sizeof(int32_t);
    auto token_stage = cuda::try_pin(token_stage_bytes);
    token_stage_ = token_stage ? std::move(*token_stage)
                               : cuda::PinnedHost::unpinned(token_stage_bytes);
    token_copy_done_ = cuda::Event::create();
    const auto sample_bytes = head::workspace_bytes(1);
    sample_scratch_ = cuda::DeviceBuffer(sample_bytes.scratch_bytes + sample_bytes.counter_bytes);
    sampled_dev_ = cuda::DeviceBuffer(sizeof(int32_t));
    if (drafter_ != nullptr) {
        const std::size_t tap_row_bytes =
            static_cast<std::size_t>(num_taps_) * k_hidden * sizeof(__nv_bfloat16);
        verify_logits_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_verify_widths.back()) *
                                            k_vocab * sizeof(float));
        verify_taps_ =
            cuda::DeviceBuffer(static_cast<std::size_t>(k_verify_widths.back()) * tap_row_bytes);
        prefill_taps_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_max_chunk) * tap_row_bytes);
        verify_result_ = cuda::DeviceBuffer(sizeof(kernels::head::AcceptResult));
    }
    position_dev_ = cuda::DeviceBuffer(sizeof(int32_t));
    auto position_stage = cuda::try_pin(sizeof(int32_t));
    position_stage_ = position_stage ? std::move(*position_stage)
                                     : cuda::PinnedHost::unpinned(sizeof(int32_t));
    position_copy_done_ = cuda::Event::create();
    profile_decode_enabled_ = !os::env_var("SEPPIA_MUSE_PROFILE").empty();
    profile_verify_enabled_ = !os::env_var("SEPPIA_MUSE_PROFILE_VERIFY").empty();
    kernels::dense::q8_1_prewarm_scratch(stream_.get());

    cache_limit_ = fitted_ctx_tokens;
    for (int il = 0; il < k_layers; ++il) {
        const int cap = is_global_layer(il) ? fitted_ctx_tokens
                                             : std::min(k_local_window, fitted_ctx_tokens);
        cache_capacity_[static_cast<std::size_t>(il)] = cap;
        const std::size_t bytes = static_cast<std::size_t>(cap) * k_kv_heads * k_head_dim *
                                  sizeof(__nv_bfloat16);
        k_cache_[static_cast<std::size_t>(il)] = cuda::DeviceBuffer(bytes);
        v_cache_[static_cast<std::size_t>(il)] = cuda::DeviceBuffer(bytes);
        k_cache_[static_cast<std::size_t>(il)].zero_async(stream_.get());
        v_cache_[static_cast<std::size_t>(il)].zero_async(stream_.get());
    }
    state_length_ = 0;
    last_logits_ = nullptr;
    cuda::sync_setup(stream_.get());
}

void MuseGlimmerRuntime::reset_state() {
    state_length_ = 0;
    last_logits_ = nullptr;
    last_taps_ = nullptr;
    decode_logits_ = nullptr;
    if (drafter_ != nullptr) drafter_->reset(stream_.get());
}

void MuseGlimmerRuntime::set_inputs(std::span<const int32_t> tokens, int position) {
    if (tokens.empty() || tokens.size() > static_cast<std::size_t>(k_max_chunk)) {
        throw std::invalid_argument("muse-glimmer: set_inputs expects 1..256 tokens");
    }
    input_tokens_.assign(tokens.begin(), tokens.end());
    input_pos_ = position;
}

void MuseGlimmerRuntime::upload_tokens(std::span<const int32_t> tokens) {
    SEPPIA_CHECK(token_ids_dev_ && token_stage_ && tokens.size() <= static_cast<std::size_t>(k_max_chunk),
                 "muse-glimmer: token upload exceeds prefill workspace");
    if (token_copy_pending_) {
        token_copy_done_.sync();
        token_copy_pending_ = false;
    }
    const std::size_t bytes = tokens.size_bytes();
    std::memcpy(token_stage_.data(), tokens.data(), bytes);
    CUDA_CHECK(cudaMemcpyAsync(token_ids_dev_.data(), token_stage_.data(), bytes,
                               cudaMemcpyHostToDevice, stream_.get()));
    token_copy_done_.record(stream_.get());
    token_copy_pending_ = true;
}

bool MuseGlimmerRuntime::ensure_cache_capacity(int required_tokens) {
    bool changed = false;
    SEPPIA_CHECK(required_tokens >= 0 && required_tokens <= cache_limit_,
                 "muse-glimmer: cache growth exceeds configured context");
    for (int il = 0; il < k_layers; ++il) {
        if (!is_global_layer(il)) continue;
        const std::size_t index = static_cast<std::size_t>(il);
        const int old_cap = cache_capacity_[index];
        if (required_tokens <= old_cap) continue;
        const int new_cap = std::min(cache_limit_,
                                     std::max(required_tokens, std::max(4096, old_cap * 2)));
        const std::size_t old_bytes = static_cast<std::size_t>(old_cap) * k_kv_heads * k_head_dim *
                                      sizeof(__nv_bfloat16);
        const std::size_t new_bytes = static_cast<std::size_t>(new_cap) * k_kv_heads * k_head_dim *
                                      sizeof(__nv_bfloat16);
        cuda::DeviceBuffer new_k(new_bytes);
        cuda::DeviceBuffer new_v(new_bytes);
        CUDA_CHECK(cudaMemcpyAsync(new_k.data(), k_cache_[index].data(), old_bytes,
                                   cudaMemcpyDeviceToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(new_v.data(), v_cache_[index].data(), old_bytes,
                                   cudaMemcpyDeviceToDevice, stream_.get()));
        cuda::sync_setup(stream_.get());
        k_cache_[index] = std::move(new_k);
        v_cache_[index] = std::move(new_v);
        cache_capacity_[index] = new_cap;
        changed = true;
    }
    if (changed) decode_graph_.clear();
    return changed;
}

void MuseGlimmerRuntime::upload_position(int position) {
    if (position_copy_pending_) {
        CUDA_CHECK(cudaEventSynchronize(position_copy_done_.get()));
        position_copy_pending_ = false;
    }
    std::memcpy(position_stage_.data(), &position, sizeof(position));
    CUDA_CHECK(cudaMemcpyAsync(position_dev_.data(), position_stage_.data(), sizeof(position),
                               cudaMemcpyHostToDevice, stream_.get()));
    position_copy_done_.record(stream_.get());
    position_copy_pending_ = true;
}

int MuseGlimmerRuntime::decode_split_bucket(int position) const noexcept {
    int bucket = 1;
    for (int il = 0; il < k_layers; ++il) {
        const int cap = cache_capacity_[static_cast<std::size_t>(il)];
        const int active = std::min(cap, position + 1);
        bucket = std::max(bucket, decode_splits_for_active(active));
    }
    return bucket;
}

const float* MuseGlimmerRuntime::forward_tokens(const int32_t* token_ids_dev, int tokens, int pos0,
                                                bool emit_logits, bool emit_all_logits,
                                                uint16_t* taps_out) {
    SEPPIA_CHECK(tokens > 0 && tokens <= k_max_chunk && token_ids_dev != nullptr,
                 "muse-glimmer: invalid forward token batch");
    SEPPIA_CHECK(pos0 >= 0 && pos0 + tokens <= cfg_.max_ctx_tokens,
                 "muse-glimmer: forward exceeds configured context");
    ensure_cache_capacity(pos0 + tokens);
    nn::Ctx c = nn::Ctx::over(scratch_.data(), scratch_.bytes(), stream_.get());

    nn::Embedding embed{weights_->embed, nullptr, &cfg_.profile.precision.paths,
                        cfg_.model.rms_norm_eps};
    auto h_raw = embed(c, token_ids_dev, tokens);
    auto h = weights_->embed_norm(c, h_raw);
    auto hnext = c.alloc<__nv_bfloat16>(tokens, k_hidden);
    SEPPIA_CHECK(
        !emit_all_logits || (tokens <= static_cast<int>(k_verify_widths.size()) && verify_logits_),
        "muse-glimmer: invalid verification logit request");
    SEPPIA_CHECK(taps_out == nullptr || (num_taps_ > 0 && tap_slot_.size() == k_layers),
                 "muse-glimmer: invalid tap output buffer");
    struct StageEvents { cudaEvent_t start = nullptr; cudaEvent_t stop = nullptr; };
    static bool verify_profile_done = false;
    const bool profile_decode = tokens == 1 && profile_decode_enabled_;
    const bool profile_verify =
        tokens > 1 && emit_all_logits && !verify_profile_done && profile_verify_enabled_;
    if (profile_verify) verify_profile_done = true;
    const bool profile = emit_logits && (profile_decode || profile_verify);
    std::vector<std::array<StageEvents, 6>> profile_events;
    cudaEvent_t head_start = nullptr;
    cudaEvent_t head_stop = nullptr;
    if (profile) {
        profile_events.resize(k_layers);
        for (auto& layer_events : profile_events) {
            for (auto& event : layer_events) {
                CUDA_CHECK(cudaEventCreate(&event.start));
                CUDA_CHECK(cudaEventCreate(&event.stop));
            }
        }
        CUDA_CHECK(cudaEventCreate(&head_start));
        CUDA_CHECK(cudaEventCreate(&head_stop));
    }
    auto record_profile = [&](int il, int stage, bool start) {
        if (profile) CUDA_CHECK(cudaEventRecord(start ? profile_events[il][stage].start
                                                       : profile_events[il][stage].stop,
                                                stream_.get()));
    };

    for (int il = 0; il < k_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        auto layer_scope = c.scope();

        record_profile(il, 0, true);
        auto xn = lw.attn_norm(c, h);
        auto qkvg = lw.qkvg(c, xn);
        record_profile(il, 0, false);
        const int cap = cache_capacity_[static_cast<std::size_t>(il)];
        record_profile(il, 1, true);
        kernels::attn::muse_prepare_qkv(
            qkvg.data, tokens, k_qkvg_rows, k_q_heads, k_kv_heads, k_head_dim, k_q_dim, k_kv_dim,
            k_gate_offset, lw.q_norm.weight, lw.k_norm.weight, cfg_.model.rms_norm_eps,
            cfg_.model.rope_theta, static_cast<const int*>(position_dev_.data()), static_cast<__nv_bfloat16*>(k_cache_[static_cast<std::size_t>(il)].data()),
            static_cast<__nv_bfloat16*>(v_cache_[static_cast<std::size_t>(il)].data()), cap,
            stream_.get());

        int splits = 1;
        if (tokens == 1) {
            splits = decode_splits_for_active(std::min(cap, pos0 + 1));
        }
        const std::size_t attn_bytes = kernels::attn::muse_attention_scratch_bytes(
            tokens, splits, k_q_heads, k_head_dim);
        SEPPIA_CHECK(attn_bytes <= attention_scratch_.bytes(),
                     "muse-glimmer: attention scratch exceeds reserved space");
        auto attn_out = c.alloc<__nv_bfloat16>(tokens, k_q_dim);
        const bool local = !is_global_layer(il);
        kernels::attn::muse_attention(
            qkvg.data, k_qkvg_rows, k_q_dim, k_kv_dim, k_gate_offset, tokens,
            static_cast<const int*>(position_dev_.data()),
            k_kv_heads, k_q_heads, k_head_dim, local ? k_local_window : 0,
            static_cast<const __nv_bfloat16*>(k_cache_[static_cast<std::size_t>(il)].data()),
            static_cast<const __nv_bfloat16*>(v_cache_[static_cast<std::size_t>(il)].data()),
            cap, splits, attention_scratch_.data(), attention_scratch_.bytes(), attn_out.data,
            stream_.get());
        if (tokens != 1) {
            kernels::attn::muse_commit_kv(
                qkvg.data, tokens, k_qkvg_rows, k_q_heads, k_kv_heads, k_head_dim, k_q_dim,
                k_kv_dim, static_cast<const int*>(position_dev_.data()),
                static_cast<__nv_bfloat16*>(k_cache_[static_cast<std::size_t>(il)].data()),
                static_cast<__nv_bfloat16*>(v_cache_[static_cast<std::size_t>(il)].data()), cap,
                stream_.get());
        }
        record_profile(il, 1, false);

        record_profile(il, 2, true);
        auto attn = lw.attn_out(c, attn_out);
        auto post_attn = lw.attn_post_norm(c, attn);
        kernels::norm::add_inplace(post_attn.data, h.data,
                                   static_cast<std::size_t>(tokens) * k_hidden, stream_.get());

        auto ffn_in = lw.ffn_norm(c, post_attn);
        record_profile(il, 2, false);
        record_profile(il, 3, true);
        auto act = c.alloc<__nv_bfloat16>(tokens, k_inter);
        bool fused_swiglu = false;
        if (tokens == 1 && lw.ffn_gate_up.w.format == weights::DenseFormat::q4_k) {
            const std::size_t gate_bytes = weights::storage_bytes(
                weights::Storage::q4_k, static_cast<std::size_t>(k_hidden),
                static_cast<std::size_t>(k_inter)).value_or(0);
            SEPPIA_CHECK(gate_bytes > 0, "muse-glimmer: invalid stacked Q4_K SwiGLU weights");
            weights::Dense gate = lw.ffn_gate_up.w;
            gate.rows = k_inter;
            weights::Dense up = gate;
            up.data = static_cast<const std::byte*>(gate.data) + gate_bytes;
            if (kernels::dense::supports_gemv_swiglu(gate, up, tokens)) {
                kernels::dense::prepare_q8_1(ffn_in.data, tokens, k_hidden, true, stream_.get(), 0);
                kernels::dense::gemv_swiglu_bf16_prepared(
                    ffn_in.data, tokens, k_hidden, gate, up, act.data, cfg_.facts,
                    cfg_.profile.precision.paths, stream_.get(), 0, -1);
                fused_swiglu = true;
            }
        }
        if (!fused_swiglu) {
            auto gate_up = lw.ffn_gate_up(c, ffn_in);
            kernels::attn::muse_swiglu(gate_up.data, tokens, k_inter, act.data, stream_.get());
        }
        record_profile(il, 3, false);
        record_profile(il, 4, true);
        auto down = lw.ffn_down(c, act);
        auto post_ffn = lw.ffn_post_norm(c, down);
        record_profile(il, 4, false);

        record_profile(il, 5, true);
        CUDA_CHECK(cudaMemcpyAsync(hnext.data, post_attn.data,
                                   static_cast<std::size_t>(tokens) * k_hidden * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
        kernels::norm::add_inplace(hnext.data, post_ffn.data,
                                   static_cast<std::size_t>(tokens) * k_hidden, stream_.get());
        record_profile(il, 5, false);
        std::swap(h, hnext);
        if (taps_out != nullptr && tap_slot_[static_cast<std::size_t>(il)] >= 0) {
            const std::size_t row_bytes =
                static_cast<std::size_t>(k_hidden) * sizeof(__nv_bfloat16);
            const std::size_t tap_stride = static_cast<std::size_t>(num_taps_) * row_bytes;
            auto* dst =
                reinterpret_cast<std::byte*>(taps_out) +
                static_cast<std::size_t>(tap_slot_[static_cast<std::size_t>(il)]) * row_bytes;
            CUDA_CHECK(cudaMemcpy2DAsync(dst, tap_stride, h.data, row_bytes, row_bytes,
                                         static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice,
                                         stream_.get()));
        }
    }

    if (!emit_logits) return nullptr;

    const int output_rows = emit_all_logits ? tokens : 1;
    const __nv_bfloat16* final_data =
        emit_all_logits ? h.data : h.data + static_cast<std::size_t>(tokens - 1) * k_hidden;
    nn::Tensor<const __nv_bfloat16> final_input{final_data, output_rows, k_hidden};
    if (profile) CUDA_CHECK(cudaEventRecord(head_start, stream_.get()));
    auto final_norm = weights_->final_norm(c, final_input);
    nn::LmHead head_layer{};
    head_layer.w = weights_->unembed;
    head_layer.facts = &cfg_.facts;
    head_layer.paths = &cfg_.profile.precision.paths;
    nn::Tensor<float> logits{};
    if (output_rows <= kernels::dense::k_max_decode_m) {
        logits = head_layer(c, final_norm);
    } else {
        logits = c.alloc<float>(output_rows, k_vocab);
        for (int row = 0; row < output_rows;) {
            const int rows = std::min(kernels::dense::k_max_decode_m, output_rows - row);
            nn::Tensor<const __nv_bfloat16> input_chunk{
                final_norm.data + static_cast<std::size_t>(row) * k_hidden, rows, k_hidden};
            nn::Tensor<float> logits_chunk{
                logits.data + static_cast<std::size_t>(row) * k_vocab, rows, k_vocab};
            head_layer.forward(c, input_chunk, logits_chunk);
            row += rows;
        }
    }
    kernels::attn::muse_finish_logits(logits.data, output_rows * k_vocab, logit_scale_,
                                      logit_softcap_, stream_.get());
    if (emit_all_logits) {
        CUDA_CHECK(cudaMemcpyAsync(verify_logits_.data(), logits.data,
                                   static_cast<std::size_t>(output_rows) * k_vocab * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
        last_logits_ = static_cast<const float*>(verify_logits_.data());
    } else {
        last_logits_ = logits.data;
    }
    last_taps_ = taps_out;
    if (profile) {
        CUDA_CHECK(cudaEventRecord(head_stop, stream_.get()));
        CUDA_CHECK(cudaEventSynchronize(head_stop));
        double totals[6]{};
        for (int il = 0; il < k_layers; ++il) {
            for (int stage = 0; stage < 6; ++stage) {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, profile_events[il][stage].start,
                                                profile_events[il][stage].stop));
                totals[stage] += ms;
            }
        }
        float head_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&head_ms, head_start, head_stop));
        std::fprintf(stderr, "[muse-profile] rows=%d decode_ms qkvg=%.3f attention=%.3f attn_out_norm=%.3f ffn_gate_up=%.3f ffn_down=%.3f residual=%.3f lm_head=%.3f\n",
                     tokens, totals[0], totals[1], totals[2], totals[3], totals[4], totals[5], head_ms);
        for (auto& layer_events : profile_events) {
            for (auto& event : layer_events) {
                (void)cudaEventDestroy(event.start);
                (void)cudaEventDestroy(event.stop);
            }
        }
        (void)cudaEventDestroy(head_start);
        (void)cudaEventDestroy(head_stop);
    }
    return last_logits_;
}

const float* MuseGlimmerRuntime::run_step(int m) {
    if (m < 1 || !has_width(m) || input_tokens_.size() != static_cast<std::size_t>(m)) {
        throw std::invalid_argument("muse-glimmer: unsupported decode width");
    }
    upload_tokens(input_tokens_);
    ensure_cache_capacity(input_pos_ + m);
    upload_position(input_pos_);
    const int* token_ids = static_cast<const int32_t*>(token_ids_dev_.data());
    uint16_t* taps = drafter_ != nullptr ? static_cast<uint16_t*>(verify_taps_.data()) : nullptr;
    const float* logits = nullptr;
    if (m == 1 && cfg_.use_cuda_graphs) {
        const DecodeGraphKey key{decode_split_bucket(input_pos_)};
        model::GraphCacheEntry<DecodeGraphKey, const float*>* graph_entry = nullptr;
        const auto replay = model::capture_or_replay(
            decode_graph_, key, stream_.get(),
            [&] {
                decode_logits_ = forward_tokens(token_ids, 1, input_pos_, true,
                                                drafter_ != nullptr, taps);
            },
            [&] { return decode_logits_; }, &graph_entry);
        if (replay.status == model::GraphReplay::fallback) {
            decode_logits_ = forward_tokens(token_ids, 1, input_pos_, true,
                                            drafter_ != nullptr, taps);
        } else if (graph_entry != nullptr) {
            decode_logits_ = graph_entry->payload;
        }
        logits = decode_logits_;
    } else {
        logits = forward_tokens(token_ids, m, input_pos_, true,
                                m > 1 || drafter_ != nullptr, taps);
    }
    last_logits_ = logits;
    state_length_ = input_pos_ + m;
    return logits;
}

const float* MuseGlimmerRuntime::run_step_eager(int m) { return run_step(m); }

void MuseGlimmerRuntime::run_greedy_step1() { (void)run_step(1); }

const float* MuseGlimmerRuntime::decode_logits(int32_t token, int position) {
    const int32_t one = token;
    set_inputs(std::span<const int32_t>(&one, 1), position);
    return run_step(1);
}

PrefillResult MuseGlimmerRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    if (!req.images.empty()) {
        throw std::invalid_argument("muse-glimmer: image inputs are unsupported");
    }
    const bool record_taps = req.record_taps && drafter != nullptr && drafter == drafter_ &&
                             drafter->has_taps() && num_taps_ > 0;
    if (req.record_taps && drafter != nullptr && drafter != drafter_) {
        throw std::invalid_argument("muse-glimmer: prefill drafter differs from the bound drafter");
    }
    const int total = static_cast<int>(req.tokens.size());
    if (total == 0) return {last_logits_, 0, false};
    SEPPIA_CHECK(req.start_pos == state_length_,
                 "muse-glimmer: prefill position does not match live KV state");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= cfg_.max_ctx_tokens,
                 "muse-glimmer: prompt exceeds configured context");

    int processed = 0;
    while (processed < total) {
        if (req.cancel.is_requested()) return {nullptr, processed, true};
        const int chunk = std::min(k_max_chunk, total - processed);
        const auto ids = req.tokens.subspan(static_cast<std::size_t>(processed),
                                             static_cast<std::size_t>(chunk));
        upload_tokens(ids);
        const int pos0 = req.start_pos + processed;
        upload_position(pos0);
        const bool emit_logits = (processed + chunk == total);
        forward_tokens(static_cast<const int32_t*>(token_ids_dev_.data()), chunk, pos0, emit_logits,
                       false, record_taps ? static_cast<uint16_t*>(prefill_taps_.data()) : nullptr);
        if (record_taps) {
            drafter->note_prompt(ids, static_cast<const uint16_t*>(prefill_taps_.data()), pos0,
                                 stream_.get());
        }
        processed += chunk;
        state_length_ = req.start_pos + processed;
    }
    return {last_logits_, processed, false};
}

void MuseGlimmerRuntime::sample_one(const float* logits, const Sampling& sampling,
                                   head::SamplerRng& rng, int32_t& token) {
    if (sampling.constraint != nullptr || sampling.has_logit_modifiers()) {
        throw std::invalid_argument(
            "muse-glimmer: constraints and logit modifiers are not yet supported");
    }
    nn::Ctx c = nn::Ctx::over(sample_scratch_.data(), sample_scratch_.bytes(), stream_.get());
    nn::Sampler sampler{to_sampling_params(sampling)};
    if (sampling.temperature <= 0.0f) {
        sampler.argmax(c, {logits, 1, k_vocab}, static_cast<int32_t*>(sampled_dev_.data()), k_vocab);
    } else {
        sampler.sample(c, {logits, 1, k_vocab}, rng,
                       static_cast<int32_t*>(sampled_dev_.data()), k_vocab);
    }
    CUDA_CHECK(cudaMemcpyAsync(&token, sampled_dev_.data(), sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

SpecStats MuseGlimmerRuntime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t>) {
    SEPPIA_CHECK(first_logits_dev != nullptr, "muse-glimmer: decode has no initial logits");
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    const float* logits = first_logits_dev;
    int position = start_pos;
    stats.finish = FinishReason::length;

    for (int i = 0; i < max_new_tokens; ++i) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        int32_t token = 0;
        if (static_cast<std::size_t>(i) < sampling.forced.size()) {
            token = sampling.forced[static_cast<std::size_t>(i)];
        } else {
            sample_one(logits, sampling, rng, token);
        }
        ++stats.generated_tokens;
        const bool keep_going = !on_tokens || on_tokens(std::span<const int32_t>(&token, 1));
        if (!keep_going || cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (is_stop_token(token, stop_ids)) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (stats.generated_tokens >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (position >= cfg_.max_ctx_tokens) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        logits = decode_logits(token, position);
        ++position;
    }
    return stats;
}

SpecStats MuseGlimmerRuntime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    if (&drafter != drafter_ || !drafter.has_taps() || !sampling.forced.empty() ||
        sampling.constraint != nullptr || sampling.has_logit_modifiers()) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel, prompt_ids);
    }
    SEPPIA_CHECK(first_logits_dev != nullptr, "muse-glimmer: speculative decode has no logits");
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const head::SamplingParams sp = to_sampling_params(sampling);
    head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    nn::Sampler sampler{sp};
    int32_t anchor = 0;
    sample_one(first_logits_dev, sampling, rng, anchor);
    ++stats.generated_tokens;
    if (on_tokens && !on_tokens(std::span<const int32_t>(&anchor, 1))) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        return stats;
    }

    uint64_t draft_seed = rng.seed;
    auto next_draft_seed = [&]() noexcept { return math::splitmix64(draft_seed++); };
    drafter.set_sampling(sp.top_k, sp.top_p);
    int position = start_pos;
    draft::Proposal proposal =
        drafter.propose(anchor, position, sp.temperature, next_draft_seed(), stream_.get());
    stats.finish = FinishReason::length;

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int remaining_ctx = cfg_.max_ctx_tokens - position;
        if (remaining_ctx < 2) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        const int remaining_gen = max_new_tokens - stats.generated_tokens;
        const int max_draft =
            std::max(0, std::min({proposal.max_tokens, static_cast<int>(k_verify_widths.size()) - 1,
                                  remaining_ctx - 2, remaining_gen - 1}));
        int32_t host_count = -1;
        const int drafted =
            max_draft > 0
                ? download_draft_tokens(proposal, max_draft, &host_count,
                                        reinterpret_cast<int32_t*>(token_stage_.data()), stream_.get())
                : 0;
        const int width = drafted + 1;
        std::array<int32_t, 17> batch_tokens{};
        batch_tokens[0] = anchor;
        if (drafted > 0) {
            std::copy_n(reinterpret_cast<const int32_t*>(token_stage_.data()), drafted,
                        batch_tokens.data() + 1);
        }

        set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(width)),
                   position);
        const float* target_logits = run_step(width);
        nn::Ctx verify_ctx = nn::Ctx::over(scratch_.data(), scratch_.bytes(), stream_.get());
        auto* accept_dev = static_cast<head::AcceptResult*>(verify_result_.data());
        head::AcceptResult accepted{};
        int accepted_drafts = 0;
        int verify_offset = 0;
        do {
            const int chunk_drafts = std::min(7, drafted - verify_offset);
            draft::Proposal verify_proposal = proposal;
            verify_proposal.max_tokens = chunk_drafts;
            if (verify_offset > 0) {
                verify_proposal.tokens_dev += verify_offset;
                if (verify_proposal.sparse_ids_dev != nullptr) {
                    verify_proposal.sparse_ids_dev +=
                        static_cast<std::size_t>(verify_offset) *
                        static_cast<std::size_t>(verify_proposal.sparse_stride_elems);
                    verify_proposal.sparse_probs_dev +=
                        static_cast<std::size_t>(verify_offset) *
                        static_cast<std::size_t>(verify_proposal.sparse_stride_elems);
                }
            }
            const float* chunk_logits =
                target_logits + static_cast<std::size_t>(verify_offset) * k_vocab;
            sampler.verify(verify_ctx, {chunk_logits, chunk_drafts + 1, k_vocab},
                           verify_proposal, rng, accept_dev, k_vocab);
            CUDA_CHECK(cudaMemcpyAsync(&accepted, accept_dev, sizeof(accepted),
                                       cudaMemcpyDeviceToHost, stream_.get()));
            cuda::sync_download(stream_.get());
            accepted_drafts += std::clamp(accepted.accepted, 0, chunk_drafts);
            if (accepted.accepted < chunk_drafts) break;
            verify_offset += chunk_drafts;
        } while (verify_offset < drafted);

        std::array<int32_t, 17> emitted{};
        if (accepted_drafts > 0) {
            std::copy_n(batch_tokens.data() + 1, accepted_drafts, emitted.data());
        }
        emitted[static_cast<std::size_t>(accepted_drafts)] = accepted.next;
        const int emitted_count = accepted_drafts + 1;
        const auto accepted_span = std::span<const int32_t>(
            batch_tokens.data() + 1, static_cast<std::size_t>(accepted_drafts));
        drafter.finish_round(accepted_span, proposal.tokens_dev, last_taps_, position + 1,
                             stream_.get());
        stats.rounds += 1;
        stats.accepted_tokens += accepted_drafts;
        state_length_ = position + accepted_drafts + 1;
        position += accepted_drafts + 1;
        anchor = accepted.next;

        int send_count = 0;
        bool stopped = false;
        bool hit_length = false;
        while (send_count < emitted_count) {
            const int32_t tok = emitted[static_cast<std::size_t>(send_count++)];
            ++stats.generated_tokens;
            if (is_stop_token(tok, stop_ids)) {
                stopped = true;
                break;
            }
            if (stats.generated_tokens >= max_new_tokens) {
                hit_length = true;
                break;
            }
        }
        const bool keep_going =
            !on_tokens || on_tokens(std::span<const int32_t>(emitted.data(),
                                                             static_cast<std::size_t>(send_count)));
        if (!keep_going || cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (stopped) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (hit_length) {
            stats.finish = FinishReason::length;
            break;
        }
        if (position >= cfg_.max_ctx_tokens - 1) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        proposal =
            drafter.propose(anchor, position, sp.temperature, next_draft_seed(), stream_.get());
    }
    return stats;
}

void MuseGlimmerRuntime::copy_logits_to_host(const float* logits_dev,
                                             std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr && out_host.size() >= static_cast<std::size_t>(k_vocab),
                 "muse-glimmer: invalid logits host copy");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(k_vocab) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

std::unique_ptr<ModelRuntime> open(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<MuseGlimmerRuntime>(cfg, std::move(edit_plan));
}

void register_family() { register_factory(ArchFamily::muse_glimmer, &open); }

}  // namespace seppia::models::muse_glimmer

