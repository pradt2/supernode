#include "models/muse_glimmer/prompt_format.h"

namespace seppia::models::muse_glimmer {

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "muse-glimmer",
        .framing = text::ChatFraming::structured_header,
        .effort_policy = text::EffortPolicy::passthrough,
        .strip_generation_tags = true,
        .require_template = true,
        .add_generation_prompt = true,
        .normalize_content_parts = true,
        .trim_stream_text = false,
        .probe_token = "<|start|>",
        .probe_token_alt = "<|message|>",
        .turn_open = "<|start|>",
        .turn_close = "<|eom|>",
        .text_channel = "<|message|>",
        .thinking_recipient = "to=self",
        .required_stops = {"<|eot|>"},
        .optional_stops = {"<|end_of_text|>"},
    };
    return k_dialect;
}

}  // namespace seppia::models::muse_glimmer
