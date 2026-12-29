#include "parsers.h"

namespace {

using parser = common_peg_parser;

// Ministral 3 / Magistral Large 3 / NemoChonk PEG grammar
//
// Tokens: [THINK], [/THINK], [TOOL_CALLS], [ARGS]
//
// Common:
//   thought      ::= [THINK] #reasoning(~until([/THINK] / [TOOL_CALLS]))
//                    ([/THINK] / &[TOOL_CALLS])                                  (when tools active)
//   thought      ::= [THINK] #reasoning(~until([/THINK])) [/THINK]               (plain / response_format)
//   reasoning    ::= (thought ws)?                                               (extract_reasoning)
//   reasoning    ::= eps                                                         (reasoning_format=none)
//
// Plain:
//   root         ::= reasoning #content(.*)
//
// Response format:
//   root            ::= thought? << response_format                              (constrained)
//   root            ::= thought? << #content(.*)                                 (unconstrained, NemoChonk)
//   response_format ::= "```json" ws #content(rf_value) ws "```"                 (Ministral 3)
//   response_format ::= #content(rf_value)                                       (NemoChonk)
//   rf_value        ::= schema(json)                                             (strict)
//   rf_value        ::= json_object                                              (non-strict)
//
// Tools + response format (NemoChonk, constrained, tool_choice=auto):
//   root            ::= ([THINK] #reasoning(~until([/THINK] / [TOOL_CALLS]))
//                       (([/THINK] ws (tool_calls / response_format)) / tool_calls))
//                       / (ws (tool_calls / response_format))
//
// Tools (constrained):
//   root         ::= thought? << tool_calls                                      (tool_choice=required)
//   root         ::= reasoning #content(~until([TOOL_CALLS])) tool_calls?        (tool_choice=auto)
//   tool_calls[trigger: [TOOL_CALLS]]
//                ::= tool_choice (ws [TOOL_CALLS] tool_choice)*                  (parallel=true)
//                ::= tool_choice                                                 (parallel=false)
//   tool_choice  ::= #tool(#tool_open(#tool_name(NAME) [ARGS])
//                    #tool_args(schema / json_object))
//
// Tools (unconstrained, --tool-grammar off):
//   root         ::= reasoning #content(~until([TOOL_CALLS])) tool_calls_u?
//   tool_calls_u ::= any_tool (ws any_tool)*
//   any_tool     ::= #tool(#tool_open([TOOL_CALLS] #tool_name(NAME_ANY) [ARGS] &(ws "{"))
//                    @commit ws #tool_args(json_object_committed))
//   NAME_STOP    ::= " " / "\t" / "\r" / "\n" / [ARGS] / [TOOL_CALLS] / [THINK] / [/THINK]
//   NAME_ANY     ::= !NAME_STOP ~until(NAME_STOP)

constexpr const char * THINK_START_STR = "[THINK]";
constexpr const char * THINK_END_STR   = "[/THINK]";
constexpr const char * TOOL_CALLS_STR  = "[TOOL_CALLS]";
constexpr const char * ARGS_STR        = "[ARGS]";

struct ministral_3_parser_builder {
    common_chat_peg_builder &             p;
    const common_chat_generation_params & inputs;
    common_chat_constraints               constraints;
    bool                                  has_json_schema;

    parser build() {
        if (constraints & COMMON_CHAT_CONSTRAIN_TOOLS) {
            return build_tools_constrained();
        }
        if (constraints & COMMON_CHAT_CONSTRAIN_RF) {
            return build_response_format();
        }
        return build_unconstrained();
    }

  private:
    bool extract_reasoning() const {
        return inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    }

    parser think_open()       { return p.token(THINK_START_STR); }
    parser think_close()      { return p.token(THINK_END_STR); }
    parser tool_calls_token() { return p.token(TOOL_CALLS_STR); }
    parser args_token()       { return p.token(ARGS_STR); }

    parser thought(bool allow_tc_end) {
        return p.rule("reasoning", [&]() {
            if (allow_tc_end) {
                auto end   = think_close() | tool_calls_token();
                auto body  = p.until(end);
                auto close = think_close() | p.peek(tool_calls_token());
                return think_open() + (extract_reasoning() ? p.reasoning(body) : body) + close;
            }
            auto body = p.until(think_close());
            return think_open() + (extract_reasoning() ? p.reasoning(body) : body) + think_close();
        });
    }

    parser reasoning(bool allow_tc_end) {
        if (!extract_reasoning()) {
            return p.eps();
        }
        return p.optional(thought(allow_tc_end) + p.space());
    }

    parser response_format() {
        return p.rule("response-format", [&]() {
            auto value = inputs.is_response_format_strict(has_json_schema)
                ? p.schema(p.json(), "response-format-schema", inputs.json_schema)
                : p.json_object();
            auto response_json = p.content(value);
            if (has_json_schema) {
                return response_json;
            }
            // Ministral 3 emits JSON surrounded by markdown code fences.
            return p.literal("```json") + p.space() + response_json + p.space() + p.literal("```");
        });
    }

    parser build_response_format() {
        return p.optional(thought(/* allow_tc_end = */ false)) << response_format();
    }

    parser tool_choice_constrained() {
        return p.rule("tool-choice", [&]() {
            if (inputs.allow_undeclared_tools()) {
                return p.rule("tool-any", [&]() {
                    auto opener = p.tool_open(p.tool_name(p.chars("[^ \\t\\r\\n\\[\\]]", 1, -1)) + args_token());
                    return p.tool(opener + p.tool_args(p.json_object()));
                });
            }
            auto choice = p.choice();
            common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");

                auto opener = p.tool_open(p.tool_name(p.literal(name)) + args_token());
                auto args   = inputs.is_tool_strict(tool_index)
                    ? p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", common_chat_tool_parameters(function)))
                    : p.tool_args(p.json_object());

                choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(opener + args));
            });
            return choice;
        });
    }

    parser build_tools_constrained() {
        auto choice     = tool_choice_constrained();
        auto more       = inputs.parallel_tool_calls ? p.zero_or_more(p.space() + tool_calls_token() + choice) : p.eps();
        auto tool_calls = p.trigger_rule("tool-calls", tool_calls_token(), choice + more);

        if (inputs.tool_choice.is_required()) {
            return p.optional(thought(/* allow_tc_end = */ true)) << tool_calls;
        }

        if (constraints & COMMON_CHAT_CONSTRAIN_RF) {
            auto after_think  = p.space() + (tool_calls | response_format());
            auto body         = p.until(think_close() | tool_calls_token());
            auto think_branch = think_open() +
                (extract_reasoning() ? p.reasoning(body) : body) +
                ((think_close() + after_think) | tool_calls);
            return think_branch | after_think;
        }

        return reasoning(/* allow_tc_end = */ true) +
               p.content(p.until(tool_calls_token())) +
               p.optional(tool_calls);
    }

    parser any_tool() {
        return p.rule("tool-any", [&]() {
            auto name_stop = p.choice({
                p.literal(" "), p.literal("\t"), p.literal("\r"), p.literal("\n"),
                args_token(), tool_calls_token(), think_open(), think_close(),
            });
            auto any_name = p.negate(name_stop) + p.until(name_stop);
            auto opener   = p.tool_open(
                tool_calls_token() + p.tool_name(any_name) + args_token() + p.peek(p.space() + p.literal("{")));
            return p.tool(opener + p.commit() + p.space() + p.tool_args(p.json_object(/* committed = */ true)));
        });
    }

    parser build_unconstrained() {
        auto think = inputs.has_response_format()
            ? p.optional(thought(/* allow_tc_end = */ inputs.has_active_tools())) + p.space()
            : reasoning(/* allow_tc_end = */ inputs.has_active_tools());
        if (!inputs.has_active_tools()) {
            return think + p.content(p.rest());
        }

        auto tool_calls = p.rule("tool-calls", [&]() {
            return any_tool() + p.zero_or_more(p.space() + any_tool());
        });
        return think + p.content(p.until(tool_calls_token())) + p.optional(tool_calls);
    }
};

struct ministral_3_dialect final : common_chat_dialect {
    bool has_json_schema;

    explicit ministral_3_dialect(const std::string & src)
        : has_json_schema(src.find("json_schema") != std::string::npos) {}

    const char * name() const override { return "Ministral/Magistral Large 3"; }

    void adjust_caps(chat_template_caps & caps) const override {
        if (has_json_schema) {
            caps.supports_response_format = true;
        }
    }

    common_chat_params init(
            const common_chat_template & tmpl,
            const common_chat_generation_params & inputs) const override;
};

common_chat_params ministral_3_dialect::init(
        const common_chat_template & tmpl,
        const common_chat_generation_params & inputs) const {
    common_chat_params data;

    // Build up messages to follow the format: https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512/blob/main/chat_template.jinja
    auto adjusted_messages = json::array();
    for (const auto & msg : inputs.messages) {
        auto role = msg.value("role", "");
        if (role != "system" && role != "assistant") {
            // Only adjust system and assistant messages. Interestingly, the system message may contain thinking.
            adjusted_messages.push_back(msg);
            continue;
        }

        auto content = json::array();

        // If message contains `reasoning_content`, add it as a block of type `thinking`
        if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
            content.push_back({
                { "type",     "thinking"                                     },
                { "thinking", msg.at("reasoning_content").get<std::string>() },
            });
        }

        // If message contains `content`, add it as a block of type `text`
        if (msg.contains("content")) {
            if (msg.at("content").is_string()) {
                content.push_back({
                    { "type", "text"                               },
                    { "text", msg.at("content").get<std::string>() },
                });
            } else if (msg.at("content").is_array()) {
                auto blocks = msg.at("content");
                content.insert(blocks);
            }
        }

        auto adjusted       = msg;
        adjusted["content"] = content;
        adjusted.erase("reasoning_content");
        adjusted_messages.push_back(adjusted);
    }

    std::optional<json> additional_context;
    if (has_json_schema && inputs.has_response_format()) {
        additional_context = json{ { "json_schema", inputs.json_schema } };
    }

    data.supports_thinking  = true;
    data.thinking_start_tag = THINK_START_STR;
    data.thinking_end_tags  = { THINK_END_STR, TOOL_CALLS_STR };
    data.prompt = common_chat_template_direct_apply_impl(
        tmpl, inputs, /* messages_override = */ adjusted_messages, std::nullopt, additional_context);
    data.generation_prompt = common_chat_template_generation_prompt_impl(
        tmpl, inputs, /* messages_override = */ adjusted_messages, std::nullopt, additional_context);
    data.preserved_tokens = {
        THINK_START_STR,
        THINK_END_STR,
        TOOL_CALLS_STR,
        ARGS_STR,
    };

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_USER, "[INST]" },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = std::string(THINK_START_STR) + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += std::string(THINK_END_STR) + msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    const auto constraints = inputs.get_constraints(
        /* supports_parallel_tool_calls = */ true,
        /* supports_native_response_format = */ has_json_schema);

    data.parser = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        return ministral_3_parser_builder{ p, inputs, constraints, has_json_schema }.build();
    });

    if (constraints != COMMON_CHAT_CONSTRAIN_NONE) {
        // The grammar scans for the triggers itself, so the sampler runs it from the first token
        data.grammar_lazy = false;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, inputs.is_grammar_lazy(constraints));
        });
    }

    return data;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_ministral_3(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // Ministral/Mistral Large 3 - uses special reasoning structure fixes, can't use autoparser
    // Note: Mistral Small 3.2 uses [CALL_ID] which Ministral doesn't have, so we can distinguish them
    if (src.find("[SYSTEM_PROMPT]") != std::string::npos && src.find("[TOOL_CALLS]") != std::string::npos &&
        src.find("[ARGS]") != std::string::npos && src.find("[CALL_ID]") == std::string::npos) {
        return std::make_unique<ministral_3_dialect>(src);
    }
    return nullptr;
}
