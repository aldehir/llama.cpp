#include "parsers.h"

namespace {

using parser = common_peg_parser;

// GPT-OSS (Harmony) PEG grammar
//
// Tokens: <|start|>, <|end|>, <|channel|>, <|constrain|>, <|message|>
//
// Common:
//   start       ::= <|start|> "assistant"
//   end         ::= <|end|>
//   commentary  ::= "commentary" / "comment"
//   channel     ::= <|channel|> (commentary / "analysis")
//   constraint  ::= ([ ]* <|constrain|> [A-Za-z0-9_=-]+ / [ ]+ [A-Za-z0-9_-]+)?
//   stray_comm  ::= (<|channel|> "commentary" " to=assistant"?)?
//   analysis    ::= stray_comm <|channel|> "analysis" <|message|> #reasoning(~until(<|end|>)) <|end|>
//   preamble    ::= <|channel|> commentary <|message|> #content(~until(<|end|>)) <|end|>
//   aside       ::= preamble / analysis
//   final       ::= stray_comm <|channel|> "final" constraint <|message|> #content(~until(<|end|>))
//   unsolicited ::= @atomic(channel? " to=" ~until(<|end|>) <|end|>)
//
// Plain:
//   root        ::= (start aside)* start (final / unsolicited)
//
// Response format:
//   root            ::= (start analysis)* start response_format
//   response_format ::= <|channel|> "final" constraint <|message|> #content(schema(json))
//
// Tools (constrained):
//   root         ::= (start analysis)? tool_call                                      (tool_choice=required)
//   root         ::= (start aside)* (tool_call / start final)                         (tool_choice=auto)
//   tool_call    ::= tool_in_role / tool_in_channel / tool_in_channel_bare
//   tool_in_role[trigger: start #tool_open(" to=functions.")]
//                ::= (@atomic(#tool_name(NAME) channel constraint <|message|>)
//                    #tool_args(schema / json_object))+
//   tool_in_channel[trigger: start channel #tool_open(" to=functions.")]
//                ::= (@atomic(#tool_name(NAME) constraint <|message|>)
//                    #tool_args(schema / json_object))+
//   tool_in_channel_bare
//                ::= start channel #tool_open(" to=")
//                    (@atomic(#tool_name(NAME) constraint <|message|>)
//                    #tool_args(schema / json_object))+
//
// Tools (unconstrained, --tool-grammar off):
//   root           ::= (start aside)* start (tool_any / final / unsolicited / #content(~until(<|end|>)))
//   tool_any       ::= #tool(#tool_open(tool_ns_open / tool_bare_open)
//                      @commit ws #tool_args(json_object_committed) ws $)
//   tool_ns_open   ::= (" to=functions." #tool_name(NAME_ANY) channel constraint <|message|>) /
//                      (channel " to=functions." #tool_name(NAME_ANY) constraint <|message|>)
//   tool_bare_open ::= ((" to=" #tool_name(NAME_ANY) channel constraint <|message|>) /
//                      (channel " to=" #tool_name(NAME_ANY) constraint <|message|>)) &(ws "{")
//   NAME_STOP      ::= " " / "\t" / "\r" / "\n" / <|channel|> / <|constrain|> / <|message|> / <|end|>
//   NAME_ANY       ::= !NAME_STOP ~until(NAME_STOP)

struct gpt_oss_parser_builder {
    common_chat_peg_builder &             p;
    const common_chat_generation_params & inputs;
    common_chat_constraints               constraints;

    parser build() {
        if (constraints & COMMON_CHAT_CONSTRAIN_RF) {
            return build_response_format();
        }
        if (constraints & COMMON_CHAT_CONSTRAIN_TOOLS) {
            return build_tools_constrained();
        }
        return inputs.has_active_tools() ? build_tools_unconstrained() : build_plain();
    }

  private:
    bool extract_reasoning() const {
        return inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    }

    parser start_token()     { return p.token("<|start|>"); }
    parser end_token()       { return p.token("<|end|>"); }
    parser channel_token()   { return p.token("<|channel|>"); }
    parser constrain_token() { return p.token("<|constrain|>"); }
    parser message_token()   { return p.token("<|message|>"); }

    parser start_assistant() {
        return start_token() + p.literal("assistant");
    }

    parser start() {
        return p.rule("start", [&]() {
            return start_assistant();
        });
    }

    parser end() {
        return p.rule("end", [&]() {
            return end_token();
        });
    }

    parser msg_content() {
        return p.rule("message-content", [&]() {
            return p.until(end_token());
        });
    }

    // gpt-oss-120b sometimes writes "comment" instead of "commentary" (#34156)
    parser commentary() {
        return p.literal("commentary") | p.literal("comment");
    }

    parser channel() {
        return channel_token() + (commentary() | p.literal("analysis"));
    }

    parser constraint() {
        auto constrain_type  = p.chars("[A-Za-z0-9_-]", 1, -1);
        // After <|constrain|> the type can be key=value, e.g. response_format=markdown
        auto constrain_value = p.chars("[A-Za-z0-9_=-]", 1, -1);
        return p.optional(
            (p.chars("[ ]", 0, -1) + constrain_token() + constrain_value) |
            (p.chars("[ ]", 1, -1) + constrain_type));
    }

    // Occasionally, gpt-oss-20b will prefix channels with this commentary
    parser stray_commentary() {
        return p.optional(channel_token() + p.literal("commentary") + p.optional(p.literal(" to=assistant")));
    }

    parser start_analysis() {
        return stray_commentary() + channel_token() + p.literal("analysis") + message_token();
    }

    parser analysis() {
        return p.rule("analysis", [&]() {
            if (extract_reasoning()) {
                return start_analysis() + p.reasoning(msg_content()) + end();
            }
            return p.atomic(p.content(start_analysis())) + p.content(msg_content() + end());
        });
    }

    parser preamble() {
        return p.rule("preamble", [&]() {
            return channel_token() + commentary() + message_token() + p.content(msg_content()) + end();
        });
    }

    parser aside() {
        return p.rule("any", [&]() {
            return preamble() | analysis();
        });
    }

    parser final_msg() {
        return p.rule("final", [&]() {
            return stray_commentary() + channel_token() + p.literal("final") + constraint() + message_token() + p.content(msg_content());
        });
    }

    // Consume any unsolicited tool calls, e.g. builtin functions
    parser unsolicited() {
        return p.rule("unsolicited", [&]() {
            return p.atomic(p.optional(channel()) + p.literal(" to=") + msg_content() + end());
        });
    }

    parser build_response_format() {
        auto response_format = p.rule("response-format", [&]() {
            return channel_token() + p.literal("final") + constraint() + message_token() +
                   p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema));
        });
        return p.zero_or_more(start() + analysis()) + start() + response_format;
    }

    parser build_plain() {
        return p.zero_or_more(start() + aside()) + start() + (final_msg() | unsolicited());
    }

    parser tool_args_constrained(size_t tool_index, const json & function) {
        if (inputs.is_tool_strict(tool_index)) {
            const auto params = common_chat_tool_parameters(function);
            return p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", params));
        }
        return p.tool_args(p.json_object());
    }

    parser build_tools_constrained() {
        auto in_role    = p.choice();
        auto in_channel = p.choice();

        if (inputs.allow_undeclared_tools()) {
            auto func_name = p.tool_name(p.chars("[^ \\t\\r\\n<]", 1, -1));
            auto args      = p.tool_args(p.json_object());
            in_role        = p.rule("tool-any-in-role",
                p.atomic(func_name + channel() + constraint() + message_token()) + args);
            in_channel     = p.rule("tool-any-in-channel",
                p.atomic(func_name + constraint() + message_token()) + args);
        } else {
            common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                auto func_name = p.tool_name(p.literal(name));
                auto args      = tool_args_constrained(tool_index, function);

                // recipient in role header
                //   <|start|>assistant to=functions.NAME<|channel|>(commentary|comment|analysis)[constraint]<|message|>ARGS
                in_role |= p.rule("tool-" + std::to_string(tool_index) + "-in-role",
                    p.atomic(func_name + channel() + constraint() + message_token()) + args);

                // recipient in channel header
                //   <|start|>assistant<|channel|>(commentary|comment|analysis) to=functions.NAME[constraint]<|message|>ARGS
                in_channel |= p.rule("tool-" + std::to_string(tool_index) + "-in-channel",
                    p.atomic(func_name + constraint() + message_token()) + args);
            });
        }

        // The recipient prefix is the trigger, so the grammar constrains the name that follows it
        auto to_functions = p.tool_open(p.literal(" to=functions."));
        auto tool_call    = p.choice({
            p.trigger_rule("tool-call-in-role",    start_assistant() + to_functions,             in_role),
            p.trigger_rule("tool-call-in-channel", start_assistant() + channel() + to_functions, in_channel),
            // gpt-oss-120b sometimes omits the functions namespace. Not a trigger: " to=" alone would also constrain " to=assistant"
            p.rule("tool-call-in-channel-bare",    start_assistant() + channel() + p.tool_open(p.literal(" to=")) + in_channel),
        });

        if (inputs.tool_choice.is_required()) {
            // Limit to a single analysis channel before a tool call.
            return p.optional(start() + analysis()) + tool_call;
        }

        return p.zero_or_more(start() + aside()) + (tool_call | (start() + final_msg()));
    }

    parser any_tool() {
        return p.rule("tool-any", [&]() {
            auto name_stop = p.choice({
                p.literal(" "), p.literal("\t"), p.literal("\r"), p.literal("\n"),
                channel_token(), constrain_token(), message_token(), end_token()
            });
            auto any_name  = p.negate(name_stop) + p.until(name_stop);

            auto ns_open = p.choice({
                p.literal(" to=functions.") + p.tool_name(any_name) + channel() + constraint() + message_token(),
                channel() + p.literal(" to=functions.") + p.tool_name(any_name) + constraint() + message_token()
            });

            auto bare_open = p.choice({
                p.literal(" to=") + p.tool_name(any_name) + channel() + constraint() + message_token(),
                channel() + p.literal(" to=") + p.tool_name(any_name) + constraint() + message_token()
            }) + p.peek(p.space() + p.literal("{"));

            auto opener = p.tool_open(ns_open | bare_open);
            return p.tool(opener + p.commit() + p.space() + p.tool_args(p.json_object(/* committed = */ true)) + p.space() + p.end());
        });
    }

    parser build_tools_unconstrained() {
        return p.zero_or_more(start() + aside()) + start() + (
            any_tool() | final_msg() | unsolicited() | p.content(msg_content())
        );
    }
};

struct gpt_oss_dialect final : common_chat_dialect {
    const char * name() const override { return "GPT-OSS"; }

    void adjust_caps(chat_template_caps & caps) const override {
        jinja::caps_set_reasoning_effort_levels(caps, { "low", "medium", "high" });
    }

    common_chat_params init(
            const common_chat_template & tmpl,
            const common_chat_generation_params & inputs) const override;
};

common_chat_params gpt_oss_dialect::init(
        const common_chat_template & tmpl,
        const common_chat_generation_params & inputs) const {
    common_chat_params data;

    // Copy reasoning to the "thinking" field as expected by the gpt-oss template
    auto adjusted_messages = json::array();
    for (auto msg : inputs.messages) {
        if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
            msg["thinking"] = msg.at("reasoning_content");
            if (msg.contains("tool_calls") && msg.at("tool_calls").is_array() && !msg.at("tool_calls").empty()) {
                msg.erase("content");
            }
        }
        adjusted_messages.push_back(msg);
    }

    auto prompt = common_chat_template_direct_apply_impl(tmpl, inputs, /* messages_override= */ adjusted_messages);

    // Check if we need to replace the return token with end token during
    // inference and without generation prompt. For more details see:
    // https://github.com/ggml-org/llama.cpp/issues/15417
    if (inputs.is_inference && !inputs.add_generation_prompt) {
        static constexpr std::string_view return_token = "<|return|>";
        static constexpr std::string_view end_token    = "<|end|>";
        prompt.replace_last(std::string(return_token), std::string(end_token));
    }

    data.prompt            = std::move(prompt);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs, /* messages_override= */ adjusted_messages);
    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|start|>assistant" },
        { COMMON_CHAT_ROLE_USER,      "<|start|>user"      },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|start|>developer" },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|start|>system"    },
        { COMMON_CHAT_ROLE_TOOL,      "<|start|>functions" },
    };

    data.supports_thinking = true;

    data.thinking_start_tag = "<|channel|>analysis<|message|>";
    data.thinking_end_tags  = {"<|end|>"};

    // These special tokens are required to parse properly
    data.preserved_tokens = {
        "<|channel|>", "<|constrain|>", "<|message|>", "<|start|>", "<|end|>",
    };

    // Adjust prompt for continuation
    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = "<|start|>assistant<|channel|>analysis<|message|>" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += "<|end|><|start|>assistant<|channel|>final<|message|>" + msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    // GPT-OSS natively terminates each tool call on EOG (<|call|>), so parallel_tool_calls=false does not need a grammar to enforce single-call output.
    const auto constraints = inputs.get_constraints(/* supports_parallel_tool_calls = */ false);

    data.parser = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        return gpt_oss_parser_builder{ p, inputs, constraints }.build();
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

std::unique_ptr<common_chat_dialect> common_chat_dialect_gpt_oss(const common_chat_template & tmpl) {
    // GPT-OSS - has unique channel-based structure that needs dedicated handler
    if (tmpl.source().find("<|channel|>") != std::string::npos) {
        return std::make_unique<gpt_oss_dialect>();
    }
    return nullptr;
}
