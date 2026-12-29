#include "parsers.h"

namespace {

using parser = common_peg_parser;

constexpr const char * GEN_PREFIX = "<|im_start|>assistant\n";

struct qwen3_coder_parser_builder {
    common_chat_peg_builder &             p;
    const common_chat_generation_params & inputs;
    common_chat_constraints               constraints;
    bool                                  supports_reasoning;
    bool                                  allow_bare_function;

    parser build() {
        if (constraints & COMMON_CHAT_CONSTRAIN_RF) {
            return build_response_format();
        }
        if (constraints & COMMON_CHAT_CONSTRAIN_TOOLS) {
            return build_tools_constrained();
        }
        return inputs.has_active_tools()
            ? build_tools_unconstrained()
            : start() + (reasoning() << p.content(p.rest()));
    }

  private:
    bool extract_reasoning() const {
        return inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    }

    parser think_open()      { return p.token("<think>"); }
    parser think_close()     { return p.token("</think>"); }
    parser tool_call_open()  { return p.token("<tool_call>"); }
    parser tool_call_close() { return p.token("</tool_call>"); }

    parser start() {
        return p.rule("start", [&]() {
            return p.literal(GEN_PREFIX);
        });
    }

    // The template strips the newline before </think>, so leave it out of the reasoning.
    parser think_end() {
        return (p.literal("\n") + think_close()) | think_close();
    }

    parser thought() {
        return p.rule("reasoning", [&]() {
            auto end   = think_end();
            auto body  = p.until(end | tool_call_open());
            auto close = end | p.peek(tool_call_open());
            return think_open() + p.space() + (extract_reasoning() ? p.reasoning(body) : body) + close;
        });
    }

    parser reasoning() {
        if (!supports_reasoning || !extract_reasoning()) {
            return p.eps();
        }
        return p.optional(thought());
    }

    parser build_response_format() {
        // The answer must be bare JSON, so the think block is consumed even when it is not extracted.
        auto think           = supports_reasoning ? p.optional(thought()) : p.eps();
        auto response_format = p.rule("response-format", [&]() {
            return p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema));
        });
        return start() + (think << response_format);
    }

    // Grammar-constrained framing: exact <tool_call> delimiters, closed set of allowed tools,
    // required/parallel constraints enforced by the sampler, and per-tool strict vs. loose bodies.
    parser build_tools_constrained() {
        auto more       = inputs.parallel_tool_calls ? p.zero_or_more(tool_call_constrained()) : p.eps();
        auto starts     = tool_call_open();
        auto tool_calls = p.choice();

        if (allow_bare_function) {
            common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");

                auto opener = func_open(p.literal(name));
                auto body   = tool_body_constrained(tool_index, function);

                // Qwen3-Coder models sometimes omit <tool_call>, so the full <function=name> opener is also a trigger.
                // Do not trigger on <function alone, it occurs in normal content, e.g. #include <functional>.
                tool_calls |= p.trigger_rule("tool-calls-" + std::to_string(tool_index),
                    opener, body + tool_call_close() + p.space() + more);
                starts |= opener;
            });
        }

        tool_calls |= p.trigger_rule("tool-calls",
            tool_call_open(), p.literal("\n") + tool_call_body_constrained() + more);

        if (inputs.tool_choice.is_required()) {
            // Disallow free-form content before required tool calls so the model cannot stall in prose until max_tokens.
            return start() + (reasoning() << tool_calls);
        }

        return start() + (reasoning() << p.content(p.until(content_end(starts))) << p.optional(tool_calls));
    }

    // Unconstrained (parse-only) framing: no grammar sampler is active, so every tool is loose,
    // undeclared tools are accepted, delimiters are tolerant, and stray tags fall back to content.
    parser build_tools_unconstrained() {
        auto more   = p.zero_or_more(tool_call_unconstrained());
        auto starts = tool_call_open();

        auto tool_calls = p.rule("tool-calls", [&]() {
            auto calls = tool_call_unconstrained() + more;
            if (allow_bare_function) {
                // Qwen3-Coder models sometimes omit <tool_call> and start directly with <function=...>.
                calls = (tool_call_body_unconstrained() + more) | calls;
            }
            return calls;
        });
        if (allow_bare_function) {
            starts |= p.literal("<function=");
        }

        auto text = p.content(p.until(content_end(starts)));
        auto step = ((p.literal("\n\n") | p.literal("\n") | p.eps()) + tool_calls)
                  | p.content(p.any());
        auto body = text + p.zero_or_more(step + text);
        return start() + (reasoning() << body);
    }

    parser tool_body_constrained(size_t tool_index, const json & function) {
        return p.rule("tool-" + std::to_string(tool_index) + "-body", [&]() {
            return inputs.is_tool_strict(tool_index)
                ? strict_tool_body(tool_index, function)
                : loose_tool_body(function);
        });
    }

    parser tool_choice_constrained() {
        return p.rule("tool-choice", [&]() {
            auto choice = p.choice();
            common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");
                choice |= p.rule("tool-" + std::to_string(tool_index), [&]() {
                    return p.tool(func_open(p.literal(name)) + tool_body_constrained(tool_index, function));
                });
            });
            return choice;
        });
    }

    parser tool_call_body_constrained() {
        return p.rule("tool-call-body", [&]() {
            return tool_choice_constrained() + tool_call_close() + p.space();
        });
    }

    parser tool_call_constrained() {
        return p.rule("tool-call", [&]() {
            return tool_call_open() + p.literal("\n") + tool_call_body_constrained();
        });
    }

    parser tool_choice_unconstrained() {
        return p.rule("tool-choice", [&]() {
            auto choice = p.choice();
            common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");
                choice |= p.rule("tool-" + std::to_string(tool_index), [&]() {
                    return p.tool(func_open(p.literal(name)) + loose_tool_body(function));
                });
            });
            choice |= any_tool();
            return choice;
        });
    }

    parser tool_call_body_unconstrained() {
        return p.rule("tool-call-body", [&]() {
            return tool_choice_unconstrained() + p.optional(tool_call_close()) + p.space();
        });
    }

    parser tool_call_unconstrained() {
        return p.rule("tool-call", [&]() {
            return tool_call_open() + p.space() + tool_call_body_unconstrained();
        });
    }

    parser strict_tool_body(size_t tool_index, const json & function) {
        std::vector<parser> required_args;
        std::vector<parser> optional_args;

        foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
            auto rule_name = "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index);
            auto arg_open  = param_open(p.literal(param.name));
            auto types     = param.schema->value_types();

            auto arg_value = p.eps();
            if (!types.has(common_chat_schema::TYPE_STRING)) {
                arg_value = p.literal("\n") + p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) + arg_close_strict();
            } else if (types.is_only(common_chat_schema::TYPE_STRING)) {
                arg_value = arg_string_strict();
            } else {
                // The string alternative accepts any text, so the grammar only keeps the raw string
                // rule. The parser still tries the JSON alternatives first to type the value.
                auto json_value = json_value_for_types(types);
                arg_value = p.gbnf(p.atomic(p.literal("\n") + p.tool_arg_json_value(json_value) + arg_close_strict()) | arg_string_strict(), "xml-arg-string");
            }

            auto arg_rule = p.rule(rule_name, p.tool_arg(arg_open + arg_value));
            (param.required ? required_args : optional_args).push_back(arg_rule);
        });

        // Accept required arguments in any order, as Qwen does not always adhere to the order provided.
        auto args = p.permute("tool-" + std::to_string(tool_index) + "-args", required_args);
        if (!optional_args.empty()) {
            args = args + p.zero_or_more(p.choice(optional_args));
        }

        return p.literal("\n") + p.tool_args(args) + func_close_strict();
    }

    // Loose tool bodies can also appear inside a grammar-constrained request (e.g. mixed strict/loose
    // tools or tool_choice=required with --tool-grammar off), so their GBNF collapses to xml-arg-any*.
    parser loose_tool_body(const json & function) {
        auto loose_args = p.choice();

        foreach_parameter(function, [&](size_t /* param_index */, const common_chat_schema_property & param, const common_chat_schema_document_ptr & /* doc */) {
            auto arg_open = param_open(p.literal(param.name));
            auto types    = param.schema->value_types();

            auto arg_value = p.eps();
            if (!types.has(common_chat_schema::TYPE_STRING)) {
                arg_value = arg_json_loose();
            } else if (types.is_only(common_chat_schema::TYPE_STRING)) {
                arg_value = arg_string_loose();
            } else {
                arg_value = loose_typed_or_string(json_value_for_types(types));
            }

            loose_args |= p.tool_arg(arg_open + arg_value);
        });

        loose_args |= arg_any();

        auto args = p.gbnf(p.zero_or_more(loose_args), "xml-arg-any*");
        return p.space() + p.tool_args(args) + func_close_loose();
    }

    parser any_tool() {
        return p.rule("tool-any", [&]() {
            auto opener = p.atomic(
                func_open(p.chars("[^>\\r\\n]", 1, -1)) +
                p.space() +
                p.peek(p.literal("<parameter=") | p.literal("</function>")));
            auto body = p.tool_args(p.zero_or_more(arg_any())) + func_close_loose();
            return p.tool(opener + body);
        });
    }

    parser func_open(const parser & name) {
        return p.tool_open("<function=" + p.tool_name(name) + ">");
    }

    parser param_open(const parser & name) {
        return p.tool_arg_open("<parameter=" + p.tool_arg_name(name) + ">");
    }

    // The templates separate content from the tool calls with one or two newlines; stop content before them.
    parser content_end(const parser & starts) {
        return (p.literal("\n\n") + starts) | (p.literal("\n") + starts) | starts;
    }

    parser loose_typed_or_string(const parser & typed_val) {
        return p.gbnf(
            p.atomic(p.space() + p.tool_arg_json_value(typed_val) + p.space() + arg_close_loose()) | arg_string_loose(),
            "xml-arg-string-loose");
    }

    parser json_value_for_types(common_chat_schema::type_set types) {
        auto json_value = p.choice();
        if (types.has(common_chat_schema::TYPE_OBJECT)) {
            json_value |= p.json_object() | p.python_dict();
        }
        if (types.has(common_chat_schema::TYPE_ARRAY)) {
            json_value |= p.json_array() | p.python_array();
        }
        if (types.has(common_chat_schema::TYPE_NUMBER) || types.has(common_chat_schema::TYPE_INTEGER)) {
            json_value |= p.json_number();
        }
        if (types.has(common_chat_schema::TYPE_BOOLEAN)) {
            json_value |= p.json_bool() | p.python_bool();
        }
        if (types.has(common_chat_schema::TYPE_NULL)) {
            json_value |= p.json_null() | p.python_null();
        }
        return json_value;
    }

    parser arg_close_strict() {
        return p.rule("xml-arg-close", [&]() {
            return p.tool_arg_close(p.literal("\n</parameter>\n"));
        });
    }

    parser arg_string_strict() {
        return p.rule("xml-arg-string", [&]() {
            auto delim     = p.literal("\n</parameter>\n");
            auto arg_close = p.tool_arg_close(delim);
            // The model may write an empty string with a single "\n"
            auto arg_lead  = p.gbnf(p.peek(delim) | p.literal("\n") | p.eps(), "");
            return arg_lead + p.through(p.tool_arg_string_value(p.until(delim)), arg_close);
        });
    }

    parser func_close_strict() {
        return p.rule("xml-func-close", [&]() {
            return p.tool_close(p.literal("</function>\n"));
        });
    }

    parser arg_close_loose() {
        return p.rule("xml-arg-close-loose", [&]() {
            return p.tool_arg_close(p.literal("\n</parameter>") | p.literal("</parameter>")) + p.space();
        });
    }

    parser arg_string_loose() {
        return p.rule("xml-arg-string-loose", [&]() {
            auto delim     = p.literal("\n</parameter>") | p.literal("</parameter>");
            auto close_tag = p.tool_arg_close(delim);
            auto arg_lead  = p.gbnf(p.peek(delim) | p.literal("\n") | p.eps(), "");
            return arg_lead + p.through(p.tool_arg_string_value(p.until(delim)), { { close_tag, p.space() } });
        });
    }

    parser arg_json_loose() {
        return p.rule("xml-arg-json-loose", [&]() {
            return loose_typed_or_string(p.json() | p.python_or_json_value());
        });
    }

    parser arg_any() {
        return p.rule("xml-arg-any", [&]() {
            auto any_val = loose_typed_or_string(json_value_for_types(common_chat_schema::type_set::all()));
            return p.tool_arg(param_open(p.chars("[^>\\r\\n]", 1, -1)) + any_val);
        });
    }

    parser func_close_loose() {
        return p.rule("xml-func-close-loose", [&]() {
            return p.tool_close(p.literal("</function>") + p.space());
        });
    }
};

struct qwen3_coder_dialect final : common_chat_dialect {
    const char * name() const override { return "Qwen3-Coder"; }

    common_chat_params init(
            const common_chat_template & tmpl,
            const common_chat_generation_params & inputs) const override;
};

common_chat_params qwen3_coder_dialect::init(
        const common_chat_template & tmpl,
        const common_chat_generation_params & inputs) const {
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);

    auto supports_reasoning = tmpl.source().find("<think>") != std::string::npos;

    data.supports_thinking = supports_reasoning;
    data.preserved_tokens  = {
        "<tool_call>",
        "</tool_call>",
    };

    auto is_qwen3_coder = !supports_reasoning;

    // Compact reasoning: "<think>" + reasoning + "</think>" + content with no separators (Qwen4), unlike the
    // "<think>\n...\n</think>\n\n" of Qwen3.5. The template shows it when thinking is turned off.
    bool compact_think = false;
    if (supports_reasoning) {
        common_chat_generation_params probe;
        probe.messages              = json::array({ { { "role", "user" }, { "content", "x" } } });
        probe.add_generation_prompt = true;
        probe.enable_thinking       = false;
        try {
            compact_think = string_ends_with(common_chat_template_generation_prompt(tmpl, probe), "<think></think>");
        } catch (const std::exception &) {
            // a template that cannot render without thinking keeps the default layout
        }
    }

    if (supports_reasoning) {
        data.thinking_start_tag = "<think>";
        // Support both </think> and <tool_call> as reasoning end sequences.
        // The newline variant comes first so it is included in the forced message
        // <function= is omitted, as it is a workaround for Qwen3-Coder which is not a thinking model
        data.thinking_end_tags = { "\n</think>", "</think>", "<tool_call>" };
        if (compact_think) {
            data.thinking_end_tags = { "</think>", "<tool_call>" };
        }
        data.preserved_tokens.insert(data.preserved_tokens.end(), { "<think>", "</think>" });
    }

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|im_start|>assistant"             },
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>user\n<tool_response>" }, // Qwen3-Coder, Qwen3.5, Nemotron Nano 3
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool_response"         }, // StepFun-3.5-Flash
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool\n"                }, // Qwen4
        { COMMON_CHAT_ROLE_USER,      "<|im_start|>user"                  },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|im_start|>system"                },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = GEN_PREFIX;
        if (supports_reasoning) {
            data.generation_prompt += (compact_think ? "<think>" : "<think>\n") + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += compact_think ? "</think>" : "\n</think>\n\n";
            }
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    const auto constraints = inputs.get_constraints();

    data.parser = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        return qwen3_coder_parser_builder{ p, inputs, constraints, supports_reasoning, /* allow_bare_function = */ is_qwen3_coder }
            .build();
    });

    if (constraints != COMMON_CHAT_CONSTRAIN_NONE) {
        // The grammar scans for the triggers itself, so the sampler runs it from the first token
        data.grammar_lazy = false;
        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, inputs.is_grammar_lazy(constraints));
        });
    }

    return data;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_qwen3_coder(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // Qwen3-Coder XML tool calls, also used by Nemotron Nano 3, Qwen3.5 and StepFun-3.5-Flash
    if (src.find("<tool_call>") != std::string::npos &&
        src.find("<function=") != std::string::npos &&
        src.find("<parameter=") != std::string::npos &&
        // Exclude models that don't use \n between tags
        src.find("'<tool_call><function=' ~ tool_call.name ~ '>'") == std::string::npos) {
        return std::make_unique<qwen3_coder_dialect>();
    }
    return nullptr;
}
