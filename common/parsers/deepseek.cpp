#include "parsers.h"
#include "log.h"

// The DeepSeek V4 reference implementation renders consecutive tool results into a single
// user block, ordered by the tool call order of the preceding assistant message (matched
// by tool call id) rather than by the order they appear in the conversation.
static json deepseek_v4_sort_tool_results(const json & messages) {
    json adjusted = messages;
    std::map<std::string, size_t> call_order;

    for (size_t i = 0; i < adjusted.size();) {
        const auto & msg  = adjusted[i];
        const auto   role = msg.value("role", "");

        if (role == "assistant" && msg.contains("tool_calls") &&
                msg.at("tool_calls").is_array() && !msg.at("tool_calls").empty()) {
            call_order.clear();
            const auto & tool_calls = msg.at("tool_calls");
            for (size_t idx = 0; idx < tool_calls.size(); idx++) {
                auto id = tool_calls[idx].value("id", "");
                if (!id.empty()) {
                    call_order[id] = idx;
                }
            }
            i++;
            continue;
        }

        if (role != "user" && role != "tool") {
            i++;
            continue;
        }

        // collect a maximal run of user/tool messages - they render into one user block
        std::vector<size_t> tool_positions;
        size_t run_end = i;
        for (; run_end < adjusted.size(); run_end++) {
            const auto r = adjusted[run_end].value("role", "");
            if (r == "tool") {
                tool_positions.push_back(run_end);
            } else if (r != "user") {
                break;
            }
        }

        if (tool_positions.size() > 1 && !call_order.empty()) {
            std::vector<json> results;
            results.reserve(tool_positions.size());
            for (auto pos : tool_positions) {
                results.push_back(adjusted[pos]);
            }
            std::stable_sort(results.begin(), results.end(), [&](const json & a, const json & b) {
                const auto order = [&](const json & m) {
                    auto it = call_order.find(m.value("tool_call_id", ""));
                    return it == call_order.end() ? (size_t) 0 : it->second;
                };
                return order(a) < order(b);
            });
            for (size_t k = 0; k < tool_positions.size(); k++) {
                adjusted[tool_positions[k]] = std::move(results[k]);
            }
        }

        i = run_end;
    }

    return adjusted;
}

namespace {

using parser = common_peg_parser;

// DeepSeek V3.2 / V4 / V4.1 DSML PEG grammar
//
// Tokens: ASSISTANT (fullwidth Assistant), DSML (fullwidth DSML), <think>, </think>
// Tags:   V3.2 uses TC_BLOCK="function_calls", TAG_SP=""
//         V4   uses TC_BLOCK="tool_calls",     TAG_SP=""
//         V4.1 uses TC_BLOCK="calls",          TAG_SP=" "
//
// Common:
//   start          ::= ASSISTANT / "\n\n"                                        (V3.2)
//   start          ::= ASSISTANT                                                 (V4 / V4.1)
//   fc_open        ::= "<" DSML TAG_SP TC_BLOCK ">"
//   fc_close       ::= "</" DSML TAG_SP TC_BLOCK ">"
//   invoke_prefix  ::= "<" DSML TAG_SP "invoke"
//   invoke_close   ::= #tool_close("</" DSML TAG_SP "invoke>") ws
//   param_prefix   ::= "<" DSML TAG_SP "parameter"
//   param_close    ::= #tool_arg_close("</" DSML TAG_SP "parameter>") ws
//   tc_sep         ::= "\n\n" / "\n" / eps
//   content_end(S) ::= ("\n\n" S) / ("\n" S) / S
//   thought        ::= <think> #reasoning(~until(</think> / "\n\n" fc_open / fc_open))
//                      (</think> / &("\n\n" fc_open / fc_open))                  (when tools active)
//   thought        ::= <think> #reasoning(~until(</think>)) </think>             (plain / response_format)
//   reasoning      ::= (thought / </think>)?                                     (thinking)
//   reasoning      ::= ((<think> ~until(</think>) </think>) / </think>)?         (non-thinking)
//
// Plain:
//   root           ::= start reasoning #content(.*)
//
// Response format:
//   root            ::= start (thought_or_empty << response_format)              (constrained)
//   root            ::= start (thought_or_empty << #content(.*))                 (unconstrained, V4 / V4.1)
//   response_format ::= "```json" ws #content(rf_value) ws "```"                 (V3.2)
//   response_format ::= ("```json" ws #content(rf_value) ws "```") / #content(rf_value)
//                                                                                (V4)
//   response_format ::= #content(rf_value)                                       (V4.1)
//   rf_value        ::= schema(json)                                             (strict)
//   rf_value        ::= json_object                                              (non-strict)
//
// Tools + response format (V4 / V4.1, constrained, tool_choice=auto):
//   root            ::= start (think_branch / (</think>? after_think))           (thinking)
//   root            ::= start (reasoning_non_think after_think)                  (non-thinking)
//   think_branch    ::= <think> #reasoning(~until(</think> / "\n\n" fc_open / fc_open))
//                       ((</think> after_think) / (tc_sep tool_calls))
//   after_think     ::= (tc_sep tool_calls) / (ws response_format)
//
// Tools (constrained):
//   root           ::= start (reasoning_req << tool_calls)                       (tool_choice=required)
//   root           ::= start reasoning #content(~until(content_end(fc_open)))
//                      (tc_sep tool_calls)?                                      (tool_choice=auto)
//   tool_calls[trigger: fc_open]
//                  ::= ws tool_choice tool_choice* fc_close                      (parallel=true)
//                  ::= ws tool_choice fc_close                                   (parallel=false)
//   tool_choice    ::= #tool(invoke_open(NAME) ws #tool_args(strict_body / loose_body) invoke_close)
//   strict_body    ::= opt_args* permute(req_arg opt_args*, ...)
//   strict_arg     ::= #tool_arg(param_open(NAME, true) arg_string)              (string only)
//                  ::= #tool_arg(param_open(NAME, false) #tool_arg_value(schema(json)) param_close)
//                                                                                (non-string only)
//                  ::= str_branch / json_branch                                  (string + non-string union)
//   loose_body     ::= (non_str_arg / arg_any)*                                  (GBNF: dsml-arg-any*)
//   non_str_arg    ::= #tool_arg(param_open(NAME, true)
//                      (@atomic(ws #tool_arg_value(json) ws param_close) / arg_string))
//   arg_any        ::= #tool_arg(param_open([^"\r\n]+, true) arg_string) /
//                      #tool_arg(param_open([^"\r\n]+, false) ws #tool_arg_value(json) ws param_close)
//   arg_string     ::= through(#tool_arg_string_value(~until(param_close_tag)), param_close_tag => ws)
//
// Tools (unconstrained, --tool-grammar off):
//   root           ::= start reasoning text (step text)*
//   text           ::= #content(~until(content_end(fc_open)))
//   step           ::= (tc_sep tool_calls_u) / #content(.)
//   tool_calls_u   ::= fc_open ws tool_choice_u+ fc_close
//   tool_choice_u  ::= declared_invoke_u / any_invoke
//   declared_invoke_u
//                  ::= #tool(@atomic(invoke_open(NAME) ws &(param_prefix / invoke_close_tag))
//                      @commit ws #tool_args((non_str_arg / arg_any_u)*) invoke_close)
//   any_invoke     ::= #tool(@atomic(invoke_open([^"\r\n]+) ws &(param_prefix / invoke_close_tag))
//                      @commit ws #tool_args(arg_any_u*) invoke_close)
//   arg_any_u      ::= #tool_arg(param_open([^"\r\n]+, true) @commit arg_string) /
//                      #tool_arg(param_open([^"\r\n]+, false) @commit ws #tool_arg_value(json_committed) ws param_close)

constexpr const char * DSML_STR        = "｜DSML｜";
constexpr const char * THINK_START_STR = "<think>";
constexpr const char * THINK_END_STR   = "</think>";
constexpr const char * ASSISTANT_STR   = "<｜Assistant｜>";
constexpr const char * USER_STR        = "<｜User｜>";

enum class deepseek_version {
    v32 = 32,
    v40 = 40,
    v41 = 41,
};

const char * deepseek_tag_sp(deepseek_version version) {
    return version >= deepseek_version::v41 ? " " : "";
}

const char * deepseek_tc_block(deepseek_version version) {
    switch (version) {
        case deepseek_version::v32: return "function_calls";
        case deepseek_version::v40: return "tool_calls";
        case deepseek_version::v41: return "calls";
    }
    return "calls";
}

struct deepseek_parser_builder {
    common_chat_peg_builder &             p;
    const common_chat_generation_params & inputs;
    common_chat_constraints               constraints;
    deepseek_version                      version;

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
    bool has_native_rf() const {
        return version >= deepseek_version::v40;
    }

    bool extract_reasoning() const {
        return inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    }

    std::string tag_sp() const   { return deepseek_tag_sp(version); }
    std::string tc_block() const { return deepseek_tc_block(version); }

    parser assistant_token() { return p.token(ASSISTANT_STR); }
    parser think_open()      { return p.token(THINK_START_STR); }
    parser think_close()     { return p.token(THINK_END_STR); }
    parser dsml_token()      { return p.token(DSML_STR); }

    parser fc_open() {
        return p.literal("<") + dsml_token() + p.literal(tag_sp() + tc_block() + ">");
    }

    parser fc_close() {
        return p.literal("</") + dsml_token() + p.literal(tag_sp() + tc_block() + ">");
    }

    parser invoke_prefix() {
        return p.literal("<") + dsml_token() + p.literal(tag_sp() + "invoke");
    }

    parser invoke_close_tag() {
        return p.literal("</") + dsml_token() + p.literal(tag_sp() + "invoke>");
    }

    parser param_prefix() {
        return p.literal("<") + dsml_token() + p.literal(tag_sp() + "parameter");
    }

    parser param_close_tag() {
        return p.literal("</") + dsml_token() + p.literal(tag_sp() + "parameter>");
    }

    parser start() {
        return p.rule("start", [&]() {
            if (version >= deepseek_version::v40) {
                return assistant_token();
            }
            // V3.2 renders post-tool-result generation prompts as "\n\n<think>" without the assistant token.
            return assistant_token() | p.literal("\n\n");
        });
    }

    parser tc_sep() {
        return p.literal("\n\n") | p.literal("\n") | p.eps();
    }

    parser content_end(const parser & starts) {
        return (p.literal("\n\n") + starts) | (p.literal("\n") + starts) | starts;
    }

    parser thought(bool allow_tc_end) {
        return p.rule("reasoning", [&]() {
            if (allow_tc_end) {
                auto tc_start = (p.literal("\n\n") + fc_open()) | fc_open();
                auto body     = p.until(think_close() | tc_start);
                auto close    = think_close() | p.peek(tc_start);
                return think_open() + (extract_reasoning() ? p.reasoning(body) : body) + close;
            }
            auto body = p.until(think_close());
            return think_open() + (extract_reasoning() ? p.reasoning(body) : body) + think_close();
        });
    }

    parser reasoning_envelope(bool allow_tc_end) {
        if (inputs.enable_thinking) {
            // V4/V4.1 render a continuation without reasoning with a bare </think> even in thinking mode.
            return p.optional(thought(allow_tc_end) | think_close());
        }
        // Non-thinking generation prompt ends with an empty <think></think> or a bare </think>.
        return p.optional((think_open() + p.until(think_close()) + think_close()) | think_close());
    }

    parser reasoning(bool allow_tc_end) {
        if (!extract_reasoning()) {
            return p.eps();
        }
        return reasoning_envelope(allow_tc_end);
    }

    parser response_format() {
        return p.rule("response-format", [&]() {
            auto value = inputs.is_response_format_strict(has_native_rf())
                ? p.schema(p.json(), "response-format-schema", inputs.json_schema)
                : p.json_object();
            auto response_json = p.content(value);
            if (version >= deepseek_version::v41) {
                return response_json;
            }
            auto fenced = p.literal("```json") + p.space() + response_json + p.space() + p.literal("```");
            if (version >= deepseek_version::v40) {
                return fenced | response_json;
            }
            return fenced;
        });
    }

    parser build_response_format() {
        return start() + (reasoning_envelope(/* allow_tc_end = */ false) << response_format());
    }

    parser build_tools_constrained() {
        auto choice     = tool_choice_constrained();
        auto more       = inputs.parallel_tool_calls ? p.zero_or_more(choice) : p.eps();
        auto tool_calls = p.trigger_rule("tool-calls",
            fc_open(), p.space() + choice + more + fc_close());

        if (inputs.tool_choice.is_required()) {
            return start() + (reasoning_envelope(/* allow_tc_end = */ true) << tool_calls);
        }

        if (constraints & COMMON_CHAT_CONSTRAIN_RF) {
            auto after_think = (tc_sep() + tool_calls) | (p.space() + response_format());
            if (!inputs.enable_thinking) {
                return start() + reasoning_envelope(/* allow_tc_end = */ false) + after_think;
            }
            auto tc_start     = (p.literal("\n\n") + fc_open()) | fc_open();
            auto body         = p.until(think_close() | tc_start);
            auto think_branch = think_open() +
                (extract_reasoning() ? p.reasoning(body) : body) +
                ((think_close() + after_think) | (tc_sep() + tool_calls));
            return start() + (think_branch | (p.optional(think_close()) + after_think));
        }

        return start() +
               reasoning(/* allow_tc_end = */ true) +
               p.content(p.until(content_end(fc_open()))) +
               p.optional(tc_sep() + tool_calls);
    }

    parser build_unconstrained() {
        auto think = inputs.has_response_format()
            ? reasoning_envelope(/* allow_tc_end = */ inputs.has_active_tools())
            : reasoning(/* allow_tc_end = */ inputs.has_active_tools());
        if (!inputs.has_active_tools()) {
            return start() + (inputs.has_response_format()
                ? (think << p.content(p.rest()))
                : (think + p.content(p.rest())));
        }

        auto tool_calls = p.rule("tool-calls", [&]() {
            return fc_open() + p.space() + p.one_or_more(tool_choice_unconstrained()) + fc_close();
        });
        auto text = p.content(p.until(content_end(fc_open())));
        auto step = (tc_sep() + tool_calls) | p.content(p.any());
        auto body = text + p.zero_or_more(step + text);
        return start() + think + body;
    }

    parser tool_choice_constrained() {
        return p.rule("tool-choice", [&]() {
            auto choice = p.choice();
            common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");
                choice |= p.rule("tool-" + std::to_string(tool_index), [&]() {
                    auto body = inputs.is_tool_strict(tool_index)
                        ? strict_tool_body(tool_index, function)
                        : loose_tool_body(function, /* committed = */ false);
                    return p.tool(invoke_open(p.literal(name)) + body);
                });
            });
            if (inputs.allow_undeclared_tools()) {
                choice |= any_invoke(/* committed = */ false);
                return p.gbnf(choice, "tool-any");
            }
            return choice;
        });
    }

    parser tool_choice_unconstrained() {
        return p.rule("tool-choice", [&]() {
            auto choice = p.choice();
            common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");
                choice |= p.rule("tool-" + std::to_string(tool_index), [&]() {
                    auto opener = p.atomic(
                        invoke_open(p.literal(name)) +
                        p.space() +
                        p.peek(param_prefix() | invoke_close_tag()));
                    return p.tool(opener + p.commit() + loose_tool_body(function, /* committed = */ true));
                });
            });
            choice |= any_invoke(/* committed = */ true);
            return choice;
        });
    }

    parser strict_tool_body(size_t tool_index, const json & function) {
        std::vector<parser> required_args;
        std::vector<parser> optional_args;

        foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
            auto rule_name = "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index);
            auto types     = param.schema->value_types();

            parser arg = p.eps();
            if (!types.has(common_chat_schema::TYPE_STRING)) {
                arg = p.tool_arg(
                    param_open(p.literal(param.name), false) +
                    p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) +
                    param_close());
            } else if (types.is_only(common_chat_schema::TYPE_STRING)) {
                arg = p.tool_arg(param_open(p.literal(param.name), true) + arg_string());
            } else {
                // DeepSeek selects string="true" for raw strings and string="false" for JSON values per call.
                auto str_branch  = p.tool_arg(param_open(p.literal(param.name), true) + arg_string());
                auto json_branch = p.tool_arg(
                    param_open(p.literal(param.name), false) +
                    p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) +
                    param_close());
                arg = str_branch | json_branch;
            }

            auto arg_rule = p.rule(rule_name, arg);
            (param.required ? required_args : optional_args).push_back(arg_rule);
        });

        parser args = p.eps();
        if (!optional_args.empty()) {
            auto opt_any = p.rule("tool-" + std::to_string(tool_index) + "-opt-args",
                p.zero_or_more(p.choice(optional_args)));
            for (auto & req : required_args) {
                req = req + opt_any;
            }
            args = opt_any + p.permute("tool-" + std::to_string(tool_index) + "-args", required_args);
        } else {
            args = p.permute("tool-" + std::to_string(tool_index) + "-args", required_args);
        }

        return p.space() + p.tool_args(args) + invoke_close();
    }

    parser loose_tool_body(const json & function, bool committed) {
        auto loose_args = p.choice();

        foreach_parameter(function, [&](size_t /* param_index */, const common_chat_schema_property & param, const common_chat_schema_document_ptr & /* doc */) {
            auto types = param.schema->value_types();
            if (!types.has(common_chat_schema::TYPE_STRING)) {
                // DeepSeek occasionally sets string="true" on declared non-string parameters (e.g. booleans).
                auto typed_or_str =
                    p.atomic(p.space() + p.tool_arg_json_value(p.json()) + p.space() + param_close()) |
                    arg_string();
                auto cut = committed ? p.commit() : p.eps();
                loose_args |= p.tool_arg(param_open(p.literal(param.name), true) + cut + typed_or_str);
            }
        });

        loose_args |= arg_any(committed);

        auto args = committed
            ? p.zero_or_more(loose_args)
            : p.gbnf(p.zero_or_more(loose_args), "dsml-arg-any*");
        return p.space() + p.tool_args(args) + invoke_close();
    }

    parser any_invoke(bool committed) {
        return p.rule(committed ? "tool-any-u" : "tool-any", [&]() {
            auto opener = p.atomic(
                invoke_open(p.chars("[^\"\\r\\n]", 1, -1)) +
                p.space() +
                p.peek(param_prefix() | invoke_close_tag()));
            auto cut  = committed ? p.commit() : p.eps();
            auto body = p.tool_args(p.zero_or_more(arg_any(committed))) + invoke_close();
            return p.tool(opener + cut + body);
        });
    }

    parser invoke_open(const parser & name) {
        return p.tool_open(invoke_prefix() + p.literal(" name=\"") + p.tool_name(name) + p.literal("\">"));
    }

    parser invoke_close() {
        return p.rule("dsml-invoke-close", [&]() {
            return p.tool_close(invoke_close_tag()) + p.space();
        });
    }

    parser param_open(const parser & name, bool is_string) {
        return p.tool_arg_open(
            param_prefix() + p.literal(" name=\"") + p.tool_arg_name(name) +
            p.literal(is_string ? "\" string=\"true\">" : "\" string=\"false\">"));
    }

    parser param_close() {
        return p.rule("dsml-param-close", [&]() {
            return p.tool_arg_close(param_close_tag()) + p.space();
        });
    }

    parser arg_string() {
        return p.rule("dsml-arg-string", [&]() {
            auto delim = param_close_tag();
            return p.through(p.tool_arg_string_value(p.until(delim)), { { p.tool_arg_close(delim), p.space() } });
        });
    }

    parser arg_any(bool committed) {
        return p.rule(committed ? "dsml-arg-any-u" : "dsml-arg-any", [&]() {
            auto any_name = p.chars("[^\"\\r\\n]", 1, -1);
            auto cut      = committed ? p.commit() : p.eps();
            auto str_arg  = p.tool_arg(param_open(any_name, true) + cut + arg_string());
            auto json_arg = p.tool_arg(
                param_open(any_name, false) + cut + p.space() +
                p.tool_arg_json_value(p.json(committed)) + p.space() + param_close());
            return str_arg | json_arg;
        });
    }
};

struct deepseek_dialect final : common_chat_dialect {
    // V4 uses the same DSML markup as V3.2, but names the tool call block "tool_calls"
    // instead of "function_calls", renders tool results in tool call order and its
    // non-thinking generation prompt ends with a bare </think> instead of an empty
    // <think></think> pair.
    // V4.1 DSML tag names carry a leading space.
    deepseek_version         version;
    std::vector<std::string> reasoning_effort_levels;

    explicit deepseek_dialect(const std::string & src)
        : version(src.find("｜DSML｜ calls>") != std::string::npos ? deepseek_version::v41
                : src.find("function_calls") == std::string::npos  ? deepseek_version::v40
                                                                   : deepseek_version::v32) {
        if (version >= deepseek_version::v41) {
            if (src.find("\"medium\": 62") != std::string::npos) {
                reasoning_effort_levels = { "low", "medium", "high", "max" };
            } else {
                reasoning_effort_levels = { "low", "high", "max" };
            }
        }
    }

    const char * name() const override { return "DeepSeek V3.2/V4/V4.1"; }

    void adjust_caps(chat_template_caps & caps) const override {
        if (version >= deepseek_version::v40) {
            caps.supports_response_format = true;
        }
        if (!reasoning_effort_levels.empty()) {
            // Official V4.1 1017/1214 templates alias none/medium/high/xhigh to budget 75, making caps_get emit ["xhigh", "low", "max"].
            // Advertise the distinct ordered levels and keep rejected empty so mapped OpenAI levels reach init().
            caps.supports_reasoning_effort = true;
            caps.reasoning_effort_levels   = reasoning_effort_levels;
            caps.reasoning_effort_rejected.clear();
        }
    }

    common_chat_params init(
            const common_chat_template & tmpl,
            const common_chat_generation_params & inputs) const override;
};

common_chat_params deepseek_dialect::init(
        const common_chat_template & tmpl,
        const common_chat_generation_params & inputs) const {
    common_chat_params data;

    std::optional<json> adjusted_messages;
    if (version >= deepseek_version::v40) {
        adjusted_messages = deepseek_v4_sort_tool_results(inputs.messages);
    }

    // V4.1 can declare tools on a system message instead of top-level "tools": parse calls to those too.
    std::optional<common_chat_generation_params> v41_inputs;
    if (version >= deepseek_version::v41 && !(inputs.tools.is_array() && !inputs.tools.empty()) && inputs.messages.is_array()) {
        json sys_tools = json::array();
        for (const auto & msg : inputs.messages) {
            if (msg.value("role", "") == "system" && msg.contains("tools") && msg.at("tools").is_array()) {
                for (const auto & tool : msg.at("tools")) {
                    sys_tools.push_back(tool);
                }
            }
        }
        if (!sys_tools.empty()) {
            v41_inputs        = inputs;
            v41_inputs->tools = std::move(sys_tools);
        }
    }
    const auto & effective_inputs = v41_inputs ? *v41_inputs : inputs;

    std::optional<json> additional_context;
    if (version >= deepseek_version::v40 && effective_inputs.has_response_format()) {
        additional_context = json{ { "response_format", effective_inputs.json_schema } };
    }
    // Map OpenAI effort levels onto V4.1 template levels (minimal -> low, xhigh -> max, medium -> template default when no distinct medium budget exists).
    if (version >= deepseek_version::v41 && inputs.extra_context.is_object() &&
        inputs.extra_context.contains("reasoning_effort") &&
        inputs.extra_context.at("reasoning_effort").is_string()) {
        const std::string effort = inputs.extra_context.at("reasoning_effort").get<std::string>();
        std::optional<json> mapped;
        if (effort == "minimal") {
            mapped = "low";
        } else if (effort == "xhigh") {
            mapped = "max";
        } else if (effort == "medium" &&
                   std::find(reasoning_effort_levels.begin(), reasoning_effort_levels.end(), "medium") ==
                       reasoning_effort_levels.end()) {
            mapped = nullptr;
        }
        if (mapped.has_value()) {
            LOG_DBG("%s: DeepSeek V4.1 reasoning_effort '%s' -> %s\n", __func__, effort.c_str(),
                    mapped->is_null() ? "unset (template default)" : mapped->get<std::string>().c_str());
            if (!additional_context.has_value()) {
                additional_context = json::object();
            }
            (*additional_context)["reasoning_effort"] = *mapped;
        }
    }

    const std::string fc_start = std::string("<") + DSML_STR + deepseek_tag_sp(version) + deepseek_tc_block(version) + ">";

    // lets the server find user turns in the prompt and place context checkpoints there
    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, ASSISTANT_STR },
        { COMMON_CHAT_ROLE_USER,      USER_STR },
    };

    data.prompt = common_chat_template_direct_apply_impl(
        tmpl, inputs, adjusted_messages, std::nullopt, additional_context);
    data.generation_prompt = common_chat_template_generation_prompt_impl(
        tmpl, inputs, adjusted_messages, std::nullopt, additional_context);
    data.supports_thinking  = true;
    data.thinking_start_tag = THINK_START_STR;
    data.thinking_end_tags  = { THINK_END_STR, fc_start };
    data.preserved_tokens   = {
        DSML_STR,
        THINK_START_STR,
        THINK_END_STR,
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        if (version >= deepseek_version::v40 && msg.reasoning_content.empty()) {
            data.generation_prompt = std::string(ASSISTANT_STR) + THINK_END_STR;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += msg.render_content();
            }
        } else {
            data.generation_prompt = std::string(ASSISTANT_STR) + THINK_START_STR + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += THINK_END_STR + msg.render_content();
            }
        }

        data.prompt.append(data.generation_prompt);
    }

    const bool has_native_rf = version >= deepseek_version::v40;
    const auto constraints   = effective_inputs.get_constraints(
        /* supports_parallel_tool_calls = */ true,
        /* supports_native_response_format = */ has_native_rf);

    data.parser = build_chat_peg_parser(effective_inputs.specials, [&](common_chat_peg_builder & p) {
        return deepseek_parser_builder{ p, effective_inputs, constraints, version }.build();
    });

    if (constraints != COMMON_CHAT_CONSTRAIN_NONE) {
        // The grammar scans for the triggers itself, so the sampler runs it from the first token
        data.grammar_lazy = false;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, effective_inputs.is_grammar_lazy(constraints));
        });
    }

    return data;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_deepseek_v3_2(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // DeepSeek V3.2/V4 format detection: template defines dsml_token and uses it for tool calls.
    // The template source contains the token as a variable assignment, not as a literal in markup.
    // V3.2 names the tool call block "function_calls", V4 names it "tool_calls".
    // V4.1 tag names have a leading space and its template does not name the dsml_token variable.
    if ((src.find("dsml_token") != std::string::npos &&
         src.find("DSML") != std::string::npos &&
         (src.find("function_calls") != std::string::npos ||
          src.find("tool_calls") != std::string::npos)) ||
        src.find("｜DSML｜ calls>") != std::string::npos) {
        return std::make_unique<deepseek_dialect>(src);
    }
    return nullptr;
}
