#include "chat-auto-parser-helpers.h"
#include "chat-auto-parser.h"
#include "chat-peg-parser.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "log.h"
#include "parsers/parsers.h"
#include "peg-parser.h"

#include <stdexcept>
#include <string>

using json = common_json;

namespace autoparser {

namespace {

common_peg_parser marker_parser(common_chat_peg_builder & p, const std::string & s) {
    auto segments = segmentize_markers(s);
    if (segments.empty()) {
        return p.eps();
    }
    auto out = p.token(segments[0].value);
    for (size_t i = 1; i < segments.size(); i++) {
        out = out + p.token(segments[i].value);
    }
    return out;
}

common_peg_parser marker_trimmed(common_chat_peg_builder & p, const std::string & s) {
    return marker_parser(p, trim_whitespace(s));
}

common_peg_parser wrap_unconstrained_content(parser_build_context & ctx, const common_peg_parser & starts, const common_peg_parser & tool_calls) {
    auto & p = ctx.p;
    if (ctx.content && ctx.content->is_always_wrapped()) {
        return ctx.reasoning_parser + ctx.content->build_optional_wrapped(ctx) + p.optional(tool_calls) + p.end();
    }
    auto stop = p.choice({ p.literal("\n\n") + starts, p.literal("\n") + starts, starts });
    auto lead = p.choice({ p.literal("\n\n"), p.literal("\n"), p.eps() });
    auto text = p.rule("text", p.content(p.until(stop)));
    auto step = p.rule("step", (lead + tool_calls) | p.content(p.any()));
    return ctx.reasoning_parser + text + p.zero_or_more(step + text) + p.end();
}

common_peg_parser wrap_unconstrained_section(parser_build_context & ctx, const tool_format_analysis & format,
                                             const std::string & fn_prefix_trim, const common_peg_parser & call_parser) {
    auto & p  = ctx.p;
    auto   ws = p.space();
    const std::string sec_start = trim_whitespace(format.section_start);
    const std::string pc_start  = trim_whitespace(format.per_call_start);
    auto pc_open = marker_parser(p, pc_start);

    if (!sec_start.empty()) {
        auto sec_open   = marker_parser(p, sec_start);
        auto sec_close  = marker_trimmed(p, format.section_end);
        auto peek_inner = !pc_start.empty() ? pc_open : (!fn_prefix_trim.empty() ? marker_parser(p, fn_prefix_trim) : p.negate(sec_close));
        auto sep        = pc_start.empty() ? (ws + p.optional(p.literal(",") + ws)) : ws;
        auto section    = p.rule("tool-calls",
            p.atomic(sec_open + ws + p.peek(peek_inner)) + p.commit() +
            call_parser + p.zero_or_more(sep + call_parser) + ws + sec_close + ws);
        return wrap_unconstrained_content(ctx, sec_open, section);
    }

    auto starts = !pc_start.empty() ? pc_open : marker_parser(p, fn_prefix_trim);
    return wrap_unconstrained_content(ctx, starts, p.rule("tool-calls", p.one_or_more(call_parser)));
}

common_peg_parser json_value_for_types(common_chat_peg_builder & p, common_chat_schema::type_set types) {
    auto val = p.choice();
    if (types.has(common_chat_schema::TYPE_OBJECT)) { val |= p.json_object(); }
    if (types.has(common_chat_schema::TYPE_ARRAY))  { val |= p.json_array(); }
    if (types.has(common_chat_schema::TYPE_NUMBER) || types.has(common_chat_schema::TYPE_INTEGER)) { val |= p.json_number(); }
    if (types.has(common_chat_schema::TYPE_BOOLEAN)) { val |= p.json_bool(); }
    if (types.has(common_chat_schema::TYPE_NULL))    { val |= p.json_null(); }
    return val;
}

std::string build_negated_char_class(const std::string & extra_stop_chars) {
    std::string excluded = "<>\"\r\n";
    for (char c : extra_stop_chars) {
        if (excluded.find(c) == std::string::npos) {
            excluded.push_back(c);
        }
    }
    std::string pattern = "[^";
    for (char c : excluded) {
        if (c == '\r') { pattern += "\\r"; }
        else if (c == '\n') { pattern += "\\n"; }
        else if (c == '\\' || c == ']' || c == '-' || c == '^') { pattern.push_back('\\'); pattern.push_back(c); }
        else { pattern.push_back(c); }
    }
    return pattern + "]";
}

std::pair<std::string, std::string> parse_key_spec(const std::string & key) {
    auto dot_pos = key.find('.');
    return dot_pos == std::string::npos ? std::make_pair(std::string(), key)
                                        : std::make_pair(key.substr(0, dot_pos), key.substr(dot_pos + 1));
}

}  // namespace

parser_build_context::parser_build_context(common_chat_peg_builder & p, const common_chat_generation_params & inputs) :
    p(p),
    inputs(inputs),
    reasoning_parser(p.eps()) {}

common_chat_params peg_generator::generate_parser(const common_chat_template &          tmpl,
                                                  const common_chat_generation_params & inputs) {
    // Run differential analysis to extract template structure
    struct autoparser autoparser;
    autoparser.analyze_template(tmpl);
    return generate_parser(tmpl, inputs, autoparser);
}

common_chat_params peg_generator::generate_parser(const common_chat_template &          tmpl,
                                                  const common_chat_generation_params & inputs,
                                                  const autoparser &                    autoparser) {
    common_chat_params data;
    data.dialect           = "Autoparser";
    data.prompt            = common_chat_template_direct_apply(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt(tmpl, inputs);
    data.preserved_tokens  = autoparser.preserved_tokens;
    data.additional_stops.insert(data.additional_stops.end(),
        autoparser.additional_stops.begin(), autoparser.additional_stops.end());

    if (!autoparser.assistant_start.empty()) {
        data.message_delimiters.add(COMMON_CHAT_ROLE_ASSISTANT, autoparser.assistant_start);
    }
    if (!autoparser.user_start.empty()) {
        data.message_delimiters.add(COMMON_CHAT_ROLE_USER, autoparser.user_start);
    }

    data.supports_thinking = autoparser.reasoning.mode != reasoning_mode::NONE;
    if (data.supports_thinking) {
        data.thinking_start_tag = trim_whitespace(autoparser.reasoning.start);
        auto end_tag = trim_whitespace(autoparser.reasoning.end);
        if (!end_tag.empty()) {
            data.thinking_end_tags = {std::move(end_tag)};
        }
    }

    std::string parser_generation_prompt = data.generation_prompt;

    if (inputs.has_continuation()) {
        // Build up generation prompt manually
        const auto & msg = inputs.continue_msg;

        if (!autoparser.reasoning.start.empty()) {
            data.generation_prompt = data.generation_prompt.substr(0, data.generation_prompt.find(autoparser.reasoning.start));
            data.generation_prompt += autoparser.reasoning.start + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += autoparser.reasoning.end;
            }
        }

        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    bool has_tools = autoparser.tools.format.mode != tool_format::NONE &&
                     autoparser.jinja_caps.supports_tool_calls && inputs.has_active_tools();
    std::string trigger_marker = !autoparser.tools.format.section_start.empty() ? autoparser.tools.format.section_start :
                                                                                  autoparser.tools.format.per_call_start;

    // bare JSON calls without a start marker (e.g. Llama 3.x): trigger the lazy grammar on the call's opening instead
    std::string trigger_pattern;
    {
        const auto & fmt = autoparser.tools.format;
        bool top_level_name = (fmt.function_field.empty() || fmt.function_field == "function") &&
                              fmt.name_field.find('.') == std::string::npos;
        if (trigger_marker.empty() && fmt.mode == tool_format::JSON_NATIVE && !fmt.fun_name_is_key &&
            !fmt.tools_array_wrapped && top_level_name) {
            trigger_pattern = "\\{\\s*\"" + regex_escape(fmt.name_field) + "\"\\s*:";
        }
    }

    auto constraints = inputs.has_response_format()
        ? COMMON_CHAT_CONSTRAIN_RF
        : (has_tools ? inputs.get_constraints(autoparser.jinja_caps.supports_parallel_tool_calls) : COMMON_CHAT_CONSTRAIN_NONE);
    if (inputs.is_grammar_lazy(constraints) && trigger_marker.empty() && trigger_pattern.empty()) {
        constraints = COMMON_CHAT_CONSTRAIN_NONE;
    }

    const bool constrained = constraints != COMMON_CHAT_CONSTRAIN_NONE;
    data.parser = autoparser.build_parser(inputs, parser_generation_prompt, constrained);

    if (constrained) {
        data.grammar_lazy = inputs.is_grammar_lazy(constraints);
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, data.grammar_lazy);
        });

        // Set grammar triggers based on tool section markers (fall back to per-call markers)
        if (data.grammar_lazy) {
            if (!trigger_marker.empty()) {
                data.grammar_triggers = { { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, trigger_marker } };
            } else {
                data.grammar_triggers = { { COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN, trigger_pattern } };
            }
            if (autoparser.tools.format.openai_wrapper_trigger) {
                // model emits the OpenAI function wrapper, trigger on it
                data.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "{\"type\": \"function\"," });
            }
        }
    }

    return data;
}

common_peg_arena autoparser::build_parser(const common_chat_generation_params & inputs, const std::string & generation_prompt, bool constrained) const {
    if (!analysis_complete) {
        throw std::invalid_argument("Cannot call build_parser on autoparser without performing analysis first, call analyze_template(...)");
    }
    return build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        parser_build_context ctx(p, inputs);
        bool                 extract_reasoning = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

        ctx.extracting_reasoning = extract_reasoning && reasoning.mode != reasoning_mode::NONE;
        ctx.constrained          = constrained;
        ctx.content              = &content;
        ctx.reasoning            = &reasoning;

        // Build reasoning parser
        ctx.reasoning_parser = reasoning.build_parser(ctx);

        auto parser = p.eps();

        bool has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
        bool has_response_format = inputs.has_response_format();
        bool pure_content        = reasoning.mode == reasoning_mode::NONE;

        if (has_response_format) {
            auto response_format = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
            parser = ctx.reasoning_parser + p.space() + p.choice({
                p.literal("```json") + p.space() + response_format + p.space() + p.literal("```"),
                p.space() + response_format  + p.space()
            }) + p.end();
            pure_content = false;
        } else if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE && jinja_caps.supports_tool_calls) {
            parser = tools.build_parser(ctx);
            pure_content = false;
        } else {
            parser = content.build_parser(ctx);
        }
        const std::string reasoning_start = trim_whitespace(reasoning.start);
        return pure_content ? p.prefix(generation_prompt, reasoning_start) + parser : p.prefix(generation_prompt, reasoning_start) << parser;
    });
}

common_peg_parser analyze_reasoning::build_parser(parser_build_context & ctx) const {
    auto & p = ctx.p;

    if (!ctx.extracting_reasoning) {
        return p.eps();
    }

    if (mode == reasoning_mode::TAG_BASED || mode == reasoning_mode::TOOLS_ONLY) {
        if (!end.empty()) {
            auto end_delim = marker_trimmed(p, end);
            if (!start.empty()) {
                // Standard tag-based: optional(<think>reasoning</think>)
                return p.optional(p.optspace(start) + p.reasoning(p.until(end_delim)) + p.optspace(end));
            }
            // Delimiter-style (empty start)
            return p.optional(p.reasoning(p.until(end_delim)) + p.optspace(end));
        }
    }

    return p.eps();
}

common_peg_parser analyze_content::build_parser(parser_build_context & ctx) const {
    auto & p = ctx.p;

    if (is_always_wrapped()) {
        if (ctx.extracting_reasoning) {
            return ctx.reasoning_parser + start + p.content(p.until(end)) + end + p.end();
        }
        return p.content(p.until(start)) + start + p.content(p.until(end)) + end + p.end();
    }
    return ctx.reasoning_parser + p.content(p.rest()) + p.end();
}

common_peg_parser analyze_content::build_optional_wrapped(parser_build_context & ctx) const {
    auto & p = ctx.p;

    if (is_always_wrapped()) {
        return p.optional(start + p.content(p.until(end)) + end);
    }
    return p.eps();
}

common_peg_parser analyze_tools::build_parser(parser_build_context & ctx) const {
    switch (format.mode) {
        case tool_format::JSON_NATIVE:
            return build_tool_parser_json_native(ctx);
        case tool_format::TAG_WITH_JSON:
            return build_tool_parser_tag_json(ctx);
        case tool_format::TAG_WITH_TAGGED:
            return build_tool_parser_tag_tagged(ctx);
        default:
            LOG_ERR("[ERROR] Template seems to support tool calls, but failed to determine tool format. Tool calling will not work properly. "
                "Check for a fixed template for your model in the models/templates directory of your llama.cpp installation or "
                "report an issue at https://github.com/ggml-org/llama.cpp/issues\n");
            return ctx.p.eps();
    }
}

common_peg_parser analyze_tools::build_tool_parser_json_native(parser_build_context & ctx) const {
    auto &       p           = ctx.p;
    const auto & inputs      = ctx.inputs;

    // Build effective field names with dot notation if function_field is set
    std::string name_field = format.name_field;
    std::string args_field = format.args_field;

    if (!format.function_field.empty() && format.function_field != "function" &&
        name_field.find('.') == std::string::npos) {
        name_field = format.function_field + "." + name_field;
        args_field = format.function_field + "." + args_field;
    }

    if (!ctx.constrained) {
        auto ws = p.space();
        const std::string effective_name_key = name_field.empty() ? "name" : name_field;
        const std::string effective_args_key = args_field.empty() ? "arguments" : args_field;
        const bool        has_marker         = !format.section_start.empty() || !format.per_call_start.empty();

        auto make_id_kv = [&](const std::string & key, bool committed) {
            auto val  = (p.literal("\"") + p.tool_id(p.string_content('"')) + p.literal("\"")) | p.tool_id(p.json_number());
            auto body = p.literal("\"" + key + "\"") + ws + p.literal(":") + (committed ? p.commit() : p.eps()) + ws + val;
            return committed ? body : p.atomic(body);
        };
        auto extra_kv    = p.rule("json-extra-kv", [&]() {
            return p.json_string(/* committed = */ true) + ws + p.literal(":") + p.commit() + ws + p.json(/* committed = */ true);
        });
        auto json_obj_of = [&](const common_peg_parser & field, bool allow_empty) {
            auto members = field + p.zero_or_more(ws + p.literal(",") + p.commit() + ws + field);
            return p.literal("{") + p.commit() + ws + (allow_empty ? (p.literal("}") | (members + ws + p.literal("}"))) : (members + ws + p.literal("}")));
        };

        auto name_spec = parse_key_spec(effective_name_key);
        auto args_spec = parse_key_spec(effective_args_key);
        const bool is_nested = !format.fun_name_is_key && (!name_spec.first.empty() || !args_spec.first.empty());

        auto json_args = p.tool_args(p.json_object(/* committed = */ true) | p.json_string(/* committed = */ true));
        auto single_call = p.rule("tool-any", [&]() {
            if (format.fun_name_is_key) {
                auto inner = json_args;
                if (!args_field.empty() || !format.id_field.empty() || !format.gen_id_field.empty()) {
                    auto f = p.choice();
                    if (!format.id_field.empty()) { f |= make_id_kv(format.id_field, true); }
                    if (!format.gen_id_field.empty()) { f |= make_id_kv(format.gen_id_field, true); }
                    f |= p.literal("\"" + effective_args_key + "\"") + ws + p.literal(":") + p.commit() + ws + inner;
                    f |= extra_kv;
                    inner = json_obj_of(f, /* allow_empty = */ true);
                }
                return p.tool(p.tool_open(p.literal("{")) + ws + p.literal("\"") + p.tool_name(p.string_content('"')) +
                              p.literal("\"") + ws + p.literal(":") + p.commit() + ws + inner + ws + p.tool_close(p.literal("}")));
            }
            if (is_nested) {
                const std::string nested_prefix = !name_spec.first.empty() ? name_spec.first : args_spec.first;
                const std::string nested_name   = !name_spec.first.empty() ? name_spec.second : effective_name_key;
                const std::string nested_args   = !args_spec.first.empty() ? args_spec.second : effective_args_key;
                auto inner_field = p.choice({
                    p.literal("\"" + nested_name + "\"") + ws + p.literal(":") + p.commit() + ws + p.atomic(p.literal("\"") + p.tool_name(p.string_content('"')) + p.literal("\"")),
                    p.literal("\"" + nested_args + "\"") + ws + p.literal(":") + p.commit() + ws + json_args,
                    extra_kv,
                });
                auto outer_field = p.literal("\"" + nested_prefix + "\"") + ws + p.literal(":") + p.commit() + ws + json_obj_of(inner_field, false);
                if (!format.id_field.empty() && parse_key_spec(format.id_field).first.empty()) { outer_field |= make_id_kv(format.id_field, true); }
                if (!format.gen_id_field.empty() && parse_key_spec(format.gen_id_field).first.empty()) { outer_field |= make_id_kv(format.gen_id_field, true); }
                outer_field |= extra_kv;
                return p.tool(p.tool_open(p.literal("{")) + p.commit() + ws + outer_field +
                              p.zero_or_more(ws + p.literal(",") + p.commit() + ws + outer_field) + ws + p.tool_close(p.literal("}")));
            }
            if (!has_marker) {
                // Require both name_key and args_key before committing so prose JSON objects stay content.
                auto opt_type = p.optional(p.literal("\"type\"") + ws + p.literal(":") + ws + p.literal("\"function\"") + ws + p.literal(",") + ws);
                auto opt_id   = p.eps();
                if (!format.id_field.empty()) { opt_id = opt_id + p.optional(make_id_kv(format.id_field, false) + ws + p.literal(",") + ws); }
                if (!format.gen_id_field.empty()) { opt_id = opt_id + p.optional(make_id_kv(format.gen_id_field, false) + ws + p.literal(",") + ws); }
                auto bare_open = p.atomic(
                    p.tool_open(p.literal("{")) + ws + opt_type + opt_id +
                    p.literal("\"" + effective_name_key + "\"") + ws + p.literal(":") + ws + p.literal("\"") + p.tool_name(p.string_content('"')) + p.literal("\"") +
                    ws + p.literal(",") + ws + opt_id +
                    p.literal("\"" + effective_args_key + "\"") + ws + p.literal(":") + ws + p.peek(p.literal("{") | (p.literal("\"") + ws + p.literal("{"))));
                auto trailing = extra_kv;
                if (!format.id_field.empty()) { trailing = make_id_kv(format.id_field, true) | trailing; }
                if (!format.gen_id_field.empty()) { trailing = make_id_kv(format.gen_id_field, true) | trailing; }
                return p.tool(bare_open + p.commit() + json_args +
                              p.zero_or_more(ws + p.literal(",") + p.commit() + ws + trailing) + ws + p.tool_close(p.literal("}")));
            }
            auto field = p.choice({
                p.literal("\"" + effective_name_key + "\"") + ws + p.literal(":") + p.commit() + ws + p.atomic(p.literal("\"") + p.tool_name(p.string_content('"')) + p.literal("\"")),
                p.literal("\"" + effective_args_key + "\"") + ws + p.literal(":") + p.commit() + ws + json_args,
            });
            if (!format.id_field.empty()) { field |= make_id_kv(format.id_field, true); }
            if (!format.gen_id_field.empty()) { field |= make_id_kv(format.gen_id_field, true); }
            field |= extra_kv;
            return p.tool(p.tool_open(p.literal("{")) + p.commit() + ws + field +
                          p.zero_or_more(ws + p.literal(",") + p.commit() + ws + field) + ws + p.tool_close(p.literal("}")));
        });

        if (!has_marker) {
            return wrap_unconstrained_content(ctx, p.literal("{"), p.rule("tool-calls", p.one_or_more(single_call + ws)));
        }

        const bool per_call_mode = format.section_start.empty() && !format.per_call_start.empty();
        auto open_marker  = marker_trimmed(p, per_call_mode ? format.per_call_start : format.section_start);
        auto close_marker = marker_trimmed(p, per_call_mode ? format.per_call_end : format.section_end);
        auto call_list    = format.tools_array_wrapped
            ? (p.literal("[") + p.commit() + ws + (p.literal("]") | (single_call + p.zero_or_more(ws + p.literal(",") + p.commit() + ws + single_call) + ws + p.literal("]"))))
            : (single_call + p.zero_or_more(ws + p.optional(p.literal(",") + ws) + single_call));
        auto wrapped = p.rule("tool-call",
            p.atomic(open_marker + ws + p.peek(p.literal(format.tools_array_wrapped ? "[" : "{"))) + p.commit() +
            call_list + ws + close_marker + ws);
        return wrap_unconstrained_content(ctx, open_marker, per_call_mode ? p.rule("tool-calls", p.one_or_more(wrapped)) : wrapped);
    }

    auto is_strict    = [&inputs](size_t tool_index) { return inputs.is_tool_strict(tool_index); };
    auto tools_parser = p.eps();
    if (format.section_start.empty() && !format.per_call_start.empty()) {
        auto single_tool_parser = p.standard_json_tools(
            format.per_call_start, format.per_call_end, inputs.tools, inputs.parallel_tool_calls,
            inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED, name_field, args_field, format.tools_array_wrapped,
            format.fun_name_is_key, format.id_field, format.gen_id_field, format.parameter_order, format.openai_wrapper_trigger, inputs.tool_choice, is_strict);
        tools_parser = inputs.parallel_tool_calls
            ? p.trigger_rule("tool-calls", p.one_or_more(single_tool_parser + p.space()))
            : p.trigger_rule("tool-calls", single_tool_parser + p.space());
    } else {
        tools_parser = p.standard_json_tools(
            format.section_start, format.section_end, inputs.tools, inputs.parallel_tool_calls,
            inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED, name_field, args_field, format.tools_array_wrapped,
            format.fun_name_is_key, format.id_field, format.gen_id_field, format.parameter_order, format.openai_wrapper_trigger, inputs.tool_choice, is_strict);
    }

    // Handle content wrappers if present
    if (ctx.content && ctx.content->is_always_wrapped()) {
        auto wrapped_content = ctx.content->build_optional_wrapped(ctx);
        return ctx.reasoning_parser + wrapped_content + tools_parser + p.end();
    }

    std::string tool_start = "{";
    if (!format.section_start.empty()) {
        tool_start = format.section_start;
    } else if (!format.per_call_start.empty()) {
        tool_start = format.per_call_start;
    }

    return ctx.reasoning_parser + p.optional(p.content(p.until(tool_start))) + tools_parser + p.end();
}

common_peg_parser analyze_tools::build_func_parser(common_chat_peg_builder & p, const std::string & name,
                                                    const common_peg_parser & call_id_section, bool have_call_id,
                                                    const common_peg_parser & args,
                                                    std::optional<common_peg_parser> atomic_peek) const {
    auto              open           = p.tool_open(function.name_prefix + p.tool_name(p.literal(name)) + function.name_suffix);
    bool              matched_atomic = false;
    common_peg_parser func_parser    = p.eps();

    if (!function.args_separator.empty()) {
        open = open + p.space() + p.literal(function.args_separator);
    }

    if (!function.name_suffix.empty()) {
        func_parser    = open + call_id_section + p.space() + args;
        matched_atomic = true;
    } else if (have_call_id) {
        func_parser    = p.atomic(open + call_id_section) + p.space() + args;
        matched_atomic = true;
    } else if (atomic_peek.has_value()) {
        func_parser    = p.atomic(open + call_id_section + p.space() + *atomic_peek) + args;
        matched_atomic = true;
    } else {
        func_parser = open + call_id_section + p.space() + args;
    }

    if (!function.close.empty()) {
        func_parser = func_parser + p.space() + p.tool_close(p.literal(function.close));
    } else if (!format.per_call_end.empty()) {
        // When there's no func_close but there is a per_call_end marker, use peek() to ensure
        // we only emit tool_close when we can actually see the closing marker. This prevents
        // premature closing during partial parsing when we've seen e.g. "</" which could be
        // either "</tool_call>" (end) or "<arg_key>" prefix that failed to match.
        // Laguna (v4): the model may emit whitespace between the last </arg_value> and
        // </tool_call> even though the template renders them tight. Tolerate optional
        // leading space in the close lookahead so the tool call still closes.
        auto close_peek = arguments.tolerate_intertag_whitespace
                              ? p.peek(p.space() + p.literal(format.per_call_end))
                              : p.peek(p.literal(format.per_call_end));
        func_parser = func_parser + p.tool_close(close_peek);
    } else {
        func_parser = func_parser + p.tool_close(p.space());  // force this to process tool closing callbacks in mapper
    }
    if (!matched_atomic) {
        func_parser = p.atomic(func_parser);
    }
    return func_parser;
}

common_peg_parser analyze_tools::build_tool_parser_tag_json(parser_build_context & ctx) const {
    auto &       p           = ctx.p;
    const auto & inputs      = ctx.inputs;

    if (!ctx.constrained) {
        auto ws = p.space();
        const bool have_call_id = call_id.pos == call_id_position::BETWEEN_FUNC_AND_ARGS && !call_id.prefix.empty() &&
                                  (!call_id.suffix.empty() || !arguments.start.empty());
        auto call_id_section = p.eps();
        if (have_call_id) {
            auto cid_pre = marker_trimmed(p, call_id.prefix);
            auto cid_suf = marker_trimmed(p, !call_id.suffix.empty() ? call_id.suffix : arguments.start);
            call_id_section = p.optional(cid_pre + p.tool_id(p.until(cid_suf))) + (!call_id.suffix.empty() ? cid_suf : p.eps());
        }

        auto name_stop = p.choice({ p.literal(" "), p.literal("\t"), p.literal("\r"), p.literal("\n"), p.literal("{") });
        for (const auto & s : { function.name_suffix, function.args_separator, have_call_id ? call_id.prefix : std::string(),
                                have_call_id ? call_id.suffix : std::string(), arguments.start, function.close, format.per_call_end, format.section_end }) {
            if (!trim_whitespace(s).empty()) {
                name_stop |= marker_trimmed(p, s);
            }
        }

        auto any_name   = p.negate(name_stop) + p.until(name_stop);
        auto fn_prefix  = marker_trimmed(p, function.name_prefix);
        auto fn_suffix  = trim_whitespace(function.name_suffix).empty() ? p.eps() : (ws + marker_trimmed(p, function.name_suffix));
        auto args_sep   = trim_whitespace(function.args_separator).empty() ? p.eps() : (ws + marker_trimmed(p, function.args_separator));
        auto args_start = trim_whitespace(arguments.start).empty() ? p.eps() : (marker_trimmed(p, arguments.start) + ws);
        auto args_end   = trim_whitespace(arguments.end).empty() ? p.eps() : (ws + marker_trimmed(p, arguments.end));
        auto pc_open    = marker_trimmed(p, format.per_call_start);
        auto pc_close   = marker_trimmed(p, format.per_call_end);
        auto close_p    = !trim_whitespace(function.close).empty()
            ? (ws + p.tool_close(marker_trimmed(p, function.close)) + ws + pc_close)
            : (!trim_whitespace(format.per_call_end).empty() ? (ws + p.tool_close(pc_close)) : p.tool_close(ws));

        auto json_args = p.tool_args(p.json_object(/* committed = */ true) | p.json_string(/* committed = */ true));
        const bool has_explicit_closer = !trim_whitespace(arguments.end).empty() || !trim_whitespace(function.close).empty() ||
                                         !trim_whitespace(format.per_call_end).empty();
        const bool has_args_open       = !trim_whitespace(arguments.start).empty() || (have_call_id && !trim_whitespace(call_id.suffix).empty());
        auto args_peek = p.literal("{") | (p.literal("\"") + ws + p.literal("{"));
        if (has_explicit_closer) {
            if (!trim_whitespace(arguments.end).empty())       { args_peek |= marker_trimmed(p, arguments.end); }
            else if (!trim_whitespace(function.close).empty()) { args_peek |= marker_trimmed(p, function.close); }
            else                                               { args_peek |= marker_trimmed(p, format.per_call_end); }
        }

        auto single_call = p.rule("tool-any", [&]() {
            auto opener = p.atomic(
                pc_open + ws + p.tool_open(fn_prefix + p.tool_name(any_name) + fn_suffix + args_sep) +
                call_id_section + ws + args_start + (has_args_open ? p.eps() : p.peek(args_peek)));
            auto args_body = json_args;
            if (has_explicit_closer) {
                args_body = p.optional(json_args);
            } else if (has_args_open) {
                std::string next_marker = !trim_whitespace(format.per_call_start).empty() ? format.per_call_start
                                        : (!trim_whitespace(format.section_start).empty() ? format.section_start : function.name_prefix);
                if (!trim_whitespace(next_marker).empty()) {
                    args_body = json_args | p.peek(marker_trimmed(p, next_marker));
                }
            }
            return p.tool(opener + p.commit() + args_body + args_end + close_p + ws);
        });

        return wrap_unconstrained_section(ctx, format, trim_whitespace(function.name_prefix), single_call);
    }

    common_peg_parser tool_choice = p.choice();

    common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
        const auto & func   = tool.at("function");
        std::string  name   = func.at("name");
        const auto   schema = common_chat_tool_parameters(func);

        // Build call_id parser based on position (if supported)
        bool have_call_id = false;
        common_peg_parser call_id_section = p.eps();
        if (call_id.pos == call_id_position::BETWEEN_FUNC_AND_ARGS && !call_id.prefix.empty() &&
            (!call_id.suffix.empty() || !arguments.start.empty())) {
            if (!call_id.suffix.empty()) {
                call_id_section = p.optional(call_id.prefix + p.tool_id(p.until(call_id.suffix))) + call_id.suffix;
            } else {
                call_id_section = p.optional(call_id.prefix + p.tool_id(p.until(arguments.start)));
            }
            have_call_id = true;
        }
        auto args_parser = inputs.is_tool_strict(tool_index)
            ? p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", schema))
            : p.tool_args(p.json_object());
        if (!arguments.start.empty()) {
            args_parser = p.literal(arguments.start) + args_parser;
        }
        if (!arguments.end.empty()) {
            args_parser = args_parser + p.literal(arguments.end);
        }

        auto atomic_peek = !arguments.start.empty() ? std::optional(p.peek(p.literal(arguments.start))) : std::nullopt;
        auto func_parser = build_func_parser(p, name, call_id_section, have_call_id, args_parser, atomic_peek);
        tool_choice |= p.rule("tool-" + std::to_string(tool_index), func_parser);
    });

    auto require_calls = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;

    common_peg_parser tool_calls = p.eps();

    if (!format.per_call_start.empty()) {
        auto wrapped_call = format.per_call_start + tool_choice + format.per_call_end;
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call", wrapped_call + p.zero_or_more(p.space() + wrapped_call));
        } else {
            tool_calls = p.trigger_rule("tool-call", wrapped_call);
        }
        if (!format.section_start.empty()) {
            tool_calls = p.trigger_rule("tool-calls",
                                        p.literal(format.section_start) + p.space() + tool_calls + p.space() +
                                            (format.section_end.empty() ? p.end() : p.literal(format.section_end)));
        }
    } else {
        std::string separator = ", ";  // Default
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call", format.section_start + tool_choice +
                                                         p.zero_or_more(separator + tool_choice) + format.section_end);
        } else {
            tool_calls = p.trigger_rule("tool-call", format.section_start + tool_choice + format.section_end);
        }
    }

    if (!require_calls) {
        tool_calls = p.optional(tool_calls);
    }

    std::string trigger_marker       = !format.section_start.empty() ? format.section_start : format.per_call_start;
    auto        content_before_tools = trigger_marker.empty() ? p.eps() : p.until(trigger_marker);
    return ctx.reasoning_parser + p.optional(p.content(content_before_tools)) + tool_calls + p.end();
}

common_peg_parser analyze_tools::build_tool_parser_tag_tagged(parser_build_context & ctx) const {
    auto &       p           = ctx.p;
    const auto & inputs      = ctx.inputs;
    const bool   constrained = ctx.constrained;

    // A raw string value needs a suffix to end on, without one it is parsed as JSON
    bool raw_strings  = !arguments.value_suffix.empty();
    auto until_suffix = (constrained && raw_strings) ? p.rule("until-suffix", p.until(arguments.value_suffix)) : p.eps();

    const std::string val_suffix_trim = trim_whitespace(arguments.value_suffix);
    const std::string arg_name_end    = !arguments.name_suffix.empty() ? trim_whitespace(arguments.name_suffix) : trim_whitespace(arguments.value_prefix);
    const std::string any_key_pattern = build_negated_char_class(arg_name_end.empty() ? "" : std::string(1, arg_name_end[0]));
    auto tok = [&](const std::string & s) { return constrained ? p.literal(s) : marker_trimmed(p, s); };

    auto loose_arg_close = [&]() {
        if (!raw_strings) { return p.tool_arg_close(p.eps()) + p.space(); }
        return p.rule("tagged-arg-close", [&]() { return p.tool_arg_close(tok(val_suffix_trim)) + p.space(); });
    };
    auto loose_arg_string = [&]() {
        if (!raw_strings) { return p.eps(); }
        return p.rule("tagged-arg-string", [&]() {
            auto delim = tok(val_suffix_trim);
            return p.through(p.tool_arg_string_value(p.until(delim)), { { p.tool_arg_close(delim), p.space() } });
        });
    };
    auto loose_typed_or_string = [&](const common_peg_parser & typed_val) {
        if (!raw_strings) { return p.tool_arg_json_value(typed_val) + loose_arg_close(); }
        auto expr = p.atomic(p.space() + p.tool_arg_json_value(typed_val) + p.space() + loose_arg_close()) | loose_arg_string();
        return constrained ? p.gbnf(expr, "tagged-arg-string") : expr;
    };
    auto loose_arg_open = [&](const common_peg_parser & name_parser) {
        auto open = p.tool_arg_open(tok(arguments.name_prefix) + p.tool_arg_name(name_parser) + tok(trim_whitespace(arguments.name_suffix)));
        return (!arguments.name_suffix.empty() && !arguments.value_prefix.empty())
            ? (open + p.space() + tok(trim_whitespace(arguments.value_prefix)))
            : (open + tok(arguments.value_prefix));
    };
    auto loose_arg_any = [&]() {
        return p.rule("tagged-arg-any", [&]() {
            return p.tool_arg(loose_arg_open(p.chars(any_key_pattern, 1, -1)) +
                              loose_typed_or_string(json_value_for_types(p, common_chat_schema::type_set::all())));
        });
    };
    auto build_loose_args = [&](const json & func) {
        auto loose_args = p.choice();
        foreach_parameter(func, [&](size_t, const common_chat_schema_property & param, const common_chat_schema_document_ptr &) {
            auto types = param.schema->value_types();
            auto val   = !types.has(common_chat_schema::TYPE_STRING)     ? loose_typed_or_string(p.json())
                       : types.is_only(common_chat_schema::TYPE_STRING)  ? (raw_strings ? loose_arg_string() : loose_typed_or_string(p.json()))
                                                                         : loose_typed_or_string(json_value_for_types(p, types));
            loose_args |= p.tool_arg(loose_arg_open(p.literal(param.name)) + val);
        });
        loose_args |= loose_arg_any();
        return constrained ? p.gbnf(p.zero_or_more(loose_args), "tagged-arg-any*") : p.zero_or_more(loose_args);
    };

    const bool have_call_id = call_id.pos == call_id_position::BETWEEN_FUNC_AND_ARGS && !call_id.prefix.empty() &&
                              (!call_id.suffix.empty() || !arguments.start.empty());
    auto call_id_section = p.eps();
    if (have_call_id) {
        auto cid_pre = tok(call_id.prefix);
        auto cid_suf = tok(!call_id.suffix.empty() ? call_id.suffix : arguments.start);
        call_id_section = p.optional(cid_pre + p.tool_id(p.until(cid_suf)) + (!call_id.suffix.empty() ? cid_suf : p.eps()));
    }

    if (!constrained) {
        auto ws         = p.space();
        auto fn_prefix  = marker_trimmed(p, function.name_prefix);
        auto fn_suffix  = marker_trimmed(p, function.name_suffix);
        auto args_sep   = trim_whitespace(function.args_separator).empty() ? p.eps() : (ws + marker_trimmed(p, function.args_separator));
        auto args_start = trim_whitespace(arguments.start).empty() ? p.eps() : (marker_trimmed(p, arguments.start) + ws);
        auto args_end   = trim_whitespace(arguments.end).empty() ? p.eps() : (ws + marker_trimmed(p, arguments.end));
        auto pc_open    = marker_trimmed(p, format.per_call_start);
        auto pc_close   = marker_trimmed(p, format.per_call_end);
        auto fn_close   = marker_trimmed(p, function.close);
        auto close_p    = !trim_whitespace(function.close).empty()
            ? (ws + p.tool_close(fn_close) + ws + pc_close)
            : (!trim_whitespace(format.per_call_end).empty() ? (ws + p.tool_close(pc_close)) : p.tool_close(ws));

        auto confirm_next = p.choice();
        for (const auto & s : { arguments.name_prefix, arguments.start, function.close, format.per_call_end, format.section_end }) {
            if (!trim_whitespace(s).empty()) {
                confirm_next |= marker_trimmed(p, s);
            }
        }
        auto build_call = [&](const common_peg_parser & name_p, const common_peg_parser & args_p) {
            auto opener = p.atomic(pc_open + ws + p.tool_open(fn_prefix + p.tool_name(name_p) + fn_suffix + args_sep) +
                                   call_id_section + ws + p.peek(confirm_next));
            return p.tool(opener + p.commit() + args_start + p.tool_args(args_p) + args_end + close_p + ws);
        };

        auto tool_choice = p.choice();
        common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
            const auto & func = tool.at("function");
            tool_choice |= p.rule("tool-" + std::to_string(tool_index),
                                  build_call(p.literal(func.at("name").get<std::string>()), build_loose_args(func)));
        });

        auto name_stop = p.choice({ p.literal("\r"), p.literal("\n") });
        if (!trim_whitespace(function.name_suffix).empty()) {
            name_stop |= fn_suffix;
        } else {
            name_stop |= p.literal(" ") | p.literal("\t");
            for (const auto & s : { function.args_separator, arguments.name_prefix, have_call_id ? call_id.prefix : std::string(),
                                    arguments.start, function.close, format.per_call_end, format.section_end }) {
                if (!trim_whitespace(s).empty()) {
                    name_stop |= marker_trimmed(p, s);
                }
            }
        }
        tool_choice |= p.rule("tool-any", build_call(p.negate(name_stop) + p.until(name_stop), p.zero_or_more(loose_arg_any())));
        return wrap_unconstrained_section(ctx, format, trim_whitespace(function.name_prefix), tool_choice);
    }

    common_peg_parser tool_choice = p.choice();

    common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
        const auto & func = tool.at("function");
        std::string  name = func.at("name");

        common_peg_parser args_seq          = p.eps();
        bool              has_required_args = false;
        if (inputs.is_tool_strict(tool_index)) {
            // Build parser for each argument, separating required and optional
            std::vector<common_peg_parser> required_parsers;
            std::vector<common_peg_parser> optional_parsers;
            foreach_parameter(func, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
                auto arg =
                    p.tool_arg(p.tool_arg_open(arguments.name_prefix + p.tool_arg_name(p.literal(param.name)) +
                                               arguments.name_suffix) +
                               arguments.value_prefix +
                               (raw_strings && param.schema->may_be_string() ?
                                    p.through(p.tool_arg_string_value(until_suffix),
                                        p.tool_arg_close(p.literal(arguments.value_suffix))) :
                                    (p.tool_arg_json_value(p.schema(
                                        p.json(), "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index) + "-schema", doc, *param.schema)) +
                                        p.tool_arg_close(p.literal(arguments.value_suffix)))));

                auto named_arg = p.rule("tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index), arg);
                if (param.required) {
                    required_parsers.push_back(named_arg);
                } else {
                    optional_parsers.push_back(named_arg);
                }
            });

            has_required_args = !required_parsers.empty();

            // Build required arg sequence in definition order
            for (size_t i = 0; i < required_parsers.size(); i++) {
                if (i > 0) {
                    args_seq = args_seq + p.space();
                }
                args_seq = args_seq + required_parsers[i];
            }

            // Build optional args with flexible ordering
            if (!optional_parsers.empty()) {
                common_peg_parser any_opt = p.choice();
                for (const auto & opt : optional_parsers) {
                    any_opt |= opt;
                }
                args_seq = args_seq + p.repeat(p.space() + any_opt, 0, -1);
            }
        } else {
            args_seq = build_loose_args(func);
        }

        if (!arguments.start.empty()) {
            args_seq = p.literal(arguments.start) + args_seq;
        }
        if (!arguments.end.empty()) {
            args_seq = args_seq + p.literal(arguments.end);
        }

        // Only peek for an arg tag when there are required args that must follow.
        // When all args are optional, the model may emit no arg tags at all (#20650).
        auto atomic_peek = (!arguments.name_prefix.empty() && has_required_args) ?
            std::optional(p.peek(p.literal(arguments.name_prefix))) : std::nullopt;
        auto func_parser = build_func_parser(p, name, call_id_section, have_call_id, args_seq, atomic_peek);
        tool_choice |= p.rule("tool-" + std::to_string(tool_index), func_parser);
    });

    auto require_tools = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;

    common_peg_parser tool_calls = p.eps();

    if (!format.per_call_start.empty()) {
        auto wrapped_call = format.per_call_start + p.space() + tool_choice + p.space() + format.per_call_end;
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call", wrapped_call + p.zero_or_more(p.space() + wrapped_call) + p.space());
        } else {
            tool_calls = p.trigger_rule("tool-call", wrapped_call + p.space());
        }
        if (!format.section_start.empty()) {
            tool_calls = p.trigger_rule("tool-calls",
                                        p.literal(format.section_start) + p.space() + tool_calls + p.space() +
                                            (format.section_end.empty() ? p.end() : p.literal(format.section_end) + p.space()));
        }
    } else {
        std::string separator = ", ";  // Default

        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call", format.section_start + p.space() + tool_choice +
                                                         p.zero_or_more(separator + tool_choice) + p.space() +
                                                         format.section_end);
        } else {
            tool_calls = p.trigger_rule(
                "tool-call", format.section_start + p.space() + tool_choice + p.space() + format.section_end);
        }
    }

    if (!require_tools) {
        tool_calls = p.optional(tool_calls);
    }

    std::string trigger_marker       = !format.section_start.empty() ? format.section_start : format.per_call_start;
    auto        content_before_tools = trigger_marker.empty() ? p.eps() : p.until(trigger_marker);
    return ctx.reasoning_parser + p.optional(p.content(content_before_tools)) + tool_calls + p.end();
}

}  // namespace autoparser

namespace {

struct autoparser_dialect final : common_chat_dialect {
    std::unique_ptr<autoparser::autoparser> analysis;
    std::string                             analysis_error;

    explicit autoparser_dialect(const common_chat_template & tmpl) {
        // The analysis depends only on the template, so run it once here instead of on every apply.
        // A failure is kept for init() to report, so a bad template still loads like it did before.
        try {
            analysis = std::make_unique<autoparser::autoparser>();
            analysis->analyze_template(tmpl);
        } catch (const std::exception & e) {
            analysis.reset();
            analysis_error = e.what();
        }
    }

    const char * name() const override { return "Autoparser"; }

    common_chat_params init(
            const common_chat_template & tmpl,
            const common_chat_generation_params & inputs) const override {
        if (!analysis) {
            throw std::invalid_argument("Unable to generate parser for this template. Automatic parser generation failed: " + analysis_error);
        }

        try {
            LOG_DBG("%s: using differential autoparser\n", __func__);
            auto data = autoparser::peg_generator::generate_parser(tmpl, inputs, *analysis);
            const auto & arena = data.parser;
            LOG_DBG("%s: generated parser:\n%s\n\nparser generation prompt: %s\n", __func__, arena.dump(arena.root()).c_str(), data.generation_prompt.c_str());
            return data;
        } catch (const std::exception & e) {
            throw std::invalid_argument(std::string("Unable to generate parser for this template. Automatic parser generation failed: ") + e.what());
        }
    }
};

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_autoparser(const common_chat_template & tmpl) {
    return std::make_unique<autoparser_dialect>(tmpl);
}
