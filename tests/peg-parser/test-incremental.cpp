#include "tests.h"

#include "peg-parser.h"

#include <algorithm>
#include <functional>
#include <sstream>
#include <string>

// Renders a result and every AST node it reaches, so two parses can be compared
static std::string describe(const common_peg_parse_context & ctx, const common_peg_parse_result & result) {
    std::ostringstream out;
    out << common_peg_parse_result_type_name(result.type) << " " << result.start << ".." << result.end;
    for (const auto & invalid : result.invalid_utf8) {
        out << " invalid@" << invalid.pos << "+" << invalid.len;
    }
    out << "\n";

    std::function<void(common_peg_ast_id, int)> walk = [&](common_peg_ast_id id, int depth) {
        const auto & node = ctx.ast.get(id);
        out << std::string(depth * 2, ' ') << (node.rule.empty() ? "tag " + node.tag : "rule " + node.rule)
            << " " << node.start << ".." << node.end << (node.is_partial ? " partial" : "")
            << " '" << node.text << "'";
        for (const auto & invalid : node.invalid_utf8) {
            out << " invalid@" << invalid.pos << "+" << invalid.len;
        }
        out << "\n";
        for (auto child : node.children) {
            walk(child, depth + 1);
        }
    };
    for (auto id : result.nodes) {
        walk(id, 1);
    }
    return out.str();
}

// Appends input in chunks of chunk bytes, and checks each result against a fresh lenient parse of the same prefix and the final one against a parse of the complete input
static void check_incremental(testing & t, const common_peg_arena & arena, const std::string & input, size_t chunk) {
    common_peg_incremental_parse inc;

    size_t pos = 0;
    do {
        size_t n = std::min(chunk, input.size() - pos);
        inc.append(arena, input.substr(pos, n));
        pos += n;

        common_peg_parse_context ctx(input.substr(0, pos), COMMON_PEG_PARSE_FLAG_LENIENT);
        auto expected = arena.parse(ctx);
        if (!t.assert_equal("prefix of " + std::to_string(pos) + " bytes", describe(ctx, expected), describe(inc.context(), inc.result()))) {
            return;
        }
        if (!t.assert_equal("one token entry per byte", inc.context().input.size(), inc.context().tokens.size())) {
            return;
        }
    } while (pos < input.size());

    common_peg_parse_context ctx(input, COMMON_PEG_PARSE_FLAG_LENIENT | COMMON_PEG_PARSE_FLAG_COMPLETE);
    auto expected = arena.parse(ctx);
    inc.finish(arena);
    t.assert_equal("finish", describe(ctx, expected), describe(inc.context(), inc.result()));
}

static void check_all_chunk_sizes(testing & t, const common_peg_arena & arena, const std::vector<std::string> & inputs) {
    for (size_t i = 0; i < inputs.size(); i++) {
        for (size_t chunk : { 1, 2, 3, 7, 64 }) {
            t.test("input " + std::to_string(i) + ", chunks of " + std::to_string(chunk), [&](testing & t) {
                check_incremental(t, arena, inputs[i], chunk);
            });
        }
    }
}

void test_incremental(testing & t) {
    t.test("json", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) { return p.json() + p.space() + p.end(); });

        std::string long_doc = "[";
        for (int i = 0; i < 40; i++) {
            long_doc += std::string(i ? ", " : "") + R"({"id": )" + std::to_string(i) + R"(, "name": "item \")" +
                        std::to_string(i) + R"(\" café 中", "score": -12.5e-3, "ok": true, "none": null})";
        }
        long_doc += "]";

        check_all_chunk_sizes(t, arena, {
            R"({"a": [1, 22, 333], "b": {"c": "d\n\"e\""}, "f": false})",
            "  {\"k\": \"\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80\"}  ",
            "[1, 2.5, -3e10, 0, 12",
            "{\"a\": tru",
            long_doc,
        });
    });

    // until stops before a partial delimiter, so the delimiter test after it must run again when the rest arrives
    t.test("until", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) {
            return p.rule("content", p.until("</tool>")) + p.literal("</tool>") + p.rule("rest", p.rest());
        });

        check_all_chunk_sizes(t, arena, {
            "abc</tool>def",
            "a</to</tox</tool</tool>",
            "</tool>",
            "caf\xC3\xA9 \xE4\xB8\xAD</tool>\xF0\x9F\x98\x80",
            "bad \xFF\xFE bytes </t\xFFool> and </tool> after \xC3",
            "no delimiter at all",
        });
    });

    t.test("until one of", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) {
            auto item = p.rule("text", p.until_one_of({ "<a>", "<ab>", "</x>" })) + p.choice({ p.literal("<a>"), p.literal("<ab>") });
            return p.zero_or_more(item) + p.rule("tail", p.until("</x>")) + p.literal("</x>");
        });

        check_all_chunk_sizes(t, arena, {
            "one<a>two<ab>three</x>",
            "<a<ab<a>x</",
        });
    });

    // through tries the delimiter and the rest of each branch after the content
    t.test("through", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) {
            auto content = p.tag("content", p.until_one_of({ "<call>", "<end>" }));
            auto call    = p.through(content, { { p.literal("<call>"), p.tag("name", p.chars("[a-z]", 1, -1)) + p.literal(";") }, { p.literal("<end>") } });
            return p.one_or_more(p.rule("item", call)) + p.end();
        });

        check_all_chunk_sizes(t, arena, {
            "text<call>abc;more<end>",
            "<call>x;<call>yz;<end>",
            "cafÃ© <ca <en<call>ab",
            "no delimiter",
            "bad ÿ byte<end>tail<en",
        });
    });

    t.test("optional through", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) {
            return p.through(p.tag("content", p.until("<stop>")), { { p.literal("<stop>"), p.tag("after", p.rest()) } }, true);
        });

        check_all_chunk_sizes(t, arena, { "before<stop>after", "only content <st", "" });
    });

    // rules nest, the counters of the recursion limit must survive a resume
    t.test("nested rules", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) { return p.json() + p.end(); });

        check_all_chunk_sizes(t, arena, {
            std::string(40, '[') + "1" + std::string(40, ']'),
            std::string(20, '[') + "{\"a\": [[[1, 2], 3]]}" + std::string(20, ']'),
        });
    });

    // space succeeds at the end of the input, more spaces may follow
    t.test("space then literal", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) {
            return p.space() + p.literal("x") + p.end();
        });

        check_all_chunk_sizes(t, arena, { "   x", "x", "  y" });
    });

    // repetitions and character classes stop at the end of the input
    t.test("repetition", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) {
            auto num = p.rule("num", p.chars("[0-9]", 2, 4));
            return p.one_or_more(p.tag("item", num + p.space())) + p.optional(p.literal(";")) + p.end();
        });

        check_all_chunk_sizes(t, arena, { "12 345 6789 01;", "12 34567", "1" });
    });

    t.test("lookahead and atomic", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) {
            auto word   = p.rule("word", p.chars("[a-z]"));
            auto marker = p.literal("<end>");
            auto tagged = p.atomic(p.tag("pair", p.literal("[") + word + p.literal("=") + word + p.literal("]")));
            return p.zero_or_more(p.choice({ tagged, p.negate(marker) + p.any() })) + p.peek(marker) + marker;
        });

        check_all_chunk_sizes(t, arena, { "a[b=c]d[e=f<end>", "[x=y][z=w]<end>", "<en<end>" });
    });

    t.test("chat response", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) {
            auto reasoning = p.optional(p.literal("<think>") + p.tag("reasoning", p.until("</think>")) + p.literal("</think>") + p.space());
            auto call = p.literal("<tool_call>") + p.space() + p.tag("call", p.json()) + p.space() + p.literal("</tool_call>") + p.space();
            return reasoning + p.tag("content", p.until("<tool_call>")) + p.zero_or_more(call) + p.end();
        });

        check_all_chunk_sizes(t, arena, {
            "<think>I should call\nthe tool</think>\n\nSure.<tool_call>\n"
            R"({"name": "f", "arguments": {"x": [1, 2], "s": "a\"b"}})"
            "\n</tool_call>\n<tool_call>{\"name\": \"g\", \"arguments\": {}}</tool_call>",
            "<thi",
            "Just content with a <tool and a <tool_cal",
        });
    });

    // tokens line up with the input, a token id at the first byte of its piece
    t.test("tokens", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) { return p.rule("content", p.rest()); });

        common_peg_incremental_parse inc;
        inc.append(arena, "<s>", { 7, LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL });
        inc.append(arena, "plain");
        inc.append(arena, "ab", { 42, LLAMA_TOKEN_NULL });

        std::vector<llama_token> expected = { 7, LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL };
        expected.resize(8, LLAMA_TOKEN_NULL);
        expected.push_back(42);
        expected.push_back(LLAMA_TOKEN_NULL);

        auto str = [](const std::vector<llama_token> & tokens) {
            std::string out;
            for (auto token : tokens) {
                out += std::to_string(token) + " ";
            }
            return out;
        };

        t.assert_equal("input", std::string("<s>plainab"), inc.context().input);
        t.assert_equal("tokens", str(expected), str(inc.context().tokens));
    });

    t.test("copies resume independently", [](testing & t) {
        auto arena = build_peg_parser([](common_peg_parser_builder & p) {
            return p.rule("content", p.until("</tool>")) + p.literal("</tool>") + p.rule("rest", p.rest());
        });

        common_peg_incremental_parse a;
        a.append(arena, "short </to");

        common_peg_incremental_parse b = a;
        a.append(arena, "ol> a");
        b.append(arena, "x and a much longer piece of text that moves the input buffer </tool> b");

        common_peg_parse_context ctx_a("short </tool> a", COMMON_PEG_PARSE_FLAG_LENIENT);
        auto expected_a = arena.parse(ctx_a);
        t.assert_equal("original", describe(ctx_a, expected_a), describe(a.context(), a.result()));

        common_peg_parse_context ctx_b("short </tox and a much longer piece of text that moves the input buffer </tool> b", COMMON_PEG_PARSE_FLAG_LENIENT);
        auto expected_b = arena.parse(ctx_b);
        t.assert_equal("copy", describe(ctx_b, expected_b), describe(b.context(), b.result()));
    });
}
