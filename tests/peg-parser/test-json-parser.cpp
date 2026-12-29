#include "tests.h"

void test_json_parser(testing &t) {
    // Test parsing a simple JSON object
    t.test("simple JSON object parsing", [](testing &t) {
        auto json = build_peg_parser([](common_peg_parser_builder & p) { return p.json(); });

        std::string    input = R"({"name": "test", "value": 42, "flag": true})";
        common_peg_parse_context ctx(input);

        auto result = json.parse(ctx);

        t.assert_equal("result_is_success", true, result.success());
        t.assert_equal("result_end", input.size(), result.end);
    });

    // Test parsing a JSON array with mixed types
    t.test("JSON array with mixed types", [](testing &t) {
        auto json = build_peg_parser([](common_peg_parser_builder & p) { return p.json(); });

        std::string    input = R"([1, "hello", true, null, 3.14])";
        common_peg_parse_context ctx(input);

        auto result = json.parse(ctx);

        t.assert_equal("result_is_success", true, result.success());
        t.assert_equal("result_end", input.size(), result.end);
    });

    // Test parsing nested JSON with objects and arrays
    t.test("nested JSON with objects and arrays", [](testing &t) {
        auto json = build_peg_parser([](common_peg_parser_builder & p) { return p.json(); });

        std::string input =
            R"({"users": [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}], "count": 2, "metadata": {"version": "1.0", "tags": ["admin", "user"]}})";
        common_peg_parse_context ctx(input);

        auto result = json.parse(ctx);

        t.assert_equal("result_is_success", true, result.success());
        t.assert_equal("result_end", input.size(), result.end);
    });

    // Test need_more_input() parsing - incomplete object
    t.test("need_more_input() parsing - incomplete object", [](testing &t) {
        auto json = build_peg_parser([](common_peg_parser_builder & p) { return p.json(); });

        std::string    input = R"({"name": "test", "value": )";
        common_peg_parse_context ctx(input, COMMON_PEG_PARSE_FLAG_LENIENT);

        auto result = json.parse(ctx);

        t.assert_equal("result_is_need_more_input", true, result.need_more_input());
    });

    // Test need_more_input() parsing - incomplete array
    t.test("need_more_input() parsing - incomplete array", [](testing &t) {
        auto json = build_peg_parser([](common_peg_parser_builder & p) { return p.json(); });

        std::string    input = R"([1, 2, 3, )";
        common_peg_parse_context ctx(input, COMMON_PEG_PARSE_FLAG_LENIENT);

        auto result = json.parse(ctx);

        t.assert_equal("result_is_need_more_input", true, result.need_more_input());
    });

    // Test need_more_input() parsing - incomplete nested structure
    t.test("need_more_input() parsing - incomplete nested structure", [](testing &t) {
        auto json = build_peg_parser([](common_peg_parser_builder & p) { return p.json(); });

        std::string    input = R"({"data": {"nested": )";
        common_peg_parse_context ctx(input, COMMON_PEG_PARSE_FLAG_LENIENT);

        auto result = json.parse(ctx);

        t.assert_equal("result_is_need_more_input", true, result.need_more_input());
    });

    // Test need_more_input() parsing - incomplete escape sequence in a string value
    t.test("need_more_input() parsing - incomplete escape sequence", [](testing &t) {
        auto json = build_peg_parser([](common_peg_parser_builder & p) { return p.json(); });

        std::vector<std::string> inputs {
            R"({"text": "hello\)",     // dangling backslash
            R"({"text": "hello\u)",    // incomplete unicode escape sequence
            R"({"text": "hello\u00)",
        };

        for (const auto & input : inputs) {
            t.test(input, [&](testing &t) {
                common_peg_parse_context ctx(input, COMMON_PEG_PARSE_FLAG_LENIENT);

                auto result = json.parse(ctx);

                t.assert_equal("result_is_need_more_input", true, result.need_more_input());

                // the incomplete escape sequence is not part of the partial value
                t.assert_equal("result_end", input.find('\\'), result.end);
            });
        }
    });

    t.test("object member", [](testing &t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            return p.json_member("name", "\"" + p.chars("[a-z]") + "\"");
        });

        t.test("success", [&](testing &t) {
            std::string input = R"("name": "bob")";
            common_peg_parse_context ctx(input);

            auto result = parser.parse(ctx);
            t.assert_true("success", result.success());
        });

        t.test("partial", [&](testing &t) {
            std::string input = R"("name": "bo)";
            common_peg_parse_context ctx(input, COMMON_PEG_PARSE_FLAG_LENIENT);

            auto result = parser.parse(ctx);
            t.assert_true("need more input", result.need_more_input());
        });

        t.test("failed", [&](testing &t) {
            std::string input = R"([])";
            common_peg_parse_context ctx(input);

            auto result = parser.parse(ctx);
            t.assert_true("fail", result.fail());
        });
    });

    // json-value is entered once per level
    t.test("deep JSON", [](testing &t) {
        auto json = build_peg_parser([](common_peg_parser_builder & p) { return p.json(); });

        const auto parse = [&](size_t depth) {
            std::string input = std::string(depth, '[') + std::string(depth, ']');
            common_peg_parse_context ctx(input);
            try {
                return json.parse(ctx).success() ? std::string() : std::string("fail");
            } catch (const common_peg_recursion_error & e) {
                return std::string(e.what());
            }
        };

        t.assert_equal("64 levels", std::string(), parse(64));
        t.assert_true("65 levels", parse(65).find("nested more than 64 levels deep") != std::string::npos);
        t.assert_true("100000 levels", parse(100000).find("nested more than 64 levels deep") != std::string::npos);
    });

    t.test("committed JSON", [](testing &t) {
        common_peg_tokens specials;
        specials.ids.emplace("<|end|>", 1000);
        specials.tokens.emplace(1000, common_peg_token{ "<|end|>", LLAMA_TOKEN_ATTR_CONTROL });

        common_peg_parser_builder builder(specials);
        builder.set_root(builder.tag("obj", builder.json_object(/* committed = */ true)));
        auto parser = builder.build();

        {
            common_peg_parse_context ctx(R"({"a": [1, "ok"], "b": true})");
            auto result = parser.parse(ctx);
            t.assert_true("valid succeeds", result.success());
        }

        // Malformed JSON after opening delimiter returns ERROR preserving partial span
        {
            std::string input = R"({"a": "ok", invalid)";
            common_peg_parse_context ctx(input, COMMON_PEG_PARSE_FLAG_LENIENT);
            auto result = parser.parse(ctx);
            t.assert_true("malformed returns error", result.error());
            t.assert_equal("error stops at invalid token", input.find("invalid"), result.end);
            t.assert_equal("partial AST preserved", (size_t) 1, result.nodes.size());
            t.assert_equal("partial AST text", std::string(R"({"a": "ok", )"), std::string(ctx.ast.get(result.nodes[0]).text));
        }

        // Registered special token inside a JSON string returns ERROR at the token boundary
        {
            std::string prefix = R"({"a": "hello)";
            std::string tok    = "<|end|>";
            std::string suffix = "rest";
            std::string input  = prefix + tok + suffix;
            std::vector<llama_token> tokens(input.size(), LLAMA_TOKEN_NULL);
            tokens[prefix.size()] = 1000;

            common_peg_parse_context ctx(input, tokens, COMMON_PEG_PARSE_FLAG_LENIENT);
            auto result = parser.parse(ctx);
            t.assert_true("special token in string returns error", result.error());
            t.assert_equal("error stops before special token", prefix.size(), result.end);
            t.assert_equal("partial AST text before special token", prefix, std::string(ctx.ast.get(result.nodes[0]).text));
        }
    });
}
