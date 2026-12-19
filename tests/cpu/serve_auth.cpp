#include "serve/auth.h"
#include "test_support.h"

#include <string>

namespace {

using namespace seppia;
using serve::keys_match;
using serve::presented_key;
using serve::route_needs_key;

void test_keys_match() {
    SEPPIA_TEST_CHECK(keys_match("s3cret", "s3cret"));
    SEPPIA_TEST_CHECK(!keys_match("s3cret", "s3creT"));
    SEPPIA_TEST_CHECK(!keys_match("s3cre", "s3cret"));
    SEPPIA_TEST_CHECK(!keys_match("s3crett", "s3cret"));
    SEPPIA_TEST_CHECK(!keys_match("", "s3cret"));
    SEPPIA_TEST_CHECK(!keys_match("s3cret", ""));
    SEPPIA_TEST_CHECK(keys_match("", ""));
    SEPPIA_TEST_CHECK(!keys_match("aaaaaaab", "aaaaaaaa"));
    SEPPIA_TEST_CHECK(!keys_match("baaaaaaa", "aaaaaaaa"));
}

void test_presented_key() {
    SEPPIA_TEST_EQ(presented_key("from-x", "Bearer from-auth"), std::string("from-x"));

    SEPPIA_TEST_EQ(presented_key("", "Bearer tok"), std::string("tok"));
    SEPPIA_TEST_EQ(presented_key("", "bearer tok"), std::string("tok"));
    SEPPIA_TEST_EQ(presented_key("", "BEARER tok"), std::string("tok"));
    SEPPIA_TEST_EQ(presented_key("", "BeArEr tok"), std::string("tok"));

    SEPPIA_TEST_EQ(presented_key("  spaced  ", ""), std::string("spaced"));
    SEPPIA_TEST_EQ(presented_key("", "Bearer   tok  "), std::string("tok"));

    SEPPIA_TEST_EQ(presented_key("", ""), std::string(""));
    SEPPIA_TEST_EQ(presented_key("   ", ""), std::string(""));
    SEPPIA_TEST_EQ(presented_key("", "Bearer"), std::string(""));
    SEPPIA_TEST_EQ(presented_key("", "Bearer "), std::string(""));
    SEPPIA_TEST_EQ(presented_key("", "Basic dXNlcjpwYXNz"), std::string(""));
    SEPPIA_TEST_EQ(presented_key("", "tok"), std::string(""));
    SEPPIA_TEST_EQ(presented_key("", "Bearer a.b-c_d"), std::string("a.b-c_d"));
}

void test_route_needs_key() {
    SEPPIA_TEST_CHECK(route_needs_key("/v1/models"));
    SEPPIA_TEST_CHECK(route_needs_key("/v1/chat/completions"));
    SEPPIA_TEST_CHECK(route_needs_key("/v1/stats"));
    SEPPIA_TEST_CHECK(route_needs_key("/v1/logs"));
    SEPPIA_TEST_CHECK(route_needs_key("/v1/models/qwen4-35b-a3b"));

    SEPPIA_TEST_CHECK(!route_needs_key("/"));
    SEPPIA_TEST_CHECK(!route_needs_key("/index.html"));
    SEPPIA_TEST_CHECK(!route_needs_key("/health"));

    SEPPIA_TEST_CHECK(!route_needs_key("/v1"));
    SEPPIA_TEST_CHECK(!route_needs_key("/v10/models"));
    SEPPIA_TEST_CHECK(!route_needs_key("/api/v1/models"));
    SEPPIA_TEST_CHECK(!route_needs_key(""));
}

}  // namespace

int main() {
    return seppia::test::run("serve_auth", [] {
        test_keys_match();
        test_presented_key();
        test_route_needs_key();
    });
}
