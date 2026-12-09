#include "xgshim.h"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>

using namespace xgrammar;

struct xgs_tokenizer { TokenizerInfo info; };
struct xgs_compiler { GrammarCompiler compiler; };
struct xgs_grammar { CompiledGrammar grammar; };
struct xgs_matcher { GrammarMatcher matcher; };

namespace {

void set_error(char** error, const char* what) {
  if (error != nullptr) *error = strdup(what);
}

// 跑 f，有异常就记下来返回 fallback
template <typename T, typename F>
T guarded(char** error, T fallback, F f) {
  try {
    return f();
  } catch (const std::exception& e) {
    set_error(error, e.what());
  } catch (...) {
    set_error(error, "unknown error");
  }
  return fallback;
}

}  // namespace

extern "C" {

void xgs_string_free(char* s) { free(s); }

char* xgs_detect_metadata(const char* hf_tokenizer_json, size_t json_length, char** error) {
  return guarded<char*>(error, nullptr, [&]() {
    return strdup(TokenizerInfo::DetectMetadataFromHF(std::string(hf_tokenizer_json, json_length)).c_str());
  });
}

xgs_tokenizer* xgs_tokenizer_new(const char* const* tokens, const size_t* lengths, int32_t count,
                                 int32_t vocab_type, bool add_prefix_space,
                                 const int32_t* stop_ids, int32_t stop_count, char** error) {
  return guarded<xgs_tokenizer*>(error, nullptr, [&]() {
    std::vector<std::string> vocab;
    vocab.reserve(count);
    for (int32_t i = 0; i < count; ++i) vocab.emplace_back(tokens[i], lengths[i]);
    std::vector<int32_t> stops(stop_ids, stop_ids + stop_count);
    return new xgs_tokenizer{TokenizerInfo(
        vocab, static_cast<VocabType>(vocab_type), count,
        stop_count > 0 ? std::optional<std::vector<int32_t>>(stops) : std::nullopt, add_prefix_space)};
  });
}

void xgs_tokenizer_free(xgs_tokenizer* t) { delete t; }

const char* xgs_tokenizer_decoded(const xgs_tokenizer* t, int32_t id, size_t* length) {
  return guarded<const char*>(nullptr, nullptr, [&]() -> const char* {
    const std::vector<std::string>& vocab = t->info.GetDecodedVocab();
    if (id < 0 || static_cast<size_t>(id) >= vocab.size()) return nullptr;
    *length = vocab[id].size();
    return vocab[id].data();
  });
}

xgs_compiler* xgs_compiler_new(const xgs_tokenizer* t, int64_t cache_limit_bytes, char** error) {
  return guarded<xgs_compiler*>(error, nullptr, [&]() {
    return new xgs_compiler{GrammarCompiler(t->info, 8, true, cache_limit_bytes < 0 ? -1 : cache_limit_bytes)};
  });
}

void xgs_compiler_free(xgs_compiler* c) { delete c; }

int64_t xgs_compiler_cache_bytes(const xgs_compiler* c) {
  return guarded<int64_t>(nullptr, 0, [&]() { return c->compiler.GetCacheSizeBytes(); });
}

xgs_grammar* xgs_compile_json_schema(xgs_compiler* c, const char* schema, int32_t max_whitespace, char** error) {
  return guarded<xgs_grammar*>(error, nullptr, [&]() {
    return new xgs_grammar{c->compiler.CompileJSONSchema(
        std::string(schema), true, std::nullopt, std::nullopt, true,
        max_whitespace >= 0 ? std::optional<int>(max_whitespace) : std::nullopt)};
  });
}

xgs_grammar* xgs_compile_builtin_json(xgs_compiler* c, char** error) {
  return guarded<xgs_grammar*>(error, nullptr, [&]() { return new xgs_grammar{c->compiler.CompileBuiltinJSONGrammar()}; });
}

void xgs_grammar_free(xgs_grammar* g) { delete g; }

xgs_matcher* xgs_matcher_new(const xgs_grammar* g, char** error) {
  return guarded<xgs_matcher*>(error, nullptr, [&]() { return new xgs_matcher{GrammarMatcher(g->grammar)}; });
}

void xgs_matcher_free(xgs_matcher* m) { delete m; }

bool xgs_matcher_accept(xgs_matcher* m, int32_t token) {
  return guarded<bool>(nullptr, false, [&]() { return m->matcher.AcceptToken(token); });
}

bool xgs_matcher_terminated(const xgs_matcher* m) {
  return guarded<bool>(nullptr, true, [&]() { return const_cast<xgs_matcher*>(m)->matcher.IsTerminated(); });
}

int32_t xgs_bitmask_words(int32_t vocab_size) { return GetBitmaskSize(vocab_size); }

bool xgs_matcher_fill(xgs_matcher* m, int32_t* mask, int32_t words, char** error) {
  return guarded<bool>(error, false, [&]() {
    int64_t shape = words;
    DLTensor tensor;
    tensor.data = mask;
    tensor.device = DLDevice{kDLCPU, 0};
    tensor.ndim = 1;
    tensor.dtype = DLDataType{kDLInt, 32, 1};
    tensor.shape = &shape;
    tensor.strides = nullptr;
    tensor.byte_offset = 0;
    return m->matcher.FillNextTokenBitmask(&tensor);
  });
}

}  // extern "C"
