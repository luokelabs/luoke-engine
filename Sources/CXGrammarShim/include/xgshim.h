// xgrammar 的 C 接口：只包引擎用到的那几样。出错时返回 NULL / false，*error 是一段要用 xgs_string_free 还掉的说明。
#ifndef LUOKE_XGSHIM_H
#define LUOKE_XGSHIM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct xgs_tokenizer xgs_tokenizer;
typedef struct xgs_compiler xgs_compiler;
typedef struct xgs_grammar xgs_grammar;
typedef struct xgs_matcher xgs_matcher;

void xgs_string_free(char* s);

// 从 tokenizer.json 的全文认出词表是哪一种写法。返回一段 JSON：{"vocab_type": 0|1|2, "add_prefix_space": bool}，
// 用 xgs_string_free 还掉。
char* xgs_detect_metadata(const char* hf_tokenizer_json, size_t json_length, char** error);

// tokens[i]（长 lengths[i]）是编号 i 的 token 在词表里的写法；vocab_type、add_prefix_space 取自上面那段 JSON；
// stop_ids 是结束符。
xgs_tokenizer* xgs_tokenizer_new(const char* const* tokens, const size_t* lengths, int32_t count,
                                 int32_t vocab_type, bool add_prefix_space,
                                 const int32_t* stop_ids, int32_t stop_count, char** error);
void xgs_tokenizer_free(xgs_tokenizer* t);
// 编号 id 的 token 解出来的字节（词表里的写法还原成它真正出的字），长度写进 length；不带结尾的 0，跟着 t 一起失效。
// 编号越界返回 NULL。
const char* xgs_tokenizer_decoded(const xgs_tokenizer* t, int32_t id, size_t* length);

// cache_limit_bytes 是编译结果缓存的上限（字节），-1 是不限（xgrammar 的默认）。满了按最久没用的先丢。
xgs_compiler* xgs_compiler_new(const xgs_tokenizer* t, int64_t cache_limit_bytes, char** error);
void xgs_compiler_free(xgs_compiler* c);
// 编译结果的缓存现在约占多少字节（xgrammar 自己估的）
int64_t xgs_compiler_cache_bytes(const xgs_compiler* c);

// max_whitespace < 0 表示不限
xgs_grammar* xgs_compile_json_schema(xgs_compiler* c, const char* schema, int32_t max_whitespace, char** error);
xgs_grammar* xgs_compile_builtin_json(xgs_compiler* c, char** error);
void xgs_grammar_free(xgs_grammar* g);

xgs_matcher* xgs_matcher_new(const xgs_grammar* g, char** error);
void xgs_matcher_free(xgs_matcher* m);
bool xgs_matcher_accept(xgs_matcher* m, int32_t token);
bool xgs_matcher_terminated(const xgs_matcher* m);
// 遮罩要多少个 int32
int32_t xgs_bitmask_words(int32_t vocab_size);
// 把下一个 token 许不许出写进 mask（第 i 位是 1 表示编号 i 的 token 许出）。返回 false 表示全都许出。
bool xgs_matcher_fill(xgs_matcher* m, int32_t* mask, int32_t words, char** error);

#ifdef __cplusplus
}
#endif

#endif
