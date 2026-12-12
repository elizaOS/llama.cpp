/* ===================================================================== *
 * Local PII Routing & Token-Classification NER (ABI v22)
 *
 * Included by eliza-inference-ffi.cpp. Runs dedicated lightweight
 * BERT / ModernBERT encoder models under ctx->pii_mutex so chat LLM
 * models and KV caches are never evicted or blocked.
 * ===================================================================== */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

static inline float eliza_pii_sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

static inline char * eliza_pii_strdup(const char * s, size_t len) {
    char * out = (char *) std::malloc(len + 1);
    if (!out) return nullptr;
    if (len > 0) std::memcpy(out, s, len);
    out[len] = '\0';
    return out;
}

static inline bool eliza_utf8_is_cont(uint8_t b) {
    return (b & 0xC0u) == 0x80u;
}

/* Decode one UTF-8 codepoint starting at s[pos], advancing pos. */
static uint32_t eliza_utf8_next(const char * s, size_t len, size_t & pos) {
    const uint8_t b0 = (uint8_t) s[pos];
    if (b0 < 0x80u) {
        pos += 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < len) {
        const uint32_t cp = ((uint32_t) (b0 & 0x1Fu) << 6) |
                            ((uint32_t) ((uint8_t) s[pos + 1] & 0x3Fu));
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < len) {
        const uint32_t cp = ((uint32_t) (b0 & 0x0Fu) << 12) |
                            ((uint32_t) ((uint8_t) s[pos + 1] & 0x3Fu) << 6) |
                            ((uint32_t) ((uint8_t) s[pos + 2] & 0x3Fu));
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < len) {
        const uint32_t cp = ((uint32_t) (b0 & 0x07u) << 18) |
                            ((uint32_t) ((uint8_t) s[pos + 1] & 0x3Fu) << 12) |
                            ((uint32_t) ((uint8_t) s[pos + 2] & 0x3Fu) << 6) |
                            ((uint32_t) ((uint8_t) s[pos + 3] & 0x3Fu));
        pos += 4;
        return cp;
    }
    pos += 1;
    return 0xFFFDu;
}

/* Detect non-Latin script characters (Cyrillic, Greek, Arabic, Hebrew,
 * Devanagari, CJK, Hangul, Thai, etc.) where an English-only BERT router
 * collapses text to [UNK]. Ignores Latin Extended (<=0x024F) and common
 * general punctuation / currency / emoji symbols. */
static bool eliza_pii_has_non_latin_script(const char * text, size_t len) {
    size_t pos = 0;
    while (pos < len) {
        const uint32_t cp = eliza_utf8_next(text, len, pos);
        if (cp <= 0x024Fu) continue;                 /* Basic Latin + Latin-1 + Latin Ext A/B */
        if (cp >= 0x1E00u && cp <= 0x1EFFu) continue; /* Latin Extended Additional */
        if (cp >= 0x2000u && cp <= 0x20CFu) continue; /* General Punctuation + Currency */
        if (cp >= 0x2100u && cp <= 0x27BFu) continue; /* Letterlike, arrows, math, dingbats */
        if (cp >= 0xFE00u && cp <= 0xFE0Fu) continue; /* Variation selectors */
        if (cp >= 0x1F000u) continue;                 /* Emoji / Pictographs */
        return true;
    }
    return false;
}

static void eliza_pii_free_slot(llama_model * & model, llama_context * & lctx,
                                std::string & path, int32_t & gpu_layers, int & n_ctx) {
    if (lctx) {
        llama_free(lctx);
        lctx = nullptr;
    }
    if (model) {
        llama_model_free(model);
        model = nullptr;
    }
    path.clear();
    gpu_layers = -1;
    n_ctx = 0;
}

static int eliza_pii_load_slot_locked(
    const char * gguf_path,
    int32_t n_gpu_layers,
    enum llama_pooling_type pooling_type,
    int default_n_ctx,
    llama_model * & model,
    llama_context * & lctx,
    std::string & loaded_path,
    int32_t & loaded_gpu_layers,
    int & loaded_n_ctx,
    char ** out_error) {
    if (!gguf_path || gguf_path[0] == '\0') {
        return ELIZA_OK;
    }
    const int32_t resolved_gpu =
        n_gpu_layers >= 0
            ? n_gpu_layers
            : (eliza_bool_env_or_default("ELIZA_LLM_USE_GPU", true) ? 99 : 0);

    if (model && lctx && loaded_path == gguf_path && loaded_gpu_layers == resolved_gpu) {
        return ELIZA_OK;
    }

    eliza_pii_free_slot(model, lctx, loaded_path, loaded_gpu_layers, loaded_n_ctx);

    std::call_once(eliza_llama_backend_once, []() {
        llama_backend_init();
    });

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = resolved_gpu;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;

    llama_model * new_model = llama_model_load_from_file(gguf_path, mparams);
    if (!new_model) {
        eliza_set_error(out_error,
            std::string("[libelizainference] pii_load: failed to load model: ") + gguf_path);
        return ELIZA_ERR_BUNDLE_INVALID;
    }

    const int n_ctx_train = llama_model_n_ctx_train(new_model);
    int n_ctx = default_n_ctx;
    if (n_ctx_train > 0 && n_ctx > n_ctx_train) n_ctx = n_ctx_train;
    if (n_ctx < 64) n_ctx = 64;

    const int hw_threads = (int) std::max<unsigned int>(1u, std::thread::hardware_concurrency());
    const int pii_default_threads = std::min(4, hw_threads);
    const int pii_threads = std::max(1, eliza_int_env_or_default("ELIZA_PII_THREADS", pii_default_threads));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    cparams.n_batch = (uint32_t) n_ctx;
    cparams.n_ubatch = (uint32_t) n_ctx;
    cparams.n_threads = pii_threads;
    cparams.n_threads_batch = pii_threads;
    cparams.embeddings = true;
    cparams.pooling_type = pooling_type;

    llama_context * new_ctx = llama_init_from_model(new_model, cparams);
    if (!new_ctx) {
        llama_model_free(new_model);
        eliza_set_error(out_error,
            std::string("[libelizainference] pii_load: failed to init context for: ") + gguf_path);
        return ELIZA_ERR_FFI_FAULT;
    }

    model = new_model;
    lctx = new_ctx;
    loaded_path = gguf_path;
    loaded_gpu_layers = resolved_gpu;
    loaded_n_ctx = n_ctx;
    return ELIZA_OK;
}

static int eliza_pii_eval_rank_ids_locked(
    llama_model * model,
    llama_context * lctx,
    int n_ctx,
    const int32_t * token_ids,
    size_t n_tokens,
    std::vector<float> & out_logits,
    char ** out_error) {
    if (!model || !lctx) {
        eliza_set_error(out_error, "[libelizainference] pii_route: router model not loaded");
        return ELIZA_ERR_INVALID_ARG;
    }
    if (!token_ids || n_tokens == 0) {
        eliza_set_error(out_error, "[libelizainference] pii_route: empty token sequence");
        return ELIZA_ERR_INVALID_ARG;
    }
    const int n_cls = (int) llama_model_n_cls_out(model);
    if (n_cls <= 0) {
        eliza_set_error(out_error, "[libelizainference] pii_route: model has no classifier head (n_cls_out == 0)");
        return ELIZA_ERR_BUNDLE_INVALID;
    }
    const int32_t n_tok = (int32_t) std::min<size_t>(n_tokens, (size_t) n_ctx);

    if (llama_memory_t mem = llama_get_memory(lctx)) {
        llama_memory_clear(mem, true);
    }
    llama_set_embeddings(lctx, true);

    std::vector<llama_token> toks((size_t) n_tok);
    for (int32_t i = 0; i < n_tok; ++i) toks[(size_t) i] = (llama_token) token_ids[i];

    llama_batch batch = llama_batch_get_one(toks.data(), n_tok);
    const int rc = llama_decode(lctx, batch);
    if (rc != 0) {
        eliza_set_error(out_error,
            "[libelizainference] pii_route: llama_decode rc=" + std::to_string(rc));
        return ELIZA_ERR_FFI_FAULT;
    }
    const float * emb = llama_get_embeddings_seq(lctx, 0);
    if (!emb) {
        eliza_set_error(out_error,
            "[libelizainference] pii_route: llama_get_embeddings_seq returned NULL");
        return ELIZA_ERR_FFI_FAULT;
    }
    out_logits.assign(emb, emb + n_cls);
    return ELIZA_OK;
}

static int eliza_pii_eval_token_cls_ids_locked(
    llama_model * model,
    llama_context * lctx,
    int n_ctx,
    const int32_t * token_ids,
    size_t n_tokens,
    std::vector<float> & out_logits,
    int & out_n_cls,
    char ** out_error) {
    if (!model || !lctx) {
        eliza_set_error(out_error, "[libelizainference] pii_detect: detector model not loaded");
        return ELIZA_ERR_INVALID_ARG;
    }
    if (!token_ids || n_tokens == 0) {
        eliza_set_error(out_error, "[libelizainference] pii_detect: empty token sequence");
        return ELIZA_ERR_INVALID_ARG;
    }
    if (n_ctx <= 0 || n_tokens > (size_t) n_ctx) {
        eliza_set_error(out_error,
            "[libelizainference] pii_detect: n_tokens " + std::to_string(n_tokens) +
            " exceeds context " + std::to_string(n_ctx));
        return ELIZA_ERR_INVALID_ARG;
    }
    const int n_cls = (int) llama_model_n_cls_out(model);
    if (n_cls <= 0) {
        eliza_set_error(out_error, "[libelizainference] pii_detect: model has no classifier head (n_cls_out == 0)");
        return ELIZA_ERR_BUNDLE_INVALID;
    }

    if (llama_memory_t mem = llama_get_memory(lctx)) {
        llama_memory_clear(mem, true);
    }
    llama_set_embeddings(lctx, true);

    const int32_t n_tok = (int32_t) n_tokens;
    llama_batch batch = llama_batch_init(n_tok, 0, 1);
    batch.n_tokens = n_tok;
    for (int32_t i = 0; i < n_tok; ++i) {
        batch.token[i]     = (llama_token) token_ids[i];
        batch.pos[i]       = i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }

    const int rc = llama_decode(lctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        eliza_set_error(out_error,
            "[libelizainference] pii_detect: llama_decode rc=" + std::to_string(rc));
        return ELIZA_ERR_FFI_FAULT;
    }

    out_logits.resize((size_t) n_tok * (size_t) n_cls);
    for (int32_t i = 0; i < n_tok; ++i) {
        const float * row = llama_get_embeddings_ith(lctx, i);
        if (!row) {
            eliza_set_error(out_error,
                "[libelizainference] pii_detect: llama_get_embeddings_ith returned NULL at token " +
                std::to_string(i));
            return ELIZA_ERR_FFI_FAULT;
        }
        std::memcpy(out_logits.data() + (size_t) i * (size_t) n_cls, row, (size_t) n_cls * sizeof(float));
    }
    out_n_cls = n_cls;
    return ELIZA_OK;
}

struct EliTokenOffset {
    llama_token id;
    size_t start_byte;
    size_t end_byte;
    bool is_special;
};

/* Tokenize UTF-8 `text` (without BOS/EOS) and align each token to its exact
 * [start_byte, end_byte) span in `text`. Handles Metaspace leading-space
 * prepend (mmBERT / Gemma-2) and <0xNN> byte-fallback pieces. */
static bool eliza_pii_tokenize_with_offsets(
    const llama_vocab * vocab,
    const char * text,
    size_t text_len,
    std::vector<EliTokenOffset> & out,
    char ** out_error) {
    out.clear();
    if (text_len == 0) return true;
    if (text_len > (size_t) INT32_MAX) {
        eliza_set_error(out_error, "[libelizainference] pii_detect: text_len exceeds INT32_MAX");
        return false;
    }

    int32_t need = llama_tokenize(vocab, text, (int32_t) text_len, nullptr, 0, false, false);
    if (need == INT32_MIN) {
        eliza_set_error(out_error, "[libelizainference] pii_detect: tokenized sequence too large");
        return false;
    }
    int32_t cap = need < 0 ? -need : need;
    if (cap == 0) return true;

    std::vector<llama_token> ids((size_t) cap);
    int32_t n_tok = llama_tokenize(vocab, text, (int32_t) text_len, ids.data(), cap, false, false);
    if (n_tok < 0) {
        eliza_set_error(out_error,
            "[libelizainference] pii_detect: llama_tokenize failed rc=" + std::to_string(n_tok));
        return false;
    }
    ids.resize((size_t) n_tok);

    std::vector<char> piece_buf(256);
    size_t cursor = 0;
    out.reserve((size_t) n_tok);

    for (int32_t i = 0; i < n_tok; ++i) {
        const llama_token tok = ids[(size_t) i];
        int32_t plen = llama_token_to_piece(vocab, tok, piece_buf.data(), (int32_t) piece_buf.size(), 0, false);
        if (plen < 0) {
            piece_buf.resize((size_t) (-plen) + 1);
            plen = llama_token_to_piece(vocab, tok, piece_buf.data(), (int32_t) piece_buf.size(), 0, false);
        }
        if (plen <= 0) {
            out.push_back({tok, cursor, cursor, true});
            continue;
        }

        const char * p = piece_buf.data();
        size_t len = (size_t) plen;
        char decoded_byte = 0;

        /* Handle <0xHH> byte-fallback tokens (e.g. mmBERT / Gemma-2 pruned vocabs
         * where byte-fallback tokens may be stored as NORMAL rather than BYTE and
         * return literal "<0xF0>" from llama_token_to_piece). Prefer literal match
         * if the input text itself contains "<0xHH>" at cursor; otherwise match the
         * single decoded byte against text[cursor]. */
        if (len == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>' &&
            std::isxdigit((unsigned char) p[3]) && std::isxdigit((unsigned char) p[4])) {
            const bool literal_match =
                (cursor + 6 <= text_len && std::memcmp(text + cursor, p, 6) == 0);
            if (!literal_match) {
                auto hex_val = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                    return 10 + (c - 'A');
                };
                decoded_byte = (char) ((hex_val(p[3]) << 4) | hex_val(p[4]));
                p = &decoded_byte;
                len = 1;
            }
        }

        /* Metaspace prepend_scheme=always (and mmbert line splitting in llama-vocab)
         * prepends a synthetic leading space at the start of the input and after
         * newline chunks when the text itself does not start with a space. */
        if (len > 0 && p[0] == ' ') {
            const bool exact_with_space =
                (cursor + len <= text_len && std::memcmp(text + cursor, p, len) == 0);
            if (!exact_with_space) {
                if (len == 1) {
                    /* Standalone synthetic space token -> zero-width at cursor */
                    out.push_back({tok, cursor, cursor, false});
                    continue;
                }
                if (cursor + (len - 1) <= text_len &&
                    std::memcmp(text + cursor, p + 1, len - 1) == 0) {
                    p += 1;
                    len -= 1;
                }
            }
        }

        if (len == 0) {
            out.push_back({tok, cursor, cursor, false});
            continue;
        }

        if (cursor + len <= text_len && std::memcmp(text + cursor, p, len) == 0) {
            out.push_back({tok, cursor, cursor + len, false});
            cursor += len;
        } else {
            /* Bounded forward scan ONLY across small ignorable/malformed gaps
             * (up to 8 bytes from cursor, independent of token length). */
            size_t found = std::string::npos;
            if (len <= text_len && cursor <= text_len - len) {
                const size_t max_start = std::min<size_t>(text_len - len, cursor + 8);
                for (size_t s = cursor; s <= max_start; ++s) {
                    if (std::memcmp(text + s, p, len) == 0) {
                        found = s;
                        break;
                    }
                }
            }
            if (found != std::string::npos) {
                out.push_back({tok, found, found + len, false});
                cursor = found + len;
            } else if ((llama_vocab_get_attr(vocab, tok) & LLAMA_TOKEN_ATTR_UNKNOWN) != 0 && cursor < text_len) {
                /* Unknown token consumes one UTF-8 codepoint at cursor */
                size_t next_pos = cursor;
                eliza_utf8_next(text, text_len, next_pos);
                out.push_back({tok, cursor, next_pos, false});
                cursor = next_pos;
            } else {
                /* Do not corrupt cursor for downstream tokens on unmatched piece */
                out.push_back({tok, cursor, cursor, false});
            }
        }
    }
    return true;
}

struct EliDecodedSpan {
    std::string base_label;
    int32_t label_id = 0;
    size_t start = 0;
    size_t end = 0;
    float prob_sum = 0.0f;
    uint32_t token_count = 0;
};

static void eliza_pii_argmax_softmax(const float * row, int n_cls, int & best_idx, float & best_prob) {
    float max_v = -std::numeric_limits<float>::infinity();
    best_idx = 0;
    for (int i = 0; i < n_cls; ++i) {
        if (row[i] > max_v) {
            max_v = row[i];
            best_idx = i;
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < n_cls; ++i) {
        sum += std::exp(row[i] - max_v);
    }
    best_prob = sum > 0.0f ? (1.0f / sum) : 0.0f;
}

static void eliza_pii_recall_first_softmax(const float * row, int n_cls, int o_id, int & best_idx, float & entity_mass) {
    float max_v = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_cls; ++i) {
        if (row[i] > max_v) max_v = row[i];
    }
    float sum = 0.0f;
    float o_exp = 0.0f;
    float best_e = -1.0f;
    best_idx = o_id;
    for (int i = 0; i < n_cls; ++i) {
        const float e = std::exp(row[i] - max_v);
        sum += e;
        if (i == o_id) {
            o_exp = e;
        } else if (e > best_e) {
            best_e = e;
            best_idx = i;
        }
    }
    entity_mass = sum > 0.0f ? (1.0f - o_exp / sum) : 0.0f;
}

static void eliza_pii_snap_utf8_bounds(const char * text, size_t text_len, size_t & start, size_t & end) {
    if (start > text_len) start = text_len;
    if (end > text_len) end = text_len;
    while (start > 0 && start < text_len && eliza_utf8_is_cont((uint8_t) text[start])) {
        --start;
    }
    while (end < text_len && eliza_utf8_is_cont((uint8_t) text[end])) {
        ++end;
    }
}

static bool eliza_pii_is_auth_label(const std::string & base) {
    return base == "API_KEY" || base == "PASSWORD" || base == "PIN" || base == "USERNAME";
}

static void eliza_pii_trim_ws(const char * text, size_t & start, size_t & end) {
    while (start < end && std::isspace((unsigned char) text[start])) ++start;
    while (end > start && std::isspace((unsigned char) text[end - 1])) --end;
}

static void eliza_pii_trim_edge_punct(const char * text, size_t & start, size_t & end) {
    auto is_trim_l = [](unsigned char c) {
        return c == ',' || c == ';' || c == ':' || c == '"' || c == '\'' ||
               c == '(' || c == '[' || c == '{' || c == '<';
    };
    auto is_trim_r = [](unsigned char c) {
        return c == ',' || c == ';' || c == ':' || c == '.' || c == '!' || c == '?' ||
               c == '"' || c == '\'' || c == ')' || c == ']' || c == '}' || c == '>';
    };
    while (start < end && is_trim_l((unsigned char) text[start])) ++start;
    while (end > start && is_trim_r((unsigned char) text[end - 1])) --end;
}

static void eliza_pii_expand_secret_token(const char * text, size_t text_len, size_t & start, size_t & end) {
    auto is_secret_ch = [](unsigned char c) {
        return std::isalnum(c) || c == '_' || c == '-' || c == '.' || c == '+' || c == '/' || c == '=' || c == '!' || c == '@' || c == '#' || c == '$' || c == '%' || c == '^' || c == '&' || c == '*';
    };
    while (start > 0 && is_secret_ch((unsigned char) text[start - 1])) --start;
    while (end < text_len && is_secret_ch((unsigned char) text[end])) ++end;
    while (end > start && text[end - 1] == '.') --end;
}

static std::vector<EliDecodedSpan> eliza_pii_decode_bio_window(
    const llama_model * model,
    const float * logits,
    int n_cls,
    int o_id,
    const std::vector<EliTokenOffset> & win_offsets, /* includes BOS at 0, EOS at end */
    size_t chunk_byte_offset,
    const char * full_text,
    size_t full_text_len,
    float threshold,
    bool recall_first,
    bool merge_fragments) {
    std::vector<EliDecodedSpan> spans;
    EliDecodedSpan cur;
    bool has_cur = false;

    const size_t n_tok = win_offsets.size();
    for (size_t i = 0; i < n_tok; ++i) {
        const auto & tok = win_offsets[i];
        if (tok.is_special || tok.start_byte == tok.end_byte) continue;

        const float * row = logits + i * (size_t) n_cls;
        int best_idx = o_id;
        float prob = 0.0f;
        if (recall_first) {
            eliza_pii_recall_first_softmax(row, n_cls, o_id, best_idx, prob);
        } else {
            eliza_pii_argmax_softmax(row, n_cls, best_idx, prob);
        }

        const char * raw_label = llama_model_cls_label(model, (uint32_t) best_idx);
        const std::string label = raw_label ? std::string(raw_label) : std::string("O");

        if (label == "O" || prob < threshold) {
            if (has_cur) {
                spans.push_back(cur);
                has_cur = false;
            }
            continue;
        }

        bool is_inside = false;
        std::string base = label;
        if (label.rfind("B-", 0) == 0) {
            base = label.substr(2);
        } else if (label.rfind("I-", 0) == 0) {
            is_inside = true;
            base = label.substr(2);
        }

        const size_t abs_start = chunk_byte_offset + tok.start_byte;
        const size_t abs_end   = chunk_byte_offset + tok.end_byte;

        if (has_cur && is_inside && cur.base_label == base) {
            cur.end = abs_end;
            cur.prob_sum += prob;
            cur.token_count += 1;
        } else {
            if (has_cur) spans.push_back(cur);
            cur.base_label = base;
            cur.label_id = best_idx;
            cur.start = abs_start;
            cur.end = abs_end;
            cur.prob_sum = prob;
            cur.token_count = 1;
            has_cur = true;
        }
    }
    if (has_cur) spans.push_back(cur);

    for (auto & sp : spans) {
        eliza_pii_snap_utf8_bounds(full_text, full_text_len, sp.start, sp.end);
        eliza_pii_trim_ws(full_text, sp.start, sp.end);
    }
    spans.erase(
        std::remove_if(spans.begin(), spans.end(),
                       [](const EliDecodedSpan & s) { return s.start >= s.end; }),
        spans.end());

    if (!merge_fragments || spans.size() <= 1) {
        return spans;
    }

    std::vector<EliDecodedSpan> merged;
    merged.reserve(spans.size());
    for (auto & sp : spans) {
        if (!merged.empty()) {
            auto & last = merged.back();
            if (last.base_label == sp.base_label && sp.start >= last.end && sp.start <= full_text_len) {
                bool blank_gap = true;
                for (size_t k = last.end; k < sp.start; ++k) {
                    if (!std::isspace((unsigned char) full_text[k])) {
                        blank_gap = false;
                        break;
                    }
                }
                if (blank_gap) {
                    last.end = sp.end;
                    last.prob_sum += sp.prob_sum;
                    last.token_count += sp.token_count;
                    continue;
                }
            }
        }
        merged.push_back(std::move(sp));
    }
    return merged;
}

static void eliza_pii_deduplicate(std::vector<EliDecodedSpan> & spans) {
    if (spans.size() <= 1) return;
    std::sort(spans.begin(), spans.end(), [](const EliDecodedSpan & a, const EliDecodedSpan & b) {
        if (a.start != b.start) return a.start < b.start;
        if (a.end != b.end) return a.end < b.end;
        return a.base_label < b.base_label;
    });
    std::vector<EliDecodedSpan> out;
    out.reserve(spans.size());
    for (auto & sp : spans) {
        if (!out.empty()) {
            auto & prev = out.back();
            if (prev.start == sp.start && prev.end == sp.end && prev.base_label == sp.base_label) {
                const float pa = prev.token_count ? prev.prob_sum / (float) prev.token_count : 0.0f;
                const float pb = sp.token_count ? sp.prob_sum / (float) sp.token_count : 0.0f;
                if (pb > pa) prev = std::move(sp);
                continue;
            }
        }
        out.push_back(std::move(sp));
    }
    spans.swap(out);
}

static int eliza_pii_route_text_locked(
    llama_model * model,
    llama_context * lctx,
    int n_ctx,
    const char * text,
    size_t text_len,
    int32_t window_tokens,
    int32_t window_overlap,
    bool apply_sigmoid,
    std::vector<float> & out_scores,
    char ** out_error) {
    if (!model || !lctx) {
        eliza_set_error(out_error, "[libelizainference] pii_route: router model not loaded");
        return ELIZA_ERR_INVALID_ARG;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_cls = (int) llama_model_n_cls_out(model);
    if (n_cls <= 0) {
        eliza_set_error(out_error, "[libelizainference] pii_route: model has n_cls_out == 0");
        return ELIZA_ERR_BUNDLE_INVALID;
    }

    int32_t max_win = window_tokens > 0 ? window_tokens : 128;
    if (max_win > n_ctx) max_win = n_ctx;
    if (max_win < 4) max_win = 4;
    const int32_t content_win = max_win - 2; /* reserve [CLS] and [SEP] */
    int32_t overlap = window_overlap >= 0 ? window_overlap : 32;
    if (overlap >= content_win) overlap = content_win / 2;
    const int32_t step = std::max<int32_t>(1, content_win - overlap);

    /* Tokenize without special tokens so we can wrap each window cleanly with [CLS] ... [SEP] */
    if (text_len > (size_t) INT32_MAX) {
        eliza_set_error(out_error, "[libelizainference] pii_route: text_len exceeds INT32_MAX");
        return ELIZA_ERR_INVALID_ARG;
    }
    int32_t need = llama_tokenize(vocab, text, (int32_t) text_len, nullptr, 0, false, false);
    if (need == INT32_MIN) {
        eliza_set_error(out_error, "[libelizainference] pii_route: tokenized sequence too large");
        return ELIZA_ERR_INVALID_ARG;
    }
    int32_t cap = need < 0 ? -need : need;
    std::vector<llama_token> content((size_t) cap);
    if (cap > 0) {
        int32_t n_tok = llama_tokenize(vocab, text, (int32_t) text_len, content.data(), cap, false, false);
        if (n_tok < 0) {
            eliza_set_error(out_error, "[libelizainference] pii_route: tokenize failed");
            return ELIZA_ERR_FFI_FAULT;
        }
        content.resize((size_t) n_tok);
    }

    const llama_token bos_tok = llama_vocab_bos(vocab);
    const llama_token sep_tok = llama_vocab_sep(vocab) != LLAMA_TOKEN_NULL
                                    ? llama_vocab_sep(vocab)
                                    : llama_vocab_eos(vocab);

    out_scores.assign((size_t) n_cls, -std::numeric_limits<float>::infinity());
    std::vector<int32_t> win_ids;
    std::vector<float> win_logits;

    size_t start = 0;
    do {
        const size_t end = std::min<size_t>(content.size(), start + (size_t) content_win);
        win_ids.clear();
        if (bos_tok != LLAMA_TOKEN_NULL) win_ids.push_back((int32_t) bos_tok);
        for (size_t i = start; i < end; ++i) win_ids.push_back((int32_t) content[i]);
        if (sep_tok != LLAMA_TOKEN_NULL) win_ids.push_back((int32_t) sep_tok);

        int rc = eliza_pii_eval_rank_ids_locked(
            model, lctx, n_ctx, win_ids.data(), win_ids.size(), win_logits, out_error);
        if (rc != ELIZA_OK) return rc;

        for (int c = 0; c < n_cls; ++c) {
            const float val = apply_sigmoid ? eliza_pii_sigmoid(win_logits[(size_t) c])
                                            : win_logits[(size_t) c];
            if (val > out_scores[(size_t) c]) out_scores[(size_t) c] = val;
        }

        if (end >= content.size()) break;
        start += (size_t) step;
    } while (start < content.size());

    return ELIZA_OK;
}

static int eliza_pii_detect_text_locked(
    llama_model * model,
    llama_context * lctx,
    int n_ctx,
    const char * text,
    size_t text_len,
    const eliza_pii_detect_config_t & cfg,
    std::vector<EliDecodedSpan> & out_spans,
    char ** out_error) {
    out_spans.clear();
    if (!model || !lctx) {
        eliza_set_error(out_error, "[libelizainference] pii_detect: detector model not loaded");
        return ELIZA_ERR_INVALID_ARG;
    }
    if (text_len == 0) return ELIZA_OK;

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_cls = (int) llama_model_n_cls_out(model);
    if (n_cls <= 0) {
        eliza_set_error(out_error, "[libelizainference] pii_detect: model has n_cls_out == 0");
        return ELIZA_ERR_BUNDLE_INVALID;
    }

    int o_id = 0;
    for (int i = 0; i < n_cls; ++i) {
        const char * lbl = llama_model_cls_label(model, (uint32_t) i);
        if (lbl && std::strcmp(lbl, "O") == 0) {
            o_id = i;
            break;
        }
    }

    const float threshold = cfg.threshold > 0.0f ? cfg.threshold : 0.5f;
    const bool recall_first = cfg.recall_first != 0;
    const bool merge_fragments = cfg.merge_fragments != 0;
    const bool clean_spans = cfg.clean_spans != 0;

    int32_t win_tokens = cfg.window_tokens > 0 ? cfg.window_tokens : 480;
    if (win_tokens + 2 > n_ctx) win_tokens = std::max<int32_t>(16, n_ctx - 2);
    int32_t overlap = cfg.window_overlap >= 0 ? cfg.window_overlap : 64;
    if (overlap >= win_tokens) overlap = win_tokens / 4;
    const int32_t step = std::max<int32_t>(1, win_tokens - overlap);

    std::vector<EliTokenOffset> all_toks;
    if (!eliza_pii_tokenize_with_offsets(vocab, text, text_len, all_toks, out_error)) {
        return ELIZA_ERR_FFI_FAULT;
    }
    if (all_toks.empty()) return ELIZA_OK;

    const llama_token bos_tok = llama_vocab_bos(vocab);
    const llama_token eos_tok = llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL
                                    ? llama_vocab_eos(vocab)
                                    : llama_vocab_sep(vocab);

    std::vector<int32_t> win_ids;
    std::vector<EliTokenOffset> win_offsets;
    std::vector<float> win_logits;

    size_t tok_idx = 0;
    while (tok_idx < all_toks.size()) {
        const size_t end_idx = std::min<size_t>(all_toks.size(), tok_idx + (size_t) win_tokens);

        /* Re-tokenize exact chunk slice when multi-window so window 1+ gets
         * the exact same Metaspace prefix tokenization as standalone chunks. */
        size_t chunk_start_byte = 0;
        std::vector<EliTokenOffset> chunk_toks;
        if (all_toks.size() <= (size_t) win_tokens) {
            chunk_toks = all_toks;
            chunk_start_byte = 0;
        } else {
            chunk_start_byte = all_toks[tok_idx].start_byte;
            size_t chunk_end_byte = all_toks[end_idx - 1].end_byte;
            eliza_pii_snap_utf8_bounds(text, text_len, chunk_start_byte, chunk_end_byte);
            if (chunk_start_byte >= chunk_end_byte) {
                if (end_idx >= all_toks.size()) break;
                tok_idx += (size_t) step;
                continue;
            }
            if (!eliza_pii_tokenize_with_offsets(
                    vocab, text + chunk_start_byte, chunk_end_byte - chunk_start_byte,
                    chunk_toks, out_error)) {
                return ELIZA_ERR_FFI_FAULT;
            }
            if ((int32_t) chunk_toks.size() > win_tokens) {
                chunk_toks.resize((size_t) win_tokens);
            }
        }

        win_ids.clear();
        win_offsets.clear();
        if (bos_tok != LLAMA_TOKEN_NULL) {
            win_ids.push_back((int32_t) bos_tok);
            win_offsets.push_back({bos_tok, 0, 0, true});
        }
        for (const auto & ct : chunk_toks) {
            win_ids.push_back((int32_t) ct.id);
            win_offsets.push_back(ct);
        }
        if (eos_tok != LLAMA_TOKEN_NULL) {
            win_ids.push_back((int32_t) eos_tok);
            win_offsets.push_back({eos_tok, 0, 0, true});
        }

        int out_n_cls = 0;
        int rc = eliza_pii_eval_token_cls_ids_locked(
            model, lctx, n_ctx, win_ids.data(), win_ids.size(), win_logits, out_n_cls, out_error);
        if (rc != ELIZA_OK) return rc;

        auto decoded = eliza_pii_decode_bio_window(
            model, win_logits.data(), out_n_cls, o_id,
            win_offsets, chunk_start_byte, text, text_len,
            threshold, recall_first, merge_fragments);

        for (auto & sp : decoded) {
            if (clean_spans) {
                eliza_pii_trim_ws(text, sp.start, sp.end);
                if (sp.start >= sp.end) continue;
                if (eliza_pii_is_auth_label(sp.base_label)) {
                    eliza_pii_expand_secret_token(text, text_len, sp.start, sp.end);
                } else {
                    eliza_pii_trim_edge_punct(text, sp.start, sp.end);
                }
                if (sp.start >= sp.end) continue;
            }
            out_spans.push_back(std::move(sp));
        }

        if (end_idx >= all_toks.size()) break;
        tok_idx += (size_t) step;
    }

    eliza_pii_deduplicate(out_spans);
    return ELIZA_OK;
}

static int eliza_pii_export_spans(
    const char * text,
    const std::vector<EliDecodedSpan> & spans,
    eliza_pii_span_t ** out_spans,
    size_t * out_n_spans,
    char ** out_error) {
    *out_spans = nullptr;
    *out_n_spans = 0;
    if (spans.empty()) return ELIZA_OK;

    eliza_pii_span_t * arr = (eliza_pii_span_t *) std::calloc(spans.size(), sizeof(eliza_pii_span_t));
    if (!arr) {
        eliza_set_error(out_error, "[libelizainference] pii_detect: OOM allocating spans");
        return ELIZA_ERR_OOM;
    }
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto & sp = spans[i];
        arr[i].start_byte = sp.start;
        arr[i].end_byte   = sp.end;
        arr[i].score      = sp.token_count > 0 ? (sp.prob_sum / (float) sp.token_count) : 0.0f;
        arr[i].label_id   = sp.label_id;
        arr[i].label      = eliza_pii_strdup(sp.base_label.c_str(), sp.base_label.size());
        arr[i].text       = eliza_pii_strdup(text + sp.start, sp.end - sp.start);
        if (!arr[i].label || !arr[i].text) {
            eliza_inference_pii_free_spans(arr, spans.size());
            eliza_set_error(out_error, "[libelizainference] pii_detect: OOM allocating span strings");
            return ELIZA_ERR_OOM;
        }
    }
    *out_spans = arr;
    *out_n_spans = spans.size();
    return ELIZA_OK;
}

} // namespace

extern "C" {

int eliza_inference_pii_supported(void) {
    return 1;
}

int eliza_inference_pii_load(
    EliInferenceContext * ctx,
    const char * router_gguf_path,
    const char * detector_gguf_path,
    int32_t n_gpu_layers,
    char ** out_error) {
    if (!ctx) {
        eliza_set_error(out_error, "[libelizainference] pii_load: ctx is NULL");
        return ELIZA_ERR_INVALID_ARG;
    }
    if ((!router_gguf_path || router_gguf_path[0] == '\0') &&
        (!detector_gguf_path || detector_gguf_path[0] == '\0')) {
        eliza_set_error(out_error, "[libelizainference] pii_load: at least one model path is required");
        return ELIZA_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(ctx->pii_mutex);
    int rc = eliza_pii_load_slot_locked(
        router_gguf_path, n_gpu_layers, LLAMA_POOLING_TYPE_RANK, 512,
        ctx->pii_router_model, ctx->pii_router_ctx,
        ctx->pii_router_path, ctx->pii_router_gpu_layers, ctx->pii_router_n_ctx,
        out_error);
    if (rc != ELIZA_OK) return rc;

    rc = eliza_pii_load_slot_locked(
        detector_gguf_path, n_gpu_layers, LLAMA_POOLING_TYPE_NONE, 512,
        ctx->pii_detector_model, ctx->pii_detector_ctx,
        ctx->pii_detector_path, ctx->pii_detector_gpu_layers, ctx->pii_detector_n_ctx,
        out_error);
    return rc;
}

void eliza_inference_pii_unload(EliInferenceContext * ctx) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lock(ctx->pii_mutex);
    eliza_pii_free_slot(ctx->pii_router_model, ctx->pii_router_ctx,
                        ctx->pii_router_path, ctx->pii_router_gpu_layers, ctx->pii_router_n_ctx);
    eliza_pii_free_slot(ctx->pii_detector_model, ctx->pii_detector_ctx,
                        ctx->pii_detector_path, ctx->pii_detector_gpu_layers, ctx->pii_detector_n_ctx);
}

int eliza_inference_classify(
    EliInferenceContext * ctx,
    const char * text,
    size_t text_len,
    int activation,
    float * out_scores,
    size_t out_capacity,
    int * out_n_classes,
    char ** out_error) {
    if (!ctx || !text || !out_scores || !out_n_classes) {
        eliza_set_error(out_error, "[libelizainference] classify: invalid arguments");
        return ELIZA_ERR_INVALID_ARG;
    }
    if (activation < ELIZA_CLASSIFY_ACT_NONE || activation > ELIZA_CLASSIFY_ACT_SOFTMAX) {
        eliza_set_error(out_error, "[libelizainference] classify: invalid activation");
        return ELIZA_ERR_INVALID_ARG;
    }

    std::vector<float> logits;
    int rc = ELIZA_OK;
    {
        std::lock_guard<std::mutex> lock(ctx->pii_mutex);
        if (ctx->pii_router_model && ctx->pii_router_ctx) {
            rc = eliza_pii_route_text_locked(
                ctx->pii_router_model, ctx->pii_router_ctx, ctx->pii_router_n_ctx,
                text, text_len, ctx->pii_router_n_ctx, 0, false, logits, out_error);
        } else {
            rc = ELIZA_ERR_NOT_IMPLEMENTED;
        }
    }
    if (rc == ELIZA_ERR_NOT_IMPLEMENTED) {
        int dim = 0;
        rc = eliza_inference_embed_impl(
            ctx, text, text_len, ELIZA_POOLING_RANK, false, false,
            out_scores, out_capacity, &dim, out_error);
        if (rc != ELIZA_OK) return rc;
        *out_n_classes = dim;
        logits.assign(out_scores, out_scores + dim);
    } else if (rc != ELIZA_OK) {
        return rc;
    }

    const int n_cls = (int) logits.size();
    *out_n_classes = n_cls;
    if (out_capacity < (size_t) n_cls) {
        eliza_set_error(out_error, "[libelizainference] classify: out_capacity too small");
        return ELIZA_ERR_INVALID_ARG;
    }

    if (activation == ELIZA_CLASSIFY_ACT_SIGMOID) {
        for (int i = 0; i < n_cls; ++i) out_scores[i] = eliza_pii_sigmoid(logits[(size_t) i]);
    } else if (activation == ELIZA_CLASSIFY_ACT_SOFTMAX) {
        float max_v = -std::numeric_limits<float>::infinity();
        for (float v : logits) if (v > max_v) max_v = v;
        float sum = 0.0f;
        for (int i = 0; i < n_cls; ++i) {
            out_scores[i] = std::exp(logits[(size_t) i] - max_v);
            sum += out_scores[i];
        }
        if (sum > 0.0f) {
            for (int i = 0; i < n_cls; ++i) out_scores[i] /= sum;
        }
    } else {
        std::memcpy(out_scores, logits.data(), (size_t) n_cls * sizeof(float));
    }
    return ELIZA_OK;
}

int eliza_inference_pii_route(
    EliInferenceContext * ctx,
    const char * text,
    size_t text_len,
    int32_t window_tokens,
    int32_t window_overlap,
    int apply_sigmoid,
    float * out_scores,
    size_t out_capacity,
    int * out_n_classes,
    char ** out_error) {
    if (!ctx || !text || !out_scores || !out_n_classes) {
        eliza_set_error(out_error, "[libelizainference] pii_route: invalid arguments");
        return ELIZA_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(ctx->pii_mutex);
    std::vector<float> scores;
    int rc = eliza_pii_route_text_locked(
        ctx->pii_router_model, ctx->pii_router_ctx, ctx->pii_router_n_ctx,
        text, text_len, window_tokens, window_overlap, apply_sigmoid != 0,
        scores, out_error);
    if (rc != ELIZA_OK) return rc;

    *out_n_classes = (int) scores.size();
    if (out_capacity < scores.size()) {
        eliza_set_error(out_error, "[libelizainference] pii_route: out_capacity too small");
        return ELIZA_ERR_INVALID_ARG;
    }
    std::memcpy(out_scores, scores.data(), scores.size() * sizeof(float));
    return ELIZA_OK;
}

int eliza_inference_pii_route_ids(
    EliInferenceContext * ctx,
    const int32_t * token_ids,
    size_t n_tokens,
    int apply_sigmoid,
    float * out_scores,
    size_t out_capacity,
    int * out_n_classes,
    char ** out_error) {
    if (!ctx || !token_ids || n_tokens == 0 || !out_scores || !out_n_classes) {
        eliza_set_error(out_error, "[libelizainference] pii_route_ids: invalid arguments");
        return ELIZA_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(ctx->pii_mutex);
    std::vector<float> logits;
    int rc = eliza_pii_eval_rank_ids_locked(
        ctx->pii_router_model, ctx->pii_router_ctx, ctx->pii_router_n_ctx,
        token_ids, n_tokens, logits, out_error);
    if (rc != ELIZA_OK) return rc;

    *out_n_classes = (int) logits.size();
    if (out_capacity < logits.size()) {
        eliza_set_error(out_error, "[libelizainference] pii_route_ids: out_capacity too small");
        return ELIZA_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < logits.size(); ++i) {
        out_scores[i] = apply_sigmoid ? eliza_pii_sigmoid(logits[i]) : logits[i];
    }
    return ELIZA_OK;
}

int eliza_inference_pii_detect_logits(
    EliInferenceContext * ctx,
    const int32_t * token_ids,
    size_t n_tokens,
    float * out_logits,
    size_t out_capacity,
    int * out_n_classes,
    char ** out_error) {
    if (!ctx || !token_ids || n_tokens == 0 || !out_logits || !out_n_classes) {
        eliza_set_error(out_error, "[libelizainference] pii_detect_logits: invalid arguments");
        return ELIZA_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(ctx->pii_mutex);
    std::vector<float> logits;
    int n_cls = 0;
    int rc = eliza_pii_eval_token_cls_ids_locked(
        ctx->pii_detector_model, ctx->pii_detector_ctx, ctx->pii_detector_n_ctx,
        token_ids, n_tokens, logits, n_cls, out_error);
    if (rc != ELIZA_OK) return rc;

    *out_n_classes = n_cls;
    if (out_capacity < logits.size()) {
        eliza_set_error(out_error, "[libelizainference] pii_detect_logits: out_capacity too small");
        return ELIZA_ERR_INVALID_ARG;
    }
    std::memcpy(out_logits, logits.data(), logits.size() * sizeof(float));
    return ELIZA_OK;
}

int eliza_inference_pii_detect(
    EliInferenceContext * ctx,
    const char * text,
    size_t text_len,
    const eliza_pii_detect_config_t * config,
    eliza_pii_span_t ** out_spans,
    size_t * out_n_spans,
    char ** out_error) {
    if (!ctx || (!text && text_len > 0) || !out_spans || !out_n_spans) {
        eliza_set_error(out_error, "[libelizainference] pii_detect: invalid arguments");
        return ELIZA_ERR_INVALID_ARG;
    }
    *out_spans = nullptr;
    *out_n_spans = 0;
    eliza_pii_detect_config_t cfg = { 0.5f, 0, 480, 64, 1, 1 };
    if (config) cfg = *config;

    std::lock_guard<std::mutex> lock(ctx->pii_mutex);
    std::vector<EliDecodedSpan> spans;
    int rc = eliza_pii_detect_text_locked(
        ctx->pii_detector_model, ctx->pii_detector_ctx, ctx->pii_detector_n_ctx,
        text ? text : "", text_len, cfg, spans, out_error);
    if (rc != ELIZA_OK) return rc;

    return eliza_pii_export_spans(text ? text : "", spans, out_spans, out_n_spans, out_error);
}

void eliza_inference_pii_free_spans(eliza_pii_span_t * spans, size_t n_spans) {
    if (!spans) return;
    for (size_t i = 0; i < n_spans; ++i) {
        std::free(spans[i].label);
        std::free(spans[i].text);
    }
    std::free(spans);
}

int eliza_inference_pii_scan(
    EliInferenceContext * ctx,
    const char * text,
    size_t text_len,
    const eliza_pii_scan_config_t * config,
    eliza_pii_scan_result_t * out_result,
    char ** out_error) {
    if (!ctx || (!text && text_len > 0) || !out_result) {
        eliza_set_error(out_error, "[libelizainference] pii_scan: invalid arguments");
        return ELIZA_ERR_INVALID_ARG;
    }
    std::memset(out_result, 0, sizeof(*out_result));

    eliza_pii_scan_config_t cfg = {};
    cfg.route_threshold      = 0.5f;
    cfg.route_window_tokens  = 128;
    cfg.route_window_overlap = 32;
    cfg.bypass_non_latin     = 1;
    cfg.force_detect         = 0;
    cfg.detect               = { 0.5f, 0, 480, 64, 1, 1 };
    if (config) cfg = *config;

    const char * safe_text = text ? text : "";
    if (text_len == 0) return ELIZA_OK;

    std::lock_guard<std::mutex> lock(ctx->pii_mutex);

    bool run_detector = true;
    const bool has_router = (ctx->pii_router_model != nullptr && ctx->pii_router_ctx != nullptr);
    const bool non_latin = cfg.bypass_non_latin && eliza_pii_has_non_latin_script(safe_text, text_len);

    if (non_latin && has_router && !cfg.force_detect && cfg.route_threshold > 0.0f) {
        out_result->bypassed_non_latin = 1;
        run_detector = true;
    } else if (has_router && !cfg.force_detect && cfg.route_threshold > 0.0f) {
        std::vector<float> probs;
        int rc = eliza_pii_route_text_locked(
            ctx->pii_router_model, ctx->pii_router_ctx, ctx->pii_router_n_ctx,
            safe_text, text_len, cfg.route_window_tokens, cfg.route_window_overlap,
            true, probs, out_error);
        if (rc != ELIZA_OK) return rc;

        if (!probs.empty()) {
            out_result->route_scores = (float *) std::malloc(probs.size() * sizeof(float));
            if (!out_result->route_scores) {
                eliza_set_error(out_error, "[libelizainference] pii_scan: OOM");
                return ELIZA_ERR_OOM;
            }
            std::memcpy(out_result->route_scores, probs.data(), probs.size() * sizeof(float));
            out_result->n_route_scores = probs.size();
        }

        float max_prob = 0.0f;
        for (float p : probs) if (p > max_prob) max_prob = p;
        run_detector = (max_prob >= cfg.route_threshold);
    }

    if (!run_detector) {
        out_result->routed_to_detector = 0;
        return ELIZA_OK;
    }

    if (!ctx->pii_detector_model || !ctx->pii_detector_ctx) {
        out_result->routed_to_detector = 0;
        return ELIZA_OK;
    }

    out_result->routed_to_detector = 1;
    std::vector<EliDecodedSpan> spans;
    int rc = eliza_pii_detect_text_locked(
        ctx->pii_detector_model, ctx->pii_detector_ctx, ctx->pii_detector_n_ctx,
        safe_text, text_len, cfg.detect, spans, out_error);
    if (rc != ELIZA_OK) {
        eliza_inference_pii_free_scan_result(out_result);
        return rc;
    }
    rc = eliza_pii_export_spans(safe_text, spans, &out_result->spans, &out_result->n_spans, out_error);
    if (rc != ELIZA_OK) {
        eliza_inference_pii_free_scan_result(out_result);
        return rc;
    }
    return ELIZA_OK;
}

void eliza_inference_pii_free_scan_result(eliza_pii_scan_result_t * result) {
    if (!result) return;
    std::free(result->route_scores);
    result->route_scores = nullptr;
    result->n_route_scores = 0;
    eliza_inference_pii_free_spans(result->spans, result->n_spans);
    result->spans = nullptr;
    result->n_spans = 0;
}

} // extern "C"
