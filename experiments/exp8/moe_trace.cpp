// moe_trace: 文章を読ませ (teacher forcing)、各トークン・各層で選ばれた専門家を記録する。
// 出力 <out>.topk : uint8 / uint16 の並び [token][layer][k] (n_expert<=256 なら uint8)
//      <out>.norm : (任意) 層ごとの MoE 入力 (ffn_norm) を fp16 で [token][layer][n_embd]
//      <out>.json : 形の情報
// 使い方: moe_trace -m model.gguf -f text.txt --out prefix [-c 4096 -b 512] (環境変数 TRACE_NORM=1 で .norm も書く)
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct trace_state {
    int n_layer = 0, k = 0, n_embd = 0, n_tok = 0;
    std::vector<int32_t> topk;    // [layer][tok][k] for current batch
    std::vector<ggml_fp16_t> norm; // [layer][tok][n_embd]
    bool want_norm = false;
    std::vector<char> tmp;
};

static int layer_of(const char * name, const char * prefix) {
    size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0 || name[n] != '-') return -1;
    return atoi(name + n + 1);
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (trace_state *) ud;
    int lt = layer_of(t->name, "ffn_moe_topk");
    int ln = st->want_norm ? layer_of(t->name, "ffn_norm") : -1;
    if (ask) return lt >= 0 || ln >= 0;
    if (lt >= 0) {
        int k = (int) t->ne[0], nt = (int) t->ne[1];
        st->k = k; st->n_tok = nt;
        size_t need = (size_t) st->n_layer * nt * k;
        if (st->topk.size() < need) st->topk.resize(need);
        st->tmp.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, st->tmp.data(), 0, ggml_nbytes(t));
        for (int i = 0; i < nt; i++) {
            const char * row = st->tmp.data() + i * t->nb[1];
            for (int j = 0; j < k; j++)
                st->topk[((size_t) lt * nt + i) * k + j] = *(const int32_t *)(row + j * t->nb[0]);
        }
    } else if (ln >= 0) {
        int ne = (int) t->ne[0], nt = (int) t->ne[1];
        st->n_embd = ne;
        size_t need = (size_t) st->n_layer * nt * ne;
        if (st->norm.size() < need) st->norm.resize(need);
        std::vector<float> f(ggml_nelements(t));
        ggml_backend_tensor_get(t, f.data(), 0, ggml_nbytes(t));
        ggml_fp32_to_fp16_row(f.data(), st->norm.data() + (size_t) ln * nt * ne, (int64_t) nt * ne);
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    std::string out = "trace";
    std::vector<char *> args;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) { out = argv[++i]; continue; }
        args.push_back(argv[i]);
    }
    common_params params;
    common_init();
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    trace_state st;
    st.want_norm = getenv("TRACE_NORM") != nullptr;
    params.cb_eval = cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx = init->context();
    if (!model || !ctx) return 1;
    st.n_layer = llama_model_n_layer(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks = common_tokenize(ctx, params.prompt, true, true);
    const int n_ctx = llama_n_ctx(ctx), n_batch = params.n_batch;
    LOG_INF("tokens=%zu layers=%d\n", toks.size(), st.n_layer);
    FILE * ft = fopen((out + ".topk").c_str(), "wb");
    FILE * fn = st.want_norm ? fopen((out + ".norm").c_str(), "wb") : nullptr;
    FILE * fk = fopen((out + ".tok").c_str(), "wb");
    int pos = 0; size_t done = 0;
    int n_expert = 0;
    while (done < toks.size()) {
        int n = std::min<int>(n_batch, (int) (toks.size() - done));
        if (pos + n > n_ctx) { llama_memory_clear(llama_get_memory(ctx), true); pos = 0; }
        // 最後の層は出力するトークンしか計算しないので、全部を出力にする
        common_batch b(ctx);
        for (int i = 0; i < n; i++) b.add(toks[done + i], pos + i, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { LOG_ERR("decode failed\n"); return 1; }
        // [tok][layer][k] で書く
        for (int i = 0; i < n; i++) {
            for (int l = 0; l < st.n_layer; l++)
                for (int j = 0; j < st.k; j++) {
                    int e = st.topk[((size_t) l * n + i) * st.k + j];
                    if (e > n_expert) n_expert = e;
                    uint16_t v = (uint16_t) e;
                    fwrite(&v, 2, 1, ft);
                }
            if (fn) for (int l = 0; l < st.n_layer; l++)
                fwrite(st.norm.data() + ((size_t) l * n + i) * st.n_embd, 2, st.n_embd, fn);
        }
        fwrite(toks.data() + done, sizeof(llama_token), n, fk);
        done += n; pos += n;
        LOG_INF("\r%zu/%zu", done, toks.size());
    }
    fclose(ft); fclose(fk); if (fn) fclose(fn);
    FILE * fj = fopen((out + ".json").c_str(), "w");
    fprintf(fj, "{\"n_tokens\": %zu, \"n_layer\": %d, \"k\": %d, \"n_embd\": %d, \"max_expert_id\": %d, \"dtype\": \"uint16\"}\n",
            toks.size(), st.n_layer, st.k, st.n_embd, n_expert);
    fclose(fj);
    (void) vocab;
    llama_backend_free();
    return 0;
}
