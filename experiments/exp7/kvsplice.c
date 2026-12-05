// 計測 7: 道具の結果を「文字として読み込む」代わりに「前もって作った KV を差し込む」とどうなるか。
// 文書 (道具の結果) の KV を、文脈なしで一度だけ作って保存しておく (ファイルを書いたときに作る想定)。
// 使うときは、保存した KV を戻し、位置をずらして (RoPE を回し直す) 会話の続きに差し込む。
// text: 文書を普通に読み込む / kv: 保存した KV を差し込む / none (KV_CONTROL=1 のとき): 文書を入れない対照。どちらも、その後に質問を読み込んで答えを生成する。
//   kvsplice MODEL PREFIX_FILE DOC_FILE QUESTIONS_FILE
// 出力: 1 行 1 JSON (mode, q, insert_ms, suffix_ms, gen_ms, answer)
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); fread(b, 1, n, f); b[n] = 0; fclose(f); return b;
}

static const struct llama_vocab *V;
static int tok(const char *s, llama_token *out, int max) {
    int n = llama_tokenize(V, s, strlen(s), out, max, false, true);
    if (n < 0) { fprintf(stderr, "tokenize overflow\n"); exit(1); }
    return n;
}

// toks を seq の pos0 から読み込む。最後のトークンだけ logits を出す。
static void feed(struct llama_context *ctx, const llama_token *t, int n, int pos0, int seq) {
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        b.token[i] = t[i]; b.pos[i] = pos0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = (i == n - 1);
    }
    b.n_tokens = n;
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    llama_batch_free(b);
}

static llama_token argmax(struct llama_context *ctx, int idx) {
    const float *l = llama_get_logits_ith(ctx, idx);
    int nv = llama_vocab_n_tokens(V); llama_token best = 0;
    for (int i = 1; i < nv; i++) if (l[i] > l[best]) best = i;
    return best;
}

static void json_str(const char *s) {
    putchar('"');
    for (; *s; s++) { if (*s == '"' || *s == '\\') printf("\\%c", *s); else if (*s == '\n') printf("\\n"); else if ((unsigned char)*s < 32) ; else putchar(*s); }
    putchar('"');
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage\n"); return 1; }
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    if (getenv("N_GPU_LAYERS")) mp.n_gpu_layers = atoi(getenv("N_GPU_LAYERS"));  // 4090 では N_GPU_LAYERS=99
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    V = llama_model_get_vocab(model);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 2048; cp.n_ubatch = 512; cp.n_seq_max = 2; cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = 4;
    // KV_TYPE=q8_0|q4_0 で KV を量子化する (V の量子化には flash attention が要る)
    const char *kt = getenv("KV_TYPE");
    if (kt) {
        enum ggml_type ty = strcmp(kt, "q4_0") == 0 ? GGML_TYPE_Q4_0 : strcmp(kt, "q8_0") == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        cp.type_k = cp.type_v = ty; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    struct llama_context *ctx = llama_init_from_model(model, cp);
    llama_memory_t mem = llama_get_memory(ctx);
    if (!llama_memory_can_shift(mem)) { fprintf(stderr, "cannot shift\n"); return 1; }

    // DOC_FILE はカンマ区切りで複数の文書を渡せる。文書ごとに別々に KV を作って保存する
    static llama_token P[8192], D[8192], S[1024];
    char *prefix = slurp(argv[2]), *qs = slurp(argv[4]);
    int np = tok(prefix, P, 8192), nd = 0;
    int ndocs = 0, dlen[8]; uint8_t *saved[8]; size_t sz[8];
    char *docs = strdup(argv[3]);
    for (char *f = strtok(docs, ","); f && ndocs < 8; f = strtok(NULL, ",")) {
        char *doc = slurp(f);
        int n = tok(doc, D + nd, 8192 - nd);
        double t = now_ms();
        feed(ctx, D + nd, n, 0, 1);  // 前もって: 文脈なし、位置 0 から (ファイルを書いたときに一度だけ行う想定)
        double build_ms = now_ms() - t;
        sz[ndocs] = llama_state_seq_get_size(ctx, 1);
        saved[ndocs] = malloc(sz[ndocs]);
        llama_state_seq_get_data(ctx, saved[ndocs], sz[ndocs], 1);
        llama_memory_clear(mem, true);
        fprintf(stderr, "doc %s: %d tok, KV built in %.0f ms, %zu bytes\n", f, n, build_ms, sz[ndocs]);
        dlen[ndocs++] = n; nd += n;
    }
    fprintf(stderr, "prefix %d tok, docs %d tok total\n", np, nd);

    char *line = strtok(qs, "\n");
    while (line) {
        char suffix[2048];
        snprintf(suffix, sizeof suffix, "\n\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", line);
        int ns = tok(suffix, S, 1024);
        int nmodes = getenv("KV_CONTROL") ? 3 : 2;
        for (int mode = 0; mode < nmodes; mode++) {
            llama_memory_clear(mem, true);
            feed(ctx, P, np, 0, 0);  // 会話のここまで (両方で同じ。時間は数えない)
            double t0 = now_ms();
            if (mode == 0) {
                feed(ctx, D, nd, np, 0);  // 文書を普通に読み込む
            } else if (mode == 2) {
                // 対照: 文書を入れない (答えは文書の中にしかないので、当たれば当て推量)
            } else {
                // 2 つ目以降の文書の頭 H トークンを、前の文書が見える状態で計算し直す (CacheBlend の考え方を粗くまねる)
                //   RECOMPUTE=head:H  (H が文書の長さ以上なら、その文書は普通に読むのと同じ)
                //   RECOMPUTE=drop    2 つ目以降の文書の頭 1 トークンを消す
                const char *rc = getenv("RECOMPUTE");
                int h = (rc && strncmp(rc, "head:", 5) == 0) ? atoi(rc + 5) : 0;
                int off = np; const llama_token *dt = D;
                for (int d = 0; d < ndocs; d++) {
                    int hh = d > 0 ? (h < dlen[d] ? h : dlen[d]) : 0;
                    llama_state_seq_set_data(ctx, saved[d], sz[d], 1);  // 保存した KV を戻す
                    llama_memory_seq_add(mem, 1, 0, -1, off);           // 位置をずらす (次の decode で RoPE を回し直す)
                    if (hh) {
                        llama_memory_seq_rm(mem, 1, off, off + hh);
                        feed(ctx, dt, hh, off, 0);                        // 頭だけ、会話と前の文書を見ながら計算し直す
                    }
                    llama_memory_seq_cp(mem, 1, 0, -1, -1);             // 残りを会話の続きに差し込む
                    llama_memory_seq_rm(mem, 1, -1, -1);
                    if (d > 0 && rc && strcmp(rc, "drop") == 0) llama_memory_seq_rm(mem, 0, off, off + 1);
                    off += dlen[d]; dt += dlen[d];
                }
            }
            double t1 = now_ms();
            int after = mode == 2 ? np : np + nd;
            feed(ctx, S, ns, after, 0);  // 質問を読み込む
            double t2 = now_ms();
            char ans[1024] = {0}; int al = 0; int pos = after + ns;
            for (int k = 0; k < 32; k++) {
                llama_token x = argmax(ctx, -1);
                if (llama_vocab_is_eog(V, x)) break;
                char piece[64]; int m = llama_token_to_piece(V, x, piece, sizeof piece, 0, false);
                if (m > 0 && al + m < 1000) { memcpy(ans + al, piece, m); al += m; }
                feed(ctx, &x, 1, pos++, 0);
            }
            double t3 = now_ms();
            printf("{\"mode\": \"%s\", \"q\": ", mode == 2 ? "none" : mode ? "kv" : "text"); json_str(line);
            printf(", \"doc_tok\": %d, \"insert_ms\": %.1f, \"suffix_ms\": %.1f, \"gen_ms\": %.1f, \"answer\": ", nd, t1 - t0, t2 - t1, t3 - t2);
            json_str(ans); printf("}\n"); fflush(stdout);
        }
        line = strtok(NULL, "\n");
    }
    llama_free(ctx); llama_model_free(model);
    return 0;
}
