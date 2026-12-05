// 計測 7 の続き 4: 別々に作った KV を 2 つ並べたとき、一部のトークンだけ計算し直す (CacheBlend の方式)。
// CacheBlend (Yao ら、EuroSys 2025) の要点:
//   - 別々に作った KV をつなぐと、後ろの文書は前の文書を見ていないので、KV が「本当の値」からずれる。
//   - ずれの大きいトークン (HKVD) だけを計算し直せば、品質がほぼ戻る。計算し直すのは 15% 前後で足りる。
//   - どのトークンのずれが大きいかは、浅い層で全トークンを計算して比べれば分かる (深い層でも同じトークンがずれる)。
// ここでは llama.cpp の中を層ごとには触れないので、次のように近似する:
//   1. 文書を単独で読んだときの、浅い層 (PROBE_LAYER) の V を覚えておく (前もって作るとき)。
//   2. 使うとき、2 つ目の文書を会話の中で浅い層まで計算し、そこで止める (残りの層は計算しない)。V を比べてずれを出す。
//   3. ずれの大きい上位 R の割合のトークンだけを、全部の層で計算し直す (llama.cpp に「位置の飛びを許す」小さな変更が要る)。
// 比較: text (普通に読む) / kv (並べるだけ) / head:R (頭から R) / rand:R (無作為に R) / hkvd:R (ずれの大きい R)
//   head2 / rand2 / hkvd2: 2 つ目だけでなく、1 つ目の文書からも選ぶ (1 つ目も会話を見ずに作ったので)
//   LLAMA_ALLOW_POS_GAPS=1 blend MODEL PREFIX DOC_A DOC_B QUESTIONS MODE [MODE...]
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) exit(1); b[n] = 0; fclose(f); return b;
}
static const struct llama_vocab *V;
static int tok(const char *s, llama_token *out, int max) { return llama_tokenize(V, s, strlen(s), out, max, false, true); }

// ---- 浅い層の V を取り出す仕組み
static int CAPTURE = 0, PROBE = 1, ABORT = 0;
static float *CAP = NULL; static int CAP_N = 0, CAP_D = 0;
static bool cb(struct ggml_tensor *t, bool ask, void *ud) {
    (void)ud;
    if (!CAPTURE) return ask ? false : true;
    char want[32]; snprintf(want, sizeof want, "Vcur-%d", PROBE);
    if (strcmp(t->name, want) != 0) return ask ? false : true;
    if (ask) return true;
    int d = (int)(ggml_nelements(t) / t->ne[ggml_n_dims(t) - 1]);
    int n = (int)t->ne[ggml_n_dims(t) - 1];
    if (t->type != GGML_TYPE_F32) return true;
    CAP = realloc(CAP, sizeof(float) * d * n); CAP_N = n; CAP_D = d;
    ggml_backend_tensor_get(t, CAP, 0, sizeof(float) * d * n);
    return ABORT ? false : true;  // 浅い層まで来たら、残りの層は計算しない
}

static void feed_at(struct llama_context *ctx, const llama_token *t, const int *pos, int n, int seq, int want_logits) {
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) { b.token[i] = t[i]; b.pos[i] = pos[i]; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = want_logits && i == n - 1; }
    b.n_tokens = n;
    int r = llama_decode(ctx, b);
    if (r != 0 && !ABORT) { fprintf(stderr, "decode failed %d\n", r); exit(1); }
    llama_batch_free(b);
}
static void feed(struct llama_context *ctx, const llama_token *t, int n, int pos0, int seq) {
    static int P[8192]; for (int i = 0; i < n; i++) P[i] = pos0 + i;
    feed_at(ctx, t, P, n, seq, 1);
}
static llama_token argmax(struct llama_context *ctx) {
    const float *l = llama_get_logits_ith(ctx, -1); int nv = llama_vocab_n_tokens(V); llama_token best = 0;
    for (int i = 1; i < nv; i++) if (l[i] > l[best]) best = i;
    return best;
}
static void json_str(const char *s) {
    putchar('"');
    for (; *s; s++) { if (*s == '"' || *s == '\\') printf("\\%c", *s); else if (*s == '\n') printf("\\n"); else if ((unsigned char)*s >= 32) putchar(*s); }
    putchar('"');
}
static int cmp_desc(const void *a, const void *b) { float x = ((const float *)a)[0], y = ((const float *)b)[0]; return x < y ? 1 : x > y ? -1 : 0; }

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage\n"); return 1; }
    if (getenv("PROBE_LAYER")) PROBE = atoi(getenv("PROBE_LAYER"));
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    if (getenv("N_GPU_LAYERS")) mp.n_gpu_layers = atoi(getenv("N_GPU_LAYERS"));
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    V = llama_model_get_vocab(model);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 2048; cp.n_ubatch = 2048; cp.n_seq_max = 2; cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = 4; cp.cb_eval = cb;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    llama_memory_t mem = llama_get_memory(ctx);

    static llama_token P[8192], D[2][4096], S[1024];
    int np = tok(slurp(argv[2]), P, 8192);
    int nd[2]; uint8_t *saved[2]; size_t sz[2]; float *vstd = NULL; int vd = 0;
    for (int d = 0; d < 2; d++) {
        nd[d] = tok(slurp(argv[3 + d]), D[d], 4096);
        CAPTURE = 1; ABORT = 0;
        feed(ctx, D[d], nd[d], 0, 1);  // 前もって: 文脈なし、位置 0 から
        // 単独で読んだときの浅い層の V。vstd には A、B の順に続けて入れる
        vd = CAP_D; vstd = realloc(vstd, sizeof(float) * (nd[0] + (d ? nd[1] : 0)) * vd);
        memcpy(vstd + (d ? nd[0] : 0) * vd, CAP, sizeof(float) * CAP_N * CAP_D);
        CAPTURE = 0;
        sz[d] = llama_state_seq_get_size(ctx, 1); saved[d] = malloc(sz[d]);
        llama_state_seq_get_data(ctx, saved[d], sz[d], 1);
        llama_memory_clear(mem, true);
    }
    fprintf(stderr, "prefix %d, doc A %d, doc B %d tok, probe layer %d (V dim %d)\n", np, nd[0], nd[1], PROBE, vd);
    int offA = np, offB = np + nd[0], end = np + nd[0] + nd[1];

    char *qs = slurp(argv[5]);
    for (char *line = strtok(qs, "\n"); line; line = strtok(NULL, "\n")) {
        char suffix[2048];
        snprintf(suffix, sizeof suffix, "\n\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", line);
        int ns = tok(suffix, S, 1024);
        for (int mi = 6; mi < argc; mi++) {
            const char *mode = argv[mi];
            llama_memory_clear(mem, true);
            feed(ctx, P, np, 0, 0);
            double t0 = now_ms(); int nre = 0;
            if (strcmp(mode, "text") == 0) {
                feed(ctx, D[0], nd[0], offA, 0); feed(ctx, D[1], nd[1], offB, 0);
            } else {
                for (int d = 0; d < 2; d++) {
                    llama_state_seq_set_data(ctx, saved[d], sz[d], 1);
                    llama_memory_seq_add(mem, 1, 0, -1, d == 0 ? offA : offB);
                    llama_memory_seq_cp(mem, 1, 0, -1, -1);
                    llama_memory_seq_rm(mem, 1, -1, -1);
                }
                float R = 0; const char *c = strchr(mode, ':'); if (c) R = atof(c + 1);
                // head2 / rand2 / hkvd2: 2 つの文書の両方から選ぶ (1 つ目も会話を見ていないので)。2 なしは 2 つ目だけ
                int both = c && c > mode && c[-1] == '2';
                const llama_token *DT = both ? D[0] : D[1];  // D[0] と D[1] は続いていないので、両方のときは下で写す
                static llama_token DD[8192]; int n = both ? nd[0] + nd[1] : nd[1], base = both ? offA : offB;
                if (both) { memcpy(DD, D[0], sizeof(llama_token) * nd[0]); memcpy(DD + nd[0], D[1], sizeof(llama_token) * nd[1]); DT = DD; }
                const float *VS = both ? vstd : vstd + nd[0] * vd;
                int k = (int)(R * n + 0.5);
                static int sel[8192]; int nsel = 0;
                if (strncmp(mode, "head2:", 6) == 0) {  // それぞれの文書の頭から R
                    int ka = (int)(R * nd[0] + 0.5), kb = (int)(R * nd[1] + 0.5);
                    for (int i = 0; i < ka; i++) sel[nsel++] = i;
                    for (int i = 0; i < kb; i++) sel[nsel++] = nd[0] + i;
                } else if (strncmp(mode, "head:", 5) == 0) { for (int i = 0; i < k; i++) sel[nsel++] = i; }
                else if (strncmp(mode, "rand", 4) == 0) {
                    static int idx[8192]; for (int i = 0; i < n; i++) idx[i] = i;
                    srand(12345); for (int i = n - 1; i > 0; i--) { int j = rand() % (i + 1); int x = idx[i]; idx[i] = idx[j]; idx[j] = x; }
                    for (int i = 0; i < k; i++) sel[nsel++] = idx[i];
                } else if (strncmp(mode, "hkvd", 4) == 0) {
                    // 選ぶ範囲の文書を会話の中で浅い層まで計算し、単独のときの V と比べる
                    llama_memory_seq_rm(mem, 0, base, end);
                    CAPTURE = 1; ABORT = 1;
                    feed(ctx, DT, n, base, 0);
                    CAPTURE = 0; ABORT = 0;
                    llama_memory_seq_rm(mem, 0, base, -1);  // 途中で止めた計算の跡を消し、保存した KV を戻し直す
                    for (int d = both ? 0 : 1; d < 2; d++) {
                        llama_state_seq_set_data(ctx, saved[d], sz[d], 1);
                        llama_memory_seq_add(mem, 1, 0, -1, d == 0 ? offA : offB);
                        llama_memory_seq_cp(mem, 1, 0, -1, -1);
                        llama_memory_seq_rm(mem, 1, -1, -1);
                    }
                    static float dev[8192][2];
                    for (int i = 0; i < n; i++) {
                        double num = 0, den = 0;
                        for (int j = 0; j < vd; j++) { double a = CAP[i * vd + j], b = VS[i * vd + j]; num += (a - b) * (a - b); den += b * b; }
                        dev[i][0] = (float)sqrt(num / (den + 1e-9)); dev[i][1] = (float)i;
                    }
                    qsort(dev, n, sizeof dev[0], cmp_desc);
                    for (int i = 0; i < k; i++) sel[nsel++] = (int)dev[i][1];
                }
                if (nsel) {
                    // 選んだトークンだけを、全部の層で、会話と 1 つ目の文書が見える状態で計算し直す
                    static llama_token bt[8192]; static int bp[8192];
                    // 位置の順に並べる
                    for (int i = 0; i < nsel; i++) for (int j = i + 1; j < nsel; j++) if (sel[j] < sel[i]) { int x = sel[i]; sel[i] = sel[j]; sel[j] = x; }
                    for (int i = 0; i < nsel; i++) { bt[i] = DT[sel[i]]; bp[i] = base + sel[i]; llama_memory_seq_rm(mem, 0, bp[i], bp[i] + 1); }
                    feed_at(ctx, bt, bp, nsel, 0, 0);
                    nre = nsel;
                }
            }
            double t1 = now_ms();
            feed(ctx, S, ns, end, 0);
            double t2 = now_ms();
            char ans[1024] = {0}; int al = 0, pos = end + ns;
            for (int g = 0; g < 32; g++) {
                llama_token x = argmax(ctx);
                if (llama_vocab_is_eog(V, x)) break;
                char piece[64]; int m = llama_token_to_piece(V, x, piece, sizeof piece, 0, false);
                if (m > 0 && al + m < 1000) { memcpy(ans + al, piece, m); al += m; }
                feed(ctx, &x, 1, pos++, 0);
            }
            double t3 = now_ms();
            printf("{\"mode\": \"%s\", \"q\": ", mode); json_str(line);
            printf(", \"doc_tok\": %d, \"recomputed\": %d, \"insert_ms\": %.1f, \"suffix_ms\": %.1f, \"gen_ms\": %.1f, \"answer\": ", nd[0] + nd[1], nre, t1 - t0, t2 - t1, t3 - t2);
            json_str(ans); printf("}\n"); fflush(stdout);
        }
    }
    return 0;
}
