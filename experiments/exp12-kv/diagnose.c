// モデルの診断 (SPEC L11 の最初の版): OS がモデルを読み込んだときに、KV の近道のどれが「同じ出力のまま」使えるかを測って選ぶ。
//   diagnose MODEL      → 1 行の JSON (作り + 操作ごとの結果と、選ぶ道)
//
// 作り (ファイルから読む): 構造の名前、層の数、普通の注意の間隔 (full_attention_interval)、再帰の状態 (ssm) の有無、専門家の数。
// 操作ごとに、近道を使った経路と、全部を普通に読んだ経路で、貪欲に 24 トークン書かせて一致を見る。速さも測る。
//   prefix   前置きの使い回し: 前置き P を読み、別の続き B を読む前に P の終わりまで戻す (seq の範囲を消す)
//   restore  保存と復元: P の終わりの状態を保存し、別の列に戻してから B を読む
//   truncate 途中で切る: P + B の後ろ 16 トークンを消して、そこから書かせる
//   splice   別に作った塊の差し込み: B を単独 (位置 0) で読んで作った KV を、位置をずらして P の後ろに置く
// 選ぶ道: 一致すれば「近道」、エンジンが断れば「計算し直し」、受け付けるが一致しなければ「計算し直し (近道は出力が変わる)」。
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void quiet(enum ggml_log_level l, const char *t, void *u) { (void)u; (void)l; (void)t; }
static struct llama_context *ctx; static llama_memory_t mem; static const struct llama_vocab *V; static struct llama_model *model;

static int feed(const llama_token *t, int n, int pos0, int seq) {
    for (int s = 0; s < n; s += 512) {
        int m = n - s < 512 ? n - s : 512;
        llama_batch b = llama_batch_init(m, 0, 1);
        for (int i = 0; i < m; i++) { b.token[i] = t[s + i]; b.pos[i] = pos0 + s + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = s + i == n - 1; }
        b.n_tokens = m; int r = llama_decode(ctx, b); llama_batch_free(b);
        if (r != 0) return r;
    }
    return 0;
}
static int gen(int pos, int seq, llama_token *out, int n) {  // 直前の logits から貪欲に n トークン
    for (int k = 0; k < n; k++) {
        const float *l = llama_get_logits_ith(ctx, -1); int nv = llama_vocab_n_tokens(V), best = 0;
        for (int i = 1; i < nv; i++) if (l[i] > l[best]) best = i;
        out[k] = best; if (feed(&out[k], 1, pos + k, seq)) return k;
    }
    return n;
}
static void reset(void) { llama_memory_clear(mem, true); }
static int same(const llama_token *a, const llama_token *b, int n) { for (int i = 0; i < n; i++) if (a[i] != b[i]) return i; return n; }
static char meta[256];
static const char *mget(const char *suffix) {
    char key[128]; const char *arch = "general.architecture"; char an[64] = "";
    llama_model_meta_val_str(model, arch, an, sizeof an);
    snprintf(key, sizeof key, "%s.%s", an, suffix);
    if (llama_model_meta_val_str(model, key, meta, sizeof meta) < 0) return "";
    return meta;
}
#define G 24

int main(int argc, char **argv) {
    llama_log_set(quiet, NULL);
    llama_backend_init();
    model = llama_model_load_from_file(argv[1], llama_model_default_params());
    V = llama_model_get_vocab(model);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 2; cp.kv_unified = true; cp.n_threads = cp.n_threads_batch = 4;
    ctx = llama_init_from_model(model, cp); mem = llama_get_memory(ctx);
    char arch[64] = ""; llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch);
    printf("{\"model\": \"%s\", \"arch\": \"%s\", \"n_layer\": %d, \"recurrent\": %d, \"hybrid\": %d, \"full_attention_interval\": \"%s\", \"ssm_state_size\": \"%s\", \"expert_count\": \"%s\", \"can_shift\": %d",
           strrchr(argv[1], '/') ? strrchr(argv[1], '/') + 1 : argv[1], arch, llama_model_n_layer(model), llama_model_is_recurrent(model), llama_model_is_hybrid(model),
           mget("full_attention_interval"), mget("ssm.state_size"), mget("expert_count"), llama_memory_can_shift(mem));
    fflush(stdout);
    const char *P_TXT = "<|im_start|>system\nYou are a helpful assistant. Tools: read_file(path).<|im_end|>\n<|im_start|>user\nHere is the config.\n"
                        "[billing]\nport = 4087\nowner = Dubois\n[auth]\nport = 7430\nowner = Kim\n[search]\nport = 6421\nowner = Novak\n";
    const char *B_TXT = "[mailer]\nport = 3296\nowner = Ahmed\n[geo]\nport = 7751\nowner = Sato\nWhat is the port of the geo service? Then list all owners.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    static llama_token P[2048], B[2048], PB[4096], ref[G], got[G];
    int np = llama_tokenize(V, P_TXT, strlen(P_TXT), P, 2048, false, true);
    int nb = llama_tokenize(V, B_TXT, strlen(B_TXT), B, 2048, false, true);
    memcpy(PB, P, np * sizeof(llama_token)); memcpy(PB + np, B, nb * sizeof(llama_token));
    // 基準: P + B を普通に読む
    reset(); double t0 = now_ms(); feed(PB, np + nb, 0, 0); double full_ms = now_ms() - t0; gen(np + nb, 0, ref, G);
    printf(", \"full_read_ms\": %.1f, \"ops\": {", full_ms);
    // 対照: 近道なしで、P と B を別々の読み込みに分けただけ (分け方だけで出力が変わるかを見る。変わるなら、ほかの操作の基準はこちら)
    static llama_token ref2[G];
    { reset(); feed(P, np, 0, 0); feed(B, nb, np, 0); gen(np + nb, 0, ref2, G);
      printf("\"split\": {\"accepted\": 1, \"same_tokens\": %d}, ", same(ref, ref2, G)); }

    // prefix: P + 別の続き X を読んだあと、P の終わりまで戻して B を読む
    { reset(); feed(PB, np + 8, 0, 0); feed(B + 8, 8, np + 8, 0);  // 余計なものを後ろに足しておく
      int ok = llama_memory_seq_rm(mem, 0, np, -1);
      int r = ok ? feed(B, nb, np, 0) : -1; int m = r == 0 ? same(ref, (gen(np + nb, 0, got, G), got), G) : -1;
      printf("\"prefix\": {\"accepted\": %d, \"same_tokens\": %d}", ok && r == 0, m); }
    // restore: P の終わりの状態を保存し、消してから戻す
    { reset(); feed(P, np, 0, 0); double a = now_ms(); size_t sz = llama_state_seq_get_size(ctx, 0); uint8_t *buf = malloc(sz);
      llama_state_seq_get_data(ctx, buf, sz, 0); double b = now_ms(); reset(); size_t r = llama_state_seq_set_data(ctx, buf, sz, 0); double c = now_ms();
      int rr = r == sz ? feed(B, nb, np, 0) : -1; int m = rr == 0 ? same(ref, (gen(np + nb, 0, got, G), got), G) : -1;
      int m2 = rr == 0 ? same(ref2, got, G) : -1;
      printf(", \"restore\": {\"accepted\": %d, \"same_tokens\": %d, \"same_as_split\": %d, \"bytes\": %zu, \"save_ms\": %.1f, \"restore_ms\": %.1f}", r == sz && rr == 0, m, m2, sz, b - a, c - b); free(buf); }
    // truncate: P + B + 16 トークンの後ろを消して、P + B の終わりから書かせる
    { reset(); feed(PB, np + nb, 0, 0); llama_token extra[16]; gen(np + nb, 0, extra, 16);
      int ok = llama_memory_seq_rm(mem, 0, np + nb - 1, -1);  // 最後のトークンも消して読み直す (logits を出すため)
      int r = ok ? feed(PB + np + nb - 1, 1, np + nb - 1, 0) : -1; int m = r == 0 ? same(ref, (gen(np + nb, 0, got, G), got), G) : -1;
      printf(", \"truncate\": {\"accepted\": %d, \"same_tokens\": %d}", ok && r == 0, m); }
    // splice: B を位置 0 から単独で読んで作った KV を、P の後ろにずらして置く (最後のトークンだけ読み直して logits を出す)
    { int acc = 0, m = -1;
      if (llama_memory_can_shift(mem)) {
        reset(); feed(B, nb - 1, 0, 1); size_t sz = llama_state_seq_get_size(ctx, 1); uint8_t *buf = malloc(sz); llama_state_seq_get_data(ctx, buf, sz, 1);
        reset(); feed(P, np, 0, 0); llama_state_seq_set_data(ctx, buf, sz, 1); llama_memory_seq_add(mem, 1, 0, -1, np);
        llama_memory_seq_cp(mem, 1, 0, -1, -1); llama_memory_seq_rm(mem, 1, -1, -1);
        if (feed(B + nb - 1, 1, np + nb - 1, 0) == 0) { acc = 1; m = same(ref, (gen(np + nb, 0, got, G), got), G); }
        free(buf);
      }
      printf(", \"splice\": {\"accepted\": %d, \"same_tokens\": %d}", acc, m); }
    printf("}, \"gen_tokens\": %d}\n", G);
    return 0;
}
