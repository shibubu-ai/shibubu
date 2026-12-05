// 混成モデル (Qwen3.5: 普通の注意は 4 層に 1 層、残りは線形の層 = 再帰の状態) で、KV の差し込みに要る操作を
// エンジンが受け付けるかと、状態の保存点 1 つの大きさ・保存と復元の時間を測る (SPEC の K13、R3a、R9、X4)。
//   hybrid_probe MODEL N1 N2 ...   (N トークンを読んだ後の保存点を測る)
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void quiet(enum ggml_log_level l, const char *t, void *u) { (void)u; if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }

int main(int argc, char **argv) {
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model *model = llama_model_load_from_file(argv[1], llama_model_default_params());
    const struct llama_vocab *V = llama_model_get_vocab(model);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 16384; cp.n_batch = 1024; cp.n_ubatch = 1024; cp.n_seq_max = 2; cp.n_threads = cp.n_threads_batch = 4;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    llama_memory_t mem = llama_get_memory(ctx);
    printf("{\"model\": \"%s\", \"can_shift\": %d", argv[1], llama_memory_can_shift(mem));
    // 文: 計測 7 の文書を繰り返したもの
    static char text[200000]; text[0] = 0;
    while (strlen(text) < 60000) strcat(text, "[billing]\nport = 4087\nowner = Dubois\nversion = 5.13.11\nenabled = true\n\n");
    static llama_token T[40000]; int nt = llama_tokenize(V, text, strlen(text), T, 40000, false, true);
    int done = 0;
    printf(", \"points\": [");
    for (int a = 2; a < argc; a++) {
        int n = atoi(argv[a]); if (n > nt) n = nt;
        for (int s = done; s < n; s += 1024) {
            int m = n - s < 1024 ? n - s : 1024;
            llama_batch b = llama_batch_init(m, 0, 1);
            for (int i = 0; i < m; i++) { b.token[i] = T[s + i]; b.pos[i] = s + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 0; }
            b.n_tokens = m; llama_decode(ctx, b); llama_batch_free(b);
        }
        done = n;
        double t0 = now_ms(); size_t sz = llama_state_seq_get_size(ctx, 0);
        uint8_t *buf = malloc(sz); llama_state_seq_get_data(ctx, buf, sz, 0); double t1 = now_ms();
        llama_memory_seq_rm(mem, 1, -1, -1);
        double t2 = now_ms(); size_t r = llama_state_seq_set_data(ctx, buf, sz, 1); double t3 = now_ms();
        printf("%s{\"tokens\": %d, \"bytes\": %zu, \"save_ms\": %.1f, \"restore_ms\": %.1f, \"restore_ok\": %d}", a > 2 ? ", " : "", n, sz, t1 - t0, t3 - t2, r == sz);
        llama_memory_seq_rm(mem, 1, -1, -1);
        free(buf);
    }
    // 途中の範囲を消せるか (X4、R9 の差し込み先を空ける)、位置をずらせるか
    bool rm_mid = llama_memory_seq_rm(mem, 0, done / 2, done / 2 + 16);
    bool rm_tail = llama_memory_seq_rm(mem, 0, done - 16, -1);
    printf("], \"rm_middle_ok\": %d, \"rm_tail_ok\": %d}\n", rm_mid, rm_tail);
    return 0;
}
