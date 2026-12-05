// 計測 12: 道具の結果 (文書がいくつあってもよい) を、前もって作った KV で差し込む試作を、1 つのエンジンで比べる。
// 計測 7 の kvsplice.c / blend.c を一般化したもの。標準入力で問題を受け取り、1 行 1 JSON で返す常駐プロセス。
//
// 1 つの問題 = head (会話の頭) + docs[0..n) (道具の結果) + tail (質問と assistant の頭)。
// モード (カンマ区切りの key=value):
//   text                普通に全部読む (基準)
//   pre=none|head|gen   文書の KV を前もって作るときに、前に何を置くか
//                         none: 何も置かない。位置 0 から (計測 7 と同じ)
//                         head: 会話の頭と同じ文字列を置いて作り、その部分の KV は捨てる
//                               (OS が「決まった頭」の後ろに結果が来ると知っている場合)
//                         gen:  決まった短い頭 (system の一行) を置いて作り、捨てる (どの会話にも使える)
//   sel=none|hkvd|head|rand  計算し直すトークンの選び方 (CacheBlend の HKVD、頭から、無作為)
//   r=0.15              計算し直す割合 (全文書のトークンに対して)
//   layer=1             ずれを測る層 (hkvd のとき)
//   sink=K              各文書の頭 K トークンを必ず計算し直す (EPIC の LegoLink)
//
// 入力:  "Q <mode>\n" "<n_parts>\n" そのあと各部分ごとに "<bytes>\n<bytes の中身>"  (部分 0 = head、最後 = tail、間 = docs)
//        "CLEAR\n" で作り置きの KV を全部捨てる
// 出力:  {"answer", "prompt_tok", "doc_tok", "recomputed", "prep_ms", "head_ms", "insert_ms", "tail_ms", "ttft_ms", "gen_ms", "gen_tok"}
//
// 位置の飛ぶバッチ (途中のトークンだけ計算し直す) には exp7/llama-allow-pos-gaps.patch と LLAMA_ALLOW_POS_GAPS=1 が要る。
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

#define MAXT 32768
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static const struct llama_vocab *V;
static struct llama_context *ctx;
static llama_memory_t mem;
static int NUBATCH = 1024, MAXGEN = 32;

static int tok(const char *s, llama_token *out, int max) {
    int n = llama_tokenize(V, s, strlen(s), out, max, false, true);
    if (n < 0) { fprintf(stderr, "tokenize overflow\n"); exit(1); }
    return n;
}

// ---- 浅い層の V を取り出す (ubatch ごとに呼ばれるので、後ろに足していく)
static int CAPTURE = 0, PROBE = 1, ABORT = 0;
static float *CAP = NULL; static int CAP_N = 0, CAP_D = 0;
static bool cb(struct ggml_tensor *t, bool ask, void *ud) {
    (void)ud;
    if (!CAPTURE) return ask ? false : true;
    char want[32]; snprintf(want, sizeof want, "Vcur-%d", PROBE);
    if (strcmp(t->name, want) != 0) return ask ? false : true;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32) return true;
    int n = (int)t->ne[ggml_n_dims(t) - 1];
    int d = (int)(ggml_nelements(t) / n);
    CAP = realloc(CAP, sizeof(float) * d * (CAP_N + n)); CAP_D = d;
    ggml_backend_tensor_get(t, CAP + (size_t)CAP_N * d, 0, sizeof(float) * d * n);
    CAP_N += n;
    return ABORT ? false : true;  // 浅い層まで来たら、残りの層は計算しない
}

static void feed_at(const llama_token *t, const int *pos, int n, int seq, int want_logits) {
    for (int s = 0; s < n; s += NUBATCH) {  // ubatch ごとに分けて渡す (途中で止める計算は ubatch 単位で止まるため)
        int m = n - s < NUBATCH ? n - s : NUBATCH;
        llama_batch b = llama_batch_init(m, 0, 1);
        for (int i = 0; i < m; i++) { b.token[i] = t[s + i]; b.pos[i] = pos[s + i]; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = want_logits && s + i == n - 1; }
        b.n_tokens = m;
        int r = llama_decode(ctx, b);
        if (r != 0 && !ABORT) { fprintf(stderr, "decode failed %d\n", r); exit(1); }
        llama_batch_free(b);
    }
}
static void feed(const llama_token *t, int n, int pos0, int seq) {
    static int P[MAXT]; for (int i = 0; i < n; i++) P[i] = pos0 + i;
    feed_at(t, P, n, seq, 1);
}
static llama_token argmax(void) {
    const float *l = llama_get_logits_ith(ctx, -1); int nv = llama_vocab_n_tokens(V); llama_token best = 0;
    for (int i = 1; i < nv; i++) if (l[i] > l[best]) best = i;
    return best;
}
static void json_str(const char *s) {
    putchar('"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') printf("\\%c", c); else if (c == '\n') printf("\\n"); else if (c == '\t') printf("\\t"); else if (c >= 32) putchar(c);
    }
    putchar('"');
}
static int cmp_desc(const void *a, const void *b) { float x = ((const float *)a)[0], y = ((const float *)b)[0]; return x < y ? 1 : x > y ? -1 : 0; }
static uint64_t fnv(const char *s, uint64_t h) { for (; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ULL; } return h; }

// ---- 作り置きの KV (文書の文字列と前置きで引く)
typedef struct { uint64_t key; int n, npre; llama_token *t; uint8_t *kv; size_t sz; float *v; int vd; double build_ms; } Entry;
static Entry cache[256]; static int ncache = 0;
static const char *GEN_PRE = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n";

static Entry *build(const char *doc, const char *pre, int *was_cached) {
    uint64_t key = fnv(doc, fnv(pre, 1469598103934665603ULL));
    for (int i = 0; i < ncache; i++) if (cache[i].key == key) { *was_cached = 1; return &cache[i]; }
    *was_cached = 0;
    if (ncache == 256) { fprintf(stderr, "cache full\n"); exit(1); }
    Entry *e = &cache[ncache++]; e->key = key;
    static llama_token buf[MAXT];
    int npre = tok(pre, buf, MAXT), n = tok(doc, buf + npre, MAXT - npre);
    // 文書だけを切り出してトークン化したものと、前置きの後ろに続けたものが一致するとは限らないので、続けたほうを使う
    e->n = n; e->npre = npre; e->t = malloc(sizeof(llama_token) * n); memcpy(e->t, buf + npre, sizeof(llama_token) * n);
    llama_memory_clear(mem, true);
    double t0 = now_ms();
    CAP_N = 0; CAPTURE = 1; ABORT = 0;
    feed(buf, npre + n, 0, 1);  // 前置き + 文書。位置は 0 から
    CAPTURE = 0;
    e->build_ms = now_ms() - t0;
    e->vd = CAP_D; e->v = malloc(sizeof(float) * (size_t)n * CAP_D);
    memcpy(e->v, CAP + (size_t)npre * CAP_D, sizeof(float) * (size_t)n * CAP_D);  // 前置きの分は捨てる
    if (npre) llama_memory_seq_rm(mem, 1, 0, npre);  // 前置きの KV は捨てる (会話には入れない)
    e->sz = llama_state_seq_get_size(ctx, 1); e->kv = malloc(e->sz);
    llama_state_seq_get_data(ctx, e->kv, e->sz, 1);
    llama_memory_clear(mem, true);
    return e;
}
static void cache_clear(void) {
    for (int i = 0; i < ncache; i++) { free(cache[i].t); free(cache[i].kv); free(cache[i].v); }
    ncache = 0;
}

static const char *opt(const char *mode, const char *key, const char *def) {
    static char val[64]; size_t kl = strlen(key);
    for (const char *p = mode; p && *p; ) {
        if (strncmp(p, key, kl) == 0 && p[kl] == '=') {
            const char *e = strchr(p, ','); size_t l = e ? (size_t)(e - p - kl - 1) : strlen(p + kl + 1);
            if (l > 63) l = 63; memcpy(val, p + kl + 1, l); val[l] = 0; return val;
        }
        p = strchr(p, ','); if (p) p++;
    }
    return def;
}

static char *read_part(void) {
    size_t n; if (scanf("%zu", &n) != 1) exit(1); getchar();
    char *b = malloc(n + 1); if (fread(b, 1, n, stdin) != n) exit(1); b[n] = 0; return b;
}

// APE の「温度」: 文書のトークンの K を KSCALE 倍する (= その文書への注意の logits を KSCALE 倍、温度 1/KSCALE)。
// K は RoPE を当てた後の値で持っているが、倍率は回転と入れ替えられるので、位置をずらす前に掛けてよい。
// 保存した KV の中の K の場所は、セルの並び (pos, n_seq=1, seq=1) を手がかりに探す。f16 のときだけ。
static float KSCALE = 1.0f;
static uint8_t *scaled_copy(Entry *e) {
    static uint8_t *buf = NULL; static size_t cap = 0;
    if (cap < e->sz) { buf = realloc(buf, e->sz); cap = e->sz; }
    memcpy(buf, e->kv, e->sz);
    if (KSCALE == 1.0f) return buf;
    size_t o = 0; int found = 0;
    for (; o + 16 < e->sz && o < 64; o += 4) {
        uint32_t cnt, ns; int32_t p0, sid;
        memcpy(&cnt, buf + o, 4); memcpy(&p0, buf + o + 4, 4); memcpy(&ns, buf + o + 8, 4); memcpy(&sid, buf + o + 12, 4);
        if (cnt == (uint32_t)e->n && p0 == e->npre && ns == 1 && sid == 1) { found = 1; break; }
    }
    if (!found) { fprintf(stderr, "kscale: layout not found\n"); return buf; }
    size_t q = o + 4 + (size_t)e->n * 12;  // セルごとに pos, n_seq_id, seq_id
    uint32_t vtrans, nl; memcpy(&vtrans, buf + q, 4); memcpy(&nl, buf + q + 4, 4); q += 16;
    for (uint32_t l = 0; l < nl; l++) {
        int32_t ty; uint64_t rs; memcpy(&ty, buf + q, 4); memcpy(&rs, buf + q + 4, 8); q += 12;
        if (ty != GGML_TYPE_F16) { fprintf(stderr, "kscale: K is not f16\n"); return buf; }
        ggml_fp16_t *k = (ggml_fp16_t *)(buf + q); size_t m = (size_t)e->n * rs / 2;
        for (size_t i = 0; i < m; i++) k[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(k[i]) * KSCALE);
        q += (size_t)e->n * rs;
    }
    return buf;
}

static void put_doc_kv(Entry *e, int off) {
    llama_state_seq_set_data(ctx, scaled_copy(e), e->sz, 1);
    llama_memory_seq_add(mem, 1, 0, -1, off - e->npre);  // 位置をずらす (RoPE は次の decode で回し直される)
    llama_memory_seq_cp(mem, 1, 0, -1, -1);
    llama_memory_seq_rm(mem, 1, -1, -1);
}

static void run(const char *mode, char **parts, int np) {
    static llama_token H[MAXT], T[4096], DT[MAXT];
    int nh = tok(parts[0], H, MAXT), nt = tok(parts[np - 1], T, 4096), ndoc = np - 2;
    int text = strncmp(mode, "text", 4) == 0 && (mode[4] == 0 || mode[4] == ',');
    char pk[64], sel[64];
    strcpy(pk, opt(mode, "pre", "none")); strcpy(sel, opt(mode, "sel", "none"));  // opt は同じ置き場を返すので写しておく
    const char *pre = strcmp(pk, "head") == 0 ? parts[0] : strcmp(pk, "gen") == 0 ? GEN_PRE : "";
    float R = atof(opt(mode, "r", "0.15"));
    int sink = atoi(opt(mode, "sink", "0"));
    PROBE = atoi(opt(mode, "layer", "1"));
    KSCALE = atof(opt(mode, "kscale", "1"));
    int maxgen = atoi(opt(mode, "gen", "0")); if (!maxgen) maxgen = MAXGEN;
    int stop_nl = strcmp(opt(mode, "stop", "nl"), "nl") == 0;  // stop=eog で改行では止めない (道具呼び出しを書かせるとき)

    Entry *E[256]; int off[257]; double prep = 0; int nd = 0;
    off[0] = nh;
    for (int d = 0; d < ndoc; d++) {
        if (text) {
            int n = tok(parts[1 + d], DT + nd, MAXT - nd); off[d + 1] = off[d] + n; nd += n;
        } else {
            int c; E[d] = build(parts[1 + d], pre, &c);
            if (!c) prep += E[d]->build_ms;
            memcpy(DT + nd, E[d]->t, sizeof(llama_token) * E[d]->n);
            off[d + 1] = off[d] + E[d]->n; nd += E[d]->n;
        }
    }
    int end = nh + nd;
    llama_memory_clear(mem, true);
    double t0 = now_ms();
    feed(H, nh, 0, 0);
    double t1 = now_ms(); int nre = 0;
    if (text) {
        if (nd) feed(DT, nd, nh, 0);
    } else {
        for (int d = 0; d < ndoc; d++) put_doc_kv(E[d], off[d]);
        static int selv[MAXT]; static char mark[MAXT]; int nsel = 0;
        memset(mark, 0, nd);
        if (sink) for (int d = 0; d < ndoc; d++) for (int i = 0; i < sink && i < E[d]->n; i++) mark[off[d] - nh + i] = 1;
        int k = (int)(R * nd + 0.5);
        if (strcmp(sel, "head") == 0) {
            for (int d = 0; d < ndoc; d++) { int kk = (int)(R * E[d]->n + 0.5); for (int i = 0; i < kk; i++) mark[off[d] - nh + i] = 1; }
        } else if (strcmp(sel, "rand") == 0) {
            static int idx[MAXT]; for (int i = 0; i < nd; i++) idx[i] = i;
            srand(12345); for (int i = nd - 1; i > 0; i--) { int j = rand() % (i + 1); int x = idx[i]; idx[i] = idx[j]; idx[j] = x; }
            for (int i = 0; i < k; i++) mark[idx[i]] = 1;
        } else if (strcmp(sel, "hkvd") == 0) {
            // 文書全体を会話の中で浅い層まで計算し (そこで止める)、単独で作ったときの V と比べる
            llama_memory_seq_rm(mem, 0, nh, -1);
            CAP_N = 0; CAPTURE = 1; ABORT = 1;
            feed(DT, nd, nh, 0);
            CAPTURE = 0; ABORT = 0;
            llama_memory_seq_rm(mem, 0, nh, -1);  // 途中で止めた計算の跡を消し、作り置きの KV を戻し直す
            for (int d = 0; d < ndoc; d++) put_doc_kv(E[d], off[d]);
            static float dev[MAXT][2]; int vd = E[0]->vd;
            for (int d = 0, i = 0; d < ndoc; d++) for (int j = 0; j < E[d]->n; j++, i++) {
                const float *a = CAP + (size_t)i * vd, *b = E[d]->v + (size_t)j * vd; double num = 0, den = 0;
                for (int x = 0; x < vd; x++) { double y = a[x] - b[x]; num += y * y; den += (double)b[x] * b[x]; }
                dev[i][0] = (float)sqrt(num / (den + 1e-9)); dev[i][1] = (float)i;
            }
            qsort(dev, nd, sizeof dev[0], cmp_desc);
            for (int i = 0; i < k; i++) mark[(int)dev[i][1]] = 1;
        }
        static llama_token bt[MAXT]; static int bp[MAXT];
        for (int i = 0; i < nd; i++) if (mark[i]) { selv[nsel] = i; bt[nsel] = DT[i]; bp[nsel] = nh + i; nsel++; }
        if (nsel) {
            for (int i = 0; i < nsel; i++) llama_memory_seq_rm(mem, 0, bp[i], bp[i] + 1);
            feed_at(bt, bp, nsel, 0, 0);  // 選んだトークンだけを、全部の層で、本来の位置のまま計算し直す
        }
        nre = nsel;
    }
    double t2 = now_ms();
    feed(T, nt, end, 0);
    double t3 = now_ms();
    static char ans[16384]; memset(ans, 0, sizeof ans); int al = 0, pos = end + nt, ng = 0;
    for (; ng < maxgen; ng++) {
        llama_token x = argmax();
        if (llama_vocab_is_eog(V, x)) break;
        char piece[128]; int m = llama_token_to_piece(V, x, piece, sizeof piece, 0, false);
        if (stop_nl && m > 0 && memchr(piece, '\n', m) && al > 0) break;  // 計測台の plain と同じく改行で止める
        if (m > 0 && al + m < 16000) { memcpy(ans + al, piece, m); al += m; }
        feed(&x, 1, pos++, 0);
    }
    double t4 = now_ms();
    printf("{\"answer\": "); json_str(ans);
    printf(", \"prompt_tok\": %d, \"doc_tok\": %d, \"recomputed\": %d, \"prep_ms\": %.1f, \"head_ms\": %.1f, \"insert_ms\": %.1f, \"tail_ms\": %.1f, \"ttft_ms\": %.1f, \"gen_ms\": %.1f, \"gen_tok\": %d}\n",
           text ? nh + nd + nt : nh + nre + nt, nd, nre, prep, t1 - t0, t2 - t1, t3 - t2, t3 - t0, t4 - t3, ng);
    fflush(stdout);
}

static void quiet(enum ggml_log_level l, const char *t, void *u) { (void)u; if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: kvserve MODEL < requests\n"); return 1; }
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    if (getenv("N_GPU_LAYERS")) mp.n_gpu_layers = atoi(getenv("N_GPU_LAYERS"));
    if (getenv("MAXGEN")) MAXGEN = atoi(getenv("MAXGEN"));
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    V = llama_model_get_vocab(model);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = getenv("N_CTX") ? atoi(getenv("N_CTX")) : 20480; cp.n_batch = NUBATCH; cp.n_ubatch = NUBATCH; cp.n_seq_max = 2; cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = getenv("N_THREADS") ? atoi(getenv("N_THREADS")) : 4;
    cp.cb_eval = cb; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    ctx = llama_init_from_model(model, cp);
    mem = llama_get_memory(ctx);
    if (!llama_memory_can_shift(mem)) { fprintf(stderr, "cannot shift\n"); return 1; }
    fprintf(stderr, "ready\n");
    char line[512];
    while (fgets(line, sizeof line, stdin)) {
        if (strncmp(line, "CLEAR", 5) == 0) { cache_clear(); printf("{}\n"); fflush(stdout); continue; }
        if (line[0] != 'Q') continue;
        char mode[256]; if (sscanf(line + 2, "%255s", mode) != 1) continue;
        int np; if (scanf("%d", &np) != 1) break; getchar();
        char *parts[258]; for (int i = 0; i < np && i < 258; i++) parts[i] = read_part();
        run(mode, parts, np);
        for (int i = 0; i < np; i++) free(parts[i]);
    }
    return 0;
}
