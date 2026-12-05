// moe_ssd_prefetch: RAM に入りきらない MoE を mmap で動かし (専門家は使うときに SSD から読まれる)、
// 専門家の先読みで生成が速くなるかを実測する。出力 (貪欲に選んだトークン列) が変わらないことも確かめる。
//
// MODE (環境変数 PF_MODE):
//   none : 何もしない (同じ評価コールバックは通す)
//   cur  : 層 l の専門家が選ばれた直後に、その 8 個の重みをまとめて madvise(WILLNEED) (1 つずつのページフォルトを並列の読み込みに替える)
//   next : cur に加え、層 l の振り分け器の入力を層 l+1 の振り分け器に通して当てた専門家を先に WILLNEED
//   warm : 起動時に、使われ方の記録 (PF_COUNTS) の多い順に PF_WARM_MB まで WILLNEED してから始める (cur と組み合わせる)
//   warmnext: warm + next
// 使われ方は PF_SAVE に保存できる (層 x 専門家の回数、float32)。
// 使い方: moe_ssd_prefetch -m MODEL -f PROMPT_FILE -n 128 -t 4 -nr -c 2048
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

struct expert_span { size_t off; size_t stride; };   // file offset of expert 0, bytes per expert

struct pf_state {
    std::string mode;
    int n_layer = 0, n_expert = 0, k = 0, n_embd = 0;
    uint8_t * map = nullptr; size_t map_size = 0; size_t page = 4096;
    std::vector<std::vector<expert_span>> spans;  // [layer][tensor]
    std::vector<std::vector<float>> gate, norm;   // router [E*D], ffn norm [D]
    std::vector<float> counts;                     // [layer*E]
    std::vector<char> tmp; std::vector<float> x, logits;
    size_t n_advise_cur = 0, n_advise_next = 0, n_pred_hit = 0, n_pred_tot = 0;
    std::vector<std::vector<int>> pred;            // [layer] experts predicted for the single decode token
    bool cur = false, next = false;
    // PF_ASYNC=1: the next-layer madvise calls go to a worker thread, so the compute thread does not wait for them
    // PF_NOADV=1: predict but do not advise (measures the cost of the prediction and the extra graph splits alone)
    bool async = false, noadv = false, stop = false;
    std::mutex mu; std::condition_variable cv; std::deque<std::pair<int,int>> q;
};

static int layer_of(const char * name, const char * prefix) {
    size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0 || name[n] != '-') return -1;
    return atoi(name + n + 1);
}

static void advise_expert(pf_state * st, int l, int e) {
    for (const auto & sp : st->spans[l]) {
        size_t a = sp.off + (size_t) e * sp.stride, b = a + sp.stride;
        a &= ~(st->page - 1);
        madvise(st->map + a, b - a, MADV_WILLNEED);
    }
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (pf_state *) ud;
    int lt = layer_of(t->name, "ffn_moe_topk");
    // next layer: observe the router logits of layer l and read their input (src[1], layer l's normed hidden state).
    // (asking for "ffn_norm" itself splits the CPU graph at a point that corrupts the heap in 808d1fe, so it is not used)
    int ln = st->next ? layer_of(t->name, "ffn_moe_logits") : -1;
    if (ask) return lt >= 0 || ln >= 0;
    if (lt >= 0) {
        int k = (int) t->ne[0], nt = (int) t->ne[1];
        st->tmp.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, st->tmp.data(), 0, ggml_nbytes(t));
        for (int i = 0; i < nt; i++) for (int j = 0; j < k; j++) {
            int e = *(const int32_t *)(st->tmp.data() + i * t->nb[1] + j * t->nb[0]);
            st->counts[(size_t) lt * st->n_expert + e] += 1;
            if (st->cur && nt <= 8) { advise_expert(st, lt, e); st->n_advise_cur++; }
            if (nt == 1 && st->next && !st->pred[lt].empty()) { st->n_pred_tot++; st->n_pred_hit += std::find(st->pred[lt].begin(), st->pred[lt].end(), e) != st->pred[lt].end(); }
        }
    } else if (ln >= 0 && ln + 1 < st->n_layer && t->ne[1] <= 8 && t->src[1]) {
        t = t->src[1];
        const int D = (int) t->ne[0], nt = (int) t->ne[1], E = st->n_expert, jl = ln + 1;
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || D != st->n_embd || st->k <= 0 || st->k > E || jl >= (int) st->gate.size()) {
            if (getenv("PF_DEBUG")) fprintf(stderr, "skip ffn_norm-%d type=%d D=%d k=%d\n", ln, t->type, D, st->k);
            return true;
        }
        st->x.resize((size_t) D * nt);
        ggml_backend_tensor_get(t, st->x.data(), 0, ggml_nbytes(t));
        st->logits.resize(E);
        std::vector<int> idx(E);
        for (int i = 0; i < nt; i++) {
            float * v = st->x.data() + (size_t) i * D;
            for (int d = 0; d < D; d++) { float a = st->norm[ln][d]; v[d] = a != 0 ? v[d] / a * st->norm[jl][d] : 0; }
            for (int e = 0; e < E; e++) { const float * w = st->gate[jl].data() + (size_t) e * D; float s = 0; for (int d = 0; d < D; d++) s += w[d] * v[d]; st->logits[e] = s; }
            for (int e = 0; e < E; e++) idx[e] = e;
            std::partial_sort(idx.begin(), idx.begin() + st->k, idx.end(), [&](int a, int b) { return st->logits[a] > st->logits[b]; });
            if (!st->noadv) {
                if (st->async) { std::lock_guard<std::mutex> lk(st->mu); for (int j = 0; j < st->k; j++) st->q.emplace_back(jl, idx[j]); st->cv.notify_one(); }
                else for (int j = 0; j < st->k; j++) advise_expert(st, jl, idx[j]);
                st->n_advise_next += st->k;
            }
            if (nt == 1) st->pred[jl].assign(idx.begin(), idx.begin() + st->k);
        }
    }
    return true;
}

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();

    pf_state st;
    const char * m = getenv("PF_MODE"); st.mode = m ? m : "none";
    st.cur  = st.mode != "none";
    st.next = st.mode == "next" || st.mode == "warmnext";
    st.page = (size_t) sysconf(_SC_PAGESIZE);
    st.async = getenv("PF_ASYNC") != nullptr; st.noadv = getenv("PF_NOADV") != nullptr;

    // the expert tensors' places in the file, the routers and norms (read through our own mapping of the same file: the page cache is shared)
    gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ nullptr };
    ggml_context * gctx = nullptr; gp.ctx = &gctx;
    gguf_context * g = gguf_init_from_file(params.model.path.c_str(), gp);
    if (!g) { fprintf(stderr, "gguf open failed\n"); return 1; }
    int fd = open(params.model.path.c_str(), O_RDONLY);
    st.map_size = (size_t) lseek(fd, 0, SEEK_END);
    st.map = (uint8_t *) mmap(nullptr, st.map_size, PROT_READ, MAP_SHARED, fd, 0);
    madvise(st.map, st.map_size, MADV_RANDOM); // our mapping must not read ahead by itself
    const size_t data_off = gguf_get_data_offset(g);
    for (int l = 0;; l++) {
        char name[128];
        snprintf(name, sizeof(name), "blk.%d.ffn_gate_inp.weight", l);
        int64_t ti = gguf_find_tensor(g, name);
        if (ti < 0) break;
        ggml_tensor * tg = ggml_get_tensor(gctx, name);
        GGML_ASSERT(tg->type == GGML_TYPE_F32);
        st.n_embd = (int) tg->ne[0]; st.n_expert = (int) tg->ne[1];
        const float * p = (const float *) (st.map + data_off + gguf_get_tensor_offset(g, ti));
        st.gate.emplace_back(p, p + (size_t) st.n_embd * st.n_expert);
        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", l);
        ti = gguf_find_tensor(g, name);
        const float * q = (const float *) (st.map + data_off + gguf_get_tensor_offset(g, ti));
        st.norm.emplace_back(q, q + st.n_embd);
        std::vector<expert_span> sp;
        for (const char * w : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
            snprintf(name, sizeof(name), "blk.%d.%s.weight", l, w);
            int64_t tj = gguf_find_tensor(g, name);
            if (tj < 0) continue;
            ggml_tensor * te = ggml_get_tensor(gctx, name);
            sp.push_back({ data_off + gguf_get_tensor_offset(g, tj), ggml_nbytes(te) / (size_t) te->ne[2] });
        }
        st.spans.push_back(sp);
        st.n_layer = l + 1;
    }
    st.counts.assign((size_t) st.n_layer * st.n_expert, 0.0f);
    st.pred.resize(st.n_layer);

    double t_warm = 0;
    if (st.mode == "warm" || st.mode == "warmnext") {
        const char * cf = getenv("PF_COUNTS"); const char * wm = getenv("PF_WARM_MB");
        size_t budget = (size_t) (wm ? atof(wm) : 8000) * 1024 * 1024;
        std::vector<float> c((size_t) st.n_layer * st.n_expert, 0.0f);
        FILE * f = cf ? fopen(cf, "rb") : nullptr;
        if (f) { size_t r = fread(c.data(), sizeof(float), c.size(), f); (void) r; fclose(f); }
        std::vector<int> idx(c.size()); for (size_t i = 0; i < idx.size(); i++) idx[i] = (int) i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return c[a] > c[b]; });
        double t0 = now_ms(); size_t used = 0, n = 0;
        size_t per = 0; for (auto & s : st.spans[0]) per += s.stride;
        for (int key : idx) { if (c[key] <= 0 || used + per > budget) break; advise_expert(&st, key / st.n_expert, key % st.n_expert); used += per; n++; }
        t_warm = now_ms() - t0;
        fprintf(stderr, "warm: advised %zu experts (%.0f MiB) in %.1f ms\n", n, used / 1048576.0, t_warm);
    }

    std::thread worker;
    if (st.async) worker = std::thread([&st] {
        std::unique_lock<std::mutex> lk(st.mu);
        for (;;) {
            st.cv.wait(lk, [&] { return st.stop || !st.q.empty(); });
            if (st.q.empty() && st.stop) return;
            auto job = st.q.front(); st.q.pop_front();
            lk.unlock(); advise_expert(&st, job.first, job.second); lk.lock();
        }
    });
    params.cb_eval = cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    double t_load0 = now_ms();
    auto init = common_init_from_params(params);
    auto * model = init->model(); auto * ctx = init->context();
    if (!model || !ctx) return 1;
    { char buf[32]; st.k = llama_model_meta_val_str(model, (std::string(llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) > 0 ? buf : "") + ".expert_used_count").c_str(), buf, sizeof(buf)) > 0 ? atoi(buf) : 8; }
    double t_load = now_ms() - t_load0;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks = common_tokenize(ctx, params.prompt, true, true);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    double t0 = now_ms();
    { common_batch b(ctx); for (size_t i = 0; i < toks.size(); i++) b.add(toks[i], (llama_pos) i, 0, i + 1 == toks.size());
      if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) return 1; }
    double t_prompt = now_ms() - t0;
    std::vector<llama_token> out; std::vector<double> tt;
    llama_pos pos = (llama_pos) toks.size();
    for (int i = 0; i < params.n_predict; i++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        llama_token best = (llama_token) (std::max_element(lg, lg + n_vocab) - lg);
        out.push_back(best);
        double a = now_ms();
        common_batch b(ctx); b.add(best, pos++, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) return 1;
        tt.push_back(now_ms() - a);
    }
    if (st.async) { { std::lock_guard<std::mutex> lk(st.mu); st.stop = true; } st.cv.notify_one(); worker.join(); }
    unsigned long long h = 1469598103934665603ull; for (auto x : out) { h ^= (unsigned) x; h *= 1099511628211ull; }
    double sum = 0, s32 = 0; for (size_t i = 0; i < tt.size(); i++) { sum += tt[i]; if (i < 32) s32 += tt[i]; }
    printf("{\"mode\":\"%s\",\"async\":%d,\"noadv\":%d,\"prompt_tokens\":%zu,\"gen_tokens\":%zu,\"load_ms\":%.0f,\"warm_ms\":%.0f,\"prompt_ms\":%.0f,\"gen_tok_s\":%.3f,\"first32_tok_s\":%.3f,\"hash\":\"%016llx\",\"advise_cur\":%zu,\"advise_next\":%zu,\"pred_hit\":%.4f}\n",
           st.mode.c_str(), (int) st.async, (int) st.noadv, toks.size(), out.size(), t_load, t_warm, t_prompt, out.size() / (sum / 1000), std::min<size_t>(32, out.size()) / (s32 / 1000), h, st.n_advise_cur, st.n_advise_next, st.n_pred_tot ? (double) st.n_pred_hit / st.n_pred_tot : 0.0);
    if (const char * sp = getenv("PF_SAVE")) { FILE * f = fopen(sp, "wb"); fwrite(st.counts.data(), sizeof(float), st.counts.size(), f); fclose(f); }
    llama_backend_free();
    return 0;
}
