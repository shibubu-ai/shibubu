// 実験 13 (SPEC M15 の「並べ方」だけ): 専門家の読み込みを、記録した振り分け (topk) どおりに再生して、
// 今の GGUF の並び (1 専門家 = gate/up/down の 3 か所) と、専門家ごとに連続した 1 塊の並びで、読み込みの量と時間を比べる。
// RAM に置ける専門家の枠 (LRU) を決め、外れた専門家だけを読む。外れの集合はどの並びでも同じなので、差は並べ方と読み方だけ。
// 連続した塊の並びは、ファイルを書き直さず、同じ大きさの連続した範囲を専門家ごとに 1 つずつ割り当てて読む (読む位置と大きさの型が同じ)。
//
// 使い方: io_replay MODEL.gguf TRACE.topk N_TOKENS LAYOUT(gguf|packed) DIRECT(0|1) QD CACHE_MB [WARM_TOKENS: only fill the LRU]
//   TRACE は moe_trace (実験 8) の出力: [token][layer][k] の uint16
#include "gguf.h"
#include "ggml.h"
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <thread>
#include <atomic>
#include <unordered_map>
#include <vector>
#include <string>

struct span { size_t off, len; };
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 8) { fprintf(stderr, "usage\n"); return 1; }
    const char * mp = argv[1]; const char * tp = argv[2]; int NT = atoi(argv[3]);
    std::string layout = argv[4]; bool direct = atoi(argv[5]); int qd = atoi(argv[6]); size_t cache = (size_t) atof(argv[7]) * 1048576;
    int skip = argc > 8 ? atoi(argv[8]) : 0;
    gguf_init_params gp = { true, nullptr }; ggml_context * gctx = nullptr; gp.ctx = &gctx;
    gguf_context * g = gguf_init_from_file(mp, gp);
    const size_t data_off = gguf_get_data_offset(g);
    int L = 0, E = 0; std::vector<std::vector<span>> parts; // [l*E+e] -> spans
    std::vector<size_t> tensor_off; size_t per = 0, lo = SIZE_MAX;
    for (int l = 0;; l++) {
        char n[128]; std::vector<std::pair<size_t,size_t>> t3;
        for (const char * w : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
            snprintf(n, sizeof n, "blk.%d.%s.weight", l, w);
            int64_t ti = gguf_find_tensor(g, n); if (ti < 0) break;
            ggml_tensor * t = ggml_get_tensor(gctx, n);
            E = (int) t->ne[2];
            t3.push_back({ data_off + gguf_get_tensor_offset(g, ti), ggml_nbytes(t) / E });
            lo = std::min(lo, (size_t) (data_off + gguf_get_tensor_offset(g, ti)));
        }
        if (t3.size() < 3) break;
        L = l + 1; per = t3[0].second + t3[1].second + t3[2].second;
        for (int e = 0; e < E; e++) { std::vector<span> s; for (auto & x : t3) s.push_back({ x.first + e * x.second, x.second }); parts.push_back(s); }
    }
    // packed: expert (l,e) gets one contiguous range of `per` bytes, laid out in order from the first expert tensor
    const size_t A = 4096;
    size_t per_al = (per + A - 1) / A * A;
    struct stat stt; stat(mp, &stt);
    // (the expert tensors are not one block in the GGUF, so the ranges wrap inside the file: the read pattern is what matters, the bytes are not used)
    const size_t base = lo / A * A, room = ((size_t) stt.st_size - base - per_al) / A * A;
    if (layout == "packed") for (int i = 0; i < L * E; i++) parts[i] = { { base + ((size_t) i * per_al) % room, per_al } };
    for (auto & p : parts) for (auto & s : p) if (s.off + s.len > (size_t) stt.st_size) { fprintf(stderr, "out of file\n"); return 1; }

    int fd = open(mp, O_RDONLY | (direct ? O_DIRECT : 0));
    FILE * tf = fopen(tp, "rb"); fseek(tf, 0, SEEK_END); long tsz = ftell(tf); fseek(tf, 0, SEEK_SET);
    const int K = 8; long avail = tsz / (2L * L * K);
    std::vector<uint16_t> tr((size_t) avail * L * K); fread(tr.data(), 2, tr.size(), tf); fclose(tf);
    if (skip + NT > avail) NT = (int) avail - skip;

    // LRU of experts held in RAM
    size_t slots = cache / per; std::list<int> lru; std::unordered_map<int, std::list<int>::iterator> pos;
    std::vector<std::vector<char>> bufs(qd);
    size_t maxlen = 0; for (auto & p : parts) for (auto & s : p) maxlen = std::max(maxlen, s.len + 2 * A);
    std::vector<char *> abuf(qd); for (int i = 0; i < qd; i++) abuf[i] = (char *) aligned_alloc(A, maxlen);
    size_t bytes = 0, reads = 0, misses = 0, hits = 0; double t_io = 0;
    auto do_read = [&](const span & s, char * b) {
        size_t o = s.off, n = s.len;
        if (direct) { size_t o2 = o / A * A; n = (o + n - o2 + A - 1) / A * A; o = o2; }
        size_t got = 0; while (got < n) { ssize_t r = pread(fd, b + got, n - got, o + got); if (r <= 0) break; got += r; }
        if (!direct) posix_fadvise(fd, o, n, POSIX_FADV_DONTNEED); // RAM is modelled by the LRU only, not by the page cache
        return got;
    };
    std::vector<double> per_tok;
    // warm-up: the first SKIP tokens only fill the LRU (as if they had been read earlier), nothing is read or timed
    for (int t = 0; t < skip; t++) for (int l = 0; l < L; l++) for (int j = 0; j < K; j++) {
        int key = l * E + tr[((size_t) t * L + l) * K + j];
        auto it = pos.find(key);
        if (it != pos.end()) { lru.splice(lru.begin(), lru, it->second); continue; }
        lru.push_front(key); pos[key] = lru.begin();
        if (lru.size() > slots) { pos.erase(lru.back()); lru.pop_back(); }
    }
    for (int t = skip; t < skip + NT; t++) {
        double tt = 0;
        for (int l = 0; l < L; l++) {
            std::vector<span> todo;
            for (int j = 0; j < K; j++) {
                int key = l * E + tr[((size_t) t * L + l) * K + j];
                auto it = pos.find(key);
                if (it != pos.end()) { lru.splice(lru.begin(), lru, it->second); hits++; continue; }
                misses++;
                for (auto & s : parts[key]) todo.push_back(s);
                lru.push_front(key); pos[key] = lru.begin();
                if (lru.size() > slots) { pos.erase(lru.back()); lru.pop_back(); }
            }
            if (todo.empty()) continue;
            double a = now_ms();
            std::atomic<size_t> next{0}, got{0};
            auto worker = [&](int w) { size_t i; while ((i = next++) < todo.size()) got += do_read(todo[i], abuf[w]); };
            if (qd == 1) worker(0); else { std::vector<std::thread> th; for (int w = 0; w < qd; w++) th.emplace_back(worker, w); for (auto & x : th) x.join(); }
            double d = now_ms() - a; tt += d; t_io += d; bytes += got; reads += todo.size();
        }
        per_tok.push_back(tt);
    }
    printf("{\"layout\":\"%s\",\"direct\":%d,\"qd\":%d,\"cache_mb\":%.0f,\"tokens\":%d,\"expert_mb\":%.3f,\"hit\":%.4f,\"mb_per_tok\":%.2f,\"reads_per_tok\":%.1f,\"io_ms_per_tok\":%.2f,\"gb_s\":%.3f}\n",
        layout.c_str(), (int) direct, qd, cache / 1048576.0, NT, per / 1048576.0, (double) hits / (hits + misses), bytes / 1048576.0 / NT, (double) reads / NT, t_io / NT, bytes / 1e6 / t_io);
    return 0;
}
