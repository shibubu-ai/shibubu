// moe_sim: 専門家の選ばれ方の記録 (moe_trace の .topk) を使い、置き方の方針ごとに
// VRAM / RAM / SSD のどこから専門家が来たか、SSD から何バイト読んだか、1 トークンの見積もり時間を出す。
// 出力は 1 行の JSON。全部の数字は記録から決まる (乱数なし)。
//
// moe_sim --E 128 --L 48 --k 8 --vram FRAC --ram FRAC --policy lru|crf|static|static+crf
//         [--calib a.topk,b.topk] [--warm 0|1] [--prefetch none|prev|pred FILE] [--miss smart|cpu|gpu]
//         [--hw 4090] [--expert-mb 1.89] [--base-ms 1.2] test1.topk [test2.topk ...]
// test を順に「再起動をまたぐ会話」として回す。--warm 1 なら前の会話までの使われ方を持ち越す (保存して読み直す想定)。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <set>
#include <algorithm>
#include <numeric>

typedef unsigned short u16;
static int E = 128, L = 48, K = 8;

static std::vector<u16> load(const char *p) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<u16> v(n / 2); if (fread(v.data(), 2, v.size(), f) != v.size()) exit(1); fclose(f); return v;
}
static std::vector<std::string> split(const std::string &s) {
    std::vector<std::string> r; size_t a = 0; while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); if (b > a) r.push_back(s.substr(a, b - a)); a = b + 1; } return r;
}

// 1 段のキャッシュ (専門家の鍵 key = l*E+e)
struct Cache {
    int cap = 0; std::string pol; // lru | crf | static
    std::vector<char> in; std::vector<long> last; std::vector<float> crf; std::vector<long> crf_t;
    std::set<std::pair<long,int>> lru; std::set<std::pair<long,int>> cls[8]; std::vector<signed char> cl;
    int n = 0; long clock = 0; float half = 128.0f;
    void init(int c, const std::string &p) { cap = c; pol = p; int N = E * L; in.assign(N, 0); last.assign(N, -1); crf.assign(N, 0); crf_t.assign(N, 0); cl.assign(N, -1); }
    float crf_now(int key) { return crf[key] * exp2f(-(float)(clock - crf_t[key]) / half); }
    void touch_stats(int key) { crf[key] = crf_now(key) + 1.0f; crf_t[key] = clock; }
    int klass(int key) { float c = crf_now(key); int k = c >= 1 ? (int)floorf(log2f(c)) : 0; return std::min(7, std::max(0, k)); }
    bool has(int key) const { return in[key]; }
    void unlink(int key) { if (pol == "lru") lru.erase({last[key], key}); else if (pol == "crf") cls[cl[key]].erase({last[key], key}); }
    void link(int key) { if (pol == "lru") lru.insert({last[key], key}); else if (pol == "crf") { cl[key] = klass(key); cls[cl[key]].insert({last[key], key}); } }
    int victim(const std::vector<char> *protect) {
        if (pol == "lru") { for (auto &p : lru) if (!protect || !(*protect)[p.second]) return p.second; return lru.begin()->second; }
        // llama.cpp の ClassLRU: 各組の一番古いもののうち age/2^class が最大
        int best = -1; double bs = -1;
        for (int c = 0; c < 8; c++) for (auto &p : cls[c]) { if (protect && (*protect)[p.second]) continue; double s = (double)(clock - p.first) / (double)(1 << c); if (s > bs) { bs = s; best = p.second; } break; }
        if (best < 0) for (int c = 0; c < 8; c++) if (!cls[c].empty()) return cls[c].begin()->second;
        return best;
    }
    // 使った (hit なら更新)。miss なら入れるかどうか ins。戻り値: 追い出した鍵 or -1
    int use(int key, bool ins, const std::vector<char> *protect = nullptr) {
        touch_stats(key);
        if (pol == "static") return -1;
        if (in[key]) { unlink(key); last[key] = clock; link(key); return -1; }
        if (!ins || cap == 0) return -1;
        int ev = -1;
        if (n >= cap) { ev = victim(protect); unlink(ev); in[ev] = 0; n--; }
        in[key] = 1; n++; last[key] = clock; link(key); return ev;
    }
    void erase(int key) { if (pol == "static" || !in[key]) return; unlink(key); in[key] = 0; n--; }
    void fill_static(const std::vector<double> &freq) {
        std::vector<int> idx(E * L); std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return freq[a] > freq[b]; });
        for (int i = 0; i < cap && i < (int)idx.size(); i++) { in[idx[i]] = 1; n++; }
    }
    void warm_from(const std::vector<double> &freq) { // 保存した使われ方で中身を埋める
        if (pol == "static") return;
        std::vector<int> idx(E * L); std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return freq[a] > freq[b]; });
        for (int i = cap - 1; i >= 0; i--) { int key = idx[i]; if (freq[key] <= 0) continue; if (!in[key]) { if (n >= cap) continue; in[key] = 1; n++; crf[key] = std::min(64.0, freq[key]); crf_t[key] = clock; last[key] = clock - i; link(key); } }
    }
};

int main(int argc, char **argv) {
    double fv = 0.3, fr = 0.5; std::string pol = "crf", rpol = "lru", calib, miss = "smart", pf = "none", pfile; int warm = 0, restart_mid = 0; double agent_ws = 0;
    double expert_mb = 1.89, base_ms = 4.5;      // Qwen3-Next-80B-A3B Q4 の 1 専門家、専門家以外の 1 トークンの GPU 時間 (全部 VRAM のとき約 190 tok/s になるよう、4090 の Qwen3-30B-A3B の公開値に合わせた)
    double pcie = 24.0, ssd = 6.5, cpu_bw = 55.0, gpu_bw = 800.0, ssd_lat_us = 60; // GB/s (見積もり)
    std::vector<std::string> tests;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i]; auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--E") E = atoi(argv[++i]); else if (a == "--L") L = atoi(argv[++i]); else if (a == "--k") K = atoi(argv[++i]);
        else if (a == "--vram") fv = atof(argv[++i]); else if (a == "--ram") fr = atof(argv[++i]);
        else if (a == "--policy") pol = nx(); else if (a == "--ram-policy") rpol = nx(); else if (a == "--calib") calib = nx();
        else if (a == "--warm") warm = atoi(argv[++i]); else if (a == "--miss") miss = nx(); else if (a == "--restart-mid") restart_mid = atoi(argv[++i]); else if (a == "--agent-ws") agent_ws = atof(argv[++i]);
        else if (a == "--prefetch") { pf = nx(); if (pf == "pred") pfile = nx(); }
        else if (a == "--expert-mb") expert_mb = atof(argv[++i]); else if (a == "--base-ms") base_ms = atof(argv[++i]);
        else if (a == "--ssd") ssd = atof(argv[++i]); else if (a == "--pcie") pcie = atof(argv[++i]); else if (a == "--cpu-bw") cpu_bw = atof(argv[++i]);
        else tests.push_back(a);
    }
    const int N = E * L;
    std::vector<double> freq(N, 0);
    for (auto &c : split(calib)) { auto v = load(c.c_str()); for (size_t i = 0; i < v.size(); i++) { int l = (i / K) % L; freq[l * E + v[i]] += 1; } }
    Cache V, R; std::string vp = pol, extra;
    if (pol == "static+crf") vp = "crf";
    V.init((int)(fv * N), pol == "static" ? "static" : vp);
    R.init((int)(fr * N), rpol);
    if (pol == "static") V.fill_static(freq);
    if (pol == "static+crf") V.warm_from(freq);   // 起動時だけ表から埋め、あとは CRF で動かす
    if (rpol == "static") R.fill_static(freq);
    // 予測ファイル: [T][L][K] 、層 l+1 の予測を層 l の時点で使う (pred[t][l] = 層 l の予測)
    std::vector<u16> pred;
    const double eb = expert_mb * 1e6;
    const double t_gpu_e = eb / (gpu_bw * 1e9) * 1e3, t_cpu_e = eb / (cpu_bw * 1e9) * 1e3, t_up = eb / (pcie * 1e9) * 1e3, t_ssd = eb / (ssd * 1e9) * 1e3 + ssd_lat_us / 1e3; // ms
    printf("{\"policy\":\"%s\",\"ram_policy\":\"%s\",\"vram\":%.3f,\"ram\":%.3f,\"warm\":%d,\"prefetch\":\"%s\",\"miss\":\"%s\",\"sessions\":[", pol.c_str(), rpol.c_str(), fv, fr, warm, pf.c_str(), miss.c_str());
    std::vector<double> carry(N, 0); // 前の会話までの使われ方 (再起動をまたいで残す想定)
    long predoff = 0;
    for (size_t si = 0; si < tests.size(); si++) {
        auto v = load(tests[si].c_str()); long T = v.size() / (L * K);
        if (pf == "pred") { std::string q = tests[si]; q = q.substr(0, q.size() - 5) + pfile; pred = load(q.c_str()); }
        // エージェントの切り替え (任意): <name>.switch に「トークン位置 エージェント番号」の行
        std::vector<std::pair<long,int>> sw; { std::string q = tests[si]; q = q.substr(0, q.size() - 5) + ".switch"; FILE *f = fopen(q.c_str(), "r"); if (f) { long a; int b; while (fscanf(f, "%ld %d", &a, &b) == 2) sw.push_back({a, b}); fclose(f); } }
        size_t swi = 0; int agent = -1; long restart_at = (restart_mid && !sw.empty()) ? T / 2 : -1;
        if (si > 0) { // 再起動: キャッシュは空、warm なら保存した使われ方から埋める
            Cache V2, R2; V2.init(V.cap, V.pol); R2.init(R.cap, R.pol);
            if (V.pol == "static") V2.fill_static(freq);
            if (R.pol == "static") R2.fill_static(freq);
            if (warm) { std::vector<double> f(N); for (int i = 0; i < N; i++) f[i] = carry[i] + (pol=="static+crf"? freq[i]:0); V2.warm_from(f);
                        std::vector<double> f2 = f; for (int i = 0; i < N; i++) if (V2.in[i]) f2[i] = 0; R2.warm_from(f2); }
            else if (pol == "static+crf") V2.warm_from(freq);
            V = V2; R = R2;
        }
        long hv = 0, hr = 0, hs = 0, pf_issued = 0, pf_useful = 0; double ms = 0, ssd_bytes = 0, ms_first = 0; long first = std::min<long>(T, 256);
        std::vector<char> want(N, 0), prot(N, 0);
        std::vector<int> prefetched; std::vector<std::vector<double>> ag; long ws_loaded = 0;
        for (long t = 0; t < T; t++) {
            double tok_ms = base_ms;
            if (t == restart_at) { // 途中で再起動 (エージェントの作業セットは保存してある想定なので残す)
                Cache V2, R2; V2.init(V.cap, V.pol); R2.init(R.cap, R.pol);
                if (V.pol == "static") V2.fill_static(freq);
                if (warm) { V2.warm_from(carry); std::vector<double> f2 = carry; for (int i = 0; i < N; i++) if (V2.in[i]) f2[i] = 0; R2.warm_from(f2); }
                V = V2; R = R2;
            }
            if (swi < sw.size() && sw[swi].first == t) {
                agent = sw[swi].second; swi++;
                if ((int)ag.size() <= agent) ag.resize(agent + 1, std::vector<double>(N, 0));
                if (agent_ws > 0) { // 切り替えのとき、そのエージェントが前に使った専門家を VRAM へ (KV の復元と重ねる)
                    std::vector<int> idx(N); std::iota(idx.begin(), idx.end(), 0);
                    auto &h = ag[agent]; std::partial_sort(idx.begin(), idx.begin() + std::min(N, V.cap), idx.end(), [&](int a, int b) { return h[a] > h[b]; });
                    double budget = agent_ws;
                    for (int i = 0; i < V.cap && i < N; i++) { int key = idx[i]; if (h[key] <= 0) break; if (V.has(key)) continue;
                        double cost = R.has(key) ? t_up : t_ssd; if (budget < cost) break; budget -= cost; ws_loaded++;
                        if (!R.has(key)) { ssd_bytes += eb; } int ev = V.use(key, true); if (ev >= 0) R.use(ev, true); R.erase(key); }
                }
            }
            prefetched.clear();
            for (int l = 0; l < L; l++) {
                V.clock = R.clock = t;
                const u16 *sel = &v[(t * L + l) * K];
                double cpu = 0, dma = 0, ssdt = 0, gpu = 0;
                for (int j = 0; j < K; j++) prot[l * E + sel[j]] = 1;
                for (int j = 0; j < K; j++) {
                    int key = l * E + sel[j]; carry[key] += 1; if (agent >= 0) ag[agent][key] += 1;
                    if (V.has(key)) { hv++; gpu += t_gpu_e; V.use(key, false); R.touch_stats(key); continue; }
                    bool inR = R.has(key);
                    if (inR) { hr++; R.use(key, false); }
                    else { hs++; ssd_bytes += eb; ssdt += t_ssd; R.use(key, true); }
                    // RAM にある (か SSD から RAM に来た) 専門家をどう計算するか
                    bool to_gpu;
                    if (miss == "cpu") to_gpu = false; else if (miss == "gpu") to_gpu = true;
                    else to_gpu = (t_up + t_gpu_e) < t_cpu_e; // smart: 1 トークンなら CPU が速いことが多い
                    if (miss == "smart" && !inR) to_gpu = true; // SSD から来た分は GPU へ直接 (B と同じ)
                    if (to_gpu) { if (inR) dma += t_up; gpu += t_gpu_e; int ev = V.use(key, true, &prot); if (ev >= 0) R.use(ev, true); if (V.has(key)) R.erase(key); }
                    else { cpu += t_cpu_e; int ev = V.use(key, V.pol != "static" && miss != "cpu", &prot); if (ev >= 0) R.use(ev, true); if (V.has(key)) R.erase(key); if (V.pol != "static" && miss != "cpu") dma += t_up; }
                }
                for (int j = 0; j < K; j++) prot[l * E + sel[j]] = 0;
                double lt = gpu + std::max(cpu, std::max(dma, ssdt));
                // 先読み: 層 l の計算中に、層 l+1 の予測した専門家を VRAM に入れる (空いた DMA の時間の分だけ)
                if (pf != "none" && l + 1 < L) {
                    const u16 *ps = pf == "prev" ? (t > 0 ? &v[((t - 1) * L + l + 1) * K] : nullptr) : &pred[(t * L + l + 1) * K];
                    if (ps) {
                        double budget = std::max(0.0, lt + base_ms / L - dma);
                        for (int j = 0; j < K; j++) {
                            int key = (l + 1) * E + ps[j]; if (V.has(key)) continue;
                            double cost = R.has(key) ? t_up : t_ssd; if (budget < cost) break; budget -= cost; pf_issued++;
                            if (!R.has(key)) { ssd_bytes += eb; R.use(key, true); }
                            { int ev = V.use(key, true, &prot); if (ev >= 0) R.use(ev, true); R.erase(key); } prefetched.push_back(key);
                        }
                        const u16 *nx = t * L + l + 1 < T * L ? &v[(t * L + l + 1) * K] : nullptr;
                        if (nx) for (int key : prefetched) for (int j = 0; j < K; j++) if (key == (l + 1) * E + nx[j]) pf_useful++;
                        prefetched.clear();
                    }
                }
                tok_ms += lt;
            }
            ms += tok_ms; if (t < first) ms_first += tok_ms;
        }
        predoff += T;
        double tot = (double)(hv + hr + hs);
        printf("%s{\"tokens\":%ld,\"vram_hit\":%.4f,\"ram_hit\":%.4f,\"ssd\":%.4f,\"ssd_mb_per_tok\":%.2f,\"tok_s\":%.2f,\"tok_s_first256\":%.2f,\"pf_issued\":%ld,\"pf_useful\":%ld,\"ws_loaded\":%ld}",
               si ? "," : "", T, hv / tot, hr / tot, hs / tot, ssd_bytes / 1e6 / T, T / (ms / 1e3), first / (ms_first / 1e3), pf_issued, pf_useful, ws_loaded);
    }
    printf("]}\n");
}
