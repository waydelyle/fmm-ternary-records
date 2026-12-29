// Portable C++20 Bitboard Ternary Flip-Graph + Plus-Transition Engine
// Features:
// - O(1) active multi-bucket sampling (avoids wasted scans on singleton buckets)
// - Reduction-greedy lookahead across all 4 flip orientations of a matched pair
// - Support for direct-sum seeding (with symmetry twists), single seeds, and slice projections
// - Exact algebraic verification over Z before accepting any new best scheme

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int MAXW = 4; // up to 256 entries per face

struct TVec {
    uint64_t p[MAXW];
    uint64_t n[MAXW];

    inline void zero() {
        for (int k = 0; k < MAXW; ++k) { p[k] = 0; n[k] = 0; }
    }
    inline bool is_zero(int nw) const {
        uint64_t acc = 0;
        for (int k = 0; k < nw; ++k) acc |= (p[k] | n[k]);
        return acc == 0;
    }
    inline int popcount(int nw) const {
        int c = 0;
        for (int k = 0; k < nw; ++k) c += __builtin_popcountll(p[k] | n[k]);
        return c;
    }
    inline void negate(int nw) {
        for (int k = 0; k < nw; ++k) std::swap(p[k], n[k]);
    }
    inline bool eq(const TVec& o, int nw) const {
        for (int k = 0; k < nw; ++k) if (p[k] != o.p[k] || n[k] != o.n[k]) return false;
        return true;
    }
    inline bool eq_neg(const TVec& o, int nw) const {
        for (int k = 0; k < nw; ++k) if (p[k] != o.n[k] || n[k] != o.p[k]) return false;
        return true;
    }
    inline int match_sign(const TVec& o, int nw) const {
        if (eq(o, nw)) return 1;
        if (eq_neg(o, nw)) return -1;
        return 0;
    }
    inline int canon_sign(int nw) const {
        for (int k = 0; k < nw; ++k) {
            uint64_t nz = p[k] | n[k];
            if (nz) {
                uint64_t lsb = nz & (~nz + 1ULL);
                return (p[k] & lsb) ? 1 : -1;
            }
        }
        return 1;
    }
    inline uint64_t canon_hash(int nw) const {
        int s = canon_sign(nw);
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        auto mix = [](uint64_t x) -> uint64_t {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            return x;
        };
        if (s >= 0) {
            for (int k = 0; k < nw; ++k) {
                h ^= mix(p[k] + 0x517cc1b727220a95ULL * (k + 1));
                h = (h << 13) | (h >> 51);
                h ^= mix(n[k] + 0x94d049bb133111ebULL * (k + 1));
            }
        } else {
            for (int k = 0; k < nw; ++k) {
                h ^= mix(n[k] + 0x517cc1b727220a95ULL * (k + 1));
                h = (h << 13) | (h >> 51);
                h ^= mix(p[k] + 0x94d049bb133111ebULL * (k + 1));
            }
        }
        return h;
    }
};

inline bool tvec_add(const TVec& a, const TVec& b, int sign, int nw, TVec& out) {
    if (sign > 0) {
        for (int k = 0; k < nw; ++k)
            if ((a.p[k] & b.p[k]) | (a.n[k] & b.n[k])) return false;
        for (int k = 0; k < nw; ++k) {
            uint64_t c = (a.p[k] & b.n[k]) | (a.n[k] & b.p[k]);
            out.p[k] = (a.p[k] | b.p[k]) ^ c;
            out.n[k] = (a.n[k] | b.n[k]) ^ c;
        }
        return true;
    } else {
        for (int k = 0; k < nw; ++k)
            if ((a.p[k] & b.n[k]) | (a.n[k] & b.p[k])) return false;
        for (int k = 0; k < nw; ++k) {
            uint64_t c = (a.p[k] & b.p[k]) | (a.n[k] & b.n[k]);
            out.p[k] = (a.p[k] | b.n[k]) ^ c;
            out.n[k] = (a.n[k] | b.p[k]) ^ c;
        }
        return true;
    }
}

struct Scheme {
    int n = 0, m = 0, p = 0;
    int len[3] = {0, 0, 0};
    int nw[3] = {0, 0, 0};
    int rank = 0;
    std::vector<TVec> f[3];

    void init_dims(int nn, int mm, int pp) {
        n = nn; m = mm; p = pp;
        len[0] = n * m; len[1] = m * p; len[2] = p * n;
        for (int a = 0; a < 3; ++a) {
            nw[a] = (len[a] + 63) / 64;
            if (nw[a] > MAXW) { std::cerr << "Face dim > 256!\n"; std::exit(1); }
        }
        rank = 0;
        for (int a = 0; a < 3; ++a) f[a].clear();
    }

    int total_nnz() const {
        int tot = 0;
        for (int r = 0; r < rank; ++r)
            for (int a = 0; a < 3; ++a)
                tot += f[a][r].popcount(nw[a]);
        return tot;
    }

    void remove_term(int idx) {
        int last = rank - 1;
        if (idx != last) {
            for (int a = 0; a < 3; ++a) f[a][idx] = f[a][last];
        }
        for (int a = 0; a < 3; ++a) f[a].pop_back();
        rank--;
    }

    int verify_exact() const {
        int nm = len[0], mp = len[1], pn = len[2];
        std::vector<int32_t> T((size_t)nm * mp * pn, 0);
        std::vector<std::pair<int, int>> nz[3];
        for (int r = 0; r < rank; ++r) {
            for (int a = 0; a < 3; ++a) {
                nz[a].clear();
                for (int idx = 0; idx < len[a]; ++idx) {
                    int w = idx >> 6, b = idx & 63;
                    if ((f[a][r].p[w] >> b) & 1ULL) nz[a].push_back({idx, 1});
                    else if ((f[a][r].n[w] >> b) & 1ULL) nz[a].push_back({idx, -1});
                }
            }
            for (auto [ia, va] : nz[0]) {
                size_t base_a = (size_t)ia * mp * pn;
                for (auto [ib, vb] : nz[1]) {
                    int ab = va * vb;
                    size_t base_ab = base_a + (size_t)ib * pn;
                    for (auto [ic, vc] : nz[2]) T[base_ab + ic] += ab * vc;
                }
            }
        }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j) {
                int a = i * m + j;
                for (int k = 0; k < p; ++k) {
                    int b = j * p + k;
                    int c = k * n + i;
                    T[((size_t)a * mp + b) * pn + c] -= 1;
                }
            }
        int errs = 0;
        for (int32_t v : T) if (v != 0) errs++;
        return errs;
    }

    int reduce_all() {
        int dropped = 0;
        bool changed = true;
        while (changed) {
            changed = false;
            for (int r = rank - 1; r >= 0; --r) {
                if (f[0][r].is_zero(nw[0]) || f[1][r].is_zero(nw[1]) || f[2][r].is_zero(nw[2])) {
                    remove_term(r);
                    dropped++;
                    changed = true;
                }
            }
            std::vector<uint64_t> h[3];
            for (int a = 0; a < 3; ++a) {
                h[a].resize(rank);
                for (int r = 0; r < rank; ++r) h[a][r] = f[a][r].canon_hash(nw[a]);
            }
            for (int free_ax = 0; free_ax < 3 && !changed; ++free_ax) {
                int ax1 = (free_ax + 1) % 3;
                int ax2 = (free_ax + 2) % 3;
                std::unordered_map<uint64_t, std::vector<int>> buckets;
                buckets.reserve(rank * 2);
                for (int r = 0; r < rank; ++r) {
                    uint64_t key = h[ax1][r] ^ (h[ax2][r] * 0x9e3779b97f4a7c15ULL);
                    buckets[key].push_back(r);
                }
                for (auto& [k, vec] : buckets) {
                    if (vec.size() < 2) continue;
                    for (size_t ii = 0; ii < vec.size() && !changed; ++ii) {
                        int i = vec[ii];
                        for (size_t jj = ii + 1; jj < vec.size() && !changed; ++jj) {
                            int j = vec[jj];
                            int s1 = f[ax1][i].match_sign(f[ax1][j], nw[ax1]);
                            if (!s1) continue;
                            int s2 = f[ax2][i].match_sign(f[ax2][j], nw[ax2]);
                            if (!s2) continue;
                            TVec sum;
                            if (tvec_add(f[free_ax][i], f[free_ax][j], s1 * s2, nw[free_ax], sum)) {
                                f[free_ax][i] = sum;
                                remove_term(j);
                                dropped++;
                                if (sum.is_zero(nw[free_ax])) {
                                    remove_term(i);
                                    dropped++;
                                }
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        return dropped;
    }

    bool load_json(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto find_key = [&](const std::string& key) -> size_t {
            return text.find("\"" + key + "\"");
        };
        auto parse_ints = [&](size_t pos, int count, std::vector<int>& out) -> size_t {
            out.clear(); out.reserve(count);
            size_t i = pos;
            while (i < text.size() && (int)out.size() < count) {
                char c = text[i];
                if (c == '-' || (c >= '0' && c <= '9')) {
                    int sign = 1;
                    if (c == '-') { sign = -1; ++i; }
                    int val = 0;
                    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
                        val = val * 10 + (text[i] - '0');
                        ++i;
                    }
                    out.push_back(sign * val);
                } else ++i;
            }
            return i;
        };
        std::vector<int> dims, rv;
        size_t pd = find_key("dimension");
        if (pd == std::string::npos) return false;
        parse_ints(pd + 11, 3, dims);
        size_t pr = find_key("rank");
        if (pr == std::string::npos) return false;
        parse_ints(pr + 6, 1, rv);
        init_dims(dims[0], dims[1], dims[2]);
        rank = rv[0];
        const char* keys[3] = {"u", "v", "w"};
        for (int a = 0; a < 3; ++a) {
            size_t pk = find_key(keys[a]);
            if (pk == std::string::npos) return false;
            std::vector<int> vals;
            parse_ints(pk + 3, rank * len[a], vals);
            if ((int)vals.size() != rank * len[a]) return false;
            f[a].resize(rank);
            for (int r = 0; r < rank; ++r) {
                f[a][r].zero();
                for (int idx = 0; idx < len[a]; ++idx) {
                    int val = vals[r * len[a] + idx];
                    if (val == 1) f[a][r].p[idx >> 6] |= (1ULL << (idx & 63));
                    else if (val == -1) f[a][r].n[idx >> 6] |= (1ULL << (idx & 63));
                    else if (val != 0) return false;
                }
            }
        }
        return true;
    }

    void save_json(const std::string& path) const {
        std::ofstream ofs(path);
        ofs << "{\n";
        ofs << "  \"dimension\": [" << n << ", " << m << ", " << p << "],\n";
        ofs << "  \"rank\": " << rank << ",\n";
        ofs << "  \"nnz\": " << total_nnz() << ",\n";
        const char* keys[3] = {"u", "v", "w"};
        for (int a = 0; a < 3; ++a) {
            ofs << "  \"" << keys[a] << "\": [\n";
            for (int r = 0; r < rank; ++r) {
                ofs << "    [";
                for (int idx = 0; idx < len[a]; ++idx) {
                    int w = idx >> 6, b = idx & 63;
                    int val = ((f[a][r].p[w] >> b) & 1ULL) ? 1 : (((f[a][r].n[w] >> b) & 1ULL) ? -1 : 0);
                    ofs << val << (idx + 1 < len[a] ? "," : "");
                }
                ofs << "]" << (r + 1 < rank ? "," : "") << "\n";
            }
            ofs << "  ]" << (a < 2 ? "," : "") << "\n";
        }
        ofs << "}\n";
    }
};

struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }
    inline uint64_t next() {
        uint64_t res = ((s[0] + s[3]) << 23 | (s[0] + s[3]) >> 41) + s[0];
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t;
        s[3] = (s[3] << 45) | (s[3] >> 19);
        return res;
    }
    inline uint32_t bound(uint32_t n) { return (uint32_t)((__uint128_t)next() * n >> 64); }
};

struct FlipWalker {
    Scheme S;
    std::vector<uint64_t> h[3];

    struct BucketMap {
        static constexpr int NSLOTS = 2048;
        static constexpr int MASK = NSLOTS - 1;
        std::vector<int> slots[NSLOTS];
        std::vector<int> active;
        int pos_in_active[NSLOTS];

        void clear() {
            for (int i = 0; i < NSLOTS; ++i) {
                slots[i].clear();
                pos_in_active[i] = -1;
            }
            active.clear();
        }
        inline void add(uint64_t hash, int r) {
            int s = (int)(hash & MASK);
            slots[s].push_back(r);
            if (slots[s].size() == 2 && pos_in_active[s] < 0) {
                pos_in_active[s] = (int)active.size();
                active.push_back(s);
            }
        }
        inline void remove(uint64_t hash, int r) {
            int s = (int)(hash & MASK);
            auto& v = slots[s];
            for (size_t i = 0; i < v.size(); ++i) {
                if (v[i] == r) {
                    v[i] = v.back();
                    v.pop_back();
                    break;
                }
            }
            if (v.size() < 2 && pos_in_active[s] >= 0) {
                int p = pos_in_active[s];
                int last_s = active.back();
                active[p] = last_s;
                pos_in_active[last_s] = p;
                active.pop_back();
                pos_in_active[s] = -1;
            }
        }
    };

    BucketMap bm[3];
    int last_a = -1, last_i = -1, last_j = -1, last_o = -1;

    void rebuild_index() {
        for (int a = 0; a < 3; ++a) {
            bm[a].clear();
            h[a].resize(S.rank);
            for (int r = 0; r < S.rank; ++r) {
                h[a][r] = S.f[a][r].canon_hash(S.nw[a]);
                bm[a].add(h[a][r], r);
            }
        }
        last_a = -1;
    }

    inline void update_term_axis(int r, int a, const TVec& new_v) {
        bm[a].remove(h[a][r], r);
        S.f[a][r] = new_v;
        h[a][r] = S.f[a][r].canon_hash(S.nw[a]);
        bm[a].add(h[a][r], r);
    }

    inline bool would_reduce(int r, int ax, const TVec& nv) const {
        if (nv.is_zero(S.nw[ax])) return true;
        uint64_t nh = nv.canon_hash(S.nw[ax]);
        const auto& slot = bm[ax].slots[nh & BucketMap::MASK];
        if (slot.empty()) return false;
        int b = (ax + 1) % 3, c = (ax + 2) % 3;
        for (int j : slot) {
            if (j == r) continue;
            if (h[ax][j] != nh) continue;
            if (h[b][j] == h[b][r] || h[c][j] == h[c][r]) {
                int sa = nv.match_sign(S.f[ax][j], S.nw[ax]);
                if (!sa) continue;
                if (h[b][j] == h[b][r]) {
                    int sb = S.f[b][r].match_sign(S.f[b][j], S.nw[b]);
                    if (sb) {
                        TVec tmp;
                        if (tvec_add(S.f[c][r], S.f[c][j], sa * sb, S.nw[c], tmp)) return true;
                    }
                }
                if (h[c][j] == h[c][r]) {
                    int sc = S.f[c][r].match_sign(S.f[c][j], S.nw[c]);
                    if (sc) {
                        TVec tmp;
                        if (tvec_add(S.f[b][r], S.f[b][j], sa * sc, S.nw[b], tmp)) return true;
                    }
                }
            }
        }
        return false;
    }

    bool check_and_reduce_term(int r) {
        if (S.f[0][r].is_zero(S.nw[0]) || S.f[1][r].is_zero(S.nw[1]) || S.f[2][r].is_zero(S.nw[2])) {
            S.reduce_all();
            rebuild_index();
            return true;
        }
        for (int a = 0; a < 3; ++a) {
            const auto& slot = bm[a].slots[h[a][r] & BucketMap::MASK];
            if (slot.size() < 2) continue;
            int b = (a + 1) % 3, c = (a + 2) % 3;
            for (int j : slot) {
                if (j == r) continue;
                if (h[b][j] == h[b][r]) {
                    int sa = S.f[a][r].match_sign(S.f[a][j], S.nw[a]);
                    if (sa) {
                        int sb = S.f[b][r].match_sign(S.f[b][j], S.nw[b]);
                        if (sb) {
                            TVec sum;
                            if (tvec_add(S.f[c][r], S.f[c][j], sa * sb, S.nw[c], sum)) {
                                S.f[c][r] = sum;
                                S.remove_term(j);
                                S.reduce_all();
                                rebuild_index();
                                return true;
                            }
                        }
                    }
                }
                if (h[c][j] == h[c][r]) {
                    int sa = S.f[a][r].match_sign(S.f[a][j], S.nw[a]);
                    if (sa) {
                        int sc = S.f[c][r].match_sign(S.f[c][j], S.nw[c]);
                        if (sc) {
                            TVec sum;
                            if (tvec_add(S.f[b][r], S.f[b][j], sa * sc, S.nw[b], sum)) {
                                S.f[b][r] = sum;
                                S.remove_term(j);
                                S.reduce_all();
                                rebuild_index();
                                return true;
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    int step_flip(Rng& rng, int mode, int max_nnz_vec) {
        int avail[3], nav = 0;
        for (int a = 0; a < 3; ++a) if (!bm[a].active.empty()) avail[nav++] = a;
        if (nav == 0) return 0;

        for (int tries = 0; tries < 32; ++tries) {
            int a = avail[rng.bound(nav)];
            int bidx = rng.bound((uint32_t)bm[a].active.size());
            int slot_id = bm[a].active[bidx];
            const auto& slot = bm[a].slots[slot_id];
            int sz = (int)slot.size();
            if (sz < 2) continue;

            int i_idx = rng.bound(sz);
            int j_idx = rng.bound(sz - 1);
            if (j_idx >= i_idx) j_idx++;
            int i = slot[i_idx], j = slot[j_idx];
            if (h[a][i] != h[a][j]) continue;
            int s = S.f[a][i].match_sign(S.f[a][j], S.nw[a]);
            if (!s) continue;

            int b0 = (a + 1) % 3, c0 = (a + 2) % 3;
            int ord = rng.next() & 3;
            int best_found = -1;
            TVec best_nb, best_nc;
            int best_b = b0, best_c = c0;

            for (int opt = 0; opt < 4; ++opt) {
                int o = (opt + ord) & 3;
                int b = (o & 1) ? c0 : b0;
                int c = (o & 1) ? b0 : c0;
                int sigma = (o & 2) ? 1 : -1;

                TVec nb, nc;
                if (!tvec_add(S.f[b][i], S.f[b][j], sigma * s, S.nw[b], nb)) continue;
                if (!tvec_add(S.f[c][j], S.f[c][i], -sigma, S.nw[c], nc)) continue;

                if (would_reduce(i, b, nb) || would_reduce(j, c, nc)) {
                    update_term_axis(i, b, nb);
                    update_term_axis(j, c, nc);
                    int old_rank = S.rank;
                    if (check_and_reduce_term(i)) return 2;
                    if (j < S.rank && check_and_reduce_term(j)) return 2;
                    return (S.rank < old_rank) ? 2 : 1;
                }

                if (best_found < 0) {
                    int old_w = S.f[b][i].popcount(S.nw[b]) + S.f[c][j].popcount(S.nw[c]);
                    int new_w = nb.popcount(S.nw[b]) + nc.popcount(S.nw[c]);
                    if (max_nnz_vec > 0 && (nb.popcount(S.nw[b]) > max_nnz_vec || nc.popcount(S.nw[c]) > max_nnz_vec)) {
                        if (new_w > old_w) continue;
                    }
                    if (mode == 1 && new_w > old_w + 2 && (rng.next() & 3) != 0) continue;
                    best_found = o;
                    best_nb = nb;
                    best_nc = nc;
                    best_b = b;
                    best_c = c;
                    if (mode == 0) break;
                }
            }

            if (best_found >= 0) {
                int mi = std::min(i, j), mj = std::max(i, j);
                if (a == last_a && mi == last_i && mj == last_j && best_found == (last_o ^ 2) && tries < 16) continue;
                update_term_axis(i, best_b, best_nb);
                update_term_axis(j, best_c, best_nc);
                last_a = a; last_i = mi; last_j = mj; last_o = best_found;
                int old_rank = S.rank;
                if (check_and_reduce_term(i)) return 2;
                if (j < S.rank && check_and_reduce_term(j)) return 2;
                return (S.rank < old_rank) ? 2 : 1;
            }
        }
        return 0;
    }

    bool step_plus(Rng& rng) {
        int R = S.rank;
        if (R < 2) return false;
        for (int tries = 0; tries < 256; ++tries) {
            int i = rng.bound(R);
            int j = rng.bound(R - 1);
            if (j >= i) j++;
            int perm[3] = {0, 1, 2};
            int p0 = rng.bound(3);
            std::swap(perm[0], perm[p0]);
            if (rng.next() & 1) std::swap(perm[1], perm[2]);
            int au = perm[0], av = perm[1], aw = perm[2];
            int s1 = (rng.next() & 1) ? 1 : -1;
            int s2 = (rng.next() & 1) ? 1 : -1;

            TVec nu, nv, nw_vec;
            if (!tvec_add(S.f[au][i], S.f[au][j], s1, S.nw[au], nu)) continue;
            if (!tvec_add(S.f[av][j], S.f[av][i], -s1 * s2, S.nw[av], nv)) continue;
            if (!tvec_add(S.f[aw][j], S.f[aw][i], -s2, S.nw[aw], nw_vec)) continue;
            if (nu.is_zero(S.nw[au]) || nv.is_zero(S.nw[av]) || nw_vec.is_zero(S.nw[aw])) continue;

            TVec u2 = S.f[au][j], w1_s = S.f[aw][i];
            if (s2 < 0) w1_s.negate(S.nw[aw]);
            S.f[au][i] = nu;
            S.f[aw][j] = nw_vec;
            S.f[au].push_back(u2);
            S.f[av].push_back(nv);
            S.f[aw].push_back(w1_s);
            S.rank++;
            S.reduce_all();
            rebuild_index();
            return true;
        }
        return false;
    }

    bool step_split(Rng& rng) {
        int R = S.rank;
        for (int tries = 0; tries < 64; ++tries) {
            int r = rng.bound(R);
            int a = rng.bound(3);
            if (S.f[a][r].popcount(S.nw[a]) < 2) continue;
            TVec v1, v2;
            v1.zero(); v2.zero();
            int c1 = 0, c2 = 0;
            for (int idx = 0; idx < S.len[a]; ++idx) {
                int w = idx >> 6, b = idx & 63;
                uint64_t bit = 1ULL << b;
                bool isp = (S.f[a][r].p[w] & bit) != 0;
                bool isn = (S.f[a][r].n[w] & bit) != 0;
                if (isp || isn) {
                    if (rng.next() & 1) { if (isp) v1.p[w] |= bit; else v1.n[w] |= bit; c1++; }
                    else { if (isp) v2.p[w] |= bit; else v2.n[w] |= bit; c2++; }
                }
            }
            if (c1 == 0 || c2 == 0) continue;
            S.f[a][r] = v1;
            for (int ax = 0; ax < 3; ++ax) S.f[ax].push_back(ax == a ? v2 : S.f[ax][r]);
            S.rank++;
            rebuild_index();
            return true;
        }
        return false;
    }
};

Scheme permute_scheme(const Scheme& S, int target_n, int target_m, int target_p) {
    auto get_bit = [](const TVec& tv, int idx) -> int {
        int w = idx >> 6, b = idx & 63;
        if ((tv.p[w] >> b) & 1ULL) return 1;
        if ((tv.n[w] >> b) & 1ULL) return -1;
        return 0;
    };
    auto set_bit = [](TVec& tv, int idx, int val) {
        if (val == 1) tv.p[idx >> 6] |= (1ULL << (idx & 63));
        else if (val == -1) tv.n[idx >> 6] |= (1ULL << (idx & 63));
    };
    auto cyclic = [&](const Scheme& X) -> Scheme {
        Scheme Y; Y.init_dims(X.m, X.p, X.n); Y.rank = X.rank;
        Y.f[0] = X.f[1]; Y.f[1] = X.f[2]; Y.f[2] = X.f[0];
        return Y;
    };
    auto transpose = [&](const Scheme& X) -> Scheme {
        Scheme Y; Y.init_dims(X.p, X.m, X.n); Y.rank = X.rank;
        for (int a = 0; a < 3; ++a) Y.f[a].resize(X.rank);
        for (int r = 0; r < X.rank; ++r) {
            for (int a = 0; a < 3; ++a) Y.f[a][r].zero();
            for (int j = 0; j < X.m; ++j)
                for (int k = 0; k < X.p; ++k) {
                    int val = get_bit(X.f[1][r], j * X.p + k);
                    if (val) set_bit(Y.f[0][r], k * X.m + j, val);
                }
            for (int i = 0; i < X.n; ++i)
                for (int j = 0; j < X.m; ++j) {
                    int val = get_bit(X.f[0][r], i * X.m + j);
                    if (val) set_bit(Y.f[1][r], j * X.n + i, val);
                }
            for (int k = 0; k < X.p; ++k)
                for (int i = 0; i < X.n; ++i) {
                    int val = get_bit(X.f[2][r], k * X.n + i);
                    if (val) set_bit(Y.f[2][r], i * X.p + k, val);
                }
        }
        return Y;
    };
    Scheme cur = S;
    for (int t = 0; t < 2; ++t) {
        for (int c = 0; c < 3; ++c) {
            if (cur.n == target_n && cur.m == target_m && cur.p == target_p) return cur;
            cur = cyclic(cur);
        }
        cur = transpose(cur);
    }
    std::cerr << "Cannot permute (" << S.n << "," << S.m << "," << S.p << ") -> ("
              << target_n << "," << target_m << "," << target_p << ")\n";
    std::exit(1);
}

Scheme direct_sum_schemes(const Scheme& S1, const Scheme& S2, int sum_ax, Rng& rng, bool randomize_s2) {
    int n = (sum_ax == 0) ? (S1.n + S2.n) : S1.n;
    int m = (sum_ax == 1) ? (S1.m + S2.m) : S1.m;
    int p = (sum_ax == 2) ? (S1.p + S2.p) : S1.p;
    Scheme out;
    out.init_dims(n, m, p);
    out.rank = S1.rank + S2.rank;
    for (int a = 0; a < 3; ++a) out.f[a].resize(out.rank);

    std::vector<int> pi(S2.n), pj(S2.m), pk(S2.p);
    std::vector<int> si(S2.n, 1), sj(S2.m, 1), sk(S2.p, 1);
    for (int i = 0; i < S2.n; ++i) pi[i] = i;
    for (int j = 0; j < S2.m; ++j) pj[j] = j;
    for (int k = 0; k < S2.p; ++k) pk[k] = k;
    if (randomize_s2) {
        auto shuf = [&](std::vector<int>& v) {
            for (int i = (int)v.size() - 1; i > 0; --i) std::swap(v[i], v[rng.bound(i + 1)]);
        };
        if (sum_ax != 0) shuf(pi);
        if (sum_ax != 1) shuf(pj);
        if (sum_ax != 2) shuf(pk);
        for (int& x : si) if (rng.next() & 1) x = -1;
        for (int& x : sj) if (rng.next() & 1) x = -1;
        for (int& x : sk) if (rng.next() & 1) x = -1;
    }

    auto set_bit = [](TVec& tv, int idx, int val) {
        if (val == 1) tv.p[idx >> 6] |= (1ULL << (idx & 63));
        else if (val == -1) tv.n[idx >> 6] |= (1ULL << (idx & 63));
    };
    auto get_bit = [](const TVec& tv, int idx) -> int {
        int w = idx >> 6, b = idx & 63;
        if ((tv.p[w] >> b) & 1ULL) return 1;
        if ((tv.n[w] >> b) & 1ULL) return -1;
        return 0;
    };

    for (int r = 0; r < S1.rank; ++r) {
        for (int a = 0; a < 3; ++a) out.f[a][r].zero();
        for (int i = 0; i < S1.n; ++i)
            for (int j = 0; j < S1.m; ++j) {
                int v = get_bit(S1.f[0][r], i * S1.m + j);
                if (v) set_bit(out.f[0][r], i * m + j, v);
            }
        for (int j = 0; j < S1.m; ++j)
            for (int k = 0; k < S1.p; ++k) {
                int v = get_bit(S1.f[1][r], j * S1.p + k);
                if (v) set_bit(out.f[1][r], j * p + k, v);
            }
        for (int k = 0; k < S1.p; ++k)
            for (int i = 0; i < S1.n; ++i) {
                int v = get_bit(S1.f[2][r], k * S1.n + i);
                if (v) set_bit(out.f[2][r], k * n + i, v);
            }
    }

    int oi = (sum_ax == 0) ? S1.n : 0;
    int oj = (sum_ax == 1) ? S1.m : 0;
    int ok = (sum_ax == 2) ? S1.p : 0;
    for (int r = 0; r < S2.rank; ++r) {
        int dst = S1.rank + r;
        for (int a = 0; a < 3; ++a) out.f[a][dst].zero();
        for (int i = 0; i < S2.n; ++i)
            for (int j = 0; j < S2.m; ++j) {
                int v = get_bit(S2.f[0][r], i * S2.m + j);
                if (v) set_bit(out.f[0][dst], (oi + pi[i]) * m + (oj + pj[j]), v * si[i] * sj[j]);
            }
        for (int j = 0; j < S2.m; ++j)
            for (int k = 0; k < S2.p; ++k) {
                int v = get_bit(S2.f[1][r], j * S2.p + k);
                if (v) set_bit(out.f[1][dst], (oj + pj[j]) * p + (ok + pk[k]), v * sj[j] * sk[k]);
            }
        for (int k = 0; k < S2.p; ++k)
            for (int i = 0; i < S2.n; ++i) {
                int v = get_bit(S2.f[2][r], k * S2.n + i);
                if (v) set_bit(out.f[2][dst], (ok + pk[k]) * n + (oi + pi[i]), v * sk[k] * si[i]);
            }
    }
    return out;
}

Scheme project_scheme(const Scheme& S, int tn, int tm, int tp, Rng& rng) {
    auto get_bit = [](const TVec& tv, int idx) -> int {
        int w = idx >> 6, b = idx & 63;
        if ((tv.p[w] >> b) & 1ULL) return 1;
        if ((tv.n[w] >> b) & 1ULL) return -1;
        return 0;
    };
    auto set_bit = [](TVec& tv, int idx, int val) {
        if (val == 1) tv.p[idx >> 6] |= (1ULL << (idx & 63));
        else if (val == -1) tv.n[idx >> 6] |= (1ULL << (idx & 63));
    };
    auto pick_sub = [&](int big, int small) {
        std::vector<int> idx(big);
        for (int i = 0; i < big; ++i) idx[i] = i;
        for (int i = big - 1; i > 0; --i) std::swap(idx[i], idx[rng.bound(i + 1)]);
        idx.resize(small);
        return idx;
    };
    auto ri = pick_sub(S.n, tn), rj = pick_sub(S.m, tm), rk = pick_sub(S.p, tp);
    Scheme out;
    out.init_dims(tn, tm, tp);
    out.rank = S.rank;
    for (int a = 0; a < 3; ++a) out.f[a].resize(S.rank);
    for (int r = 0; r < S.rank; ++r) {
        for (int a = 0; a < 3; ++a) out.f[a][r].zero();
        for (int i = 0; i < tn; ++i)
            for (int j = 0; j < tm; ++j) {
                int v = get_bit(S.f[0][r], ri[i] * S.m + rj[j]);
                if (v) set_bit(out.f[0][r], i * tm + j, v);
            }
        for (int j = 0; j < tm; ++j)
            for (int k = 0; k < tp; ++k) {
                int v = get_bit(S.f[1][r], rj[j] * S.p + rk[k]);
                if (v) set_bit(out.f[1][r], j * tp + k, v);
            }
        for (int k = 0; k < tp; ++k)
            for (int i = 0; i < tn; ++i) {
                int v = get_bit(S.f[2][r], rk[k] * S.n + ri[i]);
                if (v) set_bit(out.f[2][r], k * tn + i, v);
            }
    }
    out.reduce_all();
    return out;
}

int main(int argc, char** argv) {
    std::string out_path = "best.json";
    double time_limit = 60.0;
    int target_rank = 0;
#ifdef _OPENMP
    int nthreads = omp_get_max_threads();
#else
    int nthreads = std::max(1, (int)std::thread::hardware_concurrency());
#endif
    int plus_limit = 3;
    int tn = 0, tm = 0, tp = 0;
    std::vector<std::string> single_seeds, proj_seeds;
    struct SumSpec { int ax; std::string f1, f2; };
    std::vector<SumSpec> sum_specs;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::atof(argv[++i]);
        else if (a == "--target" && i + 1 < argc) target_rank = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) nthreads = std::atoi(argv[++i]);
        else if (a == "--plus-limit" && i + 1 < argc) plus_limit = std::atoi(argv[++i]);
        else if (a == "--dims" && i + 3 < argc) {
            tn = std::atoi(argv[++i]); tm = std::atoi(argv[++i]); tp = std::atoi(argv[++i]);
        } else if (a == "--seed" && i + 1 < argc) single_seeds.push_back(argv[++i]);
        else if (a == "--project" && i + 1 < argc) proj_seeds.push_back(argv[++i]);
        else if (a == "--sum" && i + 3 < argc) {
            SumSpec sp; sp.ax = std::atoi(argv[++i]); sp.f1 = argv[++i]; sp.f2 = argv[++i];
            sum_specs.push_back(sp);
        }
    }

    std::vector<Scheme> init_pool;
    Rng master_rng(20261229ULL ^ ((uint64_t)tn * 10007ULL + tm * 1009ULL + tp));

    for (const auto& sp : single_seeds) {
        Scheme S;
        if (!S.load_json(sp)) { std::cerr << "Fail load: " << sp << "\n"; continue; }
        S = permute_scheme(S, tn, tm, tp);
        S.reduce_all();
        if (S.verify_exact() != 0) { std::cerr << "Seed verify fail!\n"; return 2; }
        std::cout << "[INIT] Seed " << sp << " -> rank=" << S.rank << " nnz=" << S.total_nnz() << std::endl;
        init_pool.push_back(std::move(S));
    }

    for (const auto& sp : sum_specs) {
        Scheme S1, S2;
        if (!S1.load_json(sp.f1) || !S2.load_json(sp.f2)) { std::cerr << "Fail load sum\n"; continue; }
        int T[3] = {tn, tm, tp};
        int d1[3] = {S1.n, S1.m, S1.p};
        int d2[3] = {S2.n, S2.m, S2.p};
        int p1[3] = {0, 1, 2};
        bool matched = false;
        std::array<int, 3> md1{}, md2{};
        do {
            int p2[3] = {0, 1, 2};
            do {
                bool ok = true;
                for (int k = 0; k < 3; ++k) {
                    if (k == sp.ax) { if (d1[p1[k]] + d2[p2[k]] != T[k]) { ok = false; break; } }
                    else { if (d1[p1[k]] != T[k] || d2[p2[k]] != T[k]) { ok = false; break; } }
                }
                if (ok) { md1 = {d1[p1[0]], d1[p1[1]], d1[p1[2]]}; md2 = {d2[p2[0]], d2[p2[1]], d2[p2[2]]}; matched = true; break; }
            } while (std::next_permutation(p2, p2 + 3));
            if (matched) break;
        } while (std::next_permutation(p1, p1 + 3));
        if (!matched) { std::cerr << "Cannot match sum dims\n"; return 1; }
        S1 = permute_scheme(S1, md1[0], md1[1], md1[2]);
        S2 = permute_scheme(S2, md2[0], md2[1], md2[2]);
        for (int v = 0; v < 6; ++v) {
            Scheme S = direct_sum_schemes(S1, S2, sp.ax, master_rng, v > 0);
            S.reduce_all();
            if (v == 0) {
                if (S.verify_exact() != 0) { std::cerr << "Sum verify fail!\n"; return 2; }
                std::cout << "[INIT] Sum ax=" << sp.ax << " (" << md1[0] << "x" << md1[1] << "x" << md1[2]
                          << "+" << md2[0] << "x" << md2[1] << "x" << md2[2] << ") -> rank=" << S.rank
                          << " nnz=" << S.total_nnz() << std::endl;
            }
            init_pool.push_back(std::move(S));
        }
    }

    for (const auto& sp : proj_seeds) {
        Scheme big;
        if (!big.load_json(sp)) continue;
        int d[3] = {big.n, big.m, big.p};
        int perm[3] = {0, 1, 2};
        bool ok = false;
        do {
            if (d[perm[0]] >= tn && d[perm[1]] >= tm && d[perm[2]] >= tp) { ok = true; break; }
        } while (std::next_permutation(perm, perm + 3));
        if (!ok) continue;
        big = permute_scheme(big, d[perm[0]], d[perm[1]], d[perm[2]]);
        int best_pr = 1000000000;
        for (int v = 0; v < 6; ++v) {
            Scheme S = project_scheme(big, tn, tm, tp, master_rng);
            if (v == 0 && S.verify_exact() != 0) { std::cerr << "Proj verify fail!\n"; return 2; }
            best_pr = std::min(best_pr, S.rank);
            init_pool.push_back(std::move(S));
        }
        std::cout << "[INIT] Proj " << sp << " -> best_rank=" << best_pr << std::endl;
    }

    if (init_pool.empty()) { std::cerr << "No seeds!\n"; return 1; }

    std::mutex pool_mtx;
    std::vector<Scheme> elite_pool = init_pool;
    int global_best_rank = 1000000000;
    Scheme global_best;
    for (const auto& s : elite_pool) {
        if (s.rank < global_best_rank) { global_best_rank = s.rank; global_best = s; }
    }
    global_best.save_json(out_path);
    std::cout << "[START] (" << tn << "x" << tm << "x" << tp << ") threads=" << nthreads
              << " time=" << time_limit << "s init_best=" << global_best_rank
              << " goal=" << target_rank << " plus_limit=" << plus_limit << std::endl;

    std::atomic<uint64_t> total_flips{0}, total_plus{0};
    std::atomic<int> atomic_best{global_best_rank};
    auto t0 = std::chrono::steady_clock::now();

    auto worker_fn = [&](int tid) {
        Rng rng(0xCAFEBABE12345678ULL ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)tn << 20) ^ ((uint64_t)tm << 10) ^ tp);
        FlipWalker fw;

        auto pick_seed = [&]() {
            std::lock_guard<std::mutex> lk(pool_mtx);
            int best_r = atomic_best.load();
            std::vector<int> top_idx;
            for (int i = 0; i < (int)elite_pool.size(); ++i)
                if (elite_pool[i].rank <= best_r + 1) top_idx.push_back(i);
            int idx = (!top_idx.empty() && rng.bound(10) < 8)
                          ? top_idx[rng.bound((uint32_t)top_idx.size())]
                          : rng.bound((uint32_t)elite_pool.size());
            fw.S = elite_pool[idx];
            fw.rebuild_index();
        };

        pick_seed();
        int mode = (tid % 3 == 0) ? 1 : 0;
        int max_nnz_vec = (tid % 6 == 0) ? 24 : 0;
        uint64_t local_flips = 0, since_improve = 0, next_check = 4096;
        int local_best_in_run = fw.S.rank;

        while (true) {
            if (local_flips >= next_check) {
                total_flips.fetch_add(4096, std::memory_order_relaxed);
                next_check = local_flips + 4096;
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (elapsed >= time_limit) break;
                if (target_rank > 0 && atomic_best.load(std::memory_order_relaxed) <= target_rank) break;
            }

            int res = fw.step_flip(rng, mode, max_nnz_vec);
            local_flips++;
            since_improve++;

            if (res == 2) {
                int cur_r = fw.S.rank;
                if (cur_r < local_best_in_run) { local_best_in_run = cur_r; since_improve = 0; }
                int gb = atomic_best.load(std::memory_order_relaxed);
                if (cur_r <= gb) {
                    std::lock_guard<std::mutex> lk(pool_mtx);
                    if (cur_r < global_best_rank) {
                        int errs = fw.S.verify_exact();
                        if (errs != 0) { std::cerr << "[FATAL] Verify err=" << errs << "\n"; std::exit(99); }
                        global_best_rank = cur_r;
                        global_best = fw.S;
                        atomic_best.store(cur_r, std::memory_order_relaxed);
                        global_best.save_json(out_path);
                        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        std::cout << "[NEW BEST] t=" << elapsed << "s tid=" << tid
                                  << " rank=" << cur_r << " nnz=" << fw.S.total_nnz()
                                  << " flips=" << total_flips.load() << " VERIFIED_EXACT=OK" << std::endl;
                        std::vector<Scheme> kept;
                        kept.push_back(fw.S);
                        for (auto& old_s : elite_pool) {
                            if (old_s.rank <= cur_r + 1 && kept.size() < 48) kept.push_back(std::move(old_s));
                        }
                        elite_pool = std::move(kept);
                    } else if (cur_r <= global_best_rank + 1 && elite_pool.size() < 64) {
                        elite_pool.push_back(fw.S);
                    }
                }
            }

            int gb = atomic_best.load(std::memory_order_relaxed);
            uint64_t stall_thresh = (fw.S.rank > gb) ? 80000ULL : 40000ULL;
            if (res == 0 || since_improve > stall_thresh) {
                if (fw.S.rank < gb + plus_limit) {
                    bool did = (rng.bound(6) == 0) ? fw.step_split(rng) : fw.step_plus(rng);
                    if (did) { total_plus.fetch_add(1, std::memory_order_relaxed); since_improve = 0; }
                    else { pick_seed(); local_best_in_run = fw.S.rank; since_improve = 0; }
                } else {
                    pick_seed(); local_best_in_run = fw.S.rank; since_improve = 0;
                }
            }
        }
    };

#ifdef _OPENMP
    #pragma omp parallel num_threads(nthreads)
    {
        worker_fn(omp_get_thread_num());
    }
#else
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) threads.emplace_back(worker_fn, t);
    for (auto& th : threads) th.join();
#endif

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int final_errs = global_best.verify_exact();
    std::cout << "[DONE] (" << tn << "x" << tm << "x" << tp << ") best_rank=" << global_best_rank
              << " nnz=" << global_best.total_nnz()
              << " total_flips=" << total_flips.load()
              << " (" << (total_flips.load() / std::max(0.001, elapsed) / 1e6) << " Mflips/s)"
              << " plus_moves=" << total_plus.load()
              << " elapsed=" << elapsed << "s final_errs=" << final_errs << std::endl;
    return final_errs == 0 ? 0 : 3;
}
