// Standalone orthogonal C++ dense exact int64_t verifier.
// Computes every entry T[a,b,c] = sum_{r=0}^{R-1} u[r,a]*v[r,b]*w[r,c] directly
// with zero sparse shortcuts.
//
// Usage:
//   clang++ -O3 -std=c++20 verification/dense_verify.cpp -o verification/dense_verify
//   ./verification/dense_verify witnesses/*.json

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

struct Witness {
    int n = 0, m = 0, p = 0, R = 0;
    std::vector<int8_t> u, v, w;
};

static bool parse_ints(const std::string& text, size_t pos, int count, std::vector<int>& out) {
    out.clear();
    out.reserve(count);
    size_t i = pos;
    while (i < text.size() && (int)out.size() < count) {
        char c = text[i];
        if (c == '-' || (c >= '0' && c <= '9')) {
            int sign = 1;
            if (c == '-') {
                sign = -1;
                ++i;
            }
            if (i >= text.size() || text[i] < '0' || text[i] > '9') return false;
            int val = 0;
            while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
                val = val * 10 + (text[i] - '0');
                ++i;
            }
            out.push_back(sign * val);
        } else {
            ++i;
        }
    }
    return (int)out.size() == count;
}

static bool load_json_witness(const std::string& path, Witness& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    size_t pd = text.find("\"dimension\"");
    if (pd == std::string::npos) return false;
    std::vector<int> dims;
    if (!parse_ints(text, pd + 11, 3, dims)) return false;

    size_t pr = text.find("\"rank\"");
    if (pr == std::string::npos) return false;
    std::vector<int> rv;
    if (!parse_ints(text, pr + 6, 1, rv)) return false;

    out.n = dims[0];
    out.m = dims[1];
    out.p = dims[2];
    out.R = rv[0];
    int nm = out.n * out.m, mp = out.m * out.p, pn = out.p * out.n;

    auto load_mat = [&](const std::string& key, int total, std::vector<int8_t>& dst) -> bool {
        size_t pk = text.find("\"" + key + "\"");
        if (pk == std::string::npos) return false;
        std::vector<int> vals;
        if (!parse_ints(text, pk + key.size() + 2, total, vals)) return false;
        dst.resize(total);
        for (int i = 0; i < total; ++i) {
            if (vals[i] < -1 || vals[i] > 1) return false;
            dst[i] = (int8_t)vals[i];
        }
        return true;
    };

    return load_mat("u", out.R * nm, out.u) &&
           load_mat("v", out.R * mp, out.v) &&
           load_mat("w", out.R * pn, out.w);
}

static int64_t verify_dense(const Witness& W, int64_t& total_out, int64_t& nnz_out) {
    int n = W.n, m = W.m, p = W.p, R = W.R;
    int nm = n * m, mp = m * p, pn = p * n;

    nnz_out = 0;
    for (int8_t x : W.u) if (x != 0) ++nnz_out;
    for (int8_t x : W.v) if (x != 0) ++nnz_out;
    for (int8_t x : W.w) if (x != 0) ++nnz_out;

    std::vector<int8_t> uT(nm * R), vT(mp * R), wT(pn * R);
    for (int r = 0; r < R; ++r) {
        for (int a = 0; a < nm; ++a) uT[a * R + r] = W.u[r * nm + a];
        for (int b = 0; b < mp; ++b) vT[b * R + r] = W.v[r * mp + b];
        for (int c = 0; c < pn; ++c) wT[c * R + r] = W.w[r * pn + c];
    }

    int64_t mismatches = 0;
    total_out = (int64_t)nm * mp * pn;
    std::vector<int8_t> uv(R);
    for (int a = 0; a < nm; ++a) {
        int i = a / m, j = a % m;
        const int8_t* ua = &uT[a * R];
        for (int b = 0; b < mp; ++b) {
            int jp = b / p, k = b % p;
            const int8_t* vb = &vT[b * R];
            for (int r = 0; r < R; ++r) uv[r] = (int8_t)(ua[r] * vb[r]);
            for (int c = 0; c < pn; ++c) {
                int kp = c / n, ip = c % n;
                const int8_t* wc = &wT[c * R];
                int64_t acc = 0;
                for (int r = 0; r < R; ++r) acc += (int64_t)uv[r] * (int64_t)wc[r];
                int64_t expected = (i == ip && j == jp && k == kp) ? 1 : 0;
                if (acc != expected) ++mismatches;
            }
        }
    }
    return mismatches;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <witness1.json> [witness2.json ...]\n";
        return 2;
    }

    int64_t grand_total = 0;
    int64_t grand_mismatches = 0;
    for (int i = 1; i < argc; ++i) {
        Witness W;
        if (!load_json_witness(argv[i], W)) {
            std::cerr << "[FAIL] Could not load strict ternary witness: " << argv[i] << "\n";
            return 3;
        }
        int64_t total = 0, nnz = 0;
        int64_t mm = verify_dense(W, total, nnz);
        grand_total += total;
        grand_mismatches += mm;
        std::cout << "[" << argv[i] << "] dim=" << W.n << "x" << W.m << "x" << W.p
                  << " R=" << W.R << " nnz=" << nnz
                  << " total=" << total << " mismatches=" << mm
                  << " status=" << (mm == 0 ? "PASS" : "FAIL") << "\n";
    }
    std::cout << "SUMMARY: files=" << (argc - 1)
              << " total_entries=" << grand_total
              << " total_mismatches=" << grand_mismatches
              << " status=" << (grand_mismatches == 0 ? "PASS" : "FAIL") << "\n";
    return grand_mismatches == 0 ? 0 : 1;
}
