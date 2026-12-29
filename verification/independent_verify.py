#!/usr/bin/env python3
"""
Standalone Exact Ternary Fast Matrix Multiplication Tensor Verifier.
Uses strictly exact Python arbitrary-precision integers (zero floating-point arithmetic).

Usage:
    python3 verification/independent_verify.py witnesses/*.json
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import deque


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_strict_ternary_matrix(mat, expected_rows, expected_cols, name):
    if not isinstance(mat, list) or len(mat) != expected_rows:
        return (
            False,
            f"{name}: expected {expected_rows} rows, got {type(mat).__name__}",
            0,
            0,
        )
    nnz = 0
    zero_rows = 0
    for r, row in enumerate(mat):
        if not isinstance(row, list) or len(row) != expected_cols:
            return False, f"{name}[{r}]: expected {expected_cols} cols", 0, 0
        row_nnz = 0
        for c, val in enumerate(row):
            # Reject booleans (isinstance(True, int) is True in Python), floats, strings
            if type(val) is not int:
                return (
                    False,
                    f"{name}[{r}][{c}]: non-int type {type(val).__name__} ({val!r})",
                    0,
                    0,
                )
            if val not in (-1, 0, 1):
                return (
                    False,
                    f"{name}[{r}][{c}]: out of ternary domain {{-1,0,1}}: {val}",
                    0,
                    0,
                )
            if val != 0:
                row_nnz += 1
        nnz += row_nnz
        if row_nnz == 0:
            zero_rows += 1
    return True, "ok", nnz, zero_rows


def exhaustive_tensor_check(n, m, p, u, v, w, w_convention="k_times_n_plus_i"):
    """
    Exhaustively computes ALL (n*m)*(m*p)*(p*n) entries of
      T[a, b, c] = sum_{r=0}^{R-1} u[r][a] * v[r][b] * w[r][c]
    using exact Python integers and checks every entry against
      delta(i, i') * delta(j, j') * delta(k, k').
    """
    R = len(u)
    nm = n * m
    mp = m * p
    pn = p * n
    total_entries = nm * mp * pn
    tensor = [0] * total_entries
    stride_a = mp * pn
    stride_b = pn

    for r in range(R):
        u_nz = [(a, val) for a, val in enumerate(u[r]) if val != 0]
        v_nz = [(b, val) for b, val in enumerate(v[r]) if val != 0]
        w_nz = [(c, val) for c, val in enumerate(w[r]) if val != 0]
        for a, ua in u_nz:
            base_a = a * stride_a
            for b, vb in v_nz:
                uv = ua * vb
                base_ab = base_a + b * stride_b
                for c, wc in w_nz:
                    tensor[base_ab + c] += uv * wc

    for i in range(n):
        for j in range(m):
            a = i * m + j
            base_a = a * stride_a
            for k in range(p):
                b = j * p + k
                if w_convention == "k_times_n_plus_i":
                    c = k * n + i
                else:
                    c = i * p + k
                tensor[base_a + b * stride_b + c] -= 1

    mismatches = 0
    first_mismatches = []
    for idx, val in enumerate(tensor):
        if val != 0:
            mismatches += 1
            if len(first_mismatches) < 5:
                a = idx // stride_a
                rem = idx % stride_a
                b = rem // stride_b
                c = rem % stride_b
                first_mismatches.append((a, b, c, val))

    return mismatches == 0, total_entries, mismatches, first_mismatches


def mat2_mul(X, Y):
    """Exact integer 2x2 matrix multiplication."""
    return (
        X[0] * Y[0] + X[1] * Y[2],
        X[0] * Y[1] + X[1] * Y[3],
        X[2] * Y[0] + X[3] * Y[2],
        X[2] * Y[1] + X[3] * Y[3],
    )


def noncommutative_ring_test(
    n, m, p, u, v, w, w_convention="k_times_n_plus_i", trials=5, seed=20261229
):
    """
    Tests exact bilinear evaluation over the non-commutative ring M_2(Z)
    of 2x2 matrices with large signed exact integer entries.
    Confirms both C_alg == A * B and A[0] * B[0] != B[0] * A[0].
    """
    rng = random.Random(seed)
    R = len(u)
    nm = n * m
    mp = m * p
    pn = p * n

    u_sp = [[(a, val) for a, val in enumerate(u[r]) if val != 0] for r in range(R)]
    v_sp = [[(b, val) for b, val in enumerate(v[r]) if val != 0] for r in range(R)]
    w_sp = [[(c, val) for c, val in enumerate(w[r]) if val != 0] for r in range(R)]

    noncomm_witnessed = 0
    for t in range(trials):
        A = [tuple(rng.randint(-(10**12), 10**12) for _ in range(4)) for _ in range(nm)]
        B = [tuple(rng.randint(-(10**12), 10**12) for _ in range(4)) for _ in range(mp)]

        if mat2_mul(A[0], B[0]) != mat2_mul(B[0], A[0]):
            noncomm_witnessed += 1

        C_true = [[0, 0, 0, 0] for _ in range(n * p)]
        for i in range(n):
            for k in range(p):
                acc0 = acc1 = acc2 = acc3 = 0
                for j in range(m):
                    X = A[i * m + j]
                    Y = B[j * p + k]
                    acc0 += X[0] * Y[0] + X[1] * Y[2]
                    acc1 += X[0] * Y[1] + X[1] * Y[3]
                    acc2 += X[2] * Y[0] + X[3] * Y[2]
                    acc3 += X[2] * Y[1] + X[3] * Y[3]
                if w_convention == "k_times_n_plus_i":
                    C_true[k * n + i] = [acc0, acc1, acc2, acc3]
                else:
                    C_true[i * p + k] = [acc0, acc1, acc2, acc3]

        C_alg = [[0, 0, 0, 0] for _ in range(pn)]
        for r in range(R):
            x0 = x1 = x2 = x3 = 0
            for a, val in u_sp[r]:
                Aa = A[a]
                if val == 1:
                    x0 += Aa[0]; x1 += Aa[1]; x2 += Aa[2]; x3 += Aa[3]
                else:
                    x0 -= Aa[0]; x1 -= Aa[1]; x2 -= Aa[2]; x3 -= Aa[3]
            y0 = y1 = y2 = y3 = 0
            for b, val in v_sp[r]:
                Bb = B[b]
                if val == 1:
                    y0 += Bb[0]; y1 += Bb[1]; y2 += Bb[2]; y3 += Bb[3]
                else:
                    y0 -= Bb[0]; y1 -= Bb[1]; y2 -= Bb[2]; y3 -= Bb[3]
            p0 = x0 * y0 + x1 * y2
            p1 = x0 * y1 + x1 * y3
            p2 = x2 * y0 + x3 * y2
            p3 = x2 * y1 + x3 * y3
            for c, val in w_sp[r]:
                Cc = C_alg[c]
                if val == 1:
                    Cc[0] += p0; Cc[1] += p1; Cc[2] += p2; Cc[3] += p3
                else:
                    Cc[0] -= p0; Cc[1] -= p1; Cc[2] -= p2; Cc[3] -= p3

        if C_alg != C_true:
            return False, t, noncomm_witnessed

    return (noncomm_witnessed == trials), trials, noncomm_witnessed


def analyze_structure(n, m, p, u, v, w, w_convention="k_times_n_plus_i"):
    """Checks whether a scheme splits into disconnected components along any axis."""
    R = len(u)

    def axis_components(axis_size, term_slice_sets):
        adj = [set() for _ in range(axis_size)]
        multi_slice_terms = 0
        for s in term_slice_sets:
            if len(s) >= 2:
                multi_slice_terms += 1
            sl = list(s)
            for idx1 in range(len(sl)):
                for idx2 in range(idx1 + 1, len(sl)):
                    adj[sl[idx1]].add(sl[idx2])
                    adj[sl[idx2]].add(sl[idx1])
        visited = [False] * axis_size
        comps = []
        for start in range(axis_size):
            if not visited[start]:
                comp = []
                q = deque([start])
                visited[start] = True
                while q:
                    cur = q.popleft()
                    comp.append(cur)
                    for nxt in adj[cur]:
                        if not visited[nxt]:
                            visited[nxt] = True
                            q.append(nxt)
                comps.append(sorted(comp))
        comp_of = {}
        for ci, comp in enumerate(comps):
            for x in comp:
                comp_of[x] = ci
        term_counts = [0] * len(comps)
        for s in term_slice_sets:
            if s:
                c0 = comp_of[next(iter(s))]
                term_counts[c0] += 1
        return comps, term_counts, multi_slice_terms

    n_sets, m_sets, p_sets = [], [], []
    for r in range(R):
        ns, ms, ps = set(), set(), set()
        for a, val in enumerate(u[r]):
            if val != 0:
                ns.add(a // m)
                ms.add(a % m)
        for b, val in enumerate(v[r]):
            if val != 0:
                ms.add(b // p)
                ps.add(b % p)
        for c, val in enumerate(w[r]):
            if val != 0:
                if w_convention == "k_times_n_plus_i":
                    ps.add(c // n)
                    ns.add(c % n)
                else:
                    ns.add(c // p)
                    ps.add(c % p)
        n_sets.append(ns)
        m_sets.append(ms)
        p_sets.append(ps)

    n_comps, n_tcounts, n_multi = axis_components(n, n_sets)
    m_comps, m_tcounts, m_multi = axis_components(m, m_sets)
    p_comps, p_tcounts, p_multi = axis_components(p, p_sets)
    any_multi = sum(
        1
        for r in range(R)
        if len(n_sets[r]) >= 2 or len(m_sets[r]) >= 2 or len(p_sets[r]) >= 2
    )
    is_direct_sum = (len(n_comps) > 1) or (len(m_comps) > 1) or (len(p_comps) > 1)
    return {
        "is_direct_sum": is_direct_sum,
        "comps": [len(n_comps), len(m_comps), len(p_comps)],
        "axis_n_components": [{"slices": c, "rank": rc} for c, rc in zip(n_comps, n_tcounts)],
        "axis_m_components": [{"slices": c, "rank": rc} for c, rc in zip(m_comps, m_tcounts)],
        "axis_p_components": [{"slices": c, "rank": rc} for c, rc in zip(p_comps, p_tcounts)],
        "multi_slice_terms": {"n": n_multi, "m": m_multi, "p": p_multi},
        "coupled_terms_any_axis": any_multi,
    }


def run_negative_controls(n, m, p, u, v, w, w_convention):
    """Confirms the verifier catches 1-entry flip, 1-sign flip, 1-dropped term, and order swap."""
    results = {}

    u1 = [row[:] for row in u]
    u1[0][0] = 0 if u1[0][0] != 0 else 1
    ok_t, _, mm_t, _ = exhaustive_tensor_check(n, m, p, u1, v, w, w_convention)
    ok_nc, _, _ = noncommutative_ring_test(n, m, p, u1, v, w, w_convention, trials=2)
    results["flip_1_entry_u"] = {
        "tensor_caught": not ok_t,
        "mismatches": mm_t,
        "noncomm_caught": not ok_nc,
    }

    w2 = [row[:] for row in w]
    flipped = False
    for r in range(len(w2)):
        for c in range(len(w2[r])):
            if w2[r][c] != 0:
                w2[r][c] = -w2[r][c]
                flipped = True
                break
        if flipped:
            break
    ok_t, _, mm_t, _ = exhaustive_tensor_check(n, m, p, u, v, w2, w_convention)
    ok_nc, _, _ = noncommutative_ring_test(n, m, p, u, v, w2, w_convention, trials=2)
    results["negate_1_sign_w"] = {
        "tensor_caught": not ok_t,
        "mismatches": mm_t,
        "noncomm_caught": not ok_nc,
    }

    ok_t, _, mm_t, _ = exhaustive_tensor_check(n, m, p, u[:-1], v[:-1], w[:-1], w_convention)
    ok_nc, _, _ = noncommutative_ring_test(n, m, p, u[:-1], v[:-1], w[:-1], w_convention, trials=2)
    results["drop_1_term"] = {
        "tensor_caught": not ok_t,
        "mismatches": mm_t,
        "noncomm_caught": not ok_nc,
    }

    rng = random.Random(999)
    A = [tuple(rng.randint(-(10**9), 10**9) for _ in range(4)) for _ in range(n * m)]
    B = [tuple(rng.randint(-(10**9), 10**9) for _ in range(4)) for _ in range(m * p)]
    c_ab = [0, 0, 0, 0]
    c_ba = [0, 0, 0, 0]
    for j in range(m):
        ab = mat2_mul(A[j], B[j * p])
        ba = mat2_mul(B[j * p], A[j])
        for idx in range(4):
            c_ab[idx] += ab[idx]
            c_ba[idx] += ba[idx]
    results["noncomm_order_sensitivity"] = {"AB_ne_BA": (c_ab != c_ba)}

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Exact arbitrary-precision verifier for ternary FMM witnesses."
    )
    parser.add_argument("files", nargs="+", help="Witness JSON files to verify")
    parser.add_argument("--json-out", default=None, help="Optional JSON report output path")
    parser.add_argument("--trials", type=int, default=5, help="M_2(Z) non-commutative trials per witness")
    parser.add_argument("--no-negative-controls", action="store_true", help="Skip negative controls")
    args = parser.parse_args()

    report = {"witnesses": [], "negative_controls": None}
    all_ok = True
    total_entries_all = 0
    total_mismatches_all = 0
    smallest_for_nc = None

    for idx, path in enumerate(args.files):
        t0 = time.time()
        fname = os.path.basename(path)
        digest = sha256_file(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        dim = data.get("dimension") or data.get("n")
        rank_claimed = data.get("rank") if "rank" in data else data.get("m")
        nnz_claimed = data.get("nnz")
        u, v, w = data["u"], data["v"], data["w"]
        n, m, p = dim
        R = len(u)

        ok_u, _, nnz_u, zr_u = validate_strict_ternary_matrix(u, R, n * m, "u")
        ok_v, _, nnz_v, zr_v = validate_strict_ternary_matrix(v, R, m * p, "v")
        ok_w, _, nnz_w, zr_w = validate_strict_ternary_matrix(w, R, p * n, "w")
        domain_ok = (
            ok_u
            and ok_v
            and ok_w
            and (R == rank_claimed)
            and (zr_u == 0 and zr_v == 0 and zr_w == 0)
        )
        nnz_actual = nnz_u + nnz_v + nnz_w
        nnz_ok = (nnz_claimed is None) or (nnz_claimed == nnz_actual)

        w_conv = "k_times_n_plus_i"
        ok_tensor, total_entries, mismatches, _ = exhaustive_tensor_check(
            n, m, p, u, v, w, w_conv
        )
        if not ok_tensor:
            ok_alt, _, _, _ = exhaustive_tensor_check(n, m, p, u, v, w, "i_times_p_plus_k")
            if ok_alt:
                w_conv = "i_times_p_plus_k"
                ok_tensor = True
                mismatches = 0

        ok_nc, trials_run, noncomm_witnessed = noncommutative_ring_test(
            n, m, p, u, v, w, w_conv, trials=args.trials, seed=20261229 + idx
        )
        struct = analyze_structure(n, m, p, u, v, w, w_conv)
        omega = 3.0 * math.log(R) / math.log(n * m * p)
        elapsed = round(time.time() - t0, 3)

        total_entries_all += total_entries
        total_mismatches_all += mismatches

        entry = {
            "file": fname,
            "sha256": digest,
            "dimension": [n, m, p],
            "rank": R,
            "omega": round(omega, 6),
            "nnz": nnz_actual,
            "nnz_match": nnz_ok,
            "zero_terms": {"u": zr_u, "v": zr_v, "w": zr_w},
            "strict_ternary_domain_ok": domain_ok,
            "w_convention": w_conv,
            "exhaustive_tensor_ok": ok_tensor,
            "total_entries_checked": total_entries,
            "tensor_mismatches": mismatches,
            "noncommutative_M2Z_ok": ok_nc,
            "noncommutative_trials": trials_run,
            "noncommutative_AB_ne_BA_confirmed": noncomm_witnessed,
            "structure": struct,
            "elapsed_sec": elapsed,
        }
        report["witnesses"].append(entry)
        if not (domain_ok and ok_tensor and ok_nc and nnz_ok):
            all_ok = False

        if smallest_for_nc is None or total_entries < smallest_for_nc[0]:
            smallest_for_nc = (total_entries, fname, n, m, p, u, v, w, w_conv)

        comps = tuple(struct["comps"])
        print(
            f"[{fname}] dim={n}x{m}x{p} R={R} omega={omega:.6f} nnz={nnz_actual} "
            f"domain={domain_ok} tensor={ok_tensor} ({total_entries:,} entries, {mismatches} err) "
            f"M2(Z)={ok_nc} ({noncomm_witnessed}/{trials_run} AB!=BA) "
            f"comps={comps} sha256={digest[:16]}... ({elapsed}s)"
        )

    if not args.no_negative_controls and smallest_for_nc is not None:
        _, nc_fname, n, m, p, u, v, w, w_conv = smallest_for_nc
        nc = run_negative_controls(n, m, p, u, v, w, w_conv)
        report["negative_controls"] = {"file": nc_fname, "results": nc}
        nc_ok = (
            nc["flip_1_entry_u"]["tensor_caught"]
            and nc["flip_1_entry_u"]["noncomm_caught"]
            and nc["negate_1_sign_w"]["tensor_caught"]
            and nc["negate_1_sign_w"]["noncomm_caught"]
            and nc["drop_1_term"]["tensor_caught"]
            and nc["drop_1_term"]["noncomm_caught"]
            and nc["noncomm_order_sensitivity"]["AB_ne_BA"]
        )
        if not nc_ok:
            all_ok = False
        print(f"Negative controls ({nc_fname}): PASS={nc_ok} | {json.dumps(nc)}")

    report["total_entries_checked"] = total_entries_all
    report["total_mismatches"] = total_mismatches_all
    report["all_witnesses_verified"] = all_ok

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(
        f"SUMMARY: {len(args.files)} witnesses | {total_entries_all:,} entries | "
        f"{total_mismatches_all} mismatches | ALL_VERIFIED={all_ok}"
    )
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
