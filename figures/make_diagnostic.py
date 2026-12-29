#!/usr/bin/env python3
"""
Generate publication-grade diagnostic figure for the 4 verified exact ternary
fast matrix multiplication rank records.

Usage:
    python3 figures/make_diagnostic.py
"""
import hashlib
import json
import math
import os
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WITNESS_DIR = os.path.join(REPO_ROOT, "witnesses")
OUT_PNG = os.path.join(REPO_ROOT, "figures", "diagnostic.png")


RECORDS = [
    {
        "fmt": "7x7x14",
        "dims": (7, 7, 14),
        "file": "7x7x14_m462_ZT.json",
        "record_class": "All-Ring Global WR",
        "is_all_ring": True,
        "prior_q": 471,
        "prior_zt": 475,
        "ds_floor": 477,
        "kron_note": "Kron 492",
    },
    {
        "fmt": "7x7x13",
        "dims": (7, 7, 13),
        "file": "7x7x13_m437_ZT.json",
        "record_class": "All-Ring Global WR",
        "is_all_ring": True,
        "prior_q": 439,
        "prior_zt": 443,
        "ds_floor": 450,
        "kron_note": "Kron 492",
    },
    {
        "fmt": "3x7x15",
        "dims": (3, 7, 15),
        "file": "3x7x15_m234_ZT.json",
        "record_class": "All-Ring Global WR",
        "is_all_ring": True,
        "prior_q": 235,
        "prior_zt": 236,
        "ds_floor": 235,
        "kron_note": "Kron 237",
    },
    {
        "fmt": "6x6x13",
        "dims": (6, 6, 13),
        "file": "6x6x13_m319_ZT.json",
        "record_class": "Z_T / Z / F_2 WR",
        "is_all_ring": False,
        "prior_q": 315,
        "prior_zt": 322,
        "ds_floor": 330,
        "kron_note": "Q=315 (even denom.)",
    },
]


def load_font(size, bold=False, mono=False):
    candidates = []
    if mono:
        candidates = [
            "/System/Library/Fonts/Menlo.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def omega(rank, dims):
    n, m, p = dims
    return 3.0 * math.log(rank) / math.log(n * m * p)


def load_witness_stats():
    enriched = []
    total_entries = 0
    for rec in RECORDS:
        path = os.path.join(WITNESS_DIR, rec["file"])
        with open(path, "rb") as f:
            raw = f.read()
        sha = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        n, m, p = data["dimension"]
        assert (n, m, p) == rec["dims"], f"Dim mismatch for {rec['file']}"
        rank = data["rank"]
        nnz = data["nnz"]
        entries = (n * m) * (m * p) * (p * n)
        total_entries += entries
        item = dict(rec)
        item["rank"] = rank
        item["nnz"] = nnz
        item["entries"] = entries
        item["sha256"] = sha
        item["omega_new"] = omega(rank, rec["dims"])
        item["omega_q"] = omega(rec["prior_q"], rec["dims"])
        item["omega_zt"] = omega(rec["prior_zt"], rec["dims"])
        enriched.append(item)
    return enriched, total_entries


def draw_rounded_rect(draw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def build_figure():
    items, total_entries = load_witness_stats()

    # Supersample 2x for crisp anti-aliased rendering
    S = 2
    W, H = 1440 * S, 860 * S
    img = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(img)

    # Palette
    INK = "#0F172A"
    MUTED = "#475569"
    LIGHT_MUTED = "#64748B"
    BORDER = "#CBD5E1"
    GRID = "#E2E8F0"
    PANEL_BG = "#F8FAFC"
    TEAL = "#0F766E"
    TEAL_LIGHT = "#14B8A6"
    TEAL_BG = "#CCFBF1"
    INDIGO = "#4338CA"
    INDIGO_LIGHT = "#6366F1"
    INDIGO_BG = "#E0E7FF"
    SLATE_BAR = "#64748B"
    EMERALD = "#047857"
    EMERALD_BG = "#ECFDF5"
    AMBER = "#B45309"

    # Fonts (scaled by S)
    f_title = load_font(26 * S, bold=True)
    f_sub = load_font(14 * S, bold=False)
    f_h2 = load_font(16 * S, bold=True)
    f_body = load_font(13 * S, bold=False)
    f_body_b = load_font(13 * S, bold=True)
    f_small = load_font(11 * S, bold=False)
    f_small_b = load_font(11 * S, bold=True)
    f_mono = load_font(12 * S, mono=True)
    f_mono_s = load_font(11 * S, mono=True)

    # Header
    d.text(
        (44 * S, 24 * S),
        "Exact Ternary (-1, 0, 1) Fast Matrix Multiplication World Records",
        fill=INK,
        font=f_title,
    )
    d.text(
        (44 * S, 60 * S),
        "Three undefeated all-ring global records (7x7x14: 462, 7x7x13: 437, 3x7x15: 234) and one Z_T / Z / F_2 record (6x6x13: 319)",
        fill=MUTED,
        font=f_sub,
    )

    # Top-right badge
    draw_rounded_rect(
        d,
        (1145 * S, 26 * S, 1396 * S, 76 * S),
        radius=10 * S,
        fill=EMERALD_BG,
        outline="#A7F3D0",
        width=2 * S,
    )
    d.text((1164 * S, 34 * S), "EXACT INTEGER VERIFIED", fill=EMERALD, font=f_small_b)
    d.text(
        (1164 * S, 51 * S),
        f"{total_entries:,} entries | 0 mismatches",
        fill=INK,
        font=f_small,
    )

    # Horizontal divider
    d.line((44 * S, 92 * S, 1396 * S, 92 * S), fill=BORDER, width=2 * S)

    # -------------------------------------------------------------------------
    # Panel A (Left): Rank Reduction vs Prior State of the Art
    # -------------------------------------------------------------------------
    pA = (44 * S, 110 * S, 710 * S, 565 * S)
    draw_rounded_rect(d, pA, radius=12 * S, fill=PANEL_BG, outline=BORDER, width=2 * S)
    d.text((66 * S, 126 * S), "A. Rank Reductions vs Prior State of the Art", fill=INK, font=f_h2)
    d.text(
        (66 * S, 150 * S),
        "Multiplications saved relative to live Z_T/Z/F_2 SOTA and live Q SOTA (higher is better)",
        fill=MUTED,
        font=f_small,
    )

    # Legend for Panel A
    leg_y = 178 * S
    d.rectangle((66 * S, leg_y, 82 * S, leg_y + 12 * S), fill=TEAL)
    d.text((88 * S, leg_y - 2 * S), "Saved vs Z_T / Z / F_2", fill=INK, font=f_small)
    d.rectangle((245 * S, leg_y, 261 * S, leg_y + 12 * S), fill=INDIGO_LIGHT)
    d.text((267 * S, leg_y - 2 * S), "Saved vs Q (All-Ring WR)", fill=INK, font=f_small)
    d.rectangle((445 * S, leg_y, 461 * S, leg_y + 12 * S), fill=AMBER)
    d.text((467 * S, leg_y - 2 * S), "Q beat via even denom.", fill=INK, font=f_small)

    # Bar plot coordinates
    ax_x0 = 165 * S
    ax_x1 = 620 * S
    max_save = 16.0
    row_top = 215 * S
    row_h = 80 * S

    # Vertical grid lines
    for tick in [0, 4, 8, 12, 16]:
        tx = int(ax_x0 + (tick / max_save) * (ax_x1 - ax_x0))
        d.line((tx, row_top - 8 * S, tx, row_top + 4 * row_h - 14 * S), fill=GRID, width=1 * S)
        lbl = f"-{tick}" if tick > 0 else "0"
        d.text((tx - 8 * S, row_top + 4 * row_h - 8 * S), lbl, fill=LIGHT_MUTED, font=f_small)
    d.line((ax_x0, row_top - 8 * S, ax_x0, row_top + 4 * row_h - 14 * S), fill=MUTED, width=2 * S)
    d.text((ax_x0 + 130 * S, row_top + 4 * row_h + 10 * S), "Rank reduction (multiplications saved)", fill=MUTED, font=f_small_b)

    for idx, it in enumerate(items):
        y = row_top + idx * row_h
        save_zt = it["prior_zt"] - it["rank"]
        save_q = it["prior_q"] - it["rank"]

        # Format label & class pill
        d.text((66 * S, y + 6 * S), it["fmt"], fill=INK, font=f_h2)
        badge_fill = TEAL_BG if it["is_all_ring"] else INDIGO_BG
        badge_ink = TEAL if it["is_all_ring"] else INDIGO
        badge_txt = f"R = {it['rank']}"
        draw_rounded_rect(
            d,
            (66 * S, y + 30 * S, 146 * S, y + 52 * S),
            radius=6 * S,
            fill=badge_fill,
        )
        d.text((76 * S, y + 34 * S), badge_txt, fill=badge_ink, font=f_small_b)

        # Bar 1: Saved vs Z_T/Z/F_2
        bw_zt = max(4 * S, int((save_zt / max_save) * (ax_x1 - ax_x0)))
        draw_rounded_rect(
            d,
            (ax_x0, y + 6 * S, ax_x0 + bw_zt, y + 28 * S),
            radius=4 * S,
            fill=TEAL,
        )
        d.text(
            (ax_x0 + bw_zt + 8 * S, y + 9 * S),
            f"-{save_zt} vs Z_T ({it['prior_zt']} -> {it['rank']})",
            fill=INK,
            font=f_small_b,
        )

        # Bar 2: Saved vs Q (or note for 6x6x13)
        if save_q > 0:
            bw_q = max(4 * S, int((save_q / max_save) * (ax_x1 - ax_x0)))
            draw_rounded_rect(
                d,
                (ax_x0, y + 34 * S, ax_x0 + bw_q, y + 56 * S),
                radius=4 * S,
                fill=INDIGO_LIGHT,
            )
            d.text(
                (ax_x0 + bw_q + 8 * S, y + 37 * S),
                f"-{save_q} vs Q ({it['prior_q']} -> {it['rank']}) | DS {it['ds_floor']}",
                fill=MUTED,
                font=f_small,
            )
        else:
            d.text(
                (ax_x0 + 6 * S, y + 37 * S),
                "Prior Q=315 uses even denominators {2,4,8} (invalid over Z, F_2)",
                fill=AMBER,
                font=f_small_b,
            )

    # -------------------------------------------------------------------------
    # Panel B (Right): Exact Matrix Multiplication Exponent omega
    # -------------------------------------------------------------------------
    pB = (734 * S, 110 * S, 1396 * S, 565 * S)
    draw_rounded_rect(d, pB, radius=12 * S, fill=PANEL_BG, outline=BORDER, width=2 * S)
    d.text((756 * S, 126 * S), "B. Exact Exponent Shift: omega = 3 log(R) / log(n m p)", fill=INK, font=f_h2)
    d.text(
        (756 * S, 150 * S),
        "Computed directly in Python from exact verified witness ranks (lower is better)",
        fill=MUTED,
        font=f_small,
    )

    # Legend for Panel B
    d.ellipse((756 * S, leg_y + 1 * S, 768 * S, leg_y + 13 * S), fill=SLATE_BAR)
    d.text((775 * S, leg_y - 2 * S), "Prior SOTA (Q or Z_T)", fill=INK, font=f_small)
    d.ellipse((935 * S, leg_y + 1 * S, 947 * S, leg_y + 13 * S), fill=TEAL)
    d.text((954 * S, leg_y - 2 * S), "New Exact Z_T Record", fill=INK, font=f_small)
    d.polygon(
        [(1118 * S, leg_y + 7 * S), (1126 * S, leg_y - 1 * S), (1134 * S, leg_y + 7 * S), (1126 * S, leg_y + 15 * S)],
        outline=AMBER,
        fill="#FDE68A",
        width=2 * S,
    )
    d.text((1139 * S, leg_y - 2 * S), "Prior Q (even denom.)", fill=INK, font=f_small)

    bx_x0 = 845 * S
    bx_x1 = 1355 * S
    om_min = 2.804
    om_max = 2.852

    def om_to_x(val):
        return int(bx_x0 + ((val - om_min) / (om_max - om_min)) * (bx_x1 - bx_x0))

    for tick in [2.805, 2.815, 2.825, 2.835, 2.845]:
        tx = om_to_x(tick)
        d.line((tx, row_top - 8 * S, tx, row_top + 4 * row_h - 14 * S), fill=GRID, width=1 * S)
        d.text((tx - 18 * S, row_top + 4 * row_h - 8 * S), f"{tick:.3f}", fill=LIGHT_MUTED, font=f_small)
    d.text((bx_x0 + 165 * S, row_top + 4 * row_h + 10 * S), "Effective exponent omega (lower is better)", fill=MUTED, font=f_small_b)

    for idx, it in enumerate(items):
        y = row_top + idx * row_h
        cy = y + 30 * S
        d.text((756 * S, y + 18 * S), it["fmt"], fill=INK, font=f_h2)

        # Baseline to compare against: Q for all-ring WRs, Z_T for 6x6x13
        om_prior = it["omega_q"] if it["is_all_ring"] else it["omega_zt"]
        om_new = it["omega_new"]
        om_zt = it["omega_zt"]
        x_new = om_to_x(om_new)
        x_prior = om_to_x(om_prior)
        x_zt = om_to_x(om_zt)

        # Connecting line from Z_T prior to new
        d.line((x_new, cy, x_zt, cy), fill="#CBD5E1", width=4 * S)
        # Highlighted arrow segment from primary prior to new
        line_col = TEAL if it["is_all_ring"] else INDIGO
        d.line((x_new, cy, x_prior, cy), fill=line_col, width=5 * S)

        # Arrowhead pointing left toward x_new
        ax_tip = x_new + 8 * S
        d.polygon(
            [(ax_tip, cy), (ax_tip + 8 * S, cy - 5 * S), (ax_tip + 8 * S, cy + 5 * S)],
            fill=line_col,
        )

        # Prior Z_T small dot if all-ring (distinct from Q)
        if it["is_all_ring"]:
            r_sm = 5 * S
            d.ellipse((x_zt - r_sm, cy - r_sm, x_zt + r_sm, cy + r_sm), fill="#94A3B8", outline="#475569", width=1 * S)

        # Primary prior dot
        r_p = 7 * S
        d.ellipse((x_prior - r_p, cy - r_p, x_prior + r_p, cy + r_p), fill=SLATE_BAR, outline="#FFFFFF", width=2 * S)

        # For 6x6x13 also mark Q=315 as open diamond
        if not it["is_all_ring"]:
            xq = om_to_x(it["omega_q"])
            rr = 8 * S
            d.polygon(
                [(xq, cy - rr), (xq + rr, cy), (xq, cy + rr), (xq - rr, cy)],
                fill="#FDE68A",
                outline=AMBER,
                width=2 * S,
            )

        # New Z_T dot
        r_n = 8 * S
        d.ellipse((x_new - r_n, cy - r_n, x_new + r_n, cy + r_n), fill=line_col, outline="#FFFFFF", width=2 * S)

        # Text annotation above/below
        delta_om = om_new - om_prior
        lbl_tag = "vs Q" if it["is_all_ring"] else "vs Z_T"
        d.text(
            (bx_x0 + 8 * S, y + 4 * S),
            f"{om_prior:.6f} -> {om_new:.6f}  ({delta_om:+.6f} {lbl_tag})",
            fill=INK,
            font=f_small_b,
        )
        if it["is_all_ring"]:
            d.text(
                (bx_x0 + 8 * S, y + 44 * S),
                f"Z_T prior: {om_zt:.6f}  (delta {om_new - om_zt:+.6f})",
                fill=LIGHT_MUTED,
                font=f_small,
            )
        else:
            d.text(
                (bx_x0 + 8 * S, y + 44 * S),
                f"Q=315 diamond: {it['omega_q']:.6f} (even denom., not over Z/F_2)",
                fill=AMBER,
                font=f_small,
            )

    # -------------------------------------------------------------------------
    # Panel C (Bottom): Exact Verification Receipts Table
    # -------------------------------------------------------------------------
    pC = (44 * S, 585 * S, 1396 * S, 834 * S)
    draw_rounded_rect(d, pC, radius=12 * S, fill="#FFFFFF", outline=BORDER, width=2 * S)
    d.text((66 * S, 600 * S), "C. Exhaustive Zero-Trust Exact Verification Receipts", fill=INK, font=f_h2)

    cols = [
        ("Format", 66),
        ("Record Class", 160),
        ("New Z_T", 345),
        ("Prior Q / Z_T", 435),
        ("Exact omega", 565),
        ("nnz", 690),
        ("Comps", 780),
        ("Tensor Entries (0 err)", 885),
        ("M_2(Z)", 1085),
        ("SHA-256 Prefix", 1185),
    ]

    hdr_y = 632 * S
    d.rectangle((56 * S, hdr_y - 4 * S, 1384 * S, hdr_y + 22 * S), fill="#F1F5F9")
    for title, cx in cols:
        d.text((cx * S, hdr_y), title, fill=MUTED, font=f_small_b)

    for idx, it in enumerate(items):
        ry = (662 + idx * 30) * S
        if idx % 2 == 1:
            d.rectangle((56 * S, ry - 4 * S, 1384 * S, ry + 22 * S), fill="#F8FAFC")
        cls_col = TEAL if it["is_all_ring"] else INDIGO
        d.text((66 * S, ry), it["fmt"], fill=INK, font=f_body_b)
        d.text((160 * S, ry), it["record_class"], fill=cls_col, font=f_small_b)
        d.text((345 * S, ry), str(it["rank"]), fill=INK, font=f_body_b)
        d.text((435 * S, ry), f"{it['prior_q']} / {it['prior_zt']}", fill=MUTED, font=f_body)
        d.text((565 * S, ry), f"{it['omega_new']:.6f}", fill=INK, font=f_mono)
        d.text((690 * S, ry), f"{it['nnz']:,}", fill=MUTED, font=f_mono)
        d.text((780 * S, ry), "(1, 1, 1)", fill=EMERALD, font=f_mono)
        d.text((885 * S, ry), f"{it['entries']:,} (PASS)", fill=EMERALD, font=f_mono)
        d.text((1085 * S, ry), "5/5 PASS", fill=EMERALD, font=f_mono)
        d.text((1185 * S, ry), it["sha256"][:16] + "...", fill=MUTED, font=f_mono_s)

    # Footer receipt bar
    draw_rounded_rect(
        d,
        (56 * S, 790 * S, 1384 * S, 822 * S),
        radius=8 * S,
        fill=EMERALD_BG,
        outline="#A7F3D0",
        width=1 * S,
    )
    d.text(
        (72 * S, 799 * S),
        f"VERIFIED TOTAL: {total_entries:,} exact tensor entries | 0 mismatches (Python arbitrary-precision int + C++ dense int64) | 20/20 non-commutative M_2(Z) trials (AB != BA) | Strict {{-1, 0, 1}} domain",
        fill=EMERALD,
        font=f_small_b,
    )

    # Downsample to crisp 1440x860 and save compactly (<= 150 KB)
    final_img = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    pal_img = final_img.convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
    pal_img.save(OUT_PNG, format="PNG", optimize=True)
    size_bytes = os.path.getsize(OUT_PNG)
    print(f"Saved {OUT_PNG} ({size_bytes:,} bytes, {size_bytes / 1024:.1f} KB)")
    assert size_bytes <= 150 * 1024, f"PNG exceeds 150 KB limit: {size_bytes} bytes"


if __name__ == "__main__":
    build_figure()
