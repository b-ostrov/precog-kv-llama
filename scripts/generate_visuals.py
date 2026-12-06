#!/usr/bin/env python3
"""Generate PreCogKV 1.0 release visuals:
  1. assets/precog_kv_lattice.gif          — Pure B&W Two-Act poetic Dot-Lattice Art GIF (premonition vs doubt)
  2. assets/chart_problem_solution.png     — Standard HuggingFace-style light chart: "The Problem We Solve"
  3. assets/chart_offline_verification.png — Standard HuggingFace-style light chart: Real Q4_K_XL verification
  4. assets/chart_benchmark_250.png        — Standard HuggingFace-style light chart: 250-task live release benchmark
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_DIR = Path(__file__).resolve().parents[1]
GH_ASSETS = REPO_DIR / "assets"
HF_ASSETS = REPO_DIR.parent / "PreCogKV-v1.0-Decider4B-Qwen38/assets"
ART_ASSETS = Path(os.environ["PRECOG_ART_ASSETS"]) if "PRECOG_ART_ASSETS" in os.environ else None
SUMMARY_JSON = Path(os.environ.get("PRECOG_BENCH_SUMMARY", str(REPO_DIR / "bench_summary.json")))
for d in (GH_ASSETS, HF_ASSETS, ART_ASSETS):
    d.mkdir(parents=True, exist_ok=True)

# Standard HuggingFace light chart palette (crisp white background, native on HF & GitHub)
HF_BG = "#FFFFFF"
HF_CARD = "#F8FAFC"
HF_TEXT = "#0F172A"
HF_SUB = "#475569"
HF_GRID = "#E2E8F0"
HF_BORDER = "#CBD5E1"
C_BASE = "#94A3B8"    # Main Alone (Think) — neutral slate
C_HYB = "#3B82F6"     # Text-Routed Hybrid — HF blue
C_PRECOG = "#10B981"  # PreCogKV 1.0 — vibrant emerald
C_AMBER = "#F59E0B"   # HuggingFace warm amber accent
C_EXT = "#CBD5E1"     # External MCP API — light gray


def _load_font(size: int):
    for p in ("/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Courier New.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _smoothstep(a: float, b: float, x: float) -> float:
    u = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return u * u * (3.0 - 2.0 * u)


def generate_bw_idea_gif(out_path: Path) -> None:
    """Two-Act Pure B&W Dot-Lattice Art GIF visualizing high-confidence premonition vs low-confidence pause & study."""
    W, H, STEP = 960, 480, 7
    ACT1_FRAMES, ACT2_FRAMES = 54, 62
    TOTAL_FRAMES = ACT1_FRAMES + ACT2_FRAMES

    xs = np.arange(14, W - 10, STEP, dtype=np.float32)
    ys = np.arange(48, H - 48, STEP, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)

    cx1, cy1, R1 = 198.0, 240.0, 62.0
    cx2, cy2, R2 = 695.0, 240.0, 138.0
    D1 = np.sqrt((XX - cx1) ** 2 + (YY - cy1) ** 2)
    D2 = np.sqrt((XX - cx2) ** 2 + (YY - cy2) ** 2)
    ANG2 = np.arctan2(YY - cy2, XX - cx2)

    rng = np.random.default_rng(42)
    NOISE = rng.uniform(0.0, 1.0, size=XX.shape).astype(np.float32)
    bridge_x0, bridge_x1 = cx1 + 10.0, cx2
    T_BR = (XX - bridge_x0) / (bridge_x1 - bridge_x0)

    f_head, f_act, f_cap = _load_font(15), _load_font(11), _load_font(11)
    frames = []

    for fi in range(TOTAL_FRAMES):
        is_act1 = fi < ACT1_FRAMES
        u = (fi / ACT1_FRAMES) if is_act1 else ((fi - ACT1_FRAMES) / ACT2_FRAMES)
        act_env = _smoothstep(0.0, 0.08, u) * (1.0 - _smoothstep(0.92, 1.0, u))
        I = np.full_like(XX, 0.055)

        if is_act1:
            in_env = _smoothstep(0.0, 0.12, u) * (1.0 - _smoothstep(0.32, 0.50, u))
            if in_env > 0.01:
                in_x = 20.0 + min(1.0, u / 0.30) * (cx1 - 20.0)
                in_mask = (XX <= cx1) & (np.abs(YY - cy1) < 50.0)
                in_wave = np.exp(-((XX - in_x) ** 2) / (2 * 28.0 ** 2)) * np.exp(-((YY - cy1) ** 2) / (2 * 16.0 ** 2))
                I = np.maximum(I, np.where(in_mask, 0.78 * in_env * in_wave, 0.0))

            conf_glow = _smoothstep(0.08, 0.24, u) * (1.0 - 0.55 * _smoothstep(0.45, 0.85, u))
            rim1 = np.exp(-((D1 - R1) ** 2) / 34.0) * (0.35 + 0.58 * conf_glow)
            core1 = np.exp(-(D1 ** 2) / (2 * (26.0 * (0.65 + 0.35 * conf_glow)) ** 2)) * (0.28 + 0.72 * conf_glow)
            I = np.maximum(I, np.where(D1 <= R1 * 1.15, np.clip(rim1 + core1, 0.0, 1.0), 0.0))

            thread = (XX >= cx1 + R1 + 10) & (XX <= cx2 - R2 - 10) & (np.abs(YY - cy1) < 3.0)
            I = np.maximum(I, np.where(thread, 0.16, 0.0))

            if 0.18 <= u <= 0.68:
                prog = (u - 0.18) / 0.44
                p_env = _smoothstep(0.18, 0.25, u) * (1.0 - _smoothstep(0.58, 0.68, u))
                dx = T_BR - prog
                pkt = np.exp(-(dx ** 2) / (2 * 0.055 ** 2)) * np.exp(-((YY - cy1) ** 2) / (2 * 13.0 ** 2))
                trail = np.exp(-((dx + 0.09) ** 2) / (2 * 0.09 ** 2)) * np.exp(-((YY - cy1) ** 2) / (2 * 7.0 ** 2)) * (T_BR < prog)
                br_mask = (T_BR >= 0.0) & (T_BR <= 1.02)
                I = np.maximum(I, np.where(br_mask, np.clip((1.0 * pkt + 0.42 * trail) * p_env, 0.0, 1.0), 0.0))

            ign = _smoothstep(0.50, 0.62, u) * (1.0 - _smoothstep(0.86, 1.0, u))
            rim2 = np.exp(-((D2 - R2) ** 2) / 48.0) * (0.26 + 0.62 * ign)
            flash_r = max(0.0, (u - 0.52) / 0.40) * (R2 * 1.15)
            flash_ring = np.exp(-((D2 - flash_r) ** 2) / (2 * 12.0 ** 2)) * ign * (1.0 - min(1.0, flash_r / (R2 * 1.2)))
            inner2 = np.exp(-(D2 ** 2) / (2 * 34.0 ** 2)) * (0.12 + 0.88 * ign)
            I = np.maximum(I, np.where(D2 <= R2 * 1.08, np.clip(rim2 + inner2 + 0.90 * flash_ring, 0.0, 1.0), 0.0))

            if u >= 0.58:
                ou = (u - 0.58) / 0.40
                ox = (cx2 + R2 - 14.0) + ou * 190.0
                o_env = _smoothstep(0.58, 0.66, u) * (1.0 - _smoothstep(0.88, 1.0, u))
                omask = (XX >= cx2 + R2 - 16.0) & (np.abs(YY - cy2) < 42.0)
                obeam = np.exp(-((XX - ox) ** 2) / (2 * 34.0 ** 2)) * np.exp(-((YY - cy2) ** 2) / (2 * 14.0 ** 2))
                I = np.maximum(I, np.where(omask, 1.0 * o_env * obeam, 0.0))

            top_sub = "ACT I   ·  HIGH CONFIDENCE  —  like a premonition"
            cap_l, cap_c, cap_r = "fast mind · certain", "no text · fits right into memory", "acts immediately"
        else:
            in_env = _smoothstep(0.0, 0.10, u) * (1.0 - _smoothstep(0.26, 0.42, u))
            if in_env > 0.01:
                in_x = 20.0 + min(1.0, u / 0.28) * (cx1 - 20.0)
                in_mask = (XX <= cx1) & (np.abs(YY - cy1) < 58.0)
                scatter = (NOISE > 0.42).astype(np.float32) * (0.5 + 0.5 * np.sin(0.27 * XX + 0.21 * YY + fi * 0.4))
                in_blob = np.exp(-((XX - in_x) ** 2) / (2 * 30.0 ** 2)) * np.exp(-((YY - cy1) ** 2) / (2 * 26.0 ** 2))
                I = np.maximum(I, np.where(in_mask, 0.72 * in_env * in_blob * scatter, 0.0))

            hesitate = _smoothstep(0.06, 0.22, u) * (1.0 - _smoothstep(0.32, 0.56, u))
            rim1 = np.exp(-((D1 - R1) ** 2) / 34.0) * (0.20 + 0.22 * hesitate * (0.6 + 0.4 * math.sin(fi * 0.9)))
            inner1 = np.exp(-(D1 ** 2) / (2 * 38.0 ** 2)) * hesitate * (NOISE > 0.55).astype(np.float32) * 0.42
            I = np.maximum(I, np.where(D1 <= R1 * 1.15, np.clip(rim1 + inner1, 0.0, 1.0), 0.0))

            gap_dots = (XX >= cx1 + R1 + 14) & (XX <= cx2 - R2 - 14) & (np.abs(YY - cy1) < 3.0) & (((XX // STEP).astype(int) % 3) == 0)
            I = np.maximum(I, np.where(gap_dots, 0.11, 0.0))

            think_env = _smoothstep(0.18, 0.34, u) * (1.0 - _smoothstep(0.74, 0.88, u))
            resolve_env = _smoothstep(0.70, 0.84, u) * (1.0 - _smoothstep(0.93, 1.0, u))
            rn2 = np.clip(D2 / R2, 0.0, 1.2)
            inside2 = np.clip(1.0 - rn2 ** 2.4, 0.0, 1.0)
            rim2 = np.exp(-((D2 - R2) ** 2) / 48.0) * (0.28 + 0.48 * max(think_env, resolve_env))

            spiral_a = 0.5 + 0.5 * np.cos(3.0 * ANG2 - 0.11 * D2 + 2 * math.pi * u * 3.0)
            spiral_b = 0.5 + 0.5 * np.cos(2.0 * ANG2 + 0.08 * D2 - 2 * math.pi * u * 2.0)
            study_pattern = (spiral_a * spiral_b) ** 0.75 * inside2 * think_env
            conv_r = max(14.0, 110.0 * (1.0 - _smoothstep(0.62, 0.82, u)))
            conv_core = np.exp(-(D2 ** 2) / (2 * conv_r ** 2)) * (0.95 * resolve_env + 0.25 * think_env)
            I = np.maximum(I, np.where(D2 <= R2 * 1.08, np.clip(rim2 + 0.82 * study_pattern + conv_core, 0.0, 1.0), 0.0))

            if u >= 0.76:
                ou = (u - 0.76) / 0.24
                ox = (cx2 + R2 - 14.0) + ou * 185.0
                o_env = _smoothstep(0.76, 0.83, u) * (1.0 - _smoothstep(0.92, 1.0, u))
                omask = (XX >= cx2 + R2 - 16.0) & (np.abs(YY - cy2) < 42.0)
                obeam = np.exp(-((XX - ox) ** 2) / (2 * 32.0 ** 2)) * np.exp(-((YY - cy2) ** 2) / (2 * 14.0 ** 2))
                I = np.maximum(I, np.where(omask, 0.96 * o_env * obeam, 0.0))

            top_sub = "ACT II  ·  LOW CONFIDENCE   —  wait, what is this?"
            cap_l, cap_c, cap_r = "fast mind · unsure", "steps back · silence", "pauses · studies on its own"

        img = Image.new("L", (W, H), 5)
        draw = ImageDraw.Draw(img)
        ny, nx = I.shape
        for iy in range(ny):
            py = float(ys[iy])
            row = I[iy]
            for ix in range(nx):
                v = float(row[ix])
                if v < 0.045:
                    continue
                px = float(xs[ix])
                r = 0.50 + 2.65 * (v ** 0.86)
                lum = int(22 + 233 * (v ** 0.76))
                draw.ellipse((px - r, py - r, px + r, py + r), fill=lum)

        draw.text((24, 15), "PRECOG-KV 1.0", fill=242, font=f_head)
        draw.text((178, 18), top_sub, fill=int(95 + 115 * act_env), font=f_act)
        cap_lum = int(85 + 115 * act_env)
        draw.text((130, H - 31), cap_l, fill=cap_lum, font=f_cap)
        draw.text((348, H - 31), cap_c, fill=int(cap_lum * 0.78), font=f_cap)
        draw.text((626, H - 31), cap_r, fill=cap_lum, font=f_cap)
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=32))

    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=62, loop=0, optimize=True)
    print(f"Saved Two-Act B&W Idea GIF: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def _style_hf(ax, axis="x"):
    ax.set_facecolor(HF_CARD)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(HF_BORDER)
        ax.spines[sp].set_linewidth(1.0)
    ax.tick_params(colors=HF_SUB, labelsize=9.5)
    ax.grid(axis=axis, color=HF_GRID, linestyle="-", linewidth=0.9)
    ax.set_axisbelow(True)


def generate_problem_solution_chart(out_path: Path) -> None:
    """Standard HuggingFace light-mode comparison chart."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.0), dpi=180, facecolor=HF_BG)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.76, bottom=0.13, wspace=0.25)

    fig.text(0.03, 0.935, "PreCogKV 1.0 — The Problem We Solve", color=HF_TEXT, fontsize=16, fontweight="bold")
    fig.text(
        0.03, 0.89,
        "Eliminating thinking-token tax & redundant structured-JSON prefill on hybrid sparse-attention LLMs (Mac Studio + DGX Spark RDMA)",
        color=HF_SUB, fontsize=10,
    )

    labels = ["Main Alone\n(Thinking)", "Text-Routed\nHybrid", "PreCogKV 1.0\n(Proj + Mapper)"]
    main_gpu = np.array([40.8, 30.0, 11.9])
    dec_map = np.array([0.0, 3.7, 11.1])
    ext_tool = np.array([13.0, 6.2, 10.5])
    y = np.arange(len(labels))

    _style_hf(ax1, axis="x")
    ax1.barh(y, main_gpu, height=0.48, color=C_HYB, label="Main GPU (prefill + gen)")
    ax1.barh(y, dec_map, left=main_gpu, height=0.48, color=C_PRECOG, label="Decider 4B + PreCogKV")
    ax1.barh(y, ext_tool, left=main_gpu + dec_map, height=0.48, color=C_EXT, label="External MCP API")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, color=HF_TEXT, fontsize=10, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Episode Wall-Clock Latency (seconds)", color=HF_SUB, fontsize=10)
    ax1.set_title("Live 23k-Token Episode (8,045-Tok Route JSON)", color=HF_TEXT, fontsize=11.5, fontweight="bold", pad=28)
    ax1.set_xlim(0, 84)

    annots = [
        "53.8s total\nMain 40.8s · 736 think tok",
        "39.9s total\nMain 30.0s · 40 think tok",
        "33.5s total (Main 11.9s · 3.43×!)\n7,784 JSON tok skipped · 0 think",
    ]
    for i, (t, txt) in enumerate(zip(main_gpu + dec_map + ext_tool, annots)):
        col = "#059669" if i == 2 else HF_SUB
        ax1.text(t + 1.2, i, txt, va="center", color=col, fontsize=8.8, fontweight="bold" if i == 2 else "normal")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=False, labelcolor=HF_SUB, fontsize=8.8)

    metrics = ["Main GPU\nTime (s)", "Compute\n(no ext API)", "Total Wall\nClock (s)", "Think Tokens\n(÷10)"]
    v_think = [32.61, 32.6, 40.23, 42.0]
    v_text = [20.21, 23.0, 27.60, 12.0]
    v_precog = [10.24, 15.5, 23.54, 3.6]

    x = np.arange(len(metrics))
    w = 0.25
    _style_hf(ax2, axis="y")
    b1 = ax2.bar(x - w, v_think, width=w, color=C_BASE, label="Main Alone (Thinking)")
    b2 = ax2.bar(x, v_text, width=w, color=C_HYB, label="Text-Routed Hybrid")
    b3 = ax2.bar(x + w, v_precog, width=w, color=C_PRECOG, label="PreCogKV 1.0 (5/7 mapped)")

    for bars, col in ((b1, "#64748B"), (b2, "#2563EB"), (b3, "#059669")):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", color=col, fontsize=8.8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, color=HF_TEXT, fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Seconds  (or Think Tokens ÷ 10)", color=HF_SUB, fontsize=10)
    ax2.set_title("7-Scenario Live RDMA Cluster A/B (7/7 = 100%)", color=HF_TEXT, fontsize=11.5, fontweight="bold", pad=28)
    ax2.set_ylim(0, 50)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=False, labelcolor=HF_SUB, fontsize=8.8)

    ax2.annotate("3.18× less GPU", xy=(0 + w, 13.8), xytext=(0.28, 25.5),
                 ha="center", color="#059669", fontsize=8.8, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))
    ax2.annotate("11.7× less think", xy=(3 + w, 7.2), xytext=(3.05, 22.5),
                 ha="center", color="#059669", fontsize=8.8, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))

    fig.savefig(out_path, facecolor=HF_BG, dpi=180)
    plt.close(fig)
    print(f"Saved HF-style Problem/Solution chart: {out_path}")


def generate_offline_verification_chart(out_path: Path) -> None:
    """Standard HuggingFace light-mode verification chart."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.4), dpi=180, facecolor=HF_BG)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.80, bottom=0.14, wspace=0.66)

    fig.text(0.03, 0.93, "PreCogKV 1.0 — Real llama-server Q4_K_XL Verification (q8_0 KV)", color=HF_TEXT, fontsize=15.5, fontweight="bold")
    fig.text(
        0.03, 0.88,
        "Measured end-to-end on Apple Silicon M2 Ultra llama-server  ·  0 GB kNN  ·  0 text directives  ·  0 GDN mutation on Projector",
        color=HF_SUB, fontsize=10,
    )

    cats = [
        "call_tool_nat (159)", "call_tool_cf (60)", "zeroshot_nat (12)",
        "zeroshot_cf (12)", "no_tool_after_tool (57)", "no_tool_direct (23)", "no_tool_cf (20)",
    ]
    accs = [100.0, 98.33, 100.0, 100.0, 100.0, 100.0, 100.0]
    counts = ["159/159", "59/60", "12/12", "12/12", "57/57", "23/23", "20/20"]
    y1 = np.arange(len(cats))
    _style_hf(ax1, axis="x")
    colors1 = [C_PRECOG if a == 100.0 else C_HYB for a in accs]
    ax1.barh(y1, accs, height=0.55, color=colors1)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(cats, color=HF_TEXT, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 144)
    ax1.set_xlabel("Exact Match Accuracy (%)", color=HF_SUB, fontsize=9.8)
    ax1.set_title("Steering Projector 1.0  ·  342/343 (99.71%) · 26.9ms", color="#059669", fontsize=11, fontweight="bold", pad=10)
    for i, (a, c) in enumerate(zip(accs, counts)):
        ax1.text(a + 2.0, i, f"{a:.1f}% ({c})", va="center", color=HF_TEXT, fontsize=9, fontweight="bold")

    suites = [
        "12 Unseen Struct Domains\n(EN+RU JSON/SQL/CSV/MD/Log)",
        "Held-out JSON Stress\n(270 VAL + 61 lost + 30 ctrl)",
        "Combined Mapper Total\n(0 GB kNN · tail=256)",
        "Format Gate: Struct → MAP\n(12 unseen domains)",
        "Format Gate: Prose → BYPASS\n(4 unseen prose domains)",
    ]
    accs2 = [100.0, 99.72, 99.79, 100.0, 100.0]
    cnts2 = ["118/118", "360/361", "478/479", "118/118", "40/40"]
    y2 = np.arange(len(suites))
    _style_hf(ax2, axis="x")
    colors2 = [C_PRECOG, C_HYB, C_PRECOG, C_AMBER, "#8B5CF6"]
    ax2.barh(y2, accs2, height=0.55, color=colors2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(suites, color=HF_TEXT, fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 144)
    ax2.set_xlabel("Exact Match / Gate Accuracy (%)", color=HF_SUB, fontsize=9.8)
    ax2.set_title("Structured Mapper 1.0 (99.79%) & Format Gate (100%)", color="#2563EB", fontsize=11, fontweight="bold", pad=10)
    for i, (a, c) in enumerate(zip(accs2, cnts2)):
        ax2.text(a + 2.0, i, f"{a:.2f}% ({c})", va="center", color=HF_TEXT, fontsize=9, fontweight="bold")

    fig.savefig(out_path, facecolor=HF_BG, dpi=180)
    plt.close(fig)
    print(f"Saved HF-style Offline Verification chart: {out_path}")


def generate_benchmark_250_chart(summary_path: Path, out_path: Path) -> None:
    """Standard HuggingFace light-mode 250-task 8-track release benchmark chart."""
    if not summary_path.exists():
        print("summary.json not ready yet; skipping chart_benchmark_250.png for now.")
        return
    stats = json.loads(summary_path.read_text())
    bt, ov = stats["by_track"], stats["overall"]

    order = [
        ("mcp_single", "1. Live MCP\nSingle-Tool"),
        ("mcp_chain", "2. Live MCP\nMulti-Step"),
        ("struct_extract", "3. Long Struct\nData (12 dom)"),
        ("prose_rag", "4. Long Prose\nRAG (Gate)"),
        ("direct_reason", "5. Pure Non-Tool\nReasoning"),
        ("zeroshot_tools", "6. Zero-Shot\nNew Tools"),
        ("loop_stop", "7. Anti-Loop\nStop Safe"),
        ("adversarial", "8. Prompt-Inj\n& Edge"),
    ]

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15.0, 9.2), dpi=180, facecolor=HF_BG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.81, bottom=0.09, hspace=0.46)

    n_done = ov["swat_v21_mapper"]["n"]
    skip_tok = ov["swat_v21_mapper"].get("skipped", 0)
    fig.text(0.03, 0.948, f"PreCogKV 1.0 — Live Cluster Release Benchmark (N={n_done} Tasks · 8 Tracks · Mac+Spark RDMA)", color=HF_TEXT, fontsize=15, fontweight="bold")
    fig.text(
        0.03, 0.912,
        f"Interleaved 3-mode live comparison  ·  PreCogKV skipped {skip_tok:,} prefill tokens  ·  0 GB kNN  ·  Real MCP servers + OOD EN/RU suites",
        color=HF_SUB, fontsize=10,
    )

    x = np.arange(len(order))
    w = 0.26
    labels = [lbl for _, lbl in order]

    def acc(m):
        return [100.0 * bt[k][m]["ok"] / max(1, bt[k][m]["n"]) for k, _ in order]

    _style_hf(ax1, axis="y")
    ax1.bar(x - w, acc("main_think"), width=w, color=C_BASE, label="Main Alone (Thinking)")
    ax1.bar(x, acc("decider_main_text"), width=w, color=C_HYB, label="Text-Routed Hybrid")
    b3 = ax1.bar(x + w, acc("swat_v21_mapper"), width=w, color=C_PRECOG, label="PreCogKV 1.0")
    for bar in b3:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", color="#059669", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=HF_TEXT, fontsize=9.2)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Pass Rate (%)", color=HF_SUB, fontsize=10)
    ax1.set_title("Accuracy Across All 8 Tracks (%)", color=HF_TEXT, fontsize=11.5, fontweight="bold", pad=28)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, labelcolor=HF_SUB, fontsize=9.2)

    def cmp(m):
        return [bt[k][m]["comp"] / max(1, bt[k][m]["n"]) for k, _ in order]

    _style_hf(ax2, axis="y")
    c_th, c_tx, c_sw = cmp("main_think"), cmp("decider_main_text"), cmp("swat_v21_mapper")
    ax2.bar(x - w, c_th, width=w, color=C_BASE, label="Main Alone (Thinking)")
    ax2.bar(x, c_tx, width=w, color=C_HYB, label="Text-Routed Hybrid")
    b3c = ax2.bar(x + w, c_sw, width=w, color=C_PRECOG, label="PreCogKV 1.0")
    for i, bar in enumerate(b3c):
        h = bar.get_height()
        spd = c_th[i] / max(0.01, h)
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}s\n({spd:.2f}×)", ha="center", va="bottom", color="#059669", fontsize=8.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, color=HF_TEXT, fontsize=9.2)
    ax2.set_ylabel("Avg Compute (seconds)", color=HF_SUB, fontsize=10)
    ax2.set_ylim(0, max(max(c_th), max(c_tx), max(c_sw)) * 1.26)
    ax2.set_title("Average Compute Time per Task (Excluding External Internet API Latency)", color=HF_TEXT, fontsize=11.5, fontweight="bold", pad=10)

    fig.savefig(out_path, facecolor=HF_BG, dpi=180)
    plt.close(fig)
    print(f"Saved HF-style 250-task Benchmark chart: {out_path}")


def main():
    generate_problem_solution_chart(GH_ASSETS / "chart_problem_solution.png")
    generate_offline_verification_chart(GH_ASSETS / "chart_offline_verification.png")
    generate_benchmark_250_chart(SUMMARY_JSON, GH_ASSETS / "chart_benchmark_250.png")
    for f in GH_ASSETS.iterdir():
        if f.is_file():
            if HF_ASSETS.exists():
                shutil.copy2(f, HF_ASSETS / f.name)
            if ART_ASSETS is not None and ART_ASSETS.exists():
                shutil.copy2(f, ART_ASSETS / f.name)
    print("Synced HF-style charts to GitHub and HuggingFace assets!")


if __name__ == "__main__":
    main()
