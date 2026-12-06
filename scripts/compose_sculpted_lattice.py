#!/usr/bin/env python3
"""Compose the flagship PreCogKV 1.0 Hero Animation (Style 1 · Casual Desk-Buddy Robots):
Pure Black & White 5px Halftone Dot-Lattice Art GIF (0xSero/ascii-art style) with soft 3D ceramic shading
and expressive animated robot faces:
  - Far Left: Minimalist rim-lit User Avatar sending the prompt into both lanes
  - Top Lane (Standard LLM): Lone Desk-Buddy Main Bot slowly reading & thinking every time
  - Bottom Lane (PreCogKV 1.0): Cute Bobble-Antenna Decider 4B + Desk-Buddy Main Bot
      * Scenario 1 (Familiar prompt · High Confidence): Decider flashes happy '^ ^' eyes & lights up its
        antenna -> fires a silent 3-lane KV wave straight into Main -> Main smiles & answers INSTANTLY!
      * Scenario 2 (Unfamiliar prompt · Low Confidence): Decider dims with curious raised-brow expression
        and steps back silently -> Main switches to focused studying eyes ('...') & resolves safely on its own!
"""
from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_DIR = Path(__file__).resolve().parents[1]
GH_GIF = REPO_DIR / "assets/precog_kv_lattice.gif"
HF_GIF = REPO_DIR.parent / "PreCogKV-v1.0-Decider4B-Qwen38/assets/precog_kv_lattice.gif"
ART_GIF = Path(os.environ["PRECOG_ART_GIF"]) if "PRECOG_ART_GIF" in os.environ else None
SCR = Path(os.environ.get("PRECOG_SCRATCH_DIR", "/tmp/precog_kv_preview"))


def load_font(size: int):
    for p in ("/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Courier New.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def sstep(a: float, b: float, x: float) -> float:
    u = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return u * u * (3.0 - 2.0 * u)


def crop_tight(gray: np.ndarray, thresh: int = 12, pad: int = 4) -> np.ndarray:
    mask = gray > thresh
    if not mask.any():
        return gray
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(gray.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(gray.shape[1], int(xs.max()) + pad + 1)
    return gray[y0:y1, x0:x1]


def shade_mask(mask_img: Image.Image, light=(0.65, -0.58), base=0.14, diff=0.86, rim=0.26) -> np.ndarray:
    """Turn a smooth anti-aliased silhouette into a studio-lit 3D matte ceramic surface."""
    a = np.asarray(mask_img, dtype=np.float32) / 255.0
    h1 = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(12)), dtype=np.float32) / 255.0
    h2 = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(28)), dtype=np.float32) / 255.0
    h3 = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(52)), dtype=np.float32) / 255.0
    height = 0.25 * h1 + 0.35 * h2 + 0.40 * h3
    gy, gx = np.gradient(height)
    scale = 34.0
    nx, ny = -gx * scale, -gy * scale
    nz = np.sqrt(np.maximum(0.06, 1.0 - np.clip(nx * nx + ny * ny, 0.0, 0.94)))
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    lx, ly, lz = light[0], light[1], 0.52
    ll = np.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / ll, ly / ll, lz / ll
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    fresnel = np.clip(1.0 - nz, 0.0, 1.0) ** 2.2

    H, W = a.shape
    uu = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    vv = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    dir_grad = np.clip(0.56 + 0.34 * uu - 0.34 * vv, 0.28, 1.0)
    return np.clip((base + diff * (ndotl ** 1.12)) * dir_grad + rim * fresnel, 0.0, 1.0) * (a > 0.15)


def make_deskbuddy_sprite(role: str = "decider", mood: str = "idle", size: int = 320) -> np.ndarray:
    """Style 1 Casual Desk-Buddy (Cozmo/Vector) with studio-lit 3D halftone ceramic body and expressive face."""
    S = size
    m = Image.new("L", (S, S), 0)
    dr = ImageDraw.Draw(m)

    if role == "decider":
        # Cute bobble antenna
        dr.line((S * 0.50, S * 0.13, S * 0.50, S * 0.27), fill=255, width=10)
        dr.ellipse((S * 0.435, S * 0.055, S * 0.565, S * 0.185), fill=255)
        # Cute side ear nubs
        dr.rounded_rectangle((S * 0.14, S * 0.38, S * 0.25, S * 0.56), radius=14, fill=255)
        dr.rounded_rectangle((S * 0.75, S * 0.38, S * 0.86, S * 0.56), radius=14, fill=255)
        # Friendly rounded-square head
        dr.rounded_rectangle((S * 0.21, S * 0.24, S * 0.79, S * 0.68), radius=46, fill=255)
        # Compact rounded body
        dr.rounded_rectangle((S * 0.31, S * 0.71, S * 0.69, S * 0.92), radius=34, fill=255)
        visor_box = (S * 0.28, S * 0.33, S * 0.72, S * 0.59)
        vr = 28
    else:
        # Larger cozy Studio Companion Main Bot
        dr.rounded_rectangle((S * 0.12, S * 0.34, S * 0.21, S * 0.54), radius=14, fill=255)
        dr.rounded_rectangle((S * 0.79, S * 0.34, S * 0.88, S * 0.54), radius=14, fill=255)
        dr.rounded_rectangle((S * 0.17, S * 0.18, S * 0.83, S * 0.66), radius=56, fill=255)
        dr.rounded_rectangle((S * 0.22, S * 0.69, S * 0.78, S * 0.94), radius=44, fill=255)
        visor_box = (S * 0.24, S * 0.27, S * 0.76, S * 0.57)
        vr = 34

    lum = shade_mask(m)

    # Dark glossy visor screen
    v_im = Image.new("L", (S, S), 0)
    ImageDraw.Draw(v_im).rounded_rectangle(visor_box, radius=vr, fill=255)
    vm = np.asarray(v_im, dtype=np.float32) / 255.0
    lum = np.where(vm > 0.5, 0.04, lum)

    # Bright crisp animated facial expression inside visor
    e_im = Image.new("L", (S, S), 0)
    edr = ImageDraw.Draw(e_im)
    vx0, vy0, vx1, vy1 = visor_box
    cx, cy = (vx0 + vx1) / 2, (vy0 + vy1) / 2
    dx = (vx1 - vx0) * 0.23

    if mood == "happy":
        if role == "decider":
            # Joyful confident '^ ^' eyes + glowing antenna tip!
            for ex in (cx - dx, cx + dx):
                edr.arc((ex - 20, cy - 17, ex + 20, cy + 21), start=195, end=345, fill=255, width=12)
            edr.ellipse((S * 0.445, S * 0.065, S * 0.555, S * 0.175), fill=255)
        else:
            # Bright wide-awake friendly pill eyes + warm smile!
            for ex in (cx - dx, cx + dx):
                edr.rounded_rectangle((ex - 15, cy - 22, ex + 15, cy + 14), radius=14, fill=255)
            edr.arc((cx - 19, cy + 8, cx + 19, cy + 31), start=20, end=160, fill=255, width=7)
    elif mood == "unsure":
        # Curious unsure face (one big eye + one squinted eye)
        edr.ellipse((cx - dx - 14, cy - 14, cx - dx + 14, cy + 14), fill=255)
        edr.rounded_rectangle((cx + dx - 15, cy - 5, cx + dx + 15, cy + 7), radius=5, fill=255)
    elif mood.startswith("study"):
        # Focused calm studying eyes + animated 3 dots (cycles which dot glows brightest!)
        phase = int(mood[-1]) if mood[-1].isdigit() else 0
        for ex in (cx - dx, cx + dx):
            edr.rounded_rectangle((ex - 16, cy - 15, ex + 16, cy + 2), radius=8, fill=255)
        for idx, k in enumerate((-1, 0, 1)):
            rad = 7 if idx == phase else 4
            val = 255 if idx == phase else 155
            edr.ellipse((cx + k * 21 - rad, cy + 20 - rad, cx + k * 21 + rad, cy + 20 + rad), fill=val)
    else:
        # Calm neutral attentive eyes (idle / listening)
        for ex in (cx - dx, cx + dx):
            edr.rounded_rectangle((ex - 13, cy - 15, ex + 13, cy + 13), radius=11, fill=235)

    em = np.asarray(e_im, dtype=np.float32) / 255.0
    lum = np.maximum(lum, em)
    return lum


def make_user_bust_sprite(size: int = 256) -> np.ndarray:
    """Clean minimalist Human User avatar (head + smooth shoulders on #000000)."""
    u = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    v = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    U, V = np.meshgrid(u, v)

    r_head = np.sqrt(U * U + (V + 0.34) ** 2)
    head_mask = np.clip((0.32 - r_head) / 0.04, 0.0, 1.0)
    hnx = np.clip(U / 0.32, -1.0, 1.0)
    hny = np.clip(-(V + 0.34) / 0.32, -1.0, 1.0)
    hnz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, hnx * hnx + hny * hny)))
    head_lum = head_mask * (0.42 + 0.58 * np.clip(0.45 * hnx + 0.45 * hny + 0.78 * hnz, 0.0, 1.0))

    r_sh = np.sqrt((U / 0.66) ** 2 + ((V - 0.76) / 0.70) ** 2)
    sh_mask = np.clip((1.0 - r_sh) / 0.06, 0.0, 1.0) * np.clip((0.72 - V) / 0.08, 0.0, 1.0)
    sh_mask *= np.clip((r_head - 0.36) / 0.05, 0.0, 1.0)
    sh_lum = sh_mask * (0.38 + 0.56 * np.clip(0.42 * (U / 0.66) + 0.55 * (1.0 - np.abs(U) / 0.72) + 0.35 * (0.72 - V), 0.0, 1.0))

    lum = np.maximum(head_lum, sh_lum)
    return crop_tight((np.clip(lum, 0.0, 1.0) * 255).astype(np.uint8), thresh=10, pad=4).astype(np.float32) / 255.0


def stamp_sprite(
    canvas: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    sprite: np.ndarray,
    cx: float,
    cy: float,
    target_h: float,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    sh, sw = sprite.shape
    target_w = target_h * (sw / max(1.0, sh))
    x0, x1 = cx - target_w / 2.0, cx + target_w / 2.0
    y0, y1 = cy - target_h / 2.0, cy + target_h / 2.0

    ix = np.where((xs >= x0) & (xs <= x1))[0]
    iy = np.where((ys >= y0) & (ys <= y1))[0]
    mask = np.zeros_like(canvas, dtype=np.float32)
    if len(ix) > 0 and len(iy) > 0:
        im_s = Image.fromarray((np.clip(sprite, 0, 1) * 255).astype(np.uint8))
        im_r = im_s.resize((len(ix), len(iy)), Image.Resampling.LANCZOS)
        mask[np.ix_(iy, ix)] = np.asarray(im_r, dtype=np.float32) / 255.0
    return mask, (x0, y0, x1, y1)


def compose_gif() -> None:
    W, H, STEP = 980, 540, 5
    xs = np.arange(10, W - 8, STEP, dtype=np.float32)
    ys = np.arange(44, H - 34, STEP, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    base = np.zeros_like(XX, dtype=np.float32)

    UX, UY = 74.0, 274.0
    TOP_Y, BOT_Y = 164.0, 392.0
    DEC_X, MAIN_X = 324.0, 620.0

    u_sp = make_user_bust_sprite(256)
    user_field, _ = stamp_sprite(base, xs, ys, u_sp, UX, UY, target_h=94.0)
    D_u = np.sqrt((XX - UX) ** 2 + (YY - UY) ** 2)
    u_ring = np.exp(-((D_u - 56.0) ** 2) / (2.0 * 2.2 ** 2)) * 0.42

    # Pre-stamp all expressive Desk-Buddy moods onto the 5px lattice for ultra-fast crisp animation!
    dec_idle, d_box = stamp_sprite(base, xs, ys, make_deskbuddy_sprite("decider", "idle"), DEC_X, BOT_Y + 2.0, target_h=126.0)
    dec_happy, _ = stamp_sprite(base, xs, ys, make_deskbuddy_sprite("decider", "happy"), DEC_X, BOT_Y + 2.0, target_h=126.0)
    dec_unsure, _ = stamp_sprite(base, xs, ys, make_deskbuddy_sprite("decider", "unsure"), DEC_X, BOT_Y + 2.0, target_h=126.0)

    tm_idle, tm_box = stamp_sprite(base, xs, ys, make_deskbuddy_sprite("main", "idle"), MAIN_X, TOP_Y, target_h=152.0)
    tm_happy, _ = stamp_sprite(base, xs, ys, make_deskbuddy_sprite("main", "happy"), MAIN_X, TOP_Y, target_h=152.0)
    tm_study = [stamp_sprite(base, xs, ys, make_deskbuddy_sprite("main", f"study{k}"), MAIN_X, TOP_Y, target_h=152.0)[0] for k in range(3)]

    bm_idle, bm_box = stamp_sprite(base, xs, ys, make_deskbuddy_sprite("main", "idle"), MAIN_X, BOT_Y, target_h=152.0)
    bm_happy, _ = stamp_sprite(base, xs, ys, make_deskbuddy_sprite("main", "happy"), MAIN_X, BOT_Y, target_h=152.0)
    bm_study = [stamp_sprite(base, xs, ys, make_deskbuddy_sprite("main", f"study{k}"), MAIN_X, BOT_Y, target_h=152.0)[0] for k in range(3)]

    D_bm = np.sqrt((XX - MAIN_X) ** 2 + (YY - BOT_Y) ** 2)
    D_dec = np.sqrt((XX - DEC_X) ** 2 + (YY - BOT_Y) ** 2)

    f_h, f_m, f_s = load_font(15), load_font(11), load_font(10)

    B1, B2 = 60, 54
    TOTAL = B1 + B2
    frames = []
    previews = {18, 38, B1 + 26, B1 + 46}

    def track_y_top(x):
        s = np.clip((x - 122.0) / 118.0, 0.0, 1.0)
        return UY + (TOP_Y - UY) * (s * s * (3 - 2 * s))

    def track_y_bot(x):
        s = np.clip((x - 122.0) / 118.0, 0.0, 1.0)
        return UY + (BOT_Y - UY) * (s * s * (3 - 2 * s))

    tr_top = (XX >= 122) & (XX <= tm_box[0] - 8) & (np.abs(YY - track_y_top(XX)) < 2.6)
    tr_bot = (XX >= 122) & (XX <= d_box[0] - 8) & (np.abs(YY - track_y_bot(XX)) < 2.6)

    for fi in range(TOTAL):
        b1 = fi < B1
        u = (fi / B1) if b1 else ((fi - B1) / B2)
        env = sstep(0.0, 0.08, u) * (1.0 - sstep(0.93, 1.0, u))
        dot_phase = (fi // 5) % 3

        I = np.full_like(XX, 0.042)
        I = np.maximum(I, np.where((XX >= 166) & (np.abs(YY - 274.0) < 2.5), 0.16, 0.0))
        I = np.maximum(I, np.where(tr_top | tr_bot, 0.13, 0.0))

        # User avatar + ring
        u_gain = 0.72 + 0.28 * sstep(0.0, 0.14, u) * (1.0 - 0.42 * sstep(0.24, 0.48, u))
        I = np.maximum(I, user_field * u_gain)
        I = np.maximum(I, u_ring * (0.65 + 0.35 * u_gain))

        # Prompt pulses leaving User simultaneously into both tracks
        if u <= 0.32:
            p_t = min(1.0, u / 0.24)
            p_env = sstep(0.0, 0.05, u) * (1.0 - sstep(0.22, 0.30, u))
            px_t = 122.0 + p_t * ((tm_box[0] - 6.0) - 122.0)
            py_t = float(track_y_top(px_t))
            pkt_t = np.exp(-((XX - px_t) ** 2 + (YY - py_t) ** 2) / (2 * 9.5 ** 2))

            p_b = min(1.0, u / 0.14)
            px_b = 122.0 + p_b * ((d_box[0] - 6.0) - 122.0)
            py_b = float(track_y_bot(px_b))
            pkt_b = np.exp(-((XX - px_b) ** 2 + (YY - py_b) ** 2) / (2 * 9.5 ** 2)) * (1.0 - sstep(0.14, 0.20, u))
            I = np.maximum(I, np.where(XX >= 118, np.clip((pkt_t + pkt_b) * p_env * 0.98, 0, 1), 0.0))

        if b1:
            # ── SCENARIO 1: FAMILIAR PROMPT (HIGH CONFIDENCE -> INSTANT KV PREMONITION!) ──
            # Top Desk-Buddy (Lone Standard LLM): slowly studying with animated '...' eyes
            t_th = sstep(0.20, 0.30, u) * (1.0 - sstep(0.82, 0.92, u))
            t_ok = sstep(0.82, 0.90, u)
            top_sprite = tm_happy if u >= 0.82 else (tm_study[dot_phase] if u >= 0.20 else tm_idle)
            I = np.maximum(I, top_sprite * (0.52 + 0.22 * t_th + 0.44 * t_ok))

            bar_x0 = tm_box[2] + 22.0
            bar_x = bar_x0 + min(1.0, max(0.0, (u - 0.20) / 0.62)) * 165.0
            bar_m = (XX >= bar_x0) & (XX <= bar_x) & (np.abs(YY - (TOP_Y + 10)) < 4.5) & (u >= 0.20) & (u < 0.84)
            I = np.maximum(I, np.where(bar_m, 0.44, 0.0))
            if u >= 0.80:
                ox = (tm_box[2] + 14) + ((u - 0.80) / 0.20) * 205.0
                om = (XX >= tm_box[2] + 12) & (np.abs(YY - (TOP_Y + 10)) < 16)
                I = np.maximum(I, np.where(om, 0.96 * np.exp(-((XX - ox) ** 2) / (2 * 20.0 ** 2)) * np.exp(-((YY - (TOP_Y + 10)) ** 2) / (2 * 7.5 ** 2)), 0.0))

            # Bottom Decider Desk-Buddy: flashes happy '^ ^' eyes & glowing antenna ping on 99% lock!
            dg = sstep(0.10, 0.18, u) * (1.0 - 0.36 * sstep(0.42, 0.72, u))
            dec_sp = dec_happy if u >= 0.12 else dec_idle
            I = np.maximum(I, dec_sp * (0.55 + 0.45 * dg))
            if 0.10 <= u <= 0.36:
                r_ping = ((u - 0.10) / 0.26) * 74.0
                I = np.maximum(I, 0.54 * np.exp(-((D_dec - r_ping) ** 2) / (2 * 4.5 ** 2)) * (1.0 - (u - 0.10) / 0.26))

            # Silent 3-lane parallel KV wave shooting straight from Decider -> Main!
            if 0.15 <= u <= 0.43:
                kp = (u - 0.15) / 0.22
                kx = (d_box[2] - 4) + kp * ((bm_box[0] + 24) - (d_box[2] - 4))
                lanes = (np.abs(YY - (BOT_Y - 18)) < 3.2) | (np.abs(YY - BOT_Y) < 3.2) | (np.abs(YY - (BOT_Y + 18)) < 3.2)
                km = (XX >= d_box[2] - 6) & (XX <= bm_box[0] + 34) & lanes
                kw = np.exp(-((XX - kx) ** 2) / (2 * 22.0 ** 2)) * (1.0 - sstep(0.36, 0.43, u))
                I = np.maximum(I, np.where(km, 1.0 * kw, 0.0))

            # Bottom Main Desk-Buddy: lights up happy smiling eyes INSTANTLY on KV arrival!
            b_ign = sstep(0.30, 0.38, u) * (1.0 - 0.20 * sstep(0.80, 1.0, u))
            bot_sp = bm_happy if u >= 0.32 else bm_idle
            I = np.maximum(I, bot_sp * (0.52 + 0.48 * b_ign))
            if 0.30 <= u <= 0.54:
                r_kv = ((u - 0.30) / 0.24) * 86.0
                kv_ring = np.exp(-((D_bm - r_kv) ** 2) / (2 * 5.0 ** 2)) * (1.0 - (u - 0.30) / 0.24)
                I = np.maximum(I, kv_ring * 0.46)

            # INSTANT answer beam shoots out at u = 0.34!
            if u >= 0.34:
                ou = min(1.0, (u - 0.34) / 0.28)
                ox = (bm_box[2] + 14) + ou * 205.0
                om = (XX >= bm_box[2] + 12) & (np.abs(YY - (BOT_Y + 10)) < 18)
                ob = np.exp(-((XX - ox) ** 2) / (2 * 24.0 ** 2)) * np.exp(-((YY - (BOT_Y + 10)) ** 2) / (2 * 8.0 ** 2))
                I = np.maximum(I, np.where(om, 0.98 * ob * (1.0 - sstep(0.58, 0.70, u)), 0.0))
                if u >= 0.54:
                    done_bar = (XX >= bm_box[2] + 22) & (XX <= 944) & (np.abs(YY - (BOT_Y + 10)) < 5.2)
                    I = np.maximum(I, np.where(done_bar, 0.54 + 0.34 * math.sin(fi * 0.38), 0.0))

            hdr_sub = "SCENARIO 1  ·  FAMILIAR PROMPT  ('Weather in Berlin?')  —  HIGH CONFIDENCE"
            usr_lbl = "USER PROMPT"
            top_st = "reading + thinking..." if u < 0.82 else "answered (late)"
            dec_st = "DECIDER 4B · 99%"
            gap_st = "KV -> memory"
            bot_st = "ready..." if u < 0.34 else "INSTANT!  (0 think · 3x faster)"
        else:
            # ── SCENARIO 2: UNFAMILIAR PROMPT ('Wait, what is this?') -> DECIDER STEPS BACK, MAIN STUDIES! ──
            I = np.maximum(I, tm_study[dot_phase] * 0.34)

            # Decider dims gently with cute curious unsure expression
            d_hes = sstep(0.10, 0.22, u) * (1.0 - sstep(0.36, 0.58, u))
            I = np.maximum(I, dec_unsure * (0.30 + 0.28 * d_hes))

            # Sparse dotted silence across the gap
            gap = (XX >= d_box[2] + 12) & (XX <= bm_box[0] - 12) & (np.abs(YY - BOT_Y) < 2.4) & (((XX // STEP).astype(int) % 4) == 0)
            I = np.maximum(I, np.where(gap, 0.14, 0.0))

            # Bottom Main Desk-Buddy: pauses with focused studying '...' face + gentle thinking aura!
            b_th = sstep(0.20, 0.34, u) * (1.0 - sstep(0.76, 0.88, u))
            b_ok = sstep(0.74, 0.86, u)
            bot_sp = bm_happy if u >= 0.76 else (bm_study[dot_phase] if u >= 0.20 else bm_idle)
            I = np.maximum(I, bot_sp * (0.48 + 0.42 * b_th + 0.52 * b_ok))
            halo = np.exp(-((D_bm - (86.0 + 6.0 * math.sin(fi * 0.28))) ** 2) / (2 * 3.2 ** 2)) * 0.42 * b_th
            I = np.maximum(I, halo)

            if u >= 0.76:
                ox = (bm_box[2] + 14) + ((u - 0.76) / 0.24) * 205.0
                om = (XX >= bm_box[2] + 12) & (np.abs(YY - (BOT_Y + 10)) < 16)
                I = np.maximum(I, np.where(om, 0.96 * np.exp(-((XX - ox) ** 2) / (2 * 22.0 ** 2)) * np.exp(-((YY - (BOT_Y + 10)) ** 2) / (2 * 7.5 ** 2)), 0.0))

            hdr_sub = "SCENARIO 2  ·  UNFAMILIAR PROMPT  ('Wait, what is this?')  —  LOW CONFIDENCE"
            usr_lbl = "NEW PROMPT (?)"
            top_st = "thinks every time"
            dec_st = "DECIDER · unsure (?)"
            gap_st = "steps back"
            bot_st = "pauses & studies on its own..." if u < 0.76 else "resolved safely!"

        # Render pure B&W 5px halftone Dot-Lattice Art!
        img = Image.new("L", (W, H), 5)
        dr = ImageDraw.Draw(img)
        ny, nx = I.shape
        for iy in range(ny):
            py = float(ys[iy])
            row = I[iy]
            for ix in range(nx):
                v = float(row[ix])
                if v < 0.038:
                    continue
                px = float(xs[ix])
                r = 0.38 + 1.98 * (v ** 0.85)
                lum = int(16 + 239 * (v ** 0.78))
                dr.ellipse((px - r, py - r, px + r, py + r), fill=lum)

        def pill(x, y, txt, fg=238):
            bb = dr.textbbox((0, 0), txt, font=f_s)
            dr.rectangle((x - 4, y - 2, x + (bb[2] - bb[0]) + 4, y + (bb[3] - bb[1]) + 2), fill=5)
            dr.text((x, y), txt, fill=fg, font=f_s)

        dr.text((18, 13), "PRECOG-KV 1.0", fill=245, font=f_h)
        dr.text((164, 16), hdr_sub, fill=int(105 + 115 * env), font=f_m)

        pill(32, 344, usr_lbl, 225)
        pill(216, 56, "STANDARD LLM  (1 lone model)", 165)
        pill(582, 60, "MAIN MODEL", 175)
        pill(726, 136, top_st, 155)

        pill(216, 286, "PRECOG-KV 1.0  (fast intuition + deep thinker)", 245)
        pill(268, 468, dec_st, 238 if b1 else 135)
        pill(424, 356, gap_st, 238 if b1 else 120)
        pill(582, 292, "MAIN MODEL", 245)
        pill(726, 368, bot_st, 245)

        dr.text((18, H - 22), "Confident -> silent KV premonition (no text, 0 think)   ·   Unsure -> steps back, Main studies on its own", fill=130, font=f_s)

        if fi in previews and SCR.exists():
            img.save(SCR / f"deskbuddy_f{fi:03d}.png")
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=32))

    GH_GIF.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(GH_GIF, save_all=True, append_images=frames[1:], duration=62, loop=0, optimize=True)
    if HF_GIF.parent.exists():
        shutil.copy2(GH_GIF, HF_GIF)
    if ART_GIF is not None and ART_GIF.parent.exists():
        shutil.copy2(GH_GIF, ART_GIF)
    print(f"Saved Style 1 Desk-Buddy B&W Dot-Lattice GIF: {GH_GIF} ({GH_GIF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    compose_gif()
