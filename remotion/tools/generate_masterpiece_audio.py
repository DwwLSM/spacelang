#!/usr/bin/env python3
"""Deterministic procedural cinema soundscape generator for SpaceLangMasterpiece.

Synthesizes a 165-second (4,950-frame @ 30 fps) lush stereo ambient synth score
paired with frame-accurate transition swells, laser decode chimes, turbine energy
pulses, and the Act 09 SHA-256 fixed-point harmonic resolution chord.

Uses Python standard library only (zero third-party licensing dependencies).
"""

from __future__ import annotations

import array
import math
from pathlib import Path
import struct
import subprocess
import sys
import wave

SAMPLE_RATE = 44100
DURATION_SEC = 165.0
NUM_SAMPLES = int(SAMPLE_RATE * DURATION_SEC)

# Exact Act start times in seconds matching remotion/src/Masterpiece/script.ts
ACT_STARTS_SEC = [
    0.0,    # Act 01 Cold Open (15s)
    15.0,   # Act 02 Architecture (17s)
    32.0,   # Act 03 Core IR v1 (17s)
    49.0,   # Act 04 Optional .py (16s)
    65.0,   # Act 05 C++17 Engine 114.7x (20s)
    85.0,   # Act 06 OPT_SP Studio (18s)
    103.0,  # Act 07 AI + Differential Proof (17s)
    120.0,  # Act 08 Security Fortress (16s)
    136.0,  # Act 09 Self-Hosting Ouroboros (18s)
    154.0,  # Act 10 Finale (11s)
]

# Lush cinematic harmonic progression (Hz): warm modern ambient chords per Act
ACT_CHORDS: list[tuple[float, ...]] = [
    (73.42, 146.83, 220.00, 261.63, 329.63),  # Act 01: Dm9 (mysterious cosmic open)
    (58.27, 116.54, 174.61, 220.00, 293.66),  # Act 02: Bbmaj7 (expansive architecture)
    (65.41, 130.81, 196.00, 246.94, 293.66),  # Act 03: Cadd9 (wire compression clarity)
    (87.31, 174.61, 220.00, 261.63, 329.63),  # Act 04: Fmaj7 (expressive warmth)
    (73.42, 146.83, 220.00, 293.66, 349.23),  # Act 05: Dm11 (high-energy C++ turbine)
    (98.00, 196.00, 233.08, 293.66, 349.23),  # Act 06: Gm7 (sleek studio focus)
    (110.00, 220.00, 261.63, 329.63, 392.00), # Act 07: Am7 (AI + proof tension)
    (58.27, 116.54, 174.61, 261.63, 349.23),  # Act 08: Bbadd9 (fortress solidity)
    (73.42, 146.83, 220.00, 293.66, 369.99),  # Act 09: Dmaj9 (triumphant fixed point!)
    (73.42, 146.83, 220.00, 293.66, 329.63),  # Act 10: Dsus2 (serene cosmic curtain)
]

# Specific frame-synced crystalline chime cues (time_sec, freq_hz, amp, decay_sec)
CHIME_EVENTS: list[tuple[float, float, float, float]] = [
    # Act 01 laser token decode chimes
    (2.3, 587.33, 0.13, 1.3),
    (3.7, 659.25, 0.13, 1.3),
    (5.1, 783.99, 0.13, 1.3),
    (6.5, 880.00, 0.14, 1.4),
    (7.9, 1046.50, 0.14, 1.5),
    (9.4, 1174.66, 0.18, 2.2),  # Hello, world! projection
    # Act 03 11x compression shimmer
    (35.0, 523.25, 0.14, 1.6),
    (38.9, 1046.50, 0.16, 2.0),
    # Act 04 prism refraction
    (52.2, 659.25, 0.13, 1.5),
    (55.5, 880.00, 0.14, 1.6),
    # Act 05 114.7x bar arena surge
    (73.8, 587.33, 0.15, 1.6),
    (74.4, 880.00, 0.15, 1.8),
    (75.0, 1174.66, 0.18, 2.2),
    # Act 07 VERIFIED EQUIVALENT lock
    (114.8, 659.25, 0.14, 1.8),
    (115.1, 987.77, 0.16, 2.0),
    (115.4, 1318.51, 0.18, 2.4),
    # Act 08 Shield activations
    (121.8, 440.00, 0.11, 1.2),
    (123.0, 587.33, 0.11, 1.2),
    (124.2, 698.46, 0.11, 1.2),
    (125.4, 880.00, 0.13, 1.6),
    # Act 09 CLIMAX: SHA-256 Fixed-Point Shockwave (Act09 starts 136s, lock at frame 308 = +10.27s = 146.27s)
    (146.25, 293.66, 0.22, 3.6),
    (146.28, 440.00, 0.20, 3.6),
    (146.32, 587.33, 0.20, 3.6),
    (146.36, 739.99, 0.20, 3.6),
    (146.40, 1174.66, 0.22, 4.0),
    # Act 10 Finale warm shimmer
    (154.4, 587.33, 0.14, 2.8),
    (154.8, 880.00, 0.14, 3.0),
]

# Add soft transition chime at each Act boundary (Acts 2..10)
for idx, start_s in enumerate(ACT_STARTS_SEC[1:], start=1):
    base_freq = ACT_CHORDS[idx][2] * 2.0
    CHIME_EVENTS.append((start_s, base_freq, 0.11, 1.4))


def synthesize_wav(wav_path: Path) -> None:
    """Synthesize stereo 44.1 kHz WAV using fast precomputed wavetable."""
    table_size = 4096
    sin_tab = [math.sin(2.0 * math.pi * i / table_size) for i in range(table_size)]
    mask = table_size - 1
    scale = table_size / SAMPLE_RATE

    left = array.array("f", [0.0]) * NUM_SAMPLES
    right = array.array("f", [0.0]) * NUM_SAMPLES

    # 1. Lush stereo detuned harmonic pads per act with 1.8s smooth crossfades
    xfade = 1.8
    for act_idx, start_s in enumerate(ACT_STARTS_SEC):
        end_s = ACT_STARTS_SEC[act_idx + 1] if act_idx + 1 < len(ACT_STARTS_SEC) else DURATION_SEC
        seg_start = max(0, int((start_s - xfade * 0.5) * SAMPLE_RATE))
        seg_end = min(NUM_SAMPLES, int((end_s + xfade * 0.5) * SAMPLE_RATE))
        chord = ACT_CHORDS[act_idx]
        energy = 1.25 if act_idx in (4, 8) else (0.95 if act_idx in (0, 9) else 1.08)

        # Precompute note phase increments (slight L/R stereo detune for width!)
        voices_l = [(f * (1.0 - 0.0018 * ((j % 3) - 1))) * scale for j, f in enumerate(chord)]
        voices_r = [(f * (1.0 + 0.0018 * ((j % 3) - 1))) * scale for j, f in enumerate(chord)]
        gains = [0.22, 0.16, 0.14, 0.12, 0.10]

        fade_in_samples = max(1, int(xfade * SAMPLE_RATE))
        fade_out_samples = max(1, int(xfade * SAMPLE_RATE))
        span = seg_end - seg_start
        beat_rate = 1.5  # 90 BPM gentle cinematic pulse

        for k in range(span):
            i = seg_start + k
            t = i / SAMPLE_RATE
            env = 1.0
            if k < fade_in_samples:
                env *= k / fade_in_samples
            rem = span - 1 - k
            if rem < fade_out_samples:
                env *= rem / fade_out_samples

            # Gentle breathing LFO + subtle rhythmic pulse on energetic acts
            lfo = 0.86 + 0.14 * sin_tab[int(t * 0.22 * table_size) & mask]
            pulse = 1.0
            if 2 <= act_idx <= 8:
                beat_pos = (t * beat_rate) % 1.0
                pulse = 0.88 + 0.22 * math.exp(-beat_pos * 5.2)

            amp = env * lfo * pulse * energy * 0.42
            sl = 0.0
            sr = 0.0
            for j in range(len(chord)):
                g = gains[j]
                sl += sin_tab[int(i * voices_l[j]) & mask] * g
                sr += sin_tab[int(i * voices_r[j]) & mask] * g
                # Subtle warm 2nd harmonic sheen on upper voices
                if j >= 2:
                    sl += sin_tab[int(i * voices_l[j] * 2.0) & mask] * (g * 0.18)
                    sr += sin_tab[int(i * voices_r[j] * 2.0) & mask] * (g * 0.18)
            left[i] += sl * amp
            right[i] += sr * amp

    # 2. Gentle crystalline arpeggio sparkles in Acts 04–09
    arp_notes = [293.66, 329.63, 440.00, 523.25, 587.33, 659.25, 880.00]
    step_s = 1.0 / 3.0  # 1/8th-triplet shimmer
    t_arp = 49.0
    step_idx = 0
    while t_arp < 153.0:
        freq = arp_notes[(step_idx * 3 + (step_idx // 5)) % len(arp_notes)]
        if t_arp >= 136.0 and freq == 523.25:
            freq = 587.33  # shift into triumphant D major on Act 09
        start_i = int(t_arp * SAMPLE_RATE)
        dur_i = int(0.45 * SAMPLE_RATE)
        end_i = min(NUM_SAMPLES, start_i + dur_i)
        pan_l = 0.65 if step_idx % 2 == 0 else 0.35
        pan_r = 1.0 - pan_l
        inc = freq * scale
        for i in range(start_i, end_i):
            dt = (i - start_i) / SAMPLE_RATE
            env = math.exp(-dt * 7.5) * min(1.0, dt * 120.0) * 0.065
            val = sin_tab[int(i * inc) & mask] * env
            left[i] += val * pan_l
            right[i] += val * pan_r
        t_arp += step_s
        step_idx += 1

    # 3. Frame-synced glass chimes & climax resolution bells
    for ev_t, freq, amp, decay in CHIME_EVENTS:
        start_i = int(ev_t * SAMPLE_RATE)
        dur_i = int(decay * 1.5 * SAMPLE_RATE)
        end_i = min(NUM_SAMPLES, start_i + dur_i)
        inc1 = freq * scale
        inc2 = freq * 2.003 * scale
        inc3 = freq * 3.0 * scale
        inv_decay = 3.2 / max(0.2, decay)
        for i in range(start_i, end_i):
            dt = (i - start_i) / SAMPLE_RATE
            env = math.exp(-dt * inv_decay) * min(1.0, dt * 95.0) * amp
            s = (
                sin_tab[int(i * inc1) & mask] * 0.72
                + sin_tab[int(i * inc2) & mask] * 0.20
                + sin_tab[int(i * inc3) & mask] * 0.08
            )
            left[i] += s * env
            right[i] += s * env * 0.96

    # 4. Global master fade-in (1.2s), fade-out (2.6s), warm soft-clip & WAV write
    fade_in = int(1.2 * SAMPLE_RATE)
    fade_out = int(2.6 * SAMPLE_RATE)
    pcm = array.array("h")
    pcm_append = pcm.append
    for i in range(NUM_SAMPLES):
        g = 1.0
        if i < fade_in:
            g = i / fade_in
        elif i > NUM_SAMPLES - fade_out:
            g = max(0.0, (NUM_SAMPLES - i) / fade_out)
        # Soft saturation with clean headroom (-5 dBFS)
        lv = math.tanh(left[i] * g * 1.35) * 0.62
        rv = math.tanh(right[i] * g * 1.35) * 0.62
        pcm_append(int(lv * 32767))
        pcm_append(int(rv * 32767))

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def find_ffmpeg(remotion_dir: Path) -> str | None:
    """Locate ffmpeg either on PATH or bundled inside Remotion's compositor."""
    for candidate in sorted((remotion_dir / "node_modules" / "@remotion").glob("compositor-*/ffmpeg")):
        if candidate.is_file():
            return str(candidate)
    return None


def main() -> int:
    remotion_dir = Path(__file__).resolve().parents[1]
    public_dir = remotion_dir / "public"
    wav_path = public_dir / "masterpiece-audio.wav"
    mp3_path = public_dir / "masterpiece-audio.mp3"

    print(f"Synthesizing {DURATION_SEC:.1f}s stereo cinema soundscape -> {wav_path} ...")
    synthesize_wav(wav_path)

    ffmpeg = find_ffmpeg(remotion_dir)
    if ffmpeg:
        print(f"Encoding compact 192 kbps MP3 via {ffmpeg} -> {mp3_path} ...")
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(wav_path),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(mp3_path),
            ],
            check=True,
            capture_output=True,
        )
        wav_path.unlink(missing_ok=True)
        print(f"Done: {mp3_path} ({mp3_path.stat().st_size:,} bytes)")
    else:
        print("Warning: ffmpeg not found; kept WAV file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
