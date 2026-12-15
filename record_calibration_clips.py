#!/usr/bin/env python3
"""
Records local calibration clips for genuine speech and speaker-played replay spoofs.
Rejects silent or muted recordings automatically and never overwrites existing clips.

Usage:
    python record_calibration_clips.py --mode spoof --clips 20 --sec 4
    python record_calibration_clips.py --mode spoof --clips 20 --sec 4 --auto
    python record_calibration_clips.py --mode genuine --clips 10 --sec 4
"""
import argparse
import os
import re
import time
import wave
import numpy as np
import sounddevice as sd

SR = 16000
MIN_PEAK = 0.015
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROMPTS = [
    "Please verify my voice identity for secure access.",
    "The quick brown fox jumps over the lazy dog near the river.",
    "Artificial intelligence security requires robust acoustic analysis.",
    "Today is a clear morning in Bengaluru with light breeze.",
    "Numbers one through nine: one, two, three, four, five, six, seven, eight, nine.",
]


def save_wav(path: str, y: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(y, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def get_next_index(out_dir: str) -> int:
    max_idx = 0
    for fname in os.listdir(out_dir):
        match = re.search(r"(\d+)\.wav$", fname, re.IGNORECASE)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["genuine", "spoof"], default="spoof")
    ap.add_argument("--clips", type=int, default=20, help="Number of clips to record")
    ap.add_argument("--sec", type=int, default=4, help="Duration of each clip in seconds")
    ap.add_argument("--auto", action="store_true", help="Record all clips back-to-back without pressing ENTER each time")
    args = ap.parse_args()

    folder_name = "local_mic_genuine" if args.mode == "genuine" else "local_mic_spoof"
    out_dir = os.path.join(BASE_DIR, folder_name)
    os.makedirs(out_dir, exist_ok=True)

    next_idx = get_next_index(out_dir)

    print(f"Recording {args.clips} {args.mode.upper()} clips ({args.sec}s each) -> {out_dir}")
    if args.mode == "spoof":
        print("Play voice clips from your iPhone speaker at 75%-85% volume, 15-25 cm from your laptop mic.\n")
    else:
        print("Speak naturally at normal distance from the mic.\n")

    if args.auto:
        input("Start your iPhone audio now, then press ENTER once to begin continuous capture...")
        time.sleep(0.5)

    recorded = 0
    while recorded < args.clips:
        if not args.auto:
            hint = "Play iPhone audio now" if args.mode == "spoof" else f"Read: \"{PROMPTS[recorded % len(PROMPTS)]}\""
            input(f"[{recorded + 1}/{args.clips}] Press ENTER and {hint} ")
        else:
            print(f"[{recorded + 1}/{args.clips}]", end="")

        print("  Recording...", end="", flush=True)
        rec = sd.rec(int(args.sec * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        y = rec[:, 0]
        peak = float(np.max(np.abs(y)))

        if peak < MIN_PEAK:
            print(f" REJECTED (too quiet: peak={peak:.4f} < {MIN_PEAK}). Check volume and retry.")
            if args.auto:
                time.sleep(1.0)
            continue

        out_path = os.path.join(out_dir, f"mic_{args.mode}_{next_idx:03d}.wav")
        save_wav(out_path, y, SR)
        print(f" saved {os.path.basename(out_path)} (peak={peak:.3f})")
        recorded += 1
        next_idx += 1
        time.sleep(0.2)

    print(f"\nCompleted recording {args.clips} valid {args.mode} clips.")


if __name__ == "__main__":
    main()