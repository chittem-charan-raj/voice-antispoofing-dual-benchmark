#!/usr/bin/env python3
"""
Records local calibration clips for genuine speech and speaker-played replay spoofs.
Displays on-screen reading scripts for genuine clips, rejects silent takes, and never overwrites files.

Usage:
    python record_calibration_clips.py --mode genuine --clips 15 --sec 4
    python record_calibration_clips.py --mode genuine --clips 15 --sec 4 --auto
    python record_calibration_clips.py --mode spoof --clips 10 --sec 4 --auto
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
    "Notice how crisp fricatives in words like sixty-seven sound completely clear.",
    "Digits zero, one, two, three, four, five, six, seven, eight, and nine.",
    "Reading a balanced mix of short questions and steady declarative sentences.",
    "Please verify my voice identity for secure laboratory access right now.",
    "Sharp consonants like p, t, k, s, and f carry high-frequency energy.",
    "Session four hundred and ninety-two is active for live speaker verification.",
    "Waves reflect off nearby walls and desk surfaces inside a closed room.",
    "Keep a steady conversational pace without pausing in the middle of words.",
    "Nasals like m, n, and ng blend smoothly into open vowels during speech.",
    "Artificial intelligence security requires robust acoustic and spectral analysis.",
    "Seven engineers confirmed system status six times before starting the server.",
    "The quick brown fox jumps over the lazy dog near the quiet river.",
    "Numbers ten, twenty, thirty, forty, fifty, sixty, seventy, eighty, ninety.",
    "Direct human speech preserves natural pitch variation and crisp consonant bursts.",
    "Today is a clear morning in Bengaluru with a light breeze outside.",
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
    ap.add_argument("--mode", choices=["genuine", "spoof"], default="genuine")
    ap.add_argument("--clips", type=int, default=15, help="Number of clips to record")
    ap.add_argument("--sec", type=int, default=4, help="Duration of each clip in seconds")
    ap.add_argument("--auto", action="store_true", help="Advance automatically with on-screen prompts")
    args = ap.parse_args()

    folder_name = "local_mic_genuine" if args.mode == "genuine" else "local_mic_spoof"
    out_dir = os.path.join(BASE_DIR, folder_name)
    os.makedirs(out_dir, exist_ok=True)

    next_idx = get_next_index(out_dir)

    print(f"\nRecording {args.clips} {args.mode.upper()} clips ({args.sec}s each) -> {out_dir}")
    if args.mode == "genuine":
        print("Hold your head 10-15 cm from the top screen bezel and read each line aloud continuously.\n")
    else:
        print("Play voice clips from your iPhone speaker at 80%-90% volume, 15-20 cm from the mic.\n")

    if args.auto:
        input("Press ENTER once when ready to begin...")

    recorded = 0
    while recorded < args.clips:
        line = PROMPTS[recorded % len(PROMPTS)]
        if args.mode == "genuine":
            print(f"\n[{recorded + 1}/{args.clips}] READ ALOUD:\n  >>> \"{line}\"")
        else:
            print(f"\n[{recorded + 1}/{args.clips}] Play iPhone speaker audio now...")

        if args.auto:
            time.sleep(1.2)  # Brief pause so you can read the line before mic opens
        else:
            input("  Press ENTER to start recording...")

        print(f"  RECORDING ({args.sec}s)...", end="", flush=True)
        rec = sd.rec(int(args.sec * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        y = rec[:, 0]
        peak = float(np.max(np.abs(y)))

        if peak < MIN_PEAK:
            print(f" REJECTED (too quiet: peak={peak:.4f} < {MIN_PEAK}). Speak louder/closer and retry.")
            continue

        out_path = os.path.join(out_dir, f"mic_{args.mode}_{next_idx:03d}.wav")
        save_wav(out_path, y, SR)
        print(f" SAVED {os.path.basename(out_path)} (peak={peak:.3f})")
        recorded += 1
        next_idx += 1

    print(f"\nCompleted recording {args.clips} valid {args.mode} clips in {out_dir}.")


if __name__ == "__main__":
    main()