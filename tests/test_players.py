#!/usr/bin/env python3
"""Tactical sanity checks for both GPU players, using their one-shot --position mode.

    python tests/test_players.py                 # uses bin/player_mc and bin/player_minimax
    python tests/test_players.py --suffix _cpu   # uses the CPU-emulation builds
"""
import argparse
import os
import re
import subprocess
import sys

# (position, expected column(s), description). Columns are 0..6.
CASES = [
    ("010101", {0}, "take the immediate vertical win"),
    ("06162",  {3}, "block three in a row on the bottom"),
    ("001122",  {3}, "complete the bottom row to win"),
    ("3",      {3}, "reply in the centre column"),
]


def decide(exe, pos):
    out = subprocess.run([exe, "--position", pos, "--seed", "42"],
                         capture_output=True, text=True, timeout=600).stdout
    m = re.search(r"chose column (\d)", out)
    return int(m.group(1)) if m else None, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    ext = ".exe" if os.name == "nt" else ""
    failures = 0
    for player in ("player_mc", "player_minimax"):
        exe = os.path.abspath(os.path.join("bin", player + args.suffix + ext))
        for pos, want, what in CASES:
            got, out = decide(exe, pos)
            ok = got in want
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {player:15s} {pos:>8s} -> {got}  ({what})")
            if not ok:
                print(out)
    print("\nall player tests passed" if not failures else f"\n{failures} player test(s) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
