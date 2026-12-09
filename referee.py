#!/usr/bin/env python3
"""
referee.py - runs a Connect 4 match between two GPU player processes.

The referee never decides moves. It:
  * launches the two player executables (each is its own process / GPU context),
  * gives the turn to one player at a time with lock files,
  * checks every move against the rules,
  * draws the board in the terminal after every move,
  * writes game_log.json and a self-contained replay.html when the game ends.

Lock-file handshake (all files live in --dir, default ./match):
    referee : write state.txt           (moves so far, whose turn)
    referee : create turn_P<n>.lock     -> player n may move
    player n: write move_P<n>.txt       (column + statistics, atomic rename)
    player n: delete turn_P<n>.lock
    referee : read + validate the move, update the board, switch player
    ...
    referee : create game_over          -> both players exit

Example:
    python referee.py --p1 bin/player_mc --p2 bin/player_minimax
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

ROWS, COLS = 6, 7
EMPTY = 0


# ----------------------------------------------------------------- game rules ---
def drop(board, col, player):
    """Drop a disc; returns the row it landed in or None if the column is full."""
    for row in range(ROWS):              # row 0 = bottom
        if board[row][col] == EMPTY:
            board[row][col] = player
            return row
    return None


def winning_cells(board, row, col):
    """Cells of a four-in-a-row through (row, col), or [] if none."""
    p = board[row][col]
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        line = [(row, col)]
        for sign in (1, -1):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < ROWS and 0 <= c < COLS and board[r][c] == p:
                line.append((r, c))
                r, c = r + sign * dr, c + sign * dc
        if len(line) >= 4:
            return line
    return []


# ------------------------------------------------------------------ rendering ---
RESET = "\033[0m"
COLORS = {1: "\033[91m", 2: "\033[93m"}      # bright red, bright yellow
BARS = " ▁▂▃▄▅▆▇█"


class Renderer:
    def __init__(self, ascii_only, clear):
        self.ascii = ascii_only
        self.clear = clear

    def disc(self, p, highlight=False):
        if p == EMPTY:
            return " . " if self.ascii else "   "
        if self.ascii:
            ch = "X" if p == 1 else "O"
            return f"[{ch}]" if highlight else f" {ch} "
        sym = "◉" if highlight else "●"
        return f" {COLORS[p]}{sym}{RESET} "

    def score_row(self, scores, kind):
        """Two lines lined up under the board: a bar and a value per column."""
        clip = lambda v: max(-500.0, min(500.0, v))   # keep WIN/LOSS from flattening the bars
        vals = [clip(v) for v in scores if v is not None]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        nums, bars = [], []
        for v in scores:
            if v is None:
                nums.append("-".center(4)); bars.append(" " * 4)
                continue
            if kind == "winrate":
                text, frac = f"{round(v * 100)}%", v
            else:
                text = "WIN" if v >= 100000 else "LOSS" if v <= -100000 else str(int(v))
                frac = 0.5 if hi == lo else 0.1 + 0.9 * (clip(v) - lo) / (hi - lo)
            nums.append(text.center(4))
            if self.ascii:
                bars.append(("#" * max(1, round(frac * 3))).center(4))
            else:
                bars.append((BARS[max(1, min(8, round(frac * 8)))] * 2).center(4))
        return "".join(nums), "".join(bars)

    def draw(self, board, names, header, last=None, win=(), report=None):
        out = []
        if self.clear:
            out.append("\033[2J\033[H")
        out.append(f"  {self.disc(1).strip() or 'X'} P1 {names[1]}    vs    {self.disc(2).strip() or 'O'} P2 {names[2]}")
        out.append("")
        out.append("  " + header)
        out.append("")
        out.append("   " + "".join(f" {c}  " for c in range(COLS)))
        sep = "+" if self.ascii else "┼"
        vert = "|" if self.ascii else "│"
        hor = "-" if self.ascii else "─"
        out.append("  " + (("+" if self.ascii else "┌") + (hor * 3 + ("+" if self.ascii else "┬")) * (COLS - 1) + hor * 3 + ("+" if self.ascii else "┐")))
        for row in range(ROWS - 1, -1, -1):
            cells = []
            for col in range(COLS):
                hl = (row, col) in win or (row, col) == last
                cells.append(self.disc(board[row][col], hl))
            out.append("  " + vert + vert.join(cells) + vert)
        out.append("  " + (("+" if self.ascii else "└") + (hor * 3 + ("+" if self.ascii else "┴")) * (COLS - 1) + hor * 3 + ("+" if self.ascii else "┘")))
        if report:
            nums, bars = self.score_row(report["scores"], report["kind"])
            label = "win rate" if report["kind"] == "winrate" else "minimax score"
            out.append("   " + bars)
            out.append("   " + nums + f"  <- {label} seen by {report['name']}")
            out.append("")
            out.append(f"  {report['device']}  [{report['backend']}]")
            out.append(f"  {report['work']}  in {report['ms']:.1f} ms")
        print("\n".join(out), flush=True)


# --------------------------------------------------------------- file helpers ---
def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def touch(path):
    with open(path, "w"):
        pass


def parse_move_file(path):
    data = {}
    with open(path) as f:
        for line in f:
            if "=" in line:
                k, v = line.rstrip("\r\n").split("=", 1)
                data[k] = v
    scores = []
    for s in data.get("scores", "").split(","):
        scores.append(None if s in ("x", "") else float(s))
    return {
        "col": int(data.get("col", -1)),
        "name": data.get("name", "?"),
        "device": data.get("device", "?"),
        "backend": data.get("backend", "?"),
        "ms": float(data.get("ms", 0)),
        "work": data.get("work", ""),
        "kind": data.get("kind", ""),
        "scores": scores,
    }


def resolve_command(cmd):
    """Split a player command line; make a relative program path absolute
    (Windows CreateProcess does not resolve 'bin/player' on its own)."""
    argv = shlex.split(cmd, posix=(os.name != "nt"))
    prog = argv[0]
    for candidate in (prog, prog + ".exe"):
        if os.path.isfile(candidate):
            argv[0] = os.path.abspath(candidate)
            break
    return argv


def wait_for_move(match_dir, pid, proc, timeout):
    move_path = os.path.join(match_dir, f"move_P{pid}.txt")
    lock_path = os.path.join(match_dir, f"turn_P{pid}.lock")
    start = time.time()
    while not os.path.exists(move_path):
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"player {pid} exited (code {proc.returncode}); see its log")
        if time.time() - start > timeout:
            raise TimeoutError(f"player {pid} did not move within {timeout}s")
        time.sleep(0.005)
    report = parse_move_file(move_path)
    os.remove(move_path)
    while os.path.exists(lock_path):        # wait until the player released its turn
        time.sleep(0.002)
    return report


# ---------------------------------------------------------------------- match ---
def run_match(args):
    os.makedirs(args.dir, exist_ok=True)
    for name in os.listdir(args.dir):        # stale files from an earlier match
        if name.startswith(("turn_", "move_", "state", "game_over")):
            os.remove(os.path.join(args.dir, name))

    procs = {1: None, 2: None}
    logs = []
    if not args.no_launch:
        for pid, cmd in ((1, args.p1), (2, args.p2)):
            argv = resolve_command(cmd) + ["--id", str(pid), "--dir", args.dir]
            log = open(os.path.join(args.dir, f"p{pid}.log"), "w")
            logs.append(log)
            procs[pid] = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)

    render = Renderer(args.ascii, not args.no_clear)
    board = [[EMPTY] * COLS for _ in range(ROWS)]
    moves = ""
    names = {1: "Player 1", 2: "Player 2"}
    history = []
    player = 1
    result, win = "draw", []
    render.draw(board, names, "Waiting for the first move...")

    try:
        for ply in range(ROWS * COLS):
            write_atomic(os.path.join(args.dir, "state.txt"), f"moves={moves}\nto_move={player}\n")
            touch(os.path.join(args.dir, f"turn_P{player}.lock"))      # your turn
            rep = wait_for_move(args.dir, player, procs[player], args.timeout)
            names[player] = rep["name"]
            col = rep["col"]

            row = drop(board, col, player) if 0 <= col < COLS else None
            if row is None:                                                 # illegal -> forfeit
                result = f"P{3 - player}"
                render.draw(board, names, f"P{player} {names[player]} played illegal column {col}: forfeits!")
                break

            moves += str(col)
            rep.update({"player": player, "col": col, "row": row, "ply": ply + 1})
            history.append(rep)
            win = winning_cells(board, row, col)
            if win:
                result = f"P{player}"
                header = f"Move {ply + 1}: P{player} {names[player]} plays column {col} and CONNECTS FOUR!"
            elif ply + 1 == ROWS * COLS:
                header = f"Move {ply + 1}: board full - DRAW"
            else:
                header = f"Move {ply + 1}: P{player} {names[player]} plays column {col}"
            render.draw(board, names, header, last=(row, col), win=set(win), report=rep)
            if win:
                break
            time.sleep(args.delay)
            player = 3 - player
    finally:
        touch(os.path.join(args.dir, "game_over"))                     # release the players
        for p in procs.values():
            if p is not None:
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        for log in logs:
            log.close()

    summary = {"result": result, "moves": moves, "names": names,
               "winning_cells": [list(c) for c in win], "history": history}
    with open(os.path.join(args.dir, "game_log.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_replay(os.path.join(args.dir, "replay.html"), summary)

    print()
    if result == "draw":
        print("  Result: DRAW")
    else:
        w = int(result[1])
        print(f"  Result: P{w} {names[w]} wins in {len(moves)} moves")
    print(f"  Move sequence: {moves}")
    print(f"  Replay: {os.path.join(args.dir, 'replay.html')}")
    return summary


# --------------------------------------------------------------------- replay ---
def write_replay(path, summary):
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "replay_template.html"), encoding="utf-8") as f:
        html = f.read()
    html = html.replace("/*__GAME_DATA__*/null", json.dumps(summary))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    ap = argparse.ArgumentParser(description="Referee for GPU vs GPU Connect 4")
    ap.add_argument("--p1", default="bin/player_mc", help="command line for player 1 (red, moves first)")
    ap.add_argument("--p2", default="bin/player_minimax", help="command line for player 2 (yellow)")
    ap.add_argument("--dir", default="match", help="directory for lock/state files")
    ap.add_argument("--delay", type=float, default=0.6, help="pause after each move (seconds)")
    ap.add_argument("--timeout", type=float, default=300, help="seconds a player may think")
    ap.add_argument("--no-launch", action="store_true", help="players are started by hand")
    ap.add_argument("--no-clear", action="store_true", help="print boards one after another")
    ap.add_argument("--ascii", action="store_true", help="plain ASCII board, no colours")
    args = ap.parse_args()

    if os.name == "nt":
        os.system("")                     # turn on ANSI colours in the Windows console
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    run_match(args)


if __name__ == "__main__":
    main()
