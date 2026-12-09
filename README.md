# GPU vs GPU Connect 4

**Replay of a sample game:** https://nakulgrover118.github.io/gpu-connect4/ (step through the moves and see each player's per-column scores)

Two CUDA programs play Connect 4 against each other. Each one is a separate
process with its own GPU context, and each uses a different search strategy:

| | Player 1 (red, default) | Player 2 (yellow, default) |
|---|---|---|
| Program | `player_mc` | `player_minimax` |
| Strategy | Flat **Monte Carlo**: about 1.8 million random "heavy" playouts per move | **Minimax** (negamax + alpha-beta) looking 9 plies ahead |
| GPU parallelism | one thread = 16 playouts of one candidate column; 7 x 64 blocks x 256 threads | one thread = one 4-move opening of the search tree; 7^4 = 2401 threads each run a 5-ply alpha-beta search |
| CPU part | sum 7 counters, pick the best win rate | minimax over the 2401 leaf scores (top 4 plies) |

A small Python **referee** (`referee.py`) hands out turns with **lock files**,
checks every move, draws the board after each move, and writes a replay page.
Because the players take turns through files, they can share a single GPU
(as in the Coursera lab) or use two GPUs: player 1 picks device 0 and player 2
picks device 1 when a second GPU is present (`--device` overrides this).

## Layout

```
src/cuda_compat.h      lets the same .cu files build with nvcc (GPU) or g++ (CPU emulation)
src/connect4.h         bitboard rules + heuristic, all __host__ __device__
src/protocol.h         lock-file turn loop shared by both players
src/player_mc.cu       Monte Carlo kernel + host code
src/player_minimax.cu  parallel alpha-beta kernel + host reduction
referee.py             turn manager, rule checks, terminal board, replay.html
replay_template.html   interactive replay page (the referee fills in the game)
tests/                 rule unit tests and tactical tests for both players
docs/                  a sample replay and game log
```

## Build and run

On a Linux machine with the CUDA toolkit (for example the Coursera lab):

```bash
make            # builds bin/player_mc and bin/player_minimax with nvcc
make test       # rule tests + "does it take the win / block the threat" tests
make play       # GPU vs GPU match in the terminal; writes match/replay.html
```

Swap sides or run a mirror match:

```bash
python3 referee.py --p1 bin/player_minimax --p2 bin/player_mc
python3 referee.py --p1 bin/player_mc --p2 "bin/player_mc --playouts 4"
```

Tuning flags:

* `player_mc --blocks 64 --threads 256 --playouts 16`
* `player_minimax --prefix 4 --depth 5` (lookahead = prefix + depth)

Ask a player for one move without the referee:

```bash
./bin/player_minimax --position 06162     # columns played so far; "-" = empty board
```

### No GPU or no CUDA toolkit?

`cuda_compat.h` turns every kernel launch into a loop over `blockIdx`/`threadIdx`,
so the same source builds with plain g++. The CPU build uses smaller search budgets.

```bash
make cpu && make test-cpu && make play-cpu
```

Without `make` (for example on Windows with MinGW g++):

```bash
g++ -O2 -std=c++17 -x c++ src/player_mc.cu      -o bin/player_mc_cpu
g++ -O2 -std=c++17 -x c++ src/player_minimax.cu -o bin/player_minimax_cpu
python referee.py --p1 bin/player_mc_cpu --p2 bin/player_minimax_cpu
```

## The turn protocol

```
 referee                              player n (separate process)
 -------                              ---------------------------
 write state.txt  (moves, to_move)
 create turn_Pn.lock  ───────────►    sees its lock, reads state.txt
                                      builds the bitboard, launches the kernel
                                      writes move_Pn.tmp, renames to move_Pn.txt
 reads move_Pn.txt  ◄───────────      deletes turn_Pn.lock
 validates, draws board,
 switches player ...
 create game_over  ──────────────►    both players exit
```

The rename makes the move file appear complete or not at all, so the referee
never reads a half-written file. An illegal move or a crashed player loses the game.

## Visualisation

* **Terminal**: after every move the referee redraws the board in colour (ASCII with
  `--ascii`), marks the last disc and the winning four, and prints what the GPU
  "thought": a bar and a value per column (win rate for Monte Carlo, minimax score
  for Minimax) plus the device name, amount of work, and time taken.
* **Replay page**: `match/replay.html` is a single self-contained file. Step through
  the game with the arrow keys or Play, and see the per-column scores for every move.
  `docs/sample_replay.html` is an example.
