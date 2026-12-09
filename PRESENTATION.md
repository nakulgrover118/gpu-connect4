# Video script: GPU vs GPU Connect 4 (about 7 minutes)

The video is organised around the three grading categories. Each part lists what
to show on screen and what to say. Swap in your own words. Record the terminal
and browser with any screen recorder (OBS, the Xbox Game Bar with Win+Alt+R, or
Zoom) and export as MP4.

Before recording:
* Build the players (`make`, or `make cpu` without a GPU).
* Run one match so `match/replay.html` exists.
* Open `src/player_mc.cu` and `src/player_minimax.cu` in an editor with a large font.

---

## Part 1: Project description (about 1 minute)

**Show:** README.md, the table at the top.

**Say:**
> My project is Connect 4 played by two GPU programs. Each player is its own CUDA
> process, and they use different strategies. Player 1 is a Monte Carlo player: for
> each of the 7 columns it plays about 1.8 million random games on the GPU and picks
> the column that wins most often. Player 2 is a minimax player: it searches 9 moves
> ahead with alpha-beta pruning, with the search tree split across 2401 GPU threads.
>
> A small Python referee runs the match. It gives the turn to one player at a time
> using lock files, so both programs can share the single GPU in the Coursera lab,
> or use two GPUs when there are two. The referee also checks that every move is
> legal and draws the board.

**Show:** the protocol diagram in README.md ("The turn protocol").

> Each turn: the referee writes the current moves to state.txt and creates
> turn_P1.lock. Player 1 sees its lock, reads the state, runs its kernel, writes its
> move to a temp file and renames it to move_P1.txt, so the file appears all at once.
> Then it deletes its lock. The referee reads the move, checks it, updates the board,
> and creates the lock for player 2.

---

## Part 2: Code description (about 3.5 minutes)

### 2a. Shared board representation: `src/connect4.h` (45 s)

**Show:** the bit layout comment at the top, then `play()` and `hasFour()`.

> Both players use the same board code. The board is two 64-bit integers: one for
> the stones of the player to move, one for all stones. Each column takes 7 bits,
> 6 rows plus an empty sentinel bit so a line can't wrap into the next column.
> Making a move is two bit operations, and checking for four in a row is a few
> shifts and ANDs per direction. Every function is marked host-and-device, so the
> GPU threads, the CPU side, and the unit tests all run the exact same rules.

> `evaluate()` is the heuristic for minimax: it scores every one of the 69 possible
> four-in-a-row windows, rewarding windows only one player occupies, plus a bonus
> for the centre column.

### 2b. Monte Carlo player: `src/player_mc.cu` (75 s)

**Show:** the header comment with the grid layout, then `monteCarloKernel`.

> One kernel launch decides one move. The grid is 7 times 64 blocks; block b tests
> column b mod 7. Each of the 256 threads in a block plays 16 games starting with
> that column, so every column gets about 262,000 games.

**Show:** `playout()`.

> The playouts are "heavy": in each random game a player takes an immediate win if
> there is one, blocks the opponent's immediate win if it has to, and only
> otherwise plays randomly. Pure random games give misleading statistics; this
> small rule makes them much closer to real play.

**Show:** the three `atomicAdd` lines, then `decideMonteCarlo()`.

> Each thread counts its wins and draws in registers and does just one atomicAdd per
> counter at the end, so 7 global counters are enough and atomics stay cheap. The
> host copies back the 7 counters, computes win rate = (wins + half the draws) / games,
> and plays the column with the highest rate. Ties go to the more central column.

### 2c. Minimax player: `src/player_minimax.cu` (75 s)

**Show:** the header comment.

> Alpha-beta search is naturally sequential, so the trick is to split the tree at a
> fixed depth. Every sequence of the first 4 moves becomes one GPU thread: 7 to the
> power 4 is 2401 threads. Thread t writes t in base 7 to get its 4 moves.

**Show:** `minimaxKernel`, then `negamax()`.

> Each thread plays its 4 moves, then runs an ordinary depth-5 negamax with
> alpha-beta pruning: check for a win in one, stop at the depth limit and call the
> heuristic, otherwise try the columns centre-first and cut off when alpha meets beta.
> Each thread writes one score into a table of 2401 entries.

**Show:** `reduceTop()` and `decideMinimax()`.

> Back on the CPU, a tiny minimax over the top 4 plies combines the 2401 scores into
> one score per root column, and the player picks the best one. Wins are scored as
> 100,000 plus the depth remaining, so the player prefers faster wins and slower losses.

### 2d. Challenges (20 s)

> A few things I had to deal with:
> * Recursion on the GPU needs a bigger per-thread stack, so the player raises
>   cudaLimitStackSize.
> * Alpha-beta threads finish at different times, so warps diverge. That's why the
>   split depth is a parameter: more prefix plies means more, smaller jobs.
> * File handoffs can race. Writing to a temp file and renaming it means the referee
>   never sees a half-written move.
> * To test without a GPU, `cuda_compat.h` turns each kernel launch into loops over
>   blockIdx and threadIdx, so the same source also builds with g++.

---

## Part 3: Demonstration and visualisation (about 2.5 minutes)

### 3a. Tests (20 s)

**Run:** `make test` (or `make test-cpu`).

> First, the tests: the rule tests check wins in all four directions and the sentinel
> bit, and the player tests check that both GPU players take a winning move and block
> the opponent's threat.

### 3b. Live match in the terminal (75 s)

**Run:** `make play` (or `make play-cpu`).

> Now a full game. After every move the referee redraws the board. Red is player 1,
> yellow is player 2, and the ringed disc is the last move.
> Under the board is what the GPU "saw" for that move: one bar and one value per
> column. For Monte Carlo it's the win rate of each column; for minimax it's the
> search score, shown as WIN or LOSS once the search finds a forced result.
> Below that is the device it ran on, how much work it did, and how long it took.

Point out during the game:
* the bars swinging toward a column when a threat appears;
* the minimax player showing WIN several moves before the actual win;
* Monte Carlo win rates dropping to 0% once it is lost.

### 3c. Replay page (45 s)

**Open:** `match/replay.html` in a browser.

> At the end the referee writes a replay page. I can step through the game with the
> arrow keys or press Play. For each move the right panel shows the scores the GPU
> computed for each column, which is a good way to see why it chose its move.

### Results to mention

In my test games with the CPU-emulation build, the player who moved second won
every game: Minimax won as player 2 in 22 moves, and Monte Carlo won as player 2 in
38 moves. Two Monte Carlo players drew. (Replace with your GPU results: run each
pairing a few times with sides swapped.)

---

## Closing (15 s)

> To sum up: two CUDA programs with different strategies, Monte Carlo over 1.8
> million playouts and a 9-ply parallel alpha-beta search, play Connect 4 through a
> lock-file protocol that works on one GPU or two. Thanks for watching.
