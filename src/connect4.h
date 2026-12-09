// connect4.h
// -----------------------------------------------------------------------------
// Connect 4 rules as 64-bit bitboards. Every function is __host__ __device__
// (HD), so the CPU (referee checks, host-side tree reduction) and every GPU
// thread use the very same code.
//
// Bit layout: each column owns 7 bits (6 playable rows + 1 sentinel row that
// stops wins from wrapping into the next column).
//
//      6 13 20 27 34 41 48   <- sentinel row (always 0)
//      5 12 19 26 33 40 47   <- top row
//      4 11 18 25 32 39 46
//      3 10 17 24 31 38 45
//      2  9 16 23 30 37 44
//      1  8 15 22 29 36 43
//      0  7 14 21 28 35 42   <- bottom row
//      c0 c1 c2 c3 c4 c5 c6
//
// A Board stores:   cur  = stones of the player whose turn it is
//                   mask = all stones on the board
// so the opponent's stones are (cur ^ mask). Making a move is two bit ops.
// -----------------------------------------------------------------------------
#pragma once
#include "cuda_compat.h"

#define C4_WIDTH  7
#define C4_HEIGHT 6
#define C4_CELLS  42

// Scores. A win found with d plies of search left is worth WIN_SCORE + d, so
// faster wins score higher and slower losses score less badly.
#define WIN_SCORE 100000
#define INF_SCORE 1000000

struct Board {
    uint64_t cur;
    uint64_t mask;
    int      moves;
};

HD inline uint64_t bottomBit(int col) { return 1ULL << (col * 7); }
HD inline uint64_t topBit(int col)    { return 1ULL << (C4_HEIGHT - 1 + col * 7); }
HD inline uint64_t columnMask(int col){ return ((1ULL << C4_HEIGHT) - 1) << (col * 7); }

HD inline Board emptyBoard() { Board b; b.cur = 0; b.mask = 0; b.moves = 0; return b; }

HD inline bool canPlay(const Board& b, int col) { return (b.mask & topBit(col)) == 0; }

HD inline void play(Board& b, int col) {
    b.cur ^= b.mask;                         // switch side to move
    b.mask |= b.mask + bottomBit(col);       // drop a stone into the column
    b.moves++;
}

// True if the stones in `p` contain four in a row (any direction).
HD inline bool hasFour(uint64_t p) {
    uint64_t m;
    m = p & (p >> 7); if (m & (m >> 14)) return true;   // horizontal
    m = p & (p >> 6); if (m & (m >> 12)) return true;   // diagonal  '\'
    m = p & (p >> 8); if (m & (m >> 16)) return true;   // diagonal  '/'
    m = p & (p >> 1); if (m & (m >>  2)) return true;   // vertical
    return false;
}

// Would the side to move win immediately by playing `col`?
HD inline bool isWinningMove(const Board& b, int col) {
    uint64_t p = b.cur | ((b.mask + bottomBit(col)) & columnMask(col));
    return hasFour(p);
}

// Would the OPPONENT win if they could drop a stone into `col` right now?
HD inline bool opponentWinsAt(const Board& b, int col) {
    uint64_t p = (b.cur ^ b.mask) | ((b.mask + bottomBit(col)) & columnMask(col));
    return hasFour(p);
}

HD inline bool isFull(const Board& b) { return b.moves >= C4_CELLS; }

// Static evaluation from the point of view of the side to move.
// Looks at all 69 four-cell windows: a window that only one player occupies is
// worth more the more stones it holds. Centre-column stones get a bonus.
HD inline int evaluate(const Board& b) {
    const uint64_t me  = b.cur;
    const uint64_t opp = b.cur ^ b.mask;
    int score = 0;

    // (dc, dr, bit shift) for the four directions
    const int dc[4]    = {0, 1, 1,  1};
    const int dr[4]    = {1, 0, 1, -1};
    const int shift[4] = {1, 7, 8,  6};

    for (int d = 0; d < 4; ++d) {
        for (int c = 0; c < C4_WIDTH; ++c) {
            for (int r = 0; r < C4_HEIGHT; ++r) {
                int ec = c + 3 * dc[d], er = r + 3 * dr[d];
                if (ec < 0 || ec >= C4_WIDTH || er < 0 || er >= C4_HEIGHT) continue;
                uint64_t start = 1ULL << (c * 7 + r);
                uint64_t w = start | (start << shift[d]) | (start << 2 * shift[d]) | (start << 3 * shift[d]);
                int mine = popcount64(w & me), theirs = popcount64(w & opp);
                if (theirs == 0) score += (mine == 3) ? 6 : (mine == 2) ? 2 : 0;
                else if (mine == 0) score -= (theirs == 3) ? 6 : (theirs == 2) ? 2 : 0;
            }
        }
    }
    score += 3 * (popcount64(me & columnMask(3)) - popcount64(opp & columnMask(3)));
    return score;
}

// Centre-first move ordering helps alpha-beta prune much more.
HD inline int moveOrder(int i) {
    const int order[C4_WIDTH] = {3, 2, 4, 1, 5, 0, 6};
    return order[i];
}

// Build a Board from a string of column digits, e.g. "3342". Host only.
// Returns false if the sequence contains an illegal move.
inline bool boardFromMoves(const char* seq, Board& out) {
    out = emptyBoard();
    for (const char* p = seq; *p; ++p) {
        if (*p < '0' || *p > '6') continue;
        int col = *p - '0';
        if (!canPlay(out, col)) return false;
        play(out, col);
    }
    return true;
}
