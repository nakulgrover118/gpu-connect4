// Unit tests for the shared bitboard rules (connect4.h).
// Build: g++ -std=c++17 -I src tests/test_logic.cpp -o bin/test_logic
#include "connect4.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); ++failures; } \
                               else printf("ok   %s\n", msg); } while (0)

// The player who just moved owns (cur ^ mask).
static bool lastMoverWon(const char* seq) {
    Board b;
    if (!boardFromMoves(seq, b)) return false;
    return hasFour(b.cur ^ b.mask);
}

int main() {
    EXPECT(lastMoverWon("0101010"),        "vertical four in column 0");
    EXPECT(lastMoverWon("0011223"),        "horizontal four on the bottom row");
    EXPECT(lastMoverWon("23255435544"),    "diagonal '/' four");
    EXPECT(lastMoverWon("241133223211"),    "diagonal '\\' four");
    EXPECT(!lastMoverWon("010101"),        "three in a column is not a win");
    EXPECT(!lastMoverWon("0123456"),       "alternating bottom row is not a win");
    // Top 3 cells of column 0 + bottom cell of column 1 are bits 3,4,5,7: the
    // empty sentinel bit 6 between them stops a false vertical four.
    EXPECT(!hasFour((1ULL << 3) | (1ULL << 4) | (1ULL << 5) | (1ULL << 7)),
                                           "sentinel row blocks column wrap-around");

    Board b;
    EXPECT(!boardFromMoves("0000000", b),  "seventh disc in a column is illegal");
    EXPECT(boardFromMoves("000000", b) && !canPlay(b, 0), "full column reports !canPlay");

    boardFromMoves("010101", b);
    EXPECT(isWinningMove(b, 0) && !isWinningMove(b, 1), "isWinningMove finds the vertical win");
    boardFromMoves("06162", b);
    EXPECT(opponentWinsAt(b, 3),           "opponentWinsAt sees the threat in column 3");

    // Evaluation is symmetric: mirrored position, same score.
    Board l, r;
    boardFromMoves("3324", l);
    boardFromMoves("3342", r);
    EXPECT(evaluate(l) == evaluate(r),     "evaluate() is mirror-symmetric");

    printf(failures ? "\n%d test(s) FAILED\n" : "\nall rule tests passed\n", failures);
    return failures ? 1 : 0;
}
