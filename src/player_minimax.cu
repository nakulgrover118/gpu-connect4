// player_minimax.cu  --  GPU competitor #2: parallel minimax (negamax + alpha-beta)
// -----------------------------------------------------------------------------
// Idea: look ahead a fixed number of plies and assume both sides play their
// best move; score the leaves with a heuristic (connect4.h: evaluate()).
//
// Parallel layout ("split the tree at a fixed depth"):
//
//   * The first P plies (default P = 4) are split across threads. Every
//     sequence of P columns is one thread:  7^4 = 2401 threads.
//     Thread t decodes its sequence from t written in base 7.
//   * Each thread plays its P-move prefix, then runs an ordinary depth-D
//     negamax with alpha-beta pruning (default D = 5) and writes one score.
//   * The CPU then does the cheap top part: a negamax over the 7^P table of
//     leaf scores, which gives the score of each of the 7 root columns.
//
//   Total lookahead = P + D = 9 plies.
//
// Prefixes that are illegal (full column) or pass through a finished game are
// never read by the CPU reduction, because the CPU walks the same top tree and
// stops at wins and full columns using the same HD rule functions.
// -----------------------------------------------------------------------------
#include "protocol.h"

struct MmParams {
    int prefixPlies = 4;     // P: plies split across GPU threads
#ifdef __CUDACC__
    int depth = 5;           // D: plies each thread searches
#else
    int depth = 4;           // CPU emulation: shallower so a turn stays quick
#endif
    int threadsPerBlock = 128;
};

// ---- depth-limited negamax with alpha-beta, run by every GPU thread --------------
HD int negamax(const Board& b, int depth, int alpha, int beta, unsigned long long& nodes) {
    ++nodes;
    if (isFull(b)) return 0;                                    // draw
    for (int c = 0; c < C4_WIDTH; ++c)                          // win in one?
        if (canPlay(b, c) && isWinningMove(b, c)) return WIN_SCORE + depth;
    if (depth == 0) return evaluate(b);                         // horizon: heuristic

    int best = -INF_SCORE;
    for (int i = 0; i < C4_WIDTH; ++i) {
        int c = moveOrder(i);                                   // centre first
        if (!canPlay(b, c)) continue;
        Board child = b;
        play(child, c);
        int s = -negamax(child, depth - 1, -beta, -alpha, nodes);
        if (s > best) best = s;
        if (s > alpha) alpha = s;
        if (alpha >= beta) break;                               // prune
    }
    return best;
}

// ---- the kernel: one thread per P-move prefix -------------------------------------
__global__ void minimaxKernel(Board root, int prefixPlies, int depth, int numLeaves,
                              int* leafScores, unsigned long long* totalNodes) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numLeaves) return;

    // Decode t as P base-7 digits, most significant digit = first move.
    int seq[8];
    int x = t;
    for (int k = prefixPlies - 1; k >= 0; --k) { seq[k] = x % C4_WIDTH; x /= C4_WIDTH; }

    Board b = root;
    for (int k = 0; k < prefixPlies; ++k) {
        int c = seq[k];
        if (!canPlay(b, c) || isWinningMove(b, c)) {  // never read by the CPU
            leafScores[t] = 0;
            return;
        }
        play(b, c);
    }
    unsigned long long nodes = 0;
    leafScores[t] = negamax(b, depth, -INF_SCORE, INF_SCORE, nodes);
    atomicAdd(totalNodes, nodes);
}

// ---- CPU: negamax over the top P plies using the GPU's leaf table ----------------
static int reduceTop(const Board& b, int ply, int index, const MmParams& p, const int* leaf) {
    if (ply == p.prefixPlies) return leaf[index];
    const int remaining = (p.prefixPlies - ply) + p.depth;
    if (isFull(b)) return 0;
    for (int c = 0; c < C4_WIDTH; ++c)
        if (canPlay(b, c) && isWinningMove(b, c)) return WIN_SCORE + remaining;
    int best = -INF_SCORE;
    for (int c = 0; c < C4_WIDTH; ++c) {
        if (!canPlay(b, c)) continue;
        Board child = b;
        play(child, c);
        int s = -reduceTop(child, ply + 1, index * C4_WIDTH + c, p, leaf);
        if (s > best) best = s;
    }
    return best;
}

static MoveReport decideMinimax(const Board& root, const MmParams& p) {
    static bool stackSet = false;
    if (!stackSet) {   // recursion on the GPU needs more than the default per-thread stack
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024));
        stackSet = true;
    }
    int numLeaves = 1;
    for (int k = 0; k < p.prefixPlies; ++k) numLeaves *= C4_WIDTH;

    int* dLeaf;
    unsigned long long* dNodes;
    CUDA_CHECK(cudaMalloc((void**)&dLeaf, numLeaves * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&dNodes, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(dNodes, 0, sizeof(unsigned long long)));

    int blocks = (numLeaves + p.threadsPerBlock - 1) / p.threadsPerBlock;
    LAUNCH(minimaxKernel, blocks, p.threadsPerBlock,
           root, p.prefixPlies, p.depth, numLeaves, dLeaf, dNodes);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    int* leaf = (int*)malloc(numLeaves * sizeof(int));
    unsigned long long nodes = 0;
    CUDA_CHECK(cudaMemcpy(leaf, dLeaf, numLeaves * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&nodes, dNodes, sizeof(nodes), cudaMemcpyDeviceToHost));
    cudaFree(dLeaf); cudaFree(dNodes);

    // Root: score each column. The leaf table is indexed by the full P-move
    // sequence, so the subtree under root column c starts at index c.
    MoveReport r;
    r.scoreKind = "minimax";
    const int total = p.prefixPlies + p.depth;
    int best = -INF_SCORE;
    for (int i = 0; i < C4_WIDTH; ++i) {
        int c = moveOrder(i);                       // ties go to the more central column
        r.legal[c] = canPlay(root, c);
        r.scores[c] = 0;
        if (!r.legal[c]) continue;
        int s;
        if (isWinningMove(root, c)) s = WIN_SCORE + total;
        else {
            Board child = root;
            play(child, c);
            s = -reduceTop(child, 1, c, p, leaf);
        }
        r.scores[c] = s;
        if (s > best) { best = s; r.col = c; }
    }
    free(leaf);
    r.work = std::to_string(numLeaves) + " threads, " + std::to_string(nodes) + " nodes, " +
             std::to_string(total) + "-ply";
    return r;
}

static void usage() {
    fprintf(stderr, "player_minimax: parallel alpha-beta Connect 4 player\n");
    usageCommon();
    fprintf(stderr,
        "  --prefix <n>        plies split across GPU threads, 1..6 (7^n threads)\n"
        "  --depth <n>         plies each GPU thread searches\n"
        "  --threads <n>       threads per block\n");
}

int main(int argc, char** argv) {
    PlayerConfig cfg;
    MmParams p;
    for (int i = 1; i < argc; ++i) {
        if (parseCommon(cfg, argc, argv, i)) continue;
        std::string a = argv[i];
        if (i + 1 < argc && a == "--prefix")  { p.prefixPlies = atoi(argv[++i]); continue; }
        if (i + 1 < argc && a == "--depth")   { p.depth = atoi(argv[++i]); continue; }
        if (i + 1 < argc && a == "--threads") { p.threadsPerBlock = atoi(argv[++i]); continue; }
        usage();
        return a == "--help" ? 0 : 1;
    }
    if (p.prefixPlies < 1 || p.prefixPlies > 6) { fprintf(stderr, "--prefix must be 1..6\n"); return 1; }
    return runPlayer("Minimax", cfg, [&](const Board& b) { return decideMinimax(b, p); });
}
