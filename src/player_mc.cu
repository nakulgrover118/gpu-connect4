// player_mc.cu  --  GPU competitor #1: flat Monte Carlo search
// -----------------------------------------------------------------------------
// Idea: for each of the 7 candidate columns, play the rest of the game out
// randomly many thousands of times and pick the column whose playouts win most.
//
// Parallel layout (one kernel launch per turn):
//
//   grid  = 7 * blocksPerCol blocks       block b tries column  b % 7
//   block = threadsPerBlock threads       every thread runs playoutsPerThread games
//
//   total playouts = 7 * blocksPerCol * threadsPerBlock * playoutsPerThread
//                  = 7 * 64 * 256 * 16 = 1,835,008 per move with the defaults
//
// Each thread keeps its own RNG, counts wins/draws locally, then does ONE
// atomicAdd per counter into a 7-entry global array, so atomics stay cheap.
//
// Playouts are "heavy": a player takes an immediate win if one exists, blocks
// the opponent's immediate win if it must, and only otherwise plays randomly.
// That makes the statistics far more meaningful than purely random games.
// -----------------------------------------------------------------------------
#include "protocol.h"

struct McParams {
#ifdef __CUDACC__
    int blocksPerCol = 64, threadsPerBlock = 256, playoutsPerThread = 16;
#else   // CPU emulation runs the threads one by one: use a smaller budget
    int blocksPerCol = 16, threadsPerBlock = 64, playoutsPerThread = 16;
#endif
};

// ---- per-thread random numbers ---------------------------------------------
HD inline uint32_t hashSeed(uint32_t x) {                // Wang hash
    x = (x ^ 61u) ^ (x >> 16); x *= 9u; x ^= x >> 4; x *= 0x27d4eb2du; x ^= x >> 15;
    return x ? x : 1u;
}
HD inline uint32_t xorshift32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

// ---- one heavy playout ------------------------------------------------------
// `b` is the position right AFTER our candidate move, so the opponent moves
// first. Returns +1 if we (the candidate's player) win, -1 if we lose, 0 draw.
HD inline int playout(Board b, uint32_t& rng) {
    int sign = -1;                          // -1: opponent to move, +1: us to move
    while (!isFull(b)) {
        int chosen = -1;
        for (int c = 0; c < C4_WIDTH; ++c)  // 1) win now if possible
            if (canPlay(b, c) && isWinningMove(b, c)) return sign;
        for (int c = 0; c < C4_WIDTH; ++c)  // 2) otherwise block the opponent
            if (canPlay(b, c) && opponentWinsAt(b, c)) { chosen = c; break; }
        if (chosen < 0) {                   // 3) otherwise a random legal column
            do { chosen = xorshift32(rng) % C4_WIDTH; } while (!canPlay(b, chosen));
        }
        play(b, chosen);
        sign = -sign;
    }
    return 0;
}

// ---- the kernel ---------------------------------------------------------------
__global__ void monteCarloKernel(Board root, int playoutsPerThread, uint32_t seed,
                                 unsigned long long* wins, unsigned long long* draws,
                                 unsigned long long* games) {
    const int col = blockIdx.x % C4_WIDTH;              // which candidate column
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (!canPlay(root, col)) return;                     // full column: nothing to test

    unsigned long long w = 0, d = 0;
    if (isWinningMove(root, col)) {
        w = playoutsPerThread;                           // instant win: 100%
    } else {
        Board b = root;
        play(b, col);
        uint32_t rng = hashSeed(seed ^ (tid * 0x9E3779B9u));
        for (int k = 0; k < playoutsPerThread; ++k) {
            int r = playout(b, rng);
            if (r > 0) ++w; else if (r == 0) ++d;
        }
    }
    atomicAdd(&wins[col], w);
    atomicAdd(&draws[col], d);
    atomicAdd(&games[col], (unsigned long long)playoutsPerThread);
}

// ---- host side: launch, copy back, pick the best column ------------------------
static MoveReport decideMonteCarlo(const Board& root, const McParams& p, uint32_t seed) {
    unsigned long long *dWins, *dDraws, *dGames;
    const size_t bytes = C4_WIDTH * sizeof(unsigned long long);
    CUDA_CHECK(cudaMalloc((void**)&dWins, bytes));
    CUDA_CHECK(cudaMalloc((void**)&dDraws, bytes));
    CUDA_CHECK(cudaMalloc((void**)&dGames, bytes));
    CUDA_CHECK(cudaMemset(dWins, 0, bytes));
    CUDA_CHECK(cudaMemset(dDraws, 0, bytes));
    CUDA_CHECK(cudaMemset(dGames, 0, bytes));

    LAUNCH(monteCarloKernel, C4_WIDTH * p.blocksPerCol, p.threadsPerBlock,
           root, p.playoutsPerThread, seed, dWins, dDraws, dGames);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long wins[C4_WIDTH], draws[C4_WIDTH], games[C4_WIDTH];
    CUDA_CHECK(cudaMemcpy(wins, dWins, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(draws, dDraws, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(games, dGames, bytes, cudaMemcpyDeviceToHost));
    cudaFree(dWins); cudaFree(dDraws); cudaFree(dGames);

    MoveReport r;
    r.scoreKind = "winrate";
    unsigned long long total = 0;
    double best = -1.0;
    for (int i = 0; i < C4_WIDTH; ++i) {
        int c = moveOrder(i);                      // ties go to the more central column
        r.legal[c] = canPlay(root, c);
        r.scores[c] = 0.0;
        if (!r.legal[c] || games[c] == 0) continue;
        total += games[c];
        r.scores[c] = (wins[c] + 0.5 * draws[c]) / (double)games[c];
        if (r.scores[c] > best) { best = r.scores[c]; r.col = c; }
    }
    r.work = std::to_string(total) + " playouts";
    return r;
}

static void usage() {
    fprintf(stderr, "player_mc: Monte Carlo Connect 4 player\n");
    usageCommon();
    fprintf(stderr,
        "  --blocks <n>        blocks per candidate column\n"
        "  --threads <n>       threads per block\n"
        "  --playouts <n>      playouts per thread\n");
}

int main(int argc, char** argv) {
    PlayerConfig cfg;
    McParams p;
    for (int i = 1; i < argc; ++i) {
        if (parseCommon(cfg, argc, argv, i)) continue;
        std::string a = argv[i];
        if (i + 1 < argc && a == "--blocks")   { p.blocksPerCol = atoi(argv[++i]); continue; }
        if (i + 1 < argc && a == "--threads")  { p.threadsPerBlock = atoi(argv[++i]); continue; }
        if (i + 1 < argc && a == "--playouts") { p.playoutsPerThread = atoi(argv[++i]); continue; }
        usage();
        return a == "--help" ? 0 : 1;
    }
    uint32_t seed = cfg.seed ? cfg.seed
                             : (uint32_t)std::chrono::steady_clock::now().time_since_epoch().count();
    uint32_t turn = 0;
    return runPlayer("Monte Carlo", cfg, [&](const Board& b) {
        return decideMonteCarlo(b, p, hashSeed(seed + 7919u * (++turn) + cfg.id));
    });
}
