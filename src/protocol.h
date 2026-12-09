// protocol.h
// -----------------------------------------------------------------------------
// Host-side turn-taking through lock files. Shared by both GPU players.
//
// Files in the match directory (written by referee.py unless noted):
//   state.txt        moves=<column digits so far>   to_move=<1|2>
//   turn_P<id>.lock  exists  <=>  it is player <id>'s turn
//   move_P<id>.txt   written by the player: its chosen column + statistics
//   game_over        exists  <=>  players should exit
//
// One turn, seen from a player process:
//   1. poll until turn_P<id>.lock appears
//   2. read state.txt, rebuild the board
//   3. run the GPU strategy  ->  column + per-column scores
//   4. write move_P<id>.tmp, then rename it to move_P<id>.txt (atomic)
//   5. delete turn_P<id>.lock and go back to polling
// -----------------------------------------------------------------------------
#pragma once
#include "connect4.h"

#include <chrono>
#include <string>
#include <thread>
#include <functional>

struct MoveReport {
    int         col = -1;
    double      ms = 0.0;            // wall time of the decision
    std::string work;                // e.g. "1835008 playouts"
    std::string scoreKind;           // "winrate" or "minimax"
    double      scores[C4_WIDTH];    // per-column evaluation
    bool        legal[C4_WIDTH];
};

struct PlayerConfig {
    int         id = 1;
    std::string dir = "match";
    int         device = -1;         // -1: player 1 -> GPU 0, player 2 -> GPU 1 (if present)
    std::string position;            // --position: decide once and exit (no referee)
    unsigned    seed = 0;
};

using Strategy = std::function<MoveReport(const Board&)>;

inline bool fileExists(const std::string& path) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return false;
    fclose(f);
    return true;
}

inline std::string readKey(const std::string& path, const std::string& key) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return "";
    char line[512];
    std::string result;
    while (fgets(line, sizeof(line), f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (s.compare(0, key.size() + 1, key + "=") == 0) { result = s.substr(key.size() + 1); break; }
    }
    fclose(f);
    return result;
}

inline void sleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// Pick and announce the GPU this player will use.
inline std::string selectDevice(const PlayerConfig& cfg) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < 1) { fprintf(stderr, "No CUDA device found\n"); exit(1); }
    int dev = cfg.device >= 0 ? cfg.device : (cfg.id - 1) % count;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    char buf[320];
    snprintf(buf, sizeof(buf), "GPU %d: %s", dev, prop.name);
    return buf;
}

inline void printReport(const char* name, const MoveReport& r) {
    printf("[%s] chose column %d in %.1f ms (%s)\n  scores:", name, r.col, r.ms, r.work.c_str());
    for (int c = 0; c < C4_WIDTH; ++c) {
        if (r.legal[c]) printf(" c%d=%.3f", c, r.scores[c]);
        else            printf(" c%d=--", c);
    }
    printf("\n");
    fflush(stdout);
}

inline void writeMoveFile(const PlayerConfig& cfg, const char* name, const std::string& device,
                          const MoveReport& r) {
    std::string base = cfg.dir + "/move_P" + std::to_string(cfg.id);
    std::string tmp = base + ".tmp", fin = base + ".txt";
    FILE* f = fopen(tmp.c_str(), "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", tmp.c_str()); exit(1); }
    fprintf(f, "col=%d\nname=%s\ndevice=%s\nbackend=%s\nms=%.3f\nwork=%s\nkind=%s\nscores=",
            r.col, name, device.c_str(), backendName(), r.ms, r.work.c_str(), r.scoreKind.c_str());
    for (int c = 0; c < C4_WIDTH; ++c) {
        if (c) fputc(',', f);
        if (r.legal[c]) fprintf(f, "%.4f", r.scores[c]); else fputc('x', f);
    }
    fputc('\n', f);
    fclose(f);
    remove(fin.c_str());                       // rename() will not overwrite on Windows
    if (rename(tmp.c_str(), fin.c_str()) != 0) { fprintf(stderr, "rename failed\n"); exit(1); }
}

inline void usageCommon() {
    fprintf(stderr,
        "  --id <1|2>          which player this process is (default 1)\n"
        "  --dir <path>        match directory shared with referee.py (default match)\n"
        "  --device <n>        CUDA device index (default: P1->0, P2->1 if present)\n"
        "  --seed <n>          random seed\n"
        "  --position <moves>  decide one move for this position and exit, e.g. 3342\n");
}

// Returns true if argv[i] was a common option (and advances i past its value).
inline bool parseCommon(PlayerConfig& cfg, int argc, char** argv, int& i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
        if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
        return argv[++i];
    };
    if (a == "--id")       { cfg.id = atoi(next().c_str()); return true; }
    if (a == "--dir")      { cfg.dir = next(); return true; }
    if (a == "--device")   { cfg.device = atoi(next().c_str()); return true; }
    if (a == "--seed")     { cfg.seed = (unsigned)strtoul(next().c_str(), nullptr, 10); return true; }
    if (a == "--position") { cfg.position = next(); return true; }
    return false;
}

inline MoveReport timedDecide(Strategy& strategy, const Board& b) {
    auto t0 = std::chrono::high_resolution_clock::now();
    MoveReport r = strategy(b);
    auto t1 = std::chrono::high_resolution_clock::now();
    r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return r;
}

// Main loop shared by every player executable.
inline int runPlayer(const char* name, const PlayerConfig& cfg, Strategy strategy) {
    std::string device = selectDevice(cfg);
    printf("[%s] player %d on %s (%s backend)\n", name, cfg.id, device.c_str(), backendName());
    fflush(stdout);

    // One-shot mode: useful for testing a strategy without the referee.
    if (!cfg.position.empty()) {
        Board b;
        std::string pos = cfg.position == "-" ? "" : cfg.position;   // "-" = empty board
        if (!boardFromMoves(pos.c_str(), b)) { fprintf(stderr, "illegal position\n"); return 1; }
        printReport(name, timedDecide(strategy, b));
        return 0;
    }

    const std::string lock = cfg.dir + "/turn_P" + std::to_string(cfg.id) + ".lock";
    const std::string over = cfg.dir + "/game_over";
    const std::string state = cfg.dir + "/state.txt";

    while (true) {
        if (fileExists(over)) break;
        if (!fileExists(lock)) { sleepMs(10); continue; }

        std::string moves = readKey(state, "moves");
        Board b;
        if (!boardFromMoves(moves.c_str(), b)) { fprintf(stderr, "bad state '%s'\n", moves.c_str()); return 1; }

        MoveReport r = timedDecide(strategy, b);
        printReport(name, r);
        writeMoveFile(cfg, name, device, r);
        remove(lock.c_str());                  // hand the turn back to the referee
    }
    printf("[%s] game over, exiting\n", name);
    return 0;
}
