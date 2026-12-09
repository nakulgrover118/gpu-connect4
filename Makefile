# GPU vs GPU Connect 4
#   make            build both CUDA players (needs nvcc)
#   make cpu        build CPU-emulation players with g++ (no GPU / CUDA toolkit needed)
#   make test       rule tests + tactical tests for the CUDA players
#   make test-cpu   same, against the CPU-emulation players
#   make play       build and run a GPU-vs-GPU match
#   make play-cpu   build and run a match with the CPU-emulation players

NVCC     ?= nvcc
CXX      ?= g++
NVFLAGS  ?= -O3 -std=c++17
CXXFLAGS ?= -O2 -std=c++17 -Wall
PYTHON   ?= python3
HEADERS  := src/cuda_compat.h src/connect4.h src/protocol.h

all: bin/player_mc bin/player_minimax

bin/player_mc: src/player_mc.cu $(HEADERS) | bin
	$(NVCC) $(NVFLAGS) -o $@ $<

bin/player_minimax: src/player_minimax.cu $(HEADERS) | bin
	$(NVCC) $(NVFLAGS) -o $@ $<

cpu: bin/player_mc_cpu bin/player_minimax_cpu

bin/player_mc_cpu: src/player_mc.cu $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) -x c++ -o $@ $<

bin/player_minimax_cpu: src/player_minimax.cu $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) -x c++ -o $@ $<

bin/test_logic: tests/test_logic.cpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) -Isrc -o $@ $<

bin:
	mkdir -p bin

test: all bin/test_logic
	./bin/test_logic
	$(PYTHON) tests/test_players.py

test-cpu: cpu bin/test_logic
	./bin/test_logic
	$(PYTHON) tests/test_players.py --suffix _cpu

play: all
	$(PYTHON) referee.py --p1 bin/player_mc --p2 bin/player_minimax

play-cpu: cpu
	$(PYTHON) referee.py --p1 bin/player_mc_cpu --p2 bin/player_minimax_cpu

clean:
	rm -rf bin match

.PHONY: all cpu test test-cpu play play-cpu clean
