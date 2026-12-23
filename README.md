# AndyBot

AndyBot is a UCI chess engine written in C++. It combines an alpha-beta search with an NNUE evaluation network.

## Download

Windows and Linux binaries are attached to each [release](https://github.com/hc2985/AndyBot/releases) and are also
in this repository. Pick the one your CPU supports:

| Windows | Linux | Needs |
|---|---|---|
| `andybot-1.1-avx512.exe` | `andybot-1.1-avx512` | AVX-512 with VNNI (AMD Zen 4 and later, recent Intel server and some desktop CPUs) |
| `andybot-1.1-avx2.exe` | `andybot-1.1-avx2` | AVX2 and BMI2 (most CPUs since 2015) |

The network is built into the executable, so there is nothing else to download. On Linux the hash table and the
network weights are placed on transparent huge pages when the system allows it, which makes the search slightly faster.
A downloaded Linux binary needs to be made executable first, for example `chmod +x andybot-1.1-avx2`.

If you are not sure which one your CPU supports, use the AVX2 build. The AVX-512 build does not run on a CPU
without AVX-512 VNNI (it stops with an illegal-instruction error).

Android ARM64 binaries can be built from **Actions → Build AndyBot Android ARM64 (NEON + DotProd)** in this fork.
The `neon` artifact targets ARMv8-A and does not require DotProd; the separate `dotprod` artifact targets
ARMv8.2-A and uses SDOT. Both embed `networks/andybot-1.0.nnue` from the repository, so keep that model in the fork.

## UCI options

| Option | Default | Range | Meaning |
|---|---|---|---|
| `Hash` | 256 | 1 to 16384 | transposition table size in MB, rounded down to a power of two |
| `Threads` | 1 | 1 to 256 | search threads, at most as many as the CPU has |
| `Ponder` | false | | think on the opponent's time |
| `Move Overhead` | 30 | 0 to 5000 | milliseconds kept back per move for GUI and network delay |
| `Clear Hash` | | | button: empties the transposition table |

AndyBot has no opening book and does not use endgame tablebases.

## Source code

The complete source is in [`src/`](src), and the network it uses is in [`networks/`](networks). The engine is a
single translation unit, `src/main.cpp`, and builds with clang. From the repository root:

```sh
# AVX2
clang++ -std=c++17 -O3 -flto -ffp-contract=off -mavx2 -mfma -mbmi -mbmi2 -mpopcnt -mlzcnt -mf16c -pthread \
    src/main.cpp -o andybot
# AVX-512: add -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni
```

On Windows, use a MinGW-w64 build of clang (the engine uses POSIX threads) and add `-static`; without it the
executable needs MinGW's runtime DLLs and will not start outside a MinGW shell. The network is embedded at compile
time from `networks/andybot-1.0.nnue`, so build from the repository root.

## Engine details

- **Evaluation:** an NNUE network with HalfKAv2_hm-style input features (12 piece planes) and a 1024-wide accumulator per side, a pairwise
  product (1024 to 512 per side), and eight small output heads chosen by piece count, each with a skip connection.
  Inference is quantised and uses AVX2 or AVX-512 on x86, and NEON on Android ARM64; the DotProd build uses SDOT for the first projection.
- **Search:** iterative-deepening principal-variation search with a lockless shared transposition table, null-move
  pruning, late-move reductions, singular extensions, futility and SEE pruning, history-based move ordering,
  correction histories, quiescence search, pondering and Lazy SMP.
- **Training:** the network was trained with [bullet](https://github.com/jw1912/bullet) on about 120 billion
  positions from Leela Chess Zero and Stockfish training data, filtered to quiet positions.

## Credit

AndyBot could not have been written without the engines and projects below.

### Engine influences

- [Berserk](https://github.com/jhonnold/berserk)
- [Stockfish](https://github.com/official-stockfish/Stockfish)
- [Leela Chess Zero](https://github.com/LeelaChessZero/lc0)

AndyBot's search is based on Berserk's.

### Additional resources

- [bullet](https://github.com/jw1912/bullet)
- [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch)
- Training data from the Leela Chess Zero and Stockfish projects
- [Cute Chess](https://github.com/cutechess/cutechess)
- [Chess Programming Wiki](https://www.chessprogramming.org)
- [TalkChess](https://talkchess.com)
- [CCRL](https://computerchess.org.uk/ccrl/)

## Licence

GNU General Public License, version 3 or later. See [LICENSE](LICENSE).
