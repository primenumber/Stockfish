/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef SEARCH_H_INCLUDED
#define SEARCH_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(USE_SSE2)
    #include <emmintrin.h>
#endif

#include "history.h"
#include "misc.h"
#include "nnue/nnue_accumulator.h"
#include "numa.h"
#include "position.h"
#include "score.h"
#include "syzygy/tbprobe.h"
#include "timeman.h"
#include "types.h"

namespace Stockfish {

// Different node types, used as a template parameter
enum NodeType {
    NonPV,
    PV,
    Root
};

class TranspositionTable;
class ThreadPool;
class OptionsMap;

namespace Eval::NNUE {
class Network;
}

class MovePicker;

namespace Search {

// syzygy_extend_pv() may lead to PVs longer than MAX_PLY
struct RootPVMoves: public std::vector<Move> {
    RootPVMoves() { reserve(MAX_PLY); }
};

struct PVMoves: public ValueList<Move, MAX_PLY + 1> {
    void update(Move move, const PVMoves* childPv) {
        clear();
        push_back(move);

        if (childPv)
            append(childPv->begin(), childPv->end());
    }

    PVMoves& operator=(const RootPVMoves& rhs) {
        const usize newSize = std::min(rhs.size(), usize(MAX_PLY));

        clear();
        append(rhs.data(), rhs.data() + newSize);
        return *this;
    }
};

// Stack struct keeps track of the information we need to remember from nodes
// shallower and deeper in the tree during the search. Each search thread has
// its own array of Stack objects, indexed by the current ply.
struct Stack {
    PVMoves*                  pv;
    PieceToHistory*           continuationHistory;
    PieceToCorrectionHistory* continuationCorrectionHistory;
    CaptureHistoryEntry*      captureEntry;
    int                       ply;
    Move                      currentMove;
    Move                      excludedMove;
    Value                     staticEval;
    int                       statScore;
    int                       moveCount;
    bool                      inCheck;
    bool                      ttPv;
    bool                      ttHit;
    bool                      followPV;
    int                       cutoffCnt;
    int                       reduction;
    int                       priorNMPFailHigh;
    Value                     evalRecord;
};


// RootMove struct is used for moves at the root of the tree. For each root move
// we store a score and a PV (really a refutation in the case of moves which
// fail low). Score is normally set at -VALUE_INFINITE for all non-pv moves.
struct RootMove {

    explicit RootMove(Move m) {
        pv.push_back(m);
        previousPV.push_back(m);
    }
    void
    update_pv(Value value, Value alpha, Value beta, int selectiveDepth, const PVMoves& childPv);
    void update_statistics(Value value, u64 nodesSearched);
    bool extract_ponder_from_tt(const TranspositionTable& tt, Position& pos);
    bool is_inexact() const { return inexactLower || inexactUpper; }
    bool is_exact_loss() const { return is_loss(score) && !is_inexact(); }
    void unset_inexact() { inexactLower = inexactUpper = false; }
    bool operator==(const Move& m) const { return pv[0] == m; }
    // Sort in descending order
    bool operator<(const RootMove& m) const {
        return m.score != score ? m.score < score : m.previousScore < previousScore;
    }

    u64         effort           = 0;
    Value       score            = -VALUE_INFINITE;
    Value       previousScore    = -VALUE_INFINITE;
    Value       averageScore     = -VALUE_INFINITE;
    Value       meanSquaredScore = -VALUE_INFINITE * VALUE_INFINITE;
    Value       uciScore         = -VALUE_INFINITE;
    bool        inexactLower     = false;  // By default root scores are exact, unless flagged as a
    bool        inexactUpper     = false;  // one-sided bound here. See also `enum Bound` in types.h
    bool        previousScoreExact = false;
    int         selDepth           = 0;
    int         tbRank             = 0;
    Value       tbScore;
    RootPVMoves pv, previousPV;
};

using RootMoves = std::vector<RootMove>;


// LimitsType struct stores information sent by the caller about the analysis required.
struct LimitsType {

    // Init explicitly due to broken value-initialization of non POD in MSVC
    LimitsType() {
        time[WHITE] = time[BLACK] = inc[WHITE] = inc[BLACK] = npmsec = movetime = TimePoint(0);
        movestogo = depth = mate = perft = infinite = 0;
        nodes                                       = 0;
        ponderMode                                  = false;
    }

    bool use_time_management() const { return time[WHITE] || time[BLACK]; }

    std::vector<std::string> searchmoves;
    TimePoint                time[COLOR_NB], inc[COLOR_NB], npmsec, movetime, startTime;
    int                      movestogo, depth, mate, perft, infinite;
    u64                      nodes;
    bool                     ponderMode;
};


// The UCI stores the uci options, thread pool, and transposition table.
// This struct is used to easily forward data to the Search::Worker class.
struct SharedState {
    SharedState(const OptionsMap&                                        optionsMap,
                ThreadPool&                                              threadPool,
                TranspositionTable&                                      transpositionTable,
                std::map<NumaIndex, SharedHistories>&                    sharedHists,
                const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& net) :
        options(optionsMap),
        threads(threadPool),
        tt(transpositionTable),
        sharedHistories(sharedHists),
        network(net) {}

    const OptionsMap&                                        options;
    ThreadPool&                                              threads;
    TranspositionTable&                                      tt;
    std::map<NumaIndex, SharedHistories>&                    sharedHistories;
    const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& network;
};

class Worker;

struct InfoShort {
    int   depth;
    Score score;
};

struct InfoFull: InfoShort {
    int              selDepth;
    usize            multiPV;
    std::string_view wdl;
    std::string_view bound;
    usize            timeMs;
    usize            nodes;
    usize            nps;
    usize            tbHits;
    std::string_view pv;
    int              hashfull;
};

struct InfoIteration {
    int              depth;
    std::string_view currmove;
    usize            currmovenumber;
};

// Skill structure is used to implement strength limit. If we have a UCI_Elo,
// we convert it to an appropriate skill level, anchored to the Stash engine.
// This method is based on a fit of the Elo results for games played between
// Stockfish at various skill levels and various versions of the Stash engine.
// Skill 0 .. 19 now covers CCRL Blitz Elo from 1320 to 3190, approximately
// Reference: https://github.com/vondele/Stockfish/commit/a08b8d4e9711c2
struct Skill {
    // Lowest and highest Elo ratings used in the skill level calculation
    constexpr static int LowestElo  = 1320;
    constexpr static int HighestElo = 3190;

    Skill(int skill_level, int uci_elo) {
        if (uci_elo)
        {
            double e = double(uci_elo - LowestElo) / (HighestElo - LowestElo);
            level = std::clamp((((37.2473 * e - 40.8525) * e + 22.2943) * e - 0.311438), 0.0, 19.0);
        }
        else
            level = double(skill_level);
    }
    bool enabled() const { return level < 20.0; }
    bool time_to_pick(Depth depth) const { return depth == 1 + int(level); }
    Move pick_best(const RootMoves&, usize multiPV);

    double level;
    Move   best = Move::none();
};

// SearchManager manages the search from the main thread. It is responsible for
// keeping track of the time, and storing data strictly related to the main thread.
class SearchManager {
   public:
    using UpdateShort    = std::function<void(const InfoShort&)>;
    using UpdateFull     = std::function<void(const InfoFull&)>;
    using UpdateIter     = std::function<void(const InfoIteration&)>;
    using UpdateBestmove = std::function<void(std::string_view, std::string_view)>;
    using UpdateStart    = std::function<void()>;

    struct UpdateContext {
        UpdateShort    onUpdateNoMoves;
        UpdateFull     onUpdateFull;
        UpdateIter     onIter;
        UpdateBestmove onBestmove;
        UpdateStart    onStart;
    };


    SearchManager(const UpdateContext& updateContext) :
        updates(updateContext) {}

    void check_time(Search::Worker& worker);

    void output_pv(Search::Worker&           worker,
                   const ThreadPool&         threads,
                   const TranspositionTable& tt,
                   Depth                     depth);

    void clear();

    Stockfish::TimeManagement tm;
    double                    originalTimeAdjust;
    int                       callsCnt;
    std::atomic_bool          ponder;

    std::array<Value, 4> iterValue;
    double               previousTimeReduction;
    Value                bestPreviousAverageScore;
    bool                 stopOnPonderhit;

    const UpdateContext& updates;
};

// A lock for the short critical sections of a split point. Unlike std::mutex it does not put the
// thread to sleep as soon as it is contended, which would take far longer than to wait.
class SpinLock {
   public:
    void lock() {
        while (locked.exchange(true, std::memory_order_acquire))
            for (int i = 0; locked.load(std::memory_order_relaxed); ++i)
                if (i >= 1000)
                    std::this_thread::yield();  // The owner may have lost its processor
#if defined(USE_SSE2)
                else
                    _mm_pause();
#endif
    }
    void unlock() { locked.store(false, std::memory_order_release); }

   private:
    std::atomic<bool> locked{false};
};

// The properties of a split node that do not change while it is searched
struct SplitNode {
    bool  pvNode, rootNode, cutNode, improving, ttCapture, hasTtMove;
    Value beta, eval, ttValue;
    Depth ttDepth;
    int   correctionValue;
};

// A node whose remaining moves are shared among the threads of a team (Young Brothers Wait
// Concept). A node is split after its first move has been searched without a beta cutoff, or
// already while it is searched.
struct SplitPoint {
    static constexpr int StackBefore = 7, StackAfter = 2;

    struct Entry {
        Move move;
        int  moveCount;
    };

    // Written by the owner before the split point is opened, and constant until it is closed
    Position    pos;
    Stack       stack[StackBefore + 1 + StackAfter];  // (ss - 7) .. (ss + 2)
    PVMoves     lastIterationIdxPV;                   // Only of PV nodes
    Worker*     owner;
    SplitPoint* parent;
    SplitNode   node;
    Depth       rootDepth;
    int         nmpMinPly;
    bool        canPrune, seekMate;
    Value       firstAlpha;
    Depth       firstDepth;

    // Modified with the mutex locked, but read without it. All threads below this split point check
    // for a cutoff in every node: keep it away from what is modified after every move.
    std::atomic<bool> cutoff{false};

    // Protected by the mutex, except that helpers is also read without it. What is needed for
    // every move comes first, in as few cache lines as possible.
    alignas(64) SpinLock mutex;
    std::atomic<int> helpers{0};
    bool             open = false;  // Other threads may join
    bool             newPv, firstLoss;

    // An early split point is opened before the first move of the node has been searched by the
    // owner. Until then alpha and bestValue are only assumed: moves that beat alpha have to be
    // searched again, and the best real score is kept in earlyBest.
    bool  early;
    Value earlyBest;

    int   next, moveCnt, selDepth;
    Depth depth;
    Value alpha, bestValue;
    Move  bestMove;
    u64   nodes;

    // Fail highs in the next ply, before the split and by now, and the moves that are in progress
    int firstCutoffCnt, cutoffCnt, active;

    alignas(64) Entry moves[MAX_MOVES];
    ValueList<Move, 32> quietsSearched, capturesSearched;
    PVMoves             pv;

    int   firstCnt, firstPrunedCnt;  // At the time of the split
    int   redoCnt, prunedCnt;
    Entry redo[MAX_MOVES], pruned[MAX_MOVES];
};

// Search::Worker is the class that does the actual search.
// It is instantiated once per thread, and it is responsible for keeping track
// of the search history, and storing data required for the search.
class Worker {
   public:
    Worker(
      SharedState&, std::unique_ptr<SearchManager>, usize, usize, usize, NumaReplicatedAccessToken);

    // Reset histories, usually before a new game.
    void clear();

    // Called when the program receives the UCI 'go' command.
    // It searches from the root position and outputs the "bestmove".
    void start_searching();

    bool is_mainthread() const { return threadIdx == 0; }

    void set_team(usize size, Depth minSplitDepth, bool splitEarlyPv, bool splitEarlyAll);
    bool is_team_leader() const { return threadIdx == teamFirst; }

    void ensure_network_replicated();

    // Public because they need to be updatable by the stats
    ButterflyHistory mainHistory;
    LowPlyHistory    lowPlyHistory;

    CapturePieceToHistory         captureHistory;
    ContinuationCorrectionHistory continuationCorrectionHistory;

    TTMoveHistory    ttMoveHistory;
    SharedHistories& sharedHistory;
    ContinuationHistory (&continuationHistory)[2][2];

   private:
    bool iterative_deepening();
    void search_aspiration_window(Stack* ss, usize multiPV, int searchAgainCounter);

    void
    do_move(Position& pos, const Move move, const bool givesCheck, const bool capture, Stack& ss);
    void do_null_move(Position& pos, Stack* const ss);
    void undo_move(Position& pos, const Move move);
    void undo_null_move(Position& pos);

    // This is the main search function, for both PV and non-PV nodes
    template<NodeType nodeType>
    Value
    search(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode);

    // Quiescence search function, which is called by the main search
    template<NodeType nodeType>
    Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta);

    int reduction(bool i, Depth d, int mn) const;

    // Team search
    struct SplitMove {
        Move  move;
        int   moveCount;
        Value alpha, bestValue;
        Depth depth;
        bool  early;      // Whether the first move was still being searched
        int   cutoffCnt;  // Of the next ply, for the reduction
    };

    bool        can_split(Depth depth) const;
    SplitPoint* open_split(Position&                pos,
                           Stack*                   ss,
                           MovePicker&              mp,
                           const SplitNode&         node,
                           Value                    alpha,
                           Value&                   bestValue,
                           Move                     bestMove,
                           Depth                    depth,
                           int&                     moveCount,
                           bool                     early,
                           const SplitPoint::Entry* list    = nullptr,
                           int                      listCnt = 0);
    void        finish_split(SplitPoint& sp, Position& pos, Stack* ss);
    void        hide_split(const SplitPoint& sp);
    void        cancel_split(SplitPoint& sp, Position& pos, Stack* ss);
    void
    join_first_move(SplitPoint& sp, Value alpha, Value bestValue, Move bestMove, int cutoffCnt);
    bool        take_move(SplitPoint& sp, SplitMove& sm);
    bool        prune_move(const Position&  pos,
                           const Stack*     ss,
                           const SplitNode& node,
                           Move             move,
                           int              moveCount,
                           Depth            depth,
                           Value            alpha,
                           Value&           bestValue);
    void        search_split_moves(SplitPoint& sp, Position& pos, Stack* ss, SplitMove sm);
    bool        search_split_move(SplitPoint&      sp,
                                  Position&        pos,
                                  Stack*           ss,
                                  PVMoves&         pv,
                                  const SplitMove& sm,
                                  Value&           value,
                                  bool&            redo);
    SplitPoint* find_split(const SplitPoint* under, SplitMove& sm);
    void        help(SplitPoint& sp, const SplitMove& sm);
    void        help_team();
    bool        cutoff_above() const;
    u64         team_nodes() const;

    // Pointer to the search manager, only allowed to be called by the main thread
    SearchManager* main_manager() const {
        assert(threadIdx == 0);
        assert(manager.get() != nullptr);
        return manager.get();
    }

    TimePoint elapsed() const;

    Value evaluate(const Position&);

    LimitsType limits;

    usize              pvIdx, pvLast;
    RelaxedAtomic<u64> nodes, tbHits, bestMoveChanges;
    int                selDepth, nmpMinPly;

    Position  rootPos;
    RootMoves rootMoves;
    Depth     rootDepth;
    bool      seekMate = false;

    PVMoves lastIterationIdxPV;

    usize                     threadIdx, numaThreadIdx, numaTotal;
    NumaReplicatedAccessToken numaAccessToken;

    // The main thread has a SearchManager, the others have a nullptr
    std::unique_ptr<SearchManager> manager;

    Tablebases::Config tbConfig;

    const OptionsMap&                                        options;
    ThreadPool&                                              threads;
    TranspositionTable&                                      tt;
    const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& network;

    // Used by NNUE
    Eval::NNUE::AccumulatorStack  accumulatorStack;
    Eval::NNUE::AccumulatorCaches refreshTable;

    // The teammates are the threads teamFirst .. teamLast - 1
    static constexpr int MaxSplits = 16, MaxNestedHelp = 4;

    usize       teamFirst = 0, teamLast = 1, teamIdx = 0, teamCount = 1;
    Depth       splitDepth = MAX_PLY;
    bool        earlyPv = false, earlyAll = false;
    SplitPoint* activeSplit = nullptr;  // The innermost split point that we are searching under
    int         splitCount = 0, nestedHelp = 0;

    std::array<SplitPoint, MaxSplits>   splitPoints;
    std::array<Position, MaxNestedHelp> helpPositions;  // Too large for the stack

    // Bit i is set while splitPoints[i] may have moves left. On its own cache line, as idle
    // teammates poll it.
    alignas(64) std::atomic<u32> openSplits{0};
    std::array<std::atomic<u8>, MaxSplits> openDepth{};

    friend class Stockfish::ThreadPool;
    friend class SearchManager;
};

struct ConthistBonus {
    int index;
    int weight;
};


}  // namespace Search

}  // namespace Stockfish

#endif  // #ifndef SEARCH_H_INCLUDED
