"""Student agent: edit ONLY this file.

Sections:
    STATE (shared) is a thin wrapper around helper functions for later improvement
    EVALUATION implements the evaluation function evaluate()
    SEARCH writes StudentAgent.step() and the search algorithm
"""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_move_validity, copy_state, top_view, LINES)
from constants import *
import numpy as np
import random
import time

# ===================================================================================
# CONSTANTS
# ===================================================================================

WIN_SCORE = 1_000_000 # score of a won position
EVAL_BOUND = 100_000 # bound on eval function
TIME_BUDGET = 1.6 # seconds allowed per step
MAX_DEPTH = 7 # max depth 2 for baseline search
DEBUG_LOG = True # prints one line per move;
EVAL_CACHE_MAX = 500_000 # clear the eval cache when it grows past this (memory guard)
TT_MAX = 500_000 # clear the transposition table when it grows past this (memory guard)

CELL = [(r, c) for r in range(4) for c in range(4)]   # cell index -> (row, col)
IDX = {rc: i for i, rc in enumerate(CELL)}             # (row, col) -> cell index

_zrng = random.Random(424) # fixed seed, so the keys are the same in every run
Z_SLOT = [[[0, _zrng.getrandbits(64), _zrng.getrandbits(64)] for _ in range(3)] for _ in range(16)]
Z_RES = [[[_zrng.getrandbits(64) for _ in range(max(INITIAL_RESERVE) + 1)] for _ in range(3)]
         for _ in range(3)]
Z_SIDE = _zrng.getrandbits(64)

# ===================================================================================
# STATE
# 
# Search and evaluation interact with the position through these methods.
# For now, they just wrap the given helper's, but later, we can try to optimize them.
# ===================================================================================

class State:
    """Game position stored as plain Python lists (no numpy in the search loop).

    slots[3*cell + size] = owner of the piece of that size in that cell (0 if none)
    top_owner[cell] / top_size[cell] = the visible piece (size -1: empty, 99: obstacle)
    res[player][size] = pieces left in the reserve
    h = Zobrist hash of (slots, res, to_move), kept up to date by play() and undo()
    eval_cache = {hash: evaluate(state)}, shared across the whole game
    tt = transposition table {hash: (depth, flag, value, best move)}, shared across the whole game
    """

    def __init__(self, board, reserves, to_move, ply, lines, history=None, eval_cache=None, tt=None):
        self.to_move = to_move
        self.ply = ply
        self.killers = {}
        self.history = history if history is not None else {}
        self.eval_cache = eval_cache if eval_cache is not None else {}
        self.tt = tt if tt is not None else {}
        self.slots = [int(board[r, c, s]) for (r, c) in CELL for s in range(3)]
        self.res = [[int(reserves[p, s]) for s in range(3)] for p in range(3)]
        self.top_owner = [0] * 16
        self.top_size = [-1] * 16
        for i in range(16):
            if self.slots[3 * i] == OBSTACLE:
                self.top_owner[i] = OBSTACLE
                self.top_size[i] = 99
            else:
                self._retop(i)
        # lines as lists of cell indices, and for every cell the lines that go through it
        self.lines = [tuple(IDX[rc] for rc in line) for line in lines]
        self.lines_at = [[] for _ in range(16)]
        for line in self.lines:
            for i in line:
                self.lines_at[i].append(line)
        self.undo_stack = []
        self.last_win = 0 # winner (0, 1 or 2) after the last move played
        self.h = self._full_hash()

    def _full_hash(self):
        """Hash of the position from scratch"""
        h = 0
        for i in range(16):
            for s in range(3):
                o = self.slots[3 * i + s]
                if o == PLAYER_1 or o == PLAYER_2:
                    h ^= Z_SLOT[i][s][o]
        for p in (PLAYER_1, PLAYER_2):
            for s in range(3):
                h ^= Z_RES[p][s][self.res[p][s]]
        if self.to_move == PLAYER_2:
            h ^= Z_SIDE
        return h

    def _retop(self, i):
        """Recompute the visible piece of cell i from its slots."""
        slots = self.slots
        for s in (2, 1, 0):
            o = slots[3 * i + s]
            if o:
                self.top_owner[i] = o
                self.top_size[i] = s
                return
        self.top_owner[i] = 0
        self.top_size[i] = -1

    def moves(self):
        """Return all legal moves, in the same order as helpers.get_valid_moves."""
        p = self.to_move
        top_owner, top_size = self.top_owner, self.top_size
        res = self.res[p]
        out = []
        for s in (0, 1, 2):
            if res[s] >= 1:
                for i in range(16):
                    if top_size[i] < s:
                        out.append(Move._unchecked(None, CELL[i], s))
        for i in range(16):
            if top_owner[i] == p:
                s = top_size[i]
                for j in range(16):
                    if j != i and top_size[j] < s:
                        out.append(Move._unchecked(CELL[i], CELL[j], s))
        return out

    def play(self, mv):
        p = self.to_move
        size = mv.size
        slots, top_owner, top_size = self.slots, self.top_owner, self.top_size
        dest = IDX[mv.dest]
        src = -1
        old_h = self.h
        h = old_h ^ Z_SIDE ^ Z_SLOT[dest][size][p] # slot size at dest is always empty before
        if mv.src is None:
            n = self.res[p][size]
            h ^= Z_RES[p][size][n] ^ Z_RES[p][size][n - 1]
            self.res[p][size] = n - 1
        else:
            src = IDX[mv.src]
            h ^= Z_SLOT[src][size][p]
            slots[3 * src + size] = 0
            self._retop(src)
        self.h = h
        old_o, old_s = top_owner[dest], top_size[dest]
        slots[3 * dest + size] = p
        top_owner[dest] = p
        top_size[dest] = size
        self.undo_stack.append((src, dest, size, old_o, old_s, old_h))

        # winner after this move: only lines through the changed cells can be new
        opp = 3 - p
        w = 0
        if src >= 0:
            o = top_owner[src]
            if o == opp: # uncovering gives the opponent priority
                for line in self.lines_at[src]:
                    if top_owner[line[0]] == opp and top_owner[line[1]] == opp \
                       and top_owner[line[2]] == opp and top_owner[line[3]] == opp:
                        w = opp
                        break
        if w == 0:
            for line in self.lines_at[dest]:
                if top_owner[line[0]] == p and top_owner[line[1]] == p \
                   and top_owner[line[2]] == p and top_owner[line[3]] == p:
                    w = p
                    break
            if w == 0 and src >= 0 and top_owner[src] == p:
                for line in self.lines_at[src]:
                    if top_owner[line[0]] == p and top_owner[line[1]] == p \
                       and top_owner[line[2]] == p and top_owner[line[3]] == p:
                        w = p
                        break
        self.last_win = w
        self.to_move = opp
        self.ply += 1

    def undo(self):
        src, dest, size, old_o, old_s, self.h = self.undo_stack.pop()
        self.to_move = 3 - self.to_move
        self.ply -= 1
        p = self.to_move
        self.slots[3 * dest + size] = 0
        self.top_owner[dest] = old_o
        self.top_size[dest] = old_s
        if src >= 0:
            self.slots[3 * src + size] = p
            self.top_owner[src] = p
            self.top_size[src] = size
        else:
            self.res[p][size] += 1
        self.last_win = 0 # a position we undo to was never terminal

    def winner(self):
        return self.last_win

    def is_draw(self):
        return self.ply >= MAX_PLIES


def live_lines(board):
    """Return a list of the lines that do not contain an obstacle.
    
    A line through an obstacle can never be used to win, so ignore it.
    This function is called once.
    """
    return [line for line in LINES[WIN_LENGTH]
            if all(board[r, c, 0] != OBSTACLE for (r, c) in line)]


# ===================================================================================
# EVALUATION
# Version 2
# Eval(state) = sum_i WEIGHTS[i] * features(state)[i], clamped to EVAL_BOUND
# ===================================================================================

NUM_FEATURES = 13
WEIGHTS = (
    1.0, # open1
    10.0, # open2
    30.0, # stalled3
    5000.0, # win_now
    -400.0, # opp_threats
    -3000.0, # opp_double
    -5.0, # coverable
    -20.0, # pinned
    15.0, # res_large
    8.0, # res_medium
    3.0, # res_small
    -20.0, # buried
    1.0, # centrality
)


def features(state):
    """Return the feature vector (list of NUM_FEATURES numbers) of a
    NON-terminal position, from state.to_move's point of view"""
    top_owner, top_size, slots = state.top_owner, state.top_size, state.slots
    lines_at = state.lines_at
    me = state.to_move
    opp = 3 - me

    # One pass over the cells
    # All following feature lists are one-indexed (indexed by player number)
    avail = [None, list(state.res[1]), list(state.res[2])]
    central = [0, 0, 0]
    buried = [0, 0, 0]
    for i in range(16):
        o = top_owner[i]
        if o != 1 and o != 2:
            continue
        s = top_size[i]
        avail[o][s] += 1
        central[o] += len(lines_at[i])
        base = 3 * i
        for t in range(s):
            u = slots[base + t]
            if u:
                buried[u] += 1

    # Largest size each player can bring anywhere (-1 --> nothing)
    max_av = [0, -1, -1]
    for x in (1, 2):
        a = avail[x]
        max_av[x] = 2 if a[2] else (1 if a[1] else (0 if a[0] else -1))
    
    # Coverable and pinned top pieces
    coverable = [0, 0, 0]
    pinned = [0, 0, 0]
    for i in range(16):
        x = top_owner[i]
        if x != 1 and x != 2:
            continue
        y = 3 - x
        s = top_size[i]
        if s < max_av[y]:
            coverable[x] += 1
        # owner of the pieces that would be revealed by lifting the top piece
        revealed = 0
        base = 3 * i
        for t in range(s - 1, -1, -1):
            if slots[base + t]:
                revealed = slots[base + t]
                break
        if revealed == y:
            for line in lines_at[i]:
                k = 0
                for j in line:
                    if j != i and top_owner[j] == y:
                        k += 1
                if k == 3:
                    pinned[x] += 1
                    break
    
    # Line features
    open1 = [0, 0, 0]
    open2 = [0, 0, 0]
    stalled3 = [0, 0, 0]
    threat_cells = [None, set(), set()]
    for line in state.lines:
        for x in (1, 2):
            # what x can bring to this line, excluding x's own pieces already in the line
            a0, a1, a2 = avail[x]
            n = 0
            for j in line:
                if top_owner[j] == x:
                    n += 1
                    s = top_size[j]
                    if s == 0:
                        a0 -= 1
                    elif s == 1:
                        a1 -= 1
                    else:
                        a2 -= 1
            if n == 0:
                continue
            m = 2 if a2 > 0 else (1 if a1 > 0 else (0 if a0 > 0 else -1))
            ok = True # whether every non-x cell is takeable
            last = -1 # the non-x cell (used when n == 3)
            for j in line:
                o = top_owner[j]
                if o == x:
                    continue
                last = j
                if top_size[j] >= m:
                    ok = False
                    break
            if n == 1:
                if ok:
                    open1[x] += 1
            elif n == 2:
                if ok:
                    open2[x] += 1
            else:
                if ok:
                    threat_cells[x].add(last)
                else:
                    stalled3[x] += 1
    
    n_opp_threats = len(threat_cells[opp])
    return [
        open1[me] - open1[opp],
        open2[me] - open2[opp],
        stalled3[me] - stalled3[opp],
        1.0 if threat_cells[me] else 0.0,
        n_opp_threats,
        1.0 if n_opp_threats >= 2 else 0.0,
        coverable[me] - coverable[opp],
        pinned[me] - pinned[opp],
        state.res[me][2] - state.res[opp][2],
        state.res[me][1] - state.res[opp][1],
        state.res[me][0] - state.res[opp][0],
        buried[me] - buried[opp],
        central[me] - central[opp],
    ]


def evaluate(state):
    """Evaluation of a NON-terminal position from state.to_move's point of view.
    Positive is good for the side to move."""
    f = features(state)
    score = 0.0
    for w, v in zip(WEIGHTS, f):
        score += w * v
    if score > EVAL_BOUND:
        return EVAL_BOUND
    if score < -EVAL_BOUND:
        return -EVAL_BOUND
    return score


# ===================================================================================
# SEARCH
#
# Negamax with alpha-beta pruning. 
# Negamax is a simplified version of Minimax for zero-sum games: because one player's
# gain is the other's equal loss, both players simply try to maximize their own score.
# 
# Scores are always relative to the current player (state.to_move). Since the 
# perspective flips each turn, recursive calls are negated and the (alpha, beta)
# bounds are swapped and negated (-beta, -alpha).
#
# Win scores are reduced by the search depth (WIN_SCORE - plies) so the agent prioritizes
# winning as fast as possible and delaying losses as long as possible.
# ===================================================================================

class SearchTimeout(Exception):
    """Raised inside negamax when the deadline passes; step() catches it."""

EXACT, LOWER, UPPER = 0, 1, 2 # TT flags
WIN_THRESHOLD = WIN_SCORE - 1000 # scores beyond this are wins/losses (evals are <= EVAL_BOUND)

def to_tt(val, dist):
    """Win score relative to the root -> relative to this node (for storing)."""
    if val > WIN_THRESHOLD:
        return val + dist
    if val < -WIN_THRESHOLD:
        return val - dist
    return val

def from_tt(val, dist):
    """Inverse of to_tt (for reading)."""
    if val > WIN_THRESHOLD:
        return val - dist
    if val < -WIN_THRESHOLD:
        return val + dist
    return val

def order_moves(moves, state, dist):
    k1, k2 = state.killers.get(dist, (None, None))
    history = state.history

    def key(m):
        if m == k1:
            return (0, 0, 0, 0)
        if m == k2:
            return (1, 0, 0, 0)
        return (2, -history.get(m, 0), -m.size, m.src is not None)

    return sorted(moves, key=key)

def record_cutoff(state, dist, mv, depth):
    k = state.killers.setdefault(dist, [None, None])
    if k[0] != mv:
        k[1] = k[0]
        k[0] = mv
    state.history[mv] = state.history.get(mv, 0) + depth * depth

def negamax(state, depth, alpha, beta, root_ply, deadline):
    """Recursively searches the game tree to find the best score for the current player"""
    # check if we've reached the time limit
    if time.perf_counter() > deadline:
        raise SearchTimeout

    w = state.winner()
    dist = state.ply - root_ply # track how many moves away from the root the board state is
    if w != 0: # i.e. someone has won
        if w == state.to_move:
            return (WIN_SCORE - dist) # reward faster wins
        else:
            return -(WIN_SCORE - dist) # delay loss
    if state.is_draw():
        return 0

    # transposition table lookup: reuse a search of this position that was at least as deep
    h = state.h
    use_tt = state.ply + depth < MAX_PLIES # the subtree cannot reach the ply cap
    tt_move = None
    alpha0 = alpha
    if use_tt:
        entry = state.tt.get(h)
        if entry is not None:
            e_depth, e_flag, e_val, tt_move = entry
            if e_depth >= depth and state.ply + e_depth < MAX_PLIES:
                e_val = from_tt(e_val, dist)
                if e_flag == EXACT:
                    return e_val
                if e_flag == LOWER and e_val >= beta:
                    return e_val
                if e_flag == UPPER and e_val <= alpha:
                    return e_val

    if depth == 0: # Max depth reached; used heuristic to determine who is winning
        v = state.eval_cache.get(state.h)
        if v is None:
            v = evaluate(state)
            state.eval_cache[state.h] = v
        return v
    moves = state.moves()
    if not moves: # No legal moves --> they lose
        return -(WIN_SCORE - dist)

    ordered = order_moves(moves, state, dist)
    if tt_move is not None and tt_move in ordered: # best move from an earlier search goes first
        ordered.remove(tt_move)
        ordered.insert(0, tt_move)

    best = -float("inf")
    best_mv = None
    # Recursive search with alpha-beta pruning
    for mv in ordered:
        state.play(mv)
        
        try: # Recursivly evaluate the opponent's response
            val = -negamax(state, depth - 1, -beta, -alpha, root_ply, deadline)
        finally: 
            state.undo() # always undo the move so board state stays clean for next loop iteration
        if val > best: # track highest score 
            best = val
            best_mv = mv
        if best > alpha: # update alpha, best score so far
            alpha = best
        if alpha >= beta: # Pruning
            record_cutoff(state, dist, mv, depth)
            break

    # store the result
    if use_tt:
        if best <= alpha0:
            flag = UPPER
        elif best >= beta:
            flag = LOWER
        else:
            flag = EXACT
        state.tt[h] = (depth, flag, to_tt(best, dist), best_mv)
    return best

def search_root(state, depth, deadline, first=None):
    """Searches the top level (ply 1) of the game tree to find the best actual move.
    Returns the (best_move, best_val) for the current player.
    """
    root_ply = state.ply # starting ply
    best_move, best_val = None, -float("inf") # track best move and score found so far
    alpha, beta = -float("inf"), float("inf") # initalize alpha-beta window

    # Try all legal moves from the current board, trying strongest ones first
    moves = order_moves(state.moves(), state, 0)
    if first is None: # first pass uses the TT move from the last turn's search
        entry = state.tt.get(state.h)
        if entry is not None:
            first = entry[3]
    if first is not None and first in moves: # best move of the previous depth goes first
        moves.remove(first)
        moves.insert(0, first)
    for mv in moves:
        state.play(mv)
        try:
            val = -negamax(state, depth - 1, -beta, -alpha, root_ply, deadline)
        finally:
            state.undo()
        if val > best_val:
            best_move, best_val = mv, val # update best
        if best_val > alpha: 
            alpha = best_val # update alpha so subsequent root moves can prune branches with worse scores
    if state.ply + depth < MAX_PLIES:
        state.tt[state.h] = (depth, EXACT, best_val, best_move)
    return best_move, best_val

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.my_turns = 0 # step() calls so far; used to recover the ply count
        self.lines = None # live lines, built on the first step
        self.history = {} # keeps history for the whole game
        self.eval_cache = {} # Zobrist hash -> eval
        self.tt = {} # transposition table

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        deadline = start + TIME_BUDGET

        # track global ply count of the game
        ply = 2 * self.my_turns + (0 if player == PLAYER_1 else 1)
        self.my_turns += 1

        # cache all winning lines once on first turn
        if self.lines is None:
            self.lines = live_lines(board)

        if len(self.eval_cache) > EVAL_CACHE_MAX:
            self.eval_cache.clear()
        if len(self.tt) > TT_MAX:
            self.tt.clear()
        state = State(board, reserves, player, ply, self.lines, self.history, self.eval_cache, self.tt)
        best = state.moves()[0] # legal fall back move if time runs out
        depth_done = 0 # deepest search that finished before the deadline
        forced = False # True if we stopped early because a forced win or loss was found

        # iterative deepening loop
        prev_best = None
        for depth in range(1, MAX_DEPTH + 1):
            try:
                mv, val = search_root(state, depth, deadline, prev_best)
            except SearchTimeout:
                break
            if mv is not None:
                best = mv
                prev_best = mv
                depth_done = depth
            if abs(val) >= WIN_SCORE - 100: # exit early if a forced win or loss is found
                forced = True
                break

        if DEBUG_LOG:
            print(f"DEPTH P{player} ply={ply} depth={depth_done} forced={int(forced)} "
                  f"time={time.perf_counter() - start:.2f}", flush=True)
        return best

