"""Student agent: edit ONLY this file.

Sections:
    CONSTANTS       search limits, cache sizes, and hash keys
    STATE           list-based board with in-place play()/undo()
    EVALUATION      features() and evaluate()
    SEARCH          negamax with alpha-beta, transposition table, killer/history move ordering
    OPENING BOOK    symmetry tables, BOOK, lookup functions
    STUDENT AGENT   StudentAgent.step() runs iterative deepening until the time budget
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
MAX_DEPTH = 7 # iterative deepening stps at this depth even if time remains
DEBUG_LOG = False # prints one line per move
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
# Search and evaluation read and change the positions through this class.
# It keeps the board in plain lists and changes it in place with play() and undo().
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
        """Play mv for the side to move; updates hash and last_win"""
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
        """Take back the last move played."""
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
        """Returns winner (0, 1, or 2) after the last move played"""
        return self.last_win

    def is_draw(self):
        """True once the game has reached the ply limit"""
        return self.ply >= MAX_PLIES


def live_lines(board):
    """Return a list of the lines that do not contain an obstacle.
    
    A line through an obstacle can never be used to win, so ignore it.
    This function is called once per game on the first step.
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
    if not moves: # No legal moves --> lose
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


# ===================================================================================
# OPENING BOOK
# Precomputed moves for the first BOOK_PLIES plies.
# Constants are defined here, see then end of the file for the BOOK and functions
# ===================================================================================

BOOK_PLIES = 3 # the book only computed moves on plies 0, 1, and 2
_SYM_MAPS = (lambda r, c: (r, c), lambda r, c: (c, 3 - r), lambda r, c: (3 - r, 3 - c),
             lambda r, c: (3 - c, r), lambda r, c: (r, 3 - c), lambda r, c: (c, r),
             lambda r, c: (3 - r, c), lambda r, c: (3 - c, 3 - r))
SYM = [[IDX[f(r, c)] for (r, c) in CELL] for f in _SYM_MAPS] # SYM[k][cell] = cell after symmetry k
SYM_INV = [[s.index(j) for j in range(16)] for s in SYM] # SYM_INV[k][SYM[k][i]] = i
_B64 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_" # one char per cell


# ===================================================================================
# STUDENT AGENT
# ===================================================================================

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
        if ply < BOOK_PLIES and ALLOW_MOVES and WIN_LENGTH == 4:
            mv = book_move(state)
            if mv is not None:
                if DEBUG_LOG:
                    print(f"BOOK P{player} ply={ply} time={time.perf_counter() - start:.3f}", flush=True)
                return mv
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





































# canonical position key --> (src cell or -1 for a placement, dest cell, size), in the canonical frame
BOOK = {
    '000000000000000_2332331': (-1, 6, 2),
    '000000000000000_3233231': (-1, 6, 2),
    '000000000000000_3323321': (-1, 11, 2),
    '000000000000001_1332332': (-1, 6, 2),
    '000000000000001_2233232': (-1, 6, 2),
    '000000000000001_2323322': (-1, 0, 2),
    '000000000000004_2232332': (-1, 6, 2),
    '000000000000004_3133232': (-1, 6, 2),
    '000000000000004_3223322': (-1, 6, 2),
    '00000000000000_02332331': (-1, 3, 2),
    '00000000000000_03233231': (-1, 3, 2),
    '00000000000000_03323321': (-1, 1, 2),
    '00000000000000_11332332': (-1, 3, 2),
    '00000000000000_12233232': (-1, 3, 2),
    '00000000000000_12323322': (-1, 3, 2),
    '00000000000000_42232332': (-1, 3, 2),
    '00000000000000_43133232': (-1, 3, 2),
    '00000000000000_43223322': (-1, 3, 2),
    '00000000000000_g2322332': (-1, 3, 2),
    '00000000000000_g3223232': (-1, 3, 2),
    '00000000000000_g3313322': (-1, 5, 2),
    '00000000000000g_2322332': (-1, 6, 2),
    '00000000000000g_3223232': (-1, 6, 2),
    '00000000000000g_3313322': (-1, 4, 2),
    '000000000000010_1332332': (-1, 9, 2),
    '000000000000010_2233232': (-1, 9, 2),
    '000000000000010_2323322': (-1, 9, 2),
    '00000000000001_01332332': (-1, 5, 2),
    '00000000000001_02233232': (-1, 5, 2),
    '00000000000001_02323322': (-1, 5, 2),
    '00000000000002g_3312321': (-1, 6, 2),
    '000000000000040_2232332': (-1, 9, 2),
    '000000000000040_3133232': (-1, 9, 2),
    '000000000000040_3223322': (-1, 9, 2),
    '00000000000004_02232332': (-1, 5, 2),
    '00000000000004_03133232': (-1, 5, 2),
    '00000000000004_03223322': (-1, 13, 2),
    '00000000000008g_3313221': (-1, 9, 2),
    '0000000000000_011332332': (-1, 3, 2),
    '0000000000000_012233232': (-1, 3, 2),
    '0000000000000_012323322': (-1, 2, 2),
    '0000000000000_042232332': (-1, 3, 2),
    '0000000000000_043133232': (-1, 3, 2),
    '0000000000000_043223322': (-1, 3, 2),
    '0000000000000_0g2322332': (-1, 0, 2),
    '0000000000000_0g3223232': (-1, 0, 2),
    '0000000000000_0g3313322': (-1, 10, 2),
    '0000000000000_g02322332': (-1, 6, 2),
    '0000000000000_g03223232': (-1, 6, 2),
    '0000000000000_g03313322': (-1, 0, 2),
    '0000000000000g0_2322332': (-1, 9, 2),
    '0000000000000g0_3223232': (-1, 9, 2),
    '0000000000000g0_3313322': (-1, 9, 2),
    '0000000000000wg_3313311': (-1, 6, 2),
    '000000000000100_1332332': (-1, 12, 2),
    '000000000000100_2233232': (-1, 12, 2),
    '000000000000100_2323322': (-1, 12, 2),
    '00000000000020g_3312321': (-1, 6, 2),
    '000000000000400_2232332': (-1, 12, 2),
    '000000000000400_3133232': (-1, 12, 2),
    '000000000000400_3223322': (-1, 6, 2),
    '00000000000080g_3313221': (14, 6, 2),
    '000000000000_00g2322332': (-1, 10, 2),
    '000000000000_00g3223232': (-1, 10, 2),
    '000000000000_00g3313322': (-1, 10, 2),
    '000000000000_g0w3313311': (-1, 5, 2),
    '00000000000100_01332332': (-1, 9, 2),
    '00000000000100_02233232': (-1, 9, 2),
    '00000000000100_02323322': (-1, 0, 2),
    '0000000000010_001332332': (-1, 11, 2),
    '0000000000010_002233232': (-1, 11, 2),
    '0000000000010_002323322': (-1, 0, 2),
    '000000000001_0001332332': (-1, 10, 2),
    '000000000001_0002233232': (-1, 10, 2),
    '000000000001_0002323322': (-1, 11, 2),
    '00000000000200g_3312321': (14, 9, 2),
    '000000000002_g003312321': (13, 10, 2),
    '00000000000400_02232332': (-1, 11, 2),
    '00000000000400_03133232': (-1, 11, 2),
    '00000000000400_03223322': (-1, 11, 2),
    '0000000000040_002232332': (-1, 11, 2),
    '0000000000040_003133232': (-1, 11, 2),
    '0000000000040_003223322': (-1, 11, 2),
    '000000000004_0002232332': (-1, 10, 2),
    '000000000004_0003133232': (-1, 10, 2),
    '000000000004_0003223322': (-1, 11, 2),
    '00000000000800g_3313221': (-1, 9, 2),
    '000000000008_g003313221': (13, 11, 2),
    '00000000000_00g02322332': (-1, 0, 2),
    '00000000000_00g03223232': (-1, 0, 2),
    '00000000000_00g03313322': (-1, 5, 2),
    '00000000000_01001332332': (-1, 13, 2),
    '00000000000_01002233232': (-1, 13, 2),
    '00000000000_01002323322': (-1, 9, 2),
    '00000000000_04002232332': (-1, 5, 2),
    '00000000000_04003133232': (-1, 5, 2),
    '00000000000_04003223322': (-1, 13, 2),
    '00000000000_0g002322332': (-1, 0, 2),
    '00000000000_0g003223232': (-1, 0, 2),
    '00000000000_0g003313322': (-1, 12, 2),
    '00000000000_10001332332': (-1, 12, 2),
    '00000000000_10002233232': (-1, 12, 2),
    '00000000000_10002323322': (-1, 4, 2),
    '00000000000_40002232332': (-1, 12, 2),
    '00000000000_40003133232': (-1, 12, 2),
    '00000000000_40003223322': (-1, 12, 2),
    '00000000000_g0002322332': (-1, 6, 2),
    '00000000000_g0003223232': (-1, 6, 2),
    '00000000000_g0003313322': (-1, 3, 2),
    '00000000000_g0022321331': (-1, 0, 2),
    '00000000000_g0023222231': (-1, 0, 2),
    '00000000000_g0082322231': (-1, 0, 2),
    '00000000000_g0083223131': (-1, 0, 2),
    '00000000000_g00w2322321': (-1, 6, 2),
    '00000000000_g00w3223221': (-1, 6, 2),
    '00000000000_g0202321331': (-1, 6, 2),
    '00000000000_g0203222231': (-1, 6, 2),
    '00000000000_g0802322231': (-1, 6, 2),
    '00000000000_g0803223131': (-1, 6, 2),
    '00000000000_g0w02322321': (-1, 5, 2),
    '00000000000_g0w03223221': (-1, 5, 2),
    '00000000000_g2002321331': (-1, 6, 2),
    '00000000000_g2003222231': (-1, 6, 2),
    '00000000000_g8002322231': (-1, 5, 2),
    '00000000000_g8003223131': (-1, 5, 2),
    '00000000000_gw002322321': (-1, 5, 2),
    '00000000000_gw003223221': (-1, 5, 2),
    '00000000000g00w_3313311': (-1, 9, 2),
    '00000000000g020_3312321': (-1, 9, 2),
    '00000000000g080_3313221': (-1, 9, 2),
    '00000000000g0_002322332': (-1, 6, 2),
    '00000000000g0_003223232': (-1, 6, 2),
    '00000000000g0_003313322': (-1, 3, 2),
    '00000000000g0w0_3313311': (-1, 9, 2),
    '00000000000g200_3312321': (-1, 9, 2),
    '00000000000g800_3313221': (11, 6, 2),
    '00000000000g_0002322332': (-1, 5, 2),
    '00000000000g_0003223232': (-1, 5, 2),
    '00000000000g_0003313322': (-1, 6, 2),
    '00000000000gw00_3313311': (-1, 9, 2),
    '00000000000w_g003313311': (-1, 5, 2),
    '000000000010000_1332332': (-1, 9, 2),
    '000000000010000_2233232': (-1, 9, 2),
    '000000000010000_2323322': (-1, 10, 2),
    '00000000001000_01332332': (-1, 9, 2),
    '00000000001000_02233232': (-1, 9, 2),
    '00000000001000_02323322': (-1, 11, 2),
    '0000000000100_001332332': (-1, 10, 2),
    '0000000000100_002233232': (-1, 10, 2),
    '0000000000100_002323322': (-1, 4, 2),
    '000000000010_0001332332': (-1, 10, 2),
    '000000000010_0002233232': (-1, 10, 2),
    '000000000010_0002323322': (-1, 10, 2),
    '00000000002000g_3312321': (-1, 6, 2),
    '000000000020_g003312321': (-1, 5, 2),
    '00000000002_g0002321331': (-1, 0, 2),
    '00000000002_g0003222231': (-1, 0, 2),
    '000000000040000_2232332': (-1, 9, 2),
    '000000000040000_3133232': (-1, 9, 2),
    '000000000040000_3223322': (-1, 10, 2),
    '00000000004000_02232332': (-1, 9, 2),
    '00000000004000_03133232': (-1, 9, 2),
    '00000000004000_03223322': (-1, 10, 2),
    '0000000000400_002232332': (-1, 10, 2),
    '0000000000400_003133232': (-1, 10, 2),
    '0000000000400_003223322': (-1, 10, 2),
    '000000000040_0002232332': (-1, 10, 2),
    '000000000040_0003133232': (-1, 10, 2),
    '000000000040_0003223322': (-1, 10, 2),
    '00000000008000g_3313221': (-1, 10, 2),
    '000000000080_g003313221': (13, 5, 2),
    '00000000008_g0002322231': (-1, 0, 2),
    '00000000008_g0003223131': (-1, 0, 2),
    '0000000000_000002332331': (-1, 12, 2),
    '0000000000_000003233231': (-1, 12, 2),
    '0000000000_000003323321': (-1, 7, 2),
    '0000000000_000011332332': (-1, 3, 2),
    '0000000000_000012233232': (-1, 3, 2),
    '0000000000_000012323322': (-1, 3, 2),
    '0000000000_000042232332': (-1, 12, 2),
    '0000000000_000043133232': (-1, 12, 2),
    '0000000000_000043223322': (-1, 15, 2),
    '0000000000_0000g2322332': (-1, 5, 2),
    '0000000000_0000g3223232': (-1, 5, 2),
    '0000000000_0000g3313322': (-1, 4, 2),
    '0000000000_000101332332': (-1, 12, 2),
    '0000000000_000102233232': (-1, 12, 2),
    '0000000000_000102323322': (-1, 12, 2),
    '0000000000_000402232332': (-1, 12, 2),
    '0000000000_000403133232': (-1, 12, 2),
    '0000000000_000403223322': (-1, 12, 2),
    '0000000000_000g02322332': (-1, 3, 2),
    '0000000000_000g03223232': (-1, 3, 2),
    '0000000000_000g03313322': (-1, 1, 2),
    '0000000000_001001332332': (-1, 12, 2),
    '0000000000_001002233232': (-1, 12, 2),
    '0000000000_001002323322': (-1, 13, 2),
    '0000000000_004002232332': (-1, 12, 2),
    '0000000000_004003133232': (-1, 12, 2),
    '0000000000_004003223322': (-1, 13, 2),
    '0000000000_00g002322332': (-1, 12, 2),
    '0000000000_00g003223232': (-1, 12, 2),
    '0000000000_00g003313322': (-1, 11, 2),
    '0000000000_00g023312321': (-1, 12, 2),
    '0000000000_00g083313221': (-1, 15, 2),
    '0000000000_00g0w3313311': (-1, 12, 2),
    '0000000000_00g203312321': (-1, 12, 2),
    '0000000000_00g803313221': (-1, 1, 2),
    '0000000000_00gw03313311': (-1, 12, 2),
    '0000000000_010001332332': (-1, 12, 2),
    '0000000000_010002233232': (-1, 12, 2),
    '0000000000_010002323322': (-1, 12, 2),
    '0000000000_02g003312321': (-1, 12, 2),
    '0000000000_040002232332': (-1, 12, 2),
    '0000000000_040003133232': (-1, 12, 2),
    '0000000000_040003223322': (-1, 12, 2),
    '0000000000_08g003313221': (-1, 12, 2),
    '0000000000_0g0002322332': (-1, 3, 2),
    '0000000000_0g0003223232': (-1, 3, 2),
    '0000000000_0g0003313322': (-1, 0, 2),
    '0000000000_0g0022321331': (-1, 3, 2),
    '0000000000_0g0023222231': (-1, 3, 2),
    '0000000000_0g0082322231': (-1, 3, 2),
    '0000000000_0g0083223131': (-1, 3, 2),
    '0000000000_0g00w2322321': (-1, 3, 2),
    '0000000000_0g00w3223221': (-1, 3, 2),
    '0000000000_0g0202321331': (-1, 3, 2),
    '0000000000_0g0203222231': (-1, 3, 2),
    '0000000000_0g0802322231': (-1, 3, 2),
    '0000000000_0g0803223131': (-1, 3, 2),
    '0000000000_0g0w02322321': (-1, 3, 2),
    '0000000000_0g0w03223221': (-1, 3, 2),
    '0000000000_0g2002321331': (-1, 0, 2),
    '0000000000_0g2003222231': (-1, 0, 2),
    '0000000000_0g8002322231': (-1, 3, 2),
    '0000000000_0g8003223131': (-1, 3, 2),
    '0000000000_0gw002322321': (-1, 3, 2),
    '0000000000_0gw003223221': (-1, 3, 2),
    '0000000000_0wg003313311': (-1, 5, 2),
    '0000000000_20g003312321': (-1, 11, 1),
    '0000000000_2g0002321331': (-1, 3, 2),
    '0000000000_2g0003222231': (-1, 3, 2),
    '0000000000_80g003313221': (-1, 3, 2),
    '0000000000_8g0002322231': (-1, 3, 2),
    '0000000000_8g0003223131': (-1, 3, 2),
    '0000000000_w0g003313311': (-1, 12, 2),
    '0000000000_wg0002322321': (-1, 15, 2),
    '0000000000_wg0003223221': (-1, 15, 2),
    '0000000000g0000_2322332': (-1, 0, 2),
    '0000000000g0000_3223232': (-1, 0, 2),
    '0000000000g0000_3313322': (-1, 9, 2),
    '0000000000g000_02322332': (-1, 5, 2),
    '0000000000g000_03223232': (-1, 5, 2),
    '0000000000g000_03313322': (-1, 9, 2),
    '0000000000g00_002322332': (-1, 0, 2),
    '0000000000g00_003223232': (-1, 0, 2),
    '0000000000g00_003313322': (-1, 3, 2),
    '0000000000g0_0002322332': (-1, 5, 2),
    '0000000000g0_0003223232': (-1, 5, 2),
    '0000000000g0_0003313322': (-1, 9, 2),
    '0000000000g0_0022321331': (-1, 5, 2),
    '0000000000g0_0023222231': (-1, 5, 2),
    '0000000000g0_0082322231': (-1, 5, 2),
    '0000000000g0_0083223131': (-1, 5, 2),
    '0000000000g0_00w2322321': (-1, 5, 2),
    '0000000000g0_00w3223221': (-1, 5, 2),
    '0000000000g0_0202321331': (-1, 5, 2),
    '0000000000g0_0203222231': (-1, 5, 2),
    '0000000000g0_0802322231': (-1, 5, 2),
    '0000000000g0_0803223131': (-1, 5, 2),
    '0000000000g0_0w02322321': (-1, 5, 2),
    '0000000000g0_0w03223221': (-1, 5, 2),
    '0000000000g0_2002321331': (-1, 5, 2),
    '0000000000g0_2003222231': (-1, 5, 2),
    '0000000000g0_8002322231': (-1, 5, 2),
    '0000000000g0_8003223131': (-1, 5, 2),
    '0000000000g0_w002322321': (-1, 9, 2),
    '0000000000g0_w003223221': (-1, 9, 2),
    '0000000000g2_0002321331': (-1, 5, 2),
    '0000000000g2_0003222231': (-1, 5, 2),
    '0000000000g8_0002322231': (-1, 5, 2),
    '0000000000g8_0003223131': (-1, 5, 2),
    '0000000000gw_0002322321': (-1, 5, 2),
    '0000000000gw_0003223221': (-1, 5, 2),
    '0000000000w000g_3313311': (-1, 6, 2),
    '0000000000w0_g003313311': (13, 5, 2),
    '0000000000w_g0002322321': (-1, 6, 2),
    '0000000000w_g0003223221': (-1, 6, 2),
    '00000000010_00001332332': (-1, 5, 2),
    '00000000010_00002233232': (-1, 5, 2),
    '00000000010_00002323322': (-1, 14, 2),
    '0000000001_000001332332': (-1, 9, 2),
    '0000000001_000002233232': (-1, 13, 2),
    '0000000001_000002323322': (-1, 3, 2),
    '00000000020_g0002321331': (-1, 5, 2),
    '00000000020_g0003222231': (-1, 5, 2),
    '00000000020g000_3312321': (-1, 9, 2),
    '0000000002_00g003312321': (-1, 12, 2),
    '0000000002_0g0002321331': (-1, 13, 2),
    '0000000002_0g0003222231': (-1, 3, 2),
    '0000000002g0_0002321331': (-1, 5, 2),
    '0000000002g0_0003222231': (-1, 5, 2),
    '00000000040_00002232332': (-1, 5, 2),
    '00000000040_00003133232': (-1, 5, 2),
    '00000000040_00003223322': (-1, 5, 2),
    '0000000004_000002232332': (-1, 9, 2),
    '0000000004_000003133232': (-1, 9, 2),
    '0000000004_000003223322': (-1, 9, 2),
    '00000000080_g0002322231': (-1, 6, 2),
    '00000000080_g0003223131': (-1, 6, 2),
    '00000000080g000_3313221': (-1, 9, 2),
    '0000000008_00g003313221': (-1, 6, 2),
    '0000000008_0g0002322231': (-1, 3, 2),
    '0000000008_0g0003223131': (-1, 3, 2),
    '0000000008g0_0002322231': (-1, 5, 2),
    '0000000008g0_0003223131': (-1, 5, 2),
    '000000000_0100001332332': (-1, 15, 2),
    '000000000_0100002233232': (-1, 15, 2),
    '000000000_0100002323322': (-1, 15, 2),
    '000000000_02000g2321331': (-1, 0, 2),
    '000000000_02000g3222231': (-1, 0, 2),
    '000000000_0200g03312321': (-1, 15, 2),
    '000000000_0400002232332': (-1, 15, 2),
    '000000000_0400003133232': (-1, 15, 2),
    '000000000_0400003223322': (-1, 15, 2),
    '000000000_08000g2322231': (-1, 0, 2),
    '000000000_08000g3223131': (-1, 0, 2),
    '000000000_0800g03313221': (-1, 15, 2),
    '000000000_0g00002322332': (-1, 15, 2),
    '000000000_0g00003223232': (-1, 15, 2),
    '000000000_0g00003313322': (-1, 7, 2),
    '000000000_0w000g2322321': (-1, 0, 2),
    '000000000_0w000g3223221': (-1, 0, 2),
    '000000000_0w00g03313311': (-1, 15, 2),
    '000000000_g000002322332': (-1, 0, 2),
    '000000000_g000003223232': (-1, 0, 2),
    '000000000_g000003313322': (-1, 12, 2),
    '000000000_w0000g2322321': (-1, 0, 2),
    '000000000_w0000g3223221': (-1, 0, 2),
    '000000000_w000g03313311': (-1, 15, 2),
    '000000000g02000_2321331': (-1, 6, 2),
    '000000000g02000_3222231': (-1, 6, 2),
    '000000000g08000_2322231': (-1, 6, 2),
    '000000000g08000_3223131': (-1, 6, 2),
    '000000000g0_00002322332': (-1, 5, 2),
    '000000000g0_00003223232': (-1, 5, 2),
    '000000000g0_00003313322': (-1, 6, 2),
    '000000000g0w000_2322321': (-1, 6, 2),
    '000000000g0w000_3223221': (-1, 6, 2),
    '000000000gw0000_2322321': (-1, 6, 2),
    '000000000gw0000_3223221': (-1, 6, 2),
    '000000000w0_g0002322321': (-1, 5, 2),
    '000000000w0_g0003223221': (-1, 5, 2),
    '000000000w0g000_3313311': (-1, 2, 2),
    '00000000100_00001332332': (-1, 12, 2),
    '00000000100_00002233232': (-1, 12, 2),
    '00000000100_00002323322': (-1, 0, 2),
    '00000000200_g0002321331': (-1, 0, 2),
    '00000000200_g0003222231': (-1, 0, 2),
    '00000000200g000_3312321': (-1, 9, 2),
    '00000000400_00002232332': (-1, 0, 2),
    '00000000400_00003133232': (-1, 0, 2),
    '00000000400_00003223322': (-1, 8, 2),
    '00000000800_g0002322231': (-1, 0, 2),
    '00000000800_g0003223131': (-1, 0, 2),
    '00000000800g000_3313221': (11, 8, 2),
    '00000000_00g00002322332': (-1, 15, 2),
    '00000000_00g00003223232': (-1, 15, 2),
    '00000000_00g00003313322': (-1, 15, 2),
    '00000000_00w000g2322321': (-1, 6, 2),
    '00000000_00w000g3223221': (-1, 6, 2),
    '00000000g00w_0003313311': (-1, 10, 2),
    '0000000100000_001332332': (-1, 6, 2),
    '0000000100000_002233232': (-1, 6, 2),
    '0000000100000_002323322': (-1, 7, 2),
    '000000010000_0001332332': (-1, 5, 2),
    '000000010000_0002233232': (-1, 5, 2),
    '000000010000_0002323322': (-1, 7, 2),
    '000000010_0000001332332': (-1, 15, 2),
    '000000010_0000002233232': (-1, 15, 2),
    '000000010_0000002323322': (-1, 7, 2),
    '00000001_00000001332332': (-1, 7, 2),
    '00000001_00000002233232': (-1, 7, 2),
    '00000001_00000002323322': (-1, 10, 2),
    '000000020000_g003312321': (-1, 5, 2),
    '00000002000_g0002321331': (-1, 6, 2),
    '00000002000_g0003222231': (-1, 6, 2),
    '0000000200_00g003312321': (-1, 15, 2),
    '0000000200_0g0002321331': (-1, 3, 2),
    '0000000200_0g0003222231': (-1, 3, 2),
    '0000000200g0_0002321331': (-1, 5, 2),
    '0000000200g0_0003222231': (-1, 5, 2),
    '000000020_00000g2321331': (-1, 0, 2),
    '000000020_00000g3222231': (-1, 12, 2),
    '000000020_0000g03312321': (-1, 15, 2),
    '000000020g00000_2321331': (-1, 6, 2),
    '000000020g00000_3222231': (-1, 6, 2),
    '00000002_000000g2321331': (-1, 5, 2),
    '00000002_000000g3222231': (-1, 5, 2),
    '00000002g000_0003312321': (-1, 13, 2),
    '0000000400000_002232332': (-1, 7, 2),
    '0000000400000_003133232': (-1, 7, 2),
    '0000000400000_003223322': (-1, 7, 2),
    '000000040000_0002232332': (-1, 5, 2),
    '000000040000_0003133232': (-1, 5, 2),
    '000000040000_0003223322': (-1, 7, 2),
    '000000040_0000002232332': (-1, 15, 2),
    '000000040_0000003133232': (-1, 15, 2),
    '000000040_0000003223322': (-1, 7, 2),
    '00000004_00000002232332': (-1, 7, 2),
    '00000004_00000003133232': (-1, 7, 2),
    '00000004_00000003223322': (-1, 7, 2),
    '000000080000_g003313221': (-1, 7, 2),
    '00000008000_g0002322231': (-1, 6, 2),
    '00000008000_g0003223131': (-1, 6, 2),
    '0000000800_00g003313221': (-1, 7, 2),
    '0000000800_0g0002322231': (-1, 3, 2),
    '0000000800_0g0003223131': (-1, 3, 2),
    '0000000800g0_0002322231': (-1, 5, 2),
    '0000000800g0_0003223131': (-1, 5, 2),
    '000000080_00000g2322231': (-1, 0, 2),
    '000000080_00000g3223131': (-1, 0, 2),
    '000000080_0000g03313221': (-1, 15, 2),
    '000000080g00000_2322231': (-1, 6, 2),
    '000000080g00000_3223131': (-1, 6, 2),
    '00000008_000000g2322231': (-1, 3, 2),
    '00000008_000000g3223131': (-1, 3, 2),
    '00000008g000_0003313221': (8, 10, 2),
    '0000000_00000g002322332': (-1, 0, 2),
    '0000000_00000g003223232': (-1, 0, 2),
    '0000000_00000g003313322': (-1, 14, 2),
    '0000000_000010001332332': (-1, 12, 2),
    '0000000_000010002233232': (-1, 12, 2),
    '0000000_000010002323322': (-1, 9, 2),
    '0000000_000040002232332': (-1, 12, 2),
    '0000000_000040003133232': (-1, 12, 2),
    '0000000_000040003223322': (-1, 12, 2),
    '0000000_0000g0002322332': (-1, 0, 2),
    '0000000_0000g0003223232': (-1, 0, 2),
    '0000000_0000g0003313322': (-1, 0, 2),
    '0000000_010000001332332': (-1, 9, 2),
    '0000000_010000002233232': (-1, 9, 2),
    '0000000_010000002323322': (-1, 10, 2),
    '0000000_040000002232332': (-1, 9, 2),
    '0000000_040000003133232': (-1, 9, 2),
    '0000000_040000003223322': (-1, 9, 2),
    '0000000_0g0000002322332': (-1, 0, 2),
    '0000000_0g0000003223232': (-1, 0, 2),
    '0000000_0g0000003313322': (-1, 0, 2),
    '0000000_g00000002322332': (-1, 9, 2),
    '0000000_g00000003223232': (-1, 9, 2),
    '0000000_g00000003313322': (-1, 12, 2),
    '0000000_g00000023312321': (-1, 10, 2),
    '0000000_g00000083313221': (-1, 10, 2),
    '0000000_g000000w3313311': (-1, 10, 2),
    '0000000_g00000203312321': (-1, 12, 2),
    '0000000_g00000803313221': (-1, 14, 2),
    '0000000_g00000w03313311': (-1, 12, 2),
    '0000000_g00002003312321': (-1, 9, 2),
    '0000000_g00008003313221': (-1, 12, 2),
    '0000000_g0000w003313311': (-1, 0, 2),
    '0000000_g00020003312321': (-1, 12, 2),
    '0000000_g00080003313221': (-1, 12, 2),
    '0000000_g000w0003313311': (-1, 10, 2),
    '0000000_g00200003312321': (-1, 10, 2),
    '0000000_g00800003313221': (-1, 0, 2),
    '0000000_g00w00003313311': (-1, 9, 2),
    '0000000_g02000003312321': (-1, 10, 2),
    '0000000_g08000003313221': (-1, 10, 2),
    '0000000_g0w000003313311': (-1, 12, 2),
    '0000000_g20000003312321': (-1, 9, 2),
    '0000000_g80000003313221': (-1, 9, 2),
    '0000000_gw0000003313311': (-1, 0, 2),
    '0000000g0000_0002322332': (-1, 10, 2),
    '0000000g0000_0003223232': (-1, 10, 2),
    '0000000g0000_0003313322': (-1, 2, 2),
    '0000000g00_00w003313311': (-1, 3, 2),
    '0000000g00_020003312321': (-1, 3, 2),
    '0000000g00_080003313221': (-1, 12, 2),
    '0000000g00_0w0003313311': (-1, 5, 2),
    '0000000g02_000003312321': (-1, 3, 2),
    '0000000g08_000003313221': (-1, 3, 2),
    '0000000g0_0000002322332': (-1, 0, 2),
    '0000000g0_0000003223232': (-1, 0, 2),
    '0000000g0_0000003313322': (-1, 2, 2),
    '0000000g0w_000003313311': (-1, 4, 2),
    '0000000g20_000003312321': (-1, 8, 1),
    '0000000g80_000003313221': (-1, 4, 2),
    '0000000g_00000023312321': (-1, 15, 2),
    '0000000g_00000083313221': (-1, 15, 2),
    '0000000g_000000w3313311': (-1, 6, 2),
    '0000000g_00000203312321': (-1, 15, 2),
    '0000000g_00000803313221': (-1, 6, 2),
    '0000000g_00000w03313311': (-1, 3, 2),
    '0000000g_00002003312321': (-1, 15, 2),
    '0000000g_00008003313221': (-1, 15, 2),
    '0000000g_0000w003313311': (-1, 3, 2),
    '0000000g_00020003312321': (-1, 3, 2),
    '0000000g_00080003313221': (-1, 6, 2),
    '0000000g_000w0003313311': (-1, 6, 2),
    '0000000g_00200003312321': (-1, 15, 2),
    '0000000g_00800003313221': (-1, 6, 2),
    '0000000g_00w00003313311': (-1, 15, 2),
    '0000000g_02000003312321': (-1, 6, 2),
    '0000000g_08000003313221': (-1, 15, 2),
    '0000000g_0w000003313311': (-1, 15, 2),
    '0000000g_20000003312321': (-1, 6, 2),
    '0000000g_80000003313221': (-1, 3, 2),
    '0000000g_w0000003313311': (-1, 3, 2),
    '0000000gw0_000003313311': (-1, 3, 2),
    '0000000w0000_g003313311': (-1, 5, 2),
    '0000000w000_g0002322321': (-1, 0, 2),
    '0000000w000_g0003223221': (-1, 5, 2),
    '0000000w00_0g0002322321': (-1, 3, 2),
    '0000000w00_0g0003223221': (-1, 3, 2),
    '0000000w00g0_0002322321': (-1, 9, 2),
    '0000000w00g0_0003223221': (-1, 9, 2),
    '0000000w0_00000g2322321': (-1, 0, 2),
    '0000000w0_00000g3223221': (-1, 0, 2),
    '0000000w0_0000g03313311': (-1, 15, 2),
    '0000000w0g00000_2322321': (-1, 5, 2),
    '0000000w0g00000_3223221': (-1, 5, 2),
    '0000000w_000000g2322321': (-1, 6, 2),
    '0000000w_000000g3223221': (-1, 6, 2),
    '0000000wg000_0003313311': (-1, 10, 2),
    '000000100000_0001332332': (-1, 10, 2),
    '000000100000_0002233232': (-1, 10, 2),
    '000000100000_0002323322': (-1, 6, 2),
    '000000100_0000001332332': (-1, 6, 2),
    '000000100_0000002233232': (-1, 6, 2),
    '000000100_0000002323322': (-1, 6, 2),
    '000000200000_g003312321': (-1, 5, 2),
    '00000020000_g0002321331': (-1, 6, 2),
    '00000020000_g0003222231': (-1, 6, 2),
    '0000002000_0g0002321331': (-1, 3, 2),
    '0000002000_0g0003222231': (-1, 3, 2),
    '0000002000g0_0002321331': (-1, 5, 2),
    '0000002000g0_0003222231': (-1, 5, 2),
    '000000200_00000g2321331': (-1, 6, 2),
    '000000200_00000g3222231': (-1, 6, 2),
    '000000200_0000g03312321': (-1, 15, 2),
    '000000200g00000_2321331': (-1, 6, 2),
    '000000200g00000_3222231': (-1, 6, 2),
    '00000020_000000g2321331': (-1, 6, 2),
    '00000020_000000g3222231': (-1, 6, 2),
    '000000400000_0002232332': (-1, 5, 2),
    '000000400000_0003133232': (-1, 10, 2),
    '000000400000_0003223322': (-1, 6, 2),
    '000000400_0000002232332': (-1, 6, 2),
    '000000400_0000003133232': (-1, 6, 2),
    '000000400_0000003223322': (-1, 6, 2),
    '000000800000_g003313221': (13, 10, 2),
    '00000080000_g0002322231': (-1, 6, 2),
    '00000080000_g0003223131': (-1, 6, 2),
    '0000008000_0g0002322231': (-1, 3, 2),
    '0000008000_0g0003223131': (-1, 3, 2),
    '0000008000g0_0002322231': (-1, 5, 2),
    '0000008000g0_0003223131': (-1, 5, 2),
    '000000800_00000g2322231': (-1, 6, 2),
    '000000800_00000g3223131': (-1, 6, 2),
    '000000800_0000g03313221': (-1, 6, 2),
    '000000800g00000_2322231': (-1, 6, 2),
    '000000800g00000_3223131': (-1, 6, 2),
    '00000080_000000g2322231': (-1, 6, 2),
    '00000080_000000g3223131': (-1, 6, 2),
    '000000_0000010001332332': (-1, 15, 2),
    '000000_0000010002233232': (-1, 0, 2),
    '000000_0000010002323322': (-1, 0, 2),
    '000000_00000200g2321331': (-1, 0, 2),
    '000000_00000200g3222231': (-1, 0, 2),
    '000000_0000040002232332': (-1, 0, 2),
    '000000_0000040003133232': (-1, 0, 2),
    '000000_0000040003223322': (-1, 12, 2),
    '000000_00000800g2322231': (-1, 0, 2),
    '000000_00000800g3223131': (-1, 0, 2),
    '000000_00000g0002322332': (-1, 9, 2),
    '000000_00000g0003223232': (-1, 9, 2),
    '000000_00000g0003313322': (-1, 1, 2),
    '000000_00000w00g2322321': (-1, 0, 2),
    '000000_00000w00g3223221': (-1, 0, 2),
    '000000_0000g20003312321': (-1, 15, 2),
    '000000_0000g80003313221': (-1, 15, 2),
    '000000_0000gw0003313311': (-1, 15, 2),
    '000000_00g0000002322332': (-1, 0, 2),
    '000000_00g0000003223232': (-1, 0, 2),
    '000000_00g0000003313322': (-1, 12, 2),
    '000000_00w00000g2322321': (-1, 0, 2),
    '000000_00w00000g3223221': (-1, 0, 2),
    '000000_00w0g00003313311': (-1, 15, 2),
    '000000_02000000g2321331': (-1, 0, 2),
    '000000_02000000g3222231': (-1, 0, 2),
    '000000_0200g00003312321': (-1, 8, 2),
    '000000_08000000g2322231': (-1, 0, 2),
    '000000_08000000g3223131': (-1, 0, 2),
    '000000_0800g00003313221': (-1, 8, 2),
    '000000_0w000000g2322321': (-1, 0, 2),
    '000000_0w000000g3223221': (-1, 0, 2),
    '000000_0w00g00003313311': (-1, 15, 2),
    '000000g00000200_2321331': (-1, 9, 2),
    '000000g00000200_3222231': (-1, 9, 2),
    '000000g00000800_2322231': (-1, 9, 2),
    '000000g00000800_3223131': (-1, 9, 2),
    '000000g00000_0002322332': (-1, 3, 2),
    '000000g00000_0003223232': (-1, 3, 2),
    '000000g00000_0003313322': (-1, 2, 2),
    '000000g00000w00_2322321': (-1, 2, 2),
    '000000g00000w00_3223221': (-1, 2, 2),
    '000000g00w00000_2322321': (-1, 5, 2),
    '000000g00w00000_3223221': (-1, 1, 2),
    '000000g02000000_2321331': (-1, 9, 2),
    '000000g02000000_3222231': (-1, 9, 2),
    '000000g08000000_2322231': (-1, 9, 2),
    '000000g08000000_3223131': (-1, 9, 2),
    '000000g0w000000_2322321': (-1, 9, 2),
    '000000g0w000000_3223221': (-1, 9, 2),
    '000000w00000_g003313311': (-1, 5, 2),
    '000000w0000_g0002322321': (-1, 0, 2),
    '000000w0000_g0003223221': (-1, 0, 2),
    '000000w000_0g0002322321': (-1, 3, 2),
    '000000w000_0g0003223221': (-1, 15, 2),
    '000000w000g0_0002322321': (-1, 5, 2),
    '000000w000g0_0003223221': (-1, 5, 2),
    '000000w0_000000g2322321': (-1, 5, 2),
    '000000w0_000000g3223221': (-1, 5, 2),
    '00000_020000g0002321331': (-1, 3, 2),
    '00000_020000g0003222231': (-1, 3, 2),
    '00000_080000g0002322231': (-1, 3, 2),
    '00000_080000g0003223131': (-1, 3, 2),
    '00000_0w0000g0002322321': (-1, 15, 2),
    '00000_0w0000g0003223221': (-1, 15, 2),
    '00000g020000_0002321331': (-1, 9, 2),
    '00000g020000_0003222231': (-1, 9, 2),
    '00000g080000_0002322231': (-1, 10, 2),
    '00000g080000_0003223131': (-1, 10, 2),
    '00000g0w0000_0002322321': (-1, 10, 2),
    '00000g0w0000_0003223221': (-1, 10, 2),
    '000100000000_0001332332': (-1, 3, 2),
    '000100000000_0002233232': (-1, 3, 2),
    '000100000000_0002323322': (-1, 13, 2),
    '000200000000_g003312321': (-1, 5, 2),
    '00020000000_g0002321331': (-1, 0, 2),
    '00020000000_g0003222231': (-1, 0, 2),
    '0002000000_0g0002321331': (-1, 3, 2),
    '0002000000_0g0003222231': (-1, 3, 2),
    '0002000000g0_0002321331': (-1, 3, 2),
    '0002000000g0_0003222231': (-1, 3, 2),
    '00020000_000000g2321331': (-1, 3, 2),
    '00020000_000000g3222231': (-1, 3, 2),
    '000400000000_0002232332': (-1, 3, 2),
    '000400000000_0003133232': (-1, 3, 2),
    '000400000000_0003223322': (-1, 3, 2),
    '000800000000_g003313221': (13, 11, 2),
    '00080000000_g0002322231': (-1, 0, 2),
    '00080000000_g0003223131': (-1, 0, 2),
    '0008000000_0g0002322231': (-1, 3, 2),
    '0008000000_0g0003223131': (-1, 3, 2),
    '0008000000g0_0002322231': (-1, 3, 2),
    '0008000000g0_0003223131': (-1, 3, 2),
    '00080000_000000g2322231': (-1, 3, 2),
    '00080000_000000g3223131': (-1, 3, 2),
    '000_00000000g0002322332': (-1, 5, 2),
    '000_00000000g0003223232': (-1, 5, 2),
    '000_00000000g0003313322': (-1, 6, 2),
    '000_000000g0w0002322321': (-1, 5, 2),
    '000_000000g0w0003223221': (-1, 5, 2),
    '000_000g0000w0003313311': (-1, 5, 2),
    '000g00000000w0_02322321': (-1, 0, 2),
    '000g00000000w0_03223221': (-1, 0, 2),
    '000g000000_0w0002322321': (-1, 15, 2),
    '000g000000_0w0003223221': (-1, 4, 2),
    '000g0000200000_02321331': (-1, 0, 2),
    '000g0000200000_03222231': (-1, 0, 2),
    '000g0000800000_02322231': (-1, 0, 2),
    '000g0000800000_03223131': (-1, 9, 2),
    '000g0000w00000_02322321': (-1, 0, 2),
    '000g0000w00000_03223221': (-1, 0, 2),
    '000g2000000000_02321331': (-1, 0, 2),
    '000g2000000000_03222231': (-1, 5, 2),
    '000g8000000000_02322231': (-1, 5, 2),
    '000g8000000000_03223131': (-1, 5, 2),
    '000g_0000000000w2322321': (-1, 9, 2),
    '000g_0000000000w3223221': (-1, 10, 2),
    '000g_000000000w02322321': (-1, 9, 2),
    '000g_000000000w03223221': (-1, 9, 2),
}

def book_key(state, k):
    """Key of the position after symmetry k"""
    slots, sym = state.slots, SYM[k]
    cells = [""] * 16
    for i in range(16):
        b = 3 * i
        cells[sym[i]] = _B64[slots[b] + 4 * slots[b + 1] + 16 * slots[b + 2]]
    res = state.res
    return "".join(cells) + "%d%d%d%d%d%d%d" % (res[1][0], res[1][1], res[1][2],
                                               res[2][0], res[2][1], res[2][2], state.to_move)


def canonical(state):
    """Return smallest key over the 8 symmetries, the symmetry that gives it"""
    return min((book_key(state, k), k) for k in range(8))


def book_move(state):
    """The book move for this position mapped back to the real board, or None"""
    key, k = canonical(state)
    entry = BOOK.get(key)
    if entry is None:
        return None
    src, dest, size = entry
    inv = SYM_INV[k]
    mv = Move._unchecked(None if src < 0 else CELL[inv[src]], CELL[inv[dest]], size)
    return mv if mv in state.moves() else None
