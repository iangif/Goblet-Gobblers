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
import time

# ===================================================================================
# CONSTANTS
# ===================================================================================

WIN_SCORE = 1_000_000 # score of a won position
EVAL_BOUND = 100_000 # bound on eval function
TIME_BUDGET = 1.6 # seconds allowed per step
MAX_DEPTH = 7 # max depth 2 for baseline search
DEBUG_LOG = True # prints one line per move;

CELL = [(r, c) for r in range(4) for c in range(4)]   # cell index -> (row, col)
IDX = {rc: i for i, rc in enumerate(CELL)}             # (row, col) -> cell index

# ===================================================================================
# STATE
# 
# Search and evaluation interact with the position through these methods.
# For now, they just wrap the given helper's, but later, we can try to optimize them.
# ===================================================================================


# class State:
#     """Game position & whose turn it is."""

#     def __init__(self, board, reserves, to_move, ply, lines, history=None):
#         self.board = board
#         self.reserves = reserves
#         self.to_move = to_move
#         self.ply = ply
#         self.lines = lines
#         self._history = []
#         self.killers = {} # distance from the root -> the 2 latest moves that caused a cutoff there
#         self.history = history if history is not None else {} # move -> how often it caused cutoffs

#     def moves(self):
#         """Return a list of all valid moves."""
#         return get_valid_moves(self.board, self.reserves, self.to_move)

#     def play(self, mv):
#         """Executes a move on the board and updates whose turn it is."""
#         self._history.append((self.board, self.reserves))
#         self.board, self.reserves = copy_state(self.board, self.reserves)
#         execute_move(self.board, self.reserves, self.to_move, mv)
#         self.to_move = 3 - self.to_move
#         self.ply += 1

#     def undo(self):
#         """Undo the most recent move and restore the state."""
#         self.board, self.reserves = self._history.pop()
#         self.to_move = 3 - self.to_move
#         self.ply -= 1
    
#     def winner(self):
#         """Return the winner right after `last_mover` moved: 1 or 2, or 0 if nobody has a line."""
#         last_mover = 3 - self.to_move
#         return check_winner(self.board, last_mover)

#     def is_draw(self):
#         """Return whether the current state results in a draw."""
#         return self.ply >= MAX_PLIES

#     def tops(self):
#         """
#         Return the top piece of every cell as two 4 x 4 arrays, (owners, sizes)
#         using the helper function. Returns lists instead since access is faster.
#         """
#         owners, sizes = top_view(self.board)
#         return owners.tolist(), sizes.tolist()

class State:
    """Game position stored as plain Python lists (no numpy in the search loop).

    slots[3*cell + size] = owner of the piece of that size in that cell (0 if none)
    top_owner[cell] / top_size[cell] = the visible piece (size -1: empty, 99: obstacle)
    res[player][size] = pieces left in the reserve
    """

    def __init__(self, board, reserves, to_move, ply, lines, history=None):
        self.to_move = to_move
        self.ply = ply
        self.killers = {}
        self.history = history if history is not None else {}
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
        if mv.src is None:
            self.res[p][size] -= 1
        else:
            src = IDX[mv.src]
            slots[3 * src + size] = 0
            self._retop(src)
        old_o, old_s = top_owner[dest], top_size[dest]
        slots[3 * dest + size] = p
        top_owner[dest] = p
        top_size[dest] = size
        self.undo_stack.append((src, dest, size, old_o, old_s))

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
        src, dest, size, old_o, old_s = self.undo_stack.pop()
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
#
# Eval(state) = sum over live lines of [value(line, player) - value(line, opponent)]
#   where player is the side to move, so a positive score is good for the side to move.
#   NOTE: we are using the negamax convention because the game is:
#       (i) two-player and
#       (ii) zero-sum.
#
# value(line, x) = GROWTH[n]
#                  * (average "size weight" of x's pieces in the line)
#                  * (product of discounts for the opponent's cells in the line)
#   where:
#       - n is the number of x's top pices in the line
#       - GROWTH is the score associated to each n
#       - size weights increase as the size increases since larger pieces are safer
#       - discounts reduce the value of a line based on on the opponent's
#         cells in the same line
#         NOTE: a line that has an opponent's large has value=0
# ===================================================================================

# Both indexed by SMALL, MEDIUM, LARGE
OPP_DISCOUNT = (0.5, 0.25, 0.0)
SIZE_WEIGHT = (1.0, 1.5, 2.0)

# GROWTH[n] for n pieces in a line
GROWTH = (0.0, 1.0, 10.0, 100.0, 1000.0)


# def line_value(owners, sizes, line, x):
#     """Return a value representing how promising a line is for player x."""
#     n = 0 # x's top pieces in the line
#     weight_sum = 0.0 # sum of size weights
#     discount = 1.0 # product of discounts for the opponent's cells

#     # Process each cell in the line
#     for (r, c) in line:
#         owner = owners[r][c]
        
#         # player's piece is on top
#         if owner == x:
#             n += 1
#             weight_sum += SIZE_WEIGHT[sizes[r][c]]
        
#         # opponent's piece is on top
#         elif owner != EMPTY:
#             discount *= OPP_DISCOUNT[sizes[r][c]]
#             if discount == 0.0:
#                 # if the opponent has a large piece in the line,
#                 # automatically return 0
#                 return 0.0
    
#     # player has no pieces in the line
#     if n == 0:
#         return 0.0

#     return GROWTH[n] * (weight_sum / n) * discount

def line_value(owners, sizes, line, x):
    """Return a value representing how promising a line is for player x."""
    n = 0 # x's top pieces in the line
    weight_sum = 0.0 # sum of size weights
    discount = 1.0 # product of discounts for the opponent's cells

    for i in line:
        owner = owners[i]
        if owner == x:
            n += 1
            weight_sum += SIZE_WEIGHT[sizes[i]]
        elif owner != EMPTY:
            discount *= OPP_DISCOUNT[sizes[i]]
            if discount == 0.0:
                return 0.0

    if n == 0:
        return 0.0

    return GROWTH[n] * (weight_sum / n) * discount

# def evaluate(state):
#     """Evaluate a state position to get a heuristic score of a NON-terminal position.
#     The evaluation is from state.to_move's point of view (consistent with negamax).

#     Positive --> good for the side to move.
#     """
#     owners, sizes = state.tops()
#     me = state.to_move
#     opp = 3 - me
#     score = 0.0
#     for line in state.lines:
#         score += line_value(owners, sizes, line, me) - line_value(owners, sizes, line, opp)
#     return score

def evaluate(state):
    """Evaluate a state position (from state.to_move's point of view)."""
    owners, sizes = state.top_owner, state.top_size
    me = state.to_move
    opp = 3 - me
    score = 0.0
    for line in state.lines:
        score += line_value(owners, sizes, line, me) - line_value(owners, sizes, line, opp)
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

    if depth == 0: # Max depth reached; used heuristic to determine who is winning
            return evaluate(state)
    moves = state.moves()
    if not moves: # No legal moves --> they lose
        return -(WIN_SCORE - dist)

    best = -float("inf")
    # Recursive search with alpha-beta pruning
    for mv in order_moves(moves, state, dist):
        state.play(mv)
        
        try: # Recursivly evaluate the opponent's response
            val = -negamax(state, depth - 1, -beta, -alpha, root_ply, deadline)
        finally: 
            state.undo() # always undo the move so board state stays clean for next loop iteration
        if val > best: # track highest score 
            best = val
        if best > alpha: # update alpha, best score so far
            alpha = best
        if alpha >= beta: # Pruning
            record_cutoff(state, dist, mv, depth)
            break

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

        state = State(board, reserves, player, ply, self.lines, self.history)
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

