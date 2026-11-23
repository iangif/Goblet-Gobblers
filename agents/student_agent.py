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

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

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
        return random_move(board, reserves, player)
