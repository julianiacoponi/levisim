"""
Comparison of one spectrum or noise vector calculated by several methods, for the method-equivalence tests
"""
import itertools

import numpy as np

# the largest relative difference that is allowed at any point
RELATIVE_THRESHOLDS = {'very easy': 1e-3, 'easy': 1e-6, 'hard': 1e-10, 'very hard': 1e-12}


def threshold_for_difficulty_level(difficulty_level):
    """The largest relative difference that a difficulty level allows at any point"""
    if difficulty_level not in RELATIVE_THRESHOLDS:
        raise ValueError(f'Unknown difficulty_level {difficulty_level!r}; expected one of {list(RELATIVE_THRESHOLDS)}')
    return RELATIVE_THRESHOLDS[difficulty_level]


class RelativeDifferenceTooHigh(Exception):
    """Two calculations differ by more than the allowed relative difference"""


def assert_arrays_agree_within_threshold(array_dict, difficulty_level='very hard'):
    """
    Every two arrays of {name: array} agree at every point: |B - A| ≤ threshold·|A|

    There is no allowance for a mean or for a few points: an error at one resonance is a few points.
    """
    threshold = threshold_for_difficulty_level(difficulty_level)
    for (name_a, A), (name_b, B) in itertools.combinations(array_dict.items(), 2):
        difference, allowed = np.abs(np.subtract(B, A)), threshold * np.abs(A)
        differs = ~(difference <= allowed)  # NaN differs from everything
        if differs.any():
            raise RelativeDifferenceTooHigh(
                f'{name_a} and {name_b} differ by more than {threshold:g} at {differs.sum()} of {differs.size} points'
            )
