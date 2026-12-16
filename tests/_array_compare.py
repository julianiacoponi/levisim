"""
Pure-NumPy relative-difference array comparator used by the QLT method-equivalence test suites.
"""
import itertools
import numpy as np


_DIFFICULTY_THRESHOLDS = {
    'very easy': (0.1, 1e-3, 0.5),
    'easy': (0.05, 1e-6, 0.5),
    'hard': (0.01, 1e-10, 0.25),
    'very hard': (0.005, 1e-12, 0.1),
}


def thresholds_for_difficulty_level(difficulty_level):
    """Return (errant_pixel_pct, rel_diff_threshold, allowed_failed_points_pct)."""
    if difficulty_level not in _DIFFICULTY_THRESHOLDS:
        raise ValueError(
            f"Unknown difficulty_level {difficulty_level!r}; "
            "expected one of 'very easy', 'easy', 'hard', 'very hard'"
        )
    return _DIFFICULTY_THRESHOLDS[difficulty_level]


class RelativeDifferenceTooHigh(Exception):
    """Raised when two calculations differ by more than the allowed relative difference."""


def assert_arrays_agree_within_threshold(
    mtrap,
    array_dict,
    *,
    difficulty_level='very hard',
    allowed_failed_points_per_resonance=None,
    fail_quietly=False,
):
    """Verify all pairs of arrays in `array_dict` agree within the difficulty threshold."""
    _, rel_threshold, allowed_failed_pct = thresholds_for_difficulty_level(difficulty_level)
    array_names = list(array_dict.keys())
    successes_by_pair = {}

    for name_a, name_b in itertools.combinations(array_names, 2):
        array_a = np.asarray(array_dict[name_a])
        array_b = np.asarray(array_dict[name_b])
        diffs = array_b - array_a
        with np.errstate(divide='ignore', invalid='ignore'):
            abs_rel_diffs = np.where(
                np.abs(array_a) > 0,
                np.abs(diffs) / np.abs(array_a),
                np.where(np.abs(diffs) == 0, 0.0, np.inf),
            )

        num_failed = int(np.sum(abs_rel_diffs > rel_threshold))
        success = bool(np.mean(abs_rel_diffs) < rel_threshold)

        if not success and num_failed:
            num_points = int(array_a.size)
            failed_pct = 100.0 * num_failed / num_points
            success = failed_pct < allowed_failed_pct

        if not success and num_failed and allowed_failed_points_per_resonance is not None:
            num_spectra = array_a.shape[1] if array_a.ndim == 2 else 1
            allowed_failed = allowed_failed_points_per_resonance * mtrap.num_dimensions * num_spectra
            success = num_failed <= allowed_failed

        successes_by_pair[(name_a, name_b)] = success

    if not all(successes_by_pair.values()) and not fail_quietly:
        raise RelativeDifferenceTooHigh(f'{successes_by_pair=}')
