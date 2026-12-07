"""Deterministic episode extraction; no file I/O or physical-clock assumptions."""
import numpy as np


def extract_episodes(labels, dwell_frames):
    """Extract alternating basin passages from a discrete label sequence.

    Labels 0/1 denote candidate unfolded/folded basin membership, -1 the
    intermediate region and -2 invalid/missing data. Entry requires a run of
    dwell_frames consecutive basin labels. A brief visit never establishes a
    new origin. Returning to the established origin resets the path departure
    to its last observed exit, even if that return is brief (recrossing rule).
    Invalid frames terminate observation and require a fresh qualified origin.

    Arrival is the first frame of the qualifying destination run; confirmed is
    its final dwell frame. Path length is arrival-departure, hence direct
    adjacent-basin passages have zero observed intermediate frames. These are
    observed episode counts, not a claim of statistical independence or ESS.
    """
    x = np.asarray(labels)
    if (not isinstance(dwell_frames, (int, np.integer)) or isinstance(dwell_frames, bool)
            or dwell_frames < 1 or x.ndim != 1 or not np.isin(x, [-2,-1,0,1]).all()):
        raise ValueError('Require one-dimensional labels in {-2,-1,0,1} and positive integer dwell')
    episodes, gaps = [], []
    origin = None
    departure = None
    run_label, run_start, run_length = None, 0, 0
    unresolved = 0
    pending_left = 0
    for i, label in enumerate(x):
        label = int(label)
        if label == -2:
            if origin is not None:
                gaps.append(dict(source=origin, departure=i if departure is None else departure, end=i))
            else:
                unresolved += pending_left
            origin, departure = None, None
            run_label, run_length, pending_left = None, 0, 0
            continue
        if origin is None:
            pending_left += 1
        elif label == origin:
            departure = None
        elif departure is None:
            departure = i
        if label in (0,1):
            if label == run_label:
                run_length += 1
            else:
                run_label, run_start, run_length = label, i, 1
        else:
            run_label, run_length = None, 0
        if run_length == dwell_frames:
            if origin is None:
                unresolved += pending_left - dwell_frames
                pending_left = 0
                origin = label
            elif label != origin:
                episodes.append(dict(source=origin, target=label, departure=departure,
                                     arrival=run_start, confirmed=i, path_frames=run_start-departure))
                origin, departure = label, None
    unresolved += pending_left
    right = None
    if origin is not None:
        right = dict(source=origin, departure=len(x) if departure is None else departure, end=len(x))
    return dict(episodes=episodes, right_censored=right, gap_censored=gaps,
                left_unresolved_frames=unresolved)
