"""[partwise-dontcare] Don't-care region for part-wise fitting.

NOT part of upstream SuperFit: added for the CMPT464 project (PartField parts -> per-part ResFit).
When a single part of a shape is fitted, its primitives may freely extend into the interior of the
neighbouring parts: the final assembly is the union over all parts, so only the part's own outer
surface and the space outside the whole shape constrain it. Points inside that don't-care region
are dropped from ResFit's losses and from its reconstruction measure (pruning / acceptance).

Usage: set_care_fn(fn) with fn(points: (N, 3) tensor in SuperFit's frame, kind) -> bool tensor (N,),
True where the point constrains the fit. kind = "occ" for occupancy samples (grid nodes,
surface-adjacent points) or "surf" for samples on the target surface (zero-SDF loss), because a
cut face must not act as surface, while the part's own volume must still be filled up to the cut.
With no function set (default), SuperFit is unchanged.
Edits that call this module are marked "[partwise-dontcare]" in optim/fast_opt.py and
algos/eval_tools.py.
"""
CARE_FN = None


def set_care_fn(fn):
    global CARE_FN
    CARE_FN = fn


def care(points, kind="occ"):
    """Bool mask of the points that count, or None when no don't-care region is active."""
    if CARE_FN is None:
        return None
    return CARE_FN(points, kind)
