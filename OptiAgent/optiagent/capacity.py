"""Necessary machine capacities. Failure of a heuristic never supplies a proof."""

from dataclasses import dataclass
from math import gcd

from .scheduling import Instance


@dataclass(frozen=True)
class Shortfall:
    target: int
    rule: str
    unit: int
    required: int
    available: int


def shortfall(case: Instance, target: int) -> Shortfall | None:
    """Return a contradiction for this target, or no conclusion.

    One anchor per machine. Each bin may reuse *all* the smaller jobs
    when estimating its available space, which can only make the test
    more optimistic. Only a strict combined shortfall rules out a schedule.
    """
    if type(target) is not int or target < 0:
        raise ValueError("Expected a nonnegative integer target")
    p, m = case.jobs, case.machines
    largest = max(p)
    if largest > target:
        return Shortfall(target, "largest", 1, largest, target)
    if len(p) <= m:
        return None

    # One exceptional job can break the common unit of every other job.
    rest = list(p)
    rest.remove(largest)
    block = gcd(*rest)
    if block > 1:
        need = sum(rest) // block
        room = (m - 1) * (target // block) + (target - largest) // block
        if need > room:
            return Shortfall(target, "common_unit", block, need, room)

    anchors, free = [], []
    for w in p:
        (anchors if 2 * w > target else free).append(w)
    # One additional job may be incompatible with every large job.
    if anchors and free and min(anchors) + max(free) > target:
        extra = max(free)
        anchors.append(extra)
        free.remove(extra)
    if len(anchors) > m:
        return Shortfall(target, "separate_machines", 1, len(anchors), m)

    # Round DOWN each unplaced job. For any subset that fits a bin,
    # sum(floor(job / unit)) <= floor(residual capacity / unit).
    # Keep each anchor exact. No input-dependent huge integer shift.
    unit = (target + 16383) // 16384
    if unit > 1:
        free = [w // unit for w in free if w >= unit]
    if not free:
        return None
    sizes = [(target - w) // unit for w in anchors]
    sizes.extend([target // unit] * (m - len(anchors)))
    span = max(sizes)
    need = sum(free)
    if need > sum(sizes):
        return Shortfall(target, "total_room", unit, need, sum(sizes))
    mask = (1 << (span + 1)) - 1
    reachable = 1
    for w in free:
        reachable |= (reachable << w) & mask
        if reachable == mask:
            return None
    possible = sum((reachable & ((1 << (cap + 1)) - 1)).bit_length() - 1 for cap in sizes)
    if need > possible:
        return Shortfall(target, "reachable_load", unit, need, possible)
    return None
