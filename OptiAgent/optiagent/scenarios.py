"""Reproducible public synthetic scenarios for the allocation experiments."""

from math import isqrt
from random import Random

from .domain import FAMILIES, Task
from .knapsack import Bag
from .scheduling import Instance
from .tour import Tour


def _schedule(r, variant, shift):
    machines = r.randint(3, 14)
    n = r.randint(16, 128 if shift else 90)
    if variant == 0:
        jobs = [r.randint(2, 180) for _ in range(n)]
    elif variant == 1:
        sizes = r.sample(range(7, 141), r.randint(3, 6))
        jobs = r.choices(sizes, k=n)
    else:
        jobs = [r.randint(1, 28) if r.random() < 0.8 else r.randint(85, 170) for _ in range(n)]
    if shift:
        # Nearly equal groups and a few bottleneck jobs.
        jobs = [(j // 5) * 5 + 25 for j in jobs]
        jobs[0] = max(1, (sum(jobs[1:]) + machines - 2) // (machines - 1))
    return Instance(machines, tuple(jobs))


def _bag(r, variant, shift):
    items = []
    for _ in range(r.randint(20, 128 if shift else 100)):
        w = r.randint(1, 350)
        v = (r.randint(1, 350), w + r.randint(1, 25), max(1, 351 - w + r.randint(-40, 40)))[
            variant
        ]
        if shift:
            v = max(1, (3 * w + v) // 4 + r.choice((-10, 10)))
        items.append((w, v))
    fraction = r.randint(8, 65) if not shift else r.choice((6, 12, 77, 88))
    capacity = max(max(w for w, v in items), sum(w for w, v in items) * fraction // 100)
    return Bag(capacity, tuple(items))


def _grouped_jobs(r, variant):
    """Uniformly sized groups, plus near misses that need not admit an exact cover."""
    m = r.randint(4, 14)
    width = 3 if variant == 0 else 4
    target = r.randint(180, 1800)
    jobs = []
    for _ in range(m):
        if width == 3:
            a, b = (r.randint(target * 27 // 100, target * 36 // 100) for _ in range(2))
            jobs.extend((a, b, target - a - b))
        else:
            cuts = [0] + sorted(r.sample(range(1, target), 3)) + [target]
            jobs.extend(y - x for x, y in zip(cuts, cuts[1:], strict=False))
    r.shuffle(jobs)
    if variant == 2:
        donor = jobs.index(max(jobs))
        jobs[donor] -= 1
        jobs[(donor + 1) % len(jobs)] += 1
    return Instance(m, tuple(jobs))


def _grouped_bag(r, variant):
    n = r.randint(24, 120)
    minimum = r.randint(50, 300)
    bonus = r.randint(0, 50)
    items = []
    for _ in range(n):
        if variant < 2:
            w = minimum + r.randint(0, minimum // (12 if variant == 0 else 5))
            v = w + r.randint(-10, 10) if not variant else r.randint(minimum, 3 * minimum)
        else:
            w = r.randint(1, 300)
            v = w + bonus
        items.append((w, v))
    cap = max(max(w for w, v in items), sum(w for w, v in items) * r.randint(8, 80) // 100)
    return Bag(cap, tuple(items))


def _short_runs(r, variant):
    """A few jobs per machine. No partition or target is supplied to the solver."""
    m = r.randint(5, 32)
    n = r.randint(2 * m, min(5 * m, 128))
    duration = r.randint(120, 2400)
    if variant == 0:
        jobs = [r.randint(duration // 2, duration * 3 // 2) for _ in range(n)]
    elif variant == 1:
        jobs = [r.randint(duration - 70, duration + 70) for _ in range(n)]
    else:
        jobs = [r.randint(1, duration) + r.choice((0, 0, duration)) for _ in range(n)]
    return Instance(m, tuple(jobs))


def _priced_items(r, variant):
    """Repeated density classes and near-linear values with no solution labels."""
    items = []
    pairs = [(r.randint(18, 80), r.randint(8, 98)) for _ in range(2)]
    for _ in range(r.randint(32, 114)):
        if variant == 0:
            w, v = r.choice(pairs)
            scale = r.randint(1, 14)
            w, v = w * scale, v * scale
        else:
            w = r.randint(20, 1900)
            if variant == 1:
                v = w + 130 + r.randint(-6, 6)
            else:
                v = w + (50 if w % 3 else 190)
        items.append((w, v))
    cap = max(max(w for w, v in items), sum(w for w, v in items) * r.randint(11, 79) // 100)
    return Bag(cap, tuple(items))


def _tour(r, variant, shift, noisy=False):
    n = r.randint(18, 96) if not shift else r.randint(46, 128)
    if noisy:
        n = r.randint(15, 125)
        noise = r.randrange(4)
        span = r.randint(30, 1000)
    centers = [(r.randrange(6000), r.randrange(6000)) for _ in range(r.randint(2, 9))]
    pts = []
    for _ in range(n):
        if variant == 1 and not noisy:
            x, y = r.choice(centers)
            pts.append((x + r.randrange(300), y + r.randrange(300)))
        else:
            pts.append((r.randrange(6000), r.randrange(6000)))
    d = [[0] * n for _ in range(n)]
    for i, (x, y) in enumerate(pts):
        for j in range(i):
            u, v = pts[j]
            if noisy:
                w = isqrt((x - u) ** 2 + (y - v) ** 2)
                if noise == 0:
                    w += r.randrange(span * 3)
                elif noise == 1:
                    if not r.randrange(3):
                        w += r.randrange(5000)
                elif noise == 2:
                    w = abs(x - u) + r.randrange(span * 2)
                else:
                    w = r.randint(1, 4000) + span
            elif variant == 2:
                w = r.randint(1, 3000)
                if shift:
                    w = w // 5 + min(abs(x - u), abs(y - v))
            elif shift:
                w = abs(x - u) + abs(y - v)
                if r.randrange(6) == 0:
                    w += r.randrange(200, 3000)
            else:
                w = isqrt((x - u) ** 2 + (y - v) ** 2)
            d[i][j] = d[j][i] = max(1, w)
    return Tour(tuple(map(tuple, d)))


def scenario(split: str, index: int, group="balanced"):
    """A namespace and index identify a batch, independently of request order."""
    if split not in {"fit", "select", "check", "probe"} or type(index) is not int or index < 0:
        raise ValueError("Invalid scenario seed")
    if group not in {
        "balanced",
        "varied",
        "shifted",
        "single",
        "noisy",
        "structured",
        "short_runs",
        "pricing",
    }:
        raise ValueError("Invalid scenario group")
    key = f"optia-allocation/1/{split}/{index}/{group}"
    tasks = []
    for i, kind in enumerate(FAMILIES):
        count = 3
        if group == "single":
            count = 9 if i == index % 3 else 0
        if group == "varied":
            count = 5 if i == index % 3 else 2
        for j in range(count):
            r = Random(f"{key}/{kind}/{j}")
            variant = (j + index) % 3 if group != "varied" else r.randrange(3)
            if kind == "tour":
                case = _tour(r, variant, group == "shifted", group == "noisy")
            elif kind == "schedule" and group == "short_runs":
                case = _short_runs(r, variant)
            elif kind == "knapsack" and group == "pricing":
                case = _priced_items(r, variant)
            elif group == "structured":
                case = (_grouped_jobs, _grouped_bag)[i](r, variant)
            else:
                case = (_schedule, _bag)[i](r, variant, group == "shifted")
            tasks.append(Task(f"{kind}-{j + 1}", case))
    Random(key).shuffle(tasks)
    return tuple(tasks)
