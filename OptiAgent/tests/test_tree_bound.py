"""The tree part of a one-tree bound must be exact, even on disconnected neighbor lists."""

from itertools import combinations, product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import tour


def board(rows):
    return tour.Tour(tuple(map(tuple, rows)))


def reference(d):
    # Kruskal on all non-depot edges. Deliberately use a different order and data structure.
    n = len(d)
    edges = sorted((d[i][j], i, j) for i, j in combinations(range(1, n), 2))
    parts = [{k} for k in range(1, n)]
    tree = 0
    for w, i, j in edges:
        a = next(g for g in parts if i in g)
        b = next(g for g in parts if j in g)
        if a is not b:
            tree += w
            a.update(b)
            parts.remove(b)
            if len(parts) == 1:
                break
    pairs = [tuple(sorted(row)[1:3]) for row in d]
    return tree, tuple(pairs), max(sum(sum(pair) for pair in pairs), 2 * (tree + sum(pairs[0])))


class TreeTests(TestCase):
    def compare(self, d):
        expected, pairs, twice = reference(d)
        dense = board(d)
        with patch.object(tour, "_indexed_tree", side_effect=AssertionError):
            self.assertEqual(tour._dense_tree(d), expected)
            self.assertEqual(dense._neighbors, pairs)
            self.assertEqual(dense._twice_bound, twice)
            self.assertEqual(dense.lower_bound, (twice + 1) // 2)
            self.assertNotIn("_near", vars(dense))
        indexed = board(d)
        near = indexed._near
        with patch.object(tour, "_dense_tree", side_effect=AssertionError):
            self.assertEqual(tour._indexed_tree(d, near), expected)
            self.assertEqual(indexed._neighbors, pairs)
            self.assertEqual(indexed._twice_bound, twice)
            self.assertIs(near, indexed._near)

    def test_all_binary_costs_on_five_cities(self):
        d = [[0] * 5 for _ in range(5)]
        for weights in product((1, 19), repeat=10):
            for (i, j), v in zip(combinations(range(5), 2), weights, strict=True):
                d[i][j] = d[j][i] = v
            self.compare(d)

    def test_disconnected_prefixes_and_an_expensive_bridge(self):
        # Every city ranks the depot first. The only cheap link between
        # two cliques is outside the ten cheapest neighbors on each side.
        d = [[0] * 49 for _ in range(49)]
        for i, j in combinations(range(49), 2):
            same = (i - 1) // 12 == (j - 1) // 12
            d[i][j] = d[j][i] = 1 if i == 0 else 7 if same else 10**9
        d[4][22] = d[22][4] = 79
        self.assertNotIn(22, board(d)._near[4])
        self.assertNotIn(4, board(d)._near[22])
        self.compare(d)

    def test_depot_permutations_ties_and_extreme_weights(self):
        rng = Random(14057)
        for n in (3, 4, 12, 19, 35, 36, 56, 87, 128):
            for limit in (1, 5, 10**9):
                d = [[0] * n for _ in range(n)]
                for i, j in combinations(range(n), 2):
                    d[i][j] = d[j][i] = rng.randint(1, limit)
                self.compare(d)
                perm = rng.sample(range(n), n)
                self.compare([[d[i][j] for j in perm] for i in perm])
