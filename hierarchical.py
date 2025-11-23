import numpy as np


class HierarchicalClustering:
    def __init__(self, x: np.array, c=2):
        self._X = None
        self._n, self._p = None, None
        self._r = None
        self._ds = None
        self.change_data(x)

        self.c = c

    def change_data(self, x: np.array):
        self._X = x
        self._n, self._p = x.shape
        self._r = np.zeros(shape=(self._n + 1, self._n + 1))
        self._ds = DisjointSet(self._n)

        self._calc_start_r()

    @staticmethod
    def _d(a: np.array, b: np.array) -> np.float64:
        return np.linalg.norm(a - b)

    def _find_min_r_elements(self):
        min_r = None
        for i in range(self._r.shape[0]-1):
            for j in range(i+1, self._r.shape[0]-1):
                if min_r is None or min_r[2] > self._r[i+1][j+1]:
                    min_r = (int(self._r[i+1][0]), int(self._r[0][j+1]), self._r[i+1][j+1])
        return min_r

    def _calc_start_r(self):
        for i in range(0, self._n):
            self._r[0][i+1] = i
            self._r[i+1][0] = i
        for i in range(self._n):
            for j in range(i+1, self._n):
                self._r[i+1][j+1] = self._r[j+1][i+1] = self._d(self._X[i], self._X[j])

    def _recalc_r(self, u: np.array, v: np.array):
        size_u = self._ds.find(u).size
        size_v = self._ds.find(v).size
        size_w = size_u + size_v
        w = self._ds.merge(u, v).ix
        rw = np.zeros(self._r.shape[0])
        rw[0] = w
        ix_u, ix_v = -1, -1
        ix_deleting_row, ix_unification_row = -1, -1
        for s in range(1, self._r.shape[0]):
            if self._r[0][s] == u:       ix_u = s
            elif self._r[0][s] == v:     ix_v = s
            if self._r[0][s] == w:       ix_unification_row = s
            elif self._r[0][s] == u+v-w: ix_deleting_row = s

        for s in range(self._r.shape[0]-1):
            rw[s + 1] = size_u / size_w * self._r[ix_u][s + 1] + size_v / size_w * self._r[ix_v][s + 1]

        self._r[ix_unification_row, :] = rw
        self._r[:, ix_unification_row] = rw
        self._r = np.delete(self._r, ix_deleting_row, 0)
        self._r = np.delete(self._r, ix_deleting_row, 1)

    def find_clusters(self):
        for i in range(self._n - self.c):
            u, v, min_r = self._find_min_r_elements()
            self._recalc_r(u, v)
        return self._ds.make_clusters()


# Система непересекающихся множеств для слияния кластеров
class DisjointSet:
    def __init__(self, n):
        self._nodes = [Node(i) for i in range(n)]

    def find(self, i):
        node = self._nodes[i]
        if node is not node.parent:
            node.parent = self.find(node.parent.ix)
        return node.parent

    def merge(self, x, y):
        parent_x = self.find(x)
        parent_y = self.find(y)

        if parent_x is parent_y:
            return

        parent_x.parent = parent_y
        parent_y.size += parent_x.size
        return parent_y

    def make_clusters(self):
        clusters = dict()
        for ix in range(len(self._nodes)):
            clusters[self.find(ix).ix] = clusters.get(self.find(ix).ix, []) + [ix]
        return list(clusters.values())


class Node:
    def __init__(self, ix: int):
        self.ix = ix
        self.parent = self
        self.size = 1

    def __str__(self):
        return f"{self.ix}->{self.parent.ix} ({self.size})"
