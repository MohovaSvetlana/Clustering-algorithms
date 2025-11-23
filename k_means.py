import numpy as np
from queue import PriorityQueue


class KMeans:
    def __init__(self, x: np.array, x_answers: np.array, c=2, k=1):
        self._X = x
        self._X_clusters = x_answers
        self._n, self._p = x.shape

        self.c = c
        self.k = k

    @staticmethod
    def _d(a: np.array, b: np.array) -> np.float64:
        return np.linalg.norm(a - b)

    def _predict_point_cluster(self, sample):
        k_neighbors = PriorityQueue()
        for ix in range(self._n):
            d = self._d(sample, self._X[ix])
            if k_neighbors.qsize() < self.k or -k_neighbors.queue[0][0] > d:
                k_neighbors.put((-d, self._X_clusters[ix]))
                if k_neighbors.qsize() > self.k:
                    k_neighbors.get()

        neighbour_clusters = [0 for _ in range(self.c)]
        max_cluster = 0
        for el in k_neighbors.queue:
            neighbour_clusters[el[1]] += 1
            if neighbour_clusters[el[1]] > neighbour_clusters[max_cluster]:
                max_cluster = el[1]

        return max_cluster

    def find_clusters(self, test_set: np.array):
        return np.fromiter(map(self._predict_point_cluster, test_set), dtype=int)
