import numpy as np


class KMeans:
    def __init__(self, x: np.array, k=2):
        self._X = x
        self._n, self._p = x.shape

        self.k = k
        self.P = [np.random.randint(self.k) for i in range(self._n)]
        self.V = None

    def change_data(self, x: np.array):
        self._X = x
        self._n, self._p = x.shape

        self.P = np.random.randint(self.k, self._n)

    @staticmethod
    def _d(a: np.array, b: np.array) -> np.float64:
        return np.linalg.norm(a - b)

    def _recalc_v(self):
        self.V = np.zeros(shape=(self._p, self.k))
        np.add.at(self.V.T, self.P, self._X)
        cnt = np.bincount(self.P, minlength=self.k)
        self.V /= cnt

    def _recalc_p(self):
        self.P = [
            int(np.argmin([self._d(self._X[i], self.V[:, j]) for j in range(self.k)]))
            for i in range(self._n)
        ]

    def _check_p(self, p_old: list) -> bool:
        return p_old == self.P

    def find_p(self):
        while True:
            self._recalc_v()
            p_old = self.P.copy()
            self._recalc_p()
            if self._check_p(p_old):
                break
