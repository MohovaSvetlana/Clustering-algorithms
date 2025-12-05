import numpy as np


class CMeans:
    def __init__(self, x: np.array, c=2, m=1.25, epsilon=0.01):
        self._X = x
        self._n, self._p = x.shape

        self.c = c
        self.m = m
        self.epsilon_L = epsilon
        self.U = None
        self.V = None

        self._fill_u()

    def change_data(self, x: np.array):
        self._X = x
        self._n, self._p = x.shape
        self._fill_u()

    def _fill_u(self):
        self.U = np.random.rand(self.c, self._n)
        self.U /= self.U.sum(axis=0, keepdims=True)

    @staticmethod
    def _d(a: np.array, b: np.array) -> np.float64:
        return np.linalg.norm(a - b)

    def _recalc_v(self):
        self.V = np.zeros(shape=(self._p, self.c))
        for i in range(self.c):
            self.V[:, i] += np.sum(self._X * (self.U[i, :] ** self.m)[:, None], axis=0)
            self.V[:, i] /= np.sum(self.U[i, :] ** self.m)

    def _recalc_u(self):
        power = 2 / (self.m - 1)

        distances = np.array([
            [self._d(self.V[:, i], self._X[k]) for k in range(self._n)]
            for i in range(self.c)
        ])
        singularities = set(np.where(np.any((distances == 0), axis=1))[0])

        for i in range(self.c):
            if i in singularities:
                self.U[i, :] = (distances[i, :] == 0)
            else:
                self.U[i, :] = 1 / np.sum((distances[i, :] / distances) ** power, axis=0)

    def _check_u(self, u_old: np.array) -> bool:
        return np.sum((u_old - self.U)**2) <= self.epsilon_L

    def find_u(self):
        while True:
            self._recalc_v()
            u_old = self.U.copy()
            self._recalc_u()
            if self._check_u(u_old):
                break
