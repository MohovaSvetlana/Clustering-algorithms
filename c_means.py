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

    def _recalc_v(self) -> np.array:
        self.V = np.zeros(shape=(self._p, self.c))
        for i in range(self.c):
            den = 0
            for k in range(self._n):
                self.V[:, i] += (self.U[i][k] ** self.m) * self._X[k]
                den += (self.U[i][k] ** self.m)
            self.V[:, i] /= den

    def _recalc_u(self):
        power = 2 / (self.m - 1)
        distances = np.zeros(shape=(self.c, self._n))
        singularities = set()

        for i in range(self.c):
            for k in range(self._n):
                d_ik = self._d(self.V[:, i], self._X[k])
                if d_ik == 0:
                    singularities.add(i)
                distances[i][k] = d_ik

        for i in range(self.c):
            if i in singularities:
                for k in range(self._n):
                    self.U[i][k] = 1 if distances[i][k] == 0 else 0
                continue

            for k in range(self._n):
                s = 0
                for j in range(self.c):
                    s += (distances[i][k] / distances[j][k]) ** power
                self.U[i][k] = 1 / s

    def _check_u(self, u_old: np.array) -> bool:
        s = 0
        for i in range(self.c):
            for k in range(self._n):
                s += (u_old[i][k] - self.U[i][k]) ** 2

        return s <= self.epsilon_L

    def find_u(self):
        while True:
            self._recalc_v()
            u_old = self.U.copy()
            self._recalc_u()
            if self._check_u(u_old):
                break
