from c_means import CMeans
from k_means import KMeans
from hierarchical import HierarchicalClustering

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from data import points_sets


current_set = "butterfly"
algorithm = 1

data = pd.DataFrame(points_sets[current_set])

X = np.array(points_sets[current_set])
partitioning = np.zeros(X.shape[0])
np.set_printoptions(formatter={'float': '{:0.2f}'.format})


if __name__ == "__main__":
    if algorithm == 1:
        c_means = CMeans(X)

        print("Primary U:")
        print(c_means.U)
        print("-" * 50)

        c_means.find_u()

        print("Result U:")
        print(c_means.U)
        print("Centroids:")
        print(c_means.V)
        partitioning = np.argmax(c_means.U, axis=0)

    elif algorithm == 2:
        k_means = KMeans(X)
        print(f"Primary P:\n {k_means.P}\n", "-" * 50)

        k_means.find_p()
        print(f"Result P:\n {k_means.P}")
        print(f"Centroids:\n {k_means.V}")
        partitioning = k_means.P

    elif algorithm == 3:
        hierarchical = HierarchicalClustering(X)
        partitioning = hierarchical.find_clusters()
        print(f"Result: {partitioning}")

    plot = sns.scatterplot(x=data[0], y=data[1], hue=partitioning)
    plt.show()
