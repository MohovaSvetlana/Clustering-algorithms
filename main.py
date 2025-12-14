from c_means import CMeans
from k_means import KMeans
from hierarchical import HierarchicalClustering

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from data import points_sets


# current_set = "b"
algorithm = 1
number_of_clusters = 3

# data = pd.DataFrame(points_sets[current_set])
# X = np.array(data)

data = pd.read_csv("IRIS.csv")
species = data["species"]
data = data.drop("species", axis=1)
X = np.array(data)
M, m = X.max(axis=0), X.min(axis=0)
partitioning = np.zeros(X.shape[0])
X = (X-m) / (M-m)

np.set_printoptions(formatter={'float': '{:0.2f}'.format})


if __name__ == "__main__":
    if algorithm == 1:
        c_means = CMeans(X, c=number_of_clusters, epsilon=0.00001, m=1.25)

        print("Primary U:")
        print(c_means.U)
        print("-" * 50)

        c_means.find_u()

        print("Result U:")
        print(c_means.U.T)
        print("Centroids:")
        print(c_means.V)
        partitioning = np.argmax(c_means.U, axis=0)
        np.savetxt("Partitioning.csv", c_means.U.T, delimiter=" ", fmt="%f")

    elif algorithm == 2:
        k_means = KMeans(X, k=number_of_clusters)
        print(f"Primary P:\n {k_means.P}\n", "-" * 50)

        k_means.find_p()
        print(f"Result P:\n {k_means.P}")
        print(f"Centroids:\n {k_means.V}")
        partitioning = k_means.P
        np.savetxt("Partitioning.csv", partitioning, delimiter=" ", fmt="%d")

    elif algorithm == 3:
        hierarchical = HierarchicalClustering(X, number_of_clusters)
        partitioning = hierarchical.find_clusters()
        print(f"Result: {partitioning}")
        np.savetxt("Partitioning.csv", partitioning, delimiter=" ", fmt="%d")

    plt.figure(figsize=(8, 6))
    col_x, col_y = 2, 3
    plot = sns.scatterplot(x=data.iloc[:, col_x], y=data.iloc[:, col_y], hue=partitioning)
    plt.xlabel(data.columns[col_x])
    plt.ylabel(data.columns[col_y])
    plt.show()
