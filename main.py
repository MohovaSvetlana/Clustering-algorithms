from c_means import CMeans
from k_means import KMeans
from hierarchical import HierarchicalClustering

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from data import points_sets, possible_clusters


cur_set = "but"
algorithm = 1


data = pd.DataFrame(points_sets[cur_set])
plot = sns.scatterplot(x=data[0], y=data[1], hue=possible_clusters[cur_set])
plot.set_title("Предполагаемые кластеры")
plt.show()

X = np.array(points_sets[cur_set])
answers = np.array(possible_clusters[cur_set])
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
        print("Centers:")
        print(c_means.V)

    elif algorithm == 2:
        k_means = KMeans(X, answers, k=3)
        new_points = [(7, 4), (11, 4)]
        print(k_means.find_clusters(np.array(new_points)))

    elif algorithm == 3:
        hierarchical = HierarchicalClustering(X)
        print(hierarchical.find_clusters())
