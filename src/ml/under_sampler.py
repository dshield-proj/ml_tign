from sklearn.neighbors import KNeighborsClassifier
from collections import Counter
import numpy as np

class UnderSampler(object):
    """Under-sampling class to reduce imbalance in the data
    """    
    def __init__(self, n_neighbors=1, n_seeds_S=1, n_jobs=None):
        self.estimator_ = KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=n_jobs)
        self.n_neighbors = n_neighbors
        self.n_seeds_S = n_seeds_S

    def fit_resample(self, X, y):
        target_stats = Counter(y)
        class_minority = min(target_stats, key=target_stats.get)
        idx_under = np.empty((0,), dtype=int)
        target_class = 0
        idx_maj = np.flatnonzero(y == target_class)
        sel_idx_maj = np.random.randint(
            low=0, high=target_stats[target_class], size=self.n_seeds_S
        )
        idx_maj_sample = idx_maj[sel_idx_maj]
        minority_class_indices = np.flatnonzero(y == class_minority)
        C_indices = np.append(minority_class_indices, idx_maj_sample)
        # create the set composed of all minority samples and one
        # sample from the current class.
        C_x = X[C_indices]
        C_y = y[C_indices]
        # create the set S with removing the seed from S
        # since that it will be added anyway
        idx_maj_extracted = np.delete(idx_maj, sel_idx_maj, axis=0)
        S_x = X[idx_maj_extracted]
        S_y = y[idx_maj_extracted]
        self.estimator_.fit(C_x, C_y)
        pred_S_y = self.estimator_.predict(S_x)
        S_misclassified_indices = np.flatnonzero(pred_S_y != S_y)
        idx_tmp = idx_maj_extracted[S_misclassified_indices]
        idx_under = np.concatenate((idx_under, idx_maj_sample, idx_tmp), axis=0)
        idx_under = np.concatenate((idx_under, np.flatnonzero(y == 1)), axis=0)
        X_resampled = X[idx_under]
        y_resampled = y[idx_under]
        self.sample_indices_ = idx_under
        return X_resampled, y_resampled
