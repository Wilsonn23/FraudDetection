import numpy as np 

import pandas as pd 

class KNN : 
    def __init__(self, k, metric='euclidean', p=3) :
        self.k = k
        self.metric = metric
        self.p = p
    
    def euclidean_distance(self, x1, x2) : 
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def manhattan_distance(self, x1, x2) :
        return np.sum(np.abs(x1 - x2))

    def minkowski_distance(self, x1, x2, p=3) :
        return np.sum(np.abs(x1 - x2) ** p) ** (1 / p)
    
    def fit(self, X, y) :
        self.X_train = X
        self.y_train = np.array(y) if hasattr(y, '__iter__') else y
    
    def predict(self, X) : 
        # Vectorized Euclidean distance calculation
        # Calculate distances between all test samples and all train samples at once

        y_pred = []
        for x in X:
            # Vectorized distance to all training samples
            distances = np.linalg.norm(self.X_train - x, axis=1)
            
            # Get indices of k nearest neighbors
            k_indices = np.argsort(distances)[:self.k]
            
            # Get labels of k nearest neighbors
            k_nearest_labels = self.y_train.iloc[k_indices] if isinstance(self.y_train, pd.Series) else self.y_train[k_indices]
            
            # Vote
            if isinstance(k_nearest_labels, pd.Series):
                 most_common = k_nearest_labels.mode()[0]
            else:
                 most_common = np.bincount(k_nearest_labels).argmax()
            y_pred.append(most_common)
            
        return np.array(y_pred)
    
    
