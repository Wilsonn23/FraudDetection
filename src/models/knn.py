import numpy as np 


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
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)
        
    def _predict(self, x) :
        # hitung jarak 
        distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]        
        # k terdekat
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        most_common = np.bincount(k_nearest_labels).argmax()
        return most_common
    
    
