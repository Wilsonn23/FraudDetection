import numpy as np 

class KNN : 
    def __init__(self, k) :
        self.k = k
    
    def euclidean_distance(self, x1, x2) : 
        return np.sqrt(np.sum((x1 - x2) ** 2))
    
    def fit(self, X, y) :
        self.X_train = X
        self.y_train = y
    
    def predict(self, X) : 
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)
        
    def _predict(self, x) :
        # hitung jarak 
        distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]        
        # k terdekat
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        # 
        most_common = np.bincount(k_nearest_labels).argmax()
        return most_common
    
    
