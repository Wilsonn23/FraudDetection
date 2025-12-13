import numpy as np 

import pandas as pd 
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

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
    
    def visualize_training(self, X, y, save_path='knn_training.gif', interval=500):
        import matplotlib.pyplot as plt
        
        if X.shape[1] != 2:
            print("Visualization only works with 2D data")
            return
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create mesh for decision boundary
        h = 0.02
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        
        def update(frame):
            ax.clear()
            k_value = frame + 1
            
            # Fit with current k
            temp_knn = KNN(k=k_value, metric=self.metric)
            temp_knn.fit(X, y)
            
            # Predict on mesh
            Z = temp_knn.predict(np.c_[xx.ravel(), yy.ravel()])
            Z = Z.reshape(xx.shape)
            
            # Plot decision boundary
            ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
            
            # Plot training points
            scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', 
                               edgecolors='black', s=100, linewidth=1.5)
            
            ax.set_xlabel('Feature 1', fontsize=12)
            ax.set_ylabel('Feature 2', fontsize=12)
            ax.set_title(f'KNN Training Process (k={k_value})', fontsize=14)
            ax.grid(True, alpha=0.3)
        
        # Animate through different k values
        max_k = min(20, len(X))
        anim = FuncAnimation(fig, update, frames=range(1, max_k + 1), 
                            interval=interval, repeat=True)
        
        # Save animation
        writer = PillowWriter(fps=2)
        anim.save(save_path, writer=writer)
        plt.close()
        
        print(f"Animation saved to {save_path}")
    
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
        y_pred = []
        for x in X:
            distances = np.linalg.norm(self.X_train - x, axis=1)
            k_indices = np.argsort(distances)[:self.k]

            k_nearest_labels = self.y_train.iloc[k_indices] if isinstance(self.y_train, pd.Series) else self.y_train[k_indices]
            
            # Vote
            if isinstance(k_nearest_labels, pd.Series):
                 most_common = k_nearest_labels.mode()[0]
            else:
                 most_common = np.bincount(k_nearest_labels).argmax()
            y_pred.append(most_common)
            
        return np.array(y_pred)
    
    def predict_proba(self, X):
        """
        Mengembalikan probabilitas prediksi untuk setiap kelas.
        Probabilitas dihitung sebagai proporsi tetangga terdekat dari setiap kelas.
        """
        y_proba = []
    
        classes = np.unique(self.y_train)
        
        for x in X:
            distances = np.linalg.norm(self.X_train - x, axis=1)

            k_indices = np.argsort(distances)[:self.k]
            k_nearest_labels = self.y_train.iloc[k_indices] if isinstance(self.y_train, pd.Series) else self.y_train[k_indices]
            proba = []
            for c in classes:
                count = np.sum(k_nearest_labels == c)
                proba.append(count / self.k)
            
            y_proba.append(proba)
        
        return np.array(y_proba)

