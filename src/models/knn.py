import numpy as np 
import pandas as pd 

class KNN: 
    def __init__(self, k, metric='euclidean', p=3):
        self.k = k
        self.metric = metric
        self.p = p
        self.X_train = None
        self.y_train = None
        self.train_sq = None # Untuk optimasi Euclidean
    
    def fit(self, X, y):
        # Convert to numpy array for faster computation
        self.X_train = np.array(X) if not isinstance(X, np.ndarray) else X
        self.y_train = np.array(y) if hasattr(y, '__iter__') else y
        
        # CPU OPTIMIZATION: Pre-calculate training squared sum for Euclidean
        # Ini menghemat komputasi masif saat fase predict nanti
        if self.metric == 'euclidean':
            self.train_sq = np.sum(self.X_train**2, axis=1)

    def _compute_distances_batch(self, X_batch):
        """
        Internal function to compute distances for a specific batch only.
        Hemat memori karena tidak broadcasting seluruh dataset sekaligus.
        """
        if self.metric == 'euclidean':
            # ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a·b
            X_sq = np.sum(X_batch**2, axis=1, keepdims=True)
            
            # Gunakan self.train_sq yang sudah dihitung di fit()
            cross = X_batch @ self.X_train.T
            
            # Safe sqrt (clip untuk menghindari floating point error negatif kecil)
            sq_dist = X_sq + self.train_sq - 2 * cross
            distances = np.sqrt(np.maximum(sq_dist, 0))
            
        elif self.metric == 'manhattan':
            # Broadcasting hanya terjadi pada batch kecil, aman untuk RAM
            distances = np.sum(np.abs(X_batch[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]), axis=2)
            
        elif self.metric == 'minkowski':
            distances = np.sum(np.abs(X_batch[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]) ** self.p, axis=2) ** (1 / self.p)
            
        return distances

    def predict(self, X, batch_size=256): 
        """
        Melakukan prediksi dengan sistem batching untuk menjaga penggunaan CPU/RAM stabil.
        batch_size: Ukuran potongan data yang diproses sekaligus.
        """
        X = np.array(X) if not isinstance(X, np.ndarray) else X
        n_samples = X.shape[0]
        y_pred = []
        
        # Loop over batches
        for i in range(0, n_samples, batch_size):
            # 1. Ambil slice/batch data
            X_batch = X[i : i + batch_size]
            
            # 2. Hitung jarak hanya untuk batch ini
            distances = self._compute_distances_batch(X_batch)
            
            # 3. Get k nearest neighbors
            # argpartition lebih cepat dari argsort untuk k kecil
            k_indices = np.argpartition(distances, self.k-1, axis=1)[:, :self.k]
            k_nearest_labels = self.y_train[k_indices]
            
            # 4. Vote
            batch_preds = [np.bincount(labels).argmax() for labels in k_nearest_labels]
            y_pred.extend(batch_preds)
        
        return np.array(y_pred)
    
    def predict_proba(self, X, batch_size=256):
        """
        Predict probability dengan batching.
        """
        X = np.array(X) if not isinstance(X, np.ndarray) else X
        n_samples = X.shape[0]
        classes = np.unique(self.y_train)
        n_classes = len(classes)
        
        # Pre-allocate output matrix
        probabilities = np.zeros((n_samples, n_classes))
        
        # Loop over batches
        for i in range(0, n_samples, batch_size):
            X_batch = X[i : i + batch_size]
            end_idx = min(i + batch_size, n_samples)
            
            distances = self._compute_distances_batch(X_batch)
            
            k_indices = np.argpartition(distances, self.k-1, axis=1)[:, :self.k]
            k_nearest_labels = self.y_train[k_indices]
            
            # Calculate proba for this batch
            for idx_in_batch, labels in enumerate(k_nearest_labels):
                global_idx = i + idx_in_batch
                for col_idx, cls in enumerate(classes):
                    probabilities[global_idx, col_idx] = np.sum(labels == cls) / self.k
        
        return probabilities