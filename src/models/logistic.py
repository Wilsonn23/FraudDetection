import numpy as np

class LogisticRegression:
    def __init__(self, learning_rate=0.01, iterations=100, batch_size=256, lambda_param=0.001, tol=1e-4, verbose=False):
        """
        Hyperparameters:
        - learning_rate: Ukuran langkah update bobot.
        - iterations: Jumlah epoch (satu kali putaran penuh dataset).
        - batch_size: Ukuran mini-batch (agar lebih cepat daripada full batch).
        - lambda_param: Kekuatan regularisasi L2 (Ridge).
        - tol: Toleransi untuk early stopping.
        - verbose: Apakah ingin mencetak log cost per epoch.
        """
        self.lr = learning_rate
        self.iterations = iterations
        self.batch_size = batch_size
        self.lambda_param = lambda_param
        self.tol = tol
        self.verbose = verbose
        self.weights = None
        self.bias = 0
        self.cost_history = []

    def sigmoid(self, z):
        z = np.clip(z, -250, 250)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y, class_weights=None):
        m, n = X.shape
        self.weights = np.zeros(n)
        self.bias = 0
        
        # Menangani Class Imbalance
        if class_weights is None:
            sample_weights = np.ones(m)
        else:
            sample_weights = np.array([class_weights[t] for t in y])

        prev_cost = float('inf')

        for i in range(self.iterations): 
            
            indices = np.arange(m)
            np.random.shuffle(indices)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            sw_shuffled = sample_weights[indices]

            # Loop Mini-Batch
            for start_idx in range(0, m, self.batch_size):
                end_idx = min(start_idx + self.batch_size, m)
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                sw_batch = sw_shuffled[start_idx:end_idx]
                current_m = len(y_batch)

                # Forward pass
                z = np.dot(X_batch, self.weights) + self.bias
                h = self.sigmoid(z)

                # Hitung Error
                error = h - y_batch
                # Weighted error
                weighted_error = error * sw_batch

                dw = (1/current_m) * np.dot(X_batch.T, weighted_error) + (self.lambda_param / current_m) * self.weights
                db = (1/current_m) * np.sum(weighted_error)

                if np.isnan(dw).any():
                    if self.verbose: print("Warning: Gradient exploded (NaN). Stopping training.")
                    break
                
                # Update Parameter
                self.weights -= self.lr * dw
                self.bias -= self.lr * db

            # Hitung Cost per Epoch (Opsional, untuk monitoring)
            if self.verbose or self.tol > 0:
                z_full = np.dot(X, self.weights) + self.bias
                h_full = self.sigmoid(z_full)
                
                # Epsilon untuk mencegah log(0)
                epsilon = 1e-15
                h_clipped = np.clip(h_full, epsilon, 1 - epsilon)
                
                # Log Loss Function
                cost = - (1/m) * np.sum(sample_weights * (y * np.log(h_clipped) + (1 - y) * np.log(1 - h_clipped)))
                
                # Tambah Regularization Cost
                reg_cost = (self.lambda_param / (2 * m)) * np.sum(self.weights ** 2)
                total_cost = cost + reg_cost
                self.cost_history.append(total_cost)

                if self.verbose and i % 10 == 0:
                    print(f"Epoch {i}: Cost {total_cost:.6f}")

                # Early Stopping Check
                if abs(prev_cost - total_cost) < self.tol:
                    if self.verbose:
                        print(f"Converged at epoch {i} with cost {total_cost:.6f}")
                    break
                prev_cost = total_cost

    def predict_proba(self, X):
        z = np.dot(X, self.weights) + self.bias
        prob_1 = self.sigmoid(z)
        
        return np.vstack([1 - prob_1, prob_1]).T

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)