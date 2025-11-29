import numpy as np
import pandas as pd

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  

class DecisionTreeC45:
    def __init__(self, max_depth=100, min_samples=2, min_gain=1e-7):
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.min_gain = min_gain 
        self.root = None

    def _entropy(self, y):
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return -np.sum(probs * np.log2(probs + 1e-9))

    def _get_prediction(self, y):
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def _split_info(self, left_y, right_y):
        n = len(left_y) + len(right_y)
        p_left = len(left_y) / n
        p_right = len(right_y) / n
        
        si = 0
        if p_left > 0: si -= p_left * np.log2(p_left)
        if p_right > 0: si -= p_right * np.log2(p_right)
        return si

    def _split(self, X, y):
        best_feat, best_thresh = None, None
        best_gain_ratio = -1
        parent_entropy = self._entropy(y)
        n = len(y)

        for feat_idx in range(X.shape[1]):
            thresholds = np.unique(X[:, feat_idx])
            
            for i in range(1, len(thresholds)):
                thresh = (thresholds[i] + thresholds[i-1]) / 2
                
                left_mask = X[:, feat_idx] <= thresh
                y_left, y_right = y[left_mask], y[~left_mask]

                if len(y_left) == 0 or len(y_right) == 0: continue

                child_entropy = (len(y_left)/n) * self._entropy(y_left) + \
                                (len(y_right)/n) * self._entropy(y_right)
                
                info_gain = parent_entropy - child_entropy
                split_info = self._split_info(y_left, y_right)

                if split_info == 0:
                    gain_ratio = 0
                else:
                    gain_ratio = info_gain / split_info

                if gain_ratio > best_gain_ratio:
                    best_gain_ratio = gain_ratio
                    best_feat = feat_idx
                    best_thresh = thresh

        if best_gain_ratio < self.min_gain:
            return None, None

        return best_feat, best_thresh

    def _grow(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))
    

        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples):
            return Node(value=self._get_prediction(y))

        feat_idx, thresh = self._split(X, y)

        if feat_idx is None:
            return Node(value=self._get_prediction(y))

        left_mask = X[:, feat_idx] <= thresh
        left_node = self._grow(X[left_mask], y[left_mask], depth + 1)
        right_node = self._grow(X[~left_mask], y[~left_mask], depth + 1)

        return Node(feat_idx, thresh, left_node, right_node, value=self._get_prediction(y))

    def fit(self, X, y):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        y_np = y.values if isinstance(y, pd.Series) else y
        self.root = self._grow(X_np, y_np)

    def _predict_row(self, row, node):
        if node.left is None: return node.value
        if row[node.feature] <= node.threshold:
            return self._predict_row(row, node.left)
        return self._predict_row(row, node.right)

    def predict(self, X):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        return np.array([self._predict_row(row, self.root) for row in X_np])