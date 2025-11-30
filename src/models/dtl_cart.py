import numpy as np
import pandas as pd

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value 

class DecisionTreeCART:
    def __init__(self, max_depth=100, min_samples=2, ccp_alpha=0.0, regression=False):
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.ccp_alpha = ccp_alpha
        self.regression = regression
        self.root = None

    def _cost(self, y):
        if len(y) == 0: return 0
        if self.regression:
            return np.var(y)
        
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1 - np.sum(probs ** 2)

    def _get_prediction(self, y):

        if self.regression:
            return np.mean(y)
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def _split(self, X, y):
        best_feat, best_thresh = None, None
        best_cost = np.inf
        parent_cost = self._cost(y)
        
        for feat_idx in range(X.shape[1]):
            thresholds = np.unique(X[:, feat_idx])
            for i in range(1, len(thresholds)):
                thresh = (thresholds[i] + thresholds[i-1]) / 2
                
                left_mask = X[:, feat_idx] <= thresh
                y_left, y_right = y[left_mask], y[~left_mask]

                if len(y_left) == 0 or len(y_right) == 0: continue
                n = len(y)
                curr_cost = (len(y_left)/n) * self._cost(y_left) + \
                            (len(y_right)/n) * self._cost(y_right)

                if curr_cost < best_cost:
                    best_cost = curr_cost
                    best_feat = feat_idx
                    best_thresh = thresh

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

    def _prune(self, node, X, y):

        if node.left is None: return node


        left_mask = X[:, node.feature] <= node.threshold
        node.left = self._prune(node.left, X[left_mask], y[left_mask])
        node.right = self._prune(node.right, X[~left_mask], y[~left_mask])

        if node.left.left is None and node.right.left is None:
            leaf_cost = self._cost(y)
            
            child_cost = (len(y[left_mask])/len(y) * self._cost(y[left_mask])) + \
                         (len(y[~left_mask])/len(y) * self._cost(y[~left_mask]))

            effective_alpha = leaf_cost - child_cost

            if effective_alpha < self.ccp_alpha:
                return Node(value=node.value)

        return node

    def fit(self, X, y):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        y_np = y.values if isinstance(y, pd.Series) else y
        
        self.root = self._grow(X_np, y_np)
        
        if self.ccp_alpha > 0.0:
            self.root = self._prune(self.root, X_np, y_np)

    def _predict_row(self, row, node):
        if node.left is None: return node.value
        if row[node.feature] <= node.threshold:
            return self._predict_row(row, node.left)
        return self._predict_row(row, node.right)

    def predict(self, X):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        return np.array([self._predict_row(row, self.root) for row in X_np])