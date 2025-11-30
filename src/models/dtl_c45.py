import numpy as np
import pandas as pd

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, is_cat=False, nan_go_left=True):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.is_cat = is_cat
        self.nan_go_left = nan_go_left 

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
        if len(values) == 0: return None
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
        
        best_nan_go_left = True
        best_is_cat = False

        parent_entropy = self._entropy(y)
        n_samples, n_features = X.shape

        for feat_idx in range(n_features) :
            X_col = X[:, feat_idx]

            # Null value handling
            is_nan = np.isnan(X_col)
            if np.sum(~is_nan) == 0: continue

            unique_values = np.unique(X_col[~is_nan])
            
            is_cat = len(unique_values) < 15 and np.issubdtype(unique_values.dtype, np.integer)

            candidates = []
            if is_cat:
                candidates = unique_values
            else:
                candidates = (unique_values[:-1] + unique_values[1:]) / 2

            for thresh in candidates:
                nan_directions = [True, False]
                for nan_go_left in nan_directions:
                    if is_cat:
                        base_left = (X_col == thresh)
                    else:
                        base_left = (X_col <= thresh)

                    if nan_go_left:
                        left_mask = base_left | is_nan
                    else:
                        left_mask = base_left & (~is_nan)

                    y_left, y_right = y[left_mask], y[~left_mask]

                    if len(y_left) == 0 or len(y_right) == 0: continue

                    n = len(y)
                    curr_entropy = (len(y_left)/n) * self._entropy(y_left) + \
                                (len(y_right)/n) * self._entropy(y_right)

                    info_gain = parent_entropy - curr_entropy
                    split_info = self._split_info(y_left, y_right)

                    if split_info == 0:
                        gain_ratio = 0
                    else:
                        gain_ratio = info_gain / split_info

                    if gain_ratio > best_gain_ratio:
                        best_gain_ratio = gain_ratio
                        best_feat = feat_idx
                        best_thresh = thresh
                        best_nan_go_left = nan_go_left
                        best_is_cat = is_cat
        
        if best_gain_ratio < self.min_gain:
            return None, None, False, True 

        return best_feat, best_thresh, best_is_cat, best_nan_go_left

    def _grow(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))
    
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples):
            return Node(value=self._get_prediction(y))

        feat_idx, thresh, best_is_cat, nan_go_left = self._split(X, y)

        if feat_idx is None:
            return Node(value=self._get_prediction(y))

        X_col = X[:, feat_idx]
        is_nan = np.isnan(X_col)

        if best_is_cat: 
            base_left = (X_col == thresh)
        else : 
            base_left = (X_col <= thresh)

        if nan_go_left :
            left_mask = base_left | is_nan
        else :
            left_mask = base_left & (~is_nan)

        if np.sum(left_mask) == 0 or np.sum(~left_mask) == 0:
            return Node(value=self._get_prediction(y))

        left_node = self._grow(X[left_mask], y[left_mask], depth + 1)
        right_node = self._grow(X[~left_mask], y[~left_mask], depth + 1)

        return Node(feat_idx, thresh, left_node, right_node, value=self._get_prediction(y), is_cat=best_is_cat, nan_go_left=nan_go_left)

    def fit(self, X, y):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        y_np = y.values if isinstance(y, pd.Series) else y
        self.root = self._grow(X_np, y_np)

    def _predict_row(self, row, node):
        if node.left is None: return node.value
        val = row[node.feature]

        is_val_nan = pd.isna(val) if isinstance (val, (float, np.floating)) else False

        if is_val_nan : 
            if node.nan_go_left:
                return self._predict_row(row, node.left)
            else:
                return self._predict_row(row, node.right)

        if node.is_cat: 
            if val == node.threshold:
                return self._predict_row(row, node.left)
            else:
                return self._predict_row(row, node.right)

        else :
            if val <= node.threshold:
                return self._predict_row(row, node.left)
            else:
                return self._predict_row(row, node.right)

    def predict(self, X):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        return np.array([self._predict_row(row, self.root) for row in X_np])