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
        if len(y) == 0: return 0
        if self.regression:
            return np.mean(y)
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def _split(self, X, y):
        best_feat, best_thresh = None, None
        best_cost = np.inf 
        
        best_nan_go_left = True
        best_is_cat = False

        n_samples, n_features = X.shape
        parent_cost = self._cost(y)
        
        if self.regression:
            pass
        else:
             unique_classes, y_encoded = np.unique(y, return_inverse=True)
             n_classes = len(unique_classes)
        
        for feat_idx in range(n_features) :
            X_col = X[:, feat_idx]
            is_nan = np.isnan(X_col)
            
            if np.all(is_nan): continue
            
            X_not_nan = X_col[~is_nan]
            y_not_nan = y[~is_nan]

            unique_values = np.unique(X_not_nan)
            
            is_cat = len(unique_values) < 15 and np.issubdtype(unique_values.dtype, np.integer)
            
            if is_cat:
                candidates = unique_values
                y_nan = y[is_nan]
                
                for thresh in candidates:
                     is_eq = (X_not_nan == thresh)
                     y_eq = y_not_nan[is_eq]
                     y_neq = y_not_nan[~is_eq]
                     
                     if len(y_eq) == 0 or len(y_neq) == 0: continue
                     
                     nan_directions = [True, False] if np.any(is_nan) else [True]
                     for nan_go_left in nan_directions:
                        if nan_go_left:
                            y_left = np.concatenate([y_eq, y_nan])
                            y_right = y_neq
                        else:
                            y_left = y_eq
                            y_right = np.concatenate([y_neq, y_nan])
                            
                        n = len(y)
                        curr_cost = (len(y_left)/n) * self._cost(y_left) + \
                                    (len(y_right)/n) * self._cost(y_right)
                        
                        if curr_cost < best_cost:
                            best_cost = curr_cost
                            best_feat = feat_idx
                            best_thresh = thresh
                            best_nan_go_left = nan_go_left
                            best_is_cat = True
            else:
                 # Continuous split optimization
                sort_idx = np.argsort(X_not_nan)
                X_sorted = X_not_nan[sort_idx]
                
                # Filter valid splits
                valid_split_mask = np.concatenate([X_sorted[:-1] != X_sorted[1:], [False]])
                if not np.any(valid_split_mask): continue
                
                thresholds = X_sorted[valid_split_mask]
                
                # NaNs
                y_nan = y[is_nan]
                n_nan = len(y_nan)

                if self.regression:
                    y_sorted = y_not_nan[sort_idx]
                    
                    # Compute cumsums
                    # sum(y), sum(y^2), n
                    y_cumsum = np.cumsum(y_sorted)
                    y2_cumsum = np.cumsum(y_sorted ** 2)
                    n_cumsum = np.arange(1, len(y_sorted) + 1)
                    
                    y_total = y_cumsum[-1]
                    y2_total = y2_cumsum[-1]
                    n_total = n_cumsum[-1]
                    
                    # Arrays for split points
                    # Left
                    sum_l = y_cumsum[valid_split_mask]
                    sum2_l = y2_cumsum[valid_split_mask]
                    n_l = n_cumsum[valid_split_mask]
                    
                    # Right
                    sum_r = y_total - sum_l
                    sum2_r = y2_total - sum2_l
                    n_r = n_total - n_l
                    
                    # Nan stats
                    if n_nan > 0:
                        sum_nan = np.sum(y_nan)
                        sum2_nan = np.sum(y_nan**2)
                    else:
                        sum_nan = 0
                        sum2_nan = 0
                    
                    cand_costs = []
                    cand_nan_dirs = []
                    
                    for nan_go_left in [True, False]:
                        if nan_go_left:
                            sl = sum_l + sum_nan
                            s2l = sum2_l + sum2_nan
                            nl = n_l + n_nan
                            
                            sr = sum_r
                            s2r = sum2_r
                            nr = n_r
                        else:
                            sl = sum_l
                            s2l = sum2_l
                            nl = n_l
                            
                            sr = sum_r + sum_nan
                            s2r = sum2_r + sum2_nan
                            nr = n_r + n_nan
                        sse_l = s2l - (sl**2)/nl
                        sse_r = s2r - (sr**2)/nr
                        total_sse = sse_l + sse_r
                        curr_cost = total_sse / n_samples
                        
                        cand_costs.append(curr_cost)
                        cand_nan_dirs.append(np.full(curr_cost.shape, nan_go_left))

                else:
                    y_sorted_enc = np.unique(y, return_inverse=True)[1][~is_nan][sort_idx]
                    
                    # One hot
                    y_onehot = np.eye(n_classes)[y_sorted_enc]
                    
                    # Cumsum counts
                    left_cnts = np.cumsum(y_onehot, axis=0) # (N, k)
                    total_cnts = left_cnts[-1]
                    right_cnts = total_cnts - left_cnts
                    
                    # Filter
                    left_cnts = left_cnts[valid_split_mask]
                    right_cnts = right_cnts[valid_split_mask]
                    
                    n_l = np.sum(left_cnts, axis=1)
                    n_r = np.sum(right_cnts, axis=1)
                    
                    # Nan counts
                    if n_nan > 0:
                         nan_cnts = np.bincount(np.unique(y, return_inverse=True)[1][is_nan], minlength=n_classes)
                    else:
                         nan_cnts = np.zeros(n_classes)
                         
                    cand_costs = []
                    cand_nan_dirs = []
                    
                    for nan_go_left in [True, False]:
                        if nan_go_left:
                            lc = left_cnts + nan_cnts
                            rc = right_cnts
                            nl = n_l + n_nan
                            nr = n_r
                        else:
                            lc = left_cnts
                            rc = right_cnts + nan_cnts
                            nl = n_l
                            nr = n_r + n_nan
                            
                        sum_sq_l = np.sum(lc**2, axis=1)
                        sum_sq_r = np.sum(rc**2, axis=1)

                        term_l = sum_sq_l / nl
                        term_r = sum_sq_r / nr
                        curr_cost = 1 - (term_l + term_r) / n_samples
                        
                        cand_costs.append(curr_cost)
                        cand_nan_dirs.append(np.full(curr_cost.shape, nan_go_left))
                
                # Compare candidates
                cand_costs = np.concatenate(cand_costs)
                cand_nan_dirs = np.concatenate(cand_nan_dirs)
                cand_thresholds = np.concatenate([thresholds, thresholds])
                
                best_idx = np.argmin(cand_costs)
                curr_best_cost = cand_costs[best_idx]
                
                if curr_best_cost < best_cost:
                    best_cost = curr_best_cost
                    best_feat = feat_idx
                    best_thresh = cand_thresholds[best_idx]
                    best_nan_go_left = cand_nan_dirs[best_idx]
                    best_is_cat = False

        if best_feat is None:
             return None, None, False, True

        return best_feat, best_thresh, best_is_cat, best_nan_go_left

    def _grow(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        if len(y) == 0: return Node(value=0) 
        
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
    
    def _prune(self, node, X, y):
        if node.left is None: return node

        X_col = X[:, node.feature]
        is_nan = np.isnan(X_col)
        
        if node.is_cat:
            base_left = (X_col == node.threshold)
        else:
            base_left = (X_col <= node.threshold)
            
        if node.nan_go_left:
            left_mask = base_left | is_nan
        else:
            left_mask = base_left & (~is_nan)


        node.left = self._prune(node.left, X[left_mask], y[left_mask])
        node.right = self._prune(node.right, X[~left_mask], y[~left_mask])

        if node.left.left is None and node.right.left is None:
            leaf_cost = self._cost(y)
            
            n = len(y)
            if n == 0: return node

            child_cost = (len(y[left_mask])/n * self._cost(y[left_mask])) + \
                         (len(y[~left_mask])/n * self._cost(y[~left_mask]))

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