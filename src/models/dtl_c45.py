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

        # Pre-calculate counts for parent
        parent_counts = np.bincount(y) if np.issubdtype(y.dtype, np.integer) else np.unique(y, return_counts=True)[1]
        
        for feat_idx in range(n_features) :
            X_col = X[:, feat_idx]
            is_nan = np.isnan(X_col)
            
            # If all are NaN, skip
            if np.all(is_nan): continue

            # Separate NaN and non-NaN
            X_not_nan = X_col[~is_nan]
            y_not_nan = y[~is_nan]
            
            # Check if categorical
            unique_values = np.unique(X_not_nan)
            is_cat = len(unique_values) < 15 and np.issubdtype(unique_values.dtype, np.integer)

            if is_cat:
                candidates = unique_values
                
                y_nan = y[is_nan]
                
                for thresh in candidates:
                    # Categorical split: == vs !=
                    is_eq = (X_not_nan == thresh)
                    
                    # Left = (X == thresh) U (NaN if nan_go_left)
                    # Right = (X != thresh) U (NaN if !nan_go_left)
                    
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
                            
                        curr_entropy = (len(y_left)/n_samples) * self._entropy(y_left) + \
                                       (len(y_right)/n_samples) * self._entropy(y_right)
                        
                        info_gain = parent_entropy - curr_entropy
                        split_info = self._split_info(y_left, y_right)
                        
                        gain_ratio = 0 if split_info == 0 else info_gain / split_info
                        
                        if gain_ratio > best_gain_ratio:
                            best_gain_ratio = gain_ratio
                            best_feat = feat_idx
                            best_thresh = thresh
                            best_nan_go_left = nan_go_left
                            best_is_cat = True

            else:
                # Continuous split
                # Sort by feature value
                sort_idx = np.argsort(X_not_nan)
                X_sorted = X_not_nan[sort_idx]
                y_sorted = y_not_nan[sort_idx]
                
                context_classes, y_encoded = np.unique(y, return_inverse=True)
                n_classes = len(context_classes)
                
                y_sorted_enc = np.unique(y, return_inverse=True)[1][~is_nan][sort_idx]
                
                y_onehot = np.eye(n_classes)[y_sorted_enc]
                
                left_cnts = np.cumsum(y_onehot, axis=0)
                total_cnts = left_cnts[-1]
                right_cnts = total_cnts - left_cnts
                
                n_left = np.arange(1, len(y_sorted) + 1)
                n_right = len(y_sorted) - n_left

                valid_split_mask = np.concatenate([X_sorted[:-1] != X_sorted[1:], [False]])
                
                valid_split_mask = valid_split_mask & (n_right > 0)
                
                if not np.any(valid_split_mask): continue
                
                left_cnts = left_cnts[valid_split_mask]
                right_cnts = right_cnts[valid_split_mask]
                n_left = n_left[valid_split_mask]
                n_right = n_right[valid_split_mask]
                thresholds = X_sorted[valid_split_mask]

                # Left entropy
                p_left = left_cnts / n_left[:, None] # (n_splits, n_classes)
                # Avoid log(0)
                ent_left = -np.sum(p_left * np.log2(p_left + 1e-9), axis=1)
                
                # Right entropy
                p_right = right_cnts / n_right[:, None]
                ent_right = -np.sum(p_right * np.log2(p_right + 1e-9), axis=1)
                
                y_nan = y[is_nan]
                n_nan = len(y_nan)
                
                if n_nan > 0:
                    nan_counts_enc = np.bincount(np.unique(y, return_inverse=True)[1][is_nan], minlength=n_classes)
                else:
                    nan_counts_enc = np.zeros(n_classes)
                
                cand_gain_ratios = []
                cand_nan_dirs = []
                
                for nan_go_left in [True, False]:
                    if nan_go_left:
                        l_c = left_cnts + nan_counts_enc
                        r_c = right_cnts
                        n_l = n_left + n_nan
                        n_r = n_right
                    else:
                        l_c = left_cnts
                        r_c = right_cnts + nan_counts_enc
                        n_l = n_left
                        n_r = n_right + n_nan
                        
                    p_l = l_c / n_l[:, None]
                    e_l = -np.sum(p_l * np.log2(p_l + 1e-9), axis=1)
                    
                    p_r = r_c / n_r[:, None]
                    e_r = -np.sum(p_r * np.log2(p_r + 1e-9), axis=1)
                    
                    curr_ent = (n_l / n_samples) * e_l + (n_r / n_samples) * e_r
                    info_gain = parent_entropy - curr_ent
                    
                    # Split Info
                    p_l_split = n_l / n_samples
                    p_r_split = n_r / n_samples
                    split_info = - (p_l_split * np.log2(p_l_split + 1e-9) + p_r_split * np.log2(p_r_split + 1e-9))
                    
                    with np.errstate(divide='ignore', invalid='ignore'):
                        gr = info_gain / split_info
                        gr = np.nan_to_num(gr)
                    
                    cand_gain_ratios.append(gr)
                    cand_nan_dirs.append(np.full(gr.shape, nan_go_left))

                cand_gain_ratios = np.concatenate(cand_gain_ratios)
                cand_nan_dirs = np.concatenate(cand_nan_dirs)
                cand_thresholds = np.concatenate([thresholds, thresholds])
                
                best_idx = np.argmax(cand_gain_ratios)
                curr_best_gr = cand_gain_ratios[best_idx]
                
                if curr_best_gr > best_gain_ratio:
                    best_gain_ratio = curr_best_gr
                    best_feat = feat_idx
                    best_thresh = cand_thresholds[best_idx]
                    best_nan_go_left = cand_nan_dirs[best_idx]
                    best_is_cat = False
        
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