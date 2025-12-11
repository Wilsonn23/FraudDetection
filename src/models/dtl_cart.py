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
    def __init__(self, max_depth=100, min_samples=2, ccp_alpha=0.0, regression=False, class_weight=None):
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.ccp_alpha = ccp_alpha
        self.regression = regression
        self.root = None
        self.class_weight = class_weight

    def _cost(self, y, w):
        total_weight = np.sum(w)
        if total_weight == 0: return 0
        if self.regression:
            mean = np.average(y, weights=w)
            return np.average((y - mean)**2, weights=w)
        else:
            if np.issubdtype(y.dtype, np.integer):
                 classes, y_idx = np.unique(y, return_inverse=True)
                 counts = np.bincount(y_idx, weights=w)
            else:
                 classes = np.unique(y)
                 counts = np.array([np.sum(w[y == c]) for c in classes])
            
            probs = counts / total_weight
            return 1 - np.sum(probs ** 2)

    # def _get_prediction(self, y):
    #     if len(y) == 0: return 0
    #     if self.regression:
    #         return np.mean(y)
    #     values, counts = np.unique(y, return_counts=True)
    #     return values[np.argmax(counts)]

    # def _get_prediction(self, y, w=None):
    #     if len(y) == 0: return 0
    #     if self.regression:
    #         return np.average(y, weights=w)
        
    #     # Weighted Voting Logic
    #     if w is None:
    #         w = np.ones(len(y))
        
    #     unique_classes = np.unique(y)
    #     class_weights = {}
        
    #     for cls in unique_classes:
    #         # Jumlahkan bobot untuk kelas tersebut, bukan jumlah baris
    #         class_weights[cls] = np.sum(w[y == cls])
        
    #     # Return kelas dengan total bobot terbesar
    #     return max(class_weights, key=class_weights.get)

    def _get_prediction(self, y, w=None):
        if len(y) == 0: return 0
        if self.regression:
            return np.average(y, weights=w)
        
        # Weighted Voting Logic
        if w is None:
            w = np.ones(len(y))
        
        # Jika y integer (hasil label encoder), pakai bincount lebih cepat
        if np.issubdtype(y.dtype, np.integer) and np.min(y) >= 0:
             counts = np.bincount(y, weights=w)
             return np.argmax(counts)
        else:
            # Fallback untuk tipe data lain
            unique_classes = np.unique(y)
            class_weights = {cls: np.sum(w[y == cls]) for cls in unique_classes}
            return max(class_weights, key=class_weights.get)

    def _split(self, X, y, w):
        best_feat, best_thresh = None, None
        best_cost = np.inf 
        
        best_nan_go_left = True
        best_is_cat = False

        n_samples, n_features = X.shape
        parent_cost = self._cost(y, w)
        
        if self.regression:
            pass
        else:
             unique_classes, y_encoded = np.unique(y, return_inverse=True)
             n_classes = len(unique_classes)
        
        for feat_idx in range(n_features) :
            X_col = X[:, feat_idx]
            is_nan = np.isnan(X_col)
            
            if np.all(is_nan): continue
            
            mask_not_nan = ~is_nan
            X_not_nan = X_col[mask_not_nan]
            y_not_nan = y[mask_not_nan]
            w_not_nan = w[mask_not_nan]

            unique_values = np.unique(X_not_nan)
            
            is_cat = len(unique_values) < 15 and np.issubdtype(unique_values.dtype, np.integer)
            
            if is_cat:
                candidates = unique_values
                y_nan = y[is_nan]
                w_nan = w[is_nan]
                
                for thresh in candidates:
                     is_eq = (X_not_nan == thresh)
                     y_eq = y_not_nan[is_eq]
                     w_eq = w_not_nan[is_eq]
                     
                     y_neq = y_not_nan[~is_eq]
                     w_neq = w_not_nan[~is_eq]
                     
                     if len(y_eq) == 0 or len(y_neq) == 0: continue
                     
                     nan_directions = [True, False] if np.any(is_nan) else [True]
                     for nan_go_left in nan_directions:
                        if nan_go_left:
                            # y_left = np.concatenate([y_eq, y_nan])
                            w_left = np.concatenate([w_eq, w_nan])
                            y_left = np.concatenate([y_eq, y_nan])
                            
                            w_right = w_neq
                            y_right = y_neq
                        else:
                            w_left = w_eq
                            y_left = y_eq
                            
                            w_right = np.concatenate([w_neq, w_nan])
                            y_right = np.concatenate([y_neq, y_nan])
                        
                        n_total_w = np.sum(w)
                        curr_cost = (np.sum(w_left)/n_total_w) * self._cost(y_left, w_left) + \
                                    (np.sum(w_right)/n_total_w) * self._cost(y_right, w_right)
                        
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
                w_sorted = w_not_nan[sort_idx]
                
                # Filter valid splits
                valid_split_mask = np.concatenate([X_sorted[:-1] != X_sorted[1:], [False]])
                if not np.any(valid_split_mask): continue
                
                thresholds = X_sorted[valid_split_mask]
                
                # NaNs
                y_nan = y[is_nan]
                w_nan = w[is_nan]
                n_nan_w = np.sum(w_nan) if len(w_nan) > 0 else 0

                if self.regression:
                    y_sorted = y_not_nan[sort_idx]
                    
                    # Compute weighted cumsums
                    # We need: sum(w*y), sum(w*y^2), sum(w)
                    y_w = y_sorted * w_sorted
                    y2_w = (y_sorted ** 2) * w_sorted
                    
                    y_cumsum = np.cumsum(y_w)
                    y2_cumsum = np.cumsum(y2_w)
                    w_cumsum = np.cumsum(w_sorted)
                    
                    y_total = y_cumsum[-1]
                    y2_total = y2_cumsum[-1]
                    w_total = w_cumsum[-1]
                    
                    # Left
                    sum_l = y_cumsum[valid_split_mask]
                    sum2_l = y2_cumsum[valid_split_mask]
                    n_l = w_cumsum[valid_split_mask]
                    
                    # Right
                    sum_r = y_total - sum_l
                    sum2_r = y2_total - sum2_l
                    n_r = w_total - n_l
                    
                    # Nan stats
                    if n_nan_w > 0:
                        sum_nan = np.sum(y_nan * w_nan)
                        sum2_nan = np.sum((y_nan**2) * w_nan)
                    else:
                        sum_nan = 0
                        sum2_nan = 0
                    
                    cand_costs = []
                    cand_nan_dirs = []
                    
                    for nan_go_left in [True, False]:
                        if nan_go_left:
                            sl = sum_l + sum_nan
                            s2l = sum2_l + sum2_nan
                            nl = n_l + n_nan_w
                            
                            sr = sum_r
                            s2r = sum2_r
                            nr = n_r
                        else:
                            sl = sum_l
                            s2l = sum2_l
                            nl = n_l
                            
                            sr = sum_r + sum_nan
                            s2r = sum2_r + sum2_nan
                            nr = n_r + n_nan_w
                        
                        sse_l = s2l - (sl**2)/(nl + 1e-9)
                        sse_r = s2r - (sr**2)/(nr + 1e-9)
                        total_sse = sse_l + sse_r
                        
                        curr_cost = total_sse / (nl + nr)
                        
                        cand_costs.append(curr_cost)
                        cand_nan_dirs.append(np.full(curr_cost.shape, nan_go_left))

                else:
                    y_sorted_enc = y_encoded[mask_not_nan][sort_idx]
                    
                    # One hot
                    y_onehot = np.eye(n_classes)[y_sorted_enc]
                    y_weighted_onehot = y_onehot * w_sorted[:, None]
                    
                    # Cumsum counts
                    left_cnts = np.cumsum(y_weighted_onehot, axis=0) # (N, k)
                    total_cnts = left_cnts[-1]
                    right_cnts = total_cnts - left_cnts
                    
                    # valid_split_mask should also check n_right > 0 (by weight)
                    n_left_w = np.cumsum(w_sorted)
                    n_right_w = n_left_w[-1] - n_left_w
                                        
                    # Filter
                    left_cnts = left_cnts[valid_split_mask]
                    right_cnts = right_cnts[valid_split_mask]
                    n_left_w = n_left_w[valid_split_mask]
                    n_right_w = n_right_w[valid_split_mask]
                    
                    # Ensure n_right > 0
                    valid_mask_2 = n_right_w > 0
                    if not np.any(valid_mask_2): continue
                    
                    left_cnts = left_cnts[valid_mask_2]
                    right_cnts = right_cnts[valid_mask_2]
                    n_left_w = n_left_w[valid_mask_2]
                    n_right_w = n_right_w[valid_mask_2]
                    thresholds = thresholds[valid_mask_2]
                    
                    n_l = np.sum(left_cnts, axis=1) # Should match n_left_w approx
                    n_r = np.sum(right_cnts, axis=1)
                    
                    # Nan counts
                    if n_nan_w > 0:
                         nan_indices = y_encoded[is_nan]
                         nan_cnts = np.bincount(nan_indices, weights=w_nan, minlength=n_classes)
                    else:
                         nan_cnts = np.zeros(n_classes)
                         
                    cand_costs = []
                    cand_nan_dirs = []
                    
                    for nan_go_left in [True, False]:
                        if nan_go_left:
                            lc = left_cnts + nan_cnts
                            rc = right_cnts
                            nl = n_left_w + n_nan_w
                            nr = n_right_w
                        else:
                            lc = left_cnts
                            rc = right_cnts + nan_cnts
                            nl = n_left_w
                            nr = n_right_w + n_nan_w
                            
                        # Gini cost = 1 - sum(p^2)
                        # Weighted Gini: 1 - sum((lc/nl)^2)
                        # = 1 - sum(lc^2)/nl^2
                        
                        sum_sq_l = np.sum(lc**2, axis=1)
                        sum_sq_r = np.sum(rc**2, axis=1)

                        term_l = 1 - (sum_sq_l / (nl**2 + 1e-9))
                        term_r = 1 - (sum_sq_r / (nr**2 + 1e-9))
                        
                        # Weighted average of Gini costs
                        curr_cost = (nl/n_samples * term_l) + (nr/n_samples * term_r)
                        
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

    def _grow(self, X, y, w, depth=0):
        n_samples, n_feats = X.shape
        # Base case jika y kosong
        if len(y) == 0: 
            return Node(value=0) 
        
        n_labels = len(np.unique(y))
    
        # Cek max_depth (Ini sudah benar Anda perbaiki)
        if ((self.max_depth is not None and depth >= self.max_depth) or n_labels == 1 or n_samples < self.min_samples):
            # PERBAIKAN 1: Masukkan 'w' agar voting menggunakan bobot
            return Node(value=self._get_prediction(y, w)) 

        feat_idx, thresh, best_is_cat, nan_go_left = self._split(X, y, w)

        # Jika tidak ada split yang valid
        if feat_idx is None:
            # PERBAIKAN 2: Masukkan 'w'
            return Node(value=self._get_prediction(y, w))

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

        # Jika salah satu sisi kosong
        if np.sum(left_mask) == 0 or np.sum(~left_mask) == 0:
            # PERBAIKAN 3: Masukkan 'w'
            return Node(value=self._get_prediction(y, w))

        # Rekursif (ini sudah benar, w dipotong sesuai mask)
        left_node = self._grow(X[left_mask], y[left_mask], w[left_mask], depth + 1)
        right_node = self._grow(X[~left_mask], y[~left_mask], w[~left_mask], depth + 1)

        # PERBAIKAN 4: Node internal juga perlu nilai value yang berbobot (opsional tapi disarankan)
        return Node(feat_idx, thresh, left_node, right_node, 
                    value=self._get_prediction(y, w), # <--- PERBAIKAN
                    is_cat=best_is_cat, nan_go_left=nan_go_left)
                    
    def _prune(self, node, X, y, w):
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

        node.left = self._prune(node.left, X[left_mask], y[left_mask], w[left_mask])
        node.right = self._prune(node.right, X[~left_mask], y[~left_mask], w[~left_mask])

        if node.left.left is None and node.right.left is None:
            leaf_cost = self._cost(y, w)
            
            total_w = np.sum(w)
            if total_w == 0: return node

            child_cost = (np.sum(w[left_mask])/total_w * self._cost(y[left_mask], w[left_mask])) + \
                         (np.sum(w[~left_mask])/total_w * self._cost(y[~left_mask], w[~left_mask]))

            effective_alpha = leaf_cost - child_cost

            if effective_alpha < self.ccp_alpha:
                return Node(value=node.value)

        return node

    def fit(self, X, y):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        y_np = y.values if isinstance(y, pd.Series) else y
        
        if self.class_weight == 'balanced':
            unique_classes, y_counts = np.unique(y_np, return_counts=True)
            n_samples = len(y_np)
            n_classes = len(unique_classes)
            class_weight_dict = {cls: n_samples / (n_classes * count) for cls, count in zip(unique_classes, y_counts)}
            self.sample_weight = np.array([class_weight_dict[y_i] for y_i in y_np])
        elif self.class_weight : 
            self.sample_weight = np.array([self.class_weight.get(y_i, 1) for y_i in y_np])
        else :
            self.sample_weight = np.ones(len(y_np))

        self.root = self._grow(X_np, y_np, self.sample_weight)

        if self.ccp_alpha > 0.0:
            self.root = self._prune(self.root, X_np, y_np, self.sample_weight)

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