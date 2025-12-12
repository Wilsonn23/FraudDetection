import numpy as np
import pandas as pd

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, is_cat=False, prob_left=1.0):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value       
        self.is_cat = is_cat
        self.prob_left = prob_left

class DecisionTreeC45:
    def __init__(self, max_depth=100, min_samples=2, min_gain=1e-7, class_weight=None):
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.min_gain = min_gain 
        self.root = None
        self.class_weight = class_weight
        self.classes_ = None # Untuk menyimpan daftar kelas unik

    def _entropy(self, y, w):
        total_w = np.sum(w)
        if total_w == 0: return 0
        
        # Menggunakan np.unique untuk general case (aman untuk float weights)
        classes = np.unique(y)
        counts = np.array([np.sum(w[y == c]) for c in classes])
             
        probs = counts / total_w
        return -np.sum(probs * np.log2(probs + 1e-9))

    def _get_class_probabilities(self, y, w):
        # Helper untuk mengembalikan dictionary probabilitas {kelas: probabilitas}
        total_w = np.sum(w)
        if total_w == 0: return {}
        
        probs = {}
        for cls in self.classes_:
            weight_cls = np.sum(w[y == cls])
            probs[cls] = weight_cls / total_w
        return probs

    def _split_info(self, n_left, n_right):
        n = n_left + n_right
        if n == 0: return 0
        p_left = n_left / n
        p_right = n_right / n
        
        si = 0
        if p_left > 0: si -= p_left * np.log2(p_left)
        if p_right > 0: si -= p_right * np.log2(p_right)
        return si

    def _split(self, X, y, w):
        best_feat, best_thresh = None, None
        best_gain_ratio = -1
        best_is_cat = False

        best_prob_left = 0.5 
        total_w_global = np.sum(w)
        
        _, n_features = X.shape

        for feat_idx in range(n_features) :
            X_col = X[:, feat_idx]
            is_nan = np.isnan(X_col)
            
            if np.all(is_nan): continue
            mask_not_nan = ~is_nan
            X_known = X_col[mask_not_nan]
            y_known = y[mask_not_nan]
            w_known = w[mask_not_nan]
            
            total_w_known = np.sum(w_known)
            if total_w_known == 0: continue
            parent_entropy = self._entropy(y_known, w_known)
            fraction_known = total_w_known / total_w_global
            unique_values = np.unique(X_known)
            # Heuristic Categorical
            is_cat = len(unique_values) < 15 and np.issubdtype(unique_values.dtype, np.integer)

            if is_cat:
                candidates = unique_values
                for thresh in candidates:
                    is_eq = (X_known == thresh)
                    
                    # Split Known Data
                    w_left = w_known[is_eq]
                    y_left = y_known[is_eq]
                    
                    w_right = w_known[~is_eq]
                    y_right = y_known[~is_eq]
                    
                    if len(y_left) == 0 or len(y_right) == 0: continue

                    sum_w_left = np.sum(w_left)
                    sum_w_right = np.sum(w_right)
                    
                    # Hitung Entropy Anak
                    curr_entropy = (sum_w_left/total_w_known) * self._entropy(y_left, w_left) + \
                                   (sum_w_right/total_w_known) * self._entropy(y_right, w_right)
                    
                    # Calculate Gain & Apply Penalty Fraction
                    info_gain = fraction_known * (parent_entropy - curr_entropy)
                    
                    split_info = self._split_info(sum_w_left, sum_w_right)
                    gain_ratio = 0 if split_info == 0 else info_gain / split_info
                    
                    if gain_ratio > best_gain_ratio:
                        best_gain_ratio = gain_ratio
                        best_feat = feat_idx
                        best_thresh = thresh
                        best_is_cat = True
                        best_prob_left = sum_w_left / total_w_known

            else:
                sort_idx = np.argsort(X_known)
                X_sorted = X_known[sort_idx]
                y_sorted = y_known[sort_idx]
                w_sorted = w_known[sort_idx]
                
    
                context_classes, y_encoded = np.unique(y, return_inverse=True) # Pakai y global agar indeks konsisten
                n_classes = len(context_classes)
                
                y_known_enc = np.searchsorted(context_classes, y_sorted)

                y_onehot = np.eye(n_classes)[y_known_enc]
                y_weighted_onehot = y_onehot * w_sorted[:, None]
                
                left_cnts = np.cumsum(y_weighted_onehot, axis=0)
                total_cnts = left_cnts[-1]
                right_cnts = total_cnts - left_cnts
                
                n_left = np.cumsum(w_sorted)
                n_right = n_left[-1] - n_left

                valid_split_mask = np.concatenate([X_sorted[:-1] != X_sorted[1:], [False]])                
                valid_split_mask = valid_split_mask & (n_right > 0)
                
                if not np.any(valid_split_mask): continue
                
                left_cnts = left_cnts[valid_split_mask]
                right_cnts = right_cnts[valid_split_mask]
                n_left_arr = n_left[valid_split_mask]
                n_right_arr = n_right[valid_split_mask]
                thresholds = X_sorted[valid_split_mask]

                # Hitung Entropy
                p_left = left_cnts / n_left_arr[:, None]
                ent_left = -np.sum(p_left * np.log2(p_left + 1e-9), axis=1)
                
                p_right = right_cnts / n_right_arr[:, None]
                ent_right = -np.sum(p_right * np.log2(p_right + 1e-9), axis=1)
                
                curr_ent = (n_left_arr / total_w_known) * ent_left + (n_right_arr / total_w_known) * ent_right
                
                # Vectorized Gain & Penalty
                info_gain = fraction_known * (parent_entropy - curr_ent)
                
                # Vectorized Split Info
                p_l_split = n_left_arr / total_w_known
                p_r_split = n_right_arr / total_w_known
                split_info = - (p_l_split * np.log2(p_l_split + 1e-9) + p_r_split * np.log2(p_r_split + 1e-9))
                
                with np.errstate(divide='ignore', invalid='ignore'):
                    gr_arr = info_gain / split_info
                    gr_arr = np.nan_to_num(gr_arr)
                
                best_idx_local = np.argmax(gr_arr)
                curr_best_gr = gr_arr[best_idx_local]
                
                if curr_best_gr > best_gain_ratio:
                    best_gain_ratio = curr_best_gr
                    best_feat = feat_idx
                    best_thresh = thresholds[best_idx_local]
                    best_is_cat = False
                    best_prob_left = n_left_arr[best_idx_local] / total_w_known

        if best_gain_ratio < self.min_gain:
            return None, None, False, 0.5
        
        return best_feat, best_thresh, best_is_cat, best_prob_left

    def _grow(self, X, y, w, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))
    
        if ((self.max_depth is not None and depth >= self.max_depth) or n_labels == 1 or n_samples < self.min_samples):
            return Node(value=self._get_class_probabilities(y, w))

        feat_idx, thresh, best_is_cat, prob_left = self._split(X, y, w)

        if feat_idx is None:
            return Node(value=self._get_class_probabilities(y, w))

        X_col = X[:, feat_idx]
        is_nan = np.isnan(X_col)

        mask_known = ~is_nan
        X_known = X[mask_known]
        y_known = y[mask_known]
        w_known = w[mask_known]
        
        X_col_known = X_known[:, feat_idx]
        if best_is_cat:
            left_mask_known = (X_col_known == thresh)
        else:
            left_mask_known = (X_col_known <= thresh)
            
        X_left_known = X_known[left_mask_known]
        y_left_known = y_known[left_mask_known]
        w_left_known = w_known[left_mask_known]
        
        X_right_known = X_known[~left_mask_known]
        y_right_known = y_known[~left_mask_known]
        w_right_known = w_known[~left_mask_known]

        if np.any(is_nan):
            X_nan = X[is_nan]
            y_nan = y[is_nan]
            w_nan = w[is_nan]
            
            w_nan_left = w_nan * prob_left
            w_nan_right = w_nan * (1.0 - prob_left)
            
            X_left_final = np.concatenate([X_left_known, X_nan], axis=0)
            y_left_final = np.concatenate([y_left_known, y_nan], axis=0)
            w_left_final = np.concatenate([w_left_known, w_nan_left], axis=0)
            
            X_right_final = np.concatenate([X_right_known, X_nan], axis=0)
            y_right_final = np.concatenate([y_right_known, y_nan], axis=0)
            w_right_final = np.concatenate([w_right_known, w_nan_right], axis=0)
            
        else:
            X_left_final, y_left_final, w_left_final = X_left_known, y_left_known, w_left_known
            X_right_final, y_right_final, w_right_final = X_right_known, y_right_known, w_right_known
 
        if np.sum(w_left_final) == 0 or np.sum(w_right_final) == 0:
            return Node(value=self._get_class_probabilities(y, w))

        left_node = self._grow(X_left_final, y_left_final, w_left_final, depth + 1)
        right_node = self._grow(X_right_final, y_right_final, w_right_final, depth + 1)

        return Node(feat_idx, thresh, left_node, right_node, 
                    value=self._get_class_probabilities(y, w),
                    is_cat=best_is_cat, 
                    prob_left=prob_left) 

    def fit(self, X, y):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        y_np = y.values if isinstance(y, pd.Series) else y
        
        self.classes_ = np.unique(y_np)
        
        if self.class_weight == 'balanced':
            unique_classes, y_counts = np.unique(y_np, return_counts=True)
            n_samples = len(y_np)
            n_classes = len(unique_classes)
            class_weight_dict = {cls: n_samples / (n_classes * count) for cls, count in zip(unique_classes, y_counts)}
            self.sample_weight = np.array([class_weight_dict[y_i] for y_i in y_np])
        elif self.class_weight : 
            self.sample_weight = np.array([self.class_weight.get(y_i, 1) for y_i in y_np])
        else :
            self.sample_weight = np.ones(len(y_np), dtype=float)

        self.root = self._grow(X_np, y_np, self.sample_weight)

    def _predict_proba_row(self, row, node):
        if node.left is None: return node.value
        
        val = row[node.feature]
        is_val_nan = pd.isna(val) if isinstance (val, (float, np.floating)) else False

        if is_val_nan:
            left_probs = self._predict_proba_row(row, node.left)
            right_probs = self._predict_proba_row(row, node.right)
            
            combined_probs = {}
            for cls in self.classes_:
                p_l = left_probs.get(cls, 0)
                p_r = right_probs.get(cls, 0)
                combined_probs[cls] = (node.prob_left * p_l) + ((1.0 - node.prob_left) * p_r)
            return combined_probs

        if node.is_cat: 
            if val == node.threshold:
                return self._predict_proba_row(row, node.left)
            else:
                return self._predict_proba_row(row, node.right)
        else :
            if val <= node.threshold:
                return self._predict_proba_row(row, node.left)
            else:
                return self._predict_proba_row(row, node.right)

    def predict_proba(self, X):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        probs_list = [self._predict_proba_row(row, self.root) for row in X_np]
        prob_matrix = np.zeros((len(X_np), len(self.classes_)))
        for i, p_dict in enumerate(probs_list):
            for j, cls in enumerate(self.classes_):
                prob_matrix[i, j] = p_dict.get(cls, 0.0)
        return prob_matrix

    def predict(self, X):
        prob_matrix = self.predict_proba(X)
        idx_max = np.argmax(prob_matrix, axis=1)
        return self.classes_[idx_max]