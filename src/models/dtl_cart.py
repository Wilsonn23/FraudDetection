import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any, Union, List

class Node:
    """
    Representasi Node dalam pohon CART.
    Mendukung 'nan_go_left' untuk surrogate split sederhana.
    """
    def __init__(
        self, 
        feature: Optional[int] = None, 
        threshold: Any = None, 
        left: Optional['Node'] = None, 
        right: Optional['Node'] = None, 
        value: Any = None, 
        is_cat: bool = False, 
        nan_go_left: bool = True, 
        proba: Optional[Dict] = None,
        impurity: float = 0.0,
        samples: int = 0,
        value_counts: Any = None
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.is_cat = is_cat
        self.nan_go_left = nan_go_left 
        self.proba = proba 
        self.impurity = impurity
        self.samples = samples
        self.value_counts = value_counts 

class DecisionTreeCART:
    """
    Implementasi CART (Classification and Regression Trees).
    Fitur: Gini Index/MSE, CCP Pruning, Weighted Samples.
    """
    def __init__(self, max_depth: int = 100, min_samples: int = 2, ccp_alpha: float = 0.0, regression: bool = False, class_weight: Union[str, Dict] = None):
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.ccp_alpha = ccp_alpha
        self.regression = regression
        self.class_weight = class_weight
        
        self.root = None
        self.classes_ = None

    def _cost(self, y: np.ndarray, w: np.ndarray) -> float:
        """Menghitung Cost: MSE untuk Regresi, Gini untuk Klasifikasi."""
        total_weight = np.sum(w)
        if total_weight == 0: return 0
        
        if self.regression:
            mean = np.average(y, weights=w)
            return np.average((y - mean)**2, weights=w)
        else:
            # Gini Impurity
            if np.issubdtype(y.dtype, np.integer):
                 classes, y_idx = np.unique(y, return_inverse=True)
                 counts = np.bincount(y_idx, weights=w)
            else:
                 classes = np.unique(y)
                 counts = np.array([np.sum(w[y == c]) for c in classes])
            
            probs = counts / total_weight
            return 1 - np.sum(probs ** 2)

    def _get_proba(self, y: np.ndarray, w: np.ndarray = None) -> Optional[Dict]:
        """Mengembalikan probabilitas kelas (hanya klasifikasi)."""
        if self.regression: return None
        if len(y) == 0: return {}
        if w is None: w = np.ones(len(y))
        
        total_weight = np.sum(w)
        if total_weight == 0: return {}

        # Optimasi untuk integer labels
        if np.issubdtype(y.dtype, np.integer) and np.min(y) >= 0:
             counts = np.bincount(y, weights=w)
             classes = np.unique(y)
             probs = {cls: np.sum(w[y == cls]) / total_weight for cls in classes}
        else:
            unique_classes = np.unique(y)
            probs = {cls: np.sum(w[y == cls]) / total_weight for cls in unique_classes}
        return probs

    def _get_prediction(self, y: np.ndarray, w: np.ndarray = None):
        """Mengembalikan prediksi (Mean untuk regresi, Mode untuk klasifikasi)."""
        if len(y) == 0: return 0
        if self.regression:
            return np.average(y, weights=w)
        
        if w is None: w = np.ones(len(y))
        
        if np.issubdtype(y.dtype, np.integer) and np.min(y) >= 0:
             counts = np.bincount(y, weights=w)
             return np.argmax(counts)
        else:
            unique_classes = np.unique(y)
            class_weights = {cls: np.sum(w[y == cls]) for cls in unique_classes}
            return max(class_weights, key=class_weights.get)

    def _split(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Tuple:
        """Mencari split terbaik meminimalkan Cost (MSE/Gini)."""
        best_feat, best_thresh = None, None
        best_cost = np.inf 
        best_nan_go_left = True
        best_is_cat = False

        n_samples, n_features = X.shape
        
        # Pre-calculation for Classification
        if not self.regression:
             unique_classes, y_encoded = np.unique(y, return_inverse=True)
             n_classes = len(unique_classes)
        
        for feat_idx in range(n_features):
            X_col = X[:, feat_idx]
            is_nan = np.isnan(X_col)
            
            if np.all(is_nan): continue
            
            mask_not_nan = ~is_nan
            X_not_nan = X_col[mask_not_nan]
            y_not_nan = y[mask_not_nan]
            w_not_nan = w[mask_not_nan]

            unique_values = np.unique(X_not_nan)
            
            # --- Check Categorical ---
            is_cat = len(unique_values) < 15 and np.issubdtype(unique_values.dtype, np.integer)
            
            if is_cat:
                candidates = unique_values
                for thresh in candidates:
                     is_eq = (X_not_nan == thresh)
                     
                     w_eq, y_eq = w_not_nan[is_eq], y_not_nan[is_eq]
                     w_neq, y_neq = w_not_nan[~is_eq], y_not_nan[~is_eq]
                     
                     if len(y_eq) == 0 or len(y_neq) == 0: continue
                     
                     n_valid_w = np.sum(w_not_nan)
                     
                     # Cost Calculation
                     cost_left = self._cost(y_eq, w_eq)
                     cost_right = self._cost(y_neq, w_neq)
                     
                     curr_cost = (np.sum(w_eq)/n_valid_w) * cost_left + \
                                 (np.sum(w_neq)/n_valid_w) * cost_right
                     
                     if curr_cost < best_cost:
                        best_cost = curr_cost
                        best_feat = feat_idx
                        best_thresh = thresh
                        best_is_cat = True
                        best_nan_go_left = (np.sum(w_eq) >= np.sum(w_neq))

            else:
                # --- Continuous Optimization (Vectorized) ---
                sort_idx = np.argsort(X_not_nan)
                X_sorted = X_not_nan[sort_idx]
                w_sorted = w_not_nan[sort_idx]
                
                valid_split_mask = np.concatenate([X_sorted[:-1] != X_sorted[1:], [False]])
                if not np.any(valid_split_mask): continue
                
                thresholds = X_sorted[valid_split_mask]
                
                if self.regression:
                    # Optimized MSE Calculation
                    y_sorted = y_not_nan[sort_idx]
                    y_w = y_sorted * w_sorted
                    y2_w = (y_sorted ** 2) * w_sorted
                    
                    y_cumsum = np.cumsum(y_w)
                    y2_cumsum = np.cumsum(y2_w)
                    w_cumsum = np.cumsum(w_sorted)
                    
                    y_total, y2_total, w_total = y_cumsum[-1], y2_cumsum[-1], w_cumsum[-1]
                    
                    sum_l = y_cumsum[valid_split_mask]
                    sum2_l = y2_cumsum[valid_split_mask]
                    n_l = w_cumsum[valid_split_mask]
                    
                    sum_r = y_total - sum_l
                    sum2_r = y2_total - sum2_l
                    n_r = w_total - n_l
                    
                    sse_l = sum2_l - (sum_l**2)/(n_l + 1e-9)
                    sse_r = sum2_r - (sum_r**2)/(n_r + 1e-9)
                    cand_costs = (sse_l + sse_r) / (n_l + n_r)
                    
                else:
                    # Optimized Gini Calculation
                    y_sorted_enc = y_encoded[mask_not_nan][sort_idx]
                    y_onehot = np.eye(n_classes)[y_sorted_enc]
                    y_weighted_onehot = y_onehot * w_sorted[:, None]
                    
                    left_cnts = np.cumsum(y_weighted_onehot, axis=0) 
                    total_cnts = left_cnts[-1]
                    right_cnts = total_cnts - left_cnts
                    
                    n_left_w = np.cumsum(w_sorted)
                    n_right_w = n_left_w[-1] - n_left_w
                                        
                    # Apply Mask
                    left_cnts = left_cnts[valid_split_mask]
                    right_cnts = right_cnts[valid_split_mask]
                    n_left_w = n_left_w[valid_split_mask]
                    n_right_w = n_right_w[valid_split_mask]
                    # thresholds already filtered above
                    
                    valid_mask_2 = n_right_w > 0
                    if not np.any(valid_mask_2): continue
                    
                    # Refine Mask
                    left_cnts = left_cnts[valid_mask_2]
                    right_cnts = right_cnts[valid_mask_2]
                    n_left_w = n_left_w[valid_mask_2]
                    n_right_w = n_right_w[valid_mask_2]
                    thresholds = thresholds[valid_mask_2]
                    
                    n_samples_valid = n_left_w + n_right_w

                    # Calculate Weighted Gini
                    sum_sq_l = np.sum(left_cnts**2, axis=1)
                    sum_sq_r = np.sum(right_cnts**2, axis=1)

                    term_l = 1 - (sum_sq_l / (n_left_w**2 + 1e-9))
                    term_r = 1 - (sum_sq_r / (n_right_w**2 + 1e-9))
                    
                    cand_costs = (n_left_w/n_samples_valid * term_l) + (n_right_w/n_samples_valid * term_r)

                # Find best split for this feature
                best_idx = np.argmin(cand_costs)
                curr_best_cost = cand_costs[best_idx]
                
                if curr_best_cost < best_cost:
                    best_cost = curr_best_cost
                    best_feat = feat_idx
                    best_thresh = thresholds[best_idx]
                    best_is_cat = False
                    
                    if self.regression:
                        best_n_l = n_l[best_idx]
                        best_n_r = n_r[best_idx]
                    else:
                        best_n_l = n_left_w[best_idx]
                        best_n_r = n_right_w[best_idx]
                        
                    best_nan_go_left = (best_n_l >= best_n_r)

        if best_feat is None:
             return None, None, False, True

        return best_feat, best_thresh, best_is_cat, best_nan_go_left

    def _grow(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, depth: int = 0) -> Node:
        """Fungsi rekursif membangun tree."""
        n_samples, n_feats = X.shape
        if len(y) == 0: 
            return Node(value=0, proba=None) 
        
        n_labels = len(np.unique(y))
        curr_proba = self._get_proba(y, w)
        curr_impurity = self._cost(y, w)
        curr_samples = len(y)
        
        # Count values for vis
        if not self.regression:
            if np.issubdtype(y.dtype, np.integer):
                 unique_cls, counts = np.unique(y, return_counts=True)
                 # Map to global classes_ to ensure vector is consistent if needed, 
                 # or just store dict/list. Sklearn stores a list matching classes_.
                 val_cnts = []
                 for c in self.classes_:
                     mask = (y == c)
                     val_cnts.append(np.sum(w[mask]) if w is not None else np.sum(mask))
            else:
                 val_cnts = [np.sum(w[y==c]) for c in self.classes_]
        else:
            val_cnts = [np.sum(w)] # For regression, just sum weights

        # Stopping Criteria
        if ((self.max_depth is not None and depth >= self.max_depth) or 
            n_labels == 1 or 
            n_samples < self.min_samples):
            return Node(
                value=self._get_prediction(y, w), 
                proba=curr_proba,
                impurity=curr_impurity,
                samples=curr_samples,
                value_counts=val_cnts
            ) 

        # Find Split
        feat_idx, thresh, best_is_cat, nan_go_left = self._split(X, y, w)

        if feat_idx is None:
            return Node(
                value=self._get_prediction(y, w), 
                proba=curr_proba,
                impurity=curr_impurity,
                samples=curr_samples,
                value_counts=val_cnts
            )

        # Split Data
        X_col = X[:, feat_idx]
        is_nan = np.isnan(X_col)

        if best_is_cat: 
            base_left = (X_col == thresh)
        else: 
            base_left = (X_col <= thresh)

        if nan_go_left:
            left_mask = base_left | is_nan
        else:
            left_mask = base_left & (~is_nan)

        if np.sum(left_mask) == 0 or np.sum(~left_mask) == 0:
            return Node(value=self._get_prediction(y, w), proba=curr_proba)

        left_node = self._grow(X[left_mask], y[left_mask], w[left_mask], depth + 1)
        right_node = self._grow(X[~left_mask], y[~left_mask], w[~left_mask], depth + 1)

        return Node(
            feature=feat_idx, 
            threshold=thresh, 
            left=left_node, 
            right=right_node, 
            value=self._get_prediction(y, w), 
            is_cat=best_is_cat, 
            nan_go_left=nan_go_left, 
            proba=curr_proba,
            impurity=curr_impurity,
            samples=curr_samples,
            value_counts=val_cnts
        )
                    
    def _prune(self, node: Node, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Node:
        """Cost Complexity Pruning."""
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
                return Node(value=node.value, proba=node.proba)

        return node

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        y_np = y.values if isinstance(y, pd.Series) else y
        
        if not self.regression:
            self.classes_ = np.unique(y_np)
        
        # Calculate Sample Weights
        if self.class_weight == 'balanced':
            unique_classes, y_counts = np.unique(y_np, return_counts=True)
            n_samples = len(y_np)
            n_classes = len(unique_classes)
            class_weight_dict = {cls: n_samples / (n_classes * count) for cls, count in zip(unique_classes, y_counts)}
            self.sample_weight = np.array([class_weight_dict[y_i] for y_i in y_np])
        elif isinstance(self.class_weight, dict): 
            self.sample_weight = np.array([self.class_weight.get(y_i, 1) for y_i in y_np])
        else:
            self.sample_weight = np.ones(len(y_np))

        self.root = self._grow(X_np, y_np, self.sample_weight)

        if self.ccp_alpha > 0.0:
            self.root = self._prune(self.root, X_np, y_np, self.sample_weight)

    def _predict_row(self, row, node):
        """Prediksi nilai tunggal untuk satu baris."""
        if node.left is None: return node.value
        val = row[node.feature]

        is_val_nan = pd.isna(val) if isinstance (val, (float, np.floating)) else False

        if is_val_nan: 
            direction = node.left if node.nan_go_left else node.right
            return self._predict_row(row, direction)

        if node.is_cat: 
            if val == node.threshold:
                return self._predict_row(row, node.left)
            else:
                return self._predict_row(row, node.right)
        else:
            if val <= node.threshold:
                return self._predict_row(row, node.left)
            else:
                return self._predict_row(row, node.right)

    def predict(self, X):
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        return np.array([self._predict_row(row, self.root) for row in X_np])

    def _predict_proba_row(self, row, node):
        """Prediksi probabilitas (hanya untuk klasifikasi)."""
        if node.left is None: return node.proba
        
        val = row[node.feature]
        is_val_nan = pd.isna(val) if isinstance (val, (float, np.floating)) else False

        if is_val_nan:
            direction = node.left if node.nan_go_left else node.right
            return self._predict_proba_row(row, direction)
        
        if node.is_cat:
            if val == node.threshold:
                return self._predict_proba_row(row, node.left)
            else:
                return self._predict_proba_row(row, node.right)
        else:
            if val <= node.threshold:
                return self._predict_proba_row(row, node.left)
            else:
                return self._predict_proba_row(row, node.right)

    def predict_proba(self, X):
        """Mengembalikan estimasi probabilitas (hanya untuk klasifikasi)."""
        if self.regression:
            raise ValueError("predict_proba is not available for regression trees")
            
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        
        # Lakukan prediksi per baris
        proba_list = [self._predict_proba_row(row, self.root) for row in X_np]
        
        # Pastikan output konsisten dengan format Scikit-Learn (n_samples, n_classes)
        # Kita perlu memetakan dictionary {class: prob} ke array terurut
        n_samples = len(X_np)
        n_classes = len(self.classes_)
        proba_matrix = np.zeros((n_samples, n_classes))
        
        for i, p_dict in enumerate(proba_list):
            if p_dict is None: continue # Should not happen if logic is correct
            for class_idx, class_label in enumerate(self.classes_):
                proba_matrix[i, class_idx] = p_dict.get(class_label, 0.0)
                
        return proba_matrix