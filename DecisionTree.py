import numpy as np
from collections import Counter  # Fixed: collections -> collections


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):  # Fixed: removed duplicate value parameter
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # Fixed: none -> None

    def is_leaf_node(self):
        return self.value is not None


class DecisionTree:
    def __init__(self, min_samples_split=2, max_depth=None, n_features=None, random_state=None):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
        self.root = None
        self.random_state = random_state

    def fit(self, X, y):
        import numpy as np
        if not isinstance(X, np.ndarray):
            try:
                X = X.values
            except AttributeError:
                X = np.array(X)
        if not isinstance(y, np.ndarray):
            try:
                y = y.values
            except AttributeError:
                y = np.array(y)
        self.n_features = X.shape[1] if not self.n_features else min(self.n_features, X.shape[1])
        if self.random_state is not None:
            np.random.seed(self.random_state)
        self.root = self._grow_tree(X, y)
    
    def _grow_tree(self, X, y, depth=0):
        import numpy as np
        if not isinstance(X, np.ndarray):
            try:
                X = X.values
            except AttributeError:
                X = np.array(X)
        if not isinstance(y, np.ndarray):
            try:
                y = y.values
            except AttributeError:
                y = np.array(y)
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        # Stopping Criteria
        if (self.max_depth is not None and depth >= self.max_depth) or n_labels == 1 or n_samples < self.min_samples_split:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        feat_idxs = np.arange(n_features)

        # best split
        best_feature, best_thresh = self._best_split(X, y, feat_idxs)

        # child nodes
        left_idxs, right_idxs = self._split(X[:, best_feature], best_thresh)
        left_subtree = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right_subtree = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)
        return Node(feature=best_feature, threshold=best_thresh, left=left_subtree, right=right_subtree)

    def _best_split(self, X, y, feat_idxs):
        best_gain = -1
        split_idx, split_thresh = None, None

        for feat_idx in feat_idxs:
            # Pastikan X_column adalah numpy array
            if hasattr(X, 'iloc'):
                X_column = X.iloc[:, feat_idx].to_numpy()
            else:
                X_column = X[:, feat_idx]
            thresholds = np.unique(X_column)

            for threshold in thresholds:
                gain = self._gini_gain(y, X_column, threshold)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = threshold

        return split_idx, split_thresh

    def _gini_gain(self, y, X_column, split_thresh):
        # Gini Impurity dari parent node
        parent_gini = self._gini_impurity(y)

        # Bagi data dan hitung Gini Impurity dari child nodes
        left_idxs, right_idxs = self._split(X_column, split_thresh)
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0

        n = len(y)
        n_left, n_right = len(left_idxs), len(right_idxs)
        gini_left, gini_right = self._gini_impurity(y[left_idxs]), self._gini_impurity(y[right_idxs])
        
        # Rata-rata Gini Impurity dari child nodes (tertimbang)
        child_gini = (n_left / n) * gini_left + (n_right / n) * gini_right

        # Gini Gain adalah penurunan impurity
        gini_gain = parent_gini - child_gini
        return gini_gain

    def _split(self, X_column, split_thresh):
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()  # Fixed: idx -> idxs
        right_idxs = np.argwhere(X_column > split_thresh).flatten()   # Fixed: idx -> idxs
        return left_idxs, right_idxs  # Fixed: idx -> idxs

    def _entropy(self, y):
        class_counts = np.bincount(y)
        probabilities = class_counts / len(y)
        return -np.sum(probabilities[probabilities > 0] * np.log2(probabilities[probabilities > 0]))

    def _most_common_label(self, y):  # Fixed: most_common_label -> _most_common_label (added underscore for consistency)
        counter = Counter(y)
        most_common = counter.most_common(1)
        return most_common[0][0] if most_common else None

    def predict(self, X):
        import numpy as np
        if not isinstance(X, np.ndarray):
            try:
                X = X.values
            except AttributeError:
                X = np.array(X)
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value  # Fixed: removed () - value is attribute, not method
        
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)

    
    def _gini_impurity(self, y):
        # Menghitung proporsi setiap kelas
        class_counts = np.bincount(y)
        probabilities = class_counts / len(y)
        # Rumus Gini Impurity: 1 - sum(p^2)
        return 1.0 - np.sum(probabilities**2)