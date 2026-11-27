"""
src/models.py
ML models implemented cleanly in NumPy and SciPy (zero external LLM calls):
0. Baseline: Rule-Threshold + TF-IDF Heuristic Baseline
1. Multinomial Logistic Regression (L2-regularized Softmax + Ridge Regression) via L-BFGS-B
2. Multi-Layer Perceptron (MLP Neural Network) with ReLU, L2 regularization, and Adam optimizer
3. Gradient Boosted Decision Trees (GBDT) with CART regression trees & shrinkage
"""

import numpy as np
from scipy.optimize import minimize
from typing import Optional, Dict, List


CLASS_NAMES = ["Unsuitable", "Partially Suitable", "Suitable"]


# ---------------------------------------------------------------------------
# 0. Baseline Model (TF-IDF + Simple Rule Thresholds)
# ---------------------------------------------------------------------------
class BaselineHeuristicModel:
    """Simple baseline using unscaled mandatory_skill_recall & tfidf_cosine_sim."""

    def fit(self, X_raw: np.ndarray, y_cls: np.ndarray, y_score: np.ndarray):
        return self

    def predict_score(self, X_raw: np.ndarray) -> np.ndarray:
        # idx 0 = mandatory_skill_recall, idx 11 = tfidf_cosine_sim
        mand = X_raw[:, 0]
        sim = X_raw[:, 11]
        scores = np.clip((0.75 * mand + 0.25 * sim) * 100.0, 0.0, 100.0)
        return scores

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        scores = self.predict_score(X_raw)
        preds = np.zeros(len(scores), dtype=int)
        preds[scores >= 42.0] = 1
        preds[scores >= 68.0] = 2
        return preds


# ---------------------------------------------------------------------------
# 1. Multinomial Logistic Regression + Ridge Regression (L-BFGS-B)
# ---------------------------------------------------------------------------
class LinearSuitabilityModel:
    """
    L2-regularized Multinomial Logistic Regression (with balanced class weights)
    for 3-class classification + Ridge Regression for 0-100 matching score.
    """

    def __init__(self, reg_lambda: float = 1.0, ridge_alpha: float = 10.0):
        self.reg_lambda = reg_lambda
        self.ridge_alpha = ridge_alpha
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.w_reg: Optional[np.ndarray] = None
        self.b_reg: float = 0.0

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y_cls: np.ndarray, y_score: np.ndarray):
        n_samples, n_features = X.shape
        n_classes = 3

        # Inverse-frequency class weights to address imbalance
        counts = np.bincount(y_cls, minlength=n_classes).astype(np.float64)
        class_weights = n_samples / (n_classes * np.maximum(counts, 1.0))
        sample_weights = class_weights[y_cls]

        Y_onehot = np.eye(n_classes)[y_cls]

        def loss_and_grad(params: np.ndarray):
            W = params[: n_features * n_classes].reshape(n_features, n_classes)
            b = params[n_features * n_classes :]
            logits = X @ W + b
            probs = self._softmax(logits)
            eps = 1e-12
            ce = -np.sum(sample_weights[:, None] * Y_onehot * np.log(np.clip(probs, eps, 1.0))) / n_samples
            reg = 0.5 * self.reg_lambda * np.sum(W * W) / n_samples
            loss = ce + reg

            diff = sample_weights[:, None] * (probs - Y_onehot) / n_samples
            grad_W = X.T @ diff + (self.reg_lambda / n_samples) * W
            grad_b = np.sum(diff, axis=0)
            return loss, np.concatenate([grad_W.ravel(), grad_b])

        init_params = np.zeros(n_features * n_classes + n_classes, dtype=np.float64)
        res = minimize(loss_and_grad, init_params, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.W = res.x[: n_features * n_classes].reshape(n_features, n_classes)
        self.b = res.x[n_features * n_classes :]

        # Closed-form Ridge Regression for continuous score
        X_aug = np.hstack([X, np.ones((n_samples, 1))])
        reg_mat = self.ridge_alpha * np.eye(n_features + 1)
        reg_mat[-1, -1] = 0.0  # do not regularize bias
        theta = np.linalg.solve(X_aug.T @ X_aug + reg_mat, X_aug.T @ y_score)
        self.w_reg = theta[:-1]
        self.b_reg = float(theta[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax(X @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X @ self.w_reg + self.b_reg, 0.0, 100.0)


# ---------------------------------------------------------------------------
# 2. Multi-Layer Perceptron (Neural Network) with Adam + L2 + Early Stopping
# ---------------------------------------------------------------------------
class MLPSuitabilityModel:
    """
    2-hidden-layer Neural Network (ReLU) trained jointly with Adam optimizer,
    L2 weight decay, and validation-based early stopping.
    Outputs both 3-class softmax probabilities and a continuous 0-100 score.
    """

    def __init__(
        self,
        hidden1: int = 64,
        hidden2: int = 32,
        lr: float = 0.005,
        l2_reg: float = 1e-3,
        epochs: int = 250,
        batch_size: int = 64,
        seed: int = 42,
    ):
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.lr = lr
        self.l2_reg = l2_reg
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.params: Dict[str, np.ndarray] = {}
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits, axis=1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=1, keepdims=True)

    def _init_params(self, n_in: int):
        rng = np.random.RandomState(self.seed)
        self.params = {
            "W1": rng.randn(n_in, self.hidden1) * np.sqrt(2.0 / n_in),
            "b1": np.zeros(self.hidden1),
            "W2": rng.randn(self.hidden1, self.hidden2) * np.sqrt(2.0 / self.hidden1),
            "b2": np.zeros(self.hidden2),
            "Wc": rng.randn(self.hidden2, 3) * np.sqrt(2.0 / self.hidden2),
            "bc": np.zeros(3),
            "Wr": rng.randn(self.hidden2, 1) * np.sqrt(2.0 / self.hidden2),
            "br": np.zeros(1),
        }

    def _forward(self, X: np.ndarray):
        z1 = X @ self.params["W1"] + self.params["b1"]
        a1 = self._relu(z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = self._relu(z2)
        logits = a2 @ self.params["Wc"] + self.params["bc"]
        probs = self._softmax(logits)
        score_pred = (a2 @ self.params["Wr"] + self.params["br"]).ravel()
        cache = (X, z1, a1, z2, a2, probs, score_pred)
        return probs, score_pred, cache

    def fit(
        self,
        X: np.ndarray,
        y_cls: np.ndarray,
        y_score: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val_cls: Optional[np.ndarray] = None,
        y_val_score: Optional[np.ndarray] = None,
    ):
        n_samples, n_in = X.shape
        self._init_params(n_in)

        counts = np.bincount(y_cls, minlength=3).astype(np.float64)
        cw = n_samples / (3.0 * np.maximum(counts, 1.0))

        # Adam state
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        best_val_loss = float("inf")
        best_params = None
        patience = 25
        no_improve = 0
        rng = np.random.RandomState(self.seed)

        for epoch in range(self.epochs):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                Xb = X[idx]
                yb_cls = y_cls[idx]
                yb_scr = y_score[idx] / 100.0
                wb = cw[yb_cls]
                nb = len(idx)

                probs, scr_pred, (Xc, z1, a1, z2, a2, _, _) = self._forward(Xb)
                scr_pred_norm = scr_pred / 100.0

                Y_oh = np.eye(3)[yb_cls]
                d_logits = wb[:, None] * (probs - Y_oh) / nb
                d_scr = (2.0 * (scr_pred_norm - yb_scr) / nb)[:, None] * 0.5  # scaled MSE grad

                grads = {}
                grads["Wc"] = a2.T @ d_logits + self.l2_reg * self.params["Wc"]
                grads["bc"] = np.sum(d_logits, axis=0)
                grads["Wr"] = a2.T @ d_scr + self.l2_reg * self.params["Wr"]
                grads["br"] = np.sum(d_scr, axis=0)

                da2 = d_logits @ self.params["Wc"].T + d_scr @ self.params["Wr"].T
                dz2 = da2 * (z2 > 0)
                grads["W2"] = a1.T @ dz2 + self.l2_reg * self.params["W2"]
                grads["b2"] = np.sum(dz2, axis=0)

                da1 = dz2 @ self.params["W2"].T
                dz1 = da1 * (z1 > 0)
                grads["W1"] = Xc.T @ dz1 + self.l2_reg * self.params["W1"]
                grads["b1"] = np.sum(dz1, axis=0)

                step += 1
                for k in self.params:
                    m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                    v[k] = beta2 * v[k] + (1 - beta2) * (grads[k] ** 2)
                    m_hat = m[k] / (1 - beta1 ** step)
                    v_hat = v[k] / (1 - beta2 ** step)
                    self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

            # Track train & val loss
            p_tr, s_tr, _ = self._forward(X)
            tr_ce = -np.mean(np.log(np.clip(p_tr[np.arange(n_samples), y_cls], 1e-12, 1.0)))
            tr_mse = np.mean(((s_tr - y_score) / 100.0) ** 2)
            self.history["train_loss"].append(float(tr_ce + tr_mse))

            if X_val is not None:
                p_va, s_va, _ = self._forward(X_val)
                va_ce = -np.mean(np.log(np.clip(p_va[np.arange(len(X_val)), y_val_cls], 1e-12, 1.0)))
                va_mse = np.mean(((s_va - y_val_score) / 100.0) ** 2)
                va_loss = float(va_ce + va_mse)
                self.history["val_loss"].append(va_loss)
                if va_loss < best_val_loss - 1e-4:
                    best_val_loss = va_loss
                    best_params = {k: v.copy() for k, v in self.params.items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        if best_params is not None:
            self.params = best_params
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs, _, _ = self._forward(X)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        _, scr, _ = self._forward(X)
        return np.clip(scr, 0.0, 100.0)


# ---------------------------------------------------------------------------
# 3. Gradient Boosted Decision Trees (CART + Gradient Boosting)
# ---------------------------------------------------------------------------
class _DecisionTreeRegressor:
    """Fast vectorized CART regression tree for Gradient Boosting."""

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 10):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.tree = None

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int):
        n = len(y)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.var(y) < 1e-8:
            return float(np.mean(y))

        best_gain = 0.0
        best_feat = None
        best_thresh = None
        parent_var = np.var(y) * n

        n_feats = X.shape[1]
        for f in range(n_feats):
            vals = X[:, f]
            # Use quantile thresholds for speed & robustness
            qs = np.unique(np.percentile(vals, np.linspace(10, 90, 9)))
            for th in qs:
                left_mask = vals <= th
                nl = np.sum(left_mask)
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                yl = y[left_mask]
                yr = y[~left_mask]
                gain = parent_var - (np.var(yl) * nl + np.var(yr) * nr)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thresh = float(th)

        if best_feat is None:
            return float(np.mean(y))

        left_mask = X[:, best_feat] <= best_thresh
        return {
            "feat": best_feat,
            "thresh": best_thresh,
            "left": self._build(X[left_mask], y[left_mask], depth + 1),
            "right": self._build(X[~left_mask], y[~left_mask], depth + 1),
        }

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.tree = self._build(X, y, 0)
        return self

    def _predict_one(self, row: np.ndarray, node) -> float:
        while isinstance(node, dict):
            if row[node["feat"]] <= node["thresh"]:
                node = node["left"]
            else:
                node = node["right"]
        return node

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(row, self.tree) for row in X], dtype=np.float64)


class GBDTSuitabilityModel:
    """
    Gradient Boosted Decision Trees:
    - Multi-class log-loss gradient boosting (3-class OvR / softmax) for Suitability
    - MSE gradient boosting for 0-100 Matching Score
    Also computes tree-split feature importances.
    """

    def __init__(
        self,
        n_estimators: int = 80,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        subsample: float = 0.8,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.seed = seed
        self.cls_trees: List[List[_DecisionTreeRegressor]] = [[], [], []]
        self.reg_trees: List[_DecisionTreeRegressor] = []
        self.init_score: float = 50.0
        self.feature_importances_: Optional[np.ndarray] = None

    @staticmethod
    def _softmax(F: np.ndarray) -> np.ndarray:
        z = F - np.max(F, axis=1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=1, keepdims=True)

    def _accumulate_importances(self, node, imp: np.ndarray):
        if isinstance(node, dict):
            imp[node["feat"]] += 1.0
            self._accumulate_importances(node["left"], imp)
            self._accumulate_importances(node["right"], imp)

    def fit(self, X: np.ndarray, y_cls: np.ndarray, y_score: np.ndarray):
        rng = np.random.RandomState(self.seed)
        n_samples, n_features = X.shape
        sub_n = max(20, int(self.subsample * n_samples))

        # 1. Classification GBDT (3-class softmax)
        F_cls = np.zeros((n_samples, 3), dtype=np.float64)
        Y_oh = np.eye(3)[y_cls]
        self.cls_trees = [[], [], []]

        for _ in range(self.n_estimators):
            probs = self._softmax(F_cls)
            residuals = Y_oh - probs
            idx = rng.choice(n_samples, size=sub_n, replace=False)
            for c in range(3):
                tree = _DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=10)
                tree.fit(X[idx], residuals[idx, c])
                self.cls_trees[c].append(tree)
                F_cls[:, c] += self.learning_rate * tree.predict(X)

        # 2. Regression GBDT (0-100 score)
        self.init_score = float(np.mean(y_score))
        F_reg = np.full(n_samples, self.init_score, dtype=np.float64)
        self.reg_trees = []

        for _ in range(self.n_estimators):
            res = y_score - F_reg
            idx = rng.choice(n_samples, size=sub_n, replace=False)
            tree = _DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=10)
            tree.fit(X[idx], res[idx])
            self.reg_trees.append(tree)
            F_reg += self.learning_rate * tree.predict(X)

        # Compute normalized split-count feature importances
        imp = np.zeros(n_features, dtype=np.float64)
        for c in range(3):
            for t in self.cls_trees[c]:
                self._accumulate_importances(t.tree, imp)
        for t in self.reg_trees:
            self._accumulate_importances(t.tree, imp)
        if imp.sum() > 0:
            imp /= imp.sum()
        self.feature_importances_ = imp
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        F = np.zeros((len(X), 3), dtype=np.float64)
        for c in range(3):
            for t in self.cls_trees[c]:
                F[:, c] += self.learning_rate * t.predict(X)
        return self._softmax(F)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        F = np.full(len(X), self.init_score, dtype=np.float64)
        for t in self.reg_trees:
            F += self.learning_rate * t.predict(X)
        return np.clip(F, 0.0, 100.0)
