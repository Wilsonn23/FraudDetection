import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import animation as mpl_animation

class LogisticRegression:
    def __init__(
        self,
        learning_rate=0.01,
        iterations=100,
        batch_size=256,
        lambda_param=0.001,
        tol=1e-4,
        verbose=False,
        auto_run_animation=False,
        animation_kwargs=None,
    ):
        """
        Hyperparameters:
        - learning_rate: Ukuran langkah update bobot.
        - iterations: Jumlah epoch (satu kali putaran penuh dataset).
        - batch_size: Ukuran mini-batch (agar lebih cepat daripada full batch).
        - lambda_param: Kekuatan regularisasi L2 (Ridge).
        - tol: Toleransi untuk early stopping.
        - verbose: Apakah ingin mencetak log cost per epoch.
        """
        self.lr = learning_rate
        self.iterations = iterations
        self.batch_size = batch_size
        self.lambda_param = lambda_param
        self.tol = tol
        self.verbose = verbose
        self.weights = None
        self.bias = 0
        self.cost_history = []
        self.weight_history = []
        self.bias_history = []
        self.auto_run_animation = auto_run_animation
        self.animation_kwargs = animation_kwargs or {}
        self.last_animation_file = None

    def sigmoid(self, z):
        z = np.clip(z, -250, 250)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y, class_weights=None):
        m, n = X.shape
        self.weights = np.zeros(n)
        self.bias = 0
        self.cost_history = []
        self.weight_history = []
        self.bias_history = []
        
        # Menangani Class Imbalance
        if class_weights is None:
            sample_weights = np.ones(m)
        else:
            sample_weights = np.array([class_weights[t] for t in y])

        prev_cost = float('inf')

        for i in range(self.iterations): 
            
            indices = np.arange(m)
            np.random.shuffle(indices)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            sw_shuffled = sample_weights[indices]

            # Loop Mini-Batch
            for start_idx in range(0, m, self.batch_size):
                end_idx = min(start_idx + self.batch_size, m)
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                sw_batch = sw_shuffled[start_idx:end_idx]
                current_m = len(y_batch)

                # Forward pass
                z = np.dot(X_batch, self.weights) + self.bias
                h = self.sigmoid(z)

                # Hitung Error
                error = h - y_batch
                # Weighted error
                weighted_error = error * sw_batch

                dw = (1/current_m) * np.dot(X_batch.T, weighted_error) + (self.lambda_param / current_m) * self.weights
                db = (1/current_m) * np.sum(weighted_error)

                if np.isnan(dw).any():
                    if self.verbose: print("Warning: Gradient exploded (NaN). Stopping training.")
                    break
                
                # Update Parameter
                self.weights -= self.lr * dw
                self.bias -= self.lr * db

            # Hitung Cost per Epoch (Opsional, untuk monitoring)
            if self.verbose or self.tol > 0:
                z_full = np.dot(X, self.weights) + self.bias
                h_full = self.sigmoid(z_full)
                
                # Epsilon untuk mencegah log(0)
                epsilon = 1e-15
                h_clipped = np.clip(h_full, epsilon, 1 - epsilon)
                
                # Log Loss Function
                cost = - (1/m) * np.sum(sample_weights * (y * np.log(h_clipped) + (1 - y) * np.log(1 - h_clipped)))
                
                # Tambah Regularization Cost
                reg_cost = (self.lambda_param / (2 * m)) * np.sum(self.weights ** 2)
                total_cost = cost + reg_cost
                self.cost_history.append(total_cost)
                self.weight_history.append(self.weights.copy())
                self.bias_history.append(self.bias)

                if self.verbose and i % 10 == 0:
                    print(f"Epoch {i}: Cost {total_cost:.6f}")

                # Early Stopping Check
                if abs(prev_cost - total_cost) < self.tol:
                    if self.verbose:
                        print(f"Converged at epoch {i} with cost {total_cost:.6f}")
                    break
                prev_cost = total_cost

        self._run_animation()

    def predict_proba(self, X):
        z = np.dot(X, self.weights) + self.bias
        prob_1 = self.sigmoid(z)
        
        return np.vstack([1 - prob_1, prob_1]).T

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)

    def _run_animation(self):
        if not self.auto_run_animation:
            return

        required_keys = {'df_train', 'target'}
        if not required_keys.issubset(self.animation_kwargs):
            if self.verbose:
                missing = ', '.join(sorted(required_keys - set(self.animation_kwargs)))
            return

        anim_args = self.animation_kwargs.copy()
        df_train = anim_args.pop('df_train')
        target = anim_args.pop('target')
        if not self.weight_history or not self.bias_history or not self.cost_history:
            return

        weight_history = np.array(self.weight_history)
        bias_history = np.array(self.bias_history)
        cost_history = np.array(self.cost_history)

        self.last_animation_file = animation(
            df_train,
            target,
            history_weights=weight_history,
            history_biases=bias_history,
            history_costs=cost_history,
            **anim_args,
        )

    def animation(
        df_train,
        target,
        viz_columns=None,
        sample_cap=4000,         
        contour_sample_cap=1000,  
        logistic_kwargs=None,
        history_weights=None,
        history_biases=None,
        history_costs=None,
        history_weight_index=0,
        theta_label=None,
        output_filename='gradient_descent_animation.gif',
    ):

    mpl.rcParams['animation.embed_limit'] = 60

    if viz_columns is None:
        viz_columns = ['transaction_amount']

    available_cols = [col for col in viz_columns if col in df_train.columns]
    if not available_cols:
        raise ValueError('Tidak ada kolom yang valid untuk divisualisasikan')
    selected_cols = available_cols[:1]

    viz_df = df_train.dropna(subset=selected_cols + [target]).copy()
    
    if sample_cap is not None and len(viz_df) > sample_cap:
        viz_df_sampled = viz_df.sample(sample_cap, random_state=42)
    else:
        viz_df_sampled = viz_df

    X_viz = viz_df_sampled[selected_cols].values
    y_viz = viz_df_sampled[target].values

    X_mean = X_viz.mean(axis=0)
    X_std = X_viz.std(axis=0) + 1e-6
    X_viz_std = (X_viz - X_mean) / X_std
    
    if len(X_viz_std) > contour_sample_cap:
        indices = np.random.choice(len(X_viz_std), contour_sample_cap, replace=False)
        X_contour = X_viz_std[indices]
        y_contour = y_viz[indices]
    else:
        X_contour = X_viz_std
        y_contour = y_viz

    use_history = all(arr is not None for arr in (history_weights, history_biases, history_costs))

    if use_history:
        weight_history = np.array(history_weights)
        if weight_history.ndim == 1:
            weight_history = weight_history[:, None]
        bias_history = np.array(history_biases)
        cost_history = np.array(history_costs)
        
        num_frames = min(len(bias_history), len(cost_history), weight_history.shape[0])
        if num_frames == 0: raise RuntimeError('History kosong')
        
        theta_series = weight_history[:num_frames, history_weight_index]
        bias_history = bias_history[:num_frames]
        cost_history = cost_history[:num_frames]
    else:
        params = {
            'learning_rate': 0.1, 'iterations': 150, 'batch_size': len(X_viz_std),
            'lambda_param': 0.0, 'tol': 1e-12, 'verbose': False, 'auto_run_animation': False
        }
        if logistic_kwargs: params.update(logistic_kwargs)
        
        viz_model = LogisticRegression(**params)
        viz_model.fit(X_viz_std, y_viz)

        weight_history = np.array(viz_model.weight_history)
        bias_history = np.array(viz_model.bias_history)
        cost_history = np.array(viz_model.cost_history)
        theta_series = weight_history[:, 0]
        num_frames = len(weight_history)

    if theta_label is None:
        theta_label = f"theta_1"

    margin_theta1 = max(0.5, 0.3 * (theta_series.ptp() + 1e-6))
    margin_bias = max(0.5, 0.3 * (bias_history.ptp() + 1e-6))
    
    grid_res = 100 
    theta1_space = np.linspace(theta_series.min() - margin_theta1, theta_series.max() + margin_theta1, grid_res)
    bias_space = np.linspace(bias_history.min() - margin_bias, bias_history.max() + margin_bias, grid_res)
    BIAS, THETA1 = np.meshgrid(bias_space, theta1_space)

    feature_vals = X_contour[:, 0][:, None, None]

    def sigmoid_local(z):
        z = np.clip(z, -250, 250)
        return 1 / (1 + np.exp(-z))

    logits = feature_vals * THETA1[None, :, :] + BIAS[None, :, :]
    probs = sigmoid_local(logits)
    eps = 1e-12
    
    loss_vals = -(y_contour[:, None, None] * np.log(probs + eps) + (1 - y_contour)[:, None, None] * np.log(1 - probs + eps))
    Z = loss_vals.mean(axis=0)

    fig, ax = plt.subplots(figsize=(8, 6))
    contours = ax.contourf(BIAS, THETA1, Z, levels=40, cmap='RdYlGn_r', alpha=0.85)
    
    ax.set_xlabel('theta_0 (Bias)')
    ax.set_ylabel(f'{theta_label} (Weight)')
    ax.set_title('Gradient Descent Optimization Path')
    
    path_line, = ax.plot([], [], color='cyan', lw=2)
    current_point, = ax.plot([], [], 'ro', markersize=6)
    
    text_box = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='white', fontsize=10,
                       ha='left', va='top', bbox=dict(boxstyle='round', facecolor='black', alpha=0.35))

    plt.colorbar(contours, ax=ax, label='Log-Loss')

    def init():
        path_line.set_data([], [])
        current_point.set_data([], [])
        text_box.set_text('')
        return path_line, current_point, text_box

    def update(frame):
        path_line.set_data(bias_history[: frame + 1], theta_series[: frame + 1])
        current_point.set_data([bias_history[frame]], [theta_series[frame]])
        text_box.set_text(
            f"Epoch: {frame + 1}/{num_frames}\n"
            f"Log-loss: {cost_history[frame]:.4f}\n"
            f"Bias: {bias_history[frame]:.4f}\n"
            f"Weight: {theta_series[frame]:.4f}"
        )
        return path_line, current_point, text_box

    anim = mpl_animation.FuncAnimation(fig, update, init_func=init, frames=num_frames, interval=100, blit=True)
    
    # Save as GIF using PillowWriter
    try:
        writer = mpl_animation.PillowWriter(fps=10, bitrate=1800)
        anim.save(output_filename, writer=writer)
        plt.close(fig)
        print(f"✓ Animation saved as '{output_filename}'")
        return output_filename
    except Exception as e:
        plt.close(fig)
        print(f"⚠ Failed to save GIF: {e}")
        return None
