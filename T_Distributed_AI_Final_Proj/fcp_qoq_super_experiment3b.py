import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

####### Removed
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = "fcp_qoq_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42
NUM_TRIALS = 5

#####ALTERED
NUM_CLIENTS = 10
DIRICHLET_ALPHA = 0.30

# extra experiments for V3
DIRICHLET_ALPHA_LIST = [0.10, 0.30, 1.00]
CLIENT_COUNT_LIST = [5, 10, 20]

ALPHAS = [0.05, 0.10, 0.15, 0.20]
QUANTILE_COUNTS = [3, 5, 7, 11, 21, 31]

DEFAULT_NUM_QUANTILES = 11
DEFAULT_ALPHA_FOR_ROBUSTNESS = 0.10

np.random.seed(RANDOM_SEED)


# ============================================================
# DATASET
# ============================================================

#######Removed
def load_dataset():
    """
    Loads MNIST dataset and flattens images for LogisticRegression.
    This gives a more realistic large-scale benchmark dataset.
    """
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)

    # Flatten 28x28 → 784
    X = X.reshape(len(X), -1)

    # Normalize to [0,1]
    X = X.astype(np.float32) / 255.0

    return X, y

# ============================================================
# FEDERATED NON-IID SPLITTING
# ============================================================

def dirichlet_client_split(X, y, num_clients, dirichlet_alpha, seed):
    """
    Creates a non-IID client split using label-skew Dirichlet allocation.
    Lower alpha = more non-IID.
    """
    rng = np.random.default_rng(seed)

    client_indices = [[] for _ in range(num_clients)]
    labels = np.unique(y)

    for label in labels:
        label_indices = np.where(y == label)[0]
        rng.shuffle(label_indices)

        proportions = rng.dirichlet([dirichlet_alpha] * num_clients)
        split_points = (np.cumsum(proportions) * len(label_indices)).astype(int)[:-1]

        label_splits = np.split(label_indices, split_points)

        for client_id, split in enumerate(label_splits):
            client_indices[client_id].extend(split.tolist())

    clients = []

    for idxs in client_indices:
        if len(idxs) == 0:
            clients.append((np.empty((0, X.shape[1])), np.array([])))
        else:
            idxs = np.array(idxs)
            clients.append((X[idxs], y[idxs]))

    return clients


# ============================================================
# CONFORMAL SCORE FUNCTIONS
# ============================================================

def compute_scores(model, X, y):
    """
    Standard classification conformal score:
    score = 1 - probability assigned to the true label
    """
    probs = model.predict_proba(X)
    true_label_probs = probs[np.arange(len(y)), y]
    scores = 1.0 - true_label_probs
    return scores


def prediction_set_metrics(model, X_test, y_test, threshold):
    """
    Builds conformal prediction sets using:
    include class k if 1 - p(k) <= threshold
    """
    probs = model.predict_proba(X_test)

    covered = []
    set_sizes = []

    for i in range(len(y_test)):
        prediction_set = np.where(1.0 - probs[i] <= threshold)[0]
        set_sizes.append(len(prediction_set))
        covered.append(y_test[i] in prediction_set)

    return float(np.mean(covered)), float(np.mean(set_sizes))


# ============================================================
# BASELINE AND PROPOSED METHODS
# ============================================================

def centralized_oracle_threshold(model, X_cal, y_cal, alpha):
    """
    Oracle baseline.
    Server has access to all calibration scores directly.
    This is not communication-efficient, but gives the best reference.
    """
    scores = compute_scores(model, X_cal, y_cal)
    return float(np.quantile(scores, 1.0 - alpha))


def naive_one_shot_threshold(model, clients, alpha):
    """
    Naive one-shot baseline.
    Each client sends only its local target quantile.
    Server computes a weighted average.
    """
    local_quantiles = []
    weights = []

    for Xc, yc in clients:
        if len(yc) == 0:
            continue

        scores = compute_scores(model, Xc, yc)
        q = np.quantile(scores, 1.0 - alpha)

        local_quantiles.append(q)
        weights.append(len(yc))

    return float(np.average(local_quantiles, weights=weights))


def uniform_qoq_threshold(model, clients, alpha, num_quantiles):
    """
    Standard Quantile-of-Quantiles method.
    Each client sends a uniform grid of local quantiles.
    Server combines local inverse CDF approximations.
    """
    quantile_levels = np.linspace(0.0, 1.0, num_quantiles)

    local_quantile_grids = []
    weights = []

    for Xc, yc in clients:
        if len(yc) == 0:
            continue

        scores = compute_scores(model, Xc, yc)
        q_grid = np.quantile(scores, quantile_levels)

        local_quantile_grids.append(q_grid)
        weights.append(len(yc))

    local_quantile_grids = np.array(local_quantile_grids)
    weights = np.array(weights)

    averaged_inverse_cdf = np.average(local_quantile_grids, axis=0, weights=weights)

    target_level = 1.0 - alpha
    return float(np.interp(target_level, quantile_levels, averaged_inverse_cdf))

#####Replaced
def adaptive_quantile_levels(alpha, num_quantiles):
    target = 1.0 - alpha

    if num_quantiles <= 3:
        return np.linspace(0.0, 1.0, num_quantiles)

    # DO NOT include target directly (critical fix)
    levels = {0.0, 1.0}

    local_count = max(3, int(num_quantiles * 0.75))
    global_count = max(2, num_quantiles - local_count)

    window = max(0.05, min(0.20, alpha * 2.0))

    local_levels = np.linspace(
        max(0.0, target - window),
        min(1.0, target + window),
        local_count
    )

    # Remove exact target
    local_levels = [x for x in local_levels if abs(x - target) > 1e-6]

    global_levels = np.linspace(0.0, 1.0, global_count)

    for v in local_levels:
        levels.add(float(v))

    for v in global_levels:
        levels.add(float(v))

    levels = sorted(levels)

    if len(levels) > num_quantiles:
        levels = sorted(levels, key=lambda x: abs(x - target))[:num_quantiles]
        levels = sorted(levels)

    elif len(levels) < num_quantiles:
        extra = np.linspace(0.0, 1.0, num_quantiles * 10)
        for x in extra:
            if len(levels) >= num_quantiles:
                break
            if x not in levels:
                levels.append(float(x))
        levels = sorted(levels[:num_quantiles])

    return np.array(levels)

    # Put most points near the target quantile.
    local_count = max(3, int(num_quantiles * 0.75))
    global_count = max(2, num_quantiles - local_count)

    # Narrower window makes the method more focused near the threshold.
    window = max(0.05, min(0.20, alpha * 2.0))

    local_levels = np.linspace(
        max(0.0, target - window),
        min(1.0, target + window),
        local_count
    )

    # Keep a few global points so the whole distribution is still represented.
    global_levels = np.linspace(0.0, 1.0, global_count)

    for value in local_levels:
        levels.add(float(value))

    for value in global_levels:
        levels.add(float(value))

    levels = sorted(levels)

    # If duplicate points caused fewer than needed, fill remaining points
    # closest to the target region.
    if len(levels) < num_quantiles:
        dense_candidates = np.linspace(0.0, 1.0, num_quantiles * 20)
        dense_candidates = sorted(
            dense_candidates,
            key=lambda x: abs(x - target)
        )

        for candidate in dense_candidates:
            if len(levels) >= num_quantiles:
                break
            if float(candidate) not in levels:
                levels.append(float(candidate))
                levels = sorted(levels)

    # If we have too many, keep the endpoints plus the points closest to target.
    if len(levels) > num_quantiles:
        protected = {0.0, 1.0, target}
        middle = [x for x in levels if x not in protected]
        middle = sorted(middle, key=lambda x: abs(x - target))

        needed_middle = num_quantiles - len(protected)
        levels = sorted(list(protected) + middle[:needed_middle])

    return np.array(levels)


def adaptive_qoq_threshold(model, clients, alpha, num_quantiles):
    """
    Proposed improved method.
    Same communication budget as uniform QoQ, but places more resolution
    near the target threshold.
    """
    quantile_levels = adaptive_quantile_levels(alpha, num_quantiles)

    local_quantile_grids = []
    weights = []

    for Xc, yc in clients:
        if len(yc) == 0:
            continue

        scores = compute_scores(model, Xc, yc)
        q_grid = np.quantile(scores, quantile_levels)

        local_quantile_grids.append(q_grid)
        weights.append(len(yc))

    local_quantile_grids = np.array(local_quantile_grids)
    weights = np.array(weights)

    averaged_inverse_cdf = np.average(local_quantile_grids, axis=0, weights=weights)

    target_level = 1.0 - alpha
    return float(np.interp(target_level, quantile_levels, averaged_inverse_cdf))


# ============================================================
# COMMUNICATION COST
# ============================================================

def communication_cost(method_name, num_clients, num_quantiles):
    """
    Counts transmitted scalar values.
    This is a simple communication proxy.

    Centralized: every calibration score is transmitted.
    Naive: each client sends one quantile + one sample size.
    QoQ methods: each client sends k quantiles + one sample size.
    """
    if method_name == "Naive One-shot":
        return num_clients * 2

    if method_name in ["Uniform QoQ", "Adaptive QoQ"]:
        return num_clients * (num_quantiles + 1)

    return None


# ============================================================
# SINGLE TRIAL
# ============================================================

def run_trial(seed):
    X, y = load_dataset()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=seed
    )

    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed + 1
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000)
    )

    model.fit(X_train, y_train)

    clients = dirichlet_client_split(
        X_cal,
        y_cal,
        num_clients=NUM_CLIENTS,
        dirichlet_alpha=DIRICHLET_ALPHA,
        seed=seed + 2
    )

    trial_results = []

    for alpha in ALPHAS:
        centralized_q = centralized_oracle_threshold(model, X_cal, y_cal, alpha)

        methods = {
            "Centralized Oracle": centralized_q,
            "Naive One-shot": naive_one_shot_threshold(model, clients, alpha),
            "Uniform QoQ": uniform_qoq_threshold(
                model,
                clients,
                alpha,
                DEFAULT_NUM_QUANTILES
            ),
            "Adaptive QoQ": adaptive_qoq_threshold(
                model,
                clients,
                alpha,
                DEFAULT_NUM_QUANTILES
            ),
        }

        for method_name, threshold in methods.items():
            coverage, avg_set_size = prediction_set_metrics(
                model,
                X_test,
                y_test,
                threshold
            )

            quantile_error = abs(threshold - centralized_q)

            if method_name == "Centralized Oracle":
                comm_cost = len(y_cal)
                rounds = 1
            elif method_name == "Naive One-shot":
                comm_cost = communication_cost(method_name, NUM_CLIENTS, DEFAULT_NUM_QUANTILES)
                rounds = 1
            else:
                comm_cost = communication_cost(method_name, NUM_CLIENTS, DEFAULT_NUM_QUANTILES)
                rounds = 1

            trial_results.append({
                "trial": seed,
                "alpha": alpha,
                "method": method_name,
                "threshold": threshold,
                "coverage": coverage,
                "avg_set_size": avg_set_size,
                "quantile_error": quantile_error,
                "communication_scalars": comm_cost,
                "rounds": rounds,
                "num_clients": NUM_CLIENTS,
                "num_quantiles": DEFAULT_NUM_QUANTILES,
                "dirichlet_alpha": DIRICHLET_ALPHA
            })

    return trial_results


# ============================================================
# QUANTILE COUNT ABLATION
# ============================================================
#Keep
def run_quantile_count_ablation(seed):
    X, y = load_dataset()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=seed
    )

    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed + 1
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000)
    )

    model.fit(X_train, y_train)

    clients = dirichlet_client_split(
        X_cal,
        y_cal,
        num_clients=NUM_CLIENTS,
        dirichlet_alpha=DIRICHLET_ALPHA,
        seed=seed + 2
    )

    rows = []

    for num_q in QUANTILE_COUNTS:
        for alpha in ALPHAS:
            centralized_q = centralized_oracle_threshold(model, X_cal, y_cal, alpha)

            uniform_q = uniform_qoq_threshold(model, clients, alpha, num_q)
            adaptive_q = adaptive_qoq_threshold(model, clients, alpha, num_q)

            rows.append({
                "trial": seed,
                "alpha": alpha,
                "num_quantiles": num_q,
                "method": "Uniform QoQ",
                "quantile_error": abs(uniform_q - centralized_q),
                "communication_scalars": NUM_CLIENTS * (num_q + 1)
            })

            rows.append({
                "trial": seed,
                "alpha": alpha,
                "num_quantiles": num_q,
                "method": "Adaptive QoQ",
                "quantile_error": abs(adaptive_q - centralized_q),
                "communication_scalars": NUM_CLIENTS * (num_q + 1)
            })

    return rows
#New Addition v 3
def run_non_iid_robustness_experiment(seed):
    """
    V3 experiment:
    Tests how the methods behave as client data becomes more or less non-IID.

    Lower Dirichlet alpha = stronger label skew / more non-IID.
    Higher Dirichlet alpha = closer to IID.
    """
    X, y = load_dataset()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=seed
    )

    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed + 1
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000)
    )

    model.fit(X_train, y_train)

    rows = []

    for dir_alpha in DIRICHLET_ALPHA_LIST:
        clients = dirichlet_client_split(
            X_cal,
            y_cal,
            num_clients=NUM_CLIENTS,
            dirichlet_alpha=dir_alpha,
            seed=seed + int(dir_alpha * 1000)
        )

        alpha = DEFAULT_ALPHA_FOR_ROBUSTNESS
        centralized_q = centralized_oracle_threshold(model, X_cal, y_cal, alpha)

        methods = {
            "Naive One-shot": naive_one_shot_threshold(model, clients, alpha),
            "Uniform QoQ": uniform_qoq_threshold(
                model,
                clients,
                alpha,
                DEFAULT_NUM_QUANTILES
            ),
            "Adaptive QoQ": adaptive_qoq_threshold(
                model,
                clients,
                alpha,
                DEFAULT_NUM_QUANTILES
            ),
        }

        for method_name, threshold in methods.items():
            coverage, avg_set_size = prediction_set_metrics(
                model,
                X_test,
                y_test,
                threshold
            )

            rows.append({
                "trial": seed,
                "dirichlet_alpha": dir_alpha,
                "method": method_name,
                "alpha": alpha,
                "coverage": coverage,
                "avg_set_size": avg_set_size,
                "quantile_error": abs(threshold - centralized_q),
                "num_clients": NUM_CLIENTS,
                "num_quantiles": DEFAULT_NUM_QUANTILES,
                "communication_scalars": NUM_CLIENTS * (DEFAULT_NUM_QUANTILES + 1)
            })

    return rows
def run_client_scalability_experiment(seed):
    """
    V3 experiment:
    Tests how the method behaves as the number of clients increases.
    """
    X, y = load_dataset()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=seed
    )

    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed + 1
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000)
    )

    model.fit(X_train, y_train)

    rows = []

    alpha = DEFAULT_ALPHA_FOR_ROBUSTNESS
    centralized_q = centralized_oracle_threshold(model, X_cal, y_cal, alpha)

    for client_count in CLIENT_COUNT_LIST:
        clients = dirichlet_client_split(
            X_cal,
            y_cal,
            num_clients=client_count,
            dirichlet_alpha=DIRICHLET_ALPHA,
            seed=seed + client_count
        )

        methods = {
            "Naive One-shot": naive_one_shot_threshold(model, clients, alpha),
            "Uniform QoQ": uniform_qoq_threshold(
                model,
                clients,
                alpha,
                DEFAULT_NUM_QUANTILES
            ),
            "Adaptive QoQ": adaptive_qoq_threshold(
                model,
                clients,
                alpha,
                DEFAULT_NUM_QUANTILES
            ),
        }

        for method_name, threshold in methods.items():
            coverage, avg_set_size = prediction_set_metrics(
                model,
                X_test,
                y_test,
                threshold
            )

            if method_name == "Naive One-shot":
                comm = client_count * 2
            else:
                comm = client_count * (DEFAULT_NUM_QUANTILES + 1)

            rows.append({
                "trial": seed,
                "num_clients": client_count,
                "method": method_name,
                "alpha": alpha,
                "coverage": coverage,
                "avg_set_size": avg_set_size,
                "quantile_error": abs(threshold - centralized_q),
                "num_quantiles": DEFAULT_NUM_QUANTILES,
                "communication_scalars": comm
            })

    return rows
# ============================================================
# PLOTTING
# ============================================================

def plot_metric_by_alpha(df, metric, ylabel, title, filename):
    grouped = (
        df.groupby(["alpha", "method"])[metric]
        .mean()
        .reset_index()
    )

    method_order = [
        "Centralized Oracle",
        "Naive One-shot",
        "Uniform QoQ",
        "Adaptive QoQ"
    ]

    plt.figure(figsize=(8, 5))

    for method in method_order:
        method_df = grouped[grouped["method"] == method]

        if len(method_df) == 0:
            continue

        plt.plot(
            method_df["alpha"],
            method_df[metric],
            marker="o",
            label=method,
            linewidth=2
        )

    plt.xlabel("Alpha")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()

def plot_quantile_error_ablation(ablation_df):
    grouped = (
        ablation_df.groupby(["num_quantiles", "method"])["quantile_error"]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(8, 5))

    for method in grouped["method"].unique():
        method_df = grouped[grouped["method"] == method]
        plt.plot(
            method_df["num_quantiles"],
            method_df["quantile_error"],
            marker="o",
            label=method
        )

    plt.xlabel("Number of Quantiles Sent per Client")
    plt.ylabel("Mean Quantile Estimation Error")
    plt.title("Quantile Error vs Communication Resolution")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "quantile_error_vs_num_quantiles.png"), dpi=300)
    plt.close()


def plot_communication_cost(df):
    one_alpha = df[df["alpha"] == 0.10]

    grouped = (
        one_alpha.groupby("method")["communication_scalars"]
        .mean()
        .reset_index()
    )

    # Normal plot (current)
    plt.figure(figsize=(8, 5))
    plt.bar(grouped["method"], grouped["communication_scalars"])
    plt.ylabel("Transmitted Scalars")
    plt.title("Communication Cost by Method")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "communication_cost_by_method.png"), dpi=300)
    plt.close()

    # LOG SCALE VERSION (important)
    plt.figure(figsize=(8, 5))
    plt.bar(grouped["method"], grouped["communication_scalars"])
    plt.yscale("log")
    plt.ylabel("Log(Transmitted Scalars)")
    plt.title("Communication Cost (Log Scale)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "communication_cost_log.png"), dpi=300)
    plt.close()

    # WITHOUT CENTRALIZED (important)
    filtered = grouped[grouped["method"] != "Centralized Oracle"]

    plt.figure(figsize=(8, 5))
    plt.bar(filtered["method"], filtered["communication_scalars"])
    plt.ylabel("Transmitted Scalars")
    plt.title("Communication Cost (Without Centralized)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "communication_cost_no_centralized.png"), dpi=300)
    plt.close()

def plot_communication_vs_accuracy(ablation_df):
    """
    Plots communication (x-axis) vs quantile error (y-axis)
    This directly shows the efficiency tradeoff.
    """

    grouped = (
        ablation_df.groupby(["communication_scalars", "method"])["quantile_error"]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(8, 5))

    for method in grouped["method"].unique():
        method_df = grouped[grouped["method"] == method]
        plt.plot(
            method_df["communication_scalars"],
            method_df["quantile_error"],
            marker="o",
            label=method
        )

    plt.xlabel("Communication (Number of Scalars Sent)")
    plt.ylabel("Quantile Estimation Error")
    plt.title("Communication vs Accuracy Tradeoff")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "communication_vs_accuracy.png"),
        dpi=300
    )
    plt.close()

def plot_non_iid_robustness(non_iid_df):
    """
    Plots method performance as non-IID severity changes.
    Lower Dirichlet alpha means more skewed client data.
    """
    grouped = (
        non_iid_df.groupby(["dirichlet_alpha", "method"])["quantile_error"]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(8, 5))

    for method in grouped["method"].unique():
        method_df = grouped[grouped["method"] == method]
        plt.plot(
            method_df["dirichlet_alpha"],
            method_df["quantile_error"],
            marker="o",
            label=method
        )

    plt.xlabel("Dirichlet Alpha (Lower = More Non-IID)")
    plt.ylabel("Mean Quantile Estimation Error")
    plt.title("Robustness Under Non-IID Client Data")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "non_iid_robustness.png"), dpi=300)
    plt.close()


def plot_client_scalability(client_df):
    """
    Plots method performance as the number of clients increases.
    """
    grouped = (
        client_df.groupby(["num_clients", "method"])["quantile_error"]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(8, 5))

    for method in grouped["method"].unique():
        method_df = grouped[grouped["method"] == method]
        plt.plot(
            method_df["num_clients"],
            method_df["quantile_error"],
            marker="o",
            label=method
        )

    plt.xlabel("Number of Clients")
    plt.ylabel("Mean Quantile Estimation Error")
    plt.title("Client Scalability Experiment")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "client_scalability.png"), dpi=300)
    plt.close()

# ============================================================
# MAIN
# ============================================================

def main():
    print("Running Federated Conformal Prediction QoQ experiment...")
    print(f"Saving results to: {os.path.abspath(OUTPUT_DIR)}")

    all_results = []
    all_ablation_results = []
    all_non_iid_results = []
    all_client_scalability_results = []

    for trial in range(NUM_TRIALS):
        seed = RANDOM_SEED + trial * 10
        print(f"Running trial {trial + 1}/{NUM_TRIALS}...")

        all_results.extend(run_trial(seed))
        all_ablation_results.extend(run_quantile_count_ablation(seed))
        all_non_iid_results.extend(run_non_iid_robustness_experiment(seed))
        all_client_scalability_results.extend(run_client_scalability_experiment(seed))

    results_df = pd.DataFrame(all_results)
    ablation_df = pd.DataFrame(all_ablation_results)
    non_iid_df = pd.DataFrame(all_non_iid_results)
    client_scalability_df = pd.DataFrame(all_client_scalability_results)

    results_path = os.path.join(OUTPUT_DIR, "main_results.csv")
    ablation_path = os.path.join(OUTPUT_DIR, "quantile_ablation_results.csv")
    non_iid_path = os.path.join(OUTPUT_DIR, "non_iid_robustness_results.csv")
    client_scalability_path = os.path.join(OUTPUT_DIR, "client_scalability_results.csv")

    results_df.to_csv(results_path, index=False)
    ablation_df.to_csv(ablation_path, index=False)
    non_iid_df.to_csv(non_iid_path, index=False)
    client_scalability_df.to_csv(client_scalability_path, index=False)

    plot_metric_by_alpha(
        results_df,
        metric="coverage",
        ylabel="Empirical Coverage",
        title="Coverage vs Alpha",
        filename="coverage_vs_alpha.png"
    )

    plot_metric_by_alpha(
        results_df,
        metric="avg_set_size",
        ylabel="Average Prediction Set Size",
        title="Prediction Set Size vs Alpha",
        filename="prediction_set_size_vs_alpha.png"
    )

    plot_metric_by_alpha(
        results_df,
        metric="quantile_error",
        ylabel="Quantile Error",
        title="Quantile Estimation Error vs Alpha",
        filename="quantile_error_vs_alpha.png"
    )

    plot_quantile_error_ablation(ablation_df)

    plot_communication_cost(results_df)

    plot_communication_vs_accuracy(ablation_df)

    plot_non_iid_robustness(non_iid_df)

    plot_client_scalability(client_scalability_df)
    summary = (
        results_df
        .groupby(["method", "alpha"])
        [["coverage", "avg_set_size", "quantile_error", "communication_scalars"]]
        .mean()
        .reset_index()
    )

    summary_path = os.path.join(OUTPUT_DIR, "summary_results.csv")
    summary.to_csv(summary_path, index=False)

    print("\nDone.")
    print("Generated files:")
    print(f"- {results_path}")
    print(f"- {ablation_path}")
    print(f"- {summary_path}")
    print(f"- {os.path.join(OUTPUT_DIR, 'coverage_vs_alpha.png')}")
    print(f"- {os.path.join(OUTPUT_DIR, 'prediction_set_size_vs_alpha.png')}")
    print(f"- {os.path.join(OUTPUT_DIR, 'quantile_error_vs_alpha.png')}")
    print(f"- {os.path.join(OUTPUT_DIR, 'quantile_error_vs_num_quantiles.png')}")
    print(f"- {os.path.join(OUTPUT_DIR, 'communication_cost_by_method.png')}")
#Added v3
    print(f"- {non_iid_path}")
    print(f"- {client_scalability_path}")
    print(f"- {os.path.join(OUTPUT_DIR, 'non_iid_robustness.png')}")
    print(f"- {os.path.join(OUTPUT_DIR, 'client_scalability.png')}")
if __name__ == "__main__":
    main()