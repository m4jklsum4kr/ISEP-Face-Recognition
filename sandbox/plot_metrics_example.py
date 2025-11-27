import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SANDBOX_DIR = PROJECT_ROOT / "sandbox"
OUTPUT_DIR = PROJECT_ROOT / "sandbox_output"


def read_metrics_csv(path: Path):
    """Read metrics.csv and aggregate multiple runs per epsilon.

    Returns epsilons and metrics averaged per epsilon, sorted by epsilon.
    """

    if not path.exists():
        print(f"[WARN] Metrics file not found: {path}")
        return [], [], [], []

    by_eps: dict[float, list[tuple[int, float, float]]] = {}

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            eps = float(row["epsilon"])
            n_comp = int(row["n_components"]) if row.get("n_components") else 0
            ce_raw = row.get("cumulative_explained_variance", "")
            recon_raw = row.get("reconstruction_mse_mean", "")

            try:
                ce = float(ce_raw) if ce_raw != "" else float("nan")
            except ValueError:
                ce = float("nan")

            try:
                recon = float(recon_raw) if recon_raw != "" else float("nan")
            except ValueError:
                recon = float("nan")

            by_eps.setdefault(eps, []).append((n_comp, ce, recon))

    # Aggregate per epsilon (mean over runs) and sort
    epsilons_sorted = sorted(by_eps.keys())
    agg_n_components = []
    agg_cum_explained = []
    agg_recon_mse_mean = []

    for eps in epsilons_sorted:
        entries = by_eps[eps]
        n_list = [e[0] for e in entries if e[0] is not None]
        ce_list = [e[1] for e in entries]
        recon_list = [e[2] for e in entries]

        # For n_components, they should all be the same; just take the first non-zero
        n_comp = next((n for n in n_list if n != 0), 0)

        # Simple arithmetic mean, ignoring NaNs
        def _mean(values):
            vals = [v for v in values if not (isinstance(v, float) and (v != v))]
            return sum(vals) / len(vals) if vals else float("nan")

        agg_n_components.append(n_comp)
        agg_cum_explained.append(_mean(ce_list))
        agg_recon_mse_mean.append(_mean(recon_list))

    return epsilons_sorted, agg_n_components, agg_cum_explained, agg_recon_mse_mean


def read_classifier_csv(path: Path):
    epsilons = []
    acc_orig = []
    acc_dp = []
    match_rate = []

    if not path.exists():
        print(f"[WARN] Classifier performance file not found: {path}")
        return epsilons, acc_orig, acc_dp, match_rate

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epsilons.append(float(row["epsilon"]))
            acc_orig.append(float(row["accuracy_original"]))
            acc_dp.append(float(row["accuracy_dp"]))
            match_rate.append(float(row["match_rate_dp_vs_original"]))

    return epsilons, acc_orig, acc_dp, match_rate


def plot_reconstruction_metrics():
    metrics_path = OUTPUT_DIR / "metrics.csv"
    eps, n_comp, cum_exp, recon_mse = read_metrics_csv(metrics_path)

    if not eps:
        print("[WARN] No reconstruction metrics to plot. Run epsilon_monitor.anonymize_with_epsilons first.")
        return

    plt.figure(figsize=(10, 4))

    # Reconstruction error vs epsilon
    plt.subplot(1, 2, 1)
    plt.plot(eps, recon_mse, marker="o")
    plt.xlabel("epsilon")
    plt.ylabel("reconstruction_mse_mean")
    plt.title("Reconstruction MSE vs epsilon")

    # Cumulative explained variance vs epsilon
    plt.subplot(1, 2, 2)
    plt.plot(eps, cum_exp, marker="o")
    plt.xlabel("epsilon")
    plt.ylabel("cumulative_explained_variance")
    plt.title("Explained variance vs epsilon")

    plt.tight_layout()
    plt.show()


def plot_classifier_performance():
    clf_path = OUTPUT_DIR / "classifier_performance_sample_faces.csv"
    eps, acc_orig, acc_dp, match_rate = read_classifier_csv(clf_path)

    if not eps:
        print("[WARN] No classifier performance data to plot. "
              "Call evaluate_knn_performance(...) first.")
        return

    plt.figure(figsize=(10, 4))

    # Accuracy vs epsilon
    plt.subplot(1, 2, 1)
    plt.plot(eps, acc_dp, marker="o", label="accuracy_dp")
    plt.axhline(acc_orig[0], color="gray", linestyle="--", label="accuracy_original")
    plt.xlabel("epsilon")
    plt.ylabel("accuracy")
    plt.title("Classifier accuracy vs epsilon")
    plt.legend()

    # Match rate vs epsilon
    plt.subplot(1, 2, 2)
    plt.plot(eps, match_rate, marker="o", label="match_rate_dp_vs_original")
    plt.xlabel("epsilon")
    plt.ylabel("match rate")
    plt.title("DP vs original match rate vs epsilon")
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("Plotting reconstruction / PCA metrics from sandbox_output/metrics.csv ...")
    plot_reconstruction_metrics()

    print("\nPlotting classifier performance from sandbox/classifier_performance_sample_faces.csv ...")
    plot_classifier_performance()
