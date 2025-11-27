import os
import csv
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from src.config import IMAGE_SIZE
from src.modules.peep import Peep
from src.modules.eigenface import EigenfaceGenerator
from src.modules.noise_generator import NoiseGenerator
from src.modules.utils_image import calculate_metrics
from src.modules.image_preprocessing import preprocess_image


def load_images_from_folder(folder, image_size=IMAGE_SIZE, extensions=(".png", ".jpg", ".jpeg")):
    """
    Loads images from a folder, preprocesses them (resize + flatten),
    and returns a 2D numpy array (n_images x n_pixels).
    """
    folder = Path(folder)
    data = []

    for fname in folder.iterdir():
        if not fname.suffix.lower() in extensions:
            continue
        with Image.open(fname) as img:
            processed = preprocess_image(img, resize_size=image_size, create_flattened=True)
            if processed and processed["flattened_image"] is not None:
                data.append(processed["flattened_image"])

    if not data:
        raise ValueError(f"No valid images found in {folder}")
    return np.array(data)


def anonymize_with_epsilons(
    image_folder: str,
    epsilons: list[float],
    n_components: int | None = None,
    method: str = "bounded",
    unbounded_bound_type: str = "l2",
    output_root: str = "sandbox_output",
):
    """
    For a given set of face images, run the DP eigenface pipeline for
    multiple epsilon values and save:

    - Eigenfaces for each epsilon
    - Noised reconstructed faces (anonymized faces)
    - PCA components (eigenvectors) as .npy

    Parameters
    ----------
    image_folder : str
        Folder with input face images.
    epsilons : list[float]
        List of epsilon values to test.
    n_components : int | None
        Number of PCA components to keep. If None, uses Peep's default.
    method : str
        Sensitivity method: "bounded" or "unbounded".
    unbounded_bound_type : str
        If method=="unbounded": "l2" or "empirical".
    output_root : str
        Root folder where results will be saved.
    """
    images_data = load_images_from_folder(image_folder, image_size=IMAGE_SIZE)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # Prepare metrics CSV (one table over all epsilons)
    metrics_csv_path = output_root / "metrics.csv"
    write_header = not metrics_csv_path.exists()

    for eps in epsilons:
        print(f"\n=== Running DP eigenfaces with epsilon={eps} ===")

        peep = Peep(epsilon=eps, image_size=IMAGE_SIZE)
        peep.run(
            images_data,
            method=method,
            unbounded_bound_type=unbounded_bound_type,
            n_components=n_components,
        )

        eps_dir = output_root / f"epsilon_{eps}"
        eigenfaces_dir = eps_dir / "eigenfaces"
        noised_dir = eps_dir / "noised_faces"
        vectors_dir = eps_dir / "vectors"

        eigenfaces_dir.mkdir(parents=True, exist_ok=True)
        noised_dir.mkdir(parents=True, exist_ok=True)
        vectors_dir.mkdir(parents=True, exist_ok=True)

        # --- Compute metrics ---
        explained_variance = peep.get_pca_explained_variance()
        noised_faces_np = peep.get_noised_images(format="numpy")

        n_components_effective = int(n_components) if n_components is not None else int(peep.pca_object.n_components)
        cum_explained = float(np.cumsum(explained_variance)[-1]) if explained_variance is not None else None
        sensitivity_val = float(peep.sensitivity) if peep.sensitivity is not None else None

        recon_mse_mean = None
        if noised_faces_np is not None:
            # images_data and noised_faces_np are flattened images with the same shape
            diff = noised_faces_np - images_data
            mse_per_image = np.mean(diff ** 2, axis=1)
            recon_mse_mean = float(mse_per_image.mean())

        # --- Append metrics row to CSV table ---
        with open(metrics_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "epsilon",
                    "n_components",
                    "cumulative_explained_variance",
                    "sensitivity",
                    "reconstruction_mse_mean",
                ])
                write_header = False
            writer.writerow([
                float(eps),
                n_components_effective,
                cum_explained if cum_explained is not None else "",
                sensitivity_val if sensitivity_val is not None else "",
                recon_mse_mean if recon_mse_mean is not None else "",
            ])

        # --- Save PCA eigenvectors (eigenvectors = components) ---
        components = peep.get_pca_components()
        if components is not None:
            np.save(vectors_dir / "eigenvectors.npy", components)

        # --- Save eigenfaces as images (not noised) ---
        eigenfaces = peep.get_eigenfaces(format="pillow")
        for i, ef in enumerate(eigenfaces):
            ef.save(eigenfaces_dir / f"eigenface_{i}.png")

        # --- Save noised reconstructed faces (anonymized faces) ---
        noised_faces = peep.get_noised_images(format="pillow")
        if noised_faces is not None:
            for i, img in enumerate(noised_faces):
                img.save(noised_dir / f"noised_face_{i}.png")

        print(f"Saved results for epsilon={eps} in {eps_dir}")


def anonymize_per_subject_with_epsilons(
    image_folder: str,
    epsilons: list[float],
    n_components: int | None = None,
    method: str = "bounded",
    unbounded_bound_type: str = "l2",
    output_root: str = "sandbox_output",
):
    """Run DP eigenfaces separately per subject and save per-subject outputs.

    Subjects are inferred from the filename prefix before the first underscore.
    For each subject and epsilon, eigenvectors, eigenfaces, noised faces and
    a per-subject metrics.csv are saved under:

        sandbox_output/subject_<subject_id>/epsilon_<eps>/...
    """

    folder = Path(image_folder)
    if not folder.exists():
        raise FileNotFoundError(f"Image folder not found: {folder}")

    # Group flattened images per subject
    subjects_data: dict[str, list[np.ndarray]] = {}

    for fname in sorted(folder.iterdir()):
        if not fname.is_file():
            continue
        if fname.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            continue

        subject_id = fname.name.split("_")[0]
        with Image.open(fname) as img:
            processed = preprocess_image(img, resize_size=IMAGE_SIZE, create_flattened=True)
            if processed and processed["flattened_image"] is not None:
                subjects_data.setdefault(subject_id, []).append(processed["flattened_image"])

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # Global metrics file aggregating all subjects
    global_metrics_path = output_root / "metrics_per_subject.csv"
    global_write_header = not global_metrics_path.exists()

    for subject_id, images_list in subjects_data.items():
        images_array = np.array(images_list)
        if images_array.shape[0] < 2:
            print(f"[WARN] Skipping subject {subject_id}: not enough images ({images_array.shape[0]}).")
            continue

        subject_root = output_root / f"subject_{subject_id}"
        subject_root.mkdir(parents=True, exist_ok=True)

        # Track eigenvector invariance across epsilons for this subject
        base_components = None
        invariance_path = subject_root / "eigen_invariance.txt"
        if invariance_path.exists():
            invariance_path.unlink()
        with invariance_path.open("a", encoding="utf-8") as inv_f:
            inv_f.write("epsilon,max_abs_diff,min_cosine_with_base\n")

        for eps in epsilons:
            print(f"\n=== Running DP eigenfaces for subject={subject_id} with epsilon={eps} ===")

            peep = Peep(epsilon=eps, image_size=IMAGE_SIZE)
            peep.run(
                images_array,
                method=method,
                unbounded_bound_type=unbounded_bound_type,
                n_components=n_components,
            )

            eps_dir = subject_root / f"epsilon_{eps}"
            eigenfaces_dir = eps_dir / "eigenfaces"
            noised_dir = eps_dir / "noised_faces"
            vectors_dir = eps_dir / "vectors"

            eigenfaces_dir.mkdir(parents=True, exist_ok=True)
            noised_dir.mkdir(parents=True, exist_ok=True)
            vectors_dir.mkdir(parents=True, exist_ok=True)

            explained_variance = peep.get_pca_explained_variance()
            noised_faces_np = peep.get_noised_images(format="numpy")

            n_components_effective = int(n_components) if n_components is not None else int(peep.pca_object.n_components)
            cum_explained = float(np.cumsum(explained_variance)[-1]) if explained_variance is not None else None
            sensitivity_val = float(peep.sensitivity) if peep.sensitivity is not None else None

            recon_mse_mean = None
            if noised_faces_np is not None:
                diff = noised_faces_np - images_array
                mse_per_image = np.mean(diff ** 2, axis=1)
                recon_mse_mean = float(mse_per_image.mean())

            # Prepare per-subject metrics row
            row = [
                subject_id,
                float(eps),
                n_components_effective,
                cum_explained if cum_explained is not None else "",
                sensitivity_val if sensitivity_val is not None else "",
                recon_mse_mean if recon_mse_mean is not None else "",
            ]
            # Append the row only to the global metrics file
            with open(global_metrics_path, "a", newline="", encoding="utf-8") as gf:
                gwriter = csv.writer(gf)
                if global_write_header:
                    gwriter.writerow([
                        "subject_id",
                        "epsilon",
                        "n_components",
                        "cumulative_explained_variance",
                        "sensitivity",
                        "reconstruction_mse_mean",
                    ])
                    global_write_header = False
                gwriter.writerow(row)

            # Save PCA eigenvectors and measure invariance w.r.t. baseline epsilon
            components = peep.get_pca_components()
            if components is not None:
                np.save(vectors_dir / "eigenvectors.npy", components)

                if base_components is None:
                    base_components = components.copy()
                else:
                    max_abs_diff = float(np.max(np.abs(components - base_components)))

                    flat_base = base_components.reshape(base_components.shape[0], -1)
                    flat_cur = components.reshape(components.shape[0], -1)
                    cosines = []
                    for i in range(flat_base.shape[0]):
                        a = flat_base[i]
                        b = flat_cur[i]
                        norm_a = np.linalg.norm(a)
                        norm_b = np.linalg.norm(b)
                        if norm_a == 0 or norm_b == 0:
                            continue
                        cos_val = float(np.dot(a, b) / (norm_a * norm_b))
                        cosines.append(cos_val)

                    min_cosine = min(cosines) if cosines else ""
                    with invariance_path.open("a", encoding="utf-8") as inv_f:
                        inv_f.write(f"{eps},{max_abs_diff},{min_cosine}\n")

            # Save eigenfaces
            eigenfaces = peep.get_eigenfaces(format="pillow")
            for i, ef in enumerate(eigenfaces):
                ef.save(eigenfaces_dir / f"eigenface_{i}.png")

            # Save noised reconstructed faces
            noised_faces = peep.get_noised_images(format="pillow")
            if noised_faces is not None:
                for i, img in enumerate(noised_faces):
                    img.save(noised_dir / f"noised_face_{i}.png")

            print(f"Saved results for subject={subject_id}, epsilon={eps} in {eps_dir}")

    print("\nPer-subject DP eigenfaces completed.")


def evaluate_knn_performance(
    image_folder: str,
    epsilons: list[float],
    n_components: int,
    output_csv: str = "sandbox_output/classifier_performance_sample_faces.csv",
):
    """Evaluate k-NN classification performance before and after DP anonymization.

    Uses Eigenface features as input to a k-NN classifier. Baseline is trained
    and evaluated on non-noised PCA projections. For each epsilon, a separate
    k-NN is trained and evaluated on Laplace-noised projections created with
    the same PCA model.
    """

    folder = Path(image_folder)
    if not folder.exists():
        raise FileNotFoundError(f"Image folder not found: {folder}")

    images = []
    labels = []
    for fname in sorted(folder.iterdir()):
        if not fname.suffix.lower() in (".png", ".jpg", ".jpeg"):
            continue
        subject_id = fname.name.split("_")[0]
        with Image.open(fname) as img:
            processed = preprocess_image(img, resize_size=IMAGE_SIZE, create_flattened=True)
            if processed and processed["flattened_image"] is not None:
                images.append(processed["flattened_image"])
                labels.append(subject_id)

    if not images:
        raise ValueError(f"No valid images found in {folder}")

    X = np.array(images)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Fit PCA (eigenfaces) on training data only for fair evaluation
    eigen = EigenfaceGenerator(X_train, n_components=n_components)
    eigen.generate()
    pca = eigen.get_pca_object()

    X_train_proj = pca.transform(X_train)
    X_test_proj = pca.transform(X_test)

    # Baseline k-NN on non-noised projections
    knn_baseline = KNeighborsClassifier(n_neighbors=3)
    knn_baseline.fit(X_train_proj, y_train)
    y_pred_orig = knn_baseline.predict(X_test_proj)
    metrics_orig = calculate_metrics(y_test, y_pred_orig)
    accuracy_original = metrics_orig["accuracy"]

    output_path = Path(output_csv)
    write_header = not output_path.exists()

    with open(output_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "epsilon",
                "n_components",
                "accuracy_original",
                "accuracy_dp",
                "match_rate_dp_vs_original",
            ])

        # Sensitivity as in Peep.calculate_sensitivity (bounded case)
        max_image_diff_norm = np.sqrt(2)
        sensitivity = max_image_diff_norm * np.linalg.norm(pca.components_, ord=2)

        for eps in epsilons:
            noise_gen_train = NoiseGenerator(X_train_proj, eps)
            noise_gen_train.normalize_images()
            noise_gen_train.add_laplace_noise(sensitivity)
            X_train_noised = noise_gen_train.get_noised_eigenfaces()

            noise_gen_test = NoiseGenerator(X_test_proj, eps)
            noise_gen_test.normalize_images()
            noise_gen_test.add_laplace_noise(sensitivity)
            X_test_noised = noise_gen_test.get_noised_eigenfaces()

            knn_dp = KNeighborsClassifier(n_neighbors=3)
            knn_dp.fit(X_train_noised, y_train)
            y_pred_dp = knn_dp.predict(X_test_noised)
            metrics_dp = calculate_metrics(y_test, y_pred_dp)
            accuracy_dp = metrics_dp["accuracy"]

            # Match rate: DP prediction equals original prediction and both are correct
            correct_mask = y_pred_orig == y_test
            match_mask = (y_pred_dp == y_pred_orig) & correct_mask
            match_rate = float(match_mask.sum() / len(y_test)) if len(y_test) > 0 else 0.0

            writer.writerow([
                float(eps),
                int(n_components),
                float(accuracy_original),
                float(accuracy_dp),
                match_rate,
            ])


def merge_metrics_and_classifier(
    output_root: str = "sandbox_output",
    per_subject_file: str = "metrics_per_subject.csv",
    classifier_file: str = "classifier_performance_sample_faces.csv",
    merged_file: str = "metrics_per_subject_with_classifier.csv",
):
    """Merge per-subject DP metrics with global k-NN performance metrics.

    The per-subject file contains rows indexed by (subject_id, epsilon), while
    the classifier file contains rows indexed only by epsilon. We join on
    epsilon and attach the same classifier metrics to every subject row for
    that epsilon, writing the result to a new CSV in the same folder.
    """

    root = Path(output_root)
    per_subject_path = root / per_subject_file
    clf_path = root / classifier_file
    out_path = root / merged_file

    if not per_subject_path.exists():
        print(f"[WARN] Per-subject metrics file not found: {per_subject_path}")
        return
    if not clf_path.exists():
        print(f"[WARN] Classifier performance file not found: {clf_path}")
        return

    # Load classifier metrics keyed by epsilon
    clf_by_eps: dict[float, dict] = {}
    with clf_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                eps = float(row["epsilon"])
            except (KeyError, ValueError):
                continue
            clf_by_eps[eps] = row

    # Merge into new file
    with per_subject_path.open("r", newline="", encoding="utf-8") as f_in, out_path.open(
        "w", newline="", encoding="utf-8"
    ) as f_out:
        reader = csv.DictReader(f_in)

        fieldnames = reader.fieldnames or []
        # Add classifier columns
        extra_cols = [
            "accuracy_original",
            "accuracy_dp",
            "match_rate_dp_vs_original",
        ]
        for col in extra_cols:
            if col not in fieldnames:
                fieldnames.append(col)

        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            try:
                eps = float(row["epsilon"])
            except (KeyError, ValueError):
                writer.writerow(row)
                continue

            clf_row = clf_by_eps.get(eps)
            if clf_row:
                row["accuracy_original"] = clf_row.get("accuracy_original", "")
                row["accuracy_dp"] = clf_row.get("accuracy_dp", "")
                row["match_rate_dp_vs_original"] = clf_row.get("match_rate_dp_vs_original", "")
            writer.writerow(row)


if __name__ == "__main__":
    # EXAMPLE USAGE:
    # Put some face images in "data/sample_faces" (or change this path),
    # then run:  python sandbox/epsilon_monitor.py
    image_folder = "data/sample_faces"  # or your real dataset path
    epsilons = [0.5, 1.0, 2.0, 5.0, 10.0]

    # Generate DP eigenfaces, eigenvectors, noised faces, and metrics table PER SUBJECT
    anonymize_per_subject_with_epsilons(image_folder, epsilons, n_components=10)

    # Run global classifier performance on all subjects
    evaluate_knn_performance(image_folder, epsilons, n_components=10)

    # Merge per-subject DP metrics with classifier performance into one file
    merge_metrics_and_classifier(output_root="sandbox_output")