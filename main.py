
"""
Run the Iris classification pipeline and generate
the selected visualizations and probability contour maps.
"""

from pathlib import Path
import argparse

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from tasks import (
    plot_regions,
    plot_boundary_3d,
    plot_probability_3d,
    plot_probability_3d_volume_slice,
    plot_probability_contours,
    plot_random_forest_probability_contours,
    make_legend_handles
)


# ============================================================
# 1. Global visual settings
# Keep the original Style B configuration.
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "figure.titlesize": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


# ============================================================
# 2. Task 1: Prepare data and train classifiers
# ============================================================

def prepare_classification_models():

    iris = load_iris()

    # Petal length and petal width
    X = iris.data[:, 2:4]
    y = iris.target
    class_names = iris.target_names

    # Stratified 70/30 split:
    # 105 training samples, 45 validation samples.
    train_idx, val_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.3,
        stratify=y,
        random_state=42
    )

    X_train = X[train_idx]
    y_train = y[train_idx]

    X_val = X[val_idx]
    y_val = y[val_idx]

    # Fit scaler only on training data
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=500
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    accuracies = {}

    for name, model in models.items():

        model.fit(
            X_train_scaled,
            y_train
        )

        val_pred = model.predict(X_val_scaled)

        accuracies[name] = np.mean(
            val_pred == y_val
        )

    return (
        iris,
        X,
        y,
        class_names,
        scaler,
        models,
        accuracies
    )


# ============================================================
# 3. Task 1: Generate prediction grid
# ============================================================

def prepare_prediction_grid(scaler, models):

    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.3, 160),
        np.linspace(-0.1, 2.8, 120)
    )

    grid = np.c_[
        xx.ravel(),
        yy.ravel()
    ]

    grid_scaled = scaler.transform(grid)

    regions = {}
    probabilities = {}

    for name, model in models.items():

        proba = model.predict_proba(grid_scaled)

        # Match probability columns to class labels
        class_order = np.asarray(model.classes_)

        proba = proba[:, np.argsort(class_order)]

        pred = np.argmax(proba, axis=1)

        regions[name] = pred.reshape(xx.shape)

        probabilities[name] = proba.reshape(
            xx.shape[0],
            xx.shape[1],
            -1
        )

    return xx, yy, regions, probabilities


# ============================================================
# 4. Task 1: Style B model comparison
# Preserve the original Style B layout and design.
# ============================================================

def plot_model_comparison(
    X,
    y,
    class_names,
    models,
    accuracies,
    xx,
    yy,
    regions,
    output_dir
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 6.2),
        sharex=True,
        sharey=True
    )

    for ax, name in zip(axes, models):

        plot_regions(
            ax,
            xx,
            yy,
            regions[name],
            X,
            y
        )

        accuracy = accuracies[name]

        ax.set_title(
            f"{name}\nValidation accuracy: {accuracy:.1%}",
            fontsize=12,
            fontweight="bold",
            pad=15
        )

    fig.legend(
        handles=make_legend_handles(class_names),
        title="Iris classes",
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.035)
    )

    fig.suptitle(
        "Comparing Two Classification Models",
        fontsize=17,
        fontweight="bold",
        y=0.98
    )

    fig.text(
        0.5, 0.005,
        "Background: model predictions | Points: true samples",
        ha="center",
        fontsize=9,
        color="#666666"
    )

    fig.tight_layout(
        rect=[0.02, 0.13, 0.98, 0.88]
    )

    output_path = output_dir / "B_model_comparison.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("SAVED", output_path)


# ============================================================
# 5. Task 1: Generate probability contour maps
# ============================================================

def save_probability_contour_maps(
    X,
    y,
    class_names,
    models,
    xx,
    yy,
    probabilities,
    output_dir
):

    # --------------------------------------------------------
    # Logistic Regression probability map
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
        layout="constrained"
    )

    plot_probability_contours(
        axes,
        xx,
        yy,
        probabilities["Logistic Regression"],
        class_names,
        X,
        y
    )

    output_path = output_dir / "logistic_probability_contours.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("SAVED", output_path)

    # --------------------------------------------------------
    # Random Forest probability map
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
        layout="constrained"
    )

    plot_random_forest_probability_contours(
        axes,
        xx,
        yy,
        probabilities["Random Forest"],
        class_names,
        X,
        y
    )

    output_path = output_dir / "random_forest_probability_contours.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("SAVED", output_path)


# ============================================================
# 6. Task 2, 3, 4: Prepare 3D binary classification model
# ============================================================

def prepare_3d_model():

    iris = load_iris()

    # Keep only Versicolor and Virginica
    mask = iris.target > 0

    # Feature order:
    # X = Sepal width
    # Y = Petal length
    # Z = Petal width

    X3 = iris.data[mask][:, [1, 2, 3]]
    y3 = iris.target[mask]

    # Train binary logistic regression model
    model3 = LogisticRegression(
        max_iter=1000
    ).fit(X3, y3)

    return X3, y3, model3


# ============================================================
# 7. Generate one 3D visualization
# ============================================================

def save_3d_figure(draw_function, output_path):

    fig = plt.figure(figsize=(8, 6))

    ax = fig.add_subplot(
        projection="3d"
    )

    try:

        draw_function(ax)

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        print("SAVED", output_path)

    finally:

        plt.close(fig)


# ============================================================
# 8. Main pipeline
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Parse arguments
    # --------------------------------------------------------

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--out",
        type=Path,
        default=Path("outputs")
    )

    args = ap.parse_args()

    args.out.mkdir(
        exist_ok=True,
        parents=True
    )

    # --------------------------------------------------------
    # 2. Task 1: Train and compare classifiers
    # --------------------------------------------------------

    (
        iris,
        X,
        y,
        class_names,
        scaler,
        models,
        accuracies
    ) = prepare_classification_models()

    xx, yy, regions, probabilities = prepare_prediction_grid(
        scaler,
        models
    )

    # Original Style B comparison figure
    plot_model_comparison(
        X,
        y,
        class_names,
        models,
        accuracies,
        xx,
        yy,
        regions,
        args.out
    )

    # Generate both probability contour maps
    save_probability_contour_maps(
        X,
        y,
        class_names,
        models,
        xx,
        yy,
        probabilities,
        args.out
    )

    # --------------------------------------------------------
    # 3. Task 2, 3, 4: Train 3D binary model
    # --------------------------------------------------------

    X3, y3, model3 = prepare_3d_model()

    # --------------------------------------------------------
    # 4. Task 2: 3D decision boundary
    # --------------------------------------------------------

    save_3d_figure(
        lambda ax: plot_boundary_3d(
            ax,
            model3,
            X3,
            y3
        ),
        args.out / "boundary_3d.png"
    )

    # --------------------------------------------------------
    # 5. Task 3: 3D probability distribution
    # --------------------------------------------------------

    save_3d_figure(
        lambda ax: plot_probability_3d(
            ax,
            model3,
            X3,
            y3
        ),
        args.out / "probability_3d.png"
    )

    # --------------------------------------------------------
    # 6. Task 4: 3D probability field + 2D slice
    # --------------------------------------------------------

    save_3d_figure(
        lambda ax: plot_probability_3d_volume_slice(
            ax,
            model3,
            X3,
            y3
        ),
        args.out / "extension_probability_3d_slice.png"
    )

    # --------------------------------------------------------
    # 7. Print results
    # --------------------------------------------------------

    print("\nValidation accuracy:")

    for name, accuracy in accuracies.items():
        print(f"{name}: {accuracy:.2%}")

    print("\nAll visualizations completed.")

    print(
        f"Output directory: {args.out.resolve()}"
    )


if __name__ == "__main__":
    main()
