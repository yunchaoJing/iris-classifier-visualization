import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize, ListedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D


# ============================================================
# Shared visual settings
# ============================================================

CLASS_COLORS = [
    "#3977A8",  # Setosa
    "#D58A43",  # Versicolor
    "#45977B"   # Virginica
]

PROBABILITY_CMAP = "viridis"
BACKGROUND_CMAP = ListedColormap(CLASS_COLORS)


# ============================================================
# Task 1: Shared 2D drawing functions
# ============================================================

def plot_regions(ax, xx, yy, region, X, y):
    """
    Draw predicted classification regions and real Iris samples.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.

    xx, yy : ndarray
        Prediction grid coordinates.

    region : ndarray
        Predicted class labels on the grid.

    X : ndarray
        Original feature samples:
        [Petal length, Petal width].

    y : ndarray
        True class labels.
    """

    # 1. Predicted classification regions
    ax.contourf(
        xx,
        yy,
        region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=BACKGROUND_CMAP,
        alpha=0.22,
        antialiased=True
    )

    # 2. Real samples
    for class_id in range(3):

        mask = y == class_id

        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            s=35,
            color=CLASS_COLORS[class_id],
            edgecolors="white",
            linewidths=0.75,
            zorder=3
        )

    # 3. Axis formatting
    ax.set_xlim(0.6, 7.3)
    ax.set_ylim(-0.1, 2.8)

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.5,
        alpha=0.2
    )


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """
    Plot the probability distribution of each Iris class.

    Parameters
    ----------
    axes : array-like
        Three Matplotlib axes.

    xx, yy : ndarray
        Prediction grid coordinates.

    probabilities : ndarray
        Shape: (height, width, n_classes).

    class_names : list
        Names of the Iris classes.
    """

    for class_id, ax in enumerate(axes):

        probability = probabilities[:, :, class_id]

        image = ax.contourf(
            xx,
            yy,
            probability,
            levels=np.linspace(0, 1, 21),
            cmap=PROBABILITY_CMAP,
            vmin=0,
            vmax=1
        )

        ax.set_title(
            f"P({class_names[class_id]})",
            fontsize=12,
            pad=12
        )

        ax.set_xlim(0.6, 7.3)
        ax.set_ylim(-0.1, 2.8)

        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")

        ax.grid(
            True,
            linestyle="--",
            linewidth=0.5,
            alpha=0.2
        )

        ax.figure.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )


def make_legend_handles(class_names):
    """Create shared legend handles for the three Iris classes."""

    return [
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=CLASS_COLORS[i],
            markeredgecolor="white",
            markersize=8,
            label=class_names[i]
        )
        for i in range(3)
    ]


# ============================================================
# Shared 3D axis style
# Use probability_3d as the visual reference.
# ============================================================

def apply_3d_axis_style(ax):
    """Apply the shared coordinate tick and grid style."""

    ax.tick_params(axis="x", labelsize=8, pad=2)
    ax.tick_params(axis="y", labelsize=8, pad=2)
    ax.tick_params(axis="z", labelsize=8, pad=3)

    ax.grid(True)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"].update({
            "color": (0.82, 0.84, 0.87, 0.35),
            "linewidth": 0.45,
            "linestyle": "-"
        })


# ============================================================
# Task 2: 3D decision boundary
# ============================================================

def plot_boundary_3d(ax, model, X, y):
    """Plot the binary decision boundary P(Virginica) = 0.5."""

    weights = model.coef_[0]
    bias = model.intercept_[0]

    # 1. Set plotting range based on the sample distribution
    x_range = X[:, 0].max() - X[:, 0].min()
    y_range = X[:, 1].max() - X[:, 1].min()

    x_min = X[:, 0].min() - x_range * 0.12
    x_max = X[:, 0].max() + x_range * 0.12

    y_min = X[:, 1].min() - y_range * 0.12
    y_max = X[:, 1].max() + y_range * 0.12

    z_min = X[:, 2].min()
    z_max = X[:, 2].max()
    z_margin = (z_max - z_min) * 0.25

    z_min -= z_margin
    z_max += z_margin

    # 2. Calculate the intersections between the decision plane
    #    and the boundary of the 3D plotting box.
    corners = np.array([
        [x_min, y_min, z_min],
        [x_max, y_min, z_min],
        [x_max, y_max, z_min],
        [x_min, y_max, z_min],
        [x_min, y_min, z_max],
        [x_max, y_min, z_max],
        [x_max, y_max, z_max],
        [x_min, y_max, z_max]
    ])

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    def plane_value(point):
        return np.dot(weights, point) + bias

    intersections = []

    for i, j in edges:
        p1 = corners[i]
        p2 = corners[j]

        v1 = plane_value(p1)
        v2 = plane_value(p2)

        if v1 * v2 <= 0 and not np.isclose(v1, v2):
            t = v1 / (v1 - v2)
            point = p1 + t * (p2 - p1)
            intersections.append(point)

    # Remove duplicate intersection points
    unique_points = []

    for point in intersections:
        if not any(
            np.allclose(point, existing)
            for existing in unique_points
        ):
            unique_points.append(point)

    plane_points = np.array(unique_points)

    # 3. Draw a finite, smoothly bounded decision plane
    if len(plane_points) >= 3:
        center = plane_points.mean(axis=0)

        normal = weights / np.linalg.norm(weights)

        reference = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(normal, reference)) > 0.9:
            reference = np.array([0.0, 1.0, 0.0])

        basis_u = np.cross(normal, reference)
        basis_u /= np.linalg.norm(basis_u)

        basis_v = np.cross(normal, basis_u)

        relative_points = plane_points - center

        angles = np.arctan2(
            relative_points @ basis_v,
            relative_points @ basis_u
        )

        plane_points = plane_points[np.argsort(angles)]

        triangles = [
            [0, i, i + 1]
            for i in range(1, len(plane_points) - 1)
        ]

        ax.plot_trisurf(
            plane_points[:, 0],
            plane_points[:, 1],
            plane_points[:, 2],
            triangles=triangles,
            color="#A9A3D5",
            alpha=0.32,
            edgecolor="none",
            linewidth=0,
            antialiased=True,
            shade=True
        )

    # 4. Draw the original samples
    for class_id, color, label in [
        (1, CLASS_COLORS[1], "Versicolor"),
        (2, CLASS_COLORS[2], "Virginica")
    ]:
        mask = y == class_id

        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            color=color,
            label=label,
            s=48,
            edgecolors="white",
            linewidths=0.8,
            depthshade=False
        )

    # 5. Set axis limits
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)

    # 6. Keep the original 3D visual style
    ax.set_box_aspect((1.3, 1.3, 0.9))
    ax.set_proj_type("ortho")
    ax.view_init(elev=25, azim=45)

    ax.set_xlabel("Sepal width (cm)", fontsize=9, labelpad=10)
    ax.set_ylabel("Petal length (cm)", fontsize=9, labelpad=10)
    ax.set_zlabel("Petal width", fontsize=9, labelpad=12)

    apply_3d_axis_style(ax)

    # Reduce tick-label font size without affecting other 3D figures
    ax.tick_params(axis="x", labelsize=7, pad=2)
    ax.tick_params(axis="y", labelsize=7, pad=2)
    ax.tick_params(axis="z", labelsize=7, pad=3)

    ax.set_title(
        "3D Decision Boundary",
        fontsize=12,
        fontweight="semibold",
        pad=20
    )

    ax.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.9,
        fontsize=8
    )

# ============================================================
# Task 3: 3D probability distribution
# ============================================================

def plot_probability_3d(ax, model, X, y):
    """
    Visualize P(Virginica) in three-dimensional feature space.

    Features:
        x = Sepal width
        y = Petal length
        z = Petal width
    """

    # 1. Define the 3D feature space

    x_min, x_max = X[:, 0].min(), X[:, 0].max()
    y_min, y_max = X[:, 1].min(), X[:, 1].max()
    z_min, z_max = X[:, 2].min(), X[:, 2].max()

    resolution = 13

    x_values = np.linspace(x_min, x_max, resolution)
    y_values = np.linspace(y_min, y_max, resolution)
    z_values = np.linspace(z_min, z_max, resolution)

    xx, yy, zz = np.meshgrid(
        x_values,
        y_values,
        z_values,
        indexing="ij"
    )

    grid_points = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        zz.ravel()
    ])

    # 2. Predict probabilities at all grid points

    virginica_index = np.where(model.classes_ == 2)[0][0]

    probabilities = model.predict_proba(
        grid_points
    )[:, virginica_index]

    norm = Normalize(vmin=0, vmax=1)
    cmap = plt.get_cmap(PROBABILITY_CMAP)

    # 3. Plot the 3D probability field

    ax.scatter(
        grid_points[:, 0],
        grid_points[:, 1],
        grid_points[:, 2],
        c=probabilities,
        cmap=cmap,
        norm=norm,
        s=9,
        alpha=0.55,
        edgecolors="none",
        depthshade=False
    )

    # 4. Plot real observations

    class_info = [
        (1, "Versicolor", CLASS_COLORS[1]),
        (2, "Virginica", CLASS_COLORS[2])
    ]

    for class_id, class_name, color in class_info:

        mask = y == class_id

        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            color=color,
            s=48,
            edgecolors="white",
            linewidths=0.8,
            alpha=1.0,
            depthshade=False,
            label=class_name
        )

    # 5. Colorbar

    scalar_map = ScalarMappable(
        norm=norm,
        cmap=cmap
    )
    scalar_map.set_array([])

    colorbar = ax.figure.colorbar(
        scalar_map,
        ax=ax,
        shrink=0.68,
        pad=0.12
    )

    colorbar.set_label(
        "P(Virginica)",
        fontsize=10,
        labelpad=10
    )

    colorbar.set_ticks(np.linspace(0, 1, 6))

    # 6. Coordinate system and visual settings

    ax.set_xlim(x_min - 0.15, x_max + 0.15)
    ax.set_ylim(y_min - 0.3, y_max + 0.3)
    ax.set_zlim(z_min - 0.15, z_max + 0.15)

    ax.set_box_aspect((1.15, 1.15, 0.9))

    ax.set_proj_type("ortho")
    ax.view_init(elev=25, azim=45)

    ax.set_xlabel(
        "Sepal width (cm)",
        fontsize=9,
        labelpad=10
    )
    ax.set_ylabel(
        "Petal length (cm)",
        fontsize=9,
        labelpad=10
    )
    ax.set_zlabel(
        "Petal width (cm)",
        fontsize=9,
        labelpad=12
    )

    # 7. Shared axis style

    apply_3d_axis_style(ax)

    # 8. Title and legend

    ax.set_title(
        "3D Virginica Probability Distribution",
        fontsize=12,
        fontweight="semibold",
        pad=20
    )

    ax.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.9,
        fontsize=8
    )


# ============================================================
# Task 4: 3D probability field + 2D slice
# ============================================================

def plot_probability_3d_volume_slice(ax, model, X, y):
    """
    Visualize the 3D probability field with a 2D probability slice.

    Features:
        x = Sepal width
        y = Petal length
        z = Petal width

    The Figure and Axes are created by main.py.
    """

    virginica_index = np.where(model.classes_ == 2)[0][0]

    cmap = plt.get_cmap(PROBABILITY_CMAP)
    norm = Normalize(vmin=0, vmax=1)

    # ========================================================
    # 1. Probability point cloud
    # ========================================================

    x_range = np.linspace(X[:, 0].min(), X[:, 0].max(), 24)
    y_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 24)
    z_range = np.linspace(X[:, 2].min(), X[:, 2].max(), 24)

    grid_x, grid_y, grid_z = np.meshgrid(
        x_range,
        y_range,
        z_range,
        indexing="ij"
    )

    grid_points = np.column_stack([
        grid_x.ravel(),
        grid_y.ravel(),
        grid_z.ravel()
    ])

    probabilities = model.predict_proba(
        grid_points
    )[:, virginica_index]

    ax.scatter(
        grid_points[:, 0],
        grid_points[:, 1],
        grid_points[:, 2],
        c=probabilities,
        cmap=cmap,
        norm=norm,
        s=12,
        alpha=0.12,
        edgecolors="none",
        depthshade=False
    )

    # ========================================================
    # 2. Probability slice
    # ========================================================

    slice_z_value = np.median(X[:, 2])

    slice_x, slice_y = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 80),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 80)
    )

    slice_points = np.column_stack([
        slice_x.ravel(),
        slice_y.ravel(),
        np.full(slice_x.size, slice_z_value)
    ])

    slice_probabilities = model.predict_proba(
        slice_points
    )[:, virginica_index].reshape(slice_x.shape)

    slice_z = np.full_like(slice_x, slice_z_value)

    facecolors = cmap(norm(slice_probabilities))
    facecolors[..., 3] = 0.88

    ax.plot_surface(
        slice_x,
        slice_y,
        slice_z,
        facecolors=facecolors,
        shade=False,
        edgecolor="none",
        linewidth=0,
        antialiased=False
    )

    # ========================================================
    # 3. Labels and axis style
    # ========================================================

    ax.set_xlabel("Sepal width (cm)", labelpad=9)
    ax.set_ylabel("Petal length (cm)", labelpad=9)
    ax.set_zlabel("Petal width (cm)", labelpad=7)

    ax.set_title(
        "3D Probability Volume with Slice",
        pad=18,
        fontsize=12
    )

    apply_3d_axis_style(ax)

    ax.set_proj_type("ortho")
    ax.view_init(elev=25, azim=45)
    ax.set_box_aspect((1.15, 1.15, 0.9))

    # ========================================================
    # 4. Colorbar
    # ========================================================

    ax.figure.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        shrink=0.65,
        pad=0.12,
        label="P(Virginica)"
    )


def plot_probability_contours(
    axes,
    xx,
    yy,
    probabilities,
    class_names,
    X=None,
    y=None,
):
    """
    Plot three probability maps with soft filled gradients
    and visible curved contour lines.
    """

    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    # Soft colors inspired by B_model_comparison
    class_colors = [
        "#3977A8",  # Setosa
        "#D58A43",  # Versicolor
        "#45977B",  # Virginica
    ]

    # Light gradient colormap
    cmap = LinearSegmentedColormap.from_list(
        "soft_probability",
        [
            "#F8FAFB",
            "#E8EFF3",
            "#C9DCE6",
            "#91B7CC",
            "#3977A8",
        ]
    )

    levels = np.linspace(0, 1, 31)

    contour_levels = np.linspace(
        0.1, 0.9, 9
    )

    norm = Normalize(
        vmin=0,
        vmax=1
    )

    for i, ax in enumerate(axes):

        probability = probabilities[:, :, i]

        # ----------------------------------------------------
        # 1. Filled probability gradient
        # ----------------------------------------------------

        ax.contourf(
            xx,
            yy,
            probability,
            levels=levels,
            cmap=cmap,
            norm=norm,
            extend="neither",
            alpha=0.85,
        )

        # ----------------------------------------------------
        # 2. Curved probability contour lines
        # ----------------------------------------------------

        contour = ax.contour(
            xx,
            yy,
            probability,
            levels=contour_levels,
            colors="#526B78",
            linewidths=0.9,
            alpha=0.75,
        )

        ax.clabel(
            contour,
            contour.levels[::2],
            inline=True,
            fontsize=7,
            fmt="%.1f",
            colors="#465B66",
        )

        # ----------------------------------------------------
        # 3. Original Iris samples
        # ----------------------------------------------------

        if X is not None and y is not None:

            for class_id, color in enumerate(class_colors):

                mask = y == class_id

                ax.scatter(
                    X[mask, 0],
                    X[mask, 1],
                    c=color,
                    s=28,
                    edgecolors="white",
                    linewidths=0.7,
                    alpha=0.95,
                    zorder=3,
                )

        # ----------------------------------------------------
        # 4. Axis styling
        # ----------------------------------------------------

        ax.set_title(
            class_names[i].capitalize(),
            fontsize=11,
            pad=10,
        )

        ax.set_xlabel(
            "Petal length (cm)",
            fontsize=9,
        )

        ax.set_ylabel(
            "Petal width (cm)",
            fontsize=9,
        )

        ax.tick_params(
            axis="both",
            labelsize=8,
        )

        ax.grid(
            True,
            linestyle="--",
            linewidth=0.5,
            color="#FFFFFF",
            alpha=0.65,
        )

    # --------------------------------------------------------
    # 5. Shared colorbar
    # --------------------------------------------------------

    fig = axes[0].figure

    scalar_map = ScalarMappable(
        norm=norm,
        cmap=cmap,
    )

    scalar_map.set_array([])

    fig.colorbar(
        scalar_map,
        ax=list(axes),
        label="Predicted class probability",
        shrink=0.85,
        pad=0.03,
    )

    fig.suptitle(
        "Class Probability Contours",
        fontsize=14,
        fontweight="medium",
    )


# ============================================================
# Random Forest: Class-colored probability contour maps
# Only used for random_forest_probability_contours.png.
# ============================================================



def plot_random_forest_probability_contours(
    axes,
    xx,
    yy,
    probabilities,
    class_names,
    X=None,
    y=None,
):
    """
    Plot Random Forest class probabilities with
    smooth, soft background gradients.

    The original model predictions remain unchanged.
    Gaussian smoothing is only used for visualization.
    """

    from scipy.ndimage import gaussian_filter
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable

    # --------------------------------------------------------
    # 1. Class colors matching B_model_comparison
    # --------------------------------------------------------

    class_colors = [
        "#3977A8",  # Setosa
        "#D58A43",  # Versicolor
        "#45977B",  # Virginica
    ]

    # Light background to soft class-color gradients
    class_cmaps = [
        LinearSegmentedColormap.from_list(
            "setosa_gradient",
            [
                "#F8FAFC",
                "#E6EEF3",
                "#C5D8E4",
                "#8FB2C6",
                "#3977A8",
            ]
        ),

        LinearSegmentedColormap.from_list(
            "versicolor_gradient",
            [
                "#FCFAF7",
                "#F5EDE2",
                "#EBD6BC",
                "#DDB184",
                "#D58A43",
            ]
        ),

        LinearSegmentedColormap.from_list(
            "virginica_gradient",
            [
                "#F8FBF9",
                "#E7F0EA",
                "#C9DED2",
                "#99BEAA",
                "#45977B",
            ]
        ),
    ]

    norm = Normalize(vmin=0, vmax=1)

    # --------------------------------------------------------
    # 2. Draw probability backgrounds
    # --------------------------------------------------------

    for class_id, ax in enumerate(axes):

        probability = probabilities[:, :, class_id]

        # Smooth only for visual presentation.
        # This does not change the trained model or its predictions.
        smooth_probability = gaussian_filter(
            probability,
            sigma=2.0
        )

        cmap = class_cmaps[class_id]

        # Continuous-looking filled gradient
        ax.contourf(
            xx,
            yy,
            smooth_probability,
            levels=np.linspace(0, 1, 100),
            cmap=cmap,
            norm=norm,
            antialiased=True
        )

        # ----------------------------------------------------
        # 3. Original Iris samples
        # ----------------------------------------------------

        if X is not None and y is not None:

            for sample_class, color in enumerate(class_colors):

                mask = y == sample_class

                ax.scatter(
                    X[mask, 0],
                    X[mask, 1],
                    s=28,
                    color=color,
                    edgecolors="white",
                    linewidths=0.7,
                    alpha=0.95,
                    zorder=3
                )

        # ----------------------------------------------------
        # 4. Axis formatting
        # ----------------------------------------------------

        ax.set_title(
            f"P({class_names[class_id]})",
            fontsize=11,
            pad=10
        )

        ax.set_xlim(0.6, 7.3)
        ax.set_ylim(-0.1, 2.8)

        ax.set_xlabel(
            "Petal length (cm)",
            fontsize=9
        )

        ax.set_ylabel(
            "Petal width (cm)",
            fontsize=9
        )

        ax.tick_params(
            axis="both",
            labelsize=8
        )

        # Keep the gradient background clean
        ax.grid(False)

        # ----------------------------------------------------
        # 5. Individual probability colorbar
        # ----------------------------------------------------

        scalar_map = ScalarMappable(
            norm=norm,
            cmap=cmap
        )

        scalar_map.set_array([])

        colorbar = ax.figure.colorbar(
            scalar_map,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

        colorbar.set_label(
            "Probability",
            fontsize=8
        )

        colorbar.ax.tick_params(
            labelsize=7
        )

    # --------------------------------------------------------
    # 6. Figure title
    # --------------------------------------------------------

    fig = axes[0].figure

    fig.suptitle(
        "Random Forest Class Probability Contours",
        fontsize=14,
        fontweight="medium"
    )
