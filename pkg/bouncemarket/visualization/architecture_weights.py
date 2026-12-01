"""
Render complete dense connection matrices and readable neuron-count layouts.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from attrs import frozen

if TYPE_CHECKING:
    from bouncemarket.studies.architectures import ArchitectureReport

__all__ = ["WeightModel", "render_architecture_weights", "render_weight_models"]


@frozen
class WeightModel:
    """
    Bind a weight visualization to one exact portable classifier without inventing a study-family membership.

    Attributes:
        method (str): Reviewed display and filename identity.
        seed (int): Retained initialization seed.
        model (str): Owned root-relative portable model path.
        sha256 (str): Exact expected artifact digest.
        hidden_layers (tuple[int, ...]): Declared hidden widths.
        input_basis (Literal["affine", "local-rbf"]): Declared first-layer parameter semantics.
        training_device (str): Actual original fitting backend.
        training_dtype (str): Actual original fitting precision.
    """

    method: str
    seed: int
    model: str
    sha256: str
    hidden_layers: tuple[int, ...]
    input_basis: Literal["affine", "local-rbf"]
    training_device: str
    training_dtype: str

    def __attrs_post_init__(self) -> None:
        """
        Keep model labels safe for filenames and preserve declared finite parameter semantics.

        Returns:
            None: Validates the immutable rendering input before filesystem effects.

        Raises:
            ValueError: If a label, digest, seed, shape or fitting metadata is unsupported.
        """
        if (
            re.fullmatch(r"[a-z][a-z0-9-]{0,63}", self.method) is None
            or type(self.seed) is not int
            or not 0 <= self.seed <= 2**32 - 2
            or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None
            or not self.hidden_layers
            or any(type(width) is not int or not 1 <= width <= 512 for width in self.hidden_layers)
            or self.input_basis not in {"affine", "local-rbf"}
            or self.training_device not in {"cpu", "mps", "cuda"}
            or self.training_dtype != "torch.float32"
        ):
            raise ValueError("Weight views require safe labels and exact supported model metadata")


def render_architecture_weights(report: ArchitectureReport, output: Path, *, model_source: Path | None = None) -> dict[str, str]:
    """
    Plot every retained connection and bias without fitting or sampling edges.

    Invalid model or path bindings propagate from the shared weight renderer.

    Args:
        report (ArchitectureReport): Validated design and exact model bindings.
        output (Path): Study root containing the report's immutable portable models.
        model_source (Path | None): Existing model root for saved-data rendering to a separate destination.

    Returns:
        dict[str, str]: Complete matrix and layout figure bindings.

    """
    models = tuple(
        WeightModel(
            run.method,
            run.seed,
            run.model,
            run.sha256,
            next(method.hidden_layers for method in report.methods if method.name == run.method),
            next(method.input_basis for method in report.methods if method.name == run.method),
            run.training_device,
            run.training_dtype,
        )
        for run in report.runs
    )
    return render_weight_models(models, output, model_source=model_source if model_source is not None else output)


def render_weight_models(models: tuple[WeightModel, ...], output: Path, *, model_source: Path) -> dict[str, str]:
    """
    Render complete parameter matrices and neuron layouts from explicitly bound saved models.

    Args:
        models (tuple[WeightModel, ...]): Reviewed model identities and exact parameter semantics.
        output (Path): Existing destination for new plots.
        model_source (Path): Owned root containing each retained portable artifact.

    Returns:
        dict[str, str]: Published matrix, optional Gaussian and layout plot digests; no fitting occurs.

    Raises:
        ValueError: If any artifact crosses its root or differs from its declared digest or shape.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    from matplotlib.patches import Circle

    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.receptive_fields import LOG_WIDTH_MAX, LOG_WIDTH_MIN
    from bouncemarket.studies.stochastic.storage import owned_path
    from bouncemarket.visualization.style import save_figure

    if not models:
        raise ValueError("Weight views require at least one retained model")

    # One global signed scale allows comparison across layers and methods; zero is exactly white.
    colors = LinearSegmentedColormap.from_list("accessible-signed", ("#C44A11", "#FFFFFF", "#0072B2"), N=257)
    retained = []
    artifacts = {}
    for run in models:
        path = owned_path(model_source, run.model)
        if hashlib.sha256(path.read_bytes()).hexdigest() != run.sha256:
            raise ValueError("Architecture weight model digest differs from retained evidence")
        model, _ = load_model(path, device="cpu")
        if model.network.hidden_layers != run.hidden_layers or model.network.input_basis != run.input_basis:
            raise ValueError("Architecture weight model shape differs from the declared method")
        layer_weights = [model.hidden_weight, *model.additional_weights, model.output_weight]
        biases = [model.hidden_bias, *model.additional_biases, model.output_bias]
        if model.network.input_basis == "local-rbf":
            # Gaussian centers and radii are spatial parameters, not signed dense connections.
            centers = model.hidden_weight.detach().numpy().T
            radii = np.exp(np.clip(model.hidden_bias.detach().numpy(), LOG_WIDTH_MIN, LOG_WIDTH_MAX))
            field_figure, field_axis = plt.subplots(figsize=(8, 9.5))
            field_figure.subplots_adjust(left=0.12, right=0.88, bottom=0.24, top=0.88)
            field_figure.suptitle(
                "Learned local receptive fields\nWhere do the 267 overlapping Gaussian fields respond to position?", fontsize=14
            )
            for center, radius in zip(centers, radii, strict=True):
                field_axis.add_patch(Circle(center, float(radius), fill=False, edgecolor="#0072B2", alpha=0.08, linewidth=0.5))
            points = field_axis.scatter(centers[:, 0], centers[:, 1], c=radii, cmap="Blues", s=16, edgecolors="#333333", linewidths=0.2)
            field_axis.set(
                xlabel="Normalized x / board width",
                ylabel="Normalized y / board height (downward)",
                xlim=(min(0, float(centers[:, 0].min())) - 0.02, max(1, float(centers[:, 0].max())) + 0.02),
                ylim=(max(1, float(centers[:, 1].max())) + 0.02, min(0, float(centers[:, 1].min())) - 0.02),
                aspect="equal",
            )
            # An inset is measured against the actual square axes, keeping the centered legend exactly half its width.
            field_legend = field_axis.inset_axes((0.25, -0.19, 0.5, 0.03))
            colorbar = field_figure.colorbar(points, cax=field_legend, orientation="horizontal")
            colorbar.set_label("Gaussian radius (normalized coordinates)", fontsize=9)
            colorbar.ax.tick_params(labelsize=8)
            name = f"receptive-fields-{run.seed}.png"
            artifacts[name] = save_figure(field_figure, output / name)
            layer_weights, biases = layer_weights[1:], biases[1:]
        retained.append(
            (
                run,
                model,
                tuple(
                    np.column_stack((matrix.detach().numpy().T, bias.detach().numpy()))
                    for matrix, bias in zip(layer_weights, biases, strict=True)
                ),
            )
        )
    maximum = max(float(np.max(np.abs(matrix))) for _, _, matrices in retained for matrix in matrices)
    norm = SymLogNorm(linthresh=max(maximum / 100, 1e-6), vmin=-max(maximum, 1e-6), vmax=max(maximum, 1e-6))
    for run, model, matrices in retained:
        widths = model.layer_widths[1:] if model.network.input_basis == "local-rbf" else model.layer_widths
        columns = min(3, len(matrices))
        rows = math.ceil(len(matrices) / columns)
        figure = plt.figure(figsize=(5 * columns, 3.5 * rows + 2))
        grid = figure.add_gridspec(rows, columns * 2, left=0.08, right=0.92, bottom=0.23, top=0.80, hspace=0.65, wspace=0.8)
        figure.suptitle(
            f"{run.method}: every learned connection and bias\nHow are signed weights distributed across the retained layers?",
            fontsize=15,
        )
        for index, matrix in enumerate(matrices):
            row, column = divmod(index, columns)
            row_size = min(columns, len(matrices) - row * columns)
            # Half-column grid units center incomplete rows without reserving an invisible trailing panel.
            start = 2 * column + columns - row_size
            axis = figure.add_subplot(grid[row, start : start + 2])
            artist = axis.imshow(matrix, cmap=colors, norm=norm, aspect="auto", interpolation="nearest")
            axis.axvline(matrix.shape[1] - 1.5, color="#333333", linestyle="--", linewidth=0.8)
            axis.set(
                title=f"Layer {index + 1}: {widths[index]} to {widths[index + 1]} neurons",
                xlabel="Source neuron index; final column = bias",
                ylabel="Destination neuron index",
            )
            axis.set_xticks([0, matrix.shape[1] - 1], ["0", "bias"])
            if matrix.shape[0] == 1:
                axis.set_yticks([0])
        legend_axis = figure.add_axes((0.29, 0.08, 0.42, 0.025))
        colorbar = figure.colorbar(artist, cax=legend_axis, orientation="horizontal")
        colorbar.set_label("Signed value: orange negative, white zero, blue positive", fontsize=9)
        colorbar.ax.tick_params(labelsize=8)
        name = f"weights-{run.method}-{run.seed}.png"
        artifacts[name] = save_figure(figure, output / name)
    figure, axes = plt.subplots(len(retained), 1, figsize=(15, 3 * len(retained) + 1), squeeze=False, layout="constrained")
    figure.suptitle("Classifier neuron layouts\nHow many neurons and dense connections does each architecture retain?", fontsize=15)
    for axis, (run, model, _) in zip(axes.flat, retained, strict=True):
        widths = model.layer_widths
        for index, width in enumerate(widths):
            # Every neuron is represented; matrices provide the complete readable edge values.
            axis.scatter(np.full(width, index), np.linspace(-1, 1, width) if width > 1 else [0], s=4, color="#0072B2")
            axis.text(index, 1.15, str(width), ha="center", fontsize=11)
            if index:
                axis.annotate("", (index - 0.08, 0), (index - 0.92, 0), arrowprops={"arrowstyle": "->", "color": "#777777"})
                label = (
                    f"{width} local fields\ncenters + widths"
                    if index == 1 and model.network.input_basis == "local-rbf"
                    else f"{widths[index - 1] * width:,}\nedges"
                )
                axis.text(index - 0.5, -1.3, label, ha="center", fontsize=8)
        axis.set(
            title=f"{run.method}, seed {run.seed}; {run.training_device}, {run.training_dtype}",
            xlim=(-0.4, len(widths) - 0.6),
            ylim=(-1.8, 1.5),
        )
        axis.axis("off")
    name = "architecture-layout.png"
    artifacts[name] = save_figure(figure, output / name)
    return artifacts
