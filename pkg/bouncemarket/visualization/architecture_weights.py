"""
Render complete dense connection matrices and readable neuron-count layouts.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bouncemarket.studies.architectures import ArchitectureReport

__all__ = ["render_architecture_weights"]


def render_architecture_weights(report: ArchitectureReport, output: Path, *, model_source: Path | None = None) -> dict[str, str]:
    """
    Plot every retained connection and bias without fitting or sampling edges.

    Args:
        report (ArchitectureReport): Validated design and exact model bindings.
        output (Path): Study root containing the report's immutable portable models.
        model_source (Path | None): Existing model root for saved-data rendering to a separate destination.

    Returns:
        dict[str, str]: Complete matrix and layout figure bindings.

    Raises:
        ValueError: If a model's bytes or shape differ from the saved study.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    from matplotlib.patches import Circle

    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.receptive_fields import LOG_WIDTH_MAX, LOG_WIDTH_MIN
    from bouncemarket.visualization.style import save_figure

    # One global signed scale allows comparison across layers and methods; zero is exactly white.
    colors = LinearSegmentedColormap.from_list("accessible-signed", ("#C44A11", "#FFFFFF", "#0072B2"), N=257)
    retained = []
    artifacts = {}
    for run in report.runs:
        path = (model_source if model_source is not None else output) / run.model
        if hashlib.sha256(path.read_bytes()).hexdigest() != run.sha256:
            raise ValueError("Architecture weight model digest differs from retained evidence")
        model, _ = load_model(path, device="cpu")
        declared = next(method for method in report.methods if method.name == run.method)
        if model.network.hidden_layers != declared.hidden_layers or model.network.input_basis != declared.input_basis:
            raise ValueError("Architecture weight model shape differs from the declared method")
        layer_weights = [model.hidden_weight, *model.additional_weights, model.output_weight]
        biases = [model.hidden_bias, *model.additional_biases, model.output_bias]
        if model.network.input_basis == "local-rbf":
            # Gaussian centers and radii are spatial parameters, not signed dense connections.
            centers = model.hidden_weight.detach().numpy().T
            radii = np.exp(np.clip(model.hidden_bias.detach().numpy(), LOG_WIDTH_MIN, LOG_WIDTH_MAX))
            field_figure, field_axis = plt.subplots(figsize=(8, 8), layout="constrained")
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
            field_figure.colorbar(points, ax=field_axis, label="Gaussian radius in normalized feature coordinates")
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
        rows = math.ceil(len(matrices) / 3)
        figure, axes = plt.subplots(rows, 3, figsize=(15, 3.5 * rows + 1.5), squeeze=False, layout="constrained")
        figure.suptitle(
            f"{run.method}: every learned connection and bias\nHow are signed weights distributed across the retained layers?",
            fontsize=15,
        )
        for index, axis in enumerate(axes.flat):
            if index >= len(matrices):
                axis.set_visible(False)
                continue
            matrix = matrices[index]
            artist = axis.imshow(matrix, cmap=colors, norm=norm, aspect="auto", interpolation="nearest")
            axis.axvline(matrix.shape[1] - 1.5, color="#333333", linestyle="--", linewidth=0.8)
            axis.set(
                title=f"Layer {index + 1}: {widths[index]} to {widths[index + 1]} neurons",
                xlabel="Source neuron index; final column = bias",
                ylabel="Destination neuron index",
            )
            axis.set_xticks([0, matrix.shape[1] - 1], ["0", "bias"])
        figure.colorbar(
            artist,
            ax=[axis for axis in axes.flat if axis.get_visible()],
            label="Signed value: orange negative, white zero, blue positive",
            shrink=0.7,
        )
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
