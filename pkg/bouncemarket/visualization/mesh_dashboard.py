"""
Display causal motion vectors and explicit forecast decisions beside frozen mesh-animation evidence.
"""

from __future__ import annotations

import math
import textwrap
from typing import TYPE_CHECKING, Literal

import numpy as np
from attrs import frozen

from bouncemarket.physics.observations import prefix_state
from bouncemarket.visualization.style import theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from bouncemarket.physics.server.endpoints import EndpointForecast
    from bouncemarket.physics.server.mesh_records import MeshCellView, MeshForecast, MeshParticlePath
    from bouncemarket.trajectories.records import Trajectory
    from bouncemarket.visualization.mesh_history import LaunchHistoryForecast

__all__ = [
    "MotionFrame",
    "motion_frames",
    "draw_motion_vectors",
    "draw_mesh_cells",
    "draw_probability_history",
    "draw_landing_distribution",
    "draw_decision",
    "draw_endpoint_distribution",
    "draw_endpoint_comparison",
    "draw_sample_support",
]


@frozen
class MotionFrame:
    """
    Retain one observed-prefix motion estimate and its explicit coordinate-rounding sensitivity.

    Attributes:
        frame (int): Last observed frame, excluding future measurements.
        seconds (float): Server-frame motion time.
        x (float): Last observed horizontal center in pixels.
        y (float): Last observed vertical center in pixels, positive downward.
        vx (float): Causal three-position backward horizontal velocity in pixels/second.
        vy (float): Corresponding vertical velocity.
        ax (float): Causal three-position horizontal acceleration in pixels/second squared.
        ay (float): Corresponding vertical acceleration.
        position_radius (float): Assumed per-coordinate rounding radius in pixels.
        velocity_radius (float): Exact linear-stencil per-component sensitivity in pixels/second.
        acceleration_radius (float): Corresponding acceleration sensitivity.
    """

    frame: int
    seconds: float
    x: float
    y: float
    vx: float
    vy: float
    ax: float
    ay: float
    position_radius: float
    velocity_radius: float
    acceleration_radius: float


def motion_frames(trajectory: Trajectory, selected: tuple[int, ...], *, quantization: float = 0.1) -> tuple[MotionFrame, ...]:
    """
    Prepare causal observed-prefix vectors without using future positions for differentiation.

    Args:
        trajectory (Trajectory): Original contiguous measured round.
        selected (tuple[int, ...]): Increasing explicit display cutoffs, each with three observed positions.
        quantization (float): Full coordinate-rounding step in pixels, greater than zero through ten.

    Returns:
        tuple[MotionFrame, ...]: Frame-aligned causal values and exact three-sample stencil sensitivities.

    Raises:
        ValueError: If display cutoffs or the rounding assumption are invalid.
    """
    if (
        selected != tuple(sorted(set(selected)))
        or any(frame < 2 or frame >= len(trajectory.samples) for frame in selected)
        or not math.isfinite(quantization)
        or not 0 < quantization <= 10
    ):
        raise ValueError("Use increasing observed cutoffs and a positive bounded coordinate-rounding step")
    result = []
    for frame in selected:
        state = prefix_state(trajectory, frame)
        if state.ax is None or state.ay is None:
            raise ValueError("Causal vector display requires a three-position acceleration estimate")
        result.append(
            MotionFrame(
                frame,
                frame / trajectory.fps,
                state.x,
                state.y,
                state.vx,
                state.vy,
                state.ax,
                state.ay,
                quantization / 2,
                2 * quantization * trajectory.fps,
                2 * quantization * trajectory.fps**2,
            )
        )
    return tuple(result)


def draw_motion_vectors(axis: Axes, motion: tuple[MotionFrame, ...], index: int, *, component: Literal["velocity", "acceleration"]) -> None:
    """
    Draw a ball-centered vector and its evolving parametric component trail with physical units.

    Args:
        axis (Axes): Caller-owned radial/hodograph axes.
        motion (tuple[MotionFrame, ...]): Prepared causal estimates in display order.
        index (int): Current display index; only this prefix enters the vector trail.
        component (Literal["velocity", "acceleration"]): Physical quantity; each uses its own explicit scale and units.

    Returns:
        None: Adds a centered ball, radial guides, past parametric trail, current vector and rounding-sensitivity rectangle.

    Raises:
        ValueError: If the display index or physical component is invalid.
    """
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.ticker import MaxNLocator

    if not 0 <= index < len(motion) or component not in {"velocity", "acceleration"}:
        raise ValueError("Select a present motion frame and velocity or acceleration")
    velocity = component == "velocity"
    xs = [item.vx if velocity else item.ax for item in motion]
    ys = [item.vy if velocity else item.ay for item in motion]
    radii = [item.velocity_radius if velocity else item.acceleration_radius for item in motion]
    limit = max(1.0, max(max(abs(x), abs(y)) + radius for x, y, radius in zip(xs, ys, radii, strict=True))) * 1.12
    palette = theme()
    color = palette.colors[0 if velocity else 1]

    # Full-round limits stabilize presentation only. The visible trail and current vector contain no future sample.
    for fraction in (0.25, 0.5, 0.75, 1):
        axis.add_patch(Circle((0, 0), limit * fraction, fill=False, edgecolor=palette.grid, linewidth=0.5))
    axis.axhline(0, color=palette.grid, linewidth=0.6)
    axis.axvline(0, color=palette.grid, linewidth=0.6)
    axis.plot(xs[: index + 1], ys[: index + 1], color=color, linewidth=1.1, alpha=0.75, label="Parametric past trail")
    axis.annotate("", xy=(xs[index], ys[index]), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": color, "lw": 2})
    radius = radii[index]
    axis.add_patch(
        Rectangle(
            (xs[index] - radius, ys[index] - radius),
            2 * radius,
            2 * radius,
            facecolor=palette.colors[2],
            edgecolor=palette.colors[2],
            alpha=0.22,
            label="0.1 px rounding sensitivity",
        )
    )
    axis.scatter([0], [0], color=palette.foreground, s=32, zorder=6, label="Ball-centered origin")
    unit = "px/s" if velocity else "px/s^2"
    symbol = "v" if velocity else "a"
    axis.set(
        xlim=(-limit, limit),
        ylim=(limit, -limit),
        aspect="equal",
        xlabel=f"{symbol}x ({unit})",
        ylabel=f"{symbol}y ({unit}; downward)",
        title=f"{component.title()}: ({xs[index]:.1f}, {ys[index]:.1f}) {unit}",
    )
    # Compact tick labels preserve physical coordinates when contact acceleration spans tens of thousands of pixels per second squared.
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.ticklabel_format(axis="both", style="sci", scilimits=(-3, 3), useOffset=False)
    axis.legend(fontsize=6, loc="upper right")


def draw_mesh_cells(axis: Axes, forecast: MeshForecast, cells: tuple[MeshCellView, ...], launch_x: float) -> None:
    """
    Draw the current causal launch-interval refinement without recomputing any hypothesis.

    Args:
        axis (Axes): Caller-owned interval axes.
        forecast (MeshForecast): Current saved observed-prefix forecast.
        cells (tuple[MeshCellView, ...]): Matching saved feasible intervals.
        launch_x (float): Original rounded launch coordinate.

    Returns:
        None: Adds the original supported/unresolved cell bars.
    """
    palette = theme()
    for cell in cells:
        color = palette.colors[0] if cell.side == "left" else palette.colors[2] if cell.side == "right" else "#D9D9D9"
        axis.bar(
            (cell.lower_x + cell.upper_x) / 2,
            cell.depth + 1,
            width=max(cell.upper_x - cell.lower_x, math.ulp(cell.lower_x)),
            color=color,
            edgecolor=palette.foreground,
            linewidth=0.35,
        )
    axis.set(
        xlim=(launch_x - 0.051, launch_x + 0.051),
        xlabel="Canonical launch x (pixels)",
        ylabel="Subdivision depth + 1",
        title=f"Observed-prefix launch mesh; cells={len(cells)}",
    )


def draw_probability_history(axis: Axes, forecasts: tuple[MeshForecast, ...], *, final_seconds: float) -> None:
    """
    Draw causal conditional probability bounds separately from approximate sampled outcome fractions.

    Args:
        axis (Axes): Caller-owned probability axes.
        forecasts (tuple[MeshForecast, ...]): Saved forecasts through the current displayed cutoff only.
        final_seconds (float): Fixed presentation x-axis extent.

    Returns:
        None: Adds supported probability bounds, sampled diagnostics and unresolved mass without filling missing support.
    """
    palette = theme()
    times = [value.frame / 60 for value in forecasts]
    lower = [value.probability_right_lower if value.probability_right_lower is not None else math.nan for value in forecasts]
    upper = [value.probability_right_upper if value.probability_right_upper is not None else math.nan for value in forecasts]
    sampled = [value.sampled_right_fraction if value.sampled_right_fraction is not None else math.nan for value in forecasts]
    axis.fill_between(times, lower, upper, color=palette.colors[2], alpha=0.23, label="Conditional P(right) bounds")
    axis.plot(times, sampled, color=palette.foreground, linestyle="--", label="Sampled P(right), diagnostic")
    axis.plot(times, [value.unresolved_mass for value in forecasts], color=palette.colors[0], label="Unresolved mass")
    axis.axhline(0.5, color=palette.grid, linestyle=":")
    axis.set(
        xlim=(0, max(1, final_seconds)),
        ylim=(-0.03, 1.03),
        xlabel="Observed time (seconds)",
        ylabel="Probability / mass",
        title="Current outcome likelihood",
    )
    axis.legend(fontsize=6, loc="upper right")


def draw_landing_distribution(
    axis: Axes,
    forecast: MeshForecast,
    paths: tuple[MeshParticlePath, ...],
    width: float,
    history: LaunchHistoryForecast | None = None,
) -> None:
    """
    Compare frozen launch-conditioned outcomes with the current prefix's sampled terminal distribution.

    Args:
        axis (Axes): Caller-owned terminal-position histogram axes.
        forecast (MeshForecast): Current saved conditional landing diagnostics.
        paths (tuple[MeshParticlePath, ...]): Frozen frame-two sampled paths and their original weights.
        width (float): Board width in pixels.
        history (LaunchHistoryForecast | None): Full finer-grid prefix readout; absent for legacy adaptive-probe snapshots.

    Returns:
        None: Adds explicitly weighted outcome histograms and keeps missing conditional support visible.
    """
    from matplotlib.lines import Line2D

    palette = theme()
    prior = [(path.floor_x, path.weight) for path in paths if path.floor_x is not None]
    bins = np.linspace(0, width, 21)
    if prior:
        axis.hist(
            [item[0] for item in prior],
            bins=bins.tolist(),
            weights=[item[1] for item in prior],
            histtype="step",
            color=palette.colors[2],
            linewidth=1.3,
        )
    current = history.landings if history is not None else forecast.landing_distribution
    matching = history.matching if history is not None else forecast.consistent_starts
    if current:
        axis.hist(
            [item.x for item in current],
            bins=bins.tolist(),
            weights=[item.weight for item in current],
            histtype="step",
            color=palette.colors[0],
            linewidth=1.6,
        )
    else:
        missing = "0 matching launch samples" if matching == 0 else f"{matching} matching launch samples; no terminal landings"
        axis.text(
            0.5,
            0.75,
            f"{missing}\nCurrent-state endpoint row supplies the fallback",
            ha="center",
            fontsize=7,
            transform=axis.transAxes,
            wrap=True,
        )
    axis.axvline(width / 2, color=palette.foreground, linestyle=":")
    axis.set(
        xlim=(0, width),
        ylim=(0, 1.02),
        xlabel="Simulated terminal x (pixels)",
        ylabel="Sampled weight",
        title="Finer launch-history endpoint likelihood" if history is not None else "Launch-history endpoint likelihood",
    )
    # Fixed handles, labels and placement keep the legend stable when sampled support disappears between frames.
    axis.legend(
        handles=[
            Line2D([], [], color=palette.colors[2], linewidth=1.3, label="Initial launch endpoints"),
            Line2D([], [], color=palette.colors[0], linewidth=1.6, label="Full-prefix launch endpoints"),
        ],
        fontsize=6,
        loc="upper right",
    )


def draw_endpoint_distribution(axis: Axes, endpoint: EndpointForecast | None, width: float, *, active: bool) -> None:
    """
    Show current-state endpoint likelihood in its own row, retaining unresolved sample mass.

    Args:
        axis (Axes): Caller-owned endpoint histogram axes.
        endpoint (EndpointForecast | None): Saved causal state simulation; None means an older snapshot lacks this computation.
        width (float): Board width in pixels.
        active (bool): Whether launch-history samples are exhausted at this cutoff.

    Returns:
        None: Draws independent finite endpoint weights and an explicit fallback/source label.
    """
    from matplotlib.lines import Line2D

    palette = theme()
    if endpoint is not None:
        if endpoint.landings:
            axis.hist(
                [item.x for item in endpoint.landings],
                bins=np.linspace(0, width, 21).tolist(),
                weights=[item.weight for item in endpoint.landings],
                histtype="step",
                linewidth=1.7,
                color=palette.colors[0],
            )
        axis.text(
            0.02,
            0.95,
            f"State: {endpoint.state_method}\nLanded: {len(endpoint.landings)}/{endpoint.samples}"
            f"\nUnresolved finite mass: {endpoint.unresolved_mass:.3f}",
            transform=axis.transAxes,
            va="top",
            fontsize=7,
        )
    else:
        axis.text(
            0.5,
            0.7,
            "Current-state endpoints were not computed\nin this older saved snapshot",
            transform=axis.transAxes,
            ha="center",
            fontsize=7,
        )
    axis.axvline(width / 2, color=palette.foreground, linestyle=":")
    axis.set(
        xlim=(0, width),
        ylim=(0, 1.02),
        xlabel="Simulated terminal x (pixels)",
        ylabel="Finite sample mass",
        title="Current-state endpoint fallback" if active else "Current-state endpoint comparison",
    )
    axis.legend(
        handles=[Line2D([], [], color=palette.colors[0], linewidth=1.7, label="Current-state endpoints")],
        fontsize=6,
        loc="lower right",
    )


def draw_endpoint_comparison(
    axis: Axes,
    forecasts: tuple[MeshForecast, ...],
    endpoints: tuple[EndpointForecast, ...],
    *,
    final_seconds: float,
    launch_history: tuple[LaunchHistoryForecast, ...] = (),
) -> None:
    """
    Compare launch-history and latest-state probabilities without carrying stale launch matches forward.

    Args:
        axis (Axes): Caller-owned likelihood comparison axes.
        forecasts (tuple[MeshForecast, ...]): Saved launch-history forecasts through this cutoff.
        endpoints (tuple[EndpointForecast, ...]): Saved causal current-state forecasts through this cutoff.
        final_seconds (float): Fixed presentation extent.
        launch_history (tuple[LaunchHistoryForecast, ...]): Optional finer-grid whole-prefix values at matching cutoffs.

    Returns:
        None: Keeps launch gaps explicit while drawing the separately labeled approximate current-state likelihood.
    """
    palette = theme()
    axis.plot(
        [item.frame / 60 for item in forecasts],
        [item.probability_right if item.probability_right is not None else math.nan for item in launch_history]
        if launch_history
        else [item.sampled_right_fraction if item.sampled_right_fraction is not None else math.nan for item in forecasts],
        color=palette.colors[2],
        label="Finer launch-history grid" if launch_history else "Launch-history sample",
    )
    axis.plot(
        [item.frame / 60 for item in endpoints],
        [item.probability_right for item in endpoints],
        color=palette.colors[0],
        label="Current-state endpoints",
    )
    axis.axhline(0.5, color=palette.grid, linestyle=":")
    axis.set(
        xlim=(0, max(1, final_seconds)),
        ylim=(-0.03, 1.03),
        xlabel="Observed time (seconds)",
        ylabel="Approximate P(right)",
        title="Launch history versus current state",
    )
    axis.legend(fontsize=6, loc="upper right")


def draw_sample_support(axis: Axes, forecast: MeshForecast, point_limit: int, history: LaunchHistoryForecast | None = None) -> None:
    """
    Distinguish exhausted finite launch samples from missing observations or a proof of impossible physics.

    Args:
        axis (Axes): Caller-owned diagnostic axes.
        forecast (MeshForecast): Current full-prefix mesh evidence.
        point_limit (int): Explicit maximum cached launch simulations.
        history (LaunchHistoryForecast | None): Independent finer frozen grid, kept separate from adaptive probes and interval mass.

    Returns:
        None: Displays observed sample support, remaining interval uncertainty and numerical budget.
    """
    axis.set_axis_off()
    lines = (
        *(() if history is None else (f"Finer grid matches: {history.matching} / {history.samples}",)),
        f"Matching adaptive probes: {forecast.consistent_starts}",
        f"Simulated starts: {forecast.simulated_starts} / {point_limit}",
        f"Remaining launch intervals: {forecast.active_cells}",
        f"Unresolved interval mass: {forecast.unresolved_mass:.3f}",
        "\n".join(textwrap.wrap(forecast.status, width=42)),
        "No matches means sampled support is exhausted;\nit does not mean observations disappeared.",
    )
    axis.text(0.02, 0.98, "\n\n".join(lines), transform=axis.transAxes, va="top", fontsize=7)


def draw_decision(
    axis: Axes,
    trajectory: Trajectory,
    forecast: MeshForecast,
    motion: MotionFrame,
    endpoint: EndpointForecast | None = None,
    launch_history: LaunchHistoryForecast | None = None,
) -> dict[str, object]:
    """
    Display the current directional forecast, selected-side probability, conditional bounds and explicit action limits.

    Args:
        axis (Axes): Caller-owned textual decision axes.
        trajectory (Trajectory): Retained round, used only for the labeled retrospective close rule.
        forecast (MeshForecast): Saved current-prefix forecast; missing support remains unavailable.
        motion (MotionFrame): Current causal measured values.
        endpoint (EndpointForecast | None): Independent current-state fallback, used only when the launch sample is unavailable.
        launch_history (LaunchHistoryForecast | None): Finer launch-grid probability; absent for legacy adaptive-probe display.

    Returns:
        dict[str, object]: Displayed decision evidence for the animation receipt; no order or executable value is implied.
    """
    palette = theme()
    lower, upper = forecast.probability_right_lower, forecast.probability_right_upper
    sampled = launch_history.probability_right if launch_history is not None else forecast.sampled_right_fraction
    source = "finer launch-history grid" if launch_history is not None else "launch-history sample"
    if sampled is None and endpoint is not None:
        sampled = endpoint.probability_right
        source = "current-state endpoint fallback"
    pick = None if sampled is None else "right" if sampled >= 0.5 else "left"
    probability = None if sampled is None else sampled if pick == "right" else 1 - sampled
    bounds = None if lower is None or upper is None or pick is None else (lower, upper) if pick == "right" else (1 - upper, 1 - lower)
    robust = "right" if lower is not None and lower > 0.5 else "left" if upper is not None and upper < 0.5 else "abstain"
    close = next((max(0, sample.frame - 12) for sample in trajectory.samples if round(sample.y, 1) > trajectory.board.last_row_y), None)
    modeled_open = None if close is None else forecast.frame < close
    decision = robust if modeled_open is True else "closed" if modeled_open is False else "unavailable"
    probability_text = "unavailable" if probability is None else f"{probability:.3f} (sampled)"
    bounds_text = "unavailable" if bounds is None else f"[{bounds[0]:.3f}, {bounds[1]:.3f}]"
    axis.set_axis_off()
    lines = [
        f"t = {motion.seconds:.2f} s; frame {motion.frame}",
        f"Model pick: {pick.upper() if pick else 'UNAVAILABLE'}",
        f"P(selected outcome): {probability_text}",
        f"Source: {source}",
        f"Full-prefix bounds: {bounds_text}",
        f"Bound-based call: {decision.upper()}",
        f"Modeled market: {'OPEN' if modeled_open else 'CLOSED' if modeled_open is False else 'UNKNOWN'}",
        f"Unresolved mass: {forecast.unresolved_mass:.3f}",
        f"Position: ({motion.x:.1f}, {motion.y:.1f}) px",
        f"Velocity: ({motion.vx:.1f}, {motion.vy:.1f}) px/s",
        f"Speed: {math.hypot(motion.vx, motion.vy):.1f} px/s",
        f"Acceleration: ({motion.ax:.1f}, {motion.ay:.1f}) px/s^2",
        "Spin: unobserved; absent from published solver",
        "Actual quotes / calibration: unavailable",
        "Forecast display only; no orders",
    ]
    axis.text(
        0.02,
        0.98,
        "\n".join(lines),
        ha="left",
        va="top",
        fontsize=8,
        linespacing=1.0,
        color=palette.foreground,
        transform=axis.transAxes,
    )
    return {
        "frame": forecast.frame,
        "sampled_pick": pick,
        "sampled_selected_probability": probability,
        "probability_source": source,
        "selected_conditional_bounds": bounds,
        "bound_based_call": decision,
        "retrospective_modeled_open": modeled_open,
        "retrospective_modeled_close_frame": close,
        "unresolved_mass": forecast.unresolved_mass,
        "observed_spin": None,
    }
