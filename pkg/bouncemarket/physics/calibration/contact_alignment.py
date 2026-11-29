"""
Retain position and velocity correlation when aligning rounded finite-frame observations to native-step physics.
"""

from __future__ import annotations

import math

from attrs import frozen

__all__ = ["AxisState", "feasible_axis_states"]


@frozen
class AxisState:
    """
    Represent one supported latest position and native-step velocity on a physical axis.

    Attributes:
        position (float): Latest unrounded coordinate in pixels.
        velocity (float): Native-step velocity at that same instant, in pixels per second.
    """

    position: float
    velocity: float


def _clip_polygon(polygon: tuple[AxisState, ...], position: float, velocity: float, upper: float) -> tuple[AxisState, ...]:
    """
    Intersect a convex state polygon with one closed linear observation constraint.

    Args:
        polygon (tuple[AxisState, ...]): Ordered owned vertices, retained caller-owned.
        position (float): Position coefficient in the constraint.
        velocity (float): Velocity coefficient in the constraint.
        upper (float): Inclusive affine upper bound.

    Returns:
        tuple[AxisState, ...]: Ordered retained/intersection vertices, empty when observations contradict this motion model.
    """
    if not polygon:
        return ()
    result = []
    previous = polygon[-1]
    previous_value = position * previous.position + velocity * previous.velocity - upper

    # Retain each inside vertex and every boundary crossing so position/velocity correlation survives clipping.
    for current in polygon:
        current_value = position * current.position + velocity * current.velocity - upper
        if (previous_value <= 0) != (current_value <= 0):
            fraction = previous_value / (previous_value - current_value)
            result.append(
                AxisState(
                    previous.position + fraction * (current.position - previous.position),
                    previous.velocity + fraction * (current.velocity - previous.velocity),
                )
            )
        if current_value <= 0:
            result.append(current)
        previous, previous_value = current, current_value
    return tuple(dict.fromkeys(result))


def feasible_axis_states(
    values: tuple[float, float, float],
    *,
    fps: float = 60,
    acceleration: float = 0,
    quantization: float = 0.1,
    native_hz: int = 240,
) -> tuple[AxisState, ...]:
    """
    Recover the joint latest-position/native-velocity polygon from three consecutive rounded positions in free flight.

    Args:
        values (tuple[float, float, float]): Consecutive oldest-to-latest coordinates on one axis.
        fps (float): Observed position cadence in hertz; it must divide the native step rate.
        acceleration (float): Constant physical acceleration in pixels per second squared.
        quantization (float): Full coordinate-rounding step; each observation has half this radius.
        native_hz (int): Semi-implicit native integration cadence in hertz.

    Returns:
        tuple[AxisState, ...]: Convex feasible-region vertices; no supported state is invented for contradictory observations.
            These are state constraints, not a probability distribution or an enclosure of intervening contacts.

    Raises:
        ValueError: If explicit units, cadence, coordinate bounds or rounding assumptions are invalid.
    """
    if (
        len(values) != 3
        or any(not math.isfinite(value) or abs(value) > 1000000 for value in values)
        or not math.isfinite(fps)
        or not 1 <= fps <= 240
        or type(native_hz) is not int
        or not 1 <= native_hz <= 1000
        or native_hz % fps != 0
        or not math.isfinite(acceleration)
        or abs(acceleration) > 1000
        or not math.isfinite(quantization)
        or not 0 < quantization <= 10
    ):
        raise ValueError("Use three finite bounded coordinates, compatible cadences and explicit physical/rounding assumptions")
    dt, step = 1 / fps, 1 / native_hz
    radius = quantization / 2 + 8 * math.ulp(max(1, *(abs(value) for value in values)))

    # A position secant is offset from the native velocity by half a kick step; the last position and velocity stay correlated.
    center_velocity = (values[2] - values[0]) / (2 * dt) + acceleration * (dt - step / 2)
    velocity_radius = radius / dt
    polygon = tuple(
        AxisState(values[2] + dx * radius, center_velocity + dv * velocity_radius) for dx, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    )
    for coordinate, time in zip(values, (-2 * dt, -dt, 0.0), strict=True):
        free_coordinate = coordinate - 0.5 * acceleration * time * (time + step)
        polygon = _clip_polygon(polygon, 1, time, free_coordinate + radius)
        polygon = _clip_polygon(polygon, -1, -time, -free_coordinate + radius)
    return polygon
