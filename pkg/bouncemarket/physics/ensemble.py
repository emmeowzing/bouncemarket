"""
Propagate measured-prefix uncertainty through bounded CPU collision forecasts.
"""

from __future__ import annotations

import math

import numpy as np

from bouncemarket.physics.engine import trace_ball
from bouncemarket.physics.observations import prefix_state
from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.physics.records import BallState
from bouncemarket.trajectories.records import Trajectory

__all__ = ["forecast_ensemble"]


def forecast_ensemble(
    trajectory: Trajectory,
    frame: int,
    parameters: PhysicsParameters,
    *,
    members: int = 16,
    frames: int = 1800,
    quantization: float = 0.1,
    process_noise: float = 0.0,
    seed: int = 7,
) -> dict[str, object]:
    """
    Forecast landing bounds and a path envelope from explicit uncertainty assumptions.

    Args:
        trajectory (Trajectory): One measured example; later positions are excluded.
        frame (int): Last observed server frame.
        parameters (PhysicsParameters): Previously fitted or explicitly selected candidate physics.
        members (int): Independent CPU traces, from two to 128.
        frames (int): Maximum future frame horizon per member.
        quantization (float): Assumed position rounding interval in pixels.
        process_noise (float): Assumed per-frame acceleration standard deviation in pixels/second squared.
        seed (int): Explicit local uncertainty generator seed.

    Returns:
        dict[str, object]: Landing probability bounds, sample counts, and 5/50/95 percent position envelopes.

    Raises:
        ValueError: If ensemble or quantization inputs are outside their supported domain.
    """
    if not 2 <= members <= 128 or not math.isfinite(quantization) or not 0 < quantization <= 10:
        raise ValueError("Use 2-128 ensemble members and a positive bounded quantization interval")
    initial = prefix_state(trajectory, frame)
    random = np.random.default_rng(seed)
    velocity_sigma = quantization / math.sqrt(12) * math.sqrt(6.5) * trajectory.fps
    traces = []
    for index in range(members):
        position_error = random.uniform(-quantization / 2, quantization / 2, size=2)
        velocity_error = random.normal(0, velocity_sigma, size=2)
        state = BallState(
            initial.x + float(position_error[0]),
            initial.y + float(position_error[1]),
            initial.vx + float(velocity_error[0]),
            initial.vy + float(velocity_error[1]),
            initial.spin,
        )
        traces.append(
            trace_ball(
                trajectory.board,
                state,
                parameters,
                frames=frames,
                fps=trajectory.fps,
                acceleration_noise=process_noise,
                seed=(seed + index) % 2**32,
            )
        )
    landed = [trace for trace in traces if trace.landed]
    right = sum(trace.states[-1].x >= trajectory.board.width / 2 for trace in landed)
    envelope = []
    for offset in range(max(len(trace.states) for trace in traces)):
        points = np.asarray([(trace.states[offset].x, trace.states[offset].y) for trace in traces if offset < len(trace.states)])
        quantiles = np.quantile(points, [0.05, 0.5, 0.95], axis=0)
        envelope.append(
            {
                "frame": frame + offset,
                "members_present": len(points),
                "x_p05_p50_p95": quantiles[:, 0].tolist(),
                "y_p05_p50_p95": quantiles[:, 1].tolist(),
            }
        )
    return {
        "observed_until_frame": frame,
        "members": members,
        "landed": len(landed),
        "probability_right_lower": right / members,
        "probability_right_upper": (right + members - len(landed)) / members,
        "assumed_quantization_pixels": quantization,
        "assumed_process_noise_acceleration": process_noise,
        "seed": seed,
        "envelope": envelope,
        "limits": (
            "Conditional on candidate physics and stated noise; hidden forces, spin, material, and solver uncertainty are not calibrated"
        ),
    }
