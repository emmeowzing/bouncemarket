"""
Compile bounded contact-network shapes with exact parameter matching across hidden depths.
"""

from __future__ import annotations

__all__ = ["contact_parameter_count", "matched_contact_architecture"]


def contact_parameter_count(widths: tuple[int, ...]) -> int:
    """
    Count dense weights and biases for two local speed inputs and one residual output.

    Args:
        widths (tuple[int, ...]): One through ten hidden widths, each one through 64 neurons.

    Returns:
        int: Exact fitted-scalar count, independent of pins, paths and timesteps.

    Raises:
        ValueError: If depth or width is outside the bounded study domain.
    """
    if not 1 <= len(widths) <= 10 or any(type(width) is not int or not 1 <= width <= 64 for width in widths):
        raise ValueError("Use one through ten contact hidden layers with one through 64 neurons each")
    return sum((left + 1) * right for left, right in zip((2, *widths), (*widths, 1), strict=True))


def matched_contact_architecture(depth: int, budget: int, *, maximum_width: int = 32) -> tuple[int, ...]:
    """
    Find a deterministic exact-capacity contact shape, preferring widths near a balanced uniform reference.

    Args:
        depth (int): Requested hidden depth, one through ten.
        budget (int): Exact total learned-scalar target, one through 1024.
        maximum_width (int): Explicit per-layer upper bound, one through 64.

    Returns:
        tuple[int, ...]: Exact-budget shape minimizing squared distance from the closest uniform width;
            equal-cost solutions use lexicographic width order.

    Raises:
        ValueError: If inputs are invalid or no exact shape exists within the declared domain.
    """
    if (
        type(depth) is not int
        or not 1 <= depth <= 10
        or type(budget) is not int
        or not 1 <= budget <= 1024
        or type(maximum_width) is not int
        or not 1 <= maximum_width <= 64
    ):
        raise ValueError("Use bounded contact depth, scalar budget and maximum width")
    reference = min(range(1, maximum_width + 1), key=lambda width: (abs(contact_parameter_count((width,) * depth) - budget), width))
    states: dict[tuple[int, int], tuple[int, tuple[int, ...]]] = {
        (width, 3 * width): ((width - reference) ** 2, (width,)) for width in range(1, maximum_width + 1) if 3 * width < budget
    }

    # The state owns the last width and used scalars. Equivalent prefixes retain only their best deterministic cost.
    for layer in range(1, depth):
        following: dict[tuple[int, int], tuple[int, tuple[int, ...]]] = {}
        remaining = depth - layer - 1
        for (previous, used), (cost, prefix) in sorted(states.items()):
            for width in range(1, maximum_width + 1):
                total = used + (previous + 1) * width
                minimum_tail = width + 1 if not remaining else width + 1 + 2 * (remaining - 1) + 2
                if total + minimum_tail > budget:
                    continue
                key = (width, total)
                candidate = (cost + (width - reference) ** 2, (*prefix, width))
                if key not in following or candidate < following[key]:
                    following[key] = candidate
        states = following
    complete = [value for (width, used), value in states.items() if used + width + 1 == budget]
    if not complete:
        raise ValueError("No exact contact architecture satisfies this depth, capacity and width bound")
    return min(complete)[1]
