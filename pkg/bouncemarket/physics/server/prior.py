"""
Partition the published launch generator's finite uniform input space exactly.
"""

from __future__ import annotations

import math

from attrs import frozen

from bouncemarket.physics.server.solver import canonical_start

__all__ = ["LaunchPrior"]

_SUPPORT = 2**53


@frozen
class LaunchPrior:
    """
    Map uniform 53-bit fractions to the server's rounded starting x.

    The probability model assumes an unknown uniform generator output. It does
    not infer the hidden PRNG state. Integer cells carry exact counts of those
    possible outputs; matching canonical endpoint starts certifies a constant
    input mapping, whereas matching endpoint landing sides does not.

    Attributes:
        width (float): Board width used by the middle-two-thirds launch rule.
    """

    width: float

    def __attrs_post_init__(self) -> None:
        """
        Validate the explicit geometric launch scale.

        Returns:
            None: Rejects invalid widths before mapping generator values.

        Raises:
            ValueError: If the width is nonfinite or nonpositive.
        """
        if not math.isfinite(self.width) or self.width <= 0:
            raise ValueError("The launch prior needs a positive finite board width")

    def start(self, key: int) -> float:
        """
        Apply the same affine and fifteen-digit launch transformations as the source.

        Args:
            key (int): One uniform fraction numerator from zero through 2**53 minus one.

        Returns:
            float: Canonical initial x corresponding to this generator output.

        Raises:
            ValueError: If the key is outside the finite launch domain.
        """
        if type(key) is not int or not 0 <= key < _SUPPORT:
            raise ValueError("A launch key must be an integer in the 53-bit generator domain")
        lower, upper = self.width / 6, self.width * 5 / 6
        return canonical_start(lower + (upper - lower) * (key / _SUPPORT))

    def _boundary(self, observed_x: float, *, strict: bool) -> int:
        """
        Locate one monotone rounded-position boundary without sampling outcomes.

        Args:
            observed_x (float): First published tenths-pixel x position.
            strict (bool): Select the first value strictly greater rather than greater-or-equal.

        Returns:
            int: Half-open domain boundary, including the exclusive support limit.
        """
        lower, upper = 0, _SUPPORT
        while lower < upper:
            middle = (lower + upper) // 2
            value = round(self.start(middle), 1)
            if value < observed_x or strict and value == observed_x:
                lower = middle + 1
            else:
                upper = middle
        return lower

    def condition(self, observed_x: float) -> tuple[int, int]:
        """
        Keep every generator output consistent with the first visible rounded x.

        Args:
            observed_x (float): Finite first-frame horizontal measurement.

        Returns:
            tuple[int, int]: Inclusive lower and exclusive upper generator keys.

        Raises:
            ValueError: If no possible launch produces this first observation.
        """
        if not math.isfinite(observed_x):
            raise ValueError("The first launch measurement must be finite")
        lower = self._boundary(observed_x, strict=False)
        upper = self._boundary(observed_x, strict=True)
        if lower == upper:
            raise ValueError("The first position is outside the published rounded launch prior")
        return lower, upper
