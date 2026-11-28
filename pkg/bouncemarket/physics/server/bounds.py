"""
Enclose floating-point arithmetic with outward-rounded intervals.
"""

from __future__ import annotations

import math

from attrs import frozen

__all__ = ["Bounds"]


@frozen
class Bounds:
    """
    Carry a closed enclosure through supported scalar arithmetic.

    Attributes:
        lower (float): Inclusive lower endpoint.
        upper (float): Inclusive upper endpoint.
    """

    lower: float
    upper: float

    def __attrs_post_init__(self) -> None:
        """
        Reject unordered or NaN endpoints before they can support a pruning decision.

        Returns:
            None: Validates the closed interval.

        Raises:
            ValueError: If endpoints are unordered or NaN.
        """
        if math.isnan(self.lower) or math.isnan(self.upper) or self.lower > self.upper:
            raise ValueError("Interval endpoints must be ordered and not NaN")

    @classmethod
    def point(cls, value: float) -> Bounds:
        """
        Retain one already rounded scalar without widening its input identity.

        Args:
            value (float): Scalar used by the fixed solver.

        Returns:
            Bounds: A zero-width initial enclosure.
        """
        return cls(value, value)

    def __add__(self, other: Bounds) -> Bounds:
        """
        Enclose addition and its final floating-point rounding.

        Args:
            other (Bounds): Right-hand operand.

        Returns:
            Bounds: Outward enclosure of all sums.
        """
        return Bounds(math.nextafter(self.lower + other.lower, -math.inf), math.nextafter(self.upper + other.upper, math.inf))

    def __sub__(self, other: Bounds) -> Bounds:
        """
        Enclose ordered subtraction.

        Args:
            other (Bounds): Right-hand operand.

        Returns:
            Bounds: Outward enclosure of all differences.
        """
        return Bounds(math.nextafter(self.lower - other.upper, -math.inf), math.nextafter(self.upper - other.lower, math.inf))

    def __neg__(self) -> Bounds:
        """
        Reverse endpoint signs without adding arithmetic error.

        Returns:
            Bounds: Exact sign reversal of the existing enclosure.
        """
        return Bounds(-self.upper, -self.lower)

    def __mul__(self, other: Bounds) -> Bounds:
        """
        Enclose all endpoint products.

        Args:
            other (Bounds): Right-hand operand.

        Returns:
            Bounds: Outward enclosure of all products.
        """
        products = (self.lower * other.lower, self.lower * other.upper, self.upper * other.lower, self.upper * other.upper)
        return Bounds(math.nextafter(min(products), -math.inf), math.nextafter(max(products), math.inf))

    def __truediv__(self, other: Bounds) -> Bounds:
        """
        Enclose division only when every denominator has the same nonzero sign.

        Args:
            other (Bounds): Denominator enclosure.

        Returns:
            Bounds: Outward enclosure of all quotients.

        Raises:
            ArithmeticError: If the denominator can be zero.
        """
        if other.lower <= 0 <= other.upper:
            raise ArithmeticError("A denominator enclosure includes zero")
        quotients = (self.lower / other.lower, self.lower / other.upper, self.upper / other.lower, self.upper / other.upper)
        return Bounds(math.nextafter(min(quotients), -math.inf), math.nextafter(max(quotients), math.inf))

    def square(self) -> Bounds:
        """
        Enclose a repeated operand's square without treating its signs as independent.

        Returns:
            Bounds: Nonnegative outward square enclosure.
        """
        squares = (self.lower * self.lower, self.upper * self.upper)
        lower = 0.0 if self.lower <= 0 <= self.upper else max(0.0, math.nextafter(min(squares), -math.inf))
        return Bounds(lower, math.nextafter(max(squares), math.inf))

    def sqrt(self) -> Bounds:
        """
        Enclose the positive square root used by the reference contact normal.

        Returns:
            Bounds: Nonnegative outward square-root enclosure.

        Raises:
            ArithmeticError: If the input is not nonnegative.
        """
        if self.lower < 0:
            raise ArithmeticError("A square-root enclosure is negative")
        return Bounds(max(0.0, math.nextafter(math.sqrt(self.lower), -math.inf)), math.nextafter(math.sqrt(self.upper), math.inf))

    def absolute(self) -> Bounds:
        """
        Enclose an absolute value while preserving a possible zero crossing.

        Returns:
            Bounds: Exact endpoint envelope of absolute values.
        """
        lower = 0.0 if self.lower <= 0 <= self.upper else min(abs(self.lower), abs(self.upper))
        return Bounds(lower, max(abs(self.lower), abs(self.upper)))
