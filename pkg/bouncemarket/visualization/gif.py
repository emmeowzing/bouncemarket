"""
Encode owned scientific frames with explicit GIF timing and bounded local cleanup.
"""

from __future__ import annotations

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from attrs import define, field

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.figure import Figure
    from PIL.Image import Image

__all__ = ["TimedGifWriter"]


@define
class TimedGifWriter:
    """
    Own rendered frames and encode their physical-time-derived display duration.

    Attributes:
        duration_ms (int | tuple[int, ...]): Positive frame durations in milliseconds, quantized to ten milliseconds.
        frames (list[Image]): Owned frame buffers, closed at the end of saving or on failure.
    """

    duration_ms: int | tuple[int, ...]
    frames: list[Image] = field(factory=list, init=False, repr=False)
    _figure: Figure | None = field(default=None, init=False, repr=False)

    @contextmanager
    def saving(self, figure: Figure, path: str, *, dpi: int = 85) -> Iterator[None]:
        """
        Encode a newly owned GIF only after all plot frames have rendered successfully.

        Args:
            figure (Figure): Caller-owned scientific figure, restored to its original DPI afterward.
            path (str): Exclusive new GIF destination.
            dpi (int): Positive raster resolution.

        Yields:
            None: Permits calls to grab_frame within the saving context.

        Raises:
            ValueError: If timing, output ownership or frame inventory is invalid.
        """
        durations = (self.duration_ms,) if isinstance(self.duration_ms, int) else self.duration_ms
        if not durations or any(value < 10 or value % 10 for value in durations) or dpi < 1 or Path(path).exists():
            raise ValueError("Use an unused GIF path and positive ten-millisecond frame durations")
        previous_dpi = figure.dpi
        self._figure = figure
        figure.set_dpi(dpi)
        try:
            yield
            if not self.frames:
                raise ValueError("GIF output requires at least one rendered frame")
            if not isinstance(self.duration_ms, int) and len(self.duration_ms) != len(self.frames):
                raise ValueError("Variable GIF durations must match the rendered frame count")
            # Pillow's documented GIF encoder accepts exact millisecond durations, avoiding integer-FPS rounding.
            with Path(path).open("xb") as stream:
                self.frames[0].save(
                    stream, format="GIF", save_all=True, append_images=self.frames[1:], duration=self.duration_ms, loop=0, disposal=2
                )
        finally:
            for image in self.frames:
                image.close()
            self.frames.clear()
            self._figure = None
            figure.set_dpi(previous_dpi)

    def grab_frame(self, *, facecolor: str = "white") -> None:
        """
        Capture one fully rendered scientific frame through public Agg and Pillow APIs.

        Args:
            facecolor (str): Explicit figure background, white for maintained studies.

        Returns:
            None: Appends an owned RGB frame without reopening an artifact from disk.

        Raises:
            ValueError: If called outside the saving context.
        """
        from PIL import Image

        if self._figure is None:
            raise ValueError("Capture GIF frames inside the saving context")
        self._figure.set_facecolor(facecolor)
        with BytesIO() as buffer:
            # Read dimensions from the actual raster: savefig may otherwise use the figure's original DPI.
            self._figure.savefig(buffer, format="png", dpi=self._figure.dpi, facecolor=facecolor)
            buffer.seek(0)
            with Image.open(buffer) as raster:
                frame = raster.convert("RGB")
        self.frames.append(frame)
