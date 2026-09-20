"""Terminal-native dither primitives adapted from Dither Kit's paint model.

The browser kit paints low-resolution canvas cells with a 4x4 Bayer matrix,
orange opacity ramps, and a second bloom layer. A terminal has no alpha or blur,
so this module maps those ideas to Unicode density cells and true-color ramps.
"""

from __future__ import annotations

from rich.style import Style
from rich.text import Text
from textual.widgets import Button, Static

BAYER4: tuple[tuple[float, ...], ...] = tuple(
    tuple((value + 0.5) / 16 for value in row)
    for row in (
        (0, 8, 2, 10),
        (12, 4, 14, 6),
        (3, 11, 1, 9),
        (15, 7, 13, 5),
    )
)

ORANGE = (255, 122, 24)
ORANGE_HOT = (255, 176, 74)
_LOGO_GLYPHS: dict[str, tuple[str, ...]] = {
    "E": (
        "11111",
        "10000",
        "10000",
        "11110",
        "10000",
        "10000",
        "11111",
    ),
    "V": (
        "10001",
        "10001",
        "10001",
        "10001",
        "10001",
        "01010",
        "00100",
    ),
    "A": (
        "01110",
        "10001",
        "10001",
        "11111",
        "10001",
        "10001",
        "10001",
    ),
    "L": (
        "10000",
        "10000",
        "10000",
        "10000",
        "10000",
        "10000",
        "11111",
    ),
    "O": (
        "01110",
        "10001",
        "10001",
        "10001",
        "10001",
        "10001",
        "01110",
    ),
    "N": (
        "10001",
        "11001",
        "11001",
        "10101",
        "10011",
        "10011",
        "10001",
    ),
}


def _mix(
    start: tuple[int, int, int],
    end: tuple[int, int, int],
    amount: float,
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, amount))
    return tuple(round(a + (b - a) * t) for a, b in zip(start, end, strict=True))


def _hex(color: tuple[int, int, int]) -> str:
    return "#" + "".join(f"{channel:02x}" for channel in color)


def gradient_text(
    value: str,
    *,
    start: tuple[int, int, int] = ORANGE_HOT,
    end: tuple[int, int, int] = ORANGE,
    bold: bool = False,
) -> Text:
    """Color text one terminal cell at a time."""
    output = Text()
    denominator = max(1, len(value) - 1)
    for index, character in enumerate(value):
        output.append(
            character,
            Style(color=_hex(_mix(start, end, index / denominator)), bold=bold),
        )
    return output


class DitherLogo(Static):
    """Large Bayer-dithered Evalon wordmark for the project index."""

    DEFAULT_CSS = """
    DitherLogo {
        height: 10;
        margin: 1 1 0 1;
        background: #050301;
        color: #ff7a18;
    }
    """

    def render(self) -> Text:
        word = "EVALON"
        scale = 2
        gap = "  "
        glyph_width = len(_LOGO_GLYPHS["E"][0]) * scale
        logo_width = len(word) * glyph_width + (len(word) - 1) * len(gap)
        left = max(0, (self.size.width - logo_width) // 2)
        lines: list[Text] = []

        for row in range(7):
            line = Text(" " * left)
            logical_column = 0
            for letter_index, letter in enumerate(word):
                glyph = _LOGO_GLYPHS[letter][row]
                for pixel in glyph:
                    for _ in range(scale):
                        position = logical_column / max(1, logo_width - 1)
                        if pixel == "1":
                            density = 0.96 - position * 0.34
                            threshold = BAYER4[row & 3][logical_column & 3]
                            if density > threshold + 0.24:
                                cell = "█"
                            elif density > threshold - 0.10:
                                cell = "▓"
                            else:
                                cell = "▒"
                            color = _mix(
                                ORANGE_HOT,
                                (196, 65, 4),
                                position,
                            )
                            line.append(
                                cell,
                                style=Style(color=_hex(color), bold=True),
                            )
                        else:
                            line.append(" ")
                        logical_column += 1
                if letter_index < len(word) - 1:
                    line.append(gap)
                    logical_column += len(gap)
            lines.append(line)

        subtitle = "agent observability"
        subtitle_left = max(0, (self.size.width - len(subtitle)) // 2)
        lines.append(Text())
        label = Text(" " * subtitle_left)
        label.append_text(gradient_text(subtitle))
        lines.append(label)
        return Text("\n").join(lines)


class DitherButton(Button):
    """A terminal button that keeps Dither Kit's color and bloom vocabulary.

    All normal Textual ``Button`` keyword arguments pass through.
    """

    DEFAULT_CSS = """
    DitherButton {
        min-width: 16;
        width: auto;
        height: 3;
        margin-right: 1;
        color: #ffbd7a;
        background: #130904;
        border: tall #9a430d;
    }
    DitherButton:hover, DitherButton:focus {
        color: #fff2df;
        background: #3d1704;
        border: tall #ff7a18;
        text-style: bold;
    }
    DitherButton.-aura {
        border: tall #ff6b0b;
    }
    """

    def __init__(
        self,
        label: str,
        *,
        color: str = "orange",
        bloom: str = "off",
        **kwargs: object,
    ) -> None:
        del color
        super().__init__(f"░▒▓ {label}", **kwargs)
        self.add_class(f"-{bloom}")
