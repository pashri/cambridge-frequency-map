"""How wide a text is in Helvetica, or in Arial, which is as wide."""
from collections.abc import Mapping
from string import ascii_letters, digits
from typing import Final

REGULAR: Final[tuple[int, ...]] = (
    556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833,  # a-m
    556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500,  # n-z
    667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833,  # A-M
    722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611,  # N-Z
)
BOLD: Final[tuple[int, ...]] = (
    556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889,  # a-m
    611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500,  # n-z
    722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833,  # A-M
    722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611,  # N-Z
)
DIGIT: Final[int] = 556
SIGNS: Final[str] = " '&-.,()/–:;·©"
WIDTHS: Final[Mapping[bool, Mapping[str, int]]] = {  # thousandths of the
    # size, by whether the type is bold; the italic is as wide as the regular
    bold: {
        **dict(zip(ascii_letters, letters, strict=True)),
        **dict.fromkeys(digits, DIGIT),
        **dict(zip(SIGNS, signs, strict=True)),
    }
    for bold, letters, signs in (
        (False, REGULAR, (
            278, 191, 667, 333, 278, 278, 333, 333, 278, 556, 278, 278, 278,
            737,
        )),
        (True, BOLD, (
            278, 238, 722, 333, 278, 278, 333, 333, 278, 556, 333, 333, 278,
            737,
        )),
    )
}
UNKNOWN: Final[int] = 600  # thousandths of the size


def text_width(*, text: str, size: float, bold: bool = False) -> float:
    """Measure a text on one line.

    Parameters
    ----------
    text : str
        The text.
    size : float
        Size of the type.
    bold : bool
        Whether it is bold.

    Returns
    -------
    float
        Its width, in the unit of the size.
    """
    widths = WIDTHS[bold]
    return sum(widths.get(letter, UNKNOWN) for letter in text) * size / 1000


def unknown_letters(*, text: str) -> str:
    """Find the letters whose width is a guess.

    Parameters
    ----------
    text : str
        The text.

    Returns
    -------
    str
        Each of them once, sorted. Empty when fine.
    """
    return ''.join(sorted(set(text) - WIDTHS[False].keys()))
