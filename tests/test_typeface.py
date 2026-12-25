"""Tests for measuring text."""
from pathlib import Path
from typing import Final

import pytest
from PIL import ImageFont

from cfm.typeface import WIDTHS, text_width, unknown_letters

HELVETICA: Final[Path] = Path('/System/Library/Fonts/Helvetica.ttc')


def test_text_width_adds_the_letters() -> None:
    """A text is as wide as its letters at its size."""
    assert text_width(text='13', size=2.1, bold=True) == pytest.approx(2.3352)
    assert text_width(text='Mill', size=1) == pytest.approx(1.499)


def test_text_width_unknown_letter() -> None:
    """A letter that is not in the table has a width, and is named."""
    assert text_width(text='é', size=10) == pytest.approx(6)
    assert unknown_letters(text='Café Rhŷs é') == 'éŷ'
    assert unknown_letters(text="King's Hedges (A/B)") == ''


@pytest.mark.skipif(not HELVETICA.exists(), reason='needs the Mac font')
@pytest.mark.parametrize(('bold', 'face'), [(False, 0), (True, 1)])
def test_widths_match_the_font(bold: bool, face: int) -> None:
    """The tables are those of Helvetica."""
    font = ImageFont.truetype(HELVETICA, size=1000, index=face)
    wrong = {
        letter: width
        for letter, width in WIDTHS[bold].items()
        if abs(font.getlength(letter) - width) > 2
    }
    assert not wrong
