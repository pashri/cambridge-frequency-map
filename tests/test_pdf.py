"""Tests for the PDF of the poster."""
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from cfm.pdf import PdfError, print_poster

A1: tuple[float, float] = (594, 841)
BOX = '/MediaBox [0 0 1683.84 2384.16]'


@pytest.fixture(name='browser')
def _browser(tmp_path: Path) -> Callable[[str], list[str]]:
    """Return a way to make a stand-in for the browser.

    Parameters
    ----------
    tmp_path : Path
        A folder.

    Returns
    -------
    Callable[[str], list[str]]
        Takes what it writes as a PDF, nothing when empty, and returns the
        command.
    """
    def browser(text: str) -> list[str]:
        script = tmp_path / 'browser.py'
        script.write_text(
            'import sys\nfrom pathlib import Path\n'
            'made = next(a for a in sys.argv if "print-to-pdf=" in a)\n'
            f'if {text!r}:\n'
            f'    Path(made.partition("=")[2]).write_text({text!r})\n',
        )
        return [sys.executable, str(script)]

    return browser


@pytest.fixture(name='svg')
def _svg(tmp_path: Path) -> Path:
    """Return a small drawing.

    Parameters
    ----------
    tmp_path : Path
        A folder.

    Returns
    -------
    Path
        Its file.
    """
    path = tmp_path / 'poster.svg'
    path.write_text("<?xml version='1.0'?>\n<svg/>")
    return path


def test_print_poster(
    svg: Path, browser: Callable[[str], list[str]],
) -> None:
    """A PDF of one page of the right size is kept."""
    pdf = svg.with_suffix('.pdf')
    print_poster(
        svg=svg, pdf=pdf, size=A1, title='Map', command=browser(BOX),
    )
    assert pdf.read_text() == BOX


@pytest.mark.parametrize(
    ('text', 'problem'),
    [
        ('', 'did not write a PDF'),
        (BOX * 2, 'has 2 pages and not 1'),
        ('/MediaBox [0 0 612 792]', 'is 216 x 279 mm'),
    ],
)
def test_print_poster_wrong_pdf(
    svg: Path, browser: Callable[[str], list[str]], text: str, problem: str,
) -> None:
    """A PDF that is not as it should be is not kept."""
    pdf = svg.with_suffix('.pdf')
    with pytest.raises(PdfError, match=problem):
        print_poster(
            svg=svg, pdf=pdf, size=A1, title='Map', command=browser(text),
        )
    assert not pdf.exists()


def test_print_poster_no_browser(svg: Path) -> None:
    """Without the browser, the error says so."""
    with pytest.raises(PdfError, match='Google Chrome did not work'):
        print_poster(
            svg=svg, pdf=svg.with_suffix('.pdf'), size=A1, title='Map',
            command=['/no/such/browser'],
        )
