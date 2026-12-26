"""The poster as a PDF, made with Google Chrome."""
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

CHROME: Final[tuple[str, ...]] = (
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
)
LIMIT: Final[float] = 120  # seconds
POINTS: Final[float] = 72 / 25.4  # in a millimetre
SLACK: Final[float] = 1.5  # points between the size of the page and the paper
PAGE: Final[str] = (
    '<!DOCTYPE html><meta charset="utf-8"><title>{title}</title><style>'
    '@page {{ size: {width}mm {height}mm; margin: 0 }}'
    'html, body {{ margin: 0; height: {height}mm; overflow: hidden }}'
    'svg {{ display: block; print-color-adjust: exact }}'
    '</style>{svg}'
)
BOXES: Final[re.Pattern[bytes]] = re.compile(
    rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]',
)


class PdfError(Exception):
    """The PDF cannot be made, or is not as it should be."""


def print_poster(
    *,
    svg: Path,
    pdf: Path,
    size: tuple[float, float],
    title: str,
    command: Sequence[str] = CHROME,
) -> None:
    """Print a drawing on one page of its own size.

    Parameters
    ----------
    svg : Path
        The drawing.
    pdf : Path
        Where the PDF goes.
    size : tuple[float, float]
        Width and height of the paper in mm.
    title : str
        The title of the PDF.
    command : Sequence[str]
        The browser.

    Raises
    ------
    PdfError
        If the browser is missing, fails or takes too long, or the PDF is
        not one page of the size.
    """
    with TemporaryDirectory() as folder:
        page, made = Path(folder, 'page.html'), Path(folder, 'page.pdf')
        page.write_text(PAGE.format(
            title=title, width=size[0], height=size[1],
            svg=svg.read_text(encoding='utf-8').partition('?>')[2],
        ), encoding='utf-8')
        try:
            subprocess.run(
                [
                    *command, '--headless=new', '--disable-gpu',
                    '--no-first-run', '--no-pdf-header-footer',
                    f'--user-data-dir={folder}/profile',
                    f'--print-to-pdf={made}', page.as_uri(),
                ],
                check=True, capture_output=True, timeout=LIMIT,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise PdfError(f'Google Chrome did not work: {error}') from error
        if not made.is_file():
            raise PdfError('Google Chrome did not write a PDF')
        data = made.read_bytes()
    problems = page_problems(data=data, size=size)
    if problems:
        raise PdfError(', '.join(problems))
    pdf.write_bytes(data)


def page_problems(*, data: bytes, size: tuple[float, float]) -> list[str]:
    """Compare the pages of a PDF with the paper.

    Parameters
    ----------
    data : bytes
        The PDF.
    size : tuple[float, float]
        Width and height of the paper in mm.

    Returns
    -------
    list[str]
        One problem when it does not have one page, or the page has another
        size. Empty when fine.
    """
    boxes = BOXES.findall(data)
    if len(boxes) != 1:
        return [f'the PDF has {len(boxes)} pages and not 1']
    found = [float(side) / POINTS for side in boxes[0]]
    if any(
        abs(side - wanted) > SLACK / POINTS
        for side, wanted in zip(found, size, strict=True)
    ):
        return [f'the page of the PDF is {found[0]:.0f} x {found[1]:.0f} mm']
    return []
