"""The commands that make the files of the web page."""
import json
import logging
import re
import shutil
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Final, NamedTuple

import geopandas as gpd
import pandas as pd

from cfm.counts import Passes, call_positions
from cfm.drawing import Week, write_svg
from cfm.frequency import Frequency
from cfm.furniture import day_in, written
from cfm.lettering import LabelInputs, Lettering
from cfm.poster import PosterParts
from cfm.restyle import Kinds, Restyler, band_kinds, draw_band
from cfm.ribbons import Cloth
from cfm.sheet import Sheet
from cfm.web_data import WebInputs, web_data
from cfm.web_settings import WebSettings

DATA: Final[str] = 'web.json'
PAGE: Final[str] = 'index.html'
PDF: Final[str] = 'poster.pdf'
STAMP: Final[re.Pattern[str]] = re.compile(
    r'<time data-from="(\w+)" datetime="[^"]*">[^<]*</time>',
)

logger = logging.getLogger(__name__)


class SiteError(Exception):
    """The files of the page are not all there."""


class Laid(NamedTuple):
    """A finished drawing.

    Attributes
    ----------
    file : str
        Name of its SVG.
    sheet : Sheet
        Its paper.
    cloth : Cloth
        Its lines.
    lettering : Lettering
        What is over them.
    """

    file: str
    sheet: Sheet
    cloth: Cloth
    lettering: Lettering


def write_web(
    *,
    data: Path,
    laid: Mapping[str, Laid],
    inputs: LabelInputs,
    parts: PosterParts,
    web: WebSettings,
) -> list[str]:
    """Write each drawing for each time of day, and the words of the page.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder. The files go in its
        ``out`` folder.
    laid : Mapping[str, Laid]
        The drawings by view.
    inputs : LabelInputs
        What they were made from.
    parts : PosterParts
        The words of the poster.
    web : WebSettings
        The times of day and the operators.

    Returns
    -------
    list[str]
        One text for each problem, empty when fine.
    """
    layout, out = inputs.layout, data / 'out'
    drawn = {
        route: layout.routes[pattern]
        for pattern, route in layout.tagged.items()
    }
    kinds = _all_kinds(build=data / 'build', inputs=inputs, web=web)
    for band in web.times[1:]:
        for drawing in laid.values():
            write_svg(
                root=draw_band(
                    sheet=drawing.sheet,
                    lettering=drawing.lettering,
                    styler=Restyler(
                        cloth=drawing.cloth, kinds=kinds[band.name],
                        drawn=drawn, lines=inputs.settings.lines,
                    ),
                ),
                path=out / band_file(file=drawing.file, band=band.name),
            )
    stops = inputs.tables.stops
    words, problems = web_data(
        inputs=WebInputs(
            patterns=inputs.tables.patterns,
            times=pd.read_parquet(data / 'build' / 'times.parquet'),
            names=dict(zip(stops['stop_id'], stops['name'], strict=True)),
            tagged=layout.tagged,
            drawn=drawn,
            parts=parts,
            web=web,
            kinds=kinds,
        ),
        marks={view: one.lettering.marks for view, one in laid.items()},
    )
    (out / DATA).write_text(json.dumps(
        {**words, 'week': inputs.tables.week}, ensure_ascii=False,
        separators=(',', ':'),
    ), encoding='utf-8')
    logger.info('draw: wrote %s and the other times of day', out / DATA)
    return problems


def band_file(*, file: str, band: str) -> str:
    """Name the file of a drawing at another time of day.

    Parameters
    ----------
    file : str
        Name of the drawing's SVG.
    band : str
        Name of the time of day.

    Returns
    -------
    str
        The name.
    """
    return f'{file.removesuffix(".svg")}-{band}.svg'


def _all_kinds(
    *, build: Path, inputs: LabelInputs, web: WebSettings,
) -> dict[str, Kinds]:
    """Class every route on every street at each time of day.

    Parameters
    ----------
    build : Path
        Folder of the tables.
    inputs : LabelInputs
        The settings and the tables of the drawings. Their counts are those
        of the first time.
    web : WebSettings
        The times of day.

    Returns
    -------
    dict[str, Kinds]
        The classes by time of day.
    """
    layout, counts = inputs.layout, inputs.layout.counts
    streets = gpd.read_parquet(build / 'streets.parquet')
    patterns = inputs.tables.patterns
    passes = Passes(
        chains=pd.read_parquet(build / 'chains.parquet'),
        times=pd.read_parquet(build / 'times.parquet'),
        positions=call_positions(
            steps=pd.read_parquet(build / 'steps.parquet'),
            calls=pd.read_parquet(build / 'calls.parquet'),
            patterns=patterns,
            lengths=streets.set_index('edge_id').geometry.length,
        ),
        patterns=patterns,
        routes=layout.routes,
    )
    first, *others = web.times
    return {first.name: {
        (street, route): Frequency(kind)
        for street, route, kind in zip(
            counts['street'].tolist(), counts['route'], counts['kind'],
            strict=True,
        )
    }} | {
        band.name: band_kinds(
            passes=passes, band=band, settings=inputs.settings.lines,
        )
        for band in others
    }


def run_site(*, data: Path, site: Path) -> None:
    """Copy the drawings, the poster and the words into the page's folder.

    Parameters
    ----------
    data : Path
        Folder with the files in its ``out`` folder.
    site : Path
        Folder of the page.

    Raises
    ------
    SiteError
        If a file is missing. Nothing is copied then.
    """
    out = data / 'out'
    if not (out / DATA).is_file():
        raise SiteError(f'{out / DATA} is not there; run cfm draw')
    if not (out / PDF).is_file():
        raise SiteError(f'{out / PDF} is not there; run cfm pdf')
    if not (site / PAGE).is_file():
        raise SiteError(f'{site / PAGE} is not there')
    words = json.loads((out / DATA).read_text(encoding='utf-8'))
    drawings = ('map.svg', 'centre.svg', 'station.svg', 'hospital.svg')
    files = [
        *drawings, DATA, PDF,
        *(
            band_file(file=file, band=band['name'])
            for band in words['times'][1:]
            for file in drawings
        ),
    ]
    missing = [name for name in files if not (out / name).is_file()]
    if missing:
        raise SiteError(f'{", ".join(missing)} not in {out}; run cfm draw')
    for name in files:
        shutil.copyfile(out / name, site / name)
    page = site / PAGE
    page.write_text(
        stamped(page=page.read_text(encoding='utf-8'), week=words['week']),
        encoding='utf-8',
    )
    logger.info('site: copied %d files to %s', len(files), site)


def stamped(*, page: str, week: Week) -> str:
    """Put the dates of the data on the page.

    Parameters
    ----------
    page : str
        The HTML. Each ``time`` with ``data-from`` gets the date of that
        name: ``monday``, ``feed_version`` or ``extract_time``.
    week : Week
        The week, and the versions of the data.

    Returns
    -------
    str
        The HTML. A date that the data does not have stays as it was.
    """
    days: dict[str, date | None] = {
        'monday': datetime.fromisoformat(week['monday']).date(),
        'feed_version': day_in(text=week['feed_version']),
        'extract_time': day_in(text=week['extract_time']),
    }

    def stamp(match: re.Match[str]) -> str:
        """Write one date.

        Parameters
        ----------
        match : re.Match[str]
            The element.

        Returns
        -------
        str
            The element with its date.
        """
        name = match[1]
        day = days.get(name)
        if day is None:
            return match[0]
        return (
            f'<time data-from="{name}" datetime="{day.isoformat()}">'
            f'{written(day=day)}</time>'
        )

    return STAMP.sub(stamp, page)
