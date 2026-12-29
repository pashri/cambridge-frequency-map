"""The commands that draw the map, its insets and the poster."""
import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

import geopandas as gpd
import pandas as pd

from cfm.corrections import Corrections, SharedRoute, load_corrections
from cfm.counts import route_keys, tag_routes
from cfm.cover import Cover
from cfm.drawing import load_drawable, write_svg
from cfm.exits import load_places
from cfm.label_settings import load_labels
from cfm.landmarks import with_landmarks
from cfm.lettering import LabelInputs, Lettering, letter_view
from cfm.linework import draw_map
from cfm.network import chains_from, load_network
from cfm.pdf import PdfError, print_poster
from cfm.plan import LayoutTables, View, plan_view, views
from cfm.poster import draw_poster
from cfm.poster_parts import poster_parts
from cfm.poster_settings import load_poster
from cfm.railway import track_lines
from cfm.ribbons import Cloth
from cfm.settings import load_settings
from cfm.signs import make_signs, sign_problems
from cfm.sources import gtfs_problems
from cfm.station_notes import draw_notes, main_rows, note_rows, place_notes
from cfm.street_names import street_names
from cfm.trains import count_trains, load_train_names
from cfm.web_settings import load_web
from cfm.web_stage import Laid, write_web

DRAWINGS: Final[dict[str, str]] = {  # files by view
    'main': 'map.svg',
    'centre': 'centre.svg',
    'station': 'station.svg',
    'hospital': 'hospital.svg',
}
POSTER: Final[str] = 'poster.svg'

logger = logging.getLogger(__name__)


def run_draw(*, data: Path, config: Path) -> None:
    """Draw the map, its insets, the poster and what the web page needs.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder. The drawings go in
        its ``out`` folder.
    config : Path
        Folder of the map's settings and the corrections.
    """
    inputs, corrections = drawing_inputs(data=data, config=config)
    web = load_web(
        path=config / 'web.toml', band=inputs.settings.lines.band,
    )
    out = data / 'out'
    for old in (out / POSTER, (out / POSTER).with_suffix('.pdf')):
        old.unlink(missing_ok=True)
    drawings, laid = {}, {}
    for drawing in drawings_of(inputs=inputs, corrections=corrections):
        name = DRAWINGS[drawing.view.name]
        write_svg(root=drawing.root, path=out / name)
        logger.info('draw: wrote %s', out / name)
        drawings[drawing.view.name] = drawing.view.sheet, drawing.root
        laid[drawing.view.name] = Laid(
            name, drawing.view.sheet, drawing.cloth, drawing.lettering,
        )
    parts, problems = poster_parts(
        inputs=inputs,
        times=pd.read_parquet(data / 'build' / 'times.parquet'),
        words=load_poster(path=config / 'poster.toml'),
    )
    poster = draw_poster(drawings=drawings, parts=parts)
    write_svg(root=poster[0], path=out / POSTER)
    logger.info('draw: wrote %s', out / POSTER)
    problems += poster[1] + write_web(
        data=data, laid=laid, inputs=inputs, parts=parts, web=web,
    )
    for problem in problems:
        logger.warning('%s', problem)


def run_pdf(*, data: Path, config: Path) -> None:
    """Print the poster that was drawn last.

    Parameters
    ----------
    data : Path
        Folder with the poster in its ``out`` folder. The PDF goes beside
        it.
    config : Path
        Folder of the map's settings.

    Raises
    ------
    PdfError
        If there is no poster.
    """
    svg = data / 'out' / POSTER
    if not svg.is_file():
        raise PdfError(f'{svg} is not there; run cfm draw')
    sheet = load_settings(path=config / 'map.toml').sheet
    print_poster(
        svg=svg,
        pdf=svg.with_suffix('.pdf'),
        size=(sheet.width, sheet.height),
        title=load_poster(path=config / 'poster.toml').title,
    )
    logger.info('pdf: wrote %s', svg.with_suffix('.pdf'))


def run_trains(*, data: Path, config: Path, feed: Path) -> int:
    """Draw the map and its insets with the trains an hour at each station.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder. The drawings go in
        the ``private`` folder of its ``out`` folder.
    config : Path
        Folder of the map's settings and the corrections.
    feed : Path
        The rail timetable.

    Returns
    -------
    int
        1 when the timetable cannot be used, and 0 otherwise.
    """
    problems = (
        gtfs_problems(path=feed) if feed.is_file()
        else [f'{feed} is not a file']
    )
    if problems:
        logger.error('trains: %s', ', '.join(problems))
        return 1
    names = load_train_names(path=config / 'trains.toml')
    week = json.loads((data / 'build' / 'week.json').read_text('utf-8'))
    trains = count_trains(
        feed=feed,
        monday=date.fromisoformat(week['monday']),
        band=load_settings(path=config / 'map.toml').lines.band,
        codes=list(names.stations.values()),
    )
    if trains.empty:
        logger.error('trains: none in the week of %s', week['monday'])
        return 1
    rows = {
        station: note_rows(trains=trains, code=code, ends=names.ends)
        for station, code in names.stations.items()
    }
    insets = load_settings(path=config / 'map.toml').insets
    on_main = main_rows(
        rows=rows,
        places=gpd.read_parquet(data / 'build' / 'places.parquet'),
        insets=(insets.centre, insets.station, insets.hospital),
    )
    inputs, corrections = drawing_inputs(data=data, config=config)
    for drawing in drawings_of(inputs=inputs, corrections=corrections):
        draw_notes(parent=drawing.root, notes=place_notes(
            sheet=drawing.view.sheet, cover=drawing.cover,
            lettering=drawing.lettering,
            rows=on_main if drawing.view.name == 'main' else rows,
        ))
        path = data / 'out' / 'private' / DRAWINGS[drawing.view.name]
        write_svg(root=drawing.root, path=path)
        logger.info('trains: wrote %s', path)
    return 0


@dataclass(frozen=True, kw_only=True)
class Drawing:
    """A drawing that is not written yet.

    Attributes
    ----------
    view : View
        What it shows.
    root : Element
        The root of its SVG.
    cloth : Cloth
        Its lines.
    lettering : Lettering
        What is over its lines.
    cover : Cover
        What a label would hide.
    """

    view: View
    root: Element
    cloth: Cloth
    lettering: Lettering
    cover: Cover


def drawing_inputs(
    *, data: Path, config: Path,
) -> tuple[LabelInputs, Corrections]:
    """Load everything that the drawings need.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder.
    config : Path
        Folder of the map's settings and the corrections.

    Returns
    -------
    tuple[LabelInputs, Corrections]
        The settings and the tables, and the corrections of the layout.
    """
    corrections = load_corrections(path=config / 'layout.toml')
    return _label_inputs(
        data=data, config=config, shared=corrections.shared,
    ), corrections


def drawings_of(
    *, inputs: LabelInputs, corrections: Corrections,
) -> Iterator[Drawing]:
    """Make the map and its insets, and log their problems.

    Parameters
    ----------
    inputs : LabelInputs
        The settings and the tables.
    corrections : Corrections
        The corrections of the layout.

    Yields
    ------
    Drawing
        Each drawing.
    """
    settings = inputs.settings
    for problem in sign_problems(
        signs=inputs.signs, settings=inputs.labels.tags,
    ):
        logger.warning('%s', problem)
    for view in views(settings=settings):
        cloth, problems = plan_view(
            view=view,
            tables=inputs.layout,
            corrections=corrections,
            settings=settings,
        )
        lettering, unplaced = letter_view(
            view=view, cloth=cloth, inputs=inputs,
        )
        for problem in problems + unplaced:
            logger.warning('%s', problem)
        root = draw_map(
            sheet=view.sheet,
            tables=inputs.tables,
            cloth=cloth,
            settings=settings.lines,
            lettering=lettering,
            railway=inputs.railway,
        )
        yield Drawing(
            view=view, root=root, cloth=cloth, lettering=lettering,
            cover=Cover(
                sheet=view.sheet, cloth=cloth, marks=lettering.marks,
                railway=inputs.railway,
            ),
        )


def _label_inputs(
    *, data: Path, config: Path, shared: Sequence[SharedRoute],
) -> LabelInputs:
    """Load what the drawings are made from.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder.
    config : Path
        Folder of the map's settings.
    shared : Sequence[SharedRoute]
        Routes to draw as one.

    Returns
    -------
    LabelInputs
        The settings and the tables.
    """
    build = data / 'build'
    labels = load_labels(path=config / 'labels.toml')
    settings = load_settings(path=config / 'map.toml')
    tables = load_drawable(folder=build)
    landmarks = gpd.read_parquet(build / 'landmarks.parquet')
    layout = _layout_tables(
        build=build, patterns=tables.patterns, shared=shared,
    )
    return LabelInputs(
        layout=layout,
        tables=replace(
            tables, base=with_landmarks(base=tables.base, landmarks=landmarks),
        ),
        signs=make_signs(
            tagged=layout.tagged,
            times=pd.read_parquet(build / 'times.parquet'),
            settings=labels.tags,
        ),
        labels=labels,
        settings=settings,
        railway=track_lines(base=tables.base, settings=settings.network),
        names=street_names(network=layout.network, tables=tables),
        places=load_places(path=config / 'edge.toml'),
        landmarks=landmarks,
        icons=gpd.read_parquet(build / 'icons.parquet'),
    )


def _layout_tables(
    *, build: Path, patterns: pd.DataFrame, shared: Sequence[SharedRoute],
) -> LayoutTables:
    """Load the network and the counts.

    Parameters
    ----------
    build : Path
        Folder of the tables.
    patterns : pd.DataFrame
        The stop patterns.
    shared : Sequence[SharedRoute]
        Routes to draw as one.

    Returns
    -------
    LayoutTables
        The tables.
    """
    return LayoutTables(
        network=load_network(folder=build),
        chains=tuple(chains_from(
            table=pd.read_parquet(build / 'chains.parquet'),
        )),
        counts=pd.read_parquet(build / 'counts.parquet'),
        routes=route_keys(patterns=patterns, shared=shared),
        tagged=tag_routes(patterns=patterns, shared=shared),
    )
