"""A web page for checking guessed and disputed routes by eye."""
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Final, NamedTuple, cast
from xml.etree.ElementTree import Element, indent, tostring

import geopandas as gpd
import pandas as pd

from cfm.drawing import ROUTE_KEY, Tables, write_svg
from cfm.elements import add
from cfm.paths import PathSource
from cfm.picture import draw_pattern, leg_pieces, numbered_stops, on_map
from cfm.relations import Verdict
from cfm.settings import Box

SCALE: Final[int] = 25_000
PIXELS: Final[float] = 96 / 25.4  # per mm
LONG_DISTANCE: Final[re.Pattern[str]] = re.compile(r'\b(\d{4,}) m\b')
DAYS: Final[list[str]] = [
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday',
    'sunday',
]
COPYRIGHT_URL: Final[str] = 'https://www.openstreetmap.org/copyright'
RELATION_URL: Final[str] = 'https://www.openstreetmap.org/relation'
KEY: Final[tuple[str, ...]] = (
    'The pink line is the path. Arrows beside it, on the left, show which '
    'way the bus goes.',
    'Blue stretches are not on the route in OpenStreetMap.',
    'Numbered dots are the stops, as in the table below each map. A leg '
    'with no part on the map is marked "off the map".',
    'Grid lines are 1 km apart, with eastings along the top and bottom and '
    'northings up the sides.',
)
VIA_BLOCK: Final[str] = """\
[[via]]
operator = ""
route = ""
from = ""
to = ""
points = [[, ]]   # metres, EPSG:27700, in order
note = ""
"""


@dataclass(frozen=True, kw_only=True)
class Entry:
    """A route to check.

    Attributes
    ----------
    operator : str
        Operator code.
    route : str
        Route number.
    coach : bool
        Whether it is a coach.
    reasons : dict[str, tuple[str, ...]]
        Why each pattern to check is listed, by its id. Those with most trips
        are first.
    total : int
        Number of its patterns, with those that need no check.
    """

    operator: str
    route: str
    coach: bool
    reasons: dict[str, tuple[str, ...]]
    total: int

    @property
    def patterns(self) -> tuple[str, ...]:
        """Return the ids of its patterns to check.

        Returns
        -------
        tuple[str, ...]
            The ids, those with most trips first.
        """
        return tuple(self.reasons)

    @property
    def name(self) -> str:
        """Return its operator and number, and whether it is a coach.

        Returns
        -------
        str
            Such as ``NATX 491 (coach)``.
        """
        number = f'{self.operator} {self.route}'
        return f'{number} (coach)' if self.coach else number

    @property
    def slug(self) -> str:
        """Return the name of its section and files.

        Returns
        -------
        str
            Such as ``WHIP-U1``.
        """
        return re.sub(r'[^0-9A-Za-z]+', '-', f'{self.operator}-{self.route}')


class Call(NamedTuple):
    """A stop as the table of a pattern lists it."""

    number: int
    name: str
    stop_id: str


class Leg(NamedTuple):
    """The way from one stop to the next."""

    start: Call
    end: Call
    streets: str
    shown: bool  # whether any of the path is on the map


class Figure(NamedTuple):
    """The map and the table of a pattern."""

    pattern_id: str
    heading: str
    reasons: tuple[str, ...]
    source: str  # file name of the picture
    picture: Element
    legs: list[Leg]


def proof_entries(*, tables: Tables) -> list[Entry]:
    """List the routes with a path that is guessed, disputed or corrected.

    Parameters
    ----------
    tables : Tables
        The tables.

    Returns
    -------
    list[Entry]
        Local routes and then coaches, each by operator and number.
    """
    rows = tables.patterns.merge(tables.checks, on='pattern_id')
    rows = rows.assign(
        trips=rows[DAYS].sum(axis=1),
        total=rows.groupby(ROUTE_KEY)['pattern_id'].transform('size'),
        reasons=pd.Series([
            _reasons(
                source=source,
                gap=gap,
                verdict=verdict,
                problems=problems,
                via=via,
            )
            for source, gap, verdict, problems, via in zip(
                rows['source'],
                rows['shape_gap'],
                rows['verdict'],
                rows['problems'],
                rows['via'],
                strict=True,
            )
        ], dtype=object),
    )
    listed = rows[rows['reasons'].map(bool)].sort_values(
        'trips', ascending=False, kind='stable',
    )
    return [
        Entry(
            operator=str(operator),
            route=str(route),
            coach=bool(coach),
            reasons=dict(zip(
                group['pattern_id'], map(tuple, group['reasons']), strict=True,
            )),
            total=int(group['total'].iloc[0]),
        )
        for (coach, operator, route), group in listed.groupby(
            ['coach', *ROUTE_KEY],
        )
    ]


def street_list(
    *, leg: pd.DataFrame, streets: gpd.GeoDataFrame,
) -> list[str]:
    """Name the streets of a leg.

    Parameters
    ----------
    leg : pd.DataFrame
        ``edge_id`` of its steps, in order of travel.
    streets : gpd.GeoDataFrame
        The street edges.

    Returns
    -------
    list[str]
        Names in order of travel, each once until the bus leaves the
        street. One without a name reads as its kind.
    """
    edges = streets.set_index('edge_id').loc[leg['edge_id']]
    kinds = edges['kind'].str.replace('_', ' ')
    names = edges['name'].where(edges['name'].ne(''), kinds)
    return names[names.ne(names.shift())].tolist()


def write_proof(*, tables: Tables, extent: Box, folder: Path) -> int:
    """Write the page and its pictures.

    Parameters
    ----------
    tables : Tables
        The tables.
    extent : Box
        Ground the map shows, in metres.
    folder : Path
        Where they go. It is made if needed, and pictures that are already
        there are removed.

    Returns
    -------
    int
        Number of routes on the page.
    """
    entries = proof_entries(tables=tables)
    root, main = _page(entries=entries, monday=tables.week['monday'])
    pictures: dict[str, Element] = {}
    for entry in entries:
        pictures |= _add_section(
            parent=main, entry=entry, tables=tables, extent=extent,
        )
    _add_override_help(parent=main)
    indent(root)
    text = tostring(root, encoding='unicode', method='html')
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob('*.svg'):
        old.unlink()
    for name, picture in pictures.items():
        write_svg(root=picture, path=folder / name)
    (folder / 'index.html').write_text(
        f'<!DOCTYPE html>\n{text}\n', encoding='utf-8',
    )
    (folder / 'proof.css').write_bytes(
        files('cfm').joinpath('proof.css').read_bytes(),
    )
    return len(entries)


def _reasons(
    *,
    source: str,
    gap: float,
    verdict: str,
    problems: Sequence[str],
    via: bool,
) -> list[str]:
    """Say why a path is to be checked.

    Parameters
    ----------
    source : str
        What it was fitted to.
    gap : float
        Furthest stop from the shape in metres, or NaN without a shape.
    verdict : str
        How it compares with OpenStreetMap.
    problems : Sequence[str]
        What went wrong.
    via : bool
        Whether an override is in use.

    Returns
    -------
    list[str]
        The reasons, empty when there is nothing to check.
    """
    guessed = source == PathSource.STREETS
    rejected = guessed and not math.isnan(gap)
    reasons = ['no shape in the feed'] if guessed and not rejected else []
    for problem in problems:
        text = LONG_DISTANCE.sub(_kilometres, problem)
        about_shape = rejected and 'the shape' in problem
        reasons.append(f'shape rejected: {text}' if about_shape else text)
    if verdict == Verdict.DISAGREES:
        reasons.append('disagrees with the route in OpenStreetMap')
    if via:
        reasons.append('uses a via point from overrides.toml')
    return reasons


def _kilometres(match: re.Match[str]) -> str:
    """Write a length in metres as kilometres.

    Parameters
    ----------
    match : re.Match[str]
        A match of `LONG_DISTANCE`.

    Returns
    -------
    str
        Such as ``3.0 km``.
    """
    return f'{int(match[1]) / 1000:.1f} km'


def _page(
    *, entries: Sequence[Entry], monday: str,
) -> tuple[Element, Element]:
    """Start the page.

    Parameters
    ----------
    entries : Sequence[Entry]
        The routes.
    monday : str
        First day of the week shown.

    Returns
    -------
    tuple[Element, Element]
        The page, and its main part to add the routes to.
    """
    root = Element('html', {'lang': 'en-GB'})
    head = add(root, 'head')
    add(head, 'meta', charset='utf-8')
    add(
        head,
        'meta',
        name='viewport',
        content='width=device-width, initial-scale=1',
    )
    add(head, 'title', 'Proof sheet')
    add(head, 'link', rel='stylesheet', href='proof.css')
    body = add(root, 'body')
    header = add(body, 'header')
    add(header, 'h1', 'Proof sheet')
    week = add(header, 'p', 'Bus routes to check, in the week of ')
    add(week, 'time', monday, datetime=monday).tail = '.'
    add(
        add(header, 'p', 'Map data '),
        'a',
        '© OpenStreetMap contributors',
        href=COPYRIGHT_URL,
    )
    if entries:
        key = add(header, 'ul')
        for text in KEY:
            add(key, 'li', text)
        links = add(add(header, 'nav', aria_label='Routes'), 'ul')
        for entry in entries:
            add(
                add(links, 'li'),
                'a',
                entry.name,
                href=f'#{entry.slug}',
            )
    else:
        add(header, 'p', 'Nothing to check.')
    return root, add(body, 'main')


def _add_section(
    *, parent: Element, entry: Entry, tables: Tables, extent: Box,
) -> dict[str, Element]:
    """Add a route to the page and draw its pictures.

    Parameters
    ----------
    parent : Element
        The element to add to.
    entry : Entry
        The route.
    tables : Tables
        The tables.
    extent : Box
        Ground the map shows, in metres.

    Returns
    -------
    dict[str, Element]
        The pictures, by file name.
    """
    title = f'{entry.slug}-title'
    section = add(parent, 'section', id=entry.slug, aria_labelledby=title)
    add(section, 'h2', entry.name, id=title)
    shown = {
        name: _shown_pieces(pattern_id=name, tables=tables, extent=extent)
        for name in entry.patterns
    }
    edges = {
        name: frozenset(pieces.loc[pieces['shown'], 'edge_id'])
        for name, pieces in shown.items()
    }
    drawn = _drawn(entry=entry, tables=tables, edges=edges)
    _add_summary(parent=section, entry=entry, drawn=drawn, edges=edges)
    figures = [
        Figure(
            pattern_id=pattern_id,
            heading=heading,
            reasons=entry.reasons[pattern_id],
            source=f'{entry.slug}-{count}.svg',
            picture=draw_pattern(
                pattern_id=pattern_id,
                tables=tables,
                extent=extent,
                scale=SCALE,
            ),
            legs=_legs(
                pattern_id=pattern_id, pieces=shown[pattern_id], tables=tables,
            ),
        )
        for count, (pattern_id, heading) in enumerate(
            _headings(drawn=drawn, tables=tables).items(), start=1,
        )
    ]
    for figure in figures:
        _add_figure(
            parent=section, route=entry.name, figure=figure, tables=tables,
        )
    return {figure.source: figure.picture for figure in figures}


def _add_figure(
    *, parent: Element, route: str, figure: Figure, tables: Tables,
) -> None:
    """Add the map and the table of a pattern.

    Parameters
    ----------
    parent : Element
        The element to add to.
    route : str
        Name of the route.
    figure : Figure
        What to show.
    tables : Tables
        The tables.
    """
    name = f'{route}, {figure.heading}'
    box = add(parent, 'figure')
    caption = add(box, 'figcaption')
    add(caption, 'h3', figure.heading)
    _add_facts(parent=caption, pattern_id=figure.pattern_id, tables=tables)
    reasons = add(caption, 'ul')
    for reason in figure.reasons:
        add(reasons, 'li', f'{reason[0].upper()}{reason[1:]}.')
    _add_picture(
        parent=box, picture=figure.picture, source=figure.source, name=name,
    )
    _add_legs(parent=parent, legs=figure.legs, name=name)


def _shown_pieces(
    *, pattern_id: str, tables: Tables, extent: Box,
) -> gpd.GeoDataFrame:
    """List the pieces of a path and tell which are on the map.

    Parameters
    ----------
    pattern_id : str
        The pattern.
    tables : Tables
        The tables.
    extent : Box
        Ground the map shows, in metres.

    Returns
    -------
    gpd.GeoDataFrame
        The pieces from `leg_pieces`, and ``shown``.
    """
    pieces = leg_pieces(pattern_id=pattern_id, tables=tables)
    return pieces.assign(shown=on_map(pieces=pieces, extent=extent))


def _add_summary(
    *,
    parent: Element,
    entry: Entry,
    drawn: Sequence[str],
    edges: Mapping[str, frozenset[str]],
) -> None:
    """Say how many patterns are shown, and why the others are not.

    Parameters
    ----------
    parent : Element
        The element to add to.
    entry : Entry
        The route.
    drawn : Sequence[str]
        Ids of the patterns that are shown.
    edges : Mapping[str, frozenset[str]]
        Ids of the edges on the map, by pattern to check.
    """
    noun = 'pattern' if entry.total == 1 else 'patterns'
    text = f'{len(drawn)} of {entry.total} stopping {noun} shown.'
    add(parent, 'p', text)
    rest = [name for name in entry.patterns if name not in drawn]
    fine = entry.total - len(entry.patterns)
    lines = [
        f'{fine} {"follows its" if fine == 1 else "follow their"} shape in '
        'the timetable.',
    ] if fine else []
    if repeated := [name for name in rest if edges[name]]:
        verb = 'runs' if len(repeated) == 1 else 'run'
        why = _joined_reasons(entry=entry, names=repeated)
        lines.append(
            f'{len(repeated)} {verb} only on streets shown below: {why}.',
        )
    if away := [name for name in rest if not edges[name]]:
        verb = 'has' if len(away) == 1 else 'have'
        why = _joined_reasons(entry=entry, names=away)
        lines.append(f'{len(away)} {verb} no part on the map: {why}.')
    if lines:
        others = add(parent, 'ul')
        for line in lines:
            add(others, 'li', line)


def _joined_reasons(*, entry: Entry, names: Sequence[str]) -> str:
    """List why some patterns are to be checked.

    Parameters
    ----------
    entry : Entry
        The route.
    names : Sequence[str]
        Ids of the patterns.

    Returns
    -------
    str
        Each reason once.
    """
    return '; '.join(dict.fromkeys(
        reason for name in names for reason in entry.reasons[name]
    ))


def _headings(*, drawn: Sequence[str], tables: Tables) -> dict[str, str]:
    """Name patterns by their first and last stops.

    Parameters
    ----------
    drawn : Sequence[str]
        Ids of the patterns.
    tables : Tables
        The tables.

    Returns
    -------
    dict[str, str]
        Heading by id, in the same order. Those with the same ends are
        numbered.
    """
    stops = tables.patterns.set_index('pattern_id')['stops']
    names = tables.stops.set_index('stop_id')['name']
    ends = {
        name: f'{names[stops[name][0]]} to {names[stops[name][-1]]}'
        for name in drawn
    }
    totals = Counter(ends.values())
    seen: Counter[str] = Counter()
    headings = {}
    for name, text in ends.items():
        seen[text] += 1
        number = f' (map {seen[text]} of {totals[text]})'
        headings[name] = f'{text}{number if totals[text] > 1 else ""}'
    return headings


def _add_picture(
    *, parent: Element, picture: Element, source: str, name: str,
) -> None:
    """Show a picture at true size or smaller, with a link to it.

    Parameters
    ----------
    parent : Element
        The element to add to.
    picture : Element
        The root of the picture.
    source : str
        Its file.
    name : str
        The route and where it goes.
    """
    add(
        parent,
        'img',
        src=source,
        alt=f'Map of {name}. Its stops are numbered as in the table.',
        width=_pixels(length=picture.get('width', '')),
        height=_pixels(length=picture.get('height', '')),
        loading='lazy',
    )
    link = add(parent, 'p')
    add(link, 'a', f'Open the map of {name}, to zoom in', href=source)


def _pixels(*, length: str) -> int:
    """Convert a length of an SVG to CSS pixels.

    Parameters
    ----------
    length : str
        The length, such as ``96mm``.

    Returns
    -------
    int
        The nearest whole number of pixels.
    """
    return round(float(length.removesuffix('mm')) * PIXELS)


def _drawn(
    *, entry: Entry, tables: Tables, edges: Mapping[str, frozenset[str]],
) -> list[str]:
    """Choose the patterns of a route to draw.

    Parameters
    ----------
    entry : Entry
        The route.
    tables : Tables
        The tables.
    edges : Mapping[str, frozenset[str]]
        Ids of the edges on the map, by pattern.

    Returns
    -------
    list[str]
        The commonest pattern of each direction, and then any that has an
        override in use or an edge not drawn yet. Those with nothing on the
        map are left out.
    """
    directions = tables.patterns.set_index('pattern_id')['direction']
    names = [name for name in entry.patterns if edges[name]]
    first = {directions[name]: name for name in reversed(names)}.values()
    drawn = [name for name in names if name in first]
    seen = frozenset().union(*(edges[name] for name in drawn))
    checks = tables.checks
    fixed = set(checks.loc[checks['via'], 'pattern_id'])
    for name in names:
        if name in drawn:
            continue
        if name in fixed or not edges[name] <= seen:
            drawn.append(name)
            seen |= edges[name]
    return drawn


def _add_facts(
    *, parent: Element, pattern_id: str, tables: Tables,
) -> None:
    """Say how often a pattern runs and where its path comes from.

    Parameters
    ----------
    parent : Element
        The element to add to.
    pattern_id : str
        The pattern.
    tables : Tables
        The tables.
    """
    trips = tables.patterns.set_index('pattern_id').loc[pattern_id, DAYS]
    check = tables.checks.set_index('pattern_id').loc[pattern_id]
    source = (
        'Follows its shape in the timetable.'
        if check['source'] == PathSource.SHAPE
        else 'Guessed from stop to stop.'
    )
    count = trips.sum()
    often = f'{count} trip{"" if count == 1 else "s"} a week.'
    limits = _path_limits(pattern_id=pattern_id, tables=tables)
    facts = add(parent, 'p', f'{often} {source}{limits}')
    if pd.isna(check['relation_id']):
        facts.text = f'{facts.text} Not compared with OpenStreetMap.'
        return
    share = round(check['agreement'] * 100)
    if len(check['strays']):
        share = min(share, 99)
    facts.text = f'{facts.text} {share}% of the path on this map is on '
    add(
        facts,
        'a',
        f'OpenStreetMap relation {check["relation_id"]}',
        href=f'{RELATION_URL}/{check["relation_id"]}',
    ).tail = '.'


def _path_limits(*, pattern_id: str, tables: Tables) -> str:
    """Say where a path starts or ends when that is not where the bus does.

    Parameters
    ----------
    pattern_id : str
        The pattern.
    tables : Tables
        The tables.

    Returns
    -------
    str
        A sentence after a space, or ``''`` for a path from the first stop
        to the last.
    """
    stops = tables.patterns.set_index('pattern_id')['stops'][pattern_id]
    calls = numbered_stops(pattern_id=pattern_id, tables=tables)
    first, last = calls.iloc[0], calls.iloc[-1]
    limits = ''
    if first['stop_id'] != stops[0]:
        limits += f' from {first["name"]}'
    if last['stop_id'] != stops[-1]:
        limits += f' to {last["name"]}'
    return f' The path is worked out only{limits}.' if limits else ''


def _legs(
    *, pattern_id: str, pieces: gpd.GeoDataFrame, tables: Tables,
) -> list[Leg]:
    """List the streets between each stop and the next.

    Parameters
    ----------
    pattern_id : str
        The pattern.
    pieces : gpd.GeoDataFrame
        Its path, from `_shown_pieces`.
    tables : Tables
        The tables.

    Returns
    -------
    list[Leg]
        The legs, in order.
    """
    stops = numbered_stops(pattern_id=pattern_id, tables=tables)
    calls = {
        (stop.run, stop.seq): Call(
            number=stop.number, name=stop.name, stop_id=stop.stop_id,
        )
        for stop in stops.itertuples(index=False)
    }
    return [
        Leg(
            start=calls[run, number],
            end=calls[run, number + 1],
            streets=', '.join(street_list(leg=leg, streets=tables.streets)),
            shown=bool(leg['shown'].any()),
        )
        for (run, number), leg in (
            (cast(tuple[int, int], key), leg)
            for key, leg in pieces.groupby(['run', 'leg'])
        )
    ]


def _add_legs(
    *, parent: Element, legs: Sequence[Leg], name: str,
) -> None:
    """Add a table of legs.

    Parameters
    ----------
    parent : Element
        The element to add to.
    legs : Sequence[Leg]
        The legs.
    name : str
        The route and where it goes.
    """
    box = add(
        parent,
        'div',
        class_='scroll',
        tabindex=0,
        role='region',
        aria_label=f'Streets between stops, {name}',
    )
    table = add(box, 'table')
    heading = add(add(table, 'thead'), 'tr')
    for text in ('Stops', 'From', 'To', 'Streets'):
        add(heading, 'th', text, scope='col')
    body = add(table, 'tbody')
    for leg in legs:
        row = add(body, 'tr')
        numbers = f'{leg.start.number} to {leg.end.number}'
        add(row, 'th', numbers, scope='row')
        for call in (leg.start, leg.end):
            add(add(row, 'td', f'{call.name} '), 'code', call.stop_id)
        away = '' if leg.shown else ' (off the map)'
        add(row, 'td', f'{leg.streets}{away}')


def _add_override_help(*, parent: Element) -> None:
    """Add an empty override to copy.

    Parameters
    ----------
    parent : Element
        The element to add to.
    """
    section = add(parent, 'section', aria_labelledby='override-title')
    add(section, 'h2', 'Correct a path', id='override-title')
    add(
        section,
        'p',
        'Copy this to config/overrides.toml. Take the two stop ids from one '
        'row of a table: from and to are in the order of travel, so the other '
        'direction needs a block of its own. Points are eastings and '
        'northings in metres.',
    )
    add(section, 'pre', VIA_BLOCK)
