"""Where the names of the streets with buses can go."""
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from itertools import groupby
from operator import itemgetter
from typing import Final, NamedTuple, cast

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from shapely import LineString, MultiLineString, Polygon, STRtree
from shapely.ops import linemerge, substring

from cfm.counts import COACH_ROUTE
from cfm.cover import Cover
from cfm.drawing import Tables
from cfm.frequency import Frequency
from cfm.label_settings import NameSettings
from cfm.network import Network
from cfm.placing import Item
from cfm.plan import LayoutTables, View
from cfm.ribbons import Cloth
from cfm.sheet import Sheet
from cfm.typeface import text_width

GUIDED: Final[str] = 'Guided Busway'
CASING: Final[float] = 0.62  # mm from its lines to its edge

SAMPLE: Final[float] = 20  # metres between the places a street is looked up
NEAR: Final[float] = 30  # metres from a merged street to its own streets
ALIKE: Final[float] = 0.8  # least cosine of the angle between the two
NAMELESS: Final[float] = 6  # metres that a street with no name is farther

SPECK: Final[float] = 0.5  # mm; a shorter stretch is left out
SHARE: Final[float] = 0.8  # of the name that its street is long, at least
LEAST: Final[Mapping[bool, float]] = {True: 9, False: 14}  # mm that a street
# is long, at least, on the main map and in an inset
SAME: Final[float] = 400  # metres between two parts of one street, at most
TWICE: Final[float] = 150  # mm; a longer street is named twice
FIRST: Final[int] = 25  # busiest streets, which are placed early
RANKS: Final[tuple[float, float]] = (1.5, 4)  # of those, and of the others
TURN: Final[float] = 0.001  # rank between two streets
LIMIT: Final[float] = 14  # highest cost
APART: Final[tuple[float, float]] = (110, 1e6)  # mm between the two names of
# a street, and a cost that no position is worth

STRAIGHT: Final[float] = 0.15  # mm that a line is simplified by
OVER: Final[float] = 0.15  # of the name that can be past the street's end
OVER_MOST: Final[float] = 3  # mm of it, at most
SMOOTH: Final[int] = 11  # mm that a line is smoothed over
SLIDE: Final[float] = 1.5  # mm between positions along the street
WAY: Final[float] = 0.8  # mm each way, to find which way a letter leans
BEND: Final[float] = 0.9  # radians that a name turns, at most
KINK: Final[float] = 0.35  # radians between two letters, at most
NEAREST: Final[float] = 1.6  # mm from the middle of the street
FARTHEST: Final[float] = 4.2  # mm from the side of the bundle
OUT: Final[float] = 0.4  # mm between positions across the street
LETTER: Final[tuple[float, float]] = (0.75, 0.95)  # mm, half the room that a
# letter takes, across and down
TOUCH: Final[float] = 0.5  # mm of line under a name, at most
LINE_GAP: Final[float] = 0.1  # mm
BESIDE: Final[float] = 3.2  # mm from a name to a line, at most
FRAME_GAP: Final[float] = 0.4  # mm
BOX_GAP: Final[float] = 0.6  # mm
BASELINE: Final[float] = 0.36  # of the size, from the middle of the letters
OUT_COST: Final[float] = 0.45  # of each mm from the middle of the street
LINE_COST: Final[float] = 4  # of each mm of line covered
BEND_COST: Final[float] = 3  # of each radian
RAIL_COST: Final[float] = 1.5  # of each mm of railway covered
DOT_COST: Final[float] = 0.5  # of each stop covered by a letter

type Array = NDArray[np.float64]
type Named = Mapping[int, Sequence[tuple[str, LineString]]]


class StreetName(NamedTuple):
    """The name of a street.

    Attributes
    ----------
    name : str
        The name.
    paths : tuple[LineString, ...]
        The line that it is written along, by position, in mm.
    """

    name: str
    paths: tuple[LineString, ...]


class Stretch(NamedTuple):
    """The part of a drawing where a street has one name.

    Attributes
    ----------
    name : str
        The name.
    lines : list[LineString]
        Its middle in mm.
    traffic : float
        How long and busy it is.
    half : float
        Half the width of the widest bundle on it, in mm.
    """

    name: str
    lines: list[LineString]
    traffic: float
    half: float


class Letters(NamedTuple):
    """A name at one place along its street.

    Attributes
    ----------
    points : Array
        The middle of each letter, on the middle of the street, in mm.
    downs : Array
        A step of 1 mm down from each letter.
    bend : float
        How much the name turns, in radians.
    """

    points: Array
    downs: Array
    bend: float


class Spot(NamedTuple):
    """A position of a name.

    Attributes
    ----------
    path : LineString
        The line that it is written along, in mm.
    rects : Array
        The room of each letter in mm.
    cost : float
        What it costs to be there.
    """

    path: LineString
    rects: Array
    cost: float


def street_items(
    *,
    view: View,
    cloth: Cloth,
    layout: LayoutTables,
    names: Named,
    cover: Cover,
    settings: NameSettings,
) -> list[Item[StreetName]]:
    """List the names of the streets with the positions they can have.

    Parameters
    ----------
    view : View
        The drawing.
    cloth : Cloth
        Its lines.
    layout : LayoutTables
        The merged streets, and how many buses use them.
    names : Named
        The names along each street, from `street_names`.
    cover : Cover
        What a name would hide.
    settings : NameSettings
        Size of the type.

    Returns
    -------
    list[Item[StreetName]]
        The names, the busiest streets first. One whose street is too short
        has no positions, one whose street is very long is there twice, and
        that of the Busway is there again and again.
    """
    main = view.name == 'main'
    writer = Writer(
        sheet=view.sheet, cloth=cloth, cover=cover, size=settings.street,
    )
    items = []
    for place, (title, stretch) in enumerate(sorted(
        _titled(sheet=view.sheet, stretches=_stretches(
            sheet=view.sheet,
            layout=layout,
            halves=_halves(cloth=cloth),
            names=names,
        )).items(),
        key=lambda item: (-item[1].traffic, item[0]),
    )):
        lines = _joined(lines=stretch.lines)
        spots = _spots(
            name=stretch.name,
            lines=lines,
            half=stretch.half,
            writer=writer,
            least=LEAST[main],
        )
        for again in range(_times(
            name=stretch.name, lines=lines, main=main,
        )):
            items.append(_item(
                name=stretch.name,
                title=title,
                spots=spots,
                rank=RANKS[place >= FIRST or bool(again)] + place * TURN,
            ))
    return items


def _times(*, name: str, lines: Sequence[LineString], main: bool) -> int:
    """Count how many times to name a street.

    Parameters
    ----------
    name : str
        Its name.
    lines : Sequence[LineString]
        The street in mm.
    main : bool
        Whether this is the main map.

    Returns
    -------
    int
        How many times.
    """
    longest = max(line.length for line in lines)
    if name == GUIDED:
        return 1 + int(longest / APART[0])
    return 1 + (main and longest > TWICE)


def _spots(
    *,
    name: str,
    lines: Sequence[LineString],
    half: float,
    writer: Writer,
    least: float,
) -> list[Spot]:
    """List the positions of a name, if its street is long enough.

    Parameters
    ----------
    name : str
        The name.
    lines : Sequence[LineString]
        The street in mm.
    half : float
        Half the width of the bundle on it, in mm.
    writer : Writer
        What finds the positions.
    least : float
        Length in mm that a street needs to have a name.

    Returns
    -------
    list[Spot]
        The positions, none when the street is too short.
    """
    width = text_width(text=name, size=writer.size)
    if sum(line.length for line in lines) < max(width * SHARE, least):
        return []
    return list(writer.spots(name=name, lines=lines, half=half))


def _item(
    *, name: str, title: str, spots: Sequence[Spot], rank: float,
) -> Item[StreetName]:
    """Put the positions of a name together.

    Parameters
    ----------
    name : str
        The name.
    title : str
        What tells the street from others with the name.
    spots : Sequence[Spot]
        Its positions.
    rank : float
        Its turn.

    Returns
    -------
    Item[StreetName]
        The name.
    """
    return Item(
        thing=StreetName(name, tuple(spot.path for spot in spots)),
        name=title,
        twins=title,
        apart=APART,
        rank=rank,
        must=False,
        limit=LIMIT,
        rects=(
            np.array([spot.rects for spot in spots])
            if spots else np.zeros((0, 1, 4))
        ),
        costs=np.array([spot.cost for spot in spots]),
    )


def _halves(*, cloth: Cloth) -> dict[int, float]:
    """Measure half the bundle on each street.

    Parameters
    ----------
    cloth : Cloth
        The lines.

    Returns
    -------
    dict[int, float]
        Half the width in mm, by street.
    """
    halves: defaultdict[int, float] = defaultdict(float)
    for ribbon in cloth.ribbons:
        (one, _), (two, _) = ribbon.tips
        if one == two:
            halves[one[0]] += (ribbon.width + 0.2) / 2
    return dict(halves)


def street_names(*, network: Network, tables: Tables) -> Named:
    """Look up the names along each merged street.

    Parameters
    ----------
    network : Network
        The merged streets.
    tables : Tables
        The streets with their names, and the paths of the buses.

    Returns
    -------
    Named
        The names along each and the stretch that has each, in metres.
    """
    buses = tables.patterns.loc[~tables.patterns['coach'], 'pattern_id']
    used = tables.steps.loc[
        tables.steps['pattern_id'].isin(buses), 'edge_id',
    ]
    edges = tables.streets[tables.streets['edge_id'].isin(used)]
    names = [
        _shown_name(name=name, kind=kind)
        for name, kind in zip(edges['name'], edges['kind'], strict=True)
    ]
    lines = list(edges.geometry)
    tree = STRtree(lines)
    found = {}
    for number, street in network.streets.items():
        line = street.line
        count = max(int(line.length / SAMPLE), 1)
        part = line.length / count
        along = [
            (place, _name_at(
                line=line, along=(place + 0.5) * part, tree=tree, names=names,
            ))
            for place in range(count)
        ]
        found[number] = [
            (name, cast(LineString, substring(
                line, first * part, (last + 1) * part,
            )))
            for name, group in groupby(along, key=itemgetter(1))
            for places in ([place for place, _ in group],)
            for first, last in ((places[0], places[-1]),)
            if name
        ]
    return found


def _shown_name(*, name: object, kind: str) -> str:
    """Name a street as the map does.

    Parameters
    ----------
    name : object
        Its name in the data. Anything but text is no name.
    kind : str
        Its kind.

    Returns
    -------
    str
        The name. The parts of the Busway that are plain road have none.
    """
    if kind == 'bus_guideway':
        return GUIDED
    if not isinstance(name, str) or name.endswith(GUIDED):
        return ''
    return name


def _name_at(
    *, line: LineString, along: float, tree: STRtree, names: Sequence[str],
) -> str:
    """Find the name of a merged street at one place.

    Parameters
    ----------
    line : LineString
        The merged street, in metres.
    along : float
        The place, in metres along it.
    tree : STRtree
        The streets that buses use.
    names : Sequence[str]
        Their names.

    Returns
    -------
    str
        The name of the nearest that goes the same way. Empty for none.
    """
    point = line.interpolate(along)
    way = _way(line=line, along=along, step=5)
    best = (np.inf, '')
    for place in sorted(
        tree.query(point, predicate='dwithin', distance=NEAR).tolist(),
    ):
        other = tree.geometries[place]
        other_way = _way(line=other, along=other.project(point), step=4)
        if abs(way @ other_way) <= ALIKE:
            continue
        away = other.distance(point) + (0 if names[place] else NAMELESS)
        if away < best[0]:
            best = (away, names[place])
    return best[1]


def _way(*, line: LineString, along: float, step: float) -> Array:
    """Find which way a line goes at one place.

    Parameters
    ----------
    line : LineString
        The line.
    along : float
        The place.
    step : float
        How far to look each way.

    Returns
    -------
    Array
        A step of length 1.
    """
    ends = shapely.get_coordinates([
        line.interpolate(max(along - step, 0)),
        line.interpolate(min(along + step, line.length)),
    ])
    move = ends[1] - ends[0]
    return np.asarray(move / max(np.hypot(*move), 1e-9))


def _stretches(
    *,
    sheet: Sheet,
    layout: LayoutTables,
    halves: Mapping[int, float],
    names: Named,
) -> list[Stretch]:
    """List the stretches of each street on the sheet.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    layout : LayoutTables
        How many buses use each merged street.
    halves : Mapping[int, float]
        Half the width of the bundle on each, in mm.
    names : Named
        The names along each.

    Returns
    -------
    list[Stretch]
        The stretches. Those of one name that are near are one.
    """
    hourly = layout.counts[
        layout.counts['route'] != COACH_ROUTE
    ].groupby('street')['hourly'].sum().to_dict()
    frame = shapely.box(*sheet.frame)
    found: dict[str, list[Stretch]] = {}
    for street, stretches in names.items():
        for name, line in stretches:
            shown = _shown(line=sheet.to_paper(geometry=line), frame=frame)
            found.setdefault(name, []).extend(
                Stretch(
                    name,
                    [part],
                    part.length * (1 + hourly.get(street, 0)),
                    halves.get(street, 0),
                )
                for part in shown
            )
    near = SAME / sheet.metres(millimetres=1)
    return [
        stretch
        for parts in found.values() if parts
        for stretch in _together(parts=parts, near=near)
    ]


def _together(*, parts: Sequence[Stretch], near: float) -> list[Stretch]:
    """Put the parts of a name that are near each other together.

    Parameters
    ----------
    parts : Sequence[Stretch]
        The parts, which have one name.
    near : float
        Farthest that two parts of one street are from each other, in mm.

    Returns
    -------
    list[Stretch]
        One for each street.
    """
    lines = [line for part in parts for line in part.lines]
    pairs = shapely.STRtree(lines).query(
        lines, predicate='dwithin', distance=near,
    )
    count, groups = connected_components(coo_array(
        (np.ones(pairs.shape[1]), pairs), shape=(len(parts), len(parts)),
    ), directed=False)
    streets = []
    for group in range(count):
        mine = [parts[number] for number in np.flatnonzero(
            groups == group,
        ).tolist()]
        streets.append(Stretch(
            mine[0].name,
            [line for part in mine for line in part.lines],
            sum(part.traffic for part in mine),
            max(part.half for part in mine),
        ))
    return streets


def _titled(
    *, sheet: Sheet, stretches: Sequence[Stretch],
) -> dict[str, Stretch]:
    """Tell the streets with one name apart.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    stretches : Sequence[Stretch]
        The streets.

    Returns
    -------
    dict[str, Stretch]
        The streets by name, with the easting and northing of the middle of
        the longest part when there are several with the name.
    """
    counts = Counter(stretch.name for stretch in stretches)
    titled = {}
    for stretch in stretches:
        title = stretch.name
        if counts[title] > 1:
            longest = max(stretch.lines, key=lambda line: line.length)
            place = sheet.to_ground(
                geometry=longest.interpolate(0.5, normalized=True),
            )
            title += f' ({place.x:.0f} {place.y:.0f})'
        titled[title] = stretch
    return titled


def _shown(*, line: LineString, frame: Polygon) -> list[LineString]:
    """Cut a line to the frame.

    Parameters
    ----------
    line : LineString
        The line in mm.
    frame : Polygon
        The frame.

    Returns
    -------
    list[LineString]
        The parts inside, without specks.
    """
    return [
        part
        for part in shapely.get_parts(line.intersection(frame))
        if isinstance(part, LineString) and part.length > SPECK
    ]


def _joined(*, lines: Sequence[LineString]) -> list[LineString]:
    """Join the lines that follow on from each other.

    Parameters
    ----------
    lines : Sequence[LineString]
        The lines.

    Returns
    -------
    list[LineString]
        The joined lines.
    """
    if len(lines) == 1:
        return list(lines)
    return list(shapely.get_parts(linemerge(MultiLineString(lines))))


class Writer:
    """Finds the positions of the names of a drawing's streets.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    cover : Cover
        What a name would hide.
    size : float
        Size of the type in mm.
    """

    def __init__(
        self, *, sheet: Sheet, cloth: Cloth, cover: Cover, size: float,
    ) -> None:
        """Keep what every name needs."""
        self.frame = shapely.box(*sheet.frame).buffer(
            -FRAME_GAP, join_style='mitre',
        )
        self.boxes = shapely.union_all([
            outline.buffer(BOX_GAP) for outline in cloth.outlines.values()
        ])
        self.lines = shapely.STRtree([
            ribbon.line
            for ribbon in cloth.ribbons
            if ribbon.kind is not Frequency.COACH
        ])
        self.cover = cover
        self.size = size

    def spots(
        self, *, name: str, lines: Sequence[LineString], half: float,
    ) -> Iterator[Spot]:
        """List the positions of a name.

        Parameters
        ----------
        name : str
            The name.
        lines : Sequence[LineString]
            The middle of its street in mm.
        half : float
            Half the width of the bundle on it in mm.

        Yields
        ------
        Spot
            Each position beside the street, on either side.
        """
        for line in lines:
            for letters in self._along(name=name, line=line):
                for side in (1, -1):
                    spot = self._beside(
                        letters=letters, side=side, half=half,
                        guided=name == GUIDED,
                    )
                    if spot is not None:
                        yield spot

    def _along(self, *, name: str, line: LineString) -> Iterator[Letters]:
        """Lay the letters of a name along its street.

        Parameters
        ----------
        name : str
            The name.
        line : LineString
            The street in mm.

        Yields
        ------
        Letters
            The name at each place where it reads from left to right, or
            upwards, and does not turn too much.
        """
        widths = np.array([
            text_width(text=letter, size=self.size) for letter in name
        ])
        size = widths.sum()
        middles = np.cumsum(widths) - widths / 2
        over = min(size * OVER, OVER_MOST)
        line = LineString(line.simplify(STRAIGHT).coords)
        if line.length + 2 * over < size:
            return
        smooth = _smoothed(line=line, over=over)
        for start in np.arange(0, smooth.length - size + 0.01, SLIDE):
            for back in (False, True):
                letters = _letters(
                    line=smooth,
                    places=start + (size - middles if back else middles),
                    back=back,
                )
                if letters is not None:
                    yield letters

    def _beside(
        self, *, letters: Letters, side: int, half: float, guided: bool,
    ) -> Spot | None:
        """Move a name off its street until it is clear of the lines.

        Parameters
        ----------
        letters : Letters
            The name on the middle of the street.
        side : int
            1 for below, and -1 for above.
        half : float
            Half the width of the bundle in mm.
        guided : bool
            Whether to stay off the edge of the Busway too.

        Returns
        -------
        Spot | None
            The nearest position that is clear, or None.
        """
        room = np.array([-LETTER[0], -LETTER[1], *LETTER])
        for out in np.arange(NEAREST, half + FARTHEST, OUT):
            points = letters.points + letters.downs * side * out
            rects = np.tile(points, 2) + room
            hidden = sum(
                self.cover.lines(
                    kind=kind, rects=rects, grow=(
                        self.cover.widths.get(kind, 0) / 2 + CASING
                        if guided else LINE_GAP
                    ),
                ).sum()
                for kind in Frequency
            )
            if hidden > TOUCH:
                continue
            if not self._fits(points=points, rects=rects):
                return None
            return Spot(
                LineString(points + letters.downs * BASELINE * self.size),
                rects,
                OUT_COST * out + LINE_COST * hidden + BEND_COST * letters.bend
                + RAIL_COST * self.cover.rail(rects=rects).sum()
                + DOT_COST * self.cover.dots(rects=rects).sum(),
            )
        return None

    def _fits(self, *, points: Array, rects: Array) -> bool:
        """Decide if a name can be at a place.

        Parameters
        ----------
        points : Array
            The middle of each letter in mm.
        rects : Array
            The room of each letter in mm.

        Returns
        -------
        bool
            Whether it is on the sheet, off the boxes and beside a line.
        """
        ends = shapely.points(points[[0, len(points) // 2, -1]])
        _, away = self.lines.query_nearest(
            ends, return_distance=True, all_matches=False,
        )
        shapes = shapely.box(*rects.T)
        return bool(
            (away <= BESIDE).all()
            and shapely.contains(self.frame, shapes).all()
            and not shapely.intersects(self.boxes, shapes).any()
        )


def _smoothed(*, line: LineString, over: float) -> LineString:
    """Take the small bends out of a line, and make it longer.

    Parameters
    ----------
    line : LineString
        The line in mm.
    over : float
        How much longer to make each end, in mm.

    Returns
    -------
    LineString
        The line.
    """
    count = max(int(line.length), 2)
    points = shapely.get_coordinates(shapely.line_interpolate_point(
        line, np.linspace(0, line.length, count),
    ))
    if count > SMOOTH // 2 + 1:
        wide = np.pad(
            points, ((SMOOTH // 2,) * 2, (0, 0)), mode='reflect',
            reflect_type='odd',
        )
        points = np.column_stack([
            np.convolve(axis, np.full(SMOOTH, 1 / SMOOTH), 'valid')
            for axis in wide.T
        ])
    first = points[0] - points[min(3, count - 1)]
    last = points[-1] - points[-min(4, count)]
    return LineString([
        points[0] + first / max(np.hypot(*first), 1e-9) * over,
        *points,
        points[-1] + last / max(np.hypot(*last), 1e-9) * over,
    ])


def _letters(
    *, line: LineString, places: Array, back: bool,
) -> Letters | None:
    """Put letters on a line.

    Parameters
    ----------
    line : LineString
        The line in mm.
    places : Array
        How far along it each letter is, in mm.
    back : bool
        Whether the name goes against the line.

    Returns
    -------
    Letters | None
        The letters, or None if they are upside down or turn too much.
    """
    def points(along: Array) -> Array:
        return shapely.get_coordinates(
            shapely.line_interpolate_point(line, along),
        )

    middles = points(places)
    across, down = middles[-1] - middles[0]
    if across < -1e-6 or (across <= 1e-6 and down > 0):
        return None
    ways = points(np.minimum(places + WAY, line.length)) - points(
        np.maximum(places - WAY, 0),
    )
    ways *= -1 if back else 1
    ways /= np.maximum(np.hypot(*ways.T), 1e-9)[:, None]
    angles = np.unwrap(np.arctan2(ways[:, 1], ways[:, 0]))
    bend = float(np.ptp(angles))
    if bend > BEND or np.any(abs(np.diff(angles)) > KINK):
        return None
    return Letters(middles, np.column_stack([-ways[:, 1], ways[:, 0]]), bend)
