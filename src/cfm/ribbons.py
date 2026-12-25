"""The ordered lines as smooth parallel curves on paper."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, cast

import numpy as np
import shapely
from shapely import LineString, Polygon

from cfm.bands import Band, left_of, make_bands
from cfm.bends import SAME, shortened
from cfm.bundles import End, Strand, Weave, bundle_width
from cfm.draft import Line, distances_along
from cfm.frequency import RANK, Frequency
from cfm.joins import Junction, join
from cfm.network import Network
from cfm.order import ends_round
from cfm.settings import LineSettings
from cfm.sheet import Sheet

NEAR: Final[float] = 0.01  # mm; points this close along a line are one
OUTSIDE: Final[float] = 250  # metres round the extent where lines are laid
ROUND: Final[int] = 24  # segments in a quarter of a circle
FILLETS: Final[tuple[float, ...]] = (1.6, 0.4, 0)  # mm; radius of a corner on
# the inside of a curve, tried in turn

EDGE: Final[float] = 0.35  # mm of a box beyond the ends of its bundles
TYPE: Final[float] = 1.9  # mm; size of the type in a box
LETTER: Final[float] = 0.63  # width of a letter over the size of the type
LEADING: Final[float] = 1.15  # height of a line over the size of the type
SPARE: Final[tuple[float, float]] = (0.8, 0.6)  # mm round a label, both
# sides together: across, and up and down
TRIES: Final[int] = 50  # at most, to settle the middle of a box

type Links = Mapping[int, Sequence[tuple[End, End]]]
type Members = Mapping[int, Mapping[str, tuple[str, ...]]]
type Tip = tuple[End, int]  # strand, and 0 for its start or 1 for its end


@dataclass(frozen=True, kw_only=True)
class Ribbon:
    """One piece of a line.

    Attributes
    ----------
    tips : tuple[Tip, Tip]
        Where its line starts and ends. A bend joins the tips of two
        strands.
    kind : Frequency
        Its class.
    routes : tuple[str, ...]
        The routes it carries, sorted.
    line : LineString
        Its middle in mm.
    width : float
        Its width in mm.
    """

    tips: tuple[Tip, Tip]
    kind: Frequency
    routes: tuple[str, ...]
    line: LineString
    width: float


@dataclass(frozen=True, kw_only=True)
class Cloth:
    """The lines of one view on paper.

    Attributes
    ----------
    ribbons : tuple[Ribbon, ...]
        The pieces: those along the streets, by street and from left to
        right, then the bends, by node.
    outlines : Mapping[int, Polygon]
        Shape of each box in mm, by node.
    labels : Mapping[int, tuple[str, ...]]
        Lines of the label of each box, by node.
    tight : tuple[int, ...]
        Nodes, boxes left out, where bundles still overlap.
    members : Mapping[int, Mapping[str, tuple[str, ...]]]
        The routes that run on each street, sorted, by street and by the
        route that they are drawn as.
    """

    ribbons: tuple[Ribbon, ...]
    outlines: Mapping[int, Polygon]
    labels: Mapping[int, tuple[str, ...]]
    tight: tuple[int, ...]
    members: Members = field(default_factory=dict)


def lay(*, weave: Weave, sheet: Sheet, settings: LineSettings) -> Cloth:
    """Turn ordered strands into curves on paper.

    Parameters
    ----------
    weave : Weave
        The strands in their order.
    sheet : Sheet
        The paper.
    settings : LineSettings
        Width of each class, and the gap between lines.

    Returns
    -------
    Cloth
        The curves. Streets far outside the sheet are left out.
    """
    network, boxes = weave.ground.network, weave.ground.boxes
    lines = _paper_lines(weave=weave, sheet=sheet)
    bands, tight = make_bands(
        network=network,
        lines=lines,
        widths={
            street: bundle_width(
                strands=weave.strands[street], settings=settings,
            )
            for street in lines
        },
        boxes=boxes,
    )
    outlines = {
        node: outline
        for node, label in sorted(boxes.items())
        if (outline := _outline(
            node=node, network=network, bands=bands, label=label,
        ))
    }
    return Cloth(
        ribbons=_ribbons(weave=weave, bands=bands, settings=settings),
        outlines=outlines,
        labels={node: boxes[node] for node in outlines},
        tight=tight,
    )


def _paper_lines(*, weave: Weave, sheet: Sheet) -> dict[int, LineString]:
    """Put the streets that have lines on paper.

    Parameters
    ----------
    weave : Weave
        The strands.
    sheet : Sheet
        The paper.

    Returns
    -------
    dict[int, LineString]
        Line in mm of each street near the sheet, sorted.
    """
    extent = shapely.box(*sheet.extent)
    return {
        number: sheet.to_paper(geometry=street.line)
        for number, street in sorted(weave.ground.network.streets.items())
        if weave.strands.get(number)
        and street.line.distance(extent) <= OUTSIDE
    }


def _ribbons(
    *, weave: Weave, bands: Mapping[int, Band], settings: LineSettings,
) -> tuple[Ribbon, ...]:
    """Lay the strands along the streets and round the junctions.

    Parameters
    ----------
    weave : Weave
        The strands.
    bands : Mapping[int, Band]
        Bundle of each street that is laid.
    settings : LineSettings
        Width of each class, and the gap between lines.

    Returns
    -------
    tuple[Ribbon, ...]
        The pieces along the streets, then the bends.
    """
    strands = {
        (street, strand.name): strand
        for street in bands
        for strand in weave.strands[street]
    }
    paths = _paths(weave=weave, bands=bands, settings=settings)
    links = {
        node: [pair for pair in pairs if set(pair) <= strands.keys()]
        for node, pairs in sorted(weave.links.items())
        if node not in weave.ground.boxes
    }
    bends, trims = _bends(
        weave=weave,
        paths=paths,
        links=links,
        widths={
            end: settings.widths[strand.kind]
            for end, strand in strands.items()
        },
    )
    along = (
        Ribbon(
            tips=((end, 0), (end, 1)),
            kind=strand.kind,
            routes=strand.routes,
            line=LineString(shortened(
                line=paths[end],
                start=trims.get((end, 0), 0),
                stop=distances_along(line=paths[end])[-1]
                - trims.get((end, 1), 0),
            )),
            width=settings.widths[strand.kind],
        )
        for end, strand in strands.items()
    )
    turning = (
        _bend_ribbon(
            strands=(strands[tips[0][0]], strands[tips[1][0]]),
            tips=tips,
            line=line,
            settings=settings,
        )
        for tips, line in bends
    )
    return *along, *turning


def _paths(
    *, weave: Weave, bands: Mapping[int, Band], settings: LineSettings,
) -> dict[End, Line]:
    """Lay the strands of each street side by side.

    Parameters
    ----------
    weave : Weave
        The strands.
    bands : Mapping[int, Band]
        Bundle of each street that is laid.
    settings : LineSettings
        Width of each class, and the gap between lines.

    Returns
    -------
    dict[End, Line]
        Points in mm from the start of the street, by strand.
    """
    paths = {}
    for street, band in bands.items():
        middle, left = band.middle, band.width / 2
        for strand in weave.strands[street]:
            width = settings.widths[strand.kind]
            paths[street, strand.name] = _beside(
                line=middle, shift=left - width / 2,
            )
            left -= width + settings.gap
    return paths


def _beside(*, line: LineString, shift: float) -> Line:
    """Copy a line some way to its left, with round corners.

    Parameters
    ----------
    line : LineString
        The line.
    shift : float
        How far in mm; negative is to the right.

    Returns
    -------
    Line
        Its points in the same direction.
    """
    base = shapely.get_coordinates(line)
    if abs(shift) < SAME:
        return base
    ways = np.array([base[1] - base[0], base[-1] - base[-2]])
    ways /= np.hypot(*ways.T)[:, None]
    ends = base[[0, -1]] + np.array([
        left_of(way=way) * shift for way in ways
    ])
    more = ways * (abs(shift) + 2 * FILLETS[0])
    longer = LineString([base[0] - more[0], *base, base[-1] + more[1]])
    for fillet in FILLETS:
        moved = _moved(line=longer, shift=shift, fillet=fillet)
        spots = shapely.points(ends)
        start, stop = shapely.line_locate_point(moved, spots)
        if stop - start > SAME and (
            shapely.distance(moved, spots) <= abs(shift) + fillet
        ).all():
            return shortened(
                line=shapely.get_coordinates(moved), start=start, stop=stop,
            )
    return ends


def _moved(*, line: LineString, shift: float, fillet: float) -> LineString:
    """Move a line sideways, and round the corners on the inside of curves.

    Parameters
    ----------
    line : LineString
        The line.
    shift : float
        How far to the left in mm; negative is to the right.
    fillet : float
        Least radius of a corner in mm.

    Returns
    -------
    LineString
        The longest piece that does not fold over, which may be empty.
    """
    beyond = np.copysign(fillet, shift)
    for step in (shift + beyond, -beyond):
        pieces = shapely.get_parts(line.offset_curve(
            -step, quad_segs=ROUND, join_style='round',
        ))
        line = max(pieces, key=shapely.length, default=LineString())
    return shapely.remove_repeated_points(line, tolerance=NEAR)


def _bends(
    *,
    weave: Weave,
    paths: Mapping[End, Line],
    links: Links,
    widths: Mapping[End, float],
) -> tuple[
    list[tuple[tuple[Tip, Tip], LineString]], dict[Tip, float]
]:
    """Join the strands that go on into each other.

    Parameters
    ----------
    weave : Weave
        The strands.
    paths : Mapping[End, Line]
        Points of each strand.
    links : Links
        The strands to join, by node.
    widths : Mapping[End, float]
        Width of each strand in mm.

    Returns
    -------
    tuple[list, dict]
        The tips that each bend joins with its line in mm, and the length
        that goes off each strand at each tip.
    """
    found: list[tuple[tuple[Tip, Tip], LineString]] = []
    trims: dict[Tip, float] = {}
    streets = weave.ground.network.streets
    for node, pairs in links.items():
        sides = {
            end: int(streets[end[0]].end == node)
            for pair in pairs
            for end in pair
        }
        lines, sizes = join(junction=Junction(
            toward={
                end: paths[end][::1 if side else -1]
                for end, side in sides.items()
            },
            links=pairs,
            spots={
                end: spot
                for spot, end in enumerate(ends_round(weave=weave, node=node))
            },
            widths=widths,
        ))
        trims |= {(end, sides[end]): size for end, size in sizes.items()}
        found += (
            (((one, sides[one]), (two, sides[two])), line)
            for (one, two), line in zip(pairs, lines, strict=True)
        )
    return found, trims


def _bend_ribbon(
    *,
    strands: tuple[Strand, Strand],
    tips: tuple[Tip, Tip],
    line: LineString,
    settings: LineSettings,
) -> Ribbon:
    """Make the ribbon of a bend.

    Parameters
    ----------
    strands : tuple[Strand, Strand]
        The strands that it joins.
    tips : tuple[Tip, Tip]
        Their ends that it joins.
    line : LineString
        Its line in mm.
    settings : LineSettings
        Width of each class.

    Returns
    -------
    Ribbon
        The ribbon, with the lesser class of the two.
    """
    one, two = strands
    kind = max(one.kind, two.kind, key=RANK.__getitem__)
    return Ribbon(
        tips=tips,
        kind=kind,
        routes=tuple(sorted({*one.routes} & {*two.routes})),
        line=line,
        width=settings.widths[kind],
    )


def _outline(
    *,
    node: int,
    network: Network,
    bands: Mapping[int, Band],
    label: Sequence[str],
) -> Polygon | None:
    """Draw a box round the ends of its bundles and its label.

    Parameters
    ----------
    node : int
        The node.
    network : Network
        The network.
    bands : Mapping[int, Band]
        Bundle of each street that is laid.
    label : Sequence[str]
        Lines of the label.

    Returns
    -------
    Polygon | None
        A convex shape in mm, which holds the label in its middle. None
        when no bundle ends there.
    """
    fronts = [
        bands[street].front(side=side)
        for street in network.at(node=node)
        if street in bands
        for side, end in enumerate(
            (network.streets[street].start, network.streets[street].end),
        )
        if end == node
    ]
    if not fronts:
        return None
    outline: Polygon = shapely.union_all(fronts).convex_hull.buffer(EDGE)
    for _ in range(TRIES):
        room = _label_room(shape=outline, label=label)
        if room.within(outline):
            break
        outline = cast(Polygon, outline.union(room).convex_hull)
    return outline


def _label_room(*, shape: Polygon, label: Sequence[str]) -> Polygon:
    """Return the room that a label takes in the middle of a shape.

    Parameters
    ----------
    shape : Polygon
        The shape in mm.
    label : Sequence[str]
        Lines of the label.

    Returns
    -------
    Polygon
        A rectangle.
    """
    middle = shape.centroid
    across = (max(map(len, label)) * TYPE * LETTER + SPARE[0]) / 2
    down = (len(label) * TYPE * LEADING + SPARE[1]) / 2
    return shapely.box(
        middle.x - across, middle.y - down, middle.x + across, middle.y + down,
    )
