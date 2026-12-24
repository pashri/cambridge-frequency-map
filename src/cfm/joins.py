"""Bends at a junction, in the order of the lines that they join."""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Final, NamedTuple

import numpy as np
import shapely
from shapely import LineString, Point

from cfm.bends import LONGEST, SAME, Bend, bend_at, make_bend, shortened
from cfm.bundles import End
from cfm.draft import Line, distances_along
from cfm.hiding import hidden_parts
from cfm.order import cross

TRIALS: Final[tuple[float, ...]] = (0, 1, 2, 3, 4, 5)  # mm that go off the
# lines of a street, tried in turn where bends cross
ROUNDS: Final[int] = 2  # times that each two streets are tried
GENTLE: Final[float] = 0.8  # mm; least radius of a bend that is tried, unless
# one at the node is sharper
APART: Final[float] = 0.5  # mm from the end of a line; bends from there may
# touch up to here

type Link = tuple[End, End]
type Faults = tuple[int, int]  # needless crossings, and lines that are hidden
type Trims = tuple[float, float]  # mm off the lines of two streets


@dataclass(frozen=True, kw_only=True)
class Junction:
    """The strands that meet at a node.

    Attributes
    ----------
    toward : Mapping[End, Line]
        Points of each strand in mm, towards the node.
    links : Sequence[tuple[End, End]]
        The strands that go on into each other.
    spots : Mapping[End, int]
        Place of each strand, clockwise round the node.
    widths : Mapping[End, float]
        Width of each strand in mm.
    """

    toward: Mapping[End, Line]
    links: Sequence[Link]
    spots: Mapping[End, int]
    widths: Mapping[End, float]


class Joint(NamedTuple):
    """A bend, and as much of its lines as any bend may take.

    Attributes
    ----------
    bend : Bend
        The bend.
    reach : LineString
        The bend with the last of its lines.
    """

    bend: Bend
    reach: LineString


def join(
    *, junction: Junction,
) -> tuple[list[LineString], dict[End, float]]:
    """Join the strands of a junction with bends that keep their order.

    Parameters
    ----------
    junction : Junction
        The strands.

    Returns
    -------
    tuple[list[LineString], dict[End, float]]
        Line of each link in mm, and the length that goes off each strand.
    """
    groups: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
    for place, (one, two) in enumerate(junction.links):
        groups[one[0], two[0]].append(place)
    joints: dict[int, Joint] = {}
    for places in groups.values():
        joints |= _side_by_side(junction=junction, places=places)
    for places in [*groups.values()] * ROUNDS:
        joints = _untangled(junction=junction, joints=joints, places=places)
    bends = [joints[place].bend for place in range(len(junction.links))]
    most = _most_trims(links=junction.links, bends=bends)
    return [
        _whole(link=link, bend=bend, toward=junction.toward, most=most)
        for link, bend in zip(junction.links, bends, strict=True)
    ], most


def _side_by_side(
    *, junction: Junction, places: Sequence[int],
) -> dict[int, Joint]:
    """Bend the links between two streets from the same place on each.

    Parameters
    ----------
    junction : Junction
        The strands.
    places : Sequence[int]
        Places of the links between the two streets.

    Returns
    -------
    dict[int, Joint]
        The bends by place.
    """
    alone = [
        make_bend(
            one=junction.toward[one], two=junction.toward[two],
        ).trims
        for one, two in (junction.links[place] for place in places)
    ]
    first, second = zip(*alone, strict=True)
    return _bent(
        junction=junction, places=places, trims=(max(first), max(second)),
    )


def _bent(
    *, junction: Junction, places: Sequence[int], trims: Trims,
) -> dict[int, Joint]:
    """Bend some links with a given length off their lines.

    Parameters
    ----------
    junction : Junction
        The strands.
    places : Sequence[int]
        Places of the links.
    trims : tuple[float, float]
        The length in mm, for the first street and for the second.

    Returns
    -------
    dict[int, Joint]
        The bends by place.
    """
    joints = {}
    for place in places:
        link = one, two = junction.links[place]
        bend = bend_at(
            one=junction.toward[one], two=junction.toward[two], trims=trims,
        )
        joints[place] = Joint(bend=bend, reach=_whole(
            link=link,
            bend=bend,
            toward=junction.toward,
            most=dict.fromkeys(link, LONGEST),
        ))
    return joints


def _untangled(
    *,
    junction: Junction,
    joints: dict[int, Joint],
    places: Sequence[int],
) -> dict[int, Joint]:
    """Move the bends between two streets until they have fewest faults.

    Needless crossings count first, and then lines that hide each other.

    Parameters
    ----------
    junction : Junction
        The strands.
    joints : dict[int, Joint]
        The bends by place.
    places : Sequence[int]
        Places of the links between the two streets.

    Returns
    -------
    dict[int, Joint]
        The bends, moved as little as it takes. None gets sharper than
        `GENTLE` or the sharpest there was at the node.
    """
    fewest = _faults(junction=junction, joints=joints, places=places)
    now = np.max([joints[place].bend.trims for place in places], axis=0)
    least = min(GENTLE, *(joint.bend.radius for joint in joints.values()))
    for trims in sorted(
        product(TRIALS, TRIALS),
        key=lambda trims: float(np.abs(now - trims).sum()),
    ):
        if not any(fewest):
            break
        moved = _bent(junction=junction, places=places, trims=trims)
        if min(joint.bend.radius for joint in moved.values()) < least:
            continue
        found = _faults(
            junction=junction, joints=joints | moved, places=places,
        )
        if found < fewest:
            fewest, joints = found, joints | moved
    return joints


def _faults(
    *,
    junction: Junction,
    joints: Mapping[int, Joint],
    places: Sequence[int],
) -> Faults:
    """Count the bends that cross needlessly, and those that hide another.

    Parameters
    ----------
    junction : Junction
        The strands.
    joints : Mapping[int, Joint]
        The bends by place.
    places : Sequence[int]
        Places of the links to look at, against all.

    Returns
    -------
    tuple[int, int]
        Pairs of links.
    """
    links = junction.links
    lines = np.array([joints[place].reach for place in range(len(links))])
    widths = np.array([
        min(junction.widths[end] for end in link) for link in links
    ])
    ones, twos = np.triu_indices(len(links), 1)
    ours = np.isin(ones, places) | np.isin(twos, places)
    ones, twos = ones[ours], twos[ours]
    near = shapely.dwithin(
        lines[ones], lines[twos], (widths[ones] + widths[twos]) / 2,
    )
    pairs = list(zip(ones[near], twos[near], strict=True))
    return (
        sum(
            _tangled(
                links=(links[one], links[two]),
                lines=(lines[one], lines[two]),
                spots=junction.spots,
            )
            for one, two in pairs
        ),
        sum(
            _hidden(
                lines=(lines[one], lines[two]),
                widths=(widths[one], widths[two]),
            )
            for one, two in pairs
            if not set(links[one]) & set(links[two])
        ),
    )


def _hidden(
    *, lines: tuple[LineString, LineString], widths: tuple[float, float],
) -> bool:
    """Tell whether the wider of two bends hides the other.

    Parameters
    ----------
    lines : tuple[LineString, LineString]
        The line of each.
    widths : tuple[float, float]
        Their widths in mm.

    Returns
    -------
    bool
        Whether a part of it is hidden.
    """
    over = int(widths[1] > widths[0])
    under = 1 - over
    return bool(hidden_parts(
        over=lines[over],
        under=lines[under],
        widths=(widths[over], widths[under]),
    ))


def _tangled(
    *,
    links: tuple[Link, Link],
    lines: tuple[LineString, LineString],
    spots: Mapping[End, int],
) -> bool:
    """Tell whether two bends cross needlessly.

    Parameters
    ----------
    links : tuple[tuple[End, End], tuple[End, End]]
        The two links.
    lines : tuple[LineString, LineString]
        The line of each.
    spots : Mapping[End, int]
        Place of each strand round the node.

    Returns
    -------
    bool
        Whether they cross though the order lets them pass. Bends that
        start as one line and part do not cross.
    """
    tips = [
        Point(lines[0].coords[-side])
        for side, end in enumerate(links[0])
        if end in links[1]
    ]
    meets = [
        part
        for part in shapely.get_parts(lines[0].intersection(lines[1]))
        if part.geom_type == 'Point'
    ]
    found = sum(
        all(meet.distance(tip) > APART for tip in tips) for meet in meets
    )
    return found > cross(one=links[0], two=links[1], spots=spots)


def _most_trims(
    *, links: Sequence[Link], bends: Sequence[Bend],
) -> dict[End, float]:
    """Find the most that any bend at a node takes off each strand.

    Parameters
    ----------
    links : Sequence[tuple[End, End]]
        The strands that are joined.
    bends : Sequence[Bend]
        Their bends.

    Returns
    -------
    dict[End, float]
        Length in mm by strand.
    """
    sizes: defaultdict[End, list[float]] = defaultdict(list)
    for link, bend in zip(links, bends, strict=True):
        for end, size in zip(link, bend.trims, strict=True):
            sizes[end].append(size)
    return {end: max(found) for end, found in sizes.items()}


def _whole(
    *,
    link: Link,
    bend: Bend,
    toward: Mapping[End, Line],
    most: Mapping[End, float],
) -> LineString:
    """Make a bend reach the strands that are shorter than it needs.

    Parameters
    ----------
    link : tuple[End, End]
        The two strands.
    bend : Bend
        Their bend.
    toward : Mapping[End, Line]
        Points of each strand, towards the junction.
    most : Mapping[End, float]
        Length in mm that is off each strand.

    Returns
    -------
    LineString
        The bend, with the part of each strand up to it.
    """
    tails = []
    for end, size in zip(link, bend.trims, strict=True):
        line = toward[end]
        length = distances_along(line=line)[-1]
        tails.append(
            shortened(
                line=line,
                start=max(length - most[end], 0),
                stop=length - size,
            )[:-1]
            if size < most[end]
            else np.empty((0, 2))
        )
    points = np.vstack([tails[0], bend.points, tails[1][::-1]])
    moved = np.hypot(*np.diff(points, axis=0).T) > SAME
    return LineString(points[np.r_[True, moved]])
