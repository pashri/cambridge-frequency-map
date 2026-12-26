"""The lines of each drawing, planned from the network and the counts."""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import shapely
from shapely import Point

from cfm.bundles import (
    AREA_STREET,
    Turns,
    area_modes,
    build_weave,
    bundle_width,
    choose_modes,
    class_strands,
    own_strands,
    route_turns,
)
from cfm.corrections import Area, Corrections
from cfm.frequency import RANK, Frequency
from cfm.hiding import hidden_parts
from cfm.network import Network, StreetChain
from cfm.order import order_strands
from cfm.ribbons import Cloth, Members, Ribbon, lay
from cfm.room import Ground, fold_stubs, make_room, merge_box
from cfm.runs import joined_ribbons
from cfm.settings import Settings
from cfm.sheet import Sheet, inset_sheet, sheet_from

type Modes = Mapping[int, bool]  # by street, whether it has a line per class


@dataclass(frozen=True, kw_only=True)
class View:
    """One of the drawings.

    Attributes
    ----------
    name : str
        ``main``, ``centre``, ``station`` or ``hospital``.
    sheet : Sheet
        Its paper.
    own : bool
        Whether each route has its own line on every street that is not in
        an area of the corrections.
    """

    name: str
    sheet: Sheet
    own: bool


@dataclass(frozen=True, kw_only=True)
class LayoutTables:
    """What the lines are made from.

    Attributes
    ----------
    network : Network
        The merged streets.
    chains : tuple[StreetChain, ...]
        The streets that each piece of a run follows.
    counts : pd.DataFrame
        ``street``, ``route`` and ``kind``.
    routes : Mapping[str, str]
        Route of each pattern, as it is drawn.
    tagged : Mapping[str, str]
        Route of each pattern, as its tag shows it.
    """

    network: Network
    chains: tuple[StreetChain, ...]
    counts: pd.DataFrame
    routes: Mapping[str, str]
    tagged: Mapping[str, str]


def views(*, settings: Settings) -> tuple[View, ...]:
    """List the drawings.

    Parameters
    ----------
    settings : Settings
        The map's settings.

    Returns
    -------
    tuple[View, ...]
        The main map, the city centre, the station and the hospital.
    """
    insets = settings.insets
    return (
        View(name='main', sheet=sheet_from(settings=settings), own=False),
        *(
            View(
                name=name,
                sheet=inset_sheet(extent=extent, scale=insets.scale),
                own=True,
            )
            for name, extent in (
                ('centre', insets.centre), ('station', insets.station),
                ('hospital', insets.hospital),
            )
        ),
    )


def plan_view(
    *,
    view: View,
    tables: LayoutTables,
    corrections: Corrections,
    settings: Settings,
) -> tuple[Cloth, list[str]]:
    """Lay out the lines of a drawing.

    Parameters
    ----------
    view : View
        The drawing.
    tables : LayoutTables
        The network, and the routes on it.
    corrections : Corrections
        The corrections. Those of other drawings are left out.
    settings : Settings
        The map's settings.

    Returns
    -------
    tuple[Cloth, list[str]]
        The lines on paper, and one problem for each box that is not as
        asked, each area that changes nothing, each street whose lines
        changed after room was made for them, each junction on the sheet
        where bundles overlap, and each line on it that another hides.
    """
    kinds = _kinds(counts=tables.counts)
    ground, problems = _boxed(
        view=view, tables=tables, corrections=corrections, settings=settings,
    )
    before = _modes(
        view=view,
        ground=ground,
        routes=tables.routes,
        kinds=kinds,
        corrections=corrections,
        settings=settings,
    )[1]
    ground = _roomy(
        ground=ground,
        widths={
            street: bundle_width(
                strands=(class_strands if by_class else own_strands)(
                    kinds=kinds.get(street, {}),
                ),
                settings=settings.lines,
            )
            for street, by_class in before.items()
        },
        scale=view.sheet.scale,
        smooth=settings.network.smooth,
    )
    turns, modes = _modes(
        view=view,
        ground=ground,
        routes=tables.routes,
        kinds=kinds,
        corrections=corrections,
        settings=settings,
    )
    cloth = lay(
        weave=order_strands(weave=build_weave(
            ground=ground, kinds=kinds, turns=turns, by_class=modes,
        )),
        sheet=view.sheet,
        settings=settings.lines,
    )
    cloth = replace(
        cloth, members=_members(chains=ground.chains, tables=tables),
    )
    problems += _idle_areas(
        view=view, network=ground.network, areas=corrections.areas,
    )
    problems += _changes(network=ground.network, before=before, after=modes)
    problems += _overlaps(ground=ground, cloth=cloth, sheet=view.sheet)
    problems += _hidden(cloth=cloth, sheet=view.sheet)
    return cloth, [f'{view.name}: {problem}' for problem in problems]


def _kinds(*, counts: pd.DataFrame) -> dict[int, dict[str, Frequency]]:
    """Look up the class of each route on each street.

    Parameters
    ----------
    counts : pd.DataFrame
        ``street``, ``route`` and ``kind``.

    Returns
    -------
    dict[int, dict[str, Frequency]]
        The classes by street and route.
    """
    kinds: defaultdict[int, dict[str, Frequency]] = defaultdict(dict)
    for street, route, kind in zip(
        counts['street'].tolist(), counts['route'], counts['kind'],
        strict=True,
    ):
        kinds[street][route] = Frequency(kind)
    return dict(kinds)


def _members(
    *, chains: Sequence[StreetChain], tables: LayoutTables,
) -> Members:
    """Find the routes that each drawn route stands for on each street.

    Parameters
    ----------
    chains : Sequence[StreetChain]
        The streets that each piece of a run follows.
    tables : LayoutTables
        The route of each pattern, as drawn and as its tag shows it.

    Returns
    -------
    Members
        The routes, sorted, by street and drawn route.
    """
    found: defaultdict[int, defaultdict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set),
    )
    for chain in chains:
        drawn = tables.routes[chain.pattern_id]
        for visit in chain.visits:
            found[visit.street][drawn].add(tables.tagged[chain.pattern_id])
    return {
        street: {
            drawn: tuple(sorted(routes))
            for drawn, routes in sorted(found[street].items())
        }
        for street in sorted(found)
    }


def _boxed(
    *,
    view: View,
    tables: LayoutTables,
    corrections: Corrections,
    settings: Settings,
) -> tuple[Ground, list[str]]:
    """Put the boxes of a drawing on the network.

    Parameters
    ----------
    view : View
        The drawing.
    tables : LayoutTables
        The network.
    corrections : Corrections
        The boxes.
    settings : Settings
        The map's settings.

    Returns
    -------
    tuple[Ground, list[str]]
        The ground, and the problems with the boxes.
    """
    ground = Ground(network=tables.network, chains=tables.chains, boxes={})
    problems = []
    for box in corrections.boxes:
        if view.name in box.views:
            ground, found = merge_box(
                ground=ground, box=box, smooth=settings.network.smooth,
            )
            problems += found
    return ground, problems


def _modes(
    *,
    view: View,
    ground: Ground,
    routes: Mapping[str, str],
    kinds: Mapping[int, Mapping[str, Frequency]],
    corrections: Corrections,
    settings: Settings,
) -> tuple[Turns, Modes]:
    """Find where routes turn, and which streets have a line per class.

    Parameters
    ----------
    view : View
        The drawing.
    ground : Ground
        The ground.
    routes : Mapping[str, str]
        Route of each pattern.
    kinds : Mapping[int, Mapping[str, Frequency]]
        Class of each route on each street.
    corrections : Corrections
        The areas with a line per class.
    settings : Settings
        The map's settings.

    Returns
    -------
    tuple[Turns, Modes]
        The turns by node, and the choice for each street.
    """
    turns = route_turns(ground=ground, routes=routes, kinds=kinds)
    if view.own:
        return turns, area_modes(network=ground.network, areas=[
            area for area in corrections.areas if view.name in area.views
        ])
    return turns, choose_modes(
        ground=ground, kinds=kinds, turns=turns, settings=settings.lines,
    )


def _idle_areas(
    *, view: View, network: Network, areas: Sequence[Area],
) -> list[str]:
    """Find the areas that do nothing in a drawing that they name.

    Parameters
    ----------
    view : View
        The drawing.
    network : Network
        The streets, as they are drawn.
    areas : Sequence[Area]
        The areas of every drawing.

    Returns
    -------
    list[str]
        One problem for each area, empty when fine.
    """
    problems = []
    for area in areas:
        if view.name not in area.views:
            continue
        if not view.own:
            problem = 'does nothing in this drawing'
        elif not any(area_modes(network=network, areas=[area]).values()):
            problem = (
                f'no street under {AREA_STREET:g} m has its middle in it'
            )
        else:
            continue
        problems.append(f'by_class "{area.name}": {problem}')
    return problems


def _roomy(
    *,
    ground: Ground,
    widths: Mapping[int, float],
    scale: int,
    smooth: float,
) -> Ground:
    """Fold away what is too short to draw, and make room for the rest.

    Parameters
    ----------
    ground : Ground
        The ground.
    widths : Mapping[int, float]
        Width of the bundle on each street in mm.
    scale : int
        Ground distance over paper distance.
    smooth : float
        Distance that a street is smoothed over when it moves, in metres.

    Returns
    -------
    Ground
        The ground with room.
    """
    return make_room(
        ground=fold_stubs(
            ground=ground, widths=widths, scale=scale, smooth=smooth,
        ),
        widths=widths,
        scale=scale,
        smooth=smooth,
    )


def _changes(
    *, network: Network, before: Modes, after: Modes,
) -> list[str]:
    """Find the streets whose lines are not those that room was made for.

    Parameters
    ----------
    network : Network
        The streets that are left.
    before, after : Modes
        Whether each street has a line per class.

    Returns
    -------
    list[str]
        One problem for each street, empty when fine.
    """
    problems = []
    for street, by_class in after.items():
        if before[street] != by_class:
            middle = network.streets[street].line.interpolate(
                0.5, normalized=True,
            )
            problems.append(
                f'the street at {_place(point=middle)} has a line per '
                f'{"class" if by_class else "route"}, but room was made '
                f'for one per {"route" if by_class else "class"}',
            )
    return problems


def _overlaps(*, ground: Ground, cloth: Cloth, sheet: Sheet) -> list[str]:
    """Name the junctions on the sheet where lines overlap.

    Parameters
    ----------
    ground : Ground
        The ground.
    cloth : Cloth
        The lines.
    sheet : Sheet
        The sheet.

    Returns
    -------
    list[str]
        One problem for each, empty when fine.
    """
    extent = shapely.box(*sheet.extent)
    points = [ground.network.nodes[node] for node in cloth.tight]
    return [
        f'the lines overlap at the junction at {_place(point=point)}'
        for point in points
        if point.within(extent)
    ]


def _hidden(*, cloth: Cloth, sheet: Sheet) -> list[str]:
    """Name the lines on the sheet that lie under another.

    Parameters
    ----------
    cloth : Cloth
        The lines.
    sheet : Sheet
        The sheet.

    Returns
    -------
    list[str]
        One problem for each part that is hidden, empty when fine. Lines
        that join, that cross at a steep angle or that are under a box do
        not count.
    """
    ribbons, extent = cloth.ribbons, shapely.box(*sheet.extent)
    boxes = shapely.union_all(list(cloth.outlines.values()))
    problems = []
    for over, under in _over_and_under(ribbons=ribbons):
        for part in hidden_parts(
            over=over.line,
            under=under.line.difference(boxes),
            widths=(over.width, under.width),
        ):
            place = sheet.to_ground(
                geometry=part.interpolate(0.5, normalized=True),
            )
            if place.within(extent):
                problems.append(
                    f'{_name(ribbon=over)} hides {_name(ribbon=under)} '
                    f'at {_place(point=place)}',
                )
    return problems


def _over_and_under(
    *, ribbons: Sequence[Ribbon],
) -> list[tuple[Ribbon, Ribbon]]:
    """Pair the ribbons that are near each other and do not join.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        The ribbons.

    Returns
    -------
    list[tuple[Ribbon, Ribbon]]
        The one with the better class first in each pair.
    """
    lines = np.array([ribbon.line for ribbon in ribbons], dtype=object)
    joined = joined_ribbons(ribbons=ribbons)
    pairs = shapely.STRtree(lines).query(
        lines,
        predicate='dwithin',
        distance=max((ribbon.width for ribbon in ribbons), default=0),
    )
    return [
        (ribbons[over], ribbons[under])
        for over, under in sorted(zip(*pairs.tolist(), strict=True))
        if (RANK[ribbons[over].kind], over)
        < (RANK[ribbons[under].kind], under)
        and under not in joined[over]
        and not set(ribbons[over].tips) & set(ribbons[under].tips)
    ]


def _name(*, ribbon: Ribbon) -> str:
    """Name a line by its class and its routes.

    Parameters
    ----------
    ribbon : Ribbon
        A piece of the line.

    Returns
    -------
    str
        The name.
    """
    return f'the {ribbon.kind.value} line of {", ".join(ribbon.routes)}'


def _place(*, point: Point) -> str:
    """Write a place in whole metres.

    Parameters
    ----------
    point : Point
        The place.

    Returns
    -------
    str
        Its easting and northing.
    """
    return f'{point.x:.0f}, {point.y:.0f}'
