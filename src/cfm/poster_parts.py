"""What the poster says about the routes, from the tables of the build."""
import pandas as pd
import shapely

from cfm.counts import COACH_ROUTE
from cfm.frequency import RANK, Frequency
from cfm.lettering import LabelInputs
from cfm.often import list_calls, list_through, route_words, through_problems
from cfm.poster import PosterParts
from cfm.poster_settings import PosterSettings
from cfm.route_list import TagStyle, list_routes


def poster_parts(
    *, inputs: LabelInputs, times: pd.DataFrame, words: PosterSettings,
) -> tuple[PosterParts, list[str]]:
    """Make what goes round the map on the poster.

    Parameters
    ----------
    inputs : LabelInputs
        What the drawings are made from.
    times : pd.DataFrame
        The buses, with their time at each stop.
    words : PosterSettings
        The words of the poster.

    Returns
    -------
    tuple[PosterParts, list[str]]
        The parts, and the problems of the list.
    """
    layout, lines = inputs.layout, inputs.settings.lines
    stops = inputs.tables.stops
    drawn = {
        route: layout.routes[pattern]
        for pattern, route in layout.tagged.items()
    }
    kinds = layout.counts.groupby('route')['kind'].agg(
        lambda found: min(map(Frequency, found), key=RANK.__getitem__),
    )
    own = list_through(
        patterns=inputs.tables.patterns,
        times=times,
        names=dict(zip(stops['stop_id'], stops['name'], strict=True)),
        routes=layout.tagged,
        between=words.between,
    )
    often = route_words(
        own=own,
        calls=list_calls(
            patterns=inputs.tables.patterns,
            times=times,
            inside=set(stops.loc[
                stops.within(shapely.box(*inputs.settings.sheet.extent)),
                'stop_id',
            ]),
            routes=layout.tagged,
        ),
        band=lines.band,
        lines=drawn,
    )
    shown = [
        route
        for route in dict.fromkeys(drawn)
        if drawn[route] in kinds.index and route != COACH_ROUTE
    ]
    entries, problems = list_routes(
        words={route: often.get(route, '') for route in shown},
        kinds={
            route: kinds[line]
            for route, line in drawn.items()
            if line in kinds.index
        },
        ends=words.ends,
    )
    return PosterParts(
        words=words,
        entries=entries,
        style=TagStyle(
            signs=inputs.signs, tags=inputs.labels.tags, lines=lines,
        ),
        labels=inputs.labels,
        week=inputs.tables.week,
    ), problems + through_problems(
        routes=shown, found=set(often), between=words.between,
    )
