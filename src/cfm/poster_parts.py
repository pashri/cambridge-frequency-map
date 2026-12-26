"""What the poster says about the routes, from the tables of the build."""
import pandas as pd
import shapely

from cfm.frequency import RANK, Frequency
from cfm.lettering import LabelInputs
from cfm.often import list_calls, route_words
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
    often = route_words(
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
        thresholds=lines.thresholds,
        lines=drawn,
    )
    entries, problems = list_routes(
        words={
            route: text
            for route, text in often.items()
            if drawn[route] in kinds.index
        },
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
    ), problems
