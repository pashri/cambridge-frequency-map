"""What the tag of each route says."""
from collections.abc import Mapping
from typing import Final, NamedTuple

import pandas as pd

from cfm.counts import COACH_ROUTE
from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.label_settings import TagSettings
from cfm.typeface import text_width

EVENING: Final[int] = 21 * 3600  # seconds after midnight
LETTER_GAP: Final[float] = 0.2  # mm between the number and the letters
ROUND_ENDS: Final[float] = 0.4  # mm more for a tag with round ends
WEEKDAYS: Final[tuple[str, ...]] = WEEKDAY_COLUMNS[:5]
SUNDAY: Final[str] = WEEKDAY_COLUMNS[6]


class Sign(NamedTuple):
    """The tag of a route.

    Attributes
    ----------
    number : str
        The route's number.
    letters : str
        ``e`` when the last bus of the weekdays starts before nine in the
        evening and ``s`` when none runs on Sunday, or both. Empty for a
        route that does not run every weekday.
    rounded : bool
        Whether its ends are round.
    width : float
        Its width in mm.
    """

    number: str
    letters: str
    rounded: bool
    width: float


def make_signs(
    *, tagged: Mapping[str, str], times: pd.DataFrame, settings: TagSettings,
) -> dict[str, Sign]:
    """Write the tag of each route.

    Parameters
    ----------
    tagged : Mapping[str, str]
        Route of each pattern, from `tag_routes`.
    times : pd.DataFrame
        ``pattern_id``, ``departure`` and a flag for each day.
    settings : TagSettings
        Sizes of the tags, and those with round ends.

    Returns
    -------
    dict[str, Sign]
        The tags by route, in order. Coaches have none.
    """
    routes = times['pattern_id'].map(tagged)
    signs = {}
    for route, buses in times.groupby(routes):
        if route == COACH_ROUTE:
            continue
        number = str(route).partition(':')[2]
        letters = _letters(buses=buses)
        rounded = route in settings.rounded
        signs[str(route)] = Sign(
            number=number,
            letters=letters,
            rounded=rounded,
            width=_width(
                number=number, letters=letters, settings=settings,
            ) + (ROUND_ENDS if rounded else 0),
        )
    return signs


def coach_sign(*, settings: TagSettings) -> Sign:
    """Write the tag of the coaches.

    Parameters
    ----------
    settings : TagSettings
        Sizes of the tags.

    Returns
    -------
    Sign
        The tag.
    """
    width = _width(number=COACH_ROUTE, letters='', settings=settings)
    return Sign(COACH_ROUTE, '', True, width + ROUND_ENDS)


def sign_problems(
    *, signs: Mapping[str, Sign], settings: TagSettings,
) -> list[str]:
    """Find the wrong routes with round ends, and tags that look the same.

    Parameters
    ----------
    signs : Mapping[str, Sign]
        The tags by route.
    settings : TagSettings
        The routes with round ends.

    Returns
    -------
    list[str]
        One problem for each route that is not in the timetable, and one
        for each set of routes with the same tag. Empty when fine.
    """
    alike: dict[tuple[str, bool], list[str]] = {}
    for route, sign in sorted(signs.items()):
        alike.setdefault((sign.number, sign.rounded), []).append(route)
    return [
        *(
            f'rounded in labels.toml: no route {route} in the timetable'
            for route in settings.rounded
            if route not in signs
        ),
        *(
            f'{" and ".join(routes)} have the same tag; add one to rounded '
            'in labels.toml'
            for routes in alike.values()
            if len(routes) > 1
        ),
    ]


def _letters(*, buses: pd.DataFrame) -> str:
    """Write the letters of a route.

    Parameters
    ----------
    buses : pd.DataFrame
        Its buses, with ``departure`` and a flag for each day.

    Returns
    -------
    str
        The letters.
    """
    if not buses[list(WEEKDAYS)].any().all():
        return ''
    last = buses.loc[buses[list(WEEKDAYS)].any(axis=1), 'departure'].max()
    return (
        ('e' if last < EVENING else '')
        + ('' if buses[SUNDAY].any() else 's')
    )


def _width(*, number: str, letters: str, settings: TagSettings) -> float:
    """Measure a tag with square ends.

    Parameters
    ----------
    number : str
        Its number.
    letters : str
        Its letters.
    settings : TagSettings
        The sizes.

    Returns
    -------
    float
        Its width in mm.
    """
    width = text_width(text=number, size=settings.number, bold=True)
    if letters:
        width += LETTER_GAP + text_width(
            text=letters, size=settings.letters, bold=True,
        )
    return width + 2 * settings.pad
