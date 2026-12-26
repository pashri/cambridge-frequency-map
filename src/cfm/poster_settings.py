"""The words round the map on the poster."""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cfm.config import read_toml
from cfm.settings import SettingsError, key_problems

type Ends = tuple[tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True, kw_only=True)
class PosterSettings:
    """Everything in ``poster.toml``.

    Attributes
    ----------
    title, subtitle : str
        The heading.
    captions : Mapping[str, str]
        What is over each inset, by the name of its drawing.
    ends : Mapping[str, str]
        Where each route starts and ends, in words.
    places : Mapping[str, tuple[str, ...]]
        Names of the stops of a place that has several.
    between : Mapping[str, Ends]
        Names of the stops at each of these ends, to count the buses between.
    """

    title: str
    subtitle: str
    captions: Mapping[str, str]
    ends: Mapping[str, str]
    places: Mapping[str, tuple[str, ...]]
    between: Mapping[str, Ends]


def load_poster(*, path: Path) -> PosterSettings:
    """Read the words of the poster.

    Parameters
    ----------
    path : Path
        The TOML file.

    Returns
    -------
    PosterSettings
        The words.

    Raises
    ------
    SettingsError
        If a key is missing or unknown, or a value is not a text.
    """
    values = read_toml(path=path)
    problems = key_problems(kind=PosterSettings, table=values, prefix='')
    problems += [
        f'{name} is not {words}'
        for names, check, words in (
            (('title', 'subtitle'), _is_text, 'a text'),
            (('captions', 'ends'), _are_texts, 'a table of texts'),
            (('places',), _are_lists, 'a table of lists of texts'),
            (('between',), _are_pairs, 'a table of pairs'),
        )
        for name in names
        if name in values and not check(value=values[name])
    ]
    if problems:
        raise SettingsError(f'{path}: {", ".join(problems)}')
    places = {
        place: tuple(names) for place, names in values['places'].items()
    }
    values['places'] = places
    values['between'] = {
        route: tuple(places.get(name, (name,)) for name in pair)
        for route, pair in values['between'].items()
    }
    return PosterSettings(**values)


def _is_text(*, value: Any) -> bool:
    """Decide if a value is a text with something in it.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True when it is.
    """
    return isinstance(value, str) and bool(value.strip())


def _are_texts(*, value: Any) -> bool:
    """Decide if a value is a table of texts.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True when it is.
    """
    return isinstance(value, dict) and all(
        _is_text(value=text) for text in value.values()
    )


def _are_pairs(*, value: Any) -> bool:
    """Decide if a value is a table with two texts for each key.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True when it is.
    """
    return _are_lists(value=value) and all(
        len(pair) == 2 for pair in value.values()
    )


def _are_lists(*, value: Any) -> bool:
    """Decide if a value is a table with some texts for each key.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True when it is.
    """
    return isinstance(value, dict) and all(
        isinstance(names, list)
        and bool(names)
        and all(_is_text(value=text) for text in names)
        for names in value.values()
    )
