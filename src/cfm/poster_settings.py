"""The words round the map on the poster."""
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from cfm.config import read_toml
from cfm.settings import SettingsError, key_problems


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
        Where each route starts and ends.
    """

    title: str
    subtitle: str
    captions: Mapping[str, str]
    ends: Mapping[str, str]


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
        f'{field.name} is not {"a table of texts" if table else "a text"}'
        for field in fields(PosterSettings)
        if field.name in values
        and not (_are_texts if (
            table := field.name in ('captions', 'ends')
        ) else _is_text)(value=values[field.name])
    ]
    if problems:
        raise SettingsError(f'{path}: {", ".join(problems)}')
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
