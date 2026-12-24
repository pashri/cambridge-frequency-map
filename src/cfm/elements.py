"""SVG building blocks."""
from collections.abc import Sequence
from xml.etree.ElementTree import Element, SubElement

import shapely
from shapely import LinearRing, LineString, Polygon
from shapely.geometry.base import BaseGeometry


def fmt(value: object) -> str:
    """Write a value for an SVG attribute, floats to two places at most.

    Parameters
    ----------
    value : object
        The value to write.

    Returns
    -------
    str
        The value as text, with trailing zeros dropped from a float.
    """
    if isinstance(value, float):
        return f'{round(value, 2) + 0.0:.2f}'.rstrip('0').rstrip('.')
    return str(value)


def add(
    parent: Element,
    tag: str,
    text: str | None = None,
    /,
    **attrs: object,
) -> Element:
    """Append a child, turning ``a_b`` keywords into ``a-b`` attributes.

    Parameters
    ----------
    parent : Element
        The element to append to.
    tag : str
        The child's tag.
    text : str | None
        The child's text.
    **attrs : object
        Attributes, in order; those that are None are left out. A trailing
        underscore is dropped, as in ``class_``.

    Returns
    -------
    Element
        The new child.
    """
    node = SubElement(
        parent,
        tag,
        {
            key.rstrip('_').replace('_', '-'): fmt(value)
            for key, value in attrs.items()
            if value is not None
        },
    )
    node.text = text
    return node


def path_data(*, geometry: BaseGeometry) -> str:
    """Return the ``d`` of a path along lines or around areas.

    Parameters
    ----------
    geometry : BaseGeometry
        Lines or polygons, single or multiple, in mm.

    Returns
    -------
    str
        The path data. Holes are rings of their own, so fill the path with
        the ``evenodd`` rule.
    """
    return ''.join(
        _ring_data(rings=[part.exterior, *part.interiors])
        if isinstance(part, Polygon)
        else _line_data(line=part)
        for part in shapely.get_parts(geometry)
        if not part.is_empty
    )


def _ring_data(*, rings: Sequence[LinearRing]) -> str:
    """Return path data around closed rings.

    Parameters
    ----------
    rings : Sequence[LinearRing]
        The rings.

    Returns
    -------
    str
        The path data.
    """
    return ''.join(
        f'{_line_data(line=LineString(ring.coords[:-1]))}Z' for ring in rings
    )


def _line_data(*, line: LineString) -> str:
    """Return path data along one line.

    Parameters
    ----------
    line : LineString
        The line.

    Returns
    -------
    str
        The path data.
    """
    first, *rest = (f'{fmt(x)} {fmt(y)}' for x, y in line.coords)
    return f'M{first}L{" ".join(rest)}'
