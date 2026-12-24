"""Tests for cutting bundles back where they meet."""
from collections.abc import Callable, Mapping

import pytest
import shapely
from shapely import LineString

from cfm.bands import Band, make_bands
from cfm.network import Network

CROSS: dict[int, tuple[int, int]] = {
    1: (0, 1), 2: (2, 0), 3: (0, 3), 4: (4, 0),
}

type NetworkMaker = Callable[..., Network]


def bands_of(
    *,
    network: Network,
    widths: Mapping[int, float],
    boxes: tuple[int, ...] = (),
) -> tuple[dict[int, Band], tuple[int, ...]]:
    """Lay bundles where one metre of ground is one mm of paper.

    Parameters
    ----------
    network : Network
        The network.
    widths : Mapping[int, float]
        Width of the bundle of each street.
    boxes : tuple[int, ...]
        Nodes that are boxes.

    Returns
    -------
    tuple[dict[int, Band], tuple[int, ...]]
        The bundles, and the nodes with no room.
    """
    return make_bands(
        network=network,
        lines={
            number: street.line for number, street in network.streets.items()
        },
        widths=widths,
        boxes=boxes,
    )


def test_make_bands_thin_lines(make_network: NetworkMaker) -> None:
    """Every junction has 1.3 mm free, and a dead end nothing."""
    bands, tight = bands_of(
        network=make_network(
            nodes={0: (0, 0), 1: (40, 0), 2: (0, 40), 3: (-40, 0), 4: (0, -9)},
            streets=CROSS,
        ),
        widths=dict.fromkeys(CROSS, 0.4),
    )
    assert [band.cuts for band in bands.values()] == [
        [1.3, 0], [0, 1.3], [1.3, 0], [0, 1.3],
    ]
    assert not tight


@pytest.mark.parametrize(('boxes', 'cut'), [((), 0), ((0,), 1.3)])
def test_make_bands_box_on_one_street(
    make_network: NetworkMaker, boxes: tuple[int, ...], cut: float,
) -> None:
    """A box has room even when it is on one street only."""
    bands, _ = bands_of(
        network=make_network(
            nodes={0: (0, 0), 1: (40, 0)}, streets={1: (0, 1)},
        ),
        widths={1: 2},
        boxes=boxes,
    )
    assert bands[1].cuts == [cut, 0]


@pytest.mark.parametrize('width', [2, 4, 6])
def test_make_bands_wide_bundles(
    make_network: NetworkMaker, width: float,
) -> None:
    """Bundles are cut back in steps until 0.7 mm is between them."""
    bands, tight = bands_of(
        network=make_network(
            nodes={
                0: (0, 0), 1: (40, 0), 2: (0, 40), 3: (-40, 0), 4: (0, -40),
            },
            streets=CROSS,
        ),
        widths=dict.fromkeys(CROSS, width),
    )
    shapes = [
        band.middle.buffer(width / 2, cap_style='flat')
        for band in bands.values()
    ]
    gap = shapes[0].distance(shapely.union_all(shapes[1:]))
    assert 0.7 <= gap < 0.7 + 0.35 * 2 ** 0.5
    assert not tight


def test_make_bands_streets_that_come_together(
    make_network: NetworkMaker,
) -> None:
    """A bundle keeps clear of another that comes back past it."""
    network = make_network(
        nodes={0: (0, 0), 1: (60, 0), 2: (10, -12)},
        streets={1: (0, 1), 2: (0, 2)},
    )
    line = LineString([
        (0, 0), (0, 12), (-9, 12), (-9, -2.2), (10, -2.2), (10, -12),
    ])
    bands, tight = make_bands(
        network=network,
        lines={1: network.streets[1].line, 2: line},
        widths={1: 2, 2: 2},
        boxes=(),
    )
    assert not tight
    assert 11 < bands[1].cuts[0] < 12.1


def test_make_bands_crowded_nodes(make_network: NetworkMaker) -> None:
    """Every node without room is told, in order, but for boxes."""
    network = make_network(
        nodes={5: (0, 0), 3: (3, 0), 4: (3, 3), 2: (0, 3)},
        streets={1: (5, 3), 2: (3, 4), 3: (4, 2), 4: (2, 5)},
    )
    widths = dict.fromkeys(network.streets, 6.0)
    bands, tight = bands_of(network=network, widths=widths)
    assert tight == (2, 3, 4, 5)
    assert all(
        band.middle.length >= 3 * 0.42 - 1e-9 for band in bands.values()
    )
    assert bands_of(network=network, widths=widths, boxes=(3,))[1] == (2, 4, 5)
