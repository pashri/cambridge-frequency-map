"""Tests for how often each route runs on each street."""
from collections.abc import Callable, Mapping, Sequence
from math import nan
from typing import Final

import pandas as pd
import pytest

from cfm.corrections import SharedRoute
from cfm.counts import (
    COACH_ROUTE,
    RANK,
    Frequency,
    Passes,
    call_positions,
    classify,
    empty_streets,
    hourly_counts,
    route_keys,
    shared_problems,
    tag_routes,
)
from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.network import Network
from cfm.settings import Settings

HOUR: Final[int] = 3600  # seconds
MINUTE: Final[int] = 60  # seconds
BAND: Final[tuple[float, float]] = (10, 15)  # hours
WEEK: Final[tuple[str, ...]] = WEEKDAY_COLUMNS[:5]

type Row = tuple[str, int, float, float]  # pattern, street, begin, end


def clock(hours: int, minutes: float) -> float:
    """Return a time of day in seconds.

    Parameters
    ----------
    hours : int
        Hours after midnight.
    minutes : float
        Minutes after the hour.

    Returns
    -------
    float
        Seconds after midnight.
    """
    return hours * HOUR + minutes * MINUTE


def buses_of(
    *,
    pattern: str,
    times: Sequence[Sequence[float]],
    days: Sequence[str] = WEEK,
) -> pd.DataFrame:
    """List the buses of a pattern.

    Parameters
    ----------
    pattern : str
        The pattern.
    times : Sequence[Sequence[float]]
        Time of each bus at each stop.
    days : Sequence[str]
        Days that they all run.

    Returns
    -------
    pd.DataFrame
        Rows like those of ``times.parquet``.
    """
    return pd.DataFrame({
        'pattern_id': pattern,
        'departure': [row[0] for row in times],
        'times': [list(row) for row in times],
        **{day: day in days for day in WEEKDAY_COLUMNS},
    })


def count(
    *,
    visits: Sequence[Row],
    times: pd.DataFrame,
    directions: Mapping[str, str],
    metres: Sequence[float] = (0, 1000),
    days: Sequence[str] = WEEK[1:4],
) -> pd.DataFrame:
    """Count the buses of route ``R`` on each street.

    Parameters
    ----------
    visits : Sequence[Row]
        The visits of each pattern, in order of travel.
    times : pd.DataFrame
        The buses.
    directions : Mapping[str, str]
        Direction of each pattern.
    metres : Sequence[float]
        Metres along the run of each stop, for every pattern.
    days : Sequence[str]
        Days whose mean is taken.

    Returns
    -------
    pd.DataFrame
        One row per street.
    """
    chains = pd.DataFrame(
        visits, columns=['pattern_id', 'street', 'begin', 'end'],
    ).assign(run=0, piece=0, forward=True)
    return hourly_counts(passes=Passes(
        chains=chains.assign(seq=range(len(chains))),
        times=times,
        positions=pd.DataFrame(
            [
                (pattern, 0, stop, place)
                for pattern in directions
                for stop, place in enumerate(metres)
            ],
            columns=['pattern_id', 'run', 'stop', 'metres'],
        ),
        patterns=pd.DataFrame({
            'pattern_id': list(directions),
            'direction': list(directions.values()),
        }),
        routes=dict.fromkeys(directions, 'R'),
    ), band=BAND, days=days)


@pytest.mark.parametrize(
    ('leaves', 'passes', 'buses'),
    [
        (clock(9, 50), clock(10, 5), 1),
        (clock(14, 50), clock(15, 5), 0),
        (clock(9, 50), clock(10, 0), 1),
        (clock(14, 50), clock(15, 0), 0),
        (clock(9, 30), clock(9, 59), 0),
    ],
)
def test_hourly_counts_passes_in_the_band(
    leaves: float, passes: float, buses: int,
) -> None:
    """A bus counts by when it passes the street, not when it leaves."""
    counts = count(
        visits=[('P', 7, 400, 600)],
        times=buses_of(
            pattern='P', times=[(leaves, 2 * passes - leaves)],
        ),
        directions={'P': '0'},
    )
    assert counts['street'].tolist() == [7]
    assert counts['route'].tolist() == ['R']
    assert counts['hourly'].tolist() == [buses / 5]
    assert counts['weekdays'].tolist() == [True]


def every(minutes: float) -> list[tuple[float, float]]:
    """List buses through the band, each ten minutes on its way.

    Parameters
    ----------
    minutes : float
        Minutes between them.

    Returns
    -------
    list[tuple[float, float]]
        Time of each at its two stops.
    """
    return [
        (clock(10, start * minutes), clock(10, start * minutes + 10))
        for start in range(int((5 * 60) // minutes))
    ]


def test_hourly_counts_busier_direction() -> None:
    """The busier direction counts, not the sum."""
    counts = count(
        visits=[('OUT', 7, 0, 100), ('BACK', 7, 900, 1000)],
        times=pd.concat([
            buses_of(pattern='OUT', times=every(20)),
            buses_of(pattern='BACK', times=every(30)),
        ]),
        directions={'OUT': '0', 'BACK': '1'},
    )
    assert counts['hourly'].tolist() == [3.0]


def test_hourly_counts_sums_patterns_of_a_direction() -> None:
    """Patterns that run the same direction add up."""
    counts = count(
        visits=[('LONG', 7, 0, 100), ('SHORT', 7, 0, 100)],
        times=pd.concat([
            buses_of(pattern='LONG', times=every(30)),
            buses_of(pattern='SHORT', times=every(60)),
        ]),
        directions={'LONG': '0', 'SHORT': '0'},
    )
    assert counts['hourly'].tolist() == [3.0]


def test_hourly_counts_loop_by_timetable_direction() -> None:
    """Both directions the same way round a loop are not added."""
    counts = count(
        visits=[('OUT', 7, 0, 100), ('BACK', 7, 0, 100)],
        times=pd.concat([
            buses_of(pattern='OUT', times=every(30)),
            buses_of(pattern='BACK', times=every(30)),
        ]),
        directions={'OUT': '0', 'BACK': '1'},
    )
    assert counts['hourly'].tolist() == [2.0]


def test_hourly_counts_street_used_twice() -> None:
    """Out and back along a street is one bus, at its first visit."""
    counts = count(
        visits=[('P', 7, 0, 200), ('P', 8, 200, 800), ('P', 7, 800, 1000)],
        times=buses_of(
            pattern='P',
            times=[
                (clock(12, 0), clock(12, 10)),
                (clock(9, 0), clock(11, 0)),
            ],
        ),
        directions={'P': '0'},
    )
    assert counts['street'].tolist() == [7, 8]
    assert counts['hourly'].tolist() == [0.2, 0.4]


def test_hourly_counts_skips_a_blank_time() -> None:
    """A stop with no time gives way to its neighbours."""
    found, wanted = (
        count(
            visits=[('P', 7, 400, 500), ('P', 8, 500, 640)],
            times=buses_of(
                pattern='P', times=[(clock(9, 50), blank, clock(10, 10))],
            ),
            directions={'P': '0'},
            metres=(0, 500, 1000),
        )
        for blank in (nan, clock(10, 0))
    )
    assert found['hourly'].tolist() == [0, 0.2]
    pd.testing.assert_frame_equal(found, wanted)


def test_hourly_counts_no_time_at_all() -> None:
    """A bus with no times is not in the band, and still runs."""
    counts = count(
        visits=[('P', 7, 0, 100)],
        times=buses_of(pattern='P', times=[(nan, nan)]),
        directions={'P': '0'},
    )
    assert counts['hourly'].tolist() == [0]
    assert counts['weekdays'].tolist() == [True]


def test_hourly_counts_after_midnight() -> None:
    """A bus after midnight belongs to the night before."""
    counts = count(
        visits=[('P', 7, 0, 100)],
        times=buses_of(
            pattern='P', times=[(clock(25, 10), clock(25, 30))],
        ),
        directions={'P': '0'},
    )
    assert counts['hourly'].tolist() == [0]


@pytest.mark.parametrize(
    ('days', 'hourly', 'weekdays'),
    [
        (['tuesday'], 1 / 15, False),
        (['monday', 'friday', 'saturday'], 0, False),
        (list(WEEKDAY_COLUMNS), 0.2, True),
    ],
)
def test_hourly_counts_days(
    days: list[str], hourly: float, weekdays: bool,
) -> None:
    """The mean is of Tuesday to Thursday, and all five days are checked."""
    counts = count(
        visits=[('P', 7, 0, 100)],
        times=buses_of(
            pattern='P', times=[(clock(12, 0), clock(12, 30))], days=days,
        ),
        directions={'P': '0'},
    )
    assert counts['hourly'].tolist() == pytest.approx([hourly])
    assert counts['weekdays'].tolist() == [weekdays]


def test_hourly_counts_of_other_days() -> None:
    """Only the days that are asked for count, and all of them equally."""
    times = pd.concat([
        buses_of(
            pattern='P', times=[(clock(11, 0), clock(11, 10))] * 10,
            days=['saturday'],
        ),
        buses_of(
            pattern='P', times=[(clock(11, 0), clock(11, 10))] * 5,
            days=['sunday'],
        ),
    ], ignore_index=True)
    for days, hourly in (
        (['saturday'], 2), (['sunday'], 1), (['saturday', 'sunday'], 1.5),
    ):
        found = count(
            visits=[('P', 1, 0, 1000)], times=times, directions={'P': '0'},
            days=days,
        )
        assert found['hourly'].tolist() == [pytest.approx(hourly)]


def steps_of(
    *, legs: Mapping[int, Sequence[Sequence[tuple[str, bool]]]],
) -> pd.DataFrame:
    """List the steps of pattern ``P``.

    Parameters
    ----------
    legs : Mapping[int, Sequence[Sequence[tuple[str, bool]]]]
        Edge and direction of each step of each leg, by run.

    Returns
    -------
    pd.DataFrame
        Rows like those of ``steps.parquet``.
    """
    return pd.DataFrame(
        [
            ('P', run, leg, seq, edge, forward)
            for run, found in legs.items()
            for leg, steps in enumerate(found)
            for seq, (edge, forward) in enumerate(steps)
        ],
        columns=['pattern_id', 'run', 'leg', 'seq', 'edge_id', 'forward'],
    )


def calls_of(
    *, runs: Mapping[int, Sequence[tuple[str, str, bool, float]]],
) -> pd.DataFrame:
    """List the calls of pattern ``P``.

    Parameters
    ----------
    runs : Mapping[int, Sequence[tuple[str, str, bool, float]]]
        Stop, edge, direction and offset of each call, by run.

    Returns
    -------
    pd.DataFrame
        Rows like those of ``calls.parquet``.
    """
    return pd.DataFrame(
        [
            ('P', run, seq, *call)
            for run, calls in runs.items()
            for seq, call in enumerate(calls)
        ],
        columns=[
            'pattern_id', 'run', 'seq', 'stop_id', 'edge_id', 'forward',
            'offset',
        ],
    )


def test_call_positions_along_the_run() -> None:
    """Metres count from the first call, with each edge there once."""
    positions = call_positions(
        steps=steps_of(legs={0: [
            [('a', True), ('b', False)],
            [('b', False)],
            [('b', False), ('c', True)],
        ]}),
        calls=calls_of(runs={0: [
            ('S1', 'a', True, 30),
            ('S2', 'b', False, 20),
            ('S3', 'b', False, 50),
            ('S4', 'c', True, 10),
        ]}),
        patterns=pd.DataFrame({
            'pattern_id': ['P'], 'stops': [['S0', 'S1', 'S2', 'S3', 'S4']],
        }),
        lengths=pd.Series({'a': 100, 'b': 200, 'c': 40}),
    )
    assert positions.columns.tolist() == [
        'pattern_id', 'run', 'stop', 'metres',
    ]
    assert positions['stop'].tolist() == [1, 2, 3, 4]
    assert positions['metres'].tolist() == [0, 90, 120, 280]


def test_call_positions_within_one_edge() -> None:
    """Calls on the first edge count from the first call, not its start."""
    positions = call_positions(
        steps=steps_of(legs={0: [[('b', False)], [('b', False)]]}),
        calls=calls_of(runs={0: [
            ('S1', 'b', False, 40),
            ('S2', 'b', False, 60),
            ('S3', 'b', False, 90),
        ]}),
        patterns=pd.DataFrame({
            'pattern_id': ['P'], 'stops': [['S1', 'S2', 'S3']],
        }),
        lengths=pd.Series({'b': 200}),
    )
    assert positions['metres'].tolist() == [0, 20, 50]


def test_call_positions_never_decrease() -> None:
    """A call set back on its edge is where the one before is."""
    positions = call_positions(
        steps=steps_of(legs={0: [
            [('a', True), ('b', True)], [('b', True)],
            [('b', True), ('c', True)],
        ]}),
        calls=calls_of(runs={0: [
            ('S1', 'a', True, 0),
            ('S2', 'b', True, 60),
            ('S3', 'b', True, 50),
            ('S4', 'c', True, 10),
        ]}),
        patterns=pd.DataFrame({
            'pattern_id': ['P'], 'stops': [['S1', 'S2', 'S3', 'S4']],
        }),
        lengths=pd.Series({'a': 100, 'b': 200, 'c': 40}),
    )
    assert positions['metres'].tolist() == [0, 160, 160, 310]


def test_call_positions_stop_served_twice() -> None:
    """Each run goes on in the list of stops from where the last ended."""
    positions = call_positions(
        steps=steps_of(legs={0: [[('a', True)]], 1: [[('b', True)]] * 2}),
        calls=calls_of(runs={
            0: [('S1', 'a', True, 0), ('S2', 'a', True, 50)],
            1: [
                ('S2', 'b', True, 0),
                ('S1', 'b', True, 50),
                ('S4', 'b', True, 70),
            ],
        }),
        patterns=pd.DataFrame({
            'pattern_id': ['P'],
            'stops': [['S1', 'S2', 'S3', 'S2', 'S1', 'S4']],
        }),
        lengths=pd.Series({'a': 100, 'b': 200}),
    )
    assert positions['stop'].tolist() == [0, 1, 3, 4, 5]


@pytest.fixture
def route_table() -> pd.DataFrame:
    """Return the routes of five patterns.

    Returns
    -------
    pd.DataFrame
        Two routes numbered 114, a coach and a route of its own.
    """
    return pd.DataFrame(
        [
            ('P1', 'A2BR', '114', False),
            ('P2', 'STCB', '114', False),
            ('P3', 'NATX', '727', True),
            ('P4', 'MEGA', 'M1', True),
            ('P5', 'WHIP', 'U1', False),
        ],
        columns=['pattern_id', 'operator', 'route', 'coach'],
    )


SHARED: Final[SharedRoute] = SharedRoute(
    name='Both', routes=('A2BR:114', 'STCB:114'),
)


def test_route_keys_shared_and_coach(route_table: pd.DataFrame) -> None:
    """Shared routes and coaches have one key, and others their own."""
    assert route_keys(patterns=route_table, shared=[SHARED]) == {
        'P1': 'A2BR:114',
        'P2': 'A2BR:114',
        'P3': COACH_ROUTE,
        'P4': COACH_ROUTE,
        'P5': 'WHIP:U1',
    }


def test_tag_routes_own_numbers(route_table: pd.DataFrame) -> None:
    """A shared route keeps its number unless an earlier one has the same."""
    table = pd.concat([route_table, pd.DataFrame(
        [('P6', 'WHIP', 'U2', False)], columns=route_table.columns,
    )])
    pair = SharedRoute(name='Pair', routes=('WHIP:U1', 'WHIP:U2'))
    assert tag_routes(patterns=table, shared=[SHARED, pair]) == {
        'P1': 'A2BR:114',
        'P2': 'A2BR:114',
        'P3': COACH_ROUTE,
        'P4': COACH_ROUTE,
        'P5': 'WHIP:U1',
        'P6': 'WHIP:U2',
    }


def test_shared_problems_unknown_route(route_table: pd.DataFrame) -> None:
    """A shared route that is not in the timetable is named."""
    other = SharedRoute(name='Gone', routes=('WHIP:U1', 'WHIP:U9'))
    assert shared_problems(
        patterns=route_table, shared=[SHARED, other],
    ) == ['shared "Gone": no route WHIP:U9 in the timetable']


def test_rank_orders_the_classes() -> None:
    """Classes sort from the most frequent, which is not by name."""
    assert sorted(sorted(Frequency), key=RANK.__getitem__) == [
        'frequent', 'regular', 'hourly', 'few', 'rare', 'coach',
    ]


@pytest.mark.parametrize(
    ('hourly', 'weekdays', 'best', 'kind'),
    [
        (4.0, True, 4.0, 'frequent'),
        (3.9, True, 3.9, 'regular'),
        (3.0, True, 4.0, 'frequent'),
        (2.9, True, 4.0, 'regular'),
        (1.0, True, 1.0, 'hourly'),
        (0.2, True, 0.2, 'few'),
        (0.0, True, 2.0, 'rare'),
        (2.0, False, 2.0, 'rare'),
    ],
)
def test_classify(
    *,
    map_settings: Settings,
    hourly: float,
    weekdays: bool,
    best: float,
    kind: str,
) -> None:
    """A street near a route's best has the class of the best."""
    counts = pd.DataFrame({
        'street': [1, 2, 1],
        'route': ['R', 'R', 'OTHER'],
        'hourly': [hourly, best, 9.0],
        'weekdays': [weekdays, True, True],
    })
    found = classify(counts=counts, settings=map_settings.lines)
    assert found['kind'].iloc[0] == kind
    assert found.drop(columns='kind').equals(counts)


def test_classify_share_of_any_best(map_settings: Settings) -> None:
    """Exactly the share counts, whatever the best is."""
    best = pd.Series(range(60, 240, 4)) / 15
    counts = pd.concat([
        pd.DataFrame({
            'street': street,
            'route': [f'R{number}' for number in best.index],
            'hourly': hourly,
            'weekdays': True,
        })
        for street, hourly in (
            (1, best), (2, pd.Series(range(45, 180, 3)) / 15),
        )
    ])
    found = classify(counts=counts, settings=map_settings.lines)
    assert set(found['kind']) == {'frequent'}


def test_classify_coach(map_settings: Settings) -> None:
    """A coach is a coach, however often it runs."""
    counts = pd.DataFrame({
        'street': [1, 2],
        'route': COACH_ROUTE,
        'hourly': [5.0, 0.0],
        'weekdays': [True, False],
    })
    found = classify(counts=counts, settings=map_settings.lines)
    assert found['kind'].tolist() == ['coach', 'coach']


def test_empty_streets_by_place(make_network: Callable[..., Network]) -> None:
    """A street with no route is named by its middle and its length."""
    network = make_network(
        nodes={0: (0, 0), 1: (300, 0), 2: (300, 40)},
        streets={5: (0, 1), 6: (1, 2)},
    )
    assert empty_streets(
        network=network, counts=pd.DataFrame({'street': [5, 5]}),
    ) == ['no route on the 40 m street at (300, 20)']
