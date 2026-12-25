"""Where along its line a group of route tags can go."""
from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import Point

from cfm.cover import Cover
from cfm.frequency import Frequency
from cfm.label_settings import TagSettings
from cfm.pieces import Piece, Reason, Want
from cfm.placing import Item
from cfm.plan import View
from cfm.ribbons import Cloth
from cfm.signs import Sign

SLIDE: Final[Mapping[Reason, float]] = {  # mm either way along the line
    Reason.END: 12,
    Reason.BOX: 38,
    Reason.FRAME: 22,
    Reason.PART: 16,
    Reason.MIDDLE: 30,
    Reason.REPEAT: 30,
    Reason.SHORT: 30,
}
HALF_SLIDE: Final[float] = 8  # mm more for half a group
STEP: Final[float] = 1  # mm along the line between positions
ACROSS: Final[tuple[float, ...]] = (0, 0.5, -0.5, 1, -1)  # of the way out
LAP: Final[float] = 0.35  # mm that a tag beside its line is over it
CORNER: Final[float] = 0.45  # less far out where the line is at 45 degrees
TURN: Final[float] = 0.6  # mm each way, to find the way of the line
FINE: Final[float] = 0.1  # mm between the points of its own line
FRAME_GAP: Final[float] = 0.4  # mm
BOX_GAP: Final[float] = 0.5  # mm
LEAST: Final[float] = 1.2  # mm of its own line that a group is on
CORE: Final[float] = 0.45  # mm each way from the middle of a tag
FAR: Final[float] = 25  # mm past the slide, for the points of its line

OTHER: Final[float] = 1  # cost of each mm of line of another class covered
SAME: Final[float] = 2.5  # of another line of its class
COACH: Final[float] = 0.3
BEND: Final[float] = 1
DOT: Final[float] = 2.5  # of each dot of a stop
VAGUE: Final[float] = 6  # of a tag with another line of its class in its
# middle, and not its own
ASIDE: Final[float] = 0.35  # of each mm off the line
AWAY: Final[float] = 0.06  # of each mm from where it is wanted

MUST: Final[tuple[float, float]] = (1, 60)  # rank, and highest cost
NORMAL: Final[tuple[float, float]] = (2, 14)
CHEAP: Final[tuple[float, float]] = (5, 9)
CROWD: Final[float] = 0.7  # power of the number of tags in the highest cost
MUST_APART: Final[tuple[float, float]] = (14, 6)  # mm, and cost
APART: Final[tuple[float, float]] = (30, 12)

type Array = NDArray[np.float64]


class Tag(NamedTuple):
    """A group of tags.

    Attributes
    ----------
    routes : tuple[str, ...]
        A tag for each.
    kind : Frequency
        Class of their line.
    reason : Reason
        Why they are there.
    """

    routes: tuple[str, ...]
    kind: Frequency
    reason: Reason


class Spots(NamedTuple):
    """The positions of a group.

    Attributes
    ----------
    rects : Array
        Rectangle of each tag in mm, by position.
    costs : Array
        What it costs to be off the line and away from the wanted place.
    """

    rects: Array
    costs: Array


def tag_items(
    *,
    view: View,
    cloth: Cloth,
    pieces: Sequence[Piece],
    signs: Mapping[str, Sign],
    cover: Cover,
    settings: TagSettings,
) -> list[Item[Tag]]:
    """List every group of tags with the positions that it can have.

    Parameters
    ----------
    view : View
        The drawing.
    cloth : Cloth
        Its lines.
    pieces : Sequence[Piece]
        The pieces of line, with where they want tags.
    signs : Mapping[str, Sign]
        The tag of each route.
    cover : Cover
        What a tag would hide.
    settings : TagSettings
        Sizes of the tags.

    Returns
    -------
    list[Item[Tag]]
        The groups.
    """
    maker = TagMaker(
        view=view, cloth=cloth, signs=signs, cover=cover, settings=settings,
    )
    return [
        maker.item(piece=piece, want=want)
        for piece in pieces
        for want in piece.wants
    ]


def layouts(
    *, widths: Sequence[float], settings: TagSettings,
) -> list[Array]:
    """Arrange a group in rows.

    Parameters
    ----------
    widths : Sequence[float]
        Width of each tag in mm.
    settings : TagSettings
        Height of a tag, and the space between two.

    Returns
    -------
    list[Array]
        For each arrangement, how far the middle of each tag is across and
        down from the middle of the group.
    """
    count = len(widths)
    across = range(1, count + 1) if count <= 4 else range(2, 5)
    return [
        _rows(widths=widths, across=most, settings=settings)
        for most in across
    ]


def _rows(
    *, widths: Sequence[float], across: int, settings: TagSettings,
) -> Array:
    """Arrange a group in rows of the same number of tags.

    Parameters
    ----------
    widths : Sequence[float]
        Width of each tag in mm.
    across : int
        Tags in a row. The last can have fewer.
    settings : TagSettings
        Height of a tag, and the space between two.

    Returns
    -------
    Array
        How far the middle of each tag is across and down from the middle of
        the group.
    """
    rows = [
        widths[start:start + across]
        for start in range(0, len(widths), across)
    ]
    line = settings.height + settings.apart
    middles = []
    for number, row in enumerate(rows):
        left = -(sum(row) + settings.apart * (len(row) - 1)) / 2
        for width in row:
            middles.append((
                left + width / 2, (number - (len(rows) - 1) / 2) * line,
            ))
            left += width + settings.apart
    return np.array(middles)


class TagMaker:
    """Finds the positions of the groups of a drawing.

    Parameters
    ----------
    view : View
        The drawing.
    cloth : Cloth
        Its lines.
    signs : Mapping[str, Sign]
        The tag of each route.
    cover : Cover
        What a tag would hide.
    settings : TagSettings
        Sizes of the tags.
    """

    def __init__(
        self,
        *,
        view: View,
        cloth: Cloth,
        signs: Mapping[str, Sign],
        cover: Cover,
        settings: TagSettings,
    ) -> None:
        """Keep what every group needs."""
        self.sheet = view.sheet
        self.boxes = shapely.union_all([
            outline.buffer(BOX_GAP) for outline in cloth.outlines.values()
        ])
        self.signs = signs
        self.cover = cover
        self.settings = settings

    def item(
        self, *, piece: Piece, want: Want, half: bool = False,
    ) -> Item[Tag]:
        """Find the positions of a group.

        Parameters
        ----------
        piece : Piece
            The piece of line.
        want : Want
            Where along it the group is wanted.
        half : bool
            Whether it is half of a group. It can slide farther, and is not
            split again.

        Returns
        -------
        Item[Tag]
            The group, with its halves if it has to be there.
        """
        slide = SLIDE[want.reason] + (HALF_SLIDE if half else 0)
        spots = self._spots(piece=piece, along=want.along, slide=slide)
        costs, fits = self._judge(
            piece=piece, along=want.along, slide=slide, spots=spots,
        )
        rank, limit = (
            MUST if want.must
            else CHEAP if want.reason is Reason.SHORT
            else NORMAL
        )
        return Item(
            thing=Tag(piece.routes, piece.kind, want.reason),
            name=self._name(piece=piece, want=want),
            twins=(piece.kind, piece.routes),
            apart=MUST_APART if want.must else APART,
            rank=rank,
            must=want.must,
            limit=limit * len(piece.routes) ** CROWD,
            rects=spots.rects[fits],
            costs=costs[fits],
            halves=() if half else self._halves(piece=piece, want=want),
        )

    def _halves(self, *, piece: Piece, want: Want) -> tuple[Item[Tag], ...]:
        """Split a group in two.

        Parameters
        ----------
        piece : Piece
            The piece of line.
        want : Want
            Where along it the group is wanted.

        Returns
        -------
        tuple[Item[Tag], ...]
            The halves. None for a group that does not have to be there, or
            has one tag.
        """
        count = len(piece.routes)
        if not want.must or count < 2:
            return ()
        middle = (count + 1) // 2
        return tuple(
            self.item(
                piece=Piece(
                    kind=piece.kind, width=piece.width, routes=routes,
                    lines=piece.lines, line=piece.line,
                ),
                want=want,
                half=True,
            )
            for routes in (piece.routes[:middle], piece.routes[middle:])
        )

    def _name(self, *, piece: Piece, want: Want) -> str:
        """Say what a group is and where.

        Parameters
        ----------
        piece : Piece
            The piece of line.
        want : Want
            Where along it the group is wanted.

        Returns
        -------
        str
            Its routes, why it is there, and the easting and northing.
        """
        place = self.sheet.to_ground(
            geometry=Point(piece.line.interpolate(want.along)),
        )
        return (
            f'the tags of {", ".join(piece.routes)} '
            f'({want.reason.value}) at {place.x:.0f}, {place.y:.0f}'
        )

    def _spots(
        self, *, piece: Piece, along: float, slide: float,
    ) -> Spots:
        """List the positions of a group.

        Parameters
        ----------
        piece : Piece
            The piece of line.
        along : float
            Where along it the group is wanted, in mm.
        slide : float
            How far it can slide, in mm.

        Returns
        -------
        Spots
            The positions: on the line, and halfway or all the way out to
            either side, for each arrangement.
        """
        widths = [self.signs[route].width for route in piece.routes]
        half = np.array([
            (width / 2, self.settings.height / 2) for width in widths
        ])
        places = _places(
            length=piece.line.length, along=along, slide=slide,
        )
        points, normals = _ways(piece=piece, places=places)
        rects, costs = [], []
        for middles in layouts(widths=widths, settings=self.settings):
            out = _way_out(
                normals=normals,
                size=(middles + half).max(axis=0),
                width=piece.width,
            )
            for share in ACROSS:
                centres = (
                    points + normals * (out * share)[:, None]
                )[:, None] + middles[None]
                rects.append(np.concatenate(
                    [centres - half, centres + half], axis=2,
                ))
                costs.append(
                    ASIDE * abs(out * share) + AWAY * abs(places - along),
                )
        return Spots(np.concatenate(rects), np.concatenate(costs))

    def _judge(
        self, *, piece: Piece, along: float, slide: float, spots: Spots,
    ) -> tuple[Array, NDArray[np.bool_]]:
        """Price what each position hides, and find those that are allowed.

        Parameters
        ----------
        piece : Piece
            The piece of line.
        along : float
            Where along it the group is wanted, in mm.
        slide : float
            How far it can slide, in mm.
        spots : Spots
            The positions.

        Returns
        -------
        tuple[Array, NDArray[np.bool_]]
            The cost of each position, and whether it is in the frame, off
            the boxes and on its own line.
        """
        rects = spots.rects
        flat = rects.reshape(-1, 4)
        own = _own_line(piece=piece, along=along, reach=slide + FAR)
        side = piece.width * 0.4
        grown = rects + np.array([-side, -side, side, side])
        mine = _count(points=own, rects=grown) * FINE

        def total(amounts: Array) -> Array:
            return amounts.reshape(rects.shape[:2]).sum(axis=1)

        hidden = {
            kind: total(self.cover.lines(kind=kind, rects=flat))
            for kind in Frequency
        }
        costs = (
            spots.costs
            + SAME * np.maximum(hidden.pop(piece.kind) - mine, 0)
            + COACH * hidden.pop(Frequency.COACH)
            + OTHER * sum(hidden.values())
            + BEND * total(self.cover.bends(rects=flat))
            + DOT * total(self.cover.dots(rects=flat))
        )
        costs += VAGUE * self._vague(kind=piece.kind, own=own, rects=rects)
        return costs, self._allowed(rects=rects) & (
            mine >= min(LEAST, piece.line.length / 2)
        )

    def _vague(
        self, *, kind: Frequency, own: Array, rects: Array,
    ) -> NDArray[np.bool_]:
        """Find the positions that look like the tags of another line.

        Parameters
        ----------
        kind : Frequency
            Class of the line.
        own : Array
            Points along it.
        rects : Array
            Rectangle of each tag, by position.

        Returns
        -------
        NDArray[np.bool_]
            Whether another line of the class is in the middle of the tags,
            and their own is not.
        """
        middles = (rects[..., :2] + rects[..., 2:]) / 2
        cores = np.concatenate([middles - CORE, middles + CORE], axis=2)
        others = self.cover.lines(
            kind=kind, rects=cores.reshape(-1, 4), grow=0,
        ).reshape(rects.shape[:2]).sum(axis=1)
        return np.asarray(
            (others > CORE / 2) & (_count(points=own, rects=cores) == 0),
        )

    def _allowed(self, *, rects: Array) -> NDArray[np.bool_]:
        """Find the positions in the frame and off the boxes.

        Parameters
        ----------
        rects : Array
            Rectangle of each tag, by position.

        Returns
        -------
        NDArray[np.bool_]
            Whether each is.
        """
        left, top, right, bottom = self.sheet.frame
        low, high = rects[..., :2].min(axis=1), rects[..., 2:].max(axis=1)
        inside = (low >= (left + FRAME_GAP, top + FRAME_GAP)).all(axis=1) & (
            high <= (right - FRAME_GAP, bottom - FRAME_GAP)
        ).all(axis=1)
        blocks = shapely.box(*low.T, *high.T)
        return np.asarray(inside & ~shapely.intersects(self.boxes, blocks))


def _places(*, length: float, along: float, slide: float) -> Array:
    """List the places along a piece for the middle of a group.

    Parameters
    ----------
    length : float
        Length of the piece in mm.
    along : float
        Where the group is wanted.
    slide : float
        How far it can slide.

    Returns
    -------
    Array
        The places, in mm along the piece.
    """
    low, high = max(along - slide, 0), min(along + slide, length)
    if high - low <= STEP:
        return np.array([(low + high) / 2])
    return np.arange(low + STEP / 2, max(high - STEP / 2, low + 0.51), STEP)


def _ways(*, piece: Piece, places: Array) -> tuple[Array, Array]:
    """Find where a line is at some places, and which way is across it.

    Parameters
    ----------
    piece : Piece
        The piece of line.
    places : Array
        The places, in mm along it.

    Returns
    -------
    tuple[Array, Array]
        The points, and a step of 1 mm across the line at each.
    """
    def points(along: Array) -> Array:
        return shapely.get_coordinates(
            shapely.line_interpolate_point(piece.line, along),
        )

    way = points(np.minimum(places + TURN, piece.line.length)) - points(
        np.maximum(places - TURN, 0),
    )
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    return points(places), np.column_stack([-way[:, 1], way[:, 0]])


def _way_out(*, normals: Array, size: Array, width: float) -> Array:
    """Find how far a group can be from its line and still touch it.

    Parameters
    ----------
    normals : Array
        A step of 1 mm across the line at each place.
    size : Array
        Half the width and height of the group in mm.
    width : float
        Width of the line in mm.

    Returns
    -------
    Array
        The distance in mm at each place.
    """
    diagonal = np.minimum(2 * abs(normals[:, 0] * normals[:, 1]), 1)
    return np.asarray((1 - CORNER * diagonal) * np.maximum(
        abs(normals) @ size - width / 2 - LAP, 0,
    ))


def _own_line(*, piece: Piece, along: float, reach: float) -> Array:
    """Make points along a piece near a place.

    Parameters
    ----------
    piece : Piece
        The piece.
    along : float
        The place, in mm along it.
    reach : float
        How far each way, in mm.

    Returns
    -------
    Array
        The points.
    """
    return shapely.get_coordinates(shapely.line_interpolate_point(
        piece.line,
        np.arange(
            max(along - reach, 0) + FINE / 2,
            min(along + reach, piece.line.length),
            FINE,
        ),
    ))


def _count(*, points: Array, rects: Array) -> Array:
    """Count the points in the rectangles of each position.

    Parameters
    ----------
    points : Array
        The points.
    rects : Array
        Rectangles by position.

    Returns
    -------
    Array
        How many are in all the rectangles of each.
    """
    across, down = points.T
    inside = (
        (across > rects[..., 0, None]) & (across < rects[..., 2, None])
        & (down > rects[..., 1, None]) & (down < rects[..., 3, None])
    )
    return np.asarray(inside.sum(axis=(1, 2)), dtype=float)
