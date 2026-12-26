// @ts-check

/** How many times closer than the whole map the view can be. */
export const MAX_ZOOM = 24;

const ROOM = 1.15; // of what is shown, for some space round it

/**
 * A rectangle of a drawing, in its millimetres.
 *
 * @typedef {object} View
 * @property {number} x
 * @property {number} y
 * @property {number} w
 * @property {number} h
 */

/**
 * A size on the screen, in pixels.
 *
 * @typedef {object} Size
 * @property {number} width
 * @property {number} height
 */

/**
 * Make the smallest view of a shape that has a whole box in it.
 *
 * @param {View} box
 * @param {Size} size Shape of the view.
 * @returns {View} The box is in its middle.
 */
export function fitView(box, size) {
  const scale = Math.max(box.w / size.width, box.h / size.height);
  const [w, h] = [size.width * scale, size.height * scale];
  return {
    x: box.x + (box.w - w) / 2, y: box.y + (box.h - h) / 2, w, h,
  };
}

/**
 * Make a view of some boxes with room round them.
 *
 * @param {View[]} boxes At least one.
 * @param {Size} size Shape of the view.
 * @param {number} least Its shorter side at least, in millimetres.
 * @returns {View} They are in its middle.
 */
export function viewOf(boxes, size, least) {
  const [x, y] = [
    Math.min(...boxes.map((box) => box.x)),
    Math.min(...boxes.map((box) => box.y)),
  ];
  const [w, h] = [
    Math.max(...boxes.map((box) => box.x + box.w)) - x,
    Math.max(...boxes.map((box) => box.y + box.h)) - y,
  ];
  const [wide, high] = [w, h].map((side) => Math.max(least, side * ROOM));
  return fitView({
    x: x + (w - wide) / 2, y: y + (h - high) / 2, w: wide, h: high,
  }, size);
}

/**
 * Keep one side of a view inside a box, or in its middle when it is longer.
 *
 * @param {number} at Where the view starts.
 * @param {number} length Its length.
 * @param {number} from Where the box starts.
 * @param {number} room Length of the box.
 * @returns {number} Where the view may start.
 */
function clampSide(at, length, from, room) {
  if (length >= room) {
    return from + (room - length) / 2;
  }
  return Math.min(from + room - length, Math.max(from, at));
}

/**
 * Keep a view on the map, and neither too far nor too close.
 *
 * @param {View} view
 * @param {View} box The whole map.
 * @param {Size} size Shape of the view.
 * @returns {View} With the same middle where it can.
 */
export function clampView(view, box, size) {
  const whole = fitView(box, size);
  const w = Math.min(whole.w, Math.max(whole.w / MAX_ZOOM, view.w));
  const h = (w * size.height) / size.width;
  const [x, y] = [
    view.x + (view.w - w) / 2, view.y + (view.h - h) / 2,
  ];
  return {
    x: clampSide(x, w, box.x, box.w), y: clampSide(y, h, box.y, box.h), w, h,
  };
}

/**
 * Scale a view about a point that stays still on the screen.
 *
 * @param {View} view
 * @param {number} factor More than 1 goes closer.
 * @param {{x: number, y: number}} at The point, in millimetres.
 * @returns {View}
 */
export function zoomAt(view, factor, at) {
  return {
    x: at.x - (at.x - view.x) / factor,
    y: at.y - (at.y - view.y) / factor,
    w: view.w / factor,
    h: view.h / factor,
  };
}

/**
 * Write the transform that makes a drawing at one view look like another.
 *
 * @param {View} drawn The view that it is drawn at.
 * @param {View} wanted
 * @param {Size} size
 * @returns {string} For CSS, from the top left corner.
 */
export function transformTo(drawn, wanted, size) {
  const scale = drawn.w / wanted.w;
  const [x, y] = [
    ((drawn.x - wanted.x) * size.width) / wanted.w,
    ((drawn.y - wanted.y) * size.height) / wanted.h,
  ];
  return `translate(${x}px, ${y}px) scale(${scale})`;
}
