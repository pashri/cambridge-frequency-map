// @ts-check
import {
  clampView, fitView, transformTo, viewOf, zoomAt,
} from './view.js';

const SVG = 'http://www.w3.org/2000/svg';
const SLOP = 5; // px that a tap may move
const RINGS = [0, 4, 8, 13]; // px round a tap to look for something
const SPOKES = 12;
const SETTLE = 160; // ms without a move before the map is drawn again
const WHEEL = 1.0018;
const NEAR = 60; // mm of the map to show round something small
const PICKABLE = '[data-kerbs], [data-route], [data-routes]';
const SWAPPED = ['lines', 'stops', 'tags', 'edge'];

/** @typedef {import('./view.js').View} View */
/** @typedef {{x: number, y: number}} Point */

/**
 * What a tap found: a stop, or the lines of a tag or a line.
 *
 * @typedef {{stop?: string, route?: string, lines?: string[]} | null} Hit
 */

/**
 * Read an SVG file.
 *
 * @param {string} file
 * @returns {Promise<SVGSVGElement>} In this page's document.
 * @throws {Error} When it does not load or is not an SVG.
 */
export async function loadSvg(file) {
  const response = await fetch(file);
  if (!response.ok) {
    throw new Error(`${file}: ${response.status}`);
  }
  const parsed = new DOMParser()
    .parseFromString(await response.text(), 'image/svg+xml');
  if (parsed.documentElement.namespaceURI !== SVG) {
    throw new Error(`${file} is not a drawing`);
  }
  return /** @type {SVGSVGElement} */ (
    /** @type {unknown} */ (document.importNode(parsed.documentElement, true))
  );
}

/** A drawing that can be moved, zoomed and tapped. */
export class Stage {
  /**
   * @param {HTMLElement} frame Holds the drawing.
   * @param {(hit: Hit) => void} onTap
   */
  constructor(frame, onTap) {
    this.frame = frame;
    this.onTap = onTap;
    /** @type {SVGSVGElement | null} */
    this.svg = null;
    /** @type {View} */
    this.box = { x: 0, y: 0, w: 1, h: 1 };
    this.view = this.box;
    this.drawn = this.box;
    this.settling = 0;
    /** @type {Map<number, Point>} */
    this.pointers = new Map();
    /** @type {Point | null} */
    this.pressed = null;
    this.listen();
  }

  /** Size of the frame, in pixels. */
  get size() {
    return {
      width: this.frame.clientWidth || 1,
      height: this.frame.clientHeight || 1,
    };
  }

  /**
   * Show another drawing, all of it.
   *
   * @param {SVGSVGElement} svg
   * @param {View} box The part of it that is the map.
   */
  show(svg, box) {
    for (const name of ['width', 'height']) {
      svg.removeAttribute(name);
    }
    svg.setAttribute('preserveAspectRatio', 'none');
    svg.setAttribute('aria-hidden', 'true');
    this.svg?.remove();
    this.frame.prepend(svg);
    this.svg = svg;
    this.box = box;
    this.reset();
  }

  /**
   * Swap the parts that change with the time of day.
   *
   * @param {SVGSVGElement} other Has the new parts.
   */
  swap(other) {
    for (const name of SWAPPED) {
      const part = other.querySelector(`#${name}`);
      if (part) {
        this.svg?.querySelector(`#${name}`)?.replaceWith(part);
      }
    }
  }

  /** Go back to the whole map. */
  reset() {
    this.view = fitView(this.box, this.size);
    this.draw();
  }

  /** Go to the stop with a ring, or to the lines that are lit. */
  visit() {
    const ring = this.svg?.querySelector('#ring');
    const found = ring ? [ring] : [
      ...this.svg?.querySelectorAll('[data-routes].lit') ?? [],
    ];
    if (found.length) {
      const boxes = found.map((node) => {
        const { x, y, width, height } = /** @type {SVGGraphicsElement} */ (
          node
        ).getBBox();
        return { x, y, w: width, h: height };
      });
      this.go(viewOf(boxes, this.size, NEAR));
      this.draw();
    }
  }

  /**
   * Go to a view, and draw it sharp once it stays.
   *
   * @param {View} view
   */
  go(view) {
    this.view = clampView(view, this.box, this.size);
    if (this.svg) {
      this.svg.style.transform = transformTo(
        this.drawn, this.view, this.size,
      );
    }
    clearTimeout(this.settling);
    this.settling = window.setTimeout(() => this.draw(), SETTLE);
  }

  /** Draw the view that the map is at. */
  draw() {
    clearTimeout(this.settling);
    this.drawn = this.view;
    const { x, y, w, h } = this.view;
    this.svg?.setAttribute('viewBox', `${x} ${y} ${w} ${h}`);
    this.svg?.style.removeProperty('transform');
  }

  /**
   * Zoom about the middle.
   *
   * @param {number} factor
   */
  zoom(factor) {
    const { x, y, w, h } = this.view;
    this.go(zoomAt(this.view, factor, { x: x + w / 2, y: y + h / 2 }));
  }

  /**
   * Move by a share of what is in view.
   *
   * @param {number} across
   * @param {number} down
   */
  pan(across, down) {
    const { x, y, w, h } = this.view;
    this.go({ ...this.view, x: x + across * w, y: y + down * h });
  }

  /**
   * Turn a place on the screen into one on the map.
   *
   * @param {Point} point
   * @returns {Point}
   */
  toMap({ x, y }) {
    const { left, top } = this.frame.getBoundingClientRect();
    const { width, height } = this.size;
    return {
      x: this.view.x + ((x - left - this.frame.clientLeft) / width)
        * this.view.w,
      y: this.view.y + ((y - top - this.frame.clientTop) / height)
        * this.view.h,
    };
  }

  /** Follow the pointers, the wheel and the size of the frame. */
  listen() {
    const { frame } = this;
    frame.addEventListener('wheel', (event) => {
      event.preventDefault();
      const at = this.toMap({ x: event.clientX, y: event.clientY });
      this.go(zoomAt(this.view, WHEEL ** -event.deltaY, at));
    }, { passive: false });
    frame.addEventListener('pointerdown', (event) => this.press(event));
    frame.addEventListener('pointermove', (event) => this.move(event));
    frame.addEventListener('pointerup', (event) => this.release(event));
    frame.addEventListener('pointercancel', (event) => {
      this.pressed = null;
      this.pointers.delete(event.pointerId);
    });
    new ResizeObserver(() => {
      this.view = clampView(this.view, this.box, this.size);
      this.draw();
    }).observe(frame);
  }

  /**
   * Start a tap, a drag or a pinch.
   *
   * @param {PointerEvent} event
   */
  press(event) {
    if (event.target instanceof Element && event.target.closest('button')) {
      return;
    }
    const point = { x: event.clientX, y: event.clientY };
    this.pointers.set(event.pointerId, point);
    this.pressed = this.pointers.size === 1 ? point : null;
    this.frame.setPointerCapture(event.pointerId);
  }

  /**
   * Drag with one pointer, or pinch with two.
   *
   * @param {PointerEvent} event
   */
  move(event) {
    const before = this.pointers.get(event.pointerId);
    if (!before) {
      return;
    }
    const now = { x: event.clientX, y: event.clientY };
    if (this.pressed) {
      if (apart(this.pressed, now) <= SLOP) {
        return;
      }
      this.pressed = null;
    }
    this.pointers.set(event.pointerId, now);
    const other = [...this.pointers]
      .find(([id]) => id !== event.pointerId)?.[1];
    this.follow(before, now, other);
  }

  /**
   * Keep what is under the pointers there.
   *
   * @param {Point} before
   * @param {Point} now
   * @param {Point} [other] The second pointer of a pinch.
   */
  follow(before, now, other) {
    const [from, to] = other
      ? [middle(before, other), middle(now, other)] : [before, now];
    const factor = other
      ? apart(now, other) / Math.max(1, apart(before, other)) : 1;
    const [start, stop] = [this.toMap(from), this.toMap(to)];
    const moved = {
      ...this.view,
      x: this.view.x + start.x - stop.x,
      y: this.view.y + start.y - stop.y,
    };
    this.go(factor === 1 ? moved : zoomAt(moved, factor, start));
  }

  /**
   * End a gesture, which is a tap when it did not move.
   *
   * @param {PointerEvent} event
   */
  release(event) {
    const known = this.pointers.delete(event.pointerId);
    if (known && this.pressed) {
      this.onTap(this.pick(this.pressed));
    }
    this.pressed = null;
  }

  /**
   * Find what is nearest to a tap.
   *
   * @param {Point} point On the screen.
   * @returns {Hit} A stop or a tag wins over a line that is as near.
   */
  pick(point) {
    for (const ring of RINGS) {
      const found = around(point, ring)
        .map(({ x, y }) => document.elementFromPoint(x, y))
        .map((node) => node?.closest(PICKABLE))
        .filter((node) => node && this.svg?.contains(node));
      const best = found.find((node) => !node?.hasAttribute('data-routes'))
        ?? found[0];
      if (best) {
        return hitOf(/** @type {SVGElement} */ (best));
      }
    }
    return null;
  }

  /**
   * Fade everything but some lines and stops.
   *
   * @param {string[]} lines Keys of the lines. None shows everything.
   * @param {Set<string>} stops Keys of the stops.
   * @returns {number} How many pieces of line are lit.
   */
  light(lines, stops) {
    this.svg?.classList.toggle('picked', lines.length > 0);
    let count = 0;
    for (const node of this.svg?.querySelectorAll(PICKABLE) ?? []) {
      const { kerbs, route, routes } = /** @type {SVGElement} */ (
        node
      ).dataset;
      const lit = kerbs !== undefined
        ? stops.has(kerbs)
        : (routes?.split(' ') ?? [route]).some(
          (key) => lines.includes(key ?? ''),
        );
      node.classList.toggle('lit', lit);
      count += lit && routes ? 1 : 0;
    }
    return count;
  }

  /**
   * Ring a stop.
   *
   * @param {string} [key] Leave it out for no ring.
   * @returns {boolean} Whether the stop is on this drawing.
   */
  ring(key) {
    this.svg?.querySelector('#ring')?.remove();
    const stop = [...this.svg?.querySelectorAll('[data-kerbs]') ?? []]
      .find((node) => /** @type {SVGElement} */ (node).dataset.kerbs === key);
    if (!stop || !key) {
      return false;
    }
    const { x, y, width, height } = /** @type {SVGGElement} */ (
      stop
    ).getBBox();
    const ring = document.createElementNS(SVG, 'ellipse');
    ring.id = 'ring';
    ring.setAttribute('cx', String(x + width / 2));
    ring.setAttribute('cy', String(y + height / 2));
    ring.setAttribute('rx', String(width / 2 + 1.2));
    ring.setAttribute('ry', String(height / 2 + 1.2));
    this.svg?.querySelector('#stops')?.after(ring);
    return true;
  }
}

/**
 * Measure between two points.
 *
 * @param {Point} one
 * @param {Point} other
 * @returns {number}
 */
function apart(one, other) {
  return Math.hypot(one.x - other.x, one.y - other.y);
}

/**
 * Find the point halfway between two.
 *
 * @param {Point} one
 * @param {Point} other
 * @returns {Point}
 */
function middle(one, other) {
  return { x: (one.x + other.x) / 2, y: (one.y + other.y) / 2 };
}

/**
 * List points round another.
 *
 * @param {Point} point
 * @param {number} ring How far away, in pixels.
 * @returns {Point[]}
 */
function around({ x, y }, ring) {
  if (!ring) {
    return [{ x, y }];
  }
  return Array.from({ length: SPOKES }, (_, spoke) => {
    const angle = (2 * Math.PI * spoke) / SPOKES;
    return { x: x + ring * Math.cos(angle), y: y + ring * Math.sin(angle) };
  });
}

/**
 * Say what a part of the drawing is.
 *
 * @param {SVGElement} node
 * @returns {Hit}
 */
function hitOf({ dataset }) {
  if (dataset.kerbs !== undefined) {
    return { stop: dataset.kerbs };
  }
  if (dataset.route) {
    return { route: dataset.route };
  }
  return { lines: (dataset.routes ?? '').split(' ') };
}
