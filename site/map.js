// @ts-check
import { bandFile, routesOf, stopsOf } from './data.js';
import {
  choicePanel, coachPanel, element, routePanel, routeTable, stopPanel,
} from './panel.js';
import { Stage, loadSvg } from './stage.js';

const STEP = 1.6; // of a zoom button
const NUDGE = 0.15; // of the view, for an arrow key
/** @type {Record<string, [number, number]>} */
const ARROWS = {
  ArrowLeft: [-NUDGE, 0],
  ArrowRight: [NUDGE, 0],
  ArrowUp: [0, -NUDGE],
  ArrowDown: [0, NUDGE],
};

/** @typedef {import('./data.js').WebData} WebData */
/** @typedef {{stop?: string, route?: string, choice?: string[]}} Pick */

/**
 * Find an element that has to be there.
 *
 * @param {string} selector
 * @returns {HTMLElement}
 * @throws {Error} When it is not.
 */
function required(selector) {
  const found = document.querySelector(selector);
  if (!(found instanceof HTMLElement)) {
    throw new Error(`no ${selector}`);
  }
  return found;
}

/** The page: what is shown, and what is picked. */
class Page {
  /** @param {WebData} data */
  constructor(data) {
    this.data = data;
    this.view = 'map';
    this.time = data.times[0].name;
    /** @type {Pick} */
    this.picked = {};
    this.turn = 0;
    this.panel = required('#panel');
    this.intro = [...this.panel.childNodes];
    this.stage = new Stage(required('#viewport'), (hit) => this.tap(hit));
  }

  /**
   * Show a view at a time of day.
   *
   * @param {string} view
   * @param {string} time
   * @returns {Promise<void>} Only the last of some calls has an effect.
   */
  async show(view, time) {
    this.turn += 1;
    const { turn } = this;
    const fresh = view !== this.view || !this.stage.svg
      || time === this.data.times[0].name;
    say('Loading the map…');
    try {
      const [whole, band] = await Promise.all([
        fresh ? loadSvg(`${view}.svg`) : null,
        time === this.data.times[0].name
          ? null : loadSvg(bandFile(view, time)),
      ]);
      if (turn === this.turn) {
        this.put(view, time, whole, band);
      }
    } catch (error) {
      if (turn === this.turn) {
        this.fail(error);
      }
    }
  }

  /**
   * Put drawings that have loaded on the page.
   *
   * @param {string} view
   * @param {string} time
   * @param {SVGSVGElement | null} whole
   * @param {SVGSVGElement | null} band
   */
  put(view, time, whole, band) {
    const { drawn, stage } = this.kept(view);
    if (whole) {
      stage.show(whole, boxOf(view));
    }
    if (band) {
      stage.swap(band);
    }
    if (drawn) {
      stage.go(drawn);
      stage.draw();
    }
    Object.assign(this, { view, time });
    say('');
    this.refresh();
  }

  /**
   * Remember the place on the map when only the time changes.
   *
   * @param {string} view The view to come.
   * @returns {{drawn: import('./view.js').View | null, stage: Stage}}
   */
  kept(view) {
    const { stage } = this;
    return { stage, drawn: view === this.view && stage.svg ? stage.view : null };
  }

  /**
   * Say that something did not load, and go back to what is shown.
   *
   * @param {unknown} error
   */
  fail(error) {
    console.error(error);
    say('That map did not load. Check your connection and try again.');
    check('view', this.view);
    check('time', this.time);
  }

  /**
   * Pick what a tap found.
   *
   * @param {import('./stage.js').Hit} hit
   */
  tap(hit) {
    say('');
    if (hit?.stop) {
      this.pick({ stop: hit.stop });
    } else if (hit?.route) {
      this.pick(
        hit.route in this.data.routes
          ? { route: hit.route } : { choice: [] },
      );
    } else if (hit?.lines) {
      const found = routesOf(this.data, hit.lines);
      this.pick(found.length === 1 ? { route: found[0] } : { choice: found });
    } else {
      this.pick({});
    }
  }

  /**
   * Show a route, a stop, a choice of routes, or nothing.
   *
   * @param {Pick} picked
   */
  pick(picked) {
    this.picked = picked;
    this.refresh();
    this.panel.scrollTop = 0;
  }

  /**
   * Pick from a list, on a map that has it.
   *
   * @param {Pick} picked
   */
  async find(picked) {
    this.pick(picked);
    const { stage } = this;
    const there = picked.stop
      ? stage.ring(picked.stop)
      : (stage.svg?.querySelector('[data-routes].lit') ?? null) !== null;
    if (!there && this.view !== 'map') {
      check('view', 'map');
      await this.show('map', this.time);
    }
    stage.visit();
  }

  /** Bring the panel, the list and the map in line with what is picked. */
  refresh() {
    const { data, time, picked, stage } = this;
    const route = picked.route ? data.routes[picked.route] : null;
    const members = route ? routesOf(data, [route.line]) : [];
    stage.light(members, stopsOf(data, members));
    stage.ring(picked.stop);
    this.panel.replaceChildren(...this.words());
    required('#routes').replaceChildren(routeTable(data, time));
    required('#when').textContent = data.times
      .find(({ name }) => name === time)?.words ?? '';
  }

  /**
   * Describe what is picked.
   *
   * @returns {Node[]}
   */
  words() {
    const { data, time, picked } = this;
    const clear = element('button', ['Clear'], {
      type: 'button', class: 'clear', 'data-pick-none': '',
    });
    if (picked.stop) {
      return [clear, ...stopPanel(data, picked.stop, time)];
    }
    if (picked.route) {
      return [clear, ...routePanel(data, picked.route, time)];
    }
    if (picked.choice?.length) {
      return [clear, ...choicePanel(data, picked.choice, time)];
    }
    return picked.choice ? [clear, ...coachPanel()] : this.intro;
  }
}

/**
 * Tell the reader what is going on.
 *
 * @param {string} text
 */
function say(text) {
  required('#status').textContent = text;
}

/**
 * Tick one of a group of choices.
 *
 * @param {string} name
 * @param {string} value
 */
function check(name, value) {
  const input = required(`input[name="${name}"][value="${value}"]`);
  /** @type {HTMLInputElement} */ (input).checked = true;
}

/**
 * Find the part of a drawing that is the map, without the empty paper.
 *
 * @param {string} view
 * @returns {import('./view.js').View} In millimetres.
 */
function boxOf(view) {
  const [x, y, w, h] = (
    required(`input[name="view"][value="${view}"]`).dataset.box ?? ''
  ).split(' ').map(Number);
  return { x, y, w, h };
}

/**
 * Find which of the choices of a group is ticked.
 *
 * @param {string} name
 * @returns {string}
 */
function checked(name) {
  return /** @type {HTMLInputElement} */ (
    required(`input[name="${name}"]:checked`)
  ).value;
}

/**
 * Wire the buttons, the choices and the keys.
 *
 * @param {Page} page
 */
function wire(page) {
  const { stage } = page;
  required('#zoom-in').addEventListener('click', () => stage.zoom(STEP));
  required('#zoom-out').addEventListener('click', () => stage.zoom(1 / STEP));
  required('#zoom-reset').addEventListener('click', () => stage.reset());
  required('#choices').addEventListener('change', () => {
    page.show(checked('view'), checked('time'));
  });
  required('main').addEventListener('click', (event) => {
    const button = event.target instanceof Element
      ? event.target.closest('button') : null;
    choose(page, button?.dataset ?? {});
  });
  required('#viewport').addEventListener('keydown', (event) => {
    if (event.target === event.currentTarget && event.key in ARROWS) {
      event.preventDefault();
      stage.pan(...ARROWS[event.key]);
    }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      page.pick({});
    }
  });
}

/**
 * Pick what a button of the panel or the list stands for.
 *
 * @param {Page} page
 * @param {DOMStringMap} dataset
 */
function choose(page, { pickRoute, pickStop, pickNone }) {
  if (pickRoute || pickStop) {
    page.find(pickRoute ? { route: pickRoute } : { stop: pickStop });
    required('#panel').focus({ preventScroll: true });
    required('#viewport').scrollIntoView({ block: 'nearest' });
  } else if (pickNone !== undefined) {
    page.pick({});
    required('#panel').focus({ preventScroll: true });
  }
}

/**
 * Show the viewer or the plain pictures.
 *
 * @param {boolean} ready Whether the viewer has a map.
 */
function swapped(ready) {
  required('#pictures').hidden = ready;
  required('#viewer').hidden = !ready;
  required('#list').hidden = !ready;
}

/** Load the words, then put the viewer where the pictures are. */
async function main() {
  const response = await fetch('web.json');
  if (!response.ok) {
    throw new Error(`web.json: ${response.status}`);
  }
  const page = new Page(await response.json());
  swapped(true);
  wire(page);
  await page.show(checked('view'), checked('time'));
  if (!page.stage.svg) {
    swapped(false);
    throw new Error('the first map did not load');
  }
}

if (typeof document !== 'undefined') {
  main().catch((error) => {
    console.error(error);
    required('#sorry').textContent = 'The map that you can tap did not load. '
      + 'These are pictures of it.';
  });
}
