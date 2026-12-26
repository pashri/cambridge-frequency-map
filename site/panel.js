// @ts-check
import {
  DAYS, endsOf, firstAndLast, lettersInWords, sharedWith,
} from './data.js';

/** @typedef {import('./data.js').WebData} WebData */

/**
 * Make an element with some content.
 *
 * @param {string} tag
 * @param {(string | Node)[]} content
 * @param {Record<string, string>} [attributes]
 * @returns {HTMLElement}
 */
export function element(tag, content, attributes = {}) {
  const node = document.createElement(tag);
  node.append(...content);
  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value);
  }
  return node;
}

/**
 * Make the tag of a route as the map has it.
 *
 * @param {WebData} data
 * @param {string} key
 * @param {string} time Name of the time of day, for its colour.
 * @returns {HTMLElement}
 */
export function chip(data, key, time) {
  const { number, letters, rounded, kinds } = data.routes[key];
  const small = letters
    ? [element('sup', [letters], { 'aria-hidden': 'true' })] : [];
  const shape = rounded ? ' round' : '';
  return element('span', [number, ...small], {
    class: `chip ${kinds[time]}${shape}`,
  });
}

/**
 * Make a button that shows a route.
 *
 * @param {WebData} data
 * @param {string} key
 * @param {string} time
 * @returns {HTMLElement} With the route in `data-pick-route`.
 */
export function routeButton(data, key, time) {
  const { ends } = data.routes[key];
  return element('button', [chip(data, key, time), ` ${ends}`], {
    type: 'button', class: 'route', 'data-pick-route': key,
  });
}

/**
 * Make a table with a heading for each column and each row.
 *
 * @param {string[]} heads
 * @param {(string | Node)[][]} rows
 * @returns {HTMLElement}
 */
export function table(heads, rows) {
  const head = element('tr', heads.map(
    (text) => element('th', [text], { scope: 'col' }),
  ));
  const body = rows.map(([first, ...others]) => element('tr', [
    element('th', [first], { scope: 'row' }),
    ...others.map((cell) => element('td', [cell])),
  ]));
  return element('table', [
    element('thead', [head]), element('tbody', body),
  ]);
}

/**
 * Describe a route.
 *
 * @param {WebData} data
 * @param {string} key
 * @param {string} time
 * @returns {HTMLElement[]}
 */
export function routePanel(data, key, time) {
  const route = data.routes[key];
  const shared = sharedWith(data, key);
  const notes = [
    `${route.operator}.`,
    lettersInWords(route.letters),
    shared && `Shares its line on the map with ${shared}.`,
  ].filter(Boolean).join(' ');
  return [
    element('h2', [chip(data, key, time), ` ${route.ends}`]),
    element('p', [notes]),
    table(['When', 'How often'], data.times.map(
      ({ name, title }) => [title, route.often[name]],
    )),
    table(
      ['First and last, all the way', ...endsOf(route).map((end) => `From ${end}`)],
      Object.entries(DAYS).map(([day, title]) => [
        title, ...route.buses[day].map(firstAndLast),
      ]),
    ),
    ...stopList(data, route.stops),
  ];
}

/**
 * List the stops of a route, folded away.
 *
 * @param {WebData} data
 * @param {string[]} stops
 * @returns {HTMLElement[]} Empty when none is on the map.
 */
function stopList(data, stops) {
  if (!stops.length) {
    return [];
  }
  const items = stops.map((key) => element('li', [
    element('button', [data.stops[key].name], {
      type: 'button', 'data-pick-stop': key,
    }),
  ]));
  return [element('details', [
    element('summary', [`Stops on the map (${stops.length})`]),
    element('ol', items),
  ])];
}

/**
 * Describe a stop.
 *
 * @param {WebData} data
 * @param {string} key
 * @param {string} time
 * @returns {HTMLElement[]}
 */
export function stopPanel(data, key, time) {
  const { name, calls } = data.stops[key];
  const title = data.times.find((one) => one.name === time)?.title ?? '';
  return [
    element('h2', [name]),
    calls.length
      ? table(['Route', title], calls.map(({ route, often }) => [
        routeButton(data, route, time), often[time],
      ]))
      : element('p', ['Buses only set down here.']),
  ];
}

/**
 * Offer the routes that share a line.
 *
 * @param {WebData} data
 * @param {string[]} routes
 * @param {string} time
 * @returns {HTMLElement[]}
 */
export function choicePanel(data, routes, time) {
  return [
    element('h2', ['Routes on this line']),
    element('ul', routes.map(
      (key) => element('li', [routeButton(data, key, time)]),
    ), { class: 'routes' }),
  ];
}

/**
 * Describe the coaches.
 *
 * @returns {HTMLElement[]}
 */
export function coachPanel() {
  return [
    element('h2', ['Coaches']),
    element('p', [
      'Long-distance coaches use this road. The map does not show how often.',
    ]),
  ];
}

/**
 * List every route.
 *
 * @param {WebData} data
 * @param {string} time
 * @returns {HTMLElement}
 */
export function routeTable(data, time) {
  const title = data.times.find((one) => one.name === time)?.title ?? '';
  return table(['Route', title], Object.keys(data.routes).map((key) => [
    routeButton(data, key, time), data.routes[key].often[time],
  ]));
}
