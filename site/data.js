// @ts-check

/**
 * @typedef {object} TimeOfDay
 * @property {string} name
 * @property {string} title
 * @property {string} words Its days and hours.
 */

/**
 * First and last bus. Null when none leaves there on such a day, and empty
 * when they all go only a part of the way.
 *
 * @typedef {string[] | null} FirstAndLast
 */

/**
 * @typedef {object} Route
 * @property {string} number
 * @property {string} letters `e`, `s`, both or neither.
 * @property {boolean} rounded
 * @property {string} operator
 * @property {string} ends Its two ends, with a dash between them.
 * @property {string} line Key of the line that it is drawn as.
 * @property {Record<string, string>} kinds Class by time of day.
 * @property {Record<string, string>} often Words by time of day.
 * @property {Record<string, FirstAndLast[]>} buses By kind of day, from the
 *   first end and from the second.
 * @property {string[]} stops Keys in order of travel.
 */

/**
 * @typedef {object} Stop
 * @property {string} name
 * @property {{route: string, often: Record<string, string>}[]} calls
 */

/**
 * @typedef {object} WebData
 * @property {TimeOfDay[]} times
 * @property {Record<string, Route>} routes In the order to list them.
 * @property {Record<string, Stop>} stops
 */

/** Titles of the kinds of day, in order. */
export const DAYS = Object.freeze({
  weekday: 'Weekdays', saturday: 'Saturday', sunday: 'Sunday',
});

/**
 * List the routes that some lines of the drawing carry.
 *
 * @param {WebData} data
 * @param {string[]} lines Keys from a line's `data-routes`.
 * @returns {string[]} Keys of the routes, in the order of the list.
 */
export function routesOf(data, lines) {
  return Object.keys(data.routes)
    .filter((key) => lines.includes(data.routes[key].line));
}

/**
 * Name the two ends of a route.
 *
 * @param {Route} route
 * @returns {string[]}
 */
export function endsOf(route) {
  return route.ends.split(' – ');
}

/**
 * Name the routes that share a route's line.
 *
 * @param {WebData} data
 * @param {string} key
 * @returns {string} Their numbers, or an empty text when it has its own.
 */
export function sharedWith(data, key) {
  return routesOf(data, [data.routes[key].line])
    .filter((other) => other !== key)
    .map((other) => data.routes[other].number)
    .join(' and ');
}

/**
 * Say what a route's letters mean.
 *
 * @param {string} letters
 * @returns {string} Empty when there are none.
 */
export function lettersInWords(letters) {
  return [
    letters.includes('e') ? 'The last weekday bus starts before 21:00.' : '',
    letters.includes('s') ? 'No Sunday buses.' : '',
  ].filter(Boolean).join(' ');
}

/**
 * Say when the first and the last bus leave.
 *
 * @param {FirstAndLast} pair
 * @returns {string}
 */
export function firstAndLast(pair) {
  if (!pair) {
    return 'none';
  }
  const [first, last] = pair;
  if (first === undefined) {
    return 'part of the way only';
  }
  return first === last ? first : `${first} to ${last}`;
}

/**
 * Tell which stops a route calls at.
 *
 * @param {WebData} data
 * @param {string[]} routes
 * @returns {Set<string>} Keys of the stops.
 */
export function stopsOf(data, routes) {
  return new Set(
    Object.entries(data.stops)
      .filter(([, { calls }]) => calls.some(
        ({ route }) => routes.includes(route),
      ))
      .map(([key]) => key),
  );
}

/**
 * Name the file of a drawing at a time of day.
 *
 * @param {string} view Such as "map".
 * @param {string} time Name of the time of day.
 * @returns {string}
 */
export function bandFile(view, time) {
  return `${view}-${time}.svg`;
}
