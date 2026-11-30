/**
 * Funciones de navegación sobre una cuadrícula.
 * Las cuadrículas usan 0 para celda libre y 1 para obstáculo.
 */
function normalizeMap(map) {
  return Array.isArray(map) ? map : map?.grid;
}

function normalizePoint(point) {
  if (Array.isArray(point)) return { x: point[0], z: point[1] };
  return point;
}

function isFree(grid, x, z) {
  return z >= 0 && z < grid.length && x >= 0 && x < grid[z].length &&
    grid[z][x] === 0;
}

function neighbors(grid, position) {
  return [
    { x: position.x, z: position.z - 1 },
    { x: position.x, z: position.z + 1 },
    { x: position.x - 1, z: position.z },
    { x: position.x + 1, z: position.z },
  ].filter((point) => isFree(grid, point.x, point.z));
}

function reconstruct(cameFrom, current) {
  const route = [current];
  let key = `${current.x},${current.z}`;
  while (cameFrom.has(key)) {
    current = cameFrom.get(key);
    route.unshift(current);
    key = `${current.x},${current.z}`;
  }
  return route;
}

function elapsed(start) {
  return typeof performance !== "undefined"
    ? performance.now() - start
    : 0;
}

/**
 * Estrategia reactiva ciega: avanza hacia el objetivo y sortecha
 * aleatoriamente un obstáculo cuando la celda deseada está bloqueada.
 */
export function reactiveStep(map, position, target, random = Math.random) {
  const grid = normalizeMap(map);
  const from = normalizePoint(position);
  const goal = normalizePoint(target);
  const dx = Math.sign(goal.x - from.x);
  const dz = Math.sign(goal.z - from.z);
  const alternatives = neighbors(grid, from)
    .filter((point) => !(point.x === from.x && point.z === from.z));

  const preferred = [];
  if (dx !== 0) preferred.push({ x: from.x + dx, z: from.z });
  if (dz !== 0) preferred.push({ x: from.x, z: from.z + dz });

  const direct = preferred[0];
  if (direct && isFree(grid, direct.x, direct.z)) {
    return {
      action: direct.x !== from.x ? (direct.x > from.x ? 3 : 2) :
        (direct.z > from.z ? 1 : 0),
      next: direct,
    };
  }

  if (alternatives.length === 0) return { action: null, next: { ...from } };
  const next = alternatives[Math.floor(random() * alternatives.length)];
  const action = next.z < from.z ? 0 : next.z > from.z ? 1 :
    next.x < from.x ? 2 : 3;
  return { action, next };
}

export function bfs(map, start, goal) {
  const grid = normalizeMap(map);
  const origin = normalizePoint(start);
  const destination = normalizePoint(goal);
  const startTime = typeof performance !== "undefined" ? performance.now() : 0;
  const startKey = `${origin.x},${origin.z}`;
  const goalKey = `${destination.x},${destination.z}`;
  const queue = [origin];
  const visited = new Set([startKey]);
  const cameFrom = new Map();
  let nodesExpanded = 0;

  while (queue.length > 0) {
    const current = queue.shift();
    nodesExpanded += 1;
    const currentKey = `${current.x},${current.z}`;
    if (currentKey === goalKey) {
      const route = reconstruct(cameFrom, current);
      const executionTime = elapsed(startTime);
      return { route, path: route, nodesExpanded, executionTime, executionTimeMs: executionTime, timeMs: executionTime };
    }
    for (const next of neighbors(grid, current)) {
      const nextKey = `${next.x},${next.z}`;
      if (!visited.has(nextKey)) {
        visited.add(nextKey);
        cameFrom.set(nextKey, current);
        queue.push(next);
      }
    }
  }
  const executionTime = elapsed(startTime);
  return { route: [], path: [], nodesExpanded, executionTime, executionTimeMs: executionTime, timeMs: executionTime };
}

export function astar(map, start, goal) {
  const grid = normalizeMap(map);
  const origin = normalizePoint(start);
  const destination = normalizePoint(goal);
  const startTime = typeof performance !== "undefined" ? performance.now() : 0;
  const heuristic = (point) =>
    Math.abs(point.x - destination.x) + Math.abs(point.z - destination.z);
  const open = [{ ...origin, g: 0, f: heuristic(origin) }];
  const cameFrom = new Map();
  const bestCost = new Map([[`${origin.x},${origin.z}`, 0]]);
  let nodesExpanded = 0;

  while (open.length > 0) {
    open.sort((a, b) => a.f - b.f || a.g - b.g);
    const current = open.shift();
    nodesExpanded += 1;
    if (current.x === destination.x && current.z === destination.z) {
      const route = reconstruct(cameFrom, current);
      return { route, path: route, nodesExpanded, executionTime: elapsed(startTime), cost: current.g };
    }

    for (const next of neighbors(grid, current)) {
      const newCost = current.g + 1;
      const nextKey = `${next.x},${next.z}`;
      if (newCost < (bestCost.get(nextKey) ?? Infinity)) {
        bestCost.set(nextKey, newCost);
        cameFrom.set(nextKey, current);
        open.push({ ...next, g: newCost, f: newCost + heuristic(next) });
      }
    }
  }
  return { route: [], path: [], nodesExpanded, executionTime: elapsed(startTime), cost: Infinity };
}

export class Pathfinding {
  reactiveStep(map, position, target, random) {
    return reactiveStep(map, position, target, random);
  }
  bfs(map, start, goal) {
    return bfs(map, start, goal);
  }
  astar(map, start, goal) {
    return astar(map, start, goal);
  }
}

export default Pathfinding;
