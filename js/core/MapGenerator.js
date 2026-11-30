/**
 * Generador determinista de mapas para el simulador de rescate.
 * Cada mapa usa una cuadrícula de 20 x 20 con 0 = libre y 1 = obstáculo.
 */
export const GRID_SIZE = 20;
export const OBSTACLE = 1;
export const FREE = 0;

function mulberry32(seed) {
  let state = seed >>> 0;
  return function random() {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function key(x, z) {
  return `${x},${z}`;
}

function neighbors(grid, x, z) {
  const result = [];
  for (const [dx, dz] of [[0, -1], [0, 1], [-1, 0], [1, 0]]) {
    const nx = x + dx;
    const nz = z + dz;
    if (nx >= 0 && nz >= 0 && nx < grid.length && nz < grid.length &&
        grid[nz][nx] === FREE) {
      result.push({ x: nx, z: nz });
    }
  }
  return result;
}

function allVictimsReachable(grid, base, victims) {
  const visited = new Set([key(base.x, base.z)]);
  const queue = [base];
  for (let index = 0; index < queue.length; index += 1) {
    const current = queue[index];
    for (const next of neighbors(grid, current.x, current.z)) {
      const nextKey = key(next.x, next.z);
      if (!visited.has(nextKey)) {
        visited.add(nextKey);
        queue.push(next);
      }
    }
  }
  return victims.every((victim) => visited.has(key(victim.x, victim.z)));
}

export class MapGenerator {
  constructor(seed = 1) {
    this.seed = Number(seed) || 1;
  }

  generate(seed = this.seed) {
    const random = mulberry32(Number(seed) || 1);
    let bestMap = null;

    for (let attempt = 0; attempt < 100; attempt += 1) {
      const grid = Array.from({ length: GRID_SIZE }, () =>
        Array(GRID_SIZE).fill(FREE));
      const base = { x: 1 + Math.floor(random() * 3), z: 1 + Math.floor(random() * 3) };
      grid[base.z][base.x] = FREE;

      for (let z = 0; z < GRID_SIZE; z += 1) {
        for (let x = 0; x < GRID_SIZE; x += 1) {
          if (key(x, z) !== key(base.x, base.z) && random() < 0.18) {
            grid[z][x] = OBSTACLE;
          }
        }
      }
      grid[base.z][base.x] = FREE;

      const candidates = [];
      for (let z = 0; z < GRID_SIZE; z += 1) {
        for (let x = 0; x < GRID_SIZE; x += 1) {
          if (grid[z][x] === FREE) {
            const distance = Math.abs(base.x - x) + Math.abs(base.z - z);
            if (distance >= 8) candidates.push({ x, z });
          }
        }
      }

      candidates.sort((a, b) => a.z - b.z || a.x - b.x);
      const victims = [];
      while (victims.length < 4 && candidates.length > 0) {
        const index = Math.floor(random() * candidates.length);
        const candidate = candidates.splice(index, 1)[0];
        victims.push({ x: candidate.x, z: candidate.z, rescued: false });
      }

      if (victims.length === 4 &&
          allVictimsReachable(grid, base, victims)) {
        bestMap = {
          grid,
          size: GRID_SIZE,
          width: GRID_SIZE,
          height: GRID_SIZE,
            obstacles: [],
          base: { ...base },
          victims,
          seed: Number(seed) || 1,
        };
        bestMap.obstacles = [];
        for (let z = 0; z < GRID_SIZE; z += 1) {
          for (let x = 0; x < GRID_SIZE; x += 1) {
            if (grid[z][x] === OBSTACLE) bestMap.obstacles.push({ x, z });
          }
        }
        break;
      }
    }

    if (!bestMap) {
      const grid = Array.from({ length: GRID_SIZE }, () => Array(GRID_SIZE).fill(FREE));
      bestMap = {
        grid,
        size: GRID_SIZE,
        base: { x: 0, z: 0 },
        victims: [
          { x: 19, z: 19, rescued: false },
          { x: 0, z: 19, rescued: false },
          { x: 19, z: 0, rescued: false },
          { x: 10, z: 10, rescued: false },
        ],
        seed: Number(seed) || 1,
      };
      bestMap.obstacles = [];
    }
    return bestMap;
  }

  static generate(seed = 1) {
    return new MapGenerator(seed).generate(seed);
  }
}

export function generateMap(seed = 1) {
  return MapGenerator.generate(seed);
}

export default MapGenerator;
