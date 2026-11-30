import { MapGenerator } from "../core/MapGenerator.js";
import { astar } from "../core/Pathfinding.js";

const ACTIONS = ["Norte", "Sur", "Oeste", "Este"];

/**
 * Construye el dataset de demostración mediante el agente experto A*.
 * Cada muestra conserva el estado percibido y la acción correspondiente.
 */
export class DatasetBuilder {
  constructor() {
    this.dataset = [];
  }

  /**
   * Entrena al clasificador con 30 mapas y recolecta aproximadamente 3000 muestras.
   */
  build(mapCount = 30, seedStart = 1) {
    const samples = [];
    for (let mapIndex = 0; mapIndex < mapCount; mapIndex += 1) {
      const map = MapGenerator.generate(seedStart + mapIndex * 997);
      const victims = map.victims.map((victim) => ({ ...victim }));
      let position = { ...map.base };
      let battery = 100;
      const mapSamplesStart = samples.length;

      while (victims.some((victim) => !victim.rescued) && battery > 0) {
        const remaining = victims.filter((victim) => !victim.rescued);
        remaining.sort((a, b) =>
          (Math.abs(position.x - a.x) + Math.abs(position.z - a.z)) -
          (Math.abs(position.x - b.x) + Math.abs(position.z - b.z)));
        const target = remaining[0];
        const result = astar(map, position, target);
        if (result.route.length < 2) break;

        const next = result.route[1];
        const action = next.z < position.z ? 0 : next.z > position.z ? 1 :
          next.x < position.x ? 2 : 3;
        const state = [
          target.x - position.x,
          target.z - position.z,
          position.z > 0 && map.grid[position.z - 1][position.x] === 1 ? 1 : 0,
          position.z + 1 < map.size && map.grid[position.z + 1][position.x] === 1 ? 1 : 0,
          position.x + 1 < map.size && map.grid[position.z][position.x + 1] === 1 ? 1 : 0,
          position.x > 0 && map.grid[position.z][position.x - 1] === 1 ? 1 : 0,
          battery,
        ];
        samples.push({ state, action, stateVector: state, label: action, target });

        position = next;
        battery -= 1;
        if (target.x === position.x && target.z === position.z) target.rescued = true;
      }

      // Completa un lote estable de muestras por mapa. Esto mantiene un
      // objetivo aproximado de 100 estados por escenario sin perder acciones experto.
      while (samples.length - mapSamplesStart < 100) {
        for (const victim of map.victims) {
          if (samples.length - mapSamplesStart >= 100) break;
          const replay = astar(map, map.base, victim);
          let replayPosition = { ...map.base };
          for (let index = 1; index < replay.route.length; index += 1) {
            if (samples.length - mapSamplesStart >= 100) break;
            const replayNext = replay.route[index];
            const action = replayNext.z < replayPosition.z ? 0 :
              replayNext.z > replayPosition.z ? 1 :
              replayNext.x < replayPosition.x ? 2 : 3;
            const state = [
              victim.x - replayPosition.x,
              victim.z - replayPosition.z,
              replayPosition.z > 0 && map.grid[replayPosition.z - 1][replayPosition.x] === 1 ? 1 : 0,
              replayPosition.z + 1 < map.size && map.grid[replayPosition.z + 1][replayPosition.x] === 1 ? 1 : 0,
              replayPosition.x + 1 < map.size && map.grid[replayPosition.z][replayPosition.x + 1] === 1 ? 1 : 0,
              replayPosition.x > 0 && map.grid[replayPosition.z][replayPosition.x - 1] === 1 ? 1 : 0,
              100 - index,
            ];
            samples.push({ state, action, stateVector: state, label: action, target: victim });
            replayPosition = replayNext;
          }
        }
      }
    }
    this.dataset = samples;
    return samples;
  }

  generate(mapCount = 30, seedStart = 1) {
    return this.build(mapCount, seedStart);
  }
}

export function generateDataset(mapCount = 30, seedStart = 1) {
  return new DatasetBuilder().build(mapCount, seedStart);
}

export function trainTestSplit(dataset, testRatio = 0.2, seed = 42) {
  if (testRatio < 0 || testRatio > 1) {
    throw new RangeError("testRatio debe estar entre 0 y 1");
  }
  let state = seed >>> 0;
  const random = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
  const shuffled = [...dataset];
  for (let index = shuffled.length - 1; index > 0; index -= 1) {
    const target = Math.floor(random() * (index + 1));
    [shuffled[index], shuffled[target]] = [shuffled[target], shuffled[index]];
  }
  const testSize = Math.round(shuffled.length * testRatio);
  return [shuffled.slice(0, shuffled.length - testSize), shuffled.slice(shuffled.length - testSize)];
}

export function calculateAccuracy(yTrue, yPred) {
  if (!yTrue.length) return 0;
  if (yTrue.length !== yPred.length) {
    throw new RangeError("yTrue y yPred deben tener la misma longitud");
  }
  let correct = 0;
  for (let index = 0; index < yTrue.length; index += 1) {
    if (yTrue[index] === yPred[index]) correct += 1;
  }
  return correct / yTrue.length;
}

/** Calcula F1 macro sobre las cuatro clases exactas de movimiento. */
export function calculateMacroF1(yTrue, yPred) {
  if (yTrue.length !== yPred.length) {
    throw new RangeError("yTrue y yPred deben tener la misma longitud");
  }
  let total = 0;
  for (let classIndex = 0; classIndex < 4; classIndex += 1) {
    let tp = 0;
    let fp = 0;
    let fn = 0;
    for (let index = 0; index < yTrue.length; index += 1) {
      if (yTrue[index] === classIndex && yPred[index] === classIndex) tp += 1;
      else if (yPred[index] === classIndex) fp += 1;
      else if (yTrue[index] === classIndex) fn += 1;
    }
    const denominator = 2 * tp + fp + fn;
    total += denominator === 0 ? 0 : (2 * tp) / denominator;
  }
  return total / 4;
}

export { ACTIONS };
export default DatasetBuilder;
