/**
 * Clasificador k-NN con distancia euclidiana normalizada.
 * No usa librerías externas ni modifica el dataset al cambiar k.
 */
export class KNN {
  constructor(k = 3) {
    this.k = this.validateK(k);
    this.samples = [];
  }

  validateK(k) {
    const value = Math.round(Number(k));
    if (!Number.isFinite(value) || value < 1 || value > 15) {
      throw new RangeError("k debe estar entre 1 y 15");
    }
    return value;
  }

  setK(k) {
    this.k = this.validateK(k);
  }

  fit(X, y) {
    if (X.length !== y.length) throw new RangeError("X y y deben tener la misma longitud");
    this.samples = X.map((state, index) => ({
      state: [...state],
      label: y[index],
    }));
    const dimensions = X[0]?.length ?? 0;
    this.minimums = Array(dimensions).fill(Infinity);
    this.maximums = Array(dimensions).fill(-Infinity);
    for (const state of X) {
      for (let dimension = 0; dimension < dimensions; dimension += 1) {
        this.minimums[dimension] = Math.min(this.minimums[dimension], state[dimension]);
        this.maximums[dimension] = Math.max(this.maximums[dimension], state[dimension]);
      }
    }
  }

  train(X, y) {
    this.fit(X, y);
  }

  normalize(state) {
    return state.map((value, index) => {
      const range = this.maximums[index] - this.minimums[index];
      return range === 0 ? 0 : (value - this.minimums[index]) / range;
    });
  }

  predict(state) {
    if (this.samples.length === 0) throw new Error("KNN aún no ha sido entrenado");
    const vector = this.normalize(state);
    const nearest = this.samples.map((sample) => {
      const normalized = this.normalize(sample.state);
      let distance = 0;
      for (let index = 0; index < vector.length; index += 1) {
        distance += (vector[index] - normalized[index]) ** 2;
      }
      return { distance: Math.sqrt(distance), label: sample.label };
    }).sort((a, b) => a.distance - b.distance).slice(0, this.k);

    const votes = [0, 0, 0, 0];
    for (const neighbor of nearest) votes[neighbor.label] = (votes[neighbor.label] ?? 0) + 1;
    return votes.indexOf(Math.max(...votes));
  }

  predictBatch(states) {
    return states.map((state) => this.predict(state));
  }
}

export function euclideanDistance(a, b) {
  return Math.sqrt(a.reduce((sum, value, index) =>
    sum + (value - b[index]) ** 2, 0));
}

export default KNN;
