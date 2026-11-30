/**
 * Red neuronal MLP para inferencia de las cuatro acciones de movimiento.
 * TensorFlow.js debe estar disponible como window.tf desde el HTML.
 */
export class MLPModel {
  constructor(options = {}) {
    this.inputSize = options.inputSize ?? 7;
    this.hiddenUnits = options.hiddenUnits ?? 32;
    this.learningRate = options.learningRate ?? 0.01;
    this.model = null;
  }

  getTf() {
    if (typeof window === "undefined" || !window.tf) {
      throw new Error("TensorFlow.js no está disponible: cargue window.tf antes de usar MLPModel");
    }
    return window.tf;
  }

  build() {
    const tf = this.getTf();
    this.model = tf.sequential();
    this.model.add(tf.layers.dense({
      inputShape: [this.inputSize],
      units: this.hiddenUnits,
      activation: "relu",
    }));
    this.model.add(tf.layers.dense({
      units: this.hiddenUnits,
      activation: "relu",
    }));
    this.model.add(tf.layers.dense({
      units: 4,
      activation: "softmax",
    }));
    this.model.compile({
      optimizer: tf.train.adam(this.learningRate),
      loss: "sparseCategoricalCrossentropy",
      metrics: ["accuracy"],
    });
  }

  /** Entrena el MLP en el conjunto de muestras del agente experto. */
  async train(X, y, epochs = 30) {
    if (X.length !== y.length) throw new RangeError("X y y deben tener la misma longitud");
    if (!X.length) throw new RangeError("No hay muestras para entrenar");
    this.inputSize = X[0].length;
    this.build();
    const tf = this.getTf();
    this.minimums = X[0].map((_, column) => Math.min(...X.map((row) => row[column])));
    this.maximums = X[0].map((_, column) => Math.max(...X.map((row) => row[column])));
    const normalized = X.map((row) => this.normalize(row));
    const xs = tf.tensor2d(normalized);
    const ys = tf.tensor1d(y, "int32");
    const history = await this.model.fit(xs, ys, {
      epochs,
      batchSize: 32,
      shuffle: true,
      verbose: 0,
    });
    xs.dispose();
    ys.dispose();
    return history;
  }

  normalize(state) {
    return state.map((value, index) => {
      const range = this.maximums[index] - this.minimums[index];
      return range === 0 ? 0 : (value - this.minimums[index]) / range;
    });
  }

  /** Ejecuta una única inferencia optimizada y devuelve una clase 0-3. */
  predict(stateVector) {
    if (!this.model) throw new Error("MLP aún no ha sido entrenado");
    const tf = this.getTf();
    const input = tf.tensor2d([this.normalize(stateVector)]);
    const probabilities = this.model.predict(input);
    const values = probabilities.dataSync();
    input.dispose();
    probabilities.dispose();
    return values.indexOf(Math.max(...values));
  }

  predictBatch(states) {
    return states.map((state) => this.predict(state));
  }
}

export default MLPModel;
