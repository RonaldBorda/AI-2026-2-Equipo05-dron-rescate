/**
 * Representa el estado y las acciones básicas del dron de rescate.
 */
export class DroneAgent {
  constructor(options = {}) {
    const position = options.position ?? options.base ?? options;
    this.x = position.x ?? 0;
    this.z = position.z ?? 0;
    this.battery = options.battery ?? 100;
    this.rescued = options.rescued ?? 0;
    this.steps = options.steps ?? 0;
  }

  /**
   * Percibe el entorno local y devuelve:
   * [delta_x, delta_z, celda_N, celda_S, celda_E, celda_O, batería].
   * Las celdas usan 1 para bloqueada y 0 para libre.
   */
  perceive(map, target = null) {
    const grid = Array.isArray(map) ? map : map?.grid;
    const goal = target ?? map?.victims?.find((victim) => !victim.rescued);
    const deltaX = goal ? goal.x - this.x : 0;
    const deltaZ = goal ? goal.z - this.z : 0;
    const isBlocked = (x, z) =>
      z < 0 || z >= grid.length || x < 0 || x >= grid[z].length || grid[z][x] === 1;
    return [
      deltaX,
      deltaZ,
      isBlocked(this.x, this.z - 1) ? 1 : 0,
      isBlocked(this.x, this.z + 1) ? 1 : 0,
      isBlocked(this.x + 1, this.z) ? 1 : 0,
      isBlocked(this.x - 1, this.z) ? 1 : 0,
      this.battery,
    ];
  }

  /**
   * Actúa en una dirección, consume batería y registra rescates.
   * 0=Norte, 1=Sur, 2=Oeste, 3=Este.
   */
  act(action, map = null) {
    if (this.battery <= 0) return false;
    const moves = [
      { dx: 0, dz: -1 },
      { dx: 0, dz: 1 },
      { dx: -1, dz: 0 },
      { dx: 1, dz: 0 },
    ];
    if (!moves[action]) return false;
    const { dx, dz } = moves[action];
    const grid = map ? (Array.isArray(map) ? map : map.grid) : null;
    const nx = this.x + dx;
    const nz = this.z + dz;
    if (grid && (nz < 0 || nz >= grid.length || nx < 0 || nx >= grid[nz].length ||
        grid[nz][nx] === 1)) {
      this.battery = Math.max(0, this.battery - 1);
      this.steps += 1;
      return false;
    }
    this.x = nx;
    this.z = nz;
    this.battery = Math.max(0, this.battery - 1);
    this.steps += 1;
    if (map?.victims) {
      const victim = map.victims.find((item) => item.x === nx && item.z === nz && !item.rescued);
      if (victim) {
        victim.rescued = true;
        this.rescued += 1;
        return true;
      }
    }
    return false;
  }

  getPosition() {
    return { x: this.x, z: this.z };
  }
}

export default DroneAgent;
