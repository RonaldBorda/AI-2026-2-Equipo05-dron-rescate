import * as THREE from "https://esm.sh/three@0.160.0";

/**
 * Modelo visual del dron de rescate con animaciones de vuelo y estado.
 * Recibe coordenadas de cuadrícula y las convierte a posiciones del mundo 3D.
 */
export class DroneMesh {
  constructor(options = {}) {
    this.group = new THREE.Group();
    this.group.name = "drone-rescue";
    this.cellSize = options.cellSize ?? 1;
    this.mapSize = options.mapSize ?? 20;
    this.flightHeight = options.flightHeight ?? 1.15;
    this.lerpFactor = options.lerpFactor ?? 0.12;
    this.targetPosition = new THREE.Vector3();
    this.targetRotation = 0;
    this.previousGridPosition = null;
    this.rotors = [];

    this.buildMesh();
    this.setGridPosition(options.position?.x ?? 0, options.position?.z ?? 0);
  }

  buildMesh() {
    const bodyMaterial = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      metalness: 0.75,
      roughness: 0.22,
    });
    const body = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.34, 0.42, 6, 12),
      bodyMaterial,
    );
    body.rotation.z = Math.PI / 2;
    body.castShadow = true;
    body.receiveShadow = true;
    this.group.add(body);

    const ledMaterial = new THREE.MeshStandardMaterial({
      color: 0x22c55e,
      emissive: 0x22c55e,
      emissiveIntensity: 2,
    });
    this.ledMaterial = ledMaterial;
    this.led = new THREE.Mesh(
      new THREE.SphereGeometry(0.09, 16, 16),
      ledMaterial,
    );
    this.led.position.set(0, 0.28, 0);
    this.group.add(this.led);

    const armMaterial = new THREE.MeshStandardMaterial({
      color: 0x334155,
      metalness: 0.6,
      roughness: 0.3,
    });
    for (const [dx, dz] of [[-0.58, -0.58], [0.58, -0.58],
      [-0.58, 0.58], [0.58, 0.58]]) {
      const arm = new THREE.Mesh(
        new THREE.CylinderGeometry(0.045, 0.045, 0.78, 10),
        armMaterial,
      );
      arm.rotation.z = Math.PI / 2;
      arm.rotation.y = Math.atan2(dz, dx);
      arm.position.set(dx * 0.62, 0.05, dz * 0.62);
      arm.castShadow = true;
      this.group.add(arm);

      const rotor = new THREE.Group();
      rotor.position.set(dx, 0.16, dz);
      const hub = new THREE.Mesh(
        new THREE.CylinderGeometry(0.07, 0.07, 0.08, 12),
        armMaterial,
      );
      rotor.add(hub);
      const bladeGeometry = new THREE.BoxGeometry(0.72, 0.018, 0.07);
      for (let bladeIndex = 0; bladeIndex < 2; bladeIndex += 1) {
        const blade = new THREE.Mesh(bladeGeometry, armMaterial);
        blade.rotation.y = bladeIndex * Math.PI / 2;
        rotor.add(blade);
      }
      this.rotors.push(rotor);
      this.group.add(rotor);
    }

    const haloMaterial = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.38,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.scanHalo = new THREE.Mesh(
      new THREE.RingGeometry(0.55, 1.15, 48),
      haloMaterial,
    );
    this.scanHalo.rotation.x = -Math.PI / 2;
    this.scanHalo.position.y = -this.flightHeight + 0.025;
    this.group.add(this.scanHalo);
  }

  /** Convierte una coordenada de cuadrícula a coordenadas mundo centradas. */
  gridToWorld(x, z) {
    const offset = (this.mapSize - 1) * this.cellSize / 2;
    return new THREE.Vector3(
      (x - offset / this.cellSize) * this.cellSize,
      this.flightHeight,
      (z - offset / this.cellSize) * this.cellSize,
    );
  }

  /** Fija el destino suave de desplazamiento del dron. */
  setGridPosition(x, z) {
    if (this.previousGridPosition) {
      const dx = x - this.previousGridPosition.x;
      const dz = z - this.previousGridPosition.z;
      if (dx !== 0 || dz !== 0) {
        this.setTargetRotation(Math.atan2(dx, dz));
      }
    }
    this.previousGridPosition = { x, z };
    this.targetPosition.copy(this.gridToWorld(x, z));
    if (!this.group.position.lengthSq()) {
      this.group.position.copy(this.targetPosition);
    }
  }

  /** Sincroniza la posición con un DroneAgent o un objeto {x,z,battery}. */
  sync(drone) {
    if (!drone) return;
    this.setGridPosition(drone.x, drone.z);
    this.setBattery(drone.battery ?? 100);
  }

  /** Interpola el movimiento y rota suavemente hacia el siguiente vector. */
  moveTo(x, z, smoothing = this.lerpFactor) {
    this.setGridPosition(x, z);
    this.lerpFactor = THREE.MathUtils.clamp(smoothing, 0.01, 1);
  }

  setTargetRotation(radians) {
    this.targetRotation = radians;
  }

  /** Cambia el LED según el nivel de batería: verde, ámbar o rojo. */
  setBattery(battery) {
    const level = THREE.MathUtils.clamp(Number(battery) || 0, 0, 100);
    let color;
    if (level > 60) color = 0x22c55e;
    else if (level > 25) color = 0xf59e0b;
    else color = 0xef4444;
    this.ledMaterial.color.setHex(color);
    this.ledMaterial.emissive.setHex(color);
  }

  /** Actualiza interpolación, rotores y pulso del halo de escaneo. */
  update(deltaSeconds = 0) {
    this.group.position.lerp(this.targetPosition, this.lerpFactor);
    let angleDifference = this.targetRotation - this.group.rotation.y;
    angleDifference = Math.atan2(Math.sin(angleDifference), Math.cos(angleDifference));
    this.group.rotation.y += angleDifference * this.lerpFactor;

    for (let index = 0; index < this.rotors.length; index += 1) {
      this.rotors[index].rotation.y +=
        (index % 2 === 0 ? 1 : -1) * deltaSeconds * 28;
    }
    const pulse = 1 + Math.sin(performance.now() * 0.004) * 0.12;
    this.scanHalo.scale.set(pulse, pulse, pulse);
  }

  getObject3D() {
    return this.group;
  }
}

export default DroneMesh;
