# AERO-RESCUE AI // Equipo 05

Plataforma web de simulación 3D para búsqueda y rescate de víctimas en entornos urbanos post-sismo. El proyecto funciona 100% en el navegador y compara navegación reactiva, búsqueda clásica y modelos de aprendizaje por imitación.

## Problema

Tras un sismo, los escombros pueden impedir rutas conocidas y cada movimiento consume energía limitada del dron. El sistema debe priorizar víctimas alcanzables y seleccionar acciones de manera reproducible con la menor batería y menor cómputo posible.

## Arquitectura

```text
Percepción -> K-Means -> Aprendizaje por Imitación -> Actuación 3D
```

- Percepción: estado local del dron y objetivo seleccionado.
- K-Means: agrupación geográfica de víctimas y priorización.
- Imitación: KNN, Árbol de Decisión CART y MLP.
- Actuación: movimiento suave sobre Three.js y controles de la simulación.

## Modo Base

El modo reactivo avanza hacia el objetivo en línea recta. Cuando encuentra un obstáculo elige aleatoriamente una celda libre adyacente y continúa hacia la víctima.

## Técnicas Bloque 1

| Técnica | Estrategia |
|---|---|
| BFS | Exploración por anchura y ruta completa mínima en nodos. |
| A* | Ruta heurística Manhattan con costo de movimiento/batería. |

## Técnicas Bloque 2

| Técnica | Estrategia |
|---|---|
| KNN | Clasifica acciones por vecinos cercanos normalizados. |
| Árbol de Decisión | CART con índice Gini y profundidad configurable. |
| MLP | Red densa de dos capas ocultas ReLU y salida Softmax. |
| K-Means + A* | Prioriza clústeres densos/cercanos y conserva A* para la ruta. |

## Métricas y benchmark

El benchmark ejecuta 30 semillas controladas y reporta víctimas rescatadas, batería, nodos/pasos y tiempo. **Accuracy** y **F1-Score Macro** evalúan las cuatro acciones con énfasis en el desbalance entre giros y movimientos rectos. El coeficiente **Silhouette** mide cohesión y separación de los clústeres.

| Experiencia | Resultado |
|---|---|
| Base Reactivo | Línea base ciega. |
| BFS / A* | Comparación clásica de búsqueda. |
| KNN / Árbol / MLP | Imitación del agente experto A*. |
| K-Means + A* | Priorización geográfica más ruta óptima. |

Los valores finales aparecen dinámicamente en la tabla unificada de la interfaz después de ejecutar las 30 corridas.

## Ejecución local

```bash
python3 -m http.server 4173
```

Abrir `http://localhost:4173`. Los módulos, Three.js, OrbitControls y TensorFlow.js se cargan como ES Modules o scripts CDN; se necesita conexión a Internet para las librerías externas y las fuentes.

## Prueba real del MLP

```bash
npx playwright install chromium
npm run test:browser
```

La prueba abre Chromium, espera el entrenamiento, selecciona MLP, inicia la simulación y verifica que la posición cambie, la batería disminuya y no existan errores de consola.

## Declaración de uso de IA generativa

Este proyecto utiliza asistencia de IA generativa para acelerar implementación, pruebas y documentación. Las decisiones técnicas, la revisión del código y la validación final deben ser comprobadas por el equipo antes de entregar el producto.

## Matriz de roles · Equipo 05

| Rol | Responsabilidades |
|---|---|
| Arquitectura | Diseño de módulos, contratos ES Module e integración 3D. |
| Inteligencia Artificial | Dataset, métricas, clasificadores y benchmark. |
| Visualización | Escena Three.js, HUD, resultados y experiencia responsive. |
| Validación | Pruebas, reproducibilidad, revisión de requisitos y entrega. |

Los nombres individuales pueden asignarse a estos roles durante la presentación oral según la participación real del equipo.
