# Diagram Workspace (`visualization/diagram/`)

Unified client-side interactive workspace rendering synchronized **2D SVG architecture diagrams**, **Three.js WebGL2 3D Tensor Atlas** scenes, and the **Watch Live Explanation** launch card.

- `DiagramView.tsx`: Orchestrates HF fetching (`shared/api/api.ts`, `graph/tensors.ts`), 2D/3D switching, Presets `1..3`, VLM stage filters (`All | Vision | Projector | Text`), Vision/Text layer pickers, full-tree search, Focus Mode, Compare modal, and high-DPI SVG/PNG export.
- `Scene3DCanvas.tsx` & `scene3dModels.ts` & `scene3dNarration.ts`: WebGL2 `GLSL3` renderer powered by the modular plugin system in `atlas/`, Orbit/Right-or-Shift Pan/Zoom controls, and the `stepTourClock` playback state machine.
- `atlas/`: Modular 3D layout & animation plugin registries (`plugins.ts`, `builtins.ts`, `animators.ts`, `topologies.ts`).

See [docs/DIAGRAMS_2D.md](../../../../docs/DIAGRAMS_2D.md) and [docs/DIAGRAMS_3D_AND_TOUR.md](../../../../docs/DIAGRAMS_3D_AND_TOUR.md) for architecture details and extension guidelines.
