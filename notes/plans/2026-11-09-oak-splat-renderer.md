# First OAK splat renderer — 2026-11-09

Frontend-only opt-in under Layers & metrics -> OAK appearance -> Surface splats
(experimental). Points remains default; OAK only isolates this layer from Livox.
No camera/backend changes or server restart. Deployed GUI.html, scene-view.js
(v26) and oak-splats.js (v1); pre-change robot backups in
artifacts/oak-splats-2026-11-09/pre-change/.

Implementation: screen-facing opaque circular point sprites with normal depth
test/write. Per-point world diameter from nearest noncoincident neighbor in a
4 cm spatial hash neighborhood: 1.35 * spacing, clamped 8–35 mm. Isolated samples
(nearest over 3 cm) remain 1 cm. Neutral RGB160 (publisher uncertainty marker)
remains 1 cm; genuine exact-gray samples are conservatively treated the same.
No RGB changes, temporal accumulation, triangulation, normals or Gaussian scene
training. Existing 6000-point cap and stale visibility remain. Diameters update
only for new clouds in splat mode; selecting points restores point-size control.

Spacing tests pass for neighboring/isolated/uncertain/coincident samples and
bounds, plus JS syntax and git diff checks. Live shared-browser test connected
to x3, selected OAK-only/splats, observed ~4449 splats and no shader/render errors.
One timing observation: 11.3 ms sizing for 4471 points on this browser. This is
not an FPS or long-duration performance qualification. Live screenshot inspected;
scene remains sparse from the wide chase view. User visual acceptance pending.

This prototype cannot guarantee boundary correctness: confidence masking and
small diameters constrain spread, but nearby points can belong to different
surfaces. It does not repair the existing RGB/depth edge-alignment failures or
fill unobserved space. Next iteration should follow user's same-scene comparison
before increasing point budget or patch sizes. No backend latency improvement
claimed from this rendering change.
