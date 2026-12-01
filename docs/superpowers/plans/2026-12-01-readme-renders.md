# README and product renders Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Five rendered pictures of the rocket and a new README built around them.

**Architecture:** `freecadcmd` exports every assembly link (copies of the repo files) as one STL each plus a JSON
manifest; headless Blender builds the studio scene from the manifest and renders. Generated files stay out of git.

**Tech Stack:** FreeCAD 1.1.3 (AppImage), Blender 5.3 flatpak (Cycles, CPU), Python.

**Spec:** `docs/superpowers/specs/2026-12-01-readme-renders-design.md`

## Global Constraints
- No `.FCStd` is modified or saved; export runs on copies in the scratchpad with the repo's relative layout.
- Scripts in `scripts/renders/`; meshes, manifest and `.blend` in `renders/build/` (gitignored).
- Pictures: PNG in `docs/images/`, ≈ 2000 px on the long side, ideally < 1.5 MB.
- Studio look: soft light-grey backdrop; airframe matte black, fins green, logo bronze.
- No overclaiming; no motor design details; Iskander not mentioned.

## Review Focus
- A part that fails to load headless (Rocket WB objects, partial documents) must stop the export, not vanish.
- Sub-assembly placement must be applied: e-bay and parachute-bay parts sit inside the airframe.
- Render-only screws must sit in real CAD holes, not at guessed positions.
- Logo inserts must sit in their slots, not float or sink into the shell.
- A part change followed by a re-run must not leave stale meshes behind.

---

### Task 1: Export

**Files:** Create `scripts/renders/export_meshes.py`, `scripts/renders/check_export.py`; modify `.gitignore`.

**Interfaces:** Produces `renders/build/manifest.json`:
`{"parts": [{"name", "file", "group", "bbox": [xmin,ymin,zmin,xmax,ymax,zmax]}], "screws": [{"pos": [x,y,z], "dir": [x,y,z]}]}`
(mm, assembly frame: nose tip at origin, axis −Z; `group` ∈ `airframe`, `ebay`, `parachute_bay`; `dir` points
outward; `pos` on the outer surface).

- [ ] **Step 1:** `check_export.py` (python3) asserts: 84 parts, unique names, every STL non-empty; overall length
  850–880; every `ebay` / `parachute_bay` part within radius 30.5; screws > 0, a multiple of 8, radius 28–30.5.
- [ ] **Step 2:** Run it; expect failure (no manifest).
- [ ] **Step 3:** `export_meshes.py`: walk the assembly as `scripts/assembly_cg.py:components`; empty the build
  directory first; raise on a null shape. Screws from radial Ø2.2 cylindrical faces of the outer parts.
- [ ] **Step 4:** Run on copies, then the check; expect pass. Commit.

### Task 2: Studio scene and hero render

**Files:** Create `scripts/renders/studio.py` (import, materials, backdrop, lights, camera, render),
`scripts/renders/props.py` (screws, logo inserts), `scripts/renders/render_hero.py`; output `docs/images/hero.png`.

**Interfaces:** Consumes the manifest. Produces `studio.load(manifest) -> dict[name, bpy object]`,
`studio.stage()`, `studio.camera(target_objects, azimuth_deg, elevation_deg, lens_mm)`,
`studio.render(path, width, height, samples)`.

- [ ] **Step 1:** Studio and materials; low-sample preview; look at it.
- [ ] **Step 2:** Screws and logo inserts; close-up preview to confirm both sit in the CAD features.
- [ ] **Step 3:** Final hero render; check size.
- [ ] **Step 4:** **Gate:** Lorenzo approves the look. Commit after approval.

### Task 3: The other four renders (after the gate)

**Files:** Create `scripts/renders/render_exploded.py`, `render_rods.py`, `render_recovery.py`, `render_ebay.py`;
extend `props.py` (parachute, cord, motor casing); outputs `docs/images/{exploded,carbon_rods,recovery,ebay}.png`.

- [ ] Preview each, then final render.
- [ ] **Gate:** Lorenzo checks they are mechanically right. Commit.

### Task 4: README

**Files:** Modify `README.md`, `PLAN.md` (session log); web copies (resized, metadata stripped) of the photos
`docs/images/pollux.JPG` and `lyskamm.jpg`; the originals stay uncommitted.

- [ ] Write the ten sections of the spec's table, with its "Facts that must hold" checked against the sources.
- [ ] Check every link and image path exists (script over `README.md`); strip EXIF from the photo if present.
- [ ] **Gate:** Lorenzo reads it. Commit.
