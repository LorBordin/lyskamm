# README and product renders: design

Date: 2026-12-01. Status: **approved by Lorenzo (2026-12-01)**. Branch: `d-deployment`.

## Intent
Turn the README into a page that curious people (not only rocketry or CAD experts) enjoy, with rendered pictures of
the rocket. Written now, while waiting for parts. It reaches `main` when the new recovery system is printed,
assembled and tested, and is shared on social media at a later stage. The same Blender scene will make videos in a
later session.

## The story (Lorenzo, 2026-12-01)
- Two rockets built and flown at high school, more than 10 years ago: fiberglass, wood, own experimental motors,
  never commercial ones. Lorenzo still has the first one they flew.
- Back after a long break, in a different moment of life, and not interested in repeating themselves.
- A 3D printer had always fascinated them; they bought it primarily to make a rocket.
- For performance a printed rocket makes little sense: filament is no match for fiberglass in strength or weight.
  What printing offers is precision: a rocket of screws and nuts instead of glue, each part easy to change. That
  also makes electronics experiments easy (e.g. active stability control, later).
- Goal: make something new while learning 3D design and printing, and GenAI + agent harnesses applied to a physical
  project rather than only to code.
- Name: Lorenzo had dreamed of the Lyskamm ridge (Monte Rosa) for years and traversed it around the time the
  project started.

- The first rocket Lorenzo kept is **Pollux**. That Pollux is also a Monte Rosa peak next to Lyskamm is pure
  coincidence (Lorenzo knew nothing of alpinism or Monte Rosa then): tell it as a coincidence, never as a plan.
- Pollux is built in the style of Richard Nakka's rockets (the well-known amateur experimental rocketry author).
- No picture of Lorenzo in the README (2026-12-03, replaces the 2026-12-01 choice to publish one): Pollux is shown
  by `docs/images/pollux.png` and `pollux_disassembled.png` (background removed).

## Non-goals and anti-goals
- Not here: videos, social media posts, a website, a licence choice.
- No CAD change: no `.FCStd` is modified or saved.
- No overclaiming: nothing that reads as flown, tested or proven when it is not.
- No motor design or propellant details. The own motor is one line, as a future goal.
- Iskander is not mentioned.

## README
English, first person, plain words, candid. The hook is that a printed rocket does not make much sense for
performance, and why it was built anyway. Sections:

| # | Section | Content | Picture |
|---|---|---|---|
| 1 | Title | one-line pitch (screws, not glue), status: not flown yet | hero |
| 2 | Why | high school rockets, the break, learning something new | photos of Pollux, assembled and taken apart |
| 3 | The idea | weaker and heavier than fiberglass, but precise: every part comes apart and can be swapped | exploded view, photo of the printed rocket (`printed_rocket.jpg`) |
| 4 | Under stress | carbon rods, what the analysis found, what is open, link to the report | see-through rods |
| 5 | Recovery | piston, black-powder charge, backup, parachute at apogee | recovery cutaway |
| 6 | The brain | altimeter, discs on rods, room for experiments | e-bay close-up |
| 7 | Built with AI | what the assistant did, what stayed with Lorenzo (approves and checks every CAD change) | — |
| 8 | The name | the Lyskamm ridge | — |
| 9 | Roadmap | stages in a few lines, toward the first F35 flight | — |
| 10 | For builders | specs, repo map (updated: three assemblies), tools, licence note as today | — |

Facts that must hold (check against the sources when writing):
- "No glue" is about **structural** joints; the conductor plugs and a wire pocket use a little epoxy.
- Structural pass 1 (`docs/projects/S_structural/report/structural_pass1.pdf`): analysis with hand calculations and
  FEM, design case the projected G154 with 1.5× on loads. Joints, walls, rods, bulkhead and fin roots hold in
  flight; fin flutter does **not** meet the 1.5 criterion for the G154 (fine for the F35); physical tests pending.
  The report predates the new e-bay and recovery anchor, so say so.
- Recovery and e-bay: designed, not yet printed complete or tested.
- Length, diameter, motors and materials as in `CLAUDE.md`. No total mass until the rocket is weighed.

## Pictures
Five renders: **hero** (whole rocket), **exploded view**, **carbon rods** (see-through shells), **recovery cutaway**
(piston, charge, parachute), **e-bay close-up**. PNG in `docs/images/`, wide format, about 2000 px on the long side,
compressed, each ideally under 1.5 MB.

Look (colours taken from Lorenzo's photo of the printed rocket, `docs/images/printed_rocket.jpg`, 2026-12-01):
- Studio look: soft light-grey backdrop and soft shadows, readable on GitHub light and dark.
- Airframe matte black (ASA-CF), fins green (PETG-CF), logo inserts bronze.
- Insides get colour so they read: carbon rods and key parts in amber/orange accents, aluminium, brass, green
  circuit board, orange parachute. Shells that hide things are cut open or turned glassy.

Render-only props, built in the scene and not in CAD: the radial M2 screws on the joints, parachute and cord, motor
(plain casing), and the logo inserts placed in their slots. Existing hardware stand-ins from the assemblies are
reused. Pictures that show unprinted parts are labelled as renders in their captions.

## Approaches
1. **Scripted pipeline (picked).** A FreeCAD script exports every assembly link with its global placement from
   copies; a Blender script builds materials, lights, cameras and renders headless. Reproducible after any part
   change, versioned, reusable for video. Cost: framing is tuned by editing and re-rendering.
2. Hand-built scene in the Blender window (or through an MCP connector): easier fine tuning, but redone by hand when
   parts change.
3. Render inside FreeCAD: one tool, but weaker look and no good path to video.

Claude picked 1, as Lorenzo left the "how" to Claude; no MCP connector is needed.

## Constraints
- FreeCAD 1.1.3 (AppImage, `freecadcmd` on copies in the scratchpad, keeping the relative layout so links resolve).
- Blender 5.3 flatpak (`flatpak run org.blender.Blender -b -P …`); no discrete GPU, Cycles runs on the CPU.
- Scripts in `scripts/renders/`; exported meshes and `.blend` files are generated, not committed.
- Strip EXIF data (GPS) from the photo before committing it.

## Order and checks
1. Export, then check part count and positions against the three assemblies.
2. One test hero render → Lorenzo approves the look.
3. The other four renders → Lorenzo checks that they are mechanically right.
4. README → Lorenzo reads it; check links, image paths and the facts above.
5. Add a session log entry in `PLAN.md`.

The photo can arrive at any point; until then section 2 has no picture (no broken link).

## Left to the builder
Camera angles, cutaway technique (boolean cut or transparency), explode spacing, mesh resolution, render samples,
exact wording.
