# Lyskamm

**A 3D-printed rocket held together by screws, not glue.**

![Render of the Lyskamm rocket: matte black airframe, green fins, bronze logo](docs/images/hero.png)

Single stage, Ø60 mm, about 87 cm tall, parachute recovery. **Status: not flown yet.** A first version is printed;
the recovery system and the electronics bay have been redesigned and are waiting to be built and tested.

## Why

<img src="docs/images/pollux.png" alt="Pollux, my first rocket" height="420" align="right">

I built and flew two rockets in high school, more than ten years ago: fiberglass, wood, and my own experimental
motors, never a commercial one. I loved it. Then I stopped. I still have the first one I flew, **Pollux**, built in
the style of [Richard Nakka's](https://www.nakka-rocketry.net/) rockets.

A long time later, at a very different point in my life, I wanted to try again, but I don't much enjoy repeating
myself. A 3D printer had always fascinated me, and I bought one mainly to make a rocket.

So this project is a way to learn: 3D design and printing first, and also how far generative AI and agent harnesses
can go on something physical, not only on code.

<br clear="right">

<p align="center">
  <img src="docs/images/pollux_disassembled.png" alt="Pollux taken apart: nose cone, body tube, fin section and recovery straps" width="640">
</p>

## The idea

For performance, a printed rocket makes little sense. Filament is no match for fiberglass, neither in strength nor
in weight.

What printing does give is precision. Parts fit well enough to build a rocket out of screws and nuts: sections slide
into each other and are locked by small radial screws into metal inserts melted into the plastic. Anything can be
taken apart, replaced or redesigned on its own, and new electronics experiments (active stability control, one day)
don't mean building a new rocket.

![Render of the exploded view: every section pulled apart along the axis, screws floating beside them](docs/images/exploded.png)

*Render: the rocket pulled apart. No structural joint is glued (a little epoxy is used only to seal electrical
parts).*

<p align="center">
  <img src="docs/images/printed_rocket.jpg" alt="Photo of the first printed version of Lyskamm on a stand" width="320"><br>
  <em>Photo: the first printed version.</em>
</p>

## Under stress

Screwed plastic joints are short, and the screws sit close to the edge of the part, where a stiff printed material
can crack. Four thin carbon tubes run through the lower half of the airframe to make it stiffer in bending and to
spread the stress instead of concentrating it at the joints.

![Render of the lower airframe turned see-through, with the four carbon rods highlighted](docs/images/carbon_rods.png)

*Render: the carbon rods, highlighted in amber (the real ones are black).*

I didn't want to guess whether it holds, so there is a
[structural analysis report](docs/projects/S_structural/report/structural_pass1.pdf) with hand calculations and
finite-element checks. It is deliberately harsher than the first flight: it assumes a much stronger motor that I
may build later (projected 154 Ns), and multiplies the loads by 1.5.

- **In flight, with that motor:** joints, walls, rods, the plate that takes the thrust and the fin roots hold.
- **Not good enough:** fin flutter, the vibration that can tear a fin off at speed. The upper fins would reach it
  at about 157 m/s against a predicted top speed of 132 m/s, short of the usual 1.5 margin. With the small motor of
  the first flight it is fine.
- **A requirement for recovery:** the parachute has to open slowly enough, or the weakest joint gives way before
  the cord does.
- **Still open:** these are calculations. The physical tests have not been done, and printed-material strength is
  one of the least certain inputs.

The report was written before the new electronics bay and parachute anchor, so a second pass is planned.

## Recovery

![Render of the parachute bay cut open: charges inside an orange piston, cords and a packed orange parachute](docs/images/recovery.png)

*Render of the parachute bay cut open, nose to the right. Parachute, cords and charges are drawn for illustration.*

At the highest point of the flight, the altimeter fires a small black-powder charge at the bottom of the bay. A
piston pushes the parachute (1 m, with a spill hole) out and the rocket separates in two, still tied together by a
cord. A second charge, fired shortly after, is the backup.

The electrical signal has to cross the joint that separates. Instead of loose wires, it runs along brass rods fixed
in printed grooves, through pins and sockets that connect when the two halves slide together and let go when they
part.

This system is designed, but not yet fully printed or tested. Ground ejection tests come before any flight.

## The brain

<img src="docs/images/ebay.png" alt="Render of the electronics bay with its side shells removed" width="100%">

*Render of the electronics bay with its shells removed (electronics simplified).*

A commercial altimeter ([EasyMini](https://altusmetrum.org/EasyMini/)) detects apogee, fires the charges and logs
the flight. It lies on a printed disc, held with the other parts on two threaded rods by aluminium spacers, and is
armed from outside with a switch once the rocket is on the pad. Taking the shells off gives access to everything,
and there is room left to experiment: a camera first, maybe a homemade altimeter later.

## Built with AI

I work on Lyskamm together with Claude (through Claude Code, connected to FreeCAD). It has helped me tidy up and
parametrize the CAD, build the assemblies, run flight simulations, write the structural analysis, design the
recovery and electronics (I know little electronics) and render the pictures on this page.

The rule is that the design stays mine: every CAD change is proposed first, applied only after I approve it, and
checked by me before moving on. Printing, measuring and testing are mine to do.

Checking matters. The first version of the structural report said the fins were safe with the big motor. Reviewing it
together turned up errors in the flutter calculation: the corrected flutter speed is about half.

## The name

I had dreamed for years of the Lyskamm ridge, on Monte Rosa, and I traversed it around the time this project
started. It became the name of the rocket.

Pollux is also a Monte Rosa peak, right next to Lyskamm. That is pure coincidence: when I named my first rocket I
knew nothing about mountaineering or Monte Rosa.

## Roadmap

The goal is a first flight on a small commercial motor (TSP F35, a predicted apogee of about 200 m). There is no
deadline.

| Step | State |
|---|---|
| Flight loads and structural analysis | first pass done, physical tests pending |
| Recovery and electronics bay | designed; buying, printing and testing next |
| Launch system (guides and pad) | not started |
| Motor adapter | not started |
| Weighing, balance, final simulations | not started |
| Ground ejection test, checklist, **first flight** | not started |

Details are in [PLAN.md](PLAN.md). A motor of my own may come after that.

## For builders

| | |
|---|---|
| Layout | single stage, Ø60 mm, ≈ 87 cm, 4 upper + 4 lower fins |
| Motors | TSP F35 (Ø29, with adapter) first; the Ø35 motor tube is sized for a later one |
| Joints | 8 radial M2 screws per joint, heat-set inserts, sliding fits |
| Stiffening | 4 carbon tubes Ø5/3 through the aft airframe |
| Recovery | Ø1 m parachute, deployed at apogee by the altimeter, backup charge |
| Electronics | EasyMini altimeter, 1S LiPo |
| Printing | Bambu Lab P1S; ASA-CF (airframe; Fiberon ASA-CF08 from December 2026, Bambu ASA-CF before), PETG-CF (fins) |

```
lyskamm/
├── parameters.FCStd            master parameters (spreadsheet Params), shared by the parts
├── lyskamm.ork                 OpenRocket model
├── assemblies/
│   ├── lyskamm_asm.FCStd           full rocket
│   ├── ebay_asm.FCStd              electronics bay (sub-assembly)
│   ├── parachute_bay_asm.FCStd     parachute bay (sub-assembly)
│   └── lyskamm.FCStd               old assembly (legacy)
├── components/                 one folder per part: FreeCAD source, STEP, .3mf print file
├── docs/                       analysis, project designs, inventory, pictures
├── scripts/                    checks, structural analysis, simulations, renders
└── launch_pad/                 early concept
```

- **FreeCAD 1.1.3** with the Rocket and built-in Assembly workbenches.
- **OpenRocket 24.12** for stability and flight performance (`scripts/openrocket/Sim.java` runs it headless).
- **Bambu Studio** for slicing; the settings travel in the `.3mf` files.
- **Blender** for the renders: `scripts/renders/` exports the assemblies and rebuilds every picture.

Design rules and conventions are in [CLAUDE.md](CLAUDE.md).

## License

This project is released for educational and research purposes.
A specific license will be defined in future updates.
