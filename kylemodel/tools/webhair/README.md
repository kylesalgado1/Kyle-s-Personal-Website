# webhair: the strand hair groom for the website (kylemodel/web/strands/)

The website's strand hair (kylemodel/web/strand_hair.js, drawn at the sides and back by the hybrid cut in
hair_strands.js) is the turntable's Cycles groom, regrown on the website's head and exported as compact binary data.
These scripts rebuild it. They are the durable copy of turntable/build/webhair/src/ (that folder is scratch and is not
in git); the turntable originals (turntable/src/*) stay untouched.

## Files
- `build_webhair.py` - grows the groom: appends the shipped character from kylemodel/kylemodel.blend and runs
  `groom.build` with every constant unchanged. It writes a scratch .blend plus an .npz (strands, tone, stats).
- `export_web_strands.py` - exports 32,768 strands x 12 points to kylemodel/web/strands/ (see its docstring for the
  layout):
  - strands.json + strands.bin: positions, AO, neck share, tone and width;
  - strands_vol.bin: the hair-volume texture used for the coverage march.

  The strands are ordered so that every prefix is spatially even. The phone path draws the first 12,288 (PHONE_PREFIX).
- `groom.py` - same as turntable/src/groom.py.
- `tt.py` - turntable/src/tt.py. The only change: `ROOT` points to turntable/ from this folder.
- `hair_gate.py` - the Cycles coverage gate (photo camera, hair matte vs reference/masks/hair.png). This copy hides the
  web hair (KM_Hair / KM_HairCap / KM_HairShell) in the render and adds IoU.
- `measure_existing.py`, `diff_grooms.py` - the stage-A measurements behind the decision below.

## Inputs (read only)
kylemodel/kylemodel.blend (the character, KM_Head unrefined), kylemodel/src/common.py + hair.py (imported),
turntable/scenes/kyle-turntable.blend (measure / gate only), kylemodel/reference/masks/*.png (gate only, private).

## Commands (from the site root, one Blender at a time, foreground)
```
B=/Volumes/Blender/Blender.app/Contents/MacOS/Blender
$B -b --factory-startup --python-exit-code 1 --python kylemodel/tools/webhair/build_webhair.py
   # -> turntable/build/webhair/blend/webhair-groom.blend + .npz (~25 s)
$B -b turntable/build/webhair/blend/webhair-groom.blend --python-exit-code 1 \
   --python kylemodel/tools/webhair/export_web_strands.py -- --out kylemodel/web/strands
   # -> strands.json, strands.bin (3.2 MB), strands_vol.bin (0.6 MB) (~40 s)
```
Options:
- build: `--out`, `--roots`.
- export: `--n` (strands), `--np` (points per strand), `--gate` (the CPU-splat check folder).

Reproducibility check (2026-12-04): build + export from this folder, into scratch, gave strands.bin and strands_vol.bin
byte-identical to the shipped kylemodel/web/strands/. strands.json is identical except `made` / `source`.

## Decision: regrow on the UNREFINED head
The turntable groom was grown on the refined head (turntable/src/refine.py). The website ships the unrefined KM_Head,
whose temples and forehead stand up to 21.7 mm further out. On that head the shipped groom has:
- 9,714 points inside the skin;
- 6,509 roots buried at the hairline and temples.

Regrowing with the same groom code on the unrefined head gives:
- 9 points inside the skin (dropped in the export), 0 roots inside;
- Cycles gate IoU 0.871 (shipped groom 0.883), with fewer misses.

Full log: turntable/build/webhair/STATUS.md.

## After a re-export
Check that:
- `?capture` is unchanged (the modules are not loaded there);
- the polish checks pass: kylemodel/build/verify/port/polish/checks.sh, restid.sh, determ.js.

hair_strands.js builds its lift field and the shell envelope at load time from the data and the GLB, so nothing else
needs regenerating.
