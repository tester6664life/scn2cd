# Architecture

`scn2cd` turns a 600 dpi flatbed scan of a laser-cut plywood template into a millimetre-accurate
AutoCAD R12 DXF plus an overlay PNG.

- `scan2dxf.py` — engine: stage B (geometry → DXF), CLI, stage A re-exports.
- `s2d/stage_a.py` — stage A: calibration, line mask, skeleton, gap bridging, faces (`A.pkl`).
- `scan2dxf_fix.py` — headless editor (`Fixer`) reading DXF + `.s2d`; `scan2dxf_app.py` — tkinter window.

```
scan2dxf_app.process_one ─► scan2dxf.convert ─► run()/silhouette_A() (stage A → A.pkl) ─► main()
                                          └─ stage B → NAME.dxf/.s2d/_report.txt/_overlay.png
scan2dxf_app.open_editor ─► scan2dxf_fix.Fixer(dxf, s2d) ─► save(dxf)
```

## Stage A (`s2d/stage_a.py`: `run`, `silhouette_A`)

`find_crosses` finds the two 100 mm crosses in the top 600 px; `SC = |b-a| / ruler_mm` px/mm. `sheet_box`
guesses the sheet from wood-grey pixels; `line_mask` thresholds a local-background minus image and closes
axis-parallel tab gaps (recorded in `FILL`); `skeletonize`, spur removal and gap bridging give `bridged`,
and faces are the complement's components. `A.pkl` holds the scale, crosses, skeleton, labels and faces.
`run` and `silhouette_A` take an optional `say` callback (default `print`) and `line_mask` an optional
`fills` list, so `convert()` can route diagnostics through `say()` while the report stays stage-B only.

## Stage B: `main()`

### Frame and offset
`main` reloads the scan, rebuilds one pixel contour `pxc[id]` per face (adding `Y0` back), and measures
weighted-median angles of long horizontal/vertical edges, forming the shear matrix
`M = [[cos rh, -sin rv], [sin rh, cos rv]]`. `to_mm(P) = [(P - X0) @ Minv.T / SC] * [SX, -SY]`: mm start at
cross `a`, +x right, +y up (image y negated), de-sheared; `to_px` is the inverse. `OFF = 0.5/SC - KERF` is
the outward line shift, replaced by the measured `inner_edge_offset` in lines mode.

### Edges
`approxPolyDP(EPS=0.30 mm)` gives ordered vertices; each span is fitted by `fit_edge`: TLS after trimming
25 % of both ends, p95 residual, axis snapping within 3.5° (7° below 3 mm), accepted when
`(axis and dev < 0.45 mm) or dev < 0.17 mm`, else marked curve `C`. Repairs: right-angle snapping of stair
steps; merging collinear pieces; returning near-straight pieces to curves; grouping ≥3 short pieces into a
curve; `unstair` (faithful 4–20° runs <1 mm from one chord); `tooth_split`; `axis_rescue` (short pieces
between axis edges forced onto the axis unless cleanly slanted, kept in `KEPT_T`); circular notches (Kåsa,
R 0.8–3.2 mm, ≥100°); re-fitting curve chains; stop ledges (0.2–1.0 mm) as square steps. Curves are splined
(`s = n·0.05²`), resampled at 0.5 mm and shifted by `OFF` along normals.

### Regularisation, nodes, polygon
Axis edges are clustered per face within `CLTOL=0.25 mm` and solved by weighted least squares; opposite
walls 3.3–4.4 mm apart are slots, the most common width (±0.1 mm) becomes `WSLOT`, and slot pairs get
weight 100 so equal widths become exact. Collinear items merge; short pieces between edges meeting at
65–115° collapse to sharp corners. Nodes are intersections (`inter`) or projections/extended curve tangents
(`proj`, `ext_s`/`ext_e`), with curves pulled to nodes by `exp(-s/1.5)` blending. The contour is simplified
at `SIMP=0.15 mm` (env-tunable) while keeping raw pieces; `TOOTH` and `FID` are off by default (`0`, `99`).
Mirror symmetry: search ±5 mm (0.05 mm steps); accept only near-perfect matches (≥85 %, score <0.4, p95 <1.0 mm, few far points).

### Holes and tabs
Holes are smooth, texture-free regions (high-pass RMS <1.4, opened 11×11) inside a face, ≥6 mm² and
≤1200 px per side. Each side comes from a brightness profile including the shadow band (`BAND_F=0.7` of
its half-depth); the result is an **axis-aligned rectangle** in mm. Tabs are contour stretches where the
dilated darkness map is <35: 0.35–2.6 mm → `TABS`, longer → `longgaps`; bridged `A['gaps']` in that range
attach to the nearest face (≤1.0 mm). At most four tabs per part, ≥12 mm apart, preferring 1.2 mm;
silhouette mode zeroes both lists.

### DXF, verification, artefacts
`dxf()` writes ASCII R12 (`$ACADVER=AC1009`, `$INSUNITS=4`), layers `CUT` 7, `HOLES` 3, `TABS` 1, `REF` 5,
entities as `POLYLINE`/`VERTEX`/`SEQEND`; points snap to 0.05 mm, duplicates <0.04 mm are dropped. Order:
CUT (closed, faces >100 mm²), HOLES (closed), TABS (open, two points), REF crosses (±2.5 mm). Each face is
compared with the `bridged` skeleton, then `B.pkl`, `NAME.s2d`, `NAME_report.txt` and the overlay (red CUT,
blue holes, green tabs, magenta longgaps) are written.

## `inner_edge_offset()` (536–567)

The skeleton is the burnt line's centre; the part outline is its inner edge. For every face and every
`approxPolyDP(4 px)` stretch ≥12 mm, an outward normal is chosen with `pointPolygonTest`, 40 samples are
snapped onto the real contour, and a brightness profile is sampled ±1.4 mm in 0.05 mm steps and averaged.
`plate` = median at offsets < −0.8 mm (part side), `lo` = profile minimum; contrast <40 grey levels is
discarded. The level is the half-max `(plate+lo)/2`; the first downward crossing is interpolated. The median
is returned if ≥4 measurements exist and |x| ≤ 0.45 mm, else `None`. Positive means away from the part, so a
typical inner edge is ≈ −0.5 mm and shifts the outline inward. `X0` and `M` are unused.

## The `.s2d` archive (1634–1638)

`np.savez_compressed(NAME.s2d, ...)` — a zip of `.npy` arrays:

| key | content |
| --- | --- |
| `SC` | px per mm (scalar) |
| `M`, `X0` | 2×2 shear matrix; cross `a` in full-image px |
| `OFF` | outline shift, mm (kerf included) |
| `SX`, `SY` | extra axis scales, mm multipliers |
| `bg`, `ids` | grayscale scan at 0.5×; int array of stage-A face ids |
| `c<id>` | float32 (N,2) measured pixel contour in DXF mm |

Contours use the DXF mm frame. `Fixer.to_bg` maps back with `0.5 * (([x/SX, -y/SY] * SC) @ M.T + X0)` to
half-resolution pixels. `convert()` calls `main(scan, work, name, kerf)`, so `SX = SY = 1.0` in every CLI/GUI
file; only a direct `main(..., SX=..., SY=...)` differs. `Fixer.scale()` edits `SX`/`SY`/`OFF` in memory only.

## `silhouette_A()` (in `s2d/stage_a.py`) and `convert()`

Silhouette mode is for parts pushed out of the template: no burnt line, the part is the object.
`find_crosses_any` finds two cross-like blobs anywhere (expected 2362 px, i.e. 100 mm at 600 dpi). A scan is
"coloured" when HSV saturation p99 > 60; the mask is `blur(saturation) > 45`. A grey scan uses local texture:
`blur(local std) > 2.5`. Parts <400 mm² or touching the border are dropped. Contours are smoothed, sampled
along normals (±14 px coloured, ±50 px grey), the strongest negative gradient is the edge, median filtered,
and filled into `lab`; `bridged` is the mask boundary and `A.pkl` gets `mode='silhouette'`; lines mode instead
takes faces from the burnt-line skeleton.

`convert()` resets `rep` at entry, clears it again after stage A so stage-A diagnostics never reach the
report, and sets `LAST_MODE` after stage A, before `main()`. `MIN_PART_MM2 = 600.0`
is read but never mutated or reset, so external changes persist. In `auto` mode line mode is rejected when
its largest stage-A face is <600 mm², then silhouette is tried; if silhouette fails but line mode worked,
the line result is kept.

## Report contract with the GUI

`say()` prints and appends to `rep`; only stage-B lines reach `NAME_report.txt`, which
`scan2dxf_app.analyse_report()` parses with three regexes:

1. `face (\d+): perimeter ([\d.]+) mm, deviation from scan line: median ([\d.]+), 95% ([\d.]+), max ([\d.]+) mm`
2. `DXF written: (\d+) closed CUT contours, (\d+) holes`
3. `longer unlit stretches[^:]*: (\d+)`

Stage-A failures surface as `SystemExit`: `cannot read image: …` (`load`) and `cross marks not found: N candidates`
(`find_crosses`, `find_crosses_any`); `explain_error()` maps them to Russian hints; `traffic_light()` uses p95/max and gaps.

## Bugs, edge cases, hardcoded assumptions

- `convert()` writes `T_LO`/`T_HI` into `os.environ` and never clears them; `line_mask` prefers the env over
  auto-thresholds, so one manual run changes every later `auto` run in the same process.
- `inner_edge_offset` ignores `X0`/`M`, needs ≥4 long stretches, and rejects |x| > 0.45 mm: a line wider than
  ~0.9 mm silently falls back to the 0.5 px skeleton bias. It measures the raw image, while stage A used the
  brightness-normalised one from `load()`; `main()` also uses the raw image for holes and tabs.
- `OFF = 0.5/SC - KERF` uses 0.5 px as a skeleton bias and is positive (outward), whereas a measured inner edge
  is inward; kerf shifts only CUT geometry, never HOLES or TABS. Holes are always axis-aligned rectangles, so
  round or rotated holes become boxes, capped at 1200 px (≈51 mm at 600 dpi) and needing 6 mm².
- Stage A keeps faces ≥20 mm² and the `.s2d` stores all, but the DXF gets only faces >100 mm², so the editor
  can hold contours with no matching CUT polyline (`Fixer._match` binds CUT only).
- Dead code: `while False …` at 1204 disables the laser-jog merge; `HOLE_Q` is unused; `if False` at 667 and
  1435; `xline_clean`'s small-jog repair needs `XSMALL`.
- `say('face …')` uses `%.2f`; a NaN/inf deviation becomes `nan`/`inf`, which the GUI regex rejects. With no
  matching faces the GUI's p95 defaults to 0, so a broken run can look green.
- 600 dpi constants are everywhere: crosses 80–200 px in the top 600 px, `refine_cross` ±110 px, `load()` top
  550 px, `find_crosses_any` 2362 px, wood grey 190–243, threshold inset 40 px, mask margin 25 px, 1.8 mm gap
  close, 1.1 mm thin fill, 7 mm bridging, 1200 px hole cap, 19 px tab dilation; `prep_scan` compensates.
- `find_crosses_any` needs both crosses at nearly the same height (|Δy| < 60 px) and 1500–3600 px apart, so
  some rotated silhouette scans still fail. `convert()` copies DXF/overlay/report only after `main()` returns,
  so an overlay exception discards an otherwise valid DXF; `A.pkl` is read with `pickle.load(open(...))`.
