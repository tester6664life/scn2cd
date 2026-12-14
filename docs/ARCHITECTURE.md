# Architecture

`scn2cd` turns a 600 dpi flatbed scan of a laser-cut plywood template into a millimetre-accurate
AutoCAD R12 DXF plus an overlay PNG. The code is split so that every stage stays importable and
testable on headless Linux: no module below `scan2dxf_app.py` imports tkinter or needs a display.

## Module map

| module | lines | responsibility |
| --- | --- | --- |
| `scan2dxf.py` | 338 | pipeline orchestrator: `convert()`, `main()`, CLI; re-exports the public names |
| `s2d/geom.py` | 319 | pure geometry: TLS, weighted medians, arcs, jog/sliver/step cleanup |
| `s2d/dxf_io.py` | 111 | grayscale/Cyrillic-safe image I/O, R12 DXF writer, `.s2d`, overlay |
| `s2d/crosses_and_edge.py` | 157 | calibration crosses, sheet box, burnt-line `inner_edge_offset()` |
| `s2d/stage_a.py` | 842 | stage A: `run()`, `silhouette_A()`, mask, skeleton, gap bridging, faces (`A.pkl`) |
| `s2d/holes_tabs.py` | 161 | `extract_holes()`, `extract_tabs()`, `verify_faces()` |
| `s2d/edges.py` | 1146 | frame/shear measurement, `fit_edge`, `fit_face_pieces`, `make_curve` |
| `s2d/regularize.py` | 890 | axis clusters, nodes, contour assembly, symmetry, sliver cleanup |

```
scan2dxf_app.process_one ─► scan2dxf.convert ─► run()/silhouette_A() (stage A → A.pkl) ─► main()
                                          └─ stage B → NAME.dxf / .s2d / _report.txt / _overlay.png
scan2dxf_app.open_editor ─► scan2dxf_fix.Fixer(dxf, s2d) ─► save(dxf)
```

## Stage A (`s2d/stage_a.py`)

`find_crosses` locates the two 100 mm crosses in the top 600 px; `SC = |b-a| / ruler_mm` px/mm.
`sheet_box` guesses the sheet from wood-grey pixels; `line_mask` thresholds a local-background minus
image and closes axis-parallel tab gaps (recorded in `FILL`); skeletonisation, spur removal and gap
bridging produce `bridged`, and faces are the components of its complement. `A.pkl` holds the scale,
crosses, skeleton, labels and faces.

`run` and `silhouette_A` accept an optional `say` callback and an optional `fallback_dpi`. Silhouette
mode is for parts pushed out of the template: no burnt line, the part is the object. `find_crosses_any`
finds two cross-like blobs anywhere; a coloured scan is segmented by saturation, a grey one by local
texture. Parts <400 mm² or touching the border are dropped, contours are sampled along normals and the
strongest negative gradient is kept as the edge. Both functions raise `SystemExit` on fatal input errors.

## Stage B: `main()`

### Frame and offset

`main` reloads the scan, rebuilds one pixel contour `pxc[id]` per face (adding `Y0` back), and measures
weighted-median angles of long horizontal/vertical edges, forming the shear matrix
`M = [[cos rh, -sin rv], [sin rh, cos rv]]`. `to_mm(P) = [(P - X0) @ Minv.T / SC] * [SX, -SY]` puts mm
at cross `a`, +x right, +y up, de-sheared; `to_px` is the inverse. `OFF = 0.5/SC - KERF` is the initial
outward shift, replaced by the measured `inner_edge_offset` in lines mode.

### Edges and curves

`approxPolyDP(EPS=0.30 mm)` gives ordered vertices; each span is fitted by `fit_edge` (TLS after trimming
25 % of both ends, p95 residual, axis snapping within 3.5°/7° below 3 mm, accepted when
`(axis and dev < 0.45 mm) or dev < 0.17 mm`, else marked curve `C`). Repairs keep the thresholds of the
original engine: right-angle snapping, collinear merging, near-straight runs returned to curves,
`unstair`, `tooth_split`, `axis_rescue`, Kåsa notches (R 0.8–3.2 mm), stop/junction ledges.

`make_curve` smooths a curve run (`s = n·0.01²`), resamples at 0.5 mm and shifts it by `OFF`. It first
drops consecutive duplicate points (`dist <= 1e-6`) because `splprep` rejects them, and returns `None`
when fewer than four unique points remain; `regularize.build_nodes_and_contour` then keeps the straight
run (or its chord) instead of crashing. The offset direction is probed against the measured contour
`fc['C']`: three samples at 25/50/75 % of the curve, at 0.15 mm first and 0.35 mm if the vote is split.
This keeps thin horns (<0.8 mm) pointing outward where a single 0.4 mm probe would overshoot the far wall.
Without a polygon the legacy winding sign is used unchanged.

### Regularisation, nodes, polygon

Axis edges are clustered per face within `CLTOL=0.25 mm` and solved by weighted least squares. Opposite
walls 3.2–4.8 mm apart are slot candidates; the most common width (±0.1 mm) becomes `WSLOT` and matching
pairs get weight 100 so equal widths become exact. With `is_inside` supplied by `main` (mm → px
`pointPolygonTest >= 0`), a candidate pair is accepted only when the midpoint between its walls is
outside the body, so a narrow solid tenon or bridge is not forced to the slot width. Collinear items
merge; short pieces between edges meeting at 65–115° collapse to sharp corners. Nodes are intersections
(`inter`) or projections/extended curve tangents (`proj`, `ext_s`/`ext_e`), with curves blended into nodes
by `exp(-s/1.5)`. The contour is simplified at `SIMP=0.15 mm` (env-tunable) while raw pieces are kept;
`TOOTH` and `FID` default off. Mirror symmetry searches ±5 mm in 0.05 mm steps and accepts only
near-perfect matches (≥85 %, score <0.4, p95 <1.0 mm, few far points).

### Holes, tabs, DXF, artefacts

Holes are smooth, texture-free regions inside a face (high-pass RMS <1.4, opened 11×11), ≥6 mm² and
≤1200 px per side; each side comes from a brightness profile including the shadow band, and the result is
an **axis-aligned rectangle** in mm. Tabs are contour stretches where the dilated darkness map is <35:
0.35–2.6 mm → `TABS`, longer → `longgaps`. At most four tabs per part, ≥12 mm apart, preferring 1.2 mm;
silhouette mode zeroes both lists.

`dxf()` writes ASCII R12 (`$ACADVER=AC1009`, `$INSUNITS=4`) with layers `CUT` 7, `HOLES` 3, `TABS` 1,
`REF` 5 as `POLYLINE`/`VERTEX`/`SEQEND`; points snap to 0.05 mm and duplicates <0.04 mm are dropped.
Order: CUT (closed faces >100 mm²), HOLES (closed), TABS (open, two points), REF crosses (±2.5 mm).
`main` then writes `B.pkl`, `NAME.s2d`, `NAME_report.txt` and the overlay (red CUT, blue holes, green
tabs, magenta longgaps).

## `convert()` orchestration

`convert()` validates `sx`, `sy` and `fallback_dpi`, resets `rep`, and routes stage-A diagnostics through
`say()` so the report stays stage-B only. `T_LO`/`T_HI` are written to the environment only for the run
and restored in `finally`.

In `auto` mode line mode runs first. Its result is trusted when the largest stage-A face is ≥
`MIN_PART_MM2 = 600 mm²`; otherwise the `A.pkl` is copied to `A_lines.pkl` and silhouette mode is tried.
If silhouette succeeds but produces no faces, or a largest face smaller than the line result, the line
`A.pkl` is restored and `LAST_MODE` stays `'lines'`. If silhouette raises `SystemExit` the line result is
restored as well; the error is re-raised only when line mode failed too.

`main()` exceptions are swallowed only when a **non-empty** `NAME.dxf` already exists, so a 0-byte file
can never hide a conversion error. The DXF, overlay, report and `.s2d` are then copied to `outdir`.

## The `.s2d` archive

`np.savez_compressed(NAME.s2d, ...)` is a zip of `.npy` arrays: `SC` (px/mm), `M`/`X0` (shear and cross
`a`), `OFF`, `SX`/`SY`, `bg` (scan at 0.5×), `ids` (stage-A face ids) and `c<id>` (float32 measured
contour in DXF mm). Contours use the DXF mm frame; `Fixer.to_bg` maps back to half-resolution pixels.

## Editor and calibration (`scan2dxf_fix.py`, `scan2dxf_app.py`)

`Fixer` is the headless editor core: it reads the DXF and `.s2d`, renders scan plus red contour, and
applies one edit at a time (line, corner, arc/curve, symmetry, hole size). `scan2dxf_app` is the tkinter
window and owns no geometry.

- **Scanner profile `SX`/`SY`** — `scanner_sx`/`scanner_sy` are stored in settings and passed to
  `convert(sx=, sy=)`. `resolve_scan_axes` swaps them when `prep_scan` rotated the sheet by 90°/270°.
  «Калибровка X/Y» measures two distances against caliper values and accumulates the profile through
  `compute_scanner_scales`; the open drawing is rescaled by `fx`/`fy` in the editor.
- **`fallback_dpi`** — `resolve_fallback_dpi` returns a DPI when the reference crosses are missing
  (`auto`, `off` or a manual value). It returns 600 when `prep_scan` already rescaled the image, so the
  engine never applies the scale twice.
- **`Подложка (B)`** — toggles the scan background in the editor; contours keep the same geometry.
- **`Линейка`** — two clicks measure distance and per-axis differences; the drawing is not changed.
- **`Симметрия (половина)`** — one click finds the axis, or «Участок двумя кликами» takes two axis
  points and a third click for the half to keep. The preview reflects the half and draws the axis as a
  dashed orange line (10 px on / 8 px off); nothing is written until «Применить».
- **`Окно / паз (размер)`** — a modal dialog sets exact width/height and centre offset of a HOLES
  rectangle, rounded to the engine's 0.05 mm grid; Cancel/`Z` restores the previous value.
- **Live hover dimensions** — `<Motion>` calls `Fixer.inspect_at()` and `min_area_dims()` (minimum-area
  rectangle over the convex hull) to show size, tilt and slot width under the cursor.
- **`fit_window_geometry()`** — every window and modal dialog calls it, so controls are never clipped
  on small screens; `compute_window_box` clamps to the screen and sets a sensible minimum size.

## Report contract with the GUI

`say()` prints and appends to `rep`; only stage-B lines reach `NAME_report.txt`, which
`scan2dxf_app.analyse_report()` parses with three regexes:

1. `face (\d+): perimeter ([\d.]+) mm, deviation from scan line: median ([\d.]+), 95% ([\d.]+), max ([\d.]+) mm`
2. `DXF written: (\d+) closed CUT contours, (\d+) holes`
3. `longer unlit stretches[^:]*: (\d+)`

Stage-A failures surface as `SystemExit`; `explain_error()` maps them to Russian hints and
`traffic_light()` uses p95/max and gaps.

## Known limitations / future notes

- `WSLOT` pairing requires the two candidate edges to face opposite directions (`A.d @ C.d < 0`) **and**
  the midpoint between them to be empty (`not is_inside(mid)`). The midpoint is the overlap centre along
  the walls and halfway between their coordinates; solid tenons, ribs and narrow bridges are therefore
  left at their measured width instead of being pulled to `WSLOT`.
- `measure_frame` only accepts segments within `±2.5°` of an axis (`FRAME_ANGLE_TOL_DEG = 2.5`; the
  optional `tol_deg` argument overrides it). A scan skewed more than that contributes no correction for
  that axis and falls back to the cross angle `a0`; steeper bevels stay part geometry.
- `HOLES` are always axis-aligned rectangles built from brightness profiles (≤1200 px per side), so
  round or rotated windows become boxes. This stays an intentional design choice.
