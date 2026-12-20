# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [5.3.0] (2026-12-19)

### Added

- `isolation_mz=` on `DiaWindowLookup.query` and `PrmTransitionLookup.query`, and
  `isolation_mz_range=` on their `query_range`, to ask which windows cover an m/z. `isolation_mz`
  keeps the windows whose `isolation_mz_range` contains the value, edges included and with no
  tolerance, so overlapping windows all match; `isolation_mz_range` keeps those overlapping the
  range. Both compose with `window_group` / `target` and RT, and keep the original order. The
  name is not `precursor_mz`, which elsewhere means a point matched within `mz_tolerance`.
  On `tests/data/example_dia.d`, `isolation_mz=700.0` returns 58 windows in groups 12 and 13.
  A reversed range matches nothing, as a reversed `rt_range` already did. Contributed by
  @ritanjay in #99.

### Fixed

- Remove DDA precursors with no retained MS/MS frames when slicing an acquisition. Contributed by
  @MdMahadi-hasan in #98.
- `slice_d_folder` now keeps `Segments` and the PASEF MS/MS frames in step with the kept frames
  (#101). `Segments.FirstFrame`/`LastFrame` are clipped to the kept frames, and segments outside
  them are deleted; they used to keep the source's values (`(1, 1, 710, 0)` for frames 21..40 of
  `tests/data/example_dda.d`). A PASEF MS/MS frame whose precursors were all detected in an MS1
  frame before the range is now dropped instead of kept without `PasefFrameMsMsInfo` rows: 13 of
  the 18 MS/MS frames in that slice had lost their rows. Keeping their precursors instead would
  leave `Precursors.Parent` pointing at a frame that is not in the slice, which `DDA` cannot open
  (it reads the parent frame's retention time and mobility calibration). A slice left with no
  frames raises `TdfpyError` and removes the partial destination. Contributed by @ritanjay in
  #103.
- `slice_d_folder` now drops a DDA precursor whose PASEF MS/MS frames are not all inside the
  range, and logs a warning with the count, instead of keeping it with only its in-range
  `PasefFrameMsMsInfo` rows. Its merged spectrum used to be silently partial: slicing frames
  1..20 of `tests/data/example_dda.d` kept precursor 53 with 309 of its 600 merged peaks. That
  slice now drops five precursors (53, 57, 58, 59, 60) and keeps 55 (#109).

## [5.2.0] (2026-11-16)

### Added

- `extract_mobilogram` and `extract_mobilograms`, the ion-mobility counterpart of a
  chromatogram: summed intensity inside an m/z window against ion mobility, over the MS1 frames,
  DIA windows or PRM transitions named in the call, plus `reader.mobilogram(mz=..., rt_range=...)`
  on all three readers. Returns `(M, 2)` `[mobility, summed intensity]` in ascending mobility, one
  row per populated bin, and `(0, 2)` when the window holds no signal. Several targets in one call
  share one decode pass, which is what the cost is: 1.47 times a single target for ten of them,
  against 6.2 times for ten separate calls on `tests/data/example_dda.d`. The axis is the
  acquisition's own scan grid, so its 1/K0 values are exact conversions, and `mobility_type`
  converts only the reported column, as the centroiders do. `"ccs"` requires `charge` instead of
  assuming +1. A selection that mixes TIMS calibrations, which `tests/data/example_prm.d` does with
  two of them at 1793 and 1662 scans, has no common scan grid: it needs `ook0_bin_width` and
  raises without it, naming the calibrations and frames, and rejects `mobility_type="voltage"`,
  which has no common value across calibrations. There is no whole-run default: pass `rt_range` or
  `frame_ids`.

- `::: tdfpy.AcquisitionType`, `::: tdfpy.MsMsType` and `::: tdfpy.MetaValue` directives.
  The two enums list their members, which needed `show_if_no_docstring: true` since enum members
  carry no docstrings.
- Two checks in the docs CI job. `scripts/build_llms_full.py --check` fails when
  `just llms-full` would change either copy: the existing `cmp` step only compares the two
  committed copies with each other, so they drifted together and `main` sat three lines stale.
  `scripts/check_rendered_docstrings.py` fails when a docstring declares `Args:`, `Returns:`
  or `Raises:` and the built page has no matching section, which `mkdocs build --strict` does
  not catch: it exits 0 with the tables gone. Both are also `just llms-full-check` and
  `just docs-check-rendered`, with `just docs-check` running the docs job's three checks.
- `tests/test_docs.py::test_every_public_name_is_on_a_docs_page`, which fails when an
  exported name has no `:::` directive and is not listed as pending, and also when a pending
  name has since been documented, so the list cannot go stale.

### Fixed

- `MergePeaksCentroider` with `im_tolerance_unit="absolute"` now raises `TdfpyError` when
  `mobility_type` is `"ccs"` or `"voltage"`, instead of reading the number as 1/K0. Clustering
  runs in 1/K0, so an absolute tolerance is a width in V·s/cm²; 5.1.0 read it in the unit asked
  for. A tolerance of 5 (meant as volts) or 20 (as Å²) therefore spanned the whole mobility range
  and merged every scan, silently: on MS1 frame 1 of `tests/data/example_dda.d`, voltage with an
  absolute 5.0 gave 30652 centroids on 5.1.0 and 37701 here, and CCS with an absolute 20.0 gave
  35500 and 37701. The error names the two ways to get what was meant: `mobility_type="ook0"`,
  or `centroid_peaks(convert(spectrum, td, frame_id, mobility_type=...), centroider)`, which
  reproduces 5.1.0's numbers exactly (30652 and 35500). A relative `im_tolerance`, the default,
  is unaffected, as is `absolute` with `mobility_type="ook0"` (32534 centroids on both versions)
  and `WatershedCentroider`, which has no mobility tolerance.

- Calling `MergePeaksCentroider` directly with an unknown `mobility_type` raises `TdfpyError`
  again. 5.1.0 validated it through `convert`; once clustering moved to 1/K0 that call passed a
  literal `"ook0"`, so an invalid unit was silently reported in 1/K0.
  `get_centroided_spectrum` always checked it and was never affected.

- `extract_mobilogram` and `extract_mobilograms` with a `"da"` tolerance wider than the target
  m/z matched nothing instead of starting at the bottom of the spectrum: the low edge went
  negative, the calibration takes its square root and returned NaN, and every comparison against
  NaN is false. `mz=300, mz_tolerance=301, mz_tolerance_unit="da"` on MS1 frame 1 of
  `tests/data/example_dda.d` gave 0 rows and now gives the same 595 as a 300 Da window. The low
  edge is clamped at m/z 0.

- `extract_mobilogram` and `extract_mobilograms` with `mobility_type="ccs"` and `charge=0` raise
  `TdfpyError` up front. The conversion ran only on a non-empty result, so an empty window
  returned `(0, 2)` and a populated one raised a bare `ValueError` from the calibration. Only the
  magnitude of the charge reaches the conversion, so `charge=-2` and `charge=2` still agree.

- `PandasTdf` could not read the `CollisionEnergySweepingInfo` table that
  `get_table_names()` listed: `convert_table_to_df` raised
  `TdfpyError: Invalid table name`, and no property reached it. `TableNames` gains
  `COLLISION_ENERGY_SWEEPING_INFO` and `PandasTdf` a matching
  `collision_energy_sweeping_info` property, which returns a DataFrame with the table's
  four columns and, on `tests/data/example_prm.d` (the only fixture that has the table),
  0 rows. An unrecognised table name still raises `TdfpyError`.

- Importing `tdfpy.mcp.__main__` ran the MCP server's argument parser on the importing
  process's argv and exited that process: `python -c "import tdfpy.mcp.__main__"` left
  exit status 2 on 5.1.0 and 0 now. The module has the `if __name__ == "__main__"` guard
  that `tdfpy.__main__` already had, so a module walk, a docstring-example runner or
  `pydoc` can import it. `python -m tdfpy.mcp` and the `tdfpy-mcp` console script are
  unchanged.

- Correct the slicer guide to state that an existing destination raises
  `FileExistsError` and is never overwritten.

- `mobility_type` chose the mobility unit of the reported column and, with the default
  `MergePeaksCentroider`, also changed which raw points merged, so the same frame came back as a
  different spectrum. The centroider converted before merging, and `im_tolerance` is relative by
  default, so a 10 percent window meant one thing in 1/K0 (0.53 to 1.50 on MS1 frame 1 of
  `tests/data/example_dda.d`) and another in TIMS voltage (70.1 to 203.2, affine in scan number).
  That frame returned 35690 centroids in 1/K0 and 35620 in voltage, 30992 counts of intensity
  lower, and all 65 of the file's MS1 frames differed (2410520 centroids against 2406273).
  Clustering now always runs in 1/K0 and only the reported column is converted, so every unit
  gives the same rows. 1/K0 output is unchanged, byte for byte. CCS and voltage columns now come
  from the merged 1/K0 value, which moves them by at most 2.4e-06 and 1.0e-03 respectively on
  that frame. `WatershedCentroider` was never affected.

### Performance

- `Ms1FrameLookup.query_range` / `query` and `PrecursorLookup.query_range` / `query` answer from a sorted
  index (stdlib `bisect`) built once at construction instead of scanning every element. Same results in
  the same (lookup) order, inclusive bounds, generator return and keyword-only arguments. On
  `tests/data/example_dda.d`, 1000 precursor m/z queries at 10 ppm took 205.9 ms before and 3.7 ms after,
  with 2073 hits both ways.

- `PandasTdf.is_dda`, `is_dia` and `is_prm` now ask SQLite whether the table exists and has a row
  instead of reading the whole table into a DataFrame. Same results; `is_dda` on
  `tests/data/example_dda.d` went from 4.42 ms to 0.22 ms (minimum of 20 runs), and the cost
  no longer grows with the number of rows.

- The CCS column is computed with one NumPy expression instead of one `ook0_to_ccs` call per
  peak. `get_raw_peaks(..., mobility_type="ccs")` on MS1 frame 1 of `tests/data/example_dda.d`
  (337047 peaks) goes from 150 ms to 12 ms, and iterating that file's 65 MS1 frames with
  `raw_peaks(mobility_type="ccs")` from 10.9 s to 1.5 s, against 1.3 s for 1/K0. The values are
  identical, bit for bit. `ook0_to_ccs` and `ccs_to_ook0` keep their signatures, their float
  return and their `ValueError` for charge 0.

### Documentation

- Document both CCS conversion helpers and add an executable round-trip example.
- Render the slicer parameters, return value and exceptions using Google-style docstrings.

### Maintenance

- The internal timsTOF viewer (`apps/`, not part of the package) no longer offers an absolute
  IM tolerance when its ion mobility axis is CCS or TIMS voltage, the combination the
  centroider now refuses; it offered both units whatever the axis and defaulted to absolute.
  The decision lives in `apps/timstof_viewer/_controls.py`, which imports nothing, so
  `tests/test_apps_controls.py` can check every offered combination against the real
  centroider without Streamlit installed.

- The read-only SQLite connection to `analysis.tdf` is opened in one place,
  `tdfpy._sqlite.connect_readonly`, instead of being spelled out at each of the six call sites
  in `tdf.py`, `reader.py`, `timsdata.py` and `mcp/service.py`. Same URI, same mode, same
  error messages; `mcp/service.py` keeps its `query_only` and `trusted_schema` pragmas and now
  resolves the path before building the URI, as the other five already did.

- The `ty: ignore` on the optional `pyzstd` import no longer names a rule. ty renamed
  `unresolved-import` to `import-not-found` between 0.0.96 and 0.0.101, and either code is
  a warning, and so a failed `ty check`, on one side of that rename: measured on this file,
  `unresolved-import` fails 0.0.101 and `import-not-found` fails 0.0.96 and 0.0.83.

## [5.1.0] (2026-11-06)

### Changed

- `numpy>=2.0` is now `numpy>=1.26`, so tdfpy installs against the numpy 1 stack again. The full test suite passes unchanged on numpy 1.26.0, and no module uses a numpy 2 only API. This widens what can be installed on Python 3.12 only, because no numpy 1.x release ships a wheel for 3.13 or 3.14. The `--resolution lowest-direct` CI job resolves numpy at this floor, so 1.26.0 is both the oldest numpy a user can install and the version the suite runs on.
- The `mcp` extra now declares `pydantic>=2.12,<3`. The MCP server imports pydantic directly in three modules, so it was a real dependency that happened to be satisfied only because the MCP SDK pulls it in. 2.12 is the version mcp 2.1 requires, so the floor cannot bind below what the SDK already forces. The `<3` cap is this package's own, because mcp declares `pydantic>=2.12.0` with no upper bound.

### Fixed

- The 1/K0, CCS and TIMS-voltage ranges of a mobility window were one scan too wide, so every number they reported was wrong. Scan ranges are `[scan_num_begin, scan_num_end)`, so the last scan a window contains is `scan_num_end - 1`, but the edge conversion ran at `scan_num_end`, which is the first scan of the next window. This affects `ook0_range`, `ook0_begin`, `ook0_end`, `ccs_range`, `ccs_begin`, `ccs_end`, `voltage_range`, `voltage_begin` and `voltage_end` on `PasefFrameMsmsInfo`, `DiaWindow` and `PrmTransition`, and the aggregated `ook0_range`, `ccs_range` and `voltage_range` on `Precursor`. Integer scan ranges, peaks and centroids were never affected; only these converted edges were.
- The error was systematic and in one direction: the low 1/K0 edge was always lower than the window's real low edge. On `tests/data/example_dia.d` frame 2, window [393, 657), the low 1/K0 edge read 0.9007869477 V·s/cm² where scan 656, the window's last scan, gives 0.9019302647, an error of 0.0011433170 V·s/cm² or 0.1268%. CCS reads `ook0_range`, so it carried the error through: 183.4643 Å² instead of 183.6972 Å². The voltage edge read 122.1918 V instead of 122.3505 V. Across the three committed fixtures the shift ranges from 0.1220% (`example_dda.d` frame 2, window [150, 175)) to 0.1932% (`example_dia.d` frame 2, window [657, 918)). Adjacent windows also met at a shared edge: window [393, 657) reported the same low 1/K0, exactly 0.9007869477, that window [657, 918) reports as its high edge, a value only the second window contains.
- `pandas>=2.0` is now `pandas>=2.1.2`. The old floor was reachable, at 2.1.1. On Python 3.12, pandas 2.0.0 through 2.1.0 have no wheel and their source distributions fail to build, but 2.1.1 is the first release with a 3.12 wheel, so it installs successfully and then fails on import against the numpy 2 that a fresh resolution installs alongside it. The floor skips 2.1.1 deliberately: that one release declares `numpy>=1.26.0` with no upper bound while shipping the numpy 1.x ABI, so a resolver may pair it with numpy 2, and importing pandas then raises `ValueError: numpy.dtype size changed, may indicate binary incompatibility`. 2.1.2 is the first release that caps `numpy<2` itself.
- `matplotlib>=3.7` in the `viz` extra is now `matplotlib>=3.7.3`. This floor moved up rather than down, by one patch version, and it is deliberate. The audit behind this release was lowering floors to the oldest versions that work, and in the `viz` extra the oldest version that works turned out to be higher than the one declared. The pandas floor above moved up for the same reason. Against 5.0.2 this release lowers one runtime floor, numpy, and raises two, pandas and matplotlib.
- 3.7.3 is the oldest matplotlib with a CPython 3.12 wheel and, separately, the oldest that caps `numpy<2` itself. Both properties matter. 3.7.0 through 3.7.2 declare no numpy bound, so a resolver could pair them with numpy 2, where matplotlib fails at import with `ImportError: numpy.core.multiarray failed to import`.

## [5.0.2] (2026-10-26)

### Changed

- Updated development and test dependencies. No changes to the library.

## [5.0.1] (2026-10-08)

### Fixed

- `ook0_to_ccs` and `ccs_to_ook0` now use the charge magnitude, so negative-mode ions (e.g. `charge=-2`) give the same positive CCS as `charge=2` instead of a negative value. `charge=0` now raises `ValueError` instead of returning NaN.

### Changed

- The source distribution now contains only the source, README, changelog, citation and license. The tests need the ~80 MB example data, so they run from the repository.

## [5.0.0] (2026-09-24)

Breaking API cleanup for 5.0. [docs/migration.md](docs/migration.md) has the full old-to-new table.

### Removed

- `plot_centroiding` tolerance keywords `mz_tolerance`, `mz_tolerance_type`, `im_tolerance`, `im_tolerance_type`, `min_peaks`, `max_peaks` (deprecated in 4.1). Pass `centroid=MergePeaksCentroider(...)`.
- camelCase names with no alias: `TimsData.indexToMz`, `mzToIndex`, `scanNumToOneOverK0`, `oneOverK0ToScanNum`, `scanNumToVoltage`, `voltageToScanNum`, `readScans`; `tdfpy.timsdata.oneOverK0ToCCSforMz`, `ccsToOneOverK0forMz`, `ccsToOneOverK0ToCCSforMz`.
- `tdfpy.centroiding.batch_iterator`, `calculate_nmass`, `get_tdf_df` and `Peak`, unused helpers outside the documented API.
- `DIAMs1Frame.dia_windows` and `PRMMs1Frame.prm_transitions`, which were always empty. Use `DIA.windows` / `PRM.transitions`.

### Added

- `tdfpy.errors`: `TdfpyError(ValueError)` base, `TdfpyKeyError` (+`KeyError`), `ReaderClosedError` (+`RuntimeError`), `AcquisitionTypeError`. All exported from `tdfpy`.
- Opening a `DDA`, `DIA` or `PRM` reader on another acquisition type raises `AcquisitionTypeError` ("not a DDA acquisition (found DIA); use tdfpy.get_acquisition_type()"). It used to open and return empty or wrong elements.
- `AcquisitionType` (`StrEnum`), `MsMsType`, `Polarity` (a `Literal`), `MetaValue`, `ook0_to_ccs` and `ccs_to_ook0` exported from `tdfpy`.
- `tdfpy.types` with `ToleranceUnit = Literal["da", "ppm"]` and `Polarity = Literal["positive", "negative"]`, the same names, values and order as `tacular.types` (tdfpy does not depend on tacular). Both are exported from `tdfpy`. The m/z tolerance parameters are typed `ToleranceUnit`.
- `ms_level` on every frame (1 for MS1, 2 for MS/MS) and on `PasefFrameMsmsInfo`, `DiaWindow` and `PrmTransition` (always 2), next to `msms_type`. The window classes carry `msms_type` as a class constant (`DDA_MS2`, `DIA_MS2`, `PRM_MS2`).
- `Precursor.precursor_mz`: `monoisotopic_mz` when known, else `largest_peak_mz`. The raw fields stay.
- `Ms1FrameLookup.query_range(rt_range=)` and `query(rt=, rt_tolerance=30)`: MS1 frames by retention time.
- `tdfpy.iter_precursor_spectra(precursors)`: yields `(precursor, precursor.merged_peaks())`, decoding each PASEF frame once instead of once per precursor window.
- `scan_peaks()`, `raw_peaks()` and `centroid()` on `PasefFrameMsmsInfo`.
- Lookups: `ids()`, `id in lookup`, and `get(id, default)` on every lookup.
- `__all__` in every public module; `Raises:` sections in docstrings.
- `docs/migration.md` ("Migrating to 5.0").
- MCP: library errors (`TdfpyError`, missing paths, bad indices, unsupported formats) reach the client as tool errors with their message, e.g. "precursor queries require DDA, but this acquisition is DIA". The SDK used to replace them with a bare "Error executing tool <name>".
- MCP: unknown tool arguments are rejected ("Extra inputs are not permitted"). They used to be dropped silently, so the 4.x `query_frames(rt=...)` returned unfiltered rows.
- `tests/test_mcp_vocabulary.py`: drift guard for MCP schema names, shared enums, unknown-argument rejection, record keys and error text.

### Changed

- Renamed, no alias: `.time` -> `.rt` (`Frame`, `PrmTarget`); `PrmTarget.one_over_k0` -> `ook0`; `Frame.mz_calibration`, `tims_calibration`, `property_group` -> `*_id`; `Precursor.parent_frame` -> `parent_frame_id`; `PasefFrameMsmsInfo.precursor` -> `precursor_id`; `window_group` -> `window_group_id` on `DiaWindowGroup` / `DiaWindow`; `MetaData.one_over_k0_acq_range*` -> `ook0_acq_range*`; `TimsCalibration.scan_to_one_over_k0` / `one_over_k0_to_scan` -> `scan_to_ook0` / `ook0_to_scan`; `tdfpy.calibration.one_over_k0_to_ccs` / `ccs_to_one_over_k0` -> `ook0_to_ccs` / `ccs_to_ook0`; camelCase `TimsData` methods -> snake_case (`index_to_mz`, `mz_to_index`, `scan_num_to_ook0`, `ook0_to_scan_num`, `scan_num_to_voltage`, `voltage_to_scan_num`, `read_scans`).
- Every spectral accessor is a method. The per-scan `.peaks` property of `Frame`, `DiaWindow` and `PrmTransition` is now `scan_peaks()`. `Precursor.peaks` and `PasefFrameMsmsInfo.peaks` (one mobility-collapsed `(N, 2)` spectrum, the most expensive accessor) are now `merged_peaks()`, and `Precursor.pasef_peaks` is `pasef_merged_peaks()`.
- Mobility ranges are `(low, high)`, like `isolation_mz_range`, `ook0_acq_range` and `query_range(ook0_range=)`. `ook0_range`, `ccs_range` and `voltage_range` on `PasefFrameMsmsInfo`, `Precursor`, `DiaWindow` and `PrmTransition` used to come out high-to-low because scan number and 1/K0 run in opposite directions. `*_begin` is now the low value and `*_end` the high one.
- `FrameMetadata` (exported from `tdfpy`) renamed its fields to match `Frame`: `time` -> `rt`, `mz_calibration` -> `mz_calibration_id`, `tims_calibration` -> `tims_calibration_id`, `property_group` -> `property_group_id`.
- `TimsData(path, *, use_recalibrated_state=..., pressure_compensation_strategy=...)`: the options are keyword-only.
- After a reader closes, `reader.timsdata`, `metadata`, `calibration` and `pandas_tdf` raise `ReaderClosedError`, as do `Precursor.ook0` / `ccs` and the mobility ranges. `timsdata` used to hand back the closed handle and `metadata` kept reading the file.
- `AcquisitionType.UNKNOWN` is `"unknown"` (was `"Unknown"`).
- `TimsData.read_scans` and `read_frame_arrays` raise `TdfpyError` for a non-integer bound or a range outside `0 <= scan_begin <= scan_end <= num_scans`. An empty range (`begin == end`) is valid and reads nothing. `read_scans` used to pad out-of-range scans with empty arrays and `read_frame_arrays` clamped them.
- Window accessors (`scan_peaks`, `raw_peaks`, `centroid`, `merged_peaks`) raise `TdfpyError` when a PASEF/DIA window's scan range does not fit its frame (a corrupt file). `scan_peaks` used to clamp it silently.
- Every error is a `TdfpyError`. Lookup misses and missing `MetaData` / `Calibration` keys raise `TdfpyKeyError`. Spectral access after close raises `ReaderClosedError`. SQLite errors in `PandasTdf`, `convert_table_to_df` and `slice_d_folder` raise `TdfpyError` (`convert_table_to_df` raised `RuntimeError`). `PandasTdf.get_table_names` opens the database read-only.
- `get_acquisition_type` returns `AcquisitionType`. `Frame.msms_type` is `MsMsType`. Both still compare equal to the old `str` / `int` values.
- Elements are frozen, slotted, keyword-only dataclasses. `PrmTarget` equality and hashing ignore `transitions`.
- `DiaWindowLookup[id]` and `PrmTransitionLookup[id]` return tuples (were lists). `DIA.window_groups` returns a tuple (was a generator). `query()` / `query_range()` arguments are keyword-only, and `DiaWindowLookup`'s `window_group_index=` is now `window_group=`.
- `MetaData` and `Calibration` are read-only `Mapping`s. The `df` field is replaced by `table`.
- `plot_centroiding`: every argument after `frame_id` is keyword-only, including `mobility_type`.
- MCP `query_dia_windows`: parameter `window_group` -> `window_group_id`.
- MCP `query_frames` and the entity tools (`query_precursors`, `query_dia_windows`, `query_prm_targets`, `query_prm_transitions`): range parameter `rt` -> `rt_range`; `mz` -> `precursor_mz_range` on the precursor and PRM-target tools and `isolation_mz_range` on the DIA-window and PRM-transition tools.
- `ion_mobility_type` -> `mobility_type`, no alias, on every function and method that takes it (`get_raw_peaks`, `get_centroided_spectrum`, `convert`, `raw_peaks()` / `centroid()` on every element, `iter_window_spectra`, the `Centroider` call, `plot_centroiding`), matching mzmlpy's MCP `mobility_type`. Values are unchanged (`"ook0"`, `"ccs"`, `"voltage"`).
- MCP `Processing.ion_mobility_type` -> `mobility_type` (values `"ook0"`, `"voltage"`) in `preview_spectrum`, `export_spectrum` and `export_window_batch`.
- MCP `query_frames` rows use `Frame` attribute names instead of raw `Frames` SQL columns: `Id` -> `frame_id`, `Time` -> `rt`, `Polarity` `"+"`/`"-"` -> `polarity` `"positive"`/`"negative"`, `ScanMode` -> `scan_mode`, `MsMsType` -> `msms_type`, `TimsId` -> `tims_id`, `MaxIntensity` -> `base_peak_intensity`, `SummedIntensities` -> `total_ion_current`, `NumScans` -> `num_scans`, `NumPeaks` -> `num_peaks`, `MzCalibration` -> `mz_calibration_id`, `T1`/`T2` -> `t1`/`t2`, `TimsCalibration` -> `tims_calibration_id`, `PropertyGroup` -> `property_group_id`, `AccumulationTime` -> `accumulation_time`, `RampTime` -> `ramp_time`. Each row adds `ms_level` and a frame `selection`. The page is `{items, total, offset, next_offset}` like the other query tools (was `{table, columns, offset, rows, next_offset}`). `read_metadata_table` still returns raw columns.
- MCP frame metadata in `convert_coordinates` (`frame`) and in spectrum/export metadata (`frames`) reports `polarity` as `"positive"`/`"negative"` (was `"+"`/`"-"`).
- MCP `server_info` units key `retention_time` -> `rt`.
- Reader vocabulary shared with mzmlpy, renamed with no alias: `mz_range` -> `isolation_mz_range` on `PasefFrameMsmsInfo`, `DiaWindow`, `PrmTransition` and `Precursor`; `mz_begin` / `mz_end` removed (use `isolation_mz_range`); `PrmTarget.monoisotopic_mz` -> `precursor_mz`; `Frame.summed_intensities` -> `total_ion_current`; `Frame.max_intensity` -> `base_peak_intensity`.
- `Polarity` is `Literal["positive", "negative"]`, not a `StrEnum`, and every `polarity` field is `Polarity | None`. A frame whose `Polarity` column is not `+` / `-` gives `None` and one `UserWarning` per file. A precursor whose PASEF frames disagree gives `None` with a warning. `FrameMetadata.polarity` stays the raw `"+"` / `"-"` string.
- Lookup keywords (same as mzmlpy 0.10): a `(low, high)` tuple is `*_range`, a point is `rt=` / `precursor_mz=` / `ook0=` plus a tolerance. `PrecursorLookup.query_range(mz_range=)` and `PrmTargetLookup.query_range(mz_range=)` -> `precursor_mz_range=`; `PrecursorLookup.query(mz=)` and `PrmTargetLookup.query(mz=)` -> `precursor_mz=`.
- Tolerance switches follow the tacular-omics naming rule, renamed with no alias: `mz_tolerance_type` -> `mz_tolerance_unit` and `im_tolerance_type` -> `im_tolerance_unit` on `merge_peaks`, `get_mobility_collapsed_spectrum`, `MergePeaksCentroider`, `PrecursorLookup.query` and `PrmTargetLookup.query`. Values are unchanged (`"da"` / `"ppm"` for m/z; `"relative"` / `"absolute"` for 1/K0).
- `tdfpy.constants.PROTON_MASS` is the full CODATA 2018 value `1.007276466621` (was truncated to `1.007276466`), the same as `tacular.constants.PROTON_MASS`.
- The `DDA`, `DIA` and `PRM` readers load their tables with plain sqlite queries instead of pandas `iterrows`. SQLite errors there raise `TdfpyError` ("Failed to read TDF database ...").
- Reading a scan range (`read_frame_arrays`, `read_scans`, every window accessor) decodes TOF indices for those scans only. Whole-frame layout checks still run. The TOF-bounds check now covers the scans read.
- `MergePeaksCentroider` sorts peaks on the integer TOF index (a counting sort under numba) before converting to m/z, and `merge_peaks` (both kernels) puts its input in one canonical order: m/z, then descending 1/K0 (that is, TOF then scan for frame data), then intensity. Input already in that order, as the reader produces it, skips the sort after an O(n) check. Anything else is lexsorted into it. The greedy seed order is a stable sort on descending intensity, so equal-intensity seeds are taken in that canonical order instead of an unstable quicksort order. Results no longer depend on the NumPy version or on input order, including when many points share one m/z. Only points identical in m/z, 1/K0 and intensity keep their input order, and those are interchangeable. Measured against 4.x on 12 dense MS1 frames each: 1.43% of centroids differ on a 15-min diaPASEF run (11,919 of 834,389) and 1.16% on a 15-min DDA run (4,278 of 368,896). Summed intensity per frame moves by under 0.02%. `merged_peaks()` output is unchanged.

### Performance

Speedups only, **indicative, not exclusive timing**: single-core direct runs on a shared, loaded machine, 5.0 against commit b783db4 (readers still built with pandas `iterrows`, as in 4.1).

| workload | speedup |
|---|---|
| open `DDA`, 35-min plasma run (174,658 precursors) | about 9x |
| open `DDA`, 15-min HeLa run | about 8x |
| open `DIA`, 15-min run | about 3.5x |
| `centroid()` on MS1 frames | about 1.1x |
| `merged_peaks()` over 2000 precursors | about 1.25x in a loop, about 3.3x with `iter_precursor_spectra` |
| `centroid()` over 1500 DIA windows | about 1.9x in a loop; `iter_window_spectra` itself about 1.8x |

## [4.1.1] (2026-09-23)

### Fixed

- `slice_d_folder` now drops `FrameMsMsInfo` and `CollisionEnergySweepingInfo` rows for frames outside the kept range. Before, they were copied unchanged and pointed at deleted frames.
- `TimsData` closes its sqlite connection when `analysis.tdf_bin` exists but cannot be opened. Before, the connection stayed open until the half-built object was garbage collected, which keeps `analysis.tdf` locked on Windows.
- `PasefFrameMsmsInfo` docstring: `frame_id` and `rt` are those of the MS/MS frame the window was acquired in, not of the parent MS1 frame.
- `scripts/release_version.py sync --set X.Y.Z` also sets `date-released` in `CITATION.cff` to today's date.
- `scripts/noise_comparison.py` ported from the removed `tdfpy.noise.estimate_noise_level` to `coerce_filters(...)[0].compute_threshold(...)`. It takes an optional output directory.

### Added

- Reference tests: CCS against the Mason-Schamp equation from CODATA 2018 constants, and Bruker's tune-mix reference 1/K0 values converted to CCS against published drift-tube CCS for the Agilent tune mix (Stow et al. 2017; agreement to about 1%); DDA/DIA/PRM metadata against direct sqlite queries.
- Hypothesis property tests for `merge_peaks` (intensity conservation, both kernels agree, degenerate frames), `_sum_by_tof_index` and the CCS round trip. `hypothesis` joins the dev group.
- `SECURITY.md` (private reports through GitHub security advisories).

### Changed

- GitHub Actions are pinned to commit SHAs. Locked dev and docs dependencies updated (requests, pygments, urllib3, pymdown-extensions, pillow). Runtime requirements are unchanged.

## [4.1.0] (2026-09-23)

### Fixed

- `plot_centroiding` accepts `centroid=` (any `Centroider`), like `Frame.centroid()` and `get_centroided_spectrum()`. With no arguments it now plots the default `MergePeaksCentroider()`, so the figure matches `frame.centroid()` (the old default used `im_tolerance=0.01`, not 0.1).
- `just check` passes: ruff errors and formatting fixed in `scripts/`, and CI now lints `scripts/` too.
- `just llms-full` expands the mkdocstrings `:::` directives into signatures and docstring summaries and writes both `llms-full.txt` and `docs/llms-full.txt`.
- `tests/test_docs.py` runs from any working directory.

### Deprecated

- `plot_centroiding` arguments `mz_tolerance`, `mz_tolerance_type`, `im_tolerance`, `im_tolerance_type`, `min_peaks` and `max_peaks`. They still work, with their old defaults, and emit a `DeprecationWarning`. Pass `centroid=MergePeaksCentroider(...)` instead.

### Removed

- The `just publish` recipe. Releases publish from GitHub releases by trusted publishing.

## [4.0.2] (2026-09-23)

### Fixed

- The `mcp` extra now requires `mcp>=2.1`, the oldest release the MCP tests pass against.
- `TimsData.close()` closes the handle and the SQLite connection independently, so one failing does not leak the other.

### Changed

- Releases publish to PyPI by trusted publishing. `.zenodo.json` no longer hard-codes the version.

## [4.0.1] (2026-09-04)

### Fixed

- Include the removal of grant entries from `.zenodo.json` in the release tag.
  The 4.0.0 release omitted that correction and failed Zenodo archival.
- Align the package, citation, and Zenodo metadata at version 4.0.1.

This release changes release metadata only. The extraction and MCP functionality
from 4.0.0 is unchanged.

## [4.0.0] (2026-09-04)

### Compatibility

- `Precursor.scan_number` is now a float, preserving the recorded fractional
  coordinate. Code using this metadata to index arrays must choose an explicit
  rounding rule. Derived mobility, voltage, and CCS can change.
- Metadata database connections are now read-only. Use a separate SQLite
  connection to edit a working copy of an acquisition.
- Invalid processing parameters and inconsistent binary data now raise instead
  of being silently accepted. Supported valid extraction APIs still return arrays.

### Fixed

- Preserve fractional `Precursor.scan_number` coordinates for mobility, voltage,
  and CCS conversion. The public field is now a float. Downstream array indexing
  must use an explicit rounding rule. The bundled DDA data previously had up to
  0.221% relative mobility error from truncation.
- Disable the calibration reference generator that was using tdfpy's own
  implementation while describing its output as independent vendor data.
- Reject odd scan-count words, zero TOF deltas, out-of-range TOF indices,
  decoded peak-count mismatches, invalid zstd data, and empty packets that
  contradict frame metadata. Retain valid empty frames.
- Preserve half-open DIA gate scan intervals after physical padding.
- Respect effective per-frame calibration when collapsing multiple frames and
  caching precursor-space gates. Read selection polygons from the frame's
  property group.
- Remove SQL access from built-in spectral processing and gate paths so they
  can run concurrently through an open reader. Cache gate metadata at opening
  and bound the calibration-sensitive gate cache.
- Open metadata databases explicitly in SQLite read-only mode for both readers.
- Fix `get_tdf_df` to open `analysis.tdf` rather than its containing directory.
- Validate peak-array shapes, finite values, supported units, and processing
  configuration bounds before kernel execution. Restrict automatic merge-kernel
  fallback to Numba errors instead of retrying failed reader or filter operations.
- Document seed-based `max_peaks` truncation, raw-spectrum unit-charge CCS,
  PRM per-scan return values, and the DIA MS1 association limitation.

### Added

- `iter_window_spectra` for bounded reuse of adjacent DIA or PRM frame windows,
  yielding ordinary `(window, peaks)` pairs without diagnostic overhead.
- Optional `tdfpy[mcp]` installation and `tdfpy-mcp` stdio server with acquisition
  discovery, metadata queries, DDA/DIA/PRM selections, raw and centroided spectra,
  full-array exports, batched exports, calibration conversions, and file checks.
  Data roots and output locations are configured explicitly. The core package
  does not import or require the MCP SDK.
- `validate_acquisition` and `tdfpy validate`, with optional full binary checks
  and structured, frame-specific failure reports.
- Immutable `FrameMetadata` snapshots and calibration keys.
- Reproducible reader benchmarks and installed-distribution verification.

### Maintenance

- Add macOS, installed-wheel, formatting, and pull-request documentation checks.
  Produce coverage and JUnit reports from one pytest run.
- Verify the exact release revision and built distributions before publication.
  Prepare optional Trusted Publishing while retaining token authentication until
  the matching PyPI publisher is configured.

## [3.0.0] (2026-08-15)

Bruker's `libtimsdata` is gone. tdfpy now reads `analysis.tdf_bin` itself, which
removes 16 MB of proprietary binaries from the wheel, drops the redistribution
question, and lifts the Linux/Windows-x86-64 restriction — macOS and ARM work.

### Removed

- **`libtimsdata.so` / `timsdata.dll` are no longer bundled or required.** All
  ctypes is gone. CI now fails if a wheel contains any native binary.
- **Native entry points with no callers**: `extractProfileForFrame`,
  `extractChromatograms`, `readPasefProfileMsMs`,
  `readPasefProfileMsMsForFrame`, `readPasefMsMsForFrame`, and
  `readScansDllBuffer`. `readPasefMsMs` and
  `extractCentroidedSpectrumForFrame` are also gone. See *Changed*.
- **`TimsData.dll` and `TimsData.initial_frame_buffer_size`** attributes.

### Changed

- **BREAKING — `Precursor.peaks` and `PasefFrameMsmsInfo.peaks` no longer call
  Bruker's peak picker.** They sum intensities per TOF index over the relevant
  scan ranges (collapsing ion mobility) and centroid with `merge_peaks` at
  30 ppm. Bruker's algorithm is proprietary and appears to smooth before
  picking, so peak lists differ slightly. Measured per item over 10 precursors
  and 12 DIA windows: strong peaks agree to 0.0–1.9 ppm, total ion current to
  within 4%, 92.8–100% of Bruker's intensity falls within 10 ppm of one of our
  centroids, and peak counts run 0.95–1.09×. `tests/test_peaks_divergence.py`
  enforces those bounds.
- **`TimsData.handle`** is now the open `analysis.tdf_bin` file object rather
  than a native handle. It is still `None` after `close()`, which is all any
  caller checked.
- Wheel gains a `zstandard` dependency on Python < 3.14. 3.14+ uses the
  standard library's `compression.zstd`.

### Added

- **`tdfpy.calibration`** — the TOF-index↔m/z and scan↔1/K0 models, as pure
  functions over the `MzCalibration` / `TimsCalibration` tables. Reproduces
  Bruker to ~1e-10 relative for m/z and ~1e-15 for mobility. Note that no other
  open-source reader uses these tables. They approximate from `GlobalMetadata`
  instead, which is off by 6.35 Th (5.4%) on the bundled DDA fixture.
- **`get_mobility_collapsed_spectrum`** — the mobility-collapse + greedy-merge
  helper backing the two `.peaks` properties.
- **`TimsData.read_frame_arrays`** — reads a scan range as three flat parallel
  arrays (`scan_indices`, `tof_indices`, `intensities`) instead of one array
  pair per scan. Peaks for a contiguous scan range are already contiguous in the
  decoded frame, so this slices where `readScans` has to split. Prefer it
  wherever you would have concatenated `readScans` output back together.
- **`UnsupportedTdfError` / `UnsupportedCalibrationError`.** Formats that have
  not been validated against Bruker's library now raise instead of returning
  plausible-looking numbers: legacy `TimsCompressionType` 1 (per-scan LZF),
  unknown calibration `ModelType`s, `use_recalibrated_state=True`, and any
  pressure-compensation strategy other than `NoPressureCompensation`.
- **Golden regression tests.** `tests/data/calibration_golden.json` pins the
  conversions at 0.01 ppm across 21 frames spanning both PRM calibration rows,
  the temperature extremes driving `dC1`/`dC2`, and every `MsMsType`. Frame
  decoding is separately verified bit-exact against `tims_read_scans_v2` over
  all 1710 frames and 29,399,513 peaks of the three fixtures. Previously a
  deliberately injected 1e-3 relative m/z error passed the entire suite.

### Fixed

- **`slice_d_folder` can no longer destroy data.** It used to delete any
  existing destination with `rmtree`. Passing the source (or a typo'd path) as
  the destination erased the raw acquisition. It now raises `FileExistsError`
  for an existing destination and `ValueError` when the destination is the
  source or inside it, pre-flights NULL `Frames.TimsId` values, and removes
  the partial destination on any mid-write failure.
- **DDA files with NULL metadata open again.** A NULL `Frames.PropertyGroup`
  crashed `DDA(...)` (DIA/PRM already guarded), and a NULL
  `PasefFrameMsMsInfo.Precursor` failed the whole file. Both are now tolerated
  the way the dataclasses were designed to.
- **Corrupt `analysis.tdf_bin` input now raises `UnsupportedTdfError`**
  instead of crashing arbitrarily or reading garbage: undersized frame
  headers (previously a negative `read()` that swallowed the rest of the
  file — which zstd then *accepted*), truncated payloads, zero or mismatched
  scan counts, and payload word counts inconsistent with the documented
  layout. The header scan count is cross-checked against `Frames.NumScans`
  and the payload's own count word (verified to hold on all 1710 fixture
  frames before enforcement).
- **Concurrent frame reads are now actually safe.** The decoder claimed
  thread safety but seeked a shared file handle. Two threads produced 311
  corrupted reads out of 1200 under a tight switch interval. Reads now use
  `os.pread` (lock-guarded fallback where unavailable).
- **`VerticalNoiseFilter` Numba and Python paths are bit-identical on
  fractional intensities** (reachable via `Smooth(mode="mean")`). The
  incremental float profile accrued ±1e-13 residues that flipped occupancy
  tests on ~1 in 5 peaks in adversarial cases.
- **`WatershedCentroider` no longer emits phantom `[0, 0, 0]` centroids** for
  zero-total-intensity groups (it falls back to the seed's coordinates, like
  `merge_peaks`), and its reported intensities are now sums of *raw* — not
  smoothed — intensities, so TIC is conserved. Smoothing along a single axis
  now works (previously any zero half-width silently disabled smoothing
  entirely), and an invalid `Smooth`/`box_smooth` mode raises `ValueError`.
- **`get_mobility_collapsed_spectrum` output no longer depends on peak
  density**: the `bincount` and `unique` rollup strategies disagreed on
  zero-total TOF bins. Both now drop them.
- **`index_to_mz` rejects TOF indices below the calibration model's domain**
  instead of returning a plausible-looking wrong m/z.
- **`PandasTdf` closes its SQLite connections deterministically** (`with
  sqlite3.connect(...)` only manages the transaction, not the connection).
- `RawSpectrum` instances no longer raise on `==`/`hash()`.

### Deprecated

- **`ccsToOneOverK0ToCCSforMz` → `ccsToOneOverK0forMz`.** The old name is a
  typo'd copy-paste artifact. It remains as an alias that emits
  `DeprecationWarning`.

### Build, docs, and CI

- The sdist shrank from 82 MB to under 0.5 MB — test fixtures, plots, and
  internal apps are excluded. `junit.xml` and `plots/` are no longer tracked.
- **`numba` is now a required dependency** (it was an undocumented optional
  extra, so default installs silently ran the slow pure-Python fallbacks).
- The JOSS paper, `CITATION.cff`, README, and docs no longer describe the
  removed `libtimsdata`/ctypes architecture or credit "Bruker's algorithm"
  for MS2 peaks. Packaging metadata migrated to PEP 639 and `setup.py` was
  removed.
- CI now tests the interpreter each matrix leg asks for (the 3.14 leg was
  silently testing 3.12), adds Python 3.13, and the publish workflow verifies
  the tag matches `__version__` and that the published wheel contains no
  native binaries.

### Performance

- **`read_spectrum` is up to 2x faster** — it no longer splits a frame into
  per-scan arrays only to immediately concatenate them back. The gain is largest
  on sparse frames, where the per-scan overhead dominated: 200 mixed DDA frames
  went from 340 ms to 168 ms, while 5 dense MS1 frames improved ~10%.
- **`get_mobility_collapsed_spectrum` is 3.6x faster on a whole frame**
  (74 ms → 21 ms for an MS1 frame) and ~1.3x on small PASEF ranges. The per-peak
  Python dict rollup is now a vectorised aggregation that picks between
  `bincount` and `unique` based on how the peak count compares to the TOF grid
  width — the two run opposite ways, and picking wrongly costs ~10x either way.
- **Frame decoding avoids one full copy** of every payload by viewing the
  de-interleaved bytes as `uint32` rather than round-tripping through
  `ascontiguousarray().tobytes()`.
- **`merge_peaks` is ~1.45x faster** on an uncapped centroiding run (60 ms →
  41 ms for a 337k-peak MS1 frame), which makes `get_centroided_spectrum` ~1.3x
  faster end to end. The greedy kernel ran two binary searches per seed to find
  each peak's m/z window — half its total time. Because `mz_sorted` is sorted
  and the window edges are monotone in m/z, one linear two-pointer sweep yields
  identical bounds. The sweep is skipped when `max_peaks` caps the seed loop,
  since a cap leaves its fixed cost unamortised. Output is bit-identical across
  both kernels and every tolerance mode.

Frame decoding remains bit-exact against Bruker over all 1710 fixture frames and
29,399,513 peaks.

## [2.2.0] (2026-07-07)

### Added

- **Precursor-space MS1 gates (`tdfpy.noise.gates`).** Two acquisition-aware `NoiseFilter`s that drop MS1 signal the instrument never fragments — signal that cannot become an identification. Both convert their `(m/z, 1/K0)` region once to per-scan integer TOF-index intervals (via the run calibration) and test membership with a vectorised binary search. Both no-op (keep everything) when the run carries no region. Ported from the `dnoise` Rust tool. Compose like any filter, e.g. `noise=[SelectionPolygonGate(), MadThreshold(k=3)]`.
  - **`SelectionPolygonGate`** (ddaPASEF) — keeps only MS1 points inside the run's PASEF selection polygon (the "IMS PolygonFilter" read from `analysis.tdf`'s `GroupProperties`). A generalisation of `ChargeStateRegion` from a single line to the real acquisition polygon. Skipped on diaPASEF (where the same property stores window quads). Padded in physical units (`mz_pad` default 5 Da, `im_pad` default 0.05 1/K0) so an edge precursor keeps its isotopic envelope / mobility spread rather than being clipped at a hard polygon boundary. Pass `mz_pad=0.0, im_pad=0.0` for a hard cutoff.
  - **`DiaMs1WindowGate`** (diaPASEF) — keeps only MS1 points inside the union of the isolation windows (`DiaFrameMsMsWindows`). Everything outside is a precursor the method never isolates. Windows are padded in physical units (`mz_pad` default 5 Da, `im_pad` default 0.05 1/K0). No-op on ddaPASEF.
  - Both gates now **no-op (keep everything) on non-MS1 frames** rather than testing fragment peaks against the MS1 precursor region (which would empty an MS2 spectrum), so they are safe to leave in a `noise=[...]` list applied across frame types.
  - `build_window_intervals` **clamps a negative `scan_lo` to 0 and skips boxes lying wholly outside the scan range** instead of letting a negative bound wrap around via Python indexing.

## [2.1.0] (2026-07-02)

### Fixed

- **`convert(..., ion_mobility_type="voltage")` returned garbage.** The voltage branch fed per-peak 1/K0 values into `scanNumToVoltage`, which expects scan numbers, so every peak's voltage was looked up at ~scan 0. Now passes the peak scan indices.
- **`Calibration.mode` and `Calibration.std_ppm` always raised `KeyError`.** They read non-existent table keys (`CalibrationMode` / `CalibrationStdPpm`) instead of the real `MzCalibrationMode` / `MzStandardDeviationPPM`.
- **`DiaWindowLookup.query_range` filtered on the wrong field.** It matched against `window_index` (and, for a `DiaWindowGroup` argument, mixed id spaces) instead of `window_group`, which is how the lookup is keyed everywhere else.
- **DIA reader truncated `t1`/`t2` to `int`.** The `Frame.t1`/`t2` fields are `float`, and the DDA/PRM readers already read them as such. The DIA reader now matches.
- **`merge_peaks(..., max_peaks=0)` diverged between the numba and pure-Python kernels** (numba capped after one peak, Python treated it as unlimited). Both now treat `None`/non-positive as "no limit".
- **Pure-Python centroiding produced `NaN` m/z on an all-zero-intensity cluster** (divide-by-zero) where the numba kernel fell back to the seed peak. The Python path now guards the same way.
- **`plot_centroiding` "% of intensity" could exceed 100 %.** The lost-intensity fraction now divides by the pre-noise total (kept + rejected).

### Added

- **Actionable exception messages throughout.** Lookup misses (frames, precursors, DIA windows, PRM targets/transitions) now report the requested id *and* the loaded range. The "frame not found", scan-range, unknown-`MsMsType`, unknown-polarity, native-timsdata, and frame-size-cap errors now name the offending value and the valid set/constraint. Aimed at making failures self-explanatory to both humans and LLM/agent callers.
- **Library-wide logging/observability.** Module loggers added to `reader`, `pipeline`, `elems`, `slicer`, and the `noise` filters. Opening a `.d` folder logs a one-line summary. `apply_noise`, `exclude_region`, `read_spectrum`, and the intensity-threshold filters emit debug traces and **warn when an operation removes all peaks or hits a degenerate/non-finite threshold** (so "why is my result empty?" is answerable from the logs). Slicing a folder logs progress and warns before overwriting an existing destination.
- **`ChargeStateRegion` now rejects a negative m/z-vs-1/K0 slope** in `__post_init__` instead of silently excluding the wrong half-plane.

### Changed

- **`IntensityThreshold.keep_mask` keeps all points (with a warning) on a non-finite threshold** instead of silently dropping every peak on degenerate input.
- **`extractChromatograms` re-raises exceptions from the user-supplied generator/sink** (chained) rather than swallowing them behind a generic native error.
- **`slice_d_folder` now closes its SQLite connections** (via `contextlib.closing`).
- Corrected docstrings that contradicted the code: `scan_num_end` is exclusive (`[begin, end)`), `DIA.windows` indexes by window *group*, and `Precursor.peaks` / `PasefFrameMsmsInfo.peaks` are documented as native-centroided 2-D arrays (vs the raw per-scan lists returned by `Frame`/`DiaWindow`).

## [2.0.0] (2026-06-08)

### Added

- **Pipeline module (`tdfpy.pipeline`).** Composable ops for raw peak extraction and centroiding — `RawSpectrum` data carrier plus `read_spectrum`, `subset_scans`, `exclude_region`, `smooth`, `box_smooth`, `apply_noise`, `convert`, `centroid_peaks`. The convenience `get_raw_peaks` and `get_centroided_spectrum` are now thin orchestrators over these ops. Custom pipelines call the ops directly. See [docs/api/pipeline.md](docs/api/pipeline.md).
- **`smooth` / `box_smooth` pipeline ops + `Smooth` config.** Position-preserving box sum or mean of intensities over a `(±scan_half_width, ±mz_idx_half_width)` window (default `±5` scans, `±2` TOF indices, `mode="sum"`). Summing amplifies genuine ion-mobility streaks ahead of noise filtering while leaving scattered single-hit noise unchanged. The `mode="mean"` variant backs `WatershedCentroider`'s seed-stabilising smoother. Vectorised prefix-sum implementation, promoted from the tuning dashboards. The frozen `Smooth` dataclass carries the knobs so the convenience entry points accept `smooth=Smooth(...)` — wired into `get_raw_peaks`, `get_centroided_spectrum`, and `Frame`/`DiaWindow`/`PrmTransition` `.raw_peaks()` / `.centroid()`.
- **Noise filter subpackage (`tdfpy.noise`).** `NoiseFilter` ABC plus per-method `IntensityThreshold` subclasses (`AbsoluteThreshold`, `MadThreshold`, `PercentileThreshold`, `HistogramThreshold`, `BaselineThreshold`, `IterativeMedianThreshold`) and the structural filters `VerticalNoiseFilter` and `HorizontalHaloFilter`. Each filter exposes its tunable knobs as dataclass fields and is frozen, so it is hashable (Streamlit-cacheable). String/numeric shorthand (`noise="mad"`, `noise=500.0`) coerced via `coerce_filters`. Filters compose: `noise=[VerticalNoiseFilter(...), HorizontalHaloFilter(), MadThreshold(k=3)]`.
- **`HorizontalHaloFilter`.** Structural filter that clears the weak m/z halo flanking bright peaks **to the left and right only — never above or below.** Operating in integer `(scan, TOF index)` space, it compares each peak to the maximum intensity in its surrounding box `(±scan_half_width, ±mz_idx_half_width)` *excluding the peak's own m/z column* and drops it if it falls below `peak_fraction` of that reference. Excluding the own column is what guarantees a bright peak directly above/below (the vertical ion-mobility streak of a real ion) can never trigger removal. Defaults `peak_fraction=0.15`, `mz_idx_half_width=100` (≈0.4 Da), `scan_half_width=2`. Set `scan_half_width=0` for strictly per-row behaviour.
- **`VerticalNoiseFilter` Numba kernel.** The single-pass vertical-streak scan is now JIT-compiled (`@njit(cache=True)`) with a forward two-pointer window and an incremental per-scan intensity profile. The pure-NumPy reference is retained as the fallback and for the diagnostics histogram. Behaviour is unchanged (covered by an equivalence test).
- **Region exclusion (`tdfpy.regions`).** New `ChargeStateRegion` dataclass for dropping the singly-charged contamination band in timsTOF MS1 — defined by a `(m/z, 1/K0)` line, capped at the upper endpoint. Applied in integer TOF-index space (one vectorized comparison, no per-peak unit conversion). Distinct from noise filters — answers "which part of the data plane?" rather than "what's real signal?". See [docs/api/regions.md](docs/api/regions.md).
- **Centroider hierarchy.** New `Centroider` ABC with two implementations:
  - `MergePeaksCentroider` (default, replaces `CentroidConfig`) — wraps the existing greedy tolerance-based centroider.
  - `WatershedCentroider` — intensity-ordered region growing in integer index space, ported from `apps/ALGORITHM.md` Stage 3. Avoids float-m/z binning. Numba-JIT'd kernel (~2.5× faster than pure Python on real frames).
- **Scan-range subsetting.** New `scan_range=(begin, end)` parameter on `get_raw_peaks` / `get_centroided_spectrum`, exposed automatically by `DiaWindow.centroid()` and `PrmTransition.centroid()` — fixes a long-standing bug where those methods centroided the entire parent frame instead of just the isolation window.
- **`VerticalNoiseDiagnostics`** returned by `VerticalNoiseFilter.run(..., diagnostics=True)`. Carries the keep-mask plus per-pass attrition trace, column counts, and feature-intensity histogram — used by the IM-feature-filter dashboard.
- **PEP 561 `py.typed` marker.** Downstream type checkers now pick up tdfpy's annotations.

### Changed

- **`get_centroided_spectrum`, `get_raw_peaks`, `Frame.centroid()`, `Frame.raw_peaks()`, `DiaWindow.centroid()`, `PrmTransition.centroid()` API.** Old kwargs collapsed into the new composable system. **Breaking** for the affected call sites:

  | Old | New |
  |---|---|
  | `noise_filter="mad" \| float \| None` | `noise="mad" \| MadThreshold(k=3) \| 500.0 \| [filters] \| None` |
  | `min_intensity="mad" \| float \| None` (on `get_raw_peaks`) | `noise=…` (same as above) |
  | `ms1_filter=((350.0, 0.7), (1200.0, 1.4))` | `exclude=ChargeStateRegion()` (defaults to that line) |
  | `centroid=CentroidConfig(mz_tolerance=10)` | `centroid=MergePeaksCentroider(mz_tolerance=10)` |
  | post-centroid `noise_filter` on `get_centroided_spectrum` | **dropped** — chain filters via `noise=` (pre-centroid) instead |
  | `Frame.centroid(mz_tolerance=10, ...)` flat kwargs | `Frame.centroid(centroid=MergePeaksCentroider(mz_tolerance=10, ...))` |
- **`DiaWindow.centroid()` / `PrmTransition.centroid()` now honor `scan_num_begin/end`** — previously they centroided the whole parent frame. Output will differ for these classes. MS1 (`Frame.centroid()`) is unaffected.
- **`apps/_im_filter.py` removed.** The vertical-noise filter algorithm is now canonical in `tdfpy.noise.structural`. The timsTOF viewer uses `VerticalNoiseFilter.run(..., diagnostics=True)`.
- **`VerticalNoiseFilter` / `WatershedCentroider` field names normalized.** Every Chebyshev half-extent on the scan or TOF-index axis now follows `<purpose>_<axis>_half_width` (`mz_idx_half_width`, `attach_scan_half_width`, `smooth_scan_half_width`, `attach_mz_idx_half_width`, `smooth_mz_idx_half_width`). Streak length / gap fields renamed to `min_streak_scans` / `max_gap_scans` / `min_streak_intensity`. `min_centroid_total` renamed to `min_centroid_intensity`. **Breaking** for any code that constructed these dataclasses by keyword.
- **`VerticalNoiseFilter` defaults shifted.** `mz_idx_half_width` now `3` (was `2`), `min_streak_intensity` now `50.0` (was `0.0`), `num_iterations` now `2` (was `1`). Pass explicit values to keep the previous behaviour.
- **`WatershedCentroider` defaults shifted.** Box smoothing is now on by default — `smooth_scan_half_width=5`, `smooth_mz_idx_half_width=3` (previously `0`, off). `max_mz_idx_from_seed` now defaults to `10` (previously `None`, unbounded). Pass `smooth_scan_half_width=0` and `max_mz_idx_from_seed=None` to disable.

### Removed

- **`tdfpy.noise.estimate_noise_level`** (single-file module). Replaced by the `tdfpy.noise` subpackage's `IntensityThreshold` subclasses + `coerce_filters`. The five string-method names (`"mad"`, `"percentile"`, `"histogram"`, `"baseline"`, `"iterative_median"`) still work as shorthand wherever `noise=` is accepted.
- Post-centroid noise filtering on `get_centroided_spectrum` — noise filters now run pre-centroid via `noise=`, where they more usefully suppress satellites before the centroider sees them.
- **Convolution-style smoothing.** The old expand-and-aggregate `smooth()` op and the `im_smoothing_window` / `mz_smoothing_window` kwargs on `get_raw_peaks` / `get_centroided_spectrum` / `Frame.raw_peaks()` / `Frame.centroid()` are gone — it created new positions whenever the window > 1, ballooning the point count. It is replaced by the position-preserving box-sum/mean `smooth` / `box_smooth` ops (see Added).
- **`VerticalNoiseFilter.min_window_intensity`** field. Was a per-scan summed-intensity floor inside the column window — confusingly named and rarely tuned (defaulted to 0). The `min_streak_intensity` total-intensity floor is the kept knob.
- **Standalone tuning dashboards** (`apps/im_feature_filter_dashboard.py`, `apps/merged_frames_dashboard.py`, `apps/raw_spectrum_dashboard.py`, `apps/raw_ms2_dashboard.py`). Their algorithms graduated into the package (`smooth` / `box_smooth`, `HorizontalHaloFilter`, `VerticalNoiseFilter`, `WatershedCentroider`). The multi-page `apps/timstof_viewer/` app is the single remaining dev tool and now calls those package APIs directly. `apps/ALGORITHM.md` is retained as the algorithm reference.

### Fixed

- DIA / PRM centroiding now scopes to the isolation window's scan range. Previously every `DiaWindow.centroid()` and `PrmTransition.centroid()` call read the whole parent frame.

## [1.2.0]

### Added
- `viz` module with `plot_centroiding()` for visual inspection of centroiding quality (2x2 panel: raw peaks, centroids, noise-rejected, 1D spectrum comparison).
- `plot_centroiding` exported from the top-level `tdfpy` namespace.
- Example DDA and PRM datasets under `tests/data/`.

### Changed
- Centroiding now uses dynamic IM region growing instead of a fixed-radius tolerance, improving peak grouping for adjacent ion mobility peaks.
- Default `im_tolerance` changed from `0.05` to `0.1` across all centroiding functions and `centroid()` methods.

### Fixed
- Centroiding edge cases where floating-point precision caused peaks at the exact tolerance boundary to be excluded.
- `timsdata.dll` now included in wheel artifacts for Windows support.
- Validated SQL table names in `convert_table_to_df()` against `TableNames` enum.
- Replaced `assert` with explicit `ValueError` in centroiding data integrity check.
- Narrowed overly broad `except Exception` in Numba fallback paths.
- Improved error message for unsupported platforms in `timsdata.py`.
- Added minimum version bounds (`>=2.0`) for numpy and pandas dependencies.

## [1.1.0]

### Added
- PRM (Parallel Reaction Monitoring) acquisition mode support: new `PRM` reader class, `PrmTarget`, `PrmTransition`, and `PRMMs1Frame` data elements, and `PrmTargetLookup` / `PrmTransitionLookup` lookup tables.
- Comprehensive DIA acquisition mode support: `DIAMs1Frame`, `DiaWindow`, and `DiaWindowGroup` data elements, with `DIA` reader exposing per-window MS1/MS2 access.
- `slice_d_folder` utility (`tdfpy.slicer`) for extracting a frame-range subset of a Bruker `.d` folder into a new `.d` folder, including the `FrameProperties` table.
- Example DIA dataset under `tests/data/example_dia.d/` and tests covering DIA, PRM, and slicer behavior (`tests/test_dia.py`, `tests/test_prm.py`, `tests/test_slicer.py`).
- Documentation pages `docs/api/prm.md` and `docs/utilities.md`, plus expanded `docs/api/centroiding.md`, `docs/api/lookup.md`, `docs/getting-started.md`, and `README.md`.

### Changed
- `slice_d_folder` now overwrites an existing destination directory rather than failing.

## [1.0.2]

### Fixed
- `libtimsdata.so` is now committed to git and negated in `.gitignore` so it is present during CI checkout and correctly included in the PyPI wheel.
- Added wheel content check in CI to assert both `libtimsdata.so` and `timsdata.dll` are present in every built wheel.
- `metadata` property was incorrectly loading `CalibrationInfo` instead of `GlobalMetadata`. The `calibration` property was also missing the key-indexed Series transformation.
- Suppressed `ty` `unresolved-import` diagnostic for optional `numba` dependency.

### Added
- Unit tests for `constants.py` (`PROTON_MASS`, `TableNames`), `noise.py` (all five `estimate_noise_level` strategies), `elems.py` (`MsMsType`, `Polarity.from_str`, `DiaWindowGroup` properties), and `centroiding.py` (`calculate_nmass`, `batch_iterator`).
- `test_metadata.py` with 62 tests covering `MetaData` and `Calibration` properties, using a single module-scoped `DDA` fixture for fast execution.

### Changed
- `test_metadata.py` refactored to share a single `DDA` instance across all 62 tests (module-scoped fixture) instead of opening a new connection per test.
- `just test-cov` now excludes `test_docs.py` from coverage measurement.
- README expanded with overview, quick-start examples, lookup/query usage, and centroiding parameter documentation.

## [1.0.1]

### Fixed
- `libtimsdata.so` (Linux Bruker native library) was missing from the PyPI wheel due to a `*.so` entry in `.gitignore`. Fixed by declaring it as a hatchling build artifact.

## [1.0.0]

### Added
- New high-level object-oriented API for interacting with TDF data (`DDA`, `DIA`, `PRM` classes)
- `reader.py` module containing the new class hierarchy
- Support for extracting Precursor and PASEF MS/MS data via object properties
- `get_centroided_spectrum` function returning high-performance 2D numpy arrays

### Changed
- **BREAKING**: `merge_peaks` now returns a `numpy.ndarray` of shape (N, 3) (mz, intensity, mobility) instead of a list of `Peak` objects.
- **BREAKING**: Refactored spectrum extraction to return pure numpy arrays instead of `Ms1Spectrum` objects for improved performance.
- `Ms1Spectrum` and `Peak` NamedTuples are replaced by raw numpy array access in the high-level API.
- Replaced Rust extension (`_tdfpy_rust`) with Numba JIT-compiled centroiding backend. No Rust toolchain required.
- `merge_peaks()` and `get_centroided_spectrum()` parameter `use_rust` renamed to `use_numba`.

## [0.3.0]
- Rust backend for centroiding (11x faster)
- uv / ty / ruff
- python 3.11 +
- namesspace (import tdfpy as td)

## [0.2.0]

### Added
- High-level API with `Peak` and `Ms1Spectrum` NamedTuples
- `get_centroided_ms1_spectrum()` and `get_centroided_ms1_spectra()` functions
- `merge_peaks()` for peak centroiding with m/z and ion mobility tolerances
- Noise filtering module (`noise.py`) with `estimate_noise_level()` function
- CCS support via `ion_mobility_type` parameter ("ook0" or "ccs")
- Type annotations throughout (Python 3.8+)
- Test suite with test data included
- Modern build system using `pyproject.toml` and `uv`
- Logging support

### Changed
- Migrated to src-based layout
- Generator-based API for memory efficiency
- High-level API returns retention time in minutes
- Relaxed dependency version requirements

## [0.1.7]

### Added
- PRM (Parallel Reaction Monitoring) related database tables
- `is_dda` and `is_prm` properties to distinguish acquisition modes
- GitHub Actions workflows for pytest and pylint

## [0.1.6]

### Changed
- Updated numpy and pandas version requirements

### Removed
- Unicode import from numpy (deprecated)

## [0.1.3]

### Added
- Logging support throughout the package
- Test data moved into repository for easier testing
- Updated numpy and pandas dependencies

## [0.1.2]

### Added
- Context manager support (`timsdata_connect()`) for automatic resource cleanup
- `with` statement support for `TimsData` class

## [0.1.0]

Initial release with basic functionality.

### Added
- `TimsData` class for low-level access to Bruker `.tdf` and `.tdf_bin` files
- `PandasTdf` class for DataFrame interface to SQLite metadata
- ctypes bindings to Bruker's native libraries
- Cross-platform support (Windows DLL, Linux SO)
- Basic reading of frames, scans, and PASEF MS/MS data
