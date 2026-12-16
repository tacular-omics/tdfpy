# Slicing .d folders

## `slice_d_folder` — Extracting a time range from a `.d` folder

`slice_d_folder` creates a smaller, self-contained `.d` folder from an existing one by keeping
only a contiguous range of frames. The output is a fully valid Bruker `.d` folder: both the
SQLite metadata (`analysis.tdf`) and the binary scan data (`analysis.tdf_bin`) are rebuilt so
that downstream tools — including tdfpy's own readers — can open the result directly.

This is useful for:

- Creating small test datasets from a large acquisition
- Isolating a chromatographic peak or retention time window for focused analysis
- Reducing file size before sharing or archiving

### What gets filtered

The slicer keeps all frames whose `Id` falls within `[frame_start, frame_end]` (inclusive,
1-based) and removes everything else:

| Table | Behaviour |
|---|---|
| `Frames` | Rows outside the range are deleted |
| `PasefFrameMsMsInfo` | Rows referencing deleted frames are deleted |
| `DiaFrameMsMsInfo` | Rows referencing deleted frames are deleted |
| `PrmFrameMsMsInfo` | Rows referencing deleted frames are deleted |
| `Precursors` | Removed when the parent frame is deleted, or when any of their PASEF MS/MS frames is outside the range (with a warning giving the count) |
| PASEF MS/MS `Frames` | A frame in the range whose precursors all came from an MS1 frame before the range is deleted too (it would have no `PasefFrameMsMsInfo` rows left) |
| `DiaFrameMsMsWindows` | Orphaned window groups are removed |
| `Segments` | Clipped to the kept frames: `FirstFrame`/`LastFrame` are clamped, segments outside are deleted |
| `analysis.tdf_bin` | Rebuilt from scratch — only kept frames' blobs are written |

Frame IDs are not renumbered. For a DDA slice, a PASEF MS/MS frame is dropped whenever every
one of its precursors was detected in an MS1 frame outside the range, because the DDA reader
reaches MS/MS data only through a precursor and a precursor needs its parent MS1 frame. The
slicer logs how many it removed, listing up to the first ten.

**Starting the range on an MS1 frame does not avoid it.** The MS/MS frames that follow an MS1
frame are not all its own. On `tests/data/example_dda.d`, 64 of the 65 MS1 frames are followed
by ten PASEF MS/MS frames, and the first five of those ten carry precursors detected in the
*previous* MS1 frame. The exception is frame 1, which has no previous MS1 frame and is followed
by five MS/MS frames, all its own.

So `18..40`, `29..62` and `7..40` each start on an MS1 frame and each still drops five MS/MS
frames: 19-23 belong to MS1 frame 7, 30-34 to frame 18, and 8-12 to frame 1.

A DDA precursor is also dropped when its PASEF MS/MS frames are not all inside the range, so that
no kept precursor has only part of its MS/MS data; the slicer logs a warning with the count and
up to the first ten IDs. On `tests/data/example_dda.d`, `1..20` drops five precursors this way
(53, 57, 58, 59 and 60, each with an MS/MS frame after frame 20) and `1..40` drops six. No
MS/MS frame was dropped by this in either slice, since each kept frame still has other
precursors.

To keep a given MS/MS frame, the range must include its precursors' parent MS1 frame, which for
those lead-in frames is the MS1 frame before the one they follow: `1..40` drops nothing, while
`19..40` drops 15 of its 20 MS/MS frames.

The `TimsId` offsets in the `Frames` table are updated to point to the correct positions in
the new binary file, so the output can be opened immediately with `DDA`, `DIA`, `PRM`, or
any Bruker-compatible tool.

!!! note "Frame IDs vs retention time"
    `frame_start` and `frame_end` are raw frame IDs (the `Id` column in the `Frames` table),
    not retention times. If you need to slice by time, open the `.d` folder first and look up
    frame IDs using `dda.ms1` or `dia.ms1`.

### Basic usage

```python
from tdfpy import slice_d_folder

out = slice_d_folder(
    source_dir="experiment.d",
    dest_dir="experiment_slice.d",
    frame_start=100,
    frame_end=300,
)
print(out)  # experiment_slice.d (a pathlib.Path)
```

The destination directory is created automatically. If it already exists, `slice_d_folder`
raises `FileExistsError` and leaves the existing data untouched. Choose a new destination
or remove the existing directory yourself before calling the function.

### Slicing by retention time

Open the source file first to map retention time to frame IDs:

```python
from tdfpy import DDA, slice_d_folder

with DDA("experiment.d") as dda:
    # Find frames within a retention time window (seconds)
    rt_min, rt_max = 600.0, 900.0  # 10 – 15 min
    frame_ids = [
        frame.frame_id
        for frame in dda.ms1
        if rt_min <= frame.rt <= rt_max
    ]

first_frame = min(frame_ids)
last_frame = max(frame_ids)

slice_d_folder(
    source_dir="experiment.d",
    dest_dir="experiment_10to15min.d",
    frame_start=first_frame,
    frame_end=last_frame,
)
```

### Opening the result

The sliced folder can be opened with any tdfpy reader exactly like the original:

```python
from tdfpy import DDA

with DDA("experiment_slice.d") as dda:
    for frame in dda.ms1:
        peaks = frame.centroid()
        print(frame.frame_id, len(peaks))
```

::: tdfpy.slice_d_folder
