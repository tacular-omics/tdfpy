"""
Utility for slicing a Bruker timsTOF .d folder to a subset of frames.

Produces a smaller, valid .d folder containing only the specified frame range,
with a rebuilt binary file and filtered SQLite metadata.
"""

import logging
import shutil
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

from .errors import TdfpyError

__all__ = ["slice_d_folder"]

logger = logging.getLogger(__name__)

TDF_FILE = "analysis.tdf"
TDF_BIN_FILE = "analysis.tdf_bin"

# Tables that reference frame IDs and need filtering.
# Each entry is (table_name, column_name_referencing_frame_id).
_FRAME_DEPENDENT_TABLES = [
    ("FrameProperties", "Frame"),
    ("FrameMsMsInfo", "Frame"),
    ("CollisionEnergySweepingInfo", "Frame"),
    ("PasefFrameMsMsInfo", "Frame"),
    ("DiaFrameMsMsInfo", "Frame"),
    ("PrmFrameMsMsInfo", "Frame"),
    ("PrmFrameMeasurementMode", "Frame"),
]


def slice_d_folder(
    source_dir: str | Path,
    dest_dir: str | Path,
    frame_start: int,
    frame_end: int,
) -> Path:
    """Slice a .d folder to contain only frames in [frame_start, frame_end].

    Creates a new .d folder at ``dest_dir`` with a filtered SQLite database
    and a rebuilt binary file containing only the kept frames' data.

    Frame IDs are not renumbered, and ``Segments`` is clipped to the kept
    frames. A DDA precursor is kept only if its parent MS1 frame is in the
    range, so a PASEF MS/MS frame in the range whose precursors were all
    detected in an MS1 frame before it would be left without
    ``PasefFrameMsMsInfo`` rows; such frames are dropped, since the DDA
    reader can reach MS/MS data only through a precursor.

    A DDA precursor whose PASEF MS/MS rows are not all inside the range is
    dropped too, with a logged warning giving the count: keeping it would keep
    only part of its MS/MS data, so its merged spectrum would be silently
    partial. Slicing frames 1..20 of ``tests/data/example_dda.d`` drops five
    precursors this way.

    Args:
        source_dir: Path to the source .d folder.
        dest_dir: Path for the output .d folder (must not already exist).
        frame_start: First frame ID to keep (inclusive, 1-based).
        frame_end: Last frame ID to keep (inclusive, 1-based).

    Returns:
        The path to the created .d folder.

    Raises:
        FileNotFoundError: If the source .d folder is missing ``analysis.tdf``
            or ``analysis.tdf_bin``.
        FileExistsError: If ``dest_dir`` already exists. This function never
            overwrites or deletes pre-existing data.
        TdfpyError: If ``frame_start > frame_end``, if ``dest_dir`` resolves to
            the source folder or to a location inside it, if no frames fall in
            the requested range or none are left once the MS/MS frames above
            are dropped, if a kept frame has a NULL ``TimsId``, or if SQLite
            fails.

    Note:
        If writing fails part-way through, the partially written destination
        folder is removed before the error propagates, so a failed slice never
        leaves a corrupt .d folder behind.
    """
    source_dir = Path(source_dir)
    dest_dir = Path(dest_dir)

    _validate_inputs(source_dir, dest_dir, frame_start, frame_end)

    logger.info(
        "Slicing .d folder %s → %s, frames [%d, %d] (inclusive).",
        source_dir,
        dest_dir,
        frame_start,
        frame_end,
    )

    dest_dir.mkdir(parents=True)
    try:
        try:
            frame_ids = _write_slice(source_dir, dest_dir, frame_start, frame_end)
        except sqlite3.Error as exc:
            raise TdfpyError(f"SQLite error while slicing {source_dir / TDF_FILE}: {exc}") from exc
    except BaseException:
        # Never leave a half-written .d folder behind — it would look valid to
        # a reader but contain truncated binary data.
        logger.warning(
            "slice_d_folder: writing %s failed; removing the partial destination.",
            dest_dir,
        )
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise

    logger.info(
        "slice_d_folder: wrote %s (%d frames, binary rebuilt).",
        dest_dir,
        len(frame_ids),
    )
    return dest_dir


def _write_slice(source_dir: Path, dest_dir: Path, frame_start: int, frame_end: int) -> list[int]:
    """Populate an existing, empty ``dest_dir`` with the sliced .d contents.

    Returns the list of kept frame IDs.
    """
    # Step 1: Copy SQLite database and read original offsets before filtering.
    src_tdf = source_dir / TDF_FILE
    dst_tdf = dest_dir / TDF_FILE
    shutil.copy2(src_tdf, dst_tdf)

    with closing(sqlite3.connect(dst_tdf)) as conn, conn:
        # Read original offsets for frames we're keeping (before any DELETEs).
        rows = conn.execute(
            "SELECT Id, TimsId FROM Frames WHERE Id >= ? AND Id <= ? ORDER BY Id",
            (frame_start, frame_end),
        ).fetchall()

        if not rows:
            lo, hi = conn.execute("SELECT MIN(Id), MAX(Id) FROM Frames").fetchone()
            available = f"{lo}..{hi}" if lo is not None else "none (Frames table is empty)"
            raise TdfpyError(
                f"No frames in the requested range [{frame_start}, {frame_end}] (inclusive). Source .d folder has frame IDs {available}; frame IDs are 1-based."
            )

        null_offset_ids = [r[0] for r in rows if r[1] is None]
        if null_offset_ids:
            preview = ", ".join(str(i) for i in null_offset_ids[:10])
            if len(null_offset_ids) > 10:
                preview += ", …"
            raise TdfpyError(
                f"{len(null_offset_ids)} frame(s) in the requested range "
                f"[{frame_start}, {frame_end}] have a NULL TimsId and therefore "
                f"no binary blob to copy (frame IDs: {preview}). Slice a range "
                "that excludes them, or repair the source .d folder."
            )

        # Step 2: Filter SQLite tables. This can drop PASEF MS/MS frames whose precursors
        # all lie outside the slice, so the kept frames are read back afterwards.
        _filter_sqlite(conn, frame_start, frame_end)
        rows = conn.execute("SELECT Id, TimsId FROM Frames ORDER BY Id").fetchall()
        if not rows:
            raise TdfpyError(
                f"No frames are left in [{frame_start}, {frame_end}] (inclusive): every frame in the "
                "range is a PASEF MS/MS frame whose precursors were detected in an MS1 frame outside "
                "it. Widen the range to include those MS1 frames."
            )
        _clip_segments(conn, rows[0][0], rows[-1][0])

        frame_ids = [r[0] for r in rows]
        original_offsets = [r[1] for r in rows]

        logger.info(
            "slice_d_folder: keeping %d frames (IDs %d..%d).",
            len(frame_ids),
            frame_ids[0],
            frame_ids[-1],
        )

        # Step 3: Rebuild binary file with only kept frames.
        src_bin = source_dir / TDF_BIN_FILE
        dst_bin = dest_dir / TDF_BIN_FILE
        new_offsets = _rebuild_binary(src_bin, dst_bin, original_offsets)

        # Step 4: Update offsets in Frames table.
        conn.executemany(
            "UPDATE Frames SET TimsId = ? WHERE Id = ?",
            list(zip(new_offsets, frame_ids, strict=True)),
        )

    # VACUUM must run outside a transaction.
    with closing(sqlite3.connect(dst_tdf)) as conn:
        conn.execute("VACUUM")

    return frame_ids


def _validate_inputs(source_dir: Path, dest_dir: Path, frame_start: int, frame_end: int) -> None:
    if not (source_dir / TDF_FILE).exists():
        raise FileNotFoundError(f"{TDF_FILE} not found in {source_dir}")
    if not (source_dir / TDF_BIN_FILE).exists():
        raise FileNotFoundError(f"{TDF_BIN_FILE} not found in {source_dir}")
    if frame_start > frame_end:
        raise TdfpyError(f"frame_start ({frame_start}) must be <= frame_end ({frame_end})")

    resolved_source = source_dir.resolve()
    resolved_dest = dest_dir.resolve()
    if resolved_dest == resolved_source:
        raise TdfpyError(
            f"dest_dir ({dest_dir}) resolves to the source .d folder ({source_dir}). Slicing in place is not supported; choose a different destination."
        )
    if resolved_source in resolved_dest.parents:
        raise TdfpyError(f"dest_dir ({dest_dir}) resolves to a location inside the source .d folder ({source_dir}). Choose a destination outside the source.")
    if dest_dir.exists():
        raise FileExistsError(
            f"dest_dir ({dest_dir}) already exists. slice_d_folder never overwrites an existing path; remove it first or choose another destination."
        )


def _rebuild_binary(src_bin: Path, dst_bin: Path, original_offsets: list[int]) -> list[int]:
    """Copy only the kept frames' blobs to a new binary file.

    Returns the list of new offsets corresponding to each kept frame.
    """
    new_offsets: list[int] = []

    with open(src_bin, "rb") as src, open(dst_bin, "wb") as dst:
        for offset in original_offsets:
            src.seek(offset)

            # Read byte_count (total blob size including this 4-byte field).
            header = src.read(4)
            if len(header) < 4:
                raise OSError(f"Failed to read blob header at offset {offset}")
            (byte_count,) = struct.unpack("<I", header)

            # Read remaining bytes (scan_count + compressed data).
            remaining = byte_count - 4
            if remaining < 0:
                raise OSError(f"Invalid byte_count {byte_count} at offset {offset}")
            blob_rest = src.read(remaining)
            if len(blob_rest) < remaining:
                raise OSError(f"Truncated blob at offset {offset}: expected {remaining} bytes, got {len(blob_rest)}")

            new_offsets.append(dst.tell())
            dst.write(header)
            dst.write(blob_rest)

    return new_offsets


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row[0] > 0


def _filter_sqlite(conn: sqlite3.Connection, frame_start: int, frame_end: int) -> None:
    """Delete rows outside the kept frame range from all relevant tables."""
    # Delete from Frames.
    conn.execute(
        "DELETE FROM Frames WHERE Id < ? OR Id > ?",
        (frame_start, frame_end),
    )

    # Precursors with PASEF MS/MS rows outside the slice, read before those rows are deleted.
    # Keeping one would keep only part of its MS/MS data, so its merged spectrum would be
    # silently partial; it is dropped below instead.
    straddling: set[int] = set()
    if _table_exists(conn, "PasefFrameMsMsInfo"):
        straddling = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT Precursor FROM PasefFrameMsMsInfo WHERE Frame < ? OR Frame > ?",
                (frame_start, frame_end),
            )
        }

    # Delete from tables that directly reference Frame IDs.
    for table, col in _FRAME_DEPENDENT_TABLES:
        if _table_exists(conn, table):
            conn.execute(
                f"DELETE FROM {table} WHERE {col} < ? OR {col} > ?",
                (frame_start, frame_end),
            )

    # PASEF MS/MS frames that carry PasefFrameMsMsInfo rows before the precursor cleanup.
    pasef_frames: set[int] = set()
    if _table_exists(conn, "PasefFrameMsMsInfo"):
        pasef_frames = {r[0] for r in conn.execute("SELECT DISTINCT Frame FROM PasefFrameMsMsInfo")}

    # Delete orphaned Precursors (Parent frame no longer exists).
    if _table_exists(conn, "Precursors"):
        conn.execute(
            "DELETE FROM Precursors WHERE Parent < ? OR Parent > ?",
            (frame_start, frame_end),
        )
        # Also clean up PasefFrameMsMsInfo rows referencing deleted precursors.
        if _table_exists(conn, "PasefFrameMsMsInfo"):
            conn.execute(
                "DELETE FROM PasefFrameMsMsInfo WHERE Precursor NOT IN (SELECT Id FROM Precursors)",
            )
            # Remove precursors whose MS/MS frames were all outside the slice.
            conn.execute(
                "DELETE FROM Precursors WHERE NOT EXISTS (SELECT 1 FROM PasefFrameMsMsInfo WHERE Precursor = Precursors.Id)",
            )
            # Remove precursors whose MS/MS frames are only partly inside the slice.
            partial = sorted(straddling & {r[0] for r in conn.execute("SELECT Id FROM Precursors")})
            if partial:
                logger.warning(
                    "slice_d_folder: dropping %d precursor(s) whose PASEF MS/MS frames are not all in [%d, %d] (e.g. %s); "
                    "keeping them would keep only part of their MS/MS data.",
                    len(partial),
                    frame_start,
                    frame_end,
                    partial[:10],
                )
                conn.executemany("DELETE FROM PasefFrameMsMsInfo WHERE Precursor = ?", [(i,) for i in partial])
                conn.executemany("DELETE FROM Precursors WHERE Id = ?", [(i,) for i in partial])

    # A PASEF MS/MS frame whose rows all went with their precursors (parent MS1 frame outside
    # the slice, or MS/MS frames only partly inside it) can no longer be read: the DDA reader reaches MS/MS data only through
    # precursors. Drop the frame rather than keep it without its PasefFrameMsMsInfo rows.
    if pasef_frames:
        orphaned = sorted(pasef_frames - {r[0] for r in conn.execute("SELECT DISTINCT Frame FROM PasefFrameMsMsInfo")})
        if orphaned:
            logger.info(
                "slice_d_folder: dropping %d PASEF MS/MS frame(s) whose precursors were all dropped (e.g. %s).",
                len(orphaned),
                orphaned[:10],
            )
            placeholders = ",".join("?" * len(orphaned))
            conn.execute(f"DELETE FROM Frames WHERE Id IN ({placeholders})", orphaned)
            for table, col in _FRAME_DEPENDENT_TABLES:
                if _table_exists(conn, table):
                    conn.execute(f"DELETE FROM {table} WHERE {col} IN ({placeholders})", orphaned)

    # Delete orphaned DIA windows.
    if _table_exists(conn, "DiaFrameMsMsWindows") and _table_exists(conn, "DiaFrameMsMsInfo"):
        conn.execute(
            "DELETE FROM DiaFrameMsMsWindows WHERE WindowGroup NOT IN (SELECT DISTINCT WindowGroup FROM DiaFrameMsMsInfo)",
        )


def _clip_segments(conn: sqlite3.Connection, first_frame: int, last_frame: int) -> None:
    """Clip ``Segments`` to the kept frames ``[first_frame, last_frame]``.

    A segment that ends before or starts after the kept frames is deleted; one that overlaps
    them gets ``FirstFrame``/``LastFrame`` clamped to the kept range.
    """
    if not _table_exists(conn, "Segments"):
        return
    conn.execute(
        "DELETE FROM Segments WHERE LastFrame < ? OR FirstFrame > ?",
        (first_frame, last_frame),
    )
    conn.execute(
        "UPDATE Segments SET FirstFrame = MAX(FirstFrame, ?), LastFrame = MIN(LastFrame, ?)",
        (first_frame, last_frame),
    )
