from __future__ import annotations

import os
import sqlite3
import hashlib
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from astropy.io import fits

# Reuse your FITSImage class from the prompt
# from your_module import FITSImage

PathLike = Union[str, os.PathLike]
HeaderFilter = Dict[str, Union[str, int, float, Tuple[str, Union[str, int, float]], Tuple[str, float, float]]]


@dataclass(frozen=True)
class IndexedHDU:
    file_id: int
    path: str
    hdu_index: int
    shape: Optional[str]  # stored "H,W[,C]" string or None
    bitpix: Optional[int]


class fits_filesystem:
    """
    Index and retrieve FITS files via a SQLite catalog.

    Schema (tables)
    ---------------
    files(
        id INTEGER PRIMARY KEY,
        path TEXT UNIQUE NOT NULL,
        size INTEGER NOT NULL,
        mtime REAL NOT NULL,
        sha256 TEXT NOT NULL,
        added_at REAL NOT NULL
    )

    hdus(
        id INTEGER PRIMARY KEY,
        file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
        hdu_index INTEGER NOT NULL,
        is_image INTEGER NOT NULL,         -- 0/1
        bitpix INTEGER,                    -- from header if present
        naxis  INTEGER,                    -- number of axes
        shape  TEXT,                       -- e.g., "2048,2048"
        UNIQUE(file_id, hdu_index)
    )

    headers(
        id INTEGER PRIMARY KEY,
        hdu_id INTEGER NOT NULL REFERENCES hdus(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,              -- order inside header
        key TEXT NOT NULL,                 -- FITS keyword (can repeat in FITS; we keep seq)
        value_str TEXT,                    -- textual representation
        value_num REAL,                    -- numeric coercion (NULL if not numeric)
        comment TEXT
    )
    Indexes:
      - headers(key)
      - headers(key, value_str)
      - headers(key, value_num)
      - files(sha256)
    """

    # -------------------- Construction --------------------

    def __init__(self, db_path: PathLike):
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self._ensure_schema()

    @classmethod
    def from_existing(cls, db_path: PathLike) -> "fits_filesystem":
        """
        Open an existing SQLite catalog (no indexing).
        """
        return cls(db_path)

    # -------------------- Schema --------------------

    def _ensure_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS files(
              id       INTEGER PRIMARY KEY,
              path     TEXT UNIQUE NOT NULL,
              size     INTEGER NOT NULL,
              mtime    REAL    NOT NULL,
              sha256   TEXT    NOT NULL,
              added_at REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS hdus(
              id        INTEGER PRIMARY KEY,
              file_id   INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
              hdu_index INTEGER NOT NULL,
              is_image  INTEGER NOT NULL,
              bitpix    INTEGER,
              naxis     INTEGER,
              shape     TEXT,
              UNIQUE(file_id, hdu_index)
            );

            CREATE TABLE IF NOT EXISTS headers(
              id        INTEGER PRIMARY KEY,
              hdu_id    INTEGER NOT NULL REFERENCES hdus(id) ON DELETE CASCADE,
              seq       INTEGER NOT NULL,
              key       TEXT    NOT NULL,
              value_str TEXT,
              value_num REAL,
              comment   TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_headers_key            ON headers(key);
            CREATE INDEX IF NOT EXISTS idx_headers_key_valstr     ON headers(key, value_str);
            CREATE INDEX IF NOT EXISTS idx_headers_key_valnum     ON headers(key, value_num);
            CREATE INDEX IF NOT EXISTS idx_files_sha256           ON files(sha256);
            """
        )
        self.conn.commit()

    # -------------------- Indexing --------------------

    def index_root(
        self,
        root: PathLike,
        *,
        exts: Tuple[str, ...] = (".fits", ".fit", ".fts"),
        follow_symlinks: bool = False,
        rehash_existing: bool = False,
        verbose: bool = True,
    ) -> int:
        """
        Recursively index FITS files under `root`.

        Parameters
        ----------
        exts : allowed filename extensions (case-insensitive)
        follow_symlinks : whether to follow directory symlinks
        rehash_existing : if False, skips files already present (by exact path);
                          if True, re-reads and updates metadata/hash/headers
        Returns
        -------
        Number of newly indexed files.
        """
        root = str(root)
        n_new = 0
        t0 = time.time()
        with self.conn:
            for dirpath, dirnames, filenames in os.walk(root, followlinks=follow_symlinks):
                for name in filenames:
                    if not name.lower().endswith(exts):
                        continue
                    path = os.path.abspath(os.path.join(dirpath, name))
                    try:
                        n_new += self._index_file(path, rehash_existing=rehash_existing)
                        if verbose and (n_new % 25 == 0):
                            print(f"[fits_fs] indexed {n_new} files...")
                    except Exception as e:
                        # Keep walking even if one file fails
                        print(f"[fits_fs] WARNING: failed to index {path}: {e}")
        if verbose:
            dt = time.time() - t0
            print(f"[fits_fs] Done. {n_new} new files in {dt:.1f}s")
        return n_new

    def _index_file(self, path: str, *, rehash_existing: bool) -> int:
        cur = self.conn.cursor()
        st = os.stat(path)
        size = int(st.st_size)
        mtime = float(st.st_mtime)

        # If exists and !rehash, skip
        row = cur.execute("SELECT id, size, mtime, sha256 FROM files WHERE path = ?", (path,)).fetchone()
        if row and not rehash_existing:
            return 0

        sha256 = self._sha256(path)

        if row:
            file_id = row[0]
            # wipe existing hdus/headers (cascade if we delete and reinsert)
            cur.execute("DELETE FROM files WHERE id = ?", (file_id,))
            self.conn.commit()

        # Insert file row
        cur.execute(
            "INSERT INTO files(path, size, mtime, sha256, added_at) VALUES(?,?,?,?,?)",
            (path, size, mtime, sha256, time.time()),
        )
        file_id = int(cur.lastrowid)

        # Read FITS; store per-HDU + headers
        with fits.open(path, memmap=False) as hdul:
            for hdu_idx, hdu in enumerate(hdul):
                is_image = int(getattr(hdu, "data", None) is not None)
                bitpix = int(hdu.header.get("BITPIX")) if "BITPIX" in hdu.header else None
                naxis = int(hdu.header.get("NAXIS")) if "NAXIS" in hdu.header else None
                shape_txt = None
                if is_image:
                    # store as comma-separated dims (row-major)
                    try:
                        shape_txt = ",".join(str(x) for x in np.array(hdu.data).shape)
                    except Exception:
                        shape_txt = None

                cur.execute(
                    "INSERT INTO hdus(file_id, hdu_index, is_image, bitpix, naxis, shape) VALUES(?,?,?,?,?,?)",
                    (file_id, hdu_idx, is_image, bitpix, naxis, shape_txt),
                )
                hdu_id = int(cur.lastrowid)

                # headers table: store every card with sequence and dual representations
                seq = 0
                for card in hdu.header.cards:
                    key = str(card.keyword)
                    val = card.value
                    cmt = card.comment
                    # String
                    vstr = None
                    vnum = None
                    try:
                        vstr = None if val is None else str(val)
                    except Exception:
                        vstr = repr(val)
                    # Numeric
                    try:
                        if isinstance(val, (int, float)) and np.isfinite(val):
                            vnum = float(val)
                        else:
                            # Try numeric coercion for strings like '123.4'
                            if isinstance(val, str):
                                vnum = float(val)
                    except Exception:
                        vnum = None

                    cur.execute(
                        "INSERT INTO headers(hdu_id, seq, key, value_str, value_num, comment) VALUES(?,?,?,?,?,?)",
                        (hdu_id, seq, key, vstr, vnum, cmt),
                    )
                    seq += 1

        return 1

    @staticmethod
    def _sha256(path: str, blocksize: int = 1 << 20) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                b = f.read(blocksize)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()

    # -------------------- Query helpers --------------------

    def _build_where_from_filters(
        self,
        filters: HeaderFilter,
        *,
        use_numeric_when_possible: bool = True,
        conj: str = "AND",
    ) -> Tuple[str, List[Union[str, float, int]]]:
        """
        Convert a user-friendly filter dict into a SQL WHERE for headers+hdus+files join.

        filters examples:
            {"FILTER": "R", "EXPTIME": (">=", 30)}
            {"MJD": ("between", 59000.0, 59010.0)}
            {"OBJECT": ("like", "M%")}
        """
        clauses: List[str] = []
        params: List[Union[str, float, int]] = []

        for key, spec in filters.items():
            # normalize operator/value
            if isinstance(spec, tuple):
                op = spec[0].lower()
                if op in ("between", "btw"):
                    low, high = spec[1], spec[2]
                    if use_numeric_when_possible and isinstance(low, (int, float)) and isinstance(high, (int, float)):
                        clauses.append("(h.key = ? AND h.value_num BETWEEN ? AND ?)")
                        params.extend([key, float(low), float(high)])
                    else:
                        clauses.append("(h.key = ? AND h.value_str >= ? AND h.value_str <= ?)")
                        params.extend([key, str(low), str(high)])
                elif op in (">", ">=", "<", "<=", "=", "==", "!="):
                    val = spec[1]
                    if use_numeric_when_possible and isinstance(val, (int, float)):
                        # numeric compare
                        sql_op = "=" if op == "==" else op
                        clauses.append(f"(h.key = ? AND h.value_num {sql_op} ?)")
                        params.extend([key, float(val)])
                    else:
                        sql_op = "=" if op in ("=", "==") else op
                        # SQLite string compare supported for =/!=; for >,< it's lexical
                        clauses.append(f"(h.key = ? AND h.value_str {sql_op} ?)")
                        params.extend([key, str(val)])
                elif op == "like":
                    val = str(spec[1])
                    clauses.append("(h.key = ? AND h.value_str LIKE ?)")
                    params.extend([key, val])
                else:
                    raise ValueError(f"Unsupported operator in filter: {spec}")
            else:
                # equality
                if isinstance(spec, (int, float)) and use_numeric_when_possible:
                    clauses.append("(h.key = ? AND h.value_num = ?)")
                    params.extend([key, float(spec)])
                else:
                    clauses.append("(h.key = ? AND h.value_str = ?)")
                    params.extend([key, str(spec)])

        where = f" {conj} ".join(clauses) if clauses else "1"
        return where, params

    def find_images(
        self,
        filters: Optional[HeaderFilter] = None,
        *,
        restrict_to_images: bool = True,
        limit: Optional[int] = None,
        order_by: Optional[str] = None,
    ) -> List[IndexedHDU]:
        """
        Find HDUs (typically images) whose headers satisfy all given filters.

        Returns a list of (file_id, path, hdu_index, shape, bitpix).

        Examples
        --------
        fs.find_images({"FILTER": "R", "EXPTIME": (">=", 30)})
        fs.find_images({"MJD": ("between", 59000.0, 59010.0)})
        fs.find_images({"OBJECT": ("like", "M%")})
        """
        if filters is None:
            filters = {}
        where, params = self._build_where_from_filters(filters)

        # Base SQL: inner join headers that match ALL filters -> group by that HDU
        # Strategy: count matches per hdu_id; require == len(filters)
        need = max(1, len(filters))
        img_clause = "AND d.is_image = 1" if restrict_to_images else ""
        order_clause = f" ORDER BY {order_by} " if order_by else ""

        sql = f"""
        WITH matched AS (
            SELECT h.hdu_id
            FROM headers h
            WHERE {where}
        ),
        tallied AS (
            SELECT hdu_id, COUNT(*) AS hits
            FROM matched
            GROUP BY hdu_id
            HAVING hits >= ?
        )
        SELECT f.id, f.path, d.hdu_index, d.shape, d.bitpix
        FROM tallied t
        JOIN hdus d ON d.id = t.hdu_id
        JOIN files f ON f.id = d.file_id
        WHERE 1=1 {img_clause}
        {order_clause}
        """
        if limit is not None:
            sql += " LIMIT ?"
            params_final = [*params, need, limit]
        else:
            params_final = [*params, need]

        cur = self.conn.cursor()
        rows = cur.execute(sql, params_final).fetchall()
        return [IndexedHDU(file_id=r[0], path=r[1], hdu_index=r[2], shape=r[3], bitpix=r[4]) for r in rows]

    def raw_query(self, sql: str, params: Sequence = ()) -> List[sqlite3.Row]:
        """
        Escape hatch for custom SQL (returns rows with column access by index).
        NOTE: Use with care; prefer `find_images` when possible.
        """
        cur = self.conn.cursor()
        cur.execute("PRAGMA query_only = 1")  # guard against writes
        return cur.execute(sql, params).fetchall()

    # -------------------- Loaders (with hash verification) --------------------

    def _get_stored_hash(self, path: str) -> Optional[str]:
        cur = self.conn.cursor()
        row = cur.execute("SELECT sha256 FROM files WHERE path = ?", (path,)).fetchone()
        return row[0] if row else None

    def load_image_by_path(
        self,
        path: PathLike,
        *,
        hdu_index: Optional[int] = None,
        verify_hash: bool = True,
        prefer_float32: bool = True,
    ) -> FITSImage:
        """
        Load a FITSImage from a file path that exists in the catalog.
        If verify_hash=True, recomputes sha256 and compares to catalog.
        """
        path = os.path.abspath(str(path))
        if verify_hash:
            stored = self._get_stored_hash(path)
            if stored is None:
                raise FileNotFoundError(f"Path not indexed: {path}")
            current = self._sha256(path)
            if current != stored:
                raise ValueError(
                    f"Hash mismatch for {path}.\n"
                    f" catalog={stored}\n current={current}\n"
                    "Refuse to load: file has changed since indexing."
                )
        return FITSImage.from_file(path, ext=hdu_index, prefer_float32=prefer_float32)

    def load_images(
        self,
        results: Iterable[IndexedHDU],
        *,
        verify_hash: bool = True,
        prefer_float32: bool = True,
    ) -> List[FITSImage]:
        """
        Bulk load a list of query results as FITSImage objects (verifying file hash).
        """
        out: List[FITSImage] = []
        for item in results:
            out.append(
                self.load_image_by_path(
                    item.path, hdu_index=item.hdu_index, verify_hash=verify_hash, prefer_float32=prefer_float32
                )
            )
        return out

    # -------------------- Utilities --------------------

    def file_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])

    def hdu_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM hdus").fetchone()[0])

    def header_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM headers").fetchone()[0])

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
