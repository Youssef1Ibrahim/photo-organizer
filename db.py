"""SQLite storage for the Intelligent Photo Organizer.

Tables: photos (with resolution/aspect/EXIF date/place/dominant color),
tags, persons, faces. Everything is plain sqlite3 from the standard library.
"""
import os
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  filename TEXT NOT NULL,
  orig_name TEXT,
  width INTEGER, height INTEGER,
  aspect TEXT,
  size INTEGER,
  taken_at TEXT,
  place TEXT,
  color TEXT,
  imported_at REAL
);
CREATE TABLE IF NOT EXISTS tags (
  photo_id INTEGER NOT NULL,
  tag TEXT NOT NULL,
  PRIMARY KEY (photo_id, tag)
);
CREATE TABLE IF NOT EXISTS persons (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS faces (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  photo_id INTEGER NOT NULL,
  person_id INTEGER,
  x INTEGER, y INTEGER, w INTEGER, h INTEGER
);
"""


# What the app shows: the user's own text when set, otherwise the automatic value.
EFF_PLACE = "COALESCE(NULLIF(TRIM(p.custom_place), ''), p.place)"
EFF_EVENT = "COALESCE(NULLIF(TRIM(p.custom_event), ''), p.auto_event)"
SELECT_PHOTO = "p.*, %s AS eff_place, %s AS eff_event" % (EFF_PLACE, EFF_EVENT)


class Database:
    def __init__(self, path):
        # check_same_thread=False: the import runs in a background thread while
        # the UI thread reads. Python's sqlite3 is built in serialized mode, so
        # sharing one connection across those two threads is safe.
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        # older databases get the two user-editable columns without losing data
        have = {r[1] for r in self.conn.execute("PRAGMA table_info(photos)")}
        for col in ("custom_place", "custom_event", "auto_event", "date_source"):
            if col not in have:
                self.conn.execute("ALTER TABLE photos ADD COLUMN %s TEXT" % col)
        self.conn.commit()
        self.regroup_events()

    # ---------------- events ----------------

    EVENT_GAP_DAYS = 3      # photos taken within 3 days of each other = one event

    @staticmethod
    def _day(taken_at):
        import datetime
        try:
            return datetime.datetime.strptime(taken_at[:10], "%Y-%m-%d").date()
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _event_name(first, last):
        a, b = first.strftime("%d %b %Y").lstrip("0"), last.strftime("%d %b %Y").lstrip("0")
        if first == last:
            return a
        if (first.year, first.month) == (last.year, last.month):
            return "%d-%s" % (first.day, b)
        if first.year == last.year:
            return "%d %s - %s" % (first.day, first.strftime("%b"), b)
        return "%s - %s" % (a, b)

    def regroup_events(self):
        """Automatic events: photos taken close together in time share an event
        named by its dates, e.g. "12-14 Aug 2016". Photos whose date is only the
        file date (no camera date) go to "Undated photos"."""
        rows = self.conn.execute(
            "SELECT id, taken_at, date_source FROM photos").fetchall()
        dated, updates = [], []
        for r in rows:
            day = self._day(r["taken_at"])
            if day is None or r["date_source"] == "file":
                updates.append(("Undated photos", r["id"]))
            else:
                dated.append((r["taken_at"], day, r["id"]))
        dated.sort()
        group = []

        def flush():
            if group:
                name = self._event_name(group[0][1], group[-1][1])
                updates.extend((name, g[2]) for g in group)
        for item in dated:
            if group and (item[1] - group[-1][1]).days > self.EVENT_GAP_DAYS:
                flush()
                group = []
            group.append(item)
        flush()
        self.conn.executemany("UPDATE photos SET auto_event=? WHERE id=?", updates)
        self.conn.commit()

    # ---------------- photos ----------------

    def add_photo(self, **fields):
        fields.setdefault("imported_at", time.time())
        cols = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        cur = self.conn.execute(
            f"INSERT INTO photos ({cols}) VALUES ({marks})", list(fields.values()))
        self.conn.commit()
        self.regroup_events()
        return cur.lastrowid

    def photo(self, photo_id):
        return self.conn.execute(
            "SELECT %s FROM photos p WHERE p.id=?" % SELECT_PHOTO, (photo_id,)).fetchone()

    def set_place(self, photo_ids, text):
        """Custom place for photos; empty text goes back to the automatic one."""
        self._set_custom("custom_place", photo_ids, text)

    def set_event(self, photo_ids, text):
        """Custom event name for photos; empty text goes back to the automatic one."""
        self._set_custom("custom_event", photo_ids, text)

    def _set_custom(self, column, photo_ids, text):
        text = (text or "").strip() or None
        self.conn.executemany("UPDATE photos SET %s=? WHERE id=?" % column,
                              [(text, pid) for pid in photo_ids])
        self.conn.commit()

    def delete_photo(self, photo_id):
        self.conn.execute("DELETE FROM photos WHERE id=?", (photo_id,))
        self.conn.execute("DELETE FROM tags WHERE photo_id=?", (photo_id,))
        self.conn.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
        self.conn.commit()

    def photos(self, flt=None):
        """Photos matching a filter dict: person_id, tag, color, event, place, q."""
        flt = flt or {}
        sql = "SELECT DISTINCT %s FROM photos p" % SELECT_PHOTO
        where, args = [], []
        if flt.get("person_id"):
            sql += " JOIN faces f ON f.photo_id = p.id"
            where.append("f.person_id = ?")
            args.append(flt["person_id"])
        if flt.get("tag"):
            sql += " JOIN tags t ON t.photo_id = p.id"
            where.append("t.tag = ?")
            args.append(flt["tag"])
        if flt.get("color"):
            where.append("p.color = ?")
            args.append(flt["color"])
        if flt.get("place"):
            where.append(EFF_PLACE + " = ?")
            args.append(flt["place"])
        if flt.get("event"):
            where.append(EFF_EVENT + " = ?")
            args.append(flt["event"])
        if flt.get("q"):
            where.append(
                "(p.orig_name LIKE ? ESCAPE '\\'"
                " OR EXISTS (SELECT 1 FROM tags t2 WHERE t2.photo_id=p.id AND t2.tag LIKE ? ESCAPE '\\')"
                " OR EXISTS (SELECT 1 FROM faces f2 JOIN persons pe ON pe.id=f2.person_id"
                " WHERE f2.photo_id=p.id AND pe.name LIKE ? ESCAPE '\\')"
                " OR " + EFF_PLACE + " LIKE ? ESCAPE '\\'"
                " OR " + EFF_EVENT + " LIKE ? ESCAPE '\\' OR p.color LIKE ? ESCAPE '\\')")
            # % and _ are LIKE wildcards, so they are escaped to stay literal
            text = flt["q"].replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like = "%" + text + "%"
            args += [like, like, like, like, like, like]
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY p.taken_at DESC, p.id DESC"
        return self.conn.execute(sql, args).fetchall()

    # ---------------- tags ----------------

    def set_tags(self, photo_id, tags):
        self.conn.execute("DELETE FROM tags WHERE photo_id=?", (photo_id,))
        self.conn.executemany(
            "INSERT OR IGNORE INTO tags (photo_id, tag) VALUES (?, ?)",
            [(photo_id, t) for t in tags])
        self.conn.commit()

    def add_tag(self, photo_id, tag):
        self.conn.execute(
            "INSERT OR IGNORE INTO tags (photo_id, tag) VALUES (?, ?)",
            (photo_id, tag.strip().lower()))
        self.conn.commit()

    def remove_tag(self, photo_id, tag):
        self.conn.execute(
            "DELETE FROM tags WHERE photo_id=? AND tag=?", (photo_id, tag))
        self.conn.commit()

    def tags_of(self, photo_id):
        return [r[0] for r in self.conn.execute(
            "SELECT tag FROM tags WHERE photo_id=? ORDER BY tag", (photo_id,))]

    def tags_with_counts(self):
        return self.conn.execute(
            "SELECT tag, COUNT(*) c FROM tags GROUP BY tag ORDER BY c DESC, tag").fetchall()

    # ---------------- people / faces ----------------

    def get_or_create_person(self, name):
        name = name.strip()
        # NOCASE: "obama" and "Obama" are the same person
        row = self.conn.execute(
            "SELECT id FROM persons WHERE name=? COLLATE NOCASE", (name,)).fetchone()
        if row:
            return row[0]
        cur = self.conn.execute("INSERT INTO persons (name) VALUES (?)", (name,))
        self.conn.commit()
        self.regroup_events()
        return cur.lastrowid

    def rename_person(self, person_id, name):
        """Rename a person. False when the name is empty or already used."""
        name = (name or "").strip()
        if not name:
            return False
        row = self.conn.execute(
            "SELECT id FROM persons WHERE name=? COLLATE NOCASE AND id!=?",
            (name, person_id)).fetchone()
        if row:
            return False
        self.conn.execute("UPDATE persons SET name=? WHERE id=?", (name, person_id))
        self.conn.commit()
        return True

    def merge_persons(self, keep_id, drop_id):
        """Move every face of drop_id to keep_id, then delete the empty person."""
        if keep_id == drop_id:
            return
        self.conn.execute("UPDATE faces SET person_id=? WHERE person_id=?",
                          (keep_id, drop_id))
        self.conn.execute("DELETE FROM persons WHERE id=?", (drop_id,))
        self.conn.commit()

    def persons_with_counts(self):
        return self.conn.execute(
            "SELECT pe.id, pe.name, COUNT(f.id) c FROM persons pe"
            " JOIN faces f ON f.person_id = pe.id"
            " GROUP BY pe.id ORDER BY c DESC, pe.name").fetchall()

    def add_face(self, photo_id, box, person_id=None):
        cur = self.conn.execute(
            "INSERT INTO faces (photo_id, person_id, x, y, w, h) VALUES (?,?,?,?,?,?)",
            (photo_id, person_id, *box))
        self.conn.commit()
        self.regroup_events()
        return cur.lastrowid

    def clear_faces(self, photo_id):
        """Remove every face of a photo (used by the re-scan action)."""
        self.conn.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
        self.conn.commit()

    def assign_face(self, face_id, person_id):
        self.conn.execute("UPDATE faces SET person_id=? WHERE id=?", (person_id, face_id))
        self.conn.commit()

    def faces_of_photo(self, photo_id):
        return self.conn.execute(
            "SELECT f.*, pe.name FROM faces f LEFT JOIN persons pe ON pe.id=f.person_id"
            " WHERE f.photo_id=?", (photo_id,)).fetchall()

    def unknown_faces(self):
        return self.conn.execute(
            "SELECT f.*, p.filename FROM faces f JOIN photos p ON p.id=f.photo_id"
            " WHERE f.person_id IS NULL ORDER BY f.id").fetchall()

    def labeled_faces(self):
        return self.conn.execute(
            "SELECT f.*, p.filename FROM faces f JOIN photos p ON p.id=f.photo_id"
            " WHERE f.person_id IS NOT NULL").fetchall()

    def face(self, face_id):
        return self.conn.execute("SELECT * FROM faces WHERE id=?", (face_id,)).fetchone()

    # ---------------- albums / stats ----------------

    def counts_by(self, column):
        expr = {"place": EFF_PLACE}.get(column, "p." + column)
        return self.conn.execute(
            f"SELECT {expr} k, COUNT(*) c FROM photos p"
            f" WHERE {expr} IS NOT NULL AND {expr} != ''"
            f" GROUP BY k ORDER BY c DESC, k").fetchall()

    def events_with_counts(self):
        return self.conn.execute(
            f"SELECT {EFF_EVENT} k, COUNT(*) c FROM photos p"
            f" WHERE {EFF_EVENT} IS NOT NULL AND {EFF_EVENT} != ''"
            " GROUP BY k ORDER BY c DESC, k DESC").fetchall()

    def stats(self):
        photos = self.conn.execute("SELECT COUNT(*), COALESCE(SUM(size),0) FROM photos").fetchone()
        people = self.conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
        faces = self.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        tags = self.conn.execute("SELECT COUNT(DISTINCT tag) FROM tags").fetchone()[0]
        return {"photos": photos[0], "bytes": photos[1], "people": people,
                "faces": faces, "tags": tags}
