"""Tkinter user interface for the Intelligent Photo Organizer.

Layout: a toolbar (import, search, slideshow), an albums sidebar
(People / Places / Events / Colors / Tags / Unknown faces), the photo
gallery grid, and a status bar.

Interactions: click a photo to select it, double-click to open the detail
view (tags, faces, resolution/aspect info), drag a tag from the sidebar onto
a photo to tag it, drag image files from Explorer onto the window to import.
"""
import datetime
import math
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

from ai import AI, MATCH_MARGIN, MATCH_SAMPLES, MATCH_SIM
from db import Database

THUMB = 200          # gallery thumbnail size (px, square)
FACE_THUMB = 110     # face crop size in the "Unknown faces" view

BG = "#0b0b0b"
PANEL = "#161616"
PANEL_2 = "#242018"
FG = "#f5ecd0"
MUTED = "#a89968"
ACCENT = "#d4a017"
OK = "#facc15"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"}

# Ratios a camera or a screen really uses, so a label can snap to one of them.
COMMON_RATIOS = [(16, 9), (3, 2), (4, 3), (5, 4), (1, 1), (4, 5),
                 (3, 4), (2, 3), (9, 16), (5, 2), (2, 5)]


def aspect_string(w, h):
    """'4:3' style label for a resolution."""
    if not w or not h:
        return "?"
    ratio = w / h
    best, best_diff = None, None
    for rw, rh in COMMON_RATIOS:
        diff = abs(ratio - rw / rh) / (rw / rh)
        if best_diff is None or diff < best_diff:
            best, best_diff = (rw, rh), diff
    if best_diff <= 0.10:              # close enough to a ratio people know
        return "%d:%d" % best
    g = math.gcd(int(w), int(h))       # odd shape: keep the exact ratio
    return f"{w // g}:{h // g}"


class App:
    def __init__(self, root, base_dir):
        self.root = root
        self.base = base_dir
        self.library_dir = os.path.join(base_dir, "library")
        self.thumbs_dir = os.path.join(base_dir, "thumbs")
        self.faces_dir = os.path.join(base_dir, "faces")
        for d in (self.library_dir, self.thumbs_dir, self.faces_dir):
            os.makedirs(d, exist_ok=True)

        self.db = Database(os.path.join(base_dir, "app.db"))
        self.ai = AI(os.path.join(base_dir, "models"))
        self.queue = queue.Queue()
        self.selected_photos = set()   # photo ids picked with Ctrl+click
        self.filter = {}            # {'person_id'|'tag'|'color'|'event'|'place': value}
        self.view = "photos"        # 'photos' or 'unknown'
        self.selected_face = None   # face id in the unknown view
        self.photo_rows = []        # rows currently shown
        self._images = []           # keep PhotoImage references alive
        self._thumb_cache = {}      # photo id -> thumbnail, kept between refreshes
        self._thumb_widgets = {}    # widget -> photo id (for drag & drop)
        self.drag = {"tag": None, "win": None, "pressed": None, "moved": False, "prev": None}
        self.importing = False
        self.face_name_var = tk.StringVar()
        self._recolor_if_needed()
        self.existing_var = tk.StringVar()

        self._build_style()
        self._build_layout()
        self._train_recognizer()
        self.refresh_all()
        self.root.after(100, self._poll_queue)

    # ================= styling =================

    def _build_style(self):
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        self.root.configure(bg=BG)
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL_2,
                     bordercolor="#4a3f1c", lightcolor="#4a3f1c", darkcolor="#4a3f1c")
        st.configure("TFrame", background=BG)
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("TLabel", background=BG, foreground=FG)
        st.configure("Muted.TLabel", background=BG, foreground=MUTED)
        st.configure("Title.TLabel", background=PANEL, foreground=FG,
                     font=("Segoe UI", 14, "bold"))
        st.configure("TButton", background=PANEL_2, foreground=FG, padding=6)
        st.map("TButton", background=[("active", "#3a321a")])
        st.configure("Accent.TButton", background=ACCENT, foreground="#111111",
                     font=("Segoe UI", 10, "bold"))
        st.map("Accent.TButton", background=[("active", "#b8890f")])
        st.configure("TEntry", fieldbackground=PANEL_2, foreground=FG, insertcolor=FG)
        st.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                     foreground=FG, rowheight=24, borderwidth=0)
        st.map("Treeview", background=[("selected", "#7a5c0e")],
               foreground=[("selected", "#ffffff")])
        st.configure("TProgressbar", background=ACCENT, troughcolor=PANEL_2)
        st.configure("TCombobox", fieldbackground=PANEL_2, background=PANEL_2,
                     foreground=FG, arrowcolor=FG, selectbackground=PANEL_2,
                     selectforeground=FG)
        st.map("TCombobox", fieldbackground=[("readonly", PANEL_2)],
               foreground=[("readonly", FG)], background=[("readonly", PANEL_2)])
        self.root.option_add("*TCombobox*Listbox.background", PANEL_2)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        st.configure("TSpinbox", fieldbackground=PANEL_2, foreground=FG, arrowcolor=FG)

    # ================= layout =================

    def _build_layout(self):
        self.root.title("Intelligent Photo Organizer")
        self.root.geometry("1180x760")
        self.root.minsize(900, 600)

        # ---- toolbar ----
        bar = ttk.Frame(self.root, style="Panel.TFrame", padding=(12, 10))
        bar.pack(side="top", fill="x")
        self.toolbar = bar
        ttk.Label(bar, text="Intelligent Photo Organizer",
                  style="Title.TLabel").pack(side="left")
        ttk.Button(bar, text="Slideshow", command=self.open_slideshow).pack(side="right", padx=(6, 0))
        self.select_mode = False
        self.select_btn = ttk.Button(bar, text="Select photos", command=self.toggle_select_mode)
        self.select_btn.pack(side="right", padx=(6, 0))
        self.selbar = ttk.Frame(self.root, style="Panel.TFrame", padding=(12, 6))
        self.sel_label = ttk.Label(self.selbar, text="", style="Muted.TLabel")
        self.sel_label.pack(side="left")
        ttk.Button(self.selbar, text="Clear", command=self.clear_selection).pack(side="right", padx=(6, 0))
        ttk.Button(self.selbar, text="Set event...", style="Accent.TButton",
                   command=lambda: self._bulk("Event")).pack(side="right", padx=(6, 0))
        ttk.Button(self.selbar, text="Set place...", style="Accent.TButton",
                   command=lambda: self._bulk("Place")).pack(side="right", padx=(6, 0))
        ttk.Button(self.selbar, text="Select all shown",
                   command=self.select_all).pack(side="right", padx=(6, 0))
        ttk.Button(bar, text="Import folder", command=self.import_folder).pack(side="right", padx=(6, 0))
        ttk.Button(bar, text="+ Import photos", style="Accent.TButton",
                   command=self.import_files).pack(side="right")
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self.refresh_gallery())
        ttk.Entry(bar, textvariable=self.search_var, width=24).pack(side="right", padx=(0, 14))
        ttk.Label(bar, text="Search:", style="Muted.TLabel").pack(side="right", padx=(14, 4))

        # ---- body: sidebar + gallery ----
        body = ttk.Frame(self.root)
        body.pack(side="top", fill="both", expand=True)

        side = ttk.Frame(body, style="Panel.TFrame", width=250)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        ttk.Label(side, text="ALBUMS", style="Muted.TLabel").pack(anchor="w", padx=12, pady=(10, 4))
        tree_box = ttk.Frame(side, style="Panel.TFrame")
        tree_box.pack(fill="both", expand=True, padx=(6, 0), pady=(0, 8))
        self.tree = ttk.Treeview(tree_box, show="tree", selectmode="browse")
        tree_scroll = ttk.Scrollbar(tree_box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side="right", fill="y")      # long album lists stay reachable
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_album_select)
        self.tree.bind("<ButtonPress-1>", self._drag_start, add="+")
        self.tree.bind("<B1-Motion>", self._drag_motion, add="+")
        self.tree.bind("<ButtonRelease-1>", self._drag_release, add="+")
        self.tree.bind("<Button-3>", self._album_menu, add="+")   # right-click a person
        ttk.Label(side, text="Tip: drag a tag onto a photo. Use 'Select photos' (or Ctrl+click) to pick several photos; right-click to set Place or Event.",
                  style="Muted.TLabel", wraplength=220, justify="left").pack(
            anchor="w", padx=12, pady=(0, 10))

        main = ttk.Frame(body)
        main.pack(side="left", fill="both", expand=True)

        self.header = ttk.Frame(main)
        self.header.pack(fill="x", padx=14, pady=(10, 0))
        self.header_label = ttk.Label(self.header, text="All photos",
                                      font=("Segoe UI", 12, "bold"))
        self.header_label.pack(side="left")
        ttk.Button(self.header, text="Clear filter", command=self.clear_filter).pack(side="right")
        ttk.Button(self.header, text="Re-scan faces",
                   command=self.rescan_faces).pack(side="right", padx=(0, 8))

        wrap = ttk.Frame(main)
        wrap.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas = tk.Canvas(wrap, bg=BG, highlightthickness=0)
        vbar = ttk.Scrollbar(wrap, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=BG)
        self.inner_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<Enter>", lambda e: self._bind_wheel(True))
        self.canvas.bind("<Leave>", lambda e: self._bind_wheel(False))

        # ---- status bar ----
        status = ttk.Frame(self.root, style="Panel.TFrame", padding=(12, 6))
        status.pack(side="bottom", fill="x")
        self.status = ttk.Label(status, text="", style="Muted.TLabel")
        self.status.pack(side="left")
        self.progress = ttk.Progressbar(status, length=180, mode="determinate")
        self.progress.pack(side="right")
        self.progress.pack_forget()

        self._setup_file_drop()

    def _bind_wheel(self, on):
        if on:
            self.canvas.bind_all("<MouseWheel>", self._on_wheel)
            self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"))
            self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"))
        else:
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.canvas.unbind_all(seq)

    def _on_wheel(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120) * 2, "units")

    def _on_canvas_resize(self, event):
        self.canvas.itemconfigure(self.inner_id, width=event.width)
        self.render_gallery()

    def _setup_file_drop(self):
        try:
            self.root.drop_target_register("DND_Files")
            self.root.dnd_bind("<<Drop>>", self._on_file_drop)
        except (tk.TclError, AttributeError):
            pass   # tkinterdnd2 not installed: the import buttons still work

    def _on_file_drop(self, event):
        paths = [p for p in self.root.tk.splitlist(event.data)
                 if os.path.splitext(p)[1].lower() in IMAGE_EXTS]
        if paths:
            self.start_import(paths)

    # ================= data refresh =================

    def refresh_all(self):
        self.refresh_albums()
        self.refresh_gallery()
        self.refresh_status()

    def refresh_status(self):
        s = self.db.stats()
        self.status.configure(
            text=f"{s['photos']} photos   |   {s['people']} people   |   "
                 f"{s['faces']} faces   |   {s['tags']} tags   |   "
                 f"{s['bytes'] / 1048576:.1f} MB stored")

    def refresh_albums(self):
        tree = self.tree
        tree.delete(*tree.get_children())
        total = self.db.stats()["photos"]
        tree.insert("", "end", iid="all", text="All photos (%d)" % total)
        self._section("People", [("person:%s" % r["id"], "%s (%d)" % (r["name"], r["c"]))
                                 for r in self.db.persons_with_counts()])
        unknown = len(self.db.unknown_faces())
        self._section("Unknown faces", [("unknown", "Unnamed faces (%d)" % unknown)])
        self._section("Tags", [("tag:%s" % r["tag"], "#%s (%d)" % (r["tag"], r["c"]))
                               for r in self.db.tags_with_counts()])
        self._section("Colors", [("color:%s" % r["k"], "%s (%d)" % (r["k"], r["c"]))
                                 for r in self.db.counts_by("color")])
        self._section("Events", [("event:%s" % r["k"], "%s (%d)" % (r["k"], r["c"]))
                                 for r in self.db.events_with_counts()])
        self._section("Places", [("place:%s" % r["k"], "%s (%d)" % (r["k"], r["c"]))
                                 for r in self.db.counts_by("place")])

    def _section(self, title, items):
        parent = self.tree.insert("", "end", iid="sec:" + title, text=title, open=True)
        for iid, label in items:
            self.tree.insert(parent, "end", iid=iid, text=label)

    def _on_album_select(self, _event=None):
        if self.drag.get("pressed"):
            # the press may be the start of a tag drag: filtering now would take
            # the photo being dragged onto off the screen, so wait for the release
            return
        self.selected_photos.clear()
        sel = self.tree.selection()
        if not sel:
            return
        iid = sel[0]
        self.selected_face = None
        if iid == "all":
            self.filter, self.view, title = {}, "photos", "All photos"
        elif iid == "unknown":
            self.filter, self.view, title = {}, "unknown", "Unknown faces - click one, then name it"
        elif iid.startswith("person:"):
            pid = int(iid.split(":")[1])
            name = next((r["name"] for r in self.db.persons_with_counts() if r["id"] == pid), "?")
            self.filter, self.view, title = {"person_id": pid}, "photos", name
        elif iid.startswith("tag:"):
            self.filter, self.view = {"tag": iid.split(":", 1)[1]}, "photos"
            title = "Tag: " + iid.split(":", 1)[1]
        elif iid.startswith("color:"):
            self.filter, self.view = {"color": iid.split(":", 1)[1]}, "photos"
            title = "Color: " + iid.split(":", 1)[1]
        elif iid.startswith("event:"):
            self.filter, self.view = {"event": iid.split(":", 1)[1]}, "photos"
            title = "Event: " + iid.split(":", 1)[1]
        elif iid.startswith("place:"):
            self.filter, self.view = {"place": iid.split(":", 1)[1]}, "photos"
            title = "Place: " + iid.split(":", 1)[1]
        else:
            return
        self.header_label.configure(text=title)
        self.refresh_gallery()

    def _album_menu(self, event):
        """Right-click on a person: rename it or merge it into another one."""
        iid = self.tree.identify_row(event.y)
        if not iid or not iid.startswith("person:"):
            return
        person_id = int(iid.split(":")[1])
        name = next((r["name"] for r in self.db.persons_with_counts()
                     if r["id"] == person_id), "?")
        self.tree.selection_set(iid)
        menu = tk.Menu(self.root, tearoff=0, bg=PANEL, fg=FG)
        menu.add_command(label="Rename...",
                         command=lambda: self.ask_rename_person(person_id, name))
        menu.add_command(label="Merge into...",
                         command=lambda: self.ask_merge_person(person_id, name))
        menu.tk_popup(event.x_root, event.y_root)

    def ask_rename_person(self, person_id, name):
        """Small dialog to type a new name for one person."""
        win = tk.Toplevel(self.root)
        win.title("Rename person")
        win.configure(bg=BG)
        ttk.Label(win, text="New name for %s:" % name).pack(padx=14, pady=(14, 4))
        var = tk.StringVar(value=name)
        entry = ttk.Entry(win, textvariable=var, width=24)
        entry.pack(padx=14, pady=4)
        entry.focus_set()
        entry.select_range(0, "end")

        def save(*_):
            if not self.db.rename_person(person_id, var.get()):
                messagebox.showwarning(
                    "Rename", "That name is empty or already used by another person.")
                return
            win.destroy()
            self._show_person(person_id)
        ttk.Button(win, text="Save", style="Accent.TButton", command=save).pack(
            padx=14, pady=(8, 14))
        win.bind("<Return>", save)

    def ask_merge_person(self, person_id, name):
        """Small dialog to pick the person whose album takes these faces."""
        others = [r for r in self.db.persons_with_counts() if r["id"] != person_id]
        if not others:
            messagebox.showinfo("Merge", "There is no other person to merge into.")
            return
        win = tk.Toplevel(self.root)
        win.title("Merge person")
        win.configure(bg=BG)
        ttk.Label(win, text="Merge %s into:" % name).pack(padx=14, pady=(14, 4))
        labels = ["%s (%d)" % (r["name"], r["c"]) for r in others]
        var = tk.StringVar(value=labels[0])
        ttk.Combobox(win, textvariable=var, values=labels,
                     state="readonly", width=26).pack(padx=14, pady=4)

        def save(*_):
            keep = others[labels.index(var.get())]
            if not messagebox.askyesno(
                    "Merge", "Move every face of %s to %s and delete %s?"
                    % (name, keep["name"], name)):
                return
            self.db.merge_persons(keep["id"], person_id)
            win.destroy()
            self._show_person(keep["id"])
        ttk.Button(win, text="Merge", style="Accent.TButton", command=save).pack(
            padx=14, pady=(8, 14))

    def _show_person(self, person_id):
        """Show one person's album after a rename or a merge."""
        row = next((r for r in self.db.persons_with_counts()
                    if r["id"] == person_id), None)
        self.filter, self.view = {"person_id": person_id}, "photos"
        self.header_label.configure(text=row["name"] if row else "?")
        self.refresh_all()

    def clear_filter(self):
        self.search_var.set("")
        self.filter = {}
        self.view = "photos"
        self.tree.selection_set("all")
        self.header_label.configure(text="All photos")
        self.refresh_gallery()

    # ================= gallery =================

    def _current_photos(self):
        flt = dict(self.filter)
        q = self.search_var.get().strip()
        if q:
            flt["q"] = q
        return self.db.photos(flt)

    def refresh_gallery(self):
        if self.view == "photos":
            self.photo_rows = self._current_photos()
        self.render_gallery()

    def render_gallery(self):
        for w in self.inner.winfo_children():
            w.destroy()
        self._images.clear()
        self._thumb_widgets.clear()

        if self.view == "unknown":
            self._render_unknown_faces()
            return

        if not self.photo_rows:
            tk.Label(self.inner, text="No photos yet.\n\nClick \"+ Import photos\" "
                     "or drag a folder of images here.",
                     bg=BG, fg=MUTED, font=("Segoe UI", 12), justify="center").grid(
                row=0, column=0, columnspan=4, pady=80)
            return

        width = max(self.canvas.winfo_width(), THUMB + 40)
        cols = max(1, width // (THUMB + 26))
        for i, row in enumerate(self.photo_rows):
            card = tk.Frame(self.inner, bg=PANEL, padx=4, pady=4, cursor="hand2",
                            highlightthickness=2,
                            highlightbackground=(ACCENT if row["id"] in self.selected_photos else PANEL))
            card.grid(row=i // cols, column=i % cols, padx=6, pady=6)
            thumb_path = os.path.join(self.thumbs_dir, "th_%d.jpg" % row["id"])
            photo = self._thumb_cache.get(row["id"])
            if photo is None:
                try:
                    photo = ImageTk.PhotoImage(Image.open(thumb_path))
                except OSError:
                    photo = None
                else:
                    self._thumb_cache[row["id"]] = photo      # a refresh reuses it
            lbl = tk.Label(card, image=photo, bg=PANEL, bd=0)
            if photo is not None:
                lbl.image = photo
                self._images.append(photo)
            lbl.pack()
            caption = row["orig_name"] or row["filename"]
            if len(caption) > 24:
                caption = caption[:21] + "..."
            tk.Label(card, text=caption, bg=PANEL, fg=FG,
                     font=("Segoe UI", 9)).pack(pady=(3, 0))
            tags = self.db.tags_of(row["id"])
            meta = "  ".join([row["color"] or "", tags[0] if tags else ""]).strip()
            tk.Label(card, text=meta, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 8)).pack()
            for w in (card, lbl):
                self._thumb_widgets[w] = row["id"]
                w.bind("<Double-Button-1>", lambda e, r=row: self.open_detail(r))
                w.bind("<Button-3>", lambda e, r=row: self._photo_menu(e, r))
                w.bind("<Button-1>", lambda e, r=row: self._click(e, r))
                w.bind("<Control-Button-1>", lambda e, r=row: self._toggle_select(r))
                w.bind("<Shift-Button-1>", lambda e, r=row: self._toggle_select(r))
                w.bind("<Button-2>", lambda e, r=row: self._photo_menu(e, r))   # macOS right-click
                w.bind("<Control-Button-3>", lambda e, r=row: self._photo_menu(e, r))
        self._update_selbar()

    def _click(self, event, row):
        """Plain click: toggles selection while 'Select photos' mode is on."""
        if self.select_mode:
            self._toggle_select(row)

    def _toggle_select(self, row):
        """Ctrl/Shift+click (or any click in Select mode) adds/removes a photo."""
        self.selected_photos.symmetric_difference_update({row["id"]})
        self.render_gallery()
        return "break"

    def toggle_select_mode(self):
        self.select_mode = not self.select_mode
        if not self.select_mode:
            self.selected_photos.clear()
        self.render_gallery()

    def clear_selection(self):
        self.selected_photos.clear()
        self.render_gallery()

    def select_all(self):
        self.selected_photos = set(r["id"] for r in self.photo_rows)
        self.render_gallery()

    def _bulk(self, kind):
        if self.selected_photos:
            self.ask_place_event(sorted(self.selected_photos), kind)

    def _update_selbar(self):
        n = len(self.selected_photos)
        self.select_btn.configure(text="Done selecting" if self.select_mode else "Select photos")
        if self.select_mode or n:
            self.sel_label.configure(text=("%d selected" % n) if n else
                                     "Click photos to select them (Ctrl+click also works)")
            if not self.selbar.winfo_ismapped():
                self.selbar.pack(side="top", fill="x", after=self.toolbar)
        else:
            self.selbar.pack_forget()

    def _targets(self, row):
        """Photos an action applies to: the selection if row is in it, else just row."""
        if row["id"] in self.selected_photos:
            return sorted(self.selected_photos)
        return [row["id"]]

    def ask_place_event(self, ids, kind):
        """Small dialog to type a Place or an Event name for one or many photos."""
        win = tk.Toplevel(self.root)
        win.title("Set " + kind.lower())
        win.configure(bg=BG)
        n = len(ids)
        ttk.Label(win, text="%s for %d photo%s:" % (kind, n, "" if n == 1 else "s")).pack(
            padx=14, pady=(14, 4))
        var = tk.StringVar()
        if n == 1:
            cur = self.db.photo(ids[0])
            custom = cur["custom_place" if kind == "Place" else "custom_event"]
            var.set(custom or "")
        entry = ttk.Entry(win, textvariable=var, width=30)
        entry.pack(padx=14, pady=4)
        entry.focus_set()
        ttk.Label(win, text="Leave empty to go back to the automatic value.",
                  style="Muted.TLabel").pack(padx=14)

        def save(*_):
            (self.db.set_place if kind == "Place" else self.db.set_event)(ids, var.get())
            win.destroy()
            self.refresh_all()
        ttk.Button(win, text="Save", style="Accent.TButton", command=save).pack(
            padx=14, pady=(8, 14))
        win.bind("<Return>", save)

    def _photo_menu(self, event, row):
        menu = tk.Menu(self.root, tearoff=0, bg=PANEL, fg=FG)
        menu.add_command(label="Open", command=lambda: self.open_detail(row))
        menu.add_command(label="Add tag...", command=lambda: self._quick_tag(row))
        ids = self._targets(row)
        suffix = " (%d selected)" % len(ids) if len(ids) > 1 else ""
        menu.add_command(label="Set place..." + suffix,
                         command=lambda: self.ask_place_event(ids, "Place"))
        menu.add_command(label="Set event..." + suffix,
                         command=lambda: self.ask_place_event(ids, "Event"))
        if self.selected_photos:
            menu.add_command(label="Clear selection",
                             command=lambda: (self.selected_photos.clear(), self.render_gallery()))
        menu.add_separator()
        menu.add_command(label="Delete photo", command=lambda: self.delete_photo(row))
        menu.tk_popup(event.x_root, event.y_root)

    def _quick_tag(self, row):
        win = tk.Toplevel(self.root)
        win.title("Add tag")
        win.configure(bg=BG)
        ttk.Label(win, text="Tag for %s:" % (row["orig_name"] or row["filename"])).pack(
            padx=14, pady=(14, 4))
        var = tk.StringVar()
        entry = ttk.Entry(win, textvariable=var, width=24)
        entry.pack(padx=14, pady=4)
        entry.focus_set()

        def save(*_):
            tag = var.get().strip().lower()
            if tag:
                self.db.add_tag(row["id"], tag)
                self.refresh_all()
            win.destroy()
        ttk.Button(win, text="Add", style="Accent.TButton", command=save).pack(padx=14, pady=(4, 14))
        win.bind("<Return>", save)

    def delete_photo(self, row):
        if not messagebox.askyesno(
                "Delete", "Delete %s permanently?" % (row["orig_name"] or row["filename"])):
            return
        for path in (os.path.join(self.library_dir, row["filename"]),
                     os.path.join(self.thumbs_dir, "th_%d.jpg" % row["id"])):
            try:
                os.remove(path)
            except OSError:
                pass
        for face in self.db.faces_of_photo(row["id"]):
            for prefix in ("face_", "aligned_"):
                try:
                    os.remove(os.path.join(self.faces_dir,
                                           "%s%d.png" % (prefix, face["id"])))
                except OSError:
                    pass
        self.db.delete_photo(row["id"])
        self._load_embeddings()      # the deleted faces must leave the recognition index
        self.refresh_all()

    # ================= unknown faces =================

    def _render_unknown_faces(self):
        faces = self.db.unknown_faces()
        if not faces:
            tk.Label(self.inner, text="Every detected face has a name.",
                     bg=BG, fg=MUTED, font=("Segoe UI", 12)).grid(row=0, column=0, pady=80)
            return
        width = max(self.canvas.winfo_width(), FACE_THUMB + 40)
        cols = max(1, width // (FACE_THUMB + 30))
        for i, face in enumerate(faces):
            card = tk.Frame(self.inner, bg=PANEL, padx=4, pady=4, cursor="hand2",
                            highlightthickness=2,
                            highlightbackground=(ACCENT if face["id"] == self.selected_face else PANEL))
            card.grid(row=i // cols, column=i % cols, padx=6, pady=6)
            path = os.path.join(self.faces_dir, "face_%d.png" % face["id"])
            try:
                photo = ImageTk.PhotoImage(Image.open(path))
            except OSError:
                photo = None
            lbl = tk.Label(card, image=photo, bg=PANEL)
            if photo is not None:
                lbl.image = photo
                self._images.append(photo)
            lbl.pack()
            tk.Label(card, text="face #%d" % face["id"], bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 8)).pack()
            for w in (card, lbl):
                w.bind("<Button-1>", lambda e, f=face: self._select_face(f))

        panel = tk.Frame(self.inner, bg=PANEL, padx=12, pady=10)
        panel.grid(row=(len(faces) // cols) + 1, column=0, columnspan=cols,
                   sticky="ew", padx=6, pady=16)
        tk.Label(panel, text="Name the selected face", bg=PANEL, fg=FG,
                 font=("Segoe UI", 11, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Entry(panel, textvariable=self.face_name_var, width=22).grid(
            row=1, column=0, padx=(0, 8), pady=8, sticky="w")
        ttk.Button(panel, text="Save as new person", style="Accent.TButton",
                   command=self._assign_new_person).grid(row=1, column=1, padx=4, sticky="w")
        names = [r["name"] for r in self.db.persons_with_counts()]
        if names and not self.existing_var.get():
            self.existing_var.set(names[0])
        ttk.Combobox(panel, textvariable=self.existing_var, values=names,
                     width=18, state="readonly").grid(row=2, column=0, pady=4, sticky="w")
        ttk.Button(panel, text="Assign to existing person",
                   command=self._assign_existing_person).grid(row=2, column=1, padx=4, sticky="w")

    def _select_face(self, face):
        self.selected_face = face["id"]
        self.face_name_var.set("")
        self.render_gallery()

    def _assign_new_person(self):
        if not self.selected_face:
            messagebox.showinfo("Pick a face", "Click a face first.")
            return
        name = self.face_name_var.get().strip()
        if not name:
            messagebox.showinfo("Name", "Type a name for this person.")
            return
        self._finish_assignment(self.db.get_or_create_person(name))

    def _assign_existing_person(self):
        if not self.selected_face:
            messagebox.showinfo("Pick a face", "Click a face first.")
            return
        name = self.existing_var.get().strip()
        if not name:
            messagebox.showinfo("Person", "No existing person chosen.")
            return
        self._finish_assignment(self.db.get_or_create_person(name))

    def _finish_assignment(self, person_id):
        self.db.assign_face(self.selected_face, person_id)
        self.selected_face = None
        self._train_recognizer()
        self._auto_match_unknown()
        self.refresh_all()

    def unname_face(self, face_id):
        """Give a face its Unnamed status back, so a wrong name can be corrected."""
        self.db.assign_face(face_id, None)
        self._train_recognizer()
        self.refresh_all()

    def _load_embeddings(self):
        """Build the recognition index from every named face.

        Each person keeps all of their samples; a new face is matched against
        every sample and the best cosine similarity wins.
        """
        self.samples = []
        for face in self.db.labeled_faces():
            aligned = cv2.imread(os.path.join(self.faces_dir, "aligned_%d.png" % face["id"]))
            if aligned is None:
                continue
            feature = self.ai.feature(aligned)
            if feature is not None:
                self.samples.append((face["person_id"], feature))

    def _match(self, feature):
        """person_id for this face, or None when the answer is not clear enough.

        Each person is scored by the mean of their best few samples (one odd
        sample cannot decide alone). The winner must clear MATCH_SIM *and* beat
        the runner-up person by MATCH_MARGIN, so two lookalike people never
        silently share a name.
        """
        if feature is None or not self.samples:
            return None
        by_person = {}
        for person_id, known in self.samples:
            by_person.setdefault(person_id, []).append(self.ai.similarity(feature, known))
        scored = []
        for person_id, sims in by_person.items():
            sims.sort(reverse=True)
            top = sims[:MATCH_SAMPLES]
            scored.append((sum(top) / len(top), person_id))
        scored.sort(reverse=True)
        best_score, best_person = scored[0]
        if best_score < MATCH_SIM:
            return None
        if len(scored) > 1 and best_score - scored[1][0] < MATCH_MARGIN:
            return None          # two people are equally close: refuse to guess
        return best_person

    def _auto_match_unknown(self):
        """After a name is learned, label every unnamed face that matches it."""
        for face in self.db.unknown_faces():
            aligned = cv2.imread(os.path.join(self.faces_dir, "aligned_%d.png" % face["id"]))
            if aligned is None:
                continue
            person_id = self._match(self.ai.feature(aligned))
            if person_id:
                self.db.assign_face(face["id"], person_id)

    def _train_recognizer(self):
        """Kept as the name the rest of the app calls: rebuild the face index."""
        self._load_embeddings()

    # ================= re-scan existing photos =================

    def rescan_faces(self):
        """Re-detect faces for every stored photo without re-importing anything."""
        if self.importing:
            return
        if not self.db.photos():
            messagebox.showinfo("Re-scan faces", "There are no photos yet.")
            return
        if not messagebox.askyesno(
                "Re-scan faces",
                "Re-detect faces in all photos with the current detector settings?\n\n"
                "Faces that are found again keep the name you gave them."):
            return
        self._train_recognizer()      # learn the current names before faces are replaced
        self.importing = True
        self.progress.configure(maximum=max(1, len(self.db.photos())), value=0)
        self.progress.pack(side="right")
        threading.Thread(target=self._rescan_worker, daemon=True).start()

    def _rescan_worker(self):
        rows = self.db.photos()
        done = 0
        for i, row in enumerate(rows):
            img = cv2.imread(os.path.join(self.library_dir, row["filename"]))
            if img is not None:
                # Clear this photo's old faces right before it is scanned again,
                # so an interrupted run leaves the photos not reached yet alone.
                for face in self.db.faces_of_photo(row["id"]):
                    for prefix in ("face_", "aligned_"):
                        try:
                            os.remove(os.path.join(self.faces_dir,
                                                   "%s%d.png" % (prefix, face["id"])))
                        except OSError:
                            pass
                self.db.clear_faces(row["id"])
                self._store_faces(row["id"], img)
                done += 1
            self.queue.put(("progress", i + 1, len(rows)))
        self._train_recognizer()
        self.queue.put(("done", done, [], "re-scanned"))

    def _store_faces(self, photo_id, bgr):
        """Detect, align, recognise and save every face of one photo."""
        for det in self.ai.detect_faces(bgr):
            box = det["box"]
            face_id = self.db.add_face(photo_id, box, None)
            aligned = self.ai.align(bgr, det["row"])
            if aligned is not None:
                cv2.imwrite(os.path.join(self.faces_dir, "aligned_%d.png" % face_id), aligned)
                person_id = self._match(self.ai.feature(aligned))
                if person_id:
                    self.db.assign_face(face_id, person_id)
            crop = self.ai.face_crop(bgr, box)        # padded: whole head visible
            crop_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            crop_img = ImageOps.fit(crop_img, (FACE_THUMB, FACE_THUMB), Image.LANCZOS)
            crop_img.save(os.path.join(self.faces_dir, "face_%d.png" % face_id))

    # ================= import =================

    def import_files(self):
        patterns = " ".join("*" + e for e in sorted(IMAGE_EXTS))
        paths = filedialog.askopenfilenames(
            title="Choose photos",
            filetypes=[("Images", patterns), ("All files", "*.*")])
        if paths:
            self.start_import(list(paths))

    def import_folder(self):
        folder = filedialog.askdirectory(title="Choose a folder of photos")
        if not folder:
            return
        paths = [os.path.join(folder, n) for n in sorted(os.listdir(folder))
                 if os.path.splitext(n)[1].lower() in IMAGE_EXTS]
        if not paths:
            messagebox.showinfo("Empty folder", "No image files in that folder.")
            return
        self.start_import(paths)

    def _recolor_if_needed(self):
        """Colors are computed with an improved method (v2): recompute them once
        for photos already in the library, in the background."""
        if self.db.conn.execute("PRAGMA user_version").fetchone()[0] >= 2:
            return
        threading.Thread(target=self._recolor_worker, daemon=True).start()

    def _recolor_worker(self):
        for row in self.db.conn.execute("SELECT id, filename FROM photos").fetchall():
            try:
                img = Image.open(os.path.join(self.library_dir, row["filename"]))
                bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
                color = self.ai.dominant_color_family(bgr)
                self.db.conn.execute("UPDATE photos SET color=? WHERE id=?", (color, row["id"]))
            except Exception:
                continue
        self.db.conn.execute("PRAGMA user_version=2")
        self.db.conn.commit()
        self.queue.put(("refresh",))

    def start_import(self, paths):
        if self.importing:
            messagebox.showinfo("Import", "An import is already running.")
            return
        self.importing = True
        self.progress.configure(maximum=len(paths), value=0)
        self.progress.pack(side="right")
        threading.Thread(target=self._import_worker, args=(paths,), daemon=True).start()

    def _import_worker(self, paths):
        ok, skipped = 0, []
        for i, path in enumerate(paths):
            try:
                self._import_one(path)
                ok += 1
            except Exception as exc:                 # media error handling
                import traceback
                traceback.print_exc()
                skipped.append((os.path.basename(path), str(exc)))
            self.queue.put(("progress", i + 1, len(paths)))
        self.queue.put(("done", ok, skipped))

    def _import_one(self, path):
        """Analyze one image and store it: photo row, thumbnail, tags, faces, color."""
        if os.path.splitext(path)[1].lower() not in IMAGE_EXTS:
            raise ValueError("not an image file")
        try:
            img = Image.open(path)
            img.load()
            img = ImageOps.exif_transpose(img)
        except Exception:
            raise ValueError("unreadable or corrupt image")
        if img.width < 8 or img.height < 8:
            raise ValueError("image too small")

        # --- the same photo again: same original name and same size ---
        base = os.path.basename(path)
        size = os.path.getsize(path)
        dup = self.db.conn.execute(
            "SELECT id FROM photos WHERE orig_name=? AND size=?", (base, size)).fetchone()
        if dup:
            raise ValueError("already in the library")

        rgb = img.convert("RGB")
        bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)

        # --- AI ---
        tags = self.ai.classify(bgr)
        color = self.ai.dominant_color_family(bgr)

        # --- EXIF: capture date and GPS place ---
        taken_at, place, date_source = self._exif_date_place(img, path)

        # --- store the image + a square thumbnail (center crop to THUMB x THUMB) ---
        filename, n = base, 1
        while os.path.exists(os.path.join(self.library_dir, filename)):
            stem, ext = os.path.splitext(base)
            filename = "%s_%d%s" % (stem, n, ext)
            n += 1
        exif = img.info.get("exif")        # date and GPS travel with the stored copy
        if exif:
            rgb.save(os.path.join(self.library_dir, filename), quality=92, exif=exif)
        else:
            rgb.save(os.path.join(self.library_dir, filename), quality=92)

        photo_id = self.db.add_photo(
            filename=filename, orig_name=base, width=img.width, height=img.height,
            aspect=aspect_string(img.width, img.height), size=size,
            taken_at=taken_at, place=place, color=color, date_source=date_source)
        thumb = ImageOps.fit(rgb, (THUMB, THUMB), Image.LANCZOS)
        thumb.save(os.path.join(self.thumbs_dir, "th_%d.jpg" % photo_id), quality=88)

        self.db.set_tags(photo_id, [t.lower() for t in tags])
        self._store_faces(photo_id, bgr)
        return photo_id

    def _exif_date_place(self, img, path):
        """Capture date (EXIF, else file date) and a coarse GPS place label."""
        taken, place, source = None, "Unknown place", "exif"
        try:
            exif = img.getexif()
            ifd = exif.get_ifd(0x8769)
            raw = ifd.get(36867) or exif.get(306)
            if raw:
                taken = str(raw).replace(":", "-", 2)[:16]
            gps = exif.get_ifd(0x8825)
            if gps:
                def to_deg(value, ref):
                    d, m, s = (float(v) for v in value)
                    deg = d + m / 60 + s / 3600
                    return -deg if ref in ("S", "W") else deg
                lat = to_deg(gps[2], gps.get(1, "N"))
                lon = to_deg(gps[4], gps.get(3, "E"))
                place = "Near %.2f, %.2f" % (lat, lon)
        except Exception:
            pass
        if not taken:
            taken = datetime.datetime.fromtimestamp(
                os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")
            source = "file"
        return taken, place, source

    def _poll_queue(self):
        try:
            while True:
                msg = self.queue.get_nowait()
                if msg[0] == "refresh":
                    self.refresh_all()
                elif msg[0] == "progress":
                    self.progress.configure(value=msg[1])
                elif msg[0] == "done":
                    self.importing = False
                    self.progress.pack_forget()
                    self._load_embeddings()
                    self.refresh_all()
                    ok, skipped = msg[1], msg[2]
                    verb = msg[3] if len(msg) > 3 else "imported"
                    text = "%d photo(s) %s." % (ok, verb)
                    if skipped:
                        text += "\n\nSkipped %d file(s):\n" % len(skipped)
                        text += "\n".join("%s - %s" % s for s in skipped[:10])
                    messagebox.showinfo("Import finished", text)
        except queue.Empty:
            pass
        self.root.after(150, self._poll_queue)

    # ================= detail view =================

    def open_detail(self, row):
        if self.view == "unknown":
            return
        DetailWindow(self, row)

    # ================= tag drag & drop =================

    def _drag_start(self, event):
        iid = self.tree.identify_row(event.y)
        sel = self.tree.selection()
        self.drag["prev"] = sel[0] if sel else None      # album to go back to after a drag
        self.drag["pressed"] = iid or None
        self.drag["moved"] = False
        self.drag["tag"] = iid.split(":", 1)[1] if iid.startswith("tag:") else None

    def _drag_motion(self, event):
        self.drag["moved"] = True
        if not self.drag["tag"]:
            return
        if self.drag["win"] is None:
            win = tk.Toplevel(self.root)
            win.overrideredirect(True)
            win.configure(bg=ACCENT)
            tk.Label(win, text="tag: " + self.drag["tag"], bg=ACCENT, fg="#111111",
                     padx=10, pady=4).pack()
            self.drag["win"] = win
        self.drag["win"].geometry("+%d+%d" % (event.x_root + 12, event.y_root + 10))

    def _drag_release(self, event):
        tag, win = self.drag["tag"], self.drag["win"]
        pressed, moved = self.drag.get("pressed"), self.drag.get("moved")
        prev = self.drag.get("prev")
        if win is not None:
            win.destroy()
        self.drag = {"tag": None, "win": None, "pressed": None, "moved": False, "prev": None}
        if tag:
            widget = self.root.winfo_containing(event.x_root, event.y_root)
            while widget is not None:
                photo_id = self._thumb_widgets.get(widget)
                if photo_id:
                    row = next((r for r in self.photo_rows if r["id"] == photo_id), None)
                    ids = self._targets(row) if row is not None else [photo_id]
                    for pid in ids:
                        self.db.add_tag(pid, tag)
                    self.refresh_all()
                    if prev:
                        self.tree.selection_set(prev)    # the drag does not change the album
                    return
                widget = widget.master
            return
        if pressed and not moved:
            self._on_album_select()      # a plain click on an album still filters the gallery

    # ================= slideshow =================

    def open_slideshow(self):
        rows = self._current_photos()
        if not rows:
            messagebox.showinfo("Slideshow", "No photos to show.")
            return
        SlideshowWindow(self, rows)


class DetailWindow(tk.Toplevel):
    """Photo detail: big preview (aspect preserved), tags, faces, metadata."""

    def __init__(self, app, row):
        super().__init__(app.root)
        self.app = app
        self.row = row
        self.title(row["orig_name"] or row["filename"])
        self.configure(bg=BG)
        self.geometry("980x660")
        self._image = None

        left = tk.Frame(self, bg="#000000")
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, bg="#000000", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        right = tk.Frame(self, bg=PANEL, width=300)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="PHOTO", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14, pady=(14, 2))
        tk.Label(right, text=row["orig_name"] or row["filename"], bg=PANEL, fg=FG,
                 font=("Segoe UI", 12, "bold"), wraplength=270, justify="left").pack(
            anchor="w", padx=14)
        meta = ("%d x %d px   (%s)\n%.2f MB   |   %s\n%s\n%s" % (
            row["width"], row["height"], row["aspect"], row["size"] / 1048576,
            row["color"], (row["taken_at"] or "no date") + (
                "  (file date, no camera date)" if row["date_source"] == "file"
                else "  (camera date)" if row["date_source"] == "exif" else ""), ""))
        tk.Label(right, text=meta.rstrip(), bg=PANEL, fg=MUTED, justify="left",
                 font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=6)

        # editable Place / Event: empty means "use the automatic value"
        self.place_var = tk.StringVar(value=row["custom_place"] or "")
        self.event_var = tk.StringVar(value=row["custom_event"] or "")
        for label, var in (("PLACE", self.place_var), ("EVENT", self.event_var)):
            tk.Label(right, text=label, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14, pady=(4, 0))
            ttk.Entry(right, textvariable=var, width=30).pack(anchor="w", padx=14, pady=2)
        self.auto_hint = tk.Label(right, text="", bg=PANEL, fg=MUTED, justify="left",
                                  font=("Segoe UI", 8))
        self.auto_hint.pack(anchor="w", padx=14)
        ttk.Button(right, text="Save place and event", style="Accent.TButton",
                   command=self.save_place_event).pack(anchor="w", padx=14, pady=6)
        self._update_hint()

        tk.Label(right, text="TAGS (click to remove)", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14, pady=(10, 2))
        self.tags_frame = tk.Frame(right, bg=PANEL)
        self.tags_frame.pack(anchor="w", padx=14, fill="x")
        add = tk.Frame(right, bg=PANEL)
        add.pack(anchor="w", padx=14, pady=6, fill="x")
        self.tag_var = tk.StringVar()
        ttk.Entry(add, textvariable=self.tag_var, width=16).pack(side="left")
        ttk.Button(add, text="Add", command=self.add_tag).pack(side="left", padx=4)

        tk.Label(right, text="FACES", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14, pady=(10, 2))
        self.faces_frame = tk.Frame(right, bg=PANEL)
        self.faces_frame.pack(anchor="w", padx=14, fill="x")

        btns = tk.Frame(right, bg=PANEL)
        btns.pack(side="bottom", fill="x", padx=14, pady=12)
        ttk.Button(btns, text="Delete", command=self.delete).pack(side="left")
        ttk.Button(btns, text="Close", command=self.destroy).pack(side="right")

        self.canvas.bind("<Configure>", lambda e: self.render())
        self.after(60, self.render)
        self.bind("<Escape>", lambda e: self.destroy())

    def render(self):
        path = os.path.join(self.app.library_dir, self.row["filename"])
        try:
            img = ImageOps.exif_transpose(Image.open(path))
        except OSError:
            return
        cw = max(self.canvas.winfo_width(), 200)
        ch = max(self.canvas.winfo_height(), 200)
        scale = min(cw / img.width, ch / img.height)       # aspect-ratio preserving fit
        size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
        self._image = ImageTk.PhotoImage(img.resize(size, Image.LANCZOS))
        self.canvas.delete("all")
        x0 = (cw - size[0]) // 2
        y0 = (ch - size[1]) // 2
        self.canvas.create_image(x0, y0, anchor="nw", image=self._image)
        for face in self.app.db.faces_of_photo(self.row["id"]):
            fx = x0 + face["x"] * scale
            fy = y0 + face["y"] * scale
            fw, fh = face["w"] * scale, face["h"] * scale
            self.canvas.create_rectangle(fx, fy, fx + fw, fy + fh, outline=OK, width=2)
            self.canvas.create_text(fx + 3, fy - 8, anchor="w", fill=OK,
                                    text=face["name"] or "Unknown",
                                    font=("Segoe UI", 9, "bold"))
        self.render_tags()
        self.render_faces()

    def render_tags(self):
        for w in self.tags_frame.winfo_children():
            w.destroy()
        tags = self.app.db.tags_of(self.row["id"])
        if not tags:
            tk.Label(self.tags_frame, text="no tags", bg=PANEL, fg=MUTED).pack(anchor="w")
        for tag in tags:
            b = tk.Label(self.tags_frame, text=tag + "  x", bg=PANEL_2, fg=FG,
                         padx=8, pady=2, cursor="hand2")
            b.pack(side="left", padx=(0, 4), pady=2)
            b.bind("<Button-1>", lambda e, t=tag: self.remove_tag(t))

    def render_faces(self):
        for w in self.faces_frame.winfo_children():
            w.destroy()
        faces = self.app.db.faces_of_photo(self.row["id"])
        if not faces:
            tk.Label(self.faces_frame, text="no faces detected", bg=PANEL, fg=MUTED).pack(anchor="w")
        for face in faces:
            line = tk.Frame(self.faces_frame, bg=PANEL)
            line.pack(anchor="w", fill="x")
            tk.Label(line, text=(face["name"] or "Unnamed"), bg=PANEL,
                     fg=FG if face["name"] else ACCENT,
                     font=("Segoe UI", 10)).pack(side="left")
            if face["name"]:
                link = tk.Label(line, text="clear", bg=PANEL, fg=MUTED, cursor="hand2",
                                font=("Segoe UI", 9, "underline"))
                link.pack(side="left", padx=(6, 0))
                link.bind("<Button-1>", lambda e, fid=face["id"]: self.clear_name(fid))

    def clear_name(self, face_id):
        self.app.unname_face(face_id)
        self.render()

    def _update_hint(self):
        fresh = self.app.db.photo(self.row["id"])
        self.auto_hint.configure(text="Automatic place: %s\nAutomatic event: %s" % (
            fresh["place"] or "Unknown place", fresh["auto_event"] or "none"))

    def save_place_event(self):
        pid = self.row["id"]
        self.app.db.set_place([pid], self.place_var.get())
        self.app.db.set_event([pid], self.event_var.get())
        self.row = self.app.db.photo(pid)
        self.app.refresh_all()
        self._update_hint()

    def add_tag(self):
        tag = self.tag_var.get().strip().lower()
        if not tag:
            return
        self.app.db.add_tag(self.row["id"], tag)
        self.tag_var.set("")
        self.app.refresh_all()
        self.render()

    def remove_tag(self, tag):
        self.app.db.remove_tag(self.row["id"], tag)
        self.app.refresh_all()
        self.render()

    def delete(self):
        self.app.delete_photo(self.row)
        self.destroy()


class SlideshowWindow(tk.Toplevel):
    """Full-screen slideshow with adjustable timing and transitions."""

    TRANSITIONS = ("Fade", "Slide", "Wipe", "Zoom", "Cut")

    def __init__(self, app, rows):
        super().__init__(app.root)
        self.app = app
        self.rows = rows
        self.index = 0
        self.playing = True
        self.after_id = None
        self.anim = None
        self._current_frame = None
        self.title("Slideshow")
        self.configure(bg="#000000")
        # size the window to the screen explicitly, then ask for true fullscreen
        # (the fullscreen hint needs a window manager; the geometry always works)
        self.geometry("%dx%d+0+0" % (self.winfo_screenwidth(), self.winfo_screenheight()))
        try:
            self.attributes("-fullscreen", True)
        except tk.TclError:
            pass
        self.lift()
        self.bind("<Escape>", lambda e: self.close())

        self.canvas = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        bar = tk.Frame(self, bg=PANEL)
        bar.place(relx=0.5, rely=1.0, anchor="s", y=-14)
        ttk.Button(bar, text="Prev", width=6,
                   command=lambda: self.step(-1)).pack(side="left", padx=3)
        self.play_btn = ttk.Button(bar, text="Pause", width=7, command=self.toggle_play)
        self.play_btn.pack(side="left", padx=3)
        ttk.Button(bar, text="Next", width=6,
                   command=lambda: self.step(1)).pack(side="left", padx=3)
        tk.Label(bar, text="  every", bg=PANEL, fg=FG).pack(side="left")
        self.interval_s = 3                     # last good interval, in seconds
        self.interval = tk.StringVar(value="3")
        self.interval.trace_add("write", self._interval_changed)
        ttk.Spinbox(bar, from_=1, to=15, width=4, textvariable=self.interval,
                    command=self.reschedule).pack(side="left", padx=4)
        tk.Label(bar, text="s   transition", bg=PANEL, fg=FG).pack(side="left")
        self.transition = tk.StringVar(value="Fade")
        ttk.Combobox(bar, values=list(self.TRANSITIONS), width=7, state="readonly",
                     textvariable=self.transition).pack(side="left", padx=4)
        ttk.Button(bar, text="Close", command=self.close).pack(side="left", padx=(12, 3))

        self.caption = tk.Label(self, text="", bg="#000000", fg=FG,
                                font=("Segoe UI", 12))
        self.caption.place(relx=0.5, rely=1.0, anchor="s", y=-64)
        self.counter = tk.Label(self, text="", bg="#000000", fg=MUTED, font=("Segoe UI", 10))
        self.counter.place(relx=0.5, y=24, anchor="n")

        self.canvas.bind("<Configure>", lambda e: self.show(animate=False))
        self.bind("<Right>", lambda e: self.step(1))
        self.bind("<Left>", lambda e: self.step(-1))
        self.bind("<space>", lambda e: self.toggle_play())
        self.after(80, lambda: self.show(animate=False))

    def _framed(self, row, size):
        """Load a photo letterboxed into a black frame of `size` (aspect preserved)."""
        img = ImageOps.exif_transpose(
            Image.open(os.path.join(self.app.library_dir, row["filename"]))).convert("RGB")
        img.thumbnail(size, Image.LANCZOS)
        frame = Image.new("RGB", size, (0, 0, 0))
        frame.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
        return frame

    def show(self, animate=True, skipped=0):
        cw = max(self.canvas.winfo_width(), 100)
        ch = max(self.canvas.winfo_height(), 100)
        row = self.rows[self.index]
        try:
            new = self._framed(row, (cw, ch))
        except OSError:
            if skipped >= len(self.rows) - 1:      # nothing in the list can be opened
                self.playing = False
                self.play_btn.configure(text="Play")
                return
            self.index = (self.index + 1) % len(self.rows)
            self.show(animate=False, skipped=skipped + 1)     # skip it and keep going
            return
        self.caption.configure(text=row["orig_name"] or row["filename"])
        self.counter.configure(text="%d / %d" % (self.index + 1, len(self.rows)))

        old = self._current_frame
        mode = self.transition.get() if animate else "Cut"
        self._current_frame = new
        self._cancel_anim()
        if mode == "Cut" or old is None or old.size != new.size:
            self._draw(new)
        else:
            self._animate(mode, old, new)
        self.reschedule()

    def _draw(self, pil_image):
        self._tk = ImageTk.PhotoImage(pil_image)
        self.canvas.delete("img")
        self.canvas.create_image(0, 0, anchor="nw", image=self._tk, tags="img")

    def _animate(self, mode, old, new, steps=16, delay=40):
        """Play one transition (about 0.65 s). Every style looks different:
        Fade = cross-dissolve, Slide = old photo is pushed out to the left,
        Wipe = new photo is revealed by a vertical line moving left to right,
        Zoom = new photo zooms in from small while fading in."""
        w, h = new.size

        def make(i):
            t = i / steps
            t = t * t * (3 - 2 * t)            # ease in/out
            if mode == "Fade":
                return Image.blend(old, new, t)
            if mode == "Slide":
                x = int(w * t)
                f = Image.new("RGB", (w, h))
                f.paste(old, (-x, 0))
                f.paste(new, (w - x, 0))
                return f
            if mode == "Wipe":
                x = int(w * t)
                f = old.copy()
                if x > 0:
                    f.paste(new.crop((0, 0, x, h)), (0, 0))
                    f.paste((212, 160, 23), (max(0, x - 3), 0, min(w, x), h))
                return f
            # Zoom
            scale = 0.55 + 0.45 * t
            zw, zh = max(2, int(w * scale)), max(2, int(h * scale))
            z = new.resize((zw, zh), Image.BILINEAR)
            f = old.copy()
            f.paste(z, ((w - zw) // 2, (h - zh) // 2))
            return Image.blend(old, f, min(1.0, t * 1.4))

        def frame(i):
            self._draw(make(i))
            if i < steps:
                self.anim = self.after(delay, frame, i + 1)
        frame(1)

    def _cancel_anim(self):
        if self.anim is not None:
            try:
                self.after_cancel(self.anim)
            except tk.TclError:
                pass
            self.anim = None

    def _interval_changed(self, *_args):
        """Typed interval: take it straight away, and ignore anything that is not
        a number from 1 to 15, so a blank or half-typed box never reaches
        reschedule() and the slideshow keeps the last good value."""
        try:
            value = int(self.interval.get())
        except ValueError:
            return
        if 1 <= value <= 15:
            self.interval_s = value
            self.reschedule()

    def reschedule(self):
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None
        if self.playing:
            self.after_id = self.after(max(1, self.interval_s) * 1000,
                                       lambda: self.step(1, from_timer=True))

    def step(self, delta, from_timer=False):
        self.index = (self.index + delta) % len(self.rows)
        self.show(animate=True)

    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.configure(text="Pause" if self.playing else "Play")
        self.reschedule()

    def close(self):
        self._cancel_anim()
        if self.after_id is not None:
            self.after_cancel(self.after_id)
        self.destroy()
