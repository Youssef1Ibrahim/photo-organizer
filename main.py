"""Intelligent Photo Organizer - entry point.

Run with:  python main.py
Optional:  python main.py --import "C:\\Users\\me\\Pictures"
"""
import argparse
import os
import tkinter as tk


def main():
    parser = argparse.ArgumentParser(description="Intelligent Photo Organizer")
    parser.add_argument("--import", dest="import_dir", default=None,
                        help="import every image in this folder at startup")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))

    # tkinterdnd2 gives real drag & drop from Windows Explorer; it is optional.
    try:
        from tkinterdnd2 import TkinterDnD
        root = TkinterDnD.Tk()
    except Exception:
        root = tk.Tk()

    from ui import App, IMAGE_EXTS
    app = App(root, base)

    if args.import_dir and os.path.isdir(args.import_dir):
        paths = [os.path.join(args.import_dir, n) for n in sorted(os.listdir(args.import_dir))
                 if os.path.splitext(n)[1].lower() in IMAGE_EXTS]
        if paths:
            root.after(400, lambda: app.start_import(paths))

    root.mainloop()


if __name__ == "__main__":
    main()
