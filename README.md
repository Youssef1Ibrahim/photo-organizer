# Intelligent Photo Organizer (Python + Tkinter)

Multimedia Programming course project, idea 2: an app that imports your photos and
organizes them automatically by **people, places, events, colors and tags**, using
face recognition and image classification. Everything runs offline on your machine.

## Run it (Windows)

1. Install Python 3.9 or newer from https://www.python.org/downloads/
   (tick **Add Python to PATH** in the installer).
2. Open Command Prompt in this folder and install the libraries once:

   ```
   pip install -r requirements.txt
   ```

3. Start the app:

   ```
   python main.py
   ```

   or just double-click **run.bat**.

No internet is needed at run time: the AI models are inside the `models/` folder.

## What it does (mapped to the project brief)

| Brief bullet | In the app |
| --- | --- |
| Organize by **people** | Every face is detected and grouped; name a person once and the same face in other photos is labelled automatically |
| Organize by **places** | GPS from EXIF is read and photos are grouped into place albums (e.g. "Near 30.04, 31.23"); photos without GPS go to "Unknown place" |
| Organize by **events** | Capture date from EXIF (or the file date) groups photos taken within 3 days of each other into one event named by its dates ("12-14 Aug 2016"); photos with no camera date go to "Undated photos" |
| Organize by **colors** | Every pixel of a 96x96 copy votes for one of 12 color families from its hue, saturation and brightness; the family with the most votes becomes the photo's color (red, blue, green, ...) |
| Organize by **tags** | SqueezeNet classifies each photo (ImageNet, 1000 classes) and adds tags; you can add/remove tags by hand |
| **AI**: face recognition + image classification | YuNet face detector + SFace face embeddings (OpenCV), aligned with the face landmarks before matching + SqueezeNet classifier (ONNX via OpenCV DNN) |
| **GUI**: gallery with filters and albums | Sidebar albums (People / Unknown faces / Tags / Colors / Events / Places) + thumbnail gallery + search box |
| **Interaction**: drag and drop tagging | Drag a tag from the sidebar onto any photo to tag it; drag image files from Explorer onto the window to import them |
| **Interaction**: search | One search box matches file names, tags and person names |
| **Interaction**: slideshow | Full-screen slideshow with play/pause, next/prev, adjustable interval and Fade / Slide / Wipe / Zoom / Cut transitions |
| **DB / File system**: store images, tags, thumbnails | SQLite database `app.db`, originals in `library/`, thumbnails in `thumbs/`, face crops in `faces/` |
| **Multimedia focus**: thumbnail generation | Every import creates a square 200 px thumbnail (`Pillow`, LANCZOS) without distorting the photo |
| **Multimedia focus**: resolution / aspect ratio | Original width, height and simplified aspect (4:3, 3:4, 5:2, ...) are stored and shown; the viewer and slideshow letterbox each photo to its own aspect ratio instead of stretching it |
| **Multimedia focus**: slideshow timing / transitions | The slideshow runs on a timer you can set (1-15 s per photo) and plays Fade (cross-dissolve), Slide (old photo pushed out), Wipe (gold reveal line) or Zoom (zoom-in + fade) between photos |

## Files

```
photo_organizer/
  main.py            start the app
  ui.py              the tkinter interface (gallery, albums, detail view, slideshow)
  ai.py              face detection, face recognition, tagging, dominant color
  db.py              SQLite storage (photos, tags, persons, faces)
  models/            face_detection_yunet_2023mar.onnx, face_recognition_sface_2021dec_int8.onnx,
                     squeezenet1.1-7.onnx, imagenet_classes.txt
  sample_photos/     a few images to try the app with
  run.bat            Windows launcher
  requirements.txt
```

Folders `library/`, `thumbs/`, `faces/` and the file `app.db` are created on first run.

## How it works

1. **Import** - each image is opened with Pillow (EXIF orientation corrected), analyzed,
   copied into `library/`, given a thumbnail, and saved as a row in SQLite.
2. **Face detection** - OpenCV's YuNet DNN proposes faces; each candidate is filtered
   (confidence >= 0.90, at least 64 px, roughly square, Laplacian sharpness >= 60 measured on a 96x96 copy of the face) so
   ears, strips and motion-blurred smears are rejected, and tiny background faces in
   group photos are skipped instead of being labelled Unknown.
3. **Face recognition** - every accepted face is aligned with its 5 landmarks (SFace
   alignment) and turned into a 128-number embedding. A new face is compared with every
   face you have already named. Each person is scored on the **average of their three
   closest samples**, and the face only takes that name if the score is **>= 0.50** and
   beats the second-best person by **0.10**. Otherwise it stays Unnamed - the app would
   rather say "I don't know" than put the wrong name on someone. Naming one face
   immediately labels all other unnamed faces that match it.
4. **Tagging** - SqueezeNet (ONNX) classifies the photo, and its top labels are matched against a
   short list of words we are willing to show (dog, cat, car, bird, flower, mountain, beach,
   building, food). A photo gets at most three of them, and when nothing matches it falls back to
   the photo's dominant colour, so no photo is left without a tag.
5. **Color** - a 96x96 copy is split into pixels and each pixel votes for one of 12 color
   families (red, blue, green, ...) from its hue, saturation and brightness. The family with
   the most votes wins. Skin tones are ignored, so a close-up does not turn the photo pink.

## Notes and limits (honest ones)

- Auto-tags come from ImageNet classes, so they are good on ordinary photos and odd on
  drawings/screenshots. Tags are editable (click a tag in the detail view to remove it).
- Face grouping needs reasonably clear faces; very blurry, very small or very dark
  faces are rejected on purpose (they were the main source of false "faces").
- **Re-scan faces** (button above the gallery) re-detects every stored photo with the
  current settings without re-importing. Faces that are found again keep their names.
- Close-up selfies and portraits (face fills the photo) are found by re-scanning smaller copies of the photo, so single-person photos work at any size.
- **Places and Events are editable.** Open a photo and type a Place and/or Event in the detail panel, then click Save (empty = back to the automatic value). For many photos: Ctrl+click to select them, right-click > Set place... / Set event... The albums then show your names (e.g. Cairo University, Graduation).
- **Wrong name?** Open the photo, look at the FACES list on the right and click the
  small **clear** link next to the name. That face goes back to Unnamed, the person
  keeps their other samples, and you can name it correctly.
- Two lookalike people are the hard case: give each of them 2-3 named photos (with and
  without glasses, front and side) so the average has good samples to work with.
- Import takes about 0.3-1 s per photo on a normal CPU because the AI runs locally.
- Places need GPS in the photo's EXIF. Phone photos usually have it; screenshots and
  WhatsApp photos usually do not.

## Updating from an older copy (keeping your photos and names)

1. Extract the new zip over your existing `photo_organizer` folder (replace the `.py`
   files and the `models` folder). Your `app.db`, `library/`, `thumbs/` and `faces/`
   stay where they are.
2. Open the app and click **Re-scan faces**. It re-detects faces in all stored photos
   with the new detector and keeps the name of every face it finds again.
3. Names that are now wrong (from the old, looser matching) are not removed
   automatically - the app cannot tell which of them were mistakes. Open the photo,
   click **clear** next to the wrong name in the FACES list, then name the face again.
4. No re-import is needed. If you prefer a clean start, delete `app.db`, `library/`,
   `thumbs/`, `faces/` and import your photos again.

## Troubleshooting

- `ModuleNotFoundError: No module named tkinter` - reinstall Python from python.org
  (the official Windows installer includes Tk) and tick the optional features.
- `pip install` fails - upgrade pip first: `python -m pip install --upgrade pip`.
- Nothing appears after `python main.py` - run it from this folder so `models/` is found.
- Photos are not detected as the same person - name one clear, front-facing photo first;
  blurry or side-angle faces are harder.

## تشغيل سريع بالعربي

1. نزّل بايثون 3.9 أو أحدث من python.org وعلّم على "Add Python to PATH".
2. افتح CMD في فولدر المشروع واكتب: `pip install -r requirements.txt`
3. شغّل: `python main.py` أو دوس دبل كليك على `run.bat`.
4. من "+ Import photos" أو "Import folder" اختار صورك، والبرنامج هيعمل thumbnails
   ويجيب الوشوش والتاجات واللون والأحداث لوحده.

ملاحظات:
- مفيش إنترنت مطلوب وقت التشغيل، الموديلات جوه فولدر `models`.
- تسمية الشخص مرة واحدة كفاية: أي صورة تانية فيها نفس الوش هتتسمى لوحدها.
- الصور اللي فيها GPS بتتجمع في Places، واللي ملهاش GPS بتروح "Unknown place".
- السلادشو فيه وقت قابل للتغيير (1-15 ثانية) وانتقالات Fade / Slide / Wipe / Zoom / Cut.
