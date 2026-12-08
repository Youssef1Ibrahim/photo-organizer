"""AI engine: face detection, face recognition, image tagging, dominant colors.

- Face detection: YuNet ONNX DNN (cv2.FaceDetectorYN), bundled model file.
  Candidates are filtered (confidence, size, shape, sharpness) so ears and
  blurred smears never become "faces".
- Face recognition: SFace ONNX embeddings (cv2.FaceRecognizerSF). Every face is
  aligned with YuNet's 5 landmarks first, then turned into a 128-number
  embedding. A person is scored on the average of their closest samples, and a
  face only takes that name when the score is above MATCH_SIM and clearly beats
  the runner-up person (MATCH_MARGIN) - an unsure match stays Unnamed.
- Image tagging: SqueezeNet 1.1 ONNX (ImageNet, 1000 classes) via cv2.dnn.
- Dominant color: k-means clustering mapped to a named color family.

All models are local files - no internet needed at demo time.
"""
import os

import cv2
import numpy as np

MATCH_SIM = 0.50           # cosine similarity a face needs to take a person's name
MATCH_MARGIN = 0.10        # ...and it must beat the runner-up person by this much
MATCH_SAMPLES = 3          # a person is scored on the mean of their best N samples
DETECT_SCORE = 0.90        # YuNet confidence: below this it is not a face
MIN_FACE_PX = 64           # smallest accepted face box (pixels)
MIN_SHARPNESS = 60.0       # Laplacian variance of a 96x96 face crop: lower is a smear
CLOSEUP_MIN_SIDE = 200     # smallest copy scanned for a face that fills the frame
FACE_PAD = 0.45            # padding around a face crop (45% of the face size)
FACE_SIZE = 112            # aligned face size expected by SFace
TAG_MIN = 0.05             # a label under this probability is never turned into a tag

_COLOR_FAMILIES = [        # (name, reference RGB)
    ("red", (200, 40, 40)), ("orange", (230, 130, 30)),
    ("yellow", (225, 210, 60)), ("green", (60, 160, 70)),
    ("cyan", (60, 190, 200)), ("blue", (50, 90, 200)),
    ("purple", (140, 70, 170)), ("pink", (230, 140, 180)),
    ("brown", (130, 90, 55)), ("white", (235, 235, 235)),
    ("gray", (128, 128, 128)), ("black", (25, 25, 25)),
]


# Words we are willing to put on a photo, and the ImageNet labels that count as
# them: a label counts when one of its fragments appears in the label text.
TAG_WORDS = {
    "dog": ("retriever", "terrier", "labrador", "mastiff", "bulldog", "poodle",
            "beagle", "chihuahua", "husky", "shepherd", "corgi", "dachshund",
            "pug", "collie", "spaniel", "greyhound", "dane", "pyrenees",
            "boxer", "saint bernard", "eskimo dog", "hairless"),
    "cat": ("tabby", "egyptian cat", "tiger cat", "persian cat", "siamese", "lynx"),
    "car": ("sports car", "convertible", "minivan", "beach wagon", "pickup",
            "limousine", "taxi", "jeep", "racer", "grille", "car wheel"),
    "bird": ("bird", "eagle", "owl", "parrot", "duck", "goose", "hen", "rooster",
             "penguin", "flamingo"),
    "flower": ("daisy", "sunflower", "rose", "orchid", "poppy", "lotus"),
    "mountain": ("alp", "valley", "cliff", "volcano", "promontory", "mountain tent"),
    "beach": ("seashore", "sandbar", "breakwater", "pier", "lakeside", "coral reef"),
    "building": ("palace", "church", "castle", "monastery", "library", "barn",
                 "boathouse", "tower", "lighthouse"),
    "food": ("pizza", "banana", "broccoli", "cheeseburger", "hot dog", "guacamole",
             "espresso", "dough"),
}

ANIMAL_WORDS = ("dog", "cat", "bird")   # not trusted on a photo of a person


def _overlap(a, b):
    """Intersection over union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = float((x2 - x1) * (y2 - y1))
    return inter / float(aw * ah + bw * bh - inter)


def _clamp_box(box, bgr):
    """Keep a box inside the image."""
    h, w = bgr.shape[:2]
    x, y, bw, bh = box
    x, y = max(0, x), max(0, y)
    return (x, y, min(bw, w - x), min(bh, h - y))


class AI:
    def __init__(self, models_dir):
        yunet = os.path.join(models_dir, "face_detection_yunet_2023mar.onnx")
        sface = os.path.join(models_dir, "face_recognition_sface_2021dec_int8.onnx")
        classifier = os.path.join(models_dir, "squeezenet1.1-7.onnx")
        labels_file = os.path.join(models_dir, "imagenet_classes.txt")
        for path in (yunet, classifier, labels_file):
            if not os.path.exists(path):
                raise FileNotFoundError("Missing AI model: " + path)
        self.detector = cv2.FaceDetectorYN.create(yunet, "", (320, 320), 0.6, 0.3, 5000)
        self.net = cv2.dnn.readNetFromONNX(classifier)
        self.labels = open(labels_file).read().splitlines()
        # recognition is optional: without the model the app still detects faces
        self.recognizer = cv2.FaceRecognizerSF.create(sface, "") if os.path.exists(sface) else None

    # ---------------- face detection ----------------

    def detect_faces(self, bgr):
        """Return [{'box': (x, y, w, h), 'row': detection}] for real, usable faces.

        YuNet proposes candidates and each one is filtered so ears, blurred
        patches and tiny background faces never reach the gallery:
          - confidence below DETECT_SCORE is dropped,
          - boxes smaller than MIN_FACE_PX are dropped,
          - boxes that are not roughly square (faces are) are dropped,
          - crops with a flat Laplacian (motion blur, smears) are dropped.

        A face that fills most of the photo - a selfie or a close-up portrait -
        is missed at full size, because YuNet stops seeing a face once it is
        roughly half the picture. When a scan finds nothing the photo is
        scanned again on smaller and smaller copies, which brings the face back
        into the size range the detector handles. The raw detection row is kept
        because it carries the 5 landmarks used for face alignment.
        """
        kept = self._scan(bgr, bgr, 1.0)
        longest = float(max(bgr.shape[1], bgr.shape[0]))
        scale = 1.0
        while not kept and longest * scale / 2.0 >= CLOSEUP_MIN_SIDE:
            scale /= 2.0
            work = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            kept = self._scan(work, bgr, scale)
        return kept

    def _scan(self, work, original, scale):
        """One detection pass. `work` may be a scaled copy of `original`."""
        self.detector.setInputSize((work.shape[1], work.shape[0]))
        _, faces = self.detector.detect(work)
        if faces is None:
            return []
        rows = []
        for f in faces:
            row = np.array(f, dtype=np.float32)
            if scale != 1.0:
                row[:14] = row[:14] / scale      # boxes and landmarks back to full size
            rows.append(row)
        kept = []
        for row in sorted(rows, key=lambda r: -float(r[-1])):
            box = tuple(int(round(float(v))) for v in row[:4])
            if not self._usable_face(original, box, float(row[-1])):
                continue
            if any(_overlap(box, other["box"]) > 0.35 for other in kept):
                continue                          # same face found twice
            kept.append({"box": _clamp_box(box, original), "row": row})
        return kept

    def _usable_face(self, bgr, box, score):
        h, w = bgr.shape[:2]
        x, y, fw, fh = box
        if score < DETECT_SCORE:
            return False
        if min(fw, fh) < MIN_FACE_PX:
            return False
        if not 0.55 <= fw / max(1, fh) <= 1.9:    # an ear or a strip is not a face
            return False
        x, y = max(0, x), max(0, y)
        fw, fh = min(fw, w - x), min(fh, h - y)
        if min(fw, fh) < MIN_FACE_PX:
            return False
        return self._sharpness(bgr, (x, y, fw, fh)) >= MIN_SHARPNESS

    @staticmethod
    def _sharpness(bgr, box, side=96):
        """Laplacian variance of the face crop at a fixed size.

        Measuring at a fixed size keeps the number comparable between a small
        face and a close-up that fills the photo.
        """
        x, y, w, h = box
        crop = bgr[y:y + h, x:x + w]
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def face_crop(self, bgr, box, pad=FACE_PAD):
        """Square crop around a face, padded so the whole head is visible."""
        x, y, w, h = box
        cx, cy = x + w / 2.0, y + h / 2.0
        side = max(w, h) * (1 + 2 * pad)
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
        ih, iw = bgr.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(iw, x1), min(ih, y1)
        return bgr[y0:y1, x0:x1]

    # ---------------- face recognition (SFace embeddings) ----------------

    def align(self, bgr, row):
        """Aligned 112x112 face using the landmarks, or None if unavailable."""
        if self.recognizer is None:
            return None
        try:
            return self.recognizer.alignCrop(bgr, row)
        except cv2.error:
            return None

    def feature(self, aligned_bgr):
        """128-number embedding of an aligned face (None if recognition is off)."""
        if self.recognizer is None or aligned_bgr is None:
            return None
        return self.recognizer.feature(aligned_bgr)

    def similarity(self, feature_a, feature_b):
        """Cosine similarity between two embeddings (1.0 = identical)."""
        if feature_a is None or feature_b is None:
            return -1.0
        return float(self.recognizer.match(
            feature_a, feature_b, cv2.FaceRecognizerSF_FR_COSINE))

    # ---------------- image tagging ----------------

    def classify(self, bgr, topk=5):
        """Plain words for what is in the photo: at most 3, no repeats.

        SqueezeNet only knows 1000 ImageNet labels and most of them are useless
        as a tag ("brown bear", "stage", "carousel"), so the top labels are
        translated through TAG_WORDS into words a person would use. When no
        label matches, the photo gets its dominant colour instead, so no photo
        is left without a tag.

        SqueezeNet also calls people "boxer" or "mastiff", so on a photo with a
        big face in it - a portrait - animal words are thrown away and the photo
        falls back to its colour.
        """
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        self.net.setInput(x.transpose(2, 0, 1)[None])
        out = self.net.forward().flatten()
        e = np.exp(out - out.max())
        probs = e / e.sum()
        top = probs.argsort()[::-1][:topk]
        words = []
        for i in top:
            if probs[i] < TAG_MIN:
                continue
            label = " " + self.labels[i].lower() + " "
            for word, parts in TAG_WORDS.items():
                if word not in words and any(" " + p + " " in label for p in parts):
                    words.append(word)
        words = words[:3]
        if any(w in ANIMAL_WORDS for w in words) and self._portrait(bgr):
            words = [w for w in words if w not in ANIMAL_WORDS]
        return words or [self.dominant_color_family(bgr)]

    def _portrait(self, bgr):
        """True when a face fills a good part of the photo.

        The check runs on a small copy: a face that covers 5% of the photo is
        still easy to find there, and a full-size scan of a 12 megapixel photo
        costs a second.
        """
        h, w = bgr.shape[:2]
        scale = 800.0 / max(h, w)
        small = bgr if scale >= 1.0 else cv2.resize(
            bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        for face in self.detect_faces(small):
            x, y, fw, fh = face["box"]
            if fw * fh >= 0.05 * sw * sh:
                return True
        return False

    # ---------------- dominant color ----------------

    def dominant_color_family(self, bgr):
        """Name the main color of a photo. Every pixel of a small copy is put
        into a color family from its hue / saturation / brightness; the family
        with the most pixels wins. Skin tones are ignored (so faces and
        close-ups do not turn into 'pink' or 'orange') and the photo centre
        counts a little more than the edges."""
        small = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        hue = hsv[:, 0] * 2.0              # degrees 0-360
        sat = hsv[:, 1] / 255.0
        val = hsv[:, 2] / 255.0
        n = len(hue)
        fam = np.full(n, "gray", dtype=object)
        neutral = sat < 0.16
        fam[neutral & (val >= 0.82)] = "white"
        fam[neutral & (val < 0.22)] = "black"
        dark = val < 0.16
        colored = ~neutral & ~dark
        bands = [("red", 0, 14), ("orange", 14, 40), ("yellow", 40, 68),
                 ("green", 68, 165), ("cyan", 165, 200), ("blue", 200, 255),
                 ("purple", 255, 290), ("pink", 290, 346), ("red", 346, 361)]
        for name, lo, hi in bands:
            fam[colored & (hue >= lo) & (hue < hi)] = name
        # dark/dull orange-ish = brown
        brownish = colored & (hue >= 10) & (hue < 50) & (val < 0.55)
        fam[brownish] = "brown"
        fam[dark] = "black"
        # skin tones: ignored
        skin = (hue >= 5) & (hue <= 40) & (sat >= 0.15) & (sat <= 0.68) & (val >= 0.30)
        yy, xx = np.mgrid[0:96, 0:96]
        weight = (1.0 - 0.5 * (((yy - 47.5) ** 2 + (xx - 47.5) ** 2) / (2 * 47.5 ** 2))).reshape(-1)
        weight = np.where(skin, 0.0, weight)
        if weight.sum() < 0.1 * n:          # nearly all skin (portrait close-up)
            weight = np.ones(n)
        names = ["red", "orange", "yellow", "green", "cyan", "blue", "purple",
                 "pink", "brown", "white", "gray", "black"]
        share = {k: float(weight[fam == k].sum()) for k in names}
        total = sum(share.values()) or 1.0
        # a real color wins over gray/white/black unless it is only a small part
        for k in names[:9]:
            share[k] *= 1.6
        best = max(names, key=lambda k: share[k])
        return best
