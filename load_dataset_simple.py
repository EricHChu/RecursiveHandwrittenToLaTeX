# Streamlined handwritten math dataset loader with only two public functions:
#   - load_atomic_dataset(images_per_class)
#   - load_struct_dataset(images_per_class)
#
# Automatically downloads, filters, normalizes, and caches MNIST, EMNIST ByClass,
# HASYv2, CROHME+, and MathWriting 2024 using fixed defaults.

from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import os
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
from skimage.morphology import skeletonize

# --- 1. Vocabulary and fixed paths ---

# 26 atomic classes (\times excluded; uses \ast and \cdot)
ATOMIC_CLASSES = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "a", "b", "c", "e", "n", "x", "y", "z",
    "+", "-", "\\ast", "\\cdot", "\\div", "=", "(", ")",
]
ATOMIC_TO_IDX = {sym: i for i, sym in enumerate(ATOMIC_CLASSES)}

# 6 top-level layout classes for structural classification
STRUCT_CLASSES = ["ATOMIC", "SEQUENCE", "FRACTION", "EXPONENT", "SUBSCRIPT", "SQRT"]
STRUCT_TO_IDX = {name: i for i, name in enumerate(STRUCT_CLASSES)}

# Allowed symbols when filtering full LaTeX equations
ALLOWED_ATOM_CHARS = set("0123456789abcenxyz+-*=()")
ALLOWED_CMDS = {"\\ast", "\\cdot", "\\div", "\\frac", "\\sqrt"}

# Maps HASYv2 and CROHME+ symbol strings to canonical atomic labels
SYMBOL_MAP = {
    **{c: c for c in "0123456789abcenxyz+-=()"},
    "*": "\\ast",
    "\\ast": "\\ast",
    "\\cdot": "\\cdot",
    "\\div": "\\div",
}

# Fixed cache paths and archive download URLs
RAW_DIR = Path("data/raw_downloads")
ATOMIC_NPZ = Path("data/mega_atomic/mega_dataset_simple.npz")
FILTERED_DIR = Path("data/filtered_equations")

URLS = {
    "hasyv2": "https://zenodo.org/records/259444/files/HASYv2.tar.bz2?download=1",
    "crohme": "https://zenodo.org/api/records/14968570/files/CROHME+.zip/content",
    "mathwriting": "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz",
}


# --- 2. Download helpers ---

# Downloads a URL to dest using a temporary .part file so partial downloads never corrupt cache
# Params: url is the download link, dest is the target Path, label is a short log name
# Returns: Path to the local file
def _download(url, dest, label):
    dest = Path(dest)
    # Reuse file immediately if already downloaded
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [{label}] Downloading {url} ...", flush=True)

    # Stream file in 256 KB chunks into temp file, then atomically rename
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


# Ensures HASYv2 is downloaded and extracted locally
# Params: none
# Returns: Path to the folder containing hasy-data-labels.csv
def _ensure_hasyv2():
    target = RAW_DIR / "hasyv2"
    # Check if already extracted
    found = list(target.rglob("hasy-data-labels.csv")) if target.exists() else []
    if found:
        return found[0].parent

    # Download archive if needed and extract into data/raw_downloads/hasyv2
    archive = _download(URLS["hasyv2"], RAW_DIR / "HASYv2.tar.bz2", "HASYv2")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(path=target)
    return next(target.rglob("hasy-data-labels.csv")).parent


# Finds a local copy of CROHME+.zip or mathwriting-2024.tgz, or downloads it
# Params: name is "crohme" or "mathwriting"
# Returns: Path to the local archive
def _ensure_archive(name):
    filename = "CROHME+.zip" if name == "crohme" else "mathwriting-2024.tgz"
    # Check repo root and raw cache directory before downloading
    for cand in (Path(filename), RAW_DIR / filename, Path(__file__).resolve().parent / filename):
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return _download(URLS[name], RAW_DIR / filename, name.upper())


# --- 3. Image preprocessing and InkML rendering ---

# Crops an ink-high image tightly around foreground pixels
# Params: img is 2D float32 [0,1], threshold is ink cutoff, margin is border pixels to keep
# Returns: cropped 2D numpy array
def _crop_tight(img, threshold=0.15, margin=1):
    mask = img > threshold
    if not np.any(mask):
        return img
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(img.shape[0], int(ys.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(img.shape[1], int(xs.max()) + 1 + margin)
    return img[y0:y1, x0:x1]


# Resizes an image keeping its aspect ratio and centers it in a 32x32 square
# Params: img is 2D float32 array, size is target square side, pad is border margin ratio
# Returns: (size, size) float32 array in [0, 1]
def _pad_square(img, size=32, pad=0.12):
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.float32)

    # Fit longest side inside the inner padded box
    inner = max(2, int(round(size * (1.0 - 2.0 * pad))))
    scale = inner / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img.astype(np.float32), (nw, nh), interpolation=interp)

    # Paste centered on a blank background
    out = np.zeros((size, size), dtype=np.float32)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    return np.clip(out, 0.0, 1.0)


# Crops, pads to 32x32, and harmonizes stroke thickness across datasets
# Params: ink is 2D float32 [0,1] (ink=1), is_dot preserves \cdot as a solid circle
# Returns: (sq32, raw_w, raw_h) tuple, or None if blank
def _normalize_glyph(ink, is_dot=False):
    # Reject empty images and peak-normalize intensity to [0, 1]
    arr = np.clip(ink.astype(np.float32), 0.0, 1.0)
    mx = float(arr.max())
    if mx < 0.12:
        return None
    arr = arr / mx

    # Tightly crop and record original (width, height) before square padding
    tight = _crop_tight(arr, threshold=0.18, margin=1)
    raw_h, raw_w = int(tight.shape[0]), int(tight.shape[1])
    sq = _pad_square(tight, size=32, pad=0.12)

    # Equalize stroke thickness so MNIST/EMNIST/HASYv2/CROHME+ look drawn with the same pen
    binary = sq > 0.28
    if not np.any(binary):
        return None
    if is_dot:
        # Keep \cdot as a compact dot instead of thinning to 1 pixel
        out = cv2.GaussianBlur(binary.astype(np.float32), (3, 3), sigmaX=0.7)
    else:
        # Thin to 1px skeleton, uniformly dilate with a 3x3 ellipse, then soften edges
        skel = skeletonize(binary).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(skel, kernel, iterations=1).astype(np.float32)
        out = cv2.GaussianBlur(dilated, (3, 3), sigmaX=0.55)

    peak = float(out.max())
    if peak > 1e-6:
        out = out / peak
    return np.clip(out, 0.0, 1.0).astype(np.float32), raw_w, raw_h


# Parses an InkML file path or XML bytes into 2D strokes and its top-level LaTeX label
# Params: source is a Path/str or raw XML bytes, want_strokes toggles stroke parsing
# Returns: (strokes, label) where strokes is a list of (N, 2) float32 arrays
def _parse_inkml(source, want_strokes=True):
    raw = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    try:
        root = ET.fromstring(raw)
    except Exception:
        return [], None

    # Read ONLY direct children of <ink> so nested CROHME+ <traceGroup> tags don't overwrite truth
    anns, strokes = {}, []
    for elem in root:
        tag = elem.tag.split("}")[-1]
        if tag == "annotation" and elem.text:
            anns[(elem.get("type") or "").strip().lower()] = elem.text.strip()
        elif want_strokes and tag == "trace" and elem.text:
            pts = []
            for tok in elem.text.split(","):
                coords = tok.strip().split()
                if len(coords) >= 2:
                    try:
                        pts.append((float(coords[0]), float(coords[1])))
                    except ValueError:
                        continue
            if pts:
                strokes.append(np.array(pts, dtype=np.float32))

    # Pick highest-priority label: normalizedLabel -> truth -> label
    label = next((anns[k] for k in ("normalizedlabel", "truth", "label") if anns.get(k)), None)
    return strokes, label


# Renders 2D pen strokes into an antialiased float32 grayscale image (1.0 = ink, 0.0 = bg)
# Params: strokes is list of (N, 2) arrays; if fit_max_side=True scales longest side to target_h
# Returns: 2D float32 array in [0, 1], or None if strokes is empty
def _render_strokes(strokes, target_h=96, max_w=520, margin=10, thickness=3, fit_max_side=False):
    if not strokes:
        return None

    # Compute global bounding box across all strokes
    all_pts = np.vstack(strokes)
    xmin, ymin = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    xmax, ymax = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    w_raw = max(xmax - xmin, 1e-3)
    h_raw = max(ymax - ymin, 1e-3)

    # Scale either by longest side (for isolated symbols) or by height with a max width clamp
    if fit_max_side:
        scale = float(target_h) / max(w_raw, h_raw)
    else:
        scale = float(target_h) / h_raw
        if w_raw * scale > max_w - 2 * margin:
            scale = (max_w - 2 * margin) / w_raw

    # Allocate blank canvas and draw every stroke
    w_out = max(4, int(np.ceil(w_raw * scale)) + 2 * margin)
    h_out = max(4, int(np.ceil(h_raw * scale)) + 2 * margin)
    canvas = np.zeros((h_out, w_out), dtype=np.uint8)

    for st in strokes:
        pts = np.empty_like(st)
        pts[:, 0] = (st[:, 0] - xmin) * scale + margin
        pts[:, 1] = (st[:, 1] - ymin) * scale + margin
        ipts = np.round(pts).astype(np.int32)
        if len(ipts) == 1:
            cv2.circle(canvas, tuple(ipts[0]), max(1, thickness // 2), 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [ipts], False, 255, thickness=thickness, lineType=cv2.LINE_AA)
    return canvas.astype(np.float32) / 255.0


# --- 4. Strict LaTeX validator and root structure classifier ---

# Cleans and strictly tokenizes a LaTeX string to our 26 atoms + 5 allowed structures
# Params: latex is a raw LaTeX string
# Returns: (cleaned_str, token_list) if valid and brace-balanced, else (None, None)
def _tokenize_latex(latex):
    if not latex:
        return None, None
    s = latex.strip()
    # Strip optional outer $$ ... $$ or $ ... $ math-mode wrappers
    if s.startswith("$$") and s.endswith("$$"):
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    # Remove cosmetic LaTeX spacing/sizing commands
    for drop in ("\\left", "\\right", "\\,", "\\;", "\\:", "\\!", "\\ "):
        s = s.replace(drop, "")
    if not s:
        return None, None

    # Lex into allowed commands, atomic characters, and structure operators
    tokens, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
        elif c == "\\":
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            cmd = s[i:j]
            if cmd not in ALLOWED_CMDS:
                return None, None
            tokens.append(cmd)
            i = j
        elif c in ALLOWED_ATOM_CHARS or c in "{}^_":
            tokens.append(c)
            i += 1
        else:
            return None, None

    # Verify curly braces are balanced
    depth = 0
    for t in tokens:
        depth += 1 if t == "{" else (-1 if t == "}" else 0)
        if depth < 0:
            return None, None
    return (s, tokens) if depth == 0 else (None, None)


# Advances past one LaTeX argument ({...}, \frac, \sqrt, or a single token)
# Params: tokens is the token list, pos is the starting index
# Returns: index immediately after the consumed argument, or None if invalid
def _consume_group(tokens, pos):
    n = len(tokens)
    if pos >= n:
        return None
    if tokens[pos] == "{":
        depth = 0
        for i in range(pos, n):
            depth += 1 if tokens[i] == "{" else (-1 if tokens[i] == "}" else 0)
            if depth == 0:
                return i + 1
        return None
    if tokens[pos] == "\\frac":
        p1 = _consume_group(tokens, pos + 1)
        return _consume_group(tokens, p1) if p1 is not None else None
    if tokens[pos] == "\\sqrt":
        return _consume_group(tokens, pos + 1)
    return None if tokens[pos] in {"}", "^", "_"} else pos + 1


# Classifies the top-level layout structure of a LaTeX expression
# Params: latex is a LaTeX string
# Returns: ATOMIC, SEQUENCE, FRACTION, EXPONENT, SUBSCRIPT, SQRT, MIXED_SCRIPT, or None
def _classify_structure(latex):
    _, tokens = _tokenize_latex(latex)
    if not tokens:
        return None

    # Unwrap redundant outermost { ... } braces that enclose the entire expression
    while len(tokens) >= 2 and tokens[0] == "{" and _consume_group(tokens, 0) == len(tokens):
        tokens = tokens[1:-1]
    if not tokens:
        return None

    # Parse top-level terms left-to-right, attaching any trailing ^ or _ scripts to their base
    items, pos, n = [], 0, len(tokens)
    while pos < n:
        tok = tokens[pos]
        if tok == "\\frac":
            p1 = _consume_group(tokens, pos + 1)
            nxt = _consume_group(tokens, p1) if p1 is not None else None
            kind = "FRACTION"
        elif tok == "\\sqrt":
            nxt = _consume_group(tokens, pos + 1)
            kind = "SQRT"
        elif tok == "{":
            nxt = _consume_group(tokens, pos)
            kind = "GROUP"
        elif tok == "(":
            # Treat (...) as one grouped base if directly followed by ^ or _ (e.g. (x+1)^{2})
            depth, p_end = 0, None
            for i in range(pos, n):
                depth += 1 if tokens[i] == "(" else (-1 if tokens[i] == ")" else 0)
                if depth == 0:
                    p_end = i + 1
                    break
            if p_end is not None and p_end < n and tokens[p_end] in {"^", "_"}:
                kind, nxt = "GROUP", p_end
            else:
                kind, nxt = "ATOMIC", pos + 1
        elif tok in {"^", "_", "}"}:
            return None
        else:
            kind, nxt = "ATOMIC", pos + 1

        if nxt is None:
            return None

        # Attach any trailing superscripts / subscripts to this base item
        has_sup, has_sub = False, False
        while nxt < n and tokens[nxt] in {"^", "_"}:
            op = tokens[nxt]
            nxt = _consume_group(tokens, nxt + 1)
            if nxt is None:
                return None
            has_sup = has_sup or (op == "^")
            has_sub = has_sub or (op == "_")

        if has_sup and has_sub:
            kind = "MIXED_SCRIPT"
        elif has_sup:
            kind = "EXPONENT"
        elif has_sub:
            kind = "SUBSCRIPT"

        items.append(kind)
        pos = nxt

    if not items:
        return None
    return "SEQUENCE" if (len(items) > 1 or items[0] == "GROUP") else items[0]


# --- 5. Atomic dataset pullers, augmentation, and loader ---

# Loads MNIST digits (0-9) and EMNIST ByClass (digits + a,b,c,e,n,x,y,z) via torchvision
# Params: tr_cap/te_cap are per-class caps, rng is numpy Generator
# Returns: (tr_buckets, te_buckets) lists of per-source dicts mapping sym -> [(img, src)]
def _pull_mnist_and_emnist(tr_cap, te_cap, rng):
    from torchvision.datasets import MNIST, EMNIST

    wanted_emnist = set("0123456789abcenxyz")
    tr_m, te_m = defaultdict(list), defaultdict(list)
    tr_e, te_e = defaultdict(list), defaultdict(list)

    # Pull official train and test splits for MNIST (0-9)
    for is_train, cap, bucket in [(True, tr_cap, tr_m), (False, te_cap, te_m)]:
        ds = MNIST(root=str(RAW_DIR / "mnist"), train=is_train, download=True)
        data, targets = ds.data.numpy(), ds.targets.numpy()
        for d in range(10):
            idxs = np.where(targets == d)[0]
            rng.shuffle(idxs)
            for idx in idxs[:cap]:
                bucket[str(d)].append((data[idx].astype(np.float32) / 255.0, "mnist"))

    # Pull official train and test splits for EMNIST ByClass, transposing (.T) to fix orientation
    for is_train, cap, bucket in [(True, tr_cap, tr_e), (False, te_cap, te_e)]:
        ds = EMNIST(root=str(RAW_DIR / "emnist"), split="byclass", train=is_train, download=True)
        data, targets = ds.data.numpy(), ds.targets.numpy()
        for cls_idx, ch in enumerate(ds.classes):
            if ch not in wanted_emnist:
                continue
            idxs = np.where(targets == cls_idx)[0]
            rng.shuffle(idxs)
            for idx in idxs[:cap]:
                bucket[ch].append((data[idx].T.astype(np.float32) / 255.0, "emnist"))

    return [tr_m, tr_e], [te_m, te_e]


# Loads HASYv2 symbols using a per-class ~80/20 split (writer-disjoint for named users)
# Params: tr_cap/te_cap are per-class caps, rng is numpy Generator
# Returns: (train_by_cls, test_by_cls) dicts mapping sym -> [(img, "hasyv2")]
def _pull_hasyv2(tr_cap, te_cap, rng):
    root = _ensure_hasyv2()
    paths_by_cls_user = defaultdict(lambda: defaultdict(list))

    # Group matching HASYv2 image paths by canonical symbol and writer user_id
    with open(root / "hasy-data-labels.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lx = row["latex"].strip()
            if lx not in SYMBOL_MAP:
                continue
            img_path = (root / row["path"].strip()).resolve()
            if not img_path.exists():
                img_path = root / "hasy-data" / Path(row["path"].strip()).name
            if img_path.exists():
                paths_by_cls_user[SYMBOL_MAP[lx]][row.get("user_id", "unknown").strip()].append(img_path)

    tr_out, te_out = defaultdict(list), defaultdict(list)
    split_rng = np.random.default_rng(42)

    # Split each symbol ~80/20: keep named writers whole, and split any bulk anonymous bucket (>50%)
    for sym, user_map in sorted(paths_by_cls_user.items()):
        total = sum(len(ps) for ps in user_map.values())
        target_test = max(1, int(round(total * 0.20)))

        named, bulk = [], []
        for uid in sorted(user_map.keys()):
            if len(user_map[uid]) > total * 0.50:
                bulk.extend(user_map[uid])
            else:
                named.append(uid)

        split_rng.shuffle(named)
        tr_paths, te_paths = [], []
        for uid in named:
            (te_paths if len(te_paths) < target_test else tr_paths).extend(user_map[uid])

        if bulk:
            split_rng.shuffle(bulk)
            need = max(0, target_test - len(te_paths))
            te_paths.extend(bulk[:need])
            tr_paths.extend(bulk[need:])

        # Cap and invert polarity (black-on-white -> ink=1.0, bg=0.0)
        rng.shuffle(tr_paths)
        rng.shuffle(te_paths)
        for paths, cap, bucket in [(tr_paths, tr_cap, tr_out), (te_paths, te_cap, te_out)]:
            for p in paths[:cap]:
                im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    bucket[sym].append((1.0 - im.astype(np.float32) / 255.0, "hasyv2"))

    return tr_out, te_out


# Extracts per-symbol <traceGroup> glyphs from CROHME+ gen_* splits (file-disjoint 80/20 split)
# Params: tr_cap/te_cap are per-class caps, rng is numpy Generator
# Returns: (train_by_cls, test_by_cls) dicts mapping sym -> [(img, "crohme")]
def _pull_crohme_atomic(tr_cap, te_cap, rng):
    _ensure_filtered_equations()
    crohme_root = FILTERED_DIR / "crohme"

    # Use ONLY gen_* training folders so val/ and test/ equations never leak into atomic splits
    files = []
    for sub in sorted(crohme_root.iterdir()):
        if sub.is_dir() and sub.name.startswith("gen_"):
            files.extend(sorted(sub.glob("*.inkml")))

    # Deterministic 80/20 file-disjoint split
    file_rng = np.random.default_rng(42)
    file_rng.shuffle(files)
    n_test = max(1, int(round(len(files) * 0.20)))
    splits = [("test", files[:n_test], te_cap), ("train", files[n_test:], tr_cap)]

    expected = set("0123456789abcenxyz+-=()")
    tr_out, te_out = defaultdict(list), defaultdict(list)

    for split_name, split_files, cap in splits:
        bucket = tr_out if split_name == "train" else te_out
        shuffled = list(split_files)
        rng.shuffle(shuffled)

        for p in shuffled:
            # Stop scanning early once all 23 CROHME-covered classes hit cap
            if all(len(bucket[s]) >= cap for s in expected):
                break
            try:
                root = ET.parse(str(p)).getroot()
            except Exception:
                continue

            # Index strokes by trace id attribute
            traces = {}
            for el in root.iter():
                if el.tag.endswith("trace") and el.text and el.get("id") is not None:
                    pts = [tuple(map(float, tok.split()[:2])) for tok in el.text.split(",") if len(tok.split()) >= 2]
                    if pts:
                        traces[el.get("id")] = np.array(pts, dtype=np.float32)

            # Render each leaf <traceGroup> whose truth label is in our atomic vocabulary
            for tg in root.iter():
                if not tg.tag.endswith("traceGroup"):
                    continue
                refs = [ch.get("traceDataRef") for ch in tg if ch.tag.endswith("traceView") and ch.get("traceDataRef")]
                if not refs:
                    continue
                lbl = next((ch.text.strip() for ch in tg if ch.tag.endswith("annotation") and ch.get("type") == "truth" and ch.text), None)
                if lbl not in SYMBOL_MAP:
                    continue
                sym = SYMBOL_MAP[lbl]
                if len(bucket[sym]) >= cap:
                    continue

                sym_strokes = [traces[r] for r in refs if r in traces]
                if not sym_strokes:
                    continue
                # Skip ultra-wide fraction bars mislabeled as '-'
                if sym == "-":
                    pts = np.vstack(sym_strokes)
                    if len(sym_strokes) != 1 or (pts[:, 0].max() - pts[:, 0].min()) / max(1e-3, pts[:, 1].max() - pts[:, 1].min()) > 16.0:
                        continue

                img = _render_strokes(sym_strokes, target_h=44, margin=4, thickness=2, fit_max_side=True)
                if img is not None:
                    bucket[sym].append((img, "crohme"))

    return tr_out, te_out


# Applies gentle handwriting jitter (rotation, shear, scale, shift) to one training symbol
# Params: ink is 2D float32 [0,1], sym is canonical label, rng is numpy Generator
# Returns: augmented 2D float32 [0, 1] image
def _augment_glyph(ink, sym, rng):
    h, w = ink.shape[:2]
    cx, cy = w * 0.5, h * 0.5

    # Keep dots (\cdot) and flat bars ('-', '=') gentler so their shapes stay valid
    if sym == "\\cdot":
        angle, shear, scale = 0.0, 0.0, float(rng.uniform(0.85, 1.15))
    elif sym in {"-", "="}:
        angle, shear, scale = float(rng.uniform(-4, 4)), float(rng.uniform(-0.05, 0.05)), float(rng.uniform(0.88, 1.12))
    else:
        angle, shear, scale = float(rng.uniform(-11, 11)), float(rng.uniform(-0.12, 0.12)), float(rng.uniform(0.88, 1.12))

    # Build combined 2x3 affine matrix and warp onto black background
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[0, 1] += shear
    M[0, 2] += float(rng.uniform(-0.06 * w, 0.06 * w)) - shear * cy
    M[1, 2] += float(rng.uniform(-0.06 * h, 0.06 * h))
    warped = cv2.warpAffine(ink.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    return np.clip(warped, 0.0, 1.0)


# Merges per-source buckets round-robin up to cap per class, optionally topping up train via augmentation
# Params: buckets is list of source dicts, cap is target count per class, rng is Generator, augment tops up short classes
# Returns: flat list of (ink_img, sym, source_name) tuples
def _merge_and_fill(buckets, cap, rng, augment=False):
    items = []
    for sym in ATOMIC_CLASSES:
        # Shuffle each non-empty source pool for this symbol
        pools = [list(b[sym]) for b in buckets if b.get(sym)]
        if not pools:
            continue
        for pool in pools:
            rng.shuffle(pool)

        # Draw round-robin across sources with automatic backfill until cap is reached
        picked, cursors = [], [0] * len(pools)
        while len(picked) < cap:
            progressed = False
            for i, pool in enumerate(pools):
                if cursors[i] < len(pool) and len(picked) < cap:
                    picked.append(pool[cursors[i]])
                    cursors[i] += 1
                    progressed = True
            if not progressed:
                break

        # Top up underrepresented training classes using gentle jitter (tagged "<src>_aug")
        if augment and len(picked) < cap:
            real_count = len(picked)
            for _ in range(cap - real_count):
                base_img, base_src = picked[int(rng.integers(0, real_count))]
                picked.append((_augment_glyph(base_img, sym, rng), f"{base_src}_aug"))

        for img, src in picked:
            items.append((img, sym, src))
    return items


# Downloads, normalizes, stroke-harmonizes, and loads the 26-class atomic symbol dataset
# Params: images_per_class is training images per class (test split uses images_per_class // 4, real-only)
# Returns: dict with X_train/X_test (N,32,32), y, raw_wh, src, classes, and counts
def load_atomic_dataset(images_per_class=800):
    test_per_class = max(1, images_per_class // 4)
    rng = np.random.default_rng(42)

    # Reuse cached .npz if it already has enough training samples for every class
    if ATOMIC_NPZ.exists():
        z = np.load(ATOMIC_NPZ, allow_pickle=False)
        cached_tr_counts = Counter(z["y_train"].tolist())
        cached_te_counts = Counter(z["y_test"].tolist())
        if len(cached_tr_counts) == len(ATOMIC_CLASSES) and min(cached_tr_counts.values()) >= images_per_class and max(cached_te_counts.values()) >= test_per_class:
            # Subsample deterministically, preferring real images before _aug images
            def _sub(X, y, wh, src, cap):
                keep = []
                for c in range(len(ATOMIC_CLASSES)):
                    idxs = np.where(y == c)[0]
                    real = [int(i) for i in idxs if not str(src[i]).endswith("_aug")]
                    aug = [int(i) for i in idxs if str(src[i]).endswith("_aug")]
                    rng.shuffle(real); rng.shuffle(aug)
                    keep.extend((real + aug)[:cap])
                rng.shuffle(keep)
                arr = np.array(keep, dtype=np.int64)
                return X[arr], y[arr], wh[arr], src[arr]

            X_tr, y_tr, wh_tr, src_tr = _sub(z["X_train"], z["y_train"], z["raw_wh_train"], z["src_train"], images_per_class)
            X_te, y_te, wh_te, src_te = _sub(z["X_test"], z["y_test"], z["raw_wh_test"], z["src_test"], test_per_class)
            return {
                "X_train": X_tr, "y_train": y_tr, "raw_wh_train": wh_tr, "src_train": src_tr,
                "X_test": X_te, "y_test": y_te, "raw_wh_test": wh_te, "src_test": src_te,
                "classes": list(ATOMIC_CLASSES),
                "counts": {
                    "train": {ATOMIC_CLASSES[k]: int(v) for k, v in sorted(Counter(y_tr.tolist()).items())},
                    "test": {ATOMIC_CLASSES[k]: int(v) for k, v in sorted(Counter(y_te.tolist()).items())},
                },
            }

    # Pull raw samples from MNIST, EMNIST ByClass, HASYv2, and CROHME+
    print(f"Building atomic dataset (train={images_per_class}/class, test={test_per_class}/class) ...", flush=True)
    tr_buckets, te_buckets = _pull_mnist_and_emnist(images_per_class, test_per_class, rng)
    tr_h, te_h = _pull_hasyv2(images_per_class, test_per_class, rng)
    tr_c, te_c = _pull_crohme_atomic(images_per_class, test_per_class, rng)
    tr_buckets.extend([tr_h, tr_c])
    te_buckets.extend([te_h, te_c])

    # Balance across sources and augment ONLY underrepresented training classes
    raw_train = _merge_and_fill(tr_buckets, images_per_class, rng, augment=True)
    raw_test = _merge_and_fill(te_buckets, test_per_class, rng, augment=False)

    # Normalize and stroke-harmonize every image into 32x32 float32 arrays
    splits = {}
    for name, raw_items in [("train", raw_train), ("test", raw_test)]:
        rng.shuffle(raw_items)
        imgs, ys, whs, srcs = [], [], [], []
        for ink, sym, src in raw_items:
            res = _normalize_glyph(ink, is_dot=(sym == "\\cdot"))
            if res is None:
                continue
            sq, rw, rh = res
            imgs.append(sq)
            ys.append(ATOMIC_TO_IDX[sym])
            whs.append((rw, rh))
            srcs.append(src)
        splits[name] = (
            np.stack(imgs).astype(np.float32),
            np.array(ys, dtype=np.int64),
            np.array(whs, dtype=np.int32),
            np.array(srcs),
        )

    X_tr, y_tr, wh_tr, src_tr = splits["train"]
    X_te, y_te, wh_te, src_te = splits["test"]

    # Cache compact .npz for instant future loads
    ATOMIC_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ATOMIC_NPZ,
        X_train=X_tr, y_train=y_tr, raw_wh_train=wh_tr, src_train=src_tr,
        X_test=X_te, y_test=y_te, raw_wh_test=wh_te, src_test=src_te,
        classes=np.array(ATOMIC_CLASSES),
    )

    return {
        "X_train": X_tr, "y_train": y_tr, "raw_wh_train": wh_tr, "src_train": src_tr,
        "X_test": X_te, "y_test": y_te, "raw_wh_test": wh_te, "src_test": src_te,
        "classes": list(ATOMIC_CLASSES),
        "counts": {
            "train": {ATOMIC_CLASSES[k]: int(v) for k, v in sorted(Counter(y_tr.tolist()).items())},
            "test": {ATOMIC_CLASSES[k]: int(v) for k, v in sorted(Counter(y_te.tolist()).items())},
        },
    }


# --- 6. Equation filtering and structural dataset loader ---

# Stream-filters MathWriting and CROHME+ if manifests don't exist yet, then loads all rows
# Params: none
# Returns: list of manifest dicts with absolute InkML paths
def _ensure_filtered_equations():
    FILTERED_DIR.mkdir(parents=True, exist_ok=True)

    # Filter MathWriting 2024 if not already cached on disk
    mw_manifest = FILTERED_DIR / "mathwriting" / "manifest.jsonl"
    if not mw_manifest.exists():
        tgz = _ensure_archive("mathwriting")
        rows = []
        with tarfile.open(tgz, "r|gz") as tf:
            for m in tf:
                parts = m.name.split("/")
                if len(parts) < 3 or not m.isfile() or not m.name.endswith(".inkml") or parts[1] not in {"train", "valid", "test", "synthetic"}:
                    continue
                raw = tf.extractfile(m).read()
                _, label = _parse_inkml(raw, want_strokes=False)
                clean, toks = _tokenize_latex(label)
                if not clean or len(clean) > 80 or sum(t not in {"{", "}", "^", "_", "\\frac", "\\sqrt"} for t in toks) < 2:
                    continue
                out_dir = FILTERED_DIR / "mathwriting" / parts[1]
                out_dir.mkdir(parents=True, exist_ok=True)
                fname = os.path.basename(m.name)
                (out_dir / fname).write_bytes(raw)
                rows.append({"source": "mathwriting", "split": parts[1], "path": f"mathwriting/{parts[1]}/{fname}", "latex": clean})
        mw_manifest.parent.mkdir(parents=True, exist_ok=True)
        mw_manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Filter CROHME+ if not already cached on disk
    cr_manifest = FILTERED_DIR / "crohme" / "manifest.jsonl"
    if not cr_manifest.exists():
        czip = _ensure_archive("crohme")
        rows, seen = [], set()
        with zipfile.ZipFile(czip) as zf:
            for name in zf.namelist():
                if not name.endswith(".inkml") or name.startswith("__MACOSX"):
                    continue
                raw = zf.read(name)
                _, label = _parse_inkml(raw, want_strokes=False)
                clean, toks = _tokenize_latex(label)
                if not clean or len(clean) > 80 or sum(t not in {"{", "}", "^", "_", "\\frac", "\\sqrt"} for t in toks) < 2:
                    continue
                parts = [p for p in name.split("/") if p]
                split = parts[1] if len(parts) >= 3 else "train"
                fname = parts[-1] if (split, parts[-1]) not in seen else f"{parts[-2]}_{parts[-1]}"
                seen.add((split, fname))
                out_dir = FILTERED_DIR / "crohme" / split
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / fname).write_bytes(raw)
                rows.append({"source": "crohme", "split": split, "path": f"crohme/{split}/{fname}", "latex": clean})
        cr_manifest.parent.mkdir(parents=True, exist_ok=True)
        cr_manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Load all rows from both manifests with resolved file paths
    all_rows = []
    for mp in (mw_manifest, cr_manifest):
        for line in mp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row["abs_path"] = str((FILTERED_DIR / row["path"]).resolve())
                all_rows.append(row)
    return all_rows


# Loads the 6-class structural layout dataset (ATOMIC, SEQUENCE, FRACTION, EXPONENT, SUBSCRIPT, SQRT)
# Params: images_per_class is training images per structural class (test uses images_per_class // 4)
# Returns: dict with X_train/X_test (list of 2D float32 arrays), y, meta, classes, and counts
def load_struct_dataset(images_per_class=400):
    test_per_class = max(1, images_per_class // 4)
    rng = np.random.default_rng(42)
    rows = _ensure_filtered_equations()

    # Bucket equations by top-level structure into eval, real-train, and synthetic-train pools
    eq_structs = ["SEQUENCE", "FRACTION", "EXPONENT", "SUBSCRIPT", "SQRT"]
    ev_pool, real_pool, syn_pool = defaultdict(list), defaultdict(list), defaultdict(list)

    for r in rows:
        st = _classify_structure(r["latex"])
        if st not in eq_structs:
            continue
        sp = r["split"].lower()
        if sp in {"valid", "val", "test"}:
            ev_pool[st].append(r)
        elif sp == "synthetic" or sp.startswith("gen_") or "syntactic" in sp:
            syn_pool[st].append(r)
        else:
            real_pool[st].append(r)

    X_tr, y_tr, m_tr = [], [], []
    X_te, y_te, m_te = [], [], []

    # Sample strictly disjoint test & train sets for each of the 5 equation structures
    for st in eq_structs:
        cls_idx = STRUCT_TO_IDX[st]
        ev, tr_real, tr_syn = list(ev_pool[st]), list(real_pool[st]), list(syn_pool[st])
        rng.shuffle(ev); rng.shuffle(tr_real); rng.shuffle(tr_syn)

        # Build test set first (official eval splits, then disjoint holdout if needed)
        chosen_te = ev[:test_per_class]
        need = test_per_class - len(chosen_te)
        if need > 0 and tr_real:
            take = min(need, max(1, len(tr_real) // 4) if len(tr_real) < test_per_class * 2 else need)
            chosen_te.extend(tr_real[:take])
            tr_real = tr_real[take:]
            need = test_per_class - len(chosen_te)
        if need > 0 and tr_syn:
            take = min(need, max(1, len(tr_syn) // 5))
            chosen_te.extend(tr_syn[:take])
            tr_syn = tr_syn[take:]

        # Build train set prioritizing real human examples before synthetic
        chosen_tr = tr_real[:images_per_class]
        if len(chosen_tr) < images_per_class:
            chosen_tr.extend(tr_syn[: images_per_class - len(chosen_tr)])

        # Rasterize chosen InkML files into antialiased float32 canvases
        for chosen, dst_X, dst_y, dst_m in [(chosen_tr, X_tr, y_tr, m_tr), (chosen_te, X_te, y_te, m_te)]:
            for r in chosen:
                strokes, _ = _parse_inkml(r["abs_path"], want_strokes=True)
                img = _render_strokes(strokes, target_h=96, max_w=520, margin=10, thickness=3)
                if img is not None:
                    dst_X.append(img)
                    dst_y.append(cls_idx)
                    dst_m.append({"source": r["source"], "split": r["split"], "latex": r["latex"], "structure": st, "path": r["path"]})

    # Add balanced single-symbol crops across all 26 atomic classes for the ATOMIC class
    per_atom = max(10, int(np.ceil(images_per_class / len(ATOMIC_CLASSES))) + 5)
    atomic = load_atomic_dataset(per_atom)
    atom_idx = STRUCT_TO_IDX["ATOMIC"]

    for X_src, y_src, s_src, target_n, dst_X, dst_y, dst_m, sp_lbl in [
        (atomic["X_train"], atomic["y_train"], atomic["src_train"], images_per_class, X_tr, y_tr, m_tr, "train"),
        (atomic["X_test"], atomic["y_test"], atomic["src_test"], test_per_class, X_te, y_te, m_te, "test"),
    ]:
        # Pick round-robin across all 26 atomic symbols so multi-blob '=' and '\div' are included
        by_c = [np.where(y_src == c)[0].tolist() for c in range(len(ATOMIC_CLASSES))]
        for lst in by_c:
            rng.shuffle(lst)
        picked, cur = [], [0] * len(ATOMIC_CLASSES)
        while len(picked) < target_n:
            progressed = False
            for c, lst in enumerate(by_c):
                if cur[c] < len(lst) and len(picked) < target_n:
                    picked.append(lst[cur[c]])
                    cur[c] += 1
                    progressed = True
            if not progressed:
                break
        for idx in picked:
            dst_X.append(X_src[idx].astype(np.float32))
            dst_y.append(atom_idx)
            dst_m.append({"source": str(s_src[idx]), "split": sp_lbl, "latex": ATOMIC_CLASSES[int(y_src[idx])], "structure": "ATOMIC", "path": ""})

    # Shuffle train and test splits deterministically
    def _shuffle(Xs, ys, ms):
        order = rng.permutation(len(ys)).tolist()
        return [Xs[i] for i in order], np.array([ys[i] for i in order], dtype=np.int64), [ms[i] for i in order]

    X_tr, y_tr, m_tr = _shuffle(X_tr, y_tr, m_tr)
    X_te, y_te, m_te = _shuffle(X_te, y_te, m_te)

    return {
        "X_train": X_tr, "y_train": y_tr, "meta_train": m_tr,
        "X_test": X_te, "y_test": y_te, "meta_test": m_te,
        "classes": list(STRUCT_CLASSES),
        "counts": {
            "train": {STRUCT_CLASSES[k]: int(v) for k, v in sorted(Counter(y_tr.tolist()).items())},
            "test": {STRUCT_CLASSES[k]: int(v) for k, v in sorted(Counter(y_te.tolist()).items())},
        },
    }
