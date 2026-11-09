# Streamlined handwritten math atomic dataset loader (MNIST, EMNIST ByClass, HASYv2)
# Automatically downloads, filters, normalizes, and caches the 26 atomic symbol classes.

from collections import Counter, defaultdict
from pathlib import Path
import csv
import tarfile
import urllib.request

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

URLS = {
    "hasyv2": "https://zenodo.org/records/259444/files/HASYv2.tar.bz2?download=1",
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




# --- 3. Image preprocessing and stroke harmonization ---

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




# --- 4. Atomic dataset pullers and loader ---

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



# Merges per-source buckets round-robin up to cap per class
# Params: buckets is list of source dicts, cap is target count per class, rng is Generator
# Returns: flat list of (ink_img, sym, source_name) tuples
def _merge_buckets(buckets, cap, rng):
    items = []
    for sym in ATOMIC_CLASSES:
        pools = [list(b[sym]) for b in buckets if b.get(sym)]
        if not pools:
            continue
        for pool in pools:
            rng.shuffle(pool)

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

        for img, src in picked:
            items.append((img, sym, src))
    return items


# Downloads, normalizes, stroke-harmonizes, and loads the 26-class atomic symbol dataset
# Params: images_per_class is training images per class (test split uses images_per_class // 4)
# Returns: dict with X_train/X_test (N,32,32), y, raw_wh, src, classes, and counts
def load_atomic_dataset(images_per_class=800):
    test_per_class = max(1, images_per_class // 4)
    rng = np.random.default_rng(42)

    print(f"Building atomic dataset (train={images_per_class}/class, test={test_per_class}/class) ...", flush=True)
    tr_buckets, te_buckets = _pull_mnist_and_emnist(images_per_class, test_per_class, rng)
    tr_h, te_h = _pull_hasyv2(images_per_class, test_per_class, rng)
    tr_buckets.append(tr_h)
    te_buckets.append(te_h)

    raw_train = _merge_buckets(tr_buckets, images_per_class, rng)
    raw_test = _merge_buckets(te_buckets, test_per_class, rng)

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

    return {
        "X_train": X_tr, "y_train": y_tr, "raw_wh_train": wh_tr, "src_train": src_tr,
        "X_test": X_te, "y_test": y_te, "raw_wh_test": wh_te, "src_test": src_te,
        "classes": list(ATOMIC_CLASSES),
        "counts": {
            "train": {ATOMIC_CLASSES[k]: int(v) for k, v in sorted(Counter(y_tr.tolist()).items())},
            "test": {ATOMIC_CLASSES[k]: int(v) for k, v in sorted(Counter(y_te.tolist()).items())},
        },
    }
