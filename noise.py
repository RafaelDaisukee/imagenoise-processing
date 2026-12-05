import argparse
import csv
import math
import sys
from collections import namedtuple
from pathlib import Path

from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = "Data Preprocessing/hasil_preprocessing"
DEFAULT_OUTPUT = "Noise/hasil_noise"
DEFAULT_SEED = 42

MOD_64 = 18446744073709551616
MOD_32 = 4294967296
LCG_A = 6364136223846793005
LCG_C = 1442695040888963407
FNV_OFFSET_64 = 14695981039346656037
FNV_PRIME_64 = 1099511628211

Condition = namedtuple("Condition", "name kind sigma density")


def build_conditions():
    sigmas = (10, 20, 30)
    densities = (10, 30, 50)
    mixed_sigmas = (10, 20, 30)
    mixed_densities = (5, 15, 30)

    conds = []
    for s in sigmas:
        conds.append(Condition("gaussian_sigma_%d" % s, "gaussian", float(s), None))
    for kind in ("salt", "pepper", "saltpepper"):
        for d in densities:
            conds.append(Condition("%s_%d" % (kind, d), kind, None, d / 100.0))
    for s in mixed_sigmas:
        for p in mixed_densities:
            conds.append(Condition("gaussian_saltpepper_s%d_p%d" % (s, p),
                                   "mixed", float(s), p / 100.0))
    return conds


def round_and_clamp(val):
    if val >= 0.0:
        rounded = int(val + 0.5)
    else:
        rounded = int(val - 0.5)

    if rounded < 0:
        return 0
    if rounded > 255:
        return 255
    return rounded


def hash_seed(text):
    h = FNV_OFFSET_64
    for ch in text:
        h = h ^ ord(ch)
        h = (h * FNV_PRIME_64) % MOD_64
    return h


class ManualRNG:

    def __init__(self, seed):
        self.state = seed % MOD_64
        self._has_spare = False
        self._spare = 0.0

    def next_uint32(self):
        self.state = (LCG_A * self.state + LCG_C) % MOD_64
        return self.state >> 32

    def next_uniform(self):
        return (self.next_uint32() + 1.0) / (MOD_32 + 1.0)

    def next_int(self, low, high):
        span = high - low + 1
        limit = (MOD_32 // span) * span
        while True:
            r = self.next_uint32()
            if r < limit:
                return low + (r % span)

    def next_gaussian(self, mean=0.0, sigma=1.0):
        if self._has_spare:
            self._has_spare = False
            return mean + sigma * self._spare

        u1 = self.next_uniform()
        u2 = self.next_uniform()
        radius = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2

        z0 = radius * math.cos(theta)
        z1 = radius * math.sin(theta)

        self._spare = z1
        self._has_spare = True
        return mean + sigma * z0


def make_rng(base_seed, cond_name, filename):
    key = "%d|%s|%s" % (base_seed, cond_name, filename)
    return ManualRNG(hash_seed(key))


def copy_matrix(img):
    height = len(img)
    width = len(img[0])
    out = []
    for y in range(height):
        src_row = img[y]
        row = [0] * width
        for x in range(width):
            row[x] = src_row[x]
        out.append(row)
    return out


def add_gaussian(img, sigma, rng):
    height = len(img)
    width = len(img[0])
    out = []
    for y in range(height):
        src_row = img[y]
        out_row = [0] * width
        for x in range(width):
            noisy_val = src_row[x] + rng.next_gaussian(0.0, sigma)
            out_row[x] = round_and_clamp(noisy_val)
        out.append(out_row)
    return out


def _impulse(img, density, rng, n_salt_fraction):
    if not 0.0 <= density <= 1.0:
        raise ValueError("density harus di antara 0 dan 1, bukan %r" % density)

    height = len(img)
    width = len(img[0])
    total_pixels = height * width

    out = copy_matrix(img)
    k = int(density * total_pixels + 0.5)

    indices = list(range(total_pixels))
    for i in range(k):
        j = rng.next_int(i, total_pixels - 1)
        indices[i], indices[j] = indices[j], indices[i]

    n_salt = int(k * n_salt_fraction) if n_salt_fraction < 1.0 else k

    for t in range(n_salt):
        idx = indices[t]
        y = idx // width
        x = idx % width
        out[y][x] = 255

    for t in range(n_salt, k):
        idx = indices[t]
        y = idx // width
        x = idx % width
        out[y][x] = 0

    return out, n_salt, k - n_salt


def add_salt(img, density, rng):
    return _impulse(img, density, rng, 1.0)[0]


def add_pepper(img, density, rng):
    return _impulse(img, density, rng, 0.0)[0]


def add_salt_pepper(img, density, rng):
    return _impulse(img, density, rng, 0.5)[0]


def apply_condition(img, cond, rng):
    if not img or not isinstance(img[0], list):
        raise ValueError("citra harus berupa matriks 2D (list of list) grayscale 8-bit")
    if cond.kind == "gaussian":
        return add_gaussian(img, cond.sigma, rng)
    if cond.kind == "salt":
        return add_salt(img, cond.density, rng)
    if cond.kind == "pepper":
        return add_pepper(img, cond.density, rng)
    if cond.kind == "saltpepper":
        return add_salt_pepper(img, cond.density, rng)
    if cond.kind == "mixed":
        return add_salt_pepper(add_gaussian(img, cond.sigma, rng), cond.density, rng)
    raise ValueError("jenis noise tidak dikenal: %r" % cond.kind)


def load_gray(path):
    with Image.open(path) as im:
        width, height = im.size
        mode = im.mode
        raw = im.tobytes()
        palette = im.getpalette() if mode == "P" else None

    matrix = []
    if mode == "L":
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                row[x] = raw[idx]
                idx += 1
            matrix.append(row)
        return matrix

    print("PERINGATAN: %s bukan grayscale 8-bit (mode %s), dikonversi manual ke grayscale."
          % (Path(path).name, mode))

    if mode == "RGB":
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                r, g, b = raw[idx], raw[idx + 1], raw[idx + 2]
                idx += 3
                row[x] = round_and_clamp(0.299 * r + 0.587 * g + 0.114 * b)
            matrix.append(row)
    elif mode == "RGBA":
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                r, g, b = raw[idx], raw[idx + 1], raw[idx + 2]
                idx += 4
                row[x] = round_and_clamp(0.299 * r + 0.587 * g + 0.114 * b)
            matrix.append(row)
    elif mode == "LA":
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                row[x] = raw[idx]
                idx += 2
            matrix.append(row)
    elif mode == "P" and palette is not None:
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                p_idx = raw[idx] * 3
                idx += 1
                r, g, b = palette[p_idx], palette[p_idx + 1], palette[p_idx + 2]
                row[x] = round_and_clamp(0.299 * r + 0.587 * g + 0.114 * b)
            matrix.append(row)
    else:
        raise ValueError("Mode citra belum didukung untuk pembacaan manual: %r" % mode)

    return matrix


def save_gray(matrix, path):
    height = len(matrix)
    width = len(matrix[0]) if height > 0 else 0
    flat = bytearray(width * height)
    idx = 0
    for y in range(height):
        row = matrix[y]
        for x in range(width):
            flat[idx] = row[x]
            idx += 1
    Image.frombytes("L", (width, height), bytes(flat)).save(path)


def generate(input_dir, output_dir, seed=DEFAULT_SEED, conditions=None, verbose=True):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError("Folder input tidak ditemukan: %s" % input_dir)
    files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not files:
        raise FileNotFoundError("Tidak ada file citra di folder: %s" % input_dir)

    conditions = conditions if conditions is not None else build_conditions()
    output_dir.mkdir(parents=True, exist_ok=True)
    images = {f.name: load_gray(f) for f in files}

    results = {}
    rows = []
    for cond in conditions:
        cdir = output_dir / cond.name
        cdir.mkdir(parents=True, exist_ok=True)
        results[cond.name] = []
        for f in files:
            rng = make_rng(seed, cond.name, f.name)
            noisy = apply_condition(images[f.name], cond, rng)
            dst = cdir / (f.stem + ".png")
            save_gray(noisy, dst)
            results[cond.name].append(dst)
            rows.append({
                "kondisi": cond.name,
                "jenis": cond.kind,
                "sigma": "" if cond.sigma is None else int(cond.sigma),
                "kepadatan_persen": "" if cond.density is None else int(cond.density * 100 + 0.5),
                "file": dst.name,
                "seed_dasar": seed,
            })
        if verbose:
            print("%-30s %d citra" % (cond.name, len(files)))

    log = output_dir / "noise_log.csv"
    with open(log, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description="Beri 21 kondisi noise pada citra grayscale bersih (manual).")
    p.add_argument("-i", "--input", default=str(BASE_DIR / DEFAULT_INPUT),
                   help="folder citra grayscale bersih (default: hasil_preprocessing)")
    p.add_argument("-o", "--output", default=str(BASE_DIR / DEFAULT_OUTPUT),
                   help="folder induk hasil (default: hasil_noise)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="seed dasar (default: %d)" % DEFAULT_SEED)
    args = p.parse_args(argv)

    try:
        res = generate(args.input, args.output, args.seed)
    except FileNotFoundError as e:
        print("ERROR:", e, file=sys.stderr)
        return 1

    n_cond = len(res)
    n_img = len(next(iter(res.values())))
    print("\nSelesai: %d kondisi x %d citra = %d citra ber-noise di '%s'."
          % (n_cond, n_img, n_cond * n_img, args.output))
    print("Log parameter: %s" % (Path(args.output) / "noise_log.csv"))
    if n_img != 24:
        print("Catatan: jumlah citra input %d, bukan 24. Periksa folder input." % n_img)
    return 0


if __name__ == "__main__":
    sys.exit(main())
