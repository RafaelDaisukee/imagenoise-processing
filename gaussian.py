import argparse
import sys
from pathlib import Path

from PIL import Image

ALGO = "gaussian"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "3. Noise" / "hasil_noise"
DEFAULT_OUTPUT = BASE_DIR / "Algoritma" / ALGO / ("hasil_" + ALGO)

SIGMA = 1.0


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


def rgb_to_gray(r, g, b):
    return round_and_clamp(0.299 * r + 0.587 * g + 0.114 * b)


def exp_manual(x):
    if x == 0.0:
        return 1.0
    if x < 0.0:
        if x < -709.0:
            return 0.0
        return 1.0 / exp_manual(-x)

    halvings = 0
    while x > 20.0:
        x *= 0.5
        halvings += 1

    total = 1.0
    term = 1.0
    for n in range(1, 201):
        term = term * x / n
        total += term
        if term <= 1e-16 * total:
            break

    for _ in range(halvings):
        total *= total
    return total


def gaussian_kernel(sigma=SIGMA):
    """Kernel Gaussian 3x3 ternormalisasi (jumlah = 1) """
    if sigma <= 0.0:
        raise ValueError("sigma harus lebih besar dari 0")
    two_sigma_sq = 2.0 * sigma * sigma
    weights = []
    total = 0.0
    for s in (-1, 0, 1):
        row = []
        for t in (-1, 0, 1):
            w = exp_manual(-(s * s + t * t) / two_sigma_sq)
            row.append(w)
            total += w
        weights.append(row)

    return [[w / total for w in row] for row in weights]


def validate_matrix(matrix):
    if not matrix or not matrix[0]:
        raise ValueError("Citra tidak boleh kosong")
    height = len(matrix)
    width = len(matrix[0])
    for row in matrix:
        if len(row) != width:
            raise ValueError("Panjang baris citra harus sama")
    return height, width


def zero_pad(matrix):
    height = len(matrix)
    width = len(matrix[0])
    padded = [[0] * (width + 2) for _ in range(height + 2)]
    for y in range(height):
        src_row = matrix[y]
        dst_row = padded[y + 1]
        for x in range(width):
            dst_row[x + 1] = src_row[x]
    return padded


def apply_filter(matrix, sigma=SIGMA):
    """Gaussian filter 3x3 from scratch dengan zero padding."""
    height, width = validate_matrix(matrix)
    kernel = gaussian_kernel(sigma)
    padded = zero_pad(matrix)

    result = []
    for y in range(height):
        out_row = [0] * width
        for x in range(width):
            acc = 0.0
            for dy in range(3):
                row_p = padded[y + dy]
                row_k = kernel[dy]
                for dx in range(3):
                    acc += row_p[x + dx] * row_k[dx]
            out_row[x] = round_and_clamp(acc)
        result.append(out_row)
    return result


def _read_luma_channel(raw, width, height, stride):
    matrix = []
    idx = 0
    for _ in range(height):
        row = [0] * width
        for x in range(width):
            row[x] = raw[idx]
            idx += stride
        matrix.append(row)
    return matrix


def _read_rgb_channels(raw, width, height, stride):
    matrix = []
    idx = 0
    for _ in range(height):
        row = [0] * width
        for x in range(width):
            row[x] = rgb_to_gray(raw[idx], raw[idx + 1], raw[idx + 2])
            idx += stride
        matrix.append(row)
    return matrix


def _read_palette(raw, palette, width, height):
    matrix = []
    idx = 0
    for _ in range(height):
        row = [0] * width
        for x in range(width):
            p_idx = raw[idx] * 3
            idx += 1
            row[x] = rgb_to_gray(palette[p_idx], palette[p_idx + 1], palette[p_idx + 2])
        matrix.append(row)
    return matrix


def load_gray(path):
    """Pillow  dipakai untuk membaca raw bytes citra; konversi grayscale ."""
    with Image.open(path) as im:
        width, height = im.size
        mode = im.mode
        raw = im.tobytes()
        palette = im.getpalette() if mode == "P" else None

    if mode == "L":
        return _read_luma_channel(raw, width, height, 1)

    print("PERINGATAN: %s bukan grayscale 8-bit (mode %s), dikonversi manual ke grayscale."
          % (Path(path).name, mode))

    if mode == "RGB":
        return _read_rgb_channels(raw, width, height, 3)
    if mode == "RGBA":
        return _read_rgb_channels(raw, width, height, 4)
    if mode == "LA":
        return _read_luma_channel(raw, width, height, 2)
    if mode == "P" and palette is not None:
        return _read_palette(raw, palette, width, height)
    raise ValueError("Mode citra belum didukung untuk pembacaan manual: %r" % mode)


def save_gray(matrix, path):
    """save matriks 2D list[list[int]] (0..255) sebagai PNG grayscale 8-bit."""
    height, width = validate_matrix(matrix)
    flat = bytearray(width * height)
    idx = 0
    for row in matrix:
        for val in row:
            flat[idx] = val
            idx += 1
    Image.frombytes("L", (width, height), bytes(flat)).save(path)


def _collect_condition_files(noise_dir):
    if not noise_dir.is_dir():
        raise FileNotFoundError("Folder hasil_noise tidak ditemukan: %s" % noise_dir)
    conditions = sorted(p for p in noise_dir.iterdir() if p.is_dir())
    if not conditions:
        raise FileNotFoundError("Tidak ada subfolder kondisi noise di: %s" % noise_dir)

    condition_files = {}
    for cdir in conditions:
        files = sorted(p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        seen_names = {}
        for f in files:
            out_name = (f.stem + ".png").casefold()
            if out_name in seen_names:
                raise ValueError("Nama hasil bentrok: %s dan %s" % (seen_names[out_name], f))
            seen_names[out_name] = f
        condition_files[cdir] = files
    return condition_files


def process(noise_dir, out_dir, verbose=True):
    """Filter semua citra di semua subfolder kondisi noise."""
    condition_files = _collect_condition_files(Path(noise_dir))
    out_dir = Path(out_dir)

    counts = {}
    for cdir, files in condition_files.items():
        target = out_dir / ("%s_%s" % (ALGO, cdir.name))
        target.mkdir(parents=True, exist_ok=True)
        for f in files:
            result = apply_filter(load_gray(f))
            save_gray(result, target / (f.stem + ".png"))
        counts[target.name] = len(files)
        if verbose:
            print("%-45s %d citra" % (target.name, len(files)))
    return counts


def main(argv=None):
    p = argparse.ArgumentParser(description="Gaussian filter 3x3 (sigma = 1) pada semua citra ber-noise (manual).")
    p.add_argument("-i", "--input", default=str(DEFAULT_INPUT),
                   help="folder hasil_noise (default: 3. Noise/hasil_noise)")
    p.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT),
                   help="folder hasil (default: Algoritma/gaussian/hasil_gaussian)")
    args = p.parse_args(argv)
    try:
        counts = process(args.input, args.output)
    except (FileNotFoundError, ValueError) as e:
        print("ERROR:", e, file=sys.stderr)
        return 1
    total = sum(counts.values())
    print("\nSelesai: %d kondisi, %d citra tersimpan di '%s'." % (len(counts), total, args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
