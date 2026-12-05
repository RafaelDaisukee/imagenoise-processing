import argparse
import math
import sys
from pathlib import Path

from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = "Data Preprocessing/dataset"
DEFAULT_OUTPUT = "Data Preprocessing/hasil_preprocessing"

LANCZOS_A = 3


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


def sinc(x):
    if x == 0.0:
        return 1.0
    px = math.pi * x
    return math.sin(px) / px


def lanczos_kernel(x, a=LANCZOS_A):
    if x == 0.0:
        return 1.0
    if x <= -a or x >= a:
        return 0.0
    return sinc(x) * sinc(x / a)


def read_raw_pixels(path):
    with Image.open(path) as im:
        width, height = im.size
        mode = im.mode
        raw_bytes = im.tobytes()
        palette = im.getpalette() if mode == "P" else None
    return raw_bytes, width, height, mode, palette


def save_gray_png(matrix, dst):
    height = len(matrix)
    width = len(matrix[0]) if height > 0 else 0
    flat = bytearray(width * height)
    idx = 0
    for y in range(height):
        row = matrix[y]
        for x in range(width):
            flat[idx] = row[x]
            idx += 1
    Image.frombytes("L", (width, height), bytes(flat)).save(dst)


def to_grayscale(raw_bytes, width, height, mode, palette=None):
    gray = []

    if mode == "RGB":
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                r = raw_bytes[idx]
                g = raw_bytes[idx + 1]
                b = raw_bytes[idx + 2]
                idx += 3
                y_val = 0.299 * r + 0.587 * g + 0.114 * b
                row[x] = round_and_clamp(y_val)
            gray.append(row)

    elif mode == "RGBA":
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                r = raw_bytes[idx]
                g = raw_bytes[idx + 1]
                b = raw_bytes[idx + 2]
                idx += 4
                y_val = 0.299 * r + 0.587 * g + 0.114 * b
                row[x] = round_and_clamp(y_val)
            gray.append(row)

    elif mode == "L":
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                row[x] = raw_bytes[idx]
                idx += 1
            gray.append(row)

    elif mode == "LA":
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                row[x] = raw_bytes[idx]
                idx += 2
            gray.append(row)

    elif mode == "P" and palette is not None:
        idx = 0
        for _ in range(height):
            row = [0] * width
            for x in range(width):
                p_idx = raw_bytes[idx] * 3
                idx += 1
                r = palette[p_idx]
                g = palette[p_idx + 1]
                b = palette[p_idx + 2]
                y_val = 0.299 * r + 0.587 * g + 0.114 * b
                row[x] = round_and_clamp(y_val)
            gray.append(row)

    else:
        raise ValueError("Mode citra belum didukung untuk konversi manual: %r" % mode)

    return gray


def center_crop(matrix):
    height = len(matrix)
    width = len(matrix[0])
    side = width if width < height else height
    left = (width - side) // 2
    top = (height - side) // 2

    cropped = []
    for y in range(side):
        src_row = matrix[top + y]
        row = [0] * side
        for x in range(side):
            row[x] = src_row[left + x]
        cropped.append(row)
    return cropped


def _compute_lanczos_weights(src_len, dst_len, a=LANCZOS_A):
    scale = src_len / float(dst_len)
    filter_scale = scale if scale > 1.0 else 1.0
    support = a * filter_scale

    weights_table = []
    for dst_i in range(dst_len):
        center = (dst_i + 0.5) * scale

        left = int(math.floor(center - support))
        if left < 0:
            left = 0
        right = int(math.ceil(center + support))
        if right > src_len:
            right = src_len

        taps = []
        total_w = 0.0
        for src_j in range(left, right):
            dist = (src_j + 0.5 - center) / filter_scale
            w = lanczos_kernel(dist, a)
            if w != 0.0:
                taps.append((src_j, w))
                total_w += w

        if total_w != 0.0:
            inv_total = 1.0 / total_w
            taps = [(src_j, w * inv_total) for src_j, w in taps]
        else:
            nearest = int(center)
            if nearest < 0:
                nearest = 0
            elif nearest >= src_len:
                nearest = src_len - 1
            taps = [(nearest, 1.0)]

        weights_table.append(taps)
    return weights_table


def resize_lanczos(matrix, target_h, target_w, a=LANCZOS_A):
    src_h = len(matrix)
    src_w = len(matrix[0])

    if src_h == target_h and src_w == target_w:
        return [row[:] for row in matrix]

    x_weights = _compute_lanczos_weights(src_w, target_w, a)
    y_weights = _compute_lanczos_weights(src_h, target_h, a)

    temp = []
    for y in range(src_h):
        src_row = matrix[y]
        out_row = [0.0] * target_w
        for dst_x in range(target_w):
            acc = 0.0
            for src_x, w in x_weights[dst_x]:
                acc += src_row[src_x] * w
            out_row[dst_x] = acc
        temp.append(out_row)

    result = []
    for dst_y in range(target_h):
        taps_y = y_weights[dst_y]
        out_row = [0] * target_w
        for dst_x in range(target_w):
            acc = 0.0
            for src_y, w in taps_y:
                acc += temp[src_y][dst_x] * w
            out_row[dst_x] = round_and_clamp(acc)
        result.append(out_row)

    return result


def to_square(matrix, size, mode="crop"):
    if mode == "crop":
        matrix = center_crop(matrix)
    elif mode != "resize":
        raise ValueError("mode harus 'crop' atau 'resize', bukan %r" % mode)
    return resize_lanczos(matrix, size, size, a=LANCZOS_A)


def preprocess_image(src, size=256, mode="crop"):
    raw_bytes, width, height, img_mode, palette = read_raw_pixels(src)
    gray = to_grayscale(raw_bytes, width, height, img_mode, palette)
    return to_square(gray, size, mode)


def preprocess_folder(input_dir, output_dir, size=256, mode="crop"):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError("Folder input tidak ditemukan: %s" % input_dir)

    files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not files:
        raise FileNotFoundError("Tidak ada file citra di folder: %s" % input_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for src in files:
        out_matrix = preprocess_image(src, size, mode)
        dst = output_dir / (src.stem + ".png")
        save_gray_png(out_matrix, dst)
        results.append(dst)
        out_h = len(out_matrix)
        out_w = len(out_matrix[0]) if out_h > 0 else 0
        print("%-14s -> %s  (%dx%d, grayscale)" % (src.name, dst, out_w, out_h))
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description="Preprocessing Kodak24: grayscale + samakan ukuran (manual).")
    p.add_argument("-i", "--input", default=str(BASE_DIR / DEFAULT_INPUT),
                   help="folder citra asli (default: dataset, di samping skrip)")
    p.add_argument("-o", "--output", default=str(BASE_DIR / DEFAULT_OUTPUT),
                   help="folder hasil (default: hasil_preprocessing, di samping skrip)")
    p.add_argument("-s", "--size", type=int, default=256, help="sisi citra hasil, piksel (default: 256)")
    p.add_argument("--mode", choices=["crop", "resize"], default="crop",
                   help="crop = potong tengah lalu perkecil (default), resize = perkecil langsung")
    args = p.parse_args(argv)

    if args.size < 1:
        p.error("--size harus bilangan positif")

    try:
        results = preprocess_folder(args.input, args.output, args.size, args.mode)
    except FileNotFoundError as e:
        print("ERROR:", e, file=sys.stderr)
        return 1

    print("\nSelesai: %d citra grayscale %dx%d tersimpan di '%s'." % (
        len(results), args.size, args.size, args.output))
    if len(results) != 24:
        print("Catatan: jumlah citra %d, bukan 24 seperti Kodak24. Periksa folder input." % len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
