"""
median.py - Median filter 3x3 untuk project PCD.

Tugas: membaca semua citra ber-noise di folder hasil_noise/, menerapkan
Median filter 3x3, lalu menyimpan hasilnya.

Cara kerja (kernel/jendela 3x3, zero padding):
    Setiap piksel diganti nilai tengah (median) dari 9 piksel jendela 3x3 yang
    diurutkan. Contoh dari PDF dosen: 9, 10, 10, 10, 10, 10, 11, 12, 35 -> 10.

Zero padding: citra diberi bingkai 1 piksel bernilai 0 (hitam) di sekelilingnya,
sehingga piksel di tepi citra tetap punya 8 tetangga dan ikut difilter.

Struktur folder (skrip ini berada di folder median/):
    algoritma/
        hasil_noise/                      <- input (21 subfolder kondisi noise)
        median/
            median.py                   <- skrip ini
            hasil_median/               <- output, dibuat otomatis
                median_<kondisi>/       <- mis. median_gaussian_sigma_10/
                    kodim01.png ... kodim24.png

Folder dicari relatif terhadap lokasi skrip, jadi boleh dijalankan dari mana pun.

Cara pakai:
    python median.py
    python median.py -i ../hasil_noise -o hasil_median

Hasil disimpan sebagai PNG grayscale 8-bit. Median dari 9 nilai selalu salah satu nilai asli, jadi tidak ada pembulatan.
Kebutuhan: Python 3.8+, numpy, Pillow (pip install numpy pillow).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ALGO = "median"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR.parent / "hasil_noise"
DEFAULT_OUTPUT = BASE_DIR / ("hasil_" + ALGO)


def windows_3x3(arr):
    """Tumpukan 9 piksel jendela 3x3 untuk setiap posisi, dengan zero padding.

    arr     : array 2D uint8 berukuran (H, W).
    return  : array (9, H, W). Elemen ke-k adalah piksel tetangga pada
              offset (s, t) = (k // 3 - 1, k % 3 - 1), urutan baris demi baris.
              Piksel di luar citra bernilai 0.
    """
    h, w = arr.shape
    padded = np.pad(arr, 1, mode="constant", constant_values=0)
    return np.stack([padded[i:i + h, j:j + w] for i in range(3) for j in range(3)])


def to_uint8(x):
    """Bulatkan ke integer terdekat lalu potong ke rentang 0..255."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def apply_filter(arr):
    """Median filter 3x3: nilai ke-5 dari 9 piksel terurut (zero padding)."""
    return np.median(windows_3x3(arr), axis=0).astype(np.uint8)


def load_gray(path):
    """Baca satu citra sebagai array uint8 2D grayscale."""
    with Image.open(path) as im:
        if im.mode != "L":
            print("PERINGATAN: %s bukan grayscale 8-bit (mode %s), dikonversi ke 'L'."
                  % (Path(path).name, im.mode))
            im = im.convert("L")
        return np.array(im, dtype=np.uint8)


def process(noise_dir, out_dir, verbose=True):
    """Filter semua citra di semua subfolder kondisi noise.

    Mengembalikan dict {nama_folder_hasil: jumlah_citra}.
    """
    noise_dir, out_dir = Path(noise_dir), Path(out_dir)
    if not noise_dir.is_dir():
        raise FileNotFoundError("Folder hasil_noise tidak ditemukan: %s" % noise_dir)
    conditions = sorted(p for p in noise_dir.iterdir() if p.is_dir())
    if not conditions:
        raise FileNotFoundError("Tidak ada subfolder kondisi noise di: %s" % noise_dir)

    counts = {}
    for cdir in conditions:
        files = sorted(p for p in cdir.iterdir() if p.suffix.lower() in EXTENSIONS)
        target = out_dir / ("%s_%s" % (ALGO, cdir.name))
        target.mkdir(parents=True, exist_ok=True)
        for f in files:
            result = apply_filter(load_gray(f))
            Image.fromarray(result, mode="L").save(target / (f.stem + ".png"))
        counts[target.name] = len(files)
        if verbose:
            print("%-45s %d citra" % (target.name, len(files)))
    return counts


def main(argv=None):
    p = argparse.ArgumentParser(description="Median filter 3x3 pada semua citra ber-noise.")
    p.add_argument("-i", "--input", default=str(DEFAULT_INPUT),
                   help="folder hasil_noise (default: ../hasil_noise)")
    p.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT),
                   help="folder hasil (default: hasil_median)")
    args = p.parse_args(argv)
    try:
        counts = process(args.input, args.output)
    except FileNotFoundError as e:
        print("ERROR:", e, file=sys.stderr)
        return 1
    total = sum(counts.values())
    print("\nSelesai: %d kondisi, %d citra tersimpan di '%s'." % (len(counts), total, args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
