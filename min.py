"""
min.py - Min filter 3x3 untuk project PCD (implementasi from scratch).

Tugas: membaca semua citra ber-noise di folder hasil_noise/, menerapkan
Min filter 3x3 tanpa library pemrosesan matriks (tanpa numpy), lalu
menyimpan hasilnya.

Algoritma zero padding dan pencarian nilai minimum jendela 3x3 ditulis
from scratch menggunakan Python murni (list 2D dan loop), sedangkan Pillow
hanya dipakai untuk membaca dan menyimpan file citra.

Cara kerja (kernel/jendela 3x3, zero padding):
    Setiap piksel diganti nilai TERKECIL dari 9 piksel jendela 3x3.
    Efektif untuk bintik putih (salt); area terang menyusut, area gelap melebar.

Zero padding: citra diberi bingkai 1 piksel bernilai 0 (hitam) di sekelilingnya,
sehingga piksel di tepi citra tetap punya 8 tetangga dan ikut difilter.

Struktur folder (skrip ini berada di root repo):
    3. Noise/hasil_noise/                 <- input (21 subfolder kondisi noise)
    min.py                                <- skrip ini
    Algoritma/min/hasil_min/              <- output, dibuat otomatis
        min_<kondisi>/                    <- mis. min_gaussian_sigma_10/
            kodim01.png ... kodim24.png

Folder dicari relatif terhadap lokasi skrip, jadi boleh dijalankan dari mana pun.

Cara pakai:
    python min.py
    python min.py -i "3. Noise/hasil_noise" -o Algoritma/min/hasil_min

Hasil disimpan sebagai PNG grayscale 8-bit. Nilai terkecil adalah salah satu nilai asli, jadi tidak ada pembulatan.
Kebutuhan: Python 3.8+, Pillow (pip install pillow) — tanpa numpy.
"""

import argparse
import sys
from pathlib import Path

from PIL import Image

ALGO = "min"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "3. Noise" / "hasil_noise"
DEFAULT_OUTPUT = BASE_DIR / "Algoritma" / ALGO / ("hasil_" + ALGO)


def zero_pad(matrix):
    """Tambahkan bingkai 1 piksel bernilai 0 di sekeliling matriks 2D.

    matrix  : list 2D integer berukuran (H, W).
    return  : list 2D integer berukuran (H + 2, W + 2), atau [] jika kosong.
    """
    if not matrix or not matrix[0]:
        return []
    w = len(matrix[0])
    padded = [[0] * (w + 2)]
    for baris in matrix:
        padded.append([0] + list(baris) + [0])
    padded.append([0] * (w + 2))
    return padded


def apply_filter(matrix):
    """Min filter 3x3 from scratch: nilai terkecil dari 9 piksel jendela (zero padding)."""
    if not matrix or not matrix[0]:
        raise ValueError("Citra tidak boleh kosong")
    h = len(matrix)
    w = len(matrix[0])
    for baris in matrix:
        if len(baris) != w:
            raise ValueError("Panjang baris citra harus sama")
    padded = zero_pad(matrix)

    hasil = []
    for y in range(h):
        r0 = padded[y]
        r1 = padded[y + 1]
        r2 = padded[y + 2]
        baris_baru = [0] * w
        for x in range(w):
            nilai_min = r0[x]
            v = r0[x + 1]
            if v < nilai_min:
                nilai_min = v
            v = r0[x + 2]
            if v < nilai_min:
                nilai_min = v
            v = r1[x]
            if v < nilai_min:
                nilai_min = v
            v = r1[x + 1]
            if v < nilai_min:
                nilai_min = v
            v = r1[x + 2]
            if v < nilai_min:
                nilai_min = v
            v = r2[x]
            if v < nilai_min:
                nilai_min = v
            v = r2[x + 1]
            if v < nilai_min:
                nilai_min = v
            v = r2[x + 2]
            if v < nilai_min:
                nilai_min = v
            baris_baru[x] = nilai_min
        hasil.append(baris_baru)
    return hasil


def load_gray(path):
    """Baca satu citra sebagai matriks 2D list[list[int]] grayscale 8-bit."""
    with Image.open(path) as im:
        if im.mode != "L":
            print("PERINGATAN: %s bukan grayscale 8-bit (mode %s), dikonversi ke 'L'."
                  % (Path(path).name, im.mode))
            im = im.convert("L")
        w, h = im.size
        raw = im.tobytes()
        return [list(raw[y * w:(y + 1) * w]) for y in range(h)]


def save_gray(matrix, path):
    """Simpan matriks 2D list[list[int]] (0..255) sebagai citra grayscale 8-bit."""
    if not matrix or not matrix[0]:
        raise ValueError("Matriks citra kosong, tidak dapat disimpan.")
    h = len(matrix)
    w = len(matrix[0])
    buf = bytearray()
    for baris in matrix:
        buf.extend(baris)
    Image.frombytes("L", (w, h), bytes(buf)).save(path)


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

    # Periksa semua kondisi dahulu agar nama bentrok tidak menimpa hasil.
    daftar_file = {}
    for cdir in conditions:
        files = sorted(p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        nama_hasil = {}
        for f in files:
            nama = (f.stem + ".png").casefold()
            if nama in nama_hasil:
                raise ValueError("Nama hasil bentrok: %s dan %s" % (nama_hasil[nama], f))
            nama_hasil[nama] = f
        daftar_file[cdir] = files

    counts = {}
    for cdir, files in daftar_file.items():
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
    p = argparse.ArgumentParser(description="Min filter 3x3 pada semua citra ber-noise.")
    p.add_argument("-i", "--input", default=str(DEFAULT_INPUT),
                   help="folder hasil_noise (default: 3. Noise/hasil_noise)")
    p.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT),
                   help="folder hasil (default: Algoritma/min/hasil_min)")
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
