"""
gaussian.py - Gaussian filter 3x3 (sigma = 1) untuk project PCD (implementasi from scratch).

Tugas: membaca semua citra ber-noise di folder hasil_noise/, menerapkan
Gaussian filter 3x3 (sigma = 1) tanpa library pemrosesan matriks (tanpa numpy),
lalu menyimpan hasilnya.

Pembuatan kernel Gaussian, zero padding, konvolusi 3x3, serta pembulatan/clipping
ditulis from scratch menggunakan Python murni (modul bawaan math), sedangkan
Pillow hanya dipakai untuk membaca dan menyimpan file citra.

Cara kerja (kernel/jendela 3x3, zero padding):
    Setiap piksel diganti jumlah berbobot 9 piksel jendela 3x3. Bobot menurun dari
    tengah ke pinggir mengikuti fungsi Gaussian (seperti contoh di PDF dosen,
    K = 1 dan sigma = 1):
        w(s, t) = K * exp(-(s^2 + t^2) / (2 * sigma^2))
    Bobot dinormalisasi agar jumlahnya 1 (kecerahan citra tidak berubah):
        tengah = 1/4,8976 = 0,2042, sisi = 0,1238, pojok = 0,0751

Zero padding: citra diberi bingkai 1 piksel bernilai 0 (hitam) di sekelilingnya,
sehingga piksel di tepi citra tetap punya 8 tetangga dan ikut difilter.

Struktur folder (skrip ini berada di root repo):
    3. Noise/hasil_noise/                 <- input (21 subfolder kondisi noise)
    gaussian.py                           <- skrip ini
    Algoritma/gaussian/hasil_gaussian/    <- output, dibuat otomatis
        gaussian_<kondisi>/               <- mis. gaussian_gaussian_sigma_10/
            kodim01.png ... kodim24.png

Folder dicari relatif terhadap lokasi skrip, jadi boleh dijalankan dari mana pun.

Cara pakai:
    python gaussian.py
    python gaussian.py -i "3. Noise/hasil_noise" -o Algoritma/gaussian/hasil_gaussian

Hasil disimpan sebagai PNG grayscale 8-bit. Hasil jumlah berbobot dibulatkan ke integer terdekat.
Kebutuhan: Python 3.8+, Pillow (pip install pillow) — tanpa numpy.
"""

import argparse
import math
import sys
from pathlib import Path

from PIL import Image

ALGO = "gaussian"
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


def to_uint8(x):
    """Bulatkan ke integer terdekat lalu potong ke rentang 0..255."""
    val = int(round(x))
    if val < 0:
        return 0
    if val > 255:
        return 255
    return val


SIGMA = 1.0  # parameter filter (BUKAN tingkat noise); ubah di sini bila perlu


def gaussian_kernel(sigma=SIGMA):
    """Kernel Gaussian 3x3 ternormalisasi (jumlah = 1), dalam list 2D 3x3."""
    if sigma <= 0:
        raise ValueError("sigma harus lebih besar dari 0")
    dua_sigma_kuadrat = 2.0 * sigma * sigma
    bobot = []
    total = 0.0
    for s in (-1, 0, 1):
        baris = []
        for t in (-1, 0, 1):
            w = math.exp(-(s * s + t * t) / dua_sigma_kuadrat)
            baris.append(w)
            total += w
        bobot.append(baris)
    return [[w / total for w in baris] for baris in bobot]


def apply_filter(matrix, sigma=SIGMA):
    """Gaussian filter 3x3 from scratch (zero padding). Kernel simetris, jadi korelasi = konvolusi."""
    if not matrix or not matrix[0]:
        raise ValueError("Citra tidak boleh kosong")
    h = len(matrix)
    w = len(matrix[0])
    for baris in matrix:
        if len(baris) != w:
            raise ValueError("Panjang baris citra harus sama")
    kernel = gaussian_kernel(sigma)
    k00, k01, k02 = kernel[0]
    k10, k11, k12 = kernel[1]
    k20, k21, k22 = kernel[2]

    padded = zero_pad(matrix)
    hasil = []
    for y in range(h):
        r0 = padded[y]
        r1 = padded[y + 1]
        r2 = padded[y + 2]
        baris_baru = [0] * w
        for x in range(w):
            total = (
                k00 * r0[x] + k01 * r0[x + 1] + k02 * r0[x + 2]
                + k10 * r1[x] + k11 * r1[x + 1] + k12 * r1[x + 2]
                + k20 * r2[x] + k21 * r2[x + 1] + k22 * r2[x + 2]
            )
            baris_baru[x] = to_uint8(total)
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
    p = argparse.ArgumentParser(description="Gaussian filter 3x3 (sigma = 1) pada semua citra ber-noise.")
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
