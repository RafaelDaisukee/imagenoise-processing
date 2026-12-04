"""Median 3x3 manual dengan zero padding; Pillow hanya untuk baca/simpan."""

import argparse
import sys
from pathlib import Path

from PIL import Image

ALGO = "median"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "3. Noise" / "hasil_noise"
DEFAULT_OUTPUT = BASE_DIR / "Algoritma" / ALGO / ("hasil_" + ALGO)


def apply_filter(arr):
    """Median 3x3 manual. Input dan hasil berupa list piksel dua dimensi.

    Alur: beri bingkai nol, ambil 9 tetangga, urutkan dengan insertion sort,
    lalu isi piksel hasil dengan nilai pada indeks 4.
    """
    if not arr or not arr[0]:
        raise ValueError("Citra tidak boleh kosong")
    tinggi, lebar = len(arr), len(arr[0])
    for baris in arr:
        if len(baris) != lebar:
            raise ValueError("Panjang baris citra harus sama")
    padded = [[0] * (lebar + 2) for _ in range(tinggi + 2)]
    for i in range(tinggi):
        for j in range(lebar):
            padded[i + 1][j + 1] = arr[i][j]

    hasil = [[0] * lebar for _ in range(tinggi)]
    for i in range(tinggi):
        for j in range(lebar):
            tetangga = []
            for baris in range(3):
                for kolom in range(3):
                    tetangga.append(padded[i + baris][j + kolom])
            for k in range(1, 9):
                nilai = tetangga[k]
                posisi = k - 1
                while posisi >= 0 and tetangga[posisi] > nilai:
                    tetangga[posisi + 1] = tetangga[posisi]
                    posisi -= 1
                tetangga[posisi + 1] = nilai
            hasil[i][j] = tetangga[4]
    return hasil


def load_gray(path):
    """Pillow hanya untuk membaca citra; piksel disimpan sebagai list 2D."""
    with Image.open(path) as im:
        if im.mode != "L":
            print("PERINGATAN: %s bukan grayscale 8-bit (mode %s), dikonversi ke 'L'."
                  % (Path(path).name, im.mode))
            im = im.convert("L")
        lebar, tinggi = im.size
        data = im.tobytes()
        return [list(data[i * lebar:(i + 1) * lebar]) for i in range(tinggi)]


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
            image = Image.new("L", (len(result[0]), len(result)))
            image.putdata([piksel for baris in result for piksel in baris])
            image.save(target / (f.stem + ".png"))
        counts[target.name] = len(files)
        if verbose:
            print("%-45s %d citra" % (target.name, len(files)))
    return counts


def main(argv=None):
    p = argparse.ArgumentParser(description="Median filter 3x3 pada semua citra ber-noise.")
    p.add_argument("-i", "--input", default=str(DEFAULT_INPUT),
                   help="folder hasil_noise (default: 3. Noise/hasil_noise)")
    p.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT),
                   help="folder hasil (default: Algoritma/median/hasil_median)")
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
