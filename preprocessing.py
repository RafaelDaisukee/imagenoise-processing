"""
preprocessing.py - Preprocessing dataset Kodak24 untuk project PCD.

Tugas: membaca semua citra berwarna di folder input, mengubahnya menjadi
grayscale 8-bit, menyamakan ukurannya menjadi persegi (size x size), lalu
menyimpannya sebagai PNG di folder output.

Hasilnya adalah citra bersih (ground truth) yang dipakai untuk:
  1. diberi noise (Gaussian, salt, pepper, campuran),
  2. dihitung PSNR dan SSIM terhadap hasil filter.
Karena itu folder output TIDAK boleh diubah lagi setelah dibuat.

Struktur folder (letakkan semuanya dalam satu folder yang sama):
    data_preprocessing/
        preprocessing.py
        dataset/               <- 24 gambar Kodak berwarna (input)
        hasil_preprocessing/   <- dibuat otomatis setelah skrip dijalankan (output)

Folder dicari relatif terhadap lokasi preprocessing.py, jadi skrip boleh
dijalankan dari folder mana pun.

Cara pakai:
    python preprocessing.py                         # dataset/ -> hasil_preprocessing/, 256x256
    python preprocessing.py -s 512                  # ukuran hasil 512x512
    python preprocessing.py --mode resize           # ubah ukuran langsung (rasio gepeng)

Mode ukuran:
    crop   (default) potong persegi di tengah (sisi terpendek), lalu perkecil.
                     Rasio objek tidak berubah. Contoh 768x512 -> 512x512 -> 256x256.
    resize           perkecil langsung ke size x size tanpa memotong.
                     Isi citra utuh, tapi objek menjadi gepeng/melar.

Konversi grayscale memakai rumus standar ITU-R 601 (dilakukan oleh Pillow):
    Y = 0.299 R + 0.587 G + 0.114 B

Kebutuhan: Python 3.8+, Pillow (pip install pillow).
"""

import argparse
import sys
from pathlib import Path

from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Lokasi folder default: relatif terhadap file skrip ini, bukan terhadap
# folder tempat terminal dibuka.
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = "dataset"
DEFAULT_OUTPUT = "hasil_preprocessing"


def to_square(img, size, mode="crop"):
    """Ubah citra menjadi persegi size x size.

    img  : citra PIL (mode apa saja).
    size : panjang sisi hasil (piksel).
    mode : "crop" (potong tengah lalu perkecil) atau "resize" (perkecil langsung).
    """
    if mode == "crop":
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
    elif mode != "resize":
        raise ValueError("mode harus 'crop' atau 'resize', bukan %r" % mode)
    return img.resize((size, size), Image.LANCZOS)


def preprocess_image(src, size=256, mode="crop"):
    """Baca satu file, ubah ke grayscale 8-bit persegi, kembalikan citra PIL."""
    with Image.open(src) as im:
        gray = im.convert("L")  # L = grayscale 8-bit (0..255)
        return to_square(gray, size, mode)


def preprocess_folder(input_dir, output_dir, size=256, mode="crop"):
    """Proses semua citra di input_dir, simpan sebagai PNG di output_dir.

    Mengembalikan daftar path file hasil. Nama file dipertahankan
    (kodim01.png tetap kodim01.png).
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError("Folder input tidak ditemukan: %s" % input_dir)

    files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not files:
        raise FileNotFoundError("Tidak ada file citra di folder: %s" % input_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for src in files:
        out = preprocess_image(src, size, mode)
        dst = output_dir / (src.stem + ".png")
        out.save(dst)
        results.append(dst)
        print("%-14s -> %s  (%dx%d, grayscale)" % (src.name, dst, out.size[0], out.size[1]))
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description="Preprocessing Kodak24: grayscale + samakan ukuran.")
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
