"""
noise.py - Memberi noise buatan pada citra grayscale bersih untuk project PCD.

Input  : folder berisi citra grayscale bersih (default: hasil_preprocessing/,
         yaitu keluaran preprocessing.py, 24 citra).
Output : folder hasil_noise/ berisi 21 subfolder (satu per kondisi noise),
         tiap subfolder berisi citra ber-noise dengan nama file yang sama
         dengan citra aslinya. Ditambah noise_log.csv (parameter tiap citra).

Struktur folder (letakkan dalam satu folder yang sama):
    data_preprocessing/
        preprocessing.py
        noise.py
        dataset/                 <- 24 gambar Kodak berwarna
        hasil_preprocessing/     <- keluaran preprocessing.py (input skrip ini)
        hasil_noise/             <- dibuat otomatis oleh skrip ini

Cara pakai:
    python noise.py                       # semua kondisi, seed 42
    python noise.py --seed 7              # seed lain
    python noise.py -i folder_lain -o hasil_lain

21 kondisi noise
    gaussian_sigma_10/20/30           Gaussian, simpangan baku (sigma) 10, 20, 30
    salt_10/30/50                     bintik putih, 10/30/50 % piksel
    pepper_10/30/50                   bintik hitam, 10/30/50 % piksel
    saltpepper_10/30/50               bintik putih+hitam, total 10/30/50 % piksel
                                      (separuh salt, separuh pepper)
    gaussian_saltpepper_s{S}_p{P}     Gaussian sigma S DULU, lalu salt-and-pepper
                                      total P %; S = 10/20/30, P = 5/15/30 (9 folder)

Detail model noise (semua pada skala intensitas 0..255, citra 8-bit):
    Gaussian        g = f + N(0, sigma^2), dibulatkan, dipotong ke 0..255.
    Salt            tepat round(d * jumlah_piksel) piksel acak diubah jadi 255.
    Pepper          tepat round(d * jumlah_piksel) piksel acak diubah jadi 0.
    Salt-and-pepper tepat round(d * jumlah_piksel) piksel acak diubah; separuhnya
                    (dibulatkan ke bawah) jadi 255, sisanya jadi 0.
    Campuran        Gaussian dulu, baru salt-and-pepper (urutan memengaruhi hasil).
Kepadatan impuls dibuat TEPAT (bukan probabilistik per piksel), jadi persentase
noise sama persis di setiap citra.

Keterulangan (reproducibility):
    Setiap pasangan (citra, kondisi) memakai seed turunan dari seed dasar,
    nama kondisi, dan nama file, lewat crc32 (stabil di semua komputer).
    Jadi hasilnya sama setiap dijalankan ulang dan tidak bergantung urutan
    pemrosesan. Catatan: NumPy tidak menjamin aliran angka acak identik antar
    VERSI numpy, jadi untuk hasil yang sama persis antar anggota kelompok,
    cukup satu orang yang menjalankan skrip ini lalu membagikan folder
    hasil_noise/ (atau semua memakai versi numpy yang sama).
    Citra ber-noise dibuat SEKALI dan dipakai sama oleh kelima filter,
    sehingga perbandingan filter adil.

Kebutuhan: Python 3.8+, numpy, Pillow (pip install numpy pillow).
"""

import argparse
import csv
import sys
import zlib
from collections import namedtuple
from pathlib import Path

import numpy as np
from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = "hasil_preprocessing"
DEFAULT_OUTPUT = "hasil_noise"
DEFAULT_SEED = 42

# kind: "gaussian" | "salt" | "pepper" | "saltpepper" | "mixed"
# sigma : simpangan baku Gaussian (tingkat keabuan, skala 0..255) atau None
# density : kepadatan impuls, pecahan 0..1 (0.10 = 10 %) atau None
Condition = namedtuple("Condition", "name kind sigma density")


def build_conditions():
    """Daftar 21 kondisi noise. Ubah angka di sini untuk memperluas/menyempit."""
    sigmas = (10, 20, 30)
    densities = (10, 30, 50)          # persen, untuk salt / pepper / saltpepper
    mixed_sigmas = (10, 20, 30)
    mixed_densities = (5, 15, 30)     # persen, total salt+pepper pada noise campuran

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


# --------------------------------------------------------------------------
# Fungsi noise (bekerja pada array uint8 2D, mengembalikan array uint8 baru)
# --------------------------------------------------------------------------

def add_gaussian(arr, sigma, rng):
    """Tambah noise Gaussian rata-rata 0 dan simpangan baku `sigma`."""
    noisy = arr.astype(np.float64) + rng.normal(0.0, sigma, arr.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def _impulse(arr, density, rng, n_salt_fraction):
    """Ubah tepat round(density * N) piksel acak. Bagian `n_salt_fraction`
    (0, 0.5, atau 1) dari piksel itu jadi 255, sisanya jadi 0.
    Mengembalikan (array baru, n_salt, n_pepper)."""
    if not 0.0 <= density <= 1.0:
        raise ValueError("density harus di antara 0 dan 1, bukan %r" % density)
    flat = arr.reshape(-1).copy()
    k = int(round(density * flat.size))
    idx = rng.choice(flat.size, size=k, replace=False)
    n_salt = int(k * n_salt_fraction) if n_salt_fraction < 1 else k
    flat[idx[:n_salt]] = 255
    flat[idx[n_salt:]] = 0
    return flat.reshape(arr.shape), n_salt, k - n_salt


def add_salt(arr, density, rng):
    """Bintik putih (255) pada tepat round(density * N) piksel."""
    return _impulse(arr, density, rng, 1.0)[0]


def add_pepper(arr, density, rng):
    """Bintik hitam (0) pada tepat round(density * N) piksel."""
    return _impulse(arr, density, rng, 0.0)[0]


def add_salt_pepper(arr, density, rng):
    """Salt-and-pepper dengan kepadatan TOTAL `density`; separuh salt, separuh pepper."""
    return _impulse(arr, density, rng, 0.5)[0]


def apply_condition(arr, cond, rng):
    """Terapkan satu kondisi noise ke satu citra. Mengembalikan array uint8."""
    if arr.dtype != np.uint8 or arr.ndim != 2:
        raise ValueError("citra harus array 2D uint8 (grayscale 8-bit)")
    if cond.kind == "gaussian":
        return add_gaussian(arr, cond.sigma, rng)
    if cond.kind == "salt":
        return add_salt(arr, cond.density, rng)
    if cond.kind == "pepper":
        return add_pepper(arr, cond.density, rng)
    if cond.kind == "saltpepper":
        return add_salt_pepper(arr, cond.density, rng)
    if cond.kind == "mixed":
        # urutan: Gaussian dulu, lalu salt-and-pepper
        return add_salt_pepper(add_gaussian(arr, cond.sigma, rng), cond.density, rng)
    raise ValueError("jenis noise tidak dikenal: %r" % cond.kind)


def make_rng(base_seed, cond_name, filename):
    """RNG deterministik untuk pasangan (kondisi, file); stabil lintas komputer."""
    key = "%d|%s|%s" % (base_seed, cond_name, filename)
    return np.random.default_rng(zlib.crc32(key.encode("utf-8")))


# --------------------------------------------------------------------------
# Pemrosesan folder
# --------------------------------------------------------------------------

def load_gray(path):
    """Baca satu citra sebagai array uint8 2D grayscale."""
    with Image.open(path) as im:
        if im.mode != "L":
            print("PERINGATAN: %s bukan grayscale 8-bit (mode %s), dikonversi ke 'L'."
                  % (Path(path).name, im.mode))
            im = im.convert("L")
        return np.array(im, dtype=np.uint8)


def generate(input_dir, output_dir, seed=DEFAULT_SEED, conditions=None, verbose=True):
    """Buat semua citra ber-noise dan noise_log.csv.

    Mengembalikan dict {nama_kondisi: [path file hasil]}.
    """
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
            Image.fromarray(noisy, mode="L").save(dst)
            results[cond.name].append(dst)
            rows.append({
                "kondisi": cond.name,
                "jenis": cond.kind,
                "sigma": "" if cond.sigma is None else int(cond.sigma),
                "kepadatan_persen": "" if cond.density is None else round(cond.density * 100),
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
    p = argparse.ArgumentParser(description="Beri 21 kondisi noise pada citra grayscale bersih.")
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
