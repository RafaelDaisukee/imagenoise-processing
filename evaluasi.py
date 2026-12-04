"""Evaluasi manual dengan list piksel, tanpa library analisis numerik.

MSE = jumlah (acuan - uji)² / jumlah piksel.
PSNR = 10 log10(255² / MSE), dibatasi 100 dB bila citra identik.
SSIM memakai rata-rata, varians, dan kovarians berbobot Gaussian 11x11.
Pillow untuk baca gambar, Matplotlib untuk grafik, math untuk exp dan log10.
"""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ALGOS = ["box", "gaussian", "median", "min", "max"]
NOISY = "noisy"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PSNR_CAP = 100.0

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CLEAN = BASE_DIR / "2. Data Preprocessing" / "hasil_preprocessing"
DEFAULT_NOISE = BASE_DIR / "3. Noise" / "hasil_noise"
DEFAULT_ALGO = BASE_DIR / "Algoritma"
DEFAULT_OUT = BASE_DIR / "Evaluasi"

# Urutan dan label jenis noise (untuk tabel dan grafik)
TYPES = ["gaussian", "salt", "pepper", "saltpepper", "campuran"]
TYPE_LABEL = {"gaussian": "Gaussian", "salt": "Salt", "pepper": "Pepper",
              "saltpepper": "Salt & Pepper", "campuran": "Campuran", "lainnya": "Lainnya"}
# Palet Okabe-Ito (aman untuk buta warna) + penanda berbeda agar tidak bergantung warna
STYLE = {
    "box": ("#0072B2", "o", "-"), "gaussian": ("#009E73", "s", "-"),
    "median": ("#D55E00", "^", "-"), "min": ("#CC79A7", "v", "-"),
    "max": ("#E69F00", "D", "-"), NOISY: ("#444444", "x", "--"),
}


# --------------------------------------------------------------------------- metrik

def psnr(ref, img):
    """PSNR (dB) antara citra acuan dan citra uji; 100 dB bila identik."""
    tinggi, lebar = _check_images(ref, img)
    jumlah_kuadrat = 0
    for i in range(tinggi):
        for j in range(lebar):
            selisih = ref[i][j] - img[i][j]
            jumlah_kuadrat += selisih * selisih
    mse = jumlah_kuadrat / (tinggi * lebar)
    if mse == 0.0:
        return PSNR_CAP
    return min(PSNR_CAP, 10.0 * math.log10(255.0 ** 2 / mse))


def _check_images(ref, img):
    """Pastikan kedua list piksel tidak kosong dan ukurannya sama."""
    if not ref or not img or not ref[0] or not img[0]:
        raise ValueError("Citra tidak boleh kosong")
    tinggi, lebar = len(ref), len(ref[0])
    if len(img) != tinggi:
        raise ValueError("Ukuran citra berbeda")
    for i in range(tinggi):
        if len(ref[i]) != lebar or len(img[i]) != lebar:
            raise ValueError("Ukuran citra berbeda atau baris tidak seragam")
    return tinggi, lebar


def _gauss_window(size=11, sigma=1.5):
    if size < 1 or size % 2 == 0 or sigma <= 0:
        raise ValueError("Ukuran jendela harus ganjil positif dan sigma harus positif")
    w = []
    total = 0.0
    for i in range(size):
        x = i - (size - 1) / 2.0
        nilai = math.exp(-(x * x) / (2.0 * sigma * sigma))
        w.append(nilai)
        total += nilai
    return [nilai / total for nilai in w]


def _filter_valid(a, w):
    """Konvolusi separabel dengan jendela 1D w, hanya daerah jendela penuh."""
    n = len(w)
    tinggi, lebar = len(a), len(a[0])
    h, wd = tinggi - n + 1, lebar - n + 1
    t = [[0.0] * lebar for _ in range(h)]
    # Dua lintasan 1D setara dengan kernel Gaussian 2D, tetapi lebih hemat.
    for i in range(h):
        for k in range(n):
            bobot = w[k]
            baris = a[i + k]
            for j in range(lebar):
                t[i][j] += bobot * baris[j]
    hasil = [[0.0] * wd for _ in range(h)]
    for i in range(h):
        for j in range(wd):
            nilai = 0.0
            for k in range(n):
                nilai += w[k] * t[i][j + k]
            hasil[i][j] = nilai
    return hasil


def _reference_stats(ref, w):
    """Rata-rata lokal dan E[x²] acuan, dipakai ulang untuk tiap filter."""
    if len(ref) < len(w) or len(ref[0]) < len(w):
        raise ValueError("Citra terlalu kecil untuk jendela SSIM %dx%d" % (len(w), len(w)))
    mean = _filter_valid(ref, w)
    kuadrat = [[nilai * nilai for nilai in baris] for baris in ref]
    second = _filter_valid(kuadrat, w)
    return mean, second


def ssim(ref, img, size=11, sigma=1.5, k1=0.01, k2=0.03, L=255.0):
    """SSIM rata-rata (Wang dkk., 2004) untuk dua citra grayscale."""
    _check_images(ref, img)
    w = _gauss_window(size, sigma)
    mean_ref, second_ref = _reference_stats(ref, w)
    return _ssim_score(ref, img, w, mean_ref, second_ref, k1, k2, L)


def _ssim_score(x, y, w, mx, second_ref, k1=0.01, k2=0.03, L=255.0):
    """SSIM manual: hitung varians, kovarians, lalu rata-rata skor lokal."""
    my = _filter_valid(y, w)
    kuadrat = [[nilai * nilai for nilai in baris] for baris in y]
    perkalian = [[x[i][j] * y[i][j] for j in range(len(x[0]))] for i in range(len(x))]
    second_img = _filter_valid(kuadrat, w)
    cross = _filter_valid(perkalian, w)
    c1, c2 = (k1 * L) ** 2, (k2 * L) ** 2
    total = 0.0
    tinggi, lebar = len(mx), len(mx[0])
    for i in range(tinggi):
        for j in range(lebar):
            mean_x, mean_y = mx[i][j], my[i][j]
            var_x = second_ref[i][j] - mean_x * mean_x
            var_y = second_img[i][j] - mean_y * mean_y
            kovarians = cross[i][j] - mean_x * mean_y
            pembilang = (2 * mean_x * mean_y + c1) * (2 * kovarians + c2)
            penyebut = (mean_x * mean_x + mean_y * mean_y + c1) * (var_x + var_y + c2)
            total += pembilang / penyebut
    return total / (tinggi * lebar)


# --------------------------------------------------------------------------- kondisi

def parse_condition(name):
    """Nama folder kondisi -> (jenis, tuple level). Contoh:
    gaussian_sigma_20 -> ('gaussian', (20,)); gaussian_saltpepper_s10_p5 -> ('campuran', (10, 5))."""
    m = re.fullmatch(r"gaussian_saltpepper_s(\d+)_p(\d+)", name)
    if m:
        return "campuran", (int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"gaussian_sigma_(\d+)", name)
    if m:
        return "gaussian", (int(m.group(1)),)
    m = re.fullmatch(r"(saltpepper|salt|pepper)_(\d+)", name)
    if m:
        return m.group(1), (int(m.group(2)),)
    return "lainnya", (0,)


def condition_sort_key(name):
    jenis, level = parse_condition(name)
    order = TYPES.index(jenis) if jenis in TYPES else len(TYPES)
    return (order, level, name)


# --------------------------------------------------------------------------- baca & hitung

def list_images(folder):
    images = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    names = {}
    for path in images:
        stem = path.stem.casefold()
        if stem in names:
            raise ValueError("Nama citra bentrok: %s dan %s" % (names[stem], path))
        names[stem] = path
    return images


def find_clean_image(clean_dir, image_name=None):
    """Cari file acuan asli berdasarkan stem, termasuk bila bukan PNG."""
    images = list_images(clean_dir)
    if not images:
        raise FileNotFoundError("Tidak ada citra di folder citra bersih: %s" % clean_dir)
    if image_name is None:
        return images[0]
    for path in images:
        if path.stem == Path(image_name).stem:
            return path
    raise FileNotFoundError("Citra contoh tidak ada di folder citra bersih: %s" % image_name)


def load_gray(path):
    with Image.open(path) as im:
        if im.mode != "L":
            im = im.convert("L")
        lebar, tinggi = im.size
        data = im.tobytes()
        return [list(data[i * lebar:(i + 1) * lebar]) for i in range(tinggi)]


def collect_jobs(clean_dir, noise_dir, algo_dir, algos=ALGOS):
    """Susun daftar (algoritma, kondisi, nama_citra, path) dan periksa kelengkapan file."""
    clean_dir, noise_dir, algo_dir = Path(clean_dir), Path(noise_dir), Path(algo_dir)
    for label, p in (("citra bersih", clean_dir), ("hasil_noise", noise_dir), ("Algoritma", algo_dir)):
        if not p.is_dir():
            raise FileNotFoundError("Folder %s tidak ditemukan: %s" % (label, p))
    clean = list_images(clean_dir)
    if not clean:
        raise FileNotFoundError("Tidak ada citra di folder citra bersih: %s" % clean_dir)
    conditions = sorted((p.name for p in noise_dir.iterdir() if p.is_dir()), key=condition_sort_key)
    if not conditions:
        raise FileNotFoundError("Tidak ada subfolder kondisi di: %s" % noise_dir)

    jobs, missing = [], []
    for cond in conditions:
        for c in clean:
            name = c.stem + ".png"
            targets = [(NOISY, noise_dir / cond / name)]
            targets += [(a, algo_dir / a / ("hasil_" + a) / ("%s_%s" % (a, cond)) / name) for a in algos]
            for a, path in targets:
                if path.is_file():
                    jobs.append((a, cond, c.stem, c, path))
                else:
                    missing.append(str(path))
    if missing:
        shown = "\n  ".join(missing[:10])
        more = "\n  ... dan %d lainnya" % (len(missing) - 10) if len(missing) > 10 else ""
        raise FileNotFoundError("%d file tidak ditemukan, mis.:\n  %s%s" % (len(missing), shown, more))
    return conditions, [p.stem for p in clean], jobs


def evaluate(clean_dir, noise_dir, algo_dir, algos=ALGOS, verbose=True):
    """Hitung PSNR dan SSIM semua kombinasi. Mengembalikan (kondisi, citra, baris)."""
    conditions, names, jobs = collect_jobs(clean_dir, noise_dir, algo_dir, algos)
    rows = []
    current_stem = None
    w = _gauss_window()
    for i, (algo, cond, stem, cpath, path) in enumerate(jobs, 1):
        if stem != current_stem:
            ref = load_gray(cpath)
            # Acuan yang sama dipakai untuk noisy dan semua hasil filter.
            mean_ref, second_ref = _reference_stats(ref, w)
            current_stem = stem
        img = load_gray(path)
        _check_images(ref, img)
        rows.append({"algoritma": algo, "kondisi": cond, "citra": stem,
                     "psnr": psnr(ref, img),
                     "ssim": _ssim_score(ref, img, w, mean_ref, second_ref)})
        if verbose and i % 100 == 0:
            print("  %d/%d" % (i, len(jobs)))
    return conditions, names, rows


# --------------------------------------------------------------------------- ringkasan

def mean_table(rows, conditions, methods, metric):
    """{(kondisi, metode): rata-rata metrik}."""
    acc = {}
    for r in rows:
        acc.setdefault((r["kondisi"], r["algoritma"]), []).append(r[metric])
    return {k: sum(v) / len(v) for k, v in acc.items() if k[0] in conditions and k[1] in methods}


def winners(table_psnr, table_ssim, conditions, algos):
    """Baris pemenang per kondisi (filter terbaik; 'noisy' tidak ikut dipilih)."""
    out = []
    for c in conditions:
        bp = max(algos, key=lambda a: table_psnr[(c, a)])
        bs = max(algos, key=lambda a: table_ssim[(c, a)])
        out.append({"kondisi": c, "jenis_noise": TYPE_LABEL[parse_condition(c)[0]],
                    "terbaik_psnr": bp, "psnr": table_psnr[(c, bp)],
                    "terbaik_ssim": bs, "ssim": table_ssim[(c, bs)],
                    "noisy_psnr": table_psnr[(c, NOISY)], "noisy_ssim": table_ssim[(c, NOISY)]})
    return out


def win_counts(win_rows, algos):
    """Jumlah kondisi yang dimenangkan tiap algoritma per jenis noise (PSNR dan SSIM)."""
    types = []
    for w in win_rows:
        if w["jenis_noise"] not in types:
            types.append(w["jenis_noise"])
    out = []
    for t in types + ["Total"]:
        sel = [w for w in win_rows if t == "Total" or w["jenis_noise"] == t]
        row = {"jenis_noise": t, "jumlah_kondisi": len(sel)}
        for a in algos:
            row["psnr_" + a] = sum(w["terbaik_psnr"] == a for w in sel)
        for a in algos:
            row["ssim_" + a] = sum(w["terbaik_ssim"] == a for w in sel)
        out.append(row)
    return out


# --------------------------------------------------------------------------- tulis CSV

def write_csv(path, fieldnames, rows, fmt=None):
    fmt = fmt or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (fmt[k] % r[k] if k in fmt else r[k]) for k in fieldnames})


def write_tables(out_dir, rows, conditions, algos):
    methods = [NOISY] + list(algos)
    write_csv(out_dir / "hasil_evaluasi.csv", ["algoritma", "kondisi", "citra", "psnr", "ssim"],
              rows, {"psnr": "%.4f", "ssim": "%.6f"})
    tp = mean_table(rows, conditions, methods, "psnr")
    ts = mean_table(rows, conditions, methods, "ssim")
    for name, tab, f in (("ringkasan_psnr.csv", tp, "%.2f"), ("ringkasan_ssim.csv", ts, "%.4f")):
        data = []
        for c in conditions:
            r = {"kondisi": c, "jenis_noise": TYPE_LABEL[parse_condition(c)[0]]}
            r.update({m: tab[(c, m)] for m in methods})
            data.append(r)
        write_csv(out_dir / "tabel" / name, ["kondisi", "jenis_noise"] + methods, data, {m: f for m in methods})
    win = winners(tp, ts, conditions, algos)
    write_csv(out_dir / "tabel" / "pemenang.csv",
              ["kondisi", "jenis_noise", "terbaik_psnr", "psnr", "terbaik_ssim", "ssim", "noisy_psnr", "noisy_ssim"],
              win, {"psnr": "%.2f", "ssim": "%.4f", "noisy_psnr": "%.2f", "noisy_ssim": "%.4f"})
    cnt = win_counts(win, algos)
    write_csv(out_dir / "tabel" / "kemenangan.csv",
              ["jenis_noise", "jumlah_kondisi"] + ["psnr_" + a for a in algos] + ["ssim_" + a for a in algos], cnt)
    return tp, ts, win


# --------------------------------------------------------------------------- grafik

def _level_label(jenis, level):
    return ("σ=%d" % level[0]) if jenis == "gaussian" else ("%d%%" % level[0])


def plot_lines(out_dir, tab, conditions, algos, metric, ylabel):
    jenis_list = [j for j in ("gaussian", "salt", "pepper", "saltpepper")
                  if any(parse_condition(c)[0] == j for c in conditions)]
    if not jenis_list:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False)
    for ax, jenis in zip(axes.ravel(), jenis_list):
        conds = [c for c in conditions if parse_condition(c)[0] == jenis]
        xs = [parse_condition(c)[1][0] for c in conds]
        for m in [NOISY] + list(algos):
            col, mk, ls = STYLE[m]
            ax.plot(xs, [tab[(c, m)] for c in conds], color=col, marker=mk, linestyle=ls,
                    linewidth=1.8, markersize=6, label="tanpa filter" if m == NOISY else m)
        ax.set_xticks(xs)
        ax.set_xticklabels([_level_label(jenis, parse_condition(c)[1]) for c in conds])
        ax.set_title(TYPE_LABEL[jenis])
        ax.set_xlabel("Tingkat noise (σ dalam level abu-abu)" if jenis == "gaussian"
                      else "Kerapatan noise (% piksel)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(jenis_list):]:
        ax.axis("off")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = out_dir / "grafik" / ("garis_%s.png" % metric)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_heatmaps(out_dir, tab, conditions, algos, metric, fmt, label):
    mixed = [c for c in conditions if parse_condition(c)[0] == "campuran"]
    if not mixed:
        return None
    sig = sorted({parse_condition(c)[1][0] for c in mixed})
    den = sorted({parse_condition(c)[1][1] for c in mixed})
    methods = [NOISY] + list(algos)
    grids = {}
    for m in methods:
        g = [[float("nan")] * len(den) for _ in sig]
        for c in mixed:
            s, p = parse_condition(c)[1]
            g[sig.index(s)][den.index(p)] = tab[(c, m)]
        grids[m] = g
    values = [v for g in grids.values() for row in g for v in row if not math.isnan(v)]
    vmin, vmax = min(values), max(values)
    ncol = 3
    nrow = (len(methods) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.6 * nrow), squeeze=False,
                             layout="constrained")
    im = None
    for ax, m in zip(axes.ravel(), methods):
        im = ax.imshow(grids[m], cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(den)))
        ax.set_xticklabels(["%d%%" % p for p in den])
        ax.set_yticks(range(len(sig)))
        ax.set_yticklabels(["σ=%d" % s for s in sig])
        ax.set_xlabel("Kerapatan salt & pepper")
        ax.set_ylabel("Noise Gaussian")
        ax.set_title("tanpa filter" if m == NOISY else m)
        for i in range(len(sig)):
            for j in range(len(den)):
                v = grids[m][i][j]
                if not math.isnan(v):
                    ax.text(j, i, fmt % v, ha="center", va="center", fontsize=9,
                            color="white" if (v - vmin) / (vmax - vmin + 1e-12) < 0.6 else "black")
    for ax in axes.ravel()[len(methods):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label=label)
    fig.suptitle("Noise campuran: %s rata-rata" % label)
    path = out_dir / "grafik" / ("heatmap_campuran_%s.png" % metric)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- contoh visual

def make_montage(out_dir, clean_dir, noise_dir, algo_dir, cond, image_name, rows, algos):
    """Montase satu citra pada satu kondisi, judul memuat PSNR/SSIM citra itu."""
    clean_path = find_clean_image(clean_dir, image_name)
    stem = clean_path.stem
    name = stem + ".png"
    panels = [("bersih", clean_path, None),
              ("tanpa filter", Path(noise_dir) / cond / name, NOISY)]
    panels += [(a, Path(algo_dir) / a / ("hasil_" + a) / ("%s_%s" % (a, cond)) / name, a) for a in algos]
    score = {(r["algoritma"], r["kondisi"], r["citra"]): r for r in rows}
    n = len(panels)
    ncol = 4
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.8 * nrow), squeeze=False,
                             layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, path, key) in zip(axes.ravel(), panels):
        ax.imshow(load_gray(path), cmap="gray", vmin=0, vmax=255)
        r = score.get((key, cond, stem)) if key else None
        ax.set_title(title if r is None else "%s\nPSNR %.2f dB | SSIM %.3f" % (title, r["psnr"], r["ssim"]),
                     fontsize=9)
    fig.suptitle("%s - %s" % (cond, name), fontsize=11)
    path = out_dir / "contoh_visual" / ("montase_%s.png" % cond)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# kondisi perwakilan tiap jenis noise (dilewati bila tidak ada)
SAMPLE_CONDITIONS = ["gaussian_sigma_20", "salt_30", "pepper_30", "saltpepper_30",
                     "gaussian_saltpepper_s20_p15"]


# --------------------------------------------------------------------------- utama

def run(clean_dir, noise_dir, algo_dir, out_dir, algos=ALGOS, image_name=None, verbose=True):
    out_dir = Path(out_dir)
    # Validasi sebelum perhitungan dan penulisan keluaran yang memakan waktu.
    image_name = find_clean_image(clean_dir, image_name).name
    conditions, names, rows = evaluate(clean_dir, noise_dir, algo_dir, algos, verbose)
    tp, ts, win = write_tables(out_dir, rows, conditions, algos)
    made = [plot_lines(out_dir, tp, conditions, algos, "psnr", "PSNR rata-rata (dB)"),
            plot_lines(out_dir, ts, conditions, algos, "ssim", "SSIM rata-rata"),
            plot_heatmaps(out_dir, tp, conditions, algos, "psnr", "%.1f", "PSNR (dB)"),
            plot_heatmaps(out_dir, ts, conditions, algos, "ssim", "%.3f", "SSIM")]
    for c in SAMPLE_CONDITIONS:
        if c in conditions:
            made.append(make_montage(out_dir, clean_dir, noise_dir, algo_dir, c, image_name, rows, algos))
    return {"kondisi": len(conditions), "citra": len(names), "baris": len(rows),
            "file_gambar": [p for p in made if p], "pemenang": win}


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluasi PSNR dan SSIM hasil filter.")
    p.add_argument("-c", "--clean", default=str(DEFAULT_CLEAN), help="folder citra bersih")
    p.add_argument("-n", "--noise", default=str(DEFAULT_NOISE), help="folder hasil_noise")
    p.add_argument("-a", "--algoritma", default=str(DEFAULT_ALGO), help="folder Algoritma")
    p.add_argument("-o", "--output", default=str(DEFAULT_OUT), help="folder keluaran")
    p.add_argument("--citra", default=None, help="nama citra untuk contoh visual (default: yang pertama)")
    args = p.parse_args(argv)
    try:
        res = run(args.clean, args.noise, args.algoritma, args.output, image_name=args.citra)
    except (FileNotFoundError, ValueError) as e:
        print("ERROR:", e, file=sys.stderr)
        return 1
    print("\nSelesai: %d kondisi x %d citra, %d baris di hasil_evaluasi.csv." %
          (res["kondisi"], res["citra"], res["baris"]))
    print("Keluaran di:", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
