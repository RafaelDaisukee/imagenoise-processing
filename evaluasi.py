"""
evaluasi.py - Evaluasi PSNR dan SSIM hasil filter untuk project PCD.

Membandingkan citra hasil filter (box, gaussian, median, min, max) dan citra
ber-noise (tanpa filter, sebagai pembanding) dengan citra bersih.

Struktur folder (skrip ini berada di Evaluasi/, sejajar dengan folder lain):
    Data Preprocessing/hasil_preprocessing/   <- citra bersih (24 PNG)
    Noise/hasil_noise/<kondisi>/              <- citra ber-noise (21 kondisi)
    Algoritma/<algo>/hasil_<algo>/<algo>_<kondisi>/   <- hasil filter
    Evaluasi/                                 <- skrip ini + hasilnya

Keluaran (dibuat otomatis di Evaluasi/ atau folder dari opsi -o):
    hasil_evaluasi.csv      data mentah: algoritma, kondisi, citra, psnr, ssim
                            ("noisy" = citra ber-noise tanpa filter)
    tabel/ringkasan_psnr.csv, ringkasan_ssim.csv   rata-rata 24 citra per kondisi
    tabel/pemenang.csv      algoritma terbaik per kondisi (PSNR dan SSIM)
    tabel/kemenangan.csv    jumlah kondisi yang dimenangkan tiap algoritma per jenis noise
    grafik/                 garis PSNR/SSIM per jenis noise, heatmap noise campuran
    contoh_visual/          montase satu citra: bersih, noisy, hasil 5 filter

Metrik (citra grayscale 8-bit, rentang 0..255):
    PSNR = 10 * log10(255^2 / MSE). Bila MSE = 0 (citra identik), dibatasi 100 dB.
    SSIM = SSIM standar Wang dkk. (2004): jendela Gaussian 11x11, sigma 1,5,
           K1 = 0,01, K2 = 0,03, L = 255, dirata-rata pada daerah jendela penuh
           (tepi 5 piksel tidak dihitung). Diuji cocok dengan scikit-image.
    Rata-rata per kondisi = rata-rata aritmetika atas semua citra.

Cara pakai:
    python evaluasi.py
    python evaluasi.py -c "../Data Preprocessing/hasil_preprocessing" \\
                       -n ../Noise/hasil_noise -a ../Algoritma -o hasil
    python evaluasi.py --citra kodim05.png      (citra untuk contoh visual)

Kebutuhan: Python 3.8+, numpy, Pillow, matplotlib.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ALGOS = ["box", "gaussian", "median", "min", "max"]
NOISY = "noisy"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PSNR_CAP = 100.0

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CLEAN = BASE_DIR.parent / "Data Preprocessing" / "hasil_preprocessing"
DEFAULT_NOISE = BASE_DIR.parent / "Noise" / "hasil_noise"
DEFAULT_ALGO = BASE_DIR.parent / "Algoritma"
DEFAULT_OUT = BASE_DIR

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
    d = ref.astype(np.float64) - img.astype(np.float64)
    mse = float(np.mean(d * d))
    if mse == 0.0:
        return PSNR_CAP
    return min(PSNR_CAP, 10.0 * np.log10(255.0 ** 2 / mse))


def _gauss_window(size=11, sigma=1.5):
    x = np.arange(size) - (size - 1) / 2.0
    w = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return w / w.sum()


def _filter_valid(a, w):
    """Konvolusi separabel dengan jendela 1D w, hanya daerah jendela penuh."""
    n = len(w)
    h, wd = a.shape
    t = sum(w[k] * a[k:h - n + 1 + k, :] for k in range(n))
    return sum(w[k] * t[:, k:wd - n + 1 + k] for k in range(n))


def ssim(ref, img, size=11, sigma=1.5, k1=0.01, k2=0.03, L=255.0):
    """SSIM rata-rata (Wang dkk., 2004) untuk dua citra grayscale."""
    x = ref.astype(np.float64)
    y = img.astype(np.float64)
    if min(x.shape) < size:
        raise ValueError("Citra terlalu kecil untuk jendela SSIM %dx%d" % (size, size))
    w = _gauss_window(size, sigma)
    mx, my = _filter_valid(x, w), _filter_valid(y, w)
    sxx = _filter_valid(x * x, w) - mx * mx
    syy = _filter_valid(y * y, w) - my * my
    sxy = _filter_valid(x * y, w) - mx * my
    c1, c2 = (k1 * L) ** 2, (k2 * L) ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(s.mean())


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
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTENSIONS)


def load_gray(path):
    with Image.open(path) as im:
        if im.mode != "L":
            im = im.convert("L")
        return np.array(im, dtype=np.uint8)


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
    cache, rows = {}, []
    for i, (algo, cond, stem, cpath, path) in enumerate(jobs, 1):
        if stem not in cache:
            cache = {stem: load_gray(cpath)}   # simpan 1 citra bersih saja
        ref, img = cache[stem], load_gray(path)
        if ref.shape != img.shape:
            raise ValueError("Ukuran berbeda: %s %s vs %s" % (path, img.shape, ref.shape))
        rows.append({"algoritma": algo, "kondisi": cond, "citra": stem,
                     "psnr": psnr(ref, img), "ssim": ssim(ref, img)})
        if verbose and i % 500 == 0:
            print("  %d/%d" % (i, len(jobs)))
    return conditions, names, rows


# --------------------------------------------------------------------------- ringkasan

def mean_table(rows, conditions, methods, metric):
    """{(kondisi, metode): rata-rata metrik}."""
    acc = {}
    for r in rows:
        acc.setdefault((r["kondisi"], r["algoritma"]), []).append(r[metric])
    return {k: float(np.mean(v)) for k, v in acc.items() if k[0] in conditions}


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
        g = np.full((len(sig), len(den)), np.nan)
        for c in mixed:
            s, p = parse_condition(c)[1]
            g[sig.index(s), den.index(p)] = tab[(c, m)]
        grids[m] = g
    vmin = min(np.nanmin(g) for g in grids.values())
    vmax = max(np.nanmax(g) for g in grids.values())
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
                v = grids[m][i, j]
                if not np.isnan(v):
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
    stem = Path(image_name).stem
    name = stem + ".png"
    panels = [("bersih", Path(clean_dir) / name, None),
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
    conditions, names, rows = evaluate(clean_dir, noise_dir, algo_dir, algos, verbose)
    tp, ts, win = write_tables(out_dir, rows, conditions, algos)
    made = [plot_lines(out_dir, tp, conditions, algos, "psnr", "PSNR rata-rata (dB)"),
            plot_lines(out_dir, ts, conditions, algos, "ssim", "SSIM rata-rata"),
            plot_heatmaps(out_dir, tp, conditions, algos, "psnr", "%.1f", "PSNR (dB)"),
            plot_heatmaps(out_dir, ts, conditions, algos, "ssim", "%.3f", "SSIM")]
    image_name = image_name or (names[0] + ".png")
    if Path(image_name).stem not in names:
        raise FileNotFoundError("Citra contoh tidak ada di folder citra bersih: %s" % image_name)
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
