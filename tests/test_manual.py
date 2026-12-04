import math
import tempfile
import unittest
from pathlib import Path
from PIL import Image
import evaluasi
import median


class ManualTest(unittest.TestCase):
    def test_path_default_sesuai_workspace(self):
        root = Path(median.__file__).resolve().parent
        self.assertEqual(median.DEFAULT_INPUT, root / '3. Noise' / 'hasil_noise')
        self.assertEqual(evaluasi.DEFAULT_CLEAN, root / '2. Data Preprocessing' / 'hasil_preprocessing')
        self.assertEqual(evaluasi.DEFAULT_NOISE, median.DEFAULT_INPUT)
        self.assertEqual(median.DEFAULT_OUTPUT, evaluasi.DEFAULT_ALGO / 'median' / 'hasil_median')

    def test_median_menolak_nama_bentrok_sebelum_menulis(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for cond in ['a', 'b']:
                target = root / 'noise' / cond
                target.mkdir(parents=True)
                Image.new('L', (12, 12), 50).save(target / 'sama.png')
            Image.new('L', (12, 12), 200).save(root / 'noise' / 'b' / 'sama.bmp')
            with self.assertRaisesRegex(ValueError, 'bentrok'):
                median.process(root / 'noise', root / 'out', verbose=False)
            self.assertFalse((root / 'out').exists())

    def test_acuan_non_png_dan_montase(self):
        for extension in ['bmp', 'jpg']:
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                clean = root / 'clean'
                noise = root / 'noise' / 'gaussian_sigma_20'
                clean.mkdir()
                noise.mkdir(parents=True)
                Image.new('L', (12, 12), 100).save(clean / ('contoh.' + extension))
                Image.new('L', (12, 12), 110).save(noise / 'contoh.png')
                algo = root / 'algo'
                median.process(noise.parent, algo / 'median' / 'hasil_median', verbose=False)
                result = evaluasi.run(clean, noise.parent, algo, root / 'out', ['median'], verbose=False)
                self.assertEqual(result['baris'], 2)
                self.assertTrue((root / 'out' / 'contoh_visual' / 'montase_gaussian_sigma_20.png').is_file())

    def test_acuan_bentrok_ditolak(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ['clean', 'noise/kondisi', 'algo']:
                (root / name).mkdir(parents=True)
            for extension in ['png', 'bmp']:
                Image.new('L', (12, 12)).save(root / 'clean' / ('sama.' + extension))
            with self.assertRaisesRegex(ValueError, 'bentrok'):
                evaluasi.collect_jobs(root / 'clean', root / 'noise', root / 'algo', ['median'])

    def test_median_list_dan_zero_padding(self):
        gambar = [[9, 10, 10], [10, 35, 10], [11, 12, 10]]
        self.assertEqual(median.apply_filter(gambar), [[0, 10, 0], [10, 10, 10], [0, 10, 0]])
        self.assertEqual(gambar[1][1], 35)
        self.assertEqual(median.apply_filter([[200]]), [[0]])

    def test_psnr_list(self):
        self.assertEqual(evaluasi.psnr([[0, 255]], [[0, 255]]), 100)
        self.assertAlmostEqual(evaluasi.psnr([[0, 255]], [[255, 0]]), 0)
        self.assertAlmostEqual(evaluasi.psnr([[100]], [[110]]), 20 * math.log10(255 / 10))

    def test_median_menolak_list_tidak_valid(self):
        for gambar in [[], [[]], [[1], [2, 3]], [[1, 2], [3]]]:
            with self.assertRaises(ValueError):
                median.apply_filter(gambar)

    def test_ssim_list(self):
        ref = [[100] * 13 for _ in range(12)]
        img = [[110] * 13 for _ in range(12)]
        expected = (2 * 100 * 110 + 2.55 ** 2) / (100 ** 2 + 110 ** 2 + 2.55 ** 2)
        self.assertAlmostEqual(evaluasi.ssim(ref, ref), 1)
        self.assertAlmostEqual(evaluasi.ssim(ref, img), expected)
        with self.assertRaises(ValueError):
            evaluasi.ssim([[1]], [[1]])

    def test_konvolusi_manual(self):
        gambar = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        self.assertEqual(evaluasi._filter_valid(gambar, [0.5, 0.5]), [[3, 4], [6, 7]])

    def test_ssim_bervariasi_sesuai_kernel_2d(self):
        ref = [[(i * 31 + j * 17) % 256 for j in range(13)] for i in range(12)]
        img = [[(i * 11 + j * 29) % 256 for j in range(13)] for i in range(12)]
        kernel = [[math.exp(-((i - 5) ** 2 + (j - 5) ** 2) / (2 * 1.5 ** 2))
                   for j in range(11)] for i in range(11)]
        total_bobot = sum(sum(baris) for baris in kernel)
        total = 0.0
        for i in range(2):
            for j in range(3):
                mx = my = ex2 = ey2 = exy = 0.0
                for r in range(11):
                    for c in range(11):
                        bobot = kernel[r][c] / total_bobot
                        x, y = ref[i + r][j + c], img[i + r][j + c]
                        mx += bobot * x
                        my += bobot * y
                        ex2 += bobot * x * x
                        ey2 += bobot * y * y
                        exy += bobot * x * y
                total += ((2 * mx * my + 2.55 ** 2) * (2 * (exy - mx * my) + 7.65 ** 2)
                          / ((mx * mx + my * my + 2.55 ** 2)
                             * (ex2 - mx * mx + ey2 - my * my + 7.65 ** 2)))
        self.assertAlmostEqual(evaluasi.ssim(ref, img), total / 6, places=12)

    def test_baca_simpan_dan_evaluasi(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            clean, noise, algo = root / 'clean', root / 'noise', root / 'algo'
            clean.mkdir()
            cond = 'gaussian_sigma_20'
            (noise / cond).mkdir(parents=True)
            image = Image.new('L', (12, 12), 100)
            image.save(clean / 'contoh.png')
            image.save(noise / cond / 'contoh.png')
            self.assertEqual(median.load_gray(clean / 'contoh.png'), [[100] * 12 for _ in range(12)])
            counts = median.process(noise, algo / 'median' / 'hasil_median', verbose=False)
            self.assertEqual(sum(counts.values()), 1)
            conditions, names, rows = evaluasi.evaluate(clean, noise, algo, ['median'], verbose=False)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['psnr'], 100)
            self.assertAlmostEqual(rows[0]['ssim'], 1)
            tables = evaluasi.write_tables(root / 'out', rows, conditions, ['median'])
            self.assertEqual(len(tables[2]), 1)
            self.assertEqual(len(list((root / 'out').rglob('*.csv'))), 5)
            result = evaluasi.run(clean, noise, algo, root / 'out', ['median'], verbose=False)
            self.assertEqual(len(result['file_gambar']), 3)

    def test_heatmap_kondisi_tidak_lengkap(self):
        conditions = ['gaussian_saltpepper_s10_p5', 'gaussian_saltpepper_s20_p15']
        table = {(c, m): 0.5 for c in conditions for m in ['noisy', 'median']}
        with tempfile.TemporaryDirectory() as folder:
            path = evaluasi.plot_heatmaps(Path(folder), table, conditions, ['median'],
                                          'ssim', '%.3f', 'SSIM')
            self.assertTrue(path.is_file())


if __name__ == '__main__':
    unittest.main()
