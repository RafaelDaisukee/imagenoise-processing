"""
box.py - Box filter (rata-rata) 3x3, ditulis dari nol TANPA library, untuk project PCD.

Satu-satunya import adalah `os` (hanya untuk membuat folder dan membaca daftar
file). Semua pengolahan citra ditulis sendiri di file ini:
    1. Pembaca PNG  : dekompresi DEFLATE (inflate) dan pembalikan filter baris PNG
    2. Box filter 3x3 dengan zero padding
    3. Penulis PNG  : CRC-32 dan Adler-32 dihitung sendiri, data tidak dikompresi

Cara kerja (jendela 3x3):
    Setiap piksel diganti rata-rata 9 piksel di jendela 3x3 (semua bobot sama, 1/9):
        g(x, y) = (1/9) * jumlah f(x+s, y+t),  s, t = -1, 0, 1
    Pembulatan ke integer terdekat dilakukan dengan bilangan bulat: (jumlah + 4) // 9.
    Rata-rata 9 nilai 0..255 selalu di dalam 0..255, jadi tidak perlu clipping.

Zero padding: citra diberi bingkai 1 piksel bernilai 0 (hitam) di sekelilingnya,
sehingga piksel di tepi citra tetap punya 8 tetangga dan ikut difilter.

Struktur folder (skrip ini berada di folder utama project, sejajar dengan
gaussian.py, median.py, min.py, dan evaluasi.py):
    <folder utama>/
        box.py                       <- skrip ini
        3. Noise/
            hasil_noise/                  <- input (21 subfolder kondisi noise)
        Algoritma/
            box/
                hasil_box/           <- output, dibuat otomatis
                    box_<kondisi>/   <- mis. box_gaussian_sigma_10/
                        kodim01.png ... kodim24.png

Folder dicari relatif terhadap lokasi skrip, jadi boleh dijalankan dari mana pun.
Untuk mengubah lokasi, ganti INPUT_DIR dan OUTPUT_DIR di bawah.

Cara pakai:
    python box.py

Batasan:
    - Input harus PNG grayscale 8-bit tanpa interlace (sesuai keluaran noise.py).
    - PNG hasil tetap valid dan bisa dibuka di aplikasi apa pun, tetapi ukuran
      filenya lebih besar (sekitar 64 KB per citra 256x256) karena tidak dikompresi.
    - Berjalan dengan loop Python biasa, jadi lebih lambat daripada versi numpy.
"""

import os

ALGO = "box"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "3. Noise", "hasil_noise")
OUTPUT_DIR = os.path.join(BASE_DIR, "Algoritma", ALGO, "hasil_" + ALGO)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# 1. Checksum (dipakai penulis dan pembaca PNG)
# ---------------------------------------------------------------------------

CRC_TABLE = []
for _n in range(256):
    _c = _n
    for _ in range(8):
        if _c & 1:
            _c = 0xEDB88320 ^ (_c >> 1)
        else:
            _c = _c >> 1
    CRC_TABLE.append(_c)


def crc32(data):
    """CRC-32 (dipakai pada setiap chunk PNG)."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc = CRC_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def adler32(data):
    """Adler-32 (dipakai pada akhir aliran zlib)."""
    a, b = 1, 0
    for byte in data:
        a = (a + byte) % 65521
        b = (b + a) % 65521
    return (b << 16) | a


# ---------------------------------------------------------------------------
# 2. Inflate: dekompresi DEFLATE (RFC 1951)
# ---------------------------------------------------------------------------

LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
            35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
             3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]
DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385,
             513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577]
DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
              8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]
CODE_LENGTH_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]


def build_huffman(lengths):
    """Susun tabel pencarian Huffman kanonik dari daftar panjang kode.

    Mengembalikan (tabel, bit_maks). Tabel diindeks dengan bit_maks bit berikutnya
    dari aliran (urutan bit DEFLATE); isinya (simbol << 4) | panjang_kode.
    """
    maxbits = 0
    for length in lengths:
        if length > maxbits:
            maxbits = length
    count = [0] * (maxbits + 2)
    for length in lengths:
        if length:
            count[length] += 1
    next_code = [0] * (maxbits + 2)
    code = 0
    for bits in range(1, maxbits + 1):
        code = (code + count[bits - 1]) << 1
        next_code[bits] = code
    size = 1 << maxbits
    table = [None] * size
    for symbol in range(len(lengths)):
        length = lengths[symbol]
        if not length:
            continue
        code = next_code[length]
        next_code[length] += 1
        reversed_code = 0                      # DEFLATE membaca kode Huffman dari bit paling atas
        for i in range(length):
            reversed_code = (reversed_code << 1) | ((code >> i) & 1)
        for index in range(reversed_code, size, 1 << length):
            table[index] = (symbol << 4) | length
    return table, maxbits


def fixed_tables():
    lit = [8] * 144 + [9] * 112 + [7] * 24 + [8] * 8
    return build_huffman(lit), build_huffman([5] * 32)


class Inflater:
    """Dekompresor DEFLATE sederhana: blok stored, fixed Huffman, dan dynamic Huffman."""

    def __init__(self, src, start):
        self.src = bytes(src) + b"\x00" * 8     # bantalan agar pembacaan di ujung data aman
        self.ip = start
        self.bitbuf = 0
        self.bitcnt = 0
        self.out = bytearray()

    def get_bits(self, n):
        while self.bitcnt < n:
            self.bitbuf |= self.src[self.ip] << self.bitcnt
            self.ip += 1
            self.bitcnt += 8
        value = self.bitbuf & ((1 << n) - 1)
        self.bitbuf >>= n
        self.bitcnt -= n
        return value

    def get_symbol(self, table, maxbits):
        while self.bitcnt < maxbits:
            self.bitbuf |= self.src[self.ip] << self.bitcnt
            self.ip += 1
            self.bitcnt += 8
        entry = table[self.bitbuf & ((1 << maxbits) - 1)]
        if entry is None:
            raise ValueError("data terkompresi rusak (kode Huffman tidak valid)")
        length = entry & 15
        self.bitbuf >>= length
        self.bitcnt -= length
        return entry >> 4

    def run(self):
        while True:
            final = self.get_bits(1)
            block_type = self.get_bits(2)
            if block_type == 0:
                self.stored_block()
            elif block_type == 1:
                lit, dist = fixed_tables()
                self.codes_block(lit[0], lit[1], dist[0], dist[1])
            elif block_type == 2:
                lit, dist = self.read_dynamic_tables()
                self.codes_block(lit[0], lit[1], dist[0], dist[1])
            else:
                raise ValueError("data terkompresi rusak (tipe blok tidak valid)")
            if final:
                return self.out

    def stored_block(self):
        drop = self.bitcnt & 7                  # buang sisa bit sampai batas byte
        self.bitbuf >>= drop
        self.bitcnt -= drop
        self.ip -= self.bitcnt >> 3             # kembalikan byte yang sudah terlanjur dibaca
        self.bitbuf = 0
        self.bitcnt = 0
        length = self.src[self.ip] | (self.src[self.ip + 1] << 8)
        check = self.src[self.ip + 2] | (self.src[self.ip + 3] << 8)
        if length ^ 0xFFFF != check:
            raise ValueError("data terkompresi rusak (blok stored)")
        self.ip += 4
        self.out.extend(self.src[self.ip:self.ip + length])
        self.ip += length

    def read_dynamic_tables(self):
        hlit = self.get_bits(5) + 257
        hdist = self.get_bits(5) + 1
        hclen = self.get_bits(4) + 4
        cl_lengths = [0] * 19
        for i in range(hclen):
            cl_lengths[CODE_LENGTH_ORDER[i]] = self.get_bits(3)
        cl_table, cl_max = build_huffman(cl_lengths)
        lengths = []
        while len(lengths) < hlit + hdist:
            symbol = self.get_symbol(cl_table, cl_max)
            if symbol < 16:
                lengths.append(symbol)
            elif symbol == 16:
                if not lengths:
                    raise ValueError("data terkompresi rusak (tabel panjang kode)")
                lengths.extend([lengths[-1]] * (3 + self.get_bits(2)))
            elif symbol == 17:
                lengths.extend([0] * (3 + self.get_bits(3)))
            else:
                lengths.extend([0] * (11 + self.get_bits(7)))
        if len(lengths) != hlit + hdist:
            raise ValueError("data terkompresi rusak (tabel panjang kode)")
        return build_huffman(lengths[:hlit]), build_huffman(lengths[hlit:])

    def codes_block(self, ltab, lmax, dtab, dmax):
        """Dekode simbol literal/panjang+jarak sampai simbol akhir blok (256)."""
        src, ip, bitbuf, bitcnt, out = self.src, self.ip, self.bitbuf, self.bitcnt, self.out
        lmask = (1 << lmax) - 1
        dmask = (1 << dmax) - 1
        while True:
            while bitcnt < lmax:
                bitbuf |= src[ip] << bitcnt
                ip += 1
                bitcnt += 8
            entry = ltab[bitbuf & lmask]
            if entry is None:
                raise ValueError("data terkompresi rusak (kode literal tidak valid)")
            used = entry & 15
            symbol = entry >> 4
            bitbuf >>= used
            bitcnt -= used
            if symbol < 256:
                out.append(symbol)
                continue
            if symbol == 256:
                break
            symbol -= 257
            if symbol >= 29:
                raise ValueError("data terkompresi rusak (kode panjang tidak valid)")
            extra = LEN_EXTRA[symbol]
            length = LEN_BASE[symbol]
            if extra:
                while bitcnt < extra:
                    bitbuf |= src[ip] << bitcnt
                    ip += 1
                    bitcnt += 8
                length += bitbuf & ((1 << extra) - 1)
                bitbuf >>= extra
                bitcnt -= extra
            while bitcnt < dmax:
                bitbuf |= src[ip] << bitcnt
                ip += 1
                bitcnt += 8
            entry = dtab[bitbuf & dmask]
            if entry is None:
                raise ValueError("data terkompresi rusak (kode jarak tidak valid)")
            used = entry & 15
            dsym = entry >> 4
            bitbuf >>= used
            bitcnt -= used
            if dsym >= 30:
                raise ValueError("data terkompresi rusak (kode jarak tidak valid)")
            extra = DIST_EXTRA[dsym]
            distance = DIST_BASE[dsym]
            if extra:
                while bitcnt < extra:
                    bitbuf |= src[ip] << bitcnt
                    ip += 1
                    bitcnt += 8
                distance += bitbuf & ((1 << extra) - 1)
                bitbuf >>= extra
                bitcnt -= extra
            if distance > len(out):
                raise ValueError("data terkompresi rusak (jarak melebihi data)")
            start = len(out) - distance
            if distance >= length:
                out.extend(out[start:start + length])
            else:
                for i in range(length):         # salinan yang saling tumpang tindih
                    out.append(out[start + i])
        self.ip, self.bitbuf, self.bitcnt = ip, bitbuf, bitcnt


# ---------------------------------------------------------------------------
# 3. Baca dan tulis PNG
# ---------------------------------------------------------------------------

def read_png(path):
    """Baca PNG grayscale 8-bit. Mengembalikan daftar baris (list of list int 0..255)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != PNG_SIGNATURE:
        raise ValueError("%s bukan file PNG" % path)
    pos = 8
    header = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length = int.from_bytes(data[pos:pos + 4], "big")
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            header = body
        elif tag == b"IDAT":
            idat.extend(body)
        elif tag == b"IEND":
            break
    if header is None or len(idat) < 6:
        raise ValueError("%s: struktur PNG tidak lengkap" % path)
    width = int.from_bytes(header[0:4], "big")
    height = int.from_bytes(header[4:8], "big")
    depth, color, _, _, interlace = header[8:13]
    if (depth, color, interlace) != (8, 0, 0):
        raise ValueError("%s: hanya PNG grayscale 8-bit tanpa interlace yang didukung" % path)

    cmf, flg = idat[0], idat[1]
    if (cmf & 15) != 8 or ((cmf << 8) | flg) % 31 != 0 or (flg & 32):
        raise ValueError("%s: header zlib tidak didukung" % path)
    try:
        raw = Inflater(idat, 2).run()
    except IndexError:
        raise ValueError("%s: data PNG terpotong" % path)
    if adler32(raw) != int.from_bytes(idat[-4:], "big"):
        raise ValueError("%s: checksum data PNG tidak cocok (file rusak)" % path)
    if len(raw) != height * (width + 1):
        raise ValueError("%s: ukuran data PNG tidak sesuai" % path)

    rows = []
    prev = [0] * width
    pos = 0
    for _ in range(height):
        ftype = raw[pos]
        line = raw[pos + 1:pos + 1 + width]
        pos += 1 + width
        cur = [0] * width
        if ftype == 0:                          # None
            cur = list(line)
        elif ftype == 1:                        # Sub
            left = 0
            for x in range(width):
                left = (line[x] + left) & 0xFF
                cur[x] = left
        elif ftype == 2:                        # Up
            for x in range(width):
                cur[x] = (line[x] + prev[x]) & 0xFF
        elif ftype == 3:                        # Average
            left = 0
            for x in range(width):
                left = (line[x] + ((left + prev[x]) >> 1)) & 0xFF
                cur[x] = left
        elif ftype == 4:                        # Paeth
            left = 0
            upleft = 0
            for x in range(width):
                up = prev[x]
                p = left + up - upleft
                pa = p - left if p >= left else left - p
                pb = p - up if p >= up else up - p
                pc = p - upleft if p >= upleft else upleft - p
                if pa <= pb and pa <= pc:
                    pred = left
                elif pb <= pc:
                    pred = up
                else:
                    pred = upleft
                left = (line[x] + pred) & 0xFF
                cur[x] = left
                upleft = up
        else:
            raise ValueError("%s: tipe filter PNG tidak dikenal" % path)
        rows.append(cur)
        prev = cur
    return rows


def png_chunk(tag, body):
    return (len(body).to_bytes(4, "big") + tag + body
            + crc32(tag + body).to_bytes(4, "big"))


def write_png(path, rows):
    """Tulis PNG grayscale 8-bit. Data dikemas dalam blok 'stored' (tanpa kompresi)."""
    height = len(rows)
    width = len(rows[0])
    raw = bytearray()
    for row in rows:
        raw.append(0)                           # tipe filter baris: None
        raw.extend(bytes(row))
    stream = bytearray(b"\x78\x01")             # header zlib
    pos = 0
    while True:
        block = raw[pos:pos + 65535]
        pos += len(block)
        final = 1 if pos >= len(raw) else 0
        n = len(block)
        stream.append(final)
        stream.extend(n.to_bytes(2, "little"))
        stream.extend((n ^ 0xFFFF).to_bytes(2, "little"))
        stream.extend(block)
        if final:
            break
    stream.extend(adler32(raw).to_bytes(4, "big"))
    ihdr = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([8, 0, 0, 0, 0])
    with open(path, "wb") as f:
        f.write(PNG_SIGNATURE + png_chunk(b"IHDR", ihdr)
                + png_chunk(b"IDAT", bytes(stream)) + png_chunk(b"IEND", b""))


# ---------------------------------------------------------------------------
# 4. Filter
# ---------------------------------------------------------------------------

def zero_pad(rows):
    """Beri bingkai 1 piksel bernilai 0 di sekeliling citra."""
    width = len(rows[0])
    zero_row = [0] * (width + 2)
    return [zero_row] + [[0] + row + [0] for row in rows] + [zero_row]


def apply_filter(rows):
    """Box filter 3x3: rata-rata 9 piksel jendela (zero padding)."""
    height = len(rows)
    width = len(rows[0])
    padded = zero_pad(rows)
    result = []
    for y in range(height):
        top, mid, bottom = padded[y], padded[y + 1], padded[y + 2]
        new_row = [0] * width
        for x in range(width):
            total = (top[x] + top[x + 1] + top[x + 2]
                     + mid[x] + mid[x + 1] + mid[x + 2]
                     + bottom[x] + bottom[x + 1] + bottom[x + 2])
            new_row[x] = (total + 4) // 9       # pembulatan ke terdekat dari total / 9
        result.append(new_row)
    return result


# ---------------------------------------------------------------------------
# 5. Proses semua citra
# ---------------------------------------------------------------------------

def process(noise_dir, out_dir, verbose=True):
    """Filter semua citra PNG di semua subfolder kondisi noise.

    Mengembalikan dict {nama_folder_hasil: jumlah_citra}.
    """
    if not os.path.isdir(noise_dir):
        raise FileNotFoundError("Folder hasil_noise tidak ditemukan: %s" % noise_dir)
    conditions = sorted(name for name in os.listdir(noise_dir)
                        if os.path.isdir(os.path.join(noise_dir, name)))
    if not conditions:
        raise FileNotFoundError("Tidak ada subfolder kondisi noise di: %s" % noise_dir)

    counts = {}
    for cond in conditions:
        source = os.path.join(noise_dir, cond)
        files = sorted(name for name in os.listdir(source) if name.lower().endswith(".png"))
        target_name = "%s_%s" % (ALGO, cond)
        target = os.path.join(out_dir, target_name)
        os.makedirs(target, exist_ok=True)
        for name in files:
            result = apply_filter(read_png(os.path.join(source, name)))
            write_png(os.path.join(target, name), result)
        counts[target_name] = len(files)
        if verbose:
            print("%-45s %d citra" % (target_name, len(files)))
    return counts


def main():
    try:
        counts = process(INPUT_DIR, OUTPUT_DIR)
    except (FileNotFoundError, ValueError) as error:
        print("ERROR: %s" % error)
        return
    total = 0
    for name in counts:
        total += counts[name]
    print("\nSelesai: %d kondisi, %d citra tersimpan di '%s'." % (len(counts), total, OUTPUT_DIR))


if __name__ == "__main__":
    main()