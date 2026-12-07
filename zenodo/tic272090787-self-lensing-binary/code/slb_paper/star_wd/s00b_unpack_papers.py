"""s00b_unpack_papers.py -- unpack the arXiv e-print sources (cache/papers/*.src) into cache/papers/x_<name>/,
keeping only text-like members (.tex .txt .dat .bbl .tab .csv).  Run with python -I.  The sources are data:
they are only grepped for calibration coefficients and quoted numbers."""
import os, glob, tarfile, gzip, io

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, 'cache/papers')
KEEP = ('.tex', '.txt', '.dat', '.bbl', '.tab', '.csv', '.mrt')
for src in sorted(glob.glob(os.path.join(P, '*.src'))):
    name = os.path.basename(src)[:-4]
    out = os.path.join(P, 'x_' + name)
    if os.path.isdir(out) and os.listdir(out):
        continue
    os.makedirs(out, exist_ok=True)
    n = 0
    try:
        with tarfile.open(src, 'r:*') as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.lower().endswith(KEEP):
                    continue
                base = os.path.basename(m.name)           # flatten; never trust member paths
                data = tf.extractfile(m).read()
                open(os.path.join(out, base), 'wb').write(data); n += 1
    except tarfile.ReadError:
        try:
            data = gzip.open(src).read()
        except OSError:
            data = open(src, 'rb').read()
        if data[:4] == b'%PDF':
            open(os.path.join(out, 'main.pdf'), 'wb').write(data)
        else:
            open(os.path.join(out, 'main.tex'), 'wb').write(data)
        n = 1
    print(name, n, 'files')
