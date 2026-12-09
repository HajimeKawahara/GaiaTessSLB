"""Extract physical columns from the three published archives; see README for sources."""
from argparse import ArgumentParser
import csv
import hashlib
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen
from shutil import copyfileobj

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "mist.txz": ("https://mist.science/data/tarballs_v1.2/MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.4_EEPS.txz",
                 "64644c1be477ae72121bd822b5f0eb67538e7ad8e5374109f52bec8733f32fcb"),
    "montreal.tgz": ("https://www.astro.umontreal.ca/~bergeron/CoolingModels/CoolingModels/AllSequences.tar.gz",
                     "24aac73615f4ca1431b013af9ed6b64242c91c940a0a4bdeea2a60360d61bb0a"),
    "basti.tgz": ("http://basti-iac.oa-abruzzo.inaf.it/WD/c07DAZ02jcGaiaGalex.tgz",
                  "3d74e31ed485aec7394297b1d41f9b980f4f2eecb6a9d499ef609fc25f39d781"),
}


def write_tables(cache):
    for name, (url, digest) in SOURCES.items():
        p = cache / name
        if not p.exists():
            pending = p.with_suffix(p.suffix + ".part")
            with urlopen(url, timeout=180) as src, pending.open("wb") as dst:
                copyfileobj(src, dst)
            if hashlib.sha256(pending.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {url}")
            pending.replace(p)
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected archive: {p}")

    tracks = []
    for name in ("montreal.tgz", "basti.tgz"):
        with tarfile.open(cache / name) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                filename = Path(member.name).name
                if name == "montreal.tgz":
                    match = re.fullmatch(r"seq_(\d{3})_(thick|thin)\.txt", filename)
                    if match is None:
                        continue
                    model, mass = "Montreal_" + match[2], int(match[1]) / 100
                    lines = tar.extractfile(member).read().decode("ascii").splitlines()
                    rows = np.array([[float(v) for v in cols] for line in lines
                                     if len(cols := line.split()) == 6 and cols[0].isdigit()])
                    teff, age = rows[:, 1], rows[:, 4] / 1e9
                else:
                    rows = np.loadtxt(tar.extractfile(member), usecols=(0, 1, 2))
                    model, mass = "BaSTI_DA_C07", rows[0, 1]
                    assert np.allclose(rows[:, 1], mass)
                    teff, age = 10**rows[:, 2], 10**(rows[:, 0] - 9)
                lower_branch = np.arange(len(teff)) >= int(np.argmax(teff))
                mask = lower_branch & (age > 0) & (teff > 2900) & (teff < 34000)
                if not (np.all(np.diff(teff[mask]) < 0) and np.all(np.diff(age[mask]) > 0)):
                    raise ValueError(f"Non-monotone cooling sequence in {filename}")
                tracks.extend((model, mass, t, a) for t, a in zip(teff[mask], age[mask]))
    with (ROOT / "inputs/cooling_tracks.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "wd_mass_msun", "teff_k", "cooling_age_gyr"])
        for model, mass, teff, age in sorted(tracks):
            w.writerow([model, f"{mass:.2f}", f"{teff:.7f}", f"{age:.10g}"])

    lifetimes = []
    with tarfile.open(cache / "mist.txz", "r|xz") as tar:
        for member in tar:
            match = re.fullmatch(r"(\d+)M\.track\.eep(?:_INTERP)?", Path(member.name).name)
            if not match or not 80 <= int(match[1]) <= 740:
                continue
            mass = int(match[1]) / 100
            lines = tar.extractfile(member).read().decode("ascii").splitlines()
            cols = next(s for s in lines if s.startswith("#") and "star_age" in s and "log_Teff" in s).lstrip("#").split()
            age, logt, phase = np.loadtxt(lines, usecols=[cols.index(k) for k in ("star_age", "log_Teff", "phase")]).T
            post = np.flatnonzero(phase == 6)
            if len(post) < 3:
                continue
            peak = np.argmax(logt[post])
            if peak in (0, len(post)-1):
                continue
            i = post[peak]
            lifetimes.append((mass, age[i]/1e9, i+1, logt[i]))
    masses = np.array([r[0] for r in sorted(lifetimes)])
    assert len(set(masses)) == len(masses) and masses.min() <= 0.83 and masses.max() > 6.7
    with (ROOT / "inputs/progenitor_lifetimes.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["initial_mass_msun", "pre_wd_age_gyr", "eep_at_peak_teff", "log10_peak_teff"])
        w.writerows(sorted(lifetimes))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Directory for downloaded model archives")
    cache = parser.parse_args().cache
    cache.mkdir(parents=True, exist_ok=True)
    write_tables(cache)
