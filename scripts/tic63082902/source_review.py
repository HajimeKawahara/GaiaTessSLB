"""Check maintenance edits against immutable trials without changing the originals.

Run in the fit environment from the project root. This review writes only
to temporary directories and prints its JSON report to standard output.
"""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

from . import EVID, ROOT
from .replay import stage, files, digest, records, locate, read

CODE = Path("scripts/tic63082902")
REASONS = {
    "ephem.py": "Remove unused json import. No new archive requests.",
    "joint_plot.py": "Expose the existing prediction routine to accept DA draws in the observation coordinates. Check the original geometry figure unchanged.",
    "pixels.py": "Remove unused TIC constant import.",
    "predict.py": "Remove unused centers import.",
    "radius.py": "Rename the radius index.",
    "spectra.py": "Initialize the temperature grid from the first row, check each gravity row against it and reject empty grids explicitly.",
}
COMMANDS = {
    "pixels": ["run.sh", "pixels"],
    "joint": ["analysis.sh", "joint_plot"],
    "phase": ["analysis.sh", "phase"],
    "thermal": ["analysis.sh", "temperature"],
    "radius": ["analysis.sh", "radius"],
}


def changes():
    manifest = {
        (row["source"], row["sha256"])
        for row in read(EVID / "locations.json")["locations"]
    }
    source = {}
    for name, review in REASONS.items():
        path = CODE / name
        original = EVID / "trial_sources" / (name + ".txt")
        assert (str(path), digest(original)) in manifest
        if name == "ephem.py":
            prior = ast.parse(original.read_text())
            expected = ast.parse((ROOT / path).read_text())
            assert ast.dump(prior.body[1]) == ast.dump(ast.parse("import json").body[0])
            prior.body.pop(1)
            assert ast.dump(prior) == ast.dump(expected)
        source[str(path)] = dict(
            executed=digest(original),
            reviewed=digest(ROOT / path),
            change=review,
            archived=str(original.relative_to(ROOT)),
        )
    return source


def check_empty():
    from . import spectra

    with patch.object(spectra, "spectra", return_value=[]):
        try:
            spectra.white("empty")
        except ValueError as err:
            assert str(err) == "Empty empty atmosphere grid"
        else:
            raise AssertionError("Empty grid accepted")


def raster(p):
    return subprocess.check_output(["pdftoppm", "-r", "160", str(p)])


def test(name, source):
    with tempfile.TemporaryDirectory(prefix="tic63082902-compare-") as tmp:
        dest = Path(tmp) / "case"
        stage(name, dest)
        replaced = []
        for path, info in source.items():
            if (dest / path).exists():
                assert digest(dest / path) == info["executed"]
                shutil.copyfile(ROOT / path, dest / path)
                replaced.append(path)
        assert replaced
        script, target = COMMANDS[name]
        command = ["bash", str(CODE / script), target]
        assert " ".join(command) == records(name)[0]["command"]
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(dest),
            PYTHONNOUSERSITE="1",
            FIT_PY=os.environ.get("FIT_PY", sys.executable),
            NUMBA_NUM_THREADS="8",
            TMPDIR=tmp,
        )
        proc = subprocess.run(
            command, cwd=dest, env=env, text=True, capture_output=True
        )
        if proc.returncode:
            raise RuntimeError(proc.stdout[-800:] + proc.stderr[-1400:])
        matches = {}
        for path, expected in files(name, outputs=True).items():
            f = dest / path
            if digest(f) == expected:
                matches[f.name] = "sha256"
            elif f.suffix == ".pdf" and raster(f) == raster(locate(path, expected)):
                matches[f.name] = "identical raster at 160 dpi"
            else:
                raise ValueError(f"Review changed {path}")
        print(name, len(matches), "matched", file=sys.stderr, flush=True)
        return dict(replaced=replaced, outputs=matches)


def main():
    source = changes()
    check_empty()
    verified = {name: test(name, source) for name in COMMANDS}
    print(
        json.dumps(
            dict(sources=source, empty_grid_test="passed", comparisons=verified),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
