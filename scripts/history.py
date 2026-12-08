"""Restore the pre-reorganization source layout for historical MCEG checks."""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / 'mceg/history/pre_reorganization_20261208'


def restore(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((SNAPSHOT / 'manifest.json').read_text())
    archive = SNAPSHOT / 'source.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest['archive_sha256']:
        raise ValueError('Source snapshot checksum mismatch')
    destination.mkdir(parents=True)
    with tarfile.open(archive) as stream:
        stream.extractall(destination, filter='data')
    for name, digest in manifest['files'].items():
        if hashlib.sha256((destination / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Snapshot checksum mismatch: {name}')
    def references(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield from references(key)
                yield from references(item)
        elif isinstance(value, list):
            for item in value:
                yield from references(item)
        elif isinstance(value, str) and value.startswith(('data/', 'results/', 'zenodo/', 'mceg/history/')):
            yield value

    # MCEG rejects symlinks escaping --root. Copy only referenced artifacts,
    # never the survey cache, and keep the historical check view independent.
    names = set()
    for path in (destination / 'mceg/contracts').glob('*.yaml'):
        names.update(references(yaml.safe_load(path.read_text())))
    for name in sorted(names):
        source = ROOT / name
        if source.is_file() and not (destination / name).exists():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(restore(args.destination))


if __name__ == '__main__':
    main()
