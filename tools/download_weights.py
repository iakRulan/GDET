"""Download the released weights from Google Drive and verify their SHA-256.

Without arguments, the three models with PDT are downloaded. Other files are chosen by their name in
``weights/manifest.json``, for example ``python tools/download_weights.py gdet_xyzibd``.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.error
import urllib.request

FOLDER = Path(__file__).resolve().parents[1] / 'weights'
URL = 'https://drive.usercontent.google.com/download?id={}&export=download&confirm=t'
DEFAULT = ['gdet_pdt_xyzibd', 'gdet_pdt_ipd', 'gdet_pdt_itoddmv']


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(2 ** 20):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest = json.loads((FOLDER / 'manifest.json').read_text())
    names = [Path(name).stem for name in manifest]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', default=DEFAULT, metavar='name', help=', '.join(names) + ', or all')
    chosen = parser.parse_args().names
    chosen = names if chosen == ['all'] else [Path(name).stem for name in chosen]
    if unknown := set(chosen) - set(names):
        parser.error(f'unknown name: {", ".join(sorted(unknown))}. Choose from {", ".join(names)}')
    for name in (f'{stem}.safetensors' for stem in chosen):
        entry, path = manifest[name], FOLDER / name
        if path.is_file() and sha256(path) == entry['sha256']:
            print(f'{name}: already present')
            continue
        page = f'https://drive.google.com/file/d/{entry["drive_id"]}/view'
        partial = path.with_suffix('.part')
        print(f'{name}: downloading {entry["bytes"] / 1e6:.0f} MB')
        try:
            with urllib.request.urlopen(URL.format(entry['drive_id'])) as source, partial.open('wb') as target:
                shutil.copyfileobj(source, target, 2 ** 20)
        except urllib.error.URLError as error:
            raise SystemExit(f'{name}: {error}. Download it in a browser from {page} and save it as {path}')
        if sha256(partial) != entry['sha256']:
            partial.unlink()
            raise SystemExit(f'{name}: wrong checksum. Download it in a browser from {page} and save it as {path}')
        partial.replace(path)
        print(f'{name}: verified')


if __name__ == '__main__':
    main()
