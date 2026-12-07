#!/usr/bin/env python3
"""Recover the published Figure 3a/b destination labels from the pinned arXiv v3 PDF."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


PDF_URL = 'https://arxiv.org/pdf/2510.05606v3'
PDF_SHA256 = '6c56280412afaeafd8ae09016b112d1206bcd8a23b97f9c2e7b952555e36fabb'
PANEL_SHA256 = {
    '3a': '28f3ffab8aba0bfbdd375c78556706a70baf4a7b5b1e343a0f42f8bbc9f9a1a9',
    '3b': 'd8f18f8f5d1c5ba0ef8b20e330b87e7c0b8172bb24b3fd806fbcd82a2a0c7a43',
}
RGB_TO_SIGNED_BYTE = {bytes.fromhex('0571b0'): 1, bytes.fromhex('f4a582'): 255, b'\xff\xff\xff': 0}


def decode_rows(path, size):
    with path.open('rb') as raster:
        if raster.readline().strip() != b'P6':
            raise ValueError(f'{path.name}: Poppler did not return raw RGB PPM')
        dimensions = raster.readline()
        while dimensions.startswith(b'#'):
            dimensions = raster.readline()
        if dimensions.split() != [str(size).encode()] * 2 or raster.readline().strip() != b'255':
            raise ValueError(f'{path.name}: expected {size} × {size} with 8-bit channels')
        data = raster.read()
    stride = size * 3
    if len(data) != stride * size:
        raise ValueError(f'{path.name}: unexpected raster byte count')
    try:
        return [
            bytes(RGB_TO_SIGNED_BYTE[data[i:i + 3]] for i in range(start, start + stride, 3))
            for start in range(0, len(data), stride)
        ]
    except KeyError as error:
        raise ValueError(f'{path.name}: unexpected class color {error.args[0].hex()}') from error


def extract(pdf):
    if sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError(f'PDF SHA-256 does not match the pinned file at {PDF_URL}')
    with TemporaryDirectory(prefix='arxiv-v3-fig3-') as workdir:
        prefix = Path(workdir) / 'native'
        subprocess.run(['pdfimages', '-f', '4', '-l', '4', str(pdf), str(prefix)], check=True)
        parent = decode_rows(prefix.with_name('native-000.ppm'), 2047)
        inset = decode_rows(prefix.with_name('native-001.ppm'), 1024)
    if parent != parent[::-1] or any(row != row[::-1] for row in parent):
        raise ValueError('Figure 3a does not reflect exactly across both axes')
    # PPM rows descend in y. Include the two y=0 and x=0 center axes in the quadrant.
    center = 1023
    results = {
        '3a': b''.join(row[center:] for row in parent[center::-1]),
        '3b': b''.join(reversed(inset)),
    }
    for panel, labels in results.items():
        if len(labels) != 1024**2 or sha256(labels).hexdigest() != PANEL_SHA256[panel]:
            raise ValueError(f'Figure {panel} decoded label length or SHA-256 did not match')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path, help=f'pinned PDF from {PDF_URL}')
    parser.add_argument('output_dir', type=Path, help='destination for the two signed int8 arrays')
    args = parser.parse_args()
    try:
        results = extract(args.pdf.resolve())
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for panel, labels in results.items():
            output = args.output_dir / f'arxiv-v3-fig{panel}-reference-outcomes.i8'
            output.write_bytes(labels)
            print(f'{PANEL_SHA256[panel]}  {output}')
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
