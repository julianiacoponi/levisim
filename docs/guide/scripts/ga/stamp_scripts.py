"""Stamps each script tag of docs/ga/index.html with a hash of the file it loads (src="js/ga.js?v=1a2b3c4d").

A browser, or a viewer that holds the page for a while, can keep an old copy of one script beside a
new copy of another, and the scenes then fail to start. With the hash in the address, a changed file
is a new address. Run it after changing anything under docs/ga/js or docs/ga/data:

    python docs/guide/scripts/ga/stamp_scripts.py
"""
import hashlib
import re
from pathlib import Path

PAGE = Path(__file__).resolve().parents[3] / 'ga' / 'index.html'


def stamp():
    def with_hash(match):
        path = match.group(1)
        digest = hashlib.sha256((PAGE.parent / path).read_bytes()).hexdigest()[:8]
        return f'<script src="{path}?v={digest}"></script>'

    text = PAGE.read_text(encoding='utf-8')
    stamped = re.sub(r'<script src="((?:js|data)/[a-z]+\.js)(?:\?v=[0-9a-f]+)?"></script>', with_hash, text)
    PAGE.write_text(stamped, encoding='utf-8')
    return len(re.findall(r'\?v=[0-9a-f]{8}"></script>', stamped))


if __name__ == '__main__':
    print(f'{stamp()} script tags stamped')
