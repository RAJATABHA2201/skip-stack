"""Write the poster's QR codes as SVG files (qr_*.svg next to this script). Needs `segno` (pip install segno).

Run once, or again if a link changes:  python docs/poster/make_qr.py
"""
from pathlib import Path

import segno

HERE = Path(__file__).resolve().parent
LINKS = {"qr_sarcslab.svg": "https://sarcslab.org",
         "qr_github.svg": "https://github.com/RAJATABHA2201/skip-stack"}

for name, url in LINKS.items():
    segno.make(url, error="m", micro=False).save(str(HERE / name), kind="svg", border=0, dark="#1c2040",
                                                  xmldecl=False, omitsize=True, nl=False)
    print(name, url)
