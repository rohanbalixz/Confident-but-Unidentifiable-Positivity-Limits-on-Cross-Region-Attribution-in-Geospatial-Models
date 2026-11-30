"""Which country each CONUS reference tile lies in.

The CONUS tile grid covers the rectangle around the contiguous United States, so some reference
tiles fall in Mexico or Canada. For each of the 500 reference tiles we intersect its 32-km
footprint (EPSG:5070, transformed to lon/lat) with Natural Earth 1:50m admin-0 boundaries
(v5.1.2) and record the share of the tile in the US, Mexico and Canada, and the country holding
most of its land.
Writes data/external/conus_reference_tile_country.json.

Run:
    python tile_country.py --ne path/to/ne_50m_admin_0_countries.geojson
(without --ne the boundary file is downloaded from the Natural Earth repository).
"""
import argparse
import json
import os
import tempfile
import urllib.request

from pyproj import Transformer
from shapely.geometry import Polygon, shape

from common import DATA, EXT

NE_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/"
          "geojson/ne_50m_admin_0_countries.geojson")

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--ne", default=None)
args = p.parse_args()
ne_path = args.ne
if ne_path is None:
    ne_path = os.path.join(tempfile.gettempdir(), "ne_50m_admin_0_countries.geojson")
    if not os.path.exists(ne_path):
        urllib.request.urlretrieve(NE_URL, ne_path)

ne = json.load(open(ne_path))
geo = {f["properties"]["ADM0_A3"]: shape(f["geometry"]) for f in ne["features"]
       if f["properties"]["ADM0_A3"] in ("USA", "MEX", "CAN")}
tr = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
tiles = {}
for r in json.load(open(os.path.join(DATA, "conus", "conus", "transport.json"))):
    x0, y0, x1, y1 = r["bbox_utm"]
    poly = Polygon([tr.transform(x, y) for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])
    share = {k: round(poly.intersection(g).area / poly.area, 4) for k, g in geo.items()}
    tiles[r["tile_id"]] = {"majority_land": max(share, key=share.get), "share": share}
out = {"source": "Natural Earth 1:50m admin-0 countries v5.1.2", "url": NE_URL, "tiles": tiles}
with open(os.path.join(EXT, "conus_reference_tile_country.json"), "w") as f:
    json.dump(out, f, indent=1)
counts = {}
for v in tiles.values():
    counts[v["majority_land"]] = counts.get(v["majority_land"], 0) + 1
print("majority land country of the reference tiles:", counts)
