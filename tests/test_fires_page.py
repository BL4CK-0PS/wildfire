"""The Past Fires page shows documented fire sites and is reachable from every workspace."""
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


def test_each_site_requests_real_imagery_with_detections_for_its_date() -> None:
    html = (FRONTEND / "fires.html").read_text(encoding="utf-8")
    urls = [u.replace("&amp;", "&") for u in re.findall(r'<img[^>]+src="(https://[^"]+)"', html)]
    assert all(urlparse(u).hostname == "gibs.earthdata.nasa.gov" for u in urls)
    queries = [parse_qs(urlparse(u).query) for u in urls]
    assert [q["TIME"][0] for q in queries] == ["2019-02-24", "2021-03-05", "2024-04-26"]
    assert all("Thermal_Anomalies" in q["LAYERS"][0] for q in queries)


def test_page_is_linked_from_every_workspace() -> None:
    for name in ("index.html", "satellite.html", "environment.html"):
        assert 'href="fires.html"' in (FRONTEND / name).read_text(encoding="utf-8"), name
