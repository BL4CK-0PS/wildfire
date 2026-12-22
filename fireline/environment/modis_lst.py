"""MODIS land surface temperature (MOD11A2 / MYD11A2 Version 6.1) via the ORNL DAAC MODIS Web Service.

Verified facts (sources in docs/ENVIRONMENTAL_DATA.md):
- NASA CMR: "MODIS/Terra Land Surface Temperature/Emissivity 8-Day L3 Global 1km SIN Grid V061",
  DOI 10.5067/MODIS/MOD11A2.061; "Each pixel value in the MOD11A2 is a simple average of all the
  corresponding MOD11A1 LST pixels collected within that 8-day period." Terra MODIS acquisitions
  ceased on 1 December 2026 (NASA CMR abstract).
- MOD11 C6.1 User's Guide, Table 14: LST_Day_1km / LST_Night_1km uint16, K, valid 7500-65535,
  fill 0, scale 0.02; Day_view_time "Average time of daytime LST observation", hrs, 0-240, fill 255,
  scale 0.1, local solar time (UTC + longitude/15, §3.2); Clear_sky_days "the days in clear-sky
  conditions and with validate LSTs", 1-255, fill 0.
- Table 18 (QC_Day / QC_Night bit flags, bit 0 = LSB) is decoded in ``decode_qc``.
- ORNL subset grid: row 0 is the northern row, row-major; verified against single-pixel queries.
- ORNL allows at most 10 composite dates per subset request.

Daily MOD11A1 / MYD11A1 are only distributed through NASA Earthdata Login-protected services
(LP DAAC, AppEEARS); they are not retrieved here.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from typing import Any

from .http import JsonClient, SourceError
from .records import EnvRecord, iso_utc

ORNL_BASE = "https://modis.ornl.gov/rst/api/v1"
SOURCE = "NASA LP DAAC MODIS LST, via ORNL DAAC MODIS Web Service"
SIN_R = 6371007.181  # MODIS sinusoidal sphere radius (MOD11A2 StructMetadata ProjParams)
MAX_DATES_PER_REQUEST = 10

PRODUCTS: dict[str, dict[str, Any]] = {
    "MOD11A2": {"product_id": "MOD11A2.061", "platform": "Terra", "doi": "10.5067/MODIS/MOD11A2.061",
                "title": "MODIS/Terra Land Surface Temperature/Emissivity 8-Day L3 Global 1km SIN Grid V061",
                "note": "Terra MODIS acquisitions ceased on 1 December 2026 (NASA)."},
    "MYD11A2": {"product_id": "MYD11A2.061", "platform": "Aqua", "doi": "10.5067/MODIS/MYD11A2.061",
                "title": "MODIS/Aqua Land Surface Temperature/Emissivity 8-Day L3 Global 1km SIN Grid V061",
                "note": ""},
}
SPATIAL_RES = "1 km (MODIS sinusoidal grid, 926.6 m cell)"
TEMPORAL_RES = "8-day composite (mean of daily MOD11A1/MYD11A1 clear-sky LST)"
LST_SCALE = 0.02
VIEW_TIME_SCALE = 0.1
K0 = 273.15

_MANDATORY = {0: ("good", "LST produced, good quality"),
              1: ("other_quality", "LST produced, other quality, recommend examination of more detailed QA"),
              2: ("not_produced_cloud", "LST not produced due to cloud effects"),
              3: ("not_produced_other", "LST not produced primarily due to reasons other than cloud")}
_DATAQ = {0: "good data quality", 1: "other quality data", 2: "TBD", 3: "TBD"}
_EMIS = {0: "average emissivity error <= 0.01", 1: "average emissivity error <= 0.02",
         2: "average emissivity error <= 0.04", 3: "average emissivity error > 0.04"}
_LSTERR = {0: "average LST error <= 1K", 1: "average LST error <= 2K",
           2: "average LST error <= 3K", 3: "average LST error > 3K"}


def decode_qc(qc: int) -> dict[str, Any]:
    """MOD11A2 QC_Day/QC_Night bit flags (User's Guide C6.1, Table 18)."""
    if not (0 <= qc <= 255):
        raise ValueError(f"QC value out of range: {qc}")
    m, dq, em, le = qc & 3, (qc >> 2) & 3, (qc >> 4) & 3, (qc >> 6) & 3
    return {"qc_raw": qc, "mandatory_qa": f"{m:02b}", "mandatory_qa_text": _MANDATORY[m][1],
            "data_quality": _DATAQ[dq], "emissivity_error": _EMIS[em], "lst_error": _LSTERR[le],
            "lst_error_max_k": {0: 1.0, 1: 2.0, 2: 3.0, 3: None}[le], "flag": _MANDATORY[m][0]}


def sinusoidal_to_latlon(x: float, y: float) -> tuple[float, float]:
    lat = y / SIN_R
    lon = x / (SIN_R * math.cos(lat))
    return math.degrees(lat), math.degrees(lon)


# Global MODIS sinusoidal grid: upper-left corner and the 1 km cell size (MOD11A2 StructMetadata:
# 1200 cells across a 1111950.519667 m tile; global UL = (-20015109.355798, 10007554.677899)).
GRID_X0 = -20015109.355798
GRID_Y0 = 10007554.677899
CELL_1KM = 1111950.519667 / 1200


def pixel_grid(header: dict[str, Any]) -> list[tuple[int, int, float, float]]:
    """(global_row, global_col, lat, lon) of each subset pixel in ORNL's data order.

    ORNL rounds xllcorner/yllcorner to centimetres, differently for different request sizes;
    snapping each pixel to its integer global grid index makes coordinates (and therefore
    record identities) identical across requests."""
    cs, x0, y0 = float(header["cellsize"]), float(header["xllcorner"]), float(header["yllcorner"])
    nr, nc = int(header["nrows"]), int(header["ncols"])
    out = []
    for r in range(nr):
        for c in range(nc):
            x, y = x0 + (c + 0.5) * cs, y0 + (nr - r - 0.5) * cs
            gc = int(round((x - GRID_X0) / CELL_1KM - 0.5))
            gr = int(round((GRID_Y0 - y) / CELL_1KM - 0.5))
            lat, lon = sinusoidal_to_latlon(GRID_X0 + (gc + 0.5) * CELL_1KM, GRID_Y0 - (gr + 0.5) * CELL_1KM)
            out.append((gr, gc, lat, lon))
    return out


def pixel_centres(header: dict[str, Any]) -> list[tuple[float, float]]:
    """Lat/lon of each subset pixel, in ORNL's data order (row 0 = north, row-major)."""
    return [(lat, lon) for _, _, lat, lon in pixel_grid(header)]


def latlon_to_sinusoidal(lat: float, lon: float) -> tuple[float, float]:
    la = math.radians(lat)
    return SIN_R * math.radians(lon) * math.cos(la), SIN_R * la


def region_request(bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    """Centre point and whole-km half sizes whose sinusoidal-grid box covers every bbox corner.

    ORNL subsets are rectangles in the sinusoidal projection around the centre pixel, where
    meridians are sheared; sizing from the centre latitude alone would miss the corners."""
    w, s, e, n = bbox
    lat, lon = (s + n) / 2.0, (w + e) / 2.0
    xc, yc = latlon_to_sinusoidal(lat, lon)
    corners = [latlon_to_sinusoidal(la, lo) for la in (s, n) for lo in (w, e)]
    half_ew = max(abs(x - xc) for x, _ in corners) / 1000.0
    half_ns = max(abs(y - yc) for _, y in corners) / 1000.0
    # +1 km: the subset is centred on the pixel containing the point, not on the point itself.
    return {"latitude": round(lat, 6), "longitude": round(lon, 6),
            "kmLeftRight": min(100, math.ceil(half_ew) + 1), "kmAboveBelow": min(100, math.ceil(half_ns) + 1)}


class ModisLstProvider:
    def __init__(self, client: JsonClient | None = None) -> None:
        self.client = client or JsonClient(timeout_s=60.0, retries=3, min_interval_s=1.0)

    def composite_dates(self, product: str, lat: float, lon: float) -> list[dict[str, str]]:
        data, _ = self.client.get_json(f"{ORNL_BASE}/{product}/dates", {"latitude": lat, "longitude": lon})
        dates = data.get("dates") if isinstance(data, dict) else None
        if not isinstance(dates, list):
            raise SourceError("ORNL dates response missing 'dates'", code="invalid_response")
        return dates

    def _band(self, product: str, band: str, req: dict[str, Any], d0: str, d1: str) -> dict[str, Any]:
        data, url = self.client.get_json(f"{ORNL_BASE}/{product}/subset",
                                         {**req, "band": band, "startDate": d0, "endDate": d1})
        if not isinstance(data, dict) or "subset" not in data:
            raise SourceError(f"ORNL subset response for {band} has no 'subset'", code="invalid_response")
        data["_url"] = url
        return data

    def fetch(self, product: str, bbox: tuple[float, float, float, float], start: date, end: date,
              *, retrieved: datetime, skip_dates: set[str] | None = None) -> list[EnvRecord]:
        """LST Day/Night records for every 1 km pixel centred inside bbox, for composites in [start, end]."""
        if product not in PRODUCTS:
            raise ValueError(f"unsupported product {product}")
        meta = PRODUCTS[product]
        req = region_request(bbox)
        dates = [d for d in self.composite_dates(product, req["latitude"], req["longitude"])
                 if start <= date.fromisoformat(d["calendar_date"]) <= end
                 and d["calendar_date"] not in (skip_dates or set())]
        records: list[EnvRecord] = []
        for i in range(0, len(dates), MAX_DATES_PER_REQUEST):
            chunk = dates[i:i + MAX_DATES_PER_REQUEST]
            d0, d1 = chunk[0]["modis_date"], chunk[-1]["modis_date"]
            for part in ("Day", "Night"):
                bands = {b: self._band(product, b, req, d0, d1) for b in
                         (f"LST_{part}_1km", f"QC_{part}", f"{part}_view_time", f"Clear_sky_{part.lower()}s")}
                records += self._records(product, meta, part, bands, bbox, retrieved,
                                         wanted={d["modis_date"] for d in chunk})
        return records

    def _records(self, product: str, meta: dict[str, Any], part: str, bands: dict[str, dict[str, Any]],
                 bbox: tuple[float, float, float, float], retrieved: datetime,
                 wanted: set[str] | None = None) -> list[EnvRecord]:
        lst = bands[f"LST_{part}_1km"]
        grid = pixel_grid(lst)
        by_date = {b: {s["modis_date"]: s for s in d["subset"]} for b, d in bands.items()}
        w, s_, e, n = bbox
        out: list[EnvRecord] = []
        variable = f"land_surface_temperature_{part.lower()}"
        for comp in lst["subset"]:
            md = comp["modis_date"]
            if wanted is not None and md not in wanted:
                continue  # only composites that were requested
            start = datetime.fromisoformat(comp["calendar_date"]).replace(tzinfo=timezone.utc)
            end = start + timedelta(days=8) - timedelta(seconds=1)
            qc_s = by_date[f"QC_{part}"].get(md)
            vt_s = by_date[f"{part}_view_time"].get(md)
            cs_s = by_date[f"Clear_sky_{part.lower()}s"].get(md)
            if qc_s is None or vt_s is None or cs_s is None:
                raise SourceError(f"ORNL returned LST but not all companion bands for {md}", code="incomplete_bands")
            for idx, raw in enumerate(comp["data"]):
                grow, gcol, lat, lon = grid[idx]
                if not (w <= lon <= e and s_ <= lat <= n):
                    continue
                qc = decode_qc(int(qc_s["data"][idx]))
                vt_raw, cs_raw = int(vt_s["data"][idx]), int(cs_s["data"][idx])
                raw = int(raw)
                kelvin = round(raw * LST_SCALE, 2) if raw != 0 else None
                value = round(kelvin - K0, 2) if kelvin is not None else None
                missing_reason = None
                flag = qc["flag"]
                if value is None:
                    missing_reason = {"not_produced_cloud": "LST not produced due to cloud effects (QC)",
                                      "not_produced_other": "LST not produced for reasons other than cloud (QC)"
                                      }.get(flag, "fill value 0 in LST_%s_1km" % part)
                elif raw < 7500:
                    flag, missing_reason = "failed_range_check", None
                view_local = round(vt_raw * VIEW_TIME_SCALE, 1) if vt_raw != 255 else None
                view_utc = round((view_local - lon / 15.0) % 24.0, 2) if view_local is not None else None
                detail = {**qc, "mean_view_time_local_solar_h": view_local, "mean_view_time_utc_h": view_utc,
                          "clear_sky_raw": cs_raw, "clear_sky_bits_set": bin(cs_raw).count("1"),
                          "lst_error_ok_le_2k": qc["lst_error_max_k"] is not None and qc["lst_error_max_k"] <= 2.0}
                out.append(EnvRecord(
                    dataset="thermal", record_kind="satellite_retrieval", source=SOURCE,
                    product_id=meta["product_id"], variable=variable, value=value, unit="°C",
                    latitude=round(lat, 6), longitude=round(lon, 6),
                    observation_time_utc=iso_utc(start), observation_end_utc=iso_utc(end),
                    retrieval_time_utc=iso_utc(retrieved), spatial_resolution=SPATIAL_RES,
                    temporal_resolution=TEMPORAL_RES, aggregation="8_day_mean_of_daily",
                    quality_flag=flag if value is not None or flag.startswith("not_produced") else "missing",
                    quality_ok=value is not None and flag in ("good", "other_quality"),
                    quality_detail=detail, missing=value is None, missing_reason=missing_reason,
                    source_meta={"raw": raw, "scale_factor": LST_SCALE, "kelvin": kelvin, "modis_date": md,
                                 "tile": comp.get("tile"), "proc_date": comp.get("proc_date"),
                                 "platform": meta["platform"], "doi": meta["doi"], "pixel_index": idx,
                                 "grid_row_1km": grow, "grid_col_1km": gcol,
                                 "period_note": "nominal 8-day compositing period starting at the composite date",
                                 "request": lst["_url"]},
                ))
        return out
