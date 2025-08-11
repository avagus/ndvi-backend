
import os, uuid, datetime as dt
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pystac_client import Client
import planetary_computer as pc
import numpy as np

from app.config import settings
from app.utils import (
    polygon_bbox_wgs84, read_cog_window, mask_to_aoi,
    ndvi_from_bands, colorize_ndvi_delta, save_png_rgba
)

app = FastAPI(title="NDVI Change Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=settings.OUTPUT_DIR), name="static")

class AOIRequest(BaseModel):
    aoi_geojson: Dict[str, Any] = Field(..., description="GeoJSON Polygon or MultiPolygon in EPSG:4326")
    before_date: str = Field(..., description="YYYY-MM-DD")
    after_date: str = Field(..., description="YYYY-MM-DD")
    cloud_mask: bool = True

class ChangeResponse(BaseModel):
    overlay_url: str
    bounds: List[List[float]]
    summary: Dict[str, float]

def search_s2_least_cloudy(stac: Client, aoi_geojson: Dict[str, Any], date: str):
    from datetime import datetime, timedelta
    center = datetime.fromisoformat(date)
    start = (center - timedelta(days=settings.SEARCH_WINDOW_DAYS)).date().isoformat()
    end = (center + timedelta(days=settings.SEARCH_WINDOW_DAYS)).date().isoformat()

    search = stac.search(
        collections=["sentinel-2-l2a"],
        intersects=aoi_geojson,
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": 40}},
        limit=50,
    )
    items = list(search.get_items())
    if not items:
        raise HTTPException(status_code=404, detail=f"No Sentinel-2 L2A items found near {date}")
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 1000))
    return items[0]

def load_band_array(item, band_key: str, bbox_wgs84, aoi_geojson):
    signed = pc.sign(item)
    asset = signed.assets[band_key]
    url = asset.href
    arr, transform, crs = read_cog_window(url, bbox_wgs84, dst_epsg=4326)
    arr_masked = mask_to_aoi(arr, transform, aoi_geojson, 4326, crs)
    return arr_masked, transform, crs

@app.post("/ndvi-change", response_model=ChangeResponse)
def ndvi_change(req: AOIRequest):
    try:
        _ = dt.date.fromisoformat(req.before_date)
        _ = dt.date.fromisoformat(req.after_date)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid date format; use YYYY-MM-DD")

    stac = Client.open(settings.MPC_STAC_URL)

    before_item = search_s2_least_cloudy(stac, req.aoi_geojson, req.before_date)
    after_item = search_s2_least_cloudy(stac, req.aoi_geojson, req.after_date)

    bbox = polygon_bbox_wgs84(req.aoi_geojson)

    red_before, _, _ = load_band_array(before_item, "B04", bbox, req.aoi_geojson)
    nir_before, _, _ = load_band_array(before_item, "B08", bbox, req.aoi_geojson)
    red_after,  _, _ = load_band_array(after_item,  "B04", bbox, req.aoi_geojson)
    nir_after,  _, _ = load_band_array(after_item,  "B08", bbox, req.aoi_geojson)

    h = min(red_before.shape[0], nir_before.shape[0], red_after.shape[0], nir_after.shape[0])
    w = min(red_before.shape[1], nir_before.shape[1], red_after.shape[1], nir_after.shape[1])
    red_before = red_before[:h, :w]; nir_before = nir_before[:h, :w]
    red_after  = red_after[:h, :w];  nir_after  = nir_after[:h, :w]

    ndvi_b = ndvi_from_bands(nir_before, red_before)
    ndvi_a = ndvi_from_bands(nir_after,  red_after)
    delta = ndvi_a - ndvi_b

    valid = ~np.isnan(delta)
    mean_delta = float(np.nanmean(delta)) if np.any(valid) else 0.0
    loss_area = float(np.nanmean(delta < -0.2)) * 100.0 if np.any(valid) else 0.0
    gain_area = float(np.nanmean(delta > 0.2)) * 100.0  if np.any(valid) else 0.0

    rgba = colorize_ndvi_delta(delta)
    out_name = f"ndvi_change_{uuid.uuid4().hex[:8]}.png"
    out_path = os.path.join(settings.OUTPUT_DIR, out_name)
    save_png_rgba(rgba, out_path)

    south, west, north, east = bbox[1], bbox[0], bbox[3], bbox[2]
    bounds = [[south, west], [north, east]]

    return ChangeResponse(
        overlay_url=f"/static/{out_name}",
        bounds=bounds,
        summary={
            "mean_delta": round(mean_delta, 4),
            "pct_gain_pixels": round(gain_area, 2),
            "pct_loss_pixels": round(loss_area, 2),
        }
    )

@app.get("/health")
def health():
    return {"status": "ok"}
