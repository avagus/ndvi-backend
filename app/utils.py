import os
from typing import Tuple, Dict, Any
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import geometry_mask
from shapely.geometry import shape, mapping
from shapely.ops import transform as shp_transform
from pyproj import Transformer
from PIL import Image

def polygon_bbox_wgs84(geojson_polygon: Dict[str, Any]) -> Tuple[float, float, float, float]:
    g = shape(geojson_polygon)
    minx, miny, maxx, maxy = g.bounds
    return (minx, miny, maxx, maxy)

def read_cog_window(url: str, bbox_wgs84: Tuple[float, float, float, float], dst_epsg: int):
    with rasterio.Env():
        with rasterio.open(url) as src:
            if src.crs is None:
                raise RuntimeError("Source COG has no CRS")
            transformer = Transformer.from_crs(4326, src.crs, always_xy=True)
            minx, miny = transformer.transform(bbox_wgs84[0], bbox_wgs84[1])
            maxx, maxy = transformer.transform(bbox_wgs84[2], bbox_wgs84[3])
            minx = max(minx, src.bounds.left)
            maxx = min(maxx, src.bounds.right)
            miny = max(miny, src.bounds.bottom)
            maxy = min(maxy, src.bounds.top)
            if minx >= maxx or miny >= maxy:
                raise RuntimeError("AOI outside raster bounds for this COG")
            win = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
            arr = src.read(1, window=win, out_dtype="float32")
            t = src.window_transform(win)
            return arr, t, src.crs

def mask_to_aoi(arr: np.ndarray, transform, aoi_geom: Dict[str, Any], aoi_crs_epsg: int, src_crs) -> np.ndarray:
    if src_crs is None:
        return arr
    transformer = Transformer.from_crs(aoi_crs_epsg, src_crs, always_xy=True)
    g = shape(aoi_geom)
    g_src = shp_transform(lambda x, y, z=None: transformer.transform(x, y), g)
    mask = geometry_mask([mapping(g_src)], transform=transform, invert=True, out_shape=arr.shape)
    out = np.where(mask, arr, np.nan)
    return out

def ndvi_from_bands(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    eps = 1e-6
    ndvi = (nir - red) / (nir + red + eps)
    ndvi = np.clip(ndvi, -1.0, 1.0)
    return ndvi

def colorize_ndvi_delta(delta: np.ndarray) -> np.ndarray:
    # Red = vegetation loss, Green = gain, Alpha ~ magnitude
    out = np.zeros((delta.shape[0], delta.shape[1], 4), dtype=np.uint8)
    d = np.clip(delta, -1, 1)
    alpha = (np.abs(d) * 255).astype(np.uint8)
    red = np.where(d < 0, (np.minimum(1.0, -d / 0.3) * 255).astype(np.uint8), 0)
    green = np.where(d > 0, (np.minimum(1.0, d / 0.3) * 255).astype(np.uint8), 0)
    out[..., 0] = red
    out[..., 1] = green
    out[..., 2] = 0
    out[..., 3] = np.minimum(alpha, 200)
    return out

def save_png_rgba(rgba: np.ndarray, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG")
