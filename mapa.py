import json
import tempfile
from pathlib import Path

from osgeo import gdal, osr


gdal.UseExceptions()


def preparar_mapa(folder):
    """Cria uma prévia em Web Mercator e predições GeoJSON, sem alterar os originais."""
    folder = Path(folder)
    output = folder / "mapa"
    if output.is_dir():
        return output

    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        prepared = Path(temporary) / "mapa"
        prepared.mkdir()
        with gdal.OpenEx(str(folder / "input.tif"), gdal.OF_RASTER, allowed_drivers=["GTiff"]) as raster:
            if raster.GetSpatialRef() is None or raster.GetGeoTransform(can_return_null=True) is None:
                raise ValueError("Raster sem georreferenciamento.")
            if raster.RasterCount not in (1, 3, 4) or any(
                raster.GetRasterBand(i).DataType != gdal.GDT_Byte
                for i in range(1, raster.RasterCount + 1)
            ):
                raise ValueError("A prévia do mapa requer raster de 8 bits com 1, 3 ou 4 bandas.")
            with gdal.Warp(
                "", raster, format="VRT", dstSRS="EPSG:3857", dstAlpha=True, resampleAlg="bilinear",
            ) as warped:
                scale = min(1, 2048 / max(warped.RasterXSize, warped.RasterYSize))
                with gdal.Translate(
                    str(prepared / "raster.png"), warped, format="PNG",
                    width=max(1, round(warped.RasterXSize * scale)),
                    height=max(1, round(warped.RasterYSize * scale)),
                    resampleAlg="bilinear",
                ) as preview:
                    transform = preview.GetGeoTransform()
                    west, north = transform[0], transform[3]
                    east, south = gdal.ApplyGeoTransform(transform, preview.RasterXSize, preview.RasterYSize)

        mercator = osr.SpatialReference()
        mercator.ImportFromEPSG(3857)
        geographic = osr.SpatialReference()
        geographic.ImportFromEPSG(4326)
        geographic.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        conversion = osr.CoordinateTransformation(mercator, geographic)
        west, south, _ = conversion.TransformPoint(west, south)
        east, north, _ = conversion.TransformPoint(east, north)

        data_path = prepared / "dados.json"
        with gdal.VectorTranslate(
            str(data_path), str(folder / "predicoes.gpkg"), format="GeoJSON",
            layers=["predicoes"], dstSRS="EPSG:4326", layerCreationOptions=["RFC7946=YES"],
        ):
            pass
        predictions = json.loads(data_path.read_text())
        data_path.write_text(json.dumps({
            "bounds": [[south, west], [north, east]], "predictions": predictions,
        }, allow_nan=False))
        prepared.rename(output)
    return output
