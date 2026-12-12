import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from osgeo import gdal, ogr, osr

from mapa import preparar_mapa


class MapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.reference = osr.SpatialReference()
        self.reference.ImportFromEPSG(3857)
        self.reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        with ogr.GetDriverByName("GPKG").CreateDataSource(str(self.folder / "predicoes.gpkg")) as data:
            layer = data.CreateLayer("predicoes", self.reference, ogr.wkbMultiPolygon)
            for name, field_type in (("tile", ogr.OFTString), ("classe", ogr.OFTInteger), ("confianca", ogr.OFTReal)):
                layer.CreateField(ogr.FieldDefn(name, field_type))
            feature = ogr.Feature(layer.GetLayerDefn())
            feature.SetField("tile", "tile_y000000_x000000")
            feature.SetField("classe", 0)
            feature.SetField("confianca", 0.8)
            feature.SetGeometry(ogr.CreateGeometryFromWkt(
                "MULTIPOLYGON (((1000004 -2000004,1000008 -2000004,1000008 -2000008,1000004 -2000008,1000004 -2000004)))"
            ))
            layer.CreateFeature(feature)
            feature = layer = None

    def raster(self, *, width=12, height=8, bands=3, dtype=gdal.GDT_Byte):
        with gdal.GetDriverByName("GTiff").Create(str(self.folder / "input.tif"), width, height, bands, dtype) as raster:
            raster.SetSpatialRef(self.reference)
            raster.SetGeoTransform((1000000, 2, 0, -2000000, 0, -2))
            for index in range(1, bands + 1):
                raster.GetRasterBand(index).Fill(index * 50)

    def source_hashes(self):
        return [hashlib.sha256((self.folder / name).read_bytes()).hexdigest() for name in ("input.tif", "predicoes.gpkg")]

    def geographic(self, x, y):
        return [math.degrees(x / 6378137), math.degrees(2 * math.atan(math.exp(y / 6378137)) - math.pi / 2)]

    def test_preview_bounds_colors_geojson_and_originals(self):
        self.raster()
        original = self.source_hashes()
        output = preparar_mapa(self.folder)
        data = json.loads((output / "dados.json").read_text())
        southwest = self.geographic(1000000, -2000016)
        northeast = self.geographic(1000024, -2000000)
        for actual, expected in zip(data["bounds"], (southwest[::-1], northeast[::-1]), strict=True):
            for value, known in zip(actual, expected, strict=True):
                self.assertAlmostEqual(value, known, places=7)
        feature = data["predictions"]["features"][0]
        self.assertEqual(feature["properties"], {"tile": "tile_y000000_x000000", "classe": 0, "confianca": 0.8})
        expected = self.geographic(1000004, -2000004)
        geometry = feature["geometry"]
        rings = geometry["coordinates"][0] if geometry["type"] == "MultiPolygon" else geometry["coordinates"]
        coordinates = rings[0]
        self.assertTrue(any(all(abs(a - b) < 1e-7 for a, b in zip(point, expected)) for point in coordinates))
        with gdal.Open(str(output / "raster.png")) as preview:
            self.assertEqual((preview.RasterXSize, preview.RasterYSize, preview.RasterCount), (12, 8, 4))
            self.assertEqual(preview.GetSpatialRef().GetAuthorityCode(None), "3857")
            self.assertEqual(preview.ReadRaster(3, 3, 1, 1), bytes([50, 100, 150, 255]))
        self.assertEqual(self.source_hashes(), original)
        with patch("mapa.gdal.Warp", side_effect=AssertionError("preview should be cached")):
            self.assertEqual(preparar_mapa(self.folder), output)

    def test_projected_raster_and_vectors_align_after_reprojection(self):
        self.reference.ImportFromEPSG(31981)
        self.raster()
        with gdal.Open(str(self.folder / "input.tif"), gdal.GA_Update) as raster:
            raster.SetGeoTransform((500000, 0.2, 0, 8000000, 0, -0.2))
        with ogr.Open(str(self.folder / "predicoes.gpkg"), 1) as data:
            layer = data.GetLayerByName("predicoes")
            feature = layer.GetNextFeature()
            feature.SetGeometry(ogr.CreateGeometryFromWkt(
                "MULTIPOLYGON (((500000.4 7999999.6,500000.8 7999999.6,500000.8 7999999.2,500000.4 7999999.2,500000.4 7999999.6)))"
            ))
            # O fixture vetorial original usa Web Mercator; transforme os pontos UTM para ele.
            source = self.reference.Clone()
            source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            target = layer.GetSpatialRef().Clone()
            target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            feature.GetGeometryRef().Transform(osr.CoordinateTransformation(source, target))
            layer.SetFeature(feature)
            feature = layer = None
        output = preparar_mapa(self.folder)
        data = json.loads((output / "dados.json").read_text())
        south, west = data["bounds"][0]
        north, east = data["bounds"][1]
        self.assertTrue(-19 < south < north < -17)
        self.assertTrue(-57.1 < west < east < -56.9)
        geometry = data["predictions"]["features"][0]["geometry"]
        rings = geometry["coordinates"][0] if geometry["type"] == "MultiPolygon" else geometry["coordinates"]
        for lon, lat in rings[0]:
            self.assertTrue(west <= lon <= east)
            self.assertTrue(south <= lat <= north)

    def test_preview_limit(self):
        self.raster(width=4096, height=1024)
        output = preparar_mapa(self.folder)
        with gdal.Open(str(output / "raster.png")) as preview:
            self.assertEqual((preview.RasterXSize, preview.RasterYSize), (2048, 512))

    def test_grayscale_and_rgba_preserve_channels(self):
        for bands, expected in [(1, bytes([50, 255])), (4, bytes([50, 100, 150, 200]))]:
            with self.subTest(bands=bands):
                self.raster(bands=bands)
                output = preparar_mapa(self.folder)
                with gdal.Open(str(output / "raster.png")) as preview:
                    self.assertEqual(preview.ReadRaster(3, 3, 1, 1), expected)
                output.rename(self.folder / f"preview-{bands}")

    def test_unsupported_pixel_type_does_not_publish_preview(self):
        self.raster(dtype=gdal.GDT_UInt16)
        with self.assertRaisesRegex(ValueError, "8 bits"):
            preparar_mapa(self.folder)
        self.assertEqual({path.name for path in self.folder.iterdir()}, {"input.tif", "predicoes.gpkg"})

    def test_failure_removes_temporary_preview_and_preserves_originals(self):
        self.raster()
        original = self.source_hashes()
        with patch("mapa.gdal.VectorTranslate", side_effect=RuntimeError("conversion failed")):
            with self.assertRaisesRegex(RuntimeError, "conversion failed"):
                preparar_mapa(self.folder)
        self.assertEqual({path.name for path in self.folder.iterdir()}, {"input.tif", "predicoes.gpkg"})
        self.assertEqual(self.source_hashes(), original)


if __name__ == "__main__":
    unittest.main()
