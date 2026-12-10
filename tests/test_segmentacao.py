import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from osgeo import gdal, ogr, osr

from segmentacao import exportar_geopackage


def tensor(values):
    data = Mock()
    array = np.asarray(values)
    data.cpu.return_value.numpy.return_value = array
    data.cpu.return_value.tolist.return_value = array.tolist()
    return data


def prediction(masks=None, classes=(), confidences=()):
    return SimpleNamespace(
        masks=None if masks is None else SimpleNamespace(data=tensor(masks)),
        boxes=SimpleNamespace(cls=tensor(classes), conf=tensor(confidences)),
    )


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tiles = self.root / "tiles"
        self.tiles.mkdir()
        self.output = self.root / "exports" / "predicoes.gpkg"
        self.model = Mock(task="segment")
        self.model.predict.return_value = [prediction()]

    def tile(self, name="tile_y000000_x000000.tif", *, crs=31981, transform=(100, 2, 0, 200, 0, -3)):
        path = self.tiles / name
        with gdal.GetDriverByName("GTiff").Create(str(path), 8, 8, 3, gdal.GDT_Byte) as raster:
            if crs is not None:
                reference = osr.SpatialReference()
                reference.ImportFromEPSG(crs)
                raster.SetSpatialRef(reference)
            if transform is not None:
                raster.SetGeoTransform(transform)
        return path

    def export(self, **kwargs):
        return exportar_geopackage(self.model, self.tiles, self.output, **kwargs)

    def assert_no_output(self):
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.parent.exists() and any(self.output.parent.iterdir()))

    def test_spatial_coordinates_holes_parts_fields_and_tile_offsets(self):
        first = self.tile()
        second = self.tile("tile_y000000_x000512.tif", transform=(1124, 2, 0, 200, 0, -3))
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[1:5, 1:5] = 1
        mask[2:4, 2:4] = 0
        mask[6:8, 6:8] = 1
        self.model.predict.side_effect = [
            [prediction([mask], [0], [0.8])],
            [prediction([mask], [1], [0.9])],
        ]
        self.assertEqual(self.export(), self.output)
        with ogr.Open(str(self.output)) as data:
            self.assertEqual(data.GetLayerCount(), 1)
            layer = data.GetLayerByName("predicoes")
            self.assertEqual(layer.GetFeatureCount(), 2)
            self.assertEqual(layer.GetSpatialRef().GetAuthorityCode(None), "31981")
            self.assertEqual(layer.GetGeomType(), ogr.wkbMultiPolygon)
            for feature, tile, offset, class_id, confidence in zip(
                layer, (first, second), (0, 1024), (0, 1), (0.8, 0.9), strict=True,
            ):
                self.assertEqual(feature.GetField("tile"), tile.stem)
                self.assertEqual(feature.GetField("classe"), class_id)
                self.assertAlmostEqual(feature.GetField("confianca"), confidence)
                geometry = feature.GetGeometryRef()
                self.assertTrue(geometry.IsValid())
                self.assertEqual(geometry.GetGeometryCount(), 2)
                self.assertEqual(geometry.GetArea(), 96)
                self.assertEqual(geometry.GetEnvelope(), (102 + offset, 116 + offset, 176, 197))
                self.assertEqual(sorted(part.GetGeometryCount() for part in geometry), [1, 2])
                self.assertTrue(geometry.Contains(ogr.CreateGeometryFromWkt(f"POINT ({103 + offset} 195.5)")))
                self.assertFalse(geometry.Contains(ogr.CreateGeometryFromWkt(f"POINT ({105 + offset} 192.5)")))
        for call, path in zip(self.model.predict.call_args_list, (first, second), strict=True):
            self.assertEqual(call.args, (str(path),))
            self.assertEqual(call.kwargs, dict(conf=0.25, imgsz=512, retina_masks=True, device="cpu", verbose=False))
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_no_detections_produce_valid_empty_layer(self):
        self.tile()
        self.export()
        with ogr.Open(str(self.output)) as data:
            layer = data.GetLayerByName("predicoes")
            self.assertEqual(layer.GetFeatureCount(), 0)
            self.assertEqual(layer.GetSpatialRef().GetAuthorityCode(None), "31981")
            definition = layer.GetLayerDefn()
            self.assertEqual(
                [definition.GetFieldDefn(i).GetName() for i in range(definition.GetFieldCount())],
                ["tile", "classe", "confianca"],
            )

    def test_zero_mask_is_empty_result(self):
        self.tile()
        self.model.predict.return_value = [prediction([np.zeros((8, 8))], [0], [0.5])]
        self.export()
        with ogr.Open(str(self.output)) as data:
            self.assertEqual(data.GetLayerByName("predicoes").GetFeatureCount(), 0)

    def test_missing_tiles_and_invalid_confidence(self):
        with self.assertRaises(ValueError):
            self.export()
        self.tile()
        for conf in [-0.1, 1.1, float("nan")]:
            with self.subTest(conf=conf), self.assertRaises(ValueError):
                self.export(conf=conf)
        self.model.predict.assert_not_called()
        self.assert_no_output()

    def test_missing_crs_or_transform(self):
        for kwargs in [{"crs": None}, {"transform": None}]:
            with self.subTest(kwargs=kwargs):
                self.tile(**kwargs)
                with self.assertRaises(ValueError):
                    self.export()
                self.assert_no_output()
        self.model.predict.assert_not_called()

    def test_mismatched_crs(self):
        self.tile()
        self.tile("second.tif", crs=4326)
        with self.assertRaisesRegex(ValueError, "CRS diferente"):
            self.export()
        self.assert_no_output()

    def test_existing_output_is_untouched(self):
        self.tile()
        self.output.parent.mkdir()
        self.output.write_bytes(b"existing result")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(self.output.read_bytes(), b"existing result")
        self.model.predict.assert_not_called()

    def test_failure_after_first_tile_leaves_no_output(self):
        self.tile()
        self.tile("tile_y000000_x000512.tif", transform=(1124, 2, 0, 200, 0, -3))
        self.model.predict.side_effect = [
            [prediction([np.ones((8, 8))], [0], [0.9])],
            RuntimeError("inference failed"),
        ]
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.export()
        self.assertEqual(self.model.predict.call_count, 2)
        self.assert_no_output()

    def test_incompatible_model_and_invalid_results(self):
        self.tile()
        self.model.task = "detect"
        with self.assertRaisesRegex(ValueError, "segmentação"):
            self.export()
        self.model.task = "segment"
        cases = [
            [],
            [prediction(classes=[0])],
            [prediction([np.ones((4, 4))], [0], [0.5])],
            [prediction([np.full((8, 8), np.nan)], [0], [0.5])],
            [prediction([np.ones((8, 8))], [], [])],
            [prediction([np.ones((8, 8))], [0.5], [0.5])],
            [prediction([np.ones((8, 8))], [0], [float("nan")])],
        ]
        for index, result in enumerate(cases):
            with self.subTest(index=index):
                self.model.predict.return_value = result
                with self.assertRaises(ValueError):
                    self.export()
                self.assert_no_output()


if __name__ == "__main__":
    unittest.main()
