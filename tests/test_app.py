import io
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

from osgeo import gdal, ogr, osr
from werkzeug.datastructures import FileStorage

from app import app, carregar_modelo, tile_raster


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.uploads = self.root / "uploads"
        config = patch.dict(app.config, TESTING=True, UPLOAD_ROOT=self.uploads)
        config.start()
        self.addCleanup(config.stop)
        self.client = app.test_client()
        carregar_modelo.cache_clear()
        self.addCleanup(carregar_modelo.cache_clear)
        self.model = Mock(task="segment")
        self.model.predict.return_value = [SimpleNamespace(masks=None, boxes=None)]
        model_patch = patch("app.carregar_modelo", return_value=self.model)
        model_patch.start()
        self.addCleanup(model_patch.stop)

    def raster(
        self, *, crs=True, transform=True, driver="GTiff", width=512, height=512,
        geotransform=(500000, 0.2, 0, 8000000, 0, -0.2),
        dtype=gdal.GDT_Byte, values=(50, 100, 150),
    ):
        path = self.root / "fixture.tif"
        with gdal.GetDriverByName(driver).Create(str(path), width, height, len(values), dtype) as raster:
            if crs:
                spatial_ref = osr.SpatialReference()
                spatial_ref.ImportFromEPSG(31981)
                raster.SetSpatialRef(spatial_ref)
            if transform:
                raster.SetGeoTransform(geotransform)
            for band, value in enumerate(values, 1):
                raster.GetRasterBand(band).Fill(value)
        return path.read_bytes()

    def post(self, content, filename="raster.tif"):
        response = self.client.post("/", data={"file": (io.BytesIO(content), filename)})
        self.addCleanup(response.close)
        self.addCleanup(response.request.input_stream.close)
        return response

    def assert_no_uploads(self):
        self.assertFalse(self.uploads.exists() and any(self.uploads.iterdir()))

    def upload_for_export(self, **kwargs):
        execution_id = uuid4()
        folder = self.uploads / execution_id.hex
        folder.mkdir(parents=True)
        path = folder / "input.tif"
        path.write_bytes(self.raster(**kwargs))
        with gdal.Open(str(path)) as raster:
            tile_raster(raster, folder / "tiles")
        return execution_id

    def test_page_and_local_css(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b'type="file"', page.data)
        with self.client.get("/static/vendor/bootstrap.min.css") as css:
            self.assertEqual(css.status_code, 200)
        self.assert_no_uploads()

    def test_valid_rasters_are_isolated_and_keep_georeferencing(self):
        content = self.raster()
        for _ in range(2):
            response = self.post(content, "../../outside.TIFF")
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"baixar geopackage", response.data)
        files = list(self.uploads.glob("*/input.tif"))
        self.assertEqual(len(files), 2)
        self.assertFalse((self.root / "outside.TIFF").exists())
        for path in files:
            self.assertEqual(path.read_bytes(), content)
            with gdal.Open(str(path)) as raster:
                self.assertEqual((raster.RasterXSize, raster.RasterYSize), (512, 512))
                self.assertEqual(raster.GetSpatialRef().GetAuthorityCode(None), "31981")
                self.assertEqual(raster.GetGeoTransform(), (500000, 0.2, 0, 8000000, 0, -0.2))
        self.assertEqual(len(list(self.uploads.glob("*/tiles/*.tif"))), 2)

    def test_missing_empty_wrong_extension_and_fake_tiff(self):
        self.assertEqual(self.client.post("/").status_code, 400)
        for content, filename in [(b"", "empty.tif"), (b"text", "image.txt"), (b"text", "fake.tif")]:
            with self.subTest(filename=filename):
                response = self.post(content, filename)
                self.assertEqual(response.status_code, 400)
                self.assert_no_uploads()

    def test_missing_crs_or_transform(self):
        for crs, transform in [(False, True), (True, False)]:
            with self.subTest(crs=crs, transform=transform):
                response = self.post(self.raster(crs=crs, transform=transform))
                self.assertEqual(response.status_code, 400)
                self.assertIn(b"CRS e transforma", response.data)
                self.assert_no_uploads()

    def test_tile_pixels_coverage_and_spatial_location(self):
        self.raster(width=1025, height=1026)
        source = self.root / "fixture.tif"
        windows = [(0, 0, 11), (512, 0, 22), (0, 512, 33), (512, 512, 44)]
        with gdal.Open(str(source), gdal.GA_Update) as raster:
            for x, y, value in windows:
                raster.GetRasterBand(1).WriteRaster(x, y, 512, 512, bytes([value]) * 512 * 512)

        response = self.post(source.read_bytes())
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"baixar geopackage", response.data)
        self.assertIn(b"visualizar no mapa", response.data)
        files = list(self.uploads.glob("*/tiles/*.tif"))
        self.assertEqual(len(files), 4)
        for x, y, value in windows:
            path = files[0].parent / f"tile_y{y:06d}_x{x:06d}.tif"
            with gdal.Open(str(path)) as tile:
                self.assertEqual((tile.RasterXSize, tile.RasterYSize, tile.RasterCount), (512, 512, 3))
                self.assertEqual(tile.GetSpatialRef().GetAuthorityCode(None), "31981")
                self.assertEqual(tile.GetGeoTransform(), (500000 + x * 0.2, 0.2, 0, 8000000 - y * 0.2, 0, -0.2))
                self.assertEqual(tile.GetMetadata("IMAGE_STRUCTURE")["COMPRESSION"], "DEFLATE")
                for band, expected in enumerate((value, 100, 150), 1):
                    self.assertEqual(tile.GetRasterBand(band).DataType, gdal.GDT_Byte)
                    self.assertEqual(tile.GetRasterBand(band).ReadRaster(), bytes([expected]) * 512 * 512)

    def test_bands_and_pixel_types_are_preserved(self):
        for dtype, value, packing in [(gdal.GDT_UInt16, 1234, "=H"), (gdal.GDT_Float32, 0.25, "=f")]:
            with self.subTest(dtype=dtype):
                response = self.post(self.raster(dtype=dtype, values=(value,)))
                self.assertEqual(response.status_code, 200)
                tile_path = next(self.uploads.glob("*/tiles/*.tif"))
                with gdal.Open(str(tile_path)) as tile:
                    self.assertEqual(tile.RasterCount, 1)
                    self.assertEqual(tile.GetRasterBand(1).DataType, dtype)
                    self.assertEqual(tile.GetRasterBand(1).ReadRaster(0, 0, 1, 1), struct.pack(packing, value))
                shutil.rmtree(tile_path.parent.parent)

    def test_invalid_orientation_and_small_images(self):
        transforms = [
            (500000, 0.2, 0.01, 8000000, 0, -0.2),
            (500000, 0.2, 0, 8000000, 0.01, -0.2),
            (500000, -0.2, 0, 8000000, 0, -0.2),
            (500000, 0.2, 0, 8000000, 0, 0.2),
        ]
        for transform in transforms:
            with self.subTest(transform=transform):
                response = self.post(self.raster(geotransform=transform))
                self.assertEqual(response.status_code, 400)
                self.assertIn("orientada ao norte e sem rotação".encode(), response.data)
                self.assert_no_uploads()
        for width, height in [(511, 512), (512, 511)]:
            with self.subTest(width=width, height=height):
                response = self.post(self.raster(width=width, height=height))
                self.assertEqual(response.status_code, 400)
                self.assertIn("pelo menos 512 × 512".encode(), response.data)
                self.assert_no_uploads()

    def test_tiling_failure_removes_partial_tiles(self):
        translate = gdal.Translate
        calls = 0

        def fail_second_tile(destination, source, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                Path(destination).write_bytes(b"partial")
                raise RuntimeError("tile write failed")
            return translate(destination, source, **kwargs)

        with patch("app.gdal.Translate", side_effect=fail_second_tile), self.assertLogs(app.logger, level="ERROR"):
            response = self.post(self.raster(width=1024))
        self.assertEqual(calls, 2)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Não foi possível ler ou recortar".encode(), response.data)
        self.assert_no_uploads()

    def test_non_tiff_driver_is_rejected(self):
        response = self.post(self.raster(driver="HFA"))
        self.assertEqual(response.status_code, 400)
        self.assert_no_uploads()

    def test_exact_file_limit_and_one_byte_over(self):
        content = self.raster()
        with patch.dict(app.config, MAX_UPLOAD_BYTES=len(content)):
            self.assertEqual(self.post(content).status_code, 200)
            response = self.post(content + b"x")
            self.assertEqual(response.status_code, 413)
            self.assertIn(b"100 MB", response.data)
        self.assertEqual(len(list(self.uploads.glob("*/input.tif"))), 1)

    def test_request_limit(self):
        with patch.dict(app.config, MAX_CONTENT_LENGTH=100):
            self.assertEqual(self.post(b"x" * 101).status_code, 413)
        self.assert_no_uploads()

    def test_partial_write_is_removed(self):
        def fail_save(upload, destination):
            Path(destination).write_bytes(b"partial")
            raise OSError("disk full")

        with patch.object(FileStorage, "save", fail_save), self.assertLogs(app.logger, level="ERROR"):
            response = self.post(b"placeholder")
        self.assertEqual(response.status_code, 500)
        self.assertIn("Não foi possível enviar".encode(), response.data)
        self.assert_no_uploads()

    def test_export_button_download_and_repeated_click(self):
        page = self.client.get("/").data
        self.assertNotIn(b"resultados", page)
        self.assertIn("realizar predição".encode(), page)
        response = self.post(self.raster())
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"baixar geopackage", response.data)
        self.assertLess(response.data.index(b"upload do raster"), response.data.index(b"resultados"))
        self.assertNotIn(b"Enviar GeoTIFF", response.data)
        self.assertNotIn(b"sem limpeza", response.data)
        execution_id = next(self.uploads.iterdir()).name
        execution_id = UUID(execution_id)
        for _ in range(2):
            response = self.client.post(f"/exportar/{execution_id}")
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"baixar geopackage", response.data)
            self.assertIn(b'action="/"', response.data)
        self.model.predict.assert_called_once()
        with self.client.get(f"/download/{execution_id}") as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "application/geopackage+sqlite3")
            self.assertIn(f"attachment; filename=predicoes-{execution_id.hex}.gpkg", response.headers["Content-Disposition"])
            downloaded = self.root / "downloaded.gpkg"
            downloaded.write_bytes(response.data)
        with ogr.Open(str(downloaded)) as data:
            self.assertEqual(data.GetLayerByName("predicoes").GetFeatureCount(), 0)

    def test_export_isolates_executions(self):
        first = self.upload_for_export()
        second = self.upload_for_export()
        model = Mock(task="segment")
        model.predict.return_value = [SimpleNamespace(masks=None, boxes=None)]
        with patch("app.carregar_modelo", return_value=model):
            self.assertEqual(self.client.post(f"/exportar/{first}").status_code, 200)
            self.assertEqual(self.client.get(f"/download/{second}").status_code, 404)
            self.assertFalse((self.uploads / second.hex / "predicoes.gpkg").exists())
            self.assertEqual(self.client.post(f"/exportar/{second}").status_code, 200)
        self.assertEqual(
            [Path(call.args[0]).parent for call in model.predict.call_args_list],
            [self.uploads / first.hex / "tiles", self.uploads / second.hex / "tiles"],
        )

    def test_missing_checkpoint_preserves_tiles_and_retry_button(self):
        execution_id = self.upload_for_export()
        with patch.object(app, "root_path", str(self.root)), patch("app.carregar_modelo", carregar_modelo), self.assertLogs(app.logger, level="ERROR"):
            response = self.client.post(f"/exportar/{execution_id}")
        self.assertEqual(response.status_code, 503)
        self.assertIn("Modelo indisponível".encode(), response.data)
        self.assertIn(b"tentar novamente", response.data)
        self.assertIn(b'action="/"', response.data)
        self.assertTrue((self.uploads / execution_id.hex / "input.tif").is_file())
        self.assertEqual(len(list((self.uploads / execution_id.hex / "tiles").glob("*.tif"))), 1)
        self.assertEqual(self.client.get(f"/download/{execution_id}").status_code, 404)

    def test_missing_dependency_and_incompatible_weights(self):
        execution_id = self.upload_for_export()
        for failure, status, message in [
            (ModuleNotFoundError("ultralytics"), 503, "Modelo indisponível"),
            (ValueError("models/best.pt deve ser um modelo de segmentação."), 500, "Não foi possível realizar a predição"),
        ]:
            with self.subTest(failure=failure):
                with patch("app.carregar_modelo", side_effect=failure), self.assertLogs(app.logger, level="ERROR"):
                    response = self.client.post(f"/exportar/{execution_id}")
                self.assertEqual(response.status_code, status)
                self.assertIn(message.encode(), response.data)
                self.assertIn(b"tentar novamente", response.data)
                self.assertNotIn(b"baixar geopackage", response.data)
                self.assertEqual(self.client.get(f"/download/{execution_id}").status_code, 404)

    def test_inference_failure_preserves_tiles_and_allows_retry(self):
        model = Mock(task="segment")
        empty = SimpleNamespace(masks=None, boxes=None)
        model.predict.side_effect = [[empty], RuntimeError("inference failed")]
        with patch("app.carregar_modelo", return_value=model):
            with self.assertLogs(app.logger, level="ERROR"):
                response = self.post(self.raster(width=1024))
            folder = next(self.uploads.iterdir())
            execution_id = UUID(folder.name)
            self.assertEqual(response.status_code, 500)
            self.assertIn(b"tentar novamente", response.data)
            self.assertEqual({path.name for path in folder.iterdir()}, {"input.tif", "tiles"})
            self.assertEqual(len(list((folder / "tiles").glob("*.tif"))), 2)
            self.assertEqual(self.client.get(f"/download/{execution_id}").status_code, 404)
            model.predict.side_effect = None
            model.predict.return_value = [empty]
            self.assertEqual(self.client.post(f"/exportar/{execution_id}").status_code, 200)
        self.assertTrue((folder / "predicoes.gpkg").is_file())

    def test_invalid_execution_paths_and_incomplete_results_are_not_downloadable(self):
        with patch("app.carregar_modelo") as load:
            for execution_id in [str(uuid4()), "invalid", "..%2F..%2Fmodels", "best.pt"]:
                with self.subTest(execution_id=execution_id):
                    self.assertEqual(self.client.post(f"/exportar/{execution_id}").status_code, 404)
                    self.assertEqual(self.client.get(f"/download/{execution_id}").status_code, 404)
            load.assert_not_called()
        execution_id = self.upload_for_export()
        temporary = self.uploads / execution_id.hex / "temporary"
        temporary.mkdir()
        (temporary / "segmentacoes.gpkg").write_bytes(b"incomplete")
        self.assertEqual(self.client.get(f"/download/{execution_id}").status_code, 404)
        self.assertEqual(self.client.get(f"/exportar/{execution_id}").status_code, 405)

    def test_model_loading_is_cached_and_incompatible_model_is_not_cached(self):
        path = self.root / "models" / "best.pt"
        path.parent.mkdir()
        path.write_bytes(b"test checkpoint")
        model = Mock(task="segment")
        constructor = Mock(side_effect=[Mock(task="detect"), model])
        with patch.object(app, "root_path", str(self.root)), patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=constructor)}):
            with self.assertRaisesRegex(ValueError, "segmentação"):
                carregar_modelo()
            self.assertIs(carregar_modelo(), model)
            self.assertIs(carregar_modelo(), model)
        self.assertEqual(constructor.call_count, 2)
        constructor.assert_called_with(str(path))

    def test_map_page_and_assets_with_empty_predictions(self):
        self.assertNotIn(b"visualizar no mapa", self.client.get("/").data)
        self.assertEqual(self.post(self.raster()).status_code, 200)
        execution_id = UUID(next(self.uploads.iterdir()).name)
        response = self.client.get(f"/mapa/{execution_id}")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"leaflet/leaflet.js", response.data)
        self.assertIn(b'L.geoJSON', response.data)
        with self.client.get(f"/mapa/{execution_id}/raster.png") as image:
            self.assertEqual(image.status_code, 200)
            self.assertEqual(image.mimetype, "image/png")
            self.assertTrue(image.data.startswith(b"\x89PNG"))
        with self.client.get(f"/mapa/{execution_id}/dados.json") as data:
            self.assertEqual(data.status_code, 200)
            self.assertEqual(data.json["predictions"]["features"], [])
            self.assertEqual(len(data.json["bounds"]), 2)
        for asset in ["leaflet.css", "leaflet.js", "images/layers.png", "images/layers-2x.png"]:
            with self.client.get(f"/static/vendor/leaflet/{asset}") as response:
                self.assertEqual(response.status_code, 200)

    def test_map_requires_complete_result_and_isolates_assets(self):
        self.assertEqual(self.post(self.raster()).status_code, 200)
        completed = UUID(next(self.uploads.iterdir()).name)
        incomplete = self.upload_for_export()
        self.assertEqual(self.client.get(f"/mapa/{completed}").status_code, 200)
        for execution_id in [incomplete, uuid4(), "invalid", "..%2F..%2Fmodels"]:
            with self.subTest(execution_id=execution_id):
                for suffix in ["", "/raster.png", "/dados.json"]:
                    self.assertEqual(self.client.get(f"/mapa/{execution_id}{suffix}").status_code, 404)
        self.assertFalse((self.uploads / incomplete.hex / "mapa").exists())
        for suffix in ["/input.tif", "/predicoes.gpkg", "/..%2Finput.tif"]:
            self.assertEqual(self.client.get(f"/mapa/{completed}{suffix}").status_code, 404)

    def test_map_failure_keeps_download_available(self):
        self.assertEqual(self.post(self.raster()).status_code, 200)
        execution_id = UUID(next(self.uploads.iterdir()).name)
        with patch("app.preparar_mapa", side_effect=RuntimeError("preview failed")), self.assertLogs(app.logger, level="ERROR"):
            response = self.client.get(f"/mapa/{execution_id}")
        self.assertEqual(response.status_code, 500)
        self.assertIn("Não foi possível abrir o mapa".encode(), response.data)
        with self.client.get(f"/download/{execution_id}") as download:
            self.assertEqual(download.status_code, 200)


if __name__ == "__main__":
    unittest.main()
