import io
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from osgeo import gdal, osr
from werkzeug.datastructures import FileStorage

from app import app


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
            self.assertIn("validado e salvo".encode(), response.data)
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
        self.assertIn(b"4 tile(s)", response.data)
        self.assertIn("1 coluna(s) à direita e 2 linha(s) abaixo".encode(), response.data)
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
        self.assertIn("Não foi possível salvar".encode(), response.data)
        self.assert_no_uploads()


if __name__ == "__main__":
    unittest.main()
