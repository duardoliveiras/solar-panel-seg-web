import io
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

    def raster(self, *, crs=True, transform=True, driver="GTiff"):
        path = self.root / "fixture.tif"
        with gdal.GetDriverByName(driver).Create(str(path), 8, 6, 3, gdal.GDT_Byte) as raster:
            if crs:
                spatial_ref = osr.SpatialReference()
                spatial_ref.ImportFromEPSG(31981)
                raster.SetSpatialRef(spatial_ref)
            if transform:
                raster.SetGeoTransform((500000, 0.2, 0, 8000000, 0, -0.2))
            for band in range(1, 4):
                raster.GetRasterBand(band).Fill(band * 50)
        return path.read_bytes()

    def post(self, content, filename="raster.tif"):
        return self.client.post("/", data={"file": (io.BytesIO(content), filename)})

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
                self.assertEqual((raster.RasterXSize, raster.RasterYSize), (8, 6))
                self.assertEqual(raster.GetSpatialRef().GetAuthorityCode(None), "31981")
                self.assertEqual(raster.GetGeoTransform(), (500000, 0.2, 0, 8000000, 0, -0.2))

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
