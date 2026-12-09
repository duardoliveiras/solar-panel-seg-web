import shutil
from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request
from osgeo import gdal
from werkzeug.exceptions import RequestEntityTooLarge


gdal.UseExceptions()
TILE_SIZE = 512
app = Flask(__name__)
app.config.update(
    MAX_UPLOAD_BYTES=100_000_000,
    # O corpo multipart também contém cabeçalhos e delimitadores.
    MAX_CONTENT_LENGTH=100_000_000 + 64 * 1024,
    UPLOAD_ROOT=Path(app.instance_path) / "uploads",
)


def tile_raster(raster, output):
    transform = raster.GetGeoTransform()
    if transform[2] or transform[4] or transform[1] <= 0 or transform[5] >= 0:
        raise ValueError("A imagem deve estar orientada ao norte e sem rotação.")
    if raster.RasterXSize < TILE_SIZE or raster.RasterYSize < TILE_SIZE:
        raise ValueError("A imagem deve ter pelo menos 512 × 512 pixels.")

    output.mkdir()
    count = 0
    for y in range(0, raster.RasterYSize - TILE_SIZE + 1, TILE_SIZE):
        for x in range(0, raster.RasterXSize - TILE_SIZE + 1, TILE_SIZE):
            with gdal.Translate(
                str(output / f"tile_y{y:06d}_x{x:06d}.tif"),
                raster,
                format="GTiff",
                creationOptions=["COMPRESS=DEFLATE"],
                srcWin=[x, y, TILE_SIZE, TILE_SIZE],
            ):
                pass
            count += 1
    return count


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    folder = None
    saved = False
    status = 400
    try:
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            raise ValueError("Selecione um arquivo GeoTIFF.")
        if Path(upload.filename).suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError("Envie um GeoTIFF com extensão .tif ou .tiff.")

        folder = Path(app.config["UPLOAD_ROOT"]) / uuid4().hex
        folder.mkdir(parents=True)
        path = folder / "input.tif"
        upload.save(path)
        if path.stat().st_size > app.config["MAX_UPLOAD_BYTES"]:
            raise RequestEntityTooLarge()

        with gdal.OpenEx(
            str(path), gdal.OF_RASTER | gdal.OF_READONLY, allowed_drivers=["GTiff"]
        ) as raster:
            if not raster.GetSpatialRef() or raster.GetGeoTransform(can_return_null=True) is None:
                raise ValueError("O GeoTIFF precisa de CRS e transformação espacial.")
            count = tile_raster(raster, folder / "tiles")
            discarded_x = raster.RasterXSize % TILE_SIZE
            discarded_y = raster.RasterYSize % TILE_SIZE

        saved = True
        return render_template(
            "index.html",
            success=f"GeoTIFF validado e salvo. {count} tile(s) de 512 × 512 gerado(s).",
            discarded_x=discarded_x,
            discarded_y=discarded_y,
        )
    except ValueError as exc:
        error = str(exc)
    except RuntimeError:
        app.logger.exception("Falha ao ler ou recortar GeoTIFF")
        error = "Não foi possível ler ou recortar o GeoTIFF. Verifique o arquivo e o espaço em disco."
    except OSError:
        app.logger.exception("Falha ao armazenar upload")
        error = "Não foi possível salvar o arquivo. Verifique o espaço e as permissões do disco."
        status = 500
    finally:
        if folder is not None and folder.exists() and not saved:
            try:
                shutil.rmtree(folder)
            except OSError:
                app.logger.exception("Falha ao remover upload incompleto: %s", folder)

    return render_template("index.html", error=error), status


@app.errorhandler(413)
def too_large(error):
    return render_template("index.html", error="O arquivo excede o limite de 100 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=False)
