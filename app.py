import shutil
from functools import cache
from pathlib import Path
from uuid import uuid4

from flask import Flask, abort, render_template, request, send_file
from osgeo import gdal
from werkzeug.exceptions import RequestEntityTooLarge

from mapa import preparar_mapa
from segmentacao import exportar_geopackage


gdal.UseExceptions()
TILE_SIZE = 512
app = Flask(__name__)
app.config.update(
    MAX_UPLOAD_BYTES=100_000_000,
    # O corpo multipart também contém cabeçalhos e delimitadores.
    MAX_CONTENT_LENGTH=100_000_000 + 64 * 1024,
    UPLOAD_ROOT=Path(app.instance_path) / "uploads",
)


@cache
def carregar_modelo():
    caminho = Path(app.root_path) / "models" / "best.pt"
    if not caminho.is_file():
        raise FileNotFoundError("Pesos ausentes. Coloque o modelo treinado em models/best.pt.")
    from ultralytics import YOLO

    modelo = YOLO(str(caminho))
    if modelo.task != "segment":
        raise ValueError("models/best.pt deve ser um modelo de segmentação.")
    return modelo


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

        execution_id = uuid4()
        folder = Path(app.config["UPLOAD_ROOT"]) / execution_id.hex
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
            tile_raster(raster, folder / "tiles")

        saved = True
        return exportar(execution_id)
    except ValueError as exc:
        error = str(exc)
    except RuntimeError:
        app.logger.exception("Falha ao ler ou recortar GeoTIFF")
        error = "Não foi possível ler ou recortar o GeoTIFF. Verifique o arquivo."
    except OSError:
        app.logger.exception("Falha ao armazenar upload")
        error = "Não foi possível enviar o arquivo. Tente novamente."
        status = 500
    finally:
        if folder is not None and folder.exists() and not saved:
            try:
                shutil.rmtree(folder)
            except OSError:
                app.logger.exception("Falha ao remover upload incompleto: %s", folder)

    return render_template("index.html", error=error), status


@app.post("/exportar/<uuid:execution_id>")
def exportar(execution_id):
    folder = Path(app.config["UPLOAD_ROOT"]) / execution_id.hex
    if not (folder / "tiles").is_dir():
        abort(404, description="Execução não encontrada.")
    output = folder / "predicoes.gpkg"
    status = 500
    try:
        if not output.is_file():
            exportar_geopackage(
                carregar_modelo(), folder / "tiles", output,
                conf=0.25, imgsz=TILE_SIZE, device="cpu",
            )
        return render_template(
            "index.html", execution_id=execution_id, download_ready=True,
        )
    except FileNotFoundError:
        app.logger.exception("Pesos ou arquivos da inferência ausentes")
        error = "Modelo indisponível. Tente novamente mais tarde."
        status = 503
    except ImportError:
        app.logger.exception("Dependências de inferência indisponíveis")
        error = "Modelo indisponível. Tente novamente mais tarde."
        status = 503
    except ValueError:
        app.logger.exception("Modelo ou tiles incompatíveis")
        error = "Não foi possível realizar a predição deste arquivo."
    except Exception:
        app.logger.exception("Falha ao carregar modelo ou exportar GeoPackage")
        error = "Não foi possível realizar a predição. Tente novamente."
    return render_template("index.html", execution_id=execution_id, error=error), status


@app.get("/download/<uuid:execution_id>")
def download(execution_id):
    output = Path(app.config["UPLOAD_ROOT"]) / execution_id.hex / "predicoes.gpkg"
    if not output.is_file():
        abort(404, description="GeoPackage ainda não disponível.")
    return send_file(
        output, as_attachment=True, download_name=f"predicoes-{execution_id.hex}.gpkg",
        mimetype="application/geopackage+sqlite3",
    )


@app.errorhandler(413)
def too_large(error):
    return render_template("index.html", error="O arquivo excede o limite de 100 MB."), 413


@app.get("/mapa/<uuid:execution_id>")
def mapa(execution_id):
    folder = Path(app.config["UPLOAD_ROOT"]) / execution_id.hex
    if not (folder / "input.tif").is_file() or not (folder / "predicoes.gpkg").is_file():
        abort(404, description="Resultado ainda não disponível.")
    try:
        preparar_mapa(folder)
    except Exception:
        app.logger.exception("Falha ao preparar mapa")
        return render_template("mapa.html", execution_id=execution_id, error="Não foi possível abrir o mapa."), 500
    return render_template("mapa.html", execution_id=execution_id)


@app.get("/mapa/<uuid:execution_id>/<any(raster.png,dados.json):filename>")
def mapa_arquivo(execution_id, filename):
    folder = Path(app.config["UPLOAD_ROOT"]) / execution_id.hex
    path = folder / "mapa" / filename
    if not (folder / "input.tif").is_file() or not (folder / "predicoes.gpkg").is_file() or not path.is_file():
        abort(404, description="Mapa ainda não disponível.")
    return send_file(path)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=False)
