import os
import tempfile
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr


gdal.UseExceptions()
ogr.UseExceptions()


def exportar_geopackage(modelo, pasta_tiles, arquivo_saida, *, conf=0.25, imgsz=512, device="cpu"):
    """Segmenta tiles TIFF e exporta instâncias no CRS original, sem unir tiles."""
    imagens = sorted(Path(pasta_tiles).glob("*.tif"))
    arquivo_saida = Path(arquivo_saida).resolve()
    if not imagens or not 0 <= conf <= 1:
        raise ValueError("Informe TIFFs e confiança entre 0 e 1.")
    if getattr(modelo, "task", None) != "segment":
        raise ValueError("O modelo deve ser de segmentação.")
    if arquivo_saida.exists():
        raise FileExistsError(arquivo_saida)

    with gdal.OpenEx(str(imagens[0]), gdal.OF_RASTER, allowed_drivers=["GTiff"]) as raster:
        referencia = raster.GetSpatialRef()
        if referencia is None:
            raise ValueError(f"TIFF sem CRS: {imagens[0]}")
        referencia = referencia.Clone()

    arquivo_saida.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=arquivo_saida.parent) as temporaria:
        provisoria = Path(temporaria) / "segmentacoes.gpkg"
        with ogr.GetDriverByName("GPKG").CreateDataSource(str(provisoria)) as geopackage:
            camada = geopackage.CreateLayer("predicoes", referencia, ogr.wkbMultiPolygon)
            for nome, tipo in (("tile", ogr.OFTString), ("classe", ogr.OFTInteger), ("confianca", ogr.OFTReal)):
                camada.CreateField(ogr.FieldDefn(nome, tipo))

            for caminho in imagens:
                with gdal.OpenEx(str(caminho), gdal.OF_RASTER, allowed_drivers=["GTiff"]) as raster:
                    crs = raster.GetSpatialRef()
                    transformacao = raster.GetGeoTransform(can_return_null=True)
                    if crs is None or transformacao is None:
                        raise ValueError(f"TIFF sem georreferenciamento: {caminho}")
                    if not referencia.IsSame(crs):
                        raise ValueError(f"CRS diferente em {caminho}")
                    largura, altura = raster.RasterXSize, raster.RasterYSize

                resultados = modelo.predict(
                    str(caminho), conf=conf, imgsz=imgsz, retina_masks=True,
                    device=device, verbose=False,
                )
                if len(resultados) != 1:
                    raise ValueError(f"Esperado um resultado por tile: {caminho}")
                resultado = resultados[0]
                classes = resultado.boxes.cls.cpu().tolist() if resultado.boxes is not None else []
                if resultado.masks is None:
                    if classes:
                        raise ValueError(f"Modelo retornou detecções sem máscaras: {caminho}")
                    continue
                if resultado.boxes is None:
                    raise ValueError(f"Modelo retornou máscaras sem classes: {caminho}")

                for mascara, classe, confianca in zip(
                    resultado.masks.data.cpu().numpy(), classes,
                    resultado.boxes.conf.cpu().tolist(), strict=True,
                ):
                    if mascara.shape != (altura, largura) or not np.isfinite(mascara).all():
                        raise ValueError(f"Máscara com dimensão ou valores inválidos: {caminho}")
                    if not np.isfinite(classe) or classe < 0 or classe != int(classe) or not 0 <= confianca <= 1:
                        raise ValueError(f"Classe ou confiança inválida: {caminho}")
                    dados = np.ascontiguousarray(mascara > 0, dtype=np.uint8)
                    with gdal.GetDriverByName("MEM").Create("", largura, altura, 1, gdal.GDT_Byte) as memoria:
                        memoria.SetGeoTransform(transformacao)
                        memoria.SetProjection(referencia.ExportToWkt())
                        banda = memoria.GetRasterBand(1)
                        banda.WriteRaster(0, 0, largura, altura, dados.tobytes())
                        with ogr.GetDriverByName("Memory").CreateDataSource("") as vetores:
                            partes = vetores.CreateLayer("mascara", referencia, ogr.wkbPolygon)
                            gdal.Polygonize(banda, banda, partes, -1, [])
                            geometria = ogr.Geometry(ogr.wkbMultiPolygon)
                            for parte in partes:
                                geometria.AddGeometry(parte.GetGeometryRef())
                            partes = None
                        banda = None

                    if geometria.IsEmpty():
                        continue
                    if not geometria.IsValid():
                        raise ValueError(f"Geometria inválida: {caminho}")
                    feicao = ogr.Feature(camada.GetLayerDefn())
                    feicao.SetField("tile", caminho.stem)
                    feicao.SetField("classe", int(classe))
                    feicao.SetField("confianca", float(confianca))
                    feicao.SetGeometry(geometria)
                    camada.CreateFeature(feicao)
                    feicao = None
            camada = None

        # Publica somente após fechar o GeoPackage, sem sobrescrever outra execução.
        os.link(provisoria, arquivo_saida)
    return arquivo_saida
