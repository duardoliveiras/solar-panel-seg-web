# Segmentação de placas solares

Upload, validação e recorte de GeoTIFF em tiles de 512 × 512. Sem inferência ainda.

## Executar (Ubuntu/Debian)

Requer Python 3 e GDAL para Python (`python3-gdal`, instalado pelo sistema).

```sh
sudo apt install python3-venv python3-gdal
/usr/bin/python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Abra http://127.0.0.1:5000. Execução local, síncrona, sem threads, debug ou múltiplos processos.

## Verificar

```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Limites

- Até 100 MB (100.000.000 bytes) por arquivo `.tif`/`.tiff`. O servidor reserva mais 64 KiB para o envelope multipart.
- Exige TIFF com CRS e transformação espacial, orientado ao norte, sem rotação, com pelo menos 512 × 512 pixels.
- Recorte com GDAL por janela, compressão DEFLATE, preservando CRS, transformação, bandas, ordem e tipos de pixel, sem conversão ou normalização. Compatibilidade das bandas com YOLO será definida na etapa de inferência.
- Grade desde o pixel (0, 0), sem sobreposição. Bordas incompletas à direita e abaixo são descartadas e informadas na página. Somente a área coberta pelos tiles é lida; não há garantia de integridade das bordas descartadas.
- Original em `instance/uploads/<uuid>/input.tif`; tiles em `tiles/tile_y<linha>_x<coluna>.tif` na mesma pasta, com deslocamentos em pixels no nome e georreferenciamento próprio. Sem limpeza automática: original e tiles ocupam disco. Execuções com erro são removidas; falhas de disco/limpeza aparecem no log.
- Pesos, inferência, download e mapa ainda não implementados.

CSS do [Bootstrap 3.4.1](https://getbootstrap.com/docs/3.4/getting-started/) incluído localmente em `static/vendor/`; sem JavaScript do Bootstrap ou dependência de CDN em execução.
