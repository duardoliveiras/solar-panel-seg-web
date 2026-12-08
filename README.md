# Segmentação de placas solares

Etapa 1: upload e validação básica de GeoTIFF. Sem recorte ou inferência ainda.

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
- GDAL verifica formato TIFF, CRS, transformação e leitura de um pixel por banda. A validação não garante a integridade de todos os blocos; política de bandas e tipos fica para a etapa 2.
- Válidos ficam em `instance/uploads/<uuid>/input.tif`, sem limpeza automática. Inválidos e incompletos são removidos; falhas de disco/limpeza aparecem no log.
- Pesos, tiles, download e mapa ainda não implementados.

CSS do [Bootstrap 3.4.1](https://getbootstrap.com/docs/3.4/getting-started/) incluído localmente em `static/vendor/`; sem JavaScript do Bootstrap ou dependência de CDN em execução.
