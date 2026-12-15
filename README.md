# treinamento

O jupyter do treinamento foi feito em outro repositório, mas eu trouxe ele para cá para facilitar a entrega, a validação dele pode ser feita em [README do treino](treino/README.md)

# aplicação web

![arquitetura app web](imgs/arquitetura_app_web.png)

# Como rodar

## Docker (recomendado)

```sh
docker compose up --build
```

abra http://127.0.0.1:5000.

## linux/ubuntu

requer python 3 e GDAL para Python (`python3-gdal`, instalado pelo sistema).

```sh
sudo apt install python3-venv python3-gdal
/usr/bin/python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

abra http://127.0.0.1:5000.

1. Coloque o checkpoint treinado em `models/best.pt`.

2. Selecione o TIFF e clique em **realizar predição** para enviar

![selecionar tiff](imgs/selecionar_tiff.png)

Eu gerei um .tif de teste de um região que não usada no treinamento. Pode ser baixo no drive [link público](https://drive.google.com/file/d/18JieFcQNHlIHMGK2P7Spy6KWZ09X65Na/view?usp=sharing)

3.  Ao finalizar, o botão **baixar geopackage** baixa o arquivo para ser aberto em ambiente gis (QGIS, rustGIS, GeoLibre). O botão **visualizar no mapa** plota no navegador usando leaflet a imagem enviada + as predições. A inferência roda em CPU (`conf=0.25`, `imgsz=512`) usando apenas `models/best.pt`, que fica em cache após o primeiro uso.

![clicar visualizar mapa](imgs/clicar_visualizar_mapa.png)

![visualizacao mapa](imgs/visualizacao_mapa.png)

CSS do [Bootstrap 3.4.1](https://getbootstrap.com/docs/3.4/getting-started/) incluído localmente em `static/vendor/`; sem JavaScript do Bootstrap ou dependência de CDN em execução.

[Leaflet 1.9.4](https://leafletjs.com/reference-1.9.4.html) incluído em `static/vendor/leaflet/`, sem mapa-base externo ou envio dos arquivos a terceiros.
