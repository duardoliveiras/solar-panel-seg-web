# Segmentação de placas solares

Upload de GeoTIFF → recorte de 512 × 512 → segmentação em CPU → download de GeoPackage.

## Executar (Ubuntu/Debian)

Requer Python 3 e GDAL para Python (`python3-gdal`, instalado pelo sistema).

```sh
sudo apt install python3-venv python3-gdal
/usr/bin/python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Abra http://127.0.0.1:5000. Execução local, síncrona, sem threads, debug ou múltiplos processos.

Coloque o checkpoint treinado em `models/best.pt`. Selecione o TIFF e clique em **realizar predição** para enviar, recortar e exportar. Ao concluir, o card **resultados** oferece **baixar geopackage**; em falha de inferência, **tentar novamente** reutiliza os tiles. Usa CPU, confiança 0.25 e imgsz 512. O modelo é carregado no primeiro uso e reutilizado; reinicie o servidor se substituir os pesos. Sem fallback para pesos genéricos.

Repetir a exportação reutiliza o resultado pronto daquela execução. Falhas mantêm original e tiles para tentar novamente, sem liberar download incompleto. Inferência bloqueia a requisição até terminar. Ultralytics fixado na mesma versão encontrada no ambiente do dataset-builder.

## Verificar

```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Limites

- Até 100 MB (100.000.000 bytes) por arquivo `.tif`/`.tiff`. O servidor reserva mais 64 KiB para o envelope multipart.
- Exige TIFF com CRS e transformação espacial, orientado ao norte, sem rotação, com pelo menos 512 × 512 pixels.
- Recorte com GDAL por janela, compressão DEFLATE, preservando CRS, transformação, bandas, ordem e tipos de pixel, sem conversão ou normalização. Compatibilidade das bandas com YOLO será definida na etapa de inferência.
- Grade desde o pixel (0, 0), sem sobreposição. Bordas incompletas à direita e abaixo são descartadas e informadas na página. Somente a área coberta pelos tiles é lida; não há garantia de integridade das bordas descartadas.
- Original em `instance/uploads/<uuid>/input.tif`; tiles em `tiles/tile_y<linha>_x<coluna>.tif` na mesma pasta, com deslocamentos em pixels no nome e georreferenciamento próprio. Sem limpeza automática: original, tiles e GeoPackage ocupam disco. Falhas no upload/recorte removem a execução; falhas na exportação preservam os tiles para tentar novamente. Falhas de disco/limpeza aparecem no log.
- TIFFs são entregues diretamente ao Ultralytics, como no notebook, sem conversão manual de cores/tipo. A compatibilidade e as cores precisam ser conferidas com o checkpoint real; o recorte aceitar um TIFF não garante que o modelo o suporte.
- **visualizar no mapa**, ao lado do download, abre o raster com as predições no Leaflet, com zoom e controle das camadas. Prévia PNG em EPSG:3857, limitada a 2048 pixels no maior lado, e GeoJSON em WGS84 gerados sob demanda e reutilizados na pasta `mapa/` da execução. Prévia reduzida perde detalhe ao ampliar. Requer raster de 8 bits com 1, 3 ou 4 bandas, sem normalização automática. Original e GeoPackage não são alterados.

## Exportar predições

`segmentacao.exportar_geopackage` recebe um modelo Ultralytics de segmentação já carregado pelo chamador, a pasta `tiles` de uma execução e uma saída inexistente:

```python
from pathlib import Path
from segmentacao import exportar_geopackage

# best: modelo treinado já carregado com models/best.pt.
arquivo_gpkg = exportar_geopackage(
    best, Path("instance/uploads/<uuid>/tiles"),
    Path("instance/uploads/<uuid>/predicoes.gpkg"),
    conf=0.25, imgsz=512, device="cpu",
)
```

Usa caminhos TIFF diretamente, como no notebook de referência, e `retina_masks=True` ([API Ultralytics](https://docs.ultralytics.com/modes/predict/)). A camada `predicoes` tem MultiPolygon, `tile`, `classe` e `confianca`, no CRS dos tiles. Remove todos os buracos e simplifica cada instância com Douglas-Peucker de 0,3 m, preservando topologia e atributos. Mantém partes e instâncias separadas, inclusive sobrepostas; não aplica dissolve ou multipart-to-singlepart. Sem detecções, gera a camada vazia.

Exige CRS projetado, com transformação espacial e o mesmo CRS em todos os TIFFs. A tolerância é convertida de metros para a unidade do CRS; CRS em graus é recusado, sem reprojeção automática. Geometria inválida interrompe a exportação. Resultados já salvos não são alterados: faça um novo upload para gerar um GeoPackage com esse pós-processamento.

A saída é publicada por hard link de um temporário no mesmo diretório, somente ao concluir; não sobrescreve arquivos. Em falha, o temporário é removido. A função isolada recebe o modelo já carregado; a interface web usa `models/best.pt`. Validação com checkpoint real e correspondência das cores ainda pendentes.

CSS do [Bootstrap 3.4.1](https://getbootstrap.com/docs/3.4/getting-started/) incluído localmente em `static/vendor/`; sem JavaScript do Bootstrap ou dependência de CDN em execução.

[Leaflet 1.9.4](https://leafletjs.com/reference-1.9.4.html) incluído em `static/vendor/leaflet/`, sem mapa-base externo ou envio dos arquivos a terceiros.
