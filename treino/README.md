# geração do dataset e avaliação da segmentação de placas solares

Para gerar o dataset, foi utilizada uma imagem georreferenciada. Foram selecionadas duas regiões da cidade que continham uma boa mistura de casas com e sem placas solares.

![regioes_selecionadas](imgs/regioes_selecionadas.png)

Para fazer o GT (ground truth) e segmentar as placas, foi utilizado um plugin do QGIS chamado GeoSAM, que usa o modelo SAM para segmentar com base em trechos da imagem previamente codificados. Foi feita a codificação e utilizado o modelo SAM 2.1 Tiny. Com a imagem aberta no QGIS, fui clicando nas placas solares e gerando as segmentações.

Foi misturada a segmentação com SAM com um pouco de segmentação manual, principalmente nos locais onde o modelo não funcionava bem.

![manual e sam](imgs/manual_e_sam.png)

Com a segmentação feita, foram aplicadas funções de processamento para ajustar as geometrias. Primeiro, foi utilizado o `Remove holes` do QGIS para remover pequenos buracos causados por falhas na segmentação com SAM. Depois, foi aplicado o `Simplify`, com o algoritmo `Distance (Douglas-Peucker)` e tolerância de `0,3 m`.

No final, foram geradas **843** segmentações de placas solares. As duas regiões selecionadas somam 1,239 km² de área.

Com as segmentações prontas, foi reutilizado um script Python que eu já tinha feito para minha dissertação. Ele abre uma imagem ECW e percorre a área fazendo recortes no tamanho solicitado. Também gera os arquivos de labels do YOLO, que contêm a classe e os pares de coordenadas normalizadas dos vértices de cada polígono.

```text
treino/data/
├── dataset/
│   └── araputanga-solar-panel-512/
│       ├── images/     # tiles .tif (512x512)
│       ├── labels/     # anotações .txt no formato YOLO-seg
│       └── splits/     # train.txt, val.txt, test.txt e data.yaml
└── test/               # gerado pelo notebook com os tiles reservados de teste
    └── araputanga-solar-panel-512/
        ├── images/
        ├── labels/
        └── manifest.txt
```

Essa pasta de teste separada é apenas para facilitar na hora de analisar os dados usando outro jupyter.

Foram utilizados recortes de 512 × 512 pixels, gerando 1.708 imagens e 1.708 arquivos de labels. Os recortes sem placas solares também foram mantidos, com o arquivo de label vazio.

# Treinamento e resultados

O conjunto foi dividido em 1.195 imagens para treinamento, 256 para validação e 257 para teste. As imagens de teste foram reservadas em uma pasta separada, permitindo avaliar diferentes modelos no mesmo conjunto.

Foi utilizado o modelo pré-treinado YOLO26n-seg, com 10 épocas, imagens de entrada de 512 pixels e lotes de 16 imagens. Também foi aplicada uma rotação aleatória de até 15° em ambos os sentidos durante o treinamento.

Na avaliação do conjunto de teste, foram obtidos os seguintes resultados:

| Métrica       | Resultado |
| ------------- | --------: |
| Mask mAP50    |    0,8101 |
| Mask mAP50–95 |    0,6297 |

![resultado yolo](imgs/resultado_yolo.png)

Na avaliação, é importante considerar como as placas foram divididas em objetos. Cada polígono do GT é tratado como uma instância. Em alguns casos, o modelo cobriu as placas, mas agrupou várias segmentações em uma máscara ou gerou mais de uma predição sobre a mesma área. Isso afeta o mAP por instância, mesmo quando a cobertura visual das placas é boa.

Como meu objetivo é exportar a área das placas em formato vetorial, também foi avaliada a cobertura após unir as máscaras previstas. O mesmo processo foi aplicado às anotações do GT. Com isso, as sobreposições passam a contar uma única vez.

Também foi calculado o IoU global considerando a união das geometrias previstas e a união das anotações do GT. Nesse cálculo, as máscaras sobrepostas representam uma única área de cobertura, independentemente da divisão em objetos. O resultado foi de 0,8028, equivalente a **80,28**
