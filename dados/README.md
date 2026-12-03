# 📁 Pasta `dados/`

Esta pasta **não é versionada** (veja `.gitignore`): os dados são específicos do estudo de caso. Os scripts leem tudo a partir daqui — ou do caminho definido em `NOWCASTING_DADOS_DIR`.

## Estrutura esperada

```
dados/
├── sisguarda/
│   └── PONTOS_BACIA_E_MARGEM.csv        # ocorrências de alagamento (EEVEE e JOLTEON)
├── 03-ENTRADA_J0LT30N/
│   ├── estacoes.xlsx                    # cadastro das estações (EEVEE)
│   ├── dados_hidrograma.xlsx            # parâmetros do hidrograma (JOLTEON)
│   ├── dados_muskingum.xlsx             # seções do rio / Muskingum (JOLTEON)
│   ├── precipitacao_tempo_real.xlsx     # chuva observada agora (JOLTEON)
│   ├── RF/
│   │   ├── treinamento/                 # séries das estações + exutório (prado_velho_puc.xlsx)
│   │   ├── HAND/
│   │   │   ├── limiar+hand.tif          # (EEVEE)
│   │   │   ├── output_HAND.tif          # (JOLTEON)
│   │   │   └── limiar_hand.tif          # (JOLTEON)
│   │   └── mdt/
│   │       └── mde_lidar_final5x5.tif   # MDE (JOLTEON)
│   └── SHP/
│       ├── HIDROGRAFIA/HIDROGRAFIA_BACIA_A.shp          # (EEVEE)
│       ├── BAIRROS_BACIA_BELEM/BAIRROS_BACIA_A.shp      # (JOLTEON)
│       └── HIDROGRAFIA_RIO/HIDROGRAFIA_BANCO.shp        # (JOLTEON)
├── 05-saida_eevee/                      # GERADO pelo EEVEE
│   ├── modelo_rf_jolteon.pkl
│   ├── colunas_rf.pkl
│   ├── config_modelo_jolteon.json
│   └── FIGURAS_TABELAS_ARTIGO/          # figuras 400 DPI, tabelas .csv/.tex, relatório
└── 02-SAIDA_DADOS/                      # GERADO pelo JOLTEON (hidrograma, WebGIS, shapefile)
```

> Sistema de coordenadas padrão: `EPSG:31982` (SIRGAS 2000 / UTM 22S).
> Os arquivos de entrada não são distribuídos neste repositório; para solicitar acesso ao formato dos dados, contate os autores.
