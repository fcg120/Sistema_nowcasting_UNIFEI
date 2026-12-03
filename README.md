# 🌧️ EEVEE & JOLTEON — Sistema de previsão e monitoramento de cheias urbanas

> Produto de uma dissertação de mestrado — Mestrado Profissional em Engenharia Hídrica da UNIFEI
> Sistema de aprendizado histórico + nowcasting para alerta de cheias em bacia urbana.

Este repositório reúne o código-fonte de um **sistema de previsão probabilística e alerta em webGIS de cheias urbanas** dividido em dois módulos complementares: um que **aprende com o histórico** da bacia (EEVEE) e outro que **monitora em tempo real** usando esse aprendizado (JOLTEON).

🇺🇸 English version: [README_EN.md](README_EN.md)

---

## 🧭 Visão geral em uma imagem

```mermaid
flowchart TD
    subgraph EEVEE["🧠 EEVEE — Aprendizado histórico (rodar 1ª vez / periodicamente)"]
        A[Séries históricas de chuva<br/>+ vazão do exutório] --> B[Escolha automática do<br/>método de espacialização da chuva<br/>validada por LOOCV]
        B --> C[Motor físico SCS-CN +<br/>Muskingum-Cunge]
        C --> D[Dataset observado vs. sintético<br/>+ raster HAND]
        D --> E[Random Forest de risco<br/>validação rigorosa]
        E --> F[(modelo_rf_jolteon.pkl<br/>colunas_rf.pkl<br/>config_modelo_jolteon.json)]
    end

    subgraph JOLTEON["⚡ JOLTEON — Nowcasting (rodar em tempo real)"]
        G[Chuva observada agora] --> H[Hidrograma SCS-CN<br/>vs. tempestade sintética TR-50]
        H --> I[Muskingum-Cunge calibrado<br/>por Algoritmo Genético DEAP]
        I --> J[Inferência espacial<br/>MDE + HAND + IA<br/>rising limb · pico · envelope]
        J --> K[WebGIS interativo<br/>+ painel + shapefile]
    end

    F -.modelo treinado .-> J

    style EEVEE fill:#e8f0fe,stroke:#4285f4
    style JOLTEON fill:#fef7e0,stroke:#f9ab00
```

**Em uma frase:** o EEVEE aprende com o histórico da bacia e calibra o sistema; o JOLTEON usa esse aprendizado para prever, em tempo real, onde e quando o próximo alagamento pode acontecer.

📖 Para uma explicação passo a passo de cada técnica usada (com fórmulas, glossário e o porquê de cada escolha metodológica), veja **[docs/METODOLOGIA.md](docs/METODOLOGIA.md)**.

---

## 📦 Os dois módulos

### 1. `eevee_rev_10.py` — EEVEE

**E**xtrator de **E**ventos e **V**ariáveis de **E**scoamento **E**xtremo

Pipeline de **preparação e aprendizado histórico**. Resumo do que faz:

1. Lê, limpa e inventaria os dados das estações pluviométricas e da estação fluviométrica de exutório.
2. Compara métodos de espacialização da chuva por **validação cruzada leave-one-station-out (LOOCV)** e escolhe o de menor erro (Fig. 5).
3. Aplica o **motor físico** SCS-CN (hidrograma unitário sintético + recessão lenta) com propagação **Muskingum-Cunge**, incluindo análise de sensibilidade ao CN (Figs. 6 e 7).
4. Integra o raster **HAND** e constrói o dataset **observado vs. sintético** de ocorrências.
5. Treina uma **Random Forest** de risco de alagamento (seco / histórico / severo) com **validação rigorosa**: OOB, CV agrupada por evento, *hold-out* temporal (2024–2025) e ablação contra *baselines*.
6. Gera diagnósticos: matrizes de confusão, curvas Precisão–Recall, sensibilidade ao limiar, curva de confiabilidade (calibração) e importância de variáveis (Gini vs. permutação) — Figs. 8 e 9.
7. Exporta os artefatos para o JOLTEON e um relatório final de métricas.

➡️ **Saída principal:** `modelo_rf_jolteon.pkl`, `colunas_rf.pkl`, `config_modelo_jolteon.json`, além de figuras (400 DPI) e tabelas (`.csv` / `.tex`) em `FIGURAS_TABELAS_ARTIGO/`.

### 2. `J0LT30N_REV16.py` — JOLTEON

**J**oint **O**bservational **T**ool for **E**xtreme **O**verland **N**owcasting **S**ystem

Pipeline de **nowcasting**, que utiliza o que o EEVEE aprendeu:

1. Carrega o modelo treinado, as colunas e a configuração gerados pelo EEVEE.
2. Gera o hidrograma da chuva observada (SCS-CN) e compara com uma **tempestade sintética de referência TR-50**.
3. Calibra por **Algoritmo Genético (DEAP)** e propaga a onda de cheia seção por seção (Muskingum-Cunge), para a chuva real e para a sintética.
4. Monta a malha topográfica (MDE + HAND + limiar).
5. Executa a **inferência dinâmica** da IA para três recortes: frente de subida (*rising limb*), chegada do pico e envelope completo da bacia.
6. Gera **2 abas WebGIS (Folium)** e gráficos **Plotly** (hidrologia + Muskingum).
7. Imprime um **painel telemétrico** e exporta o **shapefile** da malha de inundação.

➡️ **Saída principal:** mapas WebGIS interativos, hidrogramas, `malha_inundacao_JOLTEON.shp` e painel de decisão.

---

## 🗂️ Estrutura do repositório

```
.
├── eevee_rev_10.py         # Módulo 1 — aprendizado histórico e calibração
├── J0LT30N_REV16.py        # Módulo 2 — nowcasting operacional
├── requirements.txt        # Dependências Python
├── LICENSE                 # Licença proprietária (todos os direitos reservados)
├── artigos/                # Dissertação e artigos associados
├── antigos/                   # Códigos e arquivos antigos, só para consulta
├── docs/
│   └── METODOLOGIA.md      # Explicação técnica detalhada de cada etapa
├── dados/                  # Não versionado — ver dados/README.md
├── README.md               # Este arquivo
└── README_EN.md            # English version
```

## ⚙️ Como executar

```bash
git clone https://github.com/fcg120/Sistema_nowcasting_UNIFEI.git
cd Sistema_nowcasting_UNIFEI
python -m venv .venv && source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

Monte a pasta `dados/` conforme descrito em **[dados/README.md](dados/README.md)**. Os caminhos dentro dos scripts são relativos a essa pasta; para usar outro local, defina a variável de ambiente `NOWCASTING_DADOS_DIR`.

Rode primeiro o EEVEE, para calibrar o modelo e treinar a IA:

```bash
python eevee_rev_10.py
```

Depois rode o JOLTEON, que consome o modelo treinado:

```bash
python J0LT30N_REV16.py
```

## 🧠 Contexto acadêmico

Este código foi desenvolvido como um produto de uma dissertação de mestrado (Mestrado Profissional em Engenharia Hídrica — UNIFEI), aplicado a um estudo de caso de bacia hidrográfica urbana. Os dados de entrada (séries pluviométricas, fluviométricas e camadas geoespaciais da bacia) não estão incluídos neste repositório por serem específicos do estudo de caso.

> ⚠️ **Aviso:** protótipo de pesquisa. Não deve ser usado como única base para decisões de proteção à vida, evacuação ou defesa civil.

## 🧪 Agradecimentos

O presente trabalho foi realizado com apoio da Coordenação de Aperfeiçoamento de Pessoal de Nível Superior – Brasil (CAPES), por meio do apoio ao Programa de Pós-Graduação em Recursos Hídricos e com apoio do CNPq, por meio dos projetos CNPq 307637/2012-3 de Produtividade em Pesquisa e (5) CNPq/MCTI/FNDCT Nº 59/2022 – Benefícios da implementação de técnicas compensatórias para mitigar os problemas causados pelas mudanças climáticas, por meio da gestão dos aspectos qualitativos e quantitativos da drenagem urbana no Município de Curitiba – Paraná – Brasil.

## 📄 Licença

**Proprietária — todos os direitos reservados** (veja [LICENSE](LICENSE)).

O código está disponível **somente para leitura e avaliação acadêmica** (bancas e revisão por pares). Cópia, modificação, redistribuição e uso comercial ou operacional **não são permitidos** sem autorização prévia e por escrito dos titulares.

Em caso de uso autorizado ou citação da metodologia, utilizar a seguinte referência:

GONÇALVES, Franz Costa; DE MACEDO, Marina Batalini; FAVA, Maria Clara. Aplicação híbrida de método físico e Machine Learning para o mapeamento de inundações e desastres hidrológicos. 2026. 114f. Dissertação (Mestrado Profissional em Engenharia Hídrica) - Universidade Federal de Itajubá, Itajubá, 2026.

Todos os direitos reservados - MPEH/UNIFEI.
