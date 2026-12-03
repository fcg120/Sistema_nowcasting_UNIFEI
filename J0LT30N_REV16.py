# ==============================================================================
# ⚡ JOLTEON v15 | Joint Observational Tool for Extreme Overland Nowcasting ⚡
# Sincronizado com EEVEE v9 (Frontiers R1/R2 Revision)
# Unifica: DEAP + Onda Sintética TR-50 + WebGIS (Peak Arrival & Rising Limb) + Fig. 10
# ==============================================================================
import os
import sys
import json
import time
import math
import random
import joblib
import warnings
import platform
import subprocess
import webbrowser
from datetime import datetime
from collections import deque

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from shapely.ops import linemerge
from scipy.spatial import cKDTree
from scipy.interpolate import interp1d
from pyproj import Transformer
from deap import base, creator, tools
from tqdm import tqdm
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    import folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

warnings.filterwarnings("ignore")
T_INICIO_JOLTEON = time.perf_counter()

# ==========================================================
# 0. PROTOCOLOS DE COMUNICAÇÃO E UTILITÁRIOS
# ==========================================================
def log_inicio(msg):
    print(f"\n\033[1;37m[SISTEMA]\033[0m \033[94mIniciando Protocolo:\033[0m {msg}...")

def log_sucesso(msg):
    print(f"\033[1;32m[ESTÁVEL]\033[0m Sincronização: {msg} ✅")

def log_alerta(msg):
    print(f"\033[1;31m[ALERTA CRÍTICO]\033[0m \033[1;93m{msg}\033[0m ⚡")

def abrir_html(caminho):
    try:
        if platform.system() == "Darwin":
            subprocess.call(["open", caminho])
        elif platform.system() == "Windows":
            os.startfile(caminho)
        else:
            webbrowser.open("file://" + os.path.realpath(caminho))
    except Exception:
        pass

print("\n" + "█" * 92)
print("  JOLTEON v15 | Joint Observational Tool for Extreme Overland Nowcasting System  ".center(92))
print("  SINCRONIZADO COM EEVEE v9 | WEBGIS DINÂMICO (RISING LIMB + PEAK ARRIVAL) & FIG. 10  ".center(92))
print("█" * 92)
print(f"  [STATUS] Núcleo de Processamento : ATIVO")
print(f"  [STATUS] Motor WebGIS            : {'Ativado (Folium)' if HAS_FOLIUM else 'Desativado'}")
print(f"  [STATUS] Registro Temporal       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("█" * 92)

# ==========================================================
# 1. CARREGAMENTO DE DADOS, CONFIGURAÇÃO E MODELO SERIALIZADO
# ==========================================================
log_inicio("Acessando repositório hidrométrico, topográfico e artefatos EEVEE v9 📂")

# Raiz dos dados: pasta "dados/" ao lado deste script (ver dados/README.md).
# Pode ser sobrescrita pela variável de ambiente NOWCASTING_DADOS_DIR.
BASE_DIR = os.environ.get(
    "NOWCASTING_DADOS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dados"),
)

pasta_eevee = os.path.join(BASE_DIR, "05-saida_eevee")
pasta_artigo = os.path.join(pasta_eevee, "FIGURAS_TABELAS_ARTIGO")
pasta_saida = os.path.join(BASE_DIR, "02-SAIDA_DADOS")
os.makedirs(pasta_artigo, exist_ok=True)
os.makedirs(pasta_saida, exist_ok=True)

caminho_modelo_rf = os.path.join(pasta_eevee, "modelo_rf_jolteon.pkl")
caminho_colunas_rf = os.path.join(pasta_eevee, "colunas_rf.pkl")
caminho_config_rf = os.path.join(pasta_eevee, "config_modelo_jolteon.json")

rf_model = joblib.load(caminho_modelo_rf)
colunas_treino = joblib.load(caminho_colunas_rf)

if os.path.exists(caminho_config_rf):
    with open(caminho_config_rf, "r", encoding="utf-8") as f_cfg:
        cfg_eevee = json.load(f_cfg)
else:
    cfg_eevee = {}

CN_FIXO = float(cfg_eevee.get("cn_padrao_fisico", cfg_eevee.get("cn_padrao", 87.0)))
N_URBANO_FIXO = float(cfg_eevee.get("n_urbano", 0.045))
B_EQUIV_FIXO = float(cfg_eevee.get("largura_equiv_m", 15.0))
H_BANCO_FIXO = float(cfg_eevee.get("altura_banco_m", 3.2))
Q_BASE_MIN = float(cfg_eevee.get("q_base_estiagem_m3s", cfg_eevee.get("q_base_min", 0.85)))
Q_CAP_REF_EEVEE = float(cfg_eevee.get("q_cap_ref_m3s", cfg_eevee.get("q_cap_bankfull", 116.4)))
TAU_OPT_C1 = float(cfg_eevee.get("tau_opt_class1", 0.285))
TAU_OPT_C2 = float(cfg_eevee.get("tau_opt_class2", 0.065))

hidro = pd.read_excel(os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/dados_hidrograma.xlsx"), index_col=0)
area_bacia = float(hidro.loc["area_bacia", "valor"])
comp_rio = float(hidro.loc["comp_rio", "valor"])
desnivel = float(hidro.loc["desnivel", "valor"])
tempo_inicial = float(hidro.loc["tempo_inicial", "valor"])
n_pontosin = int(hidro.loc["n_pontos", "valor"])
planilha_precipitacao = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/precipitacao_tempo_real.xlsx")

muskingum = pd.read_excel(os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/dados_muskingum.xlsx"), index_col=0)
distancia_cidades = float(muskingum.loc["distancia_cidades", "valor"])
b_o = float(muskingum.loc["b_o", "valor"]) if "b_o" in muskingum.index else B_EQUIV_FIXO
S_o = max(float(muskingum.loc["S_o", "valor"]), 0.001)
n_manning = float(muskingum.loc["n", "valor"]) if "n" in muskingum.index else N_URBANO_FIXO
comprimento_rio_m = distancia_cidades * 1000.0

shp_bairros = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/SHP/BAIRROS_BACIA_BELEM/BAIRROS_BACIA_A.shp")
shp_rios = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/SHP/HIDROGRAFIA_RIO/HIDROGRAFIA_BANCO.shp")
mde_tiff = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/RF/mdt/mde_lidar_final5x5.tif")
hand_tiff = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/RF/HAND/output_HAND.tif")
limiar_tiff = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/RF/HAND/limiar_hand.tif")
arquivo_ocorrencias = os.path.join(BASE_DIR, "sisguarda/PONTOS_BACIA_E_MARGEM.csv")

log_sucesso(
    f"Artefatos EEVEE v9 carregados | Features={colunas_treino} | "
    f"CN={CN_FIXO:.1f}, tau1*={TAU_OPT_C1:.3f}, tau2*={TAU_OPT_C2:.3f}"
)

# ==========================================================
# 2. HIDROGRAMA SCS-CN (REAL vs. TEMPESTADE SINTÉTICA TR-50)
# ==========================================================
log_inicio("Calculando Hidrograma SCS-CN (Tempo Real vs. Referência TR-50) 🌧️")

TR_REFERENCIA = 50
s_ret = (25400.0 / CN_FIXO) - 254.0
ia = 0.2 * s_ret

passos_sint = 24
tempos_sint = np.arange(60, (passos_sint * 60) + 1, 60)
intensidades = (5726.64 * (TR_REFERENCIA ** 0.159)) / ((tempos_sint + 41.0) ** 1.041)
p_acum_sint = intensidades * (tempos_sint / 60.0)
p_inc_sint = np.diff(p_acum_sint, prepend=0.0)
p_inc_sint = np.sort(p_inc_sint)[::-1]
blocos_sint = np.zeros(passos_sint)
meio_sint = passos_sint // 2
for i in range(passos_sint):
    pos = meio_sint + (i // 2) if i % 2 == 0 else meio_sint - (i // 2) - 1
    if 0 <= pos < passos_sint:
        blocos_sint[pos] = p_inc_sint[i]
df_precipitacao_sint = pd.DataFrame({"tempo (min)": tempos_sint, "p (mm)": blocos_sint})

df_precipitacao = pd.read_excel(planilha_precipitacao)

def calcular_hidrograma_completo(df_chuva):
    df_p = df_chuva.copy()
    df_p["p acum (mm)"] = df_p["p (mm)"].cumsum()
    df_p["pe acum (mm)"] = np.where(
        df_p["p acum (mm)"] <= ia,
        0.0,
        ((df_p["p acum (mm)"] - ia) ** 2) / (df_p["p acum (mm)"] - ia + s_ret),
    )
    df_p["pe (mm)"] = df_p["pe acum (mm)"].diff().fillna(df_p["pe acum (mm)"].iloc[0])
    df_p["p inf (mm)"] = df_p["p (mm)"] - df_p["pe (mm)"]

    t_c = 57.0 * (((comp_rio / 1000.0) ** 3) / desnivel) ** 0.385
    tr = 5.0
    t_p = (tr / 2.0) + (0.6 * t_c)
    t_b = 2.67 * t_p
    qp = (0.208 * area_bacia) / t_p * 60.0

    tempo_min = np.array([tempo_inicial * i for i in range(1, n_pontosin + 1)], dtype=float)
    qp_calc = np.where(
        tempo_min <= t_p,
        (qp / t_p) * tempo_min,
        np.maximum(0.0, qp * (1.0 - (tempo_min - t_p) / max(t_b - t_p, 1.0))),
    )

    df_h = pd.DataFrame({"tempo (min)": tempo_min, "qp (m3/s.mm)": qp_calc})
    q_total = np.zeros(len(df_h), dtype=float)
    for i in range(len(df_p)):
        valor_pe = float(df_p["pe (mm)"].iloc[i])
        if i == 0:
            q_total += df_h["qp (m3/s.mm)"].values * valor_pe
        elif i < len(df_h):
            q_total[i:] += df_h["qp (m3/s.mm)"].values[:-i] * valor_pe

    df_h["Q (m3/s)"] = q_total + Q_BASE_MIN
    return df_p, df_h

df_precipitacao, df_hidrograma = calcular_hidrograma_completo(df_precipitacao)
df_precipitacao_sint, df_hidrograma_sint = calcular_hidrograma_completo(df_precipitacao_sint)
df_hidrograma.to_excel(os.path.join(pasta_saida, "hidrograma.xlsx"), index=False)

# ==========================================================
# 3. MUSKINGUM-CUNGE (OTIMIZAÇÃO GENÉTICA DEAP + PROPAGAÇÃO DUPLA)
# ==========================================================
log_inicio("Otimizando Propagação da Onda de Cheia (DEAP + Muskingum-Cunge) 🧬")

tempo_arr = df_hidrograma["tempo (min)"].values
I_arr = df_hidrograma["Q (m3/s)"].values
delta_t_min = float(tempo_arr[1] - tempo_arr[0])
dt_sec = delta_t_min * 60.0
i0 = float(I_arr.max())
Q_o = max(i0 * (2.0 / 3.0), 1.0)
C_o = (5.0 * (S_o ** 0.3) * (Q_o ** 0.4)) / (3.0 * (b_o ** 0.4) * (n_manning ** 0.6))
a_dx = (C_o * dt_sec) / 2.0
b_dx = Q_o / (b_o * S_o * dt_sec * (C_o ** 2))
delta_x_inicial = a_dx * (1.0 + math.sqrt(1.0 + 1.5 * b_dx))

def calcular_delta_x(n_sec):
    return comprimento_rio_m / n_sec

def ajustar_X_K(dx):
    X = max(0.0, min(0.45, 0.5 * (1.0 - (Q_o / (b_o * S_o * C_o * dx)))))
    K = dx / C_o
    return X, K

if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMin)

def fitness_deap(individual):
    n_sec = individual[0]
    if n_sec < 10:
        return (float("inf"),)
    dx = calcular_delta_x(n_sec)
    pen = abs(dx - delta_x_inicial) * 10.0
    if dx > delta_x_inicial:
        pen += 1000.0
    if n_sec < 15:
        pen += 500.0
    return (pen,)

random.seed(42)
toolbox = base.Toolbox()
toolbox.register("attr_int", random.randint, 10, 40)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_int, 1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", fitness_deap)
toolbox.register("mutate", tools.mutUniformInt, low=10, up=40, indpb=0.5)
toolbox.register("select", tools.selBest)

population = toolbox.population(n=80)
for _ in range(40):
    for ind in population:
        ind.fitness.values = toolbox.evaluate(ind)
    offspring = list(map(toolbox.clone, toolbox.select(population, len(population))))
    for mut in offspring:
        toolbox.mutate(mut)
        del mut.fitness.values
    for ind in offspring:
        ind.fitness.values = toolbox.evaluate(ind)
    population[:] = offspring

best_ind = tools.selBest(population, 1)[0]
numero_secoes = int(best_ind[0])
delta_x_final = calcular_delta_x(numero_secoes)
X_final, K_final = ajustar_X_K(delta_x_final)

a_coef = dt_sec / 2.0
C1 = (-K_final * X_final + a_coef) / (K_final * (1.0 - X_final) + a_coef)
C2 = (K_final * X_final + a_coef) / (K_final * (1.0 - X_final) + a_coef)
C3 = (K_final * (1.0 - X_final) - a_coef) / (K_final * (1.0 - X_final) + a_coef)

def propagar_onda(df_in, num_sec, c1, c2, c3):
    df_out = df_in.copy()
    df_out.insert(loc=1, column="I (m3/s)", value=df_out["Q (m3/s)"].values)
    cols_q = ["I (m3/s)"] + [f"Q{i+1}_(m3/s)" for i in range(num_sec)]
    q0_init = float(df_out["I (m3/s)"].iloc[0])
    for col in cols_q[1:]:
        df_out[col] = q0_init
    for j in range(1, num_sec + 1):
        src = "I (m3/s)" if j == 1 else f"Q{j-1}_(m3/s)"
        cur = f"Q{j}_(m3/s)"
        s_arr = df_out[src].values
        c_arr = df_out[cur].values.copy()
        for k in range(1, len(df_out)):
            c_arr[k] = max(Q_BASE_MIN, c1 * s_arr[k - 1] + c2 * s_arr[k] + c3 * c_arr[k - 1])
        df_out[cur] = c_arr
    return df_out, cols_q

df_final, colunas_Q = propagar_onda(df_hidrograma, numero_secoes, C1, C2, C3)
df_final_sint, _ = propagar_onda(df_hidrograma_sint, numero_secoes, C1, C2, C3)
vazao_exutorio = float(df_final[colunas_Q[-1]].max())
vazao_exutorio_sint = float(df_final_sint[colunas_Q[-1]].max())

log_sucesso(
    f"DEAP Otimizado ({numero_secoes} trechos, dx={delta_x_final:.1f} m) | "
    f"Pico Real={vazao_exutorio:.1f} m³/s | Pico TR-{TR_REFERENCIA}={vazao_exutorio_sint:.1f} m³/s"
)

# ==========================================================
# 4. MALHA TOPOGRÁFICA (MDE + HAND + LIMIAR)
# ==========================================================
log_inicio("Construindo malha topográfica (MDE 5x5 m + HAND + Limiar) 🗺️")

gdf_rios = gpd.read_file(shp_rios)
gdf_bairros = gpd.read_file(shp_bairros)
if gdf_rios.crs.is_geographic:
    gdf_rios = gdf_rios.to_crs(epsg=31982)
    gdf_bairros = gdf_bairros.to_crs(gdf_rios.crs)

linha_rio = linemerge(gdf_rios.geometry.tolist()) if len(gdf_rios) > 1 else gdf_rios.geometry.iloc[0]

with rasterio.open(mde_tiff) as src_mde:
    mde_data = src_mde.read(1)
    transform_mde = src_mde.transform
    crs_mde = src_mde.crs
    nodata_mde = src_mde.nodata

mask_validos = (mde_data != nodata_mde) & np.isfinite(mde_data) if nodata_mde is not None else np.isfinite(mde_data)
rows, cols = np.where(mask_validos)
step = 10
rows, cols = rows[::step], cols[::step]
xs, ys = rasterio.transform.xy(transform_mde, rows, cols)
z_vals = mde_data[rows, cols]

gdf_pontos = gpd.GeoDataFrame({"elevacao_mde": z_vals}, geometry=gpd.points_from_xy(xs, ys), crs=crs_mde)
if gdf_pontos.crs != gdf_rios.crs:
    gdf_pontos = gdf_pontos.to_crs(gdf_rios.crs)

def amostrar_raster_seguro(raster_path, gdf_pts, valor_padrao):
    with rasterio.open(raster_path) as src:
        if gdf_pts.crs != src.crs:
            transformer = Transformer.from_crs(gdf_pts.crs, src.crs, always_xy=True)
            xs_r, ys_r = transformer.transform(gdf_pts.geometry.x.values, gdf_pts.geometry.y.values)
            coords = list(zip(xs_r, ys_r))
        else:
            coords = list(zip(gdf_pts.geometry.x.values, gdf_pts.geometry.y.values))
        vals = np.array([v[0] for v in src.sample(coords, indexes=1)], dtype=float)
        if src.nodata is not None:
            vals = np.where(np.isclose(vals, src.nodata), np.nan, vals)
        vals = np.where(~np.isfinite(vals), np.nan, vals)
        return pd.Series(vals, index=gdf_pts.index).fillna(valor_padrao)

gdf_pontos["hand_m"] = amostrar_raster_seguro(hand_tiff, gdf_pontos, valor_padrao=15.0)
gdf_pontos["limiar_class"] = amostrar_raster_seguro(limiar_tiff, gdf_pontos, valor_padrao=0)
gdf_pontos["hand_valor"] = gdf_pontos["hand_m"]

PASSO_M = 15.0
distancias_50m = np.arange(0, linha_rio.length, PASSO_M)
pts_50m = [linha_rio.interpolate(d) for d in distancias_50m]
gdf_50m = gpd.GeoDataFrame({"id_50m": np.arange(len(distancias_50m)), "dist_m": distancias_50m}, geometry=pts_50m, crs=gdf_rios.crs)

distancias_geo = np.linspace(0, linha_rio.length, len(colunas_Q))
gdf_secoes_musk = gpd.GeoDataFrame(
    {"secao_id": np.arange(len(colunas_Q))},
    geometry=[linha_rio.interpolate(d) for d in distancias_geo],
    crs=gdf_rios.crs,
)

pts_terreno_array = np.column_stack([gdf_pontos.geometry.x.values, gdf_pontos.geometry.y.values])
tree_musk = cKDTree(np.column_stack([gdf_secoes_musk.geometry.x.values, gdf_secoes_musk.geometry.y.values]))
_, idx_musk = tree_musk.query(pts_terreno_array)
gdf_pontos["secao_id"] = gdf_secoes_musk.iloc[idx_musk]["secao_id"].values

tree_50m = cKDTree(np.column_stack([gdf_50m.geometry.x.values, gdf_50m.geometry.y.values]))
dist_rio, idx_50m = tree_50m.query(pts_terreno_array)
gdf_pontos["id_50m"] = gdf_50m.iloc[idx_50m]["id_50m"].values

# Geometria hidráulica longitudinal única (fonte de verdade para Bloco [B] e Bloco [C])
Q_CAP_EXUTORIO = Q_CAP_REF_EEVEE
q_pico_exut_sim = float(df_final[colunas_Q[-1]].max())
q_cap_efetivo = min(Q_CAP_EXUTORIO, q_pico_exut_sim * 0.85) if q_pico_exut_sim > 20.0 else Q_CAP_EXUTORIO
q_cap_topo = q_cap_efetivo * 0.45

gdf_50m["altura_calha_50m"] = 1.4 + (distancias_50m / max(linha_rio.length, 1.0)) * 1.4
gdf_50m["Q_limite_50m"] = q_cap_topo + (distancias_50m / max(linha_rio.length, 1.0)) * (q_cap_efetivo - q_cap_topo)
gdf_50m["secao_id"] = np.minimum((gdf_50m["dist_m"] // delta_x_final).astype(int) + 1, len(colunas_Q))

# ==========================================================
# 5. INFERÊNCIA DINÂMICA (RISING, PEAK E ENVELOPE COMPLETO DA BACIA)
# ==========================================================
def calcular_nivel_agua_manning(q_pico, q_cap, h_calha, largura_b, decliv_s, n_canal=0.045, n_planicie=0.065):
    y_out = np.zeros_like(q_pico, dtype=float)
    mask_ext = q_pico > q_cap
    if not np.any(mask_ext):
        return y_out
    y_low = h_calha[mask_ext].copy()
    y_high = y_low + 10.0
    q_alvo = q_pico[mask_ext]
    h_c = h_calha[mask_ext]
    s_raiz = math.sqrt(decliv_s)
    largura_fp = max(float(largura_b) * 4.0, 25.0)
    for _ in range(25):
        y_mid = 0.5 * (y_low + y_high)
        dh_fp = np.maximum(0.0, y_mid - h_c)
        a_c = float(largura_b) * y_mid
        p_c = float(largura_b) + 2.0 * h_c
        q_c = (1.0 / n_canal) * a_c * ((a_c / p_c) ** (2.0 / 3.0)) * s_raiz
        q_f = (1.0 / n_planicie) * (largura_fp * dh_fp) * (dh_fp ** (2.0 / 3.0)) * s_raiz
        acima = (q_c + q_f) < q_alvo
        y_low = np.where(acima, y_mid, y_low)
        y_high = np.where(acima, y_high, y_mid)
    y_out[mask_ext] = 0.5 * (y_low + y_high)
    return y_out

def montar_features_rf(n_linhas, p1_arr, q_arr, p24_arr, hand_arr):
    base_dict = {
        "chuva_1h_mm": p1_arr,
        "Q_Muskingum_Sim": q_arr,
        "acum_24h": p24_arr,
        "cn_dinamico": np.full(n_linhas, CN_FIXO),
        "hand_valor": hand_arr,
    }
    return pd.DataFrame({c: base_dict[c] for c in colunas_treino}).fillna(0)

def inferir_cenario_espacial(q_50m_arr, p_1h_val, p_24h_val):
    hand_lim_arr = calcular_nivel_agua_manning(
        q_50m_arr, gdf_50m["Q_limite_50m"].values, gdf_50m["altura_calha_50m"].values, b_o, S_o
    )

    q_local = q_50m_arr[gdf_pontos["id_50m"].values]
    q_cap_local = gdf_50m["Q_limite_50m"].values[gdf_pontos["id_50m"].values]
    h_lim_local = hand_lim_arr[gdf_pontos["id_50m"].values]

    n_pts = len(gdf_pontos)
    df_feat = montar_features_rf(
        n_pts,
        np.full(n_pts, float(p_1h_val)),
        q_local,
        np.full(n_pts, float(p_24h_val)),
        gdf_pontos["hand_valor"].values,
    )

    probs = rf_model.predict_proba(df_feat)
    mask_pluvial_rf = (np.argmax(probs, axis=1) == 1) | (probs[:, 1] >= TAU_OPT_C1)

    cand_fluv = (
        (gdf_pontos["limiar_class"].values >= 1)
        & (q_local > q_cap_local)
        & (gdf_pontos["hand_m"].values <= h_lim_local)
    )
    mask_fluvial = np.zeros(n_pts, dtype=bool)

    if np.any(cand_fluv):
        res_grade_m = abs(transform_mde.a) * step
        raio_viz = res_grade_m * 2.5
        raio_sem = max(float(b_o) * 4.0, raio_viz)
        idx_cand = np.where(cand_fluv)[0]
        tree_cand = cKDTree(pts_terreno_array[idx_cand])
        sementes = np.where(dist_rio[idx_cand] <= raio_sem)[0]
        visitados = np.zeros(len(idx_cand), dtype=bool)
        fila = deque(sementes.tolist())
        visitados[sementes] = True
        viz_lista = tree_cand.query_ball_tree(tree_cand, r=raio_viz)
        while fila:
            atu = fila.popleft()
            for vz in viz_lista[atu]:
                if not visitados[vz]:
                    visitados[vz] = True
                    fila.append(vz)
        mask_fluvial[idx_cand[visitados]] = True

    hazard_class = np.zeros(n_pts, dtype=int)
    hazard_class[mask_pluvial_rf & (~mask_fluvial)] = 1
    hazard_class[(~mask_pluvial_rf) & mask_fluvial] = 2
    hazard_class[mask_pluvial_rf & mask_fluvial] = 3
    return hazard_class, probs

area_pixel_m2 = abs(transform_mde.a * transform_mde.e) * step
total_pontos = len(gdf_pontos)
area_total_km2 = (total_pontos * area_pixel_m2) / 1e6

def stats_passo(haz_arr):
    c0 = int((haz_arr == 0).sum())
    c1 = int((haz_arr == 1).sum())
    c2 = int((haz_arr == 2).sum())
    c3 = int((haz_arr == 3).sum())
    return {
        "c0_km2": (c0 * area_pixel_m2) / 1e6,
        "c1_km2": (c1 * area_pixel_m2) / 1e6,
        "c2_km2": (c2 * area_pixel_m2) / 1e6,
        "c3_km2": (c3 * area_pixel_m2) / 1e6,
        "p0": (c0 / total_pontos) * 100.0,
        "p1": (c1 / total_pontos) * 100.0,
        "p2": (c2 / total_pontos) * 100.0,
        "p3": (c3 / total_pontos) * 100.0,
    }

def criar_mancha_suave(gdf_sub, buf=38, ret=20, simp=12.0):
    if gdf_sub.empty:
        return None
    m = gdf_sub.geometry.buffer(buf).unary_union.buffer(-ret)
    if m.is_empty:
        return None
    return m.simplify(simp, preserve_topology=True)

def processar_evento_3_estagios(df_chuva_ev, df_musk_ev, nome_evento):
    t0 = time.perf_counter()
    q_exut = df_musk_ev[colunas_Q[-1]].values
    idx_pk = int(np.argmax(q_exut))

    q_med = df_musk_ev[colunas_Q].mean(axis=1).values
    dq = np.diff(q_med[: idx_pk + 1], prepend=q_med[0])
    cand_r = np.where((np.arange(idx_pk) >= 1) & (dq[:idx_pk] > 0))[0]
    idx_rs = int(cand_r[np.argmax(dq[cand_r])]) if len(cand_r) > 0 else max(1, idx_pk - 1)

    q_sec_rs = np.array([float(df_musk_ev[c].iloc[idx_rs]) for c in colunas_Q], dtype=float)
    q_50_rs = interp1d(distancias_geo, q_sec_rs, kind="linear", fill_value="extrapolate")(distancias_50m)
    p1_rs = float(df_chuva_ev["p (mm)"].iloc[min(idx_rs, len(df_chuva_ev) - 1)])
    p24_rs = float(df_chuva_ev["p (mm)"].iloc[max(0, idx_rs - 23) : idx_rs + 1].sum())
    haz_rs, _ = inferir_cenario_espacial(q_50_rs, p1_rs, p24_rs)

    q_sec_pk = np.array([float(df_musk_ev[c].iloc[idx_pk]) for c in colunas_Q], dtype=float)
    q_50_pk = interp1d(distancias_geo, q_sec_pk, kind="linear", fill_value="extrapolate")(distancias_50m)
    p1_pk = float(df_chuva_ev["p (mm)"].iloc[min(idx_pk, len(df_chuva_ev) - 1)])
    p24_pk = float(df_chuva_ev["p (mm)"].iloc[max(0, idx_pk - 23) : idx_pk + 1].sum())
    haz_pk_inst, _ = inferir_cenario_espacial(q_50_pk, p1_pk, p24_pk)

    q_sec_max_all = df_musk_ev[colunas_Q].max().values
    q_50_env = interp1d(distancias_geo, q_sec_max_all, kind="linear", fill_value="extrapolate")(distancias_50m)
    p1_env = float(df_chuva_ev["p (mm)"].max())
    p24_env = float(df_chuva_ev["p (mm)"].rolling(24, min_periods=1).sum().max())
    haz_env_raw, probs_env = inferir_cenario_espacial(q_50_env, p1_env, p24_env)

    haz_complete = np.maximum.reduce([haz_rs, haz_pk_inst, haz_env_raw])

    hora_rs = f"{int(df_musk_ev['tempo (min)'].iloc[idx_rs] // 60):02d}:{int(df_musk_ev['tempo (min)'].iloc[idx_rs] % 60):02d} h"
    hora_pk = f"{int(df_musk_ev['tempo (min)'].iloc[idx_pk] // 60):02d}:{int(df_musk_ev['tempo (min)'].iloc[idx_pk] % 60):02d} h"

    def empacotar_mapa(haz_arr):
        return {
            "haz": haz_arr,
            "st": stats_passo(haz_arr),
            "c1": criar_mancha_suave(gdf_pontos[haz_arr == 1]),
            "c2": criar_mancha_suave(gdf_pontos[haz_arr == 2]),
            "c3": criar_mancha_suave(gdf_pontos[haz_arr == 3]),
        }

    return {
        "nome": nome_evento,
        "hora_rs": hora_rs,
        "hora_pk": hora_pk,
        "rising": empacotar_mapa(haz_rs),
        "peak": empacotar_mapa(haz_pk_inst),
        "complete": empacotar_mapa(haz_complete),
        "probs_env": probs_env,
        "runtime_s": time.perf_counter() - t0,
    }

ev_real = processar_evento_3_estagios(df_precipitacao, df_final, "Operational Event")
ev_sint = processar_evento_3_estagios(df_precipitacao_sint, df_final_sint, f"Design Storm RP-{TR_REFERENCIA} yr")

haz_t1 = ev_real["rising"]["haz"]
haz_t2 = ev_real["peak"]["haz"]
haz_env = ev_real["complete"]["haz"]
probs_t2 = ev_real["probs_env"]
probs_env = ev_real["probs_env"]
runtime_t2 = ev_real["runtime_s"]

st_rise = ev_real["rising"]["st"]
st_peak = ev_real["peak"]["st"]
st_env = ev_real["complete"]["st"]
hora_t1_str = ev_real["hora_rs"]
hora_t2_str = ev_real["hora_pk"]

pico_chuva_env = float(df_precipitacao["p (mm)"].max())
acum_24h_env = float(df_precipitacao["p (mm)"].rolling(24, min_periods=1).sum().max())
pico_chuva = pico_chuva_env
acum_24h = acum_24h_env

gdf_pontos["RISCO_RISING"] = haz_t1
gdf_pontos["RISCO_PEAK"] = haz_t2
gdf_pontos["RISCO_FINAL"] = haz_env
gdf_pontos["prob_max"] = np.max(probs_env, axis=1)
gdf_pontos["classe_rf"] = np.argmax(probs_env, axis=1)
timestamp_evento = datetime.now().strftime("%d/%m/%Y %H:%M")

# ==========================================================
# 6. RENDERIZAÇÃO GRÁFICA (2 ABAS WEBGIS LIMPAS + PLOTLY)
# ==========================================================
print("\n")
etapas = ["Formatando Eixos Temporais", "Gerando HTMLs Plotly", "Construindo 2 Abas WebGIS (Dinâmico + Completo)"]
with tqdm(total=len(etapas), desc="Renderizando Visualizações", ncols=95, file=sys.stdout, leave=True) as pbar:

    data_base = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    for df_tmp in [df_precipitacao, df_precipitacao_sint, df_hidrograma, df_hidrograma_sint, df_final, df_final_sint]:
        df_tmp["hora_plot"] = data_base + pd.to_timedelta(df_tmp["tempo (min)"], unit="m")
    pbar.update(1)

    n_t = len(df_final)
    df_risco_t = montar_features_rf(
        n_t,
        np.full(n_t, pico_chuva_env),
        df_final[colunas_Q[-1]].values,
        np.full(n_t, acum_24h_env),
        np.full(n_t, 1.5),
    )
    probs_t = rf_model.predict_proba(df_risco_t)
    prob_colapso_t = np.sum(probs_t[:, 1:], axis=1) * 100.0

    caminho_fig1 = os.path.join(pasta_saida, "JOLTEON_01_HIDROLOGIA_IA.html")
    fig1 = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.3, 0.4, 0.3],
        subplot_titles=("Effective Rainfall (mm)", "SCS-CN Hydrograph (m³/s)", "Flood Hazard Probability - AI (%)"),
    )
    fig1.add_trace(go.Bar(x=df_precipitacao_sint["hora_plot"], y=df_precipitacao_sint["pe (mm)"], name=f"RP {TR_REFERENCIA}", marker_color="#e74c3c", opacity=0.3), row=1, col=1)
    fig1.add_trace(go.Bar(x=df_precipitacao["hora_plot"], y=df_precipitacao["pe (mm)"], name="Real-Time", marker_color="#3498db", opacity=0.9), row=1, col=1)
    fig1.update_yaxes(title_text="Effective Rainfall (mm)", autorange="reversed", row=1, col=1)
    fig1.add_trace(go.Scatter(x=df_hidrograma_sint["hora_plot"], y=df_hidrograma_sint["Q (m3/s)"], name=f"Discharge RP {TR_REFERENCIA}", line=dict(color="red", width=2, dash="dot", shape="spline", smoothing=1.3)), row=2, col=1)
    fig1.add_trace(go.Scatter(x=df_hidrograma["hora_plot"], y=df_hidrograma["Q (m3/s)"], name="Real-Time Discharge", line=dict(color="blue", width=3, shape="spline", smoothing=1.3)), row=2, col=1)
    fig1.update_yaxes(title_text="Discharge (m³/s)", row=2, col=1)
    fig1.add_trace(go.Scatter(x=df_final["hora_plot"], y=prob_colapso_t, name="AI Hazard (%)", fill="tozeroy", line=dict(color="purple", width=2, shape="spline")), row=3, col=1)
    fig1.update_yaxes(title_text="Probability (%)", row=3, col=1)
    fig1.update_xaxes(tickformat="%H:%M")
    fig1.update_xaxes(title_text="Time (hh:mm)", row=3, col=1)
    fig1.update_layout(title="<b>FIGURE 1: NOWCASTING & PREDICTIVE A.I.</b>", template="plotly_white", height=900, barmode="overlay")
    fig1.write_html(caminho_fig1)

    caminho_fig2 = os.path.join(pasta_saida, "JOLTEON_02_MUSKINGUM.html")
    fig2 = make_subplots(
        rows=1, cols=2, shared_yaxes=True,
        subplot_titles=("<b>Observed Wave (All Cross-Sections)</b>", f"<b>Synthetic Wave RP-{TR_REFERENCIA} (All Cross-Sections)</b>"),
    )
    qtd_secoes_reais = len(colunas_Q) - 1
    for i, coluna in enumerate(colunas_Q):
        nome = "Sec 00 (Headwater)" if i == 0 else (f"Sec {i:02d} (Outlet)" if i == qtd_secoes_reais else f"Sec {i:02d}")
        cor_din = f"hsl({int(360 * (i / len(colunas_Q)))}, 85%, 45%)"
        fig2.add_trace(go.Scatter(x=df_final["hora_plot"], y=df_final[coluna], name=nome, line=dict(width=1 if i in [0, qtd_secoes_reais] else 2, color=cor_din, shape="spline", smoothing=1.3), showlegend=True), row=1, col=1)
        fig2.add_trace(go.Scatter(x=df_final_sint["hora_plot"], y=df_final_sint[coluna], name=nome, line=dict(width=1 if i in [0, qtd_secoes_reais] else 2, color=cor_din, dash="dot", shape="spline", smoothing=1.3), showlegend=False), row=1, col=2)
    fig2.update_xaxes(title_text="Time (hh:mm)", tickformat="%H:%M")
    fig2.update_yaxes(title_text="Discharge (m³/s)", row=1, col=1)
    fig2.update_layout(title="<b>FIGURE 2: METER-BY-METER WAVE PROPAGATION (REAL vs SYNTHETIC)</b>", template="plotly_white", height=600)
    fig2.write_html(caminho_fig2)
    pbar.update(1)

    gdf_oc_plot = None
    if os.path.exists(arquivo_ocorrencias):
        df_oc_map = pd.read_csv(arquivo_ocorrencias, sep=";", encoding="latin1").dropna(subset=["UTM_X_22S", "UTM_Y_22S"])
        gdf_oc_plot = gpd.GeoDataFrame(df_oc_map, geometry=gpd.points_from_xy(df_oc_map["UTM_X_22S"], df_oc_map["UTM_Y_22S"]), crs="EPSG:31982")
        if gdf_oc_plot.crs != gdf_rios.crs:
            gdf_oc_plot = gdf_oc_plot.to_crs(gdf_rios.crs)

    p_max_in = float(df_precipitacao["p (mm)"].max())
    p_tot_in = float(df_precipitacao["p (mm)"].sum())

    cores_4c = {
        0: "#00c853",
        1: "#e67e22",
        2: "#c0392b",
        3: "#7e22ce",
    }

    pol_rising_front = criar_mancha_suave(gdf_pontos[ev_real["rising"]["haz"] >= 1], buf=42, ret=24, simp=18.0)

    def construir_aba_webgis(pacote_base, titulo_aba, subtitulo_aba, caminhos_salvar, incluir_rising_front=False, pacote_rp50_extra=None):
        if not HAS_FOLIUM:
            return
        st_m = pacote_base["st"]
        gdf_bairros_wgs = gdf_bairros.to_crs(epsg=4326)
        centro_lat = float(gdf_bairros_wgs.geometry.centroid.y.mean())
        centro_lon = float(gdf_bairros_wgs.geometry.centroid.x.mean())

        m = folium.Map(location=[centro_lat, centro_lon], zoom_start=13, tiles="OpenStreetMap")
        folium.TileLayer("Esri.WorldGrayCanvas", name="Light Canvas (Esri)", show=False).add_to(m)
        folium.TileLayer("Esri.WorldImagery", name="Satellite (Esri)", show=False).add_to(m)

        info_camadas_js = {}

        def add_camada(pol, nome_l, desc_l, area_l, cor_l, fop=0.80, dsh=None, borda_c=None, vis=True):
            info_camadas_js[nome_l] = {"title": nome_l, "desc": desc_l, "area": area_l, "color": borda_c or cor_l}
            if pol is not None and not pol.is_empty:
                js = gpd.GeoSeries([pol], crs=gdf_pontos.crs).to_crs(epsg=4326).simplify(0.00008).to_json()
                folium.GeoJson(
                    js, name=nome_l, show=vis,
                    tooltip=folium.Tooltip(f"<b>{nome_l}</b><br>{desc_l}<br><b>Area:</b> {area_l}"),
                    style_function=lambda x, c=cor_l, bc=(borda_c or cor_l), fo=fop, da=dsh: {
                        "fillColor": c, "color": bc, "weight": 2.4 if da else 1.1, "fillOpacity": fo,
                        **({"dashArray": da} if da else {}),
                    },
                ).add_to(m)

        nome_c0 = "Class 0: Safe / No Hazard"
        info_camadas_js[nome_c0] = {
            "title": nome_c0,
            "desc": "Areas below both pluvial AI probability threshold and fluvial bankfull depth.",
            "area": f"{st_m['c0_km2']:.2f} km² ({st_m['p0']:.1f}%)",
            "color": cores_4c[0],
        }
        folium.GeoJson(
            gdf_bairros_wgs.to_json(), name=nome_c0, show=True,
            style_function=lambda x: {"fillColor": cores_4c[0], "fillOpacity": 0.42, "color": "#2c3e50", "weight": 2, "dashArray": "5, 5"},
        ).add_to(m)

        add_camada(pacote_base["c1"], "Class 1: Pure Pluvial Flooding", "Localized surface ponding predicted by PGML Random Forest from input rainfall.", f"{st_m['c1_km2']:.2f} km² ({st_m['p1']:.1f}%)", cores_4c[1], 0.80, None, None, True)
        add_camada(pacote_base["c2"], "Class 2: Pure Fluvial Overbank", "River overbank inundation (Q_MC > Q_cap & HAND <= water level).", f"{st_m['c2_km2']:.2f} km² ({st_m['p2']:.1f}%)", cores_4c[2], 0.82, None, None, True)
        add_camada(pacote_base["c3"], "Class 3: Compound Overlap [Pluvial+Fluvial]", "Simultaneous local pluvial ponding + river overbank inundation.", f"{st_m['c3_km2']:.2f} km² ({st_m['p3']:.1f}%)", cores_4c[3], 0.88, None, None, True)

        if incluir_rising_front and pol_rising_front is not None:
            st_r = ev_real["rising"]["st"]
            area_rs_tot = st_r["c1_km2"] + st_r["c2_km2"] + st_r["c3_km2"]
            add_camada(
                pol_rising_front,
                f"Rising Limb Wave Front (t = {ev_real['hora_rs']})",
                "Dashed gold boundary showing the flood extent during the rising limb (dQ/dt max) prior to peak arrival.",
                f"{area_rs_tot:.2f} km²",
                "#facc15", fop=0.08, dsh="6, 4", borda_c="#eab308", vis=True
            )

        if pacote_rp50_extra is not None:
            st_50 = pacote_rp50_extra["st"]
            add_camada(pacote_rp50_extra["c1"], f"[RP-{TR_REFERENCIA} yr] Class 1: Pure Pluvial", f"Design storm RP-{TR_REFERENCIA} yr pure pluvial extent.", f"{st_50['c1_km2']:.2f} km² ({st_50['p1']:.1f}%)", "#d35400", 0.78, None, None, False)
            add_camada(pacote_rp50_extra["c2"], f"[RP-{TR_REFERENCIA} yr] Class 2: Pure Fluvial", f"Design storm RP-{TR_REFERENCIA} yr pure fluvial overbank extent.", f"{st_50['c2_km2']:.2f} km² ({st_50['p2']:.1f}%)", "#922b21", 0.80, None, None, False)
            add_camada(pacote_rp50_extra["c3"], f"[RP-{TR_REFERENCIA} yr] Class 3: Compound Overlap", f"Design storm RP-{TR_REFERENCIA} yr compound pluvial+fluvial zone.", f"{st_50['c3_km2']:.2f} km² ({st_50['p3']:.1f}%)", "#581c87", 0.86, None, None, False)

        nome_oc = f"Observed Civil Defense Records (n={len(gdf_oc_plot) if gdf_oc_plot is not None else 0})"
        if gdf_oc_plot is not None and not gdf_oc_plot.empty:
            info_camadas_js[nome_oc] = {
                "title": nome_oc,
                "desc": "Georeferenced historical flood occurrence records compiled from Curitiba Civil Defense (SISGUARDA).",
                "area": f"{len(gdf_oc_plot)} documented field points",
                "color": "#111827",
            }
            fg_oc = folium.FeatureGroup(name=nome_oc, show=True)
            for _, row_oc in gdf_oc_plot.to_crs(epsg=4326).iterrows():
                folium.CircleMarker(
                    location=[row_oc.geometry.y, row_oc.geometry.x],
                    radius=4.5, color="#000000", weight=1.3, fill=True, fill_color="#fde047", fill_opacity=0.95,
                ).add_to(fg_oc)
            fg_oc.add_to(m)

        nome_rede = "Main River & Muskingum Sections"
        info_camadas_js[nome_rede] = {
            "title": nome_rede,
            "desc": "Belém River main channel (12.77 km) and Muskingum-Cunge cross-sections.",
            "area": f"{numero_secoes + 1} cross-sections (dx = {delta_x_final:.0f} m)",
            "color": "#1e3a8a",
        }
        fg_rede = folium.FeatureGroup(name=nome_rede, show=True)
        folium.GeoJson(gdf_rios.to_crs(epsg=4326).to_json(), style_function=lambda x: {"color": "blue", "weight": 2.5}).add_to(fg_rede)
        for _, row in gdf_secoes_musk.to_crs(epsg=4326).iterrows():
            id_sec = int(row["secao_id"])
            nome_popup = "00 (Headwater)" if id_sec == 0 else (f"{id_sec:02d} (Outlet)" if id_sec == numero_secoes else f"{id_sec:02d}")
            folium.Marker(
                location=[row.geometry.y, row.geometry.x],
                popup=f"<b>Section {nome_popup}</b><br>Peak Real: {df_final[colunas_Q[id_sec]].max():.1f} m³/s<br>Peak RP-{TR_REFERENCIA}: {df_final_sint[colunas_Q[id_sec]].max():.1f} m³/s",
                icon=folium.Icon(color="black", icon="info-sign"),
            ).add_to(fg_rede)
        fg_rede.add_to(m)

        folium.LayerControl(collapsed=False).add_to(m)

        map_var = m.get_name()
        info_json_str = json.dumps(info_camadas_js, ensure_ascii=False)
        linha_rising_leg = (
            f'<div style="display:flex;justify-content:space-between;margin-bottom:5px;font-size:11.5px;color:#92400e;">'
            f'<span><b style="color:#eab308;">--</b> Rising Limb Front (t = {ev_real["hora_rs"]})</span>'
            f'<b>{ev_real["rising"]["st"]["c1_km2"] + ev_real["rising"]["st"]["c2_km2"] + ev_real["rising"]["st"]["c3_km2"]:.2f} km²</b></div>'
            if incluir_rising_front else ""
        )

        ui_html = f"""
        <style>
            .leaflet-control-layers-expanded {{
                min-width: 275px !important; max-width: 335px !important;
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                font-size: 12px; line-height: 1.45; border-radius: 8px !important;
                box-shadow: 0 2px 10px rgba(0,0,0,0.22) !important;
            }}
            .leaflet-control-layers-overlays label {{
                white-space: normal !important; display: flex !important; align-items: center; gap: 6px; margin-bottom: 4px;
            }}
        </style>
        <div style="
            position: fixed; bottom: 25px; left: 25px; z-index: 9999;
            background-color: rgba(255, 255, 255, 0.96); border: 1px solid #bdc3c7;
            border-radius: 8px; padding: 12px 15px;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            font-size: 12px; line-height: 1.5; color: #2c3e50;
            box-shadow: 0 2px 10px rgba(0,0,0,0.22); max-width: 465px;
        ">
            <div style="font-weight: 700; font-size: 13px; margin-bottom: 2px;">JOLTEON Hazard &mdash; {titulo_aba}</div>
            <div style="font-size: 11px; color: #576574; margin-bottom: 8px; border-bottom: 1px solid #ecf0f1; padding-bottom: 5px;">
                {subtitulo_aba} &bull; Basin: <b>{area_total_km2:.2f} km²</b>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span><b style="color:#00c853;">■</b> Class 0 &mdash; Safe / No Hazard</span>
                <b>{st_m['c0_km2']:.2f} km² ({st_m['p0']:.1f}%)</b>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span><b style="color:#e67e22;">■</b> Class 1 &mdash; Pure Pluvial</span>
                <b>{st_m['c1_km2']:.2f} km² ({st_m['p1']:.1f}%)</b>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span><b style="color:#c0392b;">■</b> Class 2 &mdash; Pure Fluvial</span>
                <b>{st_m['c2_km2']:.2f} km² ({st_m['p2']:.1f}%)</b>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                <span><b style="color:#7e22ce;">■</b> Class 3 &mdash; Compound [Pluvial+Fluvial]</span>
                <b>{st_m['c3_km2']:.2f} km² ({st_m['p3']:.1f}%)</b>
            </div>
            {linha_rising_leg}
            <div id="active-layer-inspector" style="
                background: #f1f5f9; border-left: 4px solid #1e3a8a;
                padding: 7px 9px; border-radius: 4px; margin: 7px 0; font-size: 11.2px;
            ">
                <div style="font-weight: 700; color: #1e293b;" id="inspector-title">Layer Inspector (Click any layer on the right)</div>
                <div style="color: #475569; margin-top: 2px;" id="inspector-desc">Toggle layers to inspect physical mechanism and mapped area.</div>
                <div style="font-weight: 600; color: #0f172a; margin-top: 3px;" id="inspector-area"></div>
            </div>
            <div style="border-top: 1px solid #ecf0f1; padding-top: 6px; font-size: 11px; color: #475569;">
                <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#fde047;border:1.5px solid #000;margin-right:4px;"></span>Civil Defense Records &nbsp;&bull;&nbsp;
                <b style="color:blue;">—</b> River &nbsp;&bull;&nbsp; <b>■</b> Muskingum Sections
            </div>
        </div>
        <script>
            document.addEventListener("DOMContentLoaded", function() {{
                const layerInfo = {info_json_str};
                const mapObj = {map_var};
                function updateInspector(layerName, stateLabel) {{
                    const info = layerInfo[layerName];
                    const box = document.getElementById("active-layer-inspector");
                    if (info) {{
                        box.style.borderLeftColor = info.color;
                        document.getElementById("inspector-title").innerText = info.title + " [" + stateLabel + "]";
                        document.getElementById("inspector-desc").innerText = info.desc;
                        document.getElementById("inspector-area").innerText = info.area;
                    }}
                }}
                mapObj.on("overlayadd", function(e) {{ updateInspector(e.name, "ON"); }});
                mapObj.on("overlayremove", function(e) {{ updateInspector(e.name, "OFF"); }});
            }});
        </script>
        """
        m.get_root().html.add_child(folium.Element(ui_html))
        for p_out in caminhos_salvar:
            m.save(p_out)

    desktop_dir = os.path.join(os.path.expanduser("~"), "Desktop")
    web_01_dyn  = os.path.join(desktop_dir, "JOLTEON_WEBGIS_01_DYNAMIC_STAGES.html")
    web_02_comp = os.path.join(desktop_dir, "JOLTEON_WEBGIS_02_COMPLETE_ENVELOPE.html")

    construir_aba_webgis(
        ev_real["peak"],
        "(A) Dynamic Flood Propagation",
        f"Input Rain (P_max={p_max_in:.1f} mm/h, Total={p_tot_in:.1f} mm) | Peak t={ev_real['hora_pk']} + Rising t={ev_real['hora_rs']}",
        [web_01_dyn, os.path.join(pasta_saida, "JOLTEON_WEBGIS_01_DYNAMIC_STAGES.html")],
        incluir_rising_front=True,
    )

    construir_aba_webgis(
        ev_real["complete"],
        "(B) Complete Event Envelope",
        f"Input Rain (P_max={p_max_in:.1f} mm/h, Total={p_tot_in:.1f} mm) — Full Basin Extent",
        [web_02_comp, os.path.join(pasta_saida, "JOLTEON_WEBGIS_02_COMPLETE_ENVELOPE.html")],
        incluir_rising_front=False,
        pacote_rp50_extra=ev_sint["complete"],
    )
    pbar.update(1)

# ==========================================================
# 7. DASHBOARD TELEMÉTRICO E EXPORTAÇÃO FINAL (SHAPEFILE + LOGS)
# ==========================================================
gdf_pontos["x"] = gdf_pontos.geometry.x
gdf_pontos["y"] = gdf_pontos.geometry.y

caminho_shp = os.path.join(pasta_saida, "malha_inundacao_JOLTEON.shp")
try:
    gdf_pontos[
        ["x", "y", "RISCO_FINAL", "RISCO_RISING", "classe_rf", "prob_max", "limiar_class", "hand_m", "elevacao_mde", "geometry"]
    ].to_file(caminho_shp, driver="ESRI Shapefile")
except Exception:
    pass

# Capacidade média por seção (fonte única de verdade entre Bloco [B] e Bloco [C])
capacidades_por_secao = {}
for idx_s in range(len(colunas_Q)):
    s_num = idx_s + 1
    sub_s = gdf_50m[gdf_50m["secao_id"] == s_num]
    capacidades_por_secao[s_num] = float(sub_s["Q_limite_50m"].mean()) if not sub_s.empty else Q_CAP_EXUTORIO

secao_gargalo = min(capacidades_por_secao, key=capacidades_por_secao.get)
gargalo_critico = capacidades_por_secao[secao_gargalo]

prob_alagamento_max = float(np.max(np.sum(probs_t2[:, 1:], axis=1)))
prob_max_perc = prob_alagamento_max * 100.0

print("\n" + "█" * 140)
print(" 🧠 JOLTEON v15 (NÚCLEO RANDOM FOREST EEVEE v9) - DIAGNÓSTICO EM TEMPO REAL 🧠".center(140))
print("█" * 140)
if prob_max_perc >= 70.0:
    veredicto = "🚨 ALERTA MÁXIMO: COLAPSO TERRITORIAL IMINENTE 🚨"
elif prob_max_perc >= 40.0:
    veredicto = "🟡 ATENÇÃO: RISCO MODERADO DE ALAGAMENTOS E TRANSBORDOS 🟡"
else:
    veredicto = "🟢 SITUAÇÃO CONTROLADA: CAPACIDADE DE DRENAGEM OPERANTE 🟢"

print(f" | VEREDICTO DA I.A. : {veredicto}")
print(f" | CONFIANÇA (RISCO) : {prob_max_perc:.2f}% de probabilidade máxima de perigo na bacia (pico na malha HAND).")
for col, imp in sorted(zip(colunas_treino, rf_model.feature_importances_), key=lambda x: x[1], reverse=True):
    print(f" |   -> {col:<18} : {imp*100:>5.2f}% de peso analítico (Gini)")
print("█" * 140 + "\n")

def pico_exato(df, coluna_q, coluna_t):
    y = df[coluna_q].values
    x = df[coluna_t].values * 60.0
    idx = int(np.argmax(y))
    if idx == 0 or idx == len(y) - 1:
        return x[idx], y[idx]
    x1, x2, x3 = x[idx - 1], x[idx], x[idx + 1]
    y1, y2, y3 = y[idx - 1], y[idx], y[idx + 1]
    denom = (x1 - x2) * (x1 - x3) * (x2 - x3)
    if denom == 0:
        return x2, y2
    A = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / denom
    B = (x3**2 * (y1 - y2) + x2**2 * (y3 - y1) + x1**2 * (y2 - y3)) / denom
    C = (x2 * x3 * (x2 - x3) * y1 + x3 * x1 * (x3 - x1) * y2 + x1 * x2 * (x1 - x2) * y3) / denom
    if A >= 0:
        return x2, y2
    x_pico = -B / (2.0 * A)
    y_pico = A * (x_pico**2) + B * x_pico + C
    return x_pico, y_pico

print("=" * 140)
print(" [B] MECÂNICA HIDRÁULICA E PARÂMETROS DA CALHA OTIMIZADA (DEAP + MUSKINGUM-CUNGE):")
print(f" | Celeridade da Onda (c): {C_o:>8.3f} m/s    | Fator Armazenamento (K): {K_final:>8.3f} s")
print(f" | Fator de Atenuação (X): {X_final:>8.3f} (dim)  | Passo Espacial (dx): {delta_x_final:>12.2f} m")
print(f" | Coeficientes do Rio   : C1={C1:.3f} | C2={C2:.3f} | C3={C3:.3f}")
print(f" | Gargalo Crítico       : SEC {secao_gargalo:02d} (Capacidade limite média do sub-trecho: {gargalo_critico:.1f} m³/s)")
print("=" * 140)
print(" [C] TEMPO DE IMPACTO E PROTOCOLOS DE EVACUAÇÃO (INTERPOLAÇÃO SUB-HORÁRIA | HAND calha = 1.5 m):")
print(f" | {'SEÇÃO':<6} | {'LIMITE':<8} | {'PICO REAL':<10} | {'CHEGADA (H:M:S)':<15} | {'RISCO IA':<8} | {'PICO SINT (TR)':<15} | {'CHEGADA (SINT)':<14} | {'AÇÃO TÁTICA (Defesa Civil)':<26} |")
print(" |" + "-" * 136 + "|")

for i, coluna in enumerate(colunas_Q):
    sec_num = i + 1
    t_seg, q_pico = pico_exato(df_final, coluna, "tempo (min)")
    h_p, m_p, s_p = int(t_seg // 3600), int((t_seg % 3600) // 60), int(t_seg % 60)
    t_s_seg, q_pico_s = pico_exato(df_final_sint, coluna, "tempo (min)")
    h_s, m_s, s_s = int(t_s_seg // 3600), int((t_s_seg % 3600) // 60), int(t_s_seg % 60)

    q_lim = capacidades_por_secao[sec_num]

    df_sec_risco = montar_features_rf(
        1,
        np.array([pico_chuva]),
        np.array([q_pico]),
        np.array([acum_24h]),
        np.array([1.5]),
    )
    probs_sec = rf_model.predict_proba(df_sec_risco)
    risco_sec_ia = float(np.sum(probs_sec[:, 1:], axis=1)[0] * 100.0)

    tempo_alerta_min = t_seg / 60.0
    if q_pico > q_lim or risco_sec_ia >= 70.0:
        acao = f"🚨 EVACUAR EM {int(tempo_alerta_min)} MIN" if tempo_alerta_min <= 120 else "🔴 ALERTA VERMELHO"
    elif q_pico > q_lim * 0.8 or risco_sec_ia >= 40.0:
        acao = "🟡 MONITORAMENTO TÁTICO"
    else:
        acao = "🟢 MARGEM SEGURA"

    print(f" | SEC {sec_num:02d} | {q_lim:>4.1f} m³/s | {q_pico:>5.1f} m³/s | {h_p:02d}h {m_p:02d}m {s_p:02d}s | {risco_sec_ia:>6.1f} % | TR-{TR_REFERENCIA:<2}: {q_pico_s:>5.1f} | {h_s:02d}h {m_s:02d}m {s_s:02d}s | {acao:<26} |")

runtime_total_j = round(time.perf_counter() - T_INICIO_JOLTEON, 2)
print("=" * 140)
print(f" [D] MATRIZ DE RISCO TERRITORIAL — RISING LIMB ({hora_t1_str}) vs. PEAK ARRIVAL ({hora_t2_str})")
print(f" | 🟢 Class 0 (Safe / Dry)        | Rise: {st_rise['c0_km2']:>6.2f} km² ({st_rise['p0']:>5.1f}%) | Peak: {st_peak['c0_km2']:>6.2f} km² ({st_peak['p0']:>5.1f}%) |")
print(f" | 🟠 Class 1 (Pluvial Flooding)  | Rise: {st_rise['c1_km2']:>6.2f} km² ({st_rise['p1']:>5.1f}%) | Peak: {st_peak['c1_km2']:>6.2f} km² ({st_peak['p1']:>5.1f}%) |")
print(f" | 🔴 Class 2 (Fluvial Overbank)  | Rise: {st_rise['c2_km2']:>6.2f} km² ({st_rise['p2']:>5.1f}%) | Peak: {st_peak['c2_km2']:>6.2f} km² ({st_peak['p2']:>5.1f}%) |")
print(f" | 🟣 Class 3 (Compound Overlap)  | Rise: {st_rise['c3_km2']:>6.2f} km² ({st_rise['p3']:>5.1f}%) | Peak: {st_peak['c3_km2']:>6.2f} km² ({st_peak['p3']:>5.1f}%) |")
print(f" | 📌 TOTAL MAPPED BASIN AREA     | {area_total_km2:>6.2f} km² ({total_pontos} pts) | Inferência/passo: {runtime_t2:.3f} s | Total: {runtime_total_j:.2f} s |")
print("=" * 140 + "\n")

abrir_html(caminho_fig1)
abrir_html(caminho_fig2)
if HAS_FOLIUM:
    abrir_html(web_01_dyn)
    abrir_html(web_02_comp)