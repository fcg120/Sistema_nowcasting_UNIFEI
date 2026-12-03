import os
import sys
import json
import time
import unicodedata
import joblib
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from shapely.geometry import Point
from scipy.spatial import distance
from scipy.interpolate import Rbf, NearestNDInterpolator
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    mean_squared_error,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
    brier_score_loss,
)
from numba import njit

warnings.filterwarnings("ignore")
T_INICIO_GLOBAL = time.perf_counter()

# ==========================================================
# 0. CONFIGURAÇÕES E CAMINHOS
# ==========================================================
# Raiz dos dados: pasta "dados/" ao lado deste script (ver dados/README.md).
# Pode ser sobrescrita pela variável de ambiente NOWCASTING_DADOS_DIR.
BASE_DIR = os.environ.get(
    "NOWCASTING_DADOS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dados"),
)
ARQUIVO_OCORRENCIAS = os.path.join(BASE_DIR, "sisguarda/PONTOS_BACIA_E_MARGEM.csv")
pasta_estacoes = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/RF/treinamento")
arquivo_estacoes = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/estacoes.xlsx")
arquivo_bacia = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/SHP/HIDROGRAFIA/HIDROGRAFIA_BACIA_A.shp")
pasta_saida = os.path.join(BASE_DIR, "05-saida_eevee")
pasta_artigo = os.path.join(pasta_saida, "FIGURAS_TABELAS_ARTIGO")
CAMINHO_RASTER_HAND = os.path.join(BASE_DIR, "03-ENTRADA_J0LT30N/RF/HAND/limiar+hand.tif")

os.makedirs(pasta_saida, exist_ok=True)
os.makedirs(pasta_artigo, exist_ok=True)

NOME_ARQUIVO_EXUTORIO = "prado_velho_puc.xlsx"

# PARÂMETROS FÍSICOS DA SUB-BACIA DE CONTROLE (PRADO VELHO) E DO RIO
CRS_PADRAO = "EPSG:31982"
AREA_BACIA_KM2 = 43.2697
COMPRIMENTO_RIO_M = 12768.5
DESNIVEL_RIO_M = 55.0
CN_PADRAO = 87.0          # AMC II ponderado (usado exclusivamente no motor físico SCS-CN)
N_URBANO = 0.0641         # Macro-rugosidade efetiva (s/m^1/3)
LARGURA_EQUIV_M = 15.0    # Largura equivalente nominal do canal (m)
ALTURA_BANCO_M = 4.0      # Profundidade de calha plena / limiar HAND fluvial (m)
N_SECOES_FINAL = 10       # 10 sub-trechos (dx = 1.277 m)

# PARÂMETROS DE RECESSÃO LENTA (INTERFLOW/BASEFLOW) E PESO SINTÉTICO
Q_BASE_ESTIAGEM_M3S = 0.85
TAU_SUB_HORAS = 144.0     # Constante de recessão do reservatório linear lento (6 dias)
ALPHA_SUB_PADRAO = 0.78   # Fração da parcela infiltrada (P - Pe) que alimenta o escoamento subsuperficial
PESO_AMOSTRA_OBS = 1.00
PESO_AMOSTRA_SINT = 0.30

decliv_s0 = max(DESNIVEL_RIO_M / COMPRIMENTO_RIO_M, 0.001)
A_calha = LARGURA_EQUIV_M * ALTURA_BANCO_M
P_calha = LARGURA_EQUIV_M + 2.0 * ALTURA_BANCO_M
Q_CAP_REF = (1.0 / N_URBANO) * A_calha * ((A_calha / P_calha) ** (2.0 / 3.0)) * np.sqrt(decliv_s0)


def log_inicio(msg):
    print(f"\n[INÍCIO] {msg}...")


def log_sucesso(msg):
    print(f"[SUCESSO] {msg}")


def log_alerta(msg):
    print(f"\033[93m[ALERTA] {msg}\033[0m")


def normalizar_texto(txt):
    if txt is None or (isinstance(txt, float) and np.isnan(txt)):
        return ""
    s = unicodedata.normalize("NFKD", str(txt)).encode("ASCII", "ignore").decode("ASCII")
    return s.strip().upper()


print("\n" + "█" * 88)
print(" EEVEE v9 | Extreme Event and Runoff Variable Extractor (Frontiers R1/R2 Revision) ")
print("█" * 88)

# ==========================================================
# 1. LEITURA, LIMPEZA E INVENTÁRIO DAS ESTAÇÕES
# ==========================================================
t0_etapa = time.perf_counter()
log_inicio("Sincronizando estações pluviométricas e série de controle")

lista_chuva = []
estacoes_diarias = set()

print(f"\n| {'NOME DA ESTAÇÃO':<32} | {'REGISTROS (Hrs)':<21} | {'STATUS':<15} |")
print("-" * 77)

arquivos = [f for f in os.listdir(pasta_estacoes) if f.endswith(".xlsx") and not f.startswith("~$")]

for arq in sorted(arquivos):
    if arq == NOME_ARQUIVO_EXUTORIO:
        continue
    try:
        df = pd.read_excel(os.path.join(pasta_estacoes, arq))
        df.columns = [c.strip().lower() for c in df.columns]
        c_data = next((c for c in df.columns if "data" in c), None)
        c_chuva = next((c for c in df.columns if "chuva" in c or "mm" in c), None)

        if c_data and c_chuva:
            dt_raw = pd.to_datetime(df[c_data], dayfirst=True, errors="coerce")
            df["data"] = dt_raw.dt.floor("h")
            df = df.dropna(subset=["data"]).rename(columns={c_chuva: "chuva"})
            df["chuva"] = pd.to_numeric(df["chuva"].astype(str).str.replace(",", "."), errors="coerce")
            df = df.dropna(subset=["chuva"])
            nome_estacao = os.path.splitext(arq)[0].upper()
            df["estacao"] = nome_estacao

            frac_meia_noite = (df["data"].dt.hour == 0).mean() if len(df) > 0 else 0.0
            if frac_meia_noite > 0.98 and len(df) > 30:
                estacoes_diarias.add(nome_estacao)
                tag_status = "Lida (Diária)"
            else:
                tag_status = "Lida (Horária)"

            lista_chuva.append(df[["data", "estacao", "chuva"]])
            print(f"| {nome_estacao:<32} | {len(df):<21} | {tag_status:<15} |")
    except Exception:
        print(f"| {arq:<32} | {'0':<21} | {'ERRO':<15} |")

df_exutorio = None
try:
    df_ex_raw = pd.read_excel(os.path.join(pasta_estacoes, NOME_ARQUIVO_EXUTORIO))
    df_ex_raw.columns = [c.strip().lower() for c in df_ex_raw.columns]
    c_q = next(c for c in df_ex_raw.columns if "vazao" in c or "q" in c)
    df_ex_raw[c_q] = pd.to_numeric(df_ex_raw[c_q].astype(str).str.replace(",", "."), errors="coerce")
    df_exutorio = df_ex_raw[["data", c_q]].copy().rename(columns={c_q: "Q_Real_Dia"})
    df_exutorio["dia"] = pd.to_datetime(df_exutorio["data"]).dt.floor("D")
    df_exutorio = df_exutorio.dropna()
    print(f"| {'PRADO VELHO (CONTROLE)':<32} | {len(df_exutorio):<21} | {'FLÚVIO (OK)':<15} |")
except Exception as e:
    sys.exit(f"[ERRO CRÍTICO] Falha ao carregar Prado Velho: {e}")

print("-" * 77)

df_raw = pd.concat(lista_chuva, ignore_index=True)
inicio_chuva = df_raw["data"].min().floor("D")
fim_chuva = df_raw["data"].max().floor("D")
df_exutorio = df_exutorio[(df_exutorio["dia"] >= inicio_chuva) & (df_exutorio["dia"] <= fim_chuva)].copy()

df_pivot = df_raw.pivot_table(index="data", columns="estacao", values="chuva", aggfunc="sum")
df_pivot = df_pivot.resample("h").sum(min_count=1)

cols_horarias = [c for c in df_pivot.columns if c not in estacoes_diarias]
perfil_fallback = np.zeros(24, dtype=float)
perfil_fallback[13:21] = np.array([0.05, 0.14, 0.26, 0.11, 0.22, 0.12, 0.06, 0.04])

perfis_reais = []
if cols_horarias:
    serie_ref_h = df_pivot[cols_horarias].mean(axis=1, skipna=True).fillna(0.0)
    dias_ref = serie_ref_h.index.floor("D")
    totais_ref = serie_ref_h.groupby(dias_ref).sum()
    for d_t in totais_ref[totais_ref >= 20.0].index:
        bloco = serie_ref_h.loc[d_t : d_t + pd.Timedelta(hours=23)]
        if len(bloco) == 24 and bloco.sum() > 0:
            perfis_reais.append((bloco.values / bloco.sum()).astype(float))

if not perfis_reais:
    perfis_reais = [perfil_fallback]
perfis_reais = np.asarray(perfis_reais, dtype=float)

if estacoes_diarias:
    dias_idx = df_pivot.index.floor("D")
    perfil_ref = (
        df_pivot[cols_horarias].mean(axis=1, skipna=True).fillna(0.0)
        if cols_horarias
        else pd.Series(0.0, index=df_pivot.index)
    )
    soma_ref_dia = perfil_ref.groupby(dias_idx).transform("sum")
    dia_num = np.abs(dias_idx.asi8 // 86_400_000_000_000)
    prof_idx = dia_num % len(perfis_reais)
    pesos_reais = perfis_reais[prof_idx, df_pivot.index.hour.values]

    for est_d in estacoes_diarias:
        if est_d not in df_pivot.columns:
            continue
        serie_d = df_pivot[est_d]
        if (serie_d > 0).sum() == 0:
            continue
        dias_medidos = serie_d.dropna().index.floor("D").unique()
        mask_medidos = dias_idx.isin(dias_medidos)
        totais_dia = serie_d.groupby(dias_idx).transform("sum")
        nova_serie = serie_d.copy()
        nova_serie.loc[mask_medidos] = 0.0

        mask_com_ref = mask_medidos & (totais_dia > 0) & (soma_ref_dia > 0)
        nova_serie.loc[mask_com_ref] = totais_dia.loc[mask_com_ref] * (
            perfil_ref.loc[mask_com_ref] / soma_ref_dia.loc[mask_com_ref]
        )

        mask_sem_ref = mask_medidos & (totais_dia > 0) & (soma_ref_dia == 0)
        if mask_sem_ref.any():
            nova_serie.loc[mask_sem_ref] = totais_dia.loc[mask_sem_ref].values * pesos_reais[mask_sem_ref.values]

        df_pivot[est_d] = nova_serie

log_sucesso(f"Séries sincronizadas em {len(df_pivot)} horas ({time.perf_counter() - t0_etapa:.2f} s).")

# ==========================================================
# 2. VALIDAÇÃO CRUZADA ESPACIAL (LOOCV) E FIGURA 5 (400 DPI)
# ==========================================================
log_inicio("Executando Leave-One-Station-Out Cross-Validation (LOOCV) em eventos convectivos")

gdf_est_df = pd.read_excel(arquivo_estacoes)
gdf_est = gpd.GeoDataFrame(
    gdf_est_df,
    geometry=gpd.points_from_xy(gdf_est_df["x_utm"], gdf_est_df["y_utm"]),
    crs=CRS_PADRAO,
)
bacia = gpd.read_file(arquivo_bacia)
if bacia.crs != CRS_PADRAO:
    bacia = bacia.to_crs(CRS_PADRAO)

est_list = df_pivot.columns.tolist()
lookup = (
    gdf_est.assign(_key=gdf_est["nome_estacao"].str.strip().str.upper())
    .drop_duplicates("_key")
    .set_index("_key")
)
clean_est = [str(e).strip().upper() for e in est_list]
faltando = [e for e in clean_est if e not in lookup.index]
if faltando:
    raise ValueError(f"Estações não encontradas em estacoes.xlsx: {faltando}")

matched = lookup.loc[clean_est]
coords = np.column_stack([matched.geometry.x.to_numpy(), matched.geometry.y.to_numpy()])
centro = [float(bacia.geometry.unary_union.centroid.x), float(bacia.geometry.unary_union.centroid.y)]

eval_h_vals = df_pivot.values
mask_conv = np.nanmax(eval_h_vals, axis=1) >= 5.0
eval_conv = eval_h_vals[mask_conv]

loocv_obs = []
loocv_preds = {
    "Thiessen Polygons": [],
    "Thin-Plate Splines": [],
    "IDW (p = 1)": [],
    "IDW (p = 2)": [],
    "IDW (p = 3)": [],
}

for i in range(len(est_list)):
    outras = [j for j in range(len(est_list)) if j != i]
    if not outras:
        continue
    c_outras_all = coords[outras]
    dist_all = distance.cdist([coords[i]], c_outras_all)[0]

    for row_vals in eval_conv:
        val_real = row_vals[i]
        if np.isnan(val_real):
            continue
        ch_all = row_vals[outras]
        v_mask = ~np.isnan(ch_all)
        if v_mask.sum() < 2:
            continue
        ch = ch_all[v_mask]
        c_o = c_outras_all[v_mask]
        d_o = dist_all[v_mask]

        loocv_obs.append(float(val_real))
        loocv_preds["Thiessen Polygons"].append(float(ch[np.argmin(d_o)]))

        for p_exp, nome_m in [(1, "IDW (p = 1)"), (2, "IDW (p = 2)"), (3, "IDW (p = 3)")]:
            w = 1.0 / (d_o ** p_exp + 1e-6)
            loocv_preds[nome_m].append(float(np.sum(ch * w) / np.sum(w)))

        if len(ch) >= 3:
            try:
                pred_sp = float(Rbf(c_o[:, 0], c_o[:, 1], ch, function="thin_plate")(coords[i][0], coords[i][1]))
                loocv_preds["Thin-Plate Splines"].append(max(0.0, pred_sp))
            except Exception:
                loocv_preds["Thin-Plate Splines"].append(float(np.mean(ch)))
        else:
            loocv_preds["Thin-Plate Splines"].append(float(np.mean(ch)))

linhas_loocv = []
for metodo, preds in loocv_preds.items():
    rmse_val = float(np.sqrt(mean_squared_error(loocv_obs, preds)))
    mae_val = float(np.mean(np.abs(np.array(loocv_obs) - np.array(preds))))
    linhas_loocv.append(
        {"Method": metodo, "N_Hourly_Obs": len(loocv_obs), "RMSE_mm_h": round(rmse_val, 3), "MAE_mm_h": round(mae_val, 3)}
    )

df_loocv = pd.DataFrame(linhas_loocv).sort_values("RMSE_mm_h").reset_index(drop=True)
df_loocv.to_csv(os.path.join(pasta_artigo, "Tabela_LOOCV_Interpolacao.csv"), index=False)
df_loocv.to_latex(
    os.path.join(pasta_artigo, "Tabela_LOOCV_Interpolacao.tex"),
    index=False,
    float_format="%.3f",
    caption="Leave-one-station-out cross-validation (LOOCV) errors across convective storm hours.",
    label="tab:loocv_interpolation",
)
print("\n[AUDITORIA LOOCV INTERPOLAÇÃO ESPACIAL]")
print(df_loocv.to_string(index=False))

df_loocv_idw = df_loocv[df_loocv["Method"].str.startswith("IDW")].reset_index(drop=True)
melhor_idw_nome = str(df_loocv_idw.loc[0, "Method"])
p_idw_oficial = int(melhor_idw_nome.split("=")[1].replace(")", "").strip())
log_sucesso(
    f"Interpolador oficial alinhado ao vencedor da LOOCV: {melhor_idw_nome} "
    f"(RMSE = {df_loocv_idw.loc[0, 'RMSE_mm_h']:.3f} mm/h)"
)

mat_chuva = df_pivot[est_list].values
valid_mat = ~np.isnan(mat_chuva)
mat_clean = np.where(valid_mat, mat_chuva, 0.0)
dist_c = distance.cdist([centro], coords)[0]
pesos_est_idw = 1.0 / (dist_c ** p_idw_oficial + 1e-6)

pesos_mat = valid_mat * pesos_est_idw[None, :]
soma_pesos = pesos_mat.sum(axis=1)
chuva_bacia = np.divide(
    (mat_clean * pesos_mat).sum(axis=1),
    soma_pesos,
    out=np.zeros(len(mat_chuva), dtype=float),
    where=soma_pesos > 0,
)
chuva_bacia = np.where(mat_clean.sum(axis=1) < 0.05, 0.0, chuva_bacia)
df_bacia = pd.DataFrame({"chuva_1h_mm": chuva_bacia}, index=df_pivot.index)

# --- FIGURA 5 (400 DPI) ---
data_diag_fig5 = pd.Timestamp("2015-10-09")
df_diario = df_pivot.resample("D").sum(min_count=1)
if data_diag_fig5 not in df_diario.index or df_diario.loc[data_diag_fig5].max() <= 0:
    est_ativas_d = (df_diario.fillna(0) >= 5.0).sum(axis=1)
    data_diag_fig5 = (df_diario.fillna(0).sum(axis=1) * (est_ativas_d ** 3)).idxmax()

serie_diag = df_diario.loc[data_diag_fig5]
mask_op_diag = serie_diag.notna().values
coords_diag = coords[mask_op_diag]
vals_diag = serie_diag.values[mask_op_diag].astype(float)
nomes_diag = [est_list[idx] for idx in np.where(mask_op_diag)[0]]

minx_g, maxx_g = bacia.total_bounds[0] - 4500, bacia.total_bounds[2] + 4800
miny_g, maxy_g = bacia.total_bounds[1] - 3000, bacia.total_bounds[3] + 3400
gx, gy = np.meshgrid(np.linspace(minx_g, maxx_g, 300), np.linspace(miny_g, maxy_g, 300))
pts_grid = np.column_stack([gx.ravel(), gy.ravel()])

grid_thi = NearestNDInterpolator(coords_diag, vals_diag)(gx, gy)
dist_grid = distance.cdist(pts_grid, coords_diag)
w_idw_grid = 1.0 / (dist_grid ** p_idw_oficial + 1e-6)
grid_idw = (np.sum(w_idw_grid * vals_diag[None, :], axis=1) / np.sum(w_idw_grid, axis=1)).reshape(gx.shape)

try:
    grid_spl = np.clip(
        Rbf(coords_diag[:, 0], coords_diag[:, 1], vals_diag, function="thin_plate")(gx, gy),
        0.0,
        vals_diag.max() * 1.05,
    )
except Exception:
    grid_spl = grid_idw.copy()

cmap_pastel_chuva = LinearSegmentedColormap.from_list(
    "pastel_rainfall",
    ["#FCFBF7", "#E4F3EF", "#C3E4ED", "#9BC7E3", "#76A5D1"],
    N=256,
)

NOMES_LIMPOS_ESTACOES = {
    "CEMADEN_ALMIRANTE_TAMANDARE": "CEMADEN Alm. Tamandaré",
    "CEMADEN_PILARZINHO": "CEMADEN Pilarzinho",
    "CEMADEN_BOA_VISTA": "CEMADEN Boa Vista",
    "IAT_CURITIBA": "IAT Curitiba",
    "CURITIBA_INMET": "INMET Curitiba",
}

OFFSETS_ESTACOES = {
    "CEMADEN_ALMIRANTE_TAMANDARE": ((0, 10), "center", "bottom"),
    "CEMADEN_PILARZINHO": ((-12, 3), "right", "center"),
    "CEMADEN_BOA_VISTA": ((12, -2), "left", "center"),
    "IAT_CURITIBA": ((12, 4), "left", "center"),
    "CURITIBA_INMET": ((-12, -5), "right", "top"),
}

titulo_painel_c = (
    "(C) Linear-Decay IDW (p = 1)"
    if p_idw_oficial == 1
    else f"(C) Inverse-Distance Weighting (p = {p_idw_oficial})"
)

fig5, axes5 = plt.subplots(1, 3, figsize=(16.2, 5.6), sharex=True, sharey=True)
vmax_f5 = max(float(vals_diag.max()), 1.0)
niveis_isolines = np.arange(15, np.ceil(vmax_f5 / 5.0) * 5.0 + 1, 5.0)

paineis_f5 = [
    ("(A) Thiessen Polygons", grid_thi, False),
    ("(B) Thin-Plate Splines", grid_spl, True),
    (titulo_painel_c, grid_idw, True),
]

for ax_idx, (titulo_p, z_grid, plot_contours) in enumerate(paineis_f5):
    ax = axes5[ax_idx]
    im5 = ax.pcolormesh(gx, gy, z_grid, shading="auto", cmap=cmap_pastel_chuva, vmin=0.0, vmax=vmax_f5)

    if plot_contours:
        cs = ax.contour(
            gx, gy, z_grid, levels=niveis_isolines,
            colors="#334155", linewidths=0.75, linestyles=":", alpha=0.55, zorder=3,
        )
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%d mm")

    bacia.boundary.plot(ax=ax, color="#1E293B", linewidth=1.7, zorder=4)

    ax.scatter(
        coords_diag[:, 0], coords_diag[:, 1], c=vals_diag,
        cmap=cmap_pastel_chuva, vmin=0.0, vmax=vmax_f5,
        s=72, edgecolors="#1E293B", linewidths=1.3, zorder=5,
    )

    for nome_st, x_st, y_st, v_st in zip(nomes_diag, coords_diag[:, 0], coords_diag[:, 1], vals_diag):
        chave_st = nome_st.strip().upper()
        nome_exib = NOMES_LIMPOS_ESTACOES.get(chave_st, nome_st.replace("_", " ").title())
        offset_xy, ha_align, va_align = OFFSETS_ESTACOES.get(chave_st, ((0, 8), "center", "bottom"))

        ax.annotate(
            f"{nome_exib}\n({v_st:.1f} mm)",
            xy=(x_st, y_st), xytext=offset_xy, textcoords="offset points",
            ha=ha_align, va=va_align, fontsize=7.6, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.92, edgecolor="#94A3B8", lw=0.7),
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.8, shrinkA=0, shrinkB=3),
            zorder=6,
        )

    ax.set_title(titulo_p, fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    ax.set_xlabel("Easting UTM 22S (m)", fontsize=10, fontweight="bold", labelpad=6)
    if ax_idx == 0:
        ax.set_ylabel("Northing UTM 22S (m)", fontsize=10, fontweight="bold", labelpad=6)
    leg_bacia = [Line2D([0], [0], color="#1E293B", lw=1.7, label="Rio Belém Watershed")]
    ax.legend(handles=leg_bacia, loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9)

    ax.xaxis.set_major_locator(ticker.MultipleLocator(4000))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(4000))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda val, _: f"{int(val)}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda val, _: f"{int(val)}"))
    ax.tick_params(axis="both", labelsize=8.5)
    ax.grid(True, linestyle="--", color="#64748B", alpha=0.22)

cbar5 = fig5.colorbar(im5, ax=axes5.ravel().tolist(), fraction=0.020, pad=0.025)
cbar5.set_label(f"Accumulated Storm Rainfall — {data_diag_fig5.strftime('%Y-%m-%d')} (mm)", fontsize=10.5, fontweight="bold")
cbar5.ax.tick_params(labelsize=9)

fig5.savefig(os.path.join(pasta_artigo, "Fig5_Spatial_Rainfall_Interpolation.png"), dpi=400, bbox_inches="tight")
plt.close(fig5)
log_sucesso("Figura 5 (400 DPI) gerada com IDW (p = 1), paleta pastel e rótulos livres de sobreposição.")

# ==========================================================
# 3. MOTOR FÍSICO: SCS-CN (HUS) + RECESSÃO LENTA + MUSKINGUM-CUNGE
# ==========================================================
log_inicio("Executando transformação SCS-CN, recessão lenta (interflow/baseflow) e propagação Muskingum-Cunge")


def gerar_hidrograma_scscn(
    chuva_mm_h,
    cn_val=87.0,
    q_base=Q_BASE_ESTIAGEM_M3S,
    alpha_sub=ALPHA_SUB_PADRAO,
    tau_sub_h=TAU_SUB_HORAS,
):
    n = len(chuva_mm_h)
    s_ret = (25400.0 / float(cn_val)) - 254.0
    ia = 0.2 * s_ret

    pe_inc = np.zeros(n, dtype=float)
    p_acum = 0.0
    pe_prev = 0.0
    horas_secas = 0

    for t in range(n):
        p_t = max(0.0, float(chuva_mm_h[t]))
        if p_t < 0.2:
            horas_secas += 1
            if horas_secas >= 6:
                p_acum = 0.0
                pe_prev = 0.0
        else:
            horas_secas = 0

        p_acum += p_t
        if p_acum > ia:
            pe_curr = ((p_acum - ia) ** 2) / (p_acum - ia + s_ret)
        else:
            pe_curr = 0.0
        pe_inc[t] = max(0.0, pe_curr - pe_prev)
        pe_prev = pe_curr

    tc_h = 1.82
    tp_h = 0.5 * 1.0 + 0.6 * tc_h
    qp_unit = (0.208 * AREA_BACIA_KM2) / tp_h
    t_hu = np.arange(0, 12, dtype=float)
    ratio_t = t_hu / tp_h
    hu_ordinates = qp_unit * np.exp(-2.2 * (ratio_t - 1.0) ** 2)
    hu_ordinates[0] = 0.0
    vol_alvo = (AREA_BACIA_KM2 * 1e6 * 1e-3) / 3600.0
    if hu_ordinates.sum() > 0:
        hu_ordinates = hu_ordinates * (vol_alvo / hu_ordinates.sum())

    q_direto = np.convolve(pe_inc, hu_ordinates)[:n]

    k_sub = 1.0 / max(float(tau_sub_h), 1.0)
    s_sub = 0.0
    q_sub_m3s = np.zeros(n, dtype=float)
    for t in range(n):
        p_t = max(0.0, float(chuva_mm_h[t]))
        infiltracao_mm = max(0.0, p_t - pe_inc[t])
        s_sub += float(alpha_sub) * infiltracao_mm
        out_mm = k_sub * s_sub
        s_sub = max(0.0, s_sub - out_mm)
        q_sub_m3s[t] = out_mm * vol_alvo

    q_base_total = q_sub_m3s + float(q_base)
    return pe_inc, q_direto + q_base_total, q_base_total


@njit
def propagar_onda_substeps(I, c1, c2, c3, n_sub):
    n = len(I)
    O = np.zeros(n, dtype=np.float64)
    if n == 0:
        return O
    O_sub_prev = I[0]
    I_sub_prev = I[0]
    O[0] = I[0]
    for t in range(1, n):
        i0 = I[t - 1]
        i1 = I[t]
        soma_o = 0.0
        for s in range(1, n_sub + 1):
            frac = s / n_sub
            i_curr = i0 + (i1 - i0) * frac
            val = c1 * i_curr + c2 * I_sub_prev + c3 * O_sub_prev
            if val < 0.0:
                val = 0.0
            I_sub_prev = i_curr
            O_sub_prev = val
            soma_o += val
        O[t] = soma_o / n_sub
    return O


def rotear_muskingum_cunge(inflow_total, n_equiv=N_URBANO, b_equiv=LARGURA_EQUIV_M, n_secoes=N_SECOES_FINAL):
    dx = COMPRIMENTO_RIO_M / n_secoes
    dt_hora = 3600.0
    rh_bank = (b_equiv * ALTURA_BANCO_M) / (b_equiv + 2.0 * ALTURA_BANCO_M)
    c_wave = (5.0 / 3.0) * (1.0 / n_equiv) * (rh_bank ** (2.0 / 3.0)) * np.sqrt(decliv_s0)
    K_sec = dx / c_wave
    v_ref = (3.0 / 5.0) * c_wave
    X_w = max(0.05, min(0.45, 0.5 * (1.0 - (ALTURA_BANCO_M * v_ref) / (c_wave * decliv_s0 * dx))))

    n_sub = max(6, int(np.ceil(dt_hora / (2.0 * K_sec * (1.0 - X_w)))))
    dt_sub = dt_hora / n_sub
    den = 2.0 * K_sec * (1.0 - X_w) + dt_sub
    c1 = (dt_sub - 2.0 * K_sec * X_w) / den
    c2 = (dt_sub + 2.0 * K_sec * X_w) / den
    c3 = (2.0 * K_sec * (1.0 - X_w) - dt_sub) / den

    inflow_head = 0.30 * inflow_total
    inflow_lat = (0.70 / n_secoes) * inflow_total

    ondas = [inflow_head.copy()]
    for _ in range(n_secoes):
        O_sec = propagar_onda_substeps(ondas[-1] + inflow_lat, c1, c2, c3, n_sub)
        ondas.append(O_sec)

    diag_hidraulica = {
        "dx_m": dx,
        "dt_sub_s": dt_sub,
        "c_wave_m_s": c_wave,
        "K_sec": K_sec,
        "X_weight": X_w,
        "Courant_Cr": (c_wave * dt_sub) / dx,
        "C1": c1,
        "C2": c2,
        "C3": c3,
    }
    return ondas, diag_hidraulica


vazao_base_min = Q_BASE_ESTIAGEM_M3S
alpha_sub_cal = ALPHA_SUB_PADRAO
q_obs_dia = df_exutorio.groupby("dia")["Q_Real_Dia"].mean()

if not q_obs_dia.empty:
    _, inf_piloto, _ = gerar_hidrograma_scscn(
        df_bacia["chuva_1h_mm"].values,
        cn_val=CN_PADRAO,
        q_base=vazao_base_min,
        alpha_sub=ALPHA_SUB_PADRAO,
        tau_sub_h=TAU_SUB_HORAS,
    )
    ondas_piloto, _ = rotear_muskingum_cunge(inf_piloto)
    q_sim_piloto_dia = pd.Series(ondas_piloto[-1], index=df_bacia.index.floor("D")).groupby(level=0).mean()
    df_piloto = pd.merge(q_obs_dia, q_sim_piloto_dia.rename("Q_Sim"), left_index=True, right_index=True).dropna()
    if not df_piloto.empty:
        exc_obs = max(float(df_piloto["Q_Real_Dia"].mean()) - vazao_base_min, 0.05)
        exc_sim = max(float(df_piloto["Q_Sim"].mean()) - vazao_base_min, 0.05)
        alpha_sub_cal = float(np.clip(ALPHA_SUB_PADRAO * (exc_obs / exc_sim), 0.45, 0.95))

pe_serie, inflow_serie, q_base_lenta_serie = gerar_hidrograma_scscn(
    df_bacia["chuva_1h_mm"].values,
    cn_val=CN_PADRAO,
    q_base=vazao_base_min,
    alpha_sub=alpha_sub_cal,
    tau_sub_h=TAU_SUB_HORAS,
)
ondas_finais, diag_mc = rotear_muskingum_cunge(inflow_serie)

df_base = df_bacia.reset_index().rename(columns={"index": "data"}).copy()
df_base["dia"] = df_base["data"].dt.floor("D")
df_base["pe_mm"] = pe_serie
df_base["Q_Base_Lenta"] = q_base_lenta_serie
df_base["Q_Inflow_Total"] = inflow_serie
df_base["Q_Nascente"] = ondas_finais[0]
df_base["Q_Meio"] = ondas_finais[N_SECOES_FINAL // 2]
df_base["Q_Muskingum_Sim"] = ondas_finais[-1]

df_base["P24h_ant"] = df_base["chuva_1h_mm"].rolling(24, min_periods=1).sum().shift(1).fillna(0.0)
df_base["acum_24h"] = df_base["chuva_1h_mm"].rolling(24, min_periods=1).sum().fillna(0.0)

chuva_arr = df_base["chuva_1h_mm"].values
api_5d = np.zeros(len(chuva_arr), dtype=float)
k_decay_h = 0.85 ** (1.0 / 24.0)
for t in range(1, len(chuva_arr)):
    api_5d[t] = k_decay_h * api_5d[t - 1] + chuva_arr[t - 1]
df_base["API_5d"] = api_5d

picos_base_cn87 = df_base.groupby("dia")["Q_Muskingum_Sim"].max()
dias_top_cn = picos_base_cn87.sort_values(ascending=False).head(15).index
linhas_sens_cn = []
for cn_teste in [82.0, 87.0, 92.0]:
    _, inf_t, _ = gerar_hidrograma_scscn(
        df_bacia["chuva_1h_mm"].values,
        cn_val=cn_teste,
        q_base=vazao_base_min,
        alpha_sub=alpha_sub_cal,
        tau_sub_h=TAU_SUB_HORAS,
    )
    ondas_t, _ = rotear_muskingum_cunge(inf_t)
    s_t = pd.Series(ondas_t[-1], index=df_base["dia"]).groupby(level=0).max().loc[dias_top_cn]
    var_pct = ((s_t - picos_base_cn87.loc[dias_top_cn]) / picos_base_cn87.loc[dias_top_cn] * 100.0).mean()
    linhas_sens_cn.append(
        {
            "CN_Value": cn_teste,
            "Mean_Peak_Q_m3s": round(float(s_t.mean()), 2),
            "Max_Peak_Q_m3s": round(float(s_t.max()), 2),
            "Mean_Peak_Shift_pct": round(float(var_pct), 2),
        }
    )
df_sens_cn = pd.DataFrame(linhas_sens_cn)
df_sens_cn.to_csv(os.path.join(pasta_artigo, "Tabela_Sensibilidade_CN.csv"), index=False)
df_sens_cn.to_latex(
    os.path.join(pasta_artigo, "Tabela_Sensibilidade_CN.tex"),
    index=False,
    float_format="%.2f",
    caption="Sensitivity of simulated peak discharges to Curve Number perturbations (CN = 87 +/- 5).",
    label="tab:cn_sensitivity",
)

q_sim_dia = df_base.groupby("dia")["Q_Muskingum_Sim"].mean()
df_plaus = pd.merge(q_obs_dia, q_sim_dia, left_index=True, right_index=True).dropna()
q_especifica_max = float(df_base["Q_Muskingum_Sim"].max() / AREA_BACIA_KM2)

print("\n[AUDITORIA FÍSICA, RECESSÃO LENTA E SENSIBILIDADE CN]")
print(df_sens_cn.to_string(index=False))
print(
    f"Recessão lenta: Q_base_min = {vazao_base_min:.2f} m³/s | tau_sub = {TAU_SUB_HORAS:.0f} h | alpha_sub = {alpha_sub_cal:.3f}"
)
print(
    f"Vazão de pico máx. simulada: {df_base['Q_Muskingum_Sim'].max():.2f} m³/s | "
    f"Vazão específica: {q_especifica_max:.2f} m³/(s·km²)"
)
if not df_plaus.empty:
    print(
        f"Sobreposição Prado Velho (n={len(df_plaus)} dias): "
        f"Média Obs = {df_plaus['Q_Real_Dia'].mean():.2f} m³/s | "
        f"Média Sim = {df_plaus['Q_Muskingum_Sim'].mean():.2f} m³/s"
    )

# ==========================================================
# 4. FIGURAS 6 E 7 (400 DPI): HIETOGRAMAS/HIDROGRAMAS E PROPAGAÇÃO MC
# ==========================================================
_cand_eventos = df_base[df_base["Q_Muskingum_Sim"] > 5.0].groupby("dia")["Q_Muskingum_Sim"].max().sort_values(ascending=False)
dias_eventos_fig = []
for d_ev in _cand_eventos.index:
    if all(abs((d_ev - d_sel).days) >= 4 for d_sel in dias_eventos_fig):
        dias_eventos_fig.append(d_ev)
    if len(dias_eventos_fig) == 4:
        break
dias_eventos_fig = sorted(dias_eventos_fig)

fig6, axes6 = plt.subplots(len(dias_eventos_fig), 1, figsize=(11.5, 9.5))
if len(dias_eventos_fig) == 1:
    axes6 = [axes6]

for idx_e, d_ev in enumerate(dias_eventos_fig):
    ax_q = axes6[idx_e]
    jan = df_base[(df_base["data"] >= d_ev - pd.Timedelta(hours=8)) & (df_base["data"] <= d_ev + pd.Timedelta(hours=28))]
    ax_p = ax_q.twinx()

    ax_p.bar(jan["data"], jan["chuva_1h_mm"], width=0.035, color="#3b82f6", alpha=0.35, label="Total Rainfall (mm/h)")
    ax_p.bar(jan["data"], jan["pe_mm"], width=0.035, color="#1d4ed8", alpha=0.80, label="Excess Rainfall Pe (mm/h)")
    ax_p.set_ylim(max(jan["chuva_1h_mm"].max() * 2.8, 10.0), 0.0)
    ax_p.set_ylabel("Rainfall (mm/h)", fontsize=9.5, fontweight="bold", color="#1d4ed8")

    ax_q.plot(jan["data"], jan["Q_Inflow_Total"], color="#dc2626", lw=2.2, label="Total Inflow Hydrograph (m³/s)")
    ax_q.plot(jan["data"], jan["Q_Base_Lenta"], color="#0f766e", lw=1.4, linestyle="--", label="Baseflow + Slow Interflow (m³/s)")
    ax_q.fill_between(jan["data"], 0, jan["Q_Inflow_Total"], color="#dc2626", alpha=0.12)
    ax_q.set_ylim(0, max(jan["Q_Inflow_Total"].max() * 1.25, 10.0))
    ax_q.set_ylabel("Discharge (m³/s)", fontsize=9.5, fontweight="bold", color="#991b1b")
    ax_q.set_title(
        f"Storm Event ({d_ev.strftime('%Y-%m-%d')}) — Peak Inflow = {jan['Q_Inflow_Total'].max():.1f} m³/s",
        fontsize=10.5, fontweight="bold",
    )
    ax_q.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax_q.grid(True, linestyle="--", alpha=0.3)
    if idx_e == 0:
        lines1, labels1 = ax_q.get_legend_handles_labels()
        lines2, labels2 = ax_p.get_legend_handles_labels()
        ax_q.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.2)

axes6[-1].set_xlabel("Chronological Timestamp (UTC)", fontsize=10.5, fontweight="bold")
fig6.tight_layout()
fig6.savefig(os.path.join(pasta_artigo, "Fig6_Hyetograph_Hydrograph_SCSCN.png"), dpi=400, bbox_inches="tight")
plt.close(fig6)

fig7, axes7 = plt.subplots(len(dias_eventos_fig), 1, figsize=(11.5, 9.5))
if len(dias_eventos_fig) == 1:
    axes7 = [axes7]

for idx_e, d_ev in enumerate(dias_eventos_fig):
    ax7 = axes7[idx_e]
    jan = df_base[(df_base["data"] >= d_ev - pd.Timedelta(hours=8)) & (df_base["data"] <= d_ev + pd.Timedelta(hours=28))]
    ax7.plot(jan["data"], jan["Q_Inflow_Total"], color="#64748b", linestyle=":", lw=1.8, label="Total Lateral + Headwater Inflow")
    ax7.plot(jan["data"], jan["Q_Meio"], color="#059669", linestyle="--", lw=2.0, label="Mid-Reach Section (x = 6.38 km)")
    ax7.plot(jan["data"], jan["Q_Muskingum_Sim"], color="#1e3a8a", lw=2.5, label="Prado Velho Outlet (x = 12.77 km)")
    ax7.axhline(Q_CAP_REF, color="#b91c1c", linestyle="-.", lw=1.3, label=f"Bankfull Capacity Q_cap ({Q_CAP_REF:.1f} m³/s)")

    q_pk_out = jan["Q_Muskingum_Sim"].max()
    ax7.set_title(
        f"Event {d_ev.strftime('%Y-%m-%d')} — Routed Outlet Peak = {q_pk_out:.1f} m³/s (dx = 1,277 m, dt = 3,600 s)",
        fontsize=10.5, fontweight="bold",
    )
    ax7.set_ylabel("Discharge (m³/s)", fontsize=9.5, fontweight="bold")
    ax7.set_ylim(0, max(jan[["Q_Inflow_Total", "Q_Muskingum_Sim"]].max().max() * 1.25, Q_CAP_REF * 1.15))
    ax7.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax7.grid(True, linestyle="--", alpha=0.3)
    if idx_e == 0:
        ax7.legend(loc="upper right", fontsize=8.5, ncol=2)

axes7[-1].set_xlabel("Chronological Timestamp (UTC)", fontsize=10.5, fontweight="bold")
fig7.tight_layout()
fig7.savefig(os.path.join(pasta_artigo, "Fig7_Muskingum_Cunge_Propagation.png"), dpi=400, bbox_inches="tight")
plt.close(fig7)
log_sucesso("Figuras 6 e 7 (400 DPI) exportadas com recessão lenta e propagação hidrodinâmica consistentes.")

# ==========================================================
# 5. INTEGRAÇÃO RASTER HAND E CONSTRUÇÃO DO DATASET OBSERVADO vs. SINTÉTICO
# ==========================================================
def integrar_topografia_raster(df, caminho_tiff):
    if not os.path.exists(caminho_tiff):
        df["limiar_mapa"], df["hand_valor"] = 0.0, 10.0
        return df
    with rasterio.open(caminho_tiff) as src:
        coords_pts = [(x, y) for x, y in zip(df["x_utm"], df["y_utm"])]
        amostras = list(src.sample(coords_pts))
        limiares = np.array([float(v[0]) for v in amostras])
        hands_brutos = np.array([float(v[1]) for v in amostras])
        hands_validos = np.where((hands_brutos < 0) | (~np.isfinite(hands_brutos)), np.nan, hands_brutos)
        df["limiar_mapa"] = limiares
        df["hand_valor"] = pd.Series(hands_validos).fillna(15.0).values
    return df


def amostrar_pontos_na_bacia(bacia_gdf, n_pontos, rng):
    geom_uniao = bacia_gdf.geometry.unary_union
    b_minx, b_miny, b_maxx, b_maxy = geom_uniao.bounds
    xs_valid, ys_valid = [], []
    while len(xs_valid) < n_pontos:
        lote = max((n_pontos - len(xs_valid)) * 2, 64)
        cand_x = rng.uniform(b_minx, b_maxx, lote)
        cand_y = rng.uniform(b_miny, b_maxy, lote)
        pts = gpd.GeoSeries([Point(x, y) for x, y in zip(cand_x, cand_y)])
        dentro = pts.within(geom_uniao).values
        xs_valid.extend(cand_x[dentro].tolist())
        ys_valid.extend(cand_y[dentro].tolist())
    return np.array(xs_valid[:n_pontos]), np.array(ys_valid[:n_pontos])


rng_treino = np.random.default_rng(42)

df_oc = pd.read_csv(ARQUIVO_OCORRENCIAS, sep=";", encoding="latin1")
df_oc.columns = [c.strip().upper() for c in df_oc.columns]
df_oc["DATA_STR"] = df_oc["OCORRENCIA_DATA"].astype(str) + " " + df_oc["OCORRENCIA_HORA"].astype(str)
df_oc["data_h"] = pd.to_datetime(df_oc["DATA_STR"], dayfirst=True, errors="coerce").dt.floor("h")
df_oc = df_oc.dropna(subset=["data_h", "UTM_X_22S", "UTM_Y_22S"]).copy()

cols_excluidas_oc = {"OCORRENCIA_DATA", "OCORRENCIA_HORA", "DATA_STR", "DATA_H", "UTM_X_22S", "UTM_Y_22S"}
cols_texto_oc = [c for c in df_oc.columns if c not in cols_excluidas_oc]

amostras_obs = []
for _, row in df_oc.iterrows():
    mask = (df_base["data"] >= row["data_h"] - pd.Timedelta(hours=12)) & (
        df_base["data"] <= row["data_h"] + pd.Timedelta(hours=3)
    )
    if not mask.any():
        continue

    sub_b = df_base[mask]
    idx_closest = (sub_b["data"] - row["data_h"]).abs().idxmin()
    hora_evento = df_base.loc[idx_closest].copy()
    id_tempestade = f"STORM_{hora_evento['data'].strftime('%Y-%m-%d')}"

    q_evento_pico = float(sub_b["Q_Muskingum_Sim"].max())
    acum24_evento_max = float(sub_b["acum_24h"].max())

    txt_registro = " ".join(normalizar_texto(row[c]) for c in cols_texto_oc)
    flag_tipologia_fluvial = any(
        kw in txt_registro
        for kw in ["INUND", "FLUV", "TRANSBORD", "EXTRAVAS", "CHEIA", "MARGEM", "RIO BELEM", "CLASSE 2"]
    )
    if not flag_tipologia_fluvial:
        col_tipo_explicita = next(
            (c for c in cols_texto_oc if any(k in c for k in ["TIPO", "CLASSE", "NATUREZA", "SUBGRUPO"])),
            None,
        )
        if col_tipo_explicita is not None and normalizar_texto(row[col_tipo_explicita]) == "2":
            flag_tipologia_fluvial = True

    pos = hora_evento.copy()
    pos["x_utm"], pos["y_utm"] = float(row["UTM_X_22S"]), float(row["UTM_Y_22S"])
    pos["target"] = 2 if flag_tipologia_fluvial else 1
    pos["flag_tipologia_fluvial"] = bool(flag_tipologia_fluvial)
    pos["Q_evento_pico"] = q_evento_pico
    pos["acum24_evento_max"] = acum24_evento_max
    pos["grupo_evento"] = id_tempestade
    pos["is_synthetic"] = False
    amostras_obs.append(pos)

    xs_neg, ys_neg = amostrar_pontos_na_bacia(bacia, 3, rng_treino)
    for x_n, y_n in zip(xs_neg, ys_neg):
        neg = hora_evento.copy()
        neg["x_utm"], neg["y_utm"] = float(x_n), float(y_n)
        neg["target"] = 0
        neg["flag_tipologia_fluvial"] = False
        neg["Q_evento_pico"] = q_evento_pico
        neg["acum24_evento_max"] = acum24_evento_max
        neg["grupo_evento"] = id_tempestade
        neg["is_synthetic"] = False
        amostras_obs.append(neg)

df_obs_raw = pd.DataFrame(amostras_obs)
df_obs_raw = integrar_topografia_raster(df_obs_raw, CAMINHO_RASTER_HAND)

mask_ocorrencia_real = df_obs_raw["target"].isin([1, 2])
mask_eixo_fluvial = (df_obs_raw["hand_valor"] <= ALTURA_BANCO_M) & (
    (df_obs_raw["limiar_mapa"] > 0) | (df_obs_raw["hand_valor"] <= 2.5)
)
mask_evento_cheia = (df_obs_raw["Q_evento_pico"] >= 20.0) | (df_obs_raw["acum24_evento_max"] >= 25.0)
mask_classe2_obs = mask_ocorrencia_real & (
    df_obs_raw["flag_tipologia_fluvial"] | (mask_eixo_fluvial & mask_evento_cheia)
)
df_obs_raw.loc[mask_classe2_obs, "target"] = 2

mask_pos_obs = df_obs_raw["target"].isin([1, 2])
mask_neg_storm = (df_obs_raw["target"] == 0) & (df_obs_raw["hand_valor"] > ALTURA_BANCO_M)
n_neg_storm_keep = min(int(mask_neg_storm.sum()), int(mask_pos_obs.sum()) * 2)

coords_hotspots = df_obs_raw.loc[mask_pos_obs, ["x_utm", "y_utm"]].drop_duplicates().values
n_dry_target = max(int(mask_pos_obs.sum()) * 2, 950)
df_dry_hours = df_base[df_base["chuva_1h_mm"] < 0.2].sample(n=n_dry_target, random_state=42).copy()

n_hot_dry = n_dry_target // 2
idx_hot = rng_treino.choice(len(coords_hotspots), size=n_hot_dry, replace=True)
xs_rand_dry, ys_rand_dry = amostrar_pontos_na_bacia(bacia, n_dry_target - n_hot_dry, rng_treino)

df_dry_hours["x_utm"] = np.concatenate([coords_hotspots[idx_hot, 0], xs_rand_dry])
df_dry_hours["y_utm"] = np.concatenate([coords_hotspots[idx_hot, 1], ys_rand_dry])
df_dry_hours["target"] = 0
df_dry_hours["grupo_evento"] = df_dry_hours["data"].dt.strftime("DRY_%Y-%m-%d")
df_dry_hours["is_synthetic"] = False
df_dry_hours = integrar_topografia_raster(df_dry_hours, CAMINHO_RASTER_HAND)

cols_dataset_final = [
    "data", "x_utm", "y_utm", "chuva_1h_mm", "Q_Muskingum_Sim",
    "P24h_ant", "acum_24h", "limiar_mapa", "hand_valor",
    "target", "grupo_evento", "is_synthetic",
]

df_observado_final = pd.concat(
    [
        df_obs_raw.loc[mask_pos_obs, cols_dataset_final],
        df_obs_raw.loc[mask_neg_storm, cols_dataset_final].sample(n=n_neg_storm_keep, random_state=42),
        df_dry_hours[cols_dataset_final],
    ],
    ignore_index=True,
)

amostras_sinteticas = []
tr_design = 50.0
for td_h in [1, 2, 3, 6, 12, 24]:
    for storm_center in ["upstream", "central"]:
        fator_centro = 1.08 if storm_center == "upstream" else 0.95
        tempos_min = np.arange(60, (24 * 60) + 1, 60)
        intensidades = (5726.64 * (tr_design ** 0.159)) / ((tempos_min + 41.0) ** 1.041)
        p_acum = intensidades * (tempos_min / 60.0)
        p_inc = np.diff(np.insert(p_acum, 0, 0.0))
        p_inc_td = np.sort(p_inc[:td_h])[::-1]

        blocos = np.zeros(24, dtype=float)
        meio = 12
        for i in range(len(p_inc_td)):
            pos_b = meio + (i // 2) if i % 2 == 0 else meio - (i // 2) - 1
            if 0 <= pos_b < 24:
                blocos[pos_b] = p_inc_td[i] * fator_centro

        _, inf_s, _ = gerar_hidrograma_scscn(
            blocos, cn_val=CN_PADRAO, q_base=vazao_base_min,
            alpha_sub=alpha_sub_cal, tau_sub_h=TAU_SUB_HORAS,
        )
        ondas_s, _ = rotear_muskingum_cunge(inf_s)
        q_s = ondas_s[-1]
        p24_ant_s = pd.Series(blocos).rolling(24, min_periods=1).sum().shift(1).fillna(0.0).values
        acum_24_s = pd.Series(blocos).rolling(24, min_periods=1).sum().fillna(0.0).values

        idx_picos = np.argsort(q_s)[-2:]
        for idx_p in idx_picos:
            xs_s, ys_s = amostrar_pontos_na_bacia(bacia, 30, rng_treino)
            for x_s, y_s in zip(xs_s, ys_s):
                amostras_sinteticas.append(
                    {
                        "data": pd.Timestamp("2030-01-01") + pd.Timedelta(hours=int(idx_p)),
                        "x_utm": float(x_s),
                        "y_utm": float(y_s),
                        "chuva_1h_mm": float(blocos[idx_p]),
                        "Q_Muskingum_Sim": float(q_s[idx_p]),
                        "P24h_ant": float(p24_ant_s[idx_p]),
                        "acum_24h": float(acum_24_s[idx_p]),
                        "target": 0,
                        "grupo_evento": f"IDF_TR50_{td_h}h_{storm_center}",
                        "is_synthetic": True,
                    }
                )

df_sintetico_final = pd.DataFrame(amostras_sinteticas)
df_sintetico_final = integrar_topografia_raster(df_sintetico_final, CAMINHO_RASTER_HAND)

df_sintetico_final.loc[
    (df_sintetico_final["Q_Muskingum_Sim"] > Q_CAP_REF) & (df_sintetico_final["hand_valor"] <= ALTURA_BANCO_M),
    "target",
] = 2
df_sintetico_final.loc[
    (df_sintetico_final["target"] == 0)
    & (df_sintetico_final["chuva_1h_mm"] >= 25.0)
    & (df_sintetico_final["hand_valor"] <= 1.5),
    "target",
] = 1

print("\n[AUDITORIA DO DATASET OBSERVADO (BENCHMARK DE VALIDAÇÃO)]")
print(df_observado_final["target"].value_counts().sort_index())
n_ev_c2 = df_observado_final.loc[df_observado_final["target"] == 2, "grupo_evento"].nunique()
print(
    f"Total Observado (peso={PESO_AMOSTRA_OBS:.2f}): {len(df_observado_final)} "
    f"(Eventos distintos Classe 2 = {n_ev_c2}) | "
    f"Total Sintético (somente treino, peso={PESO_AMOSTRA_SINT:.2f}): {len(df_sintetico_final)}"
)

# ==========================================================
# 6. VALIDAÇÃO RIGOROSA: OOB, EVENT-GROUPED CV, TEMPORAL HOLD-OUT & ABLAÇÃO
# ==========================================================
X_cols = ["chuva_1h_mm", "Q_Muskingum_Sim", "acum_24h", "hand_valor"]
X_cols_sem_fisica = ["chuva_1h_mm", "acum_24h", "hand_valor"]

RF_PARAMS = dict(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
)

df_train_full = pd.concat([df_observado_final, df_sintetico_final], ignore_index=True)
sw_train_full = np.where(df_train_full["is_synthetic"].values, PESO_AMOSTRA_SINT, PESO_AMOSTRA_OBS)

rf_final = RandomForestClassifier(oob_score=True, **RF_PARAMS)
rf_final.fit(df_train_full[X_cols].fillna(0), df_train_full["target"], sample_weight=sw_train_full)
classes_rf = list(rf_final.classes_)

nomes_classes = {
    0: "Class 0: Safe / Dry",
    1: "Class 1: Pluvial Flooding",
    2: "Class 2: Fluvial Inundation",
}


def calcular_metricas_completas(y_true, probs, classes_lista):
    y_pred = np.array([classes_lista[idx] for idx in np.argmax(probs, axis=1)])
    cm = confusion_matrix(y_true, y_pred, labels=classes_lista)
    linhas, curvas, pts_default = [], {}, {}

    for idx, c in enumerate(classes_lista):
        yb_t = (y_true == c).astype(int)
        yb_p = (y_pred == c).astype(int)
        p_c = probs[:, idx]

        tp = int(((yb_t == 1) & (yb_p == 1)).sum())
        fp = int(((yb_t == 0) & (yb_p == 1)).sum())
        fn = int(((yb_t == 1) & (yb_p == 0)).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * pod) / (prec + pod) if (prec + pod) > 0 else 0.0
        far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
        csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        pr_auc = average_precision_score(yb_t, p_c) if yb_t.sum() > 0 else 0.0

        rec_c, prec_c, _ = precision_recall_curve(yb_t, p_c)
        curvas[c] = (rec_c, prec_c, pr_auc, float(yb_t.mean()))
        pts_default[c] = (pod, prec, f1, far, csi, tp, fp, fn)
        linhas.append(
            {
                "Class": nomes_classes.get(c, str(c)),
                "N": int(yb_t.sum()),
                "Precision": round(prec, 4),
                "Recall (POD)": round(pod, 4),
                "F1-Score": round(f1, 4),
                "FAR": round(far, 4),
                "CSI": round(csi, 4),
                "PR-AUC": round(pr_auc, 4),
            }
        )

    idx_ev = [i for i, c in enumerate(classes_lista) if c >= 1]
    yb_t = (y_true >= 1).astype(int)
    yb_p = (y_pred >= 1).astype(int)
    p_ev = probs[:, idx_ev].sum(axis=1)

    tp = int(((yb_t == 1) & (yb_p == 1)).sum())
    fp = int(((yb_t == 0) & (yb_p == 1)).sum())
    fn = int(((yb_t == 1) & (yb_p == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * pod) / (prec + pod) if (prec + pod) > 0 else 0.0
    far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    pr_auc = average_precision_score(yb_t, p_ev) if yb_t.sum() > 0 else 0.0

    rec_e, prec_e, _ = precision_recall_curve(yb_t, p_ev)
    curvas["binary"] = (rec_e, prec_e, pr_auc, float(yb_t.mean()))
    pts_default["binary"] = (pod, prec, f1, far, csi, tp, fp, fn)
    linhas.append(
        {
            "Class": "All Flood Events (1+2 vs 0)",
            "N": int(yb_t.sum()),
            "Precision": round(prec, 4),
            "Recall (POD)": round(pod, 4),
            "F1-Score": round(f1, 4),
            "FAR": round(far, 4),
            "CSI": round(csi, 4),
            "PR-AUC": round(pr_auc, 4),
        }
    )
    return pd.DataFrame(linhas), cm, curvas, pts_default


def otimizar_threshold(y_bin, prob_pos, grid=np.linspace(0.05, 0.95, 181)):
    melhor = {"threshold": 0.50, "Precision": 0.0, "POD": 0.0, "FAR": 0.0, "CSI": -1.0, "F1": 0.0, "TP": 0, "FP": 0, "FN": 0}
    curva = []
    for th in grid:
        pred = (prob_pos >= th).astype(int)
        tp = int(((y_bin == 1) & (pred == 1)).sum())
        fp = int(((y_bin == 0) & (pred == 1)).sum())
        fn = int(((y_bin == 1) & (pred == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
        csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        f1 = (2 * prec * pod) / (prec + pod) if (prec + pod) > 0 else 0.0
        curva.append(
            {
                "threshold": round(float(th), 4),
                "Precision": prec,
                "POD": pod,
                "FAR": far,
                "CSI": csi,
                "F1": f1,
                "TP": tp,
                "FP": fp,
                "FN": fn,
            }
        )
        if csi > melhor["CSI"]:
            melhor = curva[-1].copy()
    return melhor, pd.DataFrame(curva)


def avaliar_ablation_dois_pontos(nome_modelo, y_true, probs, classes_lista):
    df_def, _, curvas, _ = calcular_metricas_completas(y_true, probs, classes_lista)
    df_def = df_def.assign(Model=nome_modelo, Operating_Point="Default (argmax)", Threshold="argmax")

    linhas_cal = []
    for idx, c in enumerate(classes_lista):
        yb_t = (y_true == c).astype(int)
        p_c = probs[:, idx]
        opt_c, _ = otimizar_threshold(yb_t, p_c)
        pr_auc_c = curvas[c][2]
        linhas_cal.append(
            {
                "Model": nome_modelo,
                "Operating_Point": "Calibrated (tau*)",
                "Class": nomes_classes.get(c, str(c)),
                "N": int(yb_t.sum()),
                "Threshold": f"{opt_c['threshold']:.3f}",
                "Precision": round(opt_c["Precision"], 4),
                "Recall (POD)": round(opt_c["POD"], 4),
                "F1-Score": round(opt_c["F1"], 4),
                "FAR": round(opt_c["FAR"], 4),
                "CSI": round(opt_c["CSI"], 4),
                "PR-AUC": round(pr_auc_c, 4),
            }
        )

    idx_ev = [i for i, c in enumerate(classes_lista) if c >= 1]
    yb_ev = (y_true >= 1).astype(int)
    p_ev = probs[:, idx_ev].sum(axis=1)
    opt_ev, _ = otimizar_threshold(yb_ev, p_ev)
    pr_auc_ev = curvas["binary"][2]
    linhas_cal.append(
        {
            "Model": nome_modelo,
            "Operating_Point": "Calibrated (tau*)",
            "Class": "All Flood Events (1+2 vs 0)",
            "N": int(yb_ev.sum()),
            "Threshold": f"{opt_ev['threshold']:.3f}",
            "Precision": round(opt_ev["Precision"], 4),
            "Recall (POD)": round(opt_ev["POD"], 4),
            "F1-Score": round(opt_ev["F1"], 4),
            "FAR": round(opt_ev["FAR"], 4),
            "CSI": round(opt_ev["CSI"], 4),
            "PR-AUC": round(pr_auc_ev, 4),
        }
    )

    cols_ord = [
        "Model", "Operating_Point", "Class", "N", "Threshold",
        "Precision", "Recall (POD)", "F1-Score", "FAR", "CSI", "PR-AUC",
    ]
    return pd.concat([df_def[cols_ord], pd.DataFrame(linhas_cal)[cols_ord]], ignore_index=True)


n_obs_total = len(df_observado_final)
oob_probs_obs = rf_final.oob_decision_function_[:n_obs_total]
y_obs_all = df_observado_final["target"].values
valid_oob = ~np.isnan(oob_probs_obs).any(axis=1)
df_metricas_oob, cm_oob, curvas_oob, pts_def_oob = calcular_metricas_completas(
    y_obs_all[valid_oob], oob_probs_obs[valid_oob], classes_rf
)
cm_oob_pct = cm_oob.astype(float) / np.maximum(cm_oob.sum(axis=1, keepdims=True), 1) * 100.0

sgkf = StratifiedGroupKFold(n_splits=4)
X_obs_full = df_observado_final[X_cols].fillna(0).values
X_obs_nofis = df_observado_final[X_cols_sem_fisica].fillna(0).values
groups_obs = df_observado_final["grupo_evento"].values

X_syn_full = df_sintetico_final[X_cols].fillna(0).values
y_syn_full = df_sintetico_final["target"].values

cv_probs_pgml = np.zeros((n_obs_total, len(classes_rf)), dtype=float)
cv_probs_nofis = np.zeros((n_obs_total, len(classes_rf)), dtype=float)
cv_probs_rule = np.zeros((n_obs_total, len(classes_rf)), dtype=float)

gini_folds = []
perm_folds = []

for tr_idx, va_idx in sgkf.split(X_obs_full, y_obs_all, groups_obs):
    X_tr_aug = np.vstack([X_obs_full[tr_idx], X_syn_full])
    y_tr_aug = np.concatenate([y_obs_all[tr_idx], y_syn_full])
    sw_tr_aug = np.concatenate(
        [
            np.full(len(tr_idx), PESO_AMOSTRA_OBS, dtype=float),
            np.full(len(y_syn_full), PESO_AMOSTRA_SINT, dtype=float),
        ]
    )
    rf_fold = RandomForestClassifier(**RF_PARAMS)
    rf_fold.fit(X_tr_aug, y_tr_aug, sample_weight=sw_tr_aug)
    cv_probs_pgml[va_idx] = rf_fold.predict_proba(X_obs_full[va_idx])

    gini_folds.append(rf_fold.feature_importances_)
    perm_res = permutation_importance(
        rf_fold, X_obs_full[va_idx], y_obs_all[va_idx],
        n_repeats=15, random_state=42, scoring="f1_macro",
    )
    perm_folds.append(perm_res.importances_mean)

    rf_nf = RandomForestClassifier(**RF_PARAMS)
    rf_nf.fit(X_obs_nofis[tr_idx], y_obs_all[tr_idx])
    probs_nf = rf_nf.predict_proba(X_obs_nofis[va_idx])
    for c_idx, c_val in enumerate(rf_nf.classes_):
        cv_probs_nofis[va_idx, classes_rf.index(c_val)] = probs_nf[:, c_idx]

    ch_tr = df_observado_final.iloc[tr_idx]["chuva_1h_mm"].values
    h_tr = df_observado_final.iloc[tr_idx]["hand_valor"].values
    y_tr = y_obs_all[tr_idx]
    best_csi_r, best_p_th, best_h_th = -1.0, 10.0, 2.5
    for p_th in [5.0, 10.0, 15.0, 20.0, 25.0]:
        for h_th in [1.5, 2.5, 3.5]:
            pred_r = ((ch_tr >= p_th) & (h_tr <= h_th)).astype(int)
            yb_r = (y_tr >= 1).astype(int)
            tp_r = int(((yb_r == 1) & (pred_r == 1)).sum())
            fp_r = int(((yb_r == 0) & (pred_r == 1)).sum())
            fn_r = int(((yb_r == 1) & (pred_r == 0)).sum())
            csi_r = tp_r / (tp_r + fp_r + fn_r) if (tp_r + fp_r + fn_r) > 0 else 0.0
            if csi_r > best_csi_r:
                best_csi_r, best_p_th, best_h_th = csi_r, p_th, h_th

    ch_va = df_observado_final.iloc[va_idx]["chuva_1h_mm"].values
    h_va = df_observado_final.iloc[va_idx]["hand_valor"].values
    rain_norm = np.clip(ch_va / max(best_p_th, 1.0), 0.0, 2.0) / 2.0
    hand_norm = np.clip(best_h_th / np.maximum(h_va, 0.25), 0.0, 2.0) / 2.0
    p_flood_r = np.clip(0.5 * (rain_norm + hand_norm), 0.01, 0.99)
    is_flood_rule = (ch_va >= best_p_th) & (h_va <= best_h_th)
    p_flood_r = np.where(is_flood_rule, np.maximum(p_flood_r, 0.55), np.minimum(p_flood_r, 0.45))

    w_fluv = np.clip((ALTURA_BANCO_M - h_va) / ALTURA_BANCO_M, 0.05, 0.85)
    cv_probs_rule[va_idx, 0] = 1.0 - p_flood_r
    cv_probs_rule[va_idx, 1] = p_flood_r * (1.0 - w_fluv)
    cv_probs_rule[va_idx, 2] = p_flood_r * w_fluv

df_metricas_cv, cm_cv, curvas_cv, pts_def_cv = calcular_metricas_completas(y_obs_all, cv_probs_pgml, classes_rf)
cm_cv_pct = cm_cv.astype(float) / np.maximum(cm_cv.sum(axis=1, keepdims=True), 1) * 100.0

anos_obs = pd.to_datetime(df_observado_final["data"]).dt.year
mask_test_recent = anos_obs >= 2024
if mask_test_recent.sum() > 20 and (~mask_test_recent).sum() > 50:
    n_tr_temp = int((~mask_test_recent).sum())
    sw_tr_temp = np.concatenate(
        [
            np.full(n_tr_temp, PESO_AMOSTRA_OBS, dtype=float),
            np.full(len(y_syn_full), PESO_AMOSTRA_SINT, dtype=float),
        ]
    )
    rf_temp = RandomForestClassifier(**RF_PARAMS)
    rf_temp.fit(
        np.vstack([X_obs_full[~mask_test_recent], X_syn_full]),
        np.concatenate([y_obs_all[~mask_test_recent], y_syn_full]),
        sample_weight=sw_tr_temp,
    )
    probs_temp = rf_temp.predict_proba(X_obs_full[mask_test_recent])
    df_metricas_temporal, _, _, _ = calcular_metricas_completas(y_obs_all[mask_test_recent], probs_temp, classes_rf)
    df_metricas_temporal.to_csv(os.path.join(pasta_artigo, "Tabela_Temporal_Holdout_2024_2025.csv"), index=False)

df_comp_val = pd.concat(
    [
        df_metricas_oob.assign(Validation="OOB (Internal)"),
        df_metricas_cv.assign(Validation="Event-Grouped CV (4-Fold)"),
    ],
    ignore_index=True,
)[["Validation", "Class", "N", "Precision", "Recall (POD)", "F1-Score", "FAR", "CSI", "PR-AUC"]]

df_ablation = pd.concat(
    [
        avaliar_ablation_dois_pontos("Baseline 1: Rainfall + HAND Rule", y_obs_all, cv_probs_rule, classes_rf),
        avaliar_ablation_dois_pontos("Baseline 2: RF without Physics", y_obs_all, cv_probs_nofis, classes_rf),
        avaliar_ablation_dois_pontos("Proposed: Hybrid PGML RF", y_obs_all, cv_probs_pgml, classes_rf),
    ],
    ignore_index=True,
)

df_comp_val.to_csv(os.path.join(pasta_artigo, "Tabela_Metricas_OOB_vs_GroupCV.csv"), index=False)
df_comp_val.to_latex(
    os.path.join(pasta_artigo, "Tabela_Metricas_OOB_vs_GroupCV.tex"),
    index=False,
    float_format="%.4f",
    caption="Out-of-Bag (OOB) and 4-Fold Event-Grouped Cross-Validation performance metrics on observed instances.",
    label="tab:rf_oob_groupcv_metrics",
)

df_ablation.to_csv(os.path.join(pasta_artigo, "Tabela_Ablation_Baselines_EventGroupCV.csv"), index=False)
df_ablation.to_latex(
    os.path.join(pasta_artigo, "Tabela_Ablation_Baselines_EventGroupCV.tex"),
    index=False,
    float_format="%.4f",
    caption=(
        "Ablation benchmark under 4-Fold Event-Grouped Cross-Validation reported at both "
        "Default (argmax) and Calibrated (tau*) operating points."
    ),
    label="tab:ablation_baselines",
)

opt_c1_cv, df_sens_c1_cv = otimizar_threshold((y_obs_all == 1).astype(int), cv_probs_pgml[:, 1])
opt_c2_cv, _ = otimizar_threshold((y_obs_all == 2).astype(int), cv_probs_pgml[:, 2])
opt_ev_cv, _ = otimizar_threshold((y_obs_all >= 1).astype(int), cv_probs_pgml[:, 1] + cv_probs_pgml[:, 2])

rec_d, prec_d, f1_d, far_d, csi_d, tp_d, fp_d, fn_d = pts_def_cv[1]
rec_d2, prec_d2, f1_d2, far_d2, csi_d2, tp_d2, fp_d2, fn_d2 = pts_def_cv[2]

df_opt_cv = pd.DataFrame(
    [
        {
            "Target": "Class 1: Pluvial Flooding",
            "Operating Point": "Default (argmax)",
            "Threshold": "argmax",
            "TP": tp_d, "FP": fp_d, "FN": fn_d,
            "Precision": round(prec_d, 4), "Recall (POD)": round(rec_d, 4),
            "F1-Score": round(f1_d, 4), "FAR": round(far_d, 4), "CSI": round(csi_d, 4),
        },
        {
            "Target": "Class 1: Pluvial Flooding",
            "Operating Point": f"Optimal (tau* = {opt_c1_cv['threshold']:.3f})",
            "Threshold": round(opt_c1_cv["threshold"], 3),
            "TP": opt_c1_cv["TP"], "FP": opt_c1_cv["FP"], "FN": opt_c1_cv["FN"],
            "Precision": round(opt_c1_cv["Precision"], 4), "Recall (POD)": round(opt_c1_cv["POD"], 4),
            "F1-Score": round(opt_c1_cv["F1"], 4), "FAR": round(opt_c1_cv["FAR"], 4), "CSI": round(opt_c1_cv["CSI"], 4),
        },
        {
            "Target": "Class 2: Fluvial Inundation",
            "Operating Point": "Default (argmax)",
            "Threshold": "argmax",
            "TP": tp_d2, "FP": fp_d2, "FN": fn_d2,
            "Precision": round(prec_d2, 4), "Recall (POD)": round(rec_d2, 4),
            "F1-Score": round(f1_d2, 4), "FAR": round(far_d2, 4), "CSI": round(csi_d2, 4),
        },
        {
            "Target": "Class 2: Fluvial Inundation",
            "Operating Point": f"Optimal (tau* = {opt_c2_cv['threshold']:.3f})",
            "Threshold": round(opt_c2_cv["threshold"], 3),
            "TP": opt_c2_cv["TP"], "FP": opt_c2_cv["FP"], "FN": opt_c2_cv["FN"],
            "Precision": round(opt_c2_cv["Precision"], 4), "Recall (POD)": round(opt_c2_cv["POD"], 4),
            "F1-Score": round(opt_c2_cv["F1"], 4), "FAR": round(opt_c2_cv["FAR"], 4), "CSI": round(opt_c2_cv["CSI"], 4),
        },
    ]
)
df_opt_cv.to_csv(os.path.join(pasta_artigo, "Tabela_Otimizacao_Threshold_EventGroupCV.csv"), index=False)

# ==========================================================
# 7. FIGURAS 8 E 9 (400 DPI): VALIDAÇÃO, RELIABILITY & FEATURE IMPORTANCE
# ==========================================================
nomes_curtos = {0: "Class 0\n(Safe/Dry)", 1: "Class 1\n(Pluvial)", 2: "Class 2\n(Fluvial)"}
cores_pr = {0: "#27ae60", 1: "#e67e22", 2: "#c0392b"}

# Figura 8A: Matrizes de Confusão
fig_cm, axes_cm = plt.subplots(1, 2, figsize=(12.2, 5.4))
labels_eixos = [nomes_curtos[c] for c in classes_rf]
for ax_i, (mat_cnt, mat_pct, titulo_sub) in enumerate(
    [
        (cm_oob, cm_oob_pct, "Out-of-Bag (OOB) Confusion Matrix"),
        (cm_cv, cm_cv_pct, "Event-Grouped 4-Fold CV Confusion Matrix"),
    ]
):
    ax = axes_cm[ax_i]
    im = ax.imshow(mat_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(labels_eixos, fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(labels_eixos, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    if ax_i == 0:
        ax.set_ylabel("Observed (True) Class", fontsize=11, fontweight="bold")
    ax.set_title(titulo_sub, fontsize=12, fontweight="bold", pad=10)
    for i in range(3):
        for j in range(3):
            cor_txt = "white" if mat_pct[i, j] > 55 else "#1a252f"
            ax.text(
                j, i, f"{mat_cnt[i, j]}\n({mat_pct[i, j]:.1f}%)",
                ha="center", va="center", color=cor_txt, fontsize=10.5, fontweight="bold",
            )
cbar_cm = fig_cm.colorbar(im, ax=axes_cm.ravel().tolist(), fraction=0.025, pad=0.03)
cbar_cm.set_label("Row-Normalized Recall (%)", fontsize=11, fontweight="bold")
fig_cm.savefig(os.path.join(pasta_artigo, "Fig8A_Confusion_Matrices_OOB_vs_GroupCV.png"), dpi=400, bbox_inches="tight")
plt.close(fig_cm)

# Figura 8B: Curvas Precision-Recall
fig_pr, ax_pr = plt.subplots(figsize=(7.8, 6.4))
for c in classes_rf:
    rec_c, prec_c, auc_c, _ = curvas_cv[c]
    ax_pr.plot(rec_c, prec_c, lw=2.2, color=cores_pr[c], label=f"{nomes_classes[c]} (PR-AUC = {auc_c:.3f})")
rec_e, prec_e, auc_e, prev_e = curvas_cv["binary"]
ax_pr.plot(
    rec_e, prec_e, lw=2.5, linestyle="--", color="#1a252f",
    label=f"All Flood Events [1+2 vs 0] (PR-AUC = {auc_e:.3f})",
)
ax_pr.axhline(prev_e, color="#7f8c8d", linestyle=":", lw=1.5, label=f"No-Skill Baseline (Prev. = {prev_e:.3f})")
ax_pr.scatter(
    [rec_d], [prec_d], s=95, marker="o", facecolors="white",
    edgecolors="#e67e22", linewidths=2.2, zorder=6, label=f"Class 1 Default (CSI={csi_d:.2f})",
)
ax_pr.scatter(
    [opt_c1_cv["POD"]], [opt_c1_cv["Precision"]], s=125, marker="*",
    color="#d35400", edgecolors="black", zorder=7,
    label=f"Class 1 Optimal tau*={opt_c1_cv['threshold']:.2f} (CSI={opt_c1_cv['CSI']:.2f})",
)
ax_pr.set_xlim([0, 1.02])
ax_pr.set_ylim([0, 1.05])
ax_pr.set_xlabel("Recall (POD)", fontsize=12, fontweight="bold")
ax_pr.set_ylabel("Precision (1 − FAR)", fontsize=12, fontweight="bold")
ax_pr.grid(True, linestyle="--", alpha=0.35)
ax_pr.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.3, frameon=True)
ax_pr.set_title("Event-Grouped 4-Fold CV Precision–Recall Curves", fontsize=13, fontweight="bold", pad=80)
fig_pr.savefig(os.path.join(pasta_artigo, "Fig8B_PR_Curves_EventGroupCV.png"), dpi=400, bbox_inches="tight")
plt.close(fig_pr)

# Figura 8C: Sensibilidade ao Threshold (Com anotações limpas sem sobreposição)
fig_th, ax_th = plt.subplots(figsize=(8.0, 6.2))
ax_th.plot(df_sens_c1_cv["threshold"], df_sens_c1_cv["POD"], label="POD (Recall)", color="#2980b9", lw=2.2)
ax_th.plot(df_sens_c1_cv["threshold"], df_sens_c1_cv["FAR"], label="FAR (False Alarm Ratio)", color="#c0392b", lw=2.2)
ax_th.plot(df_sens_c1_cv["threshold"], df_sens_c1_cv["CSI"], label="CSI (Critical Success Index)", color="#27ae60", lw=2.5)
ax_th.plot(df_sens_c1_cv["threshold"], df_sens_c1_cv["F1"], label="F1-Score", color="#8e44ad", lw=2.0, linestyle="--")
ax_th.axvline(
    opt_c1_cv["threshold"],
    color="#1a252f",
    linestyle="-.",
    lw=1.8,
    label=f"Optimal tau* = {opt_c1_cv['threshold']:.3f} (Max CSI = {opt_c1_cv['CSI']:.3f})",
)

# Destaque visual sem colisão para o ponto ótimo (tau*) e o ponto padrão (0.50)
tau_star_c1 = float(opt_c1_cv["threshold"])
csi_star_c1 = float(opt_c1_cv["CSI"])
f1_star_c1 = float(opt_c1_cv["F1"])
idx_050 = int((df_sens_c1_cv["threshold"] - 0.50).abs().idxmin())
csi_050_c1 = float(df_sens_c1_cv.loc[idx_050, "CSI"])
f1_050_c1 = float(df_sens_c1_cv.loc[idx_050, "F1"])

ax_th.scatter([tau_star_c1], [csi_star_c1], color="#27ae60", edgecolor="black", s=65, zorder=8)
ax_th.annotate(
    f"Max CSI = {csi_star_c1:.3f}\n(τ* = {tau_star_c1:.3f}, F1 = {f1_star_c1:.3f})",
    xy=(tau_star_c1, csi_star_c1),
    xytext=(min(tau_star_c1 + 0.14, 0.62), max(csi_star_c1 - 0.20, 0.12)),
    fontsize=8.5,
    fontweight="bold",
    color="#14532d",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#27ae60", alpha=0.92),
    arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.2, connectionstyle="arc3,rad=-0.15"),
    zorder=9,
)

ax_th.axvline(0.50, color="#64748b", linestyle=":", lw=1.3, alpha=0.8)
ax_th.scatter([0.50], [csi_050_c1], color="#475569", edgecolor="black", s=50, zorder=8)
ax_th.annotate(
    f"Nominal τ = 0.50\n(CSI = {csi_050_c1:.3f}, F1 = {f1_050_c1:.3f})",
    xy=(0.50, csi_050_c1),
    xytext=(0.58, max(csi_050_c1 + 0.14, 0.45)),
    fontsize=8.5,
    fontweight="bold",
    color="#1e293b",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#64748b", alpha=0.92),
    arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2, connectionstyle="arc3,rad=0.15"),
    zorder=9,
)

ax_th.set_xlim([0.05, 0.95])
ax_th.set_ylim([0, 1.05])
ax_th.set_xlabel("Probability Threshold (tau)", fontsize=12, fontweight="bold")
ax_th.set_ylabel("Metric Score", fontsize=12, fontweight="bold")
ax_th.grid(True, linestyle="--", alpha=0.35)
ax_th.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.5, frameon=True)
ax_th.set_title("Threshold Sensitivity (Event-Grouped CV) — Class 1", fontsize=13, fontweight="bold", pad=66)
fig_th.savefig(os.path.join(pasta_artigo, "Fig8C_Threshold_Sensitivity_EventGroupCV.png"), dpi=400, bbox_inches="tight")
plt.close(fig_th)

# Figura 8D: Reliability Diagram & Brier Score
y_bin_flood = (y_obs_all >= 1).astype(int)
prob_flood_cv = cv_probs_pgml[:, 1] + cv_probs_pgml[:, 2]
brier_flood = float(brier_score_loss(y_bin_flood, prob_flood_cv))
prob_true_cal, prob_pred_cal = calibration_curve(y_bin_flood, prob_flood_cv, n_bins=8, strategy="uniform")

fig_rel, ax_rel = plt.subplots(figsize=(6.8, 5.8))
ax_rel.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfectly Calibrated")
ax_rel.plot(
    prob_pred_cal, prob_true_cal, "s-", color="#1d4ed8", lw=2.4, markersize=7,
    label=f"PGML RF (Brier Score = {brier_flood:.4f})",
)
ax_rel.set_xlabel("Mean Predicted Flood Probability", fontsize=11, fontweight="bold")
ax_rel.set_ylabel("Observed Flood Frequency", fontsize=11, fontweight="bold")
ax_rel.set_title("Probabilistic Reliability Diagram (Event-Grouped CV)", fontsize=12, fontweight="bold")
ax_rel.grid(True, linestyle="--", alpha=0.35)
ax_rel.legend(loc="upper left", fontsize=10)
fig_rel.savefig(os.path.join(pasta_artigo, "Fig8D_Reliability_Calibration_Curve.png"), dpi=400, bbox_inches="tight")
plt.close(fig_rel)

# Figura 9: Gini Importance vs Permutation Importance
gini_arr = np.asarray(gini_folds) * 100.0
perm_arr = np.asarray(perm_folds)
labels_feat = [
    "Hourly Rainfall (I_1h)",
    "Routed Discharge (Q_MC)",
    "24-h Rainfall (P_24h)",
    "HAND Terrain Index",
]

df_imp = pd.DataFrame(
    {
        "Predictor": labels_feat,
        "Gini_Mean_pct": np.round(gini_arr.mean(axis=0), 2),
        "Gini_SD_pct": np.round(gini_arr.std(axis=0), 2),
        "Perm_F1_Drop_Mean": np.round(perm_arr.mean(axis=0), 4),
        "Perm_F1_Drop_SD": np.round(perm_arr.std(axis=0), 4),
    }
).sort_values("Perm_F1_Drop_Mean", ascending=True)

df_imp.to_csv(os.path.join(pasta_artigo, "Tabela_Feature_Importance.csv"), index=False)
df_imp.to_latex(
    os.path.join(pasta_artigo, "Tabela_Feature_Importance.tex"),
    index=False,
    caption="Predictor importance across 4-fold event-grouped validation: Gini impurity decrease vs. held-out permutation importance (macro-F1 drop).",
    label="tab:feature_importance",
)

fig9, (ax9a, ax9b) = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
y_pos = np.arange(len(df_imp))
ax9a.barh(y_pos, df_imp["Gini_Mean_pct"], xerr=df_imp["Gini_SD_pct"], color="#2563eb", alpha=0.88, capsize=4)
ax9a.set_yticks(y_pos)
ax9a.set_yticklabels(df_imp["Predictor"], fontsize=10, fontweight="bold")
ax9a.set_xlabel("Mean Decrease in Gini Impurity (%)", fontsize=10.5, fontweight="bold")
ax9a.set_title("(A) Gini Split Importance (±1 SD)", fontsize=11.5, fontweight="bold")
ax9a.grid(True, axis="x", linestyle="--", alpha=0.35)

ax9b.barh(y_pos, df_imp["Perm_F1_Drop_Mean"], xerr=df_imp["Perm_F1_Drop_SD"], color="#059669", alpha=0.88, capsize=4)
ax9b.set_xlabel("Held-Out Permutation Importance (Macro-F1 Drop)", fontsize=10.5, fontweight="bold")
ax9b.set_title("(B) Out-of-Storm Permutation Importance (±1 SD)", fontsize=11.5, fontweight="bold")
ax9b.grid(True, axis="x", linestyle="--", alpha=0.35)

fig9.tight_layout()
fig9.savefig(os.path.join(pasta_artigo, "Fig9_Feature_Importance_Gini_vs_Permutation.png"), dpi=400, bbox_inches="tight")
plt.close(fig9)

# ==========================================================
# 8. EXPORTAÇÃO DE ARTEFATOS PARA O JOLTEON E RELATÓRIO FINAL
# ==========================================================
joblib.dump(rf_final, os.path.join(pasta_saida, "modelo_rf_jolteon.pkl"))
joblib.dump(X_cols, os.path.join(pasta_saida, "colunas_rf.pkl"))

runtime_eevee_s = round(time.perf_counter() - T_INICIO_GLOBAL, 2)
config_jolteon = {
    "eevee_version": "v9",
    "interpolator_winner": melhor_idw_nome,
    "idw_power_p": p_idw_oficial,
    "cn_padrao": CN_PADRAO,
    "cn_padrao_fisico": CN_PADRAO,
    "n_urbano": N_URBANO,
    "largura_equiv_m": LARGURA_EQUIV_M,
    "altura_banco_m": ALTURA_BANCO_M,
    "q_base_min": vazao_base_min,
    "q_base_estiagem_m3s": vazao_base_min,
    "tau_sub_horas": TAU_SUB_HORAS,
    "alpha_sub_baseflow": round(alpha_sub_cal, 4),
    "q_cap_bankfull": round(float(Q_CAP_REF), 2),
    "q_cap_ref_m3s": round(float(Q_CAP_REF), 2),
    "sample_weight_observed": PESO_AMOSTRA_OBS,
    "sample_weight_synthetic": PESO_AMOSTRA_SINT,
    "rf_features": X_cols,
    "tau_opt_class1": round(float(opt_c1_cv["threshold"]), 4),
    "tau_opt_class2": round(float(opt_c2_cv["threshold"]), 4),
    "tau_opt_flood": round(float(opt_ev_cv["threshold"]), 4),
    "brier_score_flood": round(brier_flood, 4),
    "runtime_eevee_seconds": runtime_eevee_s,
}
with open(os.path.join(pasta_saida, "config_modelo_jolteon.json"), "w", encoding="utf-8") as f_cfg:
    json.dump(config_jolteon, f_cfg, indent=2)

with open(os.path.join(pasta_artigo, "relatorio_metricas_revisores.txt"), "w", encoding="utf-8") as f_rep:
    f_rep.write(f"RUNTIME EEVEE v9 TOTAL: {runtime_eevee_s:.2f} s\n")
    f_rep.write(f"INTERPOLADOR OFICIAL (VENCEDOR LOOCV): {melhor_idw_nome}\n")
    f_rep.write(f"RECESSAO LENTA: Q_base={vazao_base_min:.2f} m³/s | tau_sub={TAU_SUB_HORAS:.0f} h | alpha_sub={alpha_sub_cal:.4f}\n")
    f_rep.write(f"SAMPLE WEIGHTS: Observed={PESO_AMOSTRA_OBS:.2f} | Synthetic TR50={PESO_AMOSTRA_SINT:.2f}\n")
    f_rep.write(f"BRIER SCORE (EVENT-GROUPED CV): {brier_flood:.4f}\n")
    f_rep.write(
        f"OPTIMAL THRESHOLDS: Class1={opt_c1_cv['threshold']:.4f} | "
        f"Class2={opt_c2_cv['threshold']:.4f} | Flood(1+2)={opt_ev_cv['threshold']:.4f}\n\n"
    )
    f_rep.write("=== OOB vs EVENT-GROUPED CV ===\n")
    f_rep.write(df_comp_val.to_string(index=False) + "\n\n")
    f_rep.write("=== ABLATION / BASELINES (DEFAULT argmax vs CALIBRATED tau*) ===\n")
    f_rep.write(df_ablation.to_string(index=False) + "\n\n")
    f_rep.write("=== THRESHOLD OPTIMIZATION (EVENT-GROUPED CV) ===\n")
    f_rep.write(df_opt_cv.to_string(index=False) + "\n\n")
    f_rep.write("=== FEATURE IMPORTANCE (GINI vs PERMUTATION) ===\n")
    f_rep.write(df_imp.sort_values("Perm_F1_Drop_Mean", ascending=False).to_string(index=False) + "\n")

log_sucesso(f"EEVEE v9 finalizado em {runtime_eevee_s:.2f} s. Todos os artefatos para o artigo e JOLTEON foram salvos em: {pasta_artigo}")