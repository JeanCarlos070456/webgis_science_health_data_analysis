import io
import os
import re
import zipfile
import tempfile
import unicodedata

import pandas as pd
import geopandas as gpd
from shapely import wkt
from shapely.geometry import Point
import folium


# =========================
# Carregamento de arquivos
# =========================

def load_uploaded_file(uploaded_file):
    """
    Retorna:
      - GeoDataFrame (se detectar espacial já no load)
      - DataFrame (se tabela analítica)
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".zip"):
        return _load_zipped_shapefile(uploaded_file)

    if filename.endswith(".geojson") or filename.endswith(".json"):
        gdf = gpd.read_file(uploaded_file)
        return gdf

    if filename.endswith(".parquet"):
        # Pode ser parquet normal ou geospatial parquet.
        # Primeiro tenta geopandas
        try:
            gdf = gpd.read_parquet(uploaded_file)
            if "geometry" in gdf.columns:
                return gdf
        except Exception:
            pass

        uploaded_file.seek(0)
        return pd.read_parquet(uploaded_file)

    if filename.endswith(".csv"):
        return _load_csv_with_auto_separator(uploaded_file)

    if filename.endswith(".xlsx") or filename.endswith(".xls"):
        return pd.read_excel(uploaded_file)

    raise ValueError(f"Formato não suportado: {uploaded_file.name}")


def _load_zipped_shapefile(uploaded_file):
    """
    Extrai ZIP em pasta temporária e lê o .shp com GeoPandas.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_bytes = uploaded_file.read()

        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            zf.extractall(tmpdir)

        shp_files = []
        for root, _, files in os.walk(tmpdir):
            for f in files:
                if f.lower().endswith(".shp"):
                    shp_files.append(os.path.join(root, f))

        if not shp_files:
            raise ValueError("ZIP não contém arquivo .shp")

        shp_path = shp_files[0]
        gdf = gpd.read_file(shp_path)
        return gdf


def _load_csv_with_auto_separator(uploaded_file):
    """
    Tenta carregar CSV com separadores comuns.
    """
    uploaded_file.seek(0)
    raw = uploaded_file.read()

    for sep in [",", ";", "\t", "|"]:
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, encoding="utf-8")
            if df.shape[1] > 1:
                return df
        except Exception:
            continue

    # fallback latin1
    for sep in [",", ";", "\t", "|"]:
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, encoding="latin1")
            if df.shape[1] > 1:
                return df
        except Exception:
            continue

    raise ValueError("Não foi possível ler o CSV com separadores comuns.")


# =========================
# Classificação do dataset
# =========================

def classify_dataset(data_obj):
    """
    Retorna 'spatial' ou 'analytical'
    """
    if isinstance(data_obj, gpd.GeoDataFrame):
        return "spatial"

    if isinstance(data_obj, pd.DataFrame):
        if _has_lat_lon_columns(data_obj):
            return "spatial"
        if _has_wkt_geometry_column(data_obj):
            return "spatial"
        return "analytical"

    return "unknown"


def _has_lat_lon_columns(df: pd.DataFrame) -> bool:
    cols = [c.strip().lower() for c in df.columns]

    lat_candidates = {"lat", "latitude", "y"}
    lon_candidates = {"lon", "lng", "long", "longitude", "x"}

    has_lat = any(c in lat_candidates for c in cols)
    has_lon = any(c in lon_candidates for c in cols)
    return has_lat and has_lon


def _has_wkt_geometry_column(df: pd.DataFrame) -> bool:
    for col in df.columns:
        if str(col).strip().lower() in {"geometry", "geom", "wkt"}:
            sample = df[col].dropna().astype(str).head(5).tolist()
            if not sample:
                continue
            if any(
                s.upper().startswith(("POINT", "LINESTRING", "POLYGON", "MULTIPOLYGON", "MULTILINESTRING"))
                for s in sample
            ):
                return True
    return False


# =========================
# Conversão para espacial
# =========================

def ensure_wgs84(data_obj):
    """
    Garante GeoDataFrame em EPSG:4326.
    """
    if isinstance(data_obj, gpd.GeoDataFrame):
        gdf = data_obj.copy()
        if gdf.crs is None:
            # Melhor chute para arquivos sem CRS (ajuste isso conforme sua realidade)
            gdf = gdf.set_crs(epsg=4326, allow_override=True)
        else:
            gdf = gdf.to_crs(epsg=4326)
        return gdf

    if isinstance(data_obj, pd.DataFrame):
        df = data_obj.copy()

        if _has_lat_lon_columns(df):
            return _df_latlon_to_gdf(df)

        if _has_wkt_geometry_column(df):
            return _df_wkt_to_gdf(df)

    raise ValueError("Não foi possível converter o dado para espacial.")


def _df_latlon_to_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    col_map = {c.lower().strip(): c for c in df.columns}

    lat_col = None
    lon_col = None

    for candidate in ["lat", "latitude", "y"]:
        if candidate in col_map:
            lat_col = col_map[candidate]
            break

    for candidate in ["lon", "lng", "long", "longitude", "x"]:
        if candidate in col_map:
            lon_col = col_map[candidate]
            break

    if lat_col is None or lon_col is None:
        raise ValueError("Colunas de latitude/longitude não encontradas.")

    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")

    df = df.dropna(subset=[lat_col, lon_col]).copy()

    geometry = [Point(xy) for xy in zip(df[lon_col], df[lat_col])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    return gdf


def _df_wkt_to_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    geom_col = None
    for col in df.columns:
        if str(col).strip().lower() in {"geometry", "geom", "wkt"}:
            geom_col = col
            break

    if geom_col is None:
        raise ValueError("Coluna WKT não encontrada.")

    df = df.copy()
    df["geometry"] = df[geom_col].astype(str).apply(wkt.loads)
    gdf = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
    return gdf


# =========================
# Normalização de texto (PT-BR)
# =========================

def _normalize_join_value(value) -> str:
    """
    Normaliza valor para comparação de chaves em joins:
    - None/NaN -> ''
    - converte para string
    - strip
    - colapsa espaços múltiplos
    - upper
    - remove acentos/diacríticos
    - remove caracteres de controle invisíveis comuns

    Ex:
      ' Ceilândia ' -> 'CEILANDIA'
      'núcleo   bandeirante' -> 'NUCLEO BANDEIRANTE'
    """
    if pd.isna(value):
        return ""

    text = str(value)

    # remove chars invisíveis comuns (inclui NBSP)
    text = text.replace("\u00A0", " ")  # non-breaking space
    text = text.replace("\u200B", "")   # zero-width space

    # trim + colapsa espaços
    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    # upper
    text = text.upper()

    # remove acentos (NFKD -> remove combining marks)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))

    return text


def _build_normalized_key_series(series: pd.Series) -> pd.Series:
    """
    Aplica normalização robusta para uso em joins.
    """
    return series.map(_normalize_join_value)


# =========================
# Utilidades de mapa
# =========================

def get_map_center(gdf: gpd.GeoDataFrame):
    """
    Retorna centro aproximado [lat, lon].
    """
    if gdf.empty:
        return [-15.793889, -47.882778]

    bounds = gdf.total_bounds  # minx, miny, maxx, maxy
    minx, miny, maxx, maxy = bounds
    center_lat = (miny + maxy) / 2
    center_lon = (minx + maxx) / 2
    return [center_lat, center_lon]


def add_geodataframe_to_map(fmap: folium.Map, gdf: gpd.GeoDataFrame, layer_name="Camada"):
    """
    Adiciona GeoDataFrame ao Folium.
    """
    gdf = gdf.copy()

    # Cria campos seguros para popup (evita geometry gigante)
    popup_cols = [c for c in gdf.columns if c != "geometry"][:8]

    folium.GeoJson(
        data=gdf.to_json(),
        name=layer_name,
        tooltip=folium.GeoJsonTooltip(fields=popup_cols, aliases=popup_cols, localize=True),
        popup=folium.GeoJsonPopup(fields=popup_cols, aliases=popup_cols, localize=True),
        style_function=lambda x: {
            "fillOpacity": 0.25,
            "weight": 2
        }
    ).add_to(fmap)


# =========================
# Join tabela analítica -> espacial
# =========================

def try_join_analytical_to_spatial(
    spatial_gdf: gpd.GeoDataFrame,
    analytical_df: pd.DataFrame,
    spatial_key: str,
    analytical_key: str,
    how: str = "left"
) -> gpd.GeoDataFrame:
    """
    Faz join por coluna com normalização robusta (PT-BR).

    Estratégia:
    - mantém colunas originais intactas para visualização
    - cria chaves temporárias normalizadas para comparação
    """
    if spatial_key not in spatial_gdf.columns:
        raise ValueError(f"Coluna '{spatial_key}' não existe na camada espacial.")

    if analytical_key not in analytical_df.columns:
        raise ValueError(f"Coluna '{analytical_key}' não existe na tabela analítica.")

    gdf = spatial_gdf.copy()
    df = analytical_df.copy()

    # Evita duplicar coluna geometry do lado analítico (se existir por acaso)
    df = df.drop(columns=["geometry"], errors="ignore")

    # Cria chaves temporárias normalizadas (sem destruir o valor original)
    gdf["_join_key_norm"] = _build_normalized_key_series(gdf[spatial_key])
    df["_join_key_norm"] = _build_normalized_key_series(df[analytical_key])

    # Join pela chave normalizada
    joined = gdf.merge(
        df,
        on="_join_key_norm",
        how=how,
        suffixes=("", "_tab")
    )

    # Remove chave técnica temporária
    joined = joined.drop(columns=["_join_key_norm"], errors="ignore")

    return joined