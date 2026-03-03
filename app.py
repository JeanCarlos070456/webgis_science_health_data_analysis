import hashlib
import streamlit as st
import pandas as pd
import geopandas as gpd
import folium
from streamlit_folium import st_folium

from sidebar import render_sidebar
from processing_data import (
    load_uploaded_file,
    classify_dataset,
    ensure_wgs84,
    get_map_center,
    add_geodataframe_to_map,
    try_join_analytical_to_spatial
)

st.set_page_config(page_title="Mapa Analítico", layout="wide")

st.title("🗺️ Mapa Analítico")
st.caption("Upload de dados espaciais e analíticos para visualização, múltiplas camadas e união (join).")


# =========================
# Estado (novo modelo multi)
# =========================
if "spatial_layers" not in st.session_state:
    # lista de dicts: {id, name, gdf, active}
    st.session_state.spatial_layers = []

if "analytical_tables" not in st.session_state:
    # lista de dicts: {id, name, df, active}
    st.session_state.analytical_tables = []

if "processed_upload_signatures" not in st.session_state:
    # evita reprocessar arquivos iguais em reruns
    st.session_state.processed_upload_signatures = set()

if "join_diagnostics" not in st.session_state:
    st.session_state.join_diagnostics = None

# compatibilidade com seu fluxo antigo (não usado como fonte principal agora)
if "spatial_gdf" not in st.session_state:
    st.session_state.spatial_gdf = None

if "analytical_df" not in st.session_state:
    st.session_state.analytical_df = None


# =========================
# Helpers de estrutura
# =========================
def _make_file_signature(uploaded_file) -> str:
    """
    Assinatura simples por nome + tamanho.
    Evita reprocessamento no rerun.
    """
    size = getattr(uploaded_file, "size", None)
    return f"{uploaded_file.name}::{size}"


def _safe_layer_id(prefix: str, name: str) -> str:
    base = f"{prefix}:{name}"
    h = hashlib.md5(base.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{h}"


def _list_active_spatial_layers():
    return [lyr for lyr in st.session_state.spatial_layers if lyr.get("active", True)]


def _list_active_analytical_tables():
    return [tbl for tbl in st.session_state.analytical_tables if tbl.get("active", True)]


def _find_spatial_layer_by_id(layer_id: str):
    for lyr in st.session_state.spatial_layers:
        if lyr["id"] == layer_id:
            return lyr
    return None


def _find_table_by_id(table_id: str):
    for tbl in st.session_state.analytical_tables:
        if tbl["id"] == table_id:
            return tbl
    return None


def _get_any_spatial_for_sidebar_columns():
    """
    Usa a primeira camada espacial ativa; se não houver, usa a primeira disponível.
    """
    active = _list_active_spatial_layers()
    if active:
        return active[0]["gdf"]
    if st.session_state.spatial_layers:
        return st.session_state.spatial_layers[0]["gdf"]
    return None


def _get_any_analytical_for_sidebar_columns():
    active = _list_active_analytical_tables()
    if active:
        return active[0]["df"]
    if st.session_state.analytical_tables:
        return st.session_state.analytical_tables[0]["df"]
    return None


def _get_numeric_columns_from_spatial(gdf: gpd.GeoDataFrame):
    if gdf is None or gdf.empty:
        return []
    cols = [c for c in gdf.columns if c != "geometry"]
    if not cols:
        return []
    return gdf[cols].select_dtypes(include=["number"]).columns.tolist()


def _resolve_style_mode(gdf: gpd.GeoDataFrame, style_column: str, requested_mode: str):
    if gdf is None or style_column is None or style_column not in gdf.columns:
        return None
    if requested_mode == "Automático":
        return "Gradiente" if pd.api.types.is_numeric_dtype(gdf[style_column]) else "Categórico"
    return requested_mode


def _compute_join_diagnostics(before_gdf: gpd.GeoDataFrame, after_gdf: gpd.GeoDataFrame, analytical_df: pd.DataFrame):
    try:
        before_cols = set(before_gdf.columns)
        after_cols = set(after_gdf.columns)
        analytical_cols = set(analytical_df.columns) - {"geometry"}

        new_cols = [c for c in (after_cols - before_cols) if c in analytical_cols or c.endswith("_tab")]

        total_spatial_before = len(before_gdf)
        total_spatial_after = len(after_gdf)
        total_analytical = len(analytical_df)

        if total_spatial_after == 0:
            matched_rows = 0
            unmatched_rows = 0
            match_rate = 0.0
        elif new_cols:
            matched_mask = after_gdf[new_cols].notna().any(axis=1)
            matched_rows = int(matched_mask.sum())
            unmatched_rows = int(total_spatial_after - matched_rows)
            match_rate = round((matched_rows / total_spatial_after) * 100, 2)
        else:
            candidate_cols = [c for c in after_gdf.columns if c != "geometry" and c in analytical_cols]
            if candidate_cols:
                matched_mask = after_gdf[candidate_cols].notna().any(axis=1)
                matched_rows = int(matched_mask.sum())
                unmatched_rows = int(total_spatial_after - matched_rows)
                match_rate = round((matched_rows / total_spatial_after) * 100, 2)
            else:
                matched_rows = None
                unmatched_rows = None
                match_rate = None

        return {
            "total_spatial_before": total_spatial_before,
            "total_spatial_after": total_spatial_after,
            "total_analytical": total_analytical,
            "new_join_columns": new_cols,
            "matched_rows": matched_rows,
            "unmatched_rows": unmatched_rows,
            "match_rate": match_rate,
        }
    except Exception as e:
        return {"error": str(e)}


# =========================
# Estilo visual (fallback local)
# =========================
def _build_basic_styled_geojson(
    fmap: folium.Map,
    gdf: gpd.GeoDataFrame,
    layer_name: str,
    style_column: str | None,
    style_mode: str | None,
    use_random_colors: bool,
    color_gradient: str | None,
    point_radius: int | None,
    point_opacity: float | None,
    polygon_fill_opacity: float | None,
    line_weight: int | None,
    n_classes: int | None = None,
):
    import hashlib as _hashlib

    gdf = gdf.copy()
    popup_cols = [c for c in gdf.columns if c != "geometry"][:8]

    point_radius = 6 if point_radius is None else point_radius
    point_opacity = 0.8 if point_opacity is None else point_opacity
    polygon_fill_opacity = 0.35 if polygon_fill_opacity is None else polygon_fill_opacity
    line_weight = 2 if line_weight is None else line_weight
    n_classes = 5 if n_classes is None else int(n_classes)

    categorical_palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173"
    ]

    gradient_palettes = {
        "Blues":   ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"],
        "Greens":  ["#f7fcf5", "#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#41ab5d", "#238b45", "#006d2c", "#00441b"],
        "Greys":   ["#ffffff", "#f0f0f0", "#d9d9d9", "#bdbdbd", "#969696", "#737373", "#525252", "#252525", "#000000"],
        "Reds":    ["#fff5f0", "#fee0d2", "#fcbba1", "#fc9272", "#fb6a4a", "#ef3b2c", "#cb181d", "#a50f15", "#67000d"],
        "Viridis": ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b"],
        "Turbo":   ["#30123b", "#4145ab", "#4675ed", "#39a2fc", "#1bcfd4", "#24eca6", "#61fc6c", "#a4fc3b", "#d1e834"],
        "Cividis": ["#00204c", "#123570", "#3b496c", "#575d6d", "#707173", "#8a8678", "#a59c74", "#c3b369", "#e8cc56"],
        "Magma":   ["#000004", "#180f3d", "#440f76", "#721f81", "#9e2f7f", "#cd4071", "#f1605d", "#fd9668", "#feca8d"],
        "Spectral":["#9e0142", "#d53e4f", "#f46d43", "#fdae61", "#fee08b", "#e6f598", "#abdda4", "#66c2a5", "#3288bd"],
        "RdGy":    ["#67001f", "#b2182b", "#d6604d", "#f4a582", "#fddbc7", "#e0e0e0", "#bababa", "#878787", "#4d4d4d"],
        "Mako":    ["#0b0405", "#1f0c29", "#35265b", "#3f4788", "#3969ac", "#2f8fbd", "#35b6b6", "#6ad6a6", "#b5e384"],
        "Rocket":  ["#03051a", "#221331", "#451c47", "#6a1f56", "#932667", "#bc3754", "#dd513a", "#f37819", "#f6b48f"],
    }
    gradient_palette_default = gradient_palettes.get(color_gradient, gradient_palettes["Blues"])

    def stable_color_for_category(value):
        if pd.isna(value):
            return "#9e9e9e"
        txt = str(value)
        h = _hashlib.md5(txt.encode("utf-8")).hexdigest()
        idx = int(h[:8], 16) % len(categorical_palette)
        return categorical_palette[idx]

    value_to_color = {}
    if style_column and style_mode == "Gradiente" and style_column in gdf.columns:
        series = pd.to_numeric(gdf[style_column], errors="coerce")
        valid = series.dropna()

        if not valid.empty:
            try:
                target_bins = max(3, min(int(n_classes), 12))
                target_bins = min(target_bins, int(valid.nunique())) if valid.nunique() > 0 else 3
                target_bins = max(target_bins, 1)

                if target_bins == 1:
                    single_color = gradient_palette_default[-1]
                    def gradient_color(v):
                        return single_color if not pd.isna(v) else "#bdbdbd"
                else:
                    bins = pd.qcut(valid, q=target_bins, duplicates="drop")
                    categories = bins.cat.categories
                    colors = gradient_palette_default
                    if len(categories) > len(colors):
                        mult = (len(categories) // len(colors)) + 1
                        colors = (colors * mult)[:len(categories)]
                    else:
                        if len(categories) > 1 and len(colors) > len(categories):
                            idxs = [round(i * (len(colors)-1) / (len(categories)-1)) for i in range(len(categories))]
                            colors = [colors[i] for i in idxs]
                        else:
                            colors = colors[:len(categories)]

                    for cat, color in zip(categories, colors):
                        value_to_color[cat] = color

                    def gradient_color(v):
                        if pd.isna(v):
                            return "#bdbdbd"
                        for cat, color in value_to_color.items():
                            if v in cat:
                                return color
                        return "#bdbdbd"
            except Exception:
                def gradient_color(v):
                    return gradient_palette_default[-2] if not pd.isna(v) else "#bdbdbd"
        else:
            def gradient_color(v):
                return "#bdbdbd"
    else:
        def gradient_color(v):
            return gradient_palette_default[-2]

    if "geometry" not in gdf.columns:
        folium.GeoJson(data=gdf.to_json(), name=layer_name).add_to(fmap)
        return

    geom_types = set(gdf.geometry.geom_type.dropna().astype(str).str.lower().unique().tolist())
    only_points = geom_types.issubset({"point", "multipoint"}) if geom_types else False

    has_style_col = style_column is not None and style_column in gdf.columns and style_mode in {"Categórico", "Gradiente"}

    if only_points:
        fg = folium.FeatureGroup(name=layer_name, show=True)

        for _, row in gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue

            color = "#3388ff"
            if has_style_col:
                val = row.get(style_column)
                if style_mode == "Categórico":
                    color = stable_color_for_category(val)
                elif style_mode == "Gradiente":
                    color = gradient_color(pd.to_numeric(val, errors="coerce"))

            popup_lines = []
            for c in popup_cols:
                try:
                    popup_lines.append(f"<b>{c}</b>: {row.get(c)}")
                except Exception:
                    pass
            popup_html = "<br>".join(popup_lines) if popup_lines else "Sem atributos"

            if geom.geom_type == "MultiPoint":
                for pt in geom.geoms:
                    folium.CircleMarker(
                        location=[pt.y, pt.x],
                        radius=point_radius,
                        color=color,
                        weight=line_weight,
                        fill=True,
                        fill_color=color,
                        fill_opacity=point_opacity,
                        popup=folium.Popup(popup_html, max_width=320),
                    ).add_to(fg)
            else:
                folium.CircleMarker(
                    location=[geom.y, geom.x],
                    radius=point_radius,
                    color=color,
                    weight=line_weight,
                    fill=True,
                    fill_color=color,
                    fill_opacity=point_opacity,
                    popup=folium.Popup(popup_html, max_width=320),
                ).add_to(fg)

        fg.add_to(fmap)
        return

    def style_function(feature):
        color = "#3388ff"
        fill_color = "#3388ff"

        if has_style_col:
            props = feature.get("properties", {})
            val = props.get(style_column)

            if style_mode == "Categórico":
                color = stable_color_for_category(val)
                fill_color = color
            elif style_mode == "Gradiente":
                try:
                    num_val = pd.to_numeric(val, errors="coerce")
                except Exception:
                    num_val = None
                color = gradient_color(num_val)
                fill_color = color

        return {
            "color": color,
            "weight": line_weight,
            "fillColor": fill_color,
            "fillOpacity": polygon_fill_opacity,
        }

    folium.GeoJson(
        data=gdf.to_json(),
        name=layer_name,
        tooltip=folium.GeoJsonTooltip(fields=popup_cols, aliases=popup_cols, localize=True),
        popup=folium.GeoJsonPopup(fields=popup_cols, aliases=popup_cols, localize=True),
        style_function=style_function,
    ).add_to(fmap)


# =========================
# Dados para sidebar (compatível com sua sidebar atual)
# =========================
sample_spatial = _get_any_spatial_for_sidebar_columns()
sample_analytical = _get_any_analytical_for_sidebar_columns()

spatial_columns = list(sample_spatial.columns) if sample_spatial is not None else []
analytical_columns = list(sample_analytical.columns) if sample_analytical is not None else []
analytical_numeric_columns = (
    sample_analytical.select_dtypes(include=["number"]).columns.tolist()
    if sample_analytical is not None else []
)
spatial_numeric_columns = _get_numeric_columns_from_spatial(sample_spatial)

sidebar_state = render_sidebar(
    spatial_columns=spatial_columns,
    analytical_columns=analytical_columns,
    analytical_numeric_columns=list(set(analytical_numeric_columns + spatial_numeric_columns)),
    has_spatial=sample_spatial is not None,
    has_analytical=sample_analytical is not None,
)

# Compatibilidade:
# - sidebar antiga: "uploaded_file" (1 arquivo)
# - sidebar nova (se você ajustar): "uploaded_files" (vários)
uploaded_files = sidebar_state.get("uploaded_files")
if uploaded_files is None:
    single = sidebar_state.get("uploaded_file")
    uploaded_files = [single] if single is not None else []

show_table_preview = sidebar_state.get("show_table_preview", True)
max_preview_rows = sidebar_state.get("max_preview_rows", 10)

# Estilo
style_enabled = sidebar_state.get("style_enabled", False)
style_column = sidebar_state.get("style_column")
style_mode_requested = sidebar_state.get("style_mode")
color_gradient = sidebar_state.get("color_gradient")
use_random_colors = sidebar_state.get("use_random_colors", False)
n_classes = sidebar_state.get("n_classes", 5)
point_radius = sidebar_state.get("point_radius", 6)
point_opacity = sidebar_state.get("point_opacity", 0.8)
polygon_fill_opacity = sidebar_state.get("polygon_fill_opacity", 0.35)
line_weight = sidebar_state.get("line_weight", 2)


# =========================
# Processa uploads (multi)
# =========================
if uploaded_files:
    for uploaded_file in uploaded_files:
        if uploaded_file is None:
            continue

        signature = _make_file_signature(uploaded_file)
        if signature in st.session_state.processed_upload_signatures:
            continue

        try:
            data_obj = load_uploaded_file(uploaded_file)
            data_kind = classify_dataset(data_obj)

            if data_kind == "spatial":
                gdf = ensure_wgs84(data_obj)

                layer_name = uploaded_file.name
                layer_id = _safe_layer_id("spatial", layer_name)

                # evita duplicar nome/id
                exists = any(lyr["id"] == layer_id for lyr in st.session_state.spatial_layers)
                if not exists:
                    st.session_state.spatial_layers.append({
                        "id": layer_id,
                        "name": layer_name,
                        "gdf": gdf,
                        "active": True
                    })
                    st.success(f"Camada espacial carregada: {layer_name}")
                else:
                    st.info(f"Camada já carregada (ignorada): {layer_name}")

                # compat legado (aponta para última camada carregada)
                st.session_state.spatial_gdf = gdf

            elif data_kind == "analytical":
                df = data_obj

                table_name = uploaded_file.name
                table_id = _safe_layer_id("table", table_name)

                exists = any(tbl["id"] == table_id for tbl in st.session_state.analytical_tables)
                if not exists:
                    st.session_state.analytical_tables.append({
                        "id": table_id,
                        "name": table_name,
                        "df": df,
                        "active": True
                    })
                    st.success(f"Tabela analítica carregada: {table_name}")
                else:
                    st.info(f"Tabela já carregada (ignorada): {table_name}")

                # compat legado
                st.session_state.analytical_df = df

            else:
                st.warning(f"Não foi possível classificar o arquivo: {uploaded_file.name}")

            st.session_state.processed_upload_signatures.add(signature)

        except Exception as e:
            st.error(f"Erro ao processar '{uploaded_file.name}': {e}")


# =========================
# Painel de gerenciamento (ativar/desativar)
# =========================
with st.expander("🧰 Gerenciar camadas e tabelas (ativar/desativar)", expanded=True):
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Camadas espaciais")
        if st.session_state.spatial_layers:
            for i, lyr in enumerate(st.session_state.spatial_layers):
                c1, c2 = st.columns([0.12, 0.88])
                with c1:
                    lyr["active"] = st.checkbox(
                        "Ativa",
                        value=lyr.get("active", True),
                        key=f"spatial_active_{lyr['id']}",
                        label_visibility="collapsed"
                    )
                with c2:
                    gdf = lyr["gdf"]
                    geom_types = []
                    try:
                        geom_types = gdf.geometry.geom_type.dropna().unique().tolist()
                    except Exception:
                        pass
                    st.markdown(
                        f"**{lyr['name']}**  \n"
                        f"<small>Registros: {len(gdf)} | Geometrias: {', '.join(map(str, geom_types)) if geom_types else '-'}</small>",
                        unsafe_allow_html=True
                    )
        else:
            st.info("Nenhuma camada espacial carregada.")

    with col_b:
        st.markdown("### Tabelas analíticas")
        if st.session_state.analytical_tables:
            for i, tbl in enumerate(st.session_state.analytical_tables):
                c1, c2 = st.columns([0.12, 0.88])
                with c1:
                    tbl["active"] = st.checkbox(
                        "Ativa",
                        value=tbl.get("active", True),
                        key=f"table_active_{tbl['id']}",
                        label_visibility="collapsed"
                    )
                with c2:
                    df = tbl["df"]
                    st.markdown(
                        f"**{tbl['name']}**  \n"
                        f"<small>Linhas: {len(df)} | Colunas: {len(df.columns)}</small>",
                        unsafe_allow_html=True
                    )
        else:
            st.info("Nenhuma tabela analítica carregada.")


# =========================
# Seleção do alvo do estilo (qual camada estilizar)
# =========================
active_spatial_layers = _list_active_spatial_layers()
active_analytical_tables = _list_active_analytical_tables()

default_style_layer_id = active_spatial_layers[0]["id"] if active_spatial_layers else None

style_target_layer_id = None
if active_spatial_layers:
    style_target_options = {lyr["name"]: lyr["id"] for lyr in active_spatial_layers}
    style_target_layer_name = st.sidebar.selectbox(
        "Camada espacial alvo do estilo",
        options=list(style_target_options.keys()),
        index=0,
        key="style_target_layer_name"
    )
    style_target_layer_id = style_target_options[style_target_layer_name]
else:
    st.sidebar.caption("Carregue uma camada espacial para aplicar estilo.")


# =========================
# Layout principal
# =========================
col_map, col_info = st.columns([2.2, 1.0])

with col_map:
    st.subheader("Mapa")

    if active_spatial_layers:
        # centro usando bounding box combinado das camadas ativas
        try:
            combined = pd.concat([lyr["gdf"].to_crs(4326) for lyr in active_spatial_layers], ignore_index=True)
            combined_gdf = gpd.GeoDataFrame(combined, geometry="geometry", crs="EPSG:4326")
            center = get_map_center(combined_gdf)
        except Exception:
            center = get_map_center(active_spatial_layers[0]["gdf"])

        fmap = folium.Map(location=center, zoom_start=11, control_scale=True)

        for lyr in active_spatial_layers:
            gdf = lyr["gdf"]
            layer_name = lyr["name"]

            apply_style_here = (
                style_enabled
                and style_column
                and style_target_layer_id is not None
                and lyr["id"] == style_target_layer_id
                and style_column in gdf.columns
            )

            if apply_style_here:
                resolved_style_mode = _resolve_style_mode(gdf, style_column, style_mode_requested)
                if resolved_style_mode in {"Categórico", "Gradiente"}:
                    _build_basic_styled_geojson(
                        fmap=fmap,
                        gdf=gdf,
                        layer_name=layer_name,
                        style_column=style_column,
                        style_mode=resolved_style_mode,
                        use_random_colors=use_random_colors,
                        color_gradient=color_gradient,
                        point_radius=point_radius,
                        point_opacity=point_opacity,
                        polygon_fill_opacity=polygon_fill_opacity,
                        line_weight=line_weight,
                        n_classes=n_classes,
                    )
                else:
                    add_geodataframe_to_map(fmap, gdf, layer_name=layer_name)
            else:
                add_geodataframe_to_map(fmap, gdf, layer_name=layer_name)

        folium.LayerControl(collapsed=False).add_to(fmap)
        st_folium(fmap, width=None, height=620, returned_objects=[])

        if style_enabled and style_column and style_target_layer_id:
            target = _find_spatial_layer_by_id(style_target_layer_id)
            if target:
                st.caption(
                    f"Estilo aplicado na camada **{target['name']}** → coluna: **{style_column}** | "
                    f"modo: **{style_mode_requested}** | paleta: **{color_gradient}**"
                )
    else:
        fmap = folium.Map(location=[-15.793889, -47.882778], zoom_start=4, control_scale=True)
        st.info("Nenhuma camada espacial ativa. Carregue arquivos e ative pelo painel de gerenciamento.")
        st_folium(fmap, width=None, height=620)

with col_info:
    st.subheader("Status")

    st.markdown("**Camadas espaciais**")
    st.write(f"Total: {len(st.session_state.spatial_layers)}")
    st.write(f"Ativas: {len(active_spatial_layers)}")

    st.markdown("**Tabelas analíticas**")
    st.write(f"Total: {len(st.session_state.analytical_tables)}")
    st.write(f"Ativas: {len(active_analytical_tables)}")

    st.markdown("---")
    st.markdown("**Estilo do mapa**")
    if style_enabled:
        st.write("Ativo: Sim")
        st.write(f"Coluna: {style_column if style_column else '-'}")
        st.write(f"Modo: {style_mode_requested if style_mode_requested else '-'}")
        st.write(f"Paleta: {color_gradient if color_gradient else '-'}")
        st.write(f"Random color: {'Sim' if use_random_colors else 'Não'}")
        st.write(f"Classes: {n_classes}")
    else:
        st.write("Ativo: Não")

    if st.session_state.join_diagnostics:
        jd = st.session_state.join_diagnostics
        st.markdown("---")
        st.markdown("**Diagnóstico do Join**")
        if "error" in jd:
            st.warning(f"Falha no diagnóstico: {jd['error']}")
        else:
            st.write(f"Espacial (antes): {jd.get('total_spatial_before', '-')}")
            st.write(f"Espacial (depois): {jd.get('total_spatial_after', '-')}")
            st.write(f"Tabela analítica: {jd.get('total_analytical', '-')}")
            if jd.get("matched_rows") is not None:
                st.write(f"Com correspondência: {jd.get('matched_rows')}")
                st.write(f"Sem correspondência: {jd.get('unmatched_rows')}")
                st.write(f"Taxa: {jd.get('match_rate')}%")


# =========================
# Área de união (join) - agora multi
# =========================
st.markdown("---")
st.subheader("União (Join) entre camada espacial e tabela analítica")

if active_spatial_layers and active_analytical_tables:
    c0, c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.1, 0.8, 0.8])

    with c0:
        spatial_layer_options = {lyr["name"]: lyr["id"] for lyr in active_spatial_layers}
        selected_spatial_layer_name = st.selectbox(
            "Camada espacial",
            options=list(spatial_layer_options.keys()),
            key="join_spatial_layer_name"
        )
        selected_spatial_layer_id = spatial_layer_options[selected_spatial_layer_name]
        selected_spatial_layer = _find_spatial_layer_by_id(selected_spatial_layer_id)

    with c1:
        analytical_table_options = {tbl["name"]: tbl["id"] for tbl in active_analytical_tables}
        selected_analytical_table_name = st.selectbox(
            "Tabela analítica",
            options=list(analytical_table_options.keys()),
            key="join_analytical_table_name"
        )
        selected_analytical_table_id = analytical_table_options[selected_analytical_table_name]
        selected_analytical_table = _find_table_by_id(selected_analytical_table_id)

    spatial_gdf_for_join = selected_spatial_layer["gdf"] if selected_spatial_layer else None
    analytical_df_for_join = selected_analytical_table["df"] if selected_analytical_table else None

    with c2:
        spatial_key = st.selectbox(
            "Chave (camada espacial)",
            options=list(spatial_gdf_for_join.columns) if spatial_gdf_for_join is not None else [],
            key="spatial_key_multi"
        )

    with c3:
        analytical_key = st.selectbox(
            "Chave (tabela)",
            options=list(analytical_df_for_join.columns) if analytical_df_for_join is not None else [],
            key="analytical_key_multi"
        )

    with c4:
        join_type = st.selectbox(
            "Join",
            ["left", "inner"],
            index=0,
            key="join_type_multi"
        )

    c_btn1, c_btn2 = st.columns([1, 2])

    with c_btn1:
        apply_join_clicked = st.button("Aplicar união", type="primary", key="apply_join_multi")

    with c_btn2:
        overwrite_target = st.checkbox(
            "Substituir camada espacial original pelo resultado",
            value=True,
            help="Se desmarcar, cria uma nova camada espacial com sufixo '_join'."
        )

    if apply_join_clicked:
        try:
            if selected_spatial_layer is None or selected_analytical_table is None:
                st.error("Selecione uma camada espacial e uma tabela analítica.")
            else:
                spatial_before = selected_spatial_layer["gdf"].copy()
                joined_gdf = try_join_analytical_to_spatial(
                    spatial_gdf=selected_spatial_layer["gdf"],
                    analytical_df=selected_analytical_table["df"],
                    spatial_key=spatial_key,
                    analytical_key=analytical_key,
                    how=join_type
                )

                if overwrite_target:
                    selected_spatial_layer["gdf"] = joined_gdf
                    target_name_for_msg = selected_spatial_layer["name"]
                else:
                    new_name = f"{selected_spatial_layer['name']}_join_{selected_analytical_table['name']}"
                    new_id = _safe_layer_id("spatial", new_name)
                    st.session_state.spatial_layers.append({
                        "id": new_id,
                        "name": new_name,
                        "gdf": joined_gdf,
                        "active": True
                    })
                    target_name_for_msg = new_name

                # compat legado (último join)
                st.session_state.spatial_gdf = joined_gdf
                st.session_state.analytical_df = selected_analytical_table["df"]

                st.session_state.join_diagnostics = _compute_join_diagnostics(
                    before_gdf=spatial_before,
                    after_gdf=joined_gdf,
                    analytical_df=selected_analytical_table["df"]
                )

                jd = st.session_state.join_diagnostics or {}
                if jd.get("matched_rows") is not None:
                    st.success(
                        f"União aplicada com sucesso em **{target_name_for_msg}**. "
                        f"Correspondências: {jd['matched_rows']} ({jd['match_rate']}%)."
                    )
                else:
                    st.success(f"União aplicada com sucesso em **{target_name_for_msg}**.")

        except Exception as e:
            st.error(f"Erro ao unir dados: {e}")
else:
    st.caption("Para habilitar a união, carregue e ative pelo menos 1 camada espacial e 1 tabela analítica.")


# =========================
# Pré-visualização dos dados (multi)
# =========================
if show_table_preview:
    st.markdown("---")
    st.subheader("Pré-visualização dos dados")

    tab1, tab2 = st.tabs(["Camadas espaciais (atributos)", "Tabelas analíticas"])

    with tab1:
        if st.session_state.spatial_layers:
            spatial_preview_options = {lyr["name"]: lyr["id"] for lyr in st.session_state.spatial_layers}
            selected_preview_spatial_name = st.selectbox(
                "Escolha a camada espacial para prévia",
                options=list(spatial_preview_options.keys()),
                key="preview_spatial_name"
            )
            selected_preview_spatial = _find_spatial_layer_by_id(spatial_preview_options[selected_preview_spatial_name])

            if selected_preview_spatial:
                gdf_preview = selected_preview_spatial["gdf"].copy()
                if "geometry" in gdf_preview.columns:
                    gdf_preview["geometry"] = gdf_preview.geometry.astype(str).str.slice(0, 120) + "..."
                st.dataframe(gdf_preview.head(max_preview_rows), use_container_width=True)
        else:
            st.info("Nenhuma camada espacial carregada.")

    with tab2:
        if st.session_state.analytical_tables:
            analytical_preview_options = {tbl["name"]: tbl["id"] for tbl in st.session_state.analytical_tables}
            selected_preview_table_name = st.selectbox(
                "Escolha a tabela analítica para prévia",
                options=list(analytical_preview_options.keys()),
                key="preview_table_name"
            )
            selected_preview_table = _find_table_by_id(analytical_preview_options[selected_preview_table_name])

            if selected_preview_table:
                st.dataframe(selected_preview_table["df"].head(max_preview_rows), use_container_width=True)
        else:
            st.info("Nenhuma tabela analítica carregada.")