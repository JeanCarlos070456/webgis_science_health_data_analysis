import streamlit as st

SUPPORTED_TYPES = [
    "zip",      # shapefile zipado
    "csv",
    "xlsx",
    "xls",
    "geojson",
    "json",
    "parquet"
]

# Paletas de gradiente (compatíveis com branca/folium colormap ou mapeamento manual)
COLOR_GRADIENT_OPTIONS = [
    "Blues",
    "Cividis",
    "Greens",
    "Greys",
    "Magma",
    "Mako",
    "RdGy",
    "Reds",
    "Rocket",
    "Spectral",
    "Turbo",
    "Viridis"
]

# Cores para categóricas (modo random pode usar essa base e embaralhar)
CATEGORICAL_BASE_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173"
]


def render_sidebar(
    spatial_columns=None,
    analytical_columns=None,
    analytical_numeric_columns=None,
    has_spatial=False,
    has_analytical=False,
):
    """
    Sidebar de upload + controles.
    Recebe colunas disponíveis para habilitar estilização do mapa.
    """
    spatial_columns = spatial_columns or []
    analytical_columns = analytical_columns or []
    analytical_numeric_columns = analytical_numeric_columns or []

    with st.sidebar:
        st.header("📦 Upload de dados")

        st.markdown(
            """
            **Formatos aceitos (v1):**
            - ZIP (Shapefile)
            - CSV
            - Excel (.xlsx / .xls)
            - GeoJSON
            - Parquet
            """
        )

        st.caption("Você pode carregar múltiplas camadas espaciais e múltiplas tabelas analíticas.")

        # Upload separado por intenção (melhor UX), mas o processamento no app.py decide o tipo final
        uploaded_spatial_files = st.file_uploader(
            "Camadas espaciais (múltiplos arquivos)",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            help="Ex.: ZIP (Shapefile), GeoJSON, CSV com lat/lon ou WKT. Você pode enviar vários arquivos."
        )

        uploaded_analytical_files = st.file_uploader(
            "Tabelas analíticas (múltiplos arquivos)",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            help="Ex.: CSV/Excel/Parquet. Você pode enviar várias tabelas."
        )

        # Lista consolidada (sem duplicar o mesmo objeto por nome/tamanho)
        uploaded_files = []
        seen_signatures = set()

        for f in (uploaded_spatial_files or []) + (uploaded_analytical_files or []):
            sig = f"{getattr(f, 'name', '')}::{getattr(f, 'size', '')}"
            if sig not in seen_signatures:
                uploaded_files.append(f)
                seen_signatures.add(sig)

        st.markdown("---")
        st.subheader("⚙️ Opções gerais")
        show_table_preview = st.checkbox("Mostrar prévia das tabelas", value=True)
        max_preview_rows = st.slider("Linhas na prévia", 5, 100, 10, step=5)

        st.markdown("---")
        st.subheader("🎨 Estilo do mapa")

        style_enabled = st.checkbox(
            "Ativar categorização/gradiente no mapa",
            value=False,
            help="Use uma coluna (preferencialmente após o join) para estilizar polígonos ou pontos."
        )

        style_mode = None
        style_source = None
        style_column = None
        color_gradient = None
        use_random_colors = False
        n_classes = None
        point_radius = None
        point_opacity = None
        polygon_fill_opacity = None
        line_weight = None

        # Colunas possíveis para estilo
        style_columns_all = []
        if has_spatial:
            # normalmente a estilização acontece sobre a camada espacial (inclusive com colunas vindas do join)
            style_columns_all = [c for c in spatial_columns if c != "geometry"]

        if style_enabled:
            if not has_spatial:
                st.warning("Carregue e ative ao menos uma camada espacial para habilitar o estilo no mapa.")
            else:
                st.caption("A estilização será aplicada na camada espacial selecionada no app (incluindo colunas trazidas pelo join).")

                # Fonte das colunas (deixa explícito para UX; no v1 usamos camada espacial)
                style_source = st.selectbox(
                    "Fonte da coluna de estilo",
                    options=["camada_espacial"],
                    index=0,
                    help="Após o join, as colunas analíticas passam a existir na camada espacial."
                )

                if style_columns_all:
                    style_column = st.selectbox(
                        "Coluna para categorizar/colorir",
                        options=style_columns_all,
                        help="Escolha a coluna usada para colorir os polígonos/pontos."
                    )
                else:
                    st.info("A camada espacial não possui colunas disponíveis para estilização.")

                style_mode = st.radio(
                    "Modo de coloração",
                    options=["Automático", "Categórico", "Gradiente"],
                    horizontal=False,
                    help="Automático tenta inferir pelo tipo da coluna (texto=categórico, número=gradiente)."
                )

                # Controles visuais
                point_radius = st.slider("Tamanho do ponto", 2, 20, 6)
                point_opacity = st.slider("Opacidade dos pontos", 0.1, 1.0, 0.8, 0.05)
                polygon_fill_opacity = st.slider("Opacidade do preenchimento (polígonos)", 0.0, 1.0, 0.35, 0.05)
                line_weight = st.slider("Espessura da borda", 1, 8, 2)

                st.markdown("**Configuração de cores**")

                use_random_colors = st.checkbox(
                    "Usar cores aleatórias (random color)",
                    value=False,
                    help="Mais útil para colunas categóricas. Para gradiente, normalmente use uma paleta contínua."
                )

                color_gradient = st.selectbox(
                    "Paleta / gradiente",
                    options=COLOR_GRADIENT_OPTIONS,
                    index=0,
                    help="Usado no modo gradiente. Também pode ser usado como base em categorias."
                )

                n_classes = st.slider(
                    "Número de classes (quando aplicável)",
                    3, 12, 5,
                    help="Para discretização de valores numéricos (ex.: 5 faixas)."
                )

                if style_column is not None and style_mode == "Gradiente":
                    if analytical_numeric_columns and style_column not in analytical_numeric_columns:
                        # Pode acontecer se a lista de numéricas veio da tabela analítica,
                        # mas a coluna está no spatial pós-join.
                        st.caption("⚠️ Se essa coluna não for numérica, o gradiente pode falhar e o sistema cair para categórico.")

        st.markdown("---")
        st.caption("Dica: você pode carregar várias camadas/tabelas e ativar/desativar no painel de gerenciamento do app.")

    return {
        # novo (multi)
        "uploaded_files": uploaded_files,
        "uploaded_spatial_files": uploaded_spatial_files or [],
        "uploaded_analytical_files": uploaded_analytical_files or [],

        # compatibilidade com app antigo (single)
        "uploaded_file": uploaded_files[0] if uploaded_files else None,

        "show_table_preview": show_table_preview,
        "max_preview_rows": max_preview_rows,

        # estilo do mapa
        "style_enabled": style_enabled,
        "style_source": style_source,                # v1: camada_espacial
        "style_column": style_column,
        "style_mode": style_mode,                    # Automático | Categórico | Gradiente
        "color_gradient": color_gradient,            # ex.: Blues, Viridis, Turbo
        "use_random_colors": use_random_colors,
        "n_classes": n_classes,
        "point_radius": point_radius,
        "point_opacity": point_opacity,
        "polygon_fill_opacity": polygon_fill_opacity,
        "line_weight": line_weight,
    }