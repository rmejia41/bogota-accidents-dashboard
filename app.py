from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html
import dash_bootstrap_components as dbc
from flask_caching import Cache

# =============================================================================
# CONFIG
# =============================================================================
GITHUB_EXCEL_URL = os.getenv(
    "BOGOTA_GITHUB_URL",
    "https://github.com/rmejia41/open_datasets/raw/main/siniestros%20bogota.xlsx",
).strip()

# Link displayed in the footer (requested)
DATA_SOURCE_URL = "https://www.datos.gov.co/"

DATE_FORMAT = "%d/%m/%Y"   # e.g., 19/11/2020
TIME_FORMAT = "%H:%M:%S"   # e.g., 13:45:00 (use "%H:%M" if no seconds)

COL_YEAR = "ANO_OCURRENCIA_ACC"
COL_SEVERITY = "GRAVEDAD"
COL_CLASS = "CLASE_ACC"
COL_LOCALITY = "LOCALIDAD"
COL_LAT = "LATITUD"
COL_LON = "LONGITUD"
COL_DATE = "date"
COL_TIME = "time"

# Cache (filesystem works locally and on Render; memory/redis also possible)
CACHE_TYPE = os.getenv("CACHE_TYPE", "filesystem")
CACHE_DIR = os.getenv("CACHE_DIR", ".cache")
CACHE_TIMEOUT = int(os.getenv("CACHE_TIMEOUT", "300"))

# Map defaults
DEFAULT_CENTER = {"lat": 4.7110, "lon": -74.0721}
DEFAULT_ZOOM = 10.5


# =============================================================================
# IO (GitHub RAW Excel)
# =============================================================================
def load_raw_dataframe_from_github(url: str) -> pd.DataFrame:
    """
    Load Excel directly from a GitHub RAW URL.
    Requires openpyxl installed.
    """
    if not url.lower().endswith((".xlsx", ".xlsm", ".xls")):
        raise ValueError(
            "BOGOTA_GITHUB_URL must end with .xlsx/.xlsm/.xls.\n"
            f"Got: {url}\n\n"
            "Use a GitHub RAW link, e.g.\n"
            "https://github.com/<user>/<repo>/raw/main/<file>.xlsx\n"
            "and encode spaces as %20."
        )
    return pd.read_excel(url, engine="openpyxl")


# =============================================================================
# PARSING HELPERS
# =============================================================================
def parse_date_series_strict(s: pd.Series) -> pd.Series:
    """Parse dates with a preferred strict format, then fallback day-first parsing."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    s_str = s.astype(str).str.strip()
    d_strict = pd.to_datetime(s_str, format=DATE_FORMAT, errors="coerce")
    if d_strict.isna().any():
        mask = d_strict.isna()
        d_strict.loc[mask] = pd.to_datetime(s_str[mask], errors="coerce", dayfirst=True)
    return d_strict


def parse_time_series_strict(s: pd.Series) -> pd.Series:
    """Parse times robustly (supports Excel fractional day, time objects, and strings)."""
    # Excel time as fraction of a day
    if pd.api.types.is_numeric_dtype(s):
        td = pd.to_timedelta(s, unit="D")
        base = pd.Timestamp("1970-01-01")
        return (base + td).dt.time

    # Already python time objects?
    try:
        if s.map(lambda x: hasattr(x, "hour") and hasattr(x, "minute")).mean() > 0.8:
            return s
    except Exception:
        pass

    s_str = s.astype(str).str.strip()
    t_strict = pd.to_datetime(s_str, format=TIME_FORMAT, errors="coerce")
    if t_strict.isna().any():
        mask = t_strict.isna()
        # fallback parsing (still safe; but only for values that failed strict parsing)
        t_strict.loc[mask] = pd.to_datetime(s_str[mask], errors="coerce")
    return t_strict.dt.time


def load_and_prepare_data(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Clean + standardize the dataframe.

    Fixes:
    - SettingWithCopyWarning: uses .copy() after filtering + .loc assignments
    - "Could not infer format" warning: avoids pd.to_datetime on ambiguous strings for hour extraction
    """
    required = {COL_YEAR, COL_SEVERITY, COL_CLASS, COL_LOCALITY, COL_LAT, COL_LON, COL_DATE, COL_TIME}
    missing = sorted(required - set(df_in.columns))
    if missing:
        raise ValueError(
            f"Excel is missing required columns: {missing}. "
            "Update COL_* constants in app.py to match your headers."
        )

    df = df_in.copy()

    df.loc[:, COL_LAT] = pd.to_numeric(df[COL_LAT], errors="coerce")
    df.loc[:, COL_LON] = pd.to_numeric(df[COL_LON], errors="coerce")
    df.loc[:, COL_YEAR] = pd.to_numeric(df[COL_YEAR], errors="coerce")

    # After filtering, explicitly copy to avoid SettingWithCopyWarning downstream
    df = df.dropna(subset=[COL_LAT, COL_LON, COL_YEAR, COL_LOCALITY]).copy()

    df.loc[:, "date_parsed"] = parse_date_series_strict(df[COL_DATE])
    df.loc[:, "time_parsed"] = parse_time_series_strict(df[COL_TIME])

    df.loc[:, COL_LOCALITY] = df[COL_LOCALITY].astype(str).str.strip().str.upper()
    df.loc[:, COL_SEVERITY] = df[COL_SEVERITY].astype(str).str.strip()
    df.loc[:, COL_CLASS] = df[COL_CLASS].astype(str).str.strip()

    df.loc[:, COL_YEAR] = df[COL_YEAR].astype(int)

    # Monthly bucket for trend
    df.loc[:, "month"] = df["date_parsed"].dt.to_period("M").dt.to_timestamp()

    # Display columns for hover
    df.loc[:, "date_str"] = df["date_parsed"].dt.strftime("%Y-%m-%d")
    df.loc[:, "time_str"] = df["time_parsed"].astype(str)

    # Extra policy context
    df.loc[:, "dow"] = df["date_parsed"].dt.day_name()

    def _hour_or_na(t):
        try:
            return int(t.hour)
        except Exception:
            return pd.NA

    df.loc[:, "hour"] = df["time_parsed"].apply(_hour_or_na).astype("Int64")
    df.loc[:, "lat_round"] = df[COL_LAT].round(5)
    df.loc[:, "lon_round"] = df[COL_LON].round(5)

    return df


# =============================================================================
# FIGURE HELPERS
# =============================================================================
def compute_center_and_zoom(points: pd.DataFrame) -> tuple[dict, float]:
    if points.empty:
        return DEFAULT_CENTER, DEFAULT_ZOOM

    lat_min, lat_max = points[COL_LAT].min(), points[COL_LAT].max()
    lon_min, lon_max = points[COL_LON].min(), points[COL_LON].max()

    center = {"lat": float((lat_min + lat_max) / 2), "lon": float((lon_min + lon_max) / 2)}
    span = max(float(lat_max - lat_min), float(lon_max - lon_min))

    if span <= 0.01:
        zoom = 14.5
    elif span <= 0.03:
        zoom = 13.5
    elif span <= 0.06:
        zoom = 12.8
    elif span <= 0.12:
        zoom = 12.0
    elif span <= 0.25:
        zoom = 11.2
    elif span <= 0.50:
        zoom = 10.5
    else:
        zoom = 9.5

    return center, zoom


def _scattermap_supports_cluster() -> bool:
    """
    Plotly is transitioning from Mapbox -> MapLibre.
    scattermapbox is deprecated; scattermap is the replacement.

    Clustering support can vary by plotly version; we enable it only if the property exists.
    """
    if not hasattr(go, "Scattermap"):
        return False
    valid_props = getattr(go.Scattermap, "_valid_props", None)
    return bool(valid_props and ("cluster" in valid_props))


def build_map_figure(dff: pd.DataFrame, clustering: bool = True) -> go.Figure:
    """
    Uses Scattermap (MapLibre) to avoid the Scattermapbox deprecation warning.
    """
    center, zoom = compute_center_and_zoom(dff)

    fig = go.Figure()

    # Scattermap (MapLibre)
    trace_kwargs = dict(
        lat=dff[COL_LAT],
        lon=dff[COL_LON],
        mode="markers",
        marker={"size": 7, "opacity": 0.65},
        customdata=dff[
            [COL_SEVERITY, COL_CLASS, COL_LOCALITY, "date_str", "dow", "time_str", "hour", "lat_round", "lon_round"]
        ].to_numpy(),
        hovertemplate=(
            "<b>Accident</b><br>"
            "Severity: %{customdata[0]}<br>"
            "Class: %{customdata[1]}<br>"
            "Locality: %{customdata[2]}<br>"
            "Date: %{customdata[3]} (%{customdata[4]})<br>"
            "Time: %{customdata[5]} (Hour %{customdata[6]})<br>"
            "Coords: (%{customdata[7]}, %{customdata[8]})<br>"
            "<extra></extra>"
        ),
    )

    # Enable clustering only if supported by the installed Plotly version
    if clustering and _scattermap_supports_cluster():
        trace_kwargs["cluster"] = {"enabled": True, "maxzoom": 14}

    if hasattr(go, "Scattermap"):
        fig.add_trace(go.Scattermap(**trace_kwargs))
        fig.update_layout(
            map={"style": "open-street-map", "center": center, "zoom": zoom},
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
            height=620,
        )
    else:
        # Fallback (older Plotly): will show a deprecation warning, but app still works
        fig.add_trace(go.Scattermapbox(**trace_kwargs))  # type: ignore[attr-defined]
        fig.update_layout(
            mapbox={"style": "open-street-map", "center": center, "zoom": zoom},
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
            height=620,
        )

    return fig


def build_trend_figure(dff: pd.DataFrame) -> go.Figure:
    trend = (
        dff.dropna(subset=["month"])
        .groupby("month", as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("month")
    )
    fig = px.line(trend, x="month", y="count", markers=True)
    fig.update_traces(hovertemplate="Month: %{x|%Y-%m}<br>Count: %{y:,}<extra></extra>")
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=320,
        xaxis_title="Month",
        yaxis_title="Accident count",
    )
    return fig


# =============================================================================
# APP INITIALIZATION (GitHub-only load)
# =============================================================================
RAW_DF = load_raw_dataframe_from_github(GITHUB_EXCEL_URL)
DF = load_and_prepare_data(RAW_DF)

YEAR_OPTIONS = ["All"] + sorted(DF[COL_YEAR].unique().tolist())
LOCALITY_OPTIONS_ALL = ["All"] + sorted(DF[COL_LOCALITY].unique().tolist())

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Bogotá Accidents Dashboard",
    suppress_callback_exceptions=True,
)
server = app.server

cache = Cache(
    app.server,
    config={
        "CACHE_TYPE": CACHE_TYPE,
        "CACHE_DIR": CACHE_DIR,
        "CACHE_DEFAULT_TIMEOUT": CACHE_TIMEOUT,
    },
)


# =============================================================================
# NAVBAR
# =============================================================================
navbar = dbc.Navbar(
    dbc.Container(
        [
            dbc.NavbarBrand("Bogotá Traffic Accidents", className="fw-semibold"),
            dbc.Nav(
                [
                    dbc.NavItem(dbc.NavLink("Dashboard", href="/", active="exact")),
                    dbc.NavItem(dbc.NavLink("About", href="/about", active="exact")),
                    dbc.NavItem(dbc.NavLink("Data Fields", href="/data", active="exact")),
                ],
                className="ms-auto",
                navbar=True,
                pills=True,
            ),
            html.Span("Interactive map and trends", className="text-light small ms-3 d-none d-md-inline"),
        ]
    ),
    color="primary",
    dark=True,
    className="mb-3",
)


# =============================================================================
# PAGE LAYOUTS
# =============================================================================
def _card_header(title: str) -> html.Div:
    return html.Div(title, className="fw-semibold mb-2", style={"fontSize": "1.05rem"})


def layout_dashboard() -> html.Div:
    controls = dbc.Card(
        dbc.CardBody(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dbc.Label("Year", className="fw-semibold"),
                                dcc.Dropdown(
                                    id="year-dd",
                                    options=[{"label": str(y), "value": str(y)} for y in YEAR_OPTIONS],
                                    value="All",
                                    clearable=False,
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("Locality", className="fw-semibold"),
                                dcc.Dropdown(
                                    id="locality-dd",
                                    options=[{"label": loc, "value": loc} for loc in LOCALITY_OPTIONS_ALL],
                                    value="All",
                                    clearable=False,
                                ),
                            ],
                            md=5,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("Map display", className="fw-semibold"),
                                dbc.Checklist(
                                    id="cluster-toggle",
                                    options=[{"label": "Cluster points (if supported)", "value": "cluster"}],
                                    value=["cluster"],
                                    switch=True,
                                ),
                            ],
                            md=3,
                        ),
                    ],
                    className="g-3",
                ),
                dbc.Row([dbc.Col(dbc.Alert(id="status-alert", color="info", className="mt-3 mb-0"), md=12)]),
            ]
        ),
        className="mb-3 shadow-sm",
    )

    kpi_row = dbc.Row(
        [
            dbc.Col(
                dbc.Card(dbc.CardBody([html.Div("Filtered events", className="text-muted"),
                                      html.Div(id="kpi-count", className="display-6")])),
                md=3,
            ),
            dbc.Col(
                dbc.Card(dbc.CardBody([html.Div("Date range", className="text-muted"),
                                      html.Div(id="kpi-range", className="h6")])),
                md=5,
            ),
            dbc.Col(
                dbc.Card(dbc.CardBody([html.Div("Active filters", className="text-muted"),
                                      html.Div(id="kpi-filters", className="h6")])),
                md=4,
            ),
        ],
        className="g-3 mb-3",
    )

    map_card = dbc.Card(
        dbc.CardBody(
            [
                _card_header("Accident Locations (hover points for context)"),
                dcc.Loading(
                    dcc.Graph(id="map-graph", config={"displayModeBar": True, "scrollZoom": True}),
                    type="default",
                ),
            ]
        ),
        className="shadow-sm",
    )

    trend_card = dbc.Card(
        dbc.CardBody(
            [
                _card_header("Accident Trend Over Time"),
                dcc.Loading(dcc.Graph(id="trend-graph", config={"displayModeBar": True}), type="default"),
            ]
        ),
        className="shadow-sm",
    )

    footer = html.Div(
        dbc.Container(
            [
                html.Hr(),
                html.Div(
                    [
                        html.Span("Data Source: ", className="text-muted"),
                        html.A(
                            "datos.gov.co",
                            href=DATA_SOURCE_URL,
                            target="_blank",
                            rel="noopener noreferrer",
                            className="text-decoration-none",
                        ),
                        html.Span(" | App dataset file: ", className="text-muted ms-2"),
                        html.Code(GITHUB_EXCEL_URL),
                    ],
                    className="small text-muted",
                ),
            ]
        ),
        className="mt-3",
    )

    return html.Div(
        [
            dbc.Container(
                [
                    controls,
                    kpi_row,
                    dbc.Row([dbc.Col(map_card, md=7), dbc.Col(trend_card, md=5)], className="g-3"),
                ],
                fluid=True,
            ),
            footer,
        ]
    )


def layout_about() -> html.Div:
    return dbc.Container(
        [
            dbc.Card(
                dbc.CardBody(
                    [
                        _card_header("About"),
                        dcc.Markdown(
                            """
This dashboard provides an interactive view of traffic accidents in Bogotá, Colombia.

**Key features**
- Filter by **Year** and **Locality**
- Interactive map with hover tooltips (severity, class, locality, date, day-of-week, time, hour)
- Monthly trend chart that updates with filters
- Optional point clustering (enabled only if supported by the installed Plotly version)
                            """.strip()
                        ),
                    ]
                ),
                className="shadow-sm",
            )
        ],
        fluid=True,
    )


def layout_data_fields() -> html.Div:
    rows = [
        ("Year", COL_YEAR, "Year of occurrence"),
        ("Severity", COL_SEVERITY, "Severity category"),
        ("Class", COL_CLASS, "Accident class/type"),
        ("Locality", COL_LOCALITY, "Bogotá locality"),
        ("Latitude", COL_LAT, "Latitude coordinate"),
        ("Longitude", COL_LON, "Longitude coordinate"),
        ("Date", COL_DATE, "Date of occurrence"),
        ("Time", COL_TIME, "Time of day"),
    ]
    table = dbc.Table(
        [
            html.Thead(html.Tr([html.Th("Field"), html.Th("Column"), html.Th("Description")])),
            html.Tbody([html.Tr([html.Td(a), html.Td(b), html.Td(c)]) for a, b, c in rows]),
        ],
        bordered=True,
        hover=True,
        responsive=True,
        striped=True,
    )
    return dbc.Container([dbc.Card(dbc.CardBody([_card_header("Data Fields"), table]), className="shadow-sm")], fluid=True)


# =============================================================================
# ROUTER (Multipage)
# =============================================================================
app.layout = html.Div([dcc.Location(id="url"), navbar, html.Div(id="page-content")])


@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def render_page(pathname: str):
    if pathname in (None, "/", ""):
        return layout_dashboard()
    if pathname == "/about":
        return layout_about()
    if pathname == "/data":
        return layout_data_fields()
    return dbc.Container(dbc.Alert("404: Page not found.", color="warning", className="mt-3"), fluid=True)


# =============================================================================
# CACHED COMPUTATION
# =============================================================================
@cache.memoize(timeout=CACHE_TIMEOUT)
def get_filtered_payload(year_value: str, locality_value: str) -> dict:
    dff = DF
    if year_value != "All":
        dff = dff[dff[COL_YEAR] == int(year_value)]
    if locality_value != "All":
        dff = dff[dff[COL_LOCALITY] == locality_value]

    # Copy to avoid any downstream SettingWithCopy issues
    dff = dff.copy()

    count = int(len(dff))
    dmin = dff["date_parsed"].min()
    dmax = dff["date_parsed"].max()
    date_range = "—" if pd.isna(dmin) or pd.isna(dmax) else f"{dmin:%Y-%m-%d} to {dmax:%Y-%m-%d}"

    keep_cols = [
        COL_YEAR, COL_LAT, COL_LON, COL_SEVERITY, COL_CLASS, COL_LOCALITY,
        "date_str", "dow", "time_str", "hour", "lat_round", "lon_round",
        "month", "date_parsed",
    ]
    return {"count": count, "date_range": date_range, "dff": dff.loc[:, keep_cols].copy()}


# =============================================================================
# CALLBACKS
# =============================================================================
@app.callback(
    Output("locality-dd", "options"),
    Output("locality-dd", "value"),
    Input("year-dd", "value"),
    State("locality-dd", "value"),
)
def update_locality_options(year_value, current_locality):
    dff = DF if year_value == "All" else DF[DF[COL_YEAR] == int(year_value)]
    localities = ["All"] + sorted(dff[COL_LOCALITY].unique().tolist())
    new_value = current_locality if current_locality in localities else "All"
    return [{"label": loc, "value": loc} for loc in localities], new_value


@app.callback(
    Output("map-graph", "figure"),
    Output("trend-graph", "figure"),
    Output("kpi-count", "children"),
    Output("kpi-range", "children"),
    Output("kpi-filters", "children"),
    Output("status-alert", "children"),
    Input("year-dd", "value"),
    Input("locality-dd", "value"),
    Input("cluster-toggle", "value"),
)
def update_dashboard(year_value, locality_value, cluster_toggle):
    try:
        payload = get_filtered_payload(year_value, locality_value)
        dff = payload["dff"]
        count = payload["count"]
        date_range = payload["date_range"]

        year_label = "All years" if year_value == "All" else f"Year: {year_value}"
        locality_label = "All localities" if locality_value == "All" else f"Locality: {locality_value}"

        clustering = "cluster" in (cluster_toggle or [])
        map_fig = build_map_figure(dff, clustering=clustering)
        trend_fig = build_trend_figure(dff)

        filters_text = f"{year_label} | {locality_label}"
        status = f"Showing {count:,} events. {filters_text}"

        return map_fig, trend_fig, f"{count:,}", date_range, filters_text, status

    except Exception as e:
        # Empty figures on error (MapLibre first, Mapbox fallback)
        if hasattr(go, "Scattermap"):
            empty_map = go.Figure().update_layout(
                map={"style": "open-street-map", "center": DEFAULT_CENTER, "zoom": DEFAULT_ZOOM},
                margin={"l": 0, "r": 0, "t": 0, "b": 0},
                height=620,
            )
        else:
            empty_map = go.Figure().update_layout(
                mapbox={"style": "open-street-map", "center": DEFAULT_CENTER, "zoom": DEFAULT_ZOOM},
                margin={"l": 0, "r": 0, "t": 0, "b": 0},
                height=620,
            )
        empty_trend = go.Figure().update_layout(height=320)
        return empty_map, empty_trend, "—", "—", "—", f"Error building dashboard: {e}"


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    # For Render (or other PaaS), PORT is typically provided as an env var.
    port = int(os.getenv("PORT", "8050"))
    app.run(debug=False, host="0.0.0.0", port=port)


# from __future__ import annotations
# import os
# import pandas as pd
# import plotly.express as px
# import plotly.graph_objects as go
# from dash import Dash, Input, Output, State, dcc, html
# import dash_bootstrap_components as dbc
# from flask_caching import Cache
#
# GITHUB_EXCEL_URL = os.getenv(
#     "BOGOTA_GITHUB_URL",
#     "https://github.com/rmejia41/open_datasets/raw/main/siniestros%20bogota.xlsx",
# ).strip()
#
# # Data Source link to display in the dashboard footer
# DATA_SOURCE_URL = "https://www.datos.gov.co/"
#
# DATE_FORMAT = "%d/%m/%Y"   # e.g., 19/11/2020
# TIME_FORMAT = "%H:%M:%S"   # e.g., 13:45:00  (use "%H:%M" if no seconds)
#
# COL_YEAR = "ANO_OCURRENCIA_ACC"
# COL_SEVERITY = "GRAVEDAD"
# COL_CLASS = "CLASE_ACC"
# COL_LOCALITY = "LOCALIDAD"
# COL_LAT = "LATITUD"
# COL_LON = "LONGITUD"
# COL_DATE = "date"
# COL_TIME = "time"
#
# # Cache (filesystem is fine for local/dev; for Render you can still use filesystem)
# CACHE_TYPE = os.getenv("CACHE_TYPE", "filesystem")
# CACHE_DIR = os.getenv("CACHE_DIR", ".cache")
# CACHE_TIMEOUT = int(os.getenv("CACHE_TIMEOUT", "300"))
#
# # Map defaults
# DEFAULT_CENTER = {"lat": 4.7110, "lon": -74.0721}
# DEFAULT_ZOOM = 10.5
#
# # =============================================================================
# # IO (GitHub RAW Excel)
# # =============================================================================
# def load_raw_dataframe_from_github(url: str) -> pd.DataFrame:
#     """
#     Load Excel directly from a GitHub RAW URL.
#     Requires openpyxl installed.
#     """
#     if not url.lower().endswith((".xlsx", ".xlsm", ".xls")):
#         raise ValueError(
#             "GITHUB_EXCEL_URL must end with .xlsx/.xlsm/.xls.\n"
#             f"Got: {url}\n\n"
#             "Fix: use a GitHub RAW link like:\n"
#             "https://github.com/<user>/<repo>/raw/main/<file>.xlsx\n"
#             "and encode spaces as %20."
#         )
#     return pd.read_excel(url, engine="openpyxl")
#
# # =============================================================================
# # PARSING HELPERS
# # =============================================================================
# def parse_date_series_strict(s: pd.Series) -> pd.Series:
#     if pd.api.types.is_datetime64_any_dtype(s):
#         return s
#     s_str = s.astype(str).str.strip()
#     d_strict = pd.to_datetime(s_str, format=DATE_FORMAT, errors="coerce")
#     if d_strict.isna().any():
#         mask = d_strict.isna()
#         d_strict.loc[mask] = pd.to_datetime(s_str[mask], errors="coerce", dayfirst=True)
#     return d_strict
#
#
# def parse_time_series_strict(s: pd.Series) -> pd.Series:
#     # Excel time fraction of day
#     if pd.api.types.is_numeric_dtype(s):
#         td = pd.to_timedelta(s, unit="D")
#         base = pd.Timestamp("1970-01-01")
#         return (base + td).dt.time
#
#     # Already time objects?
#     if s.map(lambda x: hasattr(x, "hour") and hasattr(x, "minute")).mean() > 0.8:
#         return s
#
#     s_str = s.astype(str).str.strip()
#     t_strict = pd.to_datetime(s_str, format=TIME_FORMAT, errors="coerce")
#     if t_strict.isna().any():
#         mask = t_strict.isna()
#         t_strict.loc[mask] = pd.to_datetime(s_str[mask], errors="coerce")
#     return t_strict.dt.time
#
# def load_and_prepare_data(df: pd.DataFrame) -> pd.DataFrame:
#     required = {COL_YEAR, COL_SEVERITY, COL_CLASS, COL_LOCALITY, COL_LAT, COL_LON, COL_DATE, COL_TIME}
#     missing = sorted(required - set(df.columns))
#     if missing:
#         raise ValueError(
#             f"Excel is missing required columns: {missing}. "
#             "Update COL_* constants in app.py to match your headers."
#         )
#
#     df[COL_LAT] = pd.to_numeric(df[COL_LAT], errors="coerce")
#     df[COL_LON] = pd.to_numeric(df[COL_LON], errors="coerce")
#     df[COL_YEAR] = pd.to_numeric(df[COL_YEAR], errors="coerce")
#     df = df.dropna(subset=[COL_LAT, COL_LON, COL_YEAR, COL_LOCALITY])
#
#     df["date_parsed"] = parse_date_series_strict(df[COL_DATE])
#     df["time_parsed"] = parse_time_series_strict(df[COL_TIME])
#
#     df[COL_LOCALITY] = df[COL_LOCALITY].astype(str).str.strip().str.upper()
#     df[COL_SEVERITY] = df[COL_SEVERITY].astype(str).str.strip()
#     df[COL_CLASS] = df[COL_CLASS].astype(str).str.strip()
#
#     df[COL_YEAR] = df[COL_YEAR].astype(int)
#
#     # Monthly bucket for trend
#     df["month"] = df["date_parsed"].dt.to_period("M").dt.to_timestamp()
#
#     # Display columns for hover
#     df["date_str"] = df["date_parsed"].dt.strftime("%Y-%m-%d")
#     df["time_str"] = df["time_parsed"].astype(str)
#
#     # Extra policy context
#     df["dow"] = df["date_parsed"].dt.day_name()
#     df["hour"] = pd.to_datetime(df["time_str"], errors="coerce").dt.hour
#     df["lat_round"] = df[COL_LAT].round(5)
#     df["lon_round"] = df[COL_LON].round(5)
#
#     return df
#
# # =============================================================================
# # FIGURE HELPERS
# # =============================================================================
# def compute_center_and_zoom(points: pd.DataFrame) -> tuple[dict, float]:
#     if points.empty:
#         return DEFAULT_CENTER, DEFAULT_ZOOM
#
#     lat_min, lat_max = points[COL_LAT].min(), points[COL_LAT].max()
#     lon_min, lon_max = points[COL_LON].min(), points[COL_LON].max()
#
#     center = {"lat": float((lat_min + lat_max) / 2), "lon": float((lon_min + lon_max) / 2)}
#     span = max(float(lat_max - lat_min), float(lon_max - lon_min))
#
#     if span <= 0.01:
#         zoom = 14.5
#     elif span <= 0.03:
#         zoom = 13.5
#     elif span <= 0.06:
#         zoom = 12.8
#     elif span <= 0.12:
#         zoom = 12.0
#     elif span <= 0.25:
#         zoom = 11.2
#     elif span <= 0.50:
#         zoom = 10.5
#     else:
#         zoom = 9.5
#
#     return center, zoom
#
#
# def build_map_figure(dff: pd.DataFrame) -> go.Figure:
#     center, zoom = compute_center_and_zoom(dff)
#
#     fig = go.Figure()
#     fig.add_trace(
#         go.Scattermapbox(
#             lat=dff[COL_LAT],
#             lon=dff[COL_LON],
#             mode="markers",
#             marker={"size": 7, "opacity": 0.65},
#             cluster={"enabled": True, "maxzoom": 14},
#             customdata=dff[
#                 [COL_SEVERITY, COL_CLASS, COL_LOCALITY, "date_str", "dow", "time_str", "hour", "lat_round", "lon_round"]
#             ].to_numpy(),
#             hovertemplate=(
#                 "<b>Accident</b><br>"
#                 "Severity: %{customdata[0]}<br>"
#                 "Class: %{customdata[1]}<br>"
#                 "Locality: %{customdata[2]}<br>"
#                 "Date: %{customdata[3]} (%{customdata[4]})<br>"
#                 "Time: %{customdata[5]} (Hour %{customdata[6]})<br>"
#                 "Coords: (%{customdata[7]}, %{customdata[8]})<br>"
#                 "<extra></extra>"
#             ),
#         )
#     )
#     fig.update_layout(
#         mapbox={"style": "open-street-map", "center": center, "zoom": zoom},
#         margin={"l": 0, "r": 0, "t": 0, "b": 0},
#         height=620,
#     )
#     return fig
#
#
# def build_trend_figure(dff: pd.DataFrame) -> go.Figure:
#     trend = (
#         dff.dropna(subset=["month"])
#         .groupby("month", as_index=False)
#         .size()
#         .rename(columns={"size": "count"})
#         .sort_values("month")
#     )
#     fig = px.line(trend, x="month", y="count", markers=True)
#     fig.update_traces(hovertemplate="Month: %{x|%Y-%m}<br>Count: %{y:,}<extra></extra>")
#     fig.update_layout(
#         margin=dict(l=10, r=10, t=10, b=10),
#         height=320,
#         xaxis_title="Month",
#         yaxis_title="Accident count",
#     )
#     return fig
#
# # =============================================================================
# # APP INITIALIZATION (GitHub-only load)
# # =============================================================================
# RAW_DF = load_raw_dataframe_from_github(GITHUB_EXCEL_URL)
# DF = load_and_prepare_data(RAW_DF)
#
# YEAR_OPTIONS = ["All"] + sorted(DF[COL_YEAR].unique().tolist())
# LOCALITY_OPTIONS_ALL = ["All"] + sorted(DF[COL_LOCALITY].unique().tolist())
#
# app = Dash(
#     __name__,
#     external_stylesheets=[dbc.themes.FLATLY],
#     title="Bogotá Accidents Dashboard",
#     suppress_callback_exceptions=True,
# )
# server = app.server
#
# cache = Cache(
#     app.server,
#     config={
#         "CACHE_TYPE": CACHE_TYPE,
#         "CACHE_DIR": CACHE_DIR,
#         "CACHE_DEFAULT_TIMEOUT": CACHE_TIMEOUT,
#     },
# )
#
# # =============================================================================
# # NAVBAR
# # =============================================================================
# navbar = dbc.Navbar(
#     dbc.Container(
#         [
#             dbc.NavbarBrand("Bogotá Traffic Accidents", className="fw-semibold"),
#             dbc.Nav(
#                 [
#                     dbc.NavItem(dbc.NavLink("Dashboard", href="/", active="exact")),
#                     dbc.NavItem(dbc.NavLink("About", href="/about", active="exact")),
#                     dbc.NavItem(dbc.NavLink("Data Fields", href="/data", active="exact")),
#                 ],
#                 className="ms-auto",
#                 navbar=True,
#                 pills=True,
#             ),
#             html.Span("Interactive map and trends", className="text-light small ms-3 d-none d-md-inline"),
#         ]
#     ),
#     color="primary",
#     dark=True,
#     className="mb-3",
# )
#
# # =============================================================================
# # PAGE LAYOUTS
# # =============================================================================
# def _card_header(title: str) -> html.Div:
#     return html.Div(title, className="fw-semibold mb-2", style={"fontSize": "1.05rem"})
#
#
# def layout_dashboard() -> html.Div:
#     controls = dbc.Card(
#         dbc.CardBody(
#             [
#                 dbc.Row(
#                     [
#                         dbc.Col(
#                             [
#                                 dbc.Label("Year", className="fw-semibold"),
#                                 dcc.Dropdown(
#                                     id="year-dd",
#                                     options=[{"label": str(y), "value": str(y)} for y in YEAR_OPTIONS],
#                                     value="All",
#                                     clearable=False,
#                                 ),
#                             ],
#                             md=4,
#                         ),
#                         dbc.Col(
#                             [
#                                 dbc.Label("Locality", className="fw-semibold"),
#                                 dcc.Dropdown(
#                                     id="locality-dd",
#                                     options=[{"label": loc, "value": loc} for loc in LOCALITY_OPTIONS_ALL],
#                                     value="All",
#                                     clearable=False,
#                                 ),
#                             ],
#                             md=5,
#                         ),
#                         dbc.Col(
#                             [
#                                 dbc.Label("Map display", className="fw-semibold"),
#                                 dbc.Checklist(
#                                     id="cluster-toggle",
#                                     options=[{"label": "Cluster points", "value": "cluster"}],
#                                     value=["cluster"],
#                                     switch=True,
#                                 ),
#                             ],
#                             md=3,
#                         ),
#                     ],
#                     className="g-3",
#                 ),
#                 dbc.Row([dbc.Col(dbc.Alert(id="status-alert", color="info", className="mt-3 mb-0"), md=12)]),
#             ]
#         ),
#         className="mb-3 shadow-sm",
#     )
#
#     kpi_row = dbc.Row(
#         [
#             dbc.Col(
#                 dbc.Card(dbc.CardBody([html.Div("Filtered events", className="text-muted"),
#                                       html.Div(id="kpi-count", className="display-6")])),
#                 md=3,
#             ),
#             dbc.Col(
#                 dbc.Card(dbc.CardBody([html.Div("Date range", className="text-muted"),
#                                       html.Div(id="kpi-range", className="h6")])),
#                 md=5,
#             ),
#             dbc.Col(
#                 dbc.Card(dbc.CardBody([html.Div("Active filters", className="text-muted"),
#                                       html.Div(id="kpi-filters", className="h6")])),
#                 md=4,
#             ),
#         ],
#         className="g-3 mb-3",
#     )
#
#     map_card = dbc.Card(
#         dbc.CardBody(
#             [
#                 _card_header("Accident Locations (hover points for context)"),
#                 dcc.Loading(
#                     dcc.Graph(id="map-graph", config={"displayModeBar": True, "scrollZoom": True}),
#                     type="default",
#                 ),
#             ]
#         ),
#         className="shadow-sm",
#     )
#
#     trend_card = dbc.Card(
#         dbc.CardBody(
#             [
#                 _card_header("Accident Trend Over Time"),
#                 dcc.Loading(dcc.Graph(id="trend-graph", config={"displayModeBar": True}), type="default"),
#             ]
#         ),
#         className="shadow-sm",
#     )
#
#     # UPDATED FOOTER: "Data Source" points to https://www.datos.gov.co/
#     footer = html.Div(
#         dbc.Container(
#             [
#                 html.Hr(),
#                 html.Div(
#                     [
#                         html.Span("Data Source: ", className="text-muted"),
#                         html.A(
#                             "datos.gov.co",
#                             href=DATA_SOURCE_URL,
#                             target="_blank",
#                             rel="noopener noreferrer",
#                             className="text-decoration-none",
#                         ),
#                         html.Span(" | App dataset file: ", className="text-muted ms-2"),
#                         html.Code(GITHUB_EXCEL_URL),
#                     ],
#                     className="small text-muted",
#                 ),
#             ]
#         ),
#         className="mt-3",
#     )
#
#     return html.Div(
#         [
#             dbc.Container(
#                 [
#                     controls,
#                     kpi_row,
#                     dbc.Row([dbc.Col(map_card, md=7), dbc.Col(trend_card, md=5)], className="g-3"),
#                 ],
#                 fluid=True,
#             ),
#             footer,
#         ]
#     )
#
#
# def layout_about() -> html.Div:
#     return dbc.Container(
#         [
#             dbc.Card(
#                 dbc.CardBody(
#                     [
#                         _card_header("About"),
#                         dcc.Markdown(
#                             """
# This dashboard provides an interactive view of traffic accidents in Bogotá, Colombia.
#
# **Key features**
# - Filter by **Year** and **Locality**
# - Interactive map with hover tooltips (severity, class, locality, date, day-of-week, time, hour)
# - Monthly trend chart that updates with filters
# - Optional point clustering for improved performance on dense data
#                             """.strip()
#                         ),
#                     ]
#                 ),
#                 className="shadow-sm",
#             )
#         ],
#         fluid=True,
#     )
#
# def layout_data_fields() -> html.Div:
#     rows = [
#         ("Year", COL_YEAR, "Year of occurrence"),
#         ("Severity", COL_SEVERITY, "Severity category"),
#         ("Class", COL_CLASS, "Accident class/type"),
#         ("Locality", COL_LOCALITY, "Bogotá locality"),
#         ("Latitude", COL_LAT, "Latitude coordinate"),
#         ("Longitude", COL_LON, "Longitude coordinate"),
#         ("Date", COL_DATE, "Date of occurrence"),
#         ("Time", COL_TIME, "Time of day"),
#     ]
#     table = dbc.Table(
#         [
#             html.Thead(html.Tr([html.Th("Field"), html.Th("Column"), html.Th("Description")])),
#             html.Tbody([html.Tr([html.Td(a), html.Td(b), html.Td(c)]) for a, b, c in rows]),
#         ],
#         bordered=True,
#         hover=True,
#         responsive=True,
#         striped=True,
#     )
#     return dbc.Container([dbc.Card(dbc.CardBody([_card_header("Data Fields"), table]), className="shadow-sm")], fluid=True)
#
# # =============================================================================
# # ROUTER
# # =============================================================================
# app.layout = html.Div([dcc.Location(id="url"), navbar, html.Div(id="page-content")])
#
#
# @app.callback(Output("page-content", "children"), Input("url", "pathname"))
# def render_page(pathname: str):
#     if pathname in (None, "/", ""):
#         return layout_dashboard()
#     if pathname == "/about":
#         return layout_about()
#     if pathname == "/data":
#         return layout_data_fields()
#     return dbc.Container(dbc.Alert("404: Page not found.", color="warning", className="mt-3"), fluid=True)
#
# # =============================================================================
# # CACHED COMPUTATION
# # =============================================================================
# @cache.memoize(timeout=CACHE_TIMEOUT)
# def get_filtered_payload(year_value: str, locality_value: str) -> dict:
#     dff = DF
#     if year_value != "All":
#         dff = dff[dff[COL_YEAR] == int(year_value)]
#     if locality_value != "All":
#         dff = dff[dff[COL_LOCALITY] == locality_value]
#
#     count = int(len(dff))
#     dmin = dff["date_parsed"].min()
#     dmax = dff["date_parsed"].max()
#     date_range = "—" if pd.isna(dmin) or pd.isna(dmax) else f"{dmin:%Y-%m-%d} to {dmax:%Y-%m-%d}"
#
#     keep_cols = [
#         COL_YEAR, COL_LAT, COL_LON, COL_SEVERITY, COL_CLASS, COL_LOCALITY,
#         "date_str", "dow", "time_str", "hour", "lat_round", "lon_round",
#         "month", "date_parsed"
#     ]
#     return {"count": count, "date_range": date_range, "dff": dff[keep_cols]}
#
# # =============================================================================
# # CALLBACKS
# # =============================================================================
# @app.callback(
#     Output("locality-dd", "options"),
#     Output("locality-dd", "value"),
#     Input("year-dd", "value"),
#     State("locality-dd", "value"),
# )
# def update_locality_options(year_value, current_locality):
#     dff = DF if year_value == "All" else DF[DF[COL_YEAR] == int(year_value)]
#     localities = ["All"] + sorted(dff[COL_LOCALITY].unique().tolist())
#     new_value = current_locality if current_locality in localities else "All"
#     return [{"label": loc, "value": loc} for loc in localities], new_value
#
#
# @app.callback(
#     Output("map-graph", "figure"),
#     Output("trend-graph", "figure"),
#     Output("kpi-count", "children"),
#     Output("kpi-range", "children"),
#     Output("kpi-filters", "children"),
#     Output("status-alert", "children"),
#     Input("year-dd", "value"),
#     Input("locality-dd", "value"),
#     Input("cluster-toggle", "value"),
# )
# def update_dashboard(year_value, locality_value, cluster_toggle):
#     try:
#         payload = get_filtered_payload(year_value, locality_value)
#         dff = payload["dff"]
#         count = payload["count"]
#         date_range = payload["date_range"]
#
#         year_label = "All years" if year_value == "All" else f"Year: {year_value}"
#         locality_label = "All localities" if locality_value == "All" else f"Locality: {locality_value}"
#
#         map_fig = build_map_figure(dff)
#         trend_fig = build_trend_figure(dff)
#
#         clustering = "cluster" in (cluster_toggle or [])
#         map_fig.update_traces(cluster={"enabled": clustering, "maxzoom": 14})
#
#         filters_text = f"{year_label} | {locality_label}"
#         status = f"Showing {count:,} events. {filters_text}"
#
#         return map_fig, trend_fig, f"{count:,}", date_range, filters_text, status
#
#     except Exception as e:
#         empty_map = go.Figure().update_layout(
#             mapbox={"style": "open-street-map", "center": DEFAULT_CENTER, "zoom": DEFAULT_ZOOM},
#             margin={"l": 0, "r": 0, "t": 0, "b": 0},
#             height=620,
#         )
#         empty_trend = go.Figure().update_layout(height=320)
#         return empty_map, empty_trend, "—", "—", "—", f"Error building dashboard: {e}"
#
# # =============================================================================
# # MAIN
# # =============================================================================
# if __name__ == "__main__":
#     app.run(debug=False)
