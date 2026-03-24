import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "validation_outputs"

RMSE_0 = 0.002
MAPE_0 = 100.0
ROLLING_WINDOW = 18
PEAK_DETECTION_ALPHA = 0.5
EARLY_GRACE_HOURS = 2.0
EARLY_MAX_HOURS = 6.0
LATE_MAX_HOURS = 6.0
D0_POST = 10000.0
D0_DOMAIN = 2000.0
DOMAIN_MARGIN_M = 1500.0

FONT_REG = BASE_DIR / "fonts" / "MONTSERRAT-REGULAR.TTF"
FONT_BOLD = BASE_DIR / "fonts" / "MONTSERRAT-BOLD.TTF"


def rolling_corr(real: np.ndarray, model: np.ndarray, window: int = ROLLING_WINDOW):
    corrs = []
    centers = []
    for i in range(len(real) - window + 1):
        r = real[i : i + window]
        m = model[i : i + window]
        if np.std(r) == 0 or np.std(m) == 0:
            continue
        c = np.corrcoef(r, m)[0, 1]
        if not np.isnan(c):
            corrs.append(float(c))
            centers.append(i + window // 2)
    return corrs, centers


def haversine_m(lon1, lat1, lon2, lat2):
    radius = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def lonlat_to_local_xy(lon, lat, lon0, lat0):
    radius = 6371000.0
    x = math.radians(lon - lon0) * radius * math.cos(math.radians((lat + lat0) / 2))
    y = math.radians(lat - lat0) * radius
    return x, y


def interpret_score(score: float) -> str:
    if score < 0.3:
        return "низкое качество модели"
    if score < 0.6:
        return "среднее качество модели"
    if score < 0.8:
        return "хорошее качество модели"
    return "высокое качество модели"


def fmt(value, ndigits=None):
    if isinstance(value, str):
        return value
    try:
        value = float(value)
    except Exception:
        return str(value)
    if ndigits is not None:
        return f"{value:.{ndigits}f}"
    if abs(value) >= 1:
        return f"{value:.4f}"
    return f"{value:.6f}"


def ensure_fonts_registered():
    font_names = set(pdfmetrics.getRegisteredFontNames())
    if "Montserrat" not in font_names:
        if FONT_REG.exists() and FONT_BOLD.exists():
            pdfmetrics.registerFont(TTFont("Montserrat", str(FONT_REG)))
            pdfmetrics.registerFont(TTFont("Montserrat-Bold", str(FONT_BOLD)))
        else:
            raise FileNotFoundError("Не найдены шрифты Montserrat, необходимые для формирования PDF.")


def build_styles():
    ensure_fonts_registered()
    styles = getSampleStyleSheet()
    for base_name in ["Normal", "BodyText", "Title", "Heading1", "Heading2", "Heading3"]:
        styles[base_name].fontName = "Montserrat"

    styles["Title"].fontName = "Montserrat-Bold"
    styles["Heading1"].fontName = "Montserrat-Bold"
    styles["Heading2"].fontName = "Montserrat-Bold"
    styles["Heading3"].fontName = "Montserrat-Bold"

    styles.add(ParagraphStyle(name="BodySmall", parent=styles["BodyText"], fontName="Montserrat", fontSize=9, leading=12, alignment=TA_LEFT))
    styles.add(ParagraphStyle(name="BodyTextBold_big", parent=styles["BodyText"], fontName="Montserrat-Bold", fontSize=12, leading=12, alignment=TA_LEFT))
    styles.add(ParagraphStyle(name="BodyTextBold_small", parent=styles["BodyText"], fontName="Montserrat-Bold", fontSize=10, leading=12, alignment=TA_LEFT))
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading2"],
            fontName="Montserrat-Bold",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#203864"),
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="TitleBlue",
            parent=styles["Title"],
            fontName="Montserrat-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#203864"),
        )
    )
    return styles


def add_table(story, data, col_widths, header_bg, header_text):
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Montserrat-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Montserrat"),
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), header_text),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEADING", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(table)


def build_emphasized_rows(table_df, bold_rows, header_style, cell_style, bold_cell_style):
    normal_part = []
    bold_part = []
    for _, row in table_df.iterrows():
        label = row.iloc[0]
        value = row.iloc[1]
        item = [Paragraph(str(label), cell_style), Paragraph(fmt(value), cell_style)]
        if label in bold_rows:
            bold_part.append([Paragraph(str(label), bold_cell_style), Paragraph(fmt(value), bold_cell_style)])
        else:
            normal_part.append(item)
    return [[Paragraph(str(table_df.columns[0]), header_style), Paragraph(str(table_df.columns[1]), header_style)]] + normal_part + bold_part


def build_lag_description(lag_hours: float, peak_ratio: float):
    lag_minutes = abs(lag_hours * 60)
    if peak_ratio < PEAK_DETECTION_ALPHA:
        return "Пиковое значение в модельном ряду обнаружено недостаточно уверенно, поэтому LagScore был снижен."
    if lag_hours < 0:
        return (
            f"Основной пик в модельном ряду пришелся на {lag_minutes:.2f} мин раньше наблюдаемого пика, "
            "что попадает в диапазон раннего предупреждения."
        )
    if lag_hours > 0:
        return (
            f"Основной пик в модельном ряду пришелся на {lag_minutes:.2f} мин позже наблюдаемого пика, "
            "что уменьшает итоговый LagScore."
        )
    return "Пик в модельном ряду совпал по времени с наблюдаемым пиком."


def discover_report_pairs(data_dir: Path = DATA_DIR):
    sensor_pattern = re.compile(r"^sensor(\d+)_data_1day\.xlsx$", re.IGNORECASE)
    model_pattern = re.compile(r"^mock_model_forecast(\d+)_1day\.xlsx$", re.IGNORECASE)

    sensors = {}
    models = {}

    for path in data_dir.glob("*.xlsx"):
        sensor_match = sensor_pattern.match(path.name)
        if sensor_match:
            sensors[int(sensor_match.group(1))] = path
            continue
        model_match = model_pattern.match(path.name)
        if model_match:
            models[int(model_match.group(1))] = path

    report_numbers = sorted(set(sensors) & set(models))
    if not report_numbers:
        raise FileNotFoundError("В папке data не найдено ни одной согласованной пары sensorN_data_1day.xlsx + mock_model_forecastN_1day.xlsx.")

    source_path = data_dir / "source_data_demo.xlsx"
    if not source_path.exists():
        raise FileNotFoundError("Не найден файл источника source_data_demo.xlsx в папке data.")

    return [
        {
            "report_number": number,
            "report_id": f"report{number}",
            "sensor_file": sensors[number],
            "model_file": models[number],
            "source_file": source_path,
        }
        for number in report_numbers
    ]


def load_input_frames(obs_path: Path, model_path: Path, source_path: Path):
    obs = pd.read_excel(obs_path, engine="openpyxl")
    model = pd.read_excel(model_path, engine="openpyxl")
    source = pd.read_excel(source_path, engine="openpyxl")

    obs["time"] = pd.to_datetime(obs["time"])
    model["time"] = pd.to_datetime(model["time"])

    merged = (
        obs[["time", "h2s", "lon", "lat", "ind", "name"]]
        .merge(model[["time", "h2s"]], on="time", suffixes=("_obs", "_model"))
        .sort_values("time")
        .reset_index(drop=True)
    )
    merged["residual"] = merged["h2s_model"] - merged["h2s_obs"]

    if merged.empty:
        raise ValueError(f"После сопоставления по времени не осталось данных для пары {obs_path.name} / {model_path.name}.")

    return source, merged


def calculate_single_results(report_meta):
    source, merged = load_input_frames(report_meta["sensor_file"], report_meta["model_file"], report_meta["source_file"])

    y_true = merged["h2s_obs"].to_numpy()
    y_pred = merged["h2s_model"].to_numpy()

    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        mape_vector = np.abs((y_pred - y_true) / np.where(y_true == 0, np.nan, y_true)) * 100
    mape = float(np.nanmean(mape_vector)) if not np.isnan(mape_vector).all() else 0.0

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    rmse_score = max(0.0, 1.0 - rmse / RMSE_0)
    mape_score = max(0.0, 1.0 - mape / MAPE_0)
    r2_score = max(0.0, min(1.0, (r2 + 1) / 2))
    metric_score = 0.3 * rmse_score + 0.4 * mape_score + 0.3 * r2_score

    corr_values, corr_centers = rolling_corr(y_true, y_pred, ROLLING_WINDOW)
    corr = float(np.mean(corr_values)) if corr_values else 0.0
    corr_score = (corr + 1.0) / 2.0
    y_true_peak = float(np.max(y_true))
    y_pred_peak = float(np.max(y_pred))
    peak_error = float(abs(y_pred_peak - y_true_peak) / y_true_peak) if y_true_peak > 0 else 0.0
    peak_score = max(0.0, 1.0 - peak_error)
    peak_ratio = float(y_pred_peak / y_true_peak) if y_true_peak > 0 else 0.0
    peak_detected = 1 if peak_ratio >= PEAK_DETECTION_ALPHA else 0

    lag_steps = int(np.argmax(y_pred) - np.argmax(y_true))
    lag_hours = lag_steps * (20.0 / 60.0)
    if peak_detected == 0:
        lag_score = 0.1
    elif -EARLY_GRACE_HOURS <= lag_hours <= 0:
        lag_score = 1.0
    elif lag_hours < -EARLY_GRACE_HOURS:
        lag_score = max(0.0, 1.0 - ((abs(lag_hours) - EARLY_GRACE_HOURS) / EARLY_MAX_HOURS))
    else:
        lag_score = max(0.0, 1.0 - (lag_hours / LATE_MAX_HOURS))

    time_int_score = 0.4 * corr_score + 0.3 * peak_score + 0.3 * lag_score

    post_lon = float(merged["lon"].iloc[0])
    post_lat = float(merged["lat"].iloc[0])
    src_lon = float(source["lon"].iloc[0])
    src_lat = float(source["lat"].iloc[0])
    post_distance_m = haversine_m(post_lon, post_lat, src_lon, src_lat)
    post_score = max(0.0, 1.0 - post_distance_m / D0_POST)

    src_x, src_y = 0.0, 0.0
    post_x, post_y = lonlat_to_local_xy(post_lon, post_lat, src_lon, src_lat)
    xmin = min(src_x, post_x) - DOMAIN_MARGIN_M
    xmax = max(src_x, post_x) + DOMAIN_MARGIN_M
    ymin = min(src_y, post_y) - DOMAIN_MARGIN_M
    ymax = max(src_y, post_y) + DOMAIN_MARGIN_M
    d_min = min(src_x - xmin, xmax - src_x, src_y - ymin, ymax - src_y)
    domain_score = min(d_min / D0_DOMAIN, 1.0)

    required_cols = [
        "Наименование",
        "Высота источника, м",
        "Диаметр (размеры) устья источника, м",
        "Скорость, м/с",
        "Температура, °С",
        "Массовый расход, гр/с",
    ]
    n_param = len(required_cols)
    n_known = int(source[required_cols].notna().iloc[0].sum())
    sources_score = n_known / n_param if n_param else 0.0

    model_score = (
        0.5 * metric_score
        + 0.2 * time_int_score
        + 0.1 * post_score
        + 0.1 * domain_score
        + 0.1 * sources_score
    )

    metrics_table = pd.DataFrame(
        {
            "Показатель": ["RMSE", "MAPE", "R²", "RMSEscore", "MAPEscore", "R²score", "MetricScore"],
            "Значение": [rmse, mape, r2, rmse_score, mape_score, r2_score, metric_score],
        }
    )
    time_table = pd.DataFrame(
        {
            "Показатель": ["Rolling Corr", "CorrScore", "PeakError", "PeakScore", "PeakRatio", "Lag (hours)", "LagScore", "TimeIntScore"],
            "Значение": [corr, corr_score, peak_error, peak_score, peak_ratio, lag_hours, lag_score, time_int_score],
        }
    )
    spatial_table = pd.DataFrame(
        {
            "Показатель": ["Расстояние пост-источник, м", "PostScore", "d_min, м", "DomainScore", "N_known", "N_param", "SourcesScore"],
            "Значение": [post_distance_m, post_score, d_min, domain_score, n_known, n_param, sources_score],
        }
    )
    final_table = pd.DataFrame(
        {
            "Компонент": ["MetricScore", "TimeIntScore", "PostScore", "DomainScore", "SourcesScore"],
            "Значение": [metric_score, time_int_score, post_score, domain_score, sources_score],
        }
    )

    summary = {
        "report_number": report_meta["report_number"],
        "report_id": report_meta["report_id"],
        "sensor_file": report_meta["sensor_file"].name,
        "model_file": report_meta["model_file"].name,
        "post_name": str(merged["name"].iloc[0]),
        "post_id": int(merged["ind"].iloc[0]),
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2,
        "MetricScore": metric_score,
        "RollingCorr": corr,
        "PeakError": peak_error,
        "LagHours": lag_hours,
        "TimeIntScore": time_int_score,
        "PostDistanceM": post_distance_m,
        "PostScore": post_score,
        "DomainDminM": d_min,
        "DomainScore": domain_score,
        "SourcesScore": sources_score,
        "ModelScore": model_score,
        "Interpretation": interpret_score(model_score),
    }

    return {
        "meta": report_meta,
        "source": source,
        "merged": merged,
        "metrics_table": metrics_table,
        "time_table": time_table,
        "spatial_table": spatial_table,
        "final_table": final_table,
        "summary": summary,
        "plot_context": {
            "corr_values": corr_values,
            "corr_centers": corr_centers,
            "xmin": xmin,
            "xmax": xmax,
            "ymin": ymin,
            "ymax": ymax,
            "src_x": src_x,
            "src_y": src_y,
            "post_x": post_x,
            "post_y": post_y,
        },
    }


def build_single_plots(results, report_dir: Path):
    merged = results["merged"]
    final_table = results["final_table"]
    ctx = results["plot_context"]

    plt.style.use("default")

    timeseries_plot = report_dir / "timeseries_comparison.png"
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(merged["time"], merged["h2s_obs"], label="Наблюдения поста", linewidth=2)
    ax.plot(merged["time"], merged["h2s_model"], label="Прогноз модели", linewidth=2)
    ax.set_title("Сравнение временных рядов H2S")
    ax.set_ylabel("Концентрация H2S")
    ax.set_xlabel("Время")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(timeseries_plot, dpi=180)
    plt.close(fig)

    rolling_plot = report_dir / "rolling_correlation.png"
    fig, ax = plt.subplots(figsize=(11, 4.5))
    corr_times = merged["time"].iloc[ctx["corr_centers"]].tolist() if ctx["corr_centers"] else []
    if corr_times:
        ax.plot(corr_times, ctx["corr_values"], linewidth=2)
    ax.axhline(np.mean(ctx["corr_values"]) if ctx["corr_values"] else 0.0, linestyle="--", linewidth=1.5, label="Среднее значение")
    ax.set_title("Скользящая корреляция (окно 6 часов)")
    ax.set_ylabel("Корреляция")
    ax.set_xlabel("Время")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(rolling_plot, dpi=180)
    plt.close(fig)

    domain_plot = report_dir / "domain_map.png"
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    rect_x = [ctx["xmin"], ctx["xmax"], ctx["xmax"], ctx["xmin"], ctx["xmin"]]
    rect_y = [ctx["ymin"], ctx["ymin"], ctx["ymax"], ctx["ymax"], ctx["ymin"]]
    ax.plot(rect_x, rect_y, linewidth=1.5, label="Граница домена")
    ax.scatter([ctx["src_x"]], [ctx["src_y"]], marker="x", s=120, label="Источник")
    ax.scatter([ctx["post_x"]], [ctx["post_y"]], marker="o", s=90, label="Пост")
    ax.annotate("Источник", (ctx["src_x"], ctx["src_y"]), xytext=(8, 8), textcoords="offset points")
    ax.annotate("Пост", (ctx["post_x"], ctx["post_y"]), xytext=(8, 8), textcoords="offset points")
    ax.set_title("Схема домена в локальных координатах")
    ax.set_xlabel("X, м")
    ax.set_ylabel("Y, м")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(domain_plot, dpi=180)
    plt.close(fig)

    component_plot = report_dir / "score_components.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(final_table["Компонент"], final_table["Значение"])
    ax.set_ylim(0, 1)
    ax.set_title("Компоненты итоговой оценки")
    ax.set_ylabel("Score")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(component_plot, dpi=180)
    plt.close(fig)

    summary_df = pd.DataFrame([results["summary"]]).T.reset_index()
    summary_df.columns = ["Показатель", "Значение"]
    summary_df.to_excel(report_dir / "validation_summary.xlsx", index=False)

    return {
        "timeseries_plot": timeseries_plot,
        "rolling_plot": rolling_plot,
        "domain_plot": domain_plot,
        "component_plot": component_plot,
    }


def build_single_pdf(results, plot_paths, report_dir: Path):
    styles = build_styles()
    summary = results["summary"]
    merged = results["merged"]
    source = results["source"]
    metrics_table = results["metrics_table"]
    time_table = results["time_table"]
    spatial_table = results["spatial_table"]
    final_table = results["final_table"]
    report_path = report_dir / "validation_report.pdf"
    pdf_cell_style = ParagraphStyle(name=f'PdfCell_{summary["report_id"]}', parent=styles["BodyText"], fontName="Montserrat", fontSize=9, leading=11)
    pdf_cell_bold_style = ParagraphStyle(name=f'PdfCellBold_{summary["report_id"]}', parent=styles["BodyText"], fontName="Montserrat-Bold", fontSize=9, leading=11)

    story = []
    story.append(Paragraph('Отчёт по валидации модели прогнозирования H2S', styles["TitleBlue"]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            'Документ сформирован автоматически по кейсу «1 источник + 1 пост + 1 сутки измерений». '
            'В отчёте показаны входные данные, расчёт всех компонентов методики, итоговая оценка качества модели и графики для визуального анализа.',
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("1. Входные данные", styles["Section"]))
    story.append(
        Paragraph(
            f'Пост: {summary["post_name"]} (ID {summary["post_id"]}), координаты: '
            f'{float(merged["lat"].iloc[0]):.6f} N, {float(merged["lon"].iloc[0]):.6f} E.<br/>'
            f'Файл поста: {summary["sensor_file"]}.<br/>'
            f'Файл прогноза модели: {summary["model_file"]}.<br/>'
            f'Загрязняющее вещество: {source["Наименование"].iloc[0]}, координаты источника: {float(source["lat"].iloc[0]):.6f} N, {float(source["lon"].iloc[0]):.6f} E.<br/>'
            f'Временной интервал взят от {merged["time"].iloc[0]} до {merged["time"].iloc[-1]}.<br/>'
            f'Количество сопоставленных временных точек: {len(merged)}.',
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("Параметры источника", styles["Heading3"]))
    source_table_1 = [
        ["Вещество", "Высота источника, м", "Диаметр устья, м", "Скорость, м/с", "Объёмный расход, м3/с", "Температура, °С"],
        [
            str(source["Наименование"].iloc[0]),
            fmt(source["Высота источника, м"].iloc[0], 2),
            fmt(source["Диаметр (размеры) устья источника, м"].iloc[0], 2),
            fmt(source["Скорость, м/с"].iloc[0], 2),
            fmt(source["Объемный расход на 1 источнике, м3/с"].iloc[0]),
            fmt(source["Температура, °С"].iloc[0], 2),
        ],
    ]
    add_table(story, source_table_1, [2.2 * cm, 3.6 * cm, 3.0 * cm, 2.8 * cm, 4.0 * cm, 3.0 * cm], colors.HexColor("#D9E2F3"), colors.HexColor("#203864"))
    story.append(Spacer(1, 0.18 * cm))

    story.append(Paragraph("Координаты и дополнительные параметры", styles["Heading3"]))
    source_table_2 = [
        ["X1", "Y1", "Коэффициент оседания", "Массовый расход, гр/с", "lon", "lat"],
        [
            fmt(source["Координата X1"].iloc[0], 2),
            fmt(source["Координата Y1"].iloc[0], 2),
            fmt(source["Коэффициент оседания"].iloc[0], 2),
            fmt(source["Массовый расход, гр/с"].iloc[0]),
            fmt(source["lon"].iloc[0]),
            fmt(source["lat"].iloc[0]),
        ],
    ]
    add_table(story, source_table_2, [2.3 * cm, 2.3 * cm, 4.4 * cm, 4.8 * cm, 2.1 * cm, 2.1 * cm], colors.HexColor("#E2F0D9"), colors.HexColor("#375623"))
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("2. Формулы методики", styles["Section"]))
    story.append(Paragraph('Итоговая оценка модели рассчитывается по формуле:<br/>', styles["BodyText"]))
    story.append(Paragraph('<b>ModelScore = 0.5 · MetricScore + 0.2 · TimeIntScore + 0.1 · PostScore + 0.1 · DomainScore + 0.1 · SourcesScore</b>.', styles["BodyTextBold_small"]))
    story.append(Paragraph('1. MetricScore учитывает RMSE, MAPE и R²', styles["BodyText"]))
    story.append(Paragraph('2. TimeIntScore включает скользящую корреляцию, пик и лаг', styles["BodyText"]))
    story.append(Paragraph('3. PostScore учитывает пространственную релевантность поста и линейно уменьшается от 1 до 0 на расстоянии от 0 до 10000 м.', styles["BodyText"]))
    story.append(Paragraph('4. DomainScore оценивает достаточность домена', styles["BodyText"]))
    story.append(Paragraph('5. SourcesScore оценивает полноту данных источника.', styles["BodyText"]))
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("3. Метрики качества модели", styles["Section"]))
    mt = build_emphasized_rows(metrics_table, {"RMSEscore", "MAPEscore", "R²score", "MetricScore"}, pdf_cell_bold_style, pdf_cell_style, pdf_cell_bold_style)
    t = Table(mt, colWidths=[7.5 * cm, 4.0 * cm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B4C6E7")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2F3")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#203864")),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph('Оценка метрик качества модели рассчитывается по формуле:<br/><b>MetricScore = 0.3 · RMSEscore + 0.4 · MAPEscore + 0.3 · R²score</b>.', styles["BodyText"]))
    story.append(
        Paragraph(
            f'<b>MetricScore = 0.3 · {summary["MetricScore"] * 0 + metrics_table.loc[metrics_table["Показатель"] == "RMSEscore", "Значение"].iloc[0]:.3f} + '
            f'0.4 · {metrics_table.loc[metrics_table["Показатель"] == "MAPEscore", "Значение"].iloc[0]:.3f} + '
            f'0.3 · {metrics_table.loc[metrics_table["Показатель"] == "R²score", "Значение"].iloc[0]:.3f} = {summary["MetricScore"]:.3f}</b>',
            styles["BodyTextBold_small"],
        )
    )

    story.append(Paragraph("4. Показатели временного ряда", styles["Section"]))
    tt = build_emphasized_rows(time_table, {"CorrScore", "PeakScore", "LagScore", "TimeIntScore"}, pdf_cell_bold_style, pdf_cell_style, pdf_cell_bold_style)
    t = Table(tt, colWidths=[7.5 * cm, 4.0 * cm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C5E0B4")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2F0D9")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#375623")),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph('Оценка временного ряда рассчитывается по формуле:<br/><b>TimeIntScore = 0.4 · CorrScore + 0.3 · PeakScore + 0.3 · LagScore</b>.', styles["BodyText"]))
    story.append(
        Paragraph(
            f'<b>TimeIntScore = 0.4 · {time_table.loc[time_table["Показатель"] == "CorrScore", "Значение"].iloc[0]:.3f} + '
            f'0.3 · {time_table.loc[time_table["Показатель"] == "PeakScore", "Значение"].iloc[0]:.3f} + '
            f'0.3 · {time_table.loc[time_table["Показатель"] == "LagScore", "Значение"].iloc[0]:.3f} = {summary["TimeIntScore"]:.3f}</b>',
            styles["BodyTextBold_small"],
        )
    )
    story.append(Paragraph(build_lag_description(summary["LagHours"], float(time_table.loc[time_table["Показатель"] == "PeakRatio", "Значение"].iloc[0])), styles["BodyText"]))
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("5. Пространственные показатели", styles["Section"]))
    sp = build_emphasized_rows(spatial_table, {"PostScore", "DomainScore", "SourcesScore"}, pdf_cell_bold_style, pdf_cell_style, pdf_cell_bold_style)
    t = Table(sp, colWidths=[8.0 * cm, 3.5 * cm])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FCE4D6")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#833C0C")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#F4B183")),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph('Для PostScore используется линейная нормировка по расстоянию между постом и источником: при 0 м оценка равна 1, при 10000 м и более оценка равна 0.', styles["BodyText"]))
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("6. Итоговая оценка", styles["Section"]))
    final_data = [list(final_table.columns)] + [[row["Компонент"], fmt(row["Значение"])] for _, row in final_table.iterrows()]
    add_table(story, final_data, [8.0 * cm, 3.5 * cm], colors.HexColor("#D9EAD3"), colors.HexColor("#274E13"))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph('Итоговая оценка модели рассчитывается по формуле:<br/><b>ModelScore = 0.5 · MetricScore + 0.2 · TimeIntScore + 0.1 · PostScore + 0.1 · DomainScore + 0.1 · SourcesScore</b>.', styles["BodyText"]))
    story.append(
        Paragraph(
            f'<b>ModelScore = 0.5 · {summary["MetricScore"]:.3f} + 0.2 · {summary["TimeIntScore"]:.3f} + 0.1 · {summary["PostScore"]:.3f} + '
            f'0.1 · {summary["DomainScore"]:.3f} + 0.1 · {summary["SourcesScore"]:.3f} = {summary["ModelScore"]:.3f}</b>.',
            styles["BodyTextBold_small"],
        )
    )

    story.append(Spacer(1, 0.5 * cm))

    score_table = Table(
        [[Paragraph(f'<b>ИТОГОВАЯ ОЦЕНКА МОДЕЛИ:</b> {summary["ModelScore"]:.3f}<br/>', styles["BodyTextBold_big"])]],
        colWidths=[16 * cm],
    )
    score_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Montserrat-Bold"),
                ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#2F5597")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E7EEF8")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(score_table)
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("Сравнение временных рядов H2S", styles["Heading3"]))
    story.append(Image(str(plot_paths["timeseries_plot"]), width=16 * cm, height=6 * cm))
    story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph("Скользящая корреляция", styles["Heading3"]))
    story.append(Image(str(plot_paths["rolling_plot"]), width=16 * cm, height=6 * cm))
    story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph("Схема домена", styles["Heading3"]))
    story.append(Image(str(plot_paths["domain_plot"]), width=10 * cm, height=10 * cm))
    story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph("Компоненты итоговой оценки", styles["Heading3"]))
    story.append(Image(str(plot_paths["component_plot"]), width=14 * cm, height=7 * cm))

    doc = SimpleDocTemplate(str(report_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm)
    doc.build(story)
    return report_path


def build_summary_pdf(single_results, summary_path: Path):
    styles = build_styles()
    mean_score = float(np.mean([item["summary"]["ModelScore"] for item in single_results]))
    pdf_cell_style = ParagraphStyle(name="SummaryPdfCell", parent=styles["BodyText"], fontName="Montserrat", fontSize=9, leading=11)
    pdf_cell_bold_style = ParagraphStyle(name="SummaryPdfCellBold", parent=styles["BodyText"], fontName="Montserrat-Bold", fontSize=9, leading=11)

    story = []
    story.append(Paragraph("Общий отчёт по валидации модели H2S", styles["TitleBlue"]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            f'В общий отчёт включены результаты по {len(single_results)} постам. '
            f'Итоговая оценка качества модели рассчитывается как среднее арифметическое по итоговым оценкам одиночных отчётов.',
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("1. Итоговая оценка модели по всем постам", styles["Section"]))
    overall_table = Table(
        [[Paragraph(f'<b>Итоговая оценка модели по всем постам:</b> {mean_score:.3f}', styles["BodyTextBold_big"])]],
        colWidths=[16 * cm],
    )
    overall_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Montserrat-Bold"),
                ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#2F5597")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E7EEF8")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(overall_table)
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("2. Краткая информация по одиночным отчётам", styles["Section"]))
    summary_rows = [["Отчёт", "Пост", "Файл прогноза", "ModelScore"]]
    for item in single_results:
        summary = item["summary"]
        summary_rows.append(
            [
                summary["report_id"],
                f'{summary["post_name"]} (ID {summary["post_id"]})',
                summary["model_file"],
                fmt(summary["ModelScore"], 3),
            ]
        )
    add_table(story, summary_rows, [2.3 * cm, 7.0 * cm, 5.0 * cm, 2.0 * cm], colors.HexColor("#D9E2F3"), colors.HexColor("#203864"))
    story.append(Spacer(1, 0.3 * cm))

    for index, item in enumerate(single_results, start=1):
        summary = item["summary"]
        story.append(Paragraph(f'3.{index}. Краткая информация по {summary["report_id"]}', styles["Section"]))
        story.append(
            Paragraph(
                f'<b>Пост:</b> {summary["post_name"]} (ID {summary["post_id"]})<br/>'
                f'<b>Файл поста:</b> {summary["sensor_file"]}<br/>'
                f'<b>Файл прогноза:</b> {summary["model_file"]}<br/>'
                f'<b>Итоговая оценка отчёта:</b> {summary["ModelScore"]:.4f}',
                styles["BodyText"],
            )
        )
        story.append(Spacer(1, 0.15 * cm))

        metrics_table = item["metrics_table"]
        time_table = item["time_table"]
        spatial_table = item["spatial_table"]
        final_table = item["final_table"]
        combined_metrics = pd.concat(
            [
                metrics_table,
                time_table,
                spatial_table,
                pd.DataFrame({"Показатель": ["ModelScore"], "Значение": [summary["ModelScore"]]}),
            ],
            ignore_index=True,
        )
        metric_rows = build_emphasized_rows(
            combined_metrics,
            {
                "RMSEscore",
                "MAPEscore",
                "R²score",
                "MetricScore",
                "CorrScore",
                "PeakScore",
                "LagScore",
                "TimeIntScore",
                "PostScore",
                "DomainScore",
                "SourcesScore",
                "ModelScore",
            },
            pdf_cell_bold_style,
            pdf_cell_style,
            pdf_cell_bold_style,
        )
        metric_table = Table(metric_rows, colWidths=[8.0 * cm, 3.5 * cm])
        metric_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2F3")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#203864")),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B4C6E7")),
                ]
            )
        )
        story.append(metric_table)
        story.append(Spacer(1, 0.2 * cm))
        story.append(Paragraph('Итоговая оценка модели для данного отчёта рассчитывается по формуле:<br/><b>ModelScore = 0.5 · MetricScore + 0.2 · TimeIntScore + 0.1 · PostScore + 0.1 · DomainScore + 0.1 · SourcesScore</b>.', styles["BodyText"]))
        story.append(
            Paragraph(
                f'<b>ModelScore = 0.5 · {summary["MetricScore"]:.3f} + 0.2 · {summary["TimeIntScore"]:.3f} + 0.1 · {summary["PostScore"]:.3f} + '
                f'0.1 · {summary["DomainScore"]:.3f} + 0.1 · {summary["SourcesScore"]:.3f} = {summary["ModelScore"]:.3f}</b>.',
                styles["BodyTextBold_small"],
            )
        )
        story.append(Spacer(1, 0.2 * cm))

        story.append(Image(str(item["plot_paths"]["component_plot"]), width=11 * cm, height=5.5 * cm))
        if index != len(single_results):
            story.append(PageBreak())

    story.append(PageBreak())
    story.append(Paragraph("4. Расчёт итоговой оценки модели", styles["Section"]))
    story.append(
        Paragraph(
            "Итоговая оценка модели в общем отчёте рассчитывается как среднее арифметическое итоговых оценок всех одиночных отчётов.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.15 * cm))

    avg_rows = [["Отчёт", "ModelScore"]]
    for item in single_results:
        avg_rows.append([item["summary"]["report_id"], fmt(item["summary"]["ModelScore"], 4)])
    add_table(story, avg_rows, [6.0 * cm, 4.0 * cm], colors.HexColor("#D9EAD3"), colors.HexColor("#274E13"))
    story.append(Spacer(1, 0.2 * cm))

    score_terms = " + ".join(f'{item["summary"]["ModelScore"]:.3f}' for item in single_results)
    story.append(
        Paragraph(
            f'<b>Итоговая оценка модели по всем постам = ({score_terms}) / {len(single_results)} = {mean_score:.3f}</b>.',
            styles["BodyTextBold_small"],
        )
    )
    story.append(Spacer(1, 0.3 * cm))

    final_score_table = Table(
        [[Paragraph(f'<b>Итоговая оценка модели по всем постам:</b> {mean_score:.3f}', styles["BodyTextBold_big"])]],
        colWidths=[16 * cm],
    )
    final_score_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Montserrat-Bold"),
                ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#2F5597")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E7EEF8")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(final_score_table)

    doc = SimpleDocTemplate(str(summary_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm)
    doc.build(story)
    return summary_path


def generate_single_report(report_number: int, data_dir: Path = DATA_DIR, output_root: Path = OUTPUT_DIR):
    pairs = {item["report_number"]: item for item in discover_report_pairs(data_dir)}
    if report_number not in pairs:
        raise FileNotFoundError(f"Не найдена пара файлов для report{report_number}.")

    report_meta = pairs[report_number]
    report_dir = output_root / report_meta["report_id"]
    report_dir.mkdir(parents=True, exist_ok=True)

    results = calculate_single_results(report_meta)
    plot_paths = build_single_plots(results, report_dir)
    report_path = build_single_pdf(results, plot_paths, report_dir)
    results["plot_paths"] = plot_paths
    results["report_path"] = report_path
    return results


def generate_all_reports(data_dir: Path = DATA_DIR, output_root: Path = OUTPUT_DIR):
    output_root.mkdir(parents=True, exist_ok=True)
    single_results = []
    for report_meta in discover_report_pairs(data_dir):
        single_results.append(generate_single_report(report_meta["report_number"], data_dir=data_dir, output_root=output_root))

    summary_path = output_root / "validation_report.pdf"
    build_summary_pdf(single_results, summary_path)
    return {
        "single_results": single_results,
        "summary_path": summary_path,
        "overall_score": float(np.mean([item["summary"]["ModelScore"] for item in single_results])),
    }


def get_single_report_pdf(report_number: int, data_dir: Path = DATA_DIR, output_root: Path = OUTPUT_DIR):
    results = generate_single_report(report_number, data_dir=data_dir, output_root=output_root)
    return results["report_path"].read_bytes(), results["summary"]


def get_summary_report_pdf(data_dir: Path = DATA_DIR, output_root: Path = OUTPUT_DIR):
    results = generate_all_reports(data_dir=data_dir, output_root=output_root)
    return results["summary_path"].read_bytes(), {
        "overall_score": results["overall_score"],
        "report_count": len(results["single_results"]),
    }
