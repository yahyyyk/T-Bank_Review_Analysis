from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "tbank_reviews.xlsx"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = ROOT / "notebooks"


STOPWORDS = {
    "а",
    "без",
    "более",
    "был",
    "была",
    "были",
    "было",
    "быть",
    "в",
    "вам",
    "вас",
    "весь",
    "все",
    "всё",
    "вы",
    "где",
    "да",
    "даже",
    "для",
    "до",
    "его",
    "ее",
    "её",
    "если",
    "есть",
    "еще",
    "ещё",
    "же",
    "за",
    "здесь",
    "и",
    "из",
    "или",
    "им",
    "их",
    "к",
    "как",
    "когда",
    "который",
    "ли",
    "мне",
    "можно",
    "мой",
    "мы",
    "на",
    "над",
    "надо",
    "наш",
    "не",
    "него",
    "нее",
    "ней",
    "нет",
    "ни",
    "но",
    "ну",
    "о",
    "об",
    "однако",
    "он",
    "она",
    "они",
    "оно",
    "от",
    "очень",
    "по",
    "под",
    "при",
    "про",
    "раз",
    "с",
    "сам",
    "свой",
    "себя",
    "сейчас",
    "так",
    "также",
    "такой",
    "там",
    "те",
    "тем",
    "то",
    "тоже",
    "только",
    "тот",
    "ты",
    "у",
    "уже",
    "хотя",
    "чего",
    "чей",
    "чем",
    "что",
    "чтобы",
    "это",
    "эта",
    "эти",
    "этот",
    "я",
    "банк",
    "банка",
    "банке",
    "банком",
    "банку",
    "тбанк",
    "тинькофф",
    "клиент",
    "клиента",
    "клиенту",
    "день",
    "дня",
    "дней",
    "месяц",
    "месяца",
    "месяцев",
    "год",
    "года",
    "лет",
    "сотрудник",
    "сотрудники",
    "поддержка",
    "поддержки",
    "оператор",
    "оператора",
    "операторы",
    "компания",
    "просто",
    "вопрос",
    "вопроса",
    "ответ",
    "ответа",
    "сказали",
    "сказать",
    "которое",
    "которые",
    "которых",
    "которую",
}


def ensure_dirs() -> None:
    for directory in [PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR, NOTEBOOKS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def fmt_number(value: float | int) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{int(round(value)):,}".replace(",", " ")


def fmt_float(value: float, digits: int = 2) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:.{digits}f}"


def normalize_category(series: pd.Series) -> pd.Series:
    return series.fillna("Не указано").replace({"": "Не указано", "нет": "Не указано"})


def load_dataset() -> pd.DataFrame:
    df = pd.read_excel(RAW_DATA_PATH)
    df["review_mark_num"] = pd.to_numeric(df["review_mark"], errors="coerce")
    df["review_month"] = df["review_dttm"].dt.to_period("M").astype(str)
    df["review_date"] = df["review_dttm"].dt.date.astype(str)
    df["resolution_hours"] = (
        df["finish_dttm"] - df["review_dttm"]
    ).dt.total_seconds() / 3600
    df.loc[~df["resolution_hours"].between(0, 24 * 90), "resolution_hours"] = np.nan
    df["is_negative"] = df["review_emotion"].eq("Негативный")
    df["is_positive"] = df["review_emotion"].eq("Позитивный")
    df["is_resolved"] = df["solution_flg"].eq("проблема решена")
    df["has_csat"] = df["csat_score"].notna()
    df["text_len"] = df["review_text"].fillna("").str.len()

    for col in [
        "company",
        "review_source",
        "business_line",
        "product",
        "reason",
        "review_theme",
        "subtheme",
        "solution_flg",
        "gender_cd",
        "education_level_cd",
        "marital_status_cd",
        "citizenship_country",
        "segment_name",
        "age_segment",
    ]:
        df[col] = normalize_category(df[col])

    for col in [
        "children_cnt",
        "subscription_important_flg",
        "new_flg",
        "influencer_flg",
        "csat_score",
    ]:
        if col in df:
            df[col] = df[col].fillna(0)

    df["review_text"] = df["review_text"].fillna("")
    return df


def aggregate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("review_month", as_index=False)
        .agg(
            reviews=("id_client", "size"),
            negative_share=("is_negative", "mean"),
            resolved_share=("is_resolved", "mean"),
            avg_mark=("review_mark_num", "mean"),
            median_resolution_hours=("resolution_hours", "median"),
        )
        .sort_values("review_month")
    )


def product_risk_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("product", as_index=False)
        .agg(
            reviews=("id_client", "size"),
            negative_share=("is_negative", "mean"),
            avg_mark=("review_mark_num", "mean"),
            median_resolution_hours=("resolution_hours", "median"),
        )
        .query("reviews >= 300")
        .assign(negative_reviews=lambda x: (x["reviews"] * x["negative_share"]).round(0))
        .sort_values(["negative_share", "reviews"], ascending=[False, False])
    )


def theme_pressure_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("review_theme", as_index=False)
        .agg(
            reviews=("id_client", "size"),
            negative_share=("is_negative", "mean"),
            avg_mark=("review_mark_num", "mean"),
            median_resolution_hours=("resolution_hours", "median"),
            resolved_share=("is_resolved", "mean"),
        )
        .query("reviews >= 300")
        .assign(negative_reviews=lambda x: (x["reviews"] * x["negative_share"]).round(0))
        .sort_values(["negative_reviews", "negative_share"], ascending=[False, False])
    )


def slow_theme_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("review_theme", as_index=False)
        .agg(
            reviews=("id_client", "size"),
            negative_share=("is_negative", "mean"),
            median_resolution_hours=("resolution_hours", "median"),
            p90_resolution_hours=("resolution_hours", lambda s: s.quantile(0.9)),
            resolved_share=("is_resolved", "mean"),
        )
        .query("reviews >= 300")
        .sort_values(["median_resolution_hours", "reviews"], ascending=[False, False])
    )


def segment_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("segment_name", as_index=False)
        .agg(
            reviews=("id_client", "size"),
            negative_share=("is_negative", "mean"),
            avg_mark=("review_mark_num", "mean"),
            median_resolution_hours=("resolution_hours", "median"),
        )
        .sort_values("reviews", ascending=False)
    )


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[а-яёa-z]{3,}", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def top_negative_bigrams(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    negative_texts = df.loc[df["is_negative"], "review_text"]

    for text in negative_texts:
        tokens = tokenize(text)
        if len(tokens) < 2:
            continue
        for left, right in zip(tokens, tokens[1:]):
            if left == right:
                continue
            counter[f"{left} {right}"] += 1

    most_common = counter.most_common(top_n)
    return pd.DataFrame(most_common, columns=["bigram", "count"])


def dashboard_cube(df: pd.DataFrame) -> pd.DataFrame:
    cube = (
        df.groupby(
            [
                "review_month",
                "company",
                "review_source",
                "business_line",
                "product",
                "review_theme",
                "segment_name",
            ],
            as_index=False,
        )
        .agg(
            reviews=("id_client", "size"),
            negative_reviews=("is_negative", "sum"),
            positive_reviews=("is_positive", "sum"),
            resolved_reviews=("is_resolved", "sum"),
            avg_mark=("review_mark_num", "mean"),
            median_resolution_hours=("resolution_hours", "median"),
            median_text_len=("text_len", "median"),
        )
    )
    cube["negative_share"] = cube["negative_reviews"] / cube["reviews"]
    cube["resolved_share"] = cube["resolved_reviews"] / cube["reviews"]
    return cube


def build_kpi_summary(df: pd.DataFrame) -> dict[str, object]:
    marks = df["review_mark_num"].dropna()
    monthly = aggregate_monthly(df)
    monthly_for_worst = monthly.copy()
    if len(monthly_for_worst) > 1:
        median_reviews = monthly_for_worst["reviews"].median()
        last_row = monthly_for_worst.iloc[-1]
        if last_row["reviews"] < median_reviews * 0.5:
            monthly_for_worst = monthly_for_worst.iloc[:-1]
    return {
        "total_reviews": int(len(df)),
        "unique_clients": int(df["id_client"].nunique()),
        "date_start": str(df["review_dttm"].min()),
        "date_end": str(df["review_dttm"].max()),
        "positive_share": float(df["is_positive"].mean()),
        "negative_share": float(df["is_negative"].mean()),
        "resolved_share": float(df["is_resolved"].mean()),
        "avg_mark": float(marks.mean()),
        "median_mark": float(marks.median()),
        "csat_coverage": float(df["has_csat"].mean()),
        "avg_csat": float(df.loc[df["has_csat"], "csat_score"].mean()),
        "negative_text_median": float(df.loc[df["is_negative"], "text_len"].median()),
        "positive_text_median": float(df.loc[df["is_positive"], "text_len"].median()),
        "peak_review_month": monthly.sort_values("reviews", ascending=False).iloc[0][
            "review_month"
        ],
        "worst_negative_month": monthly_for_worst.sort_values(
            "negative_share", ascending=False
        ).iloc[0]["review_month"],
    }


def svg_canvas(title: str, subtitle: str, width: int = 1200, height: int = 760) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f4ef"/>',
        '<rect x="24" y="24" width="1152" height="712" rx="28" fill="#fffdf8" stroke="#e7dfd2"/>',
        f'<text x="64" y="88" font-size="34" font-family="Arial, Helvetica, sans-serif" font-weight="700" fill="#1f2937">{escape_xml(title)}</text>',
        f'<text x="64" y="122" font-size="18" font-family="Arial, Helvetica, sans-serif" fill="#6b7280">{escape_xml(subtitle)}</text>',
    ]


def escape_xml(text: object) -> str:
    text = str(text)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def interpolate_color(value: float, min_value: float, max_value: float) -> str:
    if math.isclose(max_value, min_value):
        ratio = 0.5
    else:
        ratio = (value - min_value) / (max_value - min_value)
    start = (253, 186, 116)
    end = (196, 55, 37)
    red = round(start[0] + (end[0] - start[0]) * ratio)
    green = round(start[1] + (end[1] - start[1]) * ratio)
    blue = round(start[2] + (end[2] - start[2]) * ratio)
    return f"#{red:02x}{green:02x}{blue:02x}"


def save_svg(path: Path, elements: Iterable[str]) -> None:
    path.write_text("\n".join([*elements, "</svg>"]), encoding="utf-8")


def write_vertical_bar_chart(
    data: pd.DataFrame,
    category_col: str,
    value_col: str,
    title: str,
    subtitle: str,
    path: Path,
    value_formatter,
    fill: str = "#0f766e",
) -> None:
    width = 1200
    height = 760
    plot_left = 90
    plot_right = 1120
    plot_top = 180
    plot_bottom = 620
    plot_height = plot_bottom - plot_top
    plot_width = plot_right - plot_left
    max_value = float(data[value_col].max()) * 1.1
    bar_width = plot_width / max(len(data), 1) * 0.62
    gap = plot_width / max(len(data), 1)

    svg = svg_canvas(title, subtitle, width=width, height=height)

    for i in range(6):
        y = plot_bottom - plot_height * i / 5
        value = max_value * i / 5
        svg.append(
            f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" stroke="#ebe4d8" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{plot_left - 12}" y="{y + 6:.1f}" text-anchor="end" font-size="15" font-family="Arial, Helvetica, sans-serif" fill="#6b7280">{escape_xml(value_formatter(value))}</text>'
        )

    for idx, row in data.reset_index(drop=True).iterrows():
        x_center = plot_left + gap * idx + gap / 2
        bar_height = 0 if max_value == 0 else plot_height * row[value_col] / max_value
        x = x_center - bar_width / 2
        y = plot_bottom - bar_height
        label = str(row[category_col])
        svg.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" rx="10" fill="{fill}"/>'
        )
        svg.append(
            f'<text x="{x_center:.1f}" y="{y - 12:.1f}" text-anchor="middle" font-size="15" font-family="Arial, Helvetica, sans-serif" fill="#1f2937">{escape_xml(value_formatter(row[value_col]))}</text>'
        )
        svg.append(
            f'<text x="{x_center:.1f}" y="{plot_bottom + 26:.1f}" text-anchor="middle" font-size="15" font-family="Arial, Helvetica, sans-serif" fill="#374151">{escape_xml(label)}</text>'
        )

    save_svg(path, svg)


def write_line_chart(
    data: pd.DataFrame,
    category_col: str,
    value_col: str,
    title: str,
    subtitle: str,
    path: Path,
    line_color: str = "#c2410c",
) -> None:
    width = 1200
    height = 760
    plot_left = 90
    plot_right = 1120
    plot_top = 180
    plot_bottom = 620
    plot_height = plot_bottom - plot_top
    plot_width = plot_right - plot_left
    max_value = float(data[value_col].max()) * 1.1

    svg = svg_canvas(title, subtitle, width=width, height=height)

    for i in range(6):
        y = plot_bottom - plot_height * i / 5
        value = max_value * i / 5
        svg.append(
            f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" stroke="#ebe4d8" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{plot_left - 12}" y="{y + 6:.1f}" text-anchor="end" font-size="15" font-family="Arial, Helvetica, sans-serif" fill="#6b7280">{escape_xml(pct(value))}</text>'
        )

    points: list[str] = []
    for idx, row in data.reset_index(drop=True).iterrows():
        x = plot_left + plot_width * idx / max(len(data) - 1, 1)
        y = plot_bottom - (0 if max_value == 0 else plot_height * row[value_col] / max_value)
        points.append(f"{x:.1f},{y:.1f}")
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{line_color}" stroke="#fffdf8" stroke-width="3"/>'
        )
        svg.append(
            f'<text x="{x:.1f}" y="{y - 16:.1f}" text-anchor="middle" font-size="15" font-family="Arial, Helvetica, sans-serif" fill="#1f2937">{escape_xml(pct(row[value_col]))}</text>'
        )
        svg.append(
            f'<text x="{x:.1f}" y="{plot_bottom + 28:.1f}" text-anchor="middle" font-size="15" font-family="Arial, Helvetica, sans-serif" fill="#374151">{escape_xml(row[category_col])}</text>'
        )

    svg.append(
        f'<polyline points="{" ".join(points)}" fill="none" stroke="{line_color}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    save_svg(path, svg)


def write_horizontal_bar_chart(
    data: pd.DataFrame,
    category_col: str,
    value_col: str,
    title: str,
    subtitle: str,
    path: Path,
    label_formatter,
    color_col: str | None = None,
) -> None:
    width = 1200
    height = 760
    plot_left = 360
    plot_right = 1080
    plot_top = 180
    row_height = 40
    row_gap = 18
    max_value = float(data[value_col].max()) * 1.12
    min_color_value = (
        float(data[color_col].min()) if color_col is not None else float(data[value_col].min())
    )
    max_color_value = (
        float(data[color_col].max()) if color_col is not None else float(data[value_col].max())
    )

    svg = svg_canvas(title, subtitle, width=width, height=height)

    for idx, row in data.reset_index(drop=True).iterrows():
        y = plot_top + idx * (row_height + row_gap)
        width_ratio = 0 if max_value == 0 else row[value_col] / max_value
        bar_width = (plot_right - plot_left) * width_ratio
        fill_value = row[color_col] if color_col is not None else row[value_col]
        fill = interpolate_color(fill_value, min_color_value, max_color_value)
        svg.append(
            f'<text x="{plot_left - 18}" y="{y + 27:.1f}" text-anchor="end" font-size="18" font-family="Arial, Helvetica, sans-serif" fill="#1f2937">{escape_xml(row[category_col])}</text>'
        )
        svg.append(
            f'<rect x="{plot_left}" y="{y:.1f}" width="{plot_right - plot_left}" height="{row_height}" rx="12" fill="#f2ece2"/>'
        )
        svg.append(
            f'<rect x="{plot_left}" y="{y:.1f}" width="{bar_width:.1f}" height="{row_height}" rx="12" fill="{fill}"/>'
        )
        svg.append(
            f'<text x="{plot_left + bar_width + 14:.1f}" y="{y + 26:.1f}" font-size="17" font-family="Arial, Helvetica, sans-serif" fill="#374151">{escape_xml(label_formatter(row))}</text>'
        )

    save_svg(path, svg)


def create_figures(
    monthly: pd.DataFrame,
    product_risk: pd.DataFrame,
    theme_pressure: pd.DataFrame,
    slow_themes: pd.DataFrame,
    bigrams: pd.DataFrame,
) -> None:
    write_vertical_bar_chart(
        data=monthly,
        category_col="review_month",
        value_col="reviews",
        title="Monthly review volume",
        subtitle="How the external feedback flow changed during 2025",
        path=FIGURES_DIR / "01_monthly_reviews.svg",
        value_formatter=lambda value: fmt_number(value),
        fill="#14532d",
    )

    write_line_chart(
        data=monthly,
        category_col="review_month",
        value_col="negative_share",
        title="Monthly negative share",
        subtitle="Share of reviews labelled as negative",
        path=FIGURES_DIR / "02_monthly_negative_share.svg",
        line_color="#b45309",
    )

    write_horizontal_bar_chart(
        data=product_risk.head(12),
        category_col="product",
        value_col="negative_share",
        title="Product risk by negative share",
        subtitle="Products with at least 300 reviews, sorted by negative share",
        path=FIGURES_DIR / "03_product_risk.svg",
        label_formatter=lambda row: (
            f"{pct(row['negative_share'])} negative, {fmt_number(row['reviews'])} reviews"
        ),
        color_col="negative_share",
    )

    write_horizontal_bar_chart(
        data=theme_pressure.head(12),
        category_col="review_theme",
        value_col="negative_reviews",
        title="Themes generating the largest negative load",
        subtitle="Negative review volume combines both scale and dissatisfaction intensity",
        path=FIGURES_DIR / "04_theme_negative_volume.svg",
        label_formatter=lambda row: (
            f"{fmt_number(row['negative_reviews'])} negative reviews, {pct(row['negative_share'])} negative share"
        ),
        color_col="negative_share",
    )

    write_horizontal_bar_chart(
        data=slow_themes.head(12),
        category_col="review_theme",
        value_col="median_resolution_hours",
        title="Slowest themes by median resolution time",
        subtitle="Themes with at least 300 reviews",
        path=FIGURES_DIR / "05_slowest_themes.svg",
        label_formatter=lambda row: (
            f"{fmt_float(row['median_resolution_hours'], 1)}h median, {pct(row['resolved_share'])} resolved"
        ),
        color_col="median_resolution_hours",
    )

    write_horizontal_bar_chart(
        data=bigrams.head(12),
        category_col="bigram",
        value_col="count",
        title="Most frequent bigrams in negative reviews",
        subtitle="Tokenized on Russian text after removing generic and brand-related stopwords",
        path=FIGURES_DIR / "06_negative_bigrams.svg",
        label_formatter=lambda row: f"{fmt_number(row['count'])} mentions",
        color_col="count",
    )


def highlight_findings(
    kpis: dict[str, object],
    product_risk: pd.DataFrame,
    theme_pressure: pd.DataFrame,
    slow_themes: pd.DataFrame,
    segments: pd.DataFrame,
) -> list[str]:
    top_product = product_risk.iloc[0]
    debit_row = product_risk.loc[product_risk["product"] == "дебетовая карта"].iloc[0]
    credit_row = product_risk.loc[product_risk["product"] == "кредитная карта"].iloc[0]
    top_theme = theme_pressure.iloc[0]
    slow_theme = slow_themes.iloc[0]
    top_segment = segments.query("reviews >= 1000").sort_values(
        "negative_share", ascending=False
    ).iloc[0]

    return [
        (
            f"Отзывы сильно поляризованы: {pct(kpis['positive_share'])} позитивных против "
            f"{pct(kpis['negative_share'])} негативных, а медианный негативный текст "
            f"длиннее позитивного на {int(kpis['negative_text_median'] - kpis['positive_text_median'])} символов."
        ),
        (
            f"Наибольшая продуктовая зона риска среди продуктов с заметным объёмом: "
            f"«{top_product['product']}» с {pct(top_product['negative_share'])} негатива "
            f"при {fmt_number(top_product['reviews'])} отзывах."
        ),
        (
            f"Основной объём боли несут карты: дебетовая карта даёт "
            f"{fmt_number(debit_row['negative_reviews'])} негативных отзывов, а кредитная карта "
            f"имеет {pct(credit_row['negative_share'])} негативной доли."
        ),
        (
            f"Самая тяжёлая тема по нагрузке на поддержку — «{top_theme['review_theme']}»: "
            f"{fmt_number(top_theme['negative_reviews'])} негативных отзывов и "
            f"{pct(top_theme['negative_share'])} негативной доли."
        ),
        (
            f"Самый медленный крупный блок — «{slow_theme['review_theme']}»: "
            f"{fmt_float(slow_theme['median_resolution_hours'], 1)} часа медианного времени закрытия."
        ),
        (
            f"На уровне сегментов самый высокий риск среди крупных аудиторий у сегмента "
            f"«{top_segment['segment_name']}» — {pct(top_segment['negative_share'])} негатива."
        ),
    ]


def write_markdown_report(
    kpis: dict[str, object],
    monthly: pd.DataFrame,
    product_risk: pd.DataFrame,
    theme_pressure: pd.DataFrame,
    slow_themes: pd.DataFrame,
    bigrams: pd.DataFrame,
    segments: pd.DataFrame,
) -> None:
    findings = highlight_findings(kpis, product_risk, theme_pressure, slow_themes, segments)
    markdown = f"""# T-Банк: отзывы клиентов

## О проекте

Этот pet project разбирает клиентские отзывы о продуктах и сервисах Т-Банка. Цель анализа —
понять, где сосредоточен основной негатив, какие темы создают наибольшую нагрузку на поддержку
и какие пользовательские сегменты или каналы коммуникации требуют отдельного внимания.

## Данные

- Период отзывов: {kpis["date_start"]} — {kpis["date_end"]}
- Всего отзывов: {fmt_number(kpis["total_reviews"])}
- Уникальных клиентов: {fmt_number(kpis["unique_clients"])}
- Средняя числовая оценка: {fmt_float(kpis["avg_mark"], 2)}
- Доля негатива: {pct(kpis["negative_share"])}
- Доля кейсов с отметкой `проблема решена`: {pct(kpis["resolved_share"])}
- Покрытие CSAT: {pct(kpis["csat_coverage"])}

## Главные выводы

"""
    for finding in findings:
        markdown += f"- {finding}\n"

    markdown += f"""

## Что лежит за метриками

### 1. Динамика

- Пиковый месяц по объёму отзывов: `{kpis["peak_review_month"]}`
- Худший месяц по доле негатива: `{kpis["worst_negative_month"]}`
- В начале года негатив был выше, затем весной качество улучшилось, но в августе и осенью снова усилилось напряжение.

### 2. Продуктовые зоны риска

Топ продуктовых категорий по негативной доле среди продуктов с достаточным объёмом:

{dataframe_to_markdown(product_risk.head(10))}

### 3. Темы с самым большим негативным давлением

{dataframe_to_markdown(theme_pressure.head(10))}

### 4. Самые медленные темы

{dataframe_to_markdown(slow_themes.head(10))}

### 5. Язык негативных отзывов

Ниже — самые частые биграммы после удаления общеязыковых слов и названия бренда.
Они помогают понять, какие сценарии чаще всего стоят за негативом.

{dataframe_to_markdown(bigrams.head(12))}

## Практическая ценность

На основе этого анализа можно собрать несколько рабочих гипотез:

- Вынести карточные проблемы, AML и погашение кредитов в отдельный контур мониторинга.
- Для мобильных и кредитных продуктов запустить приоритетный разбор причин низких оценок.
- Отдельно отследить публичные источники, где жалобы длиннее и эмоциональнее, а закрытие идёт дольше.
- Проверить, какие темы генерируют высокий негатив при низкой resolved-rate, и переразложить SLA или маршрутизацию обращений.
"""
    (REPORTS_DIR / "report.md").write_text(markdown, encoding="utf-8")


def dataframe_to_html(df: pd.DataFrame, digits: int = 3) -> str:
    formatted = df.copy()
    for col in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[col]):
            formatted[col] = formatted[col].map(
                lambda value: "" if pd.isna(value) else round(float(value), digits)
            )
    return formatted.to_html(index=False, classes="data-table", border=0)


def dataframe_to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    formatted = df.copy()
    for col in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[col]):
            formatted[col] = formatted[col].map(
                lambda value: "" if pd.isna(value) else round(float(value), digits)
            )
    headers = [str(col) for col in formatted.columns]
    separator = ["---"] * len(headers)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]
    for record in formatted.to_dict(orient="records"):
        row = [str(record[col]).replace("|", "/") for col in headers]
        rows.append("| " + " | ".join(row) + " |")
    return "\n".join(rows)


def write_dashboard_html(
    kpis: dict[str, object],
    monthly: pd.DataFrame,
    cube: pd.DataFrame,
    product_risk: pd.DataFrame,
    theme_pressure: pd.DataFrame,
    slow_themes: pd.DataFrame,
    bigrams: pd.DataFrame,
) -> None:
    findings = highlight_findings(
        kpis,
        product_risk,
        theme_pressure,
        slow_themes,
        segment_table(load_dataset()),
    )
    cube_records = cube.to_dict(orient="records")
    bigram_records = bigrams.to_dict(orient="records")
    html = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>T-Банк: отзывы клиентов</title>
  <style>
    :root {{
      --bg: #f5efe5;
      --card: #fffdf8;
      --border: #e8dece;
      --text: #1f2937;
      --muted: #6b7280;
      --accent: #14532d;
      --accent-2: #b45309;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Arial, sans-serif;
      background: radial-gradient(circle at top left, #fff8ef, var(--bg) 45%, #efe5d6 100%);
      color: var(--text);
    }}
    .page {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 40px 20px 64px;
    }}
    .hero {{
      background: linear-gradient(135deg, #fff8ed, #fffdf8 60%, #f3eadb);
      border: 1px solid var(--border);
      border-radius: 28px;
      padding: 32px;
      box-shadow: 0 20px 50px rgba(91, 63, 20, 0.08);
    }}
    h1 {{
      margin: 0 0 10px;
      font-size: 42px;
    }}
    .lead {{
      margin: 0;
      max-width: 880px;
      line-height: 1.6;
      color: var(--muted);
      font-size: 18px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 16px;
      margin-top: 28px;
    }}
    .kpi {{
      padding: 18px 20px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 20px;
    }}
    .kpi .label {{
      display: block;
      color: var(--muted);
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      margin-bottom: 8px;
    }}
    .kpi .value {{
      font-size: 30px;
      font-weight: 700;
    }}
    .section {{
      margin-top: 28px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 24px;
      padding: 28px;
    }}
    .filters {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
      margin-top: 20px;
    }}
    .filter label {{
      display: block;
      font-size: 13px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 8px;
    }}
    select {{
      width: 100%;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: #fff;
      color: var(--text);
      font-size: 15px;
    }}
    h2 {{
      margin: 0 0 18px;
      font-size: 28px;
    }}
    h3 {{
      margin: 26px 0 12px;
      font-size: 22px;
    }}
    ul {{
      margin: 0;
      padding-left: 22px;
    }}
    li {{
      margin-bottom: 10px;
      line-height: 1.55;
    }}
    img {{
      width: 100%;
      border-radius: 18px;
      border: 1px solid var(--border);
      background: #fff;
      margin-top: 14px;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 24px;
    }}
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    .data-table th,
    .data-table td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    .data-table th {{
      background: #fbf5ea;
    }}
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 24px;
    }}
    .chart-card {{
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 18px;
      background: #fffefb;
    }}
    .chart-card h3 {{
      margin-top: 0;
    }}
    .chart-note {{
      color: var(--muted);
      font-size: 14px;
      margin-top: 6px;
    }}
    .bars {{
      display: flex;
      flex-direction: column;
      gap: 12px;
      margin-top: 16px;
    }}
    .bar-row {{
      display: grid;
      grid-template-columns: 180px 1fr 120px;
      gap: 12px;
      align-items: center;
      font-size: 14px;
    }}
    .bar-track {{
      height: 14px;
      background: #f1e8da;
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #f59e0b, #b45309);
    }}
    .line-chart {{
      width: 100%;
      height: 320px;
      margin-top: 10px;
    }}
    .line-chart text {{
      font-family: Arial, sans-serif;
      font-size: 12px;
      fill: #6b7280;
    }}
    .line-chart .series {{
      fill: none;
      stroke: #14532d;
      stroke-width: 4;
      stroke-linecap: round;
      stroke-linejoin: round;
    }}
    .line-chart .point {{
      fill: #14532d;
      stroke: #fffefb;
      stroke-width: 2;
    }}
  </style>
</head>
<body>
  <div class="page">
    <section class="hero">
      <h1>Voice of Customer: отзывы клиентов Т-Банка</h1>
      <p class="lead">
        Портфельный проект по анализу клиентского опыта на внешних площадках. Фокус — найти
        продуктовые и тематические зоны риска, где негатив накапливается быстрее всего и где
        поддержка тратит больше времени на закрытие кейса.
      </p>
      <div class="grid">
        <div class="kpi"><span class="label">Всего отзывов</span><span class="value" id="kpi-reviews">{fmt_number(kpis["total_reviews"])}</span></div>
        <div class="kpi"><span class="label">Доля негатива</span><span class="value" id="kpi-negative">{pct(kpis["negative_share"])}</span></div>
        <div class="kpi"><span class="label">Доля решённых кейсов</span><span class="value" id="kpi-resolved">{pct(kpis["resolved_share"])}</span></div>
        <div class="kpi"><span class="label">Средняя оценка</span><span class="value" id="kpi-mark">{fmt_float(kpis["avg_mark"], 2)}</span></div>
        <div class="kpi"><span class="label">Медиана времени закрытия</span><span class="value" id="kpi-resolution">n/a</span></div>
      </div>
    </section>

    <section class="section">
      <h2>Фильтры и инсайты</h2>
      <div class="filters">
        <div class="filter">
          <label for="filter-month">Месяц</label>
          <select id="filter-month"></select>
        </div>
        <div class="filter">
          <label for="filter-company">Компания</label>
          <select id="filter-company"></select>
        </div>
        <div class="filter">
          <label for="filter-source">Источник</label>
          <select id="filter-source"></select>
        </div>
        <div class="filter">
          <label for="filter-line">Бизнес-линия</label>
          <select id="filter-line"></select>
        </div>
        <div class="filter">
          <label for="filter-segment">Сегмент</label>
          <select id="filter-segment"></select>
        </div>
      </div>
      <h3>Ключевые инсайты</h3>
      <ul>
        {"".join(f"<li>{escape_xml(item)}</li>" for item in findings)}
      </ul>
    </section>

    <section class="section">
      <h2>Интерактивная аналитика</h2>
      <div class="chart-grid">
        <div class="chart-card">
          <h3>Динамика доли негатива</h3>
          <div class="chart-note">Линия пересчитывается с учётом выбранных фильтров.</div>
          <svg class="line-chart" id="line-negative-share" viewBox="0 0 520 320" preserveAspectRatio="none"></svg>
        </div>
        <div class="chart-card">
          <h3>Топ продуктов по негативной нагрузке</h3>
          <div class="chart-note">Чем длиннее полоса, тем больше негативных отзывов в выбранном срезе.</div>
          <div class="bars" id="product-bars"></div>
        </div>
        <div class="chart-card">
          <h3>Топ тем по негативной нагрузке</h3>
          <div class="chart-note">Помогает быстро увидеть, где поддержка получает наибольший объём боли.</div>
          <div class="bars" id="theme-bars"></div>
        </div>
        <div class="chart-card">
          <h3>Частые биграммы негатива</h3>
          <div class="chart-note">Этот блок остаётся глобальным и показывает типовой язык жалоб.</div>
          <div class="bars" id="bigram-bars"></div>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Таблицы</h2>
      <div class="two-col">
        <div>
          <h3>Сегменты</h3>
          <div id="segment-table"></div>
        </div>
        <div>
          <h3>Источники</h3>
          <div id="source-table"></div>
        </div>
      </div>
      <h3>Базовые агрегаты</h3>
      {dataframe_to_html(monthly)}
    </section>
  </div>
  <script id="cube-data" type="application/json">{json.dumps(cube_records, ensure_ascii=False)}</script>
  <script id="bigram-data" type="application/json">{json.dumps(bigram_records, ensure_ascii=False)}</script>
  <script>
    const cube = JSON.parse(document.getElementById('cube-data').textContent);
    const bigrams = JSON.parse(document.getElementById('bigram-data').textContent);
    const filters = {{
      month: document.getElementById('filter-month'),
      company: document.getElementById('filter-company'),
      source: document.getElementById('filter-source'),
      line: document.getElementById('filter-line'),
      segment: document.getElementById('filter-segment'),
    }};

    const formatInt = (value) => new Intl.NumberFormat('ru-RU').format(Math.round(value || 0));
    const formatPct = (value) => `${{(100 * (value || 0)).toFixed(1)}}%`;
    const formatFloat = (value) => value == null || Number.isNaN(value) ? 'n/a' : value.toFixed(2);
    const formatHours = (value) => value == null || Number.isNaN(value) ? 'n/a' : `${{value.toFixed(1)}} ч`;

    function uniqueValues(field) {{
      return ['Все', ...new Set(cube.map(row => row[field]).filter(Boolean))];
    }}

    function populateSelect(select, values) {{
      select.innerHTML = values.map(value => `<option value="${{value}}">${{value}}</option>`).join('');
    }}

    populateSelect(filters.month, uniqueValues('review_month'));
    populateSelect(filters.company, uniqueValues('company'));
    populateSelect(filters.source, uniqueValues('review_source'));
    populateSelect(filters.line, uniqueValues('business_line'));
    populateSelect(filters.segment, uniqueValues('segment_name'));

    function matches(row, field, selected) {{
      return selected === 'Все' || row[field] === selected;
    }}

    function filteredCube(ignoreMonth = false) {{
      return cube.filter(row =>
        (ignoreMonth || matches(row, 'review_month', filters.month.value)) &&
        matches(row, 'company', filters.company.value) &&
        matches(row, 'review_source', filters.source.value) &&
        matches(row, 'business_line', filters.line.value) &&
        matches(row, 'segment_name', filters.segment.value)
      );
    }}

    function aggregate(rows, field) {{
      const grouped = new Map();
      for (const row of rows) {{
        const key = row[field];
        if (!grouped.has(key)) {{
          grouped.set(key, {{
            key,
            reviews: 0,
            negative_reviews: 0,
            positive_reviews: 0,
            resolved_reviews: 0,
            avg_mark_sum: 0,
            avg_mark_weight: 0,
            resolution_sum: 0,
            resolution_weight: 0,
          }});
        }}
        const item = grouped.get(key);
        item.reviews += row.reviews;
        item.negative_reviews += row.negative_reviews;
        item.positive_reviews += row.positive_reviews;
        item.resolved_reviews += row.resolved_reviews;
        if (row.avg_mark !== null) {{
          item.avg_mark_sum += row.avg_mark * row.reviews;
          item.avg_mark_weight += row.reviews;
        }}
        if (row.median_resolution_hours !== null) {{
          item.resolution_sum += row.median_resolution_hours * row.reviews;
          item.resolution_weight += row.reviews;
        }}
      }}
      return Array.from(grouped.values()).map(item => ({{
        key: item.key,
        reviews: item.reviews,
        negative_reviews: item.negative_reviews,
        positive_reviews: item.positive_reviews,
        resolved_reviews: item.resolved_reviews,
        negative_share: item.reviews ? item.negative_reviews / item.reviews : 0,
        resolved_share: item.reviews ? item.resolved_reviews / item.reviews : 0,
        avg_mark: item.avg_mark_weight ? item.avg_mark_sum / item.avg_mark_weight : null,
        resolution_hours: item.resolution_weight ? item.resolution_sum / item.resolution_weight : null,
      }}));
    }}

    function renderKpis(rows) {{
      const totals = aggregate(rows, 'company').reduce((acc, row) => {{
        acc.reviews += row.reviews;
        acc.negative_reviews += row.negative_reviews;
        acc.resolved_reviews += row.resolved_reviews;
        if (row.avg_mark !== null) {{
          acc.avg_mark_sum += row.avg_mark * row.reviews;
          acc.avg_mark_weight += row.reviews;
        }}
        if (row.resolution_hours !== null) {{
          acc.resolution_sum += row.resolution_hours * row.reviews;
          acc.resolution_weight += row.reviews;
        }}
        return acc;
      }}, {{ reviews: 0, negative_reviews: 0, resolved_reviews: 0, avg_mark_sum: 0, avg_mark_weight: 0, resolution_sum: 0, resolution_weight: 0 }});

      document.getElementById('kpi-reviews').textContent = formatInt(totals.reviews);
      document.getElementById('kpi-negative').textContent = formatPct(totals.reviews ? totals.negative_reviews / totals.reviews : 0);
      document.getElementById('kpi-resolved').textContent = formatPct(totals.reviews ? totals.resolved_reviews / totals.reviews : 0);
      document.getElementById('kpi-mark').textContent = formatFloat(totals.avg_mark_weight ? totals.avg_mark_sum / totals.avg_mark_weight : null);
      document.getElementById('kpi-resolution').textContent = formatHours(totals.resolution_weight ? totals.resolution_sum / totals.resolution_weight : null);
    }}

    function renderBars(elementId, rows, labelFormatter) {{
      const container = document.getElementById(elementId);
      if (!rows.length) {{
        container.innerHTML = '<div class="chart-note">Нет данных для выбранных фильтров.</div>';
        return;
      }}
      const maxValue = Math.max(...rows.map(row => row.value), 1);
      container.innerHTML = rows.map(row => `
        <div class="bar-row">
          <div>${{row.label}}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${{(100 * row.value / maxValue).toFixed(1)}}%"></div></div>
          <div>${{labelFormatter(row)}}</div>
        </div>
      `).join('');
    }}

    function renderLineChart(rows) {{
      const svg = document.getElementById('line-negative-share');
      const monthly = aggregate(rows, 'review_month').sort((a, b) => a.key.localeCompare(b.key));
      if (!monthly.length) {{
        svg.innerHTML = '';
        return;
      }}
      const width = 520;
      const height = 320;
      const left = 44;
      const right = 500;
      const top = 20;
      const bottom = 270;
      const plotWidth = right - left;
      const plotHeight = bottom - top;
      const maxValue = Math.max(...monthly.map(row => row.negative_share), 0.01) * 1.15;
      const points = monthly.map((row, index) => {{
        const x = left + (monthly.length === 1 ? plotWidth / 2 : plotWidth * index / (monthly.length - 1));
        const y = bottom - plotHeight * row.negative_share / maxValue;
        return {{ ...row, x, y }};
      }});
      const grid = [0, 0.25, 0.5, 0.75, 1].map(part => {{
        const y = bottom - plotHeight * part;
        return `<line x1="${{left}}" y1="${{y}}" x2="${{right}}" y2="${{y}}" stroke="#ece3d4"/>
          <text x="${{left - 8}}" y="${{y + 4}}" text-anchor="end">${{Math.round(maxValue * part * 100)}}%</text>`;
      }}).join('');
      const labels = points.map(point =>
        `<text x="${{point.x}}" y="${{bottom + 22}}" text-anchor="middle">${{point.key}}</text>`
      ).join('');
      const path = points.map((point, index) => `${{index === 0 ? 'M' : 'L'}} ${{point.x}} ${{point.y}}`).join(' ');
      const dots = points.map(point => `
        <circle class="point" cx="${{point.x}}" cy="${{point.y}}" r="4"></circle>
        <text x="${{point.x}}" y="${{point.y - 10}}" text-anchor="middle">${{(point.negative_share * 100).toFixed(1)}}%</text>
      `).join('');
      svg.innerHTML = `
        ${{grid}}
        <path class="series" d="${{path}}"></path>
        ${{dots}}
        ${{labels}}
      `;
    }}

    function renderTables(rows) {{
      const segments = aggregate(rows, 'segment_name')
        .sort((a, b) => b.reviews - a.reviews)
        .slice(0, 8);
      const sources = aggregate(rows, 'review_source')
        .sort((a, b) => b.reviews - a.reviews)
        .slice(0, 8);

      const makeTable = (items, title) => `
        <table class="data-table">
          <thead>
            <tr>
              <th>${{title}}</th>
              <th>Отзывы</th>
              <th>Негатив</th>
              <th>Средняя оценка</th>
            </tr>
          </thead>
          <tbody>
            ${{items.map(item => `
              <tr>
                <td>${{item.key}}</td>
                <td>${{formatInt(item.reviews)}}</td>
                <td>${{formatPct(item.negative_share)}}</td>
                <td>${{formatFloat(item.avg_mark)}}</td>
              </tr>
            `).join('')}}
          </tbody>
        </table>
      `;

      document.getElementById('segment-table').innerHTML = makeTable(segments, 'Сегмент');
      document.getElementById('source-table').innerHTML = makeTable(sources, 'Источник');
    }}

    function render() {{
      const currentRows = filteredCube(false);
      renderKpis(currentRows);
      renderLineChart(filteredCube(true));

      const topProducts = aggregate(currentRows, 'product')
        .sort((a, b) => b.negative_reviews - a.negative_reviews)
        .slice(0, 8)
        .map(row => ({{
          label: row.key,
          value: row.negative_reviews,
          negativeShare: row.negative_share,
        }}));

      const topThemes = aggregate(currentRows, 'review_theme')
        .sort((a, b) => b.negative_reviews - a.negative_reviews)
        .slice(0, 8)
        .map(row => ({{
          label: row.key,
          value: row.negative_reviews,
          negativeShare: row.negative_share,
        }}));

      renderBars('product-bars', topProducts, row => `${{formatInt(row.value)}} neg. / ${{formatPct(row.negativeShare)}}`);
      renderBars('theme-bars', topThemes, row => `${{formatInt(row.value)}} neg. / ${{formatPct(row.negativeShare)}}`);
      renderBars('bigram-bars', bigrams.slice(0, 8).map(row => ({{
        label: row.bigram,
        value: row.count,
      }})), row => formatInt(row.value));
      renderTables(currentRows);
    }}

    Object.values(filters).forEach(select => select.addEventListener('change', render));
    render();
  </script>
</body>
</html>
"""
    (REPORTS_DIR / "dashboard.html").write_text(html, encoding="utf-8")


def make_notebook() -> None:
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# T-Банк: отзывы клиентов\n",
                "\n",
                "Ноутбук повторяет основную структуру pet project и работает поверх уже подготовленных CSV-файлов из `data/processed`.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from pathlib import Path\n",
                "import json\n",
                "import pandas as pd\n",
                "\n",
                "ROOT = Path('..').resolve()\n",
                "processed = ROOT / 'data' / 'processed'\n",
                "monthly = pd.read_csv(processed / 'monthly_metrics.csv')\n",
                "product_risk = pd.read_csv(processed / 'product_risk.csv')\n",
                "theme_pressure = pd.read_csv(processed / 'theme_pressure.csv')\n",
                "slow_themes = pd.read_csv(processed / 'slow_themes.csv')\n",
                "bigrams = pd.read_csv(processed / 'top_negative_bigrams.csv')\n",
                "with open(processed / 'kpi_summary.json', 'r', encoding='utf-8') as f:\n",
                "    kpis = json.load(f)\n",
                "kpis\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Динамика отзывов\n",
                "\n",
                "Смотрим, как менялись объём и доля негатива по месяцам.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["monthly\n"],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Продуктовый риск\n",
                "\n",
                "Какие продукты дают самый высокий негатив среди категорий с ощутимым объёмом отзывов.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["product_risk.head(15)\n"],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Темы, создающие основную нагрузку\n",
                "\n",
                "Здесь важны сразу две вещи: сколько негатива тема генерирует и насколько часто в ней возникает негатив.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["theme_pressure.head(15)\n"],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Медленные сценарии поддержки\n",
                "\n",
                "По этим темам поддержка тратит больше всего времени на закрытие кейсов.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["slow_themes.head(15)\n"],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Язык негатива\n",
                "\n",
                "Топ биграмм помогает быстро понять типовые причины недовольства клиентов.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["bigrams.head(20)\n"],
        },
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (NOTEBOOKS_DIR / "tbank_reviews_analysis.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_readme(
    kpis: dict[str, object],
    product_risk: pd.DataFrame,
    theme_pressure: pd.DataFrame,
    slow_themes: pd.DataFrame,
    segments: pd.DataFrame,
) -> None:
    findings = highlight_findings(kpis, product_risk, theme_pressure, slow_themes, segments)
    readme = f"""# T-Банк: анализ клиентских отзывов

Портфельный pet project по анализу клиентского опыта на реальном датасете с отзывами о продуктах,
сервисах и поддержке Т-Банка. Проект показывает не только базовый EDA, но и продуктовый взгляд:
где копится негатив, какие темы перегружают поддержку и какие сегменты клиентов сталкиваются с
самыми проблемными сценариями.

## Что внутри

- `src/build_project.py` — основной воспроизводимый пайплайн.
- `data/processed/` — подготовленные таблицы для анализа.
- `reports/report.md` — короткий аналитический отчёт.
- `reports/dashboard.html` — локальный HTML-дашборд.
- `reports/figures/` — SVG-графики для README и отчёта.
- `notebooks/tbank_reviews_analysis.ipynb` — ноутбук с повторением ключевых шагов.

## Датасет

- Источник: кейс DANO / НИУ ВШЭ, датасет №4 «Т-Банк: отзывы клиентов о Т-Банке»
- Период: {kpis["date_start"]} — {kpis["date_end"]}
- Объём: {fmt_number(kpis["total_reviews"])} отзывов
- Уникальных клиентов: {fmt_number(kpis["unique_clients"])}
- Доля негатива: {pct(kpis["negative_share"])}
- Средняя числовая оценка: {fmt_float(kpis["avg_mark"], 2)}

## Главные выводы

"""
    for finding in findings:
        readme += f"- {finding}\n"

    readme += """

## Вопросы, на которые отвечает проект

1. Как меняется объём отзывов и доля негатива по месяцам?
2. Какие продукты дают наибольшую концентрацию негативного опыта?
3. Какие темы создают самую большую нагрузку на поддержку?
4. Какие сценарии закрываются дольше всего?
5. Какие паттерны чаще всего встречаются в текстах негативных отзывов?

## Основные артефакты

### 1. Динамика отзывов

![Monthly reviews](reports/figures/01_monthly_reviews.svg)

![Monthly negative share](reports/figures/02_monthly_negative_share.svg)

### 2. Самые рискованные продукты

![Product risk](reports/figures/03_product_risk.svg)

### 3. Темы с самым большим негативным давлением

![Theme pressure](reports/figures/04_theme_negative_volume.svg)

### 4. Медленные сценарии

![Slow themes](reports/figures/05_slowest_themes.svg)

### 5. Язык негатива

![Negative bigrams](reports/figures/06_negative_bigrams.svg)

## Как запустить

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python src/build_project.py
```

После запуска обновятся:

- `data/processed/*.csv`
- `reports/report.md`
- `reports/dashboard.html`
- `reports/figures/*.svg`
- `notebooks/tbank_reviews_analysis.ipynb`

## Идеи для развития

- Добавить тематическое моделирование и кластеризацию жалоб.
- Построить модель раннего обнаружения негативных кейсов.
- Вынести результат в Streamlit/BI-дашборд.
- Сделать сравнение каналов отзывов по SLA и вероятности эскалации.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")


def export_tables(
    df: pd.DataFrame,
    monthly: pd.DataFrame,
    cube: pd.DataFrame,
    product_risk: pd.DataFrame,
    theme_pressure: pd.DataFrame,
    slow_themes: pd.DataFrame,
    bigrams: pd.DataFrame,
    segments: pd.DataFrame,
    kpis: dict[str, object],
) -> None:
    df.to_csv(PROCESSED_DIR / "tbank_reviews_cleaned.csv", index=False)
    monthly.to_csv(PROCESSED_DIR / "monthly_metrics.csv", index=False)
    cube.to_csv(PROCESSED_DIR / "dashboard_cube.csv", index=False)
    product_risk.to_csv(PROCESSED_DIR / "product_risk.csv", index=False)
    theme_pressure.to_csv(PROCESSED_DIR / "theme_pressure.csv", index=False)
    slow_themes.to_csv(PROCESSED_DIR / "slow_themes.csv", index=False)
    bigrams.to_csv(PROCESSED_DIR / "top_negative_bigrams.csv", index=False)
    segments.to_csv(PROCESSED_DIR / "segment_summary.csv", index=False)
    (PROCESSED_DIR / "kpi_summary.json").write_text(
        json.dumps(kpis, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    df = load_dataset()
    monthly = aggregate_monthly(df)
    product_risk = product_risk_table(df)
    theme_pressure = theme_pressure_table(df)
    slow_themes = slow_theme_table(df)
    bigrams = top_negative_bigrams(df)
    segments = segment_table(df)
    cube = dashboard_cube(df)
    kpis = build_kpi_summary(df)

    export_tables(
        df=df,
        monthly=monthly,
        cube=cube,
        product_risk=product_risk,
        theme_pressure=theme_pressure,
        slow_themes=slow_themes,
        bigrams=bigrams,
        segments=segments,
        kpis=kpis,
    )
    create_figures(monthly, product_risk, theme_pressure, slow_themes, bigrams)
    write_markdown_report(kpis, monthly, product_risk, theme_pressure, slow_themes, bigrams, segments)
    write_dashboard_html(kpis, monthly, cube, product_risk, theme_pressure, slow_themes, bigrams)
    make_notebook()
    write_readme(kpis, product_risk, theme_pressure, slow_themes, segments)
    print("Project artifacts generated successfully.")


if __name__ == "__main__":
    main()
