from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "data/raw/trips2500.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data/processed"

CATEGORIES = {
    "tariff": {"Старт", "Город", "День"},
    "payment_method": {"Карта", "СБП", "Баланс"},
    "status": {"completed", "cancelled"},
}
INPUT_COLUMNS = (
    "trip_id", "started_at", "station", "duration_min", "price",
    "distance_km", "tariff", "payment_method", "status",
)
CRITICAL_COLUMNS = tuple(column for column in INPUT_COLUMNS if column != "payment_method")
NUMERIC_COLUMNS = ("duration_min", "price", "distance_km")
LONG_RIDE_MINUTES = 90


def log_step(
    journal: list[dict],
    before: int,
    after: int,
    *,
    fields: str,
    rule: str,
    reason: str,
    possible_loss: str,
) -> None:
    journal.append({
        "fields": fields,
        "rule": rule,
        "reason": reason,
        "rows_before": before,
        "rows_after": after,
        "rows_removed": before - after,
        "possible_loss": possible_loss,
    })


def drop_exact_duplicates(frame: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    result = frame.drop_duplicates()
    log_step(
        journal, len(frame), len(result), fields="Все исходные поля",
        rule="Оставить первое вхождение каждой полной копии",
        reason="Совпадение всех исходных полей, включая trip_id, описывает ту же запись",
        possible_loss="Теряется кратность загрузки копий, но она видна в журнале",
    )
    return result


def convert_types(frame: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    result = frame.copy()
    result["started_at"] = pd.to_datetime(
        result["started_at"], format="%Y-%m-%d %H:%M", errors="raise",
    )
    result["duration_min"] = pd.to_numeric(result["duration_min"], errors="raise").astype("Int64")
    for column in ("price", "distance_km"):
        result[column] = pd.to_numeric(result[column], errors="raise").astype("Float64")
    for column in ("station", *CATEGORIES):
        result[column] = result[column].astype("category")

    log_step(
        journal, len(frame), len(result),
        fields="started_at, duration_min, price, distance_km, trip_id, station, tariff, payment_method, status",
        rule="Привести дату, числа и категории к явным типам, сохранить trip_id строкой",
        reason="Типы позволяют сравнивать даты и числа без потери ведущих нулей в ключе",
        possible_loss="Текстовое оформление чисел и дат остаётся в исходном CSV",
    )
    return result


def validate_categories_and_key(frame: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    assert not frame.empty, "Снимок пуст"
    missing = frame[list(CRITICAL_COLUMNS)].isna().sum()
    assert not missing.any(), f"Пропуски в обязательных полях: {missing[missing.gt(0)].to_dict()}"

    assert frame["trip_id"].str.fullmatch(r"[0-9]+").all(), "trip_id должен состоять из цифр"
    assert frame["trip_id"].is_unique, "Повтор trip_id с разными исходными полями"
    assert frame["station"].astype("string").str.strip().ne("").all(), "Пустое название станции"

    for column, allowed in CATEGORIES.items():
        values = set(frame[column].dropna())
        assert values <= allowed, f"Неизвестные значения в {column}: {sorted(values - allowed)}"

    log_step(
        journal, len(frame), len(frame),
        fields="trip_id, обязательные поля, tariff, payment_method, status",
        rule="Проверить ключ, пропуски и допустимые категории",
        reason="Конфликты и пропуски, мешающие анализу, требуют разбора. Неизвестный способ оплаты может остаться пустым",
        possible_loss="Строки сохраняются. При нарушении проверка останавливает выгрузку",
    )
    return frame


def validate_measurements(frame: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    for column in NUMERIC_COLUMNS:
        assert frame[column].between(0, float("inf"), inclusive="left").all(), (
            f"{column}: значение должно быть конечным и неотрицательным"
        )

    completed = frame["status"].eq("completed")
    assert frame.loc[completed, "duration_min"].gt(0).all(), (
        "У завершённой поездки должна быть положительная длительность"
    )

    log_step(
        journal, len(frame), len(frame), fields="status, duration_min, price, distance_km",
        rule="Проверить числовые границы и положительную длительность завершённых поездок",
        reason="Нулевые значения возможны у отменённых заказов, а отрицательные величины невозможны",
        possible_loss="Строки сохраняются. Некорректные величины останавливают выгрузку",
    )
    return frame


def add_analysis_fields(frame: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    result = frame.assign(
        start_hour=frame["started_at"].dt.hour,
        is_weekend=frame["started_at"].dt.dayofweek.ge(5),
        is_long_ride=frame["status"].eq("completed") & frame["duration_min"].gt(LONG_RIDE_MINUTES),
    )
    log_step(
        journal, len(frame), len(result), fields="started_at, duration_min, status",
        rule="Добавить час старта, признак выходного и флаг завершённой поездки дольше 90 минут",
        reason="Признаки позволяют сравнить время старта и выделить длинные поездки для проверки",
        possible_loss="Длинные поездки сохраняются вместе с исходной длительностью",
    )
    return result


def clean_dataframe(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing_columns = set(INPUT_COLUMNS).difference(raw.columns)
    if missing_columns:
        raise ValueError(f"В снимке отсутствуют поля: {', '.join(sorted(missing_columns))}")

    journal: list[dict] = []
    clean = (
        raw.pipe(drop_exact_duplicates, journal)
        .pipe(convert_types, journal)
        .pipe(validate_categories_and_key, journal)
        .pipe(validate_measurements, journal)
        .pipe(add_analysis_fields, journal)
    )
    return clean, pd.DataFrame(journal)


def build_quality_report(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    completed = clean["status"].eq("completed")
    cancelled = clean["status"].eq("cancelled")
    return {
        "input_rows": len(raw),
        "output_rows": len(clean),
        "exact_duplicates_removed": len(raw) - len(clean),
        "input_rows_with_repeated_trip_id": int(raw["trip_id"].duplicated(keep=False).sum()),
        "input_missing_by_field": raw.isna().sum().to_dict(),
        "trip_id_unique": bool(clean["trip_id"].is_unique),
        "critical_fields_complete": bool(clean[list(CRITICAL_COLUMNS)].notna().all().all()),
        "first_started_at": clean["started_at"].min().isoformat(),
        "last_started_at": clean["started_at"].max().isoformat(),
        "completed_rows": int(completed.sum()),
        "cancelled_rows": int(cancelled.sum()),
        "cancelled_with_zero_duration": int(clean.loc[cancelled, "duration_min"].eq(0).sum()),
        "cancelled_with_zero_price": int(clean.loc[cancelled, "price"].eq(0).sum()),
        "cancelled_with_zero_distance": int(clean.loc[cancelled, "distance_km"].eq(0).sum()),
        "long_ride_threshold_minutes": LONG_RIDE_MINUTES,
        "long_completed_rides": int(clean["is_long_ride"].sum()),
        "maximum_duration_minutes": int(clean["duration_min"].max()),
        "checks": ["nonempty", "critical_fields", "trip_id", "categories", "measurements"],
    }


def save_results(
    raw: pd.DataFrame,
    clean: pd.DataFrame,
    journal: pd.DataFrame,
    input_path: Path,
    output_dir: Path,
) -> None:
    filenames = ("clean.csv", "cleaning_journal.csv", "quality_report.json")
    if any((output_dir / name).resolve() == input_path.resolve() for name in filenames):
        raise ValueError("Исходный снимок совпадает с одним из путей результатов")

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as directory:
        staging = Path(directory)
        clean.to_csv(staging / filenames[0], index=False, lineterminator="\n")
        journal.to_csv(staging / filenames[1], index=False, lineterminator="\n")
        report = build_quality_report(raw, clean)
        (staging / filenames[2]).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        for name in filenames:
            (staging / name).replace(output_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Очистка снимка синтетического велопроката")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    raw = pd.read_csv(args.input, dtype="string", keep_default_na=False, na_values=[""])
    clean, journal = clean_dataframe(raw)
    save_results(raw, clean, journal, args.input, args.output_dir)
    print(f"Проверки пройдены. Строк: {len(raw)} → {len(clean)}.")
    print(f"Очищенный CSV, журнал и отчёт записаны в {args.output_dir}")


if __name__ == "__main__":
    main()
