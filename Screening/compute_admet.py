#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Предсказывает ADMET-эндпоинты (токсичность, метаболизм, всасывание) через admet-ai.

RDKit сам по себе токсичность НЕ предсказывает — он только ищет проблемные
подструктуры по спискам (это делает compute_properties.py). Настоящие эндпоинты
вроде hERG, Ames и DILI считаются ML-моделями, обученными на данных TDC.

Установка (около 1 ГБ моделей, ставится один раз, работает офлайн):

    pip install admet-ai

Запуск:

    python Screening/compute_admet.py runs/generate/<дата>/novel_molecules.csv
    python Screening/compute_admet.py runs/properties/<дата>/gen_props.csv --out runs/admet/<дата>/gen_admet.csv

Считает те же эндпоинты, что лежат в figures/ADMET (hERG, Ames, DILI, CYP3A4,
Caco-2, BBB, HIA), плюс ещё около сорока.
"""

import argparse
import os

import sys

_REPO_ROOT_FOR_CORE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT_FOR_CORE not in sys.path:
    sys.path.insert(0, _REPO_ROOT_FOR_CORE)

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Эндпоинты, по которым у проекта уже есть графики распределений.
KEY_ENDPOINTS = [
    "hERG", "AMES", "DILI", "CYP3A4_Veith", "CYP2D6_Veith",
    "Caco2_Wang", "BBB_Martins", "HIA_Hou", "Bioavailability_Ma",
    "Solubility_AqSolDB", "Clearance_Hepatocyte_AZ", "LD50_Zhu",
]


# Результаты пишутся в свою папку запуска runs/<стадия>/<дата_время>/.
# Раньше по умолчанию файл клался РЯДОМ СО ВХОДОМ (<input>_props.csv), из-за
# чего результаты скрининга оседали внутри папки запуска докинга — и терялись
# при её очистке. Явный --out по-прежнему уважается.
def _run_out(stage, input_path, suffix, params=None, inputs=None):
    from core import runs as core_runs
    run = core_runs.new_run(stage, params=params, inputs=inputs or {"input": input_path})
    base = os.path.splitext(os.path.basename(input_path))[0]
    return run, run.path(base + suffix)


def load_model():
    try:
        from admet_ai import ADMETModel
    except ImportError:
        sys.exit(
            "[-] Пакет admet-ai не установлен.\n"
            "    pip install admet-ai\n"
            "    (~1 ГБ моделей, скачиваются один раз, дальше работает офлайн)"
        )
    print("[*] Загрузка моделей ADMET-AI...")
    return ADMETModel()


def main():
    p = argparse.ArgumentParser(description="ADMET-предсказания для сгенерированных молекул")
    p.add_argument("input", help="CSV со SMILES")
    p.add_argument("--smiles-col", default=None, help="колонка со SMILES (по умолчанию ищется сама)")
    p.add_argument("--out", default=None, help="куда писать (по умолчанию <input>_admet.csv)")
    p.add_argument("--batch", type=int, default=2000, help="размер батча")
    p.add_argument("--key-only", action="store_true",
                   help="оставить только ключевые эндпоинты вместо всех сорока")
    args = p.parse_args()

    df = pd.read_csv(args.input)
    col = args.smiles_col
    if col is None:
        cand = [c for c in df.columns if c.strip().lower() in ("smiles", "canonical_smiles")]
        if not cand:
            sys.exit(f"[-] Не нашёл колонку со SMILES. Есть: {list(df.columns)}")
        col = cand[0]

    smiles = df[col].astype(str).tolist()
    print(f"[*] Вход: {args.input}  ({len(smiles)} молекул, колонка '{col}')")

    model = load_model()

    chunks = []
    for i in range(0, len(smiles), args.batch):
        batch = smiles[i:i + args.batch]
        print(f"    батч {i // args.batch + 1}/{(len(smiles) - 1) // args.batch + 1}  ({len(batch)} мол)")
        chunks.append(model.predict(smiles=batch))
    preds = pd.concat(chunks, ignore_index=True) if len(chunks) > 1 else chunks[0]

    # admet-ai кладёт SMILES в индекс — возвращаем колонкой
    if preds.index.name or preds.index.dtype == object:
        preds = preds.reset_index().rename(columns={"index": "SMILES"})
    if "SMILES" not in preds.columns:
        preds.insert(0, "SMILES", smiles[:len(preds)])

    if args.key_only:
        keep = ["SMILES"] + [c for c in preds.columns if c in KEY_ENDPOINTS]
        missing = [e for e in KEY_ENDPOINTS if e not in preds.columns]
        if missing:
            print(f"[!] Нет в выдаче модели: {', '.join(missing)}")
        preds = preds[keep]

    # Сохраняем остальные исходные колонки (Mol ID, дескрипторы, dockscore и
    # т.п.) - иначе после этого скрипта из файла остаётся только SMILES +
    # ADMET-эндпоинты, и результат надо руками склеивать с исходником отдельным
    # шагом. Склеиваем по ПОЗИЦИИ, а не по SMILES: model.predict() сохраняет
    # порядок строк батчами, а мёрдж по SMILES ломается на дублирующихся
    # SMILES (две разные молекулы иногда схлопываются в одну и ту же строку) -
    # получается декартово произведение вместо честного 1:1.
    extra_cols = [c for c in df.columns if c != col]
    if extra_cols:
        if len(preds) != len(df):
            print(f"[!] Строк на выходе ({len(preds)}) не столько же, сколько на входе ({len(df)}) - "
                  f"похоже, ADMET-AI отбросил часть молекул. Остальные колонки НЕ приклеены, "
                  f"чтобы не сдвинуть их относительно неверных строк.")
        else:
            preds = pd.concat([preds.reset_index(drop=True), df[extra_cols].reset_index(drop=True)], axis=1)

    run = None
    if args.out:
        out = args.out
    else:
        run, out = _run_out("admet", args.input, "_admet.csv")
    preds.to_csv(out, index=False)
    print(f"[+] Записано: {out}   ({preds.shape[0]} строк, {preds.shape[1]} колонок)")
    if run is not None:
        run.add_output("admet", out, type="csv_admet", rows=int(preds.shape[0]))
        run.finish("done")

    print("\n--- ключевые эндпоинты, медианы ---")
    for e in KEY_ENDPOINTS:
        if e in preds.columns:
            print(f"  {e:<26} {preds[e].median():.3f}")
    print("\n  Классификационные эндпоинты (hERG, AMES, DILI, CYP) — вероятность 0..1,")
    print("  выше = хуже. Регрессионные (Caco2, LD50, Solubility) — в своих единицах.")


if __name__ == "__main__":
    main()
