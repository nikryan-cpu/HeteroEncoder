#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Сворачивает dockscore.csv (одна строка на конформер, Name = "prepared-N_conf-M")
в одну строку на молекулу (лучший конформер по E_vina) и приклеивает SMILES по
"prepared-N" из ML/outputs/prepared_passed.csv (или другого файла с колонками
"Mol ID"/SMILES - тем же, что использовался при подготовке лигандов для докинга).

Без этого шага compute_properties.py/compute_admet.py не с чем работать:
докинг оперирует конформерами, а дескрипторы/ADMET считаются один раз на
молекулу по SMILES.

    python Screening/aggregate_dockscore.py Docking/results/dockscore_combined_GRID_CIS_GEO.csv
    python Screening/aggregate_dockscore.py Docking/results/dockscore_combined_GRID_CIS_GEO.csv \\
        --smiles-map ML/outputs/prepared_passed.csv --out ML/outputs/dockscore_with_smiles.csv

По умолчанию пишет <входной_файл>_with_smiles.csv рядом с исходным.
"""

import argparse
import math
import os
import sys

import pandas as pd

# Те же константы и формула, что в Docking/chemplus-main/.../vina/dockscore.py
# (pKd = -E * kcal_to_jole / R / T / ln10) - только в обратную сторону.
# pKd и энергия связывания (E, ккал/моль) связаны ФИКСИРОВАННОЙ термодинамической
# формулой (ΔG = -RT·ln(Kd)) независимо от метода: NNScore2/RF-Score4/PLANET/
# OnionNet2 обучены предсказывать pKd напрямую (без промежуточной "сырой"
# энергии в ккал/моль), но раз связь линейна и одна и та же для всех - можно
# просто обратить формулу и получить сопоставимые ккал/моль для каждого метода,
# вместо смеси "E для Vina" + "pKd для остальных четырёх".
_KCAL_TO_JOULE = 4184
_R = 8.31432
_T = 298.5
_PKD_TO_E_CONST = _R * _T * math.log(10) / _KCAL_TO_JOULE

# "pKd_<суффикс>" -> "E_<суффикс>, kcal/mol"
_PKD_COLUMNS = ["pKd_nn2", "pKd_rf4", "pKd_pl", "pKd_pn2", "pKd_on2"]


def _pkd_columns_to_energy(df):
    """pKd_* -> E_*, kcal/mol (см. константы выше). pKd_vina не трогаем
    отдельно - он просто дублирует уже имеющийся 'E_vina, kcal/mol' и
    отбрасывается ниже, без конвертации (незачем гонять число туда-обратно)."""
    for col in _PKD_COLUMNS:
        if col not in df.columns:
            continue
        suffix = col[len("pKd_"):]
        new_col = f"E_{suffix}, kcal/mol"
        df[new_col] = -df[col] * _PKD_TO_E_CONST
        df = df.drop(columns=[col])
    if "pKd_vina" in df.columns:
        df = df.drop(columns=["pKd_vina"])
    return df


def main():
    p = argparse.ArgumentParser(description="Свернуть dockscore.csv в одну строку на молекулу + приклеить SMILES")
    p.add_argument("input", help="dockscore.csv (Name = prepared-N_conf-M)")
    p.add_argument("--smiles-map", default=None,
                   help="CSV с колонками 'Mol ID' (prepared-N) и 'SMILES' "
                        "(по умолчанию ML/outputs/prepared_passed.csv рядом с этим репо)")
    p.add_argument("--out", default=None, help="куда писать (по умолчанию <input>_with_smiles.csv)")
    args = p.parse_args()

    smiles_map_path = args.smiles_map
    if smiles_map_path is None:
        try:
            import config
            repo_root = config.REPO_ROOT
        except (ImportError, AttributeError):
            repo_root = os.getcwd()
        smiles_map_path = os.path.join(repo_root, "ML", "outputs", "prepared_passed.csv")

    print(f"[*] Вход: {args.input}")
    df = pd.read_csv(args.input, low_memory=False)
    print(f"    {len(df)} строк (конформеров)")

    if "Name" not in df.columns:
        sys.exit(f"[-] В {args.input} нет колонки 'Name'")

    # "prepared-1234_conf-2" -> "prepared-1234"; конформер отбрасываем, он был
    # нужен только докингу (несколько 3D-стартов одной и той же молекулы).
    df["Mol ID"] = df["Name"].str.rsplit("_conf-", n=1).str[0]

    dup_before = len(df)
    if "E_vina, kcal/mol" in df.columns:
        df = df.sort_values("E_vina, kcal/mol").drop_duplicates("Mol ID", keep="first")
    else:
        df = df.drop_duplicates("Mol ID", keep="first")
    print(f"    свернули {dup_before} конформеров -> {len(df)} молекул (лучший конформер по E_vina)")

    print(f"[*] SMILES из: {smiles_map_path}")
    if not os.path.exists(smiles_map_path):
        sys.exit(f"[-] Не найден файл с SMILES: {smiles_map_path}\n"
                 f"    Передай явно через --smiles-map")
    smiles_map = pd.read_csv(smiles_map_path, usecols=["Mol ID", "SMILES"])

    merged = df.merge(smiles_map, on="Mol ID", how="left")
    missing = merged["SMILES"].isna().sum()
    if missing:
        print(f"[!] {missing} молекул не нашли в {smiles_map_path} - останутся без SMILES")

    before = [c for c in merged.columns if c.startswith("pKd_")]
    merged = _pkd_columns_to_energy(merged)
    if before:
        print(f"[*] pKd -> E, kcal/mol: {', '.join(before)}")

    out = args.out or os.path.splitext(args.input)[0] + "_with_smiles.csv"
    merged.to_csv(out, index=False)
    print(f"[+] Записано: {out}   ({merged.shape[0]} строк, {merged.shape[1]} колонок)")


if __name__ == "__main__":
    main()
