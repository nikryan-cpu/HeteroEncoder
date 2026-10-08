#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Готовит SDF с протонированными 3D-конформерами для референсных ингибиторов
VEGFR2 (Screening/reference_inhibitors.py) - тот же процесс, что в
chemnotes-main/2. Compounds processing/2-3 (протонация OpenBabel при pH 7.4 +
генерация 3D через chemplus.gen3d, несколько конформеров на молекулу), только
как самостоятельный скрипт вместо notebook и на 23 молекулы вместо 88k.

    python Docking/prepare_reference_ligands.py

Пишет:
  - runs/prepare_compounds/<дата>_reference/reference_inhibitors_3D.sdf     - лиганды для докинга (вход MyDocking.py)
  - runs/prepare_compounds/<дата>_reference/reference_inhibitors_map.csv    - "Mol ID"/"SMILES" (вход aggregate_dockscore.py --smiles-map)

"Mol ID" тут - название препарата (Lenvatinib, Sorafenib, ...), а не
"prepared-N", как в основном пайплайне - так строки dockscore.csv сразу
читаются глазами.
"""

import os
import random
import sys

import pandas as pd
from openbabel import pybel
from rdkit import Chem, RDLogger

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(SCRIPT_DIR, "chemplus-main", "src"))
from chemplus import gen3d, mol_df  # noqa: E402

RDLogger.DisableLog("rdApp.*")

CATEGORIES = ["fda_ema", "china_nmpa", "failed"]
CONFORMERS_NUM = 3

sys.path.insert(0, REPO_ROOT)
from core import runs as _runs  # noqa: E402

# Папка запуска создаётся в start_run(), а НЕ на уровне модуля: иначе простой
# импорт файла (например из gui/runner.py, чтобы позвать одну функцию) плодил
# бы пустые папки запусков.
_RUN = None
OUT_SDF = None
OUT_MAP = None


def start_run(conformers_num=CONFORMERS_NUM):
    """Заводит запуск и пути результатов. Зовётся из main() и из GUI."""
    global _RUN, OUT_SDF, OUT_MAP
    _RUN = _runs.new_run("prepare_compounds", label="reference",
                         params={"conformers_num": conformers_num})
    OUT_SDF = _RUN.path("reference_inhibitors_3D.sdf")
    OUT_MAP = _RUN.path("reference_inhibitors_map.csv")
    return _RUN


def load_reference_table():
    """Таблицы известных ингибиторов берутся из последнего запуска стадии
    reference_inhibitors, а не из фиксированного ML/outputs/."""
    ref_run = _runs.latest_run("reference_inhibitors")
    if ref_run is None:
        raise SystemExit("Нет ни одного запуска reference_inhibitors — "
                         "сначала прогони Screening/reference_inhibitors.py")
    dfs = []
    for cat in CATEGORIES:
        path = ref_run.output(cat) or os.path.join(ref_run.dir, cat, f"{cat}.csv")
        sub = pd.read_csv(path)[["Name", "SMILES"]].rename(columns={"Name": "Mol ID"})
        dfs.append(sub)
    df = pd.concat(dfs, ignore_index=True)
    if df["Mol ID"].duplicated().any():
        raise ValueError("Дублирующиеся названия в референсных таблицах")
    return df


def protonate(df, tmp_dir):
    """Протонация OpenBabel при pH 7.4 - тот же вызов, что в
    '2. Obabel protonation.ipynb'."""
    smi_path = os.path.join(tmp_dir, "reference_inhibitors.smi")
    smi_protonated_path = os.path.join(tmp_dir, "reference_inhibitors_protonated.smi")
    df[["SMILES", "Mol ID"]].to_csv(smi_path, sep="\t", header=False, index=False)

    output = pybel.Outputfile("smi", smi_protonated_path, overwrite=True)
    for mol in pybel.readfile("smi", smi_path):
        mol.OBMol.AddHydrogens(False, True, 7.4)
        output.write(mol)
    output.close()

    return pd.read_csv(smi_protonated_path, sep="\t", names=["SMILES", "Mol ID"])


def try_to_gen_3d(mol, attempts=3):
    """Копия try_to_gen_3d из '3. Generate 3D.ipynb' - несколько случайных
    seed'ов, первый успешный embedding побеждает."""
    if mol is None:
        return (None, "Invalid molecule (None)")
    seed_list = random.sample(range(1, 2**16), attempts)
    log = ""
    for idx, seed in enumerate(seed_list):
        try:
            result = gen3d.generate_3d(mol, seed=seed)
            if result[0] is not None:
                return result
            log += f"Attempt {idx+1} failed:\n{result[1]}\n"
        except Exception as e:
            log += f"Attempt {idx+1} exception: {e}\n"
    return (None, log.strip())


def main(conformers_num=CONFORMERS_NUM):
    if _RUN is None:
        start_run(conformers_num)
    print("[*] Читаю референсные таблицы...")
    ref = load_reference_table()
    print(f"[+] {len(ref)} молекул")

    print("[*] Протонация (OpenBabel, pH 7.4)...")
    protonated = protonate(ref, os.path.dirname(OUT_SDF))
    protonated.to_csv(OUT_MAP, index=False)
    _RUN.add_output("smiles_map", OUT_MAP, type="csv_molecules")
    print(f"[+] {OUT_MAP}")

    print(f"[*] Генерация 3D ({CONFORMERS_NUM} конформера на молекулу)...")
    df = protonated.copy()
    df["Mol"] = df["SMILES"].apply(Chem.MolFromSmiles)
    df["Conformer"] = [list(map(str, range(1, CONFORMERS_NUM + 1)))] * df.shape[0]
    df = df.explode("Conformer", ignore_index=True)
    df["Mol ID"] = df["Mol ID"] + "_conf-" + df["Conformer"]
    df = df.drop(columns="Conformer")

    results = [try_to_gen_3d(m) for m in df["Mol"]]
    df["Mol 3D"], df["gen3D log"] = tuple(zip(*results))
    ok = df["Mol 3D"].notna().sum()
    print(f"[+] Успешно сгенерировано: {ok} / {len(df)}")
    if ok < len(df):
        bad = sorted(set(df[df["Mol 3D"].isna()]["Mol ID"].str.rsplit("_conf-", n=1).str[0]))
        print(f"[!] Не удалось сгенерировать 3D ни для одного конформера: {', '.join(bad)}")

    mol_df.df_to_sdf(df[df["Mol 3D"].notna()], OUT_SDF, mol_column="Mol 3D", name_column="Mol ID")
    _RUN.add_output("sdf", OUT_SDF, type="sdf_ligands")
    _RUN.finish("done")
    print(f"[+] {OUT_SDF}")


if __name__ == "__main__":
    # Разбор аргументов нужен ради безопасности, а не ради опций: без него
    # `python prepare_reference_ligands.py --help` не печатал справку, а
    # начинал настоящую работу — заводил папку запуска и лез в сеть за SMILES.
    import argparse
    _p = argparse.ArgumentParser(
        description="3D-конформеры известных ингибиторов VEGFR2 для докинга. "
                    "Берёт таблицы из последнего запуска стадии reference_inhibitors.")
    _p.add_argument("--conformers", type=int, default=CONFORMERS_NUM,
                    help="конформеров на молекулу (по умолчанию %(default)s)")
    _a = _p.parse_args()
    main(_a.conformers)
