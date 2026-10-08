#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Пример полного воркфлоу HPLib на реальной задаче: сравнить кандидатов-
ингибиторов с известными препаратами той же мишени.

Адаптировано из рабочего пайплайна HeteroEncoder (генерация ингибиторов
VEGFR2 + докинг на суперкомпьютере SKIF) - пути и имена сайтов ниже нужно
поменять под свой кластер/мишень, копипастом как есть не заработает.

Шаги:
    1. SMILES референсных препаратов из PubChem + физхим/новизна/ADMET
       (hplib.screening.reference_inhibitors) - без докинга, это шаг 2.
    2. Протонирование + генерация 3D-конформеров (hplib.gen3d/mol_df) -
       готовит SDF для докинга.
    3. Отправка докинга на HPC-кластер через UNICORE (hplib.unicore) -
       асинхронно, дальше нужно опрашивать статус отдельно
       (см. hplib.unicore.get_job_status).
    4. После того как задача на кластере завершится и dockscore.csv скачан -
       свернуть по лучшему конформеру и приклеить к таблицам
       (hplib.screening.aggregate).
    5. Отфильтровать свои сгенерированные молекулы и сравнить с референсными
       препаратами на одном графике (hplib.screening.filters/plotting).
"""

import os
import random

import pandas as pd
from rdkit import Chem

from hplib import gen3d, mol_df
from hplib.unicore import docking as unicore_docking
from hplib.screening import reference_inhibitors as ri
from hplib.screening import aggregate, filters, plotting

# --- своё под конкретный кластер/мишень ---
UCC_PATH = "C:/ucc/bin/ucc.bat"
SITE_NAME = "MY_CLUSTER"
SERVER_EXECUTABLE = "/share/miniconda3/envs/chem/bin/python"
SERVER_WORK_DIR = "~/projects/docking"
SERVER_PYTHONPATH = "/home/USER/projects/docking/hplib_local"
LOCAL_RECEPTOR = "receptor.pdbqt"
LOCAL_PDB_RECEPTOR = "receptor.pdb"
LOCAL_CONFIG = "config.txt"


def step1_reference_metrics():
    ref = ri.build_reference_table()
    return ri.compute_metrics(ref, reference_dataset="my_training_set.csv")


def step2_prepare_ligands(df, out_sdf):
    """df: колонки 'Mol ID' (уникальные) и 'SMILES'."""
    df = df.copy()
    df["Mol"] = df["SMILES"].apply(Chem.MolFromSmiles)

    def try_3d(mol, attempts=3):
        for seed in random.sample(range(1, 2**16), attempts):
            mol3d, _log = gen3d.generate_3d(mol, seed=seed)
            if mol3d is not None:
                return mol3d
        return None

    df["Mol 3D"] = df["Mol"].apply(try_3d)
    mol_df.df_to_sdf(df[df["Mol 3D"].notna()], out_sdf, mol_column="Mol 3D", name_column="Mol ID")
    return out_sdf


def step3_submit_docking(sdf_path, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    return unicore_docking.unicore_dock(
        ucc_path=UCC_PATH, site_name=SITE_NAME,
        server_executable=SERVER_EXECUTABLE, server_work_dir=SERVER_WORK_DIR,
        cpu_count=40, local_work_dir=run_dir,
        local_receptor=LOCAL_RECEPTOR, local_pdb_receptor=LOCAL_PDB_RECEPTOR,
        local_config=LOCAL_CONFIG, local_sdf=sdf_path,
        sync=False, pythonpath=SERVER_PYTHONPATH,
    )


def step4_aggregate(dockscore_csv, smiles_map_csv):
    df = pd.read_csv(dockscore_csv)
    smiles_map = pd.read_csv(smiles_map_csv, usecols=["Mol ID", "SMILES"])
    df["Mol ID"] = df["Name"].str.rsplit("_conf-", n=1).str[0]
    df = df.sort_values("E_vina, kcal/mol").drop_duplicates("Mol ID", keep="first")
    return df.merge(smiles_map, on="Mol ID", how="left")


def step5_filter_and_compare(candidates_df, reference_metrics_df, figures_dir):
    passed, checks = filters.run_filter(candidates_df, max_mw=500, max_herg=0.5, top=100)
    plotting.plot_all(passed, figures_dir, ref_df=reference_metrics_df)
    return passed, checks


if __name__ == "__main__":
    print("Смотри докстринг модуля - это шаблон, не готовый к запуску скрипт: "
          "поменяй UCC_PATH/SITE_NAME/... под свой кластер и мишень.")
