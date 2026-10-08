#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Шаг 1: из уже посчитанного докинга берёт 3D-позу лучшего конформера для
каждой молекулы шортлиста - без этого пришлось бы докинг гонять заново.

Шортлист (после Screening/filter_candidates.py) хранит колонку "Name" -
конкретный конформер с лучшим E_vina (например "Lenvatinib_conf-2", см.
Screening/aggregate_dockscore.py) - именно её и ищем в *_docked.sdf.gz.
Координаты там уже в системе координат рецептора (так и работает Vina),
поэтому лиганд можно сразу класть рядом с рецептором без выравнивания.

    python "MD/extract_poses.py" \
        --shortlist ML/outputs/filtered/dockscore_full_shortlist.csv \
        --docked-sdf Docking/results/2026-08-28_15-43-12/reference_inhibitors_3D_docked.sdf.gz \
        --out-dir _runs.new_run("md_run").dir

Пишет work/<Mol ID>/ligand.pdb на каждую молекулу шортлиста, найденную в SDF.
"""

import argparse
import gzip
import os

import pandas as pd
from rdkit import Chem

import sys as _sys, os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
from core import runs as _runs  # noqa: E402


def load_docked_poses(sdf_gz_path):
    """Name (конформер) -> RDKit Mol с 3D-координатами из докинга."""
    opener = gzip.open if sdf_gz_path.endswith(".gz") else open
    with opener(sdf_gz_path, "rb") as f:
        suppl = Chem.ForwardSDMolSupplier(f, removeHs=False)
        poses = {}
        for mol in suppl:
            if mol is None:
                continue
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else None
            if name:
                poses[name] = mol
    return poses


def main():
    p = argparse.ArgumentParser(description="Достаёт 3D-позы шортлиста из результатов докинга")
    p.add_argument("--shortlist", required=True, help="CSV после filter_candidates.py (нужна колонка 'Name')")
    p.add_argument("--docked-sdf", required=True, help="*_docked.sdf.gz из папки запуска докинга")
    p.add_argument("--out-dir", default=None,
                   help="куда класть позы по молекулам "
                        "(по умолчанию новый запуск runs/md_run/)")
    p.add_argument("--id-column", default="Mol ID", help="колонка с именем папки на молекулу")
    args = p.parse_args()

    # См. комментарий в analyze.py: папка создаётся после разбора аргументов.
    if args.out_dir is None:
        args.out_dir = _runs.new_run(
            "md_run", inputs={"shortlist": args.shortlist,
                              "docked_sdf": args.docked_sdf}).dir

    shortlist = pd.read_csv(args.shortlist)
    if "Name" not in shortlist.columns:
        raise SystemExit("[-] В шортлисте нет колонки 'Name' (конкретный конформер) - "
                         "нужен результат Screening/aggregate_dockscore.py, не сырые дескрипторы")

    print(f"[*] Читаю позы из {args.docked_sdf}...")
    poses = load_docked_poses(args.docked_sdf)
    print(f"[+] Поз в файле: {len(poses)}")

    found, missing = 0, []
    for _, row in shortlist.iterrows():
        conf_name = row["Name"]
        mol_id = row[args.id_column] if args.id_column in row else conf_name.rsplit("_conf-", 1)[0]
        mol = poses.get(conf_name)
        if mol is None:
            missing.append(conf_name)
            continue
        out_dir = os.path.join(args.out_dir, str(mol_id))
        os.makedirs(out_dir, exist_ok=True)
        Chem.MolToPDBFile(mol, os.path.join(out_dir, "ligand.pdb"))
        # antechamber (шаг 2) требует суммарный заряд явно (-nc) - PDB его не
        # хранит надёжно, поэтому считаем из RDKit-молекулы прямо здесь и
        # кладём рядом файлом, а не гадаем по PDB на следующем шаге.
        with open(os.path.join(out_dir, "net_charge.txt"), "w") as f:
            f.write(str(Chem.GetFormalCharge(mol)))
        found += 1

    print(f"[+] Извлечено: {found} из {len(shortlist)}")
    if missing:
        print(f"[!] Не найдены в SDF: {', '.join(missing)}")


if __name__ == "__main__":
    main()
