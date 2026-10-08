#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Прогоняет шаги 1-4 (позы -> параметризация лиганда -> сборка комплекса -> MD)
для всех молекул шортлиста разом - чтобы не повторять команды из README
вручную на каждую из ~20 молекул.

    python "MD/run_all.py" \
        --shortlist ML/outputs/filtered/dockscore_full_shortlist.csv \
        --docked-sdf Docking/results/2026-08-28_15-43-12/reference_inhibitors_3D_docked.sdf.gz \
        --jobs 4

--jobs > 1 распараллеливает шаги 2-4 между молекулами (они независимы друг
от друга) - осмысленно для параметризации лиганда и сборки комплекса
(секунды-минуты на молекулу), но для самого MD (run_md.sh) параллелизм
имеет смысл только если реально есть столько же свободных CPU-ядер/GPU
одновременно - иначе процессы будут делить одно и то же железо и просто
мешать друг другу, а не ускорять дело.
"""

import argparse
import concurrent.futures
import glob
import os
import subprocess
import sys

import sys as _sys, os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
from core import runs as _runs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, log_prefix):
    print(f"[*] {log_prefix}: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[!] {log_prefix}: упало (код {result.returncode})")
        return False
    return True


def process_molecule(mol_dir):
    mol_id = os.path.basename(mol_dir)
    ligand_pdb = os.path.join(mol_dir, "ligand.pdb")

    if not os.path.exists(os.path.join(mol_dir, "ligand.mol2")):
        if not run(["bash", os.path.join(HERE, "prepare_ligand.sh"), ligand_pdb, mol_dir], f"{mol_id}: шаг 2"):
            return mol_id, False

    if not os.path.exists(os.path.join(mol_dir, "complex.prmtop")):
        if not run([sys.executable, os.path.join(HERE, "build_complex.py"), "--work-dir", mol_dir], f"{mol_id}: шаг 3"):
            return mol_id, False

    if not run(["bash", os.path.join(HERE, "run_md.sh"), mol_dir], f"{mol_id}: шаг 4"):
        return mol_id, False

    return mol_id, True


def main():
    p = argparse.ArgumentParser(description="Шаги 1-4 для всех молекул шортлиста")
    p.add_argument("--shortlist", required=True)
    p.add_argument("--docked-sdf", required=True)
    p.add_argument("--work-dir", default=None,
                   help="рабочая папка (по умолчанию новый запуск runs/md_run/)")
    p.add_argument("--jobs", type=int, default=1, help="сколько молекул готовить параллельно (шаги 2-4)")
    args = p.parse_args()
    if args.work_dir is None:
        args.work_dir = _runs.new_run(
            "md_run", inputs={"shortlist": args.shortlist,
                              "docked_sdf": args.docked_sdf}).dir

    if not run([sys.executable, os.path.join(HERE, "extract_poses.py"),
                "--shortlist", args.shortlist, "--docked-sdf", args.docked_sdf,
                "--out-dir", args.work_dir], "шаг 1"):
        sys.exit("[-] extract_poses.py упал - дальше идти некуда")

    mol_dirs = sorted(d for d in glob.glob(os.path.join(args.work_dir, "*")) if os.path.isdir(d))
    print(f"\n[*] Молекул для MD: {len(mol_dirs)}")

    results = {}
    if args.jobs > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for mol_id, ok in pool.map(process_molecule, mol_dirs):
                results[mol_id] = ok
    else:
        for mol_dir in mol_dirs:
            mol_id, ok = process_molecule(mol_dir)
            results[mol_id] = ok

    ok_n = sum(results.values())
    print(f"\n[+] Готово: {ok_n} из {len(results)} молекул дошли до продакшн-MD")
    failed = [m for m, ok in results.items() if not ok]
    if failed:
        print(f"[!] Не дошли: {', '.join(failed)} - смотри логи в work/<MolID>/*.log/*.out")


if __name__ == "__main__":
    main()
