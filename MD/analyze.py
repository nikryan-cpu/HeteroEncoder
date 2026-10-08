#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Шаг 5: по всем молекулам в work-root сразу - RMSD лиганда (cpptraj) и
MM-GBSA энергия связывания (MMPBSA.py). Пишет результат в формате, который
уже понимает chemplus.md (Docking/chemplus-main/src/chemplus/md/) - по
одному .dat на молекулу, имя файла = Mol ID, в общей папке на метрику:

    results/rmsd/<MolID>.dat        -> chemplus.md.rmsd.get_rmsd_df()
    results/energy_gb/<MolID>.dat   -> chemplus.md.energy.get_energy_df(energy_type="GB")

    python "MD/analyze.py" --work-root _runs.new_run("md_run").dir \
        --out-dir _runs.new_run("md_analyze").dir

Требует, чтобы run_md.sh (шаг 4) уже отработал - нужны complex.prmtop и
prod.nc в каждой work/<MolID>/.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

import sys as _sys, os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
from core import runs as _runs  # noqa: E402

CPPTRAJ_TEMPLATE = """\
parm complex.prmtop
trajin prod.nc
rms ToFirst :LIG&!@H= first out rmsd_raw.dat
run
"""


def run(cmd, cwd, log_path):
    with open(log_path, "w") as log_f:
        result = subprocess.run(cmd, cwd=cwd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    return result.returncode == 0


def analyze_one(mol_dir, mol_id, out_dir, mmgbsa_in, log=print):
    prmtop = os.path.join(mol_dir, "complex.prmtop")
    traj = os.path.join(mol_dir, "prod.nc")
    if not (os.path.exists(prmtop) and os.path.exists(traj)):
        log(f"[!] {mol_id}: нет complex.prmtop/prod.nc - run_md.sh (шаг 4) ещё не доходил до продакшна, пропускаю")
        return False

    # --- RMSD лиганда относительно первого кадра продакшна ---
    cpptraj_in = os.path.join(mol_dir, "rmsd.cpptraj")
    with open(cpptraj_in, "w") as f:
        f.write(CPPTRAJ_TEMPLATE)
    ok = run(["cpptraj", "-i", os.path.basename(cpptraj_in)], cwd=mol_dir,
             log_path=os.path.join(mol_dir, "cpptraj.log"))
    raw_rmsd = os.path.join(mol_dir, "rmsd_raw.dat")
    if ok and os.path.exists(raw_rmsd):
        rmsd_dir = os.path.join(out_dir, "rmsd")
        os.makedirs(rmsd_dir, exist_ok=True)
        shutil.copy(raw_rmsd, os.path.join(rmsd_dir, f"{mol_id}.dat"))
        log(f"[+] {mol_id}: RMSD посчитан")
    else:
        log(f"[!] {mol_id}: cpptraj не отработал - смотри {mol_dir}/cpptraj.log")

    # --- MM-GBSA: раздельные топологии комплекс/рецептор/лиганд (ante-MMPBSA.py),
    # потом сам MMPBSA.py по траектории ---
    complex_only = os.path.join(mol_dir, "complex_only.prmtop")
    receptor_p = os.path.join(mol_dir, "receptor.prmtop")
    ligand_p = os.path.join(mol_dir, "ligand.prmtop")
    if not os.path.exists(complex_only):
        run(["ante-MMPBSA.py", "-p", "complex.prmtop", "-c", "complex_only.prmtop",
             "-r", "receptor.prmtop", "-l", "ligand.prmtop",
             "-n", ":LIG", "-s", ":WAT,Na+,Cl-"],
            cwd=mol_dir, log_path=os.path.join(mol_dir, "ante_mmpbsa.log"))

    result_dat = os.path.join(mol_dir, "FINAL_RESULTS_MMPBSA.dat")
    ok = os.path.exists(complex_only) and run(
        ["MMPBSA.py", "-O", "-i", mmgbsa_in, "-o", "FINAL_RESULTS_MMPBSA.dat",
         "-cp", "complex_only.prmtop", "-rp", "receptor.prmtop", "-lp", "ligand.prmtop",
         "-y", "prod.nc"],
        cwd=mol_dir, log_path=os.path.join(mol_dir, "mmpbsa.log"))
    if ok and os.path.exists(result_dat):
        energy_dir = os.path.join(out_dir, "energy_gb")
        os.makedirs(energy_dir, exist_ok=True)
        shutil.copy(result_dat, os.path.join(energy_dir, f"{mol_id}.dat"))
        log(f"[+] {mol_id}: MM-GBSA посчитан")
        return True
    log(f"[!] {mol_id}: MMPBSA.py не отработал - смотри {mol_dir}/mmpbsa.log "
        f"(частая причина: система не нейтральна или мало памяти)")
    return False


def main():
    p = argparse.ArgumentParser(description="RMSD + MM-GBSA по всем молекулам, в формате chemplus.md")
    p.add_argument("--work-root", default=None,
                   help="папка с посчитанными траекториями "
                        "(по умолчанию — последний запуск runs/md_run/)")
    p.add_argument("--out-dir", default=None,
                   help="куда писать rmsd/ и energy/ "
                        "(по умолчанию новый запуск runs/md_analyze/)")
    p.add_argument("--mmgbsa-in", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "inputs", "mmgbsa.in"))
    args = p.parse_args()

    # Папки разрешаются ПОСЛЕ разбора аргументов, а не в default=: иначе
    # новый запуск создавался бы даже на --help и при явно заданном пути.
    run = None
    if args.work_root is None:
        src_run = _runs.latest_run("md_run")
        if src_run is None:
            raise SystemExit("Нет ни одного запуска runs/md_run/ — "
                             "укажи --work-root явно")
        args.work_root = src_run.dir
    if args.out_dir is None:
        run = _runs.new_run("md_analyze", inputs={"work_root": args.work_root})
        args.out_dir = run.dir

    mol_dirs = sorted(d for d in glob.glob(os.path.join(args.work_root, "*")) if os.path.isdir(d))
    if not mol_dirs:
        sys.exit(f"[-] Пусто в {args.work_root} - сначала шаги 1-4")

    print(f"[*] Молекул: {len(mol_dirs)}")
    ok_count = 0
    for mol_dir in mol_dirs:
        mol_id = os.path.basename(mol_dir)
        if analyze_one(mol_dir, mol_id, args.out_dir, os.path.abspath(args.mmgbsa_in)):
            ok_count += 1

    print(f"\n[+] Готово: {ok_count} из {len(mol_dirs)} молекул")
    print(f"    RMSD:     {os.path.join(args.out_dir, 'rmsd')}")
    print(f"    MM-GBSA:  {os.path.join(args.out_dir, 'energy_gb')}")
    print("    Дальше - chemplus.md.rmsd.get_rmsd_df() / chemplus.md.energy.get_energy_df() (см. README.md)")


if __name__ == "__main__":
    main()
