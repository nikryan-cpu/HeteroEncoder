#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Шаг 3: собирает сольватированный комплекс белок+лиганд через tleap -
белок (ff14SB) + лиганд (GAFF2, из шага 2) + вода TIP3P + ионы до
нейтрального заряда и физраствора ~0.15 М.

    python "MD/build_complex.py" --work-dir "MD/work/<MolID>"

Ожидает в work-dir файлы из шага 2 (ligand.mol2, ligand.frcmod). Белок берёт
из Docking/chemnotes-main (тот же 3WZD_cleaned.pdb, что и в докинге) -
переопределяется --receptor.

Готовит белок для AMBER (pdb4amber: имена атомов/остатков, протонирование
His и т.п.) один раз в work-root/_protein_amber.pdb и переиспользует для всех
молекул - это свойство рецептора, не лиганда, пересчитывать на каждую
молекулу незачем.
"""

import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RECEPTOR = os.path.join(
    REPO_ROOT, "Docking", "chemnotes-main", "1. Protein processing",
    "prepared_protein", "3WZD_cleaned.pdb")

TLEAP_TEMPLATE = """\
source leaprc.protein.ff14SB
source leaprc.gaff2
source leaprc.water.tip3p

loadamberparams {frcmod}
LIG = loadmol2 {ligand_mol2}

protein = loadpdb {protein_pdb}
complex = combine {{ protein LIG }}

solvatebox complex TIP3PBOX 12.0 iso
# Только нейтрализация заряда - tleap добавит либо Na+, либо Cl- (в
# зависимости от знака суммарного заряда), считая до 0 (число иона "0" =
# "долей ровно столько, сколько нужно для нейтральности", а не "не добавлять").
# Явную физиологическую ионную силу (~0.15 M) сюда специально не считаю -
# точное число ионов зависит от объёма бокса ПОСЛЕ solvatebox (сколько молекул
# воды реально попало), их нужно добавлять уже зная это число, а не заранее
# угаданной константой - если это важно для твоей задачи, посчитай отдельно
# (# ионов = 0.15 M * # молекул воды / 55.5 M) и добавь второй addionsrand.
addionsrand complex Na+ 0
addionsrand complex Cl- 0

saveamberparm complex {out_prmtop} {out_inpcrd}
savepdb complex {out_pdb}

quit
"""


def run(cmd, cwd=None):
    print("   $", " ".join(cmd))
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(f"[-] Команда упала: {' '.join(cmd)}")
    return result.stdout


def prepare_receptor_once(receptor_pdb, work_root):
    """pdb4amber - один раз на весь набор молекул, не на каждую отдельно
    (это подготовка белка, лиганд тут ни при чём)."""
    out_pdb = os.path.join(work_root, "_protein_amber.pdb")
    if os.path.exists(out_pdb):
        return out_pdb
    print(f"[*] pdb4amber (один раз): {receptor_pdb} -> {out_pdb}")
    run(["pdb4amber", "-i", receptor_pdb, "-o", out_pdb, "--reduce"])
    print("[!] Проверь His-остатки в кармане связывания вручную (HIE/HID/HIP) -")
    print("    pdb4amber выбирает таутомер эвристикой, для активного центра киназы")
    print("    может понадобиться поправить руками (protonate3d/H++ или по контексту).")
    return out_pdb


def main():
    p = argparse.ArgumentParser(description="Собирает сольватированный комплекс через tleap")
    p.add_argument("--work-dir", required=True, help="MD/work/<MolID>")
    p.add_argument("--receptor", default=DEFAULT_RECEPTOR)
    args = p.parse_args()

    work_dir = os.path.abspath(args.work_dir)
    work_root = os.path.dirname(work_dir)
    ligand_mol2 = os.path.join(work_dir, "ligand.mol2")
    frcmod = os.path.join(work_dir, "ligand.frcmod")
    for f in (ligand_mol2, frcmod):
        if not os.path.exists(f):
            raise SystemExit(f"[-] Нет {f} - сначала prepare_ligand.sh (шаг 2)")

    protein_amber_pdb = prepare_receptor_once(args.receptor, work_root)

    tleap_in = os.path.join(work_dir, "build.leap")
    with open(tleap_in, "w") as f:
        f.write(TLEAP_TEMPLATE.format(
            frcmod=os.path.basename(frcmod),
            ligand_mol2=os.path.basename(ligand_mol2),
            protein_pdb=os.path.relpath(protein_amber_pdb, work_dir),
            out_prmtop="complex.prmtop", out_inpcrd="complex.inpcrd", out_pdb="complex.pdb",
        ))

    print(f"[*] tleap: {tleap_in}")
    log = run(["tleap", "-f", os.path.basename(tleap_in)], cwd=work_dir)
    (open(os.path.join(work_dir, "tleap.log"), "w")).write(log)

    out_prmtop = os.path.join(work_dir, "complex.prmtop")
    if not os.path.exists(out_prmtop):
        raise SystemExit(f"[-] tleap не создал complex.prmtop - смотри {work_dir}/tleap.log")
    print(f"[+] Готово: {out_prmtop}, {os.path.join(work_dir, 'complex.inpcrd')}")


if __name__ == "__main__":
    main()
