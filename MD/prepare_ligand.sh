#!/usr/bin/env bash
# Шаг 2: параметризация лиганда для AMBER (GAFF2 + заряды AM1-BCC).
#
#   bash prepare_ligand.sh MD/work/<MolID>/ligand.pdb MD/work/<MolID>
#
# net_charge.txt пишет extract_poses.py (шаг 1) - antechamber должен знать
# суммарный заряд явно, PDB его не хранит надёжно.
set -euo pipefail

LIGAND_PDB="$1"
WORK_DIR="$2"
NET_CHARGE_FILE="$WORK_DIR/net_charge.txt"

if [ ! -f "$NET_CHARGE_FILE" ]; then
    echo "[-] Нет $NET_CHARGE_FILE - запусти сначала extract_poses.py (шаг 1)" >&2
    exit 1
fi
NET_CHARGE=$(cat "$NET_CHARGE_FILE")

cd "$WORK_DIR"

echo "[*] antechamber: заряды AM1-BCC, атомные типы GAFF2 (заряд молекулы: $NET_CHARGE)..."
antechamber -i ligand.pdb -fi pdb -o ligand.mol2 -fo mol2 \
    -c bcc -s 2 -at gaff2 -rn LIG -nc "$NET_CHARGE"

echo "[*] parmchk2: недостающие параметры связей/углов/торсионов..."
parmchk2 -i ligand.mol2 -f mol2 -o ligand.frcmod -s gaff2

echo "[+] Готово: ligand.mol2, ligand.frcmod в $WORK_DIR"
echo "    Проверь ligand.frcmod на строки с 'ATTN, need revision' - если есть,"
echo "    parmchk2 не нашёл готовый параметр и подобрал приближённый; для"
echo "    необычных фрагментов (гетероциклы, редкие группы) стоит свериться руками."
