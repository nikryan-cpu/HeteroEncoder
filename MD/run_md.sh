#!/usr/bin/env bash
# Шаг 4: минимизация -> нагрев -> уравновешивание -> продакшн для одной
# молекулы. Использует sander (входит в бесплатный AmberTools) - если на
# кластере доступен pmemd/pmemd.cuda, замени SANDER ниже, будет на порядок
# быстрее (это НЕ смена логики, те же .in файлы и та же топология).
#
#   bash run_md.sh MD/work/<MolID>
set -euo pipefail

WORK_DIR="$1"
SANDER=sander   # -> pmemd.cuda, если есть GPU
INPUTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/inputs"

cd "$WORK_DIR"
if [ ! -f complex.prmtop ] || [ ! -f complex.inpcrd ]; then
    echo "[-] Нет complex.prmtop/complex.inpcrd - сначала build_complex.py (шаг 3)" >&2
    exit 1
fi

run_stage() {
    # -ref всегда на стартовые координаты этой стадии - используется, только
    # если в соответствующем .in есть ntr=1 (min1/heat/equil), для остальных
    # (min2/prod, там ntr не задан) sander флаг просто игнорирует - безопасно
    # передавать всегда, не подбирая условие вручную под каждую стадию.
    local name="$1" in_file="$2" ref="$3"
    if [ -f "${name}.rst7" ]; then
        echo "[*] ${name}: уже есть ${name}.rst7, пропускаю (удали файл, если хочешь пересчитать)"
        return
    fi
    echo "[*] ${name}..."
    $SANDER -O -i "$INPUTS/${in_file}" -p complex.prmtop -c "$ref" -ref "$ref" \
        -r "${name}.rst7" -x "${name}.nc" -o "${name}.out" -inf "${name}.info"
}

run_stage "min1"  "min1.in"  "complex.inpcrd"
run_stage "min2"  "min2.in"  "min1.rst7"
run_stage "heat"  "heat.in"  "min2.rst7"
run_stage "equil" "equil.in" "heat.rst7"
run_stage "prod"  "prod.in"  "equil.rst7"

echo "[+] Готово: $WORK_DIR/prod.nc (траектория), prod.rst7 (финальные координаты)"
