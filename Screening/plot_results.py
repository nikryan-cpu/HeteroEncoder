#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Графики распределений для итоговой таблицы (SMILES + RDKit-дескрипторы +
docking-скоры + ADMET), собранной Screening/aggregate_dockscore.py +
compute_properties.py + compute_admet.py.

    python Screening/plot_results.py runs/properties/<дата>/dockscore_full.csv

По умолчанию заводит свой запуск и сохраняет PNG в
runs/plots/<дата>/figures/ — каждый прогон в свою папку, чтобы графики не
затирали друг друга. Явный --out-dir по-прежнему уважается.
"""

import argparse
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Корень репозитория — ради `from core import runs` (папка запуска и
# эталонные ингибиторы). Без него скрипт падал на ModuleNotFoundError,
# когда его запускали напрямую, а не импортом из filter_candidates.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reference_categories import REFERENCE_DRUGS, CATEGORY_LABELS, CATEGORY_COLORS  # noqa: E402

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# (колонка, подпись, направление) - только те, что реально есть в файле,
# пропускаются молча. Направление - короткая честная подсказка "куда лучше":
# для монотонных метрик - "ниже лучше"/"выше лучше", для метрик с оптимумом
# посередине (LogP, TPSA, клиренс) - явно так и написано, а не притянутая
# стрелка в одну сторону.
NUMERIC_COLS = [
    ("MW", "Молекулярная масса", "ниже лучше (Lipinski: ≤500)"),
    ("LogP", "LogP", "оптимум ~1-3, не монотонно"),
    ("TPSA", "TPSA", "оптимум ≤140 (Veber), не монотонно"),
    ("QED", "QED", "выше лучше (1 = максимально лекарствоподобно)"),
    ("SA_Score", "Synthetic Accessibility", "ниже лучше (1=просто синтезировать, 10=сложно)"),
    ("Alerts_total", "Число структурных алертов", "ниже лучше (0 = нет проблемных подструктур)"),
    ("E_vina, kcal/mol", "Энергия связывания, ккал/моль (Vina)", "ниже (отрицательнее) лучше — прочнее связывание"),
    ("E_nn2, kcal/mol", "Энергия связывания, ккал/моль (NNScore2)", "ниже (отрицательнее) лучше — прочнее связывание"),
    ("E_rf4, kcal/mol", "Энергия связывания, ккал/моль (RF-Score4)", "ниже (отрицательнее) лучше — прочнее связывание"),
    ("E_pl, kcal/mol", "Энергия связывания, ккал/моль (PLANET)", "ниже (отрицательнее) лучше — прочнее связывание"),
    ("E_pn2, kcal/mol", "Энергия связывания, ккал/моль (PIGNet2)", "ниже (отрицательнее) лучше — прочнее связывание"),
    ("E_on2, kcal/mol", "Энергия связывания, ккал/моль (OnionNet2)", "ниже (отрицательнее) лучше — прочнее связывание"),
    ("hERG", "hERG (вероятность блокады)", "ниже лучше — меньше риск кардиотоксичности"),
    ("AMES", "AMES мутагенность (вероятность)", "ниже лучше — меньше риск мутагенности"),
    ("DILI", "DILI гепатотоксичность (вероятность)", "ниже лучше — меньше риск токсичности для печени"),
    ("CYP3A4_Veith", "CYP3A4 ингибирование (вероятность)", "ниже лучше — меньше риск лекарственных взаимодействий"),
    ("CYP2D6_Veith", "CYP2D6 ингибирование (вероятность)", "ниже лучше — меньше риск лекарственных взаимодействий"),
    ("BBB_Martins", "Проникновение через ГЭБ (вероятность)", "зависит от цели: ниже лучше, если ЦНС не мишень (как здесь, VEGFR2)"),
    ("HIA_Hou", "Всасывание в кишечнике (вероятность)", "выше лучше — для пероральных форм"),
    ("Bioavailability_Ma", "Биодоступность (вероятность)", "выше лучше"),
    ("Caco2_Wang", "Caco-2 проницаемость", "выше лучше — лучше всасывание"),
    ("Solubility_AqSolDB", "Растворимость (log)", "выше лучше — лучше растворимость"),
    ("Clearance_Hepatocyte_AZ", "Клиренс (гепатоциты)", "оптимум посередине: слишком высокий — короткое действие, слишком низкий — риск накопления"),
    ("LD50_Zhu", "LD50 (log)", "выше лучше — безопаснее (больше дозы нужно для летального исхода)"),
    ("MaxTanimoto_vs_TrainSet", "Макс. Танимото к обучающей выборке", "ниже лучше — новизна относительно обучающих данных"),
]

# Колонки, для которых графики рисуются с ОДНОЙ, общей шкалой по X (см.
# plot_numeric()'s xlim) - чтобы распределения энергий связывания разных
# методов можно было сравнивать визуально напрямую, а не гадать по разным
# масштабам осей. Остальные колонки (MW, LogP, ADMET и т.п.) остаются каждая
# со своим собственным диапазоном.
SHARED_XLIM_PREFIX = "E_"

BOOL_COLS = [
    ("Lipinski_viol", "Нарушений правила Липински", "ниже лучше (0 = без нарушений)"),
    ("Veber_pass", "Проходит Veber", "True лучше"),
    ("Egan_pass", "Проходит Egan", "True лучше"),
    ("Ghose_pass", "Проходит Ghose", "True лучше"),
    ("LeadLike_pass", "Lead-like", "True лучше"),
    # Из Screening/check_known_compounds.py - есть только если эта проверка
    # запускалась и результат смёрджен в основную таблицу по InChIKey.
    ("PubChem_Known", "Есть в PubChem", "False лучше — новее/менее известна"),
    ("SureChEMBL_Known", "Есть в SureChEMBL (патенты)", "False лучше — не найдена в патентной литературе"),
    ("ChEMBL_Known", "Есть в ChEMBL", "False лучше — новее/менее известна"),
    ("DrugBank_Known", "Есть в DrugBank (лекарства)", "False лучше — не совпадает с известным лекарством"),
    ("ChEBI_Known", "Есть в ChEBI", "False лучше — новее/менее известна"),
]


def load_reference_table(repo_root=None, log=print):
    """
    Читает уже посчитанные таблицы известных ингибиторов VEGFR2
    (Screening/reference_inhibitors.py) - НЕ пересчитывает их заново (это
    PubChem + RDKit + admet-ai, десятки секунд), просто подклеивает колонку
    Category и отдаёт для оверлея на графиках. None, если таблиц ещё нет.

    Берётся последний запуск стадии reference_inhibitors. Раньше путь был
    зашит как runs/reference_inhibitors/<дата>/<категория>/<категория>.csv;
    аргумент repo_root оставлен ради совместимости вызовов и игнорируется.
    """
    from core import runs as core_runs

    ref_run = core_runs.latest_run("reference_inhibitors")
    if ref_run is None:
        return None
    dfs = []
    for category in REFERENCE_DRUGS:
        path = ref_run.output(category) or os.path.join(
            ref_run.dir, category, f"{category}.csv")
        if not os.path.exists(path):
            continue
        sub = pd.read_csv(path)
        sub["Category"] = category
        dfs.append(sub)
    if not dfs:
        log("[!] Нет ни одного запуска reference_inhibitors - оверлей известных ингибиторов "
            "пропущен (сначала прогони Screening/reference_inhibitors.py)")
        return None
    return pd.concat(dfs, ignore_index=True)


def _overlay_reference(ax, ref_df, col):
    """Вертикальные линии по каждому известному ингибитору поверх графика
    распределения, цвет = категория (см. Screening/reference_categories.py).
    Для колонок с малым числом целых значений (Alerts_total и т.п.) - лёгкое
    горизонтальное смещение по категориям, иначе совпадающие значения полностью
    накладываются друг на друга и видна только последняя нарисованная категория."""
    if ref_df is None or col not in ref_df.columns:
        return []
    sub = ref_df.dropna(subset=[col])
    if sub.empty:
        return []

    categories_present = [c for c in REFERENCE_DRUGS if not sub[sub["Category"] == c].empty]
    vals = sub[col]
    discrete = vals.nunique() <= 15 and (vals == vals.round()).all()
    if discrete and len(categories_present) > 1:
        span = vals.max() - vals.min() or 1
        step = span * 0.01
        jitter = {c: (i - (len(categories_present) - 1) / 2) * step for i, c in enumerate(categories_present)}
    else:
        jitter = {c: 0 for c in categories_present}

    for category in categories_present:
        for value in sub.loc[sub["Category"] == category, col]:
            ax.axvline(value + jitter[category], color=CATEGORY_COLORS[category], linewidth=1.3, alpha=0.8)

    return [Line2D([0], [0], color=CATEGORY_COLORS[c], lw=2, label=CATEGORY_LABELS[c]) for c in categories_present]


def plot_numeric(df, col, label, direction, out_dir, xlim=None, ref_df=None):
    data = df[col].dropna()
    if data.empty:
        print(f"[!] {col}: все значения пустые, пропускаю")
        return
    fig, ax = plt.subplots()
    sns.histplot(data, kde=True, ax=ax)
    median = data.median()
    ax.axvline(median, color="red", linestyle="--", label=f"медиана = {median:.3g}")
    ref_handles = _overlay_reference(ax, ref_df, col)
    ax.set_title(f"{label} (n={len(data)})")
    ax.set_xlabel(label)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + ref_handles, labels=labels + [h.get_label() for h in ref_handles], loc="best")
    if xlim is not None:
        ax.set_xlim(*xlim)
    # Пояснение "куда лучше" - отдельной строкой под графиком, не в легенде,
    # чтобы не путать с медианой и не зависеть от того, влезает подпись в
    # легенду или нет.
    fig.text(0.5, 0.01, direction, ha="center", va="bottom", fontsize=9, style="italic", color="dimgray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    safe_name = col.replace("/", "_").replace(",", "").replace(" ", "_")
    path = os.path.join(out_dir, f"dist_{safe_name}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[+] {path}")


def plot_bool_or_count(df, col, label, direction, out_dir):
    if col not in df.columns:
        return
    fig, ax = plt.subplots()
    counts = df[col].value_counts().sort_index()
    counts.plot(kind="bar", ax=ax)
    ax.set_title(f"{label} (n={df[col].notna().sum()})")
    ax.set_ylabel("Число молекул")
    fig.text(0.5, 0.01, direction, ha="center", va="bottom", fontsize=9, style="italic", color="dimgray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = os.path.join(out_dir, f"count_{col}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[+] {path}")


def plot_all(df, out_dir, log=print, ref_df="auto"):
    """
    Рисует весь набор графиков (NUMERIC_COLS + BOOL_COLS) для df в out_dir.
    Вынесено из main(), чтобы другие скрипты (filter_candidates.py,
    filter_candidates.py --like-reference) могли перерисовать графики сразу для
    отфильтрованного df, не перечитывая его заново с диска через CLI.

    ref_df - таблица известных ингибиторов для оверлея (см. load_reference_table).
    "auto" (по умолчанию) - подгрузить сама из runs/reference_inhibitors/<дата>/;
    None - явно без оверлея; готовый DataFrame - использовать как есть (например
    если вызывающий уже загрузил его сам и не хочет читать с диска второй раз).
    """
    os.makedirs(out_dir, exist_ok=True)

    if isinstance(ref_df, str) and ref_df == "auto":
        ref_df = load_reference_table(log=log)

    shared_cols = [c for c, _, _ in NUMERIC_COLS if c.startswith(SHARED_XLIM_PREFIX) and c in df.columns]
    shared_xlim = None
    if shared_cols:
        all_vals = pd.concat([df[c].dropna() for c in shared_cols])
        if not all_vals.empty:
            shared_xlim = (all_vals.min(), all_vals.max())
            log(f"[*] Общая шкала X для {shared_cols}: {shared_xlim}")

    for col, label, direction in NUMERIC_COLS:
        if col in df.columns:
            xlim = shared_xlim if col in shared_cols else None
            plot_numeric(df, col, label, direction, out_dir, xlim=xlim, ref_df=ref_df)

    for col, label, direction in BOOL_COLS:
        if col in df.columns:
            plot_bool_or_count(df, col, label, direction, out_dir)

    log(f"\n[+] Готово: графики в {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Графики распределений для итоговой таблицы кандидатов")
    p.add_argument("input", help="CSV (например runs/properties/<дата>/dockscore_full.csv)")
    p.add_argument("--out-dir", default=None,
                   help="куда писать PNG (по умолчанию — своя папка runs/plots/<дата>/figures/)")
    p.add_argument("--no-reference", action="store_true",
                   help="не накладывать известные ингибиторы поверх графиков")
    args = p.parse_args()

    run = None
    if args.out_dir:
        out_dir = args.out_dir
    else:
        # Графики — в папку своего запуска, а не в общую figures/docking_results/,
        # где каждый следующий прогон затирал предыдущий.
        from core import runs as core_runs
        run = core_runs.new_run("plots", params={"input": args.input},
                                inputs={"input": args.input})
        out_dir = run.subdir("figures")

    df = pd.read_csv(args.input, low_memory=False)
    print(f"[*] Вход: {args.input}  ({len(df)} строк)")

    plot_all(df, out_dir, ref_df=None if args.no_reference else "auto")

    # Паспорт запуска закрывается здесь же. Без этого run.json навсегда
    # оставался в status="running" с пустым outputs[], а значит стадию plots
    # не видели ни latest_run(), ни latest_output(), ни граф в GUI.
    if run is not None:
        run.add_output("figures", out_dir, type="figures",
                       files=sorted(f for f in os.listdir(out_dir) if f.endswith(".png")))
        run.finish("done")


if __name__ == "__main__":
    main()
