#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Считает те же метрики, что и filter_candidates.py (докинг + физхим + новизна +
ADMET), для известных ингибиторов VEGFR2 - чтобы было с чем сравнивать
сгенерированные молекулы, а не только смотреть на абсолютные пороги.

Три группы (см. REFERENCE_DRUGS): широко одобренные FDA/EMA, одобренные только
в Китае (NMPA), и провалившие разработку/снятые с рынка.

SMILES тянутся из PubChem по названию (PUG REST), а не прописаны руками -
чтобы не полагаться на структуру "по памяти".

    python Screening/reference_inhibitors.py
    python Screening/reference_inhibitors.py --compare-with ML/outputs/dockscore_full.csv \\
        --dockscore ML/outputs/reference_inhibitors_dockscore.csv

Пишет 3 CSV в ML/outputs/reference_inhibitors/<категория>/. Графики сравнения -
в figures/reference_inhibitors/: гистограмма своих сгенерированных молекул
(--compare-with) + вертикальные линии по каждому референсному препарату, цвет
= категория.

--dockscore - результат Docking/prepare_reference_ligands.py + докинга на SKIF +
Screening/aggregate_dockscore.py (E_vina и консенсусные E_nn2/E_rf4/E_pl/E_pn2/
E_on2). Без этого флага докинг-метрики просто не будет в таблицах и графиках -
у скрипта нет доступа к кластеру сам по себе, это отдельный ручной шаг.
"""

import argparse
import os
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import properties as cp  # noqa: E402 (пробует задать sys.path до ML/config при импорте, необязательно)
import admet as ca  # noqa: E402 (нужен только KEY_ENDPOINTS, main() не вызывается)
from reference_categories import REFERENCE_DRUGS, CATEGORY_LABELS, CATEGORY_COLORS  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

sns.set(style="whitegrid")

# (колонка, подпись, направление, discrete) - тот же порядок важности, что и
# в filter_candidates.py/filter_candidates.md. E_vina и консенсусные E_* есть
# в таблицах/графиках только если передан --dockscore (см. докстринг).
# discrete=True - колонка с малым числом целых значений (гистограмма по
# столбикам, не KDE).
METRICS = [
    ("E_vina, kcal/mol", "Энергия связывания (Vina)", "ниже лучше", False),
    ("hERG", "hERG (вероятность блокады)", "ниже лучше", False),
    ("AMES", "AMES мутагенность (вероятность)", "ниже лучше", False),
    ("DILI", "DILI гепатотоксичность (вероятность)", "ниже лучше", False),
    ("Lipinski_viol", "Нарушений правила Липински", "ниже лучше (0 = без нарушений)", True),
    ("MW", "Молекулярная масса", "ниже лучше (Lipinski: ≤500)", False),
    ("LogP", "LogP", "оптимум ~1-3, не монотонно", False),
    ("TPSA", "TPSA", "оптимум ≤140 (Veber), не монотонно", False),
    ("RotB", "Вращаемые связи", "ниже лучше (Veber: ≤10)", True),
    ("HBD", "Доноры H-связей", "ниже лучше (Lipinski: ≤5)", True),
    ("HBA", "Акцепторы H-связей", "ниже лучше (Lipinski: ≤10)", True),
    ("QED", "QED", "выше лучше (1 = максимально лекарствоподобно)", False),
    ("SA_Score", "Synthetic Accessibility", "ниже лучше (1=просто, 10=сложно)", False),
    ("Alerts_total", "Число структурных алертов", "ниже лучше (0 = нет проблемных подструктур)", True),
    ("AromaticRings", "Ароматических колец", "ниже лучше (Ritchie & Macdonald: ≤3)", True),
    ("Rings", "Всего колец", "ниже лучше, мягкая эвристика (≤6)", True),
    ("Stereocenters", "Стереоцентров", "ниже лучше — дешевле синтез", True),
    ("MaxTanimoto_vs_TrainSet", "Макс. Танимото к обучающей выборке", "ниже = новее относительно обучающих данных", False),
    ("CYP3A4_Veith", "CYP3A4 ингибирование (вероятность)", "ниже лучше", False),
    ("CYP2D6_Veith", "CYP2D6 ингибирование (вероятность)", "ниже лучше", False),
    ("Bioavailability_Ma", "Биодоступность (вероятность)", "выше лучше", False),
    ("HIA_Hou", "Всасывание в кишечнике (вероятность)", "выше лучше", False),
    ("Caco2_Wang", "Caco-2 проницаемость (log Papp)", "выше лучше", False),
    ("Solubility_AqSolDB", "Растворимость (log S)", "выше лучше", False),
]

# Альтернативные скоринговые функции докинга (консенсус с E_vina) - справочно,
# те же колонки, что и в filter_candidates.py/plot_results.py.
ALT_ENERGY_METRICS = [
    ("E_nn2, kcal/mol", "Энергия связывания (NNScore2)", "ниже лучше", False),
    ("E_rf4, kcal/mol", "Энергия связывания (RF-Score4)", "ниже лучше", False),
    ("E_pl, kcal/mol", "Энергия связывания (PLANET)", "ниже лучше", False),
    ("E_pn2, kcal/mol", "Энергия связывания (PIGNet2)", "ниже лучше", False),
    ("E_on2, kcal/mol", "Энергия связывания (OnionNet2)", "ниже лучше", False),
]

PUBCHEM_PROP_URL = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
                     "{}/property/SMILES,ConnectivitySMILES/JSON")


def fetch_smiles(name, session, timeout=15, max_retries=3):
    for attempt in range(max_retries):
        try:
            resp = session.get(PUBCHEM_PROP_URL.format(name), timeout=timeout)
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                return None, str(e)
            time.sleep(1.0)
            continue
        if resp.status_code == 200:
            break
        if resp.status_code in (429,) or resp.status_code >= 500:
            time.sleep(1.5 * (attempt + 1))
            continue
        return None, f"HTTP {resp.status_code}"
    else:
        return None, f"HTTP {resp.status_code} после {max_retries} попыток"

    try:
        props = resp.json()["PropertyTable"]["Properties"][0]
    except (KeyError, IndexError, ValueError):
        return None, "не нашёл в PubChem"
    # "SMILES" в текущем PUG REST - изомерный (со стереохимией), "ConnectivitySMILES" -
    # только связность, без стерео (переименованы относительно старых
    # IsomericSMILES/CanonicalSMILES, которые в этом эндпоинте больше не отдаются).
    smiles = props.get("SMILES") or props.get("ConnectivitySMILES")
    return smiles, None if smiles else "PubChem вернул пустой SMILES"


def build_reference_table(log=print):
    session = requests.Session()
    rows = []
    for category, names in REFERENCE_DRUGS.items():
        for name in names:
            smiles, err = fetch_smiles(name, session)
            time.sleep(0.2)
            if err:
                log(f"[!] {name}: {err}")
                continue
            rows.append({"Name": name, "Category": category, "SMILES": smiles})
    return pd.DataFrame(rows)


def compute_metrics(ref, log=print, reference_dataset=None):
    log("[*] Физхим-дескрипторы (compute_properties.describe)...")
    described = [cp.describe(s) for s in ref["SMILES"]]
    ok_mask = [d is not None for d in described]
    if not all(ok_mask):
        bad = ref.loc[[not ok for ok in ok_mask], "Name"].tolist()
        log(f"[!] RDKit не распарсил SMILES для: {', '.join(bad)} — исключены")
    descriptors = pd.DataFrame([d for d in described if d is not None])
    ref = ref.loc[ok_mask].reset_index(drop=True)
    res = pd.concat([ref, descriptors.drop(columns=["SMILES"])], axis=1)

    log("[*] Новизна (MaxTanimoto_vs_TrainSet) относительно обучающей выборки...")
    reference_dataset = reference_dataset or (cp.config.DATASET if cp.config else None)
    if not reference_dataset:
        raise ValueError("Нет ML/config.py на sys.path и reference_dataset не передан явно - "
                         "непонятно, с чем сравнивать новизну")
    train = pd.read_csv(reference_dataset)
    train_col = "CANONICAL_SMILES" if "CANONICAL_SMILES" in train.columns else "SMILES"
    if len(train) > 10000:
        train = train.sample(10000, random_state=0)
    res["MaxTanimoto_vs_TrainSet"] = cp.max_tanimoto_vs_reference(res["SMILES"], train[train_col])

    log("[*] ADMET (admet-ai)...")
    from admet_ai import ADMETModel
    model = ADMETModel()
    preds = model.predict(smiles=res["SMILES"].tolist())
    preds = preds.reset_index(drop=True)  # SMILES у admet-ai в индексе, у нас уже есть колонкой
    # admet-ai попутно считает свою версию QED/MW/LogP/TPSA и ~80 доп.
    # эндпоинтов - оставляем только KEY_ENDPOINTS (как --key-only в
    # compute_admet.py), иначе задваиваем уже посчитанные выше RDKit-колонки
    # (res["QED"] превращается в DataFrame вместо Series - падает при plot).
    keep = [c for c in ca.KEY_ENDPOINTS if c in preds.columns]
    missing = [c for c in ca.KEY_ENDPOINTS if c not in preds.columns]
    if missing:
        log(f"[!] ADMET не вернул: {', '.join(missing)}")
    res = pd.concat([res.reset_index(drop=True), preds[keep]], axis=1)

    return res


def plot_comparison(df_gen, df_ref, col, label, direction, out_dir, discrete=False):
    if col not in df_ref.columns:
        return
    ref_data = df_ref.dropna(subset=[col])
    if ref_data.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    has_gen = df_gen is not None and col in df_gen.columns and df_gen[col].notna().any()
    if has_gen:
        gen_data = df_gen[col].dropna()
        sns.histplot(gen_data, ax=ax, discrete=discrete, kde=not discrete,
                     stat="probability" if discrete else "density",
                     color="#4c72b0", alpha=0.5, label="сгенерированные молекулы")

    # На дискретных метриках (число колец, RotB и т.п.) у нескольких
    # референсных препаратов часто в точности одно и то же целое значение -
    # без смещения линии полностью накладываются друг на друга, и последняя
    # нарисованная категория визуально прячет остальные под собой.
    categories_present = [c for c in REFERENCE_DRUGS if not ref_data[ref_data["Category"] == c].empty]
    if discrete and len(categories_present) > 1:
        jitter = {c: (i - (len(categories_present) - 1) / 2) * 0.15
                  for i, c in enumerate(categories_present)}
    else:
        jitter = {c: 0 for c in categories_present}

    for category in categories_present:
        sub = ref_data[ref_data["Category"] == category]
        for _, row in sub.iterrows():
            ax.axvline(row[col] + jitter[category], color=CATEGORY_COLORS[category],
                       linewidth=1.4, alpha=0.85)

    handles = [Line2D([0], [0], color=CATEGORY_COLORS[c], lw=2, label=CATEGORY_LABELS[c])
               for c in categories_present]
    if has_gen:
        handles.append(Line2D([0], [0], color="#4c72b0", lw=6, alpha=0.5, label="сгенерированные молекулы"))
    ax.legend(handles=handles, loc="best", fontsize=9)

    ax.set_title(label)
    ax.set_xlabel(label)
    fig.text(0.5, 0.01, direction, ha="center", va="bottom", fontsize=9, style="italic", color="dimgray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    safe_name = col.replace("/", "_").replace(",", "").replace(" ", "_")
    path = os.path.join(out_dir, f"ref_{safe_name}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[+] {path}")


def main():
    p = argparse.ArgumentParser(description="Метрики известных ингибиторов VEGFR2 для сравнения со своими молекулами")
    p.add_argument("--out-dir", default=None, help="куда писать CSV (по умолчанию ML/outputs/reference_inhibitors/)")
    p.add_argument("--figures-dir", default=None, help="куда писать графики (по умолчанию figures/reference_inhibitors/)")
    p.add_argument("--compare-with", default=None,
                   help="CSV со своими молекулами для фона на графиках (например ML/outputs/dockscore_full.csv)")
    p.add_argument("--dockscore", default=None,
                   help="CSV с E_vina/E_nn2/... (Screening/aggregate_dockscore.py по результатам докинга "
                        "референсных препаратов на SKIF) - колонка 'Mol ID' должна совпадать с названием препарата")
    p.add_argument("--reference-dataset", default=None,
                   help="CSV обучающей выборки для новизны (по умолчанию config.DATASET, если доступен)")
    args = p.parse_args()

    print("[*] Тяну SMILES из PubChem по названиям...")
    ref = build_reference_table()
    total = sum(len(v) for v in REFERENCE_DRUGS.values())
    print(f"[+] Найдено {len(ref)} из {total}")

    res = compute_metrics(ref, reference_dataset=args.reference_dataset)

    if args.dockscore:
        print(f"[*] Докинг: {args.dockscore}")
        ds = pd.read_csv(args.dockscore)
        energy_cols = [c for c in ds.columns if c.startswith("E_")]
        res = res.merge(ds[["Mol ID"] + energy_cols], left_on="Name", right_on="Mol ID", how="left") \
                 .drop(columns=["Mol ID"])
        print(f"[+] Приклеено: {', '.join(energy_cols)} ({res['E_vina, kcal/mol'].notna().sum()} совпадений из {len(res)})")

    # getattr, а не cp.config.OUTPUTS_DIR: проверка `if cp.config` ловит
    # только отсутствие самого модуля. Когда HPLib работает внутри
    # HeteroEncoder, config импортируется успешно, но OUTPUTS_DIR и
    # FIGURES_DIR там удалены (результаты переехали в runs/<стадия>/),
    # и обращение к ним падало с AttributeError.
    default_out_root = getattr(cp.config, "OUTPUTS_DIR", None) if cp.config else None
    default_out_root = default_out_root or os.path.join(os.getcwd(), "outputs")
    out_dir = args.out_dir or os.path.join(default_out_root, "reference_inhibitors")
    for category in REFERENCE_DRUGS:
        cat_dir = os.path.join(out_dir, category)
        os.makedirs(cat_dir, exist_ok=True)
        sub = res[res["Category"] == category].drop(columns=["Category"])
        out = os.path.join(cat_dir, f"{category}.csv")
        sub.to_csv(out, index=False)
        print(f"[+] {out}   ({len(sub)} молекул)")

    df_gen = None
    if args.compare_with:
        print(f"[*] Фон для графиков: {args.compare_with}")
        df_gen = pd.read_csv(args.compare_with, low_memory=False)

    default_figures_root = getattr(cp.config, "FIGURES_DIR", None) if cp.config else None
    default_figures_root = default_figures_root or os.path.join(os.getcwd(), "figures")
    figures_dir = args.figures_dir or os.path.join(default_figures_root, "reference_inhibitors")
    os.makedirs(figures_dir, exist_ok=True)
    for col, label, direction, discrete in METRICS + ALT_ENERGY_METRICS:
        plot_comparison(df_gen, res, col, label, direction, figures_dir, discrete=discrete)

    print(f"\n[+] Готово: таблицы в {out_dir}/<категория>/, графики в {figures_dir}")


if __name__ == "__main__":
    main()
