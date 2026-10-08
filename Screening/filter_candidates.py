#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Сводит вместе дескрипторы, ADMET и энергии докинга, применяет фильтры
и выдаёт отранжированный шорт-лист кандидатов. Два режима фильтрации:

    # абсолютные пороги, общепринятые для hit-to-lead (по умолчанию)
    python Screening/filter_candidates.py runs/properties/<дата>/gen_props.csv \
        --admet runs/admet/<дата>/gen_admet.csv \
        --dockscore runs/dock_cluster/<дата>/dockscore.csv \
        --top 100

    # окно [min, max] = фактический разброс у 23 референсных препаратов
    # (Screening/reference_inhibitors.py), без ручных порогов
    python Screening/filter_candidates.py runs/properties/<дата>/dockscore_full.csv --like-reference

Оба режима — один и тот же движок: каждый критерий это df[col].between(lo, hi),
разница только в источнике (lo, hi). В обычном режиме бóльшая часть критериев
односторонняя не случайно (см. filter_candidates.md — например, у QED нет
осмысленной верхней границы) - односторонность здесь получается сама собой,
если один из флагов не задать: "лишняя" граница остаётся на ±inf, а не
превращается в отдельный отличающийся код пути.

Пороги обычного режима задаются флагами, дефолты — общепринятые для
hit-to-lead. Каждый фильтр можно отключить, поставив заведомо широкий порог.
В режиме --like-reference порогов нет вообще — окна фиксированы в
REFERENCE_RANGES, флаги порогов игнорируются.

Скрипт НЕ решает за тебя: он печатает, сколько молекул отсеивает каждый
критерий по отдельности, группами от самых важных (докинг, токсичность)
к второстепенным (доп. ADMET), чтобы было видно, какой из них реально
режет выборку.
"""

import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_results  # noqa: E402 (сосед по Screening/ - графики для отфильтрованного шорт-листа)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

INF = float("inf")

# Альтернативные скоринговые функции докинга (консенсус с E_vina) - справочно,
# отдельного порога не имеют.
ALT_ENERGY_COLS = ["E_nn2, kcal/mol", "E_rf4, kcal/mol", "E_pl, kcal/mol",
                    "E_pn2, kcal/mol", "E_on2, kcal/mol"]
ALERT_CATALOG_COLS = ["Alert_PAINS_A", "Alert_PAINS_B", "Alert_PAINS_C", "Alert_BRENK", "Alert_NIH"]

# --like-reference: [min, max] по 23 референсным препаратам (см.
# Screening/reference_inhibitors.py). Посчитаны один раз и записаны как
# константы - если референсный набор пересчитывался, обновить вручную.
# Направление везде "чем ближе к диапазону реальных лекарств, тем лучше" -
# поэтому окно двустороннее даже там, где обычно смотрят только на один
# конец (E_vina обычно "чем отрицательнее тем лучше" без верхней границы, но
# тут верхняя граница = "не более отрицательно, чем самый сильный из 23
# реальных" - слишком экстремальное значение в любую сторону тоже подозрительно).
REFERENCE_RANGES = {
    "E_vina, kcal/mol": (-12.96, -6.9),
    "E_nn2, kcal/mol": (-14.16, -4.0),
    "E_rf4, kcal/mol": (-13.8, -6.72),
    "Lipinski_viol": (0, 2),
    "MW": (190.64, 759.24),
    "LogP": (2.5, 3.5),
    "HBD": (1, 5),
    "HBA": (1, 10),
    "Bioavailability_Ma": (0.6, 1),
    "QED": (0.5, 1)
}


def add_filters(p):
    g = p.add_argument_group("пороги физхим")
    g.add_argument("--max-mw", type=float, default=500.0)
    g.add_argument("--max-logp", type=float, default=5.0)
    g.add_argument("--min-logp", type=float, default=-1.0)
    g.add_argument("--max-tpsa", type=float, default=140.0)
    g.add_argument("--max-rotb", type=int, default=10)
    g.add_argument("--max-hbd", type=int, default=5, help="доноры водородных связей (Lipinski)")
    g.add_argument("--max-hba", type=int, default=10, help="акцепторы водородных связей (Lipinski)")
    g.add_argument("--max-lipinski-viol", type=int, default=1, help="допустимо нарушений правила пяти")
    g.add_argument("--min-qed", type=float, default=0.0)
    g.add_argument("--max-sa", type=float, default=6.0, help="синтетическая доступность, 1 просто — 10 сложно")
    g.add_argument("--allow-alerts", action="store_true", help="не отсеивать по структурным алертам")
    g.add_argument("--max-aromatic-rings", type=int, default=3,
                   help="Ritchie & Macdonald: >3 ароматических колец — повышенный риск attrition")
    g.add_argument("--max-rings", type=int, default=6, help="всего колец, ароматических + алифатических")
    g.add_argument("--max-stereocenters", type=int, default=3,
                   help="больше — дороже нарабатывать энантиочистое вещество")
    g.add_argument("--max-tanimoto-train", type=float, default=1.0,
                   help="отсечь слишком похожие на обучающую выборку")

    a = p.add_argument_group("пороги ADMET (нужен --admet)")
    a.add_argument("--max-herg", type=float, default=0.5, help="вероятность блокады hERG")
    a.add_argument("--max-ames", type=float, default=0.5, help="вероятность мутагенности")
    a.add_argument("--max-dili", type=float, default=0.5, help="вероятность гепатотоксичности")
    a.add_argument("--max-cyp3a4", type=float, default=0.5, help="вероятность ингибирования CYP3A4")
    a.add_argument("--max-cyp2d6", type=float, default=0.5, help="вероятность ингибирования CYP2D6")
    a.add_argument("--min-bioavail", type=float, default=0.5, help="вероятность хорошей пероральной биодоступности")
    a.add_argument("--min-hia", type=float, default=0.5, help="вероятность всасывания в кишечнике (HIA)")
    a.add_argument("--min-caco2", type=float, default=-5.15,
                   help="log Papp, порог высокой проницаемости Caco-2 (Wang et al.)")
    a.add_argument("--min-logs", type=float, default=-4.0, help="log(mol/L), водная растворимость")

    d = p.add_argument_group("докинг (нужен --dockscore)")
    d.add_argument("--max-energy", type=float, default=-5,
                   help="верхняя граница E_vina, ккал/моль (например -8)")


def run_filter(df, max_mw=500.0, min_logp=-1.0, max_logp=5.0, max_tpsa=140.0,
              max_rotb=10, max_hbd=5, max_hba=10, max_lipinski_viol=1,
              min_qed=0.0, max_sa=6.0, allow_alerts=False,
              max_aromatic_rings=3, max_rings=6, max_stereocenters=3,
              max_tanimoto_train=1.0, max_herg=0.5, max_ames=0.5, max_dili=0.5,
              max_cyp3a4=0.5, max_cyp2d6=0.5, min_bioavail=0.5, min_hia=0.5,
              min_caco2=-5.15, min_logs=-4.0,
              max_energy=-5.0, top=0, log=print):
    """
    Ядро фильтрации — используется и CLI (main), и GUI (gui/runner.py), чтобы
    не дублировать логику. df уже должен содержать нужные колонки (см. merge
    ADMET/dockscore в main() ниже — GUI делает то же самое перед вызовом).

    Критерии сгруппированы по важности (докинг -> токсичность ->
    лекарствоподобность -> сложность структуры -> новизна -> вторичный ADMET)
    и печатаются в этом порядке.

    Часть колонок в фильтр не входит, а только печатается справочно (см.
    _log_informational): либо нет общепринятого единого порога (BertzCT,
    клиренс, LD50_Zhu), либо порог зависит от контекста, которого нет в
    данных (BBB_Martins — нужна ли проникающая в мозг молекула, зависит от
    показания), либо это пересчёт уже отфильтрованных выше колонок в других
    сочетаниях (Veber/Egan/Ghose/LeadLike_pass — те же MW/LogP/TPSA/RotB),
    либо жёсткий дефолт резал бы саму целевую серию (FractionCSP3 — каркас
    проекта, хинолин-4-карбоксамид, почти плоский по построению).

    Возвращает (passed_df, checks: dict[str, pd.Series[bool]]).
    """
    checks = {}
    groups = {}

    def add(group, name, series, lo=-INF, hi=INF):
        """Один критерий = df[col].between(lo, hi). Односторонний порог -
        это просто вызов с одной из границ на ±inf (см. дефолты выше),
        не отдельный код путь - тот же механизм, что и в --like-reference."""
        mask = series.between(lo, hi)
        checks[name] = mask
        groups.setdefault(group, {})[name] = mask

    if "E_vina, kcal/mol" in df and max_energy < 0:
        add("Докинг", "E_vina", df["E_vina, kcal/mol"], hi=max_energy)

    if "hERG" in df: add("Токсичность", "hERG", df["hERG"], hi=max_herg)
    if "AMES" in df: add("Токсичность", "AMES", df["AMES"], hi=max_ames)
    if "DILI" in df: add("Токсичность", "DILI", df["DILI"], hi=max_dili)

    if "Lipinski_viol" in df:
        add("Лекарствоподобность", "Lipinski_viol", df["Lipinski_viol"], hi=max_lipinski_viol)
    if "MW" in df:   add("Лекарствоподобность", "MW", df["MW"], hi=max_mw)
    if "LogP" in df: add("Лекарствоподобность", "LogP", df["LogP"], lo=min_logp, hi=max_logp)
    if "TPSA" in df: add("Лекарствоподобность", "TPSA", df["TPSA"], hi=max_tpsa)
    if "RotB" in df: add("Лекарствоподобность", "RotB", df["RotB"], hi=max_rotb)
    if "HBD" in df:  add("Лекарствоподобность", "HBD", df["HBD"], hi=max_hbd)
    if "HBA" in df:  add("Лекарствоподобность", "HBA", df["HBA"], hi=max_hba)
    if "QED" in df:  add("Лекарствоподобность", "QED", df["QED"], lo=min_qed)
    if "SA_Score" in df and df["SA_Score"].notna().any():
        add("Лекарствоподобность", "SA_Score", df["SA_Score"].fillna(0), hi=max_sa)
    if "Alerts_total" in df and not allow_alerts:
        add("Лекарствоподобность", "без алертов", df["Alerts_total"], hi=0)

    if "AromaticRings" in df:
        add("Сложность структуры", "AromaticRings", df["AromaticRings"], hi=max_aromatic_rings)
    if "Rings" in df:
        add("Сложность структуры", "Rings", df["Rings"], hi=max_rings)
    if "Stereocenters" in df:
        add("Сложность структуры", "Stereocenters", df["Stereocenters"], hi=max_stereocenters)

    if "MaxTanimoto_vs_TrainSet" in df and max_tanimoto_train < 1.0:
        add("Новизна", "новизна", df["MaxTanimoto_vs_TrainSet"], hi=max_tanimoto_train)

    if "CYP3A4_Veith" in df:
        add("Вторичный ADMET", "CYP3A4", df["CYP3A4_Veith"], hi=max_cyp3a4)
    if "CYP2D6_Veith" in df:
        add("Вторичный ADMET", "CYP2D6", df["CYP2D6_Veith"], hi=max_cyp2d6)
    if "Bioavailability_Ma" in df:
        add("Вторичный ADMET", "Bioavailability", df["Bioavailability_Ma"], lo=min_bioavail)
    if "HIA_Hou" in df:
        add("Вторичный ADMET", "HIA", df["HIA_Hou"], lo=min_hia)
    if "Caco2_Wang" in df:
        add("Вторичный ADMET", "Caco2", df["Caco2_Wang"], lo=min_caco2)
    if "Solubility_AqSolDB" in df:
        add("Вторичный ADMET", "Solubility", df["Solubility_AqSolDB"], lo=min_logs)

    if not checks:
        raise ValueError("Ни один критерий не применим — проверь колонки во входном файле")

    log("\n--- вклад каждого критерия по отдельности (группы и критерии — от важных к второстепенным) ---")
    for group, entries in groups.items():
        log(f"  [{group}]")
        for name, mask in entries.items():
            n = int(mask.sum())
            log(f"    {name:<15} проходит {n:>6} из {len(df)}  ({100*n/len(df):5.1f}%)")

    _log_informational(df, log)

    combined = pd.Series(True, index=df.index)
    for mask in checks.values():
        combined &= mask.fillna(False)
    passed = df[combined].copy()
    log(f"\n[+] Проходят ВСЕ критерии: {len(passed)} из {len(df)}  ({100*len(passed)/len(df):.1f}%)")

    if passed.empty:
        log("[!] Не осталось ни одной молекулы. Ослабь пороги — таблица выше показывает,")
        log("    какой критерий режет сильнее всего.")
        return passed, checks

    # Ранжирование: докинг важнее всего, дальше QED
    if "E_vina, kcal/mol" in passed and passed["E_vina, kcal/mol"].notna().any():
        passed = passed.sort_values("E_vina, kcal/mol")
        log("[*] Отсортировано по E_vina (лучшие сверху)")
    elif "QED" in passed:
        passed = passed.sort_values("QED", ascending=False)
        log("[*] Отсортировано по QED (докинга нет)")

    if top:
        passed = passed.head(top)

    return passed, checks


def run_filter_like_reference(df, top=0, log=print):
    """
    Второй режим того же движка: вместо ручных порогов — окно [min, max] из
    REFERENCE_RANGES (фактический разброс у 23 референсных препаратов, см.
    докстринг модуля). Не смешивается с обычными критериями run_filter() -
    это альтернативный вопрос ("похожа ли молекула на реальные лекарства"),
    а не более строгая версия того же вопроса.

    Возвращает (passed_df, checks: dict[str, pd.Series[bool]]).
    """
    checks = {}
    for col, (lo, hi) in REFERENCE_RANGES.items():
        if col in df:
            checks[col] = df[col].between(lo, hi)

    if not checks:
        raise ValueError("Ни одна из REFERENCE_RANGES колонок не найдена во входном файле")

    log("\n--- вклад каждого критерия по отдельности (окно = разброс 23 референсных препаратов) ---")
    for col, mask in checks.items():
        lo, hi = REFERENCE_RANGES[col]
        n = int(mask.sum())
        log(f"  {col:<20} [{lo}, {hi}]  проходит {n:>6} из {len(df)}  ({100*n/len(df):5.1f}%)")

    combined = pd.Series(True, index=df.index)
    for mask in checks.values():
        combined &= mask.fillna(False)
    passed = df[combined].copy()
    log(f"\n[+] Проходят ВСЕ критерии: {len(passed)} из {len(df)}  ({100*len(passed)/len(df):.1f}%)")

    if passed.empty:
        log("[!] Не осталось ни одной молекулы.")
        return passed, checks

    if "E_vina, kcal/mol" in passed and passed["E_vina, kcal/mol"].notna().any():
        passed = passed.sort_values("E_vina, kcal/mol")
    if top:
        passed = passed.head(top)

    return passed, checks


def _log_informational(df, log):
    """Метрики без единого адекватного порога (см. докстринг run_filter) —
    печатаются справочно, в общий фильтр не входят. Тоже от важных к
    второстепенным: сначала сложность/ADMET без чёткого cutoff, потом
    пересчёты уже применённых выше критериев, потом разбивка по каталогам
    алертов и консенсус альтернативных скорингов докинга."""
    lines = []

    if "FractionCSP3" in df:
        lines.append(f"  FractionCSP3    медиана {df['FractionCSP3'].median():.3f}  "
                     f"(доля Fsp3>=0.25: {100*(df['FractionCSP3']>=0.25).mean():5.1f}%)")
    if "BBB_Martins" in df:
        lines.append(f"  BBB_Martins     медиана {df['BBB_Martins'].median():.3f}  "
                     f"(нужно/не нужно проникновение в мозг — зависит от показания)")
    if "Clearance_Hepatocyte_AZ" in df:
        lines.append(f"  Clearance       медиана {df['Clearance_Hepatocyte_AZ'].median():.1f} мкл/мин/млн кл")
    if "LD50_Zhu" in df:
        lines.append(f"  LD50_Zhu        медиана {df['LD50_Zhu'].median():.3f}  (выше = токсичнее)")
    if "BertzCT" in df:
        lines.append(f"  BertzCT         медиана {df['BertzCT'].median():.1f}  (сложность структуры)")

    for col in ["Veber_pass", "Egan_pass", "Ghose_pass", "LeadLike_pass", "Has_Scaffold"]:
        if col in df:
            n = int(df[col].sum())
            lines.append(f"  {col:<15} True     {n:>6} из {len(df)}  ({100*n/len(df):5.1f}%)")

    if "Tanimoto_Lenvatinib" in df:
        lines.append(f"  Tanimoto_Lenv   медиана {df['Tanimoto_Lenvatinib'].median():.3f}")

    for col in ALERT_CATALOG_COLS:
        if col in df:
            # read_csv превращает пустую строку "" (нет алерта) в NaN - без
            # fillna сравнение с "" не находило бы ни одной чистой молекулы.
            n = int((df[col].fillna("") == "").sum())
            lines.append(f"  без {col:<12} {n:>6} из {len(df)}  ({100*n/len(df):5.1f}%)")

    for col in ALT_ENERGY_COLS:
        if col in df and df[col].notna().any():
            lines.append(f"  {col:<15} медиана {df[col].median():.2f}  (согласованность с E_vina)")

    if lines:
        log("\n--- справочно, единого порога нет, в общий фильтр не входит ---")
        for line in lines:
            log(line)


def main():
    p = argparse.ArgumentParser(description="Фильтрация и ранжирование кандидатов")
    p.add_argument("props", help="CSV от compute_properties.py")
    p.add_argument("--admet", default=None, help="CSV от compute_admet.py")
    p.add_argument("--dockscore", default=None, help="dockscore.csv из папки запуска докинга")
    p.add_argument("--out", default=None,
                   help="куда писать шорт-лист (по умолчанию <папка входа>/filtered/<имя>.csv)")
    p.add_argument("--top", type=int, default=0, help="оставить только N лучших (0 = все прошедшие)")
    p.add_argument("--like-reference", action="store_true",
                   help="вместо ручных порогов ниже - окно [min, max] по 23 референсным препаратам "
                        "(REFERENCE_RANGES). Флаги порогов из «пороги физхим/ADMET/докинг» в этом режиме "
                        "игнорируются.")
    add_filters(p)
    args = p.parse_args()

    df = pd.read_csv(args.props)
    print(f"[*] Дескрипторы: {len(df)} молекул")

    if args.admet:
        ad = pd.read_csv(args.admet)
        before = df.shape[1]
        df = df.merge(ad, on="SMILES", how="left", suffixes=("", "_admet"))
        print(f"[+] ADMET приклеен: +{df.shape[1] - before} колонок")

    if args.dockscore:
        if os.path.getsize(args.dockscore) == 0:
            print(f"[!] {args.dockscore} пустой — докинг ещё не досчитал")
        else:
            ds = pd.read_csv(args.dockscore)
            key = "Mol ID" if "Mol ID" in df.columns else None
            if key:
                df = df.merge(ds, left_on=key, right_on="Name", how="left")
                print(f"[+] Докинг приклеен: {df['E_vina, kcal/mol'].notna().sum()} совпадений")
            else:
                print("[!] Нет колонки 'Mol ID' — склеить с dockscore не по чему")

    try:
        if args.like_reference:
            passed, _checks = run_filter_like_reference(df, top=args.top)
        else:
            passed, _checks = run_filter(
                df, max_mw=args.max_mw, min_logp=args.min_logp, max_logp=args.max_logp,
                max_tpsa=args.max_tpsa, max_rotb=args.max_rotb, max_hbd=args.max_hbd,
                max_hba=args.max_hba, max_lipinski_viol=args.max_lipinski_viol,
                min_qed=args.min_qed, max_sa=args.max_sa, allow_alerts=args.allow_alerts,
                max_aromatic_rings=args.max_aromatic_rings, max_rings=args.max_rings,
                max_stereocenters=args.max_stereocenters,
                max_tanimoto_train=args.max_tanimoto_train, max_herg=args.max_herg,
                max_ames=args.max_ames, max_dili=args.max_dili,
                max_cyp3a4=args.max_cyp3a4, max_cyp2d6=args.max_cyp2d6,
                min_bioavail=args.min_bioavail, min_hia=args.min_hia,
                min_caco2=args.min_caco2, min_logs=args.min_logs,
                max_energy=args.max_energy, top=args.top,
            )
    except ValueError as e:
        sys.exit(f"[-] {e}")

    if passed.empty:
        return

    suffix = "_like_reference" if args.like_reference else "_shortlist"
    if args.out:
        out = args.out
        run = None
    else:
        # Свой запуск со своей папкой. Раньше результат клался в подпапку
        # filtered/ РЯДОМ СО ВХОДОМ: если вход лежал в папке запуска докинга,
        # шортлист оказывался там же и пропадал при её очистке.
        from core import runs as core_runs
        run = core_runs.new_run(
            "filter",
            params={"like_reference": bool(getattr(args, "like_reference", False)),
                    "top": getattr(args, "top", 0)},
            inputs={"props": args.props, "admet": getattr(args, "admet", None),
                    "dockscore": getattr(args, "dockscore", None)})
        out = run.path(os.path.splitext(os.path.basename(args.props))[0] + suffix + ".csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    passed.to_csv(out, index=False)
    print(f"[+] Записано: {out}   ({len(passed)} молекул)")

    if run is not None:
        figures_out = run.subdir("figures")
        run.add_output("shortlist", out, type="csv_molecules", rows=len(passed))
    else:
        figures_out = os.path.join(os.path.dirname(os.path.abspath(out)), "figures")
    plot_results.plot_all(passed, figures_out)
    if run is not None:
        run.add_output("figures", figures_out, type="figures")
        run.finish("done")


if __name__ == "__main__":
    main()
