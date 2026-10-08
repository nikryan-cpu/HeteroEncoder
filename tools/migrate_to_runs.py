#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Разовый перенос старых результатов в runs/<стадия>/<дата_время>/.

Зачем он лежит в репозитории, хотя запускается один раз: таблица MIGRATIONS
ниже — это единственная запись о том, какой файл к какому запуску относился.
Восстановить её потом будет неоткуда, потому что раньше все результаты лежали
вперемешку в ML/outputs/, figures/ и Docking/results/ без каких-либо пометок
о происхождении.

Разбивка на запуски восстановлена по времени изменения файлов. Таймлайн
раскладывается на три кампании:

  06-07.08  первый круг: генерация -> подготовка лигандов -> большой SDF (1,2 ГБ)
  26-28.08  продакшн-докинг на SKIF -> агрегация -> дескрипторы -> ADMET,
            плюс ветка референсных препаратов
  31.08-11.09  второй круг: фильтр like_reference -> повторная подготовка ->
            шесть запусков докинга -> props/admet -> шортлисты

Что НЕ переносится и почему:
  - ML/data/dataset.csv, ML/pre-trained/* — это вход и модель, а не результаты
    запусков; они остаются на месте.
  - Файлы, происхождение которых по времени однозначно не восстанавливается,
    уезжают в runs/_archive/ — вместо того чтобы быть приписанными к запуску
    наугад.

Запуск:
    python tools/migrate_to_runs.py            # сухой прогон, только показать
    python tools/migrate_to_runs.py --apply    # выполнить
"""

import argparse
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import paths, runs as core_runs

REPO = paths.REPO_ROOT


def p(*parts):
    return os.path.join(REPO, *parts)


# Каждая запись — один исторический запуск.
#   stage  — стадия (она же подпапка в runs/ и id ноды в GUI)
#   run_id — дата_время из mtime самого позднего файла запуска
#   label  — человекочитаемая пометка (латиницей, см. core/runs.py)
#   files  — [(источник, роль, тип)] ; роль/тип попадают в run.json["outputs"],
#            роль None означает «вспомогательный файл, не выход»
#   figs   — папки графиков, переезжают в <запуск>/figures/
MIGRATIONS = [
    # ---------- самая ранняя генерация, 07.07 ----------
    dict(
        stage="generate", run_id="2026-07-07_00-00-00", label="sample",
        note="Ранняя пробная генерация. Единственные результаты, которые лежали "
             "в git как пример вывода — на них ссылается README",
        files=[
            (p("ML", "outputs", "novel_molecules_2026-07-07.csv"),
             "molecules", "csv_molecules"),
            (p("ML", "outputs", "novel_molecules.csv"), "molecules_latest", "csv_molecules"),
        ],
    ),

    # ---------- кампания A: первый круг, 06-07.08 ----------
    dict(
        stage="generate", run_id="2026-08-06_22-39-00", label="round1",
        note="Генерация первого круга: 88 тыс. молекул",
        files=[
            (p("ML", "outputs", "novel_molecules_2026-08-06_22-39.csv"),
             "molecules", "csv_molecules"),
        ],
    ),
    dict(
        stage="prepare_compounds", run_id="2026-08-07_17-04-00", label="round1",
        note="Подготовка лигандов первого круга: стандартизация, протонирование, 3D",
        files=[
            (p("ML", "outputs", "prepared_passed.csv"), "prepared", "csv_molecules"),
            (p("ML", "outputs", "prepared_discarded.csv"), None, None),
            (p("ML", "outputs", "prepared_bad_smiles.csv"), None, None),
            (p("ML", "outputs", "protonated_prepared_passed.csv"), "protonated", "csv_molecules"),
            (p("ML", "outputs", "protonated_prepared_passed_3D_2026-08-06_22-39.sdf"),
             "sdf", "sdf_ligands"),
            (p("ML", "outputs", "sdf_log.csv"), None, None),
        ],
    ),

    # ---------- кампания B: продакшн-докинг и скрининг, 26-28.08 ----------
    dict(
        stage="dock_cluster", run_id="2026-08-26_20-00-00", label="production",
        note="Продакшн-докинг на SKIF_GRID_CIS: 139 МБ поз, 18 МБ энергий",
        move_dir=p("Docking", "results", "_production_resume_SKIF_GRID_CIS"),
        outputs=[("dockscore.csv", "dockscore", "csv_dockscore"),
                 ("protonated_prepared_passed_3D_2026-08-06_22-39_SKIF_GRID_CIS_docked.sdf.gz",
                  "poses", "sdf_docked")],
    ),
    dict(
        stage="collect", run_id="2026-08-27_18-01-00", label="grid-cis-geo",
        note="Сведение результатов двух сайтов в одну таблицу",
        files=[
            (p("Docking", "results", "dockscore_combined_GRID_CIS_GEO.csv"),
             "dockscore", "csv_dockscore"),
        ],
    ),
    dict(
        stage="aggregate", run_id="2026-08-27_18-54-00",
        note="Схлопывание конформеров и приклейка SMILES",
        files=[
            (p("ML", "outputs", "dockscore_with_smiles.csv"), "table", "csv_dockscore"),
        ],
    ),
    dict(
        stage="properties", run_id="2026-08-27_20-23-00",
        note="Физхим-дескрипторы RDKit, правила лекарствоподобности, алерты",
        files=[
            (p("ML", "outputs", "dockscore_with_smiles_props.csv"), "props", "csv_props"),
        ],
    ),
    dict(
        stage="admet", run_id="2026-08-27_20-32-00",
        note="ADMET-эндпойнты (admet-ai)",
        files=[
            (p("ML", "outputs", "dockscore_with_smiles_props_admet.csv"), "admet", "csv_admet"),
        ],
    ),
    dict(
        stage="properties", run_id="2026-08-28_11-15-00", label="full",
        note="Сводная таблица с новизной (MaxTanimoto_vs_TrainSet)",
        files=[
            (p("ML", "outputs", "dockscore_full.csv"), "props", "csv_props"),
        ],
        figs=[p("figures", "docking_results")],
    ),
    dict(
        stage="prepare_compounds", run_id="2026-08-28_13-42-00", label="reference",
        note="Подготовка 23 известных ингибиторов VEGFR2 к докингу",
        files=[
            (p("ML", "outputs", "reference_inhibitors.smi"), None, None),
            (p("ML", "outputs", "reference_inhibitors_protonated.smi"), None, None),
            (p("ML", "outputs", "reference_inhibitors_map.csv"), "smiles_map", "csv_molecules"),
            (p("ML", "outputs", "reference_inhibitors_3D.sdf"), "sdf", "sdf_ligands"),
        ],
    ),
    dict(
        stage="aggregate", run_id="2026-08-28_15-49-00", label="reference",
        note="Энергии связывания референсных препаратов",
        files=[
            (p("ML", "outputs", "reference_inhibitors_dockscore.csv"),
             "dockscore", "csv_dockscore"),
        ],
    ),

    # ---------- кампания C: второй круг, 31.08-11.09 ----------
    dict(
        stage="filter", run_id="2026-08-31_10-38-00", label="shortlist",
        note="Первый шортлист по ручным порогам",
        files=[
            (p("ML", "outputs", "filtered", "dockscore_full_shortlist.csv"),
             "shortlist", "csv_molecules"),
        ],
        figs=[p("figures", "filtered", "dockscore_full_shortlist")],
    ),
    dict(
        stage="filter", run_id="2026-09-11_11-36-00", label="like-reference",
        note="Отбор по окну значений реальных препаратов вместо ручных порогов",
        files=[
            (p("ML", "outputs", "filtered", "dockscore_full_like_reference.csv"),
             "shortlist", "csv_molecules"),
        ],
        figs=[p("figures", "filtered", "dockscore_full_like_reference")],
    ),
    dict(
        stage="prepare_compounds", run_id="2026-09-11_12-48-00", label="round2",
        note="Повторная подготовка лигандов из шортлиста (нотбуки chemnotes). "
             "Сюда же смотрит Docking/settings.py::LOCAL_SDF",
        files=[
            (p("Docking", "chemnotes-main", "2. Compounds processing",
               "1. Prepare molecules", "prepared_passed.csv"), "prepared", "csv_molecules"),
            (p("Docking", "chemnotes-main", "2. Compounds processing",
               "1. Prepare molecules", "prepared_discarded.csv"), None, None),
            (p("Docking", "chemnotes-main", "2. Compounds processing",
               "1. Prepare molecules", "prepared_bad_smiles.csv"), None, None),
            (p("Docking", "chemnotes-main", "2. Compounds processing",
               "2. Obabel protonation", "protonated_prepared_passed.csv"),
             "protonated", "csv_molecules"),
            (p("Docking", "chemnotes-main", "2. Compounds processing",
               "3. Generate 3D", "protonated_prepared_passed_3D.sdf"), "sdf", "sdf_ligands"),
            (p("Docking", "chemnotes-main", "2. Compounds processing",
               "3. Generate 3D", "sdf_log.csv"), None, None),
        ],
    ),
    dict(
        stage="collect", run_id="2026-09-11_18-01-07",
        note="Сведение двух сайтов второго круга + производные таблицы",
        move_dir=p("Docking", "results", "_combined_2026-09-11_18-01-07"),
        outputs=[("dockscore_combined.csv", "dockscore", "csv_dockscore"),
                 ("dockscore_combined_with_smiles_props.csv", "props", "csv_props"),
                 ("dockscore_combined_with_smiles_props_admet.csv", "admet", "csv_admet")],
        # Имена этих папок графиков дословно совпадают с именами CSV внутри
        # самой папки запуска — привязка однозначная, гадать не нужно.
        figs=[p("figures", "filtered",
                "dockscore_combined_with_smiles_props_shortlist_2026-09-11_18-27"),
              p("figures", "filtered",
                "dockscore_combined_with_smiles_props_like_reference_2026-09-11_18-28")],
    ),
    dict(
        stage="properties", run_id="2026-09-11_19-32-00",
        note="Дескрипторы второго круга",
        files=[(p("ML", "outputs", "dockscore_full_props.csv"), "props", "csv_props")],
    ),
    dict(
        stage="admet", run_id="2026-09-11_19-35-00",
        note="ADMET второго круга",
        files=[(p("ML", "outputs", "dockscore_full_admet.csv"), "admet", "csv_admet")],
    ),
    dict(
        stage="filter", run_id="2026-09-11_19-41-00", label="like-reference",
        note="Шортлист второго круга",
        files=[
            (p("ML", "outputs", "filtered",
               "dockscore_full_props_like_reference_2026-09-11_19-41.csv"),
             "shortlist", "csv_molecules"),
        ],
        figs=[p("figures", "filtered",
                "dockscore_full_props_like_reference_2026-09-11_19-41")],
    ),
    dict(
        stage="prepare_compounds", run_id="2026-09-11_19-51-00", label="shortlist3d",
        note="3D-конформеры отфильтрованного шортлиста",
        files=[
            (p("ML", "outputs", "filtered", "dockscore_full_like_reference_3D.sdf"),
             "sdf", "sdf_ligands"),
        ],
    ),
    dict(
        stage="properties", run_id="2026-09-11_22-11-00", label="reference",
        note="Дескрипторы референсных препаратов",
        files=[(p("ML", "outputs", "dockscore_ref_props.csv"), "props", "csv_props")],
    ),
    dict(
        stage="admet", run_id="2026-09-11_22-12-00", label="reference",
        note="ADMET референсных препаратов",
        files=[(p("ML", "outputs", "dockscore_ref_admet.csv"), "admet", "csv_admet")],
    ),
    dict(
        stage="filter", run_id="2026-09-11_22-14-00", label="reference",
        note="Отбор похожих на референсные препараты",
        files=[
            (p("ML", "outputs", "filtered",
               "dockscore_ref_props_like_reference_2026-09-11_22-14.csv"),
             "shortlist", "csv_molecules"),
        ],
        figs=[p("figures", "filtered",
                "dockscore_ref_props_like_reference_2026-09-11_22-14")],
    ),
    dict(
        stage="filter", run_id="2026-09-11_22-27-00", label="reference",
        note="Тот же отбор, повторный прогон через 13 минут",
        files=[
            (p("ML", "outputs", "filtered",
               "dockscore_ref_props_like_reference_2026-09-11_22-27.csv"),
             "shortlist", "csv_molecules"),
        ],
        figs=[p("figures", "filtered",
                "dockscore_ref_props_like_reference_2026-09-11_22-27")],
    ),
    dict(
        stage="reference_inhibitors", run_id="2026-09-11_22-30-00",
        note="Таблицы 23 известных ингибиторов по трём категориям",
        move_dir=p("ML", "outputs", "reference_inhibitors"),
        outputs=[("fda_ema/fda_ema.csv", "fda_ema", "csv_molecules"),
                 ("china_nmpa/china_nmpa.csv", "china_nmpa", "csv_molecules"),
                 ("failed/failed.csv", "failed", "csv_molecules")],
        figs=[p("figures", "reference_inhibitors")],
    ),
]

# Старые запуски докинга Docking/results/<дата> переезжают как есть, имя = run_id.
LEGACY_DOCK_RUNS = p("Docking", "results")

# Сюда попадает то, что не привязывается ко времени однозначно. Сейчас пусто:
# все семь папок графиков и все таблицы удалось соотнести с запусками по имени
# файла и времени изменения. Список оставлен как страховка для повторных
# прогонов, если в ML/outputs/ снова появится что-то безродное.
TO_ARCHIVE = []


def _tracked(path):
    """Отслеживается ли файл git — для него нужен git mv, иначе git увидит
    удаление плюс новый файл вместо переименования."""
    rel = os.path.relpath(path, REPO)
    r = subprocess.run(["git", "ls-files", "--error-unmatch", rel],
                       cwd=REPO, capture_output=True, text=True)
    return r.returncode == 0


def move(src, dst, manifest, apply):
    if not os.path.exists(src):
        return False
    manifest.append((os.path.relpath(src, REPO), os.path.relpath(dst, REPO)))
    if not apply:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(src) and _tracked(src):
        subprocess.run(["git", "mv", "-f", os.path.relpath(src, REPO),
                        os.path.relpath(dst, REPO)], cwd=REPO, check=True,
                       capture_output=True)
    else:
        shutil.move(src, dst)
    return True


def human(n):
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if n < 1024:
            return "%.0f %s" % (n, unit)
        n /= 1024.0
    return "%.1f ТБ" % n


def size_of(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _d, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true",
                    help="выполнить перенос (без флага — только показать)")
    args = ap.parse_args()
    apply = args.apply

    manifest = []
    moved_bytes = 0
    print("=" * 78)
    print("ПЕРЕНОС РЕЗУЛЬТАТОВ В runs/" + ("" if apply else "   [СУХОЙ ПРОГОН]"))
    print("=" * 78)

    for m in MIGRATIONS:
        stage, run_id = m["stage"], m["run_id"]
        target = os.path.join(paths.stage_dir(stage), run_id)
        if os.path.exists(target):
            print("\n  уже перенесено: %s/%s" % (stage, run_id))
            continue

        items = []
        if "move_dir" in m:
            src = m["move_dir"]
            if not os.path.exists(src):
                print("\n  нет источника: %s" % os.path.relpath(src, REPO))
                continue
            items.append((src, None, None))
        for entry in m.get("files", []):
            if os.path.exists(entry[0]):
                items.append(entry)
        if not items:
            print("\n  нечего переносить: %s/%s" % (stage, run_id))
            continue

        total = sum(size_of(i[0]) for i in items)
        moved_bytes += total
        print("\n  runs/%s/%s   (%s)" % (stage, run_id, human(total)))
        print("      %s" % m["note"])

        run = None
        if apply:
            run = core_runs.new_run(stage, run_id=run_id, label=m.get("label"),
                                    params={"migrated": True},
                                    created_at=run_id.replace("_", "T"))
            run.data["note"] = m["note"]
            run.data["status"] = "done"
            run.data["finished_at"] = run_id.replace("_", "T")
            run.save()

        if "move_dir" in m:
            src = m["move_dir"]
            print("      %-58s -> вся папка" % os.path.relpath(src, REPO))
            if apply:
                shutil.rmtree(target)           # new_run уже создал пустую
                shutil.move(src, target)
                run = core_runs.open_run(target)
                run.data.pop("legacy", None)   # паспорт появился, флаг неактуален
                run.data.update({"stage": stage, "run_id": run_id, "status": "done",
                                 "note": m["note"], "label": m.get("label") or "",
                                 "params": {"migrated": True},
                                 "created_at": run_id.replace("_", "T")})
                run.save()
                for rel, role, typ in m.get("outputs", []):
                    f = os.path.join(target, rel)
                    if os.path.exists(f):
                        run.add_output(role, f, type=typ)
            manifest.append((os.path.relpath(src, REPO), os.path.relpath(target, REPO)))
        else:
            for src, role, typ in items:
                dst = os.path.join(target, os.path.basename(src))
                print("      %-58s %s" % (os.path.relpath(src, REPO),
                                          ("[%s]" % role) if role else ""))
                if move(src, dst, manifest, apply) and apply and role:
                    run.add_output(role, dst, type=typ)

        figs = [f for f in m.get("figs", []) if os.path.exists(f)]
        for fig in figs:
            # Одна папка графиков -> просто figures/. Несколько -> раскладываем
            # по подпапкам с исходными именами, иначе вторая затёрла бы первую.
            dst = (os.path.join(target, "figures") if len(figs) == 1
                   else os.path.join(target, "figures", os.path.basename(fig)))
            n = len([x for x in os.listdir(fig) if x.endswith(".png")])
            print("      %-58s -> %s (%d PNG)"
                  % (os.path.relpath(fig, REPO),
                     os.path.relpath(dst, target).replace(os.sep, "/"), n))
            if apply:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(fig, dst)
                run.add_output("figures" if len(figs) == 1
                               else "figures_" + os.path.basename(fig)[:24],
                               dst, type="figures")
            manifest.append((os.path.relpath(fig, REPO),
                             os.path.relpath(dst, REPO)))

    # --- старые запуски докинга ---
    print("\n" + "-" * 78)
    print("  Старые запуски докинга Docking/results/<дата> -> runs/dock_cluster/")
    if os.path.isdir(LEGACY_DOCK_RUNS):
        for name in sorted(os.listdir(LEGACY_DOCK_RUNS)):
            src = os.path.join(LEGACY_DOCK_RUNS, name)
            if not (os.path.isdir(src) and core_runs.RUN_ID_RE.match(name)):
                continue
            dst = os.path.join(paths.stage_dir("dock_cluster"), name)
            if os.path.exists(dst):
                continue
            sz = size_of(src)
            moved_bytes += sz
            print("      %-40s (%s)" % (name, human(sz)))
            if apply:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(src, dst)
                run = core_runs.open_run(dst)
                run.data.pop("legacy", None)
                run.data.update({"stage": "dock_cluster", "run_id": name,
                                 "status": "done", "params": {"migrated": True},
                                 "created_at": name.replace("_", "T"),
                                 "note": "Запуск докинга, перенесён из Docking/results/"})
                run.save()
                ds = os.path.join(dst, "dockscore.csv")
                if os.path.exists(ds):
                    run.add_output("dockscore", ds, type="csv_dockscore")
            manifest.append((os.path.relpath(src, REPO), os.path.relpath(dst, REPO)))

    # --- архив ---
    print("\n" + "-" * 78)
    print("  В архив (происхождение по времени не восстанавливается):")
    for src in TO_ARCHIVE:
        if os.path.exists(src):
            dst = os.path.join(paths.ARCHIVE_ROOT, os.path.basename(src))
            print("      %s" % os.path.relpath(src, REPO))
            if apply:
                os.makedirs(paths.ARCHIVE_ROOT, exist_ok=True)
                shutil.move(src, dst)
            manifest.append((os.path.relpath(src, REPO), os.path.relpath(dst, REPO)))

    print("\n" + "=" * 78)
    print("Перемещений: %d, суммарно %s" % (len(manifest), human(moved_bytes)))
    if apply:
        os.makedirs(paths.RUNS_ROOT, exist_ok=True)
        mf = os.path.join(paths.RUNS_ROOT, "_migration.csv")
        with open(mf, "w", encoding="utf-8", newline="\n") as f:
            f.write("было,стало\n")
            for a, b in manifest:
                f.write('"%s","%s"\n' % (a, b))
        print("Манифест: %s" % os.path.relpath(mf, REPO))
        print("Откат: по манифесту в обратную сторону.")
    else:
        print("Это был сухой прогон. Чтобы выполнить: "
              "python tools/migrate_to_runs.py --apply")


if __name__ == "__main__":
    main()
