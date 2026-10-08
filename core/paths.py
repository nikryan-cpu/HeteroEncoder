"""
Единственное место, где задан корень репозитория и общие папки.

До этого модуля корень вычислялся в трёх несогласованных местах: ML/config.py
звал его PROJECT_DIR и имел в виду ML/, Docking/settings.py звал его так же, но
имел в виду корень репозитория, а Screening/*.py выводил его из __file__ заново
в четырёх файлах. Отсюда правило: корень живёт здесь, остальные config-модули
импортируют его отсюда и добавляют только своё.
"""

import os

# core/ лежит в корне репозитория, поэтому корень — уровень выше.
CORE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(CORE_DIR)

# --- верхнеуровневые части проекта ---
ML_DIR = os.path.join(REPO_ROOT, "ML")
SCREENING_DIR = os.path.join(REPO_ROOT, "Screening")
DOCKING_DIR = os.path.join(REPO_ROOT, "Docking")
MD_DIR = os.path.join(REPO_ROOT, "MD")
GUI_DIR = os.path.join(REPO_ROOT, "gui")

# --- результаты: одна папка на запуск, сгруппированы по стадии ---
# runs/<стадия>/<ГГГГ-ММ-ДД_ЧЧ-ММ-СС>[_метка]/
RUNS_ROOT = os.path.join(REPO_ROOT, "runs")
# Сюда уходит то, что при миграции не удалось однозначно привязать к запуску.
ARCHIVE_ROOT = os.path.join(RUNS_ROOT, "_archive")
# Служебный вывод разовых проверок (MGLTools-проба, smoke-тесты). Живёт вне
# runs/<стадия>/, потому что это не запуск пайплайна и попадать в граф не должно.
SCRATCH_ROOT = os.path.join(RUNS_ROOT, "_scratch")

# Папки запусков ДО реорганизации — их продолжают читать check_results.py и
# GET /api/docking/runs, чтобы старые задачи не потерялись.
LEGACY_RUN_ROOTS = (
    os.path.join(DOCKING_DIR, "results"),
)


# Стадии пайплайна. Имя стадии = имя подпапки в runs/ и id ноды в GUI —
# держать их одинаковыми специально, чтобы по пути файла было видно, какая
# нода графа его сделала.
STAGES = (
    # ML
    "preprocess", "train", "rl", "generate",
    # подготовка к докингу
    "prepare_target", "prepare_compounds",
    # докинг
    "dock_cluster", "dock_local", "collect",
    # скрининг
    "aggregate", "properties", "admet", "filter",
    "reference_inhibitors", "known_compounds", "plots",
    # молекулярная динамика
    "md_poses", "md_run", "md_analyze",
    # служебное
    "maintenance",
)


def stage_dir(stage):
    """runs/<стадия>/ — создаётся по требованию, не при импорте."""
    if stage not in STAGES:
        raise ValueError(
            f"Неизвестная стадия: {stage!r}. Известные: {', '.join(STAGES)}. "
            f"Новую стадию нужно добавить в core/paths.py::STAGES.")
    return os.path.join(RUNS_ROOT, stage)
