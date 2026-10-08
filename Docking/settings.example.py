"""
Шаблон settings.py — скопируй этот файл в settings.py и впиши свои значения.

settings.py в .gitignore (личный логин на кластере и локальный путь к UCC),
поэтому в репозитории лежит только этот шаблон с плейсхолдерами.

Единственное место, где задаются параметры докинга на кластере.

Все скрипты (MyDocking.py, check_results.py, tools/sync_cluster.py) читают
настройки отсюда, поэтому смена кластера — правка одной строки SITE_NAME,
а не поиск по файлам.

Пути привязаны к расположению этого файла, а не к текущей директории,
поэтому скрипты запускаются из любого места.
"""

import os
import sys

# ============================================================
# КЛАСТЕР
# ============================================================
# Путь к ucc.bat (клиент UNICORE), см. Docking/README.md — раздел установки UCC.
UCC_PATH = r"C:\Path\To\ucc-1.3.1-all\ucc-1.3.1\bin\ucc.bat"

# "SKIF_GRID_CIS" (40 CPU/узел) или "SKIF_GEO" (36 CPU/узел).
# Это РАЗНЫЕ машины с РАЗНЫМИ файловыми системами: после смены сайта
# нужно заново прогнать tools/sync_cluster.py — код там не появится сам.
SITE_NAME = "SKIF_GRID_CIS"

# Твой логин на кластере.
CLUSTER_USER = "USERNAME"
SERVER_EXECUTABLE = "/share/bio/data/miniconda3/envs/chem/bin/python"
SERVER_WORK_DIR = "~/projects/docking"
CPU_COUNT = 200

# Сколько CPU на узел даёт каждый сайт — отсюда считается число узлов.
CPUS_PER_NODE = {"SKIF_GRID_CIS": 40, "SKIF_GEO": 36}

# Для MyDocking_parallel.py: докинг одновременно на нескольких сайтах.
# LOCAL_SDF делится между записями пропорционально cpu_count (взвешенным
# round-robin, см. tools/split_sdf.py) — свой job и свои dockscore.csv/
# *_docked.sdf.gz на каждый сайт, в отдельной подпапке текущего запуска.
# Перед первым использованием нового сайта: python tools/sync_cluster.py --site ИМЯ
PARALLEL_SITES = [
    {"site_name": "SKIF_GRID_CIS", "cpu_count": 200},
    {"site_name": "SKIF_GEO", "cpu_count": 200},
]

# ============================================================
# ЛОКАЛЬНЫЕ ПУТИ
# ============================================================
DOCKING_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(DOCKING_DIR)

# Корень репозитория и папки запусков — из core/paths.py, а не заново отсюда.
# Внимание на ловушку: PROJECT_DIR ЗДЕСЬ означает корень репозитория, а
# PROJECT_DIR в ML/config.py означает саму ML/. Раньше это был самый вероятный
# источник ошибок в новом коде; теперь общий корень один и лежит в core.paths.
sys.path.insert(0, PROJECT_DIR)
from core import paths as _paths  # noqa: E402
PROTEIN_DIR = os.path.join(DOCKING_DIR, "chemnotes-main", "1. Protein processing", "prepared_protein")

# Запуски докинга лежат в общей папке результатов проекта, рядом с запусками
# остальных стадий: runs/dock_cluster/<ГГГГ-ММ-ДД_ЧЧ-ММ-СС>/. Старые папки
# Docking/results/<дата> продолжают читаться (core/paths.py: LEGACY_RUN_ROOTS),
# поэтому уже посчитанные запуски не теряются.
LOCAL_WORK_DIR = _paths.stage_dir("dock_cluster")

# Вывод служебной задачи-проверки MGLTools. Лежит ВНЕ папок запусков: это не
# запуск пайплайна, в граф попадать не должен, а UCC называет файлы по UUID
# задачи, и в общей папке они копились бы с каждым запуском.
PROBE_DIR = os.path.join(_paths.SCRATCH_ROOT, "probe")

# Сколько последних запусков хранить ПОЛНОСТЬЮ. У более старых удаляется только
# служебный вывод UCC (.properties/.stdout/.u) — dockscore.csv, *_docked.sdf.gz,
# .stderr и .job не трогаются никогда.
# Раньше здесь стояло то же обещание, но prune_old_runs сносил папку целиком
# через shutil.rmtree, то есть вместе с результатами. Теперь обещание правдиво,
# см. core/runs.py: PRUNABLE_SUFFIXES.
KEEP_RUNS = 5
LOCAL_RECEPTOR = os.path.join(PROTEIN_DIR, "3WZD_cleaned.pdbqt")
LOCAL_PDB_RECEPTOR = os.path.join(PROTEIN_DIR, "3WZD_cleaned.pdb")
LOCAL_CONFIG = os.path.join(PROTEIN_DIR, "config.txt")
# Лиганды приезжают из подготовки соединений: берётся SDF последнего запуска
# runs/prepare_compounds/. Раньше здесь стоял жёстко вписанный путь, и он
# разъехался с реальностью — указывал внутрь вендоренного дерева нотбуков
# chemnotes-main, хотя и комментарий рядом, и settings.example.py обещали
# ML/outputs/. Теперь путь не может устареть.
# Чтобы взять конкретный файл вместо последнего — пропиши его здесь строкой.
from core import runs as _runs  # noqa: E402
LOCAL_SDF = _runs.latest_output("prepare_compounds", role="sdf") or ""

# Источник истины для правок и генерируемая из него копия для кластера.
CHEMPLUS_SRC = os.path.join(DOCKING_DIR, "chemplus-main", "src", "chemplus")
CHEMPLUS_LOCAL = os.path.join(DOCKING_DIR, "chemplus_local")

# ============================================================
# ПРОИЗВОДНЫЕ ЗНАЧЕНИЯ — считаются из SITE_NAME, руками не менять
# ============================================================
SERVER_HOME = "/home/" + CLUSTER_USER
SERVER_DOCK_DIR = SERVER_HOME + "/projects/docking"


def server_run_dir(run_id, site_name=None):
    """Папка ЗАПУСКА на кластере: ~/projects/docking/runs/<run_id>[_<САЙТ>].

    Ради этого затевался пункт 1. Раньше server_work_dir был один на все
    запуски (SERVER_WORK_DIR), и chemplus.vina.dockscore писал туда
    dockscore.csv (строка 566), а также папки <sdf>_pdbqt/, <sdf>_docked/,
    <sdf>_top_model/ и <sdf>_<метод>_results/ каждой скоринг-функции
    (строки 466-470). Два запуска на одном сайте затирали друг друга.

    Менять chemplus не нужно: unicore_dock уже принимает server_work_dir
    параметром, а _read_job_args восстанавливает --work_dir из .job-файла,
    поэтому скачивание, прогресс и heartbeat продолжают находить свои файлы
    сами. Суффикс сайта нужен для параллельного докинга: у SKIF_GRID_CIS и
    SKIF_GEO разные ФС, но имя папки удобнее держать говорящим.
    """
    name = run_id if site_name is None else "{}_{}".format(run_id, site_name)
    return SERVER_WORK_DIR.rstrip("/") + "/runs/" + name

# Куда tools/sync_cluster.py заливает chemplus_local.
SERVER_CHEMPLUS_URL = f"u6://{SITE_NAME}/Home/projects/docking/chemplus_local"

# PYTHONPATH задачи: перекрывает общий chemplus в /share/bio/data/chemplus.
# Абсолютный путь обязателен — "~" в переменной окружения не раскрывается.
SERVER_PYTHONPATH = SERVER_DOCK_DIR + "/chemplus_local"


def resources_for(cpu_count=CPU_COUNT, site_name=SITE_NAME):
    """Возвращает (nodes, cpus_per_node) — та же арифметика, что в unicore_dock."""
    per_node = CPUS_PER_NODE.get(site_name, 40)
    nodes = cpu_count // per_node + (cpu_count % per_node > 0)
    return nodes, cpu_count // nodes
