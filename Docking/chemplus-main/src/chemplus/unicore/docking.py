"""
Модуль для запуска молекулярного докинга на GRID кластере SKIF.

Предоставляет высокоуровневые функции для:
1. Запуска докинга на удаленном суперкомпьютере
2. Отслеживания статуса выполнения
3. Получения и обработки результатов

Основной workflow:
1. unicore_dock() - загрузить файлы, создать задачу, запустить на GRID
2. get_docking_results() - получить результаты по завершении (если sync=False)

Требуемые файлы:
- Файл молекул в SDF формате
- Белок-мишень в PDBQT и PDB форматах
- Конфиг-файл для AutoDock Vina

Результаты:
- dockscore.csv - таблица с энергиями связывания
- molname_docked.sdf.gz - докированные молекулы в сжатом формате

Пример использования:
    from chemplus.unicore import docking

    job_id_file = docking.unicore_dock(
        ucc_path="C:/ucc.bat",
        site_name="SKIF_GRID_CIS",
        server_executable="/path/to/python",
        server_work_dir="~/projects/docking",
        cpu_count=80,
        local_work_dir="results",
        local_receptor="receptor.pdbqt",
        local_pdb_receptor="receptor.pdb",
        local_config="config.txt",
        local_sdf="ligands.sdf",
        sync=False  # Асинхронно
    )
    # Позже получить результаты:
    docking.get_docking_results(ucc_path, job_id_file, "results")
"""

import os
import json
import time
import tempfile
import shutil
import subprocess
from datetime import datetime
from chemplus import unicore
from chemplus.vina.mpi_pool import heartbeat_path


def _read_job_args(job_id_file):
    """
    Разобрать --work_dir и --sdf/--ligs_dir из локального .job-файла (JSON,
    пишет UCC при `ucc run -a`) — общая часть для get_docking_results()/
    get_docking_progress()/get_scoring_progress()/get_heartbeat().

    Задачи докинга (chemplus.tasks.docking) несут `--sdf`; scoring-only задачи
    (chemplus.tasks.scoring, см. Docking/scoring_smoketest.py и возможный
    рестарт боевой задачи без повторного докинга) несут вместо него
    `--ligs_dir` (путь к уже готовому <sdf_name>_top_model) и вообще не имеют
    `--sdf` — раньше это падало с 'NoneType' object has no attribute 'strip'
    при первой же проверке прогресса такой задачи.

    `--run_label`, если есть, в приоритете над обоими - это явное имя
    результатов/heartbeat (chemplus.vina.dockscore.run_dockscore(sdf_name=...)),
    которое сервер использовал вместо вывода из --ligs_dir. Нужен именно
    scoring_smoketest.py: он переиспользует один и тот же --ligs_dir между
    независимыми прогонами (чтобы не гонять докинг заново), и без run_label
    все они делили бы одно имя heartbeat/лога - проверка прогресса нового
    прогона показывала бы застрявшие данные от предыдущего.

    sdf_name считается той же формулой, что и chemplus.vina.dockscore.
    run_dockscore(): --run_label как есть, иначе из --sdf - basename без
    расширения, иначе из --ligs_dir - basename пути до "_top_model".
    """
    with open(job_id_file, "r") as json_file:
        data = json.load(json_file)

    work_dir = None
    sdf = None
    ligs_dir = None
    run_label = None
    for i, arg in enumerate(data["Arguments"]):
        if arg == "--work_dir":
            work_dir = data["Arguments"][i + 1]
        if arg == "--sdf":
            sdf = data["Arguments"][i + 1]
        if arg == "--ligs_dir":
            ligs_dir = data["Arguments"][i + 1]
        if arg == "--run_label":
            run_label = data["Arguments"][i + 1]
    work_dir = work_dir.strip("'")

    if run_label is not None:
        sdf_name = run_label.strip("'")
    elif sdf is not None:
        sdf_name = os.path.basename(sdf.strip("'")).split(".")[0]
    elif ligs_dir is not None:
        sdf_name = os.path.basename(ligs_dir.strip("'").split("_top_model")[0])
    else:
        # Утилитарные задачи вроде chemplus.tasks.rename_scoring_dirs не несут
        # ни --sdf, ни --ligs_dir, ни --run_label - у них просто нет
        # "докинг/скоринг"-прогресса, который можно было бы посчитать. None
        # сигнализирует вызывающему коду пропустить sdf-специфичную часть
        # вместо падения на os.path.basename(None).
        sdf_name = None

    return data, work_dir, sdf_name


def _fetch_heartbeat(ucc_path, site, work_dir, sdf_name, timeout):
    """
    Общая часть get_docking_progress()/get_scoring_progress()/get_heartbeat() -
    скачать и разобрать heartbeat-файл задачи. Вынесена отдельно, чтобы обе
    функции прогресса считали его имя и разбор одинаково (см.
    chemplus.vina.mpi_pool.heartbeat_path).

    Возвращает (heartbeat: dict|None, timed_out: bool).
    """
    heartbeat = None
    timed_out = False
    heartbeat_server_path = unicore.get_correct_location(site, heartbeat_path(work_dir, sdf_name))
    tmp_dir = tempfile.mkdtemp(prefix="chemplus_heartbeat_")
    try:
        unicore.get_file(ucc_path, heartbeat_server_path, tmp_dir, timeout=timeout)
        local_heartbeat = os.path.join(tmp_dir, os.path.basename(heartbeat_server_path))
        if os.path.exists(local_heartbeat):
            with open(local_heartbeat, encoding="utf-8", errors="replace") as f:
                heartbeat = json.load(f)
            heartbeat["age_s"] = time.time() - heartbeat["timestamp"]
    except subprocess.TimeoutExpired:
        timed_out = True
    except Exception:
        pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return heartbeat, timed_out


def get_heartbeat(ucc_path, job_id_file, timeout=45):
    """
    Самостоятельный быстрый запрос heartbeat-файла задачи (без листинга
    директорий и без скачивания логов - в отличие от get_docking_progress()/
    get_scoring_progress()). Нужен, чтобы понять, в какой стадии сейчас задача
    (докинг/конвертация или один из 5 методов скоринга - см. "stage" в
    heartbeat), и вызвать только нужную из двух функций прогресса, а не обе
    сразу - см. print_progress() в check_results.py.

    Возвращает (heartbeat: dict|None, timed_out: bool) - как _fetch_heartbeat().
    """
    data, work_dir, sdf_name = _read_job_args(job_id_file)
    site = data["Site"]
    return _fetch_heartbeat(ucc_path, site, work_dir, sdf_name, timeout)


def get_docking_results(ucc_path, job_id_file, output_dir="."):
    """
    Получить результаты докинга с GRID кластера.

    Скачивает файлы результатов (dockscore.csv и sdf) после завершения задачи.
    Должна использоваться после unicore_dock(..., sync=False).

    Параметры:
        ucc_path (str): Путь к UNICORE Command Client (ucc.bat)
        job_id_file (str): Файл ID задачи (возвращается unicore_dock)
        output_dir (str): Локальная директория для сохранения результатов

    Возвращает:
        str: Статус задачи (если "exit code: 0" - успешно)

    Загружаемые файлы:
        - dockscore.csv: таблица энергий связывания
        - *_docked.sdf.gz: молекулы в позе с лучшей энергией
        - stdout/stderr логи выполнения задачи

    Пример:
        status = get_docking_results(ucc_path, job_id_file, "./results/")
        if "exit code: 0" in status:
            print("Докинг завершен успешно!")
    """
    status = unicore.get_job_status(ucc_path, job_id_file)
    if "exit code" not in status:
        return "Job status: " + status

    data, work_dir, sdf_name = _read_job_args(job_id_file)

    dockscore_file = work_dir + "/dockscore.csv"
    dockscore_file = unicore.get_correct_location(data["Site"], dockscore_file)
    try:
        # dockscore.csv может не существовать - например, для утилитарных задач
        # (chemplus.tasks.rename_scoring_dirs и т.п.), которые вообще не пишут
        # dockscore.csv, но всё равно проверяются этой же функцией через
        # Docking/check_results.py. Не даём отсутствию файла обрушить всю
        # функцию - stdout/stderr (ниже) всё равно самое важное для таких задач.
        unicore.get_file(ucc_path, dockscore_file, output_dir)
    except Exception:
        pass

    if sdf_name is not None:
        # У scoring-only задач (chemplus.tasks.scoring) нет своего "_docked.sdf.gz" -
        # докинг уже был посчитан раньше отдельной задачей. У утилитарных задач
        # (sdf_name=None - нет ни --sdf, ни --ligs_dir, ни --run_label) такого
        # файла и подавно нет - пропускаем целиком, а не гадаем по None.
        sdf_docked_file = work_dir + "/" + sdf_name + "_docked.sdf.gz"
        sdf_docked_file = unicore.get_correct_location(data["Site"], sdf_docked_file)
        try:
            unicore.get_file(ucc_path, sdf_docked_file, output_dir)
        except Exception:
            pass
    unicore.get_job_out(ucc_path, job_id_file, output_dir)
    return status


def get_docking_progress(ucc_path, job_id_file, log_tail_lines=15, timeout=45, heartbeat=None):
    """
    Прогресс докинга ДО завершения задачи — сколько молекул уже задокировано
    из скольких, плюс хвост лога. В отличие от get_docking_results(), не ждёт
    "exit code" в статусе: читает файлы прямо из рабочей директории задачи на
    кластере, а UNICORE отдаёт их независимо от того, завершилась задача или
    ещё выполняется (задача и хранилище — разные вещи в UNICORE).

    Как считается:
        MPI-докинг (chemplus.vina.docking_mpi) на каждую готовую молекулу
        дописывает строку в <sdf_name>_log.txt: "Processor N\t: SUCCESS/FAILED/
        ALREADY DONE - молекула, ...". Число таких строк в скачанном логе —
        числитель (done). Раньше числитель считался отдельным ls по папке
        <sdf_name>_docked/ — но там уже сотни файлов, и постатейный листинг
        такой директории через grid-хранилище на порядок медленнее, чем
        скачать один лог-файл, поэтому от него отказались.

        Знаменатель — количество файлов в <sdf_name>_pdbqt/ (единственное, что
        по-прежнему считается через ls, другого источника для него нет). Эта
        папка появляется только когда на кластере закончится начальная
        конвертация SDF -> PDBQT (первый этап sdf_dock(), см. chemplus.vina.
        docking) — то есть раньше самого докинга, но не сразу в момент отправки
        задачи. Она тоже может быть большой и потому медленной для ls.

    Параметры:
        ucc_path (str): Путь к UCC (UNICORE Command Client)
        job_id_file (str): Файл ID задачи (.job, тот же что для get_job_status)
        log_tail_lines (int): Сколько последних строк лога вернуть в log_tail
        timeout (float): Секунд на КАЖДЫЙ из запросов к кластеру (ls _pdbqt,
                        get-file лога, get-file heartbeat). ucc.bat иногда
                        отвечает медленно или не отвечает вовсе — без таймаута
                        subprocess.run висит бесконечно и вешает весь скрипт.
        heartbeat (dict|None): Уже скачанный heartbeat (см. get_heartbeat()) -
                        если передан, повторно не скачивается. Нужен
                        check_results.py, который сначала смотрит heartbeat,
                        чтобы решить, звать get_docking_progress() или
                        get_scoring_progress(), и не хочет скачивать его дважды.

    Возвращает:
        dict:
            done (int): Сколько молекул уже обработано (SUCCESS + FAILED +
                        ALREADY DONE по логу), 0 если лог ещё не создан или
                        недоступен
            total (int|None): Сколько молекул всего, None пока <sdf_name>_pdbqt/
                              ещё не появилась на сервере (идёт подготовка) или
                              если запрос не уложился в timeout
            log_tail (list[str]): Последние строки лога докинга, построчно.
                                  Пусто, если лог ещё не создан.
            timed_out (bool): True, если хотя бы один из двух запросов не
                             уложился в timeout — это значит "кластер сейчас не
                             отвечает", а не "докинг ещё не начался" (done/total
                             в этом случае могут быть занижены или отсутствовать).
            heartbeat (dict|None): Содержимое work_dir/heartbeat.txt (см.
                                   chemplus.vina.mpi_pool.write_heartbeat), если
                                   файл удалось скачать - "stage" (pdb2pdbqt/
                                   docking), "done"/"total" на момент записи,
                                   "age_s" (сколько секунд назад обновлялся -
                                   главный индикатор "жив ли процесс", в отличие
                                   от done/total из лога это обновляется даже
                                   если реального прогресса нет), опционально
                                   "error"/"finished". None, если heartbeat-файла
                                   ещё нет (старая задача без него) или скачать
                                   не удалось.

    Пример:
        p = get_docking_progress(ucc_path, job_id_file)
        if p["total"]:
            print(f"{p['done']}/{p['total']} ({100 * p['done'] / p['total']:.1f}%)")

    Каждый вызов — обращение к кластеру через ucc ls/get-file (сеть + авторизация),
    не годится для частого автоматического опроса — вызывай по требованию.
    """
    data, work_dir, sdf_name = _read_job_args(job_id_file)
    site = data["Site"]
    timed_out = False

    pdbqt_dir = unicore.get_correct_location(site, work_dir + "/" + sdf_name + "_pdbqt")
    try:
        listing = unicore.ls_dir(ucc_path, pdbqt_dir, timeout=timeout)
        total = sum(1 for line in listing.splitlines()
                   if line[:1] == "-" and line.rstrip().endswith(".pdbqt"))
    except subprocess.TimeoutExpired:
        timed_out = True
        total = None
    except Exception:
        total = None

    log_content = []
    log_server_path = unicore.get_correct_location(site, work_dir + "/" + sdf_name + "_log.txt")
    tmp_dir = tempfile.mkdtemp(prefix="chemplus_progress_")
    try:
        unicore.get_file(ucc_path, log_server_path, tmp_dir, timeout=timeout)
        local_log = os.path.join(tmp_dir, os.path.basename(log_server_path))
        if os.path.exists(local_log):
            with open(local_log, encoding="utf-8", errors="replace") as f:
                log_content = f.read().splitlines()
    except subprocess.TimeoutExpired:
        timed_out = True
    except Exception:
        pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Каждая обработанная молекула — ровно одна строка "Processor N\t: ...";
    # остальное в логе — заголовок запуска и разделители.
    done = sum(1 for line in log_content if line.strip().startswith("Processor"))
    log_tail = log_content[-log_tail_lines:]

    if heartbeat is None:
        heartbeat, hb_timed_out = _fetch_heartbeat(ucc_path, site, work_dir, sdf_name, timeout)
        timed_out = timed_out or hb_timed_out

    return {"done": done, "total": total, "log_tail": log_tail, "timed_out": timed_out, "heartbeat": heartbeat}


def get_scoring_progress(ucc_path, job_id_file, method=None, log_tail_lines=15, timeout=45, heartbeat=None):
    """
    Прогресс скоринга (NNScore2/RF-Score4/OnionNet2/PLANET/PIGNet2) - аналог
    get_docking_progress(), но для стадии ПОСЛЕ докинга (chemplus.vina.
    dockscore.run_dockscore(), см. chemplus.vina.scoring_mpi). Без этой функции
    check_results.py показывал бы застывший на моменте завершения докинга лог,
    хотя задача уже часами считает скоринг — именно так и выглядела "зависшая"
    задача при разборе (лог докинга не менялся, а реальный прогресс шёл в
    file'ах скоринга, которые никто раньше не проверял программно).

    Как считается:
        Числитель — как и в докинге, число строк "Processor N\t: ..." в логе
        НУЖНОГО метода (<sdf_name>_<method>_log.txt, пишет chemplus.vina.
        scoring_mpi). Знаменатель — количество файлов в <sdf_name>_top_model/
        (тот же набор молекул кормит все 5 методов скоринга — не нужно 5
        отдельных ls на одно и то же).

        Какой метод проверять, если не передан явно (method=None) — берётся
        из текущего "stage" в heartbeat ("scoring:planet" -> "planet"); если
        heartbeat недоступен или стадия ещё не скоринговая — по умолчанию
        "nn2" (первый метод в цепочке).

    Параметры:
        ucc_path, job_id_file, log_tail_lines, timeout — как у
                        get_docking_progress().
        method (str|None): Какой из 5 методов проверять явно (nn2/rf4/onion/
                        planet/pignet2). None — определить по heartbeat.
        heartbeat (dict|None): Уже скачанный heartbeat — см. get_docking_progress().

    Возвращает:
        dict с теми же ключами, что get_docking_progress() (done, total,
        log_tail, timed_out, heartbeat), плюс "method" — какой метод в итоге
        проверялся.
    """
    data, work_dir, sdf_name = _read_job_args(job_id_file)
    site = data["Site"]
    timed_out = False

    if heartbeat is None:
        heartbeat, hb_timed_out = _fetch_heartbeat(ucc_path, site, work_dir, sdf_name, timeout)
        timed_out = timed_out or hb_timed_out

    if method is None:
        stage = heartbeat.get("stage") if heartbeat else None
        method = stage.split(":", 1)[1] if stage and stage.startswith("scoring:") else "nn2"

    total = None
    top_model_dir = unicore.get_correct_location(site, work_dir + "/" + sdf_name + "_top_model")
    try:
        listing = unicore.ls_dir(ucc_path, top_model_dir, timeout=timeout)
        total = sum(1 for line in listing.splitlines()
                   if line[:1] == "-" and line.rstrip().endswith(".pdbqt"))
    except subprocess.TimeoutExpired:
        timed_out = True
    except Exception:
        pass

    log_content = []
    log_server_path = unicore.get_correct_location(site, work_dir + "/" + sdf_name + "_" + method + "_log.txt")
    tmp_dir = tempfile.mkdtemp(prefix="chemplus_progress_")
    try:
        unicore.get_file(ucc_path, log_server_path, tmp_dir, timeout=timeout)
        local_log = os.path.join(tmp_dir, os.path.basename(log_server_path))
        if os.path.exists(local_log):
            with open(local_log, encoding="utf-8", errors="replace") as f:
                log_content = f.read().splitlines()
    except subprocess.TimeoutExpired:
        timed_out = True
    except Exception:
        pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    done = sum(1 for line in log_content if line.strip().startswith("Processor"))
    log_tail = log_content[-log_tail_lines:]

    return {"method": method, "done": done, "total": total, "log_tail": log_tail,
            "timed_out": timed_out, "heartbeat": heartbeat}


def unicore_dock(ucc_path, site_name, server_executable, server_work_dir, cpu_count,
                 local_work_dir, local_receptor, local_pdb_receptor, local_config, local_sdf, sync=True, serial=False, rewrite=True,
                 pythonpath=None):
    """
    Запустить молекулярный докинг на GRID кластере SKIF.

    Основная функция для запуска полного цикла докинга на суперкомпьютере.
    Автоматически:
    1. Создает рабочую директорию на сервере
    2. Загружает все необходимые файлы
    3. Рассчитывает оптимальное распределение вычислительных ресурсов
    4. Создает конфиг задачи для кластера
    5. Запускает задачу
    6. Получает результаты (если sync=True)

    Параметры:
        ucc_path (str): Полный путь к UNICORE Command Client (уcc.bat)
                       Пример: "C:/Users/USER/software/ucc-1.3.1/bin/ucc.bat"

        site_name (str): Название GRID сайта
                        "SKIF_GRID_CIS" - кластер SKIF Grid CIS (40 CPU/узел)
                        "SKIF_GEO" - кластер SKIF GEO (36 CPU/узел)

        server_executable (str): Абсолютный путь к Python интерпретатору на сервере
                                Пример: "/share/bio/data/miniconda3/envs/chem/bin/python"

        server_work_dir (str): Рабочая директория на сервере (будет создана автоматически)
                              Пример: "~/projects/my_docking_project"

        cpu_count (int): Требуемое количество CPU ядер
                        Автоматически вычисляется оптимальное распределение
                        Примеры: 40, 80, 120

        local_work_dir (str): Локальная директория для сохранения файла ID задачи
                             Пример: "C:/docking_results"

        local_receptor (str): Путь к локальному файлу рецептора в PDBQT формате
                             Пример: "receptor.pdbqt"

        local_pdb_receptor (str): Путь к локальному файлу рецептора в PDB формате
                                 Пример: "receptor.pdb"

        local_config (str): Путь к конфиг-файлу AutoDock Vina
                           Пример: "config.txt"
                           Файл должен содержать:
                               receptor = /path/to/receptor.pdbqt
                               center_x = 10.5
                               center_y = 20.3
                               center_z = 15.8
                               size_x = 20
                               size_y = 20
                               size_z = 20

        local_sdf (str): Путь к файлу молекул в SDF формате
                        Пример: "ligands.sdf"

        sync (bool): Режим выполнения
                    True - ждать завершения (синхронно)
                    False - вернуть сразу (асинхронно, нужно проверить статус позже)
                    По умолчанию True

        serial (bool): Режим параллелизма
                      True - последовательный (обычно не используется)
                      False - параллельный с MPI (рекомендуется)
                      По умолчанию False

        rewrite (bool): Перезаписывать результаты если они уже существуют
                       По умолчанию True

        pythonpath (str): Абсолютный путь на сервере, который встанет в PYTHONPATH
                         задачи. Нужен, чтобы своя копия chemplus перекрыла общую
                         в /share/bio/data/chemplus. Раскрытие "~" не работает —
                         путь должен быть абсолютным.
                         Пример: "/home/USERNAME/projects/docking/chemplus_local"
                         По умолчанию None (переменная не задаётся)

    Возвращает:
        Если sync=True:
            None (результаты скачаны автоматически)

        Если sync=False:
            str: Путь к файлу ID задачи (например, "receptor_config_ligands_2024-01-15_10-30-45_docking.u")
                 Используется для проверки статуса:
                    status = unicore.get_job_status(ucc_path, job_id_file)

    Автоматическое распределение ресурсов:
        SKIF_GRID_CIS (40 CPU/узел):
            cpu_count=80  → 2 узла × 40 CPU = 93 GB памяти на узел
            cpu_count=40  → 1 узел × 40 CPU = 93 GB памяти на узел
            cpu_count=120 → 3 узла × 40 CPU = 93 GB памяти на узел

    Пример использования:
        # Синхронный запуск (ждать результатов)
        docking.unicore_dock(
            ucc_path="C:/ucc.bat",
            site_name="SKIF_GRID_CIS",
            server_executable="/share/bio/data/miniconda3/envs/chem/bin/python",
            server_work_dir="~/projects/drug_discovery",
            cpu_count=80,
            local_work_dir="./results",
            local_receptor="receptor.pdbqt",
            local_pdb_receptor="receptor.pdb",
            local_config="config.txt",
            local_sdf="compounds.sdf",
            sync=True
        )

        # Асинхронный запуск (не ждать)
        job_id = docking.unicore_dock(
            # ... же параметры ...
            sync=False
        )
        # Позже проверить статус:
        from chemplus import unicore
        status = unicore.get_job_status(ucc_path, job_id)
        if "exit code: 0" in status:
            docking.get_docking_results(ucc_path, job_id, "./results")

    Требуемые установки на сервере:
        - ChemPlus пакет с модулями chemplus.vina и chemplus.tasks
        - AutoDock Vina
        - MGLTools для преобразования PDB → PDBQT
        - Python 3.9+

    Вызывает исключение если:
        - Файлы не найдены
        - Недостаточно ресурсов на кластере
        - Ошибка подключения к GRID
    """
    server_work_dir_orig = server_work_dir
    server_work_dir = unicore.get_correct_location(site_name, server_work_dir)
    unicore.create_dir(ucc_path, server_work_dir)
    unicore.put_file(ucc_path, local_sdf, server_work_dir)
    unicore.put_file(ucc_path, local_receptor, server_work_dir)
    unicore.put_file(ucc_path, local_pdb_receptor, server_work_dir)
    unicore.put_file(ucc_path, local_config, server_work_dir)
    time.sleep(5)
    
    receptor_name = os.path.basename(local_receptor).split(".")[0]
    config_name = os.path.basename(local_config).split(".")[0]
    sdf_name = os.path.basename(local_sdf).split(".")[0]
    
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    job_file_name = receptor_name + "_" + config_name + "_" + sdf_name + "_" + current_time + "_docking.u"
    job_file_path = local_work_dir + os.sep + job_file_name

    if site_name == "SKIF_GEO":
        nodes = cpu_count // 36 + (cpu_count % 36 > 0)
        cpus_per_node = cpu_count // nodes
        memory = 185 * (cpus_per_node / 36)
    elif site_name == "SKIF_GRID_CIS":
        nodes = cpu_count // 40 + (cpu_count % 40 > 0)
        cpus_per_node = cpu_count // nodes
        memory = 93 * (cpus_per_node / 40)
    
    # Derive work_dir for job arguments from original server path
    if server_work_dir_orig.startswith("~"):
        work_dir = server_work_dir_orig
    elif server_work_dir_orig.startswith("/home/"):
        work_dir = "~" + server_work_dir_orig[server_work_dir_orig.index("/", 6):]
    else:
        work_dir = "~" + server_work_dir_orig
    server_receptor = "'" + work_dir + "/" + os.path.basename(local_receptor) + "'"
    server_config = "'" + work_dir + "/" + os.path.basename(local_config) + "'"
    server_sdf = "'" + work_dir + "/" + os.path.basename(local_sdf) + "'"
    
    work_dir = "'" + work_dir + "'"
    args = ["-m", "chemplus.tasks.docking", "--work_dir", work_dir, "--receptor", server_receptor, 
            "--config", server_config, "--sdf", server_sdf, "--cpu_count", cpu_count]
    if serial:
        args += ["--serial"]
    if rewrite:
        args += ["--rewrite"]
    env_vars = ["PYTHONPATH=" + pythonpath] if pythonpath else None
    unicore.create_job_file(job_file_path, server_executable, arguments_list=args, memory=memory,
                        nodes=nodes, cpus_per_node=cpus_per_node, run_time=800, environment_vars=env_vars)
    
    if sync:
        unicore.run_sync(ucc_path, site_name, job_file_path, local_work_dir)
        get_docking_results(ucc_path, local_work_dir, local_receptor, local_config, local_sdf, server_work_dir)
    else:
        return unicore.run_async(ucc_path, site_name, job_file_path, local_work_dir)
    