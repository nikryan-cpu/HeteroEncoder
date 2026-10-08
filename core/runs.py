"""
Один запуск — одна папка.

Обобщение того, что раньше умел только докинг (Docking/docking_common.py:
new_run_dir/list_run_dirs/prune_old_runs), на все стадии пайплайна: генерацию,
подготовку лигандов, докинг, агрегацию, дескрипторы, ADMET, фильтрацию,
референсные препараты и молекулярную динамику.

Зачем. Раньше Screening/*.py по умолчанию писал результат РЯДОМ СО ВХОДОМ
(<input>_props.csv), поэтому результаты скрининга оседали внутри папки запуска
докинга — той самой, которую потом сносил prune_old_runs. А ML/outputs/ копил
вперемешку генерацию, подготовку лигандов, докинг-производные таблицы и
шортлисты фильтрации. Теперь у каждого запуска своя папка, а рядом с файлами
лежит run.json: чем, из чего и с какими параметрами они получены.

Структура:

    runs/<стадия>/<ГГГГ-ММ-ДД_ЧЧ-ММ-СС>[_метка]/
        run.json      # паспорт запуска
        ...           # сами файлы, плоско — так их кладут и chemplus, и UCC

Плоско, а не в подпапку outputs/, намеренно: chemplus.unicore.docking.
get_docking_results скачивает dockscore.csv, *_docked.sdf.gz и вывод UCC в одну
директорию, и раскладывать их потом по подпапкам значило бы либо править
chemplus, либо перекладывать файлы после скачивания. Вместо этого важные файлы
перечислены в run.json["outputs"] — граф в GUI читает пути оттуда, а не
угадывает по имени папки.
"""

import atexit
import json
import os
import platform
import re
import shutil
import sys
import time
from datetime import datetime

from core import paths

SCHEMA_VERSION = 1
RUN_JSON = "run.json"

# Реестр запусков, созданных ЭТИМ процессом и ещё не закрытых finish().
# Каждая стадия (gui/runner.py, Screening/*.py, Docking/prepare_reference_
# ligands.py и т.д.) заводит run через new_run() и обязана сама вызвать
# finish() на успешном пути — но раньше при исключении ПОСЕРЕДИНЕ работы
# run.json навсегда оставался в status:"running" (так и нашли: у
# run_dock_local в gui/runner.py, тем же классом бага, что раньше был у
# plot_results.py). Патчить try/except в каждой из полутора десятков функций
# по отдельности означало бы дублировать одну и ту же обвязку везде и
# неизбежно забыть её в следующей новой стадии. Вместо этого — один
# atexit-хук здесь: при любом завершении процесса (штатном или через
# необработанное исключение) закрывает всё, что осталось "running", статусом
# "error". Работает одинаково для стадии в gui/runner.py, для стадии внутри
# gui/pipeline_runner.py и для прямого запуска скрипта из командной строки —
# везде это один и тот же процесс Python, один и тот же интерпретатор.
_OPEN_RUNS = {}


def _atexit_finish_open():
    for run in list(_OPEN_RUNS.values()):
        if run.data.get("status") == "running":
            try:
                run.finish("error", error="процесс завершился, не закрыв запуск "
                                          "(необработанное исключение или аварийный выход)")
            except Exception:
                pass  # best effort — не мешаем самому завершению процесса


atexit.register(_atexit_finish_open)

# ГГГГ-ММ-ДД_ЧЧ-ММ-СС с необязательной меткой через подчёркивание.
# Старые папки докинга (без метки) подходят под тот же шаблон — специально,
# чтобы Docking/results/<дата> продолжали читаться как обычные запуски.
RUN_ID_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:_[A-Za-z0-9][A-Za-z0-9_-]{0,31})?$")
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")

# Что prune_runs имеет право удалять. Список намеренно короткий и составлен из
# того, что UCC создаёт заново при каждом запуске и что ничем не читается:
#   .properties — метаданные задачи от сервера
#   .stdout     — пустой либо дублирует лог
#   .u          — JSON описания задачи, пересобирается из settings.py
# Всё остальное (dockscore.csv, *_docked.sdf.gz, .stderr, .job, run.json)
# НЕ удаляется никогда. Раньше prune_old_runs сносил папку целиком через
# shutil.rmtree, хотя и комментарий в Docking/settings.py, и Docking/README.md
# обещали обратное — это и была потеря данных.
PRUNABLE_SUFFIXES = (".properties", ".stdout", ".u")


def _now():
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def atomic_write_json(path, data, attempts=12, delay=0.08):
    """Пишем в .tmp и подменяем os.replace, чтобы читатель никогда не увидел
    файл записанным наполовину.

    Повторы нужны из-за Windows: там os.replace падает с WinError 5/32
    («файл занят другим процессом»), если в этот самый момент кто-то держит
    файл открытым на чтение. А читают тут постоянно — интерфейс опрашивает
    состояние задач и конвейеров раз в две секунды, и без повторов считающийся
    конвейер мог умереть просто оттого, что на него смотрят. На Linux/macOS
    os.replace атомарен и первая попытка всегда проходит.
    """
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    last = None
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:      # WinError 5 / 32
            last = e
            time.sleep(delay * (i + 1))
    raise last


# Старое имя — на него ссылается код внутри модуля.
_atomic_write_json = atomic_write_json


def _empty(run_id, stage, label):
    return {
        "schema": SCHEMA_VERSION,
        "run_id": run_id,
        "stage": stage,
        "label": label or "",
        "status": "running",
        "created_at": _now(),
        "finished_at": None,
        "error": None,
        "tool": {
            "entry": os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "",
            "python": platform.python_version(),
            "host": platform.node(),
        },
        "gui_job_id": None,
        "params": {},
        "inputs": [],
        "outputs": [],
        "parents": [],
        "metrics": {},
        "cluster": None,
        "keep": False,
    }


class Run:
    """Папка запуска плюс её run.json. Каждое изменение сразу пишется на диск,
    чтобы аварийно оборванный запуск всё равно оставил осмысленный паспорт."""

    def __init__(self, directory, data):
        self.dir = directory
        self.data = data

    @property
    def id(self):
        return self.data["run_id"]

    @property
    def stage(self):
        return self.data["stage"]

    @property
    def status(self):
        return self.data["status"]

    @property
    def json_path(self):
        return os.path.join(self.dir, RUN_JSON)

    def path(self, *parts):
        """Путь к ФАЙЛУ внутри папки запуска — создаётся только его родитель,
        сам файл создаст вызывающий (to_csv/savefig/...).

        Для однокомпонентного вызова вроде path("figures") родитель — это
        сама папка запуска (она уже есть), а не "figures/". Дважды ловили
        именно на этом: ML/src/analysis.py и gui/runner.py::
        run_reference_inhibitors передавали результат прямо в plt.savefig()
        без создания подпапки, и она падала на FileNotFoundError. Если нужна
        именно ПОДПАПКА (а не путь к файлу в ней) — see subdir().
        """
        p = os.path.join(self.dir, *parts)
        parent = os.path.dirname(p)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return p

    def subdir(self, *parts):
        """Путь к ПОДПАПКЕ внутри папки запуска — в отличие от path(),
        создаётся сама эта папка, а не только её родитель. Нужен ровно
        тогда, когда результат кладётся в директорию через сторонний код
        (plt.savefig(os.path.join(dir, name)), не через сам Run) и
        рассчитывать на case-by-case makedirs внутри вызываемой функции
        нельзя — так один вызывающий (filter_candidates.py, через
        plot_results.plot_all(), которая делает makedirs сама) работал, а
        другой (reference_inhibitors) с виду идентичным кодом падал.
        """
        p = os.path.join(self.dir, *parts)
        os.makedirs(p, exist_ok=True)
        return p

    def rel(self, path):
        """Путь относительно папки запуска — так он и хранится в run.json,
        чтобы папку можно было перенести или переименовать."""
        try:
            return os.path.relpath(path, self.dir).replace(os.sep, "/")
        except ValueError:      # другой диск
            return str(path)

    def save(self):
        _atomic_write_json(self.json_path, self.data)
        return self

    def set_params(self, params):
        self.data["params"] = dict(params or {})
        return self.save()

    def add_input(self, role, path, from_run=None):
        self.data["inputs"].append({
            "role": role,
            "path": str(path),
            "run": from_run,
            "bytes": os.path.getsize(path) if path and os.path.exists(path) else None,
        })
        if from_run and from_run not in self.data["parents"]:
            self.data["parents"].append(from_run)
        return self.save()

    def add_output(self, role, path, type=None, **meta):
        """Регистрирует файл как выход запуска. Именно этот список читает граф
        в GUI, когда соединяет выход одной ноды со входом другой, и именно он
        защищён от prune_runs."""
        entry = {
            "role": role,
            "path": self.rel(path),
            "abspath": str(path),
            "type": type,
            "bytes": os.path.getsize(path) if path and os.path.exists(path) else None,
        }
        entry.update(meta)
        self.data["outputs"] = [o for o in self.data["outputs"] if o["role"] != role]
        self.data["outputs"].append(entry)
        return self.save()

    def set_cluster(self, **kwargs):
        """Куда ушла задача: сайт, серверная папка запуска, .job-файл, CPU.
        server_work_dir здесь — то, ради чего затевался пункт 1: он у каждого
        запуска свой, иначе задачи затирают друг друга на кластере."""
        self.data["cluster"] = {**(self.data["cluster"] or {}), **kwargs}
        return self.save()

    def set_metrics(self, **kwargs):
        self.data["metrics"].update(kwargs)
        return self.save()

    def keep(self, value=True):
        """Пометить запуск неприкосновенным для уборки."""
        self.data["keep"] = bool(value)
        return self.save()

    def finish(self, status="done", error=None):
        self.data["status"] = status
        self.data["error"] = str(error) if error else None
        self.data["finished_at"] = _now()
        _OPEN_RUNS.pop(id(self), None)
        return self.save()

    def output(self, role):
        """Абсолютный путь к выходу по роли, либо None."""
        for o in self.data["outputs"]:
            if o["role"] == role:
                p = os.path.join(self.dir, o["path"])
                return p if os.path.exists(p) else o.get("abspath")
        return None

    def __repr__(self):
        return "<Run {}/{} {}>".format(self.stage, self.id, self.status)


def new_run(stage, params=None, label=None, gui_job_id=None, inputs=None,
            run_id=None, created_at=None):
    """Создаёт runs/<стадия>/<ГГГГ-ММ-ДД_ЧЧ-ММ-СС>[_метка]/ и пишет run.json.

    run_id и created_at задаются только при переносе СТАРЫХ данных
    (tools/migrate_to_runs.py): у файлов, посчитанных в августе, дата запуска
    должна остаться августовской, иначе вся история схлопнется в день переезда.
    В обычном коде их не передают — время берётся текущее.
    """
    base = paths.stage_dir(stage)
    os.makedirs(base, exist_ok=True)

    if run_id is not None:
        if not RUN_ID_RE.match(run_id):
            raise ValueError(
                "run_id {!r} не подходит под ГГГГ-ММ-ДД_ЧЧ-ММ-СС[_метка]".format(run_id))
        directory = os.path.join(base, run_id)
        if os.path.exists(directory):
            raise ValueError("Запуск уже существует: {}/{}".format(stage, run_id))
        os.makedirs(directory)
        run = Run(directory, _empty(run_id, stage, label))
        if created_at:
            run.data["created_at"] = created_at
        run.data["gui_job_id"] = gui_job_id
        run.data["params"] = dict(params or {})
        run.save()
        for role, path in (inputs or {}).items():
            if path:
                run.add_input(role, path)
        return run

    if label is not None:
        if not _LABEL_RE.match(label):
            raise ValueError(
                "Метка запуска {!r}: латиница, цифры, - и _, до 32 символов. "
                "Точка запрещена — по ней chemplus отрезает расширение SDF "
                "(unicore/docking.py:551).".format(label))
        # Отдельной проверкой, потому что подчёркивания метке разрешены:
        # chemplus режет пути по подстроке "_top_model" (vina/dockscore.py:459
        # и unicore/docking.py::_read_job_args), и метка с ней внутри сломала бы
        # разбор имени папки результатов на кластере.
        if "top_model" in label:
            raise ValueError(
                "Метка запуска {!r} содержит 'top_model' — по этой подстроке "
                "chemplus разбирает пути (vina/dockscore.py:459).".format(label))

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_id = "{}_{}".format(stamp, label) if label else stamp
    directory = os.path.join(base, run_id)
    # В пределах одной секунды можно попасть в уже существующую папку.
    n = 2
    while os.path.exists(directory):
        run_id = ("{}_{}-{}".format(stamp, label, n) if label
                  else "{}-{}".format(stamp, n))
        directory = os.path.join(base, run_id)
        n += 1
    os.makedirs(directory)

    run = Run(directory, _empty(run_id, stage, label))
    run.data["gui_job_id"] = gui_job_id
    run.data["params"] = dict(params or {})
    run.save()
    for role, path in (inputs or {}).items():
        if path:
            run.add_input(role, path)
    _OPEN_RUNS[id(run)] = run
    return run


def open_run(directory):
    """Читает существующую папку запуска. Папка без run.json (наследие старого
    докинга) тоже открывается — паспорт достраивается из имени и расположения."""
    directory = os.path.abspath(directory)
    jpath = os.path.join(directory, RUN_JSON)
    if os.path.exists(jpath):
        try:
            with open(jpath, encoding="utf-8") as f:
                return Run(directory, json.load(f))
        except (json.JSONDecodeError, OSError):
            pass    # битый паспорт — ниже достроим как для legacy

    run_id = os.path.basename(directory)
    stage = os.path.basename(os.path.dirname(directory))
    if stage not in paths.STAGES:
        stage = "dock_cluster"      # старые Docking/results/<дата> — это докинг
    data = _empty(run_id, stage, None)
    data["status"] = "unknown"
    data["legacy"] = True
    return Run(directory, data)


def list_runs(stage=None, include_legacy=True):
    """Запуски от свежих к старым. include_legacy подмешивает старые папки
    Docking/results/<дата>, чтобы после реорганизации они не пропали из GUI."""
    found = []
    stages = [stage] if stage else list(paths.STAGES)
    for st in stages:
        base = os.path.join(paths.RUNS_ROOT, st)
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            d = os.path.join(base, name)
            if RUN_ID_RE.match(name) and os.path.isdir(d):
                found.append(open_run(d))

    if include_legacy and (stage is None or stage == "dock_cluster"):
        for legacy in paths.LEGACY_RUN_ROOTS:
            if not os.path.isdir(legacy):
                continue
            for name in sorted(os.listdir(legacy)):
                d = os.path.join(legacy, name)
                if RUN_ID_RE.match(name) and os.path.isdir(d):
                    found.append(open_run(d))

    found.sort(key=lambda r: r.id, reverse=True)
    return found


def latest_run(stage, status="done"):
    for r in list_runs(stage):
        if status is None or r.status in (status, "unknown"):
            return r
    return None


def latest_output(stage, role=None, type=None):
    """Самый свежий выход нужного вида — замена «взять последний
    novel_molecules*.csv из ML/outputs/», которая раньше была зашита в
    gui/runner.py (run_prepare_compounds и run_filter) и связывала стадии
    неявно, по времени изменения файла."""
    for run in list_runs(stage):
        for o in run.data.get("outputs", []):
            if role and o["role"] != role:
                continue
            if type and o.get("type") != type:
                continue
            p = os.path.join(run.dir, o["path"])
            if os.path.exists(p):
                return p
    return None


def prune_runs(stage, keep, dry_run=False):
    """Чистит служебный вывод UCC в запусках старше последних `keep`.

    НЕ удаляет ни папки запусков целиком, ни результаты — только файлы с
    суффиксами из PRUNABLE_SUFFIXES. Запуски с keep=True и незавершённые
    пропускаются. Возвращает (файлов, байт).
    """
    runs = [r for r in list_runs(stage) if not r.data.get("keep")]
    victims = runs[keep:]
    n = total = 0
    for run in victims:
        if run.status in ("running", "queued"):
            continue
        for root, _dirs, files in os.walk(run.dir):
            for fn in files:
                if fn.endswith(PRUNABLE_SUFFIXES):
                    p = os.path.join(root, fn)
                    try:
                        size = os.path.getsize(p)
                    except OSError:
                        continue
                    n += 1
                    total += size
                    if not dry_run:
                        try:
                            os.remove(p)
                        except OSError:
                            n -= 1
                            total -= size
        if not dry_run and not run.data.get("legacy"):
            run.data["pruned_at"] = _now()
            run.save()
    return n, total


def delete_run(run_id, stage):
    """Полное удаление запуска — только явным действием (кнопка в GUI или
    ручной вызов), никогда автоматикой уборки."""
    d = os.path.join(paths.stage_dir(stage), run_id)
    if not os.path.isdir(d):
        raise ValueError("Запуск не найден: {}/{}".format(stage, run_id))
    shutil.rmtree(d)
