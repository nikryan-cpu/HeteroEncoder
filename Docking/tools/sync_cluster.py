"""
Синхронизирует chemplus с кластером: пересобирает chemplus_local из
chemplus-main/src и сразу заливает его на сайт из settings.SITE_NAME.

Заменяет пару build_override.py + upload_override.py — раньше их надо было
звать по очереди, и пропуск второго молча оставлял на кластере старый код.

    python tools/sync_cluster.py            # собрать и залить
    python tools/sync_cluster.py --build    # только собрать локально
"""

import argparse
import os
import shutil
import sys
import time

sys.stdout.reconfigure(errors='replace')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import settings
from core import paths as _paths

sys.path.insert(0, os.path.join(settings.DOCKING_DIR, "chemplus-main", "src"))
from chemplus import unicore

# Модули, которые нужны докингу на кластере. Остальное из chemplus-main
# (binana, md, swiss_adme, unicore) там не используется и не заливается.
MODULES = [
    "__init__.py",
    "sdf.py", "mdl.py", "draw.py", "gen3d.py", "mol_df.py", "prep.py",
    "vina/__init__.py",
    "vina/docking.py",
    "vina/pdbqt.py",
    "vina/dockscore.py",
    "vina/pdbqt_to_sdf.py",
    "vina/docking_serial.py",
    "vina/docking_mpi.py",
    "vina/pdbqt_mpi.py",
    "vina/scoring_mpi.py",
    "vina/mpi_pool.py",
    "vina/rot_bond_helper.py",
    "vina/sf/nnscore2.0/NNScore2.py",
    "tasks/__init__.py",
    "tasks/docking.py",
    "tasks/scoring.py",
    "tasks/rename_scoring_dirs.py",
    "tasks/merge_planet_scores.py",
]

# Скомпилированные бинарники + модель, которые chemplus.vina.docking ищет
# рядом с собой (sf_dir = .../vina/sf, см. chemplus/vina/docking.py). Не
# входят в MODULES и не заливаются обычным sync — это не исходники, они не
# меняются между правками кода, а на Windows у них всё равно нет unix-бита
# на исполняемость, чтобы его "сохранять". Нужны один раз на каждый новый
# сайт (--with-binaries) - без них chemplus.vina.docking_mpi падает с
# "Vina not found" на первой же попытке докинга.
SF_BINARIES = [
    "vina/sf/autodock_vina/vina",
    "vina/sf/autodock_vina/LICENSE",
    "vina/sf/rfscore4/rf-score",
    "vina/sf/rfscore4/pdbbind-2014-refined.rf",
    "vina/sf/rfscore4/LICENSE",
    # NNScore2 использует СВОЮ копию Vina (не sf/autodock_vina/), без неё
    # dockscore.run_dockscore падает с "Missing NNScore2 results" - на
    # SKIF_GRID_CIS она осталась с более старой ручной настройки, на новых
    # сайтах (обнаружено на SKIF_GEO) отсутствует.
    "vina/sf/nnscore2.0/vina_1.1.2/vina",
    "vina/sf/nnscore2.0/vina_1.1.2/LICENSE",
]
# Файлы из SF_BINARIES, которым на сервере нужен chmod +x (см. upload_binaries).
SF_EXECUTABLES = ["vina/sf/autodock_vina/vina", "vina/sf/rfscore4/rf-score", "vina/sf/nnscore2.0/vina_1.1.2/vina"]


def build():
    """Копирует нужные модули из chemplus-main в chemplus_local."""
    dst_root = os.path.join(settings.CHEMPLUS_LOCAL, "chemplus")
    print(f"[*] Сборка {os.path.relpath(settings.CHEMPLUS_LOCAL, settings.DOCKING_DIR)} ...")
    for f in MODULES:
        src = os.path.join(settings.CHEMPLUS_SRC, f)
        dst = os.path.join(dst_root, f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    root_init = os.path.join(dst_root, "__init__.py")
    if not os.path.exists(root_init):
        open(root_init, "w").close()
    print(f"[+] Собрано модулей: {len(MODULES)}")


def collect_files():
    """Файлы chemplus_local для заливки, без кэша Python."""
    files = []
    for root, dirs, fnames in os.walk(settings.CHEMPLUS_LOCAL):
        # __pycache__ на кластере не нужен и может затенить свежий исходник
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for n in sorted(fnames):
            if n.endswith(".pyc"):
                continue
            p = os.path.join(root, n)
            files.append((p, os.path.relpath(p, settings.CHEMPLUS_LOCAL).replace("\\", "/")))
    return files


def upload_files(files, server_url, file_retries=3, outer_passes=8, outer_wait=15):
    """
    Заливает список (путь, относительный_путь) на server_url с повтором.

    UNICORE-соединение временами рвётся посреди заливки (например, из-за VPN) —
    "Can't get protocols", "Connect timed out", разные java-исключения на
    случайном по счёту файле. Не системная блокировка, а именно нестабильная
    связь: та же операция почти всегда проходит при следующей попытке. Поэтому
    два уровня повтора: file_retries — сразу же для одного файла, и если этого
    не хватило — до outer_passes проходов по ВСЕМ ещё не залитым файлам с
    паузой между проходами (уже залитые не трогаются повторно, put_file и так
    перезаписывает, но это лишнее время на неустойчивом канале).
    """
    done = set()
    last_exc = None
    for outer_attempt in range(1, outer_passes + 1):
        remaining = [(p, rel) for p, rel in files if rel not in done]
        if not remaining:
            break
        for path, rel in remaining:
            server_dir = os.path.dirname(server_url + "/" + rel)
            for attempt in range(1, file_retries + 1):
                try:
                    unicore.put_file(settings.UCC_PATH, path, server_dir)
                    done.add(rel)
                    print(f"    {rel}")
                    break
                except Exception as e:
                    last_exc = e
                    if attempt < file_retries:
                        time.sleep(3)
        if len(done) < len(files) and outer_attempt < outer_passes:
            print(f"[!] Загружено {len(done)}/{len(files)}, соединение нестабильно — "
                 f"пауза {outer_wait}с, проход {outer_attempt + 1}/{outer_passes}...")
            time.sleep(outer_wait)

    if len(done) < len(files):
        raise Exception(f"Не удалось залить {len(files) - len(done)} из {len(files)} файлов "
                        f"после {outer_passes} проходов. Последняя ошибка: {last_exc}")


def upload(site_name=None):
    """
    Заливает chemplus_local на кластер. По умолчанию — на settings.SITE_NAME;
    --site позволяет залить на другой сайт (например, при подготовке
    параллельного докинга на нескольких сайтах сразу — MyDocking_parallel.py),
    не трогая settings.py.
    """
    site_name = site_name or settings.SITE_NAME
    server_url = f"u6://{site_name}/Home/projects/docking/chemplus_local"
    files = collect_files()
    print(f"[*] Заливка на {site_name}: файлов {len(files)}")
    upload_files(files, server_url)
    print(f"[+] Готово: {server_url}")


def upload_binaries(site_name=None):
    """
    Заливает SF_BINARIES (Vina, RF-Score4, модель) на кластер и chmod +x
    исполняемым файлам — заливаются с Windows, откуда unix-бита на
    исполняемость взять неоткуда. Разово на новый сайт, не часть обычного
    sync (см. комментарий у SF_BINARIES) — поэтому отдельная функция/флаг,
    а не часть upload().
    """
    site_name = site_name or settings.SITE_NAME
    server_url = f"u6://{site_name}/Home/projects/docking/chemplus_local"
    # server_url указывает на chemplus_local/ (корень), а модуль chemplus.vina.docking
    # живёт в chemplus_local/chemplus/vina/... — как и при обычной заливке (см.
    # collect_files: относительные пути там тоже с префиксом "chemplus/",
    # потому что build() копирует в CHEMPLUS_LOCAL/chemplus/). Без префикса
    # бинарники уезжают на директорию выше, куда sf_dir никогда не смотрит.
    files = [(os.path.join(settings.CHEMPLUS_SRC, f), "chemplus/" + f) for f in SF_BINARIES]
    total_mb = sum(os.path.getsize(p) for p, _ in files) / 1024**2
    print(f"[*] Заливка бинарников на {site_name}: файлов {len(files)}, {total_mb:.1f} МБ")
    upload_files(files, server_url, file_retries=4, outer_passes=12, outer_wait=20)

    print("[*] chmod +x для исполняемых файлов...")
    remote_paths = ",".join(
        f'"{settings.SERVER_DOCK_DIR}/chemplus_local/chemplus/{f}"' for f in SF_EXECUTABLES
    )
    code = f'import os,stat;[os.chmod(p,os.stat(p).st_mode|stat.S_IEXEC|stat.S_IXGRP|stat.S_IXOTH) for p in [{remote_paths}]];print("CHMOD_OK")'
    probe_dir = os.path.join(_paths.SCRATCH_ROOT, "probe_chmod_" + site_name)
    if os.path.isdir(probe_dir):
        shutil.rmtree(probe_dir)
    os.makedirs(probe_dir, exist_ok=True)
    u_file = os.path.join(probe_dir, "chmod.u")
    unicore.create_job_file(u_file, settings.SERVER_EXECUTABLE,
                            arguments_list=["-c", "'" + code + "'"],
                            memory=4, nodes=1, cpus_per_node=2, run_time=1)
    unicore.run_command([settings.UCC_PATH, "run", "-s", site_name, "-o", probe_dir, u_file])
    time.sleep(5)
    import glob as _glob
    stdout_files = sorted(_glob.glob(os.path.join(probe_dir, "*.stdout")), key=os.path.getmtime)
    out = ""
    if stdout_files:
        with open(stdout_files[-1], encoding="utf-8", errors="replace") as f:
            out = f.read()
    if "CHMOD_OK" in out:
        print("[+] chmod +x выполнен")
    else:
        stderr_files = sorted(_glob.glob(os.path.join(probe_dir, "*.stderr")), key=os.path.getmtime)
        err = ""
        if stderr_files:
            with open(stderr_files[-1], encoding="utf-8", errors="replace") as f:
                err = f.read()
        print(f"[-] chmod +x не подтверждён (возможно, ещё выполняется) — stdout: {out!r} stderr: {err!r}")

    print(f"[+] Готово: {server_url}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Пересборка и заливка chemplus на кластер")
    parser.add_argument("--build", action="store_true",
                        help="только пересобрать chemplus_local, не заливать")
    parser.add_argument("--site", default=None,
                        help="залить на этот сайт вместо settings.SITE_NAME (например SKIF_GEO)")
    parser.add_argument("--with-binaries", action="store_true",
                        help="разово залить ещё и Vina/RF-Score4/модель (~29 МБ) — нужно один раз "
                             "на КАЖДЫЙ новый сайт, иначе докинг падает с 'Vina not found'")
    args = parser.parse_args()

    build()
    if args.build:
        print("[i] Заливка пропущена (--build). На кластере остался прежний код.")
    else:
        upload(args.site)
        if args.with_binaries:
            upload_binaries(args.site)
