# -*- coding: utf-8 -*-
import time
import sys
import os

# Добавляем в sys.path саму папку Docking (ради settings.py) и chemplus
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)
chemplus_path = os.path.join(script_dir, "chemplus-main", "src")
if os.path.exists(chemplus_path):
    sys.path.insert(0, chemplus_path)

# Настройка кодировки для вывода во избежание UnicodeEncodeError на Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(errors='replace')

from chemplus.unicore import docking
from chemplus.unicore import get_job_status

# Все настройки живут в settings.py — правь там, не здесь.
from settings import (UCC_PATH, SITE_NAME, SERVER_EXECUTABLE, SERVER_WORK_DIR,
                      SERVER_PYTHONPATH, CPU_COUNT, LOCAL_WORK_DIR, PROBE_DIR,
                      KEEP_RUNS, LOCAL_RECEPTOR, LOCAL_PDB_RECEPTOR, LOCAL_CONFIG,
                      LOCAL_SDF, resources_for, server_run_dir)

# Шаги запуска (проверка UCC/MGLTools, папки запусков, диагностика падений)
# общие с MyDocking_parallel.py — вынесены в docking_common.py.
from docking_common import (test_ucc, fix_mgltools, new_docking_run,
                            prune_old_runs, print_last_stderr)


def _register_outputs(run, run_dir):
    """Записывает скачанные файлы в run.json как выходы запуска.

    Из этого списка граф в GUI берёт пути, когда соединяет выход докинга со
    входом агрегации, и его же никогда не трогает уборка (core/runs.py).
    """
    import glob as _glob
    dockscore = os.path.join(run_dir, "dockscore.csv")
    if os.path.exists(dockscore):
        run.add_output("dockscore", dockscore, type="csv_dockscore")
    for posed in _glob.glob(os.path.join(run_dir, "*_docked.sdf.gz")):
        run.add_output("poses", posed, type="sdf_docked")
        break


# ============================================================
# ОСНОВНОЙ ЗАПУСК С ЛОГИРОВАНИЕМ
# ============================================================
def run_docking_with_progress():
    print("=" * 60)
    print(">>> ЗАПУСК МОЛЕКУЛЯРНОГО ДОКИНГА НА SKIF")
    print("=" * 60)
    _nodes, _per_node = resources_for()
    print(f"   Кластер: {SITE_NAME}")
    print(f"   CPU: {CPU_COUNT} ({_nodes} узла(ов) * {_per_node})")
    print(f"   Рецептор: {LOCAL_RECEPTOR}")
    print(f"   Лиганды:  {LOCAL_SDF}")
    print(f"   Конфиг:   {LOCAL_CONFIG}")

    # Каждый запуск пишет в свою папку runs/dock_cluster/<дата>_<время>/ —
    # вывод UCC и результаты докинга лежат вместе и не смешиваются между
    # запусками. Рядом run.json: чем, из чего и с какими параметрами получено.
    os.makedirs(LOCAL_WORK_DIR, exist_ok=True)
    prune_old_runs(keep=KEEP_RUNS)  # до создания новой папки, чтобы она точно уцелела
    run = new_docking_run(
        params={"site_name": SITE_NAME, "cpu_count": CPU_COUNT, "sdf": LOCAL_SDF},
        inputs={"sdf": LOCAL_SDF, "receptor": LOCAL_RECEPTOR, "config": LOCAL_CONFIG},
    )
    run_dir = run.dir

    # Своя папка и НА КЛАСТЕРЕ. Раньше сюда шёл общий SERVER_WORK_DIR, и задача
    # писала dockscore.csv вместе со всеми промежуточными папками скоринга в
    # одну директорию на все запуски — второй затирал первый ещё до скачивания.
    server_dir = server_run_dir(run.id)
    run.set_cluster(site_name=SITE_NAME, server_work_dir=server_dir, cpu_count=CPU_COUNT)
    print(f"   Результаты: {run_dir}")
    print(f"   Папка на кластере: {server_dir}")
    print("-" * 60)

    # 1. Проверка UCC
    if not test_ucc(UCC_PATH):
        print("\n[!] Исправь проблему с UCC перед запуском!")
        sys.exit(1)

    # 1.5. Проверка/починка MGLTools (pythonsh) на кластере
    if not fix_mgltools(UCC_PATH, SITE_NAME, PROBE_DIR, SERVER_EXECUTABLE):
        print("\n[!] Не удалось найти MGLTools на кластере!")
        sys.exit(1)

    # 2. Асинхронный запуск (чтобы мониторить прогресс)
    print("\n[+] Отправка задачи на кластер...")
    start = time.time()

    try:
        job_id_file = docking.unicore_dock(
            ucc_path=UCC_PATH,
            site_name=SITE_NAME,
            server_executable=SERVER_EXECUTABLE,
            server_work_dir=server_dir,
            cpu_count=CPU_COUNT,
            local_work_dir=run_dir,
            local_receptor=LOCAL_RECEPTOR,
            local_pdb_receptor=LOCAL_PDB_RECEPTOR,
            local_config=LOCAL_CONFIG,
            local_sdf=LOCAL_SDF,
            sync=False,  # ← АСИНХРОННЫЙ РЕЖИМ для мониторинга
            rewrite=True,  # форсируем переконвертацию PDB/PDBQT из нового SDF
            pythonpath=SERVER_PYTHONPATH,  # своя копия chemplus перекрывает общую
        )
        print(f"[+] Задача принята в очередь")
        print(f"    ID задачи: {os.path.basename(job_id_file)}")
        print(f"    Папка запуска: {run_dir}")
        run.set_cluster(job_file=job_id_file)
    except Exception as e:
        print(f"[-] Ошибка при отправке: {e}")
        run.finish("error", error=e)
        sys.exit(1)

    # 3. Мониторинг статуса
    print("\n[*] Ожидание завершения (проверка каждые 30 сек)...")
    print("   (Можно нажать Ctrl+C — задача продолжит выполняться на кластере)")
    print("-" * 60)
    
    spinner = ["/", "-", "\\", "|"]
    spin_idx = 0
    failed = False

    try:
        while True:
            try:
                status = get_job_status(UCC_PATH, job_id_file)
                elapsed = time.time() - start

                # Красивый вывод статуса
                if "exit code: 0" in status:
                    print(f"\r{spinner[spin_idx % len(spinner)]} [ OK ] ЗАВЕРШЁН УСПЕШНО! ({elapsed:.0f} сек)")
                    break
                elif "exit code:" in status:
                    print(f"\r{spinner[spin_idx % len(spinner)]} [ERR] ОШИБКА: {status}")
                    failed = True
                    break
                else:
                    # Задача в очереди или выполняется
                    print(f"\r{spinner[spin_idx % len(spinner)]} [RUN] {status.strip()} | {elapsed:.0f} сек", end="")
                    spin_idx += 1
                    
            except Exception as e:
                print(f"\r{spinner[spin_idx % len(spinner)]} [WAR] Ошибка проверки статуса: {e}", end="")
                spin_idx += 1
            
            time.sleep(30)
    except KeyboardInterrupt:
        print(f"\n\n[||] Прервано пользователем. Задача продолжает выполняться на кластере.")
        print(f"    ID задачи: {job_id_file}")
        print(f"    Чтобы проверить статус позже, запусти:")
        print(f"   python check_results.py \"{job_id_file}\"")
        sys.exit(0)

    # 4. Скачивание результатов
    print("\n[+] Скачивание результатов...")
    try:
        docking.get_docking_results(UCC_PATH, job_id_file, run_dir)
        print(f"[+] Результаты сохранены в: {run_dir}")
        print(f"   - dockscore.csv (энергии связывания)")
        print(f"   - *_docked.sdf.gz (позы лигандов)")
        _register_outputs(run, run_dir)
    except Exception as e:
        print(f"[-] Ошибка при скачивании: {e}")

    run.finish("error" if failed else "done")

    # При ненулевом exit code сам код ничего не объясняет — причина всегда
    # в stderr задачи, поэтому печатаем его хвост сразу.
    if failed:
        print_last_stderr(run_dir)

    print(f"\n[DONE] Общее время: {time.time() - start:.0f} сек")
    print("=" * 60)

def _parse_args():
    """Разбор аргументов нужен не ради опций, а ради БЕЗОПАСНОСТИ.

    Раньше скрипт не смотрел на argv вовсе, поэтому `python MyDocking.py --help`
    не печатал справку, а молча начинал настоящий запуск: создавал папку
    запуска, слал пробную задачу MGLTools на кластер и ставил докинг в очередь.
    Любой инструмент, который опрашивает точки входа ключом --help (а так
    делают и линтеры, и автотесты), отправлял задачи на SKIF.
    """
    import argparse
    p = argparse.ArgumentParser(
        description="Докинг на кластере SKIF через UNICORE. Все настройки — "
                    "в Docking/settings.py, аргументов у скрипта нет.",
        epilog="Отправка задачи: python MyDocking.py\n"
               "Докачать результаты позже: python check_results.py",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true",
                   help="показать, что будет отправлено, и выйти, ничего не запуская")
    return p.parse_args()


if __name__ == "__main__":
    _args = _parse_args()
    if _args.dry_run:
        _nodes, _per_node = resources_for()
        print("Сухой прогон — ничего не отправлено.")
        print(f"   Кластер : {SITE_NAME}")
        print(f"   CPU     : {CPU_COUNT} ({_nodes} узла(ов) x {_per_node})")
        print(f"   Рецептор: {LOCAL_RECEPTOR}")
        print(f"   Лиганды : {LOCAL_SDF}")
        print(f"   Конфиг  : {LOCAL_CONFIG}")
        sys.exit(0)
    run_docking_with_progress()