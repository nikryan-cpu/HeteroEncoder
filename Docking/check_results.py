22#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Скрипт для проверки статуса и скачивания результатов докинга
ПОСЛЕ ВЫКЛЮЧЕНИЯ КОМПЬЮТЕРА.

Использование:
    python check_results.py "путь/к/файлу_задачи.job"
    python check_results.py  # интерактивный выбор из results/*.job
                              # (можно объединить сразу несколько задач, если
                              # докинг был разбит на N серверов - скрипт
                              # спросит N, потом номера задач, и склеит их
                              # dockscore.csv в один общий файл)
"""

import sys
import os
import glob
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chemplus.unicore import docking, get_job_status

# Настройки общие с MyDocking.py — правь в settings.py.
from settings import UCC_PATH, LOCAL_WORK_DIR
from core import paths as _paths
from core import runs as _runs

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(errors='replace')


def find_job_files():
    """Находит все .job файлы задач докинга.

    Ищет и в текущей папке запусков (runs/dock_cluster/), и в старых
    runs/dock_cluster/<дата> — иначе после переезда папки результатов уже
    отправленные задачи перестали бы находиться и их нельзя было бы докачать.
    """
    roots = [LOCAL_WORK_DIR] + list(_paths.LEGACY_RUN_ROOTS)
    files = []
    for root in roots:
        if os.path.isdir(root):
            files.extend(glob.glob(os.path.join(root, "**", "*.job"), recursive=True))
    # Один и тот же файл мог попасть дважды, если корни вложены друг в друга.
    files = list(dict.fromkeys(os.path.abspath(f) for f in files))
    return sorted(files, key=os.path.getmtime, reverse=True)


def check_and_download(job_id_file):
    """Проверяет статус и скачивает результаты если готово."""
    # Результаты кладём рядом с .job — в папку того же запуска.
    run_dir = os.path.dirname(os.path.abspath(job_id_file))
    site_name = os.path.basename(run_dir)
    print(f"🔍 Проверка ОДНОЙ задачи (из найденных): {os.path.basename(job_id_file)}")
    print(f"🖥️  Кластер: {site_name}")
    print(f"📂 Папка запуска: {run_dir}")
    print("-" * 60)

    try:
        status = get_job_status(UCC_PATH, job_id_file)
        print(f"📊 Статус: {status.strip()}")

        if "exit code: 0" in status:
            print("\n✅ Задача завершена успешно! Скачиваю результаты...")
            docking.get_docking_results(UCC_PATH, job_id_file, run_dir)
            print(f"\n📁 Результаты сохранены в: {run_dir}")
            print(f"   - dockscore.csv (энергии связывания)")
            print(f"   - *_docked.sdf.gz (позы лигандов)")
            return True

        elif "exit code:" in status:
            print(f"\n❌ Задача завершилась с ошибкой: {status}")
            # Всё равно пробуем скачать логи
            try:
                docking.get_docking_results(UCC_PATH, job_id_file, run_dir)
                print("📥 Логи ошибки скачаны (проверь stdout/stderr в папке запуска)")
            except:
                pass
            return False

        else:
            print("\n⏳ Задача ещё выполняется или в очереди.")
            print_progress(job_id_file)
            print("   Запусти скрипт позже для повторной проверки.")
            return False
            
    except Exception as e:
        print(f"❌ Ошибка при проверке: {e}")
        return False


def print_progress(job_id_file):
    """Прогресс задачи, пока она ещё выполняется на кластере — докинг ИЛИ один
    из 5 методов скоринга после докинга (NNScore2/RF-Score4/OnionNet2/PLANET/
    PIGNet2, см. chemplus.vina.dockscore.run_dockscore) — сколько молекул уже
    обработано и хвост нужного лога.

    Сначала смотрим heartbeat (один маленький файл, дёшево) чтобы понять,
    в какой стадии сейчас задача, и вызвать только нужную из
    get_docking_progress()/get_scoring_progress(), а не обе сразу. Раньше
    здесь была только get_docking_progress() — из-за этого прогресс скоринга
    был не виден вообще, и разбор "зависшей" задачи занял неделю ручного
    хождения в UFM вместо одного взгляда на вывод этого скрипта.

    Обращение к кластеру не всегда успешно (например, подготовка молекул ещё
    не закончилась и папки результатов на сервере просто нет) — тогда молча
    ничего не печатаем, это не ошибка, а нормальная ранняя стадия.

    До 2 повторов на транзитный сбой heartbeat (SocketTimeoutException и т.п.
    у кластера бывают часто) - иначе один неудачный запрос здесь выбирает
    неверную ветку (get_docking_progress вместо get_scoring_progress), и вывод
    показывает устаревший лог докинга вместо реального лога текущего метода
    скоринга, хотя сам heartbeat уже показывает верную стадию (несоответствие,
    которое видно только после того как ниже сама get_docking_progress успешно
    перезапрашивает heartbeat самостоятельно)."""
    heartbeat = None
    for _attempt in range(3):
        try:
            heartbeat, _ = docking.get_heartbeat(UCC_PATH, job_id_file)
        except Exception:
            heartbeat = None
        if heartbeat is not None:
            break

    stage = heartbeat.get("stage") if heartbeat else None
    is_scoring = bool(stage) and stage.startswith("scoring:")

    try:
        if is_scoring:
            p = docking.get_scoring_progress(UCC_PATH, job_id_file, method=stage.split(":", 1)[1], heartbeat=heartbeat)
        else:
            p = docking.get_docking_progress(UCC_PATH, job_id_file, heartbeat=heartbeat)
    except Exception as e:
        print(f"   (прогресс недоступен: {e})")
        return

    if p["heartbeat"]:
        hb = p["heartbeat"]
        age = hb.get("age_s")
        hb_stage = hb.get("stage", "?")
        age_str = f"{age:.0f}с назад" if age is not None else "неизвестно когда"
        if hb.get("error"):
            print(f"💔 Heartbeat [{hb_stage}]: ОШИБКА — {hb['error']} (обновлён {age_str})")
        elif hb.get("finished"):
            print(f"💚 Heartbeat [{hb_stage}]: завершено, {hb.get('done')}/{hb.get('total')}")
        elif age is not None and age > 300:
            print(f"⚠️  Heartbeat [{hb_stage}]: не обновлялся {age_str} — похоже, процесс завис "
                  f"(последний известный прогресс {hb.get('done')}/{hb.get('total')})")
        else:
            print(f"💓 Heartbeat [{hb_stage}]: {hb.get('done')}/{hb.get('total')}, обновлён {age_str} — процесс жив")

    prefix = f"📈 Прогресс скоринга ({p['method']})" if is_scoring else "📈 Прогресс"

    if p["total"]:
        pct = 100 * p["done"] / p["total"]
        print(f"{prefix}: {p['done']}/{p['total']} молекул ({pct:.1f}%)")
    elif p["done"]:
        if p["timed_out"]:
            reason = "кластер не ответил на запрос общего числа — попробуй ещё раз"
        elif is_scoring:
            reason = "не удалось получить список молекул (_top_model) — попробуй ещё раз"
        else:
            reason = "на кластере ещё не закончилась подготовка PDBQT"
        print(f"{prefix}: обработано уже {p['done']} ({reason})")
    elif p["timed_out"]:
        print("⚠️  Кластер не ответил вовремя ни на один из запросов — попробуй ещё раз позже.")
    elif is_scoring:
        print(f"{prefix}: ещё не начался")
    else:
        print(f"{prefix}: докинг ещё не начался (на кластере готовятся молекулы)")

    if p["log_tail"]:
        print("📜 Последние строки лога:")
        for line in p["log_tail"]:
            print(f"   {line}")


def check_and_download_multi(job_id_files, combined_dir):
    """
    Проверяет и скачивает результаты НЕСКОЛЬКИХ задач докинга в одну общую
    папку, затем объединяет их dockscore.csv в один файл - для случая, когда
    один прогон был разбит на несколько отдельных задач (например, докинг
    отправлялся частями на N серверов/сайтов, и результаты нужно собрать
    вместе). Каждая задача считается своим, непересекающимся куском молекул -
    объединение через простую конкатенацию строк (не join), с пересортировкой
    по E_vina в конце.

    Результат каждой задачи кладётся в свою подпапку внутри combined_dir (по
    имени .job файла), чтобы dockscore.csv/логи разных задач не перезаписывали
    друг друга - у get_docking_results() нет своего разделения по задачам,
    он всегда пишет "dockscore.csv" в переданную папку.
    """
    os.makedirs(combined_dir, exist_ok=True)
    csv_paths = []
    all_ready = True

    for i, job_id_file in enumerate(job_id_files, 1):
        job_subdir = os.path.join(combined_dir, f"job_{i}_{os.path.splitext(os.path.basename(job_id_file))[0]}")
        os.makedirs(job_subdir, exist_ok=True)
        print(f"\n{'=' * 60}")
        print(f"Задача {i}/{len(job_id_files)}: {os.path.basename(job_id_file)}")
        print("=" * 60)

        try:
            status = get_job_status(UCC_PATH, job_id_file)
            print(f"📊 Статус: {status.strip()}")

            if "exit code: 0" in status:
                print("✅ Завершена успешно, скачиваю...")
                docking.get_docking_results(UCC_PATH, job_id_file, job_subdir)
                csv_path = os.path.join(job_subdir, "dockscore.csv")
                if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
                    csv_paths.append(csv_path)
                else:
                    print(f"⚠️  dockscore.csv не найден или пуст в {job_subdir}")
                    all_ready = False
            elif "exit code:" in status:
                print(f"❌ Завершилась с ошибкой: {status}")
                try:
                    docking.get_docking_results(UCC_PATH, job_id_file, job_subdir)
                    print("📥 Логи ошибки скачаны (проверь stdout/stderr в подпапке)")
                except Exception:
                    pass
                all_ready = False
            else:
                print("⏳ Ещё выполняется или в очереди.")
                print_progress(job_id_file)
                all_ready = False
        except Exception as e:
            print(f"❌ Ошибка при проверке: {e}")
            all_ready = False

    print(f"\n{'=' * 60}")
    if not csv_paths:
        print("❌ Ни одна задача не дала готового dockscore.csv - объединять нечего.")
        print("   Запусти скрипт позже для повторной проверки (тем же выбором задач).")
        return

    print(f"Объединяю {len(csv_paths)}/{len(job_id_files)} готовых dockscore.csv...")
    import pandas as pd
    combined = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    if "E_vina, kcal/mol" in combined.columns:
        combined = combined.sort_values(by=["E_vina, kcal/mol"], ascending=True)
    out_path = os.path.join(combined_dir, "dockscore_combined.csv")
    combined.to_csv(out_path, index=False)
    print(f"✅ Объединено: {len(combined)} строк -> {out_path}")

    if not all_ready:
        print(f"⚠️  Готовы не все задачи ({len(csv_paths)}/{len(job_id_files)}) - в объединённый файл "
              f"попали только завершившиеся успешно. Проверь позже ещё раз, чтобы добрать остальные.")


def _parse_args():
    """Только ради --help: скрипт принимает необязательный путь к .job-файлу,
    но без argparse `--help` воспринимался как имя файла и скрипт падал."""
    import argparse
    p = argparse.ArgumentParser(
        description="Проверка статуса задач докинга на кластере и скачивание "
                    "результатов. Без аргументов предлагает выбрать запуск из списка.")
    p.add_argument("job_file", nargs="?", default=None,
                   help="путь к <uuid>.job внутри папки запуска; "
                        "по умолчанию — выбор из последних задач")
    return p.parse_args()


def main():
    args = _parse_args()
    # Если передан путь к .job — используем его
    if args.job_file:
        job_id_file = args.job_file
        if not os.path.exists(job_id_file):
            print(f"❌ Файл не найден: {job_id_file}")
            sys.exit(1)
        check_and_download(job_id_file)
        return
    
    # Иначе — интерактивный выбор
    print("=" * 60)
    print("🔍 ПРОВЕРКА СТАТУСА ДОКИНГА НА SKIF")
    print("=" * 60)
    
    job_files = find_job_files()
    
    if not job_files:
        print(f"❌ Не найдено .job файлов задач ни в {LOCAL_WORK_DIR},")
        print(f"   ни в старых папках: {', '.join(_paths.LEGACY_RUN_ROOTS)}")
        print("   Убедись, что задача была отправлена через MyDocking.py")
        sys.exit(1)
    
    print(f"Найдено задач: {len(job_files)}")
    print("-" * 60)
    
    # Имя папки запуска читается лучше, чем UUID задачи.
    for i, f in enumerate(job_files, 1):
        run_name = os.path.basename(os.path.dirname(os.path.abspath(f)))
        print(f"  {i}. {run_name}   ({os.path.basename(f)})")
    
    print("-" * 60)
    try:
        n_raw = input("Сколько задач объединить в одну (докинг был разбит на N серверов)? "
                      "(Enter = 1, обычная проверка одной задачи): ").strip()
        n = int(n_raw) if n_raw else 1

        if n <= 1:
            choice = input("Выбери номер задачи (Enter = последняя): ").strip()
            idx = 0 if not choice else int(choice) - 1

            if 0 <= idx < len(job_files):
                print(f"👉 Проверяется задача №{idx + 1} из {len(job_files)} — только она, "
                      f"остальные из списка выше не затрагиваются. Для проверки другой "
                      f"задачи запусти скрипт заново и выбери её номер.")
                print("-" * 60)
                check_and_download(job_files[idx])
            else:
                print("❌ Неверный номер")
            return

        print(f"Введи {n} номеров задач через пробел (например: 1 3 5):")
        indices_raw = input("> ").strip().split()
        if len(indices_raw) != n:
            print(f"❌ Ожидалось {n} номеров, получено {len(indices_raw)} — отмена.")
            return

        indices = [int(x) - 1 for x in indices_raw]
        if not all(0 <= idx < len(job_files) for idx in indices):
            print("❌ Один или несколько номеров вне диапазона (1.." + str(len(job_files)) + ") — отмена.")
            return

        selected = [job_files[idx] for idx in indices]
        # Объединение — такой же запуск пайплайна, как и всё остальное:
        # runs/collect/<дата_время>/ с паспортом run.json. Раньше это была
        # папка results/_combined_<дата>, которая не попадала ни в один
        # список запусков и поэтому копилась вечно (их накопилось 10 штук).
        collect_run = _runs.new_run(
            "collect",
            params={"jobs": [os.path.basename(f) for f in selected]},
            inputs={f"job_{i}": f for i, f in enumerate(selected, 1)},
        )
        combined_dir = collect_run.dir
        print(f"👉 Объединяю {n} задач в: {combined_dir}")
        print("-" * 60)
        check_and_download_multi(selected, combined_dir)
    except (ValueError, KeyboardInterrupt):
        print("\n❌ Отмена")


if __name__ == "__main__":
    main()