# -*- coding: utf-8 -*-
"""
Маленький сквозной прогон ТОЛЬКО стадии скоринга (chemplus.tasks.scoring,
chemplus.vina.scoring_mpi) перед тем как доверять ей полноразмерный прогон
на часы. В отличие от smoketest.py (гоняет весь докинг заново), переиспользует
уже готовые smoketest_<SITE>_top_model/_pdb_format/_sdf_format - результат
предыдущего запуска smoketest.py на том же сайте (докинг нескольких молекул
уже посчитан и лежит на сервере). Если этих папок ещё нет - сначала запусти
smoketest.py на этом сайте, он их создаст.

Всегда запускается с --rewrite, чтобы честно проверить актуальный код
scoring_mpi.py, а не старый закэшированный результат прошлого прогона.

    python scoring_smoketest.py --site SKIF_GRID_CIS
    python scoring_smoketest.py --site SKIF_GEO
"""
import argparse
import os
import sys
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)
sys.path.insert(0, os.path.join(script_dir, "chemplus-main", "src"))

from chemplus import unicore
from chemplus.unicore import docking, get_job_status

from settings import (UCC_PATH, SERVER_EXECUTABLE, CPUS_PER_NODE,
                      SERVER_PYTHONPATH)
from core import paths as _paths


def submit(site_name, nodes=2):
    cpus_per_node = CPUS_PER_NODE.get(site_name, 40)
    cpu_count = nodes * cpus_per_node
    memory = (93 if site_name != "SKIF_GEO" else 185) * (cpus_per_node / CPUS_PER_NODE.get(site_name, 40))

    # run_label уникален на каждый запуск (таймстамп) - несколько прогонов этого
    # смоук-теста переиспользуют один и тот же --ligs_dir (готовый top_model с
    # прошлого раза, см. docstring модуля), поэтому без явного run_label все они
    # делили бы одно имя heartbeat/лога/results_dir (chemplus.vina.dockscore.
    # run_dockscore), и проверка нового прогона показывала бы застрявшие данные
    # от предыдущего вместо реального статуса (см. Docking/check_results.py).
    run_label = "smoketest_%s_%s" % (site_name, time.strftime("%Y%m%d-%H%M%S"))
    # Отдельная от боевых прогонов серверная папка - не мешаться под ногами
    # у продовых nn2_results/planet_results/dockscore.csv в ~/projects/docking.
    work_dir = "'~/projects/docking/_scoring_smoketest_runs'"
    receptor = "'~/projects/docking/3WZD_cleaned.pdbqt'"
    ligs_dir = "'~/projects/docking/smoketest_%s_top_model'" % site_name
    pythonpath = SERVER_PYTHONPATH   # строится из CLUSTER_USER, а не из чужого логина

    args = ["-m", "chemplus.tasks.scoring", "--work_dir", work_dir, "--receptor", receptor,
            "--ligs_dir", ligs_dir, "--cpu_count", cpu_count, "--rewrite",
            "--run_label", run_label]

    run_dir = os.path.join(_paths.SCRATCH_ROOT, "scoring_smoketest_" + site_name)
    os.makedirs(run_dir, exist_ok=True)
    job_file_path = os.path.join(run_dir, "scoring_smoketest.u")

    unicore.create_job_file(job_file_path, SERVER_EXECUTABLE, arguments_list=args,
                            memory=memory, nodes=nodes, cpus_per_node=cpus_per_node,
                            run_time=1, environment_vars=["PYTHONPATH=" + pythonpath])

    print(f"[*] Отправка scoring smoke-test на {site_name}: {nodes} узла x {cpus_per_node} CPU = {cpu_count}")
    print("    (переиспользует smoketest_%s_top_model/_pdb_format/_sdf_format с сервера - "
          "если их там нет, сначала запусти smoketest.py на этом сайте)" % site_name)
    print(f"    run_label: {run_label}  (свежий, не пересекается с прошлыми прогонами)")
    job_id_file = unicore.run_async(UCC_PATH, site_name, job_file_path, run_dir)
    print(f"[+] job_id_file: {job_id_file}")
    return job_id_file


def wait_for_result(job_id_file, timeout_minutes=20, poll_seconds=30):
    deadline = time.time() + timeout_minutes * 60
    while time.time() < deadline:
        try:
            status = get_job_status(UCC_PATH, job_id_file)
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] проверка статуса не удалась: {e}")
            time.sleep(poll_seconds)
            continue

        print(f"[{time.strftime('%H:%M:%S')}] {status.strip()}")
        if "exit code" in status:
            return status
        time.sleep(poll_seconds)
    print("[!] Таймаут ожидания — задача может ещё выполняться, проверь позже через check_results.py")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, choices=["SKIF_GRID_CIS", "SKIF_GEO"])
    parser.add_argument("--nodes", type=int, default=2, help="Сколько узлов заказать (по умолчанию 2)")
    args = parser.parse_args()

    job_id_file = submit(args.site, args.nodes)
    status = wait_for_result(job_id_file)

    if status is None:
        sys.exit(2)
    if "exit code: 0" in status:
        print("\n[+] Scoring smoke-test прошёл успешно.")
        sys.exit(0)
    print(f"\n[-] Scoring smoke-test упал: {status}")
    print(f"    Разбор причины: python check_results.py \"{job_id_file}\"")
    sys.exit(1)


if __name__ == "__main__":
    main()
