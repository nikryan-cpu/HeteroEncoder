# -*- coding: utf-8 -*-
"""
Маленький сквозной прогон докинга (пара молекул, пара узлов) перед тем как
запускать полноразмерный докинг на часы. Переиспользует уже залитые на сервер
receptor/config/smoketest_<SITE>.sdf (не грузит ничего заново) и всегда
запускает с --rewrite, чтобы честно проверить актуальный код, а не старый
закэшированный результат.

Раньше такие проверки делались вручную и без следа в репозитории — из-за
этого расследование зависшего докинга (см. историю коммитов) заняло на
порядок дольше, чем могло бы. Этот скрипт — чтобы так больше не было.

    python smoketest.py --site SKIF_GRID_CIS
    python smoketest.py --site SKIF_GEO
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

    work_dir = "'~/projects/docking'"
    receptor = "'~/projects/docking/3WZD_cleaned.pdbqt'"
    config = "'~/projects/docking/config.txt'"
    sdf = "'~/projects/docking/smoketest_%s.sdf'" % site_name
    pythonpath = SERVER_PYTHONPATH   # строится из CLUSTER_USER, а не из чужого логина

    args = ["-m", "chemplus.tasks.docking", "--work_dir", work_dir, "--receptor", receptor,
            "--config", config, "--sdf", sdf, "--cpu_count", cpu_count, "--rewrite"]

    run_dir = os.path.join(_paths.SCRATCH_ROOT, "smoketest_" + site_name)
    os.makedirs(run_dir, exist_ok=True)
    job_file_path = os.path.join(run_dir, "smoketest.u")

    unicore.create_job_file(job_file_path, SERVER_EXECUTABLE, arguments_list=args,
                            memory=memory, nodes=nodes, cpus_per_node=cpus_per_node,
                            run_time=1, environment_vars=["PYTHONPATH=" + pythonpath])

    print(f"[*] Отправка smoke-test на {site_name}: {nodes} узла x {cpus_per_node} CPU = {cpu_count}")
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
        print("\n[+] Smoke-test прошёл успешно.")
        sys.exit(0)
    print(f"\n[-] Smoke-test упал: {status}")
    print(f"    Разбор причины: python check_results.py \"{job_id_file}\"")
    sys.exit(1)


if __name__ == "__main__":
    main()
