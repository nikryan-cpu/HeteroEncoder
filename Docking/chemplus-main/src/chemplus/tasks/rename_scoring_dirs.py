"""
Одноразовая утилита: переименовать старые (нескоупнутые по sdf_name) папки
результатов скоринга - nn2_results/rf4_results/onion_results/planet_results/
pn2_results - в новую схему именования chemplus.vina.dockscore.run_dockscore()
(<sdf_name>_<method>_results). Нужна, чтобы возобновить уже частично посчитанную
боевую задачу под новым MPI-кодом (chemplus.vina.scoring_mpi) без повторного
счёта уже готовых nn2/rf4/planet - без переименования run_dockscore(rewrite=False)
искал бы файлы по новому (скоуплённому) имени и не нашёл бы уже посчитанное.

Использование:
    python -m chemplus.tasks.rename_scoring_dirs --work_dir W --sdf_name NAME
"""

import os
import argparse

RESULT_DIR_SUFFIXES = ("nn2_results", "rf4_results", "onion_results", "planet_results", "pn2_results")


def create_parser():
    parser = argparse.ArgumentParser(description="RENAME SCORING DIRS", add_help=True)
    parser.add_argument('--work_dir', required=True, help="Working directory")
    parser.add_argument('--sdf_name', required=True, help="Целевой sdf_name-префикс")
    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()
    work_dir = os.path.expanduser(args.work_dir)

    for suffix in RESULT_DIR_SUFFIXES:
        old_path = os.path.join(work_dir, suffix)
        new_path = os.path.join(work_dir, args.sdf_name + "_" + suffix)
        if os.path.exists(new_path):
            print("ALREADY_SCOPED", new_path)
        elif os.path.exists(old_path):
            os.rename(old_path, new_path)
            print("RENAMED", old_path, "->", new_path)
        else:
            print("NOT_FOUND", old_path)


if __name__ == '__main__':
    main()
