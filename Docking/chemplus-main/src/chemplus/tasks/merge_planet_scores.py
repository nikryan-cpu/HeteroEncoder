"""
Одноразовая утилита: примешать в уже готовый dockscore.csv колонку PLANET
(pKd_pl) из уже полностью посчитанной results-папки. Нужна, когда
run_dockscore() запускался с skip_methods=["planet"] (чтобы не тратить время
на MPI-дозапуск уже готового этапа - см. историю зависаний MPI 2026-08-26/27),
и поэтому не включил PLANET в финальный dockscore.csv, хотя данные для ВСЕХ
молекул уже лежат на диске в planet_results_dir.

Использование:
    python -m chemplus.tasks.merge_planet_scores --work_dir W \\
        --receptor_pdb_file R.pdb --planet_results_dir D
"""

import argparse
import glob
import os
import sys
import time
import pandas as pd
from joblib import Parallel, delayed
from chemplus.vina import dockscore


def create_parser():
    parser = argparse.ArgumentParser(description="MERGE PLANET SCORES", add_help=True)
    parser.add_argument('--work_dir', required=True, help="Working directory (где лежит dockscore.csv)")
    parser.add_argument('--receptor_pdb_file', required=True, help="Receptor file in PDB format")
    parser.add_argument('--planet_results_dir', required=True, help="Папка с уже готовыми PLANET .csv")
    parser.add_argument('--cpu_count', type=int, default=1,
                        help="Сколько параллельных процессов читать/парсить файлы результатов - "
                             "чисто joblib.Parallel на ОДНОМ узле, без mpiexec/conda run (та связка "
                             "сейчас ненадёжна на кластере - см. историю зависаний 2026-08-26/27)")
    return parser


def _parse_chunk(files, prefix):
    """Разобрать один чанк файлов в одном воркере joblib - возвращает список
    dict'ов (не DataFrame, чтобы не тащить pandas в каждый дочерний процесс
    отдельно ради сборки/пересборки)."""
    out = []
    for result_file in files:
        name = os.path.basename(result_file)[len(prefix):-len(".csv")]
        value = dockscore.parse_planet_result(result_file)
        if value is not None:
            out.append({'Name': name, 'pKd_pl': value})
    return out


def _collect_planet_results_parallel(results_dir, receptor_pdb_file, cpu_count, chunk_size=2000):
    """
    То же самое, что chemplus.vina.dockscore.collect_planet_results(), но
    параллельно через joblib.Parallel на cpu_count процессов ОДНОГО узла - без
    единого mpiexec/conda run (см. docstring --cpu_count). Однопоточная версия
    (первые 2 попытки, 2026-08-27) провисела в сумме больше 3 часов на ~192
    тыс. мелких файлов без единого признака прогресса - joblib с verbose
    даёт видимость прогресса по чанкам, а не по одному файлу (иначе overhead
    межпроцессной передачи результата на файл убил бы весь выигрыш от
    параллелизма).
    """
    prefix = os.path.basename(receptor_pdb_file).split('.')[0] + "_"
    print(f"[*] Ищу файлы по маске {prefix}*.csv в {results_dir} ...", flush=True)
    t0 = time.time()
    files = glob.glob(results_dir + os.sep + prefix + '*.csv')
    print(f"[*] Найдено {len(files)} файлов за {time.time() - t0:.1f}с, читаю в {cpu_count} процессов "
          f"чанками по {chunk_size}", flush=True)

    chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
    print(f"[*] Чанков: {len(chunks)}", flush=True)

    t0 = time.time()
    chunk_results = Parallel(n_jobs=cpu_count, verbose=10)(
        delayed(_parse_chunk)(chunk, prefix) for chunk in chunks
    )
    results_list = [row for chunk in chunk_results for row in chunk]
    print(f"[*] Готово: {len(results_list)}/{len(files)} за {time.time() - t0:.1f}с", flush=True)
    return pd.DataFrame(results_list)


def main():
    parser = create_parser()
    args = parser.parse_args()
    work_dir = os.path.expanduser(args.work_dir)
    receptor_pdb_file = os.path.expanduser(args.receptor_pdb_file)
    planet_results_dir = os.path.expanduser(args.planet_results_dir)

    dockscore_path = os.path.join(work_dir, "dockscore.csv")
    df = pd.read_csv(dockscore_path)
    if "pKd_pl" in df.columns:
        print("pKd_pl already present, nothing to do")
        return

    cpu_count = min(os.cpu_count(), args.cpu_count)
    df_pl = _collect_planet_results_parallel(planet_results_dir, receptor_pdb_file, cpu_count)
    print("PLANET rows collected:", len(df_pl))
    df = df.merge(df_pl, how='left', on='Name')
    df.to_csv(dockscore_path, index=False)
    print("Merged. Matched:", df['pKd_pl'].notna().sum(), "/", len(df))


if __name__ == '__main__':
    main()
