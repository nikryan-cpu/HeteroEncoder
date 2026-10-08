"""
Модуль для параллельного пост-докинг скоринга с использованием MPI.

Раньше все 5 методов скоринга (NNScore2, RF-Score4, OnionNet2, PLANET, PIGNet2 -
см. chemplus.vina.dockscore.run_dockscore) выполнялись через
joblib.Parallel(n_jobs=cpu_count) - это параллелит только ЛОКАЛЬНО, на одной
ноде, где физически исполняется главный процесс задачи. При заказе нескольких
узлов (Nodes>1 в JSDL) остальные простаивали всю стадию скоринга - MPI
(mpiexec -np cpu_count) запускался только для Vina-докинга и PDB->PDBQT
конвертации.

Этот модуль повторяет архитектуру chemplus.vina.docking_mpi/pdbqt_mpi (rank 0 -
диспетчер очереди и лога, rank>0 - воркеры), но раздаёт вызовы одного из 5
методов скоринга по всем заказанным узлам, а не только по ядрам одной ноды.
Вся математика/парсинг конкретного метода - в chemplus.vina.dockscore, этот
модуль - только MPI-механика (очередь, диспетчинг, heartbeat, устойчивость к
падению воркера).

Использование:
    mpiexec -np 400 python -m chemplus.vina.scoring_mpi \\
        --method planet --ligs_dir ligands_sdf/ --results_dir planet_results/ \\
        --receptor_pdb_file receptor.pdb \\
        --log_file planet.log --heartbeat_file heartbeat.txt --rewrite

Примечание: требует mpi4py, как и docking_mpi/pdbqt_mpi.
"""

from mpi4py import MPI
import glob
import os
import queue
import argparse
from datetime import datetime

from chemplus.vina import dockscore
from chemplus.vina import mpi_pool

DEFAULT_STALL_TIMEOUT_S = 900

# Расширение файла лиганда для каждого метода - nn2/rf4 читают PDBQT (те же
# файлы, что докинг), onion - PDB, planet/pignet2 - SDF (см. sdf_ligs_dir/
# pdb_ligs_dir в chemplus.vina.dockscore.run_dockscore).
LIGAND_EXT_BY_METHOD = {
    "nn2": ".pdbqt",
    "rf4": ".pdbqt",
    "onion": ".pdb",
    "planet": ".sdf",
    "pignet2": ".sdf",
}


def create_parser():
    """ Парсер аргументов командной строки для MPI-скоринга. """
    parser = argparse.ArgumentParser(description="MPI program for post-docking scoring", add_help=True)

    parser.add_argument('--method', required=True, choices=list(LIGAND_EXT_BY_METHOD),
                        help="Какой из 5 методов скоринга распределить по MPI-воркерам")
    parser.add_argument('--ligs_dir', required=True, help="Directory with ligand files to score")
    parser.add_argument('--results_dir', required=True, help="Directory for per-molecule score files")
    parser.add_argument('--log_file', required=True, help="Path to log file")
    parser.add_argument('--receptor_file', default=None, help="Receptor in PDBQT format (нужен для --method nn2/rf4)")
    parser.add_argument('--receptor_pdb_file', default=None, help="Receptor in PDB format (нужен для --method onion/planet/pignet2)")
    parser.add_argument('--nn2_script', default=None, help="Path to NNScore2.py (нужен для --method nn2)")
    parser.add_argument('--rf4', default=None, help="Path to RF-Score4 executable (нужен для --method rf4)")
    parser.add_argument('--rf4_model', default=None, help="Path to RF-Score4 model (нужен для --method rf4)")
    parser.add_argument('--heartbeat_file', default=None, help="Path to heartbeat file (progress + liveness)")
    parser.add_argument('--rewrite', action='store_true', help="Whether to overwrite existing score files")
    parser.add_argument('--stall_timeout', type=float, default=DEFAULT_STALL_TIMEOUT_S,
                        help="Seconds to wait for ANY worker response before aborting as stalled")

    return parser


def _mol_name(path):
    return os.path.basename(path).split('.')[0]


def _result_path(method, lig_path, results_dir, receptor_pdb_file):
    """Путь к файлу результата для одной молекулы - для planet/pignet2 имя
    завязано на receptor_pdb_file (см. dockscore.planet_result_path/
    pignet2_result_path), для остальных - просто <results_dir>/<mol_name>.txt."""
    if method == "planet":
        return dockscore.planet_result_path(receptor_pdb_file, lig_path, results_dir)
    if method == "pignet2":
        return dockscore.pignet2_result_path(receptor_pdb_file, lig_path, results_dir)
    return results_dir + os.sep + _mol_name(lig_path) + ".txt"


def _score_one(method, args, lig_path, rank_p, comm):
    """
    Задокировать/оценить одну молекулу выбранным методом и отправить результат
    главному процессу. Критерий успеха для ВСЕХ методов один: ожидаемый файл
    результата появился и не пустой - не пытаемся протащить через MPI-сообщения
    5 разных схем return code/stderr каждого инструмента.
    """
    mol_name = _mol_name(lig_path)
    result_path = _result_path(method, lig_path, args.results_dir, args.receptor_pdb_file)

    if os.path.isfile(result_path) and os.path.getsize(result_path) > 0 and not args.rewrite:
        comm.send("Processor {0}\t: ALREADY DONE - {1}".format(rank_p, mol_name), dest=0, tag=1)
        return

    detail = None
    if method == "nn2":
        dockscore.execute_nn2(lig_path, args.receptor_file, args.nn2_script, result_path)
        ok = os.path.isfile(result_path) and os.path.getsize(result_path) > 0
        if not ok:
            detail = "no output produced"
    elif method == "rf4":
        dockscore.execute_rf4(lig_path, args.receptor_file, args.rf4, args.rf4_model, result_path)
        ok = os.path.isfile(result_path) and os.path.getsize(result_path) > 0
        if not ok:
            detail = "no output produced"
    elif method == "onion":
        ok, detail = dockscore.execute_onion(lig_path, args.receptor_pdb_file, result_path)
    elif method == "planet":
        ok, detail = dockscore.run_planet(args.receptor_pdb_file, lig_path, args.results_dir)
    else:  # pignet2
        ok, detail = dockscore.run_pignet2(args.receptor_pdb_file, lig_path, args.results_dir)

    if ok:
        comm.send("Processor {0}\t: SUCCESS - {1}".format(rank_p, mol_name), dest=0, tag=2)
    else:
        comm.send("Processor {0}\t: FAILED - {1}, ERROR - {2}".format(rank_p, mol_name, detail), dest=0, tag=3)


def main():
    """
    Главная функция MPI-программы для параллельного скоринга.

    Архитектура и протокол тегов - те же, что в chemplus.vina.docking_mpi/
    pdbqt_mpi: rank 0 раздаёт очередь файлов лигандов, собирает результаты и
    пишет лог (свой на каждый метод - иначе строки "Processor N" разных стадий
    смешались бы при подсчёте прогресса); rank>0 обрабатывают по одному файлу
    за раз. Ожидание результата от воркеров - через
    mpi_pool.recv_with_stall_timeout, поэтому мёртвый воркер не вешает весь
    прогон навсегда. Heartbeat - один файл на весь job (докинг + конвертация +
    все методы скоринга), со сменой "stage" на "scoring:<method>".
    """
    parser = create_parser()
    try:
        args = parser.parse_args()
    except Exception as e:
        print(e)

    comm = MPI.COMM_WORLD
    size_p = comm.Get_size()
    rank_p = comm.Get_rank()
    kill_tag = 79
    ligs_queue = queue.Queue()

    if rank_p == 0:
        done_count = 0

        def heartbeat(done, total, **extra_fields):
            if args.heartbeat_file:
                extra = {"stage": "scoring:" + args.method}
                extra.update(extra_fields)
                mpi_pool.write_heartbeat(args.heartbeat_file, done, total, extra=extra)

        def fail(message):
            log_file = open(args.log_file, 'a')
            log_file.write(message + '\n')
            log_file.close()
            raise Exception(message)

        try:
            log_dir = os.path.dirname(args.log_file)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir)
            log_file = open(args.log_file, 'a')
            log_file.write("\n---------------------------------------------SCORING:{0}------------------------------------------------\n".format(args.method.upper()))
            log_file.write("Data: {0}\nMethod: {1}\nLigs dir: {2}\nResults dir: {3}\nRewrite: {4}\n\n"
                           .format(datetime.now().strftime("%d/%m/%Y %H:%M:%S"), args.method,
                                   args.ligs_dir, args.results_dir, args.rewrite))
            log_file.close()

            if args.method in ("nn2", "rf4") and not (args.receptor_file and os.path.exists(args.receptor_file)):
                fail("Receptor (pdbqt) not found")
            if args.method in ("onion", "planet", "pignet2") and not (args.receptor_pdb_file and os.path.exists(args.receptor_pdb_file)):
                fail("Receptor (pdb) not found")
            if args.method == "nn2" and not (args.nn2_script and os.path.exists(args.nn2_script)):
                fail("NNScore2 script not found")
            if args.method == "rf4" and not (args.rf4 and os.path.exists(args.rf4)):
                fail("RF-Score4 executable not found")
            if args.method == "rf4" and not (args.rf4_model and os.path.exists(args.rf4_model)):
                fail("RF-Score4 model not found")
            if not os.path.exists(args.ligs_dir):
                fail("Ligands dir not found")

            if not os.path.exists(args.results_dir):
                os.makedirs(args.results_dir)

            ext = LIGAND_EXT_BY_METHOD[args.method]
            for lig_path in glob.iglob(args.ligs_dir + '/*' + ext):
                ligs_queue.put(lig_path)

            ligs_num = ligs_queue.qsize()
            heartbeat(done_count, ligs_num)

            for rank in range(1, min(size_p, ligs_num + 1)):
                comm.send(ligs_queue.get(), dest=rank, tag=1)  # tag = 1 - do your job

            while not ligs_queue.empty():
                result_message, status = mpi_pool.recv_with_stall_timeout(
                    comm, stall_timeout_s=args.stall_timeout,
                    heartbeat_file=args.heartbeat_file, progress=lambda: (done_count, ligs_num))
                log_file = open(args.log_file, 'a')
                log_file.write(result_message + '\n')
                log_file.close()
                done_count += 1
                heartbeat(done_count, ligs_num)
                comm.send(ligs_queue.get(), dest=status.Get_source(), tag=1)

            for rank in range(1, min(size_p, ligs_num + 1)):
                result_message, status = mpi_pool.recv_with_stall_timeout(
                    comm, stall_timeout_s=args.stall_timeout,
                    heartbeat_file=args.heartbeat_file, progress=lambda: (done_count, ligs_num))
                log_file = open(args.log_file, 'a')
                log_file.write(result_message + '\n')
                log_file.close()
                done_count += 1
                heartbeat(done_count, ligs_num)

            for rank in range(1, size_p):
                comm.send(-1, dest=rank, tag=kill_tag)  # tag = kill_tag - finish your job

            log_file = open(args.log_file, 'a')
            log_file.write('\n--------------------------------------------FINISHED------------------------------------------------\n')
            log_file.close()
            heartbeat(done_count, ligs_num, finished=True)
            print("Scoring ({0}) finished successfully!".format(args.method))
        except Exception as e:
            log_file = open(args.log_file, 'a')
            log_file.write('STALLED/ERROR: {0}\n'.format(e))
            log_file.close()
            heartbeat(done_count, None, error=str(e))
            for rank in range(1, size_p):
                comm.send(-1, dest=rank, tag=kill_tag)
            raise
    else:
        status = MPI.Status()
        while True:
            lig_path = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)

            if status.Get_tag() == kill_tag:
                break
            else:
                _score_one(args.method, args, lig_path, rank_p, comm)


if __name__ == '__main__':
    main()
