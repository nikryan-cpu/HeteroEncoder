"""
Модуль для параллельной PDB->PDBQT конвертации с использованием MPI.

Раньше конвертация (chemplus.vina.pdbqt.pdb_dir_to_pdbqt) шла через
joblib.Parallel(n_jobs=os.cpu_count()) - это параллелит только ЛОКАЛЬНО, на
одной ноде, где физически исполняется главный процесс задачи. При заказе
нескольких узлов (Nodes>1 в JSDL) остальные простаивали всю конвертацию -
MPI (mpiexec -np cpu_count) запускался только позже, для самого Vina-докинга.

Этот модуль повторяет архитектуру chemplus.vina.docking_mpi (rank 0 -
диспетчер очереди и лог, rank>0 - воркеры), но раздаёт PDB-файлы на
конвертацию по всем заказанным узлам, а не только по ядрам одной ноды.

Использование:
    mpiexec -np 400 python -m chemplus.vina.pdbqt_mpi \\
        --pdb_dir ligands_pdb/ --pdbqt_dir ligands_pdbqt/ \\
        --mgl_python /path/to/pythonsh \\
        --log_file pdbqt_conversion.log --heartbeat_file heartbeat.txt \\
        --rewrite

Примечание: требует mpi4py, как и docking_mpi.
"""

from mpi4py import MPI
import glob
import os
import queue
import argparse
from datetime import datetime

from chemplus.vina import pdbqt as pdbqt_module
from chemplus.vina import mpi_pool

DEFAULT_STALL_TIMEOUT_S = 900


def create_parser():
    """ Парсер аргументов командной строки для MPI PDB->PDBQT конвертации. """
    parser = argparse.ArgumentParser(description="MPI program for PDB->PDBQT conversion", add_help=True)

    parser.add_argument('--pdb_dir', required=True, help="Directory with PDB files to convert")
    parser.add_argument('--pdbqt_dir', required=True, help="Directory for converted PDBQT files")
    parser.add_argument('--mgl_python', required=True, help="Path to MGLTools python interpreter (pythonsh)")
    parser.add_argument('--log_file', required=True, help="Path to log file")
    parser.add_argument('--heartbeat_file', default=None, help="Path to heartbeat file (progress + liveness)")
    parser.add_argument('--rewrite', action='store_true', help="Whether to overwrite existing PDBQT files")
    parser.add_argument('--stall_timeout', type=float, default=DEFAULT_STALL_TIMEOUT_S,
                        help="Seconds to wait for ANY worker response before aborting as stalled")

    return parser


def convert_one(rank_p, pdb_file, pdbqt_file, mgl_python, overwrite, comm):
    """
    Сконвертировать одну молекулу и отправить результат главному процессу.

    Переиспользует chemplus.vina.pdbqt.pdb_to_pdbqt - у неё уже есть свой
    таймаут (300с по умолчанию) на подпроцесс prepare_receptor4.py, здесь
    ничего не меняем.
    """
    mol_name = os.path.basename(pdb_file).split('.')[0]
    result = pdbqt_module.pdb_to_pdbqt(pdb_file, pdbqt_file, mgl_python, overwrite=overwrite, silent=True)

    if result == 1:
        res = "Processor {0}\t: SUCCESS - {1}".format(rank_p, mol_name)
        comm.send(res, dest=0, tag=2)  # tag = 2 - success
    else:
        # result - "mol_name | детали ошибки" (см. pdb_to_pdbqt) - без деталей
        # раньше по логу было не понять, чем именно недоволен prepare_ligand4.py.
        res = "Processor {0}\t: FAILED - {1}".format(rank_p, result)
        comm.send(res, dest=0, tag=3)  # tag = 3 - failed


def main():
    """
    Главная функция MPI-программы для параллельной PDB->PDBQT конвертации.

    Архитектура и протокол тегов - те же, что в chemplus.vina.docking_mpi:
    rank 0 раздаёт очередь PDB-файлов, собирает результаты и пишет лог; rank>0
    конвертируют по одному файлу за раз. Отличие от docking_mpi - ожидание
    результата от воркеров идёт через mpi_pool.recv_with_stall_timeout вместо
    блокирующего comm.recv, поэтому мёртвый воркер (упавший без ответа) не
    вешает весь прогон навсегда, а роняет задачу с понятной причиной в логе.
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
    pdb_queue = queue.Queue()

    if rank_p == 0:
        done_count = 0

        def heartbeat(done, total, **extra_fields):
            if args.heartbeat_file:
                extra = {"stage": "pdb2pdbqt"}
                extra.update(extra_fields)
                mpi_pool.write_heartbeat(args.heartbeat_file, done, total, extra=extra)

        try:
            log_dir = os.path.dirname(args.log_file)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir)
            log_file = open(args.log_file, 'a')
            log_file.write("\n---------------------------------------------PDB2PDBQT------------------------------------------------\n")
            log_file.write("Data: {0}\nMGL python: {1}\nPDB dir: {2}\nPDBQT dir: {3}\nRewrite: {4}\n\n"
                           .format(datetime.now().strftime("%d/%m/%Y %H:%M:%S"), args.mgl_python,
                                   args.pdb_dir, args.pdbqt_dir, args.rewrite))
            log_file.close()

            if not os.path.exists(args.mgl_python):
                log_file = open(args.log_file, 'a')
                log_file.write('MGL python not found\n')
                log_file.close()
                raise Exception("MGL python not found")

            if not os.path.exists(args.pdb_dir):
                log_file = open(args.log_file, 'a')
                log_file.write('PDB dir not found\n')
                log_file.close()
                raise Exception("PDB dir not found")

            if not os.path.exists(args.pdbqt_dir):
                os.makedirs(args.pdbqt_dir)

            def pdbqt_path_for(pdb_path):
                mol_name = os.path.basename(pdb_path).split('.')[0]
                return args.pdbqt_dir + os.sep + mol_name + ".pdbqt"

            for pdb_path in glob.iglob(args.pdb_dir + '/*.pdb'):
                pdb_queue.put(pdb_path)

            pdb_num = pdb_queue.qsize()
            heartbeat(done_count, pdb_num)

            for rank in range(1, min(size_p, pdb_num + 1)):
                pdb_path = pdb_queue.get()
                comm.send((pdb_path, pdbqt_path_for(pdb_path)), dest=rank, tag=1)  # tag = 1 - do your job

            while not pdb_queue.empty():
                result_message, status = mpi_pool.recv_with_stall_timeout(
                    comm, stall_timeout_s=args.stall_timeout,
                    heartbeat_file=args.heartbeat_file, progress=lambda: (done_count, pdb_num))
                log_file = open(args.log_file, 'a')
                log_file.write(result_message + '\n')
                log_file.close()
                done_count += 1
                heartbeat(done_count, pdb_num)
                pdb_path = pdb_queue.get()
                comm.send((pdb_path, pdbqt_path_for(pdb_path)), dest=status.Get_source(), tag=1)

            for rank in range(1, min(size_p, pdb_num + 1)):
                result_message, status = mpi_pool.recv_with_stall_timeout(
                    comm, stall_timeout_s=args.stall_timeout,
                    heartbeat_file=args.heartbeat_file, progress=lambda: (done_count, pdb_num))
                log_file = open(args.log_file, 'a')
                log_file.write(result_message + '\n')
                log_file.close()
                done_count += 1
                heartbeat(done_count, pdb_num)

            for rank in range(1, size_p):
                comm.send(-1, dest=rank, tag=kill_tag)  # tag = kill_tag - finish your job

            log_file = open(args.log_file, 'a')
            log_file.write('\n--------------------------------------------FINISHED------------------------------------------------\n')
            log_file.close()
            heartbeat(done_count, pdb_num, finished=True)
            print("PDB->PDBQT conversion finished successfully!")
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
            task = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)

            if status.Get_tag() == kill_tag:
                break
            else:
                pdb_path, pdbqt_path = task
                mol_name = os.path.basename(pdb_path).split('.')[0]
                # pdb_to_pdbqt() при overwrite=False и уже существующем pdbqt_file
                # молча возвращает None (не 1) - без этой проверки convert_one()
                # ошибочно отрапортовал бы такой файл как FAILED, а не пропуск.
                if os.path.isfile(pdbqt_path) and not args.rewrite:
                    comm.send("Processor {0}\t: ALREADY DONE - {1}".format(rank_p, mol_name), dest=0, tag=1)
                else:
                    convert_one(rank_p, pdb_path, pdbqt_path, args.mgl_python, args.rewrite, comm)


if __name__ == '__main__':
    main()
