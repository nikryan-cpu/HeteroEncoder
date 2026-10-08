"""
Общий helper для MPI worker-pool паттерна (rank 0 - диспетчер очереди и лога,
rank>0 - воркеры), используется chemplus.vina.docking_mpi и chemplus.vina.pdbqt_mpi.

Раньше rank 0 в обоих модулях ждал результат от воркеров через блокирующий
comm.recv(source=MPI.ANY_SOURCE, ...) - если воркер умирал молча (OOM, segfault,
убит планировщиком кластера) не отправив ответ, rank 0 висел в этом recv
НАВСЕГДА: задача оставалась в статусе RUNNING на UNICORE бесконечно, без exit
code и без объяснения причины (см. историю зависания докинга на 30+ часов).

recv_with_stall_timeout() - замена, которая умеет прервать ожидание и поднять
исключение, если никто не ответил за разумное время.
"""

import os
import time
import json


class StallTimeoutError(Exception):
    """Ни один воркер не прислал результат за stall_timeout_s - похоже, воркер
    умер молча, не отправив ответ, и без этого таймаута rank 0 завис бы в
    comm.recv() навсегда."""
    pass


def recv_with_stall_timeout(comm, stall_timeout_s=900, poll_interval_s=0.2,
                             heartbeat_file=None, heartbeat_interval_s=60, progress=None):
    """
    Замена блокирующему comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status).

    Вместо блокирующего recv крутит comm.Iprobe(...) в цикле - так можно
    засечь, что ни один воркер не отвечает дольше stall_timeout_s, и прервать
    ожидание вместо зависания навсегда.

    heartbeat_file/progress (опционально): пока ждём ответ (даже если за
    heartbeat_interval_s ничего не пришло), не реже heartbeat_interval_s
    обновляет heartbeat-файл текущим прогрессом - чтобы "свежесть" файла сама
    по себе означала "главный процесс жив и крутит цикл", а не только
    "последний результат пришёл недавно". progress - функция без аргументов,
    возвращающая (done, total).

    Возвращает (message, status) - как обычный comm.recv(..., status=status).
    Поднимает StallTimeoutError, если за stall_timeout_s не пришло ни одного
    сообщения ни от одного воркера.
    """
    from mpi4py import MPI

    status = MPI.Status()
    waited = 0.0
    since_heartbeat = 0.0
    while True:
        if comm.Iprobe(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status):
            message = comm.recv(source=status.Get_source(), tag=status.Get_tag(), status=status)
            return message, status

        time.sleep(poll_interval_s)
        waited += poll_interval_s
        since_heartbeat += poll_interval_s

        if heartbeat_file and since_heartbeat >= heartbeat_interval_s:
            done, total = progress() if callable(progress) else (None, None)
            write_heartbeat(heartbeat_file, done, total)
            since_heartbeat = 0.0

        if waited >= stall_timeout_s:
            raise StallTimeoutError(
                "Ни один воркер не ответил за %.0fс (ожидали хотя бы одного из работающих процессов)"
                % stall_timeout_s
            )


def heartbeat_path(work_dir, sdf_name):
    """
    Единое имя heartbeat-файла на весь job (PDB->PDBQT + докинг + все 5 стадий
    скоринга пишут в один и тот же файл, просто меняя "stage"). Привязано к
    sdf_name, а не общее на весь сайт (как было раньше, "work_dir/heartbeat.txt")
    - при нескольких задачах на одном сайте общее имя не давало понять, чей
    именно это heartbeat/прогресс.

    Используется в chemplus.vina.docking (sdf_dock, run_docking,
    run_pdbqt_conversion_mpi, run_scoring_mpi) и chemplus.unicore.docking
    (get_docking_progress, get_scoring_progress) - оба места обязаны считать
    имя одинаково, поэтому вынесено сюда одной функцией, а не дублируется.
    """
    return work_dir + "/heartbeat_" + sdf_name + ".txt"


def write_heartbeat(heartbeat_file, done, total, extra=None):
    """
    Атомарно (os.replace - тот же паттерн, что gui/runner.py использует для
    job.json) пишет heartbeat-файл с timestamp + счётчиками прогресса.

    Вызывается на каждый полученный от воркера результат и не реже раза в
    ~60с даже без новых результатов (см. recv_with_stall_timeout) - чтобы
    проверяющий скрипт (get_docking_progress) видел "последняя активность: Nс
    назад" вместо необходимости листать таймстампы файлов на сервере вручную.
    """
    payload = {"timestamp": time.time(), "done": done, "total": total}
    if extra:
        payload.update(extra)

    tmp_path = heartbeat_file + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp_path, heartbeat_file)
