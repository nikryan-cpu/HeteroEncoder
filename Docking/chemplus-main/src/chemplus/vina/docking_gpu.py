"""
Модуль для GPU-докинга (Vina-GPU / QuickVina2-GPU / QuickVina-W-GPU,
семейство DeltaGroupNJUPT — https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1).

В отличие от docking_serial.py (один subprocess AutoDock Vina НА ЛИГАНД) у
Vina-GPU другой контракт: один batch-конфиг с ligand_directory/
output_directory обрабатывает всю папку лигандов за ОДИН запуск. Скоринг-
функция та же, что у обычного Vina (это ускоренные форки самого Vina/
QuickVina2, не другой алгоритм) — dockscore.csv и последующий консенсус-
рескоринг (RF-score4, NNScore2 в docking.py::sdf_dock) менять не пришлось.

Требуется собранный вручную бинарник Vina-GPU (Visual Studio + OpenCL из
установки CUDA/драйвера GPU + Boost — см. Docking/README.md) — в отличие от
CPU-Vina он не вендорится в репозиторий, платформенно-специфичная сборка
слишком тяжёлая и завязана на конкретное железо/драйверы этой машины.

ВАЖНО, не проверено на реальной сборке (см. план внедрения): как именно
Vina-GPU называет выходные PDBQT в output_directory. Если имена не совпадут
с тем, что дальше ждут pdbqt.get_top_model()/pdbqt_to_sdf() в docking.py —
маппинг имён нужно добавить сюда, в run_docking_gpu(), а не выше по цепочке.

Пример использования:
    from chemplus.vina import docking_gpu

    docking_gpu.run_docking_gpu(
        vina_gpu="/path/to/Vina-GPU.exe",
        receptor_file="receptor.pdbqt",
        ligands_dir="ligands_pdbqt/",
        out_dir="docked_results/",
        config_file="config.txt",     # тот же конфиг, что и у CPU-пути
        log_file="docking_gpu.log",
        thread_count=8000,
    )
"""

import os
import subprocess
import time
from datetime import datetime

# Поля обычного Vina-конфига, которые нужны batch-конфигу Vina-GPU — те же
# самые, что уже пишет CPU-путь (см. Docking/README.md, "center_x/y/z" и
# "size_x/y/z"), поэтому отдельного формата конфига под GPU не заводим.
_REQUIRED_BOX_KEYS = ("center_x", "center_y", "center_z", "size_x", "size_y", "size_z")


def _parse_vina_config(config_file):
    """Читает key = value из обычного Vina-конфига (тот же файл, что уже
    использует CPU serial-путь), игнорируя пустые строки и комментарии."""
    values = {}
    with open(config_file, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            key, _, val = line.partition("=")
            values[key.strip()] = val.strip()
    return values


def run_docking_gpu(vina_gpu, receptor_file, ligands_dir, out_dir, config_file,
                     log_file, thread_count=8000):
    """
    Выполнить GPU-докинг всех PDBQT-молекул в директории ОДНИМ batch-вызовом.

    Параметры:
        vina_gpu (str): путь к собранному Vina-GPU/QuickVina2-GPU исполняемому файлу.

        receptor_file (str): путь к PDBQT рецептора (тот же файл, что и у CPU-пути).

        ligands_dir (str): директория с PDBQT лигандов — тот же вход, что и
                          у docking_serial.run_docking(), готовится общим
                          для CPU/GPU шагом SDF->PDB->PDBQT в docking.py::sdf_dock.

        out_dir (str): директория для докованных PDBQT (создаётся, если её нет).

        config_file (str): обычный Vina-конфиг (receptor/center_x,y,z/size_x,y,z) —
                          читаем из него box-параметры, а не задаём заново.

        log_file (str): путь к лог-файлу (дописывается, как и у CPU-пути).

        thread_count (int): число GPU-потоков — параметр самого Vina-GPU,
                           не число CPU-ядер (см. апстрим README).

    Вызывает исключение если:
        - vina_gpu/receptor_file/ligands_dir не найдены
        - в config_file нет нужных полей бокса
        - сам Vina-GPU завершился с ненулевым кодом возврата
    """
    if not os.path.exists(vina_gpu):
        raise Exception("Vina-GPU не найден: " + vina_gpu)
    if not os.path.exists(receptor_file):
        raise Exception("Receptor not found: " + receptor_file)
    if not os.path.exists(ligands_dir):
        raise Exception("Ligands dir not found: " + ligands_dir)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    cfg = _parse_vina_config(config_file)
    missing = [k for k in _REQUIRED_BOX_KEYS if k not in cfg]
    if missing:
        raise Exception("В конфиге {0} нет полей: {1}".format(config_file, ", ".join(missing)))

    batch_config = os.path.join(out_dir, "vina_gpu_batch_config.txt")
    with open(batch_config, "w", encoding="utf-8") as f:
        f.write("receptor = {0}\n".format(receptor_file))
        f.write("ligand_directory = {0}\n".format(ligands_dir))
        f.write("output_directory = {0}\n".format(out_dir))
        for key in _REQUIRED_BOX_KEYS:
            f.write("{0} = {1}\n".format(key, cfg[key]))
        f.write("thread = {0}\n".format(thread_count))

    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    start_time = time.time()
    result = subprocess.run([vina_gpu, "--config", batch_config], capture_output=True, shell=False)
    spent_time = time.time() - start_time

    with open(log_file, "a") as log:
        log.write("\n-----------------------------------------GPU DOCKING-----------------------------------------\n")
        log.write("Data: {0}\nVina-GPU: {1}\nBatch config: {2}\nSpent time: {3}s\n\n".format(
            datetime.now().strftime("%d/%m/%Y %H:%M:%S"), vina_gpu, batch_config, round(spent_time, 1)))
        if result.returncode:
            log.write("FAILED - ERROR {0} {1}\n".format(
                result.returncode, result.stderr.decode("utf-8", errors="replace").strip()))
        else:
            log.write("SUCCESS\n" + result.stdout.decode("utf-8", errors="replace") + "\n")
        log.write("\n-------------------------------------------FINISHED-------------------------------------------\n")

    if result.returncode:
        raise Exception("Vina-GPU завершился с ошибкой {0}: {1}".format(
            result.returncode, result.stderr.decode("utf-8", errors="replace").strip()))

    print("GPU docking finished successfully!")
