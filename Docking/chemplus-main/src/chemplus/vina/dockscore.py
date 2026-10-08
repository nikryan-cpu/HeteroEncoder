import os
import sys
import glob
import subprocess
import math
import pandas as pd
from joblib import Parallel, delayed
from pathlib import Path
import csv

#J/(K*mol) / kcal/J -> kcal/(K*mol)
kcal_to_jole = 4184
# Universal gas constant
R = 8.31432
# Temperature, K
T = 298.5

def collect_vina_results(ligs_dir):
    if not os.path.exists(ligs_dir):
        raise Exception("Ligands dir doesn't exists")
    
    results_list = []
    for lig_file in glob.glob(ligs_dir + os.sep + '*.pdbqt'):
        with open(lig_file, 'r') as f:
            for line in f.readlines():
                if line.startswith("REMARK VINA RESULT:"):
                    energy = float(line[len("REMARK VINA RESULT:"):].split()[0])
                    break
            ligand_score_info = {
                'Name': os.path.basename(lig_file).split(".")[0],
                'E_vina, kcal/mol': energy,
                'pKd_vina': - energy * kcal_to_jole / R / T / math.log(10)
            }
            results_list.append(ligand_score_info)
    
    return pd.DataFrame(results_list)


def execute_nn2(ligand_file, receptor_file, nn2_script, result_file):
    """
    Run NNScore2.py
    
    Arguments:
    ligand_file -- filepath of the .pdbqt file of the ligand to be scored by RF-score4
    receptor_file -- filepath to the .pdbqt file of the receptor 
    nn2_script -- path to NNScore2.py
    result_file -- file for NNScore2.py results

    """
    with open(result_file, 'w') as fout:
        subprocess.run([sys.executable, nn2_script, "-receptor", receptor_file, "-ligand", ligand_file], stdout=fout)

def execute_nn2_dir(nn2_script, receptor_file, ligs_dir, results_dir, cpu_count, rewrite=True):
    if not os.path.exists(nn2_script):
        raise Exception("Path to NNScore2.py doesn't exists")
    
    if not os.path.exists(receptor_file):
        raise Exception("Path to receptor doesn't exists")
    
    if not os.path.exists(ligs_dir):
        raise Exception("Path to ligands directory doesn't exists")
    
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    ligand_files = glob.glob(ligs_dir + os.sep + '*.pdbqt')
    ligand_files_to_nn2 = {}
    
    if rewrite:
        for lig_file in ligand_files:
            lig_nn2_result_path = results_dir + os.sep + os.path.basename(lig_file).split(".")[0] + '.txt'
            ligand_files_to_nn2[lig_file] = lig_nn2_result_path
    else:
        results_dir_files = glob.glob(results_dir + os.sep + '*.txt')
        for lig_file in ligand_files:
            lig_nn2_result_path = results_dir + os.sep + os.path.basename(lig_file).split(".")[0] + '.txt'
            if lig_nn2_result_path not in results_dir_files or Path(lig_nn2_result_path).stat().st_size == 0:
                ligand_files_to_nn2[lig_file] = lig_nn2_result_path

    print('Detected {0} unprocessed by NNScore2 of {1} given ligands'.format(len(ligand_files_to_nn2), len(ligand_files)))

    cpu_count = min(os.cpu_count(), cpu_count)
    nn2_results = Parallel(n_jobs=cpu_count)(delayed(execute_nn2)(lig_file, receptor_file, nn2_script, ligand_files_to_nn2[lig_file]) for lig_file in ligand_files_to_nn2)
                                          
def collect_nn2_results(results_dir):
    if not os.path.exists(results_dir):
        raise Exception("NNScore2 results dir doesn't exists")

    results_list = []
    
    for result_file in glob.glob(results_dir + os.sep + '*.txt'):
        with open(result_file, 'r') as f:
            while True:
                line = f.readline()
                if len(line) == 0: 
                    break
                if "AVERAGE SCORE OF ALL 20 NETWORKS, BY POSE" in line:
                    break
            f.readline()
            f.readline()
            line = f.readline()
            splitted_line = line.split('|')
            if len(splitted_line) < 3:
                continue
            pKd = float(splitted_line[2])
            ligand_score_info = {
                'Name': os.path.basename(result_file).split(".")[0],
                'pKd_nn2': pKd
            }
            results_list.append(ligand_score_info)
    
    return pd.DataFrame(results_list)
    

def execute_rf4(ligand_file, receptor_file, rf4, rf4_model, result_file):
    """
    Run rf-score4
    
    Arguments:
    ligand_file -- filepath of the .pdbqt file of the ligand to be scored by RF-score4
    receptor_file -- filepath to the .pdbqt file of the receptor 
    rf4_exe -- path to RF-score4 executable
    rf4_model -- path to RF-score4 trained random forest model file
    result_file -- file for RF-score4 results

    """
    with open(result_file, 'w') as fout:
        subprocess.run([rf4, rf4_model, receptor_file, ligand_file], stdout=fout)

def execute_rf4_dir(rf4, rf4_model, receptor_file, ligs_dir, results_dir, cpu_count, rewrite=True): 
    if not os.path.exists(rf4):
        raise Exception("Path to RF4 doesn't exists")
    
    if not os.path.exists(rf4_model):
        raise Exception("Path to RF4 model doesn't exists")
    
    if not os.path.exists(receptor_file):
        raise Exception("Path to receptor doesn't exists")
    
    if not os.path.exists(ligs_dir):
        raise Exception("Path to ligands directory doesn't exists")
    
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    ligand_files = glob.glob(ligs_dir + os.sep + '*.pdbqt')
    ligand_files_to_rf4 = {}
    
    if rewrite:
        for lig_file in ligand_files:
            lig_rf4_result_path = results_dir + os.sep + os.path.basename(lig_file).split(".")[0] + '.txt'
            ligand_files_to_rf4[lig_file] = lig_rf4_result_path
    else:
        results_dir_files = glob.glob(results_dir + os.sep + '*.txt')
        for lig_file in ligand_files:
            lig_rf4_result_path = results_dir + os.sep + os.path.basename(lig_file).split(".")[0] + '.txt'
            if lig_rf4_result_path not in results_dir_files or Path(lig_rf4_result_path).stat().st_size == 0:
                ligand_files_to_rf4[lig_file] = lig_rf4_result_path

    print('Detected {0} unprocessed by RF-Score4 of {1} given ligands'.format(len(ligand_files_to_rf4), len(ligand_files)))
    
    cpu_count = min(os.cpu_count(), cpu_count)
    rf4_results = Parallel(n_jobs=cpu_count)(delayed(execute_rf4)(ligand_file, receptor_file, rf4, rf4_model, ligand_files_to_rf4[ligand_file]) for ligand_file in ligand_files_to_rf4)

def collect_rf4_results(results_dir):
    if not os.path.exists(results_dir):
        raise Exception("RF-Score4 results dir doesn't exists")

    results_list = []
    
    for result_file in glob.glob(results_dir + os.sep + '*.txt'):
        with open(result_file,'r') as f:
            line = f.readline()
            pKd = float(line)
            ligand_score_info = {
                'Name': os.path.basename(result_file).split(".")[0],
                'pKd_rf4': pKd
            }                
            results_list.append(ligand_score_info)
    
    return pd.DataFrame(results_list)

def onion_predict_pKd(protein_pdb_path, ligand_path):
    python_exec="/share/bio/data/scoring_functions/OnionNet-2/env/bin/python"
    python_script="/share/bio/data/scoring_functions/OnionNet-2/source/scoring/predict.py"
    scaler_fpath="/share/bio/data/scoring_functions/OnionNet-2/source/models/train_scaler.scaler"
    model_fpath="/share/bio/data/scoring_functions/OnionNet-2/source/models/62shell_saved-model.h5"

    cmd_args = [python_exec, python_script, "-rec_fpath", protein_pdb_path, "-lig_fpath", ligand_path, 
                "-scaler", scaler_fpath, "-model", model_fpath]

    result = subprocess.run(cmd_args, capture_output=True, shell=False)

    if result.returncode:
        return result.stderr.decode("utf-8").strip()
    else:
        score_out = result.stdout.decode("utf-8").strip()
        return float(score_out)

def execute_onion_dir(protein_pdb_file, pdb_ligs_dir, cpu_count):
    ligand_files = glob.glob(pdb_ligs_dir + os.sep + '*.pdb')

    cpu_count = min(os.cpu_count(), cpu_count)
    ligand_names = [os.path.basename(ligand_file).split(".")[0] for ligand_file in ligand_files]
    onion_results = Parallel(n_jobs=cpu_count)(delayed(onion_predict_pKd)(protein_pdb_file, ligand_file) for ligand_file in ligand_files)
    df = pd.DataFrame({'Name': ligand_names, 'pKd_on2': onion_results})
    return df

def execute_onion(ligand_file, receptor_pdb_file, result_file):
    """
    Как onion_predict_pKd(), но сохраняет результат в файл. Раньше OnionNet2
    был единственным из 5 методов без персистентных result-файлов (только
    in-memory через joblib) - это не позволяло ни rewrite=False resume, ни
    MPI-диспетчинг по файлам результатов, как у остальных 4 методов (см.
    chemplus.vina.scoring_mpi).

    Возвращает (ok: bool, detail: str|None) - detail заполнен только при ok=False.
    """
    result = onion_predict_pKd(receptor_pdb_file, ligand_file)
    if isinstance(result, float):
        with open(result_file, 'w') as f:
            f.write(str(result) + "\n")
        return True, None
    return False, str(result)

def collect_onion_results(results_dir):
    """Зеркало collect_rf4_results() - один float на *.txt файл."""
    if not os.path.exists(results_dir):
        raise Exception("OnionNet-2 results dir doesn't exists")

    results_list = []
    for result_file in glob.glob(results_dir + os.sep + '*.txt'):
        with open(result_file, 'r') as f:
            line = f.readline()
            pKd = float(line)
            results_list.append({
                'Name': os.path.basename(result_file).split(".")[0],
                'pKd_on2': pKd
            })
    return pd.DataFrame(results_list)

def planet_result_path(receptor_pdb_file, ligand_file, result_dir):
    """Единая точка правды для имени файла результата PLANET - используется и
    при запуске (run_planet), и при сборе результатов (collect_planet_results),
    и MPI-диспетчером (scoring_mpi.py), чтобы формула не разъехалась в трёх местах."""
    return "{0}/{1}_{2}.csv".format(result_dir,
        os.path.basename(receptor_pdb_file).split('.')[0], os.path.basename(ligand_file).split('.')[0])

def run_planet(receptor_pdb_file, ligand_file, result_dir):
    """
    Только запуск PLANET_run.py + проверка, что появился ожидаемый .csv - без
    парсинга (парсинг - parse_planet_result()). Разделено на "запуск" и
    "разбор" ради MPI-диспетчинга (chemplus.vina.scoring_mpi): там на каждую
    молекулу нужно только "получилось/не получилось", а собирать и парсить
    результаты всех молекул сразу после MPI-прогона - дело
    collect_planet_results().

    Возвращает (ok: bool, detail: str|None).
    """
    python_exec = "/share/bio/data/scoring_functions/PLANET/env/bin/python"
    python_script = "/share/bio/data/scoring_functions/PLANET/source/PLANET_run.py"
    prefix = "{0}/{1}_{2}".format(result_dir,
        os.path.basename(receptor_pdb_file).split('.')[0], os.path.basename(ligand_file).split('.')[0])
    cmd_args = [python_exec, python_script, "-p", receptor_pdb_file, "-l", ligand_file, "-m", ligand_file, "--prefix", prefix]

    result = subprocess.run(cmd_args, capture_output=True, shell=False)
    if result.returncode:
        return False, result.stderr.decode('utf-8').strip()

    path_to_result = planet_result_path(receptor_pdb_file, ligand_file, result_dir)
    if os.path.isfile(path_to_result) and os.path.getsize(path_to_result) > 0:
        return True, None
    return False, "no output produced"

def parse_planet_result(csv_path):
    """Чистый разбор уже готового .csv PLANET в pKd - логика без изменений,
    просто вынесена из былой planet_predict_pKd() отдельно от запуска подпроцесса."""
    with open(csv_path, newline='') as csvfile:
        rows = [row for row in csv.reader(csvfile, delimiter=',')]
        num = len(rows)
        if num == 2:
            return rows[1][-1]
        if num > 2:
            print("Several molecules are estimated. Can't return one score.")
            return None
        else:
            print(f"The results for are incorrect.")
            return None

def planet_predict_pKd(protein_pdb_path, ligand_path, result_dir):
    """Сохранена для execute_planet_dir() (joblib/serial-путь, см. run_dockscore
    serial=True) - тонкая обёртка над run_planet() + parse_planet_result()."""
    ok, detail = run_planet(protein_pdb_path, ligand_path, result_dir)
    if not ok:
        return detail
    return parse_planet_result(planet_result_path(protein_pdb_path, ligand_path, result_dir))

def execute_planet_dir(protein_pdb_file, sdf_ligs_dir, result_dir, cpu_count):
    ligand_files = glob.glob(sdf_ligs_dir + os.sep + '*.sdf')

    cpu_count = min(os.cpu_count(), cpu_count)
    ligand_names = [os.path.basename(ligand_file).split(".")[0] for ligand_file in ligand_files]
    planet_results = Parallel(n_jobs=cpu_count)(delayed(planet_predict_pKd)(protein_pdb_file, ligand_file, result_dir) for ligand_file in ligand_files)
    df = pd.DataFrame({'Name': ligand_names, 'pKd_pl': planet_results})
    return df

def collect_planet_results(results_dir, receptor_pdb_file):
    """После MPI-прогона (--method planet) собирает все *.csv в один DataFrame."""
    prefix = os.path.basename(receptor_pdb_file).split('.')[0] + "_"
    results_list = []
    for result_file in glob.glob(results_dir + os.sep + prefix + '*.csv'):
        name = os.path.basename(result_file)[len(prefix):-len(".csv")]
        value = parse_planet_result(result_file)
        if value is None:
            continue
        results_list.append({'Name': name, 'pKd_pl': value})
    return pd.DataFrame(results_list)

def pignet2_result_path(receptor_pdb_file, ligand_file, result_dir):
    """Единая точка правды для имени файла результата PIGNet2 - см. planet_result_path."""
    return "{0}/{1}_{2}.txt".format(result_dir,
        os.path.basename(receptor_pdb_file).split('.')[0], os.path.basename(ligand_file).split('.')[0])

def run_pignet2(receptor_pdb_file, ligand_file, result_dir):
    """Только запуск predict.py PIGNet2 + проверка, что появился .txt - без
    парсинга (parse_pignet2_result()). См. run_planet() - тот же принцип
    разделения запуска и разбора ради MPI-диспетчинга.

    Возвращает (ok: bool, detail: str|None)."""
    python_exec = "/share/bio/data/scoring_functions/PIGNet2/env/bin/python"
    python_script = "/share/bio/data/scoring_functions/PIGNet2/source/src/exe/predict.py"
    model_fpath = "/share/bio/data/scoring_functions/PIGNet2/source/src/ckpt/pda_0.pt"
    output_fpath = pignet2_result_path(receptor_pdb_file, ligand_file, result_dir)

    cmd_args = [
        python_exec, python_script, model_fpath, "-p", receptor_pdb_file, "-l", ligand_file,
        "-o", output_fpath, "--no-prot-pdb", "--no-prot-sdf"
    ]
    result = subprocess.run(cmd_args, capture_output=True, shell=False)
    if result.returncode:
        return False, result.stderr.decode('utf-8').strip()
    if os.path.isfile(output_fpath) and os.path.getsize(output_fpath) > 0:
        return True, None
    return False, "no output produced"

def parse_pignet2_result(output_fpath):
    """Чистый разбор уже готового .txt PIGNet2 (kcal/mol -> pKd) - логика без
    изменений, вынесена из былой pignet2_predict_pKd()."""
    with open(output_fpath, "r") as f:
        first_line = f.readline().strip().split()
        if len(first_line) > 1:
            return -(float(first_line[2])) * kcal_to_jole / R / T / math.log(10)
    return None

def pignet2_predict_pKd(protein_pdb_path, ligand_path, result_dir):
    """Сохранена для execute_pignet2_dir() (joblib/serial-путь) - тонкая
    обёртка над run_pignet2() + parse_pignet2_result()."""
    ok, detail = run_pignet2(protein_pdb_path, ligand_path, result_dir)
    if not ok:
        return detail
    try:
        return parse_pignet2_result(pignet2_result_path(protein_pdb_path, ligand_path, result_dir))
    except Exception as e:
        return f"Reading error {pignet2_result_path(protein_pdb_path, ligand_path, result_dir)}: {e}"

def execute_pignet2_dir(protein_pdb_file, sdf_ligs_dir, result_dir, cpu_count):
    ligand_files = glob.glob(sdf_ligs_dir + os.sep + '*.sdf')

    cpu_count = min(os.cpu_count(), cpu_count)
    ligand_names = [os.path.basename(ligand_file).split(".")[0] for ligand_file in ligand_files]
    pignet2_results = Parallel(n_jobs=cpu_count)(delayed(pignet2_predict_pKd)(protein_pdb_file, ligand_file, result_dir) for ligand_file in ligand_files)
    df = pd.DataFrame({'Name': ligand_names, 'pKd_pn2': pignet2_results})
    return df

def collect_pignet2_results(results_dir, receptor_pdb_file):
    """После MPI-прогона (--method pignet2) собирает все *.txt в один DataFrame."""
    prefix = os.path.basename(receptor_pdb_file).split('.')[0] + "_"
    results_list = []
    for result_file in glob.glob(results_dir + os.sep + prefix + '*.txt'):
        name = os.path.basename(result_file)[len(prefix):-len(".txt")]
        try:
            value = parse_pignet2_result(result_file)
        except Exception:
            continue
        if value is None:
            continue
        results_list.append({'Name': name, 'pKd_pn2': value})
    return pd.DataFrame(results_list)

def _collect_or_warn(df, method_name):
    """
    Раньше 0 результатов у любого из 5 методов скоринга роняли весь
    run_dockscore() целиком (raise Exception) - даже если это просто один
    сломанный внешний инструмент (например, повреждённый/временно недоступный
    файл модели на кластере - см. историю с OnionNet-2 62shell_saved-model.h5),
    а не проблема с самим докингом. На многодневном прогоне это стоило бы
    результатов уже отработавших методов и самого докинга - слишком дорого за
    один нестабильный внешний метод.

    Теперь: если метод дал 0 результатов - печатаем предупреждение и
    возвращаем None (run_dockscore() просто пропустит этот метод при сборке
    финального dockscore.csv - там не будет его колонки, а не будет полного
    краха). Полностью пустой набор возвращаем как есть (не None), если он не
    пуст - раз хоть что-то посчиталось, ошибка не тотальная.
    """
    if not df.shape[0]:
        print(f"[!] ВНИМАНИЕ: 0 результатов для {method_name} - пропускаю этот метод, "
              f"dockscore.csv будет собран без его колонки")
        return None
    return df


def run_dockscore(nn2_script, rf4, rf4_model, receptor_file, work_dir, ligs_dir, cpu_count=1, rewrite=True,
                  serial=False, heartbeat_file=None, sdf_name=None, skip_methods=None):
    """
    Полный цикл пост-докинг скоринга: Vina (уже посчитан докингом) -> NNScore2
    -> RF-Score4 -> OnionNet2 -> PLANET -> PIGNet2 -> merge -> dockscore.csv.

    serial=False (по умолчанию, как и у sdf_dock()): каждый из 5 методов
    распределяется по MPI на все заказанные узлы через
    chemplus.vina.docking.run_scoring_mpi() (см. chemplus.vina.scoring_mpi) -
    раньше вся эта стадия шла только через joblib.Parallel на одной ноде, а
    остальные заказанные узлы всё это время простаивали.
    serial=True: старый локальный путь через joblib.Parallel (execute_*_dir) -
    для тестирования без MPI/conda-окружения "chem", как docking_serial.py
    рядом с docking_mpi.py.

    Папки результатов и heartbeat названы по sdf_name (а не общие на весь сайт,
    как раньше) - иначе на сайте с несколькими задачами не различить, чей это
    nn2_results/planet_results/heartbeat.

    sdf_name (опционально): по умолчанию выводится из ligs_dir (basename до
    "_top_model") - так и должно быть в продовой докинг-задаче, где ligs_dir
    физически уникален на sdf-файл. Но chemplus/tasks/scoring.py (см.
    Docking/scoring_smoketest.py) переиспользует ОДИН и тот же готовый
    ligs_dir между независимыми прогонами, чтобы не гонять докинг заново -
    тогда без явного sdf_name все они делят одно имя results_dir/heartbeat/
    лога, и проверка прогресса нового прогона показывает застрявшие данные
    от предыдущего (см. Docking/check_results.py). Явный sdf_name даёт
    каждому прогону свою изолированную папку, не трогая физический ligs_dir.

    skip_methods (опционально): множество/список из {"nn2","rf4","onion",
    "planet","pignet2"} - методы, которые нужно ПОЛНОСТЬЮ пропустить (ни
    единого вызова, даже "проверить и пропустить как уже готовое"). Нужен для
    случая стабильно сломанного внешнего инструмента на кластере (см. историю
    OnionNet-2 и файл 62shell_saved-model.h5: I/O error на КАЖДОЙ молекуле,
    не отдельный сбой) - без этого параметра `_collect_or_warn` всё равно
    корректно не уронит весь прогон, но MPI-диспетчер потратит реальное время
    кластера, гоняя заведомо обречённые вызовы по всем молекулам. Пропущенный
    метод просто не даёт колонку в итоговом dockscore.csv - как и при 0
    результатах через _collect_or_warn.
    """
    skip_methods = set(skip_methods or ())
    if not os.path.exists(work_dir):
        os.makedirs(work_dir)

    df_vina = collect_vina_results(ligs_dir)

    ligs_base = ligs_dir.split("_top_model")[0]
    if sdf_name is None:
        sdf_name = os.path.basename(ligs_base)
    protein_pdb_file = receptor_file.split(".")[0] + ".pdb"
    pdb_ligs_dir = ligs_base + "_pdb_format"
    sdf_ligs_dir = ligs_base + "_sdf_format"

    nn2_results_dir = work_dir + os.sep + sdf_name + "_nn2_results"
    rf4_results_dir = work_dir + os.sep + sdf_name + "_rf4_results"
    onion_results_dir = work_dir + os.sep + sdf_name + "_onion_results"
    pl_result_dir = work_dir + os.sep + sdf_name + "_planet_results"
    pn2_result_dir = work_dir + os.sep + sdf_name + "_pn2_results"

    if serial:
        if "nn2" in skip_methods:
            df_nn2 = None
        else:
            execute_nn2_dir(nn2_script, receptor_file, ligs_dir, nn2_results_dir, cpu_count, rewrite)
            df_nn2 = _collect_or_warn(collect_nn2_results(nn2_results_dir), "NNScore2")

        if "rf4" in skip_methods:
            df_rf4 = None
        else:
            execute_rf4_dir(rf4, rf4_model, receptor_file, ligs_dir, rf4_results_dir, cpu_count, rewrite)
            df_rf4 = _collect_or_warn(collect_rf4_results(rf4_results_dir), "RF-Score4")

        if "onion" in skip_methods:
            df_on2 = None
        else:
            df_on2 = _collect_or_warn(execute_onion_dir(protein_pdb_file, pdb_ligs_dir, cpu_count), "OnionNet2")

        if "planet" in skip_methods:
            df_pl = None
        else:
            if not os.path.exists(pl_result_dir):
                os.makedirs(pl_result_dir)
            df_pl = _collect_or_warn(execute_planet_dir(protein_pdb_file, sdf_ligs_dir, pl_result_dir, cpu_count), "PLANET")

        if "pignet2" in skip_methods:
            df_pn2 = None
        else:
            if not os.path.exists(pn2_result_dir):
                os.makedirs(pn2_result_dir)
            df_pn2 = _collect_or_warn(execute_pignet2_dir(protein_pdb_file, sdf_ligs_dir, pn2_result_dir, cpu_count), "PIGNet2")
    else:
        # Ленивый импорт: chemplus.vina.docking уже импортирует dockscore на
        # уровне модуля - импорт docking здесь же наверху файла зациклил бы
        # загрузку (docking -> dockscore -> docking).
        from chemplus.vina import docking as _docking
        from chemplus.vina.mpi_pool import heartbeat_path
        heartbeat_file = heartbeat_file or heartbeat_path(work_dir, sdf_name)

        if "nn2" in skip_methods:
            df_nn2 = None
        else:
            _docking.run_scoring_mpi(method="nn2", ligs_dir=ligs_dir, results_dir=nn2_results_dir,
                                     log_file=work_dir + os.sep + sdf_name + "_nn2_log.txt",
                                     cpu_count=cpu_count, receptor_file=receptor_file, nn2_script=nn2_script,
                                     rewrite=rewrite, heartbeat_file=heartbeat_file)
            df_nn2 = _collect_or_warn(collect_nn2_results(nn2_results_dir), "NNScore2")

        if "rf4" in skip_methods:
            df_rf4 = None
        else:
            _docking.run_scoring_mpi(method="rf4", ligs_dir=ligs_dir, results_dir=rf4_results_dir,
                                     log_file=work_dir + os.sep + sdf_name + "_rf4_log.txt",
                                     cpu_count=cpu_count, receptor_file=receptor_file, rf4=rf4, rf4_model=rf4_model,
                                     rewrite=rewrite, heartbeat_file=heartbeat_file)
            df_rf4 = _collect_or_warn(collect_rf4_results(rf4_results_dir), "RF-Score4")

        if "onion" in skip_methods:
            df_on2 = None
        else:
            _docking.run_scoring_mpi(method="onion", ligs_dir=pdb_ligs_dir, results_dir=onion_results_dir,
                                     log_file=work_dir + os.sep + sdf_name + "_onion_log.txt",
                                     cpu_count=cpu_count, receptor_pdb_file=protein_pdb_file,
                                     rewrite=rewrite, heartbeat_file=heartbeat_file)
            df_on2 = _collect_or_warn(collect_onion_results(onion_results_dir), "OnionNet2")

        if "planet" in skip_methods:
            df_pl = None
        else:
            _docking.run_scoring_mpi(method="planet", ligs_dir=sdf_ligs_dir, results_dir=pl_result_dir,
                                     log_file=work_dir + os.sep + sdf_name + "_planet_log.txt",
                                     cpu_count=cpu_count, receptor_pdb_file=protein_pdb_file,
                                     rewrite=rewrite, heartbeat_file=heartbeat_file)
            df_pl = _collect_or_warn(collect_planet_results(pl_result_dir, protein_pdb_file), "PLANET")

        if "pignet2" in skip_methods:
            df_pn2 = None
        else:
            _docking.run_scoring_mpi(method="pignet2", ligs_dir=sdf_ligs_dir, results_dir=pn2_result_dir,
                                     log_file=work_dir + os.sep + sdf_name + "_pignet2_log.txt",
                                     cpu_count=cpu_count, receptor_pdb_file=protein_pdb_file,
                                     rewrite=rewrite, heartbeat_file=heartbeat_file)
            df_pn2 = _collect_or_warn(collect_pignet2_results(pn2_result_dir, protein_pdb_file), "PIGNet2")

    if not any(df is not None for df in (df_nn2, df_rf4, df_on2, df_pl, df_pn2)):
        raise Exception("Ни один из 5 методов скоринга не дал результатов - похоже, сломано что-то "
                        "более фундаментальное (докинг/top_model), а не один внешний инструмент")

    for df_extra in (df_nn2, df_rf4, df_on2, df_pl, df_pn2):
        if df_extra is not None:
            df_vina = df_vina.merge(df_extra, how='left', on=['Name'])

    df_vina = df_vina.sort_values(by=['E_vina, kcal/mol'], ascending=True)
    
    results_filename = work_dir + os.sep + "dockscore.csv"
    df_vina.to_csv(results_filename, index=False)
