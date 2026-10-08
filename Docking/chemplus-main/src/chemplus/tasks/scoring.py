"""
Точка входа для запуска ТОЛЬКО стадии скоринга (chemplus.vina.dockscore.
run_dockscore) на кластере, в обход полного докинга.

Нужна для быстрой итерации при разработке/проверке scoring_mpi.py: полный
chemplus.tasks.docking каждый раз заново гоняет SDF->PDB->PDBQT->Vina->
top_model->SDF, прежде чем дойти до скоринга - на масштабе даже небольшого
smoke-test'а это медленно. Здесь вместо этого ожидается уже готовый
<sdf_name>_top_model (плюс _pdb_format/_sdf_format рядом с ним, см.
chemplus.vina.docking.sdf_dock) - заранее залитый на сервер результат
докинга нескольких молекул, см. Docking/scoring_smoketest.py.

Использование:
    python -m chemplus.tasks.scoring --work_dir W --receptor R.pdbqt \\
        --ligs_dir W/sdf_name_top_model --cpu_count N [--rewrite] [--serial]
"""

import os
import argparse
from chemplus.vina import docking
from chemplus.vina import dockscore


def create_parser():
    """ Function for creating command line arguments parser. """
    parser = argparse.ArgumentParser(description="SCORING", add_help=True)

    parser.add_argument('--work_dir', required=True, help="Working directory")
    parser.add_argument('--receptor', required=True, help="Receptor file in PDBQT format")
    parser.add_argument('--ligs_dir', required=True,
                        help="Директория <sdf_name>_top_model с уже готовыми лучшими позами "
                             "(chemplus.vina.pdbqt.get_top_model) - _pdb_format/_sdf_format "
                             "рядом с ней тоже должны уже существовать на сервере")
    parser.add_argument('--cpu_count', required=True, type=int, help="CPU count")
    parser.add_argument('--serial', action='store_true', help="Serial run (default: mpi)")
    parser.add_argument('--rewrite', action='store_true', help="Overwrite existing scores")
    parser.add_argument('--run_label', default=None,
                        help="Явное имя для results_dir/log/heartbeat вместо вывода из "
                             "--ligs_dir - нужно, когда несколько прогонов делят один и тот же "
                             "--ligs_dir (см. Docking/scoring_smoketest.py) и не должны путать "
                             "чужой heartbeat/лог друг с другом")
    parser.add_argument('--skip_methods', nargs='+', default=None,
                        choices=['nn2', 'rf4', 'onion', 'planet', 'pignet2'],
                        help="Полностью пропустить эти методы (ни одного вызова, не просто "
                             "'уже готово') - для стабильно сломанного внешнего инструмента "
                             "(например OnionNet2 при повреждённом .h5 на кластере), чтобы не "
                             "тратить время MPI-диспетчера на заведомо обречённые вызовы по всем "
                             "молекулам. Пропущенный метод не даёт колонку в dockscore.csv")

    return parser


def main():
    parser = create_parser()
    try:
        args = parser.parse_args()
    except Exception as e:
        print(e)

    work_dir = os.path.expanduser(args.work_dir)
    receptor_file = os.path.expanduser(args.receptor)
    ligs_dir = os.path.expanduser(args.ligs_dir)

    # Только nn2/rf4 нужны отдельные пути к инструментам (vina/mgl_python -
    # для более ранних стадий пайплайна, здесь не используются). Кластер
    # всегда Linux, поэтому без platform-развилки, как в sdf_dock_solved_path.
    nn2_script = docking.sf_dir + '/nnscore2.0/NNScore2.py'
    rf4 = docking.sf_dir + '/rfscore4/rf-score'
    rf4_model = docking.sf_dir + '/rfscore4/pdbbind-2014-refined.rf'

    dockscore.run_dockscore(nn2_script=nn2_script, rf4=rf4, rf4_model=rf4_model,
                            receptor_file=receptor_file, work_dir=work_dir, ligs_dir=ligs_dir,
                            cpu_count=args.cpu_count, rewrite=args.rewrite, serial=args.serial,
                            sdf_name=args.run_label, skip_methods=args.skip_methods)


if __name__ == '__main__':
    main()
