# HPLib — High-Performance screening & docking Lib

Библиотека для полного цикла виртуального скрининга ингибиторов на
суперкомпьютере: подготовка лигандов → распределённый молекулярный докинг
через UNICORE/MPI на HPC-кластере → консенсус нескольких скоринговых
функций → локальные физхим/ADMET-дескрипторы и фильтрация → сравнение с
известными референсными препаратами.

Собрана поверх open-source тулкита [chemplus](https://github.com/Deep-Drug/chemplus)
(Drug Design Group BY, GPLv3) — что именно унаследовано, что доработано, а что
написано с нуля, честно расписано в [NOTICE.md](NOTICE.md). Лицензия всего
пакета — GPLv3 (см. [LICENSE](LICENSE)), это требование chemplus как copyleft-лицензии.

Это снимок (snapshot) из рабочего исследовательского репозитория
[HeteroEncoder](https://github.com/nikryan-cpu/HeteroEncoder) — реальный
пример использования: генеративная модель ингибиторов VEGFR2 + докинг на
суперкомпьютере SKIF.

## Структура

```text
hplib/
├── unicore/       # отправка/мониторинг задач на HPC-кластер через UNICORE (UCC)
├── vina/          # молекулярный докинг AutoDock Vina: serial и MPI, консенсус-скоринг
│   ├── mpi_pool.py       # пул MPI-воркеров с heartbeat-мониторингом
│   ├── docking_mpi.py    # распределённый докинг
│   ├── pdbqt_mpi.py      # распределённая подготовка PDBQT
│   └── scoring_mpi.py    # распределённый консенсус-скоринг (NNScore2/RF-Score4/...)
├── tasks/         # точки входа, запускаемые НА кластере (python -m hplib.tasks.*)
├── screening/     # локально: физхим-дескрипторы, ADMET, фильтры, сравнение с
│                  # референсными препаратами, графики (не требует HPC)
├── gen3d.py       # генерация 3D-конформеров (RDKit ETKDG + MMFF/UFF)
├── mol_df.py      # DataFrame <-> SDF
├── sdf.py         # чтение/запись SDF
└── draw.py        # 2D-визуализация молекул
```

## Установка

```bash
pip install -e ".[screening]"        # физхим/ADMET-фильтры, графики
pip install -e ".[screening,admet]"  # + ADMET-предсказания (admet-ai, ~1 ГБ моделей)
pip install -e ".[cluster]"          # MPI-модули (нужен MPI-рантайм: OpenMPI/MPICH)
```

`hplib.unicore`/`hplib.vina` (без MPI-модулей) зависимостей, кроме `pandas`/
`requests`, не требуют — MPI и RDKit нужны только там, где реально
используются.

## Быстрый старт

### Докинг на HPC-кластере через UNICORE

```python
from hplib.unicore import docking as unicore_docking

job_file = unicore_docking.unicore_dock(
    ucc_path="C:/ucc/bin/ucc.bat",
    site_name="MY_CLUSTER",
    server_executable="/share/miniconda3/envs/chem/bin/python",
    server_work_dir="~/projects/docking",
    cpu_count=200,
    local_work_dir="results/run1",
    local_receptor="receptor.pdbqt",
    local_pdb_receptor="receptor.pdb",
    local_config="config.txt",
    local_sdf="ligands.sdf",
    sync=False,  # асинхронно - мониторить статус отдельно
    pythonpath="/home/user/projects/docking/hplib_local",
)
```

На стороне кластера задача выполняется как:

```bash
python -m hplib.tasks.docking --work_dir ~/projects/docking \
    --receptor receptor.pdbqt --config config.txt --sdf ligands.sdf \
    --cpu_count 200   # без --serial - автоматически MPI
```

### Консенсус нескольких скоринговых функций

```bash
python -m hplib.tasks.scoring --work_dir ~/projects/docking \
    --docked_dir ligands_docked --cpu_count 200
python -m hplib.tasks.merge_planet_scores --work_dir ~/projects/docking
```

### Локальные физхим/ADMET-фильтры

```python
import pandas as pd
from hplib.screening import properties, filters

smiles_list = ["CC(=O)Oc1ccccc1C(=O)O", "..."]
df = pd.DataFrame([properties.describe(s) for s in smiles_list if properties.describe(s)])
passed, checks = filters.run_filter(df, max_mw=500, max_herg=0.5)
```

### Сравнение с референсными препаратами

```python
from hplib.screening import reference_inhibitors as ri

ref = ri.build_reference_table()
metrics = ri.compute_metrics(ref, reference_dataset="my_training_set.csv")
```

Полный воркфлоу (PubChem → физхим/ADMET → графики с оверлеем по категориям
одобрения) — `python -m hplib.screening.reference_inhibitors --help`.

## Пример целиком

[examples/full_pipeline.py](examples/full_pipeline.py) — от подготовки
лигандов до фильтрации и сравнения с референсными препаратами. Использует
пути конкретного проекта-примера (VEGFR2/SKIF), их нужно поменять под свой
кластер и мишень.

## Чего тут нет

Компилируемые бинарники скоринговых функций (AutoDock Vina, NNScore2,
RF-Score4, ~36 МБ) и веса моделей (PLANET/PIGNet2/OnionNet2) — сознательно
не вендорятся, это внешние зависимости, уже установленные на HPC-кластере.
Подробности и лицензии — [NOTICE.md](NOTICE.md).
