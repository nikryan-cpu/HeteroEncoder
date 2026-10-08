# Молекулярный докинг на кластере SKIF

Докинг сгенерированных молекул к VEGFR2 (PDB **3WZD**) через AutoDock Vina
на суперкомпьютере SKIF. Управление — по UNICORE, локально ставится только
клиент UCC; сам Vina и MGLTools живут на кластере.

Вход — SDF с 3D-конформерами из последнего запуска `runs/prepare_compounds/`
(подставляется сам, править путь не нужно), выход —
`runs/dock_cluster/<дата_время>/dockscore.csv` с энергиями связывания и
`*_docked.sdf.gz` с позами лигандов.

---

## Структура

```text
Docking/
├── settings.py            # ВСЕ настройки: кластер, CPU, пути. Правь только здесь
├── MyDocking.py           # главный запуск: отправка задачи + мониторинг
├── check_results.py       # проверка статуса и докачка (после перезагрузки ПК)
├── tools/
│   └── sync_cluster.py    # пересборка chemplus_local + заливка на кластер
├── chemnotes-main/        # подготовленный белок и config.txt (внешний репозиторий)
├── chemplus-main/         # библиотека chemplus, ИСТОЧНИК ИСТИНЫ для правок
└── chemplus_local/        # ГЕНЕРИРУЕТСЯ sync_cluster.py, руками не править

Результаты лежат не здесь, а в общей папке запусков проекта:
runs/dock_cluster/<ГГГГ-ММ-ДД_ЧЧ-ММ-СС>/ — рядом с запусками остальных стадий.
```

### Зачем нужен `chemplus_local`

На кластере есть общая копия chemplus в `/share/bio/data/chemplus`, но править
её нельзя. Поэтому урезанная копия нужных модулей заливается в
`~/projects/docking/chemplus_local`, а задача запускается с
`PYTHONPATH=/home/USERNAME/projects/docking/chemplus_local` — он перекрывает общую.

Отсюда правило: **любая правка идёт в `chemplus-main/src/chemplus/`**, затем
`tools/sync_cluster.py` пересобирает `chemplus_local` и заливает его на кластер.
Прямая правка `chemplus_local` будет затёрта при следующей сборке.

`chemplus-main/src` при этом стоит как editable-пакет (`pip install -e`), так что
`import chemplus` работает из любой директории.

---

## Рабочий цикл

```powershell
conda activate HeteroEncoder
cd Docking

python tools/sync_cluster.py   # только если правил chemplus-main
python MyDocking.py            # отправка задачи + ожидание
```

`sync_cluster.py` делает оба шага сразу — собирает и заливает. Раньше это были
два отдельных скрипта, и пропуск второго молча оставлял на кластере старый код:
задача падала, а traceback указывал на строку, которая локально уже исправлена.
Флаг `--build` собирает без заливки, если нужно просто проверить сборку.
Флаг `--site ИМЯ` заливает на конкретный сайт вместо `settings.SITE_NAME`, не
трогая сам файл — нужен для `MyDocking_parallel.py` (см. ниже) и вообще для
разовой заливки на сайт, на который переключаться насовсем не собираешься.

`MyDocking.py` делает по шагам:

1. Проверяет, что UCC отвечает и сайт доступен.
2. Ищет на кластере `pythonsh` (MGLTools) и ставит симлинк `~/bio/mgltools/bin/pythonsh` —
   chemplus ищет его строго по этому пути.
3. Заливает рецептор, конфиг и SDF в `~/projects/docking`, формирует `.u` (JSON задачи)
   и отправляет асинхронно.
4. Каждые 30 секунд опрашивает статус. Ctrl+C безопасен — задача продолжит считаться.
5. По завершении скачивает результаты; при ненулевом exit code печатает хвост `.stderr`.

### Докинг сразу на нескольких сайтах

`MyDocking_parallel.py` делит `LOCAL_SDF` между сайтами из `PARALLEL_SITES`
(в `settings.py`) пропорционально их `cpu_count` и отправляет отдельную
задачу на каждый — параллельно, а не по очереди. У SKIF_GRID_CIS и SKIF_GEO
разные файловые системы, поэтому задачи независимы; на кластере имя
`dockscore.csv` не зависит от имени SDF, поэтому результаты каждого сайта
скачиваются в свою подпапку `runs/dock_cluster/<дата_время>/<SITE_NAME>/`, а не в общую —
иначе один сайт затёр бы результат другого при скачивании. По завершении обоих
`dockscore_combined.csv` в корне папки запуска — просто конкатенация с
пересортировкой по `E_vina, kcal/mol`.

Перед первым запуском на новом для себя сайте: `python tools/sync_cluster.py --site ИМЯ`
— как и при обычном переключении `SITE_NAME`, код сам на кластер не попадёт.

```powershell
python MyDocking_parallel.py
```

Тот же функционал есть в GUI — стадия «Докинг на двух кластерах»
(`gui/schema.py`: `dock_cluster_parallel`).

Если ПК выключили или прервали мониторинг:

```powershell
python check_results.py                                  # выбрать запуск из списка
python check_results.py runs/dock_cluster/<дата_время>/<id>.job    # конкретный
```

---

## Конфигурация

Все параметры собраны в `settings.py` — больше нигде их менять не надо. Этого
файла нет в репозитории (личный логин и локальный путь к UCC), поэтому перед
первым запуском скопируй [settings.example.py](settings.example.py) в
`settings.py` и впиши свои значения:

| Параметр | Значение | Комментарий |
|---|---|---|
| `UCC_PATH` | `...\ucc-1.3.1\bin\ucc.bat` | локальный клиент UNICORE |
| `SITE_NAME` | `SKIF_GRID_CIS` | либо `SKIF_GEO` |
| `CLUSTER_USER` | `USERNAME` | логин, из него строится `PYTHONPATH` |
| `SERVER_EXECUTABLE` | `/share/bio/data/miniconda3/envs/chem/bin/python` | Python на кластере |
| `SERVER_WORK_DIR` | `~/projects/docking` | рабочая папка на кластере |
| `CPU_COUNT` | `200` | см. таблицу ниже |
| `LOCAL_SDF` | *(считается сам)* | SDF последнего запуска `runs/prepare_compounds/` |

Адрес заливки и `PYTHONPATH` задачи выводятся из `SITE_NAME` и `CLUSTER_USER`
автоматически, руками их не задают.

Узлы считаются автоматически из `CPU_COUNT`:

| Сайт | CPU/узел | 200 CPU |
|---|---|---|
| `SKIF_GRID_CIS` | 40 | 5 узлов × 40 |
| `SKIF_GEO` | 36 | 6 узлов × 33 |

### Переход на другой кластер

`SKIF_GRID_CIS` и `SKIF_GEO` — **разные машины с разными файловыми системами**
(`gpucis1.basnet.by` и `geo1.basnet.by`). Код, залитый на один сайт, на втором
не появится.

1. Поменять `SITE_NAME` в `settings.py`.
2. Прогнать `python tools/sync_cluster.py` — иначе `chemplus_local` на новом
   сайте просто нет и задача упадёт на импорте.
3. Проверить, что `SERVER_EXECUTABLE` существует на новом сайте: у него своё
   `/share`, и conda-окружение `chem` может лежать иначе.

Путь к MGLTools перепроверять не нужно — `fix_mgltools()` в `MyDocking.py`
перебирает кандидатов при каждом запуске и скажет, если не нашёл.

Область докинга задана в
[chemnotes-main/1. Protein processing/prepared_protein/config.txt](chemnotes-main/1.%20Protein%20processing/prepared_protein/config.txt) —
центр по положению лиганда LEV из кристаллической структуры,
бокс 11.7 × 12.9 × 21.8 Å, `exhaustiveness = 25`.

---

## Результаты

Каждый запуск получает свою папку `runs/dock_cluster/<ГГГГ-ММ-ДД_ЧЧ-ММ-СС>/`,
куда складывается и вывод UCC, и результаты докинга:

```text
runs/dock_cluster/
├── 2026-09-11_21-01-46/
│   ├── run.json                       # паспорт: параметры, входы, выходы, сайт
│   ├── dockscore.csv                  # энергии связывания — главный результат
│   ├── *_docked.sdf.gz                # позы лигандов
│   ├── <uuid>.stderr                  # traceback задачи — сюда смотреть при падении
│   ├── <uuid>.job                     # ID задачи для check_results.py
│   └── <uuid>.properties, .stdout     # служебный вывод UCC
└── 2026-09-11_19-58-15/
```

Имена `<uuid>` задаёт сервер при постановке задачи в очередь — переопределить
их с клиента нельзя, поэтому разделение идёт на уровне папок.

### Своя папка и на кластере

Запуск получает отдельную директорию не только локально, но и на SKIF:
`~/projects/docking/runs/<дата_время>/` (при параллельном докинге — с суффиксом
сайта). Туда же попадают `dockscore.csv`, промежуточные `<sdf>_pdbqt/`,
`<sdf>_docked/`, `<sdf>_top_model/`, `heartbeat.txt` и папки результатов всех
пяти скоринг-функций.

Раньше `server_work_dir` был один на все запуски (`~/projects/docking`), и второй
запуск затирал артефакты первого прямо на сервере — до того, как их успевали
скачать. Правка потребовалась только в вызывающих скриптах: `unicore_dock` и так
принимает `server_work_dir` параметром, а `_read_job_args` вычитывает `--work_dir`
обратно из `.job`-файла, поэтому скачивание, опрос прогресса и heartbeat находят
свои файлы сами. Менять chemplus и перезаливать код на кластер не понадобилось.

### Что удаляется при уборке

Остаются последние `KEEP_RUNS` запусков целиком. У более старых удаляется
**только служебный вывод UCC** — `.properties`, `.stdout`, `.u`.
`dockscore.csv`, `*_docked.sdf.gz`, `.stderr`, `.job` и `run.json` не удаляются
никогда.

Раньше здесь стояло то же обещание, но `prune_old_runs` делал `shutil.rmtree`
по всей папке запуска, то есть сносил результаты вместе со служебными файлами.
Теперь список удаляемого задан явно: `core/runs.py`, `PRUNABLE_SUFFIXES`.
Удалить запуск целиком можно только явным действием.

## Разбор проблем

**`exit code: 1`, ничего больше.** Код возврата ничего не объясняет — причина всегда
в `runs/dock_cluster/<дата_время>/<uuid>.stderr`. `MyDocking.py` печатает его хвост сам;
для старой задачи открыть файл вручную.

**`IndentationError` / `ImportError` в traceback с путём `chemplus_local/...`.** На кластере
лежит устаревшая или битая копия — правка есть локально, но не доехала.
Лечится одной командой: `python tools/sync_cluster.py`.

**`SocketTimeoutException: Connect timed out`.** UNICORE-сервер недоступен, код ни при чём.
Повторить через несколько минут.

**`Incorrect server path`.** `SERVER_WORK_DIR` не разбирается функцией
`unicore.get_correct_location` — она принимает только `~/...` или `/home/<user>/...`.

**`No matching target system available`.** Сайт не отвечает либо запрошено больше
ресурсов, чем он даёт. Проверить: `ucc.bat list-sites --all`.

**`MGLTools не найден`.** На кластере не нашёлся `pythonsh`. Кандидаты перебираются
в `fix_mgltools()` внутри `MyDocking.py`; рабочий путь —
`/share/bio/mgltools/bin/pythonsh`.

---

## Требования

Локально: Python 3.12 (окружение `HeteroEncoder`), UCC 1.3.1 с настроенным
keystore, editable-установка `chemplus` из `chemplus-main`.

На кластере: conda-окружение `chem`, AutoDock Vina, MGLTools, MPI.

## GPU-докинг (локально, экспериментально)

Стадия «Локальный докинг» (`dock_local`) умеет переключаться между CPU
(обычный serial-Vina, как раньше) и GPU-движком — Vina-GPU/QuickVina2-GPU
(семейство [DeltaGroupNJUPT](https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1)).
Это форки самого Vina с той же скоринг-функцией, только докинг считается на
GPU — `dockscore.csv` и последующий консенсус-рескоринг (RF-score4, NNScore2)
не меняются.

**GPU-бинарник не вендорится** в репозиторий (в отличие от CPU `vina.exe`) —
слишком тяжёлая, платформенно-специфичная сборка, завязанная на конкретное
железо и драйверы. Собрать вручную:

1. Скачать [Vina-GPU-2.1](https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1)
   (вариант `Vina-GPU+` внутри — самый точный в семействе,
   `QuickVina2-GPU` — самый быстрый).
2. Собрать под Windows через Visual Studio 2019+ и OpenCL. OpenCL обычно
   берётся из установки CUDA (NVIDIA) — если видеокарта AMD, вместо этого
   нужен OpenCL-рантайм/заголовки от драйвера AMD (Adrenalin), CUDA тут ни
   при чём.
3. Положить получившийся `Vina-GPU.exe` в
   `Docking/chemplus-main/src/chemplus/vina/sf/autodock_vina_gpu/` — тот же
   принцип, что и у CPU-бинарника в `sf/autodock_vina/`.

**Важно про Smart App Control** (см. корневой `CLAUDE.md`): SAC на этой
машине уже блокирует другие неподписанные бинарники (rdkit-DLL, Chromium от
Playwright) без исключений. Самосборный `Vina-GPU.exe` — тоже неподписанный
бинарник и реальный кандидат на ту же судьбу. Проверять это нужно **до**
попытки использовать GPU-движок из интерфейса: запустить собранный `.exe`
руками, отдельно от Python. Если SAC блокирует — GPU-путь в этом виде не
работает на этой машине (годится на менее ограниченной).

В интерфейсе движок выбирается параметром «Движок докинга» (`cpu`/`gpu`) у
стадии `dock_local`; в коде — параметр `gpu=True` у
`chemplus.vina.docking.sdf_dock_solved_path()`, сам batch-раннер —
`chemplus/vina/docking_gpu.py`.

**Не проверено на реальной сборке**: как именно Vina-GPU называет выходные
PDBQT-файлы в `output_directory` — совпадает ли это с тем, что дальше ждут
`pdbqt.get_top_model()`/`pdbqt_to_sdf()` в `docking.py`. Если нет — маппинг
имён нужно добавить в `docking_gpu.py`, не выше по цепочке.
