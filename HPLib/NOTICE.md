# Атрибуция и лицензии

HPLib — не написан с нуля. Часть кода унаследована от стороннего open-source
проекта, часть — оригинальная. Ниже честно указано, что откуда.

## Основа: chemplus (Chem+)

Ядро `hplib.vina`, `hplib.unicore`, `hplib.tasks` и корневые модули
(`gen3d.py`, `mol_df.py`, `sdf.py`, `draw.py`, `mdl.py`) выросли из
**chemplus** ("The chemical toolkit for drug discovery"):

- Автор: **Drug Design Group BY** (`designdrug.by@gmail.com`)
- Репозиторий: <https://github.com/Deep-Drug/chemplus>
- Лицензия: **GNU GPL v3** (полный текст — [LICENSE](LICENSE))

Из этой лицензии следует, что **весь HPLib целиком распространяется под
GPLv3** — это лицензия с сильным copyleft: производная работа обязана
наследовать ту же лицензию.

### Что в этих модулях не менялось (код chemplus как есть)

`mdl.py`, `sdf.py`, `draw.py`, `gen3d.py`, `mol_df.py`,
`vina/__init__.py`, `vina/docking_serial.py`, `vina/pdbqt_to_sdf.py`,
`vina/rot_bond_helper.py`, `vina/exprank.py`, `vina/scripts/prepare_ligand4.py`
(это уже производный от MGLTools/AutoDockTools скрипт, не оригинальный
chemplus), `unicore/__init__.py`, `tasks/__init__.py`, `tasks/docking.py`.

### Что изменено поверх chemplus

`unicore/docking.py`, `vina/docking.py`, `vina/docking_mpi.py`,
`vina/dockscore.py`, `vina/pdbqt.py` — доработаны: интеграция с UNICORE
(отправка задач, статус, heartbeat), MPI-пул воркеров вместо только serial-
режима, консенсус нескольких скоринговых функций вместо одного Vina-скора.

### Что написано заново (в chemplus этого не было)

`vina/mpi_pool.py`, `vina/pdbqt_mpi.py`, `vina/scoring_mpi.py`,
`tasks/scoring.py`, `tasks/merge_planet_scores.py`,
`tasks/rename_scoring_dirs.py` — MPI-пул воркеров, распределённая
подготовка PDBQT и распределённый консенсус-скоринг, склейка результатов
разных скоринговых функций в одну таблицу.

Отдельно — **весь слой оркестрации кластера** (не входит в HPLib напрямую,
живёт в `Docking/` родительского репозитория: отправка задач на два разных
HPC-сайта с разными файловыми системами, деление лигандов между сайтами
пропорционально CPU, автопоиск MGLTools, диагностика падений) — тоже
оригинальная работа поверх `hplib.unicore`.

## hplib.screening — оригинальный код

`hplib/screening/*` (физхим-дескрипторы, ADMET, фильтры, сравнение с
референсными препаратами, графики) написан заново для этого проекта,
не является производной chemplus. Разрабатывался в паре с Claude
(Anthropic) — часть кода и большая часть докстрингов написаны/предложены
ассистентом по ходу разработки, а не только человеком.

## Сторонние рантайм-зависимости — НЕ включены в этот репозиторий

Собственно докинг и консенсус-скоринг выполняются внешними бинарниками и
предобученными моделями, которые `hplib.vina`/`hplib.tasks` запускают через
`subprocess`, но не содержат в себе:

| Инструмент | Назначение | Лицензия |
|---|---|---|
| AutoDock Vina | молекулярный докинг | Apache-2.0 (сборка chemplus — см. `vina/sf/autodock_vina/LICENSE` в исходном chemplus) |
| NNScore2 | скоринг связывания | GPLv3 |
| RF-Score4 | скоринг связывания | своя лицензия, см. оригинал |
| PLANET, PIGNet2, OnionNet2 | скоринг связывания | сторонние модели, живут на кластере вне chemplus/hplib |

Эти ~36 МБ бинарников и веса моделей исключены из HPLib сознательно — это
не код библиотеки, а внешние зависимости, которые на HPC-кластере уже
установлены (см. `SERVER_EXECUTABLE`/`/share/bio/data/scoring_functions/`
в конфигурации родительского проекта).

## Происхождение этого репозитория

HPLib — снимок (snapshot), извлечённый из рабочего исследовательского
репозитория HeteroEncoder на дату экспорта. Дальнейшие изменения в
`Docking/chemplus-main/` и `Screening/` того репозитория автоматически
сюда не попадают.
