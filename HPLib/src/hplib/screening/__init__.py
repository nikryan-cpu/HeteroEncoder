"""
hplib.screening - локальные физхим/ADMET-дескрипторы, фильтрация,
сравнение с референсными препаратами, графики. Не требует HPC-кластера.

Модули:
    properties            - RDKit-дескрипторы, правила лекарствоподобности, алерты
    admet                 - ADMET-предсказания (admet-ai)
    filters                - абсолютные пороги (Lipinski/Veber/hERG/...)
    reference_filters      - фильтр по разбросу значений референсных препаратов
    reference_inhibitors   - метрики известных ингибиторов мишени (PubChem + RDKit + ADMET)
    reference_categories   - список референсных препаратов по категориям одобрения
    plotting                - графики распределений + оверлей референсных препаратов
    aggregate                - dockscore.csv (по конформерам) -> одна строка на молекулу
    mol_id                  - уникальные Mol ID для набора SMILES
    known_compounds         - проверка через PubChem/UniChem (новизна структуры)
"""
