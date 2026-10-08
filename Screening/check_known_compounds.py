#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Проверяет, известны ли молекулы во внешних бесплатных базах: PubChem (широкая
база известных соединений - литература+патенты+вендоры) и через EBI UniChem
(агрегатор источников) - SureChEMBL (патентная химия), ChEMBL (курируемая
биоактивность/медхимия), DrugBank (одобренные/исследуемые лекарства), ChEBI
(общий курируемый справочник соединений). Все четыре UniChem-источника
приходят В ОДНОМ ответе на один и тот же запрос - добавление ChEMBL/DrugBank/
ChEBI не стоит НИ ОДНОГО лишнего сетевого вызова.

ВАЖНО: SureChEMBL=True НЕ эквивалентно "любой из ChEMBL/DrugBank/ChEBI=True" -
это независимые источники со своим охватом (патентный текстовый майнинг vs
курируемая литература vs список лекарств vs общий справочник), молекула может
быть в любой комбинации.

Ищет ТОЧНОЕ совпадение структуры по InChIKey (не по SMILES - InChIKey это хэш
канонической структуры, сделан специально для точного поиска, в отличие от
SMILES, у которого возможны разные написания одной и той же молекулы).

ВАЖНО: это НЕ полноценная патентная/freedom-to-operate экспертиза - только
"есть ли точное совпадение в этих публичных базах". Реальная проверка
патентной чистоты (в т.ч. попадание под родовые Markush-структуры) требует
профильных инструментов (Reaxys/SciFinder, платные) и юриста по патентам.

Требует сетевых запросов на каждую молекулу с реальными лимитами скорости -
поэтому скрипт ВСЕГДА сначала печатает оценку времени и не запускается на
большой набор без --yes.

    python Screening/check_known_compounds.py runs/properties/<дата>/dockscore_full.csv --dry-run
    python Screening/check_known_compounds.py runs/properties/<дата>/dockscore_full.csv --limit 50
    python Screening/check_known_compounds.py runs/properties/<дата>/dockscore_full.csv --limit 5000 --yes --resume

По умолчанию пишет <входной_файл>_known.csv (SMILES, InChIKey + PubChem_CID/
PubChem_Known + <Источник>_ID/<Источник>_Known для каждого из UNICHEM_SOURCES
ниже) - отдельным файлом, не трогая исходный. Смёрджить с основной таблицей
потом вручную по InChIKey (не по позиции строки - см. docstring ниже про
--limit/частичные прогоны).

--fetch-patents (опционально, выключено по умолчанию): для молекул, у которых
нашёлся SureChEMBL_ID, дополнительно запрашивает СПИСОК патентных документов,
где встречается ЭТА ЖЕ структура (SureChEMBL /search/documents_for_structures).
ВАЖНО про этот эндпойнт:
  - Он НЕ описан в официальной документации SureChEMBL - найден разбором
    скомпилированного JS их же сайта (см. историю разработки). Может
    измениться/сломаться без предупреждения - в отличие от PubChem/UniChem
    API выше, которые официально поддерживаются.
  - "Упоминается в патенте" != "патент заявляет эту молекулу как свою".
    Это могут быть комбинированная терапия, сравнение с известным препаратом,
    цитирование как prior art и т.п. - живой пример: для Lenvatinib находится
    8288+ документов, явное большинство явно не про сам ленватиниб. Даёт
    ЗАЦЕПКИ, какие патенты смотреть дальше руками, не готовый ответ "чей патент".
"""

import argparse
import json
import os
import random
import sys
import time

_REPO_ROOT_FOR_CORE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT_FOR_CORE not in sys.path:
    sys.path.insert(0, _REPO_ROOT_FOR_CORE)

import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")

PUBCHEM_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{}/cids/JSON"
UNICHEM_URL = "https://www.ebi.ac.uk/unichem/api/v1/compounds"
# Недокументированный эндпойнт (см. --fetch-patents в докстринге выше) -
# найден в /_nuxt/Patents.vue.*.js на www.surechembl.org, официальной
# спецификации нет.
SURECHEMBL_PATENTS_URL = "https://www.surechembl.org/api/search/documents_for_structures"

# id в ответе UniChem -> короткое имя источника (для названий колонок) - все
# четыре проверены живым запросом (см. историю разработки), приходят в ОДНОМ
# ответе одновременно, так что добавление новых сюда не стоит доп. запросов.
UNICHEM_SOURCES = {
    15: "SureChEMBL",  # патентный текстовый майнинг (EBI)
    1: "ChEMBL",       # курируемая биоактивность/медхимия (EBI)
    2: "DrugBank",     # одобренные/исследуемые лекарства
    7: "ChEBI",        # общий курируемый справочник химических соединений
}


def to_inchikey(smiles):
    """SMILES -> InChIKey (RDKit). None, если SMILES не парсится или молекула
    не конвертируется в InChI (изредка бывает на экзотических структурах)."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    key = inchi.MolToInchiKey(mol)
    return key or None


def _request_with_retry(fn, *args, max_retries=5, backoff_base=1.5, **kwargs):
    """Повторяет сетевой вызов при транзитных сбоях (таймаут, 429, 5xx) с
    экспоненциальной паузой + джиттер. Не глотает 404 - это осмысленный ответ
    "не найдено", а не ошибка (проверяется вызывающим кодом)."""
    for attempt in range(max_retries):
        try:
            resp = fn(*args, **kwargs)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.exceptions.RequestException(f"HTTP {resp.status_code}")
            return resp
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                raise
            sleep_s = backoff_base ** attempt + random.uniform(0, 0.5)
            time.sleep(sleep_s)
    raise RuntimeError("unreachable")


def query_pubchem(inchikey, session, timeout=15):
    """Точное совпадение по InChIKey. Возвращает dict с PubChem_CID (int|None),
    PubChem_Known (bool), PubChem_Error (str|None)."""
    try:
        resp = _request_with_retry(session.get, PUBCHEM_URL.format(inchikey), timeout=timeout)
    except Exception as e:
        return {"PubChem_CID": None, "PubChem_Known": None, "PubChem_Error": str(e)}

    if resp.status_code == 404:
        return {"PubChem_CID": None, "PubChem_Known": False, "PubChem_Error": None}
    if resp.status_code != 200:
        return {"PubChem_CID": None, "PubChem_Known": None, "PubChem_Error": f"HTTP {resp.status_code}"}

    try:
        cids = resp.json()["IdentifierList"]["CID"]
    except (KeyError, ValueError):
        return {"PubChem_CID": None, "PubChem_Known": None, "PubChem_Error": "unexpected response shape"}

    return {"PubChem_CID": cids[0] if cids else None, "PubChem_Known": bool(cids), "PubChem_Error": None}


def _empty_unichem_result(known_value):
    """Плоский dict {<Источник>_ID: None, <Источник>_Known: known_value} для
    всех UNICHEM_SOURCES разом - known_value=False когда точно "не найдено",
    None когда сам запрос не удался (не знаем, не "нет")."""
    out = {}
    for name in UNICHEM_SOURCES.values():
        out[f"{name}_ID"] = None
        out[f"{name}_Known"] = known_value
    return out


def query_unichem_sources(inchikey, session, timeout=15):
    """Один запрос к EBI UniChem - возвращает флаги для ВСЕХ источников из
    UNICHEM_SOURCES разом (SureChEMBL, ChEMBL, DrugBank, ChEBI), плюс общий
    UniChem_Error - они все приходят в одном и том же ответе, доп. запросов
    на каждый источник не нужно."""
    try:
        resp = _request_with_retry(
            session.post, UNICHEM_URL, json={"type": "inchikey", "compound": inchikey}, timeout=timeout)
    except Exception as e:
        return {**_empty_unichem_result(None), "UniChem_Error": str(e)}

    if resp.status_code == 404:
        return {**_empty_unichem_result(False), "UniChem_Error": None}
    if resp.status_code != 200:
        return {**_empty_unichem_result(None), "UniChem_Error": f"HTTP {resp.status_code}"}

    try:
        # Верхний уровень ответа - {"compounds": [...]}, не голый список
        # (проверено вживую - формат в документации API этого не показывает
        # явно). Каждый источник помечен полем "id" (не "sourceID", как можно
        # было бы предположить по названию параметра запроса) - подтверждено
        # живым запросом (SureChEMBL id=15, ChEMBL id=1, DrugBank id=2, ChEBI id=7).
        compounds = resp.json().get("compounds", [])
    except ValueError:
        return {**_empty_unichem_result(None), "UniChem_Error": "unexpected response shape"}

    result = _empty_unichem_result(False)
    for compound in compounds:
        for src in compound.get("sources", []):
            name = UNICHEM_SOURCES.get(src.get("id"))
            if name and result[f"{name}_ID"] is None:
                result[f"{name}_ID"] = src.get("compoundId")
                result[f"{name}_Known"] = True
    result["UniChem_Error"] = None
    return result


def query_surechembl_patents(surechembl_id, session, max_docs=10, timeout=15):
    """Патентные документы, где встречается СТРУКТУРА с этим SureChEMBL_ID
    (см. --fetch-patents в докстринге модуля - недокументированный эндпойнт,
    "упоминается" != "заявлена"). Возвращает dict с SureChEMBL_PatentDocs_Total
    (int|None - всего найдено), SureChEMBL_PatentDocs_Sample (первые max_docs
    id документов через ';', для быстрого просмотра руками - не полный список,
    total может быть в разы больше) и SureChEMBL_PatentDocs_Error (str|None)."""
    if not surechembl_id:
        return {"SureChEMBL_PatentDocs_Total": None, "SureChEMBL_PatentDocs_Sample": None,
                "SureChEMBL_PatentDocs_Error": None}
    try:
        resp = _request_with_retry(
            session.post, SURECHEMBL_PATENTS_URL,
            params={"chemicalIds": surechembl_id, "page": 1, "itemsPerPage": max_docs},
            headers={"Content-Type": "application/json"}, timeout=timeout)
    except Exception as e:
        return {"SureChEMBL_PatentDocs_Total": None, "SureChEMBL_PatentDocs_Sample": None,
                "SureChEMBL_PatentDocs_Error": str(e)}

    if resp.status_code != 200:
        return {"SureChEMBL_PatentDocs_Total": None, "SureChEMBL_PatentDocs_Sample": None,
                "SureChEMBL_PatentDocs_Error": f"HTTP {resp.status_code}"}

    try:
        results = resp.json()["data"]["results"]
        total = results["total_hits"]
        sample = ";".join(d["docId"] for d in results["documents"][:max_docs])
    except (KeyError, ValueError, TypeError):
        return {"SureChEMBL_PatentDocs_Total": None, "SureChEMBL_PatentDocs_Sample": None,
                "SureChEMBL_PatentDocs_Error": "unexpected response shape (эндпойнт не документирован официально - мог измениться)"}

    return {"SureChEMBL_PatentDocs_Total": total, "SureChEMBL_PatentDocs_Sample": sample or None,
            "SureChEMBL_PatentDocs_Error": None}


# Результаты пишутся в свою папку запуска runs/known_compounds/<дата_время>/ -
# раньше файл клался РЯДОМ СО ВХОДОМ (<input>_known.csv), из-за чего результат
# оседал внутри чужой папки запуска (см. compute_admet.py::_run_out, тот же
# приём). Явный --out по-прежнему уважается.
def _run_out(input_path, params=None):
    from core import runs as core_runs
    run = core_runs.new_run("known_compounds", params=params, inputs={"input": input_path})
    base = os.path.splitext(os.path.basename(input_path))[0]
    return run, run.path(base + "_known.csv")


class _Throttle:
    """Простой троттлер по интервалу: ждёт перед КАЖДЫМ вызовом ровно столько,
    чтобы не превысить rate запросов/с - у PubChem и SureChEMBL разные лимиты,
    поэтому свой троттлер на каждый API, не общий."""

    def __init__(self, rate_per_sec):
        self.min_interval = 1.0 / rate_per_sec if rate_per_sec > 0 else 0
        self._last = 0.0

    def wait(self):
        elapsed = time.monotonic() - self._last
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last = time.monotonic()


def check_one(smiles, session, pubchem_throttle, unichem_throttle, patents_throttle=None):
    inchikey = to_inchikey(smiles)
    if inchikey is None:
        err = "не удалось получить InChIKey"
        row = {"SMILES": smiles, "InChIKey": None,
              "PubChem_CID": None, "PubChem_Known": None, "PubChem_Error": err,
              **_empty_unichem_result(None), "UniChem_Error": err}
        if patents_throttle is not None:
            row.update(SureChEMBL_PatentDocs_Total=None, SureChEMBL_PatentDocs_Sample=None,
                      SureChEMBL_PatentDocs_Error=None)
        return row

    pubchem_throttle.wait()
    pc = query_pubchem(inchikey, session)
    unichem_throttle.wait()
    uc = query_unichem_sources(inchikey, session)

    row = {"SMILES": smiles, "InChIKey": inchikey, **pc, **uc}

    if patents_throttle is not None:
        # Только если сама молекула нашлась в SureChEMBL - иначе SureChEMBL_ID
        # пуст и запрашивать нечего (все патенты и так не найдутся).
        if row.get("SureChEMBL_ID"):
            patents_throttle.wait()
            row.update(query_surechembl_patents(row["SureChEMBL_ID"], session))
        else:
            row.update(SureChEMBL_PatentDocs_Total=None, SureChEMBL_PatentDocs_Sample=None,
                      SureChEMBL_PatentDocs_Error=None)

    return row


def create_parser():
    p = argparse.ArgumentParser(description="Проверка молекул на известность в PubChem/UniChem "
                                             "(SureChEMBL/ChEMBL/DrugBank/ChEBI)")
    p.add_argument("input", help="CSV со SMILES")
    p.add_argument("--smiles-col", default=None, help="колонка со SMILES (по умолчанию ищется сама)")
    p.add_argument("--out", default=None, help="куда писать (по умолчанию <input>_known.csv)")
    p.add_argument("--checkpoint", default=None,
                   help="JSONL для дозаписи результатов по мере проверки (по умолчанию <out>.checkpoint.jsonl) - "
                        "переживает обрыв/Ctrl+C, см. --resume")
    p.add_argument("--resume", action="store_true",
                   help="пропустить InChIKey, уже проверенные в чекпоинте")
    p.add_argument("--rate-pubchem", type=float, default=5.0, help="запросов/с к PubChem (лимит ~5/с)")
    p.add_argument("--rate-unichem", type=float, default=3.0,
                   help="запросов/с к UniChem (даёт разом SureChEMBL/ChEMBL/DrugBank/ChEBI)")
    p.add_argument("--fetch-patents", action="store_true",
                   help="для молекул с SureChEMBL_Known=True дополнительно спросить, в каких "
                        "патентных документах встречается структура (см. докстринг модуля - "
                        "недокументированный эндпойнт, 'упоминается' != 'заявлена')")
    p.add_argument("--rate-surechembl-patents", type=float, default=2.0,
                   help="запросов/с к недокументированному patents-эндпойнту SureChEMBL - "
                       "лимит неизвестен, дефолт намеренно консервативный")
    p.add_argument("--limit", type=int, default=None, help="проверить только первые N строк")
    p.add_argument("--dry-run", action="store_true", help="только оценка времени, без реальных запросов")
    p.add_argument("--yes", action="store_true",
                   help="подтвердить прогон, если молекул больше порога (200) - без этого скрипт "
                        "только печатает оценку и выходит")
    return p


def main():
    args = create_parser().parse_args()

    df = pd.read_csv(args.input, low_memory=False)
    col = args.smiles_col
    if col is None:
        cand = [c for c in df.columns if c.strip().lower() in ("smiles", "canonical_smiles")]
        if not cand:
            sys.exit(f"[-] Не нашёл колонку со SMILES. Есть: {list(df.columns)}")
        col = cand[0]

    if args.limit:
        df = df.head(args.limit)
    n = len(df)

    est_hours = n * (1 / args.rate_pubchem + 1 / args.rate_unichem) / 3600
    print(f"[*] Вход: {args.input}  ({n} молекул, колонка '{col}')")
    print(f"[*] Оценка: PubChem @ {args.rate_pubchem}/с + UniChem @ {args.rate_unichem}/с "
          f"(последовательно на молекулу) ~ {est_hours:.2f} ч ({est_hours * 60:.0f} мин)")
    if args.fetch_patents:
        # Верхняя граница - реально запросы уйдут только на те молекулы, у
        # которых нашёлся SureChEMBL_ID, но заранее неизвестно сколько это.
        est_patents_hours = n / args.rate_surechembl_patents / 3600
        print(f"[*] --fetch-patents: до +{est_patents_hours:.2f} ч сверху (только для найденных в "
              f"SureChEMBL, обычно заметно меньше n)")

    if args.dry_run:
        print("[*] --dry-run: реальных запросов не будет.")
        return

    if n > 200 and not args.yes:
        print(f"[!] {n} молекул больше порога (200) - передай --yes, чтобы реально запустить "
              f"(или --limit, чтобы сузить набор).")
        return

    run = None
    if args.out:
        out = args.out
    else:
        run, out = _run_out(args.input, params={
            "limit": args.limit, "fetch_patents": args.fetch_patents,
        })
    checkpoint_path = args.checkpoint or out + ".checkpoint.jsonl"

    done_keys = set()
    checkpoint_rows = []
    if args.resume and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                checkpoint_rows.append(row)
                if row.get("InChIKey"):
                    done_keys.add(row["InChIKey"])
        print(f"[*] --resume: {len(done_keys)} InChIKey уже в чекпоинте, пропускаю")

    session = requests.Session()
    pubchem_throttle = _Throttle(args.rate_pubchem)
    unichem_throttle = _Throttle(args.rate_unichem)
    patents_throttle = _Throttle(args.rate_surechembl_patents) if args.fetch_patents else None

    checkpoint_f = open(checkpoint_path, "a", encoding="utf-8")
    try:
        for i, smiles in enumerate(df[col], 1):
            inchikey_preview = to_inchikey(smiles)
            if args.resume and inchikey_preview in done_keys:
                continue
            row = check_one(smiles, session, pubchem_throttle, unichem_throttle, patents_throttle)
            checkpoint_rows.append(row)
            checkpoint_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            checkpoint_f.flush()
            if i % 20 == 0 or i == n:
                print(f"    {i}/{n}")
    finally:
        checkpoint_f.close()

    result = pd.DataFrame(checkpoint_rows)
    result.to_csv(out, index=False)
    if run is not None:
        run.add_output("known", out, type="csv_molecules", rows=int(result.shape[0]))
        run.finish("done")
    print(f"[+] Записано: {out}   ({result.shape[0]} строк, {result.shape[1]} колонок)")
    if "PubChem_Known" in result.columns:
        print(f"    Найдено в PubChem   : {result['PubChem_Known'].sum():.0f} / {result['PubChem_Known'].notna().sum():.0f}")
    for name in UNICHEM_SOURCES.values():
        col_known = f"{name}_Known"
        if col_known in result.columns:
            print(f"    Найдено в {name:<11}: {result[col_known].sum():.0f} / {result[col_known].notna().sum():.0f}")
    if "SureChEMBL_PatentDocs_Total" in result.columns:
        has_docs = result["SureChEMBL_PatentDocs_Total"].notna()
        print(f"    Есть патентные документы: {has_docs.sum():.0f} молекул "
              f"(медиана {result.loc[has_docs, 'SureChEMBL_PatentDocs_Total'].median():.0f} документов на молекулу, "
              f"если хоть один есть)")
        print(f"    Напоминание: 'документ упоминает структуру' != 'документ заявляет структуру как свою' - "
              f"смотри SureChEMBL_PatentDocs_Sample руками, не фильтруй автоматически по этому числу.")
    print(f"\n[*] Чтобы приклеить к основной таблице: merge по 'InChIKey' (не по позиции строки - "
          f"этот прогон мог быть частичным).")


if __name__ == "__main__":
    main()
