#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Общие константы для референсных ингибиторов VEGFR2 - список препаратов по
категориям и их цвета/подписи на графиках. Единый источник для
Screening/reference_inhibitors.py (считает метрики, пишет таблицы по
категориям) и Screening/plot_results.py (оверлей поверх графиков
отфильтрованных/полных наборов) - чтобы категории и цвета не разъезжались
между скриптами. Модуль не тянет тяжёлых зависимостей (RDKit/admet-ai) -
именно поэтому вынесен отдельно, а не импортируется из reference_inhibitors.py.
"""

REFERENCE_DRUGS = {
    "fda_ema": [
        "Lenvatinib", "Sorafenib", "Regorafenib", "Sunitinib", "Pazopanib",
        "Axitinib", "Tivozanib", "Cabozantinib", "Vandetanib", "Nintedanib",
        "Fruquintinib", "Ponatinib",
    ],
    "china_nmpa": [
        "Apatinib", "Anlotinib", "Famitinib", "Surufatinib", "Donafenib",
    ],
    "failed": [
        "Vatalanib", "Cediranib", "Motesanib", "Linifanib", "Foretinib",
        "Semaxanib",
    ],
}

CATEGORY_LABELS = {
    "fda_ema": "Одобрен FDA/EMA",
    "china_nmpa": "Одобрен только в Китае (NMPA)",
    "failed": "Провалил разработку / снят",
}
CATEGORY_COLORS = {
    "fda_ema": "#2a9d34",
    "china_nmpa": "#e08e0b",
    "failed": "#c0392b",
}
