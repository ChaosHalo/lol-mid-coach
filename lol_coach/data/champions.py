from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Iterable, Optional

import cv2
import numpy as np
import requests

from lol_coach.models import ChampionProfile

logger = logging.getLogger(__name__)


# Curated champion combat/macro attributes tailored for Mid-lane decision making.
# Any champion not explicitly listed falls back to a sensible role-aware default.
CHAMPION_DB: Dict[str, ChampionProfile] = {
    # --- Junglers ---
    "LeeSin": ChampionProfile("LeeSin", "盲僧", ("JUNGLE",), gank_threat=0.90, early_gank_time=165, level6_spike=0.75, cc_setup=0.65, mobility=0.90, waveclear=0.55, roam_affinity=0.80),
    "JarvanIV": ChampionProfile("JarvanIV", "皇子", ("JUNGLE",), gank_threat=0.92, early_gank_time=150, level6_spike=0.85, cc_setup=0.90, mobility=0.70, waveclear=0.55, roam_affinity=0.85),
    "Elise": ChampionProfile("Elise", "蜘蛛", ("JUNGLE",), gank_threat=0.92, early_gank_time=155, level6_spike=0.35, cc_setup=0.85, mobility=0.65, waveclear=0.45, roam_affinity=0.80),
    "XinZhao": ChampionProfile("XinZhao", "赵信", ("JUNGLE",), gank_threat=0.86, early_gank_time=160, level6_spike=0.55, cc_setup=0.75, mobility=0.65, waveclear=0.50, roam_affinity=0.75),
    "Vi": ChampionProfile("Vi", "蔚", ("JUNGLE",), gank_threat=0.85, early_gank_time=180, level6_spike=0.95, cc_setup=0.92, mobility=0.70, waveclear=0.55, roam_affinity=0.80),
    "Nocturne": ChampionProfile("Nocturne", "梦魇", ("JUNGLE",), gank_threat=0.75, early_gank_time=205, level6_spike=0.98, cc_setup=0.70, mobility=0.55, waveclear=0.75, roam_affinity=0.90),
    "Nunu": ChampionProfile("Nunu", "努努", ("JUNGLE",), gank_threat=0.90, early_gank_time=150, level6_spike=0.55, cc_setup=0.85, mobility=0.75, waveclear=0.60, roam_affinity=0.90),
    "Shaco": ChampionProfile("Shaco", "小丑", ("JUNGLE",), gank_threat=0.92, early_gank_time=145, level6_spike=0.55, cc_setup=0.65, mobility=0.85, waveclear=0.45, roam_affinity=0.85),
    "Zac": ChampionProfile("Zac", "扎克", ("JUNGLE",), gank_threat=0.88, early_gank_time=185, level6_spike=0.80, cc_setup=0.92, mobility=0.75, waveclear=0.55, roam_affinity=0.85),
    "Viego": ChampionProfile("Viego", "佛耶戈", ("JUNGLE",), gank_threat=0.76, early_gank_time=190, level6_spike=0.75, cc_setup=0.65, mobility=0.70, waveclear=0.60, roam_affinity=0.75),
    "Hecarim": ChampionProfile("Hecarim", "人马", ("JUNGLE",), gank_threat=0.82, early_gank_time=190, level6_spike=0.85, cc_setup=0.75, mobility=0.85, waveclear=0.70, roam_affinity=0.85),
    "Amumu": ChampionProfile("Amumu", "阿木木", ("JUNGLE", "UTILITY"), gank_threat=0.82, early_gank_time=185, level6_spike=0.90, cc_setup=0.95, mobility=0.45, waveclear=0.60, roam_affinity=0.70),
    "Sejuani": ChampionProfile("Sejuani", "猪妹", ("JUNGLE",), gank_threat=0.84, early_gank_time=185, level6_spike=0.88, cc_setup=0.92, mobility=0.60, waveclear=0.55, roam_affinity=0.75),
    "Maokai": ChampionProfile("Maokai", "大树", ("JUNGLE", "UTILITY"), gank_threat=0.86, early_gank_time=175, level6_spike=0.85, cc_setup=0.95, mobility=0.40, waveclear=0.55, roam_affinity=0.75),
    "Poppy": ChampionProfile("Poppy", "波比", ("JUNGLE", "UTILITY", "TOP"), gank_threat=0.80, early_gank_time=170, level6_spike=0.65, cc_setup=0.82, mobility=0.55, waveclear=0.55, roam_affinity=0.75),
    "Nidalee": ChampionProfile("Nidalee", "豹女", ("JUNGLE",), gank_threat=0.78, early_gank_time=165, level6_spike=0.45, cc_setup=0.25, mobility=0.90, waveclear=0.60, roam_affinity=0.85),
    "Graves": ChampionProfile("Graves", "男枪", ("JUNGLE",), gank_threat=0.65, early_gank_time=195, level6_spike=0.65, cc_setup=0.35, mobility=0.70, waveclear=0.75, roam_affinity=0.65),
    "Kindred": ChampionProfile("Kindred", "千珏", ("JUNGLE",), gank_threat=0.72, early_gank_time=175, level6_spike=0.60, cc_setup=0.35, mobility=0.80, waveclear=0.60, roam_affinity=0.75),
    "Lillia": ChampionProfile("Lillia", "莉莉娅", ("JUNGLE",), gank_threat=0.58, early_gank_time=205, level6_spike=0.82, cc_setup=0.65, mobility=0.85, waveclear=0.75, roam_affinity=0.70),
    "Evelynn": ChampionProfile("Evelynn", "寡妇", ("JUNGLE",), gank_threat=0.70, early_gank_time=210, level6_spike=0.98, cc_setup=0.75, mobility=0.65, waveclear=0.55, roam_affinity=0.85),
    "Karthus": ChampionProfile("Karthus", "死歌", ("JUNGLE",), gank_threat=0.42, early_gank_time=215, level6_spike=0.70, cc_setup=0.45, mobility=0.25, waveclear=0.90, roam_affinity=0.45),
    "Kayn": ChampionProfile("Kayn", "凯隐", ("JUNGLE",), gank_threat=0.74, early_gank_time=195, level6_spike=0.75, cc_setup=0.55, mobility=0.90, waveclear=0.75, roam_affinity=0.85),
    "Khazix": ChampionProfile("Khazix", "螳螂", ("JUNGLE",), gank_threat=0.75, early_gank_time=190, level6_spike=0.80, cc_setup=0.40, mobility=0.85, waveclear=0.55, roam_affinity=0.80),
    "Rengar": ChampionProfile("Rengar", "狮子狗", ("JUNGLE",), gank_threat=0.74, early_gank_time=195, level6_spike=0.95, cc_setup=0.60, mobility=0.75, waveclear=0.60, roam_affinity=0.85),
    "RekSai": ChampionProfile("RekSai", "挖掘机", ("JUNGLE",), gank_threat=0.90, early_gank_time=160, level6_spike=0.75, cc_setup=0.82, mobility=0.80, waveclear=0.55, roam_affinity=0.85),
    "Fiddlesticks": ChampionProfile("Fiddlesticks", "稻草人", ("JUNGLE",), gank_threat=0.68, early_gank_time=205, level6_spike=0.96, cc_setup=0.85, mobility=0.35, waveclear=0.70, roam_affinity=0.80),
    "Diana": ChampionProfile("Diana", "皎月", ("JUNGLE", "MIDDLE"), gank_threat=0.68, early_gank_time=200, level6_spike=0.88, cc_setup=0.65, mobility=0.65, waveclear=0.75, roam_affinity=0.72),
    "Ekko": ChampionProfile("Ekko", "艾克", ("JUNGLE", "MIDDLE"), gank_threat=0.76, early_gank_time=185, level6_spike=0.78, cc_setup=0.68, mobility=0.88, waveclear=0.80, roam_affinity=0.82),
    "MasterYi": ChampionProfile("MasterYi", "剑圣", ("JUNGLE",), gank_threat=0.52, early_gank_time=205, level6_spike=0.78, cc_setup=0.20, mobility=0.70, waveclear=0.65, roam_affinity=0.60),
    "Briar": ChampionProfile("Briar", "贝蕾亚", ("JUNGLE",), gank_threat=0.82, early_gank_time=185, level6_spike=0.88, cc_setup=0.78, mobility=0.75, waveclear=0.60, roam_affinity=0.82),
    "Skarner": ChampionProfile("Skarner", "蝎子", ("JUNGLE",), gank_threat=0.85, early_gank_time=180, level6_spike=0.90, cc_setup=0.90, mobility=0.65, waveclear=0.60, roam_affinity=0.80),
    "Volibear": ChampionProfile("Volibear", "狗熊", ("JUNGLE", "TOP"), gank_threat=0.82, early_gank_time=175, level6_spike=0.85, cc_setup=0.82, mobility=0.58, waveclear=0.65, roam_affinity=0.78),
    "Gragas": ChampionProfile("Gragas", "酒桶", ("JUNGLE", "TOP", "MIDDLE"), gank_threat=0.84, early_gank_time=175, level6_spike=0.82, cc_setup=0.88, mobility=0.70, waveclear=0.72, roam_affinity=0.80),
    "Ivern": ChampionProfile("Ivern", "翠神", ("JUNGLE",), gank_threat=0.70, early_gank_time=180, level6_spike=0.75, cc_setup=0.78, mobility=0.45, waveclear=0.55, roam_affinity=0.78),
    "Zyra": ChampionProfile("Zyra", "婕拉", ("JUNGLE", "UTILITY"), gank_threat=0.62, early_gank_time=195, level6_spike=0.78, cc_setup=0.80, mobility=0.25, waveclear=0.85, roam_affinity=0.60),
    "Brand": ChampionProfile("Brand", "火男", ("JUNGLE", "UTILITY", "MIDDLE"), gank_threat=0.55, early_gank_time=200, level6_spike=0.78, cc_setup=0.68, mobility=0.25, waveclear=0.88, roam_affinity=0.55),
    "Udyr": ChampionProfile("Udyr", "乌迪尔", ("JUNGLE", "TOP"), gank_threat=0.74, early_gank_time=185, level6_spike=0.55, cc_setup=0.78, mobility=0.72, waveclear=0.75, roam_affinity=0.75),
    "Belveth": ChampionProfile("Belveth", "卑尔维斯", ("JUNGLE",), gank_threat=0.78, early_gank_time=175, level6_spike=0.75, cc_setup=0.68, mobility=0.88, waveclear=0.68, roam_affinity=0.80),
    "Shyvana": ChampionProfile("Shyvana", "龙女", ("JUNGLE",), gank_threat=0.42, early_gank_time=215, level6_spike=0.82, cc_setup=0.25, mobility=0.55, waveclear=0.85, roam_affinity=0.50),
    "Wukong": ChampionProfile("MonkeyKing", "猴子", ("JUNGLE", "TOP"), gank_threat=0.76, early_gank_time=190, level6_spike=0.90, cc_setup=0.80, mobility=0.78, waveclear=0.55, roam_affinity=0.72),
    "MonkeyKing": ChampionProfile("MonkeyKing", "猴子", ("JUNGLE", "TOP"), gank_threat=0.76, early_gank_time=190, level6_spike=0.90, cc_setup=0.80, mobility=0.78, waveclear=0.55, roam_affinity=0.72),

    # --- Mid Laners ---
    "Ahri": ChampionProfile("Ahri", "阿狸", ("MIDDLE",), gank_threat=0.68, cc_setup=0.78, mobility=0.85, waveclear=0.82, roam_affinity=0.88),
    "Zoe": ChampionProfile("Zoe", "佐伊", ("MIDDLE",), gank_threat=0.62, cc_setup=0.82, mobility=0.45, waveclear=0.76, roam_affinity=0.74),
    "Orianna": ChampionProfile("Orianna", "发条", ("MIDDLE",), gank_threat=0.45, cc_setup=0.72, mobility=0.35, waveclear=0.85, roam_affinity=0.48),
    "Syndra": ChampionProfile("Syndra", "辛德拉", ("MIDDLE",), gank_threat=0.55, cc_setup=0.82, mobility=0.30, waveclear=0.80, roam_affinity=0.55),
    "Viktor": ChampionProfile("Viktor", "维克托", ("MIDDLE",), gank_threat=0.40, cc_setup=0.55, mobility=0.30, waveclear=0.88, roam_affinity=0.42),
    "Azir": ChampionProfile("Azir", "沙皇", ("MIDDLE",), gank_threat=0.50, cc_setup=0.75, mobility=0.72, waveclear=0.85, roam_affinity=0.52),
    "Hwei": ChampionProfile("Hwei", "彗", ("MIDDLE",), gank_threat=0.52, cc_setup=0.75, mobility=0.32, waveclear=0.90, roam_affinity=0.55),
    "Lux": ChampionProfile("Lux", "拉克丝", ("MIDDLE", "UTILITY"), gank_threat=0.55, cc_setup=0.76, mobility=0.25, waveclear=0.85, roam_affinity=0.55),
    "Xerath": ChampionProfile("Xerath", "泽拉斯", ("MIDDLE", "UTILITY"), gank_threat=0.48, cc_setup=0.65, mobility=0.20, waveclear=0.88, roam_affinity=0.58),
    "Zed": ChampionProfile("Zed", "劫", ("MIDDLE",), gank_threat=0.72, cc_setup=0.35, mobility=0.92, waveclear=0.72, roam_affinity=0.85),
    "Yasuo": ChampionProfile("Yasuo", "亚索", ("MIDDLE",), gank_threat=0.58, cc_setup=0.65, mobility=0.72, waveclear=0.78, roam_affinity=0.58),
    "Yone": ChampionProfile("Yone", "永恩", ("MIDDLE", "TOP"), gank_threat=0.65, cc_setup=0.78, mobility=0.78, waveclear=0.75, roam_affinity=0.65),
    "Sylas": ChampionProfile("Sylas", "塞拉斯", ("MIDDLE",), gank_threat=0.78, cc_setup=0.78, mobility=0.82, waveclear=0.65, roam_affinity=0.85),
    "Akali": ChampionProfile("Akali", "阿卡丽", ("MIDDLE", "TOP"), gank_threat=0.72, cc_setup=0.45, mobility=0.95, waveclear=0.62, roam_affinity=0.84),
    "Katarina": ChampionProfile("Katarina", "卡特琳娜", ("MIDDLE",), gank_threat=0.75, cc_setup=0.25, mobility=0.92, waveclear=0.68, roam_affinity=0.92),
    "Talon": ChampionProfile("Talon", "男刀", ("MIDDLE", "JUNGLE"), gank_threat=0.82, cc_setup=0.30, mobility=0.95, waveclear=0.80, roam_affinity=0.96),
    "Fizz": ChampionProfile("Fizz", "小鱼人", ("MIDDLE",), gank_threat=0.74, cc_setup=0.68, mobility=0.92, waveclear=0.62, roam_affinity=0.84),
    "Leblanc": ChampionProfile("Leblanc", "妖姬", ("MIDDLE",), gank_threat=0.80, cc_setup=0.82, mobility=0.95, waveclear=0.60, roam_affinity=0.88),
    "TwistedFate": ChampionProfile("TwistedFate", "卡牌", ("MIDDLE",), gank_threat=0.85, level6_spike=0.95, cc_setup=0.92, mobility=0.35, waveclear=0.85, roam_affinity=0.98, semi_global_ult=True, skirmish_power=0.58, anti_gank_turn=0.38, ult_verb="开大飞"),
    "Galio": ChampionProfile("Galio", "加里奥", ("MIDDLE",), gank_threat=0.84, level6_spike=0.94, cc_setup=0.94, mobility=0.58, waveclear=0.88, roam_affinity=0.96, semi_global_ult=True, skirmish_power=0.86, anti_gank_turn=0.78, ult_verb="英雄登场支援"),
    "Pantheon": ChampionProfile("Pantheon", "潘森", ("MIDDLE", "TOP", "UTILITY"), gank_threat=0.92, level6_spike=0.96, cc_setup=0.95, mobility=0.56, waveclear=0.76, roam_affinity=0.98, semi_global_ult=True, skirmish_power=0.95, anti_gank_turn=0.82, ult_verb="跳大抓"),
    "Kled": ChampionProfile("Kled", "克烈", ("MIDDLE", "TOP"), gank_threat=0.90, level6_spike=0.95, cc_setup=0.78, mobility=0.82, waveclear=0.74, roam_affinity=0.96, semi_global_ult=True, skirmish_power=0.96, anti_gank_turn=0.88, ult_verb="开大冲"),
    "Taliyah": ChampionProfile("Taliyah", "岩雀", ("MIDDLE", "JUNGLE"), gank_threat=0.82, level6_spike=0.90, cc_setup=0.82, mobility=0.55, waveclear=0.88, roam_affinity=0.94, semi_global_ult=True, skirmish_power=0.74, anti_gank_turn=0.50, ult_verb="封路抓"),
    "Lissandra": ChampionProfile("Lissandra", "丽桑卓", ("MIDDLE",), gank_threat=0.84, level6_spike=0.88, cc_setup=0.95, mobility=0.72, waveclear=0.82, roam_affinity=0.88),
    "Annie": ChampionProfile("Annie", "安妮", ("MIDDLE",), gank_threat=0.78, level6_spike=0.88, cc_setup=0.92, mobility=0.30, waveclear=0.72, roam_affinity=0.78),
    "Malzahar": ChampionProfile("Malzahar", "马尔扎哈", ("MIDDLE",), gank_threat=0.68, level6_spike=0.95, cc_setup=0.92, mobility=0.28, waveclear=0.90, roam_affinity=0.55),
    "Neeko": ChampionProfile("Neeko", "妮蔻", ("MIDDLE", "UTILITY"), gank_threat=0.78, cc_setup=0.88, mobility=0.55, waveclear=0.82, roam_affinity=0.82),
    "Vex": ChampionProfile("Vex", "薇古丝", ("MIDDLE",), gank_threat=0.76, level6_spike=0.90, cc_setup=0.84, mobility=0.48, waveclear=0.82, roam_affinity=0.88),
    "Aurora": ChampionProfile("Aurora", "阿萝拉", ("MIDDLE", "TOP"), gank_threat=0.68, level6_spike=0.85, cc_setup=0.68, mobility=0.84, waveclear=0.80, roam_affinity=0.82),
    "Ryze": ChampionProfile("Ryze", "瑞兹", ("MIDDLE",), gank_threat=0.72, level6_spike=0.82, cc_setup=0.84, mobility=0.45, waveclear=0.92, roam_affinity=0.86),
    "Cassiopeia": ChampionProfile("Cassiopeia", "蛇女", ("MIDDLE",), gank_threat=0.55, cc_setup=0.75, mobility=0.35, waveclear=0.75, roam_affinity=0.45),
    "Veigar": ChampionProfile("Veigar", "小法", ("MIDDLE",), gank_threat=0.55, cc_setup=0.84, mobility=0.22, waveclear=0.72, roam_affinity=0.45),
    "Kassadin": ChampionProfile("Kassadin", "卡萨丁", ("MIDDLE",), gank_threat=0.55, level6_spike=0.85, cc_setup=0.40, mobility=0.82, waveclear=0.58, roam_affinity=0.72),
    "AurelionSol": ChampionProfile("AurelionSol", "龙王", ("MIDDLE",), gank_threat=0.62, cc_setup=0.68, mobility=0.65, waveclear=0.88, roam_affinity=0.78),
    "Qiyana": ChampionProfile("Qiyana", "奇亚娜", ("MIDDLE", "JUNGLE"), gank_threat=0.82, level6_spike=0.85, cc_setup=0.78, mobility=0.90, waveclear=0.72, roam_affinity=0.90),
    "Irelia": ChampionProfile("Irelia", "刀妹", ("MIDDLE", "TOP"), gank_threat=0.65, cc_setup=0.72, mobility=0.78, waveclear=0.78, roam_affinity=0.62),
    "Tristana": ChampionProfile("Tristana", "小炮", ("MIDDLE", "BOTTOM"), gank_threat=0.55, cc_setup=0.35, mobility=0.84, waveclear=0.85, roam_affinity=0.55),
    "Corki": ChampionProfile("Corki", "飞机", ("MIDDLE", "BOTTOM"), gank_threat=0.50, cc_setup=0.25, mobility=0.72, waveclear=0.82, roam_affinity=0.55),
    "Smolder": ChampionProfile("Smolder", "斯莫德", ("MIDDLE", "BOTTOM"), gank_threat=0.35, cc_setup=0.25, mobility=0.62, waveclear=0.75, roam_affinity=0.38),
    "Anivia": ChampionProfile("Anivia", "冰鸟", ("MIDDLE",), gank_threat=0.48, cc_setup=0.86, mobility=0.18, waveclear=0.92, roam_affinity=0.42),
    "Swain": ChampionProfile("Swain", "乌鸦", ("MIDDLE", "UTILITY", "TOP"), gank_threat=0.58, cc_setup=0.80, mobility=0.25, waveclear=0.76, roam_affinity=0.58),
    "Mel": ChampionProfile("Mel", "梅尔", ("MIDDLE", "UTILITY"), gank_threat=0.52, cc_setup=0.72, mobility=0.32, waveclear=0.84, roam_affinity=0.55),
    "Naafiri": ChampionProfile("Naafiri", "纳亚菲利", ("MIDDLE", "JUNGLE"), gank_threat=0.76, level6_spike=0.85, cc_setup=0.42, mobility=0.88, waveclear=0.72, roam_affinity=0.88),

    # --- Supports (critical for Mid roam ganks & bot roam setup!) ---
    "Thresh": ChampionProfile("Thresh", "锤石", ("UTILITY",), gank_threat=0.86, cc_setup=0.92, mobility=0.45, roam_affinity=0.88),
    "Nautilus": ChampionProfile("Nautilus", "泰坦", ("UTILITY",), gank_threat=0.88, cc_setup=0.96, mobility=0.45, roam_affinity=0.88),
    "Leona": ChampionProfile("Leona", "曙光", ("UTILITY",), gank_threat=0.88, cc_setup=0.96, mobility=0.40, roam_affinity=0.86),
    "Pyke": ChampionProfile("Pyke", "派克", ("UTILITY",), gank_threat=0.92, cc_setup=0.88, mobility=0.92, roam_affinity=0.96),
    "Bard": ChampionProfile("Bard", "巴德", ("UTILITY",), gank_threat=0.85, cc_setup=0.82, mobility=0.85, roam_affinity=0.96),
    "Blitzcrank": ChampionProfile("Blitzcrank", "机器人", ("UTILITY",), gank_threat=0.88, cc_setup=0.92, mobility=0.45, roam_affinity=0.88),
    "Rakan": ChampionProfile("Rakan", "洛", ("UTILITY",), gank_threat=0.84, cc_setup=0.90, mobility=0.90, roam_affinity=0.88),
    "Alistar": ChampionProfile("Alistar", "牛头", ("UTILITY",), gank_threat=0.86, cc_setup=0.94, mobility=0.50, roam_affinity=0.88),
    "Rell": ChampionProfile("Rell", "芮尔", ("UTILITY",), gank_threat=0.86, cc_setup=0.95, mobility=0.55, roam_affinity=0.86),
    "Braum": ChampionProfile("Braum", "布隆", ("UTILITY",), gank_threat=0.65, cc_setup=0.82, mobility=0.50, roam_affinity=0.65),
    "Karma": ChampionProfile("Karma", "卡尔玛", ("UTILITY", "MIDDLE"), gank_threat=0.58, cc_setup=0.65, mobility=0.55, roam_affinity=0.65),
    "Lulu": ChampionProfile("Lulu", "璐璐", ("UTILITY",), gank_threat=0.42, cc_setup=0.68, mobility=0.48, roam_affinity=0.42),
    "Nami": ChampionProfile("Nami", "娜美", ("UTILITY",), gank_threat=0.55, cc_setup=0.75, mobility=0.42, roam_affinity=0.55),
    "Janna": ChampionProfile("Janna", "风女", ("UTILITY",), gank_threat=0.45, cc_setup=0.65, mobility=0.65, roam_affinity=0.65),
    "Milio": ChampionProfile("Milio", "米利欧", ("UTILITY",), gank_threat=0.35, cc_setup=0.52, mobility=0.45, roam_affinity=0.38),
    "Renata": ChampionProfile("Renata", "烈娜塔", ("UTILITY",), gank_threat=0.52, cc_setup=0.76, mobility=0.30, roam_affinity=0.50),

    # --- Top Laners ---
    "Renekton": ChampionProfile("Renekton", "鳄鱼", ("TOP",), cc_setup=0.88, mobility=0.72, waveclear=0.72),
    "Camille": ChampionProfile("Camille", "青钢影", ("TOP",), cc_setup=0.92, mobility=0.88, waveclear=0.55),
    "Jax": ChampionProfile("Jax", "武器", ("TOP",), cc_setup=0.82, mobility=0.78, waveclear=0.60),
    "Aatrox": ChampionProfile("Aatrox", "剑魔", ("TOP",), cc_setup=0.76, mobility=0.60, waveclear=0.70),
    "Darius": ChampionProfile("Darius", "诺手", ("TOP",), cc_setup=0.72, mobility=0.28, waveclear=0.68),
    "Ornn": ChampionProfile("Ornn", "奥恩", ("TOP",), cc_setup=0.90, mobility=0.45, waveclear=0.68),
    "Malphite": ChampionProfile("Malphite", "石头人", ("TOP",), cc_setup=0.88, mobility=0.40, waveclear=0.62),
    "Gnar": ChampionProfile("Gnar", "纳尔", ("TOP",), cc_setup=0.78, mobility=0.72, waveclear=0.65),
    "KSante": ChampionProfile("KSante", "奎桑提", ("TOP",), cc_setup=0.84, mobility=0.78, waveclear=0.62),
    "Fiora": ChampionProfile("Fiora", "剑姬", ("TOP",), cc_setup=0.42, mobility=0.82, waveclear=0.55),
    "Mordekaiser": ChampionProfile("Mordekaiser", "铁男", ("TOP",), cc_setup=0.58, mobility=0.25, waveclear=0.72),
    "Sett": ChampionProfile("Sett", "腕豪", ("TOP",), cc_setup=0.80, mobility=0.35, waveclear=0.68),
    "Shen": ChampionProfile("Shen", "慎", ("TOP",), gank_threat=0.72, level6_spike=0.90, cc_setup=0.85, mobility=0.58, roam_affinity=0.90, semi_global_ult=True, skirmish_power=0.72, anti_gank_turn=0.75, ult_verb="大招保"),
    "Rumble": ChampionProfile("Rumble", "兰博", ("TOP",), cc_setup=0.55, mobility=0.40, waveclear=0.82),
    "Jayce": ChampionProfile("Jayce", "杰斯", ("TOP", "MIDDLE"), cc_setup=0.45, mobility=0.62, waveclear=0.78),
    "Garen": ChampionProfile("Garen", "盖伦", ("TOP",), cc_setup=0.48, mobility=0.48, waveclear=0.72),
    "Riven": ChampionProfile("Riven", "锐雯", ("TOP",), cc_setup=0.78, mobility=0.90, waveclear=0.72),
    "Ambessa": ChampionProfile("Ambessa", "安蓓萨", ("TOP",), cc_setup=0.72, mobility=0.92, waveclear=0.68),
    "Chogath": ChampionProfile("Chogath", "大虫子", ("TOP", "MIDDLE"), cc_setup=0.82, mobility=0.22, waveclear=0.78),
    "DrMundo": ChampionProfile("DrMundo", "蒙多", ("TOP", "JUNGLE"), gank_threat=0.48, cc_setup=0.35, mobility=0.38, waveclear=0.72),
    "Kennen": ChampionProfile("Kennen", "凯南", ("TOP", "MIDDLE"), cc_setup=0.88, mobility=0.68, waveclear=0.70),
    "Sion": ChampionProfile("Sion", "塞恩", ("TOP",), cc_setup=0.86, mobility=0.35, waveclear=0.82, semi_global_ult=True, ult_verb="开车撞"),
    "Gwen": ChampionProfile("Gwen", "格温", ("TOP", "JUNGLE"), gank_threat=0.52, cc_setup=0.25, mobility=0.72, waveclear=0.78),
    "Zaahen": ChampionProfile("Zaahen", "扎恒", ("TOP", "JUNGLE"), gank_threat=0.75, cc_setup=0.72, mobility=0.75, waveclear=0.68),

    # --- ADCs ---
    "Kalista": ChampionProfile("Kalista", "滑板鞋", ("BOTTOM",), cc_setup=0.55, mobility=0.86, waveclear=0.65),
    "Yunara": ChampionProfile("Yunara", "芸阿娜", ("BOTTOM",), cc_setup=0.35, mobility=0.62, waveclear=0.74),
    "Jinx": ChampionProfile("Jinx", "金克丝", ("BOTTOM",), cc_setup=0.52, mobility=0.22, waveclear=0.78),
    "Kaisa": ChampionProfile("Kaisa", "卡莎", ("BOTTOM",), cc_setup=0.25, mobility=0.78, waveclear=0.70),
    "Ezreal": ChampionProfile("Ezreal", "伊泽瑞尔", ("BOTTOM",), cc_setup=0.15, mobility=0.90, waveclear=0.55),
    "Caitlyn": ChampionProfile("Caitlyn", "女警", ("BOTTOM",), cc_setup=0.58, mobility=0.48, waveclear=0.78),
    "Jhin": ChampionProfile("Jhin", "烬", ("BOTTOM",), cc_setup=0.72, mobility=0.35, waveclear=0.65),
    "Ashe": ChampionProfile("Ashe", "艾希", ("BOTTOM",), cc_setup=0.86, mobility=0.22, waveclear=0.65),
    "Varus": ChampionProfile("Varus", "韦鲁斯", ("BOTTOM",), cc_setup=0.76, mobility=0.20, waveclear=0.72),
    "Lucian": ChampionProfile("Lucian", "卢锡安", ("BOTTOM",), cc_setup=0.22, mobility=0.82, waveclear=0.68),
    "Xayah": ChampionProfile("Xayah", "霞", ("BOTTOM",), cc_setup=0.68, mobility=0.62, waveclear=0.75),
    "Aphelios": ChampionProfile("Aphelios", "厄斐琉斯", ("BOTTOM",), cc_setup=0.55, mobility=0.20, waveclear=0.72),
    "Vayne": ChampionProfile("Vayne", "薇恩", ("BOTTOM",), cc_setup=0.45, mobility=0.78, waveclear=0.40),
    "Draven": ChampionProfile("Draven", "德莱文", ("BOTTOM",), cc_setup=0.48, mobility=0.42, waveclear=0.62),
    "Samira": ChampionProfile("Samira", "莎弥拉", ("BOTTOM",), cc_setup=0.35, mobility=0.72, waveclear=0.62),
    "MissFortune": ChampionProfile("MissFortune", "女枪", ("BOTTOM",), cc_setup=0.40, mobility=0.38, waveclear=0.72),
    "Sivir": ChampionProfile("Sivir", "希维尔", ("BOTTOM",), cc_setup=0.20, mobility=0.58, waveclear=0.92),
    "Zeri": ChampionProfile("Zeri", "泽丽", ("BOTTOM",), cc_setup=0.30, mobility=0.88, waveclear=0.72),
    "KogMaw": ChampionProfile("KogMaw", "大嘴", ("BOTTOM",), cc_setup=0.30, mobility=0.18, waveclear=0.65),
    "Twitch": ChampionProfile("Twitch", "老鼠", ("BOTTOM", "JUNGLE"), gank_threat=0.82, cc_setup=0.25, mobility=0.35, waveclear=0.62, roam_affinity=0.80),
}

# Build fast lookup aliases (lowercase, stripped, and Chinese name aliases)
_ALIAS_MAP: Dict[str, str] = {}
for _cid, _prof in CHAMPION_DB.items():
    _ALIAS_MAP[_cid.lower()] = _cid
    _ALIAS_MAP[re.sub(r"[^a-z0-9]", "", _cid.lower())] = _cid
    _ALIAS_MAP[_prof.zh_name] = _cid

# Common Riot display-name discrepancies
_EXTRA_ALIASES = {
    "lee sin": "LeeSin",
    "jarvan iv": "JarvanIV",
    "xin zhao": "XinZhao",
    "twisted fate": "TwistedFate",
    "aurelion sol": "AurelionSol",
    "master yi": "MasterYi",
    "miss fortune": "MissFortune",
    "kog'maw": "KogMaw",
    "kogmaw": "KogMaw",
    "kai'sa": "Kaisa",
    "kha'zix": "Khazix",
    "rek'sai": "RekSai",
    "k'sante": "KSante",
    "wukong": "MonkeyKing",
    "leblanc": "Leblanc",
    "nunu & willump": "Nunu",
    "nunu&willump": "Nunu",
    "renata glasc": "Renata",
    "暮光星灵": "Zoe",
    "扭曲树精": "Maokai",
    "德邦总管": "XinZhao",
    "瘟疫之源": "Twitch",
    "卡牌大师": "TwistedFate",
    "皎月女神": "Diana",
    "虚空掠夺者": "Khazix",
    "深海泰坦": "Nautilus",
    "暴怒骑士": "Kled",
    "正义巨像": "Galio",
    "不屈之枪": "Pantheon",
}
for _k, _v in _EXTRA_ALIASES.items():
    _ALIAS_MAP[_k] = _v
    _ALIAS_MAP[re.sub(r"[^a-z0-9]", "", _k)] = _v


def normalize_champ_id(raw_name: str) -> str:
    """Normalize Riot API champion names (English or Chinese) to canonical Data Dragon IDs."""
    if not raw_name:
        return "Unknown"
    cleaned = raw_name.strip()
    if cleaned in _ALIAS_MAP:
        return _ALIAS_MAP[cleaned]
    lower = cleaned.lower()
    if lower in _ALIAS_MAP:
        return _ALIAS_MAP[lower]
    alnum = re.sub(r"[^a-z0-9]", "", lower)
    if alnum in _ALIAS_MAP:
        return _ALIAS_MAP[alnum]
    # Fallback: strip spaces/punctuation preserving CamelCase
    fallback = re.sub(r"[^A-Za-z0-9]", "", cleaned)
    return fallback or cleaned


def get_champion_profile(raw_name: str, role_hint: str = "UNKNOWN") -> ChampionProfile:
    cid = normalize_champ_id(raw_name)
    if cid in CHAMPION_DB:
        return CHAMPION_DB[cid]
    # Sensible role-aware default for champions outside the curated dictionary
    role = role_hint.upper()
    if role == "JUNGLE":
        return ChampionProfile(cid, raw_name or cid, ("JUNGLE",), gank_threat=0.72, early_gank_time=185, level6_spike=0.72, cc_setup=0.65, mobility=0.65, waveclear=0.60, roam_affinity=0.75)
    if role == "UTILITY":
        return ChampionProfile(cid, raw_name or cid, ("UTILITY",), gank_threat=0.65, cc_setup=0.78, mobility=0.45, roam_affinity=0.70)
    if role == "MIDDLE":
        return ChampionProfile(cid, raw_name or cid, ("MIDDLE",), gank_threat=0.60, cc_setup=0.60, mobility=0.55, waveclear=0.72, roam_affinity=0.65)
    if role == "BOTTOM":
        return ChampionProfile(cid, raw_name or cid, ("BOTTOM",), gank_threat=0.35, cc_setup=0.40, mobility=0.45, waveclear=0.68)
    return ChampionProfile(cid, raw_name or cid, (role or "UNKNOWN",))


class DataDragonIconCache:
    """Downloads and caches champion square icons from Riot Data Dragon for 10-champion matching."""

    VERSIONS_URL = "https://ddragon.leagueoflegends.com/api/versions.json"
    ICON_URL_TMPL = "https://ddragon.leagueoflegends.com/cdn/{version}/img/champion/{champ_id}.png"

    def __init__(self, cache_dir: Path, enabled: bool = True, timeout: float = 3.0) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        self.timeout = timeout
        self._version: Optional[str] = None
        self._mem_cache: Dict[str, np.ndarray] = {}

    def _get_latest_version(self) -> Optional[str]:
        if self._version:
            return self._version
        if not self.enabled:
            return None
        try:
            resp = requests.get(self.VERSIONS_URL, timeout=self.timeout)
            resp.raise_for_status()
            versions = resp.json()
            if versions:
                self._version = str(versions[0])
                return self._version
        except Exception as exc:
            logger.debug("DataDragon version lookup failed (offline fallback): %s", exc)
        return None

    def get_icon(self, champ_id: str, size: int = 24) -> Optional[np.ndarray]:
        """Return BGR icon resized to (size, size), or None if unavailable."""
        cid = normalize_champ_id(champ_id)
        cache_key = f"{cid}_{size}"
        if cache_key in self._mem_cache:
            return self._mem_cache[cache_key]

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        local_path = self.cache_dir / f"{cid}.png"

        if not local_path.exists() and self.enabled:
            version = self._get_latest_version()
            if version:
                url = self.ICON_URL_TMPL.format(version=version, champ_id=cid)
                try:
                    resp = requests.get(url, timeout=self.timeout)
                    if resp.status_code == 200 and resp.content:
                        local_path.write_bytes(resp.content)
                except Exception as exc:
                    logger.debug("Icon fetch failed for %s: %s", cid, exc)

        if local_path.exists():
            # Use np.fromfile + imdecode so Chinese Windows install directories work reliably
            raw_bytes = np.fromfile(str(local_path), dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR) if raw_bytes.size > 0 else None
            if img is not None and img.size > 0:
                resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
                self._mem_cache[cache_key] = resized
                return resized
        return None

    def prefetch(self, champ_ids: Iterable[str], size: int = 24) -> Dict[str, np.ndarray]:
        loaded: Dict[str, np.ndarray] = {}
        for cid in champ_ids:
            icon = self.get_icon(cid, size=size)
            if icon is not None:
                loaded[normalize_champ_id(cid)] = icon
        return loaded
