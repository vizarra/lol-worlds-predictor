"""Rutas del proyecto. Todo se resuelve desde la raíz del repositorio."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_OE = RAW / "oracles_elixir"
RAW_OE_HISTORIAL = RAW_OE / "_historial"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
DB = DATA / "lol.duckdb"
CONFIG = ROOT / "config"
