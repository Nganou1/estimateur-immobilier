"""Compteur d'estimations. Aucune adresse, aucun prix, aucune donnée personnelle."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

FICHIER = Path(__file__).resolve().parent.parent / "data" / "usage.db"


def _connexion(fichier):
    Path(fichier).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(fichier, timeout=5)
    c.execute("CREATE TABLE IF NOT EXISTS estimations (quand TEXT, session TEXT, type TEXT, mode TEXT, fiabilite TEXT)")
    return c


def enregistrer(session: str, type_bien: str, mode: str, fiabilite: str, fichier=FICHIER) -> None:
    with closing(_connexion(fichier)) as c, c:
        c.execute("INSERT INTO estimations VALUES (?,?,?,?,?)",
                  (datetime.now(timezone.utc).isoformat(timespec="seconds"), session, type_bien, mode, fiabilite))


def bilan(fichier=FICHIER) -> dict:
    with closing(_connexion(fichier)) as c:
        n, s = c.execute("SELECT COUNT(*), COUNT(DISTINCT session) FROM estimations").fetchone()
    return {"estimations": n, "sessions": s}
