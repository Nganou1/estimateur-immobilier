"""Adresse → coordonnées GPS, avec le service public de géocodage (IGN, Géoplateforme)."""
import requests

URL = "https://data.geopf.fr/geocodage/search"


class GeocodageIndisponible(Exception):
    pass


def chercher_adresse(texte: str, code_commune: str, limite: int = 5) -> list[dict]:
    """Adresses trouvées dans la commune choisie, de la plus à la moins probable."""
    texte = " ".join(texte.split())
    if len(texte) < 3:
        return []
    try:
        rep = requests.get(URL, params={"q": texte[:200], "citycode": code_commune, "limit": limite}, timeout=6)
        rep.raise_for_status()
        elements = rep.json().get("features", [])
    except (requests.RequestException, ValueError) as e:
        raise GeocodageIndisponible("Le service d'adresses ne répond pas.") from e
    resultats = []
    for f in elements:
        p = f.get("properties", {})
        # une réponse « commune entière » n'apporte rien de plus que le mode commune
        if p.get("type") not in ("housenumber", "street") or p.get("citycode") != code_commune:
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        resultats.append({"libelle": p.get("label", texte), "longitude": lon, "latitude": lat})
    return resultats
