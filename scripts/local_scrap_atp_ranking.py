import re
import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from pathlib import Path
import pandas as pd

import sys, os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_settings

SETTINGS = load_settings()
RANKING_CFG = SETTINGS.get("rankings", {})
OUT_DIR = (PROJECT_ROOT / RANKING_CFG.get("atp_points_dir", "data/bronze/rankings")).resolve()


URL = "https://www.atptour.com/en/rankings/singles?rankRange=0-5000&dateWeek=Current+Week"


def click_if_present(driver, by, selector, timeout=3):
    try:
        el = WebDriverWait(driver, timeout).until(EC.element_to_be_clickable((by, selector)))
        el.click()
        return True
    except Exception:
        return False

def scroll_to_bottom(driver, pause=1.0, max_wait_loops=10):
    """
    Fait défiler jusqu'au bas de la page. Boucle tant que la hauteur augmente.
    max_wait_loops limite les tours sans changement de hauteur.
    """
    last_height = driver.execute_script("return document.body.scrollHeight")
    stable_loops = 0
    while stable_loops < max_wait_loops:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(pause)
        new_height = driver.execute_script("return document.body.scrollHeight")
        if new_height == last_height:
            stable_loops += 1
            print(f"[DEBUG] Scroll loop stable ({stable_loops}/{max_wait_loops}).")
        else:
            print(f"[DEBUG] Scroll height increased from {last_height} to {new_height}.")
            stable_loops = 0
            last_height = new_height

def clean_points(txt):
    # Garde uniquement les chiffres (les points sont des entiers sur le site ATP)
    digits = re.sub(r"[^\d]", "", txt or "")
    return int(digits) if digits else None

def split_first_last(full_name):
    # Découpe simple: tout sauf le dernier mot = prénom(s), dernier mot = nom
    if not full_name:
        return None, None
    parts = full_name.strip().split()
    if len(parts) == 1:
        return parts[0], ""
    return " ".join(parts[:-1]), parts[-1]

def main():
    chrome_opts = Options()
    # Laisse la fenêtre visible (commenter la ligne suivante si tu veux headless)
    # chrome_opts.add_argument("--headless=new")
    chrome_opts.add_argument("--disable-gpu")
    chrome_opts.add_argument("--no-sandbox")
    chrome_opts.add_argument("--window-size=1280,2000")
    chrome_opts.add_argument("--disable-blink-features=AutomationControlled")
    driver = webdriver.Chrome(options=chrome_opts)

    try:
        print(f"[DEBUG] Navigating to {URL}")
        driver.get(URL)

        # Accepte le banner cookies OneTrust si présent
        if click_if_present(driver, By.ID, "onetrust-accept-btn-handler", timeout=5):
            print("[DEBUG] Cookie banner accepted.")
        else:
            print("[DEBUG] Cookie banner not visible.")

        # Attends que des lignes soient présentes
        WebDriverWait(driver, 15).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, ".lower-row"))
        )
        print("[DEBUG] Ranking rows detected on page.")

        # Scroll pour charger tout le contenu (au cas où la page ajoute du contenu en bas)
        scroll_to_bottom(driver, pause=1.0, max_wait_loops=6)

        rows = driver.find_elements(By.CSS_SELECTOR, ".desktop-table.non-live .lower-row")
        print(f"[DEBUG] Rows collected after scroll: {len(rows)}")
        data = []
        for idx, row in enumerate(rows, start=1):
            preview_lines = row.text.splitlines()
            if preview_lines:
                preview = " | ".join(preview_lines[:3])
                print(f"[DEBUG] Row {idx} preview: {preview}")
            else:
                print(f"[DEBUG] Row {idx} preview: <empty>")

            rank = None
            rank_txt = ""
            try:
                # rank : ".lower-row .rank"
                rank_el = row.find_element(By.CSS_SELECTOR, "td.rank")
                rank_txt = rank_el.text.strip()
                # Certains affichages utilisent des virgules/espace; on garde le nombre
                rank_digits = re.sub(r"[^\d]", "", rank_txt)
                rank = int(rank_digits) if rank_digits else None
            except Exception as exc:
                print(f"[DEBUG] Row {idx}: erreur extraction rang ({exc}).")
                rank = None

            points = None
            points_text = ""
            try:
                # points : ".lower-row .points"
                points_el = row.find_element(By.CSS_SELECTOR, ".points")
                points_text = points_el.text.strip()
                points = clean_points(points_text)
            except Exception as exc:
                print(f"[DEBUG] Row {idx}: erreur extraction points ({exc}).")
                points = None

            full_name = None
            # prénom/nom: ".lower-row .player .player-stats .name a"  (corrigé)
            # On essaie d'abord le sélecteur demandé, puis quelques fallback
            name_selectors = [
                ".player .player-stats .name a",
                ".player .name a",
                ".player a[href*='/players/']",
                "a[href*='/players/']",
            ]
            for sel in name_selectors:
                try:
                    name_el = row.find_element(By.CSS_SELECTOR, sel)
                    full_name = name_el.text.strip()
                    if full_name:
                        break
                except Exception:
                    continue
            if not full_name:
                print(f"[DEBUG] Row {idx}: aucun nom trouvé via sélecteurs {name_selectors}.")

            first_name, last_name = split_first_last(full_name or "")

            # Ignore les lignes sans rang ou sans nom
            if rank is None or not full_name:
                print(f"[DEBUG] Row {idx} ignorée (rank={rank}, full_name={full_name}).")
                continue

            print(
                f"[DEBUG] Ajout joueur row {idx}: rank={rank}, points={points}, "
                f"nom='{first_name} {last_name}', raw_rank='{rank_txt}', raw_points='{points_text}'"
            )

            data.append({
                "rank": rank,
                "points": points,
                "first_name": first_name,
                "last_name": last_name,
            })

        print(f"[DEBUG] Joueurs collectés (avec éventuels ex aequo): {len(data)}")

        if not data:
            print("[DEBUG] Aucun joueur collecté : CSV non écrit.")
            return

        df = pd.DataFrame(data, columns=["rank", "points", "first_name", "last_name"])
        df = df.sort_values(
            by=["rank", "points", "last_name", "first_name"],
            ascending=[True, False, True, True],
            kind="stable",
        )

        os.makedirs(OUT_DIR, exist_ok=True)
        current_date = pd.to_datetime("today").strftime("%Y-%m-%d_%H-%M-%S")
        csv_out = os.path.join(OUT_DIR, f"weekly_atp_ranking_{current_date}.csv")
        df.to_csv(csv_out, index=False, encoding="utf-8")

        print(f"OK: {len(df)} joueurs sauvegardés dans {csv_out}")
    finally:
        driver.quit()

if __name__ == "__main__":
    main()
