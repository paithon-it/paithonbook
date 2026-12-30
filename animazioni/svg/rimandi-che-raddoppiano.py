"""La catena di assegnazioni che lo stesso strato risolve in tre iterazioni.

Il tempo è il contenuto: a ogni iterazione la stessa attenzione si applica alla
lista di assegnazioni che ha appena prodotto. Ogni variabile non ancora risolta
legge il lato destro di quella che nomina, quindi la distanza da cui legge
raddoppia (1, 2, 4) e con lei il numero delle variabili risolte (1, 2, 4, 8).

La scena esegue l'iterazione invece di ricopiarne il risultato: `strato()`
compone la lista dei rimandi con sé stessa, che è ciò che fa l'attenzione a
pesi fissi del programma della pagina. Le guardie difendono quello che la
didascalia promette, cioè le distanze e il numero delle variabili risolte, e
pretendono che le quattro liste siano quelle che il programma stampa e che il
testo alternativo della pagina sia quello calcolato qui.

Le linee partono dalla casella letta e arrivano a chi legge: in terracotta
quelle che portano il valore, in grigio quelle che portano un altro rimando. Il
riquadro «strato» fra una riga e l'altra è sempre lo stesso, perché i pesi sono
sempre gli stessi.
"""

import re
from pathlib import Path

from paithon_svg import *

NOME = "rimandi-che-raddoppiano"
TITOLO = "la catena di rimandi risolta dallo stesso strato in tre iterazioni"

PAGINA = (Path(__file__).resolve().parents[2] / "book" / "Transformers"
          / "loop-transformer.md")

NOMI = "abcdefgh"
VALORE = "7"

# --- la geometria -----------------------------------------------------------
X0, PX = 158, 61               # centro della prima colonna, passo fra le colonne
Y0, PY = 78, 90                # centro della prima riga, passo fra le righe
LC, HC = 40, 30                # la casella
XS, LS, HS = 58, 76, 26        # il riquadro «strato»: centro, larghezza, altezza
XD = X0 + 7 * PX + 38          # le etichette di destra


def strato(destra: dict) -> dict:
    """Un'iterazione: ogni variabile copia il lato destro di quella che nomina."""
    return {v: d if d == VALORE else destra[d] for v, d in destra.items()}


def esegui() -> list[dict]:
    """Le liste di assegnazioni dopo 0, 1, 2, ... iterazioni, fino alla fine."""
    destra = dict(zip(NOMI, VALORE + NOMI))
    stati = [destra]
    while set(destra.values()) != {VALORE}:
        destra = strato(destra)
        stati.append(destra)

    risolte = [list(s.values()).count(VALORE) for s in stati]
    if risolte != [1, 2, 4, 8]:
        raise AssertionError(f"le variabili risolte non raddoppiano: {risolte}")
    for k, s in enumerate(stati[:-1]):
        distanze = {NOMI.index(v) - NOMI.index(d)
                    for v, d in s.items() if d != VALORE}
        if distanze != {2 ** k}:
            raise AssertionError(f"iterazione {k + 1}: si legge da {distanze}")
    return stati


def testo_alternativo(stati: list[dict]) -> str:
    risolte = [list(s.values()).count(VALORE) for s in stati]
    return (
        f"Quattro righe di otto caselle, una casella per ogni variabile da a ad "
        f"h, con dentro il suo lato destro. In partenza {', '.join(stati[0].values())}: "
        f"{risolte[0]} variabile risolta. Fra una riga e la successiva si applica "
        f"sempre lo stesso strato. Alla prima iterazione ogni variabile legge "
        f"dalla casella accanto e le risolte diventano {risolte[1]}; alla seconda "
        f"legge due posti più indietro e diventano {risolte[2]}; alla terza "
        f"quattro posti più indietro, e tutte e {risolte[3]} valgono {VALORE}.")


def controlla_pagina(stati: list[dict], alt: str) -> None:
    """Il disegno, l'uscita del programma e il testo alternativo coincidono."""
    pagina = PAGINA.read_text(encoding="utf-8")
    stampate = re.findall(r"^iterazioni (\d): (.*?)   risolte: (\d)$", pagina, re.M)
    attese = [(str(k), "  ".join(f"{v}={d}" for v, d in s.items()),
               str(list(s.values()).count(VALORE))) for k, s in enumerate(stati)]
    if stampate != attese:
        raise AssertionError(f"la pagina stampa {stampate}, il disegno ha {attese}")
    if f':alt: "{alt}"' not in pagina:
        raise AssertionError(f'il testo alternativo della pagina va rifatto:\n:alt: "{alt}"')


def costruisci() -> Figura:
    stati = esegui()
    alt = testo_alternativo(stati)
    controlla_pagina(stati, alt)

    fette = len(stati) + 1                  # l'ultima tiene fermo il risultato
    corpo, anim, stile = [], [], []

    def cx(v: str) -> int:
        return X0 + NOMI.index(v) * PX

    def cy(k: int) -> int:
        return Y0 + k * PY

    # --- i nomi delle variabili, una colonna ciascuna
    corpo.append("".join(
        f'<text class="lbl" x="{cx(v)}" y="{cy(0) - HC // 2 - 14}" '
        f'text-anchor="middle">{v} =</text>' for v in NOMI))

    # --- le comparse: prima si legge (le linee), poi si scrive (le caselle)
    for k in range(1, len(stati)):
        t = 100.0 * k / fette
        anim.append(keyframes(f"legge{k}", [
            (0.0, "opacity:0;stroke-dasharray:1;stroke-dashoffset:1"),
            (t, "opacity:0;stroke-dasharray:1;stroke-dashoffset:1"),
            (t + 0.1, "opacity:1;stroke-dasharray:1;stroke-dashoffset:1"),
            (t + 6.5, "opacity:1;stroke-dasharray:1;stroke-dashoffset:0"),
            (100.0, "opacity:1;stroke-dasharray:1;stroke-dashoffset:0")]))
        anim.append(keyframes(f"scrive{k}", [
            (0.0, "opacity:0"), (t + 5.5, "opacity:0"),
            (t + 8.5, "opacity:1"), (100.0, "opacity:1")]))
        anim.append(keyframes(f"passa{k}", [
            (0.0, "opacity:0"), (t - 1.0, "opacity:0"),
            (t + 1.0, "opacity:1"), (100.0, "opacity:1")]))
        stile += [f".l{k}{{animation:legge{k} var(--d) linear infinite}}",
                  f".r{k}{{animation:scrive{k} var(--d) infinite}}",
                  f".s{k}{{animation:passa{k} var(--d) infinite}}"]

    # --- fra una riga e l'altra: lo stesso strato, e chi legge da chi
    for k in range(1, len(stati)):
        prima, su, giu = stati[k - 1], cy(k - 1) + HC // 2, cy(k) - HC // 2
        mezzo = (su + giu) // 2
        corpo.append(
            f'<g class="s{k}">'
            f'<path class="filo" d="M{XS} {cy(k - 1) + 9}V{mezzo - HS // 2}'
            f'M{XS} {mezzo + HS // 2}V{cy(k) - 17}"/>'
            f'<rect class="strato" x="{XS - LS // 2}" y="{mezzo - HS // 2}" '
            f'width="{LS}" height="{HS}" rx="5"/>'
            f'<text class="lbs chiaro" x="{XS}" y="{mezzo + 4.5}" '
            f'text-anchor="middle">strato</text>'
            f'<text class="lbs" x="{XD}" y="{mezzo + 4.5}">distanza {2 ** (k - 1)}</text>'
            f'</g>')
        for v, d in prima.items():
            da = v if d == VALORE else d
            tipo = ("fermo" if d == VALORE
                    else "valore" if prima[d] == VALORE else "rimando")
            corpo.append(f'<line class="{tipo} l{k}" pathLength="1" x1="{cx(da)}" '
                         f'y1="{su}" x2="{cx(v)}" y2="{giu}"/>')

    # --- le righe: il lato destro di ogni variabile, e quante sono risolte
    for k, s in enumerate(stati):
        nome = ("partenza", "1 iterazione")[k] if k < 2 else f"{k} iterazioni"
        corpo.append(f'<g{f" class={chr(34)}r{k}{chr(34)}" if k else ""}>'
                     f'<text class="lbs" x="{XS}" y="{cy(k) + 4.5}" '
                     f'text-anchor="middle">{nome}</text>')
        for v, d in s.items():
            pieno = d == VALORE
            corpo.append(
                f'<rect class="{"piena" if pieno else "vuota"}" '
                f'x="{cx(v) - LC // 2}" y="{cy(k) - HC // 2}" width="{LC}" '
                f'height="{HC}" rx="5"/>'
                f'<text class="lbl{" chiaro" if pieno else ""}" x="{cx(v)}" '
                f'y="{cy(k) + 5.5}" text-anchor="middle">{d}</text>')
        corpo.append(f'<text class="lbs conto" x="{XD}" y="{cy(k) + 4.5}">'
                     f'risolte: {list(s.values()).count(VALORE)}</text></g>')

    return Figura(
        larghezza=XD + 80, altezza=cy(len(stati) - 1) + HC // 2 + 16,
        alt=alt,
        corpo="".join(corpo),
        stile=f"""    .vuota  {{ fill:{CREAM}; stroke:{TEAL}; stroke-width:1.6; }}
    .piena  {{ fill:{TERRACOTTA}; stroke:{TERRACOTTA}; stroke-width:1.6; }}
    .strato {{ fill:{TEAL}; }}
    .filo   {{ stroke:{FG_MUTED}; stroke-width:1.3; fill:none; }}
    .fermo  {{ stroke:{BORDER_STRONG}; stroke-width:1.3; }}
    .rimando{{ stroke:{FG_MUTED}; stroke-width:1.3; }}
    .valore {{ stroke:{TERRACOTTA}; stroke-width:2; }}
    .conto  {{ font-weight:700; fill:{TERRACOTTA}; }}
    .chiaro {{ fill:{CREAM}; }}
{chr(10).join("    " + s for s in stile)}""",
        animazioni=anim,
        durata=9.0,
        fermi="line, g",
    )
