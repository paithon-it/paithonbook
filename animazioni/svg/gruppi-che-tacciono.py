"""I gruppi che tacciono: quali gruppi del GRPO portano gradiente mentre il
modello migliora.

Sessantaquattro problemi, otto risposte ciascuno. La difficoltà segue la
simulazione della pagina sul rinforzo con ricompense verificabili: la
probabilità di successo del problema j è p = u_j^e, con u_j preso sui quantili
di una uniforme (u_j = (j + 1/2)/64, cioè la stessa densità senza il rumore del
sorteggio) e un esponente e che scende da 3 a 0,2 man mano che il modello si
rafforza. Le accuratezze medie che ne escono sono quelle che la pagina stampa
(0,25, 0,40, 0,67, 0,83).

Le risposte usano numeri casuali comuni: la risposta i del problema j è giusta
se v_ji < p_j, con gli stessi v_ji a ogni stadio. Così una risposta, una volta
diventata giusta, resta giusta, e il disegno mostra una sola cosa che cambia,
il modello. Un gruppo è uniforme (vantaggio nullo per tutte le otto risposte)
quando le risposte giuste sono zero oppure otto; è misto, e porta gradiente,
altrimenti.

Il disegno fermo è lo stadio finale, il modello più forte. Le asserzioni
difendono quello che la didascalia promette: le risposte giuste crescono a
ogni stadio, i gruppi tutti sbagliati calano e quelli tutti giusti crescono, e
i gruppi misti salgono e poi scendono, cioè alla fine sono meno che al loro
massimo.
"""

import random
import re
from pathlib import Path

from paithon_svg import *

NOME = "gruppi-che-tacciono"
TITOLO = "i gruppi che smettono di insegnare"

N, G = 64, 8
ESPONENTI = [3.0, 1.5, 0.5, 0.2]       # da un modello debole a uno forte
SEME = 0
COLONNE = 8                             # gruppi per riga della griglia

PAGINA = (Path(__file__).resolve().parents[2]
          / "book" / "Ragionamento" / "rinforzo-verificabile.md")

# geometria della griglia
X0, Y0 = 34, 96
PASSO_X, PASSO_Y = 88, 30
DOT, R = 10, 3.6
SBIADITO = 0.3


def virgola(x: float, cifre: int = 2) -> str:
    return f"{x:.{cifre}f}".replace(".", ",")


def simula():
    """Per ogni stadio, l'elenco delle risposte giuste di ogni problema."""
    rng = random.Random(SEME)
    v = [[rng.random() for _ in range(G)] for _ in range(N)]
    u = [(j + 0.5) / N for j in range(N)]
    stadi = []
    for e in ESPONENTI:
        p = [uj ** e for uj in u]
        giuste = [[v[j][i] < p[j] for i in range(G)] for j in range(N)]
        stadi.append({"e": e, "acc": sum(p) / N, "giuste": giuste})
    return stadi


def conta(stadio):
    k = [sum(g) for g in stadio["giuste"]]
    return {
        "misti": sum(1 for x in k if 0 < x < G),
        "tutte_sbagliate": k.count(0),
        "tutte_giuste": k.count(G),
        "risposte_giuste": sum(k),
    }


def tappe(valori, fmt, tenuta=0.6):
    """Keyframes da un valore per stadio: fermo in ogni sosta, lineare fra due."""
    n = len(valori)
    out = []
    for s, val in enumerate(valori):
        t0, t1 = sosta(s, n, tenuta)
        out.append((t0, fmt(val)))
        out.append((t1 if s < n - 1 else 100.0, fmt(val)))
    return out


def costruisci() -> Figura:
    stadi = simula()
    conti = [conta(s) for s in stadi]
    n = len(stadi)

    # --- le promesse della didascalia, sul dato
    for a, b in zip(stadi, stadi[1:]):
        for ga, gb in zip(a["giuste"], b["giuste"]):
            assert all(gb[i] or not ga[i] for i in range(G)), "una giusta torna sbagliata"
    rg = [c["risposte_giuste"] for c in conti]
    ts = [c["tutte_sbagliate"] for c in conti]
    tg = [c["tutte_giuste"] for c in conti]
    mi = [c["misti"] for c in conti]
    assert rg == sorted(rg) and rg[0] < rg[-1], rg
    assert ts == sorted(ts, reverse=True) and ts[0] > ts[-1], ts
    assert tg == sorted(tg) and tg[0] < tg[-1], tg
    picco = max(mi)
    assert mi[0] < picco and mi[-1] < picco, mi
    accs = [virgola(s["acc"]) for s in stadi]
    assert accs == ["0,25", "0,40", "0,67", "0,83"], accs

    corpo, anim = [], []
    classi_viste = set()

    # --- i gruppi: un <g> per problema, ordinati dal più difficile al più facile
    for j in range(N):
        riga, col = divmod(j, COLONNE)
        gx, gy = X0 + col * PASSO_X, Y0 + riga * PASSO_Y
        k = [sum(s["giuste"][j]) for s in stadi]
        misto = [0 < x < G for x in k]
        firma = "".join("1" if m else "0" for m in misto)
        cl = f"g{firma}"
        if cl not in classi_viste:
            classi_viste.add(cl)
            anim.append(keyframes(cl, tappe(
                [1.0 if m else SBIADITO for m in misto], lambda x: f"opacity:{x}")))
            anim.append(keyframes(f"l{firma}", tappe(
                [1.0 if m else 0.0 for m in misto], lambda x: f"opacity:{x}")))
        op_g = 1 if misto[-1] else SBIADITO
        op_l = 1 if misto[-1] else 0
        elementi = []
        for i in range(G):
            cx, cy = gx + R + i * DOT, gy
            diventa = next((s for s in range(n) if stadi[s]["giuste"][j][i]), None)
            if diventa != 0:
                elementi.append(f'<circle class="sb" cx="{cx:.1f}" cy="{cy}" r="{R}"/>')
            if diventa is not None:
                if diventa == 0:
                    elementi.append(f'<circle class="gi" cx="{cx:.1f}" cy="{cy}" r="{R + 0.9}"/>')
                else:
                    elementi.append(
                        f'<circle class="gi c{diventa}" cx="{cx:.1f}" cy="{cy}" '
                        f'r="{R + 0.9}"/>')
        corpo.append(f'<g class="{cl}" opacity="{op_g}">{"".join(elementi)}</g>')
        corpo.append(
            f'<line class="tr l{firma}" x1="{gx:.1f}" y1="{gy + 9}" '
            f'x2="{gx + 2 * R + (G - 1) * DOT:.1f}" y2="{gy + 9}" opacity="{op_l}"/>')

    # le risposte che diventano giuste allo stadio s
    for s in range(1, n):
        anim.append(keyframes(f"c{s}", tappe(
            [1.0 if t >= s else 0.0 for t in range(n)], lambda x: f"opacity:{x}")))

    # --- intestazione e legenda
    y_leg = 62
    corpo += [
        f'<text class="lbl" x="{X0}" y="34">sessantaquattro problemi, otto risposte '
        f'ciascuno, dal più difficile al più facile</text>',
        f'<circle class="gi" cx="{X0 + 4}" cy="{y_leg - 4}" r="{R + 0.9}"/>',
        f'<text class="lbs" x="{X0 + 14}" y="{y_leg}">giusta</text>',
        f'<circle class="sb" cx="{X0 + 74}" cy="{y_leg - 4}" r="{R}"/>',
        f'<text class="lbs" x="{X0 + 84}" y="{y_leg}">sbagliata</text>',
        f'<line class="tr" x1="{X0 + 162}" y1="{y_leg - 4}" x2="{X0 + 186}" '
        f'y2="{y_leg - 4}"/>',
        f'<text class="lbs" x="{X0 + 194}" y="{y_leg}">gruppo misto: porta '
        f'gradiente</text>',
        f'<text class="lbs" x="{X0 + COLONNE * PASSO_X - 14}" y="{y_leg}" '
        f'text-anchor="end" opacity="{SBIADITO + 0.2}">'
        f'sbiadito: uniforme, vantaggio nullo</text>',
    ]

    # --- la riga che cambia: uno stadio per testo, sovrapposti
    y_cap = Y0 + (N // COLONNE) * PASSO_Y + 22
    for s, (st, c) in enumerate(zip(stadi, conti)):
        anim.append(keyframes(f"t{s}", tappe(
            [1.0 if t == s else 0.0 for t in range(n)], lambda x: f"opacity:{x}")))
        op = 1 if s == n - 1 else 0
        corpo.append(
            f'<text class="cap t{s}" x="{X0 + COLONNE * PASSO_X / 2 - 6:.0f}" '
            f'y="{y_cap}" text-anchor="middle" opacity="{op}">'
            f'accuratezza media {virgola(st["acc"])} · gruppi misti {c["misti"]} '
            f'su {N} · tutti giusti {c["tutte_giuste"]} · tutti sbagliati '
            f'{c["tutte_sbagliate"]}</text>')

    stile_anim = "\n".join(
        [f"    .{cl} {{ animation:{cl} var(--d) infinite; }}" for cl in sorted(classi_viste)]
        + [f"    .l{cl[1:]} {{ animation:l{cl[1:]} var(--d) infinite; }}"
           for cl in sorted(classi_viste)]
        + [f"    .c{s} {{ animation:c{s} var(--d) infinite; }}" for s in range(1, n)]
        + [f"    .t{s} {{ animation:t{s} var(--d) infinite; }}" for s in range(n)])

    alt = (
        "Sessantaquattro gruppi di otto pallini, uno per problema, ordinati dal "
        "problema più difficile al più facile. Un pallino teal pieno è una "
        "risposta giusta, un anello terracotta una sbagliata; sotto i gruppi "
        "misti corre una linea ocra, mentre i gruppi uniformi, tutti giusti o "
        "tutti sbagliati, sono sbiaditi. Il modello migliora in quattro tappe: "
        "le risposte diventano giuste dai problemi facili verso quelli difficili, "
        "e la fascia dei gruppi misti scorre con loro. Con accuratezza media "
        f"{accs[0]} i gruppi misti sono {mi[0]}, salgono a {picco} e alla fine, "
        f"con accuratezza {accs[-1]}, scendono a {mi[-1]}, mentre i gruppi tutti "
        f"giusti passano da {tg[0]} a {tg[-1]}.")

    # l'alt della pagina dev'essere questo, parola per parola
    if PAGINA.is_file():
        testo = PAGINA.read_text(encoding="utf-8")
        blocco = re.search(rf"```{{figure}} \.\./figures/{NOME}\.svg\n(.*?)\n```",
                           testo, re.S)
        if blocco:
            m = re.search(r'^:alt: "(.*)"$', blocco.group(1), re.M)
            assert m and m.group(1) == alt, (
                f"l'alt di {PAGINA.name} non e' quello calcolato:\n{alt}")

    return Figura(
        larghezza=COLONNE * PASSO_X + 2 * X0 - 12, altezza=y_cap + 22,
        alt=alt,
        corpo="".join(corpo),
        stile=f"""    .gi  {{ fill:{TEAL}; }}
    .sb  {{ fill:none; stroke:{TERRACOTTA}; stroke-width:1.6; }}
    .tr  {{ stroke:{OCRA}; stroke-width:3; stroke-linecap:round; }}
    .cap {{ font-family:{SANS}; font-size:15px; font-weight:700; fill:{INK}; }}
{stile_anim}""",
        animazioni=anim,
        durata=n * 2.4,
        fermi="g, line, circle, text",
    )
