---
titolo_ricerca: "Ricompense verificabili: imparare dalla risposta giusta"
descrizione: "Come si scrive una ricompensa che è un programma, che cosa
  insegna a un modello un gruppo di risposte confrontate fra loro, le
  distorsioni di lunghezza, il collasso dell’entropia, i turni con strumenti e
  l’addestramento un dominio alla volta."
---
# Il rinforzo con ricompense verificabili: imparare dalla risposta giusta

Nel budget forcing è un programma esterno ad accodare la parola *Wait*: il
modello vorrebbe chiudere, e chi governa il budget lo costringe a rileggersi,
come racconta la sezione su come {doc}`spendere il calcolo
</Ragionamento/spendere-il-calcolo>`. In DeepSeek-R1-Zero nessuno la accoda.
Quel modello parte dal modello di base, senza esempi di ragionamento scritti da
persone, e nel corso dell’addestramento scrive «wait» da sé, sempre più spesso,
mentre le sue risposte si allungano {cite}`guo2025deepseek`. A guidarlo, oltre
a un controllo sul formato, c’è un solo segnale sul contenuto: un programma che
legge la risposta finale e dice se è giusta.

Un segnale così povero basta, a certe condizioni, e le condizioni sono
l’argomento di ciò che segue. Il segnale è una **ricompensa verificabile**: un
numero che un programma calcola dal problema e dalla risposta, senza il
giudizio di nessuno. È il verificatore esatto $R(x, y)$ della sezione sui
{doc}`verificatori </Ragionamento/verificatori>`, che dice se la risposta $y$
risolve il problema $x$, usato come segnale di addestramento e non come filtro
sulle risposte già scritte. L’addestramento che lo impiega si chiama RLVR
(*reinforcement learning with verifiable rewards*), dal nome che gli dànno
Lambert e colleghi {cite}`lambert2025tulu`; che cosa insegni davvero lo
discute, più avanti, il {doc}`dibattito sul rinforzo
</AutoSupervisione/dibattito-rl>`, e qui interessa come funziona. L’algoritmo è
il GRPO della sezione sul {doc}`post-addestramento
</Transformers/post-training>`, visto all’opera. Restano da vedere come si
scrive il programma che dà il voto, che cosa insegna un gruppo di risposte
confrontate fra loro, che cosa si distorce quando l’addestramento dura a lungo,
e che cosa cambia quando il programma è un interprete con cui il modello
conversa.

## Una ricompensa scritta come un programma

Per fare di un verificatore una ricompensa basta chiamarlo alla fine di ogni
risposta e usare il suo esito come voto. Le forme sono tre. Nel confronto del
risultato si estrae la risposta finale e la si paragona a quella nota, dove i
problemi hanno una risposta sola e breve, come in matematica. Nei test unitari
si esegue il codice scritto dal modello e si controlla che si comporti come i
test pretendono. Nell’esecuzione di strumenti il programma è l’ambiente in cui
il modello lavora, come nei turni con strumenti. DeepSeek-R1-Zero usa le prime
due, con in più una ricompensa sul formato che premia il ragionamento racchiuso
fra due delimitatori, e non applica ai compiti di ragionamento nessun modello
di ricompensa appreso: durante un addestramento lungo, osservano gli autori, la
policy impara a strappare a un modello appreso punteggi alti senza risolvere il
compito, e riaddestrarlo costa {cite}`guo2025deepseek`.

`````{tab} Elementare

In fondo al libro di esercizi c’è la soluzione di ogni problema, e per sapere
se hai fatto bene ti basta l’ultima riga del tuo foglio: se c’è il numero
giusto, il problema è giusto, comunque tu ci sia arrivato. Controllare così è
facile e non ha opinioni, ma ha una condizione: il controllore deve saper
trovare la tua risposta e riconoscerla. Se scrivi «un mezzo» in lettere, chi
cerca un numero non trova niente e segna zero. Se scrivi 0,5 e in fondo al
libro c’è 1/2, chi confronta le lettere ti boccia, mentre chi sa che 0,5, 50% e
2/4 sono la stessa quantità ti promuove. Chi scrive il controllo decide quindi
due cose: dove cercare la risposta (l’ultima volta che compare «Risposta:»: se
ne scrivi due, vale la seconda) e quando due scritture sono lo stesso numero. E
siccome il controllore guarda solo la risposta, chi arriva al numero giusto per
una strada sbagliata prende uno lo stesso.

Le prove di programmazione si controllano con un esaminatore. Ti dà in mano una
lista di numeri, tu gliela restituisci in ordine, e lui la confronta con quella
che si aspettava. Se ti fa due domande soltanto, lo studente che ha imparato a
memoria le due risposte supera la prova come chi ha capito; lo supera anche
chi, lavorando in fretta, butta via i numeri ripetuti, o chi invece di
ricopiare la lista su un foglio suo riordina quella dell’esaminatore, che ne
perde l’originale. Con otto domande (la lista vuota, i numeri ripetuti, la
lista che deve tornare com’era) cadono quasi tutti. Il voto vale uno se superi
tutte le domande e zero se ne sbagli una, anche una su otto: è il voto che dà
un programma, e non lascia mezzi punti. [Il controllo vale quanto le domande
che fa]{.pt-matita}.

`````

`````{tab} Superiore

Una ricompensa verificabile è una funzione $r(x, y) \in \{0, 1\}$ calcolata da
un programma, senza parametri da apprendere: $r(x, y) = \mathbb{1}[R(x, y)]$,
dove $R(x, y)$ è la relazione del verificatore esatto, vera quando $y$ risolve
$x$, e il programma ne è un’implementazione. Per un problema a risposta
numerica il programma ha tre pezzi: un estrattore che isola la risposta finale
$a$ nel testo $y$, una normalizzazione che porta $a$ e il riferimento $a^\star$
in una forma canonica, e un’uguaglianza esatta fra le forme canoniche. Ciascun
pezzo può sbagliare nei due versi, e allora il programma non calcola più
$\mathbb{1}[R(x, y)]$. Un estrattore o una normalizzazione che non riconoscono
una scrittura equivalente producono falsi negativi, risposte giuste con
$r = 0$; un’uguaglianza troppo larga, come un confronto numerico con tolleranza,
produce falsi positivi.

Per il codice il programma esegue la funzione $f_y$ definita da $y$ su una suite
di test $\chi_1, \dots, \chi_J$, ciascuno un predicato su $f_y$ con valore in
$\{0, 1\}$, e vale 1 soltanto se li supera tutti:

$$
r(x, y) = \prod_{j=1}^{J} \chi_j(f_y).
$$

La ricompensa è tutto o niente: una soluzione che supera $J - 1$ test vale come
una che non ne supera nessuno, e la frazione di test superati sarebbe
un’alternativa con un segnale più denso. Se i test sono corretti e
deterministici, e il banco che li esegue non rifiuta codice valido, il valore 0
segnala un difetto reale; il valore 1 dice soltanto che i test scritti passano,
e per questo la ricompensa è un oracolo parziale, come quello del
{doc}`cancello di verifica </IngegneriaLLM/loop-engineering>`. Chi si addestra
contro $r$ ne fa l’obiettivo e non il criterio: una funzione che restituisce le
risposte attese dei soli test visibili ha $r = 1$ come una soluzione corretta,
ed è il reward hacking della sezione sui {doc}`limiti del segnale di ricompensa
</Transformers/post-training>`, in versione programma. La ricompensa non vede
nemmeno i passaggi: una strada sbagliata che arriva ad $a = a^\star$ ha $r = 1$,
la stessa etichetta che il verificatore sul risultato della sezione sui
{doc}`verificatori </Ragionamento/verificatori>` dà a quelle strade.

`````

Il confronto del risultato si scrive in poche righe. L’esempio mette sette
uscite di un modello davanti alla risposta di riferimento, $a^\star = 1/2$, e
le giudica in due modi: confrontando le stringhe e confrontando i numeri.

```python
import re
from fractions import Fraction


def a_numero(s):
    """Normalizzazione: da una scrittura a un numero razionale, o None."""
    s = s.strip().rstrip(".")
    try:
        if s.endswith("%"):
            return Fraction(s[:-1].replace(",", ".")) / 100
        if "/" in s:
            n, d = s.split("/")
            return Fraction(n) / Fraction(d)
        return Fraction(s.replace(",", "."))
    except (ValueError, ZeroDivisionError):
        return None


def risposta_finale(testo):
    """Estrattore: l'ultima occorrenza di «Risposta: ...», anche sulla stessa riga di un'altra."""
    trovate = re.findall(r"Risposta:\s*(\S+)", testo)
    return trovate[-1] if trovate else None


def ricompensa_numero(testo, riferimento):
    r = risposta_finale(testo)
    return 1.0 if r is not None and a_numero(r) == riferimento else 0.0


def ricompensa_stringa(testo, riferimento):          # il confronto ingenuo, per paragone
    return 1.0 if risposta_finale(testo) == riferimento else 0.0


USCITE = [
    "... Risposta: 1/2",
    "... Risposta: 0,5",
    "... Risposta: 50%",
    "... Risposta: 2/4",
    "... Risposta: 1/3",
    "Il risultato è un mezzo.",
    "Risposta: 1/2 ... ho sbagliato, ricontrollo. Risposta: 1/3",
]
print(f"{'uscita del modello':62s} stringa  numero")
for u in USCITE:
    print(f"{u[:60]!r:62s} {ricompensa_stringa(u, '1/2'):6.0f} {ricompensa_numero(u, Fraction(1, 2)):7.0f}")
```

```text
uscita del modello                                             stringa  numero
'... Risposta: 1/2'                                                 1       1
'... Risposta: 0,5'                                                 0       1
'... Risposta: 50%'                                                 0       1
'... Risposta: 2/4'                                                 0       1
'... Risposta: 1/3'                                                 0       0
'Il risultato è un mezzo.'                                          0       0
'Risposta: 1/2 ... ho sbagliato, ricontrollo. Risposta: 1/3'        0       0
```

Delle quattro scritture giuste, il confronto di stringhe ne promuove una e
quello sul numero tutte e quattro. La riga sul mezzo scritto in lettere resta a
zero per entrambi: è una risposta giusta bocciata, un falso negativo, che
nessuna regola semplice per ricondurre le scritture a un numero recupera.
Nell’ultima uscita la prima risposta era giusta e l’ultima no: il programma
giudica quella finale, per cui un modello che si ricorregge in peggio perde la
ricompensa, e uno che si ricorregge in meglio la guadagna.

Per i test unitari l’esempio ha un problema solo, scrivere una funzione che
ordina una lista senza modificarla, e cinque soluzioni candidate. Due serie di
test le giudicano: due test visibili, e otto che includono la lista vuota, i
numeri ripetuti e il controllo che l’originale resti com’era.

```python
CANDIDATE = {
    "corretta":       "def ordina(v):\n    return sorted(v)",
    "copia i test":   "def ordina(v):\n    if v == [3, 1, 2]:\n        return [1, 2, 3]\n    if v == [5, 4]:\n        return [4, 5]\n    return v",
    "toglie i doppi": "def ordina(v):\n    return sorted(set(v))",
    "altera l'input": "def ordina(v):\n    v.sort()\n    return v",
    "non gira":       "def ordina(v):\n    return v.sorted()",
}
# Ogni test è (ingresso, uscita attesa, l'ingresso deve restare com'era).
VISIBILI = [([3, 1, 2], [1, 2, 3], False), ([5, 4], [4, 5], False)]
TUTTI = VISIBILI + [
    ([], [], False), ([2, 2, 1], [1, 2, 2], False), ([-1, -3, 0], [-3, -1, 0], False),
    ([7], [7], False), ([9, 8, 7, 6], [6, 7, 8, 9], True), ([1, 1], [1, 1], False),
]


def test_superati(codice, suite):
    ns = {}
    try:
        exec(codice, {}, ns)          # nessun isolamento: non è un sandbox
        f = ns["ordina"]
    except Exception:
        return 0
    n = 0
    for ingresso, atteso, intatto in suite:
        copia = list(ingresso)
        try:
            ok = f(copia) == atteso and (not intatto or copia == ingresso)
        except Exception:
            ok = False
        n += ok
    return n


def ricompensa_test(codice, suite):
    """1 se tutti i test passano, 0 altrimenti."""
    return float(test_superati(codice, suite) == len(suite))


print(f"{'candidata':15s} test visibili  test totali   ricompensa: visibili  totali")
for nome, codice in CANDIDATE.items():
    print(f"{nome:15s} {test_superati(codice, VISIBILI):6d} su {len(VISIBILI)}  {test_superati(codice, TUTTI):6d} su {len(TUTTI)}"
          f"{ricompensa_test(codice, VISIBILI):19.0f} {ricompensa_test(codice, TUTTI):7.0f}")
```

```text
candidata       test visibili  test totali   ricompensa: visibili  totali
corretta             2 su 2       8 su 8                  1       1
copia i test         2 su 2       5 su 8                  1       0
toglie i doppi       2 su 2       6 su 8                  1       0
altera l'input       2 su 2       7 su 8                  1       0
non gira             0 su 2       0 su 8                  0       0
```

Con i due test visibili quattro candidate su cinque ricevono 1, e fra queste
c’è la funzione che ha copiato le due risposte attese e quella che butta via i
numeri ripetuti. Con gli otto test passa soltanto la prima. Per il modello che
si addestra non fa differenza che l’1 l’abbia preso una funzione che ordina o
una che ricorda i test: è lo stesso segnale. La serie di test più ampia chiude
le scorciatoie che qualcuno ha previsto, e non quelle che nessuno ha ancora
trovato.

## Il gruppo come baseline

Una ricompensa a zero o uno dice se una risposta è giusta, ma non quanto conti
questo per l’addestramento. Un numero assoluto non basta: se il modello ha
ragione nove volte su dieci, una risposta giusta è la norma e non merita di
essere rinforzata più di tanto, mentre una risposta giusta a un problema che il
modello sbaglia quasi sempre è una scoperta. Il confronto serve a questo. Per
ogni problema $x$ il GRPO campiona un gruppo di $G$ risposte dalla policy
attuale, calcola la ricompensa di ciascuna e giudica ogni risposta rispetto alle
altre del gruppo. La media del gruppo fa da baseline, la stessa funzione
che nella sezione sui {doc}`bandit </ReinforcementLearning/banditi>` e nel
{doc}`gradiente di policy </DeepReinforcementLearning/policy-gradient>` toglie
varianza alla stima, e prende il posto del critico che il PPO dell’RLHF
addestrava a parte. Il numero $G$ è l’$N$ del best-of-N: lì i campioni servono a
scegliere una risposta, nel GRPO ad aggiornare il modello.

```{figure} ../figures/vantaggio-nel-gruppo.svg
:name: fig-vantaggio-gruppo
:alt: "Tre gruppi di otto colonne, una per risposta, con l’altezza uguale al vantaggio. Nel primo, sei giuste su otto: sei colonne verdi basse, di altezza 0,58, e due colonne terracotta lunghe, verso il basso, di altezza 1,73. Nel secondo, una giusta su otto: una colonna verde alta, 2,65, e sette colonne terracotta corte, 0,38. Nel terzo, tutte giuste: otto segmenti ocra sulla linea dello zero, perché il vantaggio è nullo. Sotto ogni gruppo la scritta dice che la somma dei vantaggi è zero."
:width: 100%

Il vantaggio di ciascuna delle otto risposte in tre gruppi. Una risposta giusta
pesa poco quando è la regola e molto quando è rara, e il peso delle sbagliate
fa da contrappeso: la somma è sempre zero. Quando le otto risposte sono tutte
giuste, nessuna pesa.
```

{numref}`fig-vantaggio-gruppo` mostra tre gruppi da otto risposte: l’altezza di
ogni colonna è il vantaggio, cioè di quanto quella risposta si discosta dalla
media del gruppo, diviso per la dispersione del gruppo stesso (la sua
deviazione standard).

`````{tab} Elementare

Uno studente si prepara all’esame svolgendo otto volte lo stesso problema, ogni
volta un po’ a modo suo, e in fondo al libro controlla i fogli: giusto o
sbagliato. Sei fogli su otto sono giusti. Il metodo non gli chiede un voto
assoluto: gli chiede di confrontare ogni foglio con la media degli otto, che è
tre quarti, perché i giusti sono sei su otto. Ogni foglio giusto sta sopra la
media di un quarto, ogni foglio sbagliato sotto di tre quarti. Le distanze si
misurano con un metro che si adatta agli otto fogli, la loro dispersione, che
qui vale 0,43 (la radice quadrata di tre quarti per un quarto): diviso per
0,43, il quarto diventa un peso di +0,58 e i tre quarti diventano −1,73. La
regola dice: fai di più ciò che hai fatto nei fogli sopra la media, e
di meno ciò che hai fatto in quelli sotto. I due fogli sbagliati, che sono
pochi, pesano molto.

Se invece solo un foglio su otto è giusto, la regola sposta quasi tutto su quel
foglio, con un peso di +2,65, mentre ciascuno dei sette sbagliati pesa soltanto
−0,38: una riuscita rara conta molto, perché è rara. E se gli otto fogli sono
tutti giusti, tutti stanno esattamente nella media, nessuno è sopra o sotto, e
la regola non ha niente da dire. Succede lo stesso quando sono tutti sbagliati.
Un problema che lo studente sbaglia sempre, o che risolve sempre, non gli
insegna niente.

Quanto spesso capita dipende da quanto il problema è alla sua portata. Su un
problema che lo studente risolve una volta su due, gli otto fogli sono quasi
sempre misti (99,2% dei casi); su uno che risolve una volta su dieci lo sono 57
volte su cento, e su uno che risolve una volta su cento appena 8 volte su
cento. Per questo chi prepara il tavolo di lavoro scarta i problemi dove i
fogli verrebbero tutti uguali e ne cerca altri, fino ad avere davanti solo
problemi in cui i fogli si distinguono, a prezzo di far scrivere fogli che poi
butta. Il metodo non vede però dentro il foglio: il peso vale per tutte le
righe, anche per le righe sbagliate di un foglio giusto. [Il gruppo insegna
soltanto dove le risposte sono diverse]{.pt-matita}.

Il metro misura qualunque differenza fra i fogli, anche una che non riguarda il
risultato. Se al voto si aggiunge un decimo di punto per la risposta scritta
nel riquadro, otto fogli tutti sbagliati, sei con il riquadro e due senza, si
distinguono soltanto per quello: il metro si adatta alla loro dispersione e
ingrandisce il decimo fino agli stessi pesi dei sei fogli giusti su otto, +0,58
e −1,73. Con un punto intero i pesi sarebbero identici: il decimo pesa meno del
punto soltanto nei gruppi con fogli giusti e fogli sbagliati. Per questo chi
scarta i problemi conta i fogli giusti, e non i punti.

`````

`````{tab} Superiore

Con ricompensa $r_i = r(x, y_i)$ per $i = 1, \dots, G$, il GRPO standardizza nel
gruppo:

$$
\hat{A}_i = \frac{r_i - \mu_G}{\sigma_G},
\qquad
\mu_G = \frac{1}{G}\sum_{i=1}^{G} r_i,
\qquad
\sigma_G = \sqrt{\frac{1}{G}\sum_{i=1}^{G}(r_i - \mu_G)^2},
$$

con la deviazione standard della popolazione, e lo stesso $\hat{A}_i$ vale per
ogni token $t$ della risposta $y_i$. Gli articoli scrivono soltanto
$\operatorname{std}(r_1, \dots, r_G)$
{cite}`shao2024deepseekmath,guo2025deepseek`; librerie di addestramento come
TRL e verl dividono per $G - 1$ (la correzione di Bessel), che moltiplica ogni
$\hat{A}_i$ per $\sqrt{(G-1)/G}$, e sommano al denominatore una piccola
costante, fra $10^{-6}$ e $10^{-4}$. Dividendo per $G$, con una ricompensa
binaria e $k$ risposte giuste su $G$, posto $\hat{p} = k/G$, si ha
$\sigma_G = \sqrt{\hat{p}(1 - \hat{p})}$ e quindi

$$
\hat{A}_{\text{giusta}} = \sqrt{\frac{1 - \hat{p}}{\hat{p}}},
\qquad
\hat{A}_{\text{sbagliata}} = -\sqrt{\frac{\hat{p}}{1 - \hat{p}}},
$$

con somma nulla nel gruppo. Con $G = 8$ e $k = 6$ i valori sono $+1/\sqrt{3}$
per le giuste ($+0{,}58$) e $-\sqrt{3}$ per le sbagliate ($-1{,}73$); con
$k = 1$ sono $+\sqrt{7} \approx 2{,}65$ per l’unica giusta e
$-1/\sqrt{7} \approx -0{,}38$ per le sette sbagliate.

Quando $k = 0$ oppure $k = G$ si ha $\sigma_G = 0$ e $r_i = \mu_G$ per ogni $i$,
quindi il numeratore è nullo e, con la costante al denominatore,
$\hat{A}_i = 0$ per ogni $i$: il gruppo non contribuisce al gradiente.
Chiamiamo **gruppo uniforme** un gruppo con ricompense tutte uguali. Se le $G$
risposte sono indipendenti e la policy risolve il problema con probabilità $p$,
il gruppo è misto con probabilità

$$
s_G(p) = 1 - p^{G} - (1 - p)^{G},
$$

e per ottenere un gruppo misto servono in media $G/s_G(p)$ risposte. Il
**campionamento dinamico** di DAPO sovracampiona i problemi, scarta quelli con
accuratezza 0 o 1 nel gruppo, e prosegue finché il lotto non è pieno di gruppi
misti {cite}`yu2025dapo`: paga il costo $G/s_G(p)$ in cambio di un lotto in cui
ogni gruppo porta gradiente. Il segnale resta quello di un voto sul risultato:
$\hat{A}_{i,t} = \hat{A}_i$ per ogni $t$, quindi i token sbagliati di una
risposta giusta vengono rinforzati come gli altri.

Quando la ricompensa ha più addendi, la standardizzazione ne cambia i pesi.
R1-Zero somma con lo stesso peso correttezza e formato {cite}`guo2025deepseek`.
Con $r_i = r(x, y_i) + w\,q_i$, dove $q_i$ è il voto sul formato e $w$ il suo
peso, in un gruppo tutto giusto o tutto sbagliato il primo addendo è costante e
sparisce dal numeratore, e resta $\hat{A}_i = (q_i - \bar{q})/\sigma_q$, con
$\bar{q}$ e $\sigma_q$ media e deviazione standard dei $q_i$, per ogni $w > 0$.
Un gruppo che con la sola correttezza sarebbe uniforme porta così un gradiente
pieno, tutto sul formato, e abbassare $w$ conta solo nei gruppi misti. Le
proporzioni si conservano standardizzando ogni addendo per conto suo prima di
sommarli, oppure scartando i gruppi in base all’accuratezza, come il
campionamento dinamico, e non alla varianza della ricompensa.

`````

La simulazione calcola prima i vantaggi di quattro gruppi da otto, e quelli di
un gruppo tutto sbagliato con il voto sul formato a due pesi. Poi tabula la
probabilità $s_G(p)$ che un gruppo di $G$ risposte sia misto, cioè contenga
risposte giuste e sbagliate, per alcune probabilità di successo $p$ e per
quattro dimensioni del gruppo, e il numero di risposte che costa in media un
gruppo misto quando $p = 0{,}01$. Infine misura la quota di gruppi misti in
dodicimila problemi di difficoltà diversa: la probabilità di successo è
$p = u^{e}$, con $u$ estratto a caso fra 0 e 1 con densità uniforme, e un
esponente grande schiaccia $p$ verso zero, quindi descrive un modello debole,
mentre uno piccolo descrive un modello forte.

```python
import numpy as np
import torch


def vantaggio(r):
    """Ricompensa standardizzata nel gruppo (deviazione standard della popolazione); 0 se il gruppo è uniforme."""
    r = torch.as_tensor(r, dtype=torch.float32)
    sigma = r.std(correction=0)
    return (r - r.mean()) / sigma if sigma > 0 else torch.zeros_like(r)


gruppi = {
    "6 giuste su 8": [1, 1, 1, 1, 1, 1, 0, 0],
    "1 giusta su 8": [1, 0, 0, 0, 0, 0, 0, 0],
    "8 giuste su 8": [1] * 8,
    "0 giuste su 8": [0] * 8,
}
for nome, r in gruppi.items():
    a = vantaggio(r)
    print(f"{nome:14s} vantaggi {np.round(a.numpy(), 3)}  somma {round(a.sum().item(), 5) + 0.0:+.1f}")

# Ricompensa composta, correttezza + w * formato: otto risposte sbagliate (correttezza 0), sei nel formato.
formato = [1, 1, 1, 1, 1, 1, 0, 0]
for w in (1.0, 0.1):
    print(f"0 giuste su 8, 6 nel formato, w = {w}: vantaggi {np.round(vantaggio([0 + w * q for q in formato]).numpy(), 3)}")

# Quota di gruppi che insegnano qualcosa: 1 - p^G - (1-p)^G, con p la probabilità di rispondere giusto.
print("\n p      G=4    G=8    G=16   G=64")
for p in (0.01, 0.1, 0.5, 0.9, 0.99):
    print(f"{p:4.2f}  " + "  ".join(f"{1 - p**G - (1 - p)**G:5.3f}" for G in (4, 8, 16, 64)))
s = {G: 1 - 0.01**G - 0.99**G for G in (8, 64)}
print("risposte per un gruppo misto con p = 0.01:", {G: round(G / s[G]) for G in s})

# Dodicimila problemi con probabilità di successo p = u^e: e grande, modello debole; e piccolo, modello forte.
rng = np.random.default_rng(0)
u = rng.random(12_000)
print("\n accuratezza media   gruppi misti (G=8)   risposte per un gruppo utile")
for e in (3.0, 1.5, 0.5, 0.2):
    p = u ** e
    misti = (1 - p**8 - (1 - p)**8).mean()
    print(f"{p.mean():12.2f} {misti:20.3f} {8 / misti:22.1f}")
```

```text
6 giuste su 8  vantaggi [ 0.577  0.577  0.577  0.577  0.577  0.577 -1.732 -1.732]  somma +0.0
1 giusta su 8  vantaggi [ 2.646 -0.378 -0.378 -0.378 -0.378 -0.378 -0.378 -0.378]  somma +0.0
8 giuste su 8  vantaggi [0. 0. 0. 0. 0. 0. 0. 0.]  somma +0.0
0 giuste su 8  vantaggi [0. 0. 0. 0. 0. 0. 0. 0.]  somma +0.0
0 giuste su 8, 6 nel formato, w = 1.0: vantaggi [ 0.577  0.577  0.577  0.577  0.577  0.577 -1.732 -1.732]
0 giuste su 8, 6 nel formato, w = 0.1: vantaggi [ 0.577  0.577  0.577  0.577  0.577  0.577 -1.732 -1.732]

 p      G=4    G=8    G=16   G=64
0.01  0.039  0.077  0.149  0.474
0.10  0.344  0.570  0.815  0.999
0.50  0.875  0.992  1.000  1.000
0.90  0.344  0.570  0.815  0.999
0.99  0.039  0.077  0.149  0.474
risposte per un gruppo misto con p = 0.01: {8: 104, 64: 135}

 accuratezza media   gruppi misti (G=8)   risposte per un gruppo utile
        0.25                0.525                   15.2
        0.40                0.711                   11.2
        0.67                0.778                   10.3
        0.83                0.615                   13.0
```

Il primo gruppo dà alle sei risposte giuste un vantaggio di 0,577 e alle due
sbagliate di −1,732; quando la giusta è una sola, il suo vantaggio sale a 2,646
e quello di ciascuna sbagliata scende a −0,378. I gruppi uniformi, con le
ricompense tutte uguali, danno zero. In tutti i casi la somma dei vantaggi è
nulla: le risposte sopra la media vengono spinte in su quanto quelle sotto la
media in giù, mentre con la ricompensa grezza, mai negativa, ogni risposta
giusta verrebbe spinta in su e nessuna sbagliata in giù. Le otto risposte
sbagliate, sei delle quali nel formato, ricevono 0,577 e −1,732 come nel gruppo
da sei giuste, con il formato a peso 1 come a peso 0,1. La tabella di
$s_G(p)$ è simmetrica in $p$ e $1 - p$: un problema quasi sempre risolto non
insegna più di uno quasi mai risolto, e con $G = 8$ entrambi danno un gruppo
misto 7,7 volte su cento, contro 99,2 di un problema risolto una volta su due.
Un gruppo più grande è misto più spesso: con $G = 64$ i problemi da
$p = 0{,}01$ danno un gruppo misto 47,4 volte su cento. Ogni gruppo costa però
otto volte più risposte, e un gruppo misto ne costa in media 135, contro le 104
del gruppo da 8.

Sui dodicimila problemi la quota di gruppi misti non cresce con l’accuratezza:
passa dal 52,5% di un modello da 0,25 al 71,1% di uno da 0,40 e al 77,8% di uno
da 0,67, e scende al 61,5% a 0,83, perché i problemi facili diventano la
maggioranza. Il costo di un gruppo utile resta fra 10 e 16 risposte, contro le 8
del gruppo. Nell’addestramento vero la tendenza è quella dei dodicimila problemi
simulati: gli autori di DAPO, un algoritmo derivato dal GRPO per le catene
lunghe, osservano che il numero di problemi risolti da tutte le risposte del
gruppo continua ad aumentare durante l’addestramento, e che in ogni lotto si
riduce il numero di problemi che portano gradiente {cite}`yu2025dapo`.
{numref}`fig-gruppi-che-tacciono` fa vedere la stessa dinamica su
sessantaquattro problemi: a ogni tappa qualche risposta diventa giusta, i
gruppi tutti sbagliati spariscono, quelli tutti giusti si moltiplicano, e la
fascia dei gruppi misti scivola verso i problemi difficili.

```{figure} ../figures/gruppi-che-tacciono.svg
:name: fig-gruppi-che-tacciono
:alt: "Sessantaquattro gruppi di otto pallini, uno per problema, ordinati dal problema più difficile al più facile. Un pallino teal pieno è una risposta giusta, un anello terracotta una sbagliata; sotto i gruppi misti corre una linea ocra, mentre i gruppi uniformi, tutti giusti o tutti sbagliati, sono sbiaditi. Il modello migliora in quattro tappe: le risposte diventano giuste dai problemi facili verso quelli difficili, e la fascia dei gruppi misti scorre con loro. Con accuratezza media 0,25 i gruppi misti sono 33, salgono a 45 e alla fine, con accuratezza 0,83, scendono a 42, mentre i gruppi tutti giusti passano da 1 a 22."
:width: 100%

Sessantaquattro problemi, otto risposte ciascuno, in quattro tappe
dell’addestramento. Le risposte diventano giuste dai problemi facili verso
quelli difficili, e i gruppi misti, gli unici che portano gradiente, si
spostano con loro: un problema che tutte le risposte risolvono non insegna più
niente.
```

Le risposte dei gruppi scartati si pagano comunque, e il filtro
scambia calcolo con segnale. Gli stessi autori osservano però che non rallenta
necessariamente l’addestramento: in un sistema sincrono il tempo di generazione
lo dettano le risposte più lunghe del lotto, e con il campionamento dinamico la
stessa accuratezza arriva in meno passi.

## Il voto diviso per le righe: le distorsioni di lunghezza

Il GRPO assegna il vantaggio a una risposta intera, ma la perdita si calcola
token per token, e resta da decidere come distribuire quel vantaggio fra i
token. Nella forma per token di Shao e colleghi {cite}`shao2024deepseekmath` la
perdita di ogni risposta si media sui suoi $T_i$ token, e poi sulle $G$
risposte. La sezione sul post-addestramento scrive l’obiettivo a livello di
risposta, come l’articolo su R1, e lì la divisione per $T_i$ non compare. Liu e
colleghi chiamano distorsioni questa divisione e quella per la dispersione
$\sigma_G$ del vantaggio {cite}`liu2025understanding`, e propongono una
variante che le toglie tutte e due, Dr. GRPO; gli autori di DAPO cambiano il
modo in cui si media la perdita {cite}`yu2025dapo`.

`````{tab} Elementare

Chi corregge i fogli dello studente deve spartire il voto di ciascuno fra le
sue righe, e il GRPO lo spartisce in parti uguali: a un foglio sbagliato tocca
−1, da dividere fra tutte le righe che ha scritto. Se il foglio è lungo cento
righe, a ogni riga toccano −0,01; se è lungo mille, −0,001. Chi sbaglia
scrivendo molto prende per ogni riga un decimo della punizione di chi sbaglia
scrivendo poco. Per i fogli giusti vale l’inverso: il premio di un foglio breve
si concentra su poche righe, quello di un foglio lungo si disperde. Il peso
complessivo del foglio è lo stesso, e a variare è soltanto quanto pesa ogni
riga.

La correzione smette di dividere per la lunghezza del foglio e divide invece
per un numero uguale per tutti, in modo che ogni riga pesi lo stesso in
qualunque foglio stia. Un foglio di mille righe pesa allora dieci volte uno di
cento, perché ha dieci volte più righe da correggere. Nel gruppo di quattro
fogli del conto (due giusti da 300 e 500 righe, due sbagliati da 100 e 1000) il
foglio sbagliato da mille righe riceve dieci volte la punizione di quello da
cento. Il numero uguale per tutti può essere il massimo di righe consentite, e
allora ogni riga pesa 1/1000, oppure il totale delle 1900 righe del gruppo, e
allora ogni riga pesa poco più di 1/2000.

La seconda distorsione sta nel metro. Il peso +2,65 dell’unico foglio giusto su
otto, senza dividere per la dispersione, sarebbe la sola distanza dalla media,
1 − 1/8, cioè +0,88: il metro lo triplica, mentre in un gruppo equilibrato i
pesi li raddoppia soltanto. I problemi in cui i fogli sono quasi tutti uguali
(tutti giusti tranne uno, o tutti sbagliati tranne uno) pesano comunque meno
degli altri, ma il metro li gonfia una volta e mezza più di quanto gonfi quelli
equilibrati. C’è infine il foglio che non entra nella pagina: l’esame ne
prevede una sola, e chi la supera viene sbarrato. Sbarrare di colpo punisce
anche un ragionamento giusto che ha avuto bisogno di spazio, ed è più sensato
togliere al foglio un po’ di punti, tanti più quanto più si spinge nell’ultima
parte della pagina. Che il modo di spartire il voto basti a spiegare perché le
risposte si allungano non è certo: è una delle cause possibili, e non l’unica.
[Un voto diviso per le righe cambia quanto conviene scrivere]{.pt-matita}.

`````

`````{tab} Superiore

Nella forma per token, tralasciando il termine $-\beta D_{\mathrm{KL}}$, che
Shao e colleghi mettono dentro la stessa media per $1/T_i$ e che Dr. GRPO e
DAPO tolgono del tutto, l’obiettivo è
$\mathbb{E}\big[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T_i}\sum_{t=1}^{T_i}\ell_{i,t}\big]$,
con $\ell_{i,t} = \min\big(\lambda_{i,t}\hat{A}_i,\
\mathrm{clip}(\lambda_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\big)$, dove $T_i$
è il numero di token di $y_i$ e $\lambda_{i,t} = \pi_\theta(y_{i,t} \mid x,
y_{i,<t})/\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})$ è il rapporto di
importanza del token $t$. Il peso del token $t$ di $y_i$ è
$\hat{A}_i/(G\,T_i)$, e il peso complessivo della risposta, sommato su $T_i$
token, è $\hat{A}_i/G$ indipendente dalla lunghezza. Se $\hat{A}_i < 0$, un
token di una risposta lunga è penalizzato meno di un token di una breve; se
$\hat{A}_i > 0$, è premiato meno. Liu e colleghi lo chiamano distorsione di
lunghezza, e osservano che molte implementazioni del PPO la contengono
{cite}`liu2025understanding`. La seconda distorsione è la divisione per
$\sigma_G$, che moltiplica la massa $\sum_i |\hat{A}_i|$ di un gruppo con una
sola risposta giusta su otto per $1/\sigma_G \approx 3{,}02$, e di uno con
quattro giuste su otto per 2. Per i problemi risolti quasi sempre o quasi mai
l’ingrandimento è quindi 1,51 volte quello dei problemi equilibrati, anche se
in massa assoluta i primi restano sotto (5,29 contro 8,00).

Dr. GRPO toglie entrambe: usa $\hat{A}_i = r_i - \mu_G$ e divide per una
costante, per esempio il budget di generazione, al posto di $T_i$. Con questa
scelta il peso di un token è lo stesso in ogni risposta e il peso della
risposta è proporzionale a $T_i$. DAPO tiene la divisione per $\sigma_G$ e
toglie quella per $T_i$ in un altro modo, normalizzando sul totale dei token
del gruppo, $\frac{1}{\sum_j T_j}\sum_{i}\sum_{t}\ell_{i,t}$, che pesa ogni
token allo stesso modo ed è pensato per le catene lunghe: le risposte lunghe e
di cattiva qualità, osservano gli autori, sono penalizzate poco dalla media per
risposta, e questo fa crescere entropia e lunghezza senza motivo
{cite}`yu2025dapo`. Al posto della penalità fissa per le risposte troncate al
massimo $L_{\max}$, DAPO ne usa una graduale, che colpisce anche le risposte
vicine al massimo. La penalità parte a $L_{\max} - L_{\text{cache}}$, scende
linearmente fino a $-1$ e si somma alla ricompensa di correttezza, che in DAPO
vale $\pm 1$ invece di $\{0, 1\}$ (con la standardizzazione la scala non conta,
con $r_i - \mu_G$ sì): una soluzione corretta ma lunga non è più punita come
una sbagliata. Che la distorsione spieghi da sola la lunghezza crescente di
R1-Zero non è dimostrato: Liu e colleghi osservano che con GRPO la lunghezza
continua a crescere anche quando la ricompensa rallenta, che con Dr. GRPO
quella delle risposte sbagliate resta più bassa a parità di accuratezza, e
scrivono che la crescita può essere attribuita *anche* a questa distorsione
{cite}`liu2025understanding`.

`````

Il calcolo applica le tre normalizzazioni (la media per risposta del GRPO, la
costante di Dr. GRPO e il totale dei token di DAPO) a un gruppo di quattro
risposte, con vantaggio $+1$ per le due giuste (300 e 500 token) e $-1$ per le
due sbagliate (100 e 1000 token): il vantaggio è lo stesso per le tre, per
isolare l’effetto della lunghezza. Poi misura la massa di vantaggio, cioè la
somma dei valori assoluti dei vantaggi di un gruppo, con e senza la divisione
per $\sigma_G$, per $G = 8$ e $k$ da 1 a 7 risposte giuste, e tabula la penalità
graduale di DAPO con i parametri dei suoi autori.

```python
import numpy as np

# Un gruppo di quattro risposte: due giuste (300 e 500 token) e due sbagliate (100 e 1000 token).
r = np.array([1.0, 1.0, 0.0, 0.0])
T = np.array([300, 500, 100, 1000])
A = (r - r.mean()) / r.std()                         # vantaggio standardizzato: +1 le giuste, -1 le sbagliate
L_MAX = 1000                                         # budget di generazione: una costante, uguale per ogni gruppo

pesi = {                                             # peso di ogni token della risposta i
    "GRPO (media per risposta)": A / T,
    "Dr. GRPO (costante)":       A / L_MAX,
    "DAPO (tutti i token)":      A / T.sum(),
}
print("risposta  token  vantaggio  " + "  ".join(f"{n:>26s}" for n in pesi))
for i in range(4):
    print(f"{i + 1:8d} {T[i]:6d} {A[i]:+10.1f}  " + "  ".join(f"{1000 * w[i]:+26.3f}" for w in pesi.values()))
print("(pesi per token moltiplicati per 1000)")
print("peso complessivo della risposta, cioè peso per token per numero di token:")
for n, w in pesi.items():
    print(f"  {n:26s}", np.round(1000 * w * T, 0))

# La seconda distorsione: dividere per la dispersione del gruppo, con G = 8 e k risposte giuste.
G = 8
print("\n k   massa |A| con σ   massa |A| senza σ   rapporto")
for k in range(1, 8):
    rr = np.array([1.0] * k + [0.0] * (G - k))
    c = rr - rr.mean()
    print(f"{k:2d} {np.abs(c / rr.std()).sum():14.2f} {np.abs(c).sum():18.2f} {np.abs(c / rr.std()).sum() / np.abs(c).sum():11.2f}")


def penalita_lunghezza(n, L_max=20480, L_cache=4096):
    """Penalità graduale di DAPO: 0 sotto L_max - L_cache, poi scende linearmente fino a -1 in L_max."""
    if n <= L_max - L_cache:
        return 0.0
    if n <= L_max:
        return ((L_max - L_cache) - n) / L_cache
    return -1.0


lunghezze = (16384, 17408, 18432, 20480, 21000)
print("\ntoken generati:", list(lunghezze))
print("penalità:      ", [penalita_lunghezza(n) for n in lunghezze])
```

```text
risposta  token  vantaggio   GRPO (media per risposta)         Dr. GRPO (costante)        DAPO (tutti i token)
       1    300       +1.0                      +3.333                      +1.000                      +0.526
       2    500       +1.0                      +2.000                      +1.000                      +0.526
       3    100       -1.0                     -10.000                      -1.000                      -0.526
       4   1000       -1.0                      -1.000                      -1.000                      -0.526
(pesi per token moltiplicati per 1000)
peso complessivo della risposta, cioè peso per token per numero di token:
  GRPO (media per risposta)  [ 1000.  1000. -1000. -1000.]
  Dr. GRPO (costante)        [  300.   500.  -100. -1000.]
  DAPO (tutti i token)       [ 158.  263.  -53. -526.]

 k   massa |A| con σ   massa |A| senza σ   rapporto
 1           5.29               1.75        3.02
 2           6.93               3.00        2.31
 3           7.75               3.75        2.07
 4           8.00               4.00        2.00
 5           7.75               3.75        2.07
 6           6.93               3.00        2.31
 7           5.29               1.75        3.02

token generati: [16384, 17408, 18432, 20480, 21000]
penalità:       [0.0, -0.25, -0.5, -1.0, -1.0]
```

Con la media per risposta ogni risposta pesa lo stesso (1000, nell’unità della
tabella) qualunque sia la sua lunghezza, e ogni token della risposta sbagliata
da 100 token riceve −10 contro il −1 di quella da 1000: dieci volte. Con la
costante e con la media su tutti i token ogni token pesa lo stesso (±1 e
±0,526) e il peso della risposta è proporzionale alla lunghezza. La divisione
per $\sigma_G$ moltiplica la massa di vantaggio di un gruppo per 3,02 se ha una
sola risposta giusta e per 2,00 se ne ha quattro, un rapporto di 1,51 fra i due
casi; in massa assoluta il gruppo sbilanciato pesa comunque meno (5,29 contro
8,00). La penalità graduale è nulla fino a 16.384 token, vale −0,25 a 17.408 e
−0,5 a 18.432, e arriva a −1 al tetto di 20.480 di quegli autori.

## Quando il modello smette di provare: l’entropia

Una policy che si addestra premiando ciò che ha funzionato tende a concentrarsi:
la probabilità si sposta sulle risposte riuscite, e le altre diventano rare. Gli
autori di DAPO chiamano **collasso dell’entropia** il fatto che l’entropia della
policy cali in fretta, con le risposte campionate di certi gruppi quasi
identiche {cite}`yu2025dapo`; l’entropia è quella della
{doc}`teoria dell’informazione </Matematica/teoria-informazione>`, calcolata
sulla distribuzione con cui il modello sceglie il token successivo. Il legame
con i gruppi uniformi è diretto: otto risposte identiche hanno ricompense tutte
uguali, e un gruppo uniforme non insegna niente. Il guaio è che la policy
converga prima di aver trovato la strategia migliore. Esiste anche l’eccesso
opposto: un’entropia troppo alta si accompagna a testo ripetitivo o senza
senso, e gli autori di DAPO osservano che le prestazioni migliorano quando
l’entropia cresce lentamente {cite}`yu2025dapo`.

`````{tab} Elementare

Lo studente dei fogli conosce quattro modi di attaccare lo stesso problema. Il
primo lo usa nove volte su dieci e gli riesce otto volte su dieci. Il secondo
gli riesce quasi sempre, 95 volte su cento, ma lo prova due volte su cento,
perché la prima volta che l’ha tentato gli è andata male. Gli altri due
riescono poco. Ogni volta che il primo metodo riesce, lo studente lo usa un po’
di più. La spinta che un metodo riceve dipende da quanto riesce meglio della
media, ma anche da quanto lo si usa: il secondo, provato due volte su cento,
riceve all'inizio un decimo della spinta del primo, anche se riesce meglio. Con
otto fogli per volta il secondo metodo compare in un gruppo su sette circa
(14,9%), e dopo trecento aggiornamenti in uno su ventitré circa (4,4%): il
primo metodo cresce, il secondo si spegne, e lo studente resta fermo a otto
fogli giusti su dieci, mentre ne avrebbe potuti fare quasi dieci su dieci.

Passare da otto a trentadue fogli per gruppo non basta: il secondo metodo si
vede un po’ più spesso, ma dopo gli stessi trecento aggiornamenti la scelta è
ancora quella sbagliata. Serve che lo studente si imponga di provare, ogni
tanto, un metodo diverso dal solito. Un obbligo debole non basta; con un
obbligo di media forza trova il secondo metodo nel 99% dei casi e riesce nove
volte su dieci, mentre con un obbligo troppo forte prova un po’ di tutto e
riesce soltanto otto volte e mezza su dieci. Un’altra correzione agisce sul
correttore, che per tenere stabile l’addestramento lascia crescere un metodo,
in un aggiornamento, al più di un quinto del suo peso: per un metodo usato una
volta su cento sono 0,2 punti percentuali. Per uno usato nove volte su dieci il
tetto sarebbe 18 punti, più dei dieci che gli mancano per arrivare a cento, e
quindi non lo frena mai. Alzare il tetto a poco più di un quarto allarga il
margine dove il tetto frenava davvero, sul metodo raro, da 0,2 a 0,28 punti
percentuali; se basti, l’esempio non lo dice. [Chi impara soltanto da ciò che
funziona smette di provare ciò che ha provato poco]{.pt-matita}. Questo
studente ha quattro metodi, un problema solo e una tabella al posto del
cervello, e serve a mostrare il meccanismo, non le proporzioni di un modello
vero.

`````

`````{tab} Superiore

Sia $\pi_h$ la probabilità con cui una policy softmax sceglie la strategia $h$,
con parametri $\theta_h$, e $m_h$ la probabilità che la strategia dia la
risposta giusta; la ricompensa è $r \sim \mathrm{Bernoulli}(m_h)$ e
l’accuratezza è $\bar{m} = \sum_h \pi_h m_h$. Il gradiente della ricompensa
attesa rispetto a $\theta_h$ è

$$
\frac{\partial \bar{m}}{\partial \theta_h} = \pi_h\,(m_h - \bar{m}),
$$

e il GRPO ne stima una versione standardizzata con $G$ campioni. Una strategia
migliore della media ($m_h > \bar{m}$) vede crescere il proprio parametro
$\theta_h$, ma con una velocità proporzionale a $\pi_h$, e la sua probabilità
può perfino calare, perché $\dot{\pi}_h = \pi_h\big(\dot{\theta}_h -
\sum_{h'}\pi_{h'}\dot{\theta}_{h'}\big)$ e la strategia dominante, con
$\pi_{h'}$ grande, cresce più in fretta. Una strategia rara è quindi lenta
proprio quando sarebbe la più utile, e la probabilità che un gruppo di $G$
risposte la contenga, $1 - (1 - \pi_h)^{G}$, è piccola e cala mentre la
dominante si rafforza. Nella simulazione le strategie sono quattro, con
$\boldsymbol{\pi} = (0{,}90;\ 0{,}02;\ 0{,}05;\ 0{,}03)$ e $\mathbf{m} =
(0{,}80;\ 0{,}95;\ 0{,}30;\ 0{,}10)$: la migliore è la seconda, e compare in un
gruppo da otto con probabilità $0{,}149$. All'inizio $\bar{m} = 0{,}757$, e il
gradiente rispetto al parametro della seconda, $0{,}02 \cdot (0{,}95 - 0{,}757)
\approx 0{,}0039$, è un decimo di quello rispetto al parametro della prima,
$0{,}90 \cdot (0{,}80 - 0{,}757) = 0{,}0387$. L’entropia $H(\boldsymbol{\pi}) =
-\sum_h \pi_h \log \pi_h$ parte da $0{,}428$ nat. Dopo 300 passi con tasso di
apprendimento $0{,}3$, su 400 policy indipendenti nessuna ha scelto la
strategia migliore come dominante, l’entropia media è $0{,}079$ nat,
l’accuratezza $0{,}797$ e la probabilità che un gruppo contenga la migliore è
scesa a $0{,}044$, perché $\pi_2$ è calato. Aumentare $G$ a 32 non cambia la
scelta finale. Un termine di entropia $-c\,H(\boldsymbol{\pi})$ nella perdita
vi rimedia: con $c = 0{,}2$ il 99% delle policy trova la strategia migliore
(accuratezza $0{,}913$), e con $c = 0{,}5$ l’esplorazione costa accuratezza
($0{,}863$).

Il rimedio di DAPO agisce sul taglio del PPO e non sull’entropia. Con vantaggio
positivo il rapporto $\lambda_{i,t}$ è tagliato a $1 + \epsilon$, quindi un
token che la policy vecchia sceglie con probabilità $\pi_{\text{old}}$ può
crescere al massimo di $\epsilon\,\pi_{\text{old}}$ in un passo: $0{,}002$ per
un token raro a $0{,}01$ con $\epsilon = 0{,}2$. In senso stretto il taglio
azzera il gradiente oltre la soglia, e il passo dell’ottimizzatore può
superarla: il tetto è un’idealizzazione, la stessa degli autori. Per un token a
$0{,}9$ il tetto sarebbe $1{,}08$, sopra 1: per
$\pi_{\text{old}} \ge 1/(1+\epsilon) \approx 0{,}83$ il taglio superiore non è
mai attivo, e i token frequenti non sono vincolati. DAPO separa i due estremi
del taglio e alza il superiore a $\epsilon_{\text{alto}} = 0{,}28$, lasciando
$\epsilon_{\text{basso}} = 0{,}2$ (lo chiama Clip-Higher): sul token raro il
massimo passa da $0{,}0120$ a $0{,}0128$, e il guadagno conta dove il tetto era
il vincolo, cioè sui token rari. Gli autori lasciano $\epsilon_{\text{basso}}$
com’è, perché aumentarlo, cioè abbassare il limite inferiore
$1 - \epsilon_{\text{basso}}$, porterebbe a zero le probabilità dei token rari e
farebbe collassare lo spazio di campionamento, e tolgono il termine di KL,
perché in un addestramento di catene lunghe il modello si allontana molto da
quello iniziale e il vincolo non serve {cite}`yu2025dapo`. Liu e colleghi lo
tolgono per una ragione che riguarda la ricompensa: nell’RLHF il termine
trattiene la policy dove il modello di ricompensa, appreso dai dati, è
accurato, mentre un verificatore a regole non ha una distribuzione di
addestramento da cui allontanarsi {cite}`liu2025understanding`. La simulazione
non ha né rapporto di importanza né taglio, e il bonus di entropia che prova è
il rimedio generico; non dice che Clip-Higher funzioni.

`````

La simulazione ripete l’addestramento su 400 policy indipendenti, che partono
uguali e si separano per le risposte estratte (il generatore è uno solo, con
seme fisso), e riporta quale quota ha scelto la strategia migliore,
l’accuratezza e l’entropia finali, e la probabilità che un gruppo contenga la
strategia migliore. In coda tabula il margine che il taglio del PPO lascia a un
token raro e a uno frequente.

```python
import torch

# Quattro strategie per lo stesso problema: M[k] è la quota di volte in cui la strategia k dà la risposta giusta.
M = torch.tensor([0.80, 0.95, 0.30, 0.10])
PI0 = torch.tensor([0.90, 0.02, 0.05, 0.03])          # all'inizio il modello sceglie quasi sempre la prima


def addestra(G, lr, bonus=0.0, passi=300, n_policy=400, seme=0):
    """n_policy policy softmax indipendenti; ogni passo è un aggiornamento del GRPO su un gruppo di G risposte."""
    gen = torch.Generator().manual_seed(seme)
    theta = PI0.log().repeat(n_policy, 1).requires_grad_()
    for _ in range(passi):
        logp_tutte = torch.log_softmax(theta, dim=1)
        probs = logp_tutte.exp()
        a = torch.multinomial(probs.detach(), G, replacement=True, generator=gen)       # strategie scelte
        r = (torch.rand(a.shape, generator=gen) < M[a]).float()                         # giusto o sbagliato
        sigma = r.std(dim=1, correction=0, keepdim=True)
        A = (r - r.mean(dim=1, keepdim=True)) / sigma.clamp_min(1e-6) * (sigma > 0)     # 0 nei gruppi uniformi
        entropia = -(probs * logp_tutte).sum(dim=1)
        perdita = -(A.detach() * logp_tutte.gather(1, a)).mean(dim=1) - bonus * entropia
        perdita.sum().backward()
        with torch.no_grad():
            theta -= lr * theta.grad
            theta.grad = None
    p = torch.softmax(theta, dim=1).detach()
    H = -(p * p.clamp_min(1e-12).log()).sum(dim=1)
    vede = 1 - (1 - p[:, 1]) ** G                                                       # il gruppo contiene la migliore
    return (p[:, 1] > 0.5).float().mean().item(), (p * M).sum(dim=1).mean().item(), H.mean().item(), vede.mean().item()


H0 = -(PI0 * PI0.log()).sum().item()
print(f"all'inizio: accuratezza {(PI0 * M).sum():.3f}, entropia {H0:.3f} nat, "
      f"gruppi di 8 con la strategia migliore {1 - (1 - PI0[1]) ** 8:.3f}")
print("  G  bonus  policy sulla migliore  accuratezza  entropia  gruppi con la migliore")
for G, bonus in [(8, 0.0), (32, 0.0), (8, 0.05), (8, 0.2), (8, 0.5)]:
    trovata, acc, h, vede = addestra(G, lr=0.3, bonus=bonus)
    print(f"{G:3d} {bonus:6.2f} {trovata:21.2f} {acc:12.3f} {h:9.3f} {vede:23.3f}")

# Il margine che il taglio del PPO lascia a un token che il rapporto di importanza può far crescere.
# Un «massimo» sopra 1 vuol dire che il taglio, per quel token, non è mai attivo.
print("\nprobabilità vecchia   massimo con eps=0.20   massimo con eps_alto=0.28   margine 0.20 -> 0.28")
for p in (0.01, 0.9):
    print(f"{p:19.2f} {p * 1.2:21.4f} {p * 1.28:26.4f} {p * 0.2:12.4f} -> {p * 0.28:.4f}")
```

```text
all'inizio: accuratezza 0.757, entropia 0.428 nat, gruppi di 8 con la strategia migliore 0.149
  G  bonus  policy sulla migliore  accuratezza  entropia  gruppi con la migliore
  8   0.00                  0.00        0.797     0.079                   0.044
 32   0.00                  0.00        0.797     0.072                   0.155
  8   0.05                  0.00        0.796     0.127                   0.096
  8   0.20                  0.99        0.913     0.519                   1.000
  8   0.50                  0.99        0.863     0.840                   0.999

probabilità vecchia   massimo con eps=0.20   massimo con eps_alto=0.28   margine 0.20 -> 0.28
               0.01                0.0120                     0.0128       0.0020 -> 0.0028
               0.90                1.0800                     1.1520       0.1800 -> 0.2520
```

## Dove nasce la rilettura

Torniamo al «Wait». DeepSeek-R1-Zero non ha un modulo che rilegge, e nessuno gli
mostra come si fa: gli autori riportano che la lunghezza media delle risposte
cresce per tutto l’addestramento, che compaiono la riflessione sui propri
passaggi e la ricerca di strade alternative, e che a un certo punto la parola
«wait» diventa improvvisamente più frequente nelle riflessioni, il momento che
chiamano «aha moment» {cite}`guo2025deepseek`. Il meccanismo del
gruppo suggerisce una lettura. Nel gruppo, le risposte che dopo un errore
scrivono «aspetta, ricontrollo» e arrivano al numero giusto hanno ricompensa 1,
quelle che non ricontrollano e sbagliano hanno 0, e il vantaggio sposta
probabilità verso le sequenze di token che stanno nelle prime. Nessun giudice
della rilettura serve oltre al programma finale. Questa lettura è la più
semplice, e l’articolo non la dimostra. La differenza con il budget forcing è
chi mette la parola: nel budget forcing un programma esterno la accoda, in
R1-Zero il modello la scrive perché gli conviene.

Due cautele evitano di raccontarla meglio di com’è. Liu e colleghi trovano che
perfino DeepSeek-V3-Base, il modello da cui parte R1-Zero, scrive già parole di
riflessione come «wait», che in R1-Zero sono più frequenti, e che nelle
risposte di R1-Zero già addestrato non risultano correlate positivamente con
l’accuratezza {cite}`liu2025understanding` (gli autori lasciano aperto che
aiutino l’esplorazione durante l’addestramento): la rilettura non nasce dal
nulla, e l’addestramento ne cambia la frequenza. E se il rinforzo aggiunga
capacità oppure selezioni quelle che il modello ha già è la domanda che
discute, più avanti, il dibattito sul rinforzo. Una rilettura rende, come
mostra la sezione su come {doc}`spendere il calcolo
</Ragionamento/spendere-il-calcolo>`, quanto il modello sa riconoscere i propri
errori: nel rinforzo quel riconoscimento si addestra con la stessa ricompensa,
e nessuno garantisce che arrivi.

## Quando il programma è l’ambiente: più turni e strumenti

Nel GRPO descritto il modello scrive una risposta intera e un programma la
giudica alla fine. Con gli strumenti il modello scrive un pezzo, per esempio un
frammento di codice, un programma lo esegue e gli restituisce l’uscita, e il
modello continua a scrivere avendola letta: la risposta è una conversazione a
più turni fra il modello e un ambiente che è un programma. L’addestramento si
fa sulla conversazione intera, con la ricompensa calcolata di norma alla fine.
ReTool lo fa con un interprete di codice, con ricompensa $+1$ se la risposta
finale equivale a quella nota e $-1$ altrimenti {cite}`feng2026retool`;
Search-R1 con un motore di ricerca, con un confronto esatto sulla risposta
{cite}`jin2025searchr1`. Il tema della sezione sugli {doc}`strumenti
dell’agente </Agenti/agenti-e-tool-use>` diventa un problema di addestramento:
da quali token imparare.

`````{tab} Elementare

Lo studente risolve il problema con la calcolatrice a portata di mano: scrive
un calcolo, la calcolatrice stampa il risultato, e lui riparte da lì. Sul
foglio le righe sono di due mani, quelle che ha scritto lui e quelle che ha
stampato la calcolatrice. L’esame guarda soltanto l’ultima riga, la risposta, e
dà uno o zero. Chi corregge deve segnare con la penna le sole righe dello
studente: se premiasse anche quelle della calcolatrice, lo studente imparerebbe
a rendere più probabili dei numeri che non dipendono da lui, e il peso del voto
andrebbe su righe che non può cambiare. [Si corregge soltanto ciò che si è
scritto]{.pt-matita}.

Su cinque fogli, tre danno la risposta giusta: quello che calcola bene al primo
colpo, quello che scrive male un comando, legge l’errore della calcolatrice
(«rang» non esiste) e rifà il calcolo, e quello che fa stampare alla
calcolatrice direttamente 385, perché il risultato lo sapeva già. Gli altri due
falliscono: uno sbaglia la formula e la calcolatrice, ubbidiente, gli dà 285, e
l’altro risponde a occhio, 400. Ai tre giusti va +0,82 e ai due sbagliati
−1,22. Lo studente che ha sbagliato e si è corretto prende lo stesso voto di
quello che non ha sbagliato: l’errore a metà strada non conta, perché l’esame
guarda la fine, ed è ciò che gli permette di imparare a provare, leggere
l’errore e rimediare. Per la stessa ragione l’esame non distingue chi ha
calcolato da chi ha stampato un numero imparato a memoria: prendono tutti e due
+0,82.

`````

`````{tab} Superiore

La conversazione $i$ del gruppo è una sequenza di token
$z_{i,1}, \dots, z_{i,T_i}$, ciascuno scritto dal modello ($b_{i,t} = 1$)
oppure dall’ambiente ($b_{i,t} = 0$): l’uscita dell’interprete, i passaggi
recuperati da un motore di ricerca. La perdita è quella del GRPO con il
vantaggio $\hat{A}_i$ del gruppo di conversazioni (ReTool usa il PPO, Search-R1
l’uno o l’altro), sommata sui soli token del modello,

$$
\mathcal{L}(\theta) = -\frac{1}{Z}\sum_{i=1}^{G}\sum_{t=1}^{T_i} b_{i,t}\,\ell_{i,t},
$$

dove $\ell_{i,t}$ è il termine per token del GRPO, con il rapporto di
importanza e il taglio, e $Z$ è la normalizzazione scelta per la lunghezza: il
totale dei token del modello nel gruppo, $\sum_i\sum_t b_{i,t}$, alla maniera
di DAPO, o una costante alla maniera di Dr. GRPO. Una **maschera della
perdita** esclude così i token $z_{i,t}$ per cui $b_{i,t} = 0$: la policy
$\pi_\theta$ assegna loro una probabilità, ma aumentarla non migliora nessuna
decisione, e il gradiente la sposterebbe su testo che il modello non sceglie.
ReTool maschera l’uscita dell’interprete perché i token esterni non
interferiscano con la perdita e l’addestramento resti stabile
{cite}`feng2026retool`; Search-R1 maschera i passaggi recuperati, e nel suo
confronto l’addestramento con maschera dà risultati migliori in media, su due
modelli e sette insiemi di domande {cite}`jin2025searchr1`.

La ricompensa resta quella del risultato. ReTool non premia il codice che gira,
per ridurre il reward hacking e lasciare libero il comportamento d’uso dello
strumento {cite}`feng2026retool`. Con il vantaggio del gruppo, un valore a fine
conversazione dà lo stesso $\hat{A}_i$ a ogni turno del modello: l’errore
corretto prima della fine non è penalizzato. Un critico, come nel PPO di
ReTool, può dare vantaggi diversi ai turni, ma impara anche lui dalla sola
ricompensa finale. In nessuno dei due casi il segnale distingue il modello che
ha calcolato da quello che ha stampato un risultato noto, un difetto che la
sezione sulle {doc}`catene fedeli </Ragionamento/catene-fedeli>` riprende. Qui
l’ambiente è un verificatore con costi propri: ogni turno aspetta un interprete
o una ricerca, e il tempo di una verifica entra nel conto dell’addestramento.

`````

La simulazione esegue cinque conversazioni complete (i rollout, nel lessico del
rinforzo) sullo stesso problema, la somma dei quadrati da 1 a 10, con un
interprete Python vero come ambiente. I turni del modello sono scritti a mano,
perché serve la forma della conversazione e non un modello che la produca.

```python
import contextlib
import io
import re

import torch

RIFERIMENTO = 385        # somma dei quadrati da 1 a 10


def ambiente(codice):
    """L'ambiente è un programma: esegue il codice del modello e restituisce ciò che stampa, o l'errore."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(codice, {})          # nessun isolamento: non è un sandbox
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return out.getvalue().strip()


def n_token(testo):
    """Conteggio approssimato: parole e segni, non i token di un tokenizzatore."""
    return len(re.findall(r"\w+|[^\w\s]", testo))


# Cinque rollout dello stesso problema. I turni del modello sono scritti a mano: ("codice", ...) o ("risposta", ...).
ROLLOUT = {
    "giusto al primo colpo": [("codice", "print(sum(i**2 for i in range(1, 11)))"), ("risposta", None)],
    "sbaglia e corregge":    [("codice", "print(sum(i**2 for i in rang(1, 11)))"),
                              ("codice", "print(sum(i**2 for i in range(1, 11)))"), ("risposta", None)],
    "formula sbagliata":     [("codice", "print(sum(i**2 for i in range(10)))"), ("risposta", None)],
    "risponde a occhio":     [("risposta", "400")],
    "stampa il numero noto": [("codice", "print(385)"), ("risposta", None)],
}


def esegui(turni):
    """Ritorna i segmenti (chi, testo) della conversazione e la risposta finale."""
    seg, uscita = [], ""
    for tipo, testo in turni:
        if tipo == "codice":
            uscita = ambiente(testo)
            seg += [("modello", testo), ("ambiente", uscita)]
        else:
            risposta = testo if testo is not None else uscita
            seg.append(("modello", f"Risposta: {risposta}"))
    return seg, risposta


righe, r = [], []
for nome, turni in ROLLOUT.items():
    seg, risposta = esegui(turni)
    giusto = float(risposta.isdigit() and int(risposta) == RIFERIMENTO)
    righe.append((nome, seg, giusto, risposta))
    r.append(giusto)
r = torch.tensor(r)
A = (r - r.mean()) / r.std(correction=0)

print("errore letto dal modello nel secondo rollout:", righe[1][1][1][1])
print(f"{'rollout':22s} risposta  token: modello  ambiente  ricompensa  vantaggio  con gradiente senza maschera / con maschera")
for (nome, seg, giusto, risposta), a in zip(righe, A):
    tm = sum(n_token(t) for c, t in seg if c == "modello")
    ta = sum(n_token(t) for c, t in seg if c == "ambiente")
    print(f"{nome:22s} {risposta:>8s} {tm:14d} {ta:9d} {giusto:11.0f} {a:+10.2f} {tm + ta:19d} / {tm}")
```

```text
errore letto dal modello nel secondo rollout: NameError: name 'rang' is not defined
rollout                risposta  token: modello  ambiente  ricompensa  vantaggio  con gradiente senza maschera / con maschera
giusto al primo colpo       385             22         1           1      +0.82                  23 / 22
sbaglia e corregge          385             41        10           1      +0.82                  51 / 41
formula sbagliata           285             20         1           0      -1.22                  21 / 20
risponde a occhio           400              3         0           0      -1.22                   3 / 3
stampa il numero noto       385              7         1           1      +0.82                   8 / 7
```

Il secondo rollout legge l’errore dell’interprete (`NameError`), riscrive il
comando e arriva a 385: 41 token del modello e 10 dell’ambiente, e un vantaggio
di +0,82 uguale a quello del primo. Il quinto, che stampa il numero noto, ha lo
stesso vantaggio. Senza la maschera, che esclude dalla perdita i token
dell’ambiente, nel secondo rollout i 10 token dell’interprete su 51
entrerebbero nella perdita come se li avesse scritti il modello; un interprete
restituisce uscite brevi, mentre il passaggio di una ricerca può essere molto
più lungo del testo che il modello ha scritto, e la quota di token estranei
cresce.

## Un dominio alla volta

Un addestramento che mescola problemi di tipo diverso mette nello stesso lotto
verificatori di velocità molto lontane: il confronto di un risultato si calcola
in un attimo, l’esecuzione dei test di un programma richiede secondi, un
modello di ricompensa dà un punteggio dopo una lettura. Nemotron-Cascade
addestra invece un dominio alla volta, in sequenza: dopo il fine-tuning
supervisionato, prima il rinforzo sulle preferenze umane, poi sul rispetto
delle istruzioni, sulla matematica, sul codice e sull’ingegneria del software
{cite}`wang2026cascade`. Gli autori chiamano il metodo **RL a cascata**, e lo
contrappongono ai lavori che mescolano i domini in un addestramento unico, come
R1 e Qwen3. Il loro punto di partenza è la verifica: quella a regole della
matematica è più veloce di ordini di grandezza dell’esecuzione del codice, e
con i domini separati il modello si aggiorna senza aspettare la verifica più
lenta. Fra i vantaggi del metodo rivendicano gli iperparametri e il curriculum
di lunghezza propri di ogni dominio (il curriculum è un tetto alla lunghezza
delle risposte che cresce durante l’addestramento), e un effetto del primo
stadio: il rinforzo sulle preferenze migliora la qualità delle risposte, per
esempio le rende meno prolisse, e con essa il ragionamento. E sostengono che
l’RL resista alla {doc}`dimenticanza catastrofica </Transformers/multilingua>`,
perché i dati sono generati dalla policy stessa: i comportamenti dei domini
precedenti continuano a essere campionati finché restano utili, e nei loro dati
gli stadi successivi raramente peggiorano i punteggi ottenuti prima. La
dimenticanza può ricomparire, ammettono, quando la ricompensa di un nuovo
dominio contrasta nettamente con quella del precedente, come quando si premiano
prima le risposte concise e poi il ragionamento dettagliato passo per passo.

Per chi scrive il programma di ricompensa conta il lato pratico: una ricompensa
verificabile ha un costo di verifica, e un dominio il cui verificatore è lento
(i test di un grosso programma) vuole un addestramento a parte, con il suo
ritmo.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Una ricompensa verificabile è un controllo scritto come programma: legge la
  risposta, la confronta con la soluzione in fondo al libro o la mette alla
  prova con delle domande, e dà uno o zero. Vale quanto le domande che fa, e
  quanto sa riconoscere una stessa risposta scritta in modi diversi.
- Lo studente che svolge otto volte lo stesso problema confronta ogni foglio
  con gli altri sette: i giusti pesano poco quando sono la regola e molto
  quando sono rari, e se i fogli sono tutti giusti o tutti sbagliati non pesa
  nessuno e non si impara niente. Si scartano i problemi in cui i fogli
  verrebbero tutti uguali, a prezzo di scrivere più fogli di quelli che si
  usano. Un decimo di punto per il riquadro basta, in otto fogli tutti
  sbagliati, a far pesare il riquadro come una risposta giusta.
- Il voto di un foglio si spartisce fra le sue righe. Spartirlo in parti uguali
  punisce poco ogni riga di un foglio sbagliato e lungo; far pesare ogni riga
  allo stesso modo, e togliere punti al foglio a poco a poco quando sconfina,
  corregge questo effetto, che comunque non basta da solo a spiegare perché le
  risposte si allungano.
- Chi impara solo da ciò che funziona smette di provare i metodi che ha usato
  poco: la spinta su un metodo è proporzionale a quanto lo si usa, e un metodo
  raro e migliore non cresce, anzi si spegne.
- Se lo studente ha una calcolatrice si correggono solo le righe che ha scritto
  lui. L’esame guarda la fine: non punisce l’errore corretto per strada, e non
  distingue chi ha calcolato da chi ha scritto il numero a memoria. Un dominio
  alla volta evita che un verificatore lento rallenti tutti gli altri.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Una ricompensa verificabile è $r(x, y) = \mathbb{1}[R(x, y)]$ calcolata da
  un programma: estrattore, normalizzazione, uguaglianza esatta per un
  risultato, prodotto di predicati per i test. Ogni pezzo può sbagliare; con
  test corretti lo 0 segnala un difetto reale, mentre l’1 dice soltanto che le
  prove scritte passano, e l’addestramento sfrutta la verifica dove è più debole.
- Il GRPO usa $\hat{A}_i = (r_i - \mu_G)/\sigma_G$, con somma nulla; con $k$
  giuste su $G$ vale $\sqrt{(1-\hat{p})/\hat{p}}$ per le giuste e
  $-\sqrt{\hat{p}/(1-\hat{p})}$ per le sbagliate. Un gruppo uniforme ha
  $\hat{A}_i = 0$ e un gruppo è misto con probabilità $s_G(p) = 1 - p^G -
  (1-p)^G$. Il campionamento dinamico di DAPO scarta i gruppi con accuratezza 0
  o 1, a costo di $G/s_G(p)$ risposte per gruppo misto. Con una ricompensa
  composta, un gruppo tutto giusto o tutto sbagliato dà al formato vantaggi
  pieni, qualunque sia il suo peso, per effetto della divisione per $\sigma_G$.
- Nella forma per token il peso di un token è $\hat{A}_i/(G\,T_i)$: la risposta
  sbagliata lunga è penalizzata meno, per token. Dr. GRPO toglie $1/T_i$ e
  $\sigma_G$; DAPO tiene $\sigma_G$, normalizza sul totale dei token e
  sostituisce la penalità fissa delle risposte troncate con una graduale. La
  lunghezza crescente di R1-Zero non si attribuisce a questa sola distorsione.
- Il gradiente di una strategia rara è proporzionale alla sua probabilità
  ($\partial\bar{m}/\partial\theta_h = \pi_h(m_h - \bar{m})$), e la sua
  probabilità può calare anche se è la migliore: la policy si concentra sulla
  strategia dominante e il gruppo smette di contenere le altre (collasso
  dell’entropia). Con $\epsilon_{\text{alto}}$ maggiore di
  $\epsilon_{\text{basso}}$ DAPO lascia più margine ai token rari, mentre sui
  frequenti il taglio superiore non agisce comunque; la simulazione prova
  soltanto il bonus di entropia.
- Con più turni e strumenti la perdita si somma sui token del modello, mentre
  quelli dell’ambiente si mascherano. Con il vantaggio del gruppo la ricompensa
  sul risultato non penalizza l’errore corretto, e in nessun caso distingue
  calcolo e risposta nota. L’RL a cascata addestra un dominio per volta, perché
  i verificatori hanno velocità molto diverse.
```
`````

Una ricompensa verificabile premia la risposta giusta senza guardare come ci si
è arrivati, e questo è ciò che le permette di insegnare a un modello a
rileggersi e a usare gli strumenti, e di allungare le catene finché conviene.
Una catena più lunga costa più calcolo a ogni risposta, e quando smettere dentro
un agente lo discute, più avanti, il {doc}`conto di un compito
</Harness/il-conto>`. Resta aperta una domanda che la ricompensa sul risultato
non tocca: se ciò che la catena scrive sia ciò che il modello fa, tema di cui
si occupano le {doc}`catene fedeli </Ragionamento/catene-fedeli>`.
