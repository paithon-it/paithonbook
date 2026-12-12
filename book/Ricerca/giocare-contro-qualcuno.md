---
titolo_ricerca: "Minimax e potatura alfa-beta: giocare contro qualcuno"
descrizione: "Come si gioca contro un avversario: ragionare all'indietro con il
  minimax, potare i rami inutili, fermarsi a metà partita e il caso del Nim."
---
# Giocare contro qualcuno: minimax, potatura, orizzonte

In un labirinto i corridoi restano fermi: se provo un corridoio e non porta da
nessuna parte, il labirinto non cambia forma per ostacolarmi.

Con un avversario davanti, però, la situazione cambia in un punto solo, ma
decisivo: metà delle mosse non le scelgo io. L’albero dei futuri e i suoi rami
restano gli stessi, ma a livelli alterni la scelta spetta a qualcuno che ha
interessi opposti ai miei. La domanda da pormi non è più «qual è la strada
migliore?», ma «quale mossa mi assicura il risultato migliore anche contro la
risposta peggiore?».

## Ragionare all’indietro dalla fine

Il procedimento che risponde a questa domanda si chiama **minimax**, e il nome
unisce le due operazioni su cui si regge, il massimo e il minimo. La partita ha
un punteggio solo: uno dei due giocatori cerca di renderlo il più alto
possibile, l’altro il più basso possibile. Ogni
punto che guadagno io è un punto che perde lui, e nessuna mossa può
convenire a entrambi.

`````{tab} Elementare

Prendiamo un albero piccolissimo, di due mosse soltanto: prima muovo io, poi
muove lui, e a quel punto la partita è finita e si legge il punteggio. Un
punteggio alto è un buon risultato per me, uno basso per lui.

Ho a disposizione tre mosse. Se gioco la prima, lui può rispondere in tre modi,
che portano a 3, 12 e 8 punti. Se gioco la seconda, le sue tre risposte portano
a 2, 4 e 6 punti; se gioco la terza, a 14, 5 e 2.

L’istinto suggerirebbe di giocare la terza mossa, perché sotto di essa c’è il
14, il numero più alto di tutti. È un errore: a scegliere il 14 non sarei io, ma
lui, e poiché lui vuole il numero più piccolo, alla mia terza
mossa risponderebbe con il 2. Per me, quindi, la terza mossa vale 2 e non 14.

Il calcolo corretto si fa dal basso. La prima mossa vale il minimo fra 3, 12 e
8, cioè 3; la seconda il minimo fra 2, 4 e 6, cioè 2; la terza il minimo fra
14, 5 e 2, cioè 2. A questo punto tocca a me, e io voglio il massimo: fra 3, 2
e 2 scelgo il 3, cioè la prima mossa.

Questo modo di procedere si chiama ragionare all’indietro. [Il valore di una
posizione è il risultato che si ottiene giocando la partita fino in fondo,
supponendo che da lì in avanti entrambi i giocatori giochino bene]{.pt-matita};
il numero più alto fra quelli che stanno sotto non conta, perché a sceglierlo
non sono io. Si parte dalle foglie, cioè dai punteggi finali, e si risale un
livello alla volta, alternando «prendi il massimo», dove tocca a me, e «prendi
il minimo», dove tocca a lui.

Il ragionamento all’indietro presuppone che lui scelga sempre la risposta
migliore.
Contro un avversario distratto la terza mossa potrebbe fruttare 14, ma il 14
non viene nemmeno preso in considerazione, e si tiene il 3, che è sicuro. Chi
ragiona così gioca sempre come se avesse davanti il miglior avversario
possibile, anche quando dall’altra parte c’è un principiante che gli
regalerebbe la partita.

Presuppone anche di poter arrivare alla fine della partita. Nel
nostro alberello la partita finiva dopo due mosse, e il punteggio era già
scritto; in un gioco vero, invece, la fine è troppo lontana. Se in ogni
posizione si possono fare trenta mosse e si guardano dieci mosse per parte, le
partite da esaminare sono trenta elevato a venti, un numero di trenta cifre.

Per non doverle esaminare tutte ci sono più strade, e non si equivalgono. Si
possono saltare i rami che di sicuro non cambiano la risposta, e in questo caso
non si perde niente. Si possono saltare anche le mosse che a prima vista
sembrano cattive: il risparmio è enorme, ma ogni tanto si scarta proprio la
mossa buona. Oppure ci si può fermare prima della fine e dare un voto alla
posizione raggiunta, accettando che il voto possa essere sbagliato.

`````

`````{tab} Superiore

Consideriamo un gioco a due giocatori, deterministico, a somma zero e a
informazione perfetta, in cui cioè ciascun giocatore osserva l’intera
posizione. Il concetto è diverso dall’«informazione completa» della teoria dei
giochi, che riguarda la conoscenza dei guadagni dell’avversario. Il valore
minimax di uno stato $s$ è definito ricorsivamente:

$$
\mathrm{minimax}(s) =
\begin{cases}
u(s) & \text{se } s \text{ è terminale},\\[2pt]
\max_{a \in \mathcal{A}(s)} \mathrm{minimax}(\mathrm{ris}(s,a)) & \text{se tocca a chi massimizza},\\[2pt]
\min_{a \in \mathcal{A}(s)} \mathrm{minimax}(\mathrm{ris}(s,a)) & \text{se tocca a chi minimizza},
\end{cases}
$$

dove $u(s)$ è l’**utilità** (*utility*) dello stato terminale, valutata dal
punto di vista di chi massimizza, $\mathcal{A}(s)$ è l’insieme delle mosse
legali e $\mathrm{ris}(s,a)$ è lo stato che ne risulta. [Il valore così
definito è quello che si ottiene se entrambi i giocatori giocano in modo ottimo
fino alla fine, e l’ipotesi è forte]{.pt-matita}. Contro un avversario che
sbaglia, infatti, minimax non sfrutta gli errori quanto potrebbe, perché
sceglie la mossa migliore contro la risposta migliore, e non la mossa che
guadagna di più contro la risposta più probabile.

L’algoritmo è una visita in profondità, che scende fino alle foglie e risale
combinandone i valori. Il suo costo è $O(b^m)$ in tempo e $O(bm)$ in memoria,
dove $b$ è il numero di mosse legali per posizione e $m$ la profondità
dell’albero. Su un gioco reale è impraticabile per lo stesso motivo per cui lo
è l’{doc}`albero dei futuri </Ricerca/overview>` (agli scacchi, $35^{80}$).

L’idea si fa risalire a un lavoro di Ernst Zermelo sugli scacchi, del 1912. Il
teorema del minimax è di John von Neumann, del 1928: ogni gioco finito a due
giocatori e a somma zero ha un valore, se si ammettono le strategie miste, cioè
quelle che scelgono la mossa a sorte {cite}`russell2020artificial`.

Minimax non è un’euristica e non approssima nulla: dato l’albero completo, il
valore che restituisce è esatto. Per evitare di costruire l’intero albero
esistono più tecniche, che non vanno confuse fra loro. La potatura alfa-beta
calcola lo stesso valore esaminando meno nodi, senza alcuna perdita. La
**potatura in avanti** (*forward pruning*) scarta le mosse che sembrano cattive
senza averlo dimostrato: risparmia molto di più, ma può sbagliare. La funzione
di valutazione, infine, calcola un valore diverso, perché quello vero è fuori
portata, e rinuncia così all’esattezza.

La potatura in avanti corrisponde alla *strategia di tipo B* descritta da
Claude Shannon nel 1950, nel primo articolo dedicato a un calcolatore che gioca
a scacchi. Questa strategia segue soltanto le linee di gioco promettenti, mentre
quella di *tipo A* esamina tutte le mosse fino a una profondità
fissa e giudica le foglie con una funzione di valutazione
{cite}`shannon1950programming`.

`````

In un gioco piccolo, però, l’albero si può percorrere fino in fondo. È il caso
del tris, che si gioca su una griglia di tre caselle per lato, spesso sul
tovagliolo, e che in molte regioni si chiama filetto. Le partite possibili sono
abbastanza poche da poterle esaminare tutte, e il risultato è noto a chiunque
abbia giocato a lungo: se entrambi i giocatori giocano bene, la partita finisce
sempre in parità.

```python
VINCENTI = [(0,1,2), (3,4,5), (6,7,8), (0,3,6),
            (1,4,7), (2,5,8), (0,4,8), (2,4,6)]


def esito(t):
    """1 se ho vinto io, -1 se ha vinto lui, 0 se e' patta,
    None se la partita non e' ancora finita."""
    for a, b, c in VINCENTI:
        if t[a] and t[a] == t[b] == t[c]:
            return t[a]
    return 0 if all(t) else None


guardate = {"minimax": 0}


def minimax(t, tocca_a_me):
    fine = esito(t)
    if fine is not None:
        guardate["minimax"] += 1
        return fine
    segno = 1 if tocca_a_me else -1
    valori = [minimax(t[:i] + (segno,) + t[i+1:], not tocca_a_me)
              for i in range(9) if not t[i]]
    return max(valori) if tocca_a_me else min(valori)


vuota = (0,) * 9
print(f"esito con gioco perfetto: {minimax(vuota, True)}")
print(f"partite portate fino in fondo: {guardate['minimax']}")
```

```text
esito con gioco perfetto: 0
partite portate fino in fondo: 255168
```

Lo zero corrisponde alla patta, che è la risposta giusta. Il secondo numero
conta partite intere, dalla prima mossa all’ultima, e non *posizioni diverse*,
che in un gioco da nove caselle sono molte meno. Le partite sono
duecentocinquantacinquemila, meno delle $9! = 362\,880$ sequenze con cui si
possono riempire nove caselle, perché una partita si ferma non appena un
giocatore allinea tre simboli, anche se la griglia è ancora mezza vuota. È
l’albero dei futuri in miniatura: abbastanza piccolo da poterlo percorrere
tutto, e già abbastanza grande da mostrare quanto in fretta l’albero cresce.

## Smettere di guardare: la potatura

Lo stesso risultato si può ottenere esaminando soltanto una frazione di quelle
partite, e senza alcuna approssimazione. Basta accorgersi che certi rami,
qualunque cosa contengano, non possono cambiare la risposta.

`````{tab} Elementare

Torniamo all’alberello di prima, ma questa volta guardiamo le foglie una per
volta, da sinistra a destra, come farebbe chi le scopre a mano a mano.

Sotto la mia prima mossa scopro 3, 12 e 8: lui sceglierebbe il minimo, quindi
quella mossa vale 3. Da questo momento ho una certezza che non perdo più:
qualunque cosa succeda, non accetterò meno di 3.

Passo alla mia seconda mossa e scopro la sua prima risposta, che vale 2. Qui mi
fermo, perché ho già tutto quello che serve per decidere.

Su questa mossa lui prenderà il minimo fra il 2 e le altre due risposte, che
non ho ancora guardato, quindi prenderà al massimo 2, e forse meno. Comunque
vada, la mia seconda mossa non vale più di 2, cioè meno del 3 che mi sono già
assicurato. Per questo non guardo nemmeno le altre due risposte: nessun numero
che possano contenere mi farebbe cambiare idea. Anche se una delle due valesse
un milione, lui non me lo lascerebbe mai prendere.

Passo alla terza mossa. Scopro il 14, che non basta a decidere, perché lui
prenderà il minimo e sotto potrebbe esserci di peggio. Scopro il 5, e la
situazione non cambia. Scopro il 2, e adesso so che anche questa mossa vale 2,
meno di 3: la scarto.

La risposta finale è la prima mossa, che vale 3: è la stessa di prima, ma
questa volta ho guardato sette foglie su nove.

Il procedimento prende il nome dall’operazione con cui si tagliano i rami di un
albero: si chiama **potatura** (*pruning*). Tutto nasce da una frase sola,
quella che mi sono detto guardando la seconda mossa: «questa strada è già
peggiore della migliore che ho trovato, quindi non la guardo nemmeno».

Il nome completo è potatura *alfa-beta*: alfa e beta sono i nomi dei due
segnalibri che usa. Il primo segnalibro è il mio, cioè il 3 che mi sono già
assicurato. Il secondo è il suo, e nell’alberello non serve, perché sotto le
sue risposte ci sono soltanto foglie: diventa utile un livello più in basso.

Se dopo la sua risposta toccasse di nuovo a me, anche lui avrebbe un valore già
assicurato: il punteggio più basso che può impormi con una delle risposte già
esaminate. Se, mentre lui esamina una nuova risposta, sotto di essa trovassi
una mossa che mi dà più di quel punteggio, lui smetterebbe subito di guardare
quel ramo, perché non mi lascerebbe mai arrivarci. È lo stesso taglio, a parti
invertite.

Quanto si riesce a potare dipende dall’ordine in cui si guardano le mosse. Se
la mossa buona viene guardata per prima, le altre si scartano in fretta, perché
il valore da superare è già alto; se viene guardata per ultima, quel valore
resta basso a lungo e non si scarta quasi niente. Così lo stesso algoritmo,
sullo stesso albero, può guardare pochissime foglie o quasi tutte.

`````

`````{tab} Superiore

L’analisi della potatura **alfa-beta** che si cita ancora oggi è quella di
Knuth e Moore {cite}`knuth1975analysis`. L’algoritmo trasporta lungo la
ricorsione due valori: $\alpha$, il valore migliore che chi massimizza si è già
assicurato lungo il cammino corrente, e $\beta$, l’analogo per chi minimizza.
La regola è simmetrica. In un nodo di massimo l’esplorazione dei figli si
interrompe non appena il valore corrente raggiunge o supera $\beta$; in un nodo
di minimo, non appena scende ad $\alpha$ o al di sotto.

Sono le due condizioni `v >= beta` e `v <= alfa`, e il caso di uguaglianza è
rilevante: un valore pari al limite basta già a escludere il ramo, perché il
giocatore che sceglie al livello superiore non ne ricaverebbe più di quanto si
è già assicurato altrove. Con la disuguaglianza stretta i tagli in caso di
parità non avverrebbero, e nel tris, dove le patte sono la norma, il risparmio
si ridurrebbe di molto.

Sull’albero d’esempio, con le foglie $3, 12, 8$ sotto la prima mossa,
$2, 4, 6$ sotto la seconda e $14, 5, 2$ sotto la terza, la correttezza si
verifica con un calcolo di tre righe. Indicando con $x$ e $y$ le due foglie del
secondo ramo che non vengono esaminate, il valore alla radice è

$$
\max\big(\min(3,12,8),\ \min(2,x,y),\ \min(14,5,2)\big)
= \max\big(3,\ z,\ 2\big), \qquad z = \min(2,x,y) \le 2,
$$

e poiché $z \le 2 < 3$, il massimo vale 3 indipendentemente da $x$ e $y$.

Il calcolo verifica soltanto un caso particolare; in generale la correttezza
discende da un invariante. Se la ricerca viene chiamata su uno stato $s$ con la
finestra $(\alpha, \beta)$, restituisce un valore $v$ tale che: se
$\alpha < v < \beta$, allora $v = \mathrm{minimax}(s)$; se $v \le \alpha$,
allora $\mathrm{minimax}(s) \le v$; se $v \ge \beta$, allora
$\mathrm{minimax}(s) \ge v$.

Alla radice la finestra contiene tutti i valori possibili, quindi il valore
restituito è esatto. I tagli corrispondono alle uscite in cui $v$ è soltanto un
limite, e il livello superiore scarta quel valore perché non può migliorare ciò
che ha già. È la dimostrazione di Knuth e Moore {cite}`knuth1975analysis`, da
cui segue che alfa-beta restituisce sempre, alla radice, lo stesso valore di
minimax.

Il guadagno dipende dall’ordinamento delle mosse. Nel caso migliore, in cui in
ogni nodo si esamina per prima la mossa migliore, su un albero uniforme con
fattore di ramificazione $b$ e profondità $m$, alfa-beta esamina esattamente
$b^{\lfloor m/2 \rfloor} + b^{\lceil m/2 \rceil} - 1$ foglie, cioè
$O(b^{m/2})$ invece di $O(b^m)$ {cite}`knuth1975analysis`. In altri termini, il
fattore di ramificazione effettivo diventa $\sqrt{b}$: agli scacchi circa 6
invece di 35, il che permette di cercare a una profondità doppia nello stesso
tempo. Con un ordinamento casuale, e per valori moderati di $b$, il costo
scende a circa $O(b^{3m/4})$ {cite}`russell2020artificial`.

Pearl ha mostrato che, fra gli algoritmi che cercano a profondità fissa,
alfa-beta è asintoticamente ottimo su alberi uniformi con valori delle foglie
casuali e indipendenti {cite}`pearl1982solution`. Il fattore $\sqrt{b}$ è però
il limite della potatura esatta: nei programmi di scacchi più forti il fattore
effettivo scende sotto 3 perché vi si aggiunge la potatura in avanti, nelle
forme della mossa nulla (*null move*), della riduzione delle mosse tardive
(*late move reduction*) e della potatura di futilità (*futility pruning*)
{cite}`russell2020artificial`.

Poiché il guadagno dipende dall’ordinamento, nei programmi di gioco
l’ordinamento delle mosse fa parte dell’algoritmo. Le tecniche classiche sono
due. Una consiste nel provare per prime, in un nodo, le mosse che hanno già
prodotto un taglio alla stessa profondità in un altro ramo dell’albero: sono le
**killer move**, e funzionano perché una mossa che ha confutato una linea di
gioco spesso ne confuta anche una parallela. L’altra usa l’approfondimento
iterativo della {doc}`ricerca senza avversari </Ricerca/esplorare-lo-spazio>`
non solo per gestire il tempo, ma anche per ordinare le mosse: si cerca a
profondità uno, si ordinano le mosse secondo quel risultato, si cerca a
profondità due partendo da quell’ordine, e così via. Il tempo speso nelle
iterazioni superficiali è ampiamente compensato dal risparmio in quelle
profonde.

`````

La {numref}`fig-alfabeta-pota` mostra la potatura dell’albero d’esempio mentre
avviene: si vede il momento in cui si spengono le due risposte alla seconda
mossa che non serve guardare.

```{figure} ../figures/alfabeta-pota.svg
:name: fig-alfabeta-pota
:alt: "Un albero a due livelli. In cima un pallino, chi muove per primo, che prende il massimo; sotto, tre pallini dell’avversario, che prendono il minimo; sotto ancora nove caselle con i numeri 3, 12, 8, poi 2, 4, 6, poi 14, 5, 2. Le caselle si scoprono da sinistra a destra. Scoperte le prime tre, il nodo sopra di esse segna 3, e in basso compare il 3 come guadagno già assicurato. Nel secondo gruppo si scopre soltanto il 2: le due caselle che restano e i loro rami diventano grigi e barrati, e il loro nodo segna «minore o uguale a 2», perché quel valore nessuno l’ha misurato fino in fondo. Il terzo gruppo si scopre tutto, 14, 5 e 2, e segna 2. Alla fine la radice segna 3, e la riga in basso conta sette foglie guardate su nove."
:width: 100%

La potatura mentre avviene. Le foglie si scoprono da sinistra a destra, e il
numero in basso è il valore migliore che chi muove per primo si è già
assicurato. Appena in un gruppo compare un valore inferiore a quel numero, il
resto del gruppo si spegne: non serve guardarlo, perché in quel gruppo la
scelta spetta all’avversario, che prenderà comunque il minimo.
```

Sul tris si può rifare lo stesso calcolo, sostituendo minimax con alfa-beta.

```python
guardate["alfabeta"] = 0


def alfabeta(t, tocca_a_me, alfa=-2, beta=2):
    fine = esito(t)
    if fine is not None:
        guardate["alfabeta"] += 1
        return fine
    if tocca_a_me:
        v = -2
        for i in range(9):
            if not t[i]:
                v = max(v, alfabeta(t[:i] + (1,) + t[i+1:], False, alfa, beta))
                alfa = max(alfa, v)
                if v >= beta:          # lui non mi lascerebbe mai arrivare qui
                    break
        return v
    v = 2
    for i in range(9):
        if not t[i]:
            v = min(v, alfabeta(t[:i] + (-1,) + t[i+1:], True, alfa, beta))
            beta = min(beta, v)
            if v <= alfa:              # io non sceglierei mai questo ramo
                break
    return v


print(f"esito con gioco perfetto: {alfabeta(vuota, True)}")
print(f"partite portate fino in fondo: {guardate['alfabeta']}")
print(f"rapporto: {guardate['minimax'] / guardate['alfabeta']:.1f} volte meno")
```

```text
esito con gioco perfetto: 0
partite portate fino in fondo: 7330
rapporto: 34.8 volte meno
```

[La risposta è la stessa, con un lavoro quasi trentacinque volte
minore]{.pt-matita}. Non si è rinunciato a niente, perché dei rami non guardati
si era dimostrato, senza esaminarli, che non potevano cambiare la conclusione.

Si tratta dello stesso tipo di risparmio che A\* ottiene con un’euristica
ammissibile, ed è il contrario di ciò che si ottiene quando alla risposta
esatta si sostituisce un giudizio approssimato sulla posizione.
È il contrario anche della {doc}`potatura dei pesi di una rete
</Efficienza/meno-pesi>`, che porta lo stesso nome: in quel caso si toglie
qualcosa che contribuiva poco al risultato, e qualcosa si perde.

L’effetto dell’ordine si può misurare sul tris: basta esaminare le caselle in
un ordine diverso, lasciando invariato il gioco.

```python
import random


def con_ordine(ordine):
    """Alfa-beta scandendo le caselle nell'ordine dato. Il risultato non
    cambia mai; cambia solo quanto lavoro serve per ottenerlo."""
    guardate = [0]

    def ab(t, tocca_a_me, alfa=-2, beta=2):
        fine = esito(t)
        if fine is not None:
            guardate[0] += 1
            return fine
        libere = [i for i in ordine if not t[i]]
        if tocca_a_me:
            v = -2
            for i in libere:
                v = max(v, ab(t[:i] + (1,) + t[i+1:], False, alfa, beta))
                alfa = max(alfa, v)
                if v >= beta:
                    break
            return v
        v = 2
        for i in libere:
            v = min(v, ab(t[:i] + (-1,) + t[i+1:], True, alfa, beta))
            beta = min(beta, v)
            if v <= alfa:
                break
        return v

    assert ab(vuota, True) == 0        # la risposta e' sempre la patta
    return guardate[0]


a_caso = []
for seme in range(20):
    mescolato = list(range(9))
    random.Random(seme).shuffle(mescolato)
    a_caso.append(con_ordine(mescolato))

ragionato = con_ordine([4,0,2,6,8,1,3,5,7])
print(f"in ordine di casella (quello di prima): {con_ordine(range(9)):6d}")
print(f"centro e angoli per primi:              {ragionato:6d}")
print(f"bordi per primi:                        {con_ordine([1,3,5,7,0,2,6,8,4]):6d}")
print(f"venti ordini a caso: da {min(a_caso)} a {max(a_caso)}, "
      f"e {sum(g < ragionato for g in a_caso)} su 20 batte il ragionato")
```

```text
in ordine di casella (quello di prima):   7330
centro e angoli per primi:                2893
bordi per primi:                         17002
venti ordini a caso: da 2603 a 13358, e 1 su 20 batte il ragionato
```

Il peggiore dei tre ordini richiede di guardare quasi sei volte più foglie del
migliore, sullo stesso gioco, con lo stesso algoritmo e con la stessa risposta
finale. L’ordine ragionato è vicino al migliore che si possa trovare per
tentativi: dei venti ordini estratti a caso, uno solo fa meglio. La ragione è
che mettere per primi il centro e gli angoli significa provare prima le caselle
che nel tris contano di più.

I programmi di scacchi applicano lo stesso principio in un altro modo: prima
della ricerca vera e propria ne eseguono una breve, di poche mosse, e ne usano
il risultato per decidere in quale ordine esaminare le mosse. Il risparmio
della potatura, quindi, non si stabilisce una volta per tutte: dipende
dall’ordine scelto, e va misurato su quell’ordine.

## Quando il fondo non si raggiunge

Nel tris la ricerca arriva alla fine della partita, dove il punteggio è già
scritto. Agli scacchi questo non accade: dopo dieci mosse per parte si è ancora
a metà partita, e in fondo all’albero esaminato non c’è nessun punteggio da
leggere.

Si fa allora quello che ha sempre fatto un giocatore umano: si guarda avanti
finché si può, poi ci si ferma e si dà un giudizio sulla posizione raggiunta,
senza giocarla fino in fondo. Il giudizio è dato da una **funzione di
valutazione** (*evaluation function*), che prende il posto del punteggio vero.
È in questo punto che la ricerca smette di essere esatta.

`````{tab} Elementare

A un giocatore esperto bastano cinque secondi per dire chi sta meglio a metà
partita. Conta i pezzi, sapendo che una torre vale più di un alfiere; guarda se
il re è al riparo o allo scoperto, se i pedoni si difendono a vicenda, chi
controlla le caselle centrali, da cui si raggiunge in fretta ogni punto della
scacchiera. Il suo resta comunque un giudizio, e due maestri davanti alla
stessa posizione dicono cose diverse.

Il programma fa lo stesso lavoro, con un foglietto di conti: assegna a ogni
pezzo un certo numero di punti, secondo quanto vale, aggiunge qualche punto se
il re è al sicuro e qualche punto per ogni casella centrale che controlla. La
somma è il suo voto sulla posizione. Poi guarda avanti quattro mosse, o sei, o
dieci; nelle posizioni in cui si ferma scrive quel voto invece di proseguire, e
ragiona all’indietro partendo da quei voti, non dai punteggi veri.

Un foglietto del genere deve essere compilato in un attimo, perché le posizioni
da giudicare sono milioni. A partita finita, poi, il voto deve coincidere con
il risultato: vinta o persa, senza sfumature. Infine, ci si può fidare del
foglietto solo se chi ottiene il voto più alto vince più spesso.

Il foglietto, però, presuppone che i contributi siano indipendenti: conta i
pezzi su una riga e i pedoni su un’altra, come se ciascun elemento valesse a
prescindere dagli altri. Un alfiere chiuso dietro i propri pedoni, ad esempio,
resta bloccato e in partita vale poco, ma sul foglietto vale quanto un alfiere
libero. Per quanto grossolana, l’ipotesi si accetta, perché un voto
approssimato che arriva subito è più utile di un voto esatto che non arriva
mai.

Oggi i programmi più forti non scrivono più il foglietto a mano: lo fanno
compilare a una piccola rete neurale che ha esaminato milioni di
posizioni e ha imparato che un alfiere chiuso vale poco. Il modo di guardare
avanti è rimasto lo stesso.

Negli scacchi basta che il foglietto metta le posizioni nell’ordine giusto,
dalla migliore alla peggiore. Nel backgammon non basta: lì sono i dadi a
decidere quali mosse sono possibili, e ogni tiro moltiplica le strade da
guardare. Nei punti in cui tocca ai dadi, il programma calcola la media dei
voti, pesando ciascun tiro secondo la sua probabilità.

La media, però, tiene conto delle distanze fra i voti, e non soltanto del loro
ordine. Supponiamo che i tiri possibili siano due, ugualmente probabili: una
mossa che porta a posizioni da 6 e da 6 batte una mossa che porta a 10 e a 1,
perché 6 supera 5,5. Se invece il foglietto desse i punti al quadrato, cosa che
non cambia l’ordine delle posizioni, le medie diventerebbero 36 contro 50,5, e
vincerebbe l’altra mossa.

Fermarsi sempre alla stessa distanza produce un difetto che si chiama **effetto
orizzonte** (*horizon effect*). Ad esempio, il mio alfiere è in trappola:
comunque io giochi, fra sei mosse l’avversario me lo prende. Io guardo avanti
otto mosse, vedo quella perdita, e il voto ne risente.

Allora do scacco al suo re con un pedone, cioè lo attacco, e lui è obbligato a
parare lo scacco: lo fa mangiandomi il pedone. Ogni scacco gli fa spendere una
mossa. Lo ripeto con tre pedoni, uno dopo l’altro, e la cattura dell’alfiere
slitta a sette mosse, poi a otto, poi a nove, oltre il mio orizzonte. Quando
guardo di nuovo, l’alfiere sembra salvo, e concludo che
sacrificare i pedoni sia un’ottima idea. In realtà il disastro è ancora lì,
appena oltre il punto in cui smetto di guardare, e in più ho perso i pedoni.

Ogni giocatore conosce un rimedio parziale: se nella posizione a cui arrivo i
pezzi si stanno ancora mangiando a vicenda, lì non mi fermo. Proseguo finché la
posizione non si calma, e solo allora compilo il foglietto. In questo modo
l’orizzonte si sposta dove fa meno danni, ma non scompare.

Che io muova prima il cavallo e poi l’alfiere, oppure prima l’alfiere e poi il
cavallo, la posizione sulla scacchiera è la stessa, e ricominciare da lì tutta
l’analisi sarebbe tempo sprecato. Per questo tengo da parte ogni posizione già
esaminata, insieme al voto che le avevo dato. Quando la stessa posizione si
ripresenta per un’altra strada riprendo quel voto, a patto che la prima volta,
da lì, avessi guardato avanti almeno quanto devo guardare adesso. Agli scacchi
questo accorgimento può bastare per arrivare, nello stesso tempo, fino al
doppio della profondità.

Il voto messo da parte, però, non dice per quale strada sono arrivato a quella
posizione, e la strada conta: se le mosse si ripetono, o se se ne giocano
troppe senza catture, il regolamento può dichiarare la partita patta.

Per alcune posizioni il programma non ricorre ad alcun giudizio. Le prime mosse
della partita le prende da un libro di aperture; nei finali con pochi pezzi
consulta una tabella che indica già, per ogni posizione, come finisce la
partita e qual è la mossa giusta. È come la tecnica nota del finale di re e
torre contro re, estesa a tutti i finali fino a sette pezzi.

`````

`````{tab} Superiore

Sostituiamo l’utilità terminale $u(s)$ con una valutazione $\mathrm{ev}(s)$, e
il test di terminazione con un **test di taglio** (*cutoff test*). Si ottiene
così il minimax euristico

$$
\mathrm{h\text{-}minimax}(s, k) =
\begin{cases}
\mathrm{ev}(s) & \text{se il taglio scatta in } (s,k),\\[2pt]
\max_a \mathrm{h\text{-}minimax}(\mathrm{ris}(s,a),\, k+1) & \text{se tocca a chi massimizza},\\[2pt]
\min_a \mathrm{h\text{-}minimax}(\mathrm{ris}(s,a),\, k+1) & \text{se tocca a chi minimizza},
\end{cases}
$$

dove $k$ conta i livelli già discesi lungo la ricorsione: vale zero alla radice
e aumenta di uno a ogni mossa giocata, e non va confuso con il $d$ della
profondità della soluzione. Il taglio scatta quando $k$ raggiunge il limite
fissato, oppure quando la posizione è comunque terminale.

Perché $\mathrm{ev}$ sia utile, deve concordare con $u$ sugli stati terminali,
essere calcolabile rapidamente ed essere correlata alla probabilità di
vittoria. Per decenni è stata quasi sempre una somma pesata di caratteristiche
della posizione, come il materiale, la struttura pedonale e la sicurezza del
re. Una somma pesata presuppone implicitamente che i contributi delle
caratteristiche siano indipendenti, e l’ipotesi è falsa (il valore di un
alfiere dipende dalla struttura pedonale), ma utile.

Dal 2020, invece, i più forti programmi di scacchi basati sulla ricerca
alfa-beta valutano le posizioni con una piccola rete neurale (NNUE), addestrata
su milioni di posizioni e progettata per aggiornarsi rapidamente a ogni mossa.
La ricerca è rimasta la stessa, mentre la valutazione viene appresa.

Nei giochi con una componente di caso, come il backgammon, i dadi decidono
quali mosse sono possibili. Fra i livelli dei due giocatori si inseriscono
allora i **nodi di caso** (*chance nodes*), nei quali la ricorsione prende il
valore atteso: $\mathrm{expectiminimax}(s) =
\sum_{e} P(e)\, \mathrm{expectiminimax}(\mathrm{ris}(s,e))$, dove $e$ varia
sugli esiti possibili del caso e $P(e)$ è la loro probabilità. Nei livelli dei
giocatori restano il massimo e il minimo.

Il costo sale a $O(b^m n^m)$, dove $n$ è il numero di esiti distinti del caso,
e la valutazione deve soddisfare una condizione più forte. Senza caso, infatti,
conta solo l’ordine dei valori di $\mathrm{ev}$, e una trasformazione monotona
non cambia la mossa scelta. Con il caso si calcolano medie, le
distanze fra i valori contano, e $\mathrm{ev}$ deve essere una trasformazione
affine positiva della probabilità di vittoria {cite}`russell2020artificial`.

Dove si può consultare un risultato già noto, non servono né la ricerca né la
valutazione. Le aperture si giocano seguendo un libro, e i finali consultando
una tabella costruita con l’**analisi retrograda** (*retrograde analysis*).
Questo metodo, che risale a Bellman (1965), parte dalle posizioni finali,
procede all’indietro e registra in una tabella il valore e la mossa migliore di
ogni posizione. Thompson e Stiller lo hanno applicato a tutti i finali fino a
cinque pezzi, e dal 2012 le tabelle arrivano a sette pezzi, per un totale di
140 terabyte. Stiller trovò anche un finale in cui il matto forzato richiede
262 mosse, più delle cinquanta che il regolamento consente senza catture né
mosse di pedone {cite}`russell2020artificial`.

Nei programmi reali la teoria si complica in due punti:

- **l’effetto orizzonte**, cioè la tendenza a preferire mosse che rimandano un
  danno inevitabile oltre la profondità di taglio, accettando in cambio un
  danno minore ma reale {cite}`russell2020artificial`. I rimedi sono due, e
  nessuno dei due lo elimina. La **ricerca di quiescenza** (*quiescence
  search*), nelle posizioni «agitate» (catture in corso, scacchi), continua a
  scendere oltre il taglio finché la posizione non si stabilizza. Le
  **estensioni singolari** (*singular extensions*) prolungano la ricerca lungo
  una mossa nettamente migliore di tutte le altre, in modo che le mosse
  dilatorie non riescano a spingere il danno oltre l’orizzonte;
- **le trasposizioni** (*transpositions*). L’albero generato dall’algoritmo
  tratta come nuovi degli stati che sono in realtà lo stesso stato, raggiunto
  con un ordine diverso delle mosse. Il lavoro ripetuto si elimina con una
  **tabella delle trasposizioni** (*transposition table*), che registra le
  posizioni già valutate ed è indicizzata sulla posizione; agli scacchi può
  arrivare a raddoppiare la profondità raggiungibile a parità di tempo
  {cite}`russell2020artificial`. Con alfa-beta, però, ogni voce della tabella
  deve registrare anche la profondità a cui il valore è stato calcolato e il
  suo tipo: esatto, oppure soltanto un limite inferiore o superiore, perché un
  taglio restituisce un limite e non il valore (è l’invariante di Knuth e
  Moore). Una voce si riusa solo se la profondità basta e se il tipo permette
  di decidere rispetto alla finestra corrente. E la tabella ignora la storia
  della partita: la stessa posizione, raggiunta per strade diverse, può
  avere esiti diversi a causa delle ripetizioni e della regola delle cinquanta
  mosse. Con le trasposizioni l’albero di ricerca torna a essere il grafo degli
  stati da cui era stato ricavato.

`````

[Messe a confronto, la potatura e la funzione di valutazione sono di natura
opposta]{.pt-matita}. La potatura esclude rami di cui si è dimostrato che non
possono cambiare la risposta, e la lascia intatta. La funzione di
valutazione, invece, sostituisce la risposta vera con un giudizio, e da questa
sostituzione deriva l’effetto orizzonte. L’effetto colpisce ogni ricerca che si
ferma a una profondità fissa, per quanto ben programmata, perché nasce dal
taglio stesso.

## Quando il giudizio è esatto: il Nim

L’effetto orizzonte ha un’unica origine: la funzione di valutazione è una
stima, e la ricerca si ferma proprio nei punti in cui deve fidarsi di essa.
Esistono però giochi in cui il giudizio sulla posizione si può scrivere in
forma esatta. In questi giochi non c’è niente da guardare oltre, e basta
scegliere, fra le proprie mosse, quella che lascia all’avversario una posizione
perdente.

L’esempio classico è il **Nim**. Sul tavolo ci sono alcuni mucchi di oggetti; a
ogni turno il giocatore che muove sceglie un mucchio e ne toglie quanti oggetti
vuole, almeno uno e al più l’intero mucchio, e chi prende l’ultimo oggetto
vince. Nel 1901 il matematico americano Charles Bouton ne pubblicò la teoria
completa e gli diede il nome con cui lo conosciamo {cite}`bouton1901nim`.

La teoria considera soltanto quanti oggetti contiene ciascun mucchio, cioè la
sua *dimensione*. Le dimensioni dei mucchi si scrivono in binario, e se ne
calcola colonna per colonna lo XOR, l’«o esclusivo» della {doc}`sezione sul
percettrone </RetiNeurali/percettrone>`. Se il risultato è zero, chi deve
muovere perde contro un avversario che non sbaglia; altrimenti vince.

`````{tab} Elementare

Sul tavolo ci sono tre mucchi di fiammiferi, da 3, da 5 e da 8. Il metodo di
Bouton si basa su un modo di contare: ogni mucchio si divide in pacchetti da 1,
da 2, da 4 e da 8, con al più un pacchetto per ciascuna misura. Il 3 è 2 + 1, il
5 è 4 + 1, l’8 è un solo pacchetto da 8. Questa scomposizione è unica, ed è la
scrittura in binario: ogni cifra dice se il pacchetto di quella misura c’è
oppure no, e scrivendo i numeri uno sotto l’altro ogni colonna corrisponde a
una misura.

Poi si contano i pacchetti misura per misura. Quelli da 1 sono due (nel 3 e nel
5), mentre da 2, da 4 e da 8 ce n’è uno per misura. Una posizione si dice *in
pari* quando ogni misura compare un numero pari di volte, e questa non lo è:
restano spaiati il 2, il 4 e l’8. Controllare colonna per colonna se il
conteggio è pari o dispari è esattamente ciò che fa lo XOR.

La strategia vincente si riduce allora a una regola sola: lascia sempre il
tavolo in pari. Per farlo si guarda il pacchetto spaiato più grande, qui quello
da 8, e si sceglie un mucchio che lo contiene (qui l’unico è il mucchio da 8).
Quel mucchio si ricompone passando in rassegna le misure spaiate: gli si
tolgono quelle che contiene e gli si aggiungono quelle che non contiene.

Il mucchio da 8, quindi, perde il pacchetto da 8 e riceve quelli da 4 e da 2,
cioè diventa un mucchio da 6. Si tolgono due fiammiferi, e sul tavolo restano
3, 5 e 6, cioè 2 + 1, 4 + 1 e 4 + 2: ogni misura compare due volte.

Questa mossa si può fare sempre. Il mucchio scelto perde infatti il pacchetto
spaiato più grande e riceve soltanto pacchetti più piccoli, che tutti insieme
non bastano a pareggiarlo: 4 + 2 + 1 fa 7, meno di 8. Il mucchio
diminuisce, e togliere fiammiferi è una mossa ammessa dalle regole.

L’avversario, davanti a un tavolo in pari, non può fare lo stesso. Qualunque
cosa tolga, modifica un solo mucchio, e quel mucchio cambia dimensione, quindi
cambia almeno un pacchetto: una misura che c’era scompare, oppure ne compare
una che non c’era. Negli altri mucchi quella misura è rimasta com’era, e il
suo conteggio complessivo cambia di uno: da pari diventa dispari. A quel
punto tocca di nuovo a me, e rimetto il tavolo in pari.

Il tavolo vuoto è in pari, perché ogni misura vi compare zero volte e zero è un
numero pari. Poiché sono sempre io a lasciare il tavolo in pari, sono anche io
a prendere l’ultimo fiammifero.

[Per giocare così non serve immaginare nemmeno una risposta dell’avversario:
basta un’occhiata alla posizione]{.pt-matita}. Il giudizio che ne risulta non
sbaglia mai, e dove il giudizio non sbaglia non c’è nessun orizzonte oltre il
quale possa nascondersi un disastro.

Tutto questo vale con la regola descritta, in cui chi prende l’ultimo
fiammifero vince. Qualcuno gioca con la regola opposta, in cui chi prende
l’ultimo fiammifero perde: il metodo resta lo stesso, e cambia soltanto nelle
posizioni in cui restano solo mucchi da un fiammifero. In quelle posizioni
conviene lasciare all’avversario un numero dispari di mucchi.

`````

`````{tab} Superiore

Una posizione del Nim è una $r$-upla di interi non negativi
$(x_1, \dots, x_r)$, e una mossa sostituisce un solo $x_i$ con un
$x_i' < x_i$. Il gioco è finito, perché la somma delle dimensioni dei mucchi
diminuisce a ogni mossa, e si gioca in *convenzione normale* (*normal play*):
perde chi non ha mosse disponibili, cioè chi si trova davanti a una posizione
di soli zeri.

Le posizioni si dividono allora in due classi, definite per induzione a partire
dal fondo. Una posizione è P (vince il giocatore *precedente*, cioè quello che
l’ha lasciata) se tutte le sue mosse portano a posizioni N; è N (vince il
giocatore che muove, il *next*) se almeno una mossa porta a una posizione P. In
altri termini, si tratta di minimax con utilità $\pm 1$, espresso per classi
invece che per valori.

Sia $t = x_1 \oplus x_2 \oplus \cdots \oplus x_r$ la *somma di Nim*, cioè lo
XOR bit a bit delle dimensioni dei mucchi. Il teorema di Bouton
{cite}`bouton1901nim` afferma che la posizione è P se e solo se $t = 0$, e la
dimostrazione verifica le tre proprietà che caratterizzano le posizioni P:

1. la posizione terminale $(0, \dots, 0)$ ha $t = 0$;
2. da $t = 0$ ogni mossa porta a $t' \neq 0$: sostituendo $x_i$ con $x_i'$ la
   somma diventa $t' = t \oplus x_i \oplus x_i'$, e $x_i \oplus x_i' \neq 0$
   perché $x_i' \neq x_i$;
3. da $t \neq 0$ esiste una mossa che porta a $t' = 0$. Sia $2^j$ il bit più
   alto di $t$: almeno un $x_i$ ha acceso il bit $j$, altrimenti nella colonna
   $j$ gli uni sarebbero in numero pari. Il valore $x_i' = x_i \oplus t$ spegne
   il bit $j$ di $x_i$ e lascia invariati i bit più alti, quindi $x_i' < x_i$ e
   la mossa è legale; e $t' = t \oplus x_i \oplus x_i' = t \oplus t = 0$.

Per induzione sulla somma delle dimensioni dei mucchi, le posizioni con
$t = 0$ sono esattamente le posizioni P.

Dal punto di vista della ricerca, il test $t \neq 0$ è una funzione di
valutazione *esatta*: in ogni stato dice ciò che direbbe minimax, cioè se vince
chi muove, senza visitare alcun nodo. [Con una valutazione esatta basta una
ricerca a profondità uno]{.pt-matita}: si provano le $\sum_i x_i$ mosse e se ne
sceglie una che porta a $t' = 0$, e l’effetto orizzonte non può manifestarsi.

Nel Nim si può fare anche di meglio, perché la dimostrazione costruisce
direttamente la mossa (il bit più alto di $t$, un mucchio che lo ha acceso,
$x_i \oplus t$) con $O(r \log \max_i x_i)$ operazioni sui bit, mentre una
visita dell’albero dovrebbe attraversare $\prod_i (x_i + 1)$ stati distinti,
e molti più nodi.

Il teorema vale nella convenzione normale. Nella variante *misère*, in cui chi
prende l’ultimo oggetto perde, la classificazione cambia soltanto nelle
posizioni in cui ogni mucchio contiene al più un oggetto: fra queste è P la
posizione con un numero dispari di mucchi da uno, e non più quella con un
numero pari.

`````

Il calcolo applica minimax a tutte le posizioni piccole e ne confronta il
risultato con la regola di Bouton; poi misura, su un caso solo, quanto lavoro
la regola fa risparmiare.

```python
from functools import lru_cache
from itertools import product


def xor(taglie):
    """La somma di Nim: lo XOR delle taglie, colonna binaria per colonna."""
    t = 0
    for x in taglie:
        t ^= x
    return t


@lru_cache(maxsize=None)
def vince_chi_muove(mucchi):
    """Minimax: vince chi ha una mossa che lascia l'altro in una posizione
    perdente."""
    for i, x in enumerate(mucchi):
        for resto in range(x):          # dal mucchio i si lasciano `resto`
            dopo = tuple(sorted(mucchi[:i] + (resto,) + mucchi[i + 1:]))
            if not vince_chi_muove(dopo):
                return True
    return False                        # senza mosse, o con tutte perdenti


posizioni = sorted({tuple(sorted(p)) for p in product(range(8), repeat=3)})
concordano = all(vince_chi_muove(p) == (xor(p) != 0) for p in posizioni)
print(f"{len(posizioni)} posizioni con tre mucchi fino a 7 oggetti: "
      f"lo XOR concorda con minimax in tutte: {concordano}")


def mossa_di_bouton(mucchi):
    """Il mucchio e quanti oggetti togliere perché lo XOR torni a zero."""
    t = xor(mucchi)
    for i, x in enumerate(mucchi):
        if x ^ t < x:                   # ha acceso il bit più alto di t
            return i, x - (x ^ t)
    return None                         # t = 0: nessuna mossa lo rimette


@lru_cache(maxsize=None)
def partite(mucchi):
    """Le partite diverse da qui alla fine, cioè le foglie che minimax
    visiterebbe senza potatura e senza memoria."""
    if not any(mucchi):
        return 1
    return sum(partite(tuple(sorted(mucchi[:i] + (r,) + mucchi[i + 1:])))
               for i, x in enumerate(mucchi) for r in range(x))


p = (3, 5, 8)
i, quanti = mossa_di_bouton(p)
dopo = p[:i] + (p[i] - quanti,) + p[i + 1:]
print(f"{p}: XOR {xor(p)}; si tolgono {quanti} oggetti dal mucchio "
      f"da {p[i]}, resta {dopo} con XOR {xor(dopo)}")
print(f"partite diverse da {p} alla fine: {partite(p)}")
```

```text
120 posizioni con tre mucchi fino a 7 oggetti: lo XOR concorda con minimax in tutte: True
(3, 5, 8): XOR 14; si tolgono 2 oggetti dal mucchio da 8, resta (3, 5, 6) con XOR 0
partite diverse da (3, 5, 8) alla fine: 51823082
```

Sulle centoventi posizioni con tre mucchi fino a sette oggetti la regola e
minimax danno lo stesso verdetto. Fuori da quell’insieme, nella posizione
(3, 5, 8), la regola trova la mossa in un solo passo: togliere due oggetti dal
mucchio da otto, lasciando (3, 5, 6), con XOR zero. Senza la regola, l’albero
che minimax dovrebbe attraversare senza tagli e senza memoria contiene più di
cinquantuno milioni di partite diverse, contro le duecentocinquantacinquemila
del tris, anche se sul tavolo ci sono soltanto sedici oggetti.

## Ogni gioco imparziale è un mucchio di Nim

Il Nim sembra un caso fortunato, un gioco con un metodo tutto suo. Supponiamo
invece che un’intera famiglia di giochi si comporti come il Nim: allora un
tavolo con dieci mucchi di uno stesso gioco si potrebbe giudicare con una
manciata di numeri e uno XOR, benché le sue posizioni diverse siano centinaia
di migliaia.
Un teorema dimostrato in modo indipendente da Roland Sprague nel 1935-36 e da
Patrick Grundy nel 1939 afferma che è proprio così: ogni gioco di quella
famiglia si comporta, posizione per posizione, come un mucchio di Nim di
dimensione calcolabile
{cite}`sprague1936mathematische,grundy1939mathematics`.

Si tratta della famiglia dei giochi **imparziali** (*impartial games*), nei
quali le mosse possibili dipendono dalla posizione e non da chi deve muovere,
ogni partita termina e chi resta senza mosse perde. La dimensione del mucchio
di Nim equivalente si chiama **numero di Grundy** della posizione, e si calcola
a partire dal fondo con una regola sola: è il più piccolo numero che manca fra
i numeri di Grundy delle posizioni raggiungibili con una mossa (in inglese
*minimum excludant*, abbreviato in mex).

`````{tab} Elementare

Prendiamo un altro gioco: c’è un mucchio solo, e a ogni turno se ne tolgono
uno, due o tre fiammiferi, non di più. A ogni possibile dimensione del mucchio
si attacca un’etichetta, che è il suo numero di Grundy, e la regola per
scriverla è una sola: si guardano le etichette delle dimensioni a cui si può
arrivare con una mossa, e si prende il numero più piccolo che manca fra loro.

Dal mucchio vuoto non si può andare da nessuna parte, e la sua etichetta è 0.
Da 1 si va solo a 0, quindi il più piccolo numero che manca è 1. Da 2 si va a 1
e a 0, e l’etichetta è 2; da 3 si va a 2, 1 e 0, e l’etichetta è 3. Da 4 si va
a 3, 2 e 1, e fra le etichette di queste destinazioni manca lo 0: l’etichetta
del 4 è 0. Da qui in poi la sequenza si ripete: 1, 2, 3, 0, 1, 2, 3, 0.

L’etichetta 0 vuol dire che chi deve muovere perde. Prova con quattro
fiammiferi: qualunque quantità tu tolga, uno, due o tre, l’avversario prende
quelli che restano e vince. In generale, da una posizione con etichetta 0 non
si arriva mai a un’altra posizione con etichetta 0, perché altrimenti lo 0 non
mancherebbe, e da un’etichetta diversa da 0 c’è sempre una mossa che porta a
uno 0. È lo stesso schema del tavolo in pari: chi si trova in una di queste
posizioni può soltanto uscirne, e l’avversario ve lo riporta.

Per uno, due e tre fiammiferi l’etichetta coincide con il numero di
fiammiferi; dal quattro in poi non coincide più, ed è da lì che si capisce che
cosa l’etichetta significa. Il mucchio da sei, ad esempio, ha etichetta 2, e si
comporta in tutto come un mucchio di Nim da due.

Da un mucchio di Nim da due si può andare a uno o a zero, ma non si può restare
a due. Dal mucchio da sei si va al cinque, al quattro e al tre, che hanno
etichetta 1, 0 e 3: ci sono l’1 e lo 0, come nel Nim da due, e il 2 manca, come
nel Nim da due. In più c’è il 3, cioè una mossa verso un’etichetta più alta,
che il Nim da due non ha; questa salita, però, non serve a niente, perché dal
tre l’avversario toglie un fiammifero e riporta il mucchio a due, che ha di
nuovo etichetta 2.

Le etichette servono quando sullo stesso tavolo si gioca con più giochi
insieme, e a ogni turno si muove in uno solo, a scelta. Metti accanto al
mucchio «togli uno, due o tre» da sei fiammiferi un mucchio di Nim da due: le
etichette sono 2 e 2, cioè un solo pacchetto ciascuna, della stessa misura, e i
due pacchetti fanno coppia. Il tavolo è in pari, e chi deve muovere perde. Per
saperlo non c’è stato bisogno di guardare nemmeno una mossa.

Le etichette si scrivono una volta sola, una per ogni dimensione del mucchio, e
da quel momento qualunque tavolo composto da quei mucchi si giudica con i
pacchetti, senza esplorare tutte le combinazioni. Su un mucchio da solo, però,
scrivere l’etichetta richiede lo stesso lavoro che guardare tutte le sue
mosse: il risparmio si ottiene quando i mucchi sono tanti.

Il metodo non funziona per il tris. Le etichette si scrivono guardando dove si
può andare con una mossa, e nel tris questo dipende da chi muove. Le caselle
libere sono le stesse per entrambi, ma uno ci mette una croce e l’altro un
cerchio: un’etichetta sola non può indicare insieme dove porta una mossa
dell’uno e dove porta una mossa dell’altro. Nel tris, poi, non perde chi
resta senza mosse: si vince allineando tre segni, e la partita può finire in
parità. Per il tris resta l’albero.

`````

`````{tab} Superiore

Un gioco si dice imparziale se l’insieme delle mosse $\mathcal{A}(s)$ dipende
solo dallo stato $s$ e non dal giocatore che muove; si suppone inoltre che sia
finito (ogni partita termina) e che sia giocato in convenzione normale. Il
numero di Grundy di uno stato è definito per induzione a partire dal fondo:

$$
g(s) = \operatorname{mex}\,\{\, g(\mathrm{ris}(s,a)) : a \in \mathcal{A}(s) \,\},
$$

dove $\operatorname{mex} S$ (*minimum excludant*) è il più piccolo intero non
negativo che non appartiene a $S$; negli stati terminali $\mathcal{A}(s)$ è
vuoto e $g(s) = 0$. Dalla definizione seguono tre fatti.

- $g(s) = 0$ se e solo se $s$ è una posizione P. Infatti da $g = 0$ nessuna
  mossa porta a $g = 0$, da $g \neq 0$ almeno una mossa vi porta (lo $0$ è fra
  i valori raggiunti), e la posizione terminale ha $g = 0$: sono le tre
  proprietà del teorema di Bouton.
- Uno stato con $g(s) = n$ è equivalente al mucchio di Nim da $n$, che si
  indica con $*n$: in qualunque somma lo si può sostituire con $*n$ senza
  cambiare chi vince. L’idea della dimostrazione si basa su due proprietà. Da
  un lato le mosse di $s$ raggiungono ogni valore $0, \dots, n-1$ e nessuna
  raggiunge $n$, come quelle di $*n$; dall’altro le mosse verso valori maggiori
  di $n$ sono *reversibili*: da uno stato $s'$ con $g(s') > n$ l’avversario ha
  una mossa verso uno stato di valore $n$, perché il mex di $s'$ supera $n$, e
  quindi $n$ sta fra i suoi valori raggiunti.
- Nella *somma disgiuntiva* $G + H$ (*disjunctive sum*) a ogni turno si muove
  in esattamente una delle due componenti, e vale $g(G + H) = g(G) \oplus g(H)$:
  è il teorema di Sprague-Grundy
  {cite}`sprague1936mathematische,grundy1939mathematics`. Il Nim con $r$ mucchi
  è la somma di $r$ mucchi singoli, e la regola di Bouton ne è il caso
  particolare.

Nel gioco della sottrazione con mosse $\{1, 2, 3\}$, ad esempio, la ricorsione
dà $g(n) = n \bmod 4$; con mosse $\{1, \dots, q\}$ dà in generale
$n \bmod (q + 1)$.

Calcolare $g$ su una componente equivale a visitarne il grafo degli stati, come
farebbe minimax con una tabella delle trasposizioni. Su un gioco che non si
scompone in parti indipendenti, quindi, il teorema non fa risparmiare nulla.

Il risparmio si ottiene nelle somme. Con $r$ componenti da $N$ stati ciascuna,
lo spazio degli stati della somma ha $N^r$ elementi; se le componenti sono
copie dello stesso gioco e l’ordine non conta, gli stati davvero diversi sono
$\binom{N+r-1}{r}$, che resta comunque un polinomio di grado $N - 1$ in $r$. I
numeri di Grundy da calcolare, invece, sono al più $rN$, e appena $N$ per copie
dello stesso gioco, qualunque sia $r$; lo XOR ricompone poi il valore della
somma.

Il teorema non vale per i giochi *partigiani* (*partisan games*), nei quali
$\mathcal{A}(s)$ dipende da chi muove: il tris, gli scacchi, il go. Quando un
gioco partigiano si scompone in somme, come Hackenbush o Domineering, esiste
ancora una teoria, quella di Conway, sistematizzata in *Winning Ways*
{cite}`berlekamp1982winning`; i valori, però, non sono più soltanto mucchi di
Nim, e non si compongono con lo XOR. Il tris e gli scacchi non si scompongono,
e al tris manca anche la convenzione normale, perché la partita finisce con un
allineamento o in parità, e non quando le mosse si esauriscono. Per questi
giochi resta l’albero.

`````

Il calcolo costruisce la sequenza dei numeri di Grundy con la regola del mex,
una dimensione dopo l’altra. Poi affianca un mucchio «togli 1, 2 o 3» a un
mucchio di Nim e confronta lo XOR dei due numeri con il risultato di minimax
sulla coppia; infine conta le posizioni di un tavolo con dieci mucchi.

```python
from math import comb


def mex(valori):
    """Il più piccolo intero non negativo che non compare fra i valori."""
    n = 0
    while n in valori:
        n += 1
    return n


MOSSE = (1, 2, 3)                       # quanti se ne possono togliere
grundy = []
for n in range(13):
    grundy.append(mex({grundy[n - k] for k in MOSSE if n - k >= 0}))
print("numeri di Grundy di «togli 1, 2 o 3», taglie da 0 a 12:", grundy)


@lru_cache(maxsize=None)
def vince_affiancati(n, m):
    """Minimax su due giochi affiancati: un mucchio «togli 1, 2 o 3» da n e
    un mucchio di Nim da m. A ogni turno si muove in uno solo dei due."""
    dopo = [(n - k, m) for k in MOSSE if n - k >= 0]
    dopo += [(n, r) for r in range(m)]
    return any(not vince_affiancati(*d) for d in dopo)


concordano = all(vince_affiancati(n, m) == (grundy[n] ^ m != 0)
                 for n in range(13) for m in range(13))
print(f"{13 * 13} coppie: lo XOR dei numeri di Grundy concorda con minimax "
      f"in tutte: {concordano}")
print(f"mucchio da 6 accanto a Nim da 2: numeri {grundy[6]} e 2, "
      f"XOR {grundy[6] ^ 2}, vince chi muove: {vince_affiancati(6, 2)}")
print(f"dieci mucchi «togli 1, 2 o 3» fino a 12: {13 ** 10} configurazioni,")
print(f"  {comb(13 + 10 - 1, 10)} se l'ordine dei mucchi non conta, "
      f"e {len(grundy)} numeri di Grundy da calcolare")
```

```text
numeri di Grundy di «togli 1, 2 o 3», taglie da 0 a 12: [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0]
169 coppie: lo XOR dei numeri di Grundy concorda con minimax in tutte: True
mucchio da 6 accanto a Nim da 2: numeri 2 e 2, XOR 0, vince chi muove: False
dieci mucchi «togli 1, 2 o 3» fino a 12: 137858491849 configurazioni,
  646646 se l'ordine dei mucchi non conta, e 13 numeri di Grundy da calcolare
```

La sequenza ripete 0, 1, 2, 3, e su tutte le centosessantanove coppie lo XOR
dei due numeri indica chi vince, esattamente come minimax. Il mucchio da sei e
il mucchio di Nim da due hanno lo stesso numero di Grundy, lo XOR è zero e
chi muove perde.

Il conteggio finale mostra il guadagno che viene dalla somma. Dieci mucchi
dello stesso gioco formano più di centotrentasette miliardi di configurazioni,
che scendono a seicentoquarantaseimila se non si distingue l’ordine dei
mucchi (lo fa già `vince_chi_muove`, che li ordina prima di esaminarli).
Questo numero, però, cresce con il numero dei mucchi, mentre [per
giudicare tutte le posizioni bastano tredici numeri e uno XOR]{.pt-matita}, che
i mucchi siano dieci o cento.

Il tris e gli scacchi restano fuori da questa famiglia, e per loro valgono
ancora l’albero, la potatura e la funzione di valutazione, con il suo effetto
orizzonte.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Quando si gioca contro un avversario, metà delle mosse le sceglie lui, e le
  sceglie per danneggiarci. Il valore di una posizione non è il numero più
  alto che si vede sotto di essa, ma il risultato che si ottiene supponendo che
  da lì in poi entrambi i giocatori giochino bene.
- Il calcolo si chiama minimax e si fa all’indietro, dalle foglie alla radice,
  alternando «prendi il massimo», dove tocca a me, e «prendi il minimo», dove
  tocca a lui.
- La potatura, per esteso potatura alfa-beta, nasce dalla frase «questa strada
  è già peggiore della migliore che ho trovato, quindi non la guardo nemmeno».
  Non è un’approssimazione: la risposta resta la stessa, e sul tris richiede un
  lavoro quasi trentacinque volte minore.
- Quanto si riesce a potare dipende dall’ordine in cui si guardano le mosse: se
  la migliore viene guardata per prima si scarta quasi tutto, se viene guardata
  per ultima quasi niente.
- Nelle partite reali la fine non si raggiunge, quindi ci si ferma a una certa
  profondità e si giudica la posizione con un foglietto di conti, che si chiama
  funzione di valutazione. Il giudizio introduce errori, e il più noto è
  l’effetto orizzonte: il disastro che sta appena oltre l’ultima mossa guardata
  non si vede, e può sembrare conveniente spingerlo più in là sacrificando
  qualcosa. Un rimedio è non fermarsi dove i pezzi si stanno ancora mangiando:
  l’orizzonte si sposta dove fa meno danni, ma non scompare.
- Nel Nim il giudizio è esatto. Si scompongono i mucchi in pacchetti da 1, 2,
  4, 8: se ogni misura compare un numero pari di volte il tavolo è in pari, e
  chi deve muovere perde; chi lascia sempre il tavolo in pari vince senza
  bisogno di guardare avanti.
- Si comporta come un mucchio di Nim ogni gioco in cui le mosse non dipendono
  da chi le fa, ogni partita finisce e perde chi resta senza mosse.
  L’etichetta che dice quale mucchio, il numero di Grundy, si scrive partendo
  dalla fine: è il numero più piccolo che manca fra le etichette delle
  posizioni raggiungibili. Il risparmio arriva quando i mucchi sono tanti; nel
  tris, dove le mosse dipendono da chi muove, il metodo non vale.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Minimax definisce il valore di uno stato per ricorsione, alternando massimo e
  minimo, e dato l’albero completo restituisce il valore esatto. Il suo costo è
  $O(b^m)$, cioè è impraticabile su un gioco reale.
- Alfa-beta {cite}`knuth1975analysis` trasporta lungo il cammino i due limiti
  $\alpha$ e $\beta$ e taglia i rami che non possono influire sul risultato.
  Alla radice restituisce lo stesso valore di minimax. Nel caso migliore
  esamina $b^{\lfloor m/2 \rfloor} + b^{\lceil m/2 \rceil} - 1$ foglie, cioè ha
  fattore di ramificazione effettivo $\sqrt{b}$ (agli scacchi 6 invece di 35,
  ossia il doppio della profondità a parità di tempo); con ordinamento casuale e
  $b$ moderati, circa $O(b^{3m/4})$. I programmi reali aggiungono la potatura
  in avanti, che può sbagliare, e portano il fattore effettivo sotto 3.
- L’ordinamento delle mosse fa quindi parte dell’algoritmo: le tecniche
  classiche sono le killer move e l’approfondimento iterativo usato per
  ordinare.
- Quando le foglie non sono raggiungibili, si sostituisce $u$ con una funzione
  di valutazione e il test di terminazione con un test di taglio. A questo
  punto la ricerca smette di essere esatta, e compare l’effetto orizzonte, che
  la ricerca di quiescenza e le estensioni singolari attenuano senza
  eliminarlo. Per decenni la valutazione è stata una somma pesata scritta a
  mano; agli scacchi, dal 2020, viene appresa. Dove è possibile, al suo posto
  si consulta un libro d’aperture o una tabella dei finali.
- Le trasposizioni riportano l’albero al grafo da cui era stato ricavato: agli
  scacchi una tabella delle trasposizioni può raddoppiare la profondità
  raggiungibile {cite}`russell2020artificial`, purché ogni voce registri anche
  la profondità del calcolo e il tipo del valore (esatto, o soltanto un
  limite).
- Nel Nim la posizione è P se e solo se $x_1 \oplus \cdots \oplus x_r = 0$
  {cite}`bouton1901nim`: il test è una funzione di valutazione esatta, con la
  quale basta una ricerca a profondità uno.
- Per un gioco imparziale, finito e in convenzione normale si pone
  $g(s) = \operatorname{mex}\{g(\mathrm{ris}(s,a)) : a \in \mathcal{A}(s)\}$;
  allora $g = 0$ esattamente sulle posizioni P, e
  $g(G + H) = g(G) \oplus g(H)$ (Sprague-Grundy). Il risparmio si ottiene nelle
  somme, non nella singola componente, e il teorema non vale per i giochi
  partigiani.
```

`````

Il tris, gli scacchi e il Nim offrono alla ricerca regole esatte, un test di
fine partita e una valutazione, almeno approssimata. Nei problemi del mondo
reale non è sempre così.
