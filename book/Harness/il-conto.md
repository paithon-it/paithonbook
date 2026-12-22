---
titolo_ricerca: "Costo degli agenti: token, cache e attesa"
descrizione: "Quanto costa un compito affidato a un agente: il conto in token,
  la cache del prefisso, il contro-costo di ogni risparmio e il tempo di
  attesa."
---
# Il conto di un compito: token, cache e attesa

Nel 2024 si confrontavano su HumanEval agenti sempre più elaborati. HumanEval
è la raccolta di 164 problemi di programmazione che il {doc}`loop engineering
</IngegneriaLLM/loop-engineering>` ha usato come esempio di controllo
automatico. Uno degli agenti esplorava un albero di tentativi; un altro, prima
di riprovare, scriveva una critica dei propri errori; un terzo seguiva
l'esecuzione del programma un pezzo alla volta, per individuare il punto in cui
sbagliava. Sayash Kapoor, Benedikt Stroebl, Zachary Siegel, Nitya Nadgir e
Arvind Narayanan li hanno confrontati con la cosa più semplice che si possa
fare con un modello: porgli di nuovo la stessa domanda.

Una delle loro strategie di base chiama GPT-4 fino a cinque volte e si ferma
non appena il programma supera i test d'esempio del problema. Dal secondo
tentativo in poi alza la temperatura (la disponibilità del modello a scegliere
parole meno probabili), prima da zero a 0,3 e poi a 0,5, in modo che un nuovo
tentativo non ripeta il precedente. Ogni sistema è stato eseguito
cinque volte su tutti i problemi, e accanto alla quota di problemi risolti gli
autori hanno indicato quanto era costato {cite}`kapoor2024agents`.

La strategia che riprova risolveva il 93,2% dei problemi spendendo 2,45 dollari
per tutti e 164, ai prezzi dell'aprile 2024. Il migliore degli agenti, quello
che segue l'esecuzione (LDB, con GPT-4), arrivava al 93,3% con 6,36 dollari:
guadagnava un decimo di punto, meno di quanto il risultato di ciascun sistema
variasse da un'esecuzione all'altra, e spendeva più del doppio. LATS, l'agente
che esplora l'albero, si fermava all’88,0% con 134,50 dollari,
cinquantacinque volte la spesa della strategia che riprova; Reflexion,
l'agente che scrive la critica, arrivava all’87,8% con 3,90 dollari.

Un'altra strategia di base partiva da un modello piccolo e passava a modelli
via via più grandi, fino a GPT-4, finché il programma non superava i test:
risolveva l’85,0% dei problemi con 27 centesimi. Se si riportano questi sistemi
su due assi, il costo e la quota di problemi risolti, si ottiene un **fronte di
Pareto** (*Pareto front*): l'insieme dei sistemi che nessun altro supera su
entrambi gli assi contemporaneamente. Sul fronte stanno la strategia che passa
a modelli più grandi, quella che riprova e LDB. LATS e Reflexion ne restano
fuori, perché la strategia che riprova risolve più problemi di entrambi e costa
meno.

Gli autori lasciano aperta la domanda se esplorare un albero, criticare i
propri errori e seguire l'esecuzione servano davvero, e concludono che [una
quota di problemi risolti, presentata da sola, non permette di distinguere
un'idea nuova da un modello chiamato più volte]{.pt-matita}.

Per un agente che lavora un'ora su un repository la domanda è la stessa, ed è
ancora più pressante. Il costo, infatti, è quello di un compito intero.
Comprende decine o centinaia di chiamate al modello, ciascuna delle quali
rilegge tutto il contesto accumulato fino a quel momento, e in più gli
strumenti, i tentativi falliti e i controlli.

L’{doc}`anatomia dell'harness <overview>` ha indicato la grandezza con cui
confrontare due harness: il costo per compito risolto $c(H)/s(H)$, cioè la
spesa media di un compito eseguito con l'harness $H$ divisa per la probabilità
che il compito riesca. Il {doc}`passaggio di consegne <passaggio-di-consegne>`
ha poi contato i token che una sessione rilegge, senza considerare né i prezzi
né la cache. A partire da questi due risultati, il costo di un compito diventa
una grandezza su cui si interviene progettando l'harness. Si scompone in
fattori, ammette degli sconti, ciascuno con il proprio contro-costo, e ha una
dimensione che il calcolo in token non misura: il tempo.

## Il conto come prodotto

La spesa per i token di un compito si può scrivere come un prodotto,

$$
c \;=\; \text{richieste} \times \frac{\text{passi}}{\text{richiesta}}
\times \frac{\text{token}}{\text{passo}} \times \frac{\text{prezzo}}{\text{token}},
$$

dove una richiesta è un messaggio dell'utente insieme al lavoro che l'agente
svolge prima di rispondere, e un passo è un'iterazione del ciclo (una chiamata
al modello e l'esecuzione di ciò che il modello chiede). I rapporti sono medie
calcolate fra totali, come il numero totale dei passi diviso per quello delle
richieste: nel prodotto i totali intermedi si semplificano, e il risultato è
esattamente la spesa. Ad esempio, tre richieste da dieci passi ciascuna, con
ventimila token letti a ogni passo, danno seicentomila token letti, da
moltiplicare per il loro prezzo medio. I fattori non sono indipendenti, perché
raggruppare più letture in un passo riduce il numero dei passi ma allunga
ciascuno di essi. Ciascun fattore, tuttavia, indica una leva su cui agire.

Il numero delle richieste pesa più di quanto sembri, perché dentro una sessione
ogni richiesta rilegge tutte quelle precedenti. L'utente torna con una nuova
richiesta quando l'agente ha capito male, si è fermato a metà o ha consegnato
senza controllare. Un piano confermato prima di agire e il {doc}`collaudo
<finito-vuol-dire-collaudato>` che l'agente esegue da sé eliminano questi
ritorni alla radice.

Il numero dei passi diminuisce quando una chiamata svolge il lavoro di più
chiamate, a condizione che le azioni raggruppate non dipendano l'una
dall'altra. Si possono leggere cinque file in un solo passo, scrivere il piano
una volta sola, come nel metodo ReWOO della {doc}`sezione sulle architetture
degli agenti </Agenti/architetture-e-valutazione>`, oppure scrivere nel codice
dell'harness una decisione di routine, che così non chiede una chiamata al
modello. I token per passo diminuiscono se si accorciano gli esiti degli
strumenti, o li si restituisce un pezzo alla volta, come raccomanda la
{doc}`sezione sugli strumenti <gli-strumenti>`, e se si chiede al modello una
risposta breve.

Il prezzo per token, infine, diminuisce grazie alla cache del prefisso e al
lavoro differito: i fornitori (le aziende che vendono l'accesso ai modelli)
fatturano a un prezzo più basso il lavoro che può aspettare ore.

Prima di agire su una leva bisogna sapere quanto si spende. Un bilancio
corretto somma tutte le chiamate al modello: quelle dell'agente principale e
quelle dei modelli che pianificano, che scelgono a chi affidare il lavoro, che
scrivono i riassunti e che controllano, oltre a quelle dei sotto-agenti a cui
l'agente delega. Il bilancio tiene separati i token letti dalla cache,
quelli letti a prezzo pieno (i token freschi) e quelli scritti, perché hanno
prezzi diversi; i token del ragionamento, che il modello scrive prima di
rispondere, si pagano come quelli scritti. Al costo delle chiamate si
aggiungono gli strumenti, l'esecuzione e il tempo delle persone. Il totale è la
somma di ciò che registrano, chiamata per chiamata, gli intervalli di una
{doc}`traccia <quando-nessuno-guarda>`.

A parte si tiene la contabilità del progetto, che comprende la raccolta delle
traiettorie (le sequenze di passi di compiti già svolti) per addestrare un
modello più piccolo, la ricerca di un modo di lavorare migliore e le batterie
di valutazione. Sono spese che non appartengono a un singolo compito e si
ripartiscono su molti compiti: ad esempio, un modo di lavorare che costa mille
da trovare e fa risparmiare due a compito si ripaga dopo cinquecento compiti.

## La cache del prefisso, dal lato di chi paga

Il calcolo del passaggio di consegne attribuiva a ogni rilettura lo stesso
costo. I fornitori, invece, riusano i calcoli già eseguiti sul prefisso, cioè
sulla parte iniziale del contesto identica a quella di una richiesta di poco
prima, e fatturano quella parte a una frazione del prezzo pieno. La
{doc}`sezione sul context engineering </IngegneriaLLM/context-engineering>` ha
descritto il meccanismo e la regola che ne deriva: in testa al contesto va ciò
che non cambia. Per un agente la differenza è grande, perché il contesto di
ogni passo è quello del passo precedente con l'aggiunta di poche migliaia di
token.

Al programma del passaggio di consegne, ripreso con gli stessi numeri, si
aggiungono due prezzi, illustrativi perché i listini cambiano: un token letto
dalla cache costa 0,1 di un token letto fresco, e uno scritto dal modello ne
costa 5. Il costo si esprime in token freschi equivalenti, cioè in token letti a
prezzo pieno. Alle strategie del passaggio di consegne se ne aggiunge un'altra:
la ripartenza con una riga in testa al contesto che riporta l'ora corrente.

```python
# Il modello a numeri tondi del passaggio di consegne, non una misura, con in
# più la cache del prefisso e un prezzo. Il contesto di una chiamata è una fila
# di pezzi (nome, token): due pezzi con lo stesso nome sono identici token per
# token. Ipotesi: la cache tiene il contesto della chiamata precedente e non
# scade fra un'iterazione e l'altra; scriverci costa quanto leggere un token
# fresco; il registro lo aggiorna l'ultima iterazione di ogni sessione, dentro
# la sua uscita.
FINESTRA, FISSO, CRESCITA, ITERAZIONI = 100_000, 5_000, 3_000, 60
RIASSUNTO, REGISTRO, PER_SESSIONE = 4_000, 2_000, 15
USCITA = 500            # dei 3.000 di un'iterazione, scritti dal modello
ORA = 20                # una riga con l'ora corrente, se la si mette in testa
# Prezzi illustrativi, in token freschi equivalenti: i listini cambiano.
P_CACHE = 0.1           # un token letto dalla cache
P_USCITA = 5            # un token scritto dal modello

def chiamate(strategia, ora=False):
    """Le chiamate di un compito: per ciascuna il contesto e i token scritti."""
    elenco, storia = [], []
    for t in range(ITERAZIONI):
        if strategia == "ripartenza" and t % PER_SESSIONE == 0:
            storia = [(f"registro {t}", REGISTRO)]       # sessione nuova
        testa = [(f"ora {t}", ORA)] if ora else []
        contesto = testa + [("fisso", FISSO)] + storia
        if strategia == "nessuna" and sum(n for _, n in contesto) > FINESTRA:
            break                                        # non ci sta più
        soglia = {"80%": 0.8, "50%": 0.5}.get(strategia)
        if soglia and sum(n for _, n in contesto) > soglia * FINESTRA:
            elenco.append((contesto, RIASSUNTO))   # la chiamata che riassume
            storia = [(f"riassunto {t}", RIASSUNTO)]
            contesto = testa + [("fisso", FISSO)] + storia
        elenco.append((contesto, USCITA))
        storia = storia + [(f"iterazione {t}", CRESCITA)]   # risposta ed esito
    return elenco

def comune(prima, dopo):
    """I token del prefisso comune: i pezzi uguali dall'inizio, in fila."""
    h = 0
    for a, b in zip(prima, dopo):
        if a != b:
            break
        h += a[1]
    return h

def conto(elenco, p_cache=P_CACHE):
    """Token letti, di cui dalla cache e freschi, token scritti, e il costo."""
    letti = cache = scritti = 0
    prima = []
    for contesto, u in elenco:
        letti += sum(n for _, n in contesto)
        cache += comune(prima, contesto)   # il prefisso della chiamata prima
        scritti += u
        prima = contesto
    freschi = letti - cache
    costo = p_cache * cache + freschi + P_USCITA * scritti
    return letti, cache, freschi, scritti, costo

def it(x, cifre=0):                      # 1648000 -> 1.648.000, 0.07 -> 0,07
    s = f"{x:,.{cifre}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")

print(f"{'':25}{'letti':>10}{'in cache':>11}{'freschi':>10}{'scritti':>8}"
      f"{'costo':>10}{'senza cache':>12}")
casi = {}
for nome, s, ora in [("compattazione all'80%", "80%", False),
                     ("compattazione al 50%", "50%", False),
                     ("ripartenza", "ripartenza", False),
                     ("ripartenza, ora in testa", "ripartenza", True)]:
    v = casi[nome] = conto(chiamate(s, ora))
    senza = conto(chiamate(s, ora), p_cache=1)[4]
    print(f"{nome:25}" + "".join(f"{it(x):>{w}}" for x, w in
          zip(v, (10, 11, 10, 8, 10))) + f"{it(senza):>12}")

_, c, f, u, costo = casi["ripartenza"]
print(f"ripartenza, il costo: {it(P_CACHE * c)} dalla cache, {it(f)} freschi, "
      f"{it(P_USCITA * u)} scritti")
print(f"l'ora in testa lo moltiplica per "
      f"{it(casi['ripartenza, ora in testa'][4] / costo, 1)}")

# Sotto quale prezzo della cache compattare tardi costa meno che presto?
_, c8, f8, u8, _ = casi["compattazione all'80%"]
_, c5, f5, u5, _ = casi["compattazione al 50%"]
pari = (f5 + P_USCITA * u5 - f8 - P_USCITA * u8) / (c8 - c5)
print(f"all'80% costa meno che al 50% se la cache costa meno di {it(pari, 3)}")

# Senza strategie, fino all'iterazione in cui il contesto non ci sta più.
el = chiamate("nessuna")
_, c, f, u, _ = conto(el)
print(f"nessuna strategia, {len(el)} iterazioni: "
      f"{it(P_CACHE * c)} dalla cache, "
      f"{it(f)} freschi, {it(P_USCITA * u)} scritti")
cresce = [conto(el, p)[4] / conto(el[:16], p)[4] for p in (P_CACHE, 1)]
print(f"{len(el)} iterazioni costano {it(cresce[0], 1)} volte 16 con la "
      f"cache, {it(cresce[1], 1)} senza")

# Dove il termine quadratico raggiunge quelli lineari, all'ordine principale.
lineari = CRESCITA + P_CACHE * FISSO + P_USCITA * USCITA
print(f"il quadrato raggiunge i termini lineari a "
      f"{it(2 * lineari / (P_CACHE * CRESCITA))} iterazioni con la cache, a "
      f"{it(2 * (FISSO + P_USCITA * USCITA) / CRESCITA)} senza")
```

```text
                              letti   in cache   freschi scritti     costo senza cache
compattazione all'80%     2.538.000  2.348.000   190.000  38.000   614.800   2.728.000
compattazione al 50%      1.864.000  1.666.000   198.000  46.000   594.600   2.094.000
ripartenza                1.680.000  1.499.000   181.000  30.000   480.900   1.830.000
ripartenza, ora in testa  1.681.200          0 1.681.200  30.000 1.831.200   1.831.200
ripartenza, il costo: 149.900 dalla cache, 181.000 freschi, 150.000 scritti
l'ora in testa lo moltiplica per 3,8
all'80% costa meno che al 50% se la cache costa meno di 0,070
nessuna strategia, 32 iterazioni: 155.000 dalla cache, 98.000 freschi, 80.000 scritti
32 iterazioni costano 2,6 volte 16 con la cache, 3,6 senza
il quadrato raggiunge i termini lineari a 40 iterazioni con la cache, a 5 senza
```

I token letti sono gli stessi del passaggio di consegne (2.538.000, 1.864.000,
1.680.000). La colonna «senza cache» riporta valori più alti perché ai token
letti aggiunge quelli scritti, ciascuno dei quali vale cinque token letti. Con
la cache le distanze fra le strategie si riducono, ma l'ordine resta lo stesso.
Le due compattazioni, che senza cache costavano 2.728.000 e 2.094.000, con la
cache costano 614.800 e 594.600: i token in più che la compattazione
all'ottanta per cento rilegge passano quasi tutti dalla cache, e costano poco.

Basta però una riga con l'ora in testa al contesto per perdere tutto il
vantaggio. Ogni chiamata ha allora un prefisso diverso fin dal primo token, e
la ripartenza costa 3,8 volte tanto, quanto costerebbe senza cache. Per la
stessa ragione, quando c'è la cache, accorciare a metà sessione l'esito ormai
vecchio di uno strumento (una leva proposta dalla sezione sugli strumenti) fa
rileggere a prezzo pieno tutto ciò che viene dopo.

`````{tab} Elementare

Torna al tavolo dell'artigiano che a ogni mossa rilegge da capo tutti i fogli.
Ogni foglio rappresenta un pezzo di testo di qualche migliaio di token. La
bottega lo paga a fogli: per ogni foglio letto una moneta, per ogni foglio
scritto da lui cinque. Mentre legge, l'artigiano prende appunti su un taccuino,
e ogni appunto tiene conto dei fogli letti prima, come «questa gamba va con il
piano del foglio due». Il taccuino è la cache. Finita la mossa, resta
sul banco; alla mossa successiva, se i fogli cominciano esattamente come prima,
l'artigiano non li rilegge ma scorre gli appunti, e per quei fogli la bottega
paga soltanto un decimo di moneta ciascuno.

I fogli che restano uguali dall'inizio, uno dopo l'altro, formano il prefisso;
a prezzo pieno si leggono soltanto quelli aggiunti in fondo. Se sul tavolo ci
sono dieci fogli, nove già annotati e uno nuovo, e l'artigiano scrive mezzo
foglio di risposta, la bottega paga nove decimi di moneta per i fogli annotati,
una moneta per quello nuovo e due monete e mezza per la risposta: in tutto 4,4
monete invece di 12,5. Il taccuino non fa ricordare all'artigiano niente di
nuovo; gli risparmia soltanto la rilettura.

[Gli appunti valgono soltanto fino al primo foglio cambiato]{.pt-matita}. Se il
foglio due cambia, l'appunto sulla gamba non vale più, e non valgono più
nemmeno gli appunti successivi, che si basavano su di esso: da quel foglio in
poi bisogna rileggere tutto, anche se è cambiata soltanto una virgola. Per
questo una modifica costa di più nei primi fogli, quelli del cartello e
dell'elenco degli attrezzi. Chi scrive l'ora esatta in cima al primo foglio
costringe l'artigiano a rileggere tutto a ogni mossa: per chi smonta dal turno
dopo ogni pezzo, la spesa diventa quasi quattro volte tanto. Succede lo stesso,
dal foglio cambiato in giù, se il capobottega riordina l'elenco degli attrezzi,
oppure se toglie un foglio vecchio in mezzo alla pila e al suo posto lascia una
riga: risparmia quel foglio, ma paga a prezzo pieno tutti quelli che seguono.

Il taccuino, poi, serve soltanto a chi l'ha scritto, e resta sul banco solo
per qualche minuto, perché chi gestisce i banchi lo porta via per fare posto
agli altri: se l'artigiano aspetta troppo a lungo che la colla asciughi, non lo
trova più.

Ne deriva una regola di bottega: i fogli nuovi si aggiungono soltanto in
fondo. L'ora, se serve, si scrive sull'ultimo foglio. Un foglio vecchio che
contiene un errore non si corregge: si aggiunge in fondo un foglio con la
correzione. E l'elenco degli attrezzi resta nell'ordine di sempre.

Anche con il taccuino, però, la pila continua a crescere, e scorrere gli
appunti di cento fogli costa dieci volte più che scorrere quelli di dieci.
Finché la giornata è breve, tuttavia, pesano di più i fogli nuovi e quelli
scritti dall'artigiano: una giornata lunga il doppio costa circa due volte e
mezzo tanto, non molto più del doppio, e senza taccuino più di tre volte e
mezzo.

Con il taccuino anche sgomberare il tavolo conviene meno. Lo sgombero richiede
di scrivere un riassunto, che si paga cinque monete a foglio e poi si rilegge a
prezzo pieno. In cambio si risparmia la rilettura dei fogli vecchi, che con il
taccuino costava già poco. Sgomberare quando il tavolo è pieno a metà o quando
è quasi pieno costa quasi lo stesso, e se gli appunti costassero ancora meno
converrebbe aspettare. Il modo più economico resta smontare dal turno dopo
ogni pezzo, perché così l'artigiano scrive soltanto le poche righe del
registro, con calma, dopo la prova sulla dima. Sgomberare serve quando il
tavolo è pieno, oppure quando su un tavolo affollato l'artigiano lavora peggio.

`````

`````{tab} Superiore

Sia $C_t$ la sequenza di token che la chiamata $t$ invia al modello, sia
$\mathrm{tok}(C_t)$ il loro numero, come nella sezione sugli strumenti, e sia
$y_t$ il numero di token che il modello scrive. Il server conserva per un tempo
limitato la KV cache delle chiamate recenti, come fanno i motori di inferenza
che la condividono fra richieste con lo stesso inizio {cite}`zheng2024sglang`.
La chiamata $t$ ne riusa la parte iniziale comune:

$$
\chi_t = \max\Big\{ \operatorname{lcp}\big(C_t, C_{t'}\big)
\;:\; t' < t,\ t' \text{ ancora in cache} \Big\},
$$

dove $\operatorname{lcp}$ è la lunghezza, in token, del più lungo prefisso
comune. Se si prende come unità il prezzo di un token letto fresco, il costo
della chiamata è

$$
c_t = \eta\, \chi_t + (\mathrm{tok}(C_t) - \chi_t) + \omega\, y_t ,
$$

dove $\eta < 1$ è il prezzo relativo di un token letto dalla cache e
$\omega > 1$ quello di un token scritto, compresi i token del ragionamento; il
programma usa $\eta = 0{,}1$ e $\omega = 5$. Questo è il modello del server,
con la granularità del singolo token.

La fatturazione dei fornitori è invece più grossolana, e il modello la
trascura. I fornitori contano il prefisso a blocchi e solo oltre una lunghezza
minima; alcuni lo riconoscono a partire da punti dichiarati nella richiesta,
altri in modo automatico, e alcuni fanno pagare di più la scrittura in cache.
La {doc}`sezione sulle metriche di servizio </MLOps/metriche-di-servizio>` del
capitolo su MLOps descriverà come il server organizza la cache: un albero dei
prefissi, con le sue regole di sfratto.

Il riuso esatto richiede che le due sequenze coincidano token per token, e
l'attenzione causale lo rende possibile: come mostra la {doc}`sezione
sull'attenzione in pratica </Transformers/attenzione-in-pratica>`, a ogni
strato la chiave e il valore della posizione $j$ non dipendono dai token che
seguono $j$. La stessa struttura pone anche un limite, perché chiave e valore
dipendono da tutti i token fino a $j$. Ne segue che [la cache di una chiamata
precedente vale fino alla prima posizione in cui le due sequenze
differiscono]{.pt-matita}, e per nessuna posizione successiva, qualunque sia la
differenza. Un token cambiato in posizione $j$ costa così la rilettura fresca
di $\mathrm{tok}(C_t) - j + 1$ token.

Si noti che la cache è indicizzata dalla sequenza degli identificativi dei
token: lo stesso oggetto, serializzato con i campi in un altro ordine, è un
prefisso diverso. E la cache è specifica di ciascun modello, perché
chiavi e valori dipendono dai pesi: se a metà traiettoria si passa a un altro
modello, tutto il contesto si rilegge a prezzo pieno.

Consideriamo il caso in cui la storia viene accodata e la cache non scade fra
un passo e l'altro. Allora $\chi_t = \mathrm{tok}(C_{t-1})$ e
$\mathrm{tok}(C_t) - \chi_t = d$, la crescita per iterazione. Con
$\mathrm{tok}(C_t) = \phi + t d$, come nel calcolo del passaggio di consegne, e
con $y_t = y$ costante, la somma su $T$ chiamate è

$$
\sum_{t=0}^{T-1} c_t
= \underbrace{\phi + (T-1)\,d + T\,\omega y}_{\text{freschi e scritti}}
\;+\; \eta \Big[ (T-1)\,\phi + d\,\frac{(T-1)(T-2)}{2} \Big],
$$

dove si tiene conto che la prima chiamata legge fresco tutto il prefisso fisso
$\phi$. Il termine quadratico ha coefficiente $\eta d/2$ invece di $d/2$: la
cache riduce la costante, ma non l'esponente, come la {doc}`sezione sul costo
del coordinamento </SistemiMultiAgente/costo-del-coordinamento>` mostrerà per
una trascrizione condivisa fra più agenti. La somma è una grandezza di
fatturazione, e va distinta dal numero dei token che il server deve calcolare:
quest'ultimo, con il riuso del prefisso, diventa lineare nel numero delle
chiamate, come mostrerà la sezione sulle metriche di servizio.

La cache sposta però il punto da cui il termine quadratico prevale. All'ordine
principale il termine quadratico, circa $\eta d T^2/2$, raggiunge quelli
lineari, circa $T(d + \eta\phi + \omega y)$, per
$T \approx 2(d + \eta\phi + \omega y)/(\eta d)$, che con i valori del programma
vale 40 iterazioni. Senza cache anche i token nuovi di ogni iterazione
rientrano nel termine quadratico, e il calcolo analogo dà
$2(\phi + \omega y)/d$, appena 5 iterazioni, contro le 32 che la finestra
consente. Dentro la finestra, a quel prezzo della cache, il costo è dovuto
soprattutto ai termini lineari; in una finestra dieci volte più grande il
termine quadratico torna a prevalere.

Qualunque modifica che cambi un token prima della fine del prefisso già visto
invalida la cache. Le cause possibili sono diverse: un'informazione variabile
in testa (l'ora, un identificativo), che porta $\chi_t$ a zero o quasi; uno
strumento aggiunto, tolto o riordinato, perché le descrizioni degli strumenti
stanno in testa; la compattazione; la cronologia modificata, come avviene con
la finestra di permanenza della {doc}`sezione sugli strumenti <gli-strumenti>`,
che accorcia l'esito vecchio di uno strumento. La cache si perde anche senza
alcuna modifica, quando fra due chiamate passa più tempo della sua durata.

Accorciare un esito risparmia token che costavano $\eta$, ma fa rileggere a
prezzo pieno tutti i token che seguono la voce cambiata. Dal punto di vista
della spesa conviene quindi solo se il risparmio supera la rilettura: il
risparmio vale $\eta$ per ogni token tolto, sommato su tutte le chiamate
successive, mentre la rilettura vale $(1 - \eta)$ per ogni token riletto, e si
paga una volta a ogni modifica. Se si accorcia a ogni passo, la rilettura si
ripete a ogni chiamata, e il bilancio va in pari soltanto quando le voci già
accorciate sono decine; accorciando a blocchi, ogni tante iterazioni, la
rilettura si paga una volta per blocco.

Al di fuori di questi tagli, la regola di progetto è il log in sola aggiunta
(*append-only*): le voci si accodano e non si modificano, le correzioni si
scrivono come voci nuove, le informazioni variabili stanno nell'ultima voce e
la serializzazione è deterministica, come per il giornale dell'agente nella
{doc}`sezione sull'osservabilità <quando-nessuno-guarda>`.

Con la cache, un taglio del contesto costa la scrittura del riassunto al
prezzo $\omega$ e la sua lettura fresca alla chiamata successiva, e risparmia
una rilettura che costava già $\eta$ per token. Il costo di ogni strategia è
una funzione affine di $\eta$, con pendenza pari al numero di token letti dalla
cache. Da qui viene la soglia calcolata dal programma: se il prezzo relativo
della cache scende sotto $\eta \approx 0{,}07$, la compattazione all'ottanta
per cento, che taglia due volte, costa meno di quella al cinquanta per cento,
che taglia quattro volte.

La ripartenza ha meno token in ogni colonna, e costa meno a qualunque prezzo,
anche se il risultato dipende da un'ipotesi a suo favore: che il
registro venga scritto dentro l'uscita dell'ultima iterazione. La frequenza del
taglio, che senza cache determinava il costo, con la cache pesa molto meno. La
compattazione si giustifica quindi con i limiti della finestra e con il calo di
qualità sui contesti lunghi, più che con la spesa.

`````

## Ogni risparmio ha un contro-costo

[Ogni leva sposta una parte del costo altrove, e il risparmio che si vede
subito non coincide con quello che resta alla fine]{.pt-matita}. La
compattazione, ad esempio, accorcia il contesto, ma costringe a riscrivere la
cache, e i file che ha tolto, se servono ancora, vanno riletti con una chiamata
in più. I sotto-agenti tengono pulito il contesto dell'agente principale,
ma ciascuno rilegge le istruzioni e i file comuni, e ciò che un agente ha già
capito l'altro deve capirlo di nuovo. Un modello economico costa meno a ogni
passo, ma un suo passo sbagliato può renderne necessari molti altri in seguito.

Il risparmio netto è il risparmio lordo meno il contro-costo, e i due vanno
misurati sugli stessi compiti, sulle traiettorie intere: se si misura soltanto
il passo su cui la leva agisce, si vede solo il risparmio lordo, e la leva
sembra convenire sempre.

Anche il costo per compito risolto $c(H)/s(H)$, la grandezza con cui si fa il
bilancio, va calcolato con cura. Al numeratore va la spesa di tutti i
tentativi, compresi quelli falliti, e di ogni controllo. Al denominatore vanno i
compiti il cui risultato consegnato è davvero corretto, contati una volta per
compito e giudicati dai test del banco di prova, non dal verificatore
dell'harness, che può sbagliare.

Se al denominatore si contassero i tentativi riusciti, i tentativi superflui
diventerebbero gratuiti. Supponiamo che ogni tentativo costi 1 e riesca una
volta su due. Chi fa sempre dieci tentativi spende 10 a compito e risolve quasi
tutti i compiti, quindi spende circa 10 per compito risolto; ma conta cinque
tentativi riusciti a compito, e con questo conteggio figura a 2, come chi ne fa
uno solo. Inoltre, chi fa più tentativi deve saper scegliere da solo quale
consegnare: se lo sceglie con i test nascosti del banco di prova, usa un
controllo che nessuno ha pagato.

Il rapporto, poi, non è definito se nessun compito riesce, e non dice quali
compiti cambiano esito passando da un harness all'altro. Un programma confronta
due harness sugli stessi cento compiti, con gli esiti appaiati.

```python
from math import comb

# Due harness sugli stessi cento compiti, un'esecuzione per compito, esiti
# appaiati: numeri tondi, non una misura. B affida una parte dei passi a un
# modello più economico; A li lascia tutti al modello forte.
ENTRAMBI, SOLO_A, SOLO_B, NESSUNO = 70, 12, 6, 12
COMPITI = ENTRAMBI + SOLO_A + SOLO_B + NESSUNO
SPESA = {"A": 180, "B": 114}     # su tutti i compiti, fallimenti compresi
RIUSCITI = {"A": ENTRAMBI + SOLO_A, "B": ENTRAMBI + SOLO_B}

def it(x, cifre=2):
    return f"{x:.{cifre}f}".replace(".", ",")

for h in "AB":
    s = RIUSCITI[h]
    print(f"{h}: riusciti {s} su {COMPITI}, per tentativo "
          f"{it(SPESA[h] / COMPITI)}, per successo {it(SPESA[h] / s)}")

# McNemar esatto: contano solo i compiti su cui i due esiti differiscono.
n, k = SOLO_A + SOLO_B, min(SOLO_A, SOLO_B)
p = min(1, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
print(f"discordanti: {SOLO_A} riusciti solo ad A, {SOLO_B} solo a B, "
      f"p = {it(p)}")
netti = RIUSCITI["A"] - RIUSCITI["B"]
print(f"A spende {SPESA['A'] - SPESA['B']} in più per {netti} successi netti, "
      f"{it((SPESA['A'] - SPESA['B']) / netti)} l'uno")
```

```text
A: riusciti 82 su 100, per tentativo 1,80, per successo 2,20
B: riusciti 76 su 100, per tentativo 1,14, per successo 1,50
discordanti: 12 riusciti solo ad A, 6 solo a B, p = 0,24
A spende 66 in più per 6 successi netti, 11,00 l'uno
```

B costa 1,50 per successo e A 2,20: secondo il rapporto è migliore B. Ma B
risolve 76 compiti e A 82, e se il servizio richiede l'ottanta per cento di
successi B resta escluso, pur avendo il rapporto migliore.

Gli esiti appaiati dicono di più: B perde dodici compiti che A risolveva e ne
guadagna sei. Sui diciotto compiti in cui i due harness differiscono, uno
squilibrio di dodici contro sei è frequente anche per puro caso, come dodici
teste su diciotto lanci di una moneta. Il test di McNemar della {doc}`sezione
sugli ensemble </MachineLearning/alberi-ensemble>`, che considera proprio quei
diciotto compiti, dà $p = 0{,}24$: fra due harness equivalenti, uno squilibrio
del genere si presenterebbe circa una volta su quattro. Con cento compiti non
si sa nemmeno se B sia peggiore.

Per saperlo servono più compiti, e per capire dove B perde bisogna esaminare i
dodici compiti uno per uno. Se sono quelli in cui il modello economico ha
sbagliato un passo da cui dipendeva il resto, il risparmio di B deriva in parte
dall'aver rinunciato a quei compiti. In definitiva, la domanda giusta riguarda
i successi netti: se la differenza fosse confermata, A spenderebbe 66 in più
per sei successi netti, cioè 11 per ciascuno, e converrebbe se un compito
riuscito valesse più di 11.

## Chi chiamare, e quando smettere

La scelta del modello a cui inviare una richiesta si chiama
{doc}`instradamento </MLOps/gateway-e-affidabilita>`, e il capitolo su MLOps la
tratterà dal lato del servizio. Dentro un agente l'instradamento si decide
passo per passo, e per ogni intervento ci si chiede se aumenti la probabilità
che il compito intero riesca, e se la aumenti abbastanza da valere il suo
prezzo. L'intervento può essere il modello più forte su un certo passo, un
tentativo in più o un lavoratore in più. Un passo difficile, su cui sbaglia
anche il modello forte, non merita il modello forte; lo merita un passo che
sembra facile, ma su cui il modello economico sbaglia abbastanza spesso e da
cui dipende tutto il resto.

La scelta può avvenire prima della chiamata, in base alle caratteristiche del
passo, con un selettore detto *router*. Oppure si prova il modello economico e
si passa a quello forte quando un controllo ne respinge la risposta: è lo
schema detto *cascata*. Un selettore può anche tenere conto della traiettoria
percorsa fino a quel momento e del budget che resta. Nel costo vanno contati il
selettore, i tentativi respinti e il lavoro di recupero.

Valutare una regola di instradamento è difficile. Si è tentati di prendere una
traiettoria registrata con il modello forte, sostituire la sua risposta a un
certo passo con quella del modello economico e giudicare il risultato. Ma in
una traiettoria reale un'azione diversa produce osservazioni diverse, e da quel
punto in poi cambia tutto il resto.

Ashritha Gonuguntla ha biforcato esecuzioni reali di un agente su SWE-bench
Verified, facendole proseguire una volta con l'altro modello e una volta con lo
stesso. Con il cambio di modello l'agente ha eseguito in modo diverso la
maggior parte delle mosse successive, e un valutatore che ricostruiva l'esito
dalle tracce registrate ha sbagliato proprio gli esiti decisivi
{cite}`gonuguntla2026replay`. Lo studio è piccolo, e l'autrice ne rivendica
soltanto la conclusione: riprodurre l'esecuzione dalle tracce registrate
(*replay*) porta a valutazioni sbagliate. Il meccanismo, però, vale anche senza
quella misura, perché un'azione diversa produce comunque osservazioni diverse:
per questo una regola si giudica facendola lavorare nell'ambiente fino alla
fine del compito.

Accanto alla scelta del modello c'è la decisione di quando fermarsi. Un tetto
per compito si fissa su più grandezze insieme (la spesa, le chiamate al
modello, il tempo degli strumenti, i tentativi per passo), come il {doc}`tetto
ai tentativi </IngegneriaLLM/loop-engineering>` del ciclo. Al tetto si
affiancano criteri d'arresto che guardano al progresso invece che al consumo:
il verificatore approva il risultato; nessun test nuovo viene superato da un
certo numero di passi; ritorna sempre lo stesso errore. Quando il tetto scatta,
il compito non viene abbandonato: l'agente scrive nel file di avanzamento il
punto a cui è arrivato, e consegna.

Un caso particolare riguarda il ragionamento. Dentro il ciclo di un agente, un
modello che ragiona prima di rispondere, come quelli della {doc}`sezione sul
post-addestramento </Transformers/post-training>`, può continuare a ragionare
sullo stato che conosce, oppure agire e leggere la risposta dell'ambiente.
Alejandro Cuadron e colleghi hanno chiamato *overthinking* la tendenza a
preferire la prima possibilità, e ne hanno descritto tre forme negli agenti di
programmazione: pianificare senza mai provare, lanciare più azioni di fila
senza guardarne l'esito, abbandonare il compito.

Un modello giudice, che non conosceva l'esito, ha assegnato a ogni traiettoria
un punteggio di overthinking, e su SWE-bench Verified ai punteggi più alti
corrispondevano meno problemi risolti {cite}`cuadron2025overthinking`.

Si noti che il difetto non sta nella lunghezza del ragionamento. Lo stesso
modello, quando gli si concedeva più ragionamento, aveva punteggi più bassi e
risolveva più problemi, il 29,1% contro il 21,0%. Con poco ragionamento,
generare due soluzioni e tenere quella con il punteggio più basso ha dato il
27,3%, con una spesa dichiarata di 800 dollari contro 1.400.

`````{tab} Elementare

Per ogni lavorazione di un mobile il capobottega decide chi chiamare:
l'apprendista, un artigiano alle prime armi che costa poco, oppure il maestro,
che costa dieci monete in più a lavorazione. Sono il modello economico e il
modello forte. Più che alla difficoltà della lavorazione, [il capobottega
guarda a quanto la presenza del maestro cambia la probabilità che il mobile
venga bene]{.pt-matita}, e a quanto vale il mobile. Prendi un incastro che
regge una sedia da cinquanta monete. Su dieci sedie l'apprendista ne fa venire
bene sei e il maestro nove. Il maestro dà così tre sedie riuscite in più, che
valgono centocinquanta monete, contro cento monete di spesa in più, e conviene
chiamarlo. Su un
taglio dritto l'apprendista ne fa bene novantacinque su cento e il maestro
novantotto: i pezzi riusciti in più valgono centocinquanta monete, mentre il
maestro ne costa mille, e non conviene. Su un intarsio che nemmeno il maestro
sa eseguire, chiamarlo non cambia niente.

Nel conto entra anche ciò che succede dopo. Un incastro storto obbliga a rifare
le lavorazioni che vi poggiano sopra, e un maestro chiamato a metà lavoro deve
rileggere da capo tutti i fogli, perché il taccuino era dell'apprendista.

Il capobottega può anche far provare prima l'apprendista, mettere il suo
incastro sulla dima e chiamare il maestro solo se l'incastro non passa. In
questo modo l'apprendista si paga sempre, il maestro solo quando serve. Il
metodo funziona finché la dima è affidabile. Se la dima respinge un incastro
buono, il maestro si paga senza bisogno; se lascia passare un incastro storto,
nessuno chiama il maestro, e il resto del mobile si costruisce sopra
quell'incastro.

Come si capisce se la regola del capobottega è buona? La tentazione è prendere
dal raccoglitore i fogli di viaggio di ieri, scritti mentre lavorava il
maestro, e chiedersi come sarebbe andata se alla terza lavorazione ci fosse
stato l'apprendista. Ma quei fogli raccontano una giornata che con
l'apprendista non ci sarebbe stata. Alla terza lavorazione l'apprendista
avrebbe fatto un taglio un poco storto, la quarta avrebbe dovuto essere
adattata, la dima avrebbe respinto la quinta, e la giornata sarebbe finita più
tardi o con un mobile diverso. Sui fogli, dopo la terza lavorazione, ci sono le
mosse del maestro su un taglio dritto, che con l'apprendista nessuno avrebbe
fatto. L'unica prova affidabile è far lavorare davvero la bottega con quella
regola, su mobili veri e per giornate intere: l'apprendista al banco, il
maestro chiamato quando la regola lo dice. Poi si confrontano quelle giornate
con quelle del maestro da solo, sugli stessi ordini.

Un pomeriggio una cassettiera non riesce: da dieci lavorazioni nessun cassetto
nuovo passa la dima, e ricompare sempre la stessa crepa. Il capobottega ferma
il lavoro, e chi ci lavorava scrive sul registro il punto a cui è arrivato e
consegna la cassettiera così com'è. Un lavoro si ferma anche quando per quel
mobile si è speso quanto previsto. Questo limite si fissa sui fogli di viaggio
dei mobili riusciti: se quasi tutti sono costati meno di trenta monete, e solo
cinque su cento di più, il limite si mette al doppio, cioè a sessanta.

Con un limite di spesa si fermano soprattutto i lavori che girano a vuoto, ma
si perde anche qualche mobile che sarebbe riuscito poco dopo. Fermarsi su un
segno che il lavoro non avanza, come per la cassettiera, ne fa perdere di meno,
purché il segno sia affidabile.

Ci sono poi gli artigiani che decidono senza guardare il legno. Uno continua a
progettare il taglio invece di provarlo, un altro fa tre tagli di fila senza
guardarne nessuno, un terzo lascia perdere a metà. Tutti e tre lavorano
sull'idea che si sono fatti del legno, invece che sul legno, e i loro mobili
vengono peggio.

Il difetto non sta nel pensare a lungo: l'artigiano che ha più tempo per
pensare prima di ogni taglio cade meno spesso in questi errori, e lavora
meglio. Si possono anche fare due prove con poco tempo e tenere quella in cui
l'artigiano ha guardato di più il legno: il risultato è venuto bene quasi
quanto una prova fatta con tutto il tempo, ed è costato meno. A scegliere fra
le due prove, però, c'era un'altra persona, e anche lei va pagata.

`````

`````{tab} Superiore

Siano $s$ la probabilità che il compito riesca e $c$ il suo costo, entrambe
grandezze della traiettoria intera. Un intervento al passo $t$ cambia la
distribuzione delle traiettorie da quel passo in poi. Se $v$ è il valore di un
compito riuscito, espresso nella stessa unità del costo, l'intervento conviene
quando

$$
v\,\Delta s - \Delta c > 0,
$$

dove $\Delta s$ e $\Delta c$ sono le differenze, con e senza l'intervento,
della probabilità di successo e del costo atteso della traiettoria intera a
partire dallo stato del passo $t$. Oltre alla differenza di prezzo fra due
chiamate, $\Delta c$ comprende la rilettura fresca del contesto che ogni cambio
di modello impone, perché la cache è specifica di ciascun modello, e, con il
segno opposto, i passi in più che un'azione debole provoca in seguito: per
questo può essere negativa.

[La difficoltà del passo è un criterio più debole di $\Delta s$]{.pt-matita}:
dove la probabilità di successo è vicina a zero o a uno con qualunque modello,
l'intervento non cambia niente. Nel confronto appaiato del programma si ha
$\Delta c/\Delta s = 11$ per ogni compito riuscito in più, e A conviene
rispetto a B se $v > 11$; ma sono stime su cento compiti, e il rapporto
eredita l'incertezza di $\Delta s$, che il test di McNemar non
distingue da zero.

La cascata a due modelli con un verificatore $V$ paga sempre la chiamata
economica, e quella forte solo dopo un rifiuto. Il suo costo atteso, nella
forma di FrugalGPT, si trova nella sezione sul gateway del capitolo su MLOps,
accanto al router appreso di RouteLLM {cite}`chen2024frugalgpt,ong2025routellm`.
Dentro un agente i due tassi d'errore del verificatore, $\alpha$ e $\beta$
della {doc}`sezione sul collaudo <finito-vuol-dire-collaudato>`, pesano in modo
diverso. Un falso rifiuto ($\beta$) fa pagare il modello forte senza che ce ne
sia bisogno. Una falsa approvazione ($\alpha$) lascia costruire il resto
della traiettoria sopra un passo sbagliato, ed entra in $\Delta s$ e in
$\Delta c$ attraverso tutti i passi successivi.

Le grandezze $\Delta s$ e $\Delta c$ sono definite sulla distribuzione delle
traiettorie generate dalla politica di instradamento $\pi$. Stimarle a partire
dalle tracce di un'altra politica $\pi_0$ è una valutazione off-policy, nel
senso dei {doc}`metodi Monte Carlo </ReinforcementLearning/monte-carlo>`. La
sostituzione di una risposta in una traccia registrata non è nemmeno questo,
perché conserva le osservazioni $o_{t+1}, o_{t+2}, \dots$ generate dopo
l'azione di $\pi_0$ e le attribuisce a un'azione diversa.

L'importance sampling pesa ogni traiettoria con
$\prod_i \pi(a_i \mid \text{storia}_i) / \pi_0(a_i \mid \text{storia}_i)$, e
richiede che $\pi_0$ assegni probabilità positiva a ogni azione che $\pi$ può
scegliere, condizione che una decodifica a temperatura zero non soddisfa. Anche
dove la condizione vale, con azioni lunghe centinaia di token il prodotto
esplode o si annulla: è la fragilità mostrata nella sezione sui metodi Monte
Carlo. Resta quindi la valutazione on-policy.

Gonuguntla biforca le esecuzioni al 30% e al 70% della traiettoria, con due
modelli aperti della stessa famiglia, di dimensione e quantizzazione diverse,
in un esperimento di circa novecento esecuzioni in tutto. Il cambio di modello
riscrive fra il 61 e il 94% delle azioni successive. I cinque esiti ribaltati
stanno tutti nelle biforcazioni con il cambio, e nessuno fra le 359 di
controllo, che proseguono con lo stesso modello. Il valutatore che ricostruisce
l'esito dalle tracce sbaglia tutte e cinque le previsioni decisive (tre
riuscite non viste e due inventate), che peraltro non coincidono con i
ribaltamenti {cite}`gonuguntla2026replay`. Poiché i tassi di riuscita stanno
fra lo 0 e il 3%, l'autrice rivendica soltanto il segno del risultato.

Un tetto $c_{\max}$ sul costo tronca la distribuzione: il costo di
un'esecuzione diventa $\min(c, c_{\max})$, a cui si aggiunge il riassunto di
consegna quando il tetto scatta. La spesa attesa diminuisce di
$\mathbb{E}\big[(c - c_{\max})^{+}\big]$ meno il costo del riassunto
moltiplicato per $P(c > c_{\max})$, e la probabilità di successo diminuisce di
$P(\text{riuscita},\ c > c_{\max})$. Il tetto conviene se il primo termine
supera $v$ volte il secondo. Il suo valore si può fissare dalle tracce, ad
esempio al doppio del quantile 0,95 del costo dei compiti riusciti; è una
regola senza fonte, che vale come esempio e va ricontrollata quando cambiano il
modello o la batteria di valutazione.

I criteri d'arresto basati sul progresso possono tagliare la stessa coda
perdendo meno riuscite, se distinguono davvero la traiettoria che gira a vuoto
da quella soltanto lenta. Quanto ci riescano si misura sulle tracce, come per
il tetto.

Il budget di ragionamento è un caso della stessa decisione, interno al singolo
passo: più token di pensiero aumentano $c$, e quanto aumentino $s$ va misurato.
Il punteggio di Cuadron e colleghi misura un'altra cosa, un comportamento
(ragionare anziché agire e osservare). È assegnato da un modello giudice, è
stato confrontato con quattro annotatori su venti tracce e riguarda un solo
tipo di agente; e nello stesso lavoro la configurazione con più
ragionamento ha punteggi più bassi {cite}`cuadron2025overthinking`. La scelta
fra due campioni usa il punteggio come selettore: il giudice è una chiamata in
più, da mettere al numeratore di $c(H)/s(H)$, e il lavoro non dice
se la spesa dichiarata la comprenda.

`````

## Il tempo di un agente

Il costo in token misura la spesa, ma a chi aspetta la risposta importa il
tempo, e le due grandezze non vanno sempre di pari passo. In un agente che
lavora in serie, il tempo di un compito è la somma delle durate dei suoi passi,
e ogni passo si compone di più parti: l'attesa in coda presso il fornitore, la
lettura del contesto, la scrittura della risposta e del ragionamento,
l'esecuzione dello strumento e il lavoro dell'harness fra una chiamata e
l'altra. Quando alcune azioni non dipendono l'una dall'altra, l'harness può
lanciarle insieme. Il tempo diventa allora quello del **cammino critico**
(*critical path*), cioè della catena più lunga di azioni in cui ciascuna deve
aspettare la precedente, come nel riassunto ad albero della {doc}`sezione sul
context engineering </IngegneriaLLM/context-engineering>`.

Sehoon Kim e colleghi hanno costruito un sistema che sfrutta il cammino
critico in modo automatico. Un modello pianificatore scrive le chiamate di
strumento sotto forma di grafo: una mappa di chiamate in cui le frecce indicano
quale chiamata aspetta il risultato di quale altra. Un esecutore lancia poi
ogni chiamata appena le sue dipendenze sono risolte. Gli autori lo hanno
provato su cinquecento domande che chiedono quale fra quattro film somigli di
più ad altri quattro, e che richiedono otto ricerche indipendenti.
Rispetto a un agente che fa una chiamata per passo (alla maniera di ReAct), con
lo stesso modello (GPT-3.5, 2023), il sistema dava un'attesa 3,7 volte più
breve, una spesa 6,7 volte più bassa e quasi cinque punti in più di risposte
corrette {cite}`kim2024llmcompiler`. Raggruppare in un passo le chiamate
indipendenti riduce insieme l'attesa e le riletture.

Quando la chiamata successiva dipende da ciò che il modello sta ancora
pensando, non c'è niente da eseguire in parallelo, e resta un'altra leva, presa
in prestito dalla {doc}`decodifica speculativa
</Efficienza/far-rispondere-in-fretta>`: indovinare. Nelle **azioni
speculative** di Naimeng Ye e colleghi, un modello più rapido prova a prevedere
la prossima azione mentre il modello principale sta ancora pensando, e la lancia
subito. Se l'azione richiesta dal modello principale coincide con una di quelle
previste, il suo risultato è già pronto o sta arrivando; altrimenti la
previsione si scarta. In entrambi i casi il risultato finale è quello che il
modello principale avrebbe ottenuto da solo, purché nel frattempo l'esito dello
strumento non sia cambiato {cite}`ye2026speculative`.

Perché la speculazione sia sicura, l'azione prevista non deve modificare
niente, oppure deve potersi annullare. Una lettura o una ricerca non lasciano
tracce. Una scrittura richiede una copia dello stato da cui ripartire, e senza
di essa non si esegue in anticipo. Un ordine o un messaggio inviato a qualcuno
fuori dal sistema non si possono richiamare, e per questo non si eseguono mai
in anticipo.

Un programma confronta le tre modalità sullo stesso lavoro, composto da tre
letture indipendenti e da una risposta, con tempi in numeri tondi.

```python
# Lo stesso lavoro in tre modi, a numeri tondi e non misurati: tre letture che
# non dipendono l'una dall'altra, poi la risposta. Il modello pensa PENSA
# secondi prima di ogni chiamata, ogni lettura dura LEGGI, il modello rapido
# che prova a indovinare la chiamata dopo ne impiega INDOVINA.
PENSA, LEGGI, INDOVINA = 4, 3, 1
LETTURE = {"A": True, "B": False, "C": True}   # previsione giusta o sbagliata

def passo(giusta):
    """Il modello pensa e chiede una lettura. Se la previsione era giusta, la
    lettura è partita appena il modello rapido ha finito di indovinarla."""
    return max(PENSA, INDOVINA + LEGGI) if giusta else PENSA + LEGGI

in_serie = len(LETTURE) * (PENSA + LEGGI) + PENSA
in_parallelo = PENSA + LEGGI + PENSA     # tre letture in un passo solo
speculativo = sum(passo(g) for g in LETTURE.values()) + PENSA
sbagliate = sum(not g for g in LETTURE.values())
print(f"in serie: {in_serie} s, {len(LETTURE) + 1} chiamate al modello")
print(f"in parallelo: {in_parallelo} s, 2 chiamate al modello")
print(f"speculativo: {speculativo} s, {len(LETTURE) + 1} chiamate al modello, "
      f"{len(LETTURE)} previsioni, {sbagliate} lettura buttata")

for q in (0.25, 0.5, 0.75, 1):
    medio = q * passo(True) + (1 - q) * passo(False)
    print(f"previsione giusta con probabilità {q}: passo medio {medio} s, "
          f"invece di {PENSA + LEGGI}".replace(".", ","))
```

```text
in serie: 25 s, 4 chiamate al modello
in parallelo: 11 s, 2 chiamate al modello
speculativo: 19 s, 4 chiamate al modello, 3 previsioni, 1 lettura buttata
previsione giusta con probabilità 0,25: passo medio 6,25 s, invece di 7
previsione giusta con probabilità 0,5: passo medio 5,5 s, invece di 7
previsione giusta con probabilità 0,75: passo medio 4,75 s, invece di 7
previsione giusta con probabilità 1: passo medio 4 s, invece di 7
```

In serie il lavoro dura 25 secondi e richiede quattro chiamate al modello.
Raggruppando le letture dura 11 secondi e ne richiede due: quando le letture
non dipendono l'una dall'altra, questa è la strada giusta.

La speculazione, invece, lascia il lavoro in serie e recupera una parte del
tempo: 19 secondi, con le stesse quattro chiamate, tre previsioni in più e una
lettura scartata. Se le previsioni sono giuste una volta su quattro, il passo
medio scende da 7 a 6,25 secondi; se sono sempre giuste, arriva a 4, la durata
del pensiero. Indovinando soltanto l'azione successiva non si scende oltre,
perché la lettura si sovrappone al pensiero, ma il pensiero resta. La
{numref}`fig-harness-cammino-critico` mostra le tre corsie mentre avanzano.

```{figure} ../figures/harness-cammino-critico.svg
:name: fig-harness-cammino-critico
:alt: "Tre corsie orizzontali sulla stessa scala dei tempi, da 0 a 25 secondi, attraversate da un cursore verticale che avanza a velocità costante. Nella prima, in serie, si alternano quattro blocchi di pensiero del modello da 4 secondi e tre letture da 3: il lavoro finisce a 25. Nella seconda, in parallelo, un pensiero, poi le tre letture impilate l'una sull'altra nello stesso intervallo, poi l'ultimo pensiero: finisce a 11. Nella terza, speculativa, all'inizio di ciascuno dei primi tre pensieri parte una previsione da 1 secondo e subito dopo la lettura prevista; la prima e la terza previsione sono giuste e la loro lettura finisce insieme al pensiero, la seconda è sbagliata, la sua lettura viene scartata e quella vera parte dopo il pensiero; il quarto pensiero, che scrive la risposta, non ha previsione: finisce a 19."
:width: 95%

Lo stesso lavoro, tre letture indipendenti e una risposta, in tre modi: in
serie, con le letture raggruppate in un passo, e con le azioni speculative.
Ogni corsia finisce quando finisce la sua catena più lunga; la speculazione
accorcia la serie soltanto dove la previsione è giusta.
```

`````{tab} Elementare

Per un mobile servono tre cose dal magazzino: le viti, la colla e una cerniera.
L'artigiano che lavora in serie pensa a che cosa gli serve, scrive il biglietto
per le viti e aspetta che il capobottega torni dallo sportello con il foglio
del magazziniere. Poi ci ripensa, scrive il biglietto per la colla e aspetta di
nuovo; infine ci ripensa ancora e scrive quello per la cerniera. Se invece
scrive i tre biglietti in una volta sola, il capobottega li porta allo
sportello insieme, dietro lo sportello le tre ricerche si fanno nello stesso
momento, e l'artigiano aspetta soltanto quanto dura la più lunga.

[La giornata dura quanto la fila più lunga di cose che devono aspettarsi l'un
l'altra]{.pt-matita}: la vernice deve aspettare che la colla asciughi, e
nessuna mano in più la fa asciugare prima; le tre gambe, invece, si possono
carteggiare insieme.

Tre biglietti scritti insieme costano anche meno di tre biglietti scritti uno
dopo l'altro, perché l'artigiano fa una mossa sola invece di tre, e rilegge il
tavolo una volta sola. Far lavorare tre artigiani insieme su tre parti del
mobile, invece, fa finire prima ma costa di più: ognuno deve leggere il
cartello e il foglio dell'ordine, e alla fine qualcuno deve rimettere insieme i
pezzi. E l'apprendista, che costa meno a ogni mossa, a volte ne fa così tante
da finire dopo il maestro.

Quando le cose non si possono chiedere insieme, perché la seconda richiesta
dipende da come è andata la prima, resta un trucco. Mentre il maestro pensa a
quale biglietto scrivere, l'apprendista prova a indovinarlo e lo porta lui
stesso allo sportello. Se il maestro scrive proprio quel biglietto, il foglio
del magazziniere è già pronto, o sta arrivando. Se ne scrive un altro, il
foglio portato dall'apprendista si butta, il capobottega porta allo sportello
il biglietto giusto, e si è perso soltanto quel viaggio. Il mobile è lo stesso
che il maestro avrebbe costruito da solo, perché sul tavolo arriva soltanto la
risposta al biglietto che ha scritto lui, purché nel frattempo in magazzino non
sia cambiato niente.

Il trucco si usa con le richieste che in magazzino non cambiano niente, come
farsi dire quante viti ci sono o farsi leggere un disegno. Non si fa tagliare
in anticipo il legno buono, sperando che il maestro voglia proprio quel taglio.
Se si vuole davvero anticipare un taglio, lo si prova su un pezzo di scarto
preparato apposta, e il pezzo di scarto va preparato anche quando la
previsione si rivela giusta.

Il risparmio ha un limite: indovinando soltanto il biglietto successivo, non si
risparmia mai più di metà del passo. Se il maestro pensa per quattro minuti e
la risposta del magazziniere ne richiede tre, con il biglietto indovinato il
passo dura i quattro minuti del pensiero invece di sette: l'attesa allo
sportello si sovrappone al pensiero, ma il pensiero resta. Se l'apprendista
indovina una volta su due, si risparmia in media un minuto e mezzo a passo, la
metà dei tre minuti di attesa. La metà del passo si risparmia soltanto nel caso
migliore, quando pensiero e attesa durano lo stesso tempo, tre minuti ciascuno,
e l'apprendista indovina sempre e all'istante: il passo scende allora da sei
minuti a tre.

Il conto va tenuto in due colonne, una per il tempo e una per la spesa.
L'apprendista che indovina si paga anche quando sbaglia, e un viaggio sprecato
è comunque un viaggio pagato. Una bottega che consegna in un'ora invece che in
un'ora e un quarto, ma spende tre decimi in più fra apprendista e viaggi
sprecati, ha comprato la velocità, e non ha risparmiato niente. Può essere la
scelta giusta, se il cliente aspetta alla porta, ma va registrata per quello
che è.

`````

`````{tab} Superiore

Il lavoro di un compito si rappresenta come un grafo aciclico orientato
$\mathcal{G}$, i cui nodi $a$ sono azioni di durata $\ell_a$ (una chiamata al
modello, uno strumento), e in cui un arco da $a$ ad $a'$ indica che $a'$ ha
bisogno del risultato di $a$. Eseguito in serie, il lavoro dura $\sum_a
\ell_a$; [con risorse illimitate e senza costi di coordinamento dura quanto il
cammino critico]{.pt-matita},

$$
\ell_{\text{crit}} = \max_{\text{cammini}} \;\sum_{a \in \text{cammino}} \ell_a ,
$$

dove il massimo è preso su tutti i cammini del grafo. Nessuna esecuzione che
aspetti i risultati di cui ha bisogno dura meno di $\ell_{\text{crit}}$; per
scendere sotto questo valore bisogna indovinare i risultati prima che arrivino,
ed è ciò che fa la speculazione. Il rapporto
$\sum_a \ell_a / \ell_{\text{crit}}$ misura il parallelismo disponibile.

Raggruppare in un passo $n$ chiamate di strumento indipendenti riduce da
$n + 1$ a $2$ le chiamate al modello che le circondano, ed elimina le riletture
del contesto delle chiamate intermedie, come nella misura di LLMCompiler.

Affidare rami indipendenti a più sotto-agenti accorcia il cammino critico,
ma aumenta il costo. Ciascun sotto-agente rilegge il proprio prefisso; se
i sotto-agenti sono lanciati insieme, possono non trovare in cache
nemmeno la parte comune, che il primo sta ancora calcolando; la fusione dei
risultati, infine, è un nodo in più. Un modello che costa meno per passo ma ha
bisogno di più passi, d'altra parte, allunga i cammini, e può finire più tardi
anche quando costa meno in totale.

Per l'azione speculativa consideriamo un singolo passo. Il modello genera per
un tempo $\ell_{\text{m}}$ prima di emettere la chiamata, lo strumento dura
$\ell_{\text{s}}$, e il predittore impiega $\ell_{\text{p}} \le \ell_{\text{m}}$
e indovina la chiamata (strumento e argomenti) con probabilità $q$. Con una
previsione giusta lo strumento parte all'istante $\ell_{\text{p}}$ e il passo
finisce a $\max(\ell_{\text{m}},\, \ell_{\text{p}} + \ell_{\text{s}})$; con una
previsione sbagliata finisce a $\ell_{\text{m}} + \ell_{\text{s}}$, come senza
speculazione. Quindi

$$
\mathbb{E}[\ell_{\text{passo}}]
= \ell_{\text{m}} + \ell_{\text{s}}
- q\,\min\big(\ell_{\text{s}},\ \ell_{\text{m}} - \ell_{\text{p}}\big),
$$

purché l'esecuzione speculativa non rallenti quella vera, contendendole lo
stesso strumento o lo stesso limite di richieste. La frazione di tempo
risparmiata è al più $q \min(\ell_{\text{s}}, \ell_{\text{m}}) /
(\ell_{\text{m}} + \ell_{\text{s}}) \le q/2$, con l'uguaglianza per
$\ell_{\text{p}} = 0$ e $\ell_{\text{s}} = \ell_{\text{m}}$. Ne segue che
speculare sulla sola azione successiva può al massimo dimezzare la durata di un
passo.

Ye e colleghi ottengono lo stesso limite in uno schema di analisi diverso (una
catena di chiamate con latenze esponenziali e una previsione di un passo), e
mostrano che prevedere più passi in avanti lo innalza. Su τ-bench, invece,
speculano mentre il cliente simulato sta ancora scrivendo: il predittore cerca
di indovinare il suo prossimo messaggio e le chiamate necessarie per
rispondergli, e ne indovina fra il 22 e il 38%, a seconda del modello usato
come predittore {cite}`ye2026speculative`.

Il costo atteso aggiuntivo per passo è

$$
\Delta c = c_{\text{p}} + (1 - q)\,\big(c_{\text{s}} + c_{\text{r}}\big),
$$

dove $c_{\text{p}}$ è il costo fisso della speculazione, che si paga sempre:
comprende il predittore, che legge il contesto con la propria cache e non con
quella del modello principale, e, per una scrittura, la copia dello stato da
cui ripartire. Il termine $c_{\text{s}}$ è il costo dell'esecuzione scartata, e
$c_{\text{r}}$ quello del suo annullamento. Quest'ultimo è nullo per un'azione
in sola lettura, corrisponde al ritorno alla copia per una scrittura, e non ha
un valore finito per un'azione che esce dal sistema e non si può richiamare,
che perciò non si esegue in modo speculativo.

L'idempotenza non basta, perché rende innocua una seconda esecuzione della
stessa azione, ma non la prima esecuzione di un'azione sbagliata. Il risultato,
inoltre, resta quello del modello principale solo se l'azione speculata viene
confermata quando coincide con la sua (con un confronto esatto, o con un
controllo di equivalenza), se l'esito dello strumento non è cambiato fra il
lancio anticipato e la richiesta vera, e se la lettura non ha effetti propri,
come una quota consumata o un messaggio segnato come letto.

Tempo e costo restano due grandezze distinte. Se $v_\ell$ è il valore di
un'unità di tempo d'attesa, la speculazione conviene quando $v_\ell\, q
\min(\ell_{\text{s}}, \ell_{\text{m}} - \ell_{\text{p}}) > \Delta c$. Sotto un
vincolo di latenza, per esempio sul quantile 0,95 del tempo di risposta, si
minimizza il costo fra le politiche che lo rispettano. Una
politica più veloce del 20% e più cara del 30% non domina quella di partenza,
ma occupa un altro punto del fronte di Pareto: ha scambiato spesa con tempo, e
i due risultati si riportano separati.

`````

Al fronte di Pareto degli agenti su HumanEval, che aveva due assi, se ne
aggiunge così un terzo: oltre a quanti compiti si risolvono e a quanto
costano, conta quanto si aspetta.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un sistema si giudica da quanti problemi risolve e da quanto costa: a volte
  riprovare con lo stesso modello funziona quanto un agente elaborato, a una
  frazione del prezzo.
- Il conto di un lavoro è un prodotto: quante volte il cliente chiede, quante
  mosse servono per ogni richiesta, quanti fogli si leggono a ogni mossa e
  quanto costa un foglio. Nel conto entrano anche chi controlla e chi riassume.
- Il taccuino, la cache, fa costare un decimo i fogli già letti, finché
  restano uguali dall'inizio, uno dopo l'altro. L'ora scritta in cima, un
  attrezzo spostato, un foglio vecchio corretto o accorciato fanno rileggere a
  prezzo pieno tutto ciò che segue: per questo i fogli nuovi vanno in fondo.
- Con il taccuino la pila costa meno, ma continua a crescere, e sgomberare
  spesso fa risparmiare poco, perché ogni riassunto si scrive e si rilegge
  senza sconto.
- Ogni risparmio ha un rovescio, che si misura sugli stessi lavori seguiti per
  intero. Il costo per lavoro riuscito conta i lavori riusciti davvero, uno per
  lavoro.
- Il maestro si chiama dove cambia davvero la riuscita di un mobile che vale
  abbastanza. La regola si prova facendola lavorare, perché i fogli di viaggio
  di ieri raccontano una giornata che con un altro artigiano non ci sarebbe
  stata.
- Un lavoro si ferma quando passa la dima, quando non avanza, quando ripete lo
  stesso errore o quando ha speso quanto previsto, e sul registro si scrive il
  punto a cui è arrivato. Chi decide senza guardare il legno fa mobili
  peggiori; chi ha più tempo per pensare, e poi guarda il legno, sbaglia meno
  spesso.
- La giornata dura quanto la fila più lunga di cose che si aspettano l'un
  l'altra, e le cose indipendenti si chiedono insieme. Indovinare il biglietto
  successivo fa risparmiare al più metà di un passo e si fa solo con richieste
  che non cambiano niente o che si possono annullare; velocità e spesa si
  scrivono in due colonne.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Accuratezza e costo si riportano insieme, sul fronte di Pareto e contro linee
  di base semplici {cite}`kapoor2024agents`.
- $c = \text{richieste} \times \text{passi}/\text{richiesta} \times
  \text{token}/\text{passo} \times \text{prezzo}/\text{token}$; la
  contabilità comprende tutte le chiamate, con token in cache, freschi e scritti
  separati, e una contabilità di progetto a parte.
- $c_t = \eta\, \chi_t + (\mathrm{tok}(C_t) - \chi_t) + \omega\, y_t$:
  l'attenzione causale permette il riuso esatto del prefisso e chiede
  l'identità token per token, e la cache è per modello. La somma resta
  $\Theta(T^2)$ con coefficiente $\eta d/2$, e il quadrato raggiunge i lineari
  verso $T \approx 2(d + \eta\phi + \omega y)/(\eta d)$.
- Invalidano la cache un contenuto variabile in testa, gli strumenti riordinati,
  la cronologia modificata (anche accorciando esiti vecchi), la compattazione,
  la scadenza: log in sola aggiunta. Con la cache la frequenza del taglio pesa
  molto meno.
- $c(H)/s(H)$ con tutti i tentativi e i controlli al numeratore e i compiti
  davvero risolti al denominatore, letto con gli esiti appaiati e i requisiti
  minimi; il risparmio netto si misura sulle traiettorie intere.
- Un intervento conviene se $v\,\Delta s - \Delta c > 0$, con $\Delta c$ che
  include i passi a valle e la cache persa; si valuta on-policy, perché
  sostituire risposte in tracce fisse stima una quantità che nessuna politica
  produce {cite}`gonuguntla2026replay`.
- Un tetto tronca la coda del costo e perde le riuscite oltre il tetto.
  L'overthinking, ragionare invece di agire e osservare, va con meno successo,
  e più ragionamento concesso lo riduce {cite}`cuadron2025overthinking`.
- Se si aspettano i risultati, il tempo è il cammino critico. La speculazione
  dà $\mathbb{E}[\ell_{\text{passo}}] = \ell_{\text{m}} + \ell_{\text{s}} - q
  \min(\ell_{\text{s}}, \ell_{\text{m}} - \ell_{\text{p}})$, con un risparmio
  di al più metà passo se si indovina la sola azione successiva, costa
  $c_{\text{p}} + (1-q) (c_{\text{s}} + c_{\text{r}})$ e chiede azioni senza
  effetti o reversibili {cite}`ye2026speculative`, perché l'idempotenza non
  basta; latenza e costo si riportano separati.
```

`````

Il calcolo del cammino critico parte da un grafo delle azioni già dato, con le
frecce già tracciate. In un lavoro che dura a lungo, però, qualcuno deve
tracciarle, il codice dell'harness oppure il modello, e il lavoro deve potersi
riprendere
quando si interrompe: è il disegno del {doc}`grafo <dal-ciclo-al-grafo>`.
