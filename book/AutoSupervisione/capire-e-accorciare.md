---
titolo_ricerca: "Compressione e predizione: capire è accorciare"
descrizione: "Perché predire e comprimere sono la stessa operazione: il limite
  della compressione, il programma più corto, l'argomento di Sutskever e le
  prove."
---
# Capire è accorciare

Ireneo Funes è il ragazzo che Borges immagina caduto da cavallo in un paese
dell'Uruguay. Dopo la caduta si risveglia con una memoria che non perde niente:
ricorda ogni foglia di ogni albero di ogni bosco che ha visto, e di ciascuna
foglia ricorda anche tutte le volte in cui l'ha guardata. Ricorda la forma
delle nuvole all'alba del 30 aprile 1882, e sa confrontarla con le venature di
un libro rilegato in pelle spagnola che aveva sfogliato una volta sola. Noi,
con un'occhiata, vediamo tre bicchieri su un tavolo; lui, con un'occhiata,
vede tutti i tralci, i grappoli e gli acini di una vite. Borges avrebbe potuto
farne un genio, e invece ne fa il contrario: chi racconta sospetta che quel
ragazzo non fosse molto capace di pensare, perché «pensare è dimenticare
differenze, è generalizzare, astrarre»[^funes].

Detto in una parola, il difetto di Funes è che non sa accorciare. Per lui il
cane visto di profilo alle tre e quattordici e lo stesso cane visto di fronte
alle tre e un quarto sono due cose distinte, e a due cose distinte servono due
nomi. Il suo mondo, quindi, non si lascia descrivere in nessun modo più breve
del mondo stesso. Un modello che impara a memoria il proprio insieme di
addestramento si comporta come Funes, e la sezione {doc}`Overfitting e
validazione </MachineLearning/overfitting-validazione>` ha già descritto lo
stesso difetto con il nome di overfitting.

La definizione dell'auto-supervisione, le famiglie di pretesti e il collasso
lasciano aperta la domanda più scomoda, quella che uno studente pone quasi
subito. Perché ottimizzare un compito, come indovinare la parola coperta,
dovrebbe migliorarne un altro, per il quale il modello non è mai stato
addestrato, come rispondere a una domanda di biologia? Una parte dei
ricercatori risponde come Borges: [per prevedere bene
bisogna saper accorciare, e per accorciare bisogna aver colto la struttura dei
dati]{.pt-matita}.

## Predire e comprimere sono la stessa operazione

Il primo fatto è già noto: predire e comprimere sono legati da una regola
sola, per cui più un messaggio è atteso, meno bit servono per scriverlo. La
sezione {doc}`Teoria dell'informazione
</Matematica/teoria-informazione>` ricava questa regola dal teorema di Shannon.
Con il codice migliore possibile, un messaggio richiede $-\log_2 p$ bit, dove
$p$ è la probabilità che il modello assegna a quel messaggio. Qualche calcolo a
mente aiuta a leggere la formula. Se il modello aveva dato all'evento che si è
verificato una probabilità su due, serve un bit; con una probabilità su otto ne
servono tre, con una su mille circa dieci. Se invece lo considerava quasi
certo, al 99%, basta un centesimo e mezzo di bit.

La sezione {doc}`A che serve saperlo, e dove sbaglia
</VerosimiglianzaEsatta/a-che-serve>` ne trae le conseguenze pratiche. Un
modello che sa calcolare $p(\mathbf{x})$, cioè quanto è probabile un dato, è un
compressore in senso letterale, e non per analogia: per questo i modelli a
verosimiglianza esatta si valutano in bit per dimensione, cioè con il numero
medio di bit necessari per ciascun numero che compone il dato.

Il secondo fatto riguarda la funzione di perdita che si minimizza nel
pre-addestramento di un modello generativo, la cross-entropia: è proprio quel
numero di bit, in media per ogni parola, e moltiplicata per la lunghezza del
testo dà i bit di tutto il file. Ogni parola che il modello considerava
improbabile, e che invece compare, richiede molti bit. [Minimizzare la
cross-entropia su un corpus e minimizzare la lunghezza del file compresso sono
quindi la stessa istruzione, espressa in due linguaggi diversi]{.pt-matita}.
L'equivalenza vale per i modelli che assegnano una probabilità all'intera
sequenza, cioè per i modelli autoregressivi, che prevedono la parola
successiva. Il modello a maschera calcola la probabilità di ogni parola coperta
conoscendo tutte le altre: questa non è la probabilità della frase, e non
definisce un codice. Le perdite contrastive, quelle di distillazione e quelle
di riduzione di ridondanza, descritte nelle {doc}`quattro
famiglie </AutoSupervisione/famiglie>`, non ne definiscono alcuno. La lettura
in termini di compressione riguarda dunque il pre-addestramento generativo, e
non l'auto-supervisione nel suo insieme.

Da qui si compie un passo ulteriore, e non piccolo: se addestrare un modello
vuol dire comprimere, una teoria della compressione è anche una teoria
dell'apprendimento, e c'è chi ha provato a leggerla come una teoria
dell'intelligenza.

## Un fondo esiste, e non tutti lo toccano

Prima della teoria, consideriamo un esperimento breve, che chiunque può
ripetere. Costruiamo una lingua con una regola sola. Ha quattro lettere, due
«vocali» e due «consonanti», e dopo una consonante viene quasi sempre una
vocale, come dopo una vocale viene quasi sempre una consonante. La tabella
delle transizioni è costruita in modo che le quattro lettere compaiano con la
stessa frequenza, ed è questo il punto dell'esperimento: chi si limita a
contare le lettere non trova nessuna regolarità, perché tutta la struttura sta
nel passaggio da una lettera alla successiva.

Proviamo poi a scrivere duecentomila lettere di quella lingua nel modo più
corto possibile, con quattro modelli diversi e con due compressori di uso
comune, per vedere chi raggiunge il fondo, cioè la lunghezza minima che la
lingua consente in media, e chi no.

```python
import lzma
import zlib
from collections import defaultdict
from math import log2
from random import Random

# Una lingua con una regola sola: dopo una consonante arriva quasi sempre una
# vocale, e viceversa. La tabella ha somma 1 anche per COLONNE, quindi le
# quattro lettere escono ugualmente frequenti: contarle non serve a niente, e
# tutto quello che c'e' da capire sta nel passaggio da una all'altra.
REGOLA = {
    "a": {"a": 0.05, "e": 0.05, "r": 0.35, "t": 0.55},
    "e": {"a": 0.05, "e": 0.05, "r": 0.55, "t": 0.35},
    "r": {"a": 0.35, "e": 0.55, "r": 0.05, "t": 0.05},
    "t": {"a": 0.55, "e": 0.35, "r": 0.05, "t": 0.05},
}
LETTERE = sorted(REGOLA)
N = 200_000


def genera(n, seme=0):
    """Estrae n lettere dalla sorgente. Il seme e' fissato: il testo non cambia."""
    r, seq = Random(seme), ["a"]
    for _ in range(n - 1):
        p, soglia, cumulata = REGOLA[seq[-1]], r.random(), 0.0
        for lettera in LETTERE:
            cumulata += p[lettera]
            if soglia < cumulata:
                seq.append(lettera)
                break
    return "".join(seq)


def entropia(p):
    return -sum(q * log2(q) for q in p if q > 0)


def bit_per_lettera(testo, ordine):
    """Quanto costa scrivere il testo con un modello che impara leggendolo.

    Non c'e' nessun modello da spedire a parte: chi legge rifa' gli stessi
    conteggi sulle lettere gia' viste, quindi il prezzo di imparare sta DENTRO
    questo numero e non accanto.
    """
    conte = defaultdict(lambda: dict.fromkeys(LETTERE, 1))   # Laplace
    totale = defaultdict(lambda: len(LETTERE))
    bit = 0.0
    for i, lettera in enumerate(testo):
        contesto = testo[max(0, i - ordine):i]
        bit -= log2(conte[contesto][lettera] / totale[contesto])
        conte[contesto][lettera] += 1
        totale[contesto] += 1
    return bit / len(testo)


testo = genera(N)
grezzo = testo.encode("ascii")

# Il fondo: la sorpresa media di una lettera SAPENDO la precedente. Le quattro
# lettere sono equiprobabili, quindi la media sulle righe pesa 1/4 ciascuna.
fondo = sum(entropia(list(REGOLA[s].values())) for s in LETTERE) / len(LETTERE)

# L'oracolo: conosce la tabella dall'inizio e non impara niente. Serve a
# separare due cose che altrimenti si confondono, cioe' quanto costa IMPARARE
# la regola e quanto costa il fatto che proprio QUESTO testo, sorteggiato,
# sia un po' piu' sorprendente della media.
bit = -log2(1 / len(LETTERE))
for prima, dopo in zip(testo, testo[1:]):
    bit -= log2(REGOLA[prima][dopo])
oracolo = bit / len(testo)

print(f"il fondo della sorgente     {fondo:.4f} bit per lettera")
print(f"chi la regola la sapeva     {oracolo:.4f}")
print(f"nessun modello              {log2(len(LETTERE)):.4f}")
for ordine in (0, 1, 2):
    print(f"modello di ordine {ordine}         {bit_per_lettera(testo, ordine):.4f}")
print(f"zlib                        {len(zlib.compress(grezzo, 9)) * 8 / N:.4f}")
print(f"lzma                        {len(lzma.compress(grezzo)) * 8 / N:.4f}")
```

```text
il fondo della sorgente     1.4367 bit per lettera
chi la regola la sapeva     1.4398
nessun modello              2.0000
modello di ordine 0         2.0001
modello di ordine 1         1.4402
modello di ordine 2         1.4411
zlib                        1.8010
lzma                        1.6885
```

Per interpretare queste misure servono altri tre numeri: quanto varia, da un
testo estratto all'altro, il costo di chi conosce già la regola; dopo quante
lettere i due modelli che imparano si avvicinano al fondo; e quanti bit, secondo
la teoria classica, si spendono per imparare la regola.

```python
# Di quanto oscilla il costo medio dell'oracolo da un testo sorteggiato
# all'altro: la deviazione standard del costo per lettera divisa per la
# radice di N (le lettere vicine sono quasi indipendenti, e qui basta).
costi = [-log2(REGOLA[prima][dopo]) for prima, dopo in zip(testo, testo[1:])]
media = sum(costi) / len(costi)
varianza = sum((c - media) ** 2 for c in costi) / (len(costi) - 1)
print(f"scarto tipico dell'oracolo      {(varianza / len(costi)) ** 0.5:.4f}")


def lettere_per_avvicinarsi(testo, ordine, margine=0.05):
    """Dopo quante lettere il costo medio accumulato scende entro `margine`
    bit dal fondo. Stesso modello di bit_per_lettera, fermato a meta' strada."""
    conte = defaultdict(lambda: dict.fromkeys(LETTERE, 1))
    totale = defaultdict(lambda: len(LETTERE))
    bit = 0.0
    for i, lettera in enumerate(testo, 1):
        contesto = testo[max(0, i - 1 - ordine):i - 1]
        bit -= log2(conte[contesto][lettera] / totale[contesto])
        conte[contesto][lettera] += 1
        totale[contesto] += 1
        if bit / i <= fondo + margine:
            return i


for ordine, liberi in ((1, 12), (2, 48)):
    # il conto classico: (parametri liberi / 2) * log2(N) / N bit per lettera
    print(f"ordine {ordine}: entro 0.05 dal fondo dopo "
          f"{lettere_per_avvicinarsi(testo, ordine)} lettere, "
          f"prezzo previsto {liberi / 2 * log2(N) / N:.4f}")
```

```text
scarto tipico dell'oracolo      0.0023
ordine 1: entro 0.05 dal fondo dopo 1821 lettere, prezzo previsto 0.0005
ordine 2: entro 0.05 dal fondo dopo 3535 lettere, prezzo previsto 0.0021
```

Il **fondo** è la sorpresa media di una lettera quando si conosce la lettera
che la precede. Non si ottiene da un esperimento, ma si calcola direttamente
dalla tabella delle transizioni. In questa lingua ogni lettera dipende soltanto
dalla precedente, e perciò conoscere anche quelle prima non servirebbe a
niente. Su testi estratti da questa lingua nessun codice, per quanto ingegnoso,
spende in media meno di $1{,}4367$ bit per lettera.

Si tratta però di un limite sulla media della sorgente, e non su *questa*
particolare stringa. Chi conoscesse il modo in cui queste duecentomila lettere
sono state generate potrebbe scriverle con un programma di poche righe (il
seme, la tabella e il ciclo), cioè con pochissimi bit per lettera. Quel
programma, però, contiene un'informazione che nessun compressore può ricavare
guardando il testo.

`````{tab} Elementare

Ogni riga stampata corrisponde a un modo diverso di scrivere lo stesso testo.
Il numero accanto dice quanti bit servono in media per ogni lettera, cioè
quante domande con risposta sì o no bisogna fare per indovinarla.

Chi non sa niente spende due bit per lettera: le lettere possibili sono
quattro, e per individuarne una bastano due domande. Chi si limita a contare
quante volte compare ogni lettera non risparmia niente, perché le quattro
lettere compaiono tutte lo stesso numero di volte. Ha cercato la regola nel
posto sbagliato, e la ricerca stessa richiede qualche bit: spende infatti un
decimillesimo di bit in più di chi non sa niente.

Chi guarda la lettera precedente ha cercato nel posto giusto, perché dopo una
consonante viene quasi sempre una vocale. Arriva vicinissimo a chi conosceva la
regola fin dall'inizio, e la piccola differenza, quattro decimillesimi di bit,
è ciò che gli è costato impararla leggendo: nelle prime righe non sapeva ancora
niente, e lì ha speso più bit.

Chi guarda le due lettere precedenti ha una memoria più grande del necessario,
e questo lo penalizza. Deve imparare sedici casi invece di quattro, senza
trovarci niente di più, perché nella lingua la regola riguarda soltanto la
lettera precedente: per questo spende più bit di chi ne guarda una sola.

Nemmeno chi conosceva la regola raggiunge esattamente il fondo. Queste
duecentomila lettere sono state estratte a caso, e sono risultate un poco più
sorprendenti della media: i tre millesimi di bit in più dipendono
dall'estrazione, e un altro testo prodotto dalla stessa lingua ne darebbe
qualcuno di più o di meno.

I due compressori di uso comune, `zlib` e `lzma`, sono programmi ben fatti,
scritti da esperti, ma non sanno niente di questa lingua. Cercano pezzi di
testo già comparsi, li trovano quasi sempre corti, e risparmiano qualcosa senza
avvicinarsi al fondo. La regola la trova soltanto un modello che ha la forma
adatta a rappresentarla.

`````

`````{tab} Superiore

L'oracolo conosce la catena di Markov e non impara nulla, eppure spende
$1{,}4398$, tre millesimi sopra il fondo. La differenza è dovuta alla
fluttuazione del campionamento: su $N = 2 \cdot 10^5$ lettere lo scarto tipico
del costo medio è $0{,}0023$ bit (la deviazione standard del costo per lettera
divisa per $\sqrt{N}$, trascurando la correlazione fra costi vicini, che qui è
piccola), e tre millesimi corrispondono a poco più di uno scarto. Chi confronta
un modello direttamente con il fondo teorico attribuisce all'apprendimento
anche questo scarto, senza accorgersene; il costo dell'apprendimento va quindi
misurato rispetto all'oracolo, sullo stesso testo.

Il modello di ordine 0 spende $2{,}0001$. La matrice delle transizioni ha somma
uno anche per colonne, quindi la distribuzione stazionaria è uniforme e le
frequenze marginali non portano informazione. Lo stimatore di Laplace spende
qualche bit per stimarle, senza trovarvi alcuna struttura.

Il modello di ordine 1 ha la stessa forma della sorgente, una catena del primo
ordine, e arriva a $1{,}4402$, quattro decimillesimi sopra l'oracolo. Questa
differenza è il costo dell'apprendimento, ed è compresa nel numero perché il
codice stima i parametri mentre legge. Il risultato classico di Rissanen
{cite}`rissanen1978modeling` ne prevede l'entità: un codice che stima $k$
parametri liberi spende per simbolo circa $\tfrac{k}{2}\log_2 N / N$ bit più
dell'oracolo. Qui $k = 12$ (quattro contesti, con tre probabilità libere
ciascuno, perché la quarta è fissata dal vincolo di somma uno), e la previsione
è $0{,}0005$ contro i $0{,}0004$ osservati. La formula è asintotica e sovrastima
un poco, ma l'ordine di grandezza è corretto.

Il modello di ordine 2 ha $k = 48$ parametri liberi distribuiti in sedici
contesti, e nessuna struttura in più da catturare. Spende $1{,}4411$, cioè
$0{,}0013$ sopra l'oracolo, più del triplo dell'ordine 1, senza alcun
vantaggio. La formula prevede $0{,}0021$ e questa volta sovrastima di più,
perché presuppone che ogni parametro sia stimato su tutti i dati, mentre
ciascun contesto vede soltanto la propria parte. È il rasoio di Occam misurato
in bit, cioè la regola per cui a parità di risultato si preferisce la
spiegazione più semplice: un modello più ricco del necessario spende di più
senza guadagnare nulla. Il paragrafo sul prezzo del modello riprende questo
punto, perché è quello in cui la tesi rischia di cadere.

`zlib` e `lzma` codificano le ripetizioni letterali del testo già letto. In
duecentomila lettere su quattro simboli le ripetizioni brevi non mancano, e
fanno risparmiare $0{,}2$ e $0{,}3$ bit per lettera ($1{,}8010$ e $1{,}6885$
contro $2$). La regola della sorgente, però, è una legge di probabilità sulla
lettera successiva, e non ha la forma di una ripetizione.

`````

La media finale, però, non dice in quale momento ciascun modello spende i suoi
bit. La {numref}`fig-il-codice-si-accorcia` mostra le tre curve man mano che il
testo scorre: tutte partono da due bit, cioè dalla condizione di chi non sa
niente, e da lì in poi si separano. Il modello di ordine 1 arriva a cinque
centesimi di bit dal fondo dopo $1821$ lettere; quello di ordine 2 ne richiede
$3535$, quasi il doppio, e alla fine del testo è ancora un po’ più in alto. Il
ritardo è la forma visibile del suo costo, perché sedici contesti si riempiono
di dati più lentamente di quattro.

```{figure} ../figures/il-codice-si-accorcia.svg
:name: fig-il-codice-si-accorcia
:alt: Tre curve mostrano quanti bit per lettera costa scrivere il testo man mano che le lettere scorrono, con le lettere lette in scala logaritmica. Tutte e tre partono da 2 bit, cioè da nessuna conoscenza. Il modello di ordine 0 resta piatto a 2 bit e non impara niente. Il modello di ordine 1 scende rapidamente verso la linea tratteggiata del fondo teorico, 1,4367 bit, e si ferma a 1,4402. Il modello di ordine 2 scende più lentamente, perché ha sedici contesti da riempire invece di quattro: per portarsi a 0,05 bit dal fondo gli servono 3.535 lettere contro 1.821, cioè circa il doppio, e si assesta poco sopra, a 1,4411.
:width: 85%

Il costo dell'apprendimento, sostenuto durante la lettura. Ogni curva è il
costo medio per lettera accumulato dall'inizio del testo: il modello che non ha
la forma giusta resta sempre in alto, quello che ce l'ha scende verso il fondo,
e quello con una forma troppo ricca impiega più tempo, e alla fine di questo
testo è ancora un po’ più in alto.
```

```{admonition} Che cosa insegna il fondo
:class: tip
[Il fondo lo raggiunge il modello che ha la forma della regola, e non il più
grande né il più generico]{.pt-matita}. Il principio vale per ogni modello di
apprendimento; qui lo si misura in bit invece che in accuratezza.
```

## Il programma più corto

Nella lingua a quattro lettere il fondo si può calcolare perché abbiamo
costruito noi la sorgente e ne conosciamo la regola. Nel mondo reale la regola
non è nota, e la domanda diventa allora se esista un fondo anche quando non
sappiamo che cosa stiamo osservando.

La risposta è sì, e ci sono arrivate tre persone, per tre strade diverse, nel
giro di due anni: Ray Solomonoff, che cercava una teoria dell'induzione
{cite}`solomonoff1964formal`; Andrej Kolmogorov, che cercava una definizione di
informazione indipendente dalla probabilità {cite}`kolmogorov1965three`; e
Gregory Chaitin, allora uno studente {cite}`chaitin1966length`. Alla misura
che hanno proposto è rimasto il nome di Kolmogorov, lo stesso matematico che
nel 1933 aveva dato alla probabilità i suoi tre assiomi: trent'anni dopo
averla fondata su basi solide, cercava un modo di misurare l'informazione
senza ricorrere a essa.

`````{tab} Elementare

Prendi due fogli, ciascuno pieno di un milione di cifre.

Sul primo ci sono le cifre di $\pi$, una dopo l'altra. Sul secondo c'è un
milione di cifre estratte da un'urna, una alla volta e a caso. I due fogli si
somigliano: hanno la stessa lunghezza, lo stesso aspetto disordinato, e in
tutti e due le dieci cifre compaiono all'incirca lo stesso numero di volte. A
giudicarli dall'aspetto, sono la stessa cosa.

Adesso prova a dettarli al telefono a un amico che ha davanti un computer. Per
il primo foglio bastano poche parole, «stampa il primo milione di cifre di pi
greco», perché esiste un programma di qualche riga che le produce tutte. Per il
secondo non puoi fare di meglio che leggergli le cifre una per una: nessun
programma corto le produce, perché non c'è nessuna ragione per cui la cifra
successiva debba essere proprio quella.

La lunghezza della dettatura più corta possibile è la misura che cercavamo, e
porta il nome del matematico russo che è uno dei tre ad averla pensata:
**complessità di Kolmogorov**. Misura quanto il foglio è complicato, e non
quanto sembra complicato: il primo foglio sembra caotico ma è semplicissimo, il
secondo è caotico per davvero. Ne deriva un fatto scomodo: un foglio di
cifre casuali è la cosa più *complessa* che esista, perché per descriverlo non
si può fare di meglio che ricopiarlo. Complesso, in questo senso, non vuol dire
interessante.

La misura riguarda il singolo foglio, e non l'urna da cui viene. Se per
combinazione dall'urna uscisse un milione di zeri, quel foglio si detterebbe in
tre parole, pur essendo uscito a caso. Il fondo della lingua a quattro
lettere misura quanto un'urna sorprende in media; la lunghezza della dettatura
riguarda invece il singolo foglio che ne esce. Sono quindi due misure diverse.
Quando l'urna è semplice da descrivere, in media danno quasi lo stesso numero;
su un singolo foglio, invece, possono essere lontanissime.

La dettatura corta si può leggere anche in termini di probabilità. Se una
scimmia battesse programmi a caso sulla tastiera del computer, il foglio di
$\pi$ uscirebbe molto più spesso di quello dell'urna, perché per ottenerlo
basta azzeccare un programma corto. La probabilità che un foglio esca in questo
modo corrisponde, salvo una piccola differenza, alla brevità della sua
dettatura: più la dettatura è corta, più il foglio è probabile. Indovinare e
accorciare sono di nuovo la stessa cosa.

Restano due obiezioni.

La prima è che la misura dipenda dal computer dell'amico. Ne dipende, ma
pochissimo: se il suo computer usa un'altra lingua, gli detti prima le
istruzioni per capire la tua, e queste istruzioni sono sempre le stesse,
qualunque sia la lunghezza del foglio.

La seconda è che un buon programma di compressione potrebbe fare meglio. Anche
un file compresso, però, è una dettatura, purché si dettino due cose: il file
compresso e il programma che lo decomprime, altrimenti dall'altra parte nessuno
può ricostruire il foglio. Per questo nessun compressore può fare meglio della
dettatura più corta, che per definizione non è più lunga di nessun'altra.

Questa misura ha però un limite, stabilito da un teorema: la lunghezza della
dettatura più corta non si può calcolare. Un computer più potente non
cambierebbe nulla, perché un programma che, dato un foglio qualsiasi, trovi il
programma più corto che lo produce non esiste e non può esistere. Per sapere
che un programma è il più corto bisognerebbe provare tutti quelli più brevi, e
alcuni programmi non finiscono mai. Il
fondo quindi esiste, ma è un metro con cui confrontarsi sapendo che non lo si
raggiungerà mai, e non una procedura per raggiungerlo.

`````

`````{tab} Superiore

Fissata una macchina universale $U$, si definisce **complessità di
Kolmogorov** di una stringa $x$ la lunghezza del programma più corto che,
eseguito da $U$, stampa $x$ e si arresta:

$$
K_U(x) \;=\; \min\{\, |p| \;:\; U(p) = x \,\}.
$$

(Qui $K$ indica la complessità. Nell’{doc}`apertura del capitolo
</AutoSupervisione/overview>` e nelle {doc}`quattro famiglie
</AutoSupervisione/famiglie>` la stessa lettera indicava il numero delle
possibilità di una scelta, delle classi di un'etichetta o dei candidati della
perdita contrastiva.)

Si intende la variante *prefix*, nella quale si richiede anche che nessun
programma sia prefisso di un altro; ciò equivale a dire che $U$ riconosce la
fine del programma senza segnali esterni. La variante serve per la
disuguaglianza di Kraft, $\sum_x 2^{-K(x)} \le 1$, e quindi per due risultati:
il legame con l'entropia di Shannon e la regola della catena con un errore
costante. Il limite per i compressori e la non computabilità valgono anche per
la complessità senza quella richiesta.

La dipendenza da $U$ è innocua grazie al **teorema di invarianza**: per due
macchine universali $U$ e $V$ esiste una costante $c_{U,V}$, che dipende dalle
due macchine ma non da $x$, tale che $|K_U(x) - K_V(x)| \le c_{U,V}$. La
costante è la lunghezza di un interprete dell'una scritto per l'altra (la
maggiore delle due, perché ne serve uno per verso). Per questo si scrive
semplicemente $K(x)$, sottintendendo «a meno di una costante additiva».

Per l'argomento che segue servono tre fatti.

Il primo lega $K$ a qualsiasi compressore reale. Se $C$ è un algoritmo di
compressione senza perdita, per ogni $x$ vale

$$
K(x) \;\le\; |C(x)| \;+\; K(C) \;+\; O(1),
$$

perché un programma che stampa $x$ si può sempre scrivere nella forma «ecco il
decompressore $C^{-1}$, ecco i dati $C(x)$, eseguilo». (Nella variante prefix
occorre anche che l'uscita di $C$ sia un codice prefisso, oppure che il
programma ne dichiari la lunghezza, il che aggiunge un termine
$O(\log |C(x)|)$.) La complessità di Kolmogorov è quindi il limite inferiore di
ogni compressore possibile, includendo nella lunghezza il codice del
decompressore: nessun compressore può fare meglio, e chi vi si avvicina lo fa
perché ha trovato una struttura reale nei dati.

Il secondo fatto lega $K$ all'entropia di Shannon, cioè al fondo della lingua a
quattro lettere. Per una sorgente $P$ computabile vale

$$
0 \;\le\; \mathbb{E}_{x \sim P}[K(x)] - H(P) \;\le\; K(P) + O(1),
$$

cioè il valore atteso di $K$ non scende mai sotto l'entropia, e la supera al
più della complessità della sorgente stessa {cite}`grunwald2004shannon`. Lo
scarto massimo misura la lunghezza della descrizione di $P$, e non è una
costante universale. Le due quantità sono nozioni diverse di informazione,
l'una riferita al singolo oggetto e l'altra alla distribuzione. Su una
sorgente semplice come la lingua a quattro lettere il fondo di Shannon e il
fondo algoritmico quasi coincidono, mentre su *una* stringa estratta a caso
possono divergere di molto.

Il legame con la previsione ha un enunciato preciso, il teorema di codifica di
Levin. La probabilità a priori universale di $x$,
$m(x) = \sum_{p \,:\, U(p) = x} 2^{-|p|}$, cioè la probabilità che un
programma scritto a caso, un bit dopo l'altro, stampi $x$, soddisfa
$-\log_2 m(x) = K(x) + O(1)$ {cite}`livitanyi2019kolmogorov`. Prevedere con
$m$ e comprimere con il programma più corto sono quindi la stessa operazione a
meno di una costante, e su questo risultato si fonda l'induzione di
Solomonoff. L'equivalenza, però, vale per un ideale. La funzione $m$ non è
calcolabile, ma soltanto approssimabile dal basso, e non è nemmeno una
distribuzione in senso stretto, perché la somma dei suoi valori è minore di
uno; nessun modello eseguibile, quindi, coincide con quel predittore.

Il terzo fatto è che $K$ non è computabile: nessun algoritmo, dato $x$,
restituisce $K(x)$. Il risultato segue dall'indecidibilità del problema della
fermata ed è già presente in Kolmogorov e Solomonoff. A Chaitin, dieci anni
dopo, si deve la sua conseguenza più famosa, la versione algoritmica
dell'incompletezza {cite}`chaitin1974limitations`. Per ogni sistema formale $F$
coerente e capace di dimostrare gli enunciati veri della forma «esiste un
programma più corto di $c$ che stampa $x$» (l'aritmetica di Peano e ZFC lo
sono) esiste una costante $c_F$, dell'ordine della complessità di $F$ stesso,
tale che $F$ non dimostra $K(x) > c_F$ per nessuna stringa.

Il paradosso che ne deriva va enunciato in due parti, perché riguarda due fatti
distinti. Che quasi tutte le stringhe siano incomprimibili si dimostra con un
conteggio di una riga: i programmi più corti di $n$ bit sono meno delle
stringhe lunghe $n$, e quindi quasi nessuna stringa ha un programma molto più
corto di sé. Che per nessuna stringa, oltre la soglia $c_F$, lo si possa
dimostrare è invece il risultato di Chaitin.

Vanno infine tenute distinte $K(x)$ e la quantità di struttura di $x$: una
stringa casuale ha $K$ massima e struttura nulla. $K(x)$ non indica dove passa
il confine fra la regola e il rumore; a separarli è la lunghezza minima in due
parti, oggetto della funzione di struttura di Kolmogorov. L'osservazione ha
una conseguenza pratica: MDL, il criterio che ne discende, nasce nei primi
lavori di Rissanen come codice in due parti, e per questo serve a scegliere un
modello, mentre $K$ da sola non servirebbe. Le formulazioni successive
sostituiscono le due parti con un codice unico per l'intera famiglia di modelli
(una mistura bayesiana, la massima verosimiglianza normalizzata, il codice
prequenziale del paragrafo «Il prezzo del modello»), e Peter Grünwald le
raccoglie sotto il nome di MDL raffinato {cite}`grunwald2004tutorial`.

`````

[La descrizione più corta è il rasoio di Occam in una forma che si può mettere
in un programma]{.pt-matita}: fra due spiegazioni degli stessi dati si
preferisce quella che si scrive con meno bit. La {doc}`sezione sull'overfitting
</MachineLearning/overfitting-validazione>` aveva enunciato il rasoio come una
massima («a parità di spiegazione, vince la più semplice») e poi l'aveva reso
operativo con la regolarizzazione, che penalizza i pesi grandi. La complessità
di Kolmogorov indica quale sia la penalità *giusta*: la lunghezza della
descrizione.

Da questa idea nascono due criteri di uso pratico, che al posto della macchina
universale adottano una famiglia concreta di modelli. Il primo è la **lunghezza
minima di descrizione** (*minimum description length*), o MDL
{cite}`rissanen1978modeling`. Fra tutti i modelli della famiglia, cioè fra
tutti i valori dei parametri $\theta$, sceglie quello che minimizza la somma di
due lunghezze in bit: quella della descrizione del modello e quella dei dati
$x$ scritti con l'aiuto di quel modello. In formula,
$\hat{\theta} = \arg\min_\theta \big[L(\theta) + L(x \mid \theta)\big]$. Il
secondo criterio, il **messaggio di lunghezza minima** (*minimum message
length*), o MML, era arrivato allo stesso risultato dieci anni prima, partendo
dalle probabilità che si assegnano ai modelli prima di vedere i dati, cioè per
una via bayesiana {cite}`wallace1968information`. Lo stesso criterio spiega
l'esperimento della lingua a quattro lettere, in cui il modello di ordine 2
perdeva perché i suoi parametri in più costavano più bit di quanti ne facessero
risparmiare sui dati.

## Mezzo milione di euro per un file più piccolo

Se comprimere vuol dire capire, un concorso di compressione è un esame di
intelligenza, e c'è chi ha preso questa conclusione alla lettera.

Matt Mahoney propose la compressione come prova in un intervento del 1999, il
cui titolo riassume già la tesi: la compressione di testo come prova per
l'intelligenza artificiale {cite}`mahoney1999text`. Secondo il suo
ragionamento, per prevedere la parola successiva in un testo scritto da persone
bisogna sapere di che cosa il testo parla; quindi un compressore che supera
tutti gli altri sul linguaggio naturale deve contenere qualcosa di simile a una
conoscenza del mondo.

Nel 2006 Marcus Hutter ha finanziato un premio che porta il suo nome e che
ricompensa chi comprime un estratto di Wikipedia meglio di chi l'ha preceduto.
L'estratto era all'inizio di cento megabyte, ed è dal 2020 di un miliardo di
byte, in un file che si chiama `enwik9`. Il montepremi nominale è passato
da cinquantamila a cinquecentomila euro: chi accorcia il record
dell’$x\%$ riceve l’$x\%$ del montepremi, cioè cinquemila euro per ogni punto
percentuale, e sotto l'uno per cento non riceve niente. La dimensione del file
segue una stima di Mahoney, a cui il premio rimanda: un gigabyte corrisponde
all'incirca alla quantità di lingua che una persona elabora in una vita, fra
testi letti e scritti, parole dette e ascoltate. La motivazione dichiarata è la
tesi di Mahoney: se comprimi il testo meglio dei tuoi predecessori, il tuo
programma è con ogni probabilità più intelligente di quelli che hanno scritto
loro.

Oltre al premio, Hutter ha proposto insieme a Shane Legg una definizione
formale di intelligenza, detta **intelligenza universale** (*universal
intelligence*), costruita sugli stessi concetti {cite}`legg2007universal`: la
capacità di un agente di raggiungere obiettivi in una gamma molto ampia di
ambienti, ciascuno pesato in base alla sua semplicità.

`````{tab} Elementare

L'esame si svolge in tutti i mondi possibili. In ciascun mondo l'agente deve
raggiungere i suoi obiettivi e accumula punti, e alla fine i punti di tutti i
mondi si sommano. I mondi però non contano tutti allo stesso modo: quelli che
si descrivono in poche righe pesano molto, quelli che richiedono un trattato
quasi niente, e ogni domanda con risposta sì o no che serve in più per
descriverli dimezza il loro peso. Per questo esame è intelligente chi ottiene
buoni risultati soprattutto nei mondi semplici.

Il voto, però, dipende dalla lingua in cui si scrivono le descrizioni: se la si
cambia, cambiano anche i mondi che sembrano semplici, e due agenti possono
scambiarsi di posto in classifica. L'esame, poi, non si può nemmeno correggere,
perché i mondi sono infiniti e, come per i fogli di cifre, la descrizione più
corta di ciascuno non si sa calcolare.

`````

`````{tab} Superiore

Si definisce intelligenza universale di un agente $\pi$ la quantità

$$
\Upsilon(\pi) \;=\; \sum_{\mu \in E} 2^{-K(\mu)}\, V^{\pi}_{\mu},
$$

dove $E$ è l'insieme degli ambienti computabili con ricompensa totale limitata,
$V^{\pi}_{\mu} = \mathbb{E}\big[\sum_i r_i\big] \le 1$ è la ricompensa totale
attesa che $\pi$ accumula nell'ambiente $\mu$, e $2^{-K(\mu)}$ è il peso
dell'ambiente, con $K$ la complessità di Kolmogorov rispetto a una macchina di
riferimento $U$. La definizione ha due limiti. In primo luogo
$\Upsilon$ non è computabile, perché non lo è $K$. In secondo luogo dipende da
$U$: la costante additiva del teorema di invarianza diventa un fattore
moltiplicativo sui pesi, e gli autori riconoscono che, cambiando la macchina di
riferimento, l'ordine fra due agenti può cambiare, un problema che lasciano
aperto.

`````

[La definizione di Legg e Hutter porta il rasoio di Occam dentro la nozione
stessa di intelligenza]{.pt-matita}, e con esso il presupposto che il mondo sia
fatto in modo da premiare le ipotesi brevi.

## Comprimere insieme: l'argomento di Sutskever

Finora la compressione è servita come metro: dice quanto un modello ha capito,
ma non spiega perché un modello che impara a indovinare parole coperte finisca
per saperne di biologia. La spiegazione che colma questo salto viene da un
intervento di Ilya Sutskever, *An Observation on Generalization*, tenuto al
Simons Institute di Berkeley il 14 agosto 2023 {cite}`sutskever2023observation`,
di cui non esiste una versione scritta. Per seguirla bastano i concetti già
introdotti: la previsione come compressione, il programma più corto e il rasoio
di Occam misurato in bit.

L'apprendimento supervisionato dispone di una teoria della generalizzazione: se
l'errore sull'insieme di addestramento è basso e gli esempi sono molti rispetto
alla capacità della famiglia di modelli (misurata, ad esempio, dalla dimensione
VC o dalla complessità di Rademacher), con alta probabilità è basso anche
l'errore su dati nuovi. Queste garanzie, che fornisce {doc}`la teoria
dell'apprendimento </TeoriaApprendimento/overview>`, dipendono tutte da una
condizione che si dimentica sempre di dichiarare: gli esempi di prova e quelli
di addestramento devono essere estratti, in modo indipendente, dalla stessa
distribuzione. Se questa condizione è rispettata, il teorema si applica, e
raccogliere più dati è una strada sicura.

Per l'auto-supervisione non esisteva niente di simile. Si ottimizza un
obiettivo, come indovinare la parola coperta, e ci si aspetta che ne migliori
un altro del tutto diverso, come rispondere a domande di biologia. Senza una
teoria che lo giustificasse, questo passaggio aveva l'aria di un trucco di
prestigio.

L'argomento comincia da un caso in cui la garanzia esiste. C'è un modo di
imparare senza etichette che, come l'apprendimento supervisionato, *deve*
funzionare, e il suo esempio più antico è il cifrario a sostituzione, in cui
ogni lettera del messaggio viene sostituita da un'altra. Chi riceve il
messaggio cifrato non conosce la chiave.

Su un messaggio abbastanza lungo, tuttavia, la chiave si trova lo stesso,
perché la lingua in chiaro ha le sue regolarità: alcune lettere sono
frequenti, alcune coppie ricorrono spesso, altre non compaiono mai. Esiste un
solo modo di rimettere le lettere al loro posto che rispetti tutte queste
regolarità insieme. Per trovarlo non serve nessun esempio già risolto: basta
pretendere che il risultato somigli a un testo scritto nella lingua vera.

Il procedimento si generalizza, e prende il nome di **far combaciare le
distribuzioni** (*distribution matching*). Si prendono due raccolte di dati non
appaiate, ad esempio frasi inglesi da una parte e frasi francesi dall'altra,
che non sono traduzioni le une delle altre. Si cerca poi la trasformazione
che, applicata alla prima raccolta, produce qualcosa che somiglia
statisticamente alla seconda. Detta così sembra una richiesta debole;
con frasi lunghe, invece, è molto stringente, perché le condizioni da
rispettare sono tantissime e possono bastare a determinare quasi del tutto la
trasformazione.

Sutskever racconta di essere arrivato a questa idea in modo indipendente nel
2015, e di esserne stato entusiasta per una ragione precisa: per la prima volta
si poteva dire qualcosa di matematicamente rigoroso sull'apprendimento non
supervisionato.

Il limite di questo caso è che è artificiale: nessuno addestra i modelli in
questo modo, e serve un'ipotesi forte, cioè che esista una trasformazione
semplice. Il secondo caso elimina l'artificio, e ha la proprietà notevole di
contenere il primo.

`````{tab} Elementare

Parti domani, e devi preparare due valigie. Nella prima va una grande quantità
di roba qualsiasi, che in sé non ti interessa; nella seconda vanno le poche
cose che ti servono.

Se le prepari insieme, in un bagaglio solo, porti una volta sola, invece che
due, le cose che servono a tutte e due (il caricabatterie, il dentifricio,
l'adattatore della spina), e il bagaglio unico pesa meno della somma delle due
valigie. Se le due valigie non hanno niente in comune, il bagaglio unico pesa
quanto le due valigie separate, e provare non ti è costato niente.

Lo stesso peso si può calcolare anche in un altro modo: prima si pesa la
valigia grande, poi ciò che resta da aggiungere per la piccola quando la
grande è già chiusa. Se tutto ciò che serve per la piccola è già nella grande,
la piccola non aggiunge nessun peso. I due calcoli danno lo stesso risultato,
salvo i pochi grammi necessari per ricontrollare che cosa c'è già dentro, e
questi grammi non raddoppiano se raddoppia la roba.

Nessuno, però, sa applicare direttamente il secondo modo di calcolare: ciò che
resta da aggiungere dipende da che cosa ti chiederanno all'arrivo, e quando
chiudi il bagaglio non lo sai ancora. Sai applicare invece il primo, cioè
mettere dentro tutto e far pesare il bagaglio il meno possibile. E siccome i
due calcoli danno lo stesso peso, [chi prepara bene il bagaglio unico ha
preparato bene, senza saperlo, anche la valigia piccola]{.pt-matita}. Nel peso
entrano anche le istruzioni per fare la valigia, che pesano sempre lo stesso,
qualunque sia la quantità di roba.

Fuor di metafora, la grande quantità di roba in sé inutile è il testo di
internet, le poche cose che servono sono il compito a cui tieni, e preparare un
bagaglio solo è il pre-addestramento. Il peso è la lunghezza della descrizione
compressa: un bagaglio leggero è un file corto, e riesce a scrivere un file
corto solo chi sa prevedere che cosa contiene. Preparato alla perfezione, il
bagaglio unico sarebbe una scommessa che nel peggiore dei casi finisce in
pari; chi lo prepara nella realtà, però, non è perfetto, e può capitare che lo
riempia male. Il guadagno è pari a quanto la prima valigia conteneva già della
seconda, e non lo decidi tu: lo decide il mondo, cioè dipende dal fatto che il
testo scritto dalle persone contenga qualcosa di biologia.

L'argomento ha una seconda parte. A preparare la valigia, qui, non è una
persona che ragiona, ma la discesa del gradiente, cioè il metodo con cui una
rete corregge i propri pesi a piccoli passi. La stessa rete, con pesi diversi,
esegue procedimenti diversi: i pesi sono il suo programma, e la rete è la
macchina che lo esegue. Addestrarla equivale a cercare, fra i tanti modi
possibili di preparare quella valigia, quello che occupa meno spazio. È una
ricerca cieca e limitata, ma è pur sempre una ricerca fra programmi, e per
questo valgono di nuovo le considerazioni sui programmi corti.

Secondo Sutskever, qui sta una delle ragioni per cui le reti grandi funzionano
meglio, e non ha niente a che vedere con la quantità di memoria: una rete più
grande prova più modi di preparare la valigia, e quindi si avvicina di più al
modo ideale, che nessuno può superare.

`````

`````{tab} Superiore

Consideriamo dapprima il caso facile in forma esplicita. Dati due corpora non
appaiati, si cerca $F$ tale che
$\operatorname{distr}(F(X)) \approx \operatorname{distr}(Y)$. Il vincolo è
tanto più stringente quanto più alta è la dimensione delle realizzazioni: il
numero di condizioni che $F$ deve soddisfare cresce con la dimensione, mentre i
suoi gradi di libertà non crescono, e quando le prime superano i secondi la
soluzione tende a essere unica. Il confronto fra vincoli e incognite è ciò che
rende risolvibili i cifrari a sostituzione, ma resta un argomento di
plausibilità, e non un teorema: un numero di vincoli superiore a quello delle
incognite produce sovradeterminazione, non unicità, e restano comunque le
simmetrie della distribuzione bersaglio. L'ipotesi forte, che rende artificiale
il caso, è che una $F$ semplice esista.

Siano ora $X$ il corpus non etichettato e $Y$ i dati del compito a valle. Nella
lettura di Sutskever l'ideale teorico dell'apprendimento non supervisionato è
la **complessità di Kolmogorov condizionata** $K(Y \mid X)$, cioè la lunghezza
del programma più corto che stampa $Y$ disponendo di $X$ come ingresso
ausiliario. Per ogni compressore $C$ che possa usare $X$ vale, come nel caso
non condizionato,

$$
K(Y \mid X) \;\le\; |C(Y \mid X)| \;+\; K(C) \;+\; O(1),
$$

quindi $K(Y \mid X)$ è la soluzione a rimpianto minimo: nessuna procedura può
estrarre da $X$ un aiuto maggiore per comprimere $Y$.

Il passaggio operativo è la **regola della catena** per la complessità
algoritmica:

$$
K(X, Y) \;=\; K(X) \;+\; K(Y \mid X) \;\pm\; O(\log K(X, Y)),
$$

dove il termine d'errore va inteso nei due sensi (nella forma con errore
costante il condizionale si prende rispetto al programma più corto di $X$, e
non rispetto a $X$ nudo, cioè $K(X,Y) = K(X) + K(Y \mid X^*) + O(1)$). La
formula si legge così: [comprimere $X$ e $Y$ insieme non è sostanzialmente
diverso dal comprimere prima $X$ e poi $Y$ sfruttando $X$]{.pt-matita}. Ne
segue la scelta pratica: non si sa addestrare un modello che ottimizzi
direttamente il condizionale, mentre si sa addestrarne uno sul congiunto, ed è
ciò che fa la massima verosimiglianza su un corpus grande. Scritto in bit, con
$x_{1:N}$ che indica la sequenza ottenuta mettendo in fila $X$ e $Y$, e con la
fattorizzazione autoregressiva usata da un transformer, l'obiettivo della
massima verosimiglianza diventa

$$
L(x_{1:N} \mid \theta) \;=\; -\sum_{i=1}^{N} \log_2 p_\theta(x_i \mid x_{<i}),
$$

e una **codifica aritmetica** (*arithmetic coding*) lo trasforma in un file
della stessa lunghezza, a meno di un paio di bit di arrotondamento. La perdita
che si minimizza durante l'addestramento e la lunghezza di descrizione sono
quindi lo stesso numero, e per questo si indicano con la stessa lettera. Il
teorema di codifica di sorgente non basterebbe a stabilirlo, perché riguarda la
lunghezza attesa e fornisce una disuguaglianza, non un'uguaglianza su una
stringa particolare. (Qui $L(\cdot)$ è una lunghezza in bit, e non la
dimensione di un latente; e $X$ e $Y$ sono stringhe, non matrici, per cui
restano in carattere tondo.)

Il passaggio che chiude l'argomento va scritto per esteso, perché non segue
direttamente dalla regola della catena: minimizzare $K(X,Y)$ non dice come il
totale si ripartisca fra i due addendi. Sia $C$ un compressore con rimpianto
$\varepsilon$ sul congiunto, cioè tale che $|C(X,Y)| \le K(X,Y) + \varepsilon$.
Per la regola della catena il secondo membro vale
$K(X) + K(Y \mid X) + \varepsilon$, a meno del termine logaritmico. Siccome la
disuguaglianza precedente dà $|C(X)| \ge K(X) - K(C) - O(1)$, il costo
incrementale dell'aggiunta di $Y$ a un $X$ già compresso soddisfa

$$
|C(X, Y)| - |C(X)| \;\le\; K(Y \mid X) + \varepsilon + K(C) +
O(\log K(X, Y)).
$$

Qui $C$ va inteso come il programma che addestra il modello e comprime con il
codice prequenziale discusso nel paragrafo sul prezzo del modello: la sua
descrizione (architettura, algoritmo di addestramento, seme) non cresce con i
dati. Se invece i pesi addestrati facessero parte di $C$, $K(C)$ li conterrebbe
e potrebbe raggiungere la dimensione dei dati, come accade nel codice in due
parti discusso nello stesso paragrafo. Con questa lettura, dei due termini che
si aggiungono a $\varepsilon$ uno è una costante vera, la descrizione del
compressore, mentre l'altro, quello della regola della catena, cresce come il
logaritmo dei dati. Nessuno dei due cresce quanto i dati stessi, e questo
basta: diviso per la lunghezza di $Y$, l'eccesso tende a zero, purché $|Y|$
cresca più in fretta di $\log K(X, Y)$. In questo passaggio il rimpianto sul
congiunto, che si sa minimizzare addestrando, diventa rimpianto sul
condizionale, che è la grandezza d'interesse. Il rimpianto sul condizionale è
$|C(Y \mid X)| - K(Y \mid X)$, cioè il numero di bit spesi per $Y$, disponendo
di $X$, oltre il minimo necessario; qui $|C(Y \mid X)|$ è il costo incrementale
$|C(X, Y)| - |C(X)|$.

Il secondo pilastro dell'argomento è che la rete è una macchina, e la discesa
del gradiente è una ricerca nello spazio dei programmi che quella macchina può
eseguire: una ricerca debolissima rispetto all'enumerazione universale, ma
sufficiente perché il richiamo alla teoria algoritmica non resti vuoto. Ne
deriva la spiegazione che Sutskever dà del successo delle reti grandi: più
sono grandi, più si avvicinano al compressore di Kolmogorov, e quindi minore
è il loro rimpianto.

`````

## Il rimpianto, che è la parte che regge tutto

Il termine tecnico dell'argomento è rimpianto (*regret*), lo stesso che
{doc}`Quando i dati cambiano </MachineLearning/dati-che-cambiano>` usa per
l'apprendimento che procede un esempio alla volta. Là misurava quanto un
algoritmo che impara strada facendo sbaglia in più della migliore scelta fissa,
valutata a posteriori. Qui misura quanti bit un compressore spende in più del
migliore possibile per scrivere i dati $Y$ del compito disponendo dei dati non
etichettati $X$, cioè $|C(Y \mid X)| - K(Y \mid X)$. È la quantità che mette
l'auto-supervisione alla pari con l'apprendimento supervisionato, ed è anche la
più fraintesa.

Il rimpianto non misura quanto sei bravo: [misura quanta parte del valore
contenuto nei dati non etichettati ti è sfuggita]{.pt-matita}. Un rimpianto
basso equivale alla certezza che nessun altro, con un compressore migliore del
tuo, avrebbe potuto ricavare da quei dati più aiuto di quanto ne hai ricavato
tu.

La forza della garanzia sta in ciò che non richiede, e in particolare non
richiede che i dati non etichettati siano utili. Possono contenere la
risposta, oppure essere inservibili, oppure non contenere niente del tutto (al
limite, simboli estratti a caso con probabilità uguali): tu non lo sai, e non
hai modo di saperlo in anticipo. Con un algoritmo a rimpianto basso, però,
secondo Sutskever puoi dormire tranquillo in tutti i casi, perché sai di aver
fatto il meglio possibile con i dati che avevi. È una garanzia di tipo diverso
da quella dell'apprendimento supervisionato e, per un algoritmo che abbia
davvero un rimpianto basso, altrettanto solida: là si garantisce un risultato,
qui si garantisce di non aver sprecato niente.

La garanzia, però, ha un limite: il principio per cui nel peggiore dei casi si
finisce in pari è una proprietà del compressore ideale, che per definizione è
sempre il migliore possibile. Una rete reale, trovata con la discesa del
gradiente, non ha questa garanzia: può succedere che un pre-addestramento su
dati estranei lasci il modello peggiore del punto di partenza. Il rimpianto
basso è la proprietà che si vorrebbe avere, ma nessuno ha dimostrato che una
rete la possieda: è un'ipotesi, non un risultato.

Il rimpianto risponde anche all'obiezione più frequente: che cosa succede se
in quei dati non c'è niente? Se le lettere uscissero a caso da un'urna, ogni
algoritmo auto-supervisionato fallirebbe, e non per un difetto
dell'algoritmo, ma perché non ci sarebbe niente da imparare. Il rimpianto è la
quantità che distingue i due casi, cioè «non ho trovato niente perché non sono
capace» da «non ho trovato niente perché non c'era niente».

Accanto al rimpianto serve una seconda quantità, che dice quanto c'era da
guadagnare. Il divario fra la lunghezza dei dati compressi separatamente e
quella dei dati compressi insieme, misurato con il compressore ideale, si
chiama **informazione mutua algoritmica** (*algorithmic mutual information*), e
corrisponde a quanto i dati non etichettati contengono già del compito che
interessa. Questo divario è il massimo guadagno che il pre-addestramento possa
dare: un compressore migliore ne estrae una parte maggiore, nessun compressore
può crearlo dove non c'è, e il rimpianto è la parte che non è stata estratta.

```{admonition} Un corollario inatteso, sulle architetture
:class: tip
Se una rete è una macchina capace di simularne un'altra, al costo della sua
descrizione, inventare un'architettura migliore deve essere difficile, e per
una ragione precisa: quasi ogni architettura nuova può essere imitata da quella
vecchia, e quindi il guadagno è nullo. I progressi veri avvengono solo quando
un collo di bottiglia strutturale impedisce la simulazione. L'esempio che
Sutskever porta è il passaggio dalle reti ricorrenti al transformer: una rete
ricorrente fatica a implementare un transformer perché tutto il passato deve
attraversare uno stato nascosto di dimensione fissa. Sutskever ne trae poi la
conseguenza più interessante: con uno stato nascosto abbastanza grande, forse
una rete ricorrente tornerebbe competitiva. È la strada che percorrono i due
capitoli sull’{doc}`attenzione lineare </AttenzioneLineare/overview>` e sugli
{doc}`state space model </StateSpaceModel/overview>`.
```

## Perché la prova va cercata nelle immagini

Un'obiezione seria a questa tesi è poco citata, e a sollevarla per primo è
chi l'ha proposta. Sui modelli di linguaggio la teoria della compressione non
si può mettere alla prova, perché il loro comportamento si spiega anche senza
di essa. Questi modelli approssimano la distribuzione condizionata del testo
che si trova in rete, e l'apprendimento da pochi esempi si spiega osservando
che un documento con uno schema ripetuto tende a continuare con lo stesso
schema: la spiegazione non ricorre alla compressione, e vale lo stesso.
C'è di più: nel testo qualunque compito si può riscrivere come previsione della
parola successiva, e quindi in questo dominio, almeno in superficie,
apprendimento supervisionato e auto-supervisionato si somigliano.

Serviva un dominio in cui quella scorciatoia non fosse disponibile, e questo
dominio sono le immagini. Da qui nasce **iGPT** {cite}`chen2020generative`. Si
prende un'immagine, la si dispone come una sequenza di pixel, si riduce ogni
pixel a uno di cinquecentododici colori e si addestra un transformer a
indovinare il pixel successivo: è lo stesso compito dei modelli di linguaggio,
con i pixel al posto delle parole. Poi si congela la rete, perché non impari
più, si sceglie lo strato che dà i risultati migliori, vi si appoggia sopra un
classificatore lineare e se ne misura l'accuratezza: è il sondaggio lineare.

Su CIFAR-10, una raccolta di sessantamila immagini da 32 pixel per lato divise
in dieci categorie, il sondaggio lineare arriva al $96{,}3\%$, meglio di una
rete convoluzionale addestrata con le etichette. Le due curve, poi, quella
della bravura nell'indovinare il pixel successivo e quella dell'accuratezza del
classificatore lineare, salgono insieme. [Se migliora il predittore, migliora
anche la rappresentazione]{.pt-matita}, senza che nessuno abbia mai detto alla
rete che cosa sia un gatto. (Scongelando la rete e
rifinendola completamente si arriva al $99{,}0\%$, ma a quel punto si tratta di
addestramento con le etichette e non più di un sondaggio, e il risultato non
dimostra la stessa cosa.)

Sutskever presenta iGPT come una prova di principio costosa, e non come un
metodo pratico. Il modello che ottiene quel $96{,}3\%$ ha infatti un miliardo e
quattrocento milioni di parametri, e lavora sulle immagini di CIFAR-10 alla
loro risoluzione originale di 32 pixel per lato. Su ImageNet, dove le immagini
vanno rimpicciolite per entrare nella finestra di contesto, lo stesso modello
arriva al $69{,}0\%$ di sondaggio lineare solo comprimendo l'ingresso e
concatenando le uscite di più strati: un risultato vicino a quello dei metodi
contrastivi dell'epoca, ma inferiore ai migliori.

Resta un aspetto che la teoria non spiega, e Sutskever lo dichiara apertamente:
la compressione non richiede affatto che le rappresentazioni interne diventino
linearmente separabili, cioè leggibili con un semplice classificatore lineare.
La separabilità lineare è un risultato in più, e non una conseguenza della
teoria. La teoria predice invece che il modello si lasci rifinire bene, perché
comprimere insieme è già una rifinitura approssimativa, eseguita con un metodo
di ricerca mediocre. Eppure la separabilità lineare si presenta sempre, e su di
essa si basa tutta la pratica del sondaggio lineare, descritta in {doc}`Il
collasso e la misura </AutoSupervisione/collasso-e-misura>`.

C'è anche un altro fatto, misurato ma non spiegato: i modelli che indovinano il
pixel successivo producono rappresentazioni che un classificatore lineare
separa meglio di quelle dei modelli addestrati a ricostruire i pixel
mascherati, alla maniera di BERT. La spiegazione che Sutskever azzarda è che,
quando si copre una frazione dei pixel, il quindici per cento nell'esperimento,
quasi tutte le previsioni si possono risolvere guardando un po’ prima e un po’
dopo; indovinare il pixel successivo, invece, obbliga a tenere conto anche
della struttura lontana. Ciò che cambia è la difficoltà della previsione più
difficile. Rispondendo a una domanda, Sutskever aggiunge che lo stesso sospetto
dovrebbe valere per i modelli di diffusione, e questo, se fosse vero,
renderebbe il mistero più grande invece che più piccolo.

La fonte di questo argomento è di un tipo poco comune. Quello di Berkeley è un
intervento orale, seguito dalle domande del pubblico, e non un articolo
sottoposto a revisione: le formule stanno in diapositive commentate a voce, e
alcune affermazioni sui limiti della teoria (il costo di calcolo, i modelli di
diffusione, l'ordine dei dati) vengono dalle risposte alle domande e non dalla
relazione. Le disuguaglianze, però, non dipendono da quell'intervento:
risalgono a Kolmogorov e Solomonoff, e si trovano nei testi di riferimento del
settore {cite}`livitanyi2019kolmogorov`. La novità dell'intervento, e il motivo
per cui se ne parla, è l'idea di applicarle al pre-addestramento.

## Le prove, e quanto valgono

Dal 2023 esistono due misure che mettono alla prova la tesi, e rispondono a
domande diverse. La prima chiede quanto valga un modello di linguaggio usato
come compressore, anche fuori dal suo ambito {cite}`deletang2024language`; la
seconda chiede l'inverso, cioè se, fra modelli diversi, quello che comprime
meglio sia anche il più bravo {cite}`huang2024compression`.

`````{tab} Elementare

Un gruppo di DeepMind ha preso un grande modello di linguaggio, addestrato
quasi soltanto su testo, e lo ha usato come compressore: il modello dice quanto
si aspetta ogni pezzo, e un congegno trasforma le sue attese in bit, secondo la
regola delle sorprese (un pezzo atteso richiede pochi bit, un pezzo inatteso ne
richiede molti). Sul gigabyte di Wikipedia il file scende a meno di un decimo
della dimensione originale, mentre `gzip`, il compressore presente su ogni
computer, si ferma a quasi la metà. Il risultato è ottenuto su testo, cioè sul
terreno del modello, che per giunta aveva già letto un po’ di quella Wikipedia
durante l'addestramento.

La sorpresa è che il modello supera i formati creati apposta
anche su piccoli pezzi di fotografie e di registrazioni di voce, che quasi
certamente non comparivano fra i testi letti durante l'addestramento. Ci sono
però due riserve. I pezzi sono corti, e su pezzi così corti il formato per le
immagini rende meno di quanto potrebbe; inoltre la misura non tiene conto delle
dimensioni del modello, che è la questione più seria di tutte. C'è infine una
prova di controllo: su dati scritti a caso il file cresce, perché dove non c'è
struttura nessuno riesce a comprimere.

La seconda misura riguarda trentuno modelli di linguaggio pubblici. Per
ciascuno si è misurato quanto comprime testi scritti dopo il suo addestramento,
che quindi non poteva aver letto, e si è confrontato questo numero con i voti
dello stesso modello in dodici prove d'esame. I modelli che comprimono meglio
prendono voti migliori, e i punti si dispongono quasi lungo una retta.

`````

`````{tab} Superiore

Delétang e colleghi usano Chinchilla, un modello con settanta miliardi di
parametri addestrato essenzialmente su testo, come predittore all'interno di un
codificatore aritmetico. Tutte le misure sono eseguite su blocchi da 2048 byte,
la lunghezza che il modello elabora in una volta: per ImageNet si tratta di
rettangoli di 32 per 64 pixel in scala di grigio, per LibriSpeech di circa 64
millisecondi di parlato. Su `enwik9` il modello scende all’$8{,}3\%$ della
dimensione originale, contro il $48{,}1\%$ di `gzip` sugli stessi blocchi. Il
risultato va letto con una riserva: l'addestramento di Chinchilla comprende
Wikipedia, e `enwik9` è un'istantanea di Wikipedia, quindi quell’$8{,}3\%$ non
misura la compressione di un testo certamente mai visto.

Su ImageNet il modello scende al $48{,}0\%$, mentre PNG si ferma al $61{,}7\%$;
su LibriSpeech scende al $21{,}0\%$, mentre FLAC si ferma al $30{,}3\%$, sempre
a blocchi. Gli autori ritengono possibile, ma improbabile, che immagini e suoni
fossero presenti nei dati di addestramento, codificati in caratteri in qualche
pagina. Sui blocchi corti PNG rende meno di quanto potrebbe (sull'immagine
intera scende al $58{,}5\%$), mentre FLAC no (sul file intero sale al
$30{,}9\%$), e il confronto vale quindi per quelle condizioni. Su dati casuali
lo stesso modello dà $100{,}8\%$, cioè il file cresce: dove non c'è struttura,
nessun compressore riesce a comprimere.

```{admonition} Una discrepanza dentro l'articolo, dichiarata
:class: note
L'abstract e l'introduzione di quell'articolo riportano per il modello
$43{,}4\%$ su ImageNet e $16{,}4\%$ su LibriSpeech, contro $58{,}5\%$ di PNG e
$30{,}3\%$ di FLAC; la tabella 1 dello stesso articolo dà invece $48{,}0\%$ e
$21{,}0\%$, e i due numeri dell'abstract non compaiono in nessuna cella. La
suddivisione in blocchi non basta a spiegarli, perché nella tabella il modello
compare solo a blocchi da 2048 byte. I due termini di confronto dell'abstract
vengono a loro volta da condizioni diverse: $58{,}5\%$ è PNG sull'immagine
intera (a blocchi vale $61{,}7\%$), $30{,}3\%$ è FLAC a blocchi (sul file
intero vale $30{,}9\%$). Qui si usano i numeri della tabella a blocchi, gli
unici confrontabili riga per riga nelle stesse condizioni: il modello supera
PNG di $13{,}7$ punti e FLAC di $9{,}3$. Il verso della conclusione non cambia
con nessuna delle coppie di numeri, mentre la sua entità sì, e chi rifà il
confronto ha diritto di sapere quale coppia sta usando.
```

Huang e colleghi, quattro ricercatori fra la HKUST e Tencent, considerano
trentuno modelli pubblici di organizzazioni diverse e confrontano due
grandezze: quanto ciascun modello comprime un corpus esterno (pagine web
recenti per la conoscenza, codice Python per la programmazione, articoli di
matematica per la matematica) e quali risultati ottiene su dodici prove nelle
stesse tre aree. I corpora sono stati scelti fra testi più recenti dei dati
di addestramento dei modelli, per evitare che la compressione premi la
memorizzazione, e la misura è in bit per carattere, perché i bit per token non
sono confrontabili fra tokenizzatori diversi.

Il coefficiente di correlazione di Pearson fra bit per carattere e punteggio
medio vale $-0{,}931$ complessivamente, e area per area $-0{,}935$ per la
conoscenza, $-0{,}937$ per il codice e $-0{,}953$ per la matematica. Il
coefficiente assume valori fra $-1$ e $+1$ e raggiunge gli estremi solo quando
i punti stanno su una retta, quindi $-0{,}93$ indica un legame forte. Forte,
però, non vuol dire esatto: il quadrato del coefficiente indica che resta
fuori circa un settimo della variabilità dei punteggi. Il segno è negativo
perché a un numero minore di bit corrisponde un modello migliore.

`````

Il secondo risultato è notevole, ma va letto con precisione. Afferma che,
[all'interno della famiglia dei modelli linguistici attuali, la compressione è
un ottimo indicatore]{.pt-matita}: un numero che si ottiene da testo grezzo,
senza etichette e senza costruire una prova d'esame, e che ordina i modelli
come li ordinerebbero dodici prove d'esame. Non afferma invece che comprimere
*sia* essere intelligenti, per la stessa ragione per cui il fatto che le
persone alte pesino di più non rende l'altezza una definizione del peso.

## Il prezzo del modello

L'obiezione più seria, che è anche il punto in cui l'argomento si separa dalle
sue versioni entusiaste, è che il compressore va spedito insieme al file,
altrimenti chi lo riceve non sa decomprimerlo. Nelle misure di Delétang e
colleghi e di Huang e colleghi il modello resta escluso, e le loro percentuali
e i loro «bit per carattere» sono calcolati a modello dato. Nella lingua a
quattro lettere, invece, il costo del modello era incluso, perché il modello
imparava leggendo e chi riceveva poteva ripetere gli stessi conteggi. Se lo si
include anche nelle altre misure, il risultato cambia molto.

`````{tab} Elementare

Tu e io concordiamo un dizionario di abbreviazioni: «AS» sta per
«apprendimento auto-supervisionato», e così via. I miei messaggi diventano
molto più corti. Qualcuno, però, ti deve consegnare il dizionario, e se è più
grande di tutti i messaggi che ci scriveremo in vita nostra, nel complesso ho
allungato le cose invece di accorciarle.

È la situazione del modello da settanta miliardi di parametri. Ogni parametro è
un numero, e per scriverlo servono almeno due byte: settanta miliardi di numeri
occupano centoquaranta miliardi di byte, cioè centoquaranta gigabyte. Per
scrivere il gigabyte di Wikipedia in ottantatré megabyte, meno di un decimo,
devi prima consegnare quel dizionario. Tenendo conto di tutto, quindi, quel
modello non ha compresso Wikipedia, ma l'ha resa centoquaranta volte più
grande. Perché un dizionario così diventasse conveniente, il messaggio dovrebbe
essere almeno centocinquanta volte più lungo: ogni gigabyte di testo fa
risparmiare poco più di novecento megabyte, e i centoquaranta gigabyte del
dizionario si recuperano solo dopo un centinaio e mezzo di gigabyte di testo.

Esiste però un secondo modo di fare il calcolo, che rende giustizia a chi
impara: invece di consegnare il dizionario, lo si costruisce strada facendo.
Si chiama **codice prequenziale** (*prequential code*), e funziona così. Io ti
mando il primo pezzo del messaggio senza abbreviazioni e tu lo leggi; a quel
punto tutti e due abbiamo visto le stesse parole e possiamo ricavarne le stesse
abbreviazioni, ciascuno per conto suo. Poi ti mando il pezzo successivo, già
abbreviato. Nessun dizionario viene mai spedito, eppure alla fine ne abbiamo
tutti e due uno identico, e il costo di averlo costruito sta nei primi pezzi,
che erano più lunghi.

Un'abbreviazione è utile solo se indovina parole che nel messaggio devono
ancora arrivare: quelle costruite su misura per le righe già lette non
accorciano niente. Per questo all'inizio si può anche perdere, e più il
dizionario è capiente più si perde: dopo tre righe lo si riempie di sigle che
non torneranno mai più, e i primi pezzi risultano più lunghi che se si fosse
scritto tutto per esteso. La perdita si recupera dopo, se il messaggio è
abbastanza lungo.

È lo stesso calcolo della lingua a quattro lettere, in cui il modello che
guardava la lettera precedente spendeva quattro decimillesimi di bit in più di
chi conosceva già la regola. Quei quattro decimillesimi erano il costo del
dizionario, che nessuno ha spedito: chi scriveva e chi leggeva se lo sono
costruito leggendo.

`````

`````{tab} Superiore

Il calcolo a modello dato, $-\log_2 p_\theta(x)$ con $\theta$ supposto noto al
ricevente, non è una lunghezza di descrizione. La lunghezza di descrizione vera
è quella in due parti di MDL, $L(\theta) + L(x \mid \theta)$, e su una rete
grande il primo termine domina tutto. Lo stesso articolo di DeepMind riporta la
colonna corretta per il codice in due parti: contando i parametri a due byte
ciascuno, in mezza precisione, il rapporto di compressione di Chinchilla 70B su
`enwik9` passa da $8{,}3\%$ a $14\,008{,}3\%$, cioè $(|C(x)| + 2P)/|x|$ con
$P = 7 \cdot 10^{10}$ parametri {cite}`deletang2024language`. Gli autori
osservano che con modelli di queste dimensioni un rapporto corretto non banale
si ottiene solo su insiemi di dati dell'ordine dei terabyte, e che il codice
prequenziale darebbe risultati migliori per le reti con molti parametri. Non lo
misurano, perché richiede di addestrare il modello in linea anche in
decodifica, con un costo di calcolo troppo alto per quelle dimensioni.

La soluzione sta nel cambiare codice, più che nel correggere il conteggio dei
byte. Il codice *prequenziale*, o in linea, non trasmette mai i parametri.
Fissati gli istanti di riaddestramento $1 = t_0 < t_1 < \dots < t_S = n$, la
sua lunghezza è

$$
L_{\text{preq}}(y_{1:n} \mid x_{1:n}) \;=\; t_1 \log_2 |\mathcal{Y}| \;-\;
\sum_{s=1}^{S-1} \log_2 p_{\hat\theta_{t_s}}
\bigl(y_{t_s+1:t_{s+1}} \mid x_{t_s+1:t_{s+1}}\bigr),
$$

dove $\hat\theta_{t_s}$ è il parametro appreso sui soli dati fino a $t_s$ e
$|\mathcal{Y}|$ è il numero di etichette possibili, con cui si codifica il
primo blocco senza alcuna conoscenza, quando non si è ancora addestrato nulla
{cite}`blier2018description`. Chi decodifica riesegue lo stesso addestramento
sui dati già ricevuti e ottiene gli stessi parametri: non occorre trasmettere
nulla, e il costo dell'apprendimento ricade sui primi blocchi, quando il
modello non ha ancora imparato niente. (Nell'articolo il numero di etichette si
indica con $K$; qui no, perché $K$ indica già la complessità di Kolmogorov.)

I numeri di quell'articolo smentiscono nel modo più netto l'idea che una rete
con troppi parametri non possa comprimere. Su CIFAR-10, codificando le
etichette dei cinquantamila esempi, si ottiene:

| codice | lunghezza | rapporto | accuratezza |
|---|---|---|---|
| uniforme ($50\,000 \log_2 10$) | 166 kbit | 1 | 10% |
| pesi in `float32`, due parti | > 428 Mbit | > 2500 | 92,9% |
| variazionale | 89,0 kbit | 0,54 | 66,5% |
| prequenziale | 45,3 kbit | 0,27 | 93,3% |

Sulla tabella servono due precisazioni, utili a chi apre l'articolo. La riga in
due parti è un limite inferiore che conta i soli pesi e non i dati, e viene da
un altro lavoro: non riguarda la stessa rete della riga prequenziale, che è
invece quella degli autori. L'accuratezza della riga variazionale, inoltre, è
quella riportata nella loro tabella, mentre il testo dello stesso articolo, in
due punti, ne indica $61{,}6\%$.

Resta il fatto che due reti convoluzionali raggiungono quasi la stessa
accuratezza, $92{,}9\%$ e $93{,}3\%$, e che a parità di risultato una viene
valutata duemilacinquecento volte peggio del codice uniforme, l'altra quasi
quattro volte meglio. Fra le due conclusioni, «il deep learning contraddice il
rasoio di Occam» e «il deep learning lo rispetta», a decidere è la scelta del
codice, e non il modello.

La ragione profonda è che il codice prequenziale misura la generalizzazione: è
corto se il modello prevede bene i dati che non ha ancora visto, sommando su
tutte le dimensioni dell'insieme già osservato. Ha però un difetto noto, il
fenomeno del ritardo: all'inizio un'architettura grande va in sovradattamento
sui pochi dati disponibili, quindi i primi blocchi richiedono più bit del
codice uniforme, e lo svantaggio si recupera solo in seguito.

`````

Il codice prequenziale non è una finezza da teorici, e lo dimostra il fatto che
ci si arriva anche dalla pratica, senza nominarlo. Se si addestra un modello
con una sola passata sui dati, basta sommare le log-probabilità man mano che
l'addestramento procede, e quella somma, cambiata di segno, è già la lunghezza
dei dati compressi dal modello. È il codice prequenziale espresso in una riga,
e coincide con l'osservazione di Sutskever a Berkeley. Con una sola passata,
infatti, ogni esempio viene previsto da un modello che non l'ha ancora visto,
ed è questa condizione a rendere corretta la misura.

La lezione più generale va oltre la compressione. Due gruppi di ricerca seri
possono esaminare la stessa rete addestrata e concludere l'uno che comprime
magnificamente, l'altro che è un disastro, senza che nessuno dei due sbagli un
numero: cambia ciò che si include nel costo. Ogni volta che si legge «il
modello X comprime al tot per cento», [prima di chiedersi quanto comprime,
bisogna chiedersi se la misura include il modello]{.pt-matita}.

## Dove la tesi si ferma

La tesi ha sette punti deboli, e i primi tre non vengono dai critici: li
riconosce Sutskever stesso, nelle risposte alle domande che seguono il suo
intervento (uno di essi, l'ordine dei dati, lo solleva una persona del
pubblico, e lui lo accoglie).

Anzitutto la teoria ignora il costo di calcolo, e Sutskever stesso lo
definisce una debolezza pratica enorme: la teoria ragiona soltanto
sull'informazione, e mai sul tempo di calcolo. Ne segue che, dal punto di vista
di questa teoria, un modello autoregressivo, uno di diffusione e uno a energia
sono equivalenti, a meno di un fattore dieci o quindici nel calcolo. Siccome
nessuno può permettersi di sprecare un fattore quindici, la scelta è dettata da
considerazioni di cui la teoria non sa niente. L'esempio che Sutskever porta è
l’*universal transformer*, che riusa gli stessi pesi a ogni strato: è
un'ottima idea dal punto di vista dei bit, ma nessuno la usa, perché ogni
parametro, usato più volte, richiede molto calcolo.

Il punto più fragile è l'analogia con la ricerca fra programmi. Per il
compressore ideale l'ordine dei dati non conta, perché ogni volta enumera tutti
i programmi da capo. Per una rete, invece, conta molto, perché le scorciatoie
imparate all'inizio restano, e questo è un fatto sperimentale. Sutskever
accoglie l'obiezione senza attenuarla, e indica il punto in cui l'analogia si
rompe: la procedura di ricerca, che nel caso ideale ha un costo infinito e nel
caso reale è la discesa del gradiente.

La teoria, infine, considera un insieme di dati fisso: comprime un file
statico, mentre nell'uso reale, dopo l'addestramento, arrivano dati nuovi che
di fatto non finiscono mai, e Sutskever tratta l'insieme di prova come
infinito.
Se il materiale da comprimere non finisce mai, la dimensione del compressore
smette di contare, perché la si divide per una quantità che cresce senza
limite. Per questo il prezzo del modello è un'obiezione che vale per un file,
ma non chiude la questione: la sua forza dipende da una domanda da porre ogni
volta, cioè se i dati siano una quantità finita o un flusso che non si
esaurisce. Sutskever stesso presenta questo punto come una discrepanza da
chiarire, e non come una questione risolta.

Gli altri quattro punti sono le obiezioni più comuni.

Il primo riguarda il modo di contare i bit, di cui tratta il paragrafo sul
prezzo del modello: se non si specifica se la misura include il modello,
«comprime meglio» non è un'affermazione né vera né falsa.

Il secondo è che il fondo non è calcolabile. La complessità di Kolmogorov non è
una procedura, quindi non c'è modo di sapere quanto si è lontani dall'ottimo:
si possono soltanto confrontare due compressori fra loro. La teoria fornisce un
metro, ma mai una misura, e chi la usa come se fornisse una misura afferma più
di quanto possa sostenere.

Il terzo è che l'intelligenza, in gran parte, è compressione con perdita,
mentre tutta la teoria esposta riguarda la compressione senza perdita. Un
modello utile scarta il colore esatto del pixel in alto a sinistra e conserva
l'informazione «c'è un gatto»; un compressore senza perdita deve conservare
anche il pixel. Lo diceva anche Borges: pensare è dimenticare differenze. Presa
alla lettera, la lettura in chiave di compressione senza perdita chiede a un
modello di ricordarne di più, cioè di somigliare un po’ di più a Funes. Che il
pre-addestramento funzioni lo stesso è un fatto, e resta in parte non
spiegato.

Il quarto viene da chi misura l'intelligenza con un altro metro, ed è
l'obiezione più profonda, perché nasce da una definizione alternativa. Secondo
François Chollet l'intelligenza non è un'abilità, ma l’efficienza con cui si
acquisiscono abilità nuove, misurata tenendo conto dell'esperienza e delle
conoscenze pregresse che sono state necessarie {cite}`chollet2019measure`.

Con questo metro, un sistema che ha letto tutto internet e comprime benissimo
può avere un'intelligenza bassa, perché ogni sua abilità ha richiesto una
quantità enorme di esperienza. Su questa definizione Chollet ha costruito una
prova che chiede di risolvere problemi mai visti a partire da pochissimi
esempi. Le due letture non si contraddicono su nessun fatto, ma sul
significato delle parole: quando due persone discutono se un modello sia
intelligente, spesso usano due metri diversi senza dichiararlo.

Resta un punto che nessuna delle due letture nega, ed è forse la conclusione
più solida. Quanto ci si avvicini al fondo di una sorgente dipende da chi
comprime, e l'esperimento sulla lingua a quattro lettere lo ha misurato con sei
compressori diversi. Che un fondo esista, e che stia sotto la dimensione dei
dati grezzi, non dipende invece da nessun compressore: lo mostra per contrasto
il caso dei dati casuali, in cui il file compresso è risultato il $100{,}8\%$
dell'originale; lì il fondo coincide con la dimensione dei dati grezzi e
nessuno ha niente da guadagnare.

Se il mondo che ci circonda non fosse pieno di regolarità, ci troveremmo tutti
nella situazione di quei dati, e nessuna forma di intelligenza sarebbe
possibile. [La comprimibilità, prima che una proprietà della mente che
comprime, è una proprietà del mondo in cui viviamo]{.pt-matita}.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il personaggio di Borges che ricorda tutto non riesce a pensare, perché
  pensare vuol dire dimenticare le differenze che non contano. Un modello che
  impara a memoria gli esempi ha lo stesso problema.
- Prevedere bene e comprimere bene sono la stessa cosa: chi sa che cosa
  aspettarsi può scrivere le sorprese invece delle parole, e le sorprese sono
  poche. Il fatto viene dalla teoria dell'informazione, e in questa forma
  vale per i modelli che indovinano la parola successiva, non per tutti gli
  esercizi dell'auto-supervisione.
- Per ogni sorgente esiste un fondo: nessun compressore, in media, può
  spendere meno di così, e lo raggiunge solo chi ha la forma adatta a
  rappresentarne la regola. Nella lingua a quattro lettere lo raggiunge il
  modello che guarda la lettera precedente; il modello che ne ricorda due
  spende di più senza guadagnare niente, e `zlib` e `lzma`, che cercano
  ripetizioni, restano a metà strada. È il rasoio di Occam misurato in bit.
- Da qui nasce la tesi che comprimere bene voglia dire capire. C'è chi ha
  messo in palio cinquecentomila euro per chi comprime Wikipedia meglio dei
  predecessori, e chi ha usato la tesi per spiegare perché il
  pre-addestramento funziona.
- La garanzia non dice «funzionerà», ma «non ho sprecato niente»: nessuno, con
  un compressore migliore del mio, avrebbe ricavato da quei dati più aiuto di
  quanto ne ho ricavato io. Vale anche quando i dati non contengono niente di
  utile, e per questo è una garanzia seria; vale però per il bagaglio preparato
  alla perfezione, e che una rete lo prepari così è una speranza, non un
  risultato dimostrato.
- Le prove ci sono: un modello di linguaggio addestrato su testo comprime
  immagini e suoni, a pezzi corti, meglio dei formati creati apposta (gli
  autori ritengono improbabile che ne avesse visti), e fra trentun modelli
  quelli che comprimono meglio vanno meglio anche nelle prove d'esame. La prova
  cercata di proposito è del 2020: una rete addestrata soltanto a indovinare il
  pixel successivo impara a riconoscere il contenuto delle immagini, e più
  diventa brava a indovinare, meglio lo riconosce.
- Bisogna però controllare se nel calcolo è incluso il dizionario. Contando
  anche il modello necessario per decomprimere, quello da settanta miliardi di
  parametri non ha rimpicciolito Wikipedia, ma l'ha resa centoquaranta volte
  più grande. Il calcolo diventa favorevole solo se il modello si costruisce
  durante la lettura, senza mai spedirlo.
- Resta infine un punto scomodo: pensare è dimenticare, mentre la tesi
  riguarda sempre una compressione che non perde niente. Su questo punto la
  tesi non ha ancora una risposta.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La cross-entropia è una lunghezza di codice solo per i modelli che
  assegnano una probabilità all'intera sequenza, cioè per i modelli
  autoregressivi: il linguaggio mascherato fornisce una pseudo-verosimiglianza,
  e le perdite contrastive, di distillazione e di riduzione di ridondanza
  non definiscono alcun codice. La lettura in termini di compressione riguarda
  quindi il pre-addestramento generativo.
- La complessità di Kolmogorov $K(x)$ (nella variante *prefix*) è la
  lunghezza del programma più corto che stampa $x$. È definita a meno di una
  costante additiva (teorema di invarianza), limita dal basso ogni compressore
  reale ($K(x) \le |C(x)| + K(C) + O(1)$), in media non scende sotto
  l'entropia di Shannon e la supera al più di $K(P)$ per sorgenti computabili,
  e non è computabile. La variante *prefix* serve alla disuguaglianza di Kraft,
  al legame con l'entropia e alla regola della catena con errore costante. Il
  teorema di codifica di Levin, $-\log_2 m(x) = K(x) + O(1)$ per la
  probabilità a priori universale $m$, afferma che prevedere con $m$ e
  comprimere coincidono a meno di una costante. La nozione nasce da tre
  proposte indipendenti: {cite}`solomonoff1964formal`,
  {cite}`kolmogorov1965three`, {cite}`chaitin1966length`.
- MDL {cite}`rissanen1978modeling` e MML {cite}`wallace1968information` sono
  la forma applicabile dello stesso criterio: si minimizza
  $L(\theta) + L(x \mid \theta)$ su una famiglia di modelli invece che su una
  macchina universale, nella forma in due parti dei primi lavori; l'MDL
  raffinato usa invece un codice unico per tutta la famiglia (mistura
  bayesiana, massima verosimiglianza normalizzata, codice prequenziale)
  {cite}`grunwald2004tutorial`. È il rasoio di Occam reso operativo, e la
  lingua a quattro lettere lo mostra: il modello di ordine 2 spende $1{,}4411$
  contro $1{,}4402$ dell'ordine 1, perché ha sedici contesti da stimare e
  nessuna struttura in più da catturare.
- L'argomento di Sutskever {cite}`sutskever2023observation` ha due parti. La
  prima è il far combaciare le distribuzioni: cercare $F$ con
  $\operatorname{distr}(F(X)) \approx \operatorname{distr}(Y)$ su due corpora
  non appaiati è un compito non supervisionato che, come quello supervisionato,
  *deve* riuscire, se la dimensionalità è abbastanza alta da rendere il vincolo
  quasi determinante (i cifrari a sostituzione si risolvono così). La seconda,
  che contiene la prima, è la compressione congiunta. L'ideale è $K(Y \mid X)$,
  ma per la regola della catena $K(X,Y) = K(X) + K(Y \mid X) \pm O(\log
  K(X,Y))$, e quindi basta comprimere tutto insieme, come fa la massima
  verosimiglianza su un corpus grande. Il passaggio da scrivere per esteso è
  che il costo incrementale $|C(X,Y)| - |C(X)|$ è al più $K(Y \mid X)$ più il
  rimpianto, più $K(C)$ e un termine logaritmico; l'eccesso per simbolo tende a
  zero se $C$ è il programma che addestra e comprime in linea (la cui
  descrizione non cresce con i dati) e se $|Y|$ cresce più in fretta di $\log
  K(X,Y)$. Il divario fra compressione congiunta e separata è l’informazione
  mutua algoritmica.
- La quantità garantita è il rimpianto, non la prestazione: un rimpianto basso
  equivale a dire che nessun compressore avrebbe estratto da $X$ più aiuto per
  $Y$. La garanzia vale anche quando $X$ è inutile (il caso limite dichiarato
  è la distribuzione uniforme), e questo la mette alla pari con quella
  dell'apprendimento supervisionato. È però una proprietà del compressore
  ideale: che una rete trovata con la discesa del gradiente abbia un rimpianto
  basso è un'ipotesi, non un risultato, e un pre-addestramento su dati
  estranei può lasciare il modello peggiore del punto di partenza.
- La convalida è stata cercata di proposito nelle immagini: sui modelli di
  linguaggio la tesi non è falsificabile, perché il loro comportamento si
  spiega anche come semplice distribuzione condizionata del testo. Di qui iGPT
  {cite}`chen2020generative`: previsione del pixel successivo su immagini a
  bassa risoluzione, con un sondaggio lineare la cui accuratezza sale insieme
  alla bravura del predittore ($96{,}3\%$ su CIFAR-10 con l'encoder congelato;
  il $99{,}0\%$ che si trova spesso citato è quello della rete rifinita
  completamente, cioè di un'altra prova). La separabilità lineare resta non
  spiegata e non discende dalla compressione; la teoria predice invece la
  buona riuscita della rifinitura.
- Prove empiriche: un modello di testo, su blocchi da 2048 byte, comprime
  immagini e audio meglio di PNG e FLAC ($48{,}0\%$ contro $61{,}7\%$,
  $21{,}0\%$ contro $30{,}3\%$, numeri della tabella e non dell'abstract), e
  su dati casuali non comprime affatto; su `enwik9` scende all’$8{,}3\%$, ma
  il suo addestramento comprendeva Wikipedia {cite}`deletang2024language`. Su
  31 modelli e 12 prove, con corpora più recenti dei dati di addestramento, la
  correlazione di Pearson fra bit per carattere e punteggio medio vale
  $-0{,}931$ complessivamente, e $-0{,}935$, $-0{,}937$ e $-0{,}953$ per
  conoscenza, codice e matematica {cite}`huang2024compression`.
- Il verdetto dipende da ciò che si include nel costo. Il calcolo a modello
  dato non è una lunghezza di descrizione: contando i parametri a due byte
  ciascuno nel codice in due parti, lo stesso Chinchilla 70B passa da
  $8{,}3\%$ a $14\,008{,}3\%$, e per un rapporto corretto non banale
  servirebbero dati dell'ordine dei terabyte. Il codice prequenziale non
  trasmette i parametri, ma li fa ricostruire al decodificatore riaddestrando
  il modello sui dati già inviati: su CIFAR-10 due reti che raggiungono quasi
  la stessa accuratezza danno un rapporto $>2500$ codificando i pesi in
  `float32` (limite inferiore ripreso da un altro lavoro, sui soli pesi) e
  $0{,}27$ in prequenziale {cite}`blier2018description`. Il suo difetto noto è
  il fenomeno del ritardo sui primi blocchi.
- Limiti dichiarati da Sutskever stesso, nelle risposte alle domande del
  pubblico: sono i tre più utili. La teoria ignora il costo di calcolo (una
  debolezza pratica enorme, a suo dire), e quindi rende indistinguibili i
  modelli autoregressivi, di diffusione e a energia, a meno di un fattore
  dieci-quindici nel calcolo. L'analogia fra discesa del gradiente e ricerca
  fra programmi si rompe sulla procedura di ricerca, tanto che per il
  compressore ideale l'ordine dei dati è irrilevante, mentre per una rete non
  lo è. La teoria, infine, considera un insieme di dati fisso, mentre l'insieme
  di prova si suppone infinito, e su dati che non finiscono la dimensione del
  compressore smette di contare (ed è il contrappeso al prezzo del modello).
- Limiti esterni. $K$ non è computabile, quindi si confrontano compressori fra
  loro, ma non si misura mai la distanza dall'ottimo; l'intelligenza è in larga
  parte compressione con perdita, mentre la teoria descritta è tutta senza
  perdita; e con la definizione alternativa di Chollet
  {cite}`chollet2019measure`, che misura l'efficienza nell'acquisire abilità
  nuove, un buon compressore addestrato su tutto internet può risultare poco
  intelligente. Il caso dei dati casuali ricorda infine che l'esistenza di
  qualcosa da comprimere è una proprietà della sorgente, mentre quanto ci si
  avvicini al suo fondo è una proprietà del compressore.
```

`````

L'auto-supervisione trova così la sua giustificazione più ambiziosa: non è un
espediente per quando le etichette mancano, ma il modo in cui si costruisce una
descrizione corta del mondo, e ha alle spalle una teoria di sessant'anni. Resta
però fuori dal quadro un caso rilevante. Comprimere un corpus è un'operazione
su dati che esistono già, e non dice che cosa fare quando bisogna procurarsi i
dati agendo, sbagliando e ricevendo in cambio un premio o una punizione.
Quanto conti questo caso lo discute
{doc}`Il dibattito sul rinforzo </AutoSupervisione/dibattito-rl>`.

[^funes]: Jorge Luis Borges, *Funes el memorioso*, apparso su «La Nación» il 7
    giugno 1942 e poi raccolto in *Ficciones* (1944). La frase in spagnolo è
    «Pensar es olvidar diferencias, es generalizar, abstraer».
