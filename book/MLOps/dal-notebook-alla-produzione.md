---
titolo_ricerca: "Dal notebook alla produzione: il machine learning in pratica"
descrizione: "Perché un modello nato in un notebook non è ancora un prodotto:
  ciclo di vita, riproducibilità, tracciamento degli esperimenti e debito
  tecnico."
---
# Dal notebook alla produzione

Il notebook ha quarantasette celle. Le celle sono i blocchi in cui il programma
è suddiviso, e si possono eseguire una alla volta, in qualunque ordine. Accanto
a ciascuna, un numero fra parentesi quadre dice che posto occupa, nell'ordine
delle esecuzioni, l'ultima volta in cui è stata eseguita (la dodicesima,
l'ottava), e in questo notebook quei numeri raccontano una storia sconfortante:
`[12]`, poi `[8]`, poi `[31]`, poi di nuovo `[9]`. Le celle sono state eseguite
in ordine sparso, avanti e indietro, per giorni, e il risultato di ieri sera
esiste soltanto nella memoria della sessione di lavoro, non nel file.

Ieri sera il modello dava un'accuratezza del 94%, e l'autrice è andata a
dormire soddisfatta. Stamattina una collega apre lo stesso file e preme
*Restart & Run All*: il comando cancella quella memoria e riesegue tutte le
celle dall'alto in basso, come farebbe una macchina che non sa nulla
dell'ordine in cui sono state eseguite. Dopo poche celle il comando si ferma
con un errore: una cella cerca un risultato calcolato in una cella che poi è
stata cancellata, e che quindi non esiste più. La collega la ripara, riprova, e
il comando si ferma di nuovo più in basso, dove un'altra cella cerca un file in
una cartella che esiste soltanto sul portatile dell'autrice.

La cella peggiore, però, è quella che non si interrompe affatto, perché nessun
errore avverte che qualcosa non va. Divide gli esempi fra dati di
addestramento e dati di prova estraendoli a caso (`train_test_split`) e sembra
funzionare. L'estrazione, tuttavia, dà ogni volta un risultato diverso, perché
nessuno ha fissato il *seme* da cui comincia il generatore di numeri casuali,
e il 94% di ieri sera non ricompare più. La giornata si chiude con la frase
più celebre della disciplina: «Ma sul mio computer funzionava».

Eseguire le celle in disordine non è di per sé un errore: durante
l'esplorazione saltare avanti e indietro è il modo giusto di lavorare, e i
notebook esistono proprio per questo. [L'errore è consegnare quel
disordine]{.pt-matita}, cioè lasciare che il risultato buono esista soltanto
nella memoria di una sessione che prima o poi qualcuno chiuderà.

Fra quel notebook e un sistema che fornisce previsioni a persone reali, ogni
giorno e senza sorprese, c'è quindi un divario molto ampio. Il primo tratto
del cammino, dalle celle a script che si rieseguono sempre allo stesso modo, è
l'argomento della sezione {doc}`Dal notebook agli script
</PyTorch/dal-notebook-agli-script>` del capitolo su PyTorch; il resto è il
compito dell’MLOps. Vediamo allora che cosa cambia quando un modello passa
«dal mio computer» al mondo, e con quali strumenti si colma il divario.

## Il divario ricerca–produzione

Un modello che «funziona» in un notebook ha risolto soltanto una piccola parte
del problema. La parte più grande, quella che occupa per anni il lavoro di un
team, comincia dopo. Il modello deve funzionare in modo affidabile, con una
velocità sufficiente e per molti utenti; e deve essere possibile ottenere di
nuovo lo stesso risultato fra sei mesi, quando nessuno ricorderà più quali dati
e quale versione del codice lo hanno prodotto.

`````{tab} Elementare

Una sera cucini un piatto per gli amici. Puoi assaggiare, aggiungere sale a
occhio, rifarlo se non viene bene: nessuno misura quanto tempo ci metti. Se
però il piatto entra nel menu di un ristorante, le regole cambiano. Deve venire
*identico* la centesima e la cinquecentesima volta; deve uscire dalla cucina in
otto minuti, non in tre ore; deve reggere il sabato sera, quando la sala è
piena; e se il fornitore cambia i pomodori, qualcuno se ne deve accorgere prima
del cliente.

I fogli delle ricette, poi, si conservano tutti, non soltanto l'ultimo: quando
il piatto di questa settimana piace meno di quello di un mese fa, si riprende
il foglio di allora e si torna alla versione di prima. [Provare in fretta nuove
varianti, controllare ogni fornitura prima di usarla e tenere in ordine il
raccoglitore delle ricette si contendono le stesse ore]{.pt-matita}: la sera in
cui la sala è piena uno dei tre lavori si salta, e quale saltare lo decide chi
dirige la cucina. Il notebook è la cena fra amici; la produzione è il servizio
in sala, tutte le sere, per anni.

`````

`````{tab} Superiore

In un prototipo conta quasi soltanto un **requisito funzionale**: il modello è
accurato? In produzione prevalgono invece i **requisiti non-funzionali**
(*non-functional requirements*), che nella fase di ricerca restano invisibili:
affidabilità, latenza, throughput, scalabilità, riproducibilità e
manutenibilità nel tempo. Uno studio basato su interviste a professionisti del
settore riassume in tre parole che cominciano per V ciò che distingue i team
capaci di portare i modelli in produzione {cite}`shankar2022operationalizing`:

- **Velocity**: la capacità di iterare in fretta, modificando un'idea,
  riaddestrando il modello e valutandolo in ore, non in settimane. È ciò che
  rende produttiva l'esplorazione.
- **Validation**: verificare *presto e in automatico* dati, feature e
  pipeline, in modo da intercettare gli errori prima che raggiungano gli
  utenti.
- **Versioning**: conservare le versioni del codice, dei dati e dei modelli,
  così da poter tornare a una versione precedente, confrontare versioni
  diverse e riprodurre qualunque risultato passato.

[Queste tre esigenze sono spesso in conflitto]{.pt-matita}: la Velocity spinge
a prendere scorciatoie, mentre la Validation e il Versioning chiedono di non
prenderle. Costruire un sistema di ML vuol dire, in buona parte, trovare il
giusto equilibrio fra di esse.

`````

## Il ciclo di vita, in concreto

Il rettangolino nero circondato dalle scatole e l'anello del ciclo di vita,
presentati all'inizio del {doc}`capitolo su MLOps </MLOps/overview>`,
hanno già mostrato che l'addestramento è la parte piccola del lavoro e che il
percorso di un modello si chiude su sé stesso. Una parte dell'anello si ripete
più spesso di tutte le altre ({numref}`fig-cicd-ml`): il cammino di una singola
modifica, da quando qualcuno la propone a quando arriva davanti agli utenti.
Considerato da solo, questo tratto è una sequenza lineare di passaggi.

```{figure} ../figures/cicd-machine-learning.svg
:name: fig-cicd-ml
:alt: "Catena automatica per il machine learning: da una proposta di modifica (una pull request) si passa alla prova automatica del codice, poi all'addestramento del modello, alla valutazione contro una soglia e infine al rilascio. Se la valutazione non supera la soglia la catena si ferma e il modello non viene rilasciato."
:width: 100%

Il percorso che una modifica compie prima di essere rilasciata. Qualcuno
propone un cambiamento; una macchina verifica il codice, poi riaddestra il
modello e ne misura le prestazioni su esempi mai usati per addestrarlo.
Il cambiamento viene accettato e rilasciato solo se quella misura supera la
soglia decisa in anticipo. Nella figura la misura è l’`F1`, uno dei modi di
riassumere in un solo numero la qualità di un classificatore, presentato nel
{doc}`capitolo sul machine learning </MachineLearning/overview>`; va bene
qualunque altra misura, purché la soglia sia stata scritta *prima*. Rispetto
al software tradizionale, lo stadio in più è quello della valutazione: un
controllo che può bloccare il rilascio.
```

Lo stadio della valutazione, quello che {numref}`fig-cicd-ml` aggiunge alla
catena del software tradizionale, distingue il rilascio di un modello da quello
di un programma. Un programma guasto spesso si ferma, con un errore. Un
modello difettoso, invece, restituisce comunque una predizione, e nessun errore
segnala che è peggiore di quella della versione precedente. [Senza una soglia
scritta in anticipo, non c'è un modo automatico di accorgersene]{.pt-matita}.

Uno studio di ingegneria del software condotto in Microsoft individua nove
fasi che ricorrono nei progetti di machine learning
{cite}`amershi2019software`. La prima, la definizione dei requisiti (che
cosa il modello deve fare, e con quale errore lo si considera accettabile),
precede il lavoro sui dati. Raggruppiamo le altre otto in sei momenti:

1. Dati: raccolta, pulizia ed etichettatura. Nello stesso studio gli
   intervistati mettono al primo posto fra le difficoltà la disponibilità, la
   raccolta, la pulizia e la gestione dei dati, a qualunque livello di
   esperienza.
2. Feature: a partire dai dati grezzi si costruiscono le grandezze che il
   modello riceve in ingresso, un lavoro che si chiama *feature engineering*.
   Le feature sono la forma in cui il modello «vede» il mondo.
3. Addestramento (*training*): il ciclo che aggiorna i pesi un passo dopo
   l'altro per ridurre l'errore; lo abbiamo scritto a mano nel
   {doc}`capitolo su PyTorch </PyTorch/overview>` ([Il training
   loop](../PyTorch/addestramento.md)). Nel ciclo di vita è soltanto *una*
   delle fasi.
4. Valutazione: la misura imparziale delle prestazioni su dati mai visti, con
   la divisione in dati di addestramento, di validazione e di prova discussa
   nel capitolo sul machine learning ([Overfitting e
   validazione](../MachineLearning/overfitting-validazione.md)).
5. Deploy: il modello entra in un servizio che risponde a richieste reali,
   dietro un’API o all'interno di un'applicazione. Un'API è una sorta di
   sportello elettronico: un indirizzo a cui un altro programma invia una
   domanda e da cui riceve la risposta, senza sapere né dover sapere che cosa
   c'è dietro.
6. Monitoraggio: la sorveglianza del modello in esercizio. Le prestazioni si
   mantengono? I dati in ingresso somigliano ancora a quelli di addestramento?

Nell'anello del ciclo di vita la freccia più importante è quella che torna
indietro. Quando il monitoraggio scopre che il mondo è cambiato (nuovi utenti,
nuove parole, nuovi prodotti), si riparte dalla raccolta di dati nuovi; quando
la valutazione non è soddisfacente, si torna al feature engineering o
all'addestramento. Un sistema di ML non è mai «finito»: va curato e fatto
crescere nel tempo. In produzione, quindi, il lavoro non diminuisce dopo il
primo rilascio: da quel momento comincia la manutenzione, che dura quanto il
modello {cite}`huyen2022designing`.

## Riproducibilità: i tre artefatti da versionare

[Saper ottenere di nuovo lo stesso risultato è la capacità su cui si fonda
tutto il resto]{.pt-matita}. Se non sai riprodurre un modello, non puoi
confrontarlo con un altro, non puoi correggerlo quando sbaglia e non puoi
tornare a quello buono quando il nuovo peggiora. Nel machine learning
riprodurre un risultato è più difficile che nel software tradizionale, perché
il risultato non dipende soltanto dal codice.

Le cose da conservare sono i tre artefatti già incontrati: il codice, i dati
e il modello. Conservarne ogni versione, e non soltanto l'ultima, si dice
in gergo **versionare**.

`````{tab} Elementare

Una torta viene uguale a quella di ieri solo se coincidono tre cose: la ricetta
(i passaggi), gli ingredienti (con le dosi esatte) e il forno (la stessa
temperatura, lo stesso tempo di cottura). Se ne sbagli anche una sola, il
risultato cambia. Nel software tradizionale, di solito, basta fissare la
ricetta, perché lo stesso codice dà sempre lo stesso risultato. Nel machine
learning non basta: lo stesso codice, eseguito su dati anche solo un po’
diversi, produce un modello diverso. Per rifare la torta bisogna fissare
tutti e tre gli elementi e, in più, annotare il lancio dei dadi, perché
nella preparazione interviene il caso.

Passando dalla cucina all'informatica, la ricetta è il programma, gli
ingredienti sono i dati e la torta è il modello addestrato. Il forno è il
computer con le sue librerie, cioè le raccolte di programmi già pronti che il
nostro programma usa e che quindi non dobbiamo riscrivere: una libreria fa i
calcoli sui numeri, un'altra addestra le reti. E come accade con un forno vero,
una libreria di un'altra marca, o della stessa marca ma di un altro anno, cuoce
in modo un po’ diverso.

Oltre alla ricetta si conserva anche la torta, perché rifarla identica richiede
ore di forno, e chi la deve mangiare non può aspettare tanto. Le cose da
custodire sono quindi tre: il codice, i dati e il modello; il forno (le
librerie) è una condizione da non dimenticare. Per il programma esiste già un
quaderno delle ricette che ne conserva ogni versione: è Git, lo strumento con
cui chi scrive software tiene la cronologia del codice.

Nel quaderno, però, non entrano i sacchi di farina né le torte, e chi ce li
infilasse a forza otterrebbe un quaderno che non si riesce più a sfogliare. Sul
quaderno si copia invece il cartellino di ogni sacco, con il suo nome e il suo
lotto, mentre i sacchi e le torte veri restano in dispensa e nel congelatore.
Chi annota soltanto «farina», un anno dopo non sa più rifare la torta.

`````

`````{tab} Superiore

Per riprodurre un modello occorre versionare tre artefatti distinti, e insieme
a loro il contesto in cui sono stati combinati:

- Codice: il sorgente del modello, delle trasformazioni e della pipeline. Per
  il codice `git` funziona benissimo.
- Dati: gli insiemi di addestramento e di valutazione, nella forma in cui sono
  stati usati. Si versionano registrandone l’**impronta** (l'hash del
  contenuto) e conservandone lo *snapshot* in un archivio dedicato.
- Modello: i pesi addestrati (lo `state_dict` visto nel capitolo su PyTorch),
  catalogati in un **model registry**, un registro che ne annota la versione,
  le metriche e la provenienza.

A questi si aggiungono l’ambiente e la configurazione. L'ambiente comprende le
versioni esatte di Python e delle librerie, congelate con
`pip freeze > requirements.txt`, con un *lockfile* o con un'immagine
container, perché una versione minore diversa può cambiare i risultati. La
configurazione è formata dagli iperparametri e, soprattutto, dai semi casuali.

Per i dati e i modelli, tuttavia, `git` da solo non basta: è pensato per file
di testo piccoli e confrontabili fra una versione e l'altra, mentre dati e
modelli sono file grandi, binari e opachi. Versionarli dentro un repository lo
gonfia fino a renderlo inutilizzabile. Per questo nel repository si versiona
un *puntatore* (l'hash, un percorso verso l'archivio), e l'artefatto vero si
conserva altrove.

`````

Fra gli elementi da cui dipende la riproducibilità, il seme casuale è il più
facile da dimenticare e il più semplice da fissare. Il computer non lancia dadi
veri: segue una lista di numeri preparata in anticipo, e il **seme** (*seed*) è
il punto della lista da cui comincia. Fissare il seme vuol dire far uscire
sempre gli stessi dadi. Per arrivare a un modello i dadi si lanciano almeno in
tre momenti: quando i dati si dividono fra addestramento e prova, quando i pesi
della rete ricevono i valori iniziali e quando gli esempi vengono mescolati,
prima di essere forniti al modello un piccolo gruppo alla volta (i
*mini-batch*).

```python
import random

import numpy as np
import torch


def fissa_seed(seed: int = 42) -> None:
    """Fissa le sorgenti di casualita' che il libro usa davvero."""
    random.seed(seed)
    np.random.seed(seed)      # sorgente "legacy" di NumPy
    torch.manual_seed(seed)   # pesi iniziali, dropout, DataLoader che mescola
    # i Generator moderni di NumPy ricevono il seme alla creazione:
    #   rng = np.random.default_rng(seed)
    # il DataLoader che mescola pesca dal seme globale; un generator
    # proprio lo isola dagli altri consumi (worker_init_fn serve solo per
    # i generatori che il loader non semina, come un np.random.Generator
    # creato a livello di modulo, che ogni worker riceverebbe identico):
    #   DataLoader(dati, shuffle=True,
    #              generator=torch.Generator().manual_seed(seed))
```

Fissare il seme, però, è soltanto il primo passo. Restano da considerare le
versioni delle librerie, che quando cambiano modificano anche i risultati, e un
fatto sorprendente dell'aritmetica dei computer: sommando gli stessi numeri in
un ordine diverso, o raggruppandoli in un altro modo, il totale può cambiare
nelle ultime cifre.

Sui numeri in *virgola mobile*, con cui il computer approssima i numeri reali
(qui in doppia precisione secondo lo standard IEEE 754), l'addizione non è
associativa. Ad esempio, in Python `(0.1 + 0.2) + 0.3` dà `0.6000000000000001`,
mentre `0.1 + (0.2 + 0.3)` dà `0.6` senza altre cifre: gli addendi sono gli
stessi, ma il totale è diverso. Il motivo è che il risultato di ogni somma
viene arrotondato alle 53 cifre binarie di precisione del formato, e un
arrotondamento fatto prima o dopo può lasciare un residuo diverso.

Inoltre l'ordine in cui una libreria combina milioni di numeri non è sempre lo
stesso. Dipende da quanti esempi vengono elaborati insieme, da quale procedura
interna la libreria sceglie per quella forma dei dati e da quanti processori si
dividono il calcolo. Per questo le ultime cifre dei risultati possono variare
da un'esecuzione all'altra. In produzione variano ancora di più, perché lì è il
servizio a decidere, momento per momento, quanti esempi elaborare insieme: è il
*batching dinamico* di {doc}`Servire un modello </MLOps/deployment-e-serving>`,
che rinuncia per scelta a questa ripetibilità.

Distinguiamo allora due promesse diverse, perché hanno costi diversi.

La prima è la **riproducibilità bit a bit**: due esecuzioni danno numeri
identici fino all'ultima cifra. Si può ottenere, ma a precise condizioni.
Bisogna dare un seme a ogni sorgente di casualità, compresi i processi che
caricano i dati, e chiedere esplicitamente alla libreria di usare soltanto
procedimenti che, a parità di ingressi, danno sempre la stessa uscita
(`torch.use_deterministic_algorithms(True)`, con `cudnn.benchmark` spento e,
su GPU, la variabile `CUBLAS_WORKSPACE_CONFIG`). L'esecuzione, di conseguenza,
diventa più lenta. I dettagli sono nella sezione {doc}`Dal notebook agli script
</PyTorch/dal-notebook-agli-script>`. La garanzia, infine, vale su una
macchina sola: quel comando esclude i procedimenti non deterministici di
*quel* computer, ma non fissa l'ordine in cui due processori diversi sommano
gli stessi numeri.

La seconda è la **riproducibilità statistica**: i numeri possono differire in
molte cifre, e non soltanto nell'ultima, purché ogni metrica resti entro la
variabilità che si osserva cambiando il seme e il confronto fra due modelli non
si rovesci. Questa variabilità si misura: si ripete l'addestramento con alcuni
semi diversi, si riportano la media e la deviazione standard della metrica, e
due configurazioni si confrontano sugli stessi semi. È la promessa che serve
quasi sempre, e per mantenerla bastano il codice e i dati versionati,
l'ambiente congelato e i semi registrati.

Senza il seme si perdono la riproducibilità bit a bit e il confronto appaiato
sugli stessi semi. Due esecuzioni dello stesso codice danno allora modelli
diversi, e per distinguere la differenza fra le configurazioni dal rumore
dell'estrazione casuale servono di solito più esecuzioni. Un'esecuzione sola
per configurazione non basta nemmeno con il seme fissato.

## Tracciare gli esperimenti

Durante l'esplorazione non si prova una configurazione sola: se ne provano
decine, e poi centinaia. Si cambiano la velocità con cui il modello impara, la
forma della rete (sono gli iperparametri, cioè le impostazioni che sceglie una
persona e che il modello non impara da sé), e le informazioni che la rete
riceve in ingresso. Senza un registro, dopo una settimana nessuno ricorda più
*quale* combinazione aveva dato quel 94%.

Il rimedio è annotare ogni prova: le impostazioni scelte prima di lanciarla e
il risultato ottenuto alla fine. In gergo questa pratica si chiama
**experiment tracking**, e una singola prova è una *run*. Esistono servizi che
la automatizzano, con interfacce e grafici, ma l'idea non dipende da nessuno di
essi e si realizza in poche righe di codice.

`````{tab} Elementare

Cambi un'impostazione e riprovi: va meglio. Ne cambi un'altra e riprovi: va
peggio. Dopo cento tentativi hai in mano un risultato buono, ma non sai più da
quale combinazione venga; e non puoi ricostruirla a memoria, perché le prove
si somigliano tutte.

Per evitarlo basta un'abitudine, più che uno strumento: prima di lanciare una
prova scrivi da qualche parte che cosa hai impostato, e a prova finita scrivi
com'è andata. Quel «da qualche parte» deve essere un posto che resti anche
dopo la chiusura del programma, e non una cella del notebook.

Serve poi un modo per dare a ogni combinazione un nome corto e sempre uguale,
così da accorgersi quando si sta rifacendo una prova già fatta. Lo strumento è
una specie di tritatutto: vi si inserisce l'elenco delle impostazioni e ne esce
un codice corto, che diventa completamente diverso appena cambia una cifra.
Prima di inserirle, le impostazioni si dispongono in ordine alfabetico, così
chi le ha scritte in un ordine e chi in un altro ottengono lo stesso codice.

Per il resto, però, il tritatutto prende il testo così com'è scritto, senza
interpretarlo. «5» e «5,0» dicono la stessa cosa (cinque passate sui dati di
addestramento), eppure danno due codici diversi: i numeri vanno quindi scritti
sempre allo stesso modo, altrimenti si rifà una prova credendo che sia nuova.
Anche la brevità del codice ha un limite: su qualche migliaio di prove non
capita praticamente mai che due codici siano uguali per caso, mentre con
parecchi milioni di prove comincia a capitare, e chi ne accumula tante usa un
codice più lungo. Lo stesso strumento serve anche a mettere un cartellino a un
intero archivio di dati, e quel cartellino, con la versione del programma, va
inserito fra le impostazioni: altrimenti due prove con le stesse impostazioni e
dati diversi ricevono lo stesso codice, e la seconda prende il posto della
prima.

`````

`````{tab} Superiore

Il meccanismo centrale è un’impronta della configurazione: si serializza il
dizionario degli iperparametri in una forma canonica e se ne calcola un hash,
così da riconoscere quando si sta ripetendo una configurazione già provata.
L'impronta copre soltanto gli iperparametri: perché due prove con dati o codice
diversi non ricevano lo stesso identificativo, e la seconda non cancelli la
prima dal registro, nel dizionario vanno messi anche la versione dei dati e
quella del codice. L'opzione `sort_keys=True` rende irrilevante l'ordine in cui
le chiavi sono state scritte, come verifica l'esempio di codice.

Il codice, però, non mantiene la promessa più ampia («stessa configurazione,
stesso identificativo»), perché la stabilità dell'impronta vale entro limiti
stretti. La funzione `json.dumps` conserva la rappresentazione dei valori, non
il loro valore numerico: per questo `epoche=5` ed `epoche=5.0` danno due
impronte diverse, pur descrivendo lo stesso esperimento. Inoltre una tupla e
una lista si serializzano allo stesso modo, e quindi collidono; e un valore non
serializzabile (un `torch.dtype`, una classe) solleva un'eccezione. In un
sistema reale i valori si normalizzano prima di serializzarli. La sola
stabilità rispetto all'ordine delle chiavi basta comunque a riconoscere il
duplicato più semplice, cioè la stessa configurazione riscritta in un altro
ordine.

L'impronta ha poi un limite dovuto al troncamento: l'esempio conserva soltanto
le prime dodici cifre esadecimali dell'hash, cioè 48 bit. Per il paradosso del
compleanno, la probabilità che fra $n$ configurazioni due abbiano la stessa
impronta è circa
$1 - e^{-n^2/2^{49}}$. Questa probabilità è trascurabile per qualche migliaio
di run (con diecimila è dell'ordine di $10^{-7}$), ma non lo è più verso i
sedici milioni ($n = 2^{24}$), dove arriva a quattro su dieci. Un registro
destinato a crescere senza limiti conserva l'impronta intera.

`````

```python
import hashlib
import json


def hash_config(iperparametri: dict) -> str:
    """Impronta della configurazione: stesso JSON canonico -> stesso hash."""
    # sort_keys rende irrilevante l'ordine con cui scriviamo le chiavi
    canonico = json.dumps(iperparametri, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonico).hexdigest()[:12]


def logga_run(registro: dict, iperparametri: dict, metriche: dict) -> str:
    """Registra un esperimento indicizzandolo per impronta di configurazione."""
    run_id = hash_config(iperparametri)
    registro[run_id] = {
        "iperparametri": iperparametri,
        "metriche": metriche,
    }
    return run_id


# --- uso: un registro in memoria, serializzabile in JSON ---
registro = {}

run_a = logga_run(
    registro,
    iperparametri={"lr": 1e-3, "batch_size": 64, "epoche": 5, "seed": 42},
    metriche={"val_accuracy": 0.973, "val_loss": 0.089},
)

# stessa configurazione, chiavi scritte in ordine diverso -> stesso identico id
run_b = hash_config({"seed": 42, "epoche": 5, "batch_size": 64, "lr": 1e-3})

print(run_a)            # e4d5dc4d91ef
print(run_a == run_b)   # True: l'impronta non dipende dall'ordine delle chiavi
```

Il registro dell'esempio è un semplice dizionario in memoria, che si salva su
disco in un file di testo. [Il valore non sta nella tecnologia ma nella
disciplina]{.pt-matita}: non lanciare *mai* un
addestramento senza che iperparametri, semi e risultati vengano registrati
in un posto che resti anche dopo la chiusura del notebook. È la differenza fra
un laboratorio che tiene i quaderni e uno che si affida alla memoria.

## Il debito tecnico del machine learning

L'osservazione più scomoda viene dallo stesso articolo del 2015 da cui
proviene il rettangolino nero circondato dalle scatole: *Hidden
Technical Debt in Machine Learning Systems* {cite}`sculley2015hidden`, scritto
da un gruppo di Google. Secondo la tesi dell'articolo, i sistemi di ML
accumulano debito tecnico (le scorciatoie prese oggi, che domani andranno
ripagate con gli interessi) più in fretta e in modi più insidiosi del software
tradizionale.

`````{tab} Elementare

Il debito tecnico somiglia a una casa costruita in fretta: per consegnarla in
tempo trascuri una parte delle fondamenta, e per un po’ la casa sta in piedi lo
stesso. Ogni scorciatoia, però, è un prestito, che prima o poi va restituito
con gli interessi, sotto forma di crepe da riparare. Lo stesso gruppo l'aveva
detto l'anno prima con un'immagine che è rimasta: il machine learning è la
carta di credito ad alto tasso d'interesse del debito tecnico.

Oggi bastano un notebook e qualche riga scritta in fretta per collegare fra
loro dei pezzi già pronti. Quelle righe non fanno niente di intelligente:
servono soltanto a far combaciare l'uscita di un pezzo con l'ingresso del
pezzo successivo. Si scrivono in un pomeriggio, ma poi vanno mantenute per
anni, e intanto si moltiplicano, come tubi aggiunti uno sopra l'altro, con
rubinetti di cui nessuno ricorda più la funzione e che nessuno osa chiudere.

Il debito, poi, cresce anche per un motivo più profondo: un modello dipende dai
dati, e non soltanto dal codice; e dentro un modello le parti si reggono tutte
insieme, come le ricette della cucina con cui si apre il
{doc}`capitolo </MLOps/overview>`. Basta cambiare una sola delle informazioni
che il modello riceve in ingresso perché, al successivo addestramento, il
modello cerchi un nuovo equilibrio e sposti le risposte anche dove nessuno se
lo aspettava: cambiare *qualsiasi* cosa può cambiare *tutto*. E i dati, a
differenza del codice, cambiano senza che nessuno tocchi una riga.

Chi compra una casa di questo tipo manda un perito con un elenco di controlli
da spuntare: per un sistema di machine learning ne esiste uno di ventotto,
divisi fra i dati, il modello, le macchine e la sorveglianza. E [il perito non
fa la media fra le stanze, ma giudica la casa dalla stanza messa
peggio]{.pt-matita}:
muri perfetti con un impianto elettrico fuori norma fanno una casa fuori norma.
Il sopralluogo, poi, non si fa una volta sola a lavori finiti, ma si ripete a
ogni modifica, e a farlo è una macchina che non si stanca.

`````

`````{tab} Superiore

Sculley e colleghi catalogano le forme di debito tecnico specifiche del ML, fra
cui le seguenti:

- **Glue code**: la grande quantità di codice di raccordo che circonda una
  libreria di ML generica. Gli autori arrivano a dire che un sistema maturo
  può ritrovarsi con al massimo il 5% di codice di apprendimento e almeno il
  95% di codice di raccordo: è l'ordine di grandezza che vogliono suggerire,
  più che una misura.
- **Pipeline jungles**: trasformazioni dei dati che si sovrappongono a strati
  fino a formare grovigli che non si possono più modificare in sicurezza.
- **Configuration debt**: il moltiplicarsi delle impostazioni (iperparametri,
  opzioni, soglie) senza controllo né validazione.
- **Data dependencies**: le dipendenze dai dati sono più insidiose di quelle
  dal codice perché sono *silenziose*: nessun compilatore segnala un errore se
  una feature a monte cambia distribuzione. Accanto a queste sta
  l’*entanglement*, riassunto dal principio CACE (*Changing Anything Changes
  Everything*).

Come si stabilisce se un sistema è pronto per la produzione? Una griglia di
valutazione nota come **ML Test Score** elenca 28 controlli concreti su quattro
aree (dati e feature, sviluppo del modello, infrastruttura, monitoraggio)
{cite}`breck2017ml`. [Il punteggio complessivo è determinato dall'area più
debole]{.pt-matita}: un modello brillante non basta, se il monitoraggio è
assente.

Alla griglia si affianca la Continuous Delivery for Machine Learning, in sigla
**CD4ML** {cite}`sato2019continuous`, che è una pratica e non un livello della
griglia. La CD4ML estende al ML le pratiche di consegna continua del
software: automatizza l'intero ciclo (dati, training, valutazione, deploy),
così che qualunque modello si possa riprodurre e rilasciare in modo
affidabile, in ogni momento, con un comando invece che con una procedura
manuale.

`````

Nessuno di questi strumenti (le versioni conservate di codice, dati e modello,
il registro delle prove, i controlli contro il debito) è un fine in sé.
Servono tutti a uno scopo: fare in modo che il modello del notebook di
stamattina, quello che «funzionava sul mio computer», continui a funzionare
domani sul computer di tutti, e che fra sei mesi qualcuno possa capire
*perché* funzionava e rifarlo da capo. È il passaggio dalla dimostrazione al
prodotto, meno spettacolare della prima intuizione, in cui la ricerca diventa
qualcosa su cui le persone possono contare.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Fra il notebook e la produzione c'è la stessa distanza che separa un piatto
  cucinato una sera per gli amici da un piatto messo nel menu: durante
  l'esplorazione conta soltanto che venga buono, mentre in servizio deve
  venire identico la centesima volta, uscire in fretta e reggere il sabato
  sera.
- Saper ottenere di nuovo lo stesso risultato è la capacità su cui
  si fonda tutto il resto: se non sai rifare un modello, non puoi
  confrontarlo, né correggerlo, né tornare a quello buono quando il nuovo
  peggiora.
- Le cose da conservare sono tre (il programma, i dati, il modello), e a queste
  tre vanno aggiunte due condizioni: le librerie con cui si è cucinato e il
  seme, cioè il punto da cui parte l'estrazione casuale. Fissare il seme è il
  primo passo, ma da solo non basta: due esecuzioni possono ancora differire,
  nelle ultime cifre o anche di più, e va bene così, purché le conclusioni non
  cambino.
- Di ogni prova si annotano le impostazioni prima di lanciarla e il risultato
  a prova finita, in un posto che resti anche dopo la chiusura del programma.
  È la differenza fra un laboratorio che tiene i quaderni e uno che si affida
  alla memoria.
- Le scorciatoie prese oggi vanno ripagate domani con gli interessi (è il
  debito tecnico), e nel machine learning gli interessi sono più alti, perché
  un modello dipende dai dati, e i dati cambiano senza che nessuno tocchi una
  riga.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Fra un notebook e la produzione c'è un divario ampio: diventano dominanti i
  requisiti non-funzionali (affidabilità, latenza, scala, riproducibilità,
  manutenibilità), che nella fase di ricerca sono invisibili.
- I team che riescono a portare i modelli in produzione bilanciano tre
  esigenze: Velocity (iterare in fretta), Validation (verificare presto e in
  automatico), Versioning (conservare le versioni)
  {cite}`shankar2022operationalizing`.
- Il ciclo di vita (dati, feature, training, valutazione, deploy, monitoraggio
  {cite}`amershi2019software`) non è una retta ma un anello: il monitoraggio
  rimanda ai dati, e un sistema di ML va curato e fatto crescere nel tempo.
- La riproducibilità richiede tre artefatti versionati (codice, dati,
  modello), più l'ambiente e i semi casuali. `git` da solo non basta, perché
  dati e modelli sono grandi e binari: di questi si versiona un'impronta. Va
  distinta la riproducibilità bit a bit, che ha un costo in prestazioni e a
  cui il batching dinamico rinuncia, da quella statistica (metriche entro la
  variabilità fra semi, confronti che non si rovesciano), che è quella che
  serve quasi sempre.
- L’experiment tracking registra iperparametri, metriche e artefatti di ogni
  run. Un'impronta della configurazione stabile rispetto all'ordine delle
  chiavi riconosce la stessa configurazione riscritta in un altro ordine, ma
  non ogni duplicato (`epoche=5` ed `epoche=5.0` danno due impronte diverse); e
  se è troncata a 48 bit smette di essere un identificativo sicuro oltre
  qualche milione di run.
- Il ML accumula debito tecnico in fretta (glue code, pipeline jungle,
  dipendenze dai dati) {cite}`sculley2015hidden`; la maturità di un sistema si
  misura con griglie di valutazione come il ML Test Score {cite}`breck2017ml`,
  e l'intero ciclo si automatizza con la CD4ML {cite}`sato2019continuous`.
```
`````
