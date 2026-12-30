---
titolo_ricerca: "Python: il linguaggio dell'intelligenza artificiale"
descrizione: "Perché Python è il linguaggio dell'AI: com'è nato, come si legge,
  quali librerie scientifiche lo accompagnano e come preparare l'ambiente di
  lavoro."
---
# Python: il linguaggio dell'intelligenza artificiale

```{image} ../figures/aperture/python.png
:class: pt-apertura only-light
:width: 100%
:alt: Un pitone arrotolato su un quaderno aperto, sotto una piccola stella di Natale.
```

```{image} ../figures/aperture/python-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un pitone arrotolato su un quaderno aperto, sotto una piccola stella di Natale.
```

Nel Natale del 1989 Guido van Rossum, un programmatore olandese, si annoia: gli
uffici del centro di ricerca di Amsterdam in cui lavora sono chiusi per le
feste. Per occupare il tempo si mette a scrivere, per hobby, un nuovo
linguaggio di programmazione, e lo chiama **Python**. Il nome non viene dal
serpente ma dai Monty Python, il gruppo comico inglese di cui è un ammiratore.
La prima versione pubblica esce nel 1991.

Oggi il linguaggio nato da quel passatempo è quello con cui si usano le
principali librerie di deep learning. In Python è scritta gran parte del
codice che accompagna la ricerca sul machine learning, dalla rivoluzione del
2012 ai grandi modelli linguistici attuali. Python deve questo ruolo a una
divisione del lavoro: i programmi che eseguono i calcoli pesanti sono scritti
in linguaggi più veloci e più faticosi da usare, e Python li comanda.

La stessa divisione del lavoro era già presente in AlexNet, la rete neurale che
nel 2012 aprì la stagione del deep learning. Il calcolo era scritto in C++ e in
CUDA, l'estensione di C++ con cui si programmano le schede grafiche NVIDIA.
Sopra il calcolo c'era uno strato di Python, che serviva a configurare la rete
e ad avviarla.

Non era scontato che quello strato superiore fosse scritto in Python. Negli
anni seguenti, infatti, diversi laboratori di punta, fra cui Facebook AI
Research, scrivevano in un altro linguaggio, Lua, con la libreria Torch, mentre
Python aveva già la sua, Theano, nata in ambito accademico prima del 2012. Alla
fine hanno prevalso le librerie con cui si scrive in Python e si calcola in
C++. La storia di PyTorch, cioè di Torch rifatto per Python, apre il
{doc}`capitolo che porta il suo nome </PyTorch/overview>`.

In questo capitolo vediamo innanzitutto perché Python si è affermato senza
essere il linguaggio più veloce; passiamo poi agli strumenti con cui si scrive
e si esegue il codice (l'interprete e i notebook) e alla preparazione
dell'ambiente di lavoro. Seguono le basi del linguaggio e tre librerie: NumPy,
Pandas e Matplotlib.

## Perché proprio Python

`````{tab} Elementare

Un **programma** è un elenco di istruzioni scritte in un file di testo, che il
computer esegue una dopo l'altra, dall'alto in basso, come un foglio di ordini
messi in fila. In Python queste istruzioni si leggono quasi come frasi di un
inglese ridotto all'essenziale. Ad esempio, una riga come
`if voto >= 18: print("promosso")` si capisce anche senza averne mai scritta
una, perché corrisponde a ciò che diresti a voce: «se il voto è almeno
diciotto, scrivi *promosso*». All'università i voti sono in trentesimi, e il
diciotto è la sufficienza.

Le regole con cui si scrive in un linguaggio (dove vanno i due punti, gli a
capo, le parentesi) formano la sua **sintassi**. La sintassi di Python ha poche
regole e si impara in fretta: mentre scrivi puoi così pensare a *che cosa* vuoi
dire, invece che a *come* scriverlo.

Python è anche gratuito, e lo usa una comunità enorme di persone. Per quasi
ogni problema (leggere un file, disegnare un grafico, addestrare una rete
neurale) qualcuno ha già scritto una **libreria**, cioè una raccolta di
istruzioni già pronte, che ti risparmia il lavoro. Per usarla basta
importarla: scrivi in cima al programma una riga come `import numpy`, che dice
a Python «da qui in poi voglio usare anche questa».

Insieme a Python ricevi già una **libreria standard** (`math` per le funzioni
matematiche, `time` per misurare il tempo, e decine di altre). Le librerie
scientifiche vanno invece installate, una volta sola, con un programma
apposito, `pip`. La riga di importazione ha due varianti. La prima,
`import numpy as np`, dà alla libreria un nome più corto, `np`. La seconda,
`from math import sqrt`, importa dalla libreria un solo nome, che poi si usa
senza prefisso: per la radice quadrata di 9 scrivi `sqrt(9)` invece di
`math.sqrt(9)`.

Nella ricerca sul machine learning, inoltre, un lavoro nuovo viene pubblicato
molto spesso insieme al suo codice, e quel codice è quasi sempre scritto in
Python. In questo modo chi legge può ripetere l'esperimento, invece di fidarsi
sulla parola, e per ripeterlo parte dal codice degli autori, cioè dal punto a
cui sono arrivati. A rendere possibile questo scambio è il linguaggio, che è
lo stesso per tutti.

[Python, da solo, è lento nei calcoli pesanti, ma quasi mai è lui a
eseguirli]{.pt-matita}. Python fa il capocantiere: legge il progetto e dà gli
ordini alle squadre, che sono le librerie. Se devi raddoppiare un milione di
numeri, tu scrivi una sola riga chiara in Python, e a tirare su il muro, cioè a
fare il milione di moltiplicazioni, è una squadra che ha gli attrezzi per farlo
in fretta.

`````

`````{tab} Superiore

CPython, l'implementazione di riferimento del linguaggio, compila il sorgente
in *bytecode* e lo esegue su una macchina virtuale a pila. Poiché i tipi sono
dinamici, ogni operazione deve essere risolta a runtime in base al tipo degli
operandi. Il costo dell'interpretazione è l'obiettivo di due PEP (*Python
Enhancement Proposal*, i documenti ufficiali sull'evoluzione di Python). La PEP
659 ha introdotto nella versione 3.11 l'interprete adattivo, che specializza il
bytecode sui tipi che osserva: se una somma riceve ripetutamente due interi, la
sostituisce con l'istruzione per la somma di interi. La PEP 744 descrive il
compilatore *just-in-time* (JIT), sperimentale dal 3.13, che traduce in codice
macchina i tratti eseguiti più spesso.

Il costo per operazione resta comunque molto superiore a quello del codice
compilato. In altri termini, il linguaggio sacrifica velocità di esecuzione per
guadagnare velocità di sviluppo.

Il calcolo scientifico in Python convive con il **problema dei due linguaggi**
(*two-language problem*): si scrive un prototipo in un linguaggio comodo e lo
si riscrive poi in uno veloce. È il problema da cui è nato Julia, un linguaggio
progettato per essere insieme comodo e veloce. In Python lo si risolve con una
ripartizione dei ruoli: chi sviluppa le librerie scrive nel linguaggio veloce,
e chi le usa resta in quello comodo. Ne segue che [le operazioni pesanti non si
eseguono affatto in Python puro]{.pt-matita}: NumPy, ad esempio, è scritto in
C, mentre PyTorch e TensorFlow sono scritti in C++ e CUDA. Python svolge il
ruolo di **collante** (*glue language*) e coordina componenti compilate, che
sfruttano le librerie di algebra lineare (BLAS), le istruzioni vettoriali del
processore (SIMD) e la GPU.

Attorno al linguaggio si è formato un ecosistema di centinaia di migliaia di
pacchetti (distribuiti via PyPI e `pip`), e si è affermata una prassi di
ricerca in cui i paper sono spesso accompagnati dal codice. Questa prassi rende
praticabile la riproduzione di un risultato, e Python ne è il linguaggio
comune.

`````

## Un linguaggio pensato per essere letto

La filosofia di Python è scritta in modo esplicito dentro il linguaggio stesso,
e per farla stampare basta un'istruzione:

```python
import this   # stampa lo "Zen of Python"
```

In quella riga il cancelletto `#` apre un **commento**: tutto il testo che lo
segue sulla stessa riga è scritto per chi legge e non per il computer, che lo
ignora. Un commento dice che cosa fa l'istruzione che ha accanto. Quando in un
commento compare la freccia `->`, vuol dire «e il risultato è questo».

La freccia segue una convenzione: indica ciò che si vede nell'interprete.
L’**interprete** è il programma che legge le istruzioni di Python e le esegue,
e lo si può aprire in una finestra in cui le istruzioni si scrivono una per
volta. Lì, quando si scrive un'espressione e la si conferma con Invio,
l'interprete ne mostra il valore: ad esempio, scrivendo `2 + 3` compare `5`. In
un programma salvato in un file, invece, la stessa riga esegue il calcolo ma
non mostra niente, e per vedere il risultato bisogna stamparlo con `print`.

Gli esempi che seguono sono scritti come li si digiterebbe nell'interprete, e
perciò spesso una riga mostra un valore senza che accanto ci sia `print`.

Eseguendo `import this` compaiono i diciannove aforismi che Tim Peters mise per
iscritto nel 1999. Fra questi ci sono *"Explicit is better than implicit"*
(«meglio esplicito che implicito»), *"Simple is better than complex"* («meglio
semplice che complesso») e *"Readability counts"* («la leggibilità conta»).
La leggibilità conta perché [il codice si legge molte più volte di quante lo si
scriva]{.pt-matita}, e in un progetto condiviso ciò che non si capisce non si
può nemmeno verificare. Questa chiarezza rende Python adatto a insegnare e a
comunicare l'AI.

## L'ecosistema scientifico

Il linguaggio da solo non basta. La forza di Python nell'AI sta nelle sue
librerie scientifiche, che in buona parte poggiano l'una sull'altra e formano
una torre ({numref}`fig-stack-python`; in inglese questa torre si chiama
*stack*).

- **NumPy** è la base della torre. Introduce l’*array* N-dimensionale, una
  griglia di numeri che può avere quante dimensioni si vuole (una fila, una
  tabella, una pila di tabelle), su cui un calcolo si applica a tutti i numeri
  insieme. Rende veloce l’algebra lineare, cioè la matematica delle tabelle di
  numeri, e quasi tutto il resto dell'ecosistema poggia su NumPy.
- **Pandas** gestisce i dati in forma di tabella. Il suo `DataFrame` è un
  foglio di calcolo programmabile, con cui si caricano i dati, si puliscono
  (per esempio togliendo le righe incomplete) e si trasformano (ricavando l'età
  dalla data di nascita) prima di passarli a un modello.
- **Matplotlib** si occupa della visualizzazione: disegna i grafici con cui
  esplori i dati e presenti i risultati.
- **scikit-learn** raccoglie gli strumenti del machine learning *classico*,
  quello che viene prima delle reti neurali. Contiene decine di modelli
  diversi, e quelli che fanno previsioni si usano tutti con gli stessi due
  comandi: `fit` (impara da questi dati, per esempio la superficie e il prezzo
  di tante case) e `predict` (adesso prevedi il prezzo di quest'altra).
  L’**API** di una libreria è l'insieme dei comandi con cui la si usa. Quella
  di scikit-learn si dice uniforme: dopo aver usato uno di questi modelli, si
  conoscono già i comandi degli altri.
- **PyTorch** (nato a Facebook AI Research, dal 2022 della PyTorch Foundation)
  è dedicato al deep learning. Costruisce le reti neurali e le addestra, anche
  sulla GPU, la scheda grafica; per addestrarle calcola da sé le derivate, che
  dicono come cambia l'errore della rete quando si ritocca ciascuno dei suoi
  parametri, e quindi in che verso correggerlo (è la *differenziazione
  automatica*). Non sta sopra NumPy ma accanto alla torre, perché esegue i
  calcoli con un motore proprio, scritto in C++, e con NumPy scambia soltanto i
  dati. Quando i dati stanno nella memoria del processore, la CPU, lo scambio
  può avvenire senza ricopiarli: le due librerie leggono gli stessi numeri
  nello stesso posto. Il suo concorrente storico è TensorFlow (Google, 2015),
  che sta accanto alla torre allo stesso modo.

```{figure} ../figures/stack-scientifico-python.svg
:name: fig-stack-python
:alt: "Diagramma a strati: alla base Python, sopra NumPy, poi Pandas Matplotlib e scikit-learn, in cima PyTorch e TensorFlow."
:width: 85%

La torre delle librerie scientifiche di Python. Le due frecce indicano i due
casi in cui uno strato poggia davvero su quello inferiore: NumPy sul
linguaggio, e Pandas, Matplotlib e scikit-learn su NumPy, senza il quale non
funzionano. Sopra queste tre librerie non c'è nessuna freccia, perché PyTorch e
TensorFlow non poggiano su di loro, anche se nel disegno stanno in cima.
```

Quando si dice che Pandas o scikit-learn sono «costruiti su NumPy», si intende
che conservano i numeri in array di NumPy e che per molti calcoli usano le sue
operazioni, invece di riscriverle. Pandas, ad esempio, aggiunge le etichette,
le colonne e il raggruppamento delle righe; quando però bisogna sommare un
milione di valori, è NumPy a eseguire la somma.

Il modo in cui NumPy esegue quella somma prende il nome di **vettorizzazione**
(*vectorization*). Invece di dire al computer che cosa fare con un numero, e di
ripeterglielo un milione di volte, glielo si dice una volta sola per l'intero
blocco di numeri. Il calcolo diventa molto più rapido, e [quasi tutto il
guadagno sta nel lavoro che l'interprete non deve più svolgere attorno a ogni
operazione, e non nell'aritmetica]{.pt-matita}.

`````{tab} Elementare

Dieci centesimi di pedaggio sono poca cosa, ma pagati un milione di volte
diventano centomila euro.

Con il solo Python, per raddoppiare un milione di numeri bisogna percorrerli
uno per uno con un ciclo (un'istruzione che si ripete tante volte, spiegata
nelle {doc}`basi del linguaggio </Python/basi>`). A ogni giro del ciclo Python
paga un pedaggio: apre una casella, guarda che cosa contiene, riconosce che è
un numero, cerca come si moltiplicano i numeri, e solo alla fine esegue la
moltiplicazione. La moltiplicazione dura un istante; il pedaggio è tutto il
lavoro che la precede.

Con NumPy scrivi invece `2 * x`, dove `x` è l'intero blocco dei numeri, e il
pedaggio si paga una volta sola, all'ingresso. Da lì in poi Python resta
fuori, e dentro lavora un programma già tradotto in linguaggio macchina, che
percorre il blocco senza fermarsi a controllare che cosa contiene. Questo
programma, inoltre, prende i numeri a gruppi invece che uno per volta, perché
il processore sa moltiplicarne parecchi con un'unica istruzione.

Il processore ci riesce bene, però, solo se i numeri stanno uno accanto
all'altro nella memoria e sono tutti dello stesso tipo, per esempio tutti
interi o tutti con la virgola. In un array di NumPy di norma è così. Una lista,
cioè la fila di valori che Python offre già senza librerie, non assicura
nessuna delle due cose, e può contenere insieme numeri e parole. Per alcuni
calcoli fra intere tabelle di numeri, poi, NumPy affida il lavoro a librerie
specializzate, che sono state perfezionate per decenni e sono le stesse che si
usano nei centri di calcolo.

Quell'unica riga è cento volte più veloce del ciclo, e a volte
mille. Per questo le librerie scientifiche hanno adottato tutte lo stesso
blocco di numeri: un array preparato con NumPy, ad esempio, può passare così
com'è a scikit-learn o a Matplotlib, senza essere tradotto.

`````

`````{tab} Superiore

La vettorizzazione consiste nel dichiarare una singola operazione su un intero
array e nel delegarla in blocco a codice compilato, invece di riattraversare il
ciclo di valutazione dell'interprete a ogni elemento. Un `ndarray` di NumPy è
una vista tipizzata su un blocco di memoria, contiguo nel caso più comune. È la
tipizzazione a rendere possibile la delega. Il codice chiamato conosce infatti
in anticipo la dimensione in byte di ogni elemento e il modo in cui gli
elementi si combinano, mentre su una lista di oggetti Python dovrebbe
determinarli caso per caso.

Il costo eliminato è dunque l’*overhead* dell'interprete a ogni iterazione, e
su array grandi e con operazioni semplici la sua eliminazione vale due o tre
ordini di grandezza rispetto al ciclo Python equivalente. In particolare, NumPy
esegue le operazioni elemento-per-elemento con cicli in C ottimizzati e spesso
con istruzioni **SIMD**, che fanno operare il processore su più numeri con una
sola istruzione. I prodotti fra matrici di numeri decimali sono invece affidati
a librerie **BLAS** dedicate, codice specializzato di terzi. Ne segue la scelta
dell'array come struttura dati comune a tutto l'ecosistema: l'array è insieme
il formato di scambio fra le librerie e l'unità su cui il calcolo è veloce.

`````

## L'interprete, i notebook e il cloud

Python si può usare in tre modi, via via più comodi per chi sperimenta.

`````{tab} Elementare

Il modo più diretto è l’**interprete interattivo**: scrivi un'istruzione, premi
Invio e vedi subito il risultato. È come una calcolatrice con cui puoi
conversare.

Il secondo modo, più comodo, è il **notebook Jupyter**: un quaderno digitale
fatto di celle, in cui testo, codice, grafici e formule stanno nella stessa
pagina. Scrivi una cella, la esegui, e guardi il grafico che compare subito
sotto. Gran parte del machine learning si insegna e si pratica in questo modo.

Le celle condividono la memoria: ciò che una cella ha calcolato resta a
disposizione delle altre. Questa comodità nasconde però un tranello: se esegui
le celle in un ordine diverso da quello in cui compaiono sulla pagina, [il
quaderno segue l'ordine dei tuoi clic, non quello delle righe]{.pt-matita}.
Supponi che una cella fissi a 10 euro il prezzo di un biglietto e che la
seguente lo raddoppi: se esegui la seconda due volte, il prezzo diventa 40,
mentre chi rilegge la pagina si aspetta 20. Quando un risultato non si spiega,
il rimedio è riavviare il notebook con il comando del suo menu, che ne svuota
la memoria, e rieseguire tutte le celle da capo, dall'alto in basso.

Il terzo modo è **Google Colab**, utile se non vuoi installare nulla: ti mette
a disposizione nel browser un notebook gratuito, spesso con una scheda grafica
in prestito. Il notebook funziona sui computer di Google invece che sul tuo,
cioè nel **cloud**, e basta per addestrare un modello senza possedere un
computer potente.

`````

`````{tab} Superiore

L'interprete interattivo è un **REPL** (*read–eval–print loop*). La sua
versione arricchita, `IPython`, è anche il motore dei notebook Jupyter in
Python. Un notebook Jupyter è un documento `.ipynb` (un file JSON che contiene
le celle), eseguito da un **kernel** che mantiene lo stato tra una cella e
l'altra. Da questo stato derivano la potenza dell'esecuzione fuori ordine e i
suoi tranelli. Ad esempio, una cella come `p = p * 2` cambia il valore di `p` a
ogni riesecuzione. Poiché lo stato è conservato nel kernel e non nel file, [un
notebook è riproducibile solo se, riavviato il kernel e rieseguito dall'alto,
produce gli stessi risultati]{.pt-matita}.

**Google Colab** è un ambiente Jupyter gestito, che offre acceleratori hardware
(GPU/TPU) gratuitamente, entro certi limiti. È ideale per la prototipazione e
per la didattica riproducibile.

`````

## Preparare l'ambiente: la prima riga eseguita davvero

Gli esempi si possono provare in due modi: nel browser, senza installare
niente, oppure sul proprio computer.

### Senza installare niente

Quasi ogni capitolo esiste anche come notebook su Google Colab, con tutte le
celle già pronte e nell'ordine giusto. Il notebook funziona nel browser e quasi
tutte le librerie sono già installate; di solito la prima cella aggiunge quelle
che mancano. Le celle si eseguono in ordine, a partire dalla prima, perché
ognuna può usare ciò che hanno calcolato le precedenti. Per eseguirne una basta
premere il triangolino che le sta accanto. Servono soltanto un browser e un
account Google. È il modo più rapido per provare gli esempi mentre si legge.

:::{only} html
Il collegamento, dove c'è, sta in testa al capitolo («Esegui il codice»).
:::

:::{only} latex
Il codice di quasi ogni capitolo si esegue online, su book.paithon.it.
:::

### Sul proprio computer

Per lavorare sul proprio computer serve un **terminale**, cioè la finestra in
cui si danno i comandi al computer scrivendoli, invece di cliccare. Su macOS e
su Linux si chiama *Terminale*, su Windows *Prompt dei comandi* (o
*PowerShell*). Serve anche Python 3.13 o successivo, perché le versioni delle
librerie usate negli esempi non si installano su un Python troppo vecchio:
NumPy 2.5 e scikit-learn 1.10 richiedono almeno la 3.12, e librosa 1.1, la
libreria per l'audio, la 3.13.

Su Linux di solito Python è già installato. Le distribuzioni, cioè le varianti
di Linux come Ubuntu e Debian, ne contengono però una versione più vecchia
della 3.13 se non sono recenti: Ubuntu 24.04, ad esempio, ha la 3.12. La
versione si controlla con il comando `python3 --version` e, se è troppo
vecchia, se ne installa un'altra accanto, con un programma gratuito come `uv`.
Il Python di sistema non va sostituito, perché lo usano altri programmi.

Per installare `uv` si copia nel terminale il comando per Linux che si trova
nella pagina «Installation» della sua documentazione, su `docs.astral.sh/uv`:
il primo che comincia con `curl` o, se il terminale risponde di non trovare
`curl`, quello che comincia con `wget`. Per incollarlo si usa il tasto destro
del mouse, perché nel terminale `Ctrl+V` di solito non funziona. Poi si chiude
il terminale e se ne apre uno nuovo, perché quello già aperto può non trovare
`uv`. A questo punto il comando `uv python install 3.13` installa Python.

Su macOS il comando `python3` c'è già, ma avvia un segnaposto, il file
`/usr/bin/python3`: la prima volta che lo usi, propone di installare gli
strumenti da sviluppatore di Apple, che contengono una versione vecchia di
Python. Per questo anche su macOS, come su Windows, Python si scarica da
`python.org`. Alla fine dell'installazione si apre la cartella di Python: fai
doppio clic su `Install Certificates.command`, che scarica i certificati con cui
Python verifica l'identità dei siti. Senza quel passo, i programmi che scaricano
dati dalla rete possono fermarsi con un errore.

Su Windows il sito propone per primo il *Python install manager*, un programma
che aggiunge al terminale i comandi `python` e `py`: la prima volta che ne usi
uno, se Python non è ancora installato, lo scarica e lo installa. Se invece
scegli lo *standalone installer*, che installa Python direttamente, prima di
premere «Install Now» spunta la casella «Add python.exe to PATH», che indica al
terminale dove si trova Python. Senza la spunta il terminale non trova il
comando `python`, e al suo posto si usa `py`.

A installazione finita apri un terminale nuovo, perché quello già aperto può
non trovare il Python appena installato. I passi per provarlo sono quattro (su
Windows il comando si chiama `python`, oppure `py`, al posto di `python3`; su
Linux, se hai usato `uv`, si chiama `python3.13`):

1. `python3 --version` mostra quale Python risponde: il secondo numero deve
   essere almeno 13, come in `Python 3.13.5`;
2. `python3` apre l'interprete, e compaiono tre segni di maggiore, `>>>`;
3. `import this` è un'istruzione: la scrivi dopo i tre segni e premi Invio;
4. `exit()` chiude l'interprete.

I tre segni di maggiore si chiamano **prompt**: sono l'invito a scrivere, il
modo in cui l'interprete dice «tocca a te». Finché li vedi, sei dentro
l'interprete e non nel terminale.

Le istruzioni scritte nell'interprete vanno perse quando lo si chiude. Per
conservare un programma bisogna quindi scriverlo in un file di testo con
estensione `.py` (per esempio `primo.py`, che contiene la riga
`print("ciao")`) ed eseguirlo con `python3 primo.py`.

Il terminale lavora sempre dentro una cartella, all'inizio di solito la tua
cartella personale, quella con il tuo nome utente, e Python cerca lì
`primo.py`. Se il file è altrove, prima spostati nella sua cartella con il
comando `cd`: ad esempio, se lo hai salvato nella cartella `esercizi` dentro
quella personale, scrivi `cd esercizi`. Un nome che contiene spazi va fra
virgolette.

A volte il nome vero di una cartella non è quello che vedi: su macOS, ad
esempio, Documenti per il terminale si chiama `Documents`. Il modo più sicuro è
scrivere `cd` e uno spazio, trascinare la cartella nella finestra del terminale
e premere Invio: il percorso esatto si scrive da solo.

Il file si può scrivere con qualunque editor che salvi testo semplice, cioè
senza formattazione (TextEdit, su macOS, di norma ne aggiunge una), ma è meglio
usarne uno che conosca Python e segnali gli errori mentre scrivi. I due più
diffusi sono Visual Studio Code e PyCharm, entrambi gratuiti.

Può capitare che un programma non termini mai (basta un ciclo scritto male):
in quel caso lo si interrompe premendo `Ctrl+C`.

### Le librerie, e l'ambiente in cui metterle

Le librerie scientifiche non sono comprese in Python: si installano con `pip`,
il programma che le scarica dalla rete (da PyPI, l'archivio pubblico dei
pacchetti Python) e le colloca al posto giusto. Prima di installarle, però,
bisogna preparare il posto in cui metterle, per una ragione che di solito si
impara a proprie spese.

Succede così: hai un progetto che funziona e che non tocchi da mesi, e nel
frattempo, per un esercizio nuovo, aggiorni una libreria. La versione nuova ha
cambiato il nome di un comando, e il vecchio progetto smette di funzionare.
Nessuno ti avverte che la causa è l'aggiornamento: te ne accorgi settimane
dopo, quando riapri quel progetto e non parte più.

Il rimedio è un **ambiente virtuale** (*virtual environment*), cioè una
cartella dentro il progetto che contiene un proprio interprete e le proprie
librerie, separate da quelle di tutti gli altri progetti. L'ambiente si crea
una volta, poi si attiva, e da quel momento `pip` installa le librerie al suo
interno. Sono tre comandi, da dare nella cartella del progetto (se hai
installato Python 3.13 con `uv`, nel primo scrivi `python3.13` al posto di
`python3`):

```text
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib scikit-learn
```

Su Windows i primi due cambiano e il terzo resta uguale. Scrivili tutti e tre
nella stessa finestra del *Prompt dei comandi*, perché PowerShell, con le
impostazioni predefinite, può rifiutarsi di attivare l'ambiente:

```text
py -m venv .venv
.venv\Scripts\activate
pip install numpy pandas matplotlib scikit-learn
```

Con il Python di sistema, su Debian e su Ubuntu il primo comando può
interrompersi segnalando che manca `ensurepip`, cioè la parte di Python che
mette `pip` nell'ambiente. Queste due distribuzioni, infatti, la forniscono
separatamente: va installata una volta sola, con
`sudo apt install python3-venv`, e poi si ripete il primo comando. La parola
`sudo` davanti a un comando significa «questo lo faccio da amministratore», e
per questo il terminale chiede la password. I permessi di amministratore servono
perché stai aggiungendo qualcosa all'intero computer, e non al singolo progetto.

Se invece hai installato Python 3.13 con `uv`, il messaggio su `ensurepip` vuol
dire che nel primo comando è rimasto `python3`. Cancella allora la cartella
`.venv`, con `rm -r .venv`, e ripeti il comando con `python3.13`. Se non la
cancelli, nell'ambiente resta il `python3` vecchio, che non troverà le librerie
quando le avrai installate.

Nel primo comando, `-m` vuol dire «esegui il modulo che si chiama così»; un
**modulo** è un file di Python che si può sia eseguire sia importare. Questa
opzione serve ad avviare uno strumento incluso in Python, invece di un file
scritto da te, e qui lo strumento è `venv`.

Il secondo comando attiva l'ambiente, e vale soltanto per il terminale che hai
davanti. Su Linux e su macOS si usa `source`, che esegue dentro il terminale
stesso le istruzioni contenute in un file, qui `.venv/bin/activate`. Quelle
istruzioni cambiano le impostazioni del terminale, che da quel momento cerca
`python3` e `pip` prima di tutto nell'ambiente. Un programma avviato a parte
non potrebbe cambiarle, e per questo serve `source`. Su Windows basta scrivere
il percorso del file, `.venv\Scripts\activate`. Si vede subito se ha
funzionato: all'inizio della riga del terminale compare `(.venv)`, che resta lì
finché l'ambiente è attivo.

Quando hai finito di lavorare, esci dall'ambiente con `deactivate`, e la
scritta `(.venv)` scompare. La volta dopo non serve ricrearlo né reinstallare
le librerie: apri il terminale, spostati nella cartella del progetto e ripeti
soltanto il secondo comando.

Per avere le stesse librerie su un'altra macchina, con l'ambiente attivo lancia
il comando `pip freeze > requirements.txt`, che scrive in un file l'elenco
delle librerie installate, con le loro versioni. Sull'altra macchina, dentro un
ambiente nuovo, il comando `pip install -r requirements.txt` le reinstalla a
partire da quel file.

Esistono anche altri strumenti per gestire gli ambienti, come `conda` o lo
stesso `uv`, che non si limita a installare Python: potresti incontrarli in una
guida, e svolgono questo compito con comandi diversi. Per gli esempi, comunque,
bastano `venv` e `pip`.

```{figure} ../figures/preparare-ambiente-python.svg
:name: fig-ambiente-python
:alt: "Anatomia di un ambiente di lavoro: in basso il sistema operativo, con l'installazione di Python valida per tutta la macchina; sopra, la cartella del progetto, che contiene i file di codice e un ambiente virtuale isolato con il proprio interprete e le proprie librerie; a lato l'editor, collegato da una freccia all'interprete dell'ambiente virtuale."
:width: 92%

L'ambiente virtuale è una scatola dentro il progetto: le librerie installate
restano al suo interno, e due progetti sulla stessa macchina possono usare
versioni diverse della stessa libreria senza interferire.
```

Con la separazione mostrata nella {numref}`fig-ambiente-python`, nemmeno il
Python di sistema viene modificato, ed eliminare la cartella di un progetto
significa eliminare anche il suo ambiente.

Infine, i notebook si possono usare anche sul proprio computer. Con l'ambiente
attivo, il comando `pip install jupyterlab` installa il programma necessario, e
il comando `jupyter lab` lo avvia e apre i notebook nel browser, come su Colab.

## Dagli strumenti al linguaggio

A questo punto resta da imparare il linguaggio. Si comincia dalla sintassi di
base e dai contenitori che Python comprende già (liste, tuple, dizionari,
insiemi). Si prosegue con le tre librerie che servono per lavorare con i
numeri, con le tabelle e con i grafici. Con questi strumenti il
{doc}`capitolo di matematica </Matematica/overview>` esegue i suoi calcoli, e
quello sul {doc}`machine learning </MachineLearning/overview>` costruisce i
primi modelli.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Python domina l'AI perché è facile da leggere, perché per quasi tutto c'è già
  una libreria pronta e perché lo usano moltissime persone. Non è veloce, ma
  affida i calcoli pesanti a librerie scritte in linguaggi più veloci, e si
  limita a dare gli ordini.
- Le librerie formano una torre: alla base c'è NumPy (i numeri), e sopra ci
  sono Pandas (le tabelle), Matplotlib (i grafici) e scikit-learn. PyTorch, con
  cui si costruiscono le reti neurali, sta accanto alla torre più che sopra:
  esegue i calcoli con un motore proprio, e con NumPy si limita a scambiare i
  dati.
- Scrivere il calcolo sull'intero blocco, invece che numero per numero, fa
  guadagnare tempo perché il pedaggio che Python paga a ogni giro di un ciclo
  si paga così una volta sola.
- Il codice si può provare in tre modi: con l’interprete (scrivi una riga e
  risponde subito), con i notebook (quaderni fatti di celle) e con Colab, che
  offre gratis un notebook nel browser, spesso con una scheda grafica.
- Nei notebook le celle condividono la memoria, e questo nasconde un tranello:
  se le esegui in disordine può comparire un risultato che, rileggendo la
  pagina, non si spiega. Il rimedio è riavviare il notebook, così la memoria
  si svuota, e rieseguire tutto dall'alto in basso.
- Sul proprio computer le librerie di ogni progetto si installano in un
  ambiente virtuale (lo crea `venv`), una cartella che fa da scatola e le tiene
  separate da quelle di tutti gli altri progetti.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Python domina l'AI per la leggibilità, per l'ecosistema e per la comunità,
  più che per la velocità di esecuzione: fa da collante fra librerie compilate
  in C/C++/CUDA.
- Lo stack scientifico è organizzato a strati: alla base c'è NumPy, su cui
  poggiano Pandas, Matplotlib e scikit-learn. PyTorch e TensorFlow stanno
  invece a fianco dello stack: hanno un motore di calcolo proprio, e con NumPy
  si limitano a scambiare i dati.
- Il guadagno della vettorizzazione viene dall'eliminazione dell’*overhead*
  dell'interprete a ogni iterazione, e su array grandi e con operazioni
  semplici vale due o tre ordini di grandezza rispetto al ciclo Python
  equivalente. I prodotti fra matrici di numeri decimali sono affidati a BLAS.
- Si lavora nell’interprete, nei notebook Jupyter e su Colab, che offre GPU
  gratuite nel browser, entro certi limiti. Nei notebook un *kernel* mantiene
  lo stato, e da questo nascono i tranelli dell'esecuzione fuori ordine. In
  locale, un ambiente virtuale per ogni progetto (lo crea `venv`) tiene
  separate le dipendenze.
```

`````
