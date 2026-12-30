---
titolo_ricerca: "PyTorch: costruire reti neurali in pratica"
descrizione: "Che cos'è PyTorch: la filosofia del grafo dinamico, perché ha
  vinto nella ricerca, come è fatto lo stack, l'installazione e il primo
  contatto."
---
# PyTorch: costruire reti in pratica

```{image} ../figures/aperture/pytorch.png
:class: pt-apertura only-light
:width: 100%
:alt: Una mano tiene una fiaccola accesa.
```

```{image} ../figures/aperture/pytorch-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una mano tiene una fiaccola accesa.
```

C'è stato un periodo, fra il 2011 e il 2016, in cui chi voleva fare deep
learning all'avanguardia aveva una buona ragione per imparare Lua, un
linguaggio di scripting nato in Brasile e noto soprattutto per gli *addon* di
World of Warcraft. La ragione era **Torch**, una libreria di calcolo
scientifico potente e veloce, che si comandava proprio da Lua. La usavano il
gruppo di Yann LeCun alla New York University e, nei suoi primi anni,
DeepMind.

Nel 2016, nei laboratori di Facebook AI Research (oggi Meta AI), un piccolo
gruppo, fra cui lo stagista Adam Paszke, Sam Gross e Soumith Chintala, decise
di rifare da zero l'interfaccia di Torch, cioè la parte attraverso cui un
programma comunica con la libreria. Il gruppo la riscrisse in Python e
conservò, almeno all'inizio, il motore di calcolo in C su cui Torch già si
basava. Il risultato, uscito in versione di prova all'inizio del 2017, si
chiama **PyTorch** {cite}`paszke2019pytorch`. In pochi anni è diventato lo
strumento standard della ricerca sull'intelligenza artificiale in tutto il
mondo: lo usa la grande maggioranza degli articoli di ricerca recenti e dei
modelli pubblicati su Hugging Face, l'archivio pubblico in cui la comunità li
condivide.

Anche il ciclo di cinque righe mostrato nella
{doc}`sezione sulla backpropagation </RetiNeurali/backpropagation>` era
scritto in PyTorch. In questo capitolo ripartiamo da quelle righe: prima la
riga che esegue al posto nostro il passaggio all'indietro, poi i pezzi del
ciclo, uno alla volta, fino a ricomporre il ciclo intero e a eseguirlo sulle
stesse cifre scritte a mano.

## La filosofia: il grafo si costruisce mentre giri

La scelta di fondo di PyTorch riguarda *quando* i calcoli vengono eseguiti.
Questi calcoli sono operazioni sui tensori, cioè su array di numeri a più
dimensioni, presentati per esteso nella
{doc}`sezione che porta il loro nome <tensori>`. Collegate fra loro da frecce,
queste operazioni formano il **grafo computazionale** (*computational graph*):
ogni freccia indica quale risultato entra in quale operazione successiva, e
in termini tecnici la struttura è un grafo orientato aciclico. Su questo grafo
si calcoleranno le derivate, e la domanda è se vada dichiarato per intero
prima di eseguire qualunque calcolo, o se possa nascere mentre il programma è
in esecuzione.

`````{tab} Elementare
Per fare un percorso in auto ci sono due modi. Nel primo stampi l'itinerario
completo prima di partire e lo segui alla lettera; se trovi una strada chiusa,
devi tornare a casa e ristamparlo da capo. Nel secondo usi il navigatore, che
ricalcola il percorso strada facendo e a ogni incrocio sa dove ti trovi.

Un **framework** è una libreria abbastanza grande da imporre anche il modo in
cui si scrive il programma, oltre a offrire funzioni pronte. I primi framework
di deep learning funzionavano come l'itinerario stampato: prima descrivevi
*tutta* la rete, cioè scrivevi l'intero grafo, poi la consegnavi al motore di
calcolo e la eseguivi. Se qualcosa andava storto, capire che cosa fosse
successo era un'impresa. PyTorch funziona come il navigatore: [ogni
riga di codice viene eseguita subito]{.pt-matita}, puoi fermarti a guardare i
numeri in qualunque punto, e correggere un errore è facile come in qualsiasi
programma Python.

Con il navigatore acceso, il percorso cambia mentre viaggi. Se piove prendi la
statale, se il traffico è fermo lasci l'autostrada un'uscita prima, e se oggi
le commissioni sono tre invece di una il giro si allunga. Le decisioni si
prendono a ogni incrocio, guardando la strada da lì. Un modello scritto in
PyTorch decide allo stesso modo: può contenere una riga che dice "se il valore
è negativo, prendi l'altra strada", o un ciclo di calcoli che oggi si ripete
due volte e domani sette, perché la frase che il modello deve leggere è più
lunga. Con l'itinerario stampato, quel ciclo andava previsto per intero in
anticipo, sul foglio.

Questa comodità ha anche uno svantaggio. Chi tiene in mano il foglio conosce
l'intero tragitto prima di muoversi, e può studiarlo a tavolino: accorpare due
commissioni che stanno nella stessa via, evitare il giro largo, fare il pieno
dove la benzina è più economica. Il navigatore non ha questa visione
d'insieme, perché decide un incrocio alla volta. Per questo motivo i programmi
costruiti incrocio per incrocio sono stati per anni un po’ più lenti di quelli
descritti interamente in anticipo.

Col tempo, però, i navigatori sono migliorati. Quando si accorgono che il
tragitto è sempre lo stesso, lo studiano una volta sola e da quel momento lo
percorrono di filato; dove la strada non si lascia prevedere tornano a
decidere incrocio per incrocio, e se il tragitto cambia lo studiano di nuovo.
PyTorch fa lo stesso dal 2023, e così recupera una parte del ritardo, tanto
più grande quanto più il viaggio è lungo e sempre uguale. Su un tragitto
breve, invece, studiarlo può richiedere più tempo di quanto ne faccia
risparmiare.
`````

`````{tab} Superiore
PyTorch segue il paradigma **define-by-run**, reso popolare nel 2015 dal
framework giapponese Chainer: [il grafo computazionale non viene dichiarato
in anticipo, ma è costruito dinamicamente durante l'esecuzione]{.pt-matita},
registrando ciascuna operazione nel momento in cui avviene. Il paradigma
opposto è il *define-and-run* di TensorFlow 1.x, in cui si compilava prima un
grafo statico, eseguito poi all'interno di una `Session`.

Ne segue che il *control flow* all'interno del modello è normale Python (`if`,
`for`, ricorsione), che il debugging si fa con gli strumenti ordinari
(`print`, `pdb`) e che le reti a struttura variabile, come quelle che
elaborano sequenze di lunghezza diversa o alberi, si scrivono in modo
naturale. Lo stesso TensorFlow, con la versione 2.0 del 2019, ha adottato di
default l'esecuzione *eager*.

Lo svantaggio storico era un'ottimizzazione minore di quella possibile su un
grafo compilato. Da PyTorch 2.0 (2023) `torch.compile` recupera una parte del
divario. La funzione cattura dal bytecode Python i tratti di grafo che riesce
a tracciare e li compila *just-in-time* in kernel fusi; dove non ci riesce
torna all'esecuzione ordinaria (un *graph break*), e ricompila quando cambiano
le forme dei tensori o il ramo preso. Il codice non va riscritto, ma il
guadagno dipende dal modello, e sui modelli piccoli può essere negativo.
`````

## Perché ha vinto nella ricerca

Nel 2017 PyTorch era l'ultimo arrivato. Lo strumento di riferimento per il
deep learning era TensorFlow {cite}`abadi2016tensorflow`, la libreria di
Google uscita nel 2015 e allora la più usata. Cinque anni dopo i rapporti si
erano invertiti, almeno nei laboratori, dove ormai la maggior parte degli
articoli scientifici dichiara di aver usato PyTorch.

La ragione sta nel modo in cui si lavora nella ricerca: si scrive un'idea,
quasi sempre sbagliata, la si esegue, si guardano i valori intermedi e la si
modifica. [Serve quindi uno strumento che si possa aprire e ispezionare mentre
il programma è in esecuzione]{.pt-matita}. Con un grafo dichiarato per intero
in anticipo, il programma si scrive in due linguaggi insieme, Python e quello
del grafo, e un errore va cercato con strumenti diversi da quelli di Python.
Con il grafo costruito durante l'esecuzione bastano un `print` e il debugger
di sempre.

Da questa comodità è nato un circolo virtuoso. Gli autori degli articoli
pubblicano il loro codice in PyTorch, e chi vuole riprodurne i risultati usa a
sua volta PyTorch; le librerie costruite sopra di esso (Hugging Face
Transformers per i modelli di linguaggio, torchvision per le immagini) nascono
pensate prima di tutto per questo framework. Nel 2022 Meta ha ceduto il
progetto alla PyTorch Foundation, appena costituita all'interno della Linux
Foundation, e da allora PyTorch non appartiene più a un'azienda: è governato
da una fondazione neutrale.

PyTorch non ha vinto *ovunque*, però. TensorFlow resta diffuso dove un modello
non è più oggetto di studio ma viene messo in funzione, dentro i sistemi di
un'azienda o in un'app del telefono. I concetti, in ogni caso, sono gli stessi
nei due mondi, e chi ha imparato uno dei due framework legge l'altro senza
fatica.

## Lo stack: Python sopra, C++ sotto

Uno strumento così comodo potrebbe sembrare lento, dato che Python non è noto
per la sua velocità. In PyTorch, però, Python decide soltanto quali operazioni
eseguire. A eseguirle è un motore di calcolo compilato, scritto in C++, che le
invia all'hardware disponibile. Questi strati sovrapposti, dal codice Python
fino all'hardware, formano lo **stack** di PyTorch
({numref}`fig-stack-pytorch`).

```{figure} ../figures/stack-pytorch.svg
:name: fig-stack-pytorch
:alt: "Diagramma a strati: alla base l'hardware con CPU, GPU e MPS; sopra il motore C++ con ATen e autograd; sopra ancora l'API Python con torch, torch.nn e torch.optim; in cima il tuo modello."
:width: 85%

Lo stack: il tuo modello è normale codice Python, ma ogni operazione scende
nel motore di calcolo scritto in C++, e da lì passa all'hardware disponibile.
```

`````{tab} Elementare
Un ristorante ha una sala e una cucina. La sala, con il menu e il cameriere
che prende l'ordine, è Python: è accogliente, è flessibile e parla la tua
lingua. La cucina è il motore di calcolo scritto in C++: quando ordini
"moltiplica queste due matrici", a preparare il piatto sono cuochi
velocissimi, cioè routine di calcolo già compilate. Tu non entri mai in
cucina: ordini in Python, e la velocità è quella della cucina.

La cucina tiene anche un registro delle comande, annotate in ordine di
arrivo. Il registro permette di ripercorrere all'indietro tutte le operazioni
eseguite, ed è su questo percorso all'indietro che si basa l'apprendimento di
una rete.

Le postazioni della cucina, poi, sono più d'una, e due postazioni non lavorano
insieme sullo stesso piatto. Il fornello cucina bene qualunque cosa, ma un
piatto alla volta: è la CPU. La griglia grande prepara in una sola passata una
montagna di piatti identici: è la scheda grafica.

A scegliere la postazione è il capocuoco, che guarda dove si trovano già gli
ingredienti di quell'ordine e manda lì la comanda, perché trascinare le casse
da una postazione all'altra richiede tempo. Se però le casse di un ordine
stanno in parte alla griglia e in parte al fornello, il piatto non parte: il
capocuoco non le sposta da sé, e a chiedere di portarle tutte nella stessa
postazione devi essere tu.

La velocità è quella della cucina solo finché l'ordine è grosso. Se
chiedi un chicco di riso alla volta, la griglia resta ferma e tutto il tempo
se ne va nei viaggi del cameriere, avanti e indietro con foglietti da una
riga. Per questo in PyTorch [si lavora su blocchi interi di numeri, e non su
un numero per volta]{.pt-matita}.
`````

`````{tab} Superiore
L'API Python (`torch`, `torch.nn`, `torch.optim`, `torch.utils.data`) è uno
strato sottile posto sopra **ATen**, la libreria C++ dei tensori, e sopra il
motore autograd, che registra le operazioni e calcola i gradienti. Un
**dispatcher** indirizza ogni operazione al kernel adatto al dispositivo su
cui si trova il tensore: BLAS e librerie analoghe su CPU; su GPU NVIDIA,
cuBLAS per le moltiplicazioni fra matrici e cuDNN per convoluzioni e
normalizzazioni; Metal Performance Shaders (MPS) su Apple Silicon. Il
dispatcher, tuttavia, non sposta i dati: un'operazione che riceve tensori su
dispositivi diversi solleva un errore, e il trasferimento va richiesto
esplicitamente dal codice Python.

Per il passaggio in produzione si usano `torch.compile` (fusione e
compilazione JIT dei kernel), l'esportazione in ONNX verso runtime esterni ed
ExecuTorch per i dispositivi mobili ed embedded.

La divisione del lavoro è netta: Python decide *cosa* calcolare, il motore C++
decide *come*. Il passaggio dall'uno all'altro, però, ha un costo fisso: ogni
operazione attraversa il dispatcher prima di arrivare al kernel, e
l'attraversamento richiede un tempo dell'ordine dei microsecondi, che non
dipende dalla dimensione dei tensori. Su un tensore da diecimila elementi
questo ritardo è
trascurabile; su diecimila operazioni da un solo elemento occupa quasi tutto
il tempo di esecuzione. Per questo [si lavora su blocchi interi di
numeri e non su un numero per volta]{.pt-matita}, ed è per la stessa ragione
che `torch.compile` fonde in un solo kernel le operazioni piccole eseguite in
sequenza.

```python
import time
import torch

x = torch.zeros(10_000)
t0 = time.perf_counter()
for i in range(len(x)):
    x[i] += 1                      # diecimila operazioni da un numero
t_ciclo = time.perf_counter() - t0
t0 = time.perf_counter()
x += 1                             # un'operazione da diecimila numeri
t_vettore = time.perf_counter() - t0
print(f"il ciclo costa {t_ciclo / t_vettore:.0f} volte l'operazione vettoriale")
```

Il rapporto stampato si calcola sui tempi misurati, quindi cambia da una
macchina all'altra e da un'esecuzione all'altra, ma non scende sotto le
migliaia.
`````

## Installazione e primo contatto

La **GPU** è la scheda grafica, un chip nato per i videogiochi che si è
rivelato adatto a eseguire molti calcoli identici nello stesso momento.
NVIDIA, uno dei produttori di queste schede, chiama **CUDA** il modo in cui i
programmi comunicano con le schede che costruisce; per questo nel codice il
dispositivo si chiamerà `"cuda"` e non `"gpu"`.

PyTorch si installa come qualunque pacchetto Python, scrivendo una riga nel
terminale, cioè nella finestra in cui si danno comandi scritti al computer.
Sul sito ufficiale (`pytorch.org`) un selettore genera la riga adatta al tuo
sistema operativo e alla scheda grafica di cui disponi. Per gli esempi che
seguono basta la versione senza GPU:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

La riga installa due pacchetti: `torch`, cioè PyTorch, e `torchvision`, la
sua raccolta di strumenti per le immagini (dataset pronti, trasformazioni,
modelli pre-addestrati), che servirà dalla sezione sull'addestramento in poi.

L'indirizzo in fondo alla riga serve su Linux. Lì `pip`, il programma che
scarica e installa le librerie di Python, in mancanza di altre indicazioni
sceglie un pacchetto che contiene anche le librerie CUDA: qualche gigabyte
che su una macchina senza scheda grafica occupa inutilmente banda e spazio su
disco. Su Windows e su macOS il
pacchetto predefinito non contiene le librerie CUDA (quello per macOS ha
invece il supporto alla scheda grafica dei Mac con chip Apple), quindi la
riga si riduce a `pip install torch torchvision`.

Sui Mac con processore Intel quella riga si ferma con un errore, perché PyTorch
non pubblica più pacchetti per quei computer: lì gli esempi si eseguono su
Colab, di cui parla il {doc}`capitolo su Python </Python/overview>`.

Un primo esempio mostra, in piccolo, i tensori e il calcolo automatico dei
gradienti.

```python
import torch

print(torch.__version__)          # versione installata
print(torch.cuda.is_available())  # True con una GPU NVIDIA o AMD utilizzabile

x = torch.tensor(3.0, requires_grad=True)  # un tensore "osservato"
y = x**2 + 2*x                             # y = x² + 2x, calcolato subito
y.backward()                               # gradiente automatico
print(x.grad)                              # la derivata di y in x=3 -> tensor(8.)
```

Non c'è niente da dichiarare o da preparare in anticipo: si scrivono le
operazioni come su un foglio, e PyTorch calcola la derivata da solo.

La derivata misura quanto cambia il risultato quando l'ingresso si sposta di
poco, e in questo caso vale $8$. Ad esempio, se $x$ passa da $3$ a $3{,}01$,
cioè cresce di un centesimo, $y$ passa da $15$ a $15{,}0801$ e cresce di circa
otto centesimi: otto volte lo spostamento dell'ingresso. Questo numero si
chiama gradiente. La riga `y.backward()` lo calcola, e PyTorch lo conserva in
`x.grad`. È il passaggio all'indietro che la {doc}`sezione sulla
backpropagation </RetiNeurali/backpropagation>` lasciava a una libreria,
eseguito qui in una riga sola.

Le regole di derivazione della {doc}`sezione su analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>` danno lo stesso numero: la derivata di
$x^2 + 2x$ è $2x + 2$, che in $x = 3$ vale appunto $8$. Su scala molto più
grande, è lo stesso meccanismo con cui si addestra ogni rete neurale.

## Gli strumenti e il mestiere

Il percorso ha due parti, e la prima presenta tre strumenti. I tensori sono
gli array di numeri su cui tutto si appoggia, e portano con sé il
meccanismo che calcola le derivate in automatico. I moduli permettono di
costruire un modello pezzo per pezzo e di misurare quanto sbaglia.
L’addestramento, infine, è il ciclo di cinque passi che in PyTorch si scrive
riga per riga, invece di affidarlo a un singolo comando; lo si esegue poi su
un problema vero, la lettura di cifre scritte a mano.

La seconda parte applica questi strumenti a problemi che non sono esercizi.
Si comincia dal flusso di lavoro, cioè dall'ordine delle operazioni che si
ripete in ogni progetto, e dal ciclo con cui un modello si migliora. La
sezione sui dati su misura mostra poi come portare dentro la rete una
cartella di file propri, con `Dataset`, `DataLoader` e trasformazioni. Segue
una sezione che raccoglie i tre errori, di forma, di tipo e di dispositivo,
che bloccano più spesso chi comincia.

Il passaggio dal notebook agli script rende un esperimento ripetibile, e la
replica di un paper, cioè di un articolo scientifico, mostra come trasformare
quattro equazioni in codice eseguibile. Chiude il capitolo una
{doc}`sezione sulle prestazioni <prestazioni>`, dedicata al caso in cui il
modello funziona ma è troppo lento.

Alla fine del percorso saprai leggere, e scrivere, un programma di
addestramento completo (dati, modello, loss, ottimizzatore, valutazione,
salvataggio), cioè l'ossatura su cui si regge anche il codice della ricerca
in deep learning.

```{admonition} Se vuoi lo stesso percorso in forma di corso
:class: seealso
Qui si spiega *come funziona*. Per esercitarsi con i notebook alla mano c'è il
corso gratuito [Learn PyTorch for Deep Learning](https://www.learnpytorch.io/)
di Daniel Bourke, che tratta gli stessi argomenti in inglese, con codice
eseguibile e video: una buona palestra da affiancare alla lettura.
```

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- PyTorch nasce nel 2016 nei laboratori di Facebook (oggi Meta) come
  versione in Python di Torch, uno strumento più vecchio che si usava con un
  altro linguaggio. Oggi non appartiene più a un'azienda sola.
- Ogni riga viene eseguita subito, come su una calcolatrice: puoi fermarti a
  guardare i numeri in qualunque punto, e un errore si corregge come in un
  normale programma Python.
- Python è la sala del ristorante, mentre la cucina, che non vedi, è scritta
  in un linguaggio più veloce. Tu ordini in Python e la velocità è quella
  della cucina, ma solo se l'ordine è grosso: se chiedi un chicco di riso
  alla volta, il tempo se ne va tutto nel portare le comande.
- È lo strumento con cui oggi si fa la maggior parte della ricerca, ma non è
  l'unico. Chi lo ha imparato legge gli altri senza fatica, perché le idee
  (tensori, strati, gradienti) sono le stesse.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- PyTorch nasce nel 2016 a Facebook AI Research (oggi Meta AI) come
  interfaccia Python del vecchio motore Torch, comandato da Lua; esce in beta
  pubblica all'inizio del 2017, e dal 2022 è governato dalla PyTorch
  Foundation.
- La filosofia è define-by-run: ogni operazione è eseguita subito e il grafo
  computazionale si costruisce dinamicamente, quindi debugging e control flow
  sono normale Python.
- Python è lo strato superficiale: sotto lavorano ATen e autograd, scritti in
  C++, con kernel dedicati per CPU, GPU (CUDA) e Apple Silicon (MPS). Ogni
  operazione comporta un costo fisso di invio, per cui si lavora su blocchi
  di numeri; `torch.compile` (PyTorch 2.0) aggiunge la compilazione JIT.
- È lo standard *de facto* della ricerca; TensorFlow resta diffuso in
  produzione, e i concetti si trasferiscono da un framework all'altro senza
  difficoltà.
```
`````
