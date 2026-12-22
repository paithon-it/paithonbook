---
titolo_ricerca: "Grafi per il machine learning: nodi, archi, matrici"
descrizione: "Che cos'è un grafo e perché mette in crisi le reti classiche: nodi
  e archi, tre tipi di domanda, camminate casuali e un esempio dalla figura alla
  matrice."
---
# Il mondo come grafo

Molti dei dati che ti circondano sono fatti di oggetti e di collegamenti fra un
oggetto e l'altro. I contatti del tuo telefono sono persone che, a loro volta,
si conoscono fra loro; una molecola è un insieme di atomi uniti da legami; le
pagine del web sono collegate dai link. Lo stesso vale per la rete stradale di
una città, per i pagamenti fra conti bancari, per le citazioni fra articoli
scientifici e per le proteine che interagiscono in una cellula. In tutti questi
casi l'informazione più preziosa sta nei collegamenti fra le cose più che
*dentro* ciascuna, e per questo non basta esaminare un oggetto alla volta:
conta anche chi gli sta accanto.

Prima di vedere come si dà un grafo in ingresso a una rete neurale servono due
cose: un vocabolario per descrivere i grafi e un esame dei problemi di fondo,
che spiegano *perché* siano necessari strumenti nuovi.

## Nodi e archi: l'anatomia di un grafo

Un **grafo** è formato da un insieme di oggetti, i **nodi** (*nodes*), e da un
insieme di coppie di nodi, gli **archi** (*edges*), che indicano quali oggetti
sono collegati. Disegnato, un grafo è un insieme di punti uniti da linee. Nodi
e archi bastano a descrivere la struttura, e tutto il resto (versi, pesi,
caratteristiche) le aggiunge informazione. In altri testi si
trovano anche i nomi *vertici* e *spigoli*, che indicano gli stessi oggetti. La
{numref}`fig-grafo-anatomia` mostra un grafo minuscolo, di cinque nodi, su cui
svolgeremo gli esempi numerici.

```{figure} ../figures/grafo-anatomia.svg
:name: fig-grafo-anatomia
:alt: Un grafo non diretto di cinque nodi con i suoi archi; accanto a ogni nodo un vettore di tre feature; il nodo 3 e i tre archi che ne escono sono in terracotta, gli altri quattro nodi in teal; a destra la matrice di adiacenza A e la matrice delle feature X.
:width: 100%

Un grafo di 5 nodi. Le tre caselle accanto a ogni nodo sono le sue
caratteristiche, un numero per casella; nel disegno restano vuote, perché i
numeri che contengono dipendono da che cosa sono i nodi. A destra le stesse
informazioni sono raccolte in due tabelle: la tabella $\mathbf{A}$, detta
matrice di adiacenza, indica quali nodi sono collegati, e la tabella
$\mathbf{X}$ raccoglie le caselle di tutti i nodi, una riga per nodo. In
terracotta i tre archi che escono dal nodo 3 e portano ai suoi vicini: poiché
sono tre, si dice che il nodo 3 ha grado 3.
```

I nodi a cui un nodo è collegato sono i suoi **vicini** (*neighbors*),
l'insieme dei vicini è il suo **vicinato** (*neighborhood*) e il loro numero è
il suo **grado** (*degree*). In matematica una tabella di numeri si chiama
matrice, e per questo la tabella $\mathbf{A}$ prende anche il nome di matrice
di adiacenza.

Tre distinzioni servono di continuo: se gli archi hanno un verso, se hanno un
peso, e quali caratteristiche portano con sé i nodi.

`````{tab} Elementare

Gli archi possono avere un verso oppure no. In una rete di amicizie
l'amicizia è reciproca (se io sono tuo amico, tu sei mio amico), quindi gli
archi non hanno freccia e il grafo si dice **non diretto**. Sui social, invece,
nella rete di «chi segue chi» puoi seguire una persona che non ti segue: ogni
arco ha dunque un verso, e il grafo si dice **diretto**.

Un arco può anche avere un **peso**, cioè un numero che dice quanto è forte il
collegamento, oppure quanto è lungo. Fra due persone, ad esempio, il peso può
essere il numero di messaggi che si scambiano; fra due città, la distanza in
chilometri. Un grafo senza pesi equivale a un grafo in cui ogni arco vale 1:
il collegamento c'è oppure non c'è.

Infine i nodi, e a volte anche gli archi, portano con sé delle
caratteristiche, che si chiamano anche *feature*: per una persona l'età e gli
interessi, per un atomo il tipo di elemento. Nella figura le caratteristiche
sono le tre caselline accanto a ogni nodo, una per caratteristica.

Che cosa mettere nelle caselline dipende da che cosa sono i nodi. Se i nodi
fossero persone, le caselle di una persona potrebbero contenere $14$ (gli
anni), $2$ (gli sport che pratica) e $300$ (i messaggi che manda in un giorno).
Una fila di numeri come questa si chiama **vettore**. Quando più avanti si
legge che un nodo «diventa un vettore», o che «i messaggi sono vettori», si
intende una fila di caselline come questa. Il numero delle caselline si decide
una volta per tutte all'inizio, ed è lo stesso per tutti i nodi. Nel disegno
sono tre perché tre ci stanno nella pagina; in un caso reale sono decine o
centinaia.

Fila di numeri, vettore e rappresentazione sono quindi tre nomi per lo stesso
oggetto. Vettore è il nome proprio dell'oggetto, cioè di una fila di numeri. La
rappresentazione di un nodo, per usare la parola dell'introduzione, è invece il
vettore che descrive quel nodo in un certo momento: all'inizio sono le
caselline accanto al nodo, e dopo che il nodo avrà ascoltato i suoi vicini sarà
un vettore diverso. «Vettore» dice che cosa è l'oggetto, «rappresentazione»
quale ruolo ha.

In definitiva un grafo unisce due informazioni: la struttura (chi è collegato
a chi) e i contenuti (che cosa sono i nodi).

`````

`````{tab} Superiore

Formalmente, un grafo è una coppia $G = (V, E)$, dove $V$ è l'insieme dei nodi,
di cardinalità $N = |V|$, ed $E \subseteq V \times V$ è l'insieme degli archi
(in un grafo non diretto ogni arco vi compare nei due versi). La struttura del
grafo si codifica nella matrice di adiacenza $\mathbf{A} \in \{0,1\}^{N \times
N}$, i cui elementi valgono

$$
A_{ij} =
\begin{cases}
1 & \text{se esiste l'arco } (i, j),\\
0 & \text{altrimenti.}
\end{cases}
$$

Se il grafo è non diretto, $A_{ij} = A_{ji}$, cioè $\mathbf{A}$ è simmetrica
($\mathbf{A} = \mathbf{A}^\top$); se è diretto, in generale non lo è. In un
grafo pesato il peso $w_{ij} \in \mathbb{R}$ dell'arco prende il posto del
valore 0/1, e $\mathbf{A}$ diventa una matrice reale. Se i pesi sono distanze,
di solito li si converte prima in somiglianze, perché in $\mathbf{A}$ un valore
grande indica un legame forte. Le feature dei nodi si dispongono per righe
nella matrice delle feature $\mathbf{X} \in \mathbb{R}^{N \times F}$, la cui
riga $i$-esima è il vettore $\mathbf{x}_i \in \mathbb{R}^F$ delle $F$
caratteristiche del nodo $i$. Le eventuali feature degli archi si raccolgono in
un tensore analogo, indicizzato dalle coppie di nodi.

Il grado di un nodo è il numero dei suoi vicini, cioè la somma della sua riga:
$\deg(i) = \sum_{j} A_{ij}$. Su un grafo diretto questa somma è il grado
*uscente*, mentre il grado entrante è la somma della colonna; su un grafo
pesato è la somma dei pesi. I gradi si raccolgono nella **matrice dei gradi**
$\mathbf{D} \in \mathbb{R}^{N \times N}$, una matrice diagonale con

$$
D_{ii} = \deg(i) = \sum_{j} A_{ij}, \qquad D_{ij} = 0 \ \text{ per } i \neq j,
$$

dove $D_{ii}$ è il numero di archi che escono dal nodo $i$, o la somma dei loro
pesi se il grafo è pesato. Per descrivere un grafo con feature bastano
$\mathbf{A}$ e $\mathbf{X}$, più le feature degli archi se ci sono. La matrice
$\mathbf{D}$, invece, se ne ricava, e ha un nome a parte perché compare in
quasi tutte le normalizzazioni che incontreremo.

`````

## Perché i grafi mettono in crisi le reti classiche

Il primo tentativo che viene in mente è srotolare la matrice $\mathbf{A}$, una
riga dopo l'altra, in un vettore di $N^2$ numeri, e dare questo vettore in
ingresso a una rete densa come quelle dei primi capitoli. Una rete di questo
tipo richiede infatti in ingresso una fila di numeri di lunghezza sempre
uguale, e con un'immagine si procede allo stesso modo: la griglia di numeri,
uno per pixel, viene srotolata in una fila.

Un modello così si può addestrare, ma ha tre difetti. Il primo è che dipende
dall'ordine in cui sono numerati i nodi. Il secondo è che la dimensione
dell'ingresso è fissata ($N^2$, quindi il modello accetta grafi di un solo
$N$). Il terzo è che il modello non ha niente di simile alla finestra della
convoluzione, che esamina i vicini di un punto con gli stessi pesi in tutta
l'immagine; e quella finestra non si può prendere in prestito così com'è,
perché in un grafo il numero dei vicini cambia da un nodo all'altro. [Il primo
difetto è il più grave, e nasce da una libertà che griglie e sequenze non
hanno: in un grafo i nodi non hanno un ordine]{.pt-matita}.

In un'immagine, che è una griglia, il pixel in alto a sinistra sta *sempre* in
alto a sinistra, e la convoluzione sfrutta questa regolarità. In una frase, che
è una sequenza, la prima parola viene sempre prima della seconda, e i modelli
per il testo si basano su quell'ordine. In un grafo non c'è niente di simile:
se si rinumerano i nodi, chiamando «1» il nodo che prima si chiamava «3» e
viceversa, il grafo resta lo *stesso*, ma la matrice $\mathbf{A}$ cambia
aspetto.

`````{tab} Elementare

Torniamo alla cena dell'introduzione, questa volta con una tabella. Le
amicizie degli invitati sono scritte in una tabella con una riga per invitato,
e con una crocetta dove due persone si conoscono. Se rifai l'elenco in un altro
ordine, ad esempio per età invece che per cognome, la tabella cambia
completamente, mentre la cena resta la stessa. Una rete che legge la tabella
casella per casella vedrebbe due cene diverse dove ce n'è una sola.

Per questo la rete non deve accorgersi dell'ordine. Se la domanda riguarda
tutta la cena («la serata è divertente?»), la risposta deve essere identica
per le due tabelle. Se invece c'è una risposta per ogni invitato, ciascuna deve
restare associata alla stessa persona: se prima la risposta «resta in disparte»
riguardava l'invitato sulla riga 3, ora deve riguardare ancora lui, su
qualunque riga sia finito.

Le altre due difficoltà, che hai già incontrato, hanno un'origine comune: le
reti viste finora richiedono in ingresso, o nella loro finestra, sempre la
stessa quantità di numeri. A tavola c'è chi ha due amici e chi ne ha venti,
quindi non esiste una finestra di misura fissa da far scorrere sui vicini.
Inoltre le tavolate possono essere da sei o da sessanta persone, mentre le foto
si possono ritagliare tutte nella stessa misura.

`````

`````{tab} Superiore

Sia $\mathbf{P}$ una **matrice di permutazione** $N \times N$ (un solo $1$
per riga e per colonna). Rinumerare i nodi equivale a
trasformare $\mathbf{A} \mapsto \mathbf{P} \mathbf{A} \mathbf{P}^\top$ e
$\mathbf{X} \mapsto \mathbf{P} \mathbf{X}$. Poiché le due coppie di matrici
descrivono lo stesso grafo, un modello sensato deve soddisfare una di due
proprietà, a seconda del compito. Se il compito richiede una risposta per
l'intero grafo, il modello deve avere l’invarianza a permutazione:

$$
f(\mathbf{P} \mathbf{A} \mathbf{P}^\top,\, \mathbf{P} \mathbf{X}) = f(\mathbf{A}, \mathbf{X}),
$$

la predizione non cambia, comunque si rinumerino i nodi. Se invece il
compito richiede una risposta per ogni nodo (un vettore per ciascuno), il
modello deve avere l’equivarianza a permutazione:

$$
f(\mathbf{P} \mathbf{A} \mathbf{P}^\top,\, \mathbf{P} \mathbf{X}) = \mathbf{P}\, f(\mathbf{A}, \mathbf{X}),
$$

le uscite si permutano *insieme* agli ingressi. Progettare architetture
che incorporano questa simmetria come *bias induttivo*, invece di sperare che
la rete la impari a forza di esempi, è il cuore del programma del *geometric
deep learning* {cite}`bronstein2021geometric`. Questo programma descrive in un
quadro unico le CNN, i cui strati convolutivi sono equivarianti alla
traslazione (l'invarianza arriva solo dal pooling globale finale), e le GNN,
equivarianti o invarianti alla permutazione dei nodi del grafo.

Alla simmetria si aggiungono due irregolarità. La prima è il grado variabile:
ogni nodo ha un numero diverso di vicini, quindi non esiste un kernel di
dimensione fissa. La seconda è la dimensione variabile del grafo: $N$ cambia
da un grafo all'altro, mentre una rete densa richiede un ingresso di
dimensione fissata. Il *message passing*, descritto nella {doc}`sezione
omonima </GraphNeuralNetwork/message-passing>`, soddisferà questi vincoli con
un'operazione locale, condivisa e simmetrica.

`````

## Tre modi di fare una domanda a un grafo

Le domande che si pongono più spesso a un grafo sono dei tre tipi già
incontrati nell'introduzione: si prevede qualcosa di un singolo nodo, di una
coppia di nodi oppure dell'intero grafo. La {numref}`fig-grafo-tre-compiti`
mostra i tre casi sullo stesso grafo.

```{figure} ../figures/grafo-tre-compiti.svg
:name: fig-grafo-tre-compiti
:alt: "Lo stesso grafo di cinque nodi in tre pannelli: nel primo un nodo è colorato (classificazione di nodo); nel secondo un arco tratteggiato con un punto interrogativo tra due nodi non collegati (link prediction); nel terzo l'intero grafo dentro un riquadro con un'unica etichetta (proprietà del grafo)."
:width: 100%

I tre livelli di compito. Nodo: prevedere un'etichetta per ciascun nodo. Arco:
prevedere se due nodi sono, o saranno, collegati (la *link prediction*).
Grafo: prevedere una proprietà dell'intero grafo, ad esempio se una molecola è
tossica.
```

- **Livello-nodo.** A ogni nodo si assegna un'etichetta o un valore: ad
  esempio l'argomento di ciascun articolo in una rete di citazioni, oppure, in
  una rete di proteine, la funzione di quelle che nessuno ha ancora studiato.
- **Livello-arco.** Si prevede se fra due nodi esiste, o esisterà, un arco: è
  la *link prediction*. Su questo compito si basano il «forse conosci…» di un
  social e il «chi ha comprato questo…» di un negozio online. Ha esattamente
  questa forma anche il problema affrontato nel {doc}`capitolo sui sistemi di
  raccomandazione </SistemiRaccomandazione/overview>`: utenti e prodotti
  formano un grafo, con gli utenti da una parte e i prodotti dall'altra, e
  consigliare un film vuol dire prevedere un arco che ancora non c'è.
- **Livello-grafo.** Si prevede una proprietà dell’*intero* grafo, riassunta
  in un solo verdetto. L'esempio più tipico viene dalla chimica: una molecola
  è un grafo di atomi e legami, e si vuole prevedere se è solubile, tossica o
  efficace come farmaco.

Per tutti e tre i livelli si pone poi una seconda domanda: quali nodi sono
disponibili mentre il modello impara? La risposta distingue due impostazioni,
e la differenza fra le due separa, più di ogni altra, i metodi più vecchi da
quelli moderni.

`````{tab} Elementare

In una biblioteca di articoli scientifici ogni articolo ne cita altri, e il
tuo compito è indovinare l'argomento di ciascuno. Il lavoro si può impostare
in due modi. Nel primo hai già davanti *tutti* gli articoli con le loro
citazioni: di alcuni conosci l'argomento, di altri no, e devi soltanto riempire
i buchi. Questo modo di lavorare si dice **transduttivo**: il grafo è uno solo,
fissato, e nessun articolo nuovo arriverà mai.

Nel secondo, invece, vuoi imparare una regola che funzioni anche su articoli
che *non hai ancora visto*, o addirittura su un'altra biblioteca.
Questo modo si dice **induttivo**: si impara qualcosa di generale, che si
applica anche a nodi e grafi mai incontrati durante l'addestramento. [È la
differenza fra imparare a memoria la mappa di una città e imparare a leggere le
mappe]{.pt-matita}: la seconda abilità funziona anche in una città nuova.

`````

`````{tab} Superiore

Nell'impostazione **transduttiva** (*transductive*) l'addestramento e la
predizione avvengono sullo stesso grafo fisso $G$. Tutti i nodi, con etichetta
e senza, sono noti fin dall'inizio, e l'obiettivo è propagare le etichette dai
nodi che le hanno a quelli che non le hanno. È il caso tipico della
classificazione di nodo *semi-supervisionata*, ma i due aggettivi rispondono a
domande diverse: semi-supervisionato indica quante etichette si hanno,
transduttivo quali nodi si vedono durante l'addestramento, e tutte le
combinazioni sono possibili.

Nell'impostazione **induttiva** (*inductive*) si impara invece una funzione $f$
che generalizza a nodi o a interi grafi *mai visti* durante l'addestramento.
Questa impostazione è indispensabile quando il grafo evolve nel tempo, come un
social a cui si iscrivono nuovi utenti, o quando ogni esempio è un grafo
distinto, come in un dataset di molecole. I metodi di rappresentazione basati
sui cammini casuali, che vedremo tra poco, sono intrinsecamente transduttivi e
ignorano le feature dei nodi; le reti neurali su grafo moderne, che di norma
sono induttive, superano entrambi i limiti {cite}`hamilton2020graph`.

`````

## Un primo assaggio senza reti neurali: camminare a caso sul grafo

Prima che le reti neurali su grafo diventassero centrali si è affermata un'idea
più semplice, che per qualche anno è rimasta il modo migliore conosciuto per
descrivere i nodi di un grafo.

L'obiettivo è dare a ogni nodo una fila di decine o centinaia di numeri,
costruita in modo che due nodi vicini nel grafo ricevano due file che si
somigliano, numero per numero. Un vettore costruito con questo scopo, cioè in
modo che oggetti simili abbiano vettori vicini, si chiama **embedding**, il
nome che il capitolo sul linguaggio ha già usato per le parole. Un embedding
resta una fila di numeri: il nome dice soltanto a che scopo è stata costruita.

Nel caso delle parole, a ogni parola corrisponde un punto, e parole di
significato simile finiscono vicine. «Vicine» va preso alla lettera, come su
una mappa, con la differenza che le coordinate non sono due ma decine o
centinaia.

Il modo di ottenere lo stesso risultato su un grafo è sorprendente: si riusa,
quasi senza modifiche, la stessa procedura con cui si imparano gli embedding
delle parole.

`````{tab} Elementare

Una parola si riconosce dalla compagnia che frequenta, cioè dalle parole che
le compaiono accanto nelle frasi: è l'idea con cui si imparano gli embedding
delle parole. Un grafo non ha frasi, ma le frasi si possono costruire. Parti da
un nodo e fai una passeggiata a caso, saltando ogni volta a un vicino scelto a
sorte, e annota in ordine i nodi che tocchi. Ottieni una sequenza («nodo 3,
nodo 1, nodo 2, nodo 3, nodo 4…») che puoi trattare come una frase, in cui ogni
nodo è una «parola».

Ripeti la passeggiata migliaia di volte, partendo da tutti i nodi, e ti ritrovi
con un enorme «testo» fatto di passeggiate. Queste finte frasi diventano
l'ingresso dello stesso algoritmo che impara gli embedding delle parole. Ogni
nodo parte con una fila di numeri a caso. L'algoritmo scorre le passeggiate e,
ogni volta che due nodi compaiono a pochi passi l'uno dall'altro, avvicina un
poco le loro file; intanto allontana un poco le file di qualche coppia di nodi
pescata a sorte. Alla fine [i nodi che capitano spesso vicini nelle
passeggiate, cioè quelli ben connessi fra loro, hanno file simili]{.pt-matita}.
È l'idea di **DeepWalk**.

Una variante di poco successiva, **node2vec**, aggiunge due iperparametri (due
valori da regolare prima di cominciare) che decidono *che tipo* di passeggiata
fare: più «esploratrice», che si allontana, oppure più «pigra», che resta nei
dintorni del punto di partenza. Regolandoli, secondo gli autori, si sceglie se
cogliere comunità ampie o ruoli locali.

`````

`````{tab} Superiore

DeepWalk {cite}`perozzi2014deepwalk` genera, a partire da ogni nodo, un certo
numero di **cammini casuali** (*random walk*) di lunghezza fissa: da un nodo
$v$ si passa a un vicino scelto in modo uniforme, e si ripete. DeepWalk tratta
ogni cammino $(v_1, v_2, \dots, v_\ell)$ come una «frase» e lo passa a
skip-gram, che massimizza la probabilità dei nodi del contesto, entro una
finestra, dato il nodo centrale,

$$
\max_{\theta} \ \sum_{i} \sum_{-c \le k \le c,\, k \neq 0}
\log P_\theta\big(v_{i+k} \mid v_i\big),
$$

dove $c$ è la semiampiezza della finestra e $P_\theta$ è una softmax su tutti i
nodi,

$$
P_\theta(v_j \mid v_i) = \frac{\exp\big(\mathbf{u}_j^\top \mathbf{z}_i\big)}
{\sum_{w \in V} \exp\big(\mathbf{u}_w^\top \mathbf{z}_i\big)},
$$

con due vettori per nodo: $\mathbf{z}_i$ quando il nodo sta al centro della
finestra e $\mathbf{u}_i$ quando fa da contesto; $\theta$ raccoglie le due
tabelle. Il denominatore costa $O(|V|)$ per ogni coppia, per cui in pratica lo
si evita con la softmax gerarchica, la scelta di DeepWalk, oppure con il
*negative sampling*, che non normalizza ma spinge verso l'alto
$\mathbf{u}_j^\top \mathbf{z}_i$ per le coppie osservate e verso il basso per
altre coppie estratte a caso, $b$ per ciascuna di quelle osservate. Con il
negative sampling, e nel limite di cammini infinitamente lunghi, DeepWalk
fattorizza implicitamente una matrice che si scrive in forma chiusa
{cite}`qiu2018network`,

$$
\mathbf{Z}\,\mathbf{U}^\top \approx \log\!\Big( \frac{\mathrm{vol}(G)}{b\,c}
\sum_{r=1}^{c} \big(\mathbf{D}^{-1}\mathbf{A}\big)^{r}\, \mathbf{D}^{-1} \Big),
$$

dove il logaritmo è preso elemento per elemento, $\mathbf{Z}$ e $\mathbf{U}$
sono le due tabelle (una riga per nodo) e $\mathrm{vol}(G) = \sum_{ij} A_{ij}$.
Nella matrice compaiono le potenze della matrice di transizione
$\mathbf{D}^{-1}\mathbf{A}$ fino alla semiampiezza della finestra: DeepWalk con
il negative sampling, in altri termini, è una fattorizzazione di matrici sotto
un altro nome.

node2vec {cite}`grover2016node2vec` rende il cammino *distorto* (*biased*): due
iperparametri $p$ e $q$ controllano la probabilità, a ogni passo, di tornare
indietro, di restare nei paraggi o di allontanarsi. Regolando $p$ e $q$ si
passa con continuità da un'esplorazione «in ampiezza», di tipo BFS, a una «in
profondità», di tipo DFS. Secondo gli autori la prima tende a cogliere
l’*equivalenza strutturale* (nodi con ruoli simili, ad esempio due «hub»); la
seconda esplora regioni più ampie e coglie l’*omofilia* (nodi della stessa
comunità). In entrambi i casi l'embedding di un nodo si apprende come riga di
una tabella, allo stesso modo delle parole.

`````

Questi metodi funzionano, e restano un buon termine di paragone per i metodi
più recenti. Hanno però tre limiti, che le reti neurali su grafo superano.

- Sono transduttivi. Si impara una tabella con una riga per nodo, e ogni riga
  contiene il vettore di quel nodo e non vale per nessun altro. Un nodo nuovo
  non ha una riga, e bisogna riaddestrare, perché non c'è modo di generalizzare
  a un grafo mai visto.
- Ignorano le caratteristiche dei nodi. Guardano soltanto chi è collegato a chi
  e trascurano del tutto la tabella $\mathbf{X}$: due nodi con le stesse
  connessioni ma contenuti molto diversi producono cammini con le stesse
  probabilità, e il metodo non ha modo di distinguerli.
- Non condividono niente fra un nodo e l'altro. Ogni nodo ha il suo vettore,
  imparato a parte, e non esiste una *procedura* riusabile che, dati i
  collegamenti e le caratteristiche, calcoli la rappresentazione di un nodo
  qualunque. Nelle reti per immagini, invece, lo stesso filtro si impara una
  volta e si riusa su tutta l'immagine, ed è questa condivisione a renderle
  potenti.

## Verso le reti neurali su grafo

Le informazioni disponibili sono due: da una parte la struttura del grafo,
cioè chi è collegato a chi, raccolta nella tabella $\mathbf{A}$; dall'altra le
caratteristiche dei nodi, cioè che cosa c'è scritto su ciascuno, raccolte
nella tabella $\mathbf{X}$. I cammini casuali usano soltanto la prima. Le reti
ordinarie saprebbero usare la seconda, ma non sanno trattare l'assenza di
ordine e il numero variabile di vicini.

Serve dunque un modello che soddisfi quattro richieste. Deve usare insieme
collegamenti e caratteristiche; deve essere induttivo, cioè imparare una
procedura riusabile invece di una tabella di risultati; deve applicare la
stessa procedura a ogni nodo, come la convoluzione applica lo stesso filtro a
tutti i pixel; e non deve accorgersi dell'ordine in cui gli elenchiamo i nodi.

[L'idea che concilia tutte queste richieste è far aggiornare a ogni nodo la
fila di numeri che lo descrive, ascoltando i vicini, e ripetere l'operazione a
strati, con la stessa procedura ovunque]{.pt-matita}. A ogni strato, ciascun
nodo raccoglie i messaggi dei nodi che gli stanno intorno e li combina con ciò
che già sa. Questo meccanismo è il message passing, su cui si basano quasi
tutte le *Graph Neural Network*, e ha una {doc}`sezione tutta per sé
</GraphNeuralNetwork/message-passing>`. Prima, però, scriviamo per esteso, su
un grafo piccolo e concreto, le tabelle viste finora.

## Un esempio numerico: dalla figura alla matrice

Riprendiamo il grafo di cinque nodi della {numref}`fig-grafo-anatomia` e
scriviamone i numeri. Dal disegno si passa alle tabelle per una ragione
pratica: un grafo di cinque nodi si può guardare, mentre un social network con
un miliardo di persone non si può disegnare. Oltre una certa dimensione resta
soltanto l'elenco dei collegamenti, e per questo il grafo va scritto. Il modo
standard è una tabella quadrata con una riga e una colonna per nodo, in cui
ogni casella indica se i due nodi corrispondenti sono collegati. Le tabelle che
seguono riportano in numeri ciò che si legge nella figura, e per costruirle
basta contare i vicini e riportare i risultati.

Gli archi del grafo sono 1–2, 1–3, 2–3, 3–4 e 4–5. Il grafo è non diretto e
non pesato, quindi la matrice di adiacenza $\mathbf{A}$ contiene soltanto 0 e
1 ed è simmetrica: la casella all'incrocio fra la riga 2 e la colonna 3 è
uguale a quella fra la riga 3 e la colonna 2, perché un arco senza verso vale
nei due sensi. Riga per riga, mettiamo un 1 dove due nodi sono collegati:

$$
\mathbf{A} =
\begin{pmatrix}
0 & 1 & 1 & 0 & 0\\
1 & 0 & 1 & 0 & 0\\
1 & 1 & 0 & 1 & 0\\
0 & 0 & 1 & 0 & 1\\
0 & 0 & 0 & 1 & 0
\end{pmatrix}.
$$

Il grado di ogni nodo è il numero di linee che ne escono, e si ottiene sommando
la sua riga. Il nodo 1 ha 2 vicini (il 2 e il 3), il nodo 2 ne ha 2, il nodo 3
ne ha 3 (è l'unico «snodo», evidenziato in figura), il nodo 4 ne ha 2 e il nodo
5 ne ha 1 (solo il 4). I gradi sono quindi $(2, 2, 3, 2, 1)$, e la loro somma è
$2+2+3+2+1 = 10$, esattamente il doppio dei 5 archi. Deve essere così, perché
ogni arco conta per i due nodi che collega.

La matrice dei gradi $\mathbf{D}$ è diagonale, cioè ha numeri diversi da zero
soltanto sulla diagonale che scende dall'angolo in alto a sinistra, e su quella
diagonale riporta i gradi:

$$
\mathbf{D} =
\begin{pmatrix}
2 & 0 & 0 & 0 & 0\\
0 & 2 & 0 & 0 & 0\\
0 & 0 & 3 & 0 & 0\\
0 & 0 & 0 & 2 & 0\\
0 & 0 & 0 & 0 & 1
\end{pmatrix}.
$$

Il message passing userà di continuo un'ultima operazione: aggiungere a ogni
nodo un arco che lo collega a sé stesso, cioè dichiarare ogni nodo vicino di sé
stesso. Un arco di questo tipo si chiama **cappio** (*self-loop*), e serve a
far sì che un nodo, quando «ascolta» i vicini, non dimentichi sé stesso.

Nella tabella, aggiungere i cappi significa mettere degli 1 sulla diagonale,
cioè sommare la tabella che ha 1 lungo la diagonale e 0 in tutte le altre
caselle. Questa tabella si chiama **matrice identità** e si indica con
$\mathbf{I}$:

$$
\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I} =
\begin{pmatrix}
1 & 1 & 1 & 0 & 0\\
1 & 1 & 1 & 0 & 0\\
1 & 1 & 1 & 1 & 0\\
0 & 0 & 1 & 1 & 1\\
0 & 0 & 0 & 1 & 1
\end{pmatrix},
$$

dove $\tilde{\mathbf{A}}$ (la $\mathbf{A}$ con la tilde sopra) è la matrice
di adiacenza «con i cappi». Ogni nodo guadagna così un vicino in più,
sé stesso, e tutti i gradi aumentano di uno: da $(2,2,3,2,1)$ diventano
$(3,3,4,3,2)$.

Resta da mostrare sui numeri la proprietà più importante: in un grafo i nodi
non hanno un ordine. Torniamo ad $\mathbf{A}$ e scambiamo i nomi di due nodi:
chiamiamo «1» il nodo che finora chiamavamo «3», e viceversa. Il grafo è lo
stesso e gli archi sono gli stessi cinque, ma la tabella diventa

$$
\mathbf{A}' =
\begin{pmatrix}
0 & 1 & 1 & 1 & 0\\
1 & 0 & 1 & 0 & 0\\
1 & 1 & 0 & 0 & 0\\
1 & 0 & 0 & 0 & 1\\
0 & 0 & 0 & 1 & 0
\end{pmatrix},
$$

che ha una disposizione dei numeri diversa dalla prima. I gradi sono
$(3,2,2,2,1)$: sono gli stessi cinque numeri di prima in un altro ordine,
perché sono cambiati i nomi dei nodi e non i nodi. [Il
problema sta tutto qui: due tabelle con numeri diversi descrivono un unico
grafo]{.pt-matita}. Una rete che legga la tabella riga per riga vede due
oggetti diversi, e nessuno le ha detto che sono lo stesso.

`````{tab} Elementare

La tabella quadrata è il grafo scritto. Nella casella in cui la riga del nodo
2 incrocia la colonna del nodo 3 c'è un $1$ se i due nodi sono collegati, e
uno $0$ se non lo sono. Il grado di un nodo, cioè il numero dei suoi vicini,
non richiede calcoli: si legge contando gli $1$ nella sua riga.

Aggiungere «i cappi» vuol dire mettere un $1$ anche nella casella in cui una
riga incrocia la propria colonna, cioè dichiarare ogni nodo vicino di sé
stesso. Ogni nodo riceve così un vicino in più, ed è per questo che tutti i
gradi aumentano di uno.

I gradi serviranno subito, quando ogni nodo ascolterà i suoi vicini. Il modo
più semplice di mettere insieme le loro voci è sommarle, ma così il nodo 3, che
contando sé stesso ascolta quattro voci, raccoglierebbe il doppio del nodo 5,
che ne ascolta due, per il solo fatto di avere più conoscenze. Succede lo
stesso in una stanza affollata: chi ha intorno venti persone che parlano sente
un frastuono, chi ne ha due sente appena due voci. Il rimedio è abbassare ogni
voce in base ai gradi dei due nodi che l'arco collega, quello di chi parla e
quello di chi ascolta; di quanto, esattamente, lo dice con i numeri la sezione
sul message passing.

Una proprietà, infine, conta più di tutte: se si cambiano i nomi ai nodi, la
tabella cambia, ma il grafo resta lo stesso.

`````

`````{tab} Superiore

Queste tre matrici sono gli elementi con cui si costruisce la convoluzione su
grafo. Nella sua forma più nota il *message passing* non usa direttamente
$\tilde{\mathbf{A}}$, ma la sua versione con normalizzazione simmetrica

$$
\hat{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2}\, \tilde{\mathbf{A}}\, \tilde{\mathbf{D}}^{-1/2},
$$

dove $\tilde{\mathbf{D}}$ è la matrice dei gradi di $\tilde{\mathbf{A}}$
(quella con i cappi, qui $\mathrm{diag}(3,3,4,3,2)$). La normalizzazione serve
a evitare che i nodi con molti vicini dominino la somma dei messaggi, perché
riscala ogni contributo secondo i gradi delle due estremità dell'arco. I
dettagli (perché proprio $-1/2$ da entrambi i lati, e quale ruolo abbia il
laplaciano del grafo) sono il cuore della sezione sul message passing. Per ora
basta sapere da dove si parte: da $\mathbf{A}$, da $\mathbf{D}$ e
dall'aggiunta di $\mathbf{I}$.

`````

In `numpy` bastano poche righe per costruire le tre tabelle, e i numeri
stampati sono esattamente quelli calcolati a mano.

```python
import numpy as np

A = np.array([          # matrice di adiacenza (righe/colonne = nodi 1..5)
    [0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [0, 0, 0, 1, 0],
])

gradi = A.sum(axis=1)          # somma di ogni riga -> [2 2 3 2 1]
D = np.diag(gradi)             # matrice dei gradi (diagonale)
A_tilde = A + np.eye(5, dtype=int)   # aggiunge i self-loop: A + I

print(gradi)                   # [2 2 3 2 1]
print(A_tilde.sum(axis=1))     # gradi con i cappi: [3 3 4 3 2]
```

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un grafo è fatto di nodi (i puntini) e di archi (le linee), che possono
  avere un verso e un peso. Ogni nodo porta con sé una fila di numeri, le sue
  caratteristiche, e una fila di numeri si chiama vettore.
- Il grado di un nodo è il numero dei suoi vicini. Il grafo si scrive in una
  tabella quadrata, con una riga e una colonna per nodo e un $1$ dove due nodi
  sono collegati: la tabella serve perché un grafo grande non si può
  disegnare.
- I grafi mettono in crisi le reti classiche per tre motivi: l'ordine in cui
  si elencano i nodi non conta (la cena non cambia se riordini l'elenco degli
  invitati), ogni nodo ha un numero diverso di vicini e ogni grafo ha un
  numero diverso di nodi. Le griglie di pixel e le frasi, invece, hanno un
  ordine, e ogni elemento ha vicini fissi (il pixel sopra, la parola prima).
  Anche le frasi hanno lunghezze diverse, ma hanno un ordine lungo cui
  scorrerle.
- Le domande sono di tre tipi: su un nodo (questo account è un bot?), su un
  arco che ancora non c'è (queste due persone diventeranno amiche?) e
  sull’intero grafo (questa molecola è tossica?). Le situazioni sono due: o il
  grafo è uno solo e fisso, e si tratta di riempire i buchi, oppure si vuole
  imparare qualcosa che funzioni anche su nodi e grafi mai visti, come chi
  impara a leggere le mappe invece di imparare a memoria una città.
- I cammini casuali (DeepWalk, node2vec) costruiscono finte frasi passeggiando
  sul grafo e imparano una fila di numeri per ogni nodo: non sanno trattare un
  nodo nuovo, e ignorano le caratteristiche dei nodi. Le GNN imparano invece
  una procedura, la stessa per tutti i nodi, che usa insieme collegamenti e
  caratteristiche: è il message passing.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un grafo $G=(V,E)$ è fatto di nodi e archi, diretti o no, pesati o no. La
  struttura è codificata nella matrice di adiacenza $\mathbf{A}$, le
  caratteristiche dei nodi nella matrice delle feature
  $\mathbf{X} \in \mathbb{R}^{N \times F}$; il grado di un nodo è la somma
  della sua riga, e i gradi si raccolgono nella matrice diagonale dei gradi
  $\mathbf{D}$.
- I grafi mettono in difficoltà le reti classiche perché i nodi non hanno un
  ordine, e per questo serve l'invarianza o l'equivarianza a permutazione
  ($f(\mathbf{P}\mathbf{A}\mathbf{P}^\top, \mathbf{P}\mathbf{X})$ vale
  $f(\mathbf{A},\mathbf{X})$ oppure $\mathbf{P} f(\mathbf{A},\mathbf{X})$), e
  perché il grado e la dimensione del grafo sono variabili: non vanno bene né
  la griglia della CNN né la sequenza della RNN.
- I livelli di compito sono tre: nodo (classificare gli utenti), arco (*link
  prediction*: suggerire un'amicizia o un prodotto) e grafo (una proprietà
  della molecola). Le impostazioni sono due: transduttiva (grafo fisso) e
  induttiva (generalizzazione a nodi o grafi nuovi).
- I cammini casuali (DeepWalk, node2vec) trattano le passeggiate sul grafo
  come «frasi» e riusano *skip-gram*. Producono buoni embedding, ma sono
  transduttivi, ignorano le feature e non condividono parametri fra i nodi.
- Le GNN superano questi limiti: combinano struttura e feature in modo
  induttivo e con pesi condivisi, e aggiornano ogni nodo attraverso i suoi
  vicini. Il meccanismo con cui lo fanno è il message passing.
```

`````
