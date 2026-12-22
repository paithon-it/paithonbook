---
titolo_ricerca: "Graph neural network: reti neurali su grafo"
descrizione: "Come ragionare sui dati che non sono né una griglia né una
  sequenza: l'idea delle reti neurali su grafo, dal dato all'architettura, e i
  fili del capitolo."
---
# Reti neurali su grafo

```{image} ../figures/aperture/graph-neural-network.png
:class: pt-apertura only-light
:width: 100%
:alt: Quattro nodi collegati da sette archi sopra un fiume: i sette ponti di Königsberg disegnati come grafo.
```

```{image} ../figures/aperture/graph-neural-network-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Quattro nodi collegati da sette archi sopra un fiume: i sette ponti di Königsberg disegnati come grafo.
```

Nella Königsberg del primo Settecento (oggi Kaliningrad, in Russia) gli
abitanti si divertivano con un rompicapo. Il fiume Pregel divideva la città
prussiana in quattro zone di terra, due sponde e due isole, collegate fra loro
da sette ponti, e la domanda era se esistesse una passeggiata che
attraversasse ogni ponte una e una sola volta. Nessuno ci riusciva, ma nessuno
sapeva dire se la passeggiata fosse impossibile o soltanto difficile da
trovare.

A dare la risposta fu il matematico svizzero Leonhard Euler, che come primo
passo mise da parte la mappa. Per il problema non contavano le distanze, né la
forma delle isole, né la lunghezza dei ponti: contava soltanto *quale zona
fosse collegata a quale*. Euler ridusse allora la città a quattro lettere, una
per ogni zona, e a sette collegamenti fra quelle lettere, uno per ogni ponte.
Su questo schema dimostrò che la passeggiata non poteva esistere.

Il ragionamento di Euler sta in poche righe. Chi entra in una zona passando su
un ponte deve prenderne un altro per uscirne. I ponti di ogni zona si usano
dunque a coppie, uno per entrare e uno per uscire, e il loro numero deve essere
pari. Fanno eccezione soltanto la zona da cui si parte e quella in cui si
arriva, e di conseguenza le zone con un numero dispari di ponti possono essere
al massimo due; a Königsberg erano quattro su quattro.

Nell'articolo di Euler non compaiono i punti e le linee che oggi chiamiamo
**nodi** e **archi**. Manca anche la parola *grafo*, che il matematico inglese
James Joseph Sylvester introdusse soltanto nel 1878, ricavandola dai diagrammi
con cui i chimici disegnavano le molecole. L'astrazione, però, è di Euler. Il
suo articolo, *Solutio Problematis ad Geometriam Situs Pertinentis*, letto
all'Accademia di San Pietroburgo nel 1735 e stampato sei anni dopo, è
considerato l'atto di nascita della **teoria dei grafi**, la matematica degli
oggetti collegati fra loro.

Quasi tre secoli dopo, la stessa astrazione trova applicazioni che Euler non
avrebbe potuto immaginare. Nel 2020 il gruppo del MIT di James Collins e
Regina Barzilay, con Jonathan Stokes come primo autore, pubblica sulla
rivista *Cell* la scoperta di un nuovo antibiotico. Gli autori hanno addestrato
una rete neurale a leggere le molecole come grafi, con gli atomi nei nodi e i
legami chimici negli archi, e a prevedere quali molecole fermassero la crescita
dei batteri. Poi le hanno fatto esaminare un archivio di migliaia di sostanze
già preparate, e la rete ne ha segnalata una che nessuno associava agli
antibiotici. Nei topi la sostanza ha curato anche un'infezione da
*Acinetobacter baumannii* resistente a tutti gli antibiotici provati
{cite}`stokes2020deep`. Il gruppo l'ha chiamata halicin, in omaggio a HAL 9000,
il computer di *2001: Odissea nello spazio*. Ciò che collega i sette ponti di
Königsberg a un antibiotico del XXI secolo sono le **reti neurali su grafo**
(*Graph Neural Networks*, GNN).

In questo capitolo vediamo perché i grafi richiedono un'architettura propria,
in che cosa consiste l'idea del *message passing*, lo scambio di messaggi fra
nodi vicini, e quali domande si possono porre a un grafo. Le sezioni
successive trattano il meccanismo in dettaglio, poi i knowledge graph e infine
le architetture che ne derivano.

## Né griglia né sequenza

Le reti viste finora lavorano su due forme di dato molto ordinate. Le reti
convoluzionali del {doc}`capitolo sul deep learning </DeepLearning/overview>`
presuppongono una griglia, in cui ogni pixel di un'immagine ha vicini fissi
(sopra, sotto, a destra e a sinistra), sempre nello stesso numero. Le reti
ricorrenti presuppongono una sequenza, in cui le parole di una frase arrivano
in un ordine preciso, una dopo l'altra. Per le immagini e per il testo queste
ipotesi sono comode e anche giuste, ma moltissimi dati del mondo non formano
né una griglia né una sequenza. Sono fatti di oggetti e dei legami fra quegli
oggetti, e per questo si dicono dati **relazionali**: ciò che conta non sono i
singoli elementi, ma le relazioni fra loro.

- Una molecola è un insieme di atomi uniti da legami chimici.
- Un social network è un insieme di persone legate da amicizie.
- Una mappa stradale è un insieme di incroci collegati da strade.
- Una rete di transazioni è un insieme di conti collegati dal denaro che si
  scambiano.
- Un knowledge graph, cioè un archivio di fatti, è un insieme di concetti
  collegati da relazioni, come in «Roma» (*è capitale di*) «Italia».

Al di là delle apparenze, tutti questi oggetti hanno la stessa struttura, fatta
di nodi e archi, ed è proprio ciò che Euler aveva capito studiando i ponti.

```{figure} ../figures/grafo-esempi.svg
:name: fig-grafo-esempi
:alt: Tre pannelli (una molecola, una rete sociale, una mappa stradale) condividono la stessa struttura di cinque nodi e sei archi; sotto, il grafo astratto comune con nodi e archi spogliati.
:width: 90%

Molecola, rete sociale e mappa stradale sembrano cose lontanissime, ma
condividono lo stesso scheletro di nodi e archi (in basso). La GNN lavora su
quello scheletro, qualunque cosa rappresenti.
```

Come mostra la {numref}`fig-grafo-esempi`, se si tolgono a questi oggetti i
dettagli che li distinguono resta la stessa figura astratta. Questa figura,
però, è difficile da dare in ingresso a una rete neurale ordinaria, per tre
motivi: l'ordine in cui si elencano i nodi non ha significato, il numero dei
vicini cambia da un nodo all'altro e il numero dei nodi cambia da un grafo
all'altro.

`````{tab} Elementare

Devi scrivere l'elenco degli invitati a una cena e annotare chi è amico di
chi. In che ordine scrivi i nomi? Un ordine giusto non esiste: che Anna venga
prima o dopo Bruno è indifferente, perché conta soltanto *chi conosce chi*. Una
rete neurale che tenesse conto dell'ordine in cui le passi i nomi imparerebbe
quindi una regola priva di senso. Una griglia di pixel e una frase, invece,
hanno un ordine preciso: il pixel in alto a sinistra resta sempre in alto a
sinistra, e la prima parola di una frase resta sempre la prima.

Ora riscrivi lo stesso elenco in ordine alfabetico e fai due domande. La prima,
«alla cena ci si diverte?», riguarda la serata intera e ha una sola risposta,
che deve essere la stessa di prima: la serata, infatti, non cambia se scrivi i
nomi in un altro ordine. La seconda, «chi rischia di restare in disparte?»,
riguarda invece ciascun invitato e ha una risposta per ognuno. Anche qui le
persone indicate devono essere le stesse di prima, e ogni risposta deve
rimanere associata alla sua persona, anche se ora il suo nome sta su un'altra
riga.

Restano altre due difficoltà. La prima è che a una cena ognuno ha un numero
diverso di amici (c'è chi ne ha due e chi dieci), mentre in un'immagine ogni
pixel ha lo stesso numero di vicini, salvo quelli sul bordo. La seconda è che
ogni cena ha un numero diverso di invitati, mentre le foto si possono
ritagliare tutte nella stessa misura: lo stesso procedimento deve quindi
funzionare sia per una tavolata da sei persone sia per una da sessanta. Un
ordine che non conta, un numero di vicini che cambia da persona a persona, un
numero di invitati che cambia da cena a cena: [ecco perché un grafo non è né
una griglia né una sequenza, e serve un'idea nuova]{.pt-matita}.

`````

`````{tab} Superiore

**Definizione (grafo).** Un grafo è una coppia $G = (V, E)$, dove $V$ è
l'insieme dei nodi ed $E \subseteq V \times V$ è l'insieme degli archi. Lo si
rappresenta spesso con la **matrice di adiacenza** $\mathbf{A} \in \{0,1\}^{N
\times N}$, con $N = |V|$, in cui $A_{ij} = 1$ se esiste l'arco $(i,j)$. Si
noti che questa rappresentazione dipende dall’ordine con cui numeriamo i nodi:
rietichettare i nodi con una permutazione $\mathbf{P}$ trasforma $\mathbf{A}$
in $\mathbf{P} \mathbf{A} \mathbf{P}^\top$, mentre il grafo resta lo stesso.
Un modello sensato deve quindi rispettare questa simmetria, in una forma che
dipende da ciò che produce. Se produce un'etichetta per l'intero grafo, deve
essere **invariante alla permutazione**, cioè l'etichetta non deve cambiare
quando rinumeriamo i nodi. Se produce un'etichetta per ogni nodo, deve essere
**equivariante**, cioè le etichette devono permutarsi insieme ai nodi. [Questa
è la simmetria che le CNN hanno per la traslazione e che le GNN devono avere
per la permutazione]{.pt-matita}.

A questa simmetria si aggiungono due irregolarità che le architetture a griglia
non sanno trattare. La prima riguarda il grado dei nodi, che è variabile
($\deg(v)$ diverso da nodo a nodo), e di conseguenza non esiste un «vicinato
di dimensione fissa» su cui far scorrere un filtro. La seconda riguarda la
dimensione $N$ del grafo, che cambia da esempio a esempio, per cui il modello
deve funzionare su grafi di qualunque dimensione con gli stessi parametri
$\theta$.

`````

## L'idea in una frase

Alle tre difficoltà le reti su grafo rispondono con un'idea sola:

> dare a ogni nodo (o a ogni arco, o all'intero grafo) una fila di numeri
> che lo descrive, e costruirla facendo circolare l'informazione lungo gli
> archi: [ogni nodo ascolta i suoi vicini e si aggiorna, e si
> ricomincia]{.pt-matita}.

Questa fila di numeri si chiama **rappresentazione** del nodo: è il modo in
cui il modello descrive il nodo in un dato momento. All'inizio la
rappresentazione contiene soltanto le informazioni sul nodo che abbiamo già
(per una persona l'età, per un atomo il tipo di elemento). A ogni passo, poi,
si arricchisce dell'informazione raccolta dai vicini.

Oltre a un modo di far circolare l'informazione fra i nodi, i grafi non
richiedono niente di nuovo. Ogni operazione di un passo è derivabile (quasi
ovunque, se il passo prende il massimo fra più valori), quindi la rete si
addestra dall'ingresso all'uscita con la retropropagazione e la discesa del
gradiente, descritte nella {doc}`sezione sulla backpropagation
</RetiNeurali/backpropagation>`, come ogni altro modello visto finora.

`````{tab} Elementare

Di una persona che non conosci ti fai un’idea guardando le compagnie che
frequenta: «dimmi con chi vai e ti dirò chi sei». Una rete su grafo fa la
stessa cosa, ripetendola a giri. All'inizio ogni nodo ha soltanto le
informazioni su sé stesso. Poi, a ogni giro, ciascun nodo guarda i suoi vicini,
raccoglie le file di numeri che ognuno di loro ha in quel momento e le riduce a
una sola, per esempio facendone la media. Di tutto ciò che ha sentito gli resta
quell'unica impressione d'insieme, e non importa chi ha parlato per primo,
perché la media non cambia se i numeri arrivano in un altro ordine. Infine il
nodo combina questa fila con quella che aveva già.

La regola con cui ogni nodo ascolta e si aggiorna è una sola: è la stessa per
l'invitato più popolare e per il più schivo, e resta la stessa a ogni cena
nuova. Dopo un giro, ogni nodo ha raccolto qualcosa dagli amici diretti; dopo
due giri, anche dagli amici degli amici. Così l'informazione si diffonde nella
rete come una voce che circola, e alla fine la fila di numeri di ogni nodo
descrive il nodo *immerso nel suo pezzo di mondo*. Questo passaparola fra
vicini si chiama **message passing** («scambio di messaggi») ed è il cuore
delle reti su grafo.

`````

`````{tab} Superiore

A ogni nodo $v$ si associa un vettore di stato $\mathbf{h}_v^{(k)}$, che parte
dalle *feature* iniziali del nodo, $\mathbf{h}_v^{(0)} = \mathbf{x}_v$, e si
raffina nel corso di $K$ iterazioni. Tutte le iterazioni hanno la stessa forma:
il nodo raccoglie ($\mathrm{AGGREGATE}$) i vettori dei vicini $\mathcal{N}(v)$
e li combina con il proprio ($\mathrm{UPDATE}$),

$$
\mathbf{h}_v^{(k)} = \mathrm{UPDATE}^{(k)}\!\Big(
  \mathbf{h}_v^{(k-1)},\;
  \mathrm{AGGREGATE}^{(k)}\big(\{\!\{\, \mathbf{h}_u^{(k-1)} : u \in \mathcal{N}(v) \,\}\!\}\big)
\Big),
$$

dove $\mathcal{N}(v)$ è l'insieme dei vicini di $v$. Le parentesi graffe doppie
indicano un **multinsieme** (*multiset*) e non un insieme: due vicini con lo
stesso vettore contano due volte. Senza questa distinzione cade il risultato di
espressività che la {doc}`sezione sulle architetture
</GraphNeuralNetwork/architetture-applicazioni>` ricava dal test di
Weisfeiler-Lehman.

L'operazione $\mathrm{AGGREGATE}$ dà lo stesso risultato qualunque sia l'ordine
in cui le arrivano i vicini, come accade per una somma, una media o un massimo,
e questa proprietà è necessaria perché i vicini non hanno un ordine canonico.
Accetta inoltre in ingresso un numero variabile di vettori e ne
restituisce sempre uno solo, ed è questo che risolve il grado variabile dei
nodi: non serve un vicinato di dimensione fissa.

Si noti che dopo $K$ passi il vettore $\mathbf{h}_v^{(K)}$ dipende soltanto
dal sottografo entro distanza $K$ da $v$. Le funzioni $\mathrm{AGGREGATE}$ e
$\mathrm{UPDATE}$ sono reti neurali con parametri $\theta$ condivisi da tutti i
nodi. Questa condivisione, insieme all'indipendenza di $\mathrm{AGGREGATE}$
dall'ordine dei vicini, garantisce l'equivarianza alla permutazione. Gli stessi
parametri valgono anche da un grafo all'altro, qualunque sia il numero dei
nodi: è questo che rende il modello indipendente dalla dimensione del grafo, e
che permette di addestrarlo su certi grafi e di usarlo su altri. La
{doc}`sezione sul message passing </GraphNeuralNetwork/message-passing>`
sviluppa questo schema e ne ricava la realizzazione più nota, la *Graph
Convolutional Network* (GCN).

`````

L'idea non è nuova, e la sua storia è in buona parte italiana. La prima forma
sono le *reti neurali ricorsive* della fine degli anni Novanta, nei lavori di
Alessandro Sperduti e Antonina Starita (1997) e di Paolo Frasconi, Marco Gori e
Sperduti (1998). Queste reti trattavano però soltanto i grafi senza cicli, in
cui gli archi hanno un verso e, seguendo le frecce, non si torna mai al punto
di partenza: un albero genealogico sì, una rete di amicizie no. Un grafo
qualunque si riesce a trattare soltanto dalla metà degli anni Duemila, con il
lavoro di due gruppi italiani che nel 2009 pubblicano i loro modelli sulla
stessa rivista, a pochi mesi l'uno dall'altro: il modello del gruppo di Franco
Scarselli e Marco Gori, a Siena {cite}`scarselli2009graph`, e la rete di
Alessio Micheli, a Pisa {cite}`micheli2009neural`. L'idea è diventata
centrale soltanto nell'ultimo decennio, quando si è capito come applicarla in
modo efficiente anche a grafi enormi {cite}`hamilton2020graph`.

Una volta che ogni nodo ha la sua rappresentazione, a che cosa serve? Le
domande che si pongono più spesso a un grafo sono di tre tipi: domande su un
singolo nodo, su un arco o sull'intero grafo. Esistono anche compiti di altro
genere, come generare un grafo nuovo (progettare una molecola invece di
valutarla) o raggruppare i nodi in comunità senza etichette; i tre tipi di
domanda, però, coprono i compiti su cui si addestra una GNN supervisionata.

`````{tab} Elementare

Il primo tipo di domanda riguarda un singolo nodo: «questo account è un
bot?», «a quale categoria appartiene questo utente?». Il secondo riguarda un
arco che ancora non c'è: «queste due persone diventeranno amiche?», «a questo
cliente piacerà questo prodotto?». È la domanda che sta dietro ai suggerimenti
di amicizia e alle raccomandazioni. Prevedere un arco di questo tipo si chiama
*link prediction*, «previsione dei collegamenti». Il terzo
tipo riguarda l’intero grafo, considerato come un tutt'uno: «questa molecola è
tossica?», «questo composto uccide i batteri?». È la stessa domanda da cui è
nata la scoperta di halicin.

Nei tre casi cambia anche l'informazione da cui si parte. Per le domande sul
singolo nodo qualcuno ha già dato la risposta, ma soltanto per pochi account:
la rete impara da quei pochi, e tutti gli altri account intorno le fanno da
contesto. Per le domande sull'arco si conoscono soltanto le amicizie che
esistono già, ma alla rete bisogna mostrare anche come appare una coppia di
sconosciuti. Queste coppie si scelgono a caso fra quelle non collegate, pur
sapendo che qualcuna domani diventerà un'amicizia. Per le domande
sull'intero grafo, infine, un nodo da solo non dice niente: le file di numeri
di tutti gli atomi si riuniscono in un unico riassunto della molecola, e la
risposta si dà su quel riassunto. E la molecola da esaminare, quasi sempre, non
è una di quelle su cui la rete ha imparato. La rete, invece, è la stessa in
tutti e tre i casi.

`````

`````{tab} Superiore

I tre livelli corrispondono ad altrettante famiglie di compiti. A livello di
nodo il compito è la classificazione o la regressione dei nodi, ad esempio
l'assegnazione di una categoria a partire dallo stato finale
$\mathbf{h}_v^{(K)}$, e di solito il regime è *semi-supervisionato*: pochi
nodi sono etichettati, e il grafo intero fa da contesto. A livello di arco il
compito è la *link prediction*, cioè la stima della probabilità che esista un
arco $(u,v)$ a partire dalla coppia $(\mathbf{h}_u^{(K)},
\mathbf{h}_v^{(K)})$. A livello di grafo tutti i vettori dei nodi si
aggregano in un unico vettore del grafo ($\mathrm{READOUT}$), su cui si esegue
la classificazione o la regressione. In questo caso il regime è di norma
*induttivo*, perché ogni esempio è un grafo a sé e in fase di test se ne
incontrano di mai visti in addestramento.

La *link prediction* presenta una complicazione in più: i dati non contengono
esempi negativi, che vanno quindi campionati fra le coppie non collegate. Il
numero di negativi per ogni positivo modifica il valore della *average
precision* e delle metriche di rango, ma non quello dell'AUC, che confronta
coppie positivo-negativo e non dipende dalle proporzioni. Il modo in cui i
negativi si scelgono (a caso, oppure fra le coppie vicine nel grafo, che sono
le più difficili) modifica invece tutte e tre le misure. Per questo il
protocollo va dichiarato insieme al valore ottenuto.

`````

## Dal dato all'architettura

- Il mondo come grafo. Come si formula un problema in forma di grafo: che cosa
  sono i nodi e gli archi, e quali informazioni porta ciascuno (le sue
  caratteristiche, in gergo le *feature*); i collegamenti con e senza verso,
  con e senza peso, di più tipi; e i tre tipi di domanda appena descritti, con
  esempi concreti.
- Message passing. Il meccanismo con cui l'informazione si propaga da ogni
  nodo ai suoi vicini, nella sua forma generale. Da questa forma si ricava
  poi, passo dopo passo, la *Graph Convolutional Network* (GCN), presentata nel
  2017 da Thomas Kipf e Max Welling: il modello che ha reso le GNN uno
  strumento di uso pratico.
- I knowledge graph, cioè i grafi di fatti. Che cosa cambia quando ogni arco
  porta come etichetta un verbo, e la coppia di nodi con il verbo in mezzo è un
  fatto sul mondo, come («Roma», *è capitale di*, «Italia»). Come si traducono
  quei fatti in numeri, perché un arco assente significa «non lo so» e non «è
  falso», e perché a una domanda si può rispondere percorrendo il grafo da un
  fatto all'altro, invece di cercare la pagina che contiene la risposta.
- Oltre la GCN: GraphSAGE, GAT e applicazioni. Due reti che ripartono dalla GCN
  e cambiano il modo di aggregare i vicini: *GraphSAGE*, che considera soltanto
  un campione dei vicini e per questo si applica anche a grafi enormi, e la
  *Graph Attention Network* (GAT), che pesa i vicini con l'attenzione
  incontrata nel {doc}`capitolo sui Transformer </Transformers/overview>`. Poi
  il passaggio dai nodi a un verdetto sull'intero grafo, con il risultato
  sorprendente che ne deriva: esistono coppie di grafi diversi che nessuna di
  queste reti riuscirà mai a distinguere. Infine una rassegna di applicazioni
  (dalla chimica alle frodi, dalle mappe ai sistemi di raccomandazione), i
  limiti di queste reti e i *Graph Transformer*. Questi ultimi percorrono la
  strada in senso inverso: sono un Transformer applicato a un grafo, e non una
  rete su grafo che assomiglia a un Transformer.

## Tre fili che tornano

Il primo dei tre fili è la convoluzione. Nella {doc}`sezione sulle reti
convoluzionali </DeepLearning/reti-convoluzionali>` abbiamo visto un filtro
scorrere su una griglia di pixel e combinare ogni pixel con i suoi vicini. Il
message passing applica la stessa idea, combinare un elemento con i suoi
vicini, ma senza il vincolo della griglia: i vicini sono i nodi collegati da un
arco, in numero variabile, e non più i pixel di una finestra fissa. In questo
senso la rete su grafo generalizza la rete convoluzionale, la CNN dei capitoli
sulle immagini, a dati che non formano una griglia.

Questo punto di vista si chiama *geometric deep learning*, cioè l'apprendimento
profondo visto dalla parte della geometria {cite}`bronstein2021geometric`, e
parte da una sola domanda: quali trasformazioni si possono applicare a un dato
senza cambiarne il significato? Ad esempio, un'immagine spostata di un pixel
contiene sempre lo stesso gatto, una frase pronunciata un minuto più tardi
resta la stessa frase e un grafo con i nodi rinumerati resta lo stesso grafo.

Le trasformazioni che non cambiano il significato del dato si chiamano le sue
**simmetrie**, e una volta elencate stabiliscono come deve essere fatta la rete
che elabora quel dato. Se la risposta riguarda il dato intero, applicare una
simmetria al dato prima di darlo alla rete non deve cambiarla. Se invece la
risposta ha una posizione, come un'etichetta per ogni pixel, per ogni parola o
per ogni nodo, deve spostarsi insieme al dato. Il modo più semplice di
garantire entrambe le proprietà è usare gli stessi pesi in tutte le posizioni
che la simmetria scambia fra loro. La rete convoluzionale applica lo stesso
filtro a ogni pixel, la rete ricorrente applica la stessa regola a ogni istante
della sequenza e la rete su grafo applica la stessa regola a ogni nodo: è la
stessa idea, adattata a tre insiemi diversi di simmetrie.

Il secondo filo porta ai sistemi di raccomandazione, dove il dato è per sua
natura un grafo: da un lato ci sono gli utenti, dall'altro i prodotti, e un
arco collega un utente a un prodotto ogni volta che l'utente interagisce con
quel prodotto. Un grafo di questo tipo, con i nodi divisi in due gruppi e archi
soltanto fra un gruppo e l'altro (mai fra due utenti, mai fra due prodotti), si
dice **bipartito**. Su questo grafo la *link prediction* coincide alla lettera
con il problema della raccomandazione, perché raccomandare significa prevedere
gli archi che ancora non ci sono. Questa lettura mette a disposizione della
raccomandazione tutti gli strumenti delle reti su grafo, e alcuni grandi
servizi l'hanno portata in produzione.

La lettura a grafo, però, è soltanto uno dei modi di formulare il problema. La
{doc}`sezione sulla raccomandazione neurale
</SistemiRaccomandazione/raccomandazione-neurale>` riprende il filo da vicino,
e spiega anche perché i sistemi in produzione restano organizzati attorno al
confronto fra due rappresentazioni, una per l'utente e una per il prodotto.

Il terzo filo è il più utile dei tre e il meno ovvio, perché porta a un
capitolo che sembrava trattare tutt'altro: quello sui Transformer, i modelli
che leggono e scrivono il linguaggio.

`````{tab} Elementare

Nel capitolo sui Transformer hai visto come un modello legge una frase. Anche
lì ogni parola ha la sua fila di numeri, cioè la sua rappresentazione. Per
farsi un'idea di una parola il modello non guarda soltanto quella: la confronta
con tutte le altre parole della frase e decide quanto conta ciascuna,
assegnandole un peso. La nuova rappresentazione della parola è poi una miscela
delle rappresentazioni delle altre, dosata secondo quei pesi. È il meccanismo
che in quel capitolo prende il nome di attenzione.

Ora rileggi la stessa descrizione con il vocabolario dei grafi. «Ogni parola
guarda tutte le altre» descrive un grafo in cui ogni parola è un nodo collegato
a tutti gli altri (un grafo così si chiama **completo**) e a sé stesso, perché
ogni parola dà un peso anche a sé stessa. «Decide quanto conta ciascuna» vuol
dire che ogni collegamento porta un peso. E la miscela delle altre parole che
diventa la nuova rappresentazione è, punto per punto, il passaparola fra
vicini. [Un Transformer, insomma, sta già facendo message passing]{.pt-matita},
con una sola differenza: il grafo non glielo fornisce nessuno, e il modello se
lo costruisce da solo collegando ogni parola con tutte le altre.

Questa scelta ha un vantaggio e un costo. Il vantaggio è che al Transformer non
serve sapere niente su chi è collegato a chi, e per questo funziona anche
quando nessuno conosce i collegamenti veri. Il costo è di calcolo, perché ogni
parola va confrontata con ogni altra: con dieci parole i confronti sono dieci
per dieci, cioè cento, e con mille parole diventano un milione. Per questo
buona parte della ricerca su come rendere l'attenzione meno costosa consiste,
alla lettera, nel togliere archi da quel grafo completo.

`````

`````{tab} Superiore

Nel Transformer ogni token calcola la propria nuova rappresentazione come somma
pesata dei valori di tutti i token della sequenza, sé compreso, con pesi
calcolati confrontando la sua query con le chiavi di tutti i token. Detta così,
è una frase su un'architettura per il linguaggio; riletta con il vocabolario
delle reti su grafo, è la definizione di un passo di message passing. L'unica
particolarità è che il grafo è completo e ha un cappio su ogni nodo, perché
ogni token è collegato a ogni altro e a sé stesso; i coefficienti di attenzione
sono i pesi degli archi. Questo vale per l'attenzione senza maschera causale.
In un decoder ogni token vede solo sé stesso e i token che lo precedono, e il
grafo, invece che completo, ha soltanto i cappi e gli archi che puntano in
avanti nella sequenza, da ogni token a quelli che lo ascoltano.

Non si tratta di un'analogia costruita a posteriori, e i lavori che hanno
unificato il campo lo dicono esplicitamente. Il quadro delle *message passing
neural network* {cite}`gilmer2017neural` copre le GNN, quello delle *non-local
neural network* {cite}`wang2018non` copre i metodi «in stile self-attention» a
partire dal Transformer, e le *graph network* di Battaglia e colleghi
{cite}`battaglia2018relational` li riuniscono in un'unica formulazione, che
comprende anche la GAT (la incontreremo fra poco). Ne discende una lettura
valida in entrambe le direzioni. Da un lato la GAT è la self-attention
applicata a un grafo sparso invece che completo, con un altro modo di calcolare
i punteggi; dall'altro [uno strato di self-attention è una GNN che ha
rinunciato alla struttura]{.pt-matita}, e la libertà di non doverla conoscere
comporta un costo quadratico.

Questo vale per il singolo strato, non per il Transformer intero: un
Transformer reinserisce la struttura che serve al linguaggio, cioè l'ordine
delle parole, nelle feature dei nodi, attraverso la codifica posizionale.
L'equivalenza con il message passing spiega anche perché tanta ricerca
sull'efficienza dell'attenzione somigli alla teoria dei grafi: rendere
l'attenzione sparsa significa, alla lettera, togliere archi.

`````

Il terzo filo tornerà due volte: con la GAT, che pesa i vicini con
l'attenzione, e nella {doc}`sezione sulle architetture
</GraphNeuralNetwork/architetture-applicazioni>`, dove si prova a percorrere
la strada al contrario, mettendo un Transformer su un grafo qualunque.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Moltissimi dati sono fatti di oggetti collegati fra loro (molecole, reti di
  amicizie, mappe stradali, pagamenti, fatti sul mondo), e hanno tutti la
  stessa struttura di punti e linee, cioè di nodi e archi: è l'astrazione che
  Euler inventò studiando i ponti di Königsberg.
- Un grafo non è né una griglia di pixel né una fila di parole, per tre
  motivi: l'ordine in cui si elencano i nodi non conta, ogni nodo ha un numero
  diverso di vicini e ogni grafo ha un numero diverso di nodi. Serve quindi un
  modello in cui riordinare l'elenco non cambi la risposta che riguarda il
  grafo intero, e che lasci associata a ogni nodo la risposta che lo riguarda.
- L'idea delle GNN è dare a ogni nodo una fila di numeri che lo descrive, e
  costruirla facendo circolare l'informazione lungo i collegamenti: a ogni
  giro, ogni nodo ascolta i vicini e si aggiorna. Il meccanismo si chiama
  message passing, e mette in pratica il proverbio «dimmi con chi vai e ti
  dirò chi sei».
- Le domande sono di tre tipi: su un nodo, su un collegamento che ancora non
  c'è (prevederlo si chiama *link prediction*) e sull'intero grafo.
- Le GNN stanno ai grafi come le reti convoluzionali stanno alle immagini, e
  offrono un modo nuovo di guardare la raccomandazione: consigliare un
  prodotto diventa prevedere un collegamento che ancora non c'è, in un grafo
  con gli utenti da una parte e i prodotti dall'altra. Non è però l'unico
  modo, né quello su cui sono costruiti i sistemi in produzione.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Moltissimi dati sono relazionali (molecole, social network, mappe,
  transazioni, knowledge graph) e hanno tutti la stessa struttura di nodi e
  archi, l'astrazione che Euler introdusse studiando i ponti di Königsberg.
- Un grafo non è né una griglia (come per le CNN) né una sequenza (come per
  le RNN): i nodi non hanno un ordine canonico e hanno grado variabile, e il
  grafo ha dimensione variabile. Il modello deve essere invariante alla
  permutazione se l'etichetta riguarda l'intero grafo, equivariante se ce n'è
  una per nodo.
- L'idea delle GNN è apprendere una rappresentazione dei nodi, degli archi o
  del grafo facendo propagare l'informazione lungo gli archi, in modo
  differenziabile ed end-to-end. Il meccanismo si chiama message passing.
- I compiti sono a tre livelli: nodo (classificazione), arco (*link
  prediction*) e grafo intero (classificazione o regressione).
- Le GNN generalizzano la convoluzione a domini che non sono griglie, e
  permettono di leggere la raccomandazione come link prediction su un grafo
  bipartito utente-prodotto, lettura che non è però la definizione del
  problema.
```

`````
