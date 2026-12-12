---
titolo_ricerca: "Transformer contro RNN, LSTM e GRU: il confronto"
descrizione: "Perché il Transformer ha superato le reti ricorrenti: i limiti di
  RNN, LSTM e GRU, il costo quadratico dell'attenzione e quando altro conviene."
---
# Confronto con i modelli precedenti

Una nuova architettura si giudica confrontandola con quelle che sostituisce.
Prima del 2017 il testo veniva elaborato dalle reti ricorrenti descritte nel
{doc}`capitolo sul Natural Language Processing
</NaturalLanguageProcessing/overview>`: la RNN (*recurrent neural network*) e
le due varianti che l'hanno soppiantata, LSTM e GRU, dotate di cancelli
(*gate*). Il confronto serve a capire *perché* il Transformer si è affermato su
queste reti, e anche *dove* non è affatto la scelta migliore.

## Le reti ricorrenti: tre varianti, un limite

Le tre varianti hanno un limite in comune: l'informazione sulle parole
precedenti passa attraverso uno stato, che si aggiorna un passo alla volta. Il
limite si vede già nella RNN più semplice.

```{figure} ../figures/rnn-reti-con-memoria.svg
:name: fig-rnn-srotolamento
:alt: "A sinistra una cella ricorrente con una freccia che rientra su sé stessa, il cappio dello stato. A destra la stessa cella srotolata nel tempo in tre copie identiche, ciascuna che riceve una parola e passa lo stato alla successiva: sono la stessa cella, con gli stessi pesi, applicata a istanti diversi."
:width: 96%

Il cappio e il suo srotolamento. Le tre copie a destra sono la stessa rete,
riusata a ogni passo, e per questo una RNN funziona su
sequenze di lunghezza qualsiasi.
```

Riusare la stessa rete a ogni passo, come nelle copie srotolate della
{numref}`fig-rnn-srotolamento`, permette di elaborare sequenze di qualunque
lunghezza, ma è anche la radice del problema. A ogni parola la rete
aggiorna il proprio stato, cioè il «riassunto» delle parole precedenti che
porta con sé, e lo fa sempre con la stessa funzione e gli stessi parametri. In
formula lo stato è un vettore
$\mathbf{h}_t = f(\mathbf{h}_{t-1}, \mathbf{x}_t)$: il nuovo stato dipende
dallo stato precedente e dalla parola corrente.

Il contributo di una parola lontana deve quindi attraversare una catena di
passaggi dello stesso tipo, uno per ogni parola successiva, e a ogni passaggio
viene moltiplicato per un fattore di valore simile. Lo stesso accade, in senso
inverso, alla correzione che durante l'addestramento torna verso quella parola.

[Moltiplicare molte volte di seguito per un fattore minore di uno riduce
rapidamente un numero]{.pt-matita}. Ad esempio, con un fattore di $0{,}9$ per
passo, dopo cento parole del contributo iniziale resta
$0{,}9^{100} \approx 0{,}000027$, meno di un trentamillesimo; il calcolo è
svolto per esteso nella {doc}`sezione sui modelli di sequenza
</NaturalLanguageProcessing/modelli-sequenza>`.

Anche un fattore di $0{,}99$, che a ogni passo non toglie quasi niente, dopo
cento parole ha ridotto il contributo a $0{,}37$. In generale qualunque fattore
minore di uno porta allo stesso risultato, e per questo nella rete l'influenza
dell'inizio di un testo lungo si attenua. Un fattore maggiore di uno ha
l'effetto opposto, e il segnale esplode.

`````{tab} Elementare
Le RNN leggono una parola alla volta e portano con sé un riassunto mentale di
ciò che hanno letto, che però sbiadisce in fretta: alla fine di un paragrafo
lungo, dell'inizio non resta quasi niente. Le LSTM aggiungono un taccuino con
delle regole, che stabiliscono che cosa annotare, che cosa cancellare e che cosa
rileggere: la memoria dura molto di più, ma il meccanismo è più complicato. Le
GRU usano un taccuino semplificato, con regole più snelle, e ottengono quasi lo
stesso risultato. Con il taccuino o senza, la lettura procede sempre una
parola alla volta, e ogni parola deve aspettare che sia finita quella
precedente.

Il Transformer legge in un altro modo: non tiene un riassunto da aggiornare, ma
ha tutto il testo sotto gli occhi, e ogni parola può andare a rileggere
direttamente qualunque altra. La memoria non sbiadisce perché non c'è niente da
ricordare: ogni parola resta lì, e basta guardarla.

Questo modo di leggere richiede però due precisazioni. La prima è che ogni
parola può guardare qualunque altra nella torre che legge, l'encoder; la torre
che scrive, il decoder, segue una regola ferrea: non si sbircia avanti, e ogni
parola guarda solo all'indietro.

La seconda precisazione riguarda la velocità. Una memoria che non sbiadisce non
basta, da sola, a spiegare il successo del Transformer, perché il taccuino
delle LSTM allungava già la memoria. Ciò che nessuna rete ricorrente permetteva
era far lavorare tante mani contemporaneamente sullo stesso testo. Se le parole
si guardano tutte insieme, invece che una dopo l'altra, il lavoro si può
dividere fra migliaia di processori che calcolano in parallelo. Sono i «cento
amici», che davanti a un libro da leggere pagina dopo pagina non servivano a
niente e che qui servono davvero.

Questa divisione del lavoro funziona quando il modello ha davanti tutto il
testo e può elaborarlo in una volta sola, come accade mentre studia, nella fase
di addestramento. Quando invece scrive, produce le parole una alla volta,
perché per scegliere la parola successiva deve conoscere quella che ha appena
scritto. In quel momento i cento amici tornano inutili, e per questo la
generazione del testo resta lenta.
`````

`````{tab} Superiore
Le RNN mantengono uno stato $\mathbf{h}_t = f(\mathbf{h}_{t-1}, \mathbf{x}_t)$.
Ne segue che la dipendenza fra due posizioni distanti $m$ passi attraversa $m$
applicazioni di $f$, e che il gradiente retropropagato fra le due posizioni è
un prodotto di $m$ jacobiane $\partial\mathbf{h}_s/\partial\mathbf{h}_{s-1}$.
Sia $\gamma$ il massimo della derivata della non linearità ($1$ per la tanh,
$1/4$ per la sigmoide). Se il massimo valore singolare della matrice ricorrente
è inferiore a $1/\gamma$, la norma del prodotto decade in modo esponenziale;
affinché esploda, invece, è necessario che il massimo valore singolare superi
questa soglia {cite}`pascanu2013difficulty`.

La derivazione completa si trova nella {doc}`sezione sui modelli di sequenza
</NaturalLanguageProcessing/modelli-sequenza>`, che costruisce anche le LSTM
{cite}`hochreiter1997long` e le GRU {cite}`cho2014learning`. In entrambe le
architetture i gate aprono al gradiente un cammino quasi lineare e allungano
l'orizzonte della memoria. Le due reti restano però sequenziali, perché il
passo $t$ deve attendere il passo $t-1$, sia in addestramento sia in
inferenza.

Indichiamo con $n$ la lunghezza della sequenza, con $d$ la dimensione delle
rappresentazioni, con $k$ l'ampiezza del filtro convoluzionale e con $r$
l'ampiezza del vicinato nell'attenzione ristretta. La Tabella 1 dell'articolo
del 2017 {cite}`vaswani2017attention` mette a confronto quattro tipi di strato:

| tipo di strato | costo per strato | operazioni in sequenza | cammino massimo |
|---|---|---|---|
| self-attention | $O(n^2 d)$ | $O(1)$ | $O(1)$ |
| ricorrente | $O(n d^2)$ | $O(n)$ | $O(n)$ |
| convoluzionale | $O(k n d^2)$ | $O(1)$ | $O(\log_k n)$ |
| self-attention ristretta | $O(r n d)$ | $O(1)$ | $O(n/r)$ |

Si noti che il costo indicato per la self-attention è quello della sola
operazione di attenzione, escluse le proiezioni, e che il cammino
$O(\log_k n)$ della convoluzione vale per i filtri dilatati: con filtri
contigui servono $O(n/k)$ strati.

Il Transformer riduce a $O(1)$ la lunghezza del cammino fra due posizioni
qualsiasi (la self-attention collega direttamente ogni coppia) e rende
l'addestramento parallelo sull'intera sequenza. Le architetture ricorrenti non
potevano offrire insieme queste due proprietà, le dipendenze a lungo termine
*e* il parallelismo. Il parallelismo, però, è un vantaggio soprattutto in
addestramento: in inferenza la generazione autoregressiva resta sequenziale, un
token alla volta.
`````

## Il costo quadratico: l’attenzione cresce col quadrato

Il punto debole del Transformer sta proprio nell'operazione che lo definisce:
ogni parola guarda tutte le altre.

`````{tab} Elementare
Il conto è lo stesso dei cento sguardi fra le parole, e si capisce meglio con
delle persone al posto delle parole. In una stanza ci sono quattro persone, e
ciascuna deve parlare con tutte le altre: io con te, io con lui, io con lei,
tu con lui, tu con lei, lui con lei. Contate sulle dita, le coppie sono sei.
Si possono
contare anche senza le dita: ognuno parla con tutti tranne sé stesso, quindi
$4 \times 3 = 12$, e poi $12 : 2 = 6$, perché in questo modo ogni coppia è
stata contata due volte. In otto le coppie sono $8 \times 7 : 2 = 28$; in mille
sono $1000 \times 999 : 2 = 499\,500$, quasi mezzo milione. [Se i presenti
raddoppiano, le conversazioni quadruplicano, o quasi]{.pt-matita}: è la
crescita al quadrato.

In un Transformer i presenti sono le parole, e valgono due regole in più. La
prima è che ognuno parla anche con sé stesso. La seconda è che ascoltare non
equivale a farsi ascoltare: che "salta" guardi "gatto" è una cosa, che "gatto"
guardi "salta" è un'altra. In quattro, quindi, i confronti diventano
$4 \times 4 = 16$, e crescono con il quadrato come prima. Una frase è una
riunione breve, in cui pesa di più il lavoro che ognuno svolge da solo, prima e
dopo aver parlato; un libro intero è un'assemblea così numerosa che
nessun computer la affronta volentieri.

Le reti ricorrenti non hanno questo problema: per loro un presente in più vuol
dire solo un turno in più. Un'altra strada sarebbe scrivere in anticipo un
regolamento che stabilisca quanto ogni posto deve ascoltare ciascun altro:
varrebbe però per un solo numero di presenti, e sarebbe lunghissimo.
L'attenzione, invece, calcola le coppie al momento, con le stesse poche regole
per qualunque riunione.

C'è poi il tabellone, con una casella per ogni scambio: sedici caselle in
quattro, un milione in mille. Il tempo, nel caso peggiore, si può aspettare;
lo spazio no, perché il tabellone, se lo si appende tutto intero, o entra nella
stanza o non ci entra. A lungo è stato proprio il tabellone a decidere quanto
testo un modello può tenere davanti a sé. Lo si può anche riempire un
pezzo alla volta, usando ogni pezzo e poi cancellandolo, senza appenderlo mai
tutto intero: le conversazioni restano tutte, ma lo spazio della stanza basta.
Gli altri rimedi, invece, riducono le conversazioni, e fanno parlare tutti
senza riunirli in plenaria.

Il primo di questi rimedi fissa il programma prima di entrare nella stanza.
Ognuno parla con i vicini di posto, ad esempio con i tre alla sua destra e i
tre alla sua sinistra; qualche coppia estratta a sorte accorcia le distanze; e
due o tre persone parlano con tutti e fanno da ponte. In mille, così, invece di
mezzo milione di conversazioni ne basta qualche migliaio. Si dimostra che in
questo modo si arriva ancora dove arrivava la plenaria, e la dimostrazione si
regge sui ponti, non sui vicini.

La riunione, però, si svolge in più sessioni, una per ogni piano del modello, e
in una sessione i pochi ponti non riescono a riferire tutto a tutti. Esiste
infatti un compito che la plenaria risolve in una sessione sola; con il
programma fisso, invece, lo stesso compito richiede tante più sessioni quanti
più sono i presenti, almeno se è vera un'ipotesi che nessuno ha ancora
dimostrato. Si risparmiano conversazioni in ogni sessione, ma le sessioni
diventano di più.

Il secondo rimedio lascia decidere alla sala. Ognuno ha qualcosa da dire
soltanto a pochissimi, e in plenaria tutte le altre conversazioni si tengono
lo stesso, ma a vuoto. All'ingresso, allora, i presenti si dividono in tavoli
per affinità, e ciascuno parla con chi si ritrova accanto. Il tavolo giusto si
trova solo se chi cerca e chi deve essere trovato portano lo stesso cartellino.
È una rinuncia, perché in plenaria cercare e farsi trovare erano due ruoli
distinti; chi ha provato il cartellino unico su due compiti, però, non ha
visto la riunione dare risultati peggiori.

I tavoli, però, a volte sbagliano: due persone che avevano qualcosa da dirsi
finiscono a tavoli diversi. Per questo i tavoli si rifanno più volte, con
criteri diversi, così che l'incontro mancato in una disposizione si recuperi
nella successiva, anche se nessuno garantisce che tutti gli incontri vengano
recuperati.

Chi ha inventato i tavoli usa anche un accorgimento che non riguarda chi parla
con chi. Di ogni sessione si tiene un verbale, perché a riunione finita bisogna
ripercorrerla all'indietro per capire che cosa correggere, e più sessioni
vogliono dire più verbali da conservare. Se però ogni sessione si può
ricostruire a partire da quella successiva, i verbali si possono buttare e
riscrivere quando servono, rifacendo i conti. Si risparmia spazio e si fa più
fatica: è un compromesso che nel deep learning si ripresenta di continuo.

Il terzo rimedio, invece di sfoltire la lista degli invitati, la butta via del
tutto. Anziché calcolare tutte le coppie e poi scartarne quasi tutte, riordina
le operazioni in modo che le coppie non si formino mai una per una. Questo
rimedio richiede una rinuncia (va cambiato il modo in cui i punteggi diventano
intensità) e ha un capitolo dedicato, quello
sull’{doc}`attenzione lineare </AttenzioneLineare/overview>`.
`````

`````{tab} Superiore
[La matrice di attenzione ha $n \times n$ elementi]{.pt-matita}. Se si conta la
sola operazione di attenzione, escluse le proiezioni, il costo in tempo è
$O(n^2 \cdot d)$ nella lunghezza $n$ della sequenza, con $d = d_{\text{model}}$,
contro l’$O(n \cdot d^2)$ di uno strato ricorrente. La memoria per i punteggi è
$O(n^2)$, contro l’$O(n \cdot d)$ delle attivazioni ricorrenti.

Dal confronto fra i due costi in tempo l'articolo ricava che l'operazione di
attenzione costa meno dello strato ricorrente finché $n < d$, che era il caso
tipico dei compiti di traduzione del 2017. Le quattro proiezioni dello strato,
che la tabella dell'articolo non conta, costano però $4nd^2$, cioè sono dello
stesso ordine $O(nd^2)$ dello strato ricorrente: lo strato intero, quindi, non
costa meno, ma si parallelizza meglio. All'interno del Transformer, inoltre, il
termine quadratico va confrontato con quelli delle proiezioni e della FFN. Per
strato il totale è $12nd^2 + 2n^2d$, e il secondo addendo supera il primo solo
per $n > 6d$, come ricava la {doc}`matematica di un modello linguistico
</Matematica/matematica-llm>`.

Un termine di paragone che la tabella non riporta è uno strato denso applicato
all'intera sequenza, che trasformi gli $nd$ numeri d'ingresso negli $nd$
d'uscita. Uno strato simile avrebbe $O(n^2 d^2)$ parametri, e una lunghezza
della sequenza fissata una volta per tutte. L'attenzione ne ha $O(d^2)$,
condivisi fra le posizioni, e accetta qualunque $n$; in cambio, l'interazione
fra le posizioni non è parametrizzata ma calcolata, con $O(n^2 d)$ operazioni.

È il vincolo della memoria, più ancora di quello del tempo, ad aver imposto le
finestre di contesto limitate dei grandi modelli e ad aver prodotto una vasta
letteratura di rimedi. Fra questi ci sono l'attenzione sparsa o a finestre
locali (Longformer, BigBird), le approssimazioni a rango basso o basate su
kernel (Linformer, Performer {cite}`choromanski2021performer`) e le
ottimizzazioni esatte come FlashAttention {cite}`dao2022flashattention`.
FlashAttention lascia invariato il costo $O(n^2 d)$, ma non scrive mai la
matrice $n \times n$ in memoria globale, e così riduce lo spazio aggiuntivo da
$O(n^2)$ a $O(n)$, come spiegato nella {doc}`sezione sulla FlashAttention
</GPU/flash-attention>`.

L'attenzione sparsa nasce da un cambio di punto di vista, più che da un
artificio di calcolo. La matrice di attenzione è la matrice di adiacenza di un
**grafo completo** sui token, e ridurne il costo diventa un problema di
sparsificazione di grafi. Longformer
{cite}`beltagy2020longformer` elimina archi e conserva soltanto una finestra
scorrevole attorno a ogni token, qualche finestra dilatata per allargare la
portata e alcuni **token globali** collegati a tutti gli altri (nel question
answering, i token della domanda). Il costo scende così da $O(n^2)$ a
$O(n w)$, dove $w$ è l'ampiezza della finestra, un numero fissato in anticipo e
molto minore di $n$.

BigBird {cite}`zaheer2020big` segue la stessa strada e la formalizza. Combina
una finestra ad anello (il reticolo da cui parte il grafo «piccolo mondo» alla
Watts-Strogatz), archi casuali alla Erdős-Rényi e token globali, e dimostra che
il modello risultante resta un approssimatore universale di funzioni su
sequenze.

Il teorema vale però sotto ipotesi precise: riguarda le funzioni continue su un
dominio limitato, e si applica a qualunque schema sparso che contenga i token
globali, perché sono questi, e non la finestra, a garantire il risultato. Nello
stesso lavoro gli autori mostrano anche il limite di questo schema. Se si
ammette la congettura dei vettori ortogonali, che non è ancora dimostrata,
esiste un compito che l'attenzione piena risolve con un solo strato.
Qualunque attenzione sparsa con un numero di archi proporzionale a $n$,
invece, richiede per lo stesso compito una profondità che cresce con $n$.
L'universalità garantisce dunque che la funzione si possa approssimare, ma non
che la si approssimi alla stessa profondità: la sparsificazione riduce gli
archi in ogni strato, e in cambio può richiedere più strati.

La {doc}`sezione sui Graph Transformer
</GraphNeuralNetwork/architetture-applicazioni>` riprende questa lettura
partendo dall'altro capo, dai grafi. Lì la fase in cui ogni nodo raccoglie i
vettori dei suoi vicini e li fonde con la propria rappresentazione è il
*message passing*, e la self-attention ne è il caso in cui il grafo è completo.
I **Graph Transformer** applicano questo meccanismo a un grafo qualunque e, per
non perderne la topologia, devono reintrodurla come codifica posizionale.
Questa codifica nasce dallo stesso ragionamento delle sinusoidi del 2017, ma
non ne è la generalizzazione matematica: in quella sezione il confronto è
svolto nel dettaglio, e le due famiglie risultano simili senza coincidere.

Longformer e BigBird decidono in anticipo quali archi tenere, in base alla
posizione. Il **Reformer** {cite}`kitaev2020reformer` segue la strada opposta
e non lo decide affatto: lascia che siano i dati a indicare quali coppie
contano. L'osservazione di partenza è che dopo la softmax quasi tutta la massa
di attenzione si concentra su pochissime chiavi: calcolare l'intera matrice vuol
dire quindi sprecare lavoro su valori destinati a essere quasi zero. Le chiavi
che contano sono quelle con prodotto scalare grande, cioè quelle *vicine* alla
query. Trovare i vicini senza confrontarli tutti è un problema classico, che si
risolve con l’**hashing sensibile alla località** (LSH): una funzione $g$ che
manda vettori simili nello stesso contenitore (*bucket*) con alta probabilità.

Se query e chiavi sono distinte, però, un contenitore può raccogliere molte
query e nessuna chiave, e se $g(\mathbf{q}_j) \neq g(\mathbf{k}_j)$ una query
può finire in un contenitore in cui la sua stessa chiave non c'è. Per questo il
Reformer usa la stessa proiezione per le une e per le altre (*shared-QK*), e
rinuncia così alla distinzione fra il cercare e l'essere trovati, illustrata
nella {numref}`fig-qkv`. Gli autori provano questa scelta su due compiti, il
testo carattere per carattere e le immagini di $64 \times 64$ pixel, e non
rilevano perdite.

A questo punto query e chiavi si raggruppano per contenitore, e l'attenzione
piena si calcola soltanto all'interno di ciascun contenitore: il costo scende
così da $O(n^2)$ a $O(n \log n)$. L'hashing, però, può sbagliare: lo schema
delle coppie calcolate non è più fissato in anticipo, e una coppia importante
cade nello stesso contenitore soltanto con alta probabilità. Per ridurre la
probabilità di perderla, l'hashing si ripete con più funzioni indipendenti.

Il secondo ingrediente del Reformer non riguarda l'attenzione, ma la memoria:
sono gli **strati reversibili**. In una rete ordinaria la retropropagazione ha
bisogno delle attivazioni di ogni strato, quindi la memoria occupata cresce con
la profondità. Se però ogni strato è costruito in modo da poter essere
invertito (dalle uscite si ricalcolano gli ingressi), non occorre conservare le
attivazioni: si ricostruiscono all'indietro quando servono. È il compromesso
**memoria contro calcolo**, che l'ingegneria del deep learning ripropone a ogni
scala, dalla ricomputazione delle attivazioni al modo in cui FlashAttention
evita di materializzare la matrice di attenzione.
`````

## Quando conviene, e quando no

Il Transformer dà il meglio di sé quando i dati di addestramento sono molti,
quando l'hardware esegue molti calcoli in parallelo invece che in sequenza (come
le GPU e le TPU) e quando bisogna cogliere legami fra parole molto distanti.
Sono le condizioni in cui si addestrano i grandi modelli linguistici. [Le
architetture ricorrenti restano una scelta ragionevole quando la memoria e il
calcolo per ogni parola devono rimanere costanti]{.pt-matita}, grazie a uno
stato di dimensione fissa invece di una memoria che cresce con il testo. È il
caso di un dispositivo piccolo, o di un flusso che non finisce mai, come i
sottotitoli in diretta o un traduttore che lavora mentre l'altro parla.

L'idea delle reti ricorrenti, però, non è tramontata. Due linee di ricerca
recenti riprendono un riassunto che si aggiorna passo dopo passo, come nelle
RNN, ma lo costruiscono in modo da evitare il costo quadratico dell'attenzione
globale. Si chiamano *attenzioni lineari* e *state space model* (in italiano
«modelli a spazio di stato», dove lo stato è appunto il riassunto che si
aggiorna; il più noto è Mamba). A ciascuna è dedicato un capitolo: il
{doc}`capitolo sull'attenzione lineare </AttenzioneLineare/overview>` e quello
sugli {doc}`state space model </StateSpaceModel/overview>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Le RNN leggono una parola dopo l'altra, con un riassunto mentale che
  sbiadisce. LSTM e GRU aggiungono un taccuino con delle regole e la memoria
  dura di più, ma la lettura procede sempre una parola alla volta.
- Il Transformer ha tutto il testo sotto gli occhi: ogni parola può rileggere
  qualunque altra, e il lavoro si divide fra tanti processori. La divisione
  vale però soprattutto mentre il modello studia: quando scrive, produce lo
  stesso una parola alla volta.
- Il costo è quello di una riunione in cui ognuno parla con tutti: se i
  partecipanti raddoppiano, le conversazioni quadruplicano. Ogni conversazione
  occupa una casella di un tabellone, e a lungo è stato lo spazio del
  tabellone, più ancora del tempo, a decidere quanto testo un modello riesce a
  tenere davanti a sé.
- Per ridurre il costo si tolgono conversazioni: si può decidere in anticipo
  chi parla con chi (ognuno con i vicini, più qualche partecipante che parla
  con tutti), lasciare che siano i dati a dire quali coppie contano, oppure
  cambiare del tutto il modo di calcolare (il {doc}`capitolo sull'attenzione
  lineare </AttenzioneLineare/overview>`).
- Nessuna architettura vince per sempre: i due capitoli che seguono quello sui
  Transformer riprendono l'idea del riassunto che si aggiorna, nei casi in cui
  la riunione plenaria costa troppo.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Le RNN hanno una memoria che sbiadisce e un calcolo sequenziale. Le LSTM e le
  GRU introducono gate che allungano la memoria (tre nelle prime, contando il
  *forget* aggiunto nel 2000; due nelle seconde), ma il calcolo resta in
  sequenza.
- Il Transformer collega ogni coppia di posizioni in un solo passo e si addestra
  in parallelo, unendo così dipendenze a lungo termine *e* velocità. In
  inferenza, però, la generazione resta sequenziale.
- Il costo è quadratico nella lunghezza della sequenza, e i due termini, memoria
  e tempo, vanno tenuti distinti. La memoria per i punteggi è $O(n^2)$ se la
  matrice si scrive tutta insieme, e a lungo ha fissato il limite massimo del
  contesto. Il tempo è $O(n^2 d)$, e supera il costo delle matrici dense solo
  oltre $n \approx 6d$, cioè, per i modelli attuali, oltre qualche decina di
  migliaia di token (il calcolo è nella {doc}`matematica di un modello
  linguistico </Matematica/matematica-llm>`).
- Per ridurre quel costo si tolgono archi da un grafo completo, con uno schema
  fisso deciso in anticipo (Longformer, BigBird) o con una scelta guidata dai
  dati tramite l'hashing sensibile alla località (Reformer, da $O(n^2)$ a
  $O(n\log n)$, con query e chiavi condivise); oppure si rinuncia del tutto alla
  softmax e la si sostituisce con una somiglianza fra query e chiave che si
  fattorizza (il capitolo sull'attenzione lineare).
- Nessuna architettura vince per sempre: l'attenzione lineare e gli *state
  space model* riprendono formulazioni ricorrenti nei casi in cui l'attenzione
  è troppo costosa.
```
`````

Prima di quei capitoli resta da vedere quanto costa l'attenzione mentre il
modello genera il testo una parola alla volta: lo misura la {doc}`sezione
sull'attenzione in pratica <attenzione-in-pratica>`.
