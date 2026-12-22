---
titolo_ricerca: "Raccomandazione neurale: dal prodotto scalare alla rete"
descrizione: "Come si sostituisce il prodotto scalare con una rete neurale in
un sistema di raccomandazione, come si impara a ordinare con BPR e come si
misura una classifica."
---
# La raccomandazione neurale

Intorno al 2016 il deep learning aveva già conquistato il riconoscimento delle
immagini e stava conquistando il linguaggio, e ci si chiedeva se una rete
neurale, messa al posto del prodotto scalare, avrebbe fatto meglio. Il prodotto
scalare della {doc}`fattorizzazione di matrici <filtraggio-collaborativo>` è
infatti una regola di calcolo fissa, decisa a tavolino da chi ha scritto il
modello. Una rete, invece, impara la regola dai dati e può sceglierla fra
moltissime regole possibili. Come racconta il {doc}`capitolo sul Deep
Learning </DeepLearning/overview>`, una rete abbastanza grande approssima, con
la precisione che si vuole, quasi qualunque funzione, cioè quasi qualunque
regola che ricavi un numero in uscita da certi numeri in ingresso.

A questa domanda prova a rispondere il paper *Neural Collaborative Filtering*
{cite}`he2017neural`. La risposta è meno scontata di un semplice «sì», e offre
un piccolo caso di studio su che cosa voglia dire, nel machine learning, che un
modello è «più potente».

## Dal prodotto scalare alla rete

Il **Neural Collaborative Filtering** (NCF) modifica un solo elemento della
fattorizzazione. Gli embedding $\mathbf{p}_u$ e $\mathbf{q}_i$ di utenti e film
restano; al posto del prodotto scalare c'è una rete neurale, che riceve i due
vettori, *impara* come combinarli e restituisce il punteggio
({numref}`fig-ncf-architettura`).

```{figure} ../figures/ncf-architettura.svg
:name: fig-ncf-architettura
:alt: Gli identificativi di utente e film passano da due tabelle di embedding, i due vettori vengono concatenati e un percettrone multistrato produce il punteggio di affinità.
:width: 95%

L'architettura NCF. Gli embedding dell'utente e del film vengono messi uno
sotto l'altro (*concatenati*) e passati a una piccola rete a più strati (un
percettrone multistrato, in sigla MLP), che al posto del prodotto scalare
calcola il punteggio di affinità. Il disegno si ferma un passo prima della
fine: nel modello il punteggio passa ancora per la sigmoide, una funzione che
lo comprime fra zero e uno perché si possa leggere come una probabilità.
```

`````{tab} Elementare

Nella fattorizzazione, la scheda dell'utente e quella del film si confrontano
con una regola fissa: si moltiplicano i valori delle voci corrispondenti e si
sommano i prodotti. La manopola "commedia" dell'utente incontra solo la
manopola "commedia" del film, mai le altre. È come giudicare se una coppia è
ben assortita sommando, voce per voce, i punti che i due hanno in comune.

L'NCF cambia il giudice. Le due schede vengono messe una sotto l'altra e
consegnate a una piccola rete neurale, che durante l'addestramento impara a
leggerle insieme. Poiché nessuno la obbliga a confrontare ogni voce solo con
quella corrispondente, in teoria la rete può cogliere combinazioni che la somma
voce per voce non vede, ad esempio «ama i documentari, *ma solo se* durano meno
di un'ora».

Per ricavare la regola dai dati, però, il giudice nuovo deve vedere moltissime
coppie già giudicate, e ne vede pochissime, perché la tabella da cui impara è
quasi tutta vuota.

Gli autori provano anche una terza strada, con due giudici che lavorano
insieme: quello vecchio, che somma voce per voce, e quello nuovo, la rete. Alla
fine i due mettono insieme i loro giudizi. Ciascun giudice, però, ha bisogno
delle proprie schede, e così ogni utente e ogni film ne hanno due invece di
una. Il confronto con la fattorizzazione di prima, che a ciascuno dà una scheda
sola della stessa lunghezza, non è quindi più alla pari, perché questa versione
ha il doppio dei numeri nelle schede, e in più quelli della rete.

`````

`````{tab} Superiore

Siano $\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^k$ gli embedding della
fattorizzazione di matrici. L'NCF sostituisce il loro prodotto scalare con un
percettrone multistrato applicato alla concatenazione:

$$
\hat{y}_{ui} \;=\; \sigma\!\Big( f_{\theta}\big([\,\mathbf{p}_u \,;\, \mathbf{q}_i\,]\big) \Big) ,
$$

dove $[\,\cdot\,;\,\cdot\,]$ è la concatenazione dei due vettori, $f_{\theta}$
è un MLP con attivazioni ReLU e $\sigma$ è la sigmoide, che porta l'uscita
nell'intervallo $(0,1)$. Il modello è pensato per il feedback implicito, e
$\hat{y}_{ui}$ si interpreta come una probabilità di interazione.
L'addestramento minimizza l'entropia incrociata binaria

$$
\mathcal{L}_{\text{NCF}} = -\sum_{(u,i) \in \mathcal{Y}^+ \cup \mathcal{Y}^-}
\Big[ y_{ui} \log \hat{y}_{ui} + (1 - y_{ui}) \log (1 - \hat{y}_{ui}) \Big] ,
$$

dove $\mathcal{Y}^+$ è l'insieme delle interazioni osservate ($y_{ui} = 1$) e
$\mathcal{Y}^-$ un insieme di coppie non osservate, estratte in modo uniforme a
ogni iterazione e trattate come negative ($y_{ui} = 0$); negli esperimenti del
paper se ne estraggono quattro per ogni positiva. La valutazione segue il
protocollo *leave-one-out*: per ogni utente l'ultima interazione viene spostata
nel test e messa in classifica contro 100 oggetti non visti, scelti a caso. Le
metriche sono HR@10 e NDCG@10, su MovieLens 1M e Pinterest
{cite}`he2017neural`. Il protocollo di valutazione influisce sul risultato,
come spiega il paragrafo «Misurare una classifica».

Il cappello indica sempre una predizione, mentre la lettera sottostante cambia
con il compito; qui si segue la notazione dei paper d'origine: $\hat{r}_{ui}$
per un voto da prevedere (fattorizzazione), $\hat{y}_{ui}$ per una probabilità
di interazione (NCF) e $\hat{x}_{ui}$ per un punteggio di ranking (BPR), del
quale conta solo l'ordine e non il valore assoluto.

Il paper propone anche una variante, *NeuMF*, che unisce i due approcci in due
rami. Il primo è un ramo GMF, $\sigma\big(\mathbf{h}^\top (\mathbf{p}_u \odot
\mathbf{q}_i)\big)$, dove $\odot$ è il prodotto elemento per elemento; con
$\mathbf{h} = \mathbf{1}$ e l'identità al posto di $\sigma$ questo ramo
coincide esattamente con la fattorizzazione. Il secondo è un ramo MLP. Ciascun
ramo ha la propria coppia di tabelle di embedding, e i due si fondono
concatenando i rispettivi ultimi strati nascosti.

La separazione delle tabelle è una scelta che il paper stesso motiva:
condividerle costringerebbe i due rami ad avere embedding della stessa
dimensione, e secondo gli autori questo potrebbe limitare le prestazioni del
modello fuso. Con tabelle separate, a parità di $k$, NeuMF ha il doppio dei
parametri di embedding di una fattorizzazione. Il confronto fra i due modelli
non avviene quindi a parità di capacità, e questo rende ancora più netto il
risultato di Rendle, riportato fra poco.

In linea di principio l'MLP può approssimare con precisione arbitraria, su un
insieme compatto, qualunque interazione continua tra i fattori: lo garantisce
il teorema di approssimazione universale {cite}`hornik1991approximation`, nella
versione di Leshno et al. che copre le attivazioni illimitate come la ReLU
{cite}`leshno1993multilayer`. Approssimare, però, non vuol dire rappresentare
esattamente, e imparare quell'interazione da dati sparsi è un problema ancora
diverso.

`````

Nel 2019 due ricercatori del Politecnico di Milano e un collega dell'università
di Klagenfurt hanno provato a riprodurre i risultati di diciotto metodi neurali
per la raccomandazione, presentati alle conferenze principali
{cite}`dacrema2019are`. Solo sette si sono potuti riprodurre con uno sforzo
ragionevole, e sei di quei sette venivano spesso battuti da metodi molto più
semplici: i metodi basati sui vicini del filtraggio collaborativo classico,
oppure i cammini casuali sul grafo utenti-oggetti, che ricompare fra poco. I
cammini casuali si muovono sullo stesso grafo delle reti neurali su grafo, ma
non hanno parametri da imparare. Il settimo metodo superava gli approcci
semplici, ma non riusciva a battere in modo costante un metodo lineare
calibrato con cura.

Il lavoro ha vinto il premio per il miglior articolo lungo di RecSys 2019, la
conferenza del settore, e ha cambiato la domanda che si pone davanti a un
risultato nuovo: non più «funziona?», ma «funziona meglio di che cosa, e
calibrato da chi?».

L'anno successivo Steffen Rendle e colleghi hanno ripetuto il confronto
sull'NCF, sugli stessi banchi di prova del paper originale
{cite}`rendle2020neural`, e hanno ottenuto due risultati. Il primo è che il
vecchio prodotto scalare, calibrato con cura, batte la rete. Il secondo è che
per un MLP imparare a riprodurre un prodotto scalare è sorprendentemente
difficile, e richiede molta capacità e molti dati.

Il risultato non dice che le reti siano inutili, ma che [la maggiore libertà
della rete richiede più dati]{.pt-matita}. Il prodotto scalare contiene già
un'ipotesi sul problema: che il punteggio sia una somma di prodotti fra
componenti corrispondenti dei due embedding. Una rete messa al suo posto deve
ricostruire quell'ipotesi dai dati, e in una matrice quasi vuota i dati sono
pochi. Per questo un'ipotesi corretta, fornita al modello in partenza, vale più
di molti parametri aggiuntivi. Un'ipotesi di questo tipo è il *bias induttivo*
incontrato nella {doc}`sezione sull'apprendimento
multi-compito </DeepLearning/multi-compito>`.

Il prodotto scalare ha anche un vantaggio di costo computazionale, indipendente
dalla qualità dei consigli. Gli embedding degli oggetti non dipendono
dall'utente, quindi si calcolano una volta sola; per ogni utente basta poi
cercare gli oggetti con il prodotto scalare più alto. A eseguire questa ricerca
sono gli indici approssimati, strutture che tengono vicini gli embedding simili
e che quindi non devono scorrere tutto il catalogo. Una rete che riceve
utente e oggetto insieme deve invece essere valutata su ogni coppia: su un
catalogo da un milione di titoli, ad esempio, servono un milione di valutazioni
per ogni persona che apre l'app. Con cataloghi di queste dimensioni è il costo,
più della qualità, a decidere se il sistema è praticabile, e il paragrafo «Come
lo fa l'industria» mostra come i sistemi reali lo contengono.

Tutto questo vale per il filtraggio collaborativo puro, cioè per i modelli che
vedono soltanto gli identificativi di utente e oggetto. Accanto alle
interazioni ci possono essere altre informazioni, come l'ora, il dispositivo,
il prezzo o il genere, che prendono il nome di feature. Una rete che riceve
utente e oggetto insieme può usarle tutte. Un prodotto scalare, se i due
embedding si calcolano a partire dalle feature, può usare quelle che riguardano
soltanto l'utente (e il momento in cui apre l'app) o soltanto l'oggetto, ma non
quelle della coppia, ad esempio quante volte quel titolo è già stato proposto a
quell'utente. Per questo, nei sistemi industriali, sono spesso reti i modelli
che stabiliscono l'ordine finale dei titoli proposti.

## La matrice è un grafo

Esiste un secondo modo di estendere la fattorizzazione, che non aggiunge dati
ma sfrutta la struttura di quelli che ci sono. La matrice di interazione è
infatti il grafo bipartito utenti-oggetti con cui si è chiuso il {doc}`capitolo
sulle reti neurali su grafo </GraphNeuralNetwork/overview>`, con un arco per
ogni cella piena. Su quel grafo il compito diventa la **link prediction**, cioè
la previsione degli archi che mancano. Letta in questo modo, [la
raccomandazione può propagare l'informazione lungo gli archi, andando oltre il
singolo confronto fra due embedding]{.pt-matita}.

`````{tab} Elementare

La tabella utenti per film, invece di scriverla, si può disegnare. Metti tutti
gli utenti in una colonna di pallini a sinistra e tutti i film in una colonna a
destra, poi traccia una linea ogni volta che qualcuno ha visto qualcosa. Nel
{doc}`capitolo sulle reti neurali su grafo </GraphNeuralNetwork/overview>` i
pallini si chiamano *nodi* e le linee *archi*. Nel disegno non hai aggiunto
niente, e delle stelle hai tenuto solo il sì o il no: per il resto è lo stesso
dato, rappresentato in un altro modo. Ora si vede una cosa che nella tabella
restava nascosta: raccomandare vuol dire indovinare le linee che ancora non ci
sono.

Sul disegno si vede anche che la fattorizzazione non guarda lontano. La scheda
di ciascuno riassume le linee che partono dal suo pallino, e per giudicare una
coppia si confrontano le due schede. Non è poco, perché sono proprio le schede
a permettere di confrontare due persone che non hanno film in comune, ma lo
sguardo arriva a un passo solo di distanza.

Il metodo dei vicini, seguito sul disegno, fa tre passi: da te ai film che hai
visto, da quei film alle persone che li hanno visti (i tuoi vicini), e da loro
ai film che hanno visto loro e tu no. Non c'è ragione di fermarsi lì. Un film
può interessarti anche se piace a persone che somigliano a loro volta a chi
somiglia a te, e per scoprire un legame di questo tipo bisogna camminare più a
lungo. Sul disegno questo segnale lontano si raccoglie camminando; la tabella
contiene gli stessi legami, ma lì i passi non si vedono.

Questo modo di camminare si chiama **propagazione**. Ogni pallino ha la sua
scheda di numeri, e a ogni passo la sostituisce con una somma delle schede dei
pallini a cui è collegato. Le schede non entrano nella somma tutte con lo
stesso peso: chi ha visto mezzo catalogo conta poco per ciascuno dei film che
ha visto, e un film visto da tutti conta poco per ciascuno dei suoi spettatori.
Dopo tre o quattro passi ogni scheda contiene anche notizie che arrivano da
lontano.

Il modello del 2020 che esegue la propagazione nel modo più semplice si chiama
**LightGCN**, e non fa nient'altro. Sopra non c'è nessuna rete neurale: c'è
solo il cammino, ripetuto qualche volta, e alla fine si fa la media delle
schede ottenute a ogni passo. Gli unici numeri da imparare sono quelli delle
schede di partenza. LightGCN è nato per sottrazione: i suoi autori hanno preso
un modello a grafo più elaborato e gli hanno tolto alcuni pezzi, scoprendo che
il modello così ridotto funzionava meglio di quello da cui erano partiti.

`````

`````{tab} Superiore

Consideriamo la matrice di interazione $\mathbf{R} \in \{0,1\}^{n \times m}$,
qui binaria e non più a stelle, dove $n$ è il numero degli utenti e $m$ quello
degli oggetti (le stesse lettere della {numref}`fig-matrix-factorization`). A
meno di riscriverla in forma simmetrica, questa matrice è la matrice di
adiacenza di un grafo bipartito utente-oggetto:

$$
\mathbf{A} = \begin{pmatrix} \mathbf{0} & \mathbf{R} \\ \mathbf{R}^\top & \mathbf{0} \end{pmatrix} .
$$

Su un grafo l'informazione si può propagare, e la propagazione è il
{doc}`message passing </GraphNeuralNetwork/message-passing>` del capitolo sulle
reti neurali su grafo. Nella forma più semplice, l'embedding di un utente al
passo $\ell+1$ è una somma pesata degli embedding degli oggetti con cui
l'utente ha interagito, e lo stesso vale, simmetricamente, per gli oggetti:

$$
\mathbf{e}_u^{(\ell+1)} = \sum_{i \in \mathcal{N}(u)}
\frac{1}{\sqrt{|\mathcal{N}(u)|\,|\mathcal{N}(i)|}}\; \mathbf{e}_i^{(\ell)},
\qquad
\mathbf{e}_i^{(\ell+1)} = \sum_{u \in \mathcal{N}(i)}
\frac{1}{\sqrt{|\mathcal{N}(i)|\,|\mathcal{N}(u)|}}\; \mathbf{e}_u^{(\ell)} .
$$

Il peso è la stessa normalizzazione simmetrica dei gradi vista per la GCN; non
è una media, perché i coefficienti non sommano a uno. C'è una differenza: la
GCN del capitolo sui grafi normalizza $\tilde{\mathbf{A}} = \mathbf{A} +
\mathbf{I}$, cioè la matrice con i cappi, mentre qui la somma corre sui soli
$\mathcal{N}(u)$, senza cappio. LightGCN scarta le *self-connection* per una
scelta dichiarata, e mostra che la combinazione finale degli strati, che
include lo strato $0$, ne riproduce già l'effetto. Per il resto
l'interpretazione è la stessa: un utente che ha visto tutto, o un film visto da
tutti, conta meno in ciascuno dei suoi archi. Impilando $L$ strati si raccoglie
segnale fino a $L$ salti di distanza.

L'idea circola dal 2017, quando GC-MC formulò il completamento della matrice
come una convoluzione sul grafo bipartito {cite}`vandenberg2017graph`. La tappa
di riferimento è **NGCF** {cite}`wang2019neural`, che ricalca la GCN completa,
con trasformazione lineare, non linearità e propagazione, e vi aggiunge un
termine d'interazione, il prodotto elemento per elemento fra l'embedding del
nodo e quello del vicino. **LightGCN** tiene solo la propagazione e toglie
tutto il resto {cite}`he2020lightgcn`. In forma matriciale la propagazione si
scrive

$$
\mathbf{E}^{(\ell+1)} = \mathbf{D}^{-1/2}\, \mathbf{A}\, \mathbf{D}^{-1/2}\,
\mathbf{E}^{(\ell)} ,
$$

dove $\mathbf{D}$ è la matrice diagonale dei gradi ed $\mathbf{E}^{(0)}$ la
tabella degli embedding iniziali, con una riga per nodo: per un utente la riga
è il $\mathbf{p}_u$ della fattorizzazione, per un oggetto il $\mathbf{q}_i$.
Questa tabella è l'unico parametro da imparare. Gli strati si combinano con
pesi uniformi, $\mathbf{e}_u = \sum_{\ell=0}^{L} \frac{1}{L+1}
\mathbf{e}_u^{(\ell)}$; il punteggio è il prodotto scalare $\mathbf{e}_u^\top
\mathbf{e}_i$, e l'addestramento usa la perdita BPR, definita nel paragrafo su
BPR. Un passaggio completo richiede un tempo $O(L\,|\mathcal{E}|\,k)$, dove
$|\mathcal{E}|$ è il numero di interazioni e $k$ la dimensione degli embedding.

Il limite di LightGCN è quello di ogni modello a propagazione, l'oversmoothing
descritto nella {doc}`sezione su GraphSAGE, GAT e
applicazioni </GraphNeuralNetwork/architetture-applicazioni>`: con molti strati
gli embedding finiscono per somigliarsi tutti. Il paper presenta la
combinazione degli strati, che include lo strato $0$, anche come rimedio a
questo limite. LightGCN è molto più semplice di NGCF e funziona meglio, con un
miglioramento relativo medio di circa il 16% a parità di protocollo
sperimentale. Il termine di paragone di quel 16%, però, è un altro metodo a
grafo. Sulla fattorizzazione di matrici il paper dichiara un vantaggio ampio,
ma per i numeri rimanda al lavoro su NGCF, e non la ritara: ciò che i suoi
esperimenti documentano è che togliendo componenti a NGCF si ottiene un modello
migliore. Il punteggio, del resto, resta il prodotto scalare della
fattorizzazione di matrici, e a cambiare sono gli embedding che vi entrano.

`````

La storia di LightGCN somiglia a quella dell'NCF, ma le due non hanno lo stesso
valore come prova. Nel caso dell'NCF, a riesaminare il metodo sono
state persone diverse da quelle che lo avevano proposto: hanno ritarato con
cura i metodi di confronto e hanno ripetuto gli esperimenti. Nel caso di
LightGCN, invece, a presentare la vittoria su NGCF sono gli autori stessi, come
fa chiunque pubblichi, e per questo la prova, da sola, pesa meno.

Le due storie vanno comunque nella stessa direzione. L'NCF mette una rete al
posto del prodotto scalare e, secondo chi l'ha riesaminato, non ottiene alcun
miglioramento; LightGCN toglie la rete, tiene solo la propagazione e batte il
modello più complicato da cui è stato ricavato. La propagazione sul grafo
fornisce al modello un'ipotesi in più: *chi ha interagito con cose simili alle
tue è informativo anche a più di un salto di distanza*. La vittoria di LightGCN
su NGCF, però, non dimostra che quest'ipotesi valga più di una fattorizzazione
ben calibrata, e un riesame indipendente non lo conferma in generale.

Quel riesame è di Anelli e colleghi, che hanno ripetuto gli esperimenti di sei
modelli a grafo e li hanno confrontati con metodi classici ben calibrati
{cite}`anelli2023challenging`. Su alcuni dataset i cammini casuali, i metodi
basati sulla somiglianza fra utenti e un modello lineare battono NGCF e
LightGCN; su altri il primo posto resta a un modello a grafo. L'esito dipende
dalla struttura dei dati.

Il grafo offre anche una risposta parziale alla partenza a freddo, il limite
contro cui il filtraggio collaborativo si arresta. Nella matrice un film appena
uscito è una colonna vuota, e da una colonna vuota non si può ricavare niente.
In un grafo eterogeneo, cioè con più tipi di nodi e di archi, come i
{doc}`grafi di conoscenza </GraphNeuralNetwork/knowledge-graph>` del capitolo
sulle reti su grafo, si possono aggiungere, ad esempio, nodi per il regista, il
genere o gli attori. Il film nuovo non ha ancora archi verso gli utenti, ma ne
ha verso questi nodi, e la propagazione gli porta l'informazione dei film
collegati agli stessi nodi. In questo modo il film si presenta al sistema con
un embedding sensato prima ancora che qualcuno lo guardi.

Questa è la strada dei modelli che uniscono in un solo grafo le interazioni e
un grafo di conoscenza sugli oggetti, come KGAT {cite}`wang2019kgat`, il cui
paper misura però il guadagno sugli utenti con poche interazioni, non sugli
oggetti nuovi. NGCF e LightGCN usano il solo grafo utente-oggetto, e per un
film senza archi non hanno nulla da propagare.

Leggere la raccomandazione come *link prediction* rende disponibili tutti gli
strumenti delle reti su grafo. Il caso più noto in produzione, PinSage
{cite}`ying2018graph`, è descritto nella sezione su {doc}`GraphSAGE, GAT e
applicazioni </GraphNeuralNetwork/architetture-applicazioni>`, insieme al
campionamento dei vicini che lo rende praticabile su scala web; lì il grafo
bipartito è fatto di immagini e bacheche, ma il meccanismo è lo stesso. Questa
lettura, però, non è *la definizione* del problema: un grafo di interazioni non
tiene conto dell'ordine nel tempo, e nei sistemi in produzione la scelta dei
candidati resta organizzata intorno al prodotto scalare fra due embedding.

## Imparare a ordinare: BPR

Con il feedback implicito cambia il compito. Quando non ci sono voti, ma solo
la traccia dei titoli guardati, non c'è nessun numero da prevedere: ci sono
l'elenco di ciò che hai guardato e l'enorme insieme di ciò che non hai
guardato. Come si è visto nella {doc}`panoramica <overview>`, questo secondo
insieme non è un elenco di bocciature. La **Bayesian Personalized Ranking**
(BPR) tiene conto di questa asimmetria: rinuncia a prevedere valori e impara
direttamente a *ordinare* {cite}`rendle2009bpr`.

Delle tre parole del nome, la più importante è l'ultima, *ranking*, cioè
classifica. *Personalized* indica che la classifica è diversa per ogni persona.
*Bayesian* indica che il criterio è una stima di massimo a posteriori (MAP),
con un prior gaussiano centrato in zero sui parametri, da cui discende un
termine di regolarizzazione $L_2$. La stessa interpretazione vale per la
regolarizzazione della fattorizzazione, che a meno di costanti è anch'essa il
logaritmo di un prior gaussiano cambiato di segno. L'aspetto bayesiano si ferma
qui: BPR non calcola la distribuzione a posteriori, ma ne cerca solo il
massimo.

`````{tab} Elementare

Devi sistemare la vetrina di una libreria per un cliente abituale. Non conosci
i suoi voti, ma sai che cosa ha comprato. La regola di BPR è tutta qui: *ciò
che ha scelto deve stare più in alto di ciò che ha ignorato*. A ogni passo
peschi una coppia di libri, uno che il cliente ha comprato e uno a caso fra i
mille che non ha mai toccato, e controlli la tua vetrina. Se il libro comprato
sta già ben sopra l'altro, va bene così, e la correzione è quasi nulla; se sta
sotto, sistemi la vetrina spostandolo più in alto. Ripetuto milioni di volte,
questo gioco di confronti a coppie produce una classifica personale senza che
nessuno abbia mai dato un voto. Non serve stabilire *quanto* gli piaccia
ciascun libro: serve solo che l'ordine sia giusto.

Può capitare che il libro pescato a caso sia uno che al cliente sarebbe
piaciuto, e che non ha comprato solo perché non l'ha mai visto: in quel momento
lo stai spingendo giù per sbaglio. Un libro che il cliente ha già comprato non
finisce mai fra gli ignorati, perché lo si riconosce; un libro che gli sarebbe
piaciuto e che non ha mai visto può finirci, e non c'è modo di accorgersene.

Il gioco funziona lo stesso, per due motivi. Il primo è che questo errore
capita di rado, perché dei mille libri ignorati quelli che al cliente sarebbero
piaciuti sono pochi. Il secondo motivo, il più importante, è che ogni singolo
confronto sposta la vetrina di pochissimo: dopo milioni di confronti resta
impressa la regolarità, non l'errore di un confronto isolato. Per questo il
metodo ha bisogno di moltissimi confronti approssimativi, e non di pochi
giudizi precisi.

A un certo punto il gioco smette di insegnare. Quando la vetrina è quasi in
ordine, i libri pescati a caso stanno quasi sempre già sotto quelli comprati, e
da un confronto già vinto non si impara niente. Da quel momento i confronti
vanno scelti, non pescati a caso.

`````

`````{tab} Superiore

Sia $\hat{x}_{ui}$ il punteggio che un modello qualunque assegna alla coppia
$(u,i)$. Nel paper il modello è una fattorizzazione ridotta al solo prodotto
scalare, $\hat{x}_{ui} = \mathbf{p}_u^\top \mathbf{q}_i$, senza nessuno dei tre
termini additivi della fattorizzazione con i bias. Due di questi termini
spariscono da soli: BPR confronta sempre due oggetti *dello stesso* utente, e
nella differenza $\mu$ e $b_u$ si elidono. Il bias dell'oggetto, invece, non si
elide e lascia il termine $b_v - b_w$; nel paper questo termine non compare.

Il paper non discute questa assenza, ma la si può interpretare in modo
naturale: il bias dell'oggetto è la stessa quantità per tutti gli utenti, cioè
la parte *non* personalizzata dell'ordinamento, estranea alla P di
*Personalized*. Reintrodurlo è legittimo, e varie implementazioni lo fanno. In
tal caso, per un utente senza storia, la classifica si riduce all'ordine dei
bias, vicino a quello della popolarità: non è personalizzata, ma quando di
quell'utente non si sa nulla è difficile proporre di meglio.

BPR costruisce triple $(u, v, w)$, formate da un utente $u$, da un oggetto $v$
con cui l'utente ha interagito e da un oggetto $w$ campionato fra quelli che
non ha mai toccato. La loss richiede che $v$ superi $w$:

$$
\mathcal{L}_{\text{BPR}} \;=\;
-\sum_{(u,v,w)} \log \sigma\big(\hat{x}_{uv} - \hat{x}_{uw}\big)
\;+\; \lambda\,\lVert\theta\rVert^2 ,
$$

dove $\sigma$ è la sigmoide e $\theta$ raccoglie tutti i parametri del modello.
La loss ha un'interpretazione probabilistica. Il termine $\sigma(\hat{x}_{uv} -
\hat{x}_{uw})$ è la probabilità, secondo il modello, che $u$ preferisca $v$ a
$w$, e il primo termine della loss è la log-verosimiglianza negativa di aver
ordinato bene tutte le coppie, supposte indipendenti fra loro; senza questa
ipotesi il prodotto delle sigmoidi non sarebbe una verosimiglianza. Il termine
$\lambda\,\lVert\theta\rVert^2$ è, a meno di costanti, il logaritmo cambiato di
segno del prior gaussiano della stima MAP. Si noti che nel primo termine conta
solo la *differenza* dei punteggi, non il loro valore assoluto.

Il legame con le metriche è diretto. Per l'utente $u$, l'AUC è la frazione di
coppie (positivo, non osservato) messe nell'ordine giusto,

$$
\mathrm{AUC}_u = \frac{1}{|\mathcal{P}_u|\,|\mathcal{I}\setminus\mathcal{P}_u|}
\sum_{v \in \mathcal{P}_u} \sum_{w \notin \mathcal{P}_u}
\mathbb{1}\big[\hat{x}_{uv} > \hat{x}_{uw}\big] ,
$$

dove $\mathcal{P}_u$ è l'insieme degli oggetti con cui $u$ ha interagito. BPR
sostituisce l'indicatore, che non è derivabile, con $\log \sigma(\hat{x}_{uv} -
\hat{x}_{uw})$, che lo è. Il gradiente di una tripla rispetto a un parametro
$\theta$ vale $-\sigma\big(-(\hat{x}_{uv} - \hat{x}_{uw})\big)\,
\partial(\hat{x}_{uv} - \hat{x}_{uw})/\partial\theta$, e dunque ogni coppia
pesa tanto più quanto peggio è ordinata: le coppie già ben ordinate con un
margine ampio danno un contributo quasi nullo, mentre quelle invertite danno un
contributo forte.

Gli oggetti non osservati, però, non sono veri negativi. Un oggetto mai visto
può piacere, e BPR lo tratta come meno preferito senza poter sapere se lo sia
davvero; è il problema dell'apprendimento *positive-unlabeled*. Il metodo si
basa sul fatto che gli oggetti graditi a un utente sono una piccola parte del
catalogo, e quindi un $w$ estratto a caso è quasi sempre meno gradito. Inoltre
BPR ottimizza l'ordine sull'intero catalogo, mentre le metriche del paragrafo
«Misurare una classifica» premiano solo le prime $k$ posizioni. In pratica i
negativi $w$ si campionano a caso a ogni passo, con un'avvertenza: quando il
modello è già ben addestrato, i negativi «facili» danno un gradiente quasi
nullo, e la scelta mirata dei negativi difficili diventa una parte sostanziale
del lavoro.

`````

```{figure} ../figures/vetrina-si-ordina.svg
:name: fig-vetrina-si-ordina
:alt: "Una vetrina di dieci libri in colonna, dal posto 1 al posto 10. I quattro che il cliente ha comprato partono sparsi, tre dei quali nella metà bassa. A ogni confronto si pesca una coppia formata da un libro comprato e da uno ignorato: se il comprato sta già sopra la spinta è quasi nulla e la vetrina non si muove, se sta sotto sale di uno o più posti e l'ignorato scende. Al quarto confronto l'ignorato pescato è un libro che al cliente sarebbe piaciuto: scende di un posto per sbaglio e al confronto dopo è già risalito. Dopo ottanta confronti i quattro comprati sono i primi quattro, e la loss media è scesa da 1,17 a 0,05."
:width: 95%

Ottanta confronti a coppie su una vetrina di dieci libri: l'animazione mostra
uno per uno i primi dieci confronti, poi passa direttamente al risultato. Ogni
confronto pesca un libro comprato e uno ignorato. Se il libro comprato sta già
sopra, la spinta è quasi nulla e la vetrina resta ferma; se sta sotto, il libro
risale di uno o più posti. A un certo punto il libro ignorato che viene pescato
è il libro $E$ del disegno, che a quel cliente sarebbe piaciuto davvero: scende
di un posto per sbaglio, e al confronto successivo è già risalito. Alla fine i
quattro libri comprati occupano i primi quattro posti, e nessuno ha mai dato un
voto.
```

In PyTorch il primo termine della loss di BPR occupa una riga,
`-F.logsigmoid(x_uv - x_uw).mean()`, con la media al posto della somma, ed è
quello che muove la vetrina della {numref}`fig-vetrina-si-ordina`. Il programma
completo usa un feedback implicito simulato, in cui ogni utente ha guardato
dieci film, due dei quali vengono nascosti per la valutazione. Su questi dati
confronta BPR con la classifica per popolarità del {doc}`filtraggio
collaborativo <filtraggio-collaborativo>`, e per ciascuno dei due misura quale
frazione dei titoli nascosti finisce fra i primi dieci della lista: è la
recall@10 definita nel paragrafo «Misurare una classifica».

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
n_utenti, n_film = 300, 200
P_vero, Q_vero = torch.randn(n_utenti, 4), torch.randn(n_film, 4)

# feedback implicito finto: ogni utente guarda i suoi 10 film preferiti
# (scelti con un po' di rumore), e due dei dieci, presi a caso, si nascondono
affinita = P_vero @ Q_vero.T + 0.5 * torch.randn(n_utenti, n_film)
visti = affinita.topk(10, dim=1).indices
visti = visti.gather(1, torch.rand(n_utenti, 10).argsort(dim=1))  # mescolati
nascosti, noti = visti[:, :2], visti[:, 2:]
noto = torch.zeros(n_utenti, n_film, dtype=torch.bool)
noto[torch.arange(n_utenti)[:, None], noti] = True

P = torch.nn.Parameter(0.1 * torch.randn(n_utenti, 8))
Q = torch.nn.Parameter(0.1 * torch.randn(n_film, 8))
ottim = torch.optim.Adam([P, Q], lr=0.02)
u = torch.arange(n_utenti).repeat_interleave(noti.shape[1])  # le coppie note
v = noti.reshape(-1)                                         # (u[j], v[j])

for epoca in range(200):
    w = torch.randint(0, n_film, v.shape)     # un negativo a caso per coppia
    ok = ~noto[u, w]                          # scarta i positivi pescati
    x_uv = (P[u[ok]] * Q[v[ok]]).sum(dim=1)
    x_uw = (P[u[ok]] * Q[w[ok]]).sum(dim=1)
    loss = -F.logsigmoid(x_uv - x_uw).mean()  # la loss di BPR
    ottim.zero_grad()
    loss.backward()
    ottim.step()
    if (epoca + 1) % 50 == 0:
        print(f"epoca {epoca + 1:3d} · loss BPR {loss.item():.3f}")

def recall_10(punteggi):
    punteggi = punteggi.masked_fill(noto, -float("inf"))  # esclusi i noti
    primi = punteggi.topk(10, dim=1).indices
    presi = (primi[:, :, None] == nascosti[:, None, :]).any(dim=1)
    return presi.float().mean().item()

with torch.no_grad():
    popolarita = noto.sum(dim=0).float().expand(n_utenti, -1)
    print(f"recall@10 · BPR {recall_10(P @ Q.T):.3f}"
          f" · solo i titoli popolari {recall_10(popolarita):.3f}")
```

```text
epoca  50 · loss BPR 0.130
epoca 100 · loss BPR 0.055
epoca 150 · loss BPR 0.039
epoca 200 · loss BPR 0.025
recall@10 · BPR 0.738 · solo i titoli popolari 0.227
```

[Senza un solo voto, BPR rimette fra i primi dieci quasi tre titoli nascosti su
quattro]{.pt-matita}, più di tre volte quelli che ritrova la classifica per
popolarità.

Il meccanismo è quello della vetrina. La riga della loss guarda di quanto il
libro comprato sta sopra quello ignorato, e trasforma questo margine in una
spinta. Se il libro comprato sta già molto sopra, la spinta è quasi zero e la
vetrina non si muove; se sta sotto, la spinta è tanto più forte quanto più il
libro sta in basso, fino a un massimo che non supera.

`F.logsigmoid` esegue in un solo passaggio due operazioni, la sigmoide e il
logaritmo, già incontrato nella {doc}`sezione di
analisi </Matematica/analisi-ottimizzazione>`. Il motivo è che le due
operazioni, eseguite separatamente in `float32` (il formato che PyTorch usa per
i numeri con la virgola, se non gliene si chiede un altro), producono valori
non validi quando il margine è molto negativo. Ecco il confronto su tre
margini, uno disastroso, uno nullo e uno buono, con il valore della loss nella
prima riga e la sua derivata nella seconda:

```python
import torch
import torch.nn.functional as F
margine = torch.tensor([-100.0, 0.0, 5.0], requires_grad=True)
a_mano = -torch.log(torch.sigmoid(margine))   # due conti separati
insieme = -F.logsigmoid(margine)              # un conto solo
print(a_mano.detach(), insieme.detach())
print(torch.autograd.grad(a_mano.sum(), margine)[0],
      torch.autograd.grad(insieme.sum(), margine)[0])
```

```text
tensor([   inf, 0.6931, 0.0067]) tensor([1.0000e+02, 6.9315e-01, 6.7153e-03])
tensor([    nan, -0.5000, -0.0067]) tensor([-1.0000, -0.5000, -0.0067])
```

`````{tab} Elementare

Il primo calcolo, la sigmoide, porta il margine fra zero e uno, così che lo si
possa leggere come una probabilità: «quanto il modello è convinto di aver messo
i due libri nell'ordine giusto». Il secondo calcolo, il logaritmo con il segno
cambiato, trasforma quella probabilità in un errore, che vale zero quando la
probabilità è uno e diventa sempre più grande quando la probabilità si avvicina
a zero.

Eseguiti uno dopo l'altro, i due calcoli si inceppano. Se il libro comprato sta
cento punti sotto quello ignorato, la sigmoide dovrebbe dare un numero con
quarantatré zeri dopo la virgola. Per arrivarci, però, il computer deve passare
per un numero enorme, di quarantaquattro cifre, che il formato di PyTorch non
riesce a rappresentare: lo scrive come infinito, e la sigmoide dà zero. Il
logaritmo di zero è infinito, e la spinta che dovrebbe correggere la vetrina
diventa `nan`, che sta per *not a number*: da quel momento l'addestramento è
compromesso.

Eseguiti insieme, i due calcoli si semplificano prima di arrivare a quel numero
minuscolo, e l'errore vale $100$, cioè i cento punti di svantaggio da cui si
era partiti, con una spinta piena a correggerlo. Per i margini normali, zero o
cinque punti, le due strade danno lo stesso numero.

`````

`````{tab} Superiore

Posto $z = \hat{x}_{uv} - \hat{x}_{uw}$, il termine della loss è
$-\log\sigma(z) = \log(1 + e^{-z}) = \mathrm{softplus}(-z)$, e si può calcolare
come $-\min(z, 0) + \log(1 + e^{-|z|})$, un'espressione che non forma mai un
esponenziale maggiore di uno. Per $z \ll 0$ il termine vale $\approx -z$ (qui
$100$), e la derivata $-\sigma(-z)$ resta compresa fra $-1$ e $0$.

Con le due operazioni separate, in `float32`, $\sigma(z) = 1/(1 + e^{-z})$
diventa esattamente zero non appena $e^{-z}$ supera il massimo valore
rappresentabile, circa $3{,}4 \cdot 10^{38}$, cioè per $z \lesssim -88{,}7$. Ne
segue che il logaritmo dà $-\infty$ e la loss $+\infty$, mentre la derivata
calcolata con la regola della catena, $-\sigma'(z)/\sigma(z)$, è una forma
$0/0$ (nei calcoli di PyTorch, $0 \cdot \infty$) che produce `nan`. Un solo
`nan` nel gradiente basta a contaminare i parametri che quel gradiente aggiorna
e, attraverso questi, tutti gli altri.

`````

## Misurare una classifica

Se il compito è ordinare, cambia anche il modo di misurare il risultato:
l'errore sul voto non è definito, perché i voti non ci sono. Le metriche più
usate valutano i primi $k$ suggerimenti (di solito $k = 10$ o $20$), cioè la
parte della lista che l'utente vede; l'AUC, che BPR approssima, considera
invece l'ordine dell'intero catalogo.

Prima di scegliere la metrica, però, [bisogna decidere su che cosa si
misura]{.pt-matita}. Nessuno può dire se ti sarebbe piaciuto un titolo che non
hai mai visto, e quindi si ricorre a una simulazione. Si prende la storia di un
utente, se ne nasconde una parte, si addestra il modello su ciò che resta e
infine si conta quanti dei titoli nascosti il modello rimette in cima alla
lista. I titoli nascosti fanno da riferimento: sono interazioni che sappiamo
avvenute, e che il modello non ha visto perché le abbiamo tolte noi.

Il riferimento è comunque imperfetto, per le ragioni discusse nella
{doc}`panoramica <overview>`: aver guardato un titolo non equivale ad averlo
gradito, e un titolo buono che l'utente non ha mai incontrato, se il modello lo
propone, viene contato come un errore.

`````{tab} Elementare

I titoli nascosti sono 6, il sistema ne mostra 10, e 3 di quei 10 stanno fra i
nascosti. La precision@10 (la chiocciola si legge «sui primi dieci») è la
frazione di consigli azzeccati: $3/10 = 0{,}3$. La recall@10 misura invece
quanti dei 6 titoli nascosti il sistema ha ritrovato: $3/6 = 0{,}5$. Le due
metriche tendono a variare in direzioni opposte, perché dare consigli a raffica
alza la recall e fa crollare la precision.

C'è però un aspetto che entrambe ignorano: *dove* si trovano i titoli
azzeccati. Un successo al primo posto vale più di uno al decimo, perché al
decimo posto forse non arrivi mai. La NDCG è la metrica che tiene conto della
posizione: premia le classifiche che mettono i titoli giusti in cima, come un
giornale che sceglie bene la prima pagina.

In cifre, un titolo giusto vale $1$ al primo posto, poi $0{,}63$, $0{,}50$,
$0{,}43$, $0{,}39$, $0{,}36$, $0{,}33$ scendendo fino al settimo, e $0{,}29$ al
decimo. Questi numeri seguono una regola che si può dire senza formule. Si
prende il numero del posto, gli si aggiunge uno, e si conta quante volte
bisogna raddoppiare 1 per arrivare al risultato; il titolo vale uno diviso
questo numero di raddoppi. Per il primo posto si arriva a 2 con un raddoppio, e
il titolo vale $1$; per il terzo si arriva a 4 con due raddoppi, e il titolo
vale metà; per il settimo si arriva a 8 con tre raddoppi, e vale un terzo; per
il quindicesimo si arriva a 16 con quattro, e vale un quarto.

Per i posti intermedi il numero di raddoppi non è intero, e il valore non è una
frazione semplice: per il secondo posto si arriva a 3 con poco più di un
raddoppio e mezzo, e il titolo vale $0{,}63$. Il valore di un titolo diminuisce
sempre più lentamente man mano che si scende: fra il primo e il secondo posto
la differenza ($0{,}37$) è maggiore che fra il quinto e il decimo ($0{,}10$).

I punti dei titoli azzeccati si sommano, e la somma si divide per il punteggio
della classifica perfetta, quella che avrebbe messo tutti i titoli giusti in
testa. In questo modo il risultato sta fra $0$ e $1$ ed è confrontabile fra
persone diverse; senza la divisione, chi ha sei titoli nascosti raccoglierebbe
più punti di chi ne ha due, solo perché ne ha di più.

Completiamo ora l'esempio di prima. Se i 3 titoli azzeccati stanno ai posti 1,
4 e 7, valgono $1 + 0{,}43 + 0{,}33 = 1{,}76$. La classifica perfetta avrebbe
messo tutti e 6 i titoli nascosti in cima, dal primo al sesto posto, e avrebbe
raccolto i sei valori più alti, che sommano a $3{,}3$. La NDCG@10 è quindi
$1{,}76 / 3{,}3 = 0{,}53$.

I titoli si possono nascondere in più modi, e i modi non sono equivalenti.
Togliere a caso un pezzo di storia è comodo, ma falsa la prova: il modello si
addestra anche su cose successe *dopo* quelle su cui viene interrogato, mentre
nella realtà il futuro non è disponibile. Nascondere l'ultima cosa che ciascuno
ha guardato è più corretto. Tagliare tutte le storie a una data è il modo più
severo, e l'unico che somiglia alla situazione reale, perché fa comparire anche
chi a quella data era appena arrivato, cioè le persone su cui si sbaglia di
più. Cambiando il modo di nascondere, la classifica dei metodi può ribaltarsi.

C'è poi una seconda decisione, che passa facilmente inosservata: fra quanti
titoli deve farsi largo quello nascosto. Superarne cento presi a caso è molto
più facile che superarne un milione, eppure i due risultati portano lo stesso
nome. Misurare su cento titoli gonfia il punteggio, e non allo stesso modo per
tutti: anche qui l'ordine fra due sistemi può rovesciarsi.

`````

`````{tab} Superiore

Siano $\mathrm{Ril}_u$ l'insieme degli oggetti rilevanti per $u$ (nel test, le
interazioni nascoste) e $\mathrm{Top}_k(u)$ l'insieme dei primi $k$ oggetti
raccomandati; qui $k$ indica il taglio della lista, e non il numero di fattori
latenti della fattorizzazione di matrici. Le due metriche si definiscono così:

$$
\text{precision@}k = \frac{\lvert \mathrm{Ril}_u \cap \mathrm{Top}_k(u)\rvert}{k},
\qquad
\text{recall@}k = \frac{\lvert \mathrm{Ril}_u \cap \mathrm{Top}_k(u)\rvert}{\lvert \mathrm{Ril}_u \rvert}.
$$

Per pesare le posizioni si usa la *Discounted Cumulative Gain*:

$$
\mathrm{DCG@}k \;=\; \sum_{j=1}^{k} \frac{\mathrm{rel}_j}{\log_2(j+1)},
\qquad
\mathrm{NDCG@}k \;=\; \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k} \in [0,1],
$$

dove $\mathrm{rel}_j$ è la rilevanza dell'oggetto in posizione $j$ e
$\mathrm{IDCG@}k$ è la DCG della classifica ideale, che normalizza il punteggio
fra utenti con numeri diversi di oggetti rilevanti. Qui la rilevanza è binaria;
per la rilevanza graduata la convenzione prevalente nell’*information
retrieval* mette $2^{\mathrm{rel}_j} - 1$ al numeratore, e le due forme
coincidono solo nel caso binario. Lo sconto logaritmico penalizza in modo
graduale: la posizione 2 vale $1/\log_2 3 \approx 0{,}63$ della posizione 1.

Quando il test contiene un solo oggetto rilevante per utente, come nel
protocollo *leave-one-out* con cui è valutato NCF, la recall@k si riduce alla
*hit rate* HR@k, ed è con questo nome che la si trova nei paper. La metrica
naturale diventa allora la MRR (*mean reciprocal rank*),
$\frac{1}{|\mathcal{U}|}\sum_u 1/\mathrm{rank}_u$, cioè la media dell'inverso
della posizione in cui è finito l'unico oggetto giusto.

A metà strada fra la precision e la NDCG si colloca l’*average precision*
della {doc}`sezione sulle metriche </MachineLearning/metriche>`, qui troncata
al taglio $k$:

$$
\mathrm{AP@}k = \frac{1}{\min(|\mathrm{Ril}_u|, k)}\sum_{j=1}^{k}
\text{precision@}j \cdot \mathrm{rel}_j ,
$$

cioè la somma delle precision misurate nelle posizioni in cui cade un oggetto
rilevante, divisa per il numero di oggetti rilevanti che potevano stare nei
primi $k$; un oggetto rilevante rimasto fuori conta come una precision nulla.
Mediata sugli utenti, diventa la MAP@$k$. Anch'essa premia i successi in cima
alla lista, con uno sconto implicito diverso da quello logaritmico della NDCG.
Il denominatore cambia fra le implementazioni, e per questo va dichiarato: può
essere $|\mathrm{Ril}_u|$, $\min(|\mathrm{Ril}_u|,k)$, oppure il numero di
oggetti rilevanti trovati, che dà la media sulle sole posizioni colpite e non
penalizza chi ne trova pochi. Con un solo oggetto rilevante l'AP@$k$ si riduce
al reciproco del rango, $1/\mathrm{rank}_u$ (zero se l'oggetto è fuori dai
primi $k$), e la NDCG@$k$ a $1/\log_2(\mathrm{rank}_u+1)$.

Tutte queste metriche si massimizzano, al contrario dell'RMSE della
{doc}`panoramica <overview>`, che si minimizza, e si mediano sugli utenti.
Ereditano anche il difetto della valutazione offline: misurano il recupero di
interazioni passate, avvenute fra i titoli che il vecchio sistema mostrava, e
non il gradimento futuro.

Resta da stabilire come si nascondono le interazioni. L'espressione «nascondere
una parte delle interazioni» lascia aperta una decisione, e le opzioni in uso
sono tre, con costi diversi. Lo *split casuale sulle interazioni* è comodo, ed
è la scelta prevalente in letteratura, ma mette nell'addestramento interazioni
successive a quelle di test, cioè addestra il modello su un futuro che al
momento della predizione non esisteva {cite}`ji2023critical`: è una fuga di
informazione. Il *leave-one-out* sull'ultima interazione di ciascun utente
rispetta la cronologia del singolo utente, ma non quella globale, perché il
modello vede comunque il futuro degli altri utenti. Il *taglio a un istante
globale* è l'unico che riproduce la situazione di produzione, ed è di gran
lunga il più severo, perché fa emergere gli utenti che al momento della
predizione non avevano ancora una storia. La differenza fra le tre opzioni non
tocca soltanto il livello delle metriche, ma anche l'ordine fra i metodi: al
variare del futuro che trapela nell'addestramento la graduatoria può
rovesciarsi, e non c'è modo di prevedere a vantaggio di quale metodo.

La seconda decisione, spesso taciuta, riguarda il numero di candidati, e porta
alla stessa conclusione. La precision, la recall e la NDCG, così definite,
presuppongono che si ordini l'intero catalogo degli oggetti con cui l'utente
non ha interagito, e ordinarlo tutto è oneroso. Molti lavori, perciò, mettono
in classifica l'oggetto di test contro poche decine o centinaia di negativi
campionati; è esattamente il protocollo con cui sono stati prodotti i numeri di
NCF, con 100 negativi per utente. Le due quantità portano lo stesso nome ma non
sono confrontabili, perché battere cento concorrenti è molto più facile che
batterne un milione. Il problema più serio, però, è un altro: il punteggio non
si gonfia allo stesso modo per tutti i modelli, e quindi la metrica campionata
può invertire l'ordine fra due sistemi {cite}`krichene2020sampled`.

Il meccanismo si scrive in una riga. Se l'oggetto di test sta al posto $\rho$
nella classifica di un catalogo di $m$ oggetti, e se ne campionano
$n_{\text{neg}}$ negativi senza reimmissione, il numero $X$ di negativi che gli
stanno sopra segue una distribuzione ipergeometrica, $X \sim
\mathrm{Ipergeom}(m - 1,\, \rho - 1,\, n_{\text{neg}})$. La *hit rate*
campionata a $k$ vale allora $P(X \le k - 1)$, mentre quella esatta vale
$\mathbb{1}[\rho \le k]$. Krichene e Rendle mostrano che per questo motivo la
metrica campionata non è coerente con quella esatta, e ne propongono una
correzione. Davanti a una recall@10 riportata in un paper, la prima cosa da
cercare è su quanti candidati è stata calcolata.

`````

Quanto il campionamento gonfi il punteggio si vede su un catalogo da un milione
di titoli con cento negativi, come nel protocollo di NCF. Per un titolo di test
che nella classifica completa occupa un certo posto, la probabilità di finire
fra i primi dieci della lista campionata si calcola così:

```python
from scipy.stats import hypergeom

catalogo, negativi, k = 1_000_000, 100, 10
for posto in (10_000, 30_000, 100_000, 300_000):   # nel catalogo intero
    # dei negativi pescati, quanti stanno sopra: una variabile ipergeometrica
    sopra = hypergeom(catalogo - 1, posto - 1, negativi)
    p = sopra.cdf(k - 1)                            # al massimo k - 1 sopra
    print(f"posto vero {posto:>7}: fra i primi {k} su {negativi + 1}"
          f" con probabilita' {p:.3f}")
```

```text
posto vero   10000: fra i primi 10 su 101 con probabilita' 1.000
posto vero   30000: fra i primi 10 su 101 con probabilita' 0.999
posto vero  100000: fra i primi 10 su 101 con probabilita' 0.451
posto vero  300000: fra i primi 10 su 101 con probabilita' 0.000
```

Un titolo al posto diecimila, lontanissimo dai primi dieci della classifica
vera, entra nei primi dieci della lista campionata praticamente sempre, e un
titolo al posto centomila quasi una volta su due. Sul catalogo intero la
probabilità sarebbe zero per tutti e quattro.

## La storia recente conta

Tutti i metodi descritti fin qui hanno un limite poco evidente: [la matrice dei
voti non ha un orologio]{.pt-matita}. Per la fattorizzazione, il film visto
ieri sera e quello visto dieci anni fa hanno lo stesso peso. Chi ha appena
comprato una tenda da campeggio, invece, è per qualche giorno una persona
diversa: il sacco a pelo e il fornelletto sono consigli preziosi oggi, e
diventano rumore fra un mese.

La **raccomandazione sequenziale** tratta la storia di un utente, $i_1, \dots,
i_t$, come una frase da continuare, e stima $P(i_{t+1} \mid i_1, \dots, i_t)$
sul catalogo allo stesso modo in cui un modello del linguaggio stima la parola
successiva; al posto delle parole ci sono i titoli del catalogo. Gli strumenti
sono quelli dei {doc}`capitoli sull'NLP </NaturalLanguageProcessing/overview>` e
sui {doc}`Transformer </Transformers/overview>`, e il settore ha seguito la
stessa evoluzione dell'NLP: prima le reti ricorrenti, poi la self-attention.

`````{tab} Elementare

Chi ti consiglia la prossima canzone guardando le ultime che hai ascoltato può
procedere in tre modi. Il primo ascolta le canzoni una alla volta, nell'ordine,
e tiene a mente un riassunto che aggiorna a ogni brano: quando arriva
all'ultimo, il riassunto dice quali sono i tuoi gusti del momento. Il secondo
le ha davanti tutte insieme e, per indovinare la prossima, valuta quali delle
precedenti contano di più, l'ultima o magari una di qualche giorno fa, senza
mai guardare quelle che vengono dopo. Il terzo si allena in un altro modo:
copre a caso qualche brano in mezzo alla fila e prova a indovinarlo guardando
quelli prima e quelli dopo, come in un esercizio di parole mancanti.

Il terzo modo è arrivato per ultimo, e per un po’ è sembrato il migliore. Poi
qualcuno ha ripetuto le prove. Per ottenere i risultati annunciati bisognava
allenare il terzo molto più a lungo di quanto indicassero le sue istruzioni. E
il secondo lo batteva, una volta allenato a scegliere il brano giusto fra tutti
quelli del catalogo invece che fra due soli, come faceva all'inizio.

`````

`````{tab} Superiore

GRU4Rec applica alle sessioni una rete ricorrente a GRU, e la addestra contro
oggetti campionati con funzioni di costo di ranking a coppie, BPR e TOP1
{cite}`hidasi2016session`. SASRec è un Transformer causale, in cui ogni
posizione vede solo le precedenti, addestrato a ogni posizione con l'entropia
incrociata binaria fra l'oggetto successivo e un solo negativo campionato
{cite}`kang2018self`. BERT4Rec è bidirezionale e si addestra con il compito
*cloze*: maschera oggetti a caso nella sequenza e li prevede dal contesto sui
due lati, con una softmax sull'intero catalogo {cite}`sun2019bert4rec`.

L'ordine di pubblicazione non è un ordine di qualità. BERT4Rec superava SASRec
nei confronti del suo paper, ma Petrov e Macdonald riescono a riprodurne i
risultati con il codice originale solo addestrando il modello fino a trenta
volte più a lungo di quanto preveda la configurazione predefinita
{cite}`petrov2022systematic`. Klenitskiy e Vasilev mostrano poi che SASRec,
addestrato con la stessa funzione di costo di BERT4Rec, lo supera sia in
qualità sia in velocità di addestramento {cite}`klenitskiy2023turning`. Una
parte del vantaggio attribuito all'architettura dipendeva quindi dalla funzione
di costo.

`````

## Come lo fa l'industria

Resta da vedere che cosa succede nell'attimo che passa da quando apri l'app a
quando compare la prima riga di suggerimenti. [Nessuna
piattaforma calcola un punteggio raffinato per milioni di titoli a ogni
visita]{.pt-matita}: i sistemi reali lavorano **a due stadi**, come descrissero
pubblicamente gli ingegneri di YouTube nel 2016 {cite}`covington2016deep`.

`````{tab} Elementare

Un concorso ha un milione di iscritti e una giuria di dieci persone. Nessuna
giuria può ascoltare un milione di candidati: prima si fa una scrematura
rapidissima e grossolana, che da un milione di iscritti ne tiene qualche
centinaio; poi la giuria vera ascolta solo quelli. Chi consiglia i video fa la
stessa cosa, e la rifà da capo ogni volta che apri l'app, in una frazione di
secondo.

Il primo tempo, che nel linguaggio tecnico si chiama primo *stadio*, è la
scrematura, e deve essere velocissimo; per questo il lavoro più pesante è già
stato fatto la notte prima. Per ogni titolo del catalogo la scheda di numeri è
già pronta, calcolata e sistemata in uno scaffale ordinato. La scheda, però, può
essere fatta in due modi. Se la si ricava dalle caratteristiche del
titolo (di che cosa parla, chi l'ha girato), ce l'ha anche un film uscito
stanotte; se invece è solo un numero cresciuto a forza di visioni, un film che
nessuno ha ancora guardato ne resta privo.

Quando arrivi tu, si calcola solo la *tua* scheda, tenendo conto anche di ciò
che hai guardato oggi, e poi si cerca sullo scaffale quali schede di titoli le
somigliano di più. La ricerca è approssimata, nel senso che non esamina tutte
le schede: sullo scaffale le schede che si somigliano stanno vicine, e questo
permette di scartare interi ripiani senza aprirli. Ogni tanto si perde per
strada un titolo buono, ma in compenso la ricerca è enormemente più veloce. Il
compromesso conviene quasi sempre, anche se un titolo perso a questo punto non
ricompare più.

Il secondo tempo è la giuria. Alle poche centinaia di titoli rimasti si può
finalmente dedicare un calcolo più accurato, e qui entra anche ciò che il primo
tempo non poteva considerare, perché riguarda te e quel titolo insieme: quante
volte ti è già stato proposto senza che tu lo aprissi, o se l'hai cominciato e
lasciato a metà. È in questo secondo tempo che si decide l'ordine dei titoli
che vedi.

`````

`````{tab} Superiore

Il primo stadio, il **retrieval**, riduce il catalogo da milioni di oggetti a
qualche centinaio di candidati con un modello volutamente semplice. Lo schema
che si è imposto è la **two-tower**: due reti separate producono l'una
l'embedding dell'utente, l'altra quello dell'oggetto a partire dalle sue
feature, e il punteggio è il loro prodotto scalare. La separazione è l'elemento
decisivo. Gli embedding degli oggetti si precalcolano tutti offline, e a ogni
richiesta basta cercare, in modo approssimato, il massimo prodotto scalare fra
quelli precalcolati. È il prodotto scalare della fattorizzazione di matrici,
tornato in uso per ragioni di efficienza.

Con $m$ oggetti ed embedding di dimensione $k$, il punteggio esatto di tutto il
catalogo si calcola in $O(mk)$ per richiesta, e un indice approssimato rende il
costo sublineare in $m$. Una rete che riceve utente e oggetto insieme, con $c$
moltiplicazioni per coppia, si valuta in $O(mc)$ e non ammette gli indici
costruiti per il prodotto scalare. Nel primo strato di un MLP sulla
concatenazione, $\mathbf{W}[\mathbf{e}_u;\mathbf{e}_i] =
\mathbf{W}_u\mathbf{e}_u + \mathbf{W}_i\mathbf{e}_i$, il contributo
dell'oggetto si può ancora precalcolare. Il vincolo nasce con la prima non
linearità: da lì in poi ogni valore dipende da utente e oggetto insieme, e la
ricerca del massimo non è più una ricerca del massimo prodotto scalare.

Ad esempio, un MLP $128 \to 64 \to 32 \to 1$ esegue $128 \cdot 64 + 64 \cdot
32 + 32 = 10.272$ moltiplicazioni per coppia. Su $m = 10^7$ oggetti sono circa
$10^{11}$ moltiplicazioni per ogni richiesta, e ancora circa $2 \cdot 10^{10}$
con il primo strato precalcolato, contro le $6{,}4 \cdot 10^8$ del prodotto
scalare esatto con $k = 64$. È l'argomento di costo di Rendle e colleghi
{cite}`rendle2020neural`.

Cercare il massimo prodotto scalare, però, non equivale a cercare il vicino più
prossimo: le due ricerche coincidono solo se gli embedding degli oggetti hanno
tutti la stessa norma. La differenza si elimina aggiungendo una componente agli
embedding {cite}`bachrach2014speeding`. Posto $M = \max_i
\lVert\mathbf{e}_i\rVert$, gli embedding estesi $\tilde{\mathbf{e}}_i =
\big(\sqrt{M^2 - \lVert\mathbf{e}_i\rVert^2},\, \mathbf{e}_i\big)$ e
$\tilde{\mathbf{e}}_u = (0,\, \mathbf{e}_u)$ danno
$\lVert\tilde{\mathbf{e}}_u - \tilde{\mathbf{e}}_i\rVert^2 =
\lVert\mathbf{e}_u\rVert^2 + M^2 - 2\,\mathbf{e}_u^\top\mathbf{e}_i$, e il
vicino più prossimo nello spazio esteso è l'oggetto con il prodotto scalare più
alto. Gli indici approssimati (a grafo, a quantizzazione) lavorano su questo
spazio, o su varianti costruite appositamente.

Il secondo stadio, il **ranking**, applica ai soli candidati rimasti un modello
complesso quanto si vuole, con centinaia di feature, comprese quelle che
riguardano utente e oggetto insieme (quante volte quel titolo gli è già stato
proposto) e che un prodotto scalare fra due embedding non può usare.

Le attribuzioni vanno tenute distinte, perché la letteratura le confonde
spesso. Covington et al. 2016 descrivono i due stadi e il recupero per prodotto
scalare con vicini approssimati, ma nel loro paper il modello di candidate
generation è una rete sola, sul lato dell'utente: i vettori dei video sono i
pesi dello strato softmax di uscita, e non l'uscita di una seconda torre. La
two-tower propriamente detta, con una rete anche sul lato dell'oggetto e con la
correzione del bias di campionamento che la rende addestrabile su cataloghi
enormi, si afferma negli anni successivi {cite}`yi2019sampling`. La differenza
è sostanziale, e non solo di nome: una torre che legge le *feature*
dell'oggetto sa assegnare un embedding anche a un oggetto mai visto, mentre un
peso appreso per ciascun identificativo non può farlo, e questo caso è proprio
la partenza a freddo.

L'addestramento tratta il recupero come una classificazione sull'intero
catalogo, $P(i \mid u) = e^{s(u,i)} / \sum_{j \in \mathcal{I}} e^{s(u,j)}$,
dove $s(u,i) = \mathbf{e}_u^\top \mathbf{e}_i$ è il prodotto scalare fra le
uscite delle due torri. Il denominatore somma su milioni di oggetti, e si
approssima usando come negativi gli altri oggetti dello stesso batch. Questi
negativi non sono uniformi: un oggetto compare nei batch in proporzione alla sua
popolarità, e la softmax campionata finisce per penalizzare i titoli popolari.
La correzione di Yi e colleghi sottrae al punteggio il logaritmo della
probabilità di campionamento, $s^{c}(u,j) = s(u,j) - \log p_j$, dove $p_j$ è
stimata in streaming dalla frequenza dell'oggetto {cite}`yi2019sampling`.

`````

Il modello, poi, è solo una parte del sistema. A ogni aggiornamento gli
embedding degli oggetti vanno ricalcolati e l'indice va ricostruito: un indice
vecchio di una settimana non contiene i titoli usciti nel frattempo, e degli
altri conserva gli embedding di allora: i suoi consigli valgono per la
settimana precedente.

## Suggerire o pilotare?

C'è infine una domanda che accompagna i sistemi di raccomandazione fin
dall'inizio: un sistema che decide che cosa vedi, e impara da ciò che vedi, ti
sta *servendo* o ti sta *plasmando*? Nel 2011 l'attivista Eli Pariser ha dato
un nome a questo timore, **filter bubble** {cite}`pariser2011filter`: la bolla
in cui l'algoritmo, inseguendo i tuoi click, ti mostra sempre più di ciò che
già pensi. Lo studio di Flaxman, Goel e Rao sul consumo di notizie online ha
restituito un quadro meno netto, e per certi versi sorprendente
{cite}`flaxman2016filter`. Il lavoro non riguarda un sistema di raccomandazione
addestrato sui click, ma i canali che ordinano gli articoli per chi legge, cioè
i motori di ricerca e i social.

Le domande che si pone sono due. La prima riguarda quanto i lettori siano
distanti fra loro. Flaxman e colleghi assegnano a ogni giornale una posizione
su una retta che va da sinistra a destra, e a ogni lettore la posizione media
dei giornali che legge. Poi misurano, canale per canale, quanto distano in
media due lettori presi a caso: fra chi arriva agli articoli dai motori di
ricerca o dai social la distanza è maggiore che fra chi va direttamente sul
sito del giornale. Rispetto a questa prima domanda la bolla esiste. La seconda
domanda riguarda quanto spesso ciascuno incontri le opinioni della parte
opposta, e qui il risultato si rovescia: le stesse persone, passando dai motori
di ricerca e dai social, finiscono più spesso anche su articoli della parte
politica che gradiscono meno. Gli autori osservano inoltre che la maggior parte
delle letture avviene andando direttamente sui siti dei giornali preferiti, e
giudicano modesti entrambi gli effetti.

Resta però reale il meccanismo da cui è nato il timore di Pariser, il circuito
di retroazione già incontrato: il modello impara da dati che il modello stesso
ha filtrato, come discusso nella sezione {doc}`Quando i dati
cambiano </MachineLearning/dati-che-cambiano>`.

[A decidere è l'obiettivo, più che la tecnica]{.pt-matita}. Un sistema
addestrato a massimizzare i minuti di visione imparerà, con perfetta coerenza
matematica, a mostrare tutto ciò che ci tiene incollati allo schermo, compresi
l'indignazione e il sensazionalismo, se funzionano. Chi sceglie il metro in
base al quale il sistema viene premiato, cioè la funzione obiettivo, sceglie in
ultima analisi il comportamento che il sistema coltiverà nei suoi utenti, ed è
da questa scelta che passa il confine tra suggerire e pilotare.

Le contromisure esistono, e sono concrete. Accanto all'accuratezza del sistema
si può misurare quanto la lista sia varia e quanto spesso faccia incontrare
qualcosa di buono che non si stava cercando, una proprietà che prende il nome
di **serendipità**, e tenerne conto quando si sceglie il modello. Si possono
poi mettere controlli espliciti nelle mani di chi usa il sistema. Da qualche
anno, infine, interviene anche la legge: nell'Unione europea il Digital
Services Act, all'articolo 38, impone alle piattaforme e ai motori di ricerca
di dimensioni molto grandi di offrire, per ciascuno dei loro sistemi di
raccomandazione, almeno un'opzione che non si basi sulla **profilazione**, cioè
sulla ricostruzione dei gusti di ciascuno a partire da ciò che ha fatto.

Nessuna di queste contromisure è una soluzione definitiva, ma conoscere il
funzionamento del sistema cambia il modo di leggere i suoi consigli. Il
consiglio nasce da un prodotto scalare fra vettori le cui componenti non hanno
un nome, la lista è già stata scremata prima che tu arrivassi, e il sistema
insegue il metro in base al quale è stato premiato: chi lo sa può trattare «me
l'ha consigliato l'app» come un'affermazione da discutere.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L'NCF cambia il giudice: invece di confrontare le due schede voce per voce
  con una regola fissa, le mette una sotto l'altra e lascia decidere a una
  piccola rete. In teoria la rete vede combinazioni che la regola fissa non
  coglie, ma nelle prove rifatte con cura è il vecchio confronto a vincere. La
  libertà in più richiede più esempi, perché la rete deve ricavare dai dati ciò
  che la regola fissa contiene già. Il caso non è isolato: su diciotto metodi
  neurali riprovati, sette si sono potuti riprodurre, e sei di quei sette
  venivano spesso battuti da metodi molto più semplici.
- La tabella dei voti si può disegnare: gli utenti da una parte, i film
  dall'altra, e una linea per ogni visione. Raccomandare vuol dire indovinare
  le linee che ancora non ci sono. Camminando sul disegno per più passi si
  raccoglie anche il segnale lontano, e LightGCN mostra che per farlo non serve
  una rete sopra: basta il cammino. Se il cammino batta una fattorizzazione ben
  tarata, però, dipende dai dati.
- Quando non ci sono voti ma solo ciò che l'utente ha guardato, non si prevede
  un numero ma si sistema una vetrina: ciò che l'utente ha scelto deve stare
  più in alto di un titolo preso a caso fra i mille che ha ignorato (BPR).
  Conta l'ordine, non quanto gli piaccia ciascun titolo.
- Una classifica si misura contando quanti dei consigli mostrati sono azzeccati
  (precision), quanti dei titoli nascosti il sistema ha ritrovato (recall) e
  quanto in alto li ha messi (NDCG). Prima ancora, però, conta su che cosa si
  misura: si nasconde una parte di ciò che l'utente ha davvero guardato e si
  controlla se il modello la ritrova. Sia il modo di nascondere sia il numero
  di titoli fra cui il titolo nascosto deve farsi largo possono ribaltare la
  classifica dei metodi, e questa è la parte più fragile della valutazione.
- La tabella dei voti non ha un orologio: il film di ieri sera e quello di
  dieci anni fa hanno lo stesso peso, mentre chi ha appena comprato una tenda
  da campeggio è, per qualche giorno, una persona diversa. I modelli che
  leggono la storia in ordine la trattano come una frase da continuare, e il
  metodo arrivato per ultimo non è necessariamente il migliore.
- I sistemi reali lavorano in due tempi: prima una scrematura rapida e
  grossolana, che su milioni di titoli ne tiene qualche centinaio, poi un
  giudizio accurato sui soli titoli rimasti.
- Il metro che scegli plasma il sistema, e anche chi lo usa: un sistema
  premiato in base ai minuti di visione impara a mostrare tutto ciò che
  trattiene davanti allo schermo. Il confine tra suggerire e pilotare passa da
  questa scelta.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'NCF sostituisce il prodotto scalare con un MLP sulla concatenazione degli
  embedding: il modello è più espressivo in teoria, ma un prodotto scalare ben
  tarato lo batte. Il prodotto scalare è un *bias induttivo* che l'MLP deve
  ricostruire dai dati, e impararlo richiede molta capacità e molti dati. In
  più, il prodotto scalare ammette il recupero con gli indici approssimati
  costruiti apposta, che una rete su utente e oggetto insieme non può usare,
  perché dopo la prima non linearità ogni valore dipende da entrambi. Un
  riesame di diciotto metodi neurali mostra che il caso non è isolato: dei
  sette riproducibili, sei venivano spesso battuti da euristiche semplici.
- La matrice di interazione è il grafo bipartito utente-oggetto, e leggerla
  come link prediction (prevedere gli archi mancanti) è una riformulazione
  utile, ma non la definizione del problema. La propagazione sul grafo
  raccoglie segnale a più salti di distanza. LightGCN mostra che basta la
  propagazione, senza una rete sopra, ma il suo +16% medio (in recall@20 e
  NDCG@20) è misurato rispetto a NGCF, non rispetto a una fattorizzazione
  ritarata. Contro metodi classici ben tarati, l'esito dipende dal dataset.
- Con il feedback implicito si impara a ordinare, non a prevedere voti. La loss
  BPR $-\log\sigma(\hat{x}_{uv}-\hat{x}_{uw})$, che cambiata di segno è
  un'approssimazione liscia dell'AUC per utente, chiede solo che l'oggetto
  scelto superi quello ignorato, e tratta i non osservati come meno preferiti,
  non come negativi certi. Nel codice si scrive `-F.logsigmoid(·)`: con le due
  operazioni separate, in `float32`, $\sigma(z)$ va a zero per $z \lesssim
  -88{,}7$ e il gradiente diventa `nan`.
- Le classifiche si misurano con precision@k, recall@k e NDCG, che premia i
  successi in cima alla lista. Su queste metriche pesano due decisioni spesso
  taciute: come si costruisce il test (casuale, leave-one-out, taglio
  temporale) e quanti candidati si ordinano (catalogo intero o negativi
  campionati). Entrambe possono invertire l'ordine fra due modelli, e
  campionare i negativi rende anche la prova molto più facile: con cento
  negativi su un milione di oggetti, un titolo al posto diecimila entra nei
  primi dieci della lista campionata praticamente sempre.
- La matrice di interazione non ha un asse dei tempi. La raccomandazione
  sequenziale prevede la prossima interazione come un modello di linguaggio
  prevede la parola successiva, e il settore ne ha ripercorso l'evoluzione,
  dalle reti ricorrenti alla self-attention. L'ordine di pubblicazione non è un
  ordine di qualità: a parità di funzione di costo, SASRec supera BERT4Rec.
- I sistemi reali sono a due stadi: il retrieval con vicini approssimati su
  embedding precalcolati, poi un ranking accurato sui candidati rimasti. I due
  stadi sono descritti da Covington et al. 2016; la two-tower con una rete
  anche sul lato dell'oggetto, che è quella che sa dare un embedding a un
  oggetto mai visto, arriva dopo. La ricerca del massimo prodotto scalare si
  riconduce a quella del vicino più prossimo aggiungendo una componente agli
  embedding.
- La funzione obiettivo scelta plasma il comportamento del sistema e quello
  degli utenti: è lì che passa il confine tra suggerire e pilotare.
```

`````

Il metro scelto plasma il sistema che si costruisce, e il modo di dividere i
dati per la misura può ribaltare la graduatoria dei metodi: entrambe le
osservazioni valgono ben oltre le classifiche di film. Nella validazione delle
{doc}`serie temporali </SerieTemporali/validazione-e-feature>` il modo di
dividere i dati smette di essere una scelta: anche le interazioni hanno una
data, ma in una serie è l'ordine nel tempo a contenere l'informazione, e una
misura corretta non permette al modello di vedere il futuro che gli si chiede
di prevedere.
