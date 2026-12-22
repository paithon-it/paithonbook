---
titolo_ricerca: "Message passing e GCN: il cuore delle GNN"
descrizione: "Come funziona il message passing: messaggio, aggregazione e
  aggiornamento, la forma a matrice della GCN, il campo recettivo e uno strato
  in PyTorch."
---
# Message passing: il cuore delle GNN

C'è un gioco che tutti conoscono, il *telefono senza fili*: una persona
sussurra una frase all'orecchio del vicino, il vicino la ripete al suo, e così
via fino all'ultimo della fila. Cambiamo però le regole: ognuno ascolta non
*un* vicino ma *tutti* i propri vicini nello stesso momento, riassume ciò che
ha sentito e se ne fa un'idea aggiornata; poi il gioco ricomincia. Dopo il
primo turno ogni persona sa qualcosa dei suoi amici diretti, dopo due turni
anche degli amici degli amici. Dopo $K$ turni la voce partita da un capo della
rete è arrivata fino a chi ne dista $K$ strette di mano.

Una rete neurale su grafo elabora l'informazione nello stesso modo: a ogni
iterazione ciascun nodo combina i vettori dei suoi vicini e aggiorna il
proprio. La {doc}`sezione «Il mondo come grafo» </GraphNeuralNetwork/dati-a-grafo>`
ha raccolto i dati del grafo in alcune matrici, e qui ne servono quattro: la
matrice di adiacenza $\mathbf{A}$, che dice chi è collegato a chi; la matrice
delle feature dei nodi $\mathbf{X}$, con una riga per nodo; la matrice
diagonale dei gradi $\mathbf{D}$, che dice quanti vicini ha ciascun nodo; e la
matrice con i cappi $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}$, in cui ogni
nodo figura anche come vicino di sé stesso.

L'introduzione al capitolo ha dato un nome a questo meccanismo: message
passing, cioè «scambio di messaggi». Ora lo descriviamo nel dettaglio, prima
nella sua forma generale e poi nella sua forma più usata, la *Graph
Convolutional Network*. Di questa vedremo, nell'ordine, la formula, i calcoli
che produce su un grafo molto piccolo, la ragione per cui è costruita così e
infine la sua origine.

## Il passo di message passing: messaggio, aggregazione, aggiornamento

[Il meccanismo si basa su un'unica operazione, ripetuta a ogni iterazione e
identica per tutti i nodi: ogni nodo raccoglie i messaggi dei vicini, li
riassume e aggiorna il proprio stato]{.pt-matita}. La
{numref}`fig-message-passing` mostra l'operazione per intero.

```{figure} ../figures/message-passing.svg
:name: fig-message-passing
:alt: Un nodo centrale riceve messaggi dai vicini; i messaggi confluiscono in un blocco «aggrega» e poi in un blocco «aggiorna» che, insieme allo stato precedente del nodo, produce il nuovo stato. In basso, due pannelli mostrano il campo recettivo che passa da un salto (uno strato) a due salti (due strati).
:width: 100%

Un passo di message passing su un nodo $v$. I messaggi dei vicini, cioè i loro
vettori, si aggregano in un unico riassunto che non dipende dall'ordine in cui
arrivano; poi l'aggiornamento combina questo riassunto con lo stato che il nodo
aveva già. In basso: se si impilano due strati, la parte di grafo da cui un
nodo riceve informazione (il suo campo recettivo) si estende dai vicini diretti
ai vicini dei vicini.
```

`````{tab} Elementare

Ogni nodo è una persona con una scheda su cui è scritto chi è. Sulla scheda,
al posto delle parole, c'è una fila di numeri, uno per ogni caratteristica,
come le tre caselline accanto a ogni nodo nella figura della sezione «Il mondo
come grafo» (14 anni, 2 sport, 300 messaggi al giorno). È questa fila di
numeri a viaggiare lungo gli archi.

A ogni giro un nodo compie tre azioni, sempre nello stesso ordine. Prima
ascolta: ogni amico gli passa un bigliettino su cui ha copiato la propria fila
di numeri, e questi bigliettini sono i *messaggi*. Poi riassume ciò che ha
ricevuto. Siccome i bigliettini sono file di numeri, il riassunto si fa casella
per casella: gli anni con gli anni, gli sport con gli sport. Il riassunto non
deve dipendere dall'ordine in cui arrivano i bigliettini, perché fra amici non
c'è né un primo né un ultimo. La somma rispetta questa condizione: se cambi
l'ordine degli addendi, il totale resta lo stesso. Vanno bene anche la media e
il massimo, cioè il più grande dei numeri arrivati in quella casella. Infine il
nodo aggiorna la propria scheda, combinando il riassunto degli amici con la
scheda che aveva già.

Quando tutti i nodi hanno svolto queste tre azioni, il giro è finito e se ne
può cominciare un altro. Il meccanismo è identico per ogni persona della rete,
e nessuno segue una regola speciale. Succede lo stesso nella convoluzione delle
immagini, dove un unico piccolo filtro scorre su tutti i pixel; la differenza è
che qui i vicini sono gli amici sul grafo, che possono essere due o dieci, e
non i pixel accanto, che sono sempre nello stesso numero.

Se la domanda riguarda la comitiva intera e non la singola persona, alla fine
dei giri si combinano le schede di tutti, anche questa volta in un modo che non
dipende dall'ordine.

`````

`````{tab} Superiore

Il quadro generale è la *Message Passing Neural Network* (MPNN) di Gilmer e
colleghi {cite}`gilmer2017neural`, che descrive con un'unica notazione quasi
tutte le GNN. Sia $\mathbf{h}_v^{(k)}$ il vettore di stato del nodo $v$ dopo
$k$ iterazioni, con $\mathbf{h}_v^{(0)} = \mathbf{x}_v$, il vettore delle
feature iniziali del nodo. Un passo si scrive in due parti:

$$
\mathbf{m}_v^{(k)} = \bigoplus_{u \in \mathcal{N}(v)}
   M_k\!\big(\mathbf{h}_v^{(k-1)},\, \mathbf{h}_u^{(k-1)},\, \mathbf{e}_{vu}\big),
\qquad
\mathbf{h}_v^{(k)} = U_k\!\big(\mathbf{h}_v^{(k-1)},\, \mathbf{m}_v^{(k)}\big).
$$

In questa espressione $\mathcal{N}(v)$ è l'insieme dei vicini di $v$, e $M_k$
è la **funzione messaggio**, realizzata da una rete che può usare anche la
feature dell'arco $\mathbf{e}_{vu}$. Il simbolo $\bigoplus$ indica
l’**aggregazione**, un'operazione *invariante alla permutazione* dei vicini
(tipicamente $\sum$, la media o il massimo) che produce il messaggio aggregato
$\mathbf{m}_v^{(k)}$. Infine $U_k$ è la **funzione di aggiornamento**, che
combina lo stato precedente con $\mathbf{m}_v^{(k)}$.

Gli oggetti su cui la formula opera sono tutti vettori. Lo stato è
$\mathbf{h}_v^{(k)} \in \mathbb{R}^{F_k}$ e il messaggio è $\mathbf{m}_v^{(k)}
\in \mathbb{R}^{F_m}$, quindi $M_k \colon \mathbb{R}^{F_{k-1}} \times
\mathbb{R}^{F_{k-1}} \times \mathbb{R}^{F_e} \to \mathbb{R}^{F_m}$ e $U_k
\colon \mathbb{R}^{F_{k-1}} \times \mathbb{R}^{F_m} \to \mathbb{R}^{F_k}$, dove
$F_0 = F$ è il numero di feature d'ingresso e $F_e$ il numero di feature
d'arco. L'operatore $\bigoplus$ agisce componente per componente su un numero
variabile di vettori, tutti della stessa lunghezza $F_m$, e ne restituisce uno
solo, anch'esso di lunghezza $F_m$: per questo il grado, che cambia da nodo a
nodo, non altera le dimensioni. (Attenzione al simbolo: qui $\bigoplus$ indica
l'aggregazione, mentre nel resto del libro $\oplus$ indica la concatenazione,
che in questo capitolo si scrive $\|$.) Per un compito che riguarda l'intero
grafo, dopo $K$ passi si applica una funzione di lettura $R$ (in inglese
$\mathrm{READOUT}$), anch'essa invariante alla permutazione, $\hat{y}_G =
R\big(\{\!\{\, \mathbf{h}_v^{(K)} : v \in V \,\}\!\}\big)$.

L'invarianza di $\bigoplus$, insieme al fatto che $M_k$ e $U_k$ sono le stesse
per ogni nodo, garantisce l’equivarianza alla permutazione: rinumerare i nodi
non cambia il valore che ciascuno riceve, perché l'aggregazione non dipende
dall'ordine dei vicini; cambia soltanto la riga in cui lo si scrive. La forma
astratta è la stessa dello schema $\mathrm{AGGREGATE}$/$\mathrm{UPDATE}$
presentato nell'introduzione (prima si aggrega dai vicini, poi si aggiorna), ma
qui è scritta esplicitamente nelle sue tre componenti: la funzione messaggio
$M_k$ e l'aggiornamento $U_k$, che si apprendono, e l'aggregazione $\bigoplus$,
che è fissata (somma, media o massimo).

`````

## Dalla formula alla matrice: la GCN

Lo schema dei tre passaggi è un quadro generale: per ottenere una rete concreta
bisogna decidere *come* si costruiscono i messaggi, *come* si aggregano e
*come* si aggiorna lo stato dei nodi. La **Graph Convolutional Network** (GCN)
di Thomas Kipf e Max Welling, diffusa come preprint nel 2016 e pubblicata nel
2017 {cite}`kipf2017semi`, compie le tre scelte nel modo più semplice, ed è
diventata il termine di paragone con cui si misurano i modelli successivi.

Ogni iterazione di message passing corrisponde a uno **strato** della rete, e i
due nomi indicano la stessa cosa vista da due lati: «iterazione» dal lato del
nodo che ascolta, «strato» dal lato di chi costruisce la rete.

La regola di propagazione della GCN, che porta da uno strato al successivo, si
scrive in una riga:

$$
\mathbf{H}^{(l+1)} = \sigma\!\left( \hat{\mathbf{A}}\, \mathbf{H}^{(l)}\, \mathbf{W}^{(l)} \right),
\qquad
\hat{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2}\, \tilde{\mathbf{A}}\, \tilde{\mathbf{D}}^{-1/2}.
$$

Ciascun simbolo della formula corrisponde a un elemento preciso del passo di
message passing.

`````{tab} Elementare

[La formula racconta la scena dei bigliettini in forma abbreviata: in una sola
riga, e per tutti i nodi insieme]{.pt-matita}.

$\mathbf{H}^{(l)}$ è la pila delle schede al giro $l$, con una riga per ogni
nodo; al giro zero contiene le informazioni che ogni nodo ha su di sé.

La $\mathbf{A}$ col cappello è la rubrica. Ha una riga per ogni nodo, e in ogni
riga, accanto al nome di ciascun vicino, c'è un numero: il peso con cui quel
vicino viene ascoltato. Ogni nodo vi compare anche come vicino di sé stesso:
sono i cappi della sezione «Il mondo come grafo», e servono perché chi ascolta
gli altri non dimentichi la propria scheda. I pesi sono calcolati in modo che
chi ha tanti vicini non copra la voce degli altri.

Moltiplicare la rubrica per la pila delle schede esegue per ogni nodo la stessa
operazione. Si scorre la riga del nodo nella rubrica, si prende la scheda di
ciascun nome che vi compare, si moltiplica ogni numero della scheda per il peso
scritto accanto al nome, e alla fine si somma tutto, casella per casella. È la
raccolta dei bigliettini, fatta per tutti i nodi in una volta: nella catena di
quattro nodi che vedremo fra poco, il nodo 1 prende metà della propria scheda e
quattro decimi di quella del nodo 2.

$\mathbf{W}^{(l)}$ è la ricetta con cui ogni nodo riscrive la propria scheda
dopo la raccolta. La ricetta è la stessa per tutti, come il filtro che in una
rete convoluzionale scorre identico su tutta l'immagine, e contiene i numeri
che la rete impara. Infine $\sigma$ è il ritocco finale, una funzione come la
ReLU, già incontrata nelle prime reti neurali.

Resta la seconda parte della formula, quella con la tilde e gli esponenti. È
soltanto un modo compatto di scrivere i pesi della rubrica. Li vedrai all'opera
sulla catena di quattro nodi, e subito dopo scoprirai perché sono fatti così.

`````

`````{tab} Superiore

- $\mathbf{H}^{(l)} \in \mathbb{R}^{N \times F_l}$ raccoglie, una riga per
  nodo, gli stati di tutti i nodi allo strato $l$, a partire da
  $\mathbf{H}^{(0)} = \mathbf{X}$, la matrice delle feature d'ingresso.
  L'indice di strato è $l$, come in Kipf e Welling, al posto del $k$ dello
  schema generale: la lettera resta così disponibile per i polinomi della
  lettura spettrale.
- $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}$ è la matrice di adiacenza con
  i cappi (*self-loop*): con l'aggiunta della matrice identità $\mathbf{I}$,
  ogni nodo entra fra i propri vicini, e nell'aggregazione tiene conto anche
  della propria feature.
- $\tilde{\mathbf{D}}$ è la matrice diagonale dei gradi di
  $\tilde{\mathbf{A}}$, cioè $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$: il
  numero di vicini del nodo $i$, più uno per il cappio.
- $\hat{\mathbf{A}} =
  \tilde{\mathbf{D}}^{-1/2}\,\tilde{\mathbf{A}}\,\tilde{\mathbf{D}}^{-1/2}$ è
  la matrice di adiacenza normalizzata in modo simmetrico, che assegna un peso
  a ciascun messaggio.
- $\mathbf{W}^{(l)} \in \mathbb{R}^{F_l \times F_{l+1}}$ è la matrice dei pesi
  appresi dello strato, la stessa per tutti i nodi come il filtro di una CNN, e
  $\sigma$ è una non linearità, di solito la ReLU. È $\mathbf{W}^{(l)}$ a
  stabilire la larghezza dello strato successivo:
  $\mathbf{H}^{(l)}\mathbf{W}^{(l)}$ manda $N \times F_l$ in $N \times
  F_{l+1}$.

Scritta nodo per nodo, la formula matriciale prende la forma «aggrega, poi
aggiorna»:

$$
\mathbf{h}_v^{(l+1)} = \sigma\!\left(
   \sum_{u \in \mathcal{N}(v)\cup\{v\}}
   \frac{1}{\sqrt{\tilde{d}_v\,\tilde{d}_u}}\; \mathbf{W}^{(l)\top} \mathbf{h}_u^{(l)}
\right),
$$

dove $\tilde{d}_v$ è il grado di $v$ in $\tilde{\mathbf{A}}$. [Si tratta di un
caso particolare della MPNN, che si ottiene con tre condizioni]{.pt-matita}. La
prima è che l'insieme su cui opera $\bigoplus$ comprende il nodo stesso. La
seconda è che la funzione messaggio è lineare, $M(\mathbf{h}_v, \mathbf{h}_u,
e_{vu}) = e_{vu}\,\mathbf{W}^{(l)\top}\mathbf{h}_u$, con il peso $e_{vu} =
1/\sqrt{\tilde{d}_v\,\tilde{d}_u}$ passato come feature dell'arco, perché fra
gli argomenti di $M$ i gradi non compaiono in nessun altro modo. La
terza è che l'aggregazione è la somma semplice e l'aggiornamento è la non
linearità $\sigma$ applicata al solo messaggio aggregato. La normalizzazione,
dunque, sta tutta nel messaggio, e l'aggregazione non ne tiene conto.

La simmetria annunciata nella sezione «Il mondo come grafo» si può ora
dimostrare in una riga. Se $\mathbf{P}$ è una matrice di permutazione, che
rinumera i nodi, si ha $\mathbf{A} \mapsto
\mathbf{P}\mathbf{A}\mathbf{P}^\top$ e $\mathbf{H} \mapsto
\mathbf{P}\mathbf{H}$. Poiché $\mathbf{P}$ permuta nello stesso modo
$\mathbf{I}$ e i gradi, si ha anche $\hat{\mathbf{A}} \mapsto
\mathbf{P}\hat{\mathbf{A}}\mathbf{P}^\top$, e quindi

$$
\sigma\big(\mathbf{P}\hat{\mathbf{A}}\mathbf{P}^\top\,\mathbf{P}\mathbf{H}\,\mathbf{W}\big)
= \sigma\big(\mathbf{P}\hat{\mathbf{A}}\mathbf{H}\mathbf{W}\big)
= \mathbf{P}\,\sigma\big(\hat{\mathbf{A}}\mathbf{H}\mathbf{W}\big),
$$

perché $\mathbf{P}^\top\mathbf{P} = \mathbf{I}$ e $\sigma$ agisce elemento per
elemento. Ne segue che uno strato GCN è equivariante alla permutazione, e con
esso una pila di strati.

Consideriamo infine il costo, con $\hat{\mathbf{A}}$ sparsa e $|E|$ archi.
Calcolare $\mathbf{H}^{(l)}\mathbf{W}^{(l)}$ richiede $O(N F_l F_{l+1})$
operazioni, e moltiplicare $\hat{\mathbf{A}}$ per il risultato ne richiede
$O(|E|\,F_{l+1})$. Nell'ordine opposto,
$(\hat{\mathbf{A}}\mathbf{H}^{(l)})\mathbf{W}^{(l)}$, la propagazione costa
$O(|E|\,F_l)$: conviene perciò far viaggiare lungo gli archi la matrice più
stretta. La memoria necessaria per addestrare sul grafo intero cresce come
$O(N \sum_l F_l)$, perché le attivazioni di tutti gli strati vanno conservate
per il passo all'indietro, e sui grafi grandi questo vincolo spinge a
campionare i vicini.

`````

### Uno strato su una catena di quattro nodi

Per vedere che cosa fanno i pesi calcoliamo uno strato su un grafo minimo: una
catena di quattro nodi (1–2–3–4), in cui ogni nodo ha come feature un solo
numero invece di un vettore, cioè $\mathbf{X} = (1,\, 2,\, 3,\, 4)^\top$. Il
simbolo $\top$ in alto indica soltanto che i quattro numeri vanno letti in
colonna, uno per nodo, e non in riga: è una convenzione di scrittura e non
cambia il risultato.

Dei tre passaggi della formula ne conserviamo uno solo. La trasformazione con i
pesi appresi e la non linearità restano inattive (in formule,
$\mathbf{W} = \mathbf{I}$ e $\sigma$ uguale all'identità, due operazioni che
lasciano i valori come sono), così che si veda l'effetto della sola raccolta
dei messaggi.

Ogni collegamento porta un peso, tanto più piccolo quanti più vicini hanno i
due nodi che collega, contando anche il cappio di ciascun nodo verso sé stesso.
Nella catena i pesi possibili sono tre: $0{,}500$ sui cappi dei due nodi di
bordo, che hanno un solo vicino; $0{,}408$ sui due archi che uniscono un nodo
di bordo a un nodo interno; $0{,}333$ sull'arco fra i due nodi interni e sui
loro cappi. Il nuovo valore di un nodo è la somma dei valori dei vicini e del
proprio, ciascuno moltiplicato per il peso del collegamento corrispondente.

La matrice di adiacenza e quella con i cappi
($\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}$) sono

$$
\mathbf{A} = \begin{bmatrix}
0 & 1 & 0 & 0 \\
1 & 0 & 1 & 0 \\
0 & 1 & 0 & 1 \\
0 & 0 & 1 & 0
\end{bmatrix},
\qquad
\tilde{\mathbf{A}} = \begin{bmatrix}
1 & 1 & 0 & 0 \\
1 & 1 & 1 & 0 \\
0 & 1 & 1 & 1 \\
0 & 0 & 1 & 1
\end{bmatrix}.
$$

Sommando le righe di $\tilde{\mathbf{A}}$ si ottiene il numero di vicini di
ciascun nodo, cappio compreso, cioè i gradi
$\tilde{\mathbf{d}} = (2,\, 3,\, 3,\, 2)$: i due nodi di bordo hanno un vicino
e i due interni ne hanno due, e in tutti e quattro i casi si aggiunge il nodo
stesso. Ne segue

$$
\tilde{\mathbf{D}} = \mathrm{diag}(2,3,3,2),
\qquad
\tilde{\mathbf{D}}^{-1/2} = \mathrm{diag}\!\left(
\tfrac{1}{\sqrt{2}},\, \tfrac{1}{\sqrt{3}},\,
\tfrac{1}{\sqrt{3}},\, \tfrac{1}{\sqrt{2}} \right)
\approx \mathrm{diag}(0{,}707,\ 0{,}577,\ 0{,}577,\ 0{,}707),
$$

dove l'esponente $-1/2$ è soltanto un modo di scrivere «uno diviso la radice
quadrata»: $2^{-1/2} = 1/\sqrt{2} \approx 0{,}707$. I quattro numeri sono
fattori di riduzione, uno per nodo, tanto più piccoli quanti più vicini ha il
nodo, e il peso di un arco è il prodotto dei fattori delle sue due estremità.
Si ottiene $0{,}707 \cdot 0{,}707 \approx 0{,}5$ sul cappio di un nodo di
bordo, $0{,}707 \cdot 0{,}577 \approx 0{,}408$ fra un nodo di bordo e uno
interno, $0{,}577 \cdot 0{,}577 \approx 0{,}333$ fra due nodi interni e sui
loro cappi.

La tabella dei pesi così ottenuta si chiama **adiacenza normalizzata** e si
indica con $\hat{\mathbf{A}}$, la $\mathbf{A}$ col cappello. Normalizzare vuol
dire dividere per riportare tutti i valori sulla stessa scala, e la ragione per
farlo si vedrà subito dopo il calcolo. In una sola formula,
$\hat{A}_{vu} = \tilde{A}_{vu} / \sqrt{\tilde{d}_v\,\tilde{d}_u}$: ad esempio
$\hat{A}_{12} = 1/\sqrt{2\cdot 3} = 1/\sqrt{6} \approx 0{,}408$ e $\hat{A}_{22}
= 1/\sqrt{3\cdot 3} = 1/3 \approx 0{,}333$. La matrice completa è

$$
\hat{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2}\,\tilde{\mathbf{A}}\,\tilde{\mathbf{D}}^{-1/2} \approx
\begin{bmatrix}
0{,}500 & 0{,}408 & 0 & 0 \\
0{,}408 & 0{,}333 & 0{,}333 & 0 \\
0 & 0{,}333 & 0{,}333 & 0{,}408 \\
0 & 0 & 0{,}408 & 0{,}500
\end{bmatrix}.
$$

La matrice è simmetrica, come deve essere: gli archi della catena non hanno un
verso, quindi se il nodo 2 è vicino del nodo 1 anche il nodo 1 è vicino del
nodo 2, e il peso del collegamento è lo stesso nei due sensi. Il passo di
propagazione è $\mathbf{H}' = \hat{\mathbf{A}}\,\mathbf{X}$, che assegna a ogni
nodo la somma pesata del suo valore e dei valori dei vicini:

$$
\begin{aligned}
h'_1 &= \tfrac{1}{2}\cdot 1 + \tfrac{1}{\sqrt6}\cdot 2 = 0{,}500 + 0{,}816 = 1{,}316, \\
h'_2 &= \tfrac{1}{\sqrt6}\cdot 1 + \tfrac{1}{3}\cdot 2 + \tfrac{1}{3}\cdot 3 = 0{,}408 + 0{,}667 + 1{,}000 = 2{,}075, \\
h'_3 &= \tfrac{1}{3}\cdot 2 + \tfrac{1}{3}\cdot 3 + \tfrac{1}{\sqrt6}\cdot 4 = 0{,}667 + 1{,}000 + 1{,}633 = 3{,}300, \\
h'_4 &= \tfrac{1}{\sqrt6}\cdot 3 + \tfrac{1}{2}\cdot 4 = 1{,}225 + 2{,}000 = 3{,}225.
\end{aligned}
$$

Le moltiplicazioni usano i pesi esatti ($\tfrac{1}{3}$ e $\tfrac{1}{\sqrt6}$),
e i risultati sono arrotondati solo alla fine. Chi rifà i calcoli con i valori
arrotondati della matrice, $0{,}333$ e $0{,}408$, ottiene ultime cifre diverse
(ad esempio $0{,}333 \cdot 3 = 0{,}999$ e non $1{,}000$) senza aver commesso
alcun errore.

Il risultato è $\mathbf{H}' \approx (1{,}316,\, 2{,}075,\, 3{,}300,\,
3{,}225)^\top$, e mostra con chiarezza l'effetto della GCN: [i quattro valori,
nel complesso, si avvicinano fra loro]{.pt-matita}. Prima andavano da $1$ a
$4$, con tre punti di distanza fra il più basso e il più alto; ora vanno da
$1{,}32$ a $3{,}30$, con meno di due punti. Il nodo 1, che valeva $1$, sale a
$1{,}316$ perché il vicino 2 lo tira verso l'alto; il nodo 4, che valeva $4$,
scende a $3{,}225$ perché il vicino 3 lo tira verso il basso.

I due nodi interni, invece, salgono tutti e due, e questo smentisce un'idea che
viene spontanea, cioè che il passo calcoli la media dei vicini. Se così fosse,
il nodo 3, che vale $3$ e sta fra un $2$ e un $4$, resterebbe a $3$, mentre
sale a $3{,}300$. Il motivo è che i pesi di una riga non sommano a uno (in
quella del nodo 3 la somma è $1{,}07$): ogni iterazione non calcola una media
ma una somma pesata, che può alzare il livello generale dei valori. Ciò che la
GCN garantisce è che, ripetendo il passo, le differenze di partenza si
consumino, e non che ogni nodo si avvicini ai suoi vicini a ogni singolo passo.
Il livellamento si vedrà avvenire, iterazione dopo iterazione, su questi stessi
quattro numeri.

### Perché normalizzare così

Nel calcolo appena svolto ogni collegamento aveva un proprio peso, sempre
minore di uno, perché i valori erano stati divisi per una quantità legata ai
gradi. Perché non sommare semplicemente i messaggi dei vicini?

`````{tab} Elementare

Prova a fare il riassunto con la sola somma, senza dividere niente. Un nodo con
dieci amici riceve dieci bigliettini e li somma, ottenendo un numero molto
grande; un nodo con due amici ottiene invece un numero piccolo. Dopo qualche
giro i nodi più popolari hanno valori enormi e quelli con pochi amici valori
molto più piccoli, soltanto perché hanno più o meno collegamenti, e non perché
contino di più. La rete finirebbe così per confondere l'essere importante con
l'avere tanti amici.

Dividendo, invece, i valori tornano tutti più o meno sulla stessa scala: che i
bigliettini ricevuti siano dieci o due, conta soprattutto il loro contenuto. Il
«più o meno» è necessario, perché nella catena di poco fa i pesi del nodo 3
sommano a $1{,}07$ e non a $1$, e infatti il suo valore è salito.

La divisione si può fare in due modi. Nel primo chi ascolta divide per il
numero delle voci che sente, cioè ne fa la media. Nel secondo il peso di ogni
collegamento si spartisce fra le due estremità, in parte su chi parla e in
parte su chi ascolta. Così il messaggio di un amico molto popolare arriva più
leggero, perché il suo tempo è diviso fra tante persone: il consiglio di chi
conosce mezzo mondo vale un po’ meno di quello dell'amico che hai solo tu.

[Quanto alla scala i due modi si equivalgono, quindi la scelta dipende da
altro]{.pt-matita}: da come pesa lo stesso collegamento nei suoi due versi.
Prendi una persona popolare che, contando sé stessa, sente dieci voci, e un
solitario che ne sente due, la propria e quella della persona popolare. Con la
media il popolare dà alla voce del solitario un decimo, mentre il solitario dà
a quella del popolare metà: lo stesso collegamento pesa $0{,}1$ in un verso e
$0{,}5$ nell'altro. Con la spartizione pesa $1/\sqrt{10 \cdot 2} \approx 0{,}22$
in tutti e due i versi, e la rubrica resta simmetrica, come il grafo. La GCN
sceglie il secondo modo, e questa simmetria serve alla derivazione da cui la
formula è nata, che si vedrà subito dopo.

`````

`````{tab} Superiore

Le normalizzazioni naturali sono due. Quella per righe,
$\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}$, calcola la media dei vicini: ogni
riga somma a $1$, e la matrice è quella di transizione di un cammino casuale.
La GCN usa invece la normalizzazione simmetrica, $\hat{\mathbf{A}} =
\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$, in cui
il peso dell'arco $(v,u)$ è $1/\sqrt{\tilde{d}_v\,\tilde{d}_u}$ e tiene conto
quindi del grado di *entrambi* gli estremi.

La scala spiega perché si normalizza, ma non quale delle due forme scegliere.
Le due matrici, infatti, sono simili,

$$
\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}} =
\tilde{\mathbf{D}}^{-1/2}\big(\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\big)\tilde{\mathbf{D}}^{1/2},
$$

e hanno quindi esattamente lo stesso spettro, contenuto in $[-1,1]$ e con
massimo pari a $1$. Rispetto alla matrice $\tilde{\mathbf{A}}$ non
normalizzata, che sui nodi di grado alto amplifica i valori senza controllo, la
normalizzazione *in quanto tale* mantiene le attivazioni e i gradienti su una
scala stabile, strato dopo strato. È il legame diretto con il
problema dei gradienti nelle reti profonde, discusso nella {doc}`sezione sulla
backpropagation </RetiNeurali/backpropagation>`.

Questo è l'unico vantaggio che Kipf e Welling rivendicano quando chiamano
*renormalization trick* il passaggio da
$\mathbf{I}_N + \mathbf{D}^{-1/2}\mathbf{A}\,\mathbf{D}^{-1/2}$, che ha
autovalori in $[0,2]$, alla forma
$\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$ con
$\tilde{\mathbf{D}}$ calcolata su $\tilde{\mathbf{A}}$, cappi inclusi. Una
scala stabile, però, non equivale a un'informazione conservata, perché tutto
ciò che non giace lungo l'autovettore dominante svanisce comunque.

La forma simmetrica si distingue per la simmetria stessa: $\hat{\mathbf{A}}$ è
autoaggiunta, quindi ha autovalori reali e una base ortonormale di autovettori,
mentre $\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}$ in generale non è
simmetrica, e i suoi autovettori non sono ortogonali. [È questa proprietà, e
non il controllo delle scale, a rendere agevole la lettura spettrale che
segue]{.pt-matita}. Scomporre un segnale sui nodi nelle sue «frequenze» con
$\mathbf{U}^\top$, moltiplicarle una per una e ricomporre con $\mathbf{U}$
presuppone infatti una base ortonormale. La matrice $\hat{\mathbf{A}}$ ne ha
una nel prodotto scalare ordinario;
$\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}$, che le è simile, ne ha una solo
nel prodotto pesato $\mathbf{x}^\top\tilde{\mathbf{D}}\mathbf{y}$, in cui la
stessa lettura andrebbe rifatta.

La stessa proprietà spiega perché la derivazione spettrale parte dal laplaciano
simmetrico, da cui la forma simmetrica discende. La GCN nasce come
approssimazione al primo ordine di una convoluzione definita nel dominio
spettrale del grafo, cioè dei filtri polinomiali di Čebyšëv di Defferrard,
Bresson e Vandergheynst {cite}`defferrard2016convolutional`. Se si tronca quel
polinomio al primo grado, si approssima con $2$ l'autovalore più grande del
laplaciano ($\lambda_{\max} \approx 2$) e si legano i due coefficienti rimasti,
si ottiene $\mathbf{I}_N + \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$, che
il *renormalization trick* sostituisce con $\hat{\mathbf{A}}$. La
normalizzazione simmetrica emerge così dai calcoli, una volta scelto il
laplaciano simmetrico; partendo da $\mathbf{I}_N - \mathbf{D}^{-1}\mathbf{A}$,
gli stessi passi darebbero $\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}$.
Rispetto al modello originale di Scarselli e colleghi
{cite}`scarselli2009graph`, che iterava fino a un punto fisso, la GCN usa un
numero piccolo di strati e si addestra come qualunque rete profonda.

`````

### Da dove viene la formula: le frequenze di un grafo

[La regola della GCN è ciò che resta di una convoluzione definita sulle
frequenze del grafo dopo due approssimazioni successive]{.pt-matita}, e questa
origine spiega anche il difetto più noto delle GNN, l'oversmoothing.

`````{tab} Elementare

In un'immagine la rapidità con cui i colori cambiano da un punto al punto
accanto si chiama frequenza. La frequenza è bassa dove il colore cambia
lentamente, alta dove ci sono dettagli fitti e bordi netti. Un filtro che sfoca
l'immagine elimina le frequenze alte e conserva quelle basse.

Anche su un grafo la parola frequenza ha un senso preciso, a patto di cambiare
ciò che si osserva: al posto del punto accanto ci sono i vicini sul grafo. Una
configurazione di numeri sui nodi è a bassa frequenza se i nodi collegati
portano valori simili, ad alta frequenza se il valore cambia bruscamente lungo
ogni arco. La configurazione più liscia ha quasi lo stesso valore su ogni nodo
(quasi, perché il valore è un po’ più alto dove i vicini sono di più); la più
irregolare somiglia a una scacchiera, con ogni nodo di segno opposto ai suoi
vicini, per quanto la forma del grafo lo permette.

Queste configurazioni, ordinate dalla più liscia alla più irregolare, si
chiamano **autovettori del laplaciano** del grafo. Torneranno nella sezione sui
Graph Transformer con un compito inatteso: indicare a ogni nodo la sua
posizione nel grafo, come i Transformer indicano a ogni parola la sua posizione
nella frase.

L'equalizzatore di uno stereo scompone la musica in bande, dai bassi agli
acuti, alza alcune bande e ne abbassa altre con un cursore per ciascuna, e poi
ricompone il suono. Sul grafo
le bande sono quelle configurazioni: i numeri sui nodi si scrivono come somma
di configurazioni, un cursore per ciascuna stabilisce quanta parte tenerne, e
alla fine si ricompone il tutto. È ciò che hanno fatto i primi lavori sulle
reti convoluzionali su grafo, con i cursori regolati dall'addestramento.

Questo approccio aveva due difetti. Il primo è il costo: le bande vanno
calcolate in anticipo, e su un grafo grande è un lavoro immane; scomporre e
ricomporre, poi, richiede molti calcoli a ogni passaggio. Inoltre i cursori,
uno per configurazione, sono tanti quanti i nodi, e valgono per quel grafo e
per nessun altro. Il secondo difetto è che muovere un cursore modifica in un
colpo tutto il grafo, mentre il passaparola deve ascoltare soltanto i vicini.

La GCN è l'equalizzatore che resta quando si rinuncia ai cursori liberi. Segue
un'unica regola, tenere i bassi e abbassare gli acuti, e la applica facendo
parlare ogni nodo con i suoi vicini diretti. Questa rinuncia rimedia a tutti e
due i difetti: le bande non vanno più calcolate, e l'informazione si sposta di
un salto per volta, come nel passaparola. Il risultato è un filtro che attenua
le alte frequenze, cioè che smussa le differenze fra vicini.

`````

`````{tab} Superiore

Il laplaciano più semplice è $\mathbf{D} - \mathbf{A}$. È simmetrico, le sue
righe sommano a zero e la sua forma quadratica è $\mathbf{x}^\top (\mathbf{D} -
\mathbf{A})\, \mathbf{x} = \sum_{(u,v) \in E} (x_u - x_v)^2 \ge 0$, quindi è
semidefinito positivo. L'autovalore $0$ ha autovettore $\mathbf{1}$ e compare
tante volte quante sono le componenti connesse del grafo. Normalizzandolo da
entrambi i lati con $\mathbf{D}^{-1/2}$, su un grafo senza nodi isolati, si
ottiene il **laplaciano normalizzato** del grafo,

$$
\mathbf{L} = \mathbf{I}_N - \mathbf{D}^{-1/2} \mathbf{A} \mathbf{D}^{-1/2} = \mathbf{U} \boldsymbol{\Lambda} \mathbf{U}^\top ,
$$

che è simmetrico e semidefinito positivo, quindi diagonalizzabile con
autovettori ortonormali $\mathbf{U}$ e autovalori reali $\lambda_i \ge 0$. Il
limite superiore $\lambda_i \le 2$ discende dalla forma quadratica, perché
$(a-b)^2 \le 2(a^2+b^2)$, e si raggiunge solo se il grafo ha una componente
bipartita.

Chiamare «frequenze» gli autovalori ha un fondamento preciso, che si legge
nella **forma quadratica** del laplaciano normalizzato:

$$
\mathbf{x}^\top \mathbf{L} \mathbf{x} = \sum_{(u,v) \in E}
\left( \frac{x_u}{\sqrt{d_u}} - \frac{x_v}{\sqrt{d_v}} \right)^{\!2} ,
$$

dove la somma percorre ogni arco non diretto una volta sola. Si tratta di una
somma di quadrati di differenze lungo gli archi, in cui la differenza è
calcolata fra i valori *divisi per la radice del grado*. In un autovettore con
$\lambda$ piccolo il rapporto $x_u/\sqrt{d_u}$ varia poco fra nodi collegati,
mentre in un autovettore con $\lambda$ grande tende ad alternarsi.

Su un autovettore di norma unitaria questa quantità *è* l'autovalore stesso,
perché coincide con il **quoziente di Rayleigh** $R(\mathbf{x}) =
\mathbf{x}^\top \mathbf{L} \mathbf{x} / \mathbf{x}^\top \mathbf{x}$. La forma
quadratica e il quoziente sono due oggetti distinti, ma su $\lVert \mathbf{x}
\rVert = 1$ dicono la stessa cosa; ed è il quoziente che caratterizza gli
autovalori: ciascuno è il suo valore minimo fra i vettori ortogonali agli
autovettori precedenti (è la forma ricorsiva del principio di minimax).

Su un ciclo, o su una griglia con i bordi periodici, gli autovettori del
laplaciano sono seni e coseni, e questa costruzione si riduce alla trasformata
di Fourier discreta. Su una catena con due estremi gli autovettori di
$\mathbf{D} - \mathbf{A}$ sono soltanto coseni, come nella trasformata del
coseno; quelli del laplaciano normalizzato lo sono quasi, perché i due estremi
hanno un solo vicino.

Definita la trasformata come $\hat{\mathbf{x}} = \mathbf{U}^\top \mathbf{x}$,
un filtro consiste in una moltiplicazione punto per punto nello spettro,
seguita dal ritorno al dominio dei nodi:

$$
g_\theta \star \mathbf{x} = \mathbf{U}\, g_\theta(\boldsymbol{\Lambda})\, \mathbf{U}^\top \mathbf{x} ,
$$

cioè la rete spettrale di Bruna e colleghi {cite}`bruna2014spectral`. Nella
forma con un moltiplicatore libero per ogni frequenza questa rete ha due
difetti. Il primo è il costo: diagonalizzare $\mathbf{L}$ richiede $O(N^3)$
operazioni, una volta sola, e poi ogni filtraggio ne richiede $O(N^2)$, perché
$\mathbf{U}$ è densa; i parametri, inoltre, sono $O(N)$ per filtro, e sono
legati a *quel* grafo. Il secondo difetto è che i filtri non sono localizzati,
perché un $g_\theta(\boldsymbol{\Lambda})$ arbitrario mescola nodi a distanza
qualunque. Gli stessi Bruna e colleghi propongono di recuperare la località
imponendo moltiplicatori che variano in modo liscio con la frequenza, ed è la
strada che il passo successivo rende sistematica.

Entrambi i problemi si risolvono con lo stesso espediente: si approssima
$g_\theta$ con un polinomio di grado $K$ (qui $K$ indica il grado del filtro, e
non il numero di strati della rete), in particolare con i polinomi di
Čebyšëv {cite}`hammond2011wavelets`,

$$
g_\theta(\boldsymbol{\Lambda}) \approx \sum_{k=0}^{K} \theta_k\, T_k(\bar{\boldsymbol{\Lambda}}),
\qquad \bar{\boldsymbol{\Lambda}} = \frac{2}{\lambda_{\max}}\boldsymbol{\Lambda} - \mathbf{I}_N ,
$$

dove $T_k(x) = 2x\,T_{k-1}(x) - T_{k-2}(x)$, $T_0 = 1$, $T_1 = x$, e la barra
indica lo spettro riscalato in $[-1, 1]$ (la tilde resta riservata ai cappi).
I vantaggi sono due: il primo è che, poiché
$\mathbf{U} f(\boldsymbol{\Lambda}) \mathbf{U}^\top = f(\mathbf{L})$ per
qualunque polinomio $f$, gli autovettori scompaiono dal calcolo. Restano
soltanto prodotti fra la matrice sparsa $\mathbf{L}$ e un vettore, uno per
grado, cioè $O(K|E|)$ operazioni per filtraggio invece di $O(N^2)$, senza la
diagonalizzazione iniziale; e i parametri sono $K+1$ per filtro, qualunque sia
il grafo. Il secondo vantaggio è che una potenza $\mathbf{L}^k$ è non nulla in
$(u,v)$ solo se esiste un cammino di lunghezza $\le k$ fra $u$ e $v$. Un
polinomio di grado $K$ è quindi automaticamente **$K$-localizzato**, cioè
coinvolge soltanto i vicini entro $K$ salti. Questo modello è ChebNet
{cite}`defferrard2016convolutional`, ed è già una GNN: la localizzazione, che
nella lettura spaziale era il punto di partenza, qui *emerge* dal troncamento.

L'ultimo passo è di Kipf e Welling {cite}`kipf2017semi`, e consiste nel
rinunciare a quasi tutto. Si pone $K = 1$, cioè un solo salto per strato,
perché la profondità verrà dall'impilare più strati, e si approssima
$\lambda_{\max} \approx 2$, il che trasforma
$\bar{\mathbf{L}} = \frac{2}{\lambda_{\max}} \mathbf{L} - \mathbf{I}_N$ in
$-\mathbf{D}^{-1/2} \mathbf{A} \mathbf{D}^{-1/2}$. Restano due parametri
liberi:

$$
g_{\theta'} \star \mathbf{x} \approx \theta'_0\, \mathbf{x} + \theta'_1 \big(- \mathbf{D}^{-1/2} \mathbf{A} \mathbf{D}^{-1/2}\big) \mathbf{x} .
$$

Legandoli con $\theta = \theta'_0 = -\theta'_1$, per ridurre l'overfitting e
lasciare un solo parametro per canale, si ottiene

$$
g_{\theta} \star \mathbf{x} \approx \theta \big( \mathbf{I}_N + \mathbf{D}^{-1/2} \mathbf{A} \mathbf{D}^{-1/2} \big) \mathbf{x} .
$$

La matrice fra parentesi ha autovalori in $[0, 2]$, e applicarla ripetutamente
fa esplodere i valori. Di qui il *renormalization trick*, che la sostituisce
con $\hat{\mathbf{A}} =
\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$, dove
$\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}_N$ e $\tilde{\mathbf{D}}$ è la
matrice dei gradi di $\tilde{\mathbf{A}}$. Questa è la formula della GCN.

I cappi, d'altra parte, non servono solo a riscalare. Rendono il grafo non
bipartito e, rispetto alla stessa matrice calcolata senza,
$\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$, allontanano da $-1$ il fondo
dello spettro (su una catena di otto nodi il minimo passa da $-1$ a $-0{,}30$,
su un ciclo di otto nodi da $-1$ a $-0{,}33$), cioè smorzano la componente a
frequenza più alta {cite}`wu2019simplifying`. $\hat{\mathbf{A}}$ è quindi un
filtro passa-basso, ed è quello che, applicato molte volte, schiaccia i nodi
gli uni sugli altri. Lo era già $\mathbf{I}_N +
\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$: il *renormalization trick*
conserva questo carattere e riporta gli autovalori entro $1$.

`````

Dalla stessa costruzione discende anche l'oversmoothing.

`````{tab} Elementare

Riprendi la frase di prima: la GCN è un filtro che smussa le differenze fra
vicini. Ogni giro di bigliettini ne cancella un po’, e se i giri sono tanti le
differenze finiscono per sparire.

Lo si vede sulla catena di quattro nodi di poco fa, quella che partiva dai
valori 1, 2, 3 e 4. Ripetendo il giro più volte, sempre senza la ricetta di
riscrittura e senza il ritocco finale, i quattro valori cambiano così:

| dopo | nodo 1 | nodo 2 | nodo 3 | nodo 4 |
|---|---|---|---|---|
| $0$ giri | $1{,}00$ | $2{,}00$ | $3{,}00$ | $4{,}00$ |
| $1$ giro | $1{,}32$ | $2{,}07$ | $3{,}30$ | $3{,}22$ |
| $5$ giri | $1{,}95$ | $2{,}57$ | $2{,}88$ | $2{,}50$ |
| $20$ giri | $2{,}22$ | $2{,}72$ | $2{,}73$ | $2{,}23$ |

Guarda l'ultima riga: il nodo partito da $1$ e quello partito da $4$ sono
arrivati praticamente allo stesso numero, e così i due nodi interni. Delle
differenze di partenza non è rimasto niente. I due valori diversi che si vedono
ancora ($2{,}2$ e $2{,}7$) non dicono più da dove era partito ciascun nodo, ma
soltanto quanti vicini ha: i due nodi di bordo hanno un vicino, i due interni
ne hanno due.

Se a ogni giro ognuno si mescola con i vicini, e i vicini fanno lo stesso con i
loro, dopo un po’ nessuno conserva più niente di suo. Succede come in una
classe in cui tutti copiano un po’ dal
compagno di banco: dopo un'ora i compiti si somigliano tutti, e non si capisce
più chi sapesse davvero la lezione. Due classi in aule separate, invece, si
livellano ciascuna al proprio interno, perché la copiatura non attraversa i
muri, e i due gruppi restano diversi.

La ricetta di riscrittura, che qui abbiamo lasciato da parte, non sempre basta
a salvare le differenze: se moltiplica le schede per numeri grandi ne tiene in
vita qualcuna, se le moltiplica per numeri piccoli il livellamento arriva lo
stesso.

Il livellamento si può anche misurare con un solo numero, che dice quanto
cambiano ancora i valori da un nodo ai suoi vicini, al netto della differenza
dovuta al numero di vicini di ciascuno. Questo numero scende verso zero man
mano che la classe diventa uniforme: sulla catena vale $0{,}058$ all'inizio,
$0{,}026$ dopo un giro, $0{,}002$ dopo cinque giri e meno di un milionesimo dopo
venti.

`````

`````{tab} Superiore

Siano $\lambda_i(\hat{\mathbf{A}})$ gli autovalori dell'operatore appena
ottenuto: stanno in $(-1, 1]$ (il $-1$ lo escludono i cappi), il più grande
vale $1$, e il suo autovettore è $\tilde{\mathbf{D}}^{1/2}\mathbf{1}$, cioè il
vettore delle radici dei gradi. A meno di $\mathbf{W}$ e della non linearità,
uno strato GCN è la moltiplicazione per $\hat{\mathbf{A}}$, e $K$ strati sono
$\hat{\mathbf{A}}^K$, che eleva alla $K$ gli autovalori di $\hat{\mathbf{A}}$.
Le componenti relative agli autovalori di modulo minore di $1$ svaniscono, e
dopo un numero di strati abbastanza grande sopravvive solo la componente lungo
l'autovettore dominante, che è la stessa per tutti i nodi a meno della radice
del loro grado.

(Il risultato vale su un grafo **connesso**. Se le componenti connesse sono più
d'una, l'autovalore $1$ ha molteplicità pari al loro numero, e il collasso
avviene separatamente dentro ciascuna componente. È un caso che si presenta in
pratica, perché un batch di molecole in PyTorch Geometric *è* un unico grafo
sconnesso, con una componente per molecola, e l'oversmoothing non mescola le
molecole fra loro.)

Sulla catena di quattro nodi, con $\mathbf{X} = (1,2,3,4)^\top$, i quattro
autovalori di $\hat{\mathbf{A}}$ valgono $1$, $0{,}729$, $0{,}167$ e
$-0{,}229$. Dopo venti applicazioni di $\hat{\mathbf{A}}$ a $\mathbf{X}$, il
rapporto fra il valore di ogni nodo e la radice del suo grado con cappio vale
$1{,}5714$, $1{,}5724$, $1{,}5739$, $1{,}5748$: i quattro nodi, che partivano da
valori distinti, coincidono ormai nelle prime due cifre decimali.

Il divario fra il rapporto più alto e il più basso è $3{,}4 \cdot 10^{-3}$, e si
riduce come la potenza $K$-esima del secondo autovalore, $0{,}729^K$: dopo
cinquanta applicazioni vale $2{,}6 \cdot 10^{-7}$ e dopo cento
$3 \cdot 10^{-14}$, con una cifra sola perché la doppia precisione non
garantisce più la seconda. Anche a quel punto i quattro numeri restano diversi
fra loro: in doppia precisione li separano ancora un centinaio e mezzo di passi
elementari, dove un passo è il gradino minimo fra due numeri rappresentabili, e
il numero esatto dipende dall'ordine in cui si eseguono le moltiplicazioni. Si
tratta però di una differenza che nessun modello può più usare: moltiplicata
per pesi dell'ordine dell'unità, nello strato successivo della rete resta dello
stesso ordine di grandezza.

Il collasso si misura con un solo numero, il quoziente di Rayleigh del
laplaciano costruito sulla matrice con i cappi,

$$
E(\mathbf{h}) = \frac{\mathbf{h}^\top (\mathbf{I} - \hat{\mathbf{A}})\,\mathbf{h}}{\mathbf{h}^\top \mathbf{h}} ,
$$

cioè un’**energia di Dirichlet** normalizzata. È la forma quadratica della
lettura spettrale: su un grafo connesso si annulla soltanto lungo l'autovettore
dominante, e cresce con la parte del segnale che resta fuori da quella
direzione. Sulla catena vale $5{,}8 \cdot 10^{-2}$ al passo zero,
$2{,}6 \cdot 10^{-2}$ al primo, $2{,}2 \cdot 10^{-3}$ al quinto e
$1{,}7 \cdot 10^{-7}$ al ventesimo.

A rigore l'argomento vale per l'operatore lineare $\hat{\mathbf{A}}^K$, cioè per
la GCN privata di $\mathbf{W}$ e della non linearità. Nella rete completa i pesi
possono contrastare il collasso, ma Oono e Suzuki {cite}`oono2020graph`
dimostrano che avviene comunque quando le norme dei pesi restano
sotto una soglia legata allo spettro di $\hat{\mathbf{A}}$. Per l'operatore
lineare, dunque, il collasso è una conseguenza algebrica; per la rete intera è
un teorema, che vale sotto le sue condizioni.

`````

Questo livellamento si chiama **oversmoothing**, cioè «levigatura eccessiva»,
e la {doc}`sezione su GraphSAGE, GAT e le applicazioni
</GraphNeuralNetwork/architetture-applicazioni>` lo elencherà fra i limiti
delle GNN. Ora però sappiamo che è la conseguenza, per costruzione, di un
filtro che smussa le differenze, detto **filtro passa-basso**, applicato molte
volte. Per questo non c'è nessun errore di programmazione da cercare: bisogna
invece decidere quanti strati usare, oppure cambiare filtro.

Per rifare il calcolo bastano poche righe di codice. Il programma stampa i
quattro valori iterazione dopo iterazione, con la loro energia, poi i quattro
autovalori e il divario che si riduce.

```python
import numpy as np

# la catena 1–2–3–4: adiacenza, cappi, gradi
A = np.array([[0., 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]])
A_tilde = A + np.eye(4)
d = A_tilde.sum(1)                          # gradi col cappio: [2 3 3 2]
A_hat = A_tilde / np.sqrt(np.outer(d, d))   # normalizzazione simmetrica

X = np.array([1., 2., 3., 4.])
for n_iter in (0, 1, 5, 20):
    H = np.linalg.matrix_power(A_hat, n_iter) @ X
    E = H @ (H - A_hat @ H) / (H @ H)       # energia di Dirichlet normalizzata
    print(f"iterazioni {n_iter:>2}: " + "  ".join(f"{v:.2f}" for v in H)
          + f"   energia {E:.1e}")

print("autovalori:", np.round(np.sort(np.linalg.eigvalsh(A_hat))[::-1], 3))
r = (np.linalg.matrix_power(A_hat, 20) @ X) / np.sqrt(d)
print("valore diviso la radice del grado:", np.round(r, 4))
# a 100 iterazioni la seconda cifra del divario dipende dall'ordine dei conti
for n_iter, cifre in ((20, 1), (50, 1), (100, 0)):
    r = (np.linalg.matrix_power(A_hat, n_iter) @ X) / np.sqrt(d)
    print(f"divario fra il più alto e il più basso dopo {n_iter:>3} "
          f"iterazioni: {r.max() - r.min():.{cifre}e}")
```

```text
iterazioni  0: 1.00  2.00  3.00  4.00   energia 5.8e-02
iterazioni  1: 1.32  2.07  3.30  3.22   energia 2.6e-02
iterazioni  5: 1.95  2.57  2.88  2.50   energia 2.2e-03
iterazioni 20: 2.22  2.72  2.73  2.23   energia 1.7e-07
autovalori: [ 1.     0.729  0.167 -0.229]
valore diviso la radice del grado: [1.5714 1.5724 1.5739 1.5748]
divario fra il più alto e il più basso dopo  20 iterazioni: 3.4e-03
divario fra il più alto e il più basso dopo  50 iterazioni: 2.6e-07
divario fra il più alto e il più basso dopo 100 iterazioni: 3e-14
```

## Impilare gli strati: il campo recettivo a $K$ salti

Che cosa succede quando gli strati sono troppi è ormai chiaro. Resta da
spiegare perché, fino a un certo punto, impilare gli strati porta un grande
vantaggio: un solo strato di GCN fa vedere a ogni nodo soltanto i suoi vicini
diretti, e il guadagno vero arriva con gli strati successivi.

`````{tab} Elementare

Nella catena 1–2–3–4 il nodo 1 ha un solo vicino, il nodo 2, e al primo giro
parla soltanto con lui. Nello stesso giro, però, anche il nodo 2 ha parlato con
il nodo 3. Così, al secondo giro, quando il nodo 1 ascolta di nuovo il nodo 2,
nella scheda del nodo 2 c'è già un pezzo del nodo 3. Il nodo 1 non ha mai
«visto» direttamente il nodo 3, eppure ne ha ricevuto l'informazione in due
passi. Al terzo giro arriverebbe anche quella del nodo 4.

Lo stesso accade in una rete convoluzionale, dove impilando i livelli ogni
neurone «vede» una porzione sempre più grande dell'immagine: il suo *campo
recettivo* cresce con la profondità. Sul grafo vale la stessa regola, ma la
distanza si conta in salti: [con $K$ strati, ogni nodo raccoglie informazione
da tutti i nodi che distano al più $K$ passi da lui]{.pt-matita}. La striscia
in basso della {numref}`fig-message-passing` mostra il passaggio da un salto a
due.

Quanti giri servono, allora? Tanti quanti sono i passi che separano un nodo
dall'informazione che gli serve, e in una rete di citazioni o di amicizie i
passi sono pochi: se ognuno ha una decina di amici, in due giri un nodo ha già
sentito un centinaio di persone. Andare oltre senza particolari accorgimenti
peggiora le cose, per due ragioni: il livellamento appena visto, e il fatto che
una pila alta di strati è più difficile da addestrare.

`````

`````{tab} Superiore

Impilare $K$ strati di GCN corrisponde ad applicare $K$ volte l'operatore di
propagazione: [lo stato finale $\mathbf{h}_v^{(K)}$ dipende da tutti i nodi $u$
per cui esiste un cammino di lunghezza $\le K$ fino a $v$]{.pt-matita}. Questo
insieme di nodi è il **campo recettivo** a $K$ salti, analogo al campo
recettivo che nelle CNN cresce con la profondità.

Ne seguono due indicazioni pratiche. La prima è che la profondità va scelta in
base alla distanza, in salti, dell'informazione che serve: sui grafi di
citazioni come Cora bastano due o tre strati, mentre sui compiti in cui
l'informazione sta lontana non bastano (è l’*under-reaching*), e aggiungerne
espone all'over-squashing, di cui parla la {doc}`sezione su GraphSAGE, GAT e le
applicazioni </GraphNeuralNetwork/architetture-applicazioni>`. La seconda è che
andare più in profondità senza accorgimenti peggiora i risultati, per due cause
che si sommano e non sono facili da separare. Quando si applica molte volte
$\hat{\mathbf{A}}$, le rappresentazioni dei nodi di una componente connessa si
avvicinano a vettori che dipendono soltanto dal grado (l’*oversmoothing*), e
una pila profonda è di per sé difficile da addestrare. Kipf e Welling,
nell'appendice del loro lavoro dedicata alla profondità, ottengono il risultato
migliore con due o tre strati e osservano che senza connessioni residue
l'addestramento diventa difficile oltre i sette strati {cite}`kipf2017semi`.

`````

```{figure} ../figures/message-passing.gif
:name: fig-message-passing-animato
:alt: Animazione di un grafo con un nodo centrale v, quattro vicini diretti e quattro nodi a due salti. Alla prima iterazione i messaggi viaggiano nello stesso momento dai vicini diretti verso v e dai nodi esterni verso i vicini; alla seconda viaggiano di nuovo dai vicini verso v, con il colore dei nodi esterni, di cui ora portano anche l'informazione.
:width: 90%

Il campo recettivo che si allarga. All'iterazione $k=1$ a $v$ arrivano solo i
messaggi dei vicini diretti, e nello stesso momento ai vicini arrivano quelli
dei nodi a due salti; all'iterazione $k=2$ i vicini mandano a $v$ un nuovo
messaggio, che contiene ormai anche ciò che hanno ricevuto. Sono disegnati
soltanto i messaggi che vanno verso il centro.
```

La {numref}`fig-message-passing-animato` mostra perché la profondità va scelta
con cura: l'informazione lontana non arriva con un salto, ma transita
attraverso i nodi intermedi. Ogni strato in più la fa passare per un altro
nodo, che la mescola con la propria, e questa mescolanza ripetuta produce, alla
lunga, l'oversmoothing.

## Addestrare: classificare i nodi con poche etichette

Definito lo schema, addestrare una GCN non richiede strumenti nuovi: si misura
quanto la rete sbaglia, si calcola in quale direzione spostare i pesi per
sbagliare meno e li si sposta di un passo in quella direzione. Sono la *loss*,
il *gradiente*, calcolato con la *backpropagation* della {doc}`sezione
omonima </RetiNeurali/backpropagation>`, e la discesa del gradiente; l'unica
cosa che cambia è la forma dei dati.

Il banco di prova classico è **Cora**, un grafo di articoli scientifici. I nodi
sono circa 2700 articoli e gli archi sono le citazioni: c'è un arco ogni volta
che un articolo ne cita un altro, e in tutto gli archi sono circa 5400. Ogni
nodo porta un vettore di 1433 numeri, che indica quali parole compaiono
nell'articolo. Il compito è assegnare a ciascun articolo una di 7 categorie
tematiche.

`````{tab} Elementare

La particolarità è che conosciamo l'argomento di pochissimi articoli (nella
versione standard di Cora appena 20 per categoria, cioè 140 nodi in tutto su
2700) e vogliamo indovinare quello di tutti gli altri. Come si fa con così
poche risposte? Si sfruttano i collegamenti, perché un articolo tende a citare
articoli del suo stesso campo. Lungo le citazioni viaggiano le parole degli
articoli, e dopo due giri ogni articolo porta con sé anche un po’ di quelli che
cita; le venti risposte per categoria servono a insegnare alla rete che cosa
cercare in questo miscuglio. È come indovinare gli hobby di una comitiva
conoscendo quelli di pochi: chi frequenta gli appassionati di scacchi
probabilmente gioca a scacchi anche lui.

La rete viene corretta soltanto sugli errori che commette sui 140 articoli di
cui conosciamo la risposta; per rispondere su quei 140, però, ha dovuto far
circolare l'informazione su tutto il grafo. [Correggendosi sui 140, quindi, la
rete migliora la fila di numeri di tutti gli articoli]{.pt-matita}: anche
quella degli altri, più di duemilacinquecento, per i quali non le abbiamo mai
detto se aveva ragione. Un apprendimento che parte da pochi esempi con la
risposta e da molti senza, qui legati fra loro dal grafo, si chiama
**semi-supervisionato**.

`````

`````{tab} Superiore

In termini formali si tratta di *node classification* semi-supervisionata in
regime transduttivo: durante l'addestramento il grafo intero è visibile,
feature comprese, ma solo un piccolo insieme $\mathcal{V}_{\text{train}}$ di
nodi è etichettato. Una GCN a due strati produce i logit per tutti i nodi,

$$
\mathbf{Z} = \hat{\mathbf{A}}\,\sigma\!\big(\hat{\mathbf{A}}\,\mathbf{X}\,\mathbf{W}^{(0)}\big)\,\mathbf{W}^{(1)},
$$

e la loss è la cross-entropia calcolata sui soli nodi etichettati:

$$
\mathcal{L} = -\sum_{v \in \mathcal{V}_{\text{train}}}
   \sum_{c=1}^{C} y_{vc} \, \log \hat{y}_{vc},
\qquad
\hat{\mathbf{y}}_{v} = \mathrm{softmax}(\mathbf{z}_v),
$$

dove $y_{vc}$ è la componente $c$ dell'etichetta one-hot del nodo $v$ e $C$ è
il numero di classi. Si noti che $\mathbf{z}_v$ dipende, tramite
$\hat{\mathbf{A}}$, dalle feature dell'intero vicinato a due salti: [il
gradiente di $\mathcal{L}$ fluisce quindi all'indietro anche attraverso i nodi
non etichettati]{.pt-matita}, che partecipano all'addestramento pur senza
comparire nella somma.

Nel loro articolo Kipf e Welling ottengono su Cora un'accuratezza
dell’$81{,}5\%$, contro il $75{,}7\%$ del migliore fra i metodi con cui si
confrontano, e dell’$80{,}1 \pm 0{,}5\%$ su suddivisioni casuali dei dati invece
che su quella standard. È un salto ottenuto con appena due strati, $140$ nodi
etichettati e pochi secondi di addestramento, e insieme alla semplicità del
modello ha fatto della GCN il termine di paragone dei lavori successivi.

`````

## Uno strato GCN in PyTorch

Per tradurre in codice la regola
$\mathbf{H}^{(l+1)} = \sigma(\hat{\mathbf{A}}\,\mathbf{H}^{(l)}\,\mathbf{W}^{(l)})$
bastano poche righe. Uno strato è una trasformazione lineare seguita dal
prodotto con l'adiacenza normalizzata, che si calcola una volta sola in
anticipo:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)  # la matrice W

    def forward(self, H, A_hat):
        # H: (N, in_dim) stati dei nodi; A_hat: (N, N) adiacenza normalizzata
        return A_hat @ self.lin(H)  # Â (H W)

class GCN(nn.Module):
    def __init__(self, in_dim, hid, n_classi):
        super().__init__()
        self.gc1 = GCNLayer(in_dim, hid)
        self.gc2 = GCNLayer(hid, n_classi)

    def forward(self, H, A_hat):
        H = F.relu(self.gc1(H, A_hat))  # primo strato + ReLU
        H = self.gc2(H, A_hat)          # secondo strato: logit per nodo
        return H
```

L'addestramento è un normale ciclo di discesa del gradiente, con un solo
accorgimento: la loss si calcola sui soli nodi etichettati, mascherando gli
altri. Per vederlo funzionare senza scaricare Cora basta un grafo inventato:
duecento nodi divisi in due comunità da cento, con archi fitti dentro ciascuna
comunità e radi fra l'una e l'altra, sedici feature i cui valori medi
differiscono appena fra le due comunità, e cinque etichette note per comunità.

Lo stesso addestramento si esegue due volte, una con $\hat{\mathbf{A}}$ e una
con la matrice identità al suo posto, cioè con ogni nodo che ascolta soltanto
sé stesso: è la stessa architettura, privata del grafo. L'esperimento si ripete
con tre semi, perché il grafo, le feature e i pesi iniziali sono casuali, e da
un'estrazione sola non si capirebbe se l'ordine fra le due reti resta lo
stesso.

```python
def prova(modello, X, A_in, y, mask_train):
    opt = torch.optim.Adam(modello.parameters(), lr=0.01, weight_decay=5e-4)
    for epoca in range(200):
        opt.zero_grad()
        logit = modello(X, A_in)                                  # tutti i nodi
        loss = F.cross_entropy(logit[mask_train], y[mask_train])  # etichettati
        loss.backward()                          # backprop su tutto il grafo
        opt.step()
    pred = modello(X, A_in).argmax(1)
    return (pred[~mask_train] == y[~mask_train]).float().mean().item()

N, n_feat = 200, 16
scarti = []
for seme in (0, 1, 2):
    torch.manual_seed(seme)
    # due comunità da 100 nodi: un arco è più probabile dentro che fuori
    y = torch.arange(N) // 100
    P = torch.where(y[:, None] == y[None, :], 0.08, 0.005)
    A = torch.triu((torch.rand(N, N) < P).float(), diagonal=1)
    A = A + A.T
    X = torch.randn(N, n_feat) + 0.3 * y[:, None].float()  # poco informative
    A_t = A + torch.eye(N)
    gradi = A_t.sum(1)
    A_hat = A_t / torch.sqrt(gradi[:, None] * gradi[None, :])
    mask_train = torch.zeros(N, dtype=torch.bool)
    mask_train[[0, 1, 2, 3, 4, 100, 101, 102, 103, 104]] = True  # 5 a testa

    con = prova(GCN(n_feat, 16, 2), X, A_hat, y, mask_train)
    senza = prova(GCN(n_feat, 16, 2), X, torch.eye(N), y, mask_train)
    scarti.append(con - senza)
    print(f"seme {seme}: con il grafo meglio che senza -> {con > senza}")

print("vantaggio di almeno venti punti su tutti e tre:", min(scarti) > 0.20)
```

```text
seme 0: con il grafo meglio che senza -> True
seme 1: con il grafo meglio che senza -> True
seme 2: con il grafo meglio che senza -> True
vantaggio di almeno venti punti su tutti e tre: True
```

[Con tutti e tre i semi la rete che usa il grafo classifica correttamente più
nodi di quella che non lo usa, con un vantaggio di oltre venti punti
percentuali]{.pt-matita}. Le cifre esatte cambiano con il seme e con il
processore, mentre l'ordine resta lo stesso. Dieci etichette su duecento nodi
bastano perché lungo gli archi, fitti dentro le comunità, ogni nodo riceve le
feature di molti nodi simili a lui, e una combinazione pesata di molte feature
rumorose è molto meno rumorosa di una feature sola. Kipf e Welling, su Cora,
aggiungono il dropout e regolarizzano soltanto il primo strato; in questo
esempio il dropout non serve, e la regolarizzazione vale per entrambi gli
strati.

In pratica lo strato non si scrive a mano: la libreria **PyTorch Geometric**
offre `GCNConv`, che aggiunge i cappi e applica la normalizzazione simmetrica
durante il calcolo. Al posto della matrice $\hat{\mathbf{A}}$ intera, lo strato
riceve il grafo in un formato compatto, `edge_index`, che contiene soltanto
l'elenco degli archi ed è di forma `(2, num_archi)` (un collegamento senza
verso vi compare due volte, una per direzione). Sui grafi grandi è la strada
praticabile, perché la $\hat{\mathbf{A}}$ densa non entrerebbe in memoria; una
matrice sparsa andrebbe altrettanto bene, e `edge_index` è proprio l'elenco
delle sue posizioni non nulle, tolti i cappi, che lo strato aggiunge da sé:

```python
from torch_geometric.nn import GCNConv

conv = GCNConv(in_channels=1433, out_channels=16)
# forward: conv(x, edge_index), con x di forma (N, 1433)
```

La GCN, però, tratta tutti gli archi come se fossero dello stesso tipo: ogni
collegamento porta un solo peso, fissato dai gradi, e una sola matrice di pesi
vale per tutti. La scelta è corretta quando gli archi esprimono tutti la stessa
relazione (cita, è amico di, è legato a), ma non lo è più quando su ciascun
arco è scritto un verbo diverso, ed è da qui che comincia la {doc}`sezione sui
knowledge graph
</GraphNeuralNetwork/knowledge-graph>`. Restano poi due domande che la
GCN lascia aperte: che cosa fare se i vicini sono troppi per esaminarli tutti,
e come tener conto del fatto che alcuni contano più di altri. Le affronta la
sezione su GraphSAGE e GAT, con il campionamento dei vicini e i pesi di
attenzione.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il passaparola (*message passing*) aggiorna ogni nodo in tre passaggi,
  ripetuti a ogni giro: ogni vicino passa un bigliettino con ciò che sa, i
  bigliettini si riassumono in un modo che non dipende dall'ordine (somma,
  media, massimo), e il nodo riscrive la propria scheda combinando il
  riassunto con la scheda che aveva già. È lo schema generale, valido per
  quasi tutte le reti su grafo {cite}`gilmer2017neural`.
- La GCN {cite}`kipf2017semi` è la versione più usata. La raccolta dei
  bigliettini segue la rubrica di chi è collegato a chi, in cui ogni nodo
  figura anche come vicino di sé stesso per non dimenticare la propria scheda;
  seguono una ricetta di riscrittura uguale per tutti i nodi, che contiene i
  numeri che la rete impara, e un ritocco finale non lineare.
- I bigliettini non si sommano semplicemente ma si pesano, perché chi ha tanti
  vicini non deve coprire la voce degli altri. Il peso di ogni collegamento si
  spartisce fra chi parla e chi ascolta, a seconda di quanti vicini ha ciascuno
  dei due, e la divisione serve anche a tenere i valori sulla stessa scala,
  giro dopo giro.
- Anche su un grafo si può parlare di frequenze: la frequenza è bassa se i nodi
  collegati portano valori simili, alta se il valore cambia bruscamente lungo
  ogni collegamento. Un giro di GCN è un filtro che attenua le frequenze alte,
  cioè smussa le differenze fra vicini, e la sua formula è ciò che resta di un
  filtro sulle frequenze del grafo, analogo a quelli usati sui suoni e sulle
  immagini, dopo averne tolto il superfluo {cite}`defferrard2016convolutional`.
- Ogni strato in più allarga di un salto la cerchia delle voci che un nodo
  ascolta: con due giri arrivano quelle degli amici degli amici, con tre quelle
  dei loro amici, così come in una rete per immagini il campo visivo di un
  neurone cresce con la profondità. Ogni giro smussa le differenze, e troppi
  giri finiscono per cancellarle: i nodi diventano indistinguibili. È
  l’*oversmoothing*, come nella classe in cui tutti copiano dal compagno di
  banco finché i compiti si somigliano tutti, ed è una conseguenza del metodo
  per costruzione, non un errore di programmazione. Una pila alta di strati è
  anche più difficile da addestrare.
- L'addestramento tipico consiste nell'indovinare la categoria di tutti i nodi
  conoscendola solo per pochissimi (Cora). La rete viene corretta soltanto
  sugli errori commessi su quei pochi, ma per rispondere ha dovuto far
  circolare l'informazione su tutto il grafo, e così impara a rappresentare
  bene anche gli altri nodi.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il message passing aggiorna ogni nodo in tre passaggi ripetuti a ogni strato:
  calcola i messaggi dei vicini, li aggrega con una funzione invariante
  rispetto all'ordine (somma, media, max) e aggiorna lo stato del nodo. È il
  quadro generale delle MPNN {cite}`gilmer2017neural`.
- La GCN {cite}`kipf2017semi` è l'istanza più usata:
  $\mathbf{H}^{(l+1)} = \sigma(\hat{\mathbf{A}}\,\mathbf{H}^{(l)}\,\mathbf{W}^{(l)})$
  con
  $\hat{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$
  e $\tilde{\mathbf{A}} = \mathbf{A}+\mathbf{I}$.
- La normalizzazione impedisce ai nodi di grado alto di dominare e mantiene gli
  autovalori in $[-1,1]$, stabilizzando le scale da uno strato all'altro.
  Questo vale però per entrambe le forme, quella per righe e quella
  simmetrica, che sono matrici simili e hanno lo stesso spettro. La GCN sceglie
  la forma simmetrica perché $\hat{\mathbf{A}}$ è autoaggiunta, quindi ha
  autovettori ortonormali, e ciò rende diretta la lettura spettrale da cui la
  formula discende (filtri di Čebyšëv, {cite}`defferrard2016convolutional`).
- Sul grafo le frequenze hanno un senso preciso: un segnale è a bassa frequenza
  se i nodi collegati portano valori simili, e gli autovalori del laplaciano
  misurano la frequenza. Una convoluzione spettrale con un moltiplicatore per
  frequenza richiede $O(N^3)$ operazioni per la diagonalizzazione e $O(N^2)$
  per ogni filtraggio, con $O(N)$ parametri legati a quel grafo. Troncarla a un
  polinomio di Čebyšëv di grado $K$ ne riduce il costo a $O(K|E|)$ e la rende
  $K$-localizzata; il caso $K=1$ con $\lambda_{\max}\approx 2$, un solo
  parametro per canale e il *renormalization trick* è la GCN.
- Impilare $K$ strati dà a ogni nodo un campo recettivo a $K$ salti, analogo a
  quello che nelle CNN cresce con la profondità. Uno strato GCN è anche un
  filtro passa-basso, e su un grafo connesso applicarlo molte volte lascia
  sopravvivere solo la componente lungo l'autovettore dominante di
  $\hat{\mathbf{A}}$: è l’*oversmoothing*, che per l'operatore lineare è una
  conseguenza algebrica e per la rete intera, con i pesi e le non linearità, un
  teorema che vale sotto le sue condizioni. Lo misura l'energia di Dirichlet
  normalizzata, che tende a zero. Il calo di accuratezza in profondità ha però
  anche un'altra causa, la difficoltà di addestrare una pila alta.
- L'addestramento tipico è la classificazione semi-supervisionata dei nodi
  (Cora): la cross-entropia si calcola sui soli nodi etichettati, ma i
  gradienti fluiscono su tutto il grafo, e l'ottimizzazione è la consueta
  discesa del gradiente.
```

`````
