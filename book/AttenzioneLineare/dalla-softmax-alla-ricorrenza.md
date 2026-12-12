---
titolo_ricerca: "Attenzione lineare: dalla softmax alla ricorrenza"
descrizione: "Come togliere la softmax trasforma l'attenzione in una rete
  ricorrente: il trucco del kernel, l'addestramento in parallelo e il limite
  dell'accumulo."
---
# Dalla softmax alla ricorrenza

Le {doc}`reti ricorrenti </NaturalLanguageProcessing/modelli-sequenza>`, che i
{doc}`Transformer </Transformers/overview>` hanno sostituito, non avevano
nessuno dei due costi dell'attenzione: né il lavoro che cresce come $O(n^2)$
nel numero $n$ dei token, né la memoria della {doc}`KV
cache </Transformers/attenzione-in-pratica>`, che si allunga a ogni token
generato. Leggevano la sequenza un token alla volta, con un costo lineare e uno
stato di dimensione fissa. Tuttavia erano state abbandonate per un difetto
altrettanto grave, la sequenzialità: ogni passo deve aspettare il precedente, e
durante l'addestramento le GPU, costruite per eseguire molti calcoli insieme,
restano in gran parte inattive.

Ci si chiede allora se si possano avere entrambe le cose: il parallelismo dei
Transformer quando il modello impara, e il costo fisso per token delle reti
ricorrenti quando il modello scrive. La risposta nasce da un'osservazione
algebrica elementare, un raccoglimento a fattor comune applicato alla
somiglianza fra query e chiave.

## Il trucco del kernel: una somiglianza che si scompone

L'ostacolo a questo raccoglimento sta nella softmax, e più precisamente nel suo
esponenziale. Per calcolare l'attenzione si misura quanto ogni token somiglia a
ogni altro, con il punteggio $\mathbf{q}_i^\top\mathbf{k}_j$ fra la query del
primo e la chiave del secondo; la softmax prende l'esponenziale di ciascun
punteggio e poi lo normalizza. Il risultato è una tabella con una riga e una
colonna per ciascun token: con mille token, ad esempio, le caselle sono un
milione.

A rendere necessaria la tabella è la forma di questa somiglianza. La funzione
$\exp(\mathbf{q}_i^\top\mathbf{k}_j)$ non si scompone in un fattore che dipende
soltanto dalla query e in uno che dipende soltanto dalla chiave, quindi il
valore di ogni casella va calcolato a parte, coppia per coppia. Si noti che la
normalizzazione non c'entra: la divisione per la somma della riga, che
trasforma i punteggi in pesi, si può eseguire anche senza costruire la tabella,
con un secondo accumulatore, una somma tenuta a parte.

[La via d'uscita è cambiare la misura di somiglianza]{.pt-matita}. Ne serve una
che si scomponga in un fattore dipendente solo dalla query e in uno dipendente
solo dalla chiave, come $\phi(\mathbf{q})^\top\phi(\mathbf{k})$. Una misura di
questo tipo si chiama *kernel*, come nelle
{doc}`SVM </MachineLearning/svm-kernel>`, dove il termine indica una funzione
che assegna un numero a ogni coppia di vettori. La stessa parola indica anche
il filtro delle {doc}`reti convoluzionali </DeepLearning/reti-convoluzionali>`
e il {doc}`programma che gira sulla GPU </GPU/kernel-e-cuda>`, ma si tratta di
oggetti che con questo kernel hanno in comune soltanto il nome. Con un kernel
che si scompone, il prodotto fra matrici con cui si calcola l'attenzione si può
ri-associare, cioè calcolare in un altro ordine, e il numero di operazioni
scende da $O(n^2 d)$ a $O(n d^2)$, dove $d$ è la dimensione di query e chiavi.

`````{tab} Elementare

In una sala ci sono mille persone, una per ogni parola della frase, e ognuna ha
qualcosa da dire alle altre. Se tutte parlano con tutte, le conversazioni sono
$499\,500$, contando una volta sola ogni coppia. La tabella per annotarle ha un
milione di caselle, perché ogni persona ha la sua riga e la sua colonna, sé
stessa compresa. Le conversazioni crescono così in fretta perché l'attenzione
che io presto a te è un numero che nasce dall'incontro fra me e te, e che non
esiste finché non ci siamo incontrati.

Cambiamo ora la regola. All'ingresso ognuno riceve due cartellini, ciascuno con
un numero: uno da mostrare quando ascolta e uno da mostrare quando parla. Da
quel momento l'attenzione che io presto a te è il prodotto fra il numero del
mio cartellino d'ascolto e quello del tuo cartellino da oratore. Il peso *si
scompone* così in due fattori, uno mio e uno tuo, e per conoscerlo non serve
più incontrarsi.

Anna, Bruno e Carla hanno da dire tre numeri: $2$, $5$ e $3$. Davide li
ascolta, e con la vecchia regola doveva incontrarli uno per uno. Dagli incontri
uscivano tre pesi diversi, poniamo $1$, $6$ e $8$, e il suo totale era $1\times
2 + 6\times 5 + 8\times 3$: tre conversazioni e tre caselle della tabella
grande. Con i cartellini, invece, Anna e Bruno parlano con il cartellino $1$,
Carla con il $3$, e Davide ascolta con il $3$. I suoi pesi sono $3$, $3$ e $9$,
e il totale è $3\times 2 + 3\times 5 + 9\times 3 = 48$. Lo stesso $48$ si può
ottenere anche eseguendo le operazioni in un altro ordine.

Nel nuovo ordine, chi parla moltiplica prima quello che ha da dire per il
proprio cartellino da oratore: Anna e Bruno consegnano $2$ e $5$, Carla
$3\times 3 = 9$. Davide moltiplica poi la loro somma per il suo cartellino
d'ascolto: $3\times(2+5+9) = 3\times 16 = 48$. È il raccoglimento a fattor
comune che si studia in seconda media. Quel $16$, inoltre, non dipende da chi
ascolta: chi ascolta con il cartellino $7$ farà $7\times 16$, chi con il $4$
farà $4\times 16$.

Per questo il $16$ si calcola una volta sola. All'ingresso della sala c'è un
**registro**, che corrisponde allo stato di dimensione fissa: chi entra vi
somma il proprio contributo, sempre nelle stesse caselle. Chi ascolta non gira
più per la sala: legge il totale sul registro e lo moltiplica per il proprio
cartellino d'ascolto. Le persone restano mille, ma il registro è uno solo e si
aggiorna una volta per ciascuna di loro: in tutto mille aggiornamenti, invece
di mezzo milione di conversazioni.

Ogni scrittura sul registro richiede tante somme quante sono le sue caselle, e
il numero delle caselle non cambia man mano che la sala si riempie. Se le
persone raddoppiano, raddoppiano anche gli aggiornamenti, mentre le
conversazioni diventerebbero quattro volte tante.

I numeri sui cartellini possono essere piccolissimi, ma mai negativi:
altrimenti chi entra toglierebbe dal registro ciò che gli altri vi hanno
scritto, invece di aggiungere il proprio contributo.

Serve poi un secondo totale. I pesi di Davide ($3$, $3$ e $9$) devono
diventare le fette di una torta, che messe insieme formano la torta intera,
come accadeva con la softmax. Per questo accanto al registro c'è un secondo
foglio, più corto, su cui chi entra somma soltanto il proprio cartellino da
oratore: $1 + 1 + 3 = 5$. Davide moltiplica anche questo totale per il suo $3$
e trova $15$, che è la somma dei suoi pesi; poi divide: $48 / 15 = 3{,}2$. Il
risultato è una media pesata di ciò che i tre avevano da dire ($2$, $5$ e $3$),
e non una somma che cresce man mano che entra gente.

Se il cartellino d'ascolto di Davide valesse zero, anche il totale del secondo
foglio, moltiplicato per quel numero, darebbe zero, e poiché non si può
dividere per zero il meccanismo si bloccherebbe. A zero si può arrivare anche
senza volerlo: un cartellino piccolissimo, scritto con le poche cifre che la
macchina conserva, diventa zero.

In matematica un modo di misurare la somiglianza che si scompone così, un
fattore per chi ascolta e uno per chi parla, si chiama *kernel*: è la stessa
parola delle SVM, dove indica quanto due punti si somigliano. Qui il trucco è
usato al rovescio: nelle SVM il kernel serviva proprio a non scrivere mai i
cartellini, perché la somiglianza si calcolava direttamente, mentre qui i
cartellini si scrivono e si calcolano davvero.

`````

`````{tab} Superiore

Nell'attenzione dei Transformer {cite}`vaswani2017attention` l'uscita non
normalizzata per la query $i$ è una somma dei valori, ciascuno pesato con la
somiglianza esponenziale $\exp(\mathbf{q}_i^\top \mathbf{k}_j)$; il fattore di
scala $1/\sqrt{d}$ si considera assorbito in query e chiavi. La difficoltà è
che questo esponenziale *non si scompone*: non esiste una fattorizzazione
esatta, in dimensione finita, nel prodotto di una funzione della sola
$\mathbf{q}_i$ per una funzione della sola $\mathbf{k}_j$. Lo si vede
riscrivendolo come

$$
\exp(\mathbf{q}^\top\mathbf{k}) = e^{\lVert\mathbf{q}\rVert^2/2}\; e^{-\lVert\mathbf{q}-\mathbf{k}\rVert^2/2}\; e^{\lVert\mathbf{k}\rVert^2/2},
$$

cioè, a meno di due fattori che dipendono ciascuno da un solo argomento, il
{doc}`kernel gaussiano </MachineLearning/svm-kernel>` delle SVM con $\gamma =
1/2$, la cui feature map ha infinite componenti. Nella pratica la si può solo
approssimare con un numero finito di componenti, ed è la strada seguita dalle
*random features* del Performer {cite}`choromanski2021performer`. Se si vuole
un calcolo esatto, quindi, l'esponenziale va valutato per ogni coppia $(i,j)$,
e si ottiene la matrice $n \times n$. La normalizzazione della softmax, invece,
non impone alcun vincolo: è una somma per riga, che si può accumulare a parte e
applicare alla fine.

L'idea di Katharopoulos e colleghi {cite}`katharopoulos2020transformers`
consiste nel sostituire la somiglianza con una che *si scompone*, cioè con un
prodotto scalare fra versioni trasformate della query e della chiave:

$$
\text{sim}(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k}),
$$

dove $\phi$ è una **feature map**, una trasformazione applicata a ciascun
vettore, cioè a ogni riga delle matrici delle query e delle chiavi. In generale
è una funzione $\phi: \mathbb{R}^d \to \mathbb{R}^C$, che può cambiare la
dimensione del vettore. La dimensione $C$ dello spazio delle feature è un
parametro libero (il Performer, ad esempio, sceglie 256 *random features*), e
da essa dipende la dimensione della memoria. Il nome *trucco del kernel* va
letto al rovescio rispetto alle SVM. Nelle SVM il kernel trick evita di
costruire $\phi$, perché $k(\mathbf{x},\mathbf{z}) =
\phi(\mathbf{x})^\top\phi(\mathbf{z})$ si calcola direttamente sulle coordinate
originali; qui, al contrario, è il kernel esatto a impedire di riordinare il
calcolo, e la $\phi$ esplicita, di dimensione finita, si costruisce e si
calcola. Con questa scelta l'uscita per la query $i$ diventa

$$
\mathbf{o}_i = \sum_{j} \big(\phi(\mathbf{q}_i)^\top \phi(\mathbf{k}_j)\big)\, \mathbf{v}_j
    = \sum_{j} \mathbf{v}_j \big(\phi(\mathbf{k}_j)^\top \phi(\mathbf{q}_i)\big)
    = \Big(\underbrace{\sum_{j} \mathbf{v}_j\, \phi(\mathbf{k}_j)^\top}_{\mathbf{S}}\Big)\, \phi(\mathbf{q}_i)
    = \mathbf{S}\,\phi(\mathbf{q}_i),
$$

dove i passaggi sono quattro. Anzitutto il prodotto scalare è simmetrico,
quindi $\phi(\mathbf{q}_i)^\top \phi(\mathbf{k}_j) = \phi(\mathbf{k}_j)^\top
\phi(\mathbf{q}_i)$. Poi questo scalare si sposta a destra del vettore
$\mathbf{v}_j$. A quel punto l’**associatività** del prodotto riscrive ogni
termine come $(\mathbf{v}_j\phi(\mathbf{k}_j)^\top)\phi(\mathbf{q}_i)$. Infine
la distributività permette di raccogliere $\phi(\mathbf{q}_i)$ fuori dalla
somma su $j$: la somma non dipende più dalla query e si condensa in un'unica
matrice $\mathbf{S} = \sum_j \mathbf{v}_j\, \phi(\mathbf{k}_j)^\top \in
\mathbb{R}^{d_v\times C}$, lo stato, che fa da memoria chiave→valore. Qui
$\mathbf{q}_i, \mathbf{k}_j, \mathbf{v}_j$ sono i vettori query, chiave e
valore del token, e $d_v$ è la dimensione del valore. D'ora in avanti, per
semplicità, assumiamo query, chiavi e valori della stessa dimensione $d$ e una
$\phi$ che non cambia dimensione ($C = d$), così che lo stato sia una matrice
$d \times d$. È il caso della feature map che sceglieremo fra poco, ma non il
caso generale.

Le due strade hanno costi molto diversi. Calcolare tutti i prodotti
$\phi(\mathbf{q}_i)^\top \phi(\mathbf{k}_j)$ significa costruire la matrice $n
\times n$, con costo $O(n^2 d)$; costruire $\mathbf{S}$ una volta sola e
applicarla a ogni query costa $O(n d^2)$, perché al posto di una matrice $n
\times n$ si usa una matrice $d \times d$. Quando $n \gg d$, come accade per le
sequenze lunghe, la seconda strada è nettamente più conveniente: il costo passa
da $O(n^2 d)$ a $O(n d^2)$, cioè da quadratico a lineare nella lunghezza. È lo
stesso $O(n d^2)$ delle reti ricorrenti, incontrato nel {doc}`confronto fra
Transformer e RNN </Transformers/confronti>`. In forma matriciale compatta, per
tutte le query insieme, vale l'identità

$$
\big(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\big)\,\mathbf{V} = \phi(\mathbf{Q})\,\big(\phi(\mathbf{K})^\top \mathbf{V}\big),
$$

il cui membro di sinistra è l'espressione
$\text{softmax}(\mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ del capitolo sui
Transformer con $\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top$ al posto
dell'esponenziale dei punteggi e con la normalizzazione omessa.
Senza l'esponenziale il prodotto si può ri-associare, e si calcola per prima la
matrice piccola, $\phi(\mathbf{K})^\top \mathbf{V}$. Si noti che qui i token
stanno sulle righe di $\mathbf{Q}$, $\mathbf{K}$ e $\mathbf{V}$: la matrice
piccola $\phi(\mathbf{K})^\top \mathbf{V}$ è quindi $d \times d_v$, cioè
$\mathbf{S}^\top$ e non $\mathbf{S}$.

Resta da scegliere $\phi$. Serve una feature map che produca somiglianze
positive, perché i pesi si comportino come quelli di una media, e Katharopoulos
e colleghi propongono la più semplice che funzioni:

$$
\phi(x) = \operatorname{elu}(x) + 1,
$$

applicata componente per componente e sempre maggiore di zero, almeno in
aritmetica esatta. Per $x<0$ la funzione vale $\exp(x)$, ma il calcolo passa
per la somma $-1 + \exp(x)$, che in `float32` viene arrotondata a $-1$ appena
$\exp(x)$ scende sotto $2^{-25}$, cioè da $x = -25\ln 2 \approx -17{,}33$ in
giù. Da quel punto $\phi$ vale zero; e poiché la normalizzazione divide per una
somma di prodotti fra questi valori, un denominatore che si annulla è il modo
tipico in cui questa implementazione fallisce.

La softmax aveva anche un denominatore che normalizzava i pesi: lo si conserva
come un secondo accumulatore $\mathbf{z} = \sum_j \phi(\mathbf{k}_j)$, e la
lettura *normalizzata* diventa $\mathbf{o}_i =
\mathbf{S}\,\phi(\mathbf{q}_i) \,/\, \big(\mathbf{z}^\top
\phi(\mathbf{q}_i)\big)$.

`````

## L'attenzione lineare è una RNN

Finora i token erano tutti disponibili insieme. Nei modelli che generano testo
vale una condizione in più: ogni token vede soltanto quelli che lo precedono, e
l'attenzione si dice *causale*. Di conseguenza non c'è più un'unica matrice
di stato $\mathbf{S}$, calcolata alla fine, ma una successione di matrici
$\mathbf{S}_t$: ogni token aggiunge il proprio contributo a quanto hanno
accumulato i precedenti, e le dimensioni della matrice non cambiano. Un
aggiornamento di questo tipo, un passo alla volta e a partire dal valore che lo
stato aveva al passo precedente, si chiama *ricorrenza*, e dà il nome alle reti
ricorrenti che i Transformer avevano soppiantato.

`````{tab} Elementare

Durante una riunione lunga si possono prendere appunti in due modi.

Il primo corrisponde alla KV cache dei Transformer: ogni volta che qualcuno
parla, aggiungi un foglietto alla pila. Non butti via niente, e questo è
comodo, perché hai tutto; ma la pila cresce di un foglietto a ogni parola
nuova, e a fine giornata occupa mezzo tavolo.

Il secondo è un foglio-registro di dimensione fissa. Qui non aggiungi
foglietti, ma aggiorni sempre le stesse caselle: quando qualcuno parla, sommi
il suo contributo a ciò che è già scritto, e [il foglio resta lo stesso foglio,
che tu sia alla decima o alla decimillesima parola]{.pt-matita}. Per rispondere
a una domanda leggi il foglio, invece di rovistare nella pila. Il foglio, però,
non ricorda chi ha parlato per primo: $2 + 5$ fa $7$ come $5 + 2$, e l'ordine
degli interventi si conserva soltanto se qualcuno l'ha scritto dentro ciò che
dice.

L'attenzione lineare prende appunti nel secondo modo, e per questo la sua
memoria non cresce: qualunque sia la lunghezza del testo, il foglio (negli
articoli si chiama *stato*) ha sempre le stesse dimensioni. È la vecchia idea
delle reti ricorrenti, che ritorna sotto un'altra veste.

`````

`````{tab} Superiore

Per vederlo basta riscrivere $\mathbf{S}$ come somma cumulativa fino al passo
$t$:

$$
\mathbf{S}_t = \sum_{i \le t} \mathbf{v}_i\, \phi(\mathbf{k}_i)^\top
    = \mathbf{S}_{t-1} + \mathbf{v}_t\, \phi(\mathbf{k}_t)^\top,
\qquad
\mathbf{z}_t = \mathbf{z}_{t-1} + \phi(\mathbf{k}_t),
$$

e la lettura al passo $t$ usa lo stato corrente:

$$
\mathbf{o}_t = \frac{\mathbf{S}_t\, \phi(\mathbf{q}_t)}{\mathbf{z}_t^\top\, \phi(\mathbf{q}_t)}.
$$

Qui $\mathbf{S}_t \in \mathbb{R}^{d\times d}$ è lo stato, una memoria
chiave→valore che a ogni passo riceve il prodotto esterno $\mathbf{v}_t\,
\phi(\mathbf{k}_t)^\top$, cioè registra il valore $\mathbf{v}_t$ sotto
l'etichetta $\phi(\mathbf{k}_t)$; $\mathbf{z}_t$ è il normalizzatore, che
accumula le chiavi trasformate, e $\mathbf{o}_t$ è l'uscita. La lettura con
$\phi(\mathbf{q}_t)$ è $\mathbf{S}_t \phi(\mathbf{q}_t) = \sum_{i\le t}
\big(\phi(\mathbf{k}_i)^\top\phi(\mathbf{q}_t)\big)\, \mathbf{v}_i$: la query
recupera i valori in proporzione a quanto la sua etichetta somiglia a ciascuna
chiave già scritta.

Il normalizzatore $\mathbf{z}_t$ di Katharopoulos e colleghi trasforma la
lettura in una media pesata, di cui $\mathbf{z}_t^\top \phi(\mathbf{q}_t)$ è il
denominatore. È per questo denominatore che serve la positività di $\phi$: con
pesi positivi il denominatore non cambia segno e non si annulla.

I lavori successivi abbandonano questo normalizzatore. Schlag e colleghi
osservano che può causare instabilità, perché è una somma di termini positivi
che cresce a ogni passo, e dividono invece ogni chiave e ogni query trasformata
per la somma delle sue componenti {cite}`schlag2021linear`. Le architetture
più recenti eliminano il denominatore e applicano una normalizzazione
all'uscita. Senza denominatore la positività non serve più: la lettura
$\mathbf{S}_t\,\phi(\mathbf{q}_t)$ è una combinazione lineare dei valori, con
pesi $\phi(\mathbf{k}_i)^\top\phi(\mathbf{q}_t)$ che possono essere anche
negativi, e la normalizzazione in uscita ne ristabilisce la scala. È la scelta
di RetNet e di GLA, che pongono $\phi$ uguale all'identità
{cite}`sun2023retnet,yang2024gla`, ed è anche la scelta adottata nelle
formule successive: $\phi$ viene assorbita nelle proiezioni che producono
query e chiavi, e $\mathbf{z}_t$ scompare.

Questa ricorrenza è una RNN, con due differenze rispetto alle celle dei
{doc}`modelli di sequenza </NaturalLanguageProcessing/modelli-sequenza>`. La
prima è che lo stato non è un vettore $\mathbf{h}_t$ ma una matrice
$\mathbf{S}_t$, cioè una memoria molto più capiente. La seconda, decisiva, è
che [la transizione di stato è lineare, anzi è l'identità]{.pt-matita}:
$\mathbf{S}_{t-1}$ passa intatto al passo successivo, e gli si somma soltanto
un termine nuovo. Sullo stato non agisce nessuna $\tanh$ né altra
non-linearità, come accade invece in $\mathbf{h}_t = \tanh(\mathbf{W}_{hh}
\mathbf{h}_{t-1} + \dots)$. L'aggiornamento ha costo $O(d^2)$ per token e la
memoria è costante: la matrice $d \times d$ ha la stessa dimensione al decimo
come al milionesimo token.

È questo il senso, volutamente ironico, del titolo dell'articolo di
Katharopoulos e colleghi, *Transformers are RNNs*
{cite}`katharopoulos2020transformers`: con una certa scelta della somiglianza,
un Transformer *è* una rete ricorrente.

L'accumulo puro ha una conseguenza: come l’{doc}`attenzione senza codifiche
posizionali </Transformers/attenzione>`, lo stato $\mathbf{S}_t=\sum_{i\le
t}\mathbf{v}_i\,\phi(\mathbf{k}_i)^\top$ non dipende dall'ordine dei token
passati, perché la somma è commutativa. L'ordine entra in gioco solo se è già
scritto nei vettori $\mathbf{q}$ e $\mathbf{k}$, con una codifica posizionale o
con una convoluzione corta sui token vicini, oppure se lo introduce la
transizione, con un decadimento che fa pesare di più i token recenti. Per
questo RetNet ha un decadimento, RWKV il *token-shift* e DeltaNet una
convoluzione corta dopo le proiezioni {cite}`yang2024deltanet`.

`````

```{figure} ../figures/attenzione-lineare-ricorrenza.svg
:name: fig-attenzione-lineare-ricorrenza
:alt: Due pannelli affiancati. A sinistra l'attenzione classica: a ogni passo da t=1 a t=4 la cache si allunga di una coppia chiave-valore, e la pila cresce verso l'alto passo dopo passo. A destra l'attenzione lineare: quattro riquadri identici, uno per passo, collegati da frecce, ciascuno una matrice di stato S della stessa taglia, aggiornata dal prodotto esterno fra il valore v e la chiave k.
:width: 85%

Due modi di ricordare. A sinistra la memoria dei Transformer, che *cresce* di
una coppia chiave-valore a ogni parola. A destra l'attenzione lineare: un'unica
tabella di numeri, sempre della stessa dimensione, in cui ogni parola somma il
proprio valore sotto la propria chiave, e che si rilegge interrogandola con una
query.
```

La {numref}`fig-attenzione-lineare-ricorrenza` mostra che i due schemi
conservano il passato in modi opposti. La KV cache tiene tutte le coppie
chiave-valore, ma occupa una memoria che cresce; lo stato le comprime in una
matrice di dimensione fissa, e la compressione perde informazione.

## Addestrare in parallelo, generare in ricorrenza

Nella forma causale lo stato si riempie un token alla volta. Quando il testo è
già tutto disponibile, come durante l'addestramento, lo stesso risultato si
può ottenere anche in parallelo, ripartendo il lavoro fra molte unità di
calcolo. In aritmetica esatta le due forme calcolano la stessa funzione, e in
precisione finita differiscono per effetto degli arrotondamenti. [Questa
doppia scrittura, parallela e ricorrente, è la proprietà che interessa in
tutta la famiglia dell'attenzione lineare]{.pt-matita}, e ritorna, con altri
strumenti, nel {doc}`capitolo sugli
State Space Model </StateSpaceModel/overview>`, i modelli che descrivono una
sequenza come un sistema che evolve nel tempo.

```{figure} ../figures/stato-ricorrente.gif
:name: fig-stato-ricorrente
:alt: "Animazione: cinque token entrano uno alla volta in una matrice di stato 3x3; a ogni token la matrice somma un prodotto esterno e le sue celle cambiano valore, ma la matrice resta sempre della stessa dimensione."
:width: 90%

La memoria che si aggiorna parola per parola. A ogni passo i numeri nelle
caselle cambiano, perché vi si somma il contributo della parola appena letta,
ma le caselle restano le stesse: alla quinta parola la tabella è grande quanto
alla prima.
```

La {numref}`fig-stato-ricorrente` mostra il vantaggio dello stato di dimensione
fissa, una memoria che non cresce, ma anche lo svantaggio corrispondente: in
ogni casella si sommano i contributi di token diversi. Quando si rilegge lo
stato, questi contributi si separano di nuovo soltanto se le loro chiavi sono
quasi perpendicolari fra loro (*ortogonali*); altrimenti si mescolano. È il
limite dell'accumulo.

`````{tab} Elementare

Studiare un libro che hai già in mano, tutto intero, è diverso dal raccontare a
voce una storia che stai inventando in quel momento.

Il primo caso corrisponde all'addestramento, quando il modello impara: il testo
esiste già tutto, e puoi aprirlo a metà, dare un capitolo a ciascuna di dieci
persone e finire in un decimo del tempo. È la forma «tutta insieme», quella che
tiene occupata l'intera scheda grafica.

Il secondo caso corrisponde alla generazione, quando il modello scrive: procedi
parola per parola, perché il seguito non esiste ancora e lo stai inventando.
Qui l'unica cosa che conservi è il foglio-registro, che aggiorni a ogni parola
e che non cresce mai.

Le due forme danno lo stesso risultato, e lo si può controllare con Anna, Bruno
e Carla, che lasciano nel registro $2$, $5$ e $9$. Procedendo una parola alla
volta, il registro passa da $2$ a $2 + 5 = 7$ e poi a $7 + 9 = 16$, e dopo ogni
ingresso c'è un totale da leggere: $2$, $7$ e $16$. Nella forma tutta insieme,
invece, ognuno calcola il proprio totale sommando il suo contributo e
quelli di chi è entrato prima: il primo trova $2$, il secondo $2 + 5 = 7$, il
terzo $2 + 5 + 9 = 16$. I numeri sono gli stessi, e nessuno ha dovuto aspettare
nessuno.

Ciascuna forma si usa allora dove conviene: il modello si addestra con quella
che sfrutta tutte le unità di calcolo insieme, e scrive con quella che occupa
sempre la stessa memoria. La KV cache dei Transformer, al contrario, costringe
a portarsi dietro una pila che si allunga a ogni parola generata.

Calcolata in questo modo, però, la forma tutta insieme ha un costo nascosto. Il
terzo somma tre contributi, il millesimo ne somma mille, e in tutto si
torna a circa mezzo milione di somme: è la tabella grande di prima, tagliata a
triangolo perché ognuno guarda soltanto chi è venuto prima. Il registro evitava
la tabella quando bastava un totale solo, letto alla fine; qui ogni parola ha
bisogno del registro com'era al momento del suo ingresso, e i totali da leggere
sono tanti quante le parole.

Una seconda strada sembra risolvere tutto: costruire esplicitamente quei
registri intermedi, uno per parola, e dare a ciascuna delle dieci persone
quello da cui comincia il suo capitolo, così che nessuno debba aspettare
nessuno. I calcoli da fare restano proporzionali alla lunghezza, ma con un
testo di ottomila parole i fogli da scrivere, conservare e rileggere sono
ottomila invece di uno, e il tempo speso a spostarli annulla il guadagno di
lavorare in dieci.

In pratica si sceglie una via di mezzo, il calcolo **a blocchi**: il testo si
divide in blocchi, e dentro ogni blocco si calcola tutto insieme, perché lì le
parole sono poche e la tabella è piccola; poi il registro passa da un blocco al
successivo.

In questo modo procedono in fila solo i blocchi, che sono pochi e grandi,
mentre la maggior parte del lavoro, quella dentro i blocchi, resta in
parallelo. Il risultato non cambia, e il calcolo a blocchi tornerà in molti
dei modelli che seguono.

Fare meno calcoli, però, non rende subito più veloce il modello. Su un testo
corto un'attenzione dei Transformer scritta con cura è ancora più rapida,
perché è stata perfezionata per anni, e un calcolo proporzionale alla lunghezza
la supera solo se è scritto con la stessa cura. Il vantaggio si vede quando il
testo si allunga, perché solo allora il calcolo che cresce in proporzione alla
lunghezza distanzia quello che cresce con il suo quadrato.

`````

`````{tab} Superiore

In addestramento si usa la forma parallela, ma il suo costo dipende da come la
si scrive. La strada più diretta è il prodotto fra matrici *mascherato* dalla
causalità,
$\operatorname{tril}\big(\phi(\mathbf{Q})\phi(\mathbf{K})^\top\big)\mathbf{V}$,
dove $\operatorname{tril}$ conserva il triangolo inferiore, diagonale compresa,
e azzera il resto. Qui la maschera è moltiplicativa. La maschera additiva dei
Transformer, con $-\infty$ sui collegamenti vietati, funziona solo perché la
softmax trasforma $-\infty$ in un peso nullo; senza softmax, un $-\infty$
renderebbe inutilizzabile la somma invece di toglierne un termine. La forma
mascherata è parallela come un Transformer, ma la maschera impedisce di
ri-associare il prodotto, e il costo torna a essere $O(n^2 d)$.

L'alternativa è svolgere la somma cumulativa $\mathbf{S}_t = \sum_{i\le t}
\mathbf{v}_i\,\phi(\mathbf{k}_i)^\top$ come *prefix sum*, cioè come somma
progressiva. L'operazione è associativa, quindi si calcola con uno *scan*
parallelo a costo $O(n d^2)$, lineare. Qui l'ostacolo non è il numero di
operazioni ma la memoria: uno scan deve materializzare tutti gli $n$ stati
intermedi $d \times d$, che occupano $O(n d^2)$ di memoria contro gli $O(d^2)$
della forma ricorrente, e il traffico da e verso la memoria della GPU vanifica
il guadagno del parallelismo. Con $n = 8192$ e $d = 64$ per testa, ad esempio,
si tratta di più di 33 milioni di valori per testa e per strato, contro i 4096
dello stato. Nessuna delle due forme, quindi, è insieme parallela ed economica:
la prima richiede troppe operazioni, la seconda troppa memoria.

Katharopoulos e colleghi addestrano con la forma ricorrente, implementata come
kernel per GPU: il calcolo è sequenziale nel tempo ma parallelo rispetto a
tutto il resto. Riscrivono inoltre il gradiente come somma cumulativa, così da
non dover conservare nessuno stato intermedio.

La soluzione adottata in seguito per conciliare le due esigenze è il calcolo
**a blocchi** (*chunkwise*), proposto da Hua e colleghi nel 2022
{cite}`hua2022flash`: parallelo dentro ogni blocco e ricorrente fra un blocco e
l'altro. Per blocchi di ampiezza $B$ il costo è $O(nBd + nd^2)$, cioè lineare
in $n$. In ogni blocco i due addendi, $B^2 d$ per la parte parallela e $B d^2$
per leggere e aggiornare lo stato, si equivalgono per $B \approx d$, dove il
totale è $O(n d^2)$ come nella forma ricorrente. Blocchi più grandi aumentano
il lavoro dentro il blocco e diminuiscono i passi in sequenza, che sono $n/B$.
Nelle misure di GLA, in particolare, il blocco è di 64 token, con teste di
dimensione 64 {cite}`yang2024gla`. Il calcolo a blocchi è ripreso da RetNet,
descritta nella {doc}`sezione sulle architetture
lineari </AttenzioneLineare/architetture-lineari>`, e da DeltaNet, che compare
nella sezione sulla {doc}`scrittura nella
memoria </AttenzioneLineare/scrivere-nella-memoria>`.

Che il costo sia lineare, però, non garantisce che il modello sia subito più
veloce. L'attenzione softmax dispone di implementazioni che gestiscono con
molta cura il traffico di memoria, e il punto di pareggio dipende
dall'implementazione. In addestramento l'algoritmo a blocchi di GLA, che cura
quel traffico, supera FlashAttention-2 già su sequenze di 1000 token, mentre la
stessa forma a blocchi scritta senza quella cura è nettamente più lenta
{cite}`yang2024gla`. L'algoritmo a blocchi di Mamba-2 (detto SSD) pareggia
FlashAttention-2 intorno ai 2000 token e a 16 000 token è sei volte più veloce
{cite}`dao2024mamba2`. Per questo motivo buona parte del lavoro su queste
architetture riguarda l'implementazione, più che le formule.

In inferenza autoregressiva si usa la forma ricorrente: si aggiorna
$\mathbf{S}_t$ sul posto e si legge $\mathbf{o}_t$, con costo $O(d^2)$ per
token e memoria $O(d^2)$ costante. Non c'è una KV cache che si allunga, perché
lo stato è sempre la stessa matrice $d \times d$. In un Transformer la cache
cresce di una coppia $(\mathbf{k}_t, \mathbf{v}_t)$ per token e per strato, e
il costo di generare l’$n$-esimo token aumenta con la lunghezza del prefisso;
nell'attenzione lineare questo costo resta costante.

Per ogni testa lo stato occupa $d^2$ numeri e la KV cache $2nd$. Quanto alla
memoria, quindi, la ricorrenza conviene da $n > d/2$ (32 token con $d = 64$);
quanto al lavoro per token, $O(d^2)$ contro $O(nd)$, conviene da $n > d$. Se
chiavi e valori sono condivisi fra più teste (GQA, MLA), la cache è più piccola
e il pareggio si sposta più avanti. Per un modello intero il gruppo di MiniMax
colloca il pareggio teorico a qualche migliaio di token, e avverte che in
produzione restano da risolvere la precisione con cui si conserva lo stato e il
riuso dei prefissi già calcolati {cite}`minimax2025m2attention`.

Dallo stato fisso nasce il risultato più citato di Katharopoulos e colleghi:
una generazione fino a circa 4000 volte più veloce. Il valore è misurato
generando immagini CIFAR-10 pixel per pixel ($n = 3072$) e confrontando le
immagini prodotte al secondo con quelle di un Transformer softmax che a ogni
pixel ricalcola l'intero prefisso, cioè senza KV cache. Rispetto allo stesso
Transformer con la cache, che gli autori misurano in appendice, il vantaggio è
di circa 56 volte su CIFAR-10 e di 19 su MNIST ($n = 784$); generando
un'immagine per volta su GPU, scende a 1,14 volte su CIFAR-10 (61,3 secondi
contro 70,4) {cite}`katharopoulos2020transformers`. La memoria costante rende
quindi la generazione più economica, ma di quanto dipende dal termine di
paragone. Del fattore 4000, infatti, un fattore 80 si ottiene già aggiungendo
la sola cache al Transformer softmax, che passa da 0,004 a 0,32 immagini al
secondo su CIFAR-10.

`````

Il passo con cui il modello genera un token si scrive in poche righe. La
variabile `S`, che rappresenta lo stato $\mathbf{S}_t$, entra nella funzione ed
esce sempre con la stessa dimensione, e in tutto il codice non c'è nessuna
lista che si allunga.

```python
import torch
import torch.nn.functional as F

phi = lambda x: F.elu(x) + 1.0   # feature map: sempre positiva

def genera_passo(S, z, q_t, k_t, v_t):
    """Un passo di attenzione lineare, forma ricorrente.
    S: stato d x d (fisso)   z: normalizzatore d   q_t, k_t, v_t: vettori d."""
    pk = phi(k_t)
    S = S + torch.outer(v_t, pk)          # scrivi: S += v_t phi(k_t)^T
    z = z + pk                            # aggiorna il normalizzatore
    pq = phi(q_t)
    o_t = (S @ pq) / (z @ pq)             # leggi: o_t = S phi(q_t) / (z . phi(q_t))
    return o_t, S, z
```

Insieme a `S` la funzione aggiorna `z`, il normalizzatore $\mathbf{z}_t$: un
vettore, anch'esso di dimensione fissa, che somma le chiavi trasformate e il
cui prodotto scalare con $\phi(\mathbf{q}_t)$ dà il totale dei pesi per cui si
divide la lettura. La memoria occupata da `S` non dipende quindi da quanti
token sono già stati generati, ed è questo il vantaggio principale della forma
ricorrente.

## Il limite dell'accumulo

L'aggiornamento $\mathbf{S}_t = \mathbf{S}_{t-1} +
\mathbf{v}_t\,\phi(\mathbf{k}_t)^\top$ è puramente additivo: non cancella e non
corregge nulla di ciò che è già scritto. Ogni token lascia il proprio
contributo, che si somma a quelli dei precedenti e resta per sempre, perché la
transizione è l'identità: a forza di somme, [una memoria di capacità finita si
satura]{.pt-matita}.

`````{tab} Elementare

Se su un foglio-registro continui a sommare senza mai cancellare niente, prima
o poi il foglio diventa illeggibile: le scritte si sovrappongono, e quando
cerchi un'informazione precisa trovi tracce che si confondono fra loro.

Ogni parola scrive sul foglio sotto un'etichetta, il suo cartellino da oratore.
Quando due parole diverse hanno etichette simili, i loro contributi si
mescolano, e rileggendo non distingui più bene quale informazione appartenesse
a quale etichetta. Il disturbo non compare di colpo oltre una certa soglia:
comincia subito, debole, e cresce con il numero di cose che hai scritto.

Il foglio si riempie molto prima di quanto lascerebbe pensare il numero delle
sue caselle, perché un'informazione non occupa una casella sola: quando la
scrivi si distribuisce su tutto il foglio, e la successiva si distribuisce
sopra di essa. Prendi un foglio piccolo, di trentadue righe per trentadue
colonne (nei modelli veri il lato va da sessantaquattro a
duecentocinquantasei). Ha più di mille caselle, ma le etichette che riesce a
tenere separate sono trentadue, quante il suo lato.

La ragione sta nelle etichette. Ognuna è una fila di trentadue numeri, cioè una
direzione, e due etichette non si disturbano soltanto se le loro direzioni sono
del tutto perpendicolari, come i tre spigoli che si incontrano in un angolo
della stanza. Nella stanza le direzioni perpendicolari fra loro sono tre; con
file di trentadue numeri sono trentadue, e non una di più. Le altre caselle non
fanno posto a etichette nuove: servono a scrivere, accanto a ciascuna delle
trentadue etichette, un'informazione di trentadue numeri.

Trentadue, però, è già il caso migliore, e nella pratica non si presenta:
nessuno sceglie le etichette apposta perché siano distinte, è il modello ad
assegnarle, e due parole qualunque finiscono per somigliarsi un po’. Già con
otto informazioni scritte, infatti, la risposta che si rilegge è sbagliata di
circa metà del suo valore, e con trentadue l'errore è grande quanto la risposta
stessa. Da quel punto in poi il dettaglio giusto («di che colore era il
cappotto citato venti pagine fa?») non si ritrova più in modo affidabile.
L'attenzione dei Transformer, quella che conserva tutti i foglietti, ha ancora
quel dettaglio; il registro riassuntivo può averlo perso.

Si può prendere un foglio più grande, ed è una delle scelte di chi progetta il
modello, ma ha un costo: un foglio più largo ha più caselle da aggiornare e da
rileggere a ogni parola, quindi richiede più calcoli e più memoria.
Allargandolo abbastanza si torna a un lavoro pari a quello di un Transformer, e
il vantaggio che si cercava svanisce. Per questo l'obiettivo diventa un altro:
tenere il foglio piccolo e imparare a scriverci meglio.

`````

`````{tab} Superiore

Il limite riguarda la capacità, e discende dalla dimensione finita dello stato.
Lo stato $\mathbf{S}$ è una matrice $d \times d$, e in uno spazio di dimensione
$d$ non esistono più di $d$ vettori mutuamente ortogonali. È il limite di
capacità delle memorie associative lineari, di cui $\mathbf{S} = \sum_j
\mathbf{v}_j\,\phi(\mathbf{k}_j)^\top$ è la *regola di covarianza*. Le reti di
Hopfield moderne, la cui regola di aggiornamento coincide con l'attenzione
softmax, hanno invece una capacità che cresce in modo esponenziale con $d$,
perché, come la KV cache, conservano i ricordi uno per uno invece di sommarli.
Il confronto con queste reti si trova nel capitolo sui modelli a
energia, nella sezione {doc}`Paesaggi di
oggi </ModelliEnergia/paesaggi-di-oggi>`.

Se le chiavi $\phi(\mathbf{k}_1), \dots$ fossero ortogonali e di norma uno, la
lettura con $\phi(\mathbf{q})$ recupererebbe il valore giusto, senza disturbi,
fino a $d$ associazioni. Ma le chiavi sono prodotte da una proiezione lineare,
non da un'ortogonalizzazione. Con chiavi casuali l’**interferenza**
(*crosstalk*), cioè i residui degli altri valori che il richiamo raccoglie
insieme a quello cercato, non compare a partire da una soglia: cresce da subito
come $\sqrt{N/d}$ con il numero $N$ di associazioni scritte, e a $N \approx d$
vale ormai quanto il valore cercato.

Ad esempio, in $d=32$, con chiavi gaussiane riportate a norma unitaria e valori
gaussiani, l'errore relativo medio del richiamo (media su tutte le chiavi
scritte e su duemila estrazioni) è $0{,}99$ a $N=d$ e $0{,}46$ a $N=d/4$. I
valori concordano con l'andamento atteso $\sqrt{(N-1)/d}$ ($0{,}98$ a $N=d$),
che è $\sqrt{N/d}$ a meno del contributo della chiave che si sta interrogando.
La stessa misura con valori di norma unitaria, nella {doc}`sezione sui limiti
degli State Space Model </StateSpaceModel/panorama-e-limiti>`, dà $0{,}98$, e
il centesimo di scarto dipende dal modo di stimarla. Il richiamo pulito
richiede quindi $N$ ben minore di $d$, non semplicemente $N \le d$.

Inoltre, poiché la transizione è l'identità, lo stato non ha modo di
dimenticare, e una scrittura spuria fatta all'inizio continua a disturbare per
sempre. La capacità finita è una delle ragioni per cui l'attenzione lineare
pura resta indietro rispetto all'attenzione softmax nei compiti di richiamo
preciso: la quantità di informazione che si riesce a richiamare cresce con la
dimensione dello stato {cite}`arora2024based`. Un'altra ragione, indipendente
dalla capacità, è che i pesi dell'attenzione lineare sono meno concentrati di
quelli della softmax, che può assegnare quasi tutto il peso a poche chiavi
{cite}`zhang2024hedgehog`.

`````

Quanto sbaglia la memoria si verifica in poche righe di codice: si riempie una
memoria $32\times32$ con $N$ associazioni, la si rilegge con le stesse chiavi
usate per scriverla, e si misura di quanto la risposta si discosta dal valore
giusto.

```python
import numpy as np

def errore_richiamo(N, d=32, prove=2000, seme=0):
    # errore relativo medio nel rileggere N associazioni da una memoria d x d
    rng = np.random.default_rng(seme)
    errori = []
    for _ in range(prove):
        K = rng.standard_normal((N, d))
        K /= np.linalg.norm(K, axis=1, keepdims=True)  # chiavi a norma unitaria
        V = rng.standard_normal((N, d))
        S = V.T @ K                                    # la memoria dopo N scritture
        letto = (S @ K.T).T                            # rileggo con le stesse chiavi
        errori.append((np.linalg.norm(letto - V, axis=1)
                       / np.linalg.norm(V, axis=1)).mean())
    return float(np.mean(errori))

for N in (8, 16, 32):
    print(f"N={N:2d}  errore relativo medio = {errore_richiamo(N):.2f}"
          f"   (andamento atteso ~{np.sqrt((N - 1) / 32):.2f})")
```

```text
N= 8  errore relativo medio = 0.46   (andamento atteso ~0.47)
N=16  errore relativo medio = 0.68   (andamento atteso ~0.68)
N=32  errore relativo medio = 0.99   (andamento atteso ~0.98)
```

I rimedi che conservano la dimensione fissa dello stato sono due: un cancello
di dimenticanza (*forget gate*), come nelle LSTM, e la *delta rule* (regola
delta). Li sviluppa entrambi la sezione {doc}`scrivere meglio nella
memoria </AttenzioneLineare/scrivere-nella-memoria>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Se ogni parola parla con tutte le altre, le conversazioni crescono molto in
  fretta: con mille parole sono quasi mezzo milione. Un registro riassuntivo,
  che ciascuno aggiorna una volta sola, sostituisce questo confronto a due a
  due e riduce il lavoro a mille aggiornamenti, ciascuno con tante somme quante
  sono le caselle del registro, che non cambiano. Il lavoro diventa così
  proporzionale alla lunghezza del testo, ed è questo il significato di costo
  lineare.
- Il registro è un foglio di dimensione fissa: ogni parola vi scrive la propria
  informazione sotto la propria etichetta, e per rispondere a una domanda si
  rilegge il foglio, invece di rovistare nella pila dei foglietti.
- Quando ogni parola guarda soltanto quelle venute prima, come accade quando il
  modello scrive, quel foglio aggiornato e letto parola per parola funziona
  come il riassunto di una vecchia rete ricorrente: si aggiorna sommando,
  richiede lo stesso lavoro a ogni parola e non cresce mai, che si sia alla
  decima o alla milionesima. Da qui l'ironia del titolo *Transformers are RNNs*
  (Katharopoulos e colleghi, 2020).
- Lo stesso risultato si ottiene in due modi. Quando il testo c'è già, come un
  libro che si studia tenendolo in mano, cioè in addestramento, si calcola
  tutto insieme, e in pratica lo si fa a blocchi. Quando il testo si sta
  inventando, come una storia raccontata a voce, cioè in generazione, si
  procede una parola alla volta, senza la pila che si allunga. La stessa
  doppia natura tornerà con gli State Space Model.
- Il difetto del registro è che somma soltanto: non cancella e non corregge. Le
  scritte si sovrappongono un po’ fin dalla prima riga, e il foglio si riempie
  molto prima di quanto lascerebbe pensare il numero delle sue caselle, perché
  ogni informazione si distribuisce su tutto il foglio. Un foglio di trentadue
  righe per trentadue colonne ha più di mille caselle, ma tiene separate al più
  trentadue etichette, quante il suo lato, e solo se sono scelte nel modo
  migliore. Con etichette qualunque, già con otto informazioni la risposta è
  sbagliata di circa metà del suo valore, e con trentadue l'errore è grande
  quanto la risposta. Si può prendere un foglio più grande, ma aggiunge calcoli
  e memoria a ogni parola, e allargandolo abbastanza si torna al lavoro di un
  Transformer.
- I rimedi sono due: un modo per sbiadire le voci vecchie e un modo per
  correggere invece di sommare alla cieca.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'attenzione softmax ha costo $O(n^2 d)$ perché la somiglianza esponenziale
  $\exp(\mathbf{q}^\top\mathbf{k})$ non si fattorizza in dimensione finita (la
  normalizzazione non c'entra). Sostituendola con una somiglianza
  $\text{sim}(\mathbf{q},\mathbf{k})=\phi(\mathbf{q})^\top\phi(\mathbf{k})$ e
  ri-associando il prodotto, il costo scende a $O(n d^2)$, cioè diventa lineare
  nella lunghezza.
- Il calcolo si condensa in una matrice di stato $\mathbf{S} = \sum_j
  \mathbf{v}_j\,\phi(\mathbf{k}_j)^\top$ di dimensione fissa $d \times d$, una
  memoria chiave→valore che si legge con $\mathbf{S}\,\phi(\mathbf{q})$.
- In forma causale il calcolo è una ricorrenza, $\mathbf{S}_t =
  \mathbf{S}_{t-1} + \mathbf{v}_t\,\phi(\mathbf{k}_t)^\top$, cioè una RNN a
  stato matriciale con transizione lineare (l'identità), aggiornamento $O(d^2)$
  per token e memoria costante. Da qui l'ironia di *Transformers are RNNs*
  (Katharopoulos e colleghi, 2020).
- La stessa funzione ammette due forme: quella parallela per addestrare (in
  pratica a blocchi, con costo $O(nBd + nd^2)$) e quella ricorrente per
  generare a memoria costante, senza la KV cache che invece cresce. La stessa
  dualità tornerà negli State Space Model. Un costo lineare, però, non
  garantisce un modello subito più veloce: il pareggio con un'attenzione
  softmax ben scritta dipende dall'implementazione (in addestramento, da circa
  mille token per l'algoritmo a blocchi di GLA a circa duemila per quello di
  Mamba-2), e il «4000 volte» di Katharopoulos e colleghi è misurato contro un
  Transformer senza KV cache.
- Il difetto dell'accumulo puro è che non dimentica e non corregge. Con chiavi
  casuali l'interferenza (crosstalk) cresce come $\sqrt{N/d}$ fin da subito, e
  a $N \approx d$ eguaglia il segnale: il richiamo pulito richiede $N$ ben
  minore di $d$.
- I rimedi sono due: un gate che dimentica e una delta rule che corregge invece
  di sommare.
```

`````
