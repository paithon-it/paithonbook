---
titolo_ricerca: "Apprendimento supervisionato: regressione e classificazione"
descrizione: "Che cos'è l'apprendimento supervisionato: imparare una funzione da
  esempi con risposta, la differenza fra regressione e classificazione, retta e
  logistica."
---
# Apprendimento supervisionato: regressione e classificazione

Chi affianca per una settimana un agente immobiliare esperto non impara
nessuna formula. Vede centinaia di case già vendute, descritte dai metri
quadri, dal numero di stanze e dal quartiere, e accanto a ciascuna il prezzo
finale. Dopo qualche tempo, davanti a un appartamento mai visto, sa già
proporre una cifra ragionevole: ha imparato da esempi di cui conosceva la
risposta, cioè da esempi etichettati. L'apprendimento supervisionato fa lo
stesso: mostra a un modello abbastanza coppie *domanda-risposta* perché impari
a rispondere anche a domande nuove.

## Imparare una funzione dagli esempi

I dati di partenza sono quasi sempre una tabella, con una riga per ogni
esempio (un appartamento, un'email, un paziente) e una colonna per ogni
caratteristica. Le colonne però non sono tutte dello stesso tipo, e dal tipo
dipendono le operazioni che su una colonna hanno senso:

- una colonna **numerica** contiene numeri che misurano una quantità, e su cui
  somme, differenze e medie hanno senso: i metri quadri di una casa, la sua
  età;
- una colonna **categorica** contiene nomi, senza alcun ordine: il quartiere,
  il colore, la marca. Milano non è maggiore né minore di Roma, e la media fra
  le due non esiste;
- una colonna **ordinale** sta a metà strada: i suoi valori hanno un ordine
  (classe energetica A, B, C; «lieve», «moderato», «grave»), ma non si sa
  quanto disti ciascuno dal successivo.

```{figure} ../figures/feature-label-tipi-dati-ml.svg
:name: fig-tipi-di-feature
:alt: "I tre tipi di feature affiancati con un esempio ciascuno: numerica, come i metri quadri, su cui hanno senso somme e differenze; categorica, come il quartiere, dove i valori sono nomi senza ordine; ordinale, come la classe energetica, dove esiste un ordine ma non una distanza."
:width: 96%

I tre tipi di colonna, uno accanto all'altro, con sotto le operazioni
che ciascuno ammette. Confonderli è
l'errore che porta un modello a calcolare la media fra «Milano» e «Roma».
```

Stabilire a quale dei tre tipi appartenga ciascuna colonna, come in
{numref}`fig-tipi-di-feature`, è la prima decisione di ogni progetto, e la
prende chi prepara i dati, non il modello. Supponiamo, ad esempio, di
assegnare il numero 1 alla città «Milano» e il 2 a «Roma», per poterle
passare a un programma: questa scelta si chiama *codifica a interi*, e rende
la colonna numerica a tutti gli effetti. Di conseguenza, un modello lineare o
basato sulle distanze tratta Roma come il doppio di Milano e considera
possibile un valore intermedio, 1,5: introduce un ordine e delle distanze che
nessuno voleva.

Il rimedio è la codifica *one-hot*, già incontrata per le parole di un
vocabolario nella {doc}`sezione sulla matematica di un modello linguistico
</Matematica/matematica-llm>`: si crea una colonna sì/no per ogni valore
possibile, in modo che nessun valore risulti più grande di un altro, né più
vicino a un altro.

Di ogni appartamento prendiamo tre numeri, sempre nello stesso ordine: i
metri quadri, il numero di stanze e il piano (il quartiere, che è una
categoria, entrerebbe con la codifica one-hot). Un elenco ordinato di numeri
si chiama vettore, ed è lo stesso oggetto della {doc}`sezione sull'algebra
lineare </Matematica/algebra-lineare>`. Lo indichiamo con $\mathbf{x}$, in
grassetto minuscolo, per ricordare che non è un numero solo.

A ciascun appartamento associamo poi un'etichetta $y$, il prezzo. Il
"supervisore" che dà il nome al metodo è questa $y$ nota, cioè la risposta
giusta che qualcuno ha già registrato in passato. Messi uno sotto l'altro, i
vettori di tutti gli appartamenti formano la matrice dei dati $\mathbf{X}$
della sezione sull'algebra lineare, con una riga per esempio e una colonna per
caratteristica; le etichette formano il vettore $\mathbf{y}$.

```{admonition} Una colonna è una direzione, un esempio è un punto
:class: tip


Prendi una tabella con due sole colonne, i metri quadri e le stanze. Puoi
disegnarla su un foglio a quadretti, con i metri quadri sull'asse orizzontale
e le stanze su quello verticale: ogni appartamento diventa un punto, e la
tabella diventa una nuvola di punti. Con tre colonne servirebbe una scatola al
posto del foglio, e i punti starebbero sospesi al suo interno. Con quattro
colonne non si riesce più a disegnarla, ma i calcoli restano identici: si
continua a parlare di punti, di distanze fra punti e di iperpiani che li
separano (che in due dimensioni sono rette).

In generale, ogni colonna della tabella è una direzione dello spazio, e ogni
riga è un punto di quello spazio, che si chiama **spazio delle
caratteristiche** (*feature space*). Una tabella con cento colonne, ad
esempio, descrive punti in uno spazio a cento dimensioni, dove «dimensione»
indica una colonna e nient'altro. Ridurre le dimensioni vuol dire quindi
togliere direzioni, e l'espressione «due esempi vicini» significa «due punti
vicini», cioè due appartamenti simili in tutte le colonne insieme.
```

`````{tab} Elementare

Abbiamo molte coppie *(descrizione, risposta)*: la descrizione è il vettore
$\mathbf{x}$, la risposta è l'etichetta $y$. L'obiettivo è trovare una regola
che, ricevuta una descrizione nuova, indovini la risposta. Chiamiamo questa
regola $f$:

$$
\hat{y} = f(\mathbf{x})
$$

La formula si legge così: dai la descrizione $\mathbf{x}$ alla regola $f$, e
la regola ti restituisce una risposta. È quello che fa un tasto della
calcolatrice (dai un numero al tasto «radice quadrata» e ottieni un
risultato), con la differenza che qui entra un elenco di numeri, e la regola è
tutta da trovare. Il cappello su $\hat{y}$ ricorda che si tratta di una
*previsione*, cioè della stima migliore che il modello sa dare, e non della
risposta vera.

Per giudicare una regola servono due calcoli distinti. Il primo considera un
esempio alla volta, e dice quanto è sbagliata la risposta data a
quell'esempio. Il secondo riunisce tutti questi errori e ne calcola la media,
come il voto di un compito si ricava dai punteggi delle singole domande. Con
dieci esempi ci sono dieci errori singoli e un solo numero riassuntivo; con
diecimila esempi gli errori singoli sono diecimila, e il numero riassuntivo
resta uno. I due calcoli servono in momenti diversi: l'errore singolo dice su
quale esempio la regola sbaglia, la media dice se la regola, nel suo insieme,
sta migliorando. Quella media si chiama *loss*.

Imparare significa scegliere la $f$ che rende quella media la più piccola
possibile sugli esempi già noti, con la speranza che la regola scelta risponda
bene anche su quelli nuovi. Per risparmiare calcoli, la media si può valutare
su un piccolo gruppo di esempi alla volta invece che su tutti, come fa la
discesa stocastica della {doc}`sezione su analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>`.

La $f$, però, non si sceglie fra tutte le regole immaginabili, ma dentro un
catalogo deciso prima di guardare gli esempi. Per il prezzo delle case, il
catalogo potrebbe contenere soltanto le regole del tipo «tanto al metro
quadro, più una cifra fissa», che su un foglio a quadretti disegnano delle
rette. Questo catalogo si chiama **spazio delle ipotesi** (*hypothesis
space*). [Lo spazio delle ipotesi decide che cosa il modello potrà mai
imparare]{.pt-matita}, e lo si può scegliere male in due modi opposti.

Se lo spazio delle ipotesi è troppo povero, la regola buona non c'è, e nessuna
quantità di esempi la fa comparire: fra le rette, ad esempio, non si trova una
curva. Se è troppo ricco, contiene anche regole che indovinano gli esempi noti
per pura coincidenza, e chi sceglie la regola migliore sugli esempi rischia di
prendere una di queste: una formula piena di curve, che passa per i prezzi
delle dieci case note e sull'undicesima sbaglia di centomila euro.

Succede la stessa cosa quando mille persone lanciano una moneta dieci volte:
qualcuna ottiene dieci teste e sembra bravissima, ma alla prova successiva non
fa meglio degli altri. Le persone corrispondono alle regole dello spazio delle
ipotesi, e i dieci lanci alle dieci case note: più regole ci sono, più è
facile che una di loro indovini per caso tutte le case. D'altra parte, il
pericolo diminuisce con il numero degli esempi, perché una coincidenza è molto
più rara su diecimila case che su dieci.

`````

`````{tab} Superiore

Partiamo da un insieme di addestramento di $m$ esempi etichettati,

$$
\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{m},
\qquad \mathbf{x}^{(i)}\in\mathbb{R}^n,
$$

e cerchiamo una funzione $f:\mathcal{X}\to\mathcal{Y}$ che approssimi la
relazione ignota tra ingressi e uscite, con $\hat{y}=f(\mathbf{x})$. La
qualità di $f$ si misura con una **funzione di costo** (*loss*). Con questo
nome si indicano due oggetti, che vanno tenuti distinti: $\ell$ è il costo di
una singola previsione, $\mathcal{L}$ è il costo sull'intero insieme, cioè la
media dei costi delle singole previsioni. L'addestramento è il problema di
ottimizzazione

$$
\theta^\star = \arg\min_{\theta}\ \mathcal{L}(\theta),
\qquad
\mathcal{L}(\theta) = \frac{1}{m}\sum_{i=1}^{m}
\ell\big(f_\theta(\mathbf{x}^{(i)}),\, y^{(i)}\big),
$$

dove $\theta$ sono i parametri del modello. La distinzione fra $\ell$ e
$\mathcal{L}$ diventa necessaria quando il gradiente si calcola su un
sottoinsieme di esempi invece che sull'intero campione. La natura di
$\mathcal{Y}$, infine, distingue i due problemi fondamentali: l'insieme delle
uscite è continuo nella regressione, discreto nella classificazione.

Il minimo non si cerca fra tutte le funzioni da $\mathcal{X}$ a
$\mathcal{Y}$, ma in una famiglia fissata prima di osservare i dati, lo
**spazio delle ipotesi** (*hypothesis space*)
$\mathcal{H} = \{f_\theta : \theta\in\Theta\}$: ad esempio le funzioni affini
per la regressione lineare, gli alberi di profondità limitata, le reti di una
data architettura. Il principio di scegliere in questa famiglia la funzione
che rende minimo il costo medio sul campione si chiama **minimizzazione del
rischio empirico** (*empirical risk minimization*).

[La scelta di $\mathcal{H}$ è un'ipotesi sul problema, formulata prima di
osservare anche un solo esempio]{.pt-matita}, e costituisce la forma più
netta del **bias induttivo** del modello, detta *restriction bias*.
L'altra forma, il *preference bias*, è la preferenza fra funzioni della stessa
famiglia, come quella espressa da una penalità {cite}`mitchell1997machine`.
Si noti che nessuna delle due forme ha a che fare con il termine noto $b$ delle
rette, che pure si chiama *bias*.

L'effetto della scelta di $\mathcal{H}$ si scompone in due errori
{cite}`mohri2018foundations`. Indichiamo con $R(f) =
\mathbb{E}\big[\ell(f(\mathbf{x}), y)\big]$ il costo atteso sulla
distribuzione dei dati, di cui $\mathcal{L}$ è la media campionaria (il
*rischio empirico*), e con $R_{\min}$ il più piccolo costo atteso fra tutte le
funzioni. Si ha

$$
R(f_{\theta^\star}) - R_{\min}
= \underbrace{R(f_{\theta^\star}) - \inf_{f\in\mathcal{H}} R(f)}_{\text{errore di stima}}
+ \underbrace{\inf_{f\in\mathcal{H}} R(f) - R_{\min}}_{\text{errore di approssimazione}} .
$$

Nella notazione dell'Introduzione, dove si massimizzava un'utilità $U=-\ell$,
$R$ corrisponde a $-J$ e $\mathcal{L}$ a $-\hat J$; il numero degli esempi,
che lì si chiamava $n$, qui si chiama $m$, mentre $n$ conta le
caratteristiche.

Osserviamo che, se $\mathcal{H}$ non contiene alcuna funzione vicina alla
relazione vera, l’*errore di approssimazione* resta, e nessuna quantità di dati
lo elimina. Se invece $\mathcal{H}$ è ricca, la funzione che minimizza il costo
sul campione può avere, sulla distribuzione, un costo molto più alto di quello
della migliore funzione di $\mathcal{H}$, e l’*errore di stima* cresce. Più
precisamente, quando tutti i costi empirici distano al più $\varepsilon$ da
quelli veri, il costo atteso della funzione scelta supera quello della migliore
di al più $2\varepsilon$.

Per $\mathcal{H}$ finita, esempi i.i.d. e perdita $\ell$ in $[0,1]$, la
disuguaglianza dell'unione della {doc}`sezione sulla concentrazione
</Matematica/concentrazione>` dà, con probabilità almeno $1-\delta$,
$\varepsilon =
\sqrt{\big(\log\lvert\mathcal{H}\rvert + \log(2/\delta)\big)/(2m)}$ (in quella
sezione il numero di esempi si chiama $n$). A $\delta$ fissato, quindi,
$\varepsilon$ è dell'ordine di $\sqrt{\log\lvert\mathcal{H}\rvert / m}$.
Si tratta di un limite superiore, che cresce con la
ricchezza di $\mathcal{H}$ e diminuisce al crescere di $m$. Le funzioni
affini, gli alberi e le reti, però, sono famiglie infinite: il calcolo che per
queste famiglie sostituisce $\log\lvert\mathcal{H}\rvert$ con la
{doc}`dimensione VC </TeoriaApprendimento/dimensione-vc>` è l'argomento del
{doc}`capitolo sulla teoria dell'apprendimento
</TeoriaApprendimento/overview>`. La {ref}`doppia discesa
<sec-doppia-discesa>` mostra perché, per le reti, la lettura «più ricca, più
errore» non basti.

`````

## Due domande, due problemi

L'apprendimento supervisionato affronta due problemi, che si distinguono per il
*tipo* di risposta. La domanda "Quanto costa questa casa?" chiede un numero su
una scala continua, e si parla di **regressione**. La domanda "Questa email è
spam, sì o no?" chiede un'etichetta scelta in un insieme finito, e si parla di
**classificazione**; le etichette possibili si chiamano **classi** (spam e non
spam sono due classi). [L'impostazione è la stessa, imparare $f$ da coppie
$(\mathbf{x}, y)$, ma la geometria è diversa]{.pt-matita}, come mostra
{numref}`fig-regr-classif`: a sinistra si cerca una linea che *segua* i
punti, a destra una linea che li *separi*.

```{figure} ../figures/regressione-vs-classificazione.svg
:name: fig-regr-classif
:alt: Due pannelli affiancati. A sinistra, uno scatter di punti attraversato da una retta di regressione che ne segue l'andamento crescente. A destra, due nuvole di punti di colore diverso separate da una retta tratteggiata che funge da confine di decisione.
:width: 95%

Due volti dello stesso problema. Nella regressione (sinistra) la retta
*approssima* i dati; nella classificazione (destra) la retta *separa* le classi.
```

Il nome «regressione» non dice che cosa faccia il metodo, e si deve a un caso
della storia. Lo mette in circolazione Francis Galton in un articolo del 1886
{cite}`galton1886regression`, nel quale misura la statura di genitori e figli
e trova che i figli dei genitori alti sono sì più alti della media, ma meno
dei genitori: la statura *regredisce* verso il centro. Galton chiama rette di
regressione quelle che disegna per mostrarlo, e da allora la parola è rimasta
legata alla tecnica invece che al fenomeno. Nomi più appropriati sarebbero
stati «approssimazione di una funzione» o «previsione di un numero»
{cite}`russell2020artificial`.

## La regressione lineare: la retta di best fit

Il modello più semplice, e spesso sorprendentemente efficace, assume che ogni
caratteristica sposti la risposta di una quantità proporzionale al suo valore.
Ad esempio, dieci metri quadri in più aggiungono sempre la stessa cifra,
qualunque sia la superficie di partenza, e una stanza in più aggiunge sempre
la stessa somma, che sia la seconda o la quinta.

La previsione si calcola anche a mano: a ogni caratteristica $x_j$ si associa
un numero $w_j$, il suo peso, che dice di quanto quella caratteristica sposta
la risposta. Si moltiplica ogni caratteristica per il suo peso, si sommano i
prodotti e si aggiunge un termine fisso $b$, che fa da punto di partenza. Con
$n$ caratteristiche si ottiene:

$$
\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b .
$$

Nella formula non compaiono potenze, né caratteristiche moltiplicate fra loro.
Una risposta ottenuta soltanto con moltiplicazioni per i pesi e somme è una
combinazione lineare delle caratteristiche più un termine costante, cioè, in
senso stretto, una funzione affine; in machine learning la si chiama comunque
lineare.

`````{tab} Elementare

Se guarda soltanto i metri quadri, l'agente può usare una regola sola:
duemila euro al metro quadro, più cinquantamila euro di partenza. Secondo
questa regola, un appartamento di $80$ m² costa
$2\,000 \cdot 80 + 50\,000 = 210\,000$ €. Scritta con le lettere, la regola è
una retta:

$$
\hat{y} = w\,x + b
$$

dove $w$ è la pendenza (di quanto sale il prezzo per ogni metro quadro in più)
e $b$ è il punto di partenza. Le rette possibili sono infinite, e l'agente
cerca quella che passa nel modo migliore in mezzo alle case già vendute: la
*retta di best fit* (l'espressione inglese vuol dire «che si adatta meglio», e
in italiano si dice anche retta di regressione).

Per trovarla l'agente apre l'archivio delle vendite. Trova un appartamento di
$80$ m² venduto a $210\,000$ €, il prezzo previsto dalla regola: lo scarto è
zero.
Un altro, di $60$ m², è stato venduto a $160\,000$ €, mentre la regola ne
prevede $170\,000$, diecimila di troppo. Un altro ancora, di $100$ m², è stato
venduto a $260\,000$ €, e la regola ne prevede $250\,000$, diecimila in meno.
Se si sommano gli scarti così come sono, il $+10\,000$ e il $-10\,000$ si
annullano a vicenda, e la regola sembra perfetta pur avendo sbagliato su due
case su tre.

Allora l'agente eleva gli scarti al quadrato, così che nessuno resti
negativo, e ne calcola la media. In migliaia di euro, gli scarti $0$, $+10$ e
$-10$ diventano $0$, $100$ e $100$, e la media è
$(0 + 100 + 100)/3 \approx 67$. Questo $67$ è espresso in migliaia di euro al
quadrato, quindi non è un prezzo, ma serve a confrontare le rette fra loro:
più è piccolo, migliore è la retta.

Il quadrato ha anche un secondo effetto, voluto: uno scarto doppio pesa
quattro volte tanto ($10$ al quadrato fa $100$, $20$ al quadrato fa $400$).
Per questo la media premia la retta che sbaglia di poco su molte case, e non
quella che indovina il prezzo di quasi tutte ma su una sbaglia di molto. Lo
stesso effetto, però, ha un rovescio: una sola casa registrata a un prezzo
assurdo (una vendita fra parenti, uno zero di troppo) ha uno scarto enorme, e
il quadrato lo ingigantisce. Uno scarto dieci volte più grande, infatti, pesa
cento volte tanto. Per ridurre quell'errore, la retta si inclina verso quella
casa sola.

Poiché non può provare tutte le rette, l'agente ne prende una qualsiasi e la
corregge a piccoli passi, come chi scende da una collina nella nebbia: fa un
passo dalla parte in cui il terreno cala, poi un altro dal nuovo punto, e così
via, finché non c'è più discesa. La posizione sul fianco della collina è la
coppia $(w, b)$, e l'altezza è quanto quella retta sbaglia sulle case
dell'archivio.

Nella nebbia la discesa si cerca tastando il terreno col piede. L'agente
invece non ne ha bisogno, perché l'errore è scritto in una formula, e la
pendenza si può calcolare senza muoversi, come quella di una rampa a partire
dalle sue misure. La direzione in cui il terreno sale più ripido si chiama
gradiente, e camminare passo dopo passo nel verso opposto è la discesa del
gradiente.

Chi cammina decide anche la lunghezza del passo, e la scelta è decisiva: a
passi corti si impiega moltissimo tempo, a passi lunghi si scavalca il
fondovalle e si rimbalza da un fianco all'altro. La lunghezza del passo si
chiama learning rate (il *tasso di apprendimento*, $\eta$), e la
{doc}`sezione su discesa del gradiente e learning rate
</RetiNeurali/backpropagation>` spiega come sceglierla.

Di solito, nella nebbia, ci si ferma nella prima conca, senza sapere che oltre
il crinale ce n'era una più profonda. All'agente questo non succede, perché
[con la media degli scarti al quadrato la collina è una scodella con un fondo
solo]{.pt-matita}: da qualunque retta si parta si arriva lì, purché i passi
non siano troppo lunghi. Non tutti i modelli, però, hanno una scodella: per le
reti neurali il terreno è molto più accidentato.

Per una retta, poi, si può anche evitare di camminare: un calcolo diretto dà
i pesi migliori in un colpo solo, e lo si usa finché i dati non sono troppo
grandi. Con migliaia di colonne, o con tanti esempi da non stare in memoria, è
invece la passeggiata a richiedere meno calcolo.

C'è però un problema che non dipende dalla nebbia. Supponi che nell'archivio
la superficie compaia due volte, in metri quadri da una fonte e in centimetri
quadrati da un'altra: il fondo della scodella si allunga allora in un
fondovalle piatto. Infatti duemila euro al metro quadro e niente sull'altra
colonna, oppure mille euro al metro quadro e dieci centesimi al centimetro
quadrato, danno su ogni casa lo stesso prezzo. Su $80$ m², cioè
$800\,000$ cm², la superficie contribuisce al prezzo con $160\,000$ € in tutti
e due i modi.

Di conseguenza, se due colleghi partono da posizioni diverse, ciascuno si ferma
in un punto diverso di quel fondo, con una regola sua. Il calcolo diretto si
blocca, perché i punti più bassi formano una fila intera. I prezzi previsti
restano buoni, ma i pesi non si possono più interpretare, e la frase «i metri
quadri contano duemila euro» perde senso. Lo stesso succede quando le colonne
sono più numerose delle case in archivio: i pesi da stabilire sono molti, e le
vendite da rispettare poche.

`````

`````{tab} Superiore

Con $n$ caratteristiche il modello si scrive come un prodotto scalare più un
termine noto, il bias:

$$
\hat{y} = \mathbf{w}^\top \mathbf{x} + b .
$$

I parametri $\mathbf{w}\in\mathbb{R}^n$ e $b\in\mathbb{R}$ si stimano
minimizzando l’**errore quadratico medio** (*mean squared error*, MSE):

$$
\mathcal{L}(\mathbf{w}, b)
= \frac{1}{m}\sum_{i=1}^{m}\big(\hat{y}^{(i)} - y^{(i)}\big)^2
= \frac{1}{m}\sum_{i=1}^{m}
\big(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\big)^2 .
$$

[$\mathcal{L}$ è convessa in $(\mathbf{w},b)$]{.pt-matita}, quindi non ha
minimi locali che non siano anche globali. Se le colonne della matrice dei
dati, insieme alla colonna costante del bias, sono linearmente indipendenti,
il minimo è anche unico e si ottiene in forma chiusa con le equazioni
normali. Con caratteristiche collineari (basta una caratteristica costante,
che replica la colonna del bias), o con meno esempi che caratteristiche, i
punti di minimo diventano infiniti (un intero sottospazio affine, tutti con
lo stesso valore della loss) e le equazioni normali degenerano.

Indichiamo con $\tilde{\mathbf{X}} \in \mathbb{R}^{m\times(n+1)}$ la matrice
dei dati a cui si aggiunge la colonna di uni; la soluzione è
$(\hat{\mathbf{w}},
\hat{b}) =
(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$,
e la {doc}`sezione su ortogonalità e proiezioni
</Matematica/ortogonalita-proiezioni>` spiega perché la si calcola con una
fattorizzazione QR invece di invertire la matrice. Le equazioni normali si
ottengono annullando il gradiente, $\nabla_{\theta}\mathcal{L} =
\tfrac{2}{m}\tilde{\mathbf{X}}^\top(\tilde{\mathbf{X}}\theta - \mathbf{y}) =
\mathbf{0}$, con $\theta = (\mathbf{w}, b)$, cioè
$\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\,\theta =
\tilde{\mathbf{X}}^\top\mathbf{y}$. In altri termini, i residui sono
ortogonali a ogni colonna, compresa quella costante.

Il costo della forma chiusa è $O(mn^2 + n^3)$, contro $O(mn)$ per un passo di
discesa del gradiente. Per questo motivo, con $n$ nell'ordine delle migliaia,
o con dati che non stanno in memoria, si passa al metodo iterativo,
$\theta \leftarrow
\theta - \eta\,\nabla_\theta\mathcal{L}(\theta)$. Qui $\eta$ è il learning
rate, il primo degli iperparametri di cui tratta la {doc}`sezione
sulla loro ricerca </MachineLearning/iperparametri>`.

Minimizzare l'MSE equivale poi alla stima di massima verosimiglianza sotto il
modello $y = \mathbf{w}^\top\mathbf{x} + b + \varepsilon$ con $\varepsilon \sim
\mathcal{N}(0,\sigma^2)$ indipendenti. È questa l'ipotesi implicita nella
loss, e i modelli lineari generalizzati la allentano. Elevare al quadrato
rende la loss differenziabile ovunque, ma anche sensibile ai valori anomali.
Fra tutte le costanti, quella che minimizza la perdita quadratica è la media,
mentre quella che minimizza la perdita assoluta è la mediana; allo stesso
modo, un solo punto molto lontano sposta la retta dei minimi quadrati molto
più di quella che minimizza l'errore assoluto. La perdita di Huber,
quadratica per scarti vicini a zero e lineare per scarti grandi, è una via di
mezzo fra le due.

`````

La discesa del gradiente, applicata qui a una sola retta, è il metodo con cui
si addestrano quasi tutti i modelli che hanno una loss derivabile, reti
neurali comprese. Per questo la loss ha due compiti: misura quanto la regola
sbaglia e, con il suo gradiente, indica in quale verso spostare i parametri.
In una rete, dove i parametri possono essere milioni, il gradiente si calcola
con un procedimento apposito, la {doc}`backpropagation
</RetiNeurali/backpropagation>`.

## La regressione logistica: dal numero alla probabilità

Per la classificazione la retta da sola non basta. Poiché un modello lavora su
numeri, le due risposte si scrivono per convenzione $0$ («no») e $1$ («sì»):
è una scelta di notazione, e scambiarle cambia solo il segno dei pesi, non le
previsioni.

Scritte così, le risposte mostrano perché la retta non basta: un prezzo può
valere $310\,000$, mentre la risposta a «spam sì/no» vale solo $0$ o $1$, e
una retta produce valori qualsiasi. La **regressione logistica** (il
nome è storico: serve a classificare) risolve il problema in due passi:
calcola un punteggio lineare delle caratteristiche e lo converte in una
probabilità.

`````{tab} Elementare

Arriva un'email, e il filtro ne esamina alcune caratteristiche: quante volte
compare la parola «offerta», quanti collegamenti contiene, se il mittente è in
rubrica. Moltiplica ciascuna caratteristica per il suo peso, somma tutto e
aggiunge il numero di partenza, come per la retta. Il risultato è un punteggio
che può valere qualsiasi cosa, come $-7$ o $+412$.

Poi lo schiaccia dentro una curva a forma di «S», la **sigmoide**, che
trasforma qualunque numero in un numero compreso fra $0$ e $1$. Per farlo usa
le potenze di un numero fisso, $e \approx 2{,}718$ (lo presenta la
{doc}`sezione su analisi e
ottimizzazione </Matematica/analisi-ottimizzazione>`). Al punteggio $2$, ad
esempio, la sigmoide assegna $0{,}88$; al punteggio zero assegna la metà,
$0{,}5$; a $-2$ assegna $0{,}12$.

[Quel numero si legge come una probabilità]{.pt-matita}, cioè come la
sicurezza del filtro che l'email sia spam: $0{,}9$ vuol dire «ci
scommetterei», $0{,}52$ vuol dire «non ne ho idea, ma se proprio devo dico
sì». Per ottenere una risposta netta, però, chi usa il filtro deve fissare un
punto di taglio, di solito $0{,}5$: sopra il taglio la risposta è «sì», sotto
è «no».

I pesi si trovano scendendo di nuovo una collina, ma adesso l'altezza si
misura come in una scommessa: il filtro punta la sua sicurezza e, se sbaglia,
paga una multa tanto più salata quanto più era sicuro. La multa sale di un
gradino ogni volta che la sicurezza data alla risposta giusta si divide per
dieci: un gradino se il filtro le dava una possibilità su dieci, due se gliene
dava una su cento, tre se una su mille. Quando la sicurezza si divide per tre,
la multa sale di circa mezzo gradino, perché dividere due volte per tre è
quasi come dividere una volta per dieci: tre per tre fa nove. Contare le
divisioni per dieci vuol dire calcolare il logaritmo, introdotto nella
{doc}`sezione su analisi e
ottimizzazione </Matematica/analisi-ottimizzazione>`.

Ad esempio, il filtro può dare $0{,}6$ al «sì» per un'email che non era spam.
Alla risposta giusta, il «no», lascia allora $0{,}4$, cioè uno diviso per due e
mezzo, e la multa è di meno di mezzo gradino. Se al «sì» dà
$0{,}99$, al «no» lascia $0{,}01$, cioè uno diviso due volte per dieci: la
multa è di due gradini, cinque volte tanto. Al limite, un filtro sicuro al
cento per cento che sbagliasse pagherebbe una multa illimitata.

Se invece si usasse la media degli scarti al quadrato, come per la retta, il
terreno avrebbe gobbe e ripiani. Quando il filtro è sicurissimo e sbaglia,
infatti, la S è già piatta: spostare i pesi non cambia quasi la sua
sicurezza, e il terreno sembra in piano dove l'errore è più grande. Con la
multa, al contrario, il terreno è una scodella con un fondo solo, tranne in un
caso.

È il caso in cui un confine mette da una parte tutte le email spam e
dall'altra tutte le altre, senza nemmeno un'eccezione. Allora al filtro
conviene essere sempre più sicuro, e per esserlo gli basta ingrandire i pesi:
il terreno scende senza fine, e un fondo non c'è.

Quando le risposte possibili sono più di due, come nella scelta della cartella
in cui mettere l'email (lavoro, amici, promozioni), ogni cartella ha i suoi
pesi e il suo punteggio. Il filtro, per prima cosa, rende positivi i
punteggi, perché una sicurezza sotto zero non esiste. Per farlo eleva lo
stesso $e$ della S a ciascun punteggio (con un altro numero cambierebbe solo
la scala dei pesi): il punteggio più alto resta il più alto, e anche un
punteggio negativo diventa un numero piccolo ma positivo. Poi divide ciascun
risultato per la somma di tutti, in modo che le sicurezze sommino a uno.

Con i punteggi $2$ per il lavoro, $1$ per gli amici e $0$ per le promozioni si
ottengono $7{,}39$, $2{,}72$ e $1$, che sommano a $11{,}11$; le sicurezze sono
quindi $0{,}67$, $0{,}24$ e $0{,}09$. Alzare di uno tutti i punteggi non
cambia niente. Con $3$, $2$ e $1$, infatti, si ottengono $20{,}09$, $7{,}39$
e $2{,}72$, cioè i valori di prima tutti moltiplicati per $e$, e anche la
somma, $30{,}19$, è moltiplicata per lo stesso fattore: nella divisione il
fattore si semplifica, come in una frazione.

In altri termini, conta solo la distanza fra i punteggi, e chi cerca i pesi
trova infinite scelte equivalenti, senza un criterio per preferirne una. Per
questo si fa come con un termometro, che per misurare ha bisogno di uno zero:
le promozioni stanno sempre a zero, e le altre cartelle si misurano a partire
da lì. Un $2$ per il lavoro vuol dire allora che il lavoro è
$e^2 \approx 7{,}39$ volte più probabile delle promozioni, e non due volte.

In particolare, con due sole cartelle, di cui una ferma a zero, si ritrova la
S: i punteggi $2$ e $0$ danno $7{,}39$ e $1$, e $7{,}39$ diviso $8{,}39$ fa
$0{,}88$, lo stesso numero che la S dà al punteggio $2$. Il calcolo delle
potenze divise per il loro totale si chiama *softmax*, e il modello intero si
chiama regressione logistica multinomiale, cioè a più risposte.

Allo stesso modello si arriva anche per un'altra strada, che gli dà un
secondo nome, **massima entropia** (entropia è il nome che la {doc}`teoria
dell'informazione </Matematica/teoria-informazione>` dà alla misura
dell'incertezza). L'idea è di non credere più di quanto dicano i dati. Se fra
le email d'esempio che contengono «offerta» sette su dieci erano promozioni,
il filtro deve dare in media sette su dieci alle promozioni su quelle email;
per tutto il resto, è meglio che si inventi meno convinzioni possibile,
perché una convinzione che i dati non sostengono porta a sbagliare sulle
email nuove.

Senza nessun fatto da rispettare, come quel sette su dieci, la scelta che non
presume niente è dare un terzo a ciascuna cartella; quando i fatti ci sono, il
modo meno convinto di distribuire le sicurezze rispettandoli tutti è quello
delle potenze di $e$. Se poi i fatti
sono netti, perché tutte le email con «offerta» erano promozioni, la
distribuzione meno convinta che li rispetta è la certezza: si ritrova il
confine senza eccezioni, con i pesi che crescono senza fine.

`````

`````{tab} Superiore

Sia $z = \mathbf{w}^\top \mathbf{x} + b$ il punteggio lineare. La sigmoide (o
funzione logistica) è

$$
\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1),
$$

e [interpretiamo $\hat{y} = \sigma(z)$ come $P(y=1 \mid
\mathbf{x})$]{.pt-matita}. La previsione della classe si ottiene con una
soglia pari a $0{,}5$, che equivale a $z = 0$: l'insieme

$$
\{\mathbf{x} : \mathbf{w}^\top \mathbf{x} + b = 0\}
$$

è il **confine di decisione** (*decision boundary*), un iperpiano che divide
lo spazio in due regioni. I parametri si stimano minimizzando la
*cross-entropy*, cioè la log-verosimiglianza negativa di una Bernoulli di
parametro $\hat{y}^{(i)} = \sigma(z^{(i)})$:

$$
\mathcal{L}(\mathbf{w},b) = -\frac{1}{m}\sum_{i=1}^{m}\Big[y^{(i)}\log\hat{y}^{(i)}
+ \big(1-y^{(i)}\big)\log\big(1-\hat{y}^{(i)}\big)\Big].
$$

La cross-entropy è anche un surrogato convesso e derivabile della perdita
0-1, che conta gli errori di classe ma ha gradiente nullo quasi ovunque, e
quindi non si presta alla discesa del gradiente. Grazie a $\sigma'(z) =
\sigma(z)\,(1-\sigma(z))$ il gradiente ha la stessa forma di quello dei minimi
quadrati, $\nabla_{\mathbf{w}}\mathcal{L} =
\frac{1}{m}\sum_i\big(\hat{y}^{(i)} - y^{(i)}\big)\,\mathbf{x}^{(i)}$.
L'hessiana $\frac{1}{m}\sum_i
\hat{y}^{(i)}\big(1-\hat{y}^{(i)}\big)\,\mathbf{x}^{(i)}\mathbf{x}^{(i)\top}$ è
semidefinita positiva, per cui la loss è convessa. L'MSE composto con la
sigmoide, invece, non è convesso, e ha un difetto più grave: il suo gradiente
contiene il fattore $\sigma'(z)$, che si annulla sugli esempi classificati
male con grande sicurezza, e la discesa si ferma dove l'errore è massimo.

Poiché non esiste una forma chiusa, il problema si risolve con il metodo di
Newton (l'IRLS dei modelli lineari generalizzati) o con L-BFGS, che è il
`solver` di default di scikit-learn. Interpretare $\hat{y}$ come probabilità
presuppone un modello ben specificato; la penalità $\ell_2$ che scikit-learn
applica per default, inoltre, restringe i pesi e rende le probabilità meno
estreme. La calibrazione, trattata nella {doc}`sezione sulle metriche
</MachineLearning/metriche>`, misura quanto quei numeri siano attendibili.

Con $K$ classi la **regressione logistica multinomiale** assegna a ogni classe
un vettore di pesi e pone

$$
P(y = k \mid \mathbf{x}) =
\frac{e^{\mathbf{w}_k^\top \mathbf{x} + b_k}}{\sum_{j=1}^{K} e^{\mathbf{w}_j^\top \mathbf{x} + b_j}} ,
$$

cioè la funzione softmax dei punteggi (la {doc}`sezione sulle funzioni di
attivazione </RetiNeurali/funzioni-attivazione>` la riprende come ultimo strato
di una rete).

Osserviamo che aggiungere lo stesso vettore a tutti i $\mathbf{w}_k$, e lo
stesso numero a tutti i $b_k$, non cambia le probabilità; i parametri,
quindi, si identificano fissando una classe di riferimento. Con
$\mathbf{w}_K = \mathbf{0}$ e $b_K = 0$, i log-odds
$\log\big(P(y=k\mid\mathbf{x})/P(y=K\mid\mathbf{x})\big) =
\mathbf{w}_k^\top\mathbf{x} + b_k$ sono lineari. In particolare, per $K = 2$,
nella parametrizzazione libera, si ritrova per $P(y=1\mid\mathbf{x})$ la
sigmoide, con $\mathbf{w} = \mathbf{w}_1 - \mathbf{w}_2$ e $b = b_1 - b_2$. In
scikit-learn, come nell'ultimo strato di una rete, si conservano tutti i $K$
vettori senza fissare alcuna classe; fra le parametrizzazioni equivalenti, la
penalità $\ell_2$ della libreria sceglie quella con
$\sum_k \mathbf{w}_k = \mathbf{0}$.

La loss è la cross-entropy categorica,
$\mathcal{L} = -\frac{1}{m}\sum_{i} \log P(y = y^{(i)} \mid \mathbf{x}^{(i)})$,
che è ancora convessa e ha gradiente

$$
\nabla_{\mathbf{w}_k}\mathcal{L} = \frac{1}{m}\sum_{i=1}^{m}
\Big(P\big(y=k\mid\mathbf{x}^{(i)}\big) - \mathbb{1}\big[y^{(i)}=k\big]\Big)\,
\mathbf{x}^{(i)} ,
$$

e all'ottimo, dove il gradiente si annulla, il modello riproduce sul campione,
classe per classe, le medie empiriche delle $x_s\,\mathbb{1}[y=k]$, con $x_s$
la componente $s$ di $\mathbf{x}$. Queste uguaglianze sono i vincoli del
problema di **massima entropia** condizionata {cite}`berger1996maximum`.

In generale, imponiamo a $P(y \mid \mathbf{x})$ di riprodurre sul campione i
valori attesi empirici di un insieme di feature $f_r(\mathbf{x}, y)$. Fra le
distribuzioni che rispettano questi vincoli, quella di
{doc}`entropia condizionata </Matematica/teoria-informazione>` massima ha la
forma log-lineare
$P(y\mid\mathbf{x}) \propto \exp\big(\sum_r \lambda_r f_r(\mathbf{x}, y)\big)$,
e i moltiplicatori $\lambda_r$ sono le stime di massima verosimiglianza di
quel modello, perché i due problemi sono duali. Scegliendo come feature le
$x_s\,\mathbb{1}[y=k]$ e le $\mathbb{1}[y=k]$, l'esponente vale
$\mathbf{w}_y^\top\mathbf{x} + b_y$, e la forma log-lineare diventa la
softmax. Per questo, nella letteratura sul linguaggio, lo stesso
classificatore è noto con due nomi: regressione logistica multinomiale e
modello a massima entropia.

La dualità richiede però che la verosimiglianza abbia un massimo. In caso di
separazione perfetta la soluzione di massima entropia esiste ancora, ma è
soltanto il limite di modelli log-lineari con moltiplicatori che divergono.
Mohri e colleghi (teorema 13.1) allentano i vincoli e ottengono come problema
duale la verosimiglianza con penalità $\ell_1$; la penalità $\ell_2$ di
scikit-learn corrisponde alla loro variante del §13.8
{cite}`mohri2018foundations`.

`````

```{figure} ../figures/regressione-logistica.svg
:name: fig-sigmoide-soglia
:alt: "La curva sigmoide che sale da zero a uno, con una linea orizzontale tratteggiata alla soglia di 0,5. I punti che cadono sotto la soglia sono assegnati alla classe 0, quelli sopra alla classe 1; vicino alla soglia la curva è ripida, agli estremi si appiattisce."
:width: 84%

Dalla retta alla probabilità. La sigmoide non decide: produce un numero fra
zero e uno, e la decisione arriva dopo, quando si sceglie dove tagliare.
```

Le due operazioni che {numref}`fig-sigmoide-soglia` tiene separate (produrre
un numero, e poi decidere) torneranno nella {doc}`sezione sulle metriche
</MachineLearning/metriche>`. Il punto in cui si taglia si chiama **soglia**,
e il valore $0{,}5$ è una convenzione che si può cambiare. Abbassando la
soglia si segnalano più email come spam: passa meno spam, ma finiscono nel
cestino più messaggi buoni; alzandola succede l'opposto. In altri termini,
nessuno dei due errori sparisce: quando l'uno diminuisce, l'altro aumenta. Per
spostare la soglia non serve riaddestrare il modello, perché cambia soltanto
il punto del taglio.

`````{tab} Elementare

Quando in scikit-learn si scrive soltanto `LogisticRegression()`, senza altre
indicazioni, non si ottiene la regressione logistica «pura», quella fatta di
punteggio, schiacciamento e nient'altro. La libreria aggiunge di sua
iniziativa un freno, che penalizza la complessità: senza avvisare, tiene i
pesi più piccoli di quanto sarebbero.

Quasi sempre il freno è un bene. Con dati così facili che una linea li separa
alla perfezione, infatti, per pagare la multa più bassa il modello non deve
solo indovinare le risposte, ma anche esserne *sicuro*, e per essere più
sicuro gli basta ingrandire i pesi. Un punteggio di $10$ dà una probabilità del
$99{,}995\%$, uno di $100$ ne dà una ancora più vicina a $1$: un motivo per
fermarsi non c'è mai, e senza freno i pesi crescono all'infinito.

L'effetto del freno si vede su quattro punti disposti in modo che una linea li
separi senza incertezze: il peso che si ottiene con le impostazioni di
fabbrica vale circa $1$. Se si chiede di togliere il freno, il
peso diventa quasi nove volte tanto, ma solo perché a un certo punto il
calcolo smette di cercare; se gli si chiede più precisione, il peso cresce
ancora. Il confine fra le due classi, invece, resta dov'era.

La manopola che regola il freno si chiama `alpha`, e più il numero è grande, più
freno c'è. Fino alla versione 1.9 di scikit-learn era `C`, che gira al
contrario: il numero dice quanto freno si toglie, quindi più è grande, meno
freno c'è. La 1.10 accetta ancora `C`, con un avviso. In definitiva, il modello
che la libreria addestra non è quello della definizione: chi confronta i suoi
pesi con quelli della regressione logistica pura, senza saperlo, pensa di aver
sbagliato i conti.

`````

`````{tab} Superiore

Con la sola chiamata `LogisticRegression()`, scikit-learn non calcola la stima
di massima verosimiglianza, ma aggiunge per default una penalità $\ell_2$ sui
pesi, regolata da `alpha=1.0` (fino alla versione 1.9 il parametro era `C`,
l’*inverso* dell'intensità della regolarizzazione, come nelle SVM, cioè
`C=1/alpha`; la 1.10 lo accetta ancora, con un avviso). Il modello stimato
minimizza quindi la cross-entropy più la penalità, e la differenza rispetto
alla stima di massima verosimiglianza è sostanziale.

Consideriamo i quattro punti $x = -2, -1, 1, 2$ con etichette $0, 0, 1, 1$
(una dimensione, linearmente separabili): il coefficiente stimato vale
$1{,}01$ con i default, e chiedendo `C=np.inf` (cioè `alpha=0`) vale $8{,}85$.
Quel valore non ha nulla di particolare, perché è il punto in cui L-BFGS si
ferma con la tolleranza di default, e con `tol=1e-8` sale a $17{,}86$. In caso
di separazione perfetta, infatti, il massimo di verosimiglianza non esiste e i
pesi crescerebbero senza limite; con i default li ferma la penalità, e senza
penalità li ferma soltanto il criterio d'arresto. Chi chiede la stima non
regolarizzata deve quindi sapere che, su dati separabili, il valore ottenuto
dipende dalla tolleranza.

`````

Sui quattro punti il peso si stima prima con la penalità di default (il
freno), poi senza:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

X = np.array([-2.0, -1.0, 1.0, 2.0]).reshape(-1, 1)
y = np.array([0, 0, 1, 1])
print(LogisticRegression().fit(X, y).coef_[0, 0].round(2))   # con il freno
for tol in (1e-4, 1e-8):
    senza = LogisticRegression(C=np.inf, tol=tol).fit(X, y)
    print(tol, senza.coef_[0, 0].round(2))    # senza: dipende dalla tolleranza
```

```text
1.01
0.0001 8.85
1e-08 17.86
```

## Lineare, logistica, Poisson: una famiglia sola

La retta e la logistica rispondono a due domande diverse: la retta dice
*quanto* (un prezzo, una temperatura, un numero qualsiasi), la logistica dice
*sì o no*. Esiste però una terza domanda, altrettanto comune, a cui nessuna
delle due risponde: quante volte? Ad esempio, quanti clienti entrano in
farmacia fra le nove e le dieci, quanti guasti registra una linea in un turno,
quante volte un utente apre l'applicazione in una settimana. Le risposte sono
conteggi: numeri interi e mai negativi, con un'oscillazione che cresce insieme
alla media, una particolarità che la retta non sa gestire.

Usata comunque sui conteggi, la retta fallisce in due modi visibili.
Consideriamo duemila giornate inventate al computer, in modo che la risposta
giusta sia nota in anticipo e si possa controllare se il modello la ritrova.
Su queste giornate la retta migliore prevede un numero negativo di clienti in
duecentoquarantasette casi, una risposta che nessuno può usare. Inoltre i suoi
scarti si aprono a ventaglio, piccoli dove i clienti sono pochi e grandi dove
sono tanti. La media degli scarti al quadrato, il criterio con cui si valuta la
retta, li conta però tutti allo stesso modo, come se lo scarto tipico fosse lo
stesso dappertutto.

Il rimedio conserva il punteggio lineare, ma cambia il modo di leggerlo e la
regola con cui si misura lo scarto. Ripetuta per la terza volta, dopo la retta
e la logistica, l'operazione si rivela sempre la stessa, e definisce una
famiglia: i **modelli lineari generalizzati** (*generalized linear models*),
così chiamati da John Nelder e Robert Wedderburn nel 1972
{cite}`nelder1972generalized`. La {numref}`fig-tre-letture` mette i tre casi
uno accanto all'altro.

```{figure} ../figures/un-punteggio-tre-letture.svg
:name: fig-tre-letture
:alt: In alto le colonne di un esempio entrano in un conto solo, moltiplicate per i loro pesi e sommate, e ne esce un punteggio che può valere qualsiasi cosa. Da lì tre rami. Nel primo il punteggio si legge così com'è, il graficino è una retta a quarantacinque gradi, la distribuzione è la gaussiana, la risposta è un prezzo e lo scarto è lo stesso dappertutto. Nel secondo il punteggio viene schiacciato fra zero e uno da una curva a esse, la distribuzione è la Bernoulli, la risposta è un sì o un no con la sua probabilità e lo scarto è massimo a metà strada. Nel terzo il punteggio è il logaritmo della risposta, il graficino è una curva che sale e non scende mai sotto lo zero, la distribuzione è la Poisson, la risposta è un conteggio e lo scarto va come la radice della media. In fondo: da un ramo all'altro cambiano due sole cose, come si legge il punteggio e con che regola si misura lo scarto.
:width: 96%

Il punteggio è sempre lo stesso calcolo: colonne per pesi, sommate. Cambiano la
funzione che lo legge (così com'è, schiacciato fra zero e uno, oppure preso
come logaritmo della risposta) e la regola con cui si misura lo scarto.
```

`````{tab} Elementare

Il farmacista vuole sapere quanti clienti aspettarsi alle nove del mattino, e
dispone di alcune colonne: che giorno è, che tempo fa, se c'è una promozione
in corso, a che punto è la stagione dell'influenza. Moltiplica ogni colonna
per il suo peso, somma tutto e ottiene il solito punteggio, che può valere
qualsiasi cosa, meno sette o più quattrocento.

Da qui le tre risposte seguono strade diverse. Per un prezzo il punteggio si
legge così com'è; per un sì o no lo si schiaccia fra zero e uno con la curva a
esse. Il farmacista fa una terza cosa: prende il punteggio come logaritmo del
numero di clienti. Per tornare ai clienti fa il calcolo inverso, cioè eleva a
quel punteggio il numero $e$, lo stesso che rendeva positivi i punteggi delle
cartelle. Un numero positivo, elevato a qualunque esponente, anche
negativo, resta positivo, quindi la previsione non può più dire meno tre
clienti.

Cambia però il significato dei pesi. Nel punteggio i pesi si sommano, come
sempre, ma invertire un logaritmo trasforma le somme in prodotti, e sul numero
di clienti ogni peso agisce moltiplicando. Ad esempio, un peso che vale un
mezzo non aggiunge mezzo cliente, ma moltiplica il numero di clienti per la
radice quadrata di $2{,}718$, cioè per $1{,}65$: elevare a un mezzo vuol dire
fare la radice quadrata, perché due mezzi fanno uno. Allo stesso modo il
sabato non aggiunge dodici clienti, ma li raddoppia.

Il farmacista deve anche guardare l'orologio, perché dodici clienti in un'ora
e dodici in una giornata sono due fatti diversi. Per questo, se gli intervalli
in cui si contano i clienti non durano tutti lo stesso tempo, nel punteggio
entra anche il logaritmo della durata, come una colonna con il peso già
fissato a uno, che il modello non impara. Tornando ai clienti, quella colonna
moltiplica la previsione per la durata, e ciò che il modello stima diventa
allora il ritmo, cioè il numero di clienti all'ora.

Resta da cambiare la regola con cui si misura lo scarto, perché un conteggio
non si sparpaglia come un prezzo. Se in media entrano due clienti l'ora, da un
giorno all'altro il numero oscilla fra zero e cinque; se ne entrano cento, fra
ottanta e centoventi. In proporzione l'oscillazione si restringe, mentre in
valore assoluto cresce come la radice della media. Da due a cento, infatti, la
media si moltiplica per cinquanta e l'oscillazione per poco più di sette, che
è la radice di cinquanta. È la regola dei conteggi di eventi che capitano
ciascuno per conto proprio, e porta il nome di Poisson: usarla al posto della
curva a campana completa il modello.

In sintesi, [prezzo, sì o no e clienti sono la stessa macchina con tre
impostazioni]{.pt-matita}, che differiscono soltanto per il modo di leggere il
punteggio e per la regola con cui si misura lo scarto. Anche il modo di
imparare è uno solo: si guarda la differenza fra i clienti venuti e quelli
attesi, e si spingono i pesi nella direzione che la riduce.

I modi di sbagliare sono due. Leggere il punteggio come un logaritmo è una
scelta di chi costruisce il modello, e afferma che gli effetti si
moltiplicano: se in quella farmacia il sabato aggiunge dodici clienti invece
di raddoppiarli, la lettura è sbagliata, e i pesi che se ne ricavano
descrivono effetti che non esistono.

Il secondo modo di sbagliare è più frequente, perché i conteggi reali sono
quasi sempre più irregolari di quanto la regola prometta. Basta che i clienti
arrivino a gruppetti (scende un autobus, è finita la messa) perché
l'oscillazione diventi il doppio di quella prevista. I pesi restano vicini a
quelli veri; la fiducia che il modello dichiara, invece, è eccessiva, e il
farmacista, se le crede, prepara i turni per un'oscillazione che non esiste.

Il rimedio più semplice corregge la fiducia dichiarata e lascia i pesi come
sono; quello che cambia modello aggiunge un numero da stimare, che regola
l'irregolarità separatamente dalla media, e si chiama binomiale negativa.

`````

`````{tab} Superiore

Un modello lineare generalizzato (GLM) si definisce con tre componenti
{cite}`nelder1972generalized`: una **distribuzione** per $y \mid \mathbf{x}$
scelta nella famiglia esponenziale; un **predittore lineare** $\eta =
\mathbf{w}^\top\mathbf{x} + b$ (la lettera usuale nei GLM, che qui non indica
il learning rate); e una **funzione di legame** (*link function*)
$g$ che li mette in relazione, con $g(\mu) = \eta$ e
$\mu = \mathbb{E}[y \mid \mathbf{x}]$.

La **famiglia esponenziale** in forma canonica raccoglie le densità

$$
p(y \mid \theta) = h(y)\,\exp\!\big(\theta\, y - A(\theta)\big),
$$

dove $h$, la misura di base, dipende dalla sola $y$ e vale $1$ per la
Bernoulli e $1/y!$ per la Poisson, mentre $\theta$ è il **parametro naturale**
(una lettera che qui non indica i parametri del modello, che restano
$\mathbf{w}$ e $b$). Il termine $A(\theta) = \log\int h(y)e^{\theta y}\,dy$
(una somma, per le distribuzioni discrete come queste due) è la
**log-partizione**, cioè
il logaritmo della costante che riporta a uno l'integrale della densità, e
dipende da $\theta$. Da $A$ discende tutto, derivando sotto il segno di
integrale (operazione lecita all'interno dell'insieme dei $\theta$ per cui
quell'integrale converge):

$$
A'(\theta) = \mathbb{E}[y], \qquad A''(\theta) = \operatorname{Var}[y] .
$$

Consideriamo tre casi. La gaussiana a varianza unitaria ha $\theta = \mu$ e
$A(\theta) = \theta^2/2$, quindi media $\theta$ e varianza $1$; con una
varianza nota diversa da uno servono $\theta = \mu/\sigma^2$ e
$A(\theta) = \sigma^2\theta^2/2$, oppure la forma con un parametro di
dispersione separato.

La Bernoulli ha $\theta = \log\frac{\mu}{1-\mu}$ (il *logit*) e
$A(\theta) = \log(1+e^{\theta})$, quindi $A'(\theta) = \sigma(\theta)$: la
sigmoide è la derivata della log-partizione. La **distribuzione di Poisson**
descrive il numero di eventi indipendenti in un intervallo fissato, con
$P(y=k) = e^{-\mu}\mu^k/k!$. Ha $\theta = \log\mu$ e $A(\theta) = e^{\theta}$,
da cui $A'(\theta) = A''(\theta) = \mu$: media e varianza coincidono, e
l'ampiezza tipica dell'oscillazione va quindi come $\sqrt{\mu}$.

Il **legame canonico** pone $\theta = \eta$, cioè $g = (A')^{-1}$: identità
per la gaussiana, logit per la Bernoulli, logaritmo per la Poisson. Con questa
scelta, e assumendo le $y_i$ indipendenti date le $\mathbf{x}_i$, la
log-verosimiglianza di $m$ osservazioni è

$$
\log L(\mathbf{w}) = \sum_{i=1}^{m}
\big(\eta_i\, y_i - A(\eta_i)\big) + \text{cost.},
\qquad
\nabla_{\mathbf{w}}\,\log L = \sum_{i=1}^{m}
\big(y_i - \mu_i\big)\,\mathbf{x}_i ,
$$

perché $A'(\eta_i) = \mu_i$.

Osserviamo che [il gradiente ha la stessa forma per tutti e tre i
modelli]{.pt-matita}: il residuo moltiplicato per il vettore delle
caratteristiche, sommato sugli esempi. All'ottimo il gradiente si annulla,
cioè i residui sono ortogonali a ogni colonna; derivando rispetto a $b$ si
ottiene inoltre $\sum_i (y_i - \mu_i) = 0$, cioè la loro somma è nulla (senza
intercetta questa condizione non c'è). È la stessa condizione del primo
ordine dei minimi quadrati, vista nella {doc}`sezione su ortogonalità e
proiezioni </Matematica/ortogonalita-proiezioni>`, ma non la stessa
geometria, perché $\mu_i = A'(\eta_i)$ non appartiene allo span delle colonne
e non c'è alcun teorema di Pitagora da invocare.

Da $A''>0$ discendono due garanzie. In primo luogo, la log-verosimiglianza è
concava in $\mathbf{w}$, quindi non ci sono ottimi locali che non siano
globali, e il massimo, quando esiste, è unico a meno di colonne collineari.
Che esista, però, non è garantito, come mostra la regressione logistica in
caso di separazione perfetta. In secondo luogo, l'hessiana $-\sum_i
A''(\eta_i)\mathbf{x}_i\mathbf{x}_i^\top$ si scrive per mezzo di una matrice
di pesi, e rende il passo di Newton una regressione ai minimi quadrati
pesata, da ripetere a ogni iterazione. È l'algoritmo IRLS del lavoro del
1972, usato ancora oggi da `glm()` di R e da statsmodels, mentre scikit-learn
preferisce un ottimizzatore generico.

I punti di rottura sono tre. Il primo è il legame, che è un'ipotesi di
modello e non un fatto: con il logaritmo gli effetti sono moltiplicativi, e un
fenomeno additivo va modellato con il legame identità e la distribuzione di
Poisson, una combinazione legittima ma non canonica. Il secondo è
l’esposizione (*exposure*): se gli intervalli di osservazione hanno durate
diverse $t_i$, i conteggi non sono confrontabili, e si aggiunge al predittore
lineare un *offset* $\log t_i$, cioè un termine con coefficiente fissato a
uno.

Il terzo è la **sovradispersione** (*overdispersion*). La Poisson impone
$\operatorname{Var} = \mu$, mentre i conteggi reali quasi sempre oscillano di
più, perché gli eventi si raggruppano o perché resta un'eterogeneità non
osservata. Purché la media sia specificata bene (legame e predittore giusti),
i coefficienti restano consistenti, mentre gli errori standard sono
sbagliati: troppo piccoli di un fattore $\sqrt{\hat\phi}$, dove $\hat\phi$ è
la dispersione stimata.

Il rimedio più diretto è quindi correggere gli errori standard, per
quasi-verosimiglianza o con uno stimatore sandwich, senza modificare le stime.
Il rimedio che cambia modello è la binomiale negativa, che aggiunge un
parametro di dispersione (e, con la dispersione libera, non è più un GLM nel
senso appena definito). La binomiale negativa ricompare come distribuzione di
uscita di una rete nella {doc}`sezione sul forecasting neurale
</SerieTemporali/forecasting-neurale>`.

`````

Un solo esperimento mostra i due difetti della retta sui conteggi, il rimedio
che legge il punteggio come logaritmo (il *legame* logaritmico) e il limite
che questo rimedio non elimina.

```python
import numpy as np
from sklearn.linear_model import LinearRegression, PoissonRegressor

rng = np.random.default_rng(0)
n_giorni = 2000
# l'indice di stagione: zero d'estate, due al picco influenzale
stagione = rng.uniform(0, 2, n_giorni)
log_media = 0.4 + 1.5 * stagione         # gli effetti si moltiplicano
clienti = rng.poisson(np.exp(log_media))  # un conteggio, mai negativo
X = stagione.reshape(-1, 1)

# 1. la retta: prevede clienti negativi, e gli scarti si aprono a ventaglio
retta = LinearRegression().fit(X, clienti)
print(f"retta:  {retta.intercept_:.4f} + {retta.coef_[0]:.4f} * stagione")
negative = (retta.predict(X) < 0).sum()
print(f"        {negative} previsioni negative su {n_giorni}")
scarti = clienti - retta.predict(X)
for lo, hi in ((0.0, 0.5), (0.75, 1.25), (1.5, 2.0)):
    m = (stagione >= lo) & (stagione < hi)
    print(f"        stagione {lo}-{hi}: scarto tipico {scarti[m].std():.2f}")

# 2. lo stesso punteggio, letto come logaritmo della media
glm = PoissonRegressor(alpha=0.0, max_iter=10000, tol=1e-10).fit(X, clienti)
media = glm.predict(X)
print(f"legame log:  {glm.intercept_:.4f} + {glm.coef_[0]:.4f} * stagione")
print(f"        un punto di stagione moltiplica per"
      f" {np.exp(glm.coef_[0]):.4f}")
print(f"        scarti sommati, e per colonna: "
      f"{np.round([(clienti - media).sum(), stagione @ (clienti - media)], 3)}"
      f"  su {clienti.sum()} clienti")

# 3. il limite: conteggi piu' irregolari di quanto Poisson ammetta
dispersione = lambda y, mu: float((((y - mu) / np.sqrt(mu)) ** 2).mean())
print(f"dispersione sui dati di Poisson:  {dispersione(clienti, media):.4f}")

sovra = rng.negative_binomial(3, 3 / (3 + np.exp(log_media)))
g2 = PoissonRegressor(alpha=0.0, max_iter=10000, tol=1e-10).fit(X, sovra)
m2 = g2.predict(X)
d = dispersione(sovra, m2)
print(f"su conteggi sovradispersi:  {g2.intercept_:.4f}"
      f" + {g2.coef_[0]:.4f} * stagione")
print(f"        dispersione {d:.4f}, radice {np.sqrt(d):.4f}")
```

```text
retta:  -3.0126 + 12.5509 * stagione
        247 previsioni negative su 2000
        stagione 0.0-0.5: scarto tipico 2.06
        stagione 0.75-1.25: scarto tipico 2.57
        stagione 1.5-2.0: scarto tipico 5.92
legame log:  0.3784 + 1.5158 * stagione
        un punto di stagione moltiplica per 4.5531
        scarti sommati, e per colonna: [-0. -0.]  su 19022 clienti
dispersione sui dati di Poisson:  1.0224
su conteggi sovradispersi:  0.4086 + 1.4990 * stagione
        dispersione 3.8411, radice 1.9599
```

La retta prevede $-3{,}01$ clienti quando l'indice di stagione vale zero, cioè
d'estate, e scende sotto zero in $247$ giornate su duemila; i suoi scarti
tipici passano da $2{,}06$ a $5{,}92$ da un capo all'altro dell'intervallo,
cioè si aprono a ventaglio. Il modello che legge il punteggio come logaritmo
ritrova invece i due numeri con cui i dati erano stati inventati, $0{,}4$ e
$1{,}5$, e il suo peso si legge come un fattore: un punto in più di stagione
moltiplica i clienti per $4{,}55$.

La riga sugli scarti è un controllo: moltiplicando gli scarti per ciascuna
colonna e sommandoli si ottiene zero, al millesimo, su quasi ventimila
clienti. La parte che il modello non spiega è quindi ortogonale alle colonne
che ha usato, e deve esserlo: se non lo fosse, quei pesi si potrebbero ancora
migliorare. È la stessa condizione che il calcolo diretto della retta risolve
in un colpo solo.

Il limite si misura con la dispersione: si prende ogni scarto, lo si divide
per la radice del numero atteso e si guarda quanto si sparpagliano questi
rapporti. Se l'oscillazione cresce come la radice della media, come Poisson
promette, la dispersione deve essere circa uno, e sui dati generati da una
Poisson è $1{,}0224$. Ripetendo tutto su conteggi generati con la versione a
due parametri, la binomiale negativa, si ritrovano ancora i pesi giusti
($0{,}4086$ e $1{,}499$), ma la dispersione sale a $3{,}84$.

Per chi deve prendere decisioni il numero che conta è la radice della
dispersione, $1{,}96$, perché la dispersione misura le varianze, mentre
l'ampiezza di un'oscillazione è la radice di una varianza. Le oscillazioni
vere sono quindi quasi il doppio di quelle che il modello annuncia, e un
farmacista che gli credesse preparerebbe i turni per giornate più tranquille
di quelle che arriveranno.


## k-NN: chiedi ai vicini

Non tutti i modelli imparano dei parametri: alcuni memorizzano gli esempi. Il
più semplice è il **k-NN** (dall'inglese *k-nearest neighbors*, i $k$ vicini
più prossimi), che davanti a un caso nuovo cerca fra gli esempi già visti i
$k$ più simili e li fa votare. Il numero $k$ di vicini da interpellare è un
iperparametro, e va fissato prima di cominciare.

```{figure} ../figures/knn-classificare-per-somiglianza.svg
:name: fig-knn
:alt: "Un piano con punti di due classi già etichettati. Un punto nuovo, di classe ignota, è al centro di un cerchio che racchiude i suoi cinque vicini più prossimi: tre appartengono a una classe e due all'altra, e il punto nuovo riceve l'etichetta della maggioranza. Il più vicino di tutti, però, è uno dei due della minoranza, sicché con un vicino solo il verdetto sarebbe l'opposto."
:width: 80%

Nessun addestramento, solo un conteggio. La classe del punto nuovo è quella
che vince fra i suoi $k$ vicini, e cambiare $k$ può cambiare il verdetto: con
cinque vicini vince la classe di sinistra, tre voti a due, ma il vicino più
prossimo di tutti è dell'altra, e con un vicino solo la risposta si ribalta.
```

La grandezza del cerchio disegnato in {numref}`fig-knn` dipende dal numero di
vicini, che è l'iperparametro principale del metodo. Allargando il cerchio si
interpellano vicini via via più lontani, e la risposta diventa più stabile
(pochi voti anomali non la ribaltano) ma più grossolana, perché smette di
seguire le variazioni locali.

Con $k=1$ il modello ripete la risposta del vicino più prossimo, rumore
compreso. Il **rumore** è la parte della risposta che le caratteristiche non
spiegano: l'errore di chi ha misurato, la casa venduta a poco perché il
proprietario aveva fretta, la giornata storta, cioè eventi già accaduti che
non si ripeteranno. All'estremo opposto, con $k$ pari al numero di esempi,
votano tutti, e il modello dà sempre la stessa risposta: la classe più
frequente o, in regressione, la media di tutti gli $y$.

`````{tab} Elementare

Per classificare una casa nuova si cercano, fra quelle già note, le $k$ case
più simili, e le si lascia *votare*. Se i $5$ vicini più prossimi stanno per
lo più nel "quartiere costoso", il modello mette anche la casa nuova in quel
quartiere. Se invece la domanda è un prezzo, al posto del voto si fa la media
dei prezzi di quei $5$ vicini: è la stessa mossa, per una risposta di tipo
diverso.

Non c'è un addestramento vero e proprio: il modello tiene in memoria tutti gli
esempi e decide al momento della domanda. Per questo si dice **non
parametrico**: non riassume i dati in pochi numeri, ma li usa tutti. Il lavoro
si sposta quindi sulla previsione. Ogni volta che arriva una casa nuova
bisogna confrontarla con tutte quelle in archivio, e ogni confronto si fa
colonna per colonna: con centomila case e venti colonne, ad esempio, servono
due milioni di operazioni per una sola risposta, da rifare da capo alla
domanda successiva.

Resta da stabilire come si misura la somiglianza: si sommano gli scarti su
tutte le colonne, ma le colonne non hanno la stessa scala. Prendi una casa da
$100$ m² con tre stanze, e due case che si contendono il posto di vicina: la
prima ha $108$ m² e una stanza sola, la seconda $115$ m² e tre stanze. Se si
sommano gli scarti così come sono, la prima dista $8 + 2 = 10$ (otto metri
quadri e due stanze) e la seconda $15 + 0 = 15$, quindi vince la prima. Il
numero di stanze non conta quasi niente, perché la superficie varia fra $40$
e $200$, mentre le stanze vanno da $1$ a $5$.

Se si riportano le due colonne alla stessa scala, cioè si misura ogni scarto
in rapporto all'intervallo coperto dalla sua colonna, la prima dista
$8/160 + 2/4 = 0{,}55$ e la seconda $15/160 \approx 0{,}09$: l'ordine si
rovescia, e la vicina diventa la seconda, quella con lo stesso numero di
stanze. In definitiva, chi fa votare i vicini senza questa precauzione
[lascia decidere tutto alla colonna con i numeri più grandi]{.pt-matita}.

`````

`````{tab} Superiore

Dato un punto $\mathbf{x}$, si ordinano gli esempi di addestramento per
distanza, tipicamente euclidea, $\lVert \mathbf{x} - \mathbf{x}^{(i)}\rVert_2$
(o la somma degli scarti assoluti, $\ell_1$), e si prendono i $k$ più vicini.
In classificazione si assegna la classe di maggioranza; in regressione si
calcola la media dei loro $y^{(i)}$. Non esiste una fase di ottimizzazione: il
costo si sposta interamente sulla previsione, e nella versione ingenua vale
$O(mn)$ per query, cioè $m$ distanze, ciascuna da $n$ operazioni, una per
colonna. Il numero $n$ di colonne pesa in due modi: sul costo, e sulla
possibilità stessa che il metodo funzioni, un problema che è al centro della
{doc}`sezione su riduzione e clustering
<riduzione-clustering>`.

Con $m\to\infty$ e dimensione fissata, l'errore del 1-NN tende a un valore
non superiore a $2R^\star(1-R^\star)$ per due classi, dove $R^\star$ è
l'errore di Bayes {cite}`cover1967nearest`. Il $k$-NN è inoltre consistente se
$k\to\infty$ e $k/m\to 0$ {cite}`stone1977consistent`, cioè converge
all'ottimo senza assumere una famiglia di funzioni, ma con una velocità che
peggiora al crescere della dimensione dei dati. Il valore di $k$ regola il
compromesso: un $k$ piccolo segue il rumore, un $k$ grande produce una stima
troppo liscia. La distanza euclidea, infine, [impone di normalizzare le
caratteristiche, altrimenti quella con la scala più ampia la
domina]{.pt-matita}.

In scikit-learn sono già disponibili due raffinamenti. Il voto pesato
(`weights="distance"`) fa contare di più i vicini più prossimi, invece di
dare a tutti e $k$ lo stesso peso. Le strutture di indicizzazione (KD-tree,
ball-tree) partizionano lo spazio in anticipo e riducono il numero di
distanze da calcolare da $m$ a circa $\log m$, con una costante che cresce in
modo esponenziale con la dimensione. Questi indici, però, smettono di essere
utili oltre poche decine di dimensioni, dove le distanze fra i punti si
assomigliano tutte e il partizionamento non riesce più a escludere alcuna
regione.

`````

```{warning}
**Il k-NN ha un nemico naturale: le troppe dimensioni.** Tutto il metodo si
fonda sull'idea che «vicino» voglia dire «simile». Poiché ogni colonna della
tabella è una direzione e ogni esempio è un punto, «tante dimensioni» vuol
dire semplicemente «tante colonne», ad esempio cento misure per ogni paziente
o mille parole contate per ogni email. Con così tante colonne quell'idea si
sgretola, e per capirne il motivo bastano dei dadi.

La distanza fra due punti si ottiene sommando gli scarti su *tutte* le
colonne. Con una colonna sola quella somma ha un solo addendo, e due esempi
possono essere identici o lontanissimi: decide tutto il caso. Con mille
colonne gli addendi sono mille, come i punteggi di mille dadi lanciati
insieme: il totale cade quasi sempre attorno a $3\,500$, perché i lanci alti
e quelli bassi si compensano a vicenda, e mille sei consecutivi non escono
mai.

Allo stesso modo, due esempi qualsiasi saranno un po’ diversi su certe
colonne e un po’ simili su altre, e la somma degli scarti cade quasi sempre
attorno allo stesso valore. Le distanze fra tutte le coppie, quindi, si
assomigliano, e la differenza fra il vicino più prossimo e il più lontano
diventa trascurabile rispetto alle distanze stesse. È come chiedere a
qualcuno di indicare chi gli sta più vicino in una folla in cui tutti stanno
alla stessa distanza: la domanda perde senso, e il voto dei $k$ vicini
diventa un voto casuale.

Per questo il k-NN applicato alle colonne grezze funziona quando i dati
occupano in realtà uno spazio di dimensione molto minore di quella nominale:
con le $64$ colonne delle cifre manoscritte arriva al $96\%$ di risposte
esatte. Soffre, al contrario, quando le colonne sono molte e quasi
indipendenti fra loro, e in quel caso si riduce il numero delle colonne,
tenendo quelle che servono o riassumendole in poche. Il fenomeno si chiama
maledizione della dimensionalità, e la {doc}`sezione su
riduzione e clustering </MachineLearning/riduzione-clustering>` parte da qui.
```

Le cifre manoscritte distribuite con scikit-learn sono immagini di
$8\times 8$ pixel, cioè $64$ colonne, ma i pixel vicini variano insieme, e i
dati occupano uno spazio di dimensione molto minore. Il k-NN con cinque
vicini, provato su immagini tenute da parte (a turno, un quinto alla volta),
le riconosce quasi tutte.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

X_cifre, y_cifre = load_digits(return_X_y=True)     # 1797 immagini, 64 colonne
print(cross_val_score(KNeighborsClassifier(5), X_cifre, y_cifre, cv=5)
      .mean().round(3))
```

```text
0.963
```

## Un'ombra all'orizzonte: l'overfitting

Un modello abbastanza flessibile, cioè capace di seguire forme arbitrarie
(una curva contorta lo è, una retta no), può adattarsi agli esempi di
addestramento, rumore compreso, e poi sbagliare su dati nuovi. Questo
fenomeno è l’*overfitting*, il problema centrale del machine learning
applicato, e si scopre soltanto misurando l'errore su dati che il modello non
ha usato per imparare. La {doc}`sezione su overfitting e validazione
</MachineLearning/overfitting-validazione>` lo tratta per intero, insieme al
modo di tenere da parte i dati su cui giudicare il modello.

## In pratica, con scikit-learn

In Python la retta, la logistica e il k-NN sono tre righe, con la stessa
interfaccia `fit`/`predict`:

```python
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Regressione: prevede un valore continuo (es. il prezzo)
reg = LinearRegression().fit(X_train, y_prezzo)
prezzo_stimato = reg.predict(X_nuovo)

# Classificazione lineare: prevede una probabilità, poi una classe
clf = LogisticRegression().fit(X_train, y_spam)      # y_spam vale 0 oppure 1
# predict_proba dà due colonne, la probabilità del no e quella del sì:
# [:, 1] vuol dire «tieni la seconda», cioè quanto è probabile lo spam
prob_spam = clf.predict_proba(X_nuovo)[:, 1]

# k-NN: niente da stimare, "vota" con i 5 vicini più simili
knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_spam)
etichetta = knn.predict(X_nuovo)
```

`fit` per imparare e `predict` per rispondere: l'interfaccia è la stessa per
quasi tutti i modelli di scikit-learn.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Nell'apprendimento supervisionato si impara da esempi che portano già con sé
  la risposta giusta: molte coppie *(descrizione, risposta)*, e una regola da
  trovare che leghi le descrizioni alle risposte.
- Non tutte le colonne sono dello stesso tipo: su alcune i numeri sono
  quantità vere, su altre sono nomi senza ordine (Milano, Roma), su altre
  ancora sono una fila di gradini di cui non si conosce la distanza. A
  stabilire il tipo di ogni colonna è chi prepara i dati, non il modello:
  dare $1$ a Milano e $2$ a Roma equivale a dire al modello che Roma è il
  doppio di Milano e che a metà strada c'è qualcosa; il rimedio è una colonna
  sì/no per ogni valore.
- Ogni colonna della tabella è una direzione dello spazio, e ogni riga è un
  punto di quello spazio. Con due colonne il disegno sta su un foglio; con
  cento non si può più disegnare, ma i calcoli sono gli stessi, e «vicini»
  continua a voler dire «simili».
- La regola si cerca dentro un catalogo scelto prima di vedere gli esempi, lo
  spazio delle ipotesi: se è troppo povero, la regola buona non c'è; se è
  troppo ricco, si rischia di prendere una regola che indovina gli esempi per
  coincidenza.
- Se la risposta è un numero, si cerca una retta che passi *in mezzo* ai
  punti; se è un sì o no, si cerca una linea che li *separi*, dopo aver
  trasformato il punteggio in una probabilità e aver scelto dove tagliare. Con
  più di due risposte il procedimento è lo stesso: si eleva $e$ a ciascun
  punteggio e si divide ogni risultato per la somma di tutti.
- Se la risposta è un conteggio («quante volte»), non va bene nessuna delle
  due: il punteggio si legge come il logaritmo del numero atteso, così la
  previsione non può essere negativa e i pesi moltiplicano invece di sommare.
  Le tre risposte sono la stessa macchina con tre impostazioni. Attenzione
  però ai conteggi reali, che quasi sempre oscillano più di quanto quel
  modello ammetta: i pesi restano vicini a quelli veri, la fiducia
  dichiarata no.
- La retta buona si può trovare con un calcolo diretto, che però, con
  moltissime colonne o con troppi dati per la memoria, richiede più lavoro
  della passeggiata. In quel caso si parte da una retta qualsiasi e la si
  sposta a piccoli passi nella direzione in cui l'errore diminuisce (la
  discesa del gradiente), decidendo quanto devono essere lunghi i passi.
- `LogisticRegression()` di scikit-learn aggiunge di sua iniziativa un freno
  sui pesi: il modello che si ottiene non è quello della definizione, e senza
  freno, con dati separabili, i pesi crescono senza fine.
- Il k-NN non impara niente: tiene in memoria tutti gli esempi e, quando
  arriva una domanda, fa votare i $k$ più simili. È un metodo semplicissimo,
  ma tende a soffrire quando le colonne sono moltissime e quasi indipendenti
  fra loro, perché allora i punti stanno quasi tutti alla stessa distanza.
- L'insidia comune a tutti questi metodi è imparare a memoria invece di
  capire (l’*overfitting*): la tratta la {doc}`sezione su overfitting e
  validazione </MachineLearning/overfitting-validazione>`.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'apprendimento supervisionato consiste nell'imparare
  $f:\mathcal{X}\to\mathcal{Y}$ da esempi già etichettati, minimizzando una
  loss $\mathcal{L}$ su $m$ coppie $(\mathbf{x}^{(i)}, y^{(i)})$.
- La minimizzazione si svolge in uno spazio delle ipotesi $\mathcal{H}$
  fissato prima dei dati: un $\mathcal{H}$ povero lascia un errore di
  approssimazione che i dati non eliminano, uno ricco espone a un errore di
  stima, che con alta probabilità è
  $O\big(\sqrt{\log\lvert\mathcal{H}\rvert/m}\big)$ per $\mathcal{H}$ finita
  e perdita limitata.
- La regressione ha un'uscita continua (MSE, retta di best fit); la
  classificazione ha un'uscita discreta (sigmoide, confine di decisione
  $\mathbf{w}^\top\mathbf{x}+b=0$; con $K$ classi softmax, cioè logistica
  multinomiale, duale della massima entropia condizionata quando la
  verosimiglianza ha un massimo).
- I modelli lineari generalizzati {cite}`nelder1972generalized` riuniscono i
  due casi (e la Poisson per i conteggi) in un unico schema: distribuzione
  nella famiglia esponenziale, predittore lineare
  $\eta=\mathbf{w}^\top\mathbf{x}+b$, legame $g(\mu)=\eta$. Con il legame
  canonico $g=(A')^{-1}$ la log-verosimiglianza è concava e il gradiente vale
  $\sum_i (y_i-\mu_i)\mathbf{x}_i$ per tutti e tre i modelli, da cui l'IRLS.
  La Poisson impone $\operatorname{Var}=\mu$: contro la sovradispersione si
  ricorre alla binomiale negativa.
- Il tipo di ogni colonna (numerica, categorica, ordinale) è una decisione di
  chi prepara i dati: una colonna categorica codificata con interi acquista
  un ordine e delle distanze che nessuno intendeva introdurre.
- Il k-NN è non parametrico: non stima parametri, ma conserva i dati e li fa
  votare. Il costo è $O(mn)$ per query ($m$ distanze da $n$ coordinate
  ciascuna), e gli indici spaziali (KD-tree, ball-tree) lo riducono a circa
  $\log m$ distanze, con una costante che cresce in modo esponenziale con
  $n$. Sono quindi utili sotto le poche decine di dimensioni; oltre, se le
  coordinate variano in modo quasi indipendente, la concentrazione delle
  distanze rende inefficaci sia gli indici sia il metodo stesso.
- Attenzione all’overfitting, cioè a imparare a memoria il campione invece di
  generalizzare: lo tratta la {doc}`sezione su overfitting e validazione
  </MachineLearning/overfitting-validazione>`.
```

`````
