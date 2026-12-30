---
titolo_ricerca: "Backpropagation: come una rete neurale impara"
descrizione: "Come impara una rete neurale: forward pass, funzione di loss,
  backpropagation, aggiornamento dei pesi con il learning rate e addestramento a
  mini-batch."
---
# Backpropagation: come impara una rete

Rumelhart, Hinton e Williams pubblicano su *Nature*, nel 1986, un articolo di
poche pagine, *"Learning representations by back-propagating errors"*
{cite}`rumelhart1986learning`. È il testo che fa conoscere a tutti come una
rete neurale possa correggere i propri errori. Con la stessa procedura imparano
ancora oggi modelli da miliardi di parametri.

L'algoritmo, però, non era nuovo. Deriva da un'idea più generale, la
**differenziazione automatica** (*automatic differentiation*): un programma
calcola, oltre al risultato, anche di quanto quel risultato cambierebbe se si
modificasse di poco ciascuno dei suoi ingressi. La prima descrizione della
versione usata per le reti, che risale dal risultato agli ingressi, si
attribuisce di solito al finlandese Seppo Linnainmaa, nella tesi di laurea del
1970 {cite}`linnainmaa1970taylor`, uscita in inglese soltanto sei anni dopo.
Paul Werbos ne propone l'uso per le reti neurali nella tesi di dottorato del
1974 {cite}`werbos1974beyond`, e la applica a una rete in un lavoro del 1982
{cite}`werbos1982applications`. Ancora prima, nei primi anni Sessanta, chi
calcolava le traiettorie di volo migliori (il problema del controllo ottimo)
eseguiva già un calcolo all'indietro dello stesso tipo, su grandezze che
variano con continuità invece che strato per strato.

Il metodo si compone di due movimenti. [In avanti la rete produce una risposta
e ne misura l'errore; all'indietro assegna a ogni peso la sua parte di
"colpa"]{.pt-matita}.

## Il forward pass: dai dati all'uscita

Un dato in ingresso, che nel linguaggio del machine learning si chiama
*esempio* (una foto, una frase, una riga di una tabella), entra nella rete e
attraversa gli strati uno dopo l'altro, finché l'ultimo non produce una
previsione. Ogni strato combina ciò che riceve con i propri pesi e passa il
risultato allo strato successivo.

`````{tab} Elementare

In una catena di montaggio i dati grezzi, per esempio i pixel di una foto,
arrivano alla prima postazione. Ogni postazione ha un pannello di "manopole",
che sono i pesi: con le manopole mescola ciò che riceve, poi lo fa passare per
una delle {doc}`funzioni di attivazione </RetiNeurali/funzioni-attivazione>`
(la "piega") e lo consegna alla postazione successiva.

In ogni postazione lavorano degli addetti: ciascuno prepara uno dei pezzi in
uscita, e ha una manopola per ciascun pezzo in entrata. Una postazione che
riceve dieci pezzi e ne consegna tre ha quindi tre addetti e trenta manopole.
Ogni addetto, inoltre, aggiunge sempre un valore di partenza suo, anche quando
tutto ciò che gli arriva vale zero: è il bias, che funziona come lo zero
regolabile di una bilancia e sposta in su o in giù il risultato dell'addetto.

Dall'ultima postazione esce il prodotto finito, cioè la previsione della rete,
per esempio "gatto: 0,92". Questa postazione rifinisce il pezzo in modo
particolare, perché deve consegnare un risultato di un altro tipo. Se la
risposta è una scelta fra più nomi, l'ultimo passaggio trasforma i punteggi in
numeri fra zero e uno che, sommati, fanno uno; se la risposta è una quantità,
come il valore di una casa, lascia passare il numero così com'è.

La risposta si ottiene soltanto attraversando tutta la linea: ogni postazione
riceve il lavoro della precedente, lo rimescola un po’ e lo consegna alla
successiva. Questo percorso in avanti, dai dati alla risposta, si chiama
**forward pass**.

`````

`````{tab} Superiore

Sia $\mathbf{a}^{[0]} = \mathbf{x}$ il vettore d'ingresso. Per ogni strato
$l = 1, \dots, L$ il forward pass calcola una combinazione lineare seguita da
una non linearità:

$$
\mathbf{z}^{[l]} = \mathbf{W}^{[l]} \mathbf{a}^{[l-1]} + \mathbf{b}^{[l]}, \qquad
\mathbf{a}^{[l]} = g\!\left(\mathbf{z}^{[l]}\right) \;\; (l < L), \qquad
\mathbf{a}^{[L]} = \varphi\!\left(\mathbf{z}^{[L]}\right).
$$

Qui $\mathbf{W}^{[l]}$ è la matrice dei pesi dello strato $l$,
$\mathbf{b}^{[l]}$ il vettore dei bias, $\mathbf{z}^{[l]}$ la pre-attivazione e
$\mathbf{a}^{[l]}$ l'attivazione. Come nella {doc}`panoramica sulle reti
neurali <overview>`, $g$ indica l'attivazione degli strati nascosti (per esempio
la ReLU, $g(z)=\max(0,z)$) e $\varphi$ quella dello strato d'uscita, che di
norma è diversa: la softmax per la classificazione, l'identità per la
regressione. Il simbolo $\sigma$ indica la sigmoide. L'uscita finale
è la previsione $\hat{\mathbf{y}} = \mathbf{a}^{[L]}$. Ogni strato è quindi il
prodotto matrice-vettore già incontrato nell'algebra lineare, seguito da una
non linearità.

Fissiamo ora le forme dei tensori: in questo modo ogni formula che segue si può
verificare a mano, a partire dalla trasposta che comparirà nel passaggio
all'indietro. Se lo strato $l$ ha $n_l$ neuroni, allora

$$
\mathbf{W}^{[l]} \in \mathbb{R}^{n_l \times n_{l-1}}, \qquad
\mathbf{b}^{[l]},\, \mathbf{z}^{[l]},\, \mathbf{a}^{[l]} \in \mathbb{R}^{n_l},
\qquad \mathbf{a}^{[0]} = \mathbf{x} \in \mathbb{R}^{n_0} :
$$

cioè $\mathbf{W}^{[l]}$ ha una riga per ogni neurone di arrivo e una colonna per
ogni neurone di partenza. Con queste forme si controlla una formula di cui si
dubita: se le forme dei fattori non sono compatibili, la formula è sbagliata.

`````

## Quanto abbiamo sbagliato: la funzione di loss

Il numero che misura *quanto* la rete ha sbagliato rispetto alla risposta giusta
è la loss, di cui la sezione {doc}`Da dove viene la loss
</RetiNeurali/da-dove-viene-la-loss>` ha già ricavato la forma. Per la rete,
imparare vuol dire rendere la loss il più piccola possibile, e per farlo servono
le sue derivate.

`````{tab} Elementare

La loss è la media delle multe del gioco dei gettoni. Quando la risposta è un
numero e la distribuzione scelta è la campana, la multa è la distanza al
quadrato fra la risposta della rete e il valore vero. Il meccanismo si vede bene
con una casa che vale davvero 200.000 €: se la rete ne stima il valore in
170.000, l'errore è di 30.000, e il suo quadrato è
$30.000 \times 30.000 = 900$ milioni. Un errore di 60.000, il doppio,
dà $3.600$ milioni, cioè quattro volte tanto: raddoppiare l'errore ne
quadruplica la multa, come vuole la campana, e per questo la rete impara a
evitare le cantonate prima delle imprecisioni.

L'entità delle multe, presa da sola, conta poco: se tutte le multe si
dimezzassero, resterebbero identici i loro rapporti, cioè quante volte un errore
pesa più di un altro, e la rete arriverebbe allo stesso punto.

Le case però sono molte, e la multa si calcola su ciascuna, una alla volta: più
la stima è vicina al valore vero, più la multa è piccola, e se i due coincidono
la multa è zero. Poi delle multe si fa la media, che è minima dove lo è la loro
somma. Questa media dipende dalle manopole, perché sono loro a determinare le
stime: girandole cambiano le previsioni, e con esse la media delle multe. Tutto
l'addestramento consiste nel cercare il valore più basso di questa media.

Ogni regolazione di tutte le manopole insieme corrisponde a un punto di un
paesaggio, lo stesso paesaggio di colline e conche (le buche del terreno) della
{doc}`matematica dell'ottimizzazione </Matematica/analisi-ottimizzazione>`. La
media delle multe è l'altezza del terreno in quel punto. Con due manopole il
paesaggio è un terreno vero: due direzioni in cui camminare, più l'altezza. Con
mille manopole le direzioni sono mille e nessuno riesce a immaginarle, ma il
calcolo per scendere si esegue nello stesso modo.

Quando la risposta è un sì o un no (gatto oppure non gatto), la rete dichiara
quanto è convinta con un numero compreso fra zero e uno. Questo numero non nasce
già così: all'origine c'è un punteggio, che può essere grande quanto si vuole, e
l'ultima postazione lo comprime fra zero e uno, ma non con la stessa forza in
tutti i punti. Quando il punteggio sta a metà strada il numero dichiarato è 0,5,
e una piccola spinta data al punteggio lo sposta di un quarto di quella spinta.
Se invece il numero è già a 0,99, la stessa spinta lo sposta venticinque volte
meno, perché sopra l'uno non c'è più spazio.

Prova allora a calcolare la multa con il quadrato, come per le case, e guarda
quale correzione ne risulta. La correzione è il prodotto di due fattori: quanto
il numero dichiarato era lontano dal valore vero, e di quanto quel numero si
sposta quando si sposta il punteggio. Chi ha dichiarato 0,99 quando il valore
vero era zero è lontano 0,99, ma il suo numero si sposta di appena 0,0099: la
correzione vale 0,0098. Chi ha dichiarato 0,5, senza sbilanciarsi, è lontano la
metà, ma il suo numero si sposta di 0,25: la correzione vale 0,125, più di
dodici volte tanto. [Chi ha torto marcio si corregge meno di chi era soltanto
incerto]{.pt-matita}, cioè l'esatto contrario di ciò che si vorrebbe.

Per questo, quando la risposta è una scelta fra nomi, la multa si calcola in un
altro modo, con la cross-entropia del gioco dei gettoni nelle caselle. La
cross-entropia si accorda così bene con la compressione della sigmoide che il
fattore dovuto alla compressione si semplifica e scompare dal calcolo. Resta
soltanto la distanza dal valore vero, 0,99 contro 0,5, e chi sbaglia di più
riceve la correzione più forte.

`````

`````{tab} Superiore

Nei problemi di regressione si usa spesso l’errore quadratico medio (MSE) su $m$
esempi:

$$
\mathcal{L} = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2 .
$$

Per la classificazione si preferisce la cross-entropia, che confronta la
distribuzione prevista $\hat{\mathbf{y}}$ con l'etichetta $\mathbf{y}$. Per un
singolo esempio vale $\ell = -\sum_{k} y_k \log \hat{y}_k$, dove l'indice $k$
scorre le classi, $y_k$ vale $1$ per la classe giusta e $0$ per tutte le altre,
e $\hat{y}_k$ è la probabilità che il modello assegna a quella classe;
$\mathcal{L}$ è la media di $\ell$ sugli $m$ esempi.

In entrambi i casi $\mathcal{L}$ è una funzione dei parametri
$\theta = \{\mathbf{W}^{[l]}, \mathbf{b}^{[l]}\}$: al variare dei pesi varia la
loss, e l'obiettivo è trovare i valori di $\theta$ che la minimizzano.
Disponendo in fila tutti i pesi e tutti i bias, $\theta$ diventa un vettore di
$\mathbb{R}^d$, dove $d$ è il numero totale di parametri. Di conseguenza
$\mathcal{L}$ è una funzione $\mathbb{R}^d\to\mathbb{R}$ definita su questo
**spazio dei parametri**, che corrisponde al paesaggio di colline e conche di
{doc}`Analisi e ottimizzazione </Matematica/analisi-ottimizzazione>`. Per un MLP
il totale è $d = \sum_{l=1}^{L} n_l\,(n_{l-1}+1)$; nelle reti in uso $d$ va
dalle migliaia a oltre mille miliardi.

La preferenza per la cross-entropia nella classificazione ha, oltre alla ragione
probabilistica da cui la si è ricavata, una ragione meccanica, che riguarda il
gradiente. Consideriamo il caso più semplice, una sola uscita sigmoide
$\hat{y} = \sigma(z)$, e scriviamo la MSE su quel singolo esempio con un fattore
$\tfrac{1}{2}$ davanti. Il fattore non compariva nella definizione dell'errore
quadratico medio, ed è introdotto qui di proposito, perché si semplifica con il
$2$ che si ottiene derivando il quadrato. Chi rifà il calcolo a partire dalla
definizione ottiene lo stesso risultato moltiplicato per $2$, un fattore
costante che cambia i valori ma non la direzione del gradiente. Con questa
scrittura la derivata rispetto a $z$ contiene un fattore $\sigma'(z)$:

$$
\frac{\partial}{\partial z}\,\tfrac{1}{2}(\sigma(z)-y)^2
= (\sigma(z)-y)\,\sigma'(z).
$$

Il fattore $\sigma'(z) = \sigma(z)(1-\sigma(z))$ è quasi nullo agli estremi,
cioè quando il neurone è sicuro della risposta, anche se la risposta è
sbagliata. [Il modello che sbaglia con più sicurezza è dunque quello che impara
più lentamente]{.pt-matita}, l'opposto di ciò che servirebbe. Sostituiamo
allora la MSE con la cross-entropia binaria, cioè la cross-entropia multiclasse
ristretta al caso di due classi e di un'uscita sola: la probabilità della
seconda classe è allora $1-\hat{y}$, e la somma su $k$ ha soltanto due termini.
Con questa loss il fattore si semplifica:

$$
\frac{\partial}{\partial z}\Big[-y\log\sigma(z) - (1-y)\log(1-\sigma(z))\Big]
= \sigma(z) - y,
$$

e il gradiente diventa proporzionale all'errore: più grande è l'errore, più
forte è la correzione. È lo stesso fenomeno di saturazione che, nella sezione
sulle funzioni di attivazione, motivava l'abbandono della sigmoide, osservato
però dal lato della loss invece che da quello dell'attivazione.

La semplificazione ha una ragione precisa. La sigmoide è l'inversa del
{doc}`legame canonico </MachineLearning/apprendimento-supervisionato>` della
distribuzione di Bernoulli, la softmax è l'inversa del legame canonico della
categorica, l'identità quella della gaussiana. Per ogni famiglia accoppiata al
suo legame canonico, la derivata della log-verosimiglianza negativa rispetto
all'uscita lineare è uguale alla predizione meno il bersaglio. Per questo
motivo la derivata della loss rispetto alla pre-attivazione dell'ultimo strato
vale $\boldsymbol{\delta}^{[L]} = \hat{\mathbf{y}} - \mathbf{y}$, a meno del
fattore costante della definizione, per l'errore quadratico con uscita lineare,
per la cross-entropia binaria con la sigmoide e per la cross-entropia
multiclasse con la softmax. A decidere se il gradiente sopravvive all'ultimo
strato è dunque la scelta della coppia formata dalla loss e dall'ultima
attivazione.

`````

## L'idea della backpropagation

La loss dice di quanto la rete ha sbagliato, ma per correggerla serve sapere
un'altra cosa: di quanto cambierebbe la loss se si modificasse di poco ciascun
peso. Questa quantità è la derivata parziale $\partial\mathcal{L}/\partial w$,
una per ogni peso $w$, ed è la «colpa» del peso, nel senso preciso di quanto
l'errore dipende da quel peso. La **backpropagation** (retropropagazione
dell'errore) calcola tutte queste derivate insieme, percorrendo la rete a
ritroso.

```{figure} ../figures/rete-forward-backward.svg
:name: fig-forward-backward
:alt: Una rete a quattro strati con una freccia in alto verso destra (forward, i dati che avanzano) e una freccia in basso verso sinistra (backward, la quota di errore che torna indietro verso gli strati iniziali).
:width: 90%

I due movimenti dell'addestramento. In avanti (in alto) i dati diventano una
previsione; all'indietro (in basso) la quota di errore che spetta a ciascuno
risale la rete e raggiunge anche i primi strati.
```

`````{tab} Elementare

La catena di montaggio ha consegnato la sua stima: 170.000 € per una casa che ne
vale 200.000. Adesso un reclamo torna indietro lungo la linea, dall'ultima
postazione verso la prima, e a ogni postazione qualcuno deve stabilire quanta
parte di quello scarto gli spetta ({numref}`fig-forward-backward`).

Sul foglio del reclamo non è scritta la multa, i 900 milioni, perché per
correggersi conta la pendenza della multa, cioè quanto in fretta cambia se la
stima si sposta. La pendenza cresce insieme allo scarto, e a risalire la linea è
quindi lo scarto, 30.000 €, con il suo segno, che dice che la stima era troppo
bassa. A rigore dovrebbe risalire il doppio, perché la pendenza del quadrato è
il doppio dello scarto; ma anche questo è un fattore che moltiplica tutte le
quote allo stesso modo, e non cambia di un millimetro il punto in cui si
arriva.

All'ultima postazione arrivano due pezzi, preparati da due addetti della
postazione precedente, e l'addetto finale tiene la manopola su 2 per il primo
pezzo e su 1 per il secondo. A ciascuno dei due addetti spetta lo scarto
moltiplicato per la manopola del suo pezzo: al primo tocca quindi una quota
doppia, 60.000 contro 30.000. Le due quote, sommate, superano i 30.000 di
partenza, e non c'è niente di strano: la colpa non si divide come una torta, ma
viaggia lungo un filo e si moltiplica per la manopola che incontra.

Ogni addetto passa poi la sua quota a chi gli forniva i pezzi, dopo averla
moltiplicata per la manopola del filo e per la pendenza della piega
attraversata, cioè per quanto la piega, in quel punto, ingrandisce o
rimpicciolisce un piccolo cambiamento. Un addetto che sta in mezzo alla linea
riforniva parecchi addetti a valle: riceve quindi una quota da ciascuno di
loro, e le somma. In questo modo il foglio arriva fino alla prima postazione.
Tutto ciò riguarda una casa sola, ma le case si mandano avanti a piccoli
gruppi: il percorso all'indietro si ripete per ciascuna, e a ogni manopola
spetta la media delle sue quote.

Il metodo è praticabile perché nessuno rifà i calcoli da capo. La colpa che
arriva a una postazione è un prodotto che contiene due fattori per ogni
postazione attraversata, la manopola e la piega. Per passarla alla postazione
precedente basta moltiplicarla per i due fattori della postazione in cui si
trova, senza ricalcolare il prodotto dall'inizio, e per questo [un solo
passaggio all'indietro consegna a tutta la linea la sua quota di
colpa]{.pt-matita}. È lo stesso prodotto degli
ingranaggi della {doc}`regola della catena </Matematica/analisi-ottimizzazione>`
e degli specchietti della {doc}`panoramica sulle reti neurali <overview>`,
raccontato con un'altra macchina.

Si potrebbe procedere al contrario: girare di pochissimo una manopola e far
ripartire tutto in avanti, per vedere di quanto cambia la stima. Il risultato
sarebbe giusto, ma servirebbe un passaggio dell'intera linea per ogni manopola,
cioè un milione di passaggi per un milione di manopole. All'indietro, invece, si
parte dall'unico numero che c'è alla fine, e basta un passaggio solo. Conviene
quindi partire dal lato in cui i numeri sono pochi.

Il ritorno, però, richiede spazio. Per dare a una manopola la sua quota bisogna
sapere quale pezzo aveva portato il suo filo durante l'andata, quindi all'andata
non si butta via niente: ogni pezzo resta su uno scaffale finché il reclamo non
passa a riprenderlo. Gli scaffali aumentano con il numero delle postazioni e con
il numero di case mandate avanti insieme, e quando le case sono molte occupano
più posto delle manopole stesse. Se lo spazio non basta si svuota qualche
scaffale, e quel tratto di andata si ripete sul momento, quando il reclamo ci
arriva: si impiega più tempo per occupare meno spazio.

Le quote arrivano agli addetti, ma a doversi correggere sono le manopole.
Ciascuna manopola riceve la quota del suo addetto, moltiplicata per la pendenza
della piega di quell'addetto e per il pezzo che il filo aveva portato per
quella casa. Lo zero regolabile della bilancia riceve la quota moltiplicata
soltanto per la pendenza, perché si aggiunge sempre nella stessa misura. La
quota ha anche un segno: in questo caso la stima era bassa, quindi vanno alzate
le manopole che, girate in su, la fanno crescere, e abbassate quelle che la
fanno calare; con una stima troppo alta si fa il contrario. Per ogni manopola
il reclamo stabilisce così quanto pesa sull'errore e in quale verso
correggerla; girare davvero le manopole è il passo successivo.

`````

`````{tab} Superiore

Il meccanismo è la regola della catena di {doc}`Analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>`, applicata con un anello per ogni strato e
percorsa a ritroso. Scriviamo tutte le formule per un singolo esempio, con la
sua loss $\ell$. Il gradiente della loss media di un mini-batch, cioè del gruppo
di esempi su cui si esegue un aggiornamento, è la media di questi contributi,
uno per ogni esempio.

Definiamo anzitutto la quantità che si propaga. Il **segnale d'errore** dello
strato $l$ è la derivata della loss $\ell$ rispetto alla pre-attivazione dello
strato,

$$
\boldsymbol{\delta}^{[l]} \;\equiv\; \frac{\partial \ell}{\partial \mathbf{z}^{[l]}} \;\in\; \mathbb{R}^{n_l},
$$

cioè, componente per componente, di quanto cambierebbe la loss se la somma
pesata del neurone $i$ dello strato $l$ crescesse di una quantità infinitesima.
Per le derivate adottiamo la convenzione del
{doc}`layout al denominatore </Matematica/analisi-ottimizzazione>`, in cui la
derivata di uno scalare ha sempre la forma dell'oggetto rispetto a cui si
deriva. Ne segue che $\boldsymbol{\delta}^{[l]}$ ha la stessa forma di
$\mathbf{z}^{[l]}$: un numero per neurone.

Da questa definizione la ricorsione si ricava in tre righe. La loss dipende da
$z^{[l]}_i$ soltanto attraverso l'attivazione $a^{[l]}_i = g(z^{[l]}_i)$, e
questa attivazione entra in *tutte* le pre-attivazioni dello strato successivo,
$z^{[l+1]}_j = \sum_i W^{[l+1]}_{ji}\,a^{[l]}_i + b^{[l+1]}_j$. La regola della
catena passa quindi per ogni indice $j$, e i contributi si sommano:

$$
\delta^{[l]}_i
= \sum_j \frac{\partial \ell}{\partial z^{[l+1]}_j}\;
        \frac{\partial z^{[l+1]}_j}{\partial a^{[l]}_i}\;
        \frac{\partial a^{[l]}_i}{\partial z^{[l]}_i}
= \Big(\sum_j W^{[l+1]}_{ji}\,\delta^{[l+1]}_j\Big)\,g'\!\left(z^{[l]}_i\right).
$$

La somma è la componente $i$-esima di
$\left(\mathbf{W}^{[l+1]}\right)^{\!\top}\boldsymbol{\delta}^{[l+1]}$, e in
questo sta tutta la ragione della trasposta: nel passaggio in avanti l'indice
dello strato $l$ è l'indice di colonna, nel passaggio all'indietro diventa
l'indice di riga. In forma compatta, con lo strato d'uscita come condizione
iniziale della ricorsione, si ha:

$$
\boldsymbol{\delta}^{[L]} = \nabla_{\mathbf{a}^{[L]}} \ell \;\odot\; \varphi'\!\left(\mathbf{z}^{[L]}\right),
\qquad
\boldsymbol{\delta}^{[l]} = \left(\mathbf{W}^{[l+1]}\right)^{\!\top} \boldsymbol{\delta}^{[l+1]} \;\odot\; g'\!\left(\mathbf{z}^{[l]}\right).
$$

Lo stesso calcolo fornisce i gradienti necessari per aggiornare i parametri.
Poiché $z^{[l]}_i$ dipende da $W^{[l]}_{ij}$ soltanto attraverso il prodotto
$W^{[l]}_{ij}\,a^{[l-1]}_j$, si ha
$\partial\ell/\partial W^{[l]}_{ij} = \delta^{[l]}_i\,a^{[l-1]}_j$. Raccolte
insieme, queste derivate formano una matrice della stessa forma di
$\mathbf{W}^{[l]}$, come garantisce il layout al denominatore, e la matrice è un
prodotto esterno:

$$
\frac{\partial \ell}{\partial \mathbf{W}^{[l]}} = \boldsymbol{\delta}^{[l]} \left(\mathbf{a}^{[l-1]}\right)^{\!\top} \in \mathbb{R}^{n_l \times n_{l-1}},
\qquad
\frac{\partial \ell}{\partial \mathbf{b}^{[l]}} = \boldsymbol{\delta}^{[l]} .
$$

Il simbolo $\odot$ indica il prodotto elemento per elemento (prodotto di
Hadamard), mentre $g'$ e $\varphi'$ sono le derivate delle due attivazioni. La
scrittura con $\odot$ presuppone quindi un'attivazione applicata componente per
componente. La softmax, che è la $\varphi$ tipica della classificazione, non ha
questa proprietà, perché ogni sua uscita dipende da tutti i logit; quando però è
accoppiata alla cross-entropia, il calcolo si semplifica in due righe. La
derivata della softmax è
$\partial\hat{y}_k/\partial z_i = \hat{y}_k\left(\mathbb{1}[k=i]-\hat{y}_i\right)$,
dove l'indicatore $\mathbb{1}[k=i]$ vale $1$ quando i due indici coincidono e
$0$ altrimenti. Sostituendola nella cross-entropia
$\ell=-\sum_k y_k\log\hat{y}_k$, i termini si riducono a
$\partial\ell/\partial z_i = \hat{y}_i \sum_k y_k - y_i$, cioè a
$\hat{y}_i - y_i$, perché l'etichetta è one-hot e la somma vale $1$. Il termine
d'uscita diventa quindi
$\boldsymbol{\delta}^{[L]} = \hat{\mathbf{y}} - \mathbf{y}$, ed è questa la
combinazione che i framework implementano.

[Ogni $\boldsymbol{\delta}^{[l]}$ riusa $\boldsymbol{\delta}^{[l+1]}$, e quindi
un solo passaggio all'indietro basta a calcolare tutti i
gradienti]{.pt-matita}. Per questo l'addestramento è praticabile anche su reti
enormi.

La scelta del verso all'indietro si spiega con la differenziazione automatica,
che può operare in due modi. Nel **modo diretto** (*forward mode*) si propaga
in avanti, insieme al calcolo, la derivata rispetto a una direzione fissata
nello spazio dei parametri: una passata fornisce la derivata lungo *quella*
direzione, e per il gradiente completo servono $d$ passate, una per parametro.
Nel **modo inverso** (*reverse mode*) la derivata si propaga all'indietro a
partire dall'uscita, e una passata sola fornisce tutte le derivate. Quando
l'uscita è una sola (la loss è uno scalare) e i parametri rispetto a cui si
deriva sono milioni, conviene il secondo modo: il gradiente si ottiene con un
multiplo costante del lavoro necessario a calcolare la funzione, qualunque sia
il numero di parametri. Il risultato è noto come *cheap gradient principle*.

Per un MLP la costante si può calcolare esplicitamente. Consideriamo un
mini-batch di $B$ esempi, uno per colonna della matrice
$\mathbf{A}^{[l-1]}\in\mathbb{R}^{n_{l-1}\times B}$. Il passaggio in avanti di
uno strato è il prodotto $\mathbf{W}^{[l]}\mathbf{A}^{[l-1]}$, che richiede
circa $2\,n_l n_{l-1} B$ operazioni. Il passaggio all'indietro esegue due
prodotti delle stesse dimensioni:
$(\mathbf{W}^{[l]})^{\top}\boldsymbol{\Delta}^{[l]}$ per il segnale da
propagare allo strato precedente e
$\boldsymbol{\Delta}^{[l]}(\mathbf{A}^{[l-1]})^{\top}$ per il gradiente dei
pesi, dove $\boldsymbol{\Delta}^{[l]}\in\mathbb{R}^{n_l\times B}$ raccoglie in
colonna i $\boldsymbol{\delta}^{[l]}$ dei singoli esempi. Il passaggio
all'indietro costa quindi circa quanto due passaggi in avanti. Il prodotto
$\boldsymbol{\Delta}^{[l]}(\mathbf{A}^{[l-1]})^{\top}$, inoltre, somma anche
sugli esempi: diviso per $B$, dà il gradiente della loss media del mini-batch.
In definitiva, la backpropagation è il modo inverso della differenziazione
automatica applicato a una rete.

Il passaggio all'indietro richiede però memoria. Per calcolare
$\partial\ell/\partial
\mathbf{W}^{[l]} = \boldsymbol{\delta}^{[l]}(\mathbf{a}^{[l-1]})^{\!\top}$
serve l'attivazione $\mathbf{a}^{[l-1]}$, quindi il forward pass deve conservare
le attivazioni di tutti gli strati finché il gradiente non torna indietro a
utilizzarle. Fra le grandezze da tenere in memoria è l'unica che cresce sia con
la profondità sia con la dimensione del batch: la memoria dei pesi, invece, non
dipende dal batch.

Il rapporto fra la memoria delle attivazioni e quella del modello si stima a
mente. Consideriamo una rete di venti strati da $512$ unità. I pesi sono venti
matrici $512\times512$. Le attivazioni conservate sono, per ciascun esempio del
batch, venti vettori da $512$ numeri, cioè l'ingresso di ogni strato (l'uscita
dell'ultimo strato serve soltanto a far partire il ritorno, e qui si trascura).
Con $B$ esempi per batch il rapporto è quindi circa $B/512$, a meno dei bias e
delle grandezze da conservare per le derivate delle attivazioni. Con batch $32$
le attivazioni occupano un sedicesimo del modello, con batch $512$ lo
eguagliano e con batch $2048$ occupano quattro volte tanto, cioè
sessantaquattro volte più che con batch $32$, perché crescono in proporzione al
batch. Da qui nasce il *gradient checkpointing*, che scarta una parte delle
attivazioni e la ricalcola in avanti quando serve, impiegando più tempo di
calcolo per occupare meno memoria.

`````

```{figure} ../figures/backpropagation.gif
:name: fig-backpropagation-animata
:alt: Animazione di una rete a tre strati. Prima un impulso percorre gli archi da sinistra a destra fino a un riquadro che misura l'errore; poi un impulso torna indietro e, strato dopo strato, si allunga di un pezzo la formula che dice quanto ciascun peso ha contribuito all'errore.
:width: 85%

I due movimenti, uno dopo l'altro: il segnale avanza fino all'errore, poi la
colpa torna indietro. Durante il ritorno, a ogni strato attraversato la colpa
viene moltiplicata per un fattore in più, come nella {doc}`sezione sulle
attivazioni </RetiNeurali/funzioni-attivazione>`: nell'animazione è il prodotto
che si allunga, e ogni suo fattore è il contributo di uno strato.
```

La {numref}`fig-backpropagation-animata` mostra anche perché questo calcolo è
sostenibile. Un modello grande si addestra ripetendo la passata milioni di
volte, quindi dalla durata di una sola passata dipende la possibilità stessa di
addestrarlo. Il passaggio all'indietro dura più o meno quanto un paio di
passaggi in avanti: una rete di cento strati richiede più tempo di una da dieci,
ma il *rapporto* fra ritorno e andata resta lo stesso, perché niente viene
ricalcolato da capo. A ogni strato si aggiunge soltanto un fattore a un prodotto
che esiste già, secondo la regola della catena della {doc}`sezione su analisi e
ottimizzazione </Matematica/analisi-ottimizzazione>`, applicata a ritroso.

## Aggiornare i pesi: discesa del gradiente e learning rate

Le derivate parziali della loss rispetto a tutti i parametri, raccolte in un
vettore, formano il **gradiente** $\nabla_\theta\mathcal{L}$. La
backpropagation lo calcola e la discesa del gradiente lo usa: sono la prima e la
seconda metà dello stesso procedimento. La «colpa» di un peso e la sua pendenza
sono quindi due nomi della stessa cosa, cioè di quanto l'errore sale o scende
per ogni piccolo spostamento di quel peso.

Il gradiente indica, per ogni peso, la direzione in cui la loss *cresce*. [Per
farla diminuire basta muoversi nel verso opposto, a piccoli passi]{.pt-matita},
e ogni passo ha una lunghezza proporzionale alla pendenza nel punto in cui ci
si trova: dove la pendenza è forte il passo è lungo, dove è quasi nulla il passo
è corto.

```{figure} ../figures/discesa-gradiente-da-zero.svg
:name: fig-discesa-passi
:alt: "Una curva a forma di valle percorsa da una successione di punti: in orizzontale il valore di un peso, in verticale l'errore che ne risulta. Partendo in alto su un fianco, ogni passo scende verso il fondo, e i passi si accorciano man mano che la pendenza diminuisce, addensandosi vicino al minimo."
:width: 88%

In orizzontale il valore di un peso, in verticale l'errore che ne risulta:
muovere il peso vuol dire spostarsi lungo questa valle, e imparare vuol dire
scendere. I passi si accorciano senza che nessuno ne riduca la lunghezza, perché
la lunghezza è proporzionale alla pendenza, che vicino al fondo è quasi nulla.
```

`````{tab} Elementare

Torna l'escursionista nella nebbia della {doc}`sezione su analisi e
ottimizzazione </Matematica/analisi-ottimizzazione>`: sei su una collina e devi
scendere a valle. Non vedi lontano, ma senti la pendenza sotto i piedi e puoi
fare un passo nella direzione in cui il terreno scende più ripido. Poi ripeti lo
stesso gesto, un passo dopo l'altro.

La lunghezza del passo dipende da due cose insieme: la pendenza che senti sotto
i piedi e un moltiplicatore fisso che scegli tu, il **learning rate** (tasso di
apprendimento), di solito un numero piccolo come $0{,}01$ o $0{,}001$. È la
pendenza ad accorciare i passi vicino al fondo, come nella
{numref}`fig-discesa-passi`, e non il moltiplicatore, che resta fisso.
Se il moltiplicatore è troppo grande scavalchi il fondo della valle e rimbalzi
da un versante all'altro senza mai arrivare; se è troppo piccolo scendi
lentissimo, e dove il terreno è quasi piano i passi diventano così corti che
sembri fermo. La scelta del moltiplicatore è quindi una delle più importanti
dell'addestramento.

Il moltiplicatore, poi, non deve per forza restare lo stesso per tutta la
discesa, né essere identico in ogni direzione. Chi scende può tenere conto
dello slancio, e allungare la falcata quando gli ultimi passi andavano tutti
dalla stessa parte; può anche usare un moltiplicatore diverso per ciascuna
direzione, cioè per ciascuna manopola, piccolo dove il terreno è ripido e
grande dove è quasi piatto. Il principio però resta lo stesso: senti la
pendenza, fai un passo e ripeti.

`````

`````{tab} Superiore

La regola di aggiornamento è la discesa del gradiente:

$$
\theta \leftarrow \theta - \eta \, \nabla_{\theta} \mathcal{L},
$$

dove $\theta$ sono i parametri, $\nabla_{\theta}\mathcal{L}$ è il gradiente
calcolato dalla backpropagation ed $\eta > 0$ è il **learning rate** (o tasso di
apprendimento). Il confine fra un passo troppo lungo e uno accettabile dipende
dalla curvatura. Vicino a un minimo, dove la loss è ben approssimata da una
forma quadratica con hessiana $\mathbf{H}$, la discesa converge se $\eta <
2/\lambda_{\max}(\mathbf{H})$, e diverge lungo la direzione di curvatura
massima non appena $\eta$ supera questa soglia. La soglia coincide con quella
del lemma di discesa di {doc}`Analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>`. Viceversa, un $\eta$ troppo piccolo rende
la convergenza lentissima, e quasi ferma nelle regioni in cui il gradiente è
piccolo.

Gli ottimizzatori moderni aggiungono alla regola una memoria delle direzioni già
percorse (Momentum, che però conserva un solo $\eta$ per tutti i parametri), un
passo diverso per ciascun parametro (RMSProp), o entrambe le cose (Adam
{cite}`kingma2015adam`), ma il principio resta quello della discesa del
gradiente.

`````

Il fatto che i passi si accorcino da soli, come nella
{numref}`fig-discesa-passi`, ha un vantaggio e uno svantaggio. Il vantaggio è
che l'algoritmo rallenta in prossimità del minimo, senza che nessuno glielo
imponga. Lo svantaggio è che rallenta allo stesso modo nelle regioni piatte che
*non* sono il minimo: quelle in cui la loss resta quasi costante pur essendo
ancora alta, e quelle in cui scende in una direzione e sale in un'altra, come
una sella da cavallo. Sono i plateau e le selle di {doc}`Analisi e
ottimizzazione </Matematica/analisi-ottimizzazione>`.

## Mini-batch, epoche e SGD

Calcolare il gradiente su *tutti* i dati a ogni passo darebbe un risultato molto
accurato, ma richiederebbe moltissimo tempo. In pratica l'insieme dei dati si
divide in piccoli gruppi, i **mini-batch** (per esempio di 32 o 64 esempi
ciascuno), e per ogni mini-batch si eseguono un'andata, un ritorno e un
aggiornamento dei pesi. Una passata completa su tutti i mini-batch si chiama
**epoca** (*epoch*), e un addestramento ne comprende spesso decine o centinaia.

Ogni mini-batch, però, è soltanto un campione dei dati estratto a caso, e il
gradiente calcolato su di esso è quindi una stima. La stima è corretta in media,
perché la media su tutti i mini-batch possibili coincide con il gradiente vero,
ma è rumorosa, e in modo diverso a ogni passo. Da qui viene il nome del metodo:
in matematica ciò che dipende dal caso si dice *stocastico*, e il metodo si
chiama **discesa del gradiente stocastica** (SGD, *Stochastic Gradient
Descent*).

Con una stima diversa a ogni passo, la discesa non procede in modo regolare, ma
oscilla. L'oscillazione sembrerebbe un difetto ed è utile, anche se non per la
ragione citata più spesso. Si sente dire che serva a superare i **minimi
locali**, cioè le conche poco profonde in cui la discesa può fermarsi come se
avesse raggiunto il fondo; nelle reti profonde, però, queste conche sembrano
rare {cite}`dauphin2014identifying`. [L'oscillazione serve piuttosto ad
allontanarsi dalle regioni piatte e dalle selle]{.pt-matita}, dove la pendenza
vera è quasi nulla. Anche senza rumore dalle selle si esce, ma più lentamente.

Una discesa del gradiente senza rumore, con un passo abbastanza piccolo e un
punto di partenza scelto a caso, esce da ogni sella vera, cioè da ogni sella in
cui, in almeno una direzione, la superficie della loss scende curvando verso il
basso {cite}`lee2016gradient`. Il numero di passi necessari, però, può crescere
esponenzialmente con il numero dei parametri, cioè moltiplicarsi per un fattore
fisso a ogni parametro in più {cite}`du2017gradient`. Un po’ di rumore riduce
di molto questa attesa. La dimostrazione riguarda una discesa a cui si aggiunge
di proposito una piccola spinta casuale quando la pendenza diventa quasi nulla
{cite}`jin2017escape`; l'oscillazione dei mini-batch somiglia a quella spinta,
ma il risultato non la comprende.

Si dice anche che i mini-batch piccoli portino la discesa a fermarsi in valli
larghe invece che in fessure strette, e che questo sia un vantaggio: una
soluzione che resta buona anche quando la si sposta un po’ dovrebbe comportarsi
meglio sui dati nuovi, quelli che la rete non ha mai visto. Il fenomeno è
documentato {cite}`keskar2017large`; la spiegazione, invece, è contestata,
anche se continua a essere ripetuta come un fatto accertato.

L'obiezione è che "larga" e "stretta", misurate sui valori dei pesi, non dicono
niente sul modello. In una rete con la ReLU, ad esempio, si possono
moltiplicare per dieci i pesi di uno strato, bias compreso, e dividere per dieci
soltanto i pesi dello strato successivo, lasciandone invariato il bias. La rete
calcola esattamente la stessa funzione, perché la ReLU lascia passare i fattori
positivi (dieci volte l'ingresso dà dieci volte l'uscita): il fattore dieci
attraversa lo strato e si semplifica con la divisione per dieci che incontra
subito dopo. Il bias del secondo strato resta invariato perché non moltiplica
niente: si aggiunge alla fine, e il fattore dieci da compensare non passa di
lì.

La funzione e le previsioni sono le stesse, ma i pesi sono ora numeri diversi,
e attorno a questi numeri la valle può essere stretta quanto si vuole. Una
valle è stretta quando basta spostare i pesi di pochissimo perché l'errore
aumenti, ed è ciò che accade ai pesi del secondo strato, appena divisi per
dieci. Ora che sono dieci volte più piccoli, uno spostamento della stessa
entità di prima conta dieci volte di più: un centesimo, su un peso che valeva
uno, era l'uno per cento; su un peso che vale un decimo è il dieci per cento.
Se la stessa rete può stare a piacere in una valle larga o in una stretta, la
larghezza non basta a spiegare perché una rete si comporti bene sui dati nuovi
{cite}`dinh2017sharp`. Il fenomeno si osserva, ma la sua spiegazione è ancora
aperta.

L'obiezione non rende sbagliata la linea di ricerca sulla solidità della
soluzione, che la {doc}`teoria dell'apprendimento
</TeoriaApprendimento/garanzie-e-reti>` segue con la garanzia PAC-Bayes. Questa
garanzia non considera soltanto la larghezza della valle, ma la mette a
confronto con la grandezza dei pesi e con la loro distanza da una distribuzione
fissata prima di vedere i dati. Per questo la moltiplicazione per dieci, che
ingrandisce i pesi di uno strato e restringe la valle dell'altro, ne esce
penalizzata.

## Reti profonde: attenzione ai gradienti

Più la rete è profonda, più strati il gradiente deve attraversare per
raggiungere i primi, e durante il percorso può degradarsi.

```{figure} ../figures/vanishing-exploding-gradients.svg
:name: fig-gradienti-svaniscono
:alt: "Cinque strati affiancati e, dentro ciascuno, una barra che misura l'ampiezza del gradiente che torna indietro dall'uscita verso l'ingresso: alta al quinto strato, si riduce a ogni passaggio fino a essere un trattino quasi invisibile al primo. Quattro frecce indicano la direzione della retropropagazione, da destra verso sinistra."
:width: 92%

Il gradiente si affievolisce tornando indietro. Gli strati vicini all'uscita
ricevono un segnale forte e imparano; i primi strati, che dovrebbero imparare le
cose più elementari (in una foto, i bordi e le macchie di colore), quasi non lo
ricevono.
```

Dietro la {numref}`fig-gradienti-svaniscono` c'è un fatto poco intuitivo: la
rete può continuare ad addestrarsi, e la loss a diminuire. A imparare sono gli
ultimi strati, che si adattano alle uscite dei primi, rimaste quasi come
all'inizio, cioè quasi a caso. Visto dall'esterno l'addestramento sembra
procedere, mentre all'interno i primi strati sono quasi fermi. Se gli strati
sono molti, però, la loss può non diminuire affatto.

"A caso" va preso alla lettera: all'inizio i pesi di una rete si estraggono a
caso, con valori piccoli, e non si pongono a zero. Il percettrone, nella
sezione che porta il suo nome, poteva partire da pesi nulli perché aveva un
neurone solo. In uno strato di cento neuroni, però, con tutti i pesi a zero i
cento neuroni calcolerebbero esattamente lo stesso numero, riceverebbero la
stessa correzione e resterebbero uguali fra loro per sempre, come
mostrava già il biglietto vincente della {doc}`sezione su overfitting e
validazione </MachineLearning/overfitting-validazione>`. L'estrazione casuale
iniziale serve a rompere questa simmetria. Quanto debbano essere piccoli i pesi,
e con quale regola vadano scelti, è una decisione importante, trattata nella
sezione su {doc}`ottimizzazione e regolarizzazione
</DeepLearning/ottimizzazione-regolarizzazione>` del capitolo sul deep learning.

`````{tab} Elementare

Succede come nel gioco del "telefono senza fili". Il messaggio, cioè il
gradiente, parte dall'uscita e viene sussurrato all'indietro da uno strato
all'altro. Se a ogni passaggio si affievolisce, arriva ai primi strati così
debole da non insegnare loro nulla: sono i **gradienti che svaniscono**. Può
succedere anche il contrario, e qui il paragone con il telefono senza fili non
regge più, perché nessuno ha mai sentito un sussurro diventare un urlo passando
di bocca in bocca. Se a ogni strato il messaggio viene moltiplicato per un
numero maggiore di uno, dopo cinquanta strati arriva assordante e manda tutto
in tilt: sono i **gradienti che esplodono**.

Moltiplicando cinquanta volte per $0{,}9$ restano cinque millesimi del valore
di partenza ($0{,}9$ elevato a
$50$ fa $0{,}005$); moltiplicando cinquanta volte per $1{,}1$ il valore diventa
centodiciassette volte più grande. Basta quindi scostarsi di un decimo
dall'uno, in un verso o nell'altro, perché dopo cinquanta strati il messaggio
arrivi spento oppure assordante.

I due difetti, però, si somigliano meno di quanto facciano credere questi due
calcoli, perché il messaggio porta più di una parola alla volta, e ogni
passaggio tratta ciascuna parola a modo suo, alzandone alcune e abbassandone
altre. Se un passaggio le abbassa tutte, e così fanno il successivo e quello
dopo ancora, alla fine non arriva niente: in questo caso lo svanire è
garantito. [Un passaggio che ne alza qualcuna, invece, non garantisce
nulla]{.pt-matita}, perché il passaggio successivo può abbassare quelle e
alzare le altre.

Prendiamo trenta passaggi che a turno raddoppiano una parola e dividono per
dieci l'altra. Alla fine ogni parola è stata raddoppiata quindici volte e divisa
per dieci altre quindici, e la divisione per dieci prevale. Del messaggio di
partenza resta poco più di tre centomiliardesimi, cioè un bisbiglio, benché a
ogni passaggio qualcosa venisse raddoppiato.

Per avere la certezza dell'esplosione servirebbe che ogni passaggio alzasse
tutte le parole, nessuna esclusa, e nelle reti che usano la ReLU (la piega
delle funzioni di attivazione che azzera tutto ciò che arriva negativo) questo
in pratica non accade mai. A ogni strato una parte dei neuroni è spenta, e il
segnale che passa di lì viene azzerato invece che alzato: basta un solo neurone
spento perché la certezza venga meno.

Quello che succede in media, però, si può prevedere in tutti e due i casi. Se i
pesi di partenza sono un po’ troppo grandi, il messaggio in media cresce a ogni
strato; se sono un po’ troppo piccoli, in media cala. Scegliendo bene la
grandezza iniziale dei pesi si evitano quindi tutti e due i difetti all'inizio
dell'addestramento. La scelta iniziale, d'altra parte, non può prevedere ciò
che accade dopo: durante l'addestramento i pesi cambiano, e il messaggio può
crescere di colpo. Per questo, quando il messaggio ha finito di tornare
indietro, se ne misura l'intensità e, se supera una soglia, la si riduce prima
di usarlo per correggere i pesi.

Le reti profonde vanno quindi progettate in modo che il messaggio arrivi
integro fino in fondo, e conosci già uno dei rimedi: la ReLU stessa, che dal
lato positivo lascia passare il segnale senza appiattirlo, come invece fa la
sigmoide. Altri rimedi, come il modo di scegliere i valori iniziali dei pesi e
le scorciatoie che saltano alcuni strati, sono trattati nel capitolo sul deep
learning, nelle sezioni su {doc}`ottimizzazione e regolarizzazione
</DeepLearning/ottimizzazione-regolarizzazione>` e sulle {doc}`architetture che
hanno fatto la storia </DeepLearning/architetture-storiche>`.

`````

`````{tab} Superiore

Il gradiente che raggiunge i primi strati è un prodotto di molti fattori, le
Jacobiane dei singoli strati, cioè le derivate dell'uscita di ciascuno strato
rispetto al suo ingresso:
$\mathbf{J}^{[l]} = \partial\mathbf{a}^{[l]}/\partial\mathbf{a}^{[l-1]} =
\mathrm{diag}\big(g'(\mathbf{z}^{[l]})\big)\,\mathbf{W}^{[l]}$. La ricorsione
di $\boldsymbol{\delta}$ esprime la stessa cosa nel verso opposto: a ogni strato
si moltiplica per una Jacobiana trasposta, come nella {doc}`regola della catena
in più variabili </Matematica/analisi-ottimizzazione>`. La grandezza di queste
matrici si misura con i valori singolari e non con gli autovalori: poiché le
matrici sono diverse l'una dall'altra, non c'è alcuna potenza di una singola
matrice da diagonalizzare, come avvertiva la {doc}`sezione di algebra lineare
</Matematica/algebra-lineare>`.

Se i valori singolari massimi restano sistematicamente minori di $1$, il
prodotto tende a zero esponenzialmente con la profondità (*vanishing
gradient*), e la garanzia è immediata, perché la norma di un prodotto non
supera il prodotto delle norme: $\lVert\prod_l \mathbf{J}^{[l]}\rVert \le
\prod_l \sigma_{\max}(\mathbf{J}^{[l]}) \le c^{\,L}$, dove $\sigma_{\max}$ è il
valore singolare massimo (qui $\sigma$ non indica la sigmoide), $c<1$ è un loro
maggiorante comune e $L$ è il numero di strati attraversati.

Nel verso opposto, però, la situazione non è simmetrica. Il fatto che ogni
fattore allunghi qualche direzione non basta a far esplodere il gradiente,
perché lo strato successivo può accorciare quella stessa direzione: il prodotto
di trenta matrici con $\sigma_{\max}=2$ ciascuna può avere norma
$3\cdot10^{-11}$ (basta alternare $\mathrm{diag}(2;\,0{,}1)$ e
$\mathrm{diag}(0{,}1;\,2)$). [A garantire l'esplosione è il valore singolare
minimo maggiore di $1$]{.pt-matita}, una condizione molto più forte, da chiedere
alle trasposte, che nel ritorno moltiplicano il gradiente $\mathbf{v}$. In
questo caso $\lVert(\prod_l \mathbf{J}^{[l]})^{\top}\mathbf{v}\rVert \ge \prod_l
\sigma_{\min}(\mathbf{J}^{[l]\top})\, \lVert\mathbf{v}\rVert$, dove
$\sigma_{\min}(\mathbf{A}) =
\min_{\lVert\mathbf{x}\rVert=1}\lVert\mathbf{A}\mathbf{x}\rVert$, e la norma non
può che crescere.

Nelle reti con attivazione ReLU, in pratica, questa garanzia non si applica
mai. La Jacobiana di uno strato ReLU ha nulle le righe delle unità spente, cioè
le colonne della trasposta: basta una sola unità spenta perché $\sigma_{\min}$
valga zero. In uno strato da $64$ unità con ingressi casuali le unità spente
sono decine, e il prodotto ha quindi $\sigma_{\min}=0$ per costruzione. La
condizione è sufficiente ma non necessaria, e su queste reti è in pratica
vacua: non esiste una garanzia di esplosione che sia insieme semplice e valida
per ogni ingresso.

In media, però, il calcolo si può fare, e vale in entrambi i versi. In una rete
ReLU con $n$ unità per strato e pesi indipendenti, di media nulla e varianza
$\kappa\cdot 2/n$, la norma quadratica del gradiente cambia in media di un
fattore $\kappa$ a ogni strato attraversato. All'inizializzazione, quindi, il
gradiente svanisce per $\kappa<1$ ed esplode per $\kappa>1$, e la sua norma
varia come $\kappa^{L/2}$: su cinquanta strati e con $\kappa=1{,}2$ cresce di
$1{,}2^{25}\approx 95$ volte. Il caso neutro, $\kappa=1$, corrisponde alla
condizione $\tfrac{1}{2}\,n\,\mathrm{Var}[w]=1$ di He {cite}`he2015delving`,
che l'inizializzazione omonima impone per evitare entrambi i difetti in
partenza.

L'inizializzazione, tuttavia, non controlla l'addestramento: lungo la
traiettoria la loss può presentare pareti ripidissime che nessuna analisi a
priori prevede, soprattutto nelle reti ricorrenti {cite}`pascanu2013difficulty`.
In questi casi l'esplosione si contiene nel momento in cui si verifica, con il
*gradient clipping*, che limita la norma del gradiente a una soglia prefissata.

L'analisi è quella che hanno reso celebre Hochreiter
{cite}`hochreiter1991untersuchungen` e Bengio {cite}`bengio1994learning` nei
loro lavori sulle reti ricorrenti. I rimedi standard sono le attivazioni ReLU al
posto della sigmoide {cite}`glorot2011deep`, un'inizializzazione accurata dei
pesi ({cite}`glorot2010understanding`, {cite}`he2015delving`), la batch
normalization {cite}`ioffe2015batch`, le connessioni residue delle ResNet
{cite}`he2016deep` e, appunto, il *gradient clipping*. Sono queste tecniche ad
aver reso addestrabili reti da centinaia di strati.

`````

## In pratica, con PyTorch

Nella pratica non scriviamo la backpropagation a mano: la eseguono le librerie,
con la differenziazione automatica, che in PyTorch si
chiama *autograd*. A noi restano tre dichiarazioni e un ciclo. Le dichiarazioni
stabiliscono com'è fatta la rete, con quale loss misurare l'errore e con quale
regola spostare i pesi una volta calcolate le derivate. Questa regola si chiama
**ottimizzatore**, e nell'esempio è la discesa del gradiente. Il ciclo ripete
l'andata e il ritorno, un mini-batch dopo l'altro.

Il problema dell'esempio è il riconoscimento delle cifre scritte a mano, il
classico esercizio introduttivo. Ogni immagine è un quadrato di $28\times 28$
pixel in scala di grigio, che disposto in fila diventa un ingresso di $784$
numeri, e le risposte possibili sono $10$, le cifre da $0$ a $9$. Il $64$ dello
strato intermedio, invece, non è imposto dal problema: il numero di neuroni
nascosti è una scelta di chi progetta la rete, e $64$ è un valore ragionevole
per cominciare.

```{code-block} python
:class: pt-non-eseguibile

import torch
from torch import nn, optim

model = nn.Sequential(
    nn.Linear(784, 64), nn.ReLU(),   # strato nascosto
    nn.Linear(64, 10),               # uscita: un punteggio per classe
)

criterion = nn.CrossEntropyLoss()                   # la loss
optimizer = optim.SGD(model.parameters(), lr=0.01)  # discesa del gradiente

for epoca in range(20):
    for X_batch, y_batch in train_loader:  # mini-batch di 32 esempi
        y_pred = model(X_batch)            # forward: la previsione
        loss = criterion(y_pred, y_batch)  # quanto abbiamo sbagliato
        optimizer.zero_grad()              # azzera i gradienti vecchi
        loss.backward()                    # backpropagation automatica
        optimizer.step()                   # aggiornamento dei pesi
```

Il ciclo interno contiene cinque righe, e quattro corrispondono ai movimenti
descritti: i dati avanzano nella rete, la loss misura l'errore,
`loss.backward()` propaga il gradiente all'indietro e `optimizer.step()`
aggiorna i pesi. La riga rimanente, `optimizer.zero_grad()`, azzera i
gradienti, e dimenticarla è un errore frequente: PyTorch somma i gradienti
nuovi a quelli già presenti invece di sostituirli, quindi senza quella riga il
mini-batch corrente si porterebbe dietro anche i gradienti di tutti i
mini-batch precedenti.

Il `nn.ReLU()` fra i due `nn.Linear` è la funzione di attivazione dello strato
nascosto. Manca invece la softmax che di solito chiude un
classificatore, e non per dimenticanza: `nn.CrossEntropyLoss` la include e la
applica ai punteggi grezzi. Chi la aggiunge anche prima della loss la applica
due volte, e il codice non solleva nessuna eccezione, ma il valore della loss è
sbagliato. Infine `train_loader` è l'oggetto che fornisce i dati un mini-batch
alla volta: per ora lo diamo per disponibile, e lo costruisce la sezione sul
{doc}`training loop </PyTorch/addestramento>`.

Il numero di epoche, `20`, non ha niente di speciale, e anzi solleva la domanda
che il codice lascia aperta: quando bisogna fermare l'addestramento? Non quando
la loss sui dati di addestramento smette di diminuire, perché può continuare a
diminuire anche mentre il modello impara a memoria gli esempi che ha visto
invece della regola che li governa. È l’*overfitting* già incontrato in
{doc}`Overfitting e validazione </MachineLearning/overfitting-validazione>`, e
si riconosce nello stesso modo: si tengono da parte dei dati che la rete non
vede mai durante l'addestramento, e ci si ferma quando su quei dati i risultati
smettono di migliorare.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il forward pass è la catena di montaggio: i dati passano da una postazione
  all'altra, ogni postazione li mescola con le proprie manopole, e dall'ultima
  esce la previsione. La loss misura quanto la previsione è lontana dal valore
  vero.
- La backpropagation riparte dalla fine e stabilisce per ogni strato quanto ha
  contribuito all'errore: la quota di uno strato serve a calcolare quella dello
  strato precedente, e un solo passaggio all'indietro basta per tutte le
  manopole.
- La quota di colpa di una manopola è la sua pendenza, cioè di quanto
  cambierebbe l'errore se la si girasse di pochissimo: colpa e pendenza sono due
  nomi della stessa cosa. L'elenco di tutte queste pendenze si chiama gradiente.
- Poi ogni manopola si sposta di poco nel verso che fa diminuire la loss: è la
  discesa del gradiente. La lunghezza del passo è la pendenza moltiplicata per
  il learning rate, il moltiplicatore che scegli tu: dal suo valore dipende se
  si scende a valle, se si rimbalza da un versante all'altro senza arrivare o
  se si procede troppo lentamente.
- Si procede per piccoli gruppi di esempi (i mini-batch), ripassando più volte
  su tutti i dati (le epoche). Nelle reti molto profonde il messaggio che torna
  indietro può affievolirsi fino a non insegnare più niente ai primi strati,
  oppure amplificarsi fino a diventare assordante e mandare tutto in tilt.
  All'inizio si evitano entrambi i difetti scegliendo bene la grandezza iniziale
  dei pesi; durante l'addestramento, un aumento improvviso si contiene nel
  momento in cui si presenta. Per questo una rete profonda va progettata in
  modo che il messaggio arrivi integro fino in fondo, e uno dei rimedi è già
  noto: la ReLU, che dal lato positivo non appiattisce il segnale come fa la
  sigmoide.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il forward pass trasforma i dati in una previsione, uno strato dopo l'altro;
  la loss misura di quanto quella previsione sbaglia.
- La backpropagation è la regola della catena applicata all'indietro, cioè il
  modo inverso della differenziazione automatica: poiché l'uscita è una sola e
  i parametri sono milioni, una sola passata fornisce tutte le derivate. In
  tempo il ritorno costa circa un paio di andate; in memoria richiede di
  conservare le attivazioni di tutti gli strati, che crescono con la profondità
  e con la dimensione del batch.
- I pesi si aggiornano con la discesa del gradiente,
  $\theta \leftarrow \theta - \eta\,\nabla_\theta\mathcal{L}$, dove il learning
  rate $\eta$ regola il passo, la cui lunghezza è
  $\eta\,\lVert\nabla_\theta\mathcal{L}\rVert$.
- Si lavora per mini-batch ed epoche (SGD), e il rumore del campionamento aiuta
  ad allontanarsi da selle e plateau più che dai minimi locali.
- Nelle reti profonde i gradienti possono svanire o esplodere. Come garanzie
  valide per ogni ingresso, i due fenomeni non sono simmetrici:
  $\sigma_{\max} < 1$ su ogni Jacobiana basta a garantire che il gradiente
  svanisca, mentre per garantire l'esplosione servirebbe $\sigma_{\min} > 1$
  sulle trasposte, condizione che con la ReLU in pratica non si verifica mai.
  In media, all'inizializzazione, entrambi i fenomeni dipendono dalla stessa
  quantità, $\tfrac{1}{2}\,n\,\mathrm{Var}[w]$, e l'inizializzazione di He li
  evita entrambi; durante l'addestramento aiutano la batch normalization e le
  connessioni residue, e l'esplosione che si presenta comunque si contiene a
  valle, con il *gradient clipping*.
```

`````

Abbiamo seguito, passo per passo, un calcolo che ormai quasi nessuno esegue a
mano: il percorso del gradiente all'indietro, strato per strato, fino a ogni
singolo peso. Saperlo seguire continua a servire, perché quando un addestramento
non parte uno dei primi sospetti è un gradiente che si è spento lungo il
percorso, oppure che è esploso. Nel {doc}`capitolo su PyTorch
</PyTorch/overview>` scriveremo soltanto l'andata, e sapremo riconoscere che
cosa sta facendo il ritorno.
