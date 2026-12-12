---
titolo_ricerca: "Teoria dell'apprendimento: perché bastano gli esempi"
descrizione: "Perché imparare da un numero finito di esempi può funzionare: la
  distanza fra errore sul campione ed errore vero, dal problema dell'induzione
  in poi."
---
# Teoria dell'apprendimento: perché gli esempi bastano

```{image} ../figures/aperture/teoria-apprendimento.png
:class: pt-apertura only-light
:width: 100%
:alt: Un pollo di profilo che becca tranquillo un mucchietto di grano.
```

```{image} ../figures/aperture/teoria-apprendimento-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un pollo di profilo che becca tranquillo un mucchietto di grano.
```

Per tutta la vita, ogni mattina, un pollo ha visto arrivare con il mangime
l'uomo che lo accudisce; una mattina l'uomo arriva e gli tira il collo. La
storia è di Bertrand Russell, che nel 1912 la racconta per mostrare il punto
debole del ragionamento per **induzione**, cioè del passaggio dai casi già
osservati a quelli futuri. Al pollo, commenta Russell, sarebbero state utili
idee più raffinate sull'uniformità della natura (sul fatto che domani le cose
vadano come ieri) {cite}`russell1912problems`.

Ogni modello che impara dagli esempi si trova nella situazione di quel pollo:
ha osservato mille casi, e sul milleunesimo può soltanto fare una previsione.
I casi già osservati, per quanto numerosi, non dimostrano infatti come andrà il
successivo, e David Hume lo aveva scritto già nel Settecento
{cite}`hume1739treatise`. Qualche pagina dopo la storia del pollo, Russell
conclude che, quando la certezza non si può avere, si deve cercare soltanto la
probabilità.

Settantadue anni dopo, Leslie Valiant diede a quell'idea una forma con cui si
possono fare i calcoli {cite}`valiant1984theory`. La sua definizione rinuncia
alla certezza in due punti precisi. Anzitutto, il modello appreso non deve
essere perfetto ma **approssimativamente corretto**, con un errore che non
supera una tolleranza fissata in anticipo. Inoltre, non deve riuscirci sempre
ma **probabilmente**, cioè per quasi tutti i campioni di esempi che il caso può
fornire. Sono due promesse più deboli della certezza; in cambio, la definizione
chiede di stabilire quanti esempi servono perché valgano insieme.
L'apprendimento così definito si chiama *PAC*, dalle iniziali inglesi di
*probably approximately correct*.

Da questa definizione nasce, in informatica, la **teoria dell'apprendimento**
(*learning theory*), cioè la parte del machine learning che studia perché i
modelli appresi funzionano, e in quali condizioni. Cercando le risposte, la
teoria ha prodotto anche algoritmi nuovi. Il
{doc}`boosting </MachineLearning/alberi-ensemble>`, ad esempio, ha origine da
una domanda posta nell'ambito dell'apprendimento PAC. Per il lavoro
sull'apprendimento PAC, e per altri sulla complessità del calcolo, Valiant ha
ricevuto il premio Turing del 2010, il riconoscimento più alto
dell'informatica.

Le due promesse valgono però a una condizione, e il pollo di Russell la mostra
meglio di qualunque formula. Tutto il ragionamento presuppone che gli esempi
futuri provengano dalla stessa sorgente di quelli passati, che siano estratti
allo stesso modo e che ciascuno sia indipendente dagli altri. Le mattine del
pollo non rispettavano questa condizione: l'ultima non era un'estrazione come
le altre, ma una data segnata su un calendario che il pollo non vedeva.

Quando questa condizione è violata, nessuna garanzia come quella di Valiant
resta valida. È la stessa condizione incontrata studiando
{doc}`i dati che cambiano </MachineLearning/dati-che-cambiano>`.
L'apprendimento online descritto in quella sezione offre invece una garanzia
che non la richiede, e per questo promette meno. Dice di quanto il modello, col
senno di poi, avrà fatto peggio del miglior modello fisso, ma non dice quanto
sbaglierà su un esempio nuovo.

## Due errori, e la distanza fra loro

Per enunciare con precisione le garanzie della teoria servono due grandezze. Il
**rischio empirico** (*empirical risk*) $\hat{R}_S(h)$ è la frazione di errori
che una regola $h$ commette sugli esempi del campione $S$. La lettera che
indica la regola viene da *ipotesi*, il nome che la teoria dà a ogni regola
candidata. Il **rischio** $R(h)$ è la probabilità che la regola sbagli su un
esempio nuovo estratto dalla stessa sorgente. Equivale all'errore medio della
regola su tutti gli esempi che la sorgente può produrre, ciascuno pesato con la
sua frequenza.

Il nome «rischio» viene dalla teoria statistica delle decisioni, dove indica la
perdita attesa, ed «empirico» vuol dire misurato sui dati. Delle due grandezze
soltanto la prima si può calcolare, perché il campione è disponibile mentre la
sorgente degli esempi non è nota. [La teoria dell'apprendimento è lo studio
della distanza fra le due]{.pt-matita}.

`````{tab} Elementare

Un'urna contiene milioni di biglietti. Su ogni biglietto è scritta una domanda
con la sua risposta giusta: ad esempio una foto e il nome dell'animale che
mostra, oppure un'email e la parola «spam» o «buona». Chi costruisce un modello
non può guardare dentro l'urna. Pesca mille biglietti, uno alla volta, e dopo
ogni pescata rimette il biglietto nell'urna e rimescola, in modo che nessuna
pescata dipenda dalle precedenti. Poi prova su quei mille biglietti le sue
regole, ognuna delle quali è un modo diverso di rispondere alle domande.

Per ogni regola si possono considerare due percentuali di errori. La prima,
sui mille biglietti pescati, si può contare e si chiama rischio empirico. La
seconda, su tutti i biglietti dell'urna, si chiama rischio: è quella che
interessa, ma non si può mai contare.

Se la regola fosse stata scelta prima di pescare, la prima percentuale sarebbe
una buona stima della seconda, come un sondaggio fatto bene è una buona stima
del voto. Il margine di errore della stima si calcola come mostra la
{doc}`sezione sulla concentrazione </Matematica/concentrazione>`.

La regola, però, si sceglie dopo aver guardato i biglietti pescati, prendendo
quella che ne sbaglia di meno. Quando le regole sono tante, quella che sbaglia
di meno sui mille biglietti è anche quella che con quei mille è stata più
fortunata. Succede come al vincitore di un concorso in cui conta anche la
sorte: il suo punteggio dipende in parte dalla bravura e in parte dalla
fortuna, ma non dice quanto conti l'una e quanto l'altra.

Lo mostra la storia delle mille persone che lanciano una moneta dieci volte,
già incontrata a proposito dello
{doc}`spazio delle ipotesi </MachineLearning/apprendimento-supervisionato>`.
Qualcuna di loro ottiene dieci teste e sembra bravissima, ma alla prova
successiva fa come tutte le altre. In questa storia le persone sono le regole
in gara.

Per questo non basta che, per una sola regola, la percentuale di errori sui
biglietti pescati sia vicina a quella sull'intera urna. Come non si sa in
anticipo chi farà dieci teste, così non si sa quale regola vincerà. Le due
percentuali devono quindi essere vicine per tutte le regole fra cui si sceglie,
contemporaneamente: allora, qualunque sia la regola vincitrice, della sua
percentuale sui biglietti pescati ci si può fidare.

Questa garanzia, inoltre, deve valere qualunque cosa sia scritta sui biglietti,
perché nessuno può guardare dentro l'urna. Deve valere anche per l'urna
peggiore, quella riempita apposta per ingannare chi pesca. Il contenuto
dell'urna, con le proporzioni dei vari biglietti, si chiama
**distribuzione dei dati**. Restano due domande, a cui risponde il resto della
teoria: quante regole si possono mettere in gara prima che la garanzia smetta
di valere, e quanti biglietti bisogna pescare per mantenerla valida.

L'urna, poi, deve restare la stessa. Se il biglietto che conta, quello di
domani, viene pescato da un'altra urna, i mille pescati prima non dicono più
niente su quel biglietto, come è successo al pollo.

`````

`````{tab} Superiore

Sia $\mathcal{D}$ una distribuzione ignota su $\mathcal{X}\times\mathcal{Y}$, e
sia $S = \big((x_1,y_1),\dots,(x_m,y_m)\big)\sim\mathcal{D}^m$ un campione
i.i.d. La notazione è quella dei testi di teoria dell'apprendimento
{cite}`mohri2018foundations`, e differisce in tre punti da quella della
{doc}`sezione sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>`. In primo luogo,
$\mathcal{D}$ indica la distribuzione, mentre l'insieme di addestramento, che
in quella sezione si chiamava $\mathcal{D}$, si chiama ora $S$. In secondo
luogo, le $x_i$ appartengono a un insieme qualunque $\mathcal{X}$, non
necessariamente di vettori, e per questo restano in tondo. Infine, la regola è
un'ipotesi $h$, scelta nello spazio delle ipotesi $\mathcal{H}$, e prende il
posto di $f_\theta$.

Per un'ipotesi $h:\mathcal{X}\to\mathcal{Y}$ e per la perdita 0-1, il rischio
(detto anche errore di generalizzazione) e il rischio empirico sono definiti da

$$
R(h) = \Pr_{(x,y)\sim\mathcal{D}}\big[h(x)\neq y\big],
\qquad
\hat{R}_S(h) = \frac{1}{m}\sum_{i=1}^{m}\mathbb{1}\big[h(x_i)\neq y_i\big].
$$

Il rischio empirico coincide con la perdita media $\mathcal{L}$ della sezione
sull'apprendimento supervisionato, calcolata con la perdita 0-1. Consideriamo
ora un'ipotesi $h$ fissata prima di osservare $S$. In questo caso
$\hat{R}_S(h)$ è la media di $m$ variabili di Bernoulli indipendenti di
parametro $R(h)$, e per la disuguaglianza di Hoeffding vale
$|R(h)-\hat{R}_S(h)|\le\sqrt{\log(2/\delta)/(2m)}$ con probabilità almeno
$1-\delta$.

L'ipotesi restituita dall'algoritmo, $h_S$, dipende però da $S$, e per essa la
disuguaglianza precedente non è più garantita. Se poi l'algoritmo sceglie
l'ipotesi che commette meno errori sul campione (è la **minimizzazione del
rischio empirico**, *empirical risk minimization*), $\hat{R}_S(h_S)$ è anche
una stima del rischio distorta verso il basso. Infatti, detta $h^*$ la migliore
ipotesi di $\mathcal{H}$, vale
$\mathbb{E}\hat{R}_S(h_S)\le\mathbb{E}\hat{R}_S(h^*)=R(h^*)\le\mathbb{E}R(h_S)$.
Il meccanismo è lo stesso della maledizione del vincitore, descritta nella
{doc}`sezione sulla concentrazione </Matematica/concentrazione>`. Il rimedio
consiste nel richiedere che lo scarto fra rischio e rischio empirico sia
piccolo (al più $\varepsilon$), con probabilità elevata (almeno $1-\delta$),
per tutte le ipotesi contemporaneamente. È la **convergenza uniforme**
(*uniform convergence*),

$$
\Pr_{S\sim\mathcal{D}^m}\Big[\sup_{h\in\mathcal{H}}
\big|R(h)-\hat{R}_S(h)\big| > \varepsilon\Big] \le \delta,
$$

proprietà che vale per qualunque $h$ scelta in $\mathcal{H}$ a partire dai
dati, $h_S$ compresa. I risultati che seguono stabiliscono quanto grande debba
essere $m$ perché la convergenza uniforme valga, in funzione della ricchezza di
$\mathcal{H}$. Valgono per ogni $\mathcal{D}$, e per questo si dicono garanzie
*distribution-free*: sono utili perché nessuno conosce la distribuzione.

L'unica condizione imposta alla sorgente è che il campione sia i.i.d. e che la
distribuzione su cui si valuta il modello coincida con quella su cui lo si è
addestrato. Quando questa condizione non è soddisfatta le garanzie non valgono
più, a meno di sapere di quanto le due distribuzioni differiscono. Il pollo di
Russell ne è il caso estremo.

`````

In questo capitolo vediamo diverse misure della ricchezza di una famiglia di
regole, cioè dell'insieme delle regole fra cui si sceglie. Ciascuna misura
serve a superare il limite della precedente. Quando le regole candidate sono in
numero finito basta contarle, e si trova che gli esempi necessari crescono
pochissimo con il numero delle regole (ogni volta che le regole raddoppiano
servono sempre gli stessi pochi esempi in più). Lo mostra la sezione su
{doc}`che cosa vuol dire imparare in senso PAC <pac>`.

Le regole possono invece essere infinite, come tutte le rette del piano o tutti
i valori di una soglia (cioè di una regola che risponde sì sopra un certo
valore e no sotto). In questo caso non si possono contare, e al posto delle
regole si contano le classificazioni diverse che esse producono su $m$ punti.
Fino a un certo numero di punti, disposti nel modo più favorevole, le regole
producono tutte le classificazioni, cioè riescono a dividere i punti fra le due
classi in ogni modo possibile, e questo numero è la
{doc}`dimensione VC <dimensione-vc>`.

Anche questa misura ha un limite, perché considera il caso peggiore fra tutte
le distribuzioni possibili e può quindi essere troppo pessimista. Si misura
allora la ricchezza della famiglia di regole sui dati disponibili: si assegnano
agli esempi etichette casuali e si guarda quanto bene le sue regole riescono a
seguirle. Si ottiene così la
{doc}`complessità di Rademacher <rademacher-margine>`, e con essa trova la sua
giustificazione il margine della SVM.

Le garanzie che si ottengono con queste misure hanno tutte la stessa forma: con
probabilità elevata, il rischio di una regola non supera il suo rischio
empirico più un termine aggiuntivo. Questo termine cresce con la ricchezza
della famiglia e diminuisce all'aumentare del numero degli esempi.

Resta infine un esperimento che mette in crisi tutte e tre le misure: le reti
neurali imparano senza fatica anche etichette casuali. Il motivo per cui
generalizzano, quando ci riescono, va quindi cercato
{doc}`fuori dalla sola ricchezza del modello <garanzie-e-reti>`.
