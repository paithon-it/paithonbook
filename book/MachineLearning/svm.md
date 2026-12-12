---
titolo_ricerca: "Support vector machine: il classificatore a margine massimo"
descrizione: "Come funziona una support vector machine: la retta che separa i
  dati con il margine più largo, il margine morbido per i dati imperfetti."
---
# Support Vector Machine: il margine massimo

Disegna su un foglio due nuvole di punti, pallini blu a sinistra e quadratini
rossi a destra, e traccia una retta che le separi: è un compito facile. Traccia
poi *un'altra* retta che le separi altrettanto bene, e poi un'altra ancora. Se
le due nuvole sono ben distinte, le rette che le separano sono infinite. Quale
conviene scegliere?

La regressione logistica, descritta nella {doc}`sezione sull'apprendimento
supervisionato </MachineLearning/apprendimento-supervisionato>`, non affronta
la questione. Il suo addestramento cerca i pesi che rendono più probabili le
etichette osservate, ma quando le due nuvole sono separabili questa
probabilità continua ad aumentare man mano che i pesi crescono, senza mai
raggiungere un massimo. La retta a cui l'addestramento arriva dipende quindi
da quanto si regolarizzano i pesi e da quando si interrompe l'addestramento.
La **Support Vector Machine** (SVM), invece, dà alla questione una risposta
precisa: fra tutte le rette che separano le due classi prende la più
*prudente*, cioè quella che lascia il corridoio più largo possibile.

## La retta più prudente

Data una frontiera che divide le due classi, se ne misura la distanza
dall'esempio più vicino di ciascuna classe: questa distanza è il **margine**
(*margin*), e il corridoio che la frontiera lascia libero ha larghezza doppia.
[Fra tutte le frontiere possibili, la SVM sceglie quella con il margine
massimo]{.pt-matita}.

La ragione di questa scelta è la robustezza. Una frontiera che passa rasente
agli esempi già visti classifica male il primo esempio nuovo che cade appena
oltre; una frontiera che li tiene tutti lontani, invece, classifica bene anche
un esempio nuovo che cada un po’ più in là. In termini quantitativi, l'errore
sugli esempi nuovi è limitato da una quantità che dipende dal rapporto fra il
margine e l'ingombro dei dati, e non dal numero delle dimensioni, come
dimostra la {doc}`sezione su Rademacher e il margine
</TeoriaApprendimento/rademacher-margine>`. Di conseguenza la garanzia non
peggiora nemmeno quando i dati vengono portati in spazi di dimensione enorme,
come fanno i kernel.

```{figure} ../figures/svm-margine.svg
:name: fig-svm-margine
:alt: Due classi di punti nel piano, cerchi teal e quadrati terracotta, separate da un iperpiano nero e da due rette di margine parallele tratteggiate che delimitano un corridoio. I punti che toccano le rette di margine, i vettori di supporto, sono cerchiati in ocra; una doppia freccia misura la larghezza del corridoio, pari a due su norma di w.
:width: 80%

Tra le infinite rette che separano le due classi, la SVM sceglie quella che
massimizza il margine, la distanza dai punti più vicini: il corridoio è
largo il doppio. Solo quei punti (i vettori di supporto, cerchiati in ocra)
determinano la soluzione.
```

Come mostra la {numref}`fig-svm-margine`, la soluzione è determinata dai soli
punti che toccano i bordi del corridoio. Tutti gli altri, per quanto numerosi,
non hanno alcun ruolo finché restano fuori dalla fascia: si potrebbero
cancellare, o spostare senza farli entrare nel corridoio, e il confine non si
muoverebbe affatto. Poiché sostengono la frontiera, i punti sul bordo si
chiamano **vettori di supporto** (*support vectors*): «vettori» perché ogni
esempio è un vettore di caratteristiche $\mathbf{x}_i$, «di supporto» perché la
soluzione poggia su di loro. In questo la SVM differisce in modo sostanziale
dalla regressione logistica, la cui frontiera dipende, anche se poco, da
*tutti* i dati.

L'idea del margine massimo non è recente, e non nasce dove ci si aspetterebbe:
nasce a Mosca, all'Istituto di Problemi di Controllo, dove dal 1962 Vladimir
Vapnik ne discuteva con Alexander Lerner e Alexey Chervonenkis. Il metodo si
chiamava *metodo del ritratto generalizzato*, e Vapnik e Lerner lo pubblicano
nel 1963 {cite}`vapnik1963pattern`; l'anno successivo Vapnik e Chervonenkis ne
ricavano il classificatore a margine massimo per dati separabili. Le due
aggiunte che lo rendono utilizzabile nella pratica arrivano trent'anni dopo,
dai laboratori Bell: i kernel, che rendono curva la frontiera rettilinea
(Boser, Guyon e Vapnik, 1992 {cite}`boser1992training`), e il margine morbido,
che tollera i punti fuori posto (Cortes e Vapnik, 1995
{cite}`cortes1995support`).

Per un decennio, prima della diffusione del deep learning, le SVM sono state
il classificatore di riferimento. Il loro addestramento è infatti un problema
convesso con una soluzione unica, l'errore di generalizzazione ha una garanzia
teorica, e su problemi come le cifre scritte a mano e la classificazione dei
testi i risultati erano fra i migliori dell'epoca. Restano una scelta
ragionevole fino a qualche decina di migliaia di esempi, ma non oltre, perché
il costo dell'addestramento con un kernel cresce fra $O(m^2)$ e $O(m^3)$ con il
numero $m$ di esempi.

## Il classificatore a massimo margine

La frontiera è un iperpiano, cioè l'insieme dei punti $\mathbf{x}$ che
soddisfano $\mathbf{w}^\top\mathbf{x} + b = 0$. In due dimensioni l'iperpiano è
una retta, in tre un piano; in $d$ dimensioni è un oggetto di dimensione
$d-1$, che divide lo spazio nelle due metà $\mathbf{w}^\top\mathbf{x} + b > 0$
e $\mathbf{w}^\top\mathbf{x} + b < 0$. Il vettore $\mathbf{w}$ è perpendicolare
all'iperpiano e ne fissa l'orientamento, mentre il numero $b$ ne fissa la
posizione. La distanza di un punto $\mathbf{x}$ dall'iperpiano è
$\lvert\mathbf{w}^\top\mathbf{x} + b\rvert/\lVert\mathbf{w}\rVert$.

`````{tab} Elementare

Il confine fra due quartieri di case si può tracciare rasente al muro
dell'ultima villetta. In quel caso basta che una casa nuova sorga un metro più
in là perché si trovi dalla parte sbagliata. Se invece lo si traccia nel mezzo
del prato che separa i quartieri, il più lontano possibile dalle case di
entrambi i lati, le case nuove hanno spazio per sorgere senza finire dalla
parte sbagliata. Il corridoio della {numref}`fig-svm-margine` corrisponde a
quel prato, e il compito della SVM è tradurre in numeri l'indicazione «nel
mezzo».

L'equazione dell'iperpiano, $\mathbf{w}^\top \mathbf{x} + b = 0$, contiene lo
stesso calcolo che la regressione logistica faceva prima di comprimere il
risultato nella curva a S. Moltiplica ogni caratteristica del punto per il suo
peso, somma tutto, aggiungi il numero di partenza $b$ e guarda il segno del
risultato: è positivo da una parte del confine, negativo dall'altra e zero sul
confine stesso.

Nella formula, $\mathbf{w}$ è l'elenco dei pesi, che stabilisce l'orientamento
della frontiera; $\mathbf{x}$ è l'elenco delle caratteristiche del punto; $b$
sposta la frontiera avanti o indietro. La scrittura $\mathbf{w}^\top
\mathbf{x}$ è solo un modo compatto per dire «moltiplica a coppie e somma».

La novità della SVM sta nel criterio con cui sceglie $\mathbf{w}$ e $b$: [fra
tutte le frontiere che separano i due quartieri, prende quella che lascia
attorno a sé lo spazio vuoto più ampio]{.pt-matita}, perché più il corridoio è
largo, più il classificatore è robusto.

Per dire quanto è largo il corridoio, però, bisogna prima mettersi d'accordo
sull'unità di misura, che il problema non fornisce: il righello lo scegliamo
noi. Stabiliamo che il corridoio sia la fascia in cui quel calcolo (i pesi per
le caratteristiche, sommati, più $b$) dà un valore fra $-1$ e $+1$. I due
bordi sono allora le linee in cui il calcolo vale $-1$ e $+1$, e il confine,
dove vale zero, corre nel mezzo. Da questa scelta discende una sola regola,
uguale per tutti: ogni punto di cui conosciamo già la classe deve stare dalla
propria parte e fuori dalla fascia.

Una volta scelto il righello, la larghezza non si misura più sul disegno: si
ricava dai pesi, e vale $2$ diviso la lunghezza dell'elenco $\mathbf{w}$. La
lunghezza di un elenco di numeri si calcola con il teorema di Pitagora, come
la diagonale di un rettangolo.

Prendiamo, ad esempio, una dimensione sola. Con il peso $1$ il valore passa da
$-1$ a $+1$ quando ci si sposta di due unità, e il corridoio è largo $2$; con
il peso $2$ basta spostarsi di una sola unità, e il corridoio si stringe a
$1$. A un corridoio largo corrisponde dunque un elenco corto, e la richiesta
«trova il corridoio più largo» diventa «accorcia $\mathbf{w}$ il più possibile,
senza infrangere quella regola». Questo problema ha una sola risposta migliore
di tutte, e chi la cerca non rischia di fermarsi in una conca che sembra il
fondo e non lo è.

`````

`````{tab} Superiore

Fissiamo la scala imponendo che gli esempi più vicini alla frontiera
soddisfino $\mathbf{w}^\top \mathbf{x} + b = \pm 1$, cioè che giacciano sulle
due rette di margine. Con la convenzione $y_i \in \{-1, +1\}$ per le etichette
delle due classi, la condizione che ogni punto stia dalla parte giusta *e fuori
dal corridoio* si esprime con un'unica disuguaglianza:

$$
y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1, \qquad i = 1, \dots, m.
$$

Per un punto sul bordo, la distanza dall'iperpiano è il margine, $M = 1/\lVert
\mathbf{w}\rVert$; la larghezza totale del corridoio, da un bordo all'altro, è
quindi

$$
\text{larghezza} = 2M = \frac{2}{\lVert \mathbf{w}\rVert}.
$$

La formula si ricava in due righe, e la dimostra per intero l'approccio della
strada più larga, che ricostruisce il problema da capo. Massimizzare il
margine equivale dunque a *minimizzare* $\lVert \mathbf{w}\rVert$ o, per
comodità, il suo quadrato, che è differenziabile ovunque. Il problema del
**margine rigido** (*hard margin*) è quindi

$$
\min_{\mathbf{w},\,b}\ \tfrac{1}{2}\lVert \mathbf{w}\rVert^2
\quad\text{soggetto a}\quad
y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 \ \ \forall i,
$$

dove $\mathbf{w}$ è il vettore dei pesi, $b$ il termine di bias, $\mathbf{x}_i$
l’$i$-esimo esempio e $y_i \in \{-1,+1\}$ la sua etichetta. Si tratta di un
problema di programmazione quadratica *convesso*, con funzione obiettivo
strettamente convessa in $\mathbf{w}$. Ne segue che, [se i dati sono
separabili, la soluzione $(\mathbf{w}, b)$ esiste ed è unica]{.pt-matita}, e che
non esistono minimi locali in cui l'ottimizzazione possa arrestarsi. L'unicità
vale anche per $b$, che non compare nell'obiettivo, perché all'ottimo ogni
classe ha almeno un punto sul bordo del margine. Se invece i dati non sono
separabili, nessuna coppia rispetta tutti i vincoli e il problema non ha
soluzione.

Sui dati separabili la verosimiglianza della regressione logistica non ha un
massimo, e la discesa del gradiente fa crescere la norma dei pesi come
$\log t$, dove $t$ è il numero di passi. Con un learning rate abbastanza
piccolo, tuttavia, la direzione dei pesi converge a quella del margine rigido
{cite}`soudry2018implicit`. Il risultato vale per il modello senza bias, oppure
con il bias trattato come un peso in più, e quindi penalizzato anch'esso. In
altri termini, il margine massimo è la soluzione verso cui la regressione
logistica tende quando non la si arresta, ed è questo il legame fra i due
modelli.

`````

### Un esempio con i numeri

Vediamo ora un esempio con numeri concreti, in due dimensioni: quattro punti,
due per classe, tutti sulla stessa diagonale.

`````{tab} Elementare

Lungo una diagonale ci sono quattro case: due del quartiere blu, in $(0,0)$ e
$(-1,-1)$, e due del quartiere rosso, in $(2,2)$ e $(3,3)$. Le due case più
vicine fra loro, una per quartiere, sono quelle in $(0,0)$ e in $(2,2)$, e sono
loro a decidere dove passa il confine. Il corridoio più largo possibile va
dall'una all'altra, e il confine corre lungo il suo mezzo: taglia la diagonale
di traverso a metà strada, nel punto $(1,1)$.

Quanto è largo il corridoio? In questo caso la larghezza è la distanza fra le
due case, e si calcola con il teorema di Pitagora: da $(0,0)$ a $(2,2)$ ci sono
$2$ passi in orizzontale e $2$ in verticale, quindi la distanza è
$\sqrt{2^2 + 2^2} = \sqrt{8} \approx 2{,}8$.

La larghezza coincide con la distanza fra le due case perché le case stanno
l'una di fronte all'altra, ai due lati del corridoio. Se fossero sfalsate, la
distanza fra loro comprenderebbe anche un tratto di cammino *lungo* il
corridoio, che con la larghezza non ha niente a che fare. Il calcolo con i pesi
elimina quel tratto in più, perché misura la distanza di traverso al
corridoio.

Proviamo ora con i pesi. Per questo confine vanno bene i pesi $0{,}5$ e
$0{,}5$, con numero di partenza $-1$. Sulla casa in $(0,0)$ il calcolo dà
$0{,}5\cdot 0 + 0{,}5\cdot 0 - 1 = -1$, e su quella in $(2,2)$ dà
$0{,}5\cdot 2 + 0{,}5\cdot 2 - 1 = +1$: le due case stanno sui due bordi della
fascia, una per parte. Le due case più lontane danno $-2$ e $+2$, il doppio, e
stanno ben fuori dalla fascia.

La stessa larghezza si ottiene anche partendo dai pesi. L'elenco
$(0{,}5;\ 0{,}5)$ ha lunghezza $\sqrt{0{,}5^2 + 0{,}5^2} \approx 0{,}71$, e $2$
diviso $0{,}71$ dà $2{,}8$, la misura trovata prima con Pitagora.

Restano le due case lontane. Se le cancelli dal foglio, il confine non si
sposta di un millimetro, perché non toccano il corridoio. [Le due case sul
bordo sono i vettori di supporto, e sostengono l'intera soluzione]{.pt-matita}.

`````

`````{tab} Superiore

Consideriamo quattro punti:

| punto | coordinate | classe $y_i$ |
|-------|------------|--------------|
| $\mathbf{x}_1$ | $(0,\,0)$  | $-1$ |
| $\mathbf{x}_2$ | $(2,\,2)$  | $+1$ |
| $\mathbf{x}_3$ | $(-1,-1)$  | $-1$ |
| $\mathbf{x}_4$ | $(3,\,3)$  | $+1$ |

I punti giacciono tutti sulla diagonale. Per simmetria, l'iperpiano di massimo
margine è perpendicolare alla diagonale e passa a metà strada fra
$\mathbf{x}_1$ e $\mathbf{x}_2$, quindi per il punto $(1,1)$. Questa condizione
fissa la *direzione* di $\mathbf{w}$, che è quella della diagonale $(1,1)$. La
convenzione $\mathbf{w}^\top \mathbf{x} + b = \pm 1$ sui punti di margine
fissa invece la *scala*, e i due vincoli imposti in $\mathbf{x}_1$ e in
$\mathbf{x}_2$ danno

$$
\mathbf{w} = (0{,}5,\ 0{,}5), \qquad b = -1.
$$

Verifichiamo che i due punti più interni, $\mathbf{x}_1$ e $\mathbf{x}_2$,
soddisfino $y_i(\mathbf{w}^\top \mathbf{x}_i + b) = 1$, e quindi giacciano
sulle rette di margine:

- $\mathbf{x}_1=(0,0)$, classe $-1$:
  $\;\mathbf{w}^\top \mathbf{x}_1 + b = 0{,}5\cdot 0 + 0{,}5\cdot 0 - 1 = -1$,
  e $\;y_1(-1) = (-1)(-1) = 1$. ✓
- $\mathbf{x}_2=(2,2)$, classe $+1$:
  $\;\mathbf{w}^\top \mathbf{x}_2 + b = 0{,}5\cdot 2 + 0{,}5\cdot 2 - 1 = 1$,
  e $\;y_2(1) = (+1)(1) = 1$. ✓

Questi due punti sono i vettori di supporto. Gli altri due si trovano più
lontano, oltre il margine, e per essi il vincolo vale con la disuguaglianza
*stretta*:

- $\mathbf{x}_3=(-1,-1)$:
  $\;\mathbf{w}^\top \mathbf{x}_3 + b = -0{,}5 - 0{,}5 - 1 = -2$,
  e $\;y_3(-2) = (-1)(-2) = 2 \ge 1$. ✓
- $\mathbf{x}_4=(3,3)$:
  $\;\mathbf{w}^\top \mathbf{x}_4 + b = 1{,}5 + 1{,}5 - 1 = 2$,
  e $\;y_4(2) = (+1)(2) = 2 \ge 1$. ✓

La larghezza del corridoio è

$$
\frac{2}{\lVert \mathbf{w}\rVert} = \frac{2}{\sqrt{0{,}5^2 + 0{,}5^2}}
= \frac{2}{\sqrt{0{,}5}} = \frac{2}{0{,}707} \approx 2{,}83 = 2\sqrt{2}.
$$

Il valore coincide con la distanza euclidea fra $\mathbf{x}_1=(0,0)$ e
$\mathbf{x}_2=(2,2)$, che vale $\sqrt{2^2+2^2}=\sqrt{8}=2\sqrt{2}$, perché i
due vettori di supporto, uno per classe, stanno l'uno di fronte all'altro sui
bordi opposti del corridoio. Eliminare $\mathbf{x}_3$ e $\mathbf{x}_4$ non
cambia nulla, perché [la soluzione dipende solo dai due punti sul
bordo]{.pt-matita}.

`````

## Quando i dati non sono perfetti: il margine morbido

Il margine rigido ha due difetti strettamente legati. Il primo è che pretende
dati *perfettamente* separabili, mentre nel mondo reale le classi si
sovrappongono quasi sempre. Il secondo è che un solo punto fuori posto, ad
esempio un outlier o un errore di misura, può stravolgere la soluzione o
renderla impossibile. Cortes e Vapnik {cite}`cortes1995support` rispondono a
entrambi con il **margine morbido** (*soft margin*), che ammette qualche
violazione dei vincoli in cambio di una penalità.

La penalità di un punto dipende da un solo numero, il suo **margine
funzionale** (*functional margin*) $y_i(\mathbf{w}^\top\mathbf{x}_i + b)$, dove
$y_i$ è l'etichetta del punto, $+1$ per una classe e $-1$ per l'altra. Il
margine funzionale vale $1$ per un punto appoggiato al bordo del corridoio,
cresce man mano che il punto si allontana dalla frontiera dalla parte giusta e
diventa negativo quando il punto si trova dalla parte sbagliata.

```{figure} ../figures/tre-perdite-e-il-margine.svg
:name: fig-tre-perdite
:alt: Un grafico con in orizzontale il margine del punto, cioè la sua classe moltiplicata per il punteggio del classificatore, da meno due a tre e mezzo, e in verticale la perdita. Tre curve. La perdita zero-uno, tratteggiata, vale uno a sinistra dello zero e cade a zero a destra. La hinge della SVM, in terracotta, scende dritta da tre fino a toccare lo zero esattamente nel punto uno, il bordo del corridoio, e da lì in poi resta appoggiata all'asse. La log-loss della regressione logistica, in teal, scende anche lei ma senza mai toccare l'asse: nel punto uno vale ancora zero virgola quarantacinque e nel punto tre zero virgola zero sette. Una riga verticale tratteggiata segna il punto uno. In basso tre zone: a sinistra dello zero il punto sta dalla parte sbagliata, fra zero e uno sta dentro il corridoio, oltre uno sta fuori e dalla parte giusta. Sotto, la riga che chiude: solo la hinge diventa esattamente zero, ed è da lì che vengono i vettori di supporto.
:width: 88%

La perdita di un punto dipende solo da dove sta rispetto al corridoio. Quella
della SVM va a zero appena il punto è fuori, e da lì in poi quel punto non
conta più; quella della regressione logistica si abbassa senza mai annullarsi,
e vale ancora $0{,}45$ sul bordo e $0{,}07$ tre volte più in là (in base 2,
divisa per $\ln 2$, perché valga $1$ nell'origine come la perdita 0-1).
```

`````{tab} Elementare

Torniamo al confine fra i due quartieri. Se una villetta isolata sorge nel
prato dalla parte dell'altro quartiere, non ha senso stravolgere tutto il
confine per lasciarla dalla sua parte: è meglio tracciare comunque un
corridoio largo e tenere conto di quelle poche eccezioni.

La SVM a margine morbido fa proprio questo: [registra le eccezioni una per
una, e a ciascuna assegna una multa proporzionata allo
sconfinamento]{.pt-matita}. Una casa che si è spinta appena dentro il
corridoio paga poco, una che è finita dalla parte sbagliata paga molto, e una
che è rimasta fuori dal corridoio, dalla parte giusta, non paga niente: la sua
multa è esattamente zero. È la linea color terracotta della
{numref}`fig-tre-perdite`, che scende, tocca lo zero sul bordo del corridoio e
da lì in poi resta appoggiata all'asse. Alla fine la quantità da rendere più
piccola possibile è una sola: quanto è stretto il corridoio, più la somma di
tutte le multe.

Quanto pesano le multe rispetto alla larghezza lo stabilisce un iperparametro,
indicato con $C$:

- con $C$ grande l'iperparametro dice «non tollero errori»: il corridoio si
  stringe pur di lasciare quasi tutte le case dalla parte giusta, e si rischia
  di inseguire il rumore, cioè l'overfitting;
- con $C$ piccolo dice «accetto qualche sbavatura»: il corridoio si allarga e
  diventa più robusto, anche a costo di lasciare qualche casa dentro la fascia.

È lo stesso compromesso bias-varianza descritto nella {doc}`sezione
sull'overfitting <overfitting-validazione>`, ma con il verso rovesciato
rispetto alla regolarizzazione: qui un $C$ *grande* significa un freno
*debole*.

`````

`````{tab} Superiore

Introduciamo per ogni esempio una **variabile di slack** (*slack variable*)
$\xi_i \ge 0$, che misura di quanto il punto viola il proprio margine, e ne
aggiungiamo la somma alla funzione obiettivo:

$$
\min_{\mathbf{w},\,b,\,\xi}\ \tfrac{1}{2}\lVert \mathbf{w}\rVert^2
+ C\sum_{i=1}^{m}\xi_i
\quad\text{soggetto a}\quad
y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 - \xi_i,\ \ \xi_i \ge 0,
$$

dove $\xi_i$ è la violazione dell’$i$-esimo punto e $C > 0$ regola il
compromesso fra un corridoio largo ($\lVert \mathbf{w}\rVert$ piccolo) e poche
violazioni ($\sum\xi_i$ piccolo). Eliminando i vincoli, il problema si
riscrive come la minimizzazione della **hinge loss** più un termine di
regolarizzazione:

$$
\min_{\mathbf{w},\,b}\ \sum_{i=1}^{m}
\max\!\big(0,\ 1 - y_i\,(\mathbf{w}^\top \mathbf{x}_i + b)\big)
+ \frac{1}{2C}\lVert \mathbf{w}\rVert^2 .
$$

La hinge loss $\max(0,\,1 - y_i f(\mathbf{x}_i))$, dove
$f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$, è nulla per i punti
classificati correttamente e fuori dal margine, e cresce *linearmente* per
quelli dentro la fascia o dalla parte sbagliata. È l'analogo, per la SVM,
della log-loss della regressione logistica, con una differenza: oltre il
margine è piatta. Per questo motivo ignora del tutto i punti «facili», ed è
da qui che deriva la sparsità della SVM, la cui soluzione dipende dai soli
vettori di supporto.

La piattezza ha anche un'altra conseguenza. Il minimizzatore della hinge loss
attesa, calcolata sull'intera distribuzione dei dati, è $f(\mathbf{x}) =
\operatorname{sign}\bigl[P(y = +1 \mid \mathbf{x}) - \tfrac12\bigr]$, mentre
quello della log-loss è il logit di $P(y = +1 \mid \mathbf{x})$
{cite}`hastie2009elements`. La SVM stima quindi la classe e non la sua
probabilità, e il punteggio $f(\mathbf{x})$ non va interpretato come un grado
di confidenza. Quando serve una probabilità, il punteggio va ricalibrato: lo
scaling di Platt, descritto nella {doc}`sezione sulle metriche <metriche>`, è
nato proprio per le SVM.

In questa forma si legge chiaramente anche il ruolo di $C$. Il coefficiente
della penalità $\lVert \mathbf{w}\rVert^2$ è $1/(2C)$, quindi [$C$ è
inversamente proporzionale alla forza di regolarizzazione]{.pt-matita}. Un $C$
grande dà una penalità debole, e quindi un margine stretto e una varianza alta;
un $C$ piccolo dà una penalità forte, e quindi un margine largo e un bias più
alto. Questo parametro corrisponde all'iperparametro $\lambda$ della
{doc}`sezione sull'overfitting <overfitting-validazione>`, con il verso
invertito e con un'avvertenza sulla normalizzazione. La loss Ridge era
*mediata* sugli $m$ esempi, mentre qui la hinge loss è *sommata*; riportate le
due alla stessa convenzione, l'identificazione è $\lambda = 1/(2Cm)$, dove $m$
è il numero di esempi del dataset.

La lettera $C$, inoltre, non ha lo stesso significato in tutti i testi, e un
confronto a occhio fra due grafici può trarre in inganno. Qui, in scikit-learn
e in *The Elements of Statistical Learning* {cite}`hastie2009elements`, $C$ è
il peso della penalità sulle violazioni, per cui un valore grande stringe il
corridoio. In *An Introduction to Statistical Learning*
{cite}`james2023introduction` la stessa lettera indica invece il *budget*
concesso alle violazioni: un $C$ grande allora allarga il corridoio e aumenta
il numero dei vettori di supporto. Prima di interpretare una curva in funzione
di $C$, bisogna quindi verificare quale delle due convenzioni adotta il testo
da cui proviene.

`````

## L'approccio della strada più larga

Due affermazioni sono state finora date per buone, e restano da dimostrare. La
prima è la formula della larghezza del corridoio, che serve per cercare il
corridoio più largo; la seconda è che a sostenere la frontiera siano solo i
punti sul bordo, i vettori di supporto.

Le dimostreremo tutte e due, e lungo il percorso emergerà un terzo risultato
che nessuno aveva cercato: il problema si può riscrivere in una forma in cui
gli esempi compaiono soltanto a coppie, e di ogni coppia serve un solo numero.
Sembra un dettaglio di calcolo, ma è il fondamento del {doc}`kernel trick
<svm-kernel>`.

La derivazione è breve, e sta in una pagina di algebra. Patrick Winston la
chiamava *the widest street approach*, l'approccio della strada più larga,
nella sedicesima lezione del corso 6.034 del MIT {cite}`winston2010svm`. Di
Winston adottiamo anche il vocabolario, più concreto del nostro: il corridoio
diventa **una strada**, le due rette di margine diventano **i marciapiedi**, e
cerchiamo la strada più larga che si possa far passare fra gli esempi
positivi, i «più», e quelli negativi, i «meno».

Winston apriva quella lezione con un avvertimento che vale per ogni
derivazione elegante. Chi legge in un libro una derivazione come questa,
compiuta e ordinata, è portato a pensare che Vapnik l'abbia trovata tutta in
una volta, un sabato pomeriggio in cui il tempo era troppo brutto per uscire.
Non è così che vanno le cose, e come vadano davvero lo mostrerà la storia della
derivazione, dopo il suo ultimo passo.

### Primo passo: da che parte della strada sei

`````{tab} Elementare

Piantiamo una freccia perpendicolare alla strada e chiamiamola $\mathbf{w}$.
Della freccia conosciamo solo la direzione, di traverso alla strada; la sua
lunghezza non la conosciamo ancora, e proprio questa libertà tornerà utile al
secondo passo.

Arriva un punto nuovo, di cui non conosciamo la classe, e dobbiamo decidere da
che parte della strada si trova. Per farlo proiettiamo la sua ombra sulla
freccia. La freccia è appoggiata a terra, con la coda nell'origine, e la luce
arriva perpendicolare a lei: l'ombra del punto cade allora in una certa
posizione lungo la freccia, di cui si può misurare la distanza dalla coda. Il
risultato è un numero solo.

Nel calcolo, però, quella distanza viene moltiplicata per la lunghezza della
freccia: la freccia non entra soltanto con la sua direzione, ma con tutta la
sua lunghezza, e il numero cresce sia quando l'ombra cade più lontano, sia
quando la freccia è più lunga. [Se il numero supera una certa
soglia, il punto ha attraversato la strada ed è un più; se resta al di sotto,
è un meno]{.pt-matita}.

Osserviamo che cosa l'ombra ha appena scartato. La posizione del punto *lungo*
la strada non ci interessa, perché chi cammina lungo la strada non cambia mai
lato, e infatti l'ombra la ignora. Conta solo di quanto il punto attraversa la
strada.

Questa operazione (proiettare l'ombra di un punto su una freccia e leggerne
un numero solo) si chiama prodotto scalare, e su di essa si reggono
tutti i passi che seguono. Coincide con il «moltiplica a coppie e somma»
dell'equazione dell'iperpiano: si moltiplica ogni coordinata del punto per la
coordinata corrispondente della freccia, e si sommano i risultati. Le due
descrizioni sono molto diverse, ma il calcolo è lo stesso, e questa doppia
natura, geometrica e aritmetica, sarà decisiva alla fine della derivazione.

La freccia e la soglia, però, non hanno ancora valori precisi: restano libere
tutte e due, e alla stessa strada corrispondono infinite coppie, tutte
ugualmente valide. I due passi che seguono servono a sceglierne una.

`````

`````{tab} Superiore

Sia $\mathbf{w}$ un vettore perpendicolare all'asse della strada, di lunghezza
per ora indeterminata, e sia $\mathbf{u}$ un punto di classe ignota. La
proiezione di $\mathbf{u}$ sulla direzione di $\mathbf{w}$ vale
$\mathbf{w}^\top\mathbf{u} / \lVert\mathbf{w}\rVert$. Poiché
$\lVert\mathbf{w}\rVert$ è positivo, [confrontare questa proiezione con una
soglia equivale a confrontare il prodotto scalare $\mathbf{w}^\top\mathbf{u}$
con un'altra soglia $c$]{.pt-matita}:

$$
\mathbf{w}^\top\mathbf{u} \ge c
\quad\Longleftrightarrow\quad
\mathbf{w}^\top\mathbf{u} + b \ge 0 \;\Rightarrow\; \text{classe } +1,
$$

dove si è posto $b = -c$. È la **regola di decisione**, il risultato del primo
dei cinque passi della derivazione.

Così com'è, però, la regola non basta, perché $b$ è ignoto e di $\mathbf{w}$
conosciamo la direzione ma non la lunghezza. Un vettore perpendicolare alla
strada può avere una lunghezza qualunque, e a ogni lunghezza corrisponde una
diversa soglia $b$ che individua la stessa frontiera. Esistono quindi infinite
coppie $(\mathbf{w}, b)$ che descrivono la stessa retta. Servono altri
vincoli, e i due passi successivi ne aggiungono quanti bastano a selezionare
una sola coppia.

`````

### Secondo passo: due vincoli che diventano uno

`````{tab} Elementare

La regola del primo passo dice solo da che parte della strada sta un punto, e
questo non basta. Di una casa di cui conosciamo già la classe vogliamo sapere
non solo che sta dal lato giusto, ma anche che sta *fuori* dalla strada, e non
a ridosso della linea che divide i due lati. Alziamo quindi l'asticella: a una
casa dei più chiediamo che l'ombra superi la soglia di almeno una tacca, e a
una casa dei meno che resti sotto la soglia di almeno una tacca.

Quanto vale una tacca lo decidiamo noi, e possiamo stabilire che valga $1$. La
scelta è lecita perché la lunghezza della freccia $\mathbf{w}$, come si è
visto al primo passo, era rimasta libera: allungando o accorciando la freccia,
tutte le ombre cambiano scala insieme. Per questo [fissare la tacca a $1$ è
una scelta di righello, e non dice niente sui dati]{.pt-matita}. Da questo
momento, una volta scelta la strada, la freccia e la soglia restano
determinate insieme a lei: la libertà che restava è stata usata, e la
lunghezza della freccia non la scegliamo più noi.

Abbiamo così due regole, una per i più e una per i meno, ed è scomodo doverne
gestire due. Per unirle si dà a ogni casa un'etichetta numerica, che vale $+1$
se la casa è un più e $-1$ se è un meno, e si moltiplica la regola per
quell'etichetta. Per i più non cambia nulla; per i meno si moltiplicano
entrambi i lati per un numero negativo, il verso della disuguaglianza si
rovescia, e le due regole diventano la stessa identica regola. Nessuna
necessità matematica imponeva questa scelta: è una comodità, e la dichiariamo
come tale.

Osserviamo infine che le case appoggiate al marciapiede superano la soglia, o
ne restano sotto, esattamente di una tacca, mentre tutte le altre se ne
allontanano di più. Questo fatto diventerà decisivo al terzo passo.

`````

`````{tab} Superiore

Con le etichette $y_i \in \{-1,+1\}$ già introdotte, i due vincoli separati

$$
\mathbf{w}^\top\mathbf{x}_i + b \ge +1 \ \ (y_i = +1),
\qquad
\mathbf{w}^\top\mathbf{x}_i + b \le -1 \ \ (y_i = -1)
$$

si fondono, moltiplicando ciascuno per il proprio $y_i$, nell'unica scrittura

$$
y_i\,(\mathbf{w}^\top\mathbf{x}_i + b) - 1 \ge 0,
\qquad i = 1,\dots,m .
$$

A questo vincolo aggiungiamo la condizione che completa il secondo passo: per
gli esempi che stanno sul marciapiede la disuguaglianza vale come
uguaglianza,

$$
y_i\,(\mathbf{w}^\top\mathbf{x}_i + b) - 1 = 0
\qquad\text{per } \mathbf{x}_i \text{ sul margine.}
$$

[Il valore $1$ è la normalizzazione che elimina il grado di libertà residuo
sulla scala di $(\mathbf{w}, b)$]{.pt-matita}. Fissata la normalizzazione, a
ogni strada corrisponde una sola coppia $(\mathbf{w}, b)$ e la lunghezza di
$\mathbf{w}$ non è più libera; il terzo passo mostra che è proprio questa
lunghezza a misurare la larghezza della strada.

`````

### Terzo passo: quanto è larga la strada

Sappiamo scrivere i vincoli, ma non sappiamo ancora misurare la larghezza
della strada, la quantità che vogliamo rendere massima.

`````{tab} Elementare

Prendiamo una casa che tocca il marciapiede di sinistra e una che tocca quello
di destra, e congiungiamole con una freccia. La lunghezza di questa freccia non
è la larghezza della strada, perché la freccia va di sbieco: comprende sia
l'attraversamento sia un tratto di cammino lungo la strada, che a noi non
interessa.

Sappiamo però già come eliminare il tratto che non interessa: con l'ombra.
Proiettiamo l'ombra di quella freccia sulla direzione perpendicolare alla
strada, e resta solo la larghezza, come mostra la
{numref}`fig-svm-larghezza`.

La direzione perpendicolare alla strada è quella della freccia $\mathbf{w}$,
che in questo calcolo serve come direzione e non come lunghezza. Ne
costruiamo quindi una copia lunga $1$, dividendo tutte le sue coordinate per
la lunghezza dell'originale: una freccia di lunghezza $1$ indica soltanto una
direzione. L'originale però resta com'è, e la sua lunghezza ricompare nel
risultato.

Il calcolo occupa due righe di algebra, e il risultato è sorprendente: [la
larghezza della strada vale sempre $2$ diviso la lunghezza della freccia
$\mathbf{w}$]{.pt-matita} di partenza, quella che non abbiamo accorciato. E
vale per qualunque coppia di case appoggiate ai due marciapiedi: delle due case
da cui il calcolo è partito, alla fine non resta traccia.

La ragione è che le due case toccano il marciapiede, e quindi distano dalla
soglia esattamente una tacca ciascuna: nei passaggi, le loro coordinate si
cancellano. Anche il $2$ viene da lì, dall'asticella fissata a $+1$ da una
parte e a $-1$ dall'altra: fra i due valori c'è una distanza di $2$,
che ricompare nel risultato.

Il problema «trova la strada più larga» diventa allora: rendi $\mathbf{w}$ più
corta che puoi, senza infrangere le regole del secondo passo. Sono proprio
quelle regole a escludere la risposta banale, una freccia di lunghezza zero,
che non definirebbe nessuna frontiera.

Per comodità di calcolo, infine, invece della lunghezza si rende più piccolo
possibile il suo quadrato. La freccia più corta resta la stessa, perché fra
due lunghezze, che sono numeri positivi, la più piccola ha anche il quadrato
più piccolo; i passaggi successivi, però, diventano più semplici.

`````

`````{tab} Superiore

Siano $\mathbf{x}_+$ un esempio positivo sul proprio marciapiede e
$\mathbf{x}_-$ un esempio negativo sul suo. La larghezza della strada è la
proiezione della loro differenza sul versore normale $\mathbf{w}/\lVert
\mathbf{w}\rVert$:

$$
\text{larghezza}
= (\mathbf{x}_+ - \mathbf{x}_-)^\top \frac{\mathbf{w}}{\lVert \mathbf{w}\rVert}.
$$

L'espressione sembra dipendere dai due punti scelti, ma non ne dipende, perché
entrambi stanno sul margine, dove vale l'uguaglianza del secondo passo. Per
$\mathbf{x}_+$ (con $y=+1$) si ha $\mathbf{w}^\top\mathbf{x}_+ = 1 - b$; per
$\mathbf{x}_-$ (con $y=-1$) il vincolo $-(\mathbf{w}^\top\mathbf{x}_- + b) = 1$
dà $\mathbf{w}^\top\mathbf{x}_- = -1 - b$. Sostituendo, il termine $b$ si
elide:

$$
(\mathbf{x}_+ - \mathbf{x}_-)^\top\mathbf{w} = (1-b) - (-1-b) = 2,
\qquad\text{quindi}\qquad
\text{larghezza} = \frac{2}{\lVert \mathbf{w}\rVert}.
$$

È la formula che avevamo enunciato senza dimostrazione. [Massimizzare
$2/\lVert\mathbf{w}\rVert$ equivale a massimizzare $1/\lVert\mathbf{w}\rVert$,
e quindi a minimizzare $\lVert\mathbf{w}\rVert$]{.pt-matita}, e infine, per
pura comodità, a risolvere

$$
\min_{\mathbf{w},\,b}\ \tfrac{1}{2}\lVert \mathbf{w}\rVert^2
\qquad\text{con}\qquad
y_i(\mathbf{w}^\top\mathbf{x}_i + b) - 1 \ge 0 \ \ \forall i .
$$

Il quadrato elimina la radice quadrata contenuta nella norma e rende la
funzione differenziabile ovunque, origine compresa; il fattore $1/2$ serve solo
a semplificare il $2$ che comparirà derivando. Nessuna delle due operazioni
sposta il punto di minimo, perché l'elevamento al quadrato è monotono sui
numeri non negativi.

`````

```{figure} ../figures/svm-larghezza-strada.svg
:name: fig-svm-larghezza
:alt: Una strada inclinata delimitata da due marciapiedi tratteggiati e dalla mediana continua. Un cerchio teal sul marciapiede superiore, x meno, e un quadrato terracotta su quello inferiore, x più, sono uniti da una freccia obliqua etichettata x più meno x meno. Da x meno scende un segmento a doppia freccia perpendicolare ai marciapiedi, etichettato due su norma di w, che arriva al marciapiede inferiore ed è la larghezza della strada. Dal piede di quel segmento un tratto grigio spesso corre lungo il marciapiede fino a x più, ed è la componente che la proiezione scarta.
:width: 90%

La larghezza della strada, ricavata in due righe. La freccia che unisce i due
esempi appoggiati ai marciapiedi va di sghembo, e si scompone in due pezzi:
la parte che attraversa la strada, di larghezza
$2/\lVert\mathbf{w}\rVert$ ($2$ diviso la lunghezza di $\mathbf{w}$), e
la parte che corre lungo la strada, in grigio, che l'ombra scarta.
```

```{admonition} Il primo caffè
:class: tip
È il momento della lezione in cui Winston si ferma e chiede alla classe se non
sia il caso di fare una pausa e andare a prendere un caffè. Purtroppo lì non si
può, dice, ma se si potesse lo faremmo. Poi aggiunge: «sono sicuro che quando
Vapnik è arrivato a questo punto, è uscito a prendere un caffè».

Sembra una battuta detta per dare respiro all'aula, e in parte lo è. È però
anche l'unico modo onesto di segnalare un fatto che le derivazioni scritte
nascondono sistematicamente: qui finisce una parte del ragionamento e ne
comincia un'altra, e fra le due c'è un salto che nessuna riga di algebra
spiega. Abbiamo una funzione da minimizzare e dei vincoli da rispettare, e il
passo successivo non discende da quelli precedenti: l'idea che serve bisogna
averla già vista altrove, oppure inventarla.

Segniamo: caffè numero uno.
```

### Quarto passo: Lagrange, e la prima sorpresa

`````{tab} Elementare

Da tre secoli la matematica trova il punto più basso di una valle cercando il
punto in cui il terreno smette di scendere, perché il fondo di una conca è
piatto. Qui la quota del terreno è la grandezza da rendere minima, il quadrato
della lunghezza della freccia. La nostra valle, però, è attraversata da una
staccionata, formata dalle regole del secondo passo, con un paletto per ogni
casa, e il fondo vero della valle sta dall'altra parte. Il punto più basso che
possiamo raggiungere è quindi appoggiato ai paletti, e lì il terreno non è
piatto: scende ancora, oltre la staccionata.

Il metodo per togliere la staccionata ha più di due secoli e porta il nome di
Joseph-Louis Lagrange, nato a Torino nel 1736 come Giuseppe Lodovico
Lagrangia. Al posto di ogni paletto si mette un casellante con il suo
cartellino, $\alpha_i$: si legge «alfa i-esimo», e la $i$ indica soltanto di
quale casa si parla. Sul cartellino è scritto un prezzo, mai uno sconto. Chi
cammina paga la quota del terreno più i pedaggi dei caselli che ha
oltrepassato, e questo totale si chiama **lagrangiana**: nella lagrangiana non
c'è più nemmeno un paletto.

La staccionata sparisce, ma il divieto resta, e a farlo rispettare è il
casellante: fissa il prezzo a sfavore di chi cammina, e lo vuole il più alto
possibile. Per chi è rimasto dalla parte permessa un pedaggio diventerebbe uno
sconto, e quindi il casellante lo lascia a zero; per chi è passato dalla parte
proibita lo alza senza limite, fino ad annullare qualunque guadagno di quota.

Con un avversario del genere, uscire dalla parte permessa non conviene mai. Per
questo il fondo si può cercare camminando liberamente, con la certezza di
trovarlo in un punto che la staccionata avrebbe comunque permesso.

Nessuno oltrepassa i caselli delle case lontane dalla strada, e un casellante
che non vede passare nessuno non ha niente da riscuotere: il suo cartellino
segna zero. Hanno un prezzo diverso da zero solo i caselli delle case
appoggiate al marciapiede, e sono queste case, i vettori di supporto, a
sostenere la frontiera.

Camminiamo ora finché il terreno diventa piatto, e lì arriva la prima
sorpresa. La freccia $\mathbf{w}$, e con lei la frontiera, si ottiene dalle
case: ogni casa tira con la forza scritta sul proprio cartellino, i più da una
parte e i meno dall'altra, e la freccia è la somma di tutte queste trazioni.
Sommare due case vuol dire sommare i loro elenchi di numeri coordinata per
coordinata, come si fa con due frecce.

Un calcolo del genere poteva dare qualunque risultato, e di solito dà qualcosa
di intrattabile. Qui invece dà una somma di case: [la frontiera è fatta dei
dati]{.pt-matita}, e poiché i cartellini delle case lontane segnano zero,
nella somma entrano soltanto le case sul bordo.

Dallo stesso terreno piatto discende una seconda condizione, molto più modesta:
i due quartieri pagano lo stesso totale. Ad esempio, se su cinque case tre
hanno il cartellino a zero e le due rimaste sono una per quartiere, quando
quella del quartiere dei più paga $4$ anche quella del quartiere dei meno paga
$4$, e la differenza è zero. Sembra un dettaglio di contabilità, ma quando la
freccia verrà rimessa nella lagrangiana, al quinto passo, questa condizione
cancellerà un termine intero.

`````

`````{tab} Superiore

Costruiamo la lagrangiana, associando a ogni vincolo un **moltiplicatore**
$\alpha_i \ge 0$:

$$
\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha})
= \tfrac{1}{2}\lVert \mathbf{w}\rVert^2
- \sum_{i=1}^{m} \alpha_i\Big[\,y_i(\mathbf{w}^\top\mathbf{x}_i + b) - 1\,\Big],
$$

dove il primo termine è la quantità da minimizzare, la parentesi quadra è il
vincolo del secondo passo, che vale zero sui punti di margine, e $\alpha_i$ è
il moltiplicatore associato al vincolo $i$-esimo. In questa derivazione
$\mathcal{L}$ indica la lagrangiana, e non la funzione di costo che la stessa
lettera indica ovunque altrove: è la notazione consolidata per questo calcolo,
e vale fino alla sua conclusione.

Il segno meno, insieme alla condizione $\alpha_i \ge 0$, non è arbitrario. Se
un vincolo è violato, la parentesi diventa negativa e il termine
$-\alpha_i[\,\cdot\,]$ diventa positivo; aumentando $\alpha_i$ lo si può far
crescere quanto si vuole, e la violazione viene così penalizzata. Se invece il
vincolo è rispettato con margine, la parentesi è positiva, e il valore di
$\alpha_i$ che rende massimo il termine è zero.
In questa osservazione è già contenuta la sparsità della soluzione.

Annulliamo ora le derivate. Rispetto a $\mathbf{w}$, che è un vettore, si
deriva componente per componente, e il risultato ha la stessa forma del caso
scalare; la convenzione è quella del layout al denominatore, dichiarata nella
{doc}`sezione su analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>`:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{w}}
= \mathbf{w} - \sum_{i=1}^{m}\alpha_i y_i \mathbf{x}_i = \mathbf{0}
\qquad\Longrightarrow\qquad
\mathbf{w} = \sum_{i=1}^{m}\alpha_i y_i \mathbf{x}_i .
$$

Rispetto a $b$, l'unico termine che lo contiene è quello dentro la sommatoria:

$$
\frac{\partial \mathcal{L}}{\partial b}
= -\sum_{i=1}^{m}\alpha_i y_i = 0
\qquad\Longrightarrow\qquad
\sum_{i=1}^{m}\alpha_i y_i = 0 .
$$

La prima delle due condizioni contiene la sorpresa: [il vettore dei pesi
$\mathbf{w}$ è una combinazione lineare degli esempi di addestramento, con
coefficienti $\alpha_i y_i$]{.pt-matita}. Nel problema di partenza nulla lo
lasciava prevedere; la soluzione, invece, appartiene allo spazio generato dagli
esempi, e la frontiera si scrive con i soli dati.

La seconda equazione, $\sum_i \alpha_i y_i = 0$, per ora sembra soltanto una
condizione di bilanciamento fra le due classi, ma al quinto passo cancellerà un
termine intero.

`````

Qui, alla lavagna, Winston si concede il secondo caffè, e aggiunge
la frase che dà senso anche al primo: «a proposito, queste pause caffè durano
mesi». Si resta a guardare il risultato, si lavora ad altro, ci si preoccupa
degli esami, e ogni tanto ci si ripensa; prima o poi si torna dal caffè e si fa
il passo successivo. È il caffè numero due, e la fine della storia racconterà
quanto siano durate davvero quelle due pause.

### Quinto passo: il duale, e la seconda sorpresa

Il quinto passo sostituisce $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$
nella lagrangiana, e ne ricava il **problema duale** (*dual problem*): un
problema che ha per incognite i soli moltiplicatori $\alpha_i$ e la stessa
soluzione del problema di partenza, detto *primale*.

`````{tab} Elementare

La freccia appena trovata si rimette dentro la somma «quota più pedaggi» del
quarto passo. È solo algebra, fatta di sostituzioni e raccoglimenti, senza
idee nuove; quello che conta è il risultato, la seconda sorpresa del percorso.

Dopo la sostituzione, dei dati non restano né le coordinate né le distanze
dalla frontiera. Scompare anche la soglia, eliminata dal pareggio dei prezzi
trovato al quarto passo. Resta una sola quantità: [per ogni coppia di case,
l'ombra dell'una sulla freccia dell'altra]{.pt-matita}. Sia il problema da
risolvere sia la regola per classificare un punto nuovo si scrivono usando
solo queste ombre, calcolate a due a due. Il problema riscritto in questa
forma si chiama duale del nostro: ha la stessa risposta ma altre incognite, i
cartellini al posto della freccia.

In altri termini, della mappa del quartiere si può buttare via tutto e tenere
solo una tabella che, per ogni coppia di case, dice quanto le due case si
«vedono». Con questa tabella, senza la mappa, si costruisce la frontiera. Per
ora sembra soltanto un fatto elegante, ma è la porta d'ingresso del kernel
trick: se i dati entrano nel calcolo soltanto attraverso quelle ombre, nessuno
ci vieta di cambiare il modo in cui le calcoliamo.

Anche in questa forma il problema ha una sola risposta migliore di tutte, e
chi la cerca non rischia di fermarsi in un falso fondo. Se le case non si
possono separare in modo netto, cambia una riga sola: l'iperparametro $C$ del
margine morbido diventa un tetto ai cartellini, e nessuna casa può tirare più
forte di così.

`````

`````{tab} Superiore

Sostituiamo $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$ nei tre termini
della lagrangiana. Il termine quadratico diventa

$$
\tfrac{1}{2}\lVert\mathbf{w}\rVert^2
= \tfrac{1}{2}\Big(\sum_i \alpha_i y_i \mathbf{x}_i\Big)^{\!\top}
        \Big(\sum_j \alpha_j y_j \mathbf{x}_j\Big)
= \tfrac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j\,
  \mathbf{x}_i^\top\mathbf{x}_j ,
$$

il termine $\sum_i \alpha_i y_i \mathbf{w}^\top\mathbf{x}_i$ è la stessa doppia
somma senza il fattore $1/2$, e il termine
$\sum_i \alpha_i y_i b = b\sum_i \alpha_i y_i$ si annulla per la seconda
condizione del quarto passo. Rimane il $+\sum_i\alpha_i$, che proviene dal
$-1$ dentro la parentesi quadra. I primi due termini compaiono con segno
opposto, uno con il fattore $1/2$ e l'altro intero, e la loro somma è metà
della doppia somma, cambiata di segno:

$$
\max_{\boldsymbol{\alpha}}\ g(\boldsymbol{\alpha})
= \sum_{i=1}^{m}\alpha_i
- \tfrac{1}{2}\sum_{i,j}\alpha_i\alpha_j\, y_i y_j\,
  \mathbf{x}_i^\top\mathbf{x}_j
\qquad\text{con}\qquad
\alpha_i \ge 0,\ \ \sum_{i=1}^{m}\alpha_i y_i = 0 .
$$

È il problema duale: non contiene più né $\mathbf{w}$ né $b$ ma soltanto gli
$m$ moltiplicatori, ed è ancora un problema di programmazione quadratica.
Riscriviamo anche la regola di decisione del primo passo, sostituendovi
l'espressione di $\mathbf{w}$:

$$
\sum_{i=1}^{m}\alpha_i y_i\, \mathbf{x}_i^\top\mathbf{u} + b \ \ge\ 0
\;\Longrightarrow\; \text{classe } +1 .
$$

Osserviamo che [in entrambe le formule gli esempi compaiono soltanto dentro un
prodotto scalare]{.pt-matita}: $\mathbf{x}_i^\top\mathbf{x}_j$ nel problema da
ottimizzare e $\mathbf{x}_i^\top\mathbf{u}$ nella regola di decisione. Non
servono quindi le coordinate degli esempi, né la dimensione dello spazio, e
neppure sapere che cosa siano gli $\mathbf{x}_i$: basta una tabella di
prodotti scalari. Da questa osservazione, e da nient'altro, nasce il kernel
trick.

Resta da spiegare perché il duale si *massimizzi*. Fissati gli
$\alpha_i \ge 0$, il minimo della lagrangiana rispetto a $(\mathbf{w}, b)$ è la
funzione duale $g(\boldsymbol{\alpha})$, e per ogni $\mathbf{w}$ ammissibile
vale $g(\boldsymbol{\alpha}) \le \tfrac12\lVert\mathbf{w}\rVert^2$, perché il
termine sottratto non è mai negativo. Ogni $\boldsymbol{\alpha}$ fornisce
quindi un limite inferiore al valore del primale (**dualità debole**), e il
limite più stretto si ottiene massimizzando. In questo caso il limite viene
raggiunto (**dualità forte**), perché l'obiettivo è convesso e i vincoli sono
affini e soddisfacibili: è la condizione di Slater nella forma per vincoli
lineari.

Trovati gli $\alpha_i$, il termine $b$ si ricava da un qualunque vettore di
supporto con $\alpha_i > 0$ (con $0 < \alpha_i < C$ nel margine morbido), che
sta sul marciapiede: $b = y_i - \mathbf{w}^\top\mathbf{x}_i$. In pratica lo si
calcola su tutti questi vettori e se ne fa la media. Nell'esempio dei
quattro punti, da $\mathbf{x}_2$ si ottiene $b = 1 - 2 = -1$.

La funzione obiettivo del duale è concava e il dominio è convesso, quindi ogni
massimo locale è anche globale: a differenza di quanto accade nell'addestramento
di una rete neurale, non esistono ottimi locali in cui l'ottimizzazione possa
arrestarsi. Passando al margine morbido, infine, cambia una riga sola: il
vincolo $\alpha_i \ge 0$ diventa $0 \le \alpha_i \le C$, e il parametro $C$
pone un limite superiore al moltiplicatore di ciascun punto, cioè all'influenza
che un singolo punto può avere sulla soluzione. Tutto il resto, kernel
compreso, resta identico.

`````

### Perché contano solo i vettori di supporto

Che a determinare la soluzione siano soltanto gli esempi sul margine o dentro
la fascia si dimostra in due righe, come conseguenza della derivazione appena
svolta, e non come un'osservazione ricavata da esperimenti. Il numero di
questi esempi dipende dai dati: sono pochi se le classi sono ben separate, e
una frazione stabile del campione se le classi si sovrappongono.

`````{tab} Elementare

Torniamo al fatto più sorprendente di tutto il percorso: le case lontane dal
confine non contano nulla, e potresti cancellarle senza spostare il confine di
un millimetro. Ora possiamo capire perché.

Il confine si può pensare come un muro elastico teso fra i due quartieri, e
ogni casa come una mano che lo spinge per allontanarlo da sé. Le case addossate
al corridoio spingono, e se ne togli una il muro si sposta. Le case arretrate,
invece, non toccano il muro, e la loro spinta è zero.

Queste spinte sono i prezzi $\alpha_i$ del quarto passo: una casa che non
tocca il proprio paletto non fa pagare nessun pedaggio, e il suo prezzo è zero.
Al quarto passo abbiamo anche scoperto che $\mathbf{w}$ è la somma delle case
*pesata con quei prezzi*, e zero moltiplicato per qualunque cosa dà zero.
Nella soluzione, quindi, il contributo delle case arretrate scompare.

Spingono anche le case che il margine morbido ha lasciato dentro il corridoio o
dalla parte sbagliata, perché anche loro toccano il muro. Nessuna di esse,
però, può spingere più forte di quanto le consenta l'iperparametro $C$.

Sulle quattro case in diagonale, ad esempio, le spinte si possono calcolare.
Le due case sul bordo spingono un quarto ciascuna, le due arretrate zero. La
casa in $(0,0)$ sta nell'origine e non contribuisce alla somma, e un quarto
della casa in $(2,2)$ dà $(0{,}5;\ 0{,}5)$, che è proprio la freccia del confine
trovato prima a occhio.

Per questo motivo [la SVM, alla fine, conserva solo i punti che spingono,
e può dimenticare tutti gli altri]{.pt-matita}, anche se fossero un milione.

`````

`````{tab} Superiore

Le **condizioni di Karush–Kuhn–Tucker** (KKT), che estendono il metodo di
Lagrange ai vincoli di disuguaglianza, impongono la **complementarità**
(*complementary slackness*): per ogni $i$, il prodotto fra il moltiplicatore e
il relativo vincolo è nullo,

$$
\alpha_i\Big[\,y_i(\mathbf{w}^\top\mathbf{x}_i + b) - 1 + \xi_i\,\Big] = 0 ,
$$

qui già scritta nella forma a margine morbido, con la variabile di slack
$\xi_i$ (per il margine rigido basta porre $\xi_i = 0$). [Se un punto è
strettamente fuori dal margine, la parentesi quadra è diversa da zero, e
allora deve essere $\alpha_i = 0$]{.pt-matita}: quel punto scompare quindi
dalla somma $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$ che ricostruisce la
soluzione. Restano solo i punti *sul* margine o dentro la fascia, che sono i
vettori di supporto.

Più precisamente, le condizioni KKT complete del margine morbido dividono gli
esempi in tre casi, con $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$:

$$
\alpha_i = 0 \;\Rightarrow\; y_i f(\mathbf{x}_i) \ge 1, \qquad
0 < \alpha_i < C \;\Rightarrow\; y_i f(\mathbf{x}_i) = 1, \qquad
\alpha_i = C \;\Rightarrow\; y_i f(\mathbf{x}_i) \le 1 ,
$$

nel primo caso il punto è fuori dal corridoio e non ha peso; nel secondo sta
sul marciapiede; nel terzo sta dentro il corridoio o dalla parte sbagliata, con
il peso massimo e $\xi_i = 1 - y_i f(\mathbf{x}_i)$. Dai punti del secondo caso
si ricava $b$.

Il numero dei vettori di supporto ha anche un significato statistico. Se si
toglie un esempio con $\alpha_i = 0$, la soluzione non cambia, e l'esempio
tolto resta classificato correttamente. Nella validazione leave-one-out,
quindi, gli errori possono cadere solo sui vettori di supporto, e l'errore
leave-one-out è al più la loro frazione, $\#\mathrm{SV}/m$
{cite}`vapnik1995nature`. Pochi vettori di supporto danno una garanzia
stretta; quando le classi si sovrappongono e i vettori di supporto diventano
molti, la garanzia si allenta.

Sui quattro punti dell'esempio numerico i calcoli si concludono in una riga.
La condizione $\sum_i \alpha_i y_i = 0$ e la ricostruzione di $\mathbf{w}$
danno $\alpha_1 = \alpha_2 = 0{,}25$ e $\alpha_3 = \alpha_4 = 0$, da cui

$$
\mathbf{w} = 0{,}25\,(2,2) = (0{,}5;\ 0{,}5),
$$

che è la soluzione trovata per via geometrica. Come controprova vale l'identità
$\sum_i \alpha_i = \lVert\mathbf{w}\rVert^2$, che discende dall'uguaglianza fra
primale e duale all'ottimo: in questo caso $0{,}25 + 0{,}25 = 0{,}5$ e
$\lVert\mathbf{w}\rVert^2 = 0{,}25 + 0{,}25 = 0{,}5$. La larghezza
$2/\lVert\mathbf{w}\rVert = 2/\sqrt{0{,}5} \approx 2{,}83$ coincide con quella
calcolata in precedenza sugli stessi quattro punti.

`````

### Quanto dura davvero una pausa caffè

Nella storia vera, il passo successivo arrivò trent'anni dopo. Vapnik aveva
esposto l'idea della strada più larga nella sua tesi, a Mosca, all'inizio
degli anni Sessanta, e per molto tempo l'idea rimase inutilizzata. Secondo
Winston non era un'idea debole: mancavano le macchine su cui provarla. Negli
anni che seguirono Vapnik costruì, sempre con Chervonenkis, la teoria che
stabilisce *quando* un modello che ha imparato bene sugli esempi visti
continuerà a funzionare su quelli nuovi {cite}`vapnik1971uniform`. È quella che
oggi si chiama teoria dell'apprendimento statistico, e la sua misura di
complessità, la {doc}`dimensione VC </TeoriaApprendimento/dimensione-vc>`,
porta le iniziali dei due autori.

L'articolo del 1971 uscì anche in inglese, e alla fine degli anni Settanta le
classi di Vapnik e Chervonenkis entrarono nella teoria dei processi empirici
{cite}`dudley1978central`. Nell'apprendimento automatico occidentale la
dimensione VC arrivò alla fine degli anni Ottanta, con Blumer, Ehrenfeucht,
Haussler e Warmuth {cite}`blumer1989learnability`. Il ritratto generalizzato,
la SVM, restò invece quasi sconosciuto in Occidente fino agli anni
Novanta.

Nel 1990 Vapnik emigrò negli Stati Uniti e poco dopo approdò ai laboratori Bell
di Holmdel, nel New Jersey, dove si lavorava al riconoscimento delle cifre
scritte a mano. Lì, nel 1992, il kernel entrò nelle SVM
{cite}`boser1992training`: si prende la tabella dei prodotti scalari a due a
due appena trovata e si cambia il modo di riempirla. Winston fa notare, per
inciso, il vantaggio di studiare idee di persone ancora vive: a Fourier non si
può telefonare per chiedergli come gli sia venuta un'idea, a Vapnik sì.

Nel racconto di Winston, gli articoli inviati quell'anno alla conferenza NIPS
furono tutti respinti. Vapnik aveva un'opinione bassissima delle reti neurali,
e scommise una cena con un collega che le SVM avrebbero battuto le reti sulla
scrittura a mano. Fu il collega a fare l'esperimento: usò un kernel che curva
appena la frontiera (un polinomio di grado due, la più modesta fra le
frontiere non rettilinee), e il metodo funzionò al primo tentativo. A
Napoleone si attribuisce l'osservazione che un soldato combatte a lungo e con
ferocia per un pezzetto di nastro colorato; qui, commenta Winston, il
pezzetto di nastro era una cena.

Secondo Winston, Vapnik aveva già il kernel nella tesi; l'idea era comparsa
nel 1964, nello stesso istituto di Mosca, in un lavoro di Aizerman, Braverman e
Rozonoer {cite}`aizerman1964theoretical`. Vapnik non l'aveva mai ritenuta
importante, e furono i risultati sulle cifre a fargli cambiare opinione: fra
il momento in cui aveva capito i kernel e quello in cui ne capì l'importanza
passarono trent'anni.

Qui la battuta del caffè smette di essere una battuta. La derivazione appena
percorsa sta in una pagina e si legge in un quarto d'ora, mentre le due pause
che la interrompono, per chi la svolgeva per la prima volta, sono durate una
carriera. Le grandi idee, conclude Winston, sono seguite da lunghi periodi in
cui non succede niente, e poi da un momento in cui l'idea di partenza, con
appena mezzo giro di vite, si rivela potentissima; e da quel momento non si
torna più indietro.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- La SVM sceglie, fra le infinite linee che separano due classi, la più
  prudente: quella che lascia il corridoio più largo possibile fra i due
  quartieri. A sostenere il confine sono solo i punti che toccano i bordi
  del corridoio, i vettori di supporto: gli altri si possono cancellare dal
  foglio, e il confine non si sposta di un millimetro.
- Il margine morbido tiene conto di qualche sconfinamento, e un iperparametro
  stabilisce quanto pesano le multe. Con multe severe il corridoio si stringe
  pur di lasciare quasi tutti dalla parte giusta (e si rischia di inseguire il
  rumore); con multe indulgenti il corridoio si allarga ed è più robusto. I
  punti già fuori dal corridoio, dalla parte giusta, non pesano affatto: a
  sostenere il confine restano solo le case sul bordo o dentro il corridoio.
- La strada più larga si ricava in cinque passi, e due volte lungo il
  percorso emerge qualcosa che nessuno aveva cercato: la frontiera è fatta dei
  dati stessi, sommati con un peso, e i dati entrano nel calcolo solo a
  coppie, ciascuno attraverso l'ombra che proietta sull'altro. Questa seconda
  scoperta apre la porta al kernel trick.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La SVM sceglie, fra le infinite frontiere che separano due classi, quella a
  margine massimo $M = 1/\lVert \mathbf{w}\rVert$, che lascia il corridoio più
  largo, di larghezza $2/\lVert \mathbf{w}\rVert$. L'idea è di Vapnik, con
  Lerner nel 1963 e con Chervonenkis nel 1964; trent'anni dopo arrivano dai
  laboratori Bell i kernel applicati al margine massimo e il margine morbido.
- La derivazione («l'approccio della strada più larga») va dalla regola di
  decisione $\mathbf{w}^\top\mathbf{u}+b\ge 0$ ai vincoli
  $y_i(\mathbf{w}^\top\mathbf{x}_i+b)-1\ge 0$, da lì a
  $\text{larghezza}=2/\lVert\mathbf{w}\rVert$ per proiezione di
  $\mathbf{x}_+-\mathbf{x}_-$ sulla normale, e infine, via Lagrange, a
  $\mathbf{w}=\sum_i\alpha_iy_i\mathbf{x}_i$ e $\sum_i\alpha_iy_i=0$.
  Sostituendo si ottiene il duale
  $\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,\mathbf{x}_i^\top\mathbf{x}_j$,
  concavo, in cui gli esempi compaiono solo dentro prodotti scalari: da qui, e
  da nient'altro, il kernel trick.
- La soluzione dipende solo dai vettori di supporto, e questo è un corollario
  della derivazione, non un'osservazione empirica: la complementarità KKT
  $\alpha_i[y_i(\mathbf{w}^\top\mathbf{x}_i+b)-1+\xi_i]=0$ annulla $\alpha_i$
  per ogni punto fuori dal margine, e $\mathbf{w}=\sum_i\alpha_iy_i\mathbf{x}_i$
  non lo contiene. Quanti siano dipende dai dati, e la loro frazione maggiora
  l'errore leave-one-out.
- Il margine morbido ammette violazioni $\xi_i$, penalizzate dall'iperparametro
  $C$, inversamente proporzionale alla forza di regolarizzazione: $C$ grande dà
  un margine stretto (overfitting), $C$ piccolo un margine largo. La perdita è
  la hinge loss, analoga alla log-loss ma piatta oltre il margine.
```

`````

Quel mezzo giro di vite ha un nome, il {doc}`kernel trick <svm-kernel>`, che
prende la frontiera rettilinea costruita fin qui e la rende curva cambiando una
riga sola del calcolo, il modo di riempire la tabella dei prodotti scalari. Il
duale, ricavato passo per passo con la strada più larga, nel kernel trick
diventa indispensabile.
