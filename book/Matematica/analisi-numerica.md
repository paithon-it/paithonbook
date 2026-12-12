---
titolo_ricerca: "Analisi numerica: errori di arrotondamento e virgola mobile"
descrizione: "Perché i computer sbagliano i conti: virgola mobile, overflow,
  underflow, cancellazione e il trucco log-sum-exp per i numeri molto grandi o
  piccoli."
---
# Analisi numerica: quando i numeri hanno precisione finita

Apri un terminale Python e somma due numeri decimali semplici:

```{code-block} python
:class: pt-non-eseguibile

>>> 0.1 + 0.2
0.30000000000000004
```

Il risultato non dipende da un difetto di Python: si ottiene lo stesso in
qualunque linguaggio che rappresenti i numeri in virgola mobile binaria secondo
lo standard IEEE 754. Un computer, infatti, non conserva i numeri reali, ma
loro approssimazioni con un numero finito di cifre. Di solito la differenza fra
un numero e la sua approssimazione è invisibile, ma non sempre.

Il 4 giugno 1996, a bordo del razzo europeo Ariane 5, un valore in virgola
mobile a 64 bit fu convertito in un intero a 16 bit, ma superava il massimo che
un intero di quel formato può contenere (il valore "straripò"). Il sistema che
calcolava l'assetto del lanciatore si arrestò $37$ secondi dopo l'avvio della
sequenza di accensione del motore principale. Due secondi più tardi il
lanciatore, ormai fuori assetto, si disintegrò e fu fatto esplodere dal sistema
di autodistruzione {cite}`lions1996ariane`. Il danno fu di centinaia di milioni
di dollari.

L’analisi numerica studia questi limiti e le tecniche per aggirarli. Nel
machine learning li incontra chiunque abbia visto un addestramento fermarsi su
`NaN`, la sigla (dall'inglese *not a number*, «non è un numero») con cui un
computer segnala il risultato di un'operazione priva di senso, come zero diviso
zero.

## La virgola mobile: un budget fisso di cifre

Un computer conserva ogni numero come una sequenza di cifre binarie, i *bit*,
ciascuna delle quali vale $0$ oppure $1$. È la stessa parola della {doc}`teoria
dell'informazione <teoria-informazione>`, e i due significati coincidono quando
le due cifre sono ugualmente probabili; in generale, una cifra binaria in
memoria porta al più un bit di informazione.

La lunghezza della sequenza è fissata dal formato: trentadue bit nel `float32`,
il più usato nel deep learning, e sedici nei formati ridotti. Python e NumPy
usano invece il `float64`, a sessantaquattro bit. I bit sono divisi in tre
campi, che corrispondono alle parti di un numero scritto in notazione
scientifica come $3{,}0\cdot10^8$, con la base due al posto della dieci:

- un bit per il segno, che dice se il numero è positivo o negativo;
- un campo per l'esponente, cioè la potenza di due per cui si moltiplicano le
  cifre significative, che stabilisce la **portata** del formato (quanto grande
  e quanto piccolo può essere un numero);
- il campo più lungo per la mantissa, che contiene le cifre significative
  ($3{,}0$ nell'esempio) e stabilisce la **precisione** (con quanta finezza il
  numero è descritto).

La ripartizione dei bit fra i campi è un compromesso, perché ogni bit assegnato
all'esponente è un bit sottratto alla mantissa.

```{figure} ../figures/float16-precisione-stabilita-numerica.svg
:name: fig-formati-virgola-mobile
:alt: "Tre barre che mostrano come si spartiscono i bit in tre formati. Il float32 ha un bit di segno, 8 bit di esponente (la portata) e 23 bit di mantissa (la precisione). Il float16 ha 5 bit di esponente e 10 di mantissa, con portata ridotta a un massimo di circa 65.504. Il bfloat16 ha 8 bit di esponente, la stessa portata del float32, e solo 7 bit di mantissa, cioè una grana più grossa."
:width: 96%

Due modi di ripartire gli stessi sedici bit. Rispetto al `float32` entrambi i
formati perdono qualcosa, perché hanno metà dei bit, e la scelta riguarda *che
cosa* perdere. Il `float16` rinuncia a una parte della portata e conserva più
cifre significative; il `bfloat16`, al contrario, conserva la portata del
`float32` e rinuncia a una parte della precisione, e per addestrare una rete è
quasi sempre il compromesso giusto. (La `b` sta per *brain*, perché il formato
è nato nel gruppo Google Brain, e non indica una caratteristica tecnica.)
```

La {numref}`fig-formati-virgola-mobile` mostra che portata e precisione
dipendono da campi diversi, e sono quindi due risorse separate. [Gli errori del
calcolo in virgola mobile nascono quando si esaurisce l'una (il risultato esce
dall'intervallo dei numeri rappresentabili) o l'altra (restano troppo poche
cifre affidabili)]{.pt-matita}.

Il `bfloat16` della terza barra ha lo stesso esponente del `float32`, e quindi
la stessa portata, ma sette bit di mantissa invece di ventitré. Se si conta
anche la cifra iniziale implicita, un uno che il formato non memorizza, sono
otto bit contro ventiquattro, cioè un terzo delle cifre significative. Per
l'addestramento conviene conservare la portata, perché i gradienti coprono
molti ordini di grandezza.

`````{tab} Elementare

Il display di una calcolatrice tascabile mostra soltanto una decina di cifre.
Se le chiedi $1/3$, risponde $0{,}3333333$ e si ferma, perché per le cifre
successive non c'è posto e vengono scartate. Un computer fa lo stesso, in
binario: per ogni valore conserva sempre la stessa quantità di cifre.

Queste cifre si usano come nella notazione scientifica: alcune cifre
significative, moltiplicate per una potenza. In questo modo lo stesso formato
può scrivere sia $0{,}0000001$ sia $10^{30}$. I numeri che si possono scrivere,
però, sono come i gradini di una scala: fra due gradini vicini resta sempre un
piccolo salto, e il formato non sa scrivere i valori che cadono nel mezzo.

Un numero come $0{,}1$, semplice da scrivere in decimale, in binario ha infinite
cifre, come $1/3$ in decimale. Il computer ne conserva soltanto le prime, quindi
i valori che memorizza per $0{,}1$ e $0{,}2$ sono già un poco diversi da quelli
veri. La loro somma cade fra due gradini e viene arrotondata a uno dei due: il
risultato è lo `0.30000000000000004` che Python ha stampato.

`````

`````{tab} Superiore

Lo standard **IEEE 754** rappresenta un numero come

$$
x = \pm\, (1 + f)\cdot 2^{e},
$$

dove $1+f$ è la **mantissa**, detta anche *significando*, che contiene le cifre
significative, ed $e$ è l’**esponente**, che fissa la scala. Del numero si
memorizza soltanto la parte frazionaria $f$, con $0 \le f < 1$, perché l’$1$
iniziale è implicito e non occorre scriverlo. Per questo il formato `float32`
assegna 1 bit al segno, 8 all'esponente e 23 a $f$. La granularità del formato
dipende da questi 23 bit, e non dai 24 del significando, che comprendono anche
l'uno implicito. In particolare, per $x=1$ l'esponente è nullo, quindi il
numero rappresentabile successivo è $1+2^{-23}$. Il `float64`, il formato
in doppia precisione, assegna 52 bit a $f$.

La granularità relativa del formato si misura con l’**epsilon macchina**
(*machine epsilon*) $\varepsilon$, cioè la distanza fra $1$ e il numero
rappresentabile immediatamente successivo, che vale $2^{-23}\approx
1{,}19\cdot10^{-7}$ per `float32` e $2^{-52}\approx 2{,}22\cdot10^{-16}$ per
`float64`. Ogni operazione arrotonda il risultato al numero rappresentabile più
vicino, e l'errore relativo che ne deriva è limitato dall’**unità di
arrotondamento** (*unit roundoff*) $u=\varepsilon/2$, purché il risultato non
cada fuori dalla portata. Il limite è la metà della granularità perché,
arrotondando all'estremo più vicino, ci si sposta al più di mezzo intervallo.
Per i formati a sedici bit gli stessi calcoli danno questi valori: il `float16`
ha $\varepsilon=2^{-10}\approx 9{,}8\cdot10^{-4}$ e un massimo di $65\,504$; il
`bfloat16` ha $\varepsilon=2^{-7}\approx 7{,}8\cdot10^{-3}$ e la stessa portata
del `float32`.

Nel `float16` il più piccolo numero normalizzato vale $2^{-14}\approx
6{,}1\cdot10^{-5}$. Sotto questa soglia i numeri diventano *subnormali*:
perdono progressivamente cifre fino a $2^{-24}\approx 6\cdot10^{-8}$, e al di
sotto diventano zero. Molti gradienti di una rete cadono in questo
intervallo. Per questo l'addestramento in precisione mista (*mixed precision*)
conserva una copia `float32` dei pesi ed esegue i calcoli in `float16`; prima
della backpropagation moltiplica la loss per un fattore di scala, e poi ne
annulla l'effetto dividendo i gradienti per lo stesso fattore
{cite}`micikevicius2018mixed`. Con il `bfloat16` questo fattore di norma non
serve, e per questa ragione in pratica lo si preferisce.

Con questi elementi l'esempio $0{,}1+0{,}2$ si spiega completamente. In
`float64` i numeri $0{,}1$ e $0{,}2$ non sono rappresentabili, perché il loro
sviluppo binario è periodico, e diventano $0{,}1000000000000000055511\ldots$ e
$0{,}2000000000000000111022\ldots$. La loro somma esatta,
$0{,}3000000000000000166533\ldots$, cade proprio a metà fra i due numeri
rappresentabili vicini, $0{,}29999999999999998889\ldots$ e
$0{,}30000000000000004441\ldots$. In caso di parità l'arrotondamento al pari
sceglie il numero con la mantissa pari, che qui è il secondo, e Python lo stampa
come `0.30000000000000004`. Il numero $0{,}3$ scritto nel codice corrisponde
invece al primo dei due.

`````

```{admonition} Quando un bit si gira da solo
:class: seealso

Le tre parti di un numero in virgola mobile (segno, esponente e mantissa) non
servono soltanto a ripartire lo spazio: stabiliscono anche quanto è grave
l'errore quando un bit cambia valore.

Un bit in memoria può cambiare valore anche senza che nessun programma lo abbia
scritto. Per effetto di una particella ionizzante, di un disturbo
elettromagnetico o di una cella difettosa, ogni tanto un bit si ribalta da solo,
passando da $0$ a $1$ o viceversa. Su un computer da scrivania è un evento raro.
Su decine di migliaia di acceleratori (le schede di calcolo specializzate su cui
si addestrano i modelli grandi) in funzione per settimane diventa invece un
evento ordinario, e chi gestisce impianti di queste dimensioni lo tratta come
tale.

Le conseguenze, però, cambiano enormemente a seconda del bit coinvolto. Se si
ribalta l'ultimo bit della mantissa, l'effetto è invisibile, perché il numero
cambia soltanto nell'ottava cifra decimale: un peso che valeva $0{,}5$ diventa
$0{,}50000006$. Il ribaltamento del bit del segno, invece, trasforma il peso in
$-0{,}5$, che ha il segno opposto ma lo stesso valore assoluto, e una rete ne
risente poco.

Il caso decisivo è il terzo, quello in cui a passare da $0$ a $1$ è il bit più
alto dell'esponente: il peso allora non cambia di poco, ma cambia di scala, e da
$0{,}5$ salta a $1{,}7\cdot10^{38}$, pari alla metà del più grande numero che
quel formato riesce a scrivere. Questo singolo numero, quando entra nei calcoli
dello strato successivo, sovrasta tutti gli altri contributi, e da quel punto in
poi la risposta della rete non ha più alcun rapporto con l'immagine che ha in
ingresso.

Hong e colleghi hanno misurato l'effetto ribaltando i bit di diciannove reti
addestrate {cite}`hong2019terminal`. Nelle otto reti più piccole hanno
ribaltato i bit uno per uno, in entrambe le direzioni; nelle più grandi si sono
limitati a un campione, perché provarli tutti non era possibile: per una sola
rete da 138 milioni di parametri la verifica completa avrebbe richiesto più di
due anni e mezzo di calcolo.

Il danno indiscriminato viene dai bit dell'esponente, e soltanto quando passano
da $0$ a $1$, la direzione che fa crescere il numero; il bit del segno, invece,
non produce danni sistematici. Inoltre, tutte e diciannove le reti avevano
almeno un parametro in cui il ribaltamento di un solo bit bastava a far perdere
oltre il novanta per cento dell'accuratezza di partenza.

Ad esempio, una ResNet50, una rete per il riconoscimento di immagini fra le più
usate come termine di paragone, risponde correttamente nel $76\%$ dei casi su
ImageNet, la raccolta di fotografie etichettate su cui si misurano questi
modelli. Perdere il novanta per cento di questa accuratezza significa scendere
sotto l’$8\%$, per effetto di un unico bit.

A differenza di quanto accade nel software tradizionale, in una rete l'errore
non si vede. In un programma normale un bit sbagliato di solito provoca un
arresto (*crash*) o un risultato palesemente assurdo; in una rete produce una
risposta plausibile e sbagliata, che non si distingue da una giusta se non si
conosce già la risposta corretta. Per questo il fenomeno ha un nome proprio,
*corruzione silenziosa dei dati* (*silent data corruption*). La robustezza di
un sistema di machine learning, quindi, va considerata sotto due aspetti
distinti.

Il primo è la robustezza ai dati, che a sua volta comprende due casi. Il mondo
può cambiare mentre il modello resta lo stesso (è la *deriva*, di cui parla
{doc}`Quando i dati cambiano </MachineLearning/dati-che-cambiano>`), oppure
qualcuno può sottoporgli di proposito immagini costruite per ingannarlo (sono
gli *esempi avversari*, di cui parla {doc}`Privacy e robustezza
</AIResponsabile/privacy-e-robustezza>`). Il secondo aspetto è la robustezza
all’hardware, che non riguarda il modello ma il silicio su cui il modello viene
eseguito.
```

## Overflow e underflow: i bordi del mondo rappresentabile

La portata di un formato ha due confini. Un risultato che supera il più grande
numero rappresentabile va in **overflow** e diventa $\pm\infty$; un risultato
che scende sotto il più piccolo va in **underflow** e diventa $0$.

`````{tab} Elementare

Un contachilometri ha un numero fisso di caselle, e quando la strada percorsa
supera il massimo che le caselle possono mostrare, il valore che segna non è
più quello giusto. Il formato a trentadue caselle, il `float32`, arriva a circa
$3{,}4\cdot10^{38}$, un $34$ seguito da trentasette zeri. Sembra un numero
enorme, eppure lo supera già $e^{89}$, perché la crescita esponenziale arriva
in fretta a valori che l'intuizione non si aspetta.

All'estremo opposto, $e^{-120}$ è così vicino a zero che un `float32` lo
registra come $0$, e non come un numero «molto piccolo». Da qui nascono due
problemi, perché con lo zero alcune operazioni non si possono fare. Se *dividi*
per quel numero diventato zero, il risultato è infinito; il logaritmo, invece,
risponde alla domanda «a quale esponente devo elevare la base per ottenere
quel numero?», e per lo zero questa domanda non ha risposta. In entrambi i casi
il risultato è infinito o `NaN`, e un `NaN` contamina ogni calcolo in cui entra.
L'addestramento fallisce, e spesso senza indicare dove sia nato il problema.

Per arrivare a zero non servono numeri estremi come $e^{-120}$: basta
moltiplicare molte volte per numeri più piccoli di uno. Ad esempio, la
probabilità di ottenere duecento teste consecutive lanciando una moneta è il
prodotto di duecento fattori $0{,}5$. Il risultato vero è un numero minuscolo
ma positivo, eppure un `float32` lo registra come zero, senza alcun avviso.

Il rimedio sfrutta ancora la notazione scientifica. Invece di moltiplicare i
numeri, se ne sommano gli esponenti, i «per dieci alla…». Ogni dimezzamento
abbassa l'esponente di circa tre decimi, quindi duecento dimezzamenti danno un
esponente di circa $-60$, un numero qualunque, che si scrive senza difficoltà.
[Il calcolo è lo stesso, ma segue una strada che non passa mai per quantità
fuori portata]{.pt-matita}.

`````

`````{tab} Superiore

Per il `float32` l'estremo superiore è $(2-2^{-23})\,2^{127}\approx
3{,}40\cdot10^{38}$, e il più piccolo numero positivo normalizzato è
$2^{-126}\approx 1{,}18\cdot10^{-38}$. Sotto questa soglia i numeri subnormali
perdono progressivamente cifre fino a $2^{-149}\approx 1{,}4\cdot10^{-45}$, e
soltanto al di sotto si arriva a $0$. In `float64` le due soglie sono $\approx
1{,}8\cdot10^{308}$ e $\approx 2{,}2\cdot10^{-308}$.

La funzione $\exp$ compare ovunque (nella softmax, nelle verosimiglianze
gaussiane, nelle funzioni di partizione), ed è quindi la sorgente tipica di
overflow: $e^{z}$ supera il limite già per $z \gtrsim 88{,}7$ in `float32` e
per $z \gtrsim 709{,}8$ in `float64`. In caso di overflow lo standard IEEE 754
prescrive di restituire $\pm\infty$. Un `NaN` nasce invece da $\infty-\infty$,
$0\cdot\infty$ o $0/0$, e di norma si propaga a ogni operazione aritmetica in
cui compare. L'underflow è insidioso per un'altra ragione, perché è
*silenzioso*: un prodotto di molte probabilità, $\prod_i p_i$ con $p_i < 1$,
tende a zero esponenzialmente e si annulla senza alcuna segnalazione. [La
difesa standard consiste nel lavorare nel dominio logaritmico, dove i prodotti
diventano somme]{.pt-matita}.

`````

## Il trucco log-sum-exp

Un modello che sceglie fra più alternative produce, nei suoi ultimi strati, un
punteggio grezzo per ciascuna alternativa. Questi punteggi si chiamano *logit*,
e sono i logaritmi delle probabilità a meno di una costante. La **softmax** li
trasforma in una distribuzione di probabilità, con componenti positive e somma
uno. Poiché la funzione contiene degli esponenziali, in `float32` va in
overflow già per punteggi superiori a $88{,}7$; una riscrittura esatta della
formula, però, evita il problema.

`````{tab} Elementare

La softmax risponde alla domanda "quale quota di probabilità spetta a ciascuna
classe?". Per rispondere eleva $e$ a ciascun punteggio, poi divide ognuno dei
risultati per la loro somma, così che il totale faccia uno.

Se i punteggi sono $1000$, $1001$ e $1002$, il procedimento fallisce: $e^{1000}$
supera di molto il massimo di un `float32`, tutti e tre gli esponenziali vanno
in overflow e il calcolo non si può eseguire.

C'è però una via d'uscita, che sfrutta la divisione finale. Se moltiplichi tutti
e tre gli esponenziali per uno stesso numero, quel fattore compare sopra e sotto
la frazione e si semplifica, quindi le quote non cambiano: è la stessa ragione
per cui $\tfrac{2}{4}$ e $\tfrac{20}{40}$ sono lo stesso numero. Per le
proprietà delle potenze, poi, [moltiplicare tutti gli $e^{z}$ per una stessa
quantità equivale a sottrarre uno stesso numero a tutti i punteggi prima di
calcolare gli esponenziali]{.pt-matita}.

Sottraendo il punteggio massimo, $1002$, i punteggi diventano $(-2,\ -1,\ 0)$,
e i loro esponenziali sono tre numeri del tutto maneggevoli: $e^{-2}=0{,}135$,
$e^{-1}=0{,}368$, $e^{0}=1$. La loro somma è $1{,}503$, e dividendo ciascuno
per la somma si ottengono le tre probabilità: $9{,}0\%$, $24{,}5\%$ e
$66{,}5\%$. Sono le stesse probabilità che avrebbe dato il calcolo diretto, se
si fosse potuto eseguire.

`````

`````{tab} Superiore

La softmax è

$$
\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}} ,
$$

dove $\mathbf{z}$ è il vettore dei logit e $z_i$ è la sua componente $i$-esima.
Sia $m = \max_j z_j$. [Moltiplicando numeratore e denominatore per $e^{-m}$ il
valore della frazione non cambia, mentre ogni esponente diventa
$\le 0$]{.pt-matita}:

$$
\text{softmax}(\mathbf{z})_i = \frac{e^{z_i - m}}{\sum_{j} e^{z_j - m}} .
$$

La stessa sottrazione rende stabile anche il logaritmo di una somma di
esponenziali, attraverso l'identità detta **log-sum-exp**:

$$
\log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m} .
$$

Ne segue che la log-probabilità della classe corretta,
$\log \hat{p}_i = z_i - \operatorname{logsumexp}(\mathbf{z})$, si calcola senza
mai formare esplicitamente $e^{z_i}$, e che la cross-entropia, il suo opposto,
vale $\operatorname{logsumexp}(\mathbf{z}) - z_i$. Si noti che calcolare prima
la softmax e poi il logaritmo non basterebbe: se $z_i-m$ è molto negativo,
$e^{z_i-m}$ va in underflow e vale $0$, e il logaritmo restituisce $-\infty$
{cite}`goodfellow2016deep`. Per questo i framework mettono a disposizione
`log_softmax` e funzioni di perdita che lavorano direttamente sui logit, come la
`nn.CrossEntropyLoss` di PyTorch, che ritorna nella {doc}`sezione sul training
loop </PyTorch/addestramento>`.

`````

## Arrotondamento e cancellazione

Ogni operazione arrotonda il proprio risultato, e di solito l'errore relativo
resta dell'ordine dell'epsilon macchina, la distanza fra uno e il numero
rappresentabile successivo. Fa eccezione la **cancellazione**
(*cancellation*): quando si sottraggono due numeri quasi uguali, le cifre
significative che hanno in comune si annullano, e l'errore che i due operandi
portavano già diventa grande rispetto al risultato.

`````{tab} Elementare

Una bilancia pesa un capitano *insieme alla sua barca* e segna $80\,000$ kg; poi
pesa la sola barca e segna $79\,930$ kg. Ciascuna misura è accurata al chilo. La
differenza (il peso del capitano) è $70$ kg, ma l'incertezza di un chilo su
ciascuna pesata ora conta moltissimo *in proporzione*. Le imprecisioni delle
due pesate, infatti, possono sommarsi, e l'errore possibile sulla differenza
arriva a due chili su settanta: in proporzione, oltre duemila volte più grande
di quello di ciascuna pesata. Le cifre affidabili si sono "cancellate".

Se al posto del capitano metti un gabbiano, succede di peggio: due pesate
sbagliate di un chilo in versi opposti possono dare perfino un peso negativo,
che è una risposta impossibile.

La via d'uscita è far salire il capitano da solo sulla bilancia: con una pesata
sola l'errore torna a un chilo su settanta. [In pratica, evita di calcolare una
quantità piccola come differenza di due quantità grandi]{.pt-matita}, e quando
puoi misura direttamente la grandezza piccola.

`````

`````{tab} Superiore

L'esempio classico è la varianza campionaria $s^2$, calcolata con la formula
"ingenua" $s^2 \propto \overline{x^2}-\bar{x}^2$ (si tratta dello stimatore
della sezione su probabilità e statistica, non della $\mathrm{Var}(X)$ della
distribuzione). Se i dati hanno valori grandi e varianza piccola, i due termini
sono quasi uguali, e la sottrazione perde quasi tutte le cifre significative;
può perfino dare un valore negativo. Per questo le librerie evitano la formula
ingenua. NumPy, ad esempio, calcola prima la media e poi la media degli scarti
quadratici, con due passate sui dati; quando i dati arrivano in flusso e si può
fare una sola passata, si usa l'algoritmo di Welford, che è numericamente
stabile. In generale [conviene riformulare le espressioni in modo da non
sottrarre grandezze vicine]{.pt-matita}, perché la stessa quantità matematica
può perdere molte o poche cifre a seconda di *come* la si calcola.

Per quantificare la perdita, supponiamo che i due operandi portino un errore
relativo, $\tilde{x}=x(1+\delta_1)$ e $\tilde{y}=y(1+\delta_2)$, con
$|\delta_i|\le u$; allora

$$
\left|\frac{(\tilde{x}-\tilde{y})-(x-y)}{x-y}\right|
\le u\,\frac{|x|+|y|}{|x-y|},
$$

e il fattore $(|x|+|y|)/|x-y|$ è il numero di condizionamento della
sottrazione. Per due pesate di $80\,000$ e $79\,930$ kg, ad esempio, vale
$159\,930/70\approx 2\,300$. La sottrazione di per sé non sbaglia (per il lemma
di Sterbenz, due numeri in virgola mobile che stanno entro un fattore due l'uno
dall'altro si sottraggono esattamente), ma amplifica l'errore che gli operandi
portano già. Per la stessa ragione le librerie offrono `log1p(x)` ed
`expm1(x)`, che calcolano $\log(1+x)$ ed $e^x-1$ per $x$ piccolo senza formare
$1+x$; con queste funzioni si scrivono in modo stabile la *softplus* e la
perdita logistica.

`````

## Lo stesso programma, due computer, due risultati

Anche con lo stesso codice, gli stessi dati, lo stesso seme del generatore
casuale e le librerie nella stessa identica versione, due computer diversi
possono stampare numeri che non coincidono. Quasi sempre la differenza
riguarda soltanto le ultime cifre, la quindicesima o la sedicesima cifra
significativa; se arriva alle prime cifre, bisogna capire da dove viene.

Il fenomeno si riproduce anche su un solo computer, cambiando soltanto l'ordine
in cui si sommano i numeri, perché [l'addizione in virgola mobile non è
associativa]{.pt-matita}: in matematica $(a+b)+c$ e $a+(b+c)$ sono lo stesso
numero, mentre nel computer sono in generale due numeri diversi. Ogni somma
parziale, infatti, viene arrotondata, e i due ordini producono somme parziali
diverse.

```python
import numpy as np

def in_fila(valori):
    """Somma uno dopo l’altro, senza correzioni: è quello che fa un ciclo."""
    totale = 0.0
    for v in valori:
        totale += v
    return totale

x = np.random.default_rng(0).random(10_000).tolist()

avanti = in_fila(x)                # gli stessi diecimila numeri...
indietro = in_fila(reversed(x))    # ...sommati dall’ultimo al primo

print(f"in avanti:    {avanti!r}")
print(f"all’indietro: {indietro!r}")
print("uguali?", avanti == indietro)
print(f"differenza:   {abs(avanti - indietro):.3e}")
```

```text
in avanti:    4994.106600608079
all’indietro: 4994.106600608084
uguali? False
differenza:   4.547e-12
```

Gli addendi sono gli stessi e cambia soltanto l’ordine, eppure i due totali
differiscono di $4{,}5\cdot10^{-12}$, pari a cinque unità nell'ultima cifra. Il
ciclo è scritto a mano perché da Python 3.12 la funzione `sum()` applica ai
numeri in virgola mobile la somma compensata di Neumaier, che recupera le cifre
perse, e con essa i due totali tornerebbero uguali.

Perché due computer dovrebbero sommare in ordine diverso, se il programma è lo
stesso?

`````{tab} Elementare

Un negozio vende merce a peso, con prezzi al millesimo di euro, e deve
calcolare il totale di uno scontrino lunghissimo. La cassa arrotonda al
centesimo ogni volta che aggiorna un totale.

Due cassiere fanno lo stesso calcolo in due modi diversi. La prima somma gli
articoli uno dopo l’altro, tenendo un solo totale. La seconda divide lo
scontrino in otto colonne, calcola il totale di ogni colonna e alla fine somma
gli otto totali. I prezzi sono gli stessi, e perfino il numero di addizioni è
lo stesso; gli arrotondamenti, però, cadono in punti diversi, e i due totali
possono differire di un centesimo.

Nel computer i centesimi corrispondono all’ultima cifra che il formato riesce a
conservare, e il numero di colonne in cui si divide la somma dipende dal
processore. Le sue istruzioni lavorano su due, quattro o otto numeri alla
volta, e la libreria di calcolo, appena viene avviata, sceglie fra le sue
versioni quella costruita apposta per il processore su cui si trova.

Questa versione si chiama **kernel**, la stessa parola che il {doc}`capitolo
sulle GPU </GPU/overview>` userà per il programma eseguito sulla scheda
grafica: in entrambi i casi indica un pezzo di codice specializzato per la
macchina su cui deve girare.

`````

`````{tab} Superiore

Una libreria di algebra lineare non contiene una sola implementazione di
ciascuna routine, ma molte, ognuna compilata per un diverso insieme di
istruzioni vettoriali (le istruzioni SIMD di cui parla la {doc}`sezione su
NumPy </Python/numpy>`). Sui processori x86 questi insiemi corrispondono a
generazioni successive, che si distinguono per la larghezza dei registri su cui
lavorano: 128 bit per SSE2, 256 per AVX2, 512 per AVX-512. Soltanto
nell'ultimo il numero nel nome indica la larghezza; negli altri due indica la
generazione. In doppia precisione, quindi, un'istruzione opera rispettivamente
su due, quattro e otto numeri.

Quando viene caricata, la libreria sceglie la variante adatta alle istruzioni
che la CPU dichiara di supportare; in OpenBLAS, ad esempio, questo meccanismo
si chiama `DYNAMIC_ARCH`. Allo stesso modo {doc}`PyTorch </PyTorch/overview>`,
la libreria usata per addestrare le reti neurali, indirizza ciascuna delle
proprie operazioni su CPU verso una fra più varianti compilate.

La larghezza dei registri determina quanti accumulatori parziali una riduzione
tiene aperti contemporaneamente. Sommare $N$ numeri con quattro accumulatori
produce un albero di somme diverso da quello che si ottiene con otto, e due
alberi diversi arrotondano in punti diversi. Per la stessa ragione conta anche
il numero di thread, perché una riduzione parallela divide la somma in tanti
blocchi quanti sono i thread che la eseguono. Si noti che lo standard IEEE 754
garantisce che ogni singola operazione sia arrotondata correttamente, ma non
prescrive un ordine canonico per una riduzione.

La scelta della variante si può fissare dall’esterno, con `OPENBLAS_CORETYPE`
per OpenBLAS e con `ATEN_CPU_CAPABILITY` per le operazioni su CPU di PyTorch.
Fissarla rende di nuovo uguali, da un computer all'altro, i risultati della
parte di calcolo che passa per queste due strade.

Queste due variabili, però, non bastano a garantire l'accordo in generale. I
prodotti fra matrici di PyTorch su CPU x86, che sono la parte di calcolo più
importante, non passano per OpenBLAS ma per Intel MKL, che ignora quelle
variabili e ne usa di proprie (per la riproducibilità condizionale,
`MKL_CBWR`). Inoltre basta una terza macchina, con le stesse variabili fissate,
perché l’ultima cifra torni a differire.

In generale, la riproducibilità bit a bit fra computer diversi si perde di
nuovo non appena una parte del calcolo passa per una libreria con regole
proprie. Per questo due esecuzioni su macchine diverse si confrontano con una
tolleranza, e non verificandone l’uguaglianza.

Quanto può cambiare una somma se si cambia l'ordine degli addendi? Nel caso
peggiore l'errore della somma sequenziale di $n$ numeri è al più circa
$(n-1)\,u\sum_i|x_i|$. La somma a coppie, che è quella usata da `np.sum`, lo
riduce a circa $\log_2 n\cdot u\sum_i|x_i|$, e la somma compensata (di Kahan o
di Neumaier) a circa $2u\sum_i|x_i|$ più termini di ordine $u^2$, una
quantità che al primo ordine non dipende da $n$ {cite}`higham2002accuracy`. Per
i diecimila numeri sommati in avanti e all'indietro, la cui somma dei valori
assoluti è circa $5\cdot10^3$, il caso peggiore della somma sequenziale sarebbe
$5\cdot10^{-9}$, mentre la differenza misurata è $4{,}5\cdot10^{-12}$.

`````

Una differenza nella sedicesima cifra è quasi sempre irrilevante, ma smette di
esserlo quando il numero fa da ingresso a un calcolo lungo che amplifica le
differenze.

La discesa del gradiente su una funzione convessa e liscia, con un passo
abbastanza piccolo, non le amplifica: due traiettorie che partono a distanza
$10^{-16}$ restano entro quella distanza. L'addestramento di una rete, invece,
non è un problema convesso, e in migliaia di passi le traiettorie possono
separarsi di molti ordini di grandezza; così due esecuzioni con lo stesso
codice e gli stessi dati arrivano a pesi che differiscono ben oltre l'ultima
cifra.

Da qui vengono alcune regole pratiche. Un numero che esce da un calcolo lungo si
riporta con le sole cifre affidabili, non con tutte quelle che il computer
stampa. Due risultati in virgola mobile non si confrontano con `==`, ma con una
tolleranza dichiarata, che `np.allclose` riceve come argomento. Infine, le
cifre di un residuo di arrotondamento non vanno lette come un risultato: un
residuo dell'ordine di $10^{-16}$ è zero a meno dell’epsilon macchina, e le sue
cifre dipendono dal processore che ha eseguito il calcolo, ma non dicono niente
sul problema.

## Condizionamento: quanto un problema amplifica gli errori

Il **condizionamento** di un problema misura quanto il problema amplifica le
perturbazioni dei dati in ingresso. Un problema è **ben condizionato** se a
piccole variazioni dell'ingresso corrispondono piccole variazioni del
risultato, ed è **mal condizionato** se le amplifica molto. Il condizionamento
è quindi una proprietà del problema, e non dell'algoritmo che lo risolve. La
cancellazione ne è un esempio, perché la sottrazione di due numeri vicini è un
problema mal condizionato; l'overflow della softmax, invece, è un difetto
dell'algoritmo.

`````{tab} Elementare

La bilancia del capitano e della barca può rispondere a due domande molto
diverse. Se ti chiedo quanto pesa la barca, un chilo di errore sulla misura
diventa un chilo di errore sulla risposta. Un chilo su ottantamila è lo
$0{,}00125\%$, poco più di un millesimo di punto percentuale, quindi la domanda
è ben condizionata.

Se invece ti chiedo quanto pesa il capitano, la risposta si ricava da due
pesate, e le due imprecisioni si sommano. Nel caso peggiore la prima pesata
sbaglia di un chilo in un verso e la seconda di un chilo nell'altro, per un
totale di due chili di errore sulla differenza. Due chili su settanta sono il
due virgola nove per cento. La *stessa* imprecisione, sulla *stessa* bilancia,
in proporzione conta più di duemila volte tanto ($2{,}9$ diviso $0{,}00125$ fa
circa $2\,300$). La bilancia e chi misura non hanno alcuna responsabilità: ad
amplificare l'errore è la domanda stessa.

[Quando un risultato numerico è sbagliato, le cause possibili sono due, e
spesso si confondono]{.pt-matita}. La prima è che il problema amplifichi gli
errori di per sé: allora nessun programma può rimediare, e bisogna cambiare
domanda. La seconda è che il programma sia scritto male e introduca errori
propri; in questo caso il rimedio è riscrivere il programma, come per la softmax
calcolata senza il trucco del massimo.

La regola «evita di calcolare una quantità piccola come differenza di due
quantità grandi» vale in entrambi i casi, ma in modi diversi. Se le due
quantità sono dati misurati, come le due pesate, si cambia misura e si pesa il
capitano da solo; se sono risultati intermedi del programma, si riscrive il
programma. Standardizzare i dati, cioè riportarli tutti su una scala comune,
è una cura del primo tipo; il trucco del massimo nella softmax è una cura del
secondo.

`````

`````{tab} Superiore

Su un problema mal condizionato anche un codice perfetto ottiene risultati poco
precisi, perché eredita l'errore di arrotondamento già presente nei dati in
ingresso. Per un sistema lineare $\mathbf{A}\mathbf{x} = \mathbf{b}$ questo
effetto si misura con il **numero di condizionamento** (*condition number*) di
$\mathbf{A}$, cioè il rapporto tra la massima e la minima "amplificazione" che
la matrice può imprimere a un vettore. In norma $2$ è

$$
\kappa_2(\mathbf{A}) = \frac{\sigma_{\max}}{\sigma_{\min}},
$$

pari al quoziente fra il più grande e il più piccolo dei valori singolari. La
norma $2$ va dichiarata, perché in generale
$\kappa(\mathbf{A}) = \lVert\mathbf{A}\rVert\,\lVert\mathbf{A}^{-1}\rVert$
dipende dalla norma scelta. Per
$\mathbf{A}=\begin{pmatrix}1&2\\3&4\end{pmatrix}$, ad esempio, vale $14{,}9$ in
norma $2$ e $21$ in norma $1$. `np.linalg.cond` restituisce il primo valore
soltanto perché è la sua scelta predefinita; LAPACK stima abitualmente il
secondo, che richiede meno calcoli. Il valore cambia con la norma, ma il
significato resta lo stesso.

Se il termine noto è perturbato,
$\mathbf{A}(\mathbf{x}+\delta\mathbf{x})=\mathbf{b}+\delta\mathbf{b}$, allora

$$
\frac{\lVert\delta\mathbf{x}\rVert}{\lVert\mathbf{x}\rVert}
\le\kappa(\mathbf{A})\,\frac{\lVert\delta\mathbf{b}\rVert}{\lVert\mathbf{b}\rVert} .
$$

Infatti da $\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$ segue
$\lVert\delta\mathbf{x}\rVert\le\lVert\mathbf{A}^{-1}\rVert\,\lVert\delta\mathbf{b}\rVert$,
e da $\mathbf{b}=\mathbf{A}\mathbf{x}$ segue
$\lVert\mathbf{b}\rVert\le\lVert\mathbf{A}\rVert\,\lVert\mathbf{x}\rVert$.
Passando ai reciproci nella seconda disuguaglianza e moltiplicandola membro a
membro per la prima si ottiene la tesi. In norma $2$ la maggiorazione è
raggiunta quando $\mathbf{b}$ è diretto lungo il vettore singolare sinistro di
$\sigma_{\max}$ e $\delta\mathbf{b}$ lungo quello di $\sigma_{\min}$.

Poiché i dati in ingresso portano già un errore relativo dell'ordine di $u$, se
ne ricava una regola pratica: si perdono circa $\log_{10}\kappa$ cifre
decimali. Con $\kappa=10^{8}$, ad esempio, un `float64` conserva otto cifre e un
`float32` nessuna. Per questo si preferisce la fattorizzazione QR alle
equazioni normali, nelle quali $\kappa$ si eleva al quadrato.

Il condizionamento, però, descrive soltanto il problema, e l'altra metà del
quadro riguarda l'algoritmo; senza di essa si finisce per attribuire al problema
ogni errore numerico. Un algoritmo si dice **stabile all'indietro** (*backward
stable*) se il risultato che produce è la soluzione *esatta* di un problema
poco perturbato rispetto a quello dato. Le due proprietà si combinano in una
regola: se l'algoritmo restituisce una $\hat{\mathbf{x}}$ che risolve
esattamente $(\mathbf{A}+\delta\mathbf{A})\hat{\mathbf{x}}=\mathbf{b}$, con
errore all'indietro $\eta=\lVert\delta\mathbf{A}\rVert/\lVert\mathbf{A}\rVert$,
allora, finché $\kappa\eta\ll 1$,

$$
\frac{\lVert\hat{\mathbf{x}}-\mathbf{x}\rVert}{\lVert\mathbf{x}\rVert}
\;\lesssim\;
\underbrace{\kappa(\mathbf{A})}_{\text{del problema}} \cdot
\underbrace{\eta}_{\text{dell'algoritmo}} .
$$

Un algoritmo stabile all'indietro ha $\eta=O(u)$. La fattorizzazione QR di
Householder lo è sempre, l'eliminazione di Gauss con pivoting parziale lo è in
pratica. Con questi algoritmi, quindi, l'errore relativo finale è al più
dell'ordine di $\kappa(\mathbf{A})\,u$, e per ottenere di meglio bisogna
cambiare problema oppure calcolare il residuo in precisione più alta, come fa
il raffinamento iterativo {cite}`higham2002accuracy`.

In definitiva, [condizionamento e stabilità sono due cause di errore
indipendenti]{.pt-matita}. Welford e il *log-sum-exp* agiscono sull'algoritmo e
non sul problema; la standardizzazione dei dati agisce sul problema e non
sull'algoritmo.

`````

## Perché normalizzare i dati aiuta

Il condizionamento spiega una pratica comune prima dell'addestramento, la
standardizzazione dei dati.

`````{tab} Elementare

L'appartamento di sempre questa volta è descritto dal valore catastale in euro,
dai metri quadri e dal numero di stanze. Questi tre numeri hanno un problema
che a prima vista non si nota: stanno su scale lontanissime. Il valore
catastale è dell'ordine delle centinaia di migliaia, le stanze sono tre.
Ciascuna di queste caratteristiche (*feature*) si misura in un'unità tutta sua.

Per il modello si tratta di un problema di condizionamento. Il modello, infatti,
moltiplica ogni caratteristica per un peso, e ogni peso è una delle sue
manopole. Poiché il valore catastale è un numero così grande, basta che il suo
peso si sposti di pochissimo perché il risultato cambi moltissimo; il numero di
stanze, invece, è un numero piccolo, e il suo peso deve spostarsi parecchio
perché l'effetto si senta.

Si ottengono così una manopola sensibilissima e una insensibile, che vanno
regolate insieme e con lo stesso passo. È come cercare il fondo di una valle
lunga trenta chilometri e larga dieci metri: in una valle così la direzione più
ripida punta quasi sempre verso la parete più vicina, e non verso il fondo. Per
questo la discesa del gradiente passa il tempo a rimbalzare da un fianco
all'altro invece di avanzare ({numref}`fig-condizionamento`).

Il rimedio si chiama **standardizzazione** e consiste in due operazioni,
eseguite su ciascuna colonna di dati separatamente. Prima si sottrae a tutti i
valori la loro media, in modo che il nuovo centro sia lo zero; poi si dividono
tutti i valori per la deviazione standard, così che colonne con dispersioni
diverse diventino confrontabili.

Alla fine ogni caratteristica è centrata sullo zero e ha una dispersione di
circa uno, e gli euro del valore catastale e il numero di stanze stanno
finalmente sulla stessa scala. Di conseguenza [la valle diventa molto più
tonda, e la discesa punta quasi dritta verso il fondo]{.pt-matita}.

La standardizzazione, però, non risolve tutto. Porta le caratteristiche sulla
stessa scala, ma non cambia il modo in cui si somigliano fra loro: se due di
esse crescono e calano quasi sempre insieme, come i metri quadri e il numero di
stanze, la valle resta un po’ storta e la discesa fa ancora qualche zig-zag.
Rimane comunque il rimedio più semplice che ci sia, perché richiede due righe di
codice.

`````

`````{tab} Superiore

Prima di fornire i dati a un modello, quasi sempre li standardizziamo: al posto
di ogni valore $x$ si scrive $(x - \mu)/\sigma$, dove $\mu$ e $\sigma$ sono la
media e la deviazione standard della colonna. In questo modo ogni
caratteristica (*feature*) ha media $0$ e scala $1$. La ragione è il
condizionamento, e la standardizzazione è un intervento sul problema, non
sull'algoritmo.

Se una feature si misura in centinaia di migliaia di euro e un'altra in numero
di stanze, i loro prodotti dentro la rete stanno su scale lontanissime, e la
superficie della *loss* si allunga in una valle stretta e mal condizionata.
La discesa del gradiente vi rimbalza a zig-zag da una parete all'altra e
converge molto lentamente. [Standardizzare rende le curve di livello molto più
tonde, e il gradiente punta quasi dritto verso il minimo]{.pt-matita}
({numref}`fig-condizionamento`).

Per misurare l'effetto con il numero di condizionamento consideriamo un modello
lineare con $m$ esempi e funzione di perdita
$\frac{1}{2m}\lVert\mathbf{X}\mathbf{w}-\mathbf{y}\rVert^2$. La sua hessiana è
$\mathbf{X}^\top\mathbf{X}/m$, e dopo la standardizzazione coincide con la
matrice di correlazione delle feature, che ha sulla diagonale soltanto $1$
(senza il fattore $\tfrac12$ la hessiana raddoppia, ma $\kappa$ non cambia). Il
suo numero di condizionamento $\kappa=\lambda_{\max}/\lambda_{\min}$ determina
il fattore di contrazione $(\kappa-1)/(\kappa+1)$ della discesa del gradiente,
visto nella {doc}`sezione su analisi e ottimizzazione <analisi-ottimizzazione>`.

Un teorema di van der Sluis mostra che la standardizzazione non garantisce il
condizionamento ottimo, ma ci va vicino. Fra tutte le riscalature diagonali
delle colonne di $\mathbf{X}$ (già centrate), quella che rende le colonne di
norma uguale ha un $\kappa_2(\mathbf{X})$ al più $\sqrt{p}$ volte quello
ottimo, dove $p$ è il numero di colonne. Ne segue che la hessiana ha un $\kappa$
al più $p$ volte quello ottimo, perché
$\kappa(\mathbf{X}^\top\mathbf{X})=\kappa_2(\mathbf{X})^2$
{cite}`higham2002accuracy`.

La standardizzazione non è però un rimedio completo, perché porta le feature
sulla stessa scala ma non ne cambia la correlazione. Se due feature crescono e
calano quasi sempre insieme, la matrice resta mal condizionata lungo direzioni
oblique rispetto agli assi, e la discesa del gradiente conserva, attenuato,
l'andamento a zig-zag. Per eliminare anche questo effetto servirebbe una
trasformazione che decorrela le feature, come lo *sbiancamento* (*whitening*).
Resta comunque il rimedio più semplice, perché richiede due righe di codice, e
dopo la standardizzazione il problema è molto meglio condizionato di prima.

Media e deviazione standard si calcolano soltanto sul training set, e si
riusano invariate sui dati di validazione e di test; altrimenti
nell'addestramento entra un'informazione che al momento della previsione non
sarebbe disponibile.

`````

```{figure} ../figures/condizionamento-normalizzazione.svg
:name: fig-condizionamento
:alt: A sinistra curve di livello molto allungate, con il cammino del gradiente che rimbalza a zig-zag fra le pareti della valle; a destra le stesse curve diventate quasi tonde, con un cammino quasi dritto verso il minimo.
:width: 92%

Con dati grezzi (sinistra) la loss forma una valle stretta e il gradiente
rimbalza a zig-zag; standardizzando (destra) le curve di livello diventano
molto più tonde e la discesa punta quasi dritta al minimo.
```

Per tre appartamenti disposti in tabella (una riga per appartamento, una
colonna per caratteristica), la standardizzazione si fa con una riga di
`scikit-learn`:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

# tre feature su scale lontanissime: valore catastale in euro, metri quadri,
# numero di stanze
X = np.array([[250_000, 75, 3], [180_000, 62, 2], [410_000, 120, 5]])

scaler = StandardScaler()
X_std = scaler.fit_transform(X)   # ogni colonna: media 0, deviazione std 1
print(X_std.round(2))
# -> [[-0.31 -0.43 -0.27]
#     [-1.04 -0.95 -1.07]
#     [ 1.35  1.38  1.34]]
```

Le tre colonne, i cui valori prima andavano da $2$ a $410\,000$, ora stanno
tutte nello stesso intervallo, e il valore catastale non domina più il calcolo
soltanto perché è espresso in euro.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un computer non conserva i numeri con tutte le loro cifre, ma con un numero
  fisso di caselle. Per questo `0.1 + 0.2` non fa esattamente `0.3`, e per
  questo esistono un limite oltre il quale un numero è troppo grande per essere
  scritto (overflow) e uno sotto il quale è così piccolo da diventare zero
  (underflow).
- Le caselle si dividono fra la portata (fin dove si arriva) e la precisione
  (con quante cifre): ogni casella data all'una è tolta all'altra, e il modo di
  dividerle distingue fra loro i formati ridotti.
- Due calcoli si scrivono sempre in una forma sicura, per non uscire dalla
  portata e non perdere cifre: la softmax si calcola sottraendo prima il
  punteggio più grande (log-sum-exp), e una quantità piccola non si ricava mai
  come differenza di due quantità grandi (la barca e il capitano).
- Standardizzare i dati, cioè portare ogni caratteristica a centro zero e
  dispersione uno, rende più tonda la valle, e quindi più rapida la discesa del
  gradiente.
- Lo stesso programma, sugli stessi dati, può stampare ultime cifre diverse su
  due computer diversi, e questo non indica un malfunzionamento: cambia l’ordine
  in cui il processore somma. Un numero che cambia soltanto nelle ultime cifre
  di solito non è cambiato davvero, a meno che non faccia da ingresso a un
  calcolo lungo che amplifica le differenze.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- I numeri in virgola mobile hanno precisione finita, per cui `0.1 + 0.2` non
  fa esattamente `0.3`, e la loro portata ha due limiti, oltre i quali si va in
  overflow o in underflow.
- La softmax e le verosimiglianze si calcolano nel dominio logaritmico, con il
  trucco log-sum-exp (si sottrae il massimo), per evitare che gli esponenziali
  vadano in overflow.
- La sottrazione di due numeri vicini (cancellazione) amplifica l'errore
  relativo degli operandi di un fattore $(|x|+|y|)/|x-y|$.
- Condizionamento e stabilità sono due cause indipendenti di un risultato
  sbagliato: il primo dipende dal problema
  ($\kappa_2 = \sigma_{\max}/\sigma_{\min}$), la seconda dall'algoritmo.
  Finché il prodotto del numero di condizionamento per l'errore all'indietro
  resta piccolo, l'errore finale è al più circa $\kappa$ volte quest'ultimo.
- Standardizzare i dati riduce il numero di condizionamento del problema (la
  hessiana diventa la matrice di correlazione) e accelera la discesa del
  gradiente.
- L’addizione in virgola mobile non è associativa, e l’ordine della riduzione
  dipende dal kernel che la libreria sceglie per la CPU e dal numero di thread;
  per questo la riproducibilità bit a bit fra macchine diverse non è garantita,
  e due risultati si confrontano con una tolleranza, non con `==`.
```
`````

Con l'analisi numerica la raccolta degli strumenti matematici è completa. Resta
da vederli lavorare insieme su un unico oggetto, un modello linguistico, in
{doc}`La matematica di un LLM <matematica-llm>`.
