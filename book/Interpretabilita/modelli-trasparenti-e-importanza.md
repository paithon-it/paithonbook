---
titolo_ricerca: "Modelli trasparenti e importanza delle feature"
descrizione: "Come funzionano i modelli interpretabili per costruzione e
  l'importanza delle feature, tra permutazione e impurità, con un esempio di
  prototipi e critiche."
---
# Modelli trasparenti e importanza delle feature

A metà degli anni Novanta un gruppo di ricercatori di Pittsburgh addestrò un
modello per stimare il rischio di morte dei pazienti ricoverati per polmonite,
e scoprì che l'algoritmo aveva imparato una regola sorprendente: *chi soffre
d'asma ha un rischio più basso*. Presa alla lettera, la regola avrebbe dato un
consiglio pericoloso, perché gli asmatici sono pazienti fragili. La spiegazione
stava nel trattamento che i medici riservavano agli asmatici. Negli ospedali un
asmatico con la polmonite veniva considerato a rischio e mandato subito in
terapia intensiva, e quelle cure più intense gli abbassavano la mortalità sotto
quella di tutti gli altri pazienti. L'asma, dunque, non offriva di per sé
alcuna protezione: a proteggere era il percorso di cura in cui l'asma faceva
entrare il paziente. Il modello aveva colto una correlazione vera nei dati, ma
ne aveva tratto una conclusione che, usata per decidere quali pazienti mandare
a casa, avrebbe provocato delle morti. Questa storia, raccontata anni dopo da
Rich Caruana e colleghi {cite}`caruana2015intelligible`, è diventata il
manifesto di un intero campo di ricerca: se non possiamo *guardare dentro* un
modello, [non sappiamo su quali scorciatoie si basa, e non possiamo fidarcene
quando dalle sue risposte dipendono decisioni importanti]{.pt-matita}.

Per capire un modello si possono seguire due strade. La prima consiste nello
scegliere un modello trasparente per costruzione, cioè così semplice che la sua
logica si legge direttamente. La seconda consiste nel tenere il modello com'è,
anche quando contiene milioni di numeri e non si può leggere affatto, e
nell'interrogarlo dall'esterno: gli si sottopongono dei casi, se ne osservano
le risposte e da queste si deduce come si comporta. È la strada obbligata con
una scatola nera. Un modello che si legge direttamente si chiama invece, per
contrasto, **scatola bianca**, e lo era quello della storia degli asmatici: la
regola sull'asma si è potuta scoprire proprio perché il modello si leggeva.

Qui si percorre per intero la prima strada; della seconda si vede soltanto il
primo strumento che si incontra, cioè una classifica delle colonne dei dati,
ordinate secondo quanto pesano sulle risposte del modello. Poiché le colonne
di una tabella di dati si chiamano feature, questa classifica prende il nome
di **importanza delle feature** (*feature importance*). Per un panorama
sistematico dell'intero campo il riferimento è il manuale di Molnar
{cite}`molnar2022interpretable`.

## Modelli trasparenti per costruzione

Alcuni modelli non hanno bisogno di essere spiegati, perché *sono* essi stessi
la propria spiegazione. L'esempio più semplice è il modello che calcola la
risposta con una somma: moltiplica il valore di ogni colonna per un numero
associato a quella colonna, e somma i prodotti. Di questo tipo sono i due
modelli incontrati nella {doc}`sezione sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>`: la regressione lineare,
quando la risposta è una quantità come un prezzo, e la regressione logistica,
quando la risposta è un sì o un no. I numeri associati alle colonne si chiamano
**pesi**, o **coefficienti** con il termine più usato in statistica, e una
somma costruita in questo modo si dice pesata. I pesi, insieme a un eventuale
valore di partenza, sono tutto ciò che il modello ha imparato: nella
regressione logistica un ultimo passaggio, uguale per tutti i modelli di quel
tipo, trasforma la somma in una probabilità, e di nascosto non c'è niente.

```{figure} ../figures/regressione-lineare.svg
:name: fig-retta-residui
:alt: "Una nube di punti attraversata da una retta. Ogni punto è un esempio: sull'asse orizzontale la caratteristica misurata, per esempio i metri quadri di una casa, sull'asse verticale la quantità da prevedere, il prezzo. Da ciascun punto un segmento verticale scende o sale fino alla retta, e la sua lunghezza misura di quanto il modello ha sbagliato su quell'esempio."
:width: 84%

La retta e i residui. Ogni punto è un esempio (una casa, con i suoi metri
quadri e il suo prezzo), e il segmento verticale misura di quanto il modello
sbaglia su quell'esempio: si chiama residuo. La retta scelta è quella che rende
più piccola la somma dei quadrati dei residui, e nel grafico ciascun residuo
resta visibile.
```

Il modello della {numref}`fig-retta-residui` ha una proprietà che un modello
con milioni di numeri non possiede: la regola che ha prodotto la retta si legge
per intero, perché è una sola somma, scritta in una riga. I residui, invece, si
possono misurare per qualunque modello, perché basta confrontare la risposta
con il valore vero. Ciò che con un modello opaco non si può fare è aprire la
regola e vedere quale parte del calcolo ha prodotto una certa risposta.

Un modello è quindi trasparente quando una persona può leggere dall'inizio alla
fine la procedura con cui calcola la risposta, e [questo vale finché il modello
resta piccolo]{.pt-matita}: pochi coefficienti, oppure un albero poco profondo.
Una somma con diecimila termini o un albero con trenta livelli di domande sono
costruiti allo stesso modo, ma nessuno è più in grado di seguirli per intero.
La trasparenza, d'altra parte, non garantisce l'accuratezza: un modello che si
legge per intero può comunque sbagliare molte risposte.

`````{tab} Elementare

Un modello che stima il prezzo di una casa può dare la sua risposta come una
ricevuta: tanti euro per ogni metro quadro, tanti per ogni stanza, una
maggiorazione o una riduzione per il quartiere. Ogni peso è un cartellino con
il prezzo, appeso a una caratteristica della casa («$+2\,000$ € al metro
quadro»), e i $210\,000$ € della risposta si ricostruiscono voce per voce.

| voce | quanto | peso | contributo |
|---|---|---|---|
| metri quadri | 90 | $+2\,000$ €/m² | $+180\,000$ € |
| stanze | 3 | $+8\,000$ € a stanza | $+24\,000$ € |
| quartiere | centro | $+6\,000$ € | $+6\,000$ € |
| **totale** | | | **$210\,000$ €** |

Questa tabella *è* il modello, e non c'è nient'altro da guardare. Se la casa
avesse un metro quadro in più, il totale salirebbe di $2\,000$ €, e nessun'altra
riga cambierebbe.

Confrontare fra loro due cartellini è più delicato. La stanza vale
$8\,000$ € e il metro quadro $2\,000$ €, e sembrerebbe che una stanza pesi
quattro volte un metro quadro; ma una stanza e un metro quadro sono unità
diverse, e voci misurate in unità diverse non si possono mettere in classifica.

C'è poi un secondo problema, che si presenta quando due voci compaiono sempre
insieme. Supponiamo che nei dati le case abbiano quasi sempre una stanza ogni
30 metri quadri. Allora la ricevuta si può riscrivere: il cartellino del metro
quadro scende di 100 €, quello della stanza sale di $3\,000$ €, e il totale
resta $210\,000$ €, perché i novanta metri quadri contano $-9\,000$ € e le tre
stanze $+9\,000$ €. Lo stesso accade, quasi esattamente, per tutte le case con
quella proporzione fra stanze e metri quadri. Il prezzo finale non cambia, ma
nessuno può più dire quale delle due righe meriti quella parte del prezzo. È
questo il limite della ricevuta: i dati stabiliscono bene la somma delle due
voci, ma male la ripartizione fra le due. Letti uno per uno, i due cartellini
possono quindi raccontare una storia che con un altro campione di case
sarebbe diversa.

Lo stesso vale per la regressione logistica, che non risponde soltanto sì o no
ma accompagna la risposta con una probabilità: dice ad esempio «questo cliente
restituirà il prestito con una probabilità del 65%». La somma delle voci non è
ancora questa probabilità, perché un totale può risultare enorme o negativo,
mentre una probabilità è compresa fra zero e uno; un ultimo passaggio
trasforma il totale in un numero compreso in quell'intervallo. I pesi,
comunque, si leggono uno per uno, e il segno di ciascuno dice in quale
direzione spinge la risposta, verso il sì o verso il no.

Un modello di questo tipo si può stampare su mezza pagina e discutere con chi
non ha mai visto una formula, ma solo finché le voci sono poche: una ricevuta
di diecimila righe si può leggere riga per riga, ma nessuno riesce a tenerla in
mente tutta insieme.

`````

`````{tab} Superiore

Consideriamo un modello lineare $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$.
Ogni coefficiente $w_j$ è l'effetto marginale della feature $j$: a parità di
tutte le altre feature, un aumento unitario di $x_j$ sposta la predizione
esattamente di $w_j$. Nella regressione logistica
$\hat{y} = \sigma(\mathbf{w}^\top \mathbf{x} + b)$ i coefficienti si
interpretano sulla scala delle *log-odds*. Detta
$p = P(y = 1 \mid \mathbf{x})$ la probabilità che il modello assegna alla
risposta positiva, $w_j$ è la variazione di $\log\frac{p}{1-p}$ per un
incremento unitario di $x_j$; ne segue che $e^{w_j}$ moltiplica l’*odds*
$p/(1-p)$, ed è quindi l’*odds ratio* fra il valore successivo all'incremento e
quello precedente.

Questa lettura richiede due avvertenze. La prima è che i coefficienti sono
confrontabili fra loro solo se le feature sono **standardizzate**, cioè portate
sulla stessa scala: un $w_j$ grande può riflettere semplicemente un'unità di
misura grande (se una distanza è espressa in chilometri invece che in metri, il
suo coefficiente è mille volte maggiore). La seconda è che la clausola «a
parità di tutte le altre» diventa fragile quando le feature sono correlate, e
la sua fragilità si può misurare. Per i minimi quadrati con rumore
omoschedastico di varianza $\sigma_\varepsilon^2$ (la varianza del rumore, da
non confondere con la sigmoide $\sigma$ della regressione logistica) vale
$\operatorname{Var}(\hat{\mathbf{w}}) =
\sigma_\varepsilon^2(\mathbf{X}^\top\mathbf{X})^{-1}$, e per la singola
componente

$$
\operatorname{Var}(\hat{w}_j) =
\frac{\sigma_\varepsilon^2}{\sum_i (x_{ij} - \bar{x}_j)^2}
\cdot \frac{1}{1 - R_j^2},
$$

dove $R_j^2$ è il coefficiente di determinazione della regressione di $x_j$
sulle altre feature. Il secondo fattore si chiama *variance inflation factor*.
Ad esempio, con $R_j^2 = 0{,}99$ la varianza del coefficiente è cento volte
quella che avrebbe con feature scorrelate; il segno stesso di $\hat{w}_j$ può
allora cambiare da un campione all'altro, mentre la predizione resta stabile,
perché i dati determinano bene la somma degli effetti ma non la loro
ripartizione. È l'effetto della multicollinearità, cioè della dipendenza quasi
lineare di una feature dalle altre, e rende preziose le regolarizzazioni Ridge
e Lasso della {doc}`sezione sull'overfitting
</MachineLearning/overfitting-validazione>`, che accettano una stima distorta
in cambio di una varianza minore.

Lipton {cite}`lipton2018mythos` precisa che cosa voglia dire «trasparente»
distinguendo tre livelli. Un modello è *simulabile* se una persona può
eseguirne a mente tutto il calcolo, *scomponibile* se ogni sua parte (un
coefficiente, una soglia) ha un'interpretazione, e *algoritmicamente
trasparente* se si capisce come l'addestramento giunge alla soluzione. Il primo
livello dipende dalla dimensione del modello e non dalla sua famiglia: una
regressione su migliaia di feature, una lista di regole troppo lunga per essere
seguita a mente o un albero profondo smettono di essere simulabili. Per questo
Lipton nega che i modelli lineari, le regole e gli alberi siano interpretabili
di per sé.

`````

I modelli lineari non sono gli unici modelli trasparenti. Gli alberi di
decisione, studiati nella {doc}`sezione su alberi e metodi ensemble
</MachineLearning/alberi-ensemble>`, sono l'altro esempio tipico di «scatola
bianca». Si parte dalla domanda in cima, che si chiama **radice** perché
l'albero si disegna capovolto, con le foglie in basso; a ogni risposta si
scende lungo un ramo, fino a un nodo finale che contiene la decisione e si
chiama **foglia**. Il percorso dalla radice alla foglia *è* la spiegazione.

```{figure} ../figures/alberi-di-decisione.svg
:name: fig-albero-percorso
:alt: "Un albero di decisione con la radice in alto. Ogni nodo porta una domanda su una singola caratteristica con una soglia: alla radice «reddito maggiore di 30 mila?», e sotto «età maggiore di 40?» e «rate in corso?». Dalla radice partono due rami, etichettati «sì» e «no», e scendendo si arriva a una delle quattro foglie colorate, che portano la decisione: approva, verifica, rifiuta, verifica."
:width: 90%

La spiegazione è il percorso. Per sapere perché un esempio ha ricevuto quella
risposta si parte dalla radice e si segue, a ogni nodo, il ramo che le sue
risposte scelgono: le domande incontrate scendendo sono poche, e si leggono una
per una.
```

La {numref}`fig-albero-percorso` mostra una forma di trasparenza diversa da
quella dei modelli lineari, e per certi aspetti più forte. Un modello lineare
spiega ogni esempio con tutti i pesi, che sono gli stessi per tutti; un albero
spiega *il singolo* esempio con le sole condizioni che lo riguardano, che si
possono verificare una per una.

Fra i modelli trasparenti che calcolano una somma, anziché porre domande a cui
si risponde sì o no, ci sono anche i **modelli additivi generalizzati**, che
estendono la regressione lineare sostituendo a ogni peso una curva. I due
aggettivi del nome descrivono il meccanismo: i modelli sono additivi perché la
risposta resta una somma di contributi, uno per colonna, che non si mescolano
fra loro; sono generalizzati perché lo stesso schema vale sia quando la
risposta è una quantità sia quando è una probabilità. Si indicano quasi sempre
con la sigla inglese **GAM** (*Generalized Additive Models*). Come si
costruiscono, e che cosa succede quando l'ipotesi di additività è falsa, lo
spiega la {doc}`sezione su spline e modelli additivi
</MachineLearning/curve-al-posto-di-rette>`; qui interessa l'altro aspetto:
perché si possono leggere.

`````{tab} Elementare

Nel modello lineare ogni caratteristica porta un cartellino fisso, come nella
ricevuta del prezzo di una casa: «$+2\,000$ € al metro quadro», sempre, dal
primo metro all'ultimo. Un GAM ammette invece che il prezzo del metro quadro
cambi man mano che la casa si allarga: i primi cinquanta metri valgono molto, i
successivi meno, e oltre una certa soglia quasi niente. Al posto di un numero
c'è quindi, per ogni caratteristica, una curva che si può guardare e discutere
(«ecco come cambia il prezzo al crescere dei metri quadri»). Quando la
risposta è una probabilità, come per il cliente che restituisce un prestito,
la somma delle curve passa poi per lo stesso ultimo passaggio della
regressione logistica, che la riporta fra zero e uno. La trasparenza resta
intatta, perché le curve non si mescolano fra loro: si legge una
caratteristica alla volta, come le voci di una ricevuta.

`````

`````{tab} Superiore

Un GAM ha la forma

$$
g\big(\mathbb{E}[y \mid \mathbf{x}]\big) = b + \sum_j f_j(x_j),
$$

dove ogni $f_j$ è una funzione liscia stimata dai dati (con spline o smoother)
e $g$ è la funzione di legame ereditata dai modelli lineari generalizzati:
l'identità in regressione, il logit in classificazione. L'aggettivo
«generalizzato» si deve alla funzione $g$, che rende il modello utilizzabile
anche quando la risposta non è continua: senza di essa la predizione sarebbe la
somma stessa, che può assumere qualunque valore reale, anche quando la quantità
da prevedere è una probabilità. Nel caso logit ogni $f_j$ si interpreta come
contributo alle *log-odds*, come il termine $w_j x_j$ della regressione
logistica, con la differenza che l'effetto di un'unità in più cambia lungo la
scala di $x_j$ anziché restare pari a $w_j$ {cite}`hastie1986generalized`. È
l'additività a conservare la leggibilità: poiché il modello non contiene
termini di interazione, ogni curva si può esaminare da sola.

`````

Un'altra famiglia di modelli trasparenti è quella dei **sistemi a regole**:
elenchi di condizioni del tipo «SE il reddito è sotto 20 000 E il contratto è a
termine ALLORA nega il prestito», che prendono le decisioni in un modo che si
può leggere riga per riga.

Le regole di un sistema di questo tipo si possono anche ricavare dai dati.
**RuleFit**, proposto da Jerome Friedman e Bogdan Popescu
{cite}`friedman2008predictive`, parte da un insieme di alberi già addestrato,
trasforma ogni percorso di ciascun albero in una regola del tipo «SE … E …», e
affida a un Lasso la scelta delle poche regole che servono, insieme a un
termine lineare per ogni colonna. Il Lasso è una regressione che penalizza il
valore assoluto di ogni coefficiente, e per questo ne porta molti esattamente a
zero: è la regolarizzazione L1 della {doc}`sezione sull'overfitting
</MachineLearning/overfitting-validazione>`.

`````{tab} Elementare

Una banca usa un modello composto da cinquanta alberi, che decide bene ma non
si lascia leggere: ogni risposta è la somma di cinquanta percorsi, uno per
albero, e nessuno riesce a seguirli tutti. Ogni strada che scende dalla cima di
un albero, però, corrisponde a una frase che si può leggere: «SE l'età è sopra
0,6 E il reddito è sotto 0,4». Qui età e reddito sono riportati su una scala da
0 a 1, dove 0 è il cliente più giovane (o più povero) e 1 il più anziano (o più
ricco). Contano anche le strade che si fermano a metà, a uno dei bivi
successivi al primo: sono frasi più corte, che riguardano più clienti. Da
cinquanta alberi si ottengono così centinaia di frasi, troppe perché qualcuno
le legga tutte.

Si costruisce allora un modello a punti, la cui risposta è il totale dei punti
(per la banca, quanto il cliente è rischioso). Per ogni frase vera per un
cliente si aggiungono i punti di quella frase, e per ogni colonna qualche punto
per ogni unità, come in una ricevuta. A decidere quanti punti dare a ciascuna
frase è la regola del Lasso. Ogni punto assegnato ha un costo, uguale per il
primo punto e per l'ultimo, e viene dato solo se migliora le risposte più di
quanto costa. Per questo una frase che aiuta poco non riceve nemmeno un punto,
e sparisce dall'elenco.

L'importanza di una frase dipende sia dai suoi punti sia dal numero di clienti
che riguarda. Una frase vera per tutti dà a tutti gli stessi punti, e non
distingue nessuno; una frase vera per un cliente su mille sposta la risposta di
un cliente soltanto.

Alla fine resta una ricevuta corta. Le frasi con più di una condizione, in
particolare, dicono cose che nessun termine su una sola colonna potrebbe dire,
come «l'età conta solo se il reddito è basso».

Il metodo ha però dei limiti. Poiché ogni punto ha un costo, il Lasso assegna
un po’ meno punti del giusto anche alle frasi che servono. Due frasi quasi
uguali, poi, si dividono i punti che spetterebbero a una sola. E se la regola
vera non scatta tutta in una volta ma cresce gradualmente, per imitarla servono
molte frasi, una per ogni gradino, e la ricevuta torna lunga. RuleFit, del
resto, non promette di superare gli alberi da cui nasce: promette di sostituire
con poche frasi le centinaia che servirebbero per leggere quegli alberi.

`````

`````{tab} Superiore

Il modello è

$$
F(\mathbf{x}) = a_0 + \sum_{k=1}^{K} a_k\, r_k(\mathbf{x}) + \sum_{j=1}^{d} b_j\, l_j(x_j),
\qquad
r_k(\mathbf{x}) = \prod_{m \in P_k} \mathbb{1}\big[x_{j_m} \in S_m\big],
$$

dove $K$ è il numero di regole estratte e ogni regola $r_k$ è il prodotto degli
indicatori delle condizioni lungo il percorso $P_k$ dalla radice a un nodo di
uno degli alberi; la condizione $m$ richiede che la colonna $x_{j_m}$ cada
nell'intervallo $S_m$. Si considerano tutti i nodi tranne la radice, non
soltanto le foglie, e quindi un albero con $t$ foglie fornisce $2(t-1)$ regole.
Il termine lineare $l_j$ della colonna $j$ (con $d$ il numero di colonne e
$b_j$ il suo coefficiente; qui l'intercetta è $a_0$, mentre nel modello lineare
e nel GAM era $b$) è la colonna *winsorizzata*, cioè con i valori oltre i
quantili $\beta$ e $1-\beta$ ($\beta \approx 0{,}025$) riportati a quei
quantili. Nella stima con la penalità la colonna entra riscalata, come
$0{,}4\,l_j/\mathrm{sd}(l_j)$, e il coefficiente $b_j$ si riporta poi all'unità
di $l_j$. Il valore $0{,}4$ è la deviazione standard media di una regola con
supporto uniforme ($\mathbb{E}\sqrt{s(1-s)} = \pi/8$ per $s \sim U(0,1)$), e
pone il termine lineare alla pari con un indicatore di fronte alla penalità. Le
regole, invece, si lasciano di proposito come sono. Ne segue che, a parità di
effetto sulle previsioni, una regola con supporto vicino a $0$ o a $1$, stimata
su pochi esempi, subisce una penalità maggiore, perché le serve un coefficiente
più grande.

L'insieme di alberi è generato con sottocampionamento e con un numero di foglie
casuale per ciascun albero, da un procedimento che gli autori chiamano ISLE e
di cui il gradient boosting è un caso particolare. I coefficienti si stimano
con una penalità L1,

$$
\min_{a, b}\ \sum_{i} \ell\big(y_i, F(\mathbf{x}_i)\big) + \lambda\Big(\sum_k |a_k| + \sum_j |b_j|\Big),
$$

dove $\ell$ è la perdita su una singola previsione e $\lambda$ si sceglie per
validazione incrociata. L'importanza di una regola con supporto $s_k$ (la
frazione di esempi su cui la regola è vera) è $|a_k|\sqrt{s_k(1 - s_k)}$, cioè
il coefficiente moltiplicato per la deviazione standard dell'indicatore;
l'importanza di un termine lineare è $|b_j|$ moltiplicato per la deviazione
standard di $l_j$.

Le regole con condizioni su due o più colonne rappresentano le interazioni fra
le colonne, e si leggono direttamente.

I limiti del metodo derivano dal Lasso e dalla base di funzioni. Il Lasso
restringe i coefficienti verso lo zero e, fra regole quasi collineari (o fra un
termine lineare e le regole a soglia sulla stessa colonna), ripartisce il peso
in modo instabile da un campione all'altro. La base, d'altra parte, è fatta di
gradini e di rette, e per approssimare una funzione vera liscia e curva servono
molte regole, cioè una lista lunga.

`````

Il programma costruisce dei dati in cui la risposta è la somma di una regola a
soglia su due colonne, che quando è vera aggiunge $3$, di una terza colonna che
contribuisce in proporzione, $2$ per unità, e di un rumore. Poi addestra un
{doc}`gradient boosting </MachineLearning/alberi-ensemble>`, una sequenza di
alberi costruiti uno dopo l'altro, ciascuno dei quali corregge gli errori dei
precedenti. Gli alberi sono cinquanta, tutti di due livelli (il lavoro
originale ne fa variare la grandezza). Dal boosting il programma estrae le
regole e ne affida la scelta al Lasso. Infine confronta sui dati di prova tre
modelli: la sola somma pesata delle colonne (la regressione lineare), il
boosting e RuleFit. Di ciascuno misura l’$R^2$, che vale $1$ per un modello che
indovina ogni risposta e $0$ per uno che risponde sempre con la media. Stampa
anche l’$R^2$ della regola vera, che è il valore massimo che, in media, il
rumore lascia raggiungere a qualunque modello.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.metrics import r2_score

rng = np.random.default_rng(0)
n, nomi = 3000, ["età", "reddito", "anzianità", "rate", "figli"]
X = rng.uniform(0, 1, size=(n, 5))
# la regola nascosta: un'interazione a soglia, più un effetto lineare
y = 3.0 * ((X[:, 0] > 0.6) & (X[:, 1] < 0.4)) + 2.0 * X[:, 2] + rng.normal(0, 0.3, n)
X_tr, X_te, y_tr, y_te = X[:2000], X[2000:], y[:2000], y[2000:]

foresta = GradientBoostingRegressor(n_estimators=50, max_depth=2, learning_rate=0.1,
                                    subsample=0.5, random_state=0).fit(X_tr, y_tr)

def regole(albero):
    """Ogni nodo che non è la radice è una regola: le condizioni del percorso."""
    t, trovate = albero.tree_, []
    def scendi(nodo, condizioni):
        if t.children_left[nodo] == -1:
            return
        # soglie arrotondate al centesimo e condizioni in ordine fisso:
        # la stessa regola trovata da alberi diversi diventa una sola
        j, s = t.feature[nodo], round(float(t.threshold[nodo]), 2)
        for figlio, segno in ((t.children_left[nodo], "<="), (t.children_right[nodo], ">")):
            nuove = condizioni + ((j, segno, s),)
            trovate.append(tuple(sorted(nuove)))
            scendi(figlio, nuove)
    scendi(0, ())
    return trovate

tutte = sorted({r for stima in foresta.estimators_[:, 0] for r in regole(stima)})
def vale(regola, X):
    ok = np.ones(len(X), bool)
    for j, segno, s in regola:
        ok &= (X[:, j] <= s) if segno == "<=" else (X[:, j] > s)
    return ok.astype(float)
# i termini lineari, riscalati come nel lavoro originale: 0,4 / deviazione standard
# (la winsorizzazione qui si omette: dati uniformi in [0, 1] non hanno code)
scala = 0.4 / X_tr.std(axis=0)
def colonne(A):
    return np.column_stack([vale(r, A) for r in tutte] + [A * scala])
R_tr, R_te = colonne(X_tr), colonne(X_te)
lasso = LassoCV(cv=5).fit(R_tr, y_tr)

# attivi i coefficienti non nulli; secondo il processore alcuni zeri escono
# come residui di arrotondamento dell'ordine di 1e-17, e non vanno contati
attive = np.flatnonzero(np.abs(lasso.coef_) > 1e-10)
print(f"regole candidate: {len(tutte)}, termini tenuti dal Lasso: {len(attive)}")
for nome, modello, A in [("lineare", LinearRegression().fit(X_tr, y_tr), X_te),
                         ("boosting", foresta, X_te),
                         ("RuleFit", lasso, R_te)]:
    print(f"R^2 sul test, {nome:8}: {r2_score(y_te, modello.predict(A)):.2f}")
# il tetto: la regola vera senza il rumore, che nessun modello può battere
vera = 3.0 * ((X_te[:, 0] > 0.6) & (X_te[:, 1] < 0.4)) + 2.0 * X_te[:, 2]
print(f"R^2 sul test, la regola vera: {r2_score(y_te, vera):.2f}")
testo = lambda r: " E ".join(f"{nomi[j]} {s_} {v:.2f}" for j, s_, v in r)
pesi = [(abs(lasso.coef_[k]) * R_tr[:, k].std(), k) for k in attive]
tot = sum(p for p, _ in pesi)
print(f"peso dei tre termini più importanti: {sum(p for p, _ in sorted(pesi, reverse=True)[:3]) / tot:.0%}")
for _, k in sorted(pesi, reverse=True)[:3]:
    if k < len(tutte):
        print(f"{lasso.coef_[k]:+.2f}  SE {testo(tutte[k])}")
    else:                                  # riportato all'unità della colonna
        j = k - len(tutte)
        print(f"{lasso.coef_[k] * scala[j]:+.2f}  per ogni unità di {nomi[j]}")
# l'anzianità non sta solo nel suo termine lineare: di quanto sale in tutto la
# previsione per un'unità in più (da 0,05 a 0,95, sui dati di prova)
alto, basso = X_te.copy(), X_te.copy()
alto[:, 2], basso[:, 2] = 0.95, 0.05
salto = lasso.predict(colonne(alto)) - lasso.predict(colonne(basso))
salita = salto.mean() / 0.9
sola = sum(1 for k in attive
           if k < len(tutte) and all(j == 2 for j, _, _ in tutte[k]))
print(f"regole sulla sola anzianità: {sola};",
      f"in tutto, per unità: {salita:+.2f}")
```

```text
regole candidate: 239, termini tenuti dal Lasso: 18
R^2 sul test, lineare : 0.47
R^2 sul test, boosting: 0.92
R^2 sul test, RuleFit : 0.95
R^2 sul test, la regola vera: 0.95
peso dei tre termini più importanti: 92%
+2.81  SE età > 0.60 E reddito <= 0.40
+1.64  per ogni unità di anzianità
+0.11  SE età > 0.59 E reddito <= 0.40
regole sulla sola anzianità: 10; in tutto, per unità: +1.94
```

Le regole candidate sono 239: i 300 percorsi dei cinquanta alberi, sei per
albero, meno quelli che coincidono una volta arrotondate le soglie al
centesimo. Fra queste regole e i cinque termini lineari il Lasso tiene diciotto
termini, e i primi tre portano più di nove decimi del peso. In testa c'è la
regola nascosta, «età sopra 0,6 E reddito sotto 0,4», con $2{,}81$ punti
contro i $3$ veri. Una parte dei punti mancanti va a una regola quasi identica,
con la soglia a $0{,}59$ invece che a $0{,}60$, che riceve $0{,}11$:
l'arrotondamento non l'ha fusa con la prima. Il resto va ad altre regole quasi
uguali, che ricevono quote più piccole, oppure si perde per effetto del Lasso
stesso, che penalizza ogni punto e quindi ne assegna un po’ meno del giusto.

Sull'anzianità si vede l'altro limite. Il suo termine lineare, cioè i punti per
ogni unità di anzianità, vale $1{,}64$ contro i $2$ veri, e in questo caso la
penalità del Lasso c'entra poco. Dieci piccole regole a soglia sulla sola
anzianità aggiungono ciascuna un gradino, e tutti i termini in cui compare
l'anzianità, insieme, fanno salire la previsione di $1{,}94$ per unità. Con un
altro campione la ripartizione fra gradini e retta cambierebbe, e con essa il
termine lineare.

RuleFit raggiunge il valore massimo che il rumore consente, lo stesso $R^2$
della regola vera, e supera il boosting da cui nasce. Ci riesce perché i dati
hanno la stessa forma del modello, una regola più una retta, mentre il boosting
può soltanto imitare la retta con dei gradini. Conta anche la taratura, e
parecchio: la penalità del Lasso è scelta con la validazione incrociata, mentre
i parametri del boosting sono fissati a mano. Sulle funzioni simulate del
lavoro originale RuleFit ha in media un vantaggio sugli insiemi di alberi,
boosting compreso, ma piccolo. Il modello lineare si ferma a $0{,}47$, perché
una regola a soglia su due colonne non è una somma di rette.

Si sente spesso dire che la trasparenza si ottiene a scapito dell'accuratezza.
In realtà dipende dai dati. Sulle tabelle le cui colonne hanno un significato,
il divario fra un modello trasparente ben costruito e una scatola nera è spesso
piccolo o nullo; su immagini, testi e suoni le reti profonde sono
nettamente più accurate. Resta da vedere come si costruisce, per una tabella, un
modello trasparente che regga il confronto con il modello che sulle tabelle
funziona meglio.

`````{tab} Elementare

Sulle tabelle il modello da battere è di solito il boosting: centinaia di
alberi costruiti uno dopo l'altro, ciascuno dei quali corregge gli errori dei
precedenti. Nessuno è in grado di leggerlo, ma lo si può costringere a lavorare
in un altro modo. A ogni iterazione si aggiunge un alberello minuscolo che
guarda una sola colonna, a turno: prima l'età, poi il reddito, poi la
pressione, e poi di nuovo da capo. Alla fine tutti gli alberelli dell'età si
sommano in un'unica curva, che dice quanto pesa l'età anno per anno, e lo
stesso si fa per ogni colonna. Si ottiene di nuovo una ricevuta, con una voce
per colonna, solo che al posto del cartellino fisso c'è una curva. A queste
voci se ne aggiungono poche altre a due colonne, per le coppie che contano
insieme, scelte con una prova rapida su tutte le coppie.

Con un modello di questo tipo Caruana e colleghi hanno riesaminato i pazienti
con la polmonite e l'asma. Nella ricevuta la voce dell'asma abbassava il
rischio, e lo si vedeva a colpo d'occhio; una volta individuata, la voce si è
potuta correggere a mano.

Ne segue un consiglio pratico: parti dal modello trasparente e misura la
differenza di accuratezza che ottieni passando a uno più complicato, invece di
darla per scontata. Se la differenza è minima, la chiarezza è un vantaggio
netto, soprattutto dove una decisione sbagliata ha conseguenze sulle persone.
Se invece la scatola nera è necessaria, gli strumenti che la interrogano
dall'esterno danno una stima di come si comporta, non la regola con cui decide.

`````

`````{tab} Superiore

Il presunto scambio fra accuratezza e chiarezza è stato messo in
discussione, in particolare da Cynthia Rudin {cite}`rudin2019stop`. Secondo
Rudin, su dati strutturati con feature dotate di significato il divario tra un
modello interpretabile ben progettato e una scatola nera è spesso trascurabile
o nullo. La ragione è che il vantaggio del *deep learning* si manifesta
soprattutto là dove serve apprendere le rappresentazioni da dati grezzi ad alta
dimensione (pixel, forme d'onda, token); sui dati tabellari le feature sono già
significative, e un modello additivo cattura spesso quasi tutta la struttura
utile restando ispezionabile.

Il gradient boosting con centinaia di alberi non rientra in questa categoria: è
anzi la scatola nera tipica dei dati tabellari. Diventa interpretabile se lo si
costringe alla forma additiva, addestrando per boosting un albero minuscolo
alla volta su una sola feature, a turno, e sommando gli alberi di ogni feature
in una curva $f_j$. È il GA²M di Lou e colleghi {cite}`lou2013accurate`, che a
$\sum_j f_j(x_j)$ aggiunge pochi termini a coppie $f_{jk}(x_j, x_k)$. Le coppie
si scelgono fra tutte quelle possibili con una graduatoria rapida (FAST), che
stima di quanto ciascuna, su una griglia grossolana, riduca l'errore residuo.
La libreria InterpretML distribuisce il modello con il nome di *Explainable
Boosting Machine* (EBM). Con un modello di questa famiglia Caruana e colleghi
hanno riesaminato il caso della polmonite e dell'asma
{cite}`caruana2015intelligible`: il contributo dell'asma si poteva osservare
direttamente, e correggere a mano.

Ne discende una gerarchia metodologica: si preferisce un modello
intrinsecamente interpretabile quando le prestazioni sono comparabili, e si
riservano gli strumenti *post-hoc* (l'importanza delle feature, il PDP e i
metodi delle {doc}`spiegazioni locali </Interpretabilita/spiegazioni-locali>`)
ai casi in cui la scatola nera è necessaria. Gli strumenti post-hoc spiegano il
modello *dall'esterno* e ne forniscono un'approssimazione, che non sostituisce
la trasparenza garantita dal progetto del modello.

`````

## L'importanza delle feature: quali colonne contano

Passiamo ora agli strumenti che interrogano un modello già addestrato, di
qualunque tipo sia. La prima domanda, e la più naturale, è da quali colonne
dipendano le sue risposte: vogliamo cioè una classifica delle feature, ordinate
secondo quanto contano nelle risposte del modello.

Spesso la classifica si calcola per eliminare qualche colonna: si
traccia una linea di soglia, e le colonne che restano sotto si tolgono dai
dati. Questo secondo passo si chiama **selezione delle feature** (*feature
selection*), e segue il primo così da vicino che spesso i due vengono confusi.

```{figure} ../figures/feature-selection.svg
:name: fig-feature-selection
:alt: "A sinistra un grafico a barre con il punteggio di otto feature, una barra per feature, e una riga orizzontale tratteggiata che fa da soglia: tre barre la superano, le altre cinque restano sotto. A destra restano solo le tre colonne che hanno superato la soglia, disegnate come tre rettangoli affiancati."
:width: 100%

I due passi affiancati. A sinistra si misura: una barra per colonna, e il
punteggio scritto sotto è uno dei tanti possibili. A destra si è deciso, e sono
rimaste tre colonne su otto.
```

I due passi che la {numref}`fig-feature-selection` mostra affiancati sono di
natura diversa. La classifica si ottiene da una misura, e il suo risultato si
accetta così com'è. La linea tratteggiata, invece, non è indicata da nessun
dato: la stabilisce una persona, e va giustificata con altre ragioni, come il
costo di raccogliere una colonna, un vincolo di leggibilità o una prova che il
modello ridotto non peggiora. Qui ci occupiamo soltanto della classifica.

Cominciamo dal modo più generale di costruirla, un metodo che non guarda dentro
il modello: lo tratta come una scatola nera, gli sottopone dei casi e ne
considera soltanto le risposte. Per questo funziona con qualunque modello.

### L'importanza per rimescolamento

Leo Breiman ha proposto questo metodo nel 2001 per le foreste casuali, e
Fisher, Rudin e Dominici lo hanno poi formalizzato per un modello qualsiasi.

`````{tab} Elementare

L'idea è molto semplice: [se una colonna conta, rovinarla deve far
crollare le risposte giuste]{.pt-matita}. Prendiamo un modello che prevede se
un cliente restituirà un prestito, e mettiamolo alla prova su 100 clienti che
non ha mai visto: indovina 90 volte su 100. Ora prendiamo una sola colonna, il
reddito, e ne rimescoliamo i valori fra i 100 clienti, così che ognuno si
ritrova il reddito di qualcun altro. Il resto della tabella è intatto, ma quella
colonna adesso contiene numeri che non hanno nessun legame con la persona: è
diventata rumore, cioè dati che non portano informazione. Riproviamo il
modello, che ora indovina solo 72 volte. Ha perso 18 punti *solo* perché gli
abbiamo scombinato il reddito, e questo vuol dire che si appoggiava molto a
quella colonna. Il calo, $90\% - 72\% = 18$ punti, è l'importanza del reddito.

Ripetiamo la stessa prova con una colonna che non ha nulla a che fare con il
prestito, il colore preferito: dopo il rimescolamento il modello continua a
indovinare 90 volte. Il calo è zero, e quindi anche l'importanza è zero. Poiché
il rimescolamento è casuale, lo si ripete qualche volta e si fa la media dei
cali, per non farsi ingannare da un mescolamento fortunato.

In matematica rimescolare i valori di una colonna si dice **permutarli**, e da
qui viene il nome con cui il metodo compare nelle librerie: *permutation
importance*.

In un caso il calo va letto con attenzione: quando la tabella contiene due
colonne gemelle, come il reddito dell'anno e lo stipendio del mese. Se il
modello ha diviso il peso fra le due, rimescolare il reddito lo danneggia poco,
perché lo stipendio resta al suo posto, e il calo è piccolo; se si è appoggiato
quasi soltanto al reddito, il calo del reddito resta grande, ed è quello dello
stipendio a essere quasi nullo. Un numero basso è corretto se la domanda è
quanto quel modello si appoggi alla colonna; inganna chi lo legge come la
quantità di informazione che la colonna porta, che può essere molta. È la
domanda se si voglia spiegare il modello o il mondo, che qui si ripresenta con
un numero. Il rimedio è rimescolare le due gemelle insieme, con lo stesso
mescolamento: il calo che ne risulta dice quanto valgono le due colonne prese
insieme, comunque il modello abbia diviso il lavoro fra loro.

Il difetto opposto nasce dal rimescolamento stesso, che crea clienti
impossibili, come un ventenne con la pensione di un ex dirigente. Su persone di
questo tipo, che non ha mai visto, il modello dà risposte inaffidabili: il calo
può aumentare, e la colonna sembra allora contare più di quanto conti davvero.

`````

`````{tab} Superiore

Formalizziamo il procedimento. Sia $f$ il modello addestrato e sia
$e_{\text{orig}} = \mathcal{L}(f, \mathcal{D})$ il suo errore (o l'opposto di
uno *score*: MSE in regressione, $1-\text{acc}$ in classificazione) su un
insieme di valutazione $\mathcal{D} = (\mathbf{X}, \mathbf{y})$. Per la
feature $j$ si costruisce $\mathbf{X}_{\pi_j}$, una copia di $\mathbf{X}$ in
cui i valori della sola colonna $j$ sono permutati casualmente fra le righe:
la permutazione rompe il legame tra $x_j$ e $y$, ma preserva la distribuzione
marginale della feature. Si misura poi
$e_{\pi_j} = \mathcal{L}(f, (\mathbf{X}_{\pi_j}, \mathbf{y}))$, e l'importanza
è il peggioramento

$$
\mathrm{FI}_j = \frac{1}{R}\sum_{r=1}^{R} e_{\pi_j}^{(r)} - e_{\text{orig}},
$$

media su $R$ permutazioni indipendenti (in `scikit-learn`, il parametro
`n_repeats`), dalle quali si ricava anche una deviazione standard. La misura è
stata introdotta da Breiman con le foreste casuali {cite}`breiman2001random` e
in seguito formalizzata da Fisher, Rudin e Dominici {cite}`fisher2019models`
con il nome di *model reliance* (nella loro variante si usa il rapporto
$e_{\pi_j}/e_{\text{orig}}$ anziché la differenza). È model-agnostic: richiede
soltanto il forward del modello e un insieme etichettato.

Servono due accortezze. La prima è che la misura va calcolata su dati held-out:
sul *training* indica quanto il modello si sia appoggiato a $x_j$ per
memorizzare, non quanto quella feature aiuti a generalizzare. La seconda
riguarda le feature correlate, che pongono due problemi distinti. Nel primo il
modello ha ripartito il peso fra due colonne gemelle: quella non permutata
conserva l'informazione, e l'importanza di ciascuna risulta *sottostimata*. Nel
secondo la permutazione crea combinazioni irrealistiche (un'altezza da adulto
con un peso da bambino), sulle quali il modello viene interrogato fuori dal
supporto dei dati, cioè dalla regione che i dati coprono; l'errore, così
gonfiato, può *sovrastimare* l'importanza delle feature coinvolte
{cite}`hooker2021unrestricted`. È la stessa patologia di estrapolazione che
affligge il *Partial Dependence Plot* (PDP).

I due problemi non si possono correggere insieme. Permutare $x_j$ *dentro*
gruppi di righe simili (la permutazione condizionata) elimina le combinazioni
irrealistiche, ma accentua la sottostima, perché a ciascuna delle due colonne
gemelle resta soltanto l'informazione che aggiunge all'altra. La sottostima è
un problema per chi chiede «quanta informazione porta *questa colonna*»; a chi
chiede «di che cosa ha bisogno *questo modello*» quel valore basso dà
la risposta corretta. Sono le due domande fra cui si sceglie quando si decide
se spiegare il modello o il mondo.

Il rimedio pratico alla sottostima è l'importanza *di gruppo*: si applica la
stessa permutazione delle righe a tutte le colonne di un gruppo correlato e si
legge l'importanza dell'insieme, che non dipende da come il modello abbia
ripartito il lavoro fra quelle colonne. Quanto all'incertezza, la deviazione
standard che accompagna $\mathrm{FI}_j$ misura la variabilità dovuta ai
rimescolamenti, non quella dovuta al campione di valutazione; per questo,
quando le righe di prova sono poche, sottostima l'incertezza vera.

`````

### Importanza da impurità (e la sua distorsione)

Esiste un secondo modo di costruire la classifica, che con gli alberi non
richiede alcun calcolo aggiuntivo.

Ogni taglio di un albero (in inglese *split*) è una domanda che contiene una
soglia, come «il reddito supera i 30 000?». L'albero sceglie la colonna e la
soglia che rendono più omogenei i due gruppi di esempi in cui il taglio divide
il nodo. Il grado di mescolanza delle risposte in un gruppo si chiama
**impurità**, e si misura con l'indice di Gini o con l'entropia, già
incontrati nella {doc}`sezione su alberi e metodi ensemble
</MachineLearning/alberi-ensemble>`: è massima quando nel gruppo ci sono
risposte di tutti i tipi, ed è zero quando sono tutte uguali. La diminuzione
d'impurità prodotta da un taglio è il merito che si attribuisce alla colonna su
cui il taglio è stato fatto. Una colonna con molti valori diversi offre
all'albero moltissime soglie fra cui scegliere, e quindi moltissime occasioni
di guadagnare merito.

L'albero registra quindi questi meriti già durante l'addestramento, e la
classifica si ottiene sommandoli. In una foresta casuale, come quella sugli
iris di {doc}`Aprire la scatola nera </Interpretabilita/overview>`, i meriti si
sommano su tutti gli alberi, che sono centinaia e crescono ciascuno su un
campione di righe estratto a caso (e, a seconda delle impostazioni, scegliendo
ogni taglio all'interno di un sottoinsieme di colonne estratto a caso). Questa
misura si indica di solito con la sigla inglese **MDI** (*mean decrease in
impurity*, cioè diminuzione media dell'impurità), e `scikit-learn` la
restituisce nell'attributo `feature_importances_`. Si ottiene in un istante,
perché a modello addestrato non resta niente da calcolare, ma il risultato va
letto con prudenza, per due ragioni.

`````{tab} Elementare

L'importanza da impurità premia le feature che l'albero *usa spesso* per
tagliare. Il problema è che una feature con molti valori diversi (un'età
precisa al giorno, un importo in centesimi) offre all'albero un'enorme quantità
di soglie fra cui scegliere, e fra così tante possibilità l'albero ne trova
quasi sempre una che, per puro caso, separa un po’ i dati. In questo modo la
feature accumula «meriti» anche quando non porta una vera informazione. Una
feature con pochi valori (sì/no, tre categorie), invece, parte svantaggiata,
perché ha poche soglie da provare.

Ne risulta che l’[importanza da impurità tende a gonfiare le feature
continue o con molte categorie e a sminuire quelle a pochi valori]{.pt-matita}.
È un difetto del metodo, e non del singolo insieme di dati. Lo mostrano
chiaramente due colonne di puro rumore aggiunte a una tabella di dati clinici,
una con molti valori e una con due soli: valgono zero tutte e due, ma questa
misura premia la prima sette volte più della seconda.

C'è poi un secondo difetto, di natura diversa. L'albero assegna questi meriti
mentre impara, cioè sugli stessi esempi da cui sta imparando. Su quegli esempi,
però, un taglio sembra sempre utile, anche quando l'albero ha soltanto imparato
a memoria una particolarità di quei dati che non si ripeterà altrove (in
questo caso si dice che il modello sovradatta). Il merito, comunque, resta
attribuito alla colonna. Il rimescolamento, che si può misurare su esempi che
il modello non ha mai visto, non soffre di questo problema: a una colonna
inutile assegna in media zero, anche se per le colonne con molti valori, che
gli alberi usano di più, il risultato oscilla di più da una prova all'altra.
Per questo, dovendo scegliere, ci si fida del rimescolamento.

`````

`````{tab} Superiore

Cominciamo dalla definizione. Nell'albero $t$ ogni nodo interno $v$ divide i
suoi $n_v$ esempi in un figlio sinistro $L$ e in uno destro $R$, con una
riduzione di impurità pesata
$\Delta i(v) = i(v) - \frac{n_L}{n_v}\,i(L) - \frac{n_R}{n_v}\,i(R)$, dove $i$
è l'indice di Gini o l'entropia in classificazione e la varianza in
regressione. L'importanza della feature $j$ nell'albero è la somma dei termini
$\frac{n_v}{n}\,\Delta i(v)$ sui nodi $v$ che tagliano su $j$, dove $n$ è il
numero di esempi alla radice. `scikit-learn` la normalizza in modo che sommi a
uno su tutte le feature dell'albero, e poi ne calcola la media sui $T$ alberi:

$$
\mathrm{MDI}_j = \frac{1}{T}\sum_{t=1}^{T}
\frac{\sum_{v \in t:\, j(v) = j} \frac{n_v}{n}\,\Delta i(v)}
     {\sum_{v \in t} \frac{n_v}{n}\,\Delta i(v)},
$$

dove $j(v)$ è la feature su cui taglia il nodo $v$ (in una foresta $n_v$ conta
gli esempi del campione bootstrap, ripetizioni comprese). Poiché $i$ è
concava, $\Delta i(v) \ge 0$ per ogni taglio, e la MDI non può quindi essere
negativa.

[La MDI è distorta verso le feature ad alta cardinalità e quelle
continue]{.pt-matita}, come hanno stabilito Strobl, Boulesteix, Zeileis e
Hothorn {cite}`strobl2007bias`, che individuano due cause distinte di questa
distorsione.

La prima causa è combinatoria: il numero di split candidati cresce con il
numero di valori distinti, e massimizzare la riduzione d'impurità su molti
tagli equivale a un problema di confronti multipli (anche una feature puramente
casuale ottiene, in valore atteso, un guadagno positivo per sovradattamento
locale, tanto più alto quanti più tagli ammette). La seconda causa è il
campionamento bootstrap con reimmissione, che è il default di
`RandomForestRegressor`: estrarre con ripetizione induce fra le feature e la
risposta associazioni che nella popolazione non esistono, e l'effetto è tanto
più marcato quanti più valori ha la feature. A queste due cause se ne aggiunge
un'altra, indipendente da entrambe, che la stessa documentazione di
`scikit-learn` ricorda: `feature_importances_` è calcolata sul *training set*,
e quindi ogni colonna su cui gli alberi hanno tagliato accumula merito anche
quando quel taglio era sovradattamento.

Rispetto alla permutation importance, la MDI ha due svantaggi: è legata alla
struttura interna del modello, e vale quindi solo per gli alberi, ed è misurata
sui dati di addestramento. La permutazione, calcolata su un *hold-out*, è
model-agnostic e riflette la capacità di generalizzare; è la stima che la
sezione sugli alberi e sugli ensemble raccomandava già di preferire.

Nemmeno la permutazione, però, esce indenne dal lavoro di Strobl e colleghi. Se
la si calcola come nelle foreste di Breiman, sugli esempi rimasti fuori dal
campione bootstrap di ciascun albero, sulle colonne inutili ha media vicina a
zero, come deve. La sua dispersione, invece, cresce con il numero di valori
distinti, perché gli alberi usano di più quelle colonne: in una singola prova
una colonna con molti valori può risultare sovrastimata o sottostimata per puro
caso. La soluzione completa degli autori prevede alberi a selezione non
distorta *insieme a* un sottocampionamento senza reimmissione.

Su un campione di prova indipendente, poi, una colonna di puro rumore,
indipendente dalla risposta e dalle altre colonne, ha importanza attesa
esattamente nulla per qualunque modello fissato, comunque gli alberi l'abbiano
usata. Rimescolarla, infatti, non cambia la distribuzione congiunta dei dati, e
in media non può quindi cambiare l'errore. Entrambe le misure, infine, sono
misure di importanza globale: dicono quanto una feature conta *in media su
tutto il dataset*, non per la singola predizione.

`````

## Come agisce una feature, non solo quanto

Sapere *quanto* una feature conta non dice *come* agisce. Il prezzo sale o
scende con i metri quadri? Ogni metro in più vale quanto il precedente, oppure
dopo i primi cento non conta più niente? La prima domanda riguarda il segno
dell'effetto, la seconda la sua forma, e per rispondere a entrambe bisogna
disegnare una curva, con i valori della colonna sull'asse orizzontale e la
risposta del modello sull'asse verticale. Tre strumenti permettono di disegnare
questa curva in modi diversi, e sono tutti noti con la sigla inglese.

`````{tab} Elementare

Il primo strumento si chiama **PDP** (*Partial Dependence Plot*), e funziona
come una domanda rivolta a tutta la popolazione: «e se aveste tutti
quarant'anni?». In pratica si prende l'elenco dei clienti, si assegna a tutti
la stessa età, quaranta anni, lasciando invariato tutto il resto, si chiedono
al modello le risposte e se ne calcola la media. Poi si ripete l'operazione con
41 anni, con 42, e così via. Unendo i punti si ottiene una curva, che
rappresenta l'effetto medio dell'età.

Questo strumento ha però un limite, perché la media può nascondere
comportamenti opposti. Se l'età fa salire la risposta per metà dei clienti e
scendere per l'altra metà, la curva media resta piatta e ti fa credere che
l'età non conti. Il rimedio è la curva **ICE** (*Individual Conditional
Expectation*): invece della sola media, disegni *una curva per ogni cliente*.
Un fascio di curve che vanno in direzioni diverse mostra subito che l'effetto
non è lo stesso per tutti.

Il PDP ha anche un secondo limite, più insidioso, per il quale serve uno
strumento diverso. Assegnare a tutti la stessa età va bene finché l'età non è
legata ad altre colonne; ma se due colonne variano sempre insieme, come
l'altezza e il peso, cambiarne una sola crea persone che non esistono: qualcuno
alto due metri e pesante cinquanta chili. Il modello non ha mai visto persone
del genere, e le sue risposte sono inaffidabili: la curva che si ottiene è la
media di molte risposte di questo tipo.

Il rimedio si chiama **ALE** (*Accumulated Local Effects*, effetti
locali accumulati), e il nome descrive il metodo. Non si interroga più tutta la
popolazione: si divide la colonna in fasce sottili (i quarantenni, i
quarantunenni, e così via) e dentro ciascuna fascia si considerano soltanto le
persone che vi appartengono. Per quelle persone, e solo per loro, si interroga
il modello due volte, una con l'età portata all'estremo inferiore della fascia
e una con l'età portata all'estremo superiore. La differenza fra le due
risposte, in media su quelle persone, dice quanto conta un anno in più *per chi
ha proprio quell'età*: è uno scalino della curva. In questo modo non si
inventa nessuno, perché a un quarantenne si chiede di avere quarantun anni, non
cinquanta.

Poi gli scalini si sommano uno dopo l'altro, dal primo all'ultimo, ed è questo
il significato di «accumulati»: il primo parte da zero, il secondo si appoggia
sul primo, e la scaletta che si ottiene è la curva. L'ALE si preferisce al PDP
quando le colonne variano insieme. La scaletta dell'età, però, descrive l'età
da sola: se l'età conta in un modo per chi guadagna poco e in un altro per chi
guadagna molto, per vederlo serve una scaletta costruita su due colonne
insieme.

`````

`````{tab} Superiore

Per la feature $j$, la **partial dependence** è il valore atteso della
predizione rispetto alla distribuzione marginale delle altre feature
$\mathbf{X}_{-j}$, stimato sul dataset come

$$
\mathrm{PD}_j(v) = \frac{1}{m}\sum_{i=1}^{m} f\!\big(v,\, \mathbf{x}_{-j}^{(i)}\big),
$$

dove si fissa $x_j = v$ e si calcola la media delle predizioni su tutti gli
esempi {cite}`friedman2001greedy`. La curva **ICE** è la stessa quantità
*prima* della media: $f(v, \mathbf{x}_{-j}^{(i)})$ per il singolo esempio
$i$ {cite}`goldstein2015peeking`. Il PDP è dunque la media verticale del fascio
di curve ICE; quando le curve ICE si aprono a ventaglio, un effetto medio piatto
maschera interazioni o eterogeneità.

Il difetto fondamentale del PDP è l’estrapolazione in presenza di feature
correlate. Fissare $x_j = v$ mantenendo i valori reali di $\mathbf{X}_{-j}$
genera punti $(v, \mathbf{x}_{-j}^{(i)})$ implausibili (altezza 2 m con peso
50 kg), sui quali il modello viene interrogato fuori dal supporto dei dati, e
le curve che ne risultano sono fuorvianti. L’**Accumulated Local Effects**
(ALE) di Apley e Zhu {cite}`apley2020visualizing` corregge questo difetto:
invece di marginalizzare su tutta la distribuzione, calcola la media delle
*differenze* di predizione entro piccoli intervalli di $x_j$, usando la
distribuzione condizionata e restando così nelle regioni densamente popolate.

Si divide la scala di $x_j$ in intervalli di estremi
$z_{0,j} < z_{1,j} < \dots < z_{H,j}$, di solito ai quantili, così che ciascun
intervallo contenga lo stesso numero di esempi, e si indica con $N_j(h)$
l'insieme degli esempi con $x_j$ nell'intervallo $h$. Lo stimatore non
centrato è allora

$$
\tilde{f}_{j,\text{ALE}}(v) = \sum_{h=1}^{h_j(v)} \frac{1}{|N_j(h)|}
\sum_{i \in N_j(h)} \Big[ f\big(z_{h,j},\, \mathbf{x}_{-j}^{(i)}\big) -
f\big(z_{h-1,j},\, \mathbf{x}_{-j}^{(i)}\big) \Big],
$$

dove $h_j(v)$ è l'intervallo che contiene $v$. Alla curva si sottrae poi la sua
media sugli esempi, in modo che l'effetto medio sia nullo.

La protezione dall'estrapolazione sta nel fatto che ogni esempio viene spostato
soltanto fino ai bordi del proprio intervallo, mai fino a un valore lontano. Il
limite del metodo è che la curva dipende dal numero di intervalli e, quando gli
esempi per intervallo sono pochi, diventa rumorosa. L'ALE è la scelta da
preferire quando le feature sono marcatamente correlate, e richiede anche meno
calcoli: PDP e ICE su una griglia di $G$ valori interrogano il modello $G\,m$
volte, l'ALE $2m$ volte, perché ogni esempio viene portato soltanto ai due
estremi del suo intervallo.

La curva ALE di primo ordine, però, descrive soltanto l'effetto principale di
$x_j$; per le interazioni con un'altra feature servono gli effetti di secondo
ordine, che gli stessi autori definiscono su coppie di feature. Fra PDP e ALE,
infine, nessuno dei due è il metodo giusto in assoluto: la scelta ripropone la
domanda se si voglia spiegare il modello o il mondo. Il PDP marginale risponde
a «che cosa farebbe *questo modello* se gli riscrivessi una colonna», l'ALE
condizionato a «come si comporta la predizione lungo i dati reali».

`````

## In pratica: rimescolamento contro impurità

Torniamo alle due classifiche, per rimescolamento e da impurità, e
confrontiamole su dati reali. PDP, ICE e ALE rispondevano alla domanda su come
agisce una colonna; ora la domanda è di nuovo quanto conta, e si verifica quale
dei due modi di misurarlo sia affidabile. Useremo un insieme di dati studiato
da decenni, distribuito insieme alla libreria `scikit-learn` con il nome
`diabetes`. È una tabella di 442 righe, una per paziente diabetico, con dieci
colonne di misure cliniche: l'età, il sesso, l'indice di massa corporea
(`bmi`), la pressione (`bp`) e sei valori del sangue, indicati con le sigle da
`s1` a `s6`. In ogni riga la grandezza da prevedere è quanto la malattia sarà
progredita dopo un anno. La colonna che la contiene si chiama **target**, e il
modello non la riceve in ingresso.

Dividiamo i 442 pazienti in due insiemi: un insieme di addestramento, circa il
70% (309 righe), su cui il modello impara, e un insieme di prova, o *test*, con
il restante 30% (133 righe), che il modello vede solo alla fine e che contiene
casi mai incontrati. Da questa distinzione dipende metà di ciò che
l'esperimento mostra.

L'esperimento si regge su un accorgimento: aggiungiamo alla tabella due
colonne inventate, riempite di numeri estratti a caso e senza alcun rapporto
con la malattia. La prima è continua (numeri con la virgola, tutti diversi fra
loro), la seconda è binaria (soltanto 0 o 1). Sappiamo per costruzione che non
valgono niente, tutte e due allo stesso modo, ed è per questo che servono: sono
il termine di confronto con cui leggere i risultati delle due misure. Su questa
tabella a dodici colonne addestriamo una foresta casuale, e poi chiediamo a
entrambe le tecniche quali colonne contino. Il programma stampa le dodici
colonne ordinate per importanza da impurità, con accanto l'importanza per
rimescolamento.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

dati = load_diabetes()
X, y, nomi = dati.data, dati.target, list(dati.feature_names)

# Due colonne di puro rumore, scorrelate dal target: una continua e una binaria.
# Non valgono niente ne l'una ne l'altra: servono da metro per le due misure.
rng = np.random.default_rng(0)
X = np.column_stack([X, rng.normal(size=len(y)), rng.integers(0, 2, size=len(y))])
nomi += ["rumore_cont", "rumore_bin"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

rf = RandomForestRegressor(n_estimators=300, random_state=0)
rf.fit(X_tr, y_tr)
print("R^2 sul test:", round(rf.score(X_te, y_te), 3))  # -> 0.315

# Importanza da permutazione, misurata sul TEST (10 mescolamenti per feature)
pi = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=0)

print("feature      (impurita)   perm-import   valori distinti")
for i in np.argsort(rf.feature_importances_)[::-1]:   # dalla piu alta per la MDI
    print(f"{nomi[i]:>11}   {rf.feature_importances_[i]:.4f}      "
          f"{pi.importances_mean[i]:+.3f} +/- {pi.importances_std[i]:.3f}"
          f"   {len(np.unique(X_tr[:, i])):5d}")
```

```text
R^2 sul test: 0.315
feature      (impurita)   perm-import   valori distinti
        bmi   0.2972      +0.179 +/- 0.023     140
         s5   0.2959      +0.188 +/- 0.065     156
         bp   0.0914      +0.035 +/- 0.012      87
         s3   0.0584      -0.015 +/- 0.015      59
         s6   0.0506      -0.001 +/- 0.008      56
rumore_cont   0.0467      +0.004 +/- 0.012     309
         s2   0.0420      +0.002 +/- 0.009     238
        age   0.0411      +0.005 +/- 0.011      57
         s1   0.0374      +0.002 +/- 0.007     127
         s4   0.0253      -0.009 +/- 0.008      53
        sex   0.0075      +0.004 +/- 0.002       2
 rumore_bin   0.0065      -0.002 +/- 0.002       2
```

Prima di leggere la classifica, esaminiamo uno alla volta i tre numeri che la
compongono.

Il primo è l’$R^2$ del modello sui dati di prova, già incontrato con RuleFit:
vale $1$ per un modello che indovina la progressione di ogni paziente, $0$ per
uno che risponde sempre con la media, e scende sotto zero per uno che fa peggio
della media. Il nostro modello ottiene $0{,}315$, cioè spiega circa un terzo
della variabilità della progressione. Il numero va tenuto a mente, perché
l'importanza che stiamo per leggere descrive *questo* modello, che non è molto
accurato, e non la verità clinica.

Il secondo numero, nella colonna dell'impurità, è il merito accumulato dai
tagli. Il merito totale è ripartito fra tutte le colonne come le fette di una
torta: i dodici numeri sommano a 1, e si leggono perciò come frazioni del
merito totale.

Il terzo numero, nella colonna del rimescolamento, è il calo del primo,
l’$R^2$, quando la colonna viene rimescolata. Le due colonne di numeri, dunque,
non sono nella stessa unità di misura: la prima è una fetta di torta, la
seconda è un danno misurato in $R^2$ perduto. Il «$\pm$» accanto al danno dice
quanto questo varia fra un rimescolamento e l'altro dei dieci eseguiti (nella
stampa del programma il «più o meno» compare come `+/-`).

Letti i tre numeri, si vede che le due misure concordano sull'essenziale: `bmi`
e `s5` (un valore del sangue legato ai grassi che vi circolano) sono le colonne
più importanti, `bp` viene subito dopo, e il resto conta poco. Emergono però
anche le differenze attese, che le due colonne inventate permettono di
misurare.

La prima differenza riguarda il segno. Diverse colonne hanno un'importanza per
rimescolamento lievemente negativa (`s3`, `s4`, `s6` e il rumore binario):
rimescolarle *migliora* di pochissimo le risposte. Non c'è nessun paradosso:
sono numeri dell'ordine del centesimo, e quel poco dipende da quali 133 righe
sono finite nell'insieme di prova, tanto che con un'altra estrazione lo stesso
`s3` può risultare positivo. Questi valori vanno letti come «a questo modello
quella colonna non serviva», magari perché un'altra porta la stessa
informazione. La misura da impurità non può dirlo, perché non scende mai sotto
zero: con i criteri che gli alberi usano nessun taglio può aumentare
l'impurità, per cui nessun taglio attribuisce un merito negativo.

La seconda differenza è la distorsione, che qui diventa visibile. La colonna
`rumore_cont` riceve un'importanza da impurità di $0{,}0467$, superiore a
quella di `s2`, `age`, `s1` e `s4`, che sono indicatori clinici veri. La
colonna `rumore_bin`, altrettanto inutile, riceve $0{,}0065$: fra due colonne
che valgono entrambe esattamente zero c'è un fattore $7{,}2$. Ciò che le
distingue sta nell'ultima colonna della tabella, quella dei valori distinti:
nelle 309 righe su cui gli alberi sono cresciuti, la prima ne ha 309, un valore
diverso per ogni riga, e la seconda due. È la distorsione verso le colonne con
molti valori, misurata invece che soltanto affermata.

Sulle stesse due colonne inventate il rimescolamento dà invece $+0{,}004$ e
$-0{,}002$: zero per entrambe, come deve essere. Il numero di valori non
lo inganna, perché il rimescolamento non guarda le soglie ma soltanto se il
modello peggiora. I molti valori si vedono semmai nell'oscillazione:
$\pm 0{,}012$ per la colonna continua, che gli alberi usano di più, contro
$\pm 0{,}002$ per quella binaria.

La riga di `sex` va invece letta con prudenza. È una colonna vera, non
inventata da noi, e la sua importanza da impurità si ferma a $0{,}0075$, cioè
al livello del rumore binario: si sarebbe tentati di concludere che a
penalizzarla sia il fatto di avere soltanto due valori. Può darsi, ma la
tabella non lo dimostra. Anche il rimescolamento le assegna un valore quasi
nullo, e quindi il sesso potrebbe semplicemente contare poco per *questo*
modello: le due spiegazioni producono lo stesso numero. È per questo che
servono le colonne inventate: di queste sappiamo in partenza che non valgono
niente, e ogni merito che ricevono è perciò distorsione.

Resta da spiegare perché `s3` e `s6` ricevano un'importanza da impurità non
trascurabile (circa $0{,}05$), benché il rimescolamento assegni loro un valore
quasi nullo. In questo caso i due difetti della misura agiscono insieme, dentro
lo stesso numero. Il primo è la distorsione verso le colonne con molti valori
distinti. Nelle 309 righe di addestramento `s3` e `s6` hanno 59 e 56 valori
distinti, molti meno del rumore continuo ma moltissimi di più di `sex`, che ne
ha due. Tante soglie fra cui scegliere bastano perché anche una colonna debole
guadagni un po’ di merito. Il secondo è che i meriti sono attribuiti sulle
stesse 309 righe da cui gli alberi hanno imparato: su quelle righe un taglio su
`s3` sembrava utile, mentre sulle 133 righe di prova non serve più. I due
meccanismi sono diversi, ma si sommano in un unico numero, che non dice quanto
ne spetti a ciascuno; per questo la colonna dell'impurità non va letta come una
classifica.

## Spiegare con gli esempi: prototipi e critiche

Le spiegazioni basate sulle colonne dicono quali colonne contano e come
agiscono. Un insieme di dati si può spiegare anche con degli esempi, come fa
chi, per far capire che cosa contiene un archivio, ne mostra pochi pezzi scelti
bene. Sono i **prototipi**, pochi casi che rappresentano bene l'insieme dei
dati, accompagnati da alcune **critiche**, cioè i casi che i prototipi
rappresentano male. Il metodo MMD-critic di Kim, Khanna e Koyejo
{cite}`kim2016examples` sceglie gli uni e le altre con la *maximum mean
discrepancy* (MMD), un numero che misura quanto due raccolte di punti siano
distribuite in modo diverso, e che vale zero quando sono distribuite allo
stesso modo. È la stessa misura con cui il {doc}`monitoraggio della deriva
</MLOps/monitoring-e-drift>` confronta la finestra di riferimento con quella
corrente; qui le due raccolte sono i dati e i soli prototipi.

Rispetto a un modello, prototipi e critiche si possono usare in due modi. I
prototipi possono diventare essi stessi un classificatore, che risponde con il
prototipo più vicino e spiega la risposta mostrandolo; oppure si osservano le
risposte di una scatola nera sui prototipi e sulle critiche, dove le lacune dei
dati diventano visibili.

`````{tab} Elementare

Chi deve capire in fretta che cosa contiene un archivio di diecimila foto di
animali non vuole le medie dei pixel, vuole dieci foto scelte bene. Le dieci
foto devono stare dove le foto sono tante, e distribuirsi come l'archivio: se
metà dell'archivio sono cani, metà delle foto scelte devono essere cani.

Per misurare quanto la selezione somigli all'archivio si dispongono le foto su
un grande tavolo, mettendo vicine quelle che si somigliano. Poi si passa in
rassegna ogni zona del tavolo, e in ciascuna si confronta la quota di foto
dell'archivio che le stanno vicine con la quota di foto della selezione (se
attorno a una zona sta il 30% dell'archivio, lì dovrebbero cadere tre delle
dieci foto scelte). La differenza fra le due quote, elevata al quadrato e
sommata su tutte le zone, è la MMD al quadrato, che vale zero solo se le due
raccolte sono distribuite sul tavolo allo stesso modo.

Tutto dipende da come si definisce «vicino». Con una definizione troppo larga
ogni foto è vicina a ogni altra, e dieci foto qualunque sembrano rappresentare
tutto l'archivio; con una troppo stretta ogni foto è un caso a sé, e dieci foto
non bastano mai.

Le foto si scelgono una alla volta, prendendo ogni volta quella che abbassa di
più la differenza. È un procedimento rapido, ma non garantisce di trovare la
selezione migliore. Gli autori del metodo dichiarano una garanzia più debole,
cioè che la selezione trovata valga almeno una certa frazione della migliore.
Questa garanzia, però, vale solo con un «vicino» così stretto che ogni foto è
un caso a sé, e in quella situazione è inutile, perché tutte le selezioni di
dieci foto si equivalgono. Con una definizione di «vicino» utile non c'è
nessuna garanzia, e si sceglie in questo modo perché in pratica funziona.

Poi si cercano le critiche. La stessa differenza, presa zona per zona e senza
elevarla al quadrato, dice dove l'archivio ha più foto di quante la selezione
ne lasci immaginare. Si chiama **funzione testimone**, perché testimonia, punto
per punto, dove le due raccolte differiscono, e le critiche sono le foto in cui
è più alta. Un piccolo gruppo di animali rari, poniamo duecento foto su
diecimila, può restare senza nessuna delle dieci foto scelte: ogni foto scelta
ne rappresenta in media un migliaio, e a ogni passo una foto in più fra i cani
abbassa la differenza più di una foto fra i rari. È lì che cadono
le critiche. Mostrare soltanto i prototipi darebbe un'idea troppo pulita
dell'archivio, mentre le critiche dicono dove la sintesi tace.

Le critiche, poi, devono essere diverse fra loro, perché tre foto dello
stesso animale raro direbbero tre volte la stessa cosa. Si guarda anche la
situazione opposta: le zone in cui la selezione promette più foto di
quante l'archivio ne contenga.

`````

`````{tab} Superiore

Siano $X = \{\mathbf{x}_1, \dots, \mathbf{x}_n\}$ i dati in $\mathbb{R}^d$,
$Z$ un insieme di prototipi scelti fra essi e $k$ il nucleo gaussiano di
larghezza $\sigma$ (qui una larghezza, non la sigmoide),
$k(\mathbf{x}, \mathbf{x}') =
\exp\big(-\lVert\mathbf{x} - \mathbf{x}'\rVert^2 / (2\sigma^2)\big)$. La stima
della MMD al quadrato fra la distribuzione empirica dei dati e quella dei
prototipi è

$$
\mathrm{MMD}^2(X, Z) = \frac{1}{|Z|^2}\sum_{\mathbf{z}, \mathbf{z}' \in Z} k(\mathbf{z}, \mathbf{z}')
- \frac{2}{|Z|\,n}\sum_{\mathbf{z} \in Z}\sum_{i} k(\mathbf{z}, \mathbf{x}_i)
+ \frac{1}{n^2}\sum_{i,j} k(\mathbf{x}_i, \mathbf{x}_j).
$$

Con il nucleo gaussiano questa quantità è, a meno del fattore
$(2\pi\sigma^2)^{d/2}$, l'integrale del quadrato della differenza fra le due
distribuzioni lisciate con una gaussiana di larghezza $\sigma/\sqrt{2}$, e si
annulla solo quando le due distribuzioni coincidono, perché il nucleo
gaussiano è caratteristico.

I prototipi si scelgono in modo avido: a ogni passo si aggiunge il candidato
che abbassa di più $\mathrm{MMD}^2$, cioè che alza di più $J(Z)$, definita
come l'opposto di $\mathrm{MMD}^2$ privato del termine fra i soli dati, che non
dipende dalla scelta. Gli autori enunciano che $J$ è monotona e submodulare se
la matrice del nucleo ha diagonale costante $k^*$ e termini fuori diagonale
compresi fra $0$ e $k^*/(n^3 + 2n^2 - 2n - 3)$. Ne ricavano, con il risultato
classico sulle funzioni submodulari {cite}`nemhauser1978analysis`, che la
scelta avida raggiungerebbe almeno $1 - 1/e \approx 0{,}63$ del valore ottimo
di $J$ fra gli insiemi della stessa cardinalità.

Quella condizione, però, rende il nucleo quasi uguale all'identità: con un
nucleo gaussiano richiede una larghezza inferiore alla distanza fra i due
punti più vicini divisa per circa $\sqrt{2\ln n^3}$. In questo regime
$J(Z) = k^*\,(2/n - 1/|Z|)$ a meno di $O(k^*
n^{-3})$, per qualunque $Z$. Gli insiemi della stessa cardinalità si
equivalgono quindi tutti, e per $|Z| < n/2$ il valore è negativo,
sotto $J(\emptyset) = 0$: la monotonia viene meno già al primo passo, e
un rapporto fra due valori negativi non garantisce nulla. Nell'uso, perciò, la
scelta avida è un'euristica senza garanzia, che gli autori giustificano con il
buon comportamento pratico degli algoritmi avidi sui problemi submodulari.

Le critiche si ricavano dalla **funzione testimone**,

$$
\psi(\mathbf{x}) = \frac{1}{n}\sum_{i} k(\mathbf{x}, \mathbf{x}_i)
- \frac{1}{|Z|}\sum_{\mathbf{z} \in Z} k(\mathbf{x}, \mathbf{z}),
$$

che è positiva dove i dati sono più densi di quanto i prototipi indichino, e
negativa dove i prototipi li sovrarappresentano; la sua media sui dati meno la
sua media sui prototipi è di nuovo $\mathrm{MMD}^2$. La $\mathrm{MMD}$ chiede
ai prototipi di riprodurre le proporzioni dei dati, non di coprirne lo spazio.
Un gruppo piccolo può quindi restare senza prototipi, perché ogni prototipo
aggiunto dove la massa è grande abbassa $\mathrm{MMD}^2$ di più (un clustering
che minimizza le distanze, come il $k$-means, tende ad assegnare un centro
anche a un gruppo lontano), e in quel gruppo $\psi$ è positiva e grande.

Il lavoro originale sceglie un insieme di critiche $C$ che massimizza
$\sum_{\mathbf{x} \in C} |\psi(\mathbf{x})|$ più il log-determinante del nucleo
ristretto a $C$, un termine che premia le critiche diverse fra loro. I due
termini si sommano senza un coefficiente di peso, e anche questa scelta è
avida.

Il calcolo della matrice del nucleo richiede $O(n^2)$ valutazioni, e la
larghezza del nucleo determina tutto: se è troppo larga ogni insieme sembra
rappresentativo, se è troppo stretta nessuno lo è. Negli esperimenti degli
autori il parametro del nucleo si sceglie con la validazione incrociata del
classificatore al prototipo più vicino.

`````

Il programma applica il metodo a un esempio piccolo: punti su un piano, divisi
in due gruppi grandi di duecento punti ciascuno e in un gruppo raro di venti.
La vicinanza si misura con una funzione a campana: due punti coincidenti hanno
somiglianza $1$, e la somiglianza cala rapidamente man mano che i punti si
allontanano (è il nucleo gaussiano, con larghezza $\sigma = 1$). Il programma
sceglie dieci prototipi uno alla volta, prendendo ogni volta il punto che
abbassa di più la differenza; questa scelta si dice *avida*, perché prende
subito l'opzione migliore senza considerare i passi successivi. Poi cerca le
critiche in due modi. Prima prende i tre punti in cui la funzione testimone è
più alta, cioè dove i dati superano di più i prototipi; poi procede come il
metodo originale, che considera anche la situazione opposta (dove i prototipi
promettono più punti di quanti ce ne siano) e vuole le critiche diverse fra
loro.

```python
import numpy as np

rng = np.random.default_rng(0)
# due gruppi grandi e un gruppetto raro, che una sintesi per medie rischia di perdere
grande_a = rng.normal([0, 0], 0.5, size=(200, 2))
grande_b = rng.normal([4, 0], 0.5, size=(200, 2))
raro = rng.normal([2, 3], 0.3, size=(20, 2))
X = np.vstack([grande_a, grande_b, raro])
gruppo = np.array(["a"] * 200 + ["b"] * 200 + ["raro"] * 20)

def nucleo(A, B, larghezza=1.0):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * larghezza ** 2))

K = nucleo(X, X)
media_dati = K.mean(axis=1)                  # quanto ogni punto somiglia ai dati, in media

def mmd2(scelti):
    """MMD al quadrato fra i dati e i soli prototipi scelti (a meno della costante dei dati)."""
    S = np.array(scelti)
    return K[np.ix_(S, S)].mean() - 2 * media_dati[S].mean()

prototipi = []
for _ in range(10):                          # scelta avida: il prototipo che abbassa di più l'MMD
    candidati = [i for i in range(len(X)) if i not in prototipi]
    prototipi.append(min(candidati, key=lambda i: mmd2(prototipi + [i])))
print("prototipi per gruppo:", {g: int((gruppo[prototipi] == g).sum()) for g in ("a", "b", "raro")})

# la funzione testimone: dove i dati sono più fitti dei prototipi (positiva) o meno (negativa)
testimone = media_dati - K[:, prototipi].mean(axis=1)
critiche = np.argsort(-testimone)[:3]         # dove i dati sono più fitti di quanto i prototipi dicano
print("critiche:", [str(gruppo[i]) for i in critiche])
print(f"testimone più alta, nel gruppo raro {testimone[gruppo == 'raro'].max():.3f},"
      f" fuori {testimone[gruppo != 'raro'].max():.3f}")
distanza = max(np.linalg.norm(X[i] - X[j]) for i in critiche for j in critiche)
print(f"distanza massima fra le tre critiche: {distanza:.2f}")
vicine = np.linalg.slogdet(K[np.ix_(critiche, critiche)])[1]
print(f"log-determinante del nucleo sulle tre critiche: {vicine:.2f}")

# il metodo originale: la testimone in valore assoluto più il log-determinante
# del nucleo sulle critiche scelte, che le vuole lontane fra loro
def punteggio(scelte):
    return (np.abs(testimone[scelte]).sum()
            + np.linalg.slogdet(K[np.ix_(scelte, scelte)])[1])

fuori = [i for i in range(len(X)) if i not in prototipi]
diverse = []
for _ in range(3):                           # di nuovo una alla volta
    diverse.append(max((i for i in fuori if i not in diverse),
                       key=lambda i: punteggio(diverse + [i])))
print("critiche col log-determinante:",
      [f"{gruppo[i]} {testimone[i]:+.3f}" for i in diverse])
```

```text
prototipi per gruppo: {'a': 5, 'b': 5, 'raro': 0}
critiche: ['raro', 'raro', 'raro']
testimone più alta, nel gruppo raro 0.043, fuori 0.014
distanza massima fra le tre critiche: 0.14
log-determinante del nucleo sulle tre critiche: -12.44
critiche col log-determinante: ['raro +0.043', 'b -0.041', 'a +0.014']
```

I dieci prototipi si dividono in parti uguali fra i due gruppi grandi, e il
gruppo raro, venti punti su quattrocentoventi, non ne riceve nessuno: a ogni
passo un prototipo in più in uno dei gruppi grandi abbassa la MMD più di un
prototipo fra i punti rari. Le tre critiche cadono tutte nel gruppo raro, dove
la funzione testimone supera il suo massimo fuori da quel gruppo, e mostrano
così la zona che la sola lista dei prototipi avrebbe nascosto. Senza un
termine che le voglia diverse, però, le tre critiche sono anche vicinissime fra
loro, a non più di $0{,}14$ l'una dall'altra, e dicono tre volte la stessa
cosa.

Il metodo originale ottiene critiche diverse con un termine in più, il
log-determinante del nucleo sulle critiche scelte, che vale zero quando le
critiche sono lontanissime fra loro e scende tanto più sotto zero quanto più si
somigliano. Si somma al valore assoluto della testimone, senza un peso, e su
questi dati è il log-determinante a decidere la scelta: sulle tre critiche
vicine vale $-12{,}44$, mentre la testimone varia di qualche centesimo. Così la
prima critica resta nel gruppo raro, la seconda cade in un punto in cui la
testimone è negativa, cioè dove i prototipi promettono più punti di quanti ce
ne siano, e la terza cade in un gruppo grande.

Prototipi e critiche, insieme, forniscono un riassunto fedele di un insieme di
dati: i primi mostrano che cosa c'è di tipico, le seconde i casi che i
prototipi rappresentano male.
Prima di fidarsi di un modello, conviene quindi osservare che cosa risponde sui
casi del gruppo raro.

## Che una feature conti, non come, né perché

L'avvertenza più importante su queste classifiche è la stessa che chiudeva la
storia degli asmatici. L'importanza delle feature, per rimescolamento o da
impurità, dice che una colonna pesa sulle risposte del modello. Non dice come
agisce (per questo servono PDP, ICE e ALE), non dice se l'effetto sia lo stesso
per tutti (lo dicono le curve ICE e, caso per caso, i metodi delle
{doc}`spiegazioni locali </Interpretabilita/spiegazioni-locali>`), e
soprattutto non dice che quella colonna sia la causa di qualcosa. Un legame di
questo tipo si dice causale, e la parola va distinta da un'altra che le
somiglia, molto frequente in statistica: «casuale» vuol dire estratto a sorte,
«causale» vuol dire che una cosa ne provoca un'altra, ed è questo secondo
legame che l'importanza non stabilisce.

Nella storia degli asmatici, ad esempio, l'asma risultava importante, e chi
avesse letto quel numero come una causa avrebbe concluso che l'asma protegge i
malati di polmonite. La causa vera erano le cure intensive, e l'asma era
soltanto la condizione che portava i pazienti verso quelle cure, di cui la
tabella non diceva niente. [Il modello ha visto quali cose vanno insieme, non
che cosa provoca che cosa]{.pt-matita}, e le due cose possono essere diverse
ogni volta che in mezzo c'è un fattore che nella tabella non compare.
Confondere «colonna importante per il modello» con «causa del fenomeno» è
l'errore che trasforma uno strumento pensato per trovare i difetti in una fonte
di decisioni sbagliate.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- I modelli trasparenti sono essi stessi la propria spiegazione, finché restano
  piccoli. Nel modello che stima il prezzo di una casa ogni peso è un
  cartellino con il prezzo, appeso a una caratteristica, e la risposta si legge
  come una ricevuta, voce per voce; in un albero la spiegazione è il percorso
  di domande che porta alla risposta. Fanno parte della stessa famiglia anche i
  modelli additivi generalizzati, con una curva al posto del cartellino fisso,
  e i sistemi a regole, le cui regole si possono anche ricavare dai dati
  (RuleFit).
- Il presunto scambio fra accuratezza e chiarezza non vale sempre, e sui
  dati organizzati in tabelle spesso non vale affatto.
- L’importanza per rimescolamento (Breiman, 2001; in inglese *permutation
  importance*) rimescola i valori di una sola colonna e misura quanto peggiora
  il modello: se, una volta rimescolato il reddito, le risposte giuste scendono
  dal $90\%$ al $72\%$, quella colonna vale 18 punti. Funziona con qualunque
  modello, va misurata su dati che il modello non ha visto durante
  l'addestramento e va ripetuta più volte, facendo la media. Vale finché le
  colonne non contengono la stessa informazione: se una colonna ha una gemella
  e il modello si appoggia a tutte e due, il calo resta piccolo anche per una
  colonna che porta molta informazione (in questo caso le gemelle si
  rimescolano insieme). Vale poi solo finché il rimescolamento non crea clienti
  impossibili: su quelli le risposte sono inaffidabili, e il calo può
  gonfiarsi.
- L'importanza da impurità degli alberi (l'impurità misura quanto sono
  mescolate le risposte dentro un gruppo, e l'albero taglia per ottenere gruppi
  più omogenei) si ottiene dall'addestramento senza calcoli aggiuntivi, ma è
  distorta: premia le colonne con molti valori diversi, che offrono moltissime
  soglie fra cui scegliere, e penalizza quelle con due o tre valori. In più è
  calcolata sui dati di addestramento, sui quali ogni taglio sembra utile. Lo
  mostrano due colonne di puro rumore aggiunte apposta: quella con molti
  valori riceve sette volte l'importanza dell'altra ($0{,}0467$ contro
  $0{,}0065$), benché valgano zero tutte e due. Per questo è meglio fidarsi del
  rimescolamento.
- Sapere quanto una colonna conta non dice come agisce. Il PDP assegna a tutti
  lo stesso valore («e se aveste tutti quarant'anni?») e fa la media delle
  risposte; l’ICE disegna una curva per ogni esempio, e mostra i casi in cui
  l'effetto si inverte da una persona all'altra e la media lo nasconde. Quando
  due colonne variano sempre insieme (l'altezza e il peso), il PDP interroga il
  modello su persone che non esistono, e la curva inganna; l’ALE confronta
  soltanto valori vicini, e solo fra le persone che hanno quei valori.
- Un insieme di dati si spiega anche con pochi esempi. I prototipi si
  scelgono uno alla volta, in modo che siano distribuiti come i dati; le
  critiche sono i casi che i prototipi rappresentano male, come un gruppo raro
  rimasto senza prototipo, ed è lì che conviene osservare il modello. Tutto
  dipende da come si definisce «vicino».
- L'importanza dice che una colonna pesa sulle risposte, non come agisce né
  che sia la causa di qualcosa: è l'errore della regola sugli asmatici, dove a
  proteggere non era l'asma ma il percorso di cura in cui l'asma faceva entrare
  il paziente. Il panorama completo è nel manuale di Molnar.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- I modelli trasparenti (lineari e logistici, alberi, GAM, regole, anche
  estratte da un insieme di alberi con RuleFit, in cui un Lasso sceglie regole
  e termini lineari) sono la propria spiegazione: nella regressione lineare
  ogni coefficiente $w_j$ è l'effetto marginale della feature $j$. La
  simulabilità (Lipton) diminuisce con la dimensione del modello e non dipende
  dalla famiglia. Il presunto scambio fra accuratezza e chiarezza non vale
  sempre, in particolare sui dati tabellari (EBM).
- La permutation importance {cite}`breiman2001random` permuta i valori di una
  sola colonna e misura il calo delle prestazioni ($\mathrm{FI}_j =
  e_{\pi_j} - e_{\text{orig}}$): è model-agnostic, va calcolata su dati
  held-out e mediata su più permutazioni. Con feature correlate il valore va
  interpretato sapendo a quale domanda risponde: la gemella non permutata lo
  sottostima (il rimedio è l'importanza di gruppo), l'estrapolazione fuori
  supporto lo sovrastima.
- L'importanza da impurità (MDI) degli alberi non richiede calcoli aggiuntivi,
  ma è distorta {cite}`strobl2007bias`: gonfia le feature continue e ad alta
  cardinalità (per effetto del numero di split candidati *e* del bootstrap), e
  si misura sul training. È preferibile la permutazione, calcolata su un
  hold-out indipendente: due colonne di puro rumore, una continua e una
  binaria, ricevono due valori di MDI in rapporto di sette a uno, mentre la
  *permutation importance* è quasi nulla per entrambe.
- Il PDP mostra l'effetto marginale *medio* di una feature, l'ICE una curva
  per istanza, che rivela le interazioni nascoste dalla media del PDP; con
  feature correlate il PDP estrapola e inganna. In questo caso è preferibile
  l'ALE, che richiede $2m$ valutazioni contro $G\,m$ e coglie le interazioni
  solo con gli effetti di secondo ordine.
- MMD-critic {cite}`kim2016examples` sceglie i prototipi in modo avido
  abbassando $\mathrm{MMD}^2$ fra dati e prototipi, un criterio che riproduce
  le proporzioni dei dati e non ne copre lo spazio; le critiche stanno dove la
  funzione testimone è grande in valore assoluto, e un log-determinante le
  rende diverse fra loro. La scelta avida non ha una garanzia utile, e la
  larghezza del nucleo determina tutto.
- L'importanza dice che una feature conta, non come agisce né se il suo
  effetto sia causale: una correlazione colta dal modello non è una relazione
  causale nel mondo. Per una panoramica completa si veda Molnar
  {cite}`molnar2022interpretable`.
```

`````
