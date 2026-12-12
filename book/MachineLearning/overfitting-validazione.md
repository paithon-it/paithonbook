---
titolo_ricerca: "Overfitting: bias, varianza e validazione"
descrizione: "Che cos'è l'overfitting e come si evita: compromesso
  bias-varianza, train, validation e test, cross-validation e regolarizzazione."
---
# Overfitting, bias-varianza e validazione

C'è un modo sicuro per andare male a un esame: imparare a memoria le soluzioni
dei compiti degli anni precedenti. Chi lo fa risponde alla perfezione alle
domande che ha già visto, ma si blocca davanti a un esercizio anche solo
leggermente diverso, perché ha memorizzato le soluzioni senza capirle. Un
modello di machine learning può commettere lo stesso errore, e distinguere la
memoria dalla comprensione è il problema centrale della disciplina.

L'obiettivo di un modello è rispondere bene su input che non ha mai visto,
cioè **generalizzare**. Un modello che dà la risposta giusta su ogni esempio di
addestramento e sbaglia sui dati reali non ha imparato nulla di utile.

## Imparare o memorizzare: overfitting e underfitting

Un modello può sbagliare in due modi opposti, che si capiscono meglio se si
osservano uno accanto all'altro ({numref}`fig-overfitting`).

```{figure} ../figures/overfitting-tre-fit.svg
:name: fig-overfitting
:alt: Tre pannelli con la stessa nube di punti a forma di collina. A sinistra una retta quasi orizzontale la ignora (underfitting); al centro una curva morbida la segue bene (buon fit); a destra una curva contorta passa per ogni punto oscillando in mezzo (overfitting).
:width: 95%

Tre modelli adattati allo stesso insieme di punti. Il modello troppo semplice
non coglie l'andamento dei dati; quello troppo flessibile riproduce anche il
rumore. Il modello intermedio è il buon compromesso.
```

`````{tab} Elementare

Un modello troppo semplice, ad esempio una retta usata per descrivere dati
chiaramente curvi, sbaglia già sugli esempi su cui ha studiato. Sugli esempi
nuovi sbaglia più o meno quanto su quelli già visti, perché il suo limite è la
forma che ha: una retta resta una retta anche se le si danno altri mille
esempi. Questo errore si chiama **underfitting**, e nasce da un modello troppo
rigido per il problema.

All'estremo opposto c'è il modello troppo flessibile, che si piega fino a
passare per ogni singolo punto, rumore compreso. Sugli esempi già visti prende
dieci e lode, ma ha imparato anche gli errori di misura e le variazioni dovute
al caso, e per questo su un dato nuovo sbaglia di molto. Questo errore si
chiama **overfitting**: il modello ha memorizzato gli esempi invece di capirli.

Per distinguere i due casi basta confrontare due numeri: quanto il modello
sbaglia sugli esempi su cui ha studiato, e quanto sbaglia su esempi che non ha
mai visto. Se sbaglia parecchio in tutti e due i casi, e più o meno nella
stessa misura, si tratta di underfitting. Se invece sbaglia pochissimo sugli
esempi di studio e parecchio sugli altri, si tratta di overfitting, e [la
distanza fra i due numeri ne dà la misura: quando la distanza cresce, il
modello sta memorizzando]{.pt-matita}.

`````

`````{tab} Superiore

Siano $\mathcal{D}$ l'insieme di addestramento e $\hat\theta$ i parametri
stimati su di esso. L’*errore di generalizzazione* (*generalization error*)
del modello $f_{\hat\theta}$ è il suo rischio,

$$
R(f_{\hat\theta}) = \mathbb{E}_{(\mathbf{x},y)}\Big[\ell\big(f_{\hat\theta}(\mathbf{x}),\, y\big)\Big],
$$

dove la coppia $(\mathbf{x},y)$ è estratta dalla stessa distribuzione dei dati
ed è indipendente da $\mathcal{D}$. La media del rischio sui possibili insiemi
di addestramento, $\mathbb{E}_{\mathcal{D}}\,R(f_{\hat\theta})$, è l'errore di
generalizzazione atteso. Nel manuale di Hastie, Tibshirani e Friedman, *The
Elements of Statistical Learning* (ESL) {cite}`hastie2009elements`, il rischio
e la sua media si chiamano rispettivamente $\mathrm{Err}_T$ ed $\mathrm{Err}$.

L'errore di training, $\text{err}_{\text{train}} = \mathcal{L}(\hat\theta)$,
calcolato sugli stessi $m$ esempi da cui è stato ricavato $\hat\theta$, è una
stima ottimistica del rischio. Se la minimizzazione è esatta vale infatti
$\mathbb{E}\,\mathcal{L}(\hat\theta)\le\min_\theta
R(f_\theta)\le\mathbb{E}\,R(f_{\hat\theta})$, perché $\hat\theta$ è scelto
per rendere piccolo $\mathcal{L}$. L'errore di test,
$\text{err}_{\text{test}}$, è la stessa media calcolata su esempi indipendenti
da $\mathcal{D}$, e stima $R(f_{\hat\theta})$ senza distorsione, purché non sia
stato usato per scegliere né $\hat\theta$ né gli iperparametri. Il confronto
fra i due errori indica il regime in cui ci si trova:

- Underfitting: l'errore di training è *alto* e vicino a quello di test. Il
  modello è troppo poco espressivo per cogliere la struttura dei dati (*bias*
  alto).
- Overfitting: l'errore di training è *molto basso*, quello di test è *alto*.
  Il modello ha una capacità eccessiva, e adatta $f_\theta$ anche alle
  fluttuazioni casuali del campione (*varianza* alta).

[Il divario fra i due errori, $\text{err}_{\text{test}} -
\text{err}_{\text{train}}$, è l'indicatore dell'overfitting]{.pt-matita}:
quando aumenta, il modello sta memorizzando il campione.

`````

## Il compromesso bias-varianza

Underfitting e overfitting sono i due estremi dello stesso problema, che ha un
nome classico: il **compromesso bias-varianza** (*bias-variance tradeoff*).

Il bias e la varianza si definiscono ripetendo l'esperimento molte volte. A
ogni ripetizione si estrae un nuovo campione di addestramento, si addestra di
nuovo il modello e si registra la sua previsione in uno stesso punto; le
previsioni così ottenute formano una nube. Il **bias** è la distanza fra il
centro della nube e il valore vero, mentre la **varianza** misura quanto la
nube è larga.

Sono due difetti distinti: le previsioni di un modello possono essere raccolte
ma spostate rispetto al valore vero, oppure centrate ma sparse
({numref}`fig-bias-varianza`, con un foro per ogni addestramento e il valore
vero al centro del bersaglio).

```{figure} ../figures/bias-varianza.svg
:name: fig-bias-varianza
:alt: "Quattro bersagli disposti in una griglia due per due, con le colonne per varianza bassa e alta e le righe per bias basso e alto. Con bias e varianza bassi i colpi sono raccolti al centro; con varianza alta e bias basso sono sparsi ma centrati in media; con bias alto e varianza bassa sono raccolti ma spostati dal centro; con entrambi alti sono sparsi e spostati."
:width: 78%

I quattro casi sul bersaglio, con un foro per ogni addestramento. Il bias è lo
spostamento del gruppo dei colpi rispetto al centro, la varianza è la larghezza
del gruppo. Sono due difetti diversi, che si correggono in modi opposti.
```

Il caso più insidioso è il bersaglio in basso a sinistra della
{numref}`fig-bias-varianza`, con i colpi raccolti ma tutti lontani dal centro.
Il modello è molto *coerente*, perché dà quasi sempre la stessa risposta, e la
coerenza si scambia facilmente per affidabilità. Altri dati renderebbero il
gruppo dei fori ancora più stretto senza spostarlo, mentre il problema sta nel
punto in cui il gruppo è centrato.

`````{tab} Elementare

Al poligono di tiro si esercitano due tiratori.

Il primo ha il mirino storto, e sempre nello stesso modo: i suoi colpi
finiscono tutti vicini fra loro, e tutti a dieci centimetri dal centro. È il
modello rigido, la retta: campione dopo campione dà quasi la stessa risposta, e
quasi sempre sbagliata nello stesso modo, perché la forma giusta dei dati non è
una retta. L'errore che si ripete sempre uguale è il bias (si pronuncia
*bàias*, e in inglese vuol dire «inclinazione», cioè la tendenza a pendere
sempre dalla stessa parte).

Il secondo ha il mirino a posto ma la mano che trema. In media i suoi colpi
sono centrati, ma presi uno per uno finiscono un po’ dappertutto. È il modello
flessibile, la curva contorta: a ogni campione nuovo cambia parecchio, perché
segue anche il rumore di quel campione. Questa instabilità è la varianza.

C'è poi il vento, che non dipende da nessuno dei due tiratori. Anche con il
mirino a posto e la mano ferma i colpi non cadono tutti nello stesso punto,
perché l'aria si muove. Nei dati il vento corrisponde alle misure imprecise,
alle eccezioni e a tutto ciò che accade per caso: questa parte dell'errore
resta comunque, e nessun modello, per quanto bravo, la può eliminare.

Per misurare l'errore si procede come per il prezzo delle case: si calcola di
quanto ciascun colpo si allontana dal centro, si eleva la distanza al quadrato
e si fa la media su tutti i colpi. Soltanto con i quadrati la media si scompone
nella somma di tre addendi: quello del mirino, quello della mano e quello del
vento. Con le distanze non elevate al quadrato la somma non torna.

Il motivo si vede sviluppando il quadrato di una somma. Lo sviluppo contiene i
quadrati dei tre scarti e i loro doppi prodotti, e in media su molti colpi i
doppi prodotti valgono zero. Quelli che contengono la mano si annullano perché
il tremore si misura a partire dal punto medio dei colpi, e gli scostamenti da
una media si compensano per costruzione. Quelli che contengono il vento si
annullano perché il vento non ha alcun legame né con il mirino né con la mano.
Resta quindi la somma dei tre quadrati, meno intuitiva di una distanza ma
scomponibile.

Un modello rigido ha molto bias e poca varianza, uno flessibile ha poco bias e
molta varianza, e chi costruisce il modello cerca la via di mezzo.

La scomposizione, però, vale soltanto finché il colpo si giudica dalla sua
distanza dal centro. Se invece conta solo finire dentro o fuori dal cerchio
centrale, il tiratore con i colpi raccolti ma spostati non fa mai centro in
tutta la giornata, mentre quello che trema ogni tanto ci finisce. Quando la
risposta ammette solo due valori, come sano o malato, un po’ di tremore può
perfino essere utile, e i tre addendi smettono di sommarsi.

`````

`````{tab} Superiore

Consideriamo un target $y = f(x) + \varepsilon$, dove il rumore ha media nulla
($\mathbb{E}[\varepsilon]=0$) e varianza $\sigma^2$, ed è indipendente dal
campione di addestramento. Sotto queste ipotesi, che sono quelle che annullano
i doppi prodotti, l'errore quadratico atteso di una previsione $\hat{f}(x)$ a
$x$ fissato, mediato sui possibili insiemi di addestramento e sul rumore del
punto di test, si decompone in tre termini:

$$
\mathbb{E}\big[(y-\hat{f}(x))^2\big]
= \underbrace{\big(\mathbb{E}[\hat{f}(x)]-f(x)\big)^2}_{\text{Bias}^2}
+ \underbrace{\mathbb{E}\big[(\hat{f}(x)-\mathbb{E}[\hat{f}(x)])^2\big]}_{\text{Varianza}}
+ \underbrace{\sigma^2}_{\text{irriducibile}} .
$$

Il bias misura di quanto la previsione media si scosta dal valore vero $f(x)$,
la varianza quanto $\hat{f}(x)$ oscilla al variare del campione, e $\sigma^2$
è il rumore intrinseco, che nessun modello può eliminare. Al crescere della
complessità il bias diminuisce e la varianza aumenta, e di conseguenza
l'errore di test assume la classica forma a U, il cui minimo corrisponde al
modello ottimale.

La decomposizione è un’identità che vale per la loss quadratica. Per la loss
0-1 dei classificatori, ad esempio, non esiste una scomposizione additiva con
termini non negativi. Domingos {cite}`domingos2000unified` ne propone una in
cui, nel caso di due classi, la varianza entra con il segno più nei punti in
cui la previsione più frequente fra i possibili addestramenti coincide con
quella ottima, e con il segno meno nei punti in cui non coincide. Ne segue che
una varianza maggiore può perfino *ridurre* l'errore quando il bias sta dalla
parte sbagliata della soglia.

Per le altre loss è noto quali ammettano una scomposizione
additiva. Wood e colleghi hanno esteso quella quadratica alle divergenze di
Bregman, che comprendono la cross-entropia {cite}`wood2023unified`. Heskes ha
poi dimostrato che, fra le loss continue, non negative e nulle solo quando i
due argomenti coincidono, le divergenze di Bregman sono le sole ad ammetterne
una pulita, a meno di un cambio di variabile; la loss 0-1 e la loss assoluta
ne restano escluse {cite}`heskes2025bias`. Per l’errore di classificazione,
quindi, «bias» e «varianza» restano utili come vocabolario, anche per gli
alberi e le foreste, ma non come aritmetica.

`````

In sintesi, [al crescere della complessità del modello il bias diminuisce e la
varianza aumenta]{.pt-matita}. L'errore sui dati di addestramento in genere
continua a scendere, mentre l'errore sui dati nuovi, che è la somma del bias al
quadrato, della varianza e del rumore, di solito raggiunge un minimo a una
complessità intermedia.

Con la complessità in ascissa, la curva dell'errore sui dati nuovi scende a
partire da sinistra, dove il modello (una retta) è troppo rigido per seguire i
dati, e risale verso destra, dove il modello (una curva che si contorce) segue
anche il rumore del campione. Il minimo di questa curva a U indica il modello
da scegliere. La {ref}`doppia discesa <sec-doppia-discesa>` mostra in quali
casi la curva prosegue oltre la U.

### Distinguerli in pratica: le curve di apprendimento

Bias e varianza, oltre a spiegare l'errore, si possono misurare, e la misura
risponde a una domanda decisiva per un progetto: *conviene raccogliere altri
dati, o cambiare modello?*

Per misurarli si disegnano due curve che in ascissa non hanno la complessità,
come la curva a U, ma la quantità di dati usata per l'addestramento, da pochi
esempi a tutti quelli disponibili. Una curva è l'errore sugli esempi su cui il
modello ha studiato (l'errore di addestramento), l'altra è l'errore su esempi
tenuti da parte per valutarlo (l'errore di validazione). Le due curve si
chiamano **curve di apprendimento** (*learning curves*), e dal modo in cui
scendono si capisce quale dei due difetti ha il modello.

- Se le due curve si avvicinano e si fermano in alto, il modello sbaglia tanto
  sui dati che ha visto quanto su quelli che non ha visto, e ha già raggiunto
  il suo limite: il difetto è il bias. In questo caso altri dati non servono, e
  occorre un modello capace di adattarsi a forme più complesse.
- Se fra le due curve resta un divario ampio, e quella di validazione sta
  ancora scendendo, il modello ha imparato bene gli esempi che ha visto ma
  generalizza meno bene: il difetto è la varianza, e in questo caso altri dati
  aiutano.

Con scikit-learn le due curve si calcolano in poche righe, e la diagnosi che ne
esce è netta.

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import learning_curve

rng = np.random.default_rng(0)
m = 3000
X = rng.normal(size=(m, 6))
y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 - X[:, 2] + rng.normal(0, 0.3, m)  # non lineare

# i due estremi del campo di gioco, senza i quali "alto" e "basso" non dicono
# niente: l'errore di chi risponde sempre la media, e il pavimento del rumore
print(f"rispondere sempre la media: {y.var():.3f}")
print(f"pavimento del rumore:       {0.3 ** 2:.3f}")

taglie = np.linspace(0.05, 1.0, 8)
for nome, modello in [("lineare (troppo semplice)", LinearRegression()),
                      ("foresta (abbastanza ricca)",
                       RandomForestRegressor(n_estimators=120, random_state=0))]:
    # shuffle=True mescola le righe prima di ritagliare i sottoinsiemi: senza,
    # il seme non farebbe nulla (learning_curve lo usa solo se si mescola)
    usati, tr, va = learning_curve(modello, X, y, train_sizes=taglie, cv=5,
                                   scoring="neg_mean_squared_error",
                                   shuffle=True, random_state=0)
    tr, va = -tr.mean(1), -va.mean(1)
    print(f"\n{nome}")
    print(f"  con {usati[0]:>4} esempi: train {tr[0]:.3f}  validazione {va[0]:.3f}"
          f"  divario {va[0]-tr[0]:+.3f}")
    print(f"  con {usati[-1]:>4} esempi: train {tr[-1]:.3f}  validazione {va[-1]:.3f}"
          f"  divario {va[-1]-tr[-1]:+.3f}")
```

```text
rispondere sempre la media: 3.471
pavimento del rumore:       0.090

lineare (troppo semplice)
  con  120 esempi: train 2.294  validazione 2.524  divario +0.230
  con 2400 esempi: train 2.321  validazione 2.335  divario +0.013

foresta (abbastanza ricca)
  con  120 esempi: train 0.142  validazione 0.844  divario +0.702
  con 2400 esempi: train 0.031  validazione 0.215  divario +0.184
```

In questo esempio i valori di $y$ sono numeri senza unità di misura, generati
dalla riga `y = ...`. L'errore è lo stesso usato per la retta di best fit, cioè
lo scarto fra valore vero e valore previsto, elevato al quadrato e mediato. Un
errore di $2{,}3$ vuol dire che il quadrato dello scarto vale in media
$2{,}3$, e da solo non dice se il modello sia buono o cattivo. Per questo le
prime due righe stampate dal programma danno i due estremi entro cui l'errore
va letto.

Il primo estremo è l'errore di un modello che risponde sempre con la media di
tutti gli $y$. Su questi dati vale $3{,}471$, ed è la varianza di $y$. Questa
varianza non va confusa con quella del modello nel compromesso bias-varianza:
qui misura quanto i valori di $y$ sono dispersi attorno alla loro media.

Il secondo estremo è l'errore di un modello che conosce la relazione esatta, e
non è zero. La riga che genera $y$ aggiunge infatti un disturbo casuale con
deviazione standard $0{,}3$, che nessun modello può prevedere perché non
dipende dai dati di ingresso. Elevato al quadrato, il disturbo vale in media
$0{,}3^2 = 0{,}09$. L'intero margine di miglioramento sta quindi fra $3{,}471$
e $0{,}09$, ed è ampio $3{,}471 - 0{,}09 = 3{,}38$.

Passando da 120 a 2400 esempi, il modello lineare riduce il divario da
$+0{,}230$ a $+0{,}013$, e le due curve si toccano. Si toccano però a
$2{,}335$, un valore ancora nella parte alta dell'intervallo: rispetto ai
$3{,}471$ di partenza l'errore è sceso di appena $1{,}14$ su $3{,}38$, cioè di
un terzo del margine. Un modello arrivato a metà del margine avrebbe un errore
di $0{,}09 + 3{,}38/2 = 1{,}78$, molto più basso.

Nel frattempo l'errore di addestramento sale leggermente ($2{,}294$ con 120
esempi, $2{,}321$ con 2400), come accade di solito a un modello dalla forma
fissa: con pochi esempi anche una retta si adatta in parte al rumore, con
molti esempi non più. A rivelare il bias è il livello a cui le due curve si
incontrano, molto più in alto del pavimento del rumore.

In altri termini, il modello ha raggiunto il suo limite, e altri diecimila
esempi non farebbero scendere l'errore. Semmai lo porterebbero verso l'errore
della migliore retta possibile, che è un po’ più alto di quello misurato qui,
perché questo campione è fra i più facili. Per migliorare serve un modello
diverso.

La foresta casuale è un modello composto da molti alberi di decisione che
votano ({doc}`alberi decisionali e metodi ensemble
</MachineLearning/alberi-ensemble>`); per ora basta sapere che è molto più
flessibile di una retta. Sui nostri dati raggiunge un errore di $0{,}031$
sull'addestramento e di $0{,}215$ in validazione, con un divario di $+0{,}184$
ancora aperto: ha imparato bene gli esempi che ha visto e generalizza un po’
meno bene. Rispetto ai due estremi, tuttavia, il suo $0{,}215$ è vicino al
minimo possibile, perché del margine fra $3{,}471$ e $0{,}09$ ha coperto il
$96\%$. Per la foresta la diagnosi è opposta, e lo è anche il rimedio: qui
altri dati servono.

Conviene fare questa diagnosi prima di spendere. Raccogliere o etichettare dati
è la spesa più grande di quasi ogni progetto, e [le due curve dicono in un
pomeriggio se quella spesa migliorerà il modello]{.pt-matita}.

```{admonition} Due curve diverse con lo stesso nome
:class: note
Le curve di apprendimento non vanno confuse con le curve che si osservano
durante l'addestramento di una rete, che in ascissa hanno le epoche. Un'epoca è
un passaggio completo su tutti gli esempi, e una rete si addestra con molte
epoche di seguito. Quelle curve servono a diagnosticare l'andamento di *quel*
singolo addestramento (passi della discesa del gradiente troppo lunghi o troppo
corti, un overfitting che comincia, il momento in cui fermarsi) e sono trattate
nella {doc}`sezione sul training loop </PyTorch/addestramento>`. Nelle curve di
apprendimento, invece, in ascissa c'è la quantità di dati, e la domanda è
un'altra: non «come sta andando questo addestramento», ma «questo modello, con
più dati, andrebbe meglio?».
```

## Train, validation e test: perché il test non si tocca

Per accorgersi dell'overfitting bisogna misurare l'errore su dati che il
modello non ha usato per imparare. Per questo gli esempi disponibili si
dividono in tre parti, ciascuna con un compito diverso:

- **Training set**: i dati su cui il modello impara i parametri $\theta$. È la
  parte più grande.
- **Validation set**: i dati tenuti da parte per valutare il modello durante lo
  sviluppo, cioè quelli della seconda curva di apprendimento. Su questi dati si
  scelgono gli *iperparametri*, le grandezze che l'addestramento non ottimizza,
  come la complessità del modello o l'intensità della regolarizzazione,
  presentata più avanti.
- **Test set**: i dati che si usano una sola volta, alla fine, per stimare le
  prestazioni del modello su dati nuovi.

Le proporzioni tipiche sono $60/20/20$ o $80/10/10$, e la scelta dipende dalla
quantità di dati disponibili e dal rumore.

`````{tab} Elementare

Il training set corrisponde allo studio, il validation set alle prove che si
fanno in vista dell'esame, il test set al vero compito d'esame. Se
sbirci il compito mentre studi e correggi le tue scelte in base a ciò che vedi,
il voto finale non dice più nulla: hai imparato a memoria *quell’esame*.

Per questo [il test si tiene chiuso in un cassetto e si apre soltanto alla
fine]{.pt-matita}. Ogni volta che usi il test per prendere una decisione, lo
"consumi", e il voto che ti restituisce diventa più generoso del vero.

Si può sbirciare anche senza voler barare. Basta aprire la busta con il compito
per vedere di che cosa parla: le settimane di studio si organizzano da sole
attorno a quel poco che si è intravisto, anche se su quelle domande non ci si
esercita mai. Per questo la busta si mette da parte come primo gesto, prima
ancora di dare un'occhiata ai dati, perché dopo è troppo tardi.

Le prove in vista dell'esame, invece, si possono ripetere quante volte si
vuole: sono loro ad assorbire tutte le decisioni prese lungo il percorso, come
la scelta degli argomenti su cui insistere e del tempo da dedicare a ciascuno,
così che all'esame si arrivi senza averlo mai visto.

Resta da decidere quali domande mettere nella busta, e affidarsi soltanto al
sorteggio non basta. Se le domande sono moltissime il caso si compensa; se sono
poche, o se un argomento del programma compare una volta sola, può uscire un
esame che su quell'argomento non chiede niente, e allora il voto alto misura
un'altra cosa. Per questo la busta si compone rispettando le proporzioni: da
ogni argomento si prendono tante domande quanto quell'argomento pesa nel
programma, e nella busta finisce un po’ di tutto.

`````

`````{tab} Superiore

Usare il test per selezionare i modelli è una forma sottile di *data leakage*,
che rende ottimista la stima dell'errore di generalizzazione. Per questo motivo
le decisioni intermedie si prendono sul validation set, e la selezione avviene
usando soltanto training e validation: [il test stima senza distorsione il
rischio del modello scelto solo se non ha contribuito a sceglierlo]{.pt-matita}.

Con $m_{\text{te}}$ esempi di test indipendenti dal modello, l'errore di test è
la media di $m_{\text{te}}$ perdite indipendenti, e ha deviazione standard
$\sigma_\ell/\sqrt{m_{\text{te}}}$, dove $\sigma_\ell^2$ è la varianza della
perdita. In particolare, per la perdita 0-1 e un errore vero $p$, la deviazione
standard vale $\sqrt{p(1-p)/m_{\text{te}}}$, cioè $0{,}0095$ per $p=0{,}1$ e
$m_{\text{te}}=1000$. È questo il margine di incertezza da riportare accanto
all'errore di test.

Se invece si confrontano $K$ modelli sul test e si tiene il migliore, il
punteggio del modello scelto è il massimo di $K$ stime affette da rumore. Per
una perdita a valori in $[0,1]$, come la 0-1, la disuguaglianza di Hoeffding
unita alla disuguaglianza dell'unione garantisce che, con probabilità almeno
$1-\delta$, nessuna delle stime si discosti dal valore vero più di
$\sqrt{\log(2K/\delta)/(2m_{\text{te}})}$, una quantità che cresce come
$\sqrt{\log K}$ (lo mostra la {doc}`sezione sulla concentrazione
</Matematica/concentrazione>`). In pratica, riusare il test poche volte
introduce una distorsione piccola; riusarlo a ogni tentativo, invece, lo
trasforma in un secondo validation set, e la stima finale torna a essere
ottimista.

```python
import numpy as np

m_te, p = 1000, 0.10      # esempi di test ed errore vero del modello
print(f"errore standard dell'errore di test: {np.sqrt(p * (1 - p) / m_te):.4f}")
```

```text
errore standard dell'errore di test: 0.0095
```

Una divisione puramente casuale dei dati è affidabile solo se il dataset è
grande; su dataset piccoli, o con categorie rare, produce insiemi che non si
somigliano. Nel caso estremo, un test set che non contiene nemmeno un esempio
della classe rara non misura ciò che interessa. Il rimedio è il **campionamento
stratificato** (*stratified sampling*), che conserva in ciascuna parte le
proporzioni della variabile rilevante (la classe da predire, o una covariata
importante); in scikit-learn corrisponde all'argomento `stratify=` di
`train_test_split` e alla `StratifiedKFold` della {doc}`sezione sugli
iperparametri </MachineLearning/iperparametri>`.

Il test, inoltre, perde la sua indipendenza anche soltanto se lo si guarda. È
il cosiddetto **data snooping bias**: se si ispeziona il test per decidere
quali caratteristiche costruire, quale trasformazione applicare o quale
famiglia di modelli provare, quelle decisioni sono prese sui dati d'esame, e la
stima finale è ottimista anche se il modello non ha mai visto quei dati in
addestramento. La procedura corretta consiste quindi nel mettere da parte il
test come primo passo, prima ancora dell'analisi esplorativa.

`````

L'informazione del test può arrivare all'addestramento anche senza che il
modello veda il test: basta la preparazione dei dati.

```{figure} ../figures/train-test-split-scaling-outlier.svg
:name: fig-split-e-scaler
:alt: "Il dataset viene diviso in una parte di training e una di test. Lo scaler viene tarato soltanto sulla parte di training, calcolandone media e deviazione standard, e poi applicato a entrambe le parti. Una freccia barrata segnala l'errore da evitare: tarare lo scaler sull'intero dataset prima della divisione."
:width: 96%

La freccia barrata indica l'errore che non si vede: se il calcolo che riporta i
numeri su una scala comune usa anche il test per ricavare la sua media, una
parte dell'informazione del test è già entrata nell'addestramento.
```

I dati quasi mai arrivano al modello così come sono stati raccolti. Prima si
scartano le colonne inutili, poi si riportano le altre su una scala comune: lo
*scaler* calcola la media e la deviazione standard di ciascuna colonna. Nella
tabella delle case, ad esempio, i metri quadri stanno attorno a $100$ e le
stanze attorno a $3$, e senza una scala comune un modello che misura distanze
fra esempi, o che penalizza i pesi, è dominato dalla colonna con i numeri più
grandi.

Infine, i valori mancanti si sostituiscono con un valore plausibile, come la
media della colonna o una stima ottenuta da un modello a partire dalle altre
colonne. Questa operazione si chiama **imputazione** (*imputation*), e la
{doc}`sezione su pandas e matplotlib </Python/pandas-matplotlib>` ne discute i
meccanismi e i rischi.

Tutte queste operazioni ricavano qualcosa dai dati (una media, una deviazione
standard, quali colonne tenere), e se lo ricavano anche dal test, il test non è
più indipendente. Questo errore si chiama **data leakage**, cioè «fuga» di
informazione dal test verso l'addestramento. Non produce né errori né avvisi,
ma soltanto un punteggio troppo favorevole: di poco con uno scaler, di
moltissimo con la selezione delle colonne, come mostrerà un caso estremo nella
cross-validation.

Ne segue la regola: qualunque trasformazione che impari dai dati si calcola sul
solo training set e poi si applica al resto, e mai prima della divisione.

## La cross-validation

Un validation set fisso ha un difetto: con pochi dati, la stima dipende troppo
da *quali* esempi sono finiti nel validation set. La **k-fold
cross-validation** attenua il problema dividendo i dati in blocchi, ciascuno
dei quali fa da validazione a turno: in questo modo ogni esempio viene usato
per la validazione una volta sola.

Si noti che il test set resta fuori da questo procedimento: si divide in
blocchi soltanto l'insieme di addestramento, e fra i suoi blocchi ruota quello
di validazione.

```{figure} ../figures/cross-validation-il-test-che-non-bara.svg
:name: fig-cross-validation
:alt: "Cinque righe, una per fold. In ciascuna, i dati di addestramento sono divisi in cinque blocchi: uno fa da validazione e gli altri quattro da training, e il blocco di validazione scorre di una posizione a ogni riga, dal primo al quinto. A destra di ogni riga il punteggio ottenuto in quel fold. In fondo, il risultato è la media dei cinque punteggi con la loro deviazione standard."
:width: 92%

Il blocco di validazione ruota da una riga all'altra. Alla fine ogni esempio è
stato usato una volta per la validazione, e il risultato è un numero
accompagnato dalla sua variabilità.
```

`````{tab} Elementare

Dividi i dati di addestramento in $k$ blocchi uguali (di solito $k=5$ o $10$).
A turno, un blocco fa da giudice e gli altri $k-1$ servono ad addestrare il
modello. Ottieni così $k$ misure dell'errore, ciascuna su una parte diversa dei
dati, e ne calcoli la media. È come fare cinque compiti in classe su cinque
parti diverse del programma, invece di decidere tutto con una sola
interrogazione: [il giudizio finale è più affidabile e meno soggetto al
caso]{.pt-matita}.

Il procedimento si può portare all'estremo, con un blocco per ogni singolo
esempio, cioè con tanti compiti quanti sono i dati. Sembrerebbe il giudizio più
solido di tutti, e invece di solito non lo è. Da un compito al successivo il
materiale di studio cambia di un solo esempio, quindi i giudizi si somigliano
tutti, e la media di tanti giudizi simili è poco più stabile di un giudizio
solo.

In più il modello va addestrato di nuovo una volta per ogni esempio, e con
centomila esempi servono centomila addestramenti. Con cinque o dieci blocchi,
invece, il costo di calcolo e la stabilità del giudizio sono in equilibrio.

Tutto questo presuppone però una condizione che manca più spesso di quanto si
pensi: gli esercizi da cui si compongono i compiti devono essere diversi fra
loro. Se ci sono, ad esempio, dieci varianti quasi identiche dello stesso
esercizio, il sorteggio ne manda qualcuna nel compito e qualcuna fra le pagine
da studiare. Lo studente ritrova allora nel compito ciò che ha appena studiato,
e prende dieci senza sapere niente.

Supponi che le risposte giuste siano decise lanciando una moneta, così che non
ci sia nulla da imparare e chiunque ne indovini la metà. Anche così, se le
varianti finiscono in parte nel compito e in parte fra le pagine da studiare,
il giudizio arriva a dire che il modello non sbaglia mai. Quel numero non
significa niente, eppure a guardarlo non si distingue da un numero vero.

Succede ogni volta che più righe descrivono lo stesso soggetto, come dieci
visite dello stesso paziente o dieci fotogrammi dello stesso video. Il rimedio
è mettere tutte le righe di un soggetto nello stesso blocco, così che, quando
il suo blocco fa da giudice, quel soggetto non compaia anche nel materiale di
studio.

`````

`````{tab} Superiore

Si partiziona il training set in $k$ fold $D_1,\dots,D_k$; per ogni $i$ si
addestra il modello su $D\setminus D_i$ e lo si valuta su $D_i$. La stima
cross-validata è la media degli errori di validazione:

$$
\text{CV}_{k} = \frac{1}{k}\sum_{i=1}^{k}
\mathcal{L}\big(f_\theta^{(-i)},\, D_i\big),
$$

dove $f_\theta^{(-i)}$ è il modello addestrato escludendo il fold $i$-esimo. Il
caso estremo $k=m$, con un fold per esempio, è la **leave-one-out**. È una stima
quasi non distorta, perché ogni modello è addestrato su $m-1$ esempi, ma è
costosa e di norma ha una varianza più alta della $k$-fold con $k<m$
{cite}`james2023introduction`. La leave-one-out fa infatti la media di $m$
modelli addestrati su insiemi quasi identici, e quindi fortemente correlati fra
loro, e la media di quantità fortemente correlate si stabilizza poco. Se i
termini hanno tutti varianza $s^2$ e correlazione $\rho$ a due a due, la
varianza della media vale $\rho s^2+(1-\rho)s^2/m$, e non scende sotto
$\rho\,s^2$ qualunque sia il numero dei termini.

Per i minimi quadrati, però, il costo si riduce a quello di un solo
adattamento. Se $h_{ii}$ sono gli elementi diagonali della matrice che proietta
$\mathbf{y}$ sulle previsioni (la matrice cappello, *hat matrix*) ed $e_i$ è il
residuo calcolato sull'intero campione, il residuo leave-one-out vale
$e_i/(1-h_{ii})$ {cite}`james2023introduction`. In generale, i valori $k=5$ o
$k=10$ sono un buon compromesso fra distorsione, costo computazionale e
stabilità della stima {cite}`hastie2009elements`.

Si noti che $\text{CV}_k$ approssima bene l'errore atteso sui possibili insiemi
di addestramento, e male l'errore del modello addestrato sui dati disponibili:
nelle simulazioni di ESL la stima risulta perfino debolmente anticorrelata con
quest'ultimo {cite}`hastie2009elements`. La stima è anche pessimista per il
modello finale, addestrato su tutti gli $m$ esempi, perché ogni modello della
cross-validation ne vede soltanto $(k-1)m/k$.

Perché la stima sia valida, inoltre, [ogni passo che guarda i dati deve stare
dentro il ciclo della cross-validation]{.pt-matita}. Il controesempio classico
è di ESL. Si hanno cinquanta esempi e cinquemila colonne di puro rumore; si
scelgono le cento colonne più correlate con l'etichetta guardando tutti i dati,
e poi si valuta in cross-validation un $1$-NN. L'errore stimato è del $3\%$,
quello vero del $50\%$. La selezione delle colonne, la riscalatura e
l'imputazione vanno quindi inserite in una `Pipeline`, che scikit-learn
addestra da capo in ogni fold. Per il ricampionamento serve invece la
`Pipeline` di imbalanced-learn, perché quella di scikit-learn non ammette passi
che cambiano il numero di righe, come spiega la {doc}`sezione sulle metriche
</MachineLearning/metriche>`.

Quando più configurazioni risultano equivalenti entro l'incertezza della stima,
si applica per convenzione la **regola dell'errore standard**
(*one-standard-error rule*): si sceglie la più semplice fra le configurazioni
il cui errore dista dal minimo non più di un errore standard
{cite}`james2023introduction`. L'errore standard di una stima cross-validata è
la dispersione fra i $k$ fold divisa per $\sqrt{k}$, e quindi, con cinque fold,
è meno della metà della dispersione. Usare la dispersione al posto dell'errore
standard allarga di un fattore $2{,}2$ la fascia di tolleranza attorno al
minimo, e porta a scegliere un modello più semplice del necessario. La regola è
il rasoio di Occam applicato a una classifica di cui si conosce l'incertezza.

Infine, $\text{CV}_k$ è una stima valida dell'errore soltanto se le righe sono
**indipendenti** fra loro, così che una partizione casuale produca fold
indipendenti. Se più righe descrivono lo stesso soggetto (più visite dello
stesso paziente, più eventi dello stesso utente, più fotogrammi dello stesso
video), il rimescolamento mette righe quasi duplicate sia nel training sia
nella validazione, e il modello ritrova in validazione ciò che ha già visto in
addestramento.

La stima che ne risulta non è soltanto un po’ ottimista: è priva di
significato, e non dà alcun segnale d'allarme. Lo mostra un esperimento con
duecento soggetti, dieci misure quasi identiche per ciascuno e un'etichetta
assegnata a caso a ogni soggetto, così che non ci sia niente da imparare e
l'accuratezza vera sia $0{,}50$. Il classificatore è uno di quelli capaci di
memorizzare, il $k$-NN con un solo vicino:

```python
import numpy as np
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(0)
soggetto = np.repeat(np.arange(200), 10)              # dieci righe per soggetto
centro = rng.normal(size=(200, 5))
X_g = centro[soggetto] + rng.normal(0, 0.01, (2000, 5))  # quasi identiche
y_g = rng.integers(0, 2, 200)[soggetto]   # a caso: non c'è niente da imparare
uno = KNeighborsClassifier(n_neighbors=1)
mescolata = cross_val_score(uno, X_g, y_g,
                            cv=KFold(5, shuffle=True, random_state=0))
per_soggetto = cross_val_score(uno, X_g, y_g, cv=GroupKFold(5), groups=soggetto)
print(f"5-fold mescolata:    {mescolata.mean():.3f}")
print(f"5-fold per soggetto: {per_soggetto.mean():.3f}")
```

```text
5-fold mescolata:    1.000
5-fold per soggetto: 0.543
```

La validazione con le righe mescolate dichiara un classificatore perfetto;
quella raggruppata per soggetto scende a $0{,}543$, un valore compatibile con
l'oscillazione attorno a $0{,}5$ che duecento soggetti consentono. In questi
casi i fold vanno costruiti per soggetto (`GroupKFold`, `GroupShuffleSplit`).
Se invece le righe sono ordinate nel tempo valgono le considerazioni sui
{doc}`dati che cambiano </MachineLearning/dati-che-cambiano>`, cioè si usa
`TimeSeriesSplit` e non un rimescolamento.

`````

Nella {numref}`fig-cross-validation` la parte che si tende a trascurare è la
riga finale, che riporta la dispersione dei cinque punteggi, cioè quanto si
discostano dalla loro media; la si riassume con la deviazione standard.

La dispersione serve a non scambiare semplici oscillazioni per differenze vere,
ma va letta per quello che misura: quanto l'errore di *un* modello cambia da
una parte dei dati all'altra, in gran parte perché alcuni blocchi sono più
difficili di altri. Dice quindi quanto ci si possa fidare dell'errore di quel
modello.

Per confrontare due modelli, invece, si usano gli stessi blocchi per entrambi e
si confrontano gli errori blocco per blocco: la dispersione che conta è quella
delle differenze, di solito molto più piccola, perché la difficoltà di un
blocco pesa su tutti e due i modelli. Lo si vede sugli stessi dati delle curve
di apprendimento, con un modello lineare (`Ridge`).

```python
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import Ridge

# il test resta da parte fin dall'inizio, non lo tocchiamo più
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

modello = Ridge(alpha=1.0)   # alpha: quanto si fa pagare la complessità
scores = cross_val_score(modello, X_train, y_train, cv=5,
                         scoring="neg_mean_squared_error")  # 5-fold CV
print(f"errore medio di validazione: {-scores.mean():.3f}")
print(f"quanto ballano i cinque fold: {scores.std():.3f}")

# un secondo modello sugli stessi cinque blocchi: differenza fold per fold
altro = Ridge(alpha=300.0)
altri = cross_val_score(altro, X_train, y_train, cv=5,
                        scoring="neg_mean_squared_error")
diff = scores - altri
print(f"alpha=300: errore medio {-altri.mean():.3f}, "
      f"ballo dei cinque fold {altri.std():.3f}")
print(f"differenza fold per fold: {diff.round(3)}")
print(f"media {diff.mean():+.3f}, ballo della differenza {diff.std():.3f}")
```

```text
errore medio di validazione: 2.248
quanto ballano i cinque fold: 0.217
alpha=300: errore medio 2.268, ballo dei cinque fold 0.209
differenza fold per fold: [ 0.024  0.017  0.04   0.024 -0.004]
media +0.020, ballo della differenza 0.014
```

Con `alpha=1.0` la dispersione è $0{,}217$ su una media di $2{,}248$, poco meno
di un decimo, e dice quanto ci si possa fidare dell'errore di *questo* modello.
Per confrontarlo con `alpha=300.0` si sottraggono gli errori blocco per blocco.
La differenza (l'errore di `alpha=300.0` meno l'errore di `alpha=1.0`) vale in
media $+0{,}020$, con una dispersione di $0{,}014$, quindici volte più piccola
di quella dei singoli modelli. In quattro blocchi su cinque `alpha=300.0`
sbaglia di più.

Una differenza di due centesimi, qui, è un indizio e non una prova. I blocchi
condividono i dati di addestramento e non sono indipendenti, quindi dividere la
dispersione per $\sqrt{5}$ darebbe un'incertezza troppo piccola.

## Mettere un freno: la regolarizzazione

Un modo diretto per contrastare l'overfitting è impedire ai pesi di diventare
troppo grandi. Per vedere come, ricordiamo che addestrare un modello vuol dire
rendere minima la loss sui dati di addestramento.

La **regolarizzazione** (*regularization*) aggiunge alla loss un secondo
addendo, una **penalità** che cresce con la grandezza dei pesi, cioè dei numeri
per cui il modello moltiplica ogni caratteristica. Il modello non minimizza più
soltanto l'errore, ma la somma di errore e penalità. Aumentare un peso conviene
quindi solo se fa scendere l'errore *più* di quanto fa salire la penalità, e
smette di convenire quando serve soltanto ad avvicinarsi a un punto isolato.
L'intensità della penalità è fissata da un iperparametro, $\lambda$ (la lettera
greca *lambda*), che la moltiplica. Con $\lambda = 0$ non c'è alcun freno, con
$\lambda$ grande il freno è tirato.

Resta da stabilire come misurare la grandezza dei pesi. Le due scelte classiche
si chiamano **L1** e **L2**, dal nome delle norme che usano: la L1 somma i
valori assoluti dei pesi, la L2 somma i loro quadrati. Dalla scelta dipende
quali pesi restano diversi da zero dopo l'addestramento.

La regola che di solito si impara a memoria, «la L1 azzera i pesi inutili, la
L2 no», dipende in realtà dalla forma geometrica delle due penalità, e si può
disegnare.

Consideriamo un modello con due soli pesi, $w_1$ e $w_2$, e il piano dei
parametri: ogni punto del piano è una possibile scelta della coppia, e la loss
$\mathcal{L}$ assegna a ciascun punto un valore. Quando loss e penalità sono
convesse, come in questo caso, penalizzare i pesi equivale a vincolarli. In
altri termini, a ogni $\lambda$ corrisponde un tetto $t$ alla grandezza dei
pesi che dà la stessa soluzione, e viceversa. Il tetto è proprio la grandezza
dei pesi della soluzione penalizzata: imposto come vincolo, porta allo stesso
risultato.

La formulazione con il tetto ha il vantaggio di poter essere disegnata: il
tetto definisce una regione attorno all'origine, e il modello deve restare al
suo interno. Se la penalità somma i valori assoluti (la L1), la regione
ammessa è un rombo con i vertici sugli assi. Un punto sta nella regione quando
$|w_1| + |w_2|$ non supera il tetto, e i casi estremi, in cui un solo peso
prende tutto il tetto, sono i vertici. Se la penalità somma i quadrati
(la L2), la regione ammessa è un cerchio.

Senza vincolo la loss ha un minimo in un punto, e attorno a quel punto le curve
di livello, cioè gli insiemi di punti con la stessa loss, sono anelli
concentrici (ellissi, per una loss quadratica). Se il minimo cade fuori dalla
regione ammessa, il modello non lo può raggiungere, e la soluzione vincolata è
il punto della regione in cui la tocca il primo anello che si allarga a partire
dal minimo.

```{figure} ../figures/regolarizzazione-l1-l2.svg
:name: fig-l1-l2
:alt: "Due piani con i pesi w1 e w2 sugli assi. A sinistra la L1: la regione ammessa è un rombo con i vertici sugli assi, e le curve di livello dell'errore lo toccano proprio in un vertice, dove w1 è esattamente zero. A destra la L2: la regione è un cerchio, e il punto di contatto cade in una posizione qualsiasi del bordo, dove entrambi i pesi sono piccoli ma nessuno è zero."
:width: 96%

La differenza sta negli spigoli. A sinistra la regione ammessa dalla L1, un
rombo con i vertici sugli assi, e gli anelli dell'errore che la toccano in un
vertice, dove un peso è esattamente zero. A destra il cerchio della L2, che non
ha vertici e non privilegia nessuna direzione.
```

Un anello che si allarga incontra di norma il rombo in un vertice, come mostra
la {numref}`fig-l1-l2`, e i vertici del rombo stanno sugli assi, cioè nei punti
in cui uno dei due pesi vale esattamente zero. Questo accade tanto più spesso
quanto più basso è il tetto, e per questo la L1 azzera più pesi quando il freno
è più forte.

Un cerchio, invece, non ha vertici, e il primo contatto cade in un punto
qualunque del bordo, dove entrambi i pesi sono piccoli ma nessuno dei due è
nullo. In definitiva, [sommare i valori assoluti seleziona le caratteristiche e
sommare i quadrati no]{.pt-matita}, e la differenza dipende dalla forma della
regione ammessa.

`````{tab} Elementare

Il modello compra i suoi pesi, e la regolarizzazione gli assegna un budget.
Senza budget, per passare per ogni punto la curva deve piegarsi di scatto, e le
pieghe brusche richiedono pesi enormi di segno opposto, come $+1000$ e $-999$,
che quasi si annullano a vicenda: è così che nasce la curva contorta. Con un
tetto alla spesa il modello deve accontentarsi di pesi moderati, e con pesi
moderati le curve sono più morbide.

I listini dei prezzi sono due. Nel **Ridge** (la L2) ogni peso costa quanto il
suo quadrato, e i pesi diminuiscono tutti gradualmente, senza che nessuno
arrivi a zero: portare un peso da $0{,}1$ a $0$ fa risparmiare soltanto
$0{,}01$, troppo poco per rinunciare a un peso che serve ancora un po’.

Nel **Lasso** (la L1), invece, ogni peso costa quanto il suo valore assoluto, e
l'ultimo centesimo di peso costa quanto il primo. Per questo conviene sempre
azzerare un peso che non serve, e le caratteristiche inutili spariscono dalla
tabella. È lo stesso fatto che il rombo con i vertici sugli assi mostra con la
geometria.

Variando il budget si passa da uno all'altro dei due modi di sbagliare
incontrati al poligono. Con un budget quasi nullo tutti i pesi vanno a zero, e
il modello dà sempre la stessa risposta: è stabile, ma storto come il primo
tiratore. Con un budget illimitato torna la curva che si contorce. Il valore
giusto sta nel mezzo e non si può indovinare: se ne provano parecchi, e i
cinque compiti in classe della cross-validation dicono quale tenere.

Il budget ha senso solo se si pagano le cose giuste, e tutte con la stessa
moneta. La quota fissa che il modello somma a ogni previsione non si paga. Chi
prevede le temperature in gradi Kelvin, che sono i gradi Celsius più 273, ha
bisogno di una quota fissa più alta di 273 rispetto a chi le prevede in
Celsius; se quella quota si pagasse, il modello cambierebbe per una semplice
scelta dell'unità di misura.

La moneta, poi, è la stessa solo se le colonne stanno sulla stessa scala. Un
reddito di $30\,000$ euro contribuisce con $30$ punti alla previsione grazie a
un peso di $0{,}001$, mentre una percentuale del $5$ richiede un peso di $6$
per contribuire con altrettanti punti. Se ogni peso si pagasse allo stesso
prezzo, il freno lascerebbe quasi intatto il peso del reddito e schiaccerebbe
quello della percentuale. Per questo, prima di fare la spesa, le colonne si
riportano tutte sulla stessa scala: di ogni valore si guarda quanto si scosta
dalla media della sua colonna, e lo si divide per quanto quella colonna oscilla
di solito.

Il Lasso ha anche un capriccio: davanti a due colonne gemelle, che dicono quasi
la stessa cosa, ne compra una e lascia l'altra, e quale delle due scelga è
quasi un sorteggio, che cambia da un campione all'altro. Con i prezzi al
quadrato, invece, dividere un peso a metà fra le gemelle costa meno che darlo
tutto a una sola ($0{,}5^2 + 0{,}5^2$ fa $0{,}5$, contro $1$). Per questo, se
si paga un po’ con un listino e un po’ con l'altro, le gemelle entrano o
escono insieme.

Alcune colonne formano un gruppo per costruzione. Il colore di un'auto, ad
esempio, con quattro valori possibili, entra nel modello come quattro colonne
sì o no, una per colore (è la codifica one-hot della {doc}`sezione
sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>`). Il Lasso, però, compra
queste colonne una per una: può tenere «rosso» e lasciare «verde», come se il
colore contasse per le auto rosse e non per quelle verdi.

Lo stesso colore si può scrivere anche con tre colonne, togliendo quella del
verde, che fa da zero come in un termometro: un'auto verde ha tutte e tre le
colonne a no, e il peso del rosso dice quanto un'auto rossa vale più di una
verde. I dati sono gli stessi, eppure con questa scrittura il Lasso può
lasciare fuori colori diversi: la sua conclusione dipende dal modo di
scrivere i dati, non dai dati stessi.

Il **lasso a gruppi** (*group lasso*) vende come un pacchetto unico ogni gruppo
di colonne che descrivono la stessa cosa, come le colonne di un colore. Il
prezzo del pacchetto è la sua lunghezza, che si calcola come un'ipotenusa con
il teorema di Pitagora, con tanti cateti quanti sono i pesi: si sommano i
quadrati dei pesi e si prende la radice. Con due pesi da $0{,}3$ e $0{,}4$ la
somma dei quadrati è $0{,}09 + 0{,}16 = 0{,}25$, e il pacchetto, che ne è la
radice, è lungo $0{,}5$.

Il lasso a gruppi accorcia poi ogni pacchetto di una lunghezza fissa, come il
Lasso accorcia ogni peso della stessa quantità: un pacchetto più corto di
quella lunghezza sparisce del tutto, uno più lungo resta, e così ogni pacchetto
entra intero o resta fuori intero. All'interno di un pacchetto i pesi si
dividono la spesa come nel Ridge, e nessuno viene azzerato da solo.

La lunghezza tolta, però, cresce con la radice del numero di pesi che il
pacchetto contiene, e per quattro pesi è il doppio di quella tolta a un peso
solo. Questa crescita serve perché anche una colonna inutile riceve per caso un
piccolo peso, e quattro piccoli pesi formano un pacchetto più lungo di uno
solo: se la lunghezza tolta fosse uguale per tutti, un pacchetto grande
entrerebbe soltanto perché è grande.

I pacchetti li prepara chi scrive il modello, e il metodo li accetta come sono.
Se si mettono nello stesso pacchetto il colore e l'età dell'auto, i due entrano
ed escono insieme, anche se conta soltanto il colore. Se invece il pacchetto
dell'età contiene l'età, il suo quadrato e il suo cubo, e conta solo l'età, il
quadrato e il cubo non si possono scartare da soli. Per poterlo fare si
aggiunge un po’ del listino del Lasso: il pacchetto entra, ma al suo interno i
pesi inutili possono ancora andare a zero.

`````

`````{tab} Superiore

Alla loss $\mathcal{L}(\theta)$ si aggiunge un termine di penalità, moltiplicato
per un iperparametro $\lambda \ge 0$ che ne regola l'intensità. Per la
regressione **Ridge** (norma $\ell_2$) la funzione da minimizzare è

$$
\mathcal{L}_{\text{Ridge}}(\theta)
= \frac{1}{m}\sum_{i=1}^{m}\big(\hat{y}^{(i)}-y^{(i)}\big)^2
+ \lambda\sum_{j=1}^{n}\theta_j^{2},
$$

e per il **Lasso** (norma $\ell_1$) è

$$
\mathcal{L}_{\text{Lasso}}(\theta)
= \frac{1}{m}\sum_{i=1}^{m}\big(\hat{y}^{(i)}-y^{(i)}\big)^2
+ \lambda\sum_{j=1}^{n}|\theta_j| .
$$

Per $\lambda \to 0$ si torna al modello non regolarizzato (varianza alta),
mentre per $\lambda$ grande i pesi vengono schiacciati verso zero (bias alto).
In altri termini, $\lambda$ è l'iperparametro che regola il compromesso
bias-varianza, e si sceglie per cross-validation.

Sono gli spigoli della norma $\ell_1$ a rendere *sparse* le soluzioni del
Lasso, cioè ad annullare esattamente alcuni coefficienti, e a farne un
selettore automatico di caratteristiche. In particolare, per la regressione
logistica Ng {cite}`ng2004feature` dimostra che con la penalità $\ell_1$ il
numero di esempi necessari cresce soltanto come il logaritmo del numero di
caratteristiche irrilevanti, mentre per ogni algoritmo invariante per
rotazione, come la logistica con penalità $\ell_2$, nel caso peggiore cresce
almeno linearmente.

Se le colonne sono centrate, così che l'intercetta resti fuori dalla penalità,
Ridge ha una soluzione in forma chiusa,

$$
\hat{\theta}_{\text{Ridge}} = \big(\mathbf{X}^\top\mathbf{X} + m\lambda\,\mathbf{I}\big)^{-1}\mathbf{X}^\top\mathbf{y},
$$

dove il fattore $m$ deriva dalla media nella loss. Si noti che la matrice è
invertibile per ogni $\lambda>0$, anche con colonne collineari o con più
colonne che esempi, cioè nei casi in cui le equazioni normali degeneravano. Con
colonne ortogonali, cioè con $\mathbf{X}^\top\mathbf{X} = m\,\mathbf{I}$,
l'effetto delle due penalità si legge coefficiente per coefficiente a partire
dalla stima dei minimi quadrati $\hat{\theta}_j$. Ridge la divide,
$\hat{\theta}_j/(1+\lambda)$, e non la annulla mai; Lasso la accorcia di una
quantità fissa, $\operatorname{sign}(\hat{\theta}_j)\,\big(|\hat{\theta}_j| -
\lambda/2\big)_+$, con il cosiddetto **soft thresholding**, e annulla
esattamente ogni coefficiente il cui valore assoluto è sotto $\lambda/2$
{cite}`hastie2009elements`.

Le due penalità corrispondono anche a stime MAP: con rumore
$\mathcal{N}(0,\sigma^2)$ e prior $\theta_j \sim \mathcal{N}(0,\tau^2)$ si
ottiene Ridge con $\lambda = \sigma^2/(m\tau^2)$, mentre con un prior di
Laplace si ottiene il Lasso. Il Lasso non ha soluzione in forma chiusa, e in
scikit-learn si risolve per discesa coordinata.

Le formule sottintendono due ipotesi. La prima è che l'indice $j$ vada da $1$
a $n$, cioè corra sulle sole caratteristiche: l’intercetta non è penalizzata.
Se lo fosse, il modello dipenderebbe dall'origine scelta per $y$, e sommare una
costante a tutte le etichette (ad esempio misurarle in gradi Kelvin invece che
in Celsius, cioè aggiungere $273{,}15$) cambierebbe la soluzione, il che non ha
senso.

La seconda è che le caratteristiche siano standardizzate, perché la penalità
tratta allo stesso modo pesi che stanno su scale diverse. Il peso che
moltiplica un reddito in euro, ad esempio, è necessariamente piccolo, e la
penalità lo lascerebbe quasi intatto mentre schiaccia quello di una
percentuale. Vale la stessa avvertenza fatta per il k-NN nella {doc}`sezione
sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>`, ma qui il problema è meno
visibile, perché un modello regolarizzato male funziona comunque, soltanto
peggio. Poiché `Ridge` e `Lasso` non standardizzano da soli i dati,
vanno preceduti da uno `StandardScaler` all'interno di una `Pipeline`, la
catena di passaggi che scikit-learn tratta come un modello solo.

L’**Elastic Net** {cite}`zou2005regularization` somma le due penalità,
$\lambda\big(\alpha\sum_j|\theta_j| + \tfrac{1-\alpha}{2}\sum_j\theta_j^2\big)$,
e rimedia a un difetto preciso del Lasso. Fra due caratteristiche fortemente
correlate il Lasso ne tiene una sola, scelta in modo instabile (basta cambiare
il campione perché scelga l'altra), mentre il termine $\ell_2$ le fa entrare o
uscire insieme, con il cosiddetto *grouping effect*. Quando le caratteristiche
sono molte e correlate, l'Elastic Net è un punto di partenza ragionevole, da
confrontare in cross-validation con le due penalità pure.

Il simbolo $\alpha$ ha qui due ruoli diversi. Nella formula dell'Elastic Net è
il **rapporto di miscela** fra le due penalità ($\alpha = 1$ è Lasso puro,
$\alpha = 0$ è Ridge puro), e non ha alcun legame con la loro intensità, che
resta $\lambda$. Nel codice, invece, l'argomento `alpha` di `Ridge`, `Lasso` ed
`ElasticNet` fissa l’**intensità**, cioè il nostro $\lambda$, mentre la
miscela si chiama `l1_ratio`.

L'intensità del testo e quella del codice hanno lo stesso ruolo, ma non lo
stesso valore numerico, perché ogni formulazione divide per il numero di esempi
in un punto diverso. Qui la loss è
mediata sugli esempi e la penalità no, mentre `Ridge` non fa alcuna media e
`Lasso` divide per $2m$. A parità di soluzione vale quindi $\lambda =
\texttt{alpha}/m$ per il primo e $\lambda = 2\,\texttt{alpha}$ per il secondo.

Quando le colonne formano gruppi noti in anticipo (le colonne indicatrici di
una variabile categorica, i termini di un polinomio nella stessa variabile), il
Lasso li spezza. Sulle indicatrici tiene alcuni livelli e ne azzera altri, e
quali tenga dipende dalla codifica, ad esempio dal livello scelto come
riferimento, che è una convenzione e non una proprietà dei dati.

Il **group lasso**, proposto da Bakin {cite}`bakin1999adaptive` e studiato da
Yuan e Lin {cite}`yuan2006model`, tratta ogni gruppo come un'unità. Siano i
coefficienti divisi in blocchi $\theta_g$ di $p_g$ elementi, e siano
$\mathbf{X}_g$ le colonne del blocco $g$; la funzione da minimizzare è

$$
\mathcal{L}_{\text{gruppi}}(\theta)
= \frac{1}{m}\sum_{i=1}^{m}\big(\hat{y}^{(i)}-y^{(i)}\big)^2
+ \lambda\sum_{g}\sqrt{p_g}\,\lVert\theta_g\rVert_2 .
$$

La norma $\ell_2$ non elevata al quadrato ha uno spigolo nell'origine di ogni
blocco, e lo spigolo annulla il blocco intero; all'interno del blocco, invece,
la norma è rotonda e non annulla nessuna componente singolarmente.

Il fattore $\sqrt{p_g}$ mette alla pari blocchi di dimensione diversa. Un blocco
resta a zero finché
$\tfrac{2}{m}\lVert\mathbf{X}_g^\top\mathbf{r}_{-g}\rVert_2$ non supera
$\lambda\sqrt{p_g}$, dove $\mathbf{r}_{-g}$ è il residuo lasciato dagli altri
blocchi. Se le colonne del blocco non hanno alcun effetto, il membro di
sinistra cresce per puro caso come $\sqrt{p_g}$, e senza quel fattore un blocco
grande entrerebbe più spesso soltanto perché è grande. Con colonne ortonormali
la condizione, elevata al quadrato, confronta con una soglia la somma dei
quadrati spiegata dal blocco divisa per $p_g$, come il test $F$ dell'analisi
della varianza: è per questo che Yuan e Lin scelgono quel fattore.

Così, $p_g$ coefficienti tutti uguali ad $a$, che hanno
norma $a\sqrt{p_g}$, ricevono un termine di penalità pari a $p_g a$, lo stesso
che avrebbero nel Lasso presi uno per uno.

Se le colonne di ogni blocco sono ortonormali nella scala della media
($\mathbf{X}_g^\top\mathbf{X}_g = m\,\mathbf{I}$) e i blocchi sono ortogonali
fra loro, la soluzione si scrive blocco per blocco a partire dalla stima dei
minimi quadrati $\hat{\theta}_g$, come $\big(1 -
\lambda\sqrt{p_g}/(2\lVert\hat{\theta}_g\rVert_2)\big)_+\,\hat{\theta}_g$. È il
*soft thresholding* del Lasso, applicato alla norma del blocco invece che al
singolo coefficiente.

L'ortonormalità all'interno dei blocchi, che Yuan e Lin assumono in tutto il
lavoro, non serve soltanto a semplificare i calcoli. La norma
$\lVert\theta_g\rVert_2$ non cambia se la base del blocco ruota, ma cambia
sotto un cambio di base qualsiasi: soltanto con blocchi ortonormalizzati la
soluzione dipende dallo spazio generato dalle colonne, e non dai contrasti con
cui si è codificata la variabile. In particolare, una variabile a quattro
livelli ha tre gradi di libertà, e il suo $p_g$ è $3$. Su blocchi non
ortonormali il metodo seleziona ancora il blocco intero o niente, ma il valore
di $\lambda$ al quale lo seleziona torna a dipendere dalla codifica.

Quando l'ortonormalità vale soltanto all'interno dei blocchi, l'algoritmo di
Yuan e Lin applica la stessa formula a turno a ogni blocco, sul residuo
lasciato dagli altri. Nel caso generale la formula si usa come passo di un
metodo del gradiente prossimale, con la soglia $\lambda\sqrt{p_g}$
moltiplicata per il passo.

Il punto debole del metodo è la partizione, che viene assunta come corretta: un
blocco sbagliato entra o esce intero, e se in un blocco conta un solo termine
del polinomio entra comunque il blocco intero. Lo **sparse group lasso**
{cite}`simon2013sparse` rimedia a questo limite mescolando le due penalità con
un rapporto di miscela, come l'Elastic Net,

$$
\lambda\Big((1-\alpha)\sum_g\sqrt{p_g}\,\lVert\theta_g\rVert_2
+ \alpha\lVert\theta\rVert_1\Big),
$$

così che all'interno di un blocco selezionato le singole componenti si possano
ancora annullare. Sulle indicatrici di una variabile categorica, tuttavia, il
rimedio va interpretato con cautela: lì uno zero all'interno del blocco indica
che quel livello non si distingue dal livello di base, e quale sia il livello
di base dipende di nuovo dalla codifica.

`````

Confrontiamo il Lasso e il lasso a gruppi su una risposta che dipende da una
variabile numerica e dal colore (quattro valori, quindi quattro colonne sì/no),
mentre un'altra variabile numerica e la regione di provenienza (altre quattro
colonne) non hanno alcun effetto. Per trenta intensità del freno si controlla
se il Lasso prende qualche gruppo a metà, cioè ne tiene alcune colonne e ne
scarta altre, e quali colori tiene a un'intensità intermedia. Poi si prova il
lasso a gruppi a tre intensità, scritto in poche righe come una discesa del
gradiente seguita dall'accorciamento di ogni blocco.

```python
import numpy as np
from sklearn.linear_model import Lasso

rng = np.random.default_rng(0)
m = 400
def a_colonne(etichette, k):
    """Una variabile a k valori spezzata in k colonne sì/no, centrate (a media zero)."""
    D = np.eye(k)[etichette]
    return D - D.mean(axis=0)
colore = rng.integers(0, 4, m)                    # conta: rosso, verde, blu, giallo
regione = rng.integers(0, 4, m)                   # non conta
x1, x2 = rng.standard_normal(m), rng.standard_normal(m)
X = np.column_stack([x1, x2, a_colonne(colore, 4), a_colonne(regione, 4)])
gruppi = [[0], [1], [2, 3, 4, 5], [6, 7, 8, 9]]  # un gruppo per variabile
nomi = ["x1", "x2", "colore", "regione"]
y = 1.5 * x1 + np.array([0.0, 1.0, -1.0, 0.5])[colore] + rng.normal(0, 1, m)
y = y - y.mean()

def lasso_a_gruppi(X, y, lam, passi=3000):
    """Discesa del gradiente in cui, dopo ogni passo, ogni gruppo si accorcia per
    intero, e sotto una soglia sparisce (il block soft-thresholding): la penalità
    è lam per la radice della taglia del gruppo per la lunghezza dei suoi pesi."""
    theta = np.zeros(X.shape[1])
    # il passo è l'inverso della costante di Lipschitz del gradiente, 2 ||X||^2 / m:
    # con un passo così la discesa non diverge
    passo = len(y) / (2 * np.linalg.norm(X, 2) ** 2)
    for _ in range(passi):
        z = theta - passo * 2 * X.T @ (X @ theta - y) / len(y)
        for g in gruppi:
            norma = np.linalg.norm(z[g])
            soglia = passo * lam * np.sqrt(len(g))       # la penalità, scalata dallo stesso passo
            theta[g] = 0.0 if norma <= soglia else (1 - soglia / norma) * z[g]
    return theta

def a_meta(theta):
    """I gruppi di più colonne presi a metà: qualche colonna dentro, qualcuna fuori."""
    return [nomi[i] for i, g in enumerate(gruppi) if len(g) > 1
            and 0 < np.count_nonzero(theta[g]) < len(g)]

presi_a_meta = set()
for alpha in np.logspace(-3, 0, 30):              # trenta intensità, dal freno lieve al forte
    theta = Lasso(alpha=alpha, fit_intercept=False).fit(X, y).coef_
    presi_a_meta |= set(a_meta(theta))
print("Lasso: gruppi presi a metà per qualche intensità:", sorted(presi_a_meta))
theta = Lasso(alpha=0.1, fit_intercept=False).fit(X, y).coef_
colori = ["rosso", "verde", "blu", "giallo"]
print("Lasso con alpha 0.1, colori tenuti:",
      [c for c, t in zip(colori, theta[2:6]) if t != 0])
for lam in (0.01, 0.1, 1.0):
    theta = lasso_a_gruppi(X, y, lam)
    dentro = ", ".join(f"{nomi[i]} {np.linalg.norm(theta[g]):.2f}"   # la lunghezza del gruppo
                       for i, g in enumerate(gruppi) if np.any(theta[g] != 0))
    print(f"lasso a gruppi, lambda {lam}: dentro {dentro}; a metà {a_meta(theta)}")
```

```text
Lasso: gruppi presi a metà per qualche intensità: ['colore', 'regione']
Lasso con alpha 0.1, colori tenuti: ['verde', 'blu']
lasso a gruppi, lambda 0.01: dentro x1 1.56, x2 0.02, colore 1.49, regione 0.10; a metà []
lasso a gruppi, lambda 0.1: dentro x1 1.52, colore 1.13; a metà []
lasso a gruppi, lambda 1.0: dentro x1 1.08; a metà []
```

Per qualche intensità del freno il Lasso tiene alcune colonne del colore e ne
scarta altre, e fa lo stesso con la regione, che non ha alcun effetto. Con
`alpha` a $0{,}1$, ad esempio, tiene il verde e il blu: una selezione che
significa «il verde e il blu contano, il rosso e il giallo no», mentre nei dati
ogni colore sposta la risposta di una quantità sua.

Il lasso a gruppi, invece, per costruzione non prende mai un gruppo a metà. Con
il freno lieve tiene tutti i gruppi, compresi i due che non contano, con
lunghezze piccole ($0{,}02$ e $0{,}10$); al crescere di $\lambda$ escono prima
quei due, poi il colore, e ogni gruppo esce intero. La lunghezza dei gruppi che
restano diminuisce ogni volta che il freno aumenta: è lo stesso restringimento
del Lasso, applicato al blocco.

Si noti che il codice non ortonormalizza i gruppi, per restare vicino alle
colonne sì/no, e al colore assegna quattro colonne dove ne basterebbero tre. La
regola del tutto o niente non ne risente; ne risentono invece le intensità a
cui i gruppi escono.

### A salti o a poco a poco: scegliere le colonne

Prima dei freni continui come il Lasso, le colonne si sceglievano a salti: si
provavano alcuni sottoinsiemi di colonne e si teneva il migliore. La **selezione
del sottoinsieme migliore** (*best subset selection*) li prova tutti, e con $p$
colonne i sottoinsiemi sono $2^p$ (per ogni colonna due scelte, dentro o
fuori): già con venti colonne sono più di un milione. La **selezione in
avanti** (*forward stepwise selection*) costruisce invece una catena di
sottoinsiemi, aggiungendo a ogni passo la colonna che riduce di più l'errore, e
la cross-validation decide quante colonne tenere. Il confronto con il Lasso
mostra quando conviene il freno continuo e quando no.

`````{tab} Elementare

Scegliere a salti è come convocare una squadra: per ogni giocatore si decide se
è dentro o fuori, e chi è dentro gioca tutta la partita. Il freno continuo del
Lasso, invece, assegna a ogni giocatore un certo numero di minuti, e glieli
toglie un po’ alla volta.

Il difetto della scelta a salti è che la convocazione cambia per un nonnulla.
Bastano pochi esempi diversi perché, fra due giocatori simili, venga convocato
l'altro, e con lui cambia di colpo il modello intero, come una formazione in
cui un solo cambio ridistribuisce i ruoli di tutti. La scelta a salti è quindi
instabile, e l'instabilità si traduce in un errore maggiore sui dati nuovi.

Anche il Lasso può cambiare, da un campione all'altro, quale delle due colonne
gemelle tiene (è il suo capriccio). Quando i dati cambiano di poco, però, i
minuti passano dall'una all'altra poco alla volta, e poiché le gemelle dicono
quasi la stessa cosa l'elenco dei convocati può cambiare mentre la previsione
si sposta appena.

Il freno, a sua volta, ha un difetto: con un solo comando fa due cose, toglie
minuti a tutti e decide chi resta in panchina. Se è abbastanza forte da
lasciare fuori le riserve, toglie troppi minuti ai titolari; se è abbastanza
lieve da far giocare a pieno i titolari, lascia entrare qualche riserva che non
servirebbe.

La convocazione ha poi un costo nascosto, lo stesso delle mille persone che
lanciano una moneta dieci volte, fra le quali qualcuna sembra bravissima per
puro caso: chi prova migliaia di squadre sugli stessi dati ne trova sempre una
che su quei dati va bene per fortuna. Il merito che le si attribuisce è
gonfiato dalla ricerca stessa, anche se alla fine i convocati sono pochi:
conta quante squadre si sono provate per sceglierli, non quanti giocatori
scendono in campo.

Quando i dati sono chiari, con poco rumore, la squadra convocata bene è la più
precisa, perché chi gioca gioca a pieno; quando il rumore è forte conviene il
freno, perché una convocazione decisa sul rumore sbaglia di più. Nessuno dei due
vince sempre, mentre una via di mezzo funziona bene in tutti e due i casi: si
convoca con il freno, e poi lo si allenta per i convocati.

`````

`````{tab} Superiore

La selezione del sottoinsieme migliore risolve
$\min_\theta \lVert \mathbf{y} - \mathbf{X}\theta\rVert^2$ con il vincolo
$\lVert\theta\rVert_0 \le k$ sul numero di coefficienti non nulli. È un
problema combinatorio, NP-difficile in generale, che la programmazione intera
mista risolve con ottimalità certificata quando le colonne sono centinaia e gli
esempi migliaia. Sui tempi le fonti non concordano: secondo gli autori bastano
minuti per ogni $k$ {cite}`bertsimas2016best`, secondo chi ha ripetuto le prove
serve spesso un'ora o più per chiudere il certificato {cite}`hastie2020best`.
La selezione in avanti approssima il problema in modo avido (*greedy*), con
$O(p^2)$ adattamenti ai minimi quadrati lungo il cammino, mentre il Lasso ne è
il rilassamento convesso, con $\lVert\theta\rVert_1$ al posto di
$\lVert\theta\rVert_0$.

Breiman ha mostrato, con un argomento euristico e con simulazioni, che la
selezione del sottoinsieme è *instabile* (cambiare pochi esempi può cambiare il
sottoinsieme scelto), mentre la regressione ridge è stabile. L'instabilità pesa
sulla scelta della complessità: quando $k$ era scelto sull'errore vero, come con
una sfera di cristallo, il sottoinsieme batteva spesso la ridge, ma perdeva il
vantaggio quando $k$ andava scelto sui dati {cite}`breiman1996heuristics`.

Da questo punto di vista il Lasso si comporta come la ridge: a $\lambda$ fissato
la sua previsione $\mathbf{X}\hat{\theta}$ è una funzione continua di
$\mathbf{y}$, mentre quella del sottoinsieme migliore e della selezione in
avanti, a $k$ fissato, ha un salto quando $\mathbf{y}$ attraversa il confine
fra due insiemi attivi {cite}`hastie2020best`.

Il confronto sistematico di Hastie, Tibshirani e Tibshirani
{cite}`hastie2020best`, condotto per verificare le simulazioni di Bertsimas e
colleghi in cui il sottoinsieme migliore vinceva sempre, ha precisato il
quadro. A rapporto segnale/rumore alto la selezione del sottoinsieme migliore e
quella in avanti, che si comportano in modo simile, battono il Lasso: per non
restringere troppo i coefficienti veri, il Lasso sceglie un $\lambda$ piccolo e
accetta qualche falso positivo. A rapporto basso vince invece il Lasso.

Il punto di sorpasso cade attorno a $1{,}2$ con cento esempi e dieci colonne, e
attorno a $0{,}4$ con cinquecento esempi e cento colonne. Gli autori avvertono
che su dati osservazionali è già raro un rapporto di $1$, che corrisponde a un
modello che spiega metà della varianza di $y$, e che un rapporto di $6$ non si
incontra praticamente mai. Il **relaxed lasso**, che usa il Lasso per
selezionare le colonne e poi restringe meno i coefficienti, è competitivo in
tutti i regimi.

La scelta a salti ha infine un costo nascosto. I gradi di libertà effettivi
(*effective degrees of freedom*) di un modello sono la somma delle covarianze
fra ciascuna previsione e la sua etichetta, divisa per $\sigma^2$; per i minimi
quadrati su $k$ colonne fissate valgono esattamente $k$. Quando le colonne sono
scelte da una ricerca, però, i gradi di libertà superano di molto i $k$
coefficienti che restano, perché la ricerca stessa ha usato i dati. Quelli del
Lasso, invece, sono pari al numero atteso di coefficienti non nulli
{cite}`hastie2020best`.

`````

Confrontiamo le due strade su cento esempi con venti colonne, di cui cinque
hanno un effetto; le colonne sono tanto più correlate fra loro quanto più sono
vicine ($0{,}5^{|i-j|}$). Si usano tre rapporti segnale/rumore, con trenta
campioni per ciascuno. Il **rapporto segnale/rumore** (*signal-to-noise ratio*)
è la varianza della parte di $y$ spiegata dalle colonne divisa per la varianza
del rumore; sono varianze dei dati, da non confondere con la varianza del
modello.

La selezione in avanti sceglie quante colonne tenere con una cross-validation a
cinque blocchi, come fa `LassoCV` per l'intensità del freno, e nessuno dei due
metodi stima un'intercetta, che i dati non hanno. L'errore è misurato su dati
nuovi e diviso per la varianza del rumore: il valore migliore possibile è
quindi $1$, perché nessun modello può prevedere il rumore. Accanto all'errore il
programma stampa lo scarto fra i due metodi, con il suo errore standard, e il
numero medio di colonne che ciascuno tiene.

```python
import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold

m, p = 100, 20
S = 0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))   # correlazioni fra colonne vicine
beta = np.r_[np.ones(5), np.zeros(p - 5)]                          # contano le prime cinque

def dati(snr, rng):
    """m esempi per stimare, 2000 per misurare, rapporto segnale/rumore snr."""
    # Cholesky: trasforma colonne indipendenti in colonne con le correlazioni di S
    X = rng.standard_normal((m + 2000, p)) @ np.linalg.cholesky(S).T
    sigma = np.sqrt(beta @ S @ beta / snr)
    y = X @ beta + sigma * rng.standard_normal(m + 2000)
    return X[:m], y[:m], X[m:], y[m:], sigma

def minimi_quadrati(X, y, colonne):
    return np.linalg.lstsq(X[:, colonne], y, rcond=None)[0]

def in_avanti(X, y):
    """L'ordine in cui le colonne entrano: a ogni passo quella che riduce di più l'errore."""
    dentro, fuori = [], list(range(p))
    for _ in range(p):
        errori = [((y - X[:, dentro + [j]] @ minimi_quadrati(X, y, dentro + [j])) ** 2).sum()
                  for j in fuori]
        dentro.append(fuori.pop(int(np.argmin(errori))))
    return dentro

def in_avanti_cv(X, y):
    """In avanti, con il numero di colonne scelto dalla cross-validation."""
    errore = np.zeros(p)
    for tr, va in KFold(5).split(X):
        ordine = in_avanti(X[tr], y[tr])
        for k in range(1, p + 1):
            b = minimi_quadrati(X[tr], y[tr], ordine[:k])
            errore[k - 1] += ((y[va] - X[va][:, ordine[:k]] @ b) ** 2).sum()
    colonne = in_avanti(X, y)[:int(np.argmin(errore)) + 1]
    return colonne, minimi_quadrati(X, y, colonne)

print("rapporto   in avanti   Lasso   scarto           colonne tenute")
for snr in (0.25, 1.0, 6.0):
    avanti, lasso, n_avanti, n_lasso = [], [], [], []
    for r in range(30):                                  # trenta campioni per ogni rapporto
        X, y, Xt, yt, sigma = dati(snr, np.random.default_rng(r))
        colonne, b = in_avanti_cv(X, y)
        avanti.append(((yt - Xt[:, colonne] @ b) ** 2).mean() / sigma ** 2)
        # senza intercetta, come la selezione in avanti: i dati non ne hanno
        las = LassoCV(cv=5, fit_intercept=False).fit(X, y)
        lasso.append(((yt - las.predict(Xt)) ** 2).mean() / sigma ** 2)
        n_avanti.append(len(colonne))
        n_lasso.append(np.count_nonzero(las.coef_))
    d = np.array(avanti) - np.array(lasso)   # lo scarto, campione per campione
    es = d.std(ddof=1) / np.sqrt(len(d))     # e il suo errore standard
    print(f"{snr:8}{np.mean(avanti):12.2f}{np.mean(lasso):8.2f}",
          f"  {d.mean():+.3f} ± {es:.3f}",
          f"  {np.mean(n_avanti):.1f} contro {np.mean(n_lasso):.1f}")
```

```text
rapporto   in avanti   Lasso   scarto           colonne tenute
    0.25        1.13    1.09   +0.039 ± 0.010   2.2 contro 6.3
     1.0        1.19    1.12   +0.071 ± 0.011   5.1 contro 8.4
     6.0        1.09    1.12   -0.038 ± 0.011   5.6 contro 8.9
```

Con molto rumore e con rumore medio il Lasso sbaglia meno ($1{,}09$ contro
$1{,}13$, $1{,}12$ contro $1{,}19$); con i dati quasi privi di rumore la
situazione si rovescia, e la selezione in avanti arriva a $1{,}09$ contro
$1{,}12$. Su questi trenta campioni ogni scarto vale più di tre volte il suo
errore standard.

L'ultima colonna spiega perché il Lasso perde quando i dati sono chiari: tiene
in media quasi nove colonne, mentre quelle che contano sono cinque, e la
selezione in avanti ne tiene poco più di cinque. In piccolo, il risultato
coincide con quello del confronto molto più ampio di Hastie, Tibshirani e
Tibshirani: [il freno continuo conviene quando il rumore rende instabile ogni
selezione, la scelta a salti quando i dati sono abbastanza chiari da permettere
di selezionare bene]{.pt-matita}.

## Il rasoio di Occam

Alla base di tutte queste tecniche c'è un principio antico. Nel XIV secolo il
frate francescano **Guglielmo di Occam** enunciò quello che oggi chiamiamo
*rasoio*, riassunto in seguito nella formula *entia non sunt multiplicanda
praeter necessitatem*, «non moltiplicare le entità oltre il necessario». La
frase esatta non compare nei suoi scritti: la coniò un commentatore del
Seicento. Applicato ai modelli, il principio dice che, [a parità di capacità di
spiegare i dati, si sceglie il modello più semplice]{.pt-matita}.

La regolarizzazione traduce il rasoio di Occam in una formula: il parametro
$\lambda$ stabilisce quanto pesa la complessità, misurata qui come grandezza dei
pesi, così che il modello la accresca soltanto quando serve a ridurre l'errore.
La curva morbida del pannello centrale della {numref}`fig-overfitting` è la più
semplice fra quelle che descrivono bene i dati, e per questo è la scelta
migliore.

In generale, a parità di errore sui dati, è meno probabile che una regola
semplice si adatti ai dati per una coincidenza fortunata, e per questo la
semplicità aiuta a generalizzare. Che cosa si debba considerare semplice,
però, non si riduce al numero di parametri, come mostra la doppia discesa.

(sec-doppia-discesa)=

## Quando la U non basta: la doppia discesa

Il compromesso bias-varianza entra in contrasto con la pratica delle reti
profonde. Secondo la curva a U, oltre una certa complessità l'errore sui dati
nuovi risale. Una grande rete neurale per il riconoscimento di immagini (un
modello a strati, tema del {doc}`capitolo sulle reti neurali
</RetiNeurali/overview>`) ha però spesso più parametri che esempi di
addestramento, e può portare a zero l'errore di addestramento anche su
etichette assegnate a caso {cite}`zhang2017understanding`: interpola i dati,
cioè passa per tutti i punti, rumore compreso. Stando al compromesso
bias-varianza, una rete così dovrebbe generalizzare male, e invece spesso
generalizza bene.

```{figure} ../figures/double-descent.svg
:name: fig-double-descent
:alt: "Grafico con la capacità del modello, cioè il numero di parametri, in ascissa e l'errore in ordinata. L'errore di training scende e resta a zero. L'errore di test disegna prima la classica U del regime classico, con un minimo, poi risale fino a un picco in corrispondenza della soglia di interpolazione, e infine riscende in una seconda discesa nel regime sovraparametrizzato."
:width: 96%

La U descrive soltanto il primo tratto della curva. Oltre il picco, che cade
dove il modello ha appena la capacità sufficiente per memorizzare tutti gli
esempi, l'errore torna a scendere invece di continuare a salire.
```

Il picco della {numref}`fig-double-descent` si trova alla soglia di
interpolazione (*interpolation threshold*), dove il modello ha appena la
capacità di passare per tutti i punti; per un modello lineare nei parametri,
come un polinomio, ciò accade quando i parametri sono tanti quanti gli
esempi. In quel punto esiste una sola curva che passa per tutti i punti (con
dieci punti, un solo polinomio di nono grado, che ha dieci coefficienti), e per
riuscirci oscilla fortemente fra un punto e l'altro. Con più parametri
le curve che interpolano diventano infinite, e fra di esse ce n'è una regolare;
l'addestramento tende a scegliere una curva di questo tipo.

`````{tab} Elementare

Alcuni ricercatori hanno fatto ciò che i manuali sconsigliavano: hanno
continuato a ingrandire il modello *oltre* il punto in cui impara a memoria
ogni esempio. L'errore sul test, dopo essere risalito come previsto, è tornato
a scendere, e non per fortuna: il fenomeno è riproducibile, e si chiama
**doppia discesa** (*double descent*).

La curva dell'errore è quindi una U seguita da una seconda discesa. Il picco
sta nel punto di **interpolazione**, dove il modello riesce per la prima volta
a passare per tutti i punti (in matematica si dice *interpolare*) senza che gli
avanzi capacità.

[Fra le infinite curve che passano per tutti i punti, l'addestramento tende a
scegliere la meno contorta]{.pt-matita}. Per i modelli lineari il fatto è
dimostrato: la discesa del gradiente (la procedura vista con la retta di best
fit), se parte da zero e avanza a piccoli passi finché non
riproduce i dati, arriva alla curva con i pesi più piccoli. Per le reti
profonde è l'ipotesi più studiata, con buone prove sperimentali ma senza una
dimostrazione generale. I parametri in eccesso danno soprattutto questo: la
libertà di scegliere una soluzione morbida.

Il picco, poi, non compare soltanto ingrandendo il modello. Si vede anche
allungando l'addestramento, e perfino aumentando i dati: se il modello è vicino
al punto di interpolazione, altri esempi possono peggiorarne i risultati,
perché lo spingono proprio dove non ha margine. Non compare però
sempre: si vede soprattutto quando una parte delle risposte date per giuste è
sbagliata, e la penalità sui pesi grandi lo appiana.

Il consiglio pratico che ne deriva è uno solo: quando l'errore sui dati nuovi
ha toccato il fondo e ha ricominciato a salire, non è detto che si sia già
visto il risultato migliore, perché ingrandire ancora il modello, qualche
volta, lo migliora.

`````

`````{tab} Superiore

Il fenomeno è stato descritto in modo sistematico da Belkin e colleghi (2019)
{cite}`belkin2019reconciling`, e poi studiato sulle reti profonde da Nakkiran e
colleghi (2020) {cite}`nakkiran2020deep`.

La doppia discesa non si osserva soltanto al variare della dimensione del
modello, ma anche rispetto al *tempo di addestramento* (*epoch-wise*) e alla
*quantità di dati*. In quest'ultimo caso produce un effetto controintuitivo:
vicino al punto di interpolazione, aggiungere dati può peggiorare l'errore di
test.

Il rasoio di Occam resta valido, a condizione di cambiare il modo in cui si
misura la complessità. [Il numero di parametri è un pessimo indicatore della
complessità di una rete]{.pt-matita}, e la misura alternativa più studiata è
una norma della soluzione trovata, la stessa da cui partono i {doc}`bound di
norma della teoria dell'apprendimento </TeoriaApprendimento/garanzie-e-reti>`.

In due casi il legame fra l'algoritmo di addestramento e la soluzione scelta è
un teorema. Nei minimi quadrati con più parametri che esempi, la discesa del
gradiente inizializzata a zero, con un passo abbastanza piccolo, converge alla
soluzione interpolante di norma $\ell_2$ minima: è un fatto classico
dell'algebra lineare. Nella regressione logistica con dati separabili, la
direzione dei pesi converge a quella di massimo margine, come hanno dimostrato
Soudry e colleghi {cite}`soudry2018implicit`. Sulle reti profonde, invece,
questa preferenza dell'algoritmo, detta **bias implicito** (*implicit bias*), è
un'ipotesi con buone prove sperimentali: è assodato che «semplice» non si
misura in parametri, ma resta aperto in che cosa si misuri.

La doppia discesa si vede soprattutto con etichette rumorose, e la
regolarizzazione ne appiana il picco. Nakkiran e colleghi notano il legame con
il rumore sulle etichette («le osserviamo tutte con più forza dove le etichette
hanno del rumore»), ma subito dopo elencano i casi in cui il picco compare
anche con etichette prive di rumore, e ne mostrano almeno uno in cui il picco
resiste perfino all'arresto anticipato scelto nel modo migliore.

L'effetto della regolarizzazione risulta da un lavoro successivo dello stesso
gruppo {cite}`nakkiran2021optimal`: una penalità $\ell_2$ calibrata in modo
ottimale rende monotona la curva sui modelli lineari con dati isotropi, e
attenua il picco anche sulle reti.

Nel caso lineare il picco si può calcolare. Consideriamo $p$ colonne gaussiane
isotrope, $m$ esempi, $\gamma = p/m$, rumore di varianza $\sigma^2$ e segnale
$\lVert\boldsymbol\beta\rVert^2 = B^2$. La soluzione ai minimi quadrati di
norma minima coincide con l'unica soluzione per $\gamma<1$ e con
l'interpolante di norma $\ell_2$ minima per $\gamma>1$. Il suo rischio in
eccesso vale $\sigma^2\,\gamma/(1-\gamma)$ per $\gamma<1$ e
$B^2(1-1/\gamma)+\sigma^2/(\gamma-1)$ per $\gamma>1$, nel limite
$m,p\to\infty$ a $\gamma$ fisso {cite}`hastie2022surprises`.

Il rischio diverge in $\gamma=1$, dove il sistema
$\mathbf{X}\boldsymbol\beta=\mathbf{y}$ ha una sola soluzione e $\mathbf{X}$ è
quasi singolare, e per $\gamma\to\infty$ tende a $B^2$, il rischio del
predittore nullo. Si noti che in questo modello, con $\sigma^2=0$, il picco non
c'è: per questo la doppia discesa è più evidente con le etichette rumorose.

Restano diverse questioni aperte: quali architetture e quali regimi mostrino
la doppia discesa, e perché il bias implicito abbia la forma che ha. Il
consiglio pratico non cambia (misurare su dati mai visti, tenere il test
chiuso), ma si arricchisce di un'avvertenza: il primo minimo della curva di
validazione può non essere il migliore, e un modello che sembra troppo grande
merita comunque una prova.

`````

## Il biglietto vincente: a che serve tutta quella capacità

La doppia discesa mostra *che* le reti sovradimensionate generalizzano, ma non
spiega *perché*. A questa domanda un risultato sperimentale offre una risposta
sorprendentemente concreta.

Una rete neurale è composta da strati di nodi, e ogni nodo è collegato ai nodi
dello strato successivo; ogni collegamento ha un peso, uno dei parametri che
l'addestramento modifica (la {doc}`sezione sul percettrone
</RetiNeurali/percettrone>` lo spiega). I pesi iniziali si estraggono a caso:
se fossero tutti uguali, tutti i collegamenti di uno strato riceverebbero la
stessa correzione e resterebbero uguali per sempre, e la rete non potrebbe
specializzarsi.

Una rete grande ha milioni di pesi. **Potare** una rete (*pruning*) vuol dire
azzerare i pesi più piccoli in valore assoluto, che contano meno: toglierli
cambia di poco la risposta della rete, e ciò che resta è una **sottorete**.

```{figure} ../figures/lottery-ticket-hypothesis.svg
:name: fig-biglietto-vincente
:alt: "A sinistra una rete densa con tutte le sue connessioni disegnate in grigio. A destra la stessa rete con evidenziato un sottoinsieme molto più piccolo di connessioni e nodi, il biglietto vincente, che addestrato da solo a partire dalla propria inizializzazione originale raggiunge la stessa accuratezza della rete intera."
:width: 96%

Dentro la rete grande ce n'è una piccola che basta. La condizione decisiva
riguarda l'inizializzazione: la sottorete funziona solo se riparte dai *suoi*
pesi iniziali, quelli che aveva nella rete grande.
```

Secondo l’**ipotesi del biglietto vincente** (*lottery ticket hypothesis*),
dentro una rete grande c'è una sottorete piccola che basta a fare lo stesso
lavoro. A renderla interessante invece che ovvia è la condizione indicata nella
{numref}`fig-biglietto-vincente`. Se
la stessa sottorete viene inizializzata di nuovo a caso, infatti, non impara
altrettanto bene: il biglietto vincente è la combinazione fra la struttura
della sottorete e i valori iniziali dei suoi pesi. In questa interpretazione,
sovradimensionare una rete serve ad avere molti biglietti.

`````{tab} Elementare

Il punto di partenza è un paradosso noto da tempo. Prendi una rete addestrata
ed elimina i pesi più piccoli: puoi toglierne il $90\%$ quasi senza perdere
accuratezza. Se però costruisci da zero una rete piccola *con quella stessa
struttura* e la addestri, impara peggio. La potatura funziona solo dopo
l'addestramento, e nessuno sapeva spiegare bene perché.

Frankle e Carbin (2019) hanno provato una strada diversa. Dopo aver potato la
rete, invece di ripartire con nuovi pesi casuali, hanno riportato i pesi
rimasti ai valori casuali che avevano *all'inizio*, prima di qualsiasi
addestramento. Quella piccolissima sottorete, addestrata di nuovo da sola,
raggiunge l'accuratezza della rete intera. Il procedimento si può ripetere: si
pota ancora, si riportano ancora i pesi ai valori iniziali, e la sottorete
diventa ogni volta più piccola.

La rete grande, quindi, non serve tutta. Serve perché, fra i suoi milioni di
collegamenti inizializzati a caso, ne contiene per fortuna un sottoinsieme già
disposto bene per il compito, mentre il resto fa da impalcatura. Da qui il nome
di biglietto vincente: la rete grande è come un mazzo di biglietti della
lotteria comprati tutti insieme.

Le ricerche successive hanno corretto due punti, e conoscerli evita di
attribuire all'idea più di quanto dimostri. Il primo è che sulle reti grandi e
sui dati reali riportare i pesi fino all'inizio smette di funzionare: bisogna
tornare indietro un po’ meno, ai valori che i pesi avevano dopo qualche
iterazione di addestramento. Il biglietto, quindi, prende forma nelle prime
fasi dell'addestramento, invece di essere già pronto all'inizio.

Il secondo è che, per trovare il biglietto, la rete intera va comunque
addestrata, e più di una volta: l'ipotesi aiuta a capire a che cosa servano
tutti quei parametri, ma non è una scorciatoia per addestrare reti piccole.

`````

`````{tab} Superiore

La procedura {cite}`frankle2019lottery` è l’**iterative magnitude pruning**: si
memorizza l'inizializzazione $\theta_0$, si addestra la rete, si elimina una
frazione dei pesi più piccoli in valore assoluto, si riportano i pesi rimasti ai
valori in $\theta_0$, si addestra di nuovo, e si ripete. Le sottoreti trovate
avevano spesso meno del $10$–$20\%$ dei pesi della rete di partenza, e
raggiungevano l'accuratezza della rete intera in un numero comparabile di
iterazioni.

Il risultato è più fragile di come viene spesso citato. Su larga scala,
anzitutto, la procedura va corretta, e la correzione non si trova nel lavoro
del 2019, ma in uno successivo di Frankle e Carbin con Dziugaite e Roy
{cite}`frankle2020linear`: su reti profonde e dataset grandi il riavvolgimento a
$\theta_0$ smette di funzionare, e si riavvolge invece a un $\theta_k$,
ottenuto dopo qualche iterazione di addestramento (*rewinding* tardivo). Il
biglietto, quindi, non è del tutto presente all'inizializzazione, ma si forma
nelle prime fasi dell'addestramento.

La procedura, poi, non è un metodo pratico di compressione, perché per
*trovare* il biglietto bisogna addestrare la rete intera, e più volte. Il suo
valore è conoscitivo e non computazionale: dice qualcosa su che cosa faccia la
sovraparametrizzazione. Per comprimere una rete si usano la potatura
strutturata e la quantizzazione, che sono il tema del {doc}`capitolo
sull'efficienza </Efficienza/overview>`.

Il biglietto vincente porta comunque alla stessa conclusione della doppia
discesa: il numero di parametri è una cattiva misura della complessità. La
doppia discesa lo mostra dall'esterno, osservando la curva dell'errore; il
biglietto vincente lo mostra dall'interno, osservando quali parti della rete
contribuiscono al risultato.

`````

In definitiva, doppia discesa e biglietto vincente non invalidano il quadro
classico, ma mostrano che [la complessità di un modello non si misura contando
i parametri]{.pt-matita}. Tenere il test chiuso, misurare l'errore su dati mai
visti e penalizzare la complessità restano regole valide come prima.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello può sbagliare in due modi opposti. Può essere troppo rigido, come
  una retta dove serviva una curva, e allora sbaglia già sugli esempi di
  studio; oppure troppo flessibile, come una curva che passa per ogni punto,
  rumore compreso, e allora prende dieci e lode sugli esempi di studio ma
  sbaglia di molto sui casi nuovi. Il secondo errore è l’*overfitting*, cioè
  l'imparare a memoria.
- Se si addestra il modello molte volte su dati sempre nuovi e le risposte sono
  tutte spostate dalla stessa parte, il difetto è di mira (il *bias*); se sono
  sparse, il difetto è di stabilità (la *varianza*). Si correggono in modi
  opposti. Se si mette la flessibilità del modello in ascissa, l'errore sui
  dati nuovi disegna una U, e si sceglie il modello che sta sul fondo.
- Prima di spendere per raccogliere altri dati, si guardano le curve di
  apprendimento: si addestra il modello con un numero crescente di esempi e si
  osserva l'errore. Se l'errore sugli esempi di studio e quello sui casi nuovi
  si sono già avvicinati e non scendono più, altri dati non servono e va
  cambiato modello; se fra i due resta un divario, i dati in più servono.
- Per accorgersi dell'overfitting bisogna misurare l'errore su dati che il
  modello non ha usato: i dati si dividono in tre parti, per lo studio, per le
  prove e per l'esame. L'esame (il *test*) si apre una sola volta, alla fine:
  ogni sbirciata lo consuma, e il voto diventa più generoso del vero. Anche la
  preparazione dei dati (riportare le colonne su una scala comune, riempire le
  caselle vuote) va fatta guardando soltanto la parte di studio.
- Con pochi dati conviene la cross-validation: i dati di studio si dividono in
  cinque blocchi e a turno uno di essi fa da prova, come cinque compiti in
  classe su cinque parti diverse del programma invece di una sola
  interrogazione. Contano la media dei cinque voti e quanto i voti sono diversi
  fra loro. Il metodo vale però solo se i cinque compiti chiedono cose diverse:
  se lo stesso soggetto compare in più righe, le sue righe vanno tenute tutte
  nello stesso blocco.
- Per frenare la memorizzazione si dà un prezzo alla complessità: il modello
  può usare pesi grandi solo se gli conviene. Se la spesa si conta sui valori
  assoluti, alcuni pesi vanno a zero e le caratteristiche inutili spariscono;
  se si conta sui quadrati, i pesi diventano tutti più piccoli. Le colonne che
  formano un gruppo si pagano come un pacchetto, che entra o esce intero, e i
  pacchetti li prepara chi scrive il modello.
- Scegliere le colonne a salti (dentro o fuori) è instabile: basta poco per
  cambiare la scelta. La scelta a salti conviene quando i dati sono chiari,
  mentre con molto rumore è migliore il freno continuo; convocare con il freno
  e poi allentarlo funziona bene in tutti e due i casi.
- Il principio che sta sotto tutto questo è il rasoio di Occam: a parità di
  capacità di spiegare i dati, si sceglie la spiegazione più semplice. Il
  principio vale anche per la doppia discesa (oltre il punto in cui il modello
  impara tutto a memoria, ingrandirlo ancora torna a migliorarne i risultati),
  purché «semplice» voglia dire pesi piccoli e non pochi pesi. Per i
  modelli lineari è dimostrato che l'addestramento sceglie i pesi più piccoli;
  per le reti profonde è l'ipotesi più studiata.
- C'è anche una risposta alla domanda «a che cosa servono tutti quei
  parametri?»: dentro una rete grande ce n'è una piccola già disposta bene per
  il compito, che funziona però solo se riparte dai valori che aveva
  all'inizio, o da quelli di poco dopo quando la rete è molto grande. Trovarla
  richiede più calcolo che addestrare la rete intera, quindi è un modo di
  capire, non di risparmiare.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Underfitting: il modello è troppo semplice e sbaglia già sul training (bias
  alto). Overfitting: il modello è troppo flessibile, memorizza il rumore, ed è
  ottimo sul training ma pessimo sui dati nuovi (varianza alta).
- In funzione della complessità, l'errore di test ha forma a U, e il suo minimo
  realizza il compromesso bias-varianza. Oltre il punto di interpolazione,
  però, la curva può tornare a scendere (doppia discesa): il numero di
  parametri è un pessimo indicatore della complessità di una rete.
- Il biglietto vincente osserva lo stesso fatto dall'interno: una rete grande
  contiene una sottorete piccola che, riportata ai propri pesi iniziali (o,
  sulle reti grandi, a quelli di poche iterazioni dopo), si addestra bene
  quanto la rete intera. Trovarla richiede di addestrare la rete intera più
  volte: il risultato ha valore conoscitivo, non di compressione.
- La decomposizione bias-varianza è un'identità della loss quadratica: per la
  loss 0-1 i due termini restano un vocabolario, non un'aritmetica.
- I dati si dividono in train / validation / test. Il test si usa una sola
  volta, alla fine, altrimenti la stima diventa ottimista. Ogni trasformazione
  che *impara* dai dati (scaler, imputazione, selezione) si calcola sul solo
  training: calcolarla su tutti i dati è la forma di *leakage* che non dà
  avvisi.
- La k-fold cross-validation fa la media di $k$ validazioni su fold diversi, e
  dà una stima più stabile quando i dati sono pochi. La stima vale se le righe
  sono indipendenti: con righe raggruppate per soggetto servono `GroupKFold`,
  con righe ordinate nel tempo `TimeSeriesSplit`.
- La regolarizzazione (Ridge $\ell_2$, Lasso $\ell_1$) limita la complessità
  con una penalità $\lambda$ sui pesi. Il Lasso azzera le caratteristiche
  inutili, il group lasso ($\sum_g\sqrt{p_g}\lVert\theta_g\rVert_2$) interi
  blocchi dichiarati in anticipo, e lo fa indipendentemente dalla codifica solo
  se i blocchi sono ortonormalizzati.
- La selezione discreta (sottoinsieme migliore, selezione in avanti) è
  instabile, e la sua previsione ha dei salti dove quella del Lasso è continua.
  A rapporto segnale/rumore basso vince il Lasso, a rapporto alto (raro sui
  dati osservazionali) vince la selezione, e il relaxed lasso è competitivo in
  tutti e due i regimi.
- Il rasoio di Occam resta valido se la complessità non si misura contando i
  parametri: sui modelli lineari è dimostrato che la discesa del gradiente ha
  un *bias implicito* verso soluzioni di norma piccola, mentre sulle reti
  profonde questo bias è l'ipotesi più studiata.
```

`````
