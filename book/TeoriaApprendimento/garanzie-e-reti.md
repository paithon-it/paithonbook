---
titolo_ricerca: "Generalizzazione nelle reti: dove le garanzie non arrivano"
descrizione: "Perché le garanzie classiche dicono poco sulle reti neurali: una
  rete che impara qualunque etichettatura e le piste per spiegare la
  generalizzazione."
---
# Quello che le garanzie non spiegano

Le garanzie incontrate finora hanno tutte la stessa forma: l'errore vero non
supera l'errore sugli esempi più un termine che misura la ricchezza della
famiglia di regole. Per una rete neurale questo termine si può stimare con la
{doc}`complessità di Rademacher <rademacher-margine>`, cioè addestrando la rete
su etichette casuali. Eseguita sulle reti che si usano davvero nella pratica,
questa prova è diventata l'esperimento più discusso della teoria
dell'apprendimento degli ultimi anni.

Nel 2017 Chiyuan Zhang, Samy Bengio, Moritz Hardt, Benjamin Recht e Oriol
Vinyals presero le migliori reti neurali per la classificazione delle immagini
e le addestrarono su etichette assegnate a caso {cite}`zhang2017understanding`.
Le reti impararono senza fatica tutte le etichette, o quasi. Il titolo del
lavoro, tradotto in italiano, era «capire il deep learning richiede di
ripensare la generalizzazione», e la tesi degli autori era che le reti
funzionano bene su esempi nuovi per ragioni che la teoria non aveva ancora
chiarito.

## Una rete che impara qualunque etichettatura

`````{tab} Elementare

Uno studente, che qui fa la parte della rete neurale, prepara un esame a quiz.
La sua famiglia di regole è l'insieme di tutto ciò che sarebbe capace di
imparare. Lo studente riceve un foglio con trecento domande, ciascuna con dieci
risposte possibili e con quella giusta segnata accanto, e impara tutte le
risposte. All'esame, su domande nuove dello stesso tipo, risponde correttamente
a novantacinque su cento.

Poi gli si dà un secondo foglio, con le stesse domande e con le risposte
rimescolate a caso. Lo studente impara anche queste, tutte quante, in un tempo
solo circa sei volte più lungo di prima. Ci si aspetterebbe un tempo
lunghissimo, perché sono trecento risposte senza senso da imparare a memoria.
All'esame, però, sulle domande nuove fa poco meglio di chi tira a indovinare.

Sullo stesso studente si può fare anche la prova delle monete: gli si dà un
terzo foglio, in cui ogni risposta è un sì o un no deciso dal lancio di una
moneta. Lo studente impara qualunque sequenza di sì e di no gli venga data, e
per la garanzia questo è il risultato peggiore possibile.

Con il foglio vero e con quello rimescolato lo studente è lo stesso, con la
stessa memoria e la stessa capacità. Tutte le garanzie precedenti guardano solo
quanto è capace lo studente, e quindi nei due casi dicono la stessa cosa, cioè
niente. Eppure con il primo foglio lo studente va benissimo. [La differenza,
allora, non può dipendere dalla sua capacità: deve dipendere dal foglio che ha
studiato e dal modo in cui lo ha studiato]{.pt-matita}.

Il foglio conta anche in un modo meno evidente. Nel rimescolamento alcune
risposte sono rimaste per caso al loro posto, circa una su dieci, perché le
risposte possibili erano dieci. All'esame lo studente indovina più o meno la
stessa proporzione di risposte, cioè quella che otterrebbe tirando a caso.

Se invece ogni risposta del foglio è sbagliata di proposito, e non è mai quella
giusta, lo studente impara lo stesso il foglio, ma all'esame fa peggio di chi
tira a indovinare. Ha imparato infatti l'unica cosa vera che quel foglio
diceva, cioè che la risposta giusta non è mai quella segnata. Sulle domande
nuove, che somigliano a quelle del foglio, evita quindi proprio la risposta
giusta.

Per andare bene con il foglio vero lo studente non ha avuto bisogno di nessun
freno, cioè di nessuno degli accorgimenti con cui la
{doc}`regolarizzazione </MachineLearning/overfitting-validazione>` scoraggia un
modello dall'imparare a memoria. Freni di questo tipo a volte aiutano, ma non
sono loro a fare la differenza.

`````

`````{tab} Superiore

Gli esperimenti di Zhang e colleghi, condotti su CIFAR-10 con architetture
standard addestrate con SGD, stabiliscono tre fatti. In primo luogo, le reti
«adattano facilmente un'etichettatura casuale dei dati di addestramento» fino
all'errore zero, e ci riescono anche quando le immagini sono sostituite da
rumore privo di struttura. Su ImageNet, con un milione di etichette casuali su
mille classi, Inception v3 raggiunge il $95{,}2\%$ di accuratezza top-1
sull'insieme di addestramento, senza alcuna taratura degli iperparametri. In
secondo luogo, l'ottimizzazione resta facile: rispetto alle etichette vere, il
tempo di addestramento cresce «solo di un piccolo fattore costante». In terzo
luogo, la regolarizzazione esplicita «può migliorare la generalizzazione, ma
non è né necessaria né da sola sufficiente a controllarla».

Agli esperimenti gli autori affiancano una costruzione: una rete ReLU a due
strati con $2m+n$ pesi realizza qualunque etichettatura di $m$ esempi in
$\mathbb{R}^n$. Per i trecento esempi dell'esperimento sulle cifre, che stanno
in $\mathbb{R}^{64}$, bastano quindi $664$ pesi, mentre la rete usata ne ha
$38\,410$. Nel teorema 1 di Zhang e colleghi la notazione è diversa: il numero
di esempi si chiama $n$ e la dimensione $d$.

Le conseguenze per i limiti di Rademacher e VC sono immediate. Supponiamo che
l'architettura realizzi qualunque etichettatura di $S$, e sia
$\mathcal{H}\subseteq\{-1,+1\}^{\mathcal{X}}$ la famiglia dei classificatori
binari che essa realizza, ottenuti prendendo il segno di un'uscita. Allora il
sup nella definizione di $\hat{\mathfrak{R}}_S(\mathcal{H})$ vale $1$ per ogni
$\boldsymbol\sigma$, per cui $\hat{\mathfrak{R}}_S(\mathcal{H})=1$, e il limite
di Rademacher diventa $R(h)\le\hat{R}_S(h)+1+\dots$: un limite vuoto, che non
esclude alcun valore dell'errore vero. Lo stesso accade al limite VC, perché una
famiglia che realizza tutte le etichettature di $m$ punti li frantuma, e ha
quindi dimensione VC almeno $m$.

Per le funzioni di attivazione in uso, tuttavia, la dimensione VC di
un'architettura fissata resta finita, e il teorema fondamentale continua a
valere: la famiglia è apprendibile. La garanzia, però, richiede un numero di
esempi proporzionale alla dimensione VC, che è già maggiore del numero di
esempi disponibili. Per le reti ReLU con $W$ pesi e $L$ strati la dimensione VC
è al più dell'ordine di $WL\log W$, ed esistono architetture che raggiungono
una dimensione dell'ordine di $WL\log(W/L)$ {cite}`bartlett2019nearly`. Per la
rete dell'esperimento sulle cifre, che ha $38\,410$ pesi in $L=2$ strati ed è
addestrata su $300$ esempi, $WL\log_2 W$ vale circa un milione, costanti a
parte.

Ancora più importante del fatto che questi limiti siano laschi è un'altra loro
proprietà: hanno lo stesso valore per le etichette vere e per quelle casuali,
perché dipendono solo da $\mathcal{H}$ e da $S$. Per questo non possono
distinguere il caso in cui la rete generalizza da quello in cui non
generalizza. [Una spiegazione deve quindi dipendere dall'ipotesi $h_S$
effettivamente trovata, cioè dall'algoritmo, oppure dalla distribuzione che ha
prodotto le etichette]{.pt-matita}.

`````

Ripetiamo l'esperimento in scala ridotta, con una rete a un solo strato
nascosto di 512 unità (il modello del {doc}`capitolo sulle reti neurali
</RetiNeurali/overview>`, qui preso già pronto dalla libreria) e con trecento
cifre scritte a mano. La rete si addestra finché non classifica correttamente
tutti gli esempi, e l'addestramento si ripete con le etichette vere, con le
stesse etichette rimescolate, con etichette scelte di proposito sbagliate e
infine con segni $\pm1$ estratti a caso, che servono a stimare la complessità
di Rademacher della rete.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = load_digits(return_X_y=True)                  # cifre scritte a mano, 8x8
X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=300, random_state=0)
rng = np.random.default_rng(0)

def addestra_finche_impara(etichette, classi, tetto=2000):
    """Epoche su epoche finché la rete non indovina tutti gli esempi."""
    rete = MLPClassifier(hidden_layer_sizes=(512,), alpha=0.0,
                         learning_rate_init=0.01, batch_size=50, random_state=0)
    for epoca in range(1, tetto + 1):
        rete.partial_fit(X_tr, etichette, classes=classi)
        if rete.score(X_tr, etichette) == 1.0:
            break
    return rete, epoca

rimescolate = rng.permutation(y_tr)                  # le stesse etichette, in disordine
sbagliate = (y_tr + rng.integers(1, 10, size=len(y_tr))) % 10   # mai quella giusta
print(f"etichette rimaste giuste nel rimescolamento: {(rimescolate == y_tr).mean():.1%}")
for nome, etichette in (("vere", y_tr), ("rimescolate", rimescolate),
                        ("sempre sbagliate", sbagliate)):
    rete, epoche = addestra_finche_impara(etichette, np.arange(10))
    print(f"etichette {nome:>16}: addestramento {rete.score(X_tr, etichette):.1%},"
          f" prova {rete.score(X_te, y_te):.1%}, {epoche} epoche")

# la complessità di Rademacher della rete su questi 300 esempi: segni tirati a sorte
correlazioni = []
for _ in range(3):
    sigma = rng.choice([-1, 1], size=len(y_tr))
    rete, _ = addestra_finche_impara(sigma, np.array([-1, 1]))
    correlazioni.append(np.mean(sigma * rete.predict(X_tr)))
print(f"correlazione con i segni casuali, tre sorteggi: {np.round(correlazioni, 2)}")
```

```text
etichette rimaste giuste nel rimescolamento: 11.7%
etichette             vere: addestramento 100.0%, prova 95.2%, 7 epoche
etichette      rimescolate: addestramento 100.0%, prova 11.8%, 43 epoche
etichette sempre sbagliate: addestramento 100.0%, prova 1.9%, 42 epoche
correlazione con i segni casuali, tre sorteggi: [1. 1. 1.]
```

Con le etichette vere la rete impara tutti gli esempi in sette epoche (un'epoca
è un passaggio completo sui trecento esempi) e sui dati nuovi classifica
correttamente il $95{,}2\%$ dei casi. Con le etichette rimescolate impara
ugualmente tutto, in un tempo sei volte maggiore, ma sui dati nuovi scende
all’$11{,}8\%$, poco sopra il dieci per cento, che è la soglia del caso. Nel
rimescolamento, del resto, l’$11{,}7\%$ delle etichette era rimasto giusto per
sorte. Con le etichette sempre sbagliate, infine, la rete scende sui dati nuovi
all’$1{,}9\%$, sotto la soglia del caso.

La correlazione con i segni casuali, stimata sulle tre estrazioni, è la
complessità di Rademacher della rete su quei trecento esempi. Vale $1$, il
massimo possibile, perché la rete riproduce tutti i segni di ogni estrazione, e
con questo valore ogni garanzia che dipenda solo dalla famiglia diventa
vuota. Per molte famiglie, trovare la regola che si accorda meglio con dei
segni casuali è un calcolo intrattabile, cioè troppo lungo per essere eseguito.
Per una famiglia ricca come questa, invece, il calcolo è facile: basta
addestrare la rete finché non riproduce tutti i segni.

## Dove cercare la spiegazione

Se la ricchezza della famiglia non spiega la differenza, la spiegazione va
cercata in qualcosa che cambia fra le etichette vere e quelle casuali. Le piste
più seguite esaminano la soluzione trovata, la sua solidità e il modo in cui
l'algoritmo la raggiunge, ma nessuna dà ancora una risposta completa.

`````{tab} Elementare

Una prima pista guarda quanto è complicato ciò che lo studente ha imparato. Per
il foglio vero gli bastano poche regole semplici, perché le risposte giuste
seguono un criterio; per il foglio rimescolato deve ricordare trecento
risposte una per una. Se si misura quanto è complicata la soluzione che ha
trovato davvero, e non quanto avrebbe potuto esserlo, i due casi si
distinguono.

Per questa misura si riprende l'idea della strada larga delle SVM, applicata
questa volta a una rete. Per ogni domanda la rete assegna un punteggio a
ciascuna risposta possibile, e il suo margine su quella domanda è il distacco
fra il punteggio della risposta giusta e il punteggio più alto fra le risposte
sbagliate.

Nella SVM contava la larghezza della strada rispetto all'ingombro dei punti.
Nella rete conta il distacco rispetto alla grandezza dei pesi, i numeri che
l'addestramento regola dentro la rete. Il confronto con i pesi serve perché
pesi più grandi possono ingrandire qualunque distacco. Per ottenere lo stesso
distacco con le risposte a caso i pesi devono crescere molto di più, e la
misura, cioè quanto è complicata la soluzione, diventa più grande.

Una seconda pista guarda quanto è salda la preparazione. Si confonde un po’ lo
studente, cambiandogli a caso qualche ricordo: ne nasce una sua copia appena
diversa. Se anche tutte queste copie continuano ad andare bene, la sua bravura
non è un colpo di fortuna.

Per tutte quelle copie insieme, invece che per uno studente solo, si può
calcolare una garanzia, e su una rete vera questa garanzia dà finalmente numeri
che dicono qualcosa: promette meno di un errore su sei, mentre la rete ne
commette uno su trenta.

L'ultima pista guarda il modo di studiare. Lo studente parte da una mente
sgombra, procede a piccoli passi e si ferma alla prima spiegazione che si
accorda con tutto il foglio. Quando si ferma, quindi, ha cambiato le proprie
idee il meno possibile. Fra le infinite spiegazioni possibili, quella che si
allontana meno dalla mente sgombra di partenza tende a essere la più semplice.
Per questo un modello con molti più parametri del necessario può andare bene
lo stesso sugli esempi nuovi, e la stessa ragione spiega anche la
{ref}`doppia discesa <sec-doppia-discesa>`. Per le reti profonde, però, si
tratta di una congettura sostenuta da buone prove, non di un risultato
dimostrato.

`````

`````{tab} Superiore

**Limiti di norma e di margine.** Bartlett, Foster e Telgarsky
{cite}`bartlett2017spectrally` dimostrano un limite di generalizzazione
multiclasse che cresce con la **complessità spettrale** (*spectral complexity*)
della rete, normalizzata per il margine. Questa quantità è il prodotto delle
norme spettrali delle matrici dei pesi, che è una costante di Lipschitz della
rete, moltiplicato per un fattore correttivo e diviso per il margine di
classificazione.

Il risultato estende alle reti il limite di margine delle funzioni lineari, e
appartiene al filone aperto da Bartlett nel 1998, quando mostrò che a contare è
la grandezza dei pesi e non la dimensione della rete
{cite}`bartlett1998sample`. Questo limite ha la proprietà che mancava ai limiti
che dipendono soltanto da $\mathcal{H}$ e da $S$: dipende dai pesi trovati.

Negli esperimenti degli autori, con AlexNet addestrata con SGD su MNIST e su
CIFAR-10, il limite, le costanti di Lipschitz e l'eccesso di rischio sono
direttamente correlati, e con le etichette casuali crescono tutti. Questo
suggerisce che SGD scelga predittori la cui complessità cresce con la
difficoltà del compito. Il valore numerico del limite, però, resta lontano
dall'errore osservato.

**PAC-Bayes.** Invece di una sola ipotesi consideriamo una distribuzione $Q$
sui pesi. Il limite PAC-Bayes, proposto da McAllester alla fine degli anni
Novanta {cite}`mcallester1999some` e poi raffinato in molte varianti, controlla
il rischio medio della rete stocastica per mezzo del suo rischio empirico
medio. Nella forma usata da Dziugaite e Roy {cite}`dziugaite2017computing`,
con probabilità almeno $1-\delta$ vale, per tutte le $Q$ simultaneamente,

$$
\mathrm{kl}\Big(\mathbb{E}_{h\sim Q}\big[\hat{R}_S(h)\big]\,\Big\|\,
\mathbb{E}_{h\sim Q}\big[R(h)\big]\Big)
\le \frac{D_{KL}(Q\,\|\,P)+\log\frac{m}{\delta}}{m-1},
$$

dove $P$ è una distribuzione a priori, fissata prima di vedere i dati, e
$\mathrm{kl}(q\,\|\,p)$ è la divergenza fra due distribuzioni di Bernoulli di
parametri $q$ e $p$. Poiché per la disuguaglianza di Pinsker vale
$\mathrm{kl}(q\,\|\,p)\ge 2(q-p)^2$, ne discende la forma con la radice,

$$
\mathbb{E}_{h\sim Q}\big[R(h)\big]
\le \mathbb{E}_{h\sim Q}\big[\hat{R}_S(h)\big]
+ \sqrt{\frac{D_{KL}(Q\,\|\,P)+\log\frac{m}{\delta}}{2(m-1)}} .
$$

Se i pesi di una rete si possono perturbare parecchio senza che l'errore
empirico aumenti, la rete ammette una $Q$ larga, e quindi un termine piccolo
nel limite PAC-Bayes. Dziugaite e Roy, ottimizzando direttamente il limite e
invertendo numericamente la forma con $\mathrm{kl}$, hanno ottenuto quello che,
a loro conoscenza, è il primo limite numerico non vuoto per reti stocastiche
con più parametri che esempi.

Su MNIST ridotto a due classi, con le etichette vere e con una rete a uno
strato nascosto di seicento unità ($471$ mila pesi, $55$ mila esempi), l'errore
garantito della rete stocastica è $0{,}161$ con probabilità $0{,}965$. Sui dati
di prova la stessa rete sbaglia il $3{,}4\%$ degli esempi, e la rete
deterministica da cui nasce ne sbaglia l’$1{,}8\%$.

Il limite, dunque, non è vuoto, ma resta parecchie volte più alto dell'errore
osservato. Con le etichette casuali, invece, il limite è vuoto (gli autori
ottengono $1{,}352$, un valore maggiore di uno), cioè non garantisce nulla. È
il comportamento che ci si aspetta da una misura che dipende dall'ipotesi
trovata.

**Il bias implicito dell'algoritmo.** La discesa del gradiente non esplora
$\mathcal{H}$ in modo uniforme. Nei minimi quadrati sovraparametrizzati, ad
esempio, la discesa del gradiente partita da zero converge alla soluzione
interpolante di norma minima, un fatto classico dell'algebra lineare. Per la
regressione logistica con dati separabili, e più in generale per ogni perdita
a coda esponenziale, con un passo abbastanza piccolo la
direzione dei pesi converge a quella di massimo margine. La convergenza è però
lenta, perché lungo quella direzione $\mathbf{w}(t)$ cresce come $\log t$. È il
risultato di Soudry e colleghi {cite}`soudry2018implicit`.

Questa lettura fa della generalizzazione una proprietà della coppia formata
dall'algoritmo e dai dati, e spiega la
{ref}`doppia discesa <sec-doppia-discesa>`: per i modelli lineari con un
teorema, per le reti profonde con un'ipotesi sostenuta da buone prove
sperimentali.

Per una rete grande, nessuna delle tre piste dà oggi un numero che predica
l'errore di prova con la precisione con cui lo stima un intervallo di
confidenza su un insieme tenuto da parte. In definitiva, per le reti la teoria
dell'apprendimento è passata dal ruolo di garanzia a quello di spiegazione.

`````

Per chi deve usare questi strumenti il bilancio è chiaro: per le famiglie di
regole semplici la teoria dà un numero, e il numero è attendibile; [per le reti
dà un modo di ragionare e qualche misura che si muove nel verso
giusto]{.pt-matita}, e l'errore si continua a misurare su esempi tenuti da
parte.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Una rete neurale grande impara anche risposte estratte a sorte, tutte, in un
  tempo solo circa sei volte più lungo: la prova delle monete fatta su di
  lei dà il punteggio massimo.
- Per questo le garanzie che guardano solo quanto è capace la famiglia di
  regole dicono la stessa cosa per le risposte vere e per quelle a caso, e non
  spiegano perché con le risposte vere la rete va bene.
- La spiegazione va cercata nella soluzione trovata (quanto è semplice, quanto
  è salda) e nel modo in cui ci si arriva; la garanzia pratica resta la prova
  su esempi mai visti.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Zhang e colleghi (2017): le reti adattano etichette casuali con errore di
  addestramento nullo su CIFAR-10 (e con un'accuratezza di addestramento del
  $95\%$ su ImageNet), in un tempo più lungo soltanto di un piccolo fattore, e
  la regolarizzazione esplicita non è né necessaria né sufficiente.
- Per queste architetture $\hat{\mathfrak{R}}_S(\mathcal{H}) = 1$ e il limite
  VC è vuoto: i limiti che dipendono soltanto da $\mathcal{H}$ e da $S$ non
  distinguono le etichette vere da quelle casuali.
- Le piste che dipendono da $h_S$ sono le norme spettrali normalizzate per il
  margine, il PAC-Bayes (limite non vuoto, $0{,}161$ con probabilità $0{,}965$,
  contro un errore osservato di pochi punti percentuali) e il bias implicito
  della discesa del gradiente; nessuna predice ancora l'errore con precisione.
```
`````

Dal pollo di Russell in poi l'idea di fondo non è cambiata: un modello che ha
visto degli esempi può soltanto fare una previsione sul prossimo, e la teoria
dell'apprendimento dice quanto ci si può fidare di quella previsione. Per le
reti neurali, per ora, la teoria dice soprattutto dove cercare la spiegazione.
Quelle reti, finora prese già pronte da una libreria, sono l'argomento del
{doc}`capitolo sulle reti neurali </RetiNeurali/overview>`, che comincia dal
neurone più semplice.
