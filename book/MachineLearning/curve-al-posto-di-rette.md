---
titolo_ricerca: "Spline e modelli additivi: curve al posto di rette"
descrizione: "Come adattare una curva ai dati senza alzare il grado del
  polinomio: spline cubiche, smoothing spline, regressione a nucleo e modelli
  additivi."
---
# Curve al posto di rette: spline e modelli additivi

«*A spline is a simple mechanical device for drawing smooth curves*»: in
origine la spline è un semplice strumento meccanico, da usare sul tavolo da
disegno per tracciare curve regolari. Lo scrive nel 1946 il
matematico Isaac Jacob Schoenberg, in un lavoro di approssimazione numerica
{cite}`schoenberg1946contributions`. Lo strumento è un listello di legno, lungo
e flessibile, che si appoggia sul foglio. Lo si blocca in alcuni punti con dei
pesi (nel suo testo si chiamano *dogs* o *rats*), finché non assume la forma
della curva da tracciare. Fino agli anni Sessanta i disegnatori di scafi,
fusoliere e carrozzerie hanno lavorato così.

Fra un peso e l'altro il listello non si piega a caso. Il legno si oppone alla
flessione, e per questo il listello assume la forma che richiede la minima
energia di flessione. Da questa osservazione parte il lavoro di Schoenberg:
finché le pendenze restano piccole (è l'approssimazione che lui stesso
dichiara), la curva disegnata dal legno e quella che la statistica calcola
sono la stessa curva.

Finora ai dati si sono adattate delle rette: nella regressione la retta segue
i dati, nella classificazione li divide. Quando i dati non stanno su una retta,
una possibilità è spezzare la linea in gradini, come fanno gli {doc}`alberi
decisionali <alberi-ensemble>`. Un'altra è tracciare la retta in uno spazio di
caratteristiche trasformate, come fanno le {doc}`macchine a vettori di
supporto con il kernel <svm-kernel>`. La strada più diretta, quella che
verrebbe in mente a chiunque abbia disegnato un grafico su un foglio, è tenere
la retta e piegarla.

## Perché non basta alzare il grado

Il modo più immediato di piegare una retta è la **regressione polinomiale**:
alla matrice dei dati si aggiungono le colonne $x^2, x^3, \dots, x^p$, e si
risolve lo stesso problema ai minimi quadrati della retta. In scikit-learn
basta mettere `PolynomialFeatures` prima di `LinearRegression`. La potenza più
alta, $p$, si chiama **grado** del polinomio: ad esempio, con grado $2$ la
curva è una parabola e con grado $3$ una cubica. Finché il grado resta basso
il metodo funziona, ma quando il grado aumenta l'errore cresce a dismisura
vicino agli estremi dell'intervallo, anche se al centro la curva è perfetta.
Questo comportamento è il **fenomeno di Runge**, descritto da Carl Runge nel
1901 {cite}`runge1901empirische`.

`````{tab} Elementare

Un palazzo ha ventun appartamenti e una sola caldaia in cantina, da cui parte
l'acqua calda che passa per tutti i termosifoni. Ogni inquilino ha la sua idea
di temperatura giusta, e le idee sono ventuno. Chi regola l'impianto ha pochi
comandi, e ognuno agisce sull'intero palazzo. Se apre di più per il quinto
piano, il terzo diventa bollente; se allora chiude un po’ la colonna per
rimediare, si raffredda il secondo. Ogni correzione ne richiede un'altra.

Ai piani intermedi le correzioni si sovrappongono e finiscono per compensarsi,
e lì la temperatura è giusta al grado. Ai due estremi della colonna, in cima e
al pianterreno, non c'è invece niente che compensi: un appartamento gela e
l'altro bolle, e la differenza non è di un grado o due. All'ultimo piano si
sta in casa col cappotto. Più si cerca di dare a ciascuno la temperatura
esatta, peggio stanno quei due appartamenti; e se un solo inquilino cambia un
radiatore, tutta la regolazione va rifatta da capo.

Nel polinomio gli inquilini sono i punti e i comandi sono i coefficienti. Ogni
coefficiente cambia la curva dappertutto, come ogni comando cambia l'acqua di
tutto il palazzo, e gli appartamenti agli estremi sono i bordi
dell'intervallo, dove l'errore cresce di più. È il fenomeno di Runge.

Ad esempio, prendi una curva a campana molto stretta, disponi dei punti a
distanze uguali lungo l'asse e chiedi a un polinomio di passare per tutti.
Al centro il polinomio è impeccabile, ma ai bordi oscilla sempre più forte, e
più punti gli dai, peggio va: con cinque punti l'errore massimo è $0{,}4$, con
ventuno arriva quasi a $60$, su una curva che non supera mai $1$.

Per questa campana un rimedio c'è: basta infittire i punti verso i bordi,
invece di tenerli a distanze uguali. Nei dati reali, però, non si decide dove
cadono i punti, e il problema di fondo resta: [una formula sola vale per tutto
l'intervallo, e ogni coefficiente in più piega la curva
dappertutto]{.pt-matita}, anche dove andava bene com'era. Ai bordi i punti
stanno tutti da una parte sola, e dall'altra niente tiene ferma la curva: per
questo è lì che l'errore cresce a dismisura.

`````

`````{tab} Superiore

La regressione polinomiale $y = \theta_0 + \theta_1 x + \theta_2 x^2 + \dots$ è
ancora un modello lineare, perché è lineare nei *parametri* $\theta_j$, anche
se non lo è in $x$. Resta quindi un problema ai minimi quadrati, con una
**matrice di disegno** (*design matrix*) che ha più colonne. Le difficoltà sono
due, e vanno tenute distinte. La prima è che la base dei monomi è mal
condizionata: il numero di condizione della matrice di disegno cresce
esponenzialmente con il grado, e il difetto si cura cambiando base, per
esempio con i polinomi di Čebyšëv. La seconda è che i polinomi hanno supporto
globale, qualunque sia la base.

L'interpolazione polinomiale su nodi equispaziati non converge in modo
uniforme per tutte le funzioni continue. L'esempio canonico è quello di Runge,
la funzione $f(x) = 1/(1+25x^2)$ sull'intervallo $[-1,1]$. Detto $p_{n}$ il
polinomio di grado $n-1$ che interpola $f$ su $n$ nodi equispaziati, si ha

$$
\lim_{n \to \infty} \max_{x \in [-1,1]} \bigl|f(x) - p_n(x)\bigr| = \infty ,
$$

con la divergenza concentrata vicino a $x = \pm 1$. Il codice calcola l'errore
massimo del polinomio interpolante e, per confronto, quello della spline cubica
naturale costruita sugli stessi nodi (la spline si definisce nella sezione
sugli archi cubici).

```python
import numpy as np
from scipy.interpolate import CubicSpline

def runge(x):
    return 1.0 / (1.0 + 25.0 * x**2)

xf = np.linspace(-1, 1, 2001)
for nodi in (5, 9, 15, 21):
    xn = np.linspace(-1, 1, nodi)                       # nodi equispaziati
    c = np.polyfit(xn, runge(xn), nodi - 1)             # interpolazione esatta
    err = np.abs(np.polyval(c, xf) - runge(xf))
    spline = CubicSpline(xn, runge(xn), bc_type="natural")
    err_s = np.abs(spline(xf) - runge(xf))
    print(f"nodi={nodi:3d}  errore max: polinomio = {err.max():8.3f}  "
          f"spline cubica naturale = {err_s.max():.4f}")
```

```text
nodi=  5  errore max: polinomio =    0.438  spline cubica naturale = 0.2793
nodi=  9  errore max: polinomio =    1.045  spline cubica naturale = 0.0561
nodi= 15  errore max: polinomio =    7.195  spline cubica naturale = 0.0025
nodi= 21  errore max: polinomio =   59.822  spline cubica naturale = 0.0032
```

Osserviamo che il problema di interpolazione su nodi equispaziati è mal
condizionato. Lo misura la costante di Lebesgue $\Lambda_n$ dell'interpolazione
di grado $n$, cioè il fattore massimo con cui l'interpolazione amplifica un
errore sui valori. Su nodi equispaziati questa costante cresce
esponenzialmente, $\Lambda_n \sim 2^{n+1}/(e\,n\log n)$, mentre sui nodi di
Čebyšëv $\cos(k\pi/n)$, che si addensano verso i bordi, cresce come
$\tfrac{2}{\pi}\log n$.

Il cattivo condizionamento spiega perché l'errore si amplifica. Se poi, per la
funzione di Runge, l'errore arriva a divergere, la ragione sta anche nella sua
analiticità: i suoi poli in $\pm i/5$ cadono fuori dalla regione del piano
complesso in cui l'interpolazione su nodi equispaziati converge, e il polinomio
diverge per $|x| \gtrsim 0{,}726$ {cite}`trefethen2013approximation`.

In definitiva, spostare i nodi cura questo esempio e cambiare base rimedia al
cattivo condizionamento, ma nessuno dei due rimedi tocca il problema di fondo.
Un polinomio ha **supporto globale**: [ogni coefficiente influenza la curva su
tutto il dominio]{.pt-matita}, e per questo la stima ai minimi quadrati non ha
modo di rendere la curva più flessibile in una zona senza cambiarla anche
nelle altre.

`````

Con dati rumorosi l'errore si misura con la cross-validation, cioè su punti che
il modello non ha visto durante l'addestramento. Il codice stampa l'errore
commesso al centro dell'intervallo, quello commesso ai bordi (il quinto
dell'intervallo più vicino agli estremi) e quello medio su tutti i punti. Come
termine di paragone ci sono le spline, indicate con il numero dei loro nodi:
più nodi ha una spline, più la sua curva è flessibile.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-1, 1, 120))
y = 1.0 / (1.0 + 25.0 * x**2) + rng.normal(0, 0.05, x.size)   # la curva di Runge
X = x.reshape(-1, 1)

bordo = np.abs(x) > 0.8          # il quinto esterno del campo
pieghe = KFold(n_splits=5, shuffle=True, random_state=0)

def errori(modello):
    """MSE fuori campione: al centro, ai due bordi, e su tutti i punti."""
    res = np.empty_like(y)
    for tr, te in pieghe.split(X):
        res[te] = modello.fit(X[tr], y[tr]).predict(X[te])
    e = (res - y) ** 2
    return e[~bordo].mean(), e[bordo].mean(), e.mean()

print(f"{'modello':<26}{'centro':>10}{'bordi':>10}{'tutti':>10}")
for g in (9, 15, 21):
    c, b, t = errori(make_pipeline(PolynomialFeatures(g), LinearRegression()))
    print(f"polinomio grado {g:<10d}{c:10.4f}{b:10.4f}{t:10.4f}")
for n in (8, 12, 20):
    c, b, t = errori(make_pipeline(SplineTransformer(n_knots=n, degree=3),
                                   LinearRegression()))
    print(f"spline cubica {n:2d} nodi{'':<6}{c:10.4f}{b:10.4f}{t:10.4f}")
print(f"\npunti al bordo: {bordo.sum()} su {len(x)}; rumore vero: {0.05**2:.4f}")
```

```text
modello                       centro     bordi     tutti
polinomio grado 9             0.0088    0.0054    0.0078
polinomio grado 15            0.0034    0.0049    0.0038
polinomio grado 21            0.0034    0.0280    0.0104
spline cubica  8 nodi          0.0096    0.0029    0.0077
spline cubica 12 nodi          0.0036    0.0029    0.0034
spline cubica 20 nodi          0.0033    0.0031    0.0032

punti al bordo: 34 su 120; rumore vero: 0.0025
```

Il risultato più importante è lo $0{,}0280$ della terza riga, cioè l'errore ai
bordi del polinomio di grado più alto. Passando dal grado 15 al grado 21 il
polinomio non peggiora affatto al centro ($0{,}0034$ tutte e due le volte),
mentre ai bordi il suo errore diventa quasi sei volte più grande e arriva a
undici volte il rumore presente nei dati. La spline, con lo stesso aumento di
flessibilità (da 12 a 20 nodi), resta invece stabile sia al centro sia ai
bordi.

Al grado 15 il polinomio funziona bene, ma l'intervallo dei gradi accettabili
è stretto, e appena lo si supera compaiono errori grandi ai bordi. Il
peggioramento si vede anche nella media su tutti i punti (da $0{,}0038$ a
$0{,}0104$), ma soltanto la separazione fra centro e bordi mostra dove avviene.

## Tanti archi cubici invece di una formula sola

Il rimedio è rinunciare a una formula unica. L'asse si divide con dei punti di
giunzione, detti **nodi** (*knots*); fra un nodo e il successivo si usa un
polinomio di grado basso, e nei nodi i pezzi si raccordano. La curva che si
ottiene è una **spline**: il nome viene dal listello del tavolo da disegno,
che fra un peso e l'altro si dispone in tanti archi cubici raccordati.

`````{tab} Elementare

Sul tavolo da disegno il listello è trattenuto da alcuni pesi, piantati sul
foglio come paletti, e fra un paletto e il successivo forma un arco. Il
paletto che separa due archi è il nodo. Ogni arco si piega come una cubica,
cioè come la curva più semplice che possa avere un massimo, un minimo e un
punto di flesso: quanto basta per fare una gobba e poi piegare dall'altra
parte. Se gli archi fossero listelli separati, appoggiati uno dopo l'altro,
resterebbero indipendenti, e sotto ogni peso si vedrebbe uno scalino.

La giuntura si controlla col dito: lo passi sopra il peso, e non deve sentire
niente, né un gradino (i due archi si toccano), né uno spigolo (arrivano con
la stessa pendenza), né uno scatto (piegano dalla stessa parte e con la stessa
forza). Se le tre condizioni valgono su ogni
peso, la giuntura sparisce anche alla vista: l'occhio non sa dire dove finisce
un arco e dove comincia il successivo. Sul foglio resta una spline cubica.

Per avere una gobba in più in fondo a destra basta [aggiungere un peso a
destra, e gli archi di sinistra restano quasi dov'erano]{.pt-matita}. Con una
formula sola per tutto l'intervallo, invece, si sposterebbe l'intera curva.

Si può anche contare quanta libertà resta alla curva. Con tre pesi il listello
è diviso in quattro tratti; ogni tratto è una cubica, e una cubica è
determinata da quattro numeri, quindi i numeri sono sedici in tutto. Ogni peso
ne blocca tre, uno per ciascuna condizione: con tre pesi i numeri bloccati
sono nove, e alla curva restano sette numeri liberi, i suoi gradi di libertà.
Ogni peso aggiunto ne porta uno in più.

Il legno rispetta le tre condizioni e prende la forma cubica senza che nessuno
glielo imponga. Schoenberg lo ricava dalla teoria elementare della trave
elastica, nella stessa pagina in cui descrive lo strumento: un'asta appoggiata
su dei pesi si dispone in archi cubici, che si raccordano con la stessa
pendenza e la stessa curvatura, e i raccordi cadono sotto i pesi.

Resta il pezzo di listello che sporge oltre l'ultimo peso. In quel tratto il
foglio è vuoto, non ci sono dati e niente piega il legno, che quindi prosegue
dritto, come una retta, oltre gli estremi. Un listello lasciato libero così si
dice **naturale**. È la scelta di riferimento perché rende tranquilla la curva
ai bordi, cioè dove i modelli sbagliano di più.

In un modello matematico, però, il legno non c'è, e il tratto dritto va
imposto come condizione: due condizioni a ciascun estremo. Dei sette gradi di
libertà ne restano allora tre, uno per paletto.

`````

`````{tab} Superiore

Fissati nel dominio i nodi interni $\xi_1 < \dots < \xi_K$, una **spline di
grado $q$** è una funzione che su ogni intervallo fra due nodi consecutivi
coincide con un polinomio di grado $\le q$ e che in ogni nodo è continua
insieme alle sue derivate fino alla $(q-1)$-esima. In particolare, per
$q = 3$, che è il caso usato quasi sempre, le condizioni di raccordo sono la
continuità di $f$, $f'$ e $f''$.

Il caso $q=3$ discende direttamente dal listello. Schoenberg, infatti, ricava
la definizione dalla meccanica dell'asta appoggiata, con una linearizzazione
dichiarata: se la curva è quasi parallela all'asse $x$, si trascura $y'$ e la
curvatura $1/R = y''/(1+y'^2)^{3/2}$ si riduce a $y''$. Ne conclude che l'asta
assume la forma di una linea composta di archi cubici, raccordati con derivata
prima e seconda continue nei punti in cui poggiano i pesi. La definizione
formale che segue nel suo articolo generalizza questo fatto meccanico a un
grado qualunque.

Il conteggio dei gradi di libertà chiarisce la costruzione. Con $K$ nodi
interni gli intervalli sono $K+1$, ciascuno con una cubica a 4 coefficienti,
per un totale di $4(K+1)$ parametri liberi. Poiché ogni nodo impone 3 vincoli e
i nodi sono $K$, restano

$$
4(K+1) - 3K = K + 4
$$

gradi di libertà. Per questo una spline cubica con $K$ nodi si scrive come
combinazione lineare di $K+4$ funzioni di base. La **spline cubica naturale**
aggiunge il vincolo $f'' = f''' = 0$ oltre i due nodi estremi, cioè 2 vincoli
per estremo, e scende così a $K$ gradi di libertà {cite}`hastie2009elements`.

In pratica non si usa la base dei polinomi troncati $(x - \xi_k)_+^3$, che è
numericamente mal condizionata, ma quella delle **B-spline**, le funzioni di
base a **supporto locale** costruite da Schoenberg: ogni $B_{k,3}$ è diversa
da zero soltanto su quattro intervalli consecutivi.

Dal supporto locale deriva tutto il vantaggio rispetto al polinomio, nel quale
ogni funzione di base è diversa da zero ovunque. Ne segue che la matrice di
disegno è a banda, che la base resta ben condizionata al crescere di $K$ (il
suo numero di condizione dipende dal grado e non dal numero di nodi), e che
[un coefficiente sposta la curva soltanto nel suo tratto di
dominio]{.pt-matita}.

La matrice di disegno, però, dipende anche dai dati: ha rango pieno se e solo
se fra i dati si possono scegliere $K+4$ punti in ordine crescente, con
l’$i$-esimo nel supporto della $i$-esima funzione di base (è la condizione di
Schoenberg e Whitney). Di conseguenza, se alcuni nodi cadono in zone senza
dati, o se i nodi sono più dei dati, il problema ai minimi quadrati diventa
singolare.

In scikit-learn questa base si ottiene con `SplineTransformer`, che trasforma
una colonna in $K + q + 1$ colonne di B-spline valutate sui dati; per la
spline cubica sono i $K+4$ gradi di libertà. Si noti che il parametro
`n_knots` conta anche i due nodi di bordo: con `n_knots=8` e grado 3 le
colonne sono quindi dieci. Le B-spline formano una partizione dell'unità: in
ogni punto la somma di queste colonne vale $1$. La costante è dunque già
inclusa, e l'intercetta del modello lineare che segue è ridondante; a parte
questo, si tratta di un ordinario problema ai minimi quadrati.

`````

Con le spline, quindi, la scelta del grado diventa la scelta dei nodi: quanti
metterne e dove. Quanto alla posizione, di solito i nodi si mettono ai
quantili della variabile, cioè più fitti dove i dati sono più numerosi
(`SplineTransformer(knots="quantile")`; il valore predefinito li mette
equispaziati). Il numero dei nodi, invece, è un iperparametro come gli altri,
e si sceglie con la cross-validation di {doc}`Overfitting e validazione
<overfitting-validazione>`. Questa scelta, però, si può anche evitare.

## Smoothing spline: il parametro che irrigidisce il legno

Invece di decidere quanti nodi usare, se ne può mettere uno per ogni dato e
penalizzare la curvatura: è l'idea della **smoothing spline**. Il listello dei
cantieri ne è il caso limite: tenuto fermo dai pesi, passa per tutti i punti,
e la sua rigidità non cambia la forma della curva. Il compromesso fra fedeltà
ai dati e curvatura corrisponde a un listello agganciato ai punti con degli
elastici, e il rapporto fra la rigidità del legno e quella degli elastici è il
parametro $\lambda$ della smoothing spline.

Nel 1964 è ancora Schoenberg a dimostrare che il minimo di questo compromesso
è una spline {cite}`schoenberg1964graduation`. Tre anni dopo Christian Reinsch
ne ricava un algoritmo per calcolarla in pratica
{cite}`reinsch1967smoothing`.

`````{tab} Elementare

Adesso togli i pesi che inchiodano il listello ai punti, e aggancialo a
ciascun punto con un elastico. Il listello è allora sottoposto a due
forze in contrasto fra loro. Da un lato ogni elastico lo tira verso il suo
punto, tanto più forte quanto più è teso. Dall'altro il legno si oppone alla
piega: piegarlo richiede fatica, e tanto più quanto più la piega è stretta.

[La curva disegnata dal listello è il compromesso fra queste due
forze]{.pt-matita}, cioè la forma che in totale richiede meno fatica, fra la
tensione degli elastici e la flessione del legno. Con i pesi, invece, la
rigidità non conterebbe niente: il listello passerebbe comunque per tutti i
punti, duro o morbido che fosse.

Nessuno dice al listello quale forma prendere, né gli parla di tratti e di
paletti. Eppure la curva che assume è fatta di tratti raccordati, con i
raccordi in corrispondenza dei punti; ed è una sola, perché fra tutte le forme
possibili una sola richiede la fatica minima.

La smoothing spline scrive questo compromesso in una sola formula, regolata da
una manopola: la rigidità del legno rispetto a quella degli elastici.

- Se giri la manopola verso il morbido ottieni uno **spago**, che passa per
  tutti i punti, uno per uno, e fra un punto e l'altro è libero di ondeggiare:
  ha imparato anche il rumore.
- Se giri la manopola verso il rigido ottieni un **righello di acciaio**, che
  non si piega affatto e si limita a passare in mezzo ai punti: è tornato a
  essere la retta di partenza.

Come per i paletti, anche la posizione della manopola si traduce in un
numero: i gradi di libertà che restano alla curva. Verso il morbido questo
numero è alto; verso il rigido scende a $2$, che è la libertà di una retta:
uno per dire quanto è alta, uno per dire quanto pende.

`````

`````{tab} Superiore

Fra tutte le funzioni $f$ due volte derivabili, la smoothing spline è quella che
minimizza

$$
\mathcal{L}(f) = \sum_{i=1}^{m} \bigl(y_i - f(x_i)\bigr)^2
\;+\; \lambda \int f''(t)^2 \, dt ,
$$

dove il primo termine misura la fedeltà ai dati e il secondo è la penalità di
curvatura, pesata da $\lambda \ge 0$. Il risultato, non ovvio, è che il minimo
di questo problema su uno spazio di funzioni di dimensione infinita esiste, è
unico ed è una spline cubica naturale con un nodo in ogni $x_i$ distinto. In
altri termini, [la forma della soluzione non si impone a priori, ma si ricava
dal problema]{.pt-matita}.

I due casi estremi si vedono direttamente nella formula. Per $\lambda \to 0$
la penalità scompare e resta l'interpolazione; per $\lambda \to \infty$
l'unico modo di mantenere finito il funzionale è $f'' \equiv 0$, cioè una $f$
affine, e il primo termine sceglie fra le rette quella dei minimi quadrati.

Poiché i nodi coincidono con i dati, la complessità del modello non si
controlla contando i nodi: va misurata in un altro modo. Osserviamo che la
stima è lineare nei dati, $\hat{\mathbf{y}} =
\mathbf{S}_{\lambda}\, \mathbf{y}$, dove $\mathbf{S}_{\lambda}$ è la *matrice
di lisciamento* (*smoother matrix*), e definiamo i gradi di libertà effettivi

$$
\mathrm{df}(\lambda) = \operatorname{tr}(\mathbf{S}_{\lambda}) ,
$$

che variano con continuità fra $m$ (interpolazione) e $2$ (retta). Sono la
generalizzazione naturale del «numero di parametri» a un caso in cui i
parametri non si possono contare: per un modello lineare ordinario con $d$
colonne la matrice di proiezione ha traccia pari a $d$.

La stessa linearità permette di scegliere $\lambda$ con un calcolo molto
ridotto. L'errore *leave-one-out*, infatti, non richiede $m$ adattamenti
distinti, perché vale l'identità

$$
\mathrm{CV}(\lambda) = \frac{1}{m}\sum_{i=1}^{m}\left(\frac{y_i - \hat{f}_\lambda(x_i)}{1 - S_{\lambda,ii}}\right)^2 ,
$$

dove $S_{\lambda,ii}$ è l’$i$-esimo elemento diagonale di $\mathbf{S}_\lambda$
{cite}`hastie2009elements`. La *validazione incrociata generalizzata*
(*generalized cross-validation*, GCV) sostituisce ogni $S_{\lambda,ii}$ con la
media $\mathrm{df}(\lambda)/m$; è anche il criterio con cui
`make_smoothing_spline` di SciPy sceglie $\lambda$ quando non lo si specifica.
Infine, nella base B-spline il sistema da risolvere è a banda: il costo del
calcolo è quindi lineare in $m$, e un nodo per ogni dato diventa praticabile.

`````

Il codice adatta la smoothing spline per sei valori di $\lambda$ e stampa, per
ciascuno, i gradi di libertà effettivi $\mathrm{df}(\lambda) =
\operatorname{tr}(\mathbf{S}_\lambda)$ e l'errore quadratico medio rispetto
alla curva vera, che con dati simulati è nota. La traccia si calcola un dato
alla volta. Si adatta la spline a un vettore che vale $1$ nel solo dato $j$ e
$0$ in tutti gli altri, e la si valuta in $x_j$: il valore ottenuto è
l'elemento $S_{\lambda,jj}$, cioè lo spostamento della curva in $x_j$ quando
quel dato, e solo quello, si sposta di uno. Nella stampa il numero $10^{-8}$,
un centomilionesimo, compare nella forma `1e-08`.

```python
import numpy as np
from scipy.interpolate import make_smoothing_spline

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-1, 1, 120))
vera = 1.0 / (1.0 + 25.0 * x**2)
y = vera + rng.normal(0, 0.05, x.size)

def gdl(lam):
    """Gradi di libertà effettivi: la traccia della matrice che manda y in ŷ."""
    tr = 0.0
    for j in range(len(x)):
        e = np.zeros(len(x)); e[j] = 1.0
        tr += make_smoothing_spline(x, e, lam=lam)(x[j])
    return tr

print(f"{'lambda':>10}{'gdl effettivi':>16}{'errore vs curva vera':>24}")
for lam in (1e-8, 1e-6, 1e-4, 1e-2, 1e0, 1e3):
    s = make_smoothing_spline(x, y, lam=lam)
    print(f"{lam:10.0e}{gdl(lam):16.1f}{np.mean((s(x) - vera)**2):24.5f}")

# l'ultima riga da vicino: quella curva quanto e' davvero una retta?
retta = np.polyval(np.polyfit(x, y, 1), x)
scarto = np.abs(make_smoothing_spline(x, y, lam=1e3)(x) - retta).max()
print(f"\na lambda=1e3 i gdl valgono {gdl(1e3):.4f}, e la curva si scosta dalla")
print(f"retta dei minimi quadrati al massimo di {scarto/np.ptp(y):.5f} "
      f"dell'ampiezza dei dati")
```

```text
    lambda   gdl effettivi    errore vs curva vera
     1e-08            97.0                 0.00217
     1e-06            53.7                 0.00102
     1e-04            20.2                 0.00031
     1e-02             7.2                 0.00312
     1e+00             3.0                 0.03214
     1e+03             2.0                 0.07755

a lambda=1e3 i gdl valgono 2.0026, e la curva si scosta dalla
retta dei minimi quadrati al massimo di 0.00076 dell'ampiezza dei dati
```

La prima colonna riporta l'iperparametro $\lambda$, piccolo nelle prime righe
(legno morbido) e grande nelle ultime (legno rigido). La seconda riporta i
**gradi di libertà effettivi** (*effective degrees of freedom*), cioè quanto è
flessibile la curva che si ottiene.

Nell'ultima riga, con il legno più rigido, i gradi di libertà arrivano a
$2{,}0$, quelli di una retta: uno per l'altezza e uno per la pendenza. Le due
righe in fondo alla stampa danno il valore esatto, $2{,}0026$ e non $2$,
perché la retta si raggiunge soltanto quando l'iperparametro tende
all'infinito, e per ogni valore finito resta un filo di flessibilità. La
curva, però, si scosta dalla retta dei minimi quadrati al massimo di otto
decimillesimi dell'ampiezza dei dati, cioè meno dello spessore del tratto di
matita con cui la si disegnerebbe.

L'errore rispetto alla curva vera non diminuisce sempre: raggiunge il minimo a
$\lambda = 10^{-4}$ e risale da tutte e due le parti. È la curva a U del
compromesso bias-varianza, già vista in {doc}`Overfitting e validazione
<overfitting-validazione>`, che qui è tracciata da un iperparametro continuo
invece che da un numero intero di nodi.

Fra $\lambda = 10^{-8}$ e $\lambda = 10^{-4}$ i gradi di libertà scendono da
$97$ a $20$, cioè di quasi quattro quinti, e l'errore diventa sette volte più
piccolo. In altri termini, quei $77$ gradi di libertà servivano a descrivere
il rumore.

La {numref}`fig-spline-tavolette` mette a confronto il polinomio, la spline
cubica naturale e la smoothing spline.

```{figure} ../figures/spline-tavola-e-tavolette.svg
:name: fig-spline-tavolette
:alt: "Tre pannelli. Nei primi due gli stessi quindici punti equispaziati presi su una curva a campana, disegnata tenue sotto. Nel primo il polinomio di grado quattordici che passa per tutti e quindici i punti: al centro segue la campana, ma verso le due estremità oscilla sempre più forte e finisce fuori dal riquadro, come segnalano due frecce. Nel secondo la spline cubica naturale sugli stessi punti resta aderente alla campana per tutta la sua lunghezza. Il terzo pannello ha altri dati, quaranta punti rumorosi, e mostra la stessa curva a tre rigidità crescenti: una in ocra passa quasi per ogni punto e ondeggia, una in terracotta segue la campana, la terza tratteggiata è indistinguibile da una retta."
:width: 100%

A sinistra e al centro i pannelli hanno lo stesso compito e la stessa scala:
far passare una curva per quindici punti presi su una campana (in grigio
tenue). Il polinomio ci riesce, ma per farlo esce dal riquadro alle due
estremità (errore massimo $7{,}19$); la spline cubica naturale resta invece
aderente alla campana per tutta la sua lunghezza (errore massimo $0{,}0025$,
quasi tremila volte più piccolo). Il pannello di destra usa dati rumorosi,
perché è su dati di questo tipo che ha senso regolare la rigidità: dalla curva
che insegue ogni punto si arriva a una curva rigida, indistinguibile da una
retta.
```

Il pannello di destra della {numref}`fig-spline-tavolette` mostra una
regolarizzazione molto vicina alla Ridge di {doc}`Overfitting e validazione
<overfitting-validazione>`. Scriviamo infatti la spline nella base B-spline,
$f = \sum_j \theta_j B_j$, dove i $\theta_j$ sono i pesi delle funzioni di
base. In questa base la penalità di curvatura diventa una forma quadratica nei
pesi, $\int f''^2 =
\boldsymbol{\theta}^\top\boldsymbol{\Omega}\,\boldsymbol{\theta}$ con
$\Omega_{jk} = \int B_j''\,B_k''$. Si tratta quindi di una Ridge
*generalizzata* {cite}`hastie2009elements`, che al posto di
$\lVert\boldsymbol{\theta}\rVert^2$ penalizza
$\boldsymbol{\theta}^\top\boldsymbol{\Omega}\,\boldsymbol{\theta}$.

La differenza sta in quali pesi vengono frenati. La Ridge spinge tutti i pesi
verso lo zero. La penalità di curvatura, invece, vale zero sulle combinazioni
che descrivono una retta, che quindi restano libere, e frena soltanto quelle
che piegano la curva.

(sec-regressione-a-nucleo)=
## Una media che scivola: la regressione a nucleo

La smoothing spline si ottiene con un'unica ottimizzazione che coinvolge tutti
i dati. La funzione, però, si può stimare anche punto per punto. Per stimarla
in un punto $x_0$ si calcola la media pesata delle $y_i$, con pesi che
diminuiscono al crescere della distanza $\lvert x_i - x_0\rvert$ secondo una
funzione a campana centrata in $x_0$: in questo modo i dati vicini contano
molto e quelli lontani quasi niente. È la **regressione a nucleo**, proposta
indipendentemente da Èlizbar Nadaraya e da Geoffrey Watson nel 1964
{cite}`nadaraya1964estimating,watson1964smooth`.

La funzione a campana si chiama **nucleo** (*kernel*) ed è strettamente
imparentata con il kernel che tornerà nella {doc}`sezione sul kernel trick
<svm-kernel>`. La sua larghezza, $h$, prende il nome di **larghezza di banda**
(*bandwidth*), e regola la flessibilità della curva come nella smoothing spline
la regolava $\lambda$.

`````{tab} Elementare

Per stimare quanto vale una casa di 80 metri quadri si guardano le case già
vendute. Quelle di 79 o di 81 metri contano quasi come se fossero la casa da
stimare, quelle di 70 un po’ meno, quelle di 150 non dicono niente. La stima è
una media dei prezzi in cui ogni prezzo pesa tanto più quanto più la sua casa
somiglia per superficie a quella da stimare. Ogni prezzo si moltiplica per il
suo peso, e la somma si divide per la somma dei pesi invece che per il numero
delle case.

Ad esempio, supponi di avere due case da 79 e 81 metri, vendute a 200 e 210
mila euro, che contano per intero (arrotondando il loro «quasi»), e una casa da
70 metri, venduta a 180 mila euro, che conta per metà. Il calcolo dà
$(200 + 210 + 0{,}5 \times 180) / (1 + 1 + 0{,}5) = 500 / 2{,}5 = 200$ mila
euro. Poi si ripete lo stesso calcolo per 81 metri, per 82, e così via: la
finestra dei «simili» scivola lungo i metri quadri, e le stime disegnano una
curva ({numref}`fig-media-che-scivola`). La finestra ha i bordi sfumati, e
nella figura il peso, che diminuisce allontanandosi dal centro, ha la forma di
una campana.

La scelta decisiva è la larghezza della finestra. Se si considerano simili
solo le case identiche, ogni stima si basa su una o due vendite e salta su e
giù a ogni affare fortunato. Se invece si considerano simili tutte le case
fino a cento metri di differenza, la stima diventa la media dell'intero
quartiere, uguale dappertutto, e perde la forma che si cercava.

Fra questi estremi c'è una larghezza che sbaglia meno delle altre. È lo stesso
compromesso, fra una stima troppo nervosa e una troppo piatta, che per il
listello si regolava con la manopola della rigidità. Per trovare questa
larghezza non serve conoscere il prezzo giusto: si nasconde a turno ciascuna
casa venduta, la si stima con le altre e si sceglie la larghezza con cui queste
stime cadono più vicino ai prezzi veri.

Quando le vendite sono più numerose, la finestra si può stringere, perché
anche stretta contiene abbastanza case. La stima allora migliora, ma più
lentamente di quanto farebbe se si sapesse già che il prezzo cresce in linea
retta con i metri quadri.

C'è un punto in cui la media inganna, ed è il bordo. Per la casa più piccola
del quartiere tutte le case vicine sono più grandi, e di solito più care: la
finestra le raccoglie da una parte sola, e la media sposta la stima verso
l'alto. Lo spostamento è tanto maggiore quanto più la finestra è larga e
quanto più i prezzi scendono rapidamente verso le case piccole.

Il rimedio consiste nel tracciare, dentro la finestra, un breve tratto di
retta che passi il più vicino possibile ai prezzi, dando più peso alle case
più simili. La stima si legge poi sulla retta, in corrispondenza della casa
da stimare. La retta coglie la discesa dei prezzi, e ne tiene conto anche
dove le case vicine stanno tutte da un lato.

La correzione funziona però solo se la finestra non è troppo stretta: [una
retta tracciata su due o tre case soltanto può avere una pendenza qualsiasi,
e al bordo sbaglia più della media che doveva correggere]{.pt-matita}.

Infine, la finestra smette di funzionare quando le caratteristiche sono molte.
Si trovano sempre case simili per superficie, ma quasi mai case simili
insieme per superficie, piano, anno, quartiere, esposizione e altre dieci
caratteristiche: in quel caso la finestra resta vuota.

`````

`````{tab} Superiore

Lo stimatore di Nadaraya-Watson, con un nucleo $K$ (qui la gaussiana,
$K(u) = e^{-u^2/2}/\sqrt{2\pi}$) e larghezza di banda $h$, è

$$
\hat f(x_0) = \frac{\sum_{i=1}^{m} K_h(x_0 - x_i)\, y_i}{\sum_{i=1}^{m} K_h(x_0 - x_i)},
\qquad K_h(u) = \frac{1}{h}K\!\left(\frac{u}{h}\right),
$$

cioè la soluzione di $\min_{c}\sum_i K_h(x_0 - x_i)(y_i - c)^2$: si tratta di
un modello costante adattato con pesi locali. Se si sostituisce la costante
con una retta, risolvendo
$\min_{a,b}\sum_i K_h(x_0 - x_i)\,\big(y_i - a - b(x_i - x_0)\big)^2$ e
ponendo $\hat f(x_0) = \hat a$, si ottiene la **regressione lineare locale**
(*local linear regression*), che è alla base del LOWESS di Cleveland
{cite}`cleveland1979robust`.

Nei punti interni la distorsione di entrambi gli stimatori è $O(h^2)$ e la
varianza è $O\big(1/(mh)\big)$. Ne segue che la banda ottima va come
$m^{-1/5}$ e l'errore quadratico come $m^{-4/5}$: una convergenza più lenta
di quella, $m^{-1}$, di un modello parametrico corretto. Sono risultati
asintotici: valgono per $h \to 0$ e $mh \to \infty$, con $f$ due volte
derivabile con continuità, densità degli $x_i$ positiva attorno a $x_0$ e
rumore di varianza finita. All'interno, inoltre, il termine della distorsione
proporzionale a $h\,f'(x_0)$ si annulla, perché il nucleo è simmetrico.

Più in dettaglio, siano $p$ la densità degli $x_i$, $\mu_2 = \int
u^2K(u)\,du$ e $R(K) = \int K^2$. Nei punti interni valgono

$$
\begin{gathered}
\operatorname{bias}_{\mathrm{NW}}(x_0) \approx h^2\mu_2\Bigl(\tfrac12 f''(x_0) + \frac{f'(x_0)\,p'(x_0)}{p(x_0)}\Bigr),
\\
\operatorname{bias}_{\mathrm{LL}}(x_0) \approx \tfrac12 h^2\mu_2 f''(x_0),
\qquad
\operatorname{Var}(x_0) \approx \frac{\sigma^2 R(K)}{m\,h\,p(x_0)},
\end{gathered}
$$

dove LL indica la retta locale e $\sigma^2$ è la varianza del rumore; la
varianza ha la stessa espressione per i due stimatori. Il termine $f'p'/p$,
detto **distorsione di progetto** (*design bias*), compare anche all'interno
quando i dati non sono distribuiti in modo uniforme. La media pesata ne
risente e la retta locale no: per questo
la regressione lineare locale è preferibile anche lontano dai bordi
{cite}`fan1992design`.

Al bordo, invece, i dati stanno da una parte sola e il termine in
$h\,f'(x_0)$ non si cancella più. La distorsione di Nadaraya-Watson sale
allora a $O(h)$ (nel punto estremo, con nucleo gaussiano e dati uniformi, vale
circa $0{,}8\,h\,\lvert f'(x_0)\rvert$), mentre quella della regressione
lineare locale resta $O(h^2)$, perché la retta corregge al primo ordine
l'asimmetria del vicinato {cite}`hastie2009elements`.

La correzione fa però crescere la varianza: nel punto estremo, con le stesse
ipotesi, la varianza della retta locale è circa il triplo di quella della
media pesata. Per questo [con una banda stretta la retta poggia su pochi
punti, tutti da un lato, e al bordo sbaglia più della media che doveva
correggere]{.pt-matita}.

La stessa idea vale per la verosimiglianza: massimizzando una
verosimiglianza pesata attorno a $x_0$ si ottiene la *verosimiglianza locale*,
con cui anche la regressione logistica e quella di Poisson si adattano in
versione locale.

Come la smoothing spline, lo stimatore è lineare nelle risposte,
$\hat{\mathbf{y}} = \mathbf{S}_h\mathbf{y}$, con
$S_{h,ij} = K_h(x_i - x_j)/\sum_l K_h(x_i - x_l)$. La banda si sceglie quindi
con la stessa identità del *leave-one-out*, che qui è esatta, e
$\operatorname{tr}(\mathbf{S}_h)$ misura i gradi di libertà effettivi dello
stimatore. A differenza della spline, però, lo stimatore deve conservare tutti
gli esempi, e nella forma diretta ogni stima richiede $O(m)$ operazioni.

Più in generale, in $d$ dimensioni la varianza diventa $O\big(1/(m h^d)\big)$
e la velocità $m^{-4/(4+d)}$, che per funzioni due volte derivabili nessuno
stimatore può migliorare {cite}`stone1982optimal`. È la maledizione della
dimensionalità già incontrata con il {doc}`k-NN <apprendimento-supervisionato>`,
che è a sua volta una media locale, con un nucleo uniforme e una banda che si
adatta in modo da contenere $k$ punti.

Il nucleo gaussiano collega anche questo stimatore all'architettura dei
Transformer. Se le chiavi $\mathbf{k}_i$ hanno tutte la stessa norma, vale
$\exp\big(-\lVert\mathbf{q}-\mathbf{k}_i\rVert^2/(2h^2)\big) \propto
\exp(\mathbf{q}^\top\mathbf{k}_i/h^2)$. La norma di $\mathbf{q}$ non conta,
perché il fattore $e^{-\lVert\mathbf{q}\rVert^2/(2h^2)}$ è comune a tutti i
pesi e la normalizzazione lo cancella. Di conseguenza la media pesata $\sum_i
\mathrm{softmax}_i(\mathbf{q}^\top\mathbf{k}_i/h^2)\,\mathbf{v}_i$ è lo
stimatore di Nadaraya-Watson con il punto $\mathbf{q}$, gli esempi
$\mathbf{k}_i$ e le risposte $\mathbf{v}_i$.

In particolare, con $h^2 = \sqrt{d_k}$, dove $d_k$ è la dimensione di query e
chiavi (il numero delle loro componenti), si ottiene
l’{doc}`attenzione </Transformers/attenzione>` dei Transformer. Lì il fattore
$1/\sqrt{d_k}$ prende il posto di $1/h^2$, e fissa quindi la larghezza di
banda; la similarità, però, a differenza di quella del nucleo gaussiano, si
apprende attraverso le proiezioni che producono $\mathbf{q}$ e $\mathbf{k}_i$.

`````

```{figure} ../figures/media-che-scivola.svg
:name: fig-media-che-scivola
:alt: "Animazione: cento punti sparsi attorno a un'onda sinusoidale tratteggiata. Una campana ocra scorre da sinistra a destra lungo l'asse orizzontale, e mentre avanza si traccia dietro di lei una curva terracotta, la media dei punti pesata dalla campana. La curva segue l'onda all'interno e se ne stacca ai due estremi, dove la campana ha punti da una parte sola: all'estremo sinistro resta sopra l'onda, all'estremo destro sotto."
:width: 92%

La campana ocra stabilisce quanto pesa ogni punto nella media, e mentre la
campana scorre, la media traccia la curva terracotta. All'interno la curva
segue l'onda vera (tratteggiata); ai due estremi la campana ha punti da una
parte sola, e la curva si stacca dall'onda: a sinistra i punti vicini stanno
tutti più in alto e la tirano verso l'alto, a destra stanno tutti più in basso
e la tirano verso il basso.
```

Il codice misura il compromesso sulla larghezza e il difetto al bordo
ripetendo la prova duecento volte, ogni volta con cento nuovi esempi rumorosi
presi dalla stessa onda. L'onda è la funzione $\sin 2\pi x$, che fra $0$ e $1$
compie un periodo intero, con un massimo e un minimo, e il rumore ha
deviazione standard $0{,}3$. La prova si ripete perché, su una prova sola, il
rumore dei pochi punti vicini ai bordi basta a far vincere per caso il metodo
che in media sbaglia di più.

Per ogni stimatore il codice stampa la radice dell'errore quadratico medio,
che indica di quanto la stima si scosta tipicamente dall'onda vera. L'errore si
calcola sui duecentouno punti in cui la stima viene valutata, e la stampa lo
riporta su tutti i punti, sui soli punti interni e sul 10% più vicino agli
estremi. In ogni riga il confronto da fare è fra il valore all'interno e
quello ai bordi.

```python
import numpy as np

rng = np.random.default_rng(0)
vera = lambda x: np.sin(2 * np.pi * x)            # la funzione da ritrovare
griglia = np.linspace(0, 1, 201)                   # dove si stima
bordo = (griglia < 0.05) | (griglia > 0.95)        # il 10% vicino agli estremi

def pesi(x, h):
    """Una campana larga h attorno a ogni punto della griglia."""
    return np.exp(-0.5 * ((griglia[:, None] - x[None, :]) / h) ** 2)

def nadaraya_watson(x, y, h):
    w = pesi(x, h)
    return (w * y).sum(axis=1) / w.sum(axis=1)     # media pesata delle y

def retta_locale(x, y, h):
    """Minimi quadrati pesati di una retta attorno a ogni punto, valutata lì."""
    w, d = pesi(x, h), x[None, :] - griglia[:, None]
    s0, s1, s2 = w.sum(1), (w * d).sum(1), (w * d * d).sum(1)
    t0, t1 = (w * y).sum(1), (w * d * y).sum(1)
    return (s2 * t0 - s1 * t1) / (s0 * s2 - s1 ** 2)

errori = {}
for _ in range(200):                               # duecento campioni
    x = np.sort(rng.random(100))
    y = vera(x) + rng.normal(0, 0.3, size=100)
    stime = [(f"media pesata, h = {h}", nadaraya_watson(x, y, h))
             for h in (0.005, 0.02, 0.05, 0.1, 0.3)]
    stime += [(f"retta locale, h = {h}", retta_locale(x, y, h))
              for h in (0.02, 0.05)]
    for nome, stima in stime:
        errori.setdefault(nome, []).append((stima - vera(griglia)) ** 2)
for nome, e in errori.items():
    e = np.array(e)
    print(f"{nome:<23}: errore {np.sqrt(e.mean()):.3f}  (dentro"
          f" {np.sqrt(e[:, ~bordo].mean()):.3f}, ai bordi {np.sqrt(e[:, bordo].mean()):.3f})")
```

```text
media pesata, h = 0.005: errore 0.229  (dentro 0.228, ai bordi 0.239)
media pesata, h = 0.02 : errore 0.125  (dentro 0.120, ai bordi 0.159)
media pesata, h = 0.05 : errore 0.107  (dentro 0.089, ai bordi 0.202)
media pesata, h = 0.1  : errore 0.181  (dentro 0.147, ai bordi 0.357)
media pesata, h = 0.3  : errore 0.459  (dentro 0.466, ai bordi 0.392)
retta locale, h = 0.02 : errore 0.138  (dentro 0.123, ai bordi 0.231)
retta locale, h = 0.05 : errore 0.091  (dentro 0.082, ai bordi 0.146)
```

Al crescere della larghezza l'errore prima scende e poi risale: vale $0{,}229$
con la campana più stretta, che insegue il rumore, $0{,}107$ con
$h = 0{,}05$ e $0{,}459$ con una campana larga $0{,}3$, quasi un terzo
dell'intervallo, che appiattisce l'onda. Con questa campana l'errore ai bordi
è più basso che all'interno, ma solo perché agli estremi l'onda vale zero,
come la curva appiattita.

Alla migliore delle cinque larghezze, la media pesata sbaglia ai bordi più del
doppio che all'interno ($0{,}202$ contro $0{,}089$). La retta locale, alla
stessa larghezza, porta l'errore ai bordi a $0{,}146$, e migliora un poco
anche quello all'interno. Con la campana stretta, $h = 0{,}02$, la retta
sbaglia al bordo più della media ($0{,}231$ contro $0{,}159$), perché pochi
punti tutti da un lato non bastano a fissarne la pendenza.

## Da una curva a molte: i modelli additivi

Spline e regressione a nucleo sono adatte soprattutto al caso di una sola
variabile. Con dieci colonne, una funzione flessibile di tutte e dieci insieme
richiederebbe una quantità di dati che nessuno possiede. È la maledizione della
dimensionalità, incontrata a proposito del {doc}`k-NN
<apprendimento-supervisionato>` e appena ritrovata nella regressione a nucleo.
Una griglia con $10$ caselle per lato ne ha $10$ in una dimensione, $100$ in
due, $1000$ in tre e $10^{10}$ in dieci: per avere un esempio in ogni casella
ne servirebbero dieci miliardi.

La via d'uscita consiste nel rinunciare alle interazioni, cioè agli effetti
che più colonne producono soltanto insieme. Il **modello additivo
generalizzato** (*Generalized Additive Model*, GAM), proposto da Trevor Hastie
e Robert Tibshirani nel 1986 {cite}`hastie1986generalized`, scrive la risposta
come somma di funzioni che dipendono ciascuna da una sola colonna,
$\theta_0 + f_1(x_1) + \dots + f_d(x_d)$, e stima ogni $f_j$ con una spline.
Il modello si dice «generalizzato» perché la somma può passare attraverso una
funzione di collegamento, come nella regressione logistica.

`````{tab} Elementare

L'idea è rinunciare a una cosa sola, sapendo esattamente quale. Invece della
domanda «come cambia il risultato al variare di tutte le colonne insieme?» si
pone, per ogni colonna, la domanda «come cambia al variare di questa colonna
da sola?», e poi si sommano le risposte. [Con dieci colonne le curve da
disegnare sono dieci, e dieci curve si possono disegnare anche con pochi
dati]{.pt-matita}.

Nel caso dell'affitto di una casa, una curva dice come cambia il prezzo al
crescere dei metri quadri: sale, ma sempre meno (i primi cinquanta metri
quadri valgono più dei cinquanta successivi). Un'altra curva dice come cambia
con la distanza dal centro: scende in fretta nei primi chilometri e poi si
appiattisce. Una terza mostra l'effetto dell'anno di costruzione, e non va
sempre nella stessa direzione: le case degli anni Sessanta valgono meno sia
di quelle nuove sia di quelle d'epoca. Ogni curva è disegnata da una spline,
e il prezzo stimato è la somma delle tre.

Ognuna delle tre curve indica uno scostamento, cioè di quanto il prezzo sale
o scende rispetto a un prezzo di partenza, che è scritto una sola volta per
tutte e tre. Questa convenzione serve a rendere le curve leggibili. Senza di
essa si potrebbe alzare di cento euro la curva dei metri quadri e abbassare
di cento quella della distanza, ottenendo esattamente gli stessi prezzi con
curve diverse, e nessuna delle tre curve, presa da sola, vorrebbe più dire
niente.

Le tre curve si trovano una alla volta, a turno. Si prende il prezzo di ogni
casa, gli si toglie la parte che le altre due curve spiegano già, e la curva
dei metri quadri si adatta a ciò che resta. Poi si fa lo stesso con la curva
della distanza, tenendo ferme le altre due, e infine con quella dell'anno di
costruzione. A quel punto si ricomincia il giro: a ogni giro le curve si
spostano sempre meno, finché smettono di muoversi.

Il vantaggio più evidente è che queste curve si possono guardare. Un modello
che restituisce soltanto un numero non dice da dove venga quel numero; con un
GAM si disegnano tre grafici, e in ciascuno si legge la forma di un effetto,
gobbe comprese, senza aver dovuto decidere in anticipo quale forma avesse.

Ciò a cui si rinuncia è che gli effetti possano influenzarsi a vicenda. Il
modello non può dire «i metri quadri contano di più se sei in centro», perché
questo è un effetto delle due colonne insieme, e in una somma di curve
separate non c'è posto per scriverlo. Se nei dati reali quel legame esiste,
il GAM non lo coglie, e non lo sbaglia di poco: lo perde per intero.

`````

`````{tab} Superiore

Un GAM sostituisce la parte lineare di un {doc}`modello lineare generalizzato
</MachineLearning/apprendimento-supervisionato>` con una somma di funzioni
univariate lisce:

$$
g\bigl(\mathbb{E}[y \mid \mathbf{x}]\bigr) = \theta_0 + \sum_{j=1}^{d} f_j(x_j),
$$

dove $d$ è il numero di colonne, $g$ è la funzione di collegamento e ogni
$f_j$ è una funzione liscia stimata dai dati, tipicamente una spline. La
funzione $g$ è l'identità per la regressione e la logit per la
classificazione; in quest'ultimo caso il modello è la regressione logistica in
cui i termini $\theta_j x_j$ sono sostituiti da $f_j(x_j)$. Per garantire
l'identificabilità si impone $\sum_{i} f_j(x_{ij}) = 0$ per ogni $j$, dove $i$
scorre sugli esempi e $x_{ij}$ è la $j$-esima colonna dell’$i$-esimo esempio;
in questo modo il livello medio confluisce in $\theta_0$.

La stima classica è il **backfitting**: si aggiorna ciclicamente

$$
\mathbf{f}_j \leftarrow \mathcal{S}_j \Bigl( \mathbf{y} - \theta_0\mathbf{1} - \textstyle\sum_{k \ne j} \mathbf{f}_k \Bigr),
\qquad \mathbf{f}_k = \bigl(f_k(x_{1k}), \dots, f_k(x_{mk})\bigr)^{\top},
$$

dove $\mathcal{S}_j$ è il lisciatore (*smoother*) della colonna $j$, cioè
l'operatore che adatta una curva in $x_j$ a un vettore di risposte (per
esempio una spline). A ogni passo si liscia quindi il residuo parziale
rispetto alla sola $x_j$, e si ripete il ciclo fino a convergenza. È lo schema
in cui si aggiorna una parte alla volta tenendo fermo tutto il resto, lo
stesso che torna nel $k$-means e nell'EM della {doc}`sezione su riduzione e
clustering <riduzione-clustering>`. Se ogni $\mathcal{S}_j$ è una proiezione,
il procedimento converge alla soluzione dei minimi quadrati vincolati allo
spazio additivo {cite}`buja1989linear`.

Per costruire un GAM con le B-spline bastano gli strumenti già introdotti: si
espande ogni colonna nella propria base e si risolve un unico problema
lineare regolarizzato. [La complessità cresce quindi linearmente con il numero
$d$ di colonne, non esponenzialmente]{.pt-matita}: la maledizione della
dimensionalità è evitata per costruzione, e in cambio lo spazio delle ipotesi
perde tutti i termini di interazione $f_{jk}(x_j, x_k)$.

La rinuncia è giustificata da un risultato di Stone
{cite}`stone1985additive`: se il modello additivo è vero e ogni $f_j$ è due
volte derivabile, l'errore quadratico di stima converge come $m^{-4/5}$, cioè
con la velocità che si ha con una sola variabile, qualunque sia $d$, mentre la
regressione a nucleo su tutte le colonne insieme converge come
$m^{-4/(4+d)}$.

Se invece il modello non è additivo, il GAM converge alla proiezione della
funzione vera sullo spazio delle somme additive, e perde per intero la
varianza della parte che resta fuori da questo spazio. Nell'esperimento con
l'interazione, in cui $x_1, x_2$ sono indipendenti e uniformi su $[-2, 2]$, il
prodotto $1{,}5\,x_1x_2$ resta fuori per intero
($\mathbb{E}[x_1x_2 \mid x_1] = 0$), e la sua varianza vale
$1{,}5^2\cdot(4/3)^2 = 4$.

`````

Il codice costruisce un GAM con gli strumenti già visti, cioè una spline per
ogni colonna e una regressione lineare che le somma, e lo mette alla prova due
volte: prima su dati che sono una somma di effetti separati, poi sugli stessi
dati con l'aggiunta di un'interazione. Il GAM è confrontato da una parte con
un modello lineare e dall'altra con un gradient boosting (una sequenza di
alberi decisionali), cioè con il più rigido e con il più flessibile dei tre
modelli.

```python
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, (800, 3))
def forma(X):
    return np.sin(3*X[:, 0]) + 0.5*X[:, 1]**2 - 0.8*X[:, 2]
y = forma(X) + rng.normal(0, 0.2, 800)

def gam(nodi=8):
    """Un GAM: una spline per colonna, sommate da una regressione lineare."""
    per_colonna = ColumnTransformer(
        [(f"s{j}", SplineTransformer(n_knots=nodi, degree=3), [j])
         for j in range(X.shape[1])])
    return make_pipeline(per_colonna, Ridge(alpha=1e-3))

pieghe = KFold(5, shuffle=True, random_state=0)
def mse(m, bersaglio):
    return -cross_val_score(m, X, bersaglio, cv=pieghe,
                            scoring="neg_mean_squared_error").mean()

print(f"lineare            MSE = {mse(LinearRegression(), y):.4f}")
print(f"GAM (spline)       MSE = {mse(gam(), y):.4f}")
print(f"boosting           MSE = {mse(HistGradientBoostingRegressor(random_state=0), y):.4f}")
print(f"rumore vero              {0.2**2:.4f}")

# ora con un'interazione, che un GAM per costruzione non può vedere
y2 = forma(X) + 1.5*X[:, 0]*X[:, 1] + rng.normal(0, 0.2, 800)
print()
print("con interazione x1*x2:")
print(f"GAM (spline)       MSE = {mse(gam(), y2):.4f}")
print(f"boosting           MSE = {mse(HistGradientBoostingRegressor(random_state=0), y2):.4f}")
```

```text
lineare            MSE = 0.7841
GAM (spline)       MSE = 0.0427
boosting           MSE = 0.0866
rumore vero              0.0400

con interazione x1*x2:
GAM (spline)       MSE = 4.4078
boosting           MSE = 0.2904
```

Sui dati additivi il GAM arriva a un errore di $0{,}0427$, contro un rumore
vero di $0{,}0400$: la parte riducibile dell'errore è quasi esaurita. Il
gradient boosting, pur essendo più flessibile, si ferma a $0{,}0866$, il
doppio, perché deve ricostruire a gradini una struttura additiva che il GAM
possiede già per come è costruito. Chi si aspetta che il modello più
flessibile sia anche il più preciso, qui trova il contrario.

Con l'interazione il GAM passa da $0{,}0427$ a $4{,}4078$, un errore cento
volte più grande, mentre il boosting passa da $0{,}0866$ a $0{,}2904$.
L'interazione, infatti, è costruita in modo che il GAM non ne possa cogliere
niente: con $x_1$ e $x_2$ indipendenti e simmetrici attorno allo zero, il
prodotto $x_1x_2$ non ha alcuna componente additiva.

In generale, un modello fondato su un'ipotesi forte sbaglia in questo modo:
perde tutto ciò che sta fuori dall'ipotesi, poco o tanto che sia.

## Dove stanno, in pratica

Spline e GAM stanno a metà strada fra la retta e i modelli del tutto liberi,
e hanno un campo d'impiego preciso.

Sono la scelta giusta quando valgono insieme tre condizioni: l'effetto di una
variabile è curvo e la sua forma non è nota; quell'effetto va mostrato a
qualcuno, con un grafico che si legga senza conoscere la statistica; e i dati
non sono moltissimi. La medicina e l'epidemiologia li usano da decenni per
questa ragione, e la {doc}`sezione sui modelli
trasparenti </Interpretabilita/modelli-trasparenti-e-importanza>` torna a
parlarne perché un GAM si può esaminare direttamente, senza che qualcuno
debba spiegarlo dopo.

[Sono invece la scelta sbagliata quando le interazioni sono il cuore del
problema]{.pt-matita}, e quando i dati sono immagini, suoni o testi: in questi
casi non ci sono colonne con un significato proprio di cui abbia senso
disegnare l'effetto, e servono altri modelli.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un polinomio unico, piegato troppo, oscilla, e sbaglia soprattutto ai bordi,
  dove niente lo tiene fermo dall'altra parte. È il fenomeno di Runge: al
  grado 21 il polinomio sbaglia ai bordi undici volte il rumore presente nei
  dati, pur restando impeccabile al centro.
- Una spline è la curva che assume il listello di legno dei cantieri navali
  quando le pendenze sono piccole: tante cubiche corte, raccordate in modo che
  sui paletti (i nodi) non si vedano né gradini, né spigoli, né scatti di
  curvatura.
- In una spline la flessibilità si aggiunge dove serve, un tratto alla volta;
  in un polinomio si aggiunge ovunque.
- La spline naturale obbliga la curva a proseguire dritta oltre gli estremi,
  e così rende tranquilla la curva ai bordi, cioè dove i modelli sbagliano di
  più.
- La smoothing spline aggancia il listello ai punti con degli elastici e
  regola con una manopola la rigidità del legno, dallo spago che passa per
  ogni punto al righello che non si piega. Con la manopola girata tutta verso
  il rigido si ottiene una retta, come mostra il calcolo: la flessibilità che
  resta è $2{,}0026$, contro il $2$ esatto di una retta vera.
- La regressione a nucleo (la media che scivola) stima il valore in un punto
  con la media dei vicini, pesati da una campana. La manopola è la larghezza
  della campana: stretta insegue il rumore, larga appiattisce la curva. Ai
  bordi, dove i vicini stanno da una parte sola, la media si sposta; una retta
  locale al posto della media corregge gran parte dello spostamento, purché la
  finestra contenga abbastanza case.
- Un GAM somma una curva per ogni colonna, e così mostra la forma di ciascun
  effetto separatamente. La rinuncia dichiarata è che gli effetti non possono
  influenzarsi a vicenda: se nei dati due colonne contano insieme, il GAM non
  se ne accorge.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'interpolazione polinomiale su nodi equispaziati può divergere (Runge): la
  costante di Lebesgue cresce esponenzialmente e i polinomi hanno supporto
  globale, quindi ogni coefficiente agisce ovunque. Cambiare base rimedia al
  cattivo condizionamento, ma non alla globalità del supporto.
- Una spline cubica con $K$ nodi è cubica a tratti con continuità di $f$,
  $f'$, $f''$ nei nodi: $4(K+1) - 3K = K+4$ gradi di libertà, che diventano $K$
  imponendo la naturalità ($f'' = f''' = 0$ fuori dai nodi estremi).
- La base operativa sono le B-spline, a supporto locale (quattro intervalli):
  la matrice di disegno è a banda e ben condizionata, e ha rango pieno se e
  solo se i dati permettono di scegliere $K+4$ punti in ordine crescente, con
  l’$i$-esimo nel supporto della $i$-esima funzione di base (condizione di
  Schoenberg e Whitney).
- La smoothing spline minimizza $\sum_i (y_i - f(x_i))^2 + \lambda \int f''^2$;
  il minimo su uno spazio di dimensione infinita è una spline cubica naturale
  con nodi nei dati. La complessità si misura con i gradi di libertà effettivi
  $\operatorname{tr}(\mathbf{S}_\lambda)$, che vanno da $m$ a $2$. Nella base
  B-spline il problema è una Ridge generalizzata, che non penalizza le rette.
- La regressione a nucleo di Nadaraya-Watson è una media pesata, con pesi dati
  da una campana di larghezza $h$ centrata in $x_0$: distorsione $O(h^2)$ e
  varianza $O\big(1/(mh)\big)$ danno $h \propto m^{-1/5}$ ed errore quadratico
  $m^{-4/5}$. Al bordo la distorsione sale a $O(h)$; la regressione lineare
  locale la riporta a $O(h^2)$, con un aumento della varianza (circa il triplo
  nel punto estremo), e all'interno toglie la distorsione di progetto
  $f'p'/p$. Con nucleo gaussiano, chiavi di norma comune e $h^2 = \sqrt{d_k}$
  coincide con l'attenzione dei Transformer, che in più apprende le
  proiezioni da cui si ottengono query e chiavi.
- Un GAM pone $g(\mathbb{E}[y \mid \mathbf{x}]) = \theta_0 + \sum_j f_j(x_j)$:
  costo lineare nel numero di colonne invece che esponenziale, ma senza
  interazioni. Si stima con il backfitting, cioè lisciando i
  residui parziali una variabile per volta; se il modello è vero l'errore va
  come $m^{-4/5}$ qualunque sia $d$ (Stone).
- Il compromesso è misurabile in tutte e due le direzioni: su dati additivi il
  GAM batte un gradient boosting (MSE $0{,}0427$ contro $0{,}0866$, con rumore
  irriducibile $0{,}0400$); aggiunta un'interazione senza componente additiva,
  sale a $4{,}4078$ perché ne perde tutta la varianza, mentre il boosting passa
  da $0{,}0866$ a $0{,}2904$.
```

`````

Spline e GAM sono legati agli alberi e alle macchine a vettori di supporto da
una domanda comune: quanta struttura mettere nel modello prima di guardare i
dati. La retta ne mette troppa, e non si piega; il polinomio ne toglie troppa,
e si piega dove non deve. La spline mette la struttura al posto giusto,
perché impone che la curva sia regolare senza imporne la forma; la
regressione a nucleo chiede la stessa regolarità per un'altra strada, pesando
i vicini invece di penalizzare le pieghe. Il GAM applica lo stesso principio
un livello più in alto, alle colonne. Gli {doc}`alberi decisionali
<alberi-ensemble>` rispondono alla stessa domanda con lo strumento opposto:
spezzano la linea in gradini invece di piegarla.
