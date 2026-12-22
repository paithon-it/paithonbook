---
titolo_ricerca: "Processi gaussiani: previsioni con incertezza"
descrizione: "Come funziona un processo gaussiano: una distribuzione sulle
  curve, il ruolo del kernel, previsioni con media e incertezza, e il costo
  computazionale."
---
# Processi gaussiani: prevedere con l'incertezza

Fra due previsioni del tempo può esserci una differenza piccola in apparenza,
ma decisiva. La prima, «domani 24 gradi», è un numero solo: sembra sicura, ma
non dice quanto ci si possa fidare. La seconda, «domani tra 21 e 27», è meno
precisa ma comunica di più, perché oltre alla stima dichiara *quanto il modello
non sa*.

Quasi tutti i modelli visti finora (la retta di best fit, la regressione
logistica, il k-NN) restituiscono una stima puntuale, cioè un numero solo, come
la prima previsione. La regressione logistica dice anche quanto è sicura della
classe che sceglie. Nessuno dei tre, però, dice quanto il modello sia incerto
sulla funzione che ha imparato, un'incertezza che dovrebbe crescere man mano
che ci si allontana dai dati. Il **processo gaussiano** (*Gaussian process*,
GP) restituisce la stima insieme a questa incertezza.

La grandezza da prevedere, ad esempio la temperatura in ogni punto di una
regione, è una funzione sconosciuta $f(\mathbf{x})$. In probabilità si chiama
**processo** una famiglia di quantità casuali, una per ogni punto. Nel nostro
caso la quantità casuale associata al punto $\mathbf{x}$ è il valore
$f(\mathbf{x})$. Il processo si dice *gaussiano* perché i valori in un
qualunque gruppo di punti, considerati insieme, seguono la distribuzione a
campana di Gauss, con un valore centrale e un margine di oscillazione intorno a
quel valore.

L'idea ha più di un'origine: la previsione con i processi gaussiani risale
almeno a Kolmogorov (1941) e a Wiener (1949), che la studiavano sulle serie
temporali, cioè su misure prese una dopo l'altra nel tempo
{cite}`rasmussen2006gaussian`.

Un'altra origine, indipendente dalla prima, viene dalle miniere. Nel 1951
Danie Krige, un giovane ingegnere sudafricano, affrontava il problema più
costoso delle miniere d'oro del Witwatersrand. Ogni carotaggio (un pozzo di
saggio scavato per misurare la concentrazione del minerale) costava
moltissimo, e i punti campionati erano per forza pochi e sparsi: bisognava
stimare quanto oro ci fosse *tra* un pozzo e l'altro. Krige propose di
usare medie pesate dei campioni vicini, con pesi scelti in modo statistico.

Nei primi anni Sessanta il matematico francese Georges Matheron diede al metodo
una forma rigorosa e, in onore di Krige, lo chiamò *kriging*: è il nome che
porta ancora oggi in geostatistica. Nel machine learning, invece, la stessa
matematica è arrivata dalla statistica bayesiana con il nome che aveva in
probabilità, e oggi il processo gaussiano è un modello standard per la
regressione con incertezza {cite}`rasmussen2006gaussian`.

## Una distribuzione sulle curve, non una sola

La regressione lineare restituisce *una* retta, quella di best fit. Il processo
gaussiano restituisce invece una distribuzione su tutte le funzioni compatibili
con i dati, in cui ciascuna funzione ha la propria plausibilità.

`````{tab} Elementare

Sopra un tavolo è teso un fascio di fili elastici. Ogni filo è una possibile
curva "vera", un modo in cui il mondo potrebbe comportarsi. Prima di
qualsiasi misura, in ogni punto del tavolo i fili si raccolgono intorno alla
stessa altezza: moltissimi passano vicino a quella quota, pochi se ne scostano
parecchio, pochissimi stanno molto più in alto o molto più in basso.

Punta il dito su un punto qualunque del tavolo e guarda soltanto le altezze dei
fili in quel punto: si distribuiscono a forma di campana. Se poi scegli tre
punti insieme e prendi da ogni filo la terna delle sue altezze, anche le terne
seguono una campana. Lo stesso vale per un gruppo qualsiasi di punti, ed è
questa regolarità a dare il nome al metodo.

Ogni misura è un chiodo piantato nel tavolo: da quel momento i fili devono
passargli accanto, quasi toccandolo, e quelli che passano lontano vengono
scartati. [Vicino ai chiodi il fascio si stringe e i fili quasi si
sovrappongono; lontano dai chiodi si riapre a ventaglio, perché nulla lo
vincola]{.pt-matita}.

I chiodi, però, non cambiano la natura del fascio. Anche dopo averli piantati,
in ogni punto del tavolo le altezze dei fili si raccolgono intorno a un centro e
formano una campana. Rispetto a prima, il centro si è spostato verso i dati e la
campana si è ristretta.

La previsione del processo gaussiano è dunque doppia: *dove passa in media il
fascio*, che è la stima, e *quanto è largo in quel punto*, che è l'incertezza.
È una previsione come «tra 21 e 27», stretta dove hai misurato e larga dove il
modello sta tirando a indovinare.

`````

`````{tab} Superiore

[Un processo gaussiano è una distribuzione di probabilità sulle
funzioni]{.pt-matita}:

$$
f \sim \mathcal{GP}\big(\mu(\mathbf{x}),\, k(\mathbf{x}, \mathbf{x}')\big),
$$

dove $\mu(\mathbf{x})$ è la funzione media, spesso posta a zero dopo aver
centrato i dati, e $k(\mathbf{x}, \mathbf{x}')$ è la funzione di covarianza, o
kernel. Il processo è definito da questa proprietà: per *qualunque* insieme
finito di $q$ punti $\mathbf{x}_1, \dots, \mathbf{x}_q$, il vettore dei valori
$\big(f(\mathbf{x}_1), \dots, f(\mathbf{x}_q)\big)$ ha distribuzione gaussiana
multivariata, con medie $\mu(\mathbf{x}_i)$ e covarianze $k(\mathbf{x}_i,
\mathbf{x}_j)$. Si tratta di un *prior* sulle funzioni: prima di osservare i
dati, sono possibili tutte le curve coerenti con il kernel. Condizionata alle
osservazioni, la distribuzione si restringe, e il risultato è ancora un
processo gaussiano {cite}`rasmussen2006gaussian`.

Non tutte le funzioni $k$ sono ammissibili. Perché quelle covarianze
definiscano una gaussiana per ogni scelta dei punti, ogni matrice
$[k(\mathbf{x}_i, \mathbf{x}_j)]_{ij}$ deve essere simmetrica e semidefinita
positiva: è la stessa condizione vista in {doc}`Il kernel trick <svm-kernel>`.

Il legame con i modelli già visti si vede ragionando sui pesi. Se
$f(\mathbf{x}) = \boldsymbol{\phi}(\mathbf{x})^\top\mathbf{w}$ con $\mathbf{w}
\sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_p)$, allora $f$ è un processo
gaussiano con $k(\mathbf{x},\mathbf{x}') =
\boldsymbol{\phi}(\mathbf{x})^\top\boldsymbol{\Sigma}_p\,\boldsymbol{\phi}(\mathbf{x}')$,
e con $\boldsymbol{\phi}(\mathbf{x}) = \mathbf{x}$ si ottiene la regressione
lineare bayesiana. Anche su una retta, dunque, si può mantenere una
distribuzione invece di una stima sola. Un kernel come l'RBF corrisponde a
infinite funzioni di base; per questo il processo gaussiano lavora direttamente
con il kernel, come la SVM. Se la perdita è la somma dei quadrati degli errori,
la media a posteriori coincide con la *kernel ridge regression* (la regressione
ridge con il kernel trick) con penalità $\lambda = \sigma_n^2$, la varianza del
rumore di misura, e rispetto a questa il processo gaussiano aggiunge la
covarianza {cite}`rasmussen2006gaussian`.

`````

## Il kernel: chi è vicino si somiglia

Resta da capire che cosa renda lisce, e non frastagliate, le curve che il
modello considera possibili. A deciderlo è la **funzione di covarianza**
$k(\mathbf{x}, \mathbf{x}')$, detta anche *kernel*: una regola che stabilisce
quanto debbano somigliarsi i valori della funzione in due punti $\mathbf{x}$ e
$\mathbf{x}'$. Con media nulla, il kernel è l'unica cosa da specificare, e
determina da solo la regolarità delle curve. È lo stesso oggetto del
{doc}`kernel trick <svm-kernel>`, usato qui come covarianza.

`````{tab} Elementare

Fra Modena e Bologna ci sono quaranta chilometri. Se a Modena il termometro
segna 24 gradi, a Bologna ti aspetti quasi la stessa temperatura; ad Ancona, a
più di duecento chilometri, quella lettura dice ormai poco. Il kernel traduce
questa intuizione in un numero fra 0 e 1, che vale quasi 1 per due città
vicinissime e quasi 0 per due città lontanissime.

Una manopola, detta raggio d'influenza, stabilisce fin dove arriva l'effetto di
una lettura. Se il raggio è corto, la lettura di Modena non vincola Bologna, che
resta libera di segnare qualunque temperatura, e fra un termometro e l'altro la
curva procede a zigzag. Se il raggio è lungo, Modena vincola strettamente
Bologna, e Bologna a sua volta vincola Ferrara; una catena di vincoli come
questa non ammette salti bruschi, e ne escono curve morbide e distese.

Le distanze si misurano in raggi: con un raggio di quaranta chilometri, Bologna
sta a distanza $1$ da Modena. La somiglianza diminuisce con la distanza
seguendo una campana. Per calcolarla si prende la distanza in raggi, la si eleva
al quadrato, se ne prende la metà e la si mette all'esponente con il segno
meno: si ottiene $e^{-d^2/2}$ (con $e \approx 2{,}718$).

A Bologna, che sta a distanza $1$, la somiglianza vale
$e^{-0{,}5} \approx 0{,}61$; a ottanta chilometri, distanza $2$, vale
$e^{-2} \approx 0{,}14$; a centoventi, distanza $3$, vale
$e^{-4{,}5} \approx 0{,}01$, e Ancona, ancora più lontana, è ormai fuori
portata. Vicino al termometro la campana scende dolcemente, e a un
raggio di distanza la somiglianza è ancora sopra la metà; a tre raggi è
praticamente sparita.

Una seconda manopola, l'ampiezza, stabilisce di quanto oscillano le letture:
un grado di scarto, oppure dieci. Nessuna delle due manopole si regola a mano.
Si provano diverse posizioni, e a ciascuna si assegna un voto calcolato sulle
letture dei termometri che hai già.

Il voto penalizza due estremi opposti. Con un raggio cortissimo ogni città è
indipendente dalle altre, e il modello si adatterebbe a qualsiasi tabella di
temperature, anche a quaranta gradi a Modena e zero a Bologna. Un modello che
si adatta a qualunque tabella non ha previsto nulla, e riceve un voto basso.
Con un raggio lunghissimo, invece, mezza Italia dovrebbe segnare la stessa
temperatura; le tue letture lo smentiscono, e anche questa posizione riceve un
voto basso.

Così, una parte del voto premia le posizioni che spiegano bene le tue letture;
l'altra toglie punti a quelle che avrebbero spiegato altrettanto bene troppe
tabelle diverse dalla tua. [Il voto più alto va a una posizione
intermedia]{.pt-matita}.

Le posizioni con un buon voto, però, sono più di una, e chi gira la manopola
sempre nello stesso verso si ferma sulla prima che incontra. Per questo la
ricerca si ripete cinque volte, partendo ogni volta da una posizione scelta a
caso, e alla fine si tiene quella con il voto più alto.

Tutto il procedimento si regge su un'ipotesi: che la temperatura cambi sempre
gradualmente da una città all'altra. Su un valico, sulla costa o al margine di
un temporale l'ipotesi non vale, perché la temperatura può cambiare di cinque
gradi in due chilometri, e il fascio non è in grado di riprodurre quel salto.
Lo attraversa con una rampa, senza dare alcun segnale: la banda d'incertezza,
cioè la larghezza del fascio, si stringe dove i termometri sono fitti, non dove
le loro letture sono state sorprendenti. Sopra il valico, con due misure lì
accanto, la banda resta stretta anche se la previsione è sbagliata.

`````

`````{tab} Superiore

Il kernel più usato è l’RBF (*Radial Basis Function*, o gaussiano):

$$
k(\mathbf{x}, \mathbf{x}') = \sigma_f^2
\exp\!\left(-\frac{\lVert \mathbf{x} - \mathbf{x}'\rVert^2}{2\ell^2}\right),
$$

dove $\sigma_f^2$ è la **varianza di segnale**, che fissa l'ampiezza tipica
delle oscillazioni delle funzioni campionate, e $\ell$ è la **lunghezza-scala**
(*lengthscale*), cioè l'unità in cui il kernel misura le distanze. Qui $\ell$ è
una lunghezza, e non va confusa con la perdita su un esempio, indicata altrove
con la stessa lettera. A distanza $\ell$ due valori sono ancora ben correlati,
e la correlazione diventa trascurabile solo intorno a $3\ell$.

È lo stesso kernel del {doc}`kernel trick <svm-kernel>`, con
$\gamma = 1/(2\ell^2)$: la larghezza che là si chiamava $\sigma$ qui si chiama
$\ell$. In scikit-learn la si passa a `RBF` come `length_scale` $=\ell$, mentre
`SVC` richiede `gamma` $=1/(2\ell^2)$. Con $\ell = 1$, ad esempio, due punti a
distanza $1$ hanno correlazione $e^{-0{,}5} \approx 0{,}61$, mentre a distanza
$3$ la correlazione scende a $e^{-4{,}5} \approx 0{,}01$. Una $\ell$ piccola
produce funzioni che variano rapidamente e si decorrelano a breve distanza;
una $\ell$ grande produce funzioni lisce, correlate anche a grande distanza.
Quando gli input hanno scale diverse si usa una lunghezza-scala per ogni
dimensione (*automatic relevance determination*; in scikit-learn
`RBF(length_scale=[…])`).

Il kernel RBF genera funzioni infinitamente derivabili, cioè impone
un'ipotesi di regolarità forte, che Stein giudica irrealistica per molti
processi fisici. L'alternativa standard è la famiglia di Matérn, che ha un
parametro di regolarità $\nu$: le funzioni sono $j$ volte derivabili in media
quadratica se e solo se $\nu > j$, e l'RBF si ottiene nel limite
$\nu \to \infty$. I due casi più usati hanno forma chiusa; posto
$r = \lVert\mathbf{x} - \mathbf{x}'\rVert$, si ha:

$$
k_{3/2}(r) = \sigma_f^2\Big(1+\frac{\sqrt3\,r}{\ell}\Big)e^{-\sqrt3\,r/\ell},
\qquad
k_{5/2}(r) = \sigma_f^2\Big(1+\frac{\sqrt5\,r}{\ell}+\frac{5r^2}{3\ell^2}\Big)e^{-\sqrt5\,r/\ell}
$$

(`Matern(nu=1.5)` e `Matern(nu=2.5)` in scikit-learn)
{cite}`rasmussen2006gaussian`. Nessun kernel stazionario, però, può
rappresentare una discontinuità vera, come il salto di temperatura su un
valico: per descriverla servono kernel che cambiano con la posizione, oppure un
modello con un punto di rottura.

Gli iperparametri $(\sigma_f, \ell)$ non si fissano a mano: si stimano
massimizzando la **verosimiglianza marginale** (*marginal likelihood*) dei
dati, e `scikit-learn` lo fa durante il `fit`. Il criterio è il logaritmo della
densità di $\mathbf{y}$ dopo aver marginalizzato la funzione:

$$
\log p(\mathbf{y} \mid \mathbf{X}) =
-\tfrac{1}{2} \mathbf{y}^\top
\big(\mathbf{K} + \sigma_n^2\mathbf{I}\big)^{-1} \mathbf{y}
-\tfrac{1}{2} \log\big\lvert \mathbf{K} + \sigma_n^2\mathbf{I} \big\rvert
-\tfrac{m}{2}\log 2\pi ,
$$

dove $\mathbf{K}$ è la matrice del kernel fra i punti di addestramento
($K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$), $\sigma_n^2$ è la varianza del
**rumore di misura**, da non confondere con la varianza di segnale $\sigma_f^2$
del kernel, $\mathbf{I}$ è la matrice identità e $m$ è il numero di esempi.

La formula discende dal modello $\mathbf{y} = \mathbf{f} +
\boldsymbol{\varepsilon}$, con $\mathbf{f} \sim \mathcal{N}(\mathbf{0},
\mathbf{K})$ e un rumore $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0},
\sigma_n^2\mathbf{I})$ indipendente. La somma di due gaussiane indipendenti è
infatti ancora gaussiana, con covarianza pari alla somma delle due, per cui
$\mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{K} + \sigma_n^2\mathbf{I})$, e
la formula è il logaritmo di questa densità. Quando $\sigma_n$ non è fissato,
rientra anch'esso fra gli iperparametri.

Il primo termine premia l'aderenza ai dati, mentre il secondo, il logaritmo
del determinante, penalizza i kernel molto flessibili, quelli che
ammettono troppe funzioni diverse. Il criterio contiene così il rasoio di
Occam: [la complessità è già penalizzata nella stima degli
iperparametri]{.pt-matita}, e per sceglierli non serve un validation set.

Il criterio, però, non sostituisce la valutazione del modello addestrato.
Massimizzare la verosimiglianza marginale può portare all'overfitting quando
gli iperparametri sono molti e i dati pochi {cite}`rasmussen2006gaussian`, e
non protegge da un kernel scelto male. La verosimiglianza marginale, inoltre,
in generale non è concava negli iperparametri e può avere più massimi locali
{cite}`rasmussen2006gaussian`. Per questo, in pratica, l'ottimizzazione si fa
ripartire cinque volte da inizializzazioni casuali e si tiene il massimo più
alto; in `scikit-learn` lo si ottiene con `n_restarts_optimizer=5`, un
parametro il cui valore predefinito è zero.

`````

## La previsione: media e incertezza insieme

La previsione si ottiene passando dal **prior**, la distribuzione sulle
funzioni prima di osservare qualsiasi misura, alla **posteriore**, la
distribuzione condizionata alle osservazioni. In concreto, la
previsione è la posteriore valutata nei punti che interessano.

`````{tab} Elementare

Ogni punto osservato *stringe* il fascio nelle sue vicinanze. Le curve che non
passano accanto al punto vengono scartate, e quelle che restano sono quasi
d'accordo fra loro, per cui lì la banda d'incertezza si riduce a un filo.
Lontano dai punti (fra un dato e l'altro, o fuori dalla zona esplorata)
sopravvivono curve molto diverse, e la banda si riapre.

Per ogni punto in cui vuoi una previsione, il risultato è fatto di due numeri,
e nessuno dei due si cerca per tentativi: una volta piantati i chiodi e fissate
le manopole, entrambi si ottengono con un calcolo diretto.

Il primo numero è la stima, e si calcola come faceva Krige nelle miniere: si
prendono le misure disponibili, si moltiplica ciascuna per un peso e si sommano
i risultati. È il kernel a stabilire i pesi, che non dipendono soltanto da
quanto ogni misura è vicina al punto che interessa, ma anche da quanto le misure
si somigliano fra loro. Per prevedere la temperatura a Bologna, ad esempio, il
termometro di Modena conta più di tutti gli altri, mentre due termometri nella
stessa piazza danno quasi la stessa informazione, e insieme non contano il
doppio di uno solo. Lontano da tutti i termometri, infine, i pesi diventano
trascurabili, e la stima torna al valore da cui il modello partiva prima di
qualsiasi misura.

Il secondo numero è la larghezza del fascio, e si ottiene con una sottrazione.
Si parte dall'incertezza che c'era prima di misurare, cioè dall'apertura del
ventaglio libero, e [si toglie la parte che le misure hanno già
spiegato]{.pt-matita}. Accanto a un chiodo la sottrazione porta via quasi
tutto, e del fascio resta un filo; lontano dai chiodi non c'è niente da
togliere, e la larghezza torna quella di partenza.

Se la stima è 24 gradi e la banda va da 21 a 27, il modello sta dicendo:
«quasi certamente la temperatura vera è lì in mezzo». Questa banda risponde
alla domanda «quanti gradi ci sono ora a Bologna».

C'è però una domanda vicina, ma diversa: «quanto segnerà il termometro che ci
metto domani». La banda che le risponde è più larga, perché comprende anche
l'errore dello strumento. La differenza si vede bene in un caso estremo: in una
città in cui hai cento misure, la banda sulla temperatura vera si assottiglia
fin quasi a sparire, mentre quella sulla lettura di domani non scende mai sotto
l'errore del termometro.

Una banda larghissima è il modo in cui il modello ammette di non avere dati per
rispondere.

`````

`````{tab} Superiore

Siano $\mathbf{X}$ gli $m$ punti di addestramento
$\mathbf{x}_1, \dots, \mathbf{x}_m$, con osservazioni rumorose $\mathbf{y}$
(come sempre, $m$ è il numero di esempi), e siano $\mathbf{X}_*$ gli $m_*$
punti in cui vogliamo la previsione. Il calcolo è un condizionamento gaussiano.
Se il prior ha media nulla e il rumore di misura è gaussiano e indipendente da
un punto all'altro, per definizione di processo gaussiano le osservazioni e i
valori nei punti nuovi sono congiuntamente gaussiani,

$$
\begin{pmatrix}\mathbf{y}\\ \mathbf{f}_*\end{pmatrix}
\sim \mathcal{N}\!\left(\mathbf{0},\;
\begin{pmatrix}\mathbf{K} + \sigma_n^2\mathbf{I} & \mathbf{K}_*\\ \mathbf{K}_*^{\!\top} & \mathbf{K}_{**}\end{pmatrix}\right),
$$

e la distribuzione di un blocco condizionata all'altro è ancora gaussiana, con
media e covarianza in forma chiusa, date dal complemento di Schur
{cite}`rasmussen2006gaussian`:

$$
\boldsymbol{\mu}_* = \mathbf{K}_*^\top
\big(\mathbf{K} + \sigma_n^2 \mathbf{I}\big)^{-1} \mathbf{y},
\qquad
\boldsymbol{\Sigma}_* = \mathbf{K}_{**} - \mathbf{K}_*^\top
\big(\mathbf{K} + \sigma_n^2 \mathbf{I}\big)^{-1} \mathbf{K}_*,
$$

dove $\mathbf{K} \in \mathbb{R}^{m \times m}$ è la matrice del kernel fra i
punti di addestramento ($K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$),
$\mathbf{K}_* \in \mathbb{R}^{m \times m_*}$ è quella fra i punti di
addestramento e i punti nuovi, $\mathbf{K}_{**}$ quella fra i punti nuovi,
$\sigma_n^2$ la varianza del rumore di misura, $\mathbf{y}$ il vettore delle
osservazioni e $\mathbf{I}$ la matrice identità.

La media è un predittore lineare,
$\boldsymbol{\mu}_* = \mathbf{W}^\top\mathbf{y}$ con
$\mathbf{W} = (\mathbf{K}+\sigma_n^2\mathbf{I})^{-1}\mathbf{K}_*$, e coincide
con il kriging nella variante a media nota. Si noti che i pesi non
misurano soltanto la vicinanza: tengono conto anche di quanto le osservazioni
sono correlate fra loro, possono essere negativi e non sommano a uno.

Lontano dai dati si ha $\mathbf{K}_* \to \mathbf{0}$, e la media torna a
quella del prior, che è zero. Per questo, nell'esempio con la sinusoide, a
$x = 8{,}0$ la media vale $+0{,}12$ e non un valore vicino a
$\sin 8 \approx 0{,}99$, che resta comunque dentro la banda. Il prior a media
nulla, d'altra parte, è una scelta: con `normalize_y=True` scikit-learn centra
le osservazioni, e lontano dai dati la stima torna alla loro media.

La covarianza $\boldsymbol{\Sigma}_*$ è la varianza del prior
($\mathbf{K}_{**}$) *meno* l'informazione che le osservazioni forniscono sulla
funzione, e non dipende da $\mathbf{y}$. A iperparametri fissati, quindi, [la
banda dipende da dove si è misurato, non da che cosa si è
misurato]{.pt-matita}, e una misura sorprendente non la allarga
{cite}`rasmussen2006gaussian`. Vicino ai dati il termine sottratto è quasi pari
alla varianza del prior, e l'incertezza crolla; lontano dai dati è quasi
nullo, e l'incertezza torna quella del prior.

La banda al 95% sulla funzione, punto per punto, è
$\boldsymbol{\mu}_* \pm 2\sqrt{\operatorname{diag}(\boldsymbol{\Sigma}_*)}$, e
vale per ogni $\mathbf{x}_*$ preso da solo, non per la curva intera. È la banda
che si ricava da `scikit-learn` con `return_std=True` quando il rumore entra
attraverso `alpha`, come nell'esempio con la sinusoide. Se invece il kernel
contiene un `WhiteKernel`, la deviazione standard restituita include già il
rumore, ed è quella relativa a una nuova osservazione.

La banda sulla funzione non va confusa con l'intervallo su una nuova
osservazione, per il quale alla varianza a posteriori della funzione va
aggiunto il rumore di misura: l'intervallo è $\boldsymbol{\mu}_* \pm
2\sqrt{\operatorname{diag}(\boldsymbol{\Sigma}_*) + \sigma_n^2}$. Dove le
misure si infittiscono, la banda sulla funzione si restringe fin quasi a
sparire, mentre la semiampiezza dell'intervallo su una nuova osservazione non
scende mai sotto $2\sigma_n$. Se la domanda è «che valore misurerò domani»,
serve l'intervallo; se è «quanto vale la grandezza vera», serve la banda sulla
funzione.

Nella classificazione la verosimiglianza non è più gaussiana, e la posteriore
non ha forma chiusa: servono approssimazioni, come quella di Laplace o
l’*expectation propagation*; `GaussianProcessClassifier` di scikit-learn usa
quella di Laplace {cite}`rasmussen2006gaussian`.

`````

La {numref}`fig-processo-gaussiano` mostra il meccanismo. Sui punti osservati
la banda si stringe fin quasi a toccarli, ma non del tutto, perché ogni punto è
una misura sola, e rumorosa: più misure nello stesso punto la stringerebbero
ancora. Nel vuoto fra due misure e ai bordi, dove i dati mancano, la banda si
riapre.

```{figure} ../figures/processo-gaussiano.svg
:name: fig-processo-gaussiano
:alt: Grafico di una regressione con processo gaussiano, con sei punti osservati, la curva media a posteriori, due curve campione plausibili e una banda di incertezza che si stringe in prossimità dei punti e si allarga dove mancano dati.
:width: 90%

La previsione di un processo gaussiano: la banda d'incertezza si stringe sui
punti osservati e si riapre dove i dati mancano.
```

## In pratica, con scikit-learn

Proviamo il metodo su un caso da manuale: pochi punti rumorosi di una
sinusoide, che fanno la parte di otto esperimenti costosi.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

# Otto misure "costose" di una sinusoide, con rumore
rng = np.random.default_rng(0)
X_train = rng.uniform(0, 6, size=(8, 1))
y_train = np.sin(X_train).ravel() + rng.normal(0, 0.1, size=8)

# Kernel RBF; alpha è la varianza del rumore delle osservazioni
kernel = 1.0 * RBF(length_scale=1.0)
gp = GaussianProcessRegressor(kernel=kernel, alpha=0.1**2,
                              n_restarts_optimizer=5, random_state=0)
gp.fit(X_train, y_train)          # stima anche sigma_f e l dai dati

# Previsione CON incertezza: media e deviazione standard
X_test = np.array([[1.5], [3.0], [8.0]])
media, dev_std = gp.predict(X_test, return_std=True)

print("i punti misurati:", np.sort(X_train.ravel()).round(2))
for x, mu, s in zip(X_test.ravel(), media, dev_std):
    print(f"x = {x:.1f}  ->  f(x) = {mu:+.2f} ± {2 * s:.2f}")
print("kernel stimato:", gp.kernel_)
```

```text
i punti misurati: [0.1  0.25 1.62 3.64 3.82 4.38 4.88 5.48]
x = 1.5  ->  f(x) = +0.83 ± 0.20
x = 3.0  ->  f(x) = +0.07 ± 0.36
x = 8.0  ->  f(x) = +0.12 ± 1.38
kernel stimato: 0.706**2 * RBF(length_scale=1.27)
```

La riga più importante è quella con `return_std=True`: accanto a ogni
previsione il modello restituisce la sua deviazione standard, cioè di quanto il
valore vero si scosta tipicamente dalla stima. È la deviazione standard della
funzione, cioè della grandezza vera, e non comprende il rumore delle misure,
che il codice dichiara a parte con `alpha`. Nella stampa la raddoppiamo,
perché in una distribuzione a campana circa il $95\%$ dei casi cade fra due
deviazioni standard sotto la media e due sopra. Questa percentuale è una
proprietà della campana, non una nostra scelta; per questo un intervallo largo
due deviazioni standard per parte si interpreta come «quasi certamente il
valore sta lì dentro».

Le tre previsioni stampate mostrano tre livelli di incertezza. A $x = 1{,}5$,
accanto a un punto osservato, la banda è strettissima ($\pm 0{,}20$). Il punto
$x = 3{,}0$ sta ancora *dentro* l'intervallo esplorato, ma in mezzo a un buco:
fra $1{,}62$ e $3{,}64$ l'elenco dei punti misurati non ne contiene nessuno, e
$3{,}0$ cade proprio in quel vuoto. Qui la banda si allarga già a
$\pm 0{,}36$, quasi il doppio, ma resta utile.

A $x = 8{,}0$, fuori dall'intervallo dei dati, la banda arriva a
$\pm 1{,}38$, un valore vicino all'ampiezza del prior ricavata dal kernel
stimato, $2\sigma_f = 2 \cdot 0{,}706 \approx 1{,}41$. Lontano dai dati il
modello torna all'incertezza di partenza, e lo dichiara.

In generale, dunque, [l'incertezza non distingue fra «dentro» e «fuori»
l'intervallo esplorato, e dipende soprattutto dalla distanza dai dati più
vicini]{.pt-matita}.

## Costo computazionale, e dove conviene

Il processo gaussiano esatto ha un costo di calcolo che cresce con il cubo del
numero di esempi, e questo ne limita l'uso ai problemi con pochi dati.

`````{tab} Elementare

Il processo gaussiano non costruisce un riassunto dei dati da consultare in
seguito: conserva *tutte* le osservazioni, e prima di rispondere le confronta
tutte a due a due. Si comporta come un medico che, prima di aprire
l'ambulatorio, rilegge le cartelle di tutti i pazienti avuti e le confronta fra
loro, e poi, a ogni visita, confronta il paziente nuovo con ciascuna cartella.
Con qualche centinaio di pazienti il metodo funziona benissimo; verso le decine
di migliaia comincia a diventare impraticabile, e oltre servono scorciatoie o
molte schede grafiche.

La preparazione è più onerosa di quanto l'immagine del medico faccia pensare.
Confrontare tutte le coppie richiede già un tempo che cresce con il quadrato
del numero di pazienti: se i pazienti raddoppiano, le coppie quadruplicano. Le
somiglianze, inoltre, non si esaminano una per una: vanno considerate tutte
insieme, come in un sistema di equazioni in cui ogni equazione dipende dalle
altre. Questo moltiplica il tempo per un altro fattore, proporzionale al
numero dei pazienti. Il lavoro cresce così con il cubo: raddoppiare i pazienti
lo moltiplica per otto ($2 \times 2 \times 2$), e passare da mille a diecimila
pazienti lo moltiplica per mille.

Finita la preparazione, ogni risposta è molto più rapida: per la stima il
lavoro cresce come il numero dei pazienti, per la banda come il suo quadrato.
È la preparazione, quindi, a rendere impossibile addestrare un processo
gaussiano sulle foto di tutto internet.

Una scorciatoia esiste, ed è proprio il riassunto che il metodo evitava di
fare: invece di conservare tutte le cartelle se ne sceglie un centinaio, casi
rappresentativi a cui ricondurre tutti gli altri, e il calcolo torna gestibile.
A risentirne, però, è la caratteristica per cui si era scelto questo modello:
le stime restano buone, mentre le bande d'incertezza rischiano di diventare
meno affidabili. Resta infine l'ipotesi di partenza, la regola di somiglianza
adottata: è un'ipotesi sul mondo, e va verificata sul problema reale.

`````

`````{tab} Superiore

Il collo di bottiglia è la fattorizzazione di Cholesky di
$\mathbf{K} + \sigma_n^2 \mathbf{I}$, che richiede $O(m^3)$ in tempo e
$O(m^2)$ in memoria: è il caso peggiore dell’$O(m^2)$–$O(m^3)$ visto per la SVM
con kernel. Una volta calcolata la fattorizzazione, ogni previsione costa
$O(m)$ per la media e $O(m^2)$ per la varianza. Con la fattorizzazione esatta
il limite pratico è di qualche decina di migliaia di punti, e lo si può
spostare in due modi.

Le approssimazioni *sparse* riassumono il dataset con $u \ll m$ **punti
induttori** (*inducing points*) e riducono il costo a $O(m\,u^2)$
{cite}`titsias2009variational`; con pochi punti induttori, però, rischiano di
compromettere proprio il punto di forza del modello, la qualità delle
incertezze. I metodi iterativi, invece, mantengono il modello esatto e
sostituiscono la fattorizzazione di Cholesky con il gradiente coniugato, che
richiede soltanto prodotti per $\mathbf{K}$: con questi metodi, su più GPU, si
sono addestrati processi gaussiani esatti su oltre un milione di punti
{cite}`wang2019exact`.

Oltre al costo, c'è la sensibilità alla scelta del kernel, che incorpora
ipotesi forti da verificare sul problema reale: con l'RBF, ad esempio, la
regolarità infinita, che la famiglia di Matérn rende meno stringente.

`````

[Il processo gaussiano è quindi adatto alla situazione opposta a quella dei
big data, cioè ai problemi con pochi dati costosi]{.pt-matita}: esperimenti di
laboratorio in cui ogni misura richiede una giornata di lavoro, simulazioni
ingegneristiche da ore di calcolo ciascuna, prove sul campo che non si possono
ripetere.

Lo stesso vale per l’ottimizzazione bayesiana degli iperparametri
{cite}`snoek2012practical`, in cui ogni "dato" è un addestramento intero, e il
processo gaussiano, con la sua stima e la sua incertezza, serve a decidere
quale configurazione provare dopo. La sezione {doc}`Trovare gli iperparametri
<iperparametri>` descrive quel meccanismo dal punto di vista di chi lo usa. Il
processo gaussiano è il surrogato classico, quello di Snoek e coautori, anche
se Optuna per impostazione predefinita ne usa un altro, il TPE, che costa meno
quando le prove sono migliaia.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un processo gaussiano non sceglie una curva sola: considera tutte quelle
  che i dati non hanno ancora escluso, e per ogni punto risponde con due
  numeri, la stima e quanto ci si può fidare. È la previsione «domani tra 21
  e 27», non «domani 24».
- A tenere insieme il fascio è una regola di buon senso: punti vicini hanno
  valori simili. Fin dove arriva l'effetto di una misura dipende soprattutto
  da una manopola, il raggio d'influenza: con un raggio corto le curve
  procedono a zigzag, con un raggio lungo sono morbide. L'altra manopola,
  l'ampiezza, stabilisce di quanto oscillano i valori.
- La banda d'incertezza si stringe accanto ai dati e si riapre dove i dati
  mancano, compresi i buchi *in mezzo* alle misure. Ciò che distingue una
  previsione affidabile da una azzardata è la presenza di un dato vicino, più
  che la posizione dentro o fuori dall'intervallo esplorato.
- Una banda larghissima è un'ammissione: il modello dichiara di non sapere,
  cosa che pochi altri metodi fanno.
- Lo svantaggio è che gestisce male i dati numerosi: conserva tutte le misure
  e le confronta fra loro, e raddoppiare i dati moltiplica per otto il lavoro
  di preparazione (per ogni previsione, poi, serve ancora l'archivio intero).
  È adatto quando i dati sono pochi e costosi (un esperimento, una
  simulazione, un addestramento intero da provare), e diventa molto oneroso
  quando sono milioni.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un processo gaussiano non impara una curva sola: mantiene una distribuzione
  su tutte le curve compatibili con i dati, e per ogni punto restituisce una
  media e un'incertezza («tra 21 e 27», non solo «24»).
- Il kernel codifica la somiglianza ("punti vicini hanno valori simili"), e
  la lunghezza-scala $\ell$ stabilisce fin dove arriva l'influenza di
  un'osservazione. Gli iperparametri del kernel si stimano massimizzando la
  verosimiglianza marginale, che contiene già il rasoio di Occam; questa,
  però, non è concava (da qui le ripartenze multiple), e con molti
  iperparametri può portare all'overfitting.
- La banda d'incertezza si stringe sui punti osservati e si riapre dove i
  dati mancano, buchi interni compresi: il modello dichiara quanto non sa. La
  banda sulla funzione è
  $\boldsymbol{\mu}_* \pm 2\sqrt{\operatorname{diag}(\boldsymbol{\Sigma}_*)}$;
  per una nuova osservazione, alla varianza va aggiunto $\sigma_n^2$.
- L'addestramento esatto costa $O(m^3)$ (raddoppiando i dati, il tempo
  diventa otto volte tanto), ogni previsione $O(m)$ per la media e $O(m^2)$
  per la varianza; oltre qualche decina di migliaia di punti servono
  approssimazioni sparse o metodi iterativi su GPU. Il modello è adatto a
  pochi dati costosi (esperimenti, simulazioni, ottimizzazione bayesiana degli
  iperparametri).
```

`````

Finora abbiamo scelto noi la forma del modello, una per ogni problema: una
retta, un albero, un margine massimo, una distribuzione sulle funzioni, dei
gruppi trovati senza etichette. Quando esisteva una risposta giusta, abbiamo
preso l'errore misurato sugli esempi come stima dell'errore su quelli nuovi; e
anche la banda di un processo gaussiano è attendibile soltanto se il kernel è
adatto ai dati. La {doc}`teoria dell'apprendimento
</TeoriaApprendimento/overview>` stabilisce a quali condizioni ci si può fidare
della stima dell'errore, con quanti esempi e per quali famiglie di modelli.
