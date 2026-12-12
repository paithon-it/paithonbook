---
titolo_ricerca: "Il kernel trick: separare l'inseparabile"
descrizione: "Come funziona il kernel trick nelle SVM: separare classi che
  nessuna retta divide, e poi la regressione, il rilevamento di anomalie e
  scikit-learn."
---
# Il kernel trick: separare l'inseparabile

La SVM del massimo margine traccia soltanto frontiere *diritte*. Se però le
classi formano un bersaglio, con una classe al centro e l'altra disposta
tutt'intorno ad anello, nessuna retta riesce a separarle. In questo caso si può
trasformare ogni esempio con una funzione $\phi$ che lo porta in uno spazio di
dimensione maggiore, dove la frontiera torna dritta. Il **kernel trick**, l'idea
che ha reso celebri le SVM, permette di farlo senza mai calcolare $\phi$.

`````{tab} Elementare

Solleva in aria i punti del bersaglio, dando a ciascuno un'altezza pari alla sua
distanza dal centro moltiplicata per sé stessa. Ad esempio, un punto che dista
un passo dal centro sale di un gradino, e uno che ne dista tre sale di nove
gradini. I punti del cerchio interno, vicini al centro, restano così in basso,
mentre quelli dell'anello, più lontani, finiscono molto più in alto. Le due
classi si trovano ora a quote diverse, e una lastra di vetro orizzontale,
infilata a mezz'aria, le separa nettamente. I punti non sono cambiati: li stiamo
guardando in uno spazio con una dimensione in più, e in quello spazio il confine
torna dritto.

Nei problemi pratici, però, sollevare i punti richiede troppi calcoli. Le
dimensioni da aggiungere, cioè le coordinate nuove di ogni punto, non sono una
sola come nel bersaglio, ma migliaia, a volte infinite, e nessun computer può
gestirle.

Un fatto permette di evitare tutti quei calcoli: [la strada più larga si calcola
usando soltanto le ombre a due a due, un numero per ogni coppia di
punti]{.pt-matita}, e le coordinate non entrano in nessun'altra parte del
calcolo. Se allora sappiamo ottenere direttamente quei numeri *come sarebbero
dopo il sollevamento*, non c'è più bisogno di sollevare i punti.

La regola che produce questi numeri si chiama **kernel**. Basta scegliere il
kernel: lo spazio in cui i punti sarebbero sollevati resta un'idea, e nessuno
lo costruisce mai.

Non tutte le regole inventate a tavolino, però, sono kernel, e il motivo si
capisce guardando quei numeri a due a due. Il primo requisito è ovvio: se il
numero di una coppia dice quanto i due punti si vedono, quanto A vede B e
quanto B vede A devono essere lo stesso numero. Il secondo è meno ovvio, e
riguarda i punti presi tre alla volta. Supponi di scrivere che A e B si
vedono quasi quanto ciascuno vede sé stesso, che lo stesso vale per B e C, ma
che A e C non si vedono per niente: hai chiesto qualcosa che nessuna
disposizione di punti, in nessuno spazio, può realizzare. È come pretendere che
il bar sia a due passi da casa, la casa a due passi dalla scuola e la scuola a
dieci chilometri dal bar.

Eppure il computer non segnala nessun errore: esegue il calcolo lo stesso e
restituisce un confine, che però non è la strada più larga in nessuno spazio.
Per questo i kernel non si inventano a piacere, e chi ne prova uno nuovo
verifica prima che quei numeri possano venire da una disposizione reale di
punti.

`````

`````{tab} Superiore

Consideriamo una funzione $\phi$ che mappa ogni esempio in uno spazio di
dimensione maggiore, e cerchiamo l'iperpiano separatore *in quello spazio*. Per
il bersaglio, ad esempio, basta aggiungere alle due coordinate la feature $r^2 =
x_1^2 + x_2^2$:

$$
\phi\,(x_1, x_2) = \big(x_1,\ x_2,\ x_1^2 + x_2^2\big).
$$

Nello spazio a tre dimensioni la classe interna (piccolo $r^2$) e quella esterna
(grande $r^2$) sono separate da un piano orizzontale posto a un'altezza di
soglia. Questo procedimento sembra però oneroso: se $\phi$ porta i dati in uno
spazio con migliaia di dimensioni, calcolare e memorizzare tutti i vettori
$\phi(\mathbf{x}_i)$ diventa proibitivo.

Il kernel trick si basa su un'osservazione decisiva: nel duale e nella regola di
decisione gli esempi compaiono *solo* attraverso prodotti scalari
$\phi(\mathbf{x})^\top\phi(\mathbf{z})$. È per questa ragione che l'approccio
della {doc}`strada più larga <svm>` ricava il problema duale passo per passo.
Ora, se esiste una funzione $k$ che calcola quel prodotto scalare direttamente
dalle coordinate originali,

$$
k(\mathbf{x}, \mathbf{z}) = \phi(\mathbf{x})^\top\phi(\mathbf{z}),
$$

allora [non serve mai costruire $\phi$]{.pt-matita}: si lavora nello spazio ad
alta dimensione *senza mai visitarlo*. La funzione $k$ si chiama **kernel**
{cite}`scholkopf2002learning`, e i kernel più usati sono

$$
\begin{aligned}
&\text{lineare:} && k(\mathbf{x},\mathbf{z}) = \mathbf{x}^\top \mathbf{z}, \\
&\text{polinomiale:} && k(\mathbf{x},\mathbf{z})
   = (\mathbf{x}^\top \mathbf{z} + c)^{d}, \\
&\text{RBF / gaussiano:} && k(\mathbf{x},\mathbf{z})
   = \exp\!\big(-\gamma\,\lVert \mathbf{x} - \mathbf{z}\rVert^2\big),
\end{aligned}
$$

dove $d$ è il grado del polinomio, $c \ge 0$ un termine costante e $\gamma > 0$
l'iperparametro di ampiezza del kernel gaussiano. La larghezza della campana si
misura con la deviazione standard equivalente $\sigma$, che vale $\sigma =
1/\sqrt{2\gamma}$, da cui $\gamma = 1/(2\sigma^2)$: al crescere di $\gamma$,
dunque, la campana si stringe. In altri termini, $\gamma$ va come l'inverso del
*quadrato* della larghezza, e per dimezzare la larghezza della campana va
quadruplicato, non raddoppiato.

Il kernel RBF corrisponde a una mappa $\phi$ verso uno spazio di dimensione
*infinita*, che sarebbe impossibile costruire; eppure $k$ si calcola con poche
operazioni.

L'ipotesi «se esiste una funzione $k$ che calcola quel prodotto scalare»
presenta i fatti in ordine inverso rispetto alla pratica: non si parte da $\phi$
per cercare $k$, ma si sceglie $k$ e ci si chiede se esista una $\phi$
corrispondente. Una tale funzione esiste se e solo se $k$ è simmetrica e
**semidefinita positiva**, cioè se ogni **matrice di Gram** $\mathbf{K}$, quella
di elementi $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$, ha autovalori non
negativi.

Per questo motivo i kernel non si inventano a piacere: se $k$ non rispetta la
condizione, il duale non è più concavo, e il solutore risolve un problema
diverso da quello voluto. L'errore più comune di chi progetta un kernel è
credere che ogni «misura di somiglianza» sia un kernel valido.

Il teorema di Moore e Aronszajn garantisce che la condizione basti: ogni $k$ con
queste proprietà definisce uno spazio di Hilbert di funzioni, detto **spazio a
nucleo riproducente** (*reproducing kernel Hilbert space*) $\mathcal{H}_k$, in
cui $\langle k(\cdot,\mathbf{x}),\, k(\cdot,\mathbf{z})\rangle_{\mathcal{H}_k} =
k(\mathbf{x},\mathbf{z})$, e si può prendere $\phi(\mathbf{x}) =
k(\cdot,\mathbf{x})$. Questa condizione si attribuisce spesso al teorema di
Mercer, che riguarda invece il caso particolare di un $k$ continuo su un dominio
compatto: in quel caso $\phi$ si scrive per mezzo degli autovalori e delle
autofunzioni dell'operatore integrale {cite}`scholkopf2002learning`.

Dallo stesso spazio discende il **teorema del rappresentante** (*representer
theorem*), formulato da Kimeldorf e Wahba (1971) per la perdita quadratica ed
esteso poi a perdite qualsiasi; la forma generale si deve a Schölkopf, Herbrich
e Smola {cite}`scholkopf2001generalized`. Il teorema afferma che il problema
$\min_{f \in \mathcal{H}_k} \sum_{i=1}^{m} \ell\bigl(y_i,
f(\mathbf{x}_i)\bigr) + \lambda\lVert f\rVert^2_{\mathcal{H}_k}$ ha un minimo
della forma $f = \sum_i \alpha_i\, k(\cdot, \mathbf{x}_i)$, che generalizza
l'espressione $\mathbf{w} = \sum_i \alpha_i y_i
\mathbf{x}_i$ della strada più larga.

I kernel validi si costruiscono da altri kernel validi. In particolare, se
$k_1$ e $k_2$ sono semidefiniti positivi, lo sono anche $c\,k_1$ con $c > 0$,
$k_1 + k_2$, $k_1 k_2$,
$g(\mathbf{x})\,k_1(\mathbf{x},\mathbf{z})\,g(\mathbf{z})$ per qualunque
funzione reale $g$, ed $\exp(k_1)$ {cite}`scholkopf2002learning`. Il gaussiano
ne è un esempio: $e^{-\gamma\lVert\mathbf{x}-\mathbf{z}\rVert^2} =
e^{-\gamma\lVert\mathbf{x}\rVert^2}\, e^{2\gamma\,\mathbf{x}^\top\mathbf{z}}\,
e^{-\gamma\lVert\mathbf{z}\rVert^2}$, l'esponenziale di un kernel lineare fra
due fattori $g$. Il kernel polinomiale mostra quanto faccia risparmiare il
trucco: con $n$ caratteristiche (qui $n$, perché $d$ è già il grado),
$(\mathbf{x}^\top\mathbf{z} + c)^d$ con $c > 0$ corrisponde a uno spazio con
una coordinata per ogni monomio di grado al più $d$, in tutto $\binom{n+d}{d}$
coordinate (ad esempio $308\,505$ per i $784$ pixel di un'immagine
$28 \times 28$ con $d = 2$). Il kernel, invece, si calcola con $O(n)$
operazioni.

`````

```{figure} ../figures/bersaglio-si-solleva.svg
:name: fig-svm-kernel
:alt: "Una nuvola di punti vista prima dall'alto: un disco di punti teal al centro e un anello di punti terracotta intorno, che nessuna retta può separare. La vista si inclina e il pavimento diventa un'ellisse. Poi ogni punto sale a un'altezza pari al quadrato della sua distanza dal centro: i punti del disco restano in basso, quelli dell'anello salgono, e compare la superficie a forma di ciotola su cui stanno tutti. Un piano orizzontale semitrasparente si infila a quota 1,20, sopra il disco e sotto l'anello, e li separa. Infine il cerchio in cui il piano taglia la ciotola scende sul pavimento: nello spazio di partenza la frontiera è quel cerchio, fra il disco e l'anello."
:width: 90%

Il kernel trick. Nello spazio di partenza $(x_1, x_2)$ un disco di punti è
circondato da un anello, e nessuna retta li separa. La mappa $\phi$ solleva
ogni punto a un'altezza pari al quadrato della sua distanza dal centro,
$r^2 = x_1^2 + x_2^2$: il disco resta in basso, l'anello sale, e un piano
orizzontale divide le due classi. Il cerchio in cui il piano taglia la
superficie, riportato nello spazio di partenza, è la frontiera che nessuna
retta poteva tracciare.
```

Come mostra la {numref}`fig-svm-kernel`, dopo il sollevamento separare il disco
dall'anello, cosa che nessuna retta poteva fare, diventa un problema lineare
banale.

Il nome *kernel* indica parecchie cose diverse, e soltanto una è imparentata con
questa: la campana della {doc}`regressione a nucleo <curve-al-posto-di-rette>`.
Anche lì il kernel è una regola che dice quanto due punti si somigliano, e il
kernel gaussiano della SVM è la stessa campana; cambia soltanto il ruolo, perché
nella regressione a nucleo la campana pesa i punti di una media, mentre qui fa
da prodotto scalare. Il kernel delle SVM non ha invece niente a che fare con il
nucleo di una matrice, con il kernel che conserva lo stato di un notebook, né
con i {doc}`kernel di calcolo </GPU/kernel-e-cuda>` che una libreria sceglie per
il processore o per la scheda grafica.

Fra i kernel il più usato è quello gaussiano, detto **RBF** dalle iniziali di
*radial basis function* («funzione a base radiale»). Si dice radiale perché
dipende soltanto dalla distanza fra i due punti, in qualunque direzione si
trovino l'uno rispetto all'altro. Ha un solo iperparametro, che nelle formule si
indica con $\gamma$ («gamma») e che fissa il **raggio d'influenza** di ogni
punto.

`````{tab} Elementare

Ogni punto è un lampione acceso di notte: illumina bene chi gli sta accanto,
sempre meno chi si allontana, e quasi per niente chi è lontano. Il numero che il
kernel restituisce per due punti misura quanta luce dell'uno arriva all'altro: è
sempre compreso fra $0$ e $1$, e vale $1$ solo nel punto in cui si trova il
lampione.

Chiamiamo *portata* del lampione la distanza alla quale la luce è scesa a
$0{,}37$, poco più di un terzo, e poniamo che sia di un metro e mezzo. Chi sta a
un metro e mezzo dal lampione è quindi ancora illuminato. Quanta luce riceve chi
sta al doppio della distanza, a tre metri? Non la metà di quella luce, e nemmeno
un terzo.

A decidere, infatti, è il quadrato della distanza: se la distanza raddoppia, il
suo quadrato diventa quattro volte più grande. La luce si attenua come se avesse
attraversato quattro portate una dopo l'altra, ciascuna delle quali la
moltiplica per $0{,}37$. A tre metri arriva $0{,}37$ elevato alla quarta,
circa $0{,}018$: meno di due centesimi, e lì è quasi buio. Per questo il raggio
d'influenza di un punto finisce così bruscamente.

L'iperparametro $\gamma$ regola fin dove arriva la luce, e lo fa al contrario:
più è alto, più la portata è corta. Il legame passa per il quadrato della
portata, per cui moltiplicare gamma per quattro dimezza la portata, mentre
raddoppiarlo la accorcia di meno di un terzo.

Con $\gamma$ grande la portata è corta e la frontiera è frastagliata, perché
ogni punto decide soltanto nel proprio cortile, e il modello rischia di imparare
il rumore. Con $\gamma$ piccolo la portata è lunga e la frontiera è morbida. Se
la portata si allunga ancora, i lampioni si sovrappongono tutti: la piazza è
illuminata in modo uniforme, e la luce che arriva in un punto non dice più in
quale parte della piazza ci si trova.

`````

`````{tab} Superiore

Consideriamo un esempio numerico, con $\gamma = 0{,}5$:

- per due punti *vicini*, $\mathbf{x}=(2,2)$ e $\mathbf{z}=(3,3)$, il quadrato
  della distanza è $\lVert \mathbf{x}-\mathbf{z}\rVert^2 = 1^2 + 1^2 = 2$,
  quindi $k(\mathbf{x},\mathbf{z}) = e^{-0{,}5\cdot 2} = e^{-1} \approx 0{,}37$:
  i due punti si «vedono» bene;
- per due punti *lontani*, $\mathbf{x}=(2,2)$ e $\mathbf{z}=(0,0)$, il quadrato
  della distanza è $\lVert \mathbf{x}-\mathbf{z}\rVert^2 = 2^2 + 2^2 = 8$,
  quindi $k(\mathbf{x},\mathbf{z}) = e^{-0{,}5\cdot 8} = e^{-4} \approx
  0{,}018$: i due punti quasi si ignorano.

La funzione di decisione è una somma di campane centrate sui vettori di
supporto, $f(\mathbf{u}) = \sum_i \alpha_i y_i\, e^{-\gamma\lVert\mathbf{x}_i -
\mathbf{u}\rVert^2} + b$, e il suo comportamento nei due casi estremi si ricava
dalla matrice di Gram. Per $\gamma \to \infty$ si ha $\mathbf{K} \to
\mathbf{I}$, cioè ogni punto somiglia soltanto a sé stesso. Ne segue che tutti i
punti diventano vettori di supporto e che, se $C$ non è troppo piccolo,
l'errore di addestramento è nullo, mentre lontano dai dati $f$ vale $b$. Il
modello si riduce a una memoria pura dei dati, con varianza massima.

Per $\gamma \to 0$, invece, $\mathbf{K} \to \mathbf{1}\mathbf{1}^\top$, e i
punti diventano indistinguibili. Se però nel frattempo $C$ cresce come $\tilde
C/(2\gamma)$, la SVM gaussiana tende alla SVM lineare con parametro $\tilde C$
{cite}`keerthi2003asymptotic`. Di conseguenza, una ricerca su $(C,\gamma)$
abbastanza ampia comprende già, come caso limite, il kernel lineare.

Il kernel gaussiano è il più usato perché è *universale*
{cite}`steinwart2001influence`: le funzioni del suo spazio approssimano
qualunque funzione continua su un compatto. Inoltre la SVM che lo usa è
consistente se, al crescere di $m$, anche $C$ cresce con la velocità opportuna:
non deve restare costante, né crescere troppo rapidamente.

`````

Insieme a $C$, $\gamma$ è il secondo iperparametro che si sceglie per
validazione.

## Non solo classificare: la regressione con le SVM

Lo stesso principio si adatta alla regressione, e il metodo che ne risulta si
chiama **SVR** (*Support Vector Regression*). Nella classificazione la SVM cerca
il corridoio più largo *tra* le classi. Nella regressione, invece, si fissa
attorno alla funzione un tubo di larghezza $\epsilon$ per parte, e la SVR cerca
la funzione più piatta che lascia i punti dentro il tubo, penalizzando quelli
che ne escono.

`````{tab} Elementare

La previsione diceva ventuno gradi e mezzo, e il termometro segna ventuno e
quattro: nessuno considera un errore quel decimo di differenza. La SVR ragiona
allo stesso modo. Invece di penalizzare ogni piccolo scarto fra la previsione e
il valore vero, come fa la regressione lineare classica, disegna attorno alla
linea un «tubo» di tolleranza, come un tratto di pennarello grosso al posto di
una riga di matita: finché un punto sta dentro il tratto, il suo errore conta
zero. [Contano come errore solo i punti che sporgono, e solo per la parte che
sporge]{.pt-matita}.

Ad esempio, con un pennarello largo due decimi per parte, una previsione di
$21{,}5$ ha errore zero se il valore vero sta fra $21{,}3$ e $21{,}7$. Se il
valore vero è $21{,}9$, l'errore vale $0{,}2$: non i quattro decimi di scarto,
ma soltanto i due che escono dal tratto.

Per la SVR gli iperparametri da scegliere sono due, e hanno scopi diversi. Il
primo è la larghezza del tratto, cioè lo scarto che si accetta di considerare
zero. Il secondo dice quanta importanza si dà ai punti rimasti fuori: se si è
severi, la linea si piega pur di raggiungere anche quelli; se si è indulgenti,
resta semplice e li lascia sporgere. Il tratto, inoltre, non è obbligato a
restare dritto: con lo stesso sollevamento usato per il bersaglio può curvare
quanto serve, e resta comunque un tubo, della stessa larghezza.

Un pennarello troppo grosso, però, fa fallire il modello: se il tratto copre già
tutti i punti, qualunque linea passi di lì ha errore zero, e la più semplice di
tutte è quella piatta, che risponde con lo stesso numero a qualunque domanda.

`````

`````{tab} Superiore

Si fissa una tolleranza $\epsilon > 0$ e si adotta la **loss
$\epsilon$-insensitive**:

$$
\ell_\epsilon\big(y,\, f(\mathbf{x})\big)
= \max\!\big(0,\ |y - f(\mathbf{x})| - \epsilon\big).
$$

In altri termini, [gli errori entro $\pm\epsilon$ non vengono penalizzati,
mentre oltre questa soglia la penalità cresce linearmente]{.pt-matita}.
Introducendo per ogni esempio due variabili di slack, una per lo scarto sopra il
tubo e una per lo scarto sotto, il problema diventa

$$
\begin{gathered}
\min_{\mathbf{w},\,b,\,\xi,\,\xi^*}\ \tfrac12\lVert\mathbf{w}\rVert^2 + C\sum_{i=1}^{m}(\xi_i+\xi_i^*)
\\[2pt]
\text{con}\quad
y_i - f(\mathbf{x}_i) \le \epsilon + \xi_i,\ \ f(\mathbf{x}_i) - y_i \le \epsilon + \xi_i^*,\ \ \xi_i,\,\xi_i^* \ge 0,
\end{gathered}
$$

e i vettori di supporto sono i punti che stanno sul bordo del tubo o al di fuori
di esso.

Dalla stessa formulazione si ricava anche il caso degenere. Se $\epsilon \ge
\tfrac12(\max_i y_i - \min_i y_i)$, con la costante $f = \tfrac12(\max_i y_i +
\min_i y_i)$ e $\mathbf{w} = \mathbf{0}$ tutti i punti cadono dentro il tubo:
l'obiettivo è quindi nullo, e la costante è una soluzione. Per $\epsilon$
maggiore della semiampiezza dell'intervallo dei valori osservati le soluzioni
sono infinite, perché è ottima qualunque costante $b$ con
$\max_i y_i - \epsilon \le b \le \min_i y_i + \epsilon$. In entrambi i casi il
modello restituisce lo stesso valore per ogni input.

Il parametro $\epsilon$ fissa la larghezza del tubo, che è $2\epsilon$, mentre
$C$ regola come sempre il compromesso fra la piattezza del modello e le
violazioni. Anche qui si applica il kernel trick: la SVR può così stimare
funzioni non lineari, nello stesso modo in cui la SVM traccia frontiere non
lineari.

`````

## Una classe sola: novelty e anomaly detection

L'ultima variante risponde a una domanda diversa: che cosa si può fare se si
hanno esempi di *una sola* classe? In questo caso si vuole imparare com'è fatto
il «normale» (transazioni regolari, macchinari sani, traffico di rete
legittimo), per poi accorgersi di ciò che se ne discosta. Si parla di **novelty
detection** quando i dati di addestramento sono tutti normali e si vuole
riconoscere ciò che è nuovo, e di **anomaly detection** (o *outlier detection*)
quando le anomalie sono già mescolate ai dati di addestramento e vanno
individuate fra questi.

Il problema si lega a quello dei dati fuori distribuzione, di cui si occupa la
{doc}`sezione sui dati che cambiano <dati-che-cambiano>`: in entrambi i casi si
vogliono individuare gli input troppo lontani da ciò che il modello ha visto,
invece di fare previsioni con una sicurezza che non ha fondamento.

`````{tab} Elementare

Hai migliaia di transazioni oneste con la carta di credito, e nemmeno una frode.
Con questi dati un classificatore «onesto contro frode» non si può addestrare,
perché la seconda classe manca. La **one-class SVM** cambia allora la domanda, e
chiede soltanto se una transazione nuova somiglia a quelle oneste.

Sulla mappa disegnata dal kernel le transazioni che si somigliano finiscono
vicine, e quelle oneste formano un paese. Tutt'intorno c'è la campagna vuota,
dove una transazione non somiglierebbe a nessuna di quelle viste. Il metodo
costruisce una staccionata fra il paese e la campagna, e la spinge il più
lontano possibile dalla campagna, finché non si appoggia alle case di confine.
Il recinto che ne risulta è quindi stretto attorno al paese.

Un iperparametro, indicato con $\nu$, è una frazione: stabilisce quante case, al
massimo, si accetta di lasciare fuori dal recinto. È un permesso che conviene
concedere, perché una sola casa isolata in mezzo ai campi
costringerebbe la staccionata ad allargarsi per chilometri. La stessa frazione
indica anche quante case, come minimo, finiranno appoggiate alla staccionata o
fuori di essa. Sono le case che la sostengono: se si togliessero dalla mappa
tutte le altre, la staccionata non si sposterebbe di un metro.

Costruito il recinto, ogni transazione nuova che cade *fuori* è sospetta,
non perché somigli a una frode nota, ma perché non somiglia a nulla di normale.
Per questo il metodo è utile quando i casi da riconoscere sono rari, o non si
sono ancora presentati.

C'è però un caso in cui il metodo sbaglia: se il paese cresce e si costruiscono
case nuove più in là, tutte legittime, la vecchia staccionata le segnala una per
una. [La staccionata non sa che cosa sia una frode: segna soltanto dove si
trovava il paese il giorno in cui è stata costruita]{.pt-matita}.

`````

`````{tab} Superiore

La **one-class SVM** di Schölkopf e colleghi {cite}`scholkopf2001estimating`
estende l'idea del margine al caso non supervisionato. I dati si mappano nello
spazio delle feature con un kernel, di solito RBF, e in quello spazio si cerca
l'iperpiano che separa i punti dall’origine con il massimo margine. Il problema
è

$$
\min_{\mathbf{w},\,\boldsymbol{\xi},\,\rho}\ \tfrac12\lVert\mathbf{w}\rVert^2
+ \frac{1}{\nu m}\sum_{i=1}^{m}\xi_i - \rho
\quad\text{con}\quad
\mathbf{w}^\top\phi(\mathbf{x}_i) \ge \rho - \xi_i,\ \ \xi_i \ge 0,
$$

e la regola di decisione è
$\operatorname{sign}\bigl(\mathbf{w}^\top\phi(\mathbf{x}) - \rho\bigr)$, con
l'iperpiano a distanza $\rho/\lVert\mathbf{w}\rVert$ dall'origine. Riportato
nello spazio originale, il risultato equivale a racchiudere i dati normali in
una regione compatta: ciò che cade fuori dalla regione è una novità o
un'anomalia.

Il parametro $\nu \in (0,1]$, che pesa le violazioni con il coefficiente $1/(\nu
m)$, ha un doppio significato preciso: è un limite *superiore* alla frazione di
*margin error* (gli esempi di addestramento che stanno strettamente oltre il
bordo) e un limite *inferiore* alla frazione di vettori di supporto. Il metodo
`predict` può comunque segnalare come anomali alcuni esempi in più, perché anche
i vettori di supporto che stanno sul bordo, dove la funzione di decisione vale
zero a meno della tolleranza del solutore, possono essere classificati come
anomali. A differenza della classificazione binaria, in addestramento manca la
classe «anomalo», e quindi si impara soltanto la forma del normale.

Un metodo molto vicino è la **Support Vector Data Description** (SVDD) di Tax e
Duin, che invece di separare i dati dall'origine cerca l’*ipersfera* di raggio
minimo che li racchiude. Con un kernel a diagonale costante, come il gaussiano
($k(\mathbf{x},\mathbf{x}) = 1$), le immagini dei punti stanno tutte su una
sfera, e i due metodi producono lo stesso confine. Fra le alternative che non
usano un kernel ci sono l’**Isolation Forest**, che isola le anomalie con
partizioni casuali ed eredita la scalabilità degli alberi della {doc}`sezione
sugli ensemble <alberi-ensemble>`, e il *Local Outlier Factor*, basato sulla
densità locale.

Senza esempi anomali non c'è un errore su cui fare la validazione, per cui
$\gamma$ e $\nu$ si fissano con criteri euristici: $\nu$, in particolare, si
ricava dalla quota di anomalie che ci si aspetta. [Il modello descrive i dati
del giorno in cui è stato addestrato]{.pt-matita}: se la loro distribuzione si
sposta, il nuovo normale viene classificato come anomalo.

`````

## In pratica, con scikit-learn

In scikit-learn i metodi della famiglia SVM si trovano nel modulo `sklearn.svm`:
`SVC` per la classificazione con kernel, `LinearSVC` per la versione lineare
veloce, `SVR` per la regressione e `OneClassSVM` per la novelty detection. Per
tutti valgono due avvertenze.

La prima riguarda la scala: le feature vanno standardizzate, cioè a ogni colonna
si sottrae la media e il risultato si divide per la deviazione standard. In
questo modo, ad esempio, i metri quadri, che si contano a decine, e il numero di
stanze, che si conta in unità, pesano allo stesso modo. Il kernel gaussiano
dipende infatti dalle distanze, e senza questa operazione la colonna con i
valori più grandi domina il calcolo, come accade in ogni metodo basato sulle
distanze, a cominciare dal k-NN. In una `Pipeline` si mette quindi uno
`StandardScaler` davanti al modello. Fa eccezione il testo in forma sparsa, per
il quale si normalizza ogni riga, perché centrare le colonne distruggerebbe la
sparsità.

La seconda avvertenza riguarda i dataset grandi. L'addestramento di una SVM con
kernel costa fra $O(m^2)$ e $O(m^3)$ nel numero $m$ di esempi, e la matrice di
Gram ha $m^2$ elementi: raddoppiando gli esempi, il lavoro si moltiplica per
quattro o per otto. `SVC` affida il calcolo a libsvm, un solutore di tipo SMO
che a ogni passo aggiorna insieme due moltiplicatori $\alpha_i$, perché il
vincolo $\sum_i \alpha_i y_i = 0$ non permette di modificarne uno solo.

In definitiva, [la SVM con kernel è adatta a dataset che vanno da poche
centinaia a qualche decina di migliaia di punti, ma diventa proibitiva quando i
punti sono milioni]{.pt-matita}. Per i dataset molto grandi si ricorre a modelli
lineari, come `LinearSVC` e `SGDClassifier`, il cui costo cresce circa come
$O(m)$, oppure agli alberi in boosting della {doc}`sezione sugli ensemble
<alberi-ensemble>` {cite}`geron2022hands`.

Le varianti si provano tutte sugli stessi duecento punti, disposti in due
mezzelune intrecciate (`make_moons`): è il caso di scuola delle frontiere curve.
Per $\gamma$ si usa il valore predefinito di scikit-learn, `gamma="scale"`, che
vale $1/(n\, \mathrm{Var}(\mathbf{X}))$ con $n$ colonne, e quindi $1/n$ dopo lo
`StandardScaler`.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC, SVR, OneClassSVM

X, y = make_moons(n_samples=200, noise=0.20, random_state=0)

# Classificazione con kernel RBF: standardizzare SEMPRE (la SVM e' sensibile alla scala)
clf = make_pipeline(StandardScaler(),
                    SVC(kernel="rbf", C=1.0, gamma="scale"))
clf.fit(X, y)

# Variante lineare, veloce su molti esempi: niente kernel trick, costo ~O(m)
lin = make_pipeline(StandardScaler(), LinearSVC(C=1.0))
lin.fit(X, y)

# Regressione: qui serve un target CONTINUO, non le classi 0/1 di sopra.
# Fabbrichiamone uno: una sinusoide della prima coordinata, con un po’ di rumore.
rng = np.random.default_rng(0)
y_reg = np.sin(3 * X[:, 0]) + rng.normal(0, 0.1, size=len(X))

# il tubo epsilon-insensitive ignora gli scarti piccoli
reg = make_pipeline(StandardScaler(),
                    SVR(kernel="rbf", C=10.0, epsilon=0.1))
reg.fit(X, y_reg)

# One-class SVM: impara la regione dei dati "normali". nu dice che al
# piu' quella frazione dei dati visti sta oltre il bordo e che almeno quella
# frazione lo regge; il solutore si ferma a una tolleranza (tol=1e-3), quindi
# qualche punto quasi sul bordo esce -1, e predict ne segnala qualcuno in piu'
normali = X[y == 0]                      # fingiamo di avere solo la classe "normale"
det = make_pipeline(StandardScaler(),
                    OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"))
det.fit(normali)
esito = det.predict(X)                   # +1 = normale, -1 = anomalia
mai_visti = esito[y == 1]                # i 100 punti dell'altra luna
print("dei 100 mai visti, segnalati:", int(np.sum(mai_visti == -1)))
print("dei 100 visti, segnalati:", int(np.sum(det.predict(normali) == -1)))
```

```text
dei 100 mai visti, segnalati: 95
dei 100 visti, segnalati: 9
```

Il rilevatore ha imparato la forma di una sola luna e non ha mai visto l'altra,
eppure riconosce come estranei novantacinque dei suoi cento punti. Dei cento
punti visti in addestramento ne segnala nove, più del cinque per cento fissato
da `nu`, perché anche alcuni punti rimasti quasi sul bordo escono come anomali.

Tutti questi modelli usano la stessa interfaccia `fit`/`predict` degli altri
stimatori di scikit-learn. Per la SVM con kernel gli iperparametri da scegliere
per validazione sono la coppia $(C, \gamma)$, e la prassi è una ricerca su
griglia con la cross-validation della {doc}`sezione sull'overfitting
<overfitting-validazione>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il kernel trick rende curva la frontiera: gli stessi punti, guardati in uno
  spazio con una dimensione in più, diventano separabili da un taglio dritto. È
  il bersaglio sollevato in aria, con ogni punto tanto più in alto quanto più è
  lontano dal centro, e una lastra di vetro orizzontale che separa il centro
  dall'anello: i punti restano gli stessi, e cambia soltanto il posto da cui li
  guardiamo. Il kernel dà direttamente i numeri a due a due che quello spazio
  produrrebbe, e così lo spazio non si costruisce mai. Il kernel più usato
  misura la somiglianza fra due punti «a lampione», con ogni punto che illumina
  i vicini: se la luce arriva poco lontano la frontiera è frastagliata, se
  arriva lontano è morbida.
- La stessa idea serve anche a prevedere numeri, con un tubo di tolleranza
  attorno alla curva (finché un punto sta dentro il tubo, il suo errore conta
  zero), e a riconoscere le anomalie, con un recinto attorno ai dati normali:
  chi cade fuori è sospetto, anche se il metodo non ha mai visto una frode.
- In pratica, tutte le caratteristiche vanno portate alla stessa scala, perché
  la SVM con il kernel gaussiano ragiona per distanze. Il costo
  dell'addestramento cresce molto più in fretta del numero di esempi, tanto che
  oltre le decine di migliaia di esempi la SVM con kernel diventa impraticabile.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il kernel trick rende non lineare la SVM: i dati si mappano in uno spazio più
  ampio, dove diventano separabili, e i prodotti scalari si calcolano con un
  kernel $k(\mathbf{x},\mathbf{z})=\phi(\mathbf{x})^\top\phi(\mathbf{z})$, senza
  visitare quello spazio. Il trucco funziona perché nel duale gli esempi
  compaiono solo dentro prodotti scalari, e vale se e solo se $k$ è simmetrica e
  semidefinita positiva (teorema di Moore e Aronszajn; il teorema di Mercer ne
  dà la forma spettrale per $k$ continuo su un compatto). I kernel validi si
  compongono: somme, prodotti ed esponenziali di kernel validi sono ancora
  kernel validi. I kernel principali sono il lineare, il polinomiale e l'RBF,
  nel quale la campana si stringe al crescere di $\gamma$
  ($\gamma = 1/(2\sigma^2)$).
- La SVR stima una funzione continua con un tubo $\epsilon$-insensitive. La
  one-class SVM impara la regione dei dati normali per la novelty e l'anomaly
  detection, senza vedere esempi anomali, e il suo $\nu$ è un limite *superiore*
  alla frazione degli esempi di addestramento che stanno strettamente oltre il
  bordo e un limite *inferiore* alla frazione dei vettori di supporto.
- In pratica le feature si standardizzano, e sul testo sparso si normalizzano le
  righe. Il costo, fra $O(m^2)$ e $O(m^3)$, sconsiglia la SVM con kernel oltre
  le decine di migliaia di esempi.
```

`````

Le SVM tracciano dunque un confine, dritto o piegato dal kernel, guardando
soltanto i punti in cui le classi si toccano. I {doc}`modelli generativi
<modelli-generativi>` non cercano affatto un confine.
