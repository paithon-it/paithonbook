---
titolo_ricerca: "Apprendimento non supervisionato: PCA, t-SNE e k-means"
descrizione: "Come trovare struttura in dati senza etichette: riduzione delle
  dimensioni con PCA, ICA, t-SNE e UMAP, e raggruppamento con k-means."
---
# Ridurre le dimensioni e trovare gruppi: l'apprendimento non supervisionato

In tutti i metodi incontrati finora c'era un maestro. Nella regressione, nella
classificazione, negli alberi e negli ensemble ogni esempio arrivava insieme
alla sua risposta giusta: il prezzo della casa, oppure l'etichetta «spam» o
«non spam». È l'apprendimento *supervisionato*, il primo dei {doc}`tre modi di
imparare <overview>`. Quelle etichette, però, sono un lusso, perché qualcuno ha
dovuto scriverle una per una. La stragrande maggioranza dei dati prodotti nel
mondo (foto, transazioni, segnali di sensori, log di navigazione) arriva invece
senza nessuna risposta allegata.

Di dati come questi si occupa l’apprendimento non supervisionato: al modello si
danno soltanto gli input, e gli si chiede di scoprirvi una struttura nascosta.
A dati senza etichette si pongono soprattutto due domande. La prima è se
abbiano davvero bisogno di tutte le loro dimensioni, o se si possano comprimere
senza perdere l'essenziale: è il problema della **riduzione della
dimensionalità**. La seconda è se contengano gruppi naturali, cioè famiglie di
esempi che si somigliano fra loro: è il problema del **clustering**. C'è poi
una terza domanda, quanto sia probabile un certo dato, che è il problema della
stima della densità; le misture gaussiane rispondono a questa e alla seconda
insieme.

## Quando avere troppe dimensioni è un problema

Verrebbe da pensare che raccogliere più informazioni su ogni esempio (più
colonne, più misure, più caratteristiche) sia sempre un vantaggio. Se il numero
di esempi resta lo stesso, non è così. In uno spazio ad alta dimensione il
volume da coprire cresce più in fretta dei dati, e la geometria si comporta in
modi che l'intuizione, formata su due o tre dimensioni, non prevede. Il
fenomeno si chiama **maledizione della dimensionalità** (*curse of
dimensionality*), un nome dovuto a Richard Bellman, che lo introdusse mentre
studiava la programmazione dinamica {cite}`bellman1957dynamic`.

Il primo effetto riguarda il volume. Consideriamo la sfera inscritta in un
cubo, la più grande che il cubo possa contenere. In due dimensioni,
dove è un cerchio dentro un quadrato, occupa il $78{,}5\%$ del quadrato; in tre
occupa il $52{,}4\%$ del cubo, in dieci appena lo $0{,}25\%$, e al crescere
della dimensione la quota tende a zero. In altri termini, quasi tutto il volume
del cubo sta fuori dalla sfera, verso i vertici.

```{figure} ../figures/maledizione-dimensionalita.svg
:name: fig-maledizione-dimensionalita
:alt: "Tre pannelli mostrano quanto volume occupa la sfera inscritta nel cubo al crescere delle dimensioni: il 78,5% in due dimensioni, il 52,4% in tre, e lo 0,25% in dieci. All'aumentare delle dimensioni quasi tutto il volume del cubo si concentra negli angoli, lontano dal centro."
:width: 100%

La sfera inscritta nel cubo in due, tre e dieci dimensioni, con la quota di
volume che occupa. La sfera rappresenta il centro del cubo; il resto, in ocra,
sono gli angoli. In dieci dimensioni del centro non resta praticamente niente.
```

La {numref}`fig-maledizione-dimensionalita` mostra che, quando le dimensioni
sono molte, il volume si trova lontano dal centro. Il secondo effetto riguarda
le distanze. Con $d$ dimensioni, il quadrato della distanza fra due punti è una
somma di $d$ termini, uno per ogni coordinata. Se le coordinate sono
indipendenti, questa somma ha una media proporzionale a $d$ e una deviazione
standard proporzionale a $\sqrt{d}$: lo scarto relativo, cioè la deviazione
standard divisa per la media, cala quindi come $1/\sqrt{d}$. Ne segue che, al
crescere di $d$, le distanze fra le varie coppie di punti diventano quasi
uguali in proporzione.

Quando l'effetto si manifesta, ne risente ogni algoritmo basato sulle
distanze. In particolare, la nozione di «vicino più vicino» perde significato:
la differenza fra la distanza del primo vicino e quella del centesimo, in
proporzione alle distanze stesse, si riduce fino a sparire.

`````{tab} Elementare

Prima di tutto, di quali dimensioni stiamo parlando? Delle colonne della
tabella dei dati: come in {doc}`Apprendimento supervisionato
<apprendimento-supervisionato>`, ogni colonna è una direzione dello spazio e
ogni riga è un punto. Se di ogni cliente registriamo età, reddito, spese
mensili e altre novantasette misure, ad esempio, quel cliente è un punto in uno
spazio a cento dimensioni. Non possiamo disegnarlo, ma i calcoli, distanze
comprese, si fanno esattamente come su un foglio.

Immagina ora di cercare un amico fra mille persone, sempre le stesse mille,
mentre cambia soltanto il luogo in cui si trovano. In una strada, che ha una
dimensione, è facile: mille persone in una strada sono una folla, e il tuo
amico è a pochi passi da te. In una piazza, che ne ha due, le stesse mille
persone sono sparse, e devi guardarti intorno. In un grattacielo, che ne ha
tre, mille persone sono quasi nessuno: due o tre per piano.

Ogni colonna in più è una dimensione in più, e fa crescere ancora lo spazio
disponibile, mentre le persone restano mille. In dieci, cento, mille dimensioni
lo spazio è così vasto che [tutti sono lontanissimi da tutti, e la parola
«vicino» perde senso]{.pt-matita}. Il tuo amico è lontano, ma lo sono anche
tutti gli altri, e a distanze così simili che sapere chi è il più vicino non ti
aiuta a trovarlo.

L'altro effetto, ancora meno intuitivo, è quello mostrato nella figura: quando
le dimensioni sono tante, quasi tutto lo spazio si concentra vicino ai bordi.
Il calcolo si può rifare a mano con una scatola. Prendi una scatola di lato $1$
e togli da ogni parete uno strato spesso un decimo: l'insieme di questi strati
forma un guscio. All'interno resta una scatola più piccola, di lato $0{,}8$,
perché si è tolto un decimo da una parte e uno dall'altra. Lo spazio che occupa
si calcola con una potenza: in una dimensione è $0{,}8$; in due è $0{,}8 \times
0{,}8 = 0{,}64$; in dieci è $0{,}8$ moltiplicato per sé stesso dieci volte,
cioè $0{,}11$.

Il guscio occupa tutto il resto: il $20\%$ in una dimensione, il $36\%$ in due,
e già l’$89\%$ in dieci. In cento dimensioni la scatola interna, il cuore,
non occupa praticamente nulla, quindi nessun punto si trova «nel mezzo» e tutti
stanno vicinissimi alle pareti. In uno spazio così vuoto al centro e affollato
ai margini, gli algoritmi che si basano sulle distanze («chi è vicino a
chi») entrano in crisi. Di qui l'idea di ridurre le dimensioni: togliere
direzioni e tenere soltanto quelle che contano.

`````

`````{tab} Superiore

Consideriamo la sfera inscritta nell'ipercubo unitario $[0,1]^d$. Ha raggio
$1/2$ e volume $V_d\,2^{-d}$, dove $V_d = \pi^{d/2}/\Gamma(d/2+1)$ è il volume
della sfera di raggio $1$. Poiché il cubo ha volume unitario, questa è anche la
frazione del cubo occupata dalla sfera, che vale $\pi/4 \approx 0{,}785$ per
$d=2$, $\pi/6 \approx 0{,}524$ per $d=3$ e $\pi^5/(120\cdot 2^{10}) \approx
0{,}0025$ per $d=10$, e tende a zero.

Alla stessa conclusione porta un calcolo più elementare. Nell'ipercubo
unitario $[0,1]^d$ consideriamo il guscio formato dai punti che distano meno
di $\delta = 0{,}1$ da almeno una faccia. Il «cuore» interno è allora un
cubo di lato $1 - 2\delta = 0{,}8$ e di volume $0{,}8^{\,d}$, e la
frazione di volume che cade nel guscio è

$$
1 - (1 - 2\delta)^{d} = 1 - 0{,}8^{\,d}.
$$

Per $d=1$ vale $0{,}2$, per $d=10$ vale $1 - 0{,}8^{10} \approx 0{,}89$, e per
$d=100$ vale $1 - 0{,}8^{100} \approx 1 - 2\cdot 10^{-10}$, cioè praticamente
$1$. All'aumentare di $d$, dunque, il volume si concentra in prossimità della
superficie.

Allo stesso tempo si concentrano le distanze. Fissiamo $m$ punti e,
indipendente da essi, un punto di interrogazione (*query point*), cioè il punto
di cui si cercano i vicini. Supponiamo che la varianza relativa della distanza,
$\operatorname{Var}(\operatorname{dist}) / \mathbb{E}[\operatorname{dist}]^2$,
tenda a zero con $d$, come accade per coordinate indipendenti e identicamente
distribuite con momenti finiti. Allora, per ogni $\varepsilon > 0$, la
probabilità che $\operatorname{dist}_{\max} \le
(1+\varepsilon)\operatorname{dist}_{\min}$ tende a $1$
{cite}`beyer1999nearest`, cioè

$$
\frac{\operatorname{dist}_{\max} - \operatorname{dist}_{\min}}{\operatorname{dist}_{\min}} \xrightarrow[d\to\infty]{\;P\;} 0 .
$$

Si noti che l'ipotesi non è scontata: se le coordinate sono tutte copie l'una
dell'altra, i punti stanno su una retta e l'effetto non si presenta. Conta
infatti la dimensione intrinseca dei dati, che per i dati reali è spesso molto
minore di $d$: in quei casi $k$-NN e il clustering basato sulle distanze
funzionano. Dove invece l'effetto si presenta, [il punto più vicino e il più
lontano sono quasi equidistanti]{.pt-matita}, la nozione di «vicinanza» perde
contrasto, e con essa diventano inaffidabili $k$-NN, il clustering basato
sulle distanze e la stima della densità {cite}`geron2022hands`. La riduzione
della dimensionalità affronta il problema cercando un sottospazio di
dimensione $q \ll d$ che conservi l'informazione utile.

`````

## PCA: le direzioni in cui i dati si muovono di più

Il metodo più antico e più usato per ridurre le dimensioni è l’**analisi delle
componenti principali** (*Principal Component Analysis*, PCA), le cui origini
risalgono a Karl Pearson, nel 1901 {cite}`pearson1901lines`, e a Harold
Hotelling, nel 1933 {cite}`hotelling1933analysis`. L'idea di partenza è
semplice: fra tutte le direzioni possibili nello spazio dei dati, ce ne sono
alcune lungo le quali i punti sono molto dispersi e hanno una varianza
grande, e altre lungo le quali variano pochissimo.

La PCA parte dall'ipotesi che la varianza sia il segnale. Per questo tiene le
direzioni a varianza grande, scelte perpendicolari fra loro, e proietta i dati
su di esse: di ogni punto conserva soltanto le coordinate lungo quelle
direzioni. L'ipotesi è valida quando il segnale ha una varianza maggiore del
rumore, ma nulla la garantisce. La PCA, infatti, non guarda le etichette, e la
direzione che separa le classi può essere proprio una di quelle a varianza
piccola.

`````{tab} Elementare

Uno stormo di uccelli si fotografa da lontano. Se lo stormo è allungato, la
fotografia più informativa si scatta di lato, perché coglie la direzione in cui
gli uccelli sono più sparpagliati: da lì distingui bene chi sta davanti e chi
sta dietro. Una fotografia scattata da una delle due estremità, invece, li
schiaccerebbe tutti in un mucchietto indistinto.

La PCA fa la stessa cosa con i dati. Cerca la direzione lungo la quale i punti
sono più dispersi, detta **prima componente principale**, perché [è lì che si
nasconde la maggior parte delle differenze tra un esempio e
l'altro]{.pt-matita}.

Prima di scattare, però, bisogna scegliere un'unità di misura comune. Se dello
stormo misuri la lunghezza in metri e l'altezza in centimetri, i numeri diranno
che gli uccelli sono sparpagliatissimi in altezza, ma sarà soltanto un effetto
delle unità scelte: due direzioni si possono confrontare solo se le misure
stanno sulla stessa scala. Allo stesso modo, la dispersione si misura a partire
dal centro dello stormo, non da un punto qualsiasi del cielo.

Trovata la prima direzione, la PCA ne cerca una seconda, con un vincolo: deve
essere perpendicolare alla prima. Due direzioni non perpendicolari, infatti,
descrivono in parte la stessa cosa, e quella parte verrebbe contata due volte;
due direzioni perpendicolari, invece, non si sovrappongono affatto, e la
seconda aggiunge soltanto informazione nuova. Le direzioni perpendicolari alla
prima sono infinite, e la seconda componente è quella, fra tutte, lungo la
quale i punti restano più dispersi. Poi si cerca la terza, perpendicolare alle
prime due, e così via.

In un caso la ricerca non ha una risposta sola: quando lo stormo ha la forma di
una palla, ugualmente sparpagliato in tutte le direzioni. Lì nessuna direzione
prevale sulle altre, e una coppia di direzioni perpendicolari vale quanto
qualunque altra.

Se le prime due o tre direzioni raccolgono quasi tutta la dispersione, le altre
si possono scartare, e ogni dato si può rappresentare con due o tre numeri
soltanto, perdendo quasi nulla.

Questa dispersione si chiama varianza, la stessa parola usata a proposito del
compromesso bias-varianza. Le due cose, però, non coincidono. Là la varianza
misurava l'instabilità di un *modello*, cioè quanto cambiano le sue risposte se
lo si riaddestra su un campione diverso. Qui è una proprietà dei *dati*, e
nessun modello è coinvolto: misura quanto sono sparpagliati i punti lungo una
direzione. La parola è la stessa perché il calcolo è lo stesso: in entrambi i
casi si misura quanto le cose si scostano dalla loro media.

`````

`````{tab} Superiore

Sia $\mathbf{X} \in \mathbb{R}^{m \times d}$ la matrice dei dati, con le
feature già centrate (media nulla su ogni colonna) e, di norma, anche
standardizzate (varianza unitaria), affinché una feature misurata in
metri non prevalga su una misurata in chilometri. La dispersione dei dati è
descritta dalla **matrice di covarianza**

$$
\mathbf{C} = \frac{1}{m}\, \mathbf{X}^{\top} \mathbf{X} \in \mathbb{R}^{d \times d},
$$

dove $C_{jl}$ è la covarianza fra la feature $j$ e la feature $l$. La PCA cerca
il versore $\mathbf{u}$ che rende massima la varianza dei dati proiettati,
$\operatorname{Var}(\mathbf{X}\mathbf{u}) =
\mathbf{u}^{\top}\mathbf{C}\,\mathbf{u}$, sotto il vincolo $\lVert \mathbf{u}
\rVert = 1$. Con i moltiplicatori di Lagrange il problema si riduce a

$$
\mathbf{C}\, \mathbf{u} = \lambda\, \mathbf{u} ,
$$

da cui segue che [le direzioni cercate sono gli autovettori di $\mathbf{C}$, e
la varianza catturata da ciascuna è il corrispondente autovalore
$\lambda$]{.pt-matita}. Ordinati gli autovalori come $\lambda_1 \ge \lambda_2
\ge \dots \ge \lambda_d \ge 0$, la prima componente principale è l'autovettore
associato a $\lambda_1$, la seconda quello associato a $\lambda_2$, e così via.
Poiché $\mathbf{C}$ è simmetrica, le componenti si possono sempre scegliere
ortogonali fra loro. Se gli autovalori sono distinti, l'ortogonalità è
automatica; se un autovalore è ripetuto, il teorema spettrale garantisce che il
suo autospazio ammette una base ortonormale, e ogni implementazione ne
restituisce una.

Anche quando l'autovalore è semplice, però, il corrispondente $\mathbf{u}_j$ è
definito soltanto a meno del segno, perché $-\mathbf{u}_j$ ha lo stesso
autovalore. Due implementazioni diverse possono quindi restituire la stessa
componente con il verso opposto, e con essa capovolte tutte le proiezioni su
quell'asse.

La proiezione su $\mathbf{u}_1, \dots, \mathbf{u}_q$, con $q \ll d$, fornisce
la rappresentazione ridotta $\mathbf{Z} = \mathbf{X}\,\mathbf{U}_q$, dove
$\mathbf{U}_q$ ha per colonne i primi $q$ autovettori. Per tornare allo spazio
originale basta una moltiplicazione, $\hat{\mathbf{X}} =
\mathbf{Z}\,\mathbf{U}_q^{\!\top}$, e l'errore medio di ricostruzione è pari
alla somma degli autovalori scartati: $\tfrac{1}{m}\lVert\mathbf{X} -
\hat{\mathbf{X}}\rVert_F^2 = \sum_{j>q}\lambda_j$. Ne segue che massimizzare
la varianza proiettata, il problema posto da Hotelling, e minimizzare l'errore
di ricostruzione, quello posto da Pearson, porta alle stesse direzioni. Per il
teorema di Eckart e Young {cite}`eckart1936approximation`, nessun'altra
approssimazione di rango $q$ ottiene un errore minore.

In pratica la matrice di covarianza non si costruisce: si calcola invece la
decomposizione a valori singolari
$\mathbf{X} = \mathbf{P}\,\mathbf{S}\,\mathbf{U}^{\!\top}$, in cui le
colonne di $\mathbf{U}$ sono gli $\mathbf{u}_j$ e $\lambda_j = s_j^2/m$. Il
costo è $O(m\,d\,\min(m,d))$, e scende molto con le versioni randomizzate
quando servono poche componenti.

`````

Vediamo il procedimento all'opera su un esempio minimo: quattro punti in due
dimensioni, da proiettare su una dimensione sola.

`````{tab} Elementare

Disegna quattro punti su un foglio a quadretti: $(2,2)$ e $(-2,-2)$ sulla
diagonale che sale, $(1,-1)$ e $(-1,1)$ su quella che scende. Lo «stormo» è
chiaramente più allungato lungo la diagonale che sale, perché i due punti che
si trovano su di essa sono i più lontani dal centro.

Per misurare la dispersione lungo una direzione si proietta ogni punto su
quella direzione, prendendone l'ombra come nel corridoio delle SVM, e si
guarda quanto le quattro ombre si allontanano dal centro. Conta la distanza
dell'ombra dal centro, non quella del punto.

Cominciamo dalla diagonale che sale. I due punti che vi si trovano, $(2,2)$ e
$(-2,-2)$, coincidono con la propria ombra, e per il teorema di Pitagora
distano dal centro $\sqrt{2^2+2^2} = \sqrt{8}$. Gli altri due, $(1,-1)$ e
$(-1,1)$, stanno *di traverso* rispetto a quella diagonale: la loro ombra cade
nel centro, a distanza $0$, anche se il punto è lontano. La dispersione è la
media dei quadrati delle quattro distanze, e vale $(8 + 0 + 8 + 0)/4 = 4$.

Si usano i quadrati, come per la retta di best fit, per due ragioni. La prima
è che le posizioni delle ombre prese con il segno, da una parte e dall'altra
del centro, si cancellerebbero a vicenda; la seconda è che con i quadrati le
dispersioni lungo direzioni perpendicolari si sommano, per il teorema di
Pitagora.

Lungo la diagonale che scende accade il contrario. Ora sono $(1,-1)$ e $(-1,1)$
a trovarsi sulla diagonale, a distanza $\sqrt{1^2+1^2} = \sqrt2$ dal centro,
mentre l'ombra di $(2,2)$ e di $(-2,-2)$ cade nel centro. La dispersione vale
allora $(0+2+0+2)/4 = 1$.

Le due direzioni sono perpendicolari. Per il teorema di Pitagora, quindi, il
quadrato della distanza di ogni punto dal centro è la somma dei quadrati delle
distanze delle sue due ombre, e la dispersione totale è la somma delle due
dispersioni: $4 + 1 = 5$. Il calcolo diretto, con le distanze dei quattro punti
dal centro, lo conferma: $(8 + 2 + 8 + 2)/4 = 5$. La prima direzione, da sola,
ne raccoglie $4$, cioè l’$80\%$.

Proiettare i dati sulla prima direzione significa allora tenere soltanto le
ombre sulla diagonale che sale e scartare il resto. Ogni punto diventa un
numero solo: $(2,2)$ diventa $+2{,}83$ (cioè $\sqrt8$), $(-2,-2)$ diventa
$-2{,}83$, e gli altri due diventano entrambi $0$. Questi ultimi, che sul
foglio erano distinti, ora non si distinguono più: è il $20\%$ di dispersione
che si è scelto di perdere per passare da due numeri a uno.

`````

`````{tab} Superiore

Consideriamo quattro punti già centrati (a media nulla), in modo da non
dover sottrarre la media:

$$
\mathbf{X} = \{(2,2),\ (1,-1),\ (-2,-2),\ (-1,1)\}.
$$

Gli elementi della matrice di covarianza, con la divisione per $m = 4$, sono

$$
C_{xx} = \tfrac{2^2 + 1^2 + 2^2 + 1^2}{4} = \tfrac{10}{4} = 2{,}5,
\qquad
C_{yy} = \tfrac{2^2 + 1^2 + 2^2 + 1^2}{4} = 2{,}5,
$$
$$
C_{xy} = \tfrac{(2)(2) + (1)(-1) + (-2)(-2) + (-1)(1)}{4}
       = \tfrac{4 - 1 + 4 - 1}{4} = \tfrac{6}{4} = 1{,}5,
$$

quindi

$$
\mathbf{C} = \begin{pmatrix} 2{,}5 & 1{,}5 \\ 1{,}5 & 2{,}5 \end{pmatrix}.
$$

Gli autovalori sono le soluzioni di $\det(\mathbf{C} - \lambda \mathbf{I}) =
0$, cioè di $(2{,}5-\lambda)^2 - 1{,}5^2 = 0$, da cui $2{,}5 - \lambda = \pm
1{,}5$ e quindi

$$
\lambda_1 = 4, \qquad \lambda_2 = 1 .
$$

La loro somma è pari alla traccia di $\mathbf{C}$, $2{,}5 + 2{,}5 = 5$: in
altri termini, la dispersione totale si ripartisce fra le due direzioni, senza
perdite e senza conteggi doppi. Gli autovettori corrispondenti sono
$\mathbf{u}_1 = \tfrac{1}{\sqrt2}(1, 1)$ (la diagonale che sale) e
$\mathbf{u}_2 = \tfrac{1}{\sqrt2}(1, -1)$. La frazione di varianza spiegata
dalla prima componente è

$$
\frac{\lambda_1}{\lambda_1 + \lambda_2} = \frac{4}{4 + 1} = 0{,}8,
$$

pari all’80%. Proiettando i dati sulla sola $\mathbf{u}_1$, dunque, si scarta
una dimensione ma si conservano i quattro quinti della dispersione. La
proiezione di ciascun punto è il suo prodotto scalare con $\mathbf{u}_1$:

$$
(2,2)\!\cdot\! \mathbf{u}_1 = \tfrac{4}{\sqrt2} = 2\sqrt2,\quad
(1,-1)\!\cdot\! \mathbf{u}_1 = 0,\quad
(-2,-2)\!\cdot\! \mathbf{u}_1 = -2\sqrt2,\quad
(-1,1)\!\cdot\! \mathbf{u}_1 = 0.
$$

I due punti «fuori diagonale» si riducono a $0$, perché stavano interamente
lungo la direzione scartata $\mathbf{u}_2$, mentre i due «in diagonale»
conservano tutta la loro distanza dall'origine.

`````

La {numref}`fig-pca-proiezione` mostra la stessa idea su una nuvola di punti
più fitta. L'asse lungo è la prima componente, quello corto la seconda, e
proiettare significa far cadere ogni punto perpendicolarmente sull'asse lungo.

```{figure} ../figures/pca-proiezione.svg
:name: fig-pca-proiezione
:alt: Una nuvola di punti in teal allungata in diagonale; sovrapposti l'asse PC1 (terracotta, lungo) nella direzione di massima varianza e l'asse PC2 (ocra, corto) ortogonale. Tre punti sono collegati da tratteggi alla loro proiezione perpendicolare su PC1.
:width: 80%

La prima componente principale (PC1) segue la direzione di massima varianza;
la seconda (PC2), ortogonale alla prima, ne raccoglie molta meno. Proiettando i
punti su PC1, i dati passano da due dimensioni a una con una perdita piccola.
```

In concreto, la PCA serve a comprimere i dati, riducendo i numeri da
memorizzare e da passare ai modelli; a visualizzare in due o tre dimensioni
dataset con centinaia di feature; e a ripulire i dati dal rumore
(*denoising*), se il segnale ha una varianza maggiore del rumore. Proiettando
sulle prime componenti, infatti, si scarta il rumore che cade nelle altre
direzioni, mentre quello che cade nelle prime resta, perché la PCA non lo
distingue dal segnale.

Il limite principale della PCA è che si tratta di un metodo lineare: ruota i
dati e li proietta lungo assi rettilinei. Se i dati stanno vicino a una
superficie curva di dimensione più bassa, detta **varietà** (*manifold*), la
proiezione sovrappone punti che sulla superficie sono lontani. L'esempio
classico è lo *Swiss roll*, un foglio avvolto a spirale in tre dimensioni come
un rotolo di pasta. Per questi casi servono metodi non lineari: t-SNE e UMAP
per la visualizzazione, il kernel PCA {cite}`scholkopf1998nonlinear` e Isomap
{cite}`tenenbaum2000global` per la riduzione, e gli autoencoder, che quando
sono lineari coincidono con la PCA, come mostra {doc}`Comprimere e ricostruire
</ModelliLatenti/comprimere-e-ricostruire>`.

## ICA: separare le voci che si sono mescolate

La PCA ha anche un secondo limite, che non ha niente a che fare con la
curvatura. Le coordinate dei punti lungo le direzioni che trova sono
*incorrelate*: quando una cresce, l'altra non tende né a crescere né a
diminuire. Due grandezze incorrelate, però, non sono necessariamente
indipendenti. Un numero preso a caso fra $-1$ e $1$ e il suo quadrato, ad
esempio, sono incorrelati, eppure il primo determina completamente il secondo.

Sono incorrelati perché un numero e il suo opposto hanno lo stesso quadrato:
mentre il numero cresce da $-1$ a $1$, il quadrato prima diminuisce e poi
risale, e nel complesso non tende né a crescere né a diminuire insieme a lui.
La differenza diventa decisiva quando i dati nascono dalla mescolanza di
segnali indipendenti fra loro, detti **sorgenti**: la PCA rende le coordinate
incorrelate ma non indipendenti, e invece delle sorgenti restituisce altre
miscele.

Colin Cherry diede il nome di problema del *cocktail party* alla capacità di
isolare la voce di una persona mentre altre parlano contemporaneamente
{cite}`cherry1953experiments`. Nella versione per le macchine, due persone
parlano nella stessa stanza e due microfoni, posti in punti diversi,
registrano ciascuno un miscuglio delle due voci: si vogliono ottenere le voci
separate senza sapere come i microfoni le hanno mescolate.

L’**analisi delle componenti indipendenti** (*Independent Component Analysis*,
ICA) risolve questo problema sotto ipotesi precise. È nata a metà degli anni
Ottanta con il lavoro di Hérault, Jutten e Ans sulla separazione cieca delle
sorgenti, pubblicato per esteso da Jutten e Hérault {cite}`jutten1991blind`, e
Comon ne ha dato la formulazione matematica {cite}`comon1994independent`.

`````{tab} Elementare

In una stanza ci sono due microfoni, e ciascuno sente le due voci insieme, in
proporzioni diverse. Anna e Bruno parlano allo stesso volume; il primo
microfono sente Anna per intero e Bruno a metà, il secondo Anna a metà e Bruno
per intero. Al mixer puoi alzare o abbassare il volume di ciascuna
registrazione e sommarle, anche con il segno meno, e la combinazione giusta
cancella una delle due voci. Prendendo il primo microfono meno metà del secondo
si ottiene (Anna più metà di Bruno) meno (un quarto di Anna più metà di Bruno),
cioè tre quarti di Anna e niente di Bruno.

Il problema è che nessuno ti dice quanto ciascun microfono sente dell'altra
voce (in questo esempio, la metà), e quindi quale combinazione scegliere. La
PCA sceglie quella in cui il suono è più forte, cioè più sparpagliato, che qui
è la somma dei due microfoni: una volta e mezza Anna più una volta e mezza
Bruno, che è un altro miscuglio.

Per riconoscere una voce sola, l'ICA si serve di ciò che mostrano i dadi del
{doc}`teorema del limite centrale </Matematica/probabilita-statistica>`, dove
si conta quante volte esce ciascun totale. Un dado solo dà una forma piatta,
perché ogni faccia esce con la stessa frequenza; la somma di due dadi dà un
triangolo, perché il 7 esce sei volte più spesso del 2; la somma di dieci dadi
dà già una campana. Di norma, sommare grandezze indipendenti porta verso la
forma a campana, che è anche la forma del rumore di fondo, somma di mille
piccoli suoni.

Con una registrazione si fa lo stesso conteggio. Una registrazione è una linea
che sale e scende attorno allo zero, come in un messaggio vocale: si conta
quante volte la linea si trova a ciascun livello, senza guardare in quale
ordine ci arriva. Una voce resta quasi sempre vicino allo zero, nelle pause, e
ogni tanto se ne allontana molto, nei picchi: la forma che ne esce è quindi una
punta stretta con le code lunghe.

Dalla campana ci si può allontanare anche nel verso opposto. Un fischio che
oscilla con regolarità, o un segnale che salta fra due soli valori, si trova
più spesso vicino ai suoi due estremi che vicino allo zero: la sua forma è
larga e senza punta, con la maggior parte dei valori ai due bordi. In entrambi
i casi, due segnali mescolati di solito somigliano già di più alla campana.
Per questo, fra tutte le combinazioni del mixer, si cerca quella che somiglia
*di meno* alla campana: è quella in cui è rimasta una voce sola.

La ricerca avviene in due tempi. Nel primo la PCA prende la somma e la
differenza dei due microfoni, che non salgono e non scendono insieme, e le
porta allo stesso volume. Con i numeri di prima, le quantità di ciascuna voce
sono queste:

| | Anna | Bruno |
|---|---|---|
| primo microfono | $1$ | $0{,}5$ |
| secondo microfono | $0{,}5$ | $1$ |
| somma | $1{,}5$ | $1{,}5$ |
| differenza | $0{,}5$ | $-0{,}5$ |

Dividendo la somma per $1{,}5$ e la differenza per $0{,}5$ si ottengono Anna
più Bruno e Anna meno Bruno, allo stesso volume. Nel secondo tempo sul mixer
resta una sola manopola, quella che stabilisce in quale proporzione mescolare
queste due registrazioni: girata tutta da una parte dà la prima, tutta
dall'altra la seconda, e a metà corsa le due sommate danno due volte Anna.
L'ICA gira la manopola finché la forma ottenuta è la più lontana dalla
campana.

Lo stesso calcolo mostra che cosa l'ICA non può sapere. Il risultato è due
volte Anna, non Anna, perché chi parla forte lontano dal microfono e chi parla
piano da vicino producono la stessa registrazione: il volume di una voce resta
sconosciuto. Girando ancora la manopola, la differenza meno la somma dà meno
due volte Bruno, cioè Bruno capovolto, che scende dove saliva e all'orecchio
suona identico: anche il segno resta sconosciuto. Nessuno, poi, dice quale
delle due voci sia la prima.

Il metodo fallisce in tre casi. Se le voci fossero due soffi di rumore a forma
di campana, [a ogni posizione della manopola uscirebbe la stessa campana, e
l'ICA ne sceglierebbe una a caso]{.pt-matita}. Se nella stanza entra una terza
persona, Carla, e i microfoni restano due, una combinazione cancella al più una
voce: con due microfoni e tre voci, ne restano sempre almeno due mescolate.
Infine, il calcolo suppone che ogni microfono senta le voci nello stesso
istante. Nella stanza reale, invece, il suono arriva un po’ prima al microfono
più vicino, e con l'eco ogni microfono sente anche le voci di un attimo prima:
il miscuglio allora non è più una semplice somma.

`````

`````{tab} Superiore

Consideriamo il modello $\mathbf{x} = \mathbf{A}\mathbf{s}$, con $n$ sorgenti
$\mathbf{s} \in \mathbb{R}^n$ a componenti indipendenti, altrettanti sensori e
una matrice $\mathbf{A}$ quadrata e invertibile, detta *matrice di
miscelazione*. Gli $m$ campioni di $\mathbf{x}$ si trattano come estrazioni
indipendenti: l'ordine nel tempo non conta, e di ogni sorgente conta soltanto
la distribuzione dei valori. Se i sensori sono più delle sorgenti, basta che
$\mathbf{A}$ abbia rango pieno di colonna, e la PCA riduce prima i dati a $n$
dimensioni; se i sensori sono meno delle sorgenti, nessuna matrice può
ricostruirle tutte.

Comon ha dimostrato che, se al più una delle componenti di $\mathbf{s}$ è
gaussiana, $\mathbf{A}$ è identificabile a meno di una permutazione e di un
fattore di scala delle sue colonne {cite}`comon1994independent`. In altri
termini, restano indeterminati soltanto l'ordine, l'ampiezza e il segno delle
sorgenti.

Il primo passo è lo **sbiancamento** (*whitening*), una PCA con le
componenti riscalate a varianza unitaria: $\mathbf{z} =
\boldsymbol{\Lambda}^{-1/2}\mathbf{U}^\top(\mathbf{x} - \boldsymbol{\mu})$,
dove $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}]$ e
$\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top$ è la decomposizione della
covarianza. Dopo lo sbiancamento vale
$\mathbb{E}[\mathbf{z}\mathbf{z}^\top] = \mathbf{I}$. Si può sempre supporre
che le sorgenti abbiano varianza unitaria, perché la loro scala è comunque
indeterminata e viene assorbita dalle colonne di $\mathbf{A}$; sotto questa
ipotesi la miscela residua $\mathbf{z} = \tilde{\mathbf{A}}\mathbf{s}$
soddisfa $\tilde{\mathbf{A}}\tilde{\mathbf{A}}^\top = \mathbf{I}$. Resta quindi
da trovare una rotazione, cioè $n(n-1)/2$ angoli invece degli $n^2$ elementi di
una matrice qualunque, perché l'indeterminazione del segno assorbe le
riflessioni.

A questo punto la gaussiana costituisce un'eccezione. [Una gaussiana
sbiancata, infatti, è isotropa: ogni rotazione la lascia identica, e nessun
criterio basato sulla distribuzione dei valori può sceglierne una]{.pt-matita}.
Con una sola sorgente gaussiana la rotazione è comunque determinata, perché le
altre $n-1$ direzioni la fissano per ortogonalità; con due o più sorgenti
gaussiane resta invece libera la rotazione nel sottospazio che esse generano.
Se le sorgenti hanno spettri diversi, l'ordine nel tempo basta a separarle
anche quando sono gaussiane, usando soltanto le covarianze a ritardo
{cite}`belouchrani1997blind`; si tratta però di un altro modello, che l'ICA non
usa.

La rotazione si determina massimizzando la non gaussianità delle proiezioni
$y = \mathbf{w}^\top\mathbf{z}$, con $\|\mathbf{w}\| = 1$, che hanno media
nulla e varianza unitaria. L'intuizione viene dal {doc}`teorema del limite
centrale </Matematica/probabilita-statistica>`: una combinazione di sorgenti
indipendenti è di solito più vicina a una gaussiana delle sorgenti che mescola
{cite}`hyvarinen2000independent`.

Le misure di non gaussianità più usate sono due. La prima è il valore assoluto
(o il quadrato) della curtosi, $|\mathbb{E}[y^4] - 3|$: si prende il valore
assoluto perché una sorgente può stare dall'una o dall'altra parte della
gaussiana, e infatti una sinusoide ha curtosi $-1{,}5$, un segnale che salta
fra $\pm 1$ ha $-2$ e una laplaciana $+3$. La seconda è la **negentropia**
$J(y) = h(y_{\mathcal{N}}) - h(y)$, dove $h$ è l’{doc}`entropia differenziale
</Matematica/teoria-informazione>` e $y_{\mathcal{N}}$ è una gaussiana con la
stessa varianza di $y$.

La negentropia coincide con la divergenza KL fra $y$ e quella gaussiana: è
quindi sempre non negativa, si annulla solo per la gaussiana, e rende esatta
l'intuizione. Per la disuguaglianza della potenza entropica, infatti, se
$y = \sum_i q_i s_i$ con $\sum_i q_i^2 = 1$, vale
$J(y) \le \sum_i q_i^2 J(s_i) \le \max_i J(s_i)$. Una miscela, quindi, non è
mai più lontana dalla gaussiana della sorgente che se ne allontana di più, ma
può esserlo più di una sorgente quasi gaussiana: è questa la ragione del «di
solito».

In pratica la negentropia si approssima, a meno di una costante positiva, con
$\big(\mathbb{E}[G(y)] - \mathbb{E}[G(y_{\mathcal{N}})]\big)^2$, dove
$G(u) = \log\cosh u$: questa funzione cresce più lentamente della quarta
potenza, e quindi risente meno dei pochi campioni che cadono nelle code.
L'algoritmo FastICA esegue l'aggiornamento

$$
\mathbf{w} \leftarrow \mathbb{E}\big[\mathbf{z}\,g(\mathbf{w}^\top\mathbf{z})\big]
- \mathbb{E}\big[g'(\mathbf{w}^\top\mathbf{z})\big]\,\mathbf{w},
\qquad \mathbf{w} \leftarrow \mathbf{w}/\|\mathbf{w}\|,
$$

dove $g = G'$ (qui $g = \tanh$); quando le componenti da stimare sono più
d'una, l'algoritmo decorrela i vettori fra un passo e il successivo. Si tratta
di un passo di Newton approssimato sulla condizione di ottimo vincolato
$\mathbb{E}[\mathbf{z}\,g(\mathbf{w}^\top\mathbf{z})] =
\beta\,\mathbf{w}$, nel quale lo jacobiano $\mathbb{E}[\mathbf{z}\mathbf{z}^\top
g'(\mathbf{w}^\top\mathbf{z})]$ si approssima con
$\mathbb{E}[g'(\mathbf{w}^\top\mathbf{z})]\,\mathbf{I}$ perché i dati sono
sbiancati. Se il modello è valido, la convergenza è cubica, o almeno
quadratica {cite}`hyvarinen2000independent`, e ogni passo ha costo $O(mn)$ per
componente.

Formulato come problema di massima verosimiglianza, oppure come
massimizzazione dell'informazione che attraversa una rete (l’*infomax* di Bell
e Sejnowski {cite}`bell1995information`), lo stesso problema porta alla stessa
famiglia di soluzioni, a una condizione: la non linearità della rete deve
essere la funzione di ripartizione della densità ipotizzata per le sorgenti.
Di questa densità basta indovinare il tipo, sub gaussiano o super gaussiano.

La sigmoide logistica usata da Bell e Sejnowski presuppone sorgenti super
gaussiane; per questo, su una sinusoide e su un'onda quadra, che sono sub
gaussiane, la separazione fallisce. L'infomax esteso di Lee, Girolami e
Sejnowski risolve il problema stimando il tipo di ciascuna sorgente
{cite}`lee1999independent`. Il modello, infine, richiede miscele istantanee:
con ritardi ed eco la miscela diventa una convoluzione, e servono varianti
convolutive.

`````

L'esperimento mescola due segnali, uno che oscilla e uno che salta fra due
valori, come farebbero due microfoni, e misura quanto la PCA e l'ICA riescono
a ritrovarli. La misura è la correlazione, in valore assoluto, fra ciascuna
voce vera e la stima che le somiglia di più: il valore $1$ indica una voce
ritrovata, a meno del volume e del segno. La separazione si ripete poi venti
volte con voci diverse, e altre venti con due voci gaussiane, cioè due segnali
di rumore con la distribuzione a campana.

```python
import warnings
import numpy as np
from sklearn.decomposition import PCA, FastICA

A = np.array([[1.0, 0.6],                      # come i due microfoni
              [0.5, 1.0]])                     # mescolano le due voci
t = np.linspace(0, 8, 2000)

def voci_e_microfoni(rng, gaussiane=False):
    if gaussiane:
        voci = rng.standard_normal((2000, 2))
    else:
        voci = np.column_stack([                   # una voce che oscilla
            np.sin(3 * t + rng.uniform(0, 6)),     # e una che salta fra
            np.sign(np.sin(5 * t + rng.uniform(0, 6)))])        # due valori
    return voci, voci @ A.T + 0.02 * rng.standard_normal((2000, 2))

def somiglianza(stime, voci):
    """Per ogni voce vera, la correlazione (in valore assoluto) con la stima che
    le somiglia di più: 1 vuol dire ritrovata, a meno di scala e segno."""
    return np.abs(np.corrcoef(stime.T, voci.T)[:2, 2:]).max(axis=0)

def ica(x, seme):
    with warnings.catch_warnings():            # sui dati gaussiani FastICA
        warnings.simplefilter("ignore")        # a volte non converge
        return FastICA(2, whiten="unit-variance", algorithm="parallel",
                       random_state=seme).fit_transform(x)

voci, microfoni = voci_e_microfoni(np.random.default_rng(0))
print("PCA:", np.round(somiglianza(PCA(2).fit_transform(microfoni), voci), 2))
print("ICA:", np.round(somiglianza(ica(microfoni, 0), voci), 2))

for gaussiane in (False, True):
    peggiore = []
    for k in range(20):                        # venti miscele diverse
        voci, microfoni = voci_e_microfoni(np.random.default_rng(k), gaussiane)
        peggiore.append(somiglianza(ica(microfoni, k), voci).min())
    nome = "voci gaussiane" if gaussiane else "voci non gaussiane"
    print(f"{nome}: separate tutte e venti? {min(peggiore) > 0.98};",
          f"la peggiore: {min(peggiore):.2f}")
```

```text
PCA: [0.81 0.85]
ICA: [1. 1.]
voci non gaussiane: separate tutte e venti? True; la peggiore: 1.00
voci gaussiane: separate tutte e venti? False; la peggiore: 0.72
```

La PCA restituisce due miscugli, con una correlazione di 0,81 e 0,85 con le
voci vere, mentre l'ICA ritrova le voci intere in tutte e venti le miscele.
Con due voci gaussiane, invece, la peggiore delle venti separazioni scende a
0,72. Il valore più basso che quella misura può assumere è
$1/\sqrt{2} \approx 0{,}71$, e corrisponde a stime ruotate di 45° che
contengono le due voci in parti uguali: con 0,72 si è quindi a un passo dal
caso peggiore. L'algoritmo, in questo caso, si ferma su una rotazione
qualunque, perché nessuna è migliore delle altre.

Resta il limite da cui si era partiti, cioè la curvatura. PCA e ICA sanno
soltanto ruotare, riscalare e proiettare i dati: se la struttura interessante
è curva, nessuna delle due è in grado di distenderla.

## t-SNE e UMAP: vedere in due dimensioni ciò che vive in mille

Quando lo scopo è guardare dati ad alta dimensione, disegnandoli su uno
schermo invece di passarli a un altro modello, la PCA può non bastare: una
proiezione lineare in due dimensioni sovrappone punti che in origine sono
lontani. **t-SNE** (*t-distributed Stochastic Neighbor Embedding*, van der
Maaten e Hinton, 2008) {cite}`maaten2008visualizing` e **UMAP** (*Uniform
Manifold Approximation and Projection*, McInnes, Healy e Melville, 2018)
{cite}`mcinnes2018umap` sono trasformazioni non lineari pensate per la
visualizzazione. Scelgono la posizione dei punti nel piano in modo da
conservare i vicinati (quali punti stanno vicino a quali), e non le
distanze.

```{figure} ../figures/tsne-umap.svg
:name: fig-tsne-umap
:alt: "A sinistra un groviglio di punti in centinaia di dimensioni, con le classi intrecciate e le distanze illeggibili. Una freccia di proiezione, etichettata t-SNE e UMAP, porta a destra, dove la stessa informazione appare come una mappa piatta in due dimensioni con tre gruppi ben separati; una nota precisa che sono i vicinati a essere preservati."
:width: 96%

Queste tecniche trasformano un groviglio in una mappa. Ciò che promettono di
conservare sono i *vicinati*, cioè chi sta vicino a chi, e non le distanze
assolute né la posizione dei gruppi fra loro.
```

La {numref}`fig-tsne-umap` illustra questa scelta, e chi usa queste mappe deve
ricordarne la conseguenza: [sulla mappa la grandezza di un gruppo e la distanza
fra due gruppi non sono misure]{.pt-matita}.

`````{tab} Elementare

La mappa delle amicizie di una scuola, disegnata su un foglio, non si traccia
con il righello. Non ti interessa la distanza reale fra le case degli
studenti: ti interessa che due amici finiscano vicini sul foglio, e che due
ragazzi che non si conoscono finiscano lontani. t-SNE e UMAP fanno la stessa
cosa con i dati. Prendono punti che stanno in uno spazio con molte dimensioni
e li dispongono in due, cercando di mettere accanto i punti che erano vicini
nello spazio di partenza. Il risultato sono mappe molto belle, in cui
categorie diverse (cifre scritte a mano, tipi di cellule, generi musicali) si
separano in isole ben distinte.

Chi sia «amico» non lo stabilisce una soglia uguale per tutti, perché c'è il
ragazzo che frequenta trenta persone e quello che ne frequenta tre. Per questo
si decide in partenza, all'incirca, quanti amici stretti contare per ciascuno:
è l'iperparametro che si chiama *perplexity*. Poi, attorno a ogni ragazzo, si
allarga o si stringe il cerchio finché dentro ce ne sta quel numero. Infine si
mettono d'accordo i due punti di vista: se lui la considera un'amica e lei lo
considera un conoscente, sul foglio il loro legame diventa una via di mezzo fra
i due.

Il foglio, poi, è piccolo, e non tutte le distanze possono essere
rispettate insieme. Pretendere che anche le distanze grandi siano fedeli
costringerebbe a stringere tutti verso il centro, e gli amici finirebbero
ammucchiati. Con i ragazzi lontani si può invece essere meno severi: basta che
restino lontani, e di quanto non importa. Anche gli errori, del resto, non
pesano tutti allo stesso modo. Separare due amici è un errore grave, e il
disegno lo evita in ogni modo; spostare un po’ più in qua o un po’ più in là
due ragazzi che non si conoscono conta poco, e il disegno li sistema come gli
conviene.

Su queste mappe, però, non fidarti delle distanze grandi: due isole lontane
sul foglio non sono necessariamente più diverse di due isole vicine, perché
l'algoritmo non lo garantisce. Non fidarti nemmeno della grandezza delle isole,
né di quanto sono fitte: un gruppo disegnato grande e sparso può essere in
realtà compatto quanto uno disegnato piccolo. Queste mappe servono a *vedere* a
occhio se esistono dei gruppi, non a *misurare* con il righello quanto distano
o quanto sono grandi.

`````

`````{tab} Superiore

t-SNE rappresenta le vicinanze come probabilità. Nello spazio originale la
somiglianza fra i punti $i$ e $j$ è una gaussiana della loro distanza,
$p_{j\mid i} \propto \exp(-\lVert \mathbf{x}_i - \mathbf{x}_j\rVert^2 /
2\sigma_i^2)$, dove $\sigma_i$ è calibrato localmente attraverso un
iperparametro, la **perplexity**. Più precisamente, $\sigma_i$ si determina per
bisezione in modo che $2^{H(P_i)}$ sia uguale alla perplexity scelta, dove
$H(P_i)$ è l'entropia in bit della distribuzione $p_{\cdot\mid i}$ dei vicini
di $i$. La perplexity rappresenta quindi il numero efficace di vicini.

Queste probabilità condizionate non sono simmetriche ($p_{j\mid i} \neq
p_{i\mid j}$, perché $\sigma_i$ e $\sigma_j$ differiscono), e vengono
simmetrizzate in una distribuzione congiunta,
$p_{ij} = (p_{j\mid i} + p_{i\mid j})/2m$, dove $m$ è il numero di esempi. Con
questa simmetrizzazione si ottiene il *symmetric SNE*, una variante del SNE
originale di Hinton e Roweis. La differenza sostanziale arriva con la $t$ del
nome. Nello spazio ridotto, invece di un'altra gaussiana, t-SNE usa una $t$ di
Student a un grado di libertà, $q_{ij} \propto (1 + \lVert \mathbf{z}_i -
\mathbf{z}_j\rVert^2)^{-1}$, le cui code pesanti evitano l'affollamento dei
punti al centro. I punti $\mathbf{z}_i$ si dispongono infine minimizzando la
divergenza di Kullback–Leibler $\mathrm{KL}(P \Vert Q)$ fra le due
distribuzioni congiunte.

Poiché la KL penalizza molto gli errori sulle vicinanze e poco quelli sulle
lontananze, t-SNE preserva la struttura locale ma distorce quella globale. Di
conseguenza, le distanze fra i cluster, le densità e le dimensioni che
appaiono nei grafici non sono quantitativamente affidabili. Il calcolo esatto
costa $O(m^2)$ per iterazione; scikit-learn usa invece, per default,
l'approssimazione di Barnes e Hut, il cui costo scende a $O(m\log m)$.

UMAP parte da fondamenta diverse, una costruzione basata su grafi e topologia,
ma persegue un obiettivo simile; in pratica è più veloce, scala meglio fino a
milioni di punti e tende a preservare meglio la struttura globale. Su
quest'ultimo punto, però, Kobak e Linderman {cite}`kobak2021initialization`
hanno mostrato che la differenza scompare se t-SNE viene inizializzato con la
PCA invece che a caso. È quindi l'inizializzazione, più dell'algoritmo, a
decidere quanto della struttura globale si conserva. In scikit-learn
`init="pca"` è il default dalla versione 1.2, quindi il rimedio è già attivo.

Per entrambi, comunque, vale la stessa avvertenza: sono strumenti di
visualizzazione, non di analisi metrica, e vanno usati per *esplorare* i dati,
mai per concludere che «questo gruppo è il doppio più lontano di quell'altro».

`````

```{admonition} Quando usarli, e quando no
:class: tip
Sì: per controllare se un insieme di dati ha una struttura a gruppi prima di
addestrarci sopra un modello; per guardare le rappresentazioni interne di una
rete neurale, cioè gli elenchi di numeri con cui la rete descrive dentro di sé
ogni esempio (si chiamano *embedding*), e capire che cosa ha imparato; per
mostrare a un pubblico la forma di dati che nessuno può visualizzare
direttamente, come le immagini di cifre scritte a mano di $28 \times 28$ pixel,
che hanno $784$ pixel ciascuna, quindi $784$ colonne, cioè $784$ dimensioni.

No: come passaggio preparatorio prima di un classificatore. In quel ruolo serve
la PCA, per due ragioni. La prima è che la PCA si applica a dati nuovi
ripetendo esattamente la stessa trasformazione, una proiezione lineare. t-SNE,
invece, non ha una trasformazione da applicare: per collocare punti nuovi
bisogna ripetere il calcolo su tutto l'insieme, e il risultato sarebbe
un'altra mappa. UMAP ne ha una approssimata, che colloca i punti nuovi in una
mappa già fissata.

La seconda è che la PCA sa anche tornare indietro, ricostruendo i dati di
partenza dalle poche direzioni conservate. La ricostruzione è approssimata,
perché l'informazione scartata è persa (nell'esempio dei quattro punti era il
$20\%$), ma ha la stessa forma dei dati originali e un errore noto in anticipo:
la varianza delle direzioni scartate. t-SNE non ha una trasformazione inversa,
e quella di UMAP è approssimata.

Mai: per fare clustering *sulle coordinate 2D* prodotte da t-SNE. I gruppi che
si vedono sulla mappa possono essere un prodotto della proiezione stessa, e la
loro separazione apparente non corrisponde a una separazione reale. Il
clustering si fa nello spazio originale, e la mappa serve soltanto a
guardarne il risultato.
```

## Clustering con k-means: assegna, ricalcola, ripeti

Passiamo ora alla seconda domanda: non più come comprimere i dati, ma se
contengano gruppi naturali. Il clustering cerca di dividere gli esempi in
famiglie di elementi simili (clienti simili, documenti sullo stesso tema,
pixel dello stesso oggetto) senza che nessuno abbia mai indicato quali famiglie
esistano. È il corrispettivo non supervisionato della classificazione, perché
anche qui, alla fine, ogni esempio riceve un'etichetta. Nella classificazione,
però, le etichette arrivavano insieme agli esempi; qui le crea l'algoritmo, che
può solo dire «questo sta con quest'altro», non come si chiami il gruppo.

Il metodo più noto è **k-means**. L'algoritmo si deve a Stuart Lloyd, che lo
formulò ai Bell Labs nel 1957 e lo pubblicò nel 1982 {cite}`lloyd1982least`,
mentre il nome «$k$-means» compare in un lavoro di James MacQueen del 1967
{cite}`macqueen1967some`.

Al centro dell'algoritmo c'è il **centroide** di un gruppo: la media dei suoi
punti, calcolata coordinata per coordinata. In generale il centroide è un punto
dello spazio che non coincide con nessun dato, e nei disegni si indica con una
x. k-means ripete due operazioni finché nulla cambia più: assegna ogni punto al
centroide più vicino, poi sposta ogni centroide nella media dei punti che gli
sono stati assegnati.

```{figure} ../figures/k-means-raggruppare-senza-etichette.svg
:name: fig-kmeans-migrazione
:alt: "Tre pannelli in sequenza sulla stessa nube di punti. Nel primo i centroidi, segnati con una x, sono in posizione casuale e le assegnazioni sono sbagliate. Nel secondo i centroidi si sono spostati verso il centro dei rispettivi gruppi. Nel terzo hanno raggiunto la convergenza e i gruppi sono corretti. Una nota spiega che a ogni iterazione il centroide si sposta nella media dei punti che gli sono stati assegnati."
:width: 100%

Le due fasi di k-means, ripetute: ogni punto va al centroide più vicino, poi
ogni centroide si sposta nella media dei punti che gli sono stati assegnati.
Partendo da centroidi scelti a caso, in poche iterazioni si arriva ai gruppi.
```

Il primo pannello della {numref}`fig-kmeans-migrazione` mostra il punto debole
dell'algoritmo: le due x di partenza sono scelte a caso, e partenze diverse
possono portare a gruppi diversi.

`````{tab} Elementare

Devi raccogliere attorno a due punti di ritrovo molte persone sparse in un
parco, in modo che ciascuna vada al ritrovo più vicino. Però non sai ancora
*dove* mettere i due punti di ritrovo. k-means risolve il problema alternando
due mosse, che ripete finché la situazione non si stabilizza:

1. Metti a caso i due punti di ritrovo (il numero di ritrovi si chiama $k$, e
   qui vale due).
2. Assegna ogni persona al ritrovo più vicino: si formano due gruppi.
3. Sposta ogni ritrovo nel centro del suo gruppo, cioè nella media delle
   posizioni.
4. Ricomincia dall'assegnazione. Con i ritrovi spostati qualcuno cambierà
   gruppo, quindi si ricalcolano i centri, e così via.

C'è una ragione precisa per cui questo procedimento finisce, invece di
continuare all'infinito. Misura la scomodità complessiva: per ogni persona
prendi la distanza dal suo ritrovo, moltiplicala per sé stessa, e somma i
risultati di tutti. In questo modo una persona lasciata lontanissima pesa più
di dieci persone lasciate un po’ scomode. L'assegnazione non può far crescere
la scomodità: ognuno passa al ritrovo più vicino, quindi cammina meno di prima,
o al massimo quanto prima.

Nemmeno lo spostamento la fa crescere, perché fra tutti i punti in cui potresti
mettere un ritrovo il centro del gruppo è quello che rende minima la scomodità
del gruppo. Se il ritrovo sta in un punto qualsiasi, infatti, la scomodità è
quella che si avrebbe nel centro più un termine aggiuntivo, pari al numero di
persone del gruppo moltiplicato per il quadrato della distanza fra quel punto
e il centro; questo termine si annulla solo nel centro.

Ogni volta che qualcuno cambia ritrovo, la scomodità diminuisce davvero, e non
resta soltanto uguale: per questo una sistemazione già vista non può
ripresentarsi. Le sistemazioni possibili, per quante siano, sono in numero
finito, quindi prima o poi nessuno cambia più gruppo e i centri si fermano.

[Fermarsi, però, non garantisce di aver trovato la sistemazione più
comoda]{.pt-matita}. Garantisce soltanto che nessuno ha interesse a cambiare
ritrovo di sua iniziativa, e che ogni ritrovo sta già in mezzo ai suoi. In
compenso, ogni ripetizione richiede poco lavoro: basta confrontare ogni persona
con ogni ritrovo, e lo si può fare anche quando le persone sono milioni. Il
numero di ritrovi, $k$, devi invece deciderlo tu in anticipo.

`````

`````{tab} Superiore

Fissato un numero $k$ di cluster, k-means cerca i centroidi
$\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_k$ e l'assegnazione dei punti che
rendono minima l’**inerzia**, cioè la somma, e non la media, dei quadrati delle
distanze dei punti dai rispettivi centroidi; in scikit-learn è l'attributo
`inertia_`:

$$
\mathcal{L}(\boldsymbol{\mu}, c) = \sum_{i=1}^{m}
\bigl\lVert \mathbf{x}_i - \boldsymbol{\mu}_{c_i} \bigr\rVert^2,
$$

dove $c_i \in \{1, \dots, k\}$ è il cluster assegnato al punto $\mathbf{x}_i$ e
$C_j = \{i : c_i = j\}$ è l'insieme dei punti assegnati al cluster $j$ (la
lettera, qui, non ha niente a che vedere con la matrice di covarianza
$\mathbf{C}$ della PCA). L'algoritmo di Lloyd minimizza $\mathcal{L}$
alternando due passi di minimizzazione per blocchi di coordinate:

$$
\textbf{assegnazione:}\quad
c_i = \arg\min_{j} \lVert \mathbf{x}_i - \boldsymbol{\mu}_j \rVert^2,
\qquad
\textbf{aggiornamento:}\quad
\boldsymbol{\mu}_j = \frac{1}{|C_j|} \sum_{i \in C_j} \mathbf{x}_i .
$$

Nessuno dei due passi aumenta $\mathcal{L}$. L'assegnazione non la aumenta per
costruzione; l'aggiornamento non la aumenta perché per ogni punto $\mathbf{p}$
vale $\sum_{i\in
C_j}\lVert\mathbf{x}_i-\mathbf{p}\rVert^2 = \sum_{i\in
C_j}\lVert\mathbf{x}_i-\boldsymbol{\mu}_j\rVert^2 +
|C_j|\,\lVert\boldsymbol{\mu}_j-\mathbf{p}\rVert^2$, minimo in
$\mathbf{p}=\boldsymbol{\mu}_j$. Le assegnazioni possibili sono in numero
finito (al più $k^m$) e, se in caso di parità di distanza un punto resta nel
suo cluster, nessuna assegnazione si ripresenta. Di conseguenza [la procedura
si ferma in un numero finito di passi, in un minimo locale che dipende
dall'inizializzazione]{.pt-matita}.

Il costo è $O(m\,k\,d)$ per iterazione. In pratica le iterazioni necessarie
sono poche, ma nel caso peggiore il loro numero cresce in modo esponenziale con
$m$, anche nel piano {cite}`vattani2011kmeans`. Non si conosce un algoritmo
che trovi il minimo globale in tempo polinomiale: il problema, infatti, è
NP-difficile già con due gruppi, in dimensione arbitraria {cite}`aloise2009np`.
k-means++ offre una garanzia, che riguarda la sola inizializzazione: l'inerzia
attesa è al più $8(\ln k+2)$ volte quella ottima {cite}`arthur2007kmeanspp`.

`````

Seguiamo a mano alcune iterazioni su sei punti in due dimensioni, con $k = 2$:

$$
A(1,1),\ B(1,2),\ C(2,1),\ D(8,8),\ E(9,8),\ F(8,9).
$$

Nelle formule il centroide si indica con la lettera greca *mi* in grassetto,
$\boldsymbol{\mu}$. In statistica questa lettera indica tradizionalmente una
media, e il grassetto ricorda che non si tratta di un numero solo, ma di un
punto con tutte le sue coordinate. Le distanze fra due punti si calcolano con
il teorema di Pitagora, come sul foglio a quadretti: si eleva al quadrato la
differenza delle ascisse e quella delle ordinate, si sommano i due quadrati e
si estrae la radice.

Partiamo, di proposito, da una scelta sbagliata: i centroidi
$\boldsymbol{\mu}_1 = (1,1)$ e $\boldsymbol{\mu}_2 = (2,1)$, entrambi in mezzo
al gruppo di sinistra.

Nella prima assegnazione ogni punto va al centroide più vicino. $A$ e $B$
vanno a $\boldsymbol{\mu}_1$, mentre $C$ va a $\boldsymbol{\mu}_2$, con cui
coincide (la distanza è zero). Anche $D$, $E$ ed $F$, lontanissimi da
entrambi, vanno a $\boldsymbol{\mu}_2$, sia pure di poco. La distanza di
$D(8,8)$, ad esempio, è $\sqrt{(8-2)^2+(8-1)^2} = \sqrt{85} \approx 9{,}2$ da
$\boldsymbol{\mu}_2 = (2,1)$ e $\sqrt{(8-1)^2+(8-1)^2} = \sqrt{98} \approx
9{,}9$ da $\boldsymbol{\mu}_1 = (1,1)$; per $E$ ed $F$ i due valori sono
rispettivamente $9{,}9$ contro $10{,}6$ e $10{,}0$ contro $10{,}6$. I gruppi
sono quindi $\{A, B\}$ attorno a $\boldsymbol{\mu}_1$ e $\{C, D, E, F\}$
attorno a $\boldsymbol{\mu}_2$.

Nel primo aggiornamento i centri si ricalcolano come medie dei punti assegnati:

$$
\boldsymbol{\mu}_1 = \Bigl(\tfrac{1+1}{2}, \tfrac{1+2}{2}\Bigr) = (1;\ 1{,}5),
\qquad
\boldsymbol{\mu}_2 = \Bigl(\tfrac{2+8+9+8}{4}, \tfrac{1+8+8+9}{4}\Bigr)
= (6{,}75;\ 6{,}5).
$$

Nella seconda assegnazione il punto $C(2,1)$ dista $\sqrt{1{,}25} \approx
1{,}12$ da $\boldsymbol{\mu}_1 = (1;\,1{,}5)$ e ben $\approx 7{,}3$ da
$\boldsymbol{\mu}_2 = (6{,}75;\,6{,}5)$: cambia quindi gruppo e si unisce ad
$A$ e $B$. I punti $D, E, F$ restano con $\boldsymbol{\mu}_2$, e ora i gruppi
sono $\{A, B, C\}$ e $\{D, E, F\}$, cioè i due gruppi «veri».

Il secondo aggiornamento dà
$\boldsymbol{\mu}_1 = (\tfrac{4}{3}; \tfrac{4}{3}) \approx (1{,}33; 1{,}33)$ e
$\boldsymbol{\mu}_2 = (\tfrac{25}{3}; \tfrac{25}{3}) \approx (8{,}33; 8{,}33)$.
Alla terza iterazione nessun punto cambia più gruppo, e l'algoritmo ha
raggiunto la convergenza. In definitiva, la partenza sbagliata si è corretta
in due passi ({numref}`fig-kmeans-converge`): l'unico momento in cui accade
qualcosa di non ovvio è il passaggio di $C$ all'altro gruppo, e da lì in poi
nessun punto cambia più gruppo.

```{figure} ../figures/kmeans-converge.svg
:name: fig-kmeans-converge
:alt: I sei punti A, B, C, D, E, F dell'esempio su un piano, e due centroidi segnati con una x che partono tutti e due nel gruppo di sinistra. Poi si alternano due operazioni: nell'assegnazione ogni punto prende il colore del centroide più vicino, nell'aggiornamento ogni centroide si sposta nella media dei suoi punti lasciando una scia tratteggiata. Alla seconda assegnazione il punto C passa al gruppo di sinistra; dopo il secondo aggiornamento nessun punto cambia più colore e l'algoritmo si ferma.
:width: 90%

I due passi applicati ai sei punti dell'esempio: ogni punto prende il colore
del centroide più vicino, poi ogni centroide si sposta nella media dei suoi
punti. Alla seconda iterazione $C$ cambia gruppo, e da quel momento nessun
punto cambia più colore.
```

### Quante famiglie? Scegliere k

Il difetto maggiore di k-means è che il numero $k$ di gruppi va deciso prima di
cominciare. Per sceglierlo si usano soprattutto due strumenti.

`````{tab} Elementare

Il primo è il **metodo del gomito** (*elbow method*). Provi diversi valori di
$k$ e, per ciascuno, misuri quanto sono «larghe» le famiglie che ne escono. La
misura è la stessa scomodità usata per i punti di ritrovo: la somma delle
distanze di ogni punto dal proprio centro, ciascuna moltiplicata per sé
stessa. Poi riporti i risultati su un grafico, con $k$ in orizzontale e la
larghezza in verticale.

La curva scende sempre, perché più centri ci sono, più ciascuno è vicino ai
suoi punti; al limite, con un centro per ogni punto, la somma è zero. A un
certo punto, però, la curva smette di scendere ripida e prosegue quasi piatta:
il grafico fa una piega, come un braccio piegato, e quella piega è il gomito.
Il $k$ del gomito è di solito una buona scelta, perché da lì in poi aggiungere
gruppi non serve quasi più a niente. Il limite del metodo è che la piega devi
riconoscerla tu: certe curve scendono in modo regolare, senza nessun angolo, e
davanti allo stesso grafico due persone scelgono due $k$ diversi.

Il secondo strumento è la **silhouette**: la parola si legge *siluèt* e in
francese significa «profilo», e il nome viene dal fatto che misura quanto un
gruppo è ben ritagliato. Per ogni punto si calcolano due distanze medie:
quella dai compagni del suo gruppo e quella dai membri del gruppo più vicino
fra gli altri. Poi si sottrae la prima dalla seconda e si divide il risultato
per la maggiore delle due, così che il valore finale stia sempre fra $-1$ e
$+1$.

Un valore vicino a $+1$ indica che il punto è molto più vicino ai suoi
compagni che agli altri, ed è quindi ben collocato; un valore attorno a zero,
che il punto sta sul confine fra due gruppi; un valore negativo, che in media
il punto è più vicino al gruppo accanto che al proprio, e probabilmente è
finito nel gruppo sbagliato. La media su tutti i punti dice quanto è «pulita»
la suddivisione, e si sceglie il $k$ che la rende più alta. [I due grafici si
leggono in versi opposti]{.pt-matita}: nel metodo del gomito la larghezza
scende sempre, e si cerca la piega; della silhouette si cerca il massimo.

`````

`````{tab} Superiore

Il metodo del gomito studia l’inerzia $\mathcal{L}(k)$ in funzione di $k$ e
cerca il punto oltre il quale il rendimento diventa decrescente (il punto di
massima curvatura): è un criterio utile ma soggettivo. La silhouette rende
la scelta quantitativa. Per il punto $i$, detta $a_i$ la distanza media dai
punti del suo cluster e $b_i$ la più piccola fra le distanze medie dai punti
degli altri cluster, si definisce

$$
s_i = \frac{b_i - a_i}{\max(a_i, b_i)} \in [-1, 1],
$$

dove $s_i \to 1$ indica un punto ben separato, $s_i \approx 0$ un punto al
confine e $s_i < 0$ un punto probabilmente mal assegnato. Per una scelta più
oggettiva, [il coefficiente medio $\bar{s}$ si massimizza su $k$]{.pt-matita}.

`````

I limiti di $k$-means non si esauriscono nella scelta di $k$. L'algoritmo
minimizza i quadrati delle distanze da un centro, e questo lo porta a
presupporre gruppi compatti, di forma sferica e di grandezza simile. Le regioni
in cui i centroidi si dividono lo spazio sono poliedri convessi separati da
iperpiani (in due dimensioni, gli assi dei segmenti che uniscono due
centroidi), per cui le forme allungate o concentriche vengono tagliate di
traverso.

L'obiettivo, inoltre, non è convesso: l'algoritmo si ferma in un
{doc}`minimo locale </Matematica/analisi-ottimizzazione>`, cioè in una
configurazione che nessun piccolo spostamento migliora ma che può non essere la
migliore possibile, e il minimo raggiunto dipende dall'inizializzazione. Il
rimedio standard è **k-means++** {cite}`arthur2007kmeanspp`, che estrae ancora
a caso i centroidi iniziali, ma con probabilità proporzionale al quadrato della
distanza dal centroide più vicino fra quelli già scelti, in modo che partano
lontani fra loro. È l'inizializzazione predefinita di scikit-learn.

Il secondo rimedio consiste nel ripetere l'algoritmo da più partenze e tenere
la soluzione con la somma più bassa dei quadrati delle distanze. Le ripetizioni
vanno richieste esplicitamente (in scikit-learn con `n_init`), perché con
k-means++ il valore predefinito prevede una partenza sola.

## DBSCAN: seguire la densità, non i centri

Quando i gruppi non sono compatti e tondeggianti, ma hanno la forma di
serpenti, anelli o spirali, serve un'idea diversa da «un centro e tutto ciò che
gli sta attorno». **DBSCAN** (Ester, Kriegel, Sander e Xu, 1996)
{cite}`ester1996density` cambia punto di vista: per DBSCAN un cluster è una
**regione densa** di punti, e le regioni dense sono separate da zone quasi
vuote.

`````{tab} Elementare

Di notte, dall'aereo, le luci di una città si vedono benissimo. Per riconoscere
i quartieri non ti servono dei «centri»: li vedi come zone fitte di luci,
separate dal buio. Un lampione isolato in campagna resta un puntino sperduto.

DBSCAN ragiona nello stesso modo, e dipende da due scelte: un raggio di
vicinato (quanto devono essere vicini due punti per dirsi «vicini») e un
numero minimo di vicini perché una zona conti come densa. Con queste due
scelte, l'algoritmo parte da un punto in una zona affollata e fa crescere il
cluster estendendolo ai vicini, poi ai vicini dei vicini, finché la densità
resta alta. Quando i punti si diradano, il cluster finisce.

Proprio sul margine c'è un caso intermedio: un lampione con pochi vicini,
troppo pochi perché il quartiere possa crescere a partire da lui, ma che si
trova a un passo da un lampione che ne ha tanti. Questo lampione entra
comunque nel quartiere, e ne segna il bordo.

Rispetto a k-means, DBSCAN ha diversi vantaggi. Il primo è che [non devi dire
quanti gruppi cerchi (li scopre lui, contando le zone dense)]{.pt-matita}. Il
secondo è che i punti isolati, quelli in mezzo al buio, non vengono forzati
dentro nessun gruppo: DBSCAN li classifica come rumore. Poiché segue la forma
della densità, infine, riconosce famiglie di qualunque sagoma, anche due lune
intrecciate, su cui k-means fallisce ({numref}`fig-clustering-metodi`).

Il limite sta tutto in queste due scelte. Il raggio si sceglie una volta sola e
vale per l'intera fotografia: se nella stessa immagine ci sono una metropoli
fittissima e un paese di poche case, non esiste un valore adatto a entrambi.
Con un raggio abbastanza stretto da tenere distinti i quartieri della
metropoli, il paese non risulta mai abbastanza fitto e finisce tutto nel
rumore; con un raggio abbastanza largo da vedere il paese, la metropoli diventa
una macchia sola.

Per scegliere il raggio si fissa prima il numero minimo di vicini, ad esempio
cinque, e poi si misura, lampione per lampione, la distanza dal suo quinto
vicino. Ordinate dalla più piccola alla più grande, queste distanze a un certo
punto fanno un salto: lì passa il confine fra le zone fitte e quelle rade, ed è
lì che conviene fissare il raggio.

`````

`````{tab} Superiore

DBSCAN dipende da due parametri, il raggio $\varepsilon$ e la soglia
$\mathrm{minPts}$. Un punto si dice **core** se nel suo intorno di raggio
$\varepsilon$ cadono almeno $\mathrm{minPts}$ punti, compreso il punto stesso.
Un cluster è un insieme massimale di punti *connessi per densità*: due punti
core appartengono allo stesso cluster se sono collegati da una catena di punti
core consecutivi a distanza $\le \varepsilon$. I punti non core che cadono
nell'intorno di un punto core si dicono di **bordo** e vengono aggregati al
suo cluster; tutti gli altri sono rumore, e non appartengono ad alcun cluster.

[Il numero di cluster $k$, quindi, non è un parametro, ma emerge dai
dati]{.pt-matita}. La scelta di $\varepsilon$, in compenso, è delicata. Una
regola pratica consiste nell'ordinare le distanze di ogni punto dal suo
$\mathrm{minPts}$-esimo vicino, rappresentarle in un grafico e cercarne il
gomito.

DBSCAN, inoltre, funziona male quando i cluster hanno densità molto diverse
fra loro, perché un unico $\varepsilon$ non può adattarsi a tutte. La
soluzione standard è HDBSCAN {cite}`campello2013density`, disponibile in
scikit-learn dalla versione 1.3: considera tutti i raggi insieme, costruisce la
gerarchia dei cluster al variare della densità e conserva i più persistenti.
Un dettaglio, infine, rende il risultato dipendente dall'ordine dei dati: un
punto di bordo raggiungibile da due cluster finisce in quello visitato per
primo.

`````

```{figure} ../figures/dbscan-clustering-gerarchico.svg
:name: fig-dbscan-dendrogramma
:alt: "A sinistra DBSCAN su due cluster di forma irregolare: i punti sono distinti in core, che hanno abbastanza vicini, border, che stanno ai margini di un cluster, e rumore, isolati e non assegnati a nessun gruppo. A destra un dendrogramma del clustering gerarchico, con una linea di taglio orizzontale che determina quanti gruppi si ottengono."
:width: 100%

Due metodi che non richiedono di fissare in anticipo il numero di gruppi. A
sinistra DBSCAN, con i punti nel folto del gruppo (*core*), quelli sul bordo
(*border*) e quelli che restano fuori da tutto, che formano il rumore. A destra
l'albero delle parentele del metodo gerarchico, in cui il numero di gruppi
dipende dall'altezza a cui lo si taglia.
```

La categoria «rumore» che compare nella {numref}`fig-dbscan-dendrogramma` è la
differenza pratica più importante rispetto a k-means. In k-means ogni punto
finisce per forza in un gruppo, anche un punto isolato in mezzo al nulla, che
sposta il centroide verso di sé; in DBSCAN, invece, un punto può restare fuori,
e i cluster non vengono deformati dai punti che non vi appartengono.

```{figure} ../figures/clustering-metodi.svg
:name: fig-clustering-metodi
:alt: Confronto su dati a due lune intrecciate. A sinistra k-means separa i punti con un confine rettilineo verticale che taglia a metà entrambe le lune, colorandole in modo misto e scorretto; due centroidi sono segnati con una X. A destra DBSCAN colora ciascuna luna in modo uniforme e corretto (una teal, una terracotta) seguendo la densità, e marca due punti isolati come rumore in grigio.
:width: 100%

Il confronto su due lune intrecciate. A sinistra k-means, che cerca cluster
sferici attorno a due centroidi, taglia le lune con un confine rettilineo e
sbaglia il raggruppamento. A destra DBSCAN segue la densità, ricostruisce le
due forme curve e isola il rumore.
```

Il confronto della {numref}`fig-clustering-metodi` non indica un vincitore
assoluto. k-means è veloce, gestisce anche milioni di punti e funziona bene
quando i gruppi sono compatti e tondeggianti; DBSCAN dà il meglio con forme
irregolari e in presenza di rumore, ma va in difficoltà quando le densità sono
disomogenee.

Fra i due metodi c'è poi un'asimmetria che emerge dopo, quando il
raggruppamento va usato su dati nuovi. k-means produce i suoi $k$ centroidi, e
un punto che arriva in seguito si colloca confrontandolo con essi; DBSCAN non
produce nulla di simile, perché l'appartenenza di un punto dipende da quanti
vicini ha, e per contarli servono i dati di partenza.

In scikit-learn la differenza si vede nell'interfaccia: `KMeans` ha un metodo
`predict`, mentre `DBSCAN` ha soltanto `fit_predict`. Per collocare un punto
nuovo, quindi, si addestra un classificatore basato sulla vicinanza (un
$k$-NN) sui soli punti core, quelli nel folto di un gruppo, usando come
etichetta il cluster che hanno ricevuto {cite}`geron2022hands`.

Una terza via, utile quando si vuole *esplorare* la struttura dei dati a
diversi livelli di dettaglio, è il **clustering gerarchico**. Invece di fissare
i gruppi in un colpo solo, costruisce un albero di fusioni progressive:
all'inizio ogni punto è un cluster a sé, e poi si fondono via via i cluster più
vicini. L'albero risultante si chiama **dendrogramma**, ed è quello a destra
nella {numref}`fig-dbscan-dendrogramma`: in basso ci sono i singoli punti e,
salendo, fusioni sempre più grandi. L'altezza a cui due rami si uniscono
indica quanto erano distanti i due gruppi al momento della fusione, per cui le
fusioni facili stanno in basso e quelle forzate in alto.

Per questo l'albero si può «tagliare» a un'altezza qualunque. Un taglio in
basso conserva solo le fusioni fra gruppi vicini, e i gruppi risultano numerosi
e piccoli; un taglio in alto accetta anche le fusioni fra gruppi lontani, e i
gruppi diventano pochi e grandi. Il numero di gruppi si decide così *dopo* aver
visto la struttura, invece che prima, e nessun livello è giusto in assoluto:
dipende dalla domanda che si pone ai dati.

Per decidere quali gruppi fondere bisogna stabilire quanto distano, e quando i
gruppi contengono molti punti la risposta non è unica. La regola che la fissa
si chiama **criterio di collegamento** (*linkage*); i criteri più usati sono
quattro: *single*, *complete*, *average* e *Ward*.

`````{tab} Elementare

Il dendrogramma è un albero genealogico letto al contrario, che va dai singoli
individui alle famiglie, ai ceppi, alle popolazioni. Per costruirlo bisogna
decidere, a ogni passo, quali sono le due famiglie più vicine, e quando le
famiglie contano molte persone la domanda ha più di una risposta. Prendi due
comitive in gita: quanto distano fra loro? Dipende da quali persone guardi.

- **single** («legame singolo»): conta la distanza fra i due membri più
  vicini, uno per comitiva, e due gruppi sono vicini se anche solo due persone
  si sfiorano. Segue bene le forme allungate (un serpente di persone resta un
  serpente), ma soffre di *concatenamento*: basta una fila di passanti sparsi a
  fare da ponte perché due comitive lontanissime vengano considerate una sola;
- **complete** («legame completo»): conta la distanza fra i due membri più
  lontani, e due gruppi si fondono solo se *tutti quanti* stanno vicini. Ne
  escono gruppi compatti e di grandezza simile, e le forme allungate vengono
  spezzate;
- **average**: conta la media delle distanze fra tutte le coppie formate da
  una persona per comitiva, ed è un compromesso fra i due criteri precedenti;
- **Ward**: fonde le due comitive che, una volta unite, restano le più
  raccolte, quelle che fanno crescere di meno lo sparpagliamento attorno al
  centro. Misura la stessa cosa di k-means, e come k-means preferisce gruppi
  tondi e della stessa grandezza.

Per sapere chi è vicino a chi servono le distanze fra tutte le coppie di
persone: con mille persone le coppie sono circa mezzo milione, con un milione
di persone circa cinquecento miliardi. Per questo, quando i dati sono molti, si
torna a k-means.

`````

`````{tab} Superiore

Siano $A$ e $B$ due gruppi e $d$ la distanza fra due punti. I quattro criteri
si definiscono così:

- **single**: $d(A,B) = \min_{\mathbf{a}\in A,\,\mathbf{b}\in B}
  d(\mathbf{a},\mathbf{b})$, la distanza della coppia più vicina. Segue le
  forme allungate, ma soffre di *concatenamento*: una catena di punti,
  ciascuno vicino al successivo, basta a fondere due gruppi lontani;
- **complete**: $d(A,B) = \max_{\mathbf{a}\in A,\,\mathbf{b}\in B}
  d(\mathbf{a},\mathbf{b})$, la distanza della coppia più lontana. Produce
  gruppi compatti e di diametro simile, e spezza le forme allungate;
- **average**: la media di $d(\mathbf{a},\mathbf{b})$ sulle $|A|\,|B|$ coppie,
  che rappresenta un compromesso fra i due criteri precedenti;
- **Ward**: fonde la coppia di gruppi che fa crescere di meno la somma dei
  quadrati delle distanze dai centroidi, cioè l'inerzia di $k$-means. L'aumento
  vale
  $\frac{|A|\,|B|}{|A|+|B|}\lVert\boldsymbol{\mu}_A-\boldsymbol{\mu}_B\rVert^2$,
  dove $\boldsymbol{\mu}_A$ e $\boldsymbol{\mu}_B$ sono i centroidi dei due
  gruppi. È il criterio predefinito di scikit-learn e, come $k$-means,
  preferisce gruppi sferici e di grandezza simile.

Il costo è almeno quadratico nel numero di punti, perché servono le distanze
fra tutte le $m(m-1)/2$ coppie. La versione ingenua, che a ogni fusione cerca
la coppia più vicina fra tutte, ha costo cubico; il legame singolo, invece, si
calcola in tempo quadratico e con memoria lineare {cite}`sibson1973slink`.

`````

In pratica, `single` è adatto quando ti aspetti strutture allungate, a forma
di filo, mentre `Ward` è un punto di partenza ragionevole in tutti gli altri
casi.

## Misture gaussiane: dal gruppo alla distribuzione

k-means, DBSCAN e il clustering gerarchico assegnano ogni punto a un gruppo
(DBSCAN lascia fuori il rumore), ma non dicono con quanta sicurezza lo fanno.
Una mistura gaussiana, invece, assegna a ogni punto una probabilità per
ciascun gruppo, e di ogni gruppo impara, oltre al centro, anche la forma,
descritta dalla matrice di covarianza.

`````{tab} Elementare

Due comitive fanno merenda nello stesso prato: una è allineata lungo la riva,
sotto i pioppi, l'altra è stretta in cerchio attorno alla griglia. Un metodo
che dei gruppi conosce soltanto il centro, come k-means, presuppone che siano
tondi e della stessa grandezza, e assegna l'ultimo della fila alla comitiva
della griglia, il cui centro gli è più vicino.

Sopra ogni comitiva si può disegnare una campana, alta dove la gente è fitta e
bassa dove si dirada: allungata sopra la riva, tonda attorno alla griglia. È la
curva di Carl Friedrich Gauss, la stessa che descrive l'altezza delle persone e
gli errori di misura. Due campane, una per comitiva, formano una **mistura
gaussiana**. Così di ogni gruppo si imparano il centro e anche la forma, cioè
quanto si allarga e in quale direzione, e l'ultimo della fila resta con i suoi
compagni.

Chi siede a metà strada fra le due comitive non riceve un'assegnazione netta ma
una risposta divisa, come nove decimi alla fila e un decimo alla griglia; chi
siede nel folto di una comitiva riceve una risposta quasi tutta da una parte.
In mezzo al prato l'incertezza esiste davvero, e una risposta divisa la
dichiara, senza nasconderla dietro un'etichetta che finge una sicurezza
inesistente.

Dietro le campane c'è un racconto di come il prato si è riempito, che un metodo
capace soltanto di raggruppare non possiede. Ognuno è arrivato in due tempi.
Prima ha scelto la comitiva, come in un sorteggio: quella che raccoglie sette
persone su dieci viene scelta sette volte su dieci. Poi si è seduto, il più
delle volte vicino ai suoi, di rado in disparte. Imparare vuol dire trovare le
campane e le frequenze del sorteggio che rendono più plausibile il prato che
hai davanti. Chi è disteso in mezzo al campo da calcio, dove nessuna campana
prevedeva qualcuno, è un'anomalia.

Come si trovano le campane? Con un ragionamento circolare, percorso più volte.
Se sai a quale comitiva appartiene ogni persona, il centro e la forma di una
comitiva si calcolano con una media; se conosci centro e forma, stabilire a
quale comitiva appartiene una persona è un semplice confronto. Non conosci né
l'una né l'altra cosa, quindi parti da un'ipotesi a caso e alterni i due
calcoli. Nelle medie nessuno viene attribuito tutto a una parte sola: chi
appartiene per nove decimi alla fila pesa nove volte di più nel centro della
fila che in quello del cerchio.

[Ogni giro spiega il prato non peggio del giro prima]{.pt-matita}, e quasi
sempre un po’ meglio; quando la spiegazione smette di migliorare, ci si ferma.
Il punto in cui ci si ferma dipende da quello da cui si è partiti, quindi si
riprova da più partenze. Questo procedimento si chiama **algoritmo EM**, dalle
iniziali inglesi dei suoi due passi: il primo (*expectation*) stabilisce a chi
appartiene ognuno, date le forme; il secondo (*maximization*) ricalcola centri
e forme, date le attribuzioni.

Nulla impedisce a una campana di stringersi attorno a una persona sola, seduta
in disparte, e a volte succede. Quella persona viene descritta alla
perfezione, e il racconto sembra il migliore di tutti, ma di una comitiva non
si è imparato niente. Per questo alle campane si impone una larghezza minima.

`````

`````{tab} Superiore

Un **modello di mistura gaussiana** (*Gaussian Mixture Model*, GMM) è un
modello generativo: assume che ogni punto sia stato prodotto scegliendo prima
una componente e poi campionando dalla gaussiana corrispondente. La densità è

$$
p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k \,
\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k),
\qquad \pi_k \geq 0, \;\; \sum_k \pi_k = 1,
$$

dove $\pi_k$ sono i pesi di mistura, $\boldsymbol{\mu}_k$ le medie e
$\boldsymbol{\Sigma}_k$ le covarianze, che k-means non possiede. Il parametro
$\theta = \{\pi_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k\}$ si stima per
massima verosimiglianza, massimizzando

$$
\log p(\mathbf{X} \mid \theta) = \sum_{i=1}^{m} \log \sum_{k=1}^{K} \pi_k\,
\mathcal{N}(\mathbf{x}^{(i)} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k).
$$

Il logaritmo di una somma non si scompone, per cui annullando il gradiente non
si ottiene una soluzione in forma chiusa. Il rimedio consiste nell'introdurre
una **variabile latente** $z^{(i)} \in \{1,\dots,K\}$, che indica quale
componente ha generato il punto. Se le $z^{(i)}$ fossero note, infatti, la
stima sarebbe immediata.

L'algoritmo EM (*Expectation-Maximization*), formalizzato da Dempster, Laird e
Rubin nel 1977 {cite}`dempster1977maximum`, alterna due passi.

**Passo E** (*expectation*): a parametri fissati, calcola le
**responsabilità**, cioè la probabilità a posteriori di ciascuna componente
per ciascun punto,

$$
\gamma_{ik} = p(z^{(i)} = k \mid \mathbf{x}^{(i)}) =
\frac{\pi_k \, \mathcal{N}(\mathbf{x}^{(i)} \mid \boldsymbol{\mu}_k,
\boldsymbol{\Sigma}_k)}
{\sum_{j} \pi_j \, \mathcal{N}(\mathbf{x}^{(i)} \mid \boldsymbol{\mu}_j,
\boldsymbol{\Sigma}_j)} .
$$

**Passo M** (*maximization*): a responsabilità fissate, ristima i parametri
con medie pesate, in cui il peso di ogni punto è la sua responsabilità e
$m_k = \sum_i \gamma_{ik}$ è la massa della componente:

$$
\boldsymbol{\mu}_k = \frac{1}{m_k}\sum_i \gamma_{ik}\,\mathbf{x}^{(i)},
\qquad
\boldsymbol{\Sigma}_k = \frac{1}{m_k}\sum_i \gamma_{ik}
(\mathbf{x}^{(i)} - \boldsymbol{\mu}_k)(\mathbf{x}^{(i)} -
\boldsymbol{\mu}_k)^\top,
\qquad
\pi_k = \frac{m_k}{m}.
$$

[La proprietà che rende EM un algoritmo e non un'euristica è la
monotonia]{.pt-matita}, e la dimostrazione è breve. Per qualunque
distribuzione $q$ sulle $z^{(i)}$ vale

$$
\begin{gathered}
\log p(\mathbf{X}\mid\theta) = \mathcal{E}(q,\theta)
+ \sum_{i}\mathrm{KL}\bigl(q(z^{(i)})\,\Vert\,p(z^{(i)}\mid\mathbf{x}^{(i)},\theta)\bigr),
\\[4pt]
\mathcal{E}(q,\theta) = \sum_i \mathbb{E}_{q}\bigl[\log p(\mathbf{x}^{(i)}, z^{(i)}\mid\theta) - \log q(z^{(i)})\bigr],
\end{gathered}
$$

e, poiché la KL non è mai negativa, $\mathcal{E}$ è un limite inferiore della
log-verosimiglianza. Il passo E sceglie come $q$ la distribuzione a
posteriori, cioè le responsabilità $\gamma_{ik}$: la KL si annulla, e il
limite inferiore coincide con la verosimiglianza nel $\theta$ corrente. Il
passo M massimizza $\mathcal{E}$ rispetto a $\theta$, e quindi
$\log p(\mathbf{X}\mid\theta_{\text{nuovo}}) \ge
\mathcal{E}(q,\theta_{\text{nuovo}}) \ge \mathcal{E}(q,\theta_{\text{vecchio}})
= \log p(\mathbf{X}\mid\theta_{\text{vecchio}})$.

La monotonia non garantisce l'ottimo globale e nemmeno un massimo
locale: il punto a cui si arriva è in generale soltanto un punto stazionario.
La verosimiglianza è multimodale, e da inizializzazioni diverse si arriva a
soluzioni diverse. Per questo di solito si inizializza con k-means e si
riparte più volte; in scikit-learn le ripartenze vanno richieste con
`n_init`, il cui valore predefinito è $1$.

Con una covarianza propria per ogni componente (piena, diagonale o sferica),
però, l'ottimo globale non è nemmeno un obiettivo sensato, perché la
verosimiglianza è illimitata superiormente. Basta infatti che una componente
si stringa attorno a un singolo punto, con la covarianza che tende a zero,
mentre le altre continuano a spiegare tutti gli altri punti. La densità in
quel punto tende allora a $+\infty$, e con essa la verosimiglianza, anche se
il modello non ha imparato niente. Con una covarianza condivisa fra le
componenti (`covariance_type="tied"`) questo non accade, perché restringerla
penalizzerebbe tutti i punti.

Quel massimo è una **degenerazione**, e va impedita. Per questo le
implementazioni aggiungono una piccola quantità alla diagonale delle
covarianze, che mantiene le componenti abbastanza larghe da non collassare: in
scikit-learn è il parametro `reg_covar`, con valore predefinito $10^{-6}$.

Il modello si presta a due letture. Nella prima, k-means risulta il caso
limite di EM su una mistura con covarianze $\sigma^2\mathbf{I}$ e
$\sigma^2 \to 0$, in cui le responsabilità si riducono a 0 e 1. L'assegnazione
netta è quindi la versione degenere di quella morbida, e la preferenza di
k-means per i gruppi sferici è scritta in quella $\mathbf{I}$. Nella seconda
lettura, poiché è generativo, un GMM fornisce una densità, e quindi serve anche
a ciò che il clustering non fa: segnalare i punti improbabili. È uno dei
rilevatori di anomalie di riferimento, e {doc}`Quando i dati cambiano
<dati-che-cambiano>` ci tornerà sopra.

Poiché il modello ha una verosimiglianza, il numero di componenti si può
scegliere con un criterio di informazione invece che a occhio. **BIC** e
**AIC** sommano a $-2$ volte la log-verosimiglianza una penalità sul numero di
parametri: $\lvert\theta\rvert\log m$ per il BIC e $2\lvert\theta\rvert$ per
l'AIC, dove $\lvert\theta\rvert$ è il numero di parametri liberi. Si sceglie
il $K$ che li minimizza. Il primo termine premia il modello che spiega bene i
dati: è la log-verosimiglianza cambiata di segno, quindi minimizzarlo equivale
a massimizzare la verosimiglianza. Il secondo penalizza i parametri usati per
ottenere quel risultato. È la convenzione adottata da `GaussianMixture.bic`.
Per scegliere il numero di componenti, un criterio di informazione è più
difendibile del gomito o della silhouette, che sono diagnostiche geometriche
prive di un modello sottostante.

`````

L'algoritmo EM ricompare in altri capitoli, sempre con lo stesso schema:
*quando la variabile che renderebbe facile la stima non si osserva, la si
stima a parametri fissati, poi si aggiornano i parametri tenendo fissata
quella stima, e si alternano i due passi*.

Lo si ritrova in tre casi. Il primo è il capitolo {doc}`Speech Recognition
</SpeechRecognition/overview>`: i sistemi che per trent'anni hanno trascritto
il parlato usavano misture gaussiane come queste, e le addestravano con EM. Il
secondo è la sezione {doc}`Oltre il BPE
</NaturalLanguageProcessing/oltre-il-bpe>`, in cui la tokenizzazione *unigram*
sceglie i pezzi in cui suddividere le parole senza sapere in anticipo come
vadano suddivise, e anche lì il procedimento alla base è EM.

Il terzo caso sono i modelli latenti. Il {doc}`capitolo che li tratta
</ModelliLatenti/overview>` riprende la mistura gaussiana come il caso più
semplice di un modello che spiega i dati con una causa non osservata, e la
sezione su {doc}`ELBO e riparametrizzazione
</ModelliLatenti/il-salto-probabilistico>` sostituisce il passo che stima la
variabile nascosta con una rete che impara a farlo.

## In pratica, con scikit-learn

Come per l'apprendimento supervisionato, in scikit-learn ogni tecnica richiede
poche righe e usa la consueta interfaccia `fit`, che qui diventa spesso
`fit_transform` per i metodi che trasformano i dati, o `fit_predict` per
quelli che assegnano etichette di cluster:

```python
from sklearn.cluster import KMeans, DBSCAN
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# Tre gruppi in cinque dimensioni, i dati su cui gira tutto il blocco
X, _ = make_blobs(n_samples=300, n_features=5, centers=3, random_state=0)

# Standardizzare prima: PCA e le distanze sono sensibili alla scala
X_std = StandardScaler().fit_transform(X)

# --- Riduzione della dimensionalità ---
pca = PCA(n_components=2)          # tieni le prime 2 componenti
Z = pca.fit_transform(X_std)      # dati proiettati: (m, 2)
print(pca.explained_variance_ratio_)  # varianza spiegata da ogni componente

# Visualizzazione non lineare (solo per guardare, non per misurare)
Z_tsne = TSNE(n_components=2, perplexity=30).fit_transform(X_std)

# --- Clustering ---
km = KMeans(n_clusters=3, init="k-means++", n_init=10)
etichette_km = km.fit_predict(X_std)   # un intero per punto: 0, 1, 2

db = DBSCAN(eps=0.5, min_samples=5)
etichette_db = db.fit_predict(X_std)   # -1 marca il rumore
```

```text
[0.55173949 0.37539761]
```

Le prime due componenti raccolgono il $55\%$ e il $38\%$ della dispersione, il
$93\%$ in tutto. La ragione è geometrica: tre punti stanno sempre su un piano,
quindi due direzioni bastano a contenere i tre centri dei gruppi, e le altre
tre dimensioni portano soltanto la dispersione interna ai gruppi. In generale,
il numero di componenti da tenere si decide fissando la quota di varianza da
conservare (`PCA(n_components=0.95)` sceglie da sé quante ne servono per il
$95\%$), oppure cercando il gomito nella curva delle quote.

Nell'uso pratico contano soprattutto due dettagli. Il primo è la
standardizzazione prima di una PCA o di un clustering basato sulle distanze. Va
fatta quando le feature hanno unità o scale diverse, come una lunghezza in
metri accanto a una in centimetri: senza standardizzazione, la feature con la
scala numerica più ampia domina il calcolo. Quando invece le feature sono
omogenee, come i pixel di un'immagine, la loro varianza relativa è già
un'informazione, e standardizzare la cancellerebbe.

Il secondo dettaglio riguarda le etichette restituite dal clustering, che sono
arbitrarie. Il «cluster 0» di k-means, ad esempio, non ha alcun significato
intrinseco ed è soltanto un nome: due esecuzioni possono scambiarsi i numeri
dei gruppi senza che il raggruppamento sia cambiato.

La differenza fra la risposta netta di k-means («sei del gruppo 1») e quella
sfumata della mistura («sei del gruppo 1 al $70\%$») ha conseguenze pratiche, e
si vede bene su due gruppi allungati e vicini, il caso in cui il solo
centro non basta a descrivere un gruppo.

Nell'esperimento le due nuvole di punti sono generate artificialmente, quindi
il gruppo di ogni punto è noto. L'algoritmo non vede queste etichette: servono
solo alla fine, come le soluzioni in fondo a un eserciziario, per contare
quanti punti sono stati assegnati al gruppo giusto. Una misura di questo tipo
si chiama indice esterno, e {doc}`Valutare un raggruppamento
<valutare-un-raggruppamento>` ne spiega le ragioni e i limiti: con due gruppi
basta la quota di accordo a meno di uno scambio dei nomi, con più gruppi si usa
l'ARI.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(1)
# due nuvole allungate nella stessa direzione, vicine fra loro
forma = [[4.0, 0.0], [0.0, 0.15]]
X = np.vstack([rng.multivariate_normal([0.0, 0.0], forma, 300),
               rng.multivariate_normal([1.0, 2.2], forma, 300)])
vero = np.r_[np.zeros(300), np.ones(300)]

def concordanza(a, b):
    """Quota di punti d'accordo, a meno di uno scambio dei nomi dei cluster."""
    return max((a == b).mean(), (a != b).mean())

km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
gm = GaussianMixture(n_components=2, covariance_type="full",
                     random_state=0).fit(X)

print(f"k-means           : {concordanza(km, vero):.3f}")
print(f"mistura gaussiana : {concordanza(gm.predict(X), vero):.3f}")

# l'assegnazione morbida: quanto ogni punto appartiene a ciascun gruppo
incerti = (gm.predict_proba(X).max(axis=1) < 0.9).sum()
print(f"punti su cui il modello resta incerto: {incerti} su {len(X)}")

# quanti gruppi? con una verosimiglianza sotto, lo dice il BIC
for k in range(1, 6):
    bic = GaussianMixture(n_components=k, covariance_type="full",
                          random_state=0).fit(X).bic(X)
    print(f"  k={k}  BIC={bic:9.1f}")
```

```text
k-means           : 0.663
mistura gaussiana : 0.997
punti su cui il modello resta incerto: 5 su 600
  k=1  BIC=   4431.2
  k=2  BIC=   3971.9
  k=3  BIC=   4008.9
  k=4  BIC=   4039.6
  k=5  BIC=   4078.2
```

I primi due numeri stampati sono la quota di punti assegnati al gruppo giusto.
Il valore $1$ corrisponde a un raggruppamento perfetto, mentre $0{,}5$ è il
risultato di chi assegna i punti a caso, perché con due gruppi un'assegnazione
casuale ne indovina metà.

k-means si ferma a $0{,}663$, poco sopra l'assegnazione casuale: le due
nuvole sono allungate, e la frontiera a metà strada fra i due centri le taglia
di traverso. La mistura arriva invece a $0{,}997$, perché [ha imparato che i
gruppi sono larghi in una direzione e stretti nell'altra]{.pt-matita}. Restano
cinque punti su seicento per i quali il modello non supera una probabilità del
90%: sono quelli che stanno in mezzo, dove l'incertezza è reale.

Quanto al BIC (*Bayesian Information Criterion*), è definito come
$-2\log L + \lvert\theta\rvert\log m$, dove $L$ è la verosimiglianza dei dati,
$\lvert\theta\rvert$ il numero di parametri e $m$ il numero di esempi. Il primo
termine diminuisce quando la mistura spiega meglio i dati, il secondo cresce
con il numero di parametri. Per $k$ gaussiane in due dimensioni i parametri
sono $\lvert\theta\rvert = 6k-1$: per ciascuna gaussiana due coordinate del
centro e tre numeri per la forma, più i $k-1$ pesi liberi. Oltre il numero
giusto di gruppi, ogni gruppo in più fa crescere la penalità più di quanto
migliori la verosimiglianza: il BIC traduce così in una penalità il principio
del rasoio di Occam.

Il BIC va minimizzato, e in questo esperimento raggiunge il minimo per $k=2$,
il numero di nuvole generate. Quando sotto il raggruppamento c'è un modello
probabilistico, il numero dei gruppi si sceglie dunque con un criterio, invece
che con un giudizio a occhio su un grafico.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Nell'apprendimento non supervisionato i dati arrivano senza la risposta
  giusta accanto, come accade alla stragrande maggioranza dei dati prodotti nel
  mondo.
  Ai dati si possono porre due domande: se si possano descrivere con meno
  colonne, e se contengano gruppi naturali.
- A parità di esempi, troppe colonne sono un problema: in uno spazio con molte
  direzioni il volume si concentra vicino ai bordi, le distanze fra i punti
  diventano quasi uguali in proporzione, e la domanda «chi somiglia a chi»
  perde senso. È la maledizione della dimensionalità.
- La PCA cerca le direzioni lungo le quali i punti sono più sparpagliati e
  scarta le altre, partendo dall'ipotesi che lo sparpagliamento sia il segnale:
  è la fotografia dello stormo scattata dal lato giusto. Serve a comprimere i
  dati, a disegnare in due dimensioni ciò che ne ha cento e a ripulire i dati
  dal rumore.
- Quando i dati sono voci mescolate, la PCA restituisce altri miscugli; l'ICA
  cerca invece la combinazione che somiglia di meno alla campana del rumore di
  fondo: quella in cui è rimasta una voce sola. Non può sapere l'ordine
  delle voci, il loro volume, né se una voce va presa dritta o capovolta; con
  voci che sono già rumore a forma di campana non separa niente, e richiede
  almeno tanti microfoni quante sono le voci.
- t-SNE e UMAP disegnano mappe molto belle, in cui i punti che si somigliavano
  finiscono vicini. Servono però a guardare, non a misurare con il righello:
  la distanza fra due isole, la loro grandezza e quanto sono fitte non vogliono
  dire quasi niente.
- k-means raggruppa i punti alternando due passi: ognuno va al punto di
  ritrovo più vicino, poi ogni ritrovo si sposta in mezzo ai suoi. Bisogna
  dirgli quanti gruppi cercare (il gomito e la silhouette aiutano a
  sceglierlo), e preferisce gruppi tondi e della stessa grandezza.
- DBSCAN guarda invece le zone fitte, come le luci di una città viste
  dall'aereo: scopre da sé quanti gruppi ci sono, riconosce gruppi di qualunque
  sagoma e lascia fuori i punti isolati. In cambio non fornisce una regola per
  collocare un punto che arriva dopo: per stabilire a quale gruppo appartiene
  servono di nuovo tutti gli altri punti.
- Il clustering gerarchico costruisce un albero di fusioni, il dendrogramma, e
  il numero di gruppi si sceglie dopo, decidendo a quale altezza tagliarlo; il
  criterio di collegamento stabilisce quando due gruppi sono «vicini».
- Le misture gaussiane imparano di ogni gruppo anche la forma, non solo il
  centro, e invece di un'etichetta netta rispondono «al 90% di qua e al 10% di
  là»: sul confine l'incertezza esiste, e il modello non la nasconde. Si
  trovano con l'algoritmo EM, che parte da un'ipotesi a caso e poi alterna due
  domande, «a chi appartiene ognuno» e «com'è fatto ogni gruppo».
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'apprendimento non supervisionato opera su dati privi di etichette, che
  sono la maggioranza dei dati reali, e ne cerca la struttura nascosta.
- In dimensione alta, a parità di esempi, si manifesta la maledizione della
  dimensionalità: il volume si concentra vicino ai bordi e le distanze si
  concentrano (con coordinate indipendenti, il rapporto fra distanza massima e
  minima tende a uno). I metodi basati sulla vicinanza entrano in crisi quando
  la dimensione intrinseca dei dati è alta.
- La PCA trova le direzioni di massima varianza, cioè gli autovettori della
  matrice di covarianza, e vi proietta i dati. È lineare, ed è ottima fra le
  proiezioni lineari rispetto all'errore di ricostruzione (Eckart e Young);
  per la visualizzazione e il denoising funziona se la varianza è il segnale.
- L'ICA stima il modello $\mathbf{x} = \mathbf{A}\mathbf{s}$ con sorgenti
  indipendenti: sbianca i dati con la PCA, poi cerca la rotazione che
  massimizza la non gaussianità (valore assoluto della curtosi, negentropia;
  FastICA). Identifica $\mathbf{A}$ a meno di ordine e scala (segno compreso)
  se al più una sorgente è gaussiana, tratta i campioni come indipendenti,
  ignorandone l'ordine nel tempo, e richiede miscele istantanee.
- t-SNE e UMAP visualizzano dati ad alta dimensione preservando la vicinanza
  locale; sulle loro mappe le distanze globali, le densità e le dimensioni dei
  cluster non sono affidabili.
- k-means alterna l'assegnazione ai centroidi e il ricalcolo delle medie
  (algoritmo di Lloyd). Richiede $k$ a priori (gomito, silhouette), presuppone
  cluster convessi e sferici, si ferma in un numero finito di passi in un
  minimo locale (trovare quello globale è NP-difficile) ed è sensibile
  all'inizializzazione (k-means++, con la sua garanzia $O(\log k)$).
- DBSCAN raggruppa per densità ($\varepsilon$, $\mathrm{minPts}$): trova
  cluster di forma arbitraria, identifica il rumore e non richiede $k$, ma non
  restituisce un modello con cui assegnare un punto nuovo, perché
  l'appartenenza è una proprietà del vicinato.
- Il clustering gerarchico produce un dendrogramma che si può tagliare a
  qualunque altezza; il criterio di collegamento (single, complete, average,
  Ward) stabilisce quanto distano due gruppi, e il costo è almeno quadratico
  nel numero di punti.
- Le misture gaussiane imparano di ogni gruppo non solo il centro ma anche la
  forma (la covarianza), e assegnano una probabilità invece di un'etichetta
  netta. Si stimano con l’algoritmo EM, che alterna il calcolo delle
  responsabilità (passo E) e la ristima dei parametri (passo M), e garantisce
  che la verosimiglianza non diminuisca. k-means è il caso limite di questo
  schema, con covarianze sferiche che tendono a zero.
- Poiché si basa su un modello probabilistico, una mistura fornisce una
  densità (e quindi serve anche a rilevare le anomalie) e permette di
  scegliere il numero di componenti con BIC o AIC invece che a occhio: la
  penalità, $\lvert\theta\rvert\log m$ o $2\lvert\theta\rvert$, si somma a
  $-2\log L$, e il risultato si minimizza.
```

`````
