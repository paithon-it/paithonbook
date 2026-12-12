---
titolo_ricerca: "Naive Bayes e analisi discriminante: modelli generativi"
descrizione: "Come classificare descrivendo ogni classe invece di tracciare un
  confine: analisi discriminante, naive Bayes e i casi con pochi dati in cui
  vincono."
---
# Classificare descrivendo: analisi discriminante e naive Bayes

Se chiedi a un ornitologo come distingue una cornacchia da una gazza, non ti
risponderà indicando un confine. Ti descriverà com'è fatta una cornacchia:
grigia e nera, tozza, con la coda corta e il becco robusto. Poi ti descriverà
la gazza: bianca e nera, più snella, con una coda lunghissima che non si
confonde con nessun'altra. L'ornitologo non ha mai tracciato un confine fra le
due specie, eppure lo conosce, perché discende dalle due descrizioni che ha in
mente.

I classificatori incontrati finora, salvo il Bayes ingenuo apparso fra gli
ensemble, procedono al contrario. Si chiamano **discriminativi**
(*discriminative*) e modellano la probabilità della classe dato l'esempio,
$p(y \mid \mathbf{x})$, come la regressione logistica e l'albero, oppure
soltanto il confine, come la SVM. Sanno quindi dove finisce una classe e dove
comincia l'altra, ma non com'è fatta ciascuna.

La strada dell'ornitologo consiste invece nel descrivere ciascuna classe: si
stimano la distribuzione degli esempi dentro ogni classe, $p(\mathbf{x} \mid
y)$, e la frequenza delle classi, $p(y)$, e il confine si ricava poi con il
teorema di Bayes. I modelli che seguono questa strada si chiamano
**generativi** (*generative*). I tre membri classici della famiglia sono
l'analisi discriminante lineare, l'analisi discriminante quadratica e il naive
Bayes: hanno tutti più di cinquant'anni, e sono tutti ancora in uso. Il nome
dei primi due trae in inganno, perché l'analisi *discriminante* appartiene ai
modelli generativi.

## Due modi di rispondere alla stessa domanda

Ogni classificatore, alla fine, assegna una classe a un esempio, e molti lo
fanno stimando la probabilità di ciascuna classe. Le due famiglie differiscono
nella strada con cui arrivano a questa stima.

`````{tab} Elementare

Hai raccolto una moneta per terra: è da uno o da due euro? A occhio lo diresti
dal colore, ma qui facciamo come la macchinetta del caffè, che non guarda il
colore. Sul tavolo hai una bilancia, un calibro e un barattolo con mille
monete già riconosciute.

Puoi procedere in due modi. Nel primo versi il barattolo sul tavolo e segni
ogni moneta come un punto su un foglio, con il peso in orizzontale e il
diametro in verticale. Poi tracci la riga che separa meglio i due mucchi di
punti. A quel punto pesi e misuri la moneta nuova, e guardi da quale parte
della riga cade. Della moneta da un euro non hai imparato niente: hai imparato
soltanto dove finisce.

Nel secondo dividi le monete in due mucchi, uno per taglio (il valore
della moneta). Per il mucchio da un euro calcoli il peso medio e il diametro
medio, e di quanto le singole monete se ne scostano di solito; poi ripeti gli
stessi calcoli sul mucchio da due. Ottieni così due descrizioni, e alla moneta
nuova fai due domande: quanto sarebbe strana fra le monete da un euro, e quanto
fra quelle da due?

Strana, qui, vuol dire lontana dal centro del mucchio, con la distanza contata
in scostamenti. Se le monete da un euro pesano in media 7,5 grammi e di solito
se ne scostano di un decimo di grammo, una moneta da 8 grammi sta cinque
scostamenti più in là. La moneta va al mucchio che la trova meno strana, con
una correzione che si ricava dal barattolo: settecento delle mille monete
erano da un euro e trecento da due, e quindi, a parità di stranezza, la
consideri da un euro.

[Una descrizione permette anche di inventare]{.pt-matita}. Se estrai a caso un
peso e un diametro compatibili con la descrizione delle monete da un euro, sul
foglio compare una moneta da un euro credibile, che nel barattolo non c'era.
La riga non può farlo, perché non sa com'è fatta una moneta. Il nome
«generativo» viene da qui, e i programmi che inventano immagini e frasi fanno
la stessa cosa, con descrizioni molto più ricche.

Se un giorno nel barattolo arrivano le monete da cinquanta centesimi, ne
calcoli la media e gli scostamenti, e la terza descrizione è pronta; le prime
due restano quelle che avevi. La riga, invece, andrebbe tracciata da capo.

Anche una moneta con il bordo ammaccato, che nel calibro non entra dritta, si
può giudicare con il solo peso, perché ogni descrizione sa dire quanto pesano
le monete del suo taglio. La riga, senza il diametro, non sa dove collocarla.

Ora togli dal barattolo tutte le monete tranne venti, e di ciascuna misura
anche lo spessore, il colore del bordo e l'usura: poche monete e molte misure.
Le medie e gli scostamenti si calcolano lo stesso: ciascuno si ricava dalle
monete del proprio mucchio, tutte insieme, e in una media ogni moneta conta
poco. La riga dipende invece soprattutto dalle poche monete vicine al confine.
Con cinque misure le monete non si possono più disegnare su un foglio; il
confine c'è ancora e resta netto, ma con venti monete basta spostarne una
perché ruoti.

Poi sul tavolo arriva un gettone del luna park, oppure una moneta straniera o
un falso fatto male. Il gettone sta lontano da entrambi i centri, e tutte e due
le descrizioni lo trovano stranissimo. La riga non ha modo di dirlo: qualunque
oggetto le metti sopra cade a destra o a sinistra, e il gettone viene preso per
una moneta da due euro con la stessa sicurezza di una moneta vera.

In fondo, le due descrizioni colorano il foglio: scuro dove le monete sono
fitte, chiaro dove sono rade, e il gettone cade nel bianco. Questo modo di
colorare si chiama **stima di densità**, dove la «densità» dice quanto sono
fitte le monete, come la densità degli abitanti di una città. L'inchiostro
però sta in una sola boccetta, e chi annerisce un punto deve lasciarne chiaro
un altro. Altrimenti basterebbe annerire tutto il foglio, e ogni oggetto,
gettone compreso, sembrerebbe una moneta normale.

Con una sola boccetta, una descrizione è tanto migliore quanto più inchiostro
mette sotto le monete vere del barattolo, a patto che resti semplice: un centro
per mucchio e una forma, cioè quanto e in quale direzione il mucchio si
allarga. Il vincolo della semplicità è necessario: una descrizione che versasse
una goccia sotto ciascuna delle mille monete troverebbe normalissime le
monete del barattolo, e strana qualunque moneta nuova.

Il barattolo potrebbe anche arrivare senza cartellini, cioè senza sapere di che
taglio è ogni moneta. Il foglio si colora lo stesso, con il barattolo intero:
si cercano due macchie invece di una, e intanto si indovina a quale macchia
appartiene ogni moneta. Il gettone resta nel bianco, lontano dalle monete di
qualunque taglio.

Con due misure tutto questo funziona; con migliaia di misure, come i puntini di
una fotografia, può ingannare. Una delle ragioni è che ogni fotografia vera si
scosta dalla fotografia media in mille piccoli modi, uno per puntino. Mille
piccoli scarti sommati non si annullano mai, e danno a tutte le fotografie più
o meno la stessa distanza dal centro. Nessuna fotografia vera sta quindi al
centro, dove l'inchiostro è più scuro: stanno tutte in un anello intorno al
centro, e una fotografia di tutt'altro genere può cadere più vicino di loro
alla macchia più scura. Alcuni programmi che avevano studiato fotografie di
animali e di camion hanno giudicato più normali le fotografie di numeri
civici, mai viste prima, di quelle su cui avevano studiato.

Il metodo delle descrizioni ha però un punto debole: la descrizione che hai
scelto può essere sbagliata. Supponi di aver dato per scontato che ogni taglio
formi un solo mucchio, tondo e compatto, mentre le monete da due euro sono di
due serie, una più pesante e una più leggera, cioè due mucchietti separati. La
tua descrizione ne fa la media e mette il centro a metà strada, dove monete da
due euro non ce ne sono, e così sbagli anche monete che una riga tracciata a
occhio avrebbe messo dalla parte giusta. Chi descrive com'è fatto ogni taglio
subisce le conseguenze di ogni dettaglio descritto male, anche di quelli che
alla domanda non servivano.

`````

`````{tab} Superiore

Formalizziamo la distinzione fra classificatori discriminativi e generativi.

Un classificatore discriminativo modella direttamente la posteriore $p(y \mid
\mathbf{x})$ (regressione logistica, alberi, reti), oppure soltanto il confine
di decisione, senza probabilità (SVM, percettrone). Un classificatore
generativo modella invece la congiunta $p(\mathbf{x}, y) = p(\mathbf{x} \mid
y)\,p(y)$, prodotto della distribuzione dei dati dentro ciascuna classe e della
frequenza delle classi, e ricava la posteriore con il teorema di Bayes:

$$
p(y = k \mid \mathbf{x}) =
\frac{p(\mathbf{x} \mid y = k)\; \pi_k}
     {\sum_{j} p(\mathbf{x} \mid y = j)\; \pi_j},
\qquad \pi_k = p(y = k).
$$

Il nome «generativo» viene da una proprietà che il modello discriminativo non
possiede: disponendo di $p(\mathbf{x} \mid y)$, si possono campionare esempi
nuovi di una classe. In altri termini, [il modello non si limita a riassumere
i dati, ma sa produrne di nuovi]{.pt-matita}. Lo stesso nome spetta ai modelli
che generano immagini e testo: anch'essi apprendono una distribuzione dei dati
da cui si può campionare, spesso condizionata a un'etichetta o a un testo, ma
non tutti ne forniscono una densità calcolabile.

Modellare $p(\mathbf{x}\mid y)$ invece di $p(y \mid \mathbf{x})$ ha quattro
conseguenze pratiche:

1. si ottiene una densità, che fornisce un punteggio naturale per rilevare le
   anomalie e gli input fuori distribuzione, affidabile in poche dimensioni;
2. i parametri si stimano in forma chiusa, ciascuno da tutti i dati della
   sua classe e non congiuntamente in un'unica ottimizzazione, con un
   vantaggio sensibile quando gli esempi sono pochi rispetto alle feature;
3. le classi si stimano una alla volta e in modo indipendente, per cui
   aggiungere una classe non richiede di riaddestrare le altre; inoltre i dati
   mancanti si trattano marginalizzando anziché imputando;
4. se il modello di $p(\mathbf{x}\mid y)$ è sbagliato, l'errore incide anche
   dove non sarebbe servito modellare, perché il generativo impiega capacità
   per descrivere aspetti dei dati che non contano per la decisione.

Il punteggio della prima conseguenza poggia sulla **stima di densità** (*density
estimation*). Dato un campione $\mathbf{x}_1,\dots,\mathbf{x}_m$ estratto
i.i.d. da una distribuzione ignota $p$ sullo spazio dei dati $\mathcal{X}$, si
tratta di trovare in una famiglia $\mathcal{P}$ una densità vicina a $p$. La
vicinanza si misura di solito con la {doc}`divergenza di Kullback-Leibler
</Matematica/teoria-informazione>`. Poiché

$$
\mathrm{KL}(p\,\|\,q) = -H(p) - \mathbb{E}_{p}[\log q],
$$

dove $H(p)$ è l'entropia di $p$ (differenziale, se $p$ è una densità) e non
dipende da $q$, la migliore approssimazione nella famiglia, $p^\star =
\arg\min_{q \in \mathcal{P}} \mathrm{KL}(p\,\|\,q)$, è la $q$ che massimizza
$\mathbb{E}_p[\log q]$. Questo valore atteso è ignoto, ma il campione ne
fornisce una stima, e la stima di densità per massima verosimiglianza

$$
\hat p = \arg\max_{q \in \mathcal{P}}
\frac{1}{m}\sum_{i=1}^{m} \log q(\mathbf{x}_i)
$$

è dunque la minimizzazione empirica della KL.

Anche la scelta della famiglia è importante. In una famiglia troppo ricca il
massimo degenera: una componente di mistura che si concentra su un solo punto
manda la verosimiglianza all'infinito, come mostra la {doc}`sezione
su riduzione e clustering <riduzione-clustering>`. Senza etichette la stima di
densità è un compito non supervisionato (misture gaussiane, flussi, modelli
generativi profondi). Con le etichette, un classificatore generativo risolve
un problema di stima di densità per ciascuna classe, e la
$p(\mathbf{x}) = \sum_k \pi_k\, p(\mathbf{x}\mid y=k)$ che ne risulta è a sua
volta una densità.

In alta dimensione, però, il punteggio può ingannare: flussi, VAE e PixelCNN
addestrati su fotografie di oggetti comuni assegnano una verosimiglianza più
alta a fotografie di numeri civici mai viste {cite}`nalisnick2019do`. Le
spiegazioni proposte sono due. Secondo la prima, la regione di densità più alta
non coincide con quella in cui cadono i campioni tipici
{cite}`nalisnick2019typicality`; per la seconda, la semplicità di
un'immagine basta ad alzarne la verosimiglianza {cite}`serra2020input`. La
{doc}`sezione sugli usi della verosimiglianza esatta
</VerosimiglianzaEsatta/a-che-serve>` le mette a confronto.

`````

Il caso classico adotta la descrizione più semplice: dentro ogni classe gli
esempi seguono una gaussiana multivariata. In formula,
$p(\mathbf{x}\mid y = k) = \mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu}_k,
\boldsymbol{\Sigma}_k)$. La media $\boldsymbol{\mu}_k$ è il centro della
classe, cioè la posizione dell'esemplare tipico; la matrice di covarianza
$\boldsymbol{\Sigma}_k$ ne descrive la forma, cioè quanto e in quali direzioni
gli esempi si allontanano dal centro. Quando le etichette sono note, le due
grandezze si stimano con due medie. La prima è la media degli esempi della
classe; la seconda è la media dei prodotti degli scarti dal centro, presi una
coppia di caratteristiche alla volta (con peso e diametro: peso per peso, peso
per diametro, diametro per diametro).

Senza etichette, invece, media e covarianza vanno stimate insieme
all'appartenenza di ciascun punto, con una procedura iterativa, l'algoritmo EM,
che la {doc}`sezione su riduzione e clustering <riduzione-clustering>` applica
alle misture gaussiane. In un classificatore generativo le etichette sono
note, e l'appartenenza non va stimata.

## Analisi discriminante: lineare o quadratica

Ronald Fisher affronta il problema nel 1936, studiando dei fiori
{cite}`fisher1936use`. Il botanico Edgar Anderson aveva misurato la lunghezza e
la larghezza dei petali e dei sepali di centocinquanta iris, cinquanta per
ciascuna di tre specie, e la domanda era se quelle quattro misure bastassero a
distinguere le specie. Per rispondere, Fisher cerca la combinazione delle
quattro misure che separa meglio le specie, e il metodo che ne nasce porta il
suo nome.

Nello stesso articolo Fisher aggiunge un'avvertenza che vale per chiunque
riusi quei dati: la terza specie, *Iris virginica*, «differisce dagli altri due
campioni per non essere stata raccolta nella stessa colonia naturale», il che
«potrebbe alterare parecchio sia le medie sia le loro variabilità». Le altre
due specie, secondo Anderson, vengono dalla penisola di Gaspé, in Québec, e
quindi una parte delle differenze di *virginica* può dipendere dal luogo di
raccolta e non dalla specie. Questi dati sono lo stesso `iris` che il
{doc}`capitolo sull'interpretabilità </Interpretabilita/overview>` farà
classificare a un albero: è probabilmente il dataset più riusato nella storia
della statistica.[^eugenics]

[^eugenics]: L'articolo esce sugli *Annals of Eugenics*, che è il nome della
    rivista fino al 1954, e Fisher ne fu redattore dal 1934. È un fatto
    bibliografico e non un dettaglio da nascondere: la statistica inferenziale
    del primo Novecento nasce in buona parte dentro quel programma di ricerca, e
    i metodi che ne uscirono sono validi indipendentemente da esso. Il
    {doc}`capitolo sull'AI responsabile </AIResponsabile/equita-e-bias>` torna
    sul rapporto fra strumenti statistici e usi che se ne fanno.

`````{tab} Elementare

Torniamo alle monete, e supponiamo che i due tagli abbiano la stessa forma: le
monete variano allo stesso modo (quelle più pesanti sono anche un po’ più
larghe, nella stessa misura per i due tagli), e a distinguere i tagli è
soltanto la posizione del centro.

In questo caso, per stabilire da quale taglio viene una moneta nuova, ti basta
guardare a quale dei due centri è più vicina. La distanza però non si misura
in grammi e millimetri: si conta in scostamenti, come prima, secondo la forma
del mucchio. Se il peso, ad esempio,
di solito si scosta di un decimo di grammo e il diametro di un centesimo di
millimetro, uno scarto di un decimo di grammo è normale, mentre uno scarto di
un decimo di millimetro non lo è. Anche qui resta la correzione per quanto sono
comuni i due tagli.

Con la distanza misurata in questo modo, le monete ugualmente lontane dai due
centri stanno su una retta. Se si prende la forma del mucchio come unità di
misura, questa retta è l'asse del segmento che unisce i due centri, cioè la
retta che lo taglia a metà ad angolo retto; sul foglio ordinario, invece, la
stessa retta non taglia il segmento ad angolo retto. La correzione per la
frequenza dei tagli la sposta soltanto, parallelamente a sé stessa. Il metodo
porta il nome di Fisher, ed è l’**analisi discriminante lineare** (*linear
discriminant analysis*), o LDA.

Fisher arrivava allo stesso metodo per un'altra strada, senza le due
descrizioni. Cercava una formula che combinasse le misure in un solo numero,
per esempio due volte il peso in grammi più tre volte il diametro in millimetri.
Per una moneta da un euro (7,5 grammi, 23,25 millimetri) la formula dà
$84{,}75$, per una da due (8,5 e 25,75) dà $94{,}25$.

Se ogni moneta diventa un punto su una linea, nella posizione data da quel
numero, la formula deve tenere lontani fra loro i due tagli e ciascun taglio
ben raccolto. Nell'esempio i due centri distano nove e mezzo, e ciascun mucchio
si allarga di qualche decimo attorno al proprio centro: il rapporto fra la
distanza dei centri e la larghezza dei mucchi è quindi dell'ordine delle
decine. La formula migliore è quella che rende questo rapporto più grande.

Sulla linea scegli poi una soglia: le monete sopra la soglia sono da due euro,
quelle sotto da uno. Una moneta da $7{,}5$ grammi e $25$ millimetri e una da
$9$ grammi e $24$ millimetri danno tutte e due $90$, perché ogni grammo in più
è compensato da due terzi di millimetro in meno, sempre nello stesso rapporto.
Sul foglio, quindi, le monete che cadono sulla soglia stanno su una retta,
inclinata come il confine trovato con i due centri: le due strade portano allo
stesso confine.

Questo confine è una retta, come quella tracciata all'inizio sul foglio delle
monete. Cambia il modo in cui la trovi: là guardando dove cadono le monete, qui
calcolandola dalle due descrizioni. Finché le descrizioni sono giuste, le due
rette finiscono quasi nello stesso posto.

La formula di Fisher, però, non dice dove mettere la soglia. Metterla a metà
strada fra i due centri va bene soltanto se i due tagli sono ugualmente comuni.
Con settecento monete da un euro e trecento da due, la correzione per la
frequenza sposta la soglia verso il mucchio da due e lascia più spazio alle
monete da uno. Con la soglia a metà strada otterresti una retta parallela a
quella giusta, ma troppo vicina al mucchio da un euro.

Con tre tagli (uno, due euro e cinquanta centesimi) un solo numero di solito
non basta e ne servono due, perché tre centri stanno sempre su un foglio piano.
Ridurre le misure a due numeri è utile quando le misure sono molte. Con cinque
misure, ad esempio, ogni moneta è un punto in uno spazio che non si può
disegnare, ma i tre centri individuano comunque un foglio, come tre puntine.

Accendi allora una lampada sopra il foglio e guarda dove cade l'ombra della
moneta. Se le distanze si contano in scostamenti, secondo la forma del
mucchio, per decidere a quale centro la moneta è più vicina conta soltanto la
sua ombra, perché
l'altezza della moneta sopra il foglio pesa allo stesso modo su tutte e tre le
distanze. L'ombra si descrive con due numeri; e se le misure sono soltanto
peso e diametro, il foglio ce l'hai già.

Se invece i due tagli hanno forme diverse (uno varia molto nel peso, l'altro
molto nel diametro), la sola vicinanza al centro inganna. Un taglio molto
variabile trova poco strano qualunque valore, e senza correzioni si
prenderebbe tutte le monete dubbie. Per questo alla stranezza che trova si
aggiunge una penalità, tanto più alta quanto più quel taglio è sparpagliato.

Con una sola forma la penalità era uguale per i due tagli e non spostava il
confine di un millimetro; con due forme diverse, invece, contribuisce a
decidere. Se impari una forma per ciascun taglio, il confine si incurva: è
l’**analisi discriminante quadratica** (*quadratic discriminant analysis*), o
QDA.

La QDA sembra sempre preferibile, perché include la LDA come caso particolare.
Imparare una forma per taglio, però, [richiede di stimare il doppio dei numeri
con le stesse monete, e quindi di stimarli peggio]{.pt-matita}. Se i tagli
hanno la stessa forma, la QDA stima numeri in più per scoprire un fatto già
noto, e ne esce peggiore; se i tagli hanno forme diverse, la LDA non ha modo
di accorgersene. È il compromesso bias-varianza: da una parte una descrizione
troppo rigida, dall'altra una troppo libera per le monete disponibili.

Quando le monete sono poche esiste una via di mezzo: stimi le due forme
separatamente e poi le avvicini alla forma unica, conservando un po’ di
ciascuna. Quanto avvicinarle lo decidi provando: tieni da parte alcune monete,
e scegli il valore con cui vengono riconosciute meglio.

`````

`````{tab} Superiore

Supponiamo che $p(\mathbf{x} \mid y = k) = \mathcal{N}(\mathbf{x} \mid
\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$. Sostituendo questa densità nel
teorema di Bayes e passando al logaritmo, la regola di decisione confronta le
**funzioni discriminanti**

$$
\delta_k(\mathbf{x}) = -\tfrac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_k)^{\!\top}
\boldsymbol{\Sigma}_k^{-1}(\mathbf{x}-\boldsymbol{\mu}_k)
-\tfrac{1}{2}\log\lvert\boldsymbol{\Sigma}_k\rvert + \log \pi_k ,
$$

e assegna $\mathbf{x}$ alla classe con $\delta_k$ massima. Il primo termine è
$-\tfrac12 D_k^2(\mathbf{x})$, dove $D_k^2(\mathbf{x}) =
(\mathbf{x}-\boldsymbol{\mu}_k)^{\top}\boldsymbol{\Sigma}_k^{-1}(\mathbf{x}-\boldsymbol{\mu}_k)$
è il quadrato della **distanza di Mahalanobis** dal centro della classe, cioè
della distanza euclidea calcolata dopo aver trasformato i dati con
$\boldsymbol{\Sigma}_k^{-1/2}$. La distanza di Mahalanobis formalizza l'idea di
misurare la distanza tenendo conto della forma della classe.

I parametri si stimano classe per classe: $\hat\pi_k = m_k/m$,
$\hat{\boldsymbol\mu}_k = \frac{1}{m_k}\sum_{y_i = k}\mathbf{x}_i$. Per la QDA
la covarianza è $\hat{\boldsymbol\Sigma}_k = \frac{1}{m_k - 1}\sum_{y_i =
k}(\mathbf{x}_i - \hat{\boldsymbol\mu}_k)(\mathbf{x}_i -
\hat{\boldsymbol\mu}_k)^\top$; per la LDA, la **covarianza comune** è
$\hat{\boldsymbol\Sigma} = \frac{1}{m - K}\sum_k \sum_{y_i = k}(\mathbf{x}_i -
\hat{\boldsymbol\mu}_k)(\mathbf{x}_i - \hat{\boldsymbol\mu}_k)^\top$
{cite}`hastie2009elements`, dove $m_k$ è il numero di esempi della classe $k$ e
$K$ il numero delle classi.

Le inverse esistono soltanto se le classi hanno abbastanza esempi in posizione
generale. Se poi ci sono colonne ridondanti, cioè combinazioni lineari di
altre colonne, $\hat{\boldsymbol\Sigma}_k$ è singolare con qualunque numero di
esempi, e serve una regolarizzazione.

Il confine fra due classi è il luogo dei punti in cui $\delta_k(\mathbf{x}) =
\delta_\ell(\mathbf{x})$, e la sua forma dipende da una sola ipotesi, quella
sulle covarianze.

Se le covarianze sono diverse (QDA), i termini
$\mathbf{x}^{\!\top}\boldsymbol{\Sigma}_k^{-1}\mathbf{x}$ non si cancellano, e
il confine è una quadrica (un'iperbole, un'ellisse o una parabola, secondo il
caso).

Se invece le covarianze sono uguali (LDA), si ha $\boldsymbol{\Sigma}_k =
\boldsymbol{\Sigma}$ per ogni $k$, e il termine quadratico, identico nelle due
funzioni discriminanti, sparisce nella differenza. Sviluppando si ottiene

$$
\delta_k(\mathbf{x}) = \mathbf{x}^{\!\top} \boldsymbol{\Sigma}^{-1}
\boldsymbol{\mu}_k
- \tfrac{1}{2} \boldsymbol{\mu}_k^{\!\top} \boldsymbol{\Sigma}^{-1}
\boldsymbol{\mu}_k + \log \pi_k
+ \underbrace{\bigl(-\tfrac{1}{2}\mathbf{x}^{\!\top}\boldsymbol{\Sigma}^{-1}
\mathbf{x} - \tfrac{1}{2}\log\lvert\boldsymbol{\Sigma}\rvert\bigr)}_{
\text{uguale per ogni } k},
$$

dove il termine sotto la graffa non è costante in $\mathbf{x}$ (è quello
quadratico), ma è lo stesso per tutte le classi, e quindi sparisce nella
differenza $\delta_k - \delta_\ell$, da cui dipende il confine. Ciò che resta
è affine in $\mathbf{x}$, e di conseguenza il confine è un iperpiano. La
proprietà si può verificare anche numericamente, perché `decision_function`
restituisce quella differenza.

Il metodo, però, è nato prima di questa derivazione. Nel 1936 Fisher
non suppone che le classi siano gaussiane: cerca la direzione $\mathbf{a}$ che
massimizza il rapporto fra la dispersione delle medie di classe e la
dispersione dentro le classi,

$$
J(\mathbf{a}) = \frac{\mathbf{a}^{\!\top}\mathbf{S}_B\,\mathbf{a}}{\mathbf{a}^{\!\top}\mathbf{S}_W\,\mathbf{a}},
$$

dove $\mathbf{S}_B$ è la covarianza delle medie di classe e $\mathbf{S}_W$ è
la covarianza comune dentro le classi. Per due classi il massimo si ha in
$\mathbf{a} \propto \mathbf{S}_W^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0)$,
la stessa direzione che la regola bayesiana fornisce con
$\boldsymbol{\Sigma} = \mathbf{S}_W$. La soglia, invece, nel quoziente non
compare, mentre la regola bayesiana taglia in

$$
\mathbf{a}^{\!\top}\mathbf{x} = \tfrac{1}{2}\,\mathbf{a}^{\!\top}
(\boldsymbol{\mu}_0 + \boldsymbol{\mu}_1) - \log\frac{\pi_1}{\pi_0},
$$

con $\mathbf{a} = \mathbf{S}_W^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0)$
non riscalato. Tagliare nel punto medio delle medie proiettate dà quindi la
stessa regola soltanto se le classi sono equiprobabili. Per Fisher la
linearità era un'ipotesi, perché la sua regola è una combinazione lineare per
costruzione; la lettura gaussiana, venuta dopo, la trasforma in una
conseguenza della covarianza condivisa.

I punti stazionari di $J$ sono gli autovettori del problema agli autovalori
generalizzati $\mathbf{S}_B\mathbf{a} = \lambda\,\mathbf{S}_W\mathbf{a}$.
Poiché con $K$ classi la matrice $\mathbf{S}_B$ ha rango al più $K-1$, il
problema ha al più $\min(K-1, d)$ autovalori non nulli. La proiezione su
quelle direzioni non perde nulla ai fini della regola LDA: nelle coordinate
sbiancate da $\mathbf{S}_W$ i $K$ centri stanno in un sottospazio affine di
dimensione al più $K-1$, e le componenti ortogonali a quel sottospazio pesano
allo stesso modo su tutte le distanze dai centri {cite}`hastie2009elements`. Da
qui deriva la riduzione a $K-1$ dimensioni.

Il compromesso fra LDA e QDA si spiega contando i parametri. Con $d$ feature e
$K$ classi, la LDA stima $K$ medie e una covarianza, cioè $Kd + d(d+1)/2$
numeri; la QDA stima $K$ medie e $K$ covarianze, cioè $Kd + K\,d(d+1)/2$. Per
$d = 20$ e $K = 2$ si tratta di $250$ parametri contro $460$, quasi il doppio,
e a raddoppiare è la parte più difficile, perché [stimare una covarianza vuol
dire stimare circa $d^2/2$ numeri da dati che contengono poca informazione
su ciascuno di essi]{.pt-matita}.
Da qui nasce la **regularized discriminant analysis** di Friedman
{cite}`friedman1989regularized`, che interpola fra le due mescolando
$\boldsymbol{\Sigma}_k$ con la covarianza comune.

In scikit-learn questa interpolazione non è disponibile. La regolarizzazione
di Friedman ha anche una seconda componente, che contrae la covarianza verso
un multiplo dell'identità, e `QuadraticDiscriminantAnalysis(reg_param=...)`
ne realizza soltanto una forma semplificata: contrae ciascuna
$\boldsymbol{\Sigma}_k$ verso l'identità stessa, senza riscalarla. Esiste
invece un rimedio diverso e complementare,
`LinearDiscriminantAnalysis(shrinkage=...)`, che contrae la covarianza comune
verso un multiplo dell'identità: $(1-\alpha)\hat{\boldsymbol{\Sigma}} +
\alpha\,\frac{\operatorname{tr}\hat{\boldsymbol{\Sigma}}}{d}\mathbf{I}$. Questo
rimedio corregge il rumore della stima, non la differenza fra le classi.
Richiede inoltre `solver="lsqr"` o `"eigen"`: con il solver predefinito il
parametro solleva un errore invece di essere ignorato, ed è il comportamento
corretto.

La LDA è imparentata con due altri modelli, la regressione logistica e le
misture gaussiane. Con la prima condivide la forma funzionale: per due classi
la sua posteriore è una sigmoide di una funzione affine, come nella regressione
logistica.

Il legame con le misture gaussiane è ancora più stretto: la LDA è una mistura
gaussiana a covarianza condivisa in cui le variabili latenti sono osservate.
L'algoritmo EM, che la sezione sul clustering userà per stimare le misture,
qui si semplifica. Il passo E, che là dovrà stimare le responsabilità, è già
risolto, perché le responsabilità valgono $0$ e $1$ e sono note; resta il solo
passo M (le due medie e la covarianza comune), eseguito una volta.

`````

Confrontiamo ora LDA, QDA e regressione logistica in due situazioni, due
classi con la stessa forma e due classi con forme diverse, con gli stessi $200$
esempi di addestramento e la stessa prova su ventimila esempi mai visti.

```python
import numpy as np
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.linear_model import LogisticRegression

def genera(n, forma_uguale, seme):
    """Due classi gaussiane, con la stessa forma oppure con forme diverse."""
    r = np.random.default_rng(seme)
    C0 = np.array([[2.0, 1.2], [1.2, 1.0]])
    C1 = C0 if forma_uguale else np.array([[0.6, -0.5], [-0.5, 2.2]])
    y = r.integers(0, 2, n)
    return (np.where(y[:, None] == 0,
                     r.multivariate_normal([0, 0], C0, n),
                     r.multivariate_normal([1.6, 1.2], C1, n)), y)

print(f"{'':30} {'LDA':>13} {'QDA':>13} {'logistica':>13}")
for uguale in (True, False):
    Xte, yte = genera(20_000, uguale, 999)
    col = []
    for M in (LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis,
              LogisticRegression):
        # venti addestramenti da 200 esempi: la deviazione dice quanto ballano
        s = [M().fit(*genera(200, uguale, 10 + k)).score(Xte, yte) for k in range(20)]
        col.append(f"{np.mean(s):.3f} ±{np.std(s):.3f}")
    etichetta = "stessa forma, due classi" if uguale else "forme diverse"
    print(f"{etichetta:30} {col[0]:>13} {col[1]:>13} {col[2]:>13}")
```

```text
                                         LDA           QDA     logistica
stessa forma, due classi        0.728 ±0.003  0.726 ±0.003  0.728 ±0.003
forme diverse                   0.813 ±0.005  0.855 ±0.002  0.810 ±0.007
```

Il $\pm$ è la deviazione standard su venti addestramenti, e dice di quanto
varia ogni valore quando si ripete l'esperimento; senza di esso le differenze
fra le medie non si potrebbero interpretare.

Con la stessa forma i tre valori stanno entro $\pm 0{,}003$ l'uno dall'altro,
cioè all'interno della dispersione di un singolo addestramento: in questo caso
imparare due forme non porta alcun guadagno, e nemmeno passare a un
discriminativo. La QDA, che qui stima dieci numeri invece di sette, resta anzi
due millesimi sotto. Con forme diverse,
invece, la QDA supera le altre due di quattro punti, e ha la deviazione più
piccola di tutte: la differenza è reale.

LDA e regressione logistica restano appaiate in entrambi i casi, perché
tracciano lo stesso tipo di confine e differiscono soltanto nel modo in cui ne
stimano la posizione.

Che il confine della LDA sia una retta si può verificare direttamente. Si
prende il punteggio con cui il modello decide, si cerca la funzione affine che
lo approssima meglio e si misura lo scarto fra i due nel punto in cui è
massimo: se il punteggio è affine, lo scarto deve essere zero.

```python
X, y = genera(4000, True, 1)
lda = LinearDiscriminantAnalysis().fit(X, y)
qda = QuadraticDiscriminantAnalysis().fit(X, y)

r = np.random.default_rng(0)
P = r.normal(0, 3, (500, 2))          # cinquecento punti a caso nel piano
base = np.c_[P, np.ones(len(P))]      # la piu' generale funzione affine del piano

def scarto_dall_affine(decisione):
    """Quanto la funzione di decisione si scosta dalla piu' vicina retta."""
    coef = np.linalg.lstsq(base, decisione(P), rcond=None)[0]
    return np.abs(decisione(P) - base @ coef).max()

print(f"LDA, scarto dall'affine: {scarto_dall_affine(lda.decision_function):.2e}")
print(f"QDA, scarto dall'affine: {scarto_dall_affine(qda.decision_function):.2e}")
```

```text
LDA, scarto dall'affine: 8.88e-15
QDA, scarto dall'affine: 7.21e+00
```

Lo scarto della LDA è dell'ordine di $10^{-14}$, quello degli arrotondamenti in
doppia precisione (l'epsilon di macchina è $2{,}2\cdot10^{-16}$, e i valori
della funzione di decisione sono dell'ordine delle unità), e va quindi letto
come zero: il punteggio della LDA è esattamente una funzione affine, e il
confine è la retta su cui vale zero. La QDA, invece, se ne scosta di
$7{,}2$, perché i suoi termini quadratici, stimati separatamente per ciascuna
classe, non si cancellano, e sui punti lontani dai dati pesano. Il calcolo
numerico conferma così l'algebra: nella LDA i termini al quadrato sono
identici nelle due classi, e per questo si cancellano.

```{figure} ../figures/lda-qda-naive-bayes.svg
:name: fig-lda-qda
:alt: "Tre pannelli sugli stessi due gruppi di punti, teal e terracotta, che si sovrappongono in parte. Nel primo, LDA, le due classi hanno la stessa identica ellisse di forma in due posizioni diverse, e il confine fra loro è una retta. Nel secondo, QDA, ogni classe ha la sua ellisse, con orientamenti diversi, e il confine è una curva. Nel terzo, naive Bayes gaussiano, le ellissi hanno gli assi obbligatoriamente paralleli agli assi del grafico, perché l’ipotesi di indipendenza vieta le diagonali, e il confine è una curva diversa dalla precedente."
:width: 100%

Le tre ipotesi a confronto. L'ovale che circonda ciascun gruppo (un’ellisse) è
la forma con cui il metodo descrive la classe, e da solo determina la forma del
confine: una sola forma, uguale per le due classi e collocata in due posizioni
diverse, dà una retta; due forme diverse danno una curva. Nessuno dei confini è
stato disegnato a parte: sono tutti conseguenze delle ellissi. Il terzo
pannello anticipa il naive Bayes gaussiano, che obbliga le ellissi a stare
dritte, con gli assi paralleli a quelli del grafico.
```

### La LDA come regressione, e che cosa ne nasce

Con più di due classi si arriva alla LDA anche per un'altra strada, quella
della regressione, e da qui nascono due sue estensioni: la
**flexible discriminant analysis** (FDA), che incurva il confine, e la
**penalized discriminant analysis** (PDA), che funziona anche quando le misure
sono centinaia e disposte in un ordine, come i valori di uno spettro di
frequenze {cite}`hastie1994flexible,hastie1995penalized`.

Il punto di partenza è un metodo che sbaglia: a ogni esempio si assegna un
voto per ciascuna classe, uno per la sua e zero per le altre (le
**indicatrici**), e per ciascun voto si cerca con la regressione lineare una
formula che lo indovini. Con tre classi disposte lungo una linea, però, la
classe di mezzo resta *mascherata*.

`````{tab} Elementare

Con tre tagli viene in mente una scorciatoia. A ogni moneta si danno tre voti,
uno per taglio: il voto vale uno per il taglio a cui la moneta appartiene, e
zero per gli altri due. Per
ciascun voto si cerca una formula come quella di Fisher, una certa quantità di
peso più una certa quantità di diametro, che lo indovini il meglio possibile;
alla moneta nuova si assegna poi il taglio che riceve il voto più alto.

Con le monete da un euro, da cinquanta centesimi e da due, però, i cinquanta
centesimi stanno in mezzo: sono più larghi delle monete da un euro (24,25
millimetri contro 23,25) e più stretti di quelle da due (25,75).

La formula del voto «due euro» cresce andando verso le monete più larghe,
quella del voto «un euro» decresce, e quella del voto «cinquanta centesimi»
dovrebbe crescere in mezzo e decrescere ai due lati. Una somma di peso e
diametro, però, non può avere questo andamento: resta quasi piatta, e vicino
al centro le altre due formule la superano. Molte monete da cinquanta
centesimi finiscono così sotto un altro taglio, e il taglio di mezzo resta
*mascherato*.

Il rimedio consiste nello scegliere i voti, invece di fissarli a uno e a zero,
e prende il nome di **optimal scoring**, cioè voti scelti al meglio. Per ogni
taglio si cerca il voto che una sola formula indovina meglio, e i voti così
ottenuti mettono l’euro a un capo, i due euro all’altro e i cinquanta
centesimi in mezzo, dove stanno davvero. [Con i voti scelti in questo modo la
regressione ritrova la formula di Fisher]{.pt-matita}, e il taglio di mezzo
non si perde più.

Da qui il metodo si può estendere in due direzioni. Nella prima la formula
smette di essere una somma e diventa una curva qualunque, e allora il confine
fra i tagli si piega dove serve: non soltanto nei modi della QDA, che ammette
solo le curve prodotte da due forme diverse, ma in tutti quelli che la curva
scelta permette. È la FDA.

La seconda direzione serve quando le misure sono centinaia, disposte una dopo
l'altra, come il suono di una moneta che cade sul tavolo, registrato a
duecentocinquantasei altezze diverse. Una formula libera darebbe a ogni
altezza un peso tutto suo, alto o basso a caso, e imparerebbe il rumore di
quelle poche monete. Si chiede allora che due altezze vicine abbiano pesi
simili, con un numero che stabilisce quanto insistere su questa richiesta, e
la formula che ne esce è liscia: è la PDA.

`````

`````{tab} Superiore

Sia $\mathbf{Y} \in \{0,1\}^{m \times K}$ la matrice indicatrice delle classi.
La regressione lineare di $\mathbf{Y}$ sulla matrice dei dati $\mathbf{X}$,
con intercetta, seguita dalla regola $\hat{y} = \arg\max_k
\hat{Y}_k(\mathbf{x})$, definisce un classificatore lineare, e per $K = 2$ la
sua direzione coincide con quella di Fisher. Per $K \ge 3$ la coincidenza
viene meno: le $\hat{Y}_k$ sommano a uno in ogni punto e, se i centroidi sono
quasi allineati, la funzione della classe centrale resta quasi costante ed è
superata dalle due esterne. Il fenomeno prende il nome di **masking**, ed è
tanto più probabile quanto più $K$ è grande rispetto alla dimensione $d$
{cite}`hastie2009elements`.

L’**optimal scoring** sostituisce le indicatrici con dei punteggi
$\theta_\ell : \{1, \dots, K\} \to \mathbb{R}$ (qui $\theta_\ell$ è un
punteggio delle classi e non un parametro del modello: la notazione è quella
di Hastie, Tibshirani e Buja), scelti insieme ai coefficienti in modo da
minimizzare

$$
\mathrm{ASR} = \frac{1}{m} \sum_{\ell=1}^{L} \sum_{i=1}^{m}
\big(\theta_\ell(y_i) - \mathbf{x}_i^{\!\top}\boldsymbol{\beta}_\ell\big)^2,
\qquad L \le K - 1,
$$

con il vincolo che i punteggi abbiano media nulla e varianza unitaria e siano
ortogonali fra loro sui dati. [I $\boldsymbol{\beta}_\ell$ coincidono, a meno
di una costante, con le direzioni discriminanti di Fisher]{.pt-matita}, e la
LDA si ottiene assegnando a ogni esempio la classe del centroide più vicino
nello spazio delle $\hat{\eta}_\ell(\mathbf{x}) =
\mathbf{x}^{\!\top}\boldsymbol{\beta}_\ell$, con pesi $w_\ell =
1/\big(r_\ell^2(1 - r_\ell^2)\big)$, dove $r_\ell^2$ è il residuo quadratico
medio del punteggio $\ell$ {cite}`hastie1994flexible`.

Il calcolo si riduce a una regressione multipla di $\mathbf{Y}$, seguita da un
problema agli autovalori di dimensione $K$,
$\mathbf{Y}^{\!\top}\hat{\mathbf{Y}}\boldsymbol{\theta} =
\lambda\,\mathbf{Y}^{\!\top}\mathbf{Y}\boldsymbol{\theta}$, da cui si scarta il
punteggio costante ($\lambda = 1$); per gli altri punteggi vale
$r_\ell^2 = 1 - \lambda_\ell$.

La FDA sostituisce $\mathbf{x}^{\!\top}\boldsymbol{\beta}_\ell$ con una
regressione non parametrica $\eta_\ell(\mathbf{x})$ (spline additive, MARS,
nuclei) e minimizza $\mathrm{ASR} + \gamma \sum_\ell \mathcal{R}(\eta_\ell)$,
dove $\mathcal{R}$ è il regolarizzatore della famiglia scelta. Con un
polinomio di secondo grado, ad esempio, i confini sono quadriche: le stesse
che darebbe una LDA sulle feature aumentate con i quadrati e i prodotti
incrociati.

Quando la regressione è lineare su un’espansione $h(\mathbf{x})$, con penalità
$\gamma\,\boldsymbol{\beta}^{\!\top}\boldsymbol{\Omega}\,\boldsymbol{\beta}$,
la FDA diventa la PDA {cite}`hastie1995penalized`, cioè una LDA nello spazio
espanso in cui la covarianza interna è sostituita da $\mathbf{S}_W +
\gamma\boldsymbol{\Omega}$. Le direzioni massimizzano
$\mathbf{a}^{\!\top}\mathbf{S}_B\,\mathbf{a}$ sotto il vincolo
$\mathbf{a}^{\!\top}(\mathbf{S}_W + \gamma\boldsymbol{\Omega})\mathbf{a} = 1$,
e la distanza è quella di Mahalanobis nella stessa metrica.

La PDA è utile anche senza espansione, quando i predittori sono già troppi e
correlati (i 256 valori di un log-periodogramma, i pixel di una cifra scritta
a mano). Se $\boldsymbol{\Omega}$ penalizza le differenze fra coefficienti
adiacenti, la metrica dà meno peso alle combinazioni irregolari, e la
direzione discriminante che ne risulta è liscia. La PDA è imparentata con lo
*shrinkage* di scikit-learn, che però contrae la covarianza verso un multiplo
dell’identità invece di favorire coefficienti lisci.

`````

Mettiamo alla prova le tre regole sulle monete da un euro, da cinquanta
centesimi e da due euro, trecento per taglio, con i pesi e i diametri veri e
uno scarto di un decimo su entrambe le misure. L’optimal scoring va scritto a
mano, perché scikit-learn offre la LDA e la QDA ma non la FDA né la PDA.

```python
import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

rng = np.random.default_rng(0)
# peso in grammi e diametro in millimetri: un euro, 50 centesimi, due euro
centri = np.array([[7.5, 23.25], [7.8, 24.25], [8.5, 25.75]])
y = np.repeat([0, 1, 2], 300)
X = centri[y] + rng.normal(0, 0.1, (900, 2))       # un decimo di scarto

A = np.column_stack([np.ones(len(y)), X])          # con l'intercetta
Y = np.eye(3)[y]                                   # uno al proprio taglio
Y_hat = A @ np.linalg.lstsq(A, Y, rcond=None)[0]   # una regressione per taglio
voto = Y_hat.argmax(1)

# optimal scoring: i punteggi dei tagli che la regressione indovina meglio
N = len(y)
lam, Theta = eigh(Y.T @ Y_hat / N, Y.T @ Y / N)    # autovalori crescenti
# via il punteggio costante (lambda = 1); il segno è arbitrario, un euro in basso
lam, Theta = lam[::-1][1:], Theta[:, ::-1][:, 1:]
Theta *= -np.sign(Theta[0])
eta = Y_hat @ Theta                                # le regressioni sui punteggi
w = 1 / ((1 - lam) * lam)                          # con r^2 = 1 - lambda
centroidi = np.array([eta[y == k].mean(0) for k in range(3)])
distanze = (((eta[:, None, :] - centroidi) ** 2) * w).sum(-1)
punteggio = distanze.argmin(1)
lda = LinearDiscriminantAnalysis().fit(X, y).predict(X)

for nome, pred in [("regressione sulle indicatrici", voto),
                   ("optimal scoring", punteggio), ("LDA", lda)]:
    print(f"{nome:30} sbaglia {np.sum(pred != y):3d} monete su {N},"
          f" di cui {np.sum((pred != y) & (y == 1)):3d} da cinquanta centesimi")
solo_primo = (((eta[:, None, :1] - centroidi[:, :1]) ** 2) * w[:1]).sum(-1).argmin(1)
print(f"con il solo primo punteggio sbaglia {np.sum(solo_primo != y)} monete")
print("primo punteggio (un euro, 50 cent, due euro):", np.round(Theta[:, 0], 2))
print(f"optimal scoring e LDA concordano su {np.sum(punteggio == lda)}"
      f" monete su {N}")
```

```text
regressione sulle indicatrici  sbaglia 117 monete su 900, di cui  97 da cinquanta centesimi
optimal scoring                sbaglia   0 monete su 900, di cui   0 da cinquanta centesimi
LDA                            sbaglia   0 monete su 900, di cui   0 da cinquanta centesimi
con il solo primo punteggio sbaglia 0 monete
primo punteggio (un euro, 50 cent, due euro): [-1.12 -0.19  1.31]
optimal scoring e LDA concordano su 900 monete su 900
```

La regressione sulle indicatrici sbaglia 117 monete su 900, e 97 di queste
sono da cinquanta centesimi: il taglio di mezzo perde quasi un terzo delle sue
monete. L’optimal scoring e la LDA, invece, non sbagliano nessuna moneta e
concordano su tutte e 900, perché sono la stessa regola scritta in due modi.

Il primo punteggio colloca l’euro a $-1{,}12$, i due euro a $1{,}31$ e i
cinquanta centesimi in mezzo, a $-0{,}19$, cioè più vicini all’euro: nel
diametro, infatti, distano un millimetro dall’euro e uno e mezzo dai due euro.
Già da solo, questo punteggio basta a non sbagliare nessuna moneta, perché
nelle monete in euro peso e diametro crescono quasi in proporzione e i tre
centri stanno quasi su una retta. È il caso in cui la regressione sulle
indicatrici maschera di più, e in cui un solo numero, scelto bene, separa
tutto.

## Naive Bayes: l'indipendenza che non c'è

Il terzo membro della famiglia è il naive Bayes, il Bayes ingenuo
dell'esperimento sugli ensemble. Il modello assume che dentro ogni classe le
caratteristiche siano indipendenti, cioè che la densità della classe sia il
prodotto delle densità delle singole caratteristiche: $p(\mathbf{x}\mid y) =
\prod_j p(x_j \mid y)$. L'ipotesi è quasi sempre falsa, eppure spesso incide
poco sulla classificazione, per una ragione che si può enunciare con
precisione.

`````{tab} Elementare

Per descrivere una classe con un centro e una forma servono molti numeri,
perché la forma dice anche come le caratteristiche variano insieme (se le
monete più pesanti sono anche più larghe). Con venti caratteristiche le coppie
da esaminare sono $20 \times 19 / 2 = 190$, e ciascuna è una relazione da
imparare.

Il naive Bayes semplifica il problema e dichiara che quelle relazioni non
esistono: dentro una classe, ogni caratteristica è indipendente dalle altre, e
conoscere il peso di una moneta non dice nulla sul suo diametro. Così, per ogni
classe, basta imparare una media e una dispersione per ciascuna
caratteristica, una alla volta. La moneta nuova si giudica poi su ogni
caratteristica separatamente, e i giudizi che ne escono si moltiplicano fra
loro.

L'ipotesi è quasi sempre falsa, e spesso di molto: in un'email le parole
«offerta» e «gratis» tendono a comparire insieme, e lo stesso vale per il peso
e il diametro di una moneta. Il nome stesso lo ammette: *naive* vuol dire
ingenuo.

Il metodo funziona lo stesso, perché [al classificatore non serve avere
ragione sulle probabilità: gli basta mettere le classi nell'ordine
giusto]{.pt-matita}. Può sbagliare di molto sul «quanto», e dire $0{,}999$ dove
il valore vero è $0{,}7$, perché conta due volte indizi che erano lo stesso
indizio e diventa troppo sicuro; ma può indovinare comunque il «quale».

Domingos e Pazzani hanno studiato questo fenomeno nel 1997
{cite}`domingos1997optimality`, e hanno mostrato che i casi in cui il naive
Bayes sceglie la classe migliore sono molti di più di quelli in cui la sua
ipotesi è vera.

Ne segue una regola pratica: le probabilità del naive Bayes non vanno
usate come probabilità. L'ordine che stabiliscono fra le classi è affidabile,
i loro valori no. Se servono probabilità di cui fidarsi (per tarare una soglia,
per calcolare un costo), vanno ricalibrate.

`````

`````{tab} Superiore

L'ipotesi è l’**indipendenza condizionata** delle feature data la classe:

$$
p(\mathbf{x} \mid y = k) = \prod_{j=1}^{d} p(x_j \mid y = k).
$$

Nel caso gaussiano l'ipotesi equivale a imporre che $\boldsymbol{\Sigma}_k$
sia diagonale, e i parametri di covarianza scendono da $K\,d(d+1)/2$ a $Kd$:
per $d = 20$ e $K = 2$, da $420$ a $40$. Dal punto di vista geometrico, le
ellissi di livello hanno gli assi paralleli agli assi coordinati, senza alcuna
rotazione, come mostra il terzo pannello di {numref}`fig-lda-qda`.

Domingos e Pazzani {cite}`domingos1997optimality` dimostrano che la regione di
ottimalità del naive Bayes sotto perdita $0$–$1$ è strettamente più ampia di
quella in cui vale l'indipendenza condizionata. La ragione è che [l'errore
sull’*ordinamento* delle posteriori è un evento più raro dell'errore sulle
posteriori stesse]{.pt-matita}, perché la funzione $\arg\max$ è invariante
rispetto a un'ampia classe di distorsioni monotone.

Le stime delle posteriori restano però mal calibrate, e tipicamente
sovrasicure, perché feature correlate introducono nel prodotto la stessa
evidenza più volte. Chi ha bisogno delle probabilità, e non soltanto
dell'etichetta, deve quindi ricalibrarle con lo scaling di Platt o con la
regressione isotonica, che la {doc}`sezione sulle metriche
</MachineLearning/metriche>` mette alla prova.

Nel caso discreto (conteggi di parole) il modello prende il nome di naive Bayes
**multinomiale**, e con lo smoothing di Laplace è la base storica della
classificazione dei testi. La sezione {doc}`Classificare
il testo </NaturalLanguageProcessing/classificazione-testo>` lo tratta in
questa veste, con il calcolo dello smoothing; qui il modello interessa come
membro della famiglia generativa, e non come classificatore di documenti.

`````

## Quando il generativo vince: pochi dati

Resta la domanda che decide se questa famiglia è ancora utile: con pochi
dati, chi descrive le classi fa meglio di chi cerca il confine? Andrew Ng e
Michael Jordan la formulano nel 2001 {cite}`ng2001discriminative`, e la
risposta ha la forma di una gara in due tempi.

Nel primo tempo è in vantaggio il generativo: si avvicina al suo risultato
migliore con un numero di esempi che cresce come $\log d$, dove $d$ è il
numero delle caratteristiche, mentre la logistica ne richiede un numero
dell'ordine di $d$. Il discriminativo parte quindi più lentamente, ma il suo
risultato migliore non è mai peggiore di quello del generativo. In sintesi,
[con pochi dati vince il primo; con molti, il secondo, se l'ipotesi del primo
è sbagliata]{.pt-matita}.

Ng e Jordan scelgono la coppia più adatta al confronto: naive Bayes gaussiano
contro regressione logistica. Nel loro naive Bayes ogni
caratteristica ha una media per classe e una sola varianza, comune alle due
classi. Con questa scelta la posteriore, cioè la probabilità della classe dato
l'esempio, è una sigmoide di una funzione affine (una somma pesata delle
caratteristiche più una costante). I due modelli arrivano così alla stessa
formula di decisione, e differiscono soltanto nel modo in cui ne ricavano i
numeri dai dati.

`GaussianNB` di scikit-learn, invece, stima una varianza per ciascuna classe,
e il suo confine è una quadrica: per rifare il confronto di Ng e Jordan, la
varianza va messa in comune fra le classi.

Rifacciamo il confronto aggiungendo una colonna, la logistica nella forma in
cui si usa oggi, per vedere quanto resta del risultato.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from scipy.stats import norm

D = 40
rng = np.random.default_rng(0)
MU = rng.choice([-1, 1], D) * 0.35     # le due classi differiscono in ogni feature

def dati(m, r):
    """Due classi gaussiane a feature indipendenti: l'ipotesi naive qui e' VERA."""
    y = r.integers(0, 2, m)
    return r.normal(0, 1, (m, D)) + np.outer(y, MU), y

def nb_condiviso(X, y):
    """Il naive Bayes di Ng e Jordan: una varianza per colonna, comune alle classi."""
    nb = GaussianNB().fit(X, y)
    nb.var_[:] = (X - nb.theta_[y]).var(axis=0)
    return nb

X_test, y_test = dati(20_000, np.random.default_rng(999))

print(f"{'m':>6} {'naive Bayes':>12} {'logistica (default)':>21} {'logistica nuda':>16}")
for m in (20, 40, 80, 200, 600, 2000):
    a, b, c = [], [], []
    for s in range(15):
        r = np.random.default_rng(100 + s)
        X, y = dati(m, r)
        if len(np.unique(y)) < 2:
            continue
        a.append(nb_condiviso(X, y).score(X_test, y_test))
        b.append(LogisticRegression(max_iter=5000).fit(X, y).score(X_test, y_test))
        c.append(LogisticRegression(C=1e6, max_iter=5000).fit(X, y).score(X_test, y_test))
    print(f"{m:6d} {np.mean(a):12.3f} {np.mean(b):21.3f} {np.mean(c):16.3f}")

# il tetto di tutti: la regola di Bayes con le due gaussiane vere, che per
# classi equiprobabili a covarianza identita' indovina Phi(|MU| / 2)
print(f"massimo teorico: {norm.cdf(np.linalg.norm(MU) / 2):.3f}")
```

```text
     m  naive Bayes   logistica (default)   logistica nuda
    20        0.714                 0.708            0.663
    40        0.762                 0.746            0.693
    80        0.811                 0.771            0.722
   200        0.843                 0.817            0.796
   600        0.857                 0.847            0.846
  2000        0.862                 0.859            0.859
massimo teorico: 0.866
```

La logistica senza regolarizzazione, quella del confronto originale, mostra il
fenomeno nella forma più netta. A $m = 80$ il naive Bayes raggiunge $0{,}811$
e la logistica $0{,}722$, quasi nove punti sotto; a $m = 200$ la distanza è
ancora di quasi cinque punti; da $m = 600$ in poi i due valori si avvicinano
fino quasi a coincidere.

Con quaranta caratteristiche e ottanta esempi, la logistica dispone di due
esempi per parametro, e con così pochi dati impara male. Il naive Bayes stima
addirittura più parametri (centoventi: una media per classe e per colonna, e
una varianza per colonna), ma li stima uno alla volta, ciascuno con tutti i
dati della sua classe, e impara comunque meglio.

La logistica nella forma in cui si usa oggi, con il `penalty="l2"` che
scikit-learn applica per default, riduce il divario senza annullarlo. A
$m = 80$ il naive Bayes resta quattro punti sopra ($0{,}811$ contro
$0{,}771$), a $m = 200$ due punti e mezzo, a $m = 600$ uno, e a $m = 2000$
ancora tre millesimi. In definitiva, il fenomeno osservato nel 2001 resiste ai
default di oggi: la regolarizzazione ne cambia l'entità, ma non il verso.

I dati del confronto sono stati costruiti con feature indipendenti, cioè in
condizioni in cui l'ipotesi del naive Bayes è vera. Questa scelta mostra il
primo tempo della gara, la partenza rapida del generativo, ma nasconde il
secondo: se il modello del naive Bayes è quello giusto, i due metodi hanno lo
stesso tetto, e quel tetto è il massimo teorico del problema ($0{,}866$ di
accuratezza).

Nella riga di $m = 2000$, infatti, i due metodi stanno a $0{,}862$ e
$0{,}859$, entrambi a pochi millesimi da quel tetto: il generativo ci arriva
prima, il discriminativo lo raggiunge più lentamente. Il vantaggio
dell'asintoto del discriminativo si vede soltanto quando l'ipotesi naive è
falsa: con feature correlate l'asintoto del naive Bayes scende sotto il
massimo teorico, e con abbastanza esempi la logistica lo supera. Al vantaggio
della partenza rapida si aggiunge allora, per il naive Bayes, lo svantaggio
di un'ipotesi falsa.

Per vedere questo secondo tempo della gara si prendono le stesse due classi,
ma con le colonne vicine correlate,
$\operatorname{corr}(x_i, x_j) = 0{,}3^{\lvert i-j\rvert}$.

```python
RHO = 0.3                                    # colonne vicine correlate
COV = RHO ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))
radice = np.linalg.cholesky(COV)

def dati_correlati(m, r):
    """Le stesse due classi, ma l'ipotesi naive qui e' FALSA."""
    y = r.integers(0, 2, m)
    return r.normal(0, 1, (m, D)) @ radice.T + np.outer(y, MU), y

X_test, y_test = dati_correlati(20_000, np.random.default_rng(999))
print(f"{'m':>6} {'naive Bayes':>12} {'logistica nuda':>16}")
for m in (20, 80, 200, 600, 2000):
    a, c = [], []
    for s in range(10):
        X, y = dati_correlati(m, np.random.default_rng(100 + s))
        a.append(nb_condiviso(X, y).score(X_test, y_test))
        c.append(LogisticRegression(C=1e6, max_iter=5000)
                 .fit(X, y).score(X_test, y_test))
    print(f"{m:6d} {np.mean(a):12.3f} {np.mean(c):16.3f}")

# i due tetti: la regola di Bayes vera, e il meglio che il naive Bayes puo' fare
print(f"massimo teorico: {norm.cdf(np.sqrt(MU @ np.linalg.solve(COV, MU)) / 2):.3f}")
print(f"tetto del naive Bayes: {norm.cdf(MU @ MU / (2 * np.sqrt(MU @ COV @ MU))):.3f}")
```

```text
     m  naive Bayes   logistica nuda
    20        0.696            0.653
    80        0.783            0.724
   200        0.819            0.790
   600        0.832            0.846
  2000        0.837            0.858
massimo teorico: 0.863
tetto del naive Bayes: 0.841
```

Il naive Bayes resta avanti finché gli esempi sono pochi ($0{,}819$ contro
$0{,}790$ a $m = 200$), poi si ferma sotto il suo tetto, $0{,}841$: con le
colonne correlate conta più volte la stessa evidenza, e il suo confine resta
orientato male anche con infiniti dati. La logistica lo supera fra $200$ e
$600$ esempi, e a $m = 2000$ arriva a $0{,}858$, vicino al massimo teorico di
$0{,}863$.

## In pratica

```python
from scipy.special import logsumexp

X, y = genera(2000, True, 0)
lda = LinearDiscriminantAnalysis(store_covariance=True).fit(X, y)
print("accuratezza LDA:", round(lda.score(*genera(20_000, True, 999)), 3))

# la LDA ha imparato due gaussiane: da quelle si ricava anche p(x), non solo la
# classe. E' l'unica cosa che un discriminativo non puo' dare.
inversa = np.linalg.inv(lda.covariance_)
_, logdet = np.linalg.slogdet(lda.covariance_)

def log_densita(P):
    """log p(x): quanto e' verosimile un punto, per il modello gia' addestrato."""
    per_classe = [-0.5*np.einsum("ij,jk,ik->i", P - m, inversa, P - m)
                  - 0.5*logdet - np.log(2*np.pi) + np.log(q)
                  for m, q in zip(lda.means_, lda.priors_)]
    return logsumexp(per_classe, axis=0)

fuori = np.array([[14.0, -11.0]])          # un punto che non c'entra niente
print(f"log p(x) di un punto in mezzo ai dati: {log_densita(X[:1])[0]:9.2f}")
print(f"log p(x) di un punto lontanissimo    : {log_densita(fuori)[0]:9.2f}")
print(f"e sullo stesso punto lontano si dichiara sicuro al "
      f"{lda.predict_proba(fuori).max():.2%}")
```

```text
accuratezza LDA: 0.731
log p(x) di un punto in mezzo ai dati:     -2.36
log p(x) di un punto lontanissimo    :   -711.59
e sullo stesso punto lontano si dichiara sicuro al 99.99%
```

Il punto $(14, -11)$ non ha niente a che vedere con questi dati, e la densità
lo dice senza esitazioni. Si noti che i due numeri stampati sono logaritmi, e
differiscono di settecentonove: il rapporto fra le due densità è quindi
$10^{308}$, cioè un $1$ seguito da trecentotto zeri, e non «settecento volte
meno probabile».

La classificazione dello stesso punto, invece, ha una sicurezza del
$99{,}99\%$, perché, una volta stabilito da quale parte della retta si trova il
punto, il classificatore non ha altro da dire. I due numeri vengono dallo
stesso modello, addestrato una sola volta, e mostrano perché conviene disporre
di un modello generativo. [La sicurezza di un classificatore, infatti, è
sempre relativa alle classi che conosce]{.pt-matita}, e da sola non distingue
«è certamente una gazza» da «non ho idea di cosa sia, ma se devo scegliere dico
gazza». La densità, invece, permette questa distinzione.

In concreto, conviene prendere in considerazione i modelli generativi nei casi
seguenti:

- come riferimento di partenza: la LDA non ha iperparametri da tarare, si
  addestra in fretta e fornisce un risultato con cui confrontare tutti gli
  altri modelli. Se un modello più elaborato non la supera, le ragioni
  possibili sono due: o il confine vero è quasi lineare, e la LDA era già la
  risposta, oppure al modello elaborato mancano dati, caratteristiche o messa a
  punto. In entrambi i casi la complessità aggiunta non ha portato alcun
  vantaggio;
- quando gli esempi sono pochi e le colonne molte, come accade tipicamente con
  i dati clinici e sperimentali: è il caso $m = 80$ del confronto con la
  logistica;
- quando serve una densità per riconoscere gli esempi che non somigliano a
  nulla di già visto: è lo stesso uso che ne farà la mistura gaussiana della
  {doc}`sezione su riduzione e clustering <riduzione-clustering>` per segnalare
  i punti improbabili;
- per ridurre i dati a poche dimensioni senza perdere la distinzione fra le
  classi: la LDA li proietta su al più $K-1$ direzioni ($K$ è il numero
  delle classi), scelte in modo che lungo di esse le classi si distinguano. È
  l'analogo supervisionato dell'analisi delle componenti principali:
  quest'ultima cerca le direzioni in cui i dati variano di più, la LDA quelle
  in cui le classi si distinguono di più, e le due possono benissimo non
  coincidere.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Ci sono due modi di classificare: imparare dove passa il confine (i
  discriminativi: la logistica, gli alberi, le SVM), oppure imparare com'è
  fatta ogni classe e ricavarne poi il confine. Il secondo modo è quello
  dell'ornitologo, e si chiama generativo.
- Chi sa com'è fatta ogni classe sa anche dire dove i casi sono fitti e dove
  sono radi (la stima di densità), e quindi sa riconoscere ciò che non somiglia
  a nessuna classe, come un gettone fra le monete. Chi ha imparato solo il
  confine non lo sa fare. Con migliaia di misure, come i puntini di una foto,
  la stima di densità può ingannare.
- LDA: le due classi condividono una sola forma, e il confine è una retta.
  QDA: ogni classe ha la sua forma, e il confine si incurva. La formula di
  Fisher, che combina le misure in un solo numero, dà l'inclinazione della
  retta; il punto in cui tagliare dipende anche da quanto è comune ciascuna
  classe.
- Il metodo più flessibile non è sempre il migliore: con classi che hanno la
  stessa forma i tre metodi stanno a pochi millesimi l'uno dall'altro
  ($0{,}728$, $0{,}726$, $0{,}728$, con oscillazioni di $\pm 0{,}003$), e il
  più flessibile resta di poco sotto; con forme diverse la QDA sta quattro
  punti sopra.
- Il naive Bayes assume che dentro una classe le caratteristiche siano
  indipendenti l'una dall'altra. È quasi sempre falso, eppure il metodo
  funziona, perché per scegliere la classe basta l’ordine, non il valore
  esatto. Le sue probabilità, però, non vanno usate come probabilità: sono
  troppo sicure.
- Il generativo rende al meglio con pochi dati: con ottanta esempi e quaranta
  colonne il naive Bayes sta quasi nove punti sopra la logistica non
  regolarizzata, e quattro sopra quella regolarizzata come si usa oggi. Con
  seicento esempi il vantaggio è quasi esaurito; e se le caratteristiche sono
  legate fra loro, con abbastanza esempi la logistica passa davanti.
- Con tre tagli allineati, dare a ogni moneta voti di uno e zero e indovinarli
  con una semplice somma di peso e diametro fa perdere il taglio di mezzo;
  scegliere i voti al meglio ritrova la formula di Fisher. Da qui la FDA piega
  il confine dove serve, e la PDA mantiene lisce le formule quando le misure
  sono centinaia e disposte in fila.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Discriminativo: si modella $p(y \mid \mathbf{x})$. Generativo: si
  modella $p(\mathbf{x} \mid y)\,p(y)$ e si applica Bayes. Il secondo dà in più
  una densità (anomalie, con un punteggio che in alta dimensione inganna), la
  stima classe per classe e un migliore comportamento a pochi dati.
- La regola di decisione confronta $\delta_k(\mathbf{x}) =
  -\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_k)^\top
  \boldsymbol{\Sigma}_k^{-1}(\mathbf{x}-\boldsymbol{\mu}_k)
  -\frac{1}{2}\log\lvert\boldsymbol{\Sigma}_k\rvert + \log\pi_k$: meno metà
  della distanza di Mahalanobis al quadrato, più il termine di volume e la
  priore.
- Con $\boldsymbol{\Sigma}_k = \boldsymbol{\Sigma}$ il termine quadratico si
  cancella nella differenza e $\delta_k$ diventa affine: è la LDA, e la
  linearità è una conseguenza, non un'ipotesi. Lo scarto dalla più vicina
  funzione affine è $8{,}9 \cdot 10^{-15}$ per la LDA, cioè arrotondamento,
  contro $7{,}2$ per la QDA.
- Parametri (medie più covarianze): LDA $Kd + d(d+1)/2$, QDA
  $Kd + K\,d(d+1)/2$, naive Bayes gaussiano $2Kd$ (una media e una varianza per
  classe e per feature, niente termini incrociati). È il compromesso
  bias-varianza sul modello di $p(\mathbf{x}\mid y)$; la *regularized
  discriminant analysis* e lo `shrinkage` interpolano.
- Naive Bayes: $p(\mathbf{x}\mid y) = \prod_j p(x_j \mid y)$. La regione di
  ottimalità sotto perdita $0$–$1$ è più ampia di quella in cui l'ipotesi vale
  {cite}`domingos1997optimality`, perché conta l’$\arg\max$ e non il valore; le
  posteriori restano sovrasicure e vanno ricalibrate.
- Ng e Jordan {cite}`ng2001discriminative`, con un naive Bayes a varianza
  comune fra le classi (la coppia esatta della logistica): il generativo si
  avvicina al suo asintoto con un numero di esempi che cresce come $O(\log d)$
  nel numero di feature, il discriminativo ne chiede $O(d)$; in cambio
  l'asintoto del discriminativo ha errore più basso quando l'ipotesi del
  generativo è falsa. A feature indipendenti i due asintoti coincidono
  (accuratezza di Bayes $0{,}866$) e si vede solo la prima metà. L’$\ell_2$ di
  default riduce il divario senza annullarlo: $0{,}811$ contro $0{,}771$ a $m =
  80$. Con colonne correlate ($0{,}3^{\lvert i-j\rvert}$) il naive Bayes si
  ferma al suo tetto, $0{,}841$, e la logistica lo supera fra $200$ e $600$
  esempi ($0{,}858$ a $m = 2000$, contro un massimo di $0{,}863$).
- Il quoziente di Fisher fornisce la direzione
  $\mathbf{S}_W^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0)$ ma non la
  soglia, che dipende dalle priori. La LDA è anche una riduzione di
  dimensionalità supervisionata su al più $\min(K-1, d)$ direzioni, senza
  perdita per la regola LDA. Coincide inoltre con la mistura gaussiana della
  {doc}`sezione sul clustering <riduzione-clustering>` con le variabili
  latenti osservate: resta il solo passo M, eseguito una volta.
- Con $K \ge 3$ la regressione sulle indicatrici maschera le classi centrali;
  l’optimal scoring {cite}`hastie1994flexible` sceglie i punteggi delle classi
  e ritrova la LDA con una regressione multipla e un autoproblema di dimensione
  $K$. Sostituendo la regressione con una non parametrica si ha la FDA; con una
  penalità $\gamma\boldsymbol{\Omega}$ sui coefficienti la PDA
  {cite}`hastie1995penalized`, una LDA con $\mathbf{S}_W +
  \gamma\boldsymbol{\Omega}$.
```

`````

La rassegna dei classificatori classici torna così al punto da cui era
partita, la regressione logistica, ma per un'altra strada: la logistica e la
LDA di Fisher tracciano lo stesso tipo di confine senza essere lo stesso
metodo, perché la prima guarda il confine e la seconda guarda le classi.

La {doc}`sezione su riduzione e clustering <riduzione-clustering>` fa a meno
delle etichette, e ritrova le gaussiane della LDA nella mistura gaussiana,
dove l'appartenenza di ogni punto va stimata invece che letta sull'etichetta.
