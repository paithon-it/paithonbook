---
titolo_ricerca: "Proiezioni ortogonali: la risposta migliore possibile"
descrizione: "Come si trova la risposta più vicina quando un sistema non ha
  soluzione esatta: ortogonalità, proiezioni su una retta o un piano,
  Gram-Schmidt e QR."
---
# Ortogonalità e proiezioni: la risposta migliore quando non ce n'è una esatta

Nella prima notte dell'Ottocento, dall'osservatorio di Palermo, Giuseppe
Piazzi punta il telescopio verso la costellazione del Toro e nota un puntino
che nelle carte celesti non compare. Lo segue fino all'11 febbraio, e in
quelle poche settimane ne misura la posizione una ventina di volte, quasi
sempre con le due coordinate che individuano un punto sulla volta celeste. Poi
Piazzi si ammala, e intanto l'astro, a cui darà il nome di Cerere, si avvicina
al Sole fino a perdersi nel suo chiarore. Per ritrovarlo occorre prevedere dove
riapparirà, e per prevederlo bisogna ricavarne l'orbita da un arco di pochi
gradi.

Un'orbita è determinata da sei numeri, e tre posizioni complete forniscono sei
coordinate, cioè quante ne servono. Nell'autunno del 1801 il
ventiquattrenne Carl Friedrich Gauss trova un metodo per calcolare un'orbita da
tre sole osservazioni, quelle del 2 e del 22 gennaio e dell'11 febbraio. Se
però si usano tutte le misure, il problema diventa sovradeterminato: una
ventina di posizioni forniscono circa quaranta equazioni per sei incognite, e
nessuna orbita passa esattamente per tutti i punti osservati, perché ogni misura
è affetta da un errore.

Gauss corregge allora l'orbita per gradi, finché gli scarti fra le posizioni
calcolate e quelle osservate restano piccoli e non mostrano più alcuna
regolarità. Il 7 dicembre, a Gotha, Franz Xaver von Zach registra fra le stelle
deboli del campo un oggetto che è proprio Cerere, anche se ne avrà la certezza
solo il 31; la notte del primo gennaio 1802 la ritrova Wilhelm Olbers a Brema.
Cerere si trovava a meno di mezzo grado dal punto previsto.

Nella nota in cui riassume il metodo, pubblicata soltanto nel 1809, Gauss
riduce il calcolo delle correzioni a un sistema lineare in sei incognite, e
aggiunge che i valori più adatti si potrebbero trovare con una regola di
calcolo, ma che «un certo tatto» guida con altrettanta sicurezza
{cite}`gauss1809summarische`. Quella regola, nella nota, non compare. Il
metodo che si afferma proprio in quegli anni sostituisce il tatto con un
criterio preciso: se nessuna orbita annulla gli scarti, si sceglie quella che
rende minima la somma dei loro quadrati.

È il metodo dei **minimi quadrati** (*least squares*), pubblicato da
Adrien-Marie Legendre nel 1805 e da Gauss nel 1809. Ha un'interpretazione
geometrica semplice, che nelle due derivazioni originali resta in secondo
piano: la soluzione di minimo è un'ombra, cioè una proiezione.

## Perpendicolare: due direzioni che non si intralciano

Il prodotto scalare $\mathbf{u}^\top\mathbf{v}$, introdotto nella {doc}`sezione
sull'algebra lineare <algebra-lineare>`, misura quanto due vettori sono
allineati. Il caso in cui vale zero prende il nome di ortogonalità.

`````{tab} Elementare

Quando il prodotto scalare di due liste di numeri vale zero, le frecce che le
rappresentano sono perpendicolari. In matematica si dice che sono
**ortogonali**, una parola che viene dal greco e significa «ad angolo retto».
Il senso pratico è questo: se ti sposti lungo una delle due direzioni, lungo
l'altra non ti sposti nemmeno di un millimetro.

Sul foglio, ad esempio, la freccia $(3, 0)$ punta a destra e la freccia
$(0, 5)$ punta in alto, e il loro prodotto scalare vale
$3\cdot 0 + 0\cdot 5 = 0$. Di quanto ti sposti verso est e di quanto verso nord
sono quindi due calcoli separati, e ciascuno si fa senza conoscere l'altro.

Da qui si è tentati di concludere, sbagliando, che due grandezze misurate
lungo direzioni perpendicolari non abbiano alcun legame. Prendi quattro punti
sulla carta, $(-2,4)$, $(-1,1)$, $(1,1)$ e $(2,4)$. La colonna delle loro
posizioni verso est ($-2$, $-1$, $1$, $2$) è perpendicolare a quella delle
posizioni verso nord ($4$, $1$, $1$, $4$), perché il prodotto scalare vale
$-8-1+1+8=0$; e infatti la retta che meglio descrive il nord in funzione
dell'est è orizzontale, cioè non sale e non scende. Eppure il nord è
determinato interamente dall'est, di cui è il quadrato. Qui la perpendicolarità
dice soltanto che fra le due grandezze non c'è un legame descritto da una retta
inclinata, e non che manchi qualunque legame.

Un gruppo di direzioni perpendicolari a due a due, ciascuna di lunghezza uno,
si dice **ortonormale**, ed è molto comodo da usare, perché ogni direzione si
può trattare separatamente dalle altre. In particolare, [per sapere quanto di
una certa direzione è contenuto in un vettore basta calcolare il prodotto
scalare del vettore con quella direzione, senza sapere niente delle
altre]{.pt-matita}. Gli assi di una carta stradale funzionano così: lo
spostamento verso est si legge senza guardare quello verso nord.

Con direzioni oblique questa comodità si perde. Se due assi formano un angolo
di trenta gradi, la quantità del primo asse contenuta in un vettore dipende da
quella del secondo, e per separarle bisogna risolvere un sistema. Per questo,
quando si può scegliere, si preferiscono assi perpendicolari: con essi quel
sistema non serve.

C'è poi un secondo motivo, meno evidente, che conta soprattutto nei calcoli
eseguiti da un computer. Se si ruotano gli assi della carta stradale,
tenendoli perpendicolari fra loro, nessuna distanza e nessun angolo cambiano:
le città restano lontane quanto prima, e cambiano soltanto le loro coordinate.
In generale, passare a un nuovo sistema di assi perpendicolari non ingrandisce
e non schiaccia nulla, e quindi non amplifica gli errori di arrotondamento. Per
questo le librerie di calcolo, nei loro algoritmi sulle matrici, usano
trasformazioni di questo tipo, cioè rotazioni e riflessioni.

`````

`````{tab} Superiore

Due vettori $\mathbf{u},\mathbf{v}\in\mathbb{R}^n$ si dicono **ortogonali** se
$\mathbf{u}^\top\mathbf{v}=0$, e un insieme
$\{\mathbf{q}_1,\dots,\mathbf{q}_k\}$ si dice **ortonormale** se

$$
\mathbf{q}_i^\top \mathbf{q}_j = \delta_{ij}
= \begin{cases} 1 & i = j\\ 0 & i \neq j,\end{cases}
$$

dove $\delta_{ij}$ è il simbolo di Kronecker. Un insieme ortonormale è sempre
linearmente indipendente: se una combinazione lineare dei suoi vettori è
nulla, il prodotto scalare con $\mathbf{q}_i$ annulla tutti i termini tranne
uno, e lascia $c_i = 0$.

L'ortogonalità è una proprietà di vettori fissati. Per due variabili aleatorie
centrate la nozione analoga è $\mathbb{E}[XY]=0$, cioè la covarianza nulla,
che, come mostra la {doc}`sezione su probabilità e statistica
<probabilita-statistica>`, non implica l'indipendenza. Ad esempio, una
variabile $X$ simmetrica attorno a zero, con momento terzo finito, e la
variabile $Y=X^2$ sono incorrelate, pur essendo legate da una relazione
funzionale.

Il vantaggio pratico di una base ortonormale è espresso da una formula. Se
$\{\mathbf{q}_i\}$ è una base ortonormale di un sottospazio e $\mathbf{v}$
appartiene a quel sottospazio, allora

$$
\mathbf{v} = \sum_{i=1}^{k} (\mathbf{q}_i^\top\mathbf{v})\,\mathbf{q}_i ,
$$

cioè [ogni coefficiente si ottiene con un solo prodotto scalare, senza
risolvere un sistema]{.pt-matita}. Con una base qualunque $\{\mathbf{a}_i\}$,
invece, i coefficienti sono la soluzione del sistema
$\mathbf{A}\mathbf{c}=\mathbf{v}$, il cui costo è $\Theta(nk^2)$, contro il
costo $\Theta(nk)$ della formula precedente (per
$\mathbf{v}\in\mathbb{R}^n$).

Una matrice quadrata $\mathbf{Q}$ con colonne ortonormali si dice
**ortogonale**; poiché soddisfa $\mathbf{Q}^\top\mathbf{Q}=\mathbf{I}$, si ha
$\mathbf{Q}^{-1}=\mathbf{Q}^\top$, cioè l'inversa si ottiene trasponendo,
senza alcun calcolo. Le trasformazioni ortogonali conservano prodotti scalari,
lunghezze e angoli
($\lVert\mathbf{Q}\mathbf{x}\rVert_2 = \lVert\mathbf{x}\rVert_2$), e sono
quindi rotazioni e riflessioni.

Le matrici ortogonali sono anche perfettamente condizionate. Indichiamo con
$\kappa_2(\mathbf{A})=\sigma_{\max}/\sigma_{\min}$ il numero di
condizionamento, cioè il rapporto fra l'allungamento massimo e quello minimo
prodotti dalla matrice. Per una matrice ortogonale tutti i valori singolari
valgono uno, e quindi $\kappa_2(\mathbf{Q})=1$. Per questo le librerie
costruiscono la QR e la SVD con matrici ortogonali.

`````

## Proiezione su una direzione: l'ombra di un vettore

Nella {doc}`sezione sui sistemi lineari <sistemi-lineari>` si è incontrata una
trasformazione che proietta i vettori lungo raggi paralleli di direzione
qualsiasi. Se i raggi sono perpendicolari al sottospazio su cui si proietta, si
ottiene la **proiezione ortogonale** (*orthogonal projection*), che porta ogni
vettore nel punto del sottospazio più vicino a esso. Quando il sottospazio è
una retta, la proiezione ortogonale è l'ombra che darebbe un sole a picco.

`````{tab} Elementare

Tieni una matita inclinata sopra un tavolo, con il sole a picco. L'ombra è più
corta della matita e giace interamente sul tavolo: è la parte della matita che
il tavolo «vede». La parte che l'ombra perde è quella verticale,
perpendicolare al tavolo.

In generale, ogni vettore si scompone in un solo modo nella somma di una parte
che giace nella direzione scelta e di una parte perpendicolare a essa. La prima
si chiama proiezione, la seconda **scarto** (o **residuo**).

Usi questo principio ogni giorno, senza saperlo. Hai misurato cinque volte la
stessa grandezza, e devi riassumere i cinque numeri in uno solo. La lista delle
cinque misure è un vettore in uno spazio a cinque dimensioni. Le liste in cui
le cinque misure sono tutte uguali fra loro formano una sola direzione, quella
di $(1,1,1,1,1)$. Il numero che rappresenta meglio le cinque misure corrisponde
al punto di quella direzione più vicino alla lista delle misure, cioè
all'ombra della lista.

Facendo il calcolo si ottiene la media aritmetica: [la media è l'ombra delle
misure sulla direzione in cui sono tutte uguali]{.pt-matita}. Lo scarto, cioè
la parte che l'ombra non contiene, è la lista delle differenze fra ciascuna
misura e la media. Poiché è perpendicolare a $(1,1,1,1,1)$, la sua somma è
zero: moltiplicare scalarmente per quella direzione, infatti, equivale a
sommare gli elementi. Per questo gli scarti dalla media si compensano sempre,
un fatto che di solito si impara come una curiosità e che qui ha una
spiegazione geometrica.

Anche la lunghezza dello scarto si ritrova in statistica: il suo quadrato è la
somma dei quadrati delle differenze dalla media, la quantità che si chiama
devianza; divisa per il numero di misure, la devianza diventa la varianza.
Media e devianza, che sembrano due nozioni separate, descrivono quindi la
stessa proiezione: la prima dice dove cade l'ombra, la seconda di quanto i dati
se ne allontanano.

`````

`````{tab} Superiore

Sia $\mathbf{a}\neq\mathbf{0}$. La proiezione ortogonale di $\mathbf{b}$
sulla retta generata da $\mathbf{a}$ è

$$
\operatorname{proj}_{\mathbf{a}}(\mathbf{b})
= \frac{\mathbf{a}^\top\mathbf{b}}{\mathbf{a}^\top\mathbf{a}}\,\mathbf{a},
$$

dove il coefficiente $c=(\mathbf{a}^\top\mathbf{b})/(\mathbf{a}^\top\mathbf{a})$
si ricava imponendo che il **residuo** $\mathbf{r}=\mathbf{b}-c\,\mathbf{a}$ sia
ortogonale ad $\mathbf{a}$:

$$
\mathbf{a}^\top(\mathbf{b}-c\,\mathbf{a}) = 0
\;\Longleftrightarrow\;
c = \frac{\mathbf{a}^\top\mathbf{b}}{\mathbf{a}^\top\mathbf{a}} .
$$

La decomposizione $\mathbf{b}=\operatorname{proj}_{\mathbf{a}}(\mathbf{b}) +
\mathbf{r}$ è unica e i suoi due addendi sono ortogonali; ne segue il teorema
di Pitagora: $\lVert\mathbf{b}\rVert^2 =
\lVert\operatorname{proj}_{\mathbf{a}}(\mathbf{b})\rVert^2 +
\lVert\mathbf{r}\rVert^2$.

In particolare, con $\mathbf{a}=\mathbf{1}=(1,\dots,1)^\top\in\mathbb{R}^n$ si
ottiene

$$
c = \frac{\mathbf{1}^\top\mathbf{y}}{\mathbf{1}^\top\mathbf{1}}
= \frac{1}{n}\sum_{i=1}^{n} y_i = \bar{y},
$$

cioè la media campionaria, e il residuo $\mathbf{y}-\bar{y}\mathbf{1}$ ha per
costruzione somma nulla. La sua norma al quadrato è
$\sum_i (y_i-\bar{y})^2 = n\,\hat{\sigma}^2$, dove $\hat{\sigma}^2$ indica la
varianza calcolata dividendo per $n$. [La media è quindi il coefficiente della
proiezione lungo $\mathbf{1}$, e la varianza è la norma al quadrato del
residuo divisa per $n$]{.pt-matita}. La {doc}`sezione su probabilità e
statistica </Matematica/probabilita-statistica>` ricaverà le stesse grandezze
per via probabilistica, e i due procedimenti danno gli stessi numeri.

`````

```python
import numpy as np

# cinque misure della stessa grandezza, in metri
y = np.array([2.03, 1.98, 2.05, 1.99, 2.00])
uno = np.ones(5)

c = (uno @ y) / (uno @ uno)      # la proiezione su (1,1,1,1,1)
print(c, y.mean())               # -> 2.01 2.01

r = y - c * uno                       # lo scarto, perpendicolare a uno
print(round(r.sum(), 12), round(uno @ r, 12))   # -> 0.0 0.0
print(round(r @ r, 10), round(5 * y.var(), 10))  # -> 0.0034 0.0034
```

I due arrotondamenti a dodici cifre servono perché la somma degli scarti non è
esattamente zero, ma un numero dell'ordine di $10^{-16}$, cioè il passo più
piccolo fra i numeri che il computer sa rappresentare vicino a $2$, come
spiega la {doc}`sezione di analisi numerica </Matematica/analisi-numerica>`.

## Proiettare su un piano, e perché quella è la risposta migliore

Di rado basta una sola direzione. Nei problemi concreti le direzioni
disponibili sono molte, e le loro combinazioni lineari formano un sottospazio,
che nel linguaggio della {doc}`sezione sui sistemi lineari <sistemi-lineari>`
è l’immagine di una matrice.

```{figure} ../figures/proiezione-minimi-quadrati.svg
:name: fig-proiezione
:alt: "Un piano disegnato in prospettiva rappresenta l'immagine della matrice, cioè tutte le combinazioni delle sue colonne, disegnate come due frecce che giacciono sul piano. Una freccia b parte dall'origine e punta fuori dal piano. La sua ombra sul piano è la freccia p, e il segmento verticale che congiunge la punta di b alla punta di p, marcato con un angolo retto, è il residuo. Un altro punto del piano, diverso da p, è collegato alla punta di b da un segmento visibilmente più lungo."
:width: 85%

Il vettore dei dati $\mathbf{b}$ sporge fuori dal piano delle combinazioni
possibili, e nessuna combinazione delle colonne lo raggiunge. Il punto del piano
più vicino è la sua proiezione $\mathbf{p}$, poiché qualunque altro punto del
piano forma con $\mathbf{b}$ l'ipotenusa di un triangolo rettangolo, e quindi
dista di più.
```

`````{tab} Elementare

Torniamo al colorificio della {doc}`sezione sui sistemi lineari
<sistemi-lineari>`, con una differenza: questa volta il colore chiesto dal
cliente non si può ottenere. Mescolando i barattoli disponibili si prepara un
certo repertorio di tinte, e la tinta richiesta non vi è compresa. Mandare via
il cliente sarebbe scortese: la cosa sensata è scegliere, fra tutte le tinte
che si possono preparare, quella più simile al colore che ha chiesto.

La {numref}`fig-proiezione` rappresenta la scena. Il piano è il repertorio, la
freccia che ne esce è il colore chiesto, e la sua ombra a picco sul piano è la
risposta. Che l'ombra sia il punto più vicino, e non un altro punto del piano,
lo dimostra il teorema di Pitagora. Per un punto qualsiasi del repertorio
diverso dall'ombra, la distanza dal colore chiesto è l'ipotenusa di un
triangolo rettangolo che ha per cateto la distanza minima, quella fra il
colore chiesto e la sua ombra; l'ipotenusa è più lunga di ciascun cateto, e
quindi quel punto è più lontano.

Ne segue una regola pratica: [quando si è trovata la soluzione migliore,
l'errore che resta è perpendicolare a tutto ciò che si poteva
preparare]{.pt-matita}. Se non lo fosse, l'errore avrebbe una componente lungo
una delle direzioni disponibili, e spostandosi un po’ in quella direzione si
otterrebbe una tinta più vicina, segno che non si era ancora al minimo. Errore
perpendicolare e minimo raggiunto sono quindi la stessa condizione.

La stessa geometria ha altre due conseguenze. La prima è che proiettare di
nuovo un'ombra non cambia niente: l'ombra giace già sul piano, e la sua ombra
coincide con essa.

La seconda riguarda una scelta rimasta finora implicita, quella di sommare i
quadrati degli scarti invece dei loro valori assoluti. Con i quadrati un errore
doppio pesa quattro volte, e quindi un solo dato molto sbagliato attira la
risposta verso di sé molto più di dieci dati sbagliati di poco. In cambio i
quadrati portano all'ombra, cioè a una risposta che si calcola con una formula
in forma chiusa e ha un'interpretazione geometrica chiara; con i valori
assoluti non si ha né l'una né l'altra.

Rifatto con la regola dei quadrati, il problema dell'orbita di Cerere trova la
sua soluzione. Finché le correzioni sono piccole, le orbite che si ottengono
correggendo quella di partenza stanno su un piano; le misure di Piazzi sono la
freccia che ne esce, e l'orbita migliore è la sua ombra. È l'orbita che lascia
uno scarto perpendicolare a tutte le correzioni possibili, cioè uno scarto che
nessuna correzione può ridurre.

`````

`````{tab} Superiore

Siano $\mathbf{A}\in\mathbb{R}^{m\times n}$ con $m>n$ e
$\mathbf{b}\in\mathbb{R}^m$. Il sistema $\mathbf{A}\mathbf{x}=\mathbf{b}$ è in
generale incompatibile, e lo si sostituisce con il problema di minimo

$$
\hat{\mathbf{x}} = \arg\min_{\mathbf{x}\in\mathbb{R}^n}
\lVert \mathbf{A}\mathbf{x} - \mathbf{b}\rVert_2^2 .
$$

**Teorema della proiezione.** [Il minimo si raggiunge quando il residuo
$\mathbf{r}=\mathbf{b}-\mathbf{A}\hat{\mathbf{x}}$ è ortogonale a
$\operatorname{im}(\mathbf{A})$, cioè a tutte le colonne insieme]{.pt-matita}:
$\mathbf{A}^\top\mathbf{r}=\mathbf{0}$.

La condizione è sufficiente. Infatti, se
$\mathbf{r}\perp\operatorname{im}(\mathbf{A})$, per ogni $\mathbf{x}$ vale
$\mathbf{A}\mathbf{x}-\mathbf{b}=\mathbf{A}(\mathbf{x}-\hat{\mathbf{x}})-\mathbf{r}$
con i due addendi ortogonali, quindi
$\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert_2^2=\lVert\mathbf{A}(\mathbf{x}-\hat{\mathbf{x}})\rVert_2^2+\lVert\mathbf{r}\rVert_2^2\ge\lVert\mathbf{r}\rVert_2^2$,
con uguaglianza se e solo se $\mathbf{A}\mathbf{x}=\mathbf{A}\hat{\mathbf{x}}$.
Il minimo è dunque raggiunto, e il vettore $\mathbf{A}\hat{\mathbf{x}}$ è
unico.

La condizione è anche necessaria. La derivata direzionale di
$\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert_2^2$ in $\hat{\mathbf{x}}$ lungo
$\mathbf{A}^\top\mathbf{r}$ vale $-2\lVert\mathbf{A}^\top\mathbf{r}\rVert_2^2$,
che è negativa se $\mathbf{A}^\top\mathbf{r}\neq\mathbf{0}$; in tal caso un
piccolo passo in quella direzione riduce l'errore, e il punto non è di minimo.
Sviluppando la condizione si ottengono le **equazioni normali** (*normal
equations*)

$$
\mathbf{A}^\top\mathbf{A}\,\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{b},
$$

e, se $\mathbf{A}$ ha rango pieno per colonne, la matrice
$\mathbf{A}^\top\mathbf{A}$ è invertibile e la soluzione è unica:
$\hat{\mathbf{x}} = (\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top\mathbf{b}$.
La proiezione si scrive allora $\mathbf{p}=\mathbf{P}\mathbf{b}$, con

$$
\mathbf{P} = \mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top ,
$$

una matrice che soddisfa $\mathbf{P}^2=\mathbf{P}$ (proiettare due volte
equivale a proiettare una volta sola) e $\mathbf{P}^\top=\mathbf{P}$; queste
due proprietà caratterizzano i proiettori ortogonali.

La stessa condizione si ricava anche per via analitica, annullando il gradiente
di $\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert^2$: l'equazione
$\nabla_{\mathbf{x}}\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert^2 =
2\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b}) = \mathbf{0}$ esprime
esattamente l'ortogonalità del residuo. Il gradiente è trattato nella
{doc}`sezione su analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>`; l'equivalenza fra «gradiente nullo» e
«residuo perpendicolare a tutto ciò che è raggiungibile» è una delle
corrispondenze più usate.

Perché i quadrati? Con errori gaussiani indipendenti e di varianza
costante, i minimi quadrati forniscono la stima di massima verosimiglianza,
come ricava la {doc}`sezione su da dove viene la loss
</RetiNeurali/da-dove-viene-la-loss>`; con errori incorrelati, a media nulla e
di varianza costante, danno lo stimatore lineare non distorto di varianza
minima (teorema di Gauss-Markov).

Se il rango non è pieno, la soluzione di minimo esiste ancora ma non è unica:
le soluzioni differiscono per elementi di $\ker(\mathbf{A})$, e per convenzione
si sceglie quella di norma minima, cioè quella restituita da
`numpy.linalg.lstsq`.

Minimizzare i quadrati resta comunque una scelta, e non l'unica possibile:
con la somma dei valori assoluti si stima una mediana condizionata
invece di una media, e la stima è meno sensibile ai valori anomali, come spiega
la stessa sezione sull'origine della loss.

Nel problema di Cerere le equazioni non sono lineari nei sei elementi
dell'orbita. Le si linearizza quindi attorno all'orbita di partenza, si risolve
ai minimi quadrati il sistema lineare nelle correzioni e si ripete il
procedimento con l'orbita corretta: è il cosiddetto metodo di Gauss–Newton.

`````

Letta in questo modo, la regressione lineare, cioè la ricerca della retta che
meglio descrive una grandezza in funzione di un'altra, smette di essere una
formula da ricordare e diventa un caso particolare della proiezione.

Consideriamo, ad esempio, cinque appartamenti di cui si conoscono i metri
quadri e il prezzo. Ogni retta corrisponde a una combinazione di due colonne:
la colonna tutta di uni, il cui coefficiente è l'intercetta, cioè il punto di
partenza della retta, e la colonna dei metri quadri, il cui coefficiente è la
pendenza. La retta migliore si trova risolvendo le equazioni normali
$\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}}=\mathbf{A}^\top\mathbf{b}$, che
esprimono come sistema la perpendicolarità del residuo.

```python
import numpy as np
mq     = np.array([55., 70., 85., 100., 120.])
prezzo = np.array([148., 182., 210., 250., 290.])   # migliaia di euro

# due colonne: la costante e i metri quadri. Le loro combinazioni sono
# tutte e sole le rette del piano (mq, prezzo).
A = np.column_stack([np.ones(5), mq])

coef = np.linalg.solve(A.T @ A, A.T @ prezzo)       # equazioni normali
print(np.round(coef, 4))                            # -> [26.9339  2.1984]

residuo = prezzo - A @ coef
print(np.round(A.T @ residuo, 10))   # perpendicolare alle colonne -> [0. 0.]
print(np.round(residuo, 3))          # -> [ 0.152  1.175 -3.802  3.222 -0.747]
```

Secondo la retta trovata, il prezzo di un appartamento parte da circa
ventisettemila euro e cresce di circa duemiladuecento euro per ogni metro
quadro. La verifica decisiva è il prodotto $\mathbf{A}^\top\mathbf{r}$: il
residuo, moltiplicato per le due colonne, dà zero in tutte e due le direzioni,
e questo significa che nessuna modifica dei due coefficienti potrebbe ridurre
l'errore.

## Rendere perpendicolari le colonne: Gram-Schmidt e QR

Le equazioni normali fanno capire il problema, ma di norma non si usano per
calcolarne la soluzione, perché elevano al quadrato il numero di
condizionamento di $\mathbf{A}$.

`````{tab} Elementare

La difficoltà è quella degli assi obliqui, portata all'estremo. Se due colonne
puntano quasi nella stessa direzione, come i metri quadri e il numero di stanze
di un appartamento, che crescono insieme, distinguere il contributo dell'una da
quello dell'altra diventa un esercizio di equilibrismo: basta uno spostamento
minimo dei dati perché i due coefficienti cambino moltissimo, pur dando quasi
lo stesso risultato.

Questo equilibrismo si misura con un numero, il **numero di condizionamento**:
più è grande, più i calcoli sono delicati. Le equazioni normali, però, non
lavorano sulla tabella dei dati, ma su un'altra tabella, che si ottiene
moltiplicando la prima per la sua trasposta, cioè per la stessa tabella con
righe e colonne scambiate. [In quel passaggio il numero di condizionamento
viene elevato al quadrato, e così un problema un po’ delicato diventa molto
delicato, e uno molto delicato diventa impossibile]{.pt-matita}. Nell'esempio
degli appartamenti il numero passa da circa trecentocinquanta a più di
centoventimila.

Il rimedio è duplice. La prima parte è una precauzione semplice: si toglie a
ogni colonna di dati la sua media e, se serve, la si divide per la sua scala.
La colonna tutta di uni, quella che dà il punto di partenza della retta, non si
tocca, perché una volta centrata diventerebbe tutta di zeri; si centrano le
altre, che in questo esempio sono una sola. La colonna dei metri quadri vale
sempre attorno a ottanta, e quindi punta quasi nella stessa direzione di quella
degli uni, come una colonna che valesse ottanta in ogni riga: è il caso degli
assi obliqui. Centrando i metri quadri le due colonne diventano perpendicolari,
e il numero di condizionamento scende da trecentocinquanta a ventitré.

La seconda parte è più profonda, e consiste nel raddrizzare le colonne prima di
usarle. Si prende la prima direzione così com'è; alla seconda si toglie la sua
ombra sulla prima, e ciò che resta è perpendicolare alla prima; alla terza si
tolgono le ombre sulle prime due, e così via. Alla fine si ottengono direzioni
perpendicolari che descrivono lo stesso repertorio di prima, e con assi
perpendicolari l'equilibrismo scompare.

Il procedimento porta il nome di Gram e Schmidt. Il suo risultato, scritto
come prodotto di una matrice con colonne perpendicolari per una matrice a
scaletta, si chiama **scomposizione QR**. Le librerie di calcolo affidabili,
però, la calcolano con un altro procedimento, meno soggetto agli errori di
arrotondamento.

`````

`````{tab} Superiore

Il **procedimento di Gram-Schmidt** trasforma una base
$\{\mathbf{a}_1,\dots,\mathbf{a}_n\}$ in una base ortonormale
$\{\mathbf{q}_1,\dots,\mathbf{q}_n\}$ dello stesso sottospazio:

$$
\tilde{\mathbf{q}}_k = \mathbf{a}_k
- \sum_{j<k} (\mathbf{q}_j^\top \mathbf{a}_k)\,\mathbf{q}_j,
\qquad
\mathbf{q}_k = \frac{\tilde{\mathbf{q}}_k}
{\lVert\tilde{\mathbf{q}}_k\rVert_2},
$$

dove la sommatoria sottrae ad $\mathbf{a}_k$ le sue proiezioni su tutte le
direzioni già ortonormalizzate. Raccogliendo i coefficienti si ottiene la
**scomposizione QR**

$$
\mathbf{A} = \mathbf{Q}\mathbf{R},
$$

con $\mathbf{Q}\in\mathbb{R}^{m\times n}$ a colonne ortonormali e
$\mathbf{R}\in\mathbb{R}^{n\times n}$ triangolare superiore. Sostituendo nelle
equazioni normali e usando $\mathbf{Q}^\top\mathbf{Q}=\mathbf{I}$, il sistema
si riduce a

$$
\mathbf{R}\,\hat{\mathbf{x}} = \mathbf{Q}^\top\mathbf{b},
$$

un sistema triangolare che si risolve per sostituzione all'indietro in
$\Theta(n^2)$.

Il costo dominante è quindi quello della fattorizzazione: circa $2mn^2-\tfrac23
n^3$ operazioni con le riflessioni di Householder, contro circa $mn^2+\tfrac13
n^3$ per le equazioni normali risolte con la fattorizzazione di Cholesky
{cite}`golub2013matrix`. Per $m\gg n$ la QR richiede il doppio delle
operazioni, ma in cambio non eleva al quadrato il condizionamento. La SVD è
ancora più costosa, e rivela anche il rango.

Quanto al condizionamento, per una matrice di rango pieno per colonne si ha

$$
\kappa_2(\mathbf{A}^\top\mathbf{A}) = \kappa_2(\mathbf{A})^2 ,
$$

perché i valori singolari di $\mathbf{A}^\top\mathbf{A}$ sono i quadrati di
quelli di $\mathbf{A}$. [Formare esplicitamente il prodotto raddoppia quindi il
numero di cifre perse]{.pt-matita}. La via QR, invece, lavora su $\mathbf{A}$ e
ha condizionamento $\kappa_2(\mathbf{R})=\kappa_2(\mathbf{A})$. L'errore sulla
soluzione cresce come $\kappa_2(\mathbf{A})$ quando il residuo è piccolo, e
come $\kappa_2(\mathbf{A})^2\tan\theta$, dove $\theta$ è l'angolo fra
$\mathbf{b}$ e l'immagine di $\mathbf{A}$, quando non lo è
{cite}`higham2002accuracy`. La {doc}`sezione di analisi numerica
</Matematica/analisi-numerica>` spiega che cosa misura il condizionamento e
perché le cifre si perdono.

In pratica `numpy.linalg.lstsq` non forma mai $\mathbf{A}^\top\mathbf{A}$, e
usa la decomposizione ai valori singolari, che è ancora più cauta. Si noti che
il condizionamento di $\mathbf{A}$ dipende anche dalle unità di misura. Fra le
scalature diagonali, quella che porta le colonne a norma unitaria è quasi
ottima: per il teorema di van der Sluis, con essa $\kappa_2$ resta entro un
fattore $\sqrt n$ dal minimo. Centrare le colonne dei dati, invece,
riparametrizza l'intercetta senza cambiare le predizioni.

Il procedimento di Gram-Schmidt nella forma data, detto *classico*, in
aritmetica finita perde l'ortogonalità in proporzione a
$\kappa_2(\mathbf{A})^2\varepsilon$, dove $\varepsilon$ è la precisione di
macchina. La variante *modificata*, che sottrae una proiezione alla volta e
aggiorna ogni volta il vettore, è algebricamente identica, ma perde
l'ortogonalità soltanto in proporzione a $\kappa_2(\mathbf{A})\varepsilon$. Le
riflessioni di Householder, usate dalle librerie, conservano l'ortogonalità a
meno di un multiplo di $\varepsilon$ {cite}`higham2002accuracy`.

`````

```python
import numpy as np
# continua dal blocco precedente (mq, prezzo, A)
# lo stesso conto per tre strade, e il prezzo delle equazioni normali
Q, R = np.linalg.qr(A)
print(np.round(np.linalg.solve(R, Q.T @ prezzo), 4))    # -> [26.9339  2.1984]
print(np.round(np.linalg.lstsq(A, prezzo, rcond=None)[0], 4))  # idem

print(round(np.linalg.cond(A), 1))            # il condizionamento di A
print(round(np.linalg.cond(A.T @ A), 1))      # e quello di A^T A, il suo quadrato

# centrare la colonna dei metri quadri costa una riga e cambia tutto
A_centrata = np.column_stack([np.ones(5), mq - mq.mean()])
print(round(np.linalg.cond(A_centrata), 3))

# e scalare le colonne a norma uno, prima e dopo averle centrate
norma_uno = lambda M: M / np.linalg.norm(M, axis=0)
print(round(np.linalg.cond(norma_uno(A)), 1),
      round(np.linalg.cond(norma_uno(A_centrata)), 1))
```

```text
[26.9339  2.1984]
[26.9339  2.1984]
348.9
121756.6
22.672
7.7 1.0
```

Le tre strade danno la stessa retta. Il condizionamento di $\mathbf{A}$ vale
$348{,}9$, e nelle equazioni normali diventa più di centoventimila. Centrando i
metri quadri scende a $22{,}7$, scalando le colonne a norma uno a $7{,}7$, e
facendo le due cose insieme a $1$, perché la colonna dei metri quadri, una
volta centrata, è ortogonale a quella degli uni.

## Tenere le prime direzioni, e sapere quanto si perde

Nel 1936 Carl Eckart e Gale Young pubblicano su *Psychometrika*, una rivista di
misurazione psicologica, un teorema che serviva loro per l'analisi fattoriale,
il metodo con cui gli psicologi riassumono in pochi fattori i punteggi di molti
test {cite}`eckart1936approximation`. Oggi lo stesso teorema è alla base della
riduzione delle dimensioni, dei criteri con cui si decide quante direzioni di
una tabella contano davvero, e delle stime di ciò che si perde comprimendola.
Erhard Schmidt lo aveva dimostrato ventinove anni prima, in tedesco e
nel contesto delle equazioni integrali {cite}`schmidt1907theorie`, e per questo
il teorema porta anche il suo nome.

Il teorema afferma che, [quando di una tabella si può conservare soltanto una
parte, esiste una parte migliore di tutte le altre]{.pt-matita}, e indica,
prima ancora di costruirla, quale errore si commette conservando quella.

Il problema è quello lasciato aperto dalla {doc}`sezione sui sistemi lineari
</Matematica/sistemi-lineari>`, dove una matrice di rango basso si riscriveva
come il passaggio attraverso un collo di bottiglia di poche dimensioni. Nei
dati reali un collo di bottiglia esatto non c'è quasi mai; c'è piuttosto una
matrice in cui poche direzioni contano molto e le altre quasi niente. Data una
matrice $\mathbf{A}$ di rango $r$ e un intero $k<r$, ci chiediamo quindi quale
sia la matrice $\mathbf{B}$ di rango al più $k$ più vicina ad $\mathbf{A}$, e a
quale distanza si trovi.

La risposta si ottiene dalla decomposizione ai valori singolari, che scrive
$\mathbf{A}=\sum_i\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ come somma di matrici
di rango uno pesate dai valori singolari $\sigma_i$. La matrice più vicina
conserva i primi $k$ termini, quelli con i valori singolari maggiori, e scarta
gli altri. Il risultato non è ovvio: le matrici di rango $k$ sono infinite, e a
priori nulla garantisce che la più vicina ad $\mathbf{A}$ si ottenga troncando
questa somma. Anche l'errore si ricava dai valori singolari scartati: vale
$\sqrt{\sum_{i>k}\sigma_i^2}$ in norma di Frobenius e $\sigma_{k+1}$ in norma
spettrale.

`````{tab} Elementare

Il colorificio ha ampliato il catalogo: sul cartoncino ci sono quaranta tinte,
e per ciascuna una ricetta che indica le dosi dei dodici barattoli del
magazzino. Il catalogo è quindi una tabella, con una riga per ogni tinta e una
colonna per ogni barattolo.

Sullo scaffale del laboratorio, però, c'è posto soltanto per due barattoli. Il
titolare non sceglie due dei dodici, perché sarebbe una scelta povera: fa
preparare due **premiscele**, ciascuna con una dose fissa di tutti e dodici i
barattoli, e da quel momento ogni tinta del catalogo si otterrà dosando
soltanto quelle due. Le quaranta tinte non verranno più esatte, e il
titolare vuole sapere due cose: quali premiscele preparare, e di quanto
sbaglieranno le tinte.

Un procedimento di calcolo, la decomposizione ai valori singolari, ricava le
premiscele e ne fornisce cinque, tante quante sono le direzioni indipendenti
del catalogo, ordinate per importanza. Ciascuna porta un'etichetta con il suo
peso: un numero che si legge e non si regola, e che non ha niente a che vedere
con i pesi che si regolano in una rete. Il peso misura due
cose insieme: quanta parte del catalogo quella premiscela spiega, e di quanto
ogni litro versato sposta il colore. Le etichette riportano $10$, $6$, $2$,
$0{,}5$ e $0{,}2$: un litro della prima premiscela sposta le tinte cinquanta
volte più di un litro dell'ultima.

Il titolare mette sullo scaffale le prime due e rimanda indietro le altre tre:
nessun'altra coppia, comunque preparata, riprodurrebbe il catalogo meglio di
questa. Conosce l'errore prima ancora di aprire un barattolo, perché gli basta
leggere le etichette rimandate indietro, che riportano $2$, $0{,}5$ e $0{,}2$.
Eleva questi numeri al quadrato ($4$, $0{,}25$ e $0{,}04$), li somma ed estrae
la radice quadrata, come nel teorema di Pitagora con più di due cateti: il
risultato è $2{,}07$.

Lo stesso calcolo, fatto su tutte e cinque le etichette, dà la grandezza
dell'intero catalogo, $11{,}84$, e il rapporto fra i due numeri dice che con
due barattoli invece di cinque si sbaglia del diciassette e mezzo per cento.
C'è un limite anche per la tinta più sfortunata: nessuna sbaglia più
dell'etichetta più alta fra quelle rimandate indietro, cioè più di $2$.

Se il garzone, per fretta, tiene la prima e la terza premiscela, rimanda
indietro il $6$, lo $0{,}5$ e lo $0{,}2$: il calcolo di Pitagora dà poco più di
$6$, e lo sbaglio quasi triplica. Per lo sbaglio complessivo, l'ordine delle
etichette decide la scelta in tutti i casi tranne uno: quando due etichette
riportano lo stesso numero, nessuna delle due premiscele è da preferire
all'altra, e vanno bene tutte e due.

Quel catalogo, però, era costruito apposta per prestarsi alla compressione,
con etichette che calano in fretta. Se le cinque etichette riportassero tutte
$3$, ad esempio, rimandarne indietro tre lascerebbe uno sbaglio di oltre il
settantasette per cento, e la risposta onesta al titolare sarebbe che gli
servono cinque barattoli.

C'è anche un limite più insidioso, perché il calcolo si porta a termine lo
stesso, ma il risultato non serve. Il procedimento rende piccolo lo sbaglio
sull'intero catalogo, e questo va bene finché tutte le tinte hanno la stessa
importanza. Se però una tinta è il colore del marchio di un cliente e deve
riuscire perfetta, la coppia migliore è un'altra, e il procedimento non la
trova. Lo stesso accade quando del catalogo si conosce solo una parte, con
alcune caselle lasciate in bianco: le etichette andrebbero calcolate su dati
che non si hanno.

`````

`````{tab} Superiore

Sia $\mathbf{A}\in\mathbb{R}^{m\times n}$ di rango $r$, con decomposizione ai
valori singolari $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$.
Indicando con $\mathbf{u}_i$ e $\mathbf{v}_i$ le colonne di $\mathbf{U}$ e
$\mathbf{V}$, cioè i vettori singolari sinistri e destri (ortonormali, perché
le due matrici sono ortogonali), la stessa decomposizione si scrive come somma
di $r$ termini di rango uno,

$$
\mathbf{A} = \sum_{i=1}^{r} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top ,
\qquad \sigma_1\ge\sigma_2\ge\dots\ge\sigma_r>0 ,
$$

ed è questa la forma che serve qui. Per $k<r$ chiamiamo **troncamento di
rango $k$** la somma parziale $\mathbf{A}_k = \sum_{i\le k}
\sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top$, che ha rango esattamente $k$:
infatti $\mathbf{A}_k\mathbf{v}_j = \sigma_j\mathbf{u}_j$ per $j\le k$, e
quindi la sua immagine contiene $k$ vettori indipendenti.

**Teorema di Schmidt-Eckart-Young-Mirsky.** Per ogni $\mathbf{B}$ con
$\operatorname{rank}(\mathbf{B})\le k$,

$$
\lVert\mathbf{A}-\mathbf{B}\rVert_F \ \ge\
\lVert\mathbf{A}-\mathbf{A}_k\rVert_F = \sqrt{\sum_{i>k}\sigma_i^2},
\qquad
\lVert\mathbf{A}-\mathbf{B}\rVert_2 \ \ge\
\lVert\mathbf{A}-\mathbf{A}_k\rVert_2 = \sigma_{k+1},
$$

dove $\lVert\cdot\rVert_F$ è la norma di Frobenius, cioè la radice della somma
dei quadrati di tutti gli elementi, e $\lVert\cdot\rVert_2$ è la norma
spettrale, cioè l'allungamento massimo. Eckart e Young dimostrano il caso della
norma di Frobenius {cite}`eckart1936approximation`; nel 1960 Mirsky mostra che
lo stesso $\mathbf{A}_k$ minimizza qualunque norma invariante per
trasformazioni ortogonali {cite}`mirsky1960symmetric`, e quindi che il
troncamento non è legato a un modo particolare di misurare l'errore.

L'unicità del minimo, invece, dipende dalla norma, e i due casi vanno tenuti
distinti. In norma di Frobenius il minimo è unico se e solo se
$\sigma_k > \sigma_{k+1}$: a valori singolari uguali, il sottospazio da
conservare non è determinato. In norma spettrale i minimi sono quasi sempre
infiniti, perché conta soltanto il residuo più grande. Ad esempio, per
$\mathbf{A} = \operatorname{diag}(2,1)$ e $k=1$, ogni matrice
$\mathbf{B} = \operatorname{diag}(c,0)$ con $c\in[1,3]$ ha rango uno e lascia
$\lVert\mathbf{A}-\mathbf{B}\rVert_2 = 1 = \sigma_2$, mentre in norma di
Frobenius è ottimo soltanto $c=2$.

Per la norma spettrale la dimostrazione è un conteggio di dimensioni, e mostra
da dove venga $\sigma_{k+1}$. Se $\operatorname{rank}(\mathbf{B})\le k$, allora
$\dim\ker(\mathbf{B})\ge n-k$, mentre lo span di
$\mathbf{v}_1,\dots,\mathbf{v}_{k+1}$ ha dimensione $k+1$. Poiché
$(n-k)+(k+1)>n$, la formula di Grassmann
($\dim(U\cap W)\ge\dim U+\dim W-n$) garantisce che il nucleo e lo span abbiano
un'intersezione non banale, da cui prendiamo un vettore unitario $\mathbf{w}$.
Allora $(\mathbf{A}-\mathbf{B}) \mathbf{w} = \mathbf{A}\mathbf{w}$. Poiché
$\mathbf{w}$ appartiene allo span dei primi $k+1$ vettori singolari destri,
che sono ortonormali, per l'identità di Parseval vale
$\sum_{i\le k+1}(\mathbf{v}_i^\top\mathbf{w})^2 =
\lVert\mathbf{w}\rVert_2^2 = 1$; ne segue

$$
\lVert\mathbf{A}\mathbf{w}\rVert_2^2
= \sum_{i\le k+1}\sigma_i^2\,(\mathbf{v}_i^\top\mathbf{w})^2
\ \ge\ \sigma_{k+1}^2 \sum_{i\le k+1}(\mathbf{v}_i^\top\mathbf{w})^2
= \sigma_{k+1}^2 .
$$

D'altra parte, per definizione di norma spettrale,
$\lVert\mathbf{A}-\mathbf{B}\rVert_2 \ge \lVert(\mathbf{A}-\mathbf{B})
\mathbf{w}\rVert_2$. Pertanto nessuna matrice di rango $k$ scende sotto
$\sigma_{k+1}$, e il troncamento raggiunge esattamente questo valore.

Se ne ricava anche un controllo riga per riga, utile quando le righe sono i
casi di una tabella: la riga $j$-esima di $\mathbf{A}-\mathbf{A}_k$ ha norma
$\lVert(\mathbf{A}-\mathbf{A}_k)^\top\mathbf{e}_j\rVert_2 \le
\lVert\mathbf{A}-\mathbf{A}_k\rVert_2 = \sigma_{k+1}$, dove $\mathbf{e}_j$ è il
vettore che vale uno nella posizione $j$ e zero altrove.

Dal teorema discendono tre fatti che ricorrono continuamente. La PCA è il
troncamento della decomposizione della matrice dei dati centrata per colonne.
I vettori singolari destri di $\mathbf{X}$ sono gli autovettori di
$\mathbf{X}^\top\mathbf{X}$, cioè della covarianza campionaria a meno di un
fattore costante, che non cambia gli autovettori; la via spettrale e quella dei
valori singolari danno quindi gli stessi assi, e la {doc}`sezione sulla
riduzione di dimensionalità </MachineLearning/riduzione-clustering>` segue la
prima. Senza il centraggio si ottiene invece il miglior sottospazio passante
per l'origine, che in generale è diverso.

Il rango numerico è lo stesso troncamento visto dalla parte opposta: azzerare
i $\sigma_i$ inferiori a una soglia $\tau$ significa sostituire $\mathbf{A}$
con il troncamento che dista da essa meno di $\tau$ in norma spettrale. In
norma di Frobenius, invece, la distanza è $\sqrt{\sum_{i>k}\sigma_i^2}$, e può
superare $\tau$ di quanto si vuole.

Infine, un collo di bottiglia lineare addestrato su un errore quadratico ha in
$\mathbf{A}_k$ il proprio ottimo globale. Un risultato ulteriore, dovuto a
Baldi e Hornik {cite}`baldi1989neural`, descrive la forma della superficie
dell'errore attorno a quell'ottimo: non ci sono minimi locali spuri, perché
ogni altro punto critico è una sella, cioè un punto da cui in una
direzione si scende e in un'altra si sale. Il risultato poggia su due ipotesi,
che la covarianza abbia rango pieno e che i suoi autovalori siano tutti
distinti; gli autori le consideravano poco restrittive, e nel 1989 lo erano.

La soluzione è determinata solo a meno di un cambio di base nello spazio
compresso intermedio, detto *latente*: $\mathbf{W}_2 = \mathbf{V}_k\mathbf{C}$
e $\mathbf{W}_1 = \mathbf{C}^{-1}\mathbf{V}_k^\top$, con $\mathbf{C}$
invertibile qualsiasi. Un autoencoder lineare ritrova quindi il sottospazio
della PCA, ma non i suoi assi.

Da ciò non segue che la discesa del gradiente raggiunga l'ottimo, e gli autori
lo precisano: anche su una superficie senza minimi locali l'ottimizzazione può
arrestarsi in una sella. In pratica, però, accade di rado, perché la direzione
calcolata su pochi campioni non è il gradiente esatto, e il rumore che contiene
allontana dalla sella. Quanto alle ipotesi di Baldi e Hornik, oggi quella del
rango pieno spesso non vale: ogni volta che i casi sono meno delle
caratteristiche, e anche quando i casi sono abbastanza ma le direzioni vere
sono poche, come in una matrice di quaranta righe e dodici colonne con cinque
valori singolari non nulli.

Il troncamento ha due limiti precisi. Se lo spettro non decade, il teorema
resta vero ma diventa inutile: con tutti i $\sigma_i$ uguali l'errore relativo
del troncamento è $\sqrt{(r-k)/r}$, cioè quasi tutto. Inoltre il teorema vale
per la norma di Frobenius calcolata su tutte le celle. Se la somma riguarda un
sottoinsieme di celle (le sole osservate), o pesa le celle in modo diverso, il
minimo non è più il troncamento, e il problema non ha più una soluzione in
forma chiusa. Per questa ragione la fattorizzazione delle matrici di
valutazioni si stima per discesa del gradiente, invece che con una
decomposizione, come spiega la {doc}`sezione sul filtraggio collaborativo
</SistemiRaccomandazione/filtraggio-collaborativo>`.

`````

Per verificare il teorema costruiamo una matrice di cui conosciamo in anticipo
i valori singolari, e controlliamo che l'errore del troncamento sia quello
previsto.

```python
import numpy as np
rng = np.random.default_rng(0)

# quaranta tinte, dodici pigmenti, cinque premiscele di peso deciso
pesi = np.array([10.0, 6.0, 2.0, 0.5, 0.2])
U0, _ = np.linalg.qr(rng.normal(size=(40, 5)))
V0, _ = np.linalg.qr(rng.normal(size=(12, 5)))
C = U0 @ np.diag(pesi) @ V0.T

U, s, Vt = np.linalg.svd(C, full_matrices=False)
# il segno dei vettori singolari dipende dalla libreria: lo si fissa (la
# componente più grande di ogni u_i positiva), così i sorteggi sono gli stessi
segni = np.sign(U[np.abs(U).argmax(axis=0), np.arange(U.shape[1])])
U, Vt = U * segni, Vt * segni[:, None]
print(np.round(s[:6], 6))            # -> [10.  6.  2.  0.5 0.2 0. ]

k = 2
C_k = (U[:, :k] * s[:k]) @ Vt[:k]
print(round(np.linalg.norm(C - C_k, 'fro'), 4),
      round(np.sqrt((s[k:] ** 2).sum()), 4))          # -> 2.0712 2.0712
print(round(np.linalg.norm(C - C_k, 2), 4), round(s[k], 4))   # -> 2.0 2.0
print(round(np.linalg.norm(C - C_k, axis=1).max(), 4))        # -> 0.8463
print(round(np.linalg.norm(C, 'fro'), 4))                     # -> 11.8444

# tenere la prima e la terza invece delle prime due
sel = [0, 2]
print(round(np.linalg.norm(C - (U[:, sel] * s[sel]) @ Vt[sel], 'fro'), 4))

# duemila vicine di rango 2, sempre più vicine: nessuna sotto 2.0712
B0, D0 = U[:, :k] * s[:k], Vt[:k]
for eps in (0.05, 0.01, 0.001):
    print(eps, round(min(np.linalg.norm(
        C - (B0 + eps * rng.normal(size=B0.shape))
          @ (D0 + eps * rng.normal(size=D0.shape)), 'fro')
        for _ in range(2000)), 4))

# lo stesso troncamento su uno spettro piatto
Z = U0 @ np.diag(np.full(5, 3.0)) @ V0.T
Uz, sz, Vtz = np.linalg.svd(Z, full_matrices=False)
Z_k = (Uz[:, :k] * sz[:k]) @ Vtz[:k]
print(round(np.linalg.norm(Z - Z_k, 'fro') / np.linalg.norm(Z, 'fro'), 4),
      round(np.linalg.norm(C - C_k, 'fro') / np.linalg.norm(C, 'fro'), 4))
```

```text
[10.   6.   2.   0.5  0.2  0. ]
2.0712 2.0712
2.0 2.0
0.8463
11.8444
6.0241
0.05 2.3676
0.01 2.0836
0.001 2.0714
0.7746 0.1749
```

L'errore complessivo coincide con la radice della somma dei quadrati dei valori
singolari scartati, e l'errore sulla riga peggiore resta sotto
$\sigma_{k+1}$. Conservando la prima e la terza direzione invece delle prime
due, l'errore quasi triplica, e nessuna delle duemila alternative vicine scende
sotto il minimo: più le alternative si avvicinano alla coppia migliore, più il
loro errore si avvicina a quello minimo.

Con i valori singolari tutti uguali, invece, conservare due direzioni su
cinque fa perdere il $77{,}5\%$ della matrice, contro il $17{,}5\%$ dello
spettro decrescente: in quel caso non c'è niente da comprimere.

## Quando le soluzioni ugualmente buone sono più di una

Negli esempi visti finora il problema dei minimi quadrati aveva una soluzione
sola. Le soluzioni diventano però infinite ogni volta che le colonne di
$\mathbf{A}$ sono linearmente dipendenti: ad esempio, quando una grandezza è
misurata due volte in unità diverse, quando un totale è registrato accanto ai
suoi addendi, o quando a una variabile indicatrice per ogni categoria si
aggiunge l'intercetta. Nei dati reali il caso è frequente, e ancora più
frequente è la sua versione approssimata, con colonne quasi dipendenti. Un
metodo che davanti a infinite soluzioni si arresta non serve a niente: ne serve
uno che ne scelga una e dichiari quale.

`````{tab} Elementare

Che cosa si risponde a un cliente quando le ricette che vanno bene sono più di
una? Al bancone il caso nasce da un difetto di magazzino: due dei barattoli
contengono in realtà lo stesso colore, acquistato da due fornitori diversi. In
questo caso le dosi che danno la miscela migliore non sono più una sola. Un
litro dal primo e niente dal secondo, niente dal primo e un litro dal secondo,
mezzo e mezzo, tre quarti e un quarto: la tinta che si ottiene è sempre la
stessa, e lo scarto dal colore chiesto è identico.

Fra risposte ugualmente buone bisogna sceglierne una, e una regola
ragionevole è distribuire le dosi invece di concentrarle. Si sommano i quadrati
delle dosi e [si tiene la ricetta che dà il totale più piccolo]{.pt-matita}.
Ad esempio, mezzo e mezzo dà $0{,}25 + 0{,}25$, cioè $0{,}50$, mentre un litro
da un solo barattolo dà $1$, il doppio. Sono gli stessi quadrati che producono
l'ombra, e penalizzano le ricette che esagerano in un punto solo. Si tratta di
una convenzione, e il titolare è libero di preferirne un'altra; le librerie di
calcolo che usiamo, però, restituiscono questa senza dichiararlo.

Questa ricetta si ottiene con il procedimento del catalogo, applicato al
contrario. Là ogni premiscela aveva un peso, che diceva di quanto un litro di
quella premiscela sposta il colore; qui si parte dallo spostamento necessario e
si cerca la quantità da versare, e quindi si divide per il peso invece di
moltiplicare. Di una premiscela di peso grande bastano poche gocce, perché
sposta molto il colore; di una di peso piccolo servono litri. In particolare,
una premiscela di peso zero non sposta niente: qualunque dose se ne metta, il
colore resta lo stesso, e la si lascia fuori dalla ricetta. Se i barattoli
sono tutti diversi, la ricetta migliore è una sola, e il procedimento
restituisce quella.

Una seconda strada mostra che la regola non è arbitraria. Si chiede al calcolo
di non esagerare con le dosi, imponendo una penalità sui litri usati, e poi la
si riduce un po’ alla volta: la ricetta si avvicina a quella con le dosi
distribuite e, riducendo ancora la penalità, la raggiunge.

Il vantaggio della regola si vede quando i due barattoli sono quasi uguali, ma
non del tutto. In senso stretto la ricetta migliore torna allora a essere una
sola, e prescrive decine di migliaia di litri dal primo barattolo e, dal
secondo, una dose negativa, cioè vernice da togliere: un'operazione che in un
colorificio non esiste.

Il calcolo, però, risponde a una domanda che nessuno ha posto, perché la
differenza fra i due barattoli è più piccola dell'imprecisione con cui li si è
misurati. Bisogna quindi dichiarare una soglia: sotto di essa due barattoli si
considerano lo stesso barattolo, e la ricetta torna quella con le dosi
distribuite. È lo stesso metodo del catalogo, cioè scartare le premiscele di
peso trascurabile.

`````

`````{tab} Superiore

Data $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, la
**pseudoinversa di Moore-Penrose** è

$$
\mathbf{A}^{+} = \mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top ,
$$

dove $\boldsymbol{\Sigma}^{+}$ si ottiene trasponendo $\boldsymbol{\Sigma}$,
sostituendo ogni $\sigma_i>0$ con $1/\sigma_i$ e lasciando a zero gli altri
elementi. Nel 1955 Penrose la caratterizza come l'unica matrice che soddisfa
quattro identità {cite}`penrose1955generalized`:
$\mathbf{A}\mathbf{A}^{+}\mathbf{A} = \mathbf{A}$,
$\mathbf{A}^{+}\mathbf{A}\mathbf{A}^{+} = \mathbf{A}^{+}$, e la simmetria dei
due prodotti $\mathbf{A}\mathbf{A}^{+}$ e $\mathbf{A}^{+}\mathbf{A}$, che sono
rispettivamente il proiettore ortogonale sull'immagine di $\mathbf{A}$ e quello
sul complemento ortogonale del suo nucleo. Se $\mathbf{A}$ è invertibile,
$\mathbf{A}^{+}=\mathbf{A}^{-1}$; se ha rango pieno per colonne,
$\mathbf{A}^{+} = (\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$, che è la
formula delle equazioni normali.

Nei minimi quadrati, il vettore $\hat{\mathbf{x}} = \mathbf{A}^{+}\mathbf{b}$
è, fra tutti i minimizzatori di $\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert_2$,
quello di norma $\lVert\mathbf{x}\rVert_2$ minima. La pseudoinversa tratta così
insieme i due casi incontrati finora. Con più righe che colonne il minimo
dell'errore in generale non vale zero (vale zero solo se $\mathbf{b}$
appartiene all'immagine), e la pseudoinversa fornisce la proiezione; con un
nucleo non banale i minimizzatori formano l'insieme
$\hat{\mathbf{x}}+\ker(\mathbf{A})$, e [la pseudoinversa sceglie il
rappresentante ortogonale al nucleo]{.pt-matita}.

La pseudoinversa è legata anche alla regolarizzazione:

$$
\lim_{\lambda\to 0^{+}}
(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top
= \mathbf{A}^{+} .
$$

Il termine $\lambda\mathbf{I}$ è la penalità ridge, che limita la grandezza
dei coefficienti e che la {doc}`sezione su overfitting e validazione
</MachineLearning/overfitting-validazione>` tratta per esteso. Se la penalità
svanisce si ottiene la soluzione di norma minima: la pseudoinversa ammette
quindi una lettura statistica, come limite di un modello regolarizzato, invece
che come semplice ripiego algebrico.

L'applicazione $\mathbf{A}\mapsto\mathbf{A}^{+}$ non è continua nei punti in
cui il rango cambia. Se un valore singolare vale $\varepsilon$ invece di zero,
il suo reciproco vale $1/\varepsilon$, e la soluzione di norma minima diventa
arbitrariamente grande; il limite di quelle soluzioni per $\varepsilon\to 0$
non è la soluzione della matrice di rango carente.

Per questo tutte le implementazioni troncano. Ad esempio, `numpy.linalg.pinv`
azzera i $\sigma_i$ inferiori a `rcond` volte $\sigma_{\max}$, cioè calcola la
pseudoinversa di un troncamento $\mathbf{A}_k$ invece che di $\mathbf{A}$. Il
legame con il teorema di Schmidt-Eckart-Young-Mirsky è diretto: l'unica
pseudoinversa numericamente sensata è quella di un troncamento. Il nome stesso
del parametro esprime questa scelta, perché `rcond` è il reciproco del
condizionamento che si accetta. Fissarlo a $10^{-4}$, per esempio, significa
scartare ogni direzione il cui valore singolare è inferiore a
$10^{-4}\sigma_{\max}$, cioè per cui $\sigma_{\max}/\sigma_i>10^{4}$.

`````

Per ottenere un sistema con infinite soluzioni ugualmente buone basta
aggiungere all'esempio degli appartamenti una colonna che ne ripete un'altra:
il numero di stanze, calcolato come un venticinquesimo dei metri quadri.

```python
import numpy as np
# continua dal blocco precedente (mq, prezzo, A)
A2 = np.column_stack([np.ones(5), mq, mq / 25.0])
print(np.linalg.matrix_rank(A2))                      # -> 2, non 3

x = np.linalg.pinv(A2) @ prezzo
print(np.round(x, 4), round(np.linalg.norm(x), 4))
# -> [26.9339  2.1949  0.0878] 27.0233

alt = x + 200.0 * np.array([0.0, 1 / 25.0, -1.0])     # nel nucleo di A2
print(round(np.linalg.norm(A2 @ x - prezzo), 5),
      round(np.linalg.norm(A2 @ alt - prezzo), 5),
      round(np.linalg.norm(alt), 4))      # -> 5.17627 5.17627 201.9759

for lam in (1.0, 1e-2, 1e-4, 1e-6):                   # il limite ridge
    xl = np.linalg.solve(A2.T @ A2 + lam * np.eye(3), A2.T @ prezzo)
    print(lam, round(np.linalg.norm(xl - x), 6))
# -> 1.0 20.310268 | 0.01 0.803555 | 0.0001 0.00828 | 1e-06 8.3e-05

# la colonna quasi doppione, che il rango numerico non vede più
A3 = A2.copy()
A3[:, 2] += 1e-6 * np.array([1., -1., 1., -1., 1.])
print(np.linalg.matrix_rank(A3))                      # -> 3
print(np.round(np.linalg.pinv(A3) @ prezzo, 1))
# -> [ 2.7100000e+01  7.3378800e+04 -1.8344156e+06]
print(np.round(np.linalg.pinv(A3, rcond=1e-4) @ prezzo, 4))
# -> [26.9339  2.1949  0.0878]
```

I due vettori `x` e `alt` lasciano lo stesso errore, $5{,}17627$ tutti e due.
Li distingue la norma, cioè la radice della somma dei quadrati dei
coefficienti, che vale $27{,}02$ per il primo e $201{,}98$ per il secondo, e la
pseudoinversa restituisce il primo. La regolarizzazione ridge arriva alla
stessa soluzione per un'altra via: mentre la penalità si riduce di sei ordini
di grandezza, la distanza dalla soluzione di norma minima scende da $20{,}31$ a
$8{,}3\cdot 10^{-5}$.

La matrice `A3`, invece, differisce dalla precedente per un milionesimo, ma
viene trattata come se le sue tre colonne portassero informazioni distinte, e
la soluzione di norma minima passa a coefficienti dell'ordine del milione.
Dichiarando una soglia si ritrova, a meno di due milionesimi, la soluzione di
prima. Per questo `lstsq` accetta un `rcond`; anche il valore predefinito, del
resto, è una soglia, scelta da chi ha scritto la libreria e non da chi la usa.

## In molte dimensioni quasi tutto è perpendicolare

Quando le dimensioni sono molte, l'ortogonalità si comporta in un modo che
nello spazio di tutti i giorni non si osserva. Su questo comportamento si
fonda un'ipotesi che spiega le rappresentazioni interne dei modelli, cioè le
liste di numeri con cui una rete descrive ciò che riceve in ingresso.

`````{tab} Elementare

Sul foglio, due frecce di lunghezza uno con direzioni scelte a caso hanno un
prodotto scalare vicino a uno, o a meno uno, molto più spesso che vicino a
zero: misurate in questo modo, sono quasi allineate, o quasi opposte, più
spesso che quasi perpendicolari. Al crescere delle dimensioni la situazione
cambia, e cambia in fretta. [In uno spazio a mille dimensioni due direzioni
prese a caso sono quasi sempre quasi perpendicolari]{.pt-matita}: il loro
prodotto scalare, misurato su vettori di lunghezza uno, in valore assoluto vale
in media due centesimi e mezzo, mentre nello spazio a tre dimensioni vale in
media mezzo.

La ragione si intuisce pensando a quante occasioni hanno le frecce di essere
diverse. Per puntare nella stessa direzione, due frecce devono concordare su
tutte le coordinate contemporaneamente; con mille coordinate scelte a caso, un
accordo su tutte è un colpo di fortuna astronomico. Il prodotto scalare è la
somma di mille contributi, metà positivi e metà negativi, che si compensano
quasi perfettamente.

La conseguenza pratica è che in mille dimensioni si possono sistemare molte più
di mille direzioni, tutte quasi perpendicolari fra loro: se si rinuncia alla
perpendicolarità esatta e ci si accontenta di «quasi», il numero di direzioni
che lo spazio può ospitare cresce enormemente. Su questo si basa l'ipotesi che
spiega come una rete possa rappresentare, in uno spazio di poche migliaia di
dimensioni, molti più concetti che dimensioni: a ciascuno corrisponderebbe una
propria lista di numeri, cioè una propria direzione, e finché le direzioni
restano quasi perpendicolari i concetti si confonderebbero poco fra loro. La
{doc}`sezione sull'interpretabilità meccanicistica
</Interpretabilita/attribuzione-e-meccanicistica>` racconta che cosa succede
quando invece i concetti si disturbano a vicenda.

Ne viene però anche un avvertimento, ed è il punto in cui questa materia
inganna di più: l'intuizione costruita su tre dimensioni sbaglia in modo
sistematico, e non di poco. Ciò che nel piano sembra raro, come due direzioni
quasi perpendicolari, in uno spazio con molte dimensioni è la norma, e ciò che
nel piano sembra normale, come due direzioni quasi allineate, lì non capita mai
per caso. Quando un ragionamento su uno spazio con molte dimensioni si basa su
un disegno fatto sul foglio, conviene rifarlo con i numeri.

`````

`````{tab} Superiore

Siano $\mathbf{u},\mathbf{v}$ due vettori unitari indipendenti, distribuiti
uniformemente sulla sfera $S^{d-1}$. Il loro coseno $\mathbf{u}^\top\mathbf{v}$
ha media nulla e varianza $1/d$, e quindi deviazione standard $1/\sqrt{d}$. Per
$d$ grande il valore atteso del suo modulo è asintotico a
$\sqrt{2/(\pi d)}\approx 0{,}8/\sqrt{d}$, mentre in tre dimensioni vale
esattamente $1/2$. La concentrazione è esponenziale: per ogni $\varepsilon>0$

$$
\Pr\big[\,|\mathbf{u}^\top\mathbf{v}| > \varepsilon\,\big]
\le 2\,e^{-d\varepsilon^2/2},
$$

e da questa stima, con la disuguaglianza dell'unione applicata a tutte le
coppie, segue che si possono collocare $N$ direzioni con coseni tutti sotto
$\varepsilon$ finché $N \lesssim e^{d\varepsilon^2/4}$, cioè un numero di
direzioni esponenziale nella dimensione. La stessa stima è alla base del lemma
di Johnson-Lindenstrauss sulle proiezioni casuali che conservano
approssimativamente le distanze.

Per il deep learning le conseguenze sono due, e vanno considerate insieme. La
prima è che [uno spazio di rappresentazione a $d$ dimensioni può ospitare molte
più di $d$ feature distinguibili, purché si accetti una piccola sovrapposizione
fra loro]{.pt-matita}: è l’**ipotesi della sovrapposizione** (*superposition
hypothesis*), che la {doc}`sezione sull'interpretabilità meccanicistica
</Interpretabilita/attribuzione-e-meccanicistica>` discute per esteso.

La seconda è un avvertimento sulla geometria in alta dimensione: l'intuizione
tridimensionale sbaglia sistematicamente, perché le grandezze tipiche
(distanze, angoli, volumi vicino alla superficie) si concentrano attorno a
valori che nel piano non si osservano mai.

`````

```python
import numpy as np
rng = np.random.default_rng(0)

for d in (3, 100, 1000):
    V = rng.normal(size=(3000, d))
    V /= np.linalg.norm(V, axis=1, keepdims=True)   # sulla sfera unitaria
    G = V @ V.T
    np.fill_diagonal(G, 0.0)                        # via i coseni di un
                                                    # vettore con sé stesso
    print(d, round(abs(G).mean(), 4), round(abs(G).max(), 3),
          round(1 / np.sqrt(d), 4))
# -> 3    0.4998 1.0   0.5774
# -> 100  0.0799 0.477 0.1
# -> 1000 0.0252 0.166 0.0316
```

```{figure} ../figures/quasi-perpendicolari.svg
:name: fig-quasi-perpendicolari
:alt: "Tre istogrammi affiancati, con la stessa scala verticale da zero a cento per cento, mostrano come si distribuisce il coseno fra due direzioni sorteggiate a caso. A sinistra, in tre dimensioni, le venti fasce sono tutte alte uguali, un tappeto piatto al cinque per cento: ogni valore del coseno è ugualmente probabile, e il coseno medio vale zero virgola cinquanta. Al centro, in cento dimensioni, le fasce calano da sinistra a destra e dopo la sesta non ce n'è quasi più nessuna: il coseno medio vale zero virgola zero otto. A destra, in mille dimensioni, resta un picco solo appoggiato allo zero, alto quasi il novanta per cento, e il coseno medio vale zero virgola zero tre. Sotto ogni istogramma, la quota di coppie con coseno sotto un decimo: dieci per cento in tre dimensioni, sessantotto in cento, novantanove virgola otto in mille."
:width: 100%

Il coseno fra due direzioni estratte a caso, misurato su tremila direzioni per
ogni spazio e diviso in venti fasce. In tre dimensioni le fasce sono tutte
ugualmente piene, cioè il coseno è uniforme (gli angoli no: quelli vicini al
retto sono più frequenti); in mille ne resta piena una sola, appoggiata allo
zero, e il 99,8% delle coppie sta sotto un decimo.
```

La media dei coseni, da sola, non distingue una distribuzione che si è spostata
da una che si è ristretta, e la {numref}`fig-quasi-perpendicolari` mostra che
si tratta del secondo caso. Consideriamo tremila direzioni estratte a caso in
mille dimensioni, cioè tre volte più direzioni che dimensioni. Fra i quattro
milioni e mezzo di coppie possibili, la più allineata ha coseno $0{,}166$, che
corrisponde a un angolo di poco più di ottanta gradi. Tremila direzioni in tre
dimensioni danno invece un coseno massimo di $1{,}0$: lì lo spazio non basta, e
due direzioni finiscono per sovrapporsi.

La stessa abbondanza di direzioni rende plausibile un'operazione che a prima
vista sembra azzardata: sommare due informazioni diverse negli stessi numeri,
invece di tenerle in caselle separate. Se i due vettori puntano in direzioni
quasi perpendicolari, la somma li contiene tutti e due, e ciascuno disturba
l'altro di poco (in mille dimensioni, di quei due centesimi e mezzo); una rete
può quindi imparare a distinguerli. Ad esempio, il Transformer somma
all'embedding di una parola la codifica della sua posizione, come racconta la
{doc}`sezione sull'architettura del Transformer </Transformers/architettura>`.
Gli autori motivano questa scelta con la dimensione, non con la
perpendicolarità: i due vettori hanno lo stesso numero di componenti,
$d_{\text{model}}$, e quindi si possono sommare {cite}`vaswani2017attention`.

## In pratica, con NumPy

```python
import numpy as np

A = np.column_stack([np.ones(5), np.array([55., 70., 85., 100., 120.])])
b = np.array([148., 182., 210., 250., 290.])

np.linalg.lstsq(A, b, rcond=None)[0]   # la via consigliata: minimi quadrati
np.linalg.qr(A)                        # Q ortonormale, R triangolare
np.linalg.cond(A)                      # quanto il problema è delicato

P = A @ np.linalg.inv(A.T @ A) @ A.T   # il proiettore, da guardare non da usare
np.allclose(P @ P, P)                  # proiettare due volte -> True

np.linalg.svd(A, full_matrices=False)  # U, valori singolari, V trasposta
np.linalg.pinv(A)                      # la pseudoinversa, troncata a rcond
```

Costruire il proiettore per esteso è utile come esercizio, ma nelle
applicazioni non va mai fatto: richiede $\Theta(m^2 n)$ operazioni, e l'inversa
che compare nella sua formula è quella di $\mathbf{A}^\top\mathbf{A}$, cioè il
passaggio che eleva al quadrato il condizionamento. Si usa invece `lstsq`, e se
serve la proiezione la si ottiene come `A @ coefficienti`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Due direzioni sono perpendicolari quando il loro prodotto scalare vale zero:
  spostarsi lungo una non ti sposta nemmeno di un millimetro lungo l'altra.
  Questo però non vuol dire che due grandezze misurate lungo quelle direzioni
  non abbiano alcun legame. Con direzioni perpendicolari e di lunghezza uno,
  ogni coefficiente si ottiene con un prodotto scalare, senza risolvere alcun
  sistema.
- La proiezione è l'ombra con il sole a picco: ogni vettore si scompone in un
  solo modo nella somma della parte che giace nella direzione scelta e della
  parte perpendicolare a essa. La media aritmetica è l'ombra delle misure sulla
  direzione in cui sono tutte uguali, e per questo gli scarti dalla media si
  compensano.
- Quando il colore chiesto non si può ottenere, si prende il più vicino fra
  quelli possibili, cioè l'ombra. Si sa di aver trovato la soluzione quando
  l'errore rimasto è perpendicolare a tutto ciò che si poteva preparare: se non
  lo fosse, spostandosi si migliorerebbe ancora.
- Con colonne quasi allineate i calcoli diventano un esercizio di
  equilibrismo, e la formula più immediata, quella delle equazioni normali,
  peggiora le cose perché eleva al quadrato il numero di condizionamento. I
  rimedi sono due: centrare le colonne dei dati, ma non quella degli uni (basta
  una riga di codice), e raddrizzarle togliendo a ciascuna l'ombra sulle
  precedenti, come fanno Gram-Schmidt e la scomposizione QR.
- Quando di una tabella si può conservare solo una parte, la parte migliore si
  ottiene ordinando le direzioni per importanza e tenendo le prime: nessun'altra
  scelta si avvicina di più alla tabella. Lo sbaglio si conosce in anticipo dai
  pesi scartati: si eleva al quadrato ciascuno, si sommano i quadrati e si
  estrae la radice. C'è un limite anche per ogni singola riga: nessuna sbaglia
  più del peso più grande fra quelli scartati. Se i pesi sono tutti simili non
  c'è niente da guadagnare, e se alcune caselle mancano il calcolo non vale più.
- Quando le ricette ugualmente buone sono più di una, si tiene quella che
  distribuisce le dosi invece di concentrarle, cioè quella con la somma dei
  quadrati più piccola. Due direzioni quasi identiche vanno contate come una
  sola, sotto una soglia che qualcuno deve dichiarare.
- In uno spazio con molte dimensioni due direzioni prese a caso sono quasi
  sempre quasi perpendicolari, e le direzioni quasi perpendicolari fra loro
  possono essere molte più delle dimensioni. Su questo si basa l'ipotesi che
  spiega come un modello possa assegnare una direzione propria a un numero
  enorme di concetti.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- $\mathbf{u}^\top\mathbf{v}=0$ definisce l'ortogonalità; una base
  ortonormale dà i coefficienti come prodotti scalari, e una matrice ortogonale
  soddisfa $\mathbf{Q}^{-1}=\mathbf{Q}^\top$, conserva le norme e ha
  $\kappa_2=1$.
- $\operatorname{proj}_{\mathbf{a}}(\mathbf{b}) =
  \frac{\mathbf{a}^\top\mathbf{b}}{\mathbf{a}^\top\mathbf{a}}\mathbf{a}$; con
  $\mathbf{a}=\mathbf{1}$ si ottiene la media campionaria, e la norma al
  quadrato del residuo è $n$ volte la varianza.
- Teorema della proiezione: $\hat{\mathbf{x}}$ minimizza
  $\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert_2$ se e solo se
  $\mathbf{A}^\top(\mathbf{b}-\mathbf{A}\hat{\mathbf{x}})=\mathbf{0}$, da cui
  le equazioni normali $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} =
  \mathbf{A}^\top\mathbf{b}$ e il proiettore
  $\mathbf{P}=\mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$, con
  $\mathbf{P}^2=\mathbf{P}=\mathbf{P}^\top$. La stessa condizione è
  l'annullamento del gradiente.
- Il procedimento di Gram-Schmidt ortonormalizza le colonne sottraendo a
  ciascuna le proiezioni sulle precedenti, e dà
  $\mathbf{A}=\mathbf{Q}\mathbf{R}$; la QR si preferisce alle equazioni normali
  perché $\kappa_2(\mathbf{A}^\top\mathbf{A})=\kappa_2(\mathbf{A})^2$. In
  aritmetica finita si usa la variante modificata o, meglio, le riflessioni di
  Householder.
- Schmidt-Eckart-Young-Mirsky: fra le matrici di rango $\le k$, il
  troncamento $\mathbf{A}_k=\sum_{i\le k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$
  minimizza ogni norma invariante per trasformazioni ortogonali, con
  $\lVert\mathbf{A}-\mathbf{A}_k\rVert_F=\sqrt{\sum_{i>k}\sigma_i^2}$ e
  $\lVert\mathbf{A}-\mathbf{A}_k\rVert_2=\sigma_{k+1}$. In Frobenius il
  minimo è unico se e solo se $\sigma_k>\sigma_{k+1}$; in norma spettrale i
  minimi sono in genere infiniti. Diventa inutile se lo spettro non decade, e
  cade se la norma è pesata o ristretta alle celle osservate.
- La pseudoinversa
  $\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top$ dà il
  minimizzatore di $\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert_2$ di norma
  minima, coincide con $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ a
  rango pieno per colonne ed è il limite della penalità ridge per
  $\lambda\to 0^{+}$. Non è continua dove il rango cambia: da qui il
  troncamento a `rcond`.
- Su $S^{d-1}$ il coseno fra due direzioni casuali ha deviazione standard
  $1/\sqrt{d}$ e code sub-gaussiane, quindi in $\mathbb{R}^d$ si collocano
  esponenzialmente molte direzioni quasi ortogonali: è il fondamento
  dell'ipotesi della sovrapposizione e delle proiezioni casuali.
```
`````

Le proiezioni hanno risolto il caso in cui i vincoli sono troppi, e la
pseudoinversa quello in cui sono troppo pochi, due casi che la {doc}`sezione
sui sistemi lineari </Matematica/sistemi-lineari>` si era limitata a
descrivere; i valori singolari, ordinati, hanno poi indicato che cosa
conservare quando non si può conservare tutto. Di quanto una trasformazione
lineare dilati o comprima le aree e i volumi lo dice, infine, un solo numero:
il determinante.
