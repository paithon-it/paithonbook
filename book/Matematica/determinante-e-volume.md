---
titolo_ricerca: "Determinante: quanto una matrice gonfia lo spazio"
descrizione: "Che cos'è il determinante: il numero che misura come una
  trasformazione cambia aree e volumi, come si calcola e come si usa nel cambio
  di variabile."
---
# Il determinante: quanto una trasformazione gonfia lo spazio

Il determinante è nato prima della matrice. Nel 1683 il matematico giapponese
Seki Takakazu calcola, per risolvere equazioni, quelli che oggi chiamiamo
determinanti, fino al quinto ordine. Dieci anni dopo, in una lettera a
l'Hôpital, Leibniz scrive la condizione perché tre equazioni lineari in due
incognite abbiano una soluzione comune, cioè che si annulli un determinante
$3\times 3$. Nessuno dei due, però, ha una parola per indicare la
tabella di numeri da cui quel valore si ricava. James Joseph Sylvester conierà
il termine «matrice» nel 1850, e la teoria delle matrici arriverà con Arthur
Cayley nel 1858.

Per un secolo e mezzo, quindi, si è calcolato il determinante di oggetti che
non avevano ancora un nome. Quel numero nasce per rispondere alla domanda che
la {doc}`sezione sui sistemi lineari </Matematica/sistemi-lineari>` ha lasciato
aperta: un sistema ha una soluzione, e ne ha una sola? Lo stesso numero ha
anche un significato geometrico, ancora più chiaro e anch'esso più antico della
parola «matrice». Già nel 1773 Lagrange trova che il volume del tetraedro che
ha per vertici l'origine e tre punti è un sesto di un determinante $3\times 3$
formato dalle loro coordinate. In generale il determinante dice per quale
fattore la trasformazione rappresentata dalla matrice moltiplica i volumi (nel
piano, le aree). Quando vale zero, i volumi si annullano: la trasformazione ha
schiacciato lo spazio.

## Un numero che misura un'area

```{figure} ../figures/determinante-area.svg
:name: fig-determinante-area
:alt: "Tre riquadri affiancati. Nel primo un quadratino unitario su una griglia, con i due lati disegnati come frecce e l'area annotata uguale a uno. Nel secondo lo stesso quadratino è diventato un parallelogramma di area cinque, e il quadratino di partenza resta tratteggiato accanto per il confronto. Nel terzo le due frecce cadono sulla stessa retta e il quadratino si riduce a un segmento spesso: l'area è zero, e l'annotazione dice che da lì non si torna indietro."
:width: 92%

Il quadretto di partenza, lo stesso quadretto dopo la trasformazione, e il caso
in cui la trasformazione lo appiattisce. Il valore assoluto del determinante è
il rapporto fra l'area finale e quella iniziale, e il segno dice se la figura è
stata anche specchiata; il determinante vale zero esattamente quando la figura
collassa.
```

`````{tab} Elementare

Prendi un foglio di gomma su cui è disegnato un quadretto di un centimetro di
lato, e tiralo. Il quadretto diventa un parallelogramma, e viene spontaneo
chiedersi per quale numero si è moltiplicata la sua area. La risposta, che
dipende da come
hai tirato il foglio, è il **determinante** di questa trasformazione, e la
{numref}`fig-determinante-area` mostra il quadretto prima e dopo.

Quel numero non dipende dal quadretto che hai scelto. Se sul foglio avessi
disegnato un'altra figura (un cerchio, una lettera, la sagoma di un gatto),
anche la sua area si sarebbe moltiplicata per lo stesso numero, perché il
foglio è
stirato allo stesso modo in ogni punto. [Un solo numero riassume l'effetto
della trasformazione su tutte le aree del piano]{.pt-matita}.

Il determinante ha quattro proprietà, e tutte discendono dal fatto che è un
fattore di area.

*Può essere negativo.* Se oltre a tirare il foglio lo ribalti, il ribaltamento
non cambia l'area, ma specchia il disegno: ciò che prima girava in senso orario
ora gira in senso antiorario. Il segno meno indica questo ribaltamento,
mentre il valore assoluto resta il fattore di area.

*Se vale zero, hai schiacciato tutto.* Uno stiramento che appiattisce il foglio
su una retta riduce ogni figura a un segmento, e l'area diventa zero. Da un
segmento non si può risalire al quadretto di partenza, quindi la
trasformazione non si può disfare. Nel linguaggio della {doc}`sezione sui
sistemi lineari <sistemi-lineari>`, è il caso di una matrice il cui nucleo non
contiene soltanto lo zero.

*In due stiramenti di fila i fattori si moltiplicano.* Se ad esempio il primo
raddoppia le aree e il secondo le triplica, i due insieme le moltiplicano per
sei. Da questo segue che disfare uno stiramento divide le aree per il suo
fattore. Lo stiramento seguito da quello che lo disfa, infatti, lascia il
foglio com'era, quindi i loro due fattori, moltiplicati, devono dare uno: se
una trasformazione moltiplica le aree per cinque, la sua inversa le divide per
cinque.

*In tre dimensioni il fattore riguarda il volume.* Un cubetto di un centimetro
di lato, stirato, diventa un solido obliquo, e il determinante dice per quale
numero si è moltiplicato il suo volume. Oltre le tre dimensioni non si può più
disegnare niente, ma il determinante si calcola ancora e conserva lo stesso
significato.

`````

`````{tab} Superiore

Per una matrice $\mathbf{A}\in\mathbb{R}^{2\times 2}$ il determinante è

$$
\det\mathbf{A} = \det\begin{pmatrix} a & b\\ c & d\end{pmatrix} = ad - bc ,
$$

ed è l’area con segno del parallelogramma generato dalle due colonne. Più in
generale, [in $\mathbb{R}^n$ il determinante è il volume con segno del
parallelepipedo generato dalle $n$ colonne]{.pt-matita}, e il suo valore
assoluto è il fattore di volume di ogni figura: se $S\subset\mathbb{R}^n$ ha
volume, allora
$\operatorname{vol}(\mathbf{A}S)=|\det\mathbf{A}|\,\operatorname{vol}(S)$. Per
vederlo si approssima $S$ con cubetti: la matrice trasforma ciascun cubetto in
un parallelepipedo di volume $|\det\mathbf{A}|$ volte il suo.

Tutte le proprietà del determinante discendono in modo diretto dalla sua
definizione assiomatica: il determinante è l'unica funzione
$\mathbb{R}^{n\times n}\to\mathbb{R}$ che sia **multilineare** nelle colonne,
**alternante** (cambia segno quando si scambiano due colonne) e
**normalizzata** ($\det\mathbf{I}=1$).

Consideriamo ad esempio il caso $n=2$, e scriviamo le colonne come
$a\mathbf{e}_1+c\mathbf{e}_2$ e $b\mathbf{e}_1+d\mathbf{e}_2$. Per la
multilinearità il determinante si scompone in quattro termini; due contengono
una colonna ripetuta e si annullano per l'alternanza, e restano
$ad\det(\mathbf{e}_1,\mathbf{e}_2)+cb\det(\mathbf{e}_2,\mathbf{e}_1)=ad-bc$,
perché il primo determinante vale uno per la normalizzazione e il secondo, che
ha le colonne scambiate, vale meno uno. Dagli assiomi seguono anche le
proprietà più usate:

$$
\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\,\det\mathbf{B},
\qquad
\det(\mathbf{A}^{-1}) = \frac{1}{\det\mathbf{A}},
\qquad
\det(\mathbf{A}^\top) = \det\mathbf{A},
$$

e, per uno scalare $\alpha$ in dimensione $n$, $\det(\alpha\mathbf{A}) =
\alpha^n\det\mathbf{A}$. Quest'ultima è una delle formule che si sbagliano più
spesso scrivendo a memoria: il fattore va all’$n$-esima potenza perché
lo scalare dilata tutte e $n$ le direzioni.

Il legame fra il determinante e il nucleo è dato dalla catena di equivalenze

$$
\det\mathbf{A} \neq 0
\;\Longleftrightarrow\;
\mathbf{A} \text{ invertibile}
\;\Longleftrightarrow\;
\ker(\mathbf{A}) = \{\mathbf{0}\}
\;\Longleftrightarrow\;
\operatorname{rank}(\mathbf{A}) = n ,
$$

e le quattro condizioni sono modi diversi di dire la stessa cosa.

Il determinante è legato infine allo spettro della matrice:
$\det\mathbf{A} = \prod_{i=1}^{n}\lambda_i$, il prodotto degli autovalori
contati con la loro molteplicità, e $|\det\mathbf{A}| = \prod_i \sigma_i$, il
prodotto dei valori singolari. La seconda uguaglianza rende evidente il
significato geometrico. Secondo la decomposizione ai valori singolari, infatti,
ogni trasformazione è la composizione di una rotazione (se serve, con una
riflessione), di una dilatazione lungo assi ortogonali con fattori $\sigma_i$ e
di un'altra rotazione (anche qui, se serve, con una riflessione). Rotazioni e
riflessioni non cambiano i volumi, perché il loro determinante vale $\pm 1$,
quindi il fattore di volume è il prodotto delle dilatazioni.

Come strumento di diagnosi, invece, $|\det|$ non dice nulla sul
condizionamento. La matrice $\operatorname{diag}(10^{-3},10^{3})$ ha
determinante $1$ e conserva le aree, ma è pessimamente condizionata, perché
comprime di un fattore mille in una direzione e dilata di un fattore mille
nell'altra. Il determinante è un prodotto, e in un prodotto un fattore quasi
nullo e uno molto grande si compensano.

`````

Il determinante si annulla esattamente quando la trasformazione perde qualche
direzione, e per questo è la risposta più compatta alla domanda
posta dai sistemi lineari, se la soluzione esista e sia una sola. Vale però
soltanto per le matrici quadrate: un sistema con più equazioni che incognite
non ha un determinante da calcolare, e in quel caso la domanda si sposta sul
rango.

```python
import numpy as np

A = np.array([[3.0, 1.0],
              [1.0, 2.0]])
print(np.linalg.det(A))              # 3*2 - 1*1 -> 5.000000000000001

specchio = np.array([[0.0, 1.0],     # scambia le due coordinate
                     [1.0, 0.0]])
print(np.linalg.det(specchio))       # ribalta senza deformare -> -1.0

# due trasformazioni di fila: i fattori si moltiplicano
print(round(np.linalg.det(A @ specchio), 6),
      round(np.linalg.det(A) * np.linalg.det(specchio), 6))   # -> -5.0 -5.0

# seconda colonna = doppio della prima: il foglio viene schiacciato
S = np.array([[2.0, 4.0],
              [1.0, 2.0]])
print(np.linalg.det(S), np.linalg.matrix_rank(S))             # -> 0.0 1
```

## Come si calcola, e come non si calcola

Lo sviluppo di Laplace, che per una matrice $2\times 2$ o $3\times 3$ si esegue
a mano, vale in ogni dimensione, ma [richiede un numero di operazioni che
cresce come $n!$, e per questo non è il modo giusto di calcolare il
determinante]{.pt-matita}.

`````{tab} Elementare

Per una tabella di due righe e due colonne il calcolo si fa a mano. Se le righe
sono $(3, 1)$ e $(1, 2)$, si moltiplicano i due numeri sulla diagonale che
scende da sinistra a destra, $3\cdot 2 = 6$, e si sottrae il prodotto dei due
numeri sull'altra diagonale, $1\cdot 1 = 1$. Il determinante è quindi $5$,
cioè l'area del parallelogramma della {numref}`fig-determinante-area`.

Per tabelle più grandi si insegna un procedimento da eseguire a mano, lo
**sviluppo**, che spezza la tabella in tante tabelle più piccole e ripete il
calcolo su ciascuna. Va benissimo per due o tre righe, ma oltre diventa
impraticabile, perché le tabelle da calcolare si moltiplicano: una tabella di
venti righe si spezza in venti tabelle di diciannove righe, ognuna di queste
in diciannove tabelle di diciotto, e così via fino alle tabelle di una riga
sola. Per una tabella di venti righe per venti servirebbero più di quattro
miliardi di miliardi di moltiplicazioni, e un computer che ne esegue un
miliardo al secondo impiegherebbe più di un secolo.

Il procedimento efficiente è quello già usato per i sistemi lineari,
l'eliminazione, che porta la tabella a scaletta. A quel punto il determinante
è il prodotto dei numeri sulla diagonale, con un cambio di segno per ogni
scambio di righe fatto durante il calcolo: scambiare due righe, infatti,
equivale a ribaltare il foglio. In questo modo servono meno di ottomila
operazioni (venti al cubo) invece di quattro miliardi di miliardi, e il calcolo
finisce prima che tu abbia alzato gli occhi.

Resta un problema pratico, che riguarda la grandezza del risultato:
moltiplicare fra loro qualche centinaio di numeri dà un valore enorme oppure
minuscolo. Per una tabella di quattrocento righe riempita di numeri a caso, ad
esempio, il determinante supera il numero più grande che il computer sa
rappresentare, e al posto della risposta compare la parola «infinito».

Il rimedio è antico e si usa dappertutto: invece di moltiplicare i numeri se ne
sommano i logaritmi. Il logaritmo conta quante volte si deve moltiplicare per
un numero fisso, partendo da uno, per ottenere un altro numero: quanti raddoppi
portano da uno a otto? Tre. I raddoppi di un prodotto sono la somma dei
raddoppi dei due fattori: otto è due per quattro, e i suoi tre raddoppi sono
uno (quello che porta a due) più due (quelli che portano a quattro). Per questo
il logaritmo trasforma i prodotti in somme. Il logaritmo di un numero enorme,
poi, è un numero di grandezza comoda, che si somma senza problemi. Le librerie
offrono una funzione apposita, che restituisce separatamente il segno del
determinante e il logaritmo del suo valore assoluto.

`````

`````{tab} Superiore

Lo **sviluppo di Laplace** lungo una riga o una colonna è

$$
\det\mathbf{A} = \sum_{j=1}^{n} (-1)^{i+j} A_{ij}\,\det \mathbf{A}_{(ij)},
$$

dove $i$ è una riga qualsiasi, tenuta fissa, e $\mathbf{A}_{(ij)}$ è la
sottomatrice che si ottiene cancellando la riga $i$ e la colonna $j$; il
determinante di questa sottomatrice è il **minore** (*minor*) di posto $(i,j)$.
Lo sviluppo ha costo $\Theta(n!)$, perché riduce un determinante a tanti
determinanti quante sono le colonne, ciascuno di ordine inferiore di uno, e
ognuno di questi si sviluppa allo stesso modo. Per questo serve soltanto a
dimostrare teoremi.

La via praticabile è la fattorizzazione
$\mathbf{P}\mathbf{A}=\mathbf{L}\mathbf{U}$ prodotta dall'eliminazione con
pivoting. Il determinante di una matrice triangolare è il prodotto degli
elementi diagonali, e $\det\mathbf{L}=1$ perché gli elementi sulla diagonale
di quella matrice valgono tutti uno; ne segue

$$
\det\mathbf{A} = (-1)^{s}\prod_{i=1}^{n} U_{ii},
$$

dove $s$ è il numero di scambi di riga, ciascuno dei quali cambia il segno per
l'alternanza. Il costo scende a $\Theta(n^3)$, lo stesso dell'eliminazione, e
il determinante si ottiene come sottoprodotto della risoluzione di un sistema.

Il prodotto di $n$ pivot, però, cresce o si riduce in modo esponenziale. Per
$\mathbf{M}\in\mathbb{R}^{400\times 400}$ con elementi estratti da una normale
standard il valore vero è dell'ordine di $e^{998}$, cioè
fuori dall'intervallo dei numeri in virgola mobile a doppia precisione, che si
fermano attorno a $1{,}8\cdot 10^{308}$. Per questo esiste
`numpy.linalg.slogdet`, che restituisce la coppia
$(\operatorname{sign}, \log|\det|)$ sommando i logaritmi dei pivot invece di
moltiplicarli.

Si noti che nelle applicazioni la quantità che serve è quasi sempre
$\log|\det|$ e non $\det$, perché è il termine che compare nelle
log-verosimiglianze. Ottenere direttamente il logaritmo, quindi, non fa
perdere niente, ed evita di calcolare un numero enorme per poi prenderne il
logaritmo.

`````

```python
import numpy as np
rng = np.random.default_rng(0)
M = rng.normal(size=(400, 400))

print(np.linalg.det(M))          # -> -inf, con un avviso di overflow

segno, log_det = np.linalg.slogdet(M)
print(segno, round(log_det, 4))  # -> -1.0 998.4819

# su una triangolare il conto è il prodotto della diagonale, e si vede
T = np.tril(rng.normal(size=(5, 5)))
np.fill_diagonal(T, [1.2, 0.7, 2.0, 0.5, 1.5])
print(round(np.linalg.det(T), 8), round(np.prod(np.diag(T)), 8))   # -> 1.26 1.26
```

Il determinante che diventa `inf` spiega perché nel codice lo si incontra quasi
sempre sotto forma di logaritmo. Il calcolo sulla matrice triangolare, dove il
determinante è il prodotto della diagonale, è invece il principio su cui si
fonda un'intera famiglia di modelli generativi.

## Il cambio di variabile: come cambia una densità quando lo spazio si deforma

Fin qui il determinante ha misurato aree e volumi. Nel machine learning compare
di continuo per un'altra ragione, che discende da questa: dice di quanto una
densità di probabilità si dirada o si concentra quando lo spazio si deforma.

`````{tab} Elementare

Hai un litro di vernice steso su una parete di dieci metri quadri: lo strato è
di un decimo di litro per metro quadro. Se la parete si allarga fino a venti
metri quadri e la vernice resta la stessa, lo strato si dimezza. La quantità
totale non cambia, quindi la vernice per metro quadro deve diminuire nella
stessa misura in cui la parete si è allargata.

In generale, ogni volta che una trasformazione deforma lo spazio, [qualunque
cosa sia distribuita su quello spazio si concentra dove lo spazio si è
ristretto e si dirada dove si è allargato, nella misura data dal
determinante]{.pt-matita}.

Quando la trasformazione non è la stessa dappertutto, come per un foglio tirato
più da una parte che dall'altra, si ragiona punto per punto. In una zona
abbastanza piccola attorno a ogni punto, ogni deformazione somiglia a uno
stiramento uniforme, e il determinante di questo stiramento locale dice quanto
la vernice si assottiglia in quel punto.

Questo calcolo permette a certi generatori di immagini di dire quanto è
probabile ciò che hanno prodotto, invece di limitarsi a produrlo. Un generatore
di questo tipo parte da una nuvola di punti molto semplice e la deforma un
passo dopo l'altro, con trasformazioni che si possono disfare, finché la nuvola
non somiglia ai dati veri. Per sapere quanto è densa la nuvola deformata in un
punto bisogna sapere quanto la deformazione ha allargato lo spazio in quel
punto, e per questo serve il determinante in ogni punto e a ogni passo.

Il calcolo del determinante, però, è oneroso: il numero di operazioni cresce
come il cubo del numero di coordinate, e per un'immagine di centomila pixel
sarebbe improponibile. Per questo la trasformazione si costruisce apposta
perché il determinante sia facile da calcolare. In particolare, si impone che
la prima coordinata nuova dipenda solo dalla prima vecchia, la seconda
dalle prime due, la terza dalle prime tre.

Con questo vincolo nessuna coordinata nuova risente delle coordinate vecchie
che vengono dopo, e la tabella che descrive lo stiramento locale viene a
scaletta. Il determinante torna allora a essere il prodotto dei numeri sulla
diagonale: un fattore per coordinata, quindi un numero di operazioni
proporzionale al numero di coordinate invece che al suo cubo.

`````

`````{tab} Superiore

Sia $\mathbf{f}:\mathbb{R}^n\to\mathbb{R}^n$ un **diffeomorfismo** (cioè
invertibile, differenziabile con continuità e con inversa differenziabile) e
sia $\mathbf{y}=\mathbf{f}(\mathbf{x})$. Per una $\mathbf{f}$ invertibile di
classe $C^1$, essere un diffeomorfismo equivale ad avere
$\det\mathbf{J}_{\mathbf{f}}\neq 0$ in ogni punto, dove
$\mathbf{J}_{\mathbf{f}}$ è la matrice **jacobiana** (*Jacobian*), cioè la
matrice delle derivate parziali della funzione. L'ipotesi
sull'inversa è necessaria: la funzione $f(x)=x^3$, ad esempio, è invertibile e
derivabile, ma in $0$ ha derivata nulla (la sua inversa, la radice cubica, lì
non è derivabile), e in quel punto la densità trasformata diverge.

La formula del cambio di variabile per una densità è

$$
p_Y(\mathbf{y}) = p_X(\mathbf{x})\,
\left|\det \mathbf{J}_{\mathbf{f}}(\mathbf{x})\right|^{-1},
\qquad
\big(\mathbf{J}_{\mathbf{f}}\big)_{ij}
= \frac{\partial f_i}{\partial x_j},
$$

dove la jacobiana $\mathbf{J}_{\mathbf{f}}$ è la migliore approssimazione
lineare di $\mathbf{f}$ attorno a $\mathbf{x}$. Le
derivate parziali che la compongono saranno introdotte nella {doc}`sezione su
analisi e ottimizzazione </Matematica/analisi-ottimizzazione>`.

La formula esprime la conservazione della massa di probabilità. La probabilità
contenuta in un volumetto attorno a $\mathbf{x}$ è la stessa contenuta nel
volumetto immagine attorno a $\mathbf{y}$; poiché quest'ultimo è
$\lvert\det\mathbf{J}_{\mathbf{f}}(\mathbf{x})\rvert$ volte più grande, [la
densità si divide per quel fattore]{.pt-matita}.

Nella forma logaritmica, che è quella usata in pratica, la formula diventa

$$
\log p_Y(\mathbf{y}) = \log p_X(\mathbf{x})
- \log\left|\det \mathbf{J}_{\mathbf{f}}(\mathbf{x})\right| ,
$$

e, se si compongono $K$ trasformazioni, i termini si sommano. Per la regola
della catena, infatti, la jacobiana della composizione è il prodotto delle
jacobiane calcolate nei punti intermedi; il determinante di un prodotto è il
prodotto dei determinanti, e il logaritmo trasforma il prodotto in una somma.
Su questa formula si reggono i flussi normalizzanti (*normalizing flows*), i
modelli generativi fatti di trasformazioni invertibili messe in fila, che la
{doc}`sezione sul flusso che si può invertire </VerosimiglianzaEsatta/flussi>`
costruisce.

Dal costo del determinante discende un vincolo di progetto. Un determinante
generico richiede $\Theta(n^3)$ operazioni per passo, un costo insostenibile
per $n$ dell'ordine di $10^5$. Le architetture si costruiscono quindi in modo
che la jacobiana sia triangolare: se si impone che $f_i$ dipenda solo da
$x_1,\dots,x_i$, tutti gli elementi sopra la diagonale sono nulli e

$$
\log\left|\det \mathbf{J}\right|
= \sum_{i=1}^{n} \log\left|\frac{\partial f_i}{\partial x_i}\right| ,
$$

cioè un costo $\Theta(n)$.

Il determinante compare in altri due contesti. Nella densità della gaussiana
multivariata il fattore di normalizzazione contiene
$(\det\boldsymbol{\Sigma})^{-1/2}$, l'inverso di una quantità
proporzionale al volume dell'ellissoide di covarianza. Nella verosimiglianza
dei processi gaussiani, $\log\det\boldsymbol{\Sigma}$ e
$\mathbf{y}^\top\boldsymbol{\Sigma}^{-1}\mathbf{y}$ si ricavano dalla stessa
fattorizzazione di Cholesky della matrice di covarianza, che costa
$\Theta(N^3)$ nel numero $N$ di osservazioni {cite}`rasmussen2006gaussian`.

`````

Una rete neurale ordinaria, invece, in genere non è invertibile. Fra uno strato
e l'altro la rete applica una funzione non lineare, detta funzione di
attivazione, e la più diffusa, la ReLU, manda a zero tutti i valori negativi:
da uno zero non si può risalire al numero di partenza. Il determinante che
misura quanto la rete deforma lo spazio attorno a ogni punto vale quindi zero
su intere regioni, e la formula del cambio di variabile non si applica. Se poi
la rete trasforma i dati in uno spazio di dimensione diversa, quel determinante
non esiste nemmeno, perché è definito soltanto per le matrici quadrate.

I modelli generativi fatti di trasformazioni invertibili, detti flussi
normalizzanti, calcolano la probabilità esatta con la formula del cambio di
variabile, e per riuscirci devono usare trasformazioni di una forma
particolare, scelta perché il determinante sia facile da calcolare.
Altre famiglie di modelli arrivano alla probabilità per vie diverse: i modelli
autoregressivi la scompongono in un prodotto di probabilità condizionate, come
racconta la {doc}`sezione sul generare un pixel alla volta
</VerosimiglianzaEsatta/pixel-per-pixel>`, mentre altri ne danno soltanto un
limite inferiore. Altri ancora, come le GAN, non la calcolano affatto.

## In pratica, con NumPy

```python
import numpy as np

A = np.array([[3.0, 1.0], [1.0, 2.0]])

np.linalg.det(A)          # il fattore di area, con segno
np.linalg.slogdet(A)      # (segno, log|det|): la forma da usare quasi sempre
np.linalg.matrix_rank(A)  # la domanda giusta se la matrice non è quadrata

np.linalg.det(2 * A)      # -> 4 volte det(A): il fattore va alla potenza n
```

Raddoppiare una matrice $2\times 2$ ne quadruplica il determinante, e su una
matrice $n\times n$ lo moltiplica per $2^n$, perché si raddoppiano tutti gli
$n$ lati del parallelepipedo.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il determinante è il fattore per cui una trasformazione moltiplica le aree
  (o i volumi), ed è lo stesso per qualunque figura, perché lo stiramento è lo
  stesso dappertutto.
- Il segno dice se la trasformazione ha anche ribaltato il foglio. Il
  valore zero dice che ha schiacciato tutto su una retta: da lì non si
  torna indietro, ed è lo stesso caso in cui un sistema non ha una sola
  soluzione.
- Quando due trasformazioni si eseguono una dopo l'altra, i loro fattori si
  moltiplicano; disfarne una divide le aree per il suo fattore.
- Lo sviluppo che si fa a mano, su una tabella di venti righe, richiederebbe
  più di un secolo di calcoli. Il determinante si calcola con l'eliminazione,
  portando la tabella a scaletta e moltiplicando i numeri sulla diagonale.
  Poiché quel prodotto diventa subito enorme, nel codice si usa il logaritmo
  del determinante invece del determinante.
- Ciò che è distribuito nello spazio si dirada dove lo spazio si allarga,
  nella misura data dal determinante. Questo calcolo permette a certi
  generatori di dire quanto è probabile ciò che producono, e li obbliga a una
  forma che lo rende poco oneroso.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- $\det\mathbf{A}$ è il volume con segno del parallelepipedo generato dalle
  colonne; è l'unica funzione multilineare, alternante e con
  $\det\mathbf{I}=1$. Valgono
  $\det(\mathbf{A}\mathbf{B})=\det\mathbf{A}\det\mathbf{B}$,
  $\det(\mathbf{A}^{-1})=1/\det\mathbf{A}$ e
  $\det(\alpha\mathbf{A})=\alpha^n\det\mathbf{A}$.
- $\det\mathbf{A}\neq 0$ equivale all'invertibilità, al nucleo banale e al
  rango pieno. Inoltre $\det\mathbf{A}=\prod_i\lambda_i$ e
  $|\det\mathbf{A}|=\prod_i\sigma_i$. Il determinante non dice niente sul
  condizionamento: $\operatorname{diag}(10^{-3},10^{3})$ ha determinante $1$.
- Lo sviluppo di Laplace costa $\Theta(n!)$ e serve per le dimostrazioni; il
  determinante si calcola con $\mathbf{P}\mathbf{A}=\mathbf{L}\mathbf{U}$ in
  $\Theta(n^3)$, e nel codice si usa `slogdet` perché il prodotto dei pivot va
  in overflow già a poche centinaia di righe.
- Cambio di variabile: $\log p_Y(\mathbf{y}) = \log p_X(\mathbf{x}) -
  \log|\det\mathbf{J}_{\mathbf{f}}(\mathbf{x})|$, e componendo più
  trasformazioni i termini si sommano. È l'ossatura dei flussi normalizzanti, i
  modelli generativi fatti di trasformazioni invertibili in fila; per contenere
  il costo, le loro jacobiane si costruiscono triangolari, e il calcolo del
  determinante scende da $\Theta(n^3)$ a $\Theta(n)$.
- Lo stesso $\log\det$ compare nella normalizzazione della gaussiana
  multivariata e nella verosimiglianza dei processi gaussiani; in questi ultimi
  la fattorizzazione da cui si ricava rende il metodo cubico nel numero di
  osservazioni.
```
`````

Con il determinante si completa il quadro dei vettori, delle matrici e delle
trasformazioni che le matrici rappresentano. A questo punto si sa disporre i
dati in vettori e matrici, trasformarli, chiedersi che cosa una trasformazione
può produrre e che cosa perde, trovare la risposta migliore quando quella
esatta non esiste, e misurare come cambiano i volumi. Serve ora un altro
linguaggio, che non studia una trasformazione fissa ma il modo in cui una
quantità cambia quando se ne fa variare un'altra: le derivate, da cui si
ricava come migliorare un modello.
