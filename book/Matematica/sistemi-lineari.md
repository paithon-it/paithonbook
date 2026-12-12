---
titolo_ricerca: "Sistemi lineari: soluzioni, rango ed eliminazione"
descrizione: "Come si risolve un sistema di equazioni lineari: eliminazione di
  Gauss, casi con una, nessuna o infinite soluzioni, e il ruolo del rango della
  matrice."
---
# Sistemi lineari: quando i vincoli bastano, e quando no

Un manuale cinese compilato intorno al primo secolo, i *Nove capitoli
sull'arte matematica*, dedica l'ottavo capitolo a una famiglia di problemi che
chiama *fangcheng*, «disposizione rettangolare». Il primo problema dice
così: tre covoni di grano di prima qualità, due di seconda e uno di terza
rendono trentanove misure; due covoni di prima, tre di seconda e uno di terza
ne rendono trentaquattro; uno di prima, due di seconda e tre di terza ne
rendono ventisei. Quanto rende un covone di ciascuna qualità?

Il procedimento che il manuale insegna consiste nel disporre i numeri in
colonne su un tavoliere e nel sottrarre ripetutamente una colonna dall'altra,
finché in fondo non resta una sola qualità. Per eseguire quelle sottrazioni il
testo cinese deve ricorrere alle quantità negative, che l'Europa avrebbe
atteso fino al Rinascimento {cite}`shen1999nine`. Quasi diciotto
secoli dopo i *Nove capitoli*, all'inizio dell'Ottocento, Gauss diede al
procedimento una forma sistematica mentre calcolava le orbite dei pianetini, e
da lui il metodo prende il nome di **eliminazione di Gauss**.

Oggi una libreria esegue questo calcolo in pochi microsecondi, ma capire come
funziona serve a un'altra cosa: lo stesso procedimento che trova la soluzione
dice anche quando la soluzione non esiste e quando invece ce ne sono infinite.
Questi due casi sono quelli tipici del machine learning. Quando le equazioni
sono più delle incognite, come in una regressione, di norma non esiste una
soluzione esatta; quando le incognite sono più delle equazioni, come in una
rete che ha più parametri che esempi, di norma le soluzioni sono infinite.

## Le due letture di uno stesso sistema

Riprendiamo le tre rese dei *Nove capitoli* e scriviamole con i simboli al
posto delle parole. Se indichiamo con $x$, $y$ e $z$ la resa di un covone di
prima, di seconda e di terza qualità, il problema diventa il sistema

$$
\begin{cases}
3x + 2y + \phantom{1}z = 39\\
2x + 3y + \phantom{1}z = 34\\
\phantom{1}x + 2y + 3z = 26
\end{cases}
$$

Il primo membro di ogni equazione è una somma di prodotti, ciascuno fra un
numero noto e una sola incognita: non compaiono incognite moltiplicate fra
loro, né quadrati, né radici. Per questo le equazioni si dicono **lineari**, e
si trattano con le matrici della {doc}`sezione sull'algebra lineare
<algebra-lineare>`.

Con la notazione delle matrici il sistema si scrive
$\mathbf{A}\mathbf{x} = \mathbf{b}$, dove la matrice $\mathbf{A}$ raccoglie i
coefficienti, il vettore $\mathbf{x}$ le incognite e il vettore $\mathbf{b}$ i
termini noti. Nel problema del grano si ha
$\mathbf{A}=\begin{pmatrix}3&2&1\\2&3&1\\1&2&3\end{pmatrix}$,
$\mathbf{x}=(x,y,z)^\top$ e $\mathbf{b}=(39,34,26)^\top$, e il prodotto
$\mathbf{A}\mathbf{x}$ restituisce, una riga dopo l'altra, i primi membri delle
tre equazioni. Lo stesso sistema si può leggere in due modi, per righe e per
colonne, e le due letture rispondono a domande diverse.

`````{tab} Elementare

In un colorificio ci sono, sul bancone, tre barattoli di tinta base, e un
cliente chiede di riprodurre un certo colore. La domanda è quante parti di
ciascun barattolo servono per ottenerlo.

La prima lettura procede una riga alla volta, e ogni riga del sistema è una
promessa da mantenere. Il colore del cliente contiene una certa quantità di
rosso, e la miscela che prepari deve contenerne altrettanto: questa è la prima
equazione. La seconda riguarda il giallo, la terza il blu. Le tre promesse
vanno mantenute insieme: risolvere il sistema vuol dire trovare le dosi che le
rispettano tutte e tre.

La seconda lettura procede una colonna alla volta. Ogni barattolo ha una
composizione fissa: un litro di quella tinta contiene una certa quantità di
rosso, di giallo e di blu, e questi tre numeri formano una colonna della
tabella. Versare mezzo litro del primo barattolo vuol dire prendere la metà di
ciascun numero di quella colonna. La miscela finale è la somma dei tre
versamenti, cioè una mescolanza delle colonne, e le dosi sono i numeri per cui
moltiplichi ciascuna colonna. La domanda allora diventa:
con quali dosi la mescolanza dei tre barattoli riproduce il colore del cliente?

Le due letture descrivono lo stesso bancone. La prima guarda i pigmenti e
controlla, uno per uno, che le quantità tornino; la seconda guarda i barattoli
e si chiede se, dosandoli, si arriva al colore richiesto. [La seconda lettura
porta più lontano, perché mostra un caso che la prima nasconde]{.pt-matita}.

Il caso nascosto è quello di un terzo barattolo che sia a sua volta una miscela
dei primi due: ad esempio un blu, un giallo e un verde ottenuto mescolando quei
due. Un barattolo così non aggiunge nessun colore nuovo. Con tre barattoli,
infatti, si ottengono le stesse tinte che si ottengono con i primi due, e un
colore che non sta fra quelle tinte non si ottiene con nessuna dose. Se il
cliente chiede proprio un colore così, nessuno riesce a prepararlo, e la causa
non è l'abilità di chi mescola ma ciò che c'è sul bancone.

Nel problema del grano i «barattoli» sono le tre qualità. A ciascuna
corrisponde una colonna, che dice quanti covoni di quella qualità entrano in
ciascuna delle tre combinazioni. Il «colore da riprodurre» è la lista delle tre
rese osservate, $39$, $34$ e $26$, e le dosi che cerchi sono le rese di un
singolo covone di ciascuna qualità.

`````

`````{tab} Superiore

In forma compatta il sistema del grano si scrive

$$
\mathbf{A}\mathbf{x} = \mathbf{b},
\qquad
\mathbf{A} = \begin{pmatrix} 3 & 2 & 1\\ 2 & 3 & 1\\ 1 & 2 & 3\end{pmatrix},
\quad
\mathbf{x} = \begin{pmatrix} x\\ y\\ z\end{pmatrix},
\quad
\mathbf{b} = \begin{pmatrix} 39\\ 34\\ 26\end{pmatrix},
$$

dove, in generale, $\mathbf{A}\in\mathbb{R}^{m\times n}$ è la matrice dei
coefficienti di un sistema di $m$ equazioni in $n$ incognite,
$\mathbf{x}\in\mathbb{R}^{n}$ il vettore delle incognite e
$\mathbf{b}\in\mathbb{R}^{m}$ il vettore dei termini noti.

**Lettura per righe.** Detta $\mathbf{r}_i^\top$ la riga $i$-esima, il sistema
equivale alle $m$ equazioni scalari

$$
\mathbf{r}_i^\top \mathbf{x} = b_i, \qquad i = 1,\dots,m .
$$

L'insieme dei punti che soddisfano una singola equazione, se i suoi
coefficienti non sono tutti nulli, è un **iperpiano** di $\mathbb{R}^n$ (una
retta se $n=2$, un piano se $n=3$), e l'insieme delle soluzioni del sistema è
l'intersezione di questi iperpiani.

**Lettura per colonne.** Dette $\mathbf{a}_1,\dots,\mathbf{a}_n$ le colonne, lo
stesso sistema si scrive

$$
x_1\mathbf{a}_1 + x_2\mathbf{a}_2 + \dots + x_n\mathbf{a}_n = \mathbf{b},
$$

cioè $\mathbf{b}$ è una **combinazione lineare** delle colonne di $\mathbf{A}$,
i cui coefficienti sono le incognite.

Le due letture sono algebricamente equivalenti, ma non aiutano l'intuizione
allo stesso modo. La prima si visualizza bene per $n\le 3$, ma non nelle
dimensioni superiori; la seconda resta utile in qualunque dimensione, e da
sola basta a rispondere alla domanda sull'esistenza: [il sistema ammette
soluzione se e solo se $\mathbf{b}$ appartiene all'insieme delle combinazioni
lineari delle colonne]{.pt-matita}. Questo insieme si chiama immagine di
$\mathbf{A}$.

`````

## L'eliminazione: tre operazioni elementari di riga che non cambiano le risposte

Il metodo del tavoliere cinese è quello che si insegna ancora oggi, e si basa
su tre sole operazioni.

`````{tab} Elementare

Per ciascuna delle tre mosse consentite è facile vedere perché non cambia le
soluzioni.

*Scambiare due equazioni.* L'ordine in cui le promesse sono scritte non cambia
quali dosi le mantengono.

*Moltiplicare un'equazione per un numero diverso da zero.* Le frasi «tre covoni
rendono trentanove» e «sei covoni rendono settantotto» dicono la stessa cosa.
Lo zero va escluso perché, moltiplicando per zero, l'equazione diventa $0 = 0$:
un'uguaglianza vera sempre, che non impone più nessun vincolo.

*Sommare a un'equazione un multiplo di un'altra.* È l'operazione principale del
metodo. Le dosi che mantengono due promesse mantengono anche la promessa che si
ottiene sommandole, e [poiché l'operazione si può annullare (basta sottrarre di
nuovo lo stesso multiplo), le soluzioni restano le stesse]{.pt-matita}.

Il procedimento consiste nello scegliere i multipli in modo che le incognite
spariscano una alla volta. Nel problema del grano conviene partire dalla terza
promessa, che contiene un solo covone di prima qualità. Se sottrai la terza
equazione tre volte dalla prima e due volte dalla seconda, la $x$ sparisce da
entrambe, e restano le due equazioni $-4y - 8z = -39$ e $-y - 5z = -18$.
Sottraendo poi quattro volte la seconda di queste dalla prima, sparisce anche
la $y$, e resta $12z = 33$, cioè $z = 2{,}75$.

Le equazioni sul tavoliere hanno ora la forma di una scaletta: la prima
contiene tre incognite, la seconda due, l'ultima una sola. A questo punto si
risale: dalla $z$ nota si ricava $y = 4{,}25$, e con le due insieme si ottiene
$x = 9{,}25$.

Il costo del procedimento si stima con un ragionamento semplice: per
eliminare un'incognita da un'equazione servono tanti prodotti quante sono le
colonne della tabella; le equazioni da cui eliminarla sono quasi tutte, e lo
stesso vale per le incognite da eliminare. Questi tre numeri sono tutti
all'incirca pari al numero delle incognite, e moltiplicati fra loro fanno
crescere il lavoro come il cubo di quel numero: se le incognite triplicano, il
lavoro diventa ventisette volte maggiore.

Con tre incognite il calcolo è immediato, ma con un milione di incognite il
cubo diventa proibitivo. Per sistemi di quelle dimensioni si usano altri
metodi: alcuni approfittano del fatto che la tabella sia fatta quasi tutta di
zeri, altri si accontentano di una soluzione approssimata.

Resta infine un accorgimento pratico, che dipende dal modo in cui il computer
esegue i calcoli. Per far sparire un'incognita bisogna dividere per il numero
che la moltiplica, e se quel numero è molto piccolo la divisione ingrandisce
tutto ciò a cui si applica, compresi gli errori di arrotondamento. Per questo
la riga da cui partire non si prende a caso: fra quelle disponibili si porta in
cima quella in cui l'incognita da eliminare ha il coefficiente più grande,
senza badare al segno.

`````

`````{tab} Superiore

Le tre **operazioni elementari di riga** sono lo scambio di due righe,
$R_i\leftrightarrow R_j$, la moltiplicazione di una riga per uno scalare,
$R_i \leftarrow \alpha R_i$ con $\alpha\neq 0$, e la combinazione di due righe,
$R_i \leftarrow R_i +
\alpha R_j$. Queste operazioni [sono invertibili, quindi preservano l'insieme
delle soluzioni]{.pt-matita}. Si applicano alla matrice
$[\,\mathbf{A}\mid\mathbf{b}\,]\in\mathbb{R}^{m\times(n+1)}$, detta **matrice
aumentata**, che si ottiene aggiungendo ai coefficienti la colonna dei termini
noti. Con una sequenza di queste operazioni la si porta in **forma a scala**
per righe (*row echelon form*): in ogni riga non nulla il primo coefficiente
diverso da zero, detto **pivot**, si trova a destra del pivot della riga
precedente. Proseguendo l'eliminazione verso
l'alto (metodo di Gauss-Jordan) si arriva alla forma a scala ridotta, nella
quale ogni pivot vale $1$ ed è l'unico elemento non nullo della sua colonna.

Il numero di pivot non dipende dalla sequenza di operazioni eseguite, cioè è un
invariante della matrice, e prende il nome di **rango** (*rank*). Alle colonne
senza pivot corrispondono le **variabili libere**: sono i gradi di libertà che
restano dopo aver imposto tutti i vincoli.

Per una matrice quadrata $n\times n$ l'eliminazione richiede $\Theta(n^3)$
operazioni: la sola triangolarizzazione comporta circa $n^3/3$
moltiplicazioni, cioè $\tfrac{2}{3}n^3$ operazioni se si contano anche le
somme. La sostituzione all'indietro, che ricava le incognite a partire
dall'ultima, ne aggiunge $\Theta(n^2)$.

Nella pratica valgono due avvertenze. La prima è che per risolvere
$\mathbf{A}\mathbf{x} = \mathbf{b}$ non si calcola $\mathbf{A}^{-1}$ per poi
moltiplicarla per $\mathbf{b}$: l'inversione costa circa tre volte
l'eliminazione e, inoltre, amplifica gli errori di arrotondamento più della
fattorizzazione diretta. È ciò che fa `numpy.linalg.solve`, che fattorizza la
matrice senza invertirla; `numpy.linalg.inv` serve solo quando ciò che si cerca
è l'inversa stessa.

La seconda avvertenza riguarda la scelta del pivot, e consiste nel
**pivoting parziale** (*partial pivoting*): a ogni passo si porta in cima, con
uno scambio, la riga che nella colonna corrente ha il coefficiente di modulo
massimo. Dividere per un pivot piccolo, infatti, moltiplica per un numero
enorme l'errore già presente nei dati, e la {doc}`sezione di analisi numerica
</Matematica/analisi-numerica>` mostra con quale grandezza si misura questo
rischio.

`````

Risolto con NumPy, il sistema dà gli stessi valori che i *Nove capitoli*
davano già duemila anni fa: un covone di prima qualità rende $9\tfrac{1}{4}$
misure, uno di seconda $4\tfrac{1}{4}$ e uno di terza $2\tfrac{3}{4}$.

```python
import numpy as np

# I "Nove capitoli", problema 8.1. Una riga per resa, una colonna per
# qualità di grano; a destra le rese osservate.
A = np.array([[3.0, 2.0, 1.0],
              [2.0, 3.0, 1.0],
              [1.0, 2.0, 3.0]])
b = np.array([39.0, 34.0, 26.0])

x = np.linalg.solve(A, b)
print(x)                          # -> [9.25 4.25 2.75]
print(np.allclose(A @ x, b))      # rimessa dentro, la soluzione torna -> True
```

## Una soluzione, nessuna, infinite

[Per un sistema lineare le possibilità sono soltanto tre: esattamente una
soluzione, nessuna soluzione, oppure infinite soluzioni]{.pt-matita}. In
particolare le soluzioni non possono essere solo due, perché $\mathbf{A}$ è
lineare: se $\mathbf{A}\mathbf{u}=\mathbf{b}$ e
$\mathbf{A}\mathbf{v}=\mathbf{b}$, ogni punto $t\mathbf{u}+(1-t)\mathbf{v}$
della retta che li congiunge viene mandato in
$t\mathbf{b}+(1-t)\mathbf{b}=\mathbf{b}$, ed è quindi anch'esso una soluzione.
Due soluzioni distinte, dunque, ne generano infinite.

`````{tab} Elementare

**Nessuna soluzione.** Accade quando due promesse si contraddicono, ad esempio
«il primo barattolo e il secondo, insieme, devono fare due litri» e «il primo
barattolo e il secondo, insieme, devono fare tre litri». Nessuna dose le
rispetta entrambe, e la miscela non si può preparare, per quanto sia abile chi
mescola.

**Infinite soluzioni.** Accade quando una promessa ripete, con parole diverse,
ciò che è già stato promesso. Se la terza riga dice quello che dicono la prima
e la seconda messe insieme, i vincoli sembrano tre ma sono solo due, e alle
dosi resta un margine di libertà.

Questo secondo caso si presenta più spesso di quanto ci si aspetti, anche
quando le equazioni sembrano del tutto indipendenti fra loro. Ne è un esempio
un piccolo editore che ha due titoli in catalogo e due librerie che li vendono.
A fine mese l'editore sa quante copie ha venduto di ciascun titolo, novanta del
primo e sessanta del secondo, e quante ne ha vendute ciascuna libreria,
settanta quella del centro e ottanta quella di periferia. Vorrebbe ricostruire
la tabella completa delle vendite: quante copie del primo titolo ha venduto la
libreria del centro, e lo stesso per le altre tre caselle.

Le caselle da trovare sono quattro, e quattro sono anche i numeri noti: il
problema sembra avere una soluzione sola, ma non è così. Il totale delle copie
vendute, infatti, si può calcolare in due modi, sommando le vendite dei due
titoli ($90+60=150$) oppure quelle delle due librerie ($70+80=150$), e i due
modi danno per forza lo stesso numero. Per questo il quarto dato non aggiunge
nulla ai primi tre: note le vendite dei due titoli e quelle della libreria del
centro, le vendite della libreria di periferia si ottengono per differenza. I
vincoli effettivi sono tre, mentre le caselle sono quattro, e resta una
direzione libera lungo la quale ci si può muovere.

Muoversi lungo quella direzione vuol dire spostare una copia dalla casella in
alto a sinistra a quella in alto a destra e, per compensare, spostarne una
dalla casella in basso a destra a quella in basso a sinistra: in questo modo i
totali di ogni riga e di ogni colonna restano gli stessi. Ogni tabella ottenuta
così rispetta tutti e quattro i dati, e i dati da soli non permettono di
stabilire quale sia quella giusta. Per sceglierne una serve un'informazione in
più, che i totali non contengono.

L'esempio contiene un dettaglio che nel machine learning ritorna spesso: le
soluzioni possibili sono infinite in senso matematico, ma non tutte hanno
senso, perché una libreria non può vendere meno di zero copie. Aggiungendo
questa richiesta, dell'insieme infinito resta un tratto limitato. In
generale, quando i dati non bastano, si aggiungono richieste ragionevoli, che
restringono l'insieme delle risposte possibili.

`````

`````{tab} Superiore

Quale dei tre casi si presenti dipende dal confronto fra due ranghi. Secondo il
teorema di **Rouché–Capelli**, il sistema $\mathbf{A}\mathbf{x}=\mathbf{b}$
ammette soluzioni se e solo se

$$
\operatorname{rank}(\mathbf{A})
= \operatorname{rank}([\,\mathbf{A}\mid\mathbf{b}\,]),
$$

dove $\operatorname{rank}$ indica il numero di pivot prodotti
dall'eliminazione e $[\,\mathbf{A}\mid\mathbf{b}\,]$ è la matrice aumentata.
Se la condizione è soddisfatta, detti $r$ il rango comune e $n$ il numero di
incognite, l'insieme delle soluzioni è un sottospazio affine di dimensione
$n-r$: un solo punto per $r=n$, infiniti punti altrimenti, con $n-r$ variabili
libere.

Il significato della condizione si comprende con la lettura per colonne. Se la
matrice aumentata ha un pivot in più, questo cade nella colonna dei termini
noti, e l'eliminazione produce una riga della forma $0 = 1$: un'equazione
impossibile, che corrisponde a un $\mathbf{b}$ esterno all'insieme delle
combinazioni lineari delle colonne.

Consideriamo ora la tabella dell'editore. Un piccolo editore ha due titoli in
catalogo, venduti da due librerie, e conosce soltanto i totali: le copie
vendute di ciascun titolo e quelle vendute da ciascuna libreria. Le incognite
sono le quattro caselle della tabella, cioè le copie di ciascun titolo vendute
in ciascuna libreria. Ordiniamole come
$(x_{11}, x_{12}, x_{21}, x_{22})$, dove il primo indice è il titolo e il
secondo la libreria (prima quella del centro, poi quella di periferia), e
scriviamo prima i due vincoli di riga e poi i due di colonna. La matrice dei
coefficienti e il vettore dei termini noti sono allora

$$
\mathbf{M} =
\begin{pmatrix}
1&1&0&0\\
0&0&1&1\\
1&0&1&0\\
0&1&0&1
\end{pmatrix},
\qquad
\mathbf{t} = \begin{pmatrix}90\\60\\70\\80\end{pmatrix}.
$$

Le quattro righe di $\mathbf{M}$ soddisfano la relazione
$\mathbf{r}_1+\mathbf{r}_2 = \mathbf{r}_3+\mathbf{r}_4$, quindi il rango è
minore di $4$, e vale esattamente $3$ perché le prime tre righe sono
linearmente indipendenti. Poiché i termini noti soddisfano la stessa relazione,
$90+60 = 70+80$, anche la matrice aumentata ha rango $3$: il sistema è
compatibile, e le soluzioni formano una retta. La direzione libera è
$(1,-1,-1,1)$, un vettore che $\mathbf{M}$ manda nel vettore nullo.

Se si aggiungono i vincoli $x_{ij}\ge 0$, che i dati non impongono ma il
problema reale sì, la retta si riduce a un segmento limitato. Con questo
passaggio un problema di algebra lineare diventa un problema di programmazione
lineare.

Lo schema in cui si osservano i marginali di una tabella e se ne vorrebbe
ricostruire l'interno ricompare in molti altri campi. In particolare, spiega
perché la conoscenza di due distribuzioni marginali non determina la loro
distribuzione congiunta, e la {doc}`sezione sul flow matching
</ModelliDiffusione/flow-matching>` ritroverà lo stesso schema nella forma del
trasporto fra due distribuzioni.

`````

```python
import numpy as np
# La tabella dell'editore: quattro caselle, quattro vincoli.
# Ordine delle incognite: x11, x12, x21, x22.
M = np.array([[1.0, 1.0, 0.0, 0.0],    # titolo 1: x11 + x12 = 90
              [0.0, 0.0, 1.0, 1.0],    # titolo 2: x21 + x22 = 60
              [1.0, 0.0, 1.0, 0.0],    # centro:   x11 + x21 = 70
              [0.0, 1.0, 0.0, 1.0]])   # periferia:x12 + x22 = 80
t = np.array([90.0, 60.0, 70.0, 80.0])

print(np.linalg.matrix_rank(M))                          # -> 3, su 4 righe
print(np.linalg.matrix_rank(np.column_stack([M, t])))    # -> 3: compatibile

# due tabelle diverse che rispettano tutti e quattro i totali
for s in (40.0, 55.0):
    v = np.array([s, 90 - s, 70 - s, s - 10])
    print(v, np.allclose(M @ v, t))
# -> [40. 50. 30. 30.] True
# -> [55. 35. 15. 45.] True
```

## Dove la matrice arriva, e che cosa lascia indietro

A un sistema lineare si pongono due domande: se esiste una soluzione e, quando
esiste, se è unica. Le risposte dipendono dalla matrice
$\mathbf{A}\in\mathbb{R}^{m\times n}$ attraverso due sottospazi. La sua
immagine, che sta in $\mathbb{R}^m$, dice per quali termini noti $\mathbf{b}$
esiste almeno una soluzione; il suo nucleo, che sta in $\mathbb{R}^n$, dice
quante soluzioni ci sono quando ne esiste almeno una.

```{figure} ../figures/immagine-e-nucleo.svg
:name: fig-immagine-nucleo
:alt: "Il sole in alto a sinistra, con i suoi raggi paralleli; al centro un cubo di filo che rappresenta lo spazio di partenza con le sue tre direzioni, a destra il muro dello spazio di arrivo. Un raggio di luce attraversa il cubo: due punti distinti che stanno sullo stesso raggio cadono in un unico punto del muro, e la freccia che li unisce porta l'etichetta «nucleo». Il muro intero, in verde petrolio, è marcato «immagine: il piano del muro», mentre davanti al muro, fuori dal suo piano, una crocetta segna un punto che non è l'ombra di niente. In fondo il conto: tre direzioni di partenza uguale due che danno il muro, cioè l'immagine, più una che si perde nel nucleo."
:width: 88%

Immagine e nucleo di una trasformazione lineare dello spazio in sé, di rango
due, disegnati come l'ombra di un punto su un muro. Il sole proietta ogni punto
sul piano del muro lungo raggi paralleli. L'immagine è l'insieme dei punti che
stanno sul muro, un piano dentro lo spazio a tre dimensioni: un punto che sta
davanti al muro non è l'ombra di niente. Il nucleo è la direzione dei raggi: due
punti sullo stesso raggio hanno la stessa ombra, e spostarsi lungo il raggio non
la muove.
```

`````{tab} Elementare

Se metti un oggetto al sole davanti a un muro, sul muro compare la sua ombra.
La trasformazione compiuta da una matrice somiglia molto a questa proiezione, e
{numref}`fig-immagine-nucleo` la rappresenta così.

Guarda prima che cosa si può ottenere sul muro. Ogni punto dello spazio ha la
sua ombra, e tutte le ombre stanno sul piano del muro: un punto che si trova
davanti al muro o dietro non è l'ombra di nessun punto. Il piano del muro si
chiama **immagine** della trasformazione, e risponde alla prima domanda,
quella sull'esistenza di una soluzione: il sistema ha soluzione soltanto se il
termine noto sta su quel piano.

C'è poi ciò che il muro non registra. Fissa un punto dell'oggetto e fallo
scorrere lungo il raggio di sole che lo illumina: la sua ombra resta ferma
dov'era. Sul muro quello spostamento non lascia traccia, e poiché i raggi del
sole arrivano tutti paralleli, lo spostamento invisibile ha la stessa direzione
per ogni punto dell'oggetto.

L'insieme degli spostamenti invisibili si chiama **nucleo**, e risponde alla
seconda domanda, quella sull'unicità. Se esiste uno spostamento invisibile
diverso dallo stare fermi, ogni ombra che si può ottenere si ottiene in
infiniti modi: partendo da una posizione che dà l'ombra voluta, se ne trovano
sempre altre scorrendo lungo quella direzione.

Con una lampada al posto del sole il paragone cadrebbe: i raggi
divergerebbero, ogni punto avrebbe una propria direzione invisibile, e l'ombra
non somiglierebbe più alla trasformazione compiuta da una matrice.

Immagine e nucleo sono legati da un rapporto preciso. Un punto può spostarsi in
tre direzioni indipendenti (in avanti, di lato, in alto); se una di queste è
invisibile, sul muro se ne vedono due, che sono le due direzioni del piano del
muro. Le direzioni di partenza si dividono quindi fra quelle che si perdono e
quelle che arrivano sul muro, e la somma torna sempre: due più uno fa tre.

[Se una direzione finisce nel nucleo, per quante osservazioni si facciano non
la si potrà mai recuperare]{.pt-matita}, perché all'arrivo quell'informazione
manca, e misurare con più cura o più a lungo non la fa ricomparire. Per questo
certi parametri di un modello restano indeterminati, e la tabella dell'editore
non si può ricostruire dai soli totali.

`````

`````{tab} Superiore

Data una matrice $\mathbf{A}\in\mathbb{R}^{m\times n}$, definiamo due
sottospazi associati a essa.

L’**immagine**, detta anche spazio delle colonne (*column space*), è
l'insieme di vettori di $\mathbb{R}^m$ definito da

$$
\operatorname{im}(\mathbf{A})
= \{\mathbf{A}\mathbf{x} : \mathbf{x}\in\mathbb{R}^n\}
= \operatorname{span}\{\mathbf{a}_1,\dots,\mathbf{a}_n\},
$$

dove $\mathbf{a}_j$ è la $j$-esima colonna e $\operatorname{span}$ indica
l'insieme di tutte le combinazioni lineari dei vettori elencati. Il **nucleo**
(*kernel*) è invece l'insieme di vettori di $\mathbb{R}^n$ definito da

$$
\ker(\mathbf{A}) = \{\mathbf{x}\in\mathbb{R}^n : \mathbf{A}\mathbf{x}
= \mathbf{0}\} .
$$

Entrambi contengono l'origine e sono chiusi rispetto alla somma e alla
moltiplicazione per uno scalare, quindi sono sottospazi vettoriali a pieno
titolo. Nella {numref}`fig-immagine-nucleo` l'immagine è il piano del muro, e
il nucleo la direzione del raggio di luce.

Con questi due sottospazi le domande sull'esistenza e sull'unicità ricevono una
risposta precisa. Il sistema è compatibile se e solo se
$\mathbf{b}\in\operatorname{im}(\mathbf{A})$; in tal caso, se $\mathbf{x}_p$ è
una soluzione particolare, l'insieme di tutte le soluzioni è

$$
\{\mathbf{x} : \mathbf{A}\mathbf{x} = \mathbf{b}\}
= \mathbf{x}_p + \ker(\mathbf{A}),
$$

poiché la differenza di due soluzioni appartiene al nucleo e, viceversa,
sommando a una soluzione un elemento del nucleo si ottiene ancora una
soluzione. Nella tabella dell'editore, ad esempio, si può prendere
$\mathbf{x}_p = (40,50,30,30)$, e il nucleo è generato da $(1,-1,-1,1)$.

Le dimensioni dei due sottospazi sono legate fra loro: il teorema di nullità
più rango (*rank-nullity theorem*) afferma che

$$
\dim \operatorname{im}(\mathbf{A}) + \dim \ker(\mathbf{A}) = n ,
$$

dove $n$ è il numero di colonne, cioè di incognite. La dimostrazione discende
dall'eliminazione stessa. Le colonne di $\mathbf{A}$ nelle posizioni dei pivot
formano una base dell'immagine. Vanno prese proprio quelle colonne, e non le
colonne della forma ridotta, perché le operazioni di riga alterano lo spazio
delle colonne. Ogni colonna senza pivot dà invece una variabile libera, e
quindi una dimensione del nucleo. Poiché ogni colonna è dell'uno o dell'altro
tipo, le due dimensioni sommano al numero di colonne.

Per i modelli, la conseguenza di un nucleo non banale prende il nome di
**non identificabilità**. Se $\ker(\mathbf{A})\neq\{\mathbf{0}\}$, [due
insiemi di parametri che differiscono per un elemento del nucleo producono
osservazioni identiche, e nessun insieme di dati, per quanto grande, potrà
distinguerli]{.pt-matita}. La {doc}`sezione
sulla matematica di un modello linguistico </Matematica/matematica-llm>` mostra
lo stesso fenomeno per le matrici di query e chiave, che sono determinate solo
a meno di una trasformazione invertibile. Per la stessa ragione, quando una
libreria restituisce «la» soluzione di un problema indeterminato, quella scelta
è un'ipotesi aggiuntiva e non un risultato.

`````

## Il rango: quante direzioni davvero diverse

Il rango di una matrice è il massimo numero di colonne linearmente
indipendenti, cioè il numero di colonne che restano quando si scartano, una
alla volta, quelle che si ottengono combinando le precedenti. Il rango dice
quindi in quante direzioni indipendenti varia una tabella di dati, e per questo
interviene ogni volta che una tabella va compressa.

`````{tab} Elementare

Una tabella con cento righe sembra contenere cento informazioni. Può darsi però
che la terza riga sia la somma della prima e della seconda, che la quarta sia
il doppio della prima, e così via. In questo caso le righe autonome, cioè
quelle che portano qualcosa di nuovo, sono due, e le altre novantotto
si ricostruiscono a partire da quelle. Il numero delle righe autonome si chiama
**rango** della tabella.

Lo stesso conteggio si può fare sulle colonne, e il risultato, anche se non è
ovvio, è sempre lo stesso: il numero di righe autonome e il numero di colonne
autonome coincidono. Una tabella di mille righe e tre colonne ha
rango al massimo tre, quali che siano i suoi numeri.

Tornando all'oggetto davanti al muro, il rango è il numero di direzioni che
sopravvivono alla proiezione: se l'oggetto può muoversi in tre direzioni e sul
muro se ne vedono due, il rango è due, e la direzione perduta è il nucleo.

[Quando una trasformazione ha rango basso, la tabella che la descrive è grande
soltanto all'apparenza]{.pt-matita}, perché la si può riscrivere come il
passaggio attraverso una strettoia con poche corsie: prima la trasformazione
comprime i dati in poche direzioni, poi li riespande. Di conseguenza i numeri
da regolare diminuiscono drasticamente. Una tabella di duecento righe per
trecento colonne contiene sessantamila numeri; se però la si ottiene facendo
passare i dati per una strettoia a quattro corsie, i numeri da regolare sono
quelli di due tabelle più piccole, di duecento righe per quattro e di quattro
righe per trecento, cioè duemila in tutto, trenta volte di meno.

Su questa idea si basa LoRA, uno dei metodi per adattare un modello linguistico
a un compito nuovo senza riaddestrarlo per intero: i numeri già imparati
restano fermi, e a essi si affianca una correzione che passa per una
strettoia. La {doc}`sezione su ciò che viene dopo il pre-addestramento
</Transformers/post-training>` descrive il metodo per esteso, ma il calcolo che
lo rende possibile è tutto in questo conteggio dei numeri da regolare.

Nei dati reali, però, quasi nessuna riga è esattamente la somma di altre due:
c'è sempre un leggero rumore, che la rende autonoma per una differenza minima.
Se si contano le righe autonome con l'aritmetica esatta, una tabella che in
sostanza ha tre direzioni ne dichiara duecento, e la risposta è vera ma
inutile. Conviene allora chiedersi quante direzioni contano davvero, e per
rispondere bisogna ordinarle dalla più importante alla meno importante. Lo fa
la {doc}`sezione su ortogonalità e proiezioni
</Matematica/ortogonalita-proiezioni>`, che da quell'ordine ricava anche quanto
si perde tenendo solo le prime.

`````

`````{tab} Superiore

Un insieme di vettori $\{\mathbf{v}_1,\dots,\mathbf{v}_k\}$ si dice
**linearmente indipendente** se l'unica combinazione lineare che dà il vettore
nullo è quella con i coefficienti tutti nulli. Una **base** di un sottospazio
$V$ è un insieme linearmente indipendente che lo genera. Tutte le basi di $V$
hanno la stessa cardinalità, che prende il nome di dimensione di $V$.

Il rango di $\mathbf{A}$ ammette quattro caratterizzazioni equivalenti:

- il numero di pivot nella forma a scala ridotta;
- $\dim\operatorname{im}(\mathbf{A})$, cioè il massimo numero di colonne
  linearmente indipendenti;
- il massimo numero di righe linearmente indipendenti (il rango per righe e
  quello per colonne coincidono);
- il numero di valori singolari non nulli nella decomposizione ai valori
  singolari $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$,
  introdotta nella {doc}`sezione sull'algebra lineare <algebra-lineare>`.

Da queste caratterizzazioni seguono due maggiorazioni di uso continuo:
$\operatorname{rank}(\mathbf{A})\le\min(m,n)$ e, soprattutto,

$$
\operatorname{rank}(\mathbf{A}\mathbf{B})
\le \min\!\big(\operatorname{rank}(\mathbf{A}),
\operatorname{rank}(\mathbf{B})\big),
$$

che è la disuguaglianza alla base di ogni collo di bottiglia. Se, ad esempio,
si fattorizza $\mathbf{W}\in\mathbb{R}^{m\times n}$ come $\mathbf{B}\mathbf{A}$,
con $\mathbf{B}\in\mathbb{R}^{m\times r}$ e
$\mathbf{A}\in\mathbb{R}^{r\times n}$, [si passa da $mn$ parametri a
$r(m+n)$, e in cambio si rinuncia a tutte le matrici di rango maggiore di
$r$]{.pt-matita}. È l'aritmetica di LoRA {cite}`hu2022lora`, dei sistemi di
raccomandazione basati sulla fattorizzazione e degli autoencoder lineari.

Nell'aritmetica in virgola mobile il rango così definito è una quantità
fragile: una perturbazione generica, anche minima, rende di rango pieno una
matrice singolare. Per questo si usa il **rango numerico** (*numerical rank*),
cioè il numero di valori singolari che superano una soglia proporzionale a
$\sigma_{\max}$ e alla precisione di macchina; è la quantità che calcola
`numpy.linalg.matrix_rank`. Su dati reali la domanda sensata riguarda quindi
la rapidità con cui i valori singolari decrescono, cioè il decadimento dello
spettro, e non il loro annullamento. Il teorema
dell’{doc}`approssimazione di rango basso </Matematica/ortogonalita-proiezioni>`
dice quanto si perde fermandosi alle prime $r$ direzioni.

`````

```python
import numpy as np
# rango pieno, rango carente, e il collo di bottiglia
rng = np.random.default_rng(0)

W_stretta = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 300))
print(W_stretta.shape, np.linalg.matrix_rank(W_stretta))   # -> (200, 300) 4

print(200 * 300, 200 * 4 + 4 * 300)   # numeri da regolare -> 60000 2000

# la terza riga è la somma delle prime due: tre righe, due direzioni
T = np.array([[1.0, 2.0, 3.0],
              [0.0, 1.0, 1.0],
              [1.0, 3.0, 4.0]])
print(np.linalg.matrix_rank(T))       # -> 2

# e le righe autonome sono due anche contando per colonne
print(np.linalg.matrix_rank(T.T))     # -> 2
```

## Quando le equazioni sono più delle incognite

Nel problema del grano le equazioni erano tante quante le incognite, e nella
tabella dell'editore i vincoli effettivi erano meno delle caselle. Nel machine
learning classico (regressione, modelli lineari e additivi) il caso frequente è
l'opposto: le equazioni sono migliaia, una per ogni esempio osservato, e le
incognite poche, cioè i parametri del modello. Un sistema di questo tipo non ha
quasi mai soluzione, perché i dati contengono rumore e nessuna retta passa
esattamente per mille punti sparsi. In una rete che ha più parametri che esempi
accade di solito il contrario: le soluzioni esatte, quando esistono, sono
infinite.

Rinunciare a risolvere il sistema sarebbe assurdo, e allora si cambia la
domanda: [se non si può azzerare l'errore, si cerca la scelta che lo rende il
più piccolo possibile]{.pt-matita}. La {doc}`sezione su ortogonalità e
proiezioni </Matematica/ortogonalita-proiezioni>` risponde a questa domanda con
una costruzione geometrica: il punto dell'immagine di $\mathbf{A}$ più vicino a
$\mathbf{b}$ è la sua proiezione ortogonale, l'ombra che darebbe un sole a
picco.

## In pratica, con NumPy

```python
import numpy as np

A = np.array([[3.0, 2.0, 1.0],
              [2.0, 3.0, 1.0],
              [1.0, 2.0, 3.0]])
b = np.array([39.0, 34.0, 26.0])

np.linalg.solve(A, b)        # sistema quadrato non singolare
np.linalg.matrix_rank(A)     # rango numerico -> 3
np.linalg.lstsq(A, b, rcond=None)[0]   # funziona anche se A è singolare
                                       # o rettangolare: minimi quadrati
```

La funzione `solve` richiede una matrice quadrata e invertibile, cioè con il
nucleo ridotto al solo vettore nullo; una matrice quadrata che non è
invertibile si dice *singolare*. Su una matrice quadrata l'errore
`LinAlgError` arriva soltanto se la fattorizzazione incontra un pivot
esattamente nullo. Su
una matrice singolare a meno degli arrotondamenti, che con i dati reali è la
situazione normale, la funzione non segnala nulla e restituisce un vettore
enorme.

La funzione `lstsq`, invece, restituisce sempre un risultato: anche quando le
soluzioni sono infinite (sceglie quella di norma minima) e anche quando non ce
n'è nessuna (sceglie il vettore che minimizza l'errore). Questo comportamento è
comodo ma insidioso, perché [una risposta arriva comunque, e devi sapere a
quale delle tre situazioni corrisponde]{.pt-matita}. Per vederlo bastano due
colonne uguali a meno di un'unità di macchina:

```python
import numpy as np
u = 2.0 ** -52                                  # un'unità di macchina
A = np.array([[1.0, 1.0], [1.0, 1.0 + u]])      # due colonne quasi uguali
b = np.array([1.0, 2.0])
print(np.linalg.matrix_rank(A))                 # rango numerico
print(np.linalg.solve(A, b))                    # nessun errore, numeri enormi
x = np.linalg.lstsq(A, b, rcond=None)[0]
print(np.round(x, 2), round(np.linalg.norm(A @ x - b), 2))  # e il suo residuo
```

```text
1
[-4.50359963e+15  4.50359963e+15]
[0.75 0.75] 0.71
```

Il rango numerico è 1: per `matrix_rank` le due colonne sono la stessa.
`solve` non se ne accorge e restituisce due numeri dell'ordine di $10^{15}$.
`lstsq` usa la stessa soglia di `matrix_rank`, e vede due equazioni con lo
stesso primo membro e secondi membri diversi, $1$ e $2$: tratta quindi il
sistema come incompatibile e, fra i vettori che rendono minimo l'errore,
restituisce quello di norma minima, con le due componenti uguali a $0{,}75$.
Il residuo di $0{,}71$, diverso da zero, è il segno che per `lstsq` una
soluzione esatta non esiste.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un sistema lineare si legge in due modi. Per righe è una lista di promesse da
  mantenere tutte insieme; per colonne è la domanda «con quali dosi di questi
  barattoli ottengo quel colore?». La seconda lettura mostra subito quando la
  richiesta non si può soddisfare.
- L’eliminazione risolve il sistema con tre mosse che non cambiano le
  soluzioni: scambiare due equazioni, moltiplicarne una per un numero diverso
  da zero, sommare a una il multiplo di un'altra. Con queste mosse si fanno
  sparire le incognite una alla volta, finché le equazioni non prendono la
  forma di una scaletta.
- Gli esiti sono tre e solo tre: una soluzione, nessuna, oppure infinite.
  Quando un'equazione ripete sotto altra forma ciò che dicono le altre (i
  totali di riga e di colonna di una tabella ne sono un esempio classico),
  restano delle scelte libere, e i dati da soli non bastano a decidere.
- Quando le equazioni sono più delle incognite, di solito una soluzione esatta
  non c'è, e si cerca quella che sbaglia di meno.
- L’immagine è il piano delle ombre che si possono ottenere, e dice se una
  richiesta si può soddisfare; il nucleo è la direzione lungo la quale
  l'oggetto si sposta senza che l'ombra cambi, e dice quale informazione va
  perduta per sempre all'arrivo. Le direzioni di partenza si dividono fra
  immagine e nucleo, e la somma torna sempre.
- Il rango conta quante righe (o colonne, che è lo stesso) portano qualcosa di
  nuovo. Una tabella grande di rango basso è grande solo all'apparenza: si
  riscrive come un passaggio attraverso una strettoia, e i numeri da regolare
  diminuiscono drasticamente.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- $\mathbf{A}\mathbf{x}=\mathbf{b}$ si legge per righe
  ($\mathbf{r}_i^\top \mathbf{x} = b_i$, intersezione di iperpiani) o per
  colonne ($\mathbf{b}$ come combinazione lineare delle colonne). La seconda
  lettura basta da sola a rispondere alla domanda sull'esistenza.
- L’eliminazione di Gauss applica operazioni di riga invertibili alla matrice
  aumentata e la porta in forma a scala; richiede $\Theta(n^3)$ operazioni, va
  accompagnata dal pivoting parziale per la stabilità numerica ed è preferibile
  al calcolo esplicito di $\mathbf{A}^{-1}$.
- Teorema di Rouché–Capelli: il sistema è compatibile se e solo se
  $\operatorname{rank}(\mathbf{A}) =
  \operatorname{rank}([\,\mathbf{A}\mid\mathbf{b}\,])$, e in tal caso le
  soluzioni formano un sottospazio affine di dimensione $n-r$, con $r$ il
  rango comune.
- $\operatorname{im}(\mathbf{A})$ è lo span delle colonne, $\ker(\mathbf{A})$
  l'insieme dei vettori che la matrice manda nel vettore nullo, e l'insieme
  delle soluzioni è $\mathbf{x}_p + \ker(\mathbf{A})$. Vale
  $\dim\operatorname{im}+\dim\ker = n$: un nucleo non banale significa
  parametri non identificabili, che nessun insieme di dati permette di
  distinguere.
- Il rango è il numero di pivot, la dimensione dell'immagine, il massimo numero
  di righe o colonne indipendenti e il numero di valori singolari non nulli. La
  disuguaglianza $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le
  \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$ sta alla
  base di ogni fattorizzazione a collo di bottiglia. Su dati reali si guarda il
  decadimento dei valori singolari, non il loro annullamento.
```
`````

Dai sistemi lineari abbiamo ricavato tre domande da porre a una
trasformazione: che cosa produce (l'immagine), che cosa perde (il nucleo) e
quante direzioni indipendenti conserva (il rango). Il caso più comune nei dati,
però, è quello con più equazioni che incognite, nel quale di norma una
soluzione esatta non esiste. In quel caso, invece del punto che soddisfa
$\mathbf{A}\mathbf{x}=\mathbf{b}$, si cerca il punto dell'immagine di
$\mathbf{A}$ più vicino a $\mathbf{b}$, e lo si trova con le proiezioni.
