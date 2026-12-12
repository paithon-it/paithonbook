---
titolo_ricerca: "NumPy: calcolo numerico vettorizzato con gli array"
descrizione: "Che cos'è NumPy e come si usa: l'array ndarray, indicizzazione,
  broadcasting e vettorizzazione, per calcolare su interi insiemi di numeri
  senza cicli."
---
# NumPy: calcolo numerico vettorizzato

NumPy nasce nel 2005, quando Travis Oliphant riunisce in un solo progetto due
librerie concorrenti, *Numeric* e *Numarray*, e l'anno seguente ne esce la
versione NumPy 1.0. Al centro della libreria c'è l’**array N-dimensionale**, in
breve `ndarray`: una griglia di numeri, che può essere una fila, una tabella o
una pila di tabelle.

Su questo oggetto sono costruite Pandas, Matplotlib e scikit-learn. Anche
PyTorch e TensorFlow, che hanno un proprio motore di calcolo, lo usano come
formato comune per scambiare i dati con le altre librerie scientifiche di
Python. Per questo l'array di NumPy fa da ponte fra la matematica dei vettori e
delle matrici (elenchi e tabelle di numeri, che la
{doc}`sezione di algebra lineare </Matematica/algebra-lineare>` tratta per
esteso) e il codice che addestra i modelli.

L'array permette di *vettorizzare* i calcoli. In prima approssimazione,
vettorizzare un calcolo vuol dire eseguirlo su un intero blocco di numeri in una
volta sola, invece che su un numero alla volta.

## L'ndarray: perché non basta una lista

Una lista di Python può contenere numeri, ma non è pensata per eseguire calcoli
su di essi, e la ragione sta nel modo in cui i numeri sono disposti in memoria.

```{figure} ../figures/numpy-array-vs-liste.svg
:name: fig-array-vs-lista
:alt: "Due rappresentazioni della memoria a confronto. In alto una lista Python: una sequenza di riferimenti (puntatori), ciascuno dei quali indica un oggetto numerico collocato altrove, sparso nella memoria. In basso un array NumPy: i valori sono scritti uno dopo l'altro in un blocco contiguo, senza intermediari."
:width: 92%

Dove si trovano i numeri in memoria. Nella lista ogni numero è un oggetto a sé,
collocato in un punto qualsiasi della memoria, e per raggiungerlo bisogna
seguire il suo riferimento; nell'array i valori sono scritti uno dopo l'altro, e
il processore può leggerli a blocchi.
```

La {numref}`fig-array-vs-lista` mostra il motivo per cui l'array esiste. Un
processore è costruito per scorrere valori disposti uno di seguito all'altro, ed
è più lento quando deve seguire un **riferimento** dopo l'altro. Un riferimento,
detto anche puntatore (*pointer*), contiene l'indirizzo di memoria in cui si
trova il numero, e non il numero stesso.

Della disposizione compatta, però, approfitta il motore interno di NumPy,
scritto in C, che percorre l'array tutto in una volta; un ciclo scritto in
Python non ne trae vantaggio. Il C è un linguaggio molto più vicino all'hardware
di quanto lo sia Python: i programmi scritti in C si eseguono velocemente, ma
sono più scomodi da scrivere.

Le liste hanno anche un limite più elementare. In Python l'operatore `+` fra due
liste non somma i numeri, ma accoda la seconda lista alla prima (`[1, 2] + [3]`
dà `[1, 2, 3]`). Per sommare due liste elemento per elemento servirebbe un ciclo
scritto a mano, e NumPy esiste anche per evitare cicli come questo.

`````{tab} Elementare

Una lista Python è un contenitore *generico*: può tenere insieme un numero, una
stringa e perfino un'altra lista. Questa libertà però ha una conseguenza: per il
computer ogni elemento è una scatola separata, che si trova in un punto
qualsiasi della memoria. Per raddoppiare un milione di numeri, il computer deve
aprire le scatole una a una, chiedendosi ogni volta "che cos'è questo?".

L’`ndarray` fa la scelta opposta: tutti i suoi elementi sono dello stesso tipo e
stanno uno accanto all'altro, in un unico blocco compatto di memoria. Così si
perde la libertà di mescolare tipi diversi, ma in compenso [le operazioni sui
numeri diventano brevi da scrivere e molto più veloci da eseguire]{.pt-matita}.

Insieme al blocco, l'array conserva il passo con cui percorrerlo. In memoria i
numeri di una tabella sono scritti in fila, una riga dopo l'altra. Per leggere
una riga si avanza di uno in uno; per leggere una colonna di una tabella con
cinque colonne si salta di cinque in cinque, senza spostare nessun numero. Per
questo prendere una colonna, o una fetta della tabella, non costruisce niente
di nuovo: cambia soltanto il percorso con cui si legge il blocco che esiste già.

`````

`````{tab} Superiore

Un `ndarray` è una vista tipizzata su un blocco di memoria (*buffer*), descritta
da un `dtype` omogeneo (per esempio `float64` o `int32`), da una *forma*
(`shape`) e da un insieme di **stride**, che indicano di quanti byte occorre
spostarsi per passare all'elemento successivo lungo ciascun asse. Quando gli
stride coincidono con quelli che si ricavano dalla forma, l'array si dice
**contiguo** (in ordine C se è memorizzato per righe, in ordine Fortran se è
memorizzato per colonne), e un ciclo in C può percorrerlo in sequenza.

La contiguità è quindi una proprietà del modo in cui l'array legge il buffer, e
non fa parte della sua definizione; si verifica con `.flags` (`C_CONTIGUOUS`,
`F_CONTIGUOUS`). La distinzione ha conseguenze pratiche: una colonna estratta da
una matrice, `M[:, 0]`, è un `ndarray` del tutto legittimo ma non contiguo, e la
trasposta `M.T` è F-contigua ma non C-contigua.

Da questa struttura seguono due proprietà. In primo luogo, l'estrazione di una
fetta e la trasposizione restituiscono sempre *viste*: si limitano a
ricalcolare gli stride, a costo zero e senza copiare i dati. [Gli stride
esistono proprio perché la contiguità non è garantita]{.pt-matita}, e grazie a
loro una vista descrive anche dati che non stanno in fila. Anche `reshape`
restituisce una vista quando gli stride della nuova forma si possono ricavare
da quelli vecchi; altrimenti esegue una copia.

In secondo luogo, le operazioni elemento per elemento sono affidate a cicli in C
compilati e vettorizzati con istruzioni SIMD, che evitano l’*overhead*
dell'interprete, il lavoro aggiuntivo che Python compie a ogni iterazione.
L'algebra lineare vera e propria (i prodotti fra matrici di numeri decimali o
complessi) passa invece per librerie BLAS ottimizzate; sui numeri interi NumPy
usa un semplice ciclo in C, molto più lento.

Il `dtype` fisso ha però conseguenze che con una lista non si presentano. Gli
interi, ad esempio, sono rappresentati con un numero finito di bit e, quando il
risultato non è rappresentabile, traboccano senza alcun avviso, secondo
l'aritmetica modulare:

```python
import numpy as np
a = np.array([100, 100, 100], dtype=np.int8)
a * 2        # -> array([-56, -56, -56], dtype=int8)
```

I numeri decimali hanno per impostazione predefinita il tipo `float64`, mentre
PyTorch lavora di norma in `float32`. Un tensore ottenuto con `torch.from_numpy`
conserva il `float64`, e se viene passato a uno strato in `float32` l'esecuzione
si interrompe con l'errore `mat1 and mat2 must have the same dtype`.

Quando in un'operazione si incontrano due dtype, il tipo del risultato segue le
regole di NumPy 2 (NEP 50). Un numero Python è «debole»: se è dello stesso
genere dell'array, intero con intero o decimale con decimale, ne adotta il dtype
(`np.float32(1) + 1.0` resta `float32`). Se il genere è diverso, prevale il
dtype predefinito del nuovo genere (un array `int8` più `1.0` dà `float64`). Un
intero Python che non è rappresentabile nel dtype dell'array solleva
`OverflowError`, invece di allargare il dtype (`a + 200`, con `a` di tipo
`int8`). Uno scalare o un array NumPy è invece «forte»: `float32` più `float64`
dà `float64`.

`````

## Creare un array

Le funzioni che creano un array sono poche, e ricorrono di continuo.

```python
import numpy as np

np.array([1, 2, 3])          # da una lista Python
np.zeros((2, 3))             # tabella di zeri con 2 righe e 3 colonne
np.ones(4)                   # vettore di 1 -> array([1., 1., 1., 1.])
np.arange(0, 10, 2)          # come range, ma array -> array([0, 2, 4, 6, 8])
np.linspace(0, 1, 5)         # 5 punti equispaziati tra 0 e 1 inclusi

rng = np.random.default_rng(0)   # generatore con seme, per risultati riproducibili
rng.normal(size=(2, 2))          # tabella 2×2 di numeri casuali "a campana"
```

La prima riga, `import numpy as np`, vuol dire «importa numpy e, in questo
programma, chiamalo `np`». La parola `as` assegna alla libreria un nome
abbreviato, e da quel momento ogni strumento della libreria si scrive
`np.qualcosa`. Chi programma può scegliere il nome che preferisce (funzionerebbe
anche `numpy.array(...)`, senza abbreviazione, o `as npy`), ma `np` per NumPy,
`pd` per Pandas e `plt` per Matplotlib sono convenzioni così universali che
cambiarle rende il codice illeggibile per gli altri.

In `np.zeros((2, 3))` le parentesi sono doppie perché la funzione riceve *un
solo* argomento, la forma dell'array, e la forma è una coppia di numeri che si
scrive a sua volta fra parentesi, sempre nello stesso ordine: prima le righe,
poi le colonne. Per un array a una dimensione la forma è un numero solo, e le
parentesi doppie non servono: per questo si scrive `np.ones(4)`. La forma di un
array già creato si legge con l'attributo `.shape`.

La funzione `arange` è pensata per gli interi: si fissa il passo, e il numero di
punti ne è la conseguenza. Con un passo decimale, infatti, il numero di punti
prodotti da `arange` dipende dagli arrotondamenti: `np.arange(0.1, 0.4, 0.1)`
contiene anche `0.4`, l'estremo che dovrebbe restare escluso. La funzione
`linspace` fa il contrario, cioè divide un intervallo in un numero *esatto* di
punti, ed è quella adatta per disegnare curve.

Il generatore di numeri casuali moderno si costruisce con `default_rng(seme)`.
Un programma deterministico, però, non produce numeri davvero casuali: li
calcola con una formula che li fa *sembrare* casuali, e per questo si dicono
*pseudo-casuali*. Il **seme** (*seed*) è il numero da cui la formula parte, e lo
0 del codice è una scelta qualunque. Con lo stesso seme la formula produce la
stessa sequenza a ogni esecuzione, anche sulla macchina di un'altra persona; con
un seme diverso produce una sequenza diversa, ugualmente valida. [Fissare il
seme rende quindi l'esperimento ripetibile]{.pt-matita}, e la ripetibilità è il
requisito minimo di ogni lavoro scientifico serio. Senza un seme, NumPy parte da
un valore fornito dal sistema operativo, e ogni esecuzione produce numeri
diversi.

La garanzia della stessa sequenza vale a parità di versione di NumPy, perché la
libreria, come dichiara, si riserva di cambiare la formula quando ne trova una
migliore. Per questo chi deve ritrovare gli stessi numeri anche fra dieci anni
annota nel proprio lavoro la versione usata.

Nell'ultima riga, `size=(2, 2)` è un argomento passato per nome, la scrittura
già incontrata nelle {doc}`basi di Python </Python/basi>`, e stabilisce quanto
dev'essere grande il risultato.

L'espressione «a campana» descrive la forma del grafico che si ottiene contando
quanti numeri escono vicino a ciascun valore: quasi tutti cadono vicino allo
zero, e sono sempre meno man mano che ci si allontana, in modo simmetrico. È la
distribuzione che compare più spesso in statistica, perché descrive bene le
grandezze che risultano dalla somma di tanti piccoli effetti indipendenti l'uno
dall'altro, come il totale di molti lanci di un dado. Si chiama **distribuzione
normale**, o gaussiana, e la
{doc}`sezione di probabilità e statistica </Matematica/probabilita-statistica>`
ne presenta la formula e il grafico.

## Indicizzazione e slicing

Un array si indicizza con le stesse parentesi quadre delle liste (`numeri[0]` è
il primo elemento), ma fra le parentesi si possono indicare più posizioni
insieme, separate da una virgola, una per ciascuna direzione lungo cui l'array
si estende. Queste direzioni si chiamano **assi** (*axes*): in una tabella sono
le righe e le colonne.

```{figure} ../figures/numpy-indexing-reshape-vettoriale.svg
:name: fig-slicing-numpy
:alt: "Un array di quattro righe per sei colonne disegnato come un'unica griglia, con tre selezioni evidenziate in tre colori diversi e spiegate da una legenda a lato: un'intera riga, un'intera colonna e una sottomatrice due per due presa incrociando un intervallo di righe e uno di colonne."
:width: 96%

Lo slicing visto su una griglia. Il primo indice sceglie fra le righe, il
secondo fra le colonne, e la selezione è l'incrocio dei due tagli.
```

Nessuna delle tre selezioni della {numref}`fig-slicing-numpy` copia i dati: sono
tutte **viste** (*views*) sullo stesso array in memoria, e [scrivere un valore
in una vista cambia l'array originale]{.pt-matita}. È la differenza più
insidiosa rispetto alla fetta di una lista, che invece è una copia.

```python
lista = [10, 20, 30, 40]
fetta = lista[1:3]          # una copia
fetta[0] = 999
lista                       # -> [10, 20, 30, 40]   la lista è intatta

vettore = np.array([10, 20, 30, 40])
vista = vettore[1:3]        # NON una copia: una finestra sugli stessi numeri
vista[0] = 999
vettore                     # -> array([ 10, 999,  30,  40])   l'array è cambiato
```

Questo comportamento è voluto: una fetta di un array da un milione di elementi
si ottiene senza copiare niente, e il tempo e la memoria necessari restano
contenuti. Quando serve una copia vera, la si chiede in modo esplicito con
`.copy()`.

```python
x = np.array([10, 20, 30, 40, 50])
x[0]        # np.int64(10)  il primo (si conta da zero)
x[-1]       # np.int64(50)  l'ultimo: gli indici negativi contano dalla fine
x[1:4]      # array([20, 30, 40])  slice: da 1 incluso a 4 escluso

M = np.arange(12).reshape(3, 4)   # i numeri 0..11 ridisposti in 3 righe e 4 colonne
                                  # con un argomento solo, arange parte da zero;
                                  # reshape attaccato col punto lavora su ciò che
                                  # arange ha appena prodotto, senza dargli un nome
M[1, 2]     # np.int64(6)  seconda riga, terza colonna: gli indici sono 1 e 2
M[:, 0]     # tutte le righe, colonna 0 -> array([0, 4, 8])
M[0]        # prima riga intera -> array([0, 1, 2, 3])
```

Gli indici si contano sempre da zero, quindi l'indice `1` indica il secondo
elemento, e `M[1, 2]` si trova nella seconda riga e nella terza colonna. Un
indice negativo conta a partire dalla fine, e `x[-1]` è l'ultimo elemento,
qualunque sia la lunghezza dell'array. In una fetta (*slice*), infine, il
secondo estremo è escluso (`x[1:4]` dà tre elementi), come nelle liste e per
le stesse ragioni: fra queste, la lunghezza della fetta è la differenza dei due
indici.

Resta da spiegare la forma delle uscite. La scritta `np.int64(10)` è il modo in
cui NumPy 2 *mostra* un proprio numero intero quando lo si scrive
nell'interprete: oltre al valore, indica il tipo. Il valore `x[0]` è un intero a
64 bit, che nei calcoli si comporta come il numero 10 ma non è un `int` di
Python. Dove serve un `int`, ad esempio per il modulo `json`, si scrive
`int(x[0])`, mentre `print(x[0])` stampa semplicemente `10`. Chi arriva da un
tutorial scritto per NumPy 1, dove compariva soltanto `10`, trova questa
differenza qui e in tutti i punti in cui da un array si estrae un singolo
valore.

Esiste poi un modo di indicizzare che in Python puro richiederebbe un ciclo con
un `if`.

`````{tab} Elementare

L’**indicizzazione booleana** seleziona gli elementi che soddisfano una
condizione. Scrivi la domanda ("quali sono maggiori di 25?"), e NumPy ti
restituisce solo quegli elementi:

```python
x = np.array([10, 20, 30, 40, 50])
x > 25            # array([False, False,  True,  True,  True])
x[x > 25]         # array([30, 40, 50])  tieni solo i "True"
```

Quando la usi per leggere, la condizione produce un array nuovo, in cui i valori
scelti sono ricopiati: qui la regola delle fette non vale, e scrivere sul
risultato non cambia `x`. Se invece metti la condizione a sinistra dell'uguale,
scrivi direttamente sull'originale, e puoi correggere molti valori in una volta
sola:

```python
x[x > 25] = 0     # array([10, 20,  0,  0,  0])
```

Le condizioni si possono anche combinare: `&` vuol dire «e», `|` vuol dire
«oppure», e ciascuna condizione va racchiusa fra parentesi tonde.

```python
y = np.array([10, 20, 30, 40, 50])
y[(y > 15) & (y < 45)]    # array([20, 30, 40])
```

È il modo naturale per filtrare i dati, ad esempio per "tenere solo i clienti
con più di 25 anni" o per "azzerare i valori negativi".

`````

`````{tab} Superiore

Una condizione come `x > 25` produce una **maschera booleana** (*boolean mask*),
cioè un array di `bool` della stessa forma dell'array di partenza. Usata come
indice, `x[mask]` estrae gli elementi in cui la maschera vale `True` e
restituisce un array 1-D che è sempre una *copia*. Gli elementi selezionati, in
generale, non si trovano a passo costante: non esiste quindi uno stride che li
descriva, e senza stride non si può costruire una vista. La copia avviene anche
quando, per caso, un passo costante esisterebbe, perché la regola dipende dalla
forma dell'indicizzazione e non dai valori della maschera. La stessa maschera si
usa anche in assegnazione, `x[mask] = 0`, che invece scrive sul buffer
originale.

Le maschere si combinano con gli operatori bit a bit (*bitwise*) `&`, `|`, `~`,
e non con `and`/`or`. Questi ultimi, applicati a un array, solleverebbero
`ValueError: The truth value of an array ... is ambiguous`, perché richiedono un
unico valore `True` o `False` a un oggetto che ne contiene molti.

Le parentesi attorno a ciascun confronto sono necessarie, perché `&` ha una
precedenza più alta di `>`: l'espressione `x > 15 & x < 45` verrebbe quindi
letta come `x > (15 & x) < 45`. Si tratta di un confronto a catena, che Python
scompone in `(x > (15 & x)) and ((15 & x) < 45)`. L’`and` richiede di nuovo un
unico valore di verità a un array intero, e l'espressione si interrompe con lo
stesso `ValueError`; con un array di decimali l'errore è invece un `TypeError`,
perché `&` non è definito sui numeri decimali.

L'indicizzazione booleana è lo strumento di base della pulizia dei dati:
sostituisce interi cicli con un'unica espressione dichiarativa.

`````

## Broadcasting: sommare forme diverse senza cicli

Nell'algebra lineare la somma di una riga e di una colonna di dimensioni diverse
non è definita, e molti linguaggi di programmazione la rifiutano. NumPy le dà un
significato con una regola detta **broadcasting**: le forme più piccole vengono
espanse virtualmente finché le due forme combaciano
({numref}`fig-broadcasting`).

```{figure} ../figures/broadcasting-numpy.svg
:name: fig-broadcasting
:alt: Una riga 1×4 si ripete verso il basso e una colonna 3×1 verso destra, sommandosi in una matrice 3×4.
:width: 90%

Broadcasting: una riga $(1\times 4)$, cioè una riga per quattro colonne, e una
colonna $(3\times 1)$ si espandono virtualmente, ciascuna lungo la dimensione
che le manca, e si sommano in una matrice $(3\times 4)$, senza che nessun dato
venga copiato in memoria.
```

`````{tab} Elementare

Devi riempire una tabella di prezzi. Hai i prezzi base di 4 prodotti, scritti in
una riga, e i sovrapprezzi di 3 regioni, scritti in una colonna, e ti servono
tutte le combinazioni di prezzo e sovrapprezzo. Invece di scrivere un doppio
ciclo, sommi direttamente la riga e la colonna: NumPy ripete la riga lungo le
righe della tabella e la colonna lungo le colonne, e calcola l'intera griglia:

```python
a = np.array([10, 20, 30, 40])    # riga: 4 prezzi base
b = np.array([[1], [2], [3]])     # colonna: 3 sovrapprezzi
a + b                             # tabella 3x4, senza un solo for
# array([[11, 21, 31, 41],
#        [12, 22, 32, 42],
#        [13, 23, 33, 43]])
```

Osserva le parentesi quadre di `b`, che sono doppie: `[1, 2, 3]` sarebbe una
*riga* di tre numeri, mentre `[[1], [2], [3]]` è formato da tre righe di un
numero ciascuna, cioè da una colonna. Le parentesi esterne racchiudono l'intera
tabella, quelle interne una riga alla volta.

NumPy confronta le due forme partendo da destra, e alla più corta aggiunge in
testa dei lati di lunghezza uno: così un array di quattro numeri conta come una
riga di quattro. Poi, dove una delle due forme ha $1$ e l'altra ha $n$, quel
lato viene "steso" fino a $n$. [La ripetizione è solo apparente: rende possibile
la somma senza occupare altra memoria]{.pt-matita}.

Se anche i sovrapprezzi fossero scritti in una riga, tre numeri contro quattro,
NumPy si fermerebbe con un errore: nessuno dei due lati vale $1$, quindi non c'è
niente da stendere, e nessuno ha stabilito quale sovrapprezzo vada abbinato a
quale prezzo.

`````

`````{tab} Superiore

[Il broadcasting allinea le forme da destra]{.pt-matita}. Due assi sono
compatibili se hanno la stessa lunghezza oppure se uno dei due vale $1$; in
quest'ultimo caso quell'asse viene esteso senza copia. Nel seguito `a` e `b`
sono identificatori del codice, e per questo sono scritti in tondo: il grassetto
matematico è riservato a vettori e matrici, non ai nomi di un programma. Con `a`
di forma $(4,)$ e `b` di forma $(3,1)$ si ha:

$$
(4,) \;\text{ con }\; (3,1) \;\longrightarrow\;
(1,4) \;\text{ con }\; (3,1) \;\longrightarrow\; (3,4).
$$

L'asse mancante di $a$ viene inserito a sinistra con lunghezza $1$, e poi ogni
asse di lunghezza $1$ viene esteso lungo la dimensione corrispondente
dell'altro operando. La somma equivale a $S_{ij}=a_j+b_i$, dove $S$ è il
risultato di forma $(3,4)$, ma viene calcolata in C senza materializzare le
copie: gli stride dell'asse esteso sono posti a $0$, e in questo modo lo stesso
dato viene riletto più volte.

Con uno stride nullo più celle corrispondono allo stesso byte, e per questo la
vista restituita da `np.broadcast_to` è in sola lettura: un'assegnazione su di
essa solleva `ValueError: assignment destination is read-only`, perché non
sarebbe definito quale delle celle sovrapposte debba prevalere.

Il broadcasting permette, per esempio, di sottrarre la media di ciascuna colonna
da un'intera matrice di dati con `X - X.mean(axis=0)`. L'argomento `axis` indica
lungo quale asse si esegue la riduzione, e quell'asse scompare dalla forma del
risultato: se `X` ha forma $(n, d)$, `X.mean(axis=0)` ha forma $(d,)$ e si
allinea da destra con $(n, d)$. La media di ciascuna riga, `X.mean(axis=1)`, ha
invece forma $(n,)$, e per sottrarla serve `keepdims=True`, che conserva l'asse
ridotto con lunghezza $1$ e produce la forma $(n, 1)$.

Senza questo argomento le forme non sono compatibili e NumPy si ferma con un
errore, tranne in tre casi. Con $n = 1$ il risultato è corretto per caso; con
$n = d$ NumPy allinea le forme senza avvisare, ma sull'asse sbagliato; con
$d = 1$ estende tutte e due le forme e restituisce una matrice $(n, n)$.
Quest'ultimo caso è il più insidioso: una previsione di forma $(n, 1)$ meno un
bersaglio di forma $(n,)$ dà una matrice $(n, n)$, e l'errore quadratico medio
calcolato su di essa è un numero sbagliato, ottenuto senza alcun avviso.

`````

Il movimento con cui la riga e la colonna si stendono sulla griglia è più facile
da vedere che da descrivere ({numref}`fig-broadcasting-si-stende`).

```{figure} ../figures/broadcasting-si-stende.svg
:name: fig-broadcasting-si-stende
:alt: La riga di quattro numeri scende di riga in riga e la colonna di tre numeri attraversa le colonne; in ogni cella restano due caselle tratteggiate con i valori letti, e la griglia di tre righe per quattro colonne si riempie con le somme.
:width: 95%

Il broadcasting mentre avviene: la riga scende di riga in riga, la colonna
attraversa le colonne, e in ogni cella in cui sono passate resta una coppia di
caselle tratteggiate. Le caselle sono letture dello stesso dato, non copie:
dodici celle si riempiono a partire da soli sette numeri, perché il lato che si
stende viene riletto invece che ricopiato.
```

## Vettorizzazione: quanto conta davvero

Array, viste e broadcasting esistono per una ragione, la velocità. In senso
stretto, "vettorizzare" significa sostituire un ciclo Python con un'operazione
sull'intero array. Il guadagno di tempo si misura con `%timeit`, un comando dei
notebook che cronometra l'istruzione scritta alla sua destra; qui il `%` non
indica il resto della divisione.

```python
import numpy as np

x = np.random.default_rng(0).random(1_000_000)

def raddoppia_loop(v):          # la versione "a mano"
    out = np.empty_like(v)      # empty non azzera: dentro c'è spazzatura,
                                # e tocca al ciclo riempirla tutta
    for i in range(len(v)):
        out[i] = 2 * v[i]
    return out

%timeit raddoppia_loop(x)       # ~100 millisecondi
%timeit 2 * x                   # ~0,2 millisecondi

# e adesso il rovescio, che serve a capire da dove venga il guadagno:
lista = x.tolist()              # gli stessi numeri, in una lista Python
%timeit [2 * v for v in lista]  # ~40 millisecondi
%timeit [2 * v for v in x]      # ~85 millisecondi: stesso ciclo, altro contenitore
```

Il comando `%timeit` appartiene a IPython, il programma che esegue le celle dei
notebook, e non al linguaggio Python: in gergo è un comando *magic*. Per questo
in un normale file `.py` non funziona, e lì si usa al suo posto il modulo
`timeit` della libreria standard. Il comando ripete l'istruzione molte volte e
riporta il tempo medio, quanto se ne discostano le singole ripetizioni
(`mean ± std. dev.`) e il numero di ripetizioni.

`````{tab} Elementare

Le prime due misure riguardano la stessa operazione, raddoppiare un milione di
numeri, ma il secondo modo è di solito centinaia di volte più veloce, e la
ragione sta tutta nel ciclo che sparisce. Prima di ogni moltiplicazione,
infatti, il ciclo deve fare il controllo già incontrato: aprire la scatola e
chiedersi "che cos'è questo?". [Il ciclo Python lo fa un milione di volte,
`2 * x` una volta sola]{.pt-matita}, perché a percorrere il blocco è il motore
in C. Che i numeri stiano in fila serve a questo motore, che
li legge a manciate, e non a un ciclo scritto in Python.

Vale anche il contrario: se scrivi comunque un ciclo, farlo passare su un array
invece che su una lista lo rende più lento, perché a ogni ripetizione l'array
deve chiudere il numero in una scatola, che nella lista esisteva già.

Il calcolo sul blocco intero, però, produce nei passaggi intermedi altri blocchi
grandi quanto il primo, e per ciascuno serve memoria libera: è un limite che si
nota soltanto quando i dati sono grandi. In generale, con NumPy vale una regola
pratica: *se stai scrivendo un `for` su un array, quasi sempre esiste un modo
per evitarlo*.

`````

`````{tab} Superiore

Il divario fra le prime due misure è di due o tre ordini di grandezza (circa
$100$ ms il ciclo, circa $0{,}2$ ms la forma vettorizzata), e nasce
dall’*overhead* dell'interprete. Ogni iterazione in Python comporta un controllo
di tipo, l'allocazione di oggetti e un dispatch dinamico; la forma vettorizzata
sposta invece il ciclo in codice C compilato, che opera su memoria contigua, con
una buona località di cache e, dove è disponibile, la vettorizzazione SIMD.

La località di cache spiega perché la contiguità conta anche all'interno del
codice C. La memoria centrale (DRAM) trasferisce i dati a blocchi, detti
**righe di cache** (*cache lines*), di solito di 64 byte, cioè otto `float64`
consecutivi, e li consegna a una gerarchia di memorie piccole e veloci, vicine
al processore.
La cache L1 contiene qualche decina di kilobyte e risponde in circa un
nanosecondo; la L2 contiene da qualche centinaio di kilobyte a pochi megabyte,
la L3, condivisa fra i core, decine di megabyte, con latenze che salgono fino
alla decina di nanosecondi. La DRAM, invece, richiede un centinaio di
nanosecondi.

Un ciclo che percorre un blocco contiguo usa tutti gli otto numeri di ogni riga
caricata, e il *prefetcher* dell'hardware, che riconosce l'accesso sequenziale,
carica le righe successive prima che servano: in questo modo la latenza della
DRAM resta nascosta. Un ciclo che salta con passo di otto elementi usa invece un
solo numero su otto di ogni riga, e trasferisce quindi otto volte i byte
necessari. Una lista Python, con gli oggetti sparsi nella memoria, aggiunge a
questo un salto imprevedibile per ogni elemento. È la stessa gerarchia di
memorie che la {doc}`sezione sulla memoria della GPU </GPU/gerarchia-memoria>`
descrive con altri numeri e con lo stesso principio: il costo sta nello spostare
i dati più che nell'eseguire calcoli su di essi.

Le ultime due misure servono a separare i due fattori, l’*overhead*
dell'interprete e la contiguità della memoria, e a stabilire quale dei due
incida di più.
Lo stesso ciclo Python, che legge un elemento alla volta, impiega dal doppio al
triplo del tempo (a seconda della macchina) quando legge da un `ndarray` invece
che da una lista, e fra le due righe l'unica differenza è il contenitore letto.
La ragione è che ogni lettura deve racchiudere il numero grezzo in un oggetto
`np.float64` (*boxing*), mentre nella lista quell'oggetto esiste già. In
definitiva, [la contiguità serve al ciclo in C e non a quello in
Python]{.pt-matita}: un `ndarray` è veloce quando lo si elabora tutto in una
volta, e chi "ottimizza" un ciclo Python convertendo la lista in array lo
rallenta.

Il meccanismo su cui poggia la forma vettorizzata si chiama **ufunc**
(*universal function*). Le ufunc (ad esempio `np.add`, `np.multiply` e
`np.sqrt`) e gli operatori che le richiamano applicano una funzione compilata a
tutti gli elementi, con il broadcasting. Le ufunc, a differenza degli
operatori, accettano inoltre l'argomento `out=`, che scrive il risultato in un
array già allocato invece di crearne uno nuovo.

La vettorizzazione ha però due limiti. Il primo riguarda gli array intermedi:
un’espressione come `a * b + c` può crearne, e `out=` serve a evitarli. Il
secondo riguarda gli algoritmi intrinsecamente sequenziali, in cui ogni passo
dipende dal precedente e non esiste un'operazione sull'intero array che li
esprima.

Il nome di `np.vectorize` è fuorviante: la funzione non vettorizza niente, ma
esegue un ciclo Python che chiama la funzione data su ogni elemento, e la
documentazione stessa avverte che serve per comodità e non per velocità. Su un
milione di elementi impiega quindi un tempo paragonabile a quello del ciclo
scritto a mano, e centinaia di volte quello di `2 * x`.

`````

## Algebra lineare, in una riga

Un vettore è una fila di numeri e una matrice è una tabella di numeri; che cosa
siano, e quali calcoli si possano eseguire su di essi, lo spiega la
{doc}`sezione di algebra lineare </Matematica/algebra-lineare>`. Per usarli in
NumPy basta sapere una cosa sola: ogni operazione si scrive in una riga. Il
prodotto scalare, il prodotto matrice-vettore e il prodotto fra matrici si
scrivono tutti con l'operatore `@`, e il modulo `np.linalg` raccoglie le altre
operazioni. Si noti che il prodotto con `*` è un'altra operazione: moltiplica
elemento per elemento ($\odot$), come fa la somma, e quindi `A * A` è diverso da
`A @ A`.

```python
A = np.array([[1., 2.],
              [3., 4.]])
v = np.array([1., 1.])

A @ v                  # prodotto matrice-vettore -> array([3., 7.])
A @ A                  # prodotto matrice-matrice
v @ v                  # prodotto scalare -> np.float64(2.0)

np.linalg.norm(v)      # norma euclidea
np.linalg.inv(A)       # inversa
np.linalg.solve(A, v)  # risolve A z = v  (più stabile dell'inversa)
```

I due numeri di `A @ v` si verificano a mente. Ciascuno si ottiene moltiplicando
una riga di `A` elemento per elemento per `v` e sommando i prodotti, e poiché
gli elementi del vettore valgono tutti uno resta la somma della riga: $3$ è
$1 + 2$ e $7$ è $3 + 4$.

Per risolvere un sistema di equazioni $\mathbf{A}\mathbf{z} = \mathbf{v}$, cioè
per trovare il vettore $\mathbf{z}$ che, moltiplicato per $\mathbf{A}$, dà
$\mathbf{v}$, si usa `np.linalg.solve` e non `inv(A) @ v`, perché è più preciso
e più veloce. [Calcolare l'inversa esplicita è quasi sempre uno
spreco]{.pt-matita}, e la
{doc}`sezione sui sistemi lineari </Matematica/sistemi-lineari>` spiega quanto
costa.

Array, broadcasting, vettorizzazione e algebra lineare sono il vocabolario con
cui si esprimono in poche righe i calcoli che un modello esegue al suo interno
milioni di volte.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- In un `ndarray` i valori sono tutti dello stesso tipo e stanno uno accanto
  all'altro, e per questo il calcolo si può scrivere sull'intero blocco in una
  volta. Il guadagno, però, viene dal `for` che sparisce e non dal contenitore:
  un `for` scritto a mano su un `ndarray` è più lento dello stesso `for` su una
  lista.
- Le funzioni `array`, `zeros`, `ones`, `arange`, `linspace` e `default_rng`
  creano array; le parentesi quadre ne selezionano una parte, e una condizione
  fra le quadre (`x[x > 25]`) fa da filtro, tenendo solo gli elementi che la
  soddisfano.
- Una fetta di un array non crea niente di nuovo: è una finestra sugli stessi
  numeri, e scriverci dentro cambia l'originale (con una lista succede il
  contrario). Il filtro con una condizione, invece, produce una copia, e la
  copia di una fetta si chiede con `.copy()`.
- Il broadcasting permette di sommare array di forme diverse: dove una delle due
  forme vale 1 e l'altra vale *n*, quel lato viene steso fino a *n*, senza
  copiare niente.
- Vettorizzare vuol dire sostituire un `for` con un'operazione su tutto l'array:
  il codice diventa più corto e, poiché il ciclo sparisce, da cento a mille
  volte più veloce.
- L'operatore `@` esegue i prodotti fra vettori e matrici, e `np.linalg`
  raccoglie il resto dell'algebra lineare. Per ora basta sapere che esistono e
  che ciascuno di quei calcoli si scrive in una riga; il loro significato lo
  spiega la {doc}`sezione di algebra lineare </Matematica/algebra-lineare>`.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L’`ndarray` è una vista tipizzata su un blocco di memoria, contigua quando gli
  stride sono quelli che si ricavano dalla forma. Ne segue che una fetta resta
  una vista e che il ciclo si può spostare nel codice compilato, da cui nasce
  il guadagno.
- Le funzioni `array`, `zeros`, `ones`, `arange`, `linspace` e `default_rng`
  creano array; slicing e indicizzazione booleana ne selezionano gli elementi
  senza cicli (lo slicing restituisce una vista, la maschera booleana una
  copia).
- Il broadcasting allinea le forme da destra ed estende gli assi di lunghezza
  $1$, e così somma array di forme diverse senza copiare dati.
- Vettorizzare, cioè sostituire un `for` con un'operazione sull'array, rende il
  codice più corto e da cento a mille volte più veloce (due o tre ordini di
  grandezza). Il guadagno viene dal ciclo che sparisce e non dal contenitore: un
  `for` su un `ndarray` è più lento dello stesso `for` su una lista.
- I prodotti e le altre operazioni di algebra lineare si scrivono con `@` e con
  `np.linalg`; per i sistemi lineari si usa `solve`, non l'inversa.
```

`````

Un array, però, è soltanto una griglia di numeri. Non sa che la terza colonna
contiene l'età e la quinta la spesa, non sa che a una riga manca un dato (per i
decimali esiste `NaN`, per gli interi niente) e ha un solo `dtype` per tutti i
valori. Per questo, se nella stessa tabella si mettono testo e numeri, tutti i
valori diventano stringhe: `np.array([["Ada", 34]])` contiene la stringa `"34"`
al posto del numero. I dati reali arrivano con nomi, valori mancanti e tipi
misti, e per lavorarci serve una struttura che poggi sull'array e gli aggiunga
le etichette.
