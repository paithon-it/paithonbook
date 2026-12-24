---
titolo_ricerca: "Algebra lineare per il machine learning: vettori e matrici"
descrizione: "La matematica che tiene insieme il machine learning: vettori,
  prodotto scalare, matrici, autovalori e norme, con gli esempi in NumPy."
---
# Algebra lineare: vettori, matrici, prodotti

Prima che un modello lo possa usare, un dato diventa una sequenza ordinata di
numeri. Un cliente, ad esempio, diventa l'elenco dei suoi attributi numerici
(età, acquisti, anni di iscrizione). Una foto è una griglia di intensità dei
pixel, e leggendola riga dopo riga se ne ottiene un'unica sequenza. Un'email,
una volta contate le parole che contiene, diventa un elenco di conteggi. Una
sequenza di questo tipo si chiama **vettore**, e più vettori impilati uno
sotto l'altro formano una **matrice**. L'algebra lineare studia i vettori e le
trasformazioni lineari, che mandano vettori in altri vettori, e le matrici
sono il modo in cui queste trasformazioni si scrivono.

## Vettori: dati e direzioni

```{figure} ../figures/vettori-e-matrici.svg
:name: fig-somma-vettori
:alt: "Piano cartesiano con due vettori disegnati come frecce che partono dall'origine. La loro somma è una terza freccia, e un parallelogramma tratteggiato costruito sui primi due mostra che il vertice opposto all'origine è proprio l'estremo della somma."
:width: 80%

Un vettore si può leggere in due modi, e la figura li mostra insieme: come una
coppia di numeri e come una freccia. Sommare voce per voce due liste di numeri
($[3,2]$ più $[1,3]$ fa $[4,5]$) equivale a compiere prima uno spostamento e
poi l'altro, perché nei due casi si arriva nello stesso punto.
```

La doppia lettura di {numref}`fig-somma-vettori` è il primo motivo per cui
l'algebra lineare serve al machine learning. I dati, infatti, arrivano come
liste di numeri, e [appena li si guarda come frecce acquistano senso parole
che per una lista di numeri non ne avevano: direzione, distanza,
angolo]{.pt-matita}.

`````{tab} Elementare

Un vettore è una lista ordinata di numeri. Se descrivi un appartamento con tre
numeri (metri quadri, numero di stanze, piano), hai già un vettore:

$$
\mathbf{x} = (75,\ 3,\ 2)
$$

L'ordine conta: il primo posto è sempre "metri quadri", il secondo "stanze", e
così via. Un vettore di due o tre numeri si può anche disegnare come una
freccia che parte dall'origine e arriva nel punto che ha quei numeri come
coordinate: la freccia indica una *direzione* e ha una *lunghezza*.

Sui vettori si fanno tre operazioni, e ciascuna è un calcolo che sapresti fare
a mente.

*Sommarli*: si sommano i numeri che occupano lo stesso posto. Se
$\mathbf{x} = (75, 3, 2)$ e $\mathbf{y} = (10, 1, 0)$, allora
$\mathbf{x} + \mathbf{y} = (85, 4, 2)$. Con le frecce, sommare vuol dire
compiere prima uno spostamento e poi l'altro.

*Sottrarli*: si sottraggono i numeri voce per voce, e
$\mathbf{y} - \mathbf{x} = (-65, -2, -2)$. La sottrazione serve a misurare uno
scarto, e in particolare un errore, cioè la differenza fra la previsione del
modello e ciò che è accaduto.

*Moltiplicarli per un numero*: si moltiplica ogni voce per quel numero, e
$2\mathbf{x} = (150, 6, 4)$. La freccia resta sulla stessa retta e cambia
soltanto lunghezza, ma se il numero è negativo si gira dalla parte opposta.

Il numero di voci della lista si chiama **dimensione** del vettore, e
l'appartamento dell'esempio è quindi un vettore di dimensione tre. Qui la
parola indica soltanto quante voci ha la lista, e non ha niente a che vedere
con le dimensioni di un mobile.

Con più di tre numeri la freccia non si disegna più, ma le tre operazioni
restano identiche, perché si calcolano sulle liste e non sul disegno: due
liste di mille numeri si sommano esattamente come due liste di tre.

Prendi, ad esempio, una fotografia in bianco e nero di ventotto pixel per
ventotto. Per il computer ogni pixel è un numero, che dice quanto quel punto è
chiaro o scuro. Mettendo in fila le righe della foto, una dopo l'altra, si
ottiene una lista di $28 \times 28 = 784$ numeri. In uno spazio a 784
dimensioni la parola «direzione» non evoca più un'immagine; le operazioni però
sono le stesse, e «vicino», «lontano», «dalla stessa parte» conservano un
senso, perché si possono calcolare.

`````

`````{tab} Superiore

Un vettore è un elemento di uno spazio vettoriale, di solito $\mathbb{R}^n$, e
lo scriviamo come una colonna di $n$ componenti reali:

$$
\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix}
\in \mathbb{R}^n .
$$

Le due operazioni fondamentali sono la somma, componente per componente, e la
moltiplicazione per uno scalare $\alpha \in \mathbb{R}$:

$$
(\mathbf{x}+\mathbf{y})_i = x_i + y_i,
\qquad
(\alpha\,\mathbf{x})_i = \alpha\,x_i .
$$

Nel machine learning $\mathbf{x}$ è di solito il vettore delle
**caratteristiche** (*feature*) di un singolo esempio, e $n$ è la dimensione
dello spazio delle feature. Un'immagine $28\times 28$ in scala di grigi, con
le righe disposte una dopo l'altra, è un vettore di $\mathbb{R}^{784}$.

`````

## Il prodotto scalare: quanto due vettori "vanno d'accordo"

[Il prodotto scalare è l'operazione che ricorre più spesso nel machine
learning]{.pt-matita}. Un neurone artificiale, l'unità elementare di cui è
fatta una rete, calcola infatti il prodotto scalare fra i propri pesi e i
numeri che riceve. Al prodotto aggiunge un termine costante, e al risultato
applica una funzione non lineare, come spiega la
{doc}`sezione sul percettrone </RetiNeurali/percettrone>`.

Il calcolo in sé è breve: entrano due vettori ed esce un numero, e sulla carta
occupa mezza riga. Un modello linguistico, però, lo ripete un numero enorme di
volte. Per produrre un solo token (un pezzo di testo, di solito una parola o
una sua parte), ad esempio, un modello da sette miliardi di parametri esegue
circa sette miliardi di moltiplicazioni, ciascuna seguita da un'addizione.
Queste operazioni formano oltre un milione di prodotti scalari fra vettori di
migliaia di componenti.

```{figure} ../figures/prodotto-scalare.svg
:name: fig-prodotto-scalare
:alt: "Proiezione geometrica: il vettore a proiettato sul vettore b, con l'angolo theta e la perpendicolare tratteggiata; la lunghezza della proiezione evidenziata in terracotta"
:width: 85%

La proiezione di $\mathbf{a}$ su $\mathbf{b}$ è l’«ombra» che $\mathbf{a}$ getta
sulla direzione di $\mathbf{b}$. Il prodotto scalare è la lunghezza di
quest'ombra moltiplicata per la lunghezza di $\mathbf{b}$. L'angolo fra le due
frecce (nel disegno la lettera greca $\theta$, che si legge «theta») determina
se il risultato è grande, nullo o negativo. Nella formula del disegno le doppie
barre verticali di $\lVert\mathbf{a}\rVert$ significano «lunghezza di
$\mathbf{a}$» (la norma). Il *coseno* dell'angolo, $\cos\theta$, è un numero
compreso fra $-1$ e $1$ che misura l'accordo fra le due direzioni: vale $1$ se
puntano dalla stessa parte, $0$ se sono perpendicolari, $-1$ se sono opposte.
```

`````{tab} Elementare

Alla cassa del supermercato servono due liste, quella delle quantità e quella
dei prezzi. Nel carrello ci sono 4 chili di patate e 2 vaschette di fragole;
le patate costano 1 euro al chilo e le fragole 3 euro a vaschetta. La cassa
moltiplica ogni quantità per il suo prezzo e somma i risultati:
$4\cdot 1 + 2\cdot 3 = 4 + 6 = 10$ euro. Quel conto è il **prodotto scalare**
delle due liste $\mathbf{a}=(4,2)$ e $\mathbf{b}=(1,3)$, e in generale si
scrive

$$
\mathbf{a} \cdot \mathbf{b} = a_1 b_1 + a_2 b_2 + \dots + a_n b_n .
$$

I numeri piccoli scritti in basso indicano il posto nella lista: $a_1$ è la
prima voce dello scontrino, $a_2$ la seconda, e $n$ è il numero delle voci.
Letta ad alta voce, la formula dice *il primo per il primo, più il secondo per
il secondo, e così via fino all'ultimo*.

Con mille voci nel carrello le moltiplicazioni da sommare diventano mille. In
generale, ogni volta che hai sommato dei numeri dopo averli moltiplicati
ciascuno per il suo peso, hai calcolato un prodotto di questo tipo. Entrano
mille quantità e mille prezzi, ma ne esce un numero solo, che in matematica si
chiama *scalare* e dà il nome all'operazione. È l'intera spesa riassunta in una
cifra, che si può confrontare con quella di domenica scorsa.

Disegnate come frecce, le stesse due liste rispondono a un'altra domanda:
puntano dalla stessa parte? La strada dritta davanti a te è $\mathbf{b}$, il
bastone piantato obliquo all'inizio della strada è $\mathbf{a}$, e il sole è
a picco ({numref}`fig-prodotto-scalare`). L'ombra sull'asfalto è la parte del
bastone che va nella direzione della strada, e il prodotto scalare è la
lunghezza dell'ombra moltiplicata per quella della strada. Se il bastone pende
anche di lato, l'ombra cade di sbieco, e nel prodotto conta soltanto di quanto
l'ombra avanza nella direzione della strada.

Il numero che si ottiene così è lo stesso dello scontrino. Con il bastone
$(4,2)$ e la strada $(1,3)$, infatti, l'ombra è lunga circa $3{,}16$, la
strada ha la stessa lunghezza, e $3{,}16\cdot3{,}16$ fa di nuovo $10$.

Se il bastone è quasi disteso lungo la strada, l'ombra è lunga e il numero è
grande e positivo. Se il bastone è verticale, l'ombra si riduce a un punto e
il numero vale zero. Se è inclinato all'indietro, l'ombra cade dall'altra
parte e la sua lunghezza si conta con il segno meno: il segno dice da quale
lato l'ombra è caduta.

Allunga la strada di un chilometro: il totale cresce, anche se il bastone non
si è mosso nemmeno di un grado, perché quel numero mescola le due lunghezze
con l'accordo fra le direzioni. Il segno invece non cambia, comunque si
allunghino la strada e il bastone.

Per confrontare soltanto le direzioni si divide il prodotto scalare per il
prodotto delle due lunghezze, cioè per il suo valore massimo, che si
raggiunge quando il bastone è disteso lungo la strada. La lunghezza di una
freccia si calcola con il teorema di Pitagora, e le nostre due frecce misurano
$\sqrt{4^2+2^2}=\sqrt{20}\approx 4{,}47$ e
$\sqrt{1^2+3^2}=\sqrt{10}\approx 3{,}16$. Il prodotto scalare valeva $10$, e
quindi il rapporto è $10 / (4{,}47 \cdot 3{,}16) \approx 0{,}71$.

Questo numero è compreso fra $-1$ e $1$, e non cambia se allunghi il bastone
e la strada. È il coseno dell'angolo fra le due frecce, cioè l'accordo fra le
sole direzioni, e prende il nome di **similarità del coseno**.

`````

`````{tab} Superiore

Per $\mathbf{a},\mathbf{b}\in\mathbb{R}^n$ il prodotto scalare (o *interno*) è

$$
\mathbf{a}^\top \mathbf{b} = \sum_{i=1}^{n} a_i b_i
= \lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert\cos\theta,
$$

dove $\theta$ è l'angolo fra i due vettori e l'apice $\top$ si legge
«trasposto»: $\mathbf{a}^\top$ è la colonna $\mathbf{a}$ scritta come riga, e
il prodotto di una riga per una colonna è la somma dei prodotti delle
componenti corrispondenti. L'uguaglianza essenziale è la seconda, perché
mostra che il prodotto scalare misura l'allineamento fra i due vettori. Ne
discende la **similarità del coseno**, onnipresente nell'NLP per confrontare
*embedding*:

$$
\cos\theta = \frac{\mathbf{a}^\top \mathbf{b}}
{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}\in[-1,1].
$$

La formula vale per $\mathbf{a},\mathbf{b}\neq\mathbf{0}$. In $\mathbb{R}^2$ e
$\mathbb{R}^3$ la seconda uguaglianza è un teorema; per $n>3$ è la definizione
di $\theta$, ed è lecita perché la disuguaglianza di Cauchy-Schwarz garantisce
$|\mathbf{a}^\top\mathbf{b}|\le\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$,
cioè $\cos\theta\in[-1,1]$. In particolare, due vettori sono ortogonali quando
$\mathbf{a}^\top\mathbf{b}=0$.

Un singolo neurone artificiale calcola $g(\mathbf{w}^\top\mathbf{x}+b)$: il
prodotto scalare fra i pesi $\mathbf{w}$ e l'ingresso $\mathbf{x}$, più un
termine di bias $b$, a cui si applica una funzione non lineare $g$, detta
funzione di attivazione.

`````

## Matrici: trasformazioni di interi insiemi di dati

Un vettore descrive un esempio, ma gli esempi sono molti: cento, o un milione.
Impilati uno sotto l'altro, formano la **matrice dei dati** $\mathbf{X}$, che
ha una riga per ogni esempio e una colonna per ogni caratteristica; in
generale, $m$ esempi descritti da $d$ numeri ciascuno danno una matrice
$m \times d$. Con una matrice si fa anche una seconda cosa, meno ovvia della
prima e molto più importante: [oltre a raccogliere i dati, la matrice li può
trasformare]{.pt-matita}.

`````{tab} Elementare

Una matrice è una tabella di numeri, disposti in righe e colonne, e serve a
due cose. La prima è raccogliere tanti esempi, uno per riga: se hai 100
appartamenti descritti da 3 numeri ciascuno, ottieni una tabella
$100\times 3$. La seconda è trasformare i dati. Moltiplicare una lista di
numeri per una tabella di numeri sembra un'operazione misteriosa, ma è soltanto
il prodotto scalare dello scontrino, ripetuto una volta per ogni riga della
tabella.

Torniamo all'appartamento $\mathbf{x} = (75,\ 3,\ 2)$, cioè metri quadri,
stanze e piano. Vuoi ricavarne due numeri nuovi, un punteggio di «ampiezza» e
uno di «comodità». Scrivi allora due liste di pesi, una per ciascun punteggio,
e le metti una sotto l'altra:

$$
\begin{array}{lccc}
 & \text{mq} & \text{stanze} & \text{piano}\\
\text{ampiezza} & 2 & 10 & 0\\
\text{comodità} & 0 & 1 & 5
\end{array}
$$

Ogni riga si combina con l'appartamento come i prezzi con le quantità nello
scontrino: si moltiplicano le voci corrispondenti e si sommano i risultati.

- ampiezza: $2\cdot 75 + 10\cdot 3 + 0\cdot 2 = 150 + 30 + 0 = 180$;
- comodità: $0\cdot 75 + 1\cdot 3 + 5\cdot 2 = 0 + 3 + 10 = 13$.

Il risultato è la lista $(180,\ 13)$: sono entrati tre numeri e ne sono
usciti due, e ciascuno dei due è una combinazione nuova dei tre, con i pesi
stabiliti da una riga della tabella. Moltiplicare i dati per una matrice vuol
dire proprio questo.

L'operazione si può ripetere, perché la lista che esce può entrare a sua volta
in un'altra tabella. È così che ogni strato di una rete neurale trasforma
l'ingresso prima di passarlo allo strato successivo, e l'addestramento regola
i pesi delle righe.

Ogni riga di pesi deve avere esattamente un numero per ciascuna voce
dell'appartamento. Una riga scritta per quattro voci non si combina con una
lista di tre, così come una spina a tre poli non entra in una presa da due: il
polo in più non ha dove inserirsi.

Quando le tabelle si mettono in fila, conta anche l'ordine. Far passare i dati
prima per una tabella e poi per l'altra, oppure nell'ordine inverso, dà quasi
sempre risultati diversi; spesso, anzi, nell'ordine inverso il calcolo non si
può nemmeno fare, perché le misure non combaciano. È come vestirsi: le calze
vanno messe prima delle scarpe, e nell'ordine inverso non si riesce.

Una tabella, poi, non ha un verso di lettura obbligato, e si può leggere anche
per colonne: la colonna «mq» dice quanto pesano i metri quadri in ciascuno dei
due punteggi, 2 nell'ampiezza e 0 nella comodità. Riscrivere la tabella
scambiando le righe con le colonne si chiama **trasporre**: la tabella di due
righe e tre colonne diventa una tabella di tre righe e due colonne, e la riga
«ampiezza», $(2,\ 10,\ 0)$, ne diventa la prima colonna:

$$
\begin{array}{lcc}
 & \text{ampiezza} & \text{comodità}\\
\text{mq} & 2 & 0\\
\text{stanze} & 10 & 1\\
\text{piano} & 0 & 5
\end{array}
$$

I numeri restano gli stessi; cambia soltanto il verso in cui si leggono.

A che cosa serve trasporla? I programmi tengono gli esempi uno per riga, come
nella tabella dei 100 appartamenti, e quindi nella moltiplicazione la riga dei
dati viene per prima. Finora la tabella stava davanti, e ciascuna delle sue
righe si combinava con l'appartamento. Adesso davanti c'è l'appartamento,
$(75,\ 3,\ 2)$, che si combina con le liste di pesi disposte in colonna, cioè
con le colonne della tabella trasposta, una dopo l'altra.

La prima colonna è $(2,\ 10,\ 0)$, e $2\cdot 75 + 10\cdot 3 + 0\cdot 2$ fa di
nuovo $180$; la seconda, $(0,\ 1,\ 5)$, dà di nuovo $13$. Senza trasporre la
tabella il calcolo non si potrebbe fare, perché le sue colonne hanno due
numeri e l'appartamento ne ha tre: è la spina che non entra nella presa. Con
cento appartamenti lo stesso calcolo si ripete per ogni riga dei dati, e ne
esce una tabella di cento righe e due colonne, con i due punteggi di ciascun
appartamento.

Lo scontrino era già questo calcolo in piccolo: una sola riga di quantità,
$(4,\ 2)$, per una sola colonna di prezzi, $(1,\ 3)$, da cui esce un numero
solo, i 10 euro del totale.

`````

`````{tab} Superiore

Una matrice $\mathbf{A}\in\mathbb{R}^{m\times n}$ ha $m$ righe e $n$ colonne.
Il prodotto matrice-vettore $\mathbf{A}\mathbf{x}$ è il vettore di
$\mathbb{R}^m$ le cui componenti sono i prodotti scalari fra le righe di
$\mathbf{A}$ e $\mathbf{x}$:

$$
(\mathbf{A}\mathbf{x})_i = \sum_{j=1}^{n} A_{ij}\,x_j .
$$

Il grassetto distingue l'oggetto intero dai suoi elementi: $\mathbf{A}$ è la
matrice, $A_{ij}$ il numero che sta all'incrocio fra la riga $i$ e la colonna
$j$. La convenzione è il maiuscolo grassetto per le matrici, il minuscolo
grassetto per i vettori e il tondo per i singoli numeri.

Il prodotto fra matrici $\mathbf{C} = \mathbf{A}\mathbf{B}$, con
$\mathbf{A}\in\mathbb{R}^{m\times k}$ e $\mathbf{B}\in\mathbb{R}^{k\times n}$,
è la matrice $\mathbf{C}\in\mathbb{R}^{m\times n}$ con

$$
C_{ij} = \sum_{r=1}^{k} A_{ir} B_{rj} .
$$

Il prodotto rappresenta la composizione delle trasformazioni,
$(\mathbf{A}\mathbf{B})\mathbf{x}=\mathbf{A}(\mathbf{B}\mathbf{x})$, e da
questa discende l'associatività. È inoltre distributivo rispetto alla somma,
ma non è commutativo ($\mathbf{A}\mathbf{B}\neq\mathbf{B}\mathbf{A}$ in
generale), e le dimensioni «interne» dei due fattori devono coincidere.

Per $\mathbf{A}\in\mathbb{R}^{m\times k}$ e $\mathbf{B}\in\mathbb{R}^{k\times n}$
il prodotto richiede $mkn$ moltiplicazioni. L'associatività non cambia il
risultato, ma cambia il costo: quando l'ultimo fattore è un vettore conviene
calcolare $\mathbf{A}(\mathbf{B}\mathbf{x})$, che richiede $kn+mk$
moltiplicazioni, invece di $(\mathbf{A}\mathbf{B})\mathbf{x}$, che ne richiede
$mkn+mn$.

Uno strato *fully-connected* di una rete non è altro che $\mathbf{h} =
g(\mathbf{W}\mathbf{x}+\mathbf{b})$, cioè una moltiplicazione per la matrice
dei pesi $\mathbf{W}$, più un vettore di bias, seguita da una non linearità
$g$. Gran parte del calcolo di una rete si riduce dunque a prodotti fra
matrici, ed è per questo che le GPU, nate per eseguire in parallelo lo stesso
calcolo su milioni di pixel, sono così efficaci nel deep learning.

La **trasposta** di $\mathbf{A}\in\mathbb{R}^{m\times n}$ è la matrice
$\mathbf{A}^\top\in\mathbb{R}^{n\times m}$ che si ottiene scambiando righe e
colonne: $(\mathbf{A}^\top)_{ij}=A_{ji}$. Un vettore di $\mathbb{R}^n$ è una
matrice $n\times 1$, e la sua trasposta è una riga $1\times n$; il prodotto
scalare $\mathbf{a}^\top\mathbf{b}$ è quindi il prodotto di una matrice
$1\times n$ per una matrice $n\times 1$, che dà una matrice $1\times 1$, cioè
un numero.

Nell'ordine opposto, $\mathbf{a}\mathbf{b}^\top$ è una matrice $n\times n$
con elementi $a_i b_j$, detta **prodotto esterno**. Il prodotto esterno si
definisce allo stesso modo anche fra vettori di lunghezze diverse: in tal caso
$\mathbf{u}\in\mathbb{R}^m$ e $\mathbf{v}\in\mathbb{R}^n$ danno una matrice
$m\times n$.

La trasposta di un prodotto inverte l'ordine dei fattori: con
$\mathbf{A}\in\mathbb{R}^{m\times k}$ e $\mathbf{B}\in\mathbb{R}^{k\times n}$,
come nel prodotto fra matrici, si ha

$$
(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top ,
$$

perché l'elemento $(i,j)$ di entrambi i membri vale $\sum_{r=1}^{k}
A_{jr}B_{ri}$. Le dimensioni lo confermano: $\mathbf{B}^\top$ è $n\times k$ e
$\mathbf{A}^\top$ è $k\times m$, mentre nell'ordine
$\mathbf{A}^\top\mathbf{B}^\top$ le dimensioni combaciano solo se $m = n$, e
anche in quel caso il prodotto è, in generale, un'altra matrice. Poiché un
numero coincide con il proprio trasposto, si ha anche
$\mathbf{a}^\top\mathbf{b} = \mathbf{b}^\top\mathbf{a}$.

Il caso più frequente è $(\mathbf{W}\mathbf{x})^\top =
\mathbf{x}^\top\mathbf{W}^\top$. Le librerie, infatti, dispongono gli esempi
uno per riga in una matrice $\mathbf{X}$, e lo strato $\mathbf{W}\mathbf{x}$
applicato a tutti gli esempi insieme si scrive allora
$\mathbf{X}\mathbf{W}^\top$. La trasposta $\mathbf{W}^\top$ compare anche nel
passo all'indietro: se $\boldsymbol{\delta}$ è il gradiente della loss
rispetto all'uscita $\mathbf{W}\mathbf{x}+\mathbf{b}$, il gradiente rispetto
all'ingresso è $\mathbf{W}^\top\boldsymbol{\delta}$. Quello rispetto ai pesi
è il prodotto esterno $\boldsymbol{\delta}\mathbf{x}^\top$, come ricava la
{doc}`sezione sulla backpropagation </RetiNeurali/backpropagation>`.

`````

L'effetto di una matrice si vede meglio nel caso più semplice da disegnare,
quello di una matrice quadrata $2\times 2$, che manda ogni freccia del piano in
un'altra freccia dello stesso piano, $\mathbf{x}\mapsto\mathbf{A}\mathbf{x}$.
Applicata a molte frecce insieme, di solito le ruota e ne cambia la lunghezza,
allungandone alcune e accorciandone altre. Alcune direzioni, però, resistono:
le frecce che puntano lungo di esse restano sulla propria retta.

```{figure} ../figures/autovettori.svg
:name: fig-autovettori
:alt: "Animazione: sedici frecce tutte lunghe uno, che partono dall'origine in sedici direzioni diverse, vengono trasformate da una matrice; quasi tutte cambiano direzione, mentre le quattro sulle due diagonali restano sulla propria retta: quelle su una diagonale si allungano di tre volte, quelle sull'altra non si muovono."
:width: 85%

La matrice $\mathbf{A}=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ è applicata a
sedici frecce di lunghezza uno (i *vettori unitari*). Quasi tutte ruotano,
mentre le quattro sulle due diagonali (in terracotta) restano sulla propria
retta: quelle lungo $(1,1)$ diventano $3$ volte più lunghe, quelle lungo
$(1,-1)$ non si muovono affatto. La formula scritta nel disegno,
$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, si legge così: «applicare la
matrice a quella freccia dà la stessa freccia moltiplicata per un numero», e
quel numero è il $3$ o l’$1$.
```

I valori della figura si verificano con due prodotti scalari, uno per ciascuna
riga di $\mathbf{A}$. Per la diagonale che sale, $\mathbf{v}=(1,1)$, si ha
$\mathbf{A}\mathbf{v}=(2\cdot1+1\cdot1,\ 1\cdot1+2\cdot1)=(3,3)=3\mathbf{v}$;
per quella che scende, $\mathbf{w}=(1,-1)$, si ha
$\mathbf{A}\mathbf{w}=(2-1,\ 1-2)=(1,-1)=\mathbf{w}$. Una freccia qualsiasi
cambia direzione: $(1,0)$, ad esempio, va in $(2,1)$.

## Autovalori e autovettori: le direzioni che resistono

Le due direzioni che resistono sono gli **autovettori** di $\mathbf{A}$, e i
fattori $3$ e $1$ sono i suoi **autovalori**.

`````{tab} Elementare

Una tavola di legno si spacca facilmente lungo la venatura e resiste ai colpi
dati di traverso. Le venature stanno nella tavola, decise dall'albero molto
prima che qualcuno la segasse, e non si spostano a seconda di dove batti: da
un colpo all'altro cambia soltanto *come* la tavola risponde.

In questa immagine la matrice è la tavola, e la freccia a cui la si applica è
la direzione del colpo. Le venature di una matrice si chiamano autovettori, e
sono fissate nella tabella di numeri una volta per tutte. Lungo una venatura
la trasformazione si riduce a moltiplicare la freccia per un numero: la
freccia può allungarsi, accorciarsi, perfino ribaltarsi, ma non esce dalla sua
retta.

Quel fattore di allungamento si chiama autovalore e si scrive con la lettera
greca $\lambda$ (che si legge «lambda»). Un $\lambda$ maggiore di $1$ allunga
tutte le frecce che puntano lungo quella venatura: in
{numref}`fig-autovettori`, ad esempio, una venatura ha $\lambda = 3$ e
triplica le frecce, mentre l'altra ha $\lambda = 1$ e le lascia come sono. Un
fattore compreso fra $0$ e $1$ le accorcia. Un fattore minore di zero le
ribalta dall'altra parte, e le rende tanto più lunghe quanto più grande è quel
numero preso senza il segno.

Non tutte le tavole hanno venature. Una tabella può far girare tutte le
frecce dello stesso angolo, come le lancette di un orologio: allora nessuna
freccia resta sulla propria retta, e sul foglio non c'è nessuna venatura da
indicare. I calcoli danno lo stesso una risposta, ma con numeri di un altro
tipo, i numeri complessi, che qui non servono. Le tabelle che il machine
learning incontra più spesso, però, hanno le venature, e le hanno
perpendicolari fra loro.

Per chi addestra reti neurali il problema nasce quando le tavole sono cento,
tagliate dallo stesso tronco e con venature tutte uguali. Il colpo le
attraversa una dopo l'altra, come un segnale che ripassa cento volte per lo
stesso strato. A ogni tavola il colpo si allunga o si accorcia, e gli
allungamenti si moltiplicano fra loro. Un $1{,}1$ moltiplicato per sé stesso
cento volte fa $13\,781$, e uno $0{,}9$ fa $0{,}000027$: da un lato un numero
enorme, dall'altro un numero indistinguibile da zero.

Una rete profonda è una pila di cento tavole sovrapposte. All'andata il colpo
entra dalla prima tavola e attraversa tutta la pila. In fondo si confronta ciò
che ne esce con ciò che si voleva ottenere, e la correzione di questo scarto
risale la pila tavola per tavola, dicendo a ciascuna come dovrà essere fatta
la volta successiva. Quel messaggio di ritorno si chiama *gradiente*, e lo
tratta la {doc}`sezione su analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>`.

Se a ogni tavola il messaggio si moltiplica per poco più di uno, alla prima
arriva ingigantito; se si moltiplica per poco meno di uno, alla prima non
arriva affatto. In gergo si dice che i gradienti esplodono o svaniscono, ed è
uno dei primi problemi da controllare quando un addestramento smette di
migliorare.

In una rete vera, però, le cento tavole non hanno la stessa venatura, ed è
proprio qui che l'immagine si usa più spesso a sproposito. Come nel
compensato, dove la venatura di ogni strato è girata rispetto a quella dello
strato successivo, in una rete ogni strato ha la sua matrice. L'effetto
accumulato, quindi, non è un solo $\lambda$ elevato a cento, ma il prodotto di
cento allungamenti diversi.

Resta vera l'idea generale: in una catena lunga basta poco perché cento
moltiplicazioni portino lontanissimo. [Il numero da guardare è di quanto il
prodotto delle cento matrici allunga le frecce, e non l'autovalore di una
matrice sola]{.pt-matita}. La {doc}`sezione sulla backpropagation
</RetiNeurali/backpropagation>` rifà questo calcolo per esteso.

`````

`````{tab} Superiore

Data una matrice $\mathbf{A}\in\mathbb{R}^{n\times n}$, un vettore non nullo
$\mathbf{v}$ è un autovettore con autovalore $\lambda$ se

$$
\mathbf{A}\mathbf{v} = \lambda\mathbf{v}.
$$

L'equazione si può riscrivere come
$(\mathbf{A}-\lambda \mathbf{I})\mathbf{v}=\mathbf{0}$, dove $\mathbf{I}$ è la
matrice identità (con uno sulla diagonale e zero altrove). Una soluzione non
banale esiste solo se $\mathbf{A}-\lambda \mathbf{I}$ è singolare (non
invertibile), cioè se il suo determinante, definito nella
{doc}`sezione sul determinante </Matematica/determinante-e-volume>`, si annulla:

$$
\det(\mathbf{A} - \lambda \mathbf{I}) = 0 .
$$

È l’**equazione caratteristica**, il cui primo membro è un polinomio di grado
$n$ in $\lambda$; una matrice $n\times n$ ha quindi $n$ autovalori nel campo
complesso, contati con la loro molteplicità. Per la matrice della figura,
$\det\!\begin{pmatrix}2-\lambda&1\\1&2-\lambda\end{pmatrix} =(2-\lambda)^2-1=0$
dà $\lambda_1=3$ e $\lambda_2=1$.

Il caso più frequente nel machine learning è quello delle matrici
**simmetriche** ($\mathbf{A}=\mathbf{A}^\top$), per le quali il *teorema
spettrale* garantisce che gli autovalori siano reali e che esista una base
ortonormale di autovettori, cioè che
$\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ con $\mathbf{Q}$
ortogonale e $\boldsymbol{\Lambda}$ diagonale. Le matrici di covarianza, in
particolare, sono simmetriche, e l’**analisi delle componenti principali**
(*Principal Component Analysis*, PCA) calcola proprio questa decomposizione.
Gli autovettori danno le direzioni di massima varianza, e gli autovalori
dicono quanta varianza c'è lungo ciascuna di esse.

```{figure} ../figures/pca-in-pratica.svg
:name: fig-pca-assi-principali
:alt: "Una nube di punti allungata in diagonale, con sovrapposti i due assi principali: il primo orientato lungo la direzione in cui i punti si sparpagliano di più, il secondo perpendicolare a esso e molto più corto, lungo la direzione di varianza minima."
:width: 82%

Gli autovettori della matrice di covarianza sono disegnati sulla nube dei
dati: il primo asse segue la direzione indicata dai dati stessi, che non è né
l'orizzontale né la verticale.
```

La {numref}`fig-pca-assi-principali` mostra perché la PCA abbia bisogno degli
autovettori e non possa limitarsi a scegliere fra le colonne originali. Le
direzioni principali, infatti, quasi mai coincidono con gli assi in cui i dati
sono stati registrati, e il teorema spettrale garantisce che esistano, che
siano ortogonali fra loro e che si possano ordinare secondo la varianza che
catturano.

Il teorema spettrale richiede una matrice simmetrica, e quindi quadrata.
Esiste però una decomposizione valida per qualunque matrice, che servirà più
spesso: ogni $\mathbf{A}\in\mathbb{R}^{m\times n}$, rettangolare o quadrata,
singolare o no, si può scrivere come

$$
\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top ,
$$

con $\mathbf{U}\in\mathbb{R}^{m\times m}$ e $\mathbf{V}\in\mathbb{R}^{n\times
n}$ ortogonali e $\boldsymbol{\Sigma}$ «diagonale», con elementi
$\sigma_1\ge\sigma_2\ge\dots\ge 0$ detti **valori singolari**. È la
**decomposizione ai valori singolari** (*singular value decomposition*, SVD).
Letta da destra a sinistra, dice che ogni trasformazione lineare agisce in tre
tempi: una trasformazione ortogonale (una rotazione, eventualmente con una
riflessione), una dilatazione lungo gli assi coordinati (che cambia anche la
dimensione se $m\neq n$) e un'altra trasformazione ortogonale.

I valori singolari estremi hanno un significato immediato. Il più grande,
$\sigma_1 = \max_{\lVert\mathbf{x}\rVert=1}\lVert\mathbf{A}\mathbf{x}\rVert$,
dice di quanto la matrice può allungare al massimo un vettore. Il più piccolo,
$\sigma_{\min}=\sigma_n=
\min_{\lVert\mathbf{x}\rVert=1}\lVert\mathbf{A}\mathbf{x}\rVert$, dice di
quanto lo allunga al minimo, se la matrice ha almeno tante righe quante colonne
($m\ge n$); altrimenti c'è sempre una direzione che la matrice annulla. Il
rango è il numero dei $\sigma_i$ non nulli: la {doc}`sezione sui sistemi
lineari </Matematica/sistemi-lineari>` lo definisce da capo, e mostra le altre
tre caratterizzazioni equivalenti dello stesso conteggio.

Per una matrice simmetrica i valori singolari sono i moduli degli autovalori.
Per una matrice quadrata qualsiasi, invece, le due famiglie non coincidono, ma
restano legate. Il prodotto dei moduli è lo stesso (entrambe le famiglie danno
$|\det\mathbf{A}|$) e, soprattutto, $\sigma_{\max}\ge|\lambda|_{\max}$, cioè
l'allungamento massimo non è mai inferiore al modulo dell'autovalore più
grande. Il divario fra i due può essere molto ampio: la matrice con cui si
mostrerà il transitorio delle matrici non normali ha $\sigma_{\max}\approx100$
e $|\lambda|_{\max}=0{,}9$.

Il rapporto $\sigma_{\max}/\sigma_{\min}$ è il numero di condizionamento, di
cui si occupa la {doc}`sezione di analisi numerica <analisi-numerica>`. I
valori singolari tornano anche nella {doc}`sezione sulla backpropagation
</RetiNeurali/backpropagation>`, dove misurano la grandezza di una jacobiana,
e in quella sul {doc}`filtraggio collaborativo
</SistemiRaccomandazione/filtraggio-collaborativo>`, dove il teorema di Eckart
e Young giustifica l'approssimazione di rango basso di una matrice di
valutazioni.

Fra valori singolari e autovalori c'è un legame diretto:
$\mathbf{A}^\top\mathbf{A}=\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$
e
$\mathbf{A}\mathbf{A}^\top=\mathbf{U}\boldsymbol{\Sigma}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$,
quindi le colonne di $\mathbf{V}$ sono autovettori di
$\mathbf{A}^\top\mathbf{A}$, quelle di $\mathbf{U}$ lo sono di
$\mathbf{A}\mathbf{A}^\top$, e
$\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$.

Il legame dà anche lo schema della dimostrazione di esistenza. La matrice
$\mathbf{A}^\top\mathbf{A}$ è simmetrica e **semidefinita positiva**,
cioè $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x} =
\lVert\mathbf{A}\mathbf{x}\rVert^2\ge 0$ per ogni $\mathbf{x}$, e per il
teorema spettrale ha una base ortonormale di autovettori $\mathbf{v}_i$ con
autovalori $\ge 0$. Per $\sigma_i>0$ si pone
$\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$, e questi vettori sono
ortonormali, perché
$\mathbf{u}_i^\top\mathbf{u}_j=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}
\mathbf{v}_j/(\sigma_i\sigma_j)=\lambda_j\delta_{ij}/(\sigma_i\sigma_j)=
\delta_{ij}$, e si completano a una base ortonormale di $\mathbb{R}^m$.

In generale, una matrice simmetrica è semidefinita positiva se e solo se i
suoi autovalori sono $\ge 0$, ed è definita positiva se sono $>0$. Le
{doc}`matrici di covarianza </Matematica/probabilita-statistica>` sono
semidefinite positive, e un’{doc}`hessiana </Matematica/analisi-ottimizzazione>`
definita positiva in un punto stazionario garantisce che quel punto sia un
minimo locale stretto.

Consideriamo ora l'applicazione ripetuta di una matrice. Su un autovettore
vale $\mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$, quindi il comportamento
asintotico di un sistema che applica *sempre la stessa* matrice è governato
dal massimo dei moduli degli autovalori, detto **raggio spettrale**
$\rho(\mathbf{A})$. Se $\rho(\mathbf{A})<1$ ogni vettore tende a zero; se
$\rho(\mathbf{A})>1$ diverge ogni vettore generico, cioè ogni vettore con
componente non nulla lungo l'autodirezione dominante.

Applicato alla matrice dei link del web, resa stocastica per colonne e
corretta con il *teletrasporto* del fattore di smorzamento, lo stesso
argomento dà il **PageRank**. Sotto queste ipotesi il teorema di
Perron–Frobenius garantisce che l'autovalore $1$ sia semplice e dominante, e
l'ordinamento delle pagine è il suo autovettore: la direzione che la
trasformazione lascia invariata, e verso cui tutte le altre si allineano passo
dopo passo. La {doc}`sezione sulle catene di Markov
</Matematica/catene-di-markov>` riprende il calcolo per esteso, compresa la
velocità di convergenza.

L'argomento, però, non si estende alle reti profonde, che sono proprio il caso
in cui lo si applica più spesso a sproposito. Il gradiente che attraversa una
rete profonda, infatti, è un prodotto di matrici diverse (le jacobiane dei
singoli strati) e non una potenza $\mathbf{A}^k$, e gli autovalori di un
prodotto non si ricavano dagli autovalori dei fattori.

Anche con una sola matrice, inoltre, $\rho(\mathbf{A})<1$ garantisce soltanto
il comportamento *asintotico*. Ad esempio, $\mathbf{A} =
\begin{pmatrix}0{,}9 & 100\\ 0 & 0{,}9\end{pmatrix}$ ha $\rho = 0{,}9$, eppure
un vettore unitario, prima di cominciare a decrescere, arriva a norma $387$
dopo dieci applicazioni. Le matrici non normali
($\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$) hanno un
transitorio che il raggio spettrale non vede, e a profondità finita conta quel
transitorio, non il limite. [La grandezza giusta per i gradienti che
esplodono o svaniscono è quindi la norma del prodotto, cioè i suoi valori
singolari]{.pt-matita}, un calcolo che la {doc}`sezione sulla backpropagation
</RetiNeurali/backpropagation>` rifà per esteso.

`````

## Ricorrenze lineari: i conigli di Leonardo Pisano

Nel *Liber abaci*, scritto nel 1202 e giunto fino a noi nella redazione del
1228, Leonardo Pisano, detto Fibonacci, propone un problema di allevamento.
Una coppia di conigli è chiusa in un recinto. Ogni coppia ne genera una nuova
ogni mese; le coppie nuove cominciano a generare dal secondo mese, mentre
quella di partenza genera già nel primo. Quante coppie ci sono dopo un anno?
Leonardo procede mese per mese, sommando ogni volta i due numeri precedenti,
e scrive in margine la successione 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144,
233, 377; poi avverte che si può andare avanti così per quanti mesi si vuole
{cite}`pisano1857liber`.

In generale, una regola in cui ogni termine è una combinazione dei precedenti
con pesi fissi si chiama **ricorrenza lineare**, e si risolve con gli
autovalori. Basta mettere gli ultimi termini in un vettore: [il passo da un
mese al successivo diventa allora una matrice, e il mese $n$ è quella matrice
applicata $n$ volte]{.pt-matita}.

`````{tab} Elementare

Mese per mese, il recinto si descrive con due numeri: le coppie che ci sono
adesso e quelle che c’erano un mese fa. Il mese dopo, le coppie sono quelle di
adesso più una nuova per ogni coppia che c’era già un mese fa, e che ormai ha
l’età per generare. Intanto il secondo numero si aggiorna: le coppie «di un
mese fa» diventano quelle che ci sono adesso. Scritta come tabella, la regola
ha due righe: la riga 1 e 1, che somma i due numeri, e la riga 1 e 0, che
copia il primo. È una tabella due per due, e il recinto dopo un anno si
ottiene applicando quella tabella mese dopo mese.

Anche questa tabella ha le sue venature, cioè i suoi autovettori. Una venatura
è una proporzione fra le coppie di adesso e quelle di un mese fa che il mese
dopo si ripresenta identica, con i due numeri ingranditi dello stesso fattore.
Se un mese fa c’era 1 e adesso c’è $f$, il mese dopo, per restare nella stessa
proporzione, ci dovrebbe essere $f$ per $f$, ma per la regola ci sono $f$
più 1. Il fattore giusto è quindi quello per cui $f$ per $f$ fa $f$ più 1, e
vale 1,618: infatti 1,618 per 1,618 fa 2,618, cioè 1,618 più 1. In altri
termini, un recinto nella proporzione di 1,618 a 1 diventa, un mese dopo, lo
stesso recinto ingrandito 1,618 volte.

C’è un secondo numero con la stessa proprietà, $-0{,}618$ ($-0{,}618$ per
$-0{,}618$ fa 0,382, cioè $-0{,}618$ più 1), e corrisponde alla seconda
venatura. Questa venatura non descrive un recinto vero, perché contiene un
numero negativo. È un correttivo: serve a scrivere qualunque recinto vero come
somma di due parti, e ogni mese si accorcia e cambia segno.

Il recinto alla fine del primo mese, con 2 coppie e 1 il mese prima, è 1,17
volte la prima venatura più $-0{,}17$ volte la seconda. I due pesi si trovano
risolvendo un sistema di due equazioni: si chiede che le due parti, sommate,
diano 2 coppie adesso e 1 un mese fa.

Ogni mese la prima parte diventa 1,618 volte più grande, mentre la seconda si
riduce fino a non contare più niente. Il recinto si dispone così da solo nella
proporzione giusta, e da lì in poi si moltiplica per 1,618 ogni mese. Lo si
vede già nei numeri di Leonardo: 377 diviso 233 fa 1,61803.

Ne nasce anche una scorciatoia, perché le due parti si sanno calcolare per
qualunque mese senza passare per i mesi intermedi. Il numero di coppie al mese
$n$ è 1,17 per 1,618 moltiplicato per sé stesso $n$ volte (come l’1,1 delle
cento tavole), più la parte della seconda venatura. Al dodicesimo mese questa
parte vale poco più di mezzo millesimo, e sparisce nell'arrotondamento.

Questo quadro non vale in due casi. Il primo si presenta quando le due
venature si riducono a una sola, perché i due fattori coincidono (si dice
allora che il fattore è doppio). La regola «il numero nuovo è due volte il
precedente meno quello prima», ad esempio, ha il solo fattore 1, doppio, che
direbbe «resta com’è». Eppure, partendo da 1 e 2, la regola dà 3, 4, 5, 6,
cioè una crescita di uno a ogni passo, che quel fattore non descrive. Nel
secondo caso le venature non ci sono, come nella tabella che fa girare tutte
le frecce, e i numeri non crescono in proporzione ma oscillano, positivi e
negativi a turno.

È di questo tipo la regola «il numero nuovo è il precedente meno metà di
quello prima». A ogni passo la coppia formata dal numero nuovo e dal
precedente, vista come una freccia e letta con gli assi giusti, ruota di un
ottavo di giro e si accorcia a circa sette decimi della sua lunghezza.
Partendo da 1 e 1, infatti, i numeri passano per zero ogni quattro passi, e
ogni otto passi, cioè a ogni giro intero, l’ampiezza si divide per sedici.

`````

`````{tab} Superiore

Una ricorrenza lineare omogenea a coefficienti costanti, di ordine $p$, è

$$
z_n = c_1 z_{n-1} + c_2 z_{n-2} + \dots + c_p z_{n-p}, \qquad c_p \neq 0,
$$

con i valori iniziali $z_0, \dots, z_{p-1}$ assegnati. Con il vettore di
stato $\mathbf{s}_n = (z_n, z_{n-1}, \dots, z_{n-p+1})^\top$ il passo diventa
$\mathbf{s}_{n+1} = \mathbf{M}\mathbf{s}_n$, dove $\mathbf{M}$ è la **matrice
compagna**

$$
\mathbf{M} =
\begin{pmatrix}
c_1 & c_2 & \cdots & c_{p-1} & c_p \\
1 & 0 & \cdots & 0 & 0 \\
0 & 1 & \cdots & 0 & 0 \\
\vdots & & \ddots & & \vdots \\
0 & 0 & \cdots & 1 & 0
\end{pmatrix},
$$

e quindi $\mathbf{s}_n = \mathbf{M}^{\,n-p+1}\mathbf{s}_{p-1}$. Il polinomio
caratteristico di $\mathbf{M}$, con la convenzione $\det(\mathbf{M} -
\lambda\mathbf{I})$ usata per l'equazione caratteristica, è
$(-1)^p\,(\lambda^p - c_1\lambda^{p-1} - \dots - c_p)$, e le sue radici sono
le stesse che si trovano cercando soluzioni della forma $z_n = \lambda^n$. Se
le $p$ radici $\lambda_1, \dots, \lambda_p$ sono distinte, $\mathbf{M}$ è
diagonalizzabile e

$$
z_n = \sum_{i=1}^{p} \alpha_i \lambda_i^{\,n},
$$

con i coefficienti $\alpha_i$ fissati dai $p$ valori iniziali attraverso un
sistema di Vandermonde, invertibile proprio perché le radici sono distinte.

Per i conigli $p = 2$ e $c_1 = c_2 = 1$, quindi l’equazione
$\lambda^2 - \lambda - 1 = 0$ dà $\varphi = (1+\sqrt5)/2 \approx 1{,}618$ e
$\psi = (1-\sqrt5)/2 \approx -0{,}618$; con $F_0 = 0$ e $F_1 = 1$ si ottiene
la formula di Binet $F_n = (\varphi^n - \psi^n)/\sqrt5$. Poiché
$|\psi^n|/\sqrt5 < 1/2$ per ogni $n \ge 0$, $F_n$ è l’intero più vicino a
$\varphi^n/\sqrt5$. La successione di Leonardo, che parte da 1 e 2, è
$F_{n+2}$.

Supponiamo che una radice abbia modulo strettamente maggiore delle altre e che
il suo coefficiente non sia nullo; con coefficienti reali questa radice è
necessariamente reale, perché le radici complesse vanno in coppie coniugate di
pari modulo. Allora $z_n \sim \alpha_1\lambda_1^n$ e
$z_{n+1}/z_n \to \lambda_1$, con velocità $|\lambda_2/\lambda_1|^n$. È la
relazione $\mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ letta su una
successione, e il raggio spettrale di $\mathbf{M}$ ne è il tasso di crescita.

I due casi che sfuggono a questo schema sono le radici multiple e le radici
complesse. La matrice compagna ha un solo autovettore per ogni autovalore
distinto; una radice di molteplicità $m$ corrisponde quindi a un blocco di
Jordan di dimensione $m$, e contribuisce con i termini $\lambda^n, n\lambda^n,
\dots, n^{m-1}\lambda^n$. Ne nasce un fattore polinomiale che il modulo della
radice non vede, analogo al transitorio delle matrici non normali.

Con coefficienti reali le radici complesse vanno in coppie coniugate $\rho\,
e^{\pm i\theta}$, e nella formula chiusa la loro somma è il termine reale
$\rho^n (a \cos n\theta + b \sin n\theta)$: un’oscillazione di periodo
$2\pi/\theta$ dentro un inviluppo $\rho^n$. Per $z_n = z_{n-1} - z_{n-2}/2$
le radici sono $(1 \pm i)/2$, con $\rho = 1/\sqrt2$ e $\theta = \pi/4$; il
periodo è quindi otto, e in otto passi l’inviluppo si moltiplica per
$\rho^8 = 1/16$. Ha questa forma anche la discesa con il momento: sulle
quadratiche, lungo ogni autodirezione dell’hessiana, il metodo è una
ricorrenza del secondo ordine, e la {doc}`sezione di analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>` ne ricava in questo modo la velocità di
convergenza.

`````

Il programma ricostruisce il recinto mese per mese con la matrice, ne calcola
gli autovalori, ritrova tutti i mesi con la formula chiusa e infine applica in
frazioni esatte la regola che oscilla.

```python
from fractions import Fraction

import numpy as np

# il recinto di Leonardo: lo stato di un mese è (coppie ora, coppie un mese fa)
M = np.array([[1, 1],
              [1, 0]])
s = np.array([2, 1])                    # fine del primo mese: 2 coppie, e 1 prima
coppie = [1, 2]
for mese in range(2, 13):
    s = M @ s
    coppie.append(int(s[0]))
print("coppie, dall'inizio al dodicesimo mese:", coppie)

lam = np.linalg.eigvals(M).real         # qui le radici sono reali
lam = lam[np.argsort(-np.abs(lam))]     # la radice dominante per prima
print(f"autovalori della matrice: {lam[0]:.4f} e {lam[1]:.4f}")

# formula chiusa: coppie al mese n = a1 * lam1^n + a2 * lam2^n,
# con a1 e a2 fissati dai primi due mesi
V = np.array([[1.0, 1.0], lam])
a = np.linalg.solve(V, np.array(coppie[:2], dtype=float))
print(f"coefficienti delle due radici: {a[0]:.4f} e {a[1]:.4f}")
chiusa = [a[0] * lam[0] ** n + a[1] * lam[1] ** n for n in range(13)]
print("la formula chiusa rifà tutti i mesi:", np.allclose(chiusa, coppie))
print(f"377 / 233 = {coppie[12] / coppie[11]:.5f}; "
      f"parte della seconda radice al mese 12: {a[1] * lam[1] ** 12:+.5f}")

# radici complesse: z_n = z_(n-1) - z_(n-2) / 2, fatta con le frazioni esatte
r = np.roots([1, -1, 0.5])[0]
print(f"radici di r^2 - r + 1/2: modulo {abs(r):.4f}, "
      f"angolo {abs(np.angle(r)) / np.pi:.2f} pi greco")
z = [Fraction(1), Fraction(1)]
for n in range(2, 17):
    z.append(z[-1] - z[-2] / 2)
print("z_0 ... z_16:", " ".join(str(v) for v in z))
```

```text
coppie, dall'inizio al dodicesimo mese: [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377]
autovalori della matrice: 1.6180 e -0.6180
coefficienti delle due radici: 1.1708 e -0.1708
la formula chiusa rifà tutti i mesi: True
377 / 233 = 1.61803; parte della seconda radice al mese 12: -0.00053
radici di r^2 - r + 1/2: modulo 0.7071, angolo 0.25 pi greco
z_0 ... z_16: 1 1 1/2 0 -1/4 -1/4 -1/8 0 1/16 1/16 1/32 0 -1/64 -1/64 -1/128 0 1/256
```

La matrice riproduce la successione di Leonardo fino alle 377 coppie, e i suoi
due autovalori sono $1{,}618$ e $-0{,}618$, con coefficienti $1{,}1708$ e
$-0{,}1708$ per il recinto di partenza. La formula chiusa ricostruisce ogni
mese senza passare per i precedenti. Al dodicesimo mese la parte della
seconda radice pesa poco più di cinque decimillesimi, e il rapporto fra due
mesi consecutivi coincide già con il fattore dominante fino alla quarta cifra
decimale.

La regola che oscilla si comporta come prevedono le sue due radici, lunghe
$0{,}7071$ e ruotate di un quarto di $\pi$, cioè di un ottavo di giro. Torna
infatti a zero ogni quattro passi, cambia segno ogni quattro, e fra
$z_0 = 1$ e $z_8 = 1/16$, come fra $z_8$ e $z_{16} = 1/256$, l’ampiezza si
divide per sedici.

## Norme: misurare lunghezze ed errori

La lunghezza di un vettore, già incontrata con il prodotto scalare, si chiama
norma e si scrive $\lVert\mathbf{x}\rVert$. Serve a misurare l'errore di un
modello che risponde con più numeri insieme, ad esempio con tre prezzi. Se
$\hat{\mathbf{y}}$ è la risposta del modello e $\mathbf{y}$ quella giusta, [la
norma della differenza, $\lVert\hat{\mathbf{y}}-\mathbf{y}\rVert$, dice di
quanto il modello ha sbagliato]{.pt-matita}.

`````{tab} Elementare

La **norma** di un vettore è la sua lunghezza. Per una freccia nel piano si
calcola con il teorema di Pitagora: è la radice quadrata della somma dei
quadrati delle componenti. La freccia $(3, 4)$, per esempio, è lunga
$\sqrt{3^2 + 4^2} = \sqrt{25} = 5$.

La norma serve a misurare quanto sbaglia un modello. Se la risposta giusta è
un vettore e la previsione è un altro vettore, si calcola la loro differenza,
cioè la sottrazione voce per voce, e se ne misura la lunghezza: quel numero è
l'errore.

La stessa operazione dà anche la distanza fra due vettori qualsiasi: la
distanza fra due punti è la lunghezza della freccia che va dall'uno all'altro,
cioè la norma della loro differenza. È uno dei calcoli che si eseguono quando
si dice che due parole, due canzoni o due clienti «si somigliano».

In pratica, al posto della lunghezza si usa quasi sempre il suo quadrato, cioè
la lunghezza moltiplicata per sé stessa, perché così la radice sparisce e i
calcoli diventano più semplici. Il quadrato però cambia la scala: un errore
lungo $5$ pesa $25$ e uno lungo $10$ pesa $100$, quindi un errore doppio pesa
quattro volte tanto. Usare il quadrato è comodo, purché si tenga a mente che
non è più una distanza e che gli errori grandi contano molto più che in
proporzione.

`````

`````{tab} Superiore

La **norma euclidea** (o $\ell_2$) di $\mathbf{x}\in\mathbb{R}^n$ è

$$
\lVert\mathbf{x}\rVert_2 = \sqrt{\sum_{i=1}^{n} x_i^2}
= \sqrt{\mathbf{x}^\top\mathbf{x}} .
$$

Accanto a essa si usa spesso la norma $\ell_1$, la somma dei valori assoluti
($\lVert\mathbf{x}\rVert_1=\sum_i |x_i|$), che nella regolarizzazione favorisce
soluzioni *sparse*.

Da una norma si ricava una distanza:

$$
d(\mathbf{x},\mathbf{y}) = \lVert \mathbf{x}-\mathbf{y}\rVert_2 .
$$

È la grandezza che si misura quando si dice che due *embedding* sono vicini, ed
è una distanza in senso proprio: non negativa, nulla solo se
$\mathbf{x}=\mathbf{y}$, simmetrica e soggetta alla disuguaglianza triangolare.
Il quadrato della norma, comodo perché ha una derivata semplice e non contiene
la radice, non è invece una distanza. Se lo spostamento raddoppia, il suo
valore quadruplica, e la disuguaglianza triangolare non vale più: sulla retta,
da $0$ a $2$ il quadrato vale $4$, mentre da $0$ a $1$ e da $1$ a $2$ vale
$1+1$.

Proprio il quadrato, però, compare nella loss dell’errore quadratico medio:

$$
\mathcal{L} = \frac{1}{m}\sum_{i=1}^{m}
\lVert \hat{\mathbf{y}}^{(i)} - \mathbf{y}^{(i)} \rVert_2^2 .
$$

Qui $m$ è il numero di esempi (la stessa lettera che nel prodotto
matrice-vettore contava le righe di $\mathbf{A}$), $\mathbf{y}^{(i)}$ è
l'uscita vera dell'esempio $i$-esimo e $\hat{\mathbf{y}}^{(i)}$ quella predetta
dal modello.

Si noti che, scritta così, la media è fatta sui soli $m$ esempi. Con uscite
vettoriali le librerie fanno la media anche sulle componenti:
`mean_squared_error` di scikit-learn e `nn.MSELoss` con `reduction='mean'`
dividono per $m$ moltiplicato per il numero di componenti di ciascuna uscita.
Il loro risultato differisce quindi da questo per quel fattore. Il punto di
minimo resta lo stesso, ma il valore stampato è diverso.

Norme e prodotti scalari sono legati dalla relazione
$\lVert\mathbf{x}\rVert_2^2 = \mathbf{x}^\top\mathbf{x}$: il quadrato della
lunghezza di un vettore è il prodotto scalare del vettore con sé stesso. Vale
inoltre la disuguaglianza di Cauchy-Schwarz,
$|\mathbf{x}^\top\mathbf{y}|\le\lVert\mathbf{x}\rVert_2\lVert\mathbf{y}\rVert_2$,
con uguaglianza se e solo se i due vettori sono paralleli.

Per $\mathbf{y}\neq \mathbf{0}$ la dimostrazione parte da
$0\le\lVert\mathbf{x}-t\mathbf{y}\rVert_2^2=\lVert\mathbf{x}\rVert_2^2-2t\,
\mathbf{x}^\top\mathbf{y}+t^2\lVert\mathbf{y}\rVert_2^2$, che vale per ogni
$t\in\mathbb{R}$. Un polinomio di secondo grado che non è mai negativo ha
discriminante non positivo, cioè
$(\mathbf{x}^\top\mathbf{y})^2\le\lVert\mathbf{x}\rVert_2^2
\lVert\mathbf{y}\rVert_2^2$. La disuguaglianza garantisce che il coseno stia
in $[-1,1]$, e rende quindi lecita la definizione di angolo in $\mathbb{R}^n$.

In generale, una norma è una funzione nulla solo in $\mathbf{0}$, omogenea
($\lVert\alpha\mathbf{x}\rVert=|\alpha|\,\lVert\mathbf{x}\rVert$) e
subadditiva, cioè soggetta alla disuguaglianza triangolare; oltre a $\ell_1$ e
$\ell_2$ si usa $\ell_\infty$, il massimo dei moduli delle componenti. Anche le
matrici hanno le loro norme. La norma di Frobenius,
$\lVert\mathbf{A}\rVert_F=\big(\sum_{ij}A_{ij}^2\big)^{1/2}$, è la $\ell_2$
della matrice disposta come un unico vettore. La norma spettrale,
$\lVert\mathbf{A}\rVert_2=\max_{\lVert\mathbf{x}\rVert_2=1}\lVert\mathbf{A}\mathbf{x}\rVert_2=\sigma_1$,
soddisfa
$\lVert\mathbf{A}\mathbf{B}\rVert_2\le\lVert\mathbf{A}\rVert_2\lVert\mathbf{B}\rVert_2$
ed è la norma con cui si misura quanto una catena di jacobiane può far
esplodere un gradiente.

`````

## In pratica, con NumPy

In Python l'algebra lineare si fa con NumPy, la libreria presentata nel
{doc}`capitolo su Python </Python/overview>`. Prodotti, trasposte e norme
richiedono una riga ciascuno.

```python
import numpy as np

a = np.array([4, 2])
b = np.array([1, 3])

W = np.array([[0.2, 0.8],
              [-0.5, 0.1]])
x = np.array([75, 3, 2])  # l'appartamento: mq, stanze, piano
pesi = np.array([[2, 10, 0],
                 [0, 1, 5]])

print(a @ b, np.linalg.norm(a))          # prodotto scalare e norma di a
print(W @ a)                             # prodotto matrice-vettore
print(pesi @ x, x @ pesi.T)              # i due punteggi, in due modi
print(np.outer(a, b).tolist())           # la tabella dei prodotti a_i b_j
print(a @ b.T)                           # .T non gira un array 1-D: di nuovo 10
```

```text
10 4.47213595499958
[ 2.4 -1.8]
[180  13] [180  13]
[[4, 12], [2, 6]]
10
```

L'operatore `@` esegue il prodotto matriciale, e la stessa notazione vale per
il prodotto scalare, per il prodotto matrice-vettore e per quello
matrice-matrice, perché per NumPy sono tutti casi della stessa operazione. Un
array con un solo asse (di forma `(n,)`), però, non è né una riga né una
colonna, e `.T` lo lascia com'è; per questo la tabella di tutti i prodotti
$a_i b_j$ si ottiene con `np.outer`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un vettore è una lista ordinata di numeri che descrive un esempio
  (l'appartamento: metri quadri, stanze, piano). Una matrice è una tabella che
  impila tanti esempi oppure li trasforma, e moltiplicare per una matrice è
  l'operazione che ogni strato di una rete ripete sui dati che riceve.
- Tabelle e liste si combinano solo se le misure combaciano (una riga di pesi
  per tre voci richiede una lista di tre numeri), e quando le tabelle si
  mettono in fila l'ordine conta. Scambiare le righe e le colonne di una
  tabella si chiama trasporre.
- Il prodotto scalare moltiplica due liste voce per voce e somma i risultati,
  come lo scontrino della spesa, dove le quantità per i prezzi danno il
  totale. Il numero che ne esce dice se i due vettori vanno d'accordo: è
  grande se puntano dalla stessa parte, zero se sono perpendicolari, negativo
  se sono opposti. È il calcolo che esegue un singolo neurone.
- Gli autovettori sono le venature di una matrice: le direzioni che la
  trasformazione non devia, e lungo le quali si limita ad allungare o ad
  accorciare le frecce di un fattore fisso, l’autovalore $\lambda$.
  Applicando cento volte la *stessa* matrice, quel fattore si moltiplica per
  sé stesso, e basta poco perché il risultato finisca lontanissimo: un
  fattore appena sopra l'uno fa esplodere tutto, uno appena sotto lo fa
  svanire. In una rete vera le matrici sono diverse a ogni strato, quindi
  dell'immagine va tenuta l'idea (gli effetti si moltiplicano lungo la
  catena) e non il numero.
- Una regola che calcola ogni numero dai precedenti con pesi fissi, come
  quella dei conigli di Leonardo, è una tabella applicata mese dopo mese: le
  sue venature danno la crescita (1,618 volte al mese per i conigli) e una
  scorciatoia per arrivare a qualunque mese. Quando il fattore è doppio e le
  venature si riducono a una sola, compare una crescita che il fattore da solo
  non descrive; quando le venature mancano, i numeri oscillano.
- La norma è la lunghezza di una freccia (si calcola con il teorema di
  Pitagora sulle sue componenti) e serve soprattutto a misurare l’errore di un
  modello, cioè la lunghezza della differenza fra la risposta giusta e la
  previsione. La stessa lunghezza, applicata alla differenza fra due vettori
  qualsiasi, è la loro distanza, e dice quanto si somigliano.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un vettore rappresenta un esempio (le sue *feature*); una matrice impila
  esempi oppure trasforma i dati.
- Il prodotto scalare misura l'allineamento fra due vettori ed è il calcolo su
  cui si basa il singolo neurone: $\mathbf{w}^\top\mathbf{x}+b$.
- La trasposta scambia righe e colonne e rovescia l'ordine dei prodotti,
  $(\mathbf{A}\mathbf{B})^\top=\mathbf{B}^\top\mathbf{A}^\top$:
  $\mathbf{a}^\top\mathbf{b}$ è il prodotto scalare,
  $\mathbf{u}\mathbf{v}^\top$ il prodotto esterno.
- Gli autovettori sono le direzioni che una matrice non devia
  ($\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$), e i loro autovalori dicono di
  quanto la matrice le allunga. Se si itera *la stessa* matrice
  ($\mathbf{A}^k\mathbf{v}=\lambda^k\mathbf{v}$), il comportamento asintotico
  è governato dal raggio spettrale; per un prodotto di matrici diverse, come le
  jacobiane di una rete, il raggio spettrale non basta, e la grandezza da
  guardare è la norma.
- Una ricorrenza lineare di ordine $p$ si scrive come un passo della matrice
  compagna. Con radici distinte si ha $z_n = \sum_i \alpha_i \lambda_i^n$ (la
  formula di Binet, per Fibonacci): la radice dominante dà il tasso di
  crescita, una radice multipla aggiunge i fattori $n^k$, e una coppia di
  radici complesse produce un'oscillazione con inviluppo $\rho^n$ (è la forma
  del momento sulle quadratiche).
- Ogni matrice, anche rettangolare, si decompone come
  $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (SVD): i valori
  singolari $\sigma_i$ dicono di quanto la matrice allunga al massimo e, se ha
  almeno tante righe quante colonne, al minimo; il numero dei valori singolari
  non nulli è il rango.
- La norma $\lVert\mathbf{x}\rVert_2=\sqrt{\mathbf{x}^\top\mathbf{x}}$ misura
  lunghezze e, soprattutto, l’errore di un modello; la distanza
  $\lVert\mathbf{x}-\mathbf{y}\rVert_2$ che ne discende è ciò che si intende
  quando si dice che due embedding sono vicini.
```
`````

Vettori, matrici, autovettori e norme formano il vocabolario dell'algebra
lineare: dicono di che cosa sono fatti i dati e che cosa fa loro una
trasformazione. Resta il problema inverso: dati $\mathbf{A}$ e $\mathbf{b}$,
trovare i vettori $\mathbf{x}$ tali che $\mathbf{A}\mathbf{x}=\mathbf{b}$, e
capire che cosa succede quando le condizioni sono troppe, troppo poche o
incompatibili. È l'argomento dei sistemi lineari.
