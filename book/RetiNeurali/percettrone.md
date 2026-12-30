---
titolo_ricerca: "Percettrone: il neurone artificiale che impara dagli errori"
descrizione: "Come funziona il percettrone di Rosenblatt: somma pesata, funzione
  a gradino, regola di apprendimento, il limite dello XOR e gli strati
  nascosti."
---
# Il percettrone e la sua regola di apprendimento

Nel 1958 Frank Rosenblatt, psicologo del Cornell Aeronautical Laboratory,
presenta alla stampa il *percettrone* {cite}`rosenblatt1958perceptron`, un
modello di neurone artificiale che impara a riconoscere forme a partire da
esempi. Il *New York Times* riferisce che cosa se ne aspetta la Marina: vi vede
l'embrione di un computer elettronico che un giorno saprà camminare, parlare,
vedere, scrivere, riprodursi e avere coscienza di sé. Due anni dopo l'idea
diventa una macchina vera, il *Mark I Perceptron*, una fila di armadi pieni di
circuiti.

L'occhio della macchina è una fotocamera su un treppiede, con una griglia di
quattrocento fotocellule al posto della pellicola. Le fotocellule sono
collegate a caso, con fili fissi, a un banco di cinquecentododici scatolette
intermedie: ognuna riceve il segnale di un piccolo gruppo di fotocellule e dà
il suo verdetto. Le manopole regolabili, cioè i pesi della macchina, non
agiscono sulle fotocellule ma su questi verdetti: girarne una cambia quanto
conta il verdetto di una scatoletta, e non quanto conta un singolo punto di
luce. Ogni volta che la macchina sbaglia, dei piccoli motori girano le
manopole.

Il clamore era smisurato, e il campo ne avrebbe subito a lungo le conseguenze.
Sotto quel clamore, tuttavia, c'era un'idea sobria e duratura: un neurone
artificiale è un semplice calcolo aritmetico, e quel calcolo è ancora oggi
l'elemento di base di ogni rete neurale.

## Un neurone fatto di aritmetica

Un neurone biologico riceve segnali da altri neuroni, li combina ed emette un
impulso se lo stimolo complessivo supera una soglia. [Il percettrone riduce
questo meccanismo a tre operazioni: pesare gli ingressi, sommarli e
decidere]{.pt-matita}.

Ogni ingresso arriva con un peso, che ne misura l'importanza. Chiamiamo $x_1$ il
primo ingresso e $w_1$ il suo peso, $x_2$ e $w_2$ il secondo ingresso e il suo
peso, e in generale $x_i$ e $w_i$ un ingresso qualunque e il suo peso. Il
neurone moltiplica ogni ingresso per il suo peso e somma i prodotti, cioè
calcola una somma pesata; al risultato aggiunge un termine costante, il
**bias** $b$. Il bias sposta la soglia: dice quanto il neurone è orientato verso
il sì prima ancora di considerare gli ingressi. Infine il totale passa a
un'ultima operazione, la **funzione di attivazione**, che decide fra sì e no
({numref}`fig-neurone`).

```{figure} ../figures/neurone-artificiale.svg
:name: fig-neurone
:alt: Gli ingressi x1, x2, fino a xn sono moltiplicati per i pesi w1, w2, wn e sommati in un nodo sigma che aggiunge il bias b; la somma passa in una funzione di attivazione a gradino e produce l'uscita, indicata con y col cappello.
:width: 90%

Il neurone artificiale. Ogni ingresso ha il suo peso; il sommatore, indicato con
la lettera greca $\Sigma$ che in matematica denota una somma, mette insieme i
contributi e aggiunge il bias $b$; la funzione di attivazione decide l'uscita.
```

`````{tab} Elementare

Stai per uscire di casa e devi decidere se prendere l'ombrello. Consideri due
indizi: quanto è nuvoloso il cielo e che cosa dice l'app del meteo. A ciascun
indizio dai un peso, che dice quanto conta ogni suo punto; poi moltiplichi ogni
indizio per il suo peso e sommi i risultati. Il bias è la tua indole di
partenza: un pessimista, ad esempio, è orientato verso il "sì, prendilo" prima
ancora di guardare il cielo. Se il totale raggiunge una soglia, esci con
l'ombrello.

Con due ingressi la somma si scrive

$$
z = w_1 x_1 + w_2 x_2 + b .
$$

Proviamo con dei numeri. La nuvolosità vale $x_1 = 7$, su una scala da 0 a 10, e
ha peso $w_1 = 0{,}3$. L'app che dice pioggia vale $x_2 = 1$, con peso
$w_2 = 2$: il suo sì conta quanto quasi sette punti di nuvolosità. L'indole è
pessimista, $b = 0{,}5$. Il totale è
$z = 0{,}3 \cdot 7 + 2 \cdot 1 + 0{,}5 = 4{,}6$. Se la tua regola è "esco con
l'ombrello quando il totale arriva almeno a 3", oggi prendi l'ombrello.

`````

`````{tab} Superiore

Raccogliamo gli ingressi nel vettore $\mathbf{x}\in\mathbb{R}^n$ e i pesi nel
vettore $\mathbf{w}\in\mathbb{R}^n$. La somma pesata è allora il prodotto
scalare fra i due vettori, più il bias:

$$
z = \mathbf{w}^\top\mathbf{x} + b = \sum_{i=1}^{n} w_i x_i + b .
$$

Il prodotto scalare è quello della
{doc}`sezione di algebra lineare </Matematica/algebra-lineare>`, e $z$ è grande
e positivo quando $\mathbf{x}$ "punta nella direzione" di $\mathbf{w}$. Il luogo
dei punti in cui $z = 0$, cioè $\mathbf{w}^\top\mathbf{x} + b = 0$, è un
iperpiano: è la frontiera con cui il neurone divide lo spazio degli ingressi in
due regioni.

`````

## La funzione a gradino: decidere sì o no

La somma pesata $z$ può valere qualunque numero, e per trasformarla in una
decisione serve un ultimo passo, la funzione di attivazione. Nel percettrone
classico è la più netta possibile: la funzione a **gradino**, detta anche
funzione di Heaviside dal nome del fisico inglese che la mise in uso. La
{numref}`fig-funzione-gradino` ne mostra il grafico.

```{figure} ../figures/funzione-a-gradino.svg
:name: fig-funzione-gradino
:alt: "Grafico della funzione a gradino. In orizzontale la somma pesata z, in verticale l'uscita, che vale soltanto 0 oppure 1. A sinistra dello zero il tratto corre basso sulla riga dello 0, sullo zero salta di netto in verticale, e da lì in poi corre alto sulla riga dell'1. Sul salto una pallina piena marca il valore 1 nello zero e un cerchietto vuoto marca lo 0 lasciato: lo zero conta come sì. Non c'è nessuna pendenza da nessuna parte, il tratto è piatto prima e dopo."
:width: 70%

La funzione a gradino, che prende il nome dalla forma del suo grafico. La somma
pesata può valere qualunque numero, la risposta soltanto $0$ o $1$, e il
passaggio dall'una all'altra avviene tutto in un punto. La pallina piena indica
il valore della funzione nello zero: una somma pari a zero raggiunge la soglia,
e in quel punto la risposta è sì.
```

`````{tab} Elementare

La funzione a gradino si comporta come un interruttore, che non conosce mezze
misure: se la somma raggiunge la soglia l'uscita è $1$ ("sì"), altrimenti è $0$
("no"). Sommati gli indizi, o esci con l'ombrello o lo lasci a casa.

Le manopole da girare sembrano di tre tipi, i pesi, il bias e la soglia, ma in
realtà sono di due. Chiedere che il totale arrivi almeno a $3$, infatti, è
esattamente come togliere $3$ dal totale e chiedere che il risultato arrivi
almeno a zero. La soglia si può così nascondere dentro il bias, e da quel
momento la soglia vale sempre zero; a spostare il punto in cui il neurone
cambia idea è il bias.

Nell'esempio dell'ombrello il bias era $0{,}5$ e la soglia $3$, quindi il nuovo
bias è $0{,}5 - 3 = -2{,}5$, e la regola diventa «esci con l'ombrello se
$0{,}3 \cdot x_1 + 2 \cdot x_2 - 2{,}5$ arriva almeno a zero». Per la giornata
di prima la decisione non cambia: $0{,}3 \cdot 7 + 2 \cdot 1 - 2{,}5 = 1{,}6$,
che è sopra lo zero, e prendi l'ombrello come prima.

Adesso prendi un foglio a quadretti e metti la nuvolosità in orizzontale e l'app
in verticale. Anche l'app diventa un numero, $x_2 = 1$ se dice pioggia e
$x_2 = 0$ se dice sereno, e così ogni giornata diventa un puntino sul foglio.
Segna le giornate in bilico, quelle in cui il totale vale zero: bastano due
conti da seconda media.

Quando l'app dice sereno, il conto si riduce a $0{,}3 \cdot x_1 - 2{,}5 = 0$,
quindi $0{,}3 \cdot x_1 = 2{,}5$ e la nuvolosità in bilico è
$x_1 = 2{,}5 : 0{,}3 = 8{,}33\ldots$, in pratica $8{,}3$: serve un cielo quasi
tutto grigio. Quando l'app dice pioggia, il suo contributo è $2 \cdot 1 = 2$ e
il conto diventa $0{,}3 \cdot x_1 + 2 - 2{,}5 = 0$, quindi
$0{,}3 \cdot x_1 = 0{,}5$ e la nuvolosità in bilico è
$x_1 = 0{,}5 : 0{,}3 = 1{,}66\ldots$, in pratica $1{,}7$: se l'app promette
pioggia, basta molto meno.

Sul foglio ci sono ora due punti, uno a $8{,}3$ in basso, dove l'app dice
sereno, e uno a $1{,}7$ in alto, dove dice pioggia. Per due punti passa sempre
una retta, e per controllare che le giornate in bilico stiano davvero su una
retta ne serve un terzo. Un'app più sfumata, che dica «metà pioggia», cioè
$x_2 = 0{,}5$, contribuisce $2 \cdot 0{,}5 = 1$; il conto diventa
$0{,}3 \cdot x_1 + 1 - 2{,}5 = 0$, e la nuvolosità in bilico è
$x_1 = 1{,}5 : 0{,}3 = 5$. Il terzo punto sta a metà altezza e a metà strada fra
$8{,}3$ e $1{,}7$, cioè sulla retta che unisce gli altri due.

Da una parte di quella retta il neurone risponde sempre sì, dall'altra sempre
no, e una terza possibilità non c'è. [Quella retta è tutto ciò che un neurone sa
disegnare]{.pt-matita}: cambiando i pesi la si inclina, cambiando il bias la si
sposta avanti e indietro, ma resta sempre una retta.

`````

`````{tab} Superiore

L'uscita del neurone è $\hat{y} = g(z)$, dove $g$ è la funzione a gradino:

$$
g(z) = \begin{cases} 1 & \text{se } z \ge 0, \\ 0 & \text{altrimenti.}\end{cases}
$$

Il valore in zero è una convenzione: la funzione di Heaviside in zero si
definisce anche pari a $1/2$. Qui vale $1$, come in `np.where(z >= 0, 1, 0)` del
codice, e la scelta ha una conseguenza immediata: con i pesi e il bias nulli il
neurone risponde $1$ a ogni ingresso, ed è da qui che partono le correzioni.

Più della convenzione contano due proprietà di $g$. La prima è che la decisione
è binaria, $\hat{y}\in\{0,1\}$. La seconda, che avrà conseguenze importanti
nella {doc}`sezione sulle funzioni di attivazione
</RetiNeurali/funzioni-attivazione>`, è che $g'(z)=0$ per ogni $z\neq 0$, mentre
in $0$ la derivata non esiste. Ne segue che un metodo che corregge i pesi
seguendo la pendenza moltiplica ogni correzione per una derivata nulla, e i
pesi restano fermi.

Il neurone assegna la classe $1$ ai punti che stanno da un lato dell'iperpiano
$\mathbf{w}^\top\mathbf{x}+b=0$ e la classe $0$ a quelli che stanno dall'altro:
è un **classificatore lineare**. [Variando il bias $b$ si trasla la
frontiera, ruotando $\mathbf{w}$ la si inclina]{.pt-matita}.

`````

## Imparare dagli errori: la regola del percettrone

Fin qui il neurone sa *calcolare*, ma non ancora *imparare*, e resta da capire
chi scelga i pesi. L'intuizione di Rosenblatt è lasciare che sia la macchina a
trovarli, un esempio alla volta: le si mostra un ingresso di cui si conosce la
risposta giusta $y$ e, se la macchina sbaglia, si correggono i pesi nella
direzione che riduce l'errore.

```{figure} ../figures/perceptron-adaline-da-zero.svg
:name: fig-neurone-con-retroazione
:alt: "Schema di un neurone artificiale percorso in due sensi: in avanti gli ingressi vengono pesati, sommati e passati alla funzione a gradino che produce l'uscita; all'indietro, il confronto fra uscita e risposta attesa genera una correzione che torna sui pesi."
:width: 88%

Lo stesso neurone, con in più la freccia di ritorno: è questa freccia a
distinguere un circuito che calcola da un modello che impara. Nel disegno il
bias non è tenuto da parte come nella {numref}`fig-neurone`, ma è un ingresso
in più che vale sempre $1$, con il suo peso $w_0$. Le due scritture sono
equivalenti, perché un peso moltiplicato per $1$ dà il peso stesso, e quindi
$w_0$ fa da bias. Il vantaggio è che così anche il bias si corregge con la
stessa regola degli altri pesi.
```

La freccia di ritorno della {numref}`fig-neurone-con-retroazione` contiene, in
piccolo, l'addestramento di ogni rete a cui si mostrano le risposte giuste. La
funzione a gradino può lasciare il posto ad altre funzioni, e la correzione si
può calcolare in un altro modo, ma lo schema resta questo: si misura lo scarto
dalla risposta attesa e lo si riporta sui pesi.

```{figure} ../figures/percettrone-impara.svg
:name: fig-percettrone-impara
:alt: "Animazione: otto punti già etichettati, quattro di classe 1 in terracotta e quattro di classe 0 in teal. Una retta di separazione parte con l'inclinazione sbagliata e, a ogni punto classificato male, ruota; dopo quattro correzioni i punti terracotta e quelli teal sono da parti opposte."
:width: 85%

La regola applicata a otto esempi di cui si conosce già la risposta giusta:
quattro richiedono uscita $1$ (i punti color terracotta, l'arancione dei vasi) e
quattro uscita $0$ (i punti color teal, un verde-azzurro). Ciascuno dei due
gruppi si chiama classe. La retta parte con un'inclinazione sbagliata e ruota un
poco a ogni punto che si trova dal lato sbagliato. Dopo quattro correzioni le
due classi sono separate, e da quel momento nessun esempio provoca più un
aggiornamento.
```

La {numref}`fig-percettrone-impara` mostra la proprietà che rese famoso
l'algoritmo: [quando una retta separatrice esiste, il percettrone la trova in
un numero finito di correzioni]{.pt-matita}. È il **teorema di convergenza** di
Rosenblatt, dove convergere vuol dire fermarsi a un certo punto invece di andare
avanti per sempre. La condizione «quando esiste» diventerà fra poco il problema
principale.

`````{tab} Elementare

La sera torni a casa e sai com'è andata la giornata: è il momento di regolare
le manopole per il giorno dopo. Se stamattina il neurone ha indovinato, non
tocchi nulla. Se ha detto $0$, cioè niente ombrello, e ti sei bagnato, alzi i
pesi; se ha detto $1$ e c'era il sole, li abbassi. Ogni manopola si sposta in
proporzione al valore che il suo indizio aveva quella mattina: quella di un
indizio che segnava molto si sposta molto, quella di un indizio che segnava
zero resta ferma. Si corregge chi ha parlato più forte.

Lo spostamento si moltiplica poi per un numero positivo che scegli tu, il
learning rate (in italiano tasso di apprendimento, nel codice `eta`), che qui
decide soltanto di quanto si spostano le manopole, e non che cosa risponde il
neurone.

Ad esempio, il tuo vicino di casa parte come te dalle manopole a zero, ma a ogni
correzione le sposta dieci volte di più. Si ritrova con pesi dieci volte più
grandi dei tuoi; il neurone, però, guarda soltanto se il totale sta sopra o
sotto lo zero, e moltiplicare tutto per dieci non sposta quel confine. Così ogni
mattina il vicino decide come te se uscire con l'ombrello.

Questo vale però solo finché l'aritmetica è esatta. Il computer arrotonda, e
ogni tanto un arrotondamento sull'ultima cifra basta a far andare le correzioni
in un altro modo: il codice della porta AND, che risponde sì solo quando i due
ingressi sono accesi tutti e due, ne mostra un caso. Il learning rate diventerà
una scelta che conta davvero quando la correzione dipenderà anche da quanto la
risposta è sbagliata, nella {doc}`sezione sulla
backpropagation </RetiNeurali/backpropagation>`.

Seguiamo per esteso la prima sera, con le manopole tutte a zero e il learning
rate a $0{,}1$. Stamattina il cielo era quasi sereno, $x_1 = 1$, e l'app diceva
sereno, $x_2 = 0$. Il totale valeva zero, e lo zero raggiunge la soglia, quindi
il neurone ha risposto $1$: con le manopole a zero dice sì a qualunque giornata,
ed è la prima cosa che dovrà disimparare.

Sei uscito con l'ombrello e c'era il sole: il neurone doveva dire $0$.
La manopola della nuvolosità scende di $0{,}1 \cdot 1 = 0{,}1$; quella dell'app
scende di $0{,}1 \cdot 0 = 0$, cioè resta ferma, perché l'app valeva zero: non
ha aggiunto niente al totale, e non si corregge. Adesso le due manopole segnano
$-0{,}1$ e $0$.

Anche il bias scende di $0{,}1$, da $0$ a $-0{,}1$. Il bias è una manopola
collegata a un indizio che vale sempre $1$, quindi parla tutte le mattine, e a
ogni correzione si sposta di una quantità pari al learning rate: in su se la
risposta era troppo bassa, in giù se era troppo alta (nel codice,
`b += eta * errore`).

Poi si ricomincia, e si ripassano più volte le stesse giornate: ogni passata
completa su tutte le giornate è un'epoca, le `epoche` del codice. Quante
giornate sbagliate servono prima che le manopole si fermino? Per rispondere,
torna al foglio a quadretti con i puntini. Se fra il gruppo del sì e quello del
no c'è un corridoio vuoto e dritto, prima o poi le manopole si fermano, e la
larghezza del corridoio dice entro quando. Ad esempio, giornate chiaramente da
ombrello o da pieno sole lasciano un corridoio largo, e bastano poche
correzioni. Due giornate quasi identiche che vogliono risposte opposte, invece,
lo restringono, e il numero massimo di correzioni cresce col quadrato di quanto
il corridoio si stringe: ogni volta che il corridoio si dimezza, le correzioni
che possono servire diventano quattro volte tante.

La larghezza che conta, però, è quella in proporzione al disegno, non quella in
centimetri. Se fotocopi il foglio ingrandendolo al doppio, il corridoio
raddoppia, ma raddoppiano anche le distanze dei puntini dall'angolo del foglio,
e il rapporto fra la larghezza del corridoio e quelle distanze resta lo stesso.

Nel conto entra anche l'indizio del bias, che vale sempre $1$ e sul foglio non
si vede. La fotocopia raddoppia le distanze e il corridoio, ma non quell’$1$:
per questo il numero di correzioni può cambiare, anche se sul foglio la
proporzione è la stessa.

Aggiungere mille giornate, invece, non aggiunge nemmeno una correzione a quelle
che possono servire, purché ognuna cada fra i puntini del proprio gruppo.

La macchina, però, non garantisce di trovare la retta più prudente. Si ferma
appena nessun puntino resta dalla parte sbagliata, e la retta può restare lì,
appiccicata a un puntino: in quel caso una giornata nuova, appena diversa,
finirebbe dal lato sbagliato. Cercare la retta che passa in mezzo al corridoio,
il più lontano possibile da tutti i puntini, è il compito delle
{doc}`macchine a vettori di supporto </MachineLearning/svm>`.

`````

`````{tab} Superiore

Sia $\eta > 0$ il learning rate. Per ogni esempio $(\mathbf{x}, y)$ si calcola
la predizione $\hat{y}$ e si aggiornano i pesi e il bias:

$$
w_i \leftarrow w_i + \eta\,(y - \hat{y})\,x_i, \qquad
b \leftarrow b + \eta\,(y - \hat{y}).
$$

Il fattore $(y-\hat{y})$ vale $0$ quando la predizione è corretta, e in quel
caso non c'è aggiornamento; altrimenti vale $+1$ o $-1$. In questo algoritmo
$\eta$ non influisce sulle decisioni. Partendo da $\mathbf{w}=\mathbf{0}$ e
$b=0$, infatti, ogni aggiornamento è proporzionale a $\eta$, quindi cambiarlo
riscala $\mathbf{w}$ e $b$ dello stesso fattore; la decisione dipende solo dal
segno di $\mathbf{w}^\top\mathbf{x}+b$, che un riscalamento positivo lascia
invariato.

Ad esempio, sulla porta AND l'addestramento con $\eta=1$ e quello con
$\eta=7{,}3$ danno lo stesso risultato: pesi $(2,\ 1)$ e bias $-3$ in unità di
$\eta$. Il riscalamento vale però solo in aritmetica esatta, e con $\eta=0{,}1$
su questo esempio non vale più. Il numero $0{,}1$ in binario ha uno sviluppo
periodico, e a un certo passo il totale sul caso $(1,0)$, che doveva valere zero
e far scattare una correzione, vale $-2{,}8\cdot 10^{-17}$. Il neurone risponde
$0$, non scatta nessuna correzione, e l'addestramento si arresta sulla retta
$2x_1 + x_2 - 2 = 0$, che passa per $(1,0)$ e separa le classi solo grazie
all'arrotondamento.

Per questo il codice chiama `addestra` con $\eta = 1$, valore con cui tutte le
operazioni restano sui numeri interi. Anche con questo valore la retta trovata,
$2x_1 + x_2 - 3 = 0$, passa per $(1,1)$, e la convenzione $g(0) = 1$ mette quel
punto dalla parte giusta. Il codice della porta AND prova anche gli altri due
valori del learning rate, e al termine dell'addestramento stampa i pesi e il bias
in unità di $\eta$ e il totale sul caso $(1,0)$; poi prova lo XOR. Il learning rate
diventerà una scelta che conta nella
{doc}`sezione sulla backpropagation </RetiNeurali/backpropagation>`, dove la
correzione dipenderà dal valore di $z$, e non più soltanto dal suo segno.

Veniamo al teorema di convergenza del percettrone: se i dati sono linearmente
separabili, l'algoritmo trova in un numero finito di passi un iperpiano che li
separa. Rosenblatt lo dimostra in *Principles of Neurodynamics* (1962)
{cite}`rosenblatt1962principles`. Nella forma che si deve a Novikoff
{cite}`novikoff1962convergence` il teorema dà un limite che non dipende dal
numero di esempi: partendo da $\mathbf{w}=\mathbf{0}$, il numero di correzioni è
al più $(R/\gamma)^2$.

Il limite si enuncia per un iperpiano che passa per l'origine, quindi con il
bias assorbito come nella {numref}`fig-neurone-con-retroazione`: a ogni esempio
si aggiunge una coordinata che vale sempre $1$, e il bias ne è il peso. In
questo spazio $R = \max_i \lVert\mathbf{x}^{(i)}\rVert$ è la norma massima degli
esempi, coordinata in più compresa, e
$\gamma = \min_i |\mathbf{w}^{*\top}\mathbf{x}^{(i)}|$ è il margine geometrico
del miglior separatore, cioè la distanza fra l'iperpiano e l'esempio più vicino.
Il vettore $\mathbf{w}^*$, normale a quell'iperpiano, ha norma $1$: senza questo
vincolo basterebbe raddoppiarlo per raddoppiare $\gamma$.

La dimostrazione si basa su due disuguaglianze. Scriviamo le etichette come
$t^{(i)} = 2y^{(i)} - 1 \in \{-1,+1\}$: la $k$-esima correzione aggiunge
$\eta\,t^{(i)}\mathbf{x}^{(i)}$ su un esempio con
$t^{(i)}\,\mathbf{w}_{k-1}^\top\mathbf{x}^{(i)} \le 0$. La prima disuguaglianza
riguarda la proiezione su $\mathbf{w}^*$: ogni correzione la fa salire di almeno
$\eta\gamma$, perché $t^{(i)}\,\mathbf{w}^{*\top}\mathbf{x}^{(i)} \ge \gamma$,
quindi $\mathbf{w}_k^\top\mathbf{w}^* \ge k\eta\gamma$. La seconda riguarda la
norma: ogni correzione fa crescere il quadrato della norma di al più
$\eta^2R^2$, perché il termine incrociato
$2\eta\,t^{(i)}\,\mathbf{w}_{k-1}^\top\mathbf{x}^{(i)}$ non è positivo, e quindi
$\lVert\mathbf{w}_k\rVert^2 \le k\eta^2R^2$. Per la disuguaglianza di
Cauchy-Schwarz
$k\eta\gamma \le \mathbf{w}_k^\top\mathbf{w}^* \le \lVert\mathbf{w}_k\rVert \le
\sqrt{k}\,\eta R$, da cui $k \le (R/\gamma)^2$. Il learning rate $\eta$ si
semplifica, e questa è un'altra conferma che qui non influisce sul risultato.

Nel limite non compaiono né il numero di esempi né la dimensione dello spazio:
conta soltanto il rapporto fra la distanza massima degli esempi dall'origine e
il margine. Per questo raddoppiare il dataset, se la distanza massima e il
margine restano gli stessi, non cambia il limite sul numero di correzioni. È lo
stesso rapporto fra raggio e margine che determinava la garanzia della
{doc}`strada larga </TeoriaApprendimento/rademacher-margine>`, qui applicato a
un'altra domanda: quante correzioni bastano. Il teorema, però, tace su un altro
aspetto: l'iperpiano trovato è uno qualunque fra quelli che separano, senza
alcuna garanzia di margine, che è invece ciò che cercano le {doc}`Support Vector
Machine </MachineLearning/svm>`.

In questa regola c'è già il germe dell'apprendimento moderno: è la discesa del
gradiente stocastica, un esempio alla volta, applicata al *criterio del
percettrone* $\mathcal{L}(\mathbf{w}) = \sum_i
\max\big(0,\,-t^{(i)}\,\mathbf{w}^\top\mathbf{x}^{(i)}\big)$, con $t^{(i)} =
2y^{(i)} - 1$ e il bias assorbito. Sugli esempi classificati correttamente il
termine è nullo e non produce alcuna correzione; su quelli classificati male il
suo gradiente è $-t^{(i)}\mathbf{x}^{(i)}$, e un passo di discesa con learning
rate $\eta$ coincide con la correzione di Rosenblatt.

Nel punto angoloso, dove $\mathbf{w}^\top\mathbf{x}^{(i)} = 0$, la regola
sceglie il sottogradiente imposto dalla convenzione $g(0) = 1$:
$-t^{(i)}\mathbf{x}^{(i)}$ se l'etichetta è $-1$, zero se è $+1$. È questa
scelta a far partire l'addestramento da $\mathbf{w} = \mathbf{0}$, dove il
criterio vale già zero, cioè il suo minimo. Il criterio ha dunque una soluzione
banale, il vettore nullo, e il separatore viene dalla dinamica dell'algoritmo,
non dal minimo. Se i dati sono separabili, la hinge, $\max\big(0,\,1 -
t^{(i)}\,\mathbf{w}^\top\mathbf{x}^{(i)}\big)$, esclude quella soluzione grazie
al suo margine.

`````

Scritta in NumPy, la libreria di calcolo della {doc}`sezione che porta il suo
nome </Python/numpy>`, la regola resta quasi identica a come l'abbiamo
descritta:

```python
import numpy as np

def gradino(z):
    return np.where(z >= 0, 1, 0)          # decisione binaria 0/1

def addestra(X, y, eta=0.1, epoche=10):
    w = np.zeros(X.shape[1])               # pesi iniziali a zero
    b = 0.0
    for _ in range(epoche):
        for xi, target in zip(X, y):
            # la chiocciola @ è la somma pesata: w1*x1 + w2*x2 + ...
            pred = gradino(w @ xi + b)
            errore = target - pred
            w += eta * errore * xi          # aggiorna i pesi
            b += eta * errore               # aggiorna il bias
    return w, b

# La porta logica AND (vale 1 solo se entrambi gli ingressi valgono 1):
# i suoi quattro casi si separano con una retta
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_and = np.array([0, 0, 0, 1])
w, b = addestra(X, y_and, eta=1.0)   # con 1 i conti sono interi, quindi esatti
print(gradino(X @ w + b))                   # ha imparato la AND

# altri due passi: pesi e bias in unità di eta, e il totale sul caso (1,0)
for eta in (7.3, 0.1):
    w_e, b_e = addestra(X, y_and, eta=eta)
    print(f"eta {eta}: pesi {w_e / eta}, bias {b_e / eta:.1f},",
          f"totale su (1,0) {w_e @ X[2] + b_e:.1e}")

# lo XOR: nessuna retta lo separa, e la regola gira in tondo
y_xor = np.array([0, 1, 1, 0])
for epoche in (10, 100):
    w_x, b_x = addestra(X, y_xor, epoche=epoche)
    print(f"XOR, {epoche} epoche: pesi {w_x}, bias {b_x:.1f},",
          f"uscita {gradino(X @ w_x + b_x)}")
```

```text
[0 0 0 1]
eta 7.3: pesi [2. 1.], bias -3.0, totale su (1,0) -7.3e+00
eta 0.1: pesi [2. 1.], bias -2.0, totale su (1,0) -2.8e-17
XOR, 10 epoche: pesi [-0.1  0. ], bias 0.0, uscita [1 1 0 0]
XOR, 100 epoche: pesi [-0.1  0. ], bias 0.0, uscita [1 1 0 0]
```

Con $\eta = 7{,}3$ l'addestramento termina dove terminava con $\eta = 1$, con
pesi $(2,1)$ e bias $-3$ in unità di $\eta$. Con $\eta = 0{,}1$ si ferma prima,
con bias $-2$. Il numero $0{,}1$, infatti, in binario ha uno sviluppo periodico,
e sul caso $(1,0)$ il totale, che doveva valere zero e far scattare una
correzione, vale $-2{,}8\cdot10^{-17}$: è il `-2.8e-17` della stampa, cioè
sedici zeri dopo la virgola e poi $28$, con il segno meno.

Di conseguenza il neurone risponde no, non scatta più nessuna correzione, e
l'addestramento si arresta lì: in aritmetica esatta il learning rate non
deciderebbe niente, mentre in macchina ogni tanto decide dove ci si ferma. Le
ultime due righe della stampa riguardano lo XOR, il caso in cui una retta che
separa le classi non esiste.

## Il muro dello XOR

*Perceptrons*, il libro di Minsky e Papert del 1969
{cite}`minsky1969perceptrons`, è ricordato per lo XOR, cioè per l'osservazione
che un neurone solo non riesce a calcolarlo. Lo XOR ("o esclusivo") vale $1$
quando i due ingressi sono diversi e $0$ quando sono uguali.
Quell'osservazione, però, non era di Minsky e Papert. Che un neurone solo
tracci una retta e nient'altro si sapeva da tempo, e già nel 1943, nel lavoro
di McCulloch e Pitts, un neurone solo bastava per le funzioni logiche più
semplici, come AND e OR, mentre per le altre i neuroni si collegavano fra loro.
Nel 1969 era materia da manuale.

```{figure} ../figures/xor-non-separabile.svg
:name: fig-xor-non-separabile
:alt: "Animazione: i quattro casi dello XOR agli angoli di un quadrato, con gli assi segnati 0 e 1. In terracotta i due casi che vogliono uscita 1, in teal i due che vogliono uscita 0. Una retta ruota su di essi e a ogni orientamento due punti restano dalla parte sbagliata e vengono cerchiati."
:width: 85%

La stessa retta della figura precedente, questa volta applicata ai quattro casi
dello XOR. Sugli assi ci sono i due ingressi, che valgono $0$ o $1$, e ogni
angolo del quadrato è uno dei quattro casi. Come nella figura precedente, il
terracotta indica la classe con uscita $1$. A ogni inclinazione mostrata la
retta lascia due punti dalla parte sbagliata; spostandola se ne può recuperare
uno, mai tutti e due.
```

Rispetto alla {numref}`fig-percettrone-impara` la differenza è netta: là la
retta trovava un'inclinazione che separa le classi, qui non la trova mai. La
{numref}`fig-xor-non-separabile` non è una dimostrazione, perché mostra alcune
inclinazioni e non tutte quelle possibili; rende però evidente da dove viene
l'ostacolo, cioè dal fatto che le due classi occupano angoli opposti del
quadrato.

`````{tab} Elementare

Sul foglio a quadretti i quattro casi dello XOR sono gli angoli di un quadrato
di lato $1$, e i due che vogliono uscita $1$, $(0,1)$ e $(1,0)$, stanno in
angoli opposti. Che nessuna retta li separi dagli altri due si verifica con
pochi conti, guardando di che cosa è fatto il totale di ciascun caso.

Il totale del caso $(1,1)$ contiene i due pesi più il bias. I totali di $(1,0)$
e di $(0,1)$, i due casi misti con un ingresso acceso e uno spento, contengono
un peso ciascuno, più il bias: sommati, contengono tutti e due i pesi, come il
caso $(1,1)$, ma il bias due volte. Il totale di $(0,0)$, con i due ingressi
spenti, è il bias da solo, e se lo si toglie dalla somma il bias resta una volta
sola. Ne segue che il totale di $(1,1)$ è uguale alla somma dei totali dei due
casi misti meno il totale di $(0,0)$.

Ora guarda i segni. I due casi misti vogliono uscita uno, e i loro totali
devono arrivare almeno a zero; il caso con i due ingressi spenti vuole uscita
zero, e il suo totale sta sotto lo zero. Togliere un numero negativo equivale ad
aggiungerne uno positivo, quindi il totale del caso con i due ingressi accesi
finisce per forza sopra lo zero, e il neurone dice $1$ dove doveva dire $0$. Un
singolo percettrone, sullo XOR, è condannato a sbagliare almeno un caso.

Adesso lascia provare la macchina con la regola delle correzioni: a ogni caso
sbagliato la retta si sposta un po’. Dopo due epoche [le quattro correzioni di
ogni epoca si annullano fra loro, e alla fine la retta è tornata
dov'era]{.pt-matita}. L'epoca successiva è identica, e così quella dopo ancora.

Vista da fuori, la macchina sembra rotta e ferma: dà sempre le stesse quattro
risposte e sbaglia sempre gli stessi casi, alla decima epoca come alla
centesima. Dentro, invece, si muove a ogni esempio, e gira in tondo. I pesi
intanto non crescono verso numeri enormi, ma restano piccoli come all'inizio:
la macchina non esplode e non si arrende, e continua a sbagliare con calma.

`````

`````{tab} Superiore

Lo XOR non è linearmente separabile: non esiste alcun $(\mathbf{w}, b)$ tale che
$g(\mathbf{w}^\top\mathbf{x}+b)$ riproduca la tabella. Per dimostrarlo si
scrivono le disuguaglianze che i quattro casi impongono: $b<0$ da $(0,0)$,
$w_2+b\ge0$ da $(0,1)$, $w_1+b\ge0$ da $(1,0)$ e $w_1+w_2+b<0$ da $(1,1)$.
Sommando la seconda e la terza si ottiene $w_1+w_2+b\ge -b>0$, in
contraddizione con la quarta. Ne segue che le classi $\{(0,0),(1,1)\}$ e
$\{(0,1),(1,0)\}$ non sono separabili da un iperpiano in $\mathbb{R}^2$. Si
tratta di un limite di *capacità* del modello, e non di un difetto
dell'ottimizzatore.

Eseguendo `addestra` su `y_xor = np.array([0, 1, 1, 0])` si vede che
l'algoritmo non converge, come era prevedibile, ma non diverge né si muove
in modo disordinato. Nelle prime due epoche sbaglia tre esempi su quattro;
dalla terza in poi li sbaglia tutti, ciascuno produce una correzione, e [le
quattro correzioni si annullano fra loro: alla fine di ogni epoca i parametri
sono tornati dov'erano]{.pt-matita} ($\mathbf{w} = (-0{,}1,\ 0)$, $b = 0$).
L'uscita stampata è `[1 1 0 0]` alla decima epoca come alla centesima.

Per vedere da dove nasce il ciclo, seguiamo a mano le quattro correzioni di
un'epoca, partendo da $\mathbf{w} = (-0{,}1,\ 0)$ e $b = 0$. Il primo esempio,
$(0,0)$, riceve $1$ e doveva ricevere $0$: la correzione tocca solo il bias,
perché ogni peso si muove in proporzione al proprio ingresso e qui gli ingressi
valgono zero. Così $b$ scende a $-0{,}1$. Il secondo, $(0,1)$, e il terzo,
$(1,0)$, ricevono $0$ e dovevano ricevere $1$: ciascuno alza di $0{,}1$ il peso
del proprio ingresso acceso, e ciascuno rialza anche il bias. Il quarto,
$(1,1)$, riceve $1$ e doveva ricevere $0$: riabbassa entrambi i pesi e riporta
il bias dov'era.


Alla fine dell'epoca si è tornati al punto di partenza: vista dall'esterno, la
risposta è immobile e sbagliata (due casi su quattro), mentre all'interno i
parametri percorrono un ciclo. Il fenomeno è descritto dal *perceptron cycling
theorem*, enunciato nello stesso *Perceptrons* e dimostrato in modo completo da
Block e Levin {cite}`block1970boundedness`: su dati non separabili il teorema
garantisce almeno che i pesi restino limitati.

`````

### Che cosa dimostra davvero *Perceptrons*

Del libro è rimasto nella memoria lo XOR, ma il suo risultato principale è un
altro.

`````{tab} Elementare

Nel libro di Minsky e Papert la parola «percettrone» indica una macchina più
generale del neurone visto finora, e chi lo dimentica legge i loro risultati
come se parlassero d'altro.

Una squadra di ispettori esamina una fotografia: sono le scatolette del Mark I,
ognuna collegata a un pugno di fotocellule. Ciascun ispettore può guardare solo
qualche punto dell'immagine e risponde sì o no; poi un capo raccoglie le
risposte, dà a ognuna un peso, le somma e decide. Il neurone visto finora è il
caso più semplice di questa macchina, quello in cui ogni ispettore guarda un
punto solo. I teoremi riguardano quanti punti deve guardare insieme l'ispettore
che ne guarda di più: quel numero si chiama **ordine**, e misura quanto il
problema si lascia dividere in parti piccole.

C'è un compito in cui questa macchina va malissimo: dire se i punti accesi sono
in numero pari o dispari, problema che i matematici chiamano **parità**. Qui non
basta che ogni ispettore guardi la propria zona, perché accendere o spegnere un
punto qualunque, in un angolo qualunque, ribalta la risposta.

Si potrebbe obiettare: e se ogni ispettore dicesse «nella mia zona gli accesi
sono pari», lasciando al capo il compito di mettere insieme le risposte? Non
funziona, perché il capo non ragiona: sa soltanto sommare le risposte con dei
pesi e confrontare il totale con una soglia. Per conoscere la parità
dell'immagine intera, il capo dovrebbe contare quante zone hanno risposto
«dispari» e dire se sono in numero pari o dispari; ma questo è di nuovo un
problema di parità, lo stesso di partenza, e una somma pesata non lo risolve.
Un teorema di Minsky e Papert dimostra che nessun'altra divisione del lavoro
funziona: almeno un ispettore deve guardare l'immagine intera in un colpo solo.
L'ordine è allora grande quanto l'immagine, e il lavoro non si divide più in
parti piccole.

Un altro compito difficile è dire se una figura disegnata è tutta d'un pezzo o
spezzata in due: più la figura è grande, più punti bisogna guardare insieme.

Lo XOR è il caso più piccolo della parità, quello con due punti soli. Puoi
verificarlo: con nessun punto acceso gli accesi sono zero, che è pari, e la
risposta è no; con un punto acceso solo sono uno, dispari, e la risposta è sì;
con tutti e due accesi sono due, di nuovo pari, e la risposta è di nuovo no. È
la tabella dello XOR, ed è anche per questo che lo XOR è rimasto nella
memoria di tutti: si disegna su un foglio in un secondo.

La conclusione vera, però, riguarda tutta la famiglia della parità, e non
soltanto lo XOR: [mettere insieme la risposta a partire da ispettori che
guardano ciascuno il proprio pezzetto funziona sui casi piccoli e diventa
impraticabile appena il problema cresce]{.pt-matita}. Questo difetto è
peggiore di quello della retta, perché non si vede finché non si prova a
ingrandire il problema.

`````

`````{tab} Superiore

In *Perceptrons* il termine «percettrone» indica una macchina più generale del
neurone considerato finora: una somma pesata di **predicati** qualsiasi,
ciascuno dei quali però dipende soltanto da una piccola parte dell'immagine in
ingresso. Le unità intermedie del Mark I, collegate a caso a poche fotocellule,
sono predicati di questo tipo. Il massimo numero di punti da cui dipende un
predicato si chiama **ordine**, ed è l'oggetto dei teoremi. Il più celebre
afferma che per calcolare la parità di $n$ bit (rispondere alla domanda "quanti
sono accesi, pari o dispari?") serve ordine $n$: qualche predicato deve
dipendere da tutti gli ingressi insieme, e nessuna combinazione di predicati di
ordine minore di $n$ basta. Un altro afferma che, per decidere se una figura
disegnata è connessa (tutta d'un pezzo), il numero di punti da considerare
insieme cresce con la figura. Lo XOR è la parità a due bit: il caso più piccolo
di questa famiglia, in cui l'ordine richiesto cresce con il numero di bit. [Il
risultato riguarda la scalabilità di questo modo di costruire
le caratteristiche, e non il limite di una retta]{.pt-matita}.

`````

Sulle reti a più strati, cioè sul punto per cui il libro è stato usato come una
condanna, *Perceptrons* non dimostra nessun teorema paragonabile a quelli
appena visti, e lo dichiara. Osserva che i limiti restano quando il numero di
strati è fissato e ogni unità riceve soltanto pochi ingressi; per il caso
generale esprime il "giudizio intuitivo" che l'estensione al multistrato sia
sterile, e chiede esplicitamente che qualcuno lo confermi o lo smentisca. Si
tratta di una congettura, cioè di un'ipotesi avanzata senza dimostrarla, che le
reti a più strati di oggi smentiscono; gli autori la presentavano come tale, ma
per vent'anni è stata letta come se fosse un teorema.

La {numref}`fig-inverni-ai` riassume la vicenda, dal 1958 al 1980.

```{figure} ../figures/perceptron-primo-inverno-ai.svg
:name: fig-inverni-ai
:alt: "In alto lo schema del neurone artificiale di Rosenblatt, con i tre ingressi pesati, il sommatore, la soglia e l'uscita 0 o 1. Sotto, una linea del tempo dal 1958 al 1980 con cinque tappe: il percettrone nel 1958, il Mark I nel 1960, il libro Perceptrons nel 1969, il rapporto Lighthill nel 1973, e il disgelo attorno al 1980; una banda colorata copre il primo inverno dell'AI, fra il 1974 e il 1980."
:width: 100%

In alto il neurone di Rosenblatt; sotto, vent'anni di storia in cinque tappe,
dal percettrone del 1958 al disgelo attorno al 1980, con il rapporto Lighthill
del 1973 in mezzo. La banda colorata è il primo inverno dell'AI.
```

Seguirono anni difficili, che oggi si chiamano il primo inverno dell'AI: i
finanziamenti calarono in tutto il campo, e quelli per le reti neurali quasi si
azzerarono. *Perceptrons*, però, non fu la causa dei tagli veri: quelli alle
reti neurali erano cominciati prima del libro, nella seconda metà degli anni
Sessanta, e quelli all'intero campo arrivarono più tardi. Nel Regno Unito la
causa fu il **rapporto Lighthill** del 1973, una stroncatura commissionata
dallo Science Research Council che riguardava l'intelligenza artificiale nel
suo insieme, e non soltanto le reti neurali. Negli Stati Uniti, negli stessi
anni, la DARPA, che finanziava gran parte della ricerca sull'intelligenza
artificiale, tagliò quella che non avesse uno scopo militare diretto.

I teoremi erano corretti e di portata limitata, perché riguardavano macchine
con un solo strato di pesi regolabili; il pubblico però ne ricavò che le reti
neurali non funzionavano, e servì quasi un ventennio per rimediare. Già negli
anni Sessanta i fondi andavano in gran parte all'altro modo di fare
intelligenza artificiale, quello dei programmi con regole scritte a mano
(l’**AI simbolica**), e quella conclusione servì a giustificare la scelta
{cite}`olazaran1996sociological`. Gli stessi autori, però, già nel 1969
indicavano il punto debole delle reti a più strati: nessuno aveva un metodo
garantito per correggere i neuroni intermedi.

## Oltre la linea: strati nascosti e non linearità

Se un neurone traccia una sola retta, si possono usare più neuroni. Un primo
strato di neuroni traccia più rette insieme: è uno strato nascosto, che lavora
fra l'ingresso e l'uscita. Un secondo strato lavora poi sulle risposte del
primo, e il confine che ne risulta non è più una retta sola. Questo basta per
risolvere lo XOR.

C'è però una condizione: fra uno strato e l'altro deve avvenire un'operazione
diversa dal moltiplicare e dal sommare. Altrimenti cento strati equivarrebbero
a uno solo, capace di tracciare soltanto una retta, e lo XOR resterebbe fuori
portata. L'operazione da inserire fra gli strati si chiama **non linearità**, ed
è svolta da funzioni come la ReLU o la sigmoide. Le non linearità, insieme al
percettrone multistrato (MLP) e all'algoritmo che lo addestra (la
*backpropagation*), sono il tema delle sezioni {doc}`sulle funzioni di
attivazione </RetiNeurali/funzioni-attivazione>` e {doc}`sulla backpropagation
</RetiNeurali/backpropagation>`.

La {numref}`fig-xor-si-piega` mostra lo XOR risolto con l'idea su cui si regge
tutto il deep learning.

I due neuroni del primo strato tracciano due rette parallele, che delimitano una
fascia. Dentro la fascia stanno i due casi che vogliono risposta $1$; fuori, uno
da una parte e uno dall'altra, i due che vogliono risposta $0$.

Questi due neuroni non usano la funzione a gradino, ma la ReLU, che lascia
passare il totale quando è positivo e restituisce zero quando è negativo: la
loro risposta dice «quanto», e non solo «sì o no». I due neuroni
calcolano $h_1 = \mathrm{ReLU}(x_1 + x_2 - 0{,}5)$ e
$h_2 = \mathrm{ReLU}(-x_1 - x_2 + 1{,}5)$, e sui quattro casi danno questi
valori:

| ingresso | risposta voluta | $h_1$ | $h_2$ |
|---|---|---|---|
| $(0,0)$ | $0$ | $0$ | $1{,}5$ |
| $(0,1)$ | $1$ | $0{,}5$ | $0{,}5$ |
| $(1,0)$ | $1$ | $0{,}5$ | $0{,}5$ |
| $(1,1)$ | $0$ | $1{,}5$ | $0$ |

Si noti che nelle ultime due colonne i due casi con risposta $1$ danno la
stessa identica coppia, $(0{,}5;\ 0{,}5)$: erano due punti diversi e adesso
sono lo stesso punto. I due casi con risposta $0$ danno invece $(0;\ 1{,}5)$ e
$(1{,}5;\ 0)$, cioè due punti lontani e da parti opposte. Se ora si disegnano i
tre punti su un piano nuovo, con $h_1$ in orizzontale e $h_2$ in verticale, una
retta sola basta a separarli, e a tracciarla è il neurone di uscita. [Il primo
strato non ha risolto il problema: lo ha spostato in un posto dove era
facile]{.pt-matita}, come fanno gli strati nascosti in ogni rete.

```{figure} ../figures/xor-si-piega.svg
:name: fig-xor-si-piega
:alt: "Due pannelli affiancati. A sinistra i quattro casi dello XOR agli angoli del quadrato unitario, in terracotta i due con uscita 1 e in teal i due con uscita 0, tagliati da due rette parallele, i due neuroni nascosti, che lasciano in mezzo una fascia con i soli punti terracotta. A destra gli stessi quattro punti si spostano nelle coordinate calcolate da quei neuroni: i due terracotta finiscono esattamente nello stesso posto e i due teal ai lati opposti, e a quel punto una sola retta li separa."
:width: 95%

Il seguito della {numref}`fig-xor-non-separabile`: lo XOR risolto. A sinistra
il piano di partenza, dove il primo strato è formato da due neuroni, quindi da
due rette invece di una, e la fascia fra le due rette contiene i due casi con
uscita $1$. A destra gli stessi quattro punti ridisegnati nelle coordinate
$(h_1, h_2)$ calcolate da quei due neuroni: i due casi con uscita $1$ sono
finiti nello stesso posto, i due con uscita $0$ ai lati opposti, e lì il
neurone di uscita li separa con una retta sola. I due neuroni nascosti sono
scelti a mano, e le loro formule si leggono in fondo alla figura. La discesa
del gradiente, il metodo di regolazione automatica descritto nella sezione
sulla backpropagation, trova invece i pesi del neurone di uscita. Quel metodo
non può usare la funzione a gradino, quindi ad addestrarsi è un neurone con
un'uscita continua, che passa gradualmente da zero a uno invece di saltare; il
gradino torna solo alla fine, per leggere il risultato. Applicata ai quattro
ingressi, la rete risponde $0, 1, 1, 0$, cioè la tabella dello XOR.
```

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un neurone artificiale è un semplice calcolo aritmetico: dà a ogni indizio
  in ingresso un peso, somma i risultati, aggiunge la propria indole di
  partenza (il bias) e passa il totale a un interruttore che risponde sì o no.
- Il percettrone impara sbagliando: quando indovina non tocca niente, quando
  dice "no" e doveva dire "sì" alza i pesi, e viceversa. Ogni peso si sposta in
  proporzione a quanto valeva il suo ingresso in quell'esempio: si corregge chi
  ha parlato più forte. Gli esempi si ripassano tutti, più volte.
- Un neurone solo sa tracciare una retta fra le due classi, perché somma e
  confronta con una soglia: i casi in cui il totale è uguale alla soglia stanno
  tutti su una retta. Se una retta che separa le classi esiste, il neurone la
  trova, ma è una qualunque fra quelle possibili e può restare appiccicata a un
  puntino. Sullo XOR quella retta non esiste, perché i casi da separare stanno
  negli angoli opposti del quadrato: allora la macchina non si ferma e non
  esplode, ma gira in tondo, sbagliando sempre gli stessi casi.
- Per piegare la frontiera servono più neuroni impilati in strati e, fra
  uno strato e l'altro, un passaggio diverso dal moltiplicare e dal sommare: è
  il ponte verso le reti neurali profonde.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un neurone artificiale calcola una somma pesata degli ingressi più un
  bias, $\mathbf{w}^\top\mathbf{x}+b$, e la fa passare in una funzione di
  attivazione.
- Il percettrone corregge i pesi solo quando sbaglia, in proporzione
  all'ingresso: $w_i \leftarrow w_i + \eta\,(y-\hat{y})\,x_i$, dove con il
  gradino l'errore $y-\hat{y}$ vale sempre $0$, $+1$ o $-1$. Se i dati sono
  separabili e si parte da $\mathbf{w}=\mathbf{0}$ con il bias assorbito,
  converge in al più $(R/\gamma)^2$ correzioni, un limite che non dipende dal
  numero di esempi ma dal rapporto fra la norma massima e il margine;
  l'iperpiano che trova però è uno qualunque fra quelli che separano, senza
  garanzia di margine. Se i dati non sono separabili, i pesi restano comunque
  limitati.
- Un solo neurone è un classificatore lineare: separa lo spazio con un
  iperpiano e fallisce su problemi non separabili come lo XOR. Ciò che
  *Perceptrons* dimostra, però, riguarda l’ordine dei predicati (la parità su
  $n$ bit lo richiede pari a $n$); sul multistrato il libro avanza una
  congettura, e lo dichiara.
- Per superare quel limite servono strati nascosti e non linearità: è il ponte
  verso le reti neurali profonde.
```

`````
