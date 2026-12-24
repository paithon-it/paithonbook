---
titolo_ricerca: "Catene di Markov: distribuzione stazionaria e PageRank"
descrizione: "Come funzionano le catene di Markov: la matrice di transizione, la
  distribuzione stazionaria, la velocità di convergenza e l'esempio di
  PageRank."
---
# Catene di Markov: la matrice che si applica per sempre

Per mescolare bene un mazzo di cinquantadue carte servono sette mescolate. Lo
dimostra un risultato di matematica pura, al quale nel gennaio del 1990 il
*New York Times* dedicò un articolo. Dave Bayer e Persi Diaconis avevano
studiato il **mescolamento a intreccio** (*riffle shuffle*) dei croupier, che
dividono il mazzo in due parti e lasciano ricadere le carte dell'una fra quelle
dell'altra. Per stabilire quanto un mazzo è mescolato, confrontavano due
distribuzioni: la probabilità di ciascun ordine delle carte dopo un certo
numero di mescolate, e quella di un mazzo in ordine casuale, in cui tutti gli
ordini sono ugualmente probabili.

La distanza fra le due distribuzioni, misurata in **variazione totale**, ha un
andamento inatteso. Fino a quattro mescolate resta praticamente uguale a uno,
il suo valore massimo: chi conosce la procedura, in altri termini, riconosce
quasi sempre che un mazzo così mescolato non è casuale. Alla settima mescolata
la distanza scende per la prima volta sotto la metà, e da lì in poi si dimezza
a ogni mescolata {cite}`bayer1992trailing`. Il passaggio dal mazzo ancora
riconoscibile a quello indistinguibile da uno casuale, quindi, non è graduale:
avviene attraverso una soglia, che cade fra la quinta e la settima mescolata.

Il risultato riguarda un mazzo di carte, ma il problema ha la struttura di una
catena di Markov. Lo stato del sistema è l'ordine delle carte; la mescolata è
una regola, in parte casuale, che porta da uno stato al successivo; e la
domanda «dopo quante mescolate il mazzo non si distingue più da un mazzo
qualsiasi?» riguarda la velocità con cui la catena si avvicina all'equilibrio.
Per quasi tutte le catene questa velocità è governata dal secondo autovalore
della matrice che descrive la regola, ma il mazzo di carte è uno dei casi in
cui quel numero, da solo, non basta.

## Il patto: domani dipende solo da oggi

`````{tab} Elementare

Nel gioco dell'oca la casella in cui arriverai al prossimo turno dipende da due
cose soltanto: la casella su cui ti trovi adesso e il numero che esce dal dado.
Non conta come ci sei arrivato, né se il percorso è stato fortunato o
disastroso, né se hai già perso tre turni. Tutta la tua storia è riassunta in
un solo dato, la casella.

Questo patto fra presente e futuro è la **proprietà di Markov**, e i sistemi
che lo rispettano si chiamano **catene di Markov**. È una restrizione forte, ed
è proprio questa a rendere le catene utili: un sistema che ricorda tutto il
proprio passato è impossibile da studiare, mentre uno che ricorda soltanto dove
si trova si può trattare con l'algebra lineare.

Se il gioco avesse una regola come «chi è già finito in prigione una volta, la
seconda volta esce subito», il patto sarebbe rotto, perché la casella da sola
non basterebbe più a decidere il futuro. Il rimedio è ridefinire lo stato del
sistema, cioè il dato che riassume tutta la storia. Invece della sola casella
si prende la coppia (casella, sei già stato in prigione?), e il patto torna
valido, con il doppio degli stati. È un accorgimento che si usa di continuo, e
vale in generale: [quasi ogni sistema diventa una catena di Markov se si
allarga la definizione di stato, ma il numero degli stati si
moltiplica]{.pt-matita}.

Descritte le regole, ci si chiede dove si finisce. La domanda non riguarda la
casella in cui cadrai tu stasera, che dipende dai dadi, ma il modo in cui i
giocatori si distribuiscono sulle caselle dopo molti turni. All'inizio stanno
tutti sulla casella di partenza, e ogni turno cambia la distribuzione.

Nei calcoli la distribuzione è un vettore: una lista di numeri, uno per
casella, ciascuno uguale alla frazione di giocatori su quella casella. Le
regole del gioco stanno in una tabella di numeri, la **matrice di
transizione**, che ha una colonna per ogni casella di partenza, con le
probabilità di arrivare da lì in ciascuna casella. Un turno di gioco
corrisponde a moltiplicare la tabella per la lista. In concreto, per ogni
casella d'arrivo si prende ciascuna casella di partenza e si moltiplica la
frazione di giocatori che vi si trova per la probabilità di passare da lì alla
casella d'arrivo. La somma dei prodotti è la nuova frazione di giocatori su
quella casella.

`````

`````{tab} Superiore

Sia $\{S_t\}_{t\ge 0}$ un processo stocastico a valori in un insieme finito
$\{1,\dots,n\}$. Il processo si dice **catena di Markov** se

$$
\Pr[S_{t+1} = i \mid S_t = j, S_{t-1}, \dots, S_0]
= \Pr[S_{t+1} = i \mid S_t = j] \;=\; P_{ij},
$$

cioè se, noto il presente, il futuro è condizionatamente indipendente dal
passato. I numeri $P_{ij}$ formano la **matrice di transizione**
$\mathbf{P}\in\mathbb{R}^{n\times n}$.

Fra le due convenzioni in uso scegliamo $\mathbf{P}$
**stocastica per colonne**: $P_{ij}$ è la probabilità di andare in $i$
partendo da $j$, quindi ogni colonna è una distribuzione di probabilità e ha
somma $1$. Con questa scelta la distribuzione di probabilità sugli stati è, a
ogni istante, un vettore colonna $\mathbf{x}_t\in\mathbb{R}^n$, e l'evoluzione
si ottiene moltiplicando il vettore a sinistra per la matrice di transizione:

$$
\mathbf{x}_{t+1} = \mathbf{P}\,\mathbf{x}_t,
\qquad\text{quindi}\qquad
\mathbf{x}_t = \mathbf{P}^t\,\mathbf{x}_0 .
$$

Molti testi di probabilità adottano la convenzione trasposta, con righe
stocastiche e vettori riga, $\boldsymbol{\pi}_{t+1} = \boldsymbol{\pi}_t
\mathbf{P}$. Per questo, quando si confronta una formula con la sua fonte,
conviene controllare se a sommare a uno sono le righe o le colonne.

[L'ipotesi di Markov è meno restrittiva di quanto sembri]{.pt-matita}, perché
lo stato si può allargare. Un processo che dipende dagli ultimi $k$ istanti
diventa markoviano se si prende come stato la $k$-upla degli ultimi $k$ valori,
e gli stati diventano $n^k$. Su questa costruzione si basano i modelli
linguistici detti $n$-gram, che condizionano ogni parola alle $k$ precedenti
(dove $n=k+1$ conta le parole della finestra e non gli stati). Con la stessa
costruzione, un problema di decisione in cui conta la storia recente si riporta
a un processo decisionale di Markov.

`````

## Dove si finisce: un autovettore di autovalore uno

```{figure} ../figures/catena-si-assesta.svg
:name: fig-catena-si-assesta
:alt: "Quattro colonne, una per pagina del web in miniatura, alte quanto la probabilità di trovarsi su quella pagina. Si parte da quattro colonne uguali, alte 0,25 ciascuna; dopo un passo la colonna C scavalca il proprio bersaglio salendo a 0,463 e la B scende sotto il suo a 0,144; nei passi successivi A, B e C continuano a passare sopra e sotto il proprio bersaglio oscillando sempre meno, mentre D, che nessuno linka, è già arrivata al suo dopo un passo solo e non si muove più. Le quattro si assestano sulla distribuzione stazionaria 0,380, 0,199, 0,384, 0,038, marcata da una riga tratteggiata sopra ciascuna colonna."
:width: 92%

La distribuzione $\mathbf{x}_t$ su quattro pagine del web, partendo da quattro
valori uguali; è la catena del PageRank, costruita nel paragrafo «Il web come
catena: PageRank». Le colonne sono le probabilità di trovarsi su ciascuna
pagina, le righe tratteggiate i valori della distribuzione stazionaria. Le
colonne A, B e C oscillano intorno al proprio valore con scarti sempre più
piccoli; la colonna D, che nessuna pagina linka, lo raggiunge già dopo un passo
e da allora non cambia più.
```

`````{tab} Elementare

Applicata una volta, la regola cambia la distribuzione; applicata di nuovo, la
cambia ancora, ma di meno. Continuando così si arriva quasi sempre a una
distribuzione che la regola lascia com'è: da quel momento, applicarla altre
volte non cambia più niente. Questa distribuzione si chiama **stazionaria**, e
nella {numref}`fig-catena-si-assesta` è la riga tratteggiata verso cui le
colonne si assestano.

La figura mostra la fotografia d'insieme, che a un certo punto smette di
cambiare. I singoli giocatori, invece, continuano a cambiare casella a ogni
turno, e la fotografia resta ferma perché in ogni casella la frazione di
giocatori che entra è uguale a quella che esce.

La distribuzione stazionaria, però, si può trovare anche senza aspettare, con
un calcolo. [Cercare una distribuzione che la regola lascia identica a sé
stessa equivale a cercare una direzione che la matrice non devia, cioè un
autovettore con fattore di allungamento uguale a uno]{.pt-matita}. Gli
autovettori sono le venature della matrice, e qui conta la venatura lungo la
quale la matrice non allunga e non accorcia: una volta arrivata su questa
venatura, la distribuzione non se ne allontana più.

`````

`````{tab} Superiore

Una distribuzione $\boldsymbol{\pi}\in\mathbb{R}^n$, con $\pi_i\ge 0$ e
$\sum_i\pi_i=1$, si dice **stazionaria** se

$$
\mathbf{P}\,\boldsymbol{\pi} = \boldsymbol{\pi} ,
$$

[e in tal caso è un autovettore di $\mathbf{P}$ relativo all'autovalore
$1$]{.pt-matita}. L'autovalore $1$ esiste sempre. Le colonne di $\mathbf{P}$
hanno somma $1$, quindi $\mathbf{1}^\top\mathbf{P} = \mathbf{1}^\top$: il
vettore $\mathbf{1}$ è un autovettore sinistro con autovalore $1$. Poiché
$\mathbf{P}$ e $\mathbf{P}^\top$ hanno lo stesso spettro, esiste anche un
autovettore destro con lo stesso autovalore.

Osserviamo però che questo ragionamento non garantisce che l'autovettore destro
si possa scegliere a componenti non negative, e quindi normalizzare in modo da
ottenere una distribuzione. Lo garantisce la parte del teorema di
Perron-Frobenius che vale per ogni matrice a entrate non negative; senza di
essa, l'autovettore potrebbe avere componenti di segno diverso.

Inoltre ogni autovalore soddisfa $|\lambda|\le 1$. Per dimostrarlo serve un
argomento valido per vettori qualsiasi, perché un autovettore non è
necessariamente una distribuzione. Una matrice stocastica non allunga la norma
$\ell_1$ di nessun vettore, dato che
$\sum_i \big|\sum_j P_{ij} x_j\big| \le \sum_j |x_j| \sum_i P_{ij} = \sum_j |x_j|$,
mentre un autovettore con $|\lambda|>1$ la allungherebbe. Lo spettro sta quindi
nel disco unitario, con almeno un punto sul bordo.

La distribuzione stazionaria si calcola in tre modi, tutti usati nella pratica:

- con la decomposizione spettrale: si prende l'autovettore di autovalore $1$ e
  lo si normalizza in modo che la somma delle componenti sia uno;
- con il sistema lineare $(\mathbf{P}-\mathbf{I})\boldsymbol{\pi}=\mathbf{0}$ e
  il vincolo $\mathbf{1}^\top\boldsymbol{\pi}=1$: il sistema da solo è
  indeterminato, e la normalizzazione lo rende determinato quando la
  stazionaria è unica; si risolve come nella
  {doc}`sezione sui sistemi lineari </Matematica/sistemi-lineari>`;
- con l'iterazione della potenza, che applica $\mathbf{P}$ ripetutamente a una
  distribuzione qualsiasi. È il metodo usato sulle matrici enormi, per le
  quali una fattorizzazione è impraticabile, mentre il prodotto per una matrice
  sparsa richiede poche operazioni.

L'equilibrio è dinamico: la catena continua a saltare da uno stato all'altro,
ma per ogni stato il flusso di probabilità entrante uguaglia quello uscente.
Una condizione più forte, il **bilancio dettagliato** (*detailed balance*)
$P_{ij}\pi_j = P_{ji}\pi_i$, richiede che i due flussi si uguaglino per ogni
coppia di stati. La condizione è sufficiente per la stazionarietà, come si vede
sommando su $j$: $\sum_j P_{ij}\pi_j=\pi_i\sum_j P_{ji}=\pi_i$. Non è
necessaria, ma è comoda: per costruire una catena con una distribuzione
stazionaria assegnata basta imporre una condizione locale fra coppie di stati,
senza risolvere alcun sistema. Su questa proprietà si basano i campionatori
usati nelle {doc}`macchine di Boltzmann </ModelliEnergia/boltzmann>`.

Una catena che soddisfa il bilancio dettagliato si dice **reversibile**, e ha
una proprietà spettrale: posto
$\mathbf{D}=\operatorname{diag}(\boldsymbol{\pi})$, con $\pi_i>0$, la matrice
$\mathbf{D}^{-1/2}\mathbf{P}\mathbf{D}^{1/2}$ è simmetrica, e quindi gli
autovalori di $\mathbf{P}$, che sono gli stessi, sono tutti reali. Ne segue che
la catena del PageRank, i cui autovalori sono in parte complessi e producono
una rotazione, non è reversibile.

`````

## Quando la distribuzione stazionaria è una sola

Per una catena finita una distribuzione stazionaria esiste sempre, ed è unica
se la catena è **irriducibile** (da ogni stato si può arrivare a ogni altro).
Se la catena è anche **aperiodica** (non ha un ritmo fisso), la
distribuzione al tempo $t$ converge alla stazionaria da qualunque partenza. Le
due condizioni si capiscono meglio osservando che cosa succede quando mancano.

`````{tab} Elementare

La prima condizione è che da ogni stato si possa arrivare a ogni altro. Se il
tabellone è diviso in due zone senza passaggi fra loro, chi parte nella prima
zona ci resta per sempre, e le distribuzioni di equilibrio sono almeno due, una
per zona. La domanda «dove finisce il sistema?» non ha allora una risposta
sola, perché la risposta dipende da dove il sistema è partito. È il caso di un
web fatto di due gruppi di pagine che non si citano a vicenda, una situazione
più comune di quanto si creda.

La seconda condizione è che non ci sia un ritmo fisso. Prendi due stanze
collegate da una porta girevole che a ogni passo obbliga a cambiare stanza. Se
parti dalla prima, sarai nella seconda a ogni turno dispari e nella prima a
ogni turno pari, per sempre. La distribuzione oscilla fra due valori e non si
assesta mai, anche se sul lungo periodo passi metà del tempo in ciascuna
stanza.

Per rompere il ritmo e far convergere la distribuzione basta poco: una sola
possibilità di restare fermi, oppure due percorsi che riportano al punto di
partenza con lunghezze prive di divisori comuni, ad esempio uno di due passi e
uno di tre. Un solo percorso di ritorno di tre passi, invece, non basta: la
distribuzione passa ciclicamente per tre valori, come nella porta girevole
oscillava fra due.

[Quando valgono tutte e due le condizioni la garanzia è forte]{.pt-matita}:
esiste una sola distribuzione di equilibrio, e la catena converge a essa da
qualunque punto di partenza. Il ricordo dello stato iniziale si perde, e
l'equilibrio dipende soltanto dalla regola. Per questo un mazzo mescolato
abbastanza a lungo non conserva traccia dell'ordine che aveva all'inizio.

`````

`````{tab} Superiore

Una catena è **irriducibile** se per ogni coppia $(i,j)$ esiste $t$ con
$(\mathbf{P}^t)_{ij}>0$ (il grafo delle transizioni è fortemente connesso). È
**aperiodica** se, per ogni stato $i$, vale $1$ il massimo comun divisore dei
tempi $t\ge 1$ con $(\mathbf{P}^t)_{ii}>0$, quelli in cui un ritorno nello
stato di partenza è possibile.

**Teorema di Perron-Frobenius**, nella forma che serve qui: se $\mathbf{P}$ è
stocastica, irriducibile e aperiodica, allora l'autovalore $1$ è semplice,
tutti gli altri autovalori hanno modulo strettamente minore di $1$, e
l'autovettore associato si può scegliere a componenti tutte positive ed è
unico a meno della normalizzazione. Di conseguenza

$$
\lim_{t\to\infty}\mathbf{P}^t\mathbf{x}_0 = \boldsymbol{\pi}
\qquad\text{per ogni distribuzione iniziale } \mathbf{x}_0 .
$$

[Due controesempi mostrano che nessuna delle due ipotesi è
superflua]{.pt-matita}. Con $\mathbf{P}=\mathbf{I}$, il caso estremo di catena
riducibile, ogni distribuzione è stazionaria e l'unicità viene meno. Con
$\mathbf{P}=\begin{pmatrix}0&1\\1&0\end{pmatrix}$, irriducibile ma periodica di
periodo $2$, lo spettro è $\{1,-1\}$: la stazionaria $(\tfrac12,\tfrac12)$
esiste ed è unica, ma $\mathbf{P}^t\mathbf{x}_0$ oscilla e non converge, perché
anche l'autovalore $-1$ sta sul bordo del disco.

Per l'esistenza e l'unicità, senza la convergenza, basta un'ipotesi più debole.
L'irriducibilità da sola garantisce una stazionaria unica e strettamente
positiva, ed è anche l'ipotesi del **teorema ergodico**: qualunque sia la
partenza, $\frac1T\sum_{t<T} f(S_t)\to\sum_i\pi_i f(i)$ quasi certamente per
ogni funzione $f$ degli stati; in particolare, la frazione di tempo trascorsa
in $i$ tende a $\pi_i$. L'aperiodicità serve soltanto alla convergenza della
distribuzione al tempo $t$, non a quella delle medie temporali: la catena che
salta fra due stati ha le medie corrette anche se la sua distribuzione oscilla.
Un campionatore MCMC (*Markov chain Monte Carlo*), che stima un valore atteso
con la media lungo una sola traiettoria, si giustifica quindi con il teorema
ergodico, non con la convergenza di $\mathbf{P}^t\mathbf{x}_0$.

La catena *pigra* $\tfrac12(\mathbf{I}+\mathbf{P})$ si usa soprattutto nelle
dimostrazioni: sposta lo spettro nel disco di centro $\tfrac12$ e raggio
$\tfrac12$, che tocca il bordo solo in $1$, ma il gap spettrale può ridursi
fino alla metà.

`````

## Quanto ci si mette: il secondo autovalore

Sapere che la catena converge non basta: la regola si applica un numero finito
di volte, e bisogna sapere quante. Il modulo del secondo autovalore,
$|\lambda_2|$, dà la velocità asintotica con cui la catena si avvicina
all'equilibrio; il tempo di mescolamento misura invece quanti passi servono
perché la distanza dall'equilibrio scenda sotto una tolleranza fissata.

`````{tab} Elementare

A lungo andare, lo scarto fra la distribuzione attuale e quella di equilibrio
viene moltiplicato a ogni passo per la stessa frazione, almeno in media. È come
un libretto di risparmio al contrario, che ogni giorno perde la stessa
percentuale del saldo. Se ad esempio ogni passo dimezza lo scarto, dopo dieci
passi ne resta circa un millesimo, perché moltiplicando fra loro dieci fattori
un mezzo si ottiene uno su 1024. Il rapporto fra lo scarto di un passo e quello
del passo precedente può anche oscillare, e in quel caso a restare costante è
la media su molti passi: è questa media a dare la velocità della catena.

Quella frazione si legge nella matrice: è il secondo dei suoi fattori di
allungamento, il più grande dopo il fattore uno, che tiene ferma la
distribuzione di equilibrio. Se è piccolo l'equilibrio si raggiunge in fretta,
se è vicino a uno servono moltissimi passi. Poiché a ogni passo lo scarto viene
moltiplicato per quella frazione, il numero di passi non cresce in proporzione
alla precisione voluta: [ogni cifra decimale in più richiede sempre lo stesso
numero di passi aggiuntivi, quale che sia la cifra]{.pt-matita}. Nell'esempio
dello scarto che si dimezza, dieci passi danno circa tre cifre decimali e venti
passi circa sei.

Il mazzo di carte è un caso speciale. Anche lì, a lungo andare, lo scarto
viene moltiplicato a ogni passo per la stessa frazione; prima, però, il
passaggio dal mazzo mescolato male a quello mescolato bene non è graduale. Per
quattro o cinque mescolate lo scarto resta grande, poi crolla nel giro di un
paio di mescolate, e dopo non c'è quasi più niente da guadagnare. Alcune
famiglie di catene molto grandi si comportano così, con una soglia netta, e
questo ha un vantaggio pratico: esiste un numero di passi giusto, e farne il
doppio è uno spreco.

`````

`````{tab} Superiore

Siano $1 = |\lambda_1| > |\lambda_2| \ge \dots \ge |\lambda_n|$ gli autovalori
di $\mathbf{P}$, ordinati per modulo decrescente. Scomponendo
$\mathbf{x}_0 = \boldsymbol{\pi} + \mathbf{r}_0$, con $\mathbf{r}_0$ nel
sottospazio $\{\mathbf{r}:\mathbf{1}^\top\mathbf{r}=0\}$ che $\mathbf{P}$ lascia
invariato perché $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$, si ottiene

$$
\mathbf{P}^t\mathbf{x}_0 - \boldsymbol{\pi}
= \mathbf{P}^t\mathbf{r}_0
= O\!\left(|\lambda_2|^{\,t}\right) ,
$$

e lo scarto decade geometricamente con ragione $|\lambda_2|$. La stima
$O(|\lambda_2|^t)$ presuppone però che $\mathbf{P}$ sia diagonalizzabile: se a
$\lambda_2$ corrisponde un blocco di Jordan di dimensione $m$, lo scarto va come
$t^{m-1}|\lambda_2|^t$, con la stessa ragione asintotica ma moltiplicato per un
fattore polinomiale. La quantità

$$
\text{gap spettrale} = 1 - |\lambda_2|
$$

governa il **tempo di mescolamento** (*mixing time*). Misurando la distanza in
variazione totale,
$\lVert\boldsymbol{\mu}-\boldsymbol{\nu}\rVert_{TV}=\tfrac12\sum_i|\mu_i-\nu_i|$,
e considerando la partenza più sfavorevole, si definisce

$$
t_{\text{mix}}(\varepsilon)=\min\Big\{t:\max_{\mathbf{x}_0}
\lVert\mathbf{P}^t\mathbf{x}_0-\boldsymbol{\pi}\rVert_{TV}\le\varepsilon\Big\} .
$$

Per una catena reversibile (quella in bilancio dettagliato), irriducibile e
aperiodica valgono le due stime {cite}`levin2017markov`

$$
\left(\frac{1}{1-|\lambda_2|}-1\right)\log\frac{1}{2\varepsilon}
\;\le\; t_{\text{mix}}(\varepsilon) \;\le\;
\frac{1}{1-|\lambda_2|}\,\log\frac{1}{\varepsilon\,\pi_{\min}} ,
$$

dove $|\lambda_2|$ è il più grande modulo fra gli autovalori diversi da $1$ e
$\pi_{\min}=\min_i\pi_i$. Il fattore $\log(1/\pi_{\min})$ può essere grande,
perché cresce con il numero degli stati: con la stazionaria uniforme sui $52!$
ordini di un mazzo vale circa $156$. Il mescolamento a intreccio non è
reversibile, e la stima non gli si applica alla lettera, ma l'effetto del
numero degli stati è lo stesso. Per una catena non reversibile, come quella
del PageRank, lo spettro da solo non basta nemmeno a questa maggiorazione,
perché conta anche quanto sono vicini fra loro gli autovettori.

[Il logaritmo dice che guadagnare una cifra decimale richiede sempre lo stesso
numero di passi]{.pt-matita}, e il fattore che lo moltiplica dice quanti. Se
$\lambda_2$ è complesso, il decadimento è geometrico soltanto in modulo, e a
esso si sovrappone una rotazione; di conseguenza il rapporto fra gli scarti di
due passi consecutivi oscilla, e $|\lambda_2|$ si stima con la media geometrica
dei rapporti su molti passi. Un gap piccolo rende il mescolamento lentissimo:
accade in una catena quasi riducibile, con due gruppi di stati collegati da
pochi passaggi, ed è la difficoltà tipica dei campionatori usati in statistica
bayesiana.

Il fenomeno del mazzo di carte si chiama **cutoff** (Aldous e Diaconis, 1986):
in certe famiglie di catene la distanza dalla stazionaria resta vicina al
massimo per un certo tempo, poi scende a zero in una finestra molto più stretta
di quel tempo. Per il mescolamento a intreccio di $n$ carte, con
$k=\tfrac32\log_2 n+\theta$ mescolate, la distanza in variazione totale tende a
$1-2\Phi\!\big(-2^{-\theta}/(4\sqrt3)\big)$, dove $\Phi$ è la funzione di
ripartizione normale {cite}`bayer1992trailing`.

Per un mazzo di cinquantadue carte il centro della finestra cade a
$\tfrac32\log_2 52\approx8{,}55$ mescolate, dove la distanza vale ancora circa
$0{,}11$. La distanza scende sotto $1/2$ per $\theta\approx-2{,}2$, che
corrisponde a $k\approx6{,}3$: per questo la settima mescolata è la prima sotto
la metà; i valori esatti sono $0{,}614$ alla sesta mescolata e $0{,}334$ alla
settima. Il decadimento geometrico vale sempre asintoticamente, ma nella
finestra del cutoff descrive male ciò che si osserva, e quindi conoscere
soltanto $|\lambda_2|$ a volte non basta.

`````

## Il web come catena: PageRank

L'esempio che ha reso queste idee note fuori dalla matematica è l'ordinamento
dei risultati di un motore di ricerca.

`````{tab} Elementare

Un navigatore si muove a caso nel web: apre una pagina, sceglie a caso uno dei
link che contiene, lo segue e ricomincia. Dopo moltissimi salti, la frazione
di tempo che ha passato su ciascuna pagina ne misura l'importanza. Una pagina è
quindi importante se la linkano molte pagine importanti, perché il navigatore
ci arriva spesso partendo da quelle. La definizione sembra circolare, ma è
quella di una distribuzione stazionaria.

Così com'è, però, il navigatore può restare bloccato in due modi, che violano
tutti e due la prima condizione della catena. Può arrivare su una pagina senza
link uscenti e non poterne più uscire; oppure può entrare in un gruppo di
pagine che si linkano solo fra loro e restarci per sempre, così che quel gruppo
accumula tutta l'importanza. Il rimedio è lo stesso per i due casi ed è molto
semplice: ogni tanto, con una probabilità piccola, il navigatore si annoia e
salta su una pagina qualsiasi del web, scelta a caso. Questo salto si chiama
*teletrasporto*, e nella formulazione originale avviene circa una volta ogni
sette clic.

Il salto rende il web attraversabile da qualunque punto (la prima condizione)
e toglie ogni ritmo fisso (la seconda); per questo la definizione circolare ha
ora una soluzione sola. In più accelera la convergenza: più spesso il
navigatore si annoia, prima la distribuzione si stabilizza. [Il salto, nato per
riparare due difetti del modello, è anche ciò che rende possibile il calcolo su
miliardi di pagine]{.pt-matita}.

`````

`````{tab} Superiore

Sia $\mathbf{M}$ la matrice dei link del web resa stocastica per colonne:
$M_{ij}=1/\ell_j$ se la pagina $j$ linka la $i$, dove $\ell_j$ è il numero di
link uscenti da $j$. La matrice di Google è

$$
\mathbf{G} = d\,\mathbf{M} + \frac{1-d}{n}\,\mathbf{1}\mathbf{1}^\top ,
$$

dove $d\approx 0{,}85$ è il **fattore di smorzamento** (*damping factor*) e $n$
il numero di pagine. Il secondo termine è il teletrasporto uniforme. Le pagine
senza link uscenti, la cui colonna sarebbe nulla, si trattano a parte,
sostituendo quella colonna con la distribuzione uniforme.

Poiché ha tutte le entrate strettamente positive, $\mathbf{G}$ è irriducibile e
aperiodica, e il teorema di Perron-Frobenius garantisce che il vettore del
PageRank, definito da $\mathbf{G}\boldsymbol{\pi}=\boldsymbol{\pi}$, esista,
sia unico e abbia componenti positive. Il risultato che rende il calcolo
possibile su scala reale, però, è una stima sul secondo autovalore:

$$
|\lambda_2(\mathbf{G})| \;\le\; d ,
$$

indipendentemente da come è fatto il grafo dei link. [Lo smorzamento, introdotto
come correzione del modello, si rivela così una garanzia di convergenza a
velocità nota]{.pt-matita}.

Il limite si dimostra con lo stesso argomento usato per $|\lambda|\le1$. Sia
$\lambda\ne1$ un autovalore di $\mathbf{G}$ con autovettore $\mathbf{v}$. Da
$\mathbf{1}^\top\mathbf{G}=\mathbf{1}^\top$ segue
$\lambda\,\mathbf{1}^\top\mathbf{v}=\mathbf{1}^\top\mathbf{G}\mathbf{v}=\mathbf{1}^\top\mathbf{v}$,
quindi $\mathbf{1}^\top\mathbf{v}=0$ e il termine di teletrasporto si annulla:
$\mathbf{G}\mathbf{v}=d\,\mathbf{M}\mathbf{v}$. Allora
$|\lambda|\,\lVert\mathbf{v}\rVert_1=d\,\lVert\mathbf{M}\mathbf{v}\rVert_1\le
d\,\lVert\mathbf{v}\rVert_1$, perché $\mathbf{M}$ è stocastica per colonne.

Lo stesso passaggio mostra che, per ogni scarto $\mathbf{r}$ con
$\mathbf{1}^\top\mathbf{r}=0$, vale $\lVert\mathbf{G}\mathbf{r}\rVert_1\le
d\,\lVert\mathbf{r}\rVert_1$. Con $d=0{,}85$, quindi, ogni iterazione riduce
almeno del $15\%$ lo scarto misurato come somma dei valori assoluti degli
scostamenti; in altre norme il singolo passo può anche far crescere lo scarto.
Servono circa 43 iterazioni per ridurre lo scarto di un fattore $10^3$ e 114
per un fattore $10^8$, e ciascuna è un prodotto matrice-vettore sparso, con un
costo proporzionale al numero di link.

Si ha $|\lambda_2|=d$ quando $\mathbf{M}$ ha almeno due sottoinsiemi chiusi
irriducibili {cite}`haveliwala2003second`; nel web di quattro pagine
dell'esempio, invece, $|\lambda_2|=0{,}601<d$.

`````

```python
import numpy as np

# quattro pagine, e chi punta a chi
link = {0: [1, 2], 1: [2], 2: [0], 3: [0, 2]}
nomi, n, d = ["A", "B", "C", "D"], 4, 0.85

M = np.zeros((n, n))
for da, verso in link.items():
    for a in verso:
        M[a, da] = 1 / len(verso)        # colonne stocastiche
print(M.sum(axis=0))                     # ogni colonna somma a uno -> [1. 1. 1. 1.]

G = d * M + (1 - d) / n * np.ones((n, n))

# prima strada: l'autovettore di autovalore uno
autoval, autovet = np.linalg.eig(G)
i = np.argmin(np.abs(autoval - 1))
pi = np.real(autovet[:, i]); pi = pi / pi.sum()
print(np.round(pi, 4))                   # -> [0.3797 0.1989 0.3839 0.0375]

# seconda strada: applicare la regola finché non si muove più
x = np.ones(n) / n
for passo in range(1, 41):
    x = G @ x
print(np.round(x, 4), np.abs(x - pi).max() < 1e-9)   # stesso risultato -> True
```

I due metodi danno lo stesso vettore. Il primo scompone la matrice nei suoi
autovalori e autovettori (`eig`); il secondo applica la matrice quaranta volte
a una distribuzione uniforme, e alla fine lo scarto massimo dalla soluzione del
primo è sotto $10^{-9}$. La pagina $D$, che nessuna pagina linka, riceve il
$3{,}75\%$, pari a $(1-d)/n$, perché quel poco di probabilità le arriva
soltanto dal teletrasporto.

Il secondo autovalore si legge nella stessa decomposizione, e dice con quale
velocità converge il secondo metodo.

```python
print(np.round(autoval, 3) + 0)   # il + 0 trasforma un eventuale -0. in 0.
# -> [ 1.   +0.j    -0.425+0.425j -0.425-0.425j  0.   +0.j   ]

secondo = sorted(np.abs(autoval))[-2]
print(round(secondo, 4), d)              # -> 0.601 0.85, e vale sempre <= d

# lo scarto si riduce davvero di quel fattore a ogni passo?
x, scarti = np.ones(n) / n, []
for passo in range(40):
    x = G @ x
    scarti.append(np.abs(x - pi).max())

print([float(round(scarti[k + 1] / scarti[k], 3))
       for k in range(14, 19)])
# -> [0.425, 0.5, 0.85, 0.723, 0.425]

print(round((scarti[34] / scarti[14]) ** (1 / 20), 4))   # -> 0.601
```

Il rapporto fra due scarti consecutivi oscilla con periodo quattro, fra
$0{,}425$ e $0{,}85$. La ragione sta nei due autovalori
$-0{,}425\pm0{,}425\mathrm{j}$, che sono numeri complessi: in Python
$\mathrm{j}$ indica l'unità immaginaria, la radice di $-1$.

Moltiplicare per un numero complesso equivale a moltiplicare la lunghezza per
un fattore, il *modulo*, e a ruotare di un angolo, l’*argomento*. Qui il modulo
è $0{,}601$ e l'angolo è di tre ottavi di giro, perciò a ogni passo lo scarto
si accorcia e ruota. Dopo quattro passi ha compiuto un giro e mezzo e punta nel
verso opposto a quello iniziale; poiché una misura della lunghezza non
distingue un vettore dal suo opposto, il rapporto fra gli scarti si ripete ogni
quattro passi.

Su venti passi, cioè su cinque periodi, l'effetto della rotazione sulla
lunghezza si annulla e resta soltanto la contrazione: la media geometrica dei
rapporti vale infatti $0{,}601=|\lambda_2|$. La velocità di convergenza,
quindi, si misura sull'inviluppo dello scarto, che ne descrive l'andamento
lungo molti passi, e mai su un passo solo.

## In pratica, con NumPy

```python
import numpy as np

P = np.array([[0.9, 0.5],      # colonne stocastiche: P[i, j] = da j vai in i
              [0.1, 0.5]])

# dove si finisce, applicando la regola 50 volte: le due colonne coincidono,
# cioè la partenza non conta più
print(np.round(np.linalg.matrix_power(P, 50), 4))
# -> [[0.8333 0.8333]
#     [0.1667 0.1667]]

# fra gli autovalori ce n'è sempre uno che vale 1, ma in virgola mobile può
# uscire 0.9999999999999998: si cerca il più vicino a uno, non l'uguale
w, v = np.linalg.eig(P)        # qui gli autovalori sono reali
print(np.round(w.real, 4), np.argmin(np.abs(w - 1)))   # -> [1.  0.4] 0

# la stazionaria come sistema lineare: (P - I) pi = 0 con somma uno
A = np.vstack([P - np.eye(2), np.ones(2)])
b = np.array([0.0, 0.0, 1.0])
print(np.round(np.linalg.lstsq(A, b, rcond=None)[0], 4))   # -> [0.8333 0.1667]
```

Il sistema è sovradeterminato, con tre equazioni e due incognite, e si risolve
con i minimi quadrati della {doc}`sezione sulle proiezioni
</Matematica/ortogonalita-proiezioni>`. La riga di normalizzazione, aggiunta in
fondo alla matrice, sceglie fra gli infiniti multipli dell'autovettore l'unico
che sia una distribuzione.

## Le catene di Markov sotto altri nomi

I {doc}`modelli n-gram </NaturalLanguageProcessing/modelli-ngram>` sono catene
di Markov sulle parole, in cui lo stato è allargato alle ultime $n-1$ parole. I
{doc}`processi decisionali di Markov </ReinforcementLearning/mdp-valore>` del
reinforcement learning sono catene in cui a ogni passo un agente sceglie
un'azione; una volta fissata la regola di scelta, i valori degli stati sono la
soluzione di un sistema lineare come quelli della {doc}`sezione sui sistemi
lineari </Matematica/sistemi-lineari>`[^bellman].

I campionatori delle {doc}`macchine di Boltzmann </ModelliEnergia/boltzmann>`
costruiscono una catena in modo che la sua distribuzione stazionaria sia quella
da cui si vuole campionare, e attendono che la catena si mescoli. Anche il
processo di andata dei {doc}`modelli di diffusione
</ModelliDiffusione/overview>`, che aggiunge rumore un passo alla volta, è una
catena di Markov, ma su uno spazio continuo e con una regola che cambia a ogni
passo: resta quindi fuori dai teoremi per le catene finite. La sua
distribuzione tende comunque a un rumore gaussiano standard, e quei modelli
imparano a percorrere la catena al contrario.

[^bellman]: È l'equazione di Bellman per il valore di una politica fissata,
    $(\mathbf{I}-\gamma\mathbf{P}_\pi^\top)\mathbf{v}=\mathbf{r}$, dove qui $\pi$
    è la politica e non la stazionaria, $\mathbf{P}_\pi$ la matrice di
    transizione che induce, $\mathbf{r}$ la ricompensa attesa in ogni stato,
    $\mathbf{v}$ il valore cercato e $\gamma\in[0,1)$ lo sconto sul futuro. Il
    sistema è invertibile perché lo spettro di $\gamma\mathbf{P}_\pi$ sta nel
    disco di raggio $\gamma<1$; l'equazione di ottimalità, con il massimo sulle
    azioni, non è più lineare.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Una catena di Markov è un sistema in cui il prossimo passo dipende solo
  da dove ti trovi adesso, e non da come ci sei arrivato. Quando la regola
  sembra ricordare anche il passato, quasi sempre basta allargare la
  definizione di stato perché il patto torni valido.
- Applicando la regola molte volte, la distribuzione quasi sempre si assesta
  su una configurazione che la regola lascia identica: la distribuzione
  stazionaria.
  Il sistema continua a muoversi; a fermarsi è la fotografia d'insieme.
- Trovarla equivale a cercare una direzione che la matrice non devia: un
  autovettore con fattore di allungamento uguale a uno.
- La distribuzione di equilibrio è una sola se da ogni stato si può
  raggiungere ogni altro, e la catena ci arriva da qualunque partenza solo se,
  in più, non c'è un ritmo fisso. Due stanze collegate da una porta girevole
  che obbliga a cambiare stanza hanno un solo equilibrio, metà e metà, ma la
  distribuzione non si assesta mai.
- Il secondo fattore di allungamento della matrice dice quanti passi servono:
  a ogni passo lo scarto dall'equilibrio viene moltiplicato, in media, per
  quel fattore. Nel PageRank quel numero è tenuto sotto controllo dal salto
  casuale del navigatore, che rende ben definito il calcolo e ne accelera
  anche la convergenza.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- $\Pr[S_{t+1}\mid S_t,\dots,S_0]=\Pr[S_{t+1}\mid S_t]$ definisce la catena; con
  $\mathbf{P}$ stocastica per colonne l'evoluzione è
  $\mathbf{x}_t=\mathbf{P}^t\mathbf{x}_0$. Un processo con memoria $k$ diventa
  markoviano su $n^k$ stati.
- La stazionaria è l'autovettore di autovalore $1$:
  $\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$. Esiste sempre: le colonne a
  somma uno danno l'autovalore $1$, e Perron-Frobenius un autovettore non
  negativo; tutti gli autovalori stanno nel disco unitario.
- Perron-Frobenius: se $\mathbf{P}$ è irriducibile e aperiodica,
  l'autovalore $1$ è semplice, $\boldsymbol{\pi}$ è unica e positiva, e
  $\mathbf{P}^t\mathbf{x}_0\to\boldsymbol{\pi}$ da ogni partenza.
  $\mathbf{P}=\mathbf{I}$ rompe la prima ipotesi,
  $\begin{pmatrix}0&1\\1&0\end{pmatrix}$ la seconda.
- La velocità è il gap spettrale $1-|\lambda_2|$: lo scarto decade come
  $|\lambda_2|^t$ (con un fattore polinomiale se $\mathbf{P}$ non è
  diagonalizzabile) e, per una catena reversibile,
  $t_{\text{mix}}(\varepsilon)\le\log\big(1/(\varepsilon\,\pi_{\min})\big)/(1-|\lambda_2|)$,
  dove $\log(1/\pi_{\min})$ cresce con il numero degli stati; per una catena
  non reversibile lo spettro da solo non basta. Alcune famiglie mostrano cutoff
  (un crollo in una finestra stretta), e lì $|\lambda_2|$ da solo descrive male
  il transitorio.
- PageRank: $\mathbf{G}=d\mathbf{M}+\frac{1-d}{n}\mathbf{1}\mathbf{1}^\top$
  è positiva, quindi la stazionaria esiste ed è unica; e
  $|\lambda_2(\mathbf{G})|\le d$ indipendentemente dal grafo, il che rende
  l'iterazione della potenza praticabile su miliardi di pagine.
```
`````

Nelle catene di Markov una matrice applicata per sempre a una distribuzione ha
un equilibrio, e l'equilibrio si trova con un autovettore. Gli strumenti che
mancano sono due: la teoria dell'informazione, che misura la sorpresa con un
numero solo, e quindi anche l'errore di un modello; e l'analisi numerica, che
dice che cosa accade a questi calcoli quando li esegue una macchina che
conserva soltanto poche cifre per numero.
