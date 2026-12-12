---
titolo_ricerca: "Probabilità e statistica: convivere con l'incertezza"
descrizione: "Le basi di probabilità e statistica per il machine learning:
  variabili aleatorie, media e varianza, distribuzioni comuni e teorema di
  Bayes."
---
# Probabilità e statistica: convivere con l'incertezza

Nell'estate del 1654 due matematici francesi, Blaise Pascal e Pierre de Fermat,
si scambiano alcune lettere su un problema in apparenza frivolo: come dividere
la posta di un gioco d'azzardo interrotto prima della fine. Da quella
corrispondenza nasce, di fatto, la teoria della probabilità, cioè la disciplina
che insegna a ragionare quando non si sa *con certezza* che cosa accadrà. Il
machine learning si trova nella stessa situazione: un modello non "sa" se
un'email è spam, ma stima *quanto è probabile* che lo sia. La probabilità e la
statistica servono a misurare questa incertezza e ad aggiornarla quando
arrivano dati nuovi.

## Lo spazio delle possibilità

Quando un risultato dipende dal caso, il primo passo è elencare tutto ciò che
può succedere.

`````{tab} Elementare

Lancia un dado. I risultati possibili sono $\{1,2,3,4,5,6\}$, e il loro insieme
si chiama **spazio campionario**. Un **evento** è un gruppo di questi
risultati, per esempio "esce un numero pari" $=\{2,4,6\}$. Se il dado è onesto,
la probabilità di un evento è il numero dei casi favorevoli diviso per il numero
dei casi possibili: $P(\text{pari}) = 3/6 = 0{,}5$.

[Tutto il resto discende da tre regole di buon senso]{.pt-matita}. Una
probabilità sta sempre fra $0$ (evento impossibile) e $1$ (evento certo).
L'evento "esce qualcosa" ha probabilità $1$. Se due eventi non possono capitare
insieme, la probabilità che capiti l'uno *o* l'altro è la somma delle loro
probabilità.

`````

`````{tab} Superiore

Per formalizzare, sia $\Omega$ lo spazio campionario, e siano gli eventi i suoi
sottoinsiemi $A\subseteq\Omega$ appartenenti a una famiglia $\mathcal{F}$ chiusa
rispetto al complementare e all'unione numerabile (una $\sigma$-algebra). La
restrizione diventa necessaria non appena si passa alle variabili continue:
quando $\Omega$ non è numerabile, non tutti i sottoinsiemi sono misurabili.
Una misura di probabilità soddisfa gli **assiomi di Kolmogorov**
(1933):

$$
P(A)\ge 0, \qquad P(\Omega)=1, \qquad
P\!\Big(\bigcup_i A_i\Big)=\sum_i P(A_i),
$$

dove l'ultima uguaglianza vale per eventi $A_i$ a due a due disgiunti. [Da
questi tre assiomi discende tutto il resto]{.pt-matita}: in particolare
$P(\varnothing)=0$, la probabilità del complementare, $P(A^c)=1-P(A)$, e la
regola di inclusione-esclusione, $P(A\cup B)=P(A)+P(B)-P(A\cap B)$.

`````

### Contare i casi

La regola «casi favorevoli su casi possibili» si applica solo se i casi si
possono contare, e contarli è meno ovvio di quanto sembri. Anche il problema
della posta interrotta, da cui era partita la corrispondenza fra Pascal e
Fermat, si risolve contando. Fermat elencò tutti i modi in cui sarebbero potuti
andare i turni rimasti, e li giocò sulla carta fino in fondo anche quando la
partita sarebbe stata decisa prima. Pascal ne ricavò la soluzione generale con
il triangolo aritmetico, noto in Italia come triangolo di Tartaglia.

Le regole per contare formano il **calcolo combinatorio**. Il numero che vi
compare più spesso ha un simbolo proprio, $\binom{n}{k}$, e si chiama
**coefficiente binomiale**: indica quanti gruppi diversi di $k$ oggetti si
possono formare a partire da $n$ oggetti, senza tenere conto dell'ordine. Serve
ogni volta che si contano coppie, squadre o gruppi, ad esempio per sapere quante
coppie si formano con mille esempi, oppure in quanti modi una giuria di sette
persone può trovarsi in maggioranza dalla parte giusta, che è il calcolo alla
base del {doc}`teorema della giuria di Condorcet
</SistemiMultiAgente/protocolli-e-consenso>`.

`````{tab} Elementare

Dieci amici devono scegliere un capitano e un vice. Per il capitano ci sono
dieci possibilità, e per ciascuna di esse ne restano nove per il vice, quindi le
coppie capitano-vice sono $10\cdot 9 = 90$. Su questa regola si regge tutto il
resto: quando si sceglie una cosa dopo l'altra, le possibilità si moltiplicano.

Se invece gli amici devono formare una coppia per il doppio a ping-pong, dove
nessuno comanda, il calcolo di prima conta ogni coppia due volte: Anna capitano
con Bruno vice e Bruno capitano con Anna vice sono, al tavolo, la stessa coppia.
Le coppie per il doppio sono quindi $90/2 = 45$.

Con una squadra di tre i doppioni sono di più. Se si scelgono i tre uno dopo
l'altro, si ottengono $10\cdot 9\cdot 8 = 720$ terne ordinate. Ogni squadra,
però, vi compare tante volte quanti sono i modi di mettere in fila i suoi tre
membri: tre scelte per il primo posto, due per il secondo e una per l'ultimo,
cioè $3\cdot 2\cdot 1 = 6$. Anna, Bruno, Carlo è la stessa squadra di Anna,
Carlo, Bruno, di Bruno, Anna, Carlo, e così via. Le squadre sono quindi
$720/6 = 120$.

Il prodotto $3\cdot 2\cdot 1$ si scrive $3!$ e si legge «tre fattoriale». Il
numero delle squadre si scrive $\binom{10}{3}$ e si legge «dieci su tre», anche
se non è una divisione. Scegliere i tre che giocano equivale a scegliere i sette
che restano in panchina, e infatti anche le panchine da sette sono $120$.

Lo stesso numero si ottiene anche in un altro modo, che serve da controllo.
Anna può far parte della squadra oppure no. Se ne fa parte, restano da
scegliere due compagni fra gli altri nove, e le squadre sono $9\cdot 8/2 = 36$;
se non ne fa parte, servono tre persone fra quei nove, e le squadre sono
$9\cdot 8\cdot 7/6 = 84$. Sommando i due casi si ritrova il totale:
$36 + 84 = 120$.

Adesso ciascuno dei dieci amici lancia una moneta. Le file possibili di testa e
croce sono $2^{10} = 1024$ (due possibilità per ciascuno, moltiplicate dieci
volte), e se le monete sono oneste sono tutte ugualmente probabili. Quante di
queste file contengono esattamente tre teste? Tante quanti sono i modi di
scegliere *chi* fa testa, cioè ancora $120$. La probabilità di avere tre teste
è quindi $120/1024$, circa l’$11{,}7\%$: il calcolo delle monete è lo stesso
calcolo delle squadre.

Questo modo di contare, però, [vale solo se i casi contati sono ugualmente
probabili]{.pt-matita}, ed è facile sbagliare. Nel 1754 Jean-Baptiste Le Rond
d'Alembert, uno dei matematici più celebri del suo secolo, sostenne che in due
lanci di una moneta la probabilità di vedere almeno una testa fosse $2/3$.
Pensava al gioco che si ferma appena esce testa, e secondo lui i casi erano
tre: testa al primo lancio, e allora il secondo non serve; croce e poi testa;
due croci. Di questi tre casi, due erano favorevoli.

In realtà quei tre casi non sono ugualmente probabili. Il caso «testa al primo
lancio» comprende due file, testa-testa e testa-croce, perché il secondo
lancio, anche se non lo si fa, sarebbe potuto andare in due modi. Le file
complete sono quattro, tutte ugualmente probabili, e quelle con almeno una
testa sono tre: la probabilità è $3/4$. Pascal e Fermat avevano evitato questo
errore un secolo prima, perché per dividere la posta giocavano sulla carta
anche i turni che non servivano più.

Il numero dei casi, poi, cresce molto in fretta. I modi di mettere in fila
i dieci amici sono già $10! = 3\,628\,800$, e quelli di mescolare un mazzo da 52
carte formano un numero di sessantotto cifre. Quando i casi sono troppi per
elencarli tutti, se ne esamina una parte estratta a caso, un campione, e da
quella si ricava una stima. Questo procedimento si incontra, per esempio, nelle
{doc}`spiegazioni locali </Interpretabilita/spiegazioni-locali>`, dove serve a
dividere il merito di una previsione fra le informazioni su cui si è basata.

`````

`````{tab} Superiore

Il **principio del prodotto** afferma che, se una prima scelta si può fare in
$a$ modi e per ciascuno di essi una seconda scelta si può fare in $b$ modi, le
coppie di scelte sono $ab$, anche quando l'insieme delle seconde scelte dipende
dalla prima. Formalmente, sia $A$ l'insieme delle prime scelte e $B_x$ quello
delle seconde dopo la scelta $x$, con $|A| = a$ e $|B_x| = b$: le coppie sono
$\sum_{x\in A}|B_x| = ab$. Quando $B_x = B$ per ogni $x$, si ritrova la
cardinalità del prodotto cartesiano, $|A\times B| = |A|\,|B|$. Iterando il
principio, le sequenze di $k$ elementi distinti presi da $n$ (le *disposizioni
semplici*, per $0\le k\le n$) sono

$$
n(n-1)\cdots(n-k+1) = \frac{n!}{(n-k)!},
$$

dove $n! = n(n-1)\cdots 1$ e $0! = 1$ (esiste un solo modo di mettere in fila
zero oggetti, e questa convenzione fa valere la formula anche per $k = n$). Per
$k = n$ si ottengono le $n!$ permutazioni. Se invece lo stesso elemento può
essere scelto più volte, le sequenze sono $n^k$, e prendono il nome di
*disposizioni con ripetizione*; ad esempio, le sequenze di $n$ lanci di una
moneta sono $2^n$. Ogni sottoinsieme di cardinalità $k$ corrisponde
esattamente a $k!$ disposizioni, cioè ai suoi ordinamenti, e quindi i
sottoinsiemi sono

$$
\binom{n}{k} = \frac{n!}{k!\,(n-k)!},
$$

un numero simmetrico rispetto allo scambio $k \leftrightarrow n-k$, perché
scegliere gli elementi che entrano equivale a scegliere quelli che restano
fuori. Vale anche la **regola di Pascal**, quella del triangolo aritmetico,
in cui ogni numero è la somma dei due che gli stanno sopra:

$$
\binom{n}{k} = \binom{n-1}{k-1} + \binom{n-1}{k},
$$

valida per $n\ge 1$ con la convenzione $\binom{n}{k} = 0$ fuori da
$0\le k\le n$. La regola ha una dimostrazione biiettiva che non richiede
calcoli. Fissato un elemento, i sottoinsiemi di cardinalità $k$ si dividono in
due classi: quelli che lo contengono, che scelgono gli altri $k-1$ elementi fra
i restanti $n-1$, e quelli che non lo contengono, che li scelgono tutti e $k$
fra i restanti.

Il nome «coefficiente binomiale» viene dal teorema del binomio,
$(x+y)^n = \sum_{k=0}^{n}\binom{n}{k}x^k y^{n-k}$, dove il coefficiente di
$x^k y^{n-k}$ conta in quanti modi si possono scegliere i $k$ fattori, fra gli
$n$, da cui si prende la $x$. In particolare, con $x = y = 1$ il teorema dà
$\sum_k \binom{n}{k} = 2^n$, il numero dei sottoinsiemi. Le scelte in cui conta
soltanto quante volte compare ciascun elemento si chiamano *combinazioni con
ripetizione*, e sono $\binom{n+k-1}{k}$: si mettono in fila $k$ segni e $n-1$
separatori, e si sceglie in quali posizioni stanno i segni. Il loro numero è
uguale a quello dei monomi di grado $k$ in $n$ variabili, cioè delle coordinate
di grado $k$ dello spazio che il {doc}`kernel polinomiale
</MachineLearning/svm-kernel>` usa senza calcolarle.

Per $n$ lanci indipendenti di una moneta onesta le $2^n$ sequenze sono
equiprobabili, e quelle con $k$ teste corrispondono una a una ai sottoinsiemi
di $k$ lanci, quelli che danno testa; ne segue
$P(k \text{ teste}) = \binom{n}{k}/2^n$. Se la moneta dà testa con probabilità
$p$ e i lanci sono indipendenti, ogni sequenza con $k$ teste ha probabilità
$p^k(1-p)^{n-k}$; sommando sulle $\binom{n}{k}$ sequenze, il numero $X$ di
teste ha

$$
P(X = k) = \binom{n}{k}\,p^k (1-p)^{n-k}, \qquad k = 0,\dots,n,
$$

che è la **distribuzione binomiale**. Il teorema del binomio con $x = p$ e
$y = 1-p$ mostra che le sue probabilità sommano a uno. È la distribuzione del
numero di successi, e su di essa si fondano il test binomiale esatto e
l'intervallo di Clopper-Pearson.

[Il punto debole della definizione classica, $P(A) = |A|/|\Omega|$, è l'ipotesi
che gli esiti elementari siano equiprobabili]{.pt-matita}, e il risultato
dipende quindi dalla scelta dello spazio. Nella voce «Croix ou pile»
dell’*Encyclopédie* (1754), ad esempio, d'Alembert assegnò probabilità $2/3$
all'evento «almeno una testa in due lanci», perché considerò equiprobabili gli
esiti del gioco che si ferma alla prima testa ($T$, $CT$, $CC$) invece delle
quattro sequenze complete; la risposta corretta è $3/4$.

La stessa obiezione era stata mossa da Roberval al metodo di Fermat, come
riferisce Pascal nella lettera del 24 agosto 1654: la partita vera si ferma
appena qualcuno ha vinto. Giocare anche i turni superflui, però, non cambia il
vincitore, e rende equiprobabili le sequenze. In definitiva, si conta su uno
spazio in cui la simmetria del meccanismo rende gli esiti equiprobabili, e solo
dopo si passa alle probabilità.

Resta da considerare la crescita di questi numeri. La formula di Stirling,
$n! \sim \sqrt{2\pi n}\,(n/e)^n$, afferma che il rapporto fra i due membri
tende a $1$; per $n = 52$ la sottostima è appena dello $0{,}16\%$. Applicata al
coefficiente centrale, dà $\binom{2m}{m} \sim 4^m/\sqrt{\pi m}$: posto
$n = 2m$, i sottoinsiemi della sola cardinalità $n/2$ sono $2^n$ diviso per
$\sqrt{\pi n/2}$, un fattore piccolo rispetto al numero di tutti i
sottoinsiemi. Enumerare i sottoinsiemi di $n$ elementi richiede dunque un
numero di passi dell'ordine di $2^n$ anche limitandosi a una sola cardinalità,
e diventa impraticabile già per qualche decina di elementi.

Per questo le grandezze definite come somme su tutti i sottoinsiemi o su tutti
gli ordinamenti, come i valori di Shapley delle {doc}`spiegazioni locali
</Interpretabilita/spiegazioni-locali>`, si calcolano esattamente solo per $n$
piccolo; altrimenti si stimano campionando sottoinsiemi o ordinamenti.

`````

I calcoli delle squadre, delle monete e di d'Alembert si possono rifare senza
formule, elencando i casi uno per uno. L'elenco, però, non sa quali casi siano
ugualmente probabili: se parte dai tre casi di d'Alembert, restituisce di
nuovo $2/3$. Lo stabilisce il gioco, e per saperlo lo si simula: su centomila
partite, fermandosi alla prima testa, almeno una testa esce tre volte su
quattro. Infine $52!$ si confronta con la formula di Stirling, che lo stima
senza eseguire tutte le moltiplicazioni.

```python
import random
from itertools import combinations, permutations, product
from math import comb, e, factorial, pi, sqrt

amici = "ABCDEFGHIL"                      # dieci amici, "A" è Anna
print("capitano e vice:", len(list(permutations(amici, 2))))
print("coppie per il doppio:", len(list(combinations(amici, 2))))
print("terne ordinate:", len(list(permutations(amici, 3))),
      "| squadre da tre:", len(list(combinations(amici, 3))), "=", comb(10, 3),
      "| panchine da sette:", len(list(combinations(amici, 7))))
con_anna = sum("A" in s for s in combinations(amici, 3))
senza_anna = sum("A" not in s for s in combinations(amici, 3))
print("squadre con Anna:", con_anna, "=", comb(9, 2),
      "| senza Anna:", senza_anna, "=", comb(9, 3))

file = list(product("TC", repeat=10))    # tutte le file di dieci lanci
tre_teste = sum(f.count("T") == 3 for f in file)
print(f"file di dieci lanci: {len(file)}, con tre teste: {tre_teste}"
      f" ({tre_teste / len(file):.1%})")

# d'Alembert: l'elenco restituisce la risposta dello spazio che riceve
due = list(product("TC", repeat=2))
print("almeno una testa, file complete:",
      sum("T" in f for f in due), "su", len(due))
print("almeno una testa, casi di d'Alembert:",
      sum("T" in c for c in ("T", "CT", "CC")), "su 3")
# il gioco vero: si lancia finché esce testa, al più due volte
sorte = random.Random(0)
partite = 100_000
vinte = sum(sorte.random() < 0.5 or sorte.random() < 0.5
            for _ in range(partite))
print(f"in {partite} partite, almeno una testa nel {vinte / partite:.0%}")

print("10! =", factorial(10))
n = 52
stirling = sqrt(2 * pi * n) * (n / e)**n
print(f"52! ha {len(str(factorial(n)))} cifre;"
      f" Stirling la sottostima dello {1 - stirling / factorial(n):.2%}")
```

```text
capitano e vice: 90
coppie per il doppio: 45
terne ordinate: 720 | squadre da tre: 120 = 120 | panchine da sette: 120
squadre con Anna: 36 = 36 | senza Anna: 84 = 84
file di dieci lanci: 1024, con tre teste: 120 (11.7%)
almeno una testa, file complete: 3 su 4
almeno una testa, casi di d'Alembert: 2 su 3
in 100000 partite, almeno una testa nel 75%
10! = 3628800
52! ha 68 cifre; Stirling la sottostima dello 0.16%
```

## Variabili aleatorie

Dopo aver lanciato dieci monete si può guardare l'esito di ciascuna, oppure
contare quante teste sono uscite, e quasi sempre interessa la seconda cosa. Il
passaggio sembra piccolo, ma ha conseguenze importanti: [da un elenco di casi si
passa a un numero, e sui numeri si possono calcolare medie, disegnare grafici,
fare confronti]{.pt-matita}.

`````{tab} Elementare

Una **variabile aleatoria** è un numero il cui valore dipende dal caso: se lanci
dieci monete e conti le teste, quel conteggio è una variabile aleatoria. Le
variabili aleatorie sono di due tipi. Quelle discrete contano oggetti separati
($0, 1, 2, \dots$ teste): a ciascun valore si assegna una probabilità, e la
somma di tutte le probabilità fa $1$. Quelle continue misurano invece grandezze
che variano senza salti, come un'altezza o un tempo di attesa. In questo caso
la probabilità non è concentrata nei singoli punti, ma distribuita lungo una
curva, la **densità**, e le probabilità diventano *aree* sotto quella curva.

`````

`````{tab} Superiore

Una variabile aleatoria è una funzione $X:\Omega\to\mathbb{R}$. Una variabile
discreta è descritta dalla *funzione di massa* $p(x)=P(X=x)$, con
$\sum_x p(x)=1$; una variabile continua è descritta dalla *densità*
$f(x)\ge 0$, con $\int_{-\infty}^{+\infty} f(x)\,dx=1$, e

$$
P(a\le X\le b)=\int_a^b f(x)\,dx .
$$

In entrambi i casi la *funzione di ripartizione* $F(x)=P(X\le x)$ dà la
probabilità accumulata fino a $x$.

`````

Una stessa distribuzione si può rappresentare con due grafici diversi.

```{figure} ../figures/variabili-aleatorie-momenti-percentili.svg
:name: fig-densita-percentili
:alt: "Due grafici affiancati sulla stessa distribuzione asimmetrica. A sinistra la densità di probabilità, intitolata PDF, con media e mediana segnate da due linee tratteggiate e la coda oltre il novantacinquesimo percentile riempita di colore. A destra la funzione di ripartizione, intitolata CDF, che sale da zero a uno, e su cui lo stesso percentile si legge entrando dall'altezza 0,95 e scendendo sull'asse orizzontale."
:width: 100%

La stessa variabile, vista in due modi. A sinistra la densità, che mostra quali
valori escono spesso e quali di rado: qui la probabilità è l’*area* sotto la
curva, e la zona colorata corrisponde al cinque per cento dei casi che cadono
oltre il valore segnato. A destra una seconda curva, che per ogni valore
risponde alla domanda «quale frazione dei casi sta sotto questo numero?», e
perciò sale da $0$ a $1$: qui la stessa probabilità è l’*altezza* della curva,
cioè un punto da leggere invece di un'area da calcolare. La seconda curva si
chiama **funzione di ripartizione**. Le due sigle in cima ai grafici sono le
abbreviazioni inglesi con cui le due curve compaiono ovunque: *PDF*
(*probability density function*) per la densità, *CDF* (*cumulative
distribution function*) per la ripartizione.
```

I due grafici di {numref}`fig-densita-percentili` contengono la stessa
informazione, perché ciascuna curva si ricava dall'altra. La ripartizione è
l'area sotto la densità fino a $x$, $F(x)=\int_{-\infty}^{x}f(t)\,dt$, e la
densità è la pendenza della ripartizione, $f=F'$.

La ripartizione risponde direttamente alla domanda che si pone più spesso su
una misura: «sotto quale valore cade il novantacinque per cento dei casi?».
Quel valore si chiama **novantacinquesimo percentile**, $F^{-1}(0{,}95)$. Sul
grafico di destra lo si legge partendo dall'altezza $0{,}95$ e scendendo fino
al numero corrispondente sull'asse orizzontale; sul grafico di sinistra,
invece, bisognerebbe calcolare un'area.

I tecnici che sorvegliano un servizio online ragionano abitualmente in
percentili. Invece di dire «in media il sito risponde in mezzo secondo»,
dicono «il novantacinquesimo percentile del tempo di risposta è due secondi»:
così descrivono quanto sono lente le risposte peggiori, e non soltanto la
risposta tipica.

## Il centro e la dispersione

La descrizione completa di una variabile aleatoria (quali valori può
assumere, e con quale frequenza) si chiama **distribuzione**, e si rappresenta
con la curva della densità o con l'elenco delle probabilità. Quasi sempre,
però, la descrizione completa non serve: bastano due numeri, che dicono dove
sta il centro della distribuzione e quanto i valori sono dispersi attorno a
esso.

```{figure} ../figures/media-mediana-moda-varianza-numpy.svg
:name: fig-centro-larghezza
:alt: "Una distribuzione asimmetrica, con la coda allungata a destra, annotata con tre indicatori di centro che cadono in punti diversi: la moda sul picco, la mediana poco più a destra e la media ancora più a destra, tirata dalla coda. Sotto, un segmento marca la deviazione standard attorno alla media."
:width: 92%

Tre centri diversi per la stessa distribuzione. La moda sta sul picco, ed è il
valore più frequente; la mediana divide i casi in due metà; la media è quella
che si calcola a scuola. Su una curva simmetrica i tre centri coinciderebbero.
Questa curva, invece, ha una coda, cioè si allunga da un lato con valori rari
ma molto grandi, e la coda sposta la media più degli altri due centri: allo
stesso modo, pochi stipendi altissimi alzano lo stipendio medio senza spostare
quello che sta a metà.
```

L'ordine in cui i tre indicatori compaiono in {numref}`fig-centro-larghezza`
suggerisce una regola pratica: [quando media e mediana sono molto lontane, la
distribuzione ha una coda]{.pt-matita}. In quel caso la sola media descrive un
valore tipico che quasi nessuno osserva.

`````{tab} Elementare

Il **valore atteso** è la media dei valori possibili, ciascuno pesato con la
sua probabilità: è il risultato medio che ci si aspetta "a lungo andare". Si
scrive $\mathbb{E}[X]$ e si legge «valore atteso di X»; la E, scritta con il
doppio tratto, sta per *expected*, «atteso», e $X$ è il nome della grandezza
che si sta osservando. Per un dado onesto, ad esempio, il valore atteso è
$\tfrac{1+2+3+4+5+6}{6}=3{,}5$: un numero che non uscirà mai in un singolo
lancio, ma attorno al quale si assesta la media di molti lanci.

La **varianza**, che si scrive $\mathrm{Var}(X)$ e si legge «varianza di X»,
misura invece quanto i valori si allontanano in genere da quel centro: è
piccola se i valori sono raccolti, grande se sono sparpagliati.

Sul dado la varianza si calcola a mano in un minuto. Per prima cosa si guarda
di quanto ciascuna faccia dista dal centro $3{,}5$: queste distanze, dette
scarti, sono $-2{,}5$, $-1{,}5$, $-0{,}5$, $0{,}5$, $1{,}5$, $2{,}5$. Poi si
eleva ogni scarto al quadrato, per eliminare i segni, e si ottiene $6{,}25$,
$2{,}25$, $0{,}25$, $0{,}25$, $2{,}25$, $6{,}25$. Infine si fa la media dei
quadrati: $17{,}5$ diviso $6$ fa circa $2{,}92$, e questa è la varianza.

Elevando al quadrato, però, si è cambiata anche l'unità di misura: la varianza
non si conta in punti di dado, ma in punti al quadrato. Per tornare a ragionare
in punti di dado si estrae la radice: $\sqrt{2{,}92} \approx 1{,}7$. Questo
numero si chiama **deviazione standard**, ed è la più facile da interpretare
fra le due misure: dice che i risultati si allontanano dal centro $3{,}5$ in
genere di un punto e mezzo o due, come ci si aspetta guardando le facce di un
dado.

Sul dado il calcolo è semplice perché le facce e le loro probabilità sono note
in partenza, e con esse il centro. Sui dati reali, invece, il centro non è
noto: lo si ricava dagli stessi numeri di cui poi si misura la dispersione, e
per questo la misura esce un po’ più piccola del giusto.

Lo si vede con tre freccette lanciate su un bersaglio. Se come centro prendi il
punto di mezzo dei tuoi tre tiri, quel punto si sposta insieme ai tiri, e gli
scarti misurati da lì sono, nel complesso, più corti di quelli misurati dal
centro vero del bersaglio. Il rimedio è dividere la somma dei quadrati degli
scarti per il numero dei tiri meno uno: per due invece che per tre. Con
pochi dati la differenza si nota, con migliaia di dati diventa trascurabile.

`````

`````{tab} Superiore

Per una variabile discreta, posto $\mu=\mathbb{E}[X]$, valore atteso e varianza
sono

$$
\mathbb{E}[X]=\sum_x x\,p(x), \qquad
\mathrm{Var}(X)=\mathbb{E}\big[(X-\mu)^2\big]=\mathbb{E}[X^2]-\mu^2 ;
$$

per una variabile continua le somme diventano integrali. La deviazione standard
$\sigma=\sqrt{\mathrm{Var}(X)}$ esprime la dispersione nella stessa unità di
misura di $X$. Il valore atteso è lineare,
$\mathbb{E}[aX+cY+d]=a\,\mathbb{E}[X]+c\,\mathbb{E}[Y]+d$, anche quando $X$ e
$Y$ dipendono l'una dall'altra. Per la varianza valgono invece
$\mathrm{Var}(aX+d)=a^2\mathrm{Var}(X)$ e, per variabili indipendenti,
$\mathrm{Var}(X+Y)=\mathrm{Var}(X)+\mathrm{Var}(Y)$; in generale si aggiunge il
termine $2\,\mathrm{Cov}(X,Y)$. Per il dado si ha
$\mathbb{E}[X^2]=\tfrac{91}{6}\approx 15{,}17$, quindi
$\mathrm{Var}(X)=15{,}17-3{,}5^2\approx 2{,}92$ e $\sigma\approx 1{,}71$.

La varianza $\mathrm{Var}(X)$ è una proprietà della *distribuzione*, e per il
dado la si calcola perché la distribuzione è nota. Sui dati reali la
distribuzione non è nota, e la varianza si stima da un campione
$x_1,\dots,x_n$; la stima è un oggetto diverso, che si indica con $s^2$ e non
con $\mathrm{Var}(X)$. La media degli scarti quadratici
$\frac{1}{n}\sum_i (x_i-\bar x)^2$ sottostima sistematicamente $\sigma^2$,
perché $\bar x$ è calcolata sugli stessi dati e quindi si adatta a essi.
Dividendo per $n-1$ (**correzione di Bessel**) lo stimatore diventa non
distorto:

$$
s^2 = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2 .
$$

Questi fatti si formulano con precisione nel linguaggio degli **stimatori**.
Uno stimatore è una funzione $\hat\theta$ del campione che serve a stimare un
parametro $\theta$ della distribuzione. La sua **distorsione** (*bias*) è
$\operatorname{bias}(\hat\theta)=\mathbb{E}[\hat\theta]-\theta$, la sua
varianza misura quanto cambia da un campione all'altro, e l’**errore quadratico
medio** si scompone nella somma dei due contributi,
$\mathbb{E}[(\hat\theta-\theta)^2]=\operatorname{bias}(\hat\theta)^2+\mathrm{Var}(\hat\theta)$.

Per campioni i.i.d. la correzione di Bessel si giustifica in due righe, una
volta noto che $\mathrm{Var}(\bar x)=\sigma^2/n$ (conseguenza delle due regole
sulla varianza di una somma e di un multiplo). Da $\sum_i(x_i-\bar
x)^2=\sum_i(x_i-\mu)^2-n(\bar x-\mu)^2$ segue infatti
$\mathbb{E}\big[\sum_i(x_i-\bar x)^2\big]=n\sigma^2-n\,\mathrm{Var}(\bar
x)=(n-1)\sigma^2$. Uno stimatore non distorto, però, non è necessariamente il
migliore. Su dati gaussiani, ad esempio, il divisore $n$ dà un errore
quadratico medio più piccolo del divisore $n-1$, e il divisore $n+1$ uno più
piccolo ancora. La non distorsione, inoltre, non si conserva sotto
trasformazioni non lineari: per la disuguaglianza di Jensen, $s=\sqrt{s^2}$
sottostima $\sigma$.

Il divisore $n$ è quello della massima verosimiglianza gaussiana, il criterio
che sceglie i parametri che rendono più probabili i dati osservati. Annullando
le derivate di
$-\frac{n}{2}\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_i(x_i-\mu)^2$ si
trovano infatti $\hat\mu=\bar x$ e $\hat\sigma^2=\frac1n\sum_i(x_i-\bar x)^2$.
Ne segue che la massima verosimiglianza non garantisce stimatori non distorti.

Le librerie adottano convenzioni diverse, e prima di confrontare due numeri
bisogna sapere quale usano: `np.var` e `StandardScaler` di scikit-learn
dividono per $n$ (`ddof=0`), mentre `torch.var` divide per $n-1$
(`correction=1`). Su otto osservazioni la varianza calcolata con $n-1$ supera
del $14\%$ quella calcolata con $n$, e la deviazione standard la supera del
$7\%$; su diecimila osservazioni la differenza è trascurabile.

`````

## Due distribuzioni che tornano spesso

Fra le molte distribuzioni, due ricorrono continuamente. La **Bernoulli**
descrive una singola prova con due esiti, "sì" o "no"; la **normale** (o
gaussiana) descrive le grandezze che sono somme di molti piccoli contributi
indipendenti.

```{figure} ../figures/curva-normale.svg
:name: fig-curva-normale
:alt: Curva a campana della distribuzione normale, con la media al centro e le bande a una e due deviazioni standard evidenziate.
:width: 85%

La distribuzione normale, indicata con $\mathcal{N}(\mu,\sigma^2)$. Le due
lettere greche sono il centro della campana ($\mu$, «mu») e la sua deviazione
standard ($\sigma$, «sigma»), cioè quanto i valori si allontanano in genere dal
centro. Nella sigla il secondo parametro compare al quadrato perché per
tradizione si indica la varianza e non la deviazione standard; la larghezza che
si vede nel disegno resta $\sigma$. Circa il $68\%$ della probabilità cade
entro $\mu\pm\sigma$, e circa il $95\%$ entro $\mu\pm 2\sigma$.
```

`````{tab} Elementare

Una Bernoulli è una moneta, eventualmente truccata, che dà $1$ (successo) con
probabilità $p$ e $0$ con probabilità $1-p$. Serve a descrivere qualunque esito
con due sole possibilità, come click o non click, spam o non spam.

La normale, detta anche gaussiana dal nome del matematico Carl Friedrich Gauss,
è la celebre curva a campana di {numref}`fig-curva-normale`. È simmetrica, con
la maggior parte dei valori raccolti attorno alla media $\mu$ e code che si
assottigliano ai lati. Per la normale vale una regola pratica molto utile,
detta "68–95": circa il $68\%$ dei casi cade entro una deviazione standard
dalla media ($\mu\pm\sigma$), e circa il $95\%$ entro due
($\mu\pm 2\sigma$). In natura la campana si incontra dappertutto: nelle
altezze, negli errori di misura, nel rumore.

Il motivo è un risultato chiamato **teorema del limite centrale**. Se una
grandezza è la *somma* di molti contributi casuali e indipendenti fra loro, e
nessuno di essi è enormemente più grande di tutti gli altri messi insieme, la
somma ha una distribuzione simile a una campana, qualunque sia la forma dei
singoli contributi. L'altezza di una persona, ad esempio, è la somma di
centinaia di piccoli effetti (geni, alimentazione, salute da bambino), e si
distribuisce a campana; lo stesso vale per l'errore di uno strumento, che è la
somma di molte imprecisioni minuscole.

Anche il totale di tre dadi è una somma di questo tipo. Il risultato di un
singolo dado non ha niente della campana: tutte le facce sono ugualmente
probabili, e il suo grafico sarebbe piatto. Il totale dei tre dadi, invece, ha
già la forma di una campana.

Il teorema garantisce che, sommando abbastanza contributi, prima o poi la
campana compare. [Non dice però *quanto in fretta*]{.pt-matita}: con i dadi
bastano tre addendi, ma con contributi molto asimmetrici, come un evento che
capita una volta su cento, non ne bastano nemmeno trenta, e la campana non si
vede ancora.

`````

`````{tab} Superiore

La Bernoulli$(p)$ ha $P(X{=}1)=p$, valore atteso $\mathbb{E}[X]=p$ e varianza
$\mathrm{Var}(X)=p(1-p)$. La normale $\mathcal{N}(\mu,\sigma^2)$ ha densità

$$
f(x)=\frac{1}{\sigma\sqrt{2\pi}}\;
\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right),
$$

dove $\mu$ è la media (il centro della campana) e $\sigma$ la deviazione
standard (la sua larghezza). La ragione della sua diffusione è il teorema del
limite centrale (de Moivre, Laplace, poi Lyapunov). Siano $X_1,\dots,X_n$
variabili i.i.d. con media $\mu$ e varianza $\sigma^2$ finita e non nulla, e
sia $S_n = X_1 + \dots + X_n$: la somma standardizzata
$(S_n - n\mu)/(\sigma\sqrt{n})$ converge in distribuzione a $\mathcal{N}(0,1)$,
*quale che sia* la distribuzione di partenza. In pratica, per $n$ grande, $S_n$
si approssima bene con $\mathcal{N}(n\mu,\,n\sigma^2)$. Per variabili
indipendenti ma non identicamente distribuite servono condizioni ulteriori,
come quella di Lindeberg o quella di Lyapunov.

Per questo gli errori di misura si modellano come gaussiani. Lo stesso accade
in una rete neurale larga all'inizializzazione: le pre-attivazioni di
uno strato, che sono somme di molti contributi indipendenti, tendono a essere
gaussiane qualunque sia la distribuzione dei pesi, purché abbia media nulla e
varianza finita. Il teorema, invece, non spiega la scelta della distribuzione
con cui si inizializzano i pesi. Gli schemi standard ne derivano la varianza,
in modo da conservare la scala delle attivazioni da uno strato all'altro, ma
non la famiglia: il default di PyTorch, infatti, campiona da un'uniforme e non
da una normale.

[Il teorema garantisce la convergenza, ma non ne dà la velocità]{.pt-matita}:
della velocità si occupa un risultato distinto. La disuguaglianza di
Berry–Esseen fornisce una maggiorazione grossolana,
$\sup_z |F_n(z)-\Phi(z)| \le C\,\rho_3 / (\sigma^3\sqrt{n})$, dove $F_n$ è la
funzione di ripartizione della somma standardizzata, $\Phi$ quella della
normale standard, $C$ una costante universale minore di un mezzo, indipendente
dalla distribuzione di partenza, e $\rho_3 = \mathbb{E}|X-\mu|^3$. La distanza
decresce dunque come $1/\sqrt{n}$.

Il coefficiente della maggiorazione, però, contiene un momento terzo assoluto,
che non distingue una sola coda lunga da due code lunghe simmetriche. Le due
situazioni si distinguono con lo sviluppo di Edgeworth, il cui primo termine
correttivo è proporzionale all’asimmetria e si annulla quando la distribuzione
di partenza è simmetrica. A parità di tutto il resto, quindi, è l'asimmetria a
determinare il termine dominante.

Per misurare la distanza fra due distribuzioni si usa la statistica di
Kolmogorov–Smirnov (KS), cioè il massimo scarto fra le due funzioni di
ripartizione; qui la si applica alla somma standardizzata, confrontata con la
normale. Per la somma di tre dadi, che ha asimmetria nulla, la KS vale
$0{,}069$, ma quasi tutto il valore è dovuto alla discretezza. La somma,
infatti, assume solo valori interi, il salto massimo della sua ripartizione è
$27/216=0{,}125$, e metà di quel salto, $0{,}0625$, è il minimo a cui la KS può
scendere nel confronto con una normale continua. Con la correzione di
continuità la distanza scende a $0{,}010$.

Per una lognormale con $\mu=0$ e $\sigma=2$, asimmetrica e continua, la
distanza a $n=30$ è ancora $0{,}27$, stimata su quattrocentomila somme
simulate. Per una Bernoulli$(0{,}01)$, a $n=30$ vale $0{,}449$, e qui è dovuta
interamente alla discretezza: la somma concentra il $74\%$ della massa nello
zero, la ripartizione salta da $0$ a $0{,}74$, la normale in quel punto vale
$0{,}29$, e lo scarto massimo sta tutto in quel salto. Dei tre casi, quello dei
dadi resta il più favorevole.

```python
import numpy as np
from itertools import product
from scipy.stats import binom, norm

def ks_interi(k, p, media, sd, continuita=False):
    """Distanza di Kolmogorov-Smirnov fra la ripartizione di una variabile a
    valori interi e la normale con la stessa media e varianza (con
    continuita=True si confronta con la normale spostata di mezza unità)."""
    F = np.cumsum(p)
    if continuita:
        return np.abs(F - norm.cdf((k + 0.5 - media) / sd)).max()
    Phi = norm.cdf((k - media) / sd)
    return max(np.abs(F - Phi).max(), np.abs(F - p - Phi).max())

# tre dadi: i 216 esiti si enumerano tutti
somme = np.array([sum(t) for t in product(range(1, 7), repeat=3)])
k, c = np.unique(somme, return_counts=True)
p, sd = c / c.sum(), np.sqrt(3 * 35 / 12)
print("tre dadi:", round(ks_interi(k, p, 10.5, sd), 3),
      "| mezzo salto massimo:", round(p.max() / 2, 4),
      "| con la continuità:", round(ks_interi(k, p, 10.5, sd, True), 3))

# trenta Bernoulli(0,01): la somma è binomiale, e si calcola esatta
k = np.arange(31)
p = binom.pmf(k, 30, 0.01)
print("trenta Bernoulli(0,01):",
      round(ks_interi(k, p, 0.3, np.sqrt(30 * 0.01 * 0.99)), 3),
      "| P(somma = 0):", round(p[0], 3))

# trenta lognormali, il cui logaritmo è N(0, 2^2): 400 000 somme simulate
rng = np.random.default_rng(0)
media, var = np.exp(2.0), (np.exp(4.0) - 1) * np.exp(4.0)
S = sum(rng.lognormal(0.0, 2.0, size=400_000) for _ in range(30))
z = np.sort((S - 30 * media) / np.sqrt(30 * var))
F = np.arange(1, z.size + 1) / z.size
print("trenta lognormali:", round(max((F - norm.cdf(z)).max(),
                                      (norm.cdf(z) - F + 1 / z.size).max()), 2))
```

```text
tre dadi: 0.069 | mezzo salto massimo: 0.0625 | con la continuità: 0.01
trenta Bernoulli(0,01): 0.449 | P(somma = 0): 0.74
trenta lognormali: 0.27
```

`````

Il teorema del limite centrale si comprende meglio vedendolo all'opera.

```{figure} ../figures/limite-centrale.gif
:name: fig-limite-centrale
:alt: "Animazione: a sinistra le sei facce di un dado, tutte della stessa altezza; a destra un istogramma delle somme di tre dadi che si riempie lotto dopo lotto e assume la forma di una campana, su cui compare la curva normale prevista dalla teoria."
:width: 90%

La distribuzione di un dado è piatta, perché nessuna faccia è più probabile di
un'altra. Eppure la somma di tre dadi, ripetuta seicento volte, si dispone
lungo una campana. La curva sovrapposta è la campana che il teorema prevede
prima ancora di lanciare i dadi, centrata sulla somma media dei tre e con la
larghezza che ne segue: non è stata disegnata sopra le barre dopo i lanci, e i
dadi la confermano.
```

La {numref}`fig-limite-centrale` mostra due cose. La prima è che la campana
compare anche partendo da una distribuzione piatta come quella di un dado
singolo: è questo il senso di «qualunque sia la forma dei singoli contributi».

La seconda è che bastano tre addendi, ma per una proprietà del dado più che del
teorema. Il dado è simmetrico, senza una coda più lunga dell'altra, e la
simmetria fa comparire in fretta la campana: per questo il caso più «piatto» è
anche il più facile.

Lo stesso fenomeno si osserva con le monete, il caso che ricorre più
spesso nel machine learning: il conteggio dei successi in una serie di prove
indipendenti con esito «sì» o «no».

```{figure} ../figures/gaussiana-ovunque-distribuzioni-ai.svg
:name: fig-conteggio-successi
:alt: "Istogramma del numero di teste su venti lanci di una moneta equa: una serie di barre discrete, più alte al centro attorno a dieci e via via più basse verso gli estremi. Sovrapposta alle barre, la curva normale con la stessa media e la stessa varianza le segue quasi esattamente."
:width: 90%

Barre discrete e curva continua. Il conteggio dei successi può assumere solo
valori interi, eppure con venti prove la campana continua lo approssima già
bene.
```

L'accordo mostrato in {numref}`fig-conteggio-successi` giustifica una pratica
diffusa. Per valutare un modello lo si prova su un gruppo di esempi tenuti da
parte e mai visti durante l'addestramento (il *test set*), e si calcola la
percentuale di risposte esatte, che prende il nome di **accuratezza**.

Il numero di risposte esatte su prove indipendenti è una somma di Bernoulli,
come il numero di teste, e quindi lo si può approssimare con una campana.
L'approssimazione richiede che le prove siano abbastanza numerose e che la
quota di risposte esatte non sia troppo vicina a zero o a uno; una regola
pratica chiede che $n\,p(1-p)$ valga almeno una decina, dove $n$ è il numero di
prove e $p$ la quota di risposte esatte. Su questa approssimazione si fondano
gli intervalli di confidenza, e quando il modello è molto buono smette di
valere: con cento esempi e il $98\%$ di risposte esatte, il margine calcolato
con la campana porta oltre il $100\%$.

## Aggiornare le credenze: il teorema di Bayes

Finora le probabilità sono state calcolate "in avanti", dalla causa
all'effetto. Spesso, però, il problema è rovesciato: si osserva un effetto e si
vuole risalire alla causa. Di questo problema si occupò Thomas Bayes, il cui
saggio fu pubblicato postumo nel 1763.

`````{tab} Elementare

Un test cerca una malattia rara, che colpisce $1$ persona su $100$. Il test è
buono: individua il $99\%$ dei malati e dà un risultato sbagliato solo nel
$5\%$ dei sani. Il tuo risultato è positivo: quanto devi preoccuparti?

L'istinto risponde "molto", ma il calcolo dice un'altra cosa. Su $10\,000$
persone, $100$ sono malate, e $99$ di loro risultano positive; dei $9\,900$
sani, però, ben $495$ risultano positivi *per errore*. I positivi sono in tutto
$99+495=594$, e di questi solo $99$ sono malati, cioè circa il 17%. [Con una
malattia rara, la maggior parte dei positivi sono falsi allarmi]{.pt-matita}.

`````

`````{tab} Superiore

Per $P(B)>0$ la **probabilità condizionata** di $A$ dato $B$ è
$P(A\mid B)=P(A\cap B)/P(B)$, cioè la probabilità ricalcolata restringendo lo
spazio degli esiti a $B$. Due eventi sono **indipendenti** se
$P(A\cap B)=P(A)\,P(B)$; in altri termini, sapere che $B$ si è verificato non
cambia la probabilità di $A$. Per le variabili aleatorie si richiede la stessa
fattorizzazione per ogni coppia di valori, e la sigla «i.i.d.» significa
indipendenti e identicamente distribuite.

Se $B_1,\dots,B_k$ formano una partizione dello spazio degli esiti, vale la
**legge della probabilità totale**, $P(A)=\sum_j P(A\mid B_j)\,P(B_j)$.
Scrivendo $P(A\cap B)$ nei due modi possibili si ottiene il **teorema di
Bayes**, che lega fra loro le probabilità condizionate nei due versi:

$$
P(A\mid B)=\frac{P(B\mid A)\,P(A)}{P(B)} .
$$

Per un test diagnostico, con $A$ = «malato» e $B$ = «positivo», prevalenza
$P(A)=0{,}01$, sensibilità $P(B\mid A)=0{,}99$ e tasso di falsi positivi
$P(B\mid A^c)=0{,}05$, il denominatore vale
$P(B)=0{,}99\cdot 0{,}01+0{,}05\cdot 0{,}99=0{,}0594$, da cui

$$
P(A\mid B)=\frac{0{,}99\cdot 0{,}01}{0{,}0594}\approx 0{,}167 .
$$

[Il risultato è dominato dalla prevalenza $P(A)$, cioè dalla probabilità a
priori (*prior*)]{.pt-matita}, e per questo nessun classificatore va giudicato
dalla sola accuratezza quando le classi sono fortemente sbilanciate.

`````

La diffusione della malattia conta più della qualità del test, e lo si vede
cambiando quel dato. Teniamo lo stesso test, che individua il $99\%$ dei malati
e sbaglia sul $5\%$ dei sani, e rendiamo la malattia dieci volte più rara: una
persona su mille invece di una su cento.

```{figure} ../figures/teorema-bayes-test-medici.svg
:name: fig-bayes-test
:alt: "Diagramma ad albero su una popolazione di 10.000 persone sottoposte a screening, con prevalenza dello 0,1%: si dividono in 10 malate e 9.990 sane. Delle 10 malate, il 99% risulta positivo, circa 10 positivi veri e nessun falso negativo. Delle 9.990 sane, il 5% risulta positivo per errore, circa 500 falsi positivi, e le restanti 9.490 negative. In basso il conto: su circa 510 positivi totali, i malati veri sono 10, cioè circa il 2%."
:width: 96%

Lo stesso test su una malattia dieci volte più rara. I falsi positivi cambiano
poco, perché vengono dai sani, che sono tanti; i positivi veri invece
diminuiscono, e la probabilità di essere malati crolla dal $17\%$ al $2\%$.
Nel disegno compaiono due termini tecnici: la **prevalenza** è la diffusione
della malattia nella popolazione (qui una persona su mille, lo $0{,}1\%$), e il
**falso negativo** è il caso opposto del falso allarme, cioè un malato a cui il
test dice che sta bene.
```

Fra l'esempio di prima e {numref}`fig-bayes-test` il test è rimasto identico,
ed è cambiato soltanto il numero dei malati. Per questo la stessa prova
diagnostica va interpretata in modo diverso in uno screening di massa e in un
reparto ospedaliero, dove chi arriva è già stato selezionato in base ai
sintomi.

## La legge dei grandi numeri: perché servono tanti dati

Un casinò perde soldi in continuazione: a ogni tavolo di roulette qualcuno
vince, e il banco paga. Eppure la roulette non manda in rovina il casinò. Su una
singola puntata il margine del banco è minuscolo e domina il caso, ma su milioni
di puntate il guadagno medio per puntata si avvicina al margine, e le
oscillazioni relative si restringono.

```{figure} ../figures/grandi-numeri-tanti-dati.svg
:name: fig-legge-grandi-numeri
:alt: "Grafico della media osservata al crescere del numero di prove: nelle prime decine oscilla ampiamente sopra e sotto il valore vero, poi le oscillazioni si restringono progressivamente e la curva si assesta sulla linea orizzontale del valore atteso, senza però toccarla esattamente. Due linee punteggiate a imbuto racchiudono le oscillazioni e portano l'etichetta «errore tipico circa uno diviso radice di n»."
:width: 92%

Le oscillazioni non spariscono, ma si restringono: nessun numero di prove, per
quanto grande, rende la media *uguale* al valore vero.
```

La forma a imbuto di {numref}`fig-legge-grandi-numeri` determina quanti esempi
servono per valutare un modello. L'imbuto si stringe più lentamente di quanto
si vorrebbe, perché l'incertezza diminuisce con la radice quadrata del numero
di prove, e non in proporzione a esso. [Per dimezzare l'incertezza, quindi, non
basta il doppio delle prove: ne servono quattro volte tante]{.pt-matita},
perché deve raddoppiare la radice, e $\sqrt{400}=20$ è il doppio di
$\sqrt{100}=10$. La regola vale ogni volta che si misura qualcosa su un
campione.

`````{tab} Elementare

Se ripeti molte volte lo stesso esperimento casuale, la media delle
osservazioni si avvicina sempre di più al valore atteso. Su $10$ lanci di una
moneta equa, per esempio, $7$ teste non stupiscono nessuno, mentre su $10\,000$
lanci il $70\%$ di teste è così improbabile che concluderesti, con ragione,
che la moneta è truccata.

Il caso, però, non si compensa: si diluisce. Dopo dieci teste di fila la moneta
non "deve" una croce, e il lancio successivo resta al 50 e 50. Le dieci teste
iniziali pesano invece sempre meno via via che i lanci si accumulano, finché
nella media diventano irrilevanti.

Questa garanzia si fonda su due condizioni, che possono venire meno in modi
diversi. La prima è che le osservazioni siano indipendenti, cioè che nessuna
influenzi le altre. Se le prime recensioni di un ristorante sono entusiaste, ad
esempio, chi scrive dopo le ha lette e si adegua, e mille voti raccolti così non
valgono mille pareri raccolti separatamente.

La seconda è che le osservazioni vengano tutte dalla stessa distribuzione,
senza mescolare fenomeni diversi. Mille recensioni scritte dagli amici del
ristoratore misurano l'amicizia e non la cucina, e sommarle a quelle dei
clienti produce una media di due cose diverse.

Se viene meno l'una o l'altra condizione, la garanzia nella sua forma semplice
non vale più. Ne esistono versioni per dati dipendenti, ma richiedono
condizioni che una raccolta fatta male non soddisfa. Per questo altri dati,
raccolti nello stesso modo, non correggono quelli raccolti male.

`````

`````{tab} Superiore

Siano $X_1,\dots,X_n$ variabili i.i.d. con media $\mu=\mathbb{E}[X]$ finita. La
media campionaria $\bar{X}_n=\frac{1}{n}\sum_i X_i$ converge a $\mu$ sia in
probabilità (**legge debole**) sia quasi certamente (**legge forte**).

Al machine learning interessa soprattutto la velocità della convergenza. Se
$\mathrm{Var}(X)=\sigma^2$, allora

$$
\mathrm{Var}(\bar{X}_n)=\frac{\sigma^2}{n},
\qquad
\text{deviazione standard} = \frac{\sigma}{\sqrt{n}} .
$$

L'errore decresce come $1/\sqrt{n}$ e non come $1/n$, e per dimezzare
l'incertezza servono quattro volte i dati. Il risultato vale per qualunque
grandezza stimata come media di osservazioni indipendenti, e quindi per ogni
metrica che sia una media sugli esempi di un test set, come l'accuratezza.
L'errore di un modello addestrato segue invece curve di apprendimento proprie,
con esponenti che dipendono dal compito e in genere sono più piccoli di $1/2$
{cite}`kaplan2020scaling`; la tendenza ai rendimenti decrescenti, però, è la
stessa.

Nella pratica l'ipotesi i.i.d. è quella violata più spesso, ad esempio da dati
correlati nel tempo, da esempi duplicati o da campioni raccolti da una sola
fonte. Quando non vale, $n$ conta molto meno di quanto suggerisca il conteggio
delle righe.

`````

## Quanto fidarsi di una stima: gli intervalli di confidenza

Un modello nuovo raggiunge l’$87{,}2\%$ di accuratezza sul test set, mentre il
vecchio si fermava all’$86{,}8\%$, e il gruppo di lavoro festeggia. Se però il
test set ha $500$ esempi, quattro decimi di punto corrispondono a due sole
risposte esatte in più.

```{figure} ../figures/intervalli-di-confidenza.svg
:name: fig-intervalli-confidenza
:alt: "Tre modelli su un asse dell'accuratezza da 72 a 92 per cento, ciascuno con la sua stima puntuale e una barra d'errore. Il modello A sta all'87,2% e il modello B all'86,8%: le loro barre si sovrappongono quasi per intero, e una nota dice che con intervalli sovrapposti non c'è un vincitore. Il modello C sta al 78,0%, con la barra molto più in basso, che con le altre due non si sovrappone."
:width: 90%

Le tre misure con la loro incertezza. A e B non si possono distinguere, perché
la differenza fra loro è più piccola della precisione della misura; C, invece,
è peggiore.
```

{numref}`fig-intervalli-confidenza` mostra che [una barra d'errore permette di
rispondere «non lo so»]{.pt-matita}. Senza le barre si può sempre stilare una
classifica, che sembra informativa anche quando ordina differenze dovute al
caso; con le barre, invece, alcune coppie restano a pari merito, e questa è la
risposta corretta.

`````{tab} Elementare

Un istituto di sondaggi intervista mille persone e trova il candidato A al
$47{,}2\%$. Nessun giornale serio pubblica quel numero da solo: accanto si
riporta il **margine d'errore**, e con mille intervistati quel $47{,}2\%$ va
letto come «un valore fra il $44\%$ e il $50\%$». L'istituto, infatti, non ha
raccolto l'opinione di tutti gli elettori, ma ne ha scelti mille a caso, che
formano un **campione**, e da quelli stima il valore vero, che si conoscerà
solo la sera dello spoglio.

Provare un modello su $500$ esempi equivale a sondare $500$ elettori. L’$87\%$
di risposte esatte del modello nuovo è il risultato del suo sondaggio, e
l'elezione non arriverà mai: nessuno vedrà come si comporterebbe il modello su
tutti i casi possibili.

Il sondaggista calcola il margine a mente. Parte da un candidato al $50\%$, il
caso in cui gli intervistati sono più divisi e la stima oscilla di più. Lì il
margine è circa $100/\sqrt{n}$ punti con $n$ intervistati, perché l'incertezza
di una media diminuisce come uno diviso la radice del numero di prove (è la
legge dei grandi numeri). Con $500$ intervistati, $\sqrt{500}$ è poco più di
$22$, e il margine è quindi di circa $4{,}5$ punti.

Poi riduce il margine, perché lontano dal $50\%$ la stima oscilla meno: quando
quasi tutti la pensano allo stesso modo, due campioni diversi danno risultati
simili. Con la quota dell’$87\%$ procede così. Moltiplica la quota per
la quota opposta, $0{,}87 \times 0{,}13 = 0{,}113$: è la variabilità di una
singola risposta, massima quando le due risposte sono alla pari e nulla quando
tutti rispondono allo stesso modo. Ne estrae la radice, $0{,}34$. La divide per
$0{,}5$, che è il valore dato dallo stesso calcolo al $50\%$ (la radice di un
mezzo per un mezzo): $0{,}34$ diviso $0{,}5$ fa circa due terzi (all’$80\%$
verrebbe $0{,}8$, al $93\%$ circa la metà). Infine moltiplica i $4{,}5$ punti
per due terzi, e ottiene un margine di tre punti.

Tenuto conto del margine, l'accuratezza del modello nuovo sta quindi fra
l’$84\%$ e il $90\%$, quella del vecchio fra l’$83{,}8\%$ e l’$89{,}8\%$. I due
intervalli si sovrappongono quasi del tutto, e i quattro decimi di punto di
vantaggio sono compatibili con il **rumore**, il nome che si dà alla parte di
un risultato che dipende dal caso e non dalla qualità del modello.

Per ridurre il margine l'istituto deve intervistare molte più persone, perché
nel calcolo c'è una radice quadrata. Un test set di $5\,000$ esempi porta il
margine a circa $\pm 1$ punto, uno di $50\,000$ a $\pm 0{,}3$. Il calcolo con
la radice, però, vale soltanto per i sondaggi ordinari: in un paese di poche
decine di elettori, o con un candidato dato al $99\%$ o all’$1\%$, dà
risultati sbagliati, e chi fa sondaggi ricorre a formule specifiche.

Accanto al margine si riporta di solito anche un $95\%$, che descrive il metodo
dell'istituto e non il singolo sondaggio. Il risultato delle urne è già
determinato, e o cade dentro il margine o ne resta fuori. Il $95\%$ indica
quante volte l'istituto indovina lavorando in quel modo: su venti sondaggi, in
media diciannove contengono il valore vero e uno lo manca, e nessuno può dire
quale sia quello sbagliato.

Quando due candidati restano a pari merito, l'istituto torna dalle stesse
persone e chiede a ciascuna quale dei due preferisce. Chi li apprezza entrambi,
o non sopporta né l'uno né l'altro, non cambia il confronto, che si decide
sulle persone che li giudicano in modo diverso.

Allo stesso modo, due modelli provati sugli stessi $500$ esempi danno la stessa
risposta quasi ovunque, e la differenza fra loro sta negli esempi in cui uno
risponde giusto e l'altro sbaglia. Se quegli esempi si dividono quasi a metà
fra i due modelli, il pari merito è confermato. Se invece quasi sempre ha
ragione lo stesso modello, il suo vantaggio è reale anche con i margini
sovrapposti, perché il confronto fra due margini è prudente per costruzione e
può nascondere qualche differenza vera.

`````

`````{tab} Superiore

Per una proporzione $\hat{p}$ stimata su $n$ prove indipendenti, l’**errore
standard** è $\sqrt{\hat{p}(1-\hat{p})/n}$ e l'intervallo di Wald al livello
$95\%$ è

$$
\hat{p} \pm 1{,}96\,\sqrt{\frac{\hat{p}(1-\hat{p})}{n}} .
$$

Con $\hat{p}=0{,}872$ e $n=500$: errore standard $\approx 1{,}49$ punti,
margine $\approx 2{,}93$ punti, intervallo $[84{,}3\%,\ 90{,}1\%]$.

Il livello "95%" non significa che il valore vero abbia il $95\%$ di
probabilità di cadere in *questo* intervallo: il valore vero è un numero fisso,
e l'intervallo lo contiene oppure no. Significa che la *procedura*, ripetuta su
molti campioni, produce intervalli che contengono il valore vero nel $95\%$ dei
casi. Si tratta quindi di una proprietà del metodo, e non del singolo
risultato.

L'intervallo di Wald è inaffidabile quando $n$ è piccolo o $\hat p$ è vicino a
$0$ o a $1$: con $\hat p=0{,}98$ e $n=100$, ad esempio, va da $95{,}3\%$ a
$100{,}7\%$. In questi casi si usa l'intervallo di Wilson,
$\dfrac{\hat p+z^2/2n\pm
z\sqrt{\hat p(1-\hat p)/n+z^2/4n^2}}{1+z^2/n}$, che qui va da $93{,}0\%$ a
$99{,}4\%$, oppure quello esatto di Clopper-Pearson.

Quando si confrontano due modelli sullo stesso test set gli errori sono
appaiati, e il confronto fra i due intervalli è conservativo: può nascondere
differenze reali, come nel caso di $90\%$ contro $86\%$ su $500$ esempi, che
dà intervalli sovrapposti. Il test adatto è quello di McNemar
{cite}`mcnemar1947note`, che considera soltanto gli esempi su cui i due modelli
dissentono. Siano $b$ gli esempi classificati correttamente solo dal primo
modello e $c$ quelli classificati correttamente solo dal secondo: sotto $H_0$
la statistica $(b-c)^2/(b+c)$ ha distribuzione approssimativamente
$\chi^2_1$; in alternativa si usa il test binomiale esatto su $b$, con $b+c$
prove e probabilità $1/2$. Con $b=30$ e $c=10$ il $p$ esatto è $0{,}002$.

`````

## Escludere il caso: l'ipotesi nulla e il p-value

Un intervallo di confidenza permette di rispondere «non lo so». Prima o poi,
però, qualcuno chiede una risposta netta: questo modello è migliore dell'altro,
sì o no? Questa serie di dati è cambiata rispetto al mese scorso, sì o no? Una
risposta netta si può dare, a condizione di dichiarare con quale frequenza si
accetta che sia sbagliata.

`````{tab} Elementare

Una moneta lanciata cento volte dà sessanta teste. È truccata?

Il procedimento della statistica sorprende chi lo incontra per la prima volta,
perché comincia dalla risposta che vorrebbe scartare: suppone che la moneta
sia onesta, e valuta quanto sarebbe strano, in quel caso, un risultato di
sessanta teste contro quaranta croci. Questa supposizione si chiama
**ipotesi nulla**. La si
adotta non perché la si ritenga vera, ma perché è l'unica su cui si sanno fare
i calcoli. L'ipotesi «onesta», infatti, fissa i numeri da aspettarsi, mentre
«truccata» non dice niente di preciso: una moneta truccata al cinquantacinque
per cento e una truccata al novanta si comportano in modo molto diverso.

Un primo calcolo a mente si fa con la regola 68–95, secondo cui circa il $95\%$
dei casi cade entro due deviazioni standard dal centro di una campana. Su cento
lanci di una moneta onesta il numero di teste si concentra attorno a
cinquanta, e la deviazione standard, cioè la larghezza della campana, è la
radice di un quarto del numero dei lanci (un quarto perché ogni lancio
contribuisce con la quota di teste moltiplicata per la quota opposta, un mezzo
per un mezzo). Un quarto di cento fa venticinque, e la sua radice è cinque
teste. Sessanta teste stanno quindi due deviazioni standard sopra il centro, e
un risultato più lontano di così, da una parte o dall'altra, capita circa
cinque volte su cento.

Quel «circa», però, non basta, perché la soglia con cui si decide, come si
vedrà fra poco, è proprio cinque su cento.
La campana approssima un calcolo che si può fare in modo esatto, contando
quante file di cento lanci hanno sessanta teste o più. Una moneta onesta
produce uno sbilanciamento di sessanta teste o più (oppure di quaranta o meno)
$57$ volte su mille: la probabilità è $0{,}057$. La regola a mente dava dunque
l'ordine di grandezza giusto, ma a decidere è la cifra esatta.

Questo numero, che dice quanto spesso il solo caso produrrebbe un risultato
strano almeno quanto quello osservato, si chiama $p$, o $p$-value. È una $p$
diversa da quella che indicava la probabilità di ottenere testa: quella era una
proprietà *della moneta*, questa è una proprietà della *prova* appena eseguita.

Si contano anche i risultati con quaranta teste o meno perché la domanda era
«è truccata?», e non «è truccata a favore di testa?». Chi sceglie il verso dopo
aver visto il risultato si concede due occasioni di denunciare il trucco invece
di una, e quella in più gli fa accusare anche monete oneste.

[Chi esegue la prova con rigore stabilisce prima dei lanci quanto piccolo debba
essere $p$ per abbandonare l'ipotesi nulla]{.pt-matita}. Per convenzione la
soglia è cinque su cento, e quel numero non misura la forza della prova, ma
indica quanto spesso si accetta di accusare una moneta onesta. In questo caso
$p$ vale $0{,}057$, appena sopra la soglia, e la moneta non viene accusata: per
accusarla ci sarebbero volute sessantuno teste.

Il verdetto può sbagliare in due modi. Il primo è accusare una moneta onesta, e
la frequenza di questo errore è stata fissata in anticipo con la soglia. Il
secondo è lasciar passare una moneta truccata, e capita tanto più spesso quanto
meno si è lanciato: con venti lanci e dodici teste, per esempio, $p$ vale
$0{,}503$, e con una prova così breve la stessa proporzione di teste non dice
più niente. Non accusare la moneta, quindi, non significa assolverla.

I due errori sono legati fra loro: rendere più severa la soglia per accusare
lascia passare più monete truccate, e viceversa. A parità di prova, l'unico
modo di ridurli entrambi è lanciare la moneta più volte.

Resta da evitare l'interpretazione sbagliata di $p$, che è anche la prima che
viene in mente: $p$ non è la probabilità che la moneta sia onesta. Per
calcolare quella servirebbe sapere quante monete truccate sono in circolazione,
come nel teorema di Bayes applicato al test della malattia rara. $p$ risponde a
una sola domanda: se la moneta fosse onesta, quanto spesso vedrei un risultato
come questo?

`````

`````{tab} Superiore

Si fissano un'ipotesi nulla $H_0$ (la moneta è onesta, $\theta = 1/2$),
un'ipotesi alternativa $H_1$ e una statistica $T$ calcolata sui dati. Il
**$p$-value** è

$$
p = \Pr\big(T \text{ almeno estrema quanto } T_{\text{oss}} \;\big|\; H_0\big),
$$

dove $T_{\text{oss}}$ è il valore osservato e «almeno estrema» si intende nel
verso dell'alternativa (bilaterale, se conta lo sbilanciamento in entrambi i
sensi). Con $n = 100$ e $60$ successi la binomiale esatta dà $p = 0{,}057$,
calcolato come doppio della coda minore, che è la convenzione bilaterale più
diffusa. La variante che somma tutte le probabilità non superiori a quella
osservata qui dà lo stesso valore, perché la binomiale con $\theta = 1/2$ è
simmetrica.

La discretezza ha un effetto visibile nei numeri. I valori che $p$ può
assumere formano un insieme finito, e quindi il livello nominale $\alpha$ non è
quasi mai raggiunto esattamente. Con $n = 100$, per esempio, il rifiuto scatta
a partire da $61$ successi, e l'ampiezza effettiva del test (*size*) è
$0{,}035$ invece di $0{,}05$. In generale un test esatto su una statistica
discreta è conservativo, e una stima dei falsi positivi fatta con $\alpha$
nominale ne prevede più di quanti se ne osservino.

Il livello $\alpha$ si fissa prima di osservare i dati, e Neyman e Pearson
{cite}`neyman1933problem` gli hanno dato il significato ancora in uso: è la
frequenza con cui la procedura rifiuta $H_0$ quando $H_0$ è vera, cioè la
probabilità dell’**errore di prima specie**. L’**errore di seconda specie**
consiste nel non rifiutare l'ipotesi nulla quando è vera $H_1$; la sua
probabilità è $\beta$, e $1-\beta$ è la potenza del test. A test fissato,
ridurre una delle due probabilità aumenta l'altra, e per ridurle entrambe
occorre aumentare $n$.

Fra test e intervalli di confidenza vale una dualità, purché appartengano alla
stessa famiglia: rifiutare $H_0: \theta = \theta_0$ al livello $\alpha$
equivale a non trovare $\theta_0$ nell'intervallo di confidenza al $1-\alpha$
costruito con lo stesso metodo. L'intervallo di Wald e il test binomiale
esatto, ad esempio, non sono duali, e chi li combina trova casi in cui uno dei
due rifiuta e l'altro no. Con $n = 100$ accade per le sessanta teste
dell'esempio: l'intervallo di Wald esclude il valore della moneta onesta,
mentre il test esatto non rifiuta. Le coppie duali sono Clopper-Pearson con il
test binomiale esatto, Wald con il test $z$ che stima l'errore standard dalla
proporzione osservata, e Wilson con il test $z$ che lo calcola sotto $H_0$.
Test e intervallo esprimono la stessa informazione in due forme, ma
l'intervallo dice in più *quali* valori restano compatibili con i dati.

Sull'interpretazione del $p$-value l'American Statistical Association ha
ritenuto necessario pubblicare una dichiarazione in sei principi
{cite}`wasserstein2016asa`. Il primo dice che cosa il $p$-value misura: quanto
i dati siano incompatibili con un modello statistico specificato. Il secondo
dice che cosa non misura: né la probabilità che l'ipotesi studiata sia vera, né
la probabilità che i dati siano stati prodotti dal solo caso. Vieta cioè il
passaggio da $\Pr(\text{dati} \mid H_0)$ a $\Pr(H_0 \mid \text{dati})$, che
senza una probabilità a priori non si può compiere. Un altro principio riguarda
chi lo legge: nessuna conclusione dovrebbe basarsi soltanto sul fatto che un
$p$-value superi o non superi una soglia.

Il metodo può fallire già prima del calcolo. [Il $p$-value ha il significato
dichiarato solo se la statistica, il verso e la soglia sono stati scelti prima
di guardare i dati]{.pt-matita}. Chi prova più definizioni di errore, più
finestre temporali o più sottogruppi e riporta il risultato migliore ha
eseguito molti confronti, ma ne dichiara uno solo: da qui nasce il problema dei
confronti multipli.

`````

### Mille domande insieme: Bonferroni e le false scoperte

Spesso, però, le domande da porre sono molte. Un programma che sorveglia
un modello in uso controlla trecento grandezze e per ciascuna chiede «è
cambiata?»; uno studio di genetica misura ventimila geni; un banco di prova
confronta sessanta configurazioni della stessa rete. [La soglia adatta a una
domanda non è adatta a trecento domande]{.pt-matita}.

`````{tab} Elementare

Un ispettore riceve una scatola con mille monete, novecento oneste e cento
truccate, che dall'esterno non si distinguono. Le monete truccate danno testa il
sessantacinque per cento delle volte; se la dessero il sessanta per cento, come
mostra la moneta delle sessanta teste, in cento lanci si distinguerebbero a
fatica da quelle oneste. L'ispettore lancia ogni moneta cento volte e accusa
quelle troppo sbilanciate da una parte o dall'altra, con la solita soglia di
cinque su cento: da sessantuno teste in su, o da trentanove in giù.

Il problema si vede prima ancora di aprire la scatola. La soglia prevede cinque
accuse ingiuste ogni cento monete oneste, che su novecento monete fanno
quarantacinque. In realtà saranno una trentina, perché le teste sono un numero
intero e la soglia non si può centrare esattamente, ma che siano trenta o
quarantacinque la sostanza non cambia: nell'elenco delle monete accusate, lungo
un centinaio, decine di monete compaiono per caso, e chi lo legge non ha modo
di sapere quali.

Il primo rimedio rende la soglia più severa in proporzione al numero delle
domande: con mille monete l'ispettore richiede $0{,}05$ diviso mille, pari a
cinque su centomila. Ogni moneta onesta viene allora accusata cinque volte su
centomila; le oneste sono novecento, e novecento per cinque su centomila fa, in
media, meno di cinque centesimi di accusa ingiusta per scatola: un innocente
viene quindi accusato al più in una scatola su venti. La probabilità d'errore
torna a cinque su cento, ma riferita all’intera scatola invece che alla singola
moneta. È la correzione di **Bonferroni**, che è molto prudente: la soglia
diventa così severa che smettono di essere accusate anche quasi tutte le monete
truccate.

Il secondo rimedio cambia la garanzia, e si chiama procedura di
**Benjamini-Hochberg**. Invece di garantire «quasi certamente non accuso
nemmeno una moneta onesta», l'ispettore garantisce «fra le monete che accuso, in
media non più del cinque per cento sono oneste», e anzi qualcosa meno, tanto
meno quante più monete truccate ci sono nella scatola. La media è fatta su
molte scatole, perché su una scatola sola nessuno può garantire niente. È una
garanzia più debole, e per questo permette di accusare molte più monete.

L'ispettore ordina le mille monete dalla più sbilanciata alla meno
sbilanciata, e alla moneta che occupa il posto numero $k$ applica una soglia
pari a $k$ volte il cinque per cento diviso mille: alla prima cinque su
centomila, come Bonferroni; alla seconda il doppio; alla decima dieci volte
tanto; alla centesima cento volte tanto, che equivale al cinque per cento
diviso dieci. Scende lungo la fila fino all'ultima moneta che rientra nella
propria soglia, segna quel posto, e accusa quella moneta e tutte quelle che la
precedono nella fila.

Fra le accusate finisce così anche qualche moneta che, giudicata da sola, non
sarebbe stata accusata, e questo è voluto. Bonferroni giudica ogni moneta
separatamente, come se fosse l'unica; qui, invece, una moneta un po’ sospetta
viene accusata anche in base al gruppo in cui si trova: sopra di lei nella fila
ci sono decine di monete ancora più sbilanciate, e il solo caso non produce
decine di monete sbilanciate tutte insieme.

La grandezza che questa procedura tiene sotto controllo si chiama **tasso di
false scoperte** (*false discovery rate*), e «scoperta» è il nome che si dà a
un'accusa quando il colpevole non è una moneta, ma un gene o un guasto.

La scelta fra i due rimedi dipende da che cosa succede dopo l'accusa. Se ogni
segnalazione avvia un'azione costosa, e una segnalazione sbagliata ha
conseguenze gravi, la prudenza di Bonferroni è quella giusta. Se invece una
segnalazione avvia soltanto un controllo, e di controlli se ne possono fare a
decine, conviene tenere bassa la quota di controlli inutili piuttosto che
evitarne uno a ogni costo.

`````

`````{tab} Superiore

Con $m$ test simultanei, sia $V$ il numero di ipotesi nulle vere rifiutate
(falsi positivi) e $R$ il numero totale di rifiuti. Le due grandezze da
controllare sono

$$
\mathrm{FWER} = \Pr(V \ge 1),
\qquad
\mathrm{FDR} = \mathbb{E}\!\left[\frac{V}{R}\right]
$$

con $V/R$ posto uguale a $0$ quando $R = 0$. La FWER (*family-wise error
rate*) è la probabilità di commettere almeno un errore nell'intera famiglia di
test; la FDR (*false discovery rate*) è la frazione attesa di errori fra le
scoperte annunciate.

La correzione di Bonferroni confronta ogni $p$-value con $\alpha/m$
{cite}`dunn1961multiple`. Il controllo della FWER segue dalla disuguaglianza di
Boole, $\Pr(\bigcup_i A_i) \le \sum_i \Pr(A_i)$, e quindi non richiede
l'indipendenza dei test: in questo sta la sua forza, e anche la ragione della
sua prudenza. Richiede però un'altra ipotesi, quella violata più spesso: che
ogni $p$-value sia valido di per sé, cioè $\Pr(p_i \le t \mid H_0) \le t$. Con
$p$-value che violano questa disuguaglianza, di conseguenza, Bonferroni
fallisce anche in assenza di qualunque dipendenza.

Esiste un'alternativa che non richiede ipotesi aggiuntive e non è mai
peggiore: la procedura di Holm ordina i $p$-value e allenta la soglia
progressivamente, controlla la stessa FWER sotto le stesse ipotesi e rifiuta
sempre almeno tante ipotesi quante Bonferroni.

La procedura di Benjamini e Hochberg {cite}`benjamini1995controlling`
controlla invece la FDR a un livello $q$: si ordinano i $p$-value
$p_{(1)} \le \dots \le p_{(m)}$, si cerca il più grande $k$ tale che

$$
p_{(k)} \le \frac{k}{m}\,q,
$$

e si rifiutano le prime $k$ ipotesi. Sotto indipendenza, e sotto la forma di
dipendenza positiva che Benjamini e Yekutieli chiamano PRDS
{cite}`benjamini2001control`, la procedura garantisce
$\mathrm{FDR} \le q\,m_0/m$, dove $m_0$ è il numero di ipotesi nulle vere; ad
esempio, con il $90\%$ di ipotesi nulle vere e $q = 0{,}05$, il limite
effettivo è $4{,}5\%$. Al di fuori di queste condizioni la garanzia non vale
più, e serve la versione conservativa, che usa $q/\sum_{j \le m} 1/j$ al posto
di $q$.

Come Bonferroni, anche questa procedura presuppone $p$-value validi. Se sotto
$H_0$ sono conservativi, come i $p$-value binomiali delle monete, la FDR
misurata resta sotto il limite per questa ragione, e non per merito della
procedura.

Il limite della FDR sta nella parola *attesa*. La FDR è una media su
ripetizioni, e sul singolo insieme di dati la quota di falsi positivi fra le
scoperte può essere ben più alta di $q$, senza che nessuna procedura possa
garantire il contrario. La scelta fra le due grandezze dipende quindi dal
problema: per confermare una singola affermazione serve la FWER, per esplorare
ventimila geni la FDR.

`````

Un programma calcola i $p$ delle singole monete e confronta tre modi di
accusarle (senza correzione, con Bonferroni e con Benjamini-Hochberg) su
una scatola come quella dell'ispettore: mille monete, di cui cento danno testa
il $65\%$ delle volte e novecento sono oneste, cento lanci per moneta, e il $p$
calcolato contando le combinazioni. L'esperimento si ripete trecento volte, con
un'estrazione casuale diversa per ogni scatola, perché una quota media si
valuta su molte prove.

```python
import numpy as np
from math import comb

M, TRUCCATE, LANCI = 1000, 100, 100
SBILANCIO, ALFA, PROVE = 0.65, 0.05, 300

def massa_binomiale(n):
    return [comb(n, i) / 2**n for i in range(n + 1)]

def tabella_p(n):
    """Quanto spesso una moneta onesta sbilancia almeno quanto k teste,
    contando tutti e due i versi."""
    massa = massa_binomiale(n)
    return [min(1.0, 2 * min(sum(massa[:k+1]), sum(massa[k:]))) for k in range(n + 1)]

tavola = tabella_p(LANCI)
massa = massa_binomiale(LANCI)
prima = next(k for k in range(LANCI // 2 + 1, LANCI + 1) if tavola[k] <= ALFA)
taglia = sum(massa[k] for k in range(LANCI + 1) if tavola[k] <= ALFA)
print(f"larghezza tipica della campana dei {LANCI} lanci: {(LANCI * 0.25)**0.5:.1f} teste")
print(f"p di 60 teste su 100 lanci: {tavola[60]:.3f}")
print(f"p di 12 teste su  20 lanci: {tabella_p(20)[12]:.3f}")
print(f"prima accusata a {prima} teste; soglia dichiarata {ALFA}, "
      f"quota vera di oneste accusate {taglia:.3f}")
print()

truccata = np.zeros(M, dtype=bool)
truccata[M - TRUCCATE:] = True

def una_scatola(seme):
    rng = np.random.default_rng(seme)
    teste = rng.binomial(LANCI, np.where(truccata, SBILANCIO, 0.5))
    p = np.array([tavola[k] for k in teste])
    ordine = np.argsort(p)                       # Benjamini-Hochberg
    sotto = np.nonzero(p[ordine] <= ALFA * np.arange(1, M + 1) / M)[0]
    bh = np.zeros(M, dtype=bool)
    if len(sotto):
        bh[ordine[:sotto[-1] + 1]] = True
    return {"nessuna correzione": p < ALFA, "Bonferroni": p < ALFA / M, "Benjamini-Hochberg": bh}

conti = {nome: [] for nome in ("nessuna correzione", "Bonferroni", "Benjamini-Hochberg")}
for seme in range(PROVE):
    for nome, accusate in una_scatola(seme).items():
        n = accusate.sum()
        conti[nome].append((n, (accusate & ~truccata).sum() / n if n else 0.0,
                            (accusate & truccata).sum()))

for nome, righe in conti.items():
    n, quota, trovate = (np.mean([r[i] for r in righe]) for i in range(3))
    print(f"{nome:20} accusate {n:6.1f}   oneste fra le accusate {100*quota:5.1f}%"
          f"   truccate trovate {trovate:5.1f} su {TRUCCATE}")
```

```text
larghezza tipica della campana dei 100 lanci: 5.0 teste
p di 60 teste su 100 lanci: 0.057
p di 12 teste su  20 lanci: 0.503
prima accusata a 61 teste; soglia dichiarata 0.05, quota vera di oneste accusate 0.035

nessuna correzione   accusate  115.3   oneste fra le accusate  27.9%   truccate trovate  83.0 su 100
Bonferroni           accusate   12.7   oneste fra le accusate   0.2%   truccate trovate  12.7 su 100
Benjamini-Hochberg   accusate   48.6   oneste fra le accusate   3.5%   truccate trovate  46.9 su 100
```

I numeri delle ultime tre righe sono medie su trecento scatole, e per questo
hanno i decimali. Senza correzione si annunciano centoquindici scoperte, e più
di una su quattro è rumore: la soglia del cinque per cento vale per una domanda
alla volta, e chi legge l'elenco intero non ha nessuna delle garanzie che crede
di avere.

Bonferroni riduce quasi a zero le accuse ingiuste e trova tredici monete
truccate su cento; Benjamini-Hochberg ne trova quarantasette, e la quota di
monete oneste fra le accusate resta al $3{,}5\%$, sotto il $4{,}5\%$ garantito
(che è il cinque per cento moltiplicato per la quota di monete oneste nella
scatola). L'ultima colonna, il numero di monete truccate trovate su cento, si
chiama **potenza** della procedura. Le tre righe non formano una classifica,
perché descrivono tre garanzie diverse: la domanda giusta è quale delle tre
serva a chi deve usare il risultato.

Nella riga senza correzione i numeri sembrano non tornare. Le monete accusate
sono $115$ e le truccate trovate sono $83$, quindi le oneste accusate sono una
trentina, mentre il cinque per cento di novecento ne farebbe prevedere
quarantacinque. La spiegazione sta nella riga che stampa la quota effettiva di
monete oneste accusate: $0{,}035$ invece di $0{,}05$.

Il numero di teste è intero, e fra sessanta e sessantuno non ci sono valori
intermedi: a sessanta $p$ vale $0{,}057$ e non basta per accusare, a sessantuno
vale $0{,}035$ e basta. La soglia dichiarata è cinque su cento, quella
effettiva tre e mezzo su cento, e il test è quindi più prudente di quanto
dichiari. Dalla stessa causa viene anche la distanza fra il $3{,}5\%$ misurato
e il $4{,}5\%$ garantito: con $p$-value continui quella distanza sparirebbe.
Quando un calcolo sui $p$-value non torna, la discretezza è la prima cosa da
controllare.

## Correlazione non è causalità

Nei mesi estivi aumentano le vendite di gelato, e negli stessi mesi aumentano
gli annegamenti. Le due curve salgono e scendono insieme con una regolarità
sorprendente, e un modello addestrato su questi dati imparerebbe la
relazione senza esitare. Nessuno, però, propone di vietare il gelato, perché
dietro entrambe le curve c'è un terzo fattore, il caldo.

```{figure} ../figures/correlazione-non-causalita.svg
:name: fig-confonditore
:alt: "Grafo causale con tre nodi. Dal caldo estivo, indicato come confonditore Z, partono due frecce di causa: una verso i gelati venduti (X) e una verso gli annegamenti (Y). Fra X e Y non c'è alcuna freccia, ma una linea tratteggiata etichettata correlazione spuria. In basso la chiave di lettura: X e Y si muovono insieme solo perché Z muove entrambi."
:width: 82%

Il grafo di un confondente. Nel disegno è etichettato «confonditore Z»: i due
nomi indicano la stessa cosa, e qui si usa il primo. Fra gelati e annegamenti
non passa nessuna freccia, e il legame che si misura nei dati è soltanto il
riflesso del legame di ciascuna delle due grandezze con il caldo.
```

In {numref}`fig-confonditore` conta soprattutto ciò che *non* c'è: la freccia
fra $X$ e $Y$, fra i gelati e gli annegamenti (nel disegno le due lettere
indicano le due grandezze misurate, e $Z$ la causa comune). I dati da soli non
possono né tracciare né cancellare quella freccia, perché fra due sole variabili
la correlazione e la causalità lasciano sui numeri la stessa impronta. Per
distinguerle serve qualcosa che nei dati non c'è: un intervento (cambiare $X$ e
osservare $Y$), oppure una conoscenza del dominio che dica quale freccia è
plausibile.

`````{tab} Elementare

La **correlazione** misura quanto due grandezze tendono a salire e scendere
insieme. Ha due proprietà: è simmetrica, ed è cieca rispetto alle cause.

*Simmetrica* vuol dire che la correlazione fra gelati e annegamenti è identica
a quella fra annegamenti e gelati: il numero non contiene alcuna informazione
su chi influenzi chi.

*Cieca* vuol dire che non distingue fra una relazione diretta, una relazione
che passa per qualcos'altro e una semplice coincidenza. Succede lo stesso
quando si nota che due colleghi arrivano sempre insieme in ufficio: potrebbero
viaggiare insieme, oppure prendere lo stesso treno perché abitano nello stesso
quartiere.

Il caldo dell'esempio si chiama **confondente** (*confounder*): è una causa
comune che spiega entrambi gli effetti. Oltre alla causa comune esistono altre
due strutture. La **catena** è un legame causale vero, ma indiretto: il caldo
fa venire sete, e la sete fa vendere bibite, quindi la causalità passa per un
anello intermedio.

Il **collider** compare quando si sceglie quali casi osservare. Fra i
ristoranti che restano aperti, quelli nei vicoli poco frequentati cucinano
meglio della media, perché in un vicolo sopravvive solo chi cucina molto bene.
Fra tutti i ristoranti quel legame non esiste: lo ha creato la selezione dei
sopravvissuti.

Una persona sospetta il caldo per buon senso, un modello no. [Il modello impara
la scorciatoia che funziona sui dati che ha visto e la usa finché il mondo non
cambia]{.pt-matita}; quando il mondo cambia sbaglia, e i suoi errori sembrano
inspiegabili.

`````

`````{tab} Superiore

Il **coefficiente di Pearson** fra $X$ e $Y$ è

$$
\rho_{XY} = \frac{\mathrm{Cov}(X,Y)}{\sigma_X\,\sigma_Y} \in [-1,1],
$$

dove $\mathrm{Cov}(X,Y)=\mathbb{E}\big[(X-\mu_X)(Y-\mu_Y)\big]$ è la
**covarianza**, il valore atteso del prodotto degli scarti delle due variabili
dalle rispettive medie, e $\sigma_X,\sigma_Y$ sono le due deviazioni standard,
che rendono il coefficiente indipendente dalle unità di misura. La covarianza è
positiva se le due grandezze si trovano di solito dalla stessa parte delle
rispettive medie, negativa se si trovano da parti opposte.

Con più variabili le covarianze si raccolgono in una matrice. Per un vettore
aleatorio $\mathbf{x}\in\mathbb{R}^d$ con media
$\boldsymbol{\mu}=\mathbb{E}[\mathbf{x}]$, la **matrice di covarianza** è
$\boldsymbol{\Sigma}=\mathbb{E}\big[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})^\top\big]\in\mathbb{R}^{d\times
d}$, con $\Sigma_{ij}=\mathrm{Cov}(x_i,x_j)$ e le varianze sulla diagonale. È
simmetrica e semidefinita positiva, perché
$\mathbf{v}^\top\boldsymbol{\Sigma}\mathbf{v}=\mathrm{Var}(\mathbf{v}^\top\mathbf{x})\ge
0$ per ogni $\mathbf{v}$: la varianza lungo una direzione unitaria è una forma
quadratica, e massimizzarla porta all'autovettore dominante di
$\boldsymbol{\Sigma}$, che è la PCA della {doc}`sezione sull'algebra lineare
<algebra-lineare>`. Se $\boldsymbol{\Sigma}$ è definita positiva, la normale
multivariata ha densità

$$
f(\mathbf{x})=\frac{1}{(2\pi)^{d/2}(\det\boldsymbol{\Sigma})^{1/2}}
\exp\!\Big(-\tfrac12(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\Big),
$$

e il suo $(\det\boldsymbol{\Sigma})^{1/2}$ è proporzionale al volume
dell'ellissoide di covarianza della {doc}`sezione sul determinante
<determinante-e-volume>`.

Il coefficiente misura soltanto la dipendenza lineare, e quindi $\rho=0$ non
implica l'indipendenza. Ad esempio, se $X$ è distribuita in modo simmetrico
attorno allo zero, ha momento quarto finito e $X^2$ non è costante, la
variabile $Y=X^2$ ha correlazione nulla con $X$ pur dipendendo interamente da
essa. La simmetria è essenziale: per $X$ uniforme su $[0,1]$ la stessa parabola
dà una correlazione vicina a $0{,}97$.

Le strutture da tenere distinte sono queste:

- confondente: $Z \to X$ e $Z \to Y$ producono correlazione fra $X$ e $Y$
  senza alcun legame causale diretto (il caldo);
- catena: $X \to Z \to Y$, causalità reale ma mediata;
- collider: $X \to Z \leftarrow Y$, dove condizionare su $Z$ *crea*
  correlazione fra $X$ e $Y$ che non esisteva. È il meccanismo dietro molti
  paradossi di selezione del campione.

Dai soli dati osservativi la catena e il confondente sono indistinguibili,
perché entrambi rendono $X$ e $Y$ dipendenti, ed entrambi le rendono
indipendenti dato $Z$. Il collider lascia invece un'impronta propria: $X$ e $Y$
sono indipendenti finché non si condiziona su $Z$. Per questo gli algoritmi di
scoperta causale riescono a orientare dai dati questa struttura a v, sotto
l'ipotesi di **fedeltà** (*faithfulness*), secondo cui ogni indipendenza
osservata deriva dal grafo. Per stabilire il verso di una catena, o per
trattare un confondente non osservato, servono un intervento (un
esperimento randomizzato) o ipotesi causali esplicite.

Nel machine learning la conseguenza ha un nome, *shortcut learning*: il modello
si affida alla correlazione più comoda del dataset, come lo sfondo invece
dell'animale o il marcatore dell'ospedale invece della patologia, e le sue
prestazioni crollano appena la distribuzione cambia. [La correlazione basta per
prevedere all'interno della stessa distribuzione, ma non per decidere un
intervento]{.pt-matita}.

`````

### Tre gradini: vedere, fare, immaginare

Le tre strutture trovano posto in un quadro più ampio, che ordina idee presenti
in capitoli molto lontani fra loro. Lo ha proposto Judea Pearl, con il nome di
**scala della causalità** (*ladder of causation*) {cite}`pearl2018book`.

`````{tab} Elementare

La scala ha tre gradini, e ciascuno risponde a un tipo di domanda che il
gradino inferiore non è nemmeno in grado di formulare.

**Vedere.** «Fra chi compra il gelato, quanti annegano?» È una domanda a cui si
risponde osservando i dati e contando. A questo gradino appartiene tutto il
lavoro fatto con una tabella, un grafico o un modello che prevede: si osservano
i fatti accaduti e se ne cercano le regolarità.

**Fare.** «Se vietassi il gelato, gli annegamenti diminuirebbero?» La domanda è
diversa, e non si risponde con gli stessi dati. Osservare chi compra il gelato
non equivale a *far comprare* il gelato a persone scelte a caso: nel secondo
caso si è tagliata la freccia che va dal caldo alla decisione di comprarlo. Per
questo esistono gli esperimenti randomizzati.

**Immaginare.** «Quel bagnante che è annegato si sarebbe salvato, se quel giorno
non fosse uscito?» La domanda riguarda un caso singolo e un mondo che non si è
realizzato. Qui non basta nemmeno l'esperimento, perché l'esperimento dice che
cosa succede in media, e non che cosa sarebbe successo a *lui*.

I modelli addestrati sui dati stanno quasi tutti sul primo gradino, e lì
funzionano benissimo. Pearl lo spiega con un'immagine: la civetta può essere un
buon cacciatore senza capire perché il topo vada sempre da A a B
{cite}`pearl2018book`. La civetta ha visto migliaia di topi e sa dove sarà
questo fra un secondo, e le basta per catturarlo; delle ragioni per cui il topo
si sposta non sa niente, e non le servono.

Prevedere, dunque, non richiede di capire. Bisogna comunque sapere a quale
gradino appartiene la domanda che si sta ponendo, perché [salire di un gradino
richiede sempre qualcosa che nei dati non c'è]{.pt-matita}.

`````

`````{tab} Superiore

Formalmente, i tre livelli si distinguono per l'oggetto probabilistico che sono
in grado di esprimere.

1. Associazione: $P(y \mid x)$, la probabilità condizionata. È tutto ciò che si
   ottiene osservando, e include correlazione, regressione e ogni modello
   puramente predittivo.
2. Intervento: $P(y \mid do(x))$, dove l'operatore $do$ denota l'imposizione di
   $X = x$ dall'esterno, che nel grafo causale corrisponde a recidere tutti gli
   archi entranti in $X$. In generale $P(y \mid do(x)) \neq P(y \mid x)$, e la
   differenza è il contributo dei confondenti.
3. Controfattuale: $P(y_x \mid x', y')$, la probabilità che $Y$ avrebbe
   assunto il valore $y$ sotto $X = x$, dato che in realtà si sono osservati
   $x'$ e $y'$. Richiede un modello strutturale completo, non solo il grafo.

La scala diventa uno strumento operativo, e non solo una classificazione,
grazie a un risultato preciso: condizioni grafiche esplicite (il *criterio di
backdoor*, il *do-calculus*) stabiliscono quando una quantità di livello 2 si
può calcolare a partire da soli dati osservativi di livello 1, e con quale
aggiustamento. In particolare, se un insieme $Z$ di variabili osservate
soddisfa il criterio di backdoor, si ha
$P(y\mid do(x))=\sum_z P(y\mid x,z)\,P(z)$, mentre la semplice associazione è
$P(y\mid x)=\sum_z P(y\mid x,z)\,P(z\mid x)$. La differenza sta nel peso:
$P(z)$ al posto di $P(z\mid x)$.

Non sempre, però, una quantità di livello 2 si può calcolare: se i confondenti
rilevanti non sono osservati, in generale nessuna mole di dati basta, per
un'impossibilità di principio e non per un limite della dimensione del
campione.

Per chi costruisce sistemi la conseguenza è che [il gradino di una domanda
determina quali dati servono]{.pt-matita}. Chiedere «quali clienti
abbandoneranno», ad esempio, è una domanda di livello 1, e un classificatore
basta; chiedere «quali clienti abbandoneranno *se non li chiamiamo*» è una
domanda di livello 2, e un classificatore addestrato su dati in cui le chiamate
erano decise da qualcuno risponde alla domanda sbagliata con grande sicurezza.

`````

Sul primo gradino, quello di chi osserva i dati e conta, sta la maggior parte
del machine learning. Sul secondo, quello di chi interviene sul mondo invece di
limitarsi a osservarlo, stanno i test A/B, in cui si mostrano due versioni di
un prodotto a due gruppi di utenti scelti a caso e si confrontano i risultati,
e l'apprendimento per rinforzo, in cui un programma non riceve i dati ma li
produce agendo. Sul terzo stanno le domande su ciò che non è accaduto, come «a
questo cliente il prestito è stato negato: gli sarebbe stato concesso con mille
euro di reddito in più?», a cui rispondono le **spiegazioni controfattuali**.

L'apprendimento per rinforzo è trattato nel {doc}`capitolo sul reinforcement
learning </ReinforcementLearning/overview>`; le spiegazioni controfattuali si
trovano nel capitolo sull’{doc}`interpretabilità </Interpretabilita/overview>`.

## Dalla probabilità all'apprendimento

Resta un'ultima domanda: che rapporto ha tutto questo con l’*addestramento* di
un modello? Il collegamento si chiama **massima verosimiglianza** (*maximum
likelihood estimation*, MLE).

```{figure} ../figures/massima-verosimiglianza.svg
:name: fig-verosimiglianza
:alt: "Due curve di verosimiglianza sovrapposte, in funzione della probabilità p di ottenere testa. La prima viene da 7 teste su 10 lanci ed è larga e piatta; la seconda da 70 teste su 100 ed è molto più stretta. Entrambe hanno il massimo nello stesso punto, p uguale a 0,7."
:width: 90%

Stessa proporzione, due quantità di prove diverse. Il punto più alto resta
dov'è, mentre la curva si stringe, e quindi la stima è più affidabile. Il
cappello su $\hat p$, nel disegno, indica un valore ricavato dai dati, e lo
distingue dal valore vero, che nessuno conosce.
```

Le due curve di {numref}`fig-verosimiglianza` contengono un'informazione che la
stima puntuale non dà. Con dieci lanci molti valori di $p$ spiegano
l'osservazione quasi altrettanto bene, mentre con cento lanci questo non
accade. La stima puntuale è la stessa, ma nel secondo caso è un'affermazione
molto più forte, e la larghezza della curva misura questa differenza.

`````{tab} Elementare

Abbiamo dei dati, e vogliamo scegliere i parametri che li rendono *il meno
sorprendenti possibile*. Lanci una moneta 10 volte e ottieni 7 teste: quale
valore di $p$, la probabilità che esca testa, spiega meglio ciò che hai
osservato?

Per rispondere si provano tutti i valori e si tiene il migliore. Per ogni
valore di $p$ si calcola quanto sarebbe probabile ottenere 7 teste su 10, e il
calcolo ha due parti. Nella prima si considera una sequenza precisa, per
esempio TTTTTTTCCC, che ha probabilità $p^7(1-p)^3$ (sette volte $p$ per tre
volte $1-p$). Nella seconda si tiene conto che le sequenze con sette teste sono
$120$, tutte ugualmente probabili, e quindi si moltiplica per $120$.

Con $p=0{,}5$ si ottiene $120 \cdot 0{,}5^{10} \approx 0{,}12$, il $12\%$: un
risultato possibile, ma non molto probabile. Con $p=0{,}6$ si salirebbe al
$21\%$, con $p=0{,}7$ si arriverebbe al $27\%$, con $p=0{,}8$ si ridiscenderebbe
al $20\%$. Il massimo cade a $0{,}7$, sulla proporzione osservata, e in questo
senso $0{,}7$ è il valore «che rende l'osservazione più probabile».

La probabilità dell'osservazione, calcolata supponendo che il parametro abbia
un certo valore, si chiama **verosimiglianza** (*likelihood*). Le curve di
{numref}`fig-verosimiglianza` ne sono il grafico: per ogni valore di $p$
sull'asse orizzontale mostrano quanto sarebbe verosimile l'osservazione.

[Per un modello, imparare spesso significa questo: regolare i parametri finché
i dati osservati diventano i più plausibili]{.pt-matita}.

`````

`````{tab} Superiore

Dati esempi indipendenti $x^{(1)},\dots,x^{(m)}$, la verosimiglianza dei
parametri $\theta$ è

$$
L(\theta)=\prod_{i=1}^{m} p\big(x^{(i)};\theta\big),
$$

e la stima di massima verosimiglianza è

$$
\hat{\theta}=\arg\max_{\theta}\ \sum_{i=1}^{m}\log p\big(x^{(i)};\theta\big).
$$

Il passaggio dal prodotto alla somma dei logaritmi è lecito perché il logaritmo
è strettamente crescente: applicarlo non sposta il punto di massimo, e quindi i
due problemi hanno lo stesso $\arg\max$. La somma è anche numericamente più
stabile del prodotto di mille numeri piccoli, ma questo è un vantaggio
ulteriore, e non la giustificazione del passaggio.

Si scrive $L$ e non $\mathcal{L}$ perché la $\mathcal{L}$ calligrafica indica
la loss, che si minimizza, mentre la verosimiglianza si massimizza. Le due si
collegano attraverso la log-verosimiglianza negativa:
$\mathcal{L}(\theta)=-\log L(\theta)$, a meno di costanti.

Per un modello di regressione che descrive $y$ dato $x$ come una gaussiana
centrata sulla predizione, $y \mid x \sim \mathcal{N}(\hat{y},\sigma^2)$ con
varianza fissa, massimizzare la log-verosimiglianza equivale a minimizzare
l'errore quadratico medio; con un modello di Bernoulli o categorico equivale a
minimizzare la cross-entropia. [Le loss di regressione e di classificazione più
usate non sono scelte arbitrarie, ma verosimiglianze scritte in un'altra
forma]{.pt-matita}. La sezione {doc}`Da dove viene la loss
</RetiNeurali/da-dove-viene-la-loss>` le ricava una per una, e ne fa una
procedura applicabile a una distribuzione qualsiasi.

`````

### Con un'opinione di partenza: la stima bayesiana

La massima verosimiglianza tratta il parametro soltanto come un numero da
trovare. Il teorema di Bayes permette invece di considerarlo una grandezza
incerta. Al parametro $\theta$ (per la moneta, la probabilità di testa) si
assegna una **distribuzione a
priori** $p(\theta)$, in breve il *prior*, che esprime che cosa se ne pensa
prima di vedere i dati; poi, con i dati $\mathcal{D}$, si ottiene la
**distribuzione a posteriori** $p(\theta \mid \mathcal{D})$, la *posteriore*,
dove la barra si legge «sapendo che».

Dalla posteriore si ricava la stima **MAP** (*maximum a posteriori*, il punto
più alto della posteriore). Quando il prior è **coniugato** alla
verosimiglianza (scelto in modo che la posteriore abbia la stessa forma del
prior), l'aggiornamento si riduce a sommare dei conteggi.
{numref}`fig-credenza-che-si-stringe` mostra l'aggiornamento sulla moneta, un
lancio dopo l'altro.

```{figure} ../figures/credenza-che-si-stringe.svg
:name: fig-credenza-che-si-stringe
:alt: Animazione su un asse orizzontale che va da 0 a 1, la probabilità di testa, con una linea verticale tratteggiata sul valore vero 0,7. Una curva terracotta bassa e larga, la credenza prima dei lanci, lascia il posto tappa dopo tappa a curve sempre più alte e strette, dopo 1, 3, 10, 30 e 100 lanci; ognuna resta come traccia sbiadita, e l'ultima, piena, sta stretta attorno al valore vero. Una scritta in alto a sinistra dice quanti lanci e quante teste si sono visti.
:width: 92%

La credenza sulla probabilità di testa prima dei lanci e dopo 1, 3, 10, 30 e
100 lanci di una moneta che dà testa il 70% delle volte. A ogni tappa la curva
si alza e si stringe, e alla fine si concentra attorno al valore vero.
```

`````{tab} Elementare

Chi prende in mano una moneta qualunque ha già un'idea, prima di lanciarla, di
come si comporterà: non sa se dà testa esattamente metà delle volte, ma non
scommetterebbe che la dia nove volte su dieci. Quell'idea si può esprimere come
una serie di lanci immaginati, per esempio come se si fossero già viste due
teste e due croci. Poi arrivano i lanci veri, che si sommano a quelli
immaginati. Dopo 7 teste su 10, così, la stima (il baricentro della curva)
diventa $(2 + 7)/(4 + 10) = 9/14 \approx 0{,}64$: rispetto allo $0{,}7$ dei
soli lanci veri è un po’ più vicina a metà, perché i quattro lanci immaginati
spostano la stima verso il centro.

Il risultato non è un numero, ma una curva che dice quanto è credibile ciascun
valore possibile per la moneta. All'inizio la curva è bassa e larga; con i
lanci si alza e si stringe, e i lanci immaginati pesano sempre meno. Dopo 70
teste su 100, ad esempio, la stima è
$(2 + 70)/(4 + 100) = 72/104 \approx 0{,}69$, quasi uguale alla proporzione
osservata.

Una curva si può riassumere in due modi, con il suo punto più alto o con il suo
baricentro: con pochi lanci i due valori differiscono un poco, con molti lanci
quasi coincidono. [Il punto più alto è la massima verosimiglianza con in più
una spinta verso l'opinione di partenza]{.pt-matita}, e la
{doc}`regolarizzazione </MachineLearning/overfitting-validazione>`, nel
capitolo sul Machine Learning, userà lo stesso meccanismo per frenare un
modello che si adatta troppo ai dati.

Il limite del metodo è l'opinione di partenza, che bisogna scegliere. Con
quattro lanci immaginati pesa poco, e solo nei primi lanci; con mille lanci
immaginati, metà teste e metà croci, cento teste di fila sposterebbero la stima
soltanto da $0{,}50$ a $0{,}55$ ($600/1100$), e quella resistenza ai dati
sarebbe testardaggine di chi ha scelto l'opinione, e non prudenza.

`````

`````{tab} Superiore

Per il teorema di Bayes,
$p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\, p(\theta)$,
e la stima MAP è

$$
\hat{\theta}_{\text{MAP}} = \arg\max_{\theta}\ \Big[\log p(\mathcal{D} \mid \theta) + \log p(\theta)\Big]:
$$

[la massima verosimiglianza più un termine che dipende solo dal
parametro]{.pt-matita}. Con un prior gaussiano
$\theta_j \sim \mathcal{N}(0, \tau^2)$, ad esempio, quel termine è
$-\sum_j \theta_j^2 / (2\tau^2)$, che a meno di un fattore positivo coincide
con la penalità $\ell_2$ del Ridge della {doc}`regolarizzazione
</MachineLearning/overfitting-validazione>`; con un prior di Laplace si ottiene
la penalità $\ell_1$ del Lasso. La stima bayesiana completa, invece, conserva
l'intera posteriore, e ne ricava la media, un intervallo di credibilità e la
distribuzione predittiva $p(x \mid \mathcal{D}) = \int p(x \mid \theta)\,
p(\theta \mid \mathcal{D})\, d\theta$.

Un prior è coniugato a una verosimiglianza quando la posteriore appartiene alla
stessa famiglia del prior. Per $k$ teste su $n$ lanci di Bernoulli, ad esempio,
la coniugata è la Beta: da $\mathrm{Beta}(a, b)$ si passa a
$\mathrm{Beta}(a + k,\, b + n - k)$, con moda $(a + k - 1)/(a + b + n - 2)$ e
media $(a + k)/(a + b + n)$, e i parametri $a$, $b$ si interpretano come
conteggi fittizi per la media (per la moda i conteggi sono $a - 1$ e $b - 1$).
Per la media $\mu$ di una gaussiana con varianza $\sigma^2$ nota, la coniugata
è gaussiana: con prior $\mathcal{N}(\mu_0, \tau_0^2)$ e $n$ osservazioni di
media $\bar{x}$ si ha

$$
\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{n}{\sigma^2}, \qquad
\mu_n = \tau_n^2 \left( \frac{\mu_0}{\tau_0^2} + \frac{n \bar{x}}{\sigma^2} \right),
$$

dove la media a posteriori è una media pesata con le precisioni (gli inversi
delle varianze), in cui il peso del prior resta fisso e quello dei dati cresce
con $n$. Per $n \to \infty$, quindi, la media tende a $\bar{x}$ e la varianza a
posteriori decresce come $\sigma^2/n$.

L'approccio ha anche dei limiti. La coniugazione esiste per le famiglie
esponenziali con prior scelti appositamente; negli altri casi la posteriore si
approssima campionando con le catene di Markov della {doc}`sezione sul MCMC
</Matematica/catene-di-markov>`, oppure con metodi variazionali. Con pochi
dati, poi, il prior pesa sul risultato, e la sua scelta va giustificata.
Infine la MAP, a differenza della massima verosimiglianza, dipende da come si
parametrizza $\theta$, perché una densità cambia forma sotto un cambio di
variabile e il suo massimo si sposta.

`````

Applichiamo questi risultati alla moneta, con il prior $\mathrm{Beta}(2, 2)$,
che, per la media, equivale ad aver già osservato due teste e due croci. Dopo 7
teste su 10 e dopo 70 su 100 si calcolano la massima verosimiglianza, la MAP,
la media a posteriori e l'intervallo al 95% (la fascia centrale che contiene il
95% della credenza, detta **intervallo di credibilità**). Poi la prima
posteriore si ricostruisce su una griglia, moltiplicando verosimiglianza e
prior, e si confronta con la formula della coniugata.

```python
import numpy as np
from scipy.stats import beta

a0, b0 = 2, 2                                   # la credenza di partenza: Beta(2, 2)
for teste, lanci in [(7, 10), (70, 100)]:
    a, b = a0 + teste, b0 + lanci - teste       # la coniugata: ai parametri si sommano i conteggi
    mle = teste / lanci
    map_ = (a - 1) / (a + b - 2)                # il punto più alto della posteriore
    media = a / (a + b)                         # il suo baricentro
    basso, alto = beta.ppf([0.025, 0.975], a, b)
    print(f"{teste:2}/{lanci:3}: massima verosimiglianza {mle:.3f}, MAP {map_:.3f}, "
          f"media {media:.3f}, intervallo al 95% da {basso:.3f} a {alto:.3f}")

# la stessa posteriore senza la formula: verosimiglianza per prior, su una griglia
p = np.linspace(0.0005, 0.9995, 1000)
posteriore = p**7 * (1 - p)**3 * beta.pdf(p, a0, b0)
posteriore /= posteriore.sum() * (p[1] - p[0])
print("coincide con la Beta(9, 5):", np.allclose(posteriore, beta.pdf(p, 9, 5), rtol=1e-3))
```

```text
 7/ 10: massima verosimiglianza 0.700, MAP 0.667, media 0.643, intervallo al 95% da 0.386 a 0.861
70/100: massima verosimiglianza 0.700, MAP 0.696, media 0.692, intervallo al 95% da 0.601 a 0.777
coincide con la Beta(9, 5): True
```

Con dieci lanci l'effetto del prior è evidente: rispetto alla massima
verosimiglianza, $0{,}700$, la MAP scende a $0{,}667$ e la media a $0{,}643$, e
l'intervallo va da $0{,}386$ a $0{,}861$, coprendo quasi metà dell'asse. Con
cento lanci le tre stime stanno fra $0{,}692$ e $0{,}700$, e l'intervallo si è
ristretto a poco più di un sesto dell'asse, da $0{,}601$ a $0{,}777$. La
griglia, che non usa la formula della coniugata, dà la stessa
$\mathrm{Beta}(9, 5)$.

## In pratica, con NumPy

Con NumPy bastano poche righe per calcolare media e varianza di una
distribuzione discreta, e l'aggiornamento bayesiano del test diagnostico.

```python
import numpy as np

# Valore atteso e varianza di un dado onesto
valori = np.arange(1, 7)
p = np.full(6, 1/6)
mu  = (valori * p).sum()                # 3.5
var = ((valori - mu)**2 * p).sum()      # ~2.9167
print(mu, var, np.sqrt(var))            # 3.5  ~2.9167  ~1.7078

# Teorema di Bayes: test per una malattia rara
prevalenza  = 0.01     # P(malato)
sensibilita = 0.99     # P(positivo | malato)
falsi_pos   = 0.05     # P(positivo | sano)

p_pos     = sensibilita * prevalenza + falsi_pos * (1 - prevalenza)
posterior = sensibilita * prevalenza / p_pos
print(posterior)       # ~0.167: solo il 17% dei positivi è davvero malato
```

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- La probabilità misura l'incertezza. Una variabile aleatoria è un numero che
  dipende dal caso (le teste su dieci lanci), e per riassumerla bastano quasi
  sempre due grandezze: il risultato medio che ci si aspetta a lungo andare, e
  quanto i valori si allontanano in genere da quel centro.
- I casi si contano moltiplicando le scelte e dividendo per gli ordinamenti che
  non contano: dieci amici formano $\binom{10}{3} = 120$ squadre da tre. Il
  conteggio diventa una probabilità solo se i casi contati sono ugualmente
  probabili, ed è su questo punto che sbagliò d'Alembert.
- La curva a campana compare ovunque perché la somma di molte piccole cause
  casuali la produce, anche partendo da dadi in cui nessuna faccia è favorita.
  Come regola pratica, circa il $68\%$ dei casi cade entro una deviazione
  standard dalla media, e circa il $95\%$ entro due.
- Un risultato positivo va sempre letto insieme alla rarità di ciò che si
  cerca: con una malattia che colpisce una persona su cento, anche un test
  molto buono produce più falsi allarmi che malati veri (solo il $17\%$ circa
  dei positivi è davvero malato). È il teorema di Bayes al lavoro.
- La media di molte osservazioni si assesta sul valore vero, ma le oscillazioni
  si stringono lentamente: per dimezzare l'incertezza non basta il doppio dei
  dati, ne servono quattro volte tanti.
- Un'accuratezza è una stima, come un sondaggio elettorale: su $500$ esempi ha
  un margine di circa $3$ punti in più o in meno, e fra due modelli una
  differenza più piccola può essere rumore; per deciderlo si guardano gli
  esempi su cui i due modelli dissentono.
- Per una risposta netta («è cambiato qualcosa, sì o no?») si parte dalla
  risposta che si vuole scartare: si suppone che sia stato il caso, e si valuta
  quanto spesso il solo caso produrrebbe un risultato strano come quello
  osservato. Quel «quanto spesso» è il $p$, e la soglia sotto la quale si
  scarta il caso (per convenzione cinque su cento) dice quante volte si è
  disposti ad accusare un innocente, non quanto è forte la prova. Non accusare
  non significa assolvere: con pochi dati non si distingue una moneta truccata
  da una onesta.
- E $p$ non è la probabilità che l'ipotesi sia vera: per quella servirebbe
  anche sapere quanto è rara la condizione cercata, e quindi di nuovo Bayes.
- Se si pongono mille domande insieme con la solita soglia, decine di risposte
  positive arrivano per puro caso, anche quando non c'è niente da trovare.
  Bonferroni rende la soglia più severa dividendola per il numero di domande,
  così è improbabile sbagliare anche una sola risposta, ma quasi non trova più
  niente; Benjamini-Hochberg garantisce invece che fra le scoperte annunciate
  la quota di errori resti bassa in media, e ne trova molte di più. La scelta
  dipende da quanto è grave una segnalazione sbagliata.
- Due grandezze che salgono e scendono insieme (i gelati e gli annegamenti)
  bastano a prevedere finché il mondo resta com'è, non a decidere un intervento:
  dietro le due curve c'è una causa comune, il caldo, e vietare il gelato non
  salverebbe nessuno.
- Le domande sulle cause stanno su tre gradini: vedere (che cosa va insieme a
  che cosa), fare (che cosa succede se intervengo), immaginare (che cosa sarebbe
  successo se). I dati osservati da soli rispondono al primo; per salire serve
  qualcosa che nei dati non c'è.
- Un'opinione di partenza si può scrivere come lanci immaginati, e i lanci veri
  la aggiornano sommandosi a quelli: più dati arrivano, meno conta l'opinione.
- Per un modello, imparare spesso significa regolare i parametri finché i dati
  osservati diventano il meno sorprendenti possibile: le funzioni di costo più
  usate esprimono questa stessa idea in un'altra forma.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La probabilità misura l'incertezza; una variabile aleatoria associa un
  numero a ogni esito, e $\mathbb{E}[X]$ e $\mathrm{Var}(X)$ ne riassumono
  centro e dispersione. Attenzione a non confondere la varianza
  *della distribuzione* con la sua stima dal campione: quest'ultima è non
  distorta solo dividendo per $n-1$ (correzione di Bessel), e le librerie
  scelgono default diversi.
- $\binom{n}{k} = n!/(k!\,(n-k)!)$ conta i sottoinsiemi di cardinalità $k$, e
  $\binom{n}{k}p^k(1-p)^{n-k}$, la binomiale, è la probabilità di $k$ successi
  in $n$ prove indipendenti con la stessa probabilità $p$; la probabilità
  classica «favorevoli su possibili» vale solo su uno spazio di esiti
  equiprobabili.
- La normale compare ovunque per il teorema del limite centrale; la regola
  68–95 lega la deviazione standard $\sigma$ alle probabilità.
- Il teorema di Bayes aggiorna le credenze alla luce dei dati: con classi
  rare, i falsi positivi dominano i positivi.
- La legge dei grandi numeri garantisce la convergenza della media, ma solo
  come $1/\sqrt{n}$: dimezzare l'incertezza richiede quattro volte i dati.
- Un'accuratezza è una stima: su $500$ esempi il margine al $95\%$ è di circa
  $\pm 3$ punti. Due modelli sullo stesso test set si confrontano con McNemar
  sui disaccordi, non con due intervalli sovrapposti.
- Il $p$-value è $\Pr(T \text{ almeno estrema} \mid H_0)$, e il livello
  $\alpha$ (errore di prima specie) si fissa prima: rifiutare a livello
  $\alpha$ equivale a non trovare il valore nullo nell'intervallo di confidenza
  al $1-\alpha$ costruito con lo stesso metodo (Wald con il test $z$,
  Clopper-Pearson con il binomiale esatto). Su una statistica discreta il
  livello nominale non è raggiunto e il test è conservativo: con $n=100$ e
  $\alpha = 0{,}05$ l'ampiezza effettiva è $0{,}035$. Non misura
  $\Pr(H_0 \mid \text{dati})$, e perde ogni significato se statistica e soglia
  sono scelte dopo aver visto i dati.
- Con $m$ test simultanei si controlla la FWER $= \Pr(V \ge 1)$ con
  Bonferroni ($\alpha/m$, valida senza ipotesi di indipendenza per la
  disuguaglianza di Boole) oppure la FDR $= \mathbb{E}[V/R]$ con
  Benjamini-Hochberg (il più grande $k$ con $p_{(k)} \le kq/m$), che sotto
  indipendenza o dipendenza positiva (PRDS) garantisce
  $\mathrm{FDR} \le q\,m_0/m$. Entrambe presuppongono $p$-value validi, e la
  FDR è una media su ripetizioni, non una promessa su questo insieme di dati.
- La correlazione basta per predire dentro la stessa distribuzione, non per
  decidere un intervento: confondenti e collider producono correlazioni senza
  causalità.
- La massima verosimiglianza collega la probabilità all'apprendimento:
  minimizzare MSE o cross-entropia equivale a massimizzare una verosimiglianza.
```
`````

Il teorema del limite centrale descrive come si distribuisce l'errore di una
media quando gli esempi sono molti, ma vale solo al limite, e con un numero
finito di esempi non dice quanto si può sbagliare. Lo dicono le disuguaglianze
della {doc}`sezione sulla concentrazione <concentrazione>`.
