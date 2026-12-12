---
titolo_ricerca: "Teoria dell'informazione: entropia e cross-entropia"
descrizione: "Come si misura l'informazione: sorpresa, entropia, cross-entropia
  e divergenza KL, e perché la cross-entropia è una funzione di perdita
  naturale."
---
# Teoria dell'informazione: misurare la sorpresa

Nel luglio del 1948 Claude Shannon, un ingegnere trentaduenne dei Bell Labs,
pubblica sul *Bell System Technical Journal* l'articolo *A Mathematical Theory
of Communication* {cite}`shannon1948mathematical`. In quelle pagine definisce
la quantità di informazione contenuta in un messaggio a partire dalla
probabilità con cui la sorgente lo produce, e ne fissa l'unità di misura, il
**bit**. Il nome è la contrazione di *binary digit*, «cifra binaria»; Shannon
lo attribuisce al collega John Tukey, e proprio in quell'articolo la parola
compare a stampa per la prima volta.

Nello stesso articolo la grandezza centrale della teoria riceve il nome che
porta ancora oggi, **entropia**, lo stesso di una grandezza della
termodinamica. Secondo l'aneddoto raccontato nell’{doc}`apertura del capitolo
<overview>`, a suggerire quel nome a Shannon sarebbe stato von Neumann.
Dall'entropia e dalla divergenza di Kullback e Leibler (1951) si ricava poi la
cross-entropia, la funzione di perdita con cui si addestra la maggior parte dei
classificatori, i modelli che scelgono fra alternative date: gatto o cane, spam
o no.

## La sorpresa di un evento

Il punto di partenza di Shannon è un'osservazione quasi banale: [un messaggio
porta tanta più informazione quanto più è *improbabile*]{.pt-matita}.

`````{tab} Elementare

Il telegiornale non apre mai con "domani il sole sorgerà": è un fatto certo, e
quindi non è una notizia. Apre con la nevicata a Palermo, perché è un
evento raro. In questo senso l'informazione è **sorpresa**: un evento scontato
ne porta poca, un evento raro ne porta molta.

Shannon trasformò questa intuizione in un numero, e il gioco delle venti
domande mostra come. Un giocatore pensa a un oggetto, e l'altro deve
indovinarlo facendo soltanto domande a cui si risponde sì o no. Chi gioca bene
sceglie ogni volta una domanda che dimezza le possibilità rimaste, e così in
venti domande riesce a distinguere fra più di un milione di oggetti, perché
$2^{20} \approx 1{,}05$ milioni.

Chi gioca male, invece, chiede un oggetto alla volta ("è un carciofo?", "è un
trapano?"), e con le sue venti domande non passa in rassegna nemmeno il
contenuto di un cassetto. Per questo l'unità di misura della sorpresa è la
domanda che dimezza le possibilità rimaste, e si chiama bit.

Il numero di bit, in altri termini, è l'esponente a cui va elevato il due per
ottenere il numero di alternative. Due alternative valgono $1$ bit, perché
$2^1 = 2$; quattro ne valgono $2$, dato che $2^2 = 4$; otto ne valgono $3$.
L'esito del lancio di una moneta equa (testa o croce, 50 e 50) vale quindi 1
bit: basta una sola domanda per conoscerlo.

Due monete lanciate insieme danno quattro esiti, e per individuarne uno
servono due domande. Le possibilità si moltiplicano, mentre le domande si
sommano: un bit di sorpresa per la prima moneta più un bit per la seconda
fanno due bit. Lo stesso vale per qualunque coppia di eventi che non si
influenzano a vicenda.

Un dado onesto ha sei facce, e sei sta fra quattro e otto, per cui un tiro
vale fra $2$ e $3$ bit. Il valore esatto è l'esponente a cui va elevato $2$
per ottenere $6$, e vale circa $2{,}585$.

Un esponente con la virgola sembra non avere senso: che cosa vorrebbe dire
moltiplicare il due per sé stesso due volte e mezza? Ha invece un significato
preciso. L'elevamento a potenza si estende agli esponenti con la virgola in
modo che continui a valere la regola di sempre: quando si sommano gli
esponenti, i risultati si moltiplicano. Due esponenti da mezzo sommati fanno
uno, per cui $2^{0{,}5}$ moltiplicato per sé stesso deve dare $2$: è il numero
$\sqrt 2 \approx 1{,}41$. Allo stesso modo
$2^{2{,}585}$ cade fra $2^2 = 4$ e $2^3 = 8$, e vale $6$.

Le domande, però, si contano intere: che cosa significa allora quel
$2{,}585$? Su un tiro solo la strategia migliore richiede in media due domande
e due terzi, un po’ più di quel valore. Due facce, infatti, si individuano con
due domande e le altre quattro con tre, e la media è
$(2+2+3+3+3+3)/6 = 16/6$.

La differenza si recupera facendo domande su più tiri insieme. Due tiri, ad
esempio, hanno trentasei esiti possibili, e con le domande giuste sulla coppia,
ventotto esiti si individuano con cinque domande e otto con sei. In media
servono così $188/36 \approx 5{,}22$ domande, $2{,}61$ per tiro. Se la
partita si allunga, la media per tiro scende ancora, fino a $2{,}585$, e sotto
non va. I circa 2,6 bit di un tiro di dado, quindi, non sono il numero di
domande di una singola partita, ma il limite a cui ci si avvicina
allungandola.

Con una moneta sbilanciata il calcolo è lo stesso, con un'avvertenza: al posto
del numero di alternative si mette uno diviso la probabilità. Prendi una
moneta truccata che dà testa $9$ volte su $10$. La testa vale come
"un'alternativa su $1/0{,}9 = 1{,}11$", e richiede quasi nessuna domanda:
$0{,}15$ bit, come ci si aspetta da un esito quasi certo. La croce, invece,
vale come "una su $1/0{,}1 = 10$", quanto una faccia di un dado a dieci facce,
e porta $3{,}32$ bit: è rara, e perciò molto informativa.

I due esponenti si ottengono con una calcolatrice, e per controllarli basta
fare il calcolo nel verso facile, elevando il due. Se $0{,}15$ è giusto,
$2^{0{,}15}$ deve valere $1{,}11$, e infatti vale $1{,}11$. Se $3{,}32$ è
giusto, $2^{3{,}32}$ deve valere $10$: il risultato sta fra $2^3 = 8$ e
$2^4 = 16$, ed è $9{,}99$.

`````

`````{tab} Superiore

Definiamo **autoinformazione** (*self-information*), o sorpresa, di un esito
$x$ con probabilità $p(x)$ la quantità

$$
I(x) = -\log_2 p(x),
$$

dove il segno meno rende la quantità non negativa, poiché i logaritmi dei
numeri compresi fra $0$ e $1$ sono negativi, e la base $2$ fissa come unità di
misura il bit.

La forma logaritmica è obbligata: a meno della base, il logaritmo è l'unica
funzione continua che rende la sorpresa additiva per eventi indipendenti. Se
$p(x,y)=p(x)\,p(y)$, infatti, si ha $I(x,y)=I(x)+I(y)$, perché il logaritmo
trasforma i prodotti in somme. L'ipotesi di continuità è necessaria:
l'equazione funzionale $f(pq)=f(p)+f(q)$ ammette anche soluzioni patologiche,
che però si costruiscono soltanto rinunciando a ogni regolarità (continuità,
monotonia o misurabilità).

**Esempi.** Per la moneta equa $I=-\log_2 0{,}5 = 1$ bit; per una faccia del
dado $I=-\log_2 \tfrac{1}{6} \approx 2{,}585$ bit; per la testa della moneta
truccata $I=-\log_2 0{,}9 \approx 0{,}152$ bit; per la croce della stessa
moneta $I=-\log_2 0{,}1 \approx 3{,}322$ bit. Se al posto di $\log_2$ si usa
il logaritmo naturale, l'unità di misura si chiama *nat*: è la convenzione
adottata dalle loss di PyTorch.

`````

## L'entropia: la sorpresa media

Un singolo esito ha la sua sorpresa; una *sorgente* di esiti, come una moneta,
un dado o una lingua, ne produce molti, e ha quindi una sorpresa media. Questa
media è l'entropia: misura quanto ci aspettiamo di essere sorpresi a ogni
estrazione ({numref}`fig-entropia-monete`).

```{figure} ../figures/entropia-monete.svg
:name: fig-entropia-monete
:alt: "Due monete identiche all'aspetto con le barre delle probabilità di testa e croce: la moneta equa, 50 e 50, ha entropia di 1 bit; quella truccata, 90 e 10, di circa 0,47 bit."
:width: 85%

Due monete identiche all'aspetto, ma con entropie diverse: la moneta equa
produce in media 1 bit di sorpresa per lancio, quella truccata meno della
metà. La lettera $H$ che compare nel disegno è il simbolo con cui si indica
l'entropia, così come $\pi$ indica il pi greco: «$H = 1$ bit» si legge
«l'entropia di questa moneta è di un bit».
```

`````{tab} Elementare

Riprendiamo la moneta truccata, che dà testa 9 volte su 10. In nove lanci su
dieci la sorpresa è quasi nulla (0,15 bit), mentre una volta su dieci è grande
(3,32 bit). Per ottenere la sorpresa media si pesa ciascuna sorpresa con la
frequenza con cui si presenta: $0{,}9 \times 0{,}15 + 0{,}1 \times 3{,}32
\approx 0{,}47$ bit per lancio, meno della metà del bit intero della moneta
equa. Il risultato è ragionevole: una moneta prevedibile ci sorprende poco, e
quindi "produce" poca informazione.

In generale [l'entropia è massima quando tutti gli esiti sono ugualmente
possibili]{.pt-matita}: è la situazione di massima incertezza, che vale 1 bit
per la moneta equa e circa 2,6 bit per il dado onesto. Man mano che un esito
prevale sugli altri, l'entropia scende verso zero. Nel caso estremo una moneta
con due teste ha entropia zero, perché il suo lancio non dà mai nessuna
sorpresa.

`````

`````{tab} Superiore

Sia $p=(p_1,\dots,p_n)$ una distribuzione discreta. La sua entropia è il
valore atteso dell'autoinformazione:

$$
H(p) = -\sum_{i=1}^{n} p_i \log_2 p_i ,
$$

dove i termini con $p_i=0$ valgono $0$ per convenzione, una scelta coerente con
il limite $p\log p \to 0$.

**Verifiche.** Per la moneta equa
$H = -(0{,}5\log_2 0{,}5 + 0{,}5\log_2 0{,}5) = 1$ bit; per la moneta
truccata con $p=0{,}9$ si ha
$H \approx 0{,}9\cdot 0{,}152 + 0{,}1\cdot 3{,}322 \approx 0{,}469$ bit;
per il dado equo $H = \log_2 6 \approx 2{,}585$ bit.

L'entropia ha due proprietà strutturali. La prima è $H(p)\ge 0$, con
l'uguaglianza solo per le distribuzioni degeneri, in cui un esito è certo; la
seconda è $H(p)\le \log_2 n$, con l'uguaglianza solo per la distribuzione
uniforme. [L'entropia è quindi una misura di *incertezza*: è nulla quando
l'esito è già determinato, massima quando le $n$ alternative sono
equiprobabili]{.pt-matita}.

Entrambe le proprietà valgono nel caso discreto, mentre nel caso continuo la
prima viene meno. L'analogo dell'entropia per una densità, detto **entropia
differenziale** (*differential entropy*), $h(f) = -\int f\log_2 f$, può infatti
essere negativo non appena la densità si concentra:
$h(\mathcal{N}(0,1)) = +2{,}05$ bit, ma $h(\mathcal{N}(0,\,0{,}1^2)) = -1{,}27$.
La divergenza KL, invece, resta $\ge 0$ in entrambi i casi, e anche per questo,
quando si passa alle densità, è la divergenza, più dell'entropia, la grandezza
su cui si fonda la teoria.

`````

## Confrontare distribuzioni: cross-entropia e divergenza KL

Nel machine learning le distribuzioni in gioco sono due. La prima, $p$, è la
distribuzione vera dei dati, cioè la frequenza con cui ciascuna risposta si
presenta nel mondo. Per la moneta truccata la conosciamo, perché l'abbiamo
truccata noi; per le foto di gatti no. La seconda, $q$, è la
distribuzione che il modello assegna alle risposte, e differisce da $p$ finché
il modello non ha imparato, e in generale anche dopo. Serve quindi una misura
di quanto $q$ si discosta da $p$.

```{figure} ../figures/cross-entropy-kl-divergence.svg
:name: fig-cross-entropia-kl
:alt: "Due distribuzioni disegnate sugli stessi assi, sull'asse orizzontale le parole del vocabolario e sul verticale la probabilità: p, la realtà, e q, il modello, che le somiglia ma è spostata a destra e di forma diversa. Una parentesi in alto misura lo scarto fra i due picchi. Sulla coda sinistra un punto evidenziato segnala il caso peggiore, quello in cui la realtà assegna probabilità e il modello quasi nessuna. In basso la formula che lega le due misure."
:width: 88%

Le due curve non combaciano. La cross-entropia misura la lunghezza
media, in bit, dei messaggi che descrivono gli esiti di $p$ con un
codice costruito su $q$; la divergenza KL misura soltanto l'eccesso, cioè i
bit in più rispetto a un codice costruito su $p$, e corrisponde alla
sottrazione scritta in fondo al disegno ($H(p,q)$ è la cross-entropia,
$H(p)$ la sorpresa media della realtà,
e la doppia stanghetta si legge «rispetto a»). Lo spazio bianco fra le due
curve è un promemoria visivo, non la misura esatta dello scarto. Il punto
segnato sulla coda di sinistra è invece il caso peggiore: la realtà, ogni
tanto, produce una parola a cui il modello aveva assegnato una probabilità
quasi nulla. Lì la sorpresa è massima, e per questo la scritta accanto dice
che la KL «esplode».
```

`````{tab} Elementare

Il codice Morse assegna il segnale più corto, un punto, alla E, che in inglese
è la lettera più frequente. In un buon codice i segnali più corti vanno alle
lettere più comuni, così i messaggi restano brevi. Se telegrafi in italiano
usando il Morse *tarato sull'inglese*, l'alfabeto funziona ancora, ma le
frequenze delle lettere sono diverse: ogni tanto una lettera che per noi è
comunissima riceve un segnale lungo, e in media i messaggi diventano più lunghi
del necessario: una parte di ciò che si trasmette è sprecata.

La **cross-entropia** (*cross-entropy*) è la lunghezza media dei tuoi messaggi
quando usi il codice pensato per la lingua sbagliata: le lettere arrivano con
le frequenze della realtà ($p$), mentre i segnali corti sono distribuiti
secondo le frequenze su cui il codice è stato tarato, cioè secondo la
convinzione del modello ($q$). La **divergenza di Kullback–Leibler** è lo
spreco puro: i bit trasmessi in più rispetto al codice giusto. Vale zero solo
se $q$ coincide esattamente con $p$, e non è simmetrica: in generale,
telegrafare in italiano con il Morse tarato sull'inglese non spreca quanto
telegrafare in inglese con un Morse tarato sull'italiano.

`````

`````{tab} Superiore

Definiamo **cross-entropia** (*cross-entropy*) fra la distribuzione vera $p$ e
la distribuzione $q$ del modello la quantità

$$
H(p,q) = -\sum_i p_i \log_2 q_i ,
$$

cioè la sorpresa media che *proviamo* quando usiamo le probabilità sbagliate
$q$ mentre gli esiti si presentano secondo $p$. La **divergenza di
Kullback–Leibler** {cite}`kullback1951information` è l'eccesso della
cross-entropia rispetto al minimo possibile:

$$
D_{KL}(p\,\|\,q) = H(p,q) - H(p) = \sum_i p_i \log_2 \frac{p_i}{q_i} \;\ge\; 0,
$$

dove la disuguaglianza, detta di Gibbs, vale sempre, con l'uguaglianza se e
solo se $p=q$. Per dimostrarla si applica la disuguaglianza di Jensen al
logaritmo, che è una funzione concava: sommando sui soli $i$ con $p_i>0$ si ha

$$
-D_{KL}(p\,\|\,q)=\sum_i p_i\log_2\frac{q_i}{p_i}
\le\log_2\sum_i p_i\frac{q_i}{p_i}\le\log_2 1=0 .
$$

In particolare, se $q$ è la distribuzione uniforme $u$ su $n$ esiti, la stessa
formula dà $D_{KL}(p\,\|\,u)=\log_2 n-H(p)\ge 0$, da cui segue il limite
superiore $H(p)\le\log_2 n$. Dalla formula si vede anche quando la divergenza
smette di essere finita: se per qualche esito $p_i>0$ e $q_i=0$, il termine
$p_i\log_2(p_i/q_i)$ vale $+\infty$. Un modello che assegna probabilità zero a
un esito che si verifica subisce quindi una sorpresa infinita.

**Esempio.** Riprendiamo le due monete. Se la realtà è la moneta truccata,
$p = (0{,}9;\, 0{,}1)$, e il modello la crede equa, si ha $H(p,q)=1$ bit e
$D_{KL} = 1 - 0{,}469 \approx 0{,}531$ bit. Nel verso opposto, con la realtà
equa e il modello convinto del trucco, si ha $H(p,q) \approx 1{,}737$ bit e
$D_{KL} \approx 0{,}737$ bit. I due valori differiscono, e mostrano che la KL
è asimmetrica: in generale $D_{KL}(p\,\|\,q) \ne D_{KL}(q\,\|\,p)$. La KL,
inoltre, non soddisfa la disuguaglianza triangolare. Non è quindi una distanza
in senso matematico, anche se la si usa come misura di dissimilarità.

Il legame fra la cross-entropia e la lunghezza dei codici è un teorema. Per la
disuguaglianza di Kraft esiste un codice prefisso con lunghezze $\ell_i$ se e
solo se $\sum_i 2^{-\ell_i}\le 1$. La scelta $\ell_i=\lceil-\log_2 q_i\rceil$
soddisfa questa condizione, e se gli esiti si presentano secondo $p$ la
lunghezza media del codice è compresa fra $H(p,q)$ e $H(p,q)+1$ bit.

Per $q=p$ si ritrova il teorema della codifica di sorgente di Shannon,
$H(p)\le\mathbb{E}[\ell]<H(p)+1$ per il codice migliore. Per $q\ne p$,
invece, l'eccesso di lunghezza rispetto al codice giusto è $D_{KL}(p\,\|\,q)$,
a meno del bit di arrotondamento, che si diluisce codificando i simboli a
blocchi. In definitiva, a meno di quel bit, $H(p,q)$ è la lunghezza media dei
messaggi scritti con il codice tarato sulla distribuzione sbagliata.

`````

La cross-entropia e la divergenza KL, le due misure di
{numref}`fig-cross-entropia-kl`, differiscono per il termine $H(p)$,
l'entropia della distribuzione vera, che non dipende dal modello né dai suoi
parametri. Al variare dei parametri le due misure cambiano quindi della
stessa quantità, e per
questo motivo [minimizzare l'una o l'altra rispetto ai parametri dà lo stesso
modello]{.pt-matita}.

La cross-entropia ha però un vantaggio pratico in più: la quantità
$H(p,q)=\mathbb{E}_{x\sim p}[-\log q(x)]$ si stima dai campioni, con la media
$-\frac1N\sum_{j=1}^{N}\log q(x_j)$ sugli $N$ esempi $x_j$ estratti da $p$,
senza bisogno di conoscere $p$ in forma esplicita. Ogni foto etichettata
«gatto», infatti, è un esito estratto dalla realtà, e la media sugli esempi
contiene $p$ implicitamente, nelle frequenze con cui gli esiti compaiono. La
divergenza KL contiene invece il termine $H(p)$, che dai soli esempi non si
calcola direttamente; e di solito si dispone degli esempi, non della legge che
li ha prodotti.

## La cross-entropia come funzione di perdita

La cross-entropia porta allo stesso modello della divergenza KL, e in
più si stima dai soli esempi: per queste due ragioni è la funzione di perdita
con cui si addestra la maggior parte dei classificatori.

`````{tab} Elementare

Quando una rete neurale impara a classificare, a ogni esempio le si pone una
sola domanda: *quanto ti sorprende la risposta giusta?* Se il modello
assegnava al gatto il 90% di probabilità e l'immagine era davvero un gatto, la
sorpresa è piccola e la correzione minima; se gli assegnava il 2%, la sorpresa
è enorme e la correzione energica.

Addestrare significa quindi regolare i parametri in modo da rendere la
risposta giusta sempre meno sorprendente. La sorpresa media sugli esempi è
la cross-entropia, la lunghezza media dei messaggi scritti con il Morse
tarato male, e il modello smette di sprecare quando il suo codice (le sue
probabilità) coincide con la realtà.

Smettere di sprecare, però, non porta la cross-entropia a zero: anche con il
codice giusto i telegrammi hanno una lunghezza. Se una foto sfocata può essere
un gatto o un cane, nessuna scelta dei parametri rende certa la risposta. La
sorpresa che resta è l'incertezza dei dati stessi, e non la elimina nemmeno il
modello perfetto.

La stessa regolazione ha infine un terzo nome: scegliere i parametri con i
quali gli esempi raccolti appaiono i più plausibili. Un modello che si
sorprende poco delle risposte giuste, infatti, è un modello che le riteneva
probabili. [Sorprendersi poco della risposta giusta e trovare plausibili gli
esempi raccolti sono quindi la stessa regolazione dei parametri, vista da due
lati]{.pt-matita}.

`````

`````{tab} Superiore

Minimizzare la cross-entropia rispetto ai parametri $\theta$ del modello
equivale a minimizzare la divergenza KL, perché

$$
H(p, q_\theta) = H(p) + D_{KL}(p\,\|\,q_\theta)
$$

e il termine $H(p)$ non dipende da $\theta$. Poiché la divergenza KL non è mai
negativa, il minimo teorico della loss non è zero, ma l'entropia dei dati,
la loro incertezza irriducibile.

Si noti che il simbolo $p$ indica qui due oggetti diversi. Se $p$ è la
distribuzione condizionata vera del processo che genera i dati, il limite
inferiore della loss è la sua entropia media sugli ingressi,
$\mathbb{E}_{\mathbf{x}}\big[H(p(\cdot\mid\mathbf{x}))\big]$. Questa quantità
è positiva non appena l'etichetta non è una funzione deterministica
dell'ingresso (ad esempio per una foto sfocata), e nessun modello può scendere
sotto di essa. Se invece $p$ è il bersaglio empirico di un singolo esempio
(«questa immagine è un gatto» con probabilità $1$ e tutte le altre classi a
zero), allora $H(p) = 0$ e il limite inferiore è zero.

Le due affermazioni convivono, e spiegano perché durante l'addestramento la
loss di *validazione* e quella sul *training* set si comportano in modo
diverso. Anche la loss di validazione si calcola su bersagli certi,
un'etichetta per esempio; su esempi nuovi, però, la sua media tende a
$\mathbb{E}_{\mathbf{x}}\big[H(p(\cdot\mid\mathbf{x}))+D_{KL}\big(p(\cdot\mid\mathbf{x})\,\|\,q_\theta(\cdot\mid\mathbf{x})\big)\big]$,
che è il limite inferiore vero più l'errore del modello. La formula è in bit,
mentre la loss delle librerie usa il logaritmo naturale e misura le stesse
quantità in nat, moltiplicate per $\ln 2$.

Sul training set, invece, un modello abbastanza ricco può assegnare
probabilità quasi $1$ all'etichetta che ogni esempio ha ricevuto, rumore
compreso. La loss scende allora quasi a zero perché il modello ha memorizzato
quelle estrazioni, non perché il processo sia diventato certo.

Sulla distribuzione empirica del training set, inoltre, la cross-entropia
coincide con la log-verosimiglianza negativa media, e minimizzarla *è* la
stima di massima verosimiglianza della {doc}`sezione su probabilità e statistica
</Matematica/probabilita-statistica>`. [Le tre prospettive (minimizzare la
cross-entropia, avvicinare $q_\theta$ a $p$ nel senso della KL, massimizzare la
verosimiglianza) sono la stessa operazione]{.pt-matita}. È l'operazione che
esegue `nn.CrossEntropyLoss` di PyTorch: la loss di un esempio è
$\ell=-\log \hat{y}_c$ (dove $\hat{y}_c$ è la probabilità che il modello
assegna alla classe corretta $c$), e $\mathcal{L}$ è la media di questa loss
sugli esempi. La sezione
{doc}`Da dove viene la loss </RetiNeurali/da-dove-viene-la-loss>` mostra che
questa funzione di perdita discende da una distribuzione categorica
sull'uscita, e non è una scelta indipendente.

`````

## Due variabili: entropia condizionata e informazione mutua

Entropia, cross-entropia e divergenza KL riguardano una variabile alla volta.
Nel machine learning, però, le variabili sono almeno due, l'ingresso $X$ e
l'etichetta $Y$, e ci chiediamo quanto la conoscenza della prima riduca, in
media, l'incertezza sulla seconda.

L’**entropia condizionata** (*conditional entropy*) $H(Y\mid X)$ è
l'incertezza che resta su $Y$ dopo aver osservato $X$, mediata sui valori di
$X$. La differenza fra l'incertezza di prima e quella di dopo,

$$
I(X;Y) = H(Y) - H(Y\mid X),
$$

è l’**informazione mutua** (*mutual information*).

L'informazione mutua ricompare con altri nomi. È l’*information gain* con cui
un {doc}`albero di decisione </MachineLearning/alberi-ensemble>` sceglie la
domanda da porre; è la base dell'NMI (*normalized mutual information*),
l'indice che confronta due {doc}`raggruppamenti
</MachineLearning/valutare-un-raggruppamento>`; è infine la quantità a cui
l’{doc}`apprendimento auto-supervisionato </AutoSupervisione/collasso-e-misura>`
lega la propria perdita InfoNCE.

`````{tab} Elementare

Un amico tira un dado e, prima di mostrarlo, ti dice soltanto «è uscito un
numero pari». Prima della frase le facce possibili erano sei, circa
$2{,}585$ bit di incertezza; dopo sono tre, $2$, $4$ e $6$, e restano circa
$1{,}585$ bit. La frase dell'amico valeva quindi la differenza, un bit, e
questo bit è l'informazione mutua fra «pari o dispari» e la faccia del dado.

La faccia si può anche scoprire con due domande in sequenza. Prima si chiede
se è pari, e la risposta vale un bit; poi si chiede quale sia fra le tre facce
rimaste, e questa risposta vale un bit e mezzo abbondante. In tutto si arriva a
$2{,}585$, come prima. In generale, l'incertezza su due cose insieme è uguale
all'incertezza sulla prima più quella che resta sulla seconda, una volta
conosciuta la prima.

Il ragionamento vale anche al rovescio. Chi vede la faccia sa anche se è
pari, quindi conoscere la faccia elimina tutta l'incertezza sulla parità, che
era di un bit. Anche in questo verso l'informazione vale un bit: quanto una
cosa dice dell'altra non dipende da quale delle due si conosce per prima.

Se invece l'amico ti dice che tempo fa a Roma, non ti dice niente sul dado:
dopo la frase le facce possibili sono ancora sei, e l'informazione mutua è
zero. Questo accade ogni volta che le due cose non hanno niente a che fare
l'una con l'altra, e solo allora.

Il punto delicato della definizione sta in due parole, «in media». Considera
un esame per una malattia che colpisce una persona su cento. Prima dell'esame
il dubbio è minimo, perché quasi certamente sei sano: circa $0{,}08$ bit. Se
l'esame risulta positivo, la probabilità di essere malato sale a una su sei, e
il dubbio diventa otto volte più grande, $0{,}65$ bit: quella notizia ti ha
confuso le idee invece di chiarirle.

Un risultato positivo, però, capita di rado, mentre un negativo capita quasi
sempre e riduce il dubbio quasi a zero. Se si contano le due risposte ciascuna
con la sua frequenza, l'esame dimezza l'incertezza: dopo restano in
media $0{,}04$ bit. [Una singola notizia può aumentare il dubbio, ma una fonte
di notizie, in media, non lo aumenta mai]{.pt-matita}.

Infine, l'informazione non cresce passando di bocca in bocca. Se l'amico
riferisce la sua frase a un terzo, e il terzo la riferisce a te, sul dado puoi
sapere al massimo quel bit, e spesso meno, se lungo la strada la frase si
storpia.

`````

`````{tab} Superiore

Per due variabili discrete con distribuzione congiunta $p(x,y)$, l’**entropia
congiunta** (*joint entropy*) è $H(X,Y)=-\sum_{x,y}p(x,y)\log_2 p(x,y)$, e
l'entropia condizionata è la media delle entropie delle distribuzioni
condizionate,

$$
H(Y\mid X)=\sum_x p(x)\,H(Y\mid X=x)
=-\sum_{x,y}p(x,y)\log_2 p(y\mid x).
$$

Dalla fattorizzazione $p(x,y)=p(x)\,p(y\mid x)$ segue la **regola della
catena** (*chain rule*) $H(X,Y)=H(X)+H(Y\mid X)$. Scrivendola nei due versi si
ottiene $I(X;Y)=H(Y)-H(Y\mid X)=H(X)-H(X\mid Y)=H(X)+H(Y)-H(X,Y)$, e quindi
l'informazione mutua è simmetrica. Nel caso del dado, ad esempio, se $X$ è la
parità e $Y$ la faccia, si ha $H(Y)=\log_2 6$, $H(Y\mid X)=\log_2 3$,
$H(X\mid Y)=0$, e da entrambi i lati $I=1$ bit.

L'informazione mutua si può scrivere anche come divergenza KL fra la
distribuzione congiunta e il prodotto delle marginali,

$$
I(X;Y)=D_{KL}\big(p(x,y)\,\|\,p(x)\,p(y)\big)
=\mathbb{E}_{p(x,y)}\!\left[\log_2\frac{p(x,y)}{p(x)\,p(y)}\right]\ge 0,
$$

e quindi, per la disuguaglianza di Gibbs, è non negativa, ed è nulla se e solo
se $X$ e $Y$ sono indipendenti. Ne segue $H(Y\mid X)\le H(Y)$, cioè
[condizionare non aumenta l'entropia *in media*]{.pt-matita}.

Per un singolo valore, invece, è possibile che $H(Y\mid X=x)>H(Y)$, come
mostra il caso di un esame diagnostico. Siano $Y$ lo stato di salute e $X$
l'esito dell'esame, con prevalenza $0{,}01$, sensibilità $0{,}99$ e falsi
positivi al $5\%$. Si ottiene allora $H(Y)\approx 0{,}081$ bit e
$H(Y\mid X=+)\approx 0{,}650$, mentre in media $H(Y\mid X)\approx 0{,}040$ e
$I(X;Y)\approx 0{,}041$ bit. Analogamente, la quantità sotto il valore atteso,
detta **informazione mutua puntuale** (*pointwise mutual information*),
$\operatorname{pmi}(x,y)=\log_2\frac{p(x,y)}{p(x)\,p(y)}$, può essere
negativa, mentre la sua media non lo è mai {cite}`cover2006elements`.

Per gli usi successivi servono due fatti. Il primo è la **disuguaglianza
dell'elaborazione dei dati** (*data processing inequality*): se
$X\to Y\to Z$ è una catena di Markov, come un dato, la sua rappresentazione e
una funzione di quella rappresentazione, allora $I(X;Z)\le I(X;Y)$. In altri
termini, nessuna elaborazione di $Y$ crea informazione su $X$ che $Y$ non
contenesse già.

Il secondo riguarda la stima. Su variabili continue e ad alta dimensione
l'informazione mutua non si calcola, ma la si maggiora o la si minora con
stimatori variazionali. L'InfoNCE dell'auto-supervisione, in particolare, ne
fornisce un minorante che non supera $\log N$, dove $N$ è il numero di esempi
messi a confronto.

```python
import numpy as np

def H(p):
    p = np.asarray(p, dtype=float).ravel()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def info_mutua(congiunta):
    """I(X;Y) = H(X) + H(Y) - H(X,Y), dalla tabella della congiunta."""
    c = np.asarray(congiunta, dtype=float)
    return H(c.sum(axis=1)) + H(c.sum(axis=0)) - H(c)

# il dado: righe = pari/dispari, colonne = facce 1..6
dado = np.zeros((2, 6))
for faccia in range(1, 7):
    dado[faccia % 2, faccia - 1] = 1 / 6
print(round(info_mutua(dado), 4))                   # -> 1.0

# l'esame: righe = sano/malato, colonne = negativo/positivo
prev, sens, fp = 0.01, 0.99, 0.05
esame = np.array([[(1 - prev) * (1 - fp), (1 - prev) * fp],
                  [prev * (1 - sens),     prev * sens]])
print(round(H(esame.sum(axis=1)), 4), round(info_mutua(esame), 4))
# -> 0.0808 0.0407
positivo = esame[:, 1] / esame[:, 1].sum()      # P(Y | X = +)
negativo = esame[:, 0] / esame[:, 0].sum()      # P(Y | X = -)
print(round(H(positivo), 4), round(H(negativo), 4),
      round(H(esame.sum(axis=1)) - info_mutua(esame), 4))
# -> 0.65 0.0016 0.0401
```

`````

## La perplessità: quante facce ha il dado

Dall'entropia si ricava una misura più immediata da interpretare, molto usata
da chi costruisce modelli di linguaggio.

```{figure} ../figures/perplessita-righello.svg
:name: fig-perplessita-righello
:alt: "Due righelli paralleli e allineati: in alto le facce del dado equivalente, con le tacche a 1, 2, 4, 8 e 16; in basso i bit di sorpresa media, con le tacche a 0, 1, 2, 3 e 4. Le tacche cadono negli stessi punti perché raddoppiare le facce costa un bit. Quattro linee verticali tratteggiate collegano i due righelli e segnano quattro sorgenti: la moneta truccata a 0,47 bit e 1,4 facce, la moneta equa a 1 bit e 2 facce, il dado onesto a 2,59 bit e 6 facce, un modello di linguaggio di perplessità 20 a 4,32 bit e 20 facce."
:width: 96%

Un righello solo, con due scale diverse sui due bordi. La perplessità non
aggiunge niente all'entropia: la esprime in facce invece che in bit, e le
facce raddoppiano dove i bit crescono di uno.
```

La perplessità è l'esponenziale dell'entropia: traduce l'incertezza nel numero
di alternative equiprobabili che darebbero la stessa entropia. Per la moneta
equa, ad esempio, si ottengono $2^1 = 2$ facce, per quella truccata
$2^{0{,}47} \approx 1{,}4$, e in {numref}`fig-perplessita-righello` ciascuna
coppia di valori è lo stesso punto letto sui due bordi. Anche un valore non
intero ha un significato preciso: $2^{0{,}47}\approx1{,}4$ vuol dire meno di
due alternative effettive, perché l'entropia è inferiore a un bit.

`````{tab} Elementare

Dire «entropia 2,585 bit» non è intuitivo; dire «incerto come un dado a sei
facce» lo è. La **perplessità** (*perplexity*) fa proprio questa traduzione,
dai bit alle facce di un dado. Vale 2 per la moneta equa, 6 per il dado
onesto e circa 1,4 per la moneta truccata, che lascia quasi nessun dubbio:
poco più di un'alternativa sola. Un modello di linguaggio con perplessità 20 è
incerto, a ogni parola, *come se* tirasse un dado a 20 facce. Meno facce vuol
dire un modello più sicuro: per questo la perplessità deve scendere, e non può
comunque andare sotto $1$ (nessun dubbio).

`````

`````{tab} Superiore

La **perplessità** (*perplexity*) di una distribuzione è

$$
\mathrm{PP}(p) = 2^{H(p)},
$$

che è l'esponenziale dell'entropia nella stessa base del logaritmo. In
particolare, per la distribuzione uniforme su $n$ esiti si ha
$\mathrm{PP} = 2^{\log_2 n} = n$, che è appunto il numero di alternative. Si
ottiene così $2^{1}=2$ per la moneta equa, $2^{\log_2 6}=6$ per il dado e
$2^{0{,}469}\approx 1{,}38$ per la moneta truccata.

Un modello $q$ valutato su un testo $w_1,\dots,w_T$ ha perplessità
$\mathrm{PP}=2^{H(p,q)}$, dove
$H(p,q)\approx-\frac1T\sum_{t=1}^{T}\log_2 q(w_t\mid w_{<t})$; quindi
$\mathrm{PP}=\big(\prod_{t}q(w_t\mid w_{<t})\big)^{-1/T}$: la media
geometrica degli inversi delle probabilità assegnate alle parole effettivamente
occorse. La perplessità di un modello si minimizza, e il suo limite inferiore è
$1$, che si raggiunge assegnando probabilità $1$ a ogni parola occorsa. Nei
modelli di linguaggio si usa la perplessità *per parola*, che la
{doc}`sezione sui modelli n-gram </NaturalLanguageProcessing/modelli-ngram>`
riprende con esempi numerici.

`````

## Il limite della compressione

La conseguenza più concreta del lavoro di Shannon è che l'entropia fissa il
limite della compressione. Comprimere un file, come fanno `zip` e `gzip`, vuol
dire riscriverlo in forma più corta, in modo da poterlo poi ricostruire
identico. Shannon dimostrò che nessun codice senza perdita può avere, in media,
una lunghezza per simbolo inferiore all’**entropia per simbolo** (*entropy
rate*) della sorgente che produce il messaggio,

$$
h = \lim_{n\to\infty}\frac{H(X_1,\dots,X_n)}{n},
$$

che, per una sorgente stazionaria, è la sorpresa media di un simbolo quando è
noto tutto ciò che lo precede.

Se i simboli sono indipendenti, $h$ coincide con la $H$ di un simbolo solo. Se
invece la sorgente ha memoria, e ogni simbolo dipende da quelli che lo
precedono, $h$ è più piccola, e l'entropia calcolata sulle sole frequenze dei
simboli (quella *di ordine zero*) sovrastima il limite. Una lingua, ad esempio,
ha memoria: dopo una «q» arriva quasi sempre una «u», e dopo «il gatto ne» le
continuazioni plausibili sono poche.

La differenza si vede bene su una sorgente con memoria costruita apposta, di
cui si conosce la struttura: si estraggono a caso ventimila parole da un
elenco di sei e si mettono una dietro l'altra. La sorgente vera produce
$\log_2 6 \approx 2{,}6$ bit ogni volta che sceglie una parola, e poiché le
parole sono lunghe in media poco più di cinque caratteri, ne produce meno di
mezzo bit per carattere.

Se invece si conta soltanto la frequenza di ciascuna lettera, senza
accorgersi che le lettere arrivano in gruppi obbligati, la sorpresa media sale
a $3{,}36$ bit per carattere. Compresso con `gzip`, un compressore qualunque,
lo stesso testo scende a circa $0{,}8$ bit per carattere, un quarto di quel
presunto limite invalicabile.

Nessun teorema è violato: il calcolo sulle frequenze ignorava la ridondanza
fra un carattere e il successivo, che gzip sfrutta. Il compressore
resta comunque sopra il mezzo bit della sorgente vera, perché, essendo
generico, non conosce in anticipo la struttura del testo e deve scoprirla dal
testo stesso.

Nel 1951 Shannon stimò che l'entropia per simbolo dell'inglese scritto fosse
di circa un bit per lettera {cite}`shannon1951prediction`. Il valore va
confrontato con i quasi $5$ bit che darebbero ventisei lettere equiprobabili,
se si tenesse conto soltanto di quante sono. La differenza fra i due valori è
la ridondanza della lingua: uno zip comprime bene un testo perché la ridondanza
è ancora intatta, mentre su un file già compresso, da cui è stata tolta, non
guadagna più niente.

Un compressore assegna codici corti ai simboli frequenti. Un modello che
predice il simbolo successivo dà probabilità più precise, perché condizionate a
ciò che è appena stato letto, e con la codifica aritmetica queste probabilità
diventano un codice: un modello $q$ scrive un testo $x_1\dots x_T$ in circa
$-\sum_{t=1}^{T}\log_2 q(x_t\mid x_{<t})$ bit, $T$ volte la sua
cross-entropia per simbolo. Dove il modello indovina, la sorpresa è quasi zero
e non resta quasi niente da scrivere.

[Predire bene e comprimere bene sono quindi lo stesso problema]{.pt-matita}: la
funzione di perdita con cui si addestra un modello linguistico è, a meno della
base del logaritmo, la lunghezza media per simbolo del testo compresso con
quel modello.

## In pratica, con NumPy

```python
import numpy as np

def entropia(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                        # convenzione: 0·log 0 = 0
    return -(p * np.log2(p)).sum()

equa     = [0.5, 0.5]
truccata = [0.9, 0.1]
dado     = np.full(6, 1/6)

print(entropia(equa))                   # 1.0
print(entropia(truccata))               # ~0.4690
print(entropia(dado))                   # ~2.5850

def cross_entropia(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    m = p > 0
    return -(p[m] * np.log2(q[m])).sum()

# la realtà è truccata, il modello crede la moneta equa
H_pq = cross_entropia(truccata, equa)   # 1.0
kl   = H_pq - entropia(truccata)        # ~0.5310: lo "spreco" in bit
print(H_pq, kl)

# perplessità: 2^H, il numero di alternative equiprobabili
print(2**entropia(equa), 2**entropia(dado))   # 2.0  6.0
```

Sulla sorgente con memoria delle sei parole il calcolo confronta l'entropia di
ordine zero, che conta soltanto la frequenza di ciascun carattere e non vede i
gruppi obbligati di lettere, con la lunghezza del testo compresso da gzip.

```python
import gzip

rng = np.random.default_rng(0)
parole = ["gatto ", "cane ", "topo ", "riso ", "muro ", "tetto "]
testo = "".join(rng.choice(parole) for _ in range(20_000))

# sorpresa media contando SOLO quanto è frequente ciascun carattere
_, conteggi = np.unique(list(testo), return_counts=True)
h_zero = entropia(conteggi / conteggi.sum())

# quanto ci mette davvero un compressore ordinario, in bit per carattere
compresso = gzip.compress(testo.encode(), 9)
gzip_per_carattere = 8 * len(compresso) / len(testo)

print(f"{h_zero:.2f}  {gzip_per_carattere:.2f}")
```

```text
3.36  0.80
```

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- L'informazione è sorpresa: una notizia scontata (domani sorge il sole) non
  informa, una rara sì. Si misura in bit, e un bit corrisponde a una domanda
  ben posta, con risposta sì o no, che dimezza le possibilità.
- L’entropia è la sorpresa media di una sorgente: 1 bit per lancio con la
  moneta equa, circa 0,47 con quella truccata che dà testa nove volte su
  dieci, circa 2,585 con il dado a sei facce. È massima quando tutti gli esiti
  sono ugualmente possibili, nulla quando l'esito è già deciso in partenza.
- La cross-entropia è la lunghezza media dei messaggi scritti con il codice
  sbagliato (il Morse tarato sull'inglese, usato per l'italiano). La
  divergenza di Kullback–Leibler è lo spreco puro, cioè i bit trasmessi in
  più rispetto al codice giusto: non è mai negativa, vale zero solo se il
  modello coincide con la realtà, e cambia a seconda del verso in cui si
  sbaglia, per cui non è una distanza.
- Addestrare un classificatore rendendo la risposta giusta sempre meno
  sorprendente, avvicinare le credenze del modello alla realtà e scegliere i
  parametri che rendono i dati più plausibili sono tre nomi per la stessa
  operazione.
- L'informazione mutua è quanto un fatto dice di un altro: l'incertezza sul
  secondo meno quella che resta dopo aver saputo il primo (un bit, per «è
  pari» sul dado). È uguale nei due versi, vale zero solo fra cose che non
  hanno niente a che fare l'una con l'altra, e in media una notizia non
  aumenta mai il dubbio, anche se una notizia singola può farlo.
- La perplessità traduce l'entropia in facce del dado: quante alternative
  ugualmente probabili darebbero la stessa incertezza (2 per la moneta equa,
  6 per il dado). Meno facce vuol dire meno incertezza, quindi la perplessità
  di un modello deve scendere, e sotto $1$ non va. Serve a valutare i modelli
  di linguaggio.
- La compressione senza perdite ha un limite, l'entropia per simbolo della
  sorgente: la sorpresa media che porta ogni pezzo del messaggio, tenuto conto
  di tutto ciò che lo precede. In un testo, che ha memoria, questo limite è
  molto più basso di quello che si calcolerebbe dalle sole frequenze delle
  lettere, e per questo uno zip fa meglio di quel calcolo ingenuo, mentre su un
  file già compresso non guadagna niente.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- L'informazione è sorpresa: un esito di probabilità $p$ vale $-\log_2 p$
  bit, e vale tanto di più quanto più è raro.
- L’entropia $H(p)=-\sum_i p_i \log_2 p_i$ è la sorpresa media: 1 bit per la
  moneta equa, 0,47 per quella truccata, 2,585 per il dado. È massima per la
  distribuzione uniforme e nulla quando l'esito è certo.
- La cross-entropia $H(p,q)$ è la lunghezza media dei messaggi scritti con il
  "codice" sbagliato, e la divergenza KL $D_{KL}(p\,\|\,q)=H(p,q)-H(p)\ge 0$
  ne è l'eccesso rispetto al codice giusto. È asimmetrica, e quindi non è una
  distanza.
- Minimizzare la cross-entropia come loss, minimizzare la KL fra dati e
  modello e massimizzare la verosimiglianza sono tre nomi per la stessa
  operazione.
- L'informazione mutua
  $I(X;Y)=H(Y)-H(Y\mid X)=D_{KL}\big(p(x,y)\,\|\,p(x)p(y)\big)\ge 0$ è
  simmetrica, e nulla se e solo se $X$ e $Y$ sono indipendenti. Condizionare
  riduce l'entropia in media, non per ogni valore osservato; lungo una catena
  $X\to Y\to Z$, inoltre, vale $I(X;Z)\le I(X;Y)$.
- La perplessità $2^{H}$ traduce l'entropia in "facce del dado". La
  perplessità di un modello si minimizza, ha come limite inferiore $1$ e serve
  a valutare i modelli di linguaggio.
- Il limite della compressione senza perdite è l’entropia per simbolo
  (*entropy rate*) $\lim_n H(X_1,\dots,X_n)/n$, non la $H$ di ordine zero
  calcolata sulle frequenze marginali. Per una sorgente con memoria la seconda
  sovrastima il limite, anche di molto se la memoria è forte, e un compressore
  generico scende sotto di essa senza contraddire Shannon.
```
`````

Tutte queste grandezze si misurano in bit. Anche la memoria del computer si
conta in bit, cioè in cifre binarie, ma lì il numero di cifre è fissato una
volta per tutte, e ogni numero reale deve essere rappresentato con quelle
cifre. Che cosa si perde in questa rappresentazione, e come si evita che
l'errore cresca durante un calcolo, è l'argomento
dell’{doc}`analisi numerica <analisi-numerica>`.
