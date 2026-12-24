---
titolo_ricerca: "Alberi decisionali ed ensemble: random forest e boosting"
descrizione: "Come funzionano gli alberi decisionali e perché combinarli aiuta:
  instabilità, bagging, random forest e boosting, che corregge gli errori uno
  alla volta."
---
# Alberi decisionali e metodi ensemble

Nel gioco da tavolo *Indovina chi?* ciascun giocatore deve scoprire il
personaggio misterioso scelto dall'avversario, e può farlo soltanto con
domande a cui si risponde sì o no: «Porta gli occhiali?», «Ha i capelli
neri?». Ogni risposta elimina metà dei sospetti, e si continua a chiedere
finché ne resta uno solo. Un **albero decisionale** (*decision tree*) ragiona
allo stesso modo: pone una serie di domande sulle caratteristiche di un
esempio, sceglie ciascuna domanda perché separi i casi nel modo più netto
possibile, e alla fine arriva a una risposta.

La regressione lineare e la regressione logistica della {doc}`sezione
sull'apprendimento supervisionato <apprendimento-supervisionato>` sono modelli
lineari: la prima traccia una retta che segue l'andamento dei punti, la seconda
una retta che li divide in due gruppi. Gli alberi appartengono a un'altra
famiglia, e c'è un tipo di dati su cui danno il meglio: i dati in tabella,
organizzati in righe e colonne come in un foglio di calcolo, dove ogni colonna
è una caratteristica di natura diversa (un'età, un reddito, una categoria). Su
questi dati gli alberi, e ancora di più i gruppi di alberi che votano insieme,
restano difficili da battere per le reti neurali quando l'insieme di dati ha
dimensione media, dell'ordine dei diecimila esempi
{cite}`grinsztajn2022why`; su insiemi di altre dimensioni il confronto resta
aperto.

Gli alberi meritano attenzione anche per un'altra ragione: un albero poco
profondo è interpretabile, perché lo si può leggere, stampare e seguire una
domanda dopo l'altra. È quindi un modello trasparente (*white box*), il
contrario di una scatola nera (*black box*), che dà la risposta senza spiegare
come ci è arrivata. L'esempio tipico di scatola nera è una grande rete neurale,
il modello dei prossimi capitoli.

Quando dalla decisione dipende qualcosa di importante, come un prestito negato
o una diagnosi, poter spiegare il *perché* diventa un requisito. La
trasparenza, però, vale solo finché l'albero resta piccolo: un albero con
migliaia di foglie non si riesce più a leggere, e una foresta di centinaia di
alberi non si legge affatto.

## L'albero decisionale: dividere per domande

L'algoritmo classico per costruire un albero decisionale si chiama **CART**
(*Classification And Regression Trees*), ed è stato introdotto nel 1984 da Leo
Breiman e colleghi {cite}`breiman1984classification`. CART cerca la domanda
che separa meglio i dati e poi ripete la stessa ricerca, in modo ricorsivo, su
ciascuno dei due gruppi che ne risultano: la procedura si applica identica a
ogni nuovo sottogruppo, finché resta qualcosa da dividere.

L'albero è fatto di **nodi**. Si parte dal nodo in cima, la **radice**, che
contiene la prima domanda, e si scende a destra o a sinistra secondo la
risposta, passando per altri nodi con altre domande. Ci si ferma in un nodo che
non ha più domande sotto di sé, una **foglia**, dove si trova la risposta
finale. In informatica, per convenzione, gli alberi si disegnano a testa in giù
rispetto a quelli veri: la radice sta in alto e le foglie in basso.

Ogni domanda confronta una caratteristica con una soglia, ad esempio
«reddito < 25 000 €?» oppure «età < 30?». Una delle due risposte manda
l'esempio a sinistra, l'altra a destra, e una divisione di questo tipo si
chiama **split**.

La stessa costruzione ha anche una lettura geometrica. Se ogni colonna è una
direzione dello spazio, ogni esempio è un punto, e ogni split taglia una
regione con una linea parallela a uno degli assi. L'insieme degli split divide
così lo spazio delle caratteristiche (con due colonne, il foglio su cui sono
disegnati i punti) in rettangoli con i lati paralleli agli assi
({numref}`fig-albero-decisionale`). Nella figura, ad esempio, una domanda sul
reddito traccia una riga orizzontale e una domanda sull'età una riga verticale,
mentre un taglio in diagonale non si può ottenere. Ogni foglia dell'albero
corrisponde a uno di questi rettangoli, e l'albero assegna la stessa risposta
a tutti i punti che vi cadono.

```{figure} ../figures/albero-decisionale.svg
:name: fig-albero-decisionale
:alt: "A sinistra un piano cartesiano con asse orizzontale «età» e asse verticale «reddito», partizionato da due tagli ortogonali agli assi in tre regioni rettangolari colorate; i punti di due classi cadono ciascuno nella propria regione. A destra lo schema ad albero corrispondente: il nodo radice chiede «età minore di 30?», i rami portano a un secondo nodo che chiede «reddito minore di 25 mila?» e a tre foglie colorate come le regioni del piano."
:width: 100%

Un albero decisionale divide lo spazio in rettangoli. A sinistra il piano
età–reddito tagliato da due split, a destra l'albero corrispondente. Ogni
foglia colorata corrisponde a una regione del piano, e l'albero assegna la
stessa classe a tutta la regione.
```

Per tradurre in un numero l'idea di «separare meglio» serve una misura di
**impurità** (*impurity*), che dice quanto un gruppo è mescolato fra classi
diverse. Un gruppo i cui esempi appartengono tutti alla stessa classe è puro, e
la sua impurità vale zero; un gruppo diviso a metà fra due classi è invece il
più impuro possibile. La domanda migliore è quindi quella che, dopo lo split,
lascia i due gruppi il più puri possibile.

`````{tab} Elementare

Un negozio online vuole sapere in anticipo quali visitatori compreranno. Sulla
scrivania del proprietario c'è un barattolo con dieci biglietti, uno per ogni
cliente già passato dal negozio. Su ciascun biglietto sono annotate le
caratteristiche del cliente, ad esempio quante volte ha visitato il sito e il
suo reddito, e l'esito: ha comprato oppure no. Cinque hanno comprato, cinque
no.

Il proprietario usa il barattolo per un gioco. Pesca un biglietto e prende
l'esito che c'è scritto come la sua previsione; poi lo rimette dentro, pesca
un secondo biglietto e controlla se la previsione vale anche per quel secondo
cliente. Indovina quando i due biglietti pescati riportano lo stesso esito.

Se i biglietti di chi ha comprato sono una frazione $p$ del barattolo, un
biglietto di questo tipo esce con probabilità $p$ alla prima pescata e con
probabilità $p$ alla seconda. Poiché la seconda pescata non dipende in nulla
dalla prima, le probabilità si moltiplicano, e i biglietti sono entrambi di chi
ha comprato con probabilità $p \cdot p = p^2$; lo stesso vale per i biglietti
di chi non ha comprato. Sommando i due quadrati, uno per ciascun esito, si
ottiene la probabilità che i due biglietti coincidano, cioè di indovinare. Le
pescate o coincidono o sono diverse, senza terze vie, per cui la probabilità di
sbagliare è $1$ meno la somma dei quadrati.

Questa probabilità, che misura quanto spesso il barattolo inganna chi ci gioca,
si chiama **indice di Gini** ed è la misura di impurità più usata. Un barattolo
che contiene soltanto biglietti di acquirenti, ad esempio, non fa sbagliare
mai, e il suo indice di Gini vale zero; il barattolo del negozio, metà e metà,
è quello che inganna più di ogni altro. Nei calcoli questo barattolo di
partenza si chiama «padre», perché fra poco verrà diviso in due:

$$
\text{Gini}_\text{padre} = 1 - \left(\tfrac{5}{10}\right)^2 - \left(\tfrac{5}{10}\right)^2
= 1 - 0{,}25 - 0{,}25 = 0{,}5 .
$$

A questo punto il proprietario divide i biglietti in due barattoli, secondo la
risposta alla domanda «ha visitato il sito almeno 3 volte?». Nel barattolo dei
«sì» finiscono 4 biglietti, e tutti e 4 sono di clienti che hanno comprato; nel
barattolo dei «no» ne finiscono 6, e uno solo di questi clienti ha comprato.

$$
\begin{aligned}
\text{Gini}_\text{sì} &= 1 - \left(\tfrac{4}{4}\right)^2 - \left(\tfrac{0}{4}\right)^2 = 0 ,
\\
\text{Gini}_\text{no} &= 1 - \left(\tfrac{1}{6}\right)^2 - \left(\tfrac{5}{6}\right)^2
= 1 - \tfrac{1}{36} - \tfrac{25}{36} = 1 - \tfrac{26}{36} \approx 0{,}278 .
\end{aligned}
$$

Nel primo barattolo non si sbaglia più, e nel secondo si sbaglia poco più di
una volta su quattro. Per sapere quanto inganna la coppia di barattoli si gioca
in entrambi, ma non lo stesso numero di volte: un cliente preso a caso fra i
dieci finisce più spesso nel barattolo da 6 che in quello da 4. Ciascun
barattolo conta quindi per la sua quota di biglietti, in una media pesata:

$$
\tfrac{4}{10}\cdot 0 + \tfrac{6}{10}\cdot 0{,}278 \approx 0{,}167 .
$$

Il guadagno della domanda è di quanto è diminuito l'inganno:
$0{,}5 - 0{,}167 = 0{,}333$. Il proprietario prova allo stesso modo ogni
domanda possibile su ogni caratteristica dei clienti, tiene quella con il
guadagno più alto e ricomincia il gioco dentro ciascuno dei due barattoli
nuovi.

Per una caratteristica come il reddito, però, le domande possibili sembrano
infinite: minore di 25 000, minore di 25 001, minore di 25 002, e così via. Il
proprietario allora mette i biglietti in fila in ordine di reddito e cerca il
punto in cui tagliare la fila. Se ad esempio fra 24 000 e 26 000 euro non c'è
nessun cliente, tagliare a 24 500 oppure a 25 900 separa gli stessi biglietti:
è la stessa domanda scritta in mille modi. Contano quindi soltanto i tagli fra
un biglietto e quello che lo segue nella fila, e con diecimila clienti sono al
massimo novemilanovecentonovantanove per ogni caratteristica.

[Il proprietario non torna mai sui suoi passi]{.pt-matita}: una volta divisi, i
biglietti non tornano nel barattolo di partenza, e la prima domanda resta
quella che dava il guadagno più alto in quel momento. Eppure una domanda un po’
peggiore in cima avrebbe potuto preparare due domande ottime al passo
successivo, e portare a un albero finale migliore; nessuno lo scoprirà, perché
il proprietario non ha mai provato quella strada. Questo modo di procedere ha
quindi un vantaggio e un limite: l'albero si costruisce in fretta, ma nessuno
garantisce che sia il migliore possibile.

`````

`````{tab} Superiore

Sia $p_k$ la frazione di esempi di classe $k$ in un nodo. Le due misure di
impurità classiche sono l’**indice di Gini** e l’**entropia**:

$$
G = 1 - \sum_{k=1}^{K} p_k^2 ,
\qquad
H = - \sum_{k=1}^{K} p_k \log_2 p_k ,
$$

dove $K$ è il numero di classi. Entrambe valgono $0$ su un nodo puro ($p_k = 1$
per una sola classe) e raggiungono il massimo sulla distribuzione uniforme.
Consideriamo uno split che manda una frazione $w_L$ degli esempi nel figlio
sinistro e la frazione $w_R = 1 - w_L$ nel figlio destro. La sua qualità si
misura con la **riduzione di impurità**, che con l'entropia prende il nome di
*information gain*:

$$
\Delta = I_\text{padre} - \big(w_L\, I_L + w_R\, I_R\big) ,
$$

dove $I$ è l'impurità scelta (Gini o entropia) e i pesi $w_L, w_R$ tengono
conto della numerosità dei due figli. Fra tutte le coppie (caratteristica,
soglia) CART sceglie quella che massimizza $\Delta$, e procede in modo
ricorsivo e *greedy*, cioè senza mai tornare sulle scelte già fatte: [ogni
split è ottimo solo localmente]{.pt-matita}. Le soglie da provare, inoltre,
sono in numero finito. In un nodo con $m_t$ esempi, su una colonna numerica
basta considerare i punti medi fra valori consecutivi distinti, che sono al
più $m_t - 1$, poiché qualunque soglia compresa fra due valori vicini produce
la stessa partizione.

Perché non usare direttamente l'errore di classificazione $1 - \max_k p_k$?
Perché questa funzione non è strettamente concava, e quindi non distingue
split che Gini ed entropia distinguono. Consideriamo ad esempio un padre con
$(400, 400)$ esempi e i due split $(300,100) + (100,300)$ e
$(200,400) + (200,0)$. Entrambi hanno lo stesso errore, $0{,}25$, ma Gini
($0{,}375$ contro $0{,}333$) ed entropia ($0{,}811$ contro $0{,}689$ bit)
preferiscono il secondo, che ha un figlio puro e lascia più spazio agli split
successivi {cite}`hastie2009elements`. Quanto alla strategia greedy, è una
necessità: trovare l'albero binario ottimo è un problema NP-completo
{cite}`hyafil1976constructing`.

**Esempio con l’entropia.** Una domanda sì/no divide dieci esempi, cinque per
classe, in due figli: il figlio «sì» contiene quattro esempi, tutti della
stessa classe; il figlio «no» ne contiene sei, e in esso una delle due classi
compare una volta sola. Il nodo padre, bilanciato, ha $H_\text{padre} =
-\tfrac{1}{2}\log_2\tfrac{1}{2} - \tfrac{1}{2}\log_2\tfrac{1}{2} = 1$ bit. Il
figlio «sì» è puro ($H = 0$), mentre il figlio «no» ha

$$
H_\text{no} = -\tfrac{1}{6}\log_2\tfrac{1}{6} - \tfrac{5}{6}\log_2\tfrac{5}{6}
\approx 0{,}431 + 0{,}219 = 0{,}650 \text{ bit} .
$$

L'entropia media dei figli, pesata per la loro numerosità, è
$\tfrac{4}{10}\cdot 0 + \tfrac{6}{10}\cdot 0{,}650 = 0{,}390$ bit, e
l'information gain vale $1 - 0{,}390 = 0{,}610$ bit.

In generale la scelta fra Gini ed entropia cambia raramente l'accuratezza
finale, e si decide di solito per altre ragioni: Gini è un po’ più veloce da
calcolare, perché non richiede logaritmi, ed è il valore predefinito di
scikit-learn.

`````

Una volta costruito l'albero, per classificare un esempio nuovo lo si fa
scendere dalla radice rispondendo alle domande, finché arriva a una foglia; la
classe predetta è quella di maggioranza fra gli esempi di addestramento finiti
in quella foglia.

Quando la risposta da prevedere è un numero, come nei problemi di regressione,
la procedura è la stessa, con due differenze. La prima riguarda la foglia, che
non contiene più una classe ma la media dei valori degli esempi finiti in essa.
La seconda riguarda la scelta dello split: al posto dell'indice di Gini si
cerca il taglio che minimizza l’errore quadratico medio di ciascun gruppo
rispetto alla propria media, che è la stessa misura usata per la retta di
regressione. Il modello che si ottiene non è una retta ma una funzione «a
scalini», costante su ogni rettangolo.

## Il tallone d'Achille: un albero è instabile

Un albero a cui non si pone nessun limite continua a dividere i dati finché
ogni foglia è pura, con esempi di una sola classe al suo interno. A quel punto
classifica alla perfezione i dati di addestramento, ma l'errore sui dati di
test resta molto più alto dell'errore di addestramento. È l'overfitting della
{doc}`sezione su overfitting e validazione <overfitting-validazione>`, nella
sua forma più estrema.

`````{tab} Elementare

Un albero profondo si comporta come lo studente che impara a memoria: costruisce
domande su misura anche per i singoli esempi, compreso il rumore che
contengono. Inoltre è instabile: se togli appena dieci dati di addestramento e
ne aggiungi altri dieci, l'albero che ottieni può essere completamente diverso,
perché se cambia lo split scelto in cima cambia anche tutto ciò che gli sta
sotto.

Questa instabilità ha un nome che conosci già: la varianza. [Un singolo
albero profondo ha bias basso (sa adattarsi a qualsiasi forma) ma varianza
alta]{.pt-matita}, perché dipende troppo dal particolare campione di dati su
cui è stato costruito.

Il rimedio più ovvio è tenere l'albero basso: fermare la crescita a una certa
profondità, chiedere che ogni foglia contenga almeno una ventina di esempi,
oppure lasciarlo crescere e poi tagliare i rami più bassi.

Un albero basso è stabile, ma insieme all'instabilità perde anche la capacità
di cogliere i dettagli: non segue più le forme che nei dati ci sono davvero, e
comincia a sbagliare sempre allo stesso modo. La varianza scende, ma il bias
sale, e l'errore complessivo resta quasi uguale. Ridurre la varianza senza
perdere la flessibilità è il problema che risolvono gli *ensemble*, i gruppi di
modelli che lavorano insieme.

`````

`````{tab} Superiore

Nei termini del compromesso bias-varianza, [un albero cresciuto a fondo è un
modello a bias basso e varianza alta]{.pt-matita}. Il bias è basso perché
l'albero è abbastanza espressivo da approssimare frontiere di decisione
arbitrarie; la varianza è alta perché la scelta greedy degli split è
estremamente sensibile alle fluttuazioni del campione, e una piccola
perturbazione dei dati si propaga dalla radice alle foglie, cambiando l'intera
struttura.

La varianza si può contenere vincolando la crescita (con una profondità
massima o un numero minimo di esempi per foglia) oppure con la **potatura di
costo-complessità** (*cost-complexity pruning*) di CART
{cite}`breiman1984classification`. Si costruisce prima l'albero completo
$T_0$, e poi, fra i suoi sottoalberi $T$, si cerca quello che minimizza

$$
R_\alpha(T) = R(T) + \alpha\,|T| ,
$$

dove $R(T)$ è l'errore commesso sulle foglie e $|T|$ il loro numero. Per ogni
nodo interno $t$ indichiamo con $T_t$ il sottoalbero con radice in $t$ e con
$R(t)$ l'errore che si commetterebbe sostituendolo con una sola foglia. Al
crescere di $\alpha$ si elimina per primo il nodo interno con il più piccolo
$\alpha_t = (R(t) - R(T_t))/(|T_t| - 1)$, l'aumento di errore per ogni foglia
eliminata; il procedimento prende il nome di *weakest link pruning*. Si ottiene
in questo modo una successione annidata di sottoalberi, fra i quali si sceglie
per cross-validation. In scikit-learn $\alpha$ è il parametro `ccp_alpha`, e
`cost_complexity_pruning_path` ne restituisce i valori critici.

Quanto al costo computazionale, se le colonne sono ordinate in anticipo lo
split migliore di un nodo con $m_t$ esempi si trova in $O(d\,m_t)$; un albero
bilanciato richiede $O(d\,m\log m)$ operazioni in addestramento e $O(\log m)$
per ogni predizione.

Vincoli e potatura, però, riducono la varianza soltanto aumentando il bias, e
un albero solo raramente compete con i modelli migliori. Si ottiene di più
mantenendo alberi flessibili, a bias basso, e riducendo la varianza con la
combinazione di molti alberi: è il principio degli ensemble.

`````

## Ensemble: la saggezza della folla

Se chiedi a una sola persona quante caramelle ci sono in un barattolo,
sbaglierà di parecchio. Se lo chiedi a mille persone e fai la media delle loro
risposte, il numero che ottieni sarà sorprendentemente vicino a quello vero,
perché gli errori dei singoli, se sono indipendenti, tendono a compensarsi. Il
fenomeno si chiama **saggezza della folla**, e i metodi *ensemble* lo
sfruttano: invece di addestrare un modello solo, ne addestrano molti e ne
combinano le risposte.

```{figure} ../figures/ensemble-modelli-deboli.svg
:name: fig-voto-di-maggioranza
:alt: "Cinque riquadri affiancati, ciascuno etichettato «debole» con la propria accuratezza fra il 54 e il 57 per cento; da ognuno parte una linea verso un ovale «voto aggregato». Sotto, tre barre a confronto: un modello solo, circa 55 per cento; questi cinque messi a votare, circa 60; centosessanta modelli come loro, circa 90."
:width: 92%

Cinque modelli che, presi uno per uno, indovinano poco più di una volta su due
arrivano insieme, con il voto, al sessanta per cento: cinque punti in più. Per
arrivare intorno al novanta servono centosessanta votanti, e una condizione che
il disegno non può mostrare.
```

La condizione nascosta in {numref}`fig-voto-di-maggioranza` è l'indipendenza
degli errori. [Se i cinque modelli sbagliassero sugli stessi esempi e nello
stesso modo, la media non correggerebbe niente]{.pt-matita}, e si limiterebbe
a ripetere l'errore comune con più sicurezza di prima.

Un ensemble si può costruire con due strategie opposte
({numref}`fig-bagging-vs-boosting`): il **bagging** addestra i modelli *in
parallelo*, ciascuno indipendente dagli altri, e ne fa la media; il
**boosting** li addestra *in sequenza*, e ciascuno cerca di correggere gli
errori del precedente.

```{figure} ../figures/bagging-vs-boosting.svg
:name: fig-bagging-vs-boosting
:alt: "Due schemi affiancati. A sinistra il bagging: un dataset genera tre campioni bootstrap diversi, ciascuno addestra in parallelo un proprio albero; le tre risposte confluiscono in un blocco di voto o media che produce la predizione finale. A destra il boosting: tre alberi piccoli disposti in sequenza da sinistra a destra, ciascuno collegato al successivo da una freccia etichettata «residui», e tutti e tre confluiscono in una somma pesata che dà la predizione finale."
:width: 100%

Le due grandi famiglie di ensemble. Nel bagging (sinistra) gli alberi sono
addestrati in parallelo su campioni diversi e votano alla pari. Nel boosting
(destra) sono addestrati in sequenza, ognuno sugli errori del precedente, e
sommati con pesi.
```

### Bagging: mediare per ridurre la varianza

Il bagging (da *bootstrap aggregating*), proposto da Breiman nel 1996
{cite}`breiman1996bagging`, interviene direttamente sulla varianza degli
alberi. Da un training set di $m$ esempi estrae $B$ **campioni bootstrap**,
ciascuno formato da $m$ esempi presi a caso *con reimmissione*: lo stesso
esempio può essere estratto più volte, e altri possono non essere estratti
affatto. Su ciascun campione addestra poi un albero, e combina le predizioni
degli alberi con un voto in classificazione, o con una media in regressione.
Lo stesso ricampionamento serve anche a misurare quanto è incerta una stima,
ed è l'argomento della sezione sul {doc}`bootstrap <il-bootstrap>`.

`````{tab} Elementare

Come si ottengono tanti insiemi di dati diversi quando se ne ha uno solo? Con
il bootstrap: si pescano a caso gli esempi dal mucchio, *rimettendo* ogni volta
dentro quello appena pescato. Funziona come un mazzo di carte da cui peschi una
carta, la guardi e la rimetti nel mazzo prima di pescare di nuovo: nella mano
che ottieni qualche carta compare due o tre volte e qualche altra non esce
affatto. Ogni campione ottenuto così è una versione un po’ deformata
dell'originale, e ogni volta deformata in modo diverso.

Su ciascuno di questi campioni si addestra un albero, e si ottengono, poniamo,
100 alberi tutti diversi. Per classificare un esempio nuovo si interrogano
tutti gli alberi e si prende la risposta della maggioranza; in regressione si
calcola invece la media delle loro risposte.

Il singolo albero è instabile e sbaglia in modo imprevedibile; se però gli
errori dei 100 alberi non sono tutti uguali, nella media si compensano in
parte, e la risposta del gruppo è molto più stabile. Il bias resta quello di
un albero solo, che è basso, mentre la varianza scende molto.

Di quanto scenda la varianza dipende da che cosa gli alberi hanno in comune.
L'errore di un albero ha infatti due parti: una appartiene soltanto a lui,
perché dipende dagli esempi che gli sono capitati nel campione; l'altra è
comune a tutti gli alberi, perché viene dal mucchio di partenza, che è uno
solo.

La prima parte si riduce aumentando il numero di alberi: con la media di cento
alberi, la sua varianza si divide per cento. La seconda parte, invece, non si
riduce affatto, perché è presente allo stesso modo in tutte le risposte, e la
media la ritrova identica. Esiste quindi un livello minimo, sotto il quale
aggiungere alberi non fa più scendere la varianza, e [quel livello minimo è
tanto più alto quanto più gli alberi si somigliano fra loro]{.pt-matita}.

`````

`````{tab} Superiore

Che la media riduca la varianza si mostra con un calcolo. Siano
$\hat{f}_1, \dots, \hat{f}_B$ le predizioni di $B$ alberi, ciascuna con
varianza $\sigma^2$ e correlazione a due a due $\rho$. La varianza della loro
media è

$$
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B}\hat{f}_b\right)
= \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2 ,
$$

e, fissati $\sigma^2$ e $\rho$, il secondo termine tende a zero al crescere di
$B$: con molti alberi resta soltanto $\rho\,\sigma^2$. [La media riduce
dunque la varianza tanto più quanto più i modelli sono
decorrelati]{.pt-matita}, ossia quanto più $\rho$ è piccolo.

Qui sta il limite del bagging puro: alberi addestrati su campioni bootstrap
dello stesso insieme di dati restano piuttosto correlati. In particolare, se
una caratteristica è molto predittiva, quasi tutti gli alberi la scelgono per
lo split della radice e finiscono per somigliarsi. È questa correlazione che la
foresta casuale attenua.

La formula riguarda la varianza; che l'errore non peggiori è una questione
distinta. Per la perdita quadratica l'errore in effetti non peggiora: detto
$\varphi(\mathbf{x}) = \mathbb{E}_{\mathcal{D}}[\hat f(\mathbf{x})]$ il
predittore aggregato ideale, la disuguaglianza di Jensen dà
$\mathbb{E}_{\mathcal{D}}\bigl[(y - \hat f(\mathbf{x}))^2\bigr] \ge (y -
\varphi(\mathbf{x}))^2$, e la differenza fra i due membri è la varianza di
$\hat f(\mathbf{x})$.

Per la perdita 0-1, invece, questa garanzia non c'è. In ogni punto
$\mathbf{x}$ il voto di maggioranza amplifica l'esito più frequente: migliora
la predizione dove la classe giusta raccoglie più della metà dei voti, e la
peggiora dove non li raccoglie. Dove un classificatore sbaglia più spesso di
quanto indovini, quindi, il voto lo fa sbagliare sempre, e aggregare un
classificatore cattivo lo peggiora {cite}`hastie2009elements`.

`````

## Random Forest: decorrelare gli alberi

Il bagging ha un limite: la varianza che resta dopo la media dipende da quanto
gli alberi si somigliano, e gli alberi di un bagging tendono a somigliarsi,
perché sono cresciuti su campioni degli stessi dati. Se ad esempio una colonna
è nettamente la più informativa, ogni albero la sceglierà come prima domanda, e
i primi livelli di tutti gli alberi risulteranno simili.

La **foresta casuale** (*random forest*), proposta ancora da Breiman nel 2001
{cite}`breiman2001random`, aggiunge al bagging una seconda fonte di casualità,
pensata apposta per ridurre questa somiglianza.

```{figure} ../figures/random-forest.svg
:name: fig-foresta-voto
:alt: "Quattro alberi di decisione affiancati sotto l'intestazione «stesso input, alberi diversi»; sotto ciascuno il suo voto, tre volte A e una volta B, e le quattro linee confluiscono in «maggioranza: A, tre voti contro uno». In fondo la riga «ogni albero vede dati e feature diversi: gli errori individuali si compensano nel voto»."
:width: 96%

La foresta al lavoro. La diversità fra gli alberi è ottenuta di proposito, con
due estrazioni casuali: una sugli esempi dati a ciascun albero, l'altra sulle
colonne fra cui ogni nodo sceglie la sua domanda.
```

La prima delle due estrazioni è il bootstrap, già presente nel bagging. Nemmeno
la seconda, quella sulle colonne, era nuova. L'idea di estrarre le colonne a
caso una volta per ogni albero è di Tin Kam Ho, che la propone nel 1995 e la
sviluppa nel 1998 {cite}`ho1998random`. Ripetere l'estrazione a ogni nodo è
invece un'idea di Amit e Geman, del 1997 {cite}`amit1997shape`, e la foresta
casuale adotta quest'ultima forma. Con l'estrazione ripetuta a ogni nodo,
quando la colonna più informativa non è fra quelle estratte l'albero deve
scegliere un'altra domanda, e gli alberi prendono strade diverse. Il
contributo di Breiman sta nell'aver combinato bootstrap ed estrazione delle
colonne, e nella teoria che spiega perché la combinazione funziona.

`````{tab} Elementare

A ogni split l'albero non sceglie la domanda migliore fra *tutte* le
caratteristiche: ne vede soltanto un sottoinsieme estratto a caso, e
l'estrazione si ripete a ogni domanda. Nei problemi di classificazione il
numero di caratteristiche mostrate è di solito la radice quadrata del totale:
con cento colonne, ad esempio, dieci alla volta. È un valore di partenza, da
regolare caso per caso. Se la caratteristica più forte non è fra quelle
mostrate, l'albero è costretto a cercare la sua domanda altrove.

È come una giuria in cui, a ogni domanda, ciascun giurato porta una benda che
gli nasconde alcuni aspetti del caso, scelti a sorte e diversi da un giurato
all'altro: nessuno può basarsi sempre sull'indizio più ovvio, e i pareri si
somigliano molto meno. [Alberi più diversi fra loro rendono la media più
efficace, e quindi la varianza più bassa]{.pt-matita}. Il singolo albero
diventa un po’ meno bravo, perché gli è stata nascosta una parte degli indizi,
ma il gruppo di solito migliora.

Le bende, però, non sempre arrivano da sole: alcune librerie le mettono
automaticamente quando la risposta da prevedere è una categoria, ma non quando
è un numero, e in quel caso vanno chieste. Se i giurati vedono tutto, si
affidano tutti all'indizio più ovvio, e la giuria torna quella di prima: una
media di alberi che si somigliano.

`````

`````{tab} Superiore

A ogni nodo si estrae a caso un nuovo sottoinsieme di $q$ caratteristiche fra
le $d$ totali, dove $d$ è il numero di colonne della tabella, e la ricerca
dello split migliore si limita a queste. La convenzione più diffusa è
$q = \sqrt{d}$ per la classificazione e $q = d/3$ per la regressione. Sono
valori di partenza da regolare, più che una risposta definitiva, e lo stesso
Breiman osserva che il risultato è poco sensibile a quel numero.

In scikit-learn il valore predefinito segue la convenzione per la
classificazione (`RandomForestClassifier` estrae $\sqrt{d}$ colonne), ma non
quella per la regressione: `RandomForestRegressor` ha `max_features=1.0`, e
considera quindi tutte le colonne. Chi scrive `RandomForestRegressor()` senza
argomenti ottiene perciò un bagging di alberi, privo del campionamento delle
colonne che distingue la foresta dal bagging; per averlo deve chiederlo
esplicitamente (`max_features="sqrt"`, oppure `1/3`).

[Il vincolo sulle colonne abbassa la correlazione $\rho$ tra gli
alberi]{.pt-matita}, e nella formula della varianza della media agisce sul
termine dominante $\rho\,\sigma^2$. Si accetta un lieve aumento del bias e
della varianza del singolo albero per ottenere una riduzione netta della
varianza dell'ensemble. Per la classificazione Breiman formalizza questo
effetto con un teorema {cite}`breiman2001random`. Detta $s$ la *forza*
(*strength*) della foresta, definita come il margine atteso con cui il voto
sceglie la classe giusta, e detta $\bar{\rho}$ la correlazione media fra i
margini dei singoli alberi, l'errore di generalizzazione soddisfa $PE^\star \le
\bar{\rho}\,(1-s^2)/s^2$. Il limite è poco stringente, ma indica in quale verso
muovere il numero di colonne estratte: ridurlo fa calare $\bar{\rho}$ e, oltre
un certo punto, anche $s$.

Una variante che spinge ancora oltre la casualità, gli **Extra-Trees**
(*Extremely Randomized Trees*), estrae a caso anche le soglie degli split
invece di ottimizzarle, e ottiene così maggiore velocità e un'ulteriore
decorrelazione.

`````

La foresta casuale offre anche due strumenti pratici. Il primo è l’**errore
out-of-bag** (OOB), che nasce da una proprietà curiosa del bootstrap. Ogni
albero è addestrato su un campione estratto con reimmissione: da un insieme di
mille esempi se ne estraggono mille, rimettendo dentro ogni volta quello appena
uscito. Per puro caso, una parte degli esempi non viene estratta nemmeno una
volta. La quota di esempi che restano fuori è sempre più o meno la stessa, poco
più di un terzo, mentre *quali* esempi restano fuori cambia da un albero
all'altro, ed è da questa differenza che nasce la stima dell'errore.

A ogni estrazione un esempio preciso ha $999$ probabilità su $1000$ di non
uscire. Per restare fuori dal campione non deve uscire in nessuna delle mille
estrazioni, e poiché le estrazioni sono indipendenti le probabilità si
moltiplicano fra loro: $(999/1000)^{1000} \approx 0{,}37$. Si noti che il
valore dipende pochissimo dalla dimensione dell'insieme: con $m$ esempi la
probabilità vale $(1 - 1/m)^m$, che fa $0{,}35$ con dieci esempi e $0{,}366$
con cento, e per insiemi sempre più grandi tende a $1/e \approx 0{,}368$, dove
$e \approx 2{,}718$ è la costante di Nepero.

Gli esempi rimasti fuori dal campione di un albero, quel terzo, si chiamano
*out-of-bag*, «fuori dal sacchetto». Per ciascun esempio si può allora
raccogliere il voto dei soli alberi che *non* l'hanno visto in addestramento,
e confrontarlo con la risposta giusta. Si ottiene così una stima dell'errore di
generalizzazione che non richiede di mettere da parte un validation set
separato.

Il secondo strumento è la **feature importance**, l'importanza delle
caratteristiche. Si somma, su tutti gli alberi, la riduzione di impurità
ottenuta negli split che usano una certa caratteristica, e si ottiene una
classifica di quanto ciascuna caratteristica «conta» per il modello. È
un'informazione preziosa per capire i dati, ma va letta con prudenza, per due
ragioni che scikit-learn stessa segnala: questa misura tende a gonfiare
l'importanza delle caratteristiche con molti valori distinti e, poiché è
calcolata sui dati di addestramento, può attribuire importanza perfino a una
colonna di puro rumore.

Una misura più affidabile è la **permutation importance**: si prende una
colonna, se ne mescolano a caso i valori, rovinandola di proposito, e si
misura di quanto peggiora il modello su dati che non ha visto in
addestramento. Se il modello non peggiora, non usa quella colonna, o può farne
a meno. In particolare, una colonna quasi gemella di un'altra risulta poco
importante anche quando porta informazione vera, perché il modello può usare
la gemella al suo posto. I limiti di tutte e due le misure sono discussi nella
{doc}`sezione sui
modelli trasparenti </Interpretabilita/modelli-trasparenti-e-importanza>`.

## Boosting: correggere gli errori, uno alla volta

Il boosting rovescia la logica del bagging. Invece di addestrare in parallelo
tanti alberi forti e farne la media, addestra in sequenza molti alberi deboli,
cioè piccoli: nel boosting funzionano bene alberi da quattro a otto foglie
ciascuno {cite}`hastie2009elements`. Ogni albero si concentra sugli errori
commessi da quelli che lo precedono, e così la somma di tanti alberi mediocri,
ciascuno dei quali corregge una piccola parte dell'errore, diventa un modello
molto accurato.

`````{tab} Elementare

Uno studente si prepara a un esame. Al primo giro di esercizi sbaglia alcuni
tipi di problema, e al secondo giro si concentra su quelli; al terzo
lavora su ciò che ancora non gli riesce. Ogni ripasso non riparte da zero, ma
corregge la preparazione là dove serve, e alla fine lo studente padroneggia
tutto il programma, un errore corretto alla volta.

**AdaBoost** (Freund e Schapire, 1997 {cite}`freund1997decision`), dove «Ada»
sta per *adaptive*, adattivo, procede allo stesso modo usando dei pesi. Dopo
ogni albero gli esempi classificati male ricevono un peso maggiore, e l'albero
successivo è spinto a occuparsi soprattutto di loro. Inoltre, gli alberi che
nel complesso sbagliano meno contano di più nel voto finale. Il risultato è un
comitato in cui ciascun membro è specializzato sui casi difficili che i membri
precedenti non avevano risolto.

C'è un secondo modo, oggi il più usato, per indirizzare ogni nuovo modello
verso ciò che gli altri hanno lasciato in sospeso: invece di cambiare i pesi
degli esempi, gli si chiede di stimare quanto manca alla risposta giusta.

Una valigia pesa 23 chili. Il primo che la solleva stima 20, tre chili meno del
vero. Il secondo non prova a pesare la valigia: cerca di stimare di quanto ha
sbagliato il primo, e propone «più 2». La stima aggiornata diventa 22, e adesso
manca un chilo. Il terzo lavora su quel chilo, e così via. [Nessuno dei tre
saprebbe pesare una valigia; la somma delle loro correzioni sì]{.pt-matita}.

Questo secondo modo si chiama **gradient boosting**, e il nome viene da qui: lo
scarto che ogni modello cerca di stimare indica anche la direzione in cui
l'errore diminuisce più in fretta.

`````

`````{tab} Superiore

Consideriamo AdaBoost {cite}`freund1997decision` con etichette
$y_i \in \{-1, +1\}$. L'algoritmo parte da pesi uniformi sugli esempi,
$v_i^{(1)} = 1/m$. Al passo $t$ addestra un classificatore debole $h_t$ sui
dati pesati, ne misura l'errore pesato
$\varepsilon_t = \sum_i v_i^{(t)}\,\mathbb{1}[h_t(\mathbf{x}_i) \ne y_i]$ e gli
assegna il voto $\alpha_t = \tfrac12\ln\frac{1-\varepsilon_t}{\varepsilon_t}$.
Poi aggiorna i pesi secondo la regola
$v_i^{(t+1)} \propto v_i^{(t)}\,e^{-\alpha_t y_i h_t(\mathbf{x}_i)}$, che
moltiplica per $e^{\alpha_t}$ i pesi degli esempi classificati male e per
$e^{-\alpha_t}$ quelli degli esempi classificati bene. Il classificatore finale
è $\operatorname{sign}\sum_t \alpha_t h_t(\mathbf{x})$.

Freund e Schapire dimostrano che l'errore di addestramento è al più $\prod_t
2\sqrt{\varepsilon_t(1-\varepsilon_t)} \le \exp\bigl(-2\sum_t
\gamma_t^2\bigr)$, con $\gamma_t = \tfrac12 - \varepsilon_t$: se ogni $h_t$ fa
anche solo di poco meglio del caso, l'errore sui dati di addestramento scende
esponenzialmente. Alla domanda posta da Kearns e Valiant (un apprendista
*debole*, appena migliore del caso, si può sempre potenziare in uno *forte*?)
Schapire aveva già risposto di sì nel 1990, con una costruzione esplicita che
però presuppone un apprendista debole con un tasso d'errore fisso. AdaBoost
rimuove questa ipotesi: il limite ammette un vantaggio $\gamma_t$ diverso a
ogni passo, e l'algoritmo non ha bisogno di conoscerlo in anticipo.
Sull'errore di test, invece, il limite non dice niente. Si noti infine che in
scikit-learn l'attributo `estimator_weights_` vale $2\alpha_t$: tutti i voti
sono moltiplicati per lo stesso fattore, e il classificatore resta identico.

Il gradient boosting (Friedman, 2001 {cite}`friedman2001greedy`) generalizza
l'idea di AdaBoost e la interpreta come una discesa del gradiente nello spazio
delle funzioni. Il modello è additivo, e si costruisce un termine alla volta:

$$
F_B(\mathbf{x}) = F_0 + \sum_{t=1}^{B} \nu\, h_t(\mathbf{x}) ,
$$

dove $B$ è il numero di alberi (la stessa lettera usata per il bagging), $F_0$
è la costante che minimizza la loss sui dati (per la loss quadratica, la media
dei target), $h_t$ è l'albero aggiunto al passo $t$ e $\nu \in (0,1]$ è il
learning rate. A ogni passo vorremmo spostare la funzione corrente $F_{t-1}$
nella direzione in cui la loss $\mathcal{L}$ diminuisce di più; valutata su
ciascun esempio, questa direzione è l'opposto del gradiente

$$
r_i^{(t)} = -\left[\frac{\partial \ell(y_i, F(\mathbf{x}_i))}
{\partial F(\mathbf{x}_i)}\right]_{F = F_{t-1}} ,
$$

detto **pseudo-residuo** (*pseudo-residual*). Il nuovo albero $h_t$ viene
addestrato per approssimare questi pseudo-residui. In particolare, per la loss
quadratica $\ell = \tfrac{1}{2}(y - F)^2$ lo pseudo-residuo si riduce a
$r_i = y_i - F_{t-1}(\mathbf{x}_i)$, l’errore residuo ancora da spiegare (al
primo passo, lo scarto dalla media $F_0$), e quindi [ogni albero approssima ciò
che i precedenti hanno sbagliato]{.pt-matita}.

Il legame con AdaBoost è chiarito da un lavoro di poco precedente
{cite}`friedman2000additive`, che mostra come AdaBoost coincida con la
costruzione additiva un termine alla volta (*forward stagewise additive
modeling*) quando la loss è quella esponenziale (*exponential loss*), $\ell =
e^{-yF}$ con $y \in \{-1,+1\}$: in questa costruzione ogni nuovo termine
minimizza esattamente quella loss. Il gradient boosting sostituisce la
minimizzazione esatta con un passo di gradiente, e quindi, applicato alla loss
esponenziale, dà un'approssimazione di AdaBoost e non una sua copia.

Nell'algoritmo di Friedman, dell'albero appena addestrato si conserva la
partizione ma non i valori nelle foglie: questi vengono ottimizzati di nuovo,
regione per regione, cercando in ciascuna la costante che minimizza la loss
vera,

$$
\gamma_{jt} = \arg\min_{\gamma} \sum_{\mathbf{x}_i \in R_{jt}}
\ell\big(y_i,\ F_{t-1}(\mathbf{x}_i) + \gamma\big) ,
$$

dove $R_{jt}$ è la $j$-esima foglia dell'albero $t$ e $\gamma_{jt}$ il valore
che le viene assegnato. Con la loss quadratica questo passaggio non cambia
nulla, perché la costante ottima è la media dei residui, che l'albero aveva già
messo nella foglia. Con la log-loss, invece, i due valori sono diversi. La
log-loss è la loss predefinita di `GradientBoostingClassifier`, che, come
l'algoritmo di Friedman, non cerca quel minimo in forma chiusa ma lo approssima
con un solo passo di Newton, $\gamma_{jt} = \sum_{i \in R_{jt}} r_i \big/
\sum_{i \in R_{jt}} \hat{p}_i(1-\hat{p}_i)$, con $y_i \in \{0,1\}$ e $\hat{p}_i
= \sigma\big(F_{t-1}(\mathbf{x}_i)\big)$.

XGBoost {cite}`chen2016xgboost` usa la derivata seconda già durante la
costruzione dell'albero. Dette $g_i$ e $s_i$ la derivata prima e la derivata
seconda di $\ell(y_i, F)$ rispetto a $F$, calcolate in $F_{t-1}(\mathbf{x}_i)$,
il nuovo albero minimizza lo sviluppo di Taylor al secondo ordine della loss,
più una penalità sulla sua forma,

$$
\sum_{i=1}^{m}\Big[g_i\,h_t(\mathbf{x}_i) +
\tfrac{1}{2}\,s_i\,h_t(\mathbf{x}_i)^2\Big] + c\,J +
\tfrac{1}{2}\lambda\sum_{j=1}^{J} w_j^2 ,
$$

dove $J$ è il numero di foglie, $w_j$ il valore della foglia $j$, $c$ la
penalità per ogni foglia e $\lambda$ il coefficiente della regolarizzazione
$\ell_2$ sui valori (`reg_lambda`). Dette $G_j$ e $S_j$ le somme di $g_i$ e di
$s_i$ sulla foglia, il valore ottimo è $w_j^\star = -G_j/(S_j+\lambda)$: è il
passo di Newton di Friedman ristretto verso zero, e con la loss quadratica
($s_i = 1$) diventa la media dei residui ristretta verso zero. Uno split si
accetta solo se il guadagno

$$
\tfrac{1}{2}\left[\frac{G_L^2}{S_L+\lambda} + \frac{G_R^2}{S_R+\lambda}
- \frac{(G_L+G_R)^2}{S_L+S_R+\lambda}\right] - c
$$

è positivo, e in questo modo la potatura avviene già durante la crescita
dell'albero. In XGBoost la soglia, il parametro `gamma`, vale $2c$, perché
viene confrontata con la parentesi quadra privata del suo $\tfrac{1}{2}$.

`````

La {numref}`fig-boosting-si-somma` mostra come si accumula la somma. Il modello
di partenza è una costante, la media dei punti. Ogni albero aggiunto insegue la
distanza fra i punti e la linea, cioè il residuo che i precedenti hanno
lasciato: fa un solo taglio, e somma al modello una costante da un lato della
soglia e un'altra costante dall'altro lato.

```{figure} ../figures/boosting-si-somma.svg
:name: fig-boosting-si-somma
:alt: "Ventotto punti disposti lungo una curva che sale, scende e risale. Sopra di essi una linea a gradini, il modello. Al primo fotogramma la linea è piatta, all'altezza della media dei punti, e da ciascun punto scende o sale un trattino verticale che dice quanto il modello lo manca: l'errore tipico segnato in alto a destra vale 0,60. A ogni fotogramma si aggiunge un albero, la linea guadagna un gradino in un punto diverso e i trattini si accorciano. Dopo dieci alberi la linea a gradini segue la curva dei punti e l'errore tipico è sceso a 0,14."
:width: 96%

Dieci alberi da una domanda sola, sommati uno alla volta. Ciascuno aggiunge un
gradino, e nessuno guarda i punti: ciascuno guarda i trattini, quello che i
precedenti hanno sbagliato. L'errore tipico scende da $0{,}60$ a $0{,}14$.
```

Nella pratica due implementazioni del gradient boosting sono diventate lo
standard per i dati tabellari: **XGBoost** (Chen e Guestrin, 2016
{cite}`chen2016xgboost`) e **LightGBM** (Ke e colleghi, 2017
{cite}`ke2017lightgbm`). Entrambe estendono l'algoritmo di Friedman e lo
rendono più veloce e più regolarizzato, con questi accorgimenti:

- **Regolarizzazione esplicita.** XGBoost aggiunge alla loss una penalità sulla
  complessità di ogni albero (il numero di foglie e l'ampiezza dei valori nelle
  foglie), la stessa idea di Ridge e Lasso applicata agli alberi. La penalità
  limita l'overfitting, che è il rischio principale del boosting.
- **Il secondo ordine.** XGBoost approssima la loss con il suo sviluppo di
  Taylor al secondo ordine: per ogni esempio usa non soltanto la pendenza della
  loss ma anche la sua curvatura (quanto rapidamente cambia la pendenza), e
  ricava da entrambe il valore di ogni foglia. Con la loss quadratica, ad
  esempio, questo valore è la media dei residui, ristretta verso lo zero.
- **Istogrammi e velocità.** Entrambe le librerie raggruppano i valori continui
  delle caratteristiche in poche centinaia di intervalli (*bin*: per
  impostazione predefinita $256$ in XGBoost e $255$ in LightGBM), e così, per
  trovare lo split migliore, basta scorrere un istogramma invece di ordinare
  tutti i valori. Entrambe gestiscono inoltre i valori mancanti senza
  interventi dell'utente: per ogni split imparano da quale parte conviene
  mandare le righe con la casella vuota (in XGBoost è lo *sparsity-aware split
  finding* dell'articolo del 2016).
- **Due accorgimenti di LightGBM.** L'articolo di LightGBM aggiunge due modi di
  ridurre i dati da esaminare *prima* di costruire gli istogrammi. Il **GOSS**
  (*gradient-based one-side sampling*) conserva tutte le righe su cui il
  modello sbaglia ancora parecchio e, delle altre, estrae a caso soltanto una
  parte, di cui corregge il peso per non falsare il calcolo: così le righe che
  contano poco non vengono esaminate tutte, ma sono rappresentate da quel
  campione. L’**EFB** (*exclusive feature bundling*) riunisce in una
  sola colonna più colonne che non sono quasi mai diverse da zero nello stesso
  momento, e così riduce il numero di colonne da esaminare. La crescita
  *leaf-wise*, che espande sempre la foglia più promettente invece di
  completare un livello alla volta, è un'opzione in più e non la vera
  differenza fra le due librerie, perché la offre anche XGBoost
  (`grow_policy="lossguide"`). In entrambe va tenuta sotto controllo, perché un
  albero che cresce da un lato solo diventa profondo in fretta e va in
  overfitting più facilmente.

## Bagging o boosting? Varianza contro bias

[Le due strategie correggono difetti opposti, ed è il difetto da correggere a
decidere quale preferire]{.pt-matita}.

Il bagging, e la sua versione migliore, la random forest, parte da alberi a
varianza alta e riduce la varianza con la media. È robusto e poco sensibile
agli iperparametri; in particolare, aggiungere alberi non causa overfitting,
perché al crescere del numero $B$ di alberi l'errore converge a un limite
{cite}`breiman2001random`. Questo limite, però, è la media di alberi cresciuti
a fondo, e può essere un modello troppo complesso, anche se in pratica il danno
è piccolo {cite}`hastie2009elements`. Il bagging è quindi una buona scelta di
partenza quando si vuole un modello solido con poca messa a punto, e si presta
in modo naturale all'addestramento in parallelo, perché ogni albero dipende
soltanto dal proprio campione.

Il boosting, invece, parte da alberi deboli a bias alto e riduce il bias
correggendo gli errori uno dopo l'altro. Di solito raggiunge l'accuratezza più
alta sui dati tabellari, ma è più delicato: poiché ogni albero insegue gli
errori del precedente, il boosting può andare in overfitting se lo si lascia
proseguire troppo a lungo.

I freni principali sono due. Il primo è il learning rate $\nu$ (*shrinkage*):
ogni nuovo albero entra nella somma moltiplicato per $\nu$, e quindi il passo
della discesa del gradiente nello spazio delle funzioni si accorcia
{cite}`friedman2001greedy`. Con passi piccoli l'apprendimento è più lento ma più
stabile, e di solito un passo piccolo si accompagna a molti alberi. Il secondo
freno è l’**early stopping**, l'arresto anticipato, che interrompe
l'addestramento quando l'errore su un validation set smette di migliorare.

A differenza del bagging, infine, il boosting è sequenziale per costruzione:
ogni albero deve attendere il precedente, e il calcolo in parallelo resta
possibile solo all'interno di ciascun albero, nella ricerca degli split.

In sintesi, se cerchi un modello robusto con poco sforzo, parti dalla random
forest; se cerchi anche l'ultimo punto di accuratezza e sei disposto a regolare
learning rate ed early stopping, passa al gradient boosting.

## Combinare modelli diversi: voto e stacking

Bagging e boosting combinano molti modelli dello stesso tipo. Chi ha provato
tre algoritmi diversi e li ha visti arrivare a punteggi simili si pone però una
domanda naturale: si possono combinare anche *quelli*?

`````{tab} Elementare

Sì, e in due modi, che si distinguono per chi decide quanto pesa il parere di
ciascun modello.

Il primo è il **voto**: ogni modello dà la sua risposta, e vince la
maggioranza. Una sua variante funziona quasi sempre meglio: invece di contare
i voti secchi (il voto «duro») si fa la media delle probabilità che i modelli
assegnano alle risposte (il voto «morbido»), e così un modello molto sicuro
pesa più di uno che era incerto. Contando soltanto i voti, infatti, si
perde l'informazione più utile: quanto ciascun modello era convinto della
propria risposta.

Il voto morbido richiede però che le probabilità dei diversi modelli siano
confrontabili fra loro. Un modello che si dichiara certo al 99 per cento anche
quando tira a indovinare trascina la media dalla sua parte, e in quel caso fare
la media delle probabilità rende meno che contare i voti secchi.

Il secondo modo è lo **stacking**, e l'idea è più ambiziosa: invece di decidere
noi quanto pesa ciascun modello, si addestra un altro modello a deciderlo. Sopra
i modelli di base si mette un ultimo modello, il combinatore, di solito molto
semplice, che riceve in ingresso le loro predizioni e impara quanto fidarsi
di ciascuno. Può scoprire, ad esempio, che uno dei modelli sbaglia più spesso
degli altri e dargli meno peso, una scelta che una media con i pesi fissati in
anticipo non può fare.

Tutto dipende da una regola: il combinatore va addestrato su predizioni fatte
su esempi che i modelli di base non hanno mai visto in addestramento. Se riceve
le predizioni sui dati con cui quei modelli sono stati addestrati, li vedrà
tutti bravissimi, e finirà per fidarsi di chi ha imparato a memoria. È lo
stesso principio dei dati di test, che non si usano per addestrare, applicato
un livello più in alto.

Perché la combinazione serva a qualcosa, i modelli devono sbagliare in modi
diversi. [Tre modelli che sbagliano sugli stessi casi non si correggono a
vicenda]{.pt-matita}, e combinarli non porta alcun vantaggio. Per la stessa
ragione una random forest rende gli alberi diversi fra loro, invece di
limitarsi a farne la media.

Che cosa si può garantire, allora, quando si combinano dei pareri a pesi
fissi? Se i pareri sono numeri e se ne fa la media, una cosa sola: il
risultato non è peggiore del parere medio del gruppo, ed è tanto migliore
quanto più i pareri erano diversi fra loro.

Nessuno, invece, garantisce di battere il migliore dei membri. Un comitato che
fa peggio del suo membro più bravo non viola nessuna regola: succede quando gli
altri membri lo trascinano verso il basso. Con i voti contati a maggioranza,
poi, non esiste nemmeno una garanzia altrettanto netta.

`````

`````{tab} Superiore

Il **voting** aggrega $M$ modelli eterogenei $f_1,\dots,f_M$. Nella forma
*hard* si prende la moda delle etichette predette; nella forma *soft* si
calcola la media, eventualmente pesata, delle probabilità,
$\hat{p}(y\mid \mathbf{x}) = \frac{1}{M}\sum_m \hat{p}_m(y\mid \mathbf{x})$,
seguita da un $\arg\max$. Di norma il *soft voting* è superiore, perché
conserva la confidenza dei modelli, che il voto *hard* scarta; richiede però
probabilità comparabili fra i modelli, e modelli mal calibrati possono
peggiorarne il risultato.

Lo **stacking** {cite}`wolpert1992stacked` sostituisce la regola fissa con un
**meta-modello** $g$ addestrato su
$\hat{\mathbf{z}} = (f_1(\mathbf{x}), \dots, f_M(\mathbf{x}))$. La condizione
essenziale è che le $\hat{\mathbf{z}}$ di addestramento siano **fuori
campione**: la matrice delle predizioni si costruisce per *cross-validation*,
addestrando per ogni fold i modelli di base sugli altri fold e facendoli
predire su quello tenuto fuori, e su questa matrice si addestra $g$. Senza
questa precauzione il meta-modello osserverebbe le predizioni *in-sample* dei
modelli di base, che sono ottimistiche in misura proporzionale a quanto
ciascun modello sovradatta, e imparerebbe a dare peso alla memorizzazione.

Come meta-modello si sceglie di solito un modello semplice, ad esempio una
regressione logistica, spesso regolarizzata. La capacità serve nei modelli di
base e non nel meta-modello: un meta-modello flessibile sovradatterebbe la
matrice delle predizioni, che ha poche colonne e una forte collinearità.

La condizione perché la combinazione sia efficace si legge nella scomposizione
**ambiguità-errore** (*ambiguity decomposition*) di Krogh e Vedelsby
{cite}`krogh1995neural`, un'identità esatta per la loss quadratica della media
dell'ensemble: l'errore della media è uguale all'errore medio dei membri meno
la loro **diversità**, $E_{\text{ens}} = \bar{E} - \bar{A}$ con
$\bar{A} \ge 0$. In altri termini, [combinare aiuta nella misura in cui i
modelli sono decorrelati negli errori]{.pt-matita}, e non aiuta affatto se i
modelli sono d'accordo anche quando sbagliano.

Il risultato richiede due cautele. La prima riguarda il campo di validità:
l'identità non vale per tutti gli ensemble, perché per la loss 0-1 (il voto di
maggioranza) non esiste una scomposizione additiva analoga, e gli effetti della
diversità dipendono dalla distribuzione delle etichette
{cite}`wood2023unified`. La seconda è più insidiosa: da $\bar{A}\ge0$ segue che
l'ensemble non è mai peggiore del membro medio, ma questo non dice nulla sul
confronto con il membro migliore. Un ensemble peggiore del suo componente più
bravo non contraddice affatto Krogh e Vedelsby.

`````

Mettiamo alla prova voto e stacking con un esperimento. I modelli di base sono
una foresta casuale, un k-NN e un **Bayes ingenuo** (*naive Bayes*). Il Bayes
ingenuo è un classificatore che stima, per ogni classe, la distribuzione di
ciascuna colonna presa da sola: si chiede, ad esempio, quanto spesso un valore
come questo capita fra i malati e quanto spesso fra i sani. Poi moltiplica le
probabilità come se le colonne fossero indipendenti all'interno della classe,
$p(\mathbf{x}\mid y) = \prod_j p(x_j \mid y)$, e sceglie la classe con il
teorema di Bayes.

L'ipotesi di indipendenza è quasi sempre falsa (reddito e quartiere, ad
esempio, non sono indipendenti), ed è soprattutto per questo che nel nostro
esperimento il Bayes ingenuo sarà nettamente il più debole dei tre. La sezione
sui {doc}`modelli generativi <modelli-generativi>` riprende il Bayes ingenuo
per esteso, e
{doc}`Classificare il testo </NaturalLanguageProcessing/classificazione-testo>`
lo mostra al lavoro sulle parole di un'email, dove invece funziona benissimo.

```python
import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.datasets import make_classification
from sklearn.ensemble import (RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

X, y = make_classification(n_samples=3000, n_features=20, n_informative=8,
                           class_sep=0.7, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

# tre modelli che sbagliano in modi DIVERSI: è questa la condizione
base = [("foresta", RandomForestClassifier(n_estimators=200, random_state=0)),
        ("vicini",  KNeighborsClassifier(n_neighbors=15)),
        ("bayes",   GaussianNB())]

for nome, m in base:
    print(f"{nome:<12} {m.fit(X_tr, y_tr).score(X_te, y_te):.4f}")

duro = VotingClassifier(base, voting="hard").fit(X_tr, y_tr)
morbido = VotingClassifier(base, voting="soft").fit(X_tr, y_tr)
# il combinatore si addestra su predizioni FUORI CAMPIONE (cv=5): senza,
# imparerebbe a fidarsi di chi ha memorizzato il training set
pila = StackingClassifier(base, final_estimator=LogisticRegression(),
                          cv=5).fit(X_tr, y_tr)

print(f"{'voto duro':<12} {duro.score(X_te, y_te):.4f}")
print(f"{'voto morbido':<12} {morbido.score(X_te, y_te):.4f}")
print(f"{'stacking':<12} {pila.score(X_te, y_te):.4f}")

# la garanzia della media vale per una perdita convessa delle probabilità,
# come il punteggio di Brier (più basso è meglio), non per l'accuratezza
from sklearn.metrics import brier_score_loss
brier = [brier_score_loss(y_te, m.predict_proba(X_te)[:, 1]) for _, m in base]
print("Brier dei tre:", " ".join(f"{b:.4f}" for b in brier),
      f" media {sum(brier) / 3:.4f}")
print(f"Brier del voto morbido: "
      f"{brier_score_loss(y_te, morbido.predict_proba(X_te)[:, 1]):.4f}")
print("pesi del combinatore:", pila.final_estimator_.coef_.round(2))

def mcnemar(a, b):
    """I casi su cui uno azzecca e l'altro no: p esatto e p approssimato."""
    ok_a, ok_b = a.predict(X_te) == y_te, b.predict(X_te) == y_te
    solo_a, solo_b = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
    esatto = binomtest(solo_a, solo_a + solo_b, 0.5).pvalue
    stat = (abs(solo_a - solo_b) - 1) ** 2 / (solo_a + solo_b)
    return solo_a, solo_b, esatto, chi2.sf(stat, 1)

foresta = base[0][1]
print(f"\n{'confronto':<30}{'solo a':>7}{'solo b':>7}"
      f"{'p esatto':>10}{'p approx.':>10}")
for testo, a, b in [("foresta contro voto duro", foresta, duro),
                    ("foresta contro voto morbido", foresta, morbido),
                    ("voto duro contro voto morbido", duro, morbido),
                    ("stacking contro voto morbido", pila, morbido),
                    ("stacking contro voto duro", pila, duro),
                    ("stacking contro foresta", pila, foresta)]:
    sa, sb, pe, pa = mcnemar(a, b)
    print(f"{testo:<30}{sa:7d}{sb:7d}{pe:10.4f}{pa:10.4f}")
```

```text
foresta      0.8933
vicini       0.8889
bayes        0.8156
voto duro    0.8867
voto morbido 0.8822
stacking     0.9089
Brier dei tre: 0.0945 0.0889 0.1303  media 0.1046
Brier del voto morbido: 0.0961
pesi del combinatore: [[ 6.05  4.86 -1.14]]

confronto                      solo a solo b  p esatto p approx.
foresta contro voto duro           19     13    0.3771    0.3768
foresta contro voto morbido        30     20    0.2026    0.2031
voto duro contro voto morbido      14     10    0.5413    0.5403
stacking contro voto morbido       37     13    0.0009    0.0011
stacking contro voto duro          32     12    0.0037    0.0042
stacking contro foresta            29     15    0.0488    0.0500
```

Presi da soli, i modelli di base arrivano a $0{,}8933$ (foresta), $0{,}8889$
(vicini) e $0{,}8156$ (Bayes ingenuo); il voto duro dà $0{,}8867$, quello
morbido $0{,}8822$ e lo stacking $0{,}9089$.

Prima di ricavarne una classifica, ricordiamo un principio della sezione su
{doc}`overfitting e validazione <overfitting-validazione>`: se due punteggi
differiscono meno del rumore della misura, non si può dire quale dei due
modelli sia migliore.

Qui il test ha $900$ esempi, e con un'accuratezza intorno all’$89\%$ un
punteggio di questo tipo oscilla tipicamente di circa un punto percentuale. È
la deviazione standard di una proporzione,
$\sqrt{0{,}89 \cdot 0{,}11 / 900} = 0{,}010$, e un intervallo al $95\%$ si
estende per circa due deviazioni standard da ciascuna parte. Gli scarti fra la
foresta e i due voti sono $0{,}007$ e $0{,}011$: sono dello stesso ordine, e
quindi troppo piccoli per pronunciarsi con questo metro.

Il confronto va allora fatto in modo più fine, sulle **predizioni appaiate**:
invece di guardare due punteggi complessivi si esaminano gli esempi uno per
uno, e si contano soltanto i casi su cui i due modelli sono in disaccordo,
quelli che uno classifica bene e l'altro sbaglia. Se i due modelli si
equivalgono, questi casi dovrebbero dividersi più o meno a metà, come testa e
croce; se uno è migliore, la bilancia pende dalla sua parte.

Questo confronto è il **test di McNemar**, e il suo risultato è il $p$ della
sezione su [ipotesi nulla e p-value](../Matematica/probabilita-statistica.md):
la probabilità che il solo caso produca uno squilibrio almeno così marcato, se
i due modelli sono equivalenti. Per la convenzione abituale, sotto $0{,}05$ si
smette di credere che i due modelli siano equivalenti.

L'uscita riporta tutti i confronti. Fra foresta e voto duro si ottiene $p =
0{,}38$, fra foresta e voto morbido $p = 0{,}20$, fra voto duro e voto morbido
$p = 0{,}54$. Sono valori grandi, e nessuna di queste differenze si può
dimostrare: su questo test i tre modelli non si distinguono. Lo stacking,
invece, si distingue: batte il voto morbido con $p = 0{,}0009$, il voto duro
con $p = 0{,}0037$ e la foresta con $p = 0{,}049$, in modo netto i due voti e
per un soffio la foresta.

Sull'ultimo confronto, però, il verdetto dipende dalla terza cifra, e cambia
con la forma del test. Quei $p$, infatti, vengono dal calcolo binomiale
esatto, mentre la versione approssimata con la correzione di continuità,
quella che quasi tutti i manuali chiamano test di McNemar, dà $0{,}0500$:
esattamente la soglia, e alla quinta cifra appena sopra. Un confronto deciso
in questo modo non si può considerare vinto.

L'uscita permette di verificare anche un'altra affermazione: fare la media
delle probabilità a pesi fissi assicura di non fare peggio del membro medio,
ma non promette di superare il migliore. Questa garanzia vale per una
perdita convessa delle probabilità mediate, come la distanza al quadrato fra
probabilità ed esito (il punteggio di Brier, per cui più basso è meglio) o la
log-loss, ma non per l'accuratezza. Il voto morbido, infatti, fa la media delle
probabilità e poi sceglie la classe più probabile, e questa scelta riporta a
una perdita 0-1, per la quale un comitato può finire perfino sotto il membro
medio.

Sul punteggio di Brier il voto morbido ottiene $0{,}0961$, contro una media
dei tre modelli di $0{,}1046$, come la garanzia promette; perde invece contro
la foresta ($0{,}0945$) e contro il $k$-NN ($0{,}0889$), come la garanzia non
esclude. Che anche sull'accuratezza superi la media dei tre punteggi
($0{,}8822$ contro $0{,}8659$) dipende da questi dati, e nessuna garanzia lo
assicura.

Perché il voto non migliora di più? Una spiegazione plausibile chiama in causa
il terzo modello: il Bayes ingenuo è nettamente il più debole, eppure in una
media a pesi fissi conta quanto gli altri due.

Lo stacking, invece, impara che di quel modello ci si può fidare poco, come
mostrano i pesi del combinatore: $6{,}05$ alla foresta, $4{,}86$ al $k$-NN e
$-1{,}14$ al Bayes ingenuo. Il peso del Bayes ingenuo è piccolo e perfino di
segno opposto; con tre colonne di probabilità così correlate fra loro, però,
conta che il peso sia piccolo, mentre il suo segno non va letto come un
giudizio di fiducia. È il vantaggio di far decidere i pesi ai dati invece di
fissarli in anticipo: in un ensemble eterogeneo, la media semplice dà per
scontato che i membri abbiano tutti la stessa qualità.

Lo stacking, però, non conviene sempre. Il guadagno, qui, è di poco più di un
punto e mezzo, per giunta al limite della significatività, e richiede quattro
modelli da mantenere in produzione e diciannove addestramenti per costruirli: i
tre modelli di base vengono addestrati cinque volte ciascuno per la
cross-validation interna, poi una volta sull'insieme intero, e infine si
addestra il combinatore. Prima di portare uno stacking in produzione, bisogna
confrontare il guadagno con il costo.

## In pratica, con scikit-learn

L'interfaccia `fit`/`predict` è la stessa già vista per gli altri modelli
supervisionati; per una guida applicativa più estesa a questi metodi
rimandiamo al manuale di Géron {cite}`geron2022hands`. Per addestrare e
confrontare i quattro modelli principali bastano poche righe:

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# una tabella con venti colonne, di cui otto che contano davvero
X, y = make_classification(n_samples=3000, n_features=20, n_informative=8,
                           class_sep=0.7, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
                                                    random_state=0)

# Un solo albero: interpretabile, ma ad alta varianza.
# max_depth frena la crescita per non memorizzare i dati.
albero = DecisionTreeClassifier(max_depth=4, criterion="gini", random_state=0)
albero.fit(X_train, y_train)   # senza seme il numero balla: fra split di pari
                               # merito l'albero ne sceglie uno a caso

# Random forest: 300 alberi in parallelo, split su un sottoinsieme di feature.
# oob_score chiede la stima out-of-bag dell'errore, gratis.
foresta = RandomForestClassifier(
    n_estimators=300, max_features="sqrt", oob_score=True, n_jobs=-1,
    random_state=0)   # senza seme, OOB e importanze cambiano a ogni esecuzione
foresta.fit(X_train, y_train)

# Gradient boosting: alberi piccoli in sequenza.
# learning_rate basso + molti alberi = più stabile.
gb = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                max_depth=3, random_state=0)
gb.fit(X_train, y_train)

# la stessa foresta con il freno dell'albero solo: serve a separare il merito
# del votare da quello della profondita' in piu' che la foresta si prende
corta = RandomForestClassifier(n_estimators=300, max_features="sqrt",
                               max_depth=4, n_jobs=-1, random_state=0)
corta.fit(X_train, y_train)

for nome, m in (("albero", albero), ("foresta", foresta), ("boosting", gb),
                ("corta", corta)):
    print(f"{nome:9} accuratezza sul test: {m.score(X_test, y_test):.3f}")
print(f"foresta   accuratezza OOB      : {foresta.oob_score_:.3f}")

# l'importanza e' un vettore lungo quanto le colonne: si guardano le prime
ordine = foresta.feature_importances_.argsort()[::-1]
print("le cinque colonne che contano di piu':", ordine[:5])
```

```text
albero    accuratezza sul test: 0.796
foresta   accuratezza sul test: 0.891
boosting  accuratezza sul test: 0.884
corta     accuratezza sul test: 0.836
foresta   accuratezza OOB      : 0.898
le cinque colonne che contano di piu': [14  8 16 11  4]
```

Le prime tre righe dell'uscita mostrano che un albero solo si ferma a
$0{,}796$, mentre la foresta arriva a $0{,}891$ e il boosting di alberi piccoli
a $0{,}884$: una differenza di quasi dieci punti, senza cambiare famiglia di
modelli. Il merito di questo miglioramento, però, va attribuito con cura.
L'albero solo, infatti, ha un limite di profondità, `max_depth=4`, mentre gli
alberi della foresta non ce l'hanno, e quindi nei dieci punti di differenza c'è
anche l'effetto della profondità tolta all'albero. La quarta riga applica lo
stesso limite anche alla foresta, e misura quanto vale il solo voto: da
$0{,}796$ a $0{,}836$, quattro punti.

Fra la foresta e il boosting, invece, la differenza non dice nulla: sette
millesimi su un test di novecento esempi stanno sotto l'incertezza della
misura, che a quel livello di accuratezza vale un punto percentuale. Che sui
dati in tabella il boosting arrivi di solito più in alto resta vero come
tendenza, ma non si può vedere su un problema solo, per giunta costruito
artificialmente.

La quinta riga riporta la stima out-of-bag, ottenuta senza mettere da parte
nessun dato: qui vale $0{,}898$, contro lo $0{,}891$ misurato sul test vero.
Lo scarto è di nuovo di sette millesimi, come quello appena considerato rumore;
con questo metro le due misure si equivalgono, e il valore un po’ più alto
della stima out-of-bag non promette un'accuratezza maggiore.

Per un gradient boosting «da competizione» si usa di solito una libreria
dedicata, che ha la stessa interfaccia e l'early stopping già integrato:

```python
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# La validazione si stacca dal training, mai dal test: serve a decidere
# quando fermarsi, e un test usato per decidere non misura più niente.
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=0)

# eval_set + early_stopping_rounds: si ferma quando la validazione
# smette di migliorare, evitando l'overfitting del boosting.
xgb = XGBClassifier(
    n_estimators=1000, learning_rate=0.05, max_depth=4,
    subsample=0.8, early_stopping_rounds=30, random_state=0)
xgb.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
print("alberi usati:", xgb.best_iteration + 1, "su 1000")
```

```text
alberi usati: 253 su 1000
```

Il modello usa duecentocinquantatré alberi invece di mille: l'arresto
anticipato ha interrotto la sequenza dopo trenta alberi consecutivi senza
miglioramenti sulla validazione. Il numero preciso dipende dal seme, che
governa il campionamento dell’80% delle righe per ogni albero, e dalla
validazione; l'ordine di grandezza, invece, resta lo stesso: il modello smette
di migliorare molto prima dei mille alberi richiesti.

Su un problema tabellare nuovo [la prima cosa da provare è quasi sempre una
random forest con i parametri di default]{.pt-matita}; in regressione bisogna
però chiedere il campionamento delle colonne (`max_features="sqrt"` o `1/3`),
che scikit-learn per impostazione predefinita non fa. La foresta fa da **linea
di base** (*baseline*, la parola che si legge nel codice e nei manuali): il
termine di paragone volutamente semplice che un modello più elaborato deve
battere per giustificare il proprio costo. Se non lo batte, si tiene la
foresta.

Per ottenere qualcosa di più si passa a XGBoost o LightGBM, con learning rate
basso ed early stopping. Il *deep learning*, che affronteremo con
{doc}`PyTorch </PyTorch/overview>`, entra in gioco sui dati non tabellari
(immagini, testo, audio), dove queste stesse foreste e questi boosting cedono
il passo alle reti.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un albero decisionale funziona come *Indovina chi?*: pone una serie di
  domande sì/no, ciascuna scelta perché divide i casi nel modo più netto
  possibile, fino ad arrivare a una risposta. Sul foglio dei punti ogni domanda
  è un taglio dritto, e l'albero ritaglia il foglio in rettangoli.
- Un albero piccolo si legge e si spiega («perché mi hai negato il
  prestito?»), e questo è un pregio raro. Un albero lasciato crescere senza
  limiti, però, impara a memoria ed è instabile: cambi dieci dati e ottieni un
  albero diverso.
- Il rimedio è non affidarsi a un albero solo: se ne addestrano molti su
  versioni leggermente diverse degli stessi dati e li si fa votare, così gli
  errori, se sono diversi fra loro, si compensano in parte. La foresta casuale
  aggiunge una seconda estrazione a caso: a ogni domanda l'albero vede solo
  alcune colonne, scelte di nuovo ogni volta. È come una giuria in cui, a ogni
  domanda, ogni giurato ha una benda che gli nasconde aspetti diversi del caso,
  e per questo i pareri si somigliano molto meno.
- L'altra strada è addestrare i modelli in sequenza invece che in parallelo:
  ogni nuovo modello si occupa solo di ciò che i precedenti hanno sbagliato,
  come lo studente che al secondo giro ripassa gli esercizi andati male. È il
  boosting, di solito il metodo più accurato sui dati in tabella, che però va
  frenato: con passi corti, e fermandolo appena smette di migliorare.
- Per combinare modelli di tipo diverso si può votare, oppure far decidere a un
  ultimo modello quanto fidarsi di ciascuno (lo stacking). Nell'esperimento lo
  stacking batte il voto, forse perché impara a dare poco peso al modello più
  debole, che una media a pesi fissi tratta come gli altri; rispetto al migliore
  dei tre, invece, il guadagno è al limite di ciò che la misura può distinguere.
- In ogni caso, perché combinare serva, i modelli devono sbagliare in modi
  diversi: combinarne tre che sbagliano insieme non corregge niente, e ripete
  l'errore con più sicurezza.
- Su un problema nuovo con dati in tabella si prova per prima una foresta
  casuale, che è già una linea di base solida contro cui misurare tutto il
  resto.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un albero decisionale (CART) classifica con domande sì/no che partizionano lo
  spazio in rettangoli. A ogni nodo sceglie lo split che riduce di più
  l'impurità (Gini o entropia; con l'entropia la riduzione si chiama
  information gain), con una ricerca greedy, perché trovare l'albero ottimo è
  NP-completo. In regressione la foglia predice la media, e si minimizza
  l’MSE.
- Un albero poco profondo è interpretabile («scatola bianca»); un albero
  profondo memorizza i dati, ha alta varianza ed è instabile.
- Il bagging addestra molti alberi in parallelo su campioni bootstrap e li fa
  votare: la media di modelli decorrelati riduce la varianza.
- La random forest aggiunge il campionamento casuale delle feature a ogni split
  per decorrelare gli alberi; fornisce inoltre l'errore out-of-bag, che non
  richiede un validation set, e la feature importance.
- Il boosting addestra alberi deboli in sequenza, ognuno sui residui del
  precedente: AdaBoost aggiorna i pesi degli esempi, il gradient boosting
  esegue una discesa del gradiente nello spazio delle funzioni. XGBoost e
  LightGBM lo rendono veloce e regolarizzato, e sui dati tabellari di
  dimensione media sono fra i metodi da battere.
- Bagging contro boosting: il primo riduce la varianza (è robusto, e aggiungere
  alberi non causa overfitting; per la perdita 0-1, però, aggregare un
  classificatore cattivo lo peggiora); il secondo riduce il bias (di norma è più
  accurato, ma va frenato con learning rate basso ed early stopping).
- Per combinare modelli di tipo diverso ci sono il voto (meglio quello
  *morbido*, che media le probabilità invece di contare le etichette) e lo
  stacking, che addestra un meta-modello a pesare i predittori di base. Il
  meta-modello va addestrato su predizioni fuori campione, altrimenti impara a
  fidarsi di chi ha memorizzato.
- La condizione perché un ensemble serva è che i membri sbaglino in modo
  diverso: per la loss quadratica l'errore della media è l'errore medio dei
  membri meno la loro diversità (Krogh–Vedelsby), quindi la media non è mai
  peggiore del membro medio. Sul confronto con il membro migliore non c'è
  nessuna garanzia, e sull'accuratezza manca anche la prima, perfino con il
  voto morbido, che fa la media delle probabilità ma poi sceglie una classe. Il
  voto a pesi fissi tratta un componente debole come gli altri; lo stacking
  impara a dargli poco peso.
```

`````
