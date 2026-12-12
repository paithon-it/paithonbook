---
titolo_ricerca: "Matematica dei modelli linguistici: dai simboli ai vettori"
descrizione: "La matematica che sta dentro un modello linguistico: il compito
  come probabilità, i vettori che rappresentano le parole e l'attenzione come
  media pesata."
---
# La matematica di un modello linguistico

Joseph Breeden costruisce modelli statistici per il rischio di credito, e ha
alle spalle decenni di lavoro sui sistemi non lineari, sulla statistica e sulla
linguistica. Quando comincia a leggere la letteratura sui modelli linguistici è
ragionevolmente convinto che questa preparazione gli basterà. Si sbaglia, e la
difficoltà viene dai nomi più che dalla matematica: «Un token non è una
*query*. I linguisti non parlano di *chiavi*. Che cos'è una *testa*?».

Per venirne a capo scrive un documento che ricostruisce gli stessi modelli
usando soltanto il lessico della matematica e della statistica
{cite}`breeden2026simple`. Alla fine conclude che l'ostacolo era il
vocabolario, non il contenuto: i nomi correnti sono presi in prestito da
discipline diverse (le basi di dati, le scienze cognitive, l'elettrotecnica) e
applicati a operazioni che avevano già un nome.

Dei quattro nomi citati da Breeden uno serve subito. Un **token** è l'unità di
testo su cui lavora il modello: può essere una parola corta intera, la radice
di una parola lunga o un segno di punteggiatura. Per il modello, quindi, una
frase è la sequenza dei suoi token. Gli altri tre nomi (*query*, *chiave*,
*testa*) indicano tre oggetti che introdurremo con nomi italiani, affiancati
dove serve dal nome inglese.

Seguiremo lo stesso percorso di Breeden, lasciando fuori l'architettura
Transformer, che il {doc}`capitolo sui Transformer </Transformers/overview>`
descrive pezzo per pezzo con i suoi nomi standard. La domanda che ci poniamo è
più circoscritta: *di che cosa è fatto un modello linguistico, se lo si guarda
con gli strumenti visti fin qui?*

Per rispondere bastano i cinque strumenti del capitolo. Dall'algebra lineare
servono il prodotto scalare e il prodotto fra matrici; dall'analisi, la regola
della catena per derivare le funzioni composte e la discesa del gradiente;
dalla probabilità, la probabilità condizionata; dalla teoria
dell'informazione, la cross-entropia; dall'analisi numerica, il
*log-sum-exp*. La probabilità condizionata, applicata più volte, scompone la
probabilità di una frase nel prodotto delle probabilità di ciascuna parola,
data la parte di frase che la precede. Gli strumenti, quindi, sono quelli
noti: la complessità di un modello linguistico sta nel modo in cui i pezzi si
compongono e nel numero di volte in cui si ripetono.

Si noti che l'espressione «regola della catena» indica due cose diverse. In
analisi è la regola per derivare le funzioni composte, e serve ad addestrare il
modello; in probabilità è l'identità che scompone in un prodotto la
probabilità congiunta di una sequenza, e dice che cosa calcola il modello. Che
le due regole portino lo stesso nome è una coincidenza.

## Il compito, scritto in una riga di probabilità

Prima di qualunque architettura c'è un obiettivo statistico, sorprendentemente
modesto: assegnare una probabilità alla parola successiva.

`````{tab} Elementare

Un modello linguistico è una macchina che, letto un pezzo di testo, dice
quanto è probabile ciascuna delle possibili continuazioni. Dopo «Il gatto nero
salta sul», ad esempio, darà molta probabilità a «muro», «tetto» e «divano»,
pochissima a «pigiama» e praticamente zero a «democrazia». La somma di tutte
queste probabilità è uno: qualcosa come $0{,}30$ a «muro», $0{,}18$ a
«tetto», $0{,}12$ a «divano», poi una lunga coda di altre parole possibili che
si dividono il resto, e in fondo alla coda «democrazia», con un numero così
piccolo che tre cifre decimali non bastano a scriverlo.

Sembra un compito limitato, e invece contiene tutto il resto, perché [se so
scommettere bene sulla parola dopo, so anche scrivere]{.pt-matita}. Per
scrivere basta scegliere una parola fra quelle probabili, aggiungerla al testo
e ripetere la domanda. La frase si costruisce così una parola alla volta, come
una lunga catena di scommesse in cui ogni puntata tiene conto di tutte quelle
già fatte.

Se poi so scommettere bene sulla parola dopo *in ogni situazione*, ho imparato
qualcosa di più di un elenco di frasi fatte. Per indovinare la parola che
segue «Il paziente è stato dimesso con una diagnosi di», ad esempio, bisogna
sapere che in quel punto va il nome di una malattia.

`````

`````{tab} Superiore

Consideriamo il testo come una sequenza di simboli discreti $(w_1, w_2, \dots,
w_n)$, con ciascun $w_i$ preso da un vocabolario finito $\mathcal{V}$.
Modellare la probabilità dell'intera sequenza sembra un problema in molte
dimensioni, ma la **regola della catena** della probabilità lo scompone
esattamente in un prodotto di fattori:

$$
P(w_1, w_2, \dots, w_n) = P(w_1)\, P(w_2 \mid w_1)\, P(w_3 \mid w_1, w_2)
\cdots P(w_n \mid w_1, \dots, w_{n-1}) .
$$

La scomposizione non è un'approssimazione né un'ipotesi di indipendenza, ma
un'identità, vera per qualunque distribuzione congiunta. Si ottiene applicando
$n-1$ volte la definizione di probabilità condizionata,
$P(A\cap B)=P(A)\,P(B\mid A)$, la stessa da cui discende il teorema di Bayes.
Ciascun fattore è la distribuzione della parola successiva condizionata a
tutto ciò che la precede, e [un modello linguistico è un sistema che calcola
quei fattori]{.pt-matita}.

Da qui segue anche il modo di generare testo. Campionare $w_{n+1}$ da
$P(\cdot \mid w_1,\dots,w_n)$, aggiungerlo in coda alla sequenza e ripetere
equivale a campionare dalla distribuzione congiunta, un fattore alla volta.

`````

## Perché una tabella non basta

La fattorizzazione è esatta, ma i suoi fattori non si possono conservare in
una tabella, perché il numero dei contesti possibili cresce in modo
esponenziale con la loro lunghezza.

`````{tab} Elementare

L'idea più ovvia è un enorme quaderno di conteggi, che per ogni possibile
inizio di frase elenchi le parole che lo hanno seguito e quante volte. Per
contesti molto corti il quaderno funziona, e per decenni è stato il modo di
fare statistica sul linguaggio. In termini tecnici è una {doc}`catena di Markov
<catene-di-markov>` sulle parole, in cui lo stato è formato dalle ultime parole
lette.

Per contesti più lunghi, però, il quaderno non si può nemmeno scrivere. Con
un vocabolario da 50 000 voci, i contesti lunghi appena dieci parole sono
$50\,000^{10}$, un numero di 47 cifre, circa il doppio delle molecole d'acqua
contenute in tutti gli oceani della Terra. Nessun quaderno, disco o
datacenter potrebbe contenerli tutti.

Anche se lo si potesse scrivere, quel quaderno resterebbe quasi tutto vuoto.
La stragrande maggioranza delle frasi sensate non è mai stata scritta da
nessuno, e avrebbe quindi conteggio zero; da un conteggio zero, però, non si
ricava nessuna previsione.

[Serve un oggetto diverso, non una tabella da consultare ma una funzione da
calcolare]{.pt-matita}, che per qualunque contesto, anche mai visto, produca
una distribuzione sensata. Da «Il gatto nero salta sul muro», ad esempio, una
funzione così deve aver imparato qualcosa di utile anche per «Il cane bianco
corre sul prato».

`````

`````{tab} Superiore

Il numero dei contesti di lunghezza $m$ su un vocabolario di cardinalità
$|\mathcal{V}|$ è $|\mathcal{V}|^m$: con $|\mathcal{V}| = 5 \cdot 10^4$ e
$m = 10$, ad esempio, si ottiene $9{,}8 \cdot 10^{46}$. Una stima tabellare,
cioè la stima di massima verosimiglianza per conteggi dei {doc}`modelli n-gram
</NaturalLanguageProcessing/modelli-ngram>`, diventa impraticabile molto prima
di questa lunghezza, poiché il numero dei parametri cresce esponenzialmente con
$m$ e la matrice dei conteggi è quasi ovunque nulla.

[La via d'uscita è sostituire la tabella con una funzione parametrica
$f_\theta$ che associa a ogni contesto una distribuzione]{.pt-matita}, con un
numero di parametri $|\theta|$ fissato e indipendente dal numero dei contesti.
L'approssimazione introduce una distorsione (*bias*), ma in cambio rende
possibile la generalizzazione: contesti diversi, ma vicini nello spazio delle
rappresentazioni, ricevono distribuzioni vicine. In sostanza si tratta di uno
*smoothing* implicito e appreso, che prende il posto di quelli progettati a
mano (Laplace, Good–Turing, Kneser–Ney).

Una cosa, però, *non* cambia: un modello linguistico ha una lunghezza massima
del contesto, fissata in fase di progetto, e il testo che precede quella
finestra gli è invisibile. Dal punto di vista formale resta quindi una catena
di Markov di ordine finito, per quanto altissimo
{cite}`shalizi2023attention`: cambia il modo di stimare le probabilità di
transizione, non la classe del modello.

`````

## Da simboli a punti in uno spazio

Una funzione riceve in ingresso dei numeri, mentre i token sono simboli. Per
questo ogni token si rappresenta con un vettore di $\mathbb{R}^d$, cioè con una
lista di $d$ numeri, come le righe della matrice dei dati $\mathbf{X}$ nella
{doc}`sezione di algebra lineare <algebra-lineare>`.

`````{tab} Elementare

Il modo più semplice è numerare le voci del vocabolario da $1$ a cinquantamila
e dare a ciascuna una lista lunga cinquantamila, fatta tutta di zeri tranne un
$1$ nella casella che porta il suo numero. Questa codifica si chiama
**one-hot**, cioè «uno acceso». In parte funziona, perché ogni parola ha la
sua lista e nessuna si confonde con un'altra; però perde l'unica informazione
che ci interessava, cioè quanto due parole si somigliano.

Due liste qualsiasi, infatti, differiscono sempre nello stesso modo, in due
caselle e in nessun'altra. La codifica afferma così che «gatto» e «cane» sono
lontani fra loro quanto «gatto» e «sebbene», e ciò che il modello impara su
«gatto» deve reimpararlo da capo su «cane».

L'alternativa è dare a ogni token una lista molto più corta, da qualche
centinaio a qualche migliaio di numeri, e soprattutto non sceglierne noi i
valori: quei numeri sono manopole come tutte le altre, e l'addestramento li
regola insieme al resto. Una lista di questo tipo si chiama **embedding**.

La {doc}`sezione sulla rappresentazione del testo
</NaturalLanguageProcessing/rappresentare-testo>` tratta l'embedding per
esteso, insieme alla ragione per cui funziona: una parola si conosce dalla
compagnia che frequenta, e quindi parole che compaiono negli stessi contesti
finiscono per avere liste simili.

[Il vantaggio è che le parole diventano punti, e sui punti si possono porre le
domande dell'algebra lineare]{.pt-matita}: quanto distano due punti, se
puntano dalla stessa parte, quale punto sta in mezzo. Con una fila di caselle
spente e una sola accesa nessuna di queste domande aveva una risposta
interessante.

`````

`````{tab} Superiore

La rappresentazione più semplice assegna a ogni voce del vocabolario un indice
e lo trasforma in un vettore di lunghezza $|\mathcal{V}|$ con un solo 1 (la
codifica **one-hot**). Questa codifica, però, rende equidistanti tutte le
coppie di token ($\lVert \mathbf{x}-\mathbf{y}\rVert_2 = \sqrt{2}$ per ogni
coppia distinta), e afferma quindi che «gatto» e «cane» sono diversi fra loro
quanto «gatto» e «sebbene». Di conseguenza, ciò che si apprende su «gatto» va
appreso da capo su «cane».

L'alternativa è una **matrice di embedding**
$\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$, in cui ogni riga
$\mathbf{e}_w \in \mathbb{R}^d$ è la rappresentazione del token $w$. La
dimensione $d$ è moderata (nei modelli attuali va da qualche centinaio a
qualche migliaio), e tutte le coordinate sono parametri appresi. Dal punto di
vista formale l'embedding è il prodotto $\mathbf{E}^\top \mathbf{x}_w$, dove
$\mathbf{x}_w$ è il vettore one-hot, e il prodotto seleziona una riga della
matrice. In altri termini, la codifica one-hot non viene sostituita, ma
composta con una mappa lineare appresa.

La {doc}`sezione sulla rappresentazione del testo
</NaturalLanguageProcessing/rappresentare-testo>` tratta l'embedding per
esteso, compresa la ragione linguistica che lo giustifica: il principio di
Firth, «una parola la conosci dalla compagnia che frequenta»
{cite}`firth1957synopsis`, e le regolarità aritmetiche che ne emergono
{cite}`mikolov2013distributed`.

Per il seguito basta la conseguenza matematica, che si esprime tutta con il
prodotto scalare. [Una volta che i token sono punti, si possono sommare,
mediare, confrontare per angolo e per distanza]{.pt-matita}, e diventano così
oggetti a cui si applicano gli strumenti dell'algebra lineare.

`````

## Il significato dipende dal contesto

Assegnare un solo vettore a ogni token ha però un limite strutturale, che in
italiano si vede subito con la parola «piano»:

- «Suonava il piano a orecchio» (lo strumento);
- «Abita al terzo piano» (il livello di un edificio);
- «Cammina piano, che dorme» (l'avverbio);
- «Non avevano un piano» (il progetto).

Un solo punto dello spazio non può stare vicino, contemporaneamente, a
«pianoforte», a «scala», a «lentamente» e a «strategia». La **polisemia**,
cioè il fatto che una parola abbia più significati, è la norma più che
un'eccezione da manuale: pochi vocaboli frequenti hanno un solo significato.

Serve quindi una funzione che riceva i vettori dei token
$(\mathbf{e}_1,\dots,\mathbf{e}_n)$, ciascuno uguale in ogni contesto, e
restituisca altrettanti vettori $(\mathbf{h}_1,\dots,\mathbf{h}_n)$ della
stessa dimensione, in cui $\mathbf{h}_i$ dipende dal contesto del token $i$.
In altri termini, [la stessa parola, in due frasi diverse, deve dare due
vettori diversi]{.pt-matita}. Si noti che in un modello che prevede la parola
successiva il contesto è formato dal token stesso e da quelli che lo
precedono, $\mathbf{e}_1,\dots,\mathbf{e}_i$, e non da quelli che lo seguono.

## Il motore: una media pesata con pesi appresi

Il meccanismo che risolve il problema è, come operazione, fra i più semplici
visti finora: una media pesata. Tutto il resto riguarda il modo in cui si
decidono i pesi.

`````{tab} Elementare

Nella frase «Il gatto nero salta sul muro», la parola «salta» ha un minuto di
tempo per capire di quale salto si tratta, e lo divide fra le altre parole:
mezzo minuto a «gatto», che indica chi salta, un quarto a «muro», che indica
dove, e pochi istanti a «il» e a «sul». Nessuna porzione è negativa, e tutte
insieme fanno esattamente un minuto. (Qui si lascia che ogni parola guardi
anche quelle che la seguono; un modello che prevede la parola dopo non può
farlo, e una *maschera* glielo impedisce, come si vedrà parlando dell'ordine
delle parole.)

Mescolare le liste di numeri delle parole in quelle proporzioni significa
farne una **media pesata**: si moltiplica ogni lista per un numero e si sommano
le liste voce per voce, cioè si usano le due operazioni della sezione di
algebra lineare. La porzione che la parola numero $i$ dedica alla parola numero
$j$ è il **peso di influenza** $\alpha_{ij}$; la lettera greca si legge
«alfa», e i due numeri piccoli in basso indicano le due parole in gioco. Anche
«gatto» ha il suo minuto, e lo divide in un altro modo, perché quanto «gatto»
serve a «salta» non è quanto «salta» serve a «gatto».

Per decidere le porzioni, ogni parola si presenta con tre biglietti: sul primo
scrive che cosa cerca, sul secondo che cosa offre a chi la cerca, sul terzo
che cosa ha da dire una volta scelta. «Gatto», ad esempio, sul secondo
biglietto scrive che è un nome con funzione di soggetto, e per questo
interessa a un verbo; sul terzo, che è un animale piccolo, domestico e nero.
Con un biglietto solo queste
informazioni si confonderebbero, e il confronto fra due parole darebbe lo
stesso numero in tutti e due i versi.

I tre biglietti si ricavano tutti dalla stessa lista di numeri, quella della
parola, facendola passare per tre moduli, ciascuno con le sue domande fisse.
Nel modulo entra una lista lunga ed esce un biglietto corto: il modulo è una
tabella di pesi come quella dell'appartamento, che partendo da metri quadri,
stanze e piano calcolava «ampiezza» e «comodità».

Nessun grammatico ha scritto le domande dei moduli. All'inizio i moduli
contengono numeri casuali e non hanno un ruolo assegnato: a distinguerli è
soltanto il posto che occupano. I biglietti dei primi due vengono confrontati
fra loro, quello del terzo consegna il suo contenuto a chi lo ha interpellato,
e compiti diversi spingono i moduli in direzioni diverse. Il posto è deciso da
chi progetta il modello, mentre le domande che ci finiscono vengono dalle
prove dell'addestramento. Se ne emerge qualcosa che somiglia alla grammatica,
è perché la grammatica aiuta a indovinare la parola dopo.

Il punteggio fra due parole si calcola accostando il primo biglietto dell'una
al secondo biglietto dell'altra e misurando riga per riga quanto vanno
d'accordo: è il prodotto scalare della sezione di algebra lineare. Un
biglietto da cento righe dà somme più grandi di uno da dieci soltanto perché le
righe sono di più; per questo il punteggio si divide per un numero legato alla
lunghezza del biglietto, e biglietti corti e lunghi tornano confrontabili.

I punteggi così ottenuti sono numeri qualsiasi, anche negativi. Per
trasformarli in porzioni di minuto serve la softmax della sezione di analisi
numerica, che li rende positivi e con somma uno; la si calcola sottraendo prima
il punteggio più alto, cioè con il *log-sum-exp*. I numeri che ne escono sono i
pesi $\alpha_{ij}$.

Senza la divisione per la lunghezza del biglietto i punteggi diventano enormi:
il primo classificato si prende tutto il minuto, e «salta» ascolta una voce
sola. A quel punto un piccolo ritocco ai moduli lascia le porzioni come sono
(il primo resta primo, e agli altri resta zero), e se nessun ritocco cambia
qualcosa, l'addestramento non sa più in quale direzione correggere i moduli.

Decise le porzioni, ogni parola legge a «salta» il suo terzo biglietto per
il tempo che le spetta, e la nuova versione di «salta» è la media di quanto ha
ascoltato. In definitiva, [l'intero meccanismo si riduce a tre moduli, un
prodotto scalare, una softmax e una media]{.pt-matita}.

`````

`````{tab} Superiore

Siano $\mathbf{e}_1,\dots,\mathbf{e}_n \in \mathbb{R}^d$ i vettori in
ingresso. Per la posizione $i$, l'uscita dell’**aggregazione** è

$$
\mathbf{o}_i = \sum_{j=1}^{n} \alpha_{ij}\,\mathbf{c}_j ,
\qquad \alpha_{ij} \ge 0, \qquad \sum_j \alpha_{ij} = 1,
$$

dove $\alpha_{ij}$ è il **peso di influenza** della posizione $j$ su $i$ e
$\mathbf{c}_j$ è il contenuto che $j$ mette a disposizione.

Si noti che il simbolo è $\mathbf{o}_i$ e non $\mathbf{h}_i$: questa è
l'uscita di una sola aggregazione, e appartiene a $\mathbb{R}^k$ con $k < d$.
Ricomponendo le $H$ aggregazioni parallele, come mostra il paragrafo «Molte
relazioni, non molte teste», si ottiene $\tilde{\mathbf{h}}_i \in
\mathbb{R}^d$, mentre la rappresentazione contestuale $\mathbf{h}_i$ che il
modello deve produrre è l'uscita di uno strato intero.

I pesi e il contenuto derivano da tre trasformazioni lineari apprese, applicate
ai vettori stessi. Con $\mathbf{W}^A, \mathbf{W}^B, \mathbf{W}^C \in
\mathbb{R}^{k \times d}$ si pone:

$$
\mathbf{a}_i = \mathbf{W}^A \mathbf{e}_i, \qquad
\mathbf{b}_j = \mathbf{W}^B \mathbf{e}_j, \qquad
\mathbf{c}_j = \mathbf{W}^C \mathbf{e}_j .
$$

Osserviamo che ogni riga di queste matrici è un rivelatore di caratteristiche:
il suo prodotto scalare con $\mathbf{e}$ misura quanto quel vettore possiede la
caratteristica che la riga rappresenta, e l'uscita in $\mathbb{R}^k$ è la lista
di $k$ misure così ottenute.

Le tre matrici hanno ruoli distinti. La matrice $\mathbf{W}^A$ estrae dalla
posizione che si sta aggiornando ciò a cui essa è ricettiva; $\mathbf{W}^B$
estrae da ogni posizione del contesto ciò che la rende rilevante;
$\mathbf{W}^C$ estrae ciò che quella posizione trasmette, una volta deciso il
peso.

Il **punteggio di influenza** è il prodotto scalare fra i primi due vettori,
riscalato:

$$
r_{ij} = \frac{\mathbf{a}_i^\top \mathbf{b}_j}{\sqrt{k}} .
$$

La divisione per $\sqrt{k}$ controlla la scala dei punteggi. Se le componenti
dei due vettori sono all'incirca indipendenti, con media nulla e varianza
unitaria, il loro prodotto scalare ha varianza $k$; senza la divisione,
quindi, i punteggi crescerebbero con la dimensione e saturerebbero la softmax.
Saturare la softmax significa bloccare il gradiente: quando una componente
$\alpha_{ij}$ si avvicina a $1$, la jacobiana
$\partial\alpha_{ij}/\partial r_{im}=\alpha_{ij} (\delta_{jm}-\alpha_{im})$ si
avvicina a zero.

Poiché $\mathbf{W}^A \neq \mathbf{W}^B$, il punteggio è inoltre asimmetrico:
$r_{ij} \neq r_{ji}$ in generale, come richiedono i ruoli distinti di
$\mathbf{W}^A$ e $\mathbf{W}^B$.

I punteggi sono numeri reali di segno qualunque, e vanno trasformati in pesi.
La trasformazione è quella che i manuali di reti neurali chiamano *softmax* e
che in statistica ha un nome più informativo, **logit multinomiale inverso**:

$$
\alpha_{ij} = \frac{e^{r_{ij}}}{\sum_{m} e^{r_{im}}} .
$$

Si tratta dell'inversa della trasformazione log-odds, estesa a più di due
categorie. Nella regressione logistica multinomiale, se il log-odds della
categoria $m$ rispetto a una categoria di riferimento è $z_m$, la probabilità
di quella categoria è $e^{z_m}/\sum_{m'} e^{z_{m'}}$, dove la somma comprende
anche la categoria di riferimento, che entra con $z = 0$.

Qui il punteggio $r_{ij}$ ha il ruolo del log-odds «di essere influenzati
dalla posizione $j$», ma manca una categoria di riferimento: per questo i
punteggi sono definiti solo a meno di una costante additiva comune. Il
*log-sum-exp* della sezione di analisi numerica sfrutta questa
invarianza quando sottrae il massimo prima di calcolare gli esponenziali, e
nella pratica lo si usa sempre, perché altrimenti l'esponenziale trabocca. La
softmax è poi differenziabile ovunque, monotona nei punteggi, e assegna a
tutte le posizioni un peso positivo, per quanto trascurabile.

In sintesi, [l'operazione completa per la posizione $i$ consiste nel proiettare
con le tre matrici, calcolare i punteggi, normalizzarli in pesi e restituire la
media pesata dei contenuti]{.pt-matita}.

`````

Le tre matrici $\mathbf{W}^A$, $\mathbf{W}^B$, $\mathbf{W}^C$ sono mappe
lineari da $\mathbb{R}^d$ a $\mathbb{R}^k$ con $k<d$. La letteratura le chiama
*proiezioni*: sono lineari, ma non sono proiezioni ortogonali nel senso della
sezione su {doc}`ortogonalità e proiezioni <ortogonalita-proiezioni>`, perché
cambiano la dimensione. I tre vettori che producono si chiamano
*query*, *key* e *value*, con un'immagine presa dalle basi di dati, in cui si
interroga una base con una chiave per ottenere un valore.

L'immagine, però, non corrisponde al meccanismo: non c'è nessuna base di dati
e nessuna interrogazione, ma soltanto un vettore confrontato con altri
vettori. Quei nomi restano comunque lo standard degli articoli e del codice. Il
capitolo sui Transformer li usa e, come fanno le librerie, scrive le posizioni
nelle righe di una matrice, per cui ogni matrice vi compare trasposta.

| nella {doc}`sezione sul meccanismo di attenzione </Transformers/attenzione>` | qui | che cosa fa |
|---|---|---|
| posizioni nelle righe di $\mathbf{X}\in\mathbb{R}^{n\times d_{\text{model}}}$ | vettori colonna $\mathbf{e}_i\in\mathbb{R}^{d}$, $d=d_{\text{model}}$ | le rappresentazioni in ingresso |
| *query*: $\mathbf{Q}=\mathbf{X}\mathbf{W}^Q$, $\mathbf{W}^Q\in\mathbb{R}^{d_{\text{model}}\times d_k}$ | $\mathbf{a}_i=\mathbf{W}^A\mathbf{e}_i$, $\mathbf{W}^A\in\mathbb{R}^{k\times d}$, $\mathbf{W}^Q=(\mathbf{W}^A)^\top$, $d_k=k$ | la versione della posizione $i$ con cui si misura l'accordo con le altre |
| *key*: $\mathbf{K}=\mathbf{X}\mathbf{W}^K$ | $\mathbf{b}_j=\mathbf{W}^B\mathbf{e}_j$, $\mathbf{W}^K=(\mathbf{W}^B)^\top$ | la versione della posizione $j$ con cui $i$ misura l'accordo |
| *value*: $\mathbf{V}=\mathbf{X}\mathbf{W}^V$ | $\mathbf{c}_j=\mathbf{W}^C\mathbf{e}_j$, $\mathbf{W}^V=(\mathbf{W}^C)^\top$, $d_v=k$ | la versione della posizione $j$ che entra nella media pesata |
| *attention score* $z_{ij}=\mathbf{q}_i^\top\mathbf{k}_j/\sqrt{d_k}$ | punteggio di influenza $r_{ij}=\mathbf{a}_i^\top\mathbf{b}_j/\sqrt{k}$ | il prodotto scalare delle prime due versioni ridotte, riscalato |
| *attention weight*, matrice $\mathbf{A}$ (softmax per riga) | peso di influenza $\alpha_{ij}$ | il punteggio normalizzato: non negativo, a somma 1 |
| *head*: $h$ teste | relazione: $H$ relazioni, introdotte nel paragrafo «Molte relazioni, non molte teste» | una delle copie parallele dello stesso meccanismo |
| $\mathbf{W}^O\in\mathbb{R}^{hd_v\times d_{\text{model}}}$ | $\mathbf{W}^O\in\mathbb{R}^{d\times Hk}$ | riporta la concatenazione alla dimensione $d$ |
| $L$: posizioni di query | $L$: strati; le posizioni sono $n$ | la stessa lettera conta cose diverse |
| $\mathbf{M}$: maschera additiva | $\mathbf{M}=(\mathbf{W}^A)^\top\mathbf{W}^B$: matrice bilineare | la stessa lettera ha due significati nei due capitoli |

## Una forma bilineare di rango basso

Sostituendo le definizioni di $\mathbf{a}$ e $\mathbf{b}$, il punteggio si
riscrive come una **forma bilineare**, cioè un'espressione lineare in ciascuno
dei due argomenti quando l'altro è fissato:
$r_{ij}\propto\mathbf{e}_i^\top\mathbf{M}\,\mathbf{e}_j$, con
$\mathbf{M}=(\mathbf{W}^A)^\top\mathbf{W}^B\in\mathbb{R}^{d\times d}$. Poiché
$\mathbf{M}$ è il prodotto di una matrice $d\times k$ e di una $k\times d$, il
suo {doc}`rango </Matematica/sistemi-lineari>` (il numero di righe
linearmente indipendenti) è al più $k$. Una matrice piena $d\times d$ si
descrive con $d^2$ numeri, mentre una matrice di rango $k$ fattorizzata in
questo modo ne richiede $2kd$.

```{figure} ../figures/forma-bilineare-rango-basso.svg
:name: fig-forma-bilineare
:alt: "A sinistra un quadrato grande etichettato M, di lato d, che rappresenta la matrice di tutte le affinità possibili fra caratteristiche; a destra lo stesso quadrato è mostrato come prodotto di due rettangoli sottili: la trasposta della prima matrice di proiezione, alta d e larga k, moltiplicata per la seconda, alta k e larga d. Sotto, il conteggio dei numeri da imparare: circa 151 milioni per il quadrato pieno, circa 3,1 milioni per i due rettangoli."
:width: 88%

Il quadrato pieno e la sua versione fattorizzata. Imparare il quadrato per
intero vorrebbe dire regolare un numero per ogni coppia di coordinate;
ricavandolo dal prodotto di due tabelle sottili, i numeri da regolare
diventano quarantotto volte di meno, ma si rinuncia a tutti i quadrati che quel
prodotto non può produrre. Nel disegno $d$ è la lunghezza della lista di numeri
di una parola e $k$ l'altezza delle due tabelle sottili.
```

`````{tab} Elementare

Il modo più generale di misurare l'affinità fra due parole sarebbe una tabella
gigantesca che, per ogni coppia di caratteristiche possibili, dica quanto l'una
si accorda con l'altra. Nella riga «è un verbo di movimento», ad esempio, la
colonna «è un nome animato» avrebbe un numero alto, e così via per tutte le
altre coppie. Una tabella così, però, sarebbe ingestibile.

Prendiamo i numeri veri di GPT-3, in cui la lista di numeri di una parola è
lunga $12\,288$. La tabella avrebbe $12\,288$ righe e $12\,288$ colonne, quindi
151 milioni di caselle, e ne servirebbe una per ogni relazione e per ogni
strato del modello (le copie del meccanismo che lavorano in parallelo, e i
livelli in cui il calcolo si ripete).

La soluzione è imparare due tabelle sottili, il cui prodotto ricostruisce
approssimativamente la tabella intera. Le due tabelle sono lunghe quanto la
lista di una parola, $12\,288$, ma alte soltanto $128$ (anche questo valore
viene dal progetto di GPT-3). Ciascuna ha quindi
$128 \times 12\,288 \approx 1{,}6$ milioni di caselle, e le due insieme fanno
$3{,}1$ milioni invece di $151$, cioè quarantotto volte meno
({numref}`fig-forma-bilineare`).

La tabella grande che si ottiene dal prodotto è grande solo in apparenza. Una
tabella di cento righe, ad esempio, sembra contenere cento informazioni; ma se
la terza riga è la somma della prima e della seconda, la quarta è il doppio
della prima, e così via, le righe autonome sono soltanto due, e tutte le altre
si ricostruiscono da quelle. Il numero delle righe autonome si chiama *rango*,
e il prodotto di due tabelle alte $128$ ha rango al più $128$.

[Si perde però qualcosa, perché le tabelle ottenute in questo modo sono una
famiglia ristretta e non tutte quelle possibili]{.pt-matita}. In cambio si
risparmia memoria, e probabilmente si ottiene anche un altro vantaggio: con
meno manopole ci sono meno modi di imparare a memoria i dettagli irrilevanti
degli esempi visti. Questo difetto si chiama *overfitting*, e si combatte con
la *regolarizzazione*, di cui parla la {doc}`sezione su overfitting e
validazione </MachineLearning/overfitting-validazione>`. Che il minor numero di
manopole basti a spiegare perché il modello funziona bene su esempi mai visti
resta un'ipotesi, non un risultato.

`````

`````{tab} Superiore

La riscrittura si verifica direttamente:

$$
r_{ij} \;\propto\; \mathbf{a}_i^\top \mathbf{b}_j
= (\mathbf{W}^A \mathbf{e}_i)^\top (\mathbf{W}^B \mathbf{e}_j)
= \mathbf{e}_i^\top \underbrace{(\mathbf{W}^A)^\top \mathbf{W}^B}_{\textstyle \mathbf{M}} \,\mathbf{e}_j .
$$

In generale, una forma bilineare su $\mathbb{R}^d$ si scrive $\mathbf{x}^\top
\mathbf{M} \mathbf{y}$ con $\mathbf{M}$ di dimensione $d \times d$, e qui
$\mathbf{M} = (\mathbf{W}^A)^\top \mathbf{W}^B$.

Rispetto al caso generale, la differenza sta nel rango. Se $\mathbf{W}^A$ e
$\mathbf{W}^B$ sono $k \times d$ con $k < d$, allora
$\operatorname{rank}(\mathbf{M}) \le k$, e quindi [si impara una
parametrizzazione a rango basso, cioè un elemento di una famiglia ristretta, e
non una forma bilineare qualsiasi]{.pt-matita}.

Con i valori di GPT-3 ($d = 12\,288$, $k = d/H = 128$), ad esempio, la matrice
piena avrebbe $d^2 = 150\,994\,944$ parametri, mentre la coppia di fattori ne
ha $2kd = 3\,145\,728$, quarantotto volte meno. Il vincolo sul rango limita la
capacità della forma bilineare, come accade nella fattorizzazione di matrici
usata nei sistemi di raccomandazione; che in un Transformer agisca anche da
regolarizzatore è plausibile, ma non dimostrato.

La scrittura del punteggio con $\mathbf{M}$ è il punto di partenza dell'analisi
meccanicistica dei circuiti nei Transformer {cite}`elhage2021mathematical`. In
questa analisi gli oggetti da studiare sono il prodotto
$(\mathbf{W}^A)^\top \mathbf{W}^B$ (la matrice *QK*) e l'analogo prodotto sul
lato del contenuto (la matrice *OV*), non le singole proiezioni, perché queste,
prese una per una, non sono identificabili.

`````

## Due matrici che nessuno può identificare

Poiché $\mathbf{M}$ è il prodotto di due fattori, i dati determinano soltanto
il prodotto, e non i singoli fattori. Per chi interpreta un modello, questo
significa che le singole righe di $\mathbf{W}^A$ e $\mathbf{W}^B$ non hanno un
significato in sé; per chi lo addestra, significa che esiste un'intera
famiglia continua di soluzioni equivalenti.

`````{tab} Elementare

Prendi due mappe della stessa città, identiche in tutto tranne che per
l'orientamento: la seconda è ruotata di trenta gradi rispetto alla prima. Ogni
distanza misurata sulla prima si ritrova uguale sulla seconda, e quindi
nessuna misura fatta sulle mappe può dire quale delle due sia «quella giusta»:
le due mappe descrivono la stessa città.

Alle due tabelle che calcolano l'influenza succede la stessa cosa. Ruotare la
mappa non sposta le case: cambia soltanto la coppia di numeri con cui si scrive
la posizione di ciascuna. Allo stesso modo le tabelle producono liste di
numeri, e ogni lista si può disegnare come una freccia: ruotare le liste
significa descrivere le stesse frecce prendendo come riferimento un'altra
direzione. Una rotazione non cambia né le lunghezze delle frecce né gli angoli
fra di esse, e il prodotto scalare della sezione di algebra lineare dipende
soltanto da lunghezze e angoli.

Se si ruotano insieme le liste prodotte dalle due tabelle, quindi, i punteggi
restano gli stessi, a meno dell'arrotondamento dei calcoli: le due liste
girano nello stesso verso, e il prodotto scalare non se ne accorge.

Le rotazioni di questo tipo sono infinite, e tutte danno lo stesso identico
modello. Ne segue che chiedersi «che cosa significa la riga 7 di quella
tabella?» [è una domanda mal posta, perché la riga 7 non è determinata dai
dati]{.pt-matita}; dai dati è determinato soltanto il modo in cui le righe
lavorano insieme.

Per chi vuole capire che cosa un modello ha imparato, questa libertà è un
ostacolo. Per chi lo addestra, invece, è innocua: molte configurazioni diverse
si equivalgono, e non importa quale delle infinite l'addestramento trovi.

`````

`````{tab} Superiore

Sia $\mathbf{O} \in \mathbb{R}^{k \times k}$ ortogonale, cioè
$\mathbf{O}^\top \mathbf{O} = \mathbf{I}$, e sostituiamo
$\mathbf{W}^A \to \mathbf{O}\mathbf{W}^A$ e
$\mathbf{W}^B \to \mathbf{O}\mathbf{W}^B$. Si ottiene:

$$
(\mathbf{O}\mathbf{W}^A \mathbf{e}_i)^\top (\mathbf{O}\mathbf{W}^B \mathbf{e}_j)
= \mathbf{e}_i^\top (\mathbf{W}^A)^\top \mathbf{O}^\top \mathbf{O}
\mathbf{W}^B \mathbf{e}_j
= \mathbf{e}_i^\top (\mathbf{W}^A)^\top \mathbf{W}^B \mathbf{e}_j ,
$$

cioè i punteggi non cambiano. Ne segue che le due matrici non sono
identificabili separatamente, e che lo è soltanto il loro prodotto
$\mathbf{M}$ {cite}`shalizi2023attention`. L'ortogonalità, per giunta, è più di
quanto serva. Per ogni $\mathbf{S} \in \mathbb{R}^{k\times k}$ invertibile, le
sostituzioni $\mathbf{W}^A \to \mathbf{S}^{-\top}\mathbf{W}^A$ e
$\mathbf{W}^B \to \mathbf{S}\mathbf{W}^B$ lasciano $\mathbf{M}$ invariata, e la
varietà delle soluzioni equivalenti è quindi ancora più grande.

Poiché anche gli embedding sono appresi, l'indeterminazione si estende a loro.
Per ogni $\mathbf{R} \in \mathbb{R}^{d \times d}$ invertibile, la sostituzione
$\mathbf{e} \to \mathbf{R}\mathbf{e}$, fatta insieme a
$\mathbf{W}^A \to \mathbf{W}^A \mathbf{R}^{-1}$,
$\mathbf{W}^B \to \mathbf{W}^B \mathbf{R}^{-1}$ e
$\mathbf{W}^C \to \mathbf{W}^C \mathbf{R}^{-1}$, lascia il modello identico.
La terza sostituzione non è facoltativa: senza di essa i punteggi $r_{ij}$
restano invariati, ma i contenuti $\mathbf{c}_j = \mathbf{W}^C\mathbf{e}_j$
diventano $\mathbf{W}^C\mathbf{R}\mathbf{e}_j$, e l'uscita cambia. (Sul modello
intero l'invarianza riguarda tutto ciò che legge o scrive quel flusso di
vettori: anche $\mathbf{W}^O$ e le matrici della parte non lineare vanno
composte con $\mathbf{R}$ dal lato giusto, e i vettori d'uscita $\mathbf{u}_v$
con $\mathbf{R}^{-\top}$.)

Due dettagli del modello effettivo, però, restringono la libertà di
$\mathbf{R}$ e mostrano che l'indeterminazione esiste, ma non è illimitata. Il
primo è la normalizzazione, cioè il passaggio che riporta su una scala fissa i
vettori che attraversano la pila degli strati. La normalizzazione agisce
sugli stessi vettori che $\mathbf{R}$ ruoterebbe, e non commuta con una
trasformazione qualsiasi: normalizzare un vettore ruotato non dà lo stesso
risultato che ruotare il vettore normalizzato, a meno che $\mathbf{R}$ lasci
ferma la direzione lungo cui si calcola la media che la normalizzazione
sottrae.

Il secondo è la pratica, molto diffusa, di usare la stessa matrice per
l'ingresso e per l'uscita (i vettori $\mathbf{u}_v$ sono le righe di
$\mathbf{E}$). In questo caso $\mathbf{R}$ e $\mathbf{R}^{-\top}$ devono
coincidere, e ciò accade solo se $\mathbf{R}$ è ortogonale. In definitiva la
libertà di $\mathbf{R}$ resta, ma si restringe alle trasformazioni ortogonali
(rotazioni e riflessioni) che lasciano ferma la direzione lungo cui la
normalizzazione calcola la media. La libertà di $\mathbf{S}$, invece, non
subisce restrizioni, perché questa matrice agisce dentro la singola relazione
e non tocca né gli embedding né ciò che li rilegge.

Per quanto riguarda le rotazioni, la situazione è analoga a quella
dell'analisi fattoriale, il metodo che spiega molte misure osservate con poche
cause nascoste, chiamate appunto fattori. Anche lì i fattori estratti sono
determinati solo a meno di una trasformazione ortogonale
{cite}`hastie2009elements`, e per questo esistono i criteri di rotazione
(varimax e simili) e le discussioni su quale convenga usare. La {doc}`sezione
sul latente che si usa </ModelliLatenti/il-latente-che-si-usa>` sviluppa lo
stesso argomento sulle immagini invece che sulle matrici.

Ne derivano due conseguenze di segno diverso. Per l'interpretabilità è una
cattiva notizia, perché [le quantità che ha senso studiare sono quelle
invarianti (i prodotti, i pesi $\alpha_{ij}$, le direzioni nello spazio delle
rappresentazioni), non le singole righe delle matrici]{.pt-matita}; la
{doc}`sezione sull'interpretabilità meccanicistica
</Interpretabilita/attribuzione-e-meccanicistica>` riprende il tema con i
circuiti e la sovrapposizione. Per l'ottimizzazione, invece, il quadro è
neutro. L'insieme delle soluzioni equivalenti è una varietà continua e non un
punto isolato, per cui il paesaggio della funzione di perdita ha direzioni
piatte lungo di essa; la simmetria da sola, però, non dice niente sui minimi
che non sono equivalenti fra loro.

`````

## Molte relazioni, non molte teste

Una sola terna di matrici impara un solo schema di influenza. Le parole,
invece, si legano fra loro in modi diversi: il soggetto al verbo, l'aggettivo
al nome, il pronome al suo antecedente («Marta disse che era stanca»: chi era
stanca?), e poi per semplice vicinanza. Per questo l'architettura replica il
meccanismo un certo numero di volte in parallelo, con altrettante terne di
matrici indipendenti, e ne ricompone le uscite. Chiameremo **relazioni**
queste copie parallele; il loro numero si indica con $H$, dall'inglese *head*.
È la stessa lettera che nella teoria dell'informazione indica l'entropia, ma
qui è soltanto un conteggio.

`````{tab} Elementare

È come far leggere la stessa frase a più lettori, ciascuno con il suo
evidenziatore: alla fine si sovrappongono i fogli, e la frase risulta letta da
più punti di vista insieme.

[Nessuno, però, assegna i compiti]{.pt-matita}: non c'è un lettore incaricato
dei pronomi e un altro della concordanza. I lettori sono le $H$ copie del
meccanismo: hanno la stessa struttura, partono da numeri casuali e vengono
addestrate tutte con lo stesso obiettivo, indovinare la parola dopo.

Qualcuna delle copie si specializza lo stesso. La spiegazione che si dà di
solito è che una copia contribuisce di più quando coglie qualcosa che le altre
trascurano, e quindi alle copie conviene differenziarsi. Questa spinta, però, è
debole, e lo si vede da quanto è facile eliminarne qualcuna: se si toglie una
quota grande delle copie da un modello già addestrato, l'accuratezza quasi non
cambia, segno che molte facevano un lavoro che un'altra copia faceva già.

Esaminando modelli già addestrati si trovano copie che seguono i legami
sintattici, altre che seguono le catene di riferimento (il pronome e il nome a
cui rimanda), altre ancora la semplice vicinanza. La corrispondenza con le
categorie della linguistica è soltanto parziale: molte copie non seguono
nessuna categoria che i linguisti abbiano mai avuto bisogno di nominare, e
altre ne mescolano più d'una. Il modello non ha alcun concetto di «sintassi»;
ha trovato regolarità che riducono l'errore di previsione, e queste regolarità
coincidono solo in parte con la struttura descritta dai linguisti.

`````

`````{tab} Superiore

Consideriamo $H$ terne $(\mathbf{W}^A_h, \mathbf{W}^B_h, \mathbf{W}^C_h)$,
ciascuna delle quali produce la propria uscita
$\mathbf{o}^{(h)}_i \in \mathbb{R}^k$. Le $H$ uscite vengono concatenate e
riproiettate in $\mathbb{R}^d$ da una matrice appresa
$\mathbf{W}^O \in \mathbb{R}^{d \times Hk}$:

$$
\tilde{\mathbf{h}}_i = \mathbf{W}^O
\big[\, \mathbf{o}^{(1)}_i;\ \mathbf{o}^{(2)}_i;\ \dots;\ \mathbf{o}^{(H)}_i \,\big] .
$$

Ponendo $k = d/H$, il costo complessivo resta quello di una sola aggregazione
a dimensione piena. Il numero di relazioni $H$ vale 12 nella versione più
piccola di GPT-2 e 96 in GPT-3.

Calcoliamo il costo per uno strato e per una sequenza di $n$ posizioni,
contando ogni moltiplicazione insieme alla somma che la segue, cioè due
operazioni in virgola mobile. Le tre proiezioni e la riproiezione
$\mathbf{W}^O$ richiedono $4nd^2$. I punteggi di tutte le coppie richiedono
$n^2k$ per relazione, quindi $n^2d$ in tutto, e la media pesata altrettanto.
La parte non lineare, che internamente si allarga a $4d$, richiede $8nd^2$. In
totale si ottiene $12nd^2+2n^2d$ (la maschera causale dimezza il numero delle
coppie).

Il primo termine è lineare nella lunghezza della sequenza, il secondo
quadratico, e lo stesso vale per la memoria, perché le matrici dei pesi
$\alpha_{ij}$ hanno $n^2$ elementi per relazione. Il termine quadratico,
però, supera l'altro solo per $n>6d$: per GPT-3, ad esempio, con $n=2048$ e
$d=12\,288$, vale meno del $3\%$ del totale.

Diviso per il numero dei token, il primo termine vale $12d^2$: una
moltiplicazione con la relativa somma per ciascuno dei $12d^2$ parametri dello
strato, cioè due operazioni per parametro {cite}`kaplan2020scaling`. Il termine
quadratico pesa invece sui contesti lunghi, come discute la {doc}`sezione
sull'attenzione in pratica </Transformers/attenzione-in-pratica>`.

Occorre distinguere ciò che è progettato da ciò che emerge dall'addestramento.
[La scelta di avere $H$ copie è architetturale e crea una *capacità* di
specializzazione, mentre a decidere quali relazioni emergano è
l'ottimizzazione]{.pt-matita}, identica per tutte le copie.

Che la funzione di perdita penalizzi implicitamente la ridondanza è un'ipotesi
ragionevole, non un risultato, e le prove sperimentali la ridimensionano. Da un
modello addestrato, infatti, si può potare una quota grande delle copie senza
un calo significativo delle prestazioni {cite}`michel2019sixteen`, e in un
modello di traduzione il lavoro principale risulta concentrato in poche copie
identificabili, mentre le altre si possono eliminare
{cite}`voita2019analyzing`. L'analisi a posteriori dei modelli addestrati
conferma un allineamento parziale con le categorie linguistiche
{cite}`clark2019what`: alcune copie seguono le dipendenze sintattiche, altre la
coreferenza, altre l'adiacenza, e molte nulla a cui si possa dare un nome.

In forma matriciale ogni copia costruisce un diverso insieme di medie pesate, e
la rappresentazione contestuale è la somma dei contributi delle $H$ copie,
ciascuno riproiettato dal suo blocco di colonne di $\mathbf{W}^O$. Il
termine standard per una copia è *head*, «testa»: un nome che suggerisce un
componente progettato per una funzione precisa (come le testine di un disco
rigido), mentre la funzione, quando c'è, emerge dall'addestramento.

`````

## Profondità: impilare gli strati senza che la pila si appiattisca

Un passaggio di media pesata collega ogni parola a tutte quelle che la
precedono, a qualunque distanza, ma lo fa una volta sola, con i vettori che
riceve in ingresso. I legami che dipendono da altri legami richiedono più di un
passaggio. Nella frase «Lo scienziato che scoprì il superconduttore ad alta
temperatura ricevette il Nobel per la ...», ad esempio, bisogna prima
riconoscere che il soggetto di «ricevette» è «scienziato» e non
«superconduttore», e poi usare quel soggetto per arrivare a «fisica».

La soluzione è impilare più strati: l'uscita di uno strato diventa l'ingresso
del successivo, per $L$ volte, e ogni strato lavora su rappresentazioni già
arricchite dallo strato precedente.

`````{tab} Elementare

Impilare soltanto gli strati descritti fin qui non basterebbe. Le operazioni
che uno strato compie su ogni parola presa da sola (moltiplicare per dei numeri
e sommare) sono **lineari**, e due operazioni lineari applicate una dopo
l'altra equivalgono a una sola, come raddoppiare e poi triplicare equivale a
sestuplicare: il risultato resta una somma di multipli dei numeri di partenza,
soltanto con altri coefficienti. [Cento passaggi così
equivarrebbero quindi a uno solo, e tutta quella parte della pila si
ridurrebbe a un'unica tabella]{.pt-matita}.

Fra uno strato e l'altro serve allora una funzione che *pieghi* i numeri. La
più semplice che si possa immaginare azzera i valori negativi e lascia passare
i positivi (i modelli linguistici ne usano per lo più una versione smussata,
senza lo spigolo in zero). È la **non linearità** di cui parla la
{doc}`sezione sulle funzioni di attivazione
</RetiNeurali/funzioni-attivazione>`. La media pesata, da parte sua, non è
lineare, perché sono le parole stesse a decidere i pesi; una pila di sole
medie pesate, però, rende le parole sempre più simili fra loro, fino a
confonderle.

Due accorgimenti rendono la pila addestrabile. Il primo è che ogni strato non
riscrive la rappresentazione, ma le somma una correzione: il vettore
attraversa la pila e ogni strato lo ritocca un po’, come una bozza che passa
fra molte mani invece di essere riscritta da capo ogni volta. Il secondo è
riportare i numeri su una scala standard dopo ogni passaggio, come si azzera la
bilancia fra una pesata e l'altra.

Gli strati non condividono nessun parametro: ognuno ha le sue copie complete
del meccanismo, una per relazione. È da qui che vengono i numeri enormi dei
modelli linguistici.

Prendiamo GPT-3, lo stesso modello dei calcoli di prima. Ha novantasei strati,
ciascuno con novantasei relazioni, e ogni relazione ha le sue tre tabelle da
circa $1{,}6$ milioni di caselle: in tutto sono $43$ miliardi di caselle. A
queste si aggiungono, in ogni strato, la tabella che ricompone le relazioni
($151$ milioni di caselle) e le due tabelle della parte non lineare ($604$
milioni ciascuna), cioè altri $130$ miliardi circa. Con le liste di numeri
delle parole, infine, si arriva a circa centosettantacinque miliardi di
caselle, cioè di parametri: è il numero che compare nella scheda tecnica del
modello.

`````

`````{tab} Superiore

Posto $\mathbf{h}^{(0)}_i = \mathbf{e}_i$, ogni strato $\ell = 1, \dots, L$
calcola $\mathbf{h}^{(\ell)}_i$ dall'intera sequenza precedente
$\mathbf{h}^{(\ell-1)}_1, \dots, \mathbf{h}^{(\ell-1)}_n$. Oltre
all'aggregazione contestuale, servono altri tre elementi.

**Non linearità.** Fra un'aggregazione e l'altra si applica a ogni posizione,
indipendentemente dalle altre, una trasformazione del tipo
$\mathbf{W}_2\,\phi(\mathbf{W}_1 \mathbf{h}_i + \mathbf{b}_1) + \mathbf{b}_2$,
con $\phi$ non lineare e applicata elemento per elemento. Nell'articolo del
2017 che ha introdotto il Transformer si usa $\phi(x)=\max(0,x)$; in GPT-2 e
GPT-3 la GELU $\phi(x)=x\,\Phi(x)$, dove $\Phi$ è la funzione di ripartizione
della normale standard {cite}`hendrycks2016gaussian`; in molti modelli recenti
una variante *gated*, con una terza matrice e un prodotto elemento per
elemento, che cambia il conteggio dei parametri.

[Senza $\phi$ le trasformazioni applicate posizione per posizione si
comporrebbero in una sola mappa lineare]{.pt-matita}. L'aggregazione
contestuale, d'altra parte, non è lineare in $\mathbf{e}$, perché i pesi
$\alpha_{ij}$ ne dipendono tramite la softmax; da sola, però, non regge la
profondità. Una pila di sola attenzione, senza connessioni residue né parte
non lineare, perde rango con velocità doppiamente esponenziale e porta tutte
le posizioni verso lo stesso vettore {cite}`dong2021attention`.

**Aggiornamento additivo.** Ogni trasformazione si applica nella forma
$\mathbf{h}_i \leftarrow \mathbf{h}_i + f(\mathbf{h}_i)$ {cite}`he2016deep`,
e la ragione riguarda il gradiente. La regola della catena moltiplica le
derivate strato per strato, e il prodotto di molti fattori minori di uno tende
a zero esponenzialmente con la profondità. La struttura additiva aggiunge a
ogni derivata un termine pari all'identità, cioè apre al gradiente una via
diretta accanto a quella che passa per $f$.

**Normalizzazione.** Dopo ciascuno dei due sotto-strati, cioè dopo
l'aggregazione contestuale e dopo la parte non lineare, i vettori vengono
standardizzati (media nulla e varianza unitaria sulle coordinate), e le
grandezze restano così in un intervallo trattabile lungo tutta la pila. In
inglese l'accorgimento si chiama **layer normalization**, ed è la LN delle
sigle *post-LN* e *pre-LN*.

La posizione della normalizzazione decide quanto resti libera la via diretta
del gradiente. Nella forma del 2017, detta *post-LN*, la normalizzazione si
applica dopo la somma: il gradiente la attraversa a ogni strato e viene
moltiplicato per la sua jacobiana, che non è la matrice identità. Di
conseguenza il termine dell'identità si attenua, e tanto più quanto più cresce
in norma il vettore che percorre la pila.

I modelli recenti la spostano prima del sotto-strato (*pre-LN*), e solo in
quella posizione la via diretta resta libera. Senza questo spostamento il
learning rate va fatto salire gradualmente nei primi passi, invece di
partire subito dal valore scelto: è il **riscaldamento** (*warmup*), senza il
quale l'addestramento diventa instabile {cite}`xiong2020layer`. Le due formule
per esteso si trovano nella {doc}`sezione sul meccanismo di attenzione
</Transformers/attenzione>` e in quella sulla {doc}`struttura del Transformer
</Transformers/architettura>`.

I parametri non sono condivisi fra gli strati, e questo spiega gli ordini di
grandezza. Contiamoli per GPT-3 {cite}`brown2020language`, con
$d = 12\,288$, $L = 96$, $H = 96$. Ogni strato richiede quattro matrici
$d \times d$ per la parte contestuale, cioè le tre proiezioni (ciascuna,
sommata su tutte le relazioni, ha $Hkd = d^2$ parametri, perché $k = d/H$ e
quindi $Hk = d$) più la riproiezione $\mathbf{W}^O$. A queste si aggiungono le
due matrici della parte non lineare, che internamente si allarga a $4d$, per
$8d^2$ parametri. In totale si hanno $12d^2 = 1{,}81 \cdot 10^9$ parametri per
strato, che per $96$ strati fanno $1{,}74 \cdot 10^{11}$; gli embedding di un
vocabolario da $50\,257$ token ne aggiungono $0{,}6 \cdot 10^{9}$. Si arriva
così ai 175 miliardi di parametri di GPT-3.

`````

## L'ordine delle parole non è nella formula

Il punteggio $r_{ij}$ dipende da *che cosa* c'è in due posti della frase,
cioè dai vettori delle due parole, $\mathbf{e}_i$ e $\mathbf{e}_j$, e mai da
*quali* posti siano, cioè dalle posizioni $i$ e $j$. Se si rimescolano le
parole della frase, le uscite vengono rimescolate allo stesso modo e per il
resto restano identiche. L'operazione è quindi **equivariante per permutazioni**
(*permutation equivariant*): tratta la frase come un insieme di parole senza
ordine.

Ad esempio, «Il cane morde l'uomo» e «l'uomo morde il cane» avrebbero le
stesse rappresentazioni, soltanto in ordine diverso, e un modello che le
confonde non può dirsi un modello del linguaggio.

[L'informazione di posizione va quindi aggiunta esplicitamente]{.pt-matita}.
Nella soluzione originale {cite}`vaswani2017attention` si costruisce per ogni
posizione $i$ un vettore $\mathbf{p}_i\in\mathbb{R}^d$ (nell'articolo con
funzioni sinusoidali, in altri modelli appreso) e lo si somma al vettore della
parola che occupa quella posizione. Il vettore $\mathbf{e}_{w_i}+\mathbf{p}_i$
contiene così, mescolate, due informazioni: quale parola è, e dove si trova.

Le soluzioni oggi prevalenti codificano invece la posizione relativa, cioè la
distanza fra le due parole e non il numero d'ordine di ciascuna, e le ragioni
sono due. La prima è che il legame fra due parole dipende da quanto sono
lontane, non dal punto del testo in cui si trovano. La seconda è che un legame
(l'aggettivo che precede il nome, il verbo che segue il soggetto) ha la stessa
forma in qualunque punto del testo, e così il modello lo impara una volta sola,
invece che una volta per ogni posizione assoluta.

La codifica relativa, però, non garantisce nulla sui contesti più lunghi di
quelli visti durante l'addestramento: anche le distanze possono essere nuove, e
l'estrapolazione a sequenze più lunghe è un problema a sé
{cite}`press2022train`. La {doc}`sezione sulla struttura del Transformer
</Transformers/architettura>` descrive nel dettaglio i vari schemi.

Un secondo intervento riguarda la direzione del tempo. Poiché il compito è
prevedere la parola successiva, la media pesata della posizione $i$ si
restringe alle posizioni $j\le i$, cioè a quelle già lette; altrimenti il
modello, per indovinare la parola dopo, potrebbe semplicemente leggerla.
Questa restrizione si chiama **maschera causale** (*causal mask*), causale nel
senso che ogni parola dipende solo da quelle venute prima. A differenza dei
punteggi, la maschera conosce l'ordine: la posizione $i$ fa la media su $i$
vettori, la prima su uno solo. Probabilmente è per questo che un modello
addestrato con la maschera riesce a ricavare un'informazione sulla posizione
anche senza alcuna codifica di posizione {cite}`haviv2022transformer`; la
codifica esplicita resta comunque il modo diretto di fornirgliela.

## Dall'ultimo vettore alla parola dopo

Dopo tutti gli strati, il vettore dell'ultima posizione riassume tutto ciò che
il modello ha estratto dal contesto. Per convertirlo in una distribuzione di
probabilità sulle parole possibili serve un ultimo passo, che usa la stessa
trasformazione dei pesi di influenza.

`````{tab} Elementare

A ogni parola del vocabolario è associata una lista di numeri tutta sua,
appresa come tutte le altre. Per sapere quanto quella parola è plausibile in
quel punto del testo, si confronta la sua lista con il vettore finale. Il
confronto è di nuovo il prodotto scalare, calcolato come il totale di uno
scontrino, ed è alto quando le due liste puntano dalla stessa parte.

Ne escono cinquantamila punteggi, uno per parola, che si trasformano in
probabilità con lo stesso procedimento usato per i pesi di influenza, la
softmax. Si prende il numero fisso $e$ della sezione sull'analisi e lo si
eleva a ciascuno dei punteggi, così i segni meno spariscono e i punteggi alti
restano alti; poi si divide ogni risultato per il totale, in modo che la somma
faccia uno.

[Quest'ultimo passo, in sé, è un'operazione ordinaria della
statistica]{.pt-matita}. Il modello ha una lista di numeri che descrivono la
situazione, la confronta con una lista per ogni risposta possibile e ne ricava
delle probabilità. È lo stesso schema con cui si stima se un cliente restituirà
un prestito, dati il suo reddito e la sua età.

C'è però una differenza importante: nel caso del prestito è una persona a
scegliere i numeri che descrivono la situazione (reddito, età, anzianità di
lavoro); nel modello linguistico, invece, quei numeri sono calcolati dalle
decine di strati che precedono l'ultimo passo. Tutta la raffinatezza
dell'architettura serve quindi a costruire i numeri giusti da fornire a un
metodo vecchio.

`````

`````{tab} Superiore

A ogni token $v$ del vocabolario è associato un vettore appreso
$\mathbf{u}_v \in \mathbb{R}^d$, e il punteggio del token è il prodotto
scalare $z_v = \mathbf{u}_v^\top \mathbf{h}^{(L)}_n$, alto quando la direzione
del vettore del token si allinea con quella della rappresentazione finale. I
punteggi diventano probabilità attraverso lo stesso logit multinomiale inverso
usato per i pesi di influenza:

$$
P(w_{n+1} = v \mid w_1, \dots, w_n)
= \frac{e^{z_v}}{\sum_{v' \in \mathcal{V}} e^{z_{v'}}} .
$$

In altri termini, [l'ultimo strato di un modello linguistico è una regressione
logistica multinomiale con $|\mathcal{V}|$ categorie]{.pt-matita}, in cui il
vettore dei regressori non è scelto da un analista, ma calcolato dagli $L$
strati precedenti. Tutta la raffinatezza dell'architettura serve quindi a
costruire buone covariate (cioè le variabili esplicative, i «numeri che
descrivono il caso») per uno dei modelli statistici più antichi e più
studiati.

In molti modelli i vettori $\mathbf{u}_v$ non sono parametri nuovi, ma le righe
della matrice di embedding $\mathbf{E}$ usate in senso inverso: è la tecnica
detta **weight tying**. Per questo, nel conteggio dei parametri di GPT-3, gli
embedding entrano una volta sola.

`````

## Addestrare: massima verosimiglianza, ancora

Resta da stabilire il valore dei parametri $\theta$: i vettori dei token, le
tre matrici di proiezione di ogni relazione in ogni strato, le riproiezioni
$\mathbf{W}^O$, le matrici della parte non lineare. Sono miliardi di numeri, e
li fissa un solo principio, la massima verosimiglianza della {doc}`sezione su
probabilità e statistica <probabilita-statistica>`: si scelgono i valori che
rendono più plausibili i dati osservati.

`````{tab} Elementare

Il principio è quello della moneta lanciata dieci volte. In quel caso c'era
una manopola sola, la probabilità di ottenere testa, e si cercava il valore che
rendeva più probabile ciò che si era osservato: sette teste su dieci portavano
a $0{,}7$. Qui le manopole sono miliardi e ciò che si è osservato è una parte
di internet, ma la domanda è la stessa: quali regolazioni rendono meno
sorprendente il testo reale?

Il calcolo è praticabile grazie a una semplificazione. Per ogni posizione il
modello produce una distribuzione su tutto il vocabolario, mentre nella
realtà, in quella posizione, c'è una parola sola: quella che vi compare
davvero. Di tutte le probabilità prodotte dal modello interessa quindi un
numero solo, quello assegnato alla parola giusta, e l'obiettivo si riduce a
rendere quel numero il più alto possibile in ogni punto del testo.

Rendere alta la probabilità della parola giusta significa rendere bassa la
sorpresa media della sezione sulla teoria dell'informazione, misurata sul
testo reale. [Minimizzare quella sorpresa e massimizzare la plausibilità dei
dati, quindi, sono la stessa operazione, scritta in due modi]{.pt-matita}.

Le manopole si regolano come procede l'escursionista nella nebbia: si guarda
in quale direzione l'errore diminuisce più in fretta e si fa un passo in quella
direzione. C'è però una scorciatoia obbligata: calcolare la pendenza su tutto
il testo di addestramento, a ogni passo, è impensabile, e quindi la si calcola
ogni volta su pochi brani presi a caso. La direzione che ne risulta è un po’
storta, ma storta per caso, e su molti passi gli errori si compensano invece di
accumularsi.

`````

`````{tab} Superiore

$$
\max_{\theta} \ \sum_{\text{sequenze}} \sum_{i=1}^{n}
\log P_{\theta}(w_i \mid w_1, \dots, w_{i-1}) .
$$

Si tratta della massima verosimiglianza, in cui il logaritmo trasforma in una
somma il prodotto della regola della catena. Cambiando segno e facendo la
media si ottiene la log-verosimiglianza negativa, che coincide con la
cross-entropia fra la distribuzione vera e quella del modello, come ha
mostrato la sezione sulla teoria dell'informazione.

Si noti che qui la distribuzione «vera» in ogni posizione è **degenere**, cioè
concentra tutta la probabilità su un solo esito, la parola effettivamente
occorsa. La sua entropia è quindi nulla, e la cross-entropia si riduce a
$-\log q(\text{parola occorsa})$. [Minimizzare la sorpresa media del modello
davanti alla realtà e massimizzare la verosimiglianza sono, letteralmente, la
stessa formula]{.pt-matita}.

Per lo stesso motivo, in questo caso il limite inferiore di ciascun termine
della funzione di perdita è zero. La sezione sulla teoria dell'informazione
osservava che il minimo teorico è $H(p)$, ma questo vale per la distribuzione
condizionata vera del processo, non per il bersaglio empirico usato qui.

La massimizzazione avviene per discesa del gradiente stocastica: si calcola il
gradiente su un sottoinsieme casuale di sequenze invece che sull'intero corpus,
e la stima è rumorosa ma non distorta, perché il gradiente sul sottoinsieme ha
per valore atteso quello sull'intero corpus.

I parametri si aggiornano nella direzione che migliora l'obiettivo; nella
pratica si usano varianti adattive come Adam {cite}`kingma2015adam`, che
riscalano il passo coordinata per coordinata. Il gradiente si può calcolare
attraverso decine di strati grazie alla regola della catena, poiché il
modello, dagli embedding fino alle probabilità, è una composizione di funzioni
differenziabili; la {doc}`sezione su tensori e autograd </PyTorch/tensori>`
mostra il meccanismo che esegue questo calcolo in automatico.

`````

L'addestramento di un modello di frontiera si svolge in più fasi: un
pre-addestramento sul testo grezzo, un affinamento su esempi curati
(istruzioni accompagnate da risposte scritte da persone) e una fase di
allineamento alle preferenze umane {cite}`ouyang2022training`. La
{doc}`sezione sul post-addestramento </Transformers/post-training>` descrive
le fasi successive alla prima; l'obiettivo del pre-addestramento, dal punto di
vista matematico, resta quello della massima verosimiglianza. Durante
l'addestramento, il learning rate, cioè l'ampiezza dei passi con cui
si correggono i parametri, segue un programma che lo fa salire nei primi passi
(il riscaldamento) e poi lo abbassa (il decadimento).

## Il modello, in una pagina

`````{tab} Elementare

Il modello intero si riassume in sette passi:

1. il testo viene diviso in token, e ogni token diventa un punto in uno
   spazio di qualche migliaio di dimensioni;
2. a ogni punto si aggiunge l'informazione sulla sua posizione nella frase;
3. ogni posizione guarda tutte quelle che la precedono e assegna a ciascuna
   un peso, calcolato confrontando due versioni ridotte diverse dei
   rispettivi vettori;
4. i pesi, resi positivi e con somma uno, servono a fare la media di una
   terza versione ridotta dei vettori, e questa media è la nuova
   rappresentazione della posizione;
5. lo stesso calcolo avviene in parallelo in molte copie indipendenti, i cui
   risultati vengono ricomposti;
6. il risultato viene sommato al vettore di partenza, piegato da una funzione
   non lineare e riportato in scala, e l'intero procedimento si ripete per
   decine di strati;
7. l'ultimo vettore viene confrontato con un vettore per ogni parola del
   vocabolario, e i confronti diventano le probabilità della parola dopo.

Addestrare il modello significa regolare tutte le sue manopole, che sono
miliardi, finché le parole che compaiono nel testo di addestramento risultano
le meno sorprendenti possibile.

`````

`````{tab} Superiore

Ingresso: una sequenza $(w_1, \dots, w_n)$ con $w_i \in \mathcal{V}$.

Rappresentazione iniziale, con $\mathbf{e}_{w} \in \mathbb{R}^d$ la riga della
matrice di embedding relativa al token $w$ e $\mathbf{p}_i \in \mathbb{R}^d$
l'informazione di posizione:

$$
\mathbf{h}^{(0)}_i = \mathbf{e}_{w_i} + \mathbf{p}_i .
$$

Aggregazione contestuale, allo strato $\ell$ e nella relazione $h$:

$$
\mathbf{a}_i = \mathbf{W}^A_{\ell,h}\,\mathbf{h}^{(\ell-1)}_i, \qquad
\mathbf{b}_j = \mathbf{W}^B_{\ell,h}\,\mathbf{h}^{(\ell-1)}_j, \qquad
\mathbf{c}_j = \mathbf{W}^C_{\ell,h}\,\mathbf{h}^{(\ell-1)}_j ,
$$

$$
\alpha_{ij} = \frac{\exp\!\big(\mathbf{a}_i^\top \mathbf{b}_j / \sqrt{k}\big)}
{\sum_{m \le i} \exp\!\big(\mathbf{a}_i^\top \mathbf{b}_m / \sqrt{k}\big)} ,
\qquad
\mathbf{o}^{(h)}_i = \sum_{j \le i} \alpha_{ij}\,\mathbf{c}_j .
$$

Ricomposizione delle $H$ relazioni, aggiornamento additivo e non linearità
(con $\mathbf{g}_i$ il vettore intermedio fra i due sotto-strati; la
normalizzazione è scritta in coda a ciascuno dei due, come nell'articolo del
2017, mentre i modelli recenti la spostano a monte):

$$
\tilde{\mathbf{h}}_i = \mathbf{W}^O_\ell
\big[\mathbf{o}^{(1)}_i; \dots; \mathbf{o}^{(H)}_i\big],
\qquad
\mathbf{g}_i = \operatorname{Norm}\!\big(
\mathbf{h}^{(\ell-1)}_i + \tilde{\mathbf{h}}_i\big) ,
$$

$$
\mathbf{h}^{(\ell)}_i = \operatorname{Norm}\!\big(
\mathbf{g}_i + \mathbf{W}_2 \max(0, \mathbf{W}_1 \mathbf{g}_i)\big) .
$$

Uscita, con $\mathbf{u}_v \in \mathbb{R}^d$ il vettore appreso del token $v$:

$$
P(w_{n+1} = v \mid w_1, \dots, w_n) =
\frac{\exp\!\big(\mathbf{u}_v^\top \mathbf{h}^{(L)}_n\big)}
{\sum_{v' \in \mathcal{V}} \exp\!\big(\mathbf{u}_{v'}^\top \mathbf{h}^{(L)}_n\big)} .
$$

Addestramento, su tutti i parametri $\theta$ raccolti insieme:

$$
\max_{\theta} \ \sum_{\text{sequenze}} \sum_{i=1}^{n}
\log P_{\theta}(w_i \mid w_1, \dots, w_{i-1}) .
$$

`````

## Quello che la matematica non dice

Ridurre un modello linguistico a queste formule ne chiarisce anche i limiti,
che non sono difetti di implementazione, ma conseguenze della forma stessa del
modello.

Il modello impara soltanto dal testo, e non ha modo di confrontare
un'affermazione con il mondo. Inoltre [ottimizza la verosimiglianza, non la
verità, e genera volentieri frasi plausibili e false]{.pt-matita}, perché ciò
che l'obiettivo premia è la plausibilità.

Allo stesso modo, niente nella forma dell'obiettivo obbliga il modello a
eseguire deduzioni. L'obiettivo premia chi riproduce bene gli schemi di
ragionamento presenti nei dati: è una capacità utilissima, ma non è detto che
coincida con il dedurre. Nel 2025, ad esempio, Mirzadeh e colleghi hanno
mostrato che, sui modelli di allora, le prestazioni su problemi di aritmetica
scolastica calavano quando se ne cambiavano soltanto i numeri, e calavano
molto di più quando si aggiungeva una frase in apparenza pertinente, ma
irrilevante per il calcolo {cite}`mirzadeh2025gsmsymbolic`.

Infine, il modello vede soltanto il testo che sta dentro una finestra di
contesto, di lunghezza fissata in fase di progetto: per il modello, il testo
che precede la finestra non esiste.

Resta poi un fatto che la matematica non spiega: nessuna di quelle formule
menziona la sintassi, i concetti o le relazioni fra concetti; eppure, al
crescere dei dati e dei parametri, la qualità delle previsioni migliora in modo
regolare {cite}`kaplan2020scaling`, e compaiono comportamenti che è naturale
descrivere in quei termini {cite}`brown2020language`.

Non è la prima volta che una scienza si trova davanti a una situazione simile.
Un singolo storno, ad esempio, segue poche regole meccaniche: restare vicino
agli altri, non urtarli, andare dove vanno loro. Eppure, guardando il cielo
sopra Roma al tramonto, si vede uno stormo che si piega e si allunga come un
unico animale, e in nessuna di quelle regole compare la parola «stormo». Lo
stesso vale per il calore, che non sta dentro nessuna singola molecola ma
nell'agitazione di moltissime molecole insieme, e per il comportamento di un
fluido, che non sta nella singola goccia. In tutti questi casi il fenomeno
complessivo non si legge nelle regole che governano le singole parti, ma non
per questo è meno reale.

Perché la sola previsione della parola successiva porti così lontano è ancora
una questione aperta. La {doc}`sezione sui grandi modelli linguistici
</Transformers/llm>` ne discute, insieme ai motivi per dubitare che quelle
«abilità emergenti» siano tutte ciò che sembrano.

## In pratica, con NumPy

Il codice calcola l'aggregazione contestuale di una relazione su una frase di
quattro parole (punteggi asimmetrici, pesi normalizzati, media pesata, senza
maschera causale) e verifica due proprietà: che il punteggio sia una forma
bilineare di rango al più $k$, e che i punteggi non cambino ruotando insieme
le due matrici.

```python
import numpy as np

rng = np.random.default_rng(0)

parole = ["il", "gatto", "nero", "salta"]
d, k = 6, 3                                  # dimensione embedding, dimensione proiezioni
E = rng.normal(size=(len(parole), d))        # una riga per parola: gli embedding

W_A = rng.normal(size=(k, d)) / np.sqrt(d)   # cosa la posizione i è disposta a ricevere
W_B = rng.normal(size=(k, d)) / np.sqrt(d)   # cosa la posizione j offre
W_C = rng.normal(size=(k, d)) / np.sqrt(d)   # cosa la posizione j trasmette

A, B, C = E @ W_A.T, E @ W_B.T, E @ W_C.T    # tre proiezioni, (n, k) ciascuna

R = A @ B.T / np.sqrt(k)                     # punteggi di influenza r_ij

# asimmetria: l'influenza di "gatto" su "salta" non è quella di "salta" su "gatto"
i, j = parole.index("salta"), parole.index("gatto")
print(round(R[i, j], 3), round(R[j, i], 3))  # -0.503  -0.272

def logit_multinomiale_inverso(z):           # la "softmax", riga per riga
    z = z - z.max(axis=-1, keepdims=True)    # log-sum-exp: evita l'overflow
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

alpha = logit_multinomiale_inverso(R)
print(np.round(alpha[i], 3), alpha[i].sum())  # [0.208 0.109 0.425 0.258]  1.0

contestuali = alpha @ C                      # media pesata: le nuove rappresentazioni

# gli stessi punteggi come forma bilineare, con una sola matrice di rango <= k
M = W_A.T @ W_B                              # (d, d)
print(M.shape, np.linalg.matrix_rank(M))     # (6, 6) 3
print(np.allclose(E @ M @ E.T / np.sqrt(k), R))   # True

# non identificabilità: ruotare insieme W_A e W_B non cambia nulla
O, _ = np.linalg.qr(rng.normal(size=(k, k)))
R_ruotato = (E @ (O @ W_A).T) @ (E @ (O @ W_B).T).T / np.sqrt(k)
print(np.allclose(R, R_ruotato))             # True
```

Osserviamo che la matrice `M` ha sei righe e sei colonne, ma soltanto tre
righe autonome: il suo rango è basso. Le due matrici ruotate insieme, poi,
danno punteggi uguali a quelli originali a meno dell'arrotondamento (per
questo il confronto usa `allclose` e non `==`), e quindi non sono
identificabili separatamente.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un modello linguistico è una macchina che assegna una probabilità alla
  parola successiva. Il compito sembra limitato, ma basta per scrivere: si
  sceglie una parola fra quelle probabili, la si aggiunge al testo e si rifà
  la domanda.
- Una tabella di tutti i contesti possibili non si può costruire (i contesti
  di dieci parole su un vocabolario da 50 000 sono un numero di 47 cifre,
  circa il doppio delle molecole d'acqua degli oceani): al posto di un
  quaderno da consultare serve una funzione da calcolare, che valga anche per i
  contesti mai visti.
- Il meccanismo centrale è una media pesata: per capire una parola si mescola
  un po’ di ciò che sanno le altre, in proporzioni decise dai vettori stessi.
  Le proporzioni non le scrive nessuno, ma dipendono da parametri appresi; per
  questo il modello non riceve la grammatica, ma può arrivarci.
- Di ogni vettore servono tre versioni ridotte diverse, perché *quanto* una
  parola conta e *che cosa* ha da dire sono informazioni distinte, e perché
  l'influenza non è simmetrica: quanto «gatto» conta per «salta» non è quanto
  «salta» conta per «gatto».
- I nomi correnti (*query*, *key*, *value*, *testa*) vengono da discipline
  diverse e nascondono più di quanto spieghino: dietro di essi ci sono tre
  tabelle di pesi, un prodotto scalare e una media.
- Nessuno assegna un ruolo alle copie parallele del meccanismo: partono da
  numeri casuali, e qualcuna si specializza durante l'addestramento. Molte,
  però, finiscono per fare un lavoro che un'altra copia fa già, tanto che si
  possono togliere quasi senza perdere accuratezza.
- Fra uno strato e l'altro serve una funzione non lineare, altrimenti la
  parte che agisce su una parola alla volta si ridurrebbe a una sola tabella.
  Gli strati restano addestrabili perché ognuno somma una correzione, invece
  di riscrivere tutto da capo.
- Addestrare significa regolare miliardi di manopole finché le parole che
  compaiono davvero nel testo risultano le meno sorprendenti possibile: è la
  stessa massima verosimiglianza della sezione sulla probabilità.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un modello linguistico calcola i fattori $P(w_i \mid w_1,\dots,w_{i-1})$
  della regola della catena. La fattorizzazione è esatta; ciò che si
  approssima è ogni singolo fattore, con una funzione parametrica al posto di
  una tabella di conteggi ($|\mathcal{V}|^m$ contesti sono impraticabili ben
  prima di $m = 10$). Resta una catena di Markov di ordine finito, pari alla
  finestra di contesto.
- L'aggregazione contestuale è
  $\mathbf{o}_i = \sum_j \alpha_{ij}\mathbf{c}_j \in \mathbb{R}^k$ con
  $\alpha_{ij} = \operatorname{softmax}_j(\mathbf{a}_i^\top\mathbf{b}_j/\sqrt{k})$
  e $\mathbf{a}_i = \mathbf{W}^A\mathbf{e}_i$,
  $\mathbf{b}_j = \mathbf{W}^B\mathbf{e}_j$,
  $\mathbf{c}_j = \mathbf{W}^C\mathbf{e}_j$: le tre proiezioni sono *query*,
  *key* e *value*, la softmax è il logit multinomiale inverso. La
  ricomposizione delle $H$ uscite è $\tilde{\mathbf{h}}_i =
  \mathbf{W}^O[\mathbf{o}^{(1)}_i;\dots; \mathbf{o}^{(H)}_i] \in
  \mathbb{R}^d$.
- Il punteggio è una forma bilineare
  $\mathbf{e}_i^\top \mathbf{M} \mathbf{e}_j$ con
  $\mathbf{M} = (\mathbf{W}^A)^\top\mathbf{W}^B$ di rango $\le k$: una
  parametrizzazione a rango basso che riduce i parametri (per GPT-3, $2kd$
  contro $d^2$: quarantotto volte meno) e ne limita la capacità.
- $\mathbf{W}^A$ e $\mathbf{W}^B$ non sono identificabili separatamente:
  per ogni $\mathbf{O}$ ortogonale la coppia
  $(\mathbf{O}\mathbf{W}^A, \mathbf{O}\mathbf{W}^B)$ dà gli stessi punteggi, e
  con una $\mathbf{S}$ invertibile qualsiasi resta invariata $\mathbf{M}$.
  È il problema della rotazione dei fattori, sfavorevole per l'interpretazione
  e neutro per l'ottimizzazione. Riparametrizzare gli embedding richiede di
  trasformare anche $\mathbf{W}^C$: senza, i punteggi restano ma l'uscita
  cambia.
- Le $H$ copie parallele (*head*) sono capacità progettata, non ruoli
  assegnati: l'allineamento con le categorie linguistiche è parziale, e la
  ridondanza è grande, tanto che gran parte delle copie si pota senza un
  calo significativo.
- La profondità richiede una non linearità posizione per posizione (altrimenti
  le mappe lineari si compongono in una sola) e un aggiornamento additivo (la
  sola attenzione perde rango con la profondità), che mette in ogni derivata un
  termine dell'identità; quanto quel cammino resti libero dipende però da dove
  sta la normalizzazione (in post-LN il gradiente la attraversa e il termine si
  attenua). Nulla è condiviso fra strati: $12d^2$ parametri per strato, che per
  GPT-3 ($d=12\,288$, $L=96$) fanno $174$ miliardi, i $175$ dichiarati una volta
  aggiunti gli embedding.
- L'ultimo strato è una regressione logistica multinomiale su
  $|\mathcal{V}|$ categorie, $P(v) \propto \exp(\mathbf{u}_v^\top
  \mathbf{h}^{(L)}_n)$, con covariate calcolate dagli $L$ strati precedenti; i
  $\mathbf{u}_v$ di solito non sono parametri nuovi, ma le righe di
  $\mathbf{E}$ usate in senso inverso (*weight tying*).
- L'obiettivo è la massima verosimiglianza
  $\max_\theta \sum \log P_\theta(w_i \mid w_{<i})$, che con target degenere
  coincide con la cross-entropia, ottimizzata per discesa del gradiente
  stocastica.
```
`````

I cinque strumenti del capitolo servono a un modello linguistico come a ogni
altro modello. Sono una lista di numeri con cui rappresentare qualunque dato, un
modo per capire in quale direzione conviene migliorare, un modo per dire
quanto siamo sicuri dei risultati, un modo per misurare l'errore con un numero
solo, e l'avvertenza che a calcolare è una macchina capace di scrivere soltanto
poche cifre per volta. Nel {doc}`capitolo sul machine learning
</MachineLearning/overview>` gli stessi strumenti si applicano a un problema
reale: i primi quattro sono in uso fin dalla prima sezione, mentre l'ultimo di
solito resta sullo sfondo, e si fa notare quando un calcolo restituisce `NaN`.
