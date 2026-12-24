---
titolo_ricerca: "Classificazione del testo: Naive Bayes e logistica"
descrizione: "Come si assegna un'etichetta a un testo: Naive Bayes, regressione
  logistica, modelli generativi e discriminativi, un esempio in PyTorch e la
  valutazione."
---
# Insegnare a giudicare: classificare il testo

Tra il 1787 e il 1788 i giornali di New York pubblicano ottantacinque saggi
firmati con lo pseudonimo *Publius*. Sono i **Federalist Papers**, la campagna
di stampa con cui si voleva convincere lo Stato di New York a ratificare la
Costituzione americana. Dietro lo pseudonimo c'erano tre autori, Alexander
Hamilton, James Madison e John Jay, ma per dodici di quei saggi l'attribuzione
restò contesa per un secolo e mezzo. Hamilton, morto in duello nel 1804, aveva
lasciato un elenco dei "suoi" saggi, ma anche Madison li rivendicava, e gli
storici non riuscivano a stabilire chi avesse ragione.

Nei primi anni Sessanta due statistici, Frederick Mosteller e David Wallace,
affrontarono la questione in un modo nuovo. Ignorarono del tutto le idee
politiche e contarono le **parole funzione** (*function words*), come
articoli, preposizioni e congiunzioni: le parole "invisibili" che ognuno usa a
modo suo senza accorgersene. Scoprirono, per esempio, che Hamilton scriveva
*upon* più di tre volte ogni mille parole, Madison meno di una. Sfruttarono
poi un indizio che gli storici avevano già notato: Hamilton preferiva *while*,
Madison *whilst*. Infine applicarono a questi conteggi la regola di Bayes, e i
dodici saggi contesi risultarono tutti di Madison: un verdetto che oggi gli
storici condividono {cite}`mosteller1964inference`.

Così Mosteller e Wallace risolsero un problema da archivisti trasformandolo in
un problema di **classificazione di testi** (*text classification*): assegnare
a ogni documento un'etichetta, "Hamilton" o "Madison", sulla base delle parole
che contiene. Lo strumento matematico era un teorema del Settecento, la regola
di Bayes, applicato con più pazienza che potenza di calcolo. Costruiamo ora
quel tipo di giudice automatico con i mezzi di oggi.

## Dare un'etichetta a un testo

La classificazione è il compito più diffuso dell'NLP, e si presenta in molte
forme. Un'email è spam o no? Una recensione è positiva o negativa? In che
lingua è scritto un tweet? Un messaggio va allo sportello "reclami" o a quello
"fatturazione"? Chi ha scritto un certo saggio? La struttura è sempre la
stessa: in ingresso c'è un documento, in uscita una scelta fra poche etichette
fissate in anticipo.

Per rappresentare un documento c'è già tutto ciò che serve. Nella
{doc}`sezione sulla rappresentazione del testo
</NaturalLanguageProcessing/rappresentare-testo>` abbiamo visto come
trasformarlo in un vettore di numeri: il *bag-of-words*, che conta le parole,
oppure la sua variante pesata, TF-IDF, entrambi costruiti sui token prodotti
dalla tokenizzazione. Mancano i modelli che, ricevuto quel vettore, scelgono
l'etichetta, e ne vediamo due. Il primo, Naive Bayes, discende direttamente dal
metodo di Mosteller e Wallace; il secondo è la regressione logistica, già
incontrata nella {doc}`sezione sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>` e ora applicata al testo. Il
confronto fra i due mette in luce una distinzione che attraversa tutto il
machine learning.

## Naive Bayes: la regola di Bayes con un'ipotesi ingenua

Nel linguaggio tecnico le etichette si chiamano *classi*. Naive Bayes assegna
a un documento la classe più probabile, e per trovarla applica la regola di
Bayes con un'ipotesi semplificatrice. Nessuna parola, da sola, decide che
un'email è spam: ciascuna *sposta* un po’ la probabilità a favore o contro.

```{figure} ../figures/naive-bayes-filtro-antispam.svg
:name: fig-naive-bayes-spam
:alt: "Le parole di una email, ciascuna con il proprio peso a favore o contro l'ipotesi di spam, confluiscono in un blocco centrale che applica il teorema di Bayes; dal blocco esce un'unica probabilità che il messaggio sia spam."
:width: 92%

Nessun indizio decide da solo. Ogni parola porta il proprio piccolo peso al
calcolo, e il verdetto è la probabilità che ne risulta.
```

La {numref}`fig-naive-bayes-spam` mostra anche in che cosa consiste
l'ingenuità del metodo: le frecce entrano nel calcolo ciascuna per conto suo,
senza mai incontrarsi. È questo il senso dell'aggettivo *naive*, "ingenuo":
[ogni parola vota come se le altre non esistessero]{.pt-matita}. Se ad esempio
«offerta» e «gratis» compaiono quasi sempre insieme, il modello le conta come
due indizi indipendenti, e così lo stesso sospetto vota due volte. Alla fine
il modello combina tutti gli indizi e sceglie l'etichetta con il punteggio più
alto.

A questa ipotesi se ne aggiunge un'altra, quella del sacchetto di parole. Il
modello riceve il documento come un sacchetto e conta quali parole contiene,
ma non sa in che ordine comparivano: per lui «Il gatto nero salta sul muro» e
«Il muro nero salta sul gatto» sono lo stesso identico messaggio. Questa
seconda ipotesi non riguarda soltanto Naive Bayes: vale per qualunque modello
che legga un sacchetto di parole, ingenuo o no. Per decidere se una recensione
è entusiasta si può fare a meno dell'ordine, ma per altri compiti no, ed è per
questo che l'NLP non si ferma ai sacchetti di parole.

`````{tab} Elementare

Sul tavolo c'è un piccolo archivio di dieci email già lette, divise in due
pile: quattro sono spam, sei sono legittime. Ne arriva una nuova che contiene
le parole «gratis» e «offerta», e devi decidere su quale pila metterla.

L'archivio, però, risponde soltanto alla domanda rovesciata: dice quanto spesso
una parola compare in ciascuna pila. Nella pila delle spam «gratis» compare in
3 email su 4 e «offerta» in 2 su 4; fra le legittime, ciascuna delle due
parole compare in una email su sei.

A te serve il contrario: quanto è probabile che sia spam un'email che contiene
«gratis» e «offerta»? La domanda si rovescia con la regola di Bayes, il
teorema del Settecento che ha risolto il caso dei Federalist Papers. Alla
regola basta un dato in più: quanto sono frequenti le spam in generale
(qui 4 su 10).

Ogni pila raccoglie allora i suoi voti e li moltiplica. Due monete mostrano
perché si moltiplica e non si somma: lanciate insieme, danno entrambe testa
una volta su quattro, cioè una su due *per* una su due, mentre sommando si
otterrebbe la certezza, che è assurda. Quando due cose devono capitare
insieme e l'una non influisce sull'altra, come le due monete, le loro
probabilità si moltiplicano. Qui le due cose sono «gratis» e «offerta», e i
due prodotti sono questi:

- pila delle spam: la quota di spam nell'archivio, moltiplicata per la
  frequenza di «gratis» fra le spam e per quella di «offerta»,
  $0{,}4 \times 0{,}75 \times 0{,}5 = 0{,}15$;
- pila delle legittime: 0,6 per 1/6 per 1/6, circa 0,017.

Vince la prima pila, e con largo margine. Il secondo prodotto, 0,017, è un
valore arrotondato: come frazione vale un sessantesimo, e 0,15 è esattamente
nove volte tanto.

I due punteggi diventano probabilità solo quando li si divide per il loro
totale, come i voti di un'elezione a due candidati:
$0{,}15 \div (0{,}15 + 0{,}017) = 0{,}90$, cioè il 90 per cento di probabilità
che l'email sia spam. Il metodo è ingenuo proprio nella moltiplicazione:
«gratis» e «offerta» compaiono di solito insieme, eppure il prodotto le fa
votare come se fossero estranee.

Una parola della nuova email che nella pila delle spam non compare mai ha lì
frequenza zero, e uno zero nella moltiplicazione azzera l'intera pila per
colpa di una sola parola.

Per evitarlo si regala un conteggio a tutte le parole, così che nessuna resti
a zero. Il regalo, però, va bilanciato: chi aggiunge 1 sopra la linea di
frazione deve aggiungere sotto tanti regali quanti ne ha distribuiti. Quando
si contano le email, una parola in un'email può esserci o non esserci, quindi
i regali sono due, uno per «c'è» e uno per «non c'è». Così «premio», mai vista
fra le 4 spam, passa da 0 su 4 a (0 + 1) su (4 + 2), cioè un sesto, e «gratis»
da 3 su 4 a 4 su 6. È la **regola del +1 di Laplace**.

Un'email vera ha molte più parole, anche trecento, e trecento frazioni
moltiplicate una dopo l'altra danno un numero con centinaia di zeri dopo la
virgola. Sotto una certa soglia il computer non riesce più a rappresentarlo e
lo arrotonda a zero: allora le due pile valgono entrambe zero, e non vince
nessuna.

La soluzione è smettere di scrivere le frazioni e annotare soltanto quanti zeri
hanno: una su mille ne ha tre, una su cento ne ha due, e il loro prodotto, una
su centomila, ne ha tanti quanti la somma, tre più due. Le moltiplicazioni
diventano così addizioni, i numeri restano di dimensione normale, e vince la
stessa pila di prima, perché la pila con meno zeri era anche quella con il
punteggio più grande. Contare gli zeri è, in forma elementare, ciò che fa il
*logaritmo*.

Sul tavolo hai contato *in quante email* compare una parola (3 spam su 4). Si
può anche contare quante volte la parola compare in tutto, rispetto al totale
delle parole della pila: è il modo più diffuso, quello adottato da
`scikit-learn`. L'idea resta la stessa, mentre i valori delle frazioni
cambiano.

`````

`````{tab} Superiore

Siano $d = (w_1, \dots, w_n)$ un documento e $\mathcal{C}$ un insieme di
classi. Cerchiamo la classe più probabile dato il documento, e a questo scopo
la regola di Bayes inverte il condizionamento:

$$
P(c \mid d) = \frac{P(d \mid c)\, P(c)}{P(d)},
$$

dove $P(c)$ è la probabilità *a priori* della classe e $P(d \mid c)$ è la
verosimiglianza del documento data la classe; il denominatore $P(d)$ è lo
stesso per tutte le classi, e nell'argmax si può ignorare. Naive Bayes
aggiunge due ipotesi semplificatrici: il documento è un *bag-of-words*, di cui
contano le parole presenti e la loro frequenza ma non la posizione, e le parole
sono condizionatamente indipendenti data la classe. Ne segue che la
verosimiglianza si fattorizza in un prodotto, e la decisione diventa

$$
\hat{c} = \arg\max_{c \,\in\, \mathcal{C}} \; P(c) \prod_{i=1}^{n} P(w_i \mid c),
$$

dove $\hat{c}$ è la classe predetta e $P(w_i \mid c)$ è la probabilità della
parola $w_i$ nei documenti di classe $c$. Le stime di massima verosimiglianza
di queste probabilità sono semplici frequenze relative:

$$
P(w \mid c) = \frac{\mathrm{conta}(w, c)}{\sum_{w' \in V} \mathrm{conta}(w', c)},
$$

dove $\mathrm{conta}(w, c)$ è il numero di occorrenze di $w$ nei documenti di
addestramento di classe $c$ e $V$ è il vocabolario. Una parola mai vista in una
classe avrebbe probabilità zero e azzererebbe l'intero prodotto; lo
**smoothing add-1 di Laplace** evita il problema sommando 1 a ogni conteggio,

$$
P(w \mid c) = \frac{\mathrm{conta}(w, c) + 1}{\sum_{w' \in V} \mathrm{conta}(w', c) + |V|},
$$

un'idea che ritorna, identica, nei modelli n-gram.

Resta un accorgimento numerico. Un prodotto di centinaia di probabilità molto
piccole va in *underflow*, e per questo in pratica si lavora nello spazio dei
logaritmi, massimizzando $\log P(c) + \sum_i \log P(w_i \mid c)$: il prodotto
diventa una somma, e l'argmax non cambia, perché il logaritmo è strettamente
crescente.

La stima di $P(w \mid c)$ per frequenze relative corrisponde a una sola delle
due varianti principali del modello. Dividendo le occorrenze di $w$ per il
totale dei token della classe si ottiene il Naive Bayes multinomiale
(`MultinomialNB`), adatto quando conta *quante volte* una parola compare.
Esiste anche la **variante di Bernoulli**, in cui $P(w \mid c)$ è la frazione
di documenti della classe che contengono $w$, e ogni parola del vocabolario
porta un contributo anche quando è assente. Stimare, ad esempio, che «gratis»
compaia in 3 spam su 4 vuol dire usare la variante di Bernoulli; la variante
multinomiale conterebbe invece le occorrenze di «gratis» sul totale dei token
delle spam. I due sono dunque modelli diversi, e i valori dell'uno non si
ottengono applicando la formula dell'altro.

La variante di Bernoulli, che in `scikit-learn` si chiama `BernoulliNB`, è
preferibile quando interessa la presenza di una parola e non il numero delle
sue occorrenze, come nei testi molto corti o con vocabolari piccoli. Cambia
anche lo smoothing: si aggiunge 1 al numero dei documenti che contengono la
parola e 1 al numero di quelli che non la contengono, e la stima diventa
$P(w \mid c) = (\mathrm{doc}(w, c) + 1)/(m_c + 2)$, dove $\mathrm{doc}(w, c)$
è il numero di documenti di classe $c$ che contengono $w$ e $m_c$ è il numero
di documenti della classe.

Nel confronto di McCallum e Nigam {cite}`mccallum1998comparison`, il modello di
Bernoulli è a volte più efficace con vocabolari piccoli, mentre con vocabolari
grandi prevale quasi sempre il multinomiale, che riduce l'errore in media del
27% in termini relativi.

`````

Dal punto di vista linguistico l'ipotesi di indipendenza è falsa, perché le
parole di un testo dipendono l'una dall'altra. Eppure Naive Bayes funziona
bene, e la ragione è nota: per classificare basta che la classe giusta abbia il
punteggio più alto, non che le probabilità siano esatte, e la distorsione
dovuta alle dipendenze può colpire le classi in modo simile senza cambiare la
decisione {cite}`domingos1997optimality`. Le probabilità che il modello
produce, però, sono troppo estreme. Sul piano pratico, Naive Bayes si addestra
con un solo passaggio sui dati, perché basta contare, funziona anche con pochi
esempi etichettati, e per decenni è stato il cuore dei filtri antispam reali.

## Alla prova: il sentiment delle recensioni

L'applicazione su cui si mettono alla prova più spesso i classificatori di
testo è la **sentiment analysis**, che consiste nel decidere se un testo
esprime un giudizio positivo o negativo.

```{figure} ../figures/sentiment-analysis-python.svg
:name: fig-pipeline-sentiment
:alt: "Catena di tre stadi in fila, più l'esito. Il testo grezzo di una recensione stroncatoria diventa un vettore di pesi TF-IDF, in cui le parole distintive pesano molto e quelle comuni quasi nulla; il vettore passa a una regressione logistica, che somma i pesi e li confronta con una soglia; in uscita, di due etichette possibili, si accende «negativo»."
:width: 96%

La catena, dal testo alla polarità (positiva o negativa). Ogni stadio è
sostituibile: cambiare tokenizzatore o classificatore non cambia la forma della
pipeline.
```

Gli stadi della catena nella {numref}`fig-pipeline-sentiment` sono
intercambiabili: si può sostituirne uno solo lasciando fissi gli altri, e
confrontare così sullo stesso compito metodi molto lontani fra loro, dai
conteggi di parole dei primi studi, nel 2002, ai modelli di oggi.

Lo studio che aprì questo filone di ricerca è del 2002, firmato da Bo Pang,
Lillian Lee e Shivakumar Vaithyanathan {cite}`pang2002thumbs`. Gli autori
presero 1.400 recensioni di film, 700 entusiaste e 700 stroncature, e su queste
misero alla prova tre classificatori diversi: Naive Bayes; un modello a massima
entropia, che è la {doc}`regressione logistica
</MachineLearning/apprendimento-supervisionato>` sotto un altro nome; e le
*support vector machine*, che cercano il confine più largo possibile fra due
gruppi di esempi e hanno una {doc}`sezione tutta loro </MachineLearning/svm>`
nel capitolo sul machine learning.

Due risultati di quello studio sono ancora istruttivi. Il primo è che tutti e
tre i modelli, addestrati direttamente sugli esempi, raggiungevano circa l’80
per cento di risposte esatte, e superavano nettamente il metodo tradizionale,
basato su liste di parole positive e negative compilate a mano (i lessici di
sentiment). Il secondo è che [giudicare il tono di un testo si rivelò più
difficile che riconoscerne l'argomento]{.pt-matita}: l'argomento sta nelle
parole, mentre il giudizio si nasconde nei giri di frase, che i semplici
conteggi non colgono.

Con `scikit-learn` il classificatore si scrive in poche righe. Costruiamo un
piccolo corpus di recensioni in italiano:

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

recensioni = [
    "un capolavoro, attori straordinari e regia impeccabile",
    "film splendido, mi ha emozionato dall'inizio alla fine",
    "divertente e intelligente, lo rivedrei subito",
    "una storia che sorprende, fotografia bellissima",
    "che noia, due ore interminabili e senza idee",
    "recitazione pessima e trama piena di buchi",
    "una delusione totale, soldi buttati",
    "banale e prevedibile, mi sono addormentato",
]
etichette = [1, 1, 1, 1, 0, 0, 0, 0]  # 1 = positiva, 0 = negativa

# CountVectorizer = bag-of-words; alpha=1.0 è lo smoothing di Laplace
modello = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
modello.fit(recensioni, etichette)

nuove = ["una regia splendida e attori bravissimi",
         "prevedibile e senza emozioni, che delusione"]
print(modello.predict(nuove))                  # la classe di ciascuna
print(modello.predict_proba(nuove).round(3))   # righe: recensioni;
                                               # colonne: classe 0, classe 1
```

```text
[1 0]
[[0.221 0.779]
 [0.905 0.095]]
```

Le probabilità si leggono per riga, perché ogni riga corrisponde a una
recensione e ogni colonna a una classe. La prima recensione è positiva al 77,9
per cento, la seconda negativa al 90,5. Otto esempi sono pochi per qualunque
conclusione seria, ma il meccanismo è già tutto qui: i conteggi entrano, la
regola di Bayes li combina, e ne esce il verdetto. Al posto di
`CountVectorizer` si può usare il `TfidfVectorizer` già visto nella sezione
sulla rappresentazione del testo.

## La regressione logistica: un peso per parola

Naive Bayes conta le parole separatamente per ciascuna classe e lascia alla
regola di Bayes il compito di combinare i conteggi. Esiste un'alternativa più
diretta, la regressione logistica: [imparare, per ogni parola, un peso che dica
quanto spinge verso una classe o verso l'altra, e sommare le
spinte]{.pt-matita}.

`````{tab} Elementare

Una bilancia ha due piatti, uno "positivo" e uno "negativo", e ogni parola
della recensione appoggia un pesetto su uno dei due. Nessuno sceglie i pesetti
a mano: il modello li impara dagli esempi etichettati, correggendoli un po’
alla volta finché i suoi verdetti non concordano con le etichette. Dopo
l'addestramento si potrebbero trovare questi pesetti: «splendido» +2,0,
«sorprende» +1,5, «noia» −2,2, «delusione» −2,5. La frase «un film splendido,
che sorprende» totalizza allora $2{,}0 + 1{,}5 = 3{,}5$ sul piatto positivo.

La bilancia non parte sempre in equilibrio. Su un piatto c'è un pesetto fisso,
appoggiato prima ancora di leggere la recensione, e anche questo il modello lo
impara dagli esempi. Se nell'archivio le stroncature fossero il doppio delle
recensioni entusiaste, di solito l'ago partirebbe già inclinato verso il
negativo, e le parole dovrebbero spingere più forte per raddrizzarlo.
Nell'esempio supponiamo che il pesetto fisso sia zero: il totale è allora la
somma dei soli pesetti delle parole, il $3{,}5$ di prima.

Una regola, inoltre, tiene i pesetti moderati, e serve soprattutto contro le
parole rare. Senza questa regola, una parola comparsa in una sola recensione
entusiasta prenderebbe un pesetto enorme, e da quel momento basterebbe da sola
a decidere il verdetto, sulla base di un unico caso. La regola impedisce al
suo pesetto di crescere troppo, a meno che non siano molti esempi a
richiederlo.

Resta da trasformare in una probabilità il totale dei pesetti, il 3,5
dell'esempio. Lo fa sempre la stessa funzione, la sigmoide (la curva a S del
capitolo sul machine learning): al punteggio zero assegna esattamente la metà,
cioè 0,5, porta i punteggi positivi verso 1 e quelli negativi verso 0, senza
mai raggiungere né l'uno né l'altro. Con un punteggio di 3,5 la sigmoide
assegna circa 0,97, una probabilità molto alta ma non la certezza. Il valore
0,97 non è stimato a occhio: la sigmoide ha una formula precisa,
$1/(1 + e^{-z})$, che con $z = 3{,}5$ dà $0{,}9707$.

Quando le etichette possibili sono più di due (lo sportello giusto fra
reclami, fatturazione e informazioni), al posto della sigmoide si usa una sua
versione più generale, la softmax: si calcola un punteggio per ogni etichetta,
e la softmax trasforma i punteggi in probabilità la cui somma è uno.

Sui piatti, infine, possono salire anche pesetti che non vengono da una
singola parola. Si possono aggiungere la lunghezza della recensione, il numero
dei suoi punti esclamativi, le coppie di parole vicine che ricorrono, il numero
di parole che compaiono in una lista di parole positive e negative preparata in
anticipo. La bilancia non ha bisogno di sapere che cosa misuri un pesetto:
guarda gli esempi e impara quanto deve valere.

`````

`````{tab} Superiore

Il documento è rappresentato da un vettore $\mathbf{x} \in \mathbb{R}^{|V|}$
di conteggi o di pesi TF-IDF. Il modello calcola un punteggio lineare e lo
trasforma con la sigmoide:

$$
z = \mathbf{w}^\top \mathbf{x} + b,
\qquad
\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}} = P(y = 1 \mid \mathbf{x}),
$$

dove $\mathbf{w} \in \mathbb{R}^{|V|}$ è il vettore dei pesi, uno per parola
(il segno dice la direzione dell'indizio, il modulo la sua forza), $b$ è il
bias, e $z$ e $\hat{y}$ sono due scalari, il punteggio e la probabilità della
classe positiva. È la stessa formula del {doc}`percettrone
</RetiNeurali/percettrone>`, scritta con la stessa notazione: minuscolo
grassetto per i vettori. Per $K$ classi i pesi diventano una matrice
$\mathbf{W} \in \mathbb{R}^{K \times |V|}$, la sigmoide lascia il posto alla
softmax e si ha
$\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}\mathbf{x} + \mathbf{b})$,
dove $\hat{\mathbf{y}} \in \mathbb{R}^{K}$ è il vettore delle probabilità. Nel
caso a due classi i parametri si stimano minimizzando la cross-entropia media,
a cui si aggiunge un termine di regolarizzazione $L^2$:

$$
\mathcal{L}(\mathbf{w}, b) = -\frac{1}{m}\sum_{i=1}^{m}
\Bigl[y_i \log\hat{y}_i + (1 - y_i)\log(1 - \hat{y}_i)\Bigr]
+ \lambda\,\lVert\mathbf{w}\rVert_2^2 ,
$$

dove $m$ è il numero di documenti di addestramento, $y_i \in \{0, 1\}$
l'etichetta del documento $i$, $\hat{y}_i$ la probabilità che il modello gli
assegna e $\lambda \ge 0$ il coefficiente di regolarizzazione. In
`scikit-learn` il parametro da impostare è `alpha` di `LogisticRegression`, che
con questa scrittura vale $2m\lambda$, perché la libreria divide per $m$ anche
la penalità, oltre alla somma delle perdite, e mette un $\tfrac12$ davanti alla
norma (fino alla versione 1.9 si impostava il suo inverso, `C`). La funzione
$\mathcal{L}$ è convessa, quindi la discesa non resta intrappolata in minimi
locali; non ha però una soluzione in forma chiusa, e per minimizzarla si usano
metodi iterativi (la discesa del gradiente, o L-BFGS in `scikit-learn`).

Senza regolarizzazione, su dati linearmente separabili il minimo non esiste:
la perdita continua a scendere mentre i pesi crescono senza limite, ed è ciò
che accade con una parola rara che compare in una sola recensione. Con
$\lambda > 0$ i pesi restano finiti.

Un vantaggio pratico è che le feature non devono essere soltanto parole. Alle
parole si possono affiancare le coppie di parole adiacenti (i *bigrammi*), la
lunghezza del documento, il numero di punti esclamativi, i conteggi ricavati
da un lessico di sentiment: il modello impara il peso di ciascuna feature,
qualunque cosa misuri.

Se al posto dei conteggi si usano feature dense, si ottiene il classificatore
di fastText {cite}`joulin2017bag`. Il documento è rappresentato dalla media
degli embedding delle sue parole e dei suoi bigrammi, e i bigrammi sono
assegnati tramite hashing a un numero fisso di righe. Alla media si applica la
stessa regressione logistica multinomiale, con una softmax gerarchica quando
le classi sono migliaia. Poiché si tratta di un solo strato lineare, il modello
si addestra su CPU in pochi minuti, e gli autori lo propongono come linea di
base da battere prima di ricorrere a una rete profonda.

`````

## Generativo contro discriminativo

Naive Bayes e la regressione logistica arrivano alla stessa forma di decisione,
una combinazione lineare dei conteggi, per due strade opposte. La differenza
fra le due strade corrisponde a una distinzione fondamentale del machine
learning: un modello *generativo* impara come sono fatti i documenti di
ciascuna classe, mentre un modello *discriminativo* impara direttamente ad
assegnare la classe a un documento dato.

`````{tab} Elementare

Due periti devono attribuire lo stesso quadro a uno di due pittori, e
procedono in modi opposti. Il primo studia *tutto* di ciascun pittore (la
tavolozza, le pennellate, i soggetti), fino a saperne quasi imitare lo stile;
davanti a un quadro nuovo si chiede quale dei due pittori, con il suo stile,
avrebbe dipinto più probabilmente proprio quel quadro. È l'approccio
generativo di Naive Bayes, che impara com'è fatto un documento tipico di ogni
classe.

Il secondo perito non sa dipingere, e non gli interessa: ha imparato soltanto
i *dettagli che distinguono* i due pittori, come una certa piega del panneggio
o un certo blu. È l'approccio discriminativo della regressione logistica, che
impara direttamente il confine fra le classi.

La differenza si vede con gli indizi che si presentano sempre in coppia. Se
«gratis» e «offerta» compaiono quasi sempre insieme, per Naive Bayes valgono
due voti pieni, e lo stesso indizio è contato due volte, mentre [la bilancia
della regressione logistica se ne accorge durante l'addestramento e divide il
peso tra le due]{.pt-matita}.

Il doppio conteggio si riconosce dal modo in cui parla il primo perito. Si
dichiara sicurissimo, «è lui, non c'è dubbio», anche se gli indizi davvero
diversi erano meno di quelli che ha contato. Il pittore che indica è di solito
ancora quello giusto, ma la sicurezza con cui lo indica è eccessiva, e questo
diventa importante quando dalla sicurezza dipende la decisione successiva:
firmare l'attribuzione o chiamare un terzo perito. In compenso il primo perito
impara anche da pochissimi quadri, mentre il secondo ha bisogno di più esempi
per capire quali dettagli contano davvero.

`````

`````{tab} Superiore

Un modello generativo stima la distribuzione congiunta
$P(d, c) = P(d \mid c)\,P(c)$ e classifica applicando la regola di Bayes; per
Naive Bayes, "generare" un documento di classe $c$ significa estrarre parole da
$P(w \mid c)$. Un modello discriminativo stima direttamente la quantità
che serve alla decisione, $P(c \mid d)$, senza mai modellare come sono fatti i
documenti. Naive Bayes e la regressione logistica formano una coppia
generativa-discriminativa in senso stretto: con due classi, nello spazio dei
logaritmi, il Naive Bayes multinomiale decide con

$$
\log\frac{P(c_1\mid d)}{P(c_0\mid d)} = \log\frac{P(c_1)}{P(c_0)}
+ \sum_{w\in V} x_w \log\frac{P(w\mid c_1)}{P(w\mid c_0)},
$$

dove $x_w$ è il conteggio di $w$ in $d$. Si noti che questa è una funzione
lineare di $\mathbf{x}$, della stessa forma $\mathbf{w}^\top\mathbf{x}+b$ della
regressione logistica (in grassetto $\mathbf{w}$ è il vettore dei pesi, in
tondo $w$ è una parola del vocabolario): il peso della parola $w$ è
$\log\frac{P(w\mid c_1)}{P(w\mid c_0)}$, e $b$ è il logaritmo del rapporto fra
le probabilità a priori. Fra i due modelli cambia il criterio con cui si
stimano i pesi: Naive Bayes li ricava per conteggio, una parola alla volta, la
regressione logistica per massima verosimiglianza condizionata, tutti insieme.

Ng e Jordan {cite}`ng2001discriminative` formalizzano questo confronto per
feature binarie (il Naive Bayes di Bernoulli) e per feature gaussiane.
L'errore asintotico del modello discriminativo non supera mai quello del
generativo, e coincide con esso quando l'ipotesi di indipendenza è vera. Il
generativo, tuttavia, può avvicinarsi al proprio asintoto con un numero di
esempi che cresce come il logaritmo del numero di feature, mentre al
discriminativo ne occorre, nel caso peggiore, un numero lineare (l'analisi è
ripresa in {doc}`Modelli generativi </MachineLearning/modelli-generativi>`).

In pratica, quando le feature sono correlate, e nel testo lo sono sempre,
Naive Bayes moltiplica indizi non indipendenti e produce probabilità mal
calibrate, schiacciate verso 0 o 1: spesso la *decisione* resta giusta, mentre
la *confidenza* non lo è. [La regressione logistica, ottimizzando i pesi
congiuntamente, ripartisce fra le feature correlate l'indizio che portano
insieme]{.pt-matita}. D'altra parte Naive Bayes ha stime a bassa varianza, che
convergono con pochi dati, e si addestra in un solo passaggio, mentre la
regressione logistica tende a prevalere quando gli esempi abbondano.

Negli esperimenti di Pang, Lee e Vaithyanathan sulle recensioni di film, la
regressione logistica (la «massima entropia» del loro articolo) e Naive Bayes
ottenevano risultati vicini, a volte migliori per l'una e a volte per l'altro.
Usando come feature la sola presenza delle parole, la regressione logistica
classificava correttamente l’80,4 per cento delle recensioni e Naive Bayes
l’81,0, mentre le SVM salivano di un paio di punti, all’82,9
{cite}`pang2002thumbs`. Su compiti lessicali, e a maggior ragione con pochi
dati, Naive Bayes resta un concorrente valido.

`````

## Il classificatore in PyTorch

In PyTorch il modello è un solo strato lineare. `nn.Linear` calcola il
punteggio $z = \mathbf{w}^\top\mathbf{x} + b$, con un peso per parola più il
*bias* $b$, la costante che sposta il punteggio. Prima di passare attraverso
la sigmoide, il punteggio si chiama *logit*.

Si tratta, in sostanza, di un singolo neurone artificiale, come il
{doc}`percettrone </RetiNeurali/percettrone>`, con due differenze: la sigmoide
al posto del gradino, e la cross-entropia al posto della regola di
aggiornamento del percettrone. Il ciclo `for` è l'addestramento: trecento
passi sugli stessi otto esempi, e a ogni passo l'ottimizzatore (Adam) sposta i
pesi di poco nella direzione che riduce la perdita. Il codice riusa il piccolo
corpus di prima, con i vettori TF-IDF in ingresso:

```python
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer

torch.manual_seed(0)   # senza seme i pesi partono a caso e i numeri cambiano

vec = TfidfVectorizer()
X = torch.tensor(vec.fit_transform(recensioni).toarray(), dtype=torch.float32)
y = torch.tensor(etichette, dtype=torch.float32).unsqueeze(1)

modello = nn.Linear(X.shape[1], 1)      # un peso per parola, più il bias
loss_fn = nn.BCEWithLogitsLoss()        # sigmoide + cross-entropia binaria
ottim = torch.optim.Adam(modello.parameters(), lr=0.05)

for epoca in range(300):
    ottim.zero_grad()
    perdita = loss_fn(modello(X), y)    # logit, non probabilità
    perdita.backward()
    ottim.step()

with torch.no_grad():
    X_nuove = torch.tensor(vec.transform(nuove).toarray(), dtype=torch.float32)
    print(torch.sigmoid(modello(X_nuove)).squeeze())  # probabilità "positiva"
```

`BCEWithLogitsLoss` riunisce in un'unica operazione la sigmoide e il calcolo
della perdita, perché eseguire i due passi separatamente su numeri molto
grandi o molto piccoli fa perdere precisione. Per questo il modello
restituisce il logit, e la sigmoide si applica soltanto quando si vogliono
leggere le probabilità. I pesi appresi, infine, si possono esaminare parola
per parola:

```python
pesi = modello.weight.detach().squeeze()
parole = vec.get_feature_names_out()
ordine = pesi.argsort().tolist()
print("più negative:", [parole[i] for i in ordine[:3]])
print("più positive:", [parole[i] for i in ordine[-3:]])
```

```text
più negative: ['ore', 'soldi', 'senza']
più positive: ['fotografia', 'sorprende', 'che']
```

Con otto recensioni, però, [la lista dice più sul corpus che sulla
lingua]{.pt-matita}. In cima finiscono parole che compaiono una volta sola, e
perfino una stopword come «che» prende un peso alto, pur comparendo una volta
per parte, in «una storia che sorprende» e in «che noia». I vettori TF-IDF
sono normalizzati, cioè riportati tutti alla stessa lunghezza, e così la
stessa parola pesa di più nella recensione che contiene meno parole: la
recensione entusiasta è la più corta delle due, e questa piccola differenza
basta a rendere positivo il peso di «che».

Su un corpus vero, dove ogni parola compare in contesti diversi, in cima e in
fondo alla lista finiscono di solito le parole che un lettore umano
sottolineerebbe. Se però il corpus è sbilanciato in un modo che non ha a che
fare con il giudizio (la fonte, il periodo, il formato dei testi), in cima
finisce la parola che rivela quello sbilanciamento. Il modello resta
trasparente, perché i suoi pesi si possono leggere, ma chi li legge non deve
scambiare per una spiegazione quella che può essere una scorciatoia offerta
dal corpus. Questa leggibilità è uno dei motivi per cui la regressione
logistica rimane un riferimento anche nell'era dei Transformer.

## Valutare un classificatore: giudicare il giudice

Per valutare un classificatore di testi si usano la matrice di confusione, la
precision, la recall e $F_1$, gli strumenti descritti in {doc}`Valutare un
modello: le metriche </MachineLearning/metriche>`. La precision risponde
alla domanda: dei casi che il sistema ha segnalato, quanti andavano davvero
segnalati? La recall risponde all'altra: dei casi che andavano segnalati,
quanti ne ha trovati il sistema? La prima misura i falsi allarmi, la
seconda le omissioni, e $F_1$ le riassume in un numero solo.

```{figure} ../figures/precision-recall-f1.svg
:name: fig-quattro-caselle
:alt: "Matrice di confusione due per due: sulle colonne la previsione del modello, sulle righe la realtà, e nelle quattro caselle i veri positivi, i falsi negativi, i falsi positivi e i veri negativi, ciascuno con il suo esempio. Sotto la matrice corre in orizzontale la formula della precision, con una freccia che scende lungo una colonna; sul fianco destro, scritta in verticale, quella della recall, con una freccia che corre lungo una riga. Le due metriche leggono la stessa matrice in due versi perpendicolari."
:width: 96%

Le stesse quattro caselle, lette in due versi perpendicolari. Dei casi
segnalati, quanti erano corretti: è la precision, e sulla matrice si legge
scendendo lungo una colonna. Di quelli da segnalare, quanti ne sono stati trovati:
è la recall, e si legge correndo lungo una riga.
```

Le due domande della {numref}`fig-quattro-caselle` vanno tenute distinte
perché di solito non si possono migliorare insieme. Il classificatore, infatti,
non risponde direttamente sì o no: calcola un punteggio, e segnala un caso
quando il punteggio supera una soglia.

Se si abbassa la soglia, il classificatore segnala più casi. La recall può
soltanto salire o restare ferma, perché le segnalazioni giuste di prima
restano tutte. La precision invece di solito scende, perché fra i nuovi casi
segnalati entrano soprattutto falsi allarmi; non sempre, però: se il caso che
entra è giusto, la precision sale. Se si alza la soglia, succede il
contrario. [Spostando la sola soglia si muovono due numeri, che tendono ad
andare in senso inverso]{.pt-matita}: per questo non ha senso chiedere quanto
sia bravo un classificatore in astratto, senza dire quale dei due errori costa
di più.

Nei testi, poi, i due errori hanno quasi sempre costi diversi. In un filtro
antispam, ad esempio, un'email legittima finita nel cestino (un falso allarme)
è molto più grave di uno spam sfuggito, e quindi conta soprattutto la
precision. In un sistema che cerca le segnalazioni di un difetto pericoloso
vale il contrario.

Quando le due misure servono riunite in un numero solo si usa $F_1$, la loro
*media armonica*, una media costruita apposta perché un valore basso non si
possa nascondere dietro un valore alto. Per calcolarla si moltiplicano le due
misure, si raddoppia il prodotto e lo si divide per la loro somma. In simboli,
indicando con $P$ la precision e con $R$ la recall (qui $P$ è un numero fra
zero e uno, non una probabilità), $F_1 = 2PR/(P+R)$.

Prendiamo una precision di $1{,}0$ e una recall di $0{,}1$, cioè un
sistema che segnala pochissimo, ma quando segnala non sbaglia mai. La media
aritmetica, quella
che si impara a scuola, darebbe un rispettabile
$(1{,}0 + 0{,}1)/2 = 0{,}55$. Con $F_1$ il prodotto è $0{,}10$,
raddoppiato diventa $0{,}20$, la somma dei due valori è $1{,}1$, e $0{,}20$
diviso $1{,}1$ dà $0{,}18$. Prevale il valore basso, ed è giusto così, perché
un sistema che trova un solo caso su dieci fra quelli da segnalare ne lascia
sfuggire nove.

Quando le etichette sono più di due (lo sportello dei reclami, quello della
fatturazione, quello delle informazioni), la sintesi si può calcolare in due
modi. La media *micro* somma le caselle di tutte le etichette e calcola
un’$F_1$ sola, che coincide con l'accuratezza quando ogni documento ha una
sola etichetta. La media *macro* calcola un’$F_1$ per ogni etichetta e
ne fa la media semplice, e così dà lo stesso peso alle etichette rare, che nei
testi sono spesso quelle che contano.

Resta infine il caso in cui l'accuratezza inganna, che nei testi è la regola
più che l'eccezione, perché le classi sono quasi sempre sbilanciate. Se solo
un'email su cento è spam, un filtro pigro che risponde sempre "legittima"
ottiene il 99% di risposte esatte senza aver fermato nulla. Scegliere la
metrica da privilegiare vuol dire stabilire che cosa significa "successo" per
quel particolare classificatore.

## Il termometro delle parole: i lessici di sentiment

Accanto ai modelli statistici resta utile uno strumento più artigianale, i
**lessici di sentiment** (*sentiment lexicons*): elenchi di parole con la loro
polarità, positiva o negativa, compilati una volta per tutte.

`````{tab} Elementare

Un lessico di sentiment è un dizionario dei giudizi, con migliaia di voci:
«splendido» +1, «pessimo» −1. Per stimare il tono di un testo basta contare:
se le parole positive sono più di quelle negative, il verdetto è positivo. Il
vantaggio è che non serve *nessun* esempio etichettato (nessun archivio
di recensioni già giudicate), e che il verdetto si spiega da solo, parola per
parola.

Le voci si possono scrivere a mano, una per una, ma per trovarne migliaia c'è
una via più rapida. Si parte da poche parole di segno evidente e si lascia che
la lingua suggerisca le altre: chi scrive
«elegante e X» quasi sempre accosta due parole dello stesso segno, chi scrive
«elegante ma X» due parole di segno opposto. Leggendo abbastanza testo si
raccolgono così migliaia di parole nuove con il loro segno, senza che nessuno
le abbia giudicate a mano.

Oggi un dizionario del genere raramente decide il verdetto da solo: il numero
di parole positive e il numero di parole negative che trova diventano due
pesetti, che salgono sulla bilancia della regressione logistica insieme a
tutti gli altri. Il dizionario dà un aiuto concreto quando le recensioni già
giudicate sono poche.

I limiti, tuttavia, sono seri. Il primo è il contesto: «imprevedibile» è un
complimento per la trama di un film e un'accusa per i freni di un'auto, ma nel
dizionario ha un solo segno. Poi c'è l'ironia: «complimenti davvero», scritto
sotto il racconto di un disastro, in un elenco di parole conta come una lode.
Infine la negazione: «non è affatto male» è un complimento, eppure contiene
soltanto parole che un elenco di quel genere classifica come negative o
neutre, a cominciare da «non» e «male». [Per come è costruito, un conteggio di
parole isolate non può cogliere quella frase]{.pt-matita}: nessuna di quelle
parole, presa da sola, è un elogio, e il senso dipende tutto da come stanno
insieme.

Un modello che legge la frase intera con il meccanismo dell'attenzione, come
quelli del capitolo sui Transformer, vede anche il «non», e in linea di
principio potrebbe interpretarla bene. Eppure, negli {doc}`esempi pratici di
quel capitolo </Transformers/esempi>`, un modello che assegna alle recensioni
da una a cinque stelle giudica proprio questa frase scontenta, sia pure di
poco, e le dà due stelle. Leggere tutta la frase è necessario per capirla, ma
non basta.

`````

`````{tab} Superiore

I lessici hanno una lunga storia: già a metà degli anni Sessanta il *General
Inquirer* di Philip Stone e colleghi {cite}`stone1966general` annotava
migliaia di parole inglesi con varie categorie, fra cui positivo e negativo.
Le voci si costruiscono a mano o in modo semi-supervisionato. Hatzivassiloglou
e McKeown {cite}`hatzivassiloglou1997predicting` sfruttano le congiunzioni fra
aggettivi: "elegante e X" lega X allo stesso orientamento di "elegante",
"elegante ma X" a quello opposto. A partire da questi legami dividono gli
aggettivi in due gruppi, e chiamano positivo il gruppo delle parole più
frequenti. Altri metodi partono da poche parole di polarità nota, i semi, e
propagano la polarità alle parole vicine nello spazio dei word embedding: è il
caso di SentProp, di William L. Hamilton e colleghi
{cite}`hamilton2016inducing`.

In un sistema moderno il lessico raramente decide da solo: i suoi conteggi
entrano come feature in una regressione logistica, accanto alle altre, e
ricevono anch'essi un peso appreso. L'aggiunta è utile soprattutto quando i
dati etichettati del dominio sono pochi. [Restano i limiti strutturali di ogni
approccio basato sul sacchetto di parole]{.pt-matita}: la polarità che
dipende dal dominio, l'ironia, che resta invisibile, e la negazione, che
modifica il segno di intere porzioni di frase e richiede modelli capaci di
elaborare sequenze ordinate anziché sacchetti di parole.

`````

Resta il limite comune a tutti i modelli a sacchetto di parole: l'ordine non si
vede. Il più semplice dei modelli che ne tengono conto, l'n-gram, è
strettamente imparentato con Naive Bayes. Per ogni classe, contando le parole,
il Naive Bayes multinomiale stima un modello di linguaggio che guarda una
parola alla volta, e l'n-gram vi aggiunge le parole che vengono prima. Anche
il +1 di Laplace ritorna, identico, nei {doc}`modelli n-gram
</NaturalLanguageProcessing/modelli-ngram>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Classificare un testo vuol dire assegnargli un'etichetta scelta fra poche
  decise in anticipo (spam o no, recensione entusiasta o stroncatura, lingua,
  autore). Nel 1964 fu risolto così il caso dei Federalist Papers, contando
  le parole «invisibili» che ognuno usa a modo suo senza accorgersene.
- Naive Bayes fa votare le parole: ogni parola porta il suo piccolo indizio, i
  voti si moltiplicano fra loro e vince l'etichetta con il punteggio più alto.
  Il metodo è ingenuo perché ogni parola vota come se le altre non
  esistessero, eppure funziona; inoltre, come ogni modello a sacchetto di
  parole, non vede l'ordine. Perché una parola mai vista non azzeri tutto, si
  regala un conteggio in più a ogni parola: è la regola del $+1$ di Laplace.
- La regressione logistica è una bilancia a due piatti: ogni parola appoggia un
  pesetto da una parte o dall'altra, il modello impara i pesetti dagli esempi
  già etichettati, e la sigmoide, la curva a S, trasforma il totale in una
  probabilità (con più di due etichette si calcola un punteggio per
  etichetta).
- Davanti ai quadri, il primo perito (Naive Bayes) studia com'è fatto un
  quadro tipico di ciascun pittore, il secondo (la regressione logistica)
  impara soltanto i dettagli che li distinguono. Il primo impara anche da
  pochissimi esempi, ma conta due volte gli indizi che compaiono sempre in
  coppia; il secondo se ne accorge e divide il peso, e vince quando gli esempi
  abbondano.
- Per valutare il classificatore servono le misure del capitolo sul machine
  learning (quante delle sue segnalazioni sono giuste, quanti dei casi da
  segnalare ha trovato), e non la semplice percentuale di risposte esatte: se
  lo spam è una email su cento, un filtro che risponde sempre «legittima»
  indovina il $99\%$ delle risposte senza aver fermato niente.
- I lessici di sentiment, dizionari di parole con il loro segno, non
  richiedono nessun esempio già giudicato, ma non vedono il contesto e la
  negazione: il controesempio da ricordare è «non è affatto male».
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Classificare un testo consiste nell'assegnargli un'etichetta fra poche
  prefissate (spam/non spam, positivo/negativo, lingua, autore): così, con la
  regola di Bayes, fu risolto già nel 1964 il caso dei Federalist Papers,
  contando le parole funzione.
- Naive Bayes sceglie la classe che massimizza
  $P(c)\prod_i P(w_i \mid c)$: tratta le parole come indizi indipendenti
  (un'ipotesi falsa, ma alla decisione basta che la classe giusta resti in
  testa, mentre le probabilità escono troppo estreme) e il documento come un
  sacchetto di parole, che è un'ipotesi distinta. Lo smoothing add-1 di
  Laplace evita gli zeri, e in pratica si calcola tutto nello spazio dei
  logaritmi.
- La regressione logistica impara un peso per parola e applica la sigmoide
  alla somma pesata (la softmax, con più classi): è la formulazione del
  capitolo sul machine learning, applicata ai vettori bag-of-words o TF-IDF.
- Generativo e discriminativo: Naive Bayes modella $P(d \mid c)\,P(c)$, la
  regressione logistica direttamente $P(c \mid d)$. Il primo impara da pochi
  dati ma conta due volte gli indizi correlati; la seconda ripartisce i pesi e
  prevale quando gli esempi abbondano.
- La valutazione usa precision, recall e $F_1$ (la loro media armonica), le
  misure del capitolo sul machine learning: con classi sbilanciate, come lo
  spam che è raro, l'accuratezza inganna, e con più classi la media macro dà
  alle classi rare lo stesso peso delle altre.
- I lessici di sentiment funzionano senza dati etichettati, ma ignorano il
  contesto e la negazione: il controesempio da ricordare è «non è affatto
  male».
```
`````
