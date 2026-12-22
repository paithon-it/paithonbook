---
titolo_ricerca: "Embedding: rappresentare il testo in numeri"
descrizione: "Come si trasforma un testo in numeri: tokenizzazione, one-hot,
  bag-of-words e TF-IDF, word embedding, fastText ed embedding di frase."
---
# Rappresentare il testo: dai token agli embedding

Per un computer un testo è già una sequenza di numeri: sono i punti di codice
dei caratteri, descritti nella {doc}`cassetta degli attrezzi
</NaturalLanguageProcessing/strumenti-classici>`. Quei numeri, però, non si
prestano a un'aritmetica sensata: il codice della *g*, ad esempio, viene prima
di quello della *h*, e questo non dice niente sul rapporto fra *gatto* e
*gallo*. Prima di costruire un traduttore automatico o un assistente
conversazionale serve dunque una *rappresentazione* del testo. Una
rappresentazione è un modo di trasformare una frase come *"Il gatto nero salta
sul muro"* in numeri che una rete neurale possa sommare, moltiplicare e
confrontare, e per i quali questi calcoli abbiano un significato. Gran parte
della storia dell'NLP è la ricerca di rappresentazioni sempre più ricche: il
percorso va dalla più semplice, che conta le parole una per una, fino agli
embedding.

## Spezzare il testo: la tokenizzazione

Il primo passo è sempre lo stesso: dividere il flusso di caratteri in unità
discrete, cioè in pezzi separati che si possono contare, chiamati token. Come
si scelgano i punti di divisione è l'argomento di {doc}`Come si spezza il testo
</NaturalLanguageProcessing/tokenizzatori>`; per ora basta sapere che, una
volta diviso il testo, a ciascun pezzo si potrà assegnare un numero.

`````{tab} Elementare

Tokenizzare vuol dire dividere la frase in pezzi. Il modo più intuitivo è
spezzarla a ogni spazio: così *"Il gatto nero salta sul muro"* diventa la lista
`["Il", "gatto", "nero", "salta", "sul", "muro"]`, fatta di sei token per sei
parole.

L'elenco di tutti i pezzi che il sistema conosce si chiama **vocabolario**. Il
vocabolario è come una scatola di mattoncini: si può rappresentare solo ciò
che si riesce a comporre con i pezzi che la scatola contiene.

[Riempire la scatola di parole intere non funziona]{.pt-matita}, perché le
parole di una lingua non si esauriscono mai: la scatola diventa enorme e resta
comunque incompleta, e davanti alla prima parola che manca il sistema resta
muto.

Per questo il numero dei posti nella scatola si stabilisce in partenza,
qualche decina di migliaia, e i posti si riempiono in questo modo. All'inizio
si mette una lettera in ogni posto: con le sole lettere si può scrivere
qualunque parola, anche se servono molti pezzi. Poi si esamina una grande
quantità di testo e si cerca la coppia di pezzi vicini che compare più spesso.
Se `i` e `z` si trovano uno accanto all'altro moltissime volte, conviene unirli
e tenere `iz` come un pezzo unico: occupa un solo posto nella scatola, e in
ogni parola che lo contiene fa risparmiare un pezzo. L'unione si ripete finché
i posti non sono tutti occupati. (Sulla coppia da unire i sistemi non sono
d'accordo: alcuni scelgono la più frequente, altri quella che rende il testo
più facile da indovinare pezzo per pezzo.)

Alla fine nella scatola convivono pezzi di ogni lunghezza. Le parole molto
comuni, come *il* e *sul*, vi stanno intere. La parola *tokenizzazione*
è rara e non ha un posto suo, quindi si scrive con alcuni pezzi più
corti, che compaiono spesso in altre parole. Anche una parola mai incontrata,
come un cognome o una sigla, si può scrivere, nel caso peggiore lettera per
lettera, purché quelle lettere fossero presenti nel testo con cui la scatola è
stata riempita. La condizione sembra scontata, ma smette di esserlo quando
arriva un alfabeto che in quel testo non compariva, come il greco o il coreano:
al posto della parola il sistema mette un segnaposto privo di significato. Come
si è superato anche questo limite, scendendo sotto il livello della lettera, lo
racconta la {doc}`sezione sui byte </NaturalLanguageProcessing/oltre-il-bpe>`.

`````

`````{tab} Superiore

Definiamo il **vocabolario** $V$ come l'insieme dei token noti al sistema. La
tokenizzazione è una funzione che associa a una stringa la sequenza dei suoi
token $\in V$. [La segmentazione sugli spazi bianchi presenta due problemi: il
vocabolario diventa enorme, e restano comunque parole fuori
vocabolario]{.pt-matita} (*out-of-vocabulary*).

Per questo i sistemi moderni usano tokenizzatori a sotto-parole (*subword*). Il
*Byte Pair Encoding* riprende l'algoritmo introdotto da Philip Gage
{cite}`gage1994new`, che Sennrich e colleghi hanno adattato all'elaborazione
del testo {cite}`sennrich2016neural`: parte dai singoli caratteri e, a ogni
iterazione, fonde la coppia di simboli più frequente. *WordPiece*
{cite}`schuster2012japanese` segue una strategia analoga, ma sceglie la coppia
che rende massima la verosimiglianza del corpus; secondo la ricostruzione più
diffusa, questo criterio premia le coppie che stanno insieme più spesso di
quanto farebbero per caso, invece di quelle semplicemente frequenti. In
entrambi i casi il processo si arresta quando il
vocabolario raggiunge una cardinalità fissata, che va da circa $30\,000$ token
in BERT a qualche centinaio di migliaia nei modelli recenti e multilingue.
Resta così rappresentabile ogni stringa composta di simboli visti durante
l'addestramento, anche se la stringa nel suo insieme è nuova; la copertura
diventa totale solo scendendo al livello del singolo byte.

`````

## Ogni parola un interruttore: il one-hot encoding

Una volta ottenuti i token, bisogna rappresentarli con dei numeri. L'idea più
diretta è numerarli in sequenza: *gatto* è 1, *cane* è 2, *mercoledì* è 3.
Questa codifica occupa pochissimo spazio, ma non funziona; la
{numref}`fig-one-hot` ne mostra il motivo su un esempio più semplice del testo,
una colonna di dati con tre città.

```{figure} ../figures/one-hot-label-encoding.svg
:name: fig-one-hot
:alt: "La stessa colonna di dati, quattro righe e tre città (Milano, Roma, Napoli, Roma), codificata in due modi. Con l'ordinal encoding diventa una sola colonna di interi, 0, 2, 1, 2, che però introduce un ordine e delle distanze fra le città che non ne hanno. Con il one-hot diventa una colonna per città, riempita di zeri e con un solo uno per riga: tutte le città restano equidistanti."
:width: 96%

Due codifiche con due significati impliciti diversi. La numerazione in sequenza
(la codifica detta *ordinal*) afferma che Milano viene prima di Napoli e che
Roma dista da Milano il doppio di Napoli, cose che nessuno intendeva dire. La
codifica con una casella per città, tutte a zero tranne una, non afferma niente
di tutto questo, e in ciò sta il suo pregio.
```

Con le parole succede lo stesso. Se *gatto* = 1 e *mercoledì* = 3, un modello
che tratta l'indice come una quantità (un modello lineare, una rete
neurale) ne ricava un ordine e delle distanze che fra le parole del vocabolario
non esistono: *mercoledì* risulterebbe «il triplo» di *gatto*.

La codifica **one-hot** («uno solo acceso») evita il problema. Assegna a
ogni parola un vettore con una componente per ogni voce del vocabolario, che
vale 1 nella posizione della parola e 0 in tutte le altre. Una parola sola
richiede così decine di migliaia di numeri, ma la
codifica non introduce relazioni che non esistono.

`````{tab} Elementare

Davanti a te c'è una pulsantiera lunghissima, con un interruttore per ogni
parola del vocabolario. Per rappresentare *gatto* accendi il suo interruttore e
lasci spenti tutti gli altri.

Ora scrivi $1$ per «acceso» e $0$ per «spento», e leggi la pulsantiera da
sinistra a destra: ottieni una lunga fila di numeri, `0 0 1 0 0 ... 0`. Una
fila di numeri letti in un ordine preciso si chiama vettore, e il termine non
indica nient'altro. Il vettore di *gatto* è lungo quanto
il vocabolario, e contiene solo zeri, tranne un singolo $1$.

Questa codifica funziona, ma spreca moltissimo spazio e, soprattutto, ignora il
significato: per lei *gatto* e *felino* sono lontani esattamente quanto *gatto*
e *mercoledì*. [Ogni parola resta isolata dalle altre, e fra due parole non può
esserci nessuna somiglianza]{.pt-matita}.

`````

`````{tab} Superiore

Alla $i$-esima parola del vocabolario si associa il vettore della base canonica
$\mathbf{e}_i \in \mathbb{R}^{|V|}$, che ha tutte le componenti nulle tranne un
$1$ in posizione $i$. Due parole distinte, $i \neq j$, corrispondono a vettori
ortogonali,

$$
\mathbf{e}_i^\top \mathbf{e}_j = 0 ,
\qquad
\lVert \mathbf{e}_i - \mathbf{e}_j \rVert_2 = \sqrt{2} ,
$$

cioè il prodotto scalare è nullo e la distanza è la stessa per *qualsiasi*
coppia di parole. In altri termini, [la geometria di questa rappresentazione
non contiene alcuna informazione semantica]{.pt-matita}. In più, con un
vocabolario di parole intere, $|V|$ è dell'ordine di $10^5$–$10^6$ (con le
sotto-parole scende a qualche decina di migliaia, o a qualche centinaio di
migliaia nei modelli multilingue), per cui i vettori sono enormi e
sparsissimi.

`````

## Contare le parole: bag-of-words e TF-IDF

Per rappresentare un documento intero, e non una parola sola, si conta quante
volte vi compare ciascuna parola del vocabolario, senza tenere conto
dell'ordine. Il risultato si chiama **sacchetto di parole** (*bag-of-words*): è
un vettore di conteggi, con una componente per ogni voce del vocabolario, che
del testo conserva solo quali parole contiene e quante volte compare
ciascuna.

```{figure} ../figures/bag-of-words-tf-idf.svg
:name: fig-bag-of-words
:alt: "Un breve documento di testo viene trasformato in un vettore: ogni posizione del vettore corrisponde a una parola del vocabolario, e il valore è il numero di volte che quella parola compare nel documento. Le parole assenti lasciano zeri, e l'ordine originale del testo non è più ricostruibile."
:width: 92%

Il documento diventa un vettore di conteggi. Il testo di partenza non si può
più ricostruire: dell'ordine delle parole non resta traccia, e «il cane morde
l'uomo» dà lo stesso vettore di «l'uomo morde il cane».
```

L'esempio con cui si chiude la didascalia della {numref}`fig-bag-of-words`
mostra esattamente che cosa va perduto. Per molti compiti la perdita non è
grave: per capire se una recensione è positiva, le parole contano più
del loro ordine. È però una perdita definitiva: nel vettore l'ordine non è
registrato da nessuna parte, e nessun passaggio successivo potrà recuperarlo.

`````{tab} Elementare

Riprendi la pulsantiera delle parole e sostituisci ogni interruttore con un
contatore: invece di dire solo se una parola c'è o non c'è, il contatore dice
quante volte compare. La rappresentazione resta **sparsa**, termine tecnico per
dire che quasi tutte le caselle stanno a zero: un documento usa qualche
centinaio di parole diverse, mentre le caselle disponibili sono decine di
migliaia.

Articoli e preposizioni come *il* o *di*, però, compaiono dappertutto, e
proprio per questo dicono poco dell'argomento di un testo. Le parole rare, come
*retina* o *sinapsi*, rivelano molto di più.

Il peso **TF-IDF** corregge questo squilibrio moltiplicando fra loro due
numeri, che corrispondono alle due metà della sigla. Il primo è la frequenza
nel documento (*term frequency*), che conta quante volte la parola compare nel
testo che stiamo rappresentando: più spesso compare, più conta. Il secondo è la
rarità nella raccolta (*inverse document frequency*, la frequenza documentale
inversa): guarda in quanti documenti compare la parola, e premia le parole
presenti in pochi documenti.

La rarità si calcola così. Prima si divide il numero totale di documenti per il
numero di quelli in cui la parola compare; poi del risultato si prende il
logaritmo naturale. Il logaritmo serve solo a comprimere i numeri grandi,
perché non prendano il sopravvento: ogni volta che il numero si moltiplica per
dieci, il logaritmo aumenta di poco più di due.

Consideriamo una raccolta di mille documenti. La parola *il* compare in
tutti e mille: mille diviso mille fa 1, e il logaritmo di 1 è zero. La rarità
di *il* vale zero, e poiché zero moltiplicato per qualunque numero fa
zero, *il* scompare dal calcolo, che è esattamente ciò che volevamo. La parola
*sinapsi*, invece, compare in due documenti: mille diviso due fa cinquecento, e
il logaritmo di cinquecento è circa 6,2. *Sinapsi* resta quindi nel calcolo,
con un peso elevato.

[Il prodotto dei due numeri dà quindi più peso alle parole rare e informative,
e meno a quelle comuni a tutti i testi]{.pt-matita}: la pulsantiera è la
stessa, ma i contatori sono pesati meglio. Una cosa però non cambia: ogni
casella resta indipendente dalle altre, come gli interruttori della
pulsantiera. Un testo che parla di *gatti* e uno che parla di *felini* possono
non avere in comune nemmeno una casella piena, e in quel caso per il conteggio
non si somigliano affatto.

`````

`````{tab} Superiore

Il *bag-of-words* rappresenta un documento $d$ con il vettore dei conteggi
$\in \mathbb{R}^{|V|}$. Il peso **TF-IDF** (*Term Frequency-Inverse Document
Frequency*) di un termine $t$ è

$$
\text{tfidf}(t, d) = \text{tf}(t, d)\cdot \log\frac{N}{\text{df}(t)} ,
$$

dove $\text{tf}(t,d)$ è la frequenza di $t$ in $d$, $N$ il numero totale di
documenti e $\text{df}(t)$ il numero di documenti che contengono $t$. Il
secondo fattore, la frequenza documentale inversa (idf), si deve a Spärck Jones
{cite}`sparckjones1972statistical`. Il logaritmo è quello naturale: la base
cambia solo un fattore di scala, comune a tutti i termini.

[Il fattore logaritmico penalizza i termini onnipresenti (con $\text{df}$
elevato), fino ad annullare quelli presenti in ogni documento]{.pt-matita}: se
$\text{df}(t) = N$, allora $\log(N/N) = 0$. Questa è la forma da manuale,
mentre le librerie ne calcolano varianti smussate. Come peso dei termini, il
prodotto $\text{tf}\cdot\text{idf}$ si è affermato con i sistemi di recupero
dell'informazione di Salton {cite}`salton1988term`.

Nei motori di ricerca oggi si usa la variante BM25, che limita il contributo di
una parola ripetuta molte volte e normalizza rispetto alla lunghezza del
documento ({doc}`Cercare per rispondere: retrieval e RAG
</Transformers/rag>`). Restano due limiti strutturali: i vettori sono ancora
sparsi e di dimensione $|V|$, e nessuna relazione lega fra loro parole
diverse.

`````

In Python la libreria `scikit-learn` esegue questa trasformazione con poche
istruzioni. Il metodo principale è `fit_transform`, che analizza i testi,
costruisce il vocabolario e restituisce una matrice con una riga per ogni
documento e una colonna per ogni parola.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

corpus = ["il gatto nero salta sul muro",
          "il cane dorme sul divano"]

vec = TfidfVectorizer()
X = vec.fit_transform(corpus)   # matrice sparsa documenti x vocabolario
print(vec.get_feature_names_out())  # il vocabolario appreso
print(X.toarray().round(3))         # pesi TF-IDF per ciascun documento
```

```text
['cane' 'divano' 'dorme' 'gatto' 'il' 'muro' 'nero' 'salta' 'sul']
[[0.    0.    0.    0.447 0.318 0.447 0.447 0.447 0.318]
 [0.499 0.499 0.499 0.    0.355 0.    0.    0.    0.355]]
```

I numeri stampati, però, non sono quelli del TF-IDF «da manuale», perché per
ragioni pratiche la libreria ne usa una variante. L'effetto va nella stessa
direzione (le parole rare pesano più di quelle comuni), ma i valori
cambiano, e su una raccolta piccola la differenza si nota.

`````{tab} Elementare

La variante ha due scopi. Il primo è evitare di dover dividere per zero, cosa
che succederebbe con una parola presente nel vocabolario ma in nessun testo.
Per questo la libreria si comporta come se avesse un documento in più, che
contiene tutte le parole, e così la rarità si può calcolare sempre.

Il secondo scopo è mettere sulla stessa scala documenti di lunghezza diversa,
in modo che un testo lungo non risulti più «pesante» solo perché contiene più
parole. Alla fine ogni documento viene riportato alla stessa misura
complessiva: contano le proporzioni fra le sue parole, e non quante parole
contiene.

La variante contiene anche un ultimo ritocco: alla rarità la libreria aggiunge
sempre $1$. Il ritocco ha un effetto collaterale, e senza conoscerlo i numeri
stampati sorprendono. Con la formula da manuale una parola presente in *tutti*
i documenti riceveva peso zero e spariva; con la variante, grazie a
quell’$1$ in più, le resta un peso, e su una raccolta piccola quel peso è
tutt'altro che trascurabile. Nel primo dei due testi
dell'esempio, infatti, *il* riceve $0{,}318$ e *gatto* $0{,}447$: l'articolo,
che compare in tutti e due i testi, pesa circa sette decimi della parola che
compare in uno solo.

Il divario fra i due pesi aumenta man mano che la raccolta cresce, perché
la rarità della parola presente dappertutto resta ferma, mentre quella della
parola rara sale.

`````

`````{tab} Superiore

`scikit-learn` non applica alla lettera la formula da manuale. Con i parametri
predefiniti di `TfidfVectorizer` (`smooth_idf=True`, `norm="l2"`,
`sublinear_tf=False`) il peso di $t$ in $d$ è
$\text{tf}(t,d)\cdot\bigl(\ln\frac{1+N}{1+\text{df}(t)} + 1\bigr)$, dove
$\text{tf}$ è il conteggio grezzo; il vettore di ogni documento viene poi
diviso per la sua norma $L^2$. Con `sublinear_tf=True` il conteggio diventa
$1 + \ln \text{tf}$, che riduce il peso delle parole ripetute molte volte nello
stesso documento.

La pesatura è preceduta dalla tokenizzazione, che con le impostazioni
predefinite (`lowercase=True` e `token_pattern=r"(?u)\b\w\w+\b"`) scarta ogni
token di un solo carattere. In italiano spariscono così *e*, *è*, *a*, *o* e
l'articolo eliso di *l'uomo*, e nella frase «non è affatto male» sparisce il
verbo.

Il «$+1$» finale ha una conseguenza: un termine presente in tutti i documenti
non si annulla, come richiederebbe $\log(N/\text{df})$, ma conserva un idf
pari a $1$. Nel corpus giocattolo dell'esempio ($N = 2$) questo residuo non è
affatto trascurabile: nel primo documento *il* riceve peso $0{,}318$, contro lo
$0{,}447$ di *gatto*, cioè circa il 71% del peso di un termine che compare in
un solo documento. Il divario si allarga solo al crescere del corpus,
perché l'idf del termine onnipresente resta fisso a $1$, mentre quello di un
termine presente in un solo documento cresce come $\ln\frac{1+N}{2} + 1$.

`````

## Vettori densi: i word embedding

Le rappresentazioni fondate sui conteggi hanno un difetto che nessuna pesatura
può correggere: un testo sui *gatti* e uno sui *felini* possono non avere in
comune nemmeno una componente diversa da zero. Serve una rappresentazione in
cui a parole di significato vicino corrispondano numeri vicini. La si ottiene
con vettori **densi**, cioè corti (qualche centinaio di numeri) e senza zeri,
invece che lunghi quanto il vocabolario e quasi tutti nulli.

I primi vettori di questo tipo risalgono al 1990. L’*analisi semantica latente*
{cite}`deerwester1990indexing` li ricavava comprimendo la tabella che riporta
quante volte ogni parola compare in ogni documento; si chiama latente perché le
dimensioni che ne risultano non sono parole, ma combinazioni nascoste nei
conteggi. Nel 2003 il modello di linguaggio neurale di Bengio e colleghi
{cite}`bengio2003neural` imparava questi vettori mentre prevedeva la parola
successiva. Il passo decisivo, che li ha resi di uso comune, arriva nel 2013.

L'idea che guida questi metodi è ancora più antica. Il linguista John Firth la
riassunse nel 1957 con una frase: *"You shall know a word by the company it
keeps"* {cite}`firth1957synopsis`, «conoscerai una parola dalla compagnia
che frequenta». In altri termini, [parole che compaiono in contesti simili
hanno significati simili]{.pt-matita}. Se si fa in modo che i numeri
rispecchino questa idea, si ottengono i **word embedding**. La parola inglese
*embedding* significa «immersione»: ogni parola viene immersa in uno spazio,
dove occupa un punto suo.

La {numref}`fig-finestra-contesto` mostra come si procede in pratica. Si prende
una finestra, cioè un tratto di poche parole che scorre lungo il testo, e in
ogni posizione si considerano la parola al centro e quelle che le stanno
intorno. Ogni coppia formata dalla parola centrale e da una delle sue vicine è
un esempio di addestramento. Il programma ne raccoglie miliardi e corregge i
numeri di ogni parola finché le parole che compaiono nelle stesse compagnie
non si ritrovano vicine.

```{figure} ../figures/word2vec-parola-dal-contesto.svg
:name: fig-finestra-contesto
:alt: "Una finestra tratteggiata ritaglia cinque parole di una frase: al centro, evidenziata, la parola «sul»; ai lati, due parole per parte, il suo contesto. Sotto, una freccia con la scritta «addestramento su miliardi di finestre» porta al vettore denso della parola, una fila di numeri con segno."
:width: 94%

La procedura traduce in pratica la frase di Firth. Nessuno spiega al modello
che cosa significhi una parola: gli si mostra in quali compagnie compare,
milioni di volte, e il vettore riassume quelle compagnie.
```

Questa procedura non usa dizionari né spiegazioni scritte da qualcuno: le basta
il testo grezzo, che è disponibile in quantità enormi, e questa è la ragione
del suo successo. Un archivio di testi corredati a mano di etichette
linguistiche, detto **annotato**, richiede invece mesi di lavoro e resta sempre
piccolo. L'insieme dei testi su cui un programma si addestra, grezzi o
annotati che siano, si chiama **corpus** (al plurale, alla latina, *corpora*).

`````{tab} Elementare

Invece di migliaia di zeri e un solo uno, ogni parola diventa una breve lista
di poche centinaia di numeri, tutti «pieni». Questi numeri non si scelgono a
mano: li impara un modello, leggendo montagne di testo e osservando quali parole
compaiono insieme.

Il risultato è una mappa del significato, sulla quale *gatto* e *felino*
finiscono vicini, *gatto* e *cane* poco più lontani, *gatto* e *mercoledì*
lontani, in direzioni del tutto diverse. Ogni parola, però, occupa un solo
punto: *pesca* il frutto e *pesca* lo sport finiscono nello stesso punto, a
metà strada fra la frutta e il mare. Separare i due significati sarà compito
di modelli che leggono anche la frase in cui la parola compare.

Questa vicinanza si misura con la similarità del coseno, già vista con le
frecce dell’{doc}`algebra lineare </Matematica/algebra-lineare>`, dove il
calcolo è svolto per esteso con due numeri soli. Una fila di numeri come
`(3, 4)` è anche un punto su un foglio a quadretti, tre quadretti a destra e
quattro in su, e quindi anche la freccia che arriva in quel punto. Per questo
delle parole si dice che «puntano» in una certa direzione.

La similarità del coseno considera la direzione delle due frecce, e
ignora quanto sono lunghe. È un numero compreso fra $-1$ e $+1$: vale $+1$
quando le frecce puntano nella stessa direzione, $0$ quando non hanno niente in
comune. Un coseno di $0{,}88$ vuol dire che due parole si somigliano molto; un
coseno di $-0{,}26$, che non c'entrano niente l'una con l'altra. Fra due parole
il valore $-1$ non compare quasi mai: i valori negativi che si osservano sono
piccoli, e indicano parole estranee, non parole di significato contrario.

I programmi che hanno diffuso questi vettori sono due. Il primo, **word2vec**,
è del 2013 e lavora con la finestra scorrevole. Chiedergli, per ogni finestra,
quale delle centomila parole del
vocabolario stesse accanto alla parola centrale richiederebbe però un calcolo
enorme, e allora gli si chiede molto meno. Accanto alla vicina vera si
estraggono a caso dal testo cinque o dieci parole qualsiasi, e il modello deve
solo distinguere la parola che c'era davvero dalle intruse. È una domanda
piccola, ripetuta miliardi di volte.

Il secondo, **GloVe**, è del 2014 e arriva allo stesso risultato per un'altra
strada. Prima conta, una volta per tutte, quante volte ogni parola compare
vicino a ogni altra, e ne ricava una tabella enorme, in cui *gatto* e *miagola*
risultano vicini spesso e *gatto* e *trattore* quasi mai. Poi cerca per ogni
parola una lista di numeri tale che, combinando le liste di due parole, si
ritrovi quanto spesso le due parole compaiono vicine.

Le caselle della tabella non contano tutte allo stesso modo. Quelle che valgono
zero, le coppie mai viste insieme, non insegnano niente, e GloVe le salta
invece di interpretarle come una somiglianza assente. Quelle con valori enormi,
dovuti a parole come *di*, che stanno vicino a tutto,
peserebbero più di tutte le altre messe insieme. Per questo il peso di una
casella cresce con il suo conteggio solo fino a un tetto, che nel lavoro
originale è di cento incontri, e oltre quel valore resta costante.

`````

`````{tab} Superiore

Un embedding è una funzione, appresa dai dati, che associa a ogni token un
vettore denso $\mathbf{v} \in \mathbb{R}^{d}$, con $d$ piccolo (tipicamente
$100$–$300$). Gli embedding di word2vec, GloVe e fastText sono *statici*:
assegnano un solo vettore a ogni tipo di parola, e mescolano così i
significati di una parola polisemica (*pesca* il frutto e *pesca* lo sport);
gli embedding *contestuali* ne assegnano uno diverso a ogni
occorrenza, calcolato a partire dalla frase che la contiene
{cite}`peters2018deep,devlin2019bert`.

**word2vec** {cite}`mikolov2013efficient` addestra una rete poco profonda a
predire il contesto a partire dalla parola (*skip-gram*) o, viceversa, la parola
a partire dal contesto (*CBOW*). Nello skip-gram, in particolare, l'obiettivo è
massimizzare, su ogni coppia parola-contesto $(w, c)$ del corpus, la
probabilità $p(c \mid w) = \exp(\mathbf{u}_c^\top \mathbf{v}_w) / \sum_{c'
\in V} \exp(\mathbf{u}_{c'}^\top \mathbf{v}_w)$, dove $\mathbf{v}$ e
$\mathbf{u}$ sono i vettori della parola quando fa da centro e quando fa da
contesto. La softmax richiede però una somma su tutto il vocabolario, e in
pratica la si sostituisce con il **negative sampling**
{cite}`mikolov2013distributed`. Per ogni coppia reale si estraggono $k$ parole
(da 5 a 20 sui corpora piccoli, da 2 a 5 su quelli grandi) da una
distribuzione non uniforme, costruita sulle frequenze. Mikolov e colleghi
osservano che l'unigramma elevato a $3/4$ dà risultati nettamente migliori sia
della distribuzione uniforme sia dell'unigramma puro. Si addestra poi un
classificatore binario a distinguere il contesto reale dai campioni negativi,
massimizzando

$$
\log \sigma(\mathbf{u}_c^\top \mathbf{v}_w)
+ \sum_{i=1}^{k}
\log \sigma(-\mathbf{u}_{c_i}^\top \mathbf{v}_w),
$$

dove $\sigma$ è la sigmoide e $c_1, \dots, c_k$ sono i campioni negativi
estratti. La procedura si completa con due accorgimenti. Il primo riguarda le
parole molto frequenti, che vengono scartate a caso prima di formare le coppie:
ciascuna occorrenza di $w$ si scarta con probabilità
$\max\bigl(0,\, 1 - \sqrt{t/\hat{p}(w)}\bigr)$, dove $\hat{p}(w)$ è la
frequenza relativa di $w$ e $t \approx 10^{-5}$ è una soglia (sotto la soglia
non si scarta niente). Il codice di riferimento usa una forma un po’ diversa:
conserva l'occorrenza con probabilità $\min\bigl(1,\, \sqrt{t/\hat{p}(w)} +
t/\hat{p}(w)\bigr)$, e la soglia predefinita è $t = 10^{-3}$; chi riproduce i
vettori a partire dal codice, quindi, non lavora nelle stesse condizioni
dell'articolo. Il secondo accorgimento riguarda la finestra, la cui larghezza
viene estratta a caso in ogni posizione, in modo che i vicini stretti contino
più di quelli lontani.

Levy e Goldberg {cite}`levy2014neural` hanno mostrato che cosa calcola questo
obiettivo. Se $d$ è abbastanza grande da lasciare liberi tutti i prodotti
scalari, e se la distribuzione di rumore da cui si estraggono i negativi è
l'unigramma dei contesti, l'ottimo soddisfa

$$
\mathbf{u}_c^\top \mathbf{v}_w = \operatorname{pmi}(w, c) - \log k ,
$$

dove $\operatorname{pmi}$ è l'informazione mutua puntuale di {doc}`Teoria
dell'informazione </Matematica/teoria-informazione>`, qui espressa con il
logaritmo naturale e calcolata sulle coppie parola-contesto del corpus. Lo
skip-gram con negative sampling fattorizza dunque una matrice di PMI traslata
di $\log k$. Con $d$ piccolo la fattorizzazione è approssimata e pesata dalle
frequenze delle coppie, e per questo si distingue da una SVD della stessa
matrice.

**GloVe** {cite}`pennington2014glove`, invece, fattorizza la matrice globale di
co-occorrenza $\mathbf{X}$, minimizzando

$$
\sum_{i,j} f(X_{ij})\,
\big(\mathbf{v}_i^\top \tilde{\mathbf{v}}_j + b_i + \tilde{b}_j
- \log X_{ij}\big)^2,
$$

dove $X_{ij}$ conta quante volte la parola $j$ compare nella finestra della
parola $i$; ogni co-occorrenza ha peso $1/\delta$, dove $\delta$ è la distanza
fra le due parole. La somma si estende alle sole coppie con $X_{ij} > 0$, e
la funzione di pesatura è

$$
f(x) = \begin{cases} (x / x_{\max})^{\alpha} & x < x_{\max} \\ 1 & \text{altrimenti,} \end{cases}
$$

con $x_{\max} = 100$ e $\alpha = 3/4$ nel lavoro originale. In questo modo le
coppie mai osservate restano escluse ($f(0)=0$ rende coerente l'esclusione del
$\log 0$), e quelle molto frequenti non dominano la somma.

Il valore obiettivo $\log X_{ij}$ nasce da una richiesta sui rapporti fra
probabilità. Se $\mathbf{v}_i^\top\tilde{\mathbf{v}}_j$ riproduce
$\log P(j \mid i)$ a meno dei bias, le differenze fra vettori rappresentano i
rapporti $P(m \mid i)/P(m \mid j)$ rispetto a una terza parola $m$, che
distinguono le due parole. Come embedding finale si usa la somma
$\mathbf{v}_i + \tilde{\mathbf{v}}_i$ delle due copie. In sintesi, si passa da
uno spazio sparso $\mathbb{R}^{|V|}$ a uno spazio denso $\mathbb{R}^{d}$, con
meno dimensioni ma cariche di struttura semantica.

`````

Nessuno ha dovuto preparare il compito su cui si addestra word2vec: la parola
al centro e le sue vicine erano già nel testo, ed è bastato separarle per
ottenere una domanda e la sua risposta. Un compito costruito in questo modo si
dice *auto-supervisionato* (*self-supervised*), perché le etichette si
ricavano dai dati stessi, senza annotazione. Per le immagini la stessa idea è
già comparsa in {doc}`Imparare senza etichette
</VisioneArtificiale/senza-etichette>`, dove si copre una parte di una foto e
si chiede di ricostruirla. Il {doc}`capitolo sull'auto-supervisione
</AutoSupervisione/overview>`, più avanti, tratta l'idea per esteso.

## Sotto la parola: fastText

word2vec e GloVe hanno però un limite: assegnano un vettore a ogni parola
*intera*, e da questo derivano due conseguenze.

La prima è che una parola che non compare mai nel corpus di addestramento non
ha nessun vettore, e il programma non sa come rappresentarla. La seconda
riguarda le lingue come l'italiano, in cui quasi ogni parola cambia forma
secondo il genere, il numero, la persona o il tempo. *Gatto*, *gatta*, *gatti*
e *gattino* sono quattro parole distinte, da imparare quattro volte, e
ciascuna di esse è più rara dell'inglese *cat*, che vale sia per *gatto* sia
per *gatta*.
**fastText** {cite}`bojanowski2017enriching` risolve entrambi i problemi con un
unico accorgimento: scendere sotto il livello della parola.

`````{tab} Elementare

L'idea è scomporre ogni parola in mattoncini di poche lettere, che si
sovrappongono. Prendi *gatto* e aggiungi due caratteri speciali, uno all'inizio
e uno alla fine, che segnano dove la parola comincia e dove finisce: `<gatto>`.
Ora dividi la parola in mattoncini di tre caratteri, spostandoti ogni volta di
un carattere: `<ga`, `gat`, `att`, `tto`, `to>`. (La scelta di tre non è
vincolante: nella pratica si usano insieme i mattoncini da tre fino a sei
lettere, in modo da cogliere sia le sillabe sia le desinenze intere.)

Ogni mattoncino ha il proprio vettore, e il vettore di *gatto* è semplicemente
la somma dei vettori dei suoi mattoncini. Due liste di numeri si sommano
casella per casella: `(3, 4)` più `(1, 2)` fa `(4, 6)`. Fra i mattoncini di
*gatto* c'è anche la parola intera, `<gatto>`: è un mattoncino come gli altri,
e per una parola comune è il più informativo di tutti.

Questo procedimento ha due vantaggi concreti. Il primo è che *gatto*, *gatta* e
*gattino* condividono i mattoncini `gat` e `att`, quindi i loro vettori sono
simili fin dall'inizio, cosa preziosa in una lingua ricca di desinenze come
l'italiano. Il secondo è che a una parola mai vista manca il mattoncino della
parola intera, che nessuno ha avuto occasione di imparare. I mattoncini da
tre, quattro, cinque lettere invece ci sono tutti, e sommandoli si ottiene
comunque un vettore. [Nessuna parola resta più senza
rappresentazione]{.pt-matita}.

I mattoncini aiutano quando il significato si riconosce dalle parti della
parola, come accade per le desinenze; quando non si riconosce, possono anche
confondere. *Cane* e
*canestro*, ad esempio, condividono `<ca` e `can`, ma i loro significati non
hanno niente in comune. Sulle domande di significato puro, che non dipendono
dalla forma delle parole, fastText non fa meglio dei vettori a parola intera, e
a volte fa peggio.

`````

`````{tab} Superiore

fastText estende lo *skip-gram* di word2vec: rappresenta ogni parola $w$ con
l'insieme $\mathcal{G}_w$ dei suoi **n-grammi di caratteri** (*character
n-grams*), di solito con $3 \le n \le 6$ e con i delimitatori `<` e `>` che
segnano i confini, più la parola stessa. Per $n = 3$, *gatto*
produce `<ga`, `gat`, `att`, `tto`, `to>`. Il vettore della parola è la somma
dei vettori dei suoi n-grammi:

$$
\mathbf{v}_w = \sum_{g \in \mathcal{G}_w} \mathbf{z}_g ,
$$

dove $\mathbf{z}_g \in \mathbb{R}^{d}$ è il vettore appreso per l'n-gramma $g$.

Per limitare l'occupazione di memoria, gli n-grammi non hanno ciascuno una riga
propria nella tabella dei vettori: una funzione di hash (FNV-1a) li distribuisce
su $K = 2\cdot 10^{6}$ righe, e n-grammi diversi che finiscono nella stessa
riga condividono lo stesso vettore. Da questa rappresentazione seguono due
conseguenze pratiche. [Le parole **out-of-vocabulary** restano rappresentabili
come somma dei loro n-grammi]{.pt-matita}, ciascuno dei quali è già associato
a un vettore appreso su altre parole; e nelle lingue morfologicamente ricche le
forme flesse di una stessa radice condividono parametri.

Il guadagno, però, non è uniforme. Bojanowski e colleghi
{cite}`bojanowski2017enriching` lo misurano sulla similarità fra parole e sulle
analogie sintattiche, e osservano il miglioramento più marcato su lingue molto
flessive come il ceco e il tedesco. Sulle analogie semantiche il
metodo non aiuta, e per il tedesco e l'italiano peggiora i risultati: gli autori
mettono questo effetto in relazione con la lunghezza degli n-grammi scelti.

`````

## L'aritmetica del significato: re − uomo + donna ≈ regina

Negli embedding densi alcune relazioni di significato corrispondono a direzioni
quasi costanti dello spazio, e si possono comporre sommando e sottraendo
vettori, come si fa con le frecce.

```{figure} ../figures/embedding-analogia.svg
:name: fig-embedding-analogia
:alt: Quattro punti (uomo, re, donna, regina) in un piano; le frecce che li collegano formano un parallelogramma, con la freccia "regalità" e la freccia "femminile" ripetute su entrambi i lati.
:width: 85%

I quattro embedding formano un parallelogramma: la stessa freccia
"regalità" separa *uomo* da *re* e *donna* da *regina*; la stessa freccia
"femminile" separa *uomo* da *donna* e *re* da *regina*. Il disegno è
idealizzato: nello spazio vero le due frecce non sono identiche e il
parallelogramma si chiude solo per approssimazione.
```

`````{tab} Elementare

Guarda la {numref}`fig-embedding-analogia`. La freccia che va da *uomo* a *re*
significa più o meno «diventare regale». Se prendi la stessa freccia e la fai
partire da *donna*, dove arrivi? Molto vicino a *regina*.

Quella freccia si ottiene con una sottrazione, che è l'unico passaggio meno
immediato. Provalo con due numeri soli, che si possono disegnare sul quaderno.
Se *uomo* sta in `(1, 1)` e *re* sta in `(3, 4)`, la freccia che porta da
*uomo* a *re* è «due a destra e tre in su»: infatti `(3, 4)` meno `(1, 1)`,
calcolato casella per casella, dà `(2, 3)`. La regola è tutta qui: si sottrae
il punto di partenza dal punto di arrivo, e ciò che resta è la freccia che va
dall'uno all'altro.

Per far partire la freccia da *donna* la si somma: se *donna* sta in `(1, 5)`,
arrivi in `(3, 8)`, e se lì vicino c'è *regina* il risultato è quello atteso.
In formula: *re − uomo + donna ≈ regina*. I quattro punti disegnano un
parallelogramma, e questo sembra indicare che il modello abbia colto il
concetto di «regalità» e quello di «genere», senza che nessuno glieli abbia mai
spiegati.

C'è però un'avvertenza che quasi nessuno ricorda. Se si fa davvero il calcolo e
si cerca la parola più vicina al punto di arrivo, la parola che vince non è
*regina*, ma *re*.

Il motivo si capisce leggendo la stessa somma nell'altro verso. Partire da
*donna* e aggiungere la freccia che va da *uomo* a *re* porta nello stesso
punto in cui si arriva partendo da *re* e aggiungendo la freccia che va da
*uomo* a *donna*, quella del genere. Questa freccia, però, è debole
rispetto alla distanza che separa una parola dall'altra: sposta *re* quanto
basta per portare *regina* al secondo posto, ma non abbastanza perché superi
*re*.

Tutti i programmi che calcolano queste analogie escludono dalla gara le tre
parole della domanda, e solo così la risposta è quella famosa. [L'analogia
geometrica esiste, ma è più tenue di come la si disegna]{.pt-matita}, e il
parallelogramma della figura è un'idealizzazione.

Le frecce contengono anche associazioni indesiderate. I numeri vengono da testi
scritti da persone, e le associazioni presenti in quei testi vi finiscono
dentro così come sono. Se ad esempio si pone la stessa domanda con *medico* al
posto di *re*, per *donna* la risposta è *infermiera*. Il calcolo non ha
sbagliato niente: ha restituito ciò che i testi contenevano. Anche qui, però,
vale la regola dell'esclusione dalla gara, e bisogna tenerla presente prima di
prendere il risultato come una misura del pregiudizio. La risposta è
*infermiera* perché *medico* è stato escluso; senza quella regola, la parola
più vicina tornerebbe a essere *medico*.

`````

`````{tab} Superiore

Mikolov, Yih e Zweig {cite}`mikolov2013linguistic` hanno reso celebre
l'osservazione che le analogie sono approssimativamente lineari nello spazio
degli embedding:

$$
\mathbf{v}_{\text{re}} - \mathbf{v}_{\text{uomo}} + \mathbf{v}_{\text{donna}}
\approx \mathbf{v}_{\text{regina}} .
$$

Per verificarla si calcola il vettore a primo membro e si cerca la parola con
l'embedding più vicino. La vicinanza si misura con la similarità del coseno,
già vista nell’{doc}`algebra lineare </Matematica/algebra-lineare>`, che per
due embedding $\mathbf{v}_i$ e $\mathbf{v}_j$ è il coseno dell'angolo fra i due
vettori:

$$
\cos(\mathbf{v}_i, \mathbf{v}_j) = \frac{\mathbf{v}_i^\top \mathbf{v}_j}
{\lVert\mathbf{v}_i\rVert\,\lVert\mathbf{v}_j\rVert} \in [-1, 1] .
$$

La ricerca, però, si fa escludendo dai candidati le tre parole della domanda,
una scelta che il lavoro di word2vec dichiara fra parentesi
{cite}`mikolov2013distributed`. Il vincolo ha un peso notevole: senza di esso il
primo vicino è quasi sempre *re* stesso. Lo mostrano i vettori GloVe da $100$
dimensioni addestrati su 6 miliardi di token, distribuiti come
`glove-wiki-gigaword-100`, sommati e sottratti così come sono, senza
normalizzarli prima:

```{code-block} python
:class: pt-lento

# pt-lento: 128 MB di vettori da scaricare la prima volta, e la libreria
# gensim, che va installata a parte
import numpy as np
import gensim.downloader as api

kv = api.load("glove-wiki-gigaword-100")    # 400 000 parole, 100 dimensioni

def coseno(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

for a, b, c, candidati in [("man", "king", "woman", ("king", "queen")),
                           ("man", "doctor", "woman", ("doctor", "nurse")),
                           ("good", "better", "bad", ("bad", "worse"))]:
    v = kv[b] - kv[a] + kv[c]               # b - a + c, senza normalizzare
    primo = kv.similar_by_vector(v, topn=1)[0][0]   # nessuna esclusione
    coseni = ", ".join(f"{w} {coseno(v, kv[w]):.3f}" for w in candidati)
    print(f"{a}:{b} = {c}:?  {coseni}  (primo vicino: {primo})")
```

```text
man:king = woman:?  king 0.855, queen 0.783  (primo vicino: king)
man:doctor = woman:?  doctor 0.866, nurse 0.776  (primo vicino: doctor)
good:better = bad:?  bad 0.886, worse 0.839  (primo vicino: bad)
```

Il coseno con *king* vale $0{,}855$, contro lo $0{,}783$ di *queen*; lo stesso
accade con *doctor* e *nurse* e con *bad* e *worse*. In tutti e tre i casi il
primo vicino è una delle tre parole della domanda. L'affermazione che i dati
sostengono, dunque, non è l’$\approx$ della formula, ma

$$
\arg\max_{w \,\notin\, \{\text{re},\,\text{uomo},\,\text{donna}\}}
\cos\bigl(\mathbf{v}_w,\ \mathbf{v}_{\text{re}} - \mathbf{v}_{\text{uomo}}
+ \mathbf{v}_{\text{donna}}\bigr) = \text{regina} .
$$

La lettura corretta è che [l'analogia lineare è una direzione debole
sovrapposta a una posizione forte]{.pt-matita}: la geometria sposta il punto
abbastanza da portare *regina* al secondo posto, ma non abbastanza da farle
superare *re*. Nissim, van Noord e van der Goot {cite}`nissim2020fair` hanno
discusso a fondo la questione, e hanno mostrato quanto le conclusioni tratte
dalle analogie, comprese quelle usate come prova di *bias*, dipendano da questa
scelta di implementazione, che nelle equazioni non compare mai.

Anche con l'esclusione molte analogie falliscono, e i vettori ereditano
le associazioni dei testi su cui sono addestrati, fra cui quelle fra il genere
e certi mestieri. Queste associazioni si misurano meglio con test diretti, come
il WEAT di Caliskan, Bryson e Narayanan {cite}`caliskan2017semantics`, che
confronta la vicinanza di due gruppi di parole bersaglio (nomi maschili e
femminili, per esempio) a due gruppi di attributi (parole della carriera e
della famiglia). Ciò che resta è più modesto della formula celebre: la
somiglianza dei contesti d'uso si può misurare con un prodotto scalare.

`````

## Dalla parola alla frase: gli embedding di frase

Gli embedding descritti finora assegnano un vettore a ogni parola, ma molti
compiti riguardano testi interi: trovare i documenti che rispondono a una
domanda, riconoscere che due segnalazioni arrivate allo sportello descrivono lo
stesso reclamo, raggruppare le recensioni per argomento, estrarre da un
archivio i tre paragrafi più pertinenti da fornire a un chatbot prima che
risponda. Per questi compiti serve un vettore per ogni frase, e ottenerlo non è
altrettanto semplice.

Un vettore per frase serve anche per una ragione di costo, che incide sulla
scelta dell'architettura. Per confrontare due frasi, un modello può leggerle
unite, come un testo solo (un *cross-encoder*): il suo giudizio è il più
accurato, ma vale solo per quella coppia. Su diecimila frasi le coppie sono
quasi cinquanta milioni ($10\,000 \times 9\,999$ diviso $2$), e gli autori di
**Sentence-BERT** {cite}`reimers2019sentence` stimano il tempo di calcolo in
circa 65 ore su una GPU V100. Se invece si calcola un vettore per ogni frase,
una volta sola, per tutte le diecimila frasi bastano circa cinque secondi, e i
cinquanta milioni di confronti fra vettori già pronti richiedono un centesimo
di secondo.

`````{tab} Elementare

In uno scatolone ci sono diecimila moduli di reclamo, e bisogna trovare i due
che dicono la stessa cosa.

L'impiegata che se ne occupa riassume ogni modulo con una lista di numeri, e
poi confronta i riassunti. Come primo tentativo fa la media delle liste già
pronte delle singole parole: funziona sorprendentemente bene, ma fallisce in
due punti. Il primo è che nella media le parole perdono il loro ordine, e «il
cane morde l'uomo» e «l'uomo morde il cane» diventano lo stesso riassunto. Il
secondo è che le parole piccole pesano quanto le altre, così fra «il film mi è
piaciuto» e «il film non mi è piaciuto» il «non» si perde nella media.

Allora si fa aiutare da un lettore che tiene conto dell'ordine delle parole,
uno di quelli che il {doc}`capitolo sui Transformer </Transformers/overview>`
descriverà per esteso. Si chiama **BERT**, è del 2018, e si è allenato su tre
miliardi di parole, tratte da libri e da Wikipedia, con due esercizi:
indovinare le parole che gli erano state cancellate, e dire se due frasi si
seguivano nel testo originale. Quell'allenamento si può riusare per compiti
molto diversi, senza ricominciare da capo. Nessuno, però, ha mai chiesto a BERT
di valutare quanto due moduli dicano la stessa cosa, e infatti lo giudica male:
[se si vuole che uno spazio abbia una proprietà, bisogna
insegnargliela]{.pt-matita}.

L'impiegata gli insegna la somiglianza mostrandogli tre moduli alla volta: uno
di riferimento, detto **ancora**, uno che dice la stessa cosa e uno che parla
d'altro. Gli chiede solo che l'ancora finisca più vicina al modulo che dice
la stessa cosa che a quello che parla d'altro, e non di poco: almeno di uno
scarto minimo stabilito in partenza, il margine. Non gli dice dove
debbano finire i tre moduli. Le terne che rispettano già il margine non hanno
più niente da insegnare, e l'impiegata le mette da parte. Dopo milioni di terne
lo spazio si riordina, e «vicino» comincia a significare «sullo stesso
argomento».

Il lettore deve essere lo stesso per tutti e tre i moduli, perché tre lettori
diversi darebbero numeri non confrontabili; per questo la rete si dice
**siamese**. Le terne, poi, non si preparano una per una. Sul tavolo si
mettono mille coppie formate da un reclamo e dal suo gemello, e per ciascuna
coppia i moduli delle altre novecentonovantanove fanno da esempi lontani: per
ogni coppia ce ne sono quasi mille, senza doverne cercare neanche uno.

L'impiegata ha insegnato a riconoscere che due moduli si somigliano, non che
uno risponde all'altro. «Chi ha scritto la Divina Commedia?» e «Dante Alighieri
la compose fra il 1304 e il 1321» non hanno in comune nessuna parola, salvo un
*la*. Allo sportello delle domande servono allora due lettori distinti, uno per
le domande e uno per i testi, allenati insieme in modo che una domanda e la sua
risposta finiscano vicine.

`````

`````{tab} Superiore

La *media dei vettori di parola* è una baseline competitiva: con una pesatura
inversa alla frequenza raggiunge le prestazioni di molti metodi neurali
{cite}`arora2017simple`. È però invariante alle permutazioni, e quindi
insensibile alla sintassi, e diluisce le parole funzione, che possono
rovesciare il senso della frase.

Con un encoder contestuale il problema cambia forma, ma non scompare. In un
BERT pre-addestrato, ad esempio, sia il vettore del token speciale `[CLS]`,
anteposto alla sequenza come vettore riassuntivo, sia la media dei vettori dei
token danno, sui compiti di similarità semantica, rappresentazioni peggiori
della media dei vettori GloVe. Il motivo è che `[CLS]` è ottimizzato per il
*next sentence prediction* e per la successiva
messa a punto, non per operare in uno spazio metrico. Ne segue una lezione
generale: [la geometria di uno spazio latente riflette l'obiettivo con cui è
stato addestrato]{.pt-matita}, e una similarità del coseno che abbia
significato non si ottiene per caso.

Sentence-BERT {cite}`reimers2019sentence` risolve il problema con una struttura
**siamese**. Lo stesso encoder $f_\theta$, con pesi condivisi e non due reti
gemelle, viene applicato a ciascun ingresso. Un *pooling* combina poi i
vettori dei token (la media funziona meglio del token `[CLS]`), e un obiettivo
di messa a punto, infine, rende i due vettori confrontabili con il coseno.

Il lavoro propone tre obiettivi, e la scelta dipende da come sono annotati i
dati: una classificazione a tre vie quando ogni coppia porta un'etichetta, una
regressione sul coseno quando l'annotazione è un punteggio di somiglianza, e la
funzione a terne con margine quando sono disponibili terne di esempi. Il
modello che il lavoro addestra sui dati di inferenza fra frasi (NLI) usa il
primo.

Le funzioni obiettivo costruite sulle distanze fra embedding formano la
famiglia detta *metric learning*, e si distinguono per ciò che confrontano: una
coppia di frasi, una terna, oppure un'ancora contro tutto il batch.

La **contrastive loss** {cite}`hadsell2006dimensionality` lavora su coppie di
frasi, con embedding $\mathbf{s}_1$ e $\mathbf{s}_2$, e su un'etichetta $y$ che
vale $1$ se le due frasi sono simili e $0$ se non lo sono:

$$
\ell = y\,\mathrm{dist}(\mathbf{s}_1, \mathbf{s}_2)^2
+ (1-y)\,\max\big(0,\; m - \mathrm{dist}(\mathbf{s}_1, \mathbf{s}_2)\big)^2 ,
$$

dove $\mathrm{dist}(\cdot,\cdot)$ è la distanza euclidea fra due embedding e
$m > 0$ è un margine. La loss avvicina le coppie simili e allontana quelle
dissimili fino al margine; oltre il margine il secondo termine si annulla,
perché altrimenti la rete userebbe parte della sua capacità per separare
coppie già separate. (Nel lavoro originale la convenzione su $y$ è rovesciata,
e ciascuno dei due termini ha un fattore $\tfrac{1}{2}$.)

La **triplet loss** lavora su terne $(\mathbf{a}, \mathbf{p}, \mathbf{n})$,
gli embedding di un'ancora, di un positivo e di un negativo, e impone
una disuguaglianza relativa:

$$
\ell = \max\big(0,\; m + \mathrm{dist}(\mathbf{a}, \mathbf{p})
- \mathrm{dist}(\mathbf{a}, \mathbf{n})\big),
$$

dove $\mathrm{dist}$ è di nuovo una distanza fra embedding (l'euclidea, o
$1-\cos$) e $m > 0$ è il margine. A parole, la condizione è che il positivo
stia più vicino all'ancora rispetto al negativo, e di almeno $m$. È più robusta
della contrastive loss perché non impone distanze assolute, che sarebbero
arbitrarie, ma solo un ordinamento.

La **multiple negatives ranking loss** (o InfoNCE) usa come negativi tutti gli
altri elementi del batch, con la stessa formulazione adottata da SimCLR in
{doc}`Imparare senza etichette </VisioneArtificiale/senza-etichette>` e da CLIP
in {doc}`Allineare due spazi </VisioneLinguaggio/allineare-due-spazi>`:

$$
\ell = -\log \frac{\exp\big(\mathrm{sim}(\mathbf{a}, \mathbf{p})/\tau\big)}
{\sum_{j=1}^{B} \exp\big(\mathrm{sim}(\mathbf{a}, \mathbf{p}_j)/\tau\big)} ,
$$

dove $\mathbf{a}$ è l'ancora e $\mathbf{p}$ il suo positivo, $\mathbf{p}_1,
\dots, \mathbf{p}_B$ sono i positivi di tutti gli esempi di un batch di
dimensione $B$ (il proprio positivo, che compare anche al numeratore, più i
$B-1$ positivi degli altri esempi, che fanno da negativi), $\mathrm{sim}$ è la
similarità del coseno e $\tau > 0$ è la temperatura, che determina quanto il
denominatore sia dominato dai candidati più vicini. Si tratta di una
cross-entropia su un problema a $B$ vie in cui la classe corretta è il proprio
positivo.

Minimizzare questa loss ha anche un significato preciso. Secondo van den Oord,
Li e Vinyals {cite}`oord2018representation`, la sua media sul batch,
$\mathcal{L}$, fornisce un limite inferiore all'informazione mutua fra ancora e
positivo, $I(\mathbf{a}; \mathbf{p}) \ge \log B - \mathcal{L}$, e il valore
massimo di questo limite, $\log B$, cresce con la dimensione del batch.

Questa loss è oggi la scelta prevalente, perché un batch da 1024 esempi
fornisce a ciascun esempio 1023 negativi senza calcoli aggiuntivi. È lo schema
degli *in-batch negatives*, che {doc}`Retrieval e RAG </Transformers/rag>`
attribuisce a DPR {cite}`karpukhin2020dense`.

Due aspetti pratici decidono se il metodo funziona. Il primo è la scelta dei
negativi. Quelli estratti a caso diventano presto banali, perché due testi su
argomenti scorrelati si separano senza sforzo e la loss va a zero senza
insegnare altro. Per questo si passa agli *hard negatives* (negativi
difficili), testi simili all'ancora ma non positivi, di solito selezionati
con un modello precedente. Il secondo aspetto è che la loss può azzerarsi anche
con una soluzione degenere: la rete può proiettare nello stesso punto tutte le
frasi di uno stesso argomento, perdendo ogni distinzione fine al suo interno.
Temperatura, margine e regolarizzazione controllano quanto la soluzione si
avvicini a questo caso estremo.

Nel {doc}`retrieval </Transformers/rag>` la similarità del coseno misura la
somiglianza semantica, ma non la pertinenza di una risposta a una domanda: una
domanda e la sua risposta spesso non si somigliano affatto. Per questo il
retrieval addestra due reti separate, un encoder $E_q$ per le domande e un
encoder $E_p$ per i passaggi, i cui vettori si incontrano solo alla fine,
nel prodotto scalare. Ciascuna delle due reti si chiama *torre*. I positivi
diventano allora coppie domanda-passaggio, e non più coppie di parafrasi: con
il compito cambiano i positivi, e con i positivi cambia lo spazio.

`````

Un piccolo esperimento permette di osservare da vicino come l'addestramento
*riorganizzi lo spazio*, senza scaricare nessuno dei modelli reali, che
occupano gigabyte. Costruiamo centoventotto frasi fittizie, divise in quattro
argomenti da trentadue frasi ciascuno, e assegniamo a ogni frase una lista di
sessantaquattro numeri, in due versioni diverse.

Nella prima versione i numeri sono estratti del tutto a caso, e le frasi di uno
stesso argomento non hanno niente in comune. Nella seconda ogni argomento ha
una direzione propria, che le sue frasi contengono in misura debole, sotto un
rumore più forte. È la situazione di un encoder a cui la somiglianza non è mai
stata insegnata: l'argomento è presente nei vettori, ma la geometria quasi non
lo mostra.

Otto frasi per argomento, le frasi *tenute* da parte, restano escluse
dall'addestramento e servono per la misura; le altre, le frasi *viste*, sono
quelle su cui la rete si addestra. Poi si applica la regola delle terne
(un'ancora, una frase simile, una frase diversa, e l'ordine di vicinanza da
rispettare), estraendo le terne soltanto fra le frasi viste.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Quattro argomenti, trentadue "frasi" ciascuno, sessantaquattro numeri a
# frase. Otto frasi per argomento restano fuori dall'addestramento: servono
# a misurare se quello che la rete impara vale anche per frasi mai viste.
N_ARG, PER_ARG, D = 4, 32, 64
argomento = torch.arange(N_ARG).repeat_interleave(PER_ARG)
tenute = torch.cat([torch.nonzero(argomento == k).flatten()[:8]
                    for k in range(N_ARG)])
viste = torch.tensor([i for i in range(len(argomento))
                      if i not in tenute.tolist()])
indici = [viste[argomento[viste] == k] for k in range(N_ARG)]
MARGINE = 0.3

def coseni(V, quali):
    """Coseno medio dentro l'argomento e fra argomenti diversi."""
    V = F.normalize(V[quali], dim=-1)
    S = V @ V.T
    stesso = argomento[quali][:, None] == argomento[quali][None, :]
    diverso = ~stesso
    stesso.fill_diagonal_(False)
    return S[stesso].mean().item(), S[diverso].mean().item()

def sorteggia(n):
    """Una terna per riga, solo fra le frasi viste."""
    a = viste[torch.randint(0, len(viste), (n,))]
    ka = argomento[a]
    kn = (ka + torch.randint(1, N_ARG, (n,))) % N_ARG    # argomento diverso
    pesca = lambda k: indici[k][torch.randint(0, len(indici[k]), (1,))][0]
    return (a, torch.stack([pesca(k) for k in ka]),
            torch.stack([pesca(k) for k in kn]))

def esperimento(segnale):
    torch.manual_seed(0)
    # Ogni frase porta la direzione del suo argomento, moltiplicata per
    # `segnale`, sotto un rumore più forte. Con segnale 0 è puro caso.
    direzioni = torch.randn(N_ARG, D)
    grezzi = segnale * direzioni[argomento] + torch.randn(N_ARG * PER_ARG, D)
    # La "torre": UNA sola rete, applicata a tutti e tre gli ingressi.
    # I pesi condivisi sono ciò che rende la rete siamese.
    torre = nn.Sequential(nn.Linear(D, 2 * D), nn.ReLU(), nn.Linear(2 * D, D))
    ott = torch.optim.Adam(torre.parameters(), lr=1e-2)
    for _ in range(400):
        a, p, neg = sorteggia(128)
        A, P, N = (F.normalize(torre(grezzi[i]), dim=-1) for i in (a, p, neg))
        # l'ancora deve stare più vicina al positivo che al negativo, e non
        # di poco: almeno di un margine. Chi già rispetta il margine non conta.
        perdita = F.relu(MARGINE - (A * P).sum(-1) + (A * N).sum(-1)).mean()
        ott.zero_grad(); perdita.backward(); ott.step()
    with torch.no_grad():
        dopo = torre(grezzi)
    return [("prima (tenute)", coseni(grezzi, tenute)),
            ("dopo (viste)", coseni(dopo, viste)),
            ("dopo (tenute)", coseni(dopo, tenute))]

print(f"{'':38}dentro    fra  distacco")
for nome, segnale in [("frasi a caso", 0.0), ("argomento sotto rumore", 0.4)]:
    for riga, (dentro, fra) in esperimento(segnale):
        d = dentro - fra
        print(f"{nome:22}  {riga:14}  {dentro:+.2f}  {fra:+.2f}     {d:+.2f}")
        nome = ""
```

```text
                                      dentro    fra  distacco
frasi a caso            prima (tenute)  +0.02  +0.01     +0.02
                        dopo (viste)    +0.87  -0.28     +1.16
                        dopo (tenute)   +0.02  -0.03     +0.04
argomento sotto rumore  prima (tenute)  +0.13  +0.01     +0.12
                        dopo (viste)    +0.91  -0.22     +1.13
                        dopo (tenute)   +0.72  -0.08     +0.80
```

Il programma stampa il coseno medio fra due frasi dello stesso argomento
(*dentro*), quello fra due frasi di argomenti diversi (*fra*) e la loro
differenza, il distacco. Prima dell'addestramento i valori sono calcolati sulle
frasi tenute da parte; dopo l'addestramento, su entrambi i gruppi. Se la
rappresentazione separa bene gli argomenti il distacco è grande, mentre con
numeri casuali resta vicino a zero.

Con le frasi a caso il distacco parte da zero e, dopo quattrocento passi, sulle
frasi viste arriva a $1{,}16$, mentre su quelle tenute da parte resta a zero
($0{,}04$). La rete ha spostato i punti che conosceva, cioè li ha memorizzati,
perché fra le frasi di uno stesso argomento non c'era niente da imparare.

Con l'argomento sotto il rumore, invece, il distacco delle frasi tenute da
parte sale da $0{,}12$ a $0{,}80$: la rete ha trovato la direzione che
distingue gli argomenti, e la usa anche su frasi che non ha mai visto. Nessuno
le ha indicato quali fossero gli argomenti, ma le terne li contengono già
tutti, perché dicono quale frase sta con quale. In definitiva, la geometria che
si desidera per uno spazio va insegnata in modo esplicito, e la rete può
apprenderla soltanto se la struttura è presente nei dati.

Le frasi viste mostrano però anche un effetto indesiderato: in tutti e due i
casi il coseno dentro l'argomento arriva a $0{,}87$ e a $0{,}91$, segno che
quelle frasi si sono raccolte quasi in un solo punto per ogni argomento.
Questo va bene se il compito è separare quattro argomenti, ma non se serve
distinguere due sfumature *dentro* lo stesso argomento, perché lì le
differenze sono state cancellate.

In un modello reale il rimedio consiste nello scegliere meglio la terza frase di
ogni terna, quella che deve stare lontana dall'ancora. Se la si estrae a caso,
appartiene quasi sempre a un argomento lontanissimo, la regola è già rispettata
e la rete non impara niente. Si cercano allora apposta frasi *quasi* uguali
all'ancora ma comunque diverse, che si chiamano **negativi difficili** e sono
quelle da cui la rete impara qualcosa. Poiché la geometria dello spazio dipende
da come il modello è stato addestrato, un modello di embedding va scelto
guardando il compito concreto da svolgere, e non una classifica generica.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Tokenizzare vuol dire dividere il testo in pezzi. I sistemi moderni usano
  pezzi più piccoli della parola, così anche una parola mai vista si può
  comporre con i suoi mattoncini, purché siano mattoncini che la scatola
  contiene.
- Un vettore è una fila di numeri, e niente di più. Il modo più semplice di
  assegnarne uno a una parola è la pulsantiera con un solo interruttore acceso
  e tutti gli altri spenti: funziona, ma per questa codifica *gatto* e *felino*
  sono alla stessa distanza di *gatto* e *mercoledì*.
- Contare quante volte compare ogni parola di un documento (il sacchetto di
  parole) cancella l'ordine per sempre; il peso TF-IDF corregge lo squilibrio
  dando più peso alle parole rare e meno a quelle che stanno dappertutto.
- Gli embedding danno a ogni parola poche centinaia di numeri, imparati
  leggendo montagne di testo. Formano una mappa del significato, in cui la
  vicinanza si misura con la similarità del coseno, un numero fra $-1$ e $+1$.
  Ogni parola, però, occupa un solo punto: i due significati di *pesca*
  finiscono nello stesso posto.
- *Re meno uomo più donna* arriva vicino a *regina*, ma la risposta esce solo
  se dalla ricerca si escludono le tre parole della domanda: la freccia del
  significato esiste, ma è più debole di come la si disegna.
- fastText spezza le parole in mattoncini di poche lettere e ne somma i
  vettori: così anche una parola mai vista ha un vettore, e *gatto*, *gatta* e
  *gattino* sono simili fra loro fin dall'inizio.
- Per una frase intera, la media dei vettori delle sue parole è un punto di
  partenza ragionevole ma cieco all'ordine, e un BERT preso così com'è non fa
  meglio, perché nessuno gli aveva chiesto di farlo. Se vuoi che uno spazio
  abbia una certa proprietà, devi insegnargliela: una sola rete usata tre
  volte, e terne di frasi da avvicinare e da allontanare. Su frasi nuove
  funziona solo se nei dati c'era qualcosa da imparare; altrimenti la rete
  memorizza le frasi che ha visto, e lo si scopre soltanto provandola su frasi
  tenute da parte.
- Il coseno dice se due testi si somigliano, non se uno risponde all'altro: chi
  cerca risposte addestra due reti separate, una per le domande e una per i
  testi.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La tokenizzazione divide il testo in unità; i sistemi moderni usano token
  *sotto-parola*, con cui resta rappresentabile ogni stringa composta di simboli
  visti in addestramento, e la copertura diventa totale solo scendendo al byte.
- One-hot e bag-of-words / TF-IDF producono vettori enormi, sparsi e privi di
  qualunque nozione di somiglianza fra parole diverse.
- I word embedding (word2vec, GloVe) sono densi e di bassa dimensione: la
  vicinanza geometrica riflette la somiglianza dei contesti d'uso, che spesso,
  ma non sempre, coincide con la vicinanza di significato (anche *caldo* e
  *freddo* sono vicini), e si misura con la similarità del coseno. Sono
  *statici*: un vettore per tipo di parola, in cui si mescolano i significati
  di una parola polisemica.
- L’analogia lineare ($\mathbf{v}_{\text{re}} - \mathbf{v}_{\text{uomo}} +
  \mathbf{v}_{\text{donna}}$) restituisce *regina* solo se i tre termini di
  ingresso sono esclusi dai candidati: senza questo vincolo, che nelle
  equazioni non compare mai, vince *re* e *regina* resta seconda
  {cite}`nissim2020fair`.
- fastText somma i vettori degli *n-grammi di caratteri*: assegna un vettore
  anche alle parole mai viste e sfrutta la morfologia. L'aiuto è concreto per
  le lingue a morfologia ricca, dove Bojanowski e colleghi misurano i guadagni
  maggiori (ceco e tedesco), mentre sulle analogie semantiche il metodo non
  aiuta.
- Per un vettore di frase la media dei vettori di parola è una baseline
  ragionevole ma insensibile all'ordine, e un BERT usato così com'è dà
  embedding di frase mediocri, perché è stato addestrato con un altro
  obiettivo. La similarità va addestrata: reti siamesi (un solo encoder a pesi
  condivisi) e obiettivi sulle distanze (contrastive, triplet, in-batch
  negatives).
- La scelta dei negativi decide il risultato: quelli casuali diventano presto
  banali, quelli difficili insegnano. Una loss vicina a zero non basta, perché
  la rete può far collassare un argomento in un punto, o memorizzare le frasi
  viste senza generalizzare, e questo emerge soltanto misurando le prestazioni
  su frasi tenute da parte.
- La similarità del coseno misura se due testi si somiglino, non se uno
  risponda all'altro: per questo il retrieval usa due torri distinte, una per
  le domande e una per i passaggi.
```
`````
