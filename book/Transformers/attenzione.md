---
titolo_ricerca: "Self-attention: la media pesata che legge il contesto"
descrizione: "Come funziona il meccanismo di attenzione: query, chiavi e valori,
  la matrice dei punteggi, la softmax e le maschere, con le forme delle
  matrici."
---
# Il meccanismo di attenzione

Quando leggi la frase "il gatto, che aveva dormito tutto il giorno sul
davanzale, saltò" e arrivi a "saltò", per capire chi ha saltato non ripassi le
parole una per una: torni direttamente a "gatto", perché sai *a che cosa
prestare attenzione*. Il meccanismo di attenzione dà questa capacità alle reti
neurali: davanti a una parola, la rete guarda tutte le altre e stabilisce
quanto ciascuna conta per capirla.

Il meccanismo non è nato con il ruolo che ha oggi. Nel settembre del 2014 era
un'aggiunta secondaria, pensata per migliorare le traduzioni delle reti che
leggevano il testo una parola alla volta (le reti ricorrenti, che la
{doc}`sezione sui modelli di sequenza
</NaturalLanguageProcessing/modelli-sequenza>` costruisce passo per passo)
{cite}`bahdanau2015neural`. Tre anni dopo, il Transformer ne avrebbe fatto il
fondamento dell'intera architettura.

## L'idea: una media pesata, con i pesi calcolati dall'ingresso

Ogni token entra nell'attenzione come un vettore $\mathbf{x}_i \in
\mathbb{R}^{d_{\text{model}}}$, cioè come una lista di $d_{\text{model}}$
numeri: è l'embedding della {doc}`sezione sulla rappresentazione del testo
</NaturalLanguageProcessing/rappresentare-testo>`. Il fatto che il token sia un
vettore è importante per una ragione aritmetica: la media di due parole non è
definita, quella di due vettori sì, e si calcola coordinata per coordinata. Chi
ha letto la {doc}`matematica di un modello linguistico
</Matematica/matematica-llm>` ha già incontrato l'intero meccanismo, con altri
nomi e con le matrici scritte in forma trasposta. Lo riprendiamo ora con il
vocabolario standard e con le parti che là erano rimaste fuori.

[Per ogni posizione l'attenzione calcola una media pesata dei vettori di tutte
le posizioni della frase]{.pt-matita}. Il risultato è una versione della parola
arricchita dal contesto: non più «saltò» in astratto, ma «saltò» in *questa*
frase. In una media pesata ordinaria i pesi sono fissi. Nell'attenzione non
sono parametri stabiliti una volta per tutte dall'addestramento: la rete li
ricalcola ogni volta dal contenuto della frase, parola per parola.

Una media con pesi che dipendono dalla somiglianza esisteva già nella
{ref}`regressione a nucleo <sec-regressione-a-nucleo>`. Là, però, il modo di
misurare la somiglianza era fissato in partenza, con una funzione a campana
della distanza; nell'attenzione lo impara la rete.

Il problema che l'attenzione risolve è il collo di bottiglia del modello
encoder-decoder, descritto nella {doc}`sezione sulla traduzione con le reti
</NaturalLanguageProcessing/seq2seq-traduzione>` insieme alla soluzione di
Bahdanau. L'encoder, la parte che legge, comprimeva l'intera frase in un solo
vettore di lunghezza fissa, e il decoder, la parte che scrive, doveva tradurre
partendo soltanto da quel vettore. L'idea di Bahdanau è un decoder che rilegge
tutte le parole della frase d'origine, pesandole di volta in volta, e il passo
nuovo del Transformer è farne l'unico meccanismo della rete. La
{doc}`sezione sulla struttura del Transformer <architettura>` scompone nei loro
componenti l'encoder e il decoder del Transformer.

`````{tab} Elementare
Prendi la frase "Il gatto nero salta sul muro". Il modello sta elaborando la
parola "salta" e si chiede: chi salta? Come un lettore con l'evidenziatore,
ripassa la frase e dà a ogni parola un'intensità di colore: "gatto" diventa
fluorescente (è il soggetto), "muro" prende un colore medio (è la
destinazione), "il" e "sul" restano quasi trasparenti. Poi costruisce il
significato di "salta" *in questa frase* mescolando le informazioni di tutte le
parole in proporzione al loro colore: molto di "gatto", un po’ di "muro",
pochissimo del resto.

Le intensità sono numeri veri, e per "salta" potrebbero essere queste: gatto
0,52, muro 0,24, salta 0,10, nero 0,06, sul 0,05, il 0,03. Sono sei numeri, uno
per ogni parola della frase, compresa "salta", perché ogni parola guarda anche
sé stessa. Per regola la loro somma fa 1: l'attenzione distribuisce sempre una
sola unità di colore, quindi ogni centesimo in più per "gatto" è un centesimo
in meno per un'altra parola. «Mescolare in quella proporzione» vuol dire allora
prendere il 52% della lista di numeri di "gatto", il 24% di quella di "muro", e
così via, e sommare tutto: ne esce "salta" in questa frase e in nessun'altra.

L'evidenziatore decide quanto conta ciascuna parola, mentre nel miscuglio entra
l'informazione che ciascuna porta con sé: sono due cose diverse, e per ogni
parola la rete le tiene in due liste di numeri separate. Il vantaggio si vede
subito: "gatto" può farsi trovare per una ragione (è un soggetto animato) e
consegnare tutt'altro (che è un felino, che è nero, che in questa frase è il
protagonista).

Le intensità non sono scritte da nessuna parte, e nessun programmatore le ha
inserite a mano: si ricavano dalla frase, e da un'altra frase se ne
ricaverebbero altre. Durante l'addestramento la rete impara il criterio con cui
assegnare il colore, e con quel criterio ricalcola le intensità daccapo ogni
volta che riceve una frase nuova. Il criterio si impara per tentativi, su
miliardi di frasi: ogni volta che il risultato non è quello giusto (una
traduzione sbagliata, la parola successiva sbagliata), la rete lo ritocca di
poco, nella direzione che avrebbe ridotto l'errore. È lo stesso procedimento
per tentativi e correzioni del {doc}`capitolo sulle reti neurali
</RetiNeurali/overview>`.
`````

`````{tab} Superiore
Il testo è scomposto in token come nella {doc}`sezione sui tokenizzatori
</NaturalLanguageProcessing/tokenizzatori>`, e ogni token è rappresentato da un
vettore. Una funzione di attenzione riceve
un vettore query $\mathbf{q}$ e un insieme di coppie chiave-valore
$(\mathbf{k}_j, \mathbf{v}_j)$, e restituisce una combinazione dei valori. Per
una sola query si ha

$$
\tilde{z}_j = \frac{\mathbf{q}^\top \mathbf{k}_j}{\sqrt{d_k}}, \qquad
a_j = \frac{e^{\tilde{z}_j}}{\sum_{r} e^{\tilde{z}_r}}, \qquad
\mathbf{o} = \sum_j a_j \mathbf{v}_j ,
$$

dove $\tilde{z}_j$ è il punteggio di compatibilità fra la query e la $j$-esima
chiave, $d_k$ è la dimensione di query e chiavi, $a_j$ è il peso che la softmax
ricava dai punteggi, e $\mathbf{o}$ è l'uscita, un vettore nello stesso spazio
dei $\mathbf{v}_j$. La somma corre sulle sole chiavi permesse.

La compatibilità è appresa: $\mathbf{q}$ e $\mathbf{k}_j$ non sono i vettori
grezzi dei token, ma loro proiezioni lineari, regolate dall'addestramento. La
softmax, poi, rende i pesi non negativi e li normalizza a somma unitaria; ne
segue che $\mathbf{o}$ è una media pesata in senso proprio e appartiene
all'inviluppo convesso dei valori. Da ultimo, $\mathbf{K}$ e $\mathbf{V}$ hanno
funzioni distinte: la chiave determina il peso, il valore fornisce il contenuto
da combinare, e i due appartengono a spazi diversi, che nulla obbliga a
coincidere.

Chiamare $\mathbf{q}$ «la domanda» e $\mathbf{k}_j$ «la risposta» è un uso
corrente che aiuta a ricordare i ruoli, ma il meccanismo resta un prodotto
scalare fra due proiezioni apprese, e non un dialogo. Il prodotto scalare non
c'era fin dall'inizio: nel lavoro del 2014 una piccola rete separata calcolava
il punteggio,

$$
z_{ij} = \mathbf{v}_a^\top \tanh\big(\mathbf{W}_a \mathbf{s}_{i-1} +
\mathbf{U}_a \mathbf{h}_j\big),
$$

dove $\mathbf{s}_{i-1}$ è lo stato del decoder al passo precedente,
$\mathbf{h}_j$ quello dell'encoder sulla parola $j$, e $\mathbf{W}_a$,
$\mathbf{U}_a$, $\mathbf{v}_a$ sono appresi insieme al resto della rete: è
l'attenzione *additiva*.

La forma moltiplicativa si afferma nel 2015 per due strade. Una è quella delle
end-to-end memory network {cite}`sukhbaatar2015end`, che pesano ogni fatto
$\mathbf{m}_i$ in memoria con $\operatorname{softmax}(\mathbf{u}^\top
\mathbf{m}_i)$, dove $\mathbf{u}$ è la domanda. L'altra è la traduzione
automatica, dove Luong, Pham e Manning {cite}`luong2015effective` confrontano
tre modi di calcolare il punteggio fra lo stato del decoder $\mathbf{s}$ e uno
stato dell'encoder $\mathbf{h}_j$: il prodotto scalare
$\mathbf{s}^\top\mathbf{h}_j$, la forma bilineare
$\mathbf{s}^\top\mathbf{W}_b\mathbf{h}_j$ (con $\mathbf{W}_b$ appresa,
distinta dalla $\mathbf{W}_a$ di Bahdanau) e una variante della rete additiva.

Il Transformer adotta la prima di queste forme, il prodotto scalare, con le
proiezioni apprese e il fattore di scala. L'articolo del 2017 ne spiega il
motivo: a parità di complessità teorica, il prodotto scalare si calcola come un
prodotto fra matrici, ed è quindi molto più veloce della rete additiva e meno
esigente in memoria. La rete additiva, però, dà risultati migliori quando $d_k$
è grande e il fattore di scala manca.
`````

## Tutte le query insieme: le forme delle matrici

Fin qui la query era una sola. In un Transformer ce n'è una per ogni posizione,
e il calcolo si esegue per tutte insieme, impilando i vettori come righe di una
matrice. Le posizioni che pongono una domanda, le
*query*, sono $L$, e impilate formano la matrice $\mathbf{Q}$; quelle che si
offrono per essere trovate, le *chiavi*, sono $S$, e formano la matrice
$\mathbf{K}$. I due numeri possono essere diversi: [la matrice dei punteggi,
una riga per query e una colonna per chiave, ha forma $L \times
S$]{.pt-matita}, e il caso quadrato è soltanto il più frequente.

`````{tab} Elementare
Su un tabellone appeso al muro c'è una riga per ogni parola che fa una domanda
e una colonna per ogni parola che si offre come risposta. Nella casella in cui
la riga di "salta" incrocia la colonna di "gatto" c'è un numero solo, che dice
quanto quella coppia va d'accordo. Quando il tabellone è pieno, ogni riga si
considera separatamente dalle altre, e le sue caselle diventano le intensità
dell'evidenziatore per quella parola.

Bisogna distinguere la lunghezza di una lista, cioè quanti numeri contiene,
dalla grandezza del tabellone. La domanda e la risposta che si
incrociano in una casella vanno confrontate, quindi devono essere liste della
stessa lunghezza; l'informazione consegnata, invece, può essere lunga a
piacere, perché non si confronta con niente. Il risultato di una riga è sempre
una lista lunga quanto le informazioni consegnate, che le colonne siano dieci o
diecimila: se le parole aumentano si allarga il tabellone, ma il risultato di
ogni parola non si allunga. Per questo lo stesso
meccanismo lavora su una frase e su un capitolo senza cambiare forma. Cambia
invece il costo: il tabellone cresce con il quadrato del numero di parole, e
da qui vengono i limiti di lunghezza dei modelli.

Il tabellone è quadrato quando righe e colonne portano le stesse parole, cioè
quando una frase interroga sé stessa, ma non deve esserlo per forza. Un
traduttore ha davanti due elenchi di parole diversi: le parole italiane che sta
scrivendo pongono le domande, le parole inglesi che ha letto danno le risposte,
e dodici righe possono incrociare diciassette colonne senza che ci sia niente
di sbagliato. Quando un modello scrive una parola alla volta, a porre la domanda
è soltanto la parola nuova: il tabellone ha allora una sola riga, con tante
caselle quante sono le parole lette fino a quel momento.

Immaginare il tabellone sempre quadrato è un'abitudine pericolosa: chi lo fa
scrive regole, ad esempio su quali caselle vietare, che valgono solo per il
caso quadrato, e poi le applica anche agli altri. La traduzione e la scrittura
parola per parola sono i due casi in cui quelle regole sbagliano, e sbagliano
senza che nessuno se ne accorga, perché un tabellone rettangolare si riempie lo
stesso.
`````

`````{tab} Superiore
Sia $\mathbf{X} \in \mathbb{R}^{n \times d_{\text{model}}}$ la matrice delle
rappresentazioni in ingresso, con una riga per token. Query, chiavi e valori si
ottengono con tre proiezioni lineari, applicate alla sola $\mathbf{X}$ oppure,
nella cross-attention, a due matrici diverse, una per le query e una per chiavi
e valori. Dopo le proiezioni, per una sola testa si ha

$$
\mathbf{Q} \in \mathbb{R}^{L \times d_k}, \qquad
\mathbf{K} \in \mathbb{R}^{S \times d_k}, \qquad
\mathbf{V} \in \mathbb{R}^{S \times d_v},
$$

dove $L$ è il numero di posizioni di query (non il numero di strati, indicato
con $n_{\text{strati}}$), $S$ il numero di posizioni di
chiave e valore, $d_k$ la dimensione per testa di query e chiavi e $d_v$ quella
dei valori. Query e chiavi devono avere la stessa dimensione $d_k$, perché fra
loro si calcola un prodotto scalare; per i valori questo vincolo non c'è, e
$d_v$ può essere diverso. Ne seguono le forme di tutte le altre matrici:

$$
\mathbf{Q}\mathbf{K}^\top \in \mathbb{R}^{L \times S}, \qquad
\mathbf{A} \in \mathbb{R}^{L \times S}, \qquad
\mathbf{A}\mathbf{V} \in \mathbb{R}^{L \times d_v},
$$

dove $\mathbf{A}$ è la matrice dei pesi dopo la softmax. L'uscita ha una riga
per query e $d_v$ colonne: la lunghezza della sequenza di chiavi scompare nel
prodotto, e per questo uno strato di attenzione accetta contesti di lunghezza
qualsiasi senza che la forma dell'uscita cambi.

L'uguaglianza $L = S$ vale nella self-attention su una sequenza intera. Le due
lunghezze differiscono in due casi tutt'altro che marginali: nella
cross-attention, dove la sequenza delle query e quella della memoria sono
diverse, e nella decodifica con la cache, dove un blocco corto di query (spesso
una riga sola) calcola l'attenzione su un prefisso lungo. La documentazione
corrente di PyTorch, infatti, tiene distinte $L$ e $S$ nella firma di
`scaled_dot_product_attention`. Assumere $n \times n$ come forma universale dei
pesi di attenzione è un errore che resta nascosto finché non si esce dal caso
quadrato, e che allora si manifesta come un disallineamento della maschera.
`````

Si noti che nel codice queste matrici hanno due indici in più, davanti agli
altri: uno per l'esempio all'interno del batch, cioè del gruppo di frasi
elaborate insieme, e uno per la testa di attenzione, una delle
attenzioni che il Transformer esegue in parallelo. I calcoli sono gli stessi,
ripetuti per ogni esempio e per ogni testa, e per chiarezza lasciamo
sottintesi quei due indici.

## Da dove nascono query, chiavi e valori

Ogni token $i$ ha tre rappresentazioni, una per ciascuno dei tre ruoli: la
**query** $\mathbf{q}_i$, la **chiave** (*key*) $\mathbf{k}_i$ e il **valore**
(*value*) $\mathbf{v}_i$. I nomi inglesi sono quelli che si trovano ovunque,
negli articoli e nel codice, e quello della query si usa anche in italiano, al
posto di *domanda*. Le tre rappresentazioni si ricavano dallo stesso vettore
$\mathbf{x}_i$, moltiplicandolo per tre matrici diverse, apprese durante
l'addestramento: sono le **proiezioni**. La {numref}`fig-qkv` segue il percorso
di un solo token, dalle proiezioni fino alla media dei valori.

`````{tab} Elementare
Ogni parola porta tre biglietti, come nella
{doc}`matematica di un modello linguistico
</Matematica/matematica-llm>`: tre versioni della stessa parola, ciascuna con
il suo compito. La prima è la domanda, con cui la parola cerca qualcosa nelle
altre: "salta" cerca chi compie l'azione. La seconda è l'etichetta con cui la
parola si fa trovare da chi la cerca: "gatto" si presenta come qualcosa di
animato, che può compiere azioni. La terza è l'informazione che la parola
consegna a chi l'ha scelta: nel caso di "gatto", che è un felino, che è nero e
che nella frase è il protagonista.

Ciascuna delle tre versioni si ricava dall'unica lista di numeri della parola,
facendola passare attraverso una tabella di numeri: ogni tabella moltiplica la
lista e ne restituisce un'altra. Le tabelle sono tre, e poiché i numeri delle
tre tabelle sono diversi (e imparati durante l'addestramento), anche le tre
liste che ne escono sono diverse fra loro.

I tre biglietti, però, non restano attaccati alla parola una volta per tutte.
Il modello è fatto di molti piani sovrapposti, e le tabelle cambiano da un
piano all'altro; nello stesso piano, poi, ci sono più gruppi di tre tabelle,
diversi fra loro, che lavorano in parallelo sulla stessa frase (sono le teste).
Così "gatto" cerca una cosa al primo piano e un'altra al ventesimo, e nello
stesso piano si presenta in un modo a una testa e in un altro a quella accanto.
Saperlo evita un errore preciso: chi immagina un biglietto fisso si aspetta
anche che "gatto" venga scelto sempre dalle stesse parole, e poi trova due piani
in cui lo scelgono parole diverse, senza che nessuno dei due sia sbagliato.

La separazione dei tre ruoli è la parte essenziale del meccanismo, anche se può
sembrare superflua. Se ogni parola avesse una sola versione di sé, cercare ed
essere trovati sarebbero la stessa operazione, e una parola potrebbe attirare
soltanto le parole che le somigliano. [Con la domanda e l'etichetta distinte,
invece, una parola può cercare qualcosa di molto diverso da ciò che
offre]{.pt-matita}: "salta" offre un'azione e cerca un soggetto, che è
tutt'altra cosa.
`````

`````{tab} Superiore
Uno strato di self-attention applica tre proiezioni lineari apprese alla stessa
matrice di ingresso:

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}^Q, \qquad
\mathbf{K} = \mathbf{X}\mathbf{W}^K, \qquad
\mathbf{V} = \mathbf{X}\mathbf{W}^V,
$$

dove $\mathbf{W}^Q, \mathbf{W}^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$
e $\mathbf{W}^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$. Sono le
trasposte delle $\mathbf{W}^A$, $\mathbf{W}^B$, $\mathbf{W}^C$ della
{doc}`matematica di un modello linguistico </Matematica/matematica-llm>`, che
lavora su vettori colonna; qui, come nelle librerie, le posizioni stanno nelle
righe di $\mathbf{X}$. Nella cross-attention cambia una cosa sola: le query
vengono da un flusso diverso, $\mathbf{Q} = \mathbf{Y}\mathbf{W}^Q$, dove
$\mathbf{Y}$ contiene le rappresentazioni dell'altra sequenza, mentre chiavi e
valori continuano a venire dal flusso di partenza. Il resto dell'operazione è
identico.

$\mathbf{Q}$, $\mathbf{K}$ e $\mathbf{V}$ sono dunque proiezioni apprese delle
rappresentazioni correnti, e non ruoli semantici fissati ai token. Lo stesso
token ha query, chiavi e valori diversi in strati diversi, e anche in teste
diverse dello stesso strato, perché sono diverse le matrici che li producono.
Il modello impara due spazi in cui stabilire la compatibilità ($\mathbf{Q}$ e
$\mathbf{K}$) e uno spazio per l'informazione da aggregare ($\mathbf{V}$).

La libertà di avere $\mathbf{W}^Q \neq \mathbf{W}^K$ ha una conseguenza
strutturale che spesso si trascura. La matrice dei punteggi
$\mathbf{X}\mathbf{W}^Q(\mathbf{X}\mathbf{W}^K)^\top =
\mathbf{X}\,\mathbf{W}^Q\mathbf{W}^{K\top}\mathbf{X}^\top$ è governata da
$\mathbf{W}^Q\mathbf{W}^{K\top}$, una matrice $d_{\text{model}} \times
d_{\text{model}}$ che in generale non è simmetrica. [Che $i$ presti attenzione
a $j$ non implica quindi che $j$ presti attenzione a $i$]{.pt-matita}, e da
questa asimmetria deriva la capacità di rappresentare relazioni orientate, come
«chi è il soggetto di», invece della sola somiglianza.

La stessa matrice, inoltre, ha rango al più $d_k$, perché è il prodotto di due
fattori con $d_k$ colonne: ogni testa confronta le posizioni in un sottospazio
di dimensione $d_k$, e non nell'intero $\mathbb{R}^{d_{\text{model}}}$. Le
varianti che impongono alle due proiezioni di coincidere rinunciano a questa
libertà nei punteggi: la matrice
$\mathbf{X}\mathbf{W}\mathbf{W}^\top\mathbf{X}^\top$ diventa simmetrica, anche
se la softmax applicata per riga lascia asimmetrici i pesi.

Quanto si perda con questa rinuncia dipende dal compito: il Reformer, discusso
nel {doc}`confronto coi modelli precedenti <confronti>`, non mostra cali nei
due compiti di prova, mentre su BERT la variante con le due proiezioni
coincidenti rende meno del modello originale. Una variante intermedia, che usa
la stessa proiezione per query e chiavi ma inserisce fra le due una matrice
appresa, in generale non simmetrica, ottiene invece risultati pari o migliori
con meno parametri {cite}`courtois2024symmetric`.
`````

```{figure} ../figures/attention-is-all-you-need.svg
:name: fig-qkv
:alt: "Un token in ingresso viene proiettato in tre vettori distinti: Query, Key e Value. Il prodotto scalare fra la Query e le Key di tutti i token produce i punteggi di rilevanza, che una softmax trasforma in pesi; i pesi moltiplicano i rispettivi Value e la loro somma è l'uscita per quel token."
:width: 92%

I tre ruoli di ogni parola. La Query è la domanda che pone, la Key l'etichetta
con cui si fa trovare, il Value ciò che offre a chi la seleziona: la stessa
parola li ricopre tutti e tre insieme.
```

## La matrice dei punteggi, elemento per elemento

Rispetto all'attenzione della {doc}`sezione sulla traduzione con le reti
</NaturalLanguageProcessing/seq2seq-traduzione>` cambia il modo di calcolare il
punteggio: al posto di una piccola rete addestrata insieme al resto c'è un
prodotto scalare. Presa la riga $i$ di $\mathbf{Q}$ e la riga $j$ di
$\mathbf{K}$, l'elemento di posto $(i, j)$ della matrice dei punteggi è

$$
z_{ij} = \mathbf{q}_i^\top \mathbf{k}_j ,
$$

cioè si moltiplicano le coordinate corrispondenti e si sommano i prodotti. Ad
esempio, con due vettori di tre elementi, il prodotto scalare fra $(2, 0, 1)$ e
$(3, 1, 0)$ dà $2\cdot3 + 0\cdot1 + 1\cdot0 = 6$, mentre il prodotto fra lo
stesso vettore e $(0, 4, 0)$ dà $0$.

In generale il punteggio è alto quando i due vettori hanno valori grandi e
concordi nelle stesse posizioni, ed è basso, o negativo, quando non sono
allineati. È l'operazione che la {doc}`sezione sull'algebra lineare
</Matematica/algebra-lineare>` chiama *prodotto scalare*, e [il meccanismo non
esegue nessun altro confronto fra una query e una chiave]{.pt-matita}. Il
prodotto fra matrici $\mathbf{Q}\mathbf{K}^\top$ calcola tutti i punteggi in
un'unica operazione: ogni riga del risultato corrisponde a una posizione di
query, ogni colonna a una posizione di chiave.

Un punteggio grezzo non è una probabilità: può essere negativo, e la sua
grandezza dipende dalla scala e dalla dimensione dei vettori, cioè da due
fattori che non hanno nulla a che fare con il contenuto della frase. È comodo,
inoltre, chiamarlo «somiglianza», ma la parola promette più di quanto ci sia
davvero: l'addestramento sceglie le proiezioni in modo che il punteggio serva
al compito, e il compito può richiedere che due parole diversissime vadano
d'accordo.

## Perché si divide per la radice di $d_k$

I punteggi diventano pesi attraverso la softmax, la funzione che trasforma una
fila di numeri qualsiasi in numeri positivi la cui somma è uno, descritta nella
{doc}`sezione sulle funzioni di attivazione
</RetiNeurali/funzioni-attivazione>`. Prima di applicare la softmax, il
Transformer divide tutti i punteggi per $\sqrt{d_k}$, la radice quadrata della
dimensione di query e chiavi, cioè del numero di componenti di ciascuno dei due
vettori. La scelta di questo fattore ha una giustificazione precisa, che mostra
anche che cosa il fattore non garantisce.

`````{tab} Elementare
Un punteggio nasce come somma di tanti piccoli contributi, uno per ogni
posizione delle due liste. In parte sono positivi e in parte negativi, e in
buona misura si compensano fra loro, quindi la somma non cresce in proporzione
al loro numero, ma come la sua radice quadrata. Ad esempio, con liste quattro
volte più lunghe i punteggi diventano grandi il doppio. [Dividere per quella
radice riporta i punteggi alla grandezza che avevano con le liste
corte]{.pt-matita}, e così la loro grandezza resta la stessa qualunque
lunghezza si scelga.

La divisione serve a evitare che i punteggi diventino enormi, perché in quel
caso il più alto si prende tutto il colore e agli altri resta zero.
L'evidenziatore smette di sfumare e diventa un **interruttore**, acceso su una
parola e spento su tutte le altre, e un interruttore non si può correggere a
poco a poco. Se qualcuno ti dice che avresti dovuto colorare "gatto" un pochino
meno, con l'evidenziatore sai che cosa fare; con l'interruttore non c'è nessun
«un pochino», e il consiglio non ti serve a niente. Per una rete, imparare vuol
dire ricevere consigli di questo genere e seguirli un pochino alla
volta: dove l'evidenziatore è diventato un interruttore, il modello smette di
imparare.

La radice descrive bene la grandezza dei punteggi finché i numeri delle liste
sono scelti a caso, cioè all'inizio, quando la rete non ha ancora imparato
niente. Dopo un po’ di addestramento i numeri delle liste smettono di essere
casuali, e la radice non descrive più con precisione la loro grandezza. La
divisione, dunque, non garantisce che l'interruttore non scatti: con numeri
abbastanza grandi scatta lo stesso, qualunque sia la lunghezza delle liste.
Elimina soltanto la dipendenza dalla lunghezza.

Tutti i punteggi si dividono per lo stesso numero, senza guardare quanto sia
grande ciascuno: le proporzioni fra i punteggi di una riga restano quelle di
prima, cambia solo quanto sono distanti fra loro, e con la distanza cambia
quanto il colore si concentra sul più alto.
`````

`````{tab} Superiore
La scala si applica ai punteggi grezzi prima della softmax:

$$
\tilde{\mathbf{Z}} = \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} .
$$

L'analisi dimensionale mostra subito che il fattore è ammissibile: $z_{ij}$ è
uno scalare, $\sqrt{d_k}$ è un numero puro e la softmax riceve in ingresso
degli scalari, quindi la divisione cambia la scala dei logit e non il tipo
dell'oggetto. Resta da capire perché si divida per *quel* numero.

Supponiamo che le componenti $q_c$ e $k_c$ abbiano media nulla e varianza
unitaria, e che siano indipendenti fra loro e al variare di $c$. Allora ogni
addendo del prodotto scalare ha varianza
$\mathbb{E}[q_c^2 k_c^2] - (\mathbb{E}[q_c]\,\mathbb{E}[k_c])^2 =
\mathbb{E}[q_c^2]\,\mathbb{E}[k_c^2] = 1$, dove la fattorizzazione del valore
atteso usa l'indipendenza fra $q_c$ e $k_c$. Poiché gli addendi sono
scorrelati al variare di $c$, le varianze si sommano:

$$
\operatorname{Var}\!\left(\sum_{c=1}^{d_k} q_c k_c\right) = d_k .
$$

[Dividere per $\sqrt{d_k}$ la riporta a 1]{.pt-matita}. La derivazione usa
dunque due indipendenze diverse, una per ciascun passaggio, e una terza
ipotesi che di solito resta implicita: tutto questo vale al più
all'inizializzazione. Anche allora, la varianza è unitaria solo se lo schema di
inizializzazione dei pesi la produce, mentre per eliminare la dipendenza da
$d_k$ basta una varianza comune qualsiasi. Non appena comincia l'addestramento,
poi, $\mathbf{W}^Q$ e $\mathbf{W}^K$ smettono di produrre componenti di
varianza fissata. Si tratta di ipotesi illustrative, e non di una descrizione
di ciò che fa un modello addestrato: l'articolo del 2017 le presenta in questi
termini {cite}`vaswani2017attention`.

Consideriamo ora che cosa eviti il fattore. Con logit di grande modulo la
softmax entra in regime saturo, con un peso vicino a 1 e gli altri vicini a 0.
In questo regime tutti i termini dello jacobiano della softmax,
$\partial a_i / \partial \tilde{z}_j = a_i(\delta_{ij} - a_j)$, tendono a
zero: il gradiente che arriva ai punteggi svanisce, e con esso svanisce il
gradiente diretto a $\mathbf{W}^Q$ e $\mathbf{W}^K$.

Il fattore non impedisce la saturazione: con componenti di varianza molto
maggiore di 1 la softmax satura lo stesso, a qualunque dimensione. Ne
elimina la dipendenza da $d_k$, e permette così di allargare le teste
senza che il regime cambi per questo solo motivo. Si noti che il fattore non
normalizza $\mathbf{Q}$ e $\mathbf{K}$ a vettori unitari: quella sarebbe
un'altra operazione, che cambierebbe i punteggi in modo diverso da riga a riga.
`````

## Le maschere: quali collegamenti sono permessi

Prima della softmax si può sommare alla matrice dei punteggi una **maschera**,
cioè una matrice della stessa forma che vale $0$ dove il collegamento è
permesso e $-\infty$ dove è vietato. [La somma deve avvenire prima della
softmax, e non dopo]{.pt-matita}, perché le due scelte danno risultati diversi.

`````{tab} Elementare
I divieti si segnano sul tabellone prima di cominciare a colorare: una croce
su una casella vuol dire che, per quella domanda, quella parola non si può
guardare. Il modo di segnarli è drastico e funziona benissimo: alla casella
vietata si dà un punteggio di meno infinito, cioè un punteggio così basso che
nessun altro può essere più basso. Quando poi si distribuisce il colore, a
quella casella ne tocca esattamente zero.

In pratica si incontrano divieti di tipo molto diverso. C'è il divieto di
guardare avanti: chi scrive una parola alla volta non può sbirciare le parole
che non ha ancora scritto, e tutto il triangolo sopra la diagonale del
tabellone è barrato. C'è il divieto di guardare il riempitivo: per elaborare
insieme frasi di lunghezza diversa le si allunga tutte con parole finte, fino
alla lunghezza della più lunga, e quelle parole finte non devono contare
niente. E c'è il divieto di guardare lontano, che serve a risparmiare calcoli:
ogni parola può guardare soltanto le vicine entro una certa distanza, e sul
tabellone resta aperta solo una striscia attorno alla diagonale.

L'errore più frequente è cancellare dopo aver colorato, cosa che sembra
equivalente a mettere le croci prima. Se distribuisci l'unità di colore su
tutte le caselle e poi cancelli quelle vietate, la somma della riga non è più
uno, ma soltanto il colore rimasto. Il miscuglio esce sbiadito in proporzione
al colore che hai buttato via, e se le caselle vietate si erano prese quasi
tutto, esce quasi bianco. Nessun segnale avverte dell'errore, e i calcoli
proseguono.

Sul divieto di guardare avanti c'è una finezza, che emerge quando il tabellone
non è quadrato. «Non guardare avanti» equivale a «cancella tutto sopra la
diagonale» solo se righe e colonne sono in corrispondenza uno a uno. Con una
riga sola e cento colonne la diagonale non ha alcun senso, e bisogna dire da
quale parte i due elenchi di parole sono allineati: quella riga è l'ultima
parola, e le cento colonne sono tutto il testo che la precede.
`````

`````{tab} Superiore
Sia $\mathbf{M} \in \{0, -\infty\}^{L \times S}$ la maschera additiva. Allora

$$
\mathbf{A} = \operatorname{softmax}\!\left(
\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M} \right),
$$

e poiché $e^{-\infty} = 0$, le posizioni vietate ricevono probabilità nulla,
mentre le altre restano normalizzate fra loro: la riga somma a 1 sulle sole
posizioni permesse. In questo modo il decoder del Transformer originale
realizza il mascheramento autoregressivo, ponendo a $-\infty$ i collegamenti
vietati prima della softmax {cite}`vaswani2017attention`.

Le maschere non si esauriscono nella causalità. Una maschera di padding
impedisce di prestare attenzione ai token di riempimento con cui si allineano
le sequenze di un batch; una maschera strutturata limita la connettività a
finestre locali o a blocchi, una famiglia di varianti che la {doc}`sezione sul
confronto coi modelli precedenti <confronti>` passa in rassegna. L'API
corrente di PyTorch accetta maschere booleane o additive in virgola mobile, e
tratta a parte la modalità causale.

Che mascherare dopo sia un errore si vede con una riga di algebra. Azzerare
$a_j$ dopo la softmax lascia $\sum_j a_j = 1 - \sum_{j \in \mathcal{F}} a_j$,
dove $\mathcal{F}$ è l'insieme delle posizioni vietate: l'uscita
$\sum_j a_j \mathbf{v}_j$ è allora un multiplo arbitrario, e minore di uno,
della media pesata voluta. Rinormalizzare a valle recupera i valori giusti
finché i calcoli restano in precisione piena, perché la softmax ristretta a un
sottoinsieme coincide con la softmax sull'intero insieme, rinormalizzata. I
logit vietati, però, continuano a entrare nel massimo e nella somma, e basta
che uno di essi sia abbastanza grande perché i termini permessi vadano in
underflow. A quel punto il denominatore è zero, e la rinormalizzazione
produce `nan`.

Lo stesso `nan` compare per un'altra strada anche con la maschera al posto
giusto. Una riga in cui tutte le posizioni sono vietate (per esempio la prima
posizione di riempimento, quando il padding sta a sinistra e la maschera è
causale) ha denominatore $\sum_j e^{-\infty} = 0$. La softmax scritta a mano
restituisce `nan`, che può propagarsi nel passo all'indietro; le
implementazioni di libreria trattano il caso a parte, e nelle versioni recenti
di PyTorch `scaled_dot_product_attention` su quella riga restituisce zeri (non
da sempre, e non su ogni backend). Per questo un confronto fra la versione
scritta a mano e quella di libreria diverge in quel punto.

Resta la finezza dell'allineamento, che il caso quadrato nasconde. Con
$L \neq S$ l'espressione «triangolare inferiore» è ambigua finché non si
dichiara quale colonna corrisponde a quale riga, e le convenzioni possibili
sono due: allineare il triangolo all'angolo in alto a sinistra della matrice,
oppure a quello in basso a destra. La decodifica con la cache richiede la
seconda: l'ultima riga di query vede tutte le $S$ colonne, e la riga $i$ vede
le prime $S - L + i$. PyTorch le distingue per nome, `LOWER_RIGHT` e
`UPPER_LEFT`, e il suo `is_causal=True` adotta l'allineamento in alto a
sinistra: con una riga di query e $S$ chiavi,
quella riga vede la sola posizione iniziale, il contrario di quanto serve a
generare. Costruire un triangolo $L \times S$, o abilitare
un'opzione dell'API, senza verificare quale delle due convenzioni venga
adottata, può togliere a una riga il contesto che le spetta, come in questo
caso, oppure, con l'errore opposto, portare il modello a prestare attenzione al
suo stesso futuro.
`````

## La softmax, riga per riga, e la miscela dei valori

Restano gli ultimi due passaggi, che trasformano la matrice dei punteggi in una
rappresentazione nuova: la softmax, applicata riga per riga, e la media dei
valori.

`````{tab} Elementare
Ogni riga del tabellone diventa, indipendentemente dalle altre, una
distribuzione di colore. Il procedimento si chiama softmax ed è una divisione
con un passaggio in più: si prende il numero $e = 2{,}718\ldots$, lo si eleva a
ciascun punteggio della riga, e si divide ciascun risultato per la somma di
tutti i risultati della stessa riga. Con tre punteggi, $2$, $1$ e $-1$, si
ottiene $e^2 = 7{,}39$, $e^1 = 2{,}72$ ed $e^{-1} = 0{,}37$, che sommati fanno
$10{,}48$. Le tre intensità sono allora $0{,}71$, $0{,}26$ e $0{,}04$, che
sommano a uno a meno degli arrotondamenti.

L'elevamento a potenza serve a due cose: impedisce che escano numeri negativi
(una parola non può contribuire in negativo) e allarga le differenze, così che
un punto di vantaggio pesi di più.

Che il colore si distribuisca per riga e non per colonna cambia il risultato,
come si vede immaginando il contrario. Per riga, ogni parola che fa una domanda
divide una propria unità di colore fra le parole che può guardare, e le
domande non si tolgono niente a vicenda. Per colonna accadrebbe l'inverso: ogni
parola avrebbe un'unità di attenzione *ricevuta* da spartire fra le parole che
la cercano, e due domande che vogliono la stessa parola dovrebbero
contendersela. È un'operazione che si può definire, ma descrive un'altra cosa.

Resta da fare la miscela vera e propria: le intensità dicono quanto prendere da
ogni parola, e ciò che si mescola è l'informazione che ciascuna consegna.
Prendi il 52% della lista di "gatto", il 24% di quella di "muro", e così via, e
somma. Il risultato è fatto della stessa stoffa delle informazioni consegnate,
non dei punteggi: i punteggi hanno deciso le proporzioni e poi sono spariti. Ne
segue un limite importante: [nessun dosaggio può produrre qualcosa che nelle
informazioni non c'era]{.pt-matita}. La miscela è l'unico punto in cui
l'informazione passa da una parola all'altra; tutto il resto serve a decidere
in quale quantità.
`````

`````{tab} Superiore
La softmax si applica lungo la dimensione delle chiavi, per ogni riga di query:

$$
A_{ij} = \frac{\exp(\tilde{z}_{ij} + M_{ij})}{\sum_{r=1}^{S} \exp(\tilde{z}_{ir} + M_{ir})},
\qquad A_{ij} \ge 0, \qquad \sum_{j=1}^{S} A_{ij} = 1 ,
$$

dove $\tilde{z}_{ij} = \mathbf{q}_i^\top \mathbf{k}_j/\sqrt{d_k}$ è il
punteggio scalato e $M_{ij}$ la maschera. Ogni riga di $\mathbf{A}$ è quindi
una distribuzione di probabilità sulle posizioni di chiave permesse per quella
query, e i suoi elementi si trovano indicati anche come $\alpha_{ij}$, la
notazione usata nella {numref}`fig-qkv` e nella letteratura a partire da
Bahdanau. Una softmax lungo le colonne normalizzerebbe fra le query invece che
fra le chiavi, e definirebbe un'operazione diversa: le righe non sommerebbero
più a 1, e l'uscita non sarebbe una media pesata.

L'aggregazione è il prodotto per i valori:

$$
\mathbf{o}_i = \sum_{j=1}^{S} A_{ij} \mathbf{v}_j , \qquad
\mathbf{O} = \mathbf{A}\mathbf{V} \in \mathbb{R}^{L \times d_v} .
$$

È facile trascurare questo prodotto, che però ha una proprietà importante:
$\mathbf{o}_i$ appartiene allo spazio dei valori, mai a quello dei punteggi, ed
essendo una combinazione convessa dei $\mathbf{v}_j$ sta nel loro inviluppo
convesso. [Una singola testa non può generare direzioni che i valori non
contengano già]{.pt-matita}; può solo scegliere come combinare i valori in
funzione del contenuto, e cambiare la scelta a ogni posizione.

Nell'attenzione a più teste la proprietà vale per ciascuna testa: l'uscita di
ogni testa è una media convessa dei suoi valori, con pesi suoi, e la proiezione
$\mathbf{W}^O$ che ricompone le uscite è lineare. Ne segue che l'uscita dello
strato resta nel sottospazio generato dai valori di tutte le teste, proiettati.
Ciò che le teste aggiungono è un mescolamento diverso per ogni sottospazio.

Fissati i coefficienti, la combinazione dei valori è lineare. La non-linearità
nasce da come i coefficienti dipendono dall'ingresso, e dal fatto che li si
moltiplica per valori che dipendono anch'essi dall'ingresso.

Il costo si concentra nei due prodotti fra matrici: $\mathbf{Q}\mathbf{K}^\top$
richiede $L\,S\,d_k$ moltiplicazioni, ciascuna con la sua somma, e
$\mathbf{A}\mathbf{V}$ altre $L\,S\,d_v$. Un'implementazione diretta tiene
poi in memoria l'intera matrice dei punteggi, $L \times S$ numeri. Con
$L = S = n$ il tempo cresce come $n^2 d_k$ per testa, cioè come
$O(n^2 h\,d_k)$ sommando le teste, che è $O(n^2 d_{\text{model}})$ con la
scelta usuale $d_k = d_{\text{model}}/h$; la memoria cresce come $n^2$. Sono i
costi che il {doc}`confronto coi modelli precedenti <confronti>` mette accanto
a quelli delle reti ricorrenti.

I pesi $\mathbf{A}$ restano una quantità intermedia. Scambiarli per l'uscita
dello strato è un errore ricorrente, che la {doc}`sezione sull'attenzione in
pratica <attenzione-in-pratica>` riprende insieme ad altri della stessa
famiglia.
`````

## L'attenzione con i numeri: tre token a mano

Tutti i passaggi descritti si riassumono in una sola formula, che l'articolo
del 2017 chiama *scaled dot-product attention*:

$$
\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) =
\operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} +
\mathbf{M}\right)\mathbf{V},
$$

dove la softmax si applica riga per riga. I passaggi sono, nell'ordine, i
punteggi, la scala, la maschera, la softmax e la media dei valori. Rifacciamo
ora il calcolo a mano su una frase di tre token, "il", "gatto" e "salta". I
vettori hanno due soli numeri ciascuno ($d_k = d_v = 2$), e la maschera è
quella che vieta di guardare avanti, detta *causale*: ogni token vede sé stesso
e quelli che lo precedono. Query e chiavi sono scelte in modo che "salta"
cerchi sullo stesso asse su cui "gatto" si fa trovare.

```python
import torch

Q = torch.tensor([[0., 1.],      # il
                  [0., 1.],      # gatto
                  [2., 0.]])     # salta: cerca sul primo asse
K = torch.tensor([[1., 0.],      # il
                  [2., 0.],      # gatto: si fa trovare sul primo asse
                  [0., 1.]])     # salta
V = torch.tensor([[1., 0.],      # l'informazione che ciascuna consegna
                  [0., 2.],
                  [1., 1.]])
d_k = Q.shape[1]

punteggi = Q @ K.T                                  # 1) la matrice L x S
scalati = punteggi / d_k**0.5                       # 2) la scala
vietato = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
mascherati = scalati.masked_fill(vietato, float("-inf"))   # 3) la maschera
pesi = torch.softmax(mascherati, dim=-1)            # 4) softmax per riga
uscita = pesi @ V                                   # 5) la miscela

print("punteggi grezzi\n", punteggi)
print("dopo la scala\n", scalati.round(decimals=4))
print("pesi\n", pesi.round(decimals=4))
print("somme di riga", pesi.sum(dim=-1))
print("uscita\n", uscita.round(decimals=4))
```

```text
punteggi grezzi
 tensor([[0., 0., 1.],
        [0., 0., 1.],
        [2., 4., 0.]])
dopo la scala
 tensor([[0.0000, 0.0000, 0.7071],
        [0.0000, 0.0000, 0.7071],
        [1.4142, 2.8284, 0.0000]])
pesi
 tensor([[1.0000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000],
        [0.1867, 0.7679, 0.0454]])
somme di riga tensor([1., 1., 1.])
uscita
 tensor([[1.0000, 0.0000],
        [0.5000, 1.0000],
        [0.2321, 1.5812]])
```

Le tre righe si leggono una alla volta, e solo la terza richiede una
calcolatrice. La prima posizione vede solo sé stessa: ha peso 1 su una sola
colonna, e la sua uscita $(1{,}00;\ 0{,}00)$ coincide con il suo valore. La
seconda ha davanti due punteggi uguali, quindi pesi $\tfrac{1}{2}$ e
$\tfrac{1}{2}$, e la sua uscita è la media dei due valori,
$\tfrac{1}{2}(1;\ 0) + \tfrac{1}{2}(0;\ 2) = (0{,}50;\ 1{,}00)$.

Nella terza riga, la query di "salta", $(2;\ 0)$,
confrontata con le chiavi di "il", $(1;\ 0)$, e di "gatto", $(2;\ 0)$, dà i
punteggi $2$ e $4$, che dopo la scala diventano $1{,}414$ e $2{,}828$. La
softmax li trasforma in $0{,}19$ e $0{,}77$, e il resto, cinque centesimi, va
a "salta" stessa. "Salta" dà a "gatto" più di tre quarti del peso, e la sua
uscita $(0{,}23;\ 1{,}58)$ pende verso il valore di "gatto", che era
$(0;\ 2)$.

I numeri mostrano un dettaglio che nella formula non si vede: nell'uscita non
c'è traccia dei punteggi, che hanno deciso i pesi e poi sono spariti. La terza
riga, peraltro, resta una miscela: "gatto" pesa molto, ma l'uscita non è una
copia del suo valore, perché anche le altre due posizioni contribuiscono con la
loro parte.

Con gli stessi numeri si vedono anche i due errori discussi a proposito della
scala e delle maschere. Togliendo la scala, i punteggi restano $2$ e $4$
invece di $1{,}414$ e $2{,}828$, e il peso di "gatto" sale da $0{,}77$ a
$0{,}87$; spostando la maschera dopo la softmax, la riga smette di sommare a
uno.

```python
# senza la scala: la stessa riga, più concentrata
senza_scala = torch.softmax(punteggi.masked_fill(vietato, float("-inf")), -1)
print("terza riga con la scala   ", pesi[2].round(decimals=4))
print("terza riga senza la scala ", senza_scala[2].round(decimals=4))

# la maschera dopo la softmax, su una riga con un punteggio vietato alto
riga = torch.tensor([[1., 2., 60.]])
fuori = torch.tensor([[False, False, True]])
prima = torch.softmax(riga.masked_fill(fuori, float("-inf")), dim=-1)
dopo = torch.softmax(riga, dim=-1).masked_fill(fuori, 0.)
print("maschera prima:", prima.round(decimals=4), "somma", float(prima.sum()))
print("maschera dopo: ", dopo.round(decimals=4), "somma", float(dopo.sum()))
print("dopo, rinormalizzata:", (dopo / dopo.sum()).round(decimals=4))

# lo stesso con il punteggio vietato a 200: i permessi vanno in underflow
riga_200 = torch.tensor([[1., 2., 200.]])
dopo_200 = torch.softmax(riga_200, dim=-1).masked_fill(fuori, 0.)
print("con 200, somma", float(dopo_200.sum()),
      "e rinormalizzata", dopo_200 / dopo_200.sum())
```

```text
terza riga con la scala    tensor([0.1867, 0.7679, 0.0454])
terza riga senza la scala  tensor([0.1173, 0.8668, 0.0159])
maschera prima: tensor([[0.2689, 0.7311, 0.0000]]) somma 1.0
maschera dopo:  tensor([[0., 0., 0.]]) somma 8.850501050313119e-26
dopo, rinormalizzata: tensor([[0.2689, 0.7311, 0.0000]])
con 200, somma 0.0 e rinormalizzata tensor([[nan, nan, nan]])
```

La riga mascherata dopo la softmax somma a $8{,}9 \cdot 10^{-26}$ invece che a
uno, e l'uscita che ne deriva è di fatto azzerata. Con questi numeri,
rinormalizzare la riga recupera i valori giusti. Il punteggio vietato, però,
continua a entrare nel calcolo, e se lo si porta da $60$ a $200$ i termini
permessi scendono sotto il più piccolo numero rappresentabile: la somma si
azzera, e la rinormalizzazione restituisce `nan` (*not a number*, il valore
con cui il computer segnala un calcolo senza risultato, qui zero diviso zero).
Il divieto scritto prima della softmax non ha nessuno di questi due problemi.

## Auto-attenzione e attenzione incrociata

La formula non richiede da nessuna parte che $\mathbf{Q}$, $\mathbf{K}$ e
$\mathbf{V}$ provengano dalla stessa sequenza, e da questa libertà nascono due
usi distinti, che il Transformer del 2017 impiega entrambi. Nella
**self-attention** (auto-attenzione) query, chiavi e valori provengono tutti
dalla stessa sequenza: ogni parola pesa tutte le altre della propria frase, e
anche sé stessa. Nella **cross-attention** (attenzione incrociata) le query
provengono da una sequenza, e chiavi e valori da un'altra. È il caso del
traduttore che, mentre scrive la frase italiana, torna a rileggere quella
inglese: la frase in scrittura pone le domande, e quella già letta fornisce le
risposte.

| | query da | chiavi e valori da | collegamenti permessi |
|---|---|---|---|
| self-attention | la sequenza stessa | la sequenza stessa | tutte le posizioni |
| cross-attention | quella che si scrive | quella letta | tutte quelle lette |
| self-attention causale | la sequenza stessa | la sequenza stessa | sé stessa e quelle prima |

Nell'uso corrente si confondono spesso due parole che la tabella tiene separate.
«Self-attention» dice da dove provengono query, chiavi e valori; [«causale»
dice quali collegamenti sono permessi, cioè è una proprietà della
maschera]{.pt-matita}: ogni posizione vede soltanto sé stessa e quelle che la
precedono, come chi scrive una parola alla volta. Una self-attention può essere
bidirezionale, come nell'encoder, oppure causale, come nel decoder, e resta
self-attention in tutti e due i casi. Chi chiama causale ogni self-attention
cerca una maschera anche nell'encoder, dove non c'è; chi la crede sempre
bidirezionale non vede quella del decoder.

## Multi-Head Attention: più letture in parallelo

Con una sola attenzione, ogni posizione dispone di un solo insieme di pesi per
riassumere tutti i tipi di relazione con le altre: chi compie l'azione, che
cosa la qualifica, chi sta vicino a chi. Il Transformer ne esegue $h$ in
parallelo, ciascuna con le proprie proiezioni di query, chiavi e
valori: è la *multi-head attention*, e ciascuna delle $h$ attenzioni si chiama
testa.

`````{tab} Elementare
Sulla stessa frase lavorano più lettori, ognuno con un evidenziatore di colore
diverso e un interesse diverso: uno segna chi compie l'azione, un altro i
legami di significato ("nero" e "gatto" vanno insieme perché l'uno è il colore
dell'altro), un altro ancora chi sta vicino a chi nella frase. Ogni lettore
costruisce le proprie tre versioni di ogni parola, la domanda, l'etichetta e
l'informazione da consegnare, con tabelle di numeri tutte sue. Da qui
nasce la differenza fra un lettore e l'altro: con tabelle diverse, ciascun
lettore evidenzia la stessa frase in modo diverso.

Ogni lettore consegna la propria versione arricchita della parola, e a questo
punto le liste sono tante quanti i lettori: otto, nel Transformer originale,
invece di una. Per tornare a una lista sola, ogni lettore lavora fin
dall'inizio su liste corte, lunghe un ottavo di quelle intere: mettendole una
in coda all'altra si ottiene di nuovo una lista lunga quanto quella di
partenza, perché otto ottavi fanno uno. Resta un ultimo passaggio, una tabella
che non cambia la lunghezza ma mescola fra loro i contributi degli otto
lettori, così che l'informazione di ciascuno arrivi in tutta la lista e non
solo nel proprio ottavo. [Alla fine il costo supera di poco quello di un solo
lettore che lavori su liste intere]{.pt-matita}, a causa di quell'ultima
tabella.

Nel gergo ogni lettore si chiama **testa** di attenzione, per ragioni che
nessuno ricorda più. Perché otto e non nove? Perché funzionava: è una scelta
sperimentale, non una legge di natura, e i modelli venuti dopo usano numeri
diversi.

Anche gli interessi dei lettori nascono dall'addestramento, come tutto il
resto: nessuno assegna un compito a un lettore piuttosto che a un altro. Chi
ha esaminato le teste di un modello già addestrato ne ha trovate alcune con una
funzione riconoscibile e altre senza una funzione precisa, e la divisione dei
compiti si vede solo in parte.
`````

`````{tab} Superiore
La **Multi-Head Attention** esegue $h$ attenzioni indipendenti in sottospazi
distinti e ne ricompone gli esiti:

$$
\text{MultiHead}(\mathbf{X}) =
\text{Concat}(\text{head}_1, \ldots, \text{head}_h)\,\mathbf{W}^O
$$

dove $\text{head}_i = \text{Attention}(\mathbf{X}\mathbf{W}_i^Q,
\mathbf{X}\mathbf{W}_i^K, \mathbf{X}\mathbf{W}_i^V)$. L'argomento sono le
rappresentazioni in ingresso, e non le matrici $\mathbf{Q}$, $\mathbf{K}$,
$\mathbf{V}$ già proiettate, che verrebbero proiettate due volte, e con forme
incompatibili. Nella cross-attention le query partono da un flusso e chiavi e
valori dall'altro, cioè $\text{head}_i =
\text{Attention}(\mathbf{Y}\mathbf{W}_i^Q, \mathbf{X}\mathbf{W}_i^K,
\mathbf{X}\mathbf{W}_i^V)$, e il resto non cambia. Le matrici apprese sono
$\mathbf{W}_i^Q, \mathbf{W}_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$,
$\mathbf{W}_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ e
$\mathbf{W}^O \in \mathbb{R}^{h\,d_v \times d_{\text{model}}}$; quest'ultima
riporta l'uscita alla larghezza dell'ingresso, qualunque sia $d_v$.

Nel Transformer originale $h = 8$ e, con $d_{\text{model}} = 512$, ogni testa
lavora in dimensione $d_k = d_v = d_{\text{model}}/h = 64$, così che la
concatenazione abbia già la larghezza dell'ingresso. A $d_{\text{model}}$
fissato, aumentare il numero di teste non moltiplica per $h$ il costo di
un'attenzione a dimensione piena, perché ogni testa è più stretta. [Il costo
complessivo resta paragonabile a quello di una singola attenzione a dimensione
piena]{.pt-matita}, e anche il numero di parametri non dipende da $h$: le
proiezioni delle $h$ teste ne hanno $3\,h\,d_{\text{model}}\,d_k =
3\,d_{\text{model}}^2$, e $\mathbf{W}^O$ altri $d_{\text{model}}^2$, cioè
$4\,d_{\text{model}}^2$ in tutto.

Nelle prove dell'articolo (Tabella 3, righe A), a costo di calcolo costante, il
BLEU misurato sui dati di sviluppo passa da $24{,}9$ con $h = 1$ a $25{,}8$ con
$h = 8$ e con $h = 16$, e scende a $25{,}4$ con $h = 32$. Una testa sola,
dunque, rende meno, ma rendono meno anche troppe teste strette.

Quanto alla specializzazione, il modello può dedicare teste diverse a relazioni
diverse (sintattiche, semantiche, posizionali), e l'analisi delle teste
addestrate lo conferma in parte. In BERT alcune teste hanno un ruolo
riconoscibile, come seguire il complemento oggetto di un verbo o tornare a una
menzione precedente della stessa entità {cite}`clark2019what`. Nei modelli di
traduzione, poi, poche teste svolgono gran parte del lavoro, mentre molte altre
si possono togliere con perdite trascurabili
{cite}`voita2019analyzing,michel2019sixteen`.

Le teste di un modello reale vanno interpretate con cautela, perché la loro
specializzazione è emergente: nessun vincolo impone a una testa di
rappresentare un concetto preciso e nominabile, e trovarne alcune con una
funzione definita non autorizza a cercare un'etichetta per tutte.
`````

## L'attenzione, da sola, non ha ordine

Nella formula dell'attenzione la posizione dei token non compare mai. Ogni riga
di $\mathbf{Q}$ viene confrontata con ogni riga di $\mathbf{K}$ senza che nulla
indichi quale venga prima: la self-attention senza maschera è **equivariante
rispetto alle permutazioni**, cioè se si rimescolano le parole in ingresso le
uscite si rimescolano allo stesso modo, senza che i loro valori cambino. [Per
l'attenzione, «Il gatto morde il cane» e «Il cane morde il gatto» sono lo
stesso insieme di parole]{.pt-matita}.

`````{tab} Elementare
Si prendono le parole di «Il gatto morde il cane» e si rimescolano come carte,
fino a ottenere «Il cane morde il gatto». Ogni parola si porta dietro le sue
tre versioni, la domanda, l'etichetta e l'informazione, perché queste
nascono dalla parola presa in sé, senza guardare dove si trova. Sul tabellone
righe e colonne cambiano di posto, ma i numeri nelle caselle restano gli
stessi: "gatto" contro "morde" dà lo stesso punteggio in qualunque punto della
fila si trovino le due parole. Ogni riga si colora senza guardare le altre,
quindi anche il colore si limita a spostarsi, e ogni parola esce con lo stesso
miscuglio di prima, soltanto in un altro posto della fila. "Gatto" esce
identico sia che faccia da soggetto sia che faccia da complemento: da sola,
l'attenzione non vede chi morde chi.

Fa eccezione il divieto di guardare avanti. Se ogni parola può guardare
soltanto sé stessa e quelle che la precedono, la prima parola ne guarda una, la
decima ne guarda dieci, e contando le parole che vede, ogni parola può ricavare
a che punto della frase si trova. I modelli che scrivono una parola
alla volta lo scoprono da soli, mentre chi legge tutta la frase insieme non ha
nemmeno questo appiglio.
`````

`````{tab} Superiore
La dimostrazione è breve. Permutare le righe di $\mathbf{X}$ con una matrice di
permutazione $\mathbf{P}$ permuta allo stesso modo quelle di $\mathbf{Q}$,
$\mathbf{K}$ e $\mathbf{V}$, perché le proiezioni agiscono riga per riga. I
punteggi diventano allora $\mathbf{P}\tilde{\mathbf{Z}}\mathbf{P}^\top$: gli
stessi numeri, con righe e colonne permutate. La softmax opera riga per
riga, e la permutazione la attraversa invariata, quindi i pesi diventano
$\mathbf{P}\mathbf{A}\mathbf{P}^\top$. Nel prodotto finale, poi, la
permutazione si conserva:

$$
(\mathbf{P}\mathbf{A}\mathbf{P}^\top)(\mathbf{P}\mathbf{V}) =
\mathbf{P}\mathbf{A}\mathbf{V},
$$

perché una matrice di permutazione è ortogonale e $\mathbf{P}^\top\mathbf{P}$ è
l'identità. Le righe dell'uscita si permutano come quelle dell'ingresso, e
nient'altro cambia.

Osserviamo che la maschera causale rompe la simmetria, e con essa introduce un
segnale di posizione indiretto: la riga $i$ fa la media di $i$ soli vettori. Un
modello causale addestrato senza alcuna codifica esplicita impara comunque dove
si trova, con ogni probabilità da quel conteggio {cite}`haviv2022transformer`,
come ha già notato la {doc}`matematica di un modello linguistico
</Matematica/matematica-llm>`. Un encoder bidirezionale non dispone nemmeno di
questo segnale.
`````

L'ordine va quindi reintrodotto dall'esterno, e il Transformer del 2017 lo fa
sommando alle rappresentazioni un segnale che dipende dalla posizione, la
codifica posizionale. La codifica non fa parte dell'attenzione: modifica le
rappresentazioni, oppure l'interazione fra query e chiavi, in modo che
l'attenzione possa usare la posizione, e anche nei modelli causali resta il
modo diretto di fornire l'ordine. La {doc}`sezione sulla struttura del
Transformer <architettura>`, che costruisce il blocco completo, descrive come
si calcolava la codifica nel 2017 e come si calcola oggi (con una rotazione di
query e chiavi, la RoPE, *rotary position embedding*).

## Dove va a finire l'attenzione: encoder e decoder

L'attenzione è un componente, e va inserita in un **blocco**, la struttura che
il Transformer ripete lungo tutta la rete, sempre con la stessa forma e con
parametri propri a ogni ripetizione. L'encoder, la parte che legge, è una pila
di blocchi che trasforma la frase d'ingresso in una sequenza di
rappresentazioni, una per token. Il decoder, la parte che scrive, è un'altra
pila, con un passaggio in più in ogni blocco, e produce l'uscita (una
traduzione, una risposta) un token alla volta. Il passaggio in più è la
cross-attention, con cui il decoder consulta le rappresentazioni dell'encoder.

Una pila di blocchi è una rete profonda in senso letterale: i blocchi stanno
uno sopra l'altro, a decine, e nei modelli più grandi sono più di cento.
Impilarli, però, non basta: [ogni blocco porta con sé due accorgimenti che
servono soltanto a rendere la pila addestrabile]{.pt-matita}.

`````{tab} Elementare
La pila è un palazzo, e ogni blocco è un piano, fatto come tutti gli altri. A
ogni piano ci sono due stanze: nella prima le parole si guardano fra loro con
l'attenzione, nella seconda ciascuna fa un lavoro a parte, per conto suo. La
lista di numeri di ogni parola entra in una stanza, passa attraverso i calcoli
e ne esce cambiata. Accanto alle stanze corre un corrimano, dritto dalla cima
al fondo del palazzo: lungo il corrimano la stessa lista sale intatta, senza
entrare in nessuna stanza, e all'uscita di ogni stanza si somma, numero per
numero, alla lista che dalla stanza è uscita. Questa via laterale si chiama
**scorciatoia**.

La lista che sale lungo la scorciatoia arriva in cima senza perdere per strada
ciò che portava, ma la scorciatoia serve soprattutto a chi scende. Quando la
rete scopre di aver sbagliato, dall'ultimo piano parte un messaggio che dice di
quanto e in quale direzione correggere i calcoli, e quel messaggio deve
arrivare fino ai primi piani. Se passa per le stanze, a ogni piano viene
moltiplicato per i numeri di quel piano, che di solito sono un po’ minori di
uno. Se a ogni piano ne restano nove decimi, dopo cinquanta piani rimane lo
$0{,}5\%$ del messaggio, cioè quasi niente, e i piani bassi smettono di
imparare. Lungo il
corrimano, invece, il messaggio scende senza attraversare i calcoli, e arriva
in fondo ancora leggibile.

Il secondo accorgimento è una bilancia, la **taratura**. Piano dopo piano i
numeri crescono o calano senza controllo, qui tutti enormi, là tutti
minuscoli, e una rete in cui circolano valori fuori misura smette di imparare.
Per questo la lista si riporta su una scala standard: si sottrae a tutti i
numeri la loro media, così il centro cade sullo zero, e poi li si divide tutti
per quanto sono sparpagliati, così la larghezza è sempre la stessa. La bilancia
non cambia che cosa si sta pesando: fa solo in modo che tutti i numeri si
leggano sulla stessa scala. Dopo la pesata ogni numero viene moltiplicato
per un suo fattore, imparato durante l'addestramento, con cui la rete
allarga o restringe di nuovo la scala dove le conviene.

Nel palazzo del 2017 le bilance stanno sul corrimano, una subito dopo ogni
punto in cui le due liste si sommano. Chi scende ne attraversa una a ogni
somma, cioè due volte per piano, una per stanza, e il corrimano non è libero
fino in fondo. Lo si vedeva dall'addestramento, che all'inizio era delicato:
bisognava cominciare con ritocchi piccolissimi, aumentarli gradualmente per
qualche migliaio di passi e solo dopo tornare a ridurli, altrimenti la pila
diventava instabile già alle prime correzioni. I modelli venuti dopo hanno
spostato le bilance all'ingresso delle stanze: il corrimano è tornato libero da
cima a fondo, e quella partenza cauta è diventata meno necessaria.

Anche la pesata, nel frattempo, si è semplificata. Nella maggior parte dei
modelli linguistici di oggi non si sottrae nemmeno la media: si divide soltanto
per la grandezza tipica dei numeri della lista, e poi si moltiplica per i
fattori imparati. A ogni piano c'è così un calcolo in meno, e la pila resta
stabile lo stesso.
`````

`````{tab} Superiore
I due accorgimenti sono le **connessioni residue** (*residual connection*) e la
**layer normalization**, combinate nella forma

$$
\text{LayerNorm}\big(\mathbf{x} + \text{SubLayer}(\mathbf{x})\big)
$$

attorno a ogni sotto-strato (attenzione o feed-forward). La connessione
residua, la stessa idea delle ResNet introdotta nelle {doc}`architetture
storiche del deep learning </DeepLearning/architetture-storiche>`, offre al
gradiente un cammino quasi diretto verso gli strati iniziali, e ne contrasta
così lo svanimento. La layer normalization {cite}`ba2016layer`
standardizza ogni vettore sulle sue coordinate, token per token, senza
considerare il resto del batch:

$$
\text{LayerNorm}(\mathbf{x}) = \boldsymbol{\gamma} \odot
\frac{\mathbf{x} - \mu\,\mathbf{1}}{\sqrt{\sigma^2 + \epsilon}} + \boldsymbol{\beta},
\qquad \mu = \frac{1}{d}\sum_{c=1}^{d} x_c, \qquad
\sigma^2 = \frac{1}{d}\sum_{c=1}^{d} (x_c - \mu)^2 ,
$$

dove $d = d_{\text{model}}$, $c$ corre sulle coordinate, $\boldsymbol{\gamma},
\boldsymbol{\beta} \in \mathbb{R}^d$ sono guadagno e traslazione appresi ed
$\epsilon$ è una costante piccola che evita la divisione per zero. Poiché non
usa statistiche del batch, la layer normalization si comporta allo stesso modo
in addestramento e in inferenza, e con sequenze di lunghezza qualsiasi, a
differenza della batch normalization; rende inoltre l'addestramento meno
sensibile al learning rate e all'inizializzazione.

Il cammino della connessione residua, però, è diretto solo in parte. In questa
formulazione, detta *Post-LN* e adottata nel 2017, la normalizzazione sta sul
cammino della connessione residua, e il gradiente la attraversa a ogni
sotto-strato. I
modelli successivi la spostano prima del sotto-strato, $\mathbf{x} +
\text{SubLayer}(\text{LayerNorm}(\mathbf{x}))$, nella disposizione detta
*Pre-LN*, che richiede una normalizzazione finale dopo l'ultimo blocco (GPT-2
la aggiunge esplicitamente); con questa disposizione il cammino identità non
attraversa più alcuna normalizzazione. Xiong e colleghi {cite}`xiong2020layer`
spiegano con la teoria del campo medio perché lo spostamento conta: nel
Post-LN, all'inizializzazione, i gradienti attesi dei parametri vicini
all'uscita sono grandi, e con un learning rate alto l'addestramento diventa
instabile; nel Pre-LN, invece, restano controllati.

Secondo questa analisi, la stessa ragione spiega perché l'articolo del 2017
avesse bisogno di un riscaldamento del learning rate (*warmup*), che al passo
$s$ vale

$$
\eta(s) = d_{\text{model}}^{-1/2}\,\min\!\big(s^{-1/2},\; s \cdot 4000^{-3/2}\big),
$$

cioè cresce linearmente per i primi 4000 passi e poi decresce come $s^{-1/2}$
{cite}`vaswani2017attention`. Con il Pre-LN il riscaldamento si può eliminare
{cite}`xiong2020layer`, anche se molti grandi modelli linguistici recenti, pur
adottando questa disposizione, ne usano comunque uno breve.

Nei modelli linguistici recenti si è semplificata anche la normalizzazione: al
posto della LayerNorm si usa quasi sempre la **RMSNorm** {cite}`zhang2019root`,
che non sottrae la media e non ha bias. La RMSNorm divide il vettore per la sua
radice quadratica media e lo riscala con un guadagno appreso,
$\mathbf{x} \mapsto \boldsymbol{\gamma} \odot \mathbf{x}/\mathrm{RMS}(\mathbf{x})$
con $\mathrm{RMS}(\mathbf{x}) = \sqrt{\tfrac{1}{d}\sum_c x_c^2 + \epsilon}$.
Richiede meno operazioni per strato e offre, in pratica, la stessa stabilità.
`````

```{figure} ../figures/corrimano-e-taratura.svg
:name: fig-corrimano-taratura
:alt: "Due torri affiancate, ciascuna con 2 blocchi da 2 sotto-strati. In ognuna una retta verticale, la scorciatoia, va dall'ingresso in fondo all'uscita in cima, e da essa si stacca a ogni sotto-strato un ramo che attraversa un riquadro («attenzione» o «lavoro a parte») e rientra in una sommatoria segnata con un più. A sinistra, intestata «post-LN, il montaggio del 2017» e «LayerNorm(x + Sub(x))», una taratura sta sulla scorciatoia subito sopra ogni sommatoria e la interrompe 4 volte. A destra, intestata «pre-LN, i modelli di oggi» e «x + Sub(LayerNorm(x))», le tarature stanno sui rami all'ingresso dei sotto-strati e la scorciatoia corre intera dall'alto in basso. Un pallino, il gradiente, scende lungo le due scorciatoie. In fondo il totale: in una pila da 96 blocchi sono 192 interruzioni contro nessuna."
:width: 92%

Gli stessi tre pezzi, montati in due modi. A sinistra la taratura sta sulla
scorciatoia, e il gradiente che scende la attraversa a ogni somma: quattro
volte nei due blocchi disegnati, centonovantadue in una pila da novantasei. A
destra è stata spostata all'ingresso dei sotto-strati, e la scorciatoia corre
intera dall'alto in basso.
```

Nei grandi modelli di oggi i blocchi vanno da sessanta a più di cento, e una
pila così profonda non si addestra senza la connessione residua e la
normalizzazione, disposte come nella {numref}`fig-corrimano-taratura`.

```{admonition} Un cantiere parallelo: le reti a memoria
:class: note
Interrogare un archivio con una domanda, pesare quanto ciascun elemento
risponde alla domanda e restituire la media pesata di ciò che gli elementi
contengono: questa struttura è stata costruita prima dei Transformer, e per un
altro scopo.

Nel 2014 le **memory network** {cite}`weston2015memory` affrontavano il
problema di far ragionare una rete su un elenco di fatti, con storie costruite
apposta perché un fatto solo non bastasse. Ne è un esempio, accorciato, la
storia «Giovanni è andato in ufficio. Giovanni ha posato il latte. Giovanni è
andato in bagno. Dov'è il latte?», dove per rispondere «in ufficio» servono i
primi due fatti, e nessuno dei due basta da solo. La rete teneva i fatti in un
archivio a parte, separato dai parametri appresi, e vi attingeva due volte di
seguito, la seconda con il fatto trovato al primo passaggio: sono gli *hop*, i
passi di lettura. In quella prima versione, però, la scelta era netta (si
prendeva *un* fatto, il più somigliante), e per addestrare la rete bisognava
indicarle, esempio per esempio, quali fossero i fatti giusti.

Il passo che qui interessa arriva l'anno dopo, con le *end-to-end memory
network* {cite}`sukhbaatar2015end`, che sostituiscono la scelta netta con una
softmax. La domanda viene confrontata con tutti i fatti, i punteggi diventano
pesi, e la lettura dell'archivio è la media dei fatti pesata con quei pesi. Gli
hop restano, ma ora ogni fatto contribuisce, il gradiente attraversa anche la
lettura dell'archivio, e la rete impara quali fatti usare.

Quella lettura pesata *è* l'attenzione, con l'archivio al posto della frase. Le
due strade sono partite quasi insieme: l'attenzione per la traduzione è del
settembre 2014, le memory network dell'ottobre, e queste ultime citano la prima
fra i lavori affini, non fra i propri fondamenti. La versione end-to-end, del
marzo 2015, si presenta invece come un'estensione del modello di Bahdanau, con
più passi di lettura per ogni parola prodotta.

Ciò che distingue le reti a memoria è dunque l'archivio tenuto fuori dai
parametri e consultato al momento della domanda. La stessa separazione
ricompare, cinque anni dopo, nei sistemi che cercano documenti prima di
rispondere, i RAG della {doc}`sezione sul retrieval <rag>`.
```

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- L’attenzione rilegge la frase con un evidenziatore: per capire una parola, dà
  a ogni parola della frase, compresa quella da capire, un'intensità di colore
  e ne mescola le informazioni in quella proporzione. L'evidenziatore decide
  quanto conta ogni parola, nel miscuglio entra l'informazione che ciascuna
  porta, e la rete tiene separate le due cose.
- Le intensità cambiano da una frase all'altra: su miliardi di esempi, la rete
  impara soltanto il criterio con cui assegnare il colore.
- Ogni parola si presenta in tre versioni, la query (la domanda che fa), la
  chiave (l'etichetta con cui si fa trovare) e il valore (l'informazione che
  consegna), e le tre versioni cambiano da un piano all'altro del modello.
- Quando le parole guardano la propria frase si parla di self-attention;
  quando la frase che si sta scrivendo guarda quella già letta, come in un
  traduttore, si parla di cross-attention.
- Il tabellone dei punteggi non è per forza quadrato: nella traduzione, e
  quando il modello scrive una parola alla volta, chi chiede e chi risponde
  sono due elenchi di parole di lunghezza diversa.
- I divieti (non guardare avanti, non guardare il riempitivo) si scrivono
  prima di distribuire il colore: colorare e poi cancellare lascia una riga che
  non somma più a uno, e un miscuglio sbiadito.
- I punteggi si dividono per la radice della lunghezza delle liste, in modo che
  con liste lunghe l'evidenziatore non diventi un interruttore, che non si può
  correggere un pochino alla volta. Con numeri abbastanza grandi, però,
  l'interruttore scatta comunque.
- Più evidenziatori lavorano in parallelo, ognuno attento a un tipo di legame:
  sono le teste di attenzione, otto nel Transformer del 2017.
- Da sola, l'attenzione non sa che cosa viene prima e che cosa viene dopo:
  l'ordine va aggiunto dall'esterno. Fa eccezione il divieto di guardare
  avanti, che le dà un indizio: ogni parola può contare quante parole vede.
- Attorno a ogni stanza di ogni piano ci sono una scorciatoia, che lascia
  passare l'informazione intatta e riporta indietro la correzione degli
  errori, e una taratura, che rimette i numeri su una scala standard. Senza
  scorciatoia e taratura i palazzi alti non si addestrano, e conta anche dove
  sta la taratura: nel 2017 stava sul corrimano, mentre i modelli venuti dopo
  l'hanno spostata all'ingresso delle stanze.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- L’attenzione costruisce, per ogni posizione di query, una rappresentazione
  contestuale: $\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k} +
  \mathbf{M})\,\mathbf{V}$, cioè la media dei valori pesata dalle affinità fra
  query e chiavi. La chiave determina il peso, il valore fornisce il contenuto,
  e l'uscita di ogni testa resta nell'inviluppo convesso dei suoi valori.
- Le forme: $\mathbf{Q} \in \mathbb{R}^{L \times d_k}$,
  $\mathbf{K} \in \mathbb{R}^{S \times d_k}$,
  $\mathbf{V} \in \mathbb{R}^{S \times d_v}$, punteggi e pesi
  $L \times S$, uscita $L \times d_v$. L'uguaglianza $L = S$ vale nella
  self-attention su una sequenza intera, e non oltre: assumere una matrice
  quadrata produce errori nella cross-attention e nella decodifica con la
  cache.
- $\mathbf{Q}$, $\mathbf{K}$ e $\mathbf{V}$ sono proiezioni apprese
  ($\mathbf{X}\mathbf{W}^Q$ e le altre due), diverse per strato e per testa, non
  ruoli semantici fissi. Poiché $\mathbf{W}^Q\mathbf{W}^{K\top}$ in generale non
  è simmetrica, l'attenzione può rappresentare relazioni orientate.
- Il fattore $1/\sqrt{d_k}$ neutralizza la dipendenza da $d_k$ della varianza
  dei punteggi, sotto l'ipotesi di componenti indipendenti a media nulla e
  varianza comune, plausibile solo all'inizializzazione. Non impedisce la
  saturazione della softmax, ma ne elimina una causa.
- La maschera si somma ai punteggi prima della softmax, con $-\infty$ sulle
  posizioni vietate. Azzerare i pesi dopo lascia righe che non sommano a 1; e
  con $L \neq S$ la causalità richiede una convenzione di allineamento
  esplicita.
- La softmax normalizza lungo le chiavi, per riga: ogni query produce la
  propria distribuzione. I pesi $\mathbf{A}$ sono una quantità intermedia, non
  l'uscita dello strato.
- La Multi-Head Attention esegue più attenzioni in sottospazi distinti ($h = 8$
  nel modello originale) e ne ricompone i risultati con $\mathbf{W}^O$; la
  specializzazione delle teste è emergente e non garantita.
- La self-attention senza maschera è equivariante rispetto alle permutazioni:
  la posizione va aggiunta dall'esterno. La maschera causale ne fornisce un
  segnale indiretto (la riga $i$ media su $i$ vettori), da cui un modello
  causale riesce comunque a ricavare la propria posizione.
- Connessioni residue e layer normalization rendono addestrabili le pile
  profonde di blocchi. L'articolo del 2017 le combina come
  $\text{LayerNorm}(\mathbf{x} + \text{SubLayer}(\mathbf{x}))$ (*Post-LN*); i
  modelli successivi normalizzano prima del sotto-strato,
  $\mathbf{x} + \text{SubLayer}(\text{LayerNorm}(\mathbf{x}))$ (*Pre-LN*), e
  con questa disposizione la scorciatoia resta libera.
```
`````

Il meccanismo è ora completo: cinque passaggi che si possono rifare a mano su
tre parole, e le scelte che danno alla formula la sua forma. Manca ancora
l'architettura che gli sta attorno, descritta nella {doc}`sezione sulla
struttura del Transformer <architettura>`.
