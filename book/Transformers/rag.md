---
titolo_ricerca: "RAG: retrieval per far rispondere con fonti"
descrizione: "Come un modello risponde con il libro aperto: information
  retrieval, ricerca per significato, question answering e RAG, con un retriever
  in miniatura."
---
# Cercare per rispondere: retrieval e RAG

Ogni studente conosce bene la differenza fra un esame a libro chiuso e uno a
libro aperto. A libro chiuso conta soltanto ciò che hai in testa, e quando la
memoria vacilla è fortissima la tentazione di improvvisare con disinvoltura. A
libro aperto non serve ricordare ogni data: serve saper *trovare* in fretta la
pagina giusta, e poi usarla bene.

Un modello di linguaggio, così come lo si è costruito finora, sostiene sempre
l'esame a libro chiuso, perché tutto ciò che sa è stato compresso nei suoi pesi
durante il pre-addestramento. Se gli chiedi qualcosa che nei pesi non c'è (un
fatto raro, un documento privato, una notizia successiva ai dati su cui è stato
addestrato), il modello non tace: completa la risposta nel modo più plausibile,
con la sicurezza e la scorrevolezza di chi la conosce davvero. Queste risposte
inventate sono le **allucinazioni** (*hallucinations*), uno dei limiti
strutturali di questi modelli.

Il modello ha anche un secondo difetto, di natura più pratica: il suo libro
interno si ferma al giorno in cui è terminato l'addestramento, e per aggiornarlo
bisogna riaddestrare il modello, il che richiede settimane di calcolo su
migliaia di acceleratori.

Il *retrieval* (in italiano, recupero) consiste nel dare al modello il libro
aperto e nell'insegnargli a consultarlo. Le operazioni da compiere sono due. La
prima è cercare, ed è il campo dell’*information retrieval*, una disciplina
nata decenni prima dei modelli di linguaggio neurali; la seconda è rispondere
usando ciò che si è trovato. L'unione delle due operazioni si chiama **RAG**,
*Retrieval-Augmented Generation*, e per capirla si comincia dalla ricerca, che
è la più antica.

## Trovare l'ago: l'information retrieval

Il problema consiste nel trovare, in una collezione che può contenere milioni
di documenti, i pochi che servono a soddisfare una richiesta. È il problema dei
motori di ricerca, ma è nato molto prima del web. Il termine *information
retrieval* compare nel 1950, in una relazione presentata da Calvin Mooers a un
convegno, e già negli anni Sessanta il gruppo di Gerard Salton rappresentava
documenti e domande come vettori e ne misurava la somiglianza con il coseno
{cite}`sanderson2012history`.

La richiesta si chiama **query**, lo stesso termine che nel meccanismo di
attenzione indica la domanda che una parola pone alle altre. Anche l'operazione
è simile: si confronta la domanda con ogni testo che potrebbe contenere la
risposta, e si tengono i testi che le corrispondono meglio.

Cambia però il modo di scegliere. L'attenzione assegna un peso, grande o
piccolo, a tutte le parole, mentre il retrieval sceglie in modo netto i primi
$k$ fra milioni di testi e scarta tutti gli altri. Il primo problema da
risolvere riguarda allora l'efficienza: come si può cercare fra milioni di
documenti *senza leggerli tutti* a ogni richiesta?

`````{tab} Elementare

In fondo al manuale di biologia, dopo seicento pagine, c'è l’**indice
analitico**. Se cerchi «fotosintesi» non devi sfogliare il libro: nell'indice
leggi *fotosintesi → pp. 91, 214, 380* e vai direttamente a quelle pagine.
Qualcuno ha letto tutto il libro una volta sola e ha annotato dove compare ogni
parola, perché tu non debba rifarlo a ogni ricerca.

L’**indice invertito** dei motori di ricerca è lo stesso strumento, costruito
per un'intera biblioteca: uno schedario con una scheda per ogni parola, e su
ogni scheda l'elenco di tutti i libri che la contengono. Per la domanda «gatto
muro» prendi le due schede corrispondenti, confronti i due elenchi e tieni i
titoli che compaiono in tutti e due. Fin qui non hai aperto nessun libro.

Restano mille titoli: quale apri per primo? In parte lo dicono già le schede.
Quella di «muro» è sottile, mentre quella di «il» è spessa un dito, perché
elenca mezza biblioteca. Una parola che compare dappertutto non aiuta a
distinguere un libro dall'altro, e per questo le parole rare contano di più.

Poi apri un titolo e conti quante volte compare la parola. Se «gatto» compare
dieci volte, il libro non è dieci volte più pertinente di un libro che lo nomina
una volta sola: [dopo qualche menzione il tema è chiaro, e le menzioni
successive aggiungono pochissimo]{.pt-matita}. Con la regolazione più usata, e
per un libro di lunghezza normale, una menzione vale un punto e dieci menzioni
valgono meno di due punti. Per quante menzioni si aggiungano, il punteggio non
supera un tetto, che con quella regolazione è di due punti e due decimi, e ci si
avvicina in fretta.

Sullo scaffale accanto c'è un'enciclopedia in dodici volumi, che contiene
inevitabilmente «gatto» e «muro», come contiene quasi ogni altra parola. Se non
si tiene conto della lunghezza, l'enciclopedia finisce sempre in cima ai
risultati. Chi compila lo schedario dispone quindi di due regolazioni (in
gergo, due iperparametri): quanto ridurre il valore delle ripetizioni e quanto
penalizzare la lunghezza. Le modifica finché i risultati non lo convincono.

Sullo scaffale dei ricettari, invece, il modo più diretto di misurare la rarità
smette di funzionare. In quella formula il peso di una parola dipende dal
rapporto fra il numero di libri che non la contengono e il numero di quelli che
la contengono. Se «muro» compare in cinque libri su cento, il rapporto è
novantacinque contro cinque, e la parola pesa molto. Se «cucchiaio» compare in
ottanta ricettari su cento, il rapporto è venti contro ottanta, cioè minore di
uno, e la formula lo trasforma in un peso negativo: contenere «cucchiaio» fa
scendere il punteggio di un ricettario, invece di lasciarlo invariato.

Chi cerca «cucchiaio di burro» vedrebbe così salire in classifica le ricette in
cui il cucchiaio non compare. Per questo nei sistemi reali si modifica la
formula in modo che non scenda mai sotto lo zero: una parola diffusissima vale
pochissimo, ma mai meno di niente.

Come si verifica che lo schedario funzioni? Si prepara un elenco di domande per
cui si conosce già la pagina giusta, e per ciascuna si guardano due numeri:
quante delle prime dieci risposte sono utili (più sono, meglio è) e in che
posizione arriva la prima risposta utile (più è in alto, meglio è).

`````

`````{tab} Superiore

Un **indice invertito** associa a ogni termine $t$ del vocabolario la lista dei
documenti (e delle posizioni) in cui il termine compare. L'elaborazione di una
query si riduce quindi a operazioni su liste ordinate, il cui costo dipende dai
documenti *che contengono i termini della query*, e non dall'intera collezione.

Per ordinare i documenti, il riferimento da trent'anni è la funzione di
punteggio **BM25**, nata negli anni Novanta per il sistema Okapi e
sistematizzata da Robertson e Zaragoza {cite}`robertson2009probabilistic`. La
funzione discende dal modello probabilistico della rilevanza degli anni
Settanta e Ottanta, e ha la forma del {doc}`TF-IDF
</NaturalLanguageProcessing/rappresentare-testo>` con due differenze
sostanziali: il contributo della frequenza del termine *satura*, invece di
crescere senza limite, e il punteggio è normalizzato rispetto alla lunghezza
del documento. Il punteggio assegnato a un documento per una query è

$$
\mathrm{BM25}(q, d) \;=\; \sum_{t \,\in\, q} \mathrm{idf}(t)\cdot
\frac{\mathrm{tf}(t, d)\,(k_1 + 1)}
{\mathrm{tf}(t, d) + k_1\!\left(1 - b + b\,\dfrac{|d|}{\bar{\ell}}\right)},
$$

dove $q$ è la query e $d$ il documento; $\mathrm{tf}(t,d)$ è il numero di
occorrenze del termine $t$ in $d$, e $\mathrm{idf}(t)$ ne misura la rarità
nella collezione, in una versione smussata:
$\mathrm{idf}(t) = \log\frac{N - \mathrm{df}(t) + 0{,}5}{\mathrm{df}(t) + 0{,}5}$,
con $N$ il numero totale di documenti e $\mathrm{df}(t)$ il numero di quelli
che contengono $t$. Infine $|d|$ è la lunghezza del documento, $\bar{\ell}$ la
lunghezza media dei documenti della collezione, e $k_1$ e $b$ sono due
parametri di regolazione.

Osserviamo che, scritta in questo modo, l'idf diventa negativa per ogni termine
presente in più di metà della collezione (basta che $\mathrm{df}(t) > N/2$), e
un contributo negativo significa che contenere il termine *peggiora* il
punteggio. Si tratta di un'anomalia nota, che le implementazioni correnti
(Lucene, e quindi quasi tutti i BM25 in produzione) evitano usando
$\log\!\big(1 + \frac{N - \mathrm{df}(t) + 0{,}5}{\mathrm{df}(t) + 0{,}5}\big)$,
una quantità sempre positiva che nei casi utili produce lo stesso ordinamento.

La frazione è la parte essenziale della formula, perché codifica la
**saturazione** della frequenza del termine (*term frequency*): [cresce con
$\mathrm{tf}$ ma tende al tetto $k_1 + 1$]{.pt-matita}. Con il valore tipico
$k_1 = 1{,}2$ e un documento di lunghezza media, per il quale la parentesi vale
1, un'occorrenza dà punteggio $1$, mentre dieci occorrenze danno
$\frac{10 \cdot 2{,}2}{10 + 1{,}2} \approx 1{,}96$: non dieci volte tanto e
nemmeno il doppio, e il valore resta sempre sotto il tetto. Il parametro
$b \in [0, 1]$, tipicamente $b = 0{,}75$, regola invece la **normalizzazione
per lunghezza**: penalizza i documenti più lunghi della media, che accumulano
occorrenze per il solo fatto di contenere più testo.

Per misurare la qualità di un ordinamento si indicano con $\mathrm{Ril}(q)$ i
documenti rilevanti per la query e con $\mathrm{Top}_k(q)$ i primi $k$
documenti restituiti. La **precision@k** è $|\mathrm{Ril}\cap\mathrm{Top}_k|/k$
e misura la frazione dei documenti restituiti che sono rilevanti; la
**recall@k** è $|\mathrm{Ril}\cap\mathrm{Top}_k|/|\mathrm{Ril}|$ e misura la
frazione dei documenti rilevanti che è stata recuperata. Per un sistema che
dopo la ricerca legge i documenti trovati è la seconda a contare, perché un
documento rilevante che non viene recuperato non verrà mai letto.

L’**MRR** (*Mean Reciprocal Rank*) è la media, calcolata sulle query, di
$1/\mathrm{rank}$, dove $\mathrm{rank}$ è la posizione del primo risultato
rilevante; vale $1$ se un risultato rilevante compare sempre al primo posto.
Quando la rilevanza ammette dei gradi si usa l’**nDCG@k**, definita come
$\sum_{i=1}^{k}(2^{g_i}-1)/\log_2(i+1)$ diviso per lo stesso valore calcolato
sull'ordinamento ideale, dove $g_i$ è il grado di rilevanza del documento in
posizione $i$. Per tutte e quattro le misure, valori più alti indicano un
ordinamento migliore.

`````

## Quando le parole non bastano: cercare per significato

L'indice invertito ha un limite intrinseco: cerca parole, e non significati.
Fra le insidie della lingua, discusse nel {doc}`capitolo sull'NLP
</NaturalLanguageProcessing/overview>`, ci sono i sinonimi. Ad esempio «auto»,
«macchina» e «vettura» indicano lo stesso oggetto, ma per un indice invertito
sono tre chiavi diverse: la query «manutenzione della vettura» non troverà mai
il documento che parla soltanto di «tagliando dell'auto», perché la query e il
documento non hanno parole in comune.

Il rimedio sono gli embedding, introdotti nella {doc}`sezione su come si
rappresenta il testo </NaturalLanguageProcessing/rappresentare-testo>`, che
dispongono i testi sulla stessa mappa del significato usata nella
{doc}`sezione sui modelli multilingua </Transformers/multilingua>`. Ogni testo
dell'archivio, e anche la domanda, diventa un vettore di $\mathbb{R}^d$, e
testi di significato simile hanno vettori vicini. [Cercare diventa allora
misurare distanze, invece di confrontare parole]{.pt-matita}.

Questo approccio si chiama **retrieval denso** (*dense retrieval*), e
l'aggettivo «denso» si riferisce al vettore. Nell'indice invertito un testo
corrisponde a un vettore con una coordinata per ogni parola della lingua, quasi
tutte nulle. Un embedding ha invece qualche centinaio o qualche migliaio di
coordinate, quasi tutte diverse da zero, e nessuna di esse ha un significato se
presa da sola: contano le distanze e le direzioni.

Su una mappa di questo tipo alcune relazioni diventano direzioni, e con i
vettori si possono perfino fare operazioni aritmetiche.

```{figure} ../figures/word2vec-2013.svg
:name: fig-aritmetica-vettori
:alt: "Piano con i vettori di quattro parole, uomo, re, donna e regina, disposti ai vertici di un parallelogramma: la differenza fra re e uomo è all'incirca lo stesso spostamento che porta da donna a regina, e sommando quello spostamento a donna si arriva vicino a regina. Il disegno è idealizzato."
:width: 84%

Il significato come geometria, in un disegno idealizzato. Sulla mappa, andare da
«uomo» a «re» è all'incirca lo stesso spostamento che porta da «donna» a
«regina»: la relazione «la versione regale di» diventa una direzione. Nello
spazio vero le due frecce non coincidono, e il parallelogramma si chiude solo
per approssimazione.
```

Il disegno di {numref}`fig-aritmetica-vettori` è la versione ideale della
proprietà. Sui vettori reali, come mostra la {doc}`sezione sull'aritmetica del
significato </NaturalLanguageProcessing/rappresentare-testo>`, la parola più
vicina al punto d'arrivo resta *re*, e *regina* passa al primo posto solo se si
escludono dal confronto le tre parole da cui parte il calcolo. Per cercare,
comunque, basta la proprietà più semplice: la vicinanza.

Con la mappa cambia anche l'unità su cui si cerca. Un documento intero non si
lascia ridurre a un punto solo, perché un manuale di quattrocento pagine,
riassunto in un'unica posizione sulla mappa, finirebbe per parlare di tutto e
quindi di niente. Per questo si divide prima l'archivio in pezzi lunghi una
frase o un paragrafo, e ogni pezzo diventa un punto sulla mappa. Questi pezzi
si chiamano **passaggi** (nel gergo dei programmi, *chunk*); ciascuno contiene
poche idee, spesso una sola, e viene trovato quando la domanda riguarda
quell'idea.

La dimensione dei passaggi è un compromesso. Se sono troppo piccoli, a ciascuno
manca il contesto che lo rende comprensibile; se sono troppo grandi, si torna al
manuale che parla di tutto.

`````{tab} Elementare

Il catalogo di una biblioteca e un libraio esperto non trovano le stesse cose.
Il catalogo trova soltanto i libri che contengono le parole della tua
richiesta. Il libraio, invece, ha letto tutto: se gli chiedi «qualcosa
sull'educazione del cucciolo», ti mette in mano *Come allenare il tuo cane*, un
titolo che non ha nessuna parola in comune con la tua richiesta ma tratta
esattamente lo stesso tema.

Il retrieval denso costruisce un libraio artificiale. Ogni passaggio
dell'archivio diventa un punto sulla mappa del significato: è la stessa idea
degli embedding di parole, applicata a frasi intere. Anche la domanda, quando
arriva, diventa un punto sulla stessa mappa, e i passaggi pertinenti sono
semplicemente i punti più vicini, che abbiano parole in comune con lei oppure
no.

Il catalogo, però, conserva la sua utilità. Se cerchi «errore E-52 della
lavatrice», vuoi la sigla E-52, e non «un errore simile». Per i codici,
i nomi propri e le sigle il confronto letterale resta lo strumento giusto,
perché lì il significato coincide con la parola esatta. Per questo i sistemi
ben progettati fanno cercare a tutti e due, il catalogo e il libraio, e poi
fondono le due liste di risultati in una sola, mettendo in cima i risultati che
compaiono in alto in entrambe.

`````

`````{tab} Superiore

L'architettura standard è il **bi-encoder**, che applica a due ingressi
distinti la struttura siamese descritta nella {doc}`sezione su come si
rappresenta il testo </NaturalLanguageProcessing/rappresentare-testo>`. Due
encoder Transformer, $E_q$ per le query ed $E_z$ per i passaggi (oppure un unico
encoder condiviso), producono vettori in $\mathbb{R}^d$, dove $d$ è la
dimensione dell'embedding e non il documento che la stessa lettera indicava in
BM25. La rilevanza fra una query $q$ e un passaggio $z$ è data dal prodotto
scalare $\mathrm{sim}(q, z) = E_q(q)^\top E_z(z)$, che, quando i vettori sono
normalizzati, coincide con la similarità del coseno, già incontrata nella
{doc}`sezione sull'algebra lineare </Matematica/algebra-lineare>`.

Il vantaggio computazionale di questa architettura è decisivo: gli embedding
dei passaggi si calcolano una volta sola, in anticipo (offline), e al momento
della ricerca restano da eseguire soltanto la codifica della query e il calcolo
dei vicini più prossimi.

La ricerca esatta ha costo $O(Nd)$ per domanda, con $N$ passaggi di dimensione
$d$. Ad esempio, con i 21 milioni di passaggi di Wikipedia usati negli
esperimenti di DPR (*Dense Passage Retrieval*) e $d = 768$, servono circa
$1{,}6 \times 10^{10}$ moltiplicazioni per ogni domanda, e i soli vettori, in
`float32`, occupano circa 65 GB. Con milioni di vettori si usano quindi indici
*approssimati* dei vicini più prossimi (in sigla ANN, *approximate nearest
neighbor*, da non confondere con la sigla delle reti neurali): grafi navigabili
a più livelli come HNSW {cite}`malkov2020hnsw`, liste invertite con
quantizzazione del prodotto, librerie come FAISS {cite}`johnson2017billion`.
Questi indici realizzano un compromesso fra recall, latenza e memoria: si
accetta di perdere qualche vicino vero per ottenere una ricerca di costo
sublineare. Di questa ricerca approssimata si occupano i database vettoriali.

È stato DPR {cite}`karpukhin2020dense` a mostrare che per addestrare un
retriever denso bastano coppie supervisionate. In
precedenza i retriever densi superavano BM25 solo grazie a un costoso
pre-addestramento ausiliario, come nel caso di ORQA {cite}`lee2019latent`. DPR
impiega invece due encoder BERT, addestrati in modo contrastivo ad avvicinare
le coppie domanda-passaggio corrette e ad allontanare i negativi. Come negativi
usa gli altri esempi del batch (*in-batch negatives*), e a ogni domanda ne
aggiunge uno selezionato tramite BM25.

Il miglioramento rispetto a un BM25 ben tarato è ampio su quattro delle cinque
raccolte di question answering a dominio aperto dell'epoca: va dagli $8{,}9$ ai
$19{,}3$ punti di accuratezza top-20, cioè della quota di domande per cui la
risposta compare in almeno uno dei primi venti passaggi.

Sulla quinta raccolta, SQuAD, DPR resta sotto di $5{,}6$ punti. Gli autori
ipotizzano che la causa stia nel modo in cui la raccolta è nata: le domande
sono state scritte da chi aveva il passaggio sotto gli occhi, e per questo ne
ricalcano le parole; inoltre vengono tutte da poco più di cinquecento articoli.
La ragione della differenza vale anche al di là di questi numeri: il retrieval
denso recupera ciò che è detto con altre parole, quello lessicale ciò che è
scritto con le parole esatte.

Per valutare la capacità di generalizzare fuori dal dominio di addestramento si
usa il benchmark BEIR {cite}`thakur2021beir`, composto da diciotto raccolte
eterogenee. Nei risultati dell'articolo BM25 si rivela un riferimento robusto.
Il reranking e i modelli a interazione tardiva come ColBERT
{cite}`khattab2020colbert` ottengono in media prestazioni migliori, ma con un
costo computazionale elevato; i retriever densi, pur più efficienti, sono
spesso inferiori a BM25.

I sistemi ibridi interrogano tutti e due i retriever, quello lessicale e quello
denso, e fondono le liste con la *reciprocal rank fusion*:
$\mathrm{RRF}(d) = \sum_{m} 1/(c + \mathrm{rank}_m(d))$, dove $d$ torna a
indicare il documento come in BM25, $m$ scorre le liste e $c$ è una costante
vicina a 60 {cite}`cormack2009reciprocal`. La fusione tiene conto della
posizione in ciascuna lista e non del punteggio, perché il punteggio di BM25 e
un prodotto scalare non sono confrontabili. Alla fusione e al reranking è
dedicata una sezione a parte, {doc}`RAG avanzato </Agenti/rag-avanzato>`.

Il bi-encoder codifica query e passaggio *separatamente*. Un **cross-encoder**,
invece, concatena query e passaggio e li elabora in un unico Transformer, nel
quale l'attenzione confronta uno a uno i token dei due testi. Il cross-encoder
è più accurato, ma troppo costoso per essere applicato a tutto l'archivio; per
questo lo si usa come reranker, per riordinare i migliori $k$ candidati
proposti dal retriever.

`````

## Rispondere: il question answering

Cercare non basta, perché il *retriever*, il componente che esegue la ricerca,
restituisce passaggi e non risposte.
Il compito di trasformare un testo trovato in una risposta alla domanda si
chiama **question answering** (in sigla, QA), ed è uno dei problemi classici
dell'NLP. Ha avuto perfino un momento di notorietà televisiva: nel febbraio 2011
Watson di IBM, un sistema costruito sulla ricerca e sull'analisi della domanda,
sconfisse i campioni umani del quiz *Jeopardy!*.

`````{tab} Elementare

Quando hai il testo sotto gli occhi, puoi rispondere in due modi. Il primo è
l’evidenziatore: la risposta è già scritta nel brano, e basta evidenziarla. Ad
esempio, se la domanda è «Su cosa salta il gatto nero?» e il brano dice «il
gatto nero salta sul muro», evidenzi «sul muro». È il QA **estrattivo**. Il
secondo modo è la penna: la risposta va scritta con parole tue, magari mettendo
insieme informazioni prese da più punti del testo. In questo caso si parla di
QA **generativo**, più flessibile ma anche più rischioso, perché chi scrive con
parole proprie può scrivere anche cose che nel testo non ci sono.

C'è poi il caso in cui nessuno ti fornisce il brano: [la domanda arriva da
sola, e il primo passo è cercare le pagine giuste]{.pt-matita}. Una volta
trovate, si torna a scegliere fra l'evidenziatore e la penna.

`````

`````{tab} Superiore

Il QA estrattivo è stato standardizzato da **SQuAD** {cite}`rajpurkar2016squad`,
una raccolta di oltre centomila domande scritte da crowdworker su articoli di
Wikipedia, in cui la risposta è per costruzione uno *span* (un tratto
contiguo) del paragrafo dato. Il modello predice le posizioni di inizio e di
fine dello span; con BERT {cite}`devlin2019bert` bastano due vettori appresi,
che assegnano a ogni token un punteggio di inizio e uno di fine, normalizzati da
una softmax. La valutazione usa l’*exact match* e l'F1 calcolato sui token.

Nel 2018 i modelli neurali, BERT compreso, hanno superato su questo benchmark
le prestazioni degli annotatori umani. Il risultato è significativo, ma va letto
sapendo che cosa misura: individuare uno span in un singolo paragrafo fornito a
priori, nel quale la risposta è sempre presente, non equivale a rispondere a
domande aperte.

Il QA generativo rimuove il vincolo dello span: un modello seq2seq (o un
decoder autoregressivo) *scrive* la risposta, condizionata alla domanda e al
contesto. [Il QA a dominio aperto rimuove anche il paragrafo dato]{.pt-matita}:
prima si recuperano i passaggi da una collezione, poi si legge il materiale
trovato. Su questa catena si basa la RAG.

`````

## Il libro aperto: la RAG

A questo punto ci sono tutti i componenti: un retriever che trova i passaggi
giusti e un modello di linguaggio capace di scrivere. La Retrieval-Augmented
Generation («generazione aumentata dal recupero») li collega in sequenza,
secondo lo schema di {numref}`fig-rag-pipeline`. La domanda arriva al
retriever, che consulta l'archivio e restituisce i passaggi più pertinenti.
Domanda e passaggi vengono poi uniti in un unico testo, il **prompt aumentato**,
che si passa al modello come contesto. Il modello scrive la risposta basandosi
su quei passaggi e citandoli.

Il nome RAG viene dal lavoro di Patrick Lewis e colleghi
{cite}`lewis2020retrieval`, che nel 2020 hanno mostrato come unire le due metà
in un unico modello addestrabile.

```{figure} ../figures/rag-pipeline.svg
:name: fig-rag-pipeline
:alt: "Pipeline RAG in due righe: la domanda entra nel retriever, collegato a un archivio di documenti indicizzato, che restituisce i passaggi più simili con i punteggi di similarità; domanda e passaggi convergono nel prompt aumentato, che alimenta il modello di linguaggio, il quale produce una risposta con la citazione della fonte."
:width: 100%

La pipeline RAG: recuperare prima di generare. La conoscenza vive
nell'archivio (aggiornabile), la competenza linguistica nel modello.
```

`````{tab} Elementare

La RAG è lo studente all'esame a libro aperto, addestrato a usare bene il
libro. Quando arriva la domanda, lo studente non si fida della memoria: apre
l'indice, trova le tre pagine giuste, le tiene sotto gli occhi e scrive la
risposta basandosi *su quelle*, annotando a margine «pag. 214». Non apre
nemmeno le altre seicento pagine, perché l'indice gli dice che non c'entrano.

Le tre pagine stanno tutte sullo stesso banco, ed è lo studente a decidere,
mentre scrive, quale conti di più. Ogni pagina in più è altro testo da leggere,
e quando la pila è alta lo studente sfrutta meglio le pagine in cima e in fondo
che quelle in mezzo.

Questo modo di rispondere ha vantaggi concreti. Anzitutto la risposta si può
controllare: chi corregge può andare a pagina 214 e verificare, cosa impossibile
con una risposta recitata a memoria. Inoltre il sapere si può aggiornare: se
esce una nuova edizione del libro, basta metterla sullo scaffale al posto della
vecchia, e nessuno deve rimandare lo studente a scuola. Nei sistemi reali è la
differenza tra aggiornare un archivio in una notte e riaddestrare un modello per
settimane.

Il libro aperto, però, non rende infallibili, e le cose possono andare storte
in tre punti diversi. Lo studente può aprire la pagina *sbagliata*, perché
l'indice l'ha tratto in inganno o perché la domanda era ambigua. Scrive allora
una risposta sbagliata con la citazione bene in vista, e proprio la fonte a
margine la rende più convincente.

Lo studente può anche non trovare la pagina che serviva, e allora la sua
risposta non può riportare dal libro ciò che quella pagina diceva. Se risponde
comunque, lo fa a memoria senza dichiararlo, cioè torna di nascosto all'esame a
libro chiuso.

Infine lo studente può avere sotto gli occhi la pagina giusta e scrivere
qualcos'altro, oppure distorcerne il senso: «pag. 214» resta una citazione
esatta, ma la frase che la accompagna non corrisponde a ciò che c'è scritto a
pagina 214.

Anche così, spostare il rischio di errore dalla memoria alla ricerca resta
vantaggioso, perché una ricerca si può ispezionare e migliorare. Il rischio,
però, non sparisce: una parte resta dov'era, nella penna di chi scrive.

`````

`````{tab} Superiore

Nel modello originale {cite}`lewis2020retrieval` le due metà sono esplicite. Un
retriever DPR fornisce $p_\eta(z \mid x)$, la probabilità di recuperare il
passaggio $z$ data la domanda $x$, e un generatore seq2seq (BART) fornisce
$p_\theta(y \mid x, z)$. Il prodotto scalare del bi-encoder si trasforma in
quella probabilità nel modo consueto, applicando l'esponenziale e normalizzando
su tutto l'archivio:
$p_\eta(z \mid x) \propto \exp\!\big(E_z(z)^\top E_q(x)\big)$. Qui $\eta$
indica i parametri del retriever, non il learning rate come altrove,
e la domanda si indica con $x$ invece che con $q$.

Nella variante che l'articolo chiama RAG-Sequence, che usa lo stesso passaggio
per tutta la risposta, la probabilità della risposta si ottiene marginalizzando
sui passaggi recuperati. Nell'altra variante, RAG-Token, la somma viene
ricalcolata per ogni token, e parole diverse possono provenire da passaggi
diversi. Per RAG-Sequence la marginalizzazione si scrive

$$
p(y \mid x) \;\approx\; \sum_{z \,\in\, \text{top-}k}
p_\eta(z \mid x)\; p_\theta(y \mid x, z),
$$

dove $x$ è la domanda, $y$ la risposta generata, $z$ uno dei $k$ passaggi
recuperati, $\eta$ i parametri del retriever e $\theta$ quelli del generatore.
Il simbolo di uguaglianza approssimata indica che la somma esatta si
estenderebbe a tutti i passaggi dell'archivio, mentre qui si ferma ai primi $k$.
Si noti che l'articolo chiama questa scelta approssimazione top-$k$ ma non la
giustifica: il peso della coda esclusa dipende dalla scala dei prodotti scalari
del retriever, e non è detto che sia piccolo.

La somma troncata viene poi rinormalizzata sui soli $k$ passaggi conservati
(nell'implementazione di Hugging Face, con una softmax sui loro punteggi). Il
risultato è di nuovo una distribuzione di probabilità, che coincide con quella
esatta solo se la coda scartata ha un peso trascurabile.

Il modello si addestra end-to-end sulle sole coppie domanda-risposta: il
gradiente attraversa il generatore e l'encoder delle query, mentre l'indice dei
passaggi resta congelato (nell'articolo contiene circa 21 milioni di brani di
Wikipedia da cento parole ciascuno). L'interpretazione concettuale è la parte
più duratura del lavoro: il modello dispone di una **memoria parametrica**, i
pesi, e di una **memoria non parametrica**, l'indice, e la seconda si può
ispezionare, correggere e aggiornare senza toccare la prima.

Il testo recuperato può entrare nel sistema in punti diversi, ciascuno con il
suo costo. In Fusion-in-Decoder {cite}`izacard2021leveraging` ogni
passaggio viene codificato insieme alla domanda, separatamente dagli altri, e il
decoder applica l'attenzione alla concatenazione delle codifiche. In questo modo
il costo dell'encoder è lineare nel numero di passaggi, e la qualità continua a
crescere all'aumentare di quel numero. RETRO {cite}`borgeaud2022improving` porta
invece il recupero dentro il modello, con una cross-attention su blocchi
presi da una base di duemila miliardi di token. kNN-LM
{cite}`khandelwal2020generalization`, infine, lo porta all'uscita: interpola la
distribuzione del modello con quella dei vicini più prossimi nello spazio degli
embedding, senza riaddestrare.

REALM {cite}`guu2020realm`, pubblicato due mesi prima di DPR, interviene su un
altro punto, l'addestramento del retriever: lo pre-addestra con un compito di
linguaggio mascherato, propagando il gradiente attraverso la ricerca.

Oggi il termine RAG indica più spesso la variante leggera, che non addestra
insieme il retriever e il generatore: si esegue il recupero, poi si costruisce
il prompt aumentato (*prompt augmentation*) e lo si passa a un modello già
istruito con il {doc}`post-training <post-training>`. È l'instruction tuning a
rendere il modello capace di eseguire una consegna come «rispondi usando solo i
passaggi e cita le fonti».

In questa variante scompare anche la marginalizzazione. I passaggi finiscono
tutti nello stesso prompt e il generatore li vede insieme, per cui è il
generatore stesso a valutarne la pertinenza, in base al contenuto e non al
punteggio del recupero. Il punteggio, tuttavia, decide ancora quali passaggi
entrano nel prompt e in quale ordine.

Anche l'ordine dei passaggi conta: con molti passaggi nel contesto,
le prestazioni sono spesso migliori quando l'informazione rilevante si trova
all'inizio o alla fine, e calano quando si trova in mezzo {cite}`liu2024lost`.
Ogni passaggio in più occupa contesto: con $k$ passaggi di $n_p$ token
ciascuno il prompt si allunga di $k\,n_p$ token. Il numero $k$ diventa così il
parametro che regola il compromesso fra la recall da una parte, il costo e il
rumore dall'altra.

I limiti, però, sono gli stessi nelle due varianti. Il tetto delle risposte
fondate e citabili è la recall del retriever, cioè la quota dei passaggi
pertinenti che la ricerca riesce a recuperare. Si definisce come per un
classificatore (la {doc}`sezione sulle metriche </MachineLearning/metriche>` la
tratta per esteso), con i passaggi pertinenti dell'archivio al posto dei
positivi. La risposta non può riportare *dai documenti* il contenuto di un
passaggio non recuperato: il modello può sempre attingere ai propri pesi, ma in
quel caso la risposta torna a dipendere dalla sola memoria parametrica, senza
che il modello lo dichiari.

Il generatore, poi, può ignorare i passaggi o contraddirli, tanto che la
fedeltà alla fonte (*groundedness*) è oggi una metrica di valutazione a sé
stante. Infine, una citazione formalmente corretta non rende vera una risposta
che ne travisa il contenuto.

`````

Il modello originale di Lewis e colleghi tiene insieme le due metà con una
somma: ogni passaggio recuperato produce una risposta parziale, scritta senza
vedere gli altri passaggi, e le risposte parziali si sommano, ciascuna pesata
con il punteggio che il recupero ha assegnato al suo passaggio
({numref}`fig-somma-pesata-passaggi`). Il peso di ciascun passaggio è così
deciso prima che il generatore scriva una parola. La variante di oggi, invece,
mette tutti i passaggi nello stesso prompt e lascia al modello il compito di
distinguere quelli utili da quelli che sembrano pertinenti senza esserlo.

```{figure} ../figures/somma-pesata-passaggi.svg
:name: fig-somma-pesata-passaggi
:alt: "La domanda è «Dove avviene la fotosintesi?». A sinistra tre riquadri, uno per pagina recuperata: pag. 214 in terracotta con peso 0,600, pag. 380 in teal con peso 0,220, pag. 91 in ocra con peso 0,180. Dentro ogni riquadro tre barre, una per risposta possibile: pag. 214 dà 0,700 a «nelle foglie», 0,200 a «nel fusto» e 0,100 a «nelle radici»; pag. 380 dà 0,750 a «nel fusto», 0,150 a «nelle foglie» e 0,100 a «nelle radici»; pag. 91 dà 0,700 a «nel fusto», 0,200 a «nelle radici» e 0,100 a «nelle foglie». Le tre barre di ogni riquadro crescono tutte nello stesso momento, e le barre dei pesi compaiono già fatte. A destra le tre risposte sommate, ciascuna una barra composta di tre segmenti, uno per pagina: «nelle foglie» vale 0,471, «nel fusto» 0,411, «nelle radici» 0,118, e sotto la prima è scritto il conto per esteso, 0,60×0,70 più 0,22×0,15 più 0,18×0,10. Vince «nelle foglie», benché due pagine su tre preferiscano «nel fusto», perché il segmento di pag. 214 è più lungo degli altri due messi insieme; e «nel fusto», che perde, si porta via lo stesso quattro decimi."
:width: 100%

Tre passaggi recuperati (le tre pagine), tre risposte parziali che nascono
insieme e non si correggono a vicenda, e una risposta sola che le somma
pesandole. Un voto a maggioranza direbbe «nel fusto», che due passaggi su tre
preferiscono; la somma pesata dà «nelle foglie»: il primo passaggio pesa più
degli altri due messi insieme, e la sua preferenza prevale, 0,471 contro 0,411.
Anche la risposta che perde conserva quattro decimi del totale, perché la somma
pesata non scarta nessuna risposta. I numeri sono inventati apposta, per far
vedere il meccanismo.
```

La RAG attenua le allucinazioni: per i contenuti presenti nell'archivio il
modello non ha più bisogno di inventare, e nel dialogo basato su conoscenze
(*knowledge-grounded dialogue*) i modelli con recupero producono meno
allucinazioni {cite}`shuster2021retrieval`. [Non le elimina, però: un recupero
sbagliato produce una risposta sbagliata, con le fonti bene in
vista]{.pt-matita}. In compenso la RAG offre due proprietà che i soli pesi non
garantiscono in modo affidabile. La prima è la citabilità, perché una risposta
accompagnata dalla fonte si può verificare e una senza fonte no; la seconda è
l'aggiornabilità, perché quando i documenti cambiano basta ricostruire l'indice
dell'archivio, senza riaddestrare il modello.

## Un retriever denso in miniatura

Un retriever denso completo, su un archivio di sei passaggi, si scrive in poche
righe di codice: si calcolano gli embedding, si misura quanto ciascuno è vicino
alla domanda, si tengono i due passaggi più vicini e con questi si costruisce il
prompt aumentato.

Gli embedding, in questo esempio, sono scritti a mano e hanno soltanto quattro
coordinate, ciascuna con un significato leggibile: quanto il passaggio parla di
gatti, di muri e casa, di automobili, di cucina. Un modello vero produrrebbe
invece centinaia di coordinate, nessuna delle quali si lascia interpretare da
sola.
Tutto il resto è identico a ciò che accade in un sistema reale.

La vicinanza si misura con la similarità del coseno, che dice quanto due
vettori puntano nella stessa direzione. È definita come $\cos\theta =
\mathbf{a}^\top\mathbf{b} / (\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert)$,
e vale $1$ per due vettori allineati, $0$ per due vettori perpendicolari e $-1$
per due vettori opposti. Quando i vettori sono normalizzati, coincide con il
prodotto scalare.

Nell'esempio nessuna coordinata è negativa, quindi il coseno è compreso fra
$0$ e $1$. Con un modello vero può scendere fino a $-1$, e i valori negativi
indicano direzioni opposte, non un errore. Per questo il coseno va inteso come
una misura di direzione, e non come una percentuale di somiglianza.

Il programma segue la variante leggera della RAG: stampa i due passaggi trovati,
ciascuno con il suo coseno, e poi il prompt aumentato completo, cioè il
testo che il modello riceverà in ingresso.

```python
import torch

# mini-archivio: sei passaggi e i loro embedding "didattici"
# dimensioni: [gatti, muri/casa, automobili, cucina]
passaggi = [
    "Il gatto nero salta sul muro del giardino.",
    "Il muro portante sostiene il solaio.",
    "La vettura elettrica si ricarica in garage.",
    "L'auto storica sfila per il centro.",
    "Il gatto dorme accanto ai fornelli.",
    "La ricetta prevede burro e salvia.",
]
E = torch.tensor([
    [0.9, 0.6, 0.0, 0.1],
    [0.1, 0.9, 0.1, 0.0],
    [0.0, 0.1, 0.9, 0.0],
    [0.1, 0.0, 0.8, 0.1],
    [0.8, 0.2, 0.0, 0.5],
    [0.0, 0.1, 0.1, 0.9],
])

# normalizza le righe: il prodotto scalare diventa similarita' del coseno
E = E / E.norm(dim=1, keepdim=True)

# la domanda, codificata dallo stesso "encoder": parla di gatti e muri
domanda = "Su cosa salta il gatto nero?"
q = torch.tensor([0.9, 0.7, 0.0, 0.0])
q = q / q.norm()

sim = E @ q                       # coseno con tutti i passaggi in un colpo
val, idx = torch.topk(sim, k=2)   # i due passaggi piu' vicini

for v, i in zip(val, idx):
    print(f"{v:.2f}  {passaggi[i]}")

# assemblaggio del prompt aumentato
contesto = "\n".join(f"[{n + 1}] {passaggi[i]}" for n, i in enumerate(idx))
prompt = (
    "Rispondi usando solo i passaggi seguenti e cita le fonti.\n\n"
    f"{contesto}\n\nDomanda: {domanda}\nRisposta:"
)
print(prompt)
```

```text
0.99  Il gatto nero salta sul muro del giardino.
0.78  Il gatto dorme accanto ai fornelli.
Rispondi usando solo i passaggi seguenti e cita le fonti.

[1] Il gatto nero salta sul muro del giardino.
[2] Il gatto dorme accanto ai fornelli.

Domanda: Su cosa salta il gatto nero?
Risposta:
```

Il primo passaggio è quello giusto, con una somiglianza di $0{,}99$, quasi
perfetta. Il secondo, con $0{,}78$, parla di gatti e per questo sulla mappa sta
*vicino* alla domanda, ma non contiene la risposta. È un passaggio quasi
pertinente, l'insidia tipica della ricerca per significato, nella quale [la
vicinanza di tema non equivale alla pertinenza rispetto alla
domanda]{.pt-matita}.

Nei sistemi reali, a questo punto, interviene un secondo modello, più lento e
più accurato, che riesamina uno per uno i pochi candidati e li riordina: il
**reranker**. Senza reranker tocca al generatore distinguere i candidati. La
consegna «usando solo i passaggi» gli vieta di uscire dall'archivio, ma fra [1]
e [2] deve scegliere in base al contenuto, e può finire per citare il passaggio
sbagliato.

Per passare da questo programma a un sistema usato da utenti reali bastano
pochi cambiamenti. Al posto degli embedding scritti a mano serve un modello
addestrato a produrli. Il riferimento classico è **DPR** (*Dense Passage
Retrieval*), formato da due encoder addestrati insieme a collocare vicine le
domande e i passaggi che contengono la risposta.

Al posto delle sei righe ci sono milioni di passaggi, ricavati da un archivio
vero e gestiti da un indice capace di trovare i punti vicini fra milioni di
punti senza confrontarli tutti. Un indice di questo tipo si accontenta di punti
quasi vicini pur di essere veloce, e per questo si chiama approssimato.

Al posto del `print` finale, infine, c'è la chiamata a un modello istruito. La
struttura, però, resta quella del programma: si codifica, si misura il coseno,
si tengono i primi $k$ passaggi e si costruisce il prompt.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un modello di linguaggio risponde a libro chiuso: se non conosce un fatto, lo
  inventa in modo plausibile, e per fargli studiare di nuovo il libro servono
  settimane. Il recupero gli mette davanti il libro aperto.
- Cercare per parole è il metodo antico: l’indice analitico dice subito in
  quali pagine compare una parola, senza bisogno di sfogliarle tutte. I
  risultati si ordinano poi dando più peso alle parole rare, contando sempre
  meno le ripetizioni man mano che aumentano e penalizzando i documenti molto
  lunghi.
- Cercare per significato è il metodo nuovo: ogni passaggio diventa un punto
  su una mappa in cui i testi di significato simile stanno vicini, e anche la
  domanda diventa un punto sulla stessa mappa. Funziona meglio con i sinonimi
  («auto» trova «vettura») e peggio con i codici e i nomi esatti, dove serve la
  parola precisa: per questo i sistemi ben progettati usano tutti e due i
  metodi.
- Con il testo sotto gli occhi si può rispondere in due modi: con
  l'evidenziatore (la risposta è già scritta, e basta evidenziarla) o con la
  penna (la risposta si scrive con parole proprie, ed è più libera ma più
  rischiosa).
- La RAG unisce le due operazioni: prima si cerca, poi si risponde tenendo
  sotto gli occhi i passaggi trovati, e citandoli. Lo si può fare in due modi.
  Quello di oggi mette tutti i passaggi nello stesso testo e lascia scegliere
  al modello; quello originale scriveva una risposta per ogni passaggio e poi
  le sommava, dando a ciascuna tanto più peso quanto più in alto la ricerca
  aveva messo il suo passaggio. La RAG attenua le risposte inventate ma non le
  elimina (se si apre la pagina sbagliata, la risposta è sbagliata, e per di
  più con la fonte bene in vista); in compenso si può verificare, e si
  aggiorna cambiando l'archivio invece del modello.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un LLM risponde usando soltanto la memoria parametrica dei pesi: un fatto
  assente dai pesi viene completato in modo plausibile (allucinazioni), e per
  aggiornare i pesi occorre riaddestrare il modello. Il retrieval gli affianca
  una memoria non parametrica, l'archivio consultabile.
- L’information retrieval classico cerca per parole: l'indice invertito evita
  di leggere l'intera collezione, e BM25 {cite}`robertson2009probabilistic`
  ordina i risultati. BM25 deriva dal modello probabilistico della rilevanza e
  ha la forma di un TF-IDF, con la saturazione della frequenza del termine e la
  normalizzazione per lunghezza. La qualità si misura con precision@$k$,
  recall@$k$ (il tetto per un sistema che poi legge i passaggi), MRR e
  nDCG@$k$.
- Il retrieval denso {cite}`karpukhin2020dense` cerca per significato, con un
  bi-encoder che produce gli embedding dei passaggi, la similarità del coseno e
  indici approssimati per non confrontare la query con tutti i passaggi. È più
  efficace sui sinonimi («auto»/«vettura») e meno su sigle, nomi esatti e
  domini lontani da quello di addestramento {cite}`thakur2021beir`; i sistemi
  ibridi e il reranking con cross-encoder attenuano queste debolezze.
- Il question answering, già presente fra i compiti del capitolo sull'NLP, è
  estrattivo (si individua lo span, come in SQuAD {cite}`rajpurkar2016squad`) o
  generativo (si scrive la risposta).
- La RAG {cite}`lewis2020retrieval` collega in sequenza recupero e
  generazione. Nella forma originale marginalizza sui passaggi, cioè somma le
  risposte pesandole con la probabilità di recupero; la variante leggera di
  oggi omette la somma e costruisce invece il prompt aumentato. La RAG attenua
  le allucinazioni ma non le elimina (la recall del retriever è il tetto), e
  offre citabilità e aggiornabilità: per aggiornare il sistema si cambia
  l'archivio, non il modello.
```
`````

Il recupero di fonti esterne torna nella {doc}`sezione sulle tendenze e sui
limiti <tendenzefuture>`, che lo colloca fra i modi di attenuare le
allucinazioni, accanto alla verifica e alla calibrazione.
