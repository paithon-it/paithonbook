---
titolo_ricerca: "RAG avanzato: reranking, query e Self-RAG"
descrizione: "Come migliorare un sistema RAG oltre il recupero ingenuo:
  riscrivere la domanda, riordinare i candidati con il reranking, Self-RAG e
  come valutarlo."
---
# RAG avanzato: oltre il recupero ingenuo

«Su cosa salta il gatto nero?». Nella sezione {doc}`«Cercare per rispondere»
</Transformers/rag>` il retriever in miniatura aveva risposto a questa domanda
quasi correttamente. Al primo posto aveva messo il passaggio giusto, «Il gatto
nero salta sul muro del giardino»; al secondo posto, però, era comparso «Il
gatto dorme accanto ai fornelli», un passaggio che parla dello stesso tema ma
non dice nulla di ciò che la domanda chiede. Quell'errore non era un incidente
isolato, e rivelava un limite di fondo: la qualità della risposta dipende da
ciò che la ricerca consegna al modello.

Se la ricerca non recupera il passaggio giusto, il generatore, cioè il modello
che scrive la risposta, non ha modo di rimediare. Può contare soltanto su ciò
che ricorda, e quando risponde a memoria un modello inventa molto più spesso di
quando legge un testo; per di più, accanto alla risposta non resta la fonte con
cui controllarla. La quota dei passaggi giusti che la ricerca recupera si chiama
*recall*, e fissa un tetto alle risposte che il sistema può fondare su un
documento: [nessun accorgimento applicato in seguito recupera ciò che la
ricerca non ha trovato]{.pt-matita}.

L'articolo che ha introdotto la RAG ha misurato quanto pesi questo tetto, su
*Natural Questions*, una raccolta di domande reali rivolte a un motore di
ricerca. Sulle domande la cui risposta non compare in nessun documento
recuperato, il sistema di Lewis e colleghi risponde correttamente
nell’$11{,}8\%$ dei casi {cite}`lewis2020retrieval`. Si noti che quelle
risposte vengono dalla memoria parametrica del modello, cioè da ciò che i suoi
parametri hanno appreso durante l'addestramento.

Il valore è alto se lo si confronta con un sistema che si limita a *ritagliare*
la risposta dai documenti recuperati: in quei casi un sistema del genere
otterrebbe zero risposte corrette. In assoluto, però, il valore è basso, perché
l’88,2% di quelle domande resta senza una risposta corretta. Il dato riguarda un
sistema del 2020 e una sola raccolta di domande, ma dà l'ordine di grandezza di
ciò che si perde quando la ricerca non trova il passaggio giusto.

Nella sua forma di base, la RAG prende i pochi passaggi più vicini alla domanda
(ad esempio i primi cinque), trovati con il retriever di DPR
{cite}`karpukhin2020dense`, e li inserisce nel prompt prima della risposta.

Con contesti da centinaia di migliaia di token si potrebbe inserire nel prompt
l'archivio intero, e viene da chiedersi se la RAG serva ancora. Li e colleghi
hanno confrontato le due strade, e hanno trovato che il contesto lungo, quando
le risorse sono sufficienti, dà in media risposte migliori, ma a un costo molto
più alto. Il loro metodo, *Self-Route*, sceglie domanda per domanda quale delle
due strade seguire, e si avvicina alle prestazioni del contesto lungo con una
frazione del costo {cite}`li2024ragorlongcontext`. Il contesto lungo, quindi,
non rende superflua la RAG.

Le tecniche che migliorano la RAG di base sono tre, e si distinguono per il
punto in cui intervengono. *Prima* della ricerca si migliora la domanda, e
questo alza la recall.

*Dopo* la ricerca si riordinano i candidati trovati. Il riordino alza la
precisione, cioè la quota di materiale utile fra quello che arriva al
generatore, e permette inoltre di recuperare più candidati all'inizio senza
doverli consegnare tutti al generatore.

*Attorno* all'intero ciclo si lascia al modello la decisione se cercare e
quando farlo, e così si alza la recall sulle domande che una sola ricerca non
basta a risolvere. Resta infine il problema della valutazione, cioè come si
misura se un sistema RAG funziona.

```{figure} ../figures/rag-avanzato.svg
:name: fig-rag-avanzato
:alt: "Sette riquadri collegati da frecce, da sinistra a destra. La domanda dell'utente entra in un riquadro che la riscrive; da lì il percorso si sdoppia in due ricerche fatte in parallelo, una per significato e una per parole così come sono scritte; i due rami si ricongiungono in un riquadro di fusione, che produce una lista unica di una cinquantina di candidati; questi passano a un riordinatore, che ne tiene i primi cinque e li fa scendere all'ultimo riquadro, il modello di linguaggio. In fondo la scritta: recupero generoso a monte, filtro severo a valle."
:width: 100%

La catena completa. Rispetto alla RAG di base cambiano tre cose: la domanda
viene riscritta prima della ricerca, la ricerca è doppia (per significato e per
parole così come sono scritte) e fra il recupero e il modello si inserisce un
riordino.
```

La catena di {numref}`fig-rag-avanzato` segue una sola regola. Il recupero
grezzo, quello all'inizio, deve essere generoso: meglio cento candidati
mediocri che dieci scelti male, perché un passaggio che non entra a questo punto
è perduto. Gli stadi successivi devono essere invece severi, così che al
modello arrivi poco materiale, e buono. La scritta in fondo al disegno riassume
la regola con due espressioni: *a monte* indica l'inizio della catena, *a valle*
la fine.

Delle due ricerche del disegno, la prima è la ricerca densa di «Cercare per
rispondere». Domanda e passaggi sono rappresentati da embedding in
$\mathbb{R}^D$, e si prendono i passaggi più vicini alla domanda, anche quando
non hanno alcuna parola in comune con essa. La seconda è la ricerca sparsa, che
confronta invece i termini della domanda e del passaggio con BM25, una funzione
di punteggio degli anni Novanta. Fuori dal dominio su cui i retriever densi sono
stati addestrati, BM25 resta un termine di confronto difficile da battere
{cite}`thakur2021beir`.

Conviene eseguire entrambe le ricerche perché sbagliano in modi diversi. La
ricerca densa, ad esempio, riconosce che «auto» e «vettura» sono vicine, ma può
non trovare un codice di prodotto scritto nel documento esattamente come nella
domanda; la ricerca sparsa trova subito quel codice, ma davanti a un sinonimo
non trova niente.

Ciascuna ricerca produce una classifica, e il riquadro di fusione del disegno
riunisce le due classifiche in una sola. I loro punteggi, però, non si possono
sommare, perché sono calcolati in modi diversi, come un voto in decimi e uno in
centesimi.

Quando non si hanno esempi su cui calibrare la fusione, il metodo più robusto
scarta i punteggi e conserva soltanto la posizione in classifica: sale chi sta
in alto in entrambe le liste, e resta indietro chi sta in alto in una sola.
Questa regola si chiama **reciprocal rank fusion**. Se invece si dispone di
qualche esempio di cui si conosce la risposta giusta, si può fare di meglio: si
riportano i due punteggi sulla stessa scala e si sommano con un peso calibrato
sugli esempi {cite}`bruch2023fusion`.

La stessa catena si può guardare anche dal punto di vista del tempo,
chiedendosi *quando* se ne sostengono i costi invece che *dove* si interviene: è
ciò che mostra {numref}`fig-rag-due-fasi`.

```{figure} ../figures/extra-rag-spiegato.svg
:name: fig-rag-due-fasi
:alt: "Pipeline RAG divisa in due fasi. La prima, di indicizzazione, si esegue una volta sola: i documenti vengono spezzati in passaggi, ognuno convertito in un vettore e depositato in un archivio di vettori. La seconda, a ogni domanda: la domanda diventa un vettore, si recuperano i passaggi più vicini, e questi entrano nel prompt del modello, che risponde citando le fonti."
:width: 100%

Due fasi con tempi diversi. Nella prima si prepara l'archivio: i documenti si
dividono in passaggi (nel disegno compare il nome inglese, *chunk*), ogni
passaggio viene trasformato in un embedding e conservato in un archivio di
vettori (*vector store*). Questa fase si esegue una volta sola, e il suo
risultato si riusa per tutte le domande. La seconda fase si ripete invece a
ogni domanda: si cercano i passaggi più vicini (*retrieval*), si inseriscono
nel prompt e il modello risponde citando le fonti.
```

Le tecniche che seguono intervengono quasi tutte nella seconda fase, che si
ripete a ogni domanda e determina quanto deve attendere l'utente (la latenza).
Una di esse riguarda invece la prima fase, e il suo costo si sostiene una volta
sola: consiste nel dividere bene i documenti in passaggi e nel dare a ciascun
passaggio un po’ del contesto del documento da cui proviene.

È il caso del *contextual retrieval* di Anthropic. Prima di calcolare
l'embedding di un passaggio e di indicizzarlo per BM25, un modello scrive da
cinquanta a cento token che collocano il passaggio nel suo documento, e questi
token vengono anteposti al passaggio. Sull'insieme di prova di Anthropic, la
quota di passaggi giusti che non compaiono fra i primi venti risultati scende
dal 5,7% al 3,7%, e all’1,9% se si aggiungono BM25 sul testo arricchito e il
riordino {cite}`anthropic2024contextual`. Si tratta però di una misura interna
di un fornitore (settembre 2024).

## Migliorare la domanda: riscrittura ed espansione

In un sistema RAG la *query*, cioè il testo inviato al retriever, non deve per
forza coincidere con la domanda dell'utente, e la prima tecnica consiste proprio
nel renderle diverse. La ricerca per significato presuppone che la query e il
passaggio giusto abbiano embedding vicini; ma [una domanda breve, ellittica o
legata alla conversazione precedente è spesso una query povera]{.pt-matita},
perché non contiene i termini che compaiono nel passaggio giusto.

Ad esempio, chi ha appena letto una pagina sulla manutenzione dell'automobile e
scrive «e il tagliando?» manda alla ricerca tre parole che non dicono di quale
tagliando si tratti, e la ricerca non trova il manuale d'officina.

Per questo fra l'utente e la ricerca si inserisce uno stadio di riscrittura: un
modello di linguaggio riformula la domanda in una o più query pensate *per la
ricerca*.

Lo stadio di riscrittura può lavorare in tre modi, di ambizione crescente. La
**riscrittura** in senso stretto rende esplicito ciò che la domanda sottintende
(«il tagliando» → «manutenzione periodica dell'automobile, intervalli e
operazioni»). L’**espansione** aggiunge alla domanda sinonimi e termini
correlati, così da coprire più modi di dire la stessa cosa. La **multi-query**,
infine, genera diverse riformulazioni della stessa domanda, esegue una ricerca
con ciascuna e fonde i risultati: basta che una sola riformulazione contenga le
parole del documento giusto perché quel documento entri fra i candidati.

`````{tab} Elementare

«Ha qualcosa sul cane?». Se il bibliotecario prende la richiesta alla lettera,
cerca la parola «cane» e ti porta *Il cane di terracotta*, un romanzo che con i
cani non ha niente a che fare. Un bibliotecario esperto, invece, ci pensa un
attimo, capisce che cerchi un libro sull'educazione del cucciolo e fa tre
ricerche mirate: *addestramento del cane*, *comportamento del cucciolo*,
*comandi di base*. Con tre ricerche diverse invece di una sola, sale la
probabilità che almeno una trovi il libro giusto.

C'è poi un trucco che a prima vista sembra assurdo. Invece di cercare con la
*domanda*, cerchi con una **risposta inventata**: chiedi al modello di scrivere
di getto la risposta ideale, anche a costo di sbagliare qualche dettaglio, e
poi cerchi i libri veri che somigliano a quella pagina finta. Le pagine finte
che gli fai scrivere sono tre, diverse fra loro, e cerchi i libri che
somigliano a tutte e tre insieme e anche alla domanda di partenza, come se ne
facessi la media. Così l'errore di una pagina viene compensato dalle altre, e
la domanda conta quanto ciascuna pagina finta, né più né meno.

Il trucco funziona perché una domanda e la sua risposta sono scritte in modi
diversi (la prima chiede, la seconda afferma), mentre due risposte sullo stesso
tema si somigliano. Per questo la pagina finta, che fa da esca, trova i libri
veri meglio di quanto li trovi la domanda. Il metodo si chiama **HyDE**, dai
«documenti ipotetici» che fa scrivere al modello.

Tutto dipende però da chi scrive l'esca. Se a scrivere le tre pagine finte è
qualcuno che di cani non sa niente, le pagine portano lontano dallo scaffale
giusto, e allora è meglio cercare soltanto con la domanda.

In un caso, infine, il trucco non è la prima cosa da provare. Il sistema di
ricerca si può addestrare sul proprio archivio, mostrandogli migliaia di
domande, ciascuna con accanto i libri giusti, finché non impara a trovare
quelli. Chi può permettersi questo addestramento parte da lì. Sopra un sistema
di ricerca già addestrato, l'esca a volte aiuta ancora e a volte peggiora le
cose, e lo si scopre solo provando. HyDE nasce per l'altro caso, quello del
primo giorno, quando l'archivio è nuovo e nessuno vi ha ancora cercato niente.

`````

`````{tab} Superiore

Il metodo che interroga l'indice con una risposta inventata, invece che con la
domanda, si chiama **HyDE** (*Hypothetical Document Embeddings*
{cite}`gao2023hyde`), e affronta un problema geometrico preciso: l'asimmetria
fra query e documenti. Consideriamo una domanda («su cosa salta il gatto?») e il
passaggio che le risponde («il gatto salta sul muro»). I due testi hanno forma
diversa, e un encoder addestrato in modo generico può collocarli meno vicini di
quanto sarebbe desiderabile. HyDE aggira l'ostacolo: chiede a un LLM di
generare $M$ documenti *ipotetici* di risposta e interroga l'indice con la
media dei loro embedding e di quello della query,

$$
\mathbf{v}_{\text{ricerca}} = \frac{1}{M+1} \Big( \sum_{i=1}^{M} E_p(\tilde{d}_i) + E_p(q) \Big),
\qquad \tilde{d}_i \sim \mathrm{LLM}(\,\cdot \mid q\,),
$$

dove $q$ è la domanda, le $\tilde{d}_i$ sono $M$ risposte ipotetiche
campionate in modo indipendente dal modello condizionato sulla domanda, $E_p$ è
l'encoder dei passaggi e $\mathbf{v}_{\text{ricerca}}$ è il vettore con cui si
interroga l'indice. L'encoder dei passaggi è lo stesso che ha indicizzato
l'archivio, e qui codifica anche la query, trattata come un documento in più.
Il campionamento è essenziale: con una decodifica deterministica le $M$
generazioni coinciderebbero, e la media si ridurrebbe a un solo embedding.

L'idea è che le $\tilde{d}_i$, anche se possono contenere errori fattuali, si
trovano nella regione dello spazio occupata dalle risposte, la stessa in cui si
trovano i passaggi veri, e somigliano a questi più di quanto vi somigli la
domanda. Il termine $E_p(q)$, però, non va interpretato come un'àncora: la
query entra nella media con peso $1/(M+1)$, cioè conta quanto una delle
ipotesi, e già con pochi documenti generati il suo contributo è minoritario.

I documenti ipotetici, generati dall'LLM e poi codificati con l'encoder dei
documenti, servono soltanto a guidare il recupero: non entrano nella risposta
finale, e con loro ne restano fuori le allucinazioni che possono contenere.

Il lavoro originale dichiara anche le condizioni in cui il metodo è valido.
HyDE è pensato per il caso in cui non si dispone di etichette di rilevanza, e
usa un unico encoder contrastivo non supervisionato sia per le query sia per i
documenti. Gli autori dicono esplicitamente che l'uso con un retriever messo a
punto sul proprio dominio *non è quello previsto*.

I risultati sono più sfumati di quanto si legga di solito. La metrica è
l’**nDCG@10**, che premia le classifiche in cui i documenti giusti compaiono in
alto, nei primi dieci posti, e i suoi valori sono espressi qui in centesimi.

Nel caso per cui è nato, quello senza etichette, HyDE porta l'nDCG@10 su TREC
DL19 e DL20 a $61{,}3$ e $57{,}9$ (Tab. 1 dell'articolo, generatore InstructGPT
a temperatura $0{,}7$). Per confronto, BM25 ottiene $50{,}6$ e $48{,}0$, e il
Contriever da cui HyDE parte $44{,}5$ e $42{,}1$. I retriever addestrati con
le etichette ottengono $62{,}2$ e $65{,}3$ (DPR), $64{,}5$ e $64{,}6$ (ANCE),
$62{,}1$ e $63{,}2$ (Contriever messo a punto). In sintesi, HyDE quasi
pareggia i retriever supervisionati su DL19, e resta da cinque a sette punti
sotto di loro su DL20.

Quando invece HyDE si applica sopra un retriever già addestrato sul dominio, il
risultato dipende da due fattori: la qualità del modello che genera le ipotesi,
che stabilisce se si guadagna o si perde, e la raccolta su cui si misura, che
stabilisce di quanto. Con un generatore forte HyDE migliora anche quel
retriever, ma in modo asimmetrico: su DL19 il punteggio passa da $62{,}1$ a
$67{,}4$, su DL20 da $63{,}2$ a $63{,}5$, cioè di tre decimi di punto, una
differenza trascurabile. Con generatori più deboli, invece, HyDE peggiora il
retriever su entrambe le raccolte, di poco. Dove le etichette ci sono, HyDE va
dunque provato e misurato, e il suo guadagno non si può dare per scontato.

Gli autori stessi legano HyDE a una fase precisa della vita di un sistema.
Il primo giorno, quando non c'è ancora niente su cui addestrare un retriever,
si usa HyDE; poi, man mano che il registro delle ricerche cresce, il traffico
passa a un retriever supervisionato, e a HyDE restano le domande rare e nuove.

Si noti anche che nella formula di HyDE compare un solo encoder, mentre il
bi-encoder di DPR esprime la similarità come $E_q(q)^\top E_p(d)$, con due reti
distinte. Applicare la procedura di HyDE a un indice costruito con due encoder
vorrebbe dire codificare la query con la rete sbagliata.

Le riscritture multi-query, invece, si formalizzano come unione dei risultati,
che spesso si fondono con la reciprocal rank fusion
{cite}`cormack2009reciprocal`. Con le lettere di «Cercare per rispondere», a
ogni documento $d$ si assegna il punteggio
$\mathrm{RRF}(d) = \sum_{m} 1/(c + \mathrm{rank}_m(d))$, dove la somma scorre
le liste $m$ e $\mathrm{rank}_m(d)$ è il rango di $d$ nella lista $m$, contato
da $1$; una lista che non contiene $d$ non contribuisce alla somma. Il
parametro $c$, infine, è una costante di smorzamento ($60$ nell'articolo
originale) che attenua il divario fra i primi posti: con $c = 60$ il primo posto
vale $1/61 \approx 0{,}0164$ e il decimo $1/70 \approx 0{,}0143$.

Ne segue che un documento che si trova al decimo posto in due liste
($\approx 0{,}029$) supera un documento che si trova al primo posto in una sola
lista: la fusione premia l'accordo fra le liste più del primo posto in una di
esse.

`````

## Riordinare i candidati: il reranking

Riordinare significa prendere i candidati che la ricerca ha trovato e metterli
di nuovo in fila, con più cura. Prima, però, occorre chiarire come un archivio
reale trovi i vicini più prossimi della domanda senza confrontarla con ogni
vettore.

Gli embedding del mini-archivio di «Cercare per rispondere» avevano quattro
componenti leggibili, ognuna delle quali misurava quanto la frase parlasse di un
tema (gatti, muri, automobili, cucina). In un sistema reale, invece, gli
embedding hanno da qualche centinaio a qualche migliaio di componenti, e nessuna
ha un significato leggibile, perché è l'addestramento a stabilirne i valori.

La ricerca esatta confronta la domanda con ogni vettore dell'archivio, uno alla
volta, e ha un costo $O(ND)$, dove $N$ è il numero dei vettori e $D$ il numero
delle loro componenti. Questo costo diventa insostenibile quando i passaggi sono
milioni e le domande arrivano una dopo l'altra.

Per questo si usano gli indici approssimati dei vicini più prossimi, che
rinunciano alla garanzia di trovare *sempre* il vicino esatto e ottengono in
cambio una ricerca enormemente più rapida. Uno dei più usati, HNSW, costruisce
un grafo a strati ({numref}`fig-hnsw`): in alto ci sono pochi nodi, collegati da
archi lunghi, mentre in basso ci sono tutti i nodi, ciascuno collegato soltanto
ai suoi vicini. La ricerca percorre il grafo dall'alto verso il basso, e durante
la discesa può perdere qualche buon candidato: è un altro motivo per mantenere
generoso il recupero grezzo.

```{figure} ../figures/vector-database.svg
:name: fig-hnsw
:alt: "Tre file di punti sovrapposte, etichettate strato 2 in alto, strato 1 al centro e strato 0 in basso. In cima pochi punti, collegati da linee lunghe che scavalcano metà del disegno; scendendo, i punti si infittiscono e le linee si accorciano; in basso ci sono tutti i punti, collegati solo ai loro vicini immediati. Il percorso di ricerca, marcato più scuro, entra in alto a sinistra, scende alla fila di mezzo, la percorre verso destra e scende ancora fino al punto colorato, marcato «più vicino». In fondo la legenda: grandi balzi in alto, passi corti in basso."
:width: 92%

Come si cerca fra milioni di vettori senza confrontarli tutti. Gli strati alti
servono a raggiungere la zona giusta con pochi salti lunghi, quelli bassi a
trovare il vicino più prossimo con passi corti.
```

La seconda tecnica agisce a valle del recupero, e si basa sulla distinzione fra
due modi di confrontare una domanda con un passaggio. Il *bi-encoder* codifica
domanda e passaggio separatamente e li confronta con un prodotto scalare. Gli
embedding dei passaggi si calcolano così una volta sola, quando si prepara
l'archivio, e la ricerca è velocissima.

Il *cross-encoder*, invece, passa i due testi insieme a un unico Transformer,
che restituisce un punteggio di pertinenza per la coppia. È
molto più accurato del bi-encoder, perché i token di un testo possono prestare
attenzione a quelli dell'altro, e il modello può così accorgersi che una frase
parla dello stesso argomento della domanda senza rispondervi. Con il
cross-encoder, però, non si può calcolare niente in anticipo, e confrontare in
questo modo la domanda con milioni di documenti è fuori discussione. La
soluzione è usare i due modelli in due stadi.

Il primo stadio, affidato al bi-encoder, svolge la maggior parte del lavoro:
percorre l'archivio con l'indice approssimato e restituisce molti candidati
grezzi (cinquanta, cento), più dei pochi passaggi che il modello leggerà alla
fine. Fra tanti candidati, si spera, ci sono anche i migliori. Il secondo stadio
è il reranker, un cross-encoder che si applica *solo* a questa rosa ristretta e
la riordina con cura: porta in alto i passaggi che rispondono alla domanda e in
basso quelli quasi-pertinenti. In sintesi, [il compromesso consiste nel
recuperare molto e in fretta, e poi nel riordinare pochi candidati con
cura]{.pt-matita}.

`````{tab} Elementare

Per un posto di lavoro arrivano mille curriculum, e un colloquio dura due ore:
nessuno può fare tanti colloqui. Prima si fa una scrematura rapida,
dedicando un solo sguardo a ogni foglio, e si tengono i cinquanta candidati più
promettenti; il colloquio vero, che richiede tempo ma permette di capire chi hai
davanti, si fa *solo* a quei cinquanta. Il bi-encoder è la scrematura: è veloce
e superficiale, ma va bene per scartare i candidati chiaramente fuori tema. Il
cross-encoder è il colloquio: è lento, ma guarda *insieme* il candidato e il
posto da coprire, e non si lascia ingannare da chi a prima vista sembra adatto
ma non ha ciò che il posto richiede. Fare il colloquio a tutti e mille sarebbe
rovinoso; farlo ai cinquanta rimasti dopo la scrematura è la scelta giusta.

La scrematura, però, perde i dettagli. Un'occhiata al foglio intero lascia
un'impressione sola, e il candidato che ha proprio ciò che serve, ma scritto in
una riga, si confonde con tutti gli altri. Chi legge molti curriculum usa allora
una via di mezzo, e li esamina requisito per requisito. Per il requisito «sa
l'inglese?» cerca la riga del curriculum che gli si avvicina di più («tre anni a
Londra»), per «sa guidare?» la riga più vicina a quel requisito («patente B»),
e alla fine somma quanto ciascuna delle righe trovate somigliava al proprio
requisito. Le righe di ogni curriculum si possono schedare in anticipo, prima
ancora di sapere per quale posto serviranno, e al momento della selezione
restano da fare soltanto gli abbinamenti.

Questo metodo è accurato quasi quanto il colloquio, perché esamina i dettagli
uno per uno, e veloce quasi quanto la scrematura, perché la maggior parte del
lavoro è già stata fatta. Lo svantaggio è lo schedario, che diventa molto più
grande, perché contiene una scheda per ogni riga invece che una per candidato
(esistono però modi per ridurlo parecchio). Il metodo si chiama **ColBERT**.

`````

`````{tab} Superiore

La struttura che rende possibile la ricerca a strati è **HNSW**
{cite}`malkov2020hnsw` (*Hierarchical Navigable Small World*): un grafo a più
livelli, in cui gli strati alti contengono pochi nodi collegati da archi lunghi,
adatti ad attraversare rapidamente lo spazio, e quelli bassi contengono tutti i
punti, con archi soltanto fra vicini. La discesa strato per strato è una
ricerca *approssimata*: rinuncia alla garanzia di esattezza, e in cambio il
numero di confronti cresce molto più lentamente della dimensione
dell'archivio. Raddoppiando i vettori servono pochi confronti in più, e non il
doppio.

Gli autori sostengono che questa crescita sia logaritmica rispetto a $N$, il
numero di vettori nell'archivio, ma non si tratta di un teorema. Il loro
argomento vale per un grafo di Delaunay esatto e di grado limitato, mentre HNSW
ne costruisce soltanto un'approssimazione; inoltre la loro verifica
sperimentale riguarda dati sintetici a bassa dimensione.

In particolare, a quattro dimensioni il parametro di ricerca necessario per una
recall fissata smette di crescere quando l'archivio si allarga. A otto
dimensioni, cercando dieci vicini con la recall fissata a $0{,}95$, gli autori
osservano sui dati una complessità «non peggiore che logaritmica», che però non
dimostrano in generale.

Il logaritmo, poi, riguarda soltanto $N$. Il numero di componenti dei vettori
conta ancora: incide sul costo di ogni singolo confronto e, sui dati reali ad
alta dimensione (duecento milioni di descrittori SIFT a 128 dimensioni), si
traduce anche in uno scostamento dall'andamento logaritmico, che gli autori
stessi registrano.

In termini formali, il primo stadio ordina l'archivio secondo la similarità del
bi-encoder già incontrata, $E_q(q)^\top E_p(d)$, e ne trattiene i primi $k_1$.
Qui $d$ è il passaggio ed $E_p$ il suo encoder; le lettere sono quelle usate per
HyDE, mentre «Cercare per rispondere» chiamava gli stessi due oggetti $z$ ed
$E_z$.

Il secondo stadio riordina questi $k_1$ passaggi con il punteggio del
cross-encoder, $\mathrm{score}(q, d) = \mathrm{CrossEnc}([q; d])$, dove
$[q; d]$ è la concatenazione dei due testi, data in ingresso a un unico
Transformer. Del nuovo ordinamento tiene poi i primi $k$, cioè i passaggi che
entreranno nel prompt del generatore. Si sceglie $k_1 \gg k$: tipicamente
$k_1$ è dell'ordine delle decine o delle centinaia, mentre $k$ vale poche
unità. La dimensione dell'archivio è invece $N$, che supera questi valori di
parecchi ordini di grandezza.

Il costo del reranking è di $k_1$ inferenze del cross-encoder per ogni query.
Con quei valori di $k_1$ il costo è accettabile, mentre sull'intero archivio
sarebbe proibitivo.

La disposizione a stadi è stata studiata da Nogueira, Yang, Cho e Lin, che la
realizzano con un cross-encoder BERT (*monoBERT*) e mostrano sperimentalmente
che $k_1$ regola l'equilibrio fra qualità e latenza
{cite}`nogueira2019multistage`. Aumentando $k_1$ si guadagna recall, ma cresce
anche la latenza; il valore giusto dipende perciò da quanto la latenza conti nel
sistema che si sta costruendo.

Fra i due estremi esiste una via di mezzo: l’interazione tardiva (*late
interaction*) di ColBERT {cite}`khattab2020colbert`. Invece di ridurre ogni
testo a *un* vettore, come il bi-encoder, o di ricalcolare l'attenzione
congiunta a ogni query, come il cross-encoder, ColBERT conserva un embedding
*per token* e calcola la rilevanza con l'operatore **MaxSim**:

$$
s(q, d) = \sum_{i \,\in\, q} \max_{j \,\in\, d}\; E(q_i)^\top E(d_j),
$$

dove $q_i$ è l’$i$-esimo token della query, $d_j$ il $j$-esimo token del
documento ed $E(\cdot)$ il loro embedding contestuale. Qui l'encoder è uno solo,
ma legge la query e il documento con un marcatore diverso in testa. In altre
parole, per ogni token della domanda si cerca il token del documento che gli
corrisponde meglio, e si sommano le similarità così trovate. Il confronto è
fine, token per token, e tuttavia gli embedding dei documenti si possono
calcolare in anticipo, offline, come nel bi-encoder.

Nell'articolo originale ColBERT ottiene prestazioni paragonabili a quelle dei
reranker basati su BERT, con una latenza più bassa di due ordini di grandezza e
con quattro ordini di grandezza in meno di operazioni per query. Lo svantaggio
è un indice molto più grande, perché contiene un vettore per ogni token e non
per ogni passaggio. ColBERTv2 lo riduce da sei a dieci volte, rappresentando i
vettori come scarti da un centroide e comprimendoli
{cite}`santhanam2022colbertv2`.

`````

Vediamo ora il riordino all'opera, estendendo il retriever in miniatura di
«Cercare per rispondere». Teniamo lo stesso mini-archivio e la stessa domanda,
e aggiungiamo lo stadio di reranking. Nel mini-archivio ogni frase è riassunta
da quattro numeri, uno per ciascuno dei quattro temi presenti (gatti, muri,
automobili, cucina).

Il punteggio del primo stadio è il coseno fra gli embedding, la stessa misura
con cui era stato costruito il retriever originale. Poiché le coordinate di
questo esempio giocattolo sono positive, il coseno è compreso fra $0$ (niente in
comune) e $1$ (stessa direzione).

Il cross-encoder dell'esempio è simulato, cioè non è un vero modello
addestrato, ma imita la caratteristica essenziale: legge la domanda e il
passaggio insieme, come una coppia. Il bi-encoder, invece, ha ridotto ogni
frase a un solo punto, e in quel punto «gatto» e «salta» sono ormai mescolati.

Il reranker simulato conta quanti concetti della domanda il passaggio copre.
Guardando i due testi insieme si vede se il gatto e il saltare sono presenti
tutti e due, e questo decide la pertinenza: a rispondere alla domanda è un
gatto *che salta*, non il gatto o il saltare presi separatamente.

Il calcolo segue una regola esatta, che si può applicare a mente. Ogni concetto
della domanda che il passaggio copre vale un punto, e ogni coppia di concetti
coperti insieme ne vale due. La domanda contiene tre concetti (gatto, nero,
saltare). Il passaggio giusto li copre tutti e tre, e ottiene quindi $3$ punti
per i concetti più $2 \times 3 = 6$ per le tre coppie che se ne ricavano, in
tutto $9$. Il passaggio «Il gatto dorme accanto ai fornelli» copre soltanto il
concetto «gatto»: un concetto e nessuna coppia, cioè un punto.

Il premio alle coppie non cambia la classifica, perché il punteggio si riduce
al quadrato del numero di concetti coperti, e il quadrato cresce insieme a quel
numero. Con $u$ concetti coperti le coppie sono $u(u-1)/2$, e
$u + 2 \cdot u(u-1)/2 = u^2$: nell'esempio, $3^2 = 9$ contro $1^2 = 1$. Il
premio allarga però la *distanza* fra i punteggi, ed è questo che serve qui.

Un cross-encoder reale non conta le coppie: legge quali concetti compaiono e
come sono legati fra loro nella frase, e impara a farlo dagli esempi, senza che
nessuno ne scriva le regole a mano.

```python
import torch
from itertools import combinations

# --- Stadio 1: recupero grezzo con il bi-encoder ---
# stesso mini-archivio della sezione «Cercare per rispondere»:
# quattro dimensioni leggibili [gatti, muri/casa, automobili, cucina].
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
E = E / E.norm(dim=1, keepdim=True)   # righe normalizzate: prodotto = coseno

domanda = "Su cosa salta il gatto nero?"
q = torch.tensor([0.9, 0.7, 0.0, 0.0])
q = q / q.norm()

# il bi-encoder e' veloce, quindi copre tutto l'archivio (qui sei passaggi, e
# li confrontiamo davvero uno a uno; in un archivio vero si userebbero gli
# strati della figura, che coprono tutto senza toccare tutto). Ma e' grezzo.
# recuperiamo di proposito piu' candidati di quanti ne serviranno: sono il
# terreno di caccia dello stadio successivo.
sim = E @ q
val, cand = torch.topk(sim, k=4)

print("Stadio 1 - bi-encoder (veloce, tutto l'archivio):")
for v, i in zip(val, cand):
    print(f"  coseno {v:.2f}  {passaggi[i]}")

# --- Stadio 2: reranking con un "cross-encoder" didattico ---
# Il bi-encoder ha collassato ogni frase in un unico vettore: cosi' un
# passaggio che condivide solo il tema "gatto" gli sembra vicino. Un
# cross-encoder legge domanda e passaggio INSIEME. Qui lo simuliamo con i
# concetti dei due testi, allargando la distanza fra chi copre tutta la
# domanda e chi ne copre un pezzo: a rispondere non e' il gatto, ne' il
# saltare, ma un gatto CHE SALTA.
concetti = {
    domanda: {"gatto", "nero", "saltare"},
    0: {"gatto", "nero", "saltare", "muro", "giardino"},  # copre tutto: risponde
    1: {"muro", "portante", "solaio"},
    2: {"vettura", "garage"},
    3: {"auto", "centro"},
    4: {"gatto", "dormire", "fornelli"},   # solo il tema "gatto": quasi-pertinente
    5: {"ricetta", "burro"},
}

def cross_encoder(domanda, i):
    """Punteggio della COPPIA (domanda, passaggio), non del solo passaggio.
    Ogni concetto della domanda coperto vale 1; ogni coppia di concetti
    coperti INSIEME vale 2, e i due termini insieme fanno il quadrato dei
    concetti coperti: stessa classifica, distanze molto piu' larghe."""
    coperti = concetti[domanda] & concetti[i]
    return len(coperti) + 2 * len(list(combinations(coperti, 2)))

# il cross-encoder e' costoso: lo applichiamo SOLO ai candidati dello stadio 1
riordino = sorted(cand.tolist(), key=lambda i: cross_encoder(domanda, i),
                  reverse=True)

print("\nStadio 2 - cross-encoder (preciso, solo sui 4 candidati):")
for i in riordino:
    print(f"  pertinenza {cross_encoder(domanda, i):.1f}  {passaggi[i]}")

# ora che i punteggi sono separati, una soglia ha senso: passa solo chi si
# avvicina al migliore, invece di riempire a forza un numero fisso di posti.
# Il minimo assoluto non e' un dettaglio: se nessuno rispondesse varrebbero
# tutti zero, e meta' di zero lascia passare tutti.
migliore = cross_encoder(domanda, riordino[0])
soglia = max(migliore / 2, 1)
rosa = [i for i in riordino if cross_encoder(domanda, i) >= soglia]

print("\nAl generatore va solo chi raggiunge meta' del punteggio migliore:")
for n, i in enumerate(rosa, 1):
    print(f"  [{n}] {passaggi[i]}")
```

```text
Stadio 1 - bi-encoder (veloce, tutto l'archivio):
  coseno 0.99  Il gatto nero salta sul muro del giardino.
  coseno 0.78  Il gatto dorme accanto ai fornelli.
  coseno 0.69  Il muro portante sostiene il solaio.
  coseno 0.10  L'auto storica sfila per il centro.

Stadio 2 - cross-encoder (preciso, solo sui 4 candidati):
  pertinenza 9.0  Il gatto nero salta sul muro del giardino.
  pertinenza 1.0  Il gatto dorme accanto ai fornelli.
  pertinenza 0.0  Il muro portante sostiene il solaio.
  pertinenza 0.0  L'auto storica sfila per il centro.

Al generatore va solo chi raggiunge meta' del punteggio migliore:
  [1] Il gatto nero salta sul muro del giardino.
```

L'ordine dei primi due passaggi non cambia: il quasi-pertinente «Il gatto dorme
accanto ai fornelli» era secondo e resta secondo. Cambia invece il significato
della distanza fra il primo e il secondo. Il bi-encoder dava loro $0{,}99$ e
$0{,}78$, e in questo esempio basterebbe già una soglia a $0{,}9$ per
separarli; ma è un effetto dei sei vettori scritti a mano.

Con un modello reale, la scala dei coseni cambia da un modello all'altro e da
una domanda all'altra: un coseno di $0{,}8$ può voler dire «risponde» per una
domanda e «parla d'altro» per un'altra. Una soglia fissa sui coseni, per
questo, non si può trasferire da un caso all'altro.

Il cross-encoder simulato dà $9{,}0$ contro $1{,}0$ perché la sua regola eleva
al quadrato il numero di concetti coperti. Un cross-encoder reale, invece, è
addestrato a separare i passaggi che rispondono da quelli che parlano soltanto
dello stesso tema, e sul suo punteggio una soglia si può calibrare una volta
sola, su un campione di domande di cui si conosce la risposta.

In generale, senza una soglia affidabile l'unica regola possibile è «prendi i
primi $k$», che riempie i posti disponibili anche con passaggi che non
rispondono. Con punteggi ben separati, invece, si può fissare una soglia.
Nell'esempio passa chi raggiunge metà del punteggio migliore, cioè $4{,}5$, e
l'unico passaggio che la raggiunge è quello con $9$ punti. Una soglia pari a
metà del migliore richiede però un minimo assoluto, che qui è un punto: se
nessun passaggio rispondesse, i punteggi sarebbero tutti zero, e la soglia, metà
di zero, li lascerebbe passare tutti.

Al generatore arriva così un solo passaggio, quello giusto. «Il muro portante
sostiene il solaio», che pure ha una parola in comune con la risposta, riceve
zero punti, e il risultato è corretto: la domanda riguardava un gatto che salta,
e non i solai.

Nell'esempio il riordino non ha alzato la recall, perché il passaggio giusto
era già stato recuperato; ha alzato invece la precisione, cioè la quota di
passaggi utili fra quelli consegnati al generatore. Le due misure descrivono
problemi diversi: la recall dice quanto materiale utile si è perso durante la
ricerca, la precisione quanto materiale irrilevante accompagna quello utile. Il
tetto delle risposte fondate su un documento resta la recall, perché un
passaggio che la ricerca non trova non si può recuperare in seguito; la
precisione, invece, si può alzare a valle.

## Il RAG che si corregge: Self-RAG e RAG agentico

Le tecniche viste finora migliorano una catena che resta rigida: cerca sempre,
e una volta sola, poi genera la risposta. Una catena così sbaglia in due modi
opposti: cerca anche quando non serve, e a volte cerca troppo poco.

Cercare quando non serve è uno spreco, e non soltanto di tempo. La richiesta
«Traduci "buongiorno" in francese», ad esempio, non ha bisogno di alcun
archivio, ma il sistema rigido cerca lo stesso, e ciò che trova finisce nel
prompt: passaggi irrilevanti, che possono distrarre il modello da una richiesta
semplice.

All'opposto, cercare una volta sola a volte non basta. Per alcune domande la
risposta si ottiene combinando due fatti che si trovano in documenti diversi, e
nessuna ricerca singola li restituisce insieme, perché per trovare il secondo
fatto bisogna conoscere il primo. In questi casi il sistema rigido non fallisce
per distrazione, ma per il modo stesso in cui è costruito.

[La terza tecnica affida al modello le decisioni sul recupero: se cercare,
quando e quante volte]{.pt-matita}.

Al secondo problema, quello delle domande che combinano più fatti, si può
rispondere anche in un altro modo: invece di cercare più volte, si cambia la
forma dell'archivio. Se i fatti sono conservati in un *knowledge graph*, cioè in
un grafo di conoscenza fatto di terne (soggetto, relazione, oggetto) come (Roma,
capitale di, Italia), combinare due fatti vuol dire percorrere due archi.
L'idea è sviluppata nella {doc}`sezione sui knowledge graph
</GraphNeuralNetwork/knowledge-graph>`, fra le reti su grafi.

GraphRAG {cite}`edge2024graphrag` ha un nome che richiama i knowledge graph,
ma affronta un problema diverso. Costruisce il grafo a partire dal corpus con un
modello di linguaggio, e riassume in anticipo i gruppi di entità collegate fra
loro. Serve soprattutto per le domande che riguardano l'intero corpus («quali
sono i temi principali di questi documenti?»), a cui nessuna ricerca che
restituisca pochi passaggi può rispondere.

`````{tab} Elementare

Torniamo allo studente di «Cercare per rispondere», quello che sostiene un
esame a libro aperto. Lo studente ingenuo apre il libro *a ogni* domanda, anche
quando gli chiedono «quanto fa sette per otto»: perde tempo e rischia di
copiare la pagina sbagliata. Lo studente maturo, invece, fa tre cose in più.

Per prima cosa si chiede *se* il libro gli serve, e non se lo chiede una volta
sola: a metà di una risposta può accorgersi che gli manca una data che non
ricorda, e allora apre il libro; alle domande di cui conosce già la risposta
risponde senza aprirlo. Quando la pagina che ha davanti gli basta anche per la
frase successiva, non ne cerca un'altra e continua con quella.

Poi, quando apre il libro, rilegge con occhio critico ciò che trova, e si fa due
domande diverse. La prima riguarda la pagina: «questa pagina risponde alla
domanda che mi hanno fatto, o l'ho aperta a caso?». La seconda riguarda ogni
riga che scrive: «quello che sto scrivendo è davvero scritto qui, o l'ho
aggiunto io?». Alla fine, che abbia aperto il libro o no, se ne fa una terza:
«quello che ho scritto serve a chi me l'ha chiesto?».

Infine, se una pagina non basta, ne apre un'altra, e poi un'altra ancora,
finché non ha raccolto tutto quello che gli serve. E se gli vengono in mente due
modi di rispondere, consegna quello che le pagine aperte sostengono meglio, e
non quello che suona meglio.

Uno studente meno sicuro di sé si comporta in un altro modo: prima di usare le
pagine che ha aperto, chiede a un compagno di controllarle. Se il compagno dice
«sono quelle giuste», le usa, ma ne tiene soltanto le righe che servono; se dice
«non c'entrano», le chiude e va a cercare altrove, in rete; se non è sicuro, lo
studente fa tutte e due le cose.

In tutti questi casi la consultazione del libro smette di essere un gesto
automatico (apri, copia) e diventa un piccolo ciclo di decisioni: mi serve
cercare? ho trovato la cosa giusta? quello che ho scritto si trova nelle pagine?
serve a chi me l'ha chiesto? mi manca ancora qualcosa?

Chiedersi da sé se serve aprire il libro, rileggere con occhio critico ciò che
si è trovato e controllare alla fine se la risposta serve davvero sono i
comportamenti di un modello chiamato **Self-RAG**, cioè «RAG che si controlla
da sola». Affidare il controllo delle pagine a un compagno corrisponde invece
al **Corrective RAG**, o CRAG. Tornare a cercare tutte le volte che serve,
infine, è ciò che fa la **RAG agentica**: in questo caso la ricerca smette di
essere un passo obbligato e diventa uno strumento che si usa quando si vuole.

`````

`````{tab} Superiore

Il primo comportamento, decidere se cercare e giudicare ciò che si è trovato,
è quello di Self-RAG {cite}`asai2024selfrag`, un modello addestrato a emettere,
intercalati al testo, speciali **token di riflessione**. Le etichette per
l'addestramento vengono da un modello critico, a sua volta addestrato su
giudizi di GPT-4: è il critico a inserire i token nel corpus, una volta per
tutte, prima che il generatore venga addestrato. Il generatore impara poi con
l'obiettivo consueto, cioè prevedere il token successivo, token di riflessione
compresi, e non ha più bisogno di alcun critico.

Un token *Retrieve* decide, passo per passo, se in quel momento serve un
recupero. Può valere `sì`, `no` o `continua`, e il terzo valore indica di
mantenere il passaggio corrente invece di cercarne un altro. Quando il recupero
avviene, altri token, detti *critici*, esprimono tre giudizi distinti: se il
passaggio è rilevante per la domanda, se la frase appena generata è sostenuta
da quel passaggio o lo travisa, e se la risposta nel suo complesso è utile a chi
ha fatto la domanda. Quest'ultimo giudizio è l'unico dei tre che non considera
alcun passaggio, e viene emesso anche quando il recupero non è avvenuto.

In inferenza, una ricerca a fascio (*beam search*) condotta frase per frase
sceglie il seguito con il punteggio più alto. Il punteggio somma alla
probabilità del testo una combinazione pesata delle probabilità dei token
critici, e i pesi si possono modificare al momento dell'uso, secondo ciò che
conta di più. Il modello impara così non solo a rispondere, ma anche a
*criticare le proprie fonti e sé stesso*, e diventano più rari i casi in cui un
passaggio recuperato ma irrilevante porta la risposta fuori strada.

Una variante dello stesso comportamento, Corrective RAG (CRAG)
{cite}`yan2024crag`, porta il giudizio fuori dal generatore. Un valutatore
leggero (un T5-large messo a punto) assegna una confidenza ai documenti
recuperati e, in base a questa, attiva una di tre azioni. Se giudica i documenti
corretti (*Correct*), li scompone in frammenti, scarta quelli irrilevanti e
ricompone il resto; se li giudica errati (*Incorrect*), li scarta e ricorre a
una ricerca sul web; se il giudizio è incerto (*Ambiguous*), usa tutte e due le
fonti. CRAG funziona con qualunque retriever e qualunque generatore, perché non
richiede di riaddestrare nessuno dei due.

Il secondo comportamento, tornare a cercare finché serve, è quello della RAG
agentica, in cui il recupero smette di essere un passo obbligato della pipeline
e diventa uno strumento che un agente può invocare quando vuole, più volte,
all'interno di un ciclo. È il
*tool use* applicato alla ricerca: un modello che ragiona, decide di chiamare
uno strumento, ne legge il risultato e sceglie la mossa successiva. L'agente
formula una query, esamina i risultati, si accorge che gli manca
un'informazione, formula una seconda query mirata, e ripete il ciclo finché non
ha raccolto abbastanza elementi per rispondere. È ciò che serve per le domande
**multi-hop**, la cui risposta si ottiene combinando fonti che nessuna ricerca
singola restituisce insieme.

`````

Ogni iterazione in più (una riscrittura, un riordino, una seconda ricerca, una
pausa in cui il modello si chiede se ciò che ha trovato serve davvero) richiede
di far lavorare il modello un'altra volta. Con ciascuna aumentano l'attesa e la
spesa, che si calcola sui token in ingresso e in uscita. Una RAG agentica che
esegue cinque iterazioni costa più di cinque volte un recupero singolo, perché
a ogni iterazione il modello rilegge tutto ciò che ha raccolto fino a quel
momento. Questa rilettura si paga per intero, a meno di usare la *cache
dei prefissi* che alcuni fornitori offrono: con la cache, la parte già vista
costa una frazione del prezzo pieno (un decimo, nel listino standard di
Anthropic del 2026).

Anche con la cache, il costo totale cresce più che linearmente con il numero di
iterazioni, e non è detto che la qualità cresca nella stessa misura. La domanda
da porsi nel progettare il sistema non è «quante iterazioni posso fare», ma
«qual è il numero minimo di iterazioni che risolve *questa* classe di domande»;
per le domande semplici, spesso, la risposta è zero.

## Valutare un sistema RAG

Per stabilire quale tecnica migliori davvero il sistema serve una misura. Un
sistema RAG ha due componenti, il retriever e il generatore, e una risposta
sbagliata può dipendere dall'uno o dall'altro: o la ricerca non ha trovato il
documento giusto, oppure il documento c'era e il generatore lo ha ignorato o lo
ha letto male. Un voto unico non distingue questi casi e non indica dove
intervenire, e per questo servono misure separate.

`````{tab} Elementare

Un compito che cita le fonti non si corregge con un voto solo, perché le cose da
guardare sono tre, e sono diverse fra loro. La prima è la **fedeltà**: prendi la
risposta, la dividi nelle singole affermazioni e per ognuna controlli se si
trova davvero nella pagina citata. Se la pagina conferma otto affermazioni su
dieci, la fedeltà vale $0{,}8$: questo è un voto, mentre dire soltanto che la
risposta è «fedele» non lo è.

La seconda è la **pertinenza**: la risposta parla della domanda che avevi fatto,
o divaga su un tema vicino? Per saperlo basta coprire la domanda e chiedersi a
quale domanda risponderebbe quel testo: se vengono in mente domande molto
diverse da quella vera, la risposta divaga.

La terza è la **qualità della ricerca**: chi ha svolto il compito ha aperto le
pagine giuste, oppure ne ha aperte di inutili e ha saltato qualche pagina
essenziale?

Per giudicare la fedeltà e la pertinenza ti basta avere davanti il compito, e
lo stesso vale per metà della qualità della ricerca, perché nel compito vedi
direttamente le pagine inutili che sono state aperte. Accorgersi che è stata
saltata una pagina essenziale è invece più difficile: devi sapere tu quali
erano le pagine giuste, cioè devi aver preparato la soluzione in anticipo.
Prepararla richiede lavoro, e spesso si rinuncia.

Quando i compiti sono migliaia, la tentazione è affidare la correzione a un
altro modello, che legge risposta e fonti e assegna i voti in un attimo. È una
soluzione molto comoda, a patto di ricordare che anche questo esaminatore ha le
sue debolezze: premia le risposte lunghe, favorisce la prima risposta che ha
letto e, secondo alcune misure, preferisce le risposte scritte da lui stesso.
Per questo va controllato come si controlla uno studente che si autovaluta: su
un campione di compiti si confrontano i suoi voti con quelli di una persona, e
si guarda quanto spesso vanno d'accordo.

`````

`````{tab} Superiore

Le metriche specifiche dei sistemi RAG scompongono il giudizio nelle sue
componenti. La fedeltà (o *groundedness*) misura se ogni affermazione della
risposta è deducibile dai passaggi recuperati. Un modo di stimarla consiste nel
dividere la risposta in singole *claim* e nel contare la frazione sostenuta dal
contesto:

$$
\text{fedeltà} = \frac{\#\{\text{claim supportate dal contesto}\}}{\#\{\text{claim totali della risposta}\}},
$$

dove una *claim* è una singola affermazione verificabile estratta dalla
risposta. La pertinenza della risposta valuta invece se la risposta affronta la
domanda posta, e non un tema adiacente. Infine la precisione e la recall del
contesto misurano la qualità del recupero a monte: la precisione indica quanti
dei passaggi recuperati sono rilevanti, la recall quanti dei passaggi rilevanti
sono stati recuperati. Quest'ultima è il *tetto* da cui siamo partiti.

Per valutare il solo recupero si usano la recall@k, la MRR e la nDCG definite
nella {doc}`sezione sul RAG </Transformers/rag>`. La recall@k misurata alla
profondità che il generatore vedrà davvero coincide con il tetto stesso, e la
nDCG è la metrica con cui sono espressi i risultati di HyDE su TREC DL.

**RAGAS** {cite}`es2024ragas` è uno dei primi quadri di valutazione per la RAG
(2023). Propone tre metriche che non richiedono risposte di riferimento
(*reference-free*), e le affida a un LLM che fa da giudice. La fedeltà è la
frazione di affermazioni sostenute dal contesto. La pertinenza della risposta
si stima invece a ritroso: il giudice genera $n$ domande a partire dalla
risposta, e la metrica è la media dei coseni fra i loro embedding e quello
della domanda vera,
$\mathrm{AR} = \frac{1}{n}\sum_{i=1}^{n} \cos(\mathbf{q}, \mathbf{q}_i)$.
Questa metrica non valuta la correttezza dei fatti, e penalizza le risposte
incomplete o ridondanti. La rilevanza del contesto, infine, conta le frasi
invece dei passaggi: è la frazione di frasi del contesto recuperato che il
giudice ritiene necessarie.

Sull'insieme di prova degli autori, con GPT-3.5 come giudice, la concordanza
con i giudizi umani nei confronti a coppie è del 95% per la fedeltà, del 78% per
la pertinenza e del 70% per la rilevanza del contesto. La recall del contesto,
invece, non rientra fra le metriche senza riferimento: per contare i passaggi
rilevanti *mancati* serve una risposta di riferimento annotata, e infatti la
libreria la calcola solo se le viene fornita una risposta di questo tipo.

La valutazione senza risposte di riferimento è comoda perché non richiede un
dataset etichettato a mano, ma eredita per intero i limiti
dell’LLM-as-a-judge, descritti nella sezione su {doc}`LLMOps </MLOps/llmops>`:
il *position bias*, il *verbosity bias* e una preferenza per i propri testi,
misurata da lavori successivi {cite}`panickssery2024selfpreference`. Per questo
va calibrata su un campione di giudizi umani, e non va mai presa per un oracolo.

`````

Fra le misure di un sistema RAG, la fedeltà è quella che si scambia più
facilmente per correttezza, ma fedeltà e verità sono cose diverse: [un sistema
può essere perfettamente fedele e fattualmente sbagliato]{.pt-matita}. Se
l'archivio contiene un documento errato, la risposta più fedele possibile a
quel documento sarà anch'essa errata, e accompagnata da una citazione
impeccabile.

Vale anche il caso opposto, già enunciato in «Cercare per rispondere»: una
citazione formalmente corretta non rende vera una risposta che ne travisa il
contenuto. La fedeltà indica che la risposta non inventa nulla *rispetto alle
fonti*, ma non dice niente sulla bontà delle fonti né sull'onestà con cui sono
state riassunte. In definitiva, la RAG avanzata alza il tetto del recupero e
ripulisce la rosa dei candidati, ma la qualità dell'archivio resta un
presupposto che nessuna di queste tecniche garantisce.



`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Se la ricerca non recupera un'informazione, quasi certamente la risposta non
  la conterrà: la qualità del recupero è il tetto di tutto il sistema. Le tre
  tecniche intervengono *prima* della ricerca (migliorando la domanda), *dopo*
  (riordinando i risultati) e *attorno* (decidendo se e quando cercare). La
  prima e la terza alzano il tetto, la seconda ripulisce il materiale che si
  consegna al modello.
- La domanda scritta da una persona è spesso un cattivo testo con cui cercare,
  perché è troppo corta e piena di sottintesi. Conviene riscriverla, oppure
  farne tre versioni diverse e unire i risultati. C'è perfino il trucco di
  cercare con una risposta inventata (si chiama HyDE {cite}`gao2023hyde`), che
  fa da esca perché somiglia ai documenti veri più di quanto vi somigli la
  domanda. HyDE nasce per il caso in cui non si ha modo di addestrare la
  ricerca sul proprio archivio: dove questo è possibile, si parte
  dall'addestramento, e l'esca, semmai, si prova dopo.
- Il riordino si fa in due stadi: prima una scrematura rapida, che tiene molti
  candidati, poi un esame lento e attento soltanto sui candidati rimasti (come
  la selezione dei curriculum seguita dal colloquio). Il secondo stadio serve
  non tanto a cambiare l'ordine, quanto a separare i punteggi: quando il primo
  candidato stacca nettamente gli altri, si può scartare il resto invece di
  riempire a forza i posti liberi. Una via di mezzo, ColBERT, confronta i
  dettagli riga per riga, dopo averli preparati in anticipo.
- Il recupero può anche correggersi da sé. Il modello può decidere da solo se
  gli serve cercare e rileggere con occhio critico ciò che ha trovato (è
  Self-RAG); può far controllare le pagine trovate a un giudice esterno, che
  decide se usarle, scartarle per cercare altrove o fare tutte e due le cose (è
  CRAG); oppure può tornare a cercare finché non ha ciò che gli serve, usando
  la ricerca come uno strumento e non come un passo obbligato (è la RAG
  agentica). È il comportamento dello studente maturo all'esame a libro
  aperto. Ogni iterazione in più, però, costa tempo di attesa e denaro: la
  domanda giusta non è «quante iterazioni posso fare», ma «qual è il minimo
  che risolve questa domanda».
- Per dare un voto bisogna guardare tre cose separate: la risposta è davvero
  sostenuta dalle pagine citate? parla della domanda che era stata posta? le
  pagine trovate erano quelle giuste? Correggere a mano richiede molto lavoro,
  e allora si affida la correzione a un altro modello. È una soluzione comoda,
  purché si ricordi che anche questo esaminatore ha i suoi pregiudizi, e che i
  suoi voti vanno confrontati con quelli di una persona su un campione.
- Fedele non vuol dire vero: se l'archivio contiene un documento sbagliato, la
  risposta più fedele possibile a quel documento sarà anch'essa sbagliata, e
  accompagnata da una citazione impeccabile. Nessuna di queste tecniche
  garantisce la qualità dell'archivio.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La recall del retriever è il vincolo dominante di un sistema RAG: di ciò che
  il recupero ha mancato, il generatore ricava dalla memoria parametrica
  soltanto una frazione ($11{,}8\%$ su NQ nel lavoro originale
  {cite}`lewis2020retrieval`). La RAG avanzata interviene *prima* della ricerca
  (la riscrittura della query alza la recall), *dopo* (il riordino dei
  candidati alza la precisione e consente un $k_1$ più grande) e *attorno* (la
  decisione se e quando cercare alza la recall sulle domande multi-hop). Il
  contesto lungo non rende superflua la RAG: in media dà risultati migliori, ma
  costa molto di più {cite}`li2024ragorlongcontext`.
- Riscrittura della query, espansione e multi-query partono dalla stessa
  constatazione: la domanda dell'utente spesso non è una buona query. HyDE
  {cite}`gao2023hyde` genera $M$ risposte *ipotetiche* e cerca con la media dei
  loro embedding, perché queste risposte si trovano nello spazio dei
  documenti; la query pesa $1/(M+1)$, quindi non fa da àncora. Il metodo è
  pensato per il regime senza etichette di rilevanza. Sopra un retriever messo
  a punto sul dominio, gli autori dichiarano che non è l'uso previsto, e i
  risultati che misurano dipendono dal generatore: con uno forte,
  $62{,}1 \to 67{,}4$ di nDCG@10 su DL19, ma appena $63{,}2 \to 63{,}5$ su
  DL20; con uno debole, HyDE peggiora su entrambe. Senza etichette, su DL19 e
  DL20, supera BM25 ($50{,}6$ e $48{,}0$) con $61{,}3$ e $57{,}9$: è a ridosso
  dei retriever supervisionati su DL19, e da cinque a sette punti sotto su
  DL20.
- Il reranking si svolge in due stadi: il bi-encoder recupera molti candidati
  grezzi (è veloce, perché gli embedding sono precalcolati), e un
  cross-encoder riordina soltanto quella rosa ristretta (è preciso ma costoso:
  $k_1$ inferenze per query, con $k_1 \gg k$). ColBERT
  {cite}`khattab2020colbert` è la via di mezzo, con MaxSim token per token ed
  embedding precalcolabili, ma richiede un indice più grande. Il vero guadagno
  del secondo stadio è un punteggio su cui si può calibrare una soglia, mentre
  la scala dei coseni cambia con il modello e con la domanda.
- Nella RAG che si corregge, Self-RAG {cite}`asai2024selfrag` addestra il
  modello a decidere *se* recuperare e a criticare i passaggi e la risposta con
  token di riflessione; CRAG {cite}`yan2024crag` affida il giudizio a un
  valutatore esterno, che sceglie fra tre azioni; la RAG agentica usa il
  recupero come uno strumento invocabile più volte, per le domande multi-hop.
  Ogni iterazione in più aumenta latenza e spesa, e la rilettura del contesto
  cresce con il numero di iterazioni (la cache dei prefissi ne riduce il
  prezzo, ma non ne ferma la crescita).
- Per valutare si misurano la fedeltà (*groundedness*: la risposta è sostenuta
  dai passaggi?), la pertinenza della risposta, la precisione e la recall del
  contesto. RAGAS {cite}`es2024ragas` stima fedeltà, pertinenza e rilevanza del
  contesto senza risposte di riferimento, con un LLM che fa da giudice e con i
  bias dell’LLM-as-a-judge descritti in LLMOps; la recall del contesto richiede
  invece una risposta annotata. Sull'insieme di prova degli autori, l'accordo
  con i giudizi umani va dal 95% della fedeltà al 70% della rilevanza del
  contesto, e va ricalibrato sui propri dati.
- Fedeltà non vuol dire verità: una risposta fedele a un documento sbagliato è
  sbagliata, e una citazione corretta non rende giusta una risposta che
  travisa la fonte.
```

`````
