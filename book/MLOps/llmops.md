---
titolo_ricerca: "LLMOps: servire e valutare i grandi modelli"
descrizione: "Che cos'è l'LLMOps: come cambiano servire, comprimere e valutare
  un modello di linguaggio, tra speculative decoding, quantizzazione e ciclo
  operativo."
---
# LLMOps: operare i grandi modelli

Il 30 novembre 2022 OpenAI mette online ChatGPT. Cinque giorni dopo Sam Altman
annota su Twitter che il servizio ha superato il milione di utenti, e lo stesso
giorno, rispondendo a due persone diverse, scrive le due frasi rimaste celebri:
i costi di calcolo sono *eye-watering*, da far venire le lacrime agli occhi, e
si aggirano su qualche centesimo di dollaro per conversazione. Altman lascia
però sottinteso un fatto. Il modello su cui si basava ChatGPT, un GPT-3.5, era
pronto già da mesi: era stato addestrato e poi rifinito perché rispondesse come
un assistente, e non come un programma che completa testi. Il problema più
urgente, a quel punto, era quindi metterlo in esercizio più che costruirlo:
servirlo a milioni di persone, rapidamente e in modo affidabile, senza che il
costo delle GPU diventasse insostenibile per l'azienda.

Mettere in esercizio un modello vuol dire ancora passare dal notebook alla
produzione. Quando però il modello è un grande modello linguistico, in sigla
LLM (*large language model*), con miliardi di parametri, i problemi visti
finora si ripresentano *amplificati* e con aspetti nuovi. Le novità principali
sono due. La prima è che spesso non sei tu ad addestrare il modello: lo prendi
già pronto, come pesi aperti da ospitare o come API di terzi da interrogare, e
il tuo lavoro è *adattarlo* e *servirlo*, non addestrarlo da zero. La seconda è
che l'output non è più una classe o un numero ma **testo aperto**, difficile da
valutare quanto è difficile dare un voto a un tema di italiano. La disciplina
che si occupa di questi problemi si chiama **LLMOps**.

## Che cosa cambia con gli LLM

Cambia innanzitutto l'unità di misura: tempi e costi si contano in **token**,
i frammenti di testo (una parola corta, o una parte di parola) che il
modello legge e scrive come un'unità sola.

Cambia anche il collo di bottiglia. Finora il problema era caricare i pesi dal
disco alla memoria, un'operazione che si fa una volta all'avvio e poi non conta
più. Con un LLM il problema è un altro trasferimento, molto più breve ma molto
più frequente: quello dei pesi dalla memoria della scheda alle unità di
calcolo, che va ripetuto per intero a ogni singolo token. Il modello, infatti,
scrive la risposta un token alla volta, e sceglie ogni token tenendo conto di
tutti quelli già scritti: è la generazione *autoregressiva* studiata nei
{doc}`grandi modelli linguistici </Transformers/llm>`. Per scegliere un token
il calcolo attraversa l'intero modello, quindi a ogni passo si rileggono tutti
i miliardi di parametri. Finché le richieste servite insieme sono
poche, è questa lettura a determinare il tempo e il costo di ogni token.

```{figure} ../figures/modelli-locali-memoria.svg
:name: fig-cosa-entra-in-memoria
:alt: "Quattro barre orizzontali, lunghe in proporzione alla memoria disponibile (8, 16, 24 e 48 gigabyte), ciascuna con accanto quanti miliardi di parametri ci entrano se ogni peso è scritto a quattro bit: circa 10, 26, 42 e 90. In fondo la regola che produce quei numeri."
:width: 96%

La domanda pratica che precede ogni altra non è «quale modello è migliore» ma
«quale modello entra in memoria», perché se il modello non entra nessuna
ottimizzazione serve. A sinistra ci sono i gigabyte di memoria disponibili, a
destra i miliardi di parametri che vi trovano posto, indicati come si usa nel
settore con la B dei miliardi: `70B` sono settanta miliardi di parametri. La B
non va confusa con la G dei gigabyte, che sta dall'altra parte.

I quattro numeri di destra non vanno imparati a memoria, perché si ricavano
dalla regola scritta in fondo, che è il vero contenuto della figura. Dalla
memoria disponibile si tolgono tre gigabyte, che servono a conservare la
conversazione in corso (con un modello grande bastano per qualche migliaio di
token), e il resto si divide per mezzo gigabyte per miliardo di parametri: è lo
spazio che occupa un miliardo di parametri quando ogni peso è scritto con
quattro cifre binarie invece delle solite sedici (il perché è spiegato in
«Comprimere per servire»). Ad esempio, da 16 gigabyte ne restano 13, e tredici
diviso mezzo dà 26.
```

Il vincolo di {numref}`fig-cosa-entra-in-memoria` ha la precedenza su tutte le
tecniche di ottimizzazione e ne stabilisce l'ordine: [prima si decide quale
modello entra nella memoria disponibile, poi si discute della sua
velocità]{.pt-matita}. Un modello che non entra nella memoria della scheda non
si avvia, a meno di dividerlo fra più schede, oppure fra la scheda e la memoria
del computer, e in questo secondo caso rallenta molto.

`````{tab} Elementare

Finora servire un modello era come guidare un'automobile: la accendi, parte,
la porti dove vuoi e la fermi. Un LLM somiglia piuttosto a un transatlantico.
Ha una massa enorme, perché miliardi di parametri devono stare tutti in
memoria, e ogni manovra richiede tempo e spazio: non lo parcheggi in un garage
e non lo fai girare in una stradina. Per servirlo bisogna saperlo *manovrare*,
più che *accenderlo*: decidere dove ormeggiarlo (quanta memoria serve per
ospitarlo), quanti passeggeri imbarcare in una volta sola perché il viaggio
copra le spese, e come evitare che resti fermo al largo a consumare carburante
mentre aspetta.

Un dettaglio va contro l'intuizione: a dettare il ritmo è il *ricordare* più
che il pensare. A ogni nuova parola il modello deve rileggere l'intero carico
dei suoi numeri, e finché a bordo ci sono pochi passeggeri è questa rilettura,
più del calcolo, a decidere la velocità. Quando la nave è piena, il
calcolo torna a pesare, perché ogni passeggero in più richiede i suoi conti,
mentre la rilettura resta una sola per tutti.

`````

`````{tab} Superiore

Nella fase di decodifica, quando le sequenze in elaborazione sono poche, la
generazione autoregressiva rende l'inferenza di un LLM *memory-bound*: per
produrre un solo token il modello deve leggere *tutti* i suoi pesi dalla
memoria della GPU, e le operazioni aritmetiche eseguite su di essi non bastano
a tenere occupate le unità di calcolo. Per ogni token, in altri termini, il
lavoro aritmetico è modesto e il traffico di memoria è enorme. In una
{doc}`mixture of experts </Transformers/mixture-of-experts>` il modello legge
soltanto i parametri attivi, e con poche sequenze in elaborazione il risparmio
è reale: il numero totale di parametri stabilisce se il modello entra in
memoria, quello dei parametri attivi il lavoro richiesto da ogni token. Quando
il batch si riempie, però, token diversi attivano esperti diversi, e la
lettura torna a essere quasi completa.

Un calcolo dell'ordine di grandezza rende concreta questa affermazione. Un
modello da 7 miliardi di parametri in 16 bit occupa circa 14 GB, e una GPU con
una banda di memoria di circa 2 TB/s impiega $14/2000 \approx 0{,}007$ s, cioè
circa 7 ms, soltanto per leggere quei pesi. Una singola sequenza è quindi
limitata a circa $1/0{,}007 \approx 140$ token al secondo, mentre le unità di
calcolo restano quasi inattive.

La condizione si può scrivere in forma generale. Consideriamo un modello con
$N$ parametri che occupano $M_w$ byte, su una scheda con banda $B$ e potenza di
calcolo di picco $F$. Un passo di decodifica su $b$ sequenze legge i pesi in un
tempo $M_w/B$ ed esegue circa $2Nb$ operazioni in un tempo $2Nb/F$. I tempi si
equivalgono per $b^\ast = F M_w/(2NB)$; in 16 bit, dove $M_w = 2N$, questa
soglia vale $F/B$: circa 150 sequenze per una scheda da 312 TFLOP/s e 2
TB/s di banda e circa 300 per una da 989 TFLOP/s e 3,35 TB/s. Trascurando la
KV cache, sotto $b^\ast$ domina la lettura dei pesi, e aggiungere sequenze
quasi non allunga il passo; sopra, il limite diventa il calcolo. Il *prefill*,
che elabora in parallelo tutti i token del prompt, dispone già di molti token
per ogni lettura dei pesi, ed è quindi limitato dal calcolo appena il prompt
supera $b^\ast$ token, cioè qualche centinaio.

Alla lettura dei pesi si aggiunge quella della KV cache, vista nel
capitolo sui Transformer: le chiavi (*key*) e i valori (*value*) dei token già
letti, conservati in memoria per non doverli ricalcolare. A differenza dei
pesi, la KV cache appartiene a ciascuna sequenza, e per questo non si
ammortizza sul batch. Per ogni
token contiene $2\,n_\ell\,h_{kv}\,d_k$ numeri, dove $n_\ell$ è il numero di
strati, $h_{kv}$ il numero di teste di chiave e valore e $d_k$ la loro
dimensione, e in 16 bit ogni numero occupa due byte (come in
{doc}`L'attenzione in pratica </Transformers/attenzione-in-pratica>`). Per un
modello da 70 miliardi di parametri con 80 strati, 8 teste di chiave e valore
di dimensione 128 e 16 bit si ottengono $327\,680$ byte per token, cioè circa
1,3 GB con $4\,000$ token di contesto e 42 GB con $128\,000$, per una sola
sequenza.

Due grandezze, quindi, governano tutto: la memoria, che contiene pesi e cache,
e la sua banda, che limita il numero di token prodotti al secondo. Buona parte
dell'ingegneria dell'LLMOps è una lotta contro questi due limiti.

`````

## Servire un LLM

Il problema centrale è la lettura dei pesi, che per ogni token richiede più
tempo del calcolo aritmetico. Dalla stessa lettura dipende però anche ciò che
rende sostenibile il servizio: [la lettura è la stessa qualunque cosa il
modello stia scrivendo]{.pt-matita}.

Leggere i pesi per servire una persona sola o per servirne cento nello stesso
istante richiede quasi lo stesso tempo, finché il numero di richieste in corso
resta sotto la soglia oltre la quale prevale il calcolo: i pesi si leggono una
volta e servono per tutte e cento le risposte. Questo vale per i pesi, non per
la KV cache, che appartiene a ciascuna risposta e viene riletta separatamente.

Il gruppo di richieste servite insieme è il *batch* che la {doc}`sezione sul
servire un modello </MLOps/deployment-e-serving>` usava per tenere occupata la
scheda; con un LLM il batch diventa soprattutto ciò che rende il servizio
economicamente sostenibile, più che un'ottimizzazione fra le altre.

Formare il batch, però, qui è molto più difficile, per due ragioni.

```{figure} ../figures/posto-che-si-libera.svg
:name: fig-continuous-batching
:alt: "Due sale a confronto sullo stesso orologio, quattro posti ciascuna e una coda di dieci richieste. Nel batching statico le richieste partono insieme e chi finisce lascia il posto vuoto fino alla fine della più lunga: all'ultima iterazione mostrata resta un posto pieno e tre fermi, con la coda ancora intera e tre richieste concluse. Nel continuous batching ogni posto che si libera viene ripreso all'iterazione dopo: i quattro posti sono sempre pieni, la coda si è quasi svuotata e le richieste concluse sono cinque. In fondo il conto dei posti-iterazione occupati, 28 su 48 contro 48 su 48."
:width: 100%

Quattro posti sulla stessa GPU, una coda di dieci richieste e un unico
orologio, che avanza di un’*iterazione* alla volta: a ogni iterazione ogni
posto occupato scrive un token. Il batching statico non rinnova il batch
finché la risposta più lunga non è terminata, e alla dodicesima iterazione ha
tre richieste concluse, tre posti fermi e la coda intatta. Il continuous
batching assegna ogni posto a una nuova richiesta all'iterazione successiva a
quella in cui si è liberato: alla stessa iterazione ha concluso cinque
richieste, ha i quattro posti pieni e la coda quasi esaurita. In dodici
iterazioni quattro posti offrono 48 turni di lavoro: il primo schema ne usa
28, il secondo tutti e 48, senza contare il tempo necessario per far entrare
una richiesta nel batch.
```

Una è quella che {numref}`fig-continuous-batching` mette in evidenza: le
risposte non hanno tutte la stessa durata, e quanto dureranno non si sa in
anticipo. Se il batch si forma all'inizio e resta lo stesso fino alla fine,
secondo lo schema detto **batching statico**, la richiesta che termina presto
lascia il suo posto vuoto, e nessuno lo occupa finché non ha terminato anche la
più lenta. In un batch grande basta quindi una risposta lunga per tenere fermi
tutti gli altri posti.

L'altra riguarda la memoria. Mentre scrive, il modello conserva i
risultati intermedi calcolati sui token già letti, una sorta di appunti che
gli evitano di ricalcolarli a ogni token nuovo: è la KV cache già incontrata
nel capitolo sui Transformer. Ogni risposta in corso ha la sua KV cache,
che cresce a ogni token senza che si sappia fin dove arriverà. Chi gestisce la
memoria deve quindi fare una scelta scomoda: riservare a ogni risposta lo
spazio necessario nel caso peggiore, e allora in memoria entrano pochissime
conversazioni, oppure rischiare di restare senza spazio a metà di una risposta.

`````{tab} Elementare

Un locale ha una sala sola con cinquanta coperti, e fuori dalla porta c'è la
fila. Chi lo gestisce in modo ingenuo commette due errori. Il primo è riservare
in anticipo a ogni comitiva un tavolo lungo, nel caso arrivino altri amici:
due sedie su tre restano vuote «per sicurezza», mentre la gente in fila se ne
va. Il secondo è aspettare che un tavolo si liberi del tutto prima di far
accomodare qualcuno, mentre le sedie già libere restano inutilizzate.

Un buon maître fa il contrario, e ciascuno dei suoi due accorgimenti ha un
nome preciso fra chi serve i modelli linguistici.

Anzitutto non riserva tavoli lunghi. Sistema gli ospiti in gruppetti di sedie
tutti della stessa misura, sparsi dove c'è posto, e tiene un foglietto su cui
annota chi siede dove; così le sedie vuote scendono a meno di una su
venticinque. È la **PagedAttention**: gli appunti di ogni conversazione non
occupano più un blocco unico prenotato in anticipo, ma tanti pezzetti sparsi,
e un indice dice a quale conversazione appartiene ciascun pezzetto.

Inoltre, appena una sedia si libera, vi fa accomodare la persona successiva
della fila, senza aspettare che se ne vada l'intera comitiva. È il
**continuous batching**, la formazione continua del batch.

Riempire la sala conviene per una ragione precisa: il cameriere fa un giro
solo, e in quel giro serve tutti i tavoli pronti, che siano dieci o cinquanta,
perché il tempo se ne va nel percorrere la sala e non nel portare i piatti. Più
coperti vogliono dire più clienti serviti nella stessa serata, ed è questo che
permette a un LLM di rispondere a migliaia di persone con lo stesso hardware.
Qualcosa però si perde, a spese di chi è già seduto: con la sala piena anche
il giro si allunga un po’, e il piatto arriva più tardi. Il punto di
equilibrio dipende dal locale, perché una mensa vuole servire molti coperti e
un ristorante vuole che il piatto arrivi puntuale.

`````

`````{tab} Superiore

La gestione ingenua della KV cache riserva a ogni sequenza un blocco di memoria
contiguo grande quanto il contesto massimo possibile, anche se la sequenza
resterà corta. Ne derivano due sprechi: la **frammentazione interna** (lo
spazio riservato e mai usato) e quella **esterna** (i vuoti fra blocchi di
dimensione diversa). Nei sistemi precedenti questi sprechi occupavano tra il 60%
e l’80% della memoria destinata alla cache. La soluzione adottata da **vLLM**,
la **PagedAttention** {cite}`kwon2023efficient`, riprende dai sistemi operativi
un'idea vecchia di sessant'anni, la *paginazione* della memoria virtuale. La
cache di ogni sequenza è suddivisa in blocchi di dimensione fissa, collocati
dove c'è spazio anche se non contigui, e una *block table* associa le posizioni
logiche a quelle fisiche. Lo spreco scende così sotto il 4%, e i blocchi
possono anche essere condivisi tra sequenze diverse (un prompt comune, o le
ipotesi di una beam search) senza essere duplicati.

L'altro elemento della soluzione è il **continuous batching** (o *in-flight
batching*), proposto da Orca con il nome di *iteration-level scheduling*
{cite}`yu2022orca`. Invece di attendere che tutte le sequenze di un batch siano
terminate, costringendo le più brevi ad aspettare la più lunga, lo scheduler
decide a ogni singola iterazione: appena una sequenza emette il suo token di
fine, un'altra richiesta ne prende il posto nel batch, e finché c'è una coda il
batch resta pieno. vLLM usa tutte e due le tecniche, e grazie alla
PagedAttention il batch può crescere a parità di memoria. Nelle misure degli
autori vLLM serve da due a quattro volte più richieste a parità di latenza,
sia rispetto a FasterTransformer sia rispetto a Orca, cioè rispetto a un
sistema che usava già il continuous batching: il guadagno viene quindi
soprattutto dalla gestione della memoria. Resta il compromesso di fondo, già
incontrato nella sezione sul servire un modello: batch più grandi aumentano il
throughput ma allungano la coda della latenza, e il punto di equilibrio dipende
dal prodotto.

`````

Resta da considerare il caso in cui il modello, alla precisione con cui lo si
vuole servire, non entra in una scheda sola. Ad esempio, settanta miliardi di
parametri a sedici bit occupano 140 gigabyte, più degli 80 di molte schede da
centro dati (a quattro bit entrerebbero, con la perdita di qualità discussa in
«Comprimere per servire»). In questo caso il modello si distribuisce su più
schede, con le stesse suddivisioni che la {doc}`sezione sul parallelismo
distribuito </GPU/parallelismo-distribuito>` ha descritto per l'addestramento.
Quando il modello risponde, però, conviene dividerlo in un altro modo,
perché la grandezza da proteggere è il tempo di ogni token e non la durata di
un passo di addestramento.

`````{tab} Elementare

Due contabili che si dividono il registro per il lungo, come nella
{doc}`sezione sul parallelismo distribuito </GPU/parallelismo-distribuito>`,
completano ogni pagina in metà tempo, perché ciascuno scorre metà delle
colonne. Per chi riceve la risposta una parola alla volta è la soluzione
giusta: il tempo di ogni parola se ne va nel rileggere il registro, e se
ciascuno ne rilegge metà il tempo si dimezza. In cambio, a ogni pagina bisogna
fermarsi a mettere insieme i risultati. La sosta è brevissima, perché basta
scambiarsi un foglietto con pochi numeri, ma le pagine sono due per ogni
strato: un modello da settanta miliardi di numeri ha di solito ottanta strati,
quindi le soste sono centosessanta per ogni parola. Se i due contabili siedono
allo stesso tavolo, le soste quasi non si avvertono; se lavorano in due edifici
diversi, diventano il costo principale.

La catena di montaggio funziona in un altro modo. Mettere metà degli strati su
una scheda e metà sull'altra non fa arrivare prima nessuna parola, perché ogni
parola deve comunque attraversare tutte le postazioni, una dopo l'altra, e in
più compiere il tragitto da una postazione all'altra. Qui, inoltre, c'è un
vincolo che nell'addestramento non c'era: la parola successiva di una risposta
non può entrare nella catena prima che la precedente ne sia uscita, perché
dipende da essa. Una risposta sola occupa quindi una postazione alla volta, e
le altre restano ferme. La catena lavora a pieno ritmo solo se la attraversano
contemporaneamente molte risposte diverse, una per postazione: in questo modo
aumenta il numero di risposte servite, ma non la velocità di ciascuna. In
compenso il lavoro si ferma solo al passaggio da una postazione all'altra, e
non a ogni pagina come per i contabili, per cui le postazioni possono trovarsi
in capannoni diversi.

Ne deriva la disposizione che si adotta quasi sempre. Una macchina contiene di
solito otto schede, collegate da una linea velocissima, e all'interno della
macchina si divide il registro. Quando il modello non entra nemmeno in tutte le
schede di una macchina, si divide la catena fra più macchine, collegate dalla
rete.

I modelli composti da molti esperti hanno un problema particolare. Ogni parola
richiede pochi esperti, e con poche richieste in corso ogni esperto riceve una
parola solo di tanto in tanto: una rilettura intera per pochissimo lavoro. Se
ogni gruppo di schede contenesse tutti gli esperti, ciascun esperto vedrebbe
soltanto le parole delle richieste assegnate a quel gruppo. Conviene il
contrario: mettere un esperto per scheda, su moltissime schede, e mandare a
ciascuna scheda le parole che scelgono il suo esperto, raccolte da tutte le
richieste dell'intero gruppo. Così ogni esperto riceve abbastanza parole da
giustificare la rilettura. Gli esperti più richiesti si copiano su più schede,
perché nessuna scheda resti indietro mentre le altre aspettano.

`````

`````{tab} Superiore

Nella decodifica il tempo di un passo è dominato dalla lettura dei pesi,
$t \approx M_w/B$, dove $M_w$ sono i byte dei pesi e $B$ la banda della
memoria. Con un parallelismo tensoriale di grado $g_{\text{tp}}$ (la
suddivisione di Megatron {cite}`shoeybi2019megatron`) ogni scheda legge
$M_w/g_{\text{tp}}$ byte, e il tempo di un passo diventa

$$
t_{\text{TP}} \approx \frac{M_w}{g_{\text{tp}}\,B} + 2\, n_\ell\; t_{\text{ar}}\bigl(b\,d_{\text{model}}\bigr),
$$

dove $n_\ell$ è il numero di strati e $t_{\text{ar}}(n)$ il tempo di un
all-reduce su un messaggio di $n$ numeri. I due all-reduce di ogni strato
agiscono sulle attivazioni di $b$ sequenze, un token ciascuna, cioè su
$b\,d_{\text{model}}$ numeri. Nella decodifica questo messaggio è minuscolo
(16 KB con $b = 1$ e $d_{\text{model}} = 8192$ in 16 bit), quindi il costo
dell'all-reduce è dominato dalla latenza di avvio e non dalla banda: pochi
microsecondi su NVLink, molto di più attraverso la rete fra nodi.
Per un modello da $70 \cdot 10^9$ parametri, con $M_w = 140$ GB, su
$g_{\text{tp}} = 8$ schede da 3 TB/s la lettura scende a
$140/24\,000 \approx 5{,}8$ ms per passo, e i 160 all-reduce degli 80 strati
aggiungono da uno a tre millisecondi, a seconda della durata di un all-reduce
breve (da pochi microsecondi a una ventina).

La formula trascura un terzo termine, il tempo di lancio dei kernel. Con kernel
otto volte più piccoli, i circa ottocento lanci di un passo, a qualche
microsecondo ciascuno, valgono fra un terzo e due terzi del tempo di lettura, e
senza i CUDA Graphs di {doc}`Kernel e CUDA </GPU/kernel-e-cuda>` assorbono
buona parte del guadagno. Con il costo dei lanci sotto controllo, all'interno
di un nodo il parallelismo tensoriale riduce il tempo per token in uscita di un
fattore non lontano da $g_{\text{tp}}$ (con i numeri dell'esempio, fra cinque e
sette su otto schede). Questo tempo, detto TPOT (*time per output token*), è
l'intervallo medio fra due token successivi della stessa risposta.

Il parallelismo a pipeline su $g_{\text{pp}}$ stadi {cite}`huang2019gpipe` non
accorcia la latenza di un token, perché il token attraversa gli stadi in
sequenza:
$t_{\text{PP}} \approx g_{\text{pp}} \cdot M_w/(g_{\text{pp}}B) +
(g_{\text{pp}}-1)\,t_{\text{salto}} = M_w/B + (g_{\text{pp}}-1)\,t_{\text{salto}}$,
dove $t_{\text{salto}}$ è il tempo di passaggio delle attivazioni da uno stadio
al successivo. La decodifica di una sequenza, poi, è strettamente sequenziale,
perché il token in posizione $i+1$ non può entrare nel primo stadio prima che
quello in posizione $i$ sia uscito dall'ultimo: una sequenza sola tiene
occupato uno stadio su $g_{\text{pp}}$, e la frazione inattiva è la bolla
$(g_{\text{pp}}-1)/g_{\text{pp}}$ dello schema di GPipe con un solo
micro-batch.

La pipeline si riempie quando sono in elaborazione $g_{\text{pp}}$ micro-batch
di sequenze diverse, e in quel caso moltiplica il throughput, non la velocità
di ciascuna richiesta. Ha però il traffico più leggero: $b\,d_{\text{model}}$
numeri per passo a ogni confine fra stadi, invece che due volte per strato. Per
questo è la suddivisione che si usa fra nodi, su InfiniBand, quando il modello
non entra nella memoria di un nodo solo. La disposizione tipica di un modello
servito su più nodi è quindi il parallelismo tensoriale all'interno di ogni nodo
e la pipeline fra i nodi.

Per una mixture of experts la suddivisione naturale è il parallelismo sugli
esperti, con due operazioni all-to-all per ogni strato MoE: lo smistamento dei
token verso gli esperti e il ritorno delle uscite. In inferenza questo
parallelismo si spinge oltre, per aumentare il numero di token che arrivano a
ciascun esperto. Nel deployment di DeepSeek-V3 {cite}`liu2024deepseekv3` l'unità
minima per la decodifica è di 40 nodi e 320 schede. L'attenzione usa un
parallelismo tensoriale di grado 4 insieme a un parallelismo dati di grado 80;
la parte MoE usa un parallelismo sugli esperti di grado 320, con un esperto per
scheda e 64 schede dedicate all'esperto condiviso e alle copie ridondanti degli
esperti più carichi, che vengono scelte periodicamente in base alle statistiche
del traffico. Per il prefill, che dispone già di batch grandi, bastano 32
schede. Il principio è quello del batching: la lettura di un esperto si
ammortizza sui token che lo scelgono, e per averne abbastanza bisogna
raccoglierli da molte richieste.

`````

## Speculative decoding: far indovinare a un modello piccolo

Esiste una seconda strada per accelerare la generazione, utile dove il batching
non aiuta: quando le richieste sono poche e conta ricevere subito la risposta.
Questa tecnica ha anche una proprietà rara: il testo prodotto resta quello del
modello grande, nel senso che ogni testo esce con la stessa probabilità con cui
l'avrebbe scritto lui.

```{figure} ../figures/speculative-decoding-2024.svg
:name: fig-speculative-decoding
:alt: "In alto un modello bozza, piccolo e veloce, genera in sequenza quattro token candidati. In basso il modello grande li verifica tutti insieme in un'unica passata parallela: accetta i primi tre e corregge il quarto, scrivendo al suo posto il token che sceglie lui."
:width: 100%

Il modello piccolo prova a indovinare i token successivi, un lavoro che per lui
è leggero; il modello grande verifica tutte le sue proposte in una volta sola,
con lo sforzo che gli servirebbe per scriverne una. Se il piccolo indovina
quasi tutto, quella singola verifica produce quattro token (i tre accettati più
quello che il grande scrive di suo) con il lavoro di uno solo: si risparmiano
tre passate. Se invece il piccolo sbaglia, la correzione del grande è comunque
quella giusta.
```

La proprietà rara, che il testo resti quello del modello grande, si vede nella
metà inferiore di {numref}`fig-speculative-decoding`: il modello grande non
accetta mai a scatola chiusa le proposte del piccolo, ma le *controlla*, e il
controllo confronta le probabilità che i due modelli assegnano a ciascuna
parola. Se il grande assegna a quella parola una probabilità almeno pari a
quella assegnata dal piccolo, la accetta senz'altro; se le assegna una
probabilità minore, la accetta tanto più di rado quanto più i due modelli sono
in disaccordo, e quando la scarta scrive di suo la parola. La regola è
costruita in modo che il testo emesso sia campionato come lo avrebbe campionato
il modello grande da solo. Se davanti a una frase il modello grande sceglie
sempre la stessa parola, esce parola per parola il suo testo; se campiona fra
più continuazioni, escono le stesse continuazioni con le stesse probabilità.
[Cambia il tempo, non il testo]{.pt-matita}.

{numref}`fig-bozza-che-si-corregge` mostra come la regola agisca su sei parole.

```{figure} ../figures/bozza-che-si-corregge.svg
:name: fig-bozza-che-si-corregge
:alt: "Sei parole, ciascuna con una barra. Parte dalla probabilità della bozza; si accorcia alla parte che il modello grande condivide, quella accettata; poi le si aggiunge sopra la parte ricampionata dal residuo. Alla fine ogni barra è alta esattamente quanto la probabilità del modello grande, e le frequenze di 200 mila sorteggi fatti con la regola lo confermano."
:width: 100%

La regola di accettazione applicata parola per parola. Della probabilità
proposta dalla bozza resta la parte condivisa dal modello grande; quando la
proposta è scartata, si campiona fra le parole a cui il grande assegna una
probabilità maggiore di quella della bozza (il *residuo*), e il residuo colma
esattamente la differenza. Alla fine ogni barra è alta quanto la probabilità
del modello grande, e le frequenze osservate in un campionamento reale lo
confermano.
```

`````{tab} Elementare

Un revisore esperto non manda in stampa una riga senza aver ricontrollato il
manuale di stile, settecento pagine che rilegge da capo ogni volta. Per lui
controllare una riga o quattro è quasi lo stesso lavoro, perché la maggior
parte del tempo se ne va nella rilettura del manuale. Lo stesso accade al
modello: per scrivere una parola rilegge tutti i suoi numeri, e con la stessa
rilettura potrebbe controllarne quattro.

Accanto al revisore siede uno stagista veloce, che non apre mai il manuale. Lo
stagista scrive in anticipo le quattro righe successive provando a
indovinarle, e spesso ci riesce, perché in molti punti di un testo scrivere è
facile: dopo «la capitale della Francia è» viene «Parigi», ed è difficile
sbagliare. Sbaglia invece nei pochi punti che contano davvero, come un numero o
una svolta del discorso. Lo stagista è un secondo modello, piccolo e rapido,
detto **modello bozza**; il revisore è il modello grande.

Il revisore legge le quattro proposte tutte insieme, con una sola rilettura
del manuale. Le righe di cui è convinto almeno quanto lo stagista passano
subito; quelle di cui è meno convinto passano solo ogni tanto, tanto più di
rado quanto più i due la pensano diversamente. Alla prima riga bocciata il
revisore scarta tutte quelle che seguono e riscrive la riga di suo pugno. Senza
il suo assenso non passa niente.

Se lo stagista scrive quattro righe e le prime tre passano, escono quattro
righe nel tempo di una, più quello delle bozze. Se sbaglia quasi sempre, si va
più piano che senza di lui, perché il revisore riscrive tutto e in più ha
dovuto aspettare le bozze. Se infine il revisore ha già la scrivania piena di
lavoro suo, non stava aspettando nessuno, e le proposte dello stagista non gli
fanno guadagnare niente.

`````

`````{tab} Superiore

Il metodo è stato proposto da Leviathan, Kalman e Matias di Google Research
{cite}`leviathan2023fast` e, indipendentemente, da Chen e colleghi di DeepMind
{cite}`chen2023accelerating`. Un passo dell'algoritmo si svolge così:

1. il modello bozza $p_{\text{b}}$ genera $\gamma$ token in autoregressione;
2. il modello target $p_{\text{t}}$ valuta le $\gamma+1$ posizioni in
   parallelo, in una sola passata: il costo è quello di un forward, non di
   $\gamma$;
3. ogni token proposto $x_i$ è accettato con probabilità $\min\!\bigl(1,\
   p_{\text{t}}(x_i)/p_{\text{b}}(x_i)\bigr)$; al primo rifiuto si campiona un
   token correttivo dalla distribuzione residua normalizzata
   $\bigl[p_{\text{t}}(x)-p_{\text{b}}(x)\bigr]_+$ e si scarta la coda; se
   tutti i $\gamma$ token sono accettati, dalla distribuzione del target già
   calcolata nella posizione $\gamma+1$ si campiona un token in più senza costo
   aggiuntivo.

È questa regola di accettazione-rifiuto a rendere esatto il metodo, e la
verifica richiede pochi passaggi. Sia
$\beta = \sum_x \min\bigl(p_{\text{b}}(x), p_{\text{t}}(x)\bigr)$ la probabilità
di accettare; allora $\sum_x [p_{\text{t}}(x)-p_{\text{b}}(x)]_+ = 1-\beta$ e

$$
\begin{aligned}
P(x) &= p_{\text{b}}(x)\min\Bigl(1,\tfrac{p_{\text{t}}(x)}{p_{\text{b}}(x)}\Bigr)
+ (1-\beta)\,\frac{[p_{\text{t}}(x)-p_{\text{b}}(x)]_+}{1-\beta}\\
&= \min(p_{\text{b}},p_{\text{t}}) + \max(0, p_{\text{t}}-p_{\text{b}}) = p_{\text{t}}(x).
\end{aligned}
$$

La distribuzione dei token emessi è quindi identica a quella del solo modello
target, qualunque sia il modello bozza: un modello bozza peggiore abbassa
$\beta$ e con esso la velocità, mai la qualità.

Il guadagno dipende dal **tasso di accettazione** $\alpha$, la media di
$\beta$ sulle posizioni. Sotto l'ipotesi semplificatrice, dichiarata dagli
autori, che le accettazioni siano indipendenti con tasso costante $\alpha$, il
numero atteso di token prodotti per passata è

$$
\frac{1-\alpha^{\gamma+1}}{1-\alpha},
$$

che per $\alpha=0{,}8$ e $\gamma=4$ dà circa $3{,}4$ token contro $1$. Il tempo
complessivo, però, dipende anche dalla durata della bozza. Sia $c$ il rapporto
fra il tempo di una passata della bozza e quello di una passata del target, e
supponiamo che le $\gamma+1$ valutazioni parallele del target costino quanto
una sola; il fattore di accelerazione atteso è allora

$$
\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+1)},
$$

che con gli stessi $\alpha$ e $\gamma$ vale circa $2{,}8$ per $c = 0{,}05$ e
$1{,}5$ per $c = 0{,}3$ {cite}`leviathan2023fast`. In pratica si osservano
accelerazioni di 2–3 volte. Il modello bozza deve quindi essere molto meno
costoso del target e avere una distribuzione simile alla sua: altrimenti, se
manca la prima condizione cresce $c$, se manca la seconda crolla $\alpha$, e in
entrambi i casi il costo delle bozze annulla il guadagno.

Le varianti che fanno a meno di un secondo modello completo si chiamano in
letteratura *self-drafting*, da non confondere con il *self-speculative
decoding* (un metodo specifico che produce la bozza saltando strati del modello
stesso). Vanno distinte in base alla proprietà appena dimostrata,
l'esattezza. Alcune cambiano
soltanto la fonte delle proposte e mantengono la verifica standard, quindi
restano esatte: il *prompt lookup*, che prende le proposte dal testo già
presente nel contesto, ed EAGLE, che affida le bozze a una piccola testa
addestrata sulle rappresentazioni interne del modello grande.

**Medusa**, nella configurazione che i suoi autori propongono e misurano,
non resta esatta: al posto del campionamento per rifiuto adotta la
*typical acceptance*, un criterio a soglia scelto apposta per accettare più
token, a costo di allontanarsi dalla distribuzione del modello target. Anche in
Medusa il campionamento per rifiuto resta disponibile, ma senza il guadagno
aggiuntivo. Il compromesso è legittimo, purché lo si conosca: chi usa questo
criterio credendo di applicare ancora il metodo esatto sacrifica qualità in
cambio di velocità senza accorgersene.

Sul piano pratico, il metodo è utile nel regime memory-bound, cioè con batch
piccoli e bassa latenza. Con batch molto grandi e contesti corti la GPU è già
satura di lavoro utile e il vantaggio diminuisce: la tecnica si combina male
con il batching, che punta ad aumentare il throughput.

`````

Il modello bozza, però, è un secondo modello da scegliere, tenere in memoria e
mantenere: deve suddividere il testo negli stessi token del modello grande, e
ogni volta che il modello grande cambia va riaddestrato o cercato di nuovo. Due
varianti diffuse lo sostituiscono con un componente molto più piccolo,
collegato al modello grande, di cui usa gli stati interni e il vocabolario.
Anche questo componente si addestra una volta per ogni modello, ma occupa una
frazione dello spazio di un modello bozza. La differenza principale sta nel
modo in cui la bozza viene prodotta.

`````{tab} Elementare

Lo stagista ha un costo che non si vede finché non lo si assume: va scelto e
pagato a parte, deve usare le stesse abbreviazioni del revisore, e quando
arriva un revisore nuovo bisogna cercarne un altro o istruirlo da capo, perché
deve imparare a prevedere che cosa scriverà il nuovo revisore. I modi per
rendere la bozza meno costosa sono due.

Il primo fa a meno dello stagista. Mentre scrive una riga, il revisore stesso
annota a margine come secondo lui continueranno le tre successive,
indovinandole dall'idea che ha in testa in quel momento, senza riaprire il
manuale. (Per il modello, «l'idea che ha in testa» è l'ultima fila di numeri
che calcola al suo interno, un attimo prima di scegliere la parola.) Per ogni
riga a margine segna due o tre possibilità, e al momento della verifica le
prova tutte insieme, come i rami di un albero: la prima riga ha due versioni, e
ciascuna può proseguire con tre seconde righe diverse. L'unica rilettura
sceglie il ramo più lungo che supera il controllo. Il controllo può essere
quello severo usato con lo stagista, che confronta quanto il revisore è
convinto adesso con quanto lo era quando scriveva a margine, oppure uno più
indulgente, che fa passare qualunque riga il revisore trovi abbastanza
plausibile e fa andare più in fretta. Il limite di questo modo è la distanza:
la terza riga a margine è scritta senza sapere che cosa diranno la prima e la
seconda, e più una riga è lontana, più il tentativo di indovinarla è cieco. È
il metodo chiamato Medusa.

Il secondo mantiene lo stagista, ma lo fa lavorare su un materiale diverso.
Invece di indovinare le parole, lo stagista legge l'idea che il revisore aveva
in testa per la riga appena finita, prima ancora delle parole, e da quella
ricava l'idea della riga successiva, poi di quella dopo ancora. Le idee si
indovinano meglio delle parole, perché da una riga all'altra cambiano poco,
mentre le parole cambiano molto (due frasi con parole diverse possono dire la
stessa cosa). L'idea da sola, però, lascia un dubbio: «il treno è arrivato» può
proseguire con «in ritardo» o con «alle nove», e quale delle due strade sia
stata presa lo dice solo la parola che il revisore ha scritto davvero. Per
questo allo stagista si passa anche quella parola; per le righe successive
della stessa bozza, che il revisore non ha ancora scritto, usa le parole che ha
appena proposto lui. È uno stagista economico e rapido da istruire, perché non
deve leggere il testo da capo: parte da un'idea che il revisore ha già. È il
metodo chiamato EAGLE.

In tutti e due i casi la verifica spetta al revisore, e se la verifica è quella
di sempre il testo che esce è il suo, ottenuto più in fretta. Medusa, però,
nella versione che i suoi autori hanno misurato, è più indulgente nella
verifica in cambio di qualche riga in più; e in una delle sue due versioni
rimette a studiare anche il revisore, che da quel momento scrive in modo un
po’ diverso.

`````

`````{tab} Superiore

Medusa {cite}`cai2024medusa` aggiunge al modello target $K$ teste di
decodifica, che leggono l'ultimo stato nascosto $\mathbf{h}_i$, quello
da cui la testa originale ricava il token in posizione $i+1$. La testa $k$
predice il token in posizione $i+k+1$ con un solo strato e una connessione
residua,

$$
p^{(k)}_i = \mathrm{softmax}\Bigl(\mathbf{W}_2^{(k)}\bigl(
\mathrm{SiLU}(\mathbf{W}_1^{(k)}\mathbf{h}_i) + \mathbf{h}_i\bigr)\Bigr),
$$

dove $\mathbf{W}_1^{(k)} \in \mathbb{R}^{d_{\text{model}}\times
d_{\text{model}}}$, $\mathbf{W}_2^{(k)} \in \mathbb{R}^{V\times
d_{\text{model}}}$ e $V$ è la dimensione del vocabolario. La matrice
$\mathbf{W}_2^{(k)}$ è inizializzata con i pesi della testa originale e
$\mathbf{W}_1^{(k)}$ con zeri, così che all'inizio ogni testa ripeta la
predizione del modello. I candidati si ottengono dai primi $s_k$ token di
ciascuna testa, combinati in un albero (nella forma più semplice il prodotto
cartesiano, nelle configurazioni misurate un albero sfoltito di qualche decina
di nodi), e si verificano in una sola passata con una **tree attention**: una
maschera per cui ogni candidato vede soltanto i propri antenati, con gli indici
di posizione riallineati lungo il ramo.

Medusa-1 addestra soltanto le teste, su un modello congelato, con la loss
$\ell_k = -\log p^{(k)}_i(y_{i+k+1})$ sul token vero $y_{i+k+1}$, e lascia
intatto il modello: con la verifica per rifiuto il testo resta esattamente
quello del modello. Medusa-2 addestra le teste insieme al modello, con una
procedura studiata per non degradarlo, e quindi ne modifica i pesi: il testo
prodotto è quello di un modello diverso, qualunque sia la verifica. Gli autori
misurano accelerazioni di circa 2,2× per la prima versione e fra 2,3× e 2,8×
per la seconda, fino a 3,6× su una categoria di prompt. Il limite è
strutturale: la testa $k$ vede solo $\mathbf{h}_i$ e non i token
$i+1, \dots, i+k$, e gli autori osservano che $\ell_k$ cresce con $k$.

EAGLE {cite}`li2024eagle` esegue l'autoregressione sulle rappresentazioni,
anziché sui token. Parte dallo stesso stato $\mathbf{h}_j$ di Medusa, quello da
cui la testa del modello ricava $p_{j+1} = \mathrm{LMHead}(\mathbf{h}_j)$ (gli
autori lo chiamano rappresentazione del penultimo strato, contando come ultimo
la testa). La bozza riusa lo strato di embedding e la testa del target, e fra i
due inserisce un solo strato di decoder, con uno strato lineare che ne riduce
l'ingresso (sotto il miliardo di parametri per un target da 70 miliardi). A
partire da $\mathbf{h}_{1:j}$ e dai token $x_{2:j+1}$, cioè dalla sequenza
avanzata di un passo, la bozza predice $\hat{\mathbf{h}}_{j+1}$; la testa ne
ricava la distribuzione del token successivo, il token campionato rientra nella
bozza, e il procedimento prosegue.

L'argomento degli autori è duplice. L'autoregressione sulle rappresentazioni è
più facile di quella sui token, ma comporta un'incertezza sua, perché la
stessa $\mathbf{h}_j$ è compatibile con token campionati diversi, ciascuno dei
quali cambia $\mathbf{h}_{j+1}$; fornire in ingresso il token effettivamente
campionato risolve questa incertezza. La bozza è ad albero, e la verifica è il
campionamento speculativo esteso agli alberi, che resta esatto: la
distribuzione del target è conservata. Su LLaMA2-Chat 70B gli autori misurano
un'accelerazione della latenza fra 2,7× e 3,5×.

`````

## Comprimere per servire

Se il vincolo è la memoria (quanta ce n'è, e con quale velocità la si
legge), l'intervento più diretto consiste nel ridurre lo spazio occupato dai
pesi. È il principio della quantizzazione, introdotta nella {doc}`sezione sul
servire un modello </MLOps/deployment-e-serving>`: si riscrivono i decimali
molto precisi dei pesi come interi approssimati, arrotondati ai gradini di una
scala. Passando da sedici a quattro cifre binarie, ogni peso occupa quattro
volte meno spazio, ed è da qui che veniva il mezzo gigabyte per miliardo di
{numref}`fig-cosa-entra-in-memoria`.

Con gli LLM la quantizzazione è ancora più importante, per due ragioni. La
prima è che qui il tempo se ne va nel rileggere i pesi, quindi
alleggerirli non solo fa risparmiare spazio, ma accorcia *direttamente* il
tempo di ogni token. La seconda è che riaddestrare un modello da centinaia di
miliardi di parametri è fuori dalla portata di quasi tutti, e la quantizzazione
va quindi applicata al modello già addestrato, senza intervenire sul suo
addestramento.

```{figure} ../figures/quantizzazione-modelli.svg
:name: fig-quantizzazione-memoria
:alt: "Barre che confrontano la memoria occupata dallo stesso modello da 7 miliardi di parametri a precisioni diverse: circa 28 gigabyte con numeri a 32 bit, 14 a 16 bit, 7 a 8 bit e 3,5 a 4 bit. Accanto alla barra più corta, l'annotazione che a 4 bit quel modello entra in un portatile."
:width: 92%

Lo stesso modello occupa quattro spazi diversi. Le sigle sono i nomi tecnici
dei quattro formati numerici, e indicano quanti bit occupa ciascun numero e se
ha o no la virgola: `FP32` sono trentadue bit con la virgola, `INT4` quattro
bit senza. A decidere, però, sono i gigabyte, e la decisione è un sì o un no:
ventotto gigabyte richiedono una scheda fra le più grandi, tre e mezzo entrano
in un portatile.
```

La quantizzazione conta più di quanto suggerisca una riduzione del 75%, quella
da 16 a 4 bit, perché {numref}`fig-quantizzazione-memoria` non va letta come un
risparmio graduale. [Le quattro barre sono quattro risposte a una domanda che
ammette solo sì o no]{.pt-matita}, cioè «il modello entra nella memoria che
ho?». Sul portatile da 8 gigabyte di {numref}`fig-cosa-entra-in-memoria`, che
dopo il margine per la conversazione ne lascia liberi cinque, le prime tre
barre danno tutte e tre un no, e la differenza fra loro non serve a nulla:
l'unica che cambia l'esito è la quarta.

`````{tab} Elementare

In un trasloco quasi tutto si può stipare in scatoloni ben pieni, e si
risparmia molto spazio. Fanno eccezione i bicchieri buoni e il vaso della
nonna: se li pigi come il resto si rompono, e hai rovinato il trasloco per
guadagnare due centimetri.

Fra i miliardi di numeri di un modello succede lo stesso. Una piccola parte è
fragile e portante, e arrotondarla come il resto fa crollare la qualità. Il
difficile è riconoscerla, perché la grandezza non basta a distinguerla: quei
pochi numeri non sono sempre i più grandi, ma quelli da cui passa tutto, come
il corridoio di una casa, che è lo spazio più stretto e da cui deve passare
chiunque si muova fra le stanze.

Per proteggere i pochi oggetti delicati ci sono metodi diversi. Uno li tiene in
una scatola a parte, senza schiacciarli. Un altro li imbottisce e poi li pigia
insieme agli altri, e così occupano comunque poco spazio. Un terzo metodo
schiaccia un oggetto alla volta e, dopo ognuno, risistema quelli che restano,
così che l'ammaccatura non si accumuli tutta sull'ultimo.

Lo spazio guadagnato non arriva esattamente a quattro volte, a causa dei
biglietti di istruzioni. Ogni scatolone ne porta uno che dice come è stato
chiuso, per poterlo riaprire, e anche il biglietto occupa spazio. Con
scatoloni più piccoli i biglietti diventano più numerosi: si guadagna meno
spazio ma si rompe meno roba, e si resta poco sotto le quattro volte.
All'arrivo, le scatole delicate si aprono per controllarne il contenuto.

Perché fermarsi a quattro volte, e non arrivare a otto? Il furgone ha
dimensioni fisse, come la memoria della scheda, e ciò che conta è quanta roba
arriva intera a destinazione. Stringendo di più, nel furgone entra più roba, e
fino a un certo punto ne arriva intera di più; oltre quel punto si rompe più di
quanto si guadagni, e il furgone arriva pieno di cocci. Due ricercatori hanno
cercato il punto in cui il vantaggio si rovescia, provando molti traslochi di
misura diversa, e l'hanno trovato a quattro volte. Questo vale però se
si imballa a occhio: chi guarda prima che cosa sta mettendo in scatola riesce a
stringere un po’ di più.

`````

`````{tab} Superiore

La mappa affine $\hat{w} = s\,(q - z)$ di {doc}`Servire un modello
</MLOps/deployment-e-serving>` vale qui senza modifiche, e il principio su cui
si basano i metodi per gli LLM (guardare che cosa fa un peso invece di quanto
vale) è sviluppato in {doc}`Meno bit </Efficienza/meno-bit>`. Qui interessa che
cosa cambia quando il modello non si può riaddestrare. Si sono affermati tre
metodi post-training. Condividono l'intuizione che *non tutti i numeri contano
allo stesso modo*, e tutti e tre esaminano le attivazioni, cioè i numeri che
attraversano il modello mentre risponde; si distinguono per l'uso che ne fanno,
una distinzione che di solito si perde.

Il primo, **LLM.int8()**, cerca nelle attivazioni i valori anomali
{cite}`dettmers2022llmint8`. Gli autori osservano che, oltre un certo numero di
parametri, questi valori emergono e si concentrano in poche dimensioni. Poiché
la scala di quantizzazione è fissata dal valore più grande, quelle poche
dimensioni dai valori enormi comprimono tutte le altre in pochi gradini, e una
scala unica per tutti i valori distrugge la qualità. La soluzione è una
moltiplicazione di matrici a precisione mista, con la stragrande maggioranza
dei valori in `int8` e le poche dimensioni anomale mantenute in 16 bit. In
questo modo la qualità si conserva fino a 175 miliardi di parametri.

Il secondo, GPTQ, usa le attivazioni per stimare la curvatura
{cite}`frantar2023gptq`. Fa passare attraverso il modello un piccolo insieme di
testi di calibrazione, e dagli ingressi di ogni strato ricava la matrice
hessiana, cioè l'informazione del second'ordine che dice quanto peggiora
l'uscita dello strato se un peso si sposta. Poi quantizza uno strato alla
volta, un peso dopo l'altro, e corregge di volta in volta sui pesi rimasti
l'errore appena introdotto. In questo modo arriva a 3 o 4 bit per peso con un
degrado trascurabile, e quantizzare un modello da 175 miliardi di parametri
richiede circa quattro ore su una sola A100.

Il terzo, AWQ (*Activation-aware Weight Quantization*), usa le attivazioni per
decidere quali pesi proteggere {cite}`lin2024awq`. I pesi che contano non sono
necessariamente i più grandi, ma quelli attraversati dalle attivazioni più
grandi, e sono circa l'uno per cento: stanno nei cosiddetti canali salienti.
AWQ riscala quei canali prima di quantizzarli, invece di tenerli in 16 bit, e
così evita sia la retropropagazione sia la ricostruzione su un obiettivo di
regressione. Proprio sulla ricostruzione gli autori di AWQ muovono un'obiezione
a GPTQ: aderendo al suo insieme di calibrazione, GPTQ rischia di generalizzare
peggio fuori da esso.

Il fattore «circa quattro volte» richiede una precisazione. A 8 bit con una
scala per tensore i due scalari di calibrazione sono trascurabili, e il
rapporto di compressione torna esatto. A 4 bit non è più così: né GPTQ né AWQ
usano una scala per tensore, ma una scala per ogni gruppo di pesi (tipicamente
128), ed è questa granularità a rendere praticabili i 4 bit. Ogni gruppo ha la
sua scala e il suo zero; supponiamo sedici bit per la scala e quattro per lo
zero, venti in tutto. Distribuiti su 128 pesi danno $4{,}16$ bit effettivi per
peso, su 32 pesi ne danno $4{,}625$. Il rapporto reale rispetto ai 16 bit è
quindi $3{,}8\times$ nel primo caso e $3{,}5\times$ nel secondo, non $4\times$:
dal 4 al 16% di bit in più, che servono a conservare la qualità.

Il compromesso è sempre lo stesso: meno bit significano meno memoria e più
velocità, ma anche più rischio per la qualità. Vale quindi la regola d'oro della
sezione sul deployment: l'effetto della quantizzazione va misurato su dati di
validazione, e non va mai considerato gratuito. I 4 bit sono il punto in cui la
convenienza si rovescia, almeno quando ci si limita ad arrotondare. Dettmers e
Zettlemoyer lo ricavano confrontando, a parità di bit totali occupati, modelli
di dimensioni diverse scritti a precisioni diverse: l'accuratezza zero-shot
cresce man mano che si scende da 16 a 4 bit, e torna a diminuire a 3
{cite}`dettmers2023case`. Il risultato vale quasi ovunque su cinque famiglie di
modelli densi, da 19 milioni a 176 miliardi di parametri, con alcune eccezioni
che gli autori indicano. I blocchi da 128 pesi o meno sono la loro
raccomandazione operativa, non la condizione da cui dipende il risultato,
perché a 3 bit il ribaltamento si verifica comunque.

A questo risultato vanno poste due riserve, e la prima la formulano gli stessi
autori: dalla loro misura resta esclusa l'intera famiglia dei metodi che si
calibrano sui dati, di cui citano GPTQ (AWQ, che appartiene alla stessa
famiglia, sarebbe arrivato qualche mese dopo). La riserva è sostanziale: sulla
perplessità misurata su WikiText-2, GPTQ a 2 bit, con i pesi divisi in blocchi,
fa meglio di un arrotondamento a 3 bit. Sotto i 4 bit, quindi, la questione
resta aperta per i metodi che guardano i dati, ed è chiusa solo per quelli che
arrotondano senza guardarli. La seconda riserva è che il risultato riguarda il
compromesso fra memoria e qualità, non la velocità: gli autori scrivono che con
molte richieste al secondo, cioè con batch grandi, le loro leggi di scala (le
relazioni misurate fra bit, dimensioni del modello e accuratezza) non hanno
quasi più rapporto con la latenza.

`````

### Quantizzare la KV cache: gli appunti con meno cifre

I pesi non sono l'unica cosa che la scheda rilegge a ogni token. Con molte
conversazioni aperte e contesti lunghi, la KV cache occupa quanto i pesi o di
più (il calcolo è in {doc}`L'attenzione in pratica
</Transformers/attenzione-in-pratica>`), e anche la KV cache si può
comprimere. Le varianti dell'attenzione che condividono chiavi e valori fra le
teste ne riducono il numero, e sono una scelta di chi progetta il modello; la
quantizzazione ne riduce le cifre, e si applica dopo. [In memoria le due
riduzioni si moltiplicano, ma non sono indipendenti]{.pt-matita}: su un modello
che ha già una sola testa di chiavi e valori, ogni cifra tolta pesa di più
sulla qualità.

`````{tab} Elementare

Gli appunti del modello sono due tabelle che crescono di una riga a ogni
parola: la tabella delle chiavi, che serve a decidere quali righe guardare, e
quella dei valori, che dice che cosa prendere da ciascuna riga. Scriverle con
meno cifre pone lo stesso problema dei pesi: un numero molto grande allarga
per tutti gli altri il passo dell'arrotondamento, cioè la distanza fra due
gradini. Qui però i numeri grandi hanno un'abitudine precisa, e la si può
sfruttare.

Nella tabella delle chiavi i numeri enormi stanno sempre nelle stesse colonne,
riga dopo riga, come in un registro delle spese in cui la colonna dell'affitto
ha sempre cifre grandi e quella del caffè sempre cifre piccole. Se si arrotonda
riga per riga, con un solo passo per tutta la riga, è l'affitto a decidere il
passo, e il caffè sparisce. Se si arrotonda colonna per colonna,
ciascuna con il suo passo, l'affitto resta affitto e il caffè resta caffè.

Nella tabella dei valori quell'abitudine non c'è, eppure conviene arrotondare
al contrario, riga per riga. La ragione sta nel modo in cui la risposta usa la
tabella: prende quasi tutto da poche righe, quelle a cui il modello presta
attenzione, e quasi ignora il resto. Arrotondando per colonna, il passo di
quelle poche righe importanti dipenderebbe anche da tutte le altre;
arrotondando per riga, ogni riga ha il suo passo, e l'errore delle righe che
non contano resta confinato dove non ha effetto.

In tutte e due le tabelle le ultime righe si conservano per esteso, sia perché
la tabella delle chiavi, arrotondata colonna per colonna, ha bisogno di un
gruppo di righe completo, sia perché le ultime righe sono le più consultate
mentre il modello scrive. Sono queste righe a decidere la qualità: senza di
esse, nei compiti in cui il modello ragiona a lungo, l'errore si fa sentire.

Con due cifre binarie per numero, più i biglietti che dicono come è stato
arrotondato ciascun gruppo e le ultime righe per esteso, gli appunti diventano
da tre a quattro volte più piccoli, e non otto. Nella stessa memoria entrano
allora molte più conversazioni, e un batch più grande serve più persone con la
stessa scheda. Due cifre, però, non sempre bastano: i modelli che tengono già
un solo foglio di appunti per tutte le teste ne richiedono quattro. La via più
prudente è usare otto cifre con la virgola, che dimezzano gli appunti con un
rischio molto minore, ma richiedono di calibrare prima l'unità di misura su
qualche esempio.

`````

`````{tab} Superiore

KIVI {cite}`liu2024kivi` parte da un'analisi degli elementi della cache di
Llama-2-13B e Falcon-7B. Nella cache delle chiavi pochi canali fissi
contengono, per tutti i token, elementi molto più grandi degli altri: la
quantizzazione va quindi fatta *per canale*, raggruppando gli elementi lungo la
dimensione dei token (in gruppi di 32), così che l'errore resti confinato in
ciascun canale. Ogni gruppo è quantizzato in modo asimmetrico,
$Q(\mathbf{x}) = \lfloor (\mathbf{x} - m)/s \rceil$ con $m = \min \mathbf{x}$ e
$s = (\max \mathbf{x} - \min \mathbf{x})/(2^b - 1)$, e scala e minimo sono
conservati in 16 bit (il minimo svolge il ruolo dello zero-point della mappa
affine, $m = -s\,z$).

La cache dei valori non ha anomalie così marcate, ed entra nell'uscita
dell'attenzione come $\mathbf{o} = \sum_j a_j \mathbf{v}_j$, dove $a_j$ è il
peso che la softmax assegna al token $j$ per la query corrente e $\mathbf{v}_j$
la riga $j$ della cache dei valori. Con qualunque schema l'errore d'uscita è
$\sum_j a_j \mathbf{e}_j$; lo schema determina $\mathbf{e}_j$, che nella
quantizzazione per token dipende soltanto dalla riga $j$, in quella per canale
anche dagli altri token del gruppo. Poiché l'attenzione è sparsa (nelle misure
degli autori poche posizioni ricevono quasi tutto il peso), l'uscita dipende da
poche righe, e la quantizzazione per token rende la loro precisione
indipendente da quella di tutte le altre.

In tutte e due le cache gli ultimi token restano in 16 bit, in una coda di al
più 128 (32 in una parte delle misure di velocità): per le chiavi perché
servono gruppi da riempire, per tutte e due perché la coda protegge la qualità.
Gli autori lo mostrano su GSM8K: senza la coda, Llama-2-13B a 2 bit scende da
22,7 a 12,2, mentre con la coda si ferma a 20,8. Nell'attenzione i punteggi
della parte quantizzata e quelli della coda si concatenano prima di un'unica
softmax, e i prodotti con la parte quantizzata incorporano la dequantizzazione
nel kernel. Con 2 bit e senza alcuna calibrazione la qualità cala di poco su
Llama e Mistral, mentre su Falcon-7B, che ha una sola testa di chiavi e valori,
servono 4 bit. Contando scala e minimo di ogni gruppo, i bit effettivi sono
circa 3, e con la coda in 16 bit la cache si riduce di tre-quattro volte, non
di otto.

Con Llama-2-7B su una A100, rispetto alla stessa implementazione con la cache a
16 bit, gli autori misurano con la coda da 32 token un picco di memoria 2,6
volte più basso (pesi compresi) e batch fino a 4 volte più grandi; il
throughput aumenta di 2,35 volte con la coda da 128 e di 3,47 volte con quella
da 32.

La via più prudente è la cache a 8 bit, in particolare in FP8 con un fattore
di scala, il formato descritto in {doc}`Meno bit </Efficienza/meno-bit>`.
Rispetto ai 16 bit dimezza la memoria, con un errore relativo limitato finché i
valori restano nel campo normale, ma richiede scale calibrate su un insieme di
dati, per tensore o per testa. Di solito il kernel dell'attenzione riporta i
valori a 16 bit nei registri; alcuni kernel eseguono il prodotto direttamente in
FP8, quantizzando anche le query. In tutti i casi il guadagno è di memoria e di
banda, cioè di token al secondo nel regime memory-bound, e il degrado va
misurato soprattutto sui compiti che generano testi lunghi, come il
ragionamento matematico; nelle misure di KIVI, invece, i compiti a contesto
lungo non perdono quasi niente.

`````

### La potatura: togliere pesi invece di accorciarli

La quantizzazione scrive gli stessi pesi con meno cifre. La **potatura**
(*pruning*) agisce in modo diverso: ne elimina una parte.

{doc}`Meno pesi </Efficienza/meno-pesi>` mostra quanti pesi si possano
eliminare, e perché toglierne il novanta per cento non renda un modello dieci
volte più veloce. Qui interessa il motivo per cui gli LLM sono un caso a sé.

`````{tab} Elementare

Comprimere i numeri è come ricopiare lo stesso quaderno con una grafia più
piccola: non manca niente. Potare è strappare delle pagine. Su
una rete piccola si può strappare e poi rileggere tutto da capo per
ricostruire il senso, ed è quello che si fa; su un modello da miliardi di
numeri quella rilettura costerebbe quanto costruirlo, e dopo il rilascio
nessuno la fa. Per questo qui si strappa molto meno, e si sceglie con cura: le
pagine da togliere sono quelle scritte in piccolo *e* che nessuno rilegge mai,
non quelle che sono soltanto scritte in piccolo. Con questa cautela si arriva a
eliminarne circa metà senza danni evidenti; oltre, la perdita diventa sensibile.

Un quaderno con metà delle pagine strappate qua e là non si legge in metà
tempo, perché chi lo sfoglia deve comunque passare di buco in buco. Si guadagna
tempo solo se si strappa secondo una regola fissa che il lettore conosce in
anticipo, due fogli su ogni quattro, e anche così il senso ne soffre un po’ di
più che strappando dove si vuole.

`````

`````{tab} Superiore

Sugli LLM la potatura post-training è più delicata che sulle reti per la
visione, perché il modello non si può riaddestrare. **SparseGPT**
{cite}`frantar2023sparsegpt` e **Wanda** {cite}`sun2024simple` affrontano
questo problema. Wanda, in particolare, sceglie quali pesi togliere in base al
prodotto fra il valore assoluto di ciascun peso e la norma dell'attivazione
corrispondente: è lo stesso principio di AWQ, secondo cui i pesi importanti si
riconoscono anche da ciò che li attraversa e non soltanto dalla loro grandezza.
Con questi metodi si raggiunge il $50\%$ di sparsità senza riaddestramento e
con un degrado contenuto; oltre, il degrado diventa sensibile.

Azzerare metà dei pesi, però, non dimezza il tempo per token. La sparsità non
strutturata riduce i parametri ma non il tempo, perché una GPU non sa saltare
zeri distribuiti a caso. Il servizio accelera in modo affidabile soltanto con
la sparsità strutturata 2:4, sull'hardware che la supporta; questa forma perde
qualche punto in più rispetto al $50\%$ non strutturato, e accelera meno del
doppio, perché i byte da leggere non si dimezzano. Le misure sono in
{doc}`Meno pesi </Efficienza/meno-pesi>`.

`````

Su una rete piccola il riaddestramento è il passaggio che riporta la rete alle
prestazioni originali, e {doc}`Meno pesi </Efficienza/meno-pesi>` ne misura
l'effetto; su un LLM quel passaggio manca, perché un modello da miliardi di
parametri non si riaddestra dopo averlo messo in servizio. I metodi usati sugli
LLM servono a sostituirlo: invece di riaddestrare tutto il modello, lavorano
strato per strato, in base a ciò che attraversa i pesi; SparseGPT corregge
anche i pesi rimasti, Wanda si limita a scegliere con più cura quali togliere.
Si tratta di un rimedio locale, e lo si vede dal risultato: si arriva a
eliminare metà dei pesi, non i nove decimi. Ne deriva una regola pratica: [a
parità di rischio la prima da provare è la quantizzazione, che accelera davvero
il servizio]{.pt-matita}, mentre azzerare metà dei pesi, sparsi qua e là, non
lo accelera. Vale in ogni caso la regola di sempre: misurare, perché il degrado
si distribuisce in modo diseguale fra i compiti, e una media aggregata lo
nasconde.

## Valutare l'invalutabile

Un modello servito e compresso va poi tenuto sotto controllo, per verificare
che funzioni ancora bene. Con gli LLM, però, i modi consueti di valutarlo
mostrano tutti un limite.

Il primo è la misura che il modello porta con sé, la perplessità, vista nel
capitolo sui Transformer. La perplessità dice quanto il modello è indeciso a
ogni token, come se si contassero le facce del dado che servirebbe per tirare
a indovinare al suo posto: con due facce il modello esita fra due parole, con
mille non ha idea di quale scegliere. È una misura ottima mentre il modello
impara la lingua, ma non dice quasi niente di ciò che conta dopo: se la
risposta è *utile*, *corretta* e *ben scritta*.

Il secondo metro sono i benchmark, già visti nel capitolo sui Transformer:
prove standardizzate, uguali per tutti i modelli. I loro risultati vanno letti
con un sospetto preciso, quello della contaminazione: se le domande di un
benchmark erano già presenti nei testi su cui il modello è stato addestrato, il
suo punteggio alto non dice niente, perché il modello aveva già visto quelle
domande.

Resta poi il problema di fondo, che nessuno dei due risolve: per una
richiesta aperta («scrivi una mail di scuse al cliente») non esiste *la*
risposta giusta con cui confrontare quella del modello.

```{figure} ../figures/llm-as-judge.svg
:name: fig-llm-giudice
:alt: "La stessa domanda viene posta a due modelli diversi, che producono due risposte. Le due risposte, insieme alla domanda, vengono passate a un terzo modello che fa da giudice e dichiara quale preferisce. Nessun riferimento assoluto entra nel confronto: si stabilisce solo un ordine fra le due."
:width: 92%

Non serve una risposta giusta, basta un confronto. Il giudice non dice se una
risposta è corretta, ma quale delle due preferisce, e a questa domanda si può
rispondere anche quando la prima non ha risposta.
```

Il cambio di domanda mostrato in {numref}`fig-llm-giudice` è ciò che rende
praticabile il metodo, detto **LLM-as-a-judge** («il modello che fa da
giudice»), ed è anche ciò che ne fissa i limiti. Un ordine fra due risposte,
infatti, si può stabilire senza un riferimento assoluto; un giudice che
*preferisce*, però, porta con sé i propri gusti. Due di questi gusti ricorrono,
con intensità diverse, nei giudici misurati da Zheng e colleghi: il giudice
premia la risposta che gli è stata presentata per prima, e premia quella più
lunga.

Gli stessi autori non erano riusciti a dimostrare con i loro dati l'esistenza
di un terzo gusto, la preferenza per chi scrive come scriverebbe il giudice
stesso {cite}`zheng2023judging`. In seguito lo hanno misurato Panickssery e
colleghi, sui riassunti, anche con un giudice che non sa quale testo sia suo
{cite}`panickssery2024selfpreference`. Il legame fra questa preferenza e
l'auto-riconoscimento (la capacità del giudice di riconoscere i propri testi)
resta però una correlazione. Affidarsi a un giudice di un'altra famiglia sposta
il problema più che risolverlo, perché un modello premia anche i testi che
somigliano ai propri. Questi pregiudizi si attenuano scambiando l'ordine delle
risposte, usando giudici più forti o istruzioni di valutazione più precise, ma
nessuna di queste misure li elimina del tutto: [chiedere una preferenza invece
di una verifica lascia al giudice lo spazio per usare i suoi]{.pt-matita}.

`````{tab} Elementare

Chi corregge un tema, se non esiste una risposta esatta? A scuola lo fa un
insegnante, che legge, valuta e dà un voto. Qui però arrivano migliaia di temi
al minuto, e un insegnante ha bisogno di molto tempo. La scorciatoia è nominare
esaminatore uno studente molto bravo, che legge e dà il voto in un lampo, a un
costo quasi nullo.

Il suo voto vale qualcosa? Quando deve scegliere il migliore fra due temi, e
anche l'insegnante in carne e ossa ha un preferito, lo studente è d'accordo con
lui più di quattro volte su cinque, quanto due insegnanti fra loro. Se si
contano anche le volte in cui uno dei due giudica i temi alla pari, l'accordo
scende a due volte su tre, ma anche questo è il livello di accordo fra due
insegnanti. Considerato il basso costo, è un ottimo affare.

L'esaminatore, però, ha le sue manie, sempre le stesse. A parità di tutto il
resto dà il voto più alto al tema che ha letto per primo. Premia il tema lungo,
scambiando l'abbondanza di parole per competenza, anche quando una risposta
breve e mirata sarebbe migliore; gli esaminatori più bravi ci cascano molto
meno, ma nessuno ne è immune. Apprezza anche chi scrive come scrive lui: con i
temi raccolti la prima volta non lo si poteva stabilire, ma misure successive
lo hanno rilevato, e più l'esaminatore riconosce un tema come suo, più lo
premia. Cambiare esaminatore aiuta poco, perché ognuno premia i temi che
somigliano ai propri.

Contro la mania dell'ordine esiste un rimedio: dargli i due temi anche
nell'ordine opposto, e considerare vincitore solo il tema che vince tutte e due
le volte; se i due giudizi si contraddicono, è pari. La mania del tema lungo
resta. Nei compiti di matematica, se non ha la soluzione davanti, l'esaminatore
si lascia convincere da un risultato sbagliato nella maggior parte dei casi;
con la soluzione accanto sbaglia di rado. Prima di affidargli una classe,
quindi, lo si mette alla prova su molti temi già corretti da un insegnante.

Il problema serio nasce quando la classe capisce come ragiona l'esaminatore. Da
quel momento tutti scrivono temi lunghi e, quando possono, fanno in modo di
essere letti per primi: i voti salgono e i temi peggiorano. È lo stesso problema
del palato artificiale che votava i piatti al posto dell'assaggiatore in
{doc}`Dopo il pre-addestramento </Transformers/post-training>`. Per questo il
voto dell'esaminatore serve a tenere d'occhio la classe, non a decidere che
cosa insegnare.

`````

`````{tab} Superiore

Lo schema LLM-as-a-judge {cite}`zheng2023judging` usa un modello forte (nel
lavoro originale, GPT-4) per assegnare un punteggio a una risposta o per
scegliere la migliore fra due. Zheng e colleghi lo validano su due banchi di
prova, **MT-Bench** (ottanta domande a più turni) e **Chatbot Arena** (confronti
a coppie raccolti dal pubblico e aggregati con un punteggio Elo), e misurano
che GPT-4 usato come giudice concorda con le preferenze umane oltre l’80% delle
volte, lo stesso livello di accordo che due esseri umani hanno fra loro.

Il valore «oltre l’80%» va letto con il suo protocollo, che si trova nella
tabella del lavoro: è l’85% calcolato sui soli voti non pari, dove due giudici
a caso concorderebbero già nella metà dei casi (fra due umani si arriva
all’81%). Contando anche i pareggi e le incoerenze si scende al 66%, quanto due
umani fra loro (che stanno al 63% sul primo turno e al 67% sul secondo),
mentre il caso darebbe il 33%.

Il giudice automatico, poi, non è neutrale, e i suoi bias hanno nomi precisi.
Il **position bias** è la tendenza a preferire la risposta presentata per
prima; il **verbosity bias** è la preferenza per le risposte lunghe. Gli autori
li misurano tutti e due, il secondo con un attacco che allunga la risposta
senza aggiungervi contenuto, e a cui GPT-4 resiste molto meglio degli altri
giudici provati (cede nell’8,7% dei casi, contro il 91,3% di Claude-v1 e di
GPT-3.5). Il terzo, il **self-enhancement bias**, è osservato dagli autori ma
non dimostrato: alcuni giudici preferiscono sé stessi (GPT-4 di dieci punti di
*win rate*, Claude-v1 di venticinque), ma preferiscono anche modelli diversi da
sé, e GPT-3.5 non preferisce sé stesso. Questa preferenza è stata misurata in
seguito da Panickssery e colleghi, sui riassunti: il giudice riconosce i propri
testi tanto più spesso quanto più li preferisce
{cite}`panickssery2024selfpreference`. Il position bias si attenua chiamando il
giudice due volte, con l'ordine delle risposte scambiato, e dichiarando
vincitrice solo la risposta che vince in tutti e due gli ordini, e pari il
confronto quando i due giudizi si contraddicono; gli altri bias non scompaiono.

Un giudice senza riferimento, infine, non verifica la correttezza: su dieci
problemi di matematica, giudicati due volte con l'ordine scambiato, GPT-4
promuove la risposta sbagliata 14 volte su 20 con il prompt standard, 6 se gli
si chiede di ragionare per passi e 3 se gli si fornisce la soluzione di
riferimento. Queste cifre, come quelle sulla verbosità, si basano su campioni
piccoli: l’8,7% dell'attacco basato sulla verbosità corrisponde a 2 risposte
su 23.

Per questo un giudice usato in produzione si valida sul proprio compito. Su un
campione si misura il suo accordo con etichette umane, con una statistica
corretta per il caso come il $\kappa$ di Cohen,
$\kappa = (p_o - p_e)/(1 - p_e)$, dove $p_o$ è l'accordo osservato e $p_e$
quello atteso per caso, e con un intervallo di confidenza: l'accordo misurato
per GPT-4 su MT-Bench, infatti, non si trasferisce senza verifica a un altro
giudice o a un altro compito. È la stessa lezione del reward model vista nel
capitolo sui Transformer: un giudice appreso è un surrogato del giudizio umano,
e ottimizzare troppo contro un surrogato porta al *reward hacking*.

`````

Quando il servizio è attivo, alla valutazione si affianca il controllo della
sicurezza delle risposte. Durante l'addestramento il modello ha già imparato
quali risposte sono preferibili e quali no, a partire da coppie di risposte di
cui alcune persone avevano indicato la migliore: sono le tecniche RLHF e DPO,
discusse nel capitolo sui Transformer. Questo addestramento rende il modello
meno incline a rispondere in modo dannoso, ma non offre garanzie: ciò che il
modello ha imparato resta una disposizione, e una disposizione si può aggirare.

Per questo i sistemi reali aggiungono dei **guardrail**, filtri e
classificatori indipendenti dal modello che esaminano ingressi e uscite.
Servono a bloccare contenuti dannosi e dati personali, ma anche due attacchi
che hanno un nome preciso. La *prompt injection* consiste in istruzioni
inserite nel testo che il modello deve leggere, a volte nascoste in un
documento, scritte apposta perché il modello le scambi per ordini legittimi; il
*jailbreak* è il tentativo di far dire al modello ciò che non dovrebbe dire,
aggirandone le regole. Nessuno di questi strumenti è perfetto, ma insieme
riducono il rischio, senza azzerarlo.

Quanto riducano il rischio si misura come per il resto, con una batteria di
attacchi noti (iniezioni dirette e iniezioni nascoste nei documenti che il
modello legge {cite}`greshake2023not`, tentativi di jailbreak), che si esegue a
ogni cambio di prompt o di modello e conta quanti attacchi passano. Il filtro,
però, non sostituisce il confine vero, che sta nei permessi concessi al
sistema. Come si attacca e come si difende un modello di linguaggio è spiegato
in {doc}`Attaccare e difendere un modello di linguaggio
</AIResponsabile/sicurezza-llm>`, nel capitolo sull'AI responsabile.

## Il ciclo LLMOps

L'anello dell'MLOps resta quello di sempre (dati, addestramento, valutazione,
consegna, sorveglianza), ma con gli LLM ne cambia il contenuto, cioè ciò di cui
si conserva ogni versione. Spesso non sono i pesi, che arrivano già pronti da
qualcun altro, ma il prompt, la riga di istruzioni con cui si spiega al modello
che cosa deve fare. [Quella riga è codice a tutti gli effetti, e
fragile]{.pt-matita}: basta una parola diversa per cambiare la risposta, come
illustrato nel capitolo sui Transformer. Il prompt si versiona quindi come il
codice, con un identificativo (l'impronta del testo e dei parametri di
generazione, come quella della configurazione in {doc}`Dal notebook alla
produzione </MLOps/dal-notebook-alla-produzione>`), con il modello fissato alla
versione con cui il prompt è stato provato, e con la batteria di casi che lo ha
approvato.

Una nuova versione del prompt si verifica prima fuori linea, su quella
batteria, e solo se supera la versione in uso si mette alla prova sul
pubblico, con un test *A/B* come in {doc}`Sorvegliare un modello vivo
</MLOps/monitoring-e-drift>`. Con un modello offerto da terzi il rischio è
doppio, perché anche sotto lo stesso nome il servizio cambia versione, e con la
versione cambia il comportamento. Ad esempio, le versioni di marzo e di giugno
2023 di GPT-3.5 e GPT-4 rispondevano in modo diverso alle stesse domande, dal
riconoscimento di un numero primo al formato del codice prodotto
{cite}`chen2024chatgpt`.

Anche il monitoraggio ha obiettivi nuovi: le allucinazioni (risposte sicure di
sé e sbagliate), la deriva dell'uso rispetto a ciò per cui il sistema era stato
calibrato, e il costo, che si conta in token e cresce con la quantità di testo
in ingresso e in uscita, per cui un prompt troppo lungo aumenta la spesa. Poiché
il testo aperto non si collauda con i test unitari del software classico, serve
una **valutazione continua**: la batteria di esempi che si esegue a ogni cambio
di prompt o di modello, spesso con l'LLM-as-a-judge come metro automatico, e che
con un modello di terzi serve anche a rilevarne la deriva.

Tutto ciò che sta *sopra* il modello è trattato altrove: ancorare le risposte a
documenti recuperati al momento ({doc}`Cercare per rispondere
</Transformers/rag>` e, nella forma avanzata, il {doc}`capitolo sugli Agenti
</Agenti/overview>`), comporre prompt, contesto e cicli di lavoro
({doc}`Prompt, contesto e loop </IngegneriaLLM/overview>`), far usare al
modello strumenti esterni e comporre più passi in un agente, di nuovo negli
Agenti.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Con un grande modello linguistico, finché le richieste servite insieme sono
  poche, la parte lenta è la rilettura: per scrivere una sola parola il modello
  deve rileggere tutti i suoi numeri, che sono miliardi. Il calcolo, in
  confronto, resta quasi fermo.
- La prima domanda è quale modello entra nella memoria che si ha, prima ancora
  di quale sia il migliore: un modello che non entra nella memoria della scheda
  non parte, a meno di dividerlo, e diviso con la memoria del computer va molto
  piano.
- Se si servono molte richieste insieme, quella rilettura si fa una volta per
  tutte, quindi conviene servirne il più possibile: per questo un buon maître
  non riserva tavoli lunghi e fa sedere qualcuno su ogni sedia appena si libera.
- Si può far indovinare in anticipo a un modello piccolo le parole successive,
  e far verificare al modello grande tutte quelle proposte insieme: se il
  piccolo indovina si va molto più veloci, e passa solo un testo che il grande
  avrebbe potuto scrivere. Il metodo serve però quando le richieste sono poche:
  con la sala piena il grande ha già abbastanza lavoro.
- Per far entrare il modello nella memoria lo si comprime: si arrotondano i
  numeri, oppure se ne elimina una parte (ma eliminarne metà qua e là non fa
  andare più veloci). Alcuni numeri sono fragili e portanti, come i bicchieri
  buoni in un trasloco, e vanno trattati a parte. Anche gli appunti si possono
  arrotondare, le chiavi colonna per colonna e i valori riga per riga,
  conservando per esteso le ultime righe: diventano da tre a quattro volte più
  piccoli, ma sui modelli con un solo foglio di appunti per tutte le teste due
  cifre non bastano.
- Per un testo aperto non esiste una risposta esatta: lo si fa giudicare a un
  altro modello, che fa da esaminatore comodo ed economico, sapendo che ha le
  sue manie (preferisce il tema letto per primo, quello più lungo e, come hanno
  mostrato misure successive, il proprio) e che senza la soluzione davanti si
  lascia convincere da conti sbagliati. Prima di fidarsene, lo si mette alla
  prova su temi già corretti.
- Gli ingressi e le uscite del modello vanno comunque filtrati, perché ciò che
  il modello ha imparato a non dire è una disposizione, e una disposizione si
  può aggirare.
- Da una versione all'altra si conserva l'istruzione con cui si parla al
  modello, e non i pesi, che spesso arrivano già pronti. L'istruzione è fragile
  come il codice, e come il codice va provata prima di sostituire quella in uso.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Con gli LLM il collo di bottiglia si sposta sulla generazione
  autoregressiva. La decodifica è memory-bound finché il batch resta sotto
  $b^\ast = F M_w/(2NB)$ ($F/B$ a 16 bit, circa 150 sequenze su una scheda da
  312 TFLOP/s e 2 TB/s) e, con contesti di migliaia di token, per qualunque
  batch, perché va letta anche la KV cache, mentre il prefill di un prompt
  lungo è limitato dal calcolo. La KV cache, $2\,n_\ell\,h_{kv}\,d_k$ numeri
  per token, cresce con il contesto ed è di ciascuna sequenza, quindi
  non si ammortizza sul batch.
- Servire un LLM significa riunire molte richieste in un batch per ammortizzare
  la lettura dei pesi. La PagedAttention di vLLM pagina la KV cache come fa un
  sistema operativo con la memoria, e lo spreco passa dal 60–80% a meno del 4%
  {cite}`kwon2023efficient`; il continuous batching, l’*iteration-level
  scheduling* di Orca {cite}`yu2022orca`, tiene il batch sempre pieno. Rispetto
  a FasterTransformer e a Orca stesso, vLLM serve da due a quattro volte più
  richieste a parità di latenza, un guadagno dovuto soprattutto alla gestione
  della memoria.
- Lo speculative decoding è esatto grazie alla regola di accettazione-rifiuto
  {cite}`leviathan2023fast`, ma non tutte le sue varianti restano esatte:
  EAGLE e il *prompt lookup* sì; Medusa solo nella versione che lascia intatto
  il modello e verifica per rifiuto, perché la *typical acceptance* sacrifica
  la distribuzione del target in cambio di un tasso di accettazione più alto, e
  Medusa-2 riaddestra il modello stesso {cite}`cai2024medusa`. L'accelerazione
  attesa è $(1-\alpha^{\gamma+1})/\big((1-\alpha)(\gamma c+1)\big)$, dove $c$
  è il costo relativo della bozza, e si riduce con batch grandi.
- La compressione per servire si fa con la quantizzazione *post-training*,
  perché riaddestrare è fuori portata, e usa la mappa affine
  $\hat{w} = s\,(q - z)$ della sezione sul deployment per gruppi di pesi, non
  per tensore: a 4 bit i bit effettivi sono circa 4,2. I tre metodi esaminano
  tutti le attivazioni, ma ne fanno usi diversi: LLM.int8() vi isola le
  dimensioni anomale {cite}`dettmers2022llmint8`, GPTQ ne ricava l'hessiana su
  un insieme di calibrazione e scende a 3–4 bit {cite}`frantar2023gptq`, AWQ le
  usa per scegliere l’1% di pesi da proteggere {cite}`lin2024awq`. L'effetto va
  sempre misurato. Che i 4 bit siano l'ottimo lo si è stabilito a parità di bit
  totali occupati, sulla sola accuratezza zero-shot {cite}`dettmers2023case` e
  per chi arrotonda senza guardare i dati: i metodi che si tarano su un insieme
  di calibrazione restano fuori da quella misura, e sotto i 4 bit la questione
  resta aperta. La potatura al 50% (SparseGPT, Wanda) riduce i parametri, ma
  accelera il servizio in modo affidabile solo nella forma strutturata 2:4.
- Anche la KV cache si quantizza. KIVI {cite}`liu2024kivi` la porta a 2 bit,
  con le chiavi quantizzate per canale e i valori per token, e tiene a 16 bit
  gli ultimi token, per proteggere la qualità: i bit effettivi sono circa 3,
  con perdite piccole su Llama e Mistral, ma su un modello MQA ne servono 4. La
  via prudente è l'FP8 con scale calibrate.
- Per valutare un LLM la perplessità non basta, e i benchmark possono essere
  contaminati. Per l'output aperto si usa LLM-as-a-judge, che sui soli voti non
  pari concorda con l’uomo l’85% delle volte, contro l’81% fra due umani
  {cite}`zheng2023judging`, ma ha bias di posizione e di verbosità.
  L'auto-preferenza, che i dati di Zheng e colleghi non bastavano a dimostrare,
  è stata misurata in seguito da Panickssery e colleghi come correlazione con
  l'auto-riconoscimento {cite}`panickssery2024selfpreference`. Senza una
  soluzione di riferimento il giudice non verifica la correttezza, e va
  validato sul proprio compito (accordo con etichette umane, corretto per il
  caso). In produzione servono guardrail su ingresso e uscita, misurati con
  batterie di attacchi noti, ma il confine vero sono i permessi concessi al
  sistema.
- Il ciclo LLMOps versiona i prompt come codice (impronta, modello fissato alla
  versione, batteria di casi), li prova fuori linea prima del test A/B e
  controlla, con una valutazione continua, le allucinazioni e la deriva (anche
  quella del fornitore, quando il modello è di terzi {cite}`chen2024chatgpt`);
  a parte sorveglia il costo, contato in token. RAG, ingegneria di prompt e
  contesto, *tool use* e agenti hanno capitoli dedicati.
```
`````
