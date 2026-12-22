---
titolo_ricerca: "Verosimiglianza esatta: usi e limiti"
descrizione: "A che cosa serve conoscere la probabilità esatta di un dato:
  comprimere, confrontare ipotesi, riconoscere ciò che è fuori posto, e dove
  sbaglia."
---
# A che serve saperlo, e dove sbaglia

Nelle sezioni {doc}`Un pixel alla volta <pixel-per-pixel>` e {doc}`I flussi
normalizzanti <flussi>` si è visto come calcolare la probabilità esatta di un
dato. Resta da capire a che cosa serva conoscerla. Gli usi sono tre: comprimere
i dati, scegliere fra più ipotesi e riconoscere un dato fuori posto. Il terzo è
il più istruttivo: su questo uso i modelli a verosimiglianza esatta hanno dato
una lezione che conta più dei primi due usi.

## Primo: comprimere

[Sapere quanto è probabile un dato e saperlo comprimere sono la stessa cosa,
detta in due modi]{.pt-matita}. Lo ha stabilito la {doc}`sezione
sulla teoria dell'informazione </Matematica/teoria-informazione>`, nei richiami
di matematica: il numero di bit necessari per scrivere un messaggio con il
codice migliore possibile si ricava dalla probabilità del messaggio, e vale
$-\log_2 p$. In altri termini, è il numero di volte che bisogna dimezzare 1 per
arrivare a quella probabilità.

Ad esempio, un messaggio che ha probabilità uno su otto si scrive in 3 bit,
perché $2 \times 2 \times 2 = 8$; un messaggio che ha probabilità uno su mille
ne richiede circa dieci, perché $2^{10} = 1024$. Il codice migliore raggiunge
questo valore a meno di un paio di bit su tutto il file. La piccola differenza
nasce dal fatto che i bit si scrivono interi, mentre la quantità da scrivere in
generale non è un numero intero.

Ne segue che un modello capace di calcolare $p(\mathbf{x})$ *è* un compressore,
in senso letterale e non per analogia. Il modello riceve un file e ne calcola la
probabilità, e un **codificatore aritmetico** (*arithmetic coder*) la traduce in
bit. Il codificatore aritmetico è il programma che converte una sequenza di
probabilità in una sequenza di zeri e di uni di lunghezza pari a $-\log_2 p$,
cioè il limite della compressione visto nei richiami. Dai bit il file si
ricostruisce esattamente.

L'equivalenza vale però a due condizioni. La prima è che $p$ sia normalizzata.
Per la disuguaglianza di Kraft, infatti, un codice con quelle lunghezze esiste
solo se la somma delle probabilità non supera uno; un punteggio non
normalizzato, come quello dei modelli a energia, può avere una somma maggiore
di uno, e in quel caso non corrisponde a nessun codice. La seconda condizione è
che chi decomprime sappia ricalcolare le stesse probabilità, nello stesso
ordine, e da questa dipende il tempo di calcolo. Con un modello autoregressivo
la compressione richiede un solo passaggio della rete, perché il file è già
tutto disponibile. La decompressione, invece, ne richiede uno per ogni valore,
come la generazione: ogni valore va ricostruito prima che si possa calcolare la
probabilità del successivo.

Proprio per questa equivalenza, negli articoli su questi modelli la qualità non
si misura in punti su cento ma in **bit per dimensione** (*bits per
dimension*), cioè nel numero medio di bit necessari per ogni numero
dell'immagine. Un valore più basso indica insieme un modello migliore e un file
più piccolo: le due affermazioni coincidono.

`````{tab} Elementare

Una figurina a colori di 32 pixel per lato è fatta di $32 \times 32 \times 3 =
3.072$ numeri, ciascuno compreso fra 0 e 255. Chi non sa niente di come sono
fatte le immagini deve usare 8 bit per ogni numero, cioè 3.072 byte in tutto: è
il file grezzo. Un buon modello autoregressivo usa 2,92 bit per numero, e $3.072
\times 2{,}92$ fa 8.970 bit, cioè meno di 1.130 byte. Il contenuto è lo stesso e
si ricostruisce senza perdere niente, ma occupa poco più di un terzo dello
spazio. L'unica cosa che il modello ha in più di chi non sa niente è sapere che
cosa aspettarsi.

La parola «esatta», però, vale per uno solo dei due modi di calcolare la
probabilità. Il modello che mette i pixel in sequenza lavora direttamente sui
numeri interi dell'immagine, e la probabilità che calcola è quella del file
stesso. Un flusso invece restituisce l'altezza di una curva, non una
probabilità: è la differenza fra altezza e area spiegata nella sezione sui
{doc}`flussi <flussi>`. Sui numeri interi questa differenza permette un
imbroglio. La curva può diventare altissima e sottilissima proprio sopra
ciascuno dei 256 valori ammessi: l'area totale resta uguale a uno, ma l'altezza
sale quanto si vuole. Il modello dichiarerebbe allora altezze enormi, come se
il file non occupasse quasi nessun bit.

Il rimedio consiste nello spalmare ogni pixel su tutta la sua casella: ad
esempio, al posto del valore 128 si usa un numero preso a caso fra 128 e 129.
Così un picco sottile non serve più a niente, perché il dato può cadere in
qualunque punto della casella. Il numero di bit che si ottiene, però, misura i
dati spalmati e non il file vero, e per il file vero è una stima prudente: il
file non occupa mai di più, semmai un po’ meno. Va quindi benissimo per
confrontare due modelli misurati allo stesso modo, ma non dice esattamente
quanto spazio occupa il file.

`````

`````{tab} Superiore

Il codice della sezione sui {doc}`flussi <flussi>` stampa valori in nat,
riferiti a una densità continua su dati standardizzati, mentre la letteratura
riporta bit per dimensione su pixel interi. Si passa dalla prima grandezza alla
seconda con una divisione, purché $p$ sia misurata nella scala giusta:

$$
\text{bit/dim} = \frac{-\log p(\mathbf{x})}{D \ln 2},
$$

dove $D$ è il numero di componenti del dato ($D = 32 \times 32 \times 3 = 3.072$
per un'immagine di CIFAR-10) e $p$ è una probabilità sui valori interi, oppure
una densità sui pixel dequantizzati nella loro scala originale, $[0, 256)^D$.

Se il modello lavora sui pixel riscalati in $[0, 1]$, al numeratore si aggiunge
il termine $D \ln 256$, pari a otto bit per dimensione. Il termine è il
logaritmo del fattore $256^D$ di cui il riscalamento restringe il volume, e
senza di esso si ottengono valori irrisori o negativi. Per la stessa ragione la
log-densità delle due lune, misurata su coordinate standardizzate, non ha un
equivalente in bit. Per un modello linguistico la grandezza corrispondente è il
numero di bit per simbolo, che di solito si riporta come perplessità,
$2^{\text{bit per simbolo}}$, definita nei richiami di teoria dell'informazione.

Su CIFAR-10, il banco di prova storico della famiglia, i valori in bit per
dimensione sull'insieme di prova sono i seguenti (un valore più basso è
migliore): NICE $4{,}48$; RealNVP $3{,}49$; Glow $3{,}35$; PixelCNN $3{,}14$;
Gated PixelCNN $3{,}03$; PixelRNN $3{,}00$; PixelCNN++ $2{,}92$. Come termine
di paragone, la distribuzione uniforme sui livelli dei pixel dà $8{,}00$, cioè
gli otto bit con cui ogni valore è scritto nell'immagine non compressa. I
valori dei modelli autoregressivi sono esatti; quelli dei flussi sono limiti
superiori, perché sono misurati su pixel dequantizzati.

L'elenco è quello storico, fermo al 2018, e da allora i valori sono scesi. Nella
tabella di VDM {cite}`kingma2021variational` un modello autoregressivo basato su
Transformer arriva a $2{,}80$, e VDM stesso, un modello di diffusione addestrato
su un limite variazionale, scende a $2{,}65$: fa meglio di tutti i modelli
dell'elenco, pur riportando un numero che è soltanto un limite superiore del
costo di codifica. Che un limite superiore batta i valori esatti è una
contraddizione solo apparente, perché per comprimere basta un limite. Con lo
schema *bits-back*, già incontrato con i {doc}`VAE
</ModelliLatenti/il-salto-probabilistico>`, il limite diventa un costo di
codifica effettivo, e VDM lo usa per una compressione senza perdita vicina
all'ottimo teorico. L'esattezza serve quando si vuole la probabilità di un
singolo dato, ad esempio per riconoscere un dato anomalo, e non soltanto la
media su un insieme di prova.

L'aggettivo «esatta» va precisato. Un modello autoregressivo sui 256
livelli assegna una probabilità *a quella precisa immagine*, e il calcolo è
esatto senza bisogno di aggiunte. Un flusso invece è continuo, e una densità
continua su valori interi è mal posta: l'entropia differenziale di una
distribuzione discreta è $-\infty$, e la verosimiglianza si può aumentare a
piacere. Si aggiunge allora ai pixel un rumore uniforme, cioè si
**dequantizzano** i dati (*dequantization*), e ciò che si ottiene è la
verosimiglianza esatta dei dati dequantizzati.

Il legame fra questa verosimiglianza e il costo di codifica del file discende
da una disuguaglianza di Jensen {cite}`theis2016note`. Sia $q$ la densità del
flusso sui pixel dequantizzati. La probabilità che il flusso assegna
all'immagine intera $\mathbf{x}$ è $P(\mathbf{x}) = \int_{[0,1)^D}
q(\mathbf{x} + \mathbf{u})\,\mathrm{d}\mathbf{u}$, e per la concavità del
logaritmo vale $\mathbb{E}_{\mathbf{u}}\big[\log q(\mathbf{x} +
\mathbf{u})\big] \le \log P(\mathbf{x})$. Ne segue che la log-verosimiglianza
media del modello continuo è minore o uguale a quella del corrispondente
modello discreto, e i bit per dimensione riportati per un flusso sono un limite
*superiore* al costo di codifica vero. Il limite è prudente: va bene per
confrontare due flussi misurati con la stessa convenzione, ma non equivale al
costo di codifica.

La convenzione di misura pesa sul risultato quanto il modello stesso. La scala
dei pixel sposta il valore di otto bit per dimensione, e anche il numero di bit
per canale lo cambia: Glow riporta per CIFAR-10 $3{,}35$ bit per dimensione
sulle immagini a 8 bit e $1{,}67$ sulle stesse immagini ridotte a 5 bit per
canale {cite}`kingma2018glow`. Due righe di una tabella sono confrontabili solo
se i dati, la scala e la dequantizzazione sono gli stessi.

Il problema, inoltre, non riguarda soltanto i valori interi. Dati che stanno
su una varietà di dimensione minore di $D$ non hanno una densità rispetto
al volume; un flusso, che per costruzione definisce una densità positiva su
tutto $\mathbb{R}^D$, può soltanto approssimare una densità degenere. Il rumore
aggiunto, uniforme oppure gaussiano come in TarFlow {cite}`zhai2025tarflow`, dà
al bersaglio una densità vera.

Due costruzioni discusse da Theis e colleghi {cite}`theis2016note` mostrano che
verosimiglianza e qualità dei campioni possono separarsi. La prima, ripresa da
un argomento di van den Oord e Dambre, mescola un buon modello $p$ con un
generatore di rumore $r$: $q = 0{,}01\,p + 0{,}99\,r$. Poiché $q \ge 0{,}01\,p$
ovunque, vale $\log_2 q(\mathbf{x}) \ge \log_2 p(\mathbf{x}) - \log_2 100$, cioè
$q$ perde al più $6{,}6$ bit per immagine, $0{,}002$ bit per dimensione su
CIFAR-10, mentre novantanove campioni su cento sono rumore. Una differenza di
qualità evidente a colpo d'occhio può quindi valere, in bit per dimensione, meno
dell'ultima cifra che le tabelle riportano.

La seconda costruzione è degli stessi autori: un modello che ripete le immagini
di addestramento, con un nucleo strettissimo attorno a ciascuna, produce
campioni perfetti e ha una verosimiglianza pessima sui dati di prova.

`````

Questo modo di misurare ha anche un pregio, che si vede per contrasto con la
{doc}`sezione sull'addestramento avversario </GAN/come-funziona>`. Per
confrontare due GAN si usa il FID, che si appoggia a una terza rete addestrata
da qualcun altro: i criteri di quella rete su che cosa sia una fotografia
entrano nel giudizio.

Per confrontare due modelli a verosimiglianza esatta, al contrario, basta un
numero solo, misurato su dati mai visti e senza una terza rete che faccia da
giudice. La condizione è che i due numeri siano misurati allo stesso modo, cioè
con gli stessi dati, la stessa scala dei pixel e la stessa dequantizzazione (il
rumore che si aggiunge ai valori interi dei pixel per renderli continui). Ad
esempio, le stesse immagini a 8 bit e a 5 bit per canale, oppure in scala $[0,
1]$ invece che $[0, 256)$, danno numeri non confrontabili.

```{admonition} Un numero solo, ma su che cosa
:class: caution
Quel numero non misura quanto sono belle le immagini generate: è un malinteso
frequente su questa famiglia, e i due giudizi possono divergere fino a diventare
quasi indipendenti. Lo hanno mostrato già nel 2016 Lucas Theis, Aäron van den
Oord e Matthias Bethge {cite}`theis2016note`. Secondo il loro lavoro, in alta
dimensione tre criteri sono in gran parte slegati fra loro: la verosimiglianza
media, le stime di Parzen e la qualità visiva dei campioni. Le stime di Parzen
giudicano un modello mettendo una piccola campana attorno a ciascuno dei suoi
campioni e guardando quanto i dati veri cadono vicino a quelle campane. Nelle
parole degli autori, «ottenere buoni risultati su un criterio non implica
necessariamente ottenerne sugli altri»: un modello può avere una verosimiglianza
eccellente e produrre campioni mediocri, e viceversa. La loro conclusione è la
regola pratica da seguire: un modello generativo va valutato rispetto all'uso
per cui lo si vuole, non rispetto al numero più comodo da stampare.
```

## Secondo: ordinare, confrontare, scegliere

Il secondo uso è meno vistoso, e più diffuso di quanto sembri. [Conoscere
$p(\mathbf{x})$ permette di mettere in ordine più ipotesi e di sceglierne
una]{.pt-matita}. Ad esempio, un riconoscitore del parlato che esita fra «ho
visto un gatto» e «o visto un gatto», due frasi che all'orecchio suonano uguali,
chiede a un modello del linguaggio quale delle due sia più probabile, e riordina
le sue ipotesi secondo la risposta. La {doc}`sezione sui modelli di
riconoscimento </SpeechRecognition/modelli-asr>` applica lo stesso procedimento
alle prime $n$ trascrizioni. Allo stesso modo, un programma che deve ricostruire
i pixel mancanti di una fotografia confronta con questo criterio le
ricostruzioni candidate. In questi ruoli il modello di densità non genera
niente: sta dentro un sistema più grande e assegna a ogni ipotesi un punteggio
confrontabile con quello delle altre.

Anche i flussi si sono fatti conoscere come parte di un sistema più ampio
{cite}`rezende2015variational`: servivano all'inferenza variazionale, cioè al
compito di approssimare una distribuzione difficile con una che si sa trattare.
Nei VAE del capitolo sui modelli latenti l'encoder propone per il latente una
distribuzione semplice; un flusso la rende più flessibile e ne lascia
calcolabile la densità, che è proprio la quantità di cui ha bisogno l'ELBO.

## Terzo: riconoscere ciò che è fuori posto, e dove la verosimiglianza sbaglia

Il terzo uso è il più ovvio. Hai addestrato il modello sulle tue fotografie e
te ne arriva una nuova: se il modello le assegna una probabilità bassissima, ne
concludi che la fotografia è diversa da quelle che il modello conosce. Su
questa idea si reggono il rilevamento di anomalie, il controllo qualità e
l'allarme che scatta quando i dati in arrivo cambiano rispetto a quelli
dell'addestramento, tema della {doc}`sezione sul sorvegliare un
modello vivo
</MLOps/monitoring-e-drift>`. Sembra il criterio più solido che ci sia; usato in
questo modo, però, fallisce, e il fallimento è così netto da essere diventato un
caso di scuola.

Eric Nalisnick e colleghi {cite}`nalisnick2019do` addestrano flussi, VAE e
PixelCNN su CIFAR-10, una raccolta di fotografie di cani, camion, cavalli e
altri oggetti comuni. Poi sottopongono a quei modelli le immagini di SVHN, una
raccolta di fotografie di numeri civici che i modelli non hanno mai visto e che
ha un contenuto diverso, e ne misurano la verosimiglianza. Il risultato, nelle
parole degli autori, è che «la densità appresa» da quei modelli «non riesce a
distinguere immagini di oggetti comuni come cani, camion e cavalli da quelle di
numeri civici, assegnando una verosimiglianza più alta a queste ultime quando il
modello è stato addestrato sulle prime».

L'errore non è una semplice difficoltà a separare le due raccolte: i modelli
sbagliano nel verso opposto, e con sicurezza. [Il modello dichiara più probabili
le immagini che non ha mai visto]{.pt-matita}. Gli autori ne traggono un
avvertimento più che una condanna: la densità di questi modelli non va usata per
riconoscere i dati estranei finché il suo comportamento fuori dalla
distribuzione di addestramento non sarà compreso meglio.

`````{tab} Elementare

Una spiegazione plausibile è semplice e insieme scomoda, e si capisce meglio con
un esempio lontano dalle immagini.

Un modello addestrato su testi italiani riceve una pagina e dice quanto la trova
probabile. Un giorno gli arriva un foglio bianco con scritto in mezzo
«aaaaaaaaaaaa». Quel testo non è italiano e il modello non l'ha mai visto: è
fuori posto secondo qualunque criterio. Eppure è anche facilissimo da prevedere,
perché ogni carattere è identico al precedente. Il modello indovina ogni
carattere, e la probabilità che assegna al foglio è altissima, più alta di
quella di una pagina di italiano vero, dove le scelte da indovinare sono molte e
difficili.

Con le fotografie dei numeri civici succede la stessa cosa. Sono immagini più
lisce e più povere di dettaglio, e per questo più prevedibili, di quelle di un
bosco o del pelo di un cane. Il modello le trova facili, e per lui «facile» vuol
dire «probabile». Nel verso opposto l'errore non si presenta: un modello
addestrato sui numeri civici trova poco probabili le fotografie di cani, come ci
si aspetta, perché per lui sono difficili.

C'è poi un secondo motivo, ancora più strano, che varrebbe anche per un modello
perfetto. In una vita intera di letture non capita mai di trovare una pagina di
sole «a», anche se quella pagina è più probabile di qualunque pagina vera. Le
pagine vere, infatti, sono tantissime e ciascuna è poco probabile, ma tutte
insieme raccolgono quasi tutta la probabilità. Stanno in una fascia di mezzo,
mai facilissime e mai impossibili, e nessuna si avvicina alla pagina più
probabile di tutte, che detiene il record. Le pagine che si sono già viste
appartengono a quella fascia, mentre il record ne resta fuori.

La lezione vale ben oltre questa famiglia di modelli: «quanto è probabile» e
«l'ho già visto» sono due domande diverse. Le confondiamo perché nella nostra
testa vanno insieme, mentre per un modello sono separate. Per sapere se un dato
viene dalla distribuzione su cui il modello è stato addestrato, una strada
proposta è controllare se il dato cade nella fascia di mezzo, anziché
controllare se ha battuto il record; se questo basti, è ancora discusso.

L'esperimento dice anche che difficilmente la colpa è di un modello addestrato
male o costruito in un certo modo: tre modelli diversi, addestrati sulla stessa
raccolta e provati su un'altra, sbagliano tutti nello stesso verso.

`````

`````{tab} Superiore

Il fenomeno si presenta su modelli ben addestrati, che hanno una buona
verosimiglianza sui dati di prova, ed è stabile fra famiglie diverse (flussi,
VAE, PixelCNN): per questo è implausibile che dipenda da un difetto
dell'addestramento o di una singola architettura. Per una versione ridotta di
Glow addestrata su CIFAR-10 i valori sono $3{,}46$ bit per dimensione
sull'insieme di prova di CIFAR-10 (contro i $3{,}35$ del modello originale) e
$2{,}39$ sull'insieme di prova di SVHN, cioè più di un bit in meno per ogni
numero dell'immagine. Il fenomeno non è simmetrico: un Glow addestrato su SVHN
non assegna a CIFAR-10 una verosimiglianza più alta {cite}`nalisnick2019do`.

Nalisnick e colleghi propongono anche una spiegazione, restringendo l'analisi
ai flussi con trasformazioni a volume costante, per i quali il calcolo si può
svolgere in forma chiusa: la differenza di verosimiglianza si spiega allora con
la posizione e la varianza dei dati e con la curvatura del modello.

Serrà e colleghi {cite}`serra2020input` propongono un'ipotesi molto discussa,
che sostengono con una serie di esperimenti: in alta dimensione la densità
sarebbe dominata dalla **complessità** dell'input (*input complexity*) più che
dalla sua appartenenza alla distribuzione. Dati più lisci ricevono log-densità
più alte per ragioni che hanno poco a che vedere con il supporto della
distribuzione di addestramento, e SVHN, con i suoi sfondi uniformi e le poche
texture, contiene dati più lisci di quelli di CIFAR-10. Con questa lettura è
coerente anche l'asimmetria osservata da Nalisnick e colleghi. A partire da una
stima della complessità dell'input gli autori ricavano un punteggio,
interpretabile come un rapporto di verosimiglianze, che regge il confronto con i
metodi progettati appositamente per questo compito.

Le altre interpretazioni proposte non escludono questa. Kirichenko e colleghi
{cite}`kirichenko2020why` mostrano che i flussi imparano soprattutto
correlazioni locali fra pixel vicini, comuni a tutte le immagini naturali e non
specifiche della raccolta di addestramento. Le Lan e Dinh
{cite}`lelan2021perfect` mostrano che nemmeno un modello di densità perfetto
garantisce il riconoscimento dei dati anomali: con il cambio di variabile della
{doc}`sezione sui flussi normalizzanti </VerosimiglianzaEsatta/flussi>` si
costruisce una riparametrizzazione invertibile dei dati in cui ogni punto
riceve la densità desiderata, e il punteggio di densità si ribalta senza che i
dati abbiano perso alcuna informazione. Tutte queste interpretazioni conducono
alla stessa diagnosi: la densità non è una statistica di appartenenza, e usarla
come tale vuol dire confondere un valore alto di $p_\theta(\mathbf{x})$ con la
condizione $\mathbf{x} \in \operatorname{supp} p_{\text{dati}}$.

Un fatto di geometria in alta dimensione rende il risultato meno paradossale. La
massa di probabilità di una gaussiana non si concentra nel punto di densità
massima, ma in un guscio a distanza $\approx \sqrt{D}$ dall'origine: su
CIFAR-10, dove $D = 3.072$, la norma di un campione gaussiano standard vale in
media $55{,}4$. Un campione tipico non è quindi un campione ad alta densità, e
la distanza fra i due concetti aumenta al crescere di $D$.

Cercare i dati atipici guardando la densità vuol dire guardare la grandezza
sbagliata. Per questo il gruppo di Nalisnick, subito dopo e ancora nel 2019,
propone di sostituire la densità con un test di **tipicità**
(*typicality test*) {cite}`nalisnick2019typicality`. La proposta non chiude la
questione: la costruzione di Le Lan e Dinh ribalta anche i test di tipicità
applicati a un dato solo.

`````

## Il ponte: dai flussi al *flow matching*

Resta da spiegare da dove viene la parola «flusso» nel nome del *flusso
rettificato* (*rectified flow*). La {doc}`sezione sul flow matching
</ModelliDiffusione/flow-matching>` chiama flusso la mappa con cui un campo di
velocità trasporta i punti dello spazio, senza dire che cosa abbia in comune con
i flussi normalizzanti. La parentela fra i due passa per un limite.

Un flusso normalizzante è una composizione di passi invertibili, ciascuno
vincolato ad avere un determinante facile da calcolare. Se i passi diventano
infinitamente piccoli, la composizione diventa un'equazione differenziale
ordinaria, $\mathrm{d}\mathbf{x}_t / \mathrm{d}t = \mathbf{v}_t(\mathbf{x}_t)$.
Una rete stabilisce una velocità $\mathbf{v}_t$ in ogni punto e in ogni
istante, e il dato si lascia trasportare fino alla gaussiana con un movimento
continuo, al posto di una successione di passi discreti. Il modello che ne
risulta è il **flusso normalizzante continuo** (*continuous normalizing flow*)
delle *neural ODE* di Ricky Chen e colleghi {cite}`chen2018neural`.

Nel limite il logaritmo del determinante diventa l'integrale nel tempo della
traccia della jacobiana del campo, cioè della sua **divergenza**. Il metodo
FFJORD {cite}`grathwohl2019ffjord` non calcola questa traccia, ma la stima per
campionamento con lo **stimatore di Hutchinson**. Cadono così i vincoli
sull'architettura del campo, a condizione che il campo resti abbastanza regolare
da mantenere invertibile la trasformazione. In cambio cresce il tempo di
calcolo: per ottenere la verosimiglianza, e per generare, bisogna integrare
l'equazione, ogni volta e per ogni esempio.

`````{tab} Elementare

Torniamo all'acqua sul tavolo. Questa volta però il tavolo non si stira a
scatti: l'acqua scorre. A ogni istante ciascuna goccia ha una velocità, come
una foglia trasportata da un torrente, e il viaggio dura un tempo fissato, alla
fine del quale l'acqua è arrivata sulla nuvola semplice. Per sapere di quanto
l'acqua si è alzata o abbassata non serve più calcolare il determinante su
tutta la tabella. Basta guardare, istante per istante, se attorno a una goccia
la corrente si allarga o si stringe, cioè se le gocce vicine si allontanano o
si avvicinano, e sommare questi piccoli allargamenti lungo tutto il viaggio.

L'allargamento misurato istante per istante si chiama divergenza, e per
calcolarlo basta la diagonale della tabella, cioè quanto ogni coordinata stira
sé stessa.

Anche la diagonale però richiede molti calcoli, quando le coordinate sono un
milione. Il trucco consiste nel non misurarla tutta: si sceglie una direzione a
caso, la si tiene per tutto il viaggio e istante per istante si guarda di
quanto la corrente la allunga; al viaggio successivo si sceglie un'altra
direzione. Ogni stima sbaglia un po’, ma in media dà il valore giusto, e
misurare l'allungamento di una direzione in un istante richiede soltanto un
passaggio della rete.

Resta però una regola, ed è quella su cui si regge tutto: la corrente deve
essere dolce, senza strappi, perché due gocce partite da posti diversi non
finiscano mai nello stesso punto. Se succedesse, al ritorno non si saprebbe più
da quale dei due posti ripartire, e la macchina non si potrebbe usare al
contrario. Con una corrente dolce le traiettorie non si incrociano e ogni
goccia arriva in un posto tutto suo. Inoltre nessuna goccia sparisce e nessuna
si aggiunge, e ognuna è descritta all'uscita da tanti numeri quanti
all'ingresso.

`````

`````{tab} Superiore

Sia $\mathbf{v}_t$ un campo continuo nel tempo e lipschitziano in $\mathbf{x}$.
Allora l'equazione $\mathrm{d}\mathbf{x}_t / \mathrm{d}t =
\mathbf{v}_t(\mathbf{x}_t)$ ha soluzione unica (teorema di Picard-Lindelöf), e
la mappa $\Phi_T$ che porta $\mathbf{x}_0$ in $\mathbf{x}_T$ è invertibile; se
$\mathbf{v}_t$ è anche di classe $C^1$ in $\mathbf{x}$, la mappa è un
diffeomorfismo. L'invertibilità e la conservazione della dimensione restano
dunque garantite, e la regolarità del campo prende il posto dei vincoli
sull'architettura. FFJORD richiede che $\mathbf{v}_t$ e le sue derivate prime
siano lipschitziani, una condizione che in pratica impone attivazioni lisce ed
esclude la ReLU. La densità lungo la traiettoria segue il cambio di variabile
istantaneo {cite}`chen2018neural`,

$$
\begin{gathered}
\frac{\mathrm{d}\log p_t(\mathbf{x}_t)}{\mathrm{d}t}
= -\operatorname{tr}\!\left(\frac{\partial \mathbf{v}_t}{\partial
\mathbf{x}}(\mathbf{x}_t)\right)
= -\nabla\!\cdot\!\mathbf{v}_t(\mathbf{x}_t),
\\
\log p_0(\mathbf{x}_0) = \log p_T(\mathbf{x}_T)
+ \int_0^T \nabla\!\cdot\!\mathbf{v}_t(\mathbf{x}_t)\,\mathrm{d}t ,
\end{gathered}
$$

che è la forma in cui la {doc}`sezione su SDE e ODE
</ModelliDiffusione/sde-e-ode>` scrive la verosimiglianza della PF-ODE. Nel
limite il logaritmo del determinante della jacobiana di $\Phi_T$ diventa
l'integrale della traccia della jacobiana del campo. Il calcolo esatto della
traccia richiede $D$ prodotti jacobiana-vettore, cioè $\mathcal{O}(D^2)$
operazioni per una rete di costo $\mathcal{O}(D)$, contro le $\mathcal{O}(D^3)$
del determinante. FFJORD {cite}`grathwohl2019ffjord` sostituisce la traccia
esatta con lo stimatore di Hutchinson {cite}`hutchinson1989stochastic`,

$$
\operatorname{tr}(\mathbf{A}) = \mathbb{E}_{\boldsymbol{\epsilon}}
\big[\boldsymbol{\epsilon}^\top \mathbf{A}\,\boldsymbol{\epsilon}\big],
\qquad \mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}, \quad
\operatorname{Cov}(\boldsymbol{\epsilon}) = \mathbf{I},
$$

dove $\boldsymbol{\epsilon}$ è un vettore gaussiano o di Rademacher (con
componenti $\pm 1$ equiprobabili). Se $\mathbf{A}$ è la jacobiana del campo, il
prodotto $\boldsymbol{\epsilon}^\top \mathbf{A}$ è un solo prodotto
vettore-jacobiana, che la differenziazione automatica all'indietro calcola al
costo di una valutazione di $\mathbf{v}_t$, e il costo complessivo scende a
$\mathcal{O}(D)$.

Lo stesso $\boldsymbol{\epsilon}$ si mantiene per tutta l'integrazione: in
questo modo la dinamica resta deterministica dentro il risolutore e la stima
della log-densità resta non distorta. La varianza della stima cresce come
$\lVert\mathbf{A}\rVert_F^2$. Il costo totale è $\mathcal{O}(DH\hat{L})$, dove
$H$ è la larghezza dello strato nascosto e $\hat{L}$ è il numero di valutazioni
del campo scelto dal risolutore adattivo; negli esperimenti di FFJORD questo
numero cresce durante l'addestramento, ma non con $D$. Il calcolo di ogni
verosimiglianza, e la generazione di ogni campione, richiedono comunque di
integrare numericamente l'equazione.

`````

L'idea che si è affermata in seguito consiste in una rinuncia. Il flow matching
{cite}`lipman2023flow` parte da un'osservazione: se lo scopo è generare, durante
l'addestramento la verosimiglianza non serve, e basta che la velocità sia quella
giusta. La velocità giusta si può insegnare alla rete per regressione,
mostrandole coppie (punto, velocità) prese da traiettorie costruite a tavolino,
senza mai integrare l'equazione e senza mai calcolare una traccia. Il flusso
rettificato {cite}`liu2023rectified` sceglie come traiettorie le linee rette, ed
è il metodo usato da Stable Diffusion 3, come racconta la {doc}`sezione sul
Diffusion Transformer </ModelliDiffusione/diffusion-transformer>`.

Questa famiglia di modelli è definita da una sola proprietà, la
verosimiglianza esatta, eppure il suo discendente più usato per generare
immagini la mette da parte durante l'addestramento e conserva soltanto la parte
geometrica, il movimento. La proprietà però non scompare: un modello addestrato
con il flow matching sa ancora calcolare la verosimiglianza, se si accetta il
costo di risolvere l'equazione differenziale e di integrare la divergenza. [La
rinuncia riguarda l'addestramento e lascia intatta la struttura]{.pt-matita}, e
la parola «flusso» ne conserva l'origine.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Sapere quanto è probabile un dato è la stessa cosa che saperlo comprimere, e
  non per analogia: il numero di bit necessari per scriverlo con il codice
  migliore è $-\log_2$ della sua probabilità, a meno di un paio di bit su tutto
  il file. Per questo, nei modelli a verosimiglianza esatta, la qualità si
  misura in bit: su una figurina di CIFAR-10 un buon modello usa meno di 3 bit
  per numero, contro gli 8 di chi non sa niente.
- Quel numero, però, non dice se le immagini generate sono belle. I due giudizi
  possono divergere, come è stato mostrato nel 2016: un modello può avere una
  verosimiglianza ottima e produrre campioni mediocri.
- L'uso più ovvio, «se la probabilità è bassa allora è una cosa che non ho mai
  visto», non funziona come ci si aspetta. Modelli addestrati su fotografie di
  cani e camion danno una probabilità *più alta* alle fotografie di numeri
  civici, che non hanno mai visto. Una spiegazione plausibile è che quelle
  immagini siano più lisce, e per un modello «facile» vuol dire «probabile».
  «Quanto è probabile» e «l'ho già visto» sono due domande diverse.
- Se invece di comporre tanti passi grossi si lascia scorrere un movimento
  continuo, i vincoli sulla forma della macchina cadono, a patto che la corrente
  resti dolce: la macchina resta invertibile e conserva il numero di coordinate,
  ma ottenere la probabilità richiede molti calcoli. Un metodo con cui oggi si
  generano le immagini (il *flow matching*, quello di Stable Diffusion 3)
  rinuncia a calcolarla durante l'addestramento e conserva soltanto il
  movimento. È da qui che viene la parola «flusso».
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- $-\log_2 p(\mathbf{x})$ è la lunghezza di codice ottima, purché $p$ sia
  normalizzata (disuguaglianza di Kraft): verosimiglianza e compressione sono la
  stessa quantità. Per questo la metrica standard della famiglia sono i bit per
  dimensione, $-\log p(\mathbf{x}) / (D \ln 2)$, confrontabili solo a parità di
  dati, scala dei pixel e dequantizzazione. Su CIFAR-10 l'elenco storico va da
  $4{,}48$ (NICE) a $2{,}92$ (PixelCNN++), contro gli $8{,}00$ di una
  distribuzione uniforme; per un flusso il valore è un limite superiore: la
  densità è misurata su dati dequantizzati. Un modello addestrato su un limite
  variazionale fa anche meglio (VDM, $2{,}65$), perché per comprimere basta un
  limite (*bits-back*): l'esattezza serve quando si vuole la probabilità del
  singolo dato.
- In alta dimensione verosimiglianza e qualità dei campioni sono criteri in
  gran parte indipendenti {cite}`theis2016note`: il criterio va scelto in
  funzione dell'applicazione, e l'uno non si ricava dall'altro.
- Il riconoscimento dei dati fuori distribuzione (*out-of-distribution*, OOD)
  basato sulla densità fallisce {cite}`nalisnick2019do`: flussi, VAE e PixelCNN
  addestrati su CIFAR-10 assegnano a SVHN una log-densità più alta, e non
  viceversa. Secondo una lettura discussa, in alta dimensione la densità
  sarebbe dominata dalla complessità dell'input più che dall'appartenenza al
  supporto {cite}`serra2020input`. Inoltre in $\mathbb{R}^D$ l'insieme tipico
  (per una gaussiana standard, il guscio a distanza $\approx\sqrt{D}$
  dall'origine) non coincide con la regione ad alta densità, e la densità non è
  invariante per riparametrizzazioni invertibili {cite}`lelan2021perfect`. Un
  valore alto di $p_\theta$ non implica $\mathbf{x} \in \operatorname{supp}
  p_{\text{dati}}$.
- Nel limite continuo (*neural ODE* {cite}`chen2018neural`) la composizione di
  passi discreti diventa una ODE sul campo di velocità $\mathbf{v}_t$, e
  $\log\lvert\det\mathbf{J}\rvert$ si riduce a $\int_0^T \operatorname{tr}
  (\partial \mathbf{v}_t / \partial \mathbf{x}_t)\, \mathrm{d}t$. La traccia
  $\operatorname{tr}(\partial \mathbf{v}_t / \partial \mathbf{x}_t) =
  \nabla\!\cdot\!\mathbf{v}_t$ è la divergenza del campo, ed è la forma in cui
  la sezione su SDE e ODE scrive lo stesso integrale. La traccia esatta costa
  $\mathcal{O}(D^2)$; lo stimatore di Hutchinson, $\operatorname{tr}(\mathbf{A})
  = \mathbb{E}[\boldsymbol{\epsilon}^\top\mathbf{A}\boldsymbol{\epsilon}]$,
  usato da FFJORD {cite}`grathwohl2019ffjord`, ne riduce il costo a
  $\mathcal{O}(D)$ per una rete di costo $\mathcal{O}(D)$, e toglie i vincoli
  sull'architettura del campo. Restano l'invertibilità e la conservazione della
  dimensione, garantite se $\mathbf{v}_t$ è lipschitziano in $\mathbf{x}$; in
  cambio, la verosimiglianza richiede l'integrazione numerica.
- Il flow matching {cite}`lipman2023flow` rinuncia alla verosimiglianza in
  addestramento e stima direttamente il campo di velocità per regressione, su
  cammini prescritti; il flusso rettificato {cite}`liu2023rectified` sceglie
  cammini rettilinei, ed è la scelta di Stable Diffusion 3. La verosimiglianza
  resta calcolabile a posteriori risolvendo l'ODE e integrando la divergenza: la
  rinuncia riguarda l'addestramento, e la struttura resta.
```

`````

Ciò che accomuna questi modelli, dunque, è il costo della verosimiglianza
esatta. Quasi sempre la si ottiene imponendo vincoli su come la rete può essere
costruita, in forme diverse da un modello all'altro, dalla generazione un pezzo
alla volta ai determinanti facili dei flussi; i flussi continui se ne liberano
in gran parte, ma in cambio richiedono di integrare un'equazione differenziale.
Al costo ci si può anche sottrarre rinunciando a normalizzare: è la strada dei
{doc}`modelli a energia </ModelliEnergia/overview>`, che conservano soltanto il
confronto fra un dato e l'altro.
