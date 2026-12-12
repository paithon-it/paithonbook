---
titolo_ricerca: "Parallelismo distribuito: addestrare su più GPU"
descrizione: "Come si addestra un modello su più GPU: parallelismo dei dati,
  tensor e pipeline parallelism, ZeRO e FSDP, e come combinarli in un quadro
  d'insieme."
---
# Oltre una GPU: parallelismo distribuito

I modelli di cui leggiamo i nomi ogni settimana non vengono addestrati su una
sola GPU: ne servono centinaia, a volte migliaia, che lavorano tutte allo
stesso compito. Il modo in cui queste schede si dividono il lavoro spiega gran
parte di *come* si costruisce oggi l'intelligenza artificiale. Fra le schede si
possono dividere gli esempi (il parallelismo dati), le singole matrici del
modello (il *tensor parallelism*), i suoi strati (il *pipeline parallelism*)
oppure l'intero stato dell'addestramento (ZeRO e FSDP).

Per capire *perché* una scheda sola non basti, partiamo da un calcolo sulla
memoria. Un modello come GPT-3 ha 175 miliardi di parametri, cioè di numeri
appresi durante l'addestramento, che si chiamano anche pesi. Scritto in *mezza
precisione*, il formato numerico corto, ogni parametro occupa 2 byte invece
di 4. In tutto sono quindi $175 \cdot 10^9 \times 2 = 350$ miliardi di byte,
cioè 350 GB, e sono soltanto i pesi.

Durante l'addestramento, però, in memoria non ci sono soltanto i pesi. C'è
anche lo stato dell'ottimizzatore, cioè dell'algoritmo che a ogni passo decide
di quanto spostare ciascun peso. L'ottimizzatore più usato, **Adam**
{cite}`kingma2015adam`, non considera soltanto la correzione calcolata al passo
corrente, ma tiene conto anche di come quel peso si è spostato nei passi
recenti, come spiega la sezione sugli
{doc}`optimizer moderni </DeepLearning/ottimizzazione-regolarizzazione>`.
Questa storia recente va conservata per ogni singolo peso, per tutta la durata
dell'addestramento.

Inoltre le librerie per l'addestramento su larga scala lavorano a precisione
mista, cioè tengono due copie del modello: una nel formato corto, per i
calcoli, e una nel formato lungo, per gli aggiornamenti. Per ogni parametro la
memoria contiene queste quantità:

- i **pesi** in mezza precisione, 2 byte, cioè i valori che il modello usa nei
  calcoli;
- i **gradienti**, cioè le correzioni da applicare ai pesi, altri 2 byte;
- una copia dei pesi in precisione piena, 4 byte. Serve perché un numero nel
  formato corto ha poche cifre, e se gli si somma una correzione molto piccola
  non cambia affatto. Succede come quando si aggiunge un millimetro a una
  misura presa al metro: arrotondato, il risultato è uguale a prima, e la
  correzione va perduta invece di sommarsi alle successive;
- le due **statistiche** di Adam, 4 byte ciascuna e quindi 8 in tutto. La
  prima è la media delle correzioni recenti, che impedisce a un singolo esempio
  di spostare troppo il peso; la seconda misura quanto sono grandi quelle
  correzioni (è la media dei loro quadrati), e serve a fare passi corti dove il
  terreno è accidentato e passi lunghi dove è liscio.

Sommando le quattro voci, con le due statistiche contate separatamente, si
ottengono $2 + 2 + 4 + 4 + 4 = 16$ byte per parametro, e i 350 GB calcolati
prima sono soltanto il primo addendo. Per 175 miliardi di parametri il totale
è $175 \cdot 10^9 \times 16 = 2800$ miliardi di byte, cioè 2,8 terabyte.
L'insieme di queste quantità (pesi, gradienti, copia in precisione piena e
statistiche) si chiama **stato dell'addestramento**, e deve restare in memoria
dal primo esempio all'ultimo.

Una GPU da datacenter di fascia alta, come la H100, ha 80 GB di memoria.
Poiché $2800 / 80 = 35$, servirebbero trentacinque schede soltanto per
*contenere* lo stato dell'addestramento, prima ancora di considerare la
velocità.

Il secondo limite è il tempo. Per addestrare un modello servono circa sei
operazioni per ogni parametro e per ogni token elaborato: due nel passaggio in
avanti e quattro in quello all'indietro {cite}`kaplan2020scaling`. GPT-3 è
stato addestrato su 300 miliardi di token, per un totale di
$6 \cdot 175 \cdot 10^9 \cdot 300 \cdot 10^9 \approx 3{,}1 \cdot 10^{23}$
operazioni {cite}`brown2020language`. Una A100 in mezza precisione ne esegue
al più $312 \cdot 10^{12}$ al secondo; da sola, anche lavorando sempre alla
massima velocità, impiegherebbe quindi circa un miliardo di secondi, cioè più
di trent'anni.

Nessuna scheda, però, lavora sempre alla velocità massima, e il tempo reale è
più lungo di quello calcolato al picco. La frazione del picco che un
addestramento riesce effettivamente a usare si chiama **MFU** (*model FLOPs
utilization*) {cite}`chowdhery2023palm`. Nella versione più grande di Llama 3,
ad esempio (405 miliardi di parametri, addestrata su 8192 o 16384 schede
H100), la MFU è stata fra il 38% e il 43% {cite}`grattafiori2024llama3`. In
definitiva, alcuni modelli [non stanno in una GPU sola, né per la memoria né
per il tempo]{.pt-matita}.

La sezione {doc}`«Prestazioni e scala» </PyTorch/prestazioni>` ha già
presentato il **parallelismo dati**, la strategia più comune per usare più
schede. In PyTorch lo si attiva con una sola riga (`DistributedDataParallel`),
e in quella sezione era descritto con l'analogia degli insegnanti che si
dividono i compiti da correggere e poi fanno la media delle correzioni. Questa
strategia ha però un limite: ogni scheda deve contenere il modello intero, e
quando il modello è troppo grande per una GPU servono altri modi di dividere
il lavoro.


Per le altre strategie conta il modo in cui le schede sono collegate. Un
**nodo** è un singolo computer con le sue schede, di solito quattro o otto,
collegate fra loro da connessioni interne molto veloci. Un **cluster** è un
insieme di nodi collegati in rete, che lavorano allo stesso compito.

Fra due schede dello stesso nodo i dati viaggiano molto velocemente; fra due
nodi diversi devono invece passare per la rete, che è molto più lenta. Quasi
tutte le scelte del calcolo distribuito dipendono da questa differenza. Qui la
parola «rete» indica i cavi che collegano i computer, mentre le reti neurali
si chiamano «modelli».

## Ripasso: il parallelismo dati e il suo limite

Il parallelismo dati divide fra le GPU i *dati*, e non il modello. Ogni GPU
riceve una copia identica del modello e una parte diversa del mini-batch, e
calcola i propri gradienti; alla fine le GPU ne fanno la media. L'operazione
che calcola questa media si chiama **all-reduce**: ogni scheda mette in comune
i propri numeri, i numeri vengono sommati, e tutte le schede ricevono lo
stesso risultato. Dopo la media le repliche applicano lo stesso
aggiornamento, e restano quindi perfettamente uguali (primo pannello della
{numref}`fig-parallelismo-strategie`).

```{figure} ../figures/parallelismo-strategie.svg
:name: fig-parallelismo-strategie
:alt: "Tre pannelli affiancati. DATI: due GPU con lo stesso modello replicato ma fette di dati diverse (dati A e dati B), i gradienti mediati con un all-reduce. TENSOR: una singola matrice di pesi W tagliata a metà, colonna sinistra su GPU 0 e destra su GPU 1, i due risultati ricomposti con un all-gather. PIPELINE: GPU 0 tiene gli strati 1-2 e GPU 1 gli strati 3-4, i micro-batch scorrono come su una catena di montaggio."
:width: 100%

Tre modi di dividere il lavoro su più GPU. Dati: si replica il modello, si
spartiscono gli esempi, e alla fine i gradienti si mediano con un
*all-reduce*. Tensor: si taglia in due una singola matrice di pesi, e i due
risultati si rimettono insieme con un *all-gather*, la raccolta in cui ogni
scheda riceve i pezzi di tutte le altre. Pipeline: si mettono strati diversi
su GPU diverse.
```

Il punto delicato è calcolare questa media senza congestionare la rete. Il
modo più semplice è che tutte le GPU spediscano i gradienti a una sola, che li
somma e rispedisce il risultato; quella GPU, però, diventa un collo di
bottiglia, perché tutto il traffico passa da lei. La soluzione si chiama
**ring all-reduce**, cioè all-reduce ad anello, e la
{numref}`fig-anello-somma` mostra come funziona, in due giri attorno
all'anello.

```{figure} ../figures/anello-somma.svg
:name: fig-anello-somma
:alt: "Quattro schede disposte su un anello tratteggiato con le frecce che dicono il verso, ciascuna con la propria lista tagliata in quattro celle. Nel primo giro un pezzo per volta passa al vicino di destra e si somma al suo, e le celle si scuriscono via via che raccolgono i contributi; dopo tre passaggi ogni scheda ha una sola cella piena, e sono quattro celle diverse. Nel secondo giro quelle celle piene fanno il giro com'erano, e dopo altri tre passaggi tutte le celle di tutte le schede sono piene. In basso il conto: ogni scheda spedisce sei pezzi su quattro, cioè una volta e mezza la propria lista, e con più schede il conto cresce di poco, senza mai arrivare al doppio della lista."
:width: 88%

Quattro schede, ognuna con la propria lista tagliata in quattro pezzi. Al primo
giro ogni pezzo passa al vicino di destra e si somma al suo, finché ciascuna
scheda ne ha uno finito; al secondo, quei pezzi finiti fanno il giro com'erano,
e alla fine tutte hanno tutto. Nessuna ha spedito più di una volta e mezza la
propria lista, e nessuna ha fatto da imbuto.
```

`````{tab} Elementare

Otto persone siedono attorno a un tavolo, una per scheda, e ognuna ha davanti
la propria lista di numeri: sono le correzioni che ha ricavato dalla sua parte
di esempi, cioè i gradienti. Alla fine tutti devono avere in mano la somma
delle liste.

Il modo più ovvio è dettare tutte le liste a una sola persona, che le somma e
poi detta il risultato agli altri. Quella persona, però, diventa un imbuto:
più gente siede al tavolo, più numeri le arrivano, e intanto gli altri
aspettano il proprio turno per parlare.

L'all-reduce ad anello non mette nessuno al centro. Le persone si dispongono
in cerchio, e ciascuna divide la propria lista in tanti pezzetti quante sono le
persone. Poi parla soltanto con i due vicini: riceve un pezzetto da quello di
sinistra, lo somma al pezzetto corrispondente della propria lista e passa il
risultato a quello di destra.

Alla fine del primo giro ognuno ha completato un solo pezzo della somma. Si fa
allora un secondo giro, nello stesso verso, in cui non si somma più niente: i
pezzi già completi passano di mano in mano finché ciascuno li ha tutti. In
entrambi i giri ogni passaggio di mano è un invio di numeri da una scheda
all'altra.

Nessuno, però, è mai sovraccarico, e lo si verifica facilmente con un tavolo
di quattro persone. Ciascuno ha la lista divisa in quattro pezzetti e, nei due
giri, ne spedisce tre più tre: tre e non quattro, perché il pezzetto che alla
fine resta suo non lo spedisce a nessuno. In tutto spedisce sei quarti della
lista, cioè una volta e mezza la lista intera. Con otto persone ciascuno
spedisce sette ottavi più sette ottavi, cioè 1,75 volte la lista; con quaranta
spedisce trentanove pezzetti più trentanove, cioè 1,95 volte.

In generale, se il tavolo raddoppia, i pezzetti diventano grandi la metà e i
passaggi raddoppiano, e i due effetti quasi si compensano. In ogni giro
ciascuno spedisce poco meno della propria lista, e i giri sono due: [chiunque
sieda al tavolo spedisce poco meno di due volte la propria lista, e mai di
più]{.pt-matita}. Inoltre i pezzetti partono appena sono pronti, mentre si sta
ancora calcolando il resto della lista, e così il tempo dei passaggi si
nasconde dentro quello del calcolo. Per questo il parallelismo dati scala bene,
cioè resta efficiente anche con molte schede.

Il cerchio ha però due difetti. Il primo è la durata del giro: con quaranta
persone, nei due giri, i pezzetti cambiano di mano quasi ottanta volte di
seguito, e prima di ogni consegna c'è un attimo in cui chi consegna alza la
testa e cerca il vicino. Al tavolo da otto quell'attimo non si nota; con
quaranta persone conta più del tempo necessario a dettare i numeri, e allora
conviene sciogliere il cerchio. Le persone si dispongono ad albero: ognuna
riceve da due persone e passa a una sola, e i passaggi di mano diventano pochi
invece di ottanta.

Il secondo difetto è che il cerchio procede al ritmo del più lento. Se una
persona si alza per rispondere al telefono, il vicino che deve passarle un
pezzetto resta ad aspettare, e dietro di lui si ferma tutto il cerchio.

In questo caso la persona al centro torna utile. Resta un imbuto, ma un imbuto
che può fare a meno di aspettare: rifà la somma con le liste già arrivate, la
lista di chi è in ritardo entra nella somma successiva, e intanto gli altri
proseguono con una somma un po’ vecchia. Quando le persone lavorano a ritmi
molto diversi, o ogni tanto si alzano, si preferisce ancora questa soluzione.

Il limite del parallelismo dati, infine, sta nella parola «copia».
Oltre alla lista da sommare, ciascuno tiene davanti a sé una copia del manuale
intero con cui lavora, cioè del modello. Finché il manuale è un opuscolo non
ci sono problemi; quando diventa un elenco telefonico da mille pagine, non
entra più nella tasca di nessuno.

`````

`````{tab} Superiore

Consideriamo $K$ repliche. La libreria di operazioni *collettive* di NVIDIA,
**NCCL** (*NVIDIA Collective Communications Library*), sceglie fra più
algoritmi in base alla dimensione del messaggio e alla topologia dei
collegamenti. L'algoritmo classico è il ring all-reduce, in cui le GPU formano
un anello logico e ciascuna comunica soltanto con i suoi due vicini, in due
fasi: prima un *reduce-scatter*, al termine del quale ogni GPU possiede la somma
completa di una delle porzioni del gradiente, poi un *all-gather*, che
distribuisce a tutte le GPU le porzioni complete.

Nel modello a latenza e banda si indicano con $\alpha$ il costo fisso di ogni
messaggio, con $\beta$ la banda del collegamento e con $n$ il numero di byte
del gradiente. Il costo dell'anello è allora
$T_\text{ring} = 2(K-1)\,\alpha + 2\frac{K-1}{K}\,\frac{n}{\beta}$. Il
secondo termine è il tempo necessario a spedire il volume che ciascuna GPU
trasmette, pari a $2\frac{K-1}{K}$ volte il gradiente. Poiché qualunque
all-reduce deve far passare almeno altrettanti byte da almeno un nodo
{cite}`patarasuk2009bandwidth`, [l'anello è ottimale in banda per ogni
$K$]{.pt-matita}; al crescere di $K$ questo termine sale verso $2n/\beta$,
senza mai superarlo.

Il primo termine, la latenza, cresce invece linearmente con $K$. Per questo,
quando $K$ è grande, cioè con molti nodi, NCCL abbandona l'anello per schemi
ad albero (*double binary tree*), che la contengono senza sacrificare la
banda.

L'anello ha sostituito uno schema precedente, il **parameter server**
{cite}`li2014parameterserver`, e il confronto fra i due spiega perché si sia
affermato. Nel parameter server uno o più nodi dedicati custodiscono i pesi,
mentre tutti gli altri inviano loro i gradienti e ne ricevono i pesi
aggiornati.

Il parameter server è semplice e tollera bene i nodi lenti, perché nella
versione asincrona non si aspetta nessuno; per questo è ancora una scelta
sensata quando i nodi sono eterogenei o inaffidabili. Il traffico che
attraversa il gruppo dei server, però, cresce linearmente con $K$, e per
sostenerlo bisogna ingrandire anche quel gruppo, cioè dedicare al
coordinamento macchine che altrimenti calcolerebbero.

L'anello, invece, non ha un centro: nessun nodo riceve più traffico degli
altri, e il volume che ciascuna GPU spedisce resta sotto il doppio del
gradiente, qualunque sia il numero delle GPU (con $K$ cresce soltanto la
latenza). Per la stessa ragione, nei sistemi distribuiti, si preferisce un
protocollo fra pari a uno che passa per un coordinatore, ogni volta che il
coordinatore non è necessario.

In `DistributedDataParallel` l'all-reduce parte *durante* il `backward`, a
pacchetti (*bucket*), così che la comunicazione si sovrapponga al calcolo e
resti nascosta dietro di esso.

Il limite del parallelismo dati è strutturale, e non dipende
dall'implementazione: ogni replica deve contenere l’intero modello, con i suoi
gradienti e gli stati dell'ottimizzatore. Se tutto questo non entra nella
memoria di una singola GPU, il parallelismo dati non serve a nulla, e occorre
spezzare il modello invece di replicarlo.

`````

## Spezzare la matrice: il tensor parallelism

La prima idea è dividere fra le schede la parte più grande del modello, cioè
le sue matrici, come quelle della
{doc}`sezione sul GEMM <gemm-e-tensor-core>`. In ogni strato di un
Transformer, ad esempio, ce ne sono almeno sei: le tre che producono query,
key e value, quella che ricombina l'uscita dell'attenzione e le due del
piccolo perceptron multistrato che segue l'attenzione.

Nel **tensor parallelism** ogni GPU, invece di tenere una copia intera di
queste matrici, ne tiene soltanto una parte, e calcola la parte corrispondente
del risultato. È lo schema del secondo pannello della
{numref}`fig-parallelismo-strategie`, ed è l'idea alla base di
**Megatron-LM** {cite}`shoeybi2019megatron`, il sistema di NVIDIA per
addestrare i grandi modelli linguistici.

`````{tab} Elementare

Due contabili devono compilare un registro gigantesco. Ogni colonna del
registro ha i suoi coefficienti, e per riempirla si prendono le ricevute del
giorno, si moltiplica ciascuna per il coefficiente che la colonna le assegna e
si sommano i risultati. Dare a entrambi una copia dell'intero registro sarebbe
uno spreco; conviene invece strapparlo a metà nel senso della lunghezza, e dare
le prime colonne a un contabile e le ultime all'altro. Le ricevute sono le
stesse per tutti e due, e ognuno le ha tutte sotto gli occhi; così ciascuno
compila la sua metà delle colonne, e i due lavorano in parallelo.

Nessuno dei due ha mai in mano l'intero registro, e allo stesso modo due
schede riescono a eseguire uno strato che, intero, non entrerebbe in una
scheda sola.

Il verso in cui si strappa il registro, però, non si sceglie a caso. In uno
strato il lavoro si svolge su due fogli, uno dopo l'altro. Sul primo foglio si
compilano le colonne; poi a ogni casella si applica un ritocco, uno sconto,
che si calcola guardando soltanto quella casella; infine le caselle scontate
diventano le ricevute del secondo foglio, che ha le sue colonne da compilare.

Se il primo foglio è strappato nel senso della lunghezza, ciascuno applica lo
sconto alle proprie caselle senza chiedere niente all'altro. Il secondo foglio
si strappa invece nell'altro verso, per righe, così che ognuno lavori con le
ricevute che ha già. In questo modo i due si fermano a riunire i risultati una
volta sola, alla fine del secondo foglio.

Con il primo foglio strappato nel verso sbagliato, invece, ognuno avrebbe in
mano soltanto una parte di ogni casella, e lo sconto applicato a una parte
non è lo sconto applicato all'intera casella. I due dovrebbero allora riunire
le parti prima dello sconto e poi dividerle di nuovo: le soste diventerebbero
due invece di una, con gli stessi calcoli da fare.

Quella sosta, però, non avviene una volta sola. Il risultato di ogni coppia di
fogli serve per cominciare la coppia successiva, e quindi i due contabili
devono fermarsi, riunire i pezzi e ripartire ogni volta; in un modello le
coppie di fogli sono decine, due per strato. Nel frattempo nessuno dei due può
portarsi avanti con altro lavoro, perché ciò che deve scrivere dipende dal
foglio che sta arrivando.

Finché i due siedono allo stesso tavolo, passarsi un foglio non richiede quasi
tempo. Se lavorano in due edifici diversi, le soste continue diventano la
parte più lunga del lavoro. Per questo [strappare un registro in questo modo
conviene soltanto fra schede vicine, unite da un collegamento diretto
velocissimo]{.pt-matita}.

`````

`````{tab} Superiore

Sia $\mathbf{Y} = \mathbf{X}\mathbf{W}$ il prodotto su cui si basa ogni strato
lineare. Se la matrice dei pesi si divide per colonne,
$\mathbf{W} = [\,\mathbf{W}_1 \; \mathbf{W}_2\,]$, si ottiene
$\mathbf{Y} = [\,\mathbf{X}\mathbf{W}_1 \; \mathbf{X}\mathbf{W}_2\,]$: la GPU 0
calcola $\mathbf{X}\mathbf{W}_1$, la GPU 1 calcola $\mathbf{X}\mathbf{W}_2$, e
i due blocchi del risultato si concatenano. Megatron sfrutta questa
scomposizione nel blocco *feed-forward*
$\mathbf{Z} = \mathrm{GeLU}(\mathbf{X}\mathbf{A})\,\mathbf{B}$. La matrice
$\mathbf{A}$ viene divisa per colonne: la GeLU agisce elemento per elemento,
e ogni GPU può quindi applicarla alla propria parte senza consultare le
altre. La matrice $\mathbf{B}$ viene divisa invece per righe, così che

$$
\mathbf{Z} = \mathrm{GeLU}(\mathbf{X}\mathbf{A}_1)\,\mathbf{B}_1
           + \mathrm{GeLU}(\mathbf{X}\mathbf{A}_2)\,\mathbf{B}_2,
$$

dove $\mathbf{A}_i$ e $\mathbf{B}_i$ sono le porzioni assegnate alla $i$-esima
GPU.

In ogni blocco basta una sola collettiva (un all-reduce) nel passaggio in
avanti, per sommare i due addendi, e una nel passaggio all'indietro. Quella
all'indietro si trova all'ingresso del blocco, dove si sommano i gradienti
rispetto a $\mathbf{X}$ calcolati dalle due GPU. In totale, per ogni strato di
Transformer, contando anche l'attenzione, gli all-reduce sono quattro,
ciascuno sulle attivazioni, cioè su $b \cdot s \cdot d_{\text{model}}$ numeri,
dove $b$ è il numero di esempi, $s$ il numero di posizioni e
$d_{\text{model}}$ la larghezza del modello. Il traffico cresce quindi con il
batch e con la lunghezza del testo, e si ripete a ogni strato; quello del
parallelismo dati, invece, dipende soltanto dal numero di parametri, e avviene
una volta per passo.

Nell'attenzione multi-testa la divisione è ancora più naturale. Le proiezioni
di query, key e value si dividono per colonne, così che teste diverse stiano
su GPU diverse; la proiezione d'uscita si divide per righe, come $\mathbf{B}$,
e anche lì basta un solo all-reduce.

Lo svantaggio del tensor parallelism è la comunicazione. Le collettive sulle
*attivazioni* si ripetono a ogni blocco, sono sincrone e stanno sul cammino
critico: il calcolo non può proseguire finché non sono terminate, per cui non
si possono nascondere dietro di esso, come avviene invece per l'all-reduce dei
gradienti. Per questo [il tensor parallelism si usa di norma all'interno di un
singolo nodo]{.pt-matita}, dove le GPU sono collegate da NVLink a centinaia di
GB/s, e non fra nodi diversi.

`````

## Spezzare gli strati: il pipeline parallelism

Il tensor parallelism divide il modello *in larghezza*, all'interno di ogni
strato. Il **pipeline parallelism** lo divide invece *in profondità*,
assegnando strati diversi a GPU diverse: ad esempio, la GPU 0 tiene gli strati
1–8, la GPU 1 gli strati 9–16, e così via, come nel terzo pannello della
{numref}`fig-parallelismo-strategie`. È l'idea di **GPipe**
{cite}`huang2019gpipe`.

`````{tab} Elementare

Gli strati divisi fra le schede lavorano come una catena di montaggio. La
prima postazione monta il telaio, la seconda aggiunge il motore, la terza la
carrozzeria, la quarta vernicia e collauda. C'è però un problema evidente: se
in fabbrica entra una sola automobile, mentre la prima postazione lavora le
altre tre restano ferme, e quando l'auto arriva in fondo la prima è ferma da
tempo. Gli operai sono quattro, ma in ogni istante ne lavora uno solo.

Il rimedio è [mandare in fabbrica non un'auto sola, ma un flusso continuo di
auto]{.pt-matita}: appena la prima postazione ha finito il telaio di un'auto e
l'ha passato avanti, comincia subito quello dell'auto successiva. Dopo poco
tutte e quattro le postazioni lavorano insieme, ciascuna su un'auto diversa.
Nel modello le «auto» sono parti più piccole del mini-batch, dette
**micro-batch**, che scorrono una dopo l'altra lungo gli strati.

All'inizio, mentre le postazioni si riempiono, e alla fine, mentre si
svuotano, restano due sacche di tempo in cui una parte delle postazioni non
lavora. Questo tempo sprecato si chiama **bolla**, e si può misurare. Con
quattro postazioni e un'auto sola si perde il 75% del tempo; con trentadue
auto di seguito si scende sotto il 9%, perché ai trentadue tempi di lavoro se
ne aggiungono tre per riempire e svuotare la fila, e dei trentacinque tempi
totali ne vanno sprecati tre. Più micro-batch si mandano di seguito, più la
bolla si riduce.

Esiste anche un altro modo per ridurre la bolla: dividere il montaggio in otto
lavori più brevi e assegnare a ogni postazione due lavori non consecutivi
nella fila, ad esempio il primo e il quinto invece del primo e del secondo.
Ogni auto passa due volte da ogni postazione, ma ogni passaggio dura la metà;
la fila si riempie e si svuota quindi in metà tempo, e la bolla si dimezza. In
cambio le auto passano di mano il doppio delle volte.

Ridurre la bolla ha però due controindicazioni. La prima è che il lavoro da
fare è sempre lo stesso, quindi più auto vuol dire auto più piccole, e le auto
non si possono rimpicciolire all'infinito: sotto una certa dimensione ogni
postazione impiega più tempo a prepararsi che a lavorare. La seconda è che ogni
auto in viaggio lascia dietro di sé degli appunti da conservare, perché a fine
corsa la fila si ripercorre all'indietro. Questo ripasso è il passaggio con cui
il modello impara dai propri errori, e per farlo ciascuna postazione deve
rivedere il lavoro che ha fatto all'andata.

Quegli appunti si chiamano attivazioni. Conservarli tutti, per tutte le auto in
viaggio, riempirebbe il magazzino; per questo ogni postazione conserva, per
ciascuna auto, un solo appunto: com'era l'auto quando le è arrivata. Il resto
si butta, e al ritorno ogni postazione rifà da capo i propri calcoli per
ritrovare ciò che le serve. Rifare un calcolo allunga i tempi, mentre
conservarne il risultato occupa spazio, e quando a mancare è lo spazio si
sceglie di rifare il calcolo.

Fra una postazione e l'altra, infine, passa soltanto l'auto a metà montaggio,
e non il magazzino dei pezzi. È un carico piccolo, e per questo le postazioni
possono anche trovarsi in edifici diversi, collegati da una strada normale.

`````

`````{tab} Superiore

Gli strati sono suddivisi in $p$ **stadi**, uno per GPU, disposti in sequenza:
l'uscita di uno stadio è l'ingresso del successivo. Con un solo batch
l'utilizzo delle GPU è pessimo, perché in ogni istante lavora un solo stadio
su $p$. [GPipe divide allora ogni mini-batch in $m$ micro-batch, che entrano
nella pipeline uno dopo l'altro]{.pt-matita}. La frazione di tempo sprecata
nel riempimento e nello svuotamento della pipeline, detta **bolla**, vale

$$
\frac{p-1}{m+p-1},
$$

dove $p$ è il numero di stadi e $m$ il numero di micro-batch. La formula si
ottiene contando i tempi di stadio: con $p$ stadi il lavoro utile dura $m$
tempi, mentre la pipeline resta occupata per $m+p-1$ tempi, e la differenza
fra i due è la bolla. Ad esempio, con $p=4$ stadi e $m=1$ la bolla occupa i
tre quarti del tempo; con $m=32$ scende sotto il 9%.

La formula vale se gli stadi sono *bilanciati*, cioè se ciascuno impiega lo
stesso tempo, e se si trascura il tempo di passaggio da uno stadio all'altro.
L'articolo di GPipe, infatti, la presenta come ordine di grandezza, e sui
propri modelli attribuisce a uno sbilanciamento fra gli stadi lo scarto dalla
scalabilità ideale.

Gli autori danno anche una regola pratica, che però è un risultato
sperimentale e non una conseguenza della formula: con $m \ge 4p$, cioè con
almeno quattro micro-batch per stadio, trovano la bolla trascurabile, e
osservano che il merito è in parte del ricalcolo delle attivazioni, che si
può programmare in anticipo. La formula da sola, per $m = 4p$, dà il 16% con
quattro stadi, e sale verso il 20% allungando la pipeline: è quasi il doppio
del 9% visto prima, e al limite più del doppio. La regola va quindi intesa
come una misura fatta sul loro sistema.

Usare più micro-batch ha però degli svantaggi. Ciascun micro-batch è più
piccolo e sfrutta peggio la singola GPU, perché ogni lancio contiene meno
lavoro; inoltre, per ogni micro-batch in volo, vanno conservate le attivazioni
ai confini fra gli stadi. GPipe, invece, non conserva affatto le attivazioni
*interne* a uno stadio: le ricalcola nel `backward`, e abbassa così il picco
di memoria da «tutte le attivazioni di tutti gli strati» a «quelle di uno
stadio solo, per un micro-batch solo».

Il ricalcolo, però, non è un'invenzione di GPipe: l'articolo dichiara di
*supportarlo* e lo attribuisce al lavoro del 2016 sul costo di memoria
sublineare. Il contributo originale di GPipe sono i micro-batch; il ricalcolo
è il consueto *gradient checkpointing*, lo stesso scambio fra calcolo e
memoria della {doc}`sezione su FlashAttention <flash-attention>`.

Accanto allo schema di GPipe, i sistemi attuali usano lo schema 1F1B (un
`forward` e un `backward` alternati), nato con PipeDream e adottato da
Megatron. A parità di bolla, lo schema 1F1B tiene in volo $p$ micro-batch
invece di $m$, e deve quindi conservare le attivazioni di meno micro-batch.
Megatron-LM va oltre con lo schema *interleaved*
{cite}`narayanan2021efficient`, in cui ogni GPU tiene $v$ gruppi di strati non
contigui (con 16 strati e 4 GPU, se $v = 2$, la prima GPU tiene gli strati 1-2
e 9-10): la bolla si riduce di un fattore $v$, in cambio di una comunicazione
$v$ volte maggiore.

L'articolo di Megatron-LM misura la bolla rispetto al tempo utile, e la scrive
come $(p-1)/m$, che con lo schema interleaved diventa $(p-1)/(vm)$; la
frazione di GPipe, $(p-1)/(m+p-1)$, la misura invece rispetto al tempo totale.
Sono due misure della stessa bolla: la seconda vale $r/(1+r)$, con
$r = (p-1)/m$. Per la pipeline a quattro stadi con 32 micro-batch la prima
vale 9,4% e la seconda 8,6%.

Fra uno stadio e l'altro, infine, passano soltanto le attivazioni ai confini:
molti meno dati di quelli che scambia il tensor parallelism. Per questo il
pipeline parallelism funziona anche su collegamenti fra nodi più lenti
dell'NVLink.

`````

## Non replicare, spartire: ZeRO e FSDP

Il parallelismo dati ha un difetto: con otto GPU esistono otto copie identiche
di tutto, cioè otto volte l'intero stato dell'addestramento (i pesi, i
gradienti, la copia dei pesi in precisione piena e le due statistiche che
l'ottimizzatore conserva per ogni peso). È una grande quantità di memoria
usata soltanto per ripetere le stesse informazioni.

L'alternativa è spartire lo stato fra le GPU invece di replicarlo: ogni GPU
custodisce soltanto la propria parte e, quando le serve un pezzo che non ha,
lo riceve al momento dalla GPU che lo tiene.

Questa idea si incontra sotto due nomi, entrambi sigle inglesi. **ZeRO**
(*Zero Redundancy Optimizer*, «ottimizzatore senza copie ripetute»)
{cite}`rajbhandari2020zero` è la famiglia di tecniche di DeepSpeed, la
libreria di Microsoft per l'addestramento distribuito, ed elimina le copie
ripetute dello stato dell'addestramento, a cominciare dallo stato
dell'ottimizzatore. **FSDP** (*Fully Sharded Data Parallel*, «parallelismo
dati con tutto spartito») {cite}`zhao2023pytorchfsdp` è la versione di
PyTorch, ispirata a ZeRO ma progettata in modo diverso.

In inglese «spartire» si dice *shard*, e da qui viene il termine **sharding**,
che si incontra ovunque si parli di queste tecniche.

`````{tab} Elementare

Tornano gli insegnanti che si dividono i compiti da correggere, ciascuno con
il suo zaino. Nello zaino ognuno porta tre cose: la griglia di valutazione,
cioè le regole con cui si corregge; il foglio delle correzioni appena fatte; e
un quadernetto in cui annota com'è andata ogni domanda nelle ultime
settimane, e che serve a decidere quanta importanza dare alla correzione di
oggi. In fondo al quadernetto c'è poi una copia in bella della griglia,
scritta con tutte le cifre, su cui l'insegnante riporta anche i ritocchi più
piccoli.

Nel parallelismo dati ognuno teneva nello zaino una fotocopia *completa* di
tutte e tre le cose. È comodo, ma se la griglia è un tomo di mille pagine,
darne una copia intera a ciascun insegnante riempie gli zaini di carta
ripetuta.

[Allora si strappa, e si strappa in tre tempi]{.pt-matita}. Prima il
quadernetto: se gli insegnanti sono otto, ciascuno ne tiene un ottavo, e il
lavoro non ne risente, perché ognuno consulta quelle pagine soltanto per le
domande che gli spettano. Poi il foglio delle correzioni, con lo stesso
ragionamento. Questi due strappi non aggiungono nemmeno un viaggio fra
colleghi: i fogli che a fine turno giravano attorno al tavolo continuano a
girare allo stesso modo, e intanto lo zaino è già più leggero.

Il terzo strappo, quello della griglia, è l'unico che ha un costo, ma è anche
quello che serve davvero. La griglia si divide in otto fascicoli, uno per
insegnante. Quando arriva la domanda la cui regola sta a pagina 700,
l'insegnante che non ha quella pagina la chiede al collega che tiene il
fascicolo, se la fa fotocopiare *soltanto per quella correzione* e, appena ha
finito, butta la fotocopia. A questo punto i viaggi aumentano: prima, a ogni
turno, i fogli facevano due giri attorno al tavolo; ora i giri sono tre, cioè
una volta e mezza tanti.

In cambio, contando anche i due strappi precedenti, lo zaino pesa otto volte
meno di quello di partenza. I fascicoli, però, devono essere sottili: se per
una sola domanda ci si facesse fotocopiare mezzo tomo, lo zaino tornerebbe
a riempirsi e il vantaggio sparirebbe.

Il viaggio in più, comunque, quasi non si avverte, perché la richiesta si fa
in anticipo: mentre si corregge la domanda attuale si chiede già il fascicolo
della successiva, e la fotocopia arriva mentre la penna è ancora sul foglio.
La situazione cambia se il collega lavora in un altro edificio: in quel caso
chiedere in anticipo non basta a coprire la durata del viaggio, e finita la
correzione si resta ad aspettare la fotocopia.

In questo modo modelli enormi riescono a funzionare su GPU «normali»: nessuna
scheda tiene mai il modello intero, ma soltanto la propria parte, e raccoglie
i pezzi che le servono un attimo prima di usarli, per liberarli subito dopo.

`````

`````{tab} Superiore

[ZeRO elimina la ridondanza del parallelismo dati in tre stadi
cumulativi]{.pt-matita}: partiziona fra le GPU prima gli stati
dell'ottimizzatore (stadio 1), poi anche i gradienti (stadio 2) e infine anche
i parametri (stadio 3). Con «stati dell'ottimizzatore» ZeRO indica 12 dei 16
byte per parametro dell'addestramento a precisione mista, cioè le due
statistiche di Adam e la copia dei pesi in precisione piena.

Con $\Psi$ parametri e $K$ schede, la memoria occupata su ciascuna scheda
passa da $16\Psi$ a $4\Psi + 12\Psi/K$ nello stadio 1, a $2\Psi + 14\Psi/K$
nello stadio 2 e a $16\Psi/K$ nello stadio 3. Con $K = 8$, ad esempio, la
memoria si riduce rispettivamente di 2,9, 4,3 e 8 volte.

FSDP ottiene lo stesso risultato dello stadio 3, con un progetto rifatto per
PyTorch: gli autori scrivono di essersi ispirati a ZeRO, non di averlo
riprodotto, e le differenze riguardano le collettive scelte e il modo di
distribuire il lavoro. A regime ogni GPU detiene soltanto $1/K$ dei parametri
di ciascuna unità del modello. Prima di eseguire il `forward` di un'unità, un
**all-gather** ricostruisce temporaneamente i suoi pesi completi; subito dopo
l'uso la GPU li *ri-spartisce*, cioè scarta i pezzi che non le spettano, e
libera così la memoria. Nel `backward` avviene la stessa cosa per i gradienti,
che vengono ridistribuiti con un *reduce-scatter*.

Quanto al traffico, i primi due stadi non aggiungono comunicazione. Spartire
gli stati dell'ottimizzatore e i gradienti «incurs no additional
communication» rispetto al parallelismo dati puro, scrive l'articolo, a fronte
di un risparmio di memoria fino a otto volte. Quel «fino a» è importante,
perché il fattore cresce con il numero di schede e otto è il suo valore
limite: con $K=8$ i due stadi insieme dividono la memoria per poco più di
quattro.

Soltanto il terzo stadio, quello di FSDP, fa crescere il traffico fino a
$1{,}5\times$ quello del parallelismo dati, a condizione che le collettive
usino l'anello ottimale in banda. I passaggi, infatti, diventano tre invece di
due. L'all-reduce dei gradienti ne vale due (un reduce-scatter e un
all-gather), e qui si riduce al solo reduce-scatter, perché a ogni GPU serve
soltanto la parte di gradiente che le compete; in compenso i parametri vanno
raccolti con un all-gather nel `forward` e con un altro nel `backward`.
Nonostante questo traffico aggiuntivo, FSDP conviene quasi sempre, perché la
comunicazione si sovrappone al calcolo.

Nel codice FSDP somiglia molto a DDP: si lancia con `torchrun` e il ciclo di
addestramento resta lo stesso. L'ottimizzatore, però, va creato dopo aver
spartito il modello.

```{code-block} python
:class: pt-non-eseguibile

# SCHEMA per PyTorch 2.6 o successivo, dove fully_shard è pubblico (prototipo).
# Si lancia come DDP: torchrun --nproc_per_node=4 addestra.py
import os
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard

dist.init_process_group("nccl")
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)

# Invece di REPLICARE il modello (come DDP), FSDP ne SPARTISCE i parametri.
# L'unità di sharding è il singolo blocco Transformer: fully_shard su ogni
# blocco, poi sul modello intero. Applicato al solo modello, l'all-gather
# ricomporrebbe TUTTI i pesi insieme, vanificando il risparmio di memoria.
# (model.blocchi è la lista dei blocchi del tuo modello.)
for blocco in model.blocchi:
    fully_shard(blocco)
fully_shard(model)

# l'ottimizzatore si crea DOPO fully_shard: i parametri sono diventati
# DTensor, e uno creato prima aggiornerebbe tensori che non si usano più
optimizer = torch.optim.AdamW(model.parameters())

# il training loop resta quello di DDP: FSDP raduna (all-gather) i pesi di
# ogni blocco appena prima di usarlo, e li ri-spartisce subito dopo.
```

`````

## Il quadro d'insieme

Nella pratica queste strategie non sono alternative fra loro, ma si combinano.
La combinazione più nota ne usa tre insieme, cioè divide gli esempi, le
matrici e la sequenza degli strati. Sono tre divisioni lungo tre direzioni
diverse, come i tre assi di uno spazio, e per questo la combinazione ha preso
il nome di **3D parallelism**.

Non è però l'unica combinazione possibile, e i sistemi più recenti usano assi
diversi. Llama 3, ad esempio, ne usa quattro, perché aggiunge il *context
parallelism*, che divide fra le schede la lunghezza del testo
{cite}`grattafiori2024llama3`. DeepSeek-V3, invece, rinuncia al tensor
parallelism e combina il pipeline parallelism, il parallelismo sugli esperti e
il primo stadio di ZeRO {cite}`liu2024deepseekv3`.

[Ogni strategia si colloca dove il collegamento può sostenere il suo
traffico]{.pt-matita}. Il traffico si valuta guardando quanti byte si
trasmettono, quante volte per passo e se la comunicazione si può sovrapporre
al calcolo. Trasmettere dati e calcolare sono infatti due attività distinte, che
possono avvenire *insieme*. Una comunicazione che parte mentre le schede
stanno ancora calcolando, come l'all-reduce dei gradienti inviato a pacchetti,
rallenta poco l'addestramento; una che blocca il calcolo finché non è
terminata lo allunga di tutta la propria durata.

Da questi criteri dipende la collocazione di ciascuna strategia. Il tensor
parallelism resta all'interno di ogni nodo. A ogni strato, infatti, obbliga le
schede a riunire un risultato e ad aspettarsi a vicenda, e nessuna può
riempire quell'attesa con altro lavoro, perché il calcolo successivo dipende
da quel risultato. Serve quindi il collegamento più veloce disponibile, quello
interno al nodo, che si chiama **NVLink**.

Il pipeline parallelism divide gli strati fra gruppi di nodi, perché scambia
pochi dati. Il parallelismo dati si colloca fra i nodi, dove c'è la rete lenta,
perché gli basta una sola media a ogni passo, cioè a ogni mini-batch.

A queste strategie se ne aggiungono altre, più specialistiche. Il **sequence
parallelism** {cite}`korthikanti2023activation` opera all'interno del gruppo
del tensor parallelism. Alcune parti dello strato, come le normalizzazioni e
il *dropout*, non vengono divise dal taglio delle matrici, e quindi ogni
scheda le ripete identiche. Il sequence parallelism le divide lungo il testo,
un tratto per scheda: è possibile perché in queste parti ogni posizione si
calcola senza guardare le altre. Lo scopo è ridurre la memoria occupata dalle
attivazioni, cioè dai risultati intermedi che ogni strato produce e che vanno
conservati fino al passaggio all'indietro, quando il modello impara dai propri
errori.

Con lo stesso nome si indica anche un'altra tecnica, che divide il testo in
tutto il modello, attenzione compresa: è affine al context parallelism di
Llama 3, e l'articolo di Korthikanti e colleghi la distingue dalla propria.

L’**expert parallelism**, infine, riguarda i modelli {doc}`Mixture of Experts
</Transformers/mixture-of-experts>`, in cui il modello non è uno solo ma un
insieme di modelli specializzati, gli esperti, fra i quali un selettore smista
ogni parola in arrivo. In questo caso esperti diversi vengono assegnati a
schede diverse.

Dietro tutte queste tecniche c'è un problema di fondo, che la letteratura
chiama **memory wall**, il muro della memoria. Il nome è nato nel 1995 per
indicare il divario di velocità fra processori e memoria
{cite}`wulf1995hitting`, un fenomeno affine al muro della banda della
{doc}`sezione sulla memoria <gerarchia-memoria>`; oggi indica anche il
limite di capienza della memoria {cite}`gholami2024memorywall`, ed è questo il
senso che conta qui.

Fra il 2018 e il 2022, infatti, il numero di parametri dei grandi Transformer
è cresciuto di circa 410 volte ogni due anni, mentre la memoria di una singola
GPU è cresciuta di circa 2 volte. Per questo è diventato inevitabile
*spartire* lo stato, e non soltanto replicarlo, e FSDP è oggi il modo più
pratico per addestrare modelli grandi su un numero ragionevole di schede.

Fra le quattro strategie (dividere gli esempi, le matrici, gli strati o lo
stato), FSDP, l'ultima, si può usare già con due schede montate nello stesso
computer.

Su due schede il parallelismo dati si attiva molto facilmente, ma non risolve
il problema del modello che non entra in memoria, perché ogni scheda ne tiene
una copia intera. Dividere le matrici o gli strati risolve il problema, ma
richiede di modificare il codice con cui il modello è scritto.

FSDP, invece, spartisce lo stato senza riscrivere il modello: bastano poche
righe di codice attorno al modello esistente. Funziona finché la parte di
stato che spetta a ogni scheda (i 16 byte per parametro dell'addestramento a
precisione mista, divisi per il numero di schede), insieme alle attivazioni,
entra nella memoria della scheda. Se hai un modello che non entra in una
scheda sola, comincia da FSDP.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Alcuni modelli non stanno in una GPU sola. Per un modello da 175 miliardi di
  parametri, conservare durante l'addestramento i pesi, le correzioni e i dati
  di servizio dell'ottimizzatore richiede qualche migliaio di gigabyte, mentre
  una singola scheda ne ha qualche decina; e su una scheda sola i calcoli
  richiederebbero più di trent'anni. Per questo il lavoro si divide fra più
  schede.
- Il parallelismo dati (già visto nella sezione «Prestazioni e scala») dà a
  ogni scheda una copia del modello e una parte diversa degli esempi. Le
  schede fanno poi la media delle correzioni parlando soltanto con il vicino,
  in due giri attorno al tavolo (uno per completare i pezzi della somma, uno
  per distribuirli), così che nessuna faccia da imbuto. Il limite sta nella
  parola «copia»: ogni scheda deve tenere in tasca l'elenco telefonico intero.
- Dividere le matrici nel senso della lunghezza (in inglese *tensor
  parallelism*, perché una traduzione italiana non si è mai affermata)
  {cite}`shoeybi2019megatron` corrisponde al registro strappato a metà: ogni
  scheda tiene metà della tabella di numeri, calcola la sua parte e poi
  scambia i risultati parziali con le altre. Le schede però devono comunicare
  a ogni strato e aspettarsi a vicenda, e quindi questa divisione conviene
  soltanto fra schede vicine, unite da un collegamento velocissimo.
- Assegnare strati diversi a schede diverse (in inglese *pipeline
  parallelism*) {cite}`huang2019gpipe` corrisponde alla catena di montaggio,
  in cui parti più piccole del mini-batch, i micro-batch, scorrono una dopo
  l'altra. Il tempo in cui le postazioni si riempiono e si svuotano è
  sprecato, si chiama bolla, e si riduce mandando più micro-batch di seguito.
- Spartire invece di fotocopiare {cite}`rajbhandari2020zero`
  {cite}`zhao2023pytorchfsdp`: il tomo si strappa in fascicoli, uno per
  scheda, e il pezzo che manca si chiede al collega che lo tiene un attimo
  prima di usarlo, per poi buttare la fotocopia. Con il terzo strappo, quello
  di FSDP, nessuna scheda tiene il modello intero, ma soltanto la propria
  parte: è così che oggi si addestrano i modelli grandi, finché la parte di
  ciascuna scheda entra nella sua memoria. I due nomi che si incontrano sono
  sigle inglesi: ZeRO sta per «ottimizzatore senza copie ripetute», FSDP per
  «parallelismo dati con tutto spartito», ed è la versione di PyTorch di
  un'idea nata con ZeRO.
- Nella realtà le strategie si combinano, in modo diverso da un sistema
  all'altro: la combinazione più nota usa insieme dati, tensor e pipeline, e a
  queste si aggiungono le varianti che dividono la lunghezza del testo o i
  diversi «esperti» di un modello. La ragione di fondo è che i modelli
  crescono molto più in fretta della memoria che si riesce a montare su una
  scheda, e per questo spartire è diventato inevitabile.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Alcuni modelli non stanno in una GPU sola: lo stato dell'addestramento
  (pesi, gradienti e stati di Adam) di un modello da 175 miliardi di parametri
  è dell'ordine dei terabyte, contro le decine di GB di una GPU; il calcolo,
  circa 6 FLOP per parametro e per token, ammonta a $3{,}1 \cdot 10^{23}$ FLOP
  per GPT-3, cioè oltre trent'anni su una A100 al picco. Un addestramento
  distribuito si valuta con la MFU, la frazione del picco effettivamente usata
  (38-43% per Llama 3 405B). Da qui la necessità del parallelismo su più
  schede.
- Il parallelismo dati (già visto nella sezione «Prestazioni e scala»)
  replica il modello e calcola la media dei gradienti con un all-reduce,
  tramite NCCL; lo schema classico è l'anello (*ring*), ottimale in banda. Il
  suo limite è che ogni GPU deve contenere il modello *intero*, con i suoi
  gradienti e gli stati dell'ottimizzatore.
- Il tensor parallelism {cite}`shoeybi2019megatron` divide fra le GPU le
  singole matrici di pesi (Megatron-LM) e ricompone il risultato con una
  collettiva. Le collettive sono frequenti e stanno sul cammino critico, e per
  questo il tensor parallelism si usa all'interno di un nodo (NVLink).
- Il pipeline parallelism {cite}`huang2019gpipe` assegna strati diversi a GPU
  diverse e fa scorrere i micro-batch come in una catena di montaggio. A stadi
  bilanciati la bolla vale $\frac{p-1}{m+p-1}$, e la regola pratica
  $m \ge 4p$ è una misura degli autori, non una conseguenza della formula (che
  per $m = 4p$ dà il 16%). Lo schema *interleaved* di Megatron-LM divide la
  bolla per $v$, in cambio di una comunicazione $v$ volte maggiore
  {cite}`narayanan2021efficient`. GPipe conserva le attivazioni ai *confini*
  fra gli stadi e ricalcola quelle interne: è lo stesso scambio fra calcolo e
  memoria di FlashAttention e del *gradient checkpointing*.
- ZeRO, di DeepSpeed {cite}`rajbhandari2020zero`, e FSDP, di PyTorch, ispirato
  a ZeRO ma progettato in modo diverso {cite}`zhao2023pytorchfsdp`, non
  replicano ma spartiscono parametri, gradienti e stati dell'ottimizzatore, e
  li ricompongono al momento (all-gather) solo quando servono: sono la via
  pratica per i modelli grandi. I primi due stadi non aggiungono
  comunicazione; soltanto il terzo, quello di FSDP, la fa crescere fino a
  $1{,}5\times$, con le collettive ad anello. In PyTorch si usa `fully_shard`
  (FSDP2, pubblico dalla versione 2.6).
- Nella realtà le strategie si combinano: il 3D parallelism (dati × tensor ×
  pipeline) è una delle combinazioni possibili, Llama 3 usa quattro dimensioni
  aggiungendo il context parallelism, DeepSeek-V3 fa a meno del tensor
  parallelism; a queste si aggiungono il sequence e l'expert parallelism. Il
  memory wall, qui nel senso della capienza (parametri dei grandi Transformer
  ×410 ogni due anni, memoria per GPU ×2), è la ragione per cui lo sharding
  conta.
```
`````

Un modello che non entrerebbe in nessuna scheda si può quindi distribuire su
mille schede, e il tempo di addestramento si riduce di conseguenza. I più di
trent'anni che GPT-3 avrebbe richiesto a una scheda sola, sempre alla velocità
massima, diventano circa un mese su mille A100 usate al 40% del picco: divisi
per mille fanno una dozzina di giorni, e a quella frazione del picco il tempo
diventa due volte e mezzo più lungo. In tutti questi schemi è la macchina ad
adattarsi al modello. Il {doc}`capitolo sull'efficienza </Efficienza/overview>`
rovescia la domanda: quanto si può ridurre il modello, perché serva meno
macchina?
