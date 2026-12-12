---
titolo_ricerca: "Architettura GPU: SM, thread, warp e occupancy"
descrizione: "Come è fatta una GPU e come esegue il codice: latenza e
  throughput, Streaming Multiprocessor, griglie, blocchi, warp, SIMT e
  occupancy."
---
# Dentro la GPU: come è fatta e come esegue

Nel 1999 NVIDIA mise in commercio la GeForce 256 e la presentò come «la prima
GPU al mondo»; da allora questi chip si chiamano **Graphics Processing Unit**
(unità di elaborazione grafica). Il loro compito era disegnare i mondi dei
videogiochi: spostare milioni di punti e colorare milioni di pixel, sessanta
volte al secondo.

Se un personaggio del gioco gira la testa, ad esempio, ogni punto della sua
sagoma va spostato nella posizione in cui lo porta la rotazione: il calcolo è
lo stesso per centinaia di migliaia di punti, e ciascun punto è indipendente
dagli altri. Nessuno di questi calcoli è difficile, ma sono tantissimi.

Da questo tipo di lavoro nasce una scelta di progetto opposta a quella delle
CPU. Una CPU è fatta per completare in fretta *un* programma, cioè per eseguire
il più rapidamente possibile un'unica sequenza di istruzioni, e per questo ha
pochi core, ma complessi. I progettisti delle GPU, invece, misero sul chip
migliaia di unità di calcolo, ciascuna lenta e limitata, tutte attive nello
stesso istante.

La sezione {doc}`«Prestazioni e scala» </PyTorch/prestazioni>` descriveva la
GPU come una squadra di operai semplici. Vediamo ora com'è fatta al suo
interno e come esegue il codice. Poiché ogni singola unità è lenta, la
velocità complessiva dipende da come le unità sono organizzate in gruppi, e da
come il lavoro di un gruppo riempie i tempi morti degli altri.

## Due filosofie: latenza e throughput

CPU e GPU affrontano lo stesso problema di fondo (eseguire istruzioni sui
dati), ma partono da due domande diverse. La CPU si chiede: «come faccio a
finire *questo* compito il prima possibile?». La GPU si chiede: «come faccio a
finire *il maggior numero* di compiti per unità di tempo?».

Ciascuna domanda corrisponde a una grandezza con un nome preciso. La prima
riguarda
la **latenza** (*latency*), cioè il tempo che si attende perché un singolo
compito sia completato; la seconda il **throughput**, cioè il numero di
compiti completati nell'unità di tempo, ad esempio in un'ora. Spesso
migliorare l'una vuol dire peggiorare l'altro.

`````{tab} Elementare

Una lepre e un formicaio devono consegnare dei pacchi. La lepre è velocissima:
prende un pacco, corre a consegnarlo, torna indietro e ne prende un altro. Se
hai *un* solo pacco urgente, nessuno lo consegna prima di lei. Con diecimila
pacchi, però, una lepre sola che corre avanti e indietro non basta più.

Il formicaio funziona al contrario: ogni formica è lenta, ma le formiche sono
migliaia e partono tutte insieme. Il primo pacco arriva un po’ più tardi che
con la lepre, perché nessuna formica è veloce, ma insieme al primo arrivano
anche gli altri: diecimila pacchi, più o meno nello stesso momento. La lepre
ha quindi la latenza più bassa (il singolo pacco arriva prestissimo), mentre
il formicaio ha il throughput più alto (nell'arco della giornata consegna
molti più pacchi).

Perché allora non usare diecimila lepri? Perché una lepre occupa molto spazio:
ha bisogno di gambe lunghe, della memoria di tutte le scorciatoie e di una
borsa di attrezzi per quando la strada è chiusa. Una formica non ha niente di
tutto ciò, e così nello stesso formicaio ne stanno migliaia. [Lo spazio
disponibile è sempre lo stesso, e lo si può occupare in due modi: con poche
lepri ben attrezzate, oppure con una folla di formiche operaie senza attrezzi,
capaci di un solo lavoro]{.pt-matita}.

Il formicaio ha anche un secondo vantaggio, che si vede solo quando qualcosa
va storto. Una formica che trova una pozzanghera si ferma ad aspettare che
l'acqua scoli, ma le altre non la aspettano: la superano, la fila continua, e
a sera i pacchi consegnati sono più o meno gli stessi. Il tempo perso da quella
formica resta perso, ma sul totale della giornata non si nota.

La lepre, davanti alla stessa pozzanghera, tira fuori i suoi attrezzi e prova
a passare comunque; se non ci riesce, la consegna si ferma, perché la lepre è
una sola.

La CPU è la lepre: poche unità potentissime, pensate per finire in fretta
il singolo compito. La GPU è il formicaio: tante unità lente, pensate per
eseguire moltissimi compiti tutti insieme. Per aprire un file o rispondere a
un clic serve la lepre; per i centoventotto milioni di calcoli tutti uguali di
un solo strato di una rete serve il formicaio.

`````

`````{tab} Superiore

Una CPU è progettata per ridurre la latenza (*latency-oriented*). Ha pochi
core, ma complessi: grandi cache tengono i dati vicini al core, mentre la
predizione dei salti e l'esecuzione fuori ordine fanno sì che un singolo
flusso di istruzioni non si arresti mai. Il numero di core va da qualche unità
fino a qualche centinaio nei processori per server, e ciascun core dispone di
unità vettoriali SIMD fino a 512 bit. Gran parte del silicio è dedicata alla
logica di controllo e alla memoria, anziché alle unità di calcolo.

Una GPU è progettata per massimizzare il throughput (*throughput-oriented*), e
rovescia questa proporzione: [dedica alle ALU (le unità aritmetiche, i «CUDA
core») più silicio che alla logica di controllo e alle cache]{.pt-matita}. Il
singolo thread è lento e non dispone di meccanismi per nascondere le proprie
attese; la GPU nasconde la latenza in un altro modo, di natura statistica.
Mantiene *moltissimi* thread pronti e, quando uno si arresta in attesa di un
dato dalla memoria, ne manda in esecuzione un altro. Non accorcia, quindi,
l'attesa del singolo thread, ma la *copre* con il lavoro degli altri.

Questa scelta è vantaggiosa solo se il problema offre parallelismo in
abbondanza, come accade nelle reti neurali. Ad esempio, il prodotto di due
matrici di forma $(M,K)$ e $(K,N)$ richiede circa $2MNK$ operazioni, raggruppate
in $MN$ prodotti scalari indipendenti l'uno dall'altro. All'interno di ciascun
prodotto scalare, invece, le $K$ somme formano una catena di operazioni
dipendenti, la cui profondità si riduce a $\log_2 K$ solo se si somma ad
albero.

`````

## Lo Streaming Multiprocessor: le unità in cui la GPU è divisa

Vista da lontano, una GPU sembra un blocco unico. Osservata da vicino, è un
insieme di unità quasi indipendenti, gli **Streaming Multiprocessor** (SM),
ciascuna delle quali esegue da sé una parte del lavoro. Una GPU
moderna ha da qualche decina a oltre un centinaio di SM, e [la sua potenza
cresce soprattutto con il numero di SM]{.pt-matita}.

Prima di descrivere l'interno di uno SM bisogna distinguere due oggetti che si
confondono facilmente, le ALU e i thread. Le **ALU** (le unità
aritmetiche) sono i circuiti che eseguono materialmente una moltiplicazione o
una somma: sono realizzate nel silicio, e il loro numero è fisso (migliaia per
chip).

Un **thread**, invece, è un *compito*, ad esempio «occupati tu del numero in
posizione 4173». La parola inglese significa «filo», nel senso del filo di un
discorso, una sequenza da seguire, e non di un oggetto che si possa
toccare. Una GPU ha migliaia di ALU e tiene in carico centinaia di migliaia di
thread, cioè qualche decina di compiti per ogni ALU, e questa eccedenza di
compiti permette di tenere la macchina sempre occupata.

La parola thread, però, è già comparsa con un altro significato. Nelle
{doc}`basi di Python </Python/basi>` i thread erano i cuochi che si contendono
un solo coltello: pochi, ciascuno con la propria sequenza di istruzioni, e per
i calcoli scritti in Python non servivano a niente. Sulla GPU i thread sono
centinaia di migliaia, ricevono le istruzioni a gruppi di trentadue e non fanno
altro che calcolare: con i thread di Python hanno in comune soltanto il nome.

Ogni SM è una piccola macchina completa, e contiene:

- le ALU, che NVIDIA chiama «CUDA core» anche se non sono core completi come
  quelli di una CPU, ma soltanto i circuiti in cui avviene il calcolo; sulle
  schede recenti, accanto alle ALU, ci sono anche i tensor core, unità
  progettate apposta per moltiplicare fra loro due piccole matrici, a cui è
  dedicata la {doc}`sezione sul GEMM <gemm-e-tensor-core>`;
- uno o più **warp scheduler**, che a ogni ciclo scelgono quale gruppo di 32
  thread far avanzare (il gruppo si chiama *warp*, e il modello SIMT spiega
  perché i thread avanzano a gruppi);
- un grande **register file**, cioè la memoria più veloce dello SM, in cui ogni
  thread conserva i numeri su cui sta lavorando in quel momento (in inglese
  *file* indica anche lo schedario, e non soltanto il documento);
- la shared memory, una memoria di lavoro gestita direttamente da chi scrive il
  programma e condivisa dai thread di uno stesso *blocco*, il gruppo in cui
  CUDA li organizza; la {doc}`sezione sulla memoria <gerarchia-memoria>` la
  tratta per esteso, perché è decisiva per le prestazioni.

Per farsi un'idea delle proporzioni bastano gli ordini di grandezza, perché il
numero esatto dipende dal modello e cambia a ogni generazione. Ogni SM contiene
da sessantaquattro a centoventotto ALU in virgola mobile a 32 bit, e
moltiplicando per il numero di SM si arriva, sull'intero chip, a migliaia o
decine di migliaia di ALU.

Da questi numeri si ricava il **picco di calcolo** riportato nelle schede
tecniche: il massimo numero di operazioni che la GPU può eseguire in un
secondo. Il picco si ottiene moltiplicando il numero di SM per le unità di
moltiplicazione-e-somma che ciascuno contiene, per due e per la frequenza di
clock. Il fattore due c'è perché ogni unità esegue a ogni ciclo una
moltiplicazione e una somma, la cosiddetta FMA (*fused multiply-add*). In
simboli, $P_\text{picco} = n_\text{SM} \cdot n_\text{FMA} \cdot 2 \cdot f$,
dove $n_\text{SM}$ è il numero di SM, $n_\text{FMA}$ il numero di unità di
moltiplicazione-e-somma per SM e $f$ la frequenza.

Ad esempio, una NVIDIA A100 (una scheda per datacenter del 2020) ha 108 SM,
ciascuno con 64 unità di moltiplicazione-e-somma. Con la sua frequenza di
clock si ottengono
$108 \cdot 64 \cdot 2 \cdot 1{,}41 \cdot 10^9 \approx 19{,}5 \cdot 10^{12}$
operazioni al secondo sui numeri `float32` (quelli da quattro byte), cioè
quasi ventimila miliardi. È l'ordine di grandezza richiesto dalle
moltiplicazioni fra matrici che compongono una rete neurale.

Le operazioni contate dal picco sono operazioni in virgola mobile, cioè sui
numeri con la virgola, quelli con cui lavora una rete neurale. In inglese si
chiamano *floating-point operations*, e da qui viene la sigla **FLOP**. Un FLOP
è *una* operazione elementare, una moltiplicazione o una somma; il numero di
operazioni eseguite in un secondo si scrive FLOP/s. Le due grandezze non vanno
confuse, così come non si confondono i chilometri con i chilometri all'ora.

## La gerarchia dei thread: griglia, blocchi, warp

Con centinaia di migliaia di thread il problema principale diventa
organizzativo: come si indica a ciascuno *che cosa* deve fare, senza scrivere
centinaia di migliaia di istruzioni diverse? La risposta di CUDA è organizzare
i thread su tre livelli {cite}`nickolls2008scalable`. Tutti i thread lanciati
insieme formano la **griglia** (*grid*), la griglia è divisa in **blocchi**
(*block*), e ogni blocco è composto da thread. La
{numref}`fig-gpu-esecuzione` mostra i livelli uno dopo l'altro.

`````{tab} Elementare

In una città si fa il censimento, e bisogna bussare a tutte le porte. Il
thread è il singolo rilevatore, che si occupa di *una* casa. Per lavorare con
ordine, i rilevatori sono organizzati in squadre, che corrispondono ai
blocchi: i rilevatori di una squadra lavorano nello stesso quartiere, si
scambiano informazioni e si coordinano fra loro. Tutte le squadre insieme
formano l’operazione cittadina, che copre l'intera città e corrisponde alla
griglia. Il capo del censimento non dà ordini a ogni singolo rilevatore: dice
«voglio una griglia di 100 squadre da 256 rilevatori l'una», e lascia che il
resto si organizzi da sé.

Le squadre, però, non scelgono dove stabilirsi: qualcuno assegna ciascuna a un
ufficio di zona, e gli uffici di zona sono gli Streaming Multiprocessor. Una
squadra resta nel suo ufficio fino alla fine della rilevazione, perché lì
tiene le sue carte e lì i rilevatori si riuniscono per confrontarle.

Il numero di uffici è fisso, e ognuno può ospitare soltanto qualche squadra
alla volta. Se ad esempio gli uffici sono venti e le squadre cento, cominciano
a lavorare le squadre che trovano posto, e le altre aspettano che un ufficio
si liberi. Il capo non ha bisogno di sapere quanti uffici ci sono, perché [lo
stesso ordine («100 squadre da 256») funziona in un paese con due uffici e in
una metropoli che ne ha centoventi]{.pt-matita}: cambia il tempo necessario a
finire, non il piano.

Sulle schede più recenti esiste un livello in più, facoltativo, fra la squadra
e l'operazione intera: alcune squadre sono assegnate di proposito a uffici
confinanti, e così possono consultare le carte l'una dell'altra, cosa
impossibile con un ufficio dall'altra parte della città.

C'è poi un dettaglio che dipende dall'hardware: dentro ogni squadra i
rilevatori marciano in plotoni da 32, i warp, e tutti i rilevatori di un
plotone ricevono l'ordine nello stesso istante. Una squadra da 256 rilevatori
è quindi formata da otto plotoni. Per questo la dimensione di una squadra si
sceglie multipla di 32, altrimenti l'ultimo plotone parte mezzo vuoto.
Ricordati quel 32, perché è l'unità con cui la GPU fa avanzare tutto il
lavoro.

`````

`````{tab} Superiore

Il modello di programmazione CUDA prevede tre livelli:

- thread: l'unità elementare, che esegue il *kernel* (il programma che la GPU
  manda in esecuzione) su una porzione dei dati;
- block (o *CTA*, Cooperative Thread Array): un gruppo di thread che
  condividono la shared memory dello SM e possono sincronizzarsi tra loro;
- grid: l'insieme di tutti i blocchi lanciati per un kernel.

A partire dalle GPU **Hopper** (compute capability 9.0) esiste fra griglia e
blocco un quarto livello, facoltativo: il **thread block cluster**. È un
piccolo gruppo di blocchi di cui l'hardware garantisce la residenza su SM
vicini, e ciascun blocco del gruppo può leggere e scrivere la shared memory
degli altri (*distributed shared memory*).

Il programmatore stabilisce forma e dimensione della griglia e dei blocchi al
momento del lancio; l'hardware assegna ciascun blocco a uno SM, dove il blocco
resta fino al termine dell'esecuzione. Uno SM può ospitare più blocchi
contemporaneamente, se le risorse (registri, shared memory) bastano; i blocchi
che non trovano posto restano in coda e partono quando uno SM si libera. Ne
segue che un programma CUDA è scalabile in modo trasparente: [lo stesso codice
gira su una GPU con 20 SM o con 120 senza cambiarne una riga, perché gli
stessi blocchi si distribuiscono su più o meno SM]{.pt-matita}.

Sotto il blocco esiste un ulteriore livello, che il programmatore non
specifica ma di cui deve tenere conto: l'hardware esegue i thread di un blocco
in warp da 32. Un blocco da 256 thread, ad esempio, è composto fisicamente da
8 warp. Il warp è l'unità di *schedulazione* (*scheduling*): il warp scheduler
non fa avanzare un thread alla volta, ma un warp intero.

`````

```{figure} ../figures/gpu-gerarchia-esecuzione.svg
:name: fig-gpu-esecuzione
:alt: "In alto la scomposizione logica da sinistra a destra; una griglia (grid) di blocchi, un blocco (CTA) fatto di più warp, un warp di 32 thread, il singolo thread che elabora un dato. In basso l'hardware: una GPU come insieme di Streaming Multiprocessor; una freccia tratteggiata collega un blocco a uno SM, a indicare che l'hardware assegna ogni blocco a uno SM che lo esegue a warp di 32 thread."
:width: 100%

I livelli dell'esecuzione, dalla griglia al singolo thread. In alto, come li
vede chi scrive il programma: una griglia di blocchi (NVIDIA chiama il blocco
anche CTA, ed è la sigla che compare nel disegno), ogni blocco composto da
warp e ogni warp da 32 thread, ciascuno sul proprio dato. In basso, come li
esegue la macchina: ogni blocco viene assegnato a uno degli Streaming
Multiprocessor, che lo esegue a warp di 32 thread.
```

## SIMT: stessa istruzione, dati diversi

Perché i thread avanzano a gruppi, e non ciascuno per conto proprio? Perché un
chip, oltre alle unità che *calcolano*, contiene la **logica di controllo**,
che a ogni passo preleva l'istruzione successiva, la decodifica e indica alle
unità di calcolo che cosa devono fare. Una logica di controllo per ogni thread
occuperebbe tanto spazio quanto le unità di calcolo.

La superficie di silicio è limitata, e ogni millimetro occupato dalla logica di
controllo è un millimetro sottratto al calcolo. Se 32 thread condividono una
sola logica di controllo, invece di averne una ciascuno, si libera spazio per
altre unità di calcolo, e un chip delle stesse dimensioni, con più unità di
calcolo, esegue più operazioni al secondo. La condivisione ha una conseguenza:
tutti e 32 i thread ricevono la stessa istruzione nello stesso momento e la
eseguono insieme, ognuno sul proprio dato. NVIDIA chiama questo modello
**SIMT** (*Single Instruction, Multiple Threads*), cioè un'istruzione sola per
molti thread.

Il gruppo di thread che condividono la logica di controllo si chiama **warp**.
Il numero 32 non ha una ragione profonda: è la scelta di chi ha progettato
queste GPU, e AMD, l'altro grande produttore, nelle proprie GPU ha usato a
lungo gruppi da 64. NVIDIA però non cambia questa scelta da vent'anni, e gran
parte del codice esistente è tarata su di essa: per questo va trattata come una
costante dell'hardware, anche se è arbitraria.

`````{tab} Elementare

Un sergente comanda un plotone di trentadue soldati con un ordine solo: quando
grida «un passo avanti!», tutti e trentadue lo eseguono insieme, ciascuno
sul proprio pezzo di strada. Questo modo di comandare è efficientissimo,
finché tutti devono fare lo stesso passo.

Il problema nasce a un bivio. Ogni programma contiene istruzioni della forma
«*se* è vero questo fai una cosa, *altrimenti* fanne un'altra», che gli fanno
prendere strade diverse a seconda dei dati; senza di esse un programma non
saprebbe fare niente di interessante.

Al bivio arriva l'ordine «se il tuo numero è pari vai a destra, se è dispari
vai a sinistra». Il sergente può gridare un solo ordine alla volta, e ogni
ordine vale soltanto per i soldati che nomina. Così fa marciare a destra i
pari, mentre i dispari stanno fermi ad aspettare; poi fa marciare a sinistra i
dispari, mentre i pari aspettano.

I due gruppi hanno percorso strade diverse, ma uno dopo l'altro invece che
insieme, e hanno impiegato il doppio del tempo. Se le strade fossero tante da
mandare ciascuno dei trentadue in una direzione diversa, il plotone
avanzerebbe un soldato alla volta: servirebbero trentadue turni per un passo
solo.

I plotoni di oggi, poi, hanno una libertà in più. Fino alle schede del 2016 il
plotone aveva un solo segno sulla mappa, che indicava il punto raggiunto, e i
trentadue si trovavano sempre nello stesso punto della strada; adesso ogni
soldato tiene il proprio segno, e due soldati che si trovano in punti diversi
possono perfino aspettarsi a un incrocio e scambiarsi una parola.

Il sergente, però, dà ancora un ordine alla volta, e chi non viene nominato
sta fermo: il bivio, quindi, rallenta il plotone come prima. Per il sergente
cambia invece un'altra cosa: un tempo poteva dare per scontato che i soldati
fossero sempre allineati, mentre adesso, prima di farli parlare fra loro, deve
fare l'appello e aspettare che rispondano tutti.

Sulla GPU [i bivi che separano i 32 compagni di plotone rallentano molto il
lavoro]{.pt-matita}, e il codice più veloce è quello in cui tutti compiono lo
stesso passo.

`````

`````{tab} Superiore

In un warp i 32 thread condividono il prelievo (*fetch*) e la decodifica
(*decode*) dell'istruzione: una sola istruzione, emessa una volta, guida quindi
trentadue percorsi di dati. Lo schema è intermedio fra il SIMD puro
(un'istruzione su un vettore di dati, senza thread distinti) e il
multithreading indipendente, e da qui viene il nome SIMT.

Il limite di questo schema è la **warp divergence**. Quando un ramo
condizionale manda thread dello stesso warp su percorsi diversi, l'hardware
non può eseguire i percorsi in parallelo e li *serializza*: esegue un ramo
alla volta, attivando soltanto i thread che lo seguono e mascherando gli
altri. Nel caso peggiore, con 32 percorsi distinti, un warp divergente impiega
fino a 32 volte il tempo di un warp coerente.

Il modo in cui l'hardware gestisce la divergenza, però, è cambiato, e molti
testi descrivono ancora l'architettura precedente. Fino a Pascal (2016) il warp
aveva un *unico* program counter condiviso dai 32 thread, più una maschera di
attivazione che indicava quali thread fossero attivi in quel momento. Di
conseguenza i thread di un warp non potevano avanzare indipendentemente: un
ramo restava sospeso finché l'altro non raggiungeva il punto di
riconvergenza. A partire da Volta (2017) ogni thread ha program counter e
stack di chiamata propri (*independent thread scheduling*), e
uno *schedule optimizer* raggruppa per l'emissione i thread che eseguono la
stessa istruzione.

L'esecuzione resta SIMT, e la divergenza rallenta ancora il warp, perché rami
diversi non possono essere emessi nello stesso ciclo. La differenza è
che thread divergenti dello stesso warp possono ora sincronizzarsi e
scambiarsi dati, e diventa possibile scrivere lock e schemi
produttore-consumatore all'interno di un warp. La novità ha una conseguenza
per chi scrive kernel: i vecchi kernel «warp-sincroni», che davano per
scontato l'avanzamento in blocco dei thread senza sincronizzarli
esplicitamente, non sono più corretti, e richiedono primitive come
`__syncwarp()`.

La regola pratica, invece, resta la stessa: [i rami condizionali vanno tenuti
allineati alla granularità del warp]{.pt-matita}, in modo che i 32 thread
restino il più possibile *coerenti* e nessuno
perda tempo restando mascherato.

Warp, SM, shared memory e tensor core sono termini di NVIDIA. Sulle GPU AMD lo
SM si chiama *compute unit* (CU), il warp *wavefront* (64 thread sulle schede
per il calcolo della famiglia CDNA, 32 o 64 su quelle RDNA), la shared memory
*local data share* (LDS) e i tensor core *matrix core* (le unità MFMA).
Triton, il linguaggio della {doc}`sezione sui kernel <kernel-e-cuda>`, compila
per entrambe le architetture.

`````

La {numref}`fig-plotone-si-divide` mostra, contando le caselle, quanto tempo
richiede un ramo condizionale che divide un warp.

```{figure} ../figures/plotone-si-divide.svg
:name: fig-plotone-si-divide
:alt: "Due blocchi di caselle, una casella per ciascuno dei trentadue thread di un warp e una riga per ogni passo di esecuzione. Nel blocco di sopra tutti prendono la stessa strada: tre righe piene, trentadue caselle accese ciascuna. In quello di sotto il warp si divide a un bivio: sei righe invece di tre, e in ognuna solo sedici caselle sono accese mentre le altre sedici restano vuote, perché prima si esegue un ramo e poi l'altro. Le caselle accese sono novantasei in tutti e due i blocchi: stesso lavoro, tempo doppio."
:width: 100%

Ogni riga è un passo di esecuzione, e in ogni riga c'è una casella per
ciascun thread. Il lavoro utile è lo stesso nei due casi, novantasei caselle
accese, ma nel blocco di sotto servono sei passi invece di tre, perché a ogni
passo metà del warp resta ferma. Il costo di un ramo condizionale che divide i
thread di un warp sta tutto qui: il lavoro non aumenta, ma per svolgerlo serve
più tempo.
```

## Nascondere la latenza: l'occupancy

Ogni thread, prima o poi, chiede un dato alla memoria, e deve aspettarlo per
centinaia di **cicli**: per un processore è un'attesa lunghissima. Un ciclo è
un battito del clock, e una GPU ne compie più di un miliardo al secondo.
Centinaia di cicli sono quindi meno di un milionesimo di secondo, ma per la
GPU è come se noi, che eseguiamo un calcolo al secondo, restassimo fermi otto
minuti davanti a una porta chiusa. Se la GPU si fermasse a ogni attesa, tutta
la sua potenza sarebbe sprecata; la GPU evita lo spreco tenendo sempre a
disposizione altro lavoro da fare.

`````{tab} Elementare

Sui fornelli ci sono dieci pentole, e un solo capocuoco gira dall'una
all'altra, scegliendo in ogni momento a quale dedicarsi. Il capocuoco è il
warp scheduler, la cucina in cui lavora è uno SM e ogni pentola è un warp.

Nella prima pentola c'è la pasta, che deve bollire dieci minuti: un cuoco con
una pentola sola resterebbe fermo a fissare l'acqua. Il capocuoco, invece,
mentre la prima bolle mescola la seconda, assaggia la terza e impiatta la
quarta. Quando torna alla prima, i dieci minuti sono passati senza che lui
perdesse tempo, perché li ha riempiti con il lavoro sulle altre pentole.
L'attesa c'è stata per intero, ma sul totale della serata non si vede. Basta
però che le pentole sul fuoco siano due invece di dieci, e il capocuoco torna
a fissare l'acqua.

Il rapporto fra le pentole che la cucina ha sul fuoco e il numero massimo che
ne potrebbe tenere si chiama **occupancy**, parola inglese che in italiano si
potrebbe rendere con «riempimento».

Passare da una pentola all'altra non fa perdere tempo, perché ogni pentola ha
il suo tagliere sul ripiano, con il coltello e gli ingredienti già pronti, e
nessuno li toglie mai: il capocuoco si sposta e trova tutto dove l'aveva
lasciato. In una cucina dove invece si sparecchia a ogni cambio, mettere via e
rimettere fuori gli attrezzi richiede più tempo della mescolata stessa. Quel
ripiano è il register file dello SM, dove ogni warp tiene i
numeri con cui sta lavorando finché non ha finito; per questo, in una GPU, il
register file è eccezionalmente grande.

Il ripiano, però, ha una larghezza fissa, ed è questa larghezza a decidere
quante pentole possono stare sul fuoco. Se la ricetta è ingombrante e il
tagliere di ogni pentola occupa da solo fra un terzo e la metà del ripiano, le
pentole accese sono due o tre; se la ricetta occupa poco spazio, sono dieci.
Lo stesso vale per il tavolo comune che ogni squadra divide (la shared
memory): più spazio ne occupa una squadra, meno pentole restano accese. Chi
cucina se ne accorge da un sintomo strano: basta cambiare una riga della
ricetta perché all'improvviso i fornelli si svuotino.

Più ancora del numero di pentole accese conta il corridoio che porta gli
ingredienti dalla dispensa, cioè la strada fra la memoria e chi calcola. Il
corridoio rende al massimo solo se è sempre pieno di ingredienti in cammino, e
a riempirlo sono gli ingredienti già chiesti e non ancora arrivati. Otto
pentole che chiedono un cucchiaio alla volta mettono in cammino otto cucchiai.
Due pentole che chiedono ciascuna una cassa da quattro cucchiai ne mettono in
cammino otto anche loro: il corridoio è pieno allo stesso modo, con un quarto
delle pentole.

[Riempire i fornelli resta il modo più semplice per riempire il
corridoio]{.pt-matita}: una cucina con due sole pentole accese, che chiedono
un cucchiaio alla volta, lascia il capocuoco a fissare l'acqua, mentre a un
cuoco che si fa portare una cassa alla volta bastano poche pentole.

`````

`````{tab} Superiore

Il numero di warp che uno SM tiene in volo si misura con l’**occupancy**,
definita come il rapporto fra i warp attivi su uno SM e il numero massimo di
warp che lo SM potrebbe ospitare. Il passaggio da un warp all'altro avviene a
costo zero perché, a differenza della CPU, la GPU non salva né ripristina il
contesto: i registri di *tutti* i warp residenti restano allocati
contemporaneamente nel register file dello SM. Per questa ragione il register
file è così grande.

Il register file, però, ha una capacità finita, e da questo vincolo nasce un
compromesso. Più registri usa ciascun thread, meno thread (e quindi meno warp)
possono risiedere insieme nello SM; lo stesso vale per la shared memory
occupata da ciascun blocco. Un'occupancy alta offre allo scheduler molti warp
fra cui scegliere e nasconde bene la latenza della memoria, mentre
un'occupancy troppo bassa lascia lo scheduler senza warp pronti e lo SM
inattivo durante le attese.

L'occupancy massima, tuttavia, non è un fine in sé. Un kernel può ottenere
prestazioni migliori con un'occupancy moderata, se ogni thread tiene in volo più
richieste di memoria indipendenti e riusa maggiormente i dati nei registri
{cite}`volkov2010better`. D'altra parte, un'occupancy troppo bassa senza questo
parallelismo interno al thread è quasi sempre il sintomo di una potenza di
calcolo sprecata.

Per stimare quanto debba essere alta l'occupancy, la
grandezza da considerare non è il numero di warp, ma il numero di **accessi in
volo**, cioè di richieste alla memoria emesse e non ancora completate. Per
saturare la banda, infatti, i byte in transito devono essere pari al prodotto
banda × latenza, come stabilisce la legge di Little.

Consideriamo una A100 80 GB PCIe, la cui banda è di $1{,}935$ TB/s. NVIDIA non
pubblica la latenza della HBM, ma i microbenchmark la misurano in circa 466
cicli, cioè circa $330$ ns a $1{,}41$ GHz; la misura è fatta sulla versione da
40 GB, che ha lo stesso chip {cite}`luo2024hopper`. Il prodotto banda ×
latenza vale quindi circa $640$ KB su tutto il chip, cioè circa 6 KB per
ciascuno dei 108 SM.

Se ogni thread legge 4 byte, un warp in volo trasporta 128 byte, e per arrivare
ai 6 KB serve una quarantina abbondante di richieste pendenti per SM, più di due
terzi dei 64 warp che uno SM può ospitare: occorre un'occupancy alta. Se invece
ogni thread legge un `float4` (16 byte, cioè 512 byte per warp), basta una
dozzina di richieste, e la banda si satura con meno di un quinto dei warp.
Cambia soltanto la larghezza della lettura, e l'occupancy necessaria passa da
alta a bassa: [a dover restare alto è il numero di richieste in
volo]{.pt-matita}, e lo si ottiene sia con molti warp sia con pochi warp che
leggono molti byte alla volta.

`````

Riassumendo, dal punto di vista dell’*esecuzione* una GPU è un insieme di SM;
ogni SM esegue warp da 32 thread secondo il modello SIMT, e nasconde le attese
tenendo in volo molti warp contemporaneamente. Quelle attese, però, sono
attese di dati che arrivano dalla memoria: la {doc}`sezione sulla memoria
<gerarchia-memoria>` ne descrive l'organizzazione e mostra in quali casi è
proprio la memoria a fissare il limite.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- CPU e GPU sono la lepre e il formicaio. La CPU ha poche unità di calcolo
  velocissime e finisce in fretta il singolo compito (bassa *latenza*, cioè
  poca attesa); la GPU ne ha migliaia lente ed esegue moltissimi calcoli
  uguali tutti insieme (alto *throughput*, cioè molti compiti completati ogni
  ora).
- Una GPU è divisa in cucine quasi indipendenti, gli *Streaming
  Multiprocessor* (SM), che sono da qualche decina a oltre un centinaio. Ogni
  cucina ha le proprie unità di calcolo, un warp scheduler (il capocuoco che
  sceglie a quale pentola dedicarsi) e la propria memoria di lavoro.
- Un thread è un *compito*, «occupati tu di questo numero», e non un circuito:
  una GPU ne tiene in carico centinaia di migliaia, qualche decina per ogni
  unità di calcolo. Non sono i thread di Python, che erano pochi e, per i
  calcoli scritti in Python, non servivano a niente; qui calcolare è l'unica
  cosa che fanno. I thread sono organizzati come in un censimento:
  l'operazione intera (la *griglia*), le squadre di quartiere (i *blocchi*),
  ciascuna assegnata a uno SM, e dentro ogni squadra i plotoni da 32 (i
  *warp*). Il 32 è una scelta arbitraria, ma NVIDIA non la cambia da
  vent'anni.
- Il sergente dà un ordine solo a tutto il plotone. Il sistema è
  efficientissimo finché tutti fanno lo stesso passo; a un bivio («se pari a
  destra, se dispari a sinistra») il plotone si divide, e le due strade si
  percorrono una dopo l'altra, nel doppio del tempo. Nel codice per GPU,
  quindi, i «se... allora...» che dividono i compagni di plotone rallentano il
  lavoro.
- L'attesa non si accorcia, ma si nasconde: il warp scheduler manda avanti un
  altro warp mentre il primo aspetta i dati, come il capocuoco che gira fra
  dieci pentole. Il rapporto fra i warp che ha pronti e quelli che potrebbe
  avere si chiama occupancy. Tenerla abbastanza alta è il modo più semplice
  per non lasciare la cucina senza lavoro; a contare, però, è che il
  corridoio verso la memoria sia sempre pieno di ingredienti in cammino, e ci
  si arriva anche con pochi warp che chiedono molto alla volta.
- Le attese che si nascondono in questo modo sono attese di dati che arrivano
  dalla memoria, e spesso sono loro il vero collo di bottiglia: ne
  parla la {doc}`sezione sulla memoria <gerarchia-memoria>`.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- CPU e GPU seguono due filosofie di progetto opposte: la CPU è
  *latency-oriented* (pochi core complessi, che completano in fretta il
  singolo compito), la GPU è *throughput-oriented* (migliaia di ALU semplici,
  che eseguono insieme un gran numero di calcoli identici e indipendenti).
- La GPU è un insieme di Streaming Multiprocessor (SM), da qualche decina a
  oltre un centinaio, per un totale di migliaia o decine di migliaia di CUDA
  core e di centinaia di migliaia di thread residenti. Ogni SM contiene ALU,
  warp scheduler, un grande register file e la shared memory.
- Il programmatore lancia una griglia di blocchi di thread; l'hardware assegna
  ogni blocco a uno SM e lo esegue in warp da 32 thread, che sono l'unità di
  schedulazione. Lo stesso codice scala su GPU con più o meno SM
  {cite}`nickolls2008scalable`.
- Nel modello SIMT i 32 thread di un warp eseguono la stessa istruzione su
  dati diversi. L'hardware serializza i rami condizionali che li mandano su
  percorsi diversi (warp divergence), e l'esecuzione si allunga. Fino a Pascal
  il warp aveva un program counter unico, mentre da Volta ogni thread ha PC e
  stack propri (*independent thread scheduling*): il costo della divergenza
  resta, ma i thread di un warp possono sincronizzarsi fra loro.
- La GPU nasconde la latenza della memoria con l’occupancy: molti warp
  residenti, così che mentre uno aspetta un altro lavora. Il cambio di warp è
  a costo zero, perché i registri di tutti i warp restano allocati. Gli
  accessi in volo (banda × latenza, per la legge di Little) vanno mantenuti
  alti, con molti warp oppure con pochi warp che leggono molti byte alla volta
  e tengono in volo più richieste indipendenti; per questo l'occupancy massima
  non è un fine in sé {cite}`volkov2010better`.
- Le attese che l'occupancy nasconde sono attese di memoria, che spesso è il
  vero collo di bottiglia: è l'argomento della sezione sulla memoria.
```
`````
