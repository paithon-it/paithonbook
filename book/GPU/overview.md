---
titolo_ricerca: "GPU: perché servono migliaia di core semplici"
descrizione: "Perché le GPU contano per l'AI: il limite dei processori, il
  parallelismo di molti core semplici e il movimento dei dati come vero collo di
  bottiglia."
---
# GPU e calcolo parallelo

```{image} ../figures/aperture/gpu.png
:class: pt-apertura only-light
:width: 100%
:alt: Una griglia di tanti piccoli metronomi identici che oscillano insieme.
```

```{image} ../figures/aperture/gpu-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una griglia di tanti piccoli metronomi identici che oscillano insieme.
```

Per trent'anni i programmatori hanno goduto di un privilegio che sembrava una
legge di natura: per avere un programma più veloce bastava aspettare. Un
programma lento sarebbe diventato veloce l'anno seguente, senza che nessuno
modificasse una riga del suo codice, perché i processori aumentavano a ritmo
regolare la loro **frequenza di clock**. Il clock è il metronomo del chip: è un
*tic* che scandisce le operazioni, una dopo l'altra, e che in un processore
moderno batte qualche miliardo di volte al secondo. Un clock più rapido rendeva
più veloce ogni programma già scritto: questo guadagno, ottenuto senza alcun
lavoro, è il cosiddetto «pasto gratis».

Intorno al 2004 il pasto gratis finì, e la causa fu il calore. Un chip, mentre
lavora, consuma corrente e la trasforma in calore, e la potenza che dissipa
cresce con la frequenza del clock e con il quadrato della tensione di
alimentazione. In formula, questa potenza vale all'incirca $C V^2 f$, dove $C$
è la capacità dei circuiti che si caricano e si scaricano a ogni battito, $V$ è
la tensione che li alimenta e $f$ è la frequenza del clock.

Per decenni aumentare $f$ non era stato un problema, grazie a una regola di
scala che prende il nome di **scaling di Dennard**, ricavata nel 1974 da Robert
Dennard e colleghi {cite}`dennard1974design`. A ogni generazione i
**transistor** (i minuscoli interruttori di cui un chip è fatto) diventavano
più piccoli di un fattore $\kappa$, e la tensione scendeva nella stessa
proporzione. Di conseguenza ogni transistor consumava $\kappa^2$ volte meno,
pur lavorando a una frequenza $\kappa$ volte più alta.

Il risultato si ricava dalla formula della potenza. La capacità diminuiva di
quel fattore, e il quadrato della tensione diminuiva del quadrato dello stesso
fattore. La frequenza, che invece aumentava dello stesso fattore, compensava
soltanto la prima delle due riduzioni, e restava la seconda. Poiché nella
stessa area di silicio trovava posto un numero di transistor $\kappa^2$ volte
maggiore, la potenza per millimetro quadrato restava la stessa.

Verso la metà degli anni Duemila, però, la tensione smise di scendere. Per
abbassarla bisogna infatti abbassare anche la tensione di soglia, quella a cui
il transistor si accende, e con una soglia troppo bassa il transistor lascia
passare corrente anche quando è spento: scalda senza lavorare. Con la tensione
ferma, [ogni aumento di frequenza produceva calore in più]{.pt-matita}, e
presto il calore superò quello che si riusciva a portare via. I chip
avevano incontrato un muro fisico, il *power wall*.

Nel 2004 Intel rinunciò ai processori che avrebbero dovuto funzionare a
frequenze sempre più alte. Nel 2005 Herb Sutter, che presiedeva il comitato di
standardizzazione del linguaggio C++, ne prese atto in un saggio dal titolo
diventato celebre, *The Free Lunch Is Over* («il pasto gratis è finito»). La
conclusione era semplice e spiazzante: da allora in poi, per avere programmi
più veloci, non si sarebbe più potuto contare su un **core** più rapido, ma
solo su *più core che lavorano insieme*.

Un core è un computer completo in miniatura, capace di eseguire un programma.
Fino a quel momento i chip ne contenevano uno, o pochi, che diventavano sempre
più veloci; in seguito ne avrebbero contenuti molti, ciascuno veloce quanto
prima. Il futuro, scriveva Sutter, era parallelo ({numref}`fig-free-lunch`).

```{figure} ../figures/free-lunch-parallelismo.svg
:name: fig-free-lunch
:alt: Grafico schematico in scala logaritmica con l'anno sull'asse orizzontale. La linea ocra del numero di transistor sale in modo costante fino al 2020; la linea terracotta della frequenza di clock sale insieme a essa fino a circa il 2005, poi si appiattisce. Un marcatore verticale segna il 2005 come la fine del free lunch; un riquadro spiega che i transistor in più diventano più core, e il futuro è parallelo.

L'andamento è schematico e non riporta i valori reali: conta la forma delle due
curve. Il numero di transistor per chip ha continuato a raddoppiare ogni due
anni circa, mentre la frequenza di clock (cioè la velocità di un singolo core)
intorno al 2005 si è fermata. I transistor «in più» hanno smesso di rendere più
veloce un core e hanno cominciato a fornire *più core*: per questo il calcolo è
diventato parallelo.
```

Eppure un chip costruito fin dall'inizio su quel principio, con tante piccole
unità di calcolo al posto di una sola velocissima, esisteva già. Serviva a uno
scopo che con l'intelligenza artificiale sembrava non avere nulla in comune:
disegnare le immagini dei videogiochi. Per un computer, una scena
tridimensionale è fatta di migliaia di triangoli. Il triangolo, infatti, è la
forma più semplice che descriva un pezzetto di superficie, e con tanti
triangoli piccoli si approssima qualunque sagoma, un muro come una faccia.

Quel chip è la GPU (*Graphics Processing Unit*). Il suo compito era prendere
quei triangoli e riempirli di pixel colorati, decine di volte al secondo, con
un'operazione che prende il nome di **rasterizzazione**. È un lavoro fatto di
calcoli identici e indipendenti l'uno dall'altro, ed è per questo il caso
ideale per il calcolo parallelo.

Nel 2006-2007 NVIDIA cambiò la storia dell'AI: permise a chiunque di far
eseguire a quei chip calcoli di qualunque tipo, e non più soltanto quelli della
grafica. Il sistema che lo rese possibile si chiama CUDA
{cite}`nickolls2008scalable`, ed è composto da un dialetto di un linguaggio di
programmazione e dagli strumenti che servono a usarlo. In pratica si scrive un
programma normale e si indica quali parti devono essere eseguite sulla scheda
grafica invece che sul processore.

Con CUDA le stesse unità di calcolo che coloravano i pixel si rivelarono
perfette per un altro compito fatto di calcoli dello stesso tipo e
indipendenti: l'addestramento delle reti neurali. Nel 2011 un insieme di reti
per immagini addestrato su GPU vinse una gara di riconoscimento dei segnali
stradali, e li riconobbe meglio delle persone {cite}`ciresan2011committee`.
L'anno dopo AlexNet vinse ImageNet, la gara di riconoscimento delle fotografie,
con un distacco che convinse anche gli altri ricercatori del settore
{cite}`krizhevsky2012imagenet`. Da allora hardware parallelo e deep learning
non si sono più separati.

La storia di quella vittoria, e delle due schede grafiche su cui AlexNet fu
addestrata, apre la
{doc}`sezione sulle prestazioni e la scala </PyTorch/prestazioni>`. Quella
sezione ha presentato i comandi per usare una scheda (`.to(device)`,
`autocast`, `torch.compile`, `DistributedDataParallel`) e li ha giustificati a
grandi linee, con l'analogia della GPU come squadra di operai semplici.

In questo capitolo vediamo *perché* quei comandi funzionano, che cosa accade
nel chip mentre una rete è in esecuzione, e fin dove si può spingere
l'hardware. Per usare una GPU non serve saperla programmare, perché lo fa
PyTorch per noi, ma il modo in cui è fatta al suo interno spiega quasi tutto
ciò che distingue un addestramento veloce da uno lento. Due idee attraversano
l'intero capitolo: la scelta di usare molte unità di calcolo semplici al posto
di poche velocissime, e il peso del trasferimento dei dati, che spesso limita
le prestazioni più del calcolo.

## Molti, non veloci: la scommessa del parallelismo

La prima idea riguarda il modo in cui la GPU è costruita, che è l'opposto di
quello della **CPU**. La CPU (le tre lettere stanno per *Central Processing
Unit*, unità centrale di elaborazione) è il processore principale di ogni
computer, quello che esegue i programmi di tutti i giorni. Ha pochi core,
ciascuno velocissimo e capace di fare qualunque cosa. La GPU, invece, mette al
loro posto migliaia di unità di calcolo molto più semplici, capaci solo di
operazioni aritmetiche, ma tutte attive nello stesso istante. Anche queste
unità si chiamano «core», per estensione, ma nei due chip la parola indica
cose piuttosto diverse, come spiega la
{doc}`sezione su com'è fatta una GPU dentro <architettura-gpu>`.

```{figure} ../figures/deep-learning-gpu.svg
:name: fig-hardware-e-modelli
:alt: "Due linee del tempo parallele su uno stesso asse degli anni. Sopra, il calcolo disponibile: CPU sequenziali nel 1958, CUDA e le GPU aperte a conti di ogni tipo nel 2007, i chip dedicati all'AI dal 2017. Sotto, i modelli: il percettrone nel 1958, la backpropagation resa popolare nel 1986, LeNet-5 nel 1998, AlexNet su due GPU nel 2012, Transformer e modelli linguistici dal 2017. Una banda chiara copre il tratto dal 1958 al 2007 con la scritta: cinquant'anni di attesa, le idee ci sono e il calcolo no."
:width: 100%

Due storie sullo stesso asse degli anni: sopra il calcolo disponibile, sotto i
modelli. Quasi tutte le idee delle reti a molti strati erano già state
formulate quando la potenza di calcolo non c'era ancora, e la banda chiara al
centro segna cinquant'anni di attesa.
```

Dalla {numref}`fig-hardware-e-modelli` si ricava che fra la nascita di un'idea
e il momento in cui quell'idea funziona possono passare decenni. Il percettrone
è del 1958, la backpropagation si diffonde nel 1986 e le reti convoluzionali,
quelle progettate per le immagini, esistono già nel 1998; il risultato che
convince tutti arriva nel 2012, cinque anni dopo CUDA. Questo ritardo
mostra che, per lunghi tratti della storia dell'AI, al progresso è mancata la
potenza di calcolo più che le idee.

`````{tab} Elementare
Per far svolgere un lavoro puoi rivolgerti a un genio solitario, capace di
risolvere in fretta qualunque problema difficile. Oppure puoi spendere la
stessa cifra per una folla di persone comuni: ognuna sa fare soltanto un
calcolo elementare, ma tutte lavorano insieme, nello stesso momento. La cifra a
disposizione è fissa, e devi scegliere fra pochi lavoratori bravissimi e
moltissimi lavoratori lenti.

Se il problema cambia di continuo, con decisioni da prendere, eccezioni e
imprevisti, conviene il genio, e il genio è la CPU. Se il lavoro è una montagna
di calcoli dello stesso tipo (la stessa moltiplicazione, ripetuta su numeri
diversi) e indipendenti fra loro, conviene la folla, perché a quel lavoro non
serve intelligenza ma manodopera.

La folla ha un secondo vantaggio, meno evidente, che riguarda i tempi morti. In
mezzo alla folla, seduta ai tavoli di una sala, capita spesso che qualcuno
resti fermo, perché aspetta il foglio di numeri che gli devono portare, e il
foglio impiega un certo tempo ad arrivare. Il caposquadra allora non resta a
guardarlo: affida il lavoro a un altro tavolo, che ha già ricevuto il proprio
foglio. L'attesa di ciascuno dura quanto prima, ma nel frattempo la sala
continua a lavorare. Con un genio solo, invece, quando lui aspetta si ferma
tutto.

La scelta della folla è una scommessa che si può perdere, e la si perde in un
caso preciso: quando il lavoro è una catena, in cui ogni passo ha bisogno del
risultato del passo precedente. In quel caso lavora una persona alla volta e
tutte le altre restano a guardare, mentre il genio avrebbe già finito da tempo.

Un tratto di catena, per quanto piccolo, pesa molto. Ad esempio, se anche solo
un ventesimo del lavoro va fatto un passo dopo l'altro, mille persone finiscono
al massimo venti volte più in fretta di una sola. Nessuno, infatti, può
accorciare quel ventesimo: anche se la folla completasse tutto il resto in un
istante, quella parte richiederebbe lo stesso tempo di prima. [La folla
conviene quindi quando bisogna eseguire la stessa operazione migliaia di volte
nello stesso momento]{.pt-matita}.

Il lavoro di una rete neurale è una montagna di questo tipo, e lo si vede
contando le operazioni. Prendi uno strato solo, con mille numeri in ingresso e
mille in uscita. Ogni numero in uscita si ottiene con mille moltiplicazioni, e
i risultati vanno poi sommati: a ogni moltiplicazione corrisponde una somma. Lo
strato richiede quindi un milione di moltiplicazioni e un milione di somme.

Ora dai a questo strato non un esempio solo, ma un gruppo di sessantaquattro: è
il *mini-batch*, cioè il gruppo che la rete guarda in una volta sola prima di
correggersi. Le moltiplicazioni diventano sessantaquattro milioni (le contava
già la {doc}`sezione sulle prestazioni </PyTorch/prestazioni>`) e le somme
altrettante: in tutto fanno centoventotto milioni di operazioni, per un solo
strato di una rete piccola.

Queste operazioni sono tutte dello stesso tipo, e ogni numero in uscita si
calcola senza aspettare gli altri: è il lavoro perfetto per la folla. La folla
è la GPU, e la {doc}`sezione sull'architettura <architettura-gpu>` racconta
come è organizzata, in gruppi che si danno il cambio per coprire i tempi
morti.
`````

`````{tab} Superiore
La CPU è un'architettura *latency-oriented*, la GPU un'architettura
*throughput-oriented*, e la differenza si quantifica con la **legge di Little**
{cite}`little1961proof`. Secondo questa legge, per tenere occupata una risorsa
che completa $X$ operazioni per ciclo con una latenza di $t_\text{lat}$ cicli
occorrono $X \cdot t_\text{lat}$ operazioni indipendenti in volo, cioè avviate
e non ancora concluse. La CPU impiega il silicio per ridurre $t_\text{lat}$
(cache grandi, predizione dei salti, esecuzione fuori ordine), e di conseguenza
le bastano poche operazioni in volo. La GPU, al contrario, accetta un
$t_\text{lat}$ di centinaia di cicli negli accessi alla memoria e aumenta il
numero di operazioni in volo, con decine di warp residenti per Streaming
Multiprocessor (SM) e centinaia di migliaia di thread sul chip.

[Questa scelta conviene però solo se il problema offre quel
parallelismo]{.pt-matita}, e la **legge di Amdahl** {cite}`amdahl1967validity`
stabilisce quanto si guadagna: se una frazione $p$ del lavoro si può dividere
su $u$ unità e il resto deve procedere in sequenza, l'accelerazione vale

$$
S(u) = \frac{1}{(1-p) + p/u},
$$

che per $u \to \infty$ tende a $1/(1-p)$. Ad esempio, con $p = 0{,}95$
l'accelerazione non supera 20, per quante unità si aggiungano.

Le reti neurali offrono questo parallelismo: il prodotto di due matrici di
forma $(M,K)$ e $(K,N)$ richiede circa $2MNK$ operazioni, raggruppate in $MN$
prodotti scalari indipendenti. La
{doc}`sezione sull'architettura <architettura-gpu>` descrive gli elementi con
cui la GPU lo sfrutta: Streaming Multiprocessor, warp, SIMT, occupancy.
`````

Il modo in cui più unità di calcolo coprono le attese l'una dell'altra si segue
istante per istante nella {numref}`fig-attesa-coperta`. La figura confronta le
stesse attese con un'unità di calcolo sola e con quattro unità che si danno il
cambio.

```{figure} ../figures/attesa-che-si-copre.svg
:name: fig-attesa-coperta
:alt: "Due pannelli sovrapposti, ciascuno una linea del tempo di dodici istanti disegnati come caselle. Nel pannello di sopra, intestato «una sola unità di calcolo», una riga mostra l'unità che conta in un istante su quattro (casella piena) e aspetta un dato negli altri tre (casella tratteggiata); la riga sotto, «la macchina conta», ha lo stesso disegno, e una nota dice che la macchina resta ferma nove istanti su dodici. Nel pannello di sotto, intestato «quattro unità che si danno il cambio», quattro righe mostrano quattro unità sfalsate di un istante l'una dall'altra: ognuna conta in un istante su quattro e aspetta negli altri tre, esattamente come l'unità sola di sopra, ma in ogni istante è il turno di una di loro. La riga «la macchina conta» è quindi piena da un capo all'altro, e la nota dice che resta ferma zero istanti su dodici. In basso la legenda: casella piena vuol dire che conta, casella tratteggiata che aspetta un dato."
:width: 100%

Dodici istanti, con un'unità di calcolo e con quattro. Nei due casi ogni unità
aspetta lo stesso tempo, tre istanti per ogni calcolo: l'attesa non è stata
accorciata. Cambia il comportamento della macchina, che con un'unità sola resta
ferma nove istanti su dodici, e con quattro unità che si danno il cambio non si
ferma mai.
```

## Il collo di bottiglia è muovere i dati

La seconda idea è meno intuitiva: [il limite di una GPU è spesso la quantità di
byte che le arrivano, più che il numero di calcoli che sa
eseguire]{.pt-matita}. Questo accade quando un'operazione richiede pochi
calcoli per ogni byte che legge o scrive: in quel caso le unità di calcolo
restano ferme ad aspettare i dati.

Il **byte** è l'unità con cui si misura la quantità di dati. Corrisponde a otto
cifre binarie, e una rete neurale ne usa di solito quattro per ogni numero,
oppure due. Un miliardo di byte forma un gigabyte, e la memoria di una scheda
si misura in decine di gigabyte.

Portare i byte fino alle unità di calcolo richiede tempo. Poiché le unità da
rifornire sono migliaia, le prestazioni di molti programmi dipendono dai
trasferimenti più che dal numero delle unità.

`````{tab} Elementare
Un cuoco velocissimo potrebbe preparare cento piatti al minuto, se avesse
sempre gli ingredienti a portata di mano. A portata di mano, però, ce ne stanno
pochissimi. Sul tagliere c'è posto per gli ingredienti di un piatto; sul
tavolo, che il cuoco divide con la squadra, c'è posto per quelli di una decina
di piatti. Tutto il resto è nella dispensa, in fondo a un lungo corridoio, e
per ogni cassetta di ingredienti qualcuno deve andare fin là e tornare. Più un
posto è vicino al cuoco, meno cose contiene, e nessuna cucina è mai riuscita a
sottrarsi a questa regola.

Il viaggio fino alla dispensa richiede tempo, e nel frattempo il cuoco aspetta.
L'attesa, di per sé, si può coprire tenendo al lavoro gli altri tavoli. Per il
corridoio, invece, questo rimedio non basta: di lì passa un numero fisso di
cassette al minuto, per quanti fattorini ci si mettano. Se i cuochi ne chiedono
di più, è il corridoio a decidere la velocità della cucina, e i cuochi restano
fermi anche se sono i più bravi del mondo.

Quel numero di cassette al minuto è la **banda** della memoria, il muro contro
cui si scontrano tanti programmi. Una GPU si trova spesso in questa situazione:
più che di cuochi veloci, ha bisogno di ingredienti che arrivino in tempo.

La domanda da porsi, per ogni ricetta, è quanto lavoro c'è da fare su ciascuna
cassetta. Sciacquare le verdure e impiattarle, ad esempio, richiede un minuto
di lavoro per cassetta: i cuochi finiscono subito, e passano la giornata ad
aspettare che il corridoio porti la cassetta successiva. Un ragù che cuoce due
ore con una cassetta sola è il caso opposto: le cassette arrivano molto prima
che servano, e la velocità della cucina dipende dai cuochi.

Quasi tutte le tecniche che incontrerai servono a rendere le ricette più simili
al ragù, cioè a fare più lavoro con ogni cassetta prima di mandare di nuovo
qualcuno in dispensa, e a tenere le cassette vicino a chi cucina. La
{doc}`sezione sulla memoria <gerarchia-memoria>` misura questa cucina piano per
piano.
`````

`````{tab} Superiore
La memoria di una GPU è organizzata in una gerarchia di livelli, ciascuno con
un compromesso diverso fra velocità e capienza. I livelli sono i registri,
velocissimi ma minuscoli, la shared memory on-chip, le cache e la grande HBM
off-chip, in cui risiedono pesi e attivazioni. I warp, alternandosi, coprono la
*latenza* di ogni accesso, ma la **banda** (*bandwidth*), cioè il numero di
byte al secondo che la memoria fornisce a regime, è finita, ed è questa a
fissare il limite.

Lo strumento che formalizza queste considerazioni è il modello roofline
{cite}`williams2009roofline`. Il roofline confronta l’*intensità aritmetica* di
un calcolo, cioè il numero di operazioni eseguite per ogni byte spostato, con i
due tetti dell'hardware, la banda e il picco di calcolo. Dal confronto si
ricava se un programma è *memory-bound*, limitato dalla banda, oppure
*compute-bound*, limitato dal picco di calcolo.

Ne segue un unico principio, che assume forme diverse (accessi coalescenti,
riuso in shared memory o *tiling*, fusione dei kernel, fino alla FlashAttention
{cite}`dao2022flashattention`): eseguire più calcoli per ogni byte, e tenere
il byte il più vicino possibile ai core.
`````

## Dal chip al parallelismo distribuito

Le sei sezioni del capitolo partono dal modo in cui una GPU esegue il codice e
arrivano al modo in cui si addestrano le reti che non entrano in una scheda
sola.

- {doc}`Dentro la GPU <architettura-gpu>`: come è fatto il chip e come esegue
  centinaia di migliaia di *thread*, i compiti in cui il lavoro viene
  suddiviso. Presenta gli Streaming Multiprocessor, le unità in cui il chip è
  diviso, e il warp, il gruppo di 32 thread che ricevono la stessa istruzione.
  Definisce infine l’occupancy, che misura quanti warp sono pronti a coprire le
  attese.
- {doc}`La memoria <gerarchia-memoria>`: perché spesso sono i byte, più dei
  calcoli, a determinare il tempo di esecuzione. Descrive la gerarchia che va
  dai registri alla HBM, la memoria grande della scheda, e mostra che gli
  accessi consecutivi sono più rapidi di quelli sparsi. Introduce poi il
  roofline, il grafico che dice se un programma è limitato dai byte o dai
  calcoli.
- {doc}`Kernel <kernel-e-cuda>`: il kernel è il programma eseguito sulla GPU.
  La sezione mostra come lo si scrive in Triton, e spiega perché fondere più
  operazioni in un kernel solo riduce gli accessi alla memoria.
- {doc}`GEMM <gemm-e-tensor-core>`: il prodotto fra matrici, l'operazione in
  cui si concentra quasi tutta l'aritmetica di una rete. Presenta il tiling,
  che lo rende veloce, i tensor core, che ne calcolano una parte a ogni ciclo,
  e l'array sistolico della TPU di Google, in cui sono i dati a scorrere fra le
  unità di calcolo.
- {doc}`FlashAttention <flash-attention>`: l'attenzione dei Transformer, il
  meccanismo che confronta ogni parola di un testo con tutte le altre. La
  FlashAttention la calcola senza mai scrivere in memoria la matrice di quei
  confronti.
- {doc}`Parallelismo distribuito <parallelismo-distribuito>`: come si
  distribuiscono fra più schede gli esempi, le matrici, gli strati e lo stato
  dell'addestramento, e come queste strategie si combinano.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il «pasto gratis» è finito: dalla metà degli anni Duemila un singolo computer
  in miniatura (un *core*) non diventa più veloce, perché aumentarne la
  frequenza lo scalderebbe più di quanto si riesca a raffreddarlo. Per andare
  più veloci bisogna farne lavorare insieme molti. La GPU è il chip costruito
  in questo modo. È nata per disegnare i videogiochi, CUDA
  {cite}`nickolls2008scalable` l'ha aperta ai calcoli di ogni tipo, e si è
  legata al deep learning quando AlexNet vinse ImageNet su due schede da
  videogiocatore {cite}`krizhevsky2012imagenet`.
- Il genio contro la folla: la GPU rinuncia ad avere poche unità di calcolo
  velocissime e ne usa moltissime lente. La scelta è pessima per un lavoro che
  cambia a ogni passo o che va fatto in successione, ed è la migliore per
  milioni di calcoli tutti uguali e indipendenti, che sono proprio il lavoro di
  una rete neurale.
- Spesso il collo di bottiglia sta nel portare i numeri dalla memoria fino alle
  unità di calcolo, più che nel fare i calcoli. Succede quando su ogni numero
  c'è poco lavoro da fare: è il caso del cuoco veloce con la dispensa lontana.
- Ne deriva il principio di fondo: fare più lavoro con ogni carico di
  ingredienti, e tenere gli ingredienti il più vicino possibile a chi cucina.
- PyTorch programma la GPU al posto tuo. Sapere com'è fatta serve lo stesso:
  spiega perché un addestramento è veloce o lento.
- Quando una scheda non basta, il lavoro si divide fra più schede: è così che
  nascono i modelli di cui leggiamo i nomi ogni settimana.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il «free lunch» è finito: dalla metà degli anni 2000 un singolo core non
  diventa più veloce. Con la fine dello scaling di Dennard, infatti, la
  tensione ha smesso di scendere, e la potenza, circa $CV^2f$, cresce con la
  frequenza; per aumentare le prestazioni serve il parallelismo. La GPU è il
  chip parallelo per eccellenza: è nato per i videogiochi, CUDA
  {cite}`nickolls2008scalable` lo ha aperto al calcolo generico e AlexNet
  {cite}`krizhevsky2012imagenet` lo ha legato al deep learning.
- Throughput contro latenza: la GPU rinuncia alla velocità del singolo core in
  cambio di un numero maggiore di core, e la legge di Little stabilisce quante
  operazioni occorre tenere in volo per coprire le attese. Il guadagno è
  limitato dalla legge di Amdahl: vale al più $1/(1-p)$ se la frazione
  parallelizzabile è $p$. I calcoli identici e indipendenti di una rete neurale
  (le moltiplicazioni di matrici) sono il caso più favorevole.
- Il collo di bottiglia è spesso il trasferimento dei dati più che il calcolo.
  Accade nelle operazioni con pochi FLOP per byte spostato, per le quali il
  limite è la banda di memoria. Il roofline {cite}`williams2009roofline`
  distingue i carichi *memory-bound* da quelli *compute-bound*.
- Le tecniche del capitolo (coalescenza, tiling, kernel fusion, FlashAttention
  {cite}`dao2022flashattention`) seguono un unico principio: eseguire più
  calcoli per ogni byte spostato, e tenerlo vicino ai core.
- PyTorch programma la GPU per conto dell'utente, ma conoscerne il
  funzionamento serve a spiegare perché un addestramento è veloce o lento.
- Quando una GPU non basta, il lavoro si divide su più schede (parallelismo
  dati, tensor, pipeline, sharding): con questi metodi si addestrano i modelli
  di frontiera.
```
`````
