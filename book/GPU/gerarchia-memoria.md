---
titolo_ricerca: "Memoria GPU: gerarchia, coalescenza e roofline"
descrizione: "Perché la memoria limita una GPU più del calcolo: la piramide
  delle memorie, gli accessi coalescenti e il modello roofline per capire dove
  sta il limite."
---
# La memoria: il vero collo di bottiglia

Le prestazioni di una GPU sono limitate più spesso dal movimento dei dati che
dal calcolo. La sezione {doc}`«Prestazioni e scala» </PyTorch/prestazioni>` ne
aveva parlato soltanto di passaggio; si tratta però di uno degli aspetti meno
intuitivi dell'hardware moderno, e qui lo esaminiamo da vicino.

Di solito si pensa a una GPU come a una macchina che esegue operazioni a ritmo
altissimo, e in effetti le sue migliaia di unità di calcolo elaborano in
pochissimo tempo i dati che hanno a disposizione. Poi, però, restano ferme ad
aspettare i successivi.

La {doc}`sezione sull'architettura <architettura-gpu>` ha mostrato come la GPU
gestisce queste attese: mentre un warp aspetta i suoi dati, il warp scheduler ne
fa avanzare un altro, e lo SM non resta inattivo. Questo meccanismo *nasconde*
l'attesa del singolo warp, ma non fa arrivare i dati più in fretta.

Occorre distinguere due grandezze, la latenza e la banda. La latenza è il
tempo che passa prima che arrivi il primo dato richiesto. La **banda**
(*bandwidth*) è il numero di byte al secondo che la memoria riesce a consegnare
a regime, cioè una volta avviato il flusso: è il *throughput* della sezione
sull'architettura, misurato in byte invece che in compiti completati.

[I warp coprono la latenza, ma la banda è limitata e non si può
nascondere]{.pt-matita}. In moltissimi programmi è proprio la banda, più della
potenza di calcolo, a determinare le prestazioni: è il cosiddetto «muro della
banda». In questi casi raddoppiare le unità di calcolo non serve, perché i byte
non arrivano più in fretta di prima.

Per capire dove si spreca la banda bisogna conoscere com'è organizzata la
memoria di una GPU. È una piramide di livelli, e ogni livello realizza un
compromesso diverso fra velocità e capienza.

## La piramide della memoria

Su ogni computer, e in modo particolarmente severo su una GPU, vale una regola:
*veloce* e *capiente* non stanno mai nello stesso livello. La memoria vicina
alle unità di calcolo è velocissima ma piccolissima, mentre quella abbastanza
grande da contenere un modello è lontana e lenta. Fra i due estremi c'è una
scala di livelli intermedi ({numref}`fig-gerarchia-memoria`).

```{figure} ../figures/gpu-gerarchia-memoria.svg
:name: fig-gerarchia-memoria
:alt: "Piramide a cinque livelli della gerarchia di memoria di una GPU. Dall'apice alla base: registri (per-thread, meno di un kilobyte a testa, immediati); shared memory (per-blocco, circa cento kilobyte, on-chip); cache L2 (condivisa, decine di megabyte); memoria globale HBM (decine di gigabyte, banda di qualche terabyte al secondo, latenza di centinaia di cicli); memoria host, oltre il bus PCIe a decine di gigabyte al secondo. Salendo crescono velocità e banda; scendendo cresce lo spazio che tocca a chi lo usa, non quello che c'è in tutto a quel piano."
:width: 80%

I cinque livelli della memoria di una GPU. Verso l'apice la memoria è più
veloce; verso la base è più lenta, perché più lontana dalle unità di calcolo. La
larghezza di ogni livello indica quanta memoria spetta a chi la usa (a un
thread, a un blocco, a tutta la scheda), non quanta ce ne sia in tutto a quel
livello. Sul totale, anzi, il triangolo inganna: i registri di tutti i thread di
uno SM, sommati, superano la sua shared memory. I primi tre livelli stanno
*dentro* il chip della GPU (in inglese *on-chip*); gli ultimi due, la memoria
grande della scheda e quella del computer, stanno fuori dal chip (*off-chip*), e
per questo raggiungerli richiede molto più tempo.
```

`````{tab} Elementare
Lavori a un tavolo insieme alla tua squadra. La penna che hai in mano è a
distanza zero, e la usi senza pensarci: sono i **registri**. Ognuno ha i propri,
e nessun altro può toccarli. Sono velocissimi, ma contengono appena una manciata
di numeri.

Sul tavolo c'è un ripiano in comune con tutta la squadra. Contiene l'equivalente
di qualche decina di pagine, e un separatore lo divide in due parti. In una
parte metti tu i fogli che servono in quel momento, e decidi tu quali tenere e
per quanto tempo: è la **shared memory**, la memoria condivisa.

Nell'altra parte finiscono, senza che nessuno lo decida, i fogli usati di
recente, nel caso servano ancora: è la **cache L1** (*cache* si pronuncia *cash*
e vuol dire ripostiglio; la L sta per *level*, livello, e questo è il primo). Il
separatore si può spostare, ma lo spazio complessivo resta lo stesso: se la tua
parte si allarga, l'altra si restringe.

Il cassetto grande sotto il tavolo è la **cache L2**, il secondo livello: ha la
stessa funzione della L1, ma è più capiente ed è in comune con gli altri tavoli.
In fondo alla stanza c'è l'armadio, il magazzino comune a tutti i tavoli.
Nell'armadio c'è posto per *tutto* il progetto, ma ogni volta che ti serve
qualcosa devi alzarti e attraversare la stanza. È la **memoria globale**, che i
tecnici chiamano **HBM**: tre lettere che stanno per «memoria a banda larga»,
perché è costruita apposta per consegnare moltissimi byte al secondo.

In un altro edificio, infine, c'è il deposito: è la memoria del computer, che
sta dall'altra parte del cavo che collega CPU e GPU (il cavo si chiama
**PCIe**). Il deposito è enorme, ma ogni viaggio fin lì richiede molto tempo, e
per questo ci si va il meno possibile. I dati che servono a tutti, cioè i pesi
del modello, si portano nell'armadio una volta sola e lì restano; il viaggio si
ripete soltanto per i dati nuovi, con un carico per ogni gruppo di esempi da
elaborare. È il trasporto che esegue la riga `.to(device)` del capitolo su
PyTorch.

A quel tavolo lavorano più di mille persone. Le penne, prese una per una, sono
minuscole, ma tutte insieme contengono più numeri di quanti ne stiano sul
ripiano. Su una A100, una scheda da datacenter, le penne di un tavolo
contengono in tutto 256 kilobyte, e il ripiano intero 192. La manciata di
numeri è dunque la parte che spetta al singolo, non il totale, ed è in questo
senso che va letta la piramide.

Chi ha bisogno di più penne di quante gliene stiano in mano non le perde:
appoggia quelle in eccesso sul ripiano, nella parte che si riempie in
automatico, e ogni volta che gli servono deve allungare il braccio per
riprenderle. Oltre un certo punto, quindi, chiedere più penne rallenta il lavoro
invece di accelerarlo, perché una parte crescente del tempo se ne va ad
allungare il braccio.

Più dei nomi, contano le proporzioni fra i tempi. Se prendere la penna che hai
già fra le dita richiede un secondo, cercare fra i fogli sul ripiano ne richiede
una trentina, aprire il cassetto grande un paio di centinaia e attraversare la
stanza fino all'armadio cinquecento; mandare qualcuno al deposito dell'altro
edificio, infine, è un viaggio che dura un'ora. Fra la penna e il deposito il
tempo non raddoppia: diventa migliaia di volte più lungo.

Tutti questi sono tempi di attesa, cioè latenza, e un'attesa si può coprire:
mentre una persona aspetta il foglio che ha chiesto, il vicino lavora sul foglio
che ha già ricevuto, e il tavolo nel suo insieme non si ferma mai.

Per l'armadio, però, conta anche una seconda misura, e questa non si può
coprire. Chi torna dall'armadio non porta un foglio solo ma una bracciata, e il
numero di bracciate che l'armadio riesce a consegnare in un minuto è fissato una
volta per tutte. Se in un minuto arrivano meno fogli di quanti la squadra ne
consuma, i mille seduti al tavolo restano comunque fermi, per quanto siano
bravi. Il numero di fogli che arrivano in un minuto è la banda, e stabilisce la
velocità del lavoro più spesso del numero di persone sedute al tavolo.

Per l'armadio vero, la HBM, la banda è di qualche migliaio di miliardi di byte
al secondo (qualche terabyte al secondo, TB/s); il cavo verso il deposito ne
porta qualche decina di miliardi (decine di gigabyte al secondo, GB/s), cioè da
dieci a cento volte meno. In definitiva, [chi programma una GPU fa lo stesso
lavoro di chi tiene in ordine la scrivania, cioè lascia a portata di mano i
fogli che servono adesso e si sposta per la stanza il meno
possibile]{.pt-matita}.
`````

`````{tab} Superiore
La gerarchia comprende cinque livelli, che elenchiamo dall'alto verso il basso.
Le loro caratteristiche differiscono per ordini di grandezza; le cifre esatte
cambiano da una generazione all'altra, e ciò che conta sono le *proporzioni*.

- **Registri**, privati del singolo thread. Ciascun thread ne ha pochi,
  dell'ordine del kilobyte (il limite architetturale è di 255 registri da 32
  bit, cioè 1020 byte, appena sotto il kilobyte), e li legge con latenza di
  fatto nulla: sono la memoria più veloce del chip. Il dato per thread, però,
  trae in inganno, perché *per SM* il register file è il banco on-chip più
  grande di tutti: 256 KB su A100, contro i 192 KB di L1 e shared messe insieme,
  e sull'intera GPU i registri ammontano a 27 MB. È questa abbondanza
  complessiva, e non la dotazione del singolo thread, a rendere possibile il
  secondo livello di tiling del GEMM, quello nei registri.
- **Shared memory e cache L1**, on-chip, all'interno dello SM, con latenza di
  poche decine di cicli. La shared memory è condivisa dai thread di uno stesso
  blocco e ha una capienza dell'ordine di un centinaio di KB per SM. La sua
  particolarità è che *non* è una cache automatica: la gestisce il
  programmatore, che decide esplicitamente che cosa contiene. La L1, invece, è
  una cache automatica. La piramide disegnata nasconde però che oggi le due sono
  lo stesso banco di SRAM, ripartito fra le due funzioni da un parametro che il
  programmatore imposta (192 KB complessivi per SM su A100, di cui fino a 164
  configurabili come shared; 256 KB su H100). Il banco era unico già con Fermi e
  Kepler, dal 2010; con Maxwell e Pascal le due memorie furono separate, e da
  Volta, nel 2017, sono di nuovo un banco solo.

  Dalla condivisione del banco seguono tre conseguenze pratiche. In primo luogo,
  riservare alla shared memory tutto lo spazio possibile riduce la cache
  disponibile. In secondo luogo, un GEMM ingenuo ottiene un riuso dei dati
  soltanto per caso, e a recuperarlo è la L1, insieme alla L2 e al broadcast
  all'interno del warp. Infine, i registri in eccesso (gli *spill*, che si
  hanno quando un thread richiede più registri di quanti ne abbia a
  disposizione) finiscono nella memoria locale e passano dalla L1, a cui
  sottraggono capienza e banda.
- **Cache L2**, condivisa da tutti gli SM, con una capienza dell'ordine delle
  decine di MB (40 MB su A100) e una latenza di un paio di centinaia di cicli. È
  l'ultimo livello che si trova *dentro* il chip.
- **Memoria globale** (HBM, *High Bandwidth Memory*), off-chip, con una capienza
  di decine di GB e una banda dell'ordine di qualche TB/s, ma con una latenza di
  *centinaia* di cicli. Vi risiedono i tensori, i pesi e le attivazioni.
- **Memoria host**, cioè la RAM di sistema, che si trova al di là del bus PCIe
  che separa CPU e GPU. È il livello più capiente, ma si raggiunge solo
  attraverso quel bus, che consegna qualche decina di GB/s (uno o due ordini di
  grandezza meno della HBM). Il collo di bottiglia è il PCIe e non la RAM, che
  di per sé è molto più veloce, e ogni copia richiede anche un tempo fisso
  di qualche microsecondo. Per questo, come si è visto nella sezione
  {doc}`«Prestazioni e scala» </PyTorch/prestazioni>`, i dati si trasferiscono
  sulla GPU *un batch alla volta*, non un esempio alla volta, e lì restano
  finché servono.

Ogni livello è descritto da due parametri, la latenza e la banda. I warp
nascondono la *latenza*, perché mentre un warp attende la HBM l'hardware ne
esegue un altro, ma non moltiplicano la *banda*. Salendo nella piramide la
banda cresce e la latenza diminuisce. In particolare, la memoria
on-chip (registri, shared) ha una banda superiore di un ordine di grandezza a
quella della HBM, che a sua volta supera di uno o due ordini quella del PCIe.

Quanto alla capienza, invece, la forma a piramide va interpretata con cautela,
perché la memoria diminuisce *per unità che ne dispone* (per thread, per blocco,
per SM, per GPU), non in assoluto. Su A100 la punta della piramide è, per SM,
il banco on-chip più grande; sulla generazione successiva il register file e
il banco di L1 e shared si equivalgono. In nessuno dei due casi il triangolo
rappresenta le capienze totali: indica correttamente quanto sia scarsa la
memoria per chi la usa, non quanta ce ne sia a ciascun livello.

In sintesi, [tenere il lavoro il più in alto possibile nella piramide è l'intera
arte dell'ottimizzazione su GPU]{.pt-matita}.
`````

## Accessi coalescenti: leggere in fila

Per sfruttare la banda non basta sapere *dove* stanno i dati: conta anche *come*
li si richiede. Un dettaglio dell'accesso alla memoria può infatti sprecare i
sette ottavi della banda senza che nessuno se ne accorga. La memoria non
consegna un byte alla volta, ma blocchi di indirizzi vicini; per questo
[richiedere numeri consecutivi è molto più rapido che richiedere gli stessi
numeri sparsi]{.pt-matita}.

Quando i 32 thread di un warp richiedono indirizzi contigui, l'hardware fonde le
loro richieste in poche consegne piene. Il fenomeno prende il nome da questa
fusione: si chiama **coalescenza** degli accessi (*coalescing*), dal verbo
*coalescere*, che si dice di due gocce quando diventano una sola.

`````{tab} Elementare
Un fattorino deve consegnare 32 pacchi con un furgone che ne carica otto per
volta. Il magazzino, però, impone una regola: a ogni giro il furgone può
scaricare in una via sola, e ogni via ha esattamente otto numeri civici. Se i 32
indirizzi sono consecutivi, occupano quattro vie, e al fattorino bastano quattro
giri, ciascuno con il furgone pieno: otto pacchi e otto consegne per giro.

Se invece i 32 indirizzi sono sparsi ai quattro angoli della città, a ogni giro
il furgone consegna un pacco solo e viaggia con sette posti vuoti: per
consegnare gli stessi 32 pacchi servono 32 giri. Il lavoro utile è identico, ma
i viaggi sono 32 invece di 4, cioè otto volte tanti, e il fattore otto viene
dai posti del furgone.

La memoria di una GPU funziona allo stesso modo, e nessuno dei due numeri è
inventato. I pacchi sono 32 perché la GPU è costruita così: tanti sono i
lavoratori di un plotone, che agiscono insieme e chiedono ciascuno il proprio
dato. Il furgone porta otto numeri perché la memoria consegna a blocchi da 32
byte, e in ogni blocco stanno esattamente otto numeri da quattro byte. Se i 32
lavoratori di un plotone chiedono dati contigui, l'hardware li serve con
quattro consegne piene; se li chiedono sparsi, deve fare una consegna quasi
vuota per ciascuno, e gran parte della banda va sprecata. La regola del
magazzino, infine, dipende da come sono fatti i collegamenti dentro il chip, e
non si può cambiare.

In pratica conviene disporre i dati in modo che lavoratori vicini leggano
posizioni vicine, e questa regola si viola facilmente anche senza
accorgersene. Prendi un elenco di schede, una per persona, ciascuna con tre
numeri scritti uno accanto all'altro: altezza, peso ed età. Se ognuno dei 32
lavoratori vuole soltanto l'altezza della propria scheda, le altezze si trovano
a tre posti di distanza l'una dall'altra: i 32 pacchi occupano allora dodici vie
invece di quattro, e il furgone viaggia con due posti vuoti su tre. Se
invece tutte le altezze stanno in un elenco a parte, e i pesi e le età in altri
due, i giri tornano a essere quattro.
`````

`````{tab} Superiore
La memoria globale trasferisce i dati in **segmenti** di indirizzi contigui da
32 byte. Sulle schede NVIDIA con compute capability 6.0 o superiore, gli accessi
concorrenti dei thread di un warp si fondono in tante transazioni quanti sono i
segmenti da 32 byte necessari a soddisfarli. Consideriamo un warp di 32 thread
che legge un vettore di `float32` (4 byte ciascuno).

- *Accesso coalescente*: i thread leggono 32 elementi consecutivi, cioè
  $32 \times 4 = 128$ byte contigui. Servono $128 / 32 = 4$ segmenti, con 128
  byte trasferiti e 128 utili: l'efficienza è del 100%.
- *Accesso sparso*: con un passo (*stride*) tale che ogni thread cada in un
  segmento diverso, servono 32 segmenti da 32 byte, cioè $32 \times 32 = 1024$
  byte trasferiti per consegnare gli stessi 128 byte utili. L'efficienza scende
  al 12,5%, cioè si spreca un fattore $8\times$ di banda.

L'efficienza è il rapporto $\text{byte utili} / \text{byte trasferiti}$. In
generale, su un carico limitato dalla banda, un fattore 8 di traffico sprecato
diventa un fattore 8 di tempo. Per questo motivo la disposizione di un tensore
in memoria (il suo *layout*, cioè l'ordine `row-major` di righe e colonne) e
l'indice con cui ogni thread vi accede stabiliscono spesso se un kernel sfrutta
appieno la GPU o la lascia in gran parte inattiva.

Un caso molto comune di accesso sparso è la disposizione detta *array of
structures*, un array di strutture. Leggere il campo `x` di un vettore di
`struct {float x, y, z;}`, ad esempio, comporta un passo di 12 byte: un warp
tocca 12 segmenti (384 byte) per 128 byte utili, con un'efficienza del 33%. La
disposizione *structure of arrays*, con un array per ciascun campo, riporta
l'accesso a 4 segmenti.

Si noti che il 12,5% dell'accesso sparso è il caso peggiore. Quando warp vicini
rileggono a breve distanza di tempo gli stessi segmenti, come accade con un
accesso contiguo ma disallineato, le cache recuperano una parte dello spreco;
con un passo largo, invece, si arriva a un segmento per thread.
`````

## Caricare una volta, servire in tanti

Esiste un secondo modo di risparmiare banda, complementare al primo: evitare di
rileggere dalla HBM i dati che servono più volte. Se un blocco di dati verrà
usato da molti thread, conviene portarlo *una sola volta* nella shared memory e
da lì distribuirlo a tutti.

L'esempio più chiaro di questo principio è FlashAttention, il metodo con cui
oggi si calcolano i confronti fra le parole di un testo all'interno di un
modello linguistico, descritto per esteso nella {doc}`sezione sulla
FlashAttention </GPU/flash-attention>`. FlashAttention non esegue *meno*
operazioni del metodo che sostituisce, ma altrettante, e in un passaggio
addirittura qualcuna in più: è molte volte più veloce soltanto perché sposta
molti meno byte.

`````{tab} Elementare
La squadra deve consultare decine di volte lo stesso manuale, e può farlo in due
modi. Nel primo, poco furbo, ognuno corre in magazzino ogni volta che gli serve,
prende una copia, la legge e la riporta. Nel secondo, molto più sensato,
all'inizio si porta *una* copia sul tavolo comune, e tutti la consultano lì, a
portata di mano, per tutto il tempo. Così il viaggio in magazzino, cioè la
lettura dalla memoria lontana, si fa una volta sola invece di decine di volte:
con trenta consultazioni e un solo viaggio, la strada percorsa si riduce a un
trentesimo.

Il tavolo comune, poi, non si riempie in automatico, ed è questo il suo
vantaggio: qualcuno sceglie che cosa metterci e quando toglierlo per fare
posto al pezzo successivo. Il principio «carica una volta, riusa in tanti» è il
segreto di quasi tutti i kernel veloci, e sarà il cuore della {doc}`sezione
sulla moltiplicazione fra matrici <gemm-e-tensor-core>`. Un kernel è il piccolo
programma che gira sulla GPU, quello che tutti i lavoratori eseguono insieme,
ciascuno sul proprio pezzo di dati; gli è dedicata la {doc}`sezione sui kernel
<kernel-e-cuda>`.

Su quel tavolo vale però una regola, e chi la ignora perde ciò che aveva
appena guadagnato. Il piano del tavolo è organizzato come uno scaffale con
trentadue caselle, e le pagine vi si distribuiscono a rotazione: la prima nella
prima casella, la seconda nella seconda, e così via fino alla trentaduesima; poi
si ricomincia dalla prima casella. Solo una persona alla volta può aprire una
casella.

Se i trentadue lavoratori di un plotone chiedono pagine che stanno in
trentadue caselle diverse, si servono tutti nello stesso istante. Se invece
chiedono pagine diverse che stanno nella stessa casella, devono mettersi in
fila: se sono in due, servono due turni; se sono tutti e trentadue sulla stessa
casella, servono trentadue turni, e del vantaggio di avere il manuale sul
tavolo resta ben poco. I tecnici chiamano questa fila *bank conflict*, perché
dentro una GPU le caselle si chiamano banchi. C'è un'eccezione: quando tutti
vogliono la *stessa* pagina, una persona la legge ad alta voce e tutti la
sentono insieme.

Sul tavolo c'è una tabella in cui ogni riga è larga trentadue pagine. Se il
plotone la legge di seguito, riga per riga, la fila non si forma, perché
pagine vicine stanno in caselle vicine. Se invece la legge per colonne, tutte
le pagine di una colonna finiscono nella stessa casella, e per una sola lettura
servono trentadue turni.

Il rimedio sembra uno scherzo, eppure funziona: in fondo a ogni riga della
tabella si lascia una casella vuota, così che la riga sia larga trentatré invece
di trentadue. In questo modo ogni riga slitta di una casella rispetto alla
precedente, le pagine di una colonna si distribuiscono su tutte le caselle, e la
fila sparisce. Si spreca un trentatreesimo dello scaffale, e in cambio la
lettura di una colonna diventa trentadue volte più veloce.
`````

`````{tab} Superiore
La grandezza che misura questo guadagno è il **fattore di riuso**: il numero di
volte in cui un dato caricato in shared memory viene letto dai thread del blocco
prima di essere scartato. Se un dato si carica una volta e si usa $r$ volte, il
traffico verso la HBM per quel dato si divide per $r$. Ridurre i byte spostati a
parità di operazioni è ciò che porta un kernel dal regime *memory-bound* verso
quello *compute-bound*.

Per questo il programmatore gestisce direttamente la shared memory: a
differenza di quanto avviene con una cache automatica, è chi scrive il kernel
a decidere quale tessera trattenere e per quanto tempo, adattando il riuso alla
struttura del calcolo. Questo controllo rende però il codice più complesso, ed
è il motivo per cui i kernel ad alte prestazioni si scrivono a mano (o li
genera un compilatore come Triton).

Oltre alla complessità, la shared memory presenta un secondo inconveniente,
analogo alla coalescenza ma un livello più in alto nella piramide. È divisa in
32 banchi da 32 bit, e parole consecutive sono assegnate a banchi consecutivi. I
banchi sono tanti quanti i thread di un warp, in modo che, nel caso favorevole,
ciascun thread acceda a un banco diverso e i 32 accessi siano serviti insieme.

Se invece più thread dello stesso warp richiedono parole *diverse* dello stesso
banco, si ha un **bank conflict**: l'hardware suddivide la richiesta in tante
richieste prive di conflitto quante ne servono, e la banda effettiva si divide
per quel numero, fino a $32\times$ nel caso peggiore. Fa eccezione il caso in
cui i thread richiedono la *stessa* parola: l'hardware la serve a tutti in
broadcast, senza costi aggiuntivi.

Nel tiling classico del GEMM il problema non si pone, perché la tessera di
$\mathbf{A}$ si legge in broadcast e quella di $\mathbf{B}$ per parole
consecutive. Non per questo l'avvertenza è superflua: quello è il caso
favorevole, mentre ogni variante che percorre una tessera *per colonna* (una
trasposta, il caricamento dei frammenti per i tensor core, la tessera di
$\mathbf{K}^\top$ in FlashAttention) ricade nel caso sfavorevole.

Il rimedio canonico richiede una sola riga di codice: si dichiara la tessera con
una colonna in più (`[32][33]` invece di `[32][32]`). In questo modo l'indirizzo
di ogni riga slitta di un banco, e gli elementi di una colonna non ricadono più
tutti sullo stesso banco.
`````

Si porta in shared memory un pezzo di dati, lo si fa usare a tutti i thread del
blocco, e solo allora si passa al pezzo successivo. Questo schema si chiama
**tiling**, cioè «piastrellatura», perché i dati si suddividono in tessere come
un pavimento (in inglese una tessera è un *tile*, e nel codice gli oggetti
conservano questo nome). Il tiling è il motore del prodotto fra matrici,
l'operazione che concentra quasi tutta l'aritmetica di una rete. A questo
prodotto è dedicata la {doc}`sezione sul GEMM <gemm-e-tensor-core>`, dove GEMM
è il nome (*GEneral Matrix Multiply*) che gli danno le librerie di calcolo. In
definitiva, [la shared memory esiste per rendere possibile questo
riuso]{.pt-matita}.

## Il modello roofline: limitati dalle operazioni o dai byte?

Vogliamo ora riunire i due limiti, cioè quanto la GPU sa calcolare e quanti
byte le arrivano, in un unico quadro. Lo strumento per farlo si chiama
**roofline**, cioè «linea del tetto», e viene da un lavoro del 2009 di Williams,
Waterman e Patterson {cite}`williams2009roofline`. Il titolo dell'articolo lo
presenta come «un modello visuale illuminante delle prestazioni», e la
definizione è meritata: il roofline riassume in un solo grafico la ragione per
cui un programma è veloce o lento ({numref}`fig-roofline`).

Il modello si basa su una sola grandezza, l’**intensità aritmetica**
(*arithmetic intensity*), cioè il numero di operazioni eseguite per ogni byte
spostato dalla memoria. Si misura in FLOP per byte, dove un FLOP è
un'operazione elementare, una moltiplicazione o una somma. Con poche operazioni
per molti byte il programma passa la maggior parte del tempo ad aspettare i
dati; con molte operazioni per pochi byte i dati arrivano in quantità
sufficiente, e il limite è soltanto la velocità di calcolo.

Nel primo caso il programma si dice **memory-bound**, alla lettera «legato alla
memoria», e il tempo di esecuzione dipende dalla banda; nel secondo si dice
**compute-bound**, «legato al calcolo», e il tempo dipende dal picco di
operazioni al secondo.

```{figure} ../figures/roofline.svg
:name: fig-roofline
:alt: Grafico roofline in scala logaritmica. L'asse orizzontale è l'intensità aritmetica (FLOP per byte), il verticale la prestazione raggiungibile (FLOP/s). Il tetto ha un tratto inclinato a sinistra, il cui pendio è la banda di memoria, e un tratto orizzontale a destra, il picco di calcolo; si incontrano nel ginocchio. A sinistra del ginocchio i kernel sono memory-bound, a destra compute-bound. Una somma vettoriale a intensità circa un dodicesimo cade in basso a sinistra; un GEMM grande cade sul tetto piatto a destra. Una freccia mostra che la fusione dei kernel alza l'intensità, spostando l'operazione verso destra.
:width: 90%

Come si legge il roofline. L'asse orizzontale riporta quante operazioni si
eseguono per ogni byte portato dalla memoria: più a destra, più operazioni.
L'asse verticale riporta la velocità che se ne ottiene. Il «tetto» ha due falde:
quella inclinata a sinistra è il limite imposto dalla banda, quella piatta a
destra è la velocità massima di calcolo della scheda, che non si può superare in
nessun modo. Il punto in cui le due falde si incontrano, dove il tetto cambia
pendenza come una gamba che si piega, si chiama **ginocchio**. Un calcolo che
cade a sinistra del ginocchio è limitato dalla memoria (*memory-bound*), uno che
cade a destra è limitato dal calcolo (*compute-bound*). Fondere più operazioni
in una sola alza l'intensità aritmetica e sposta l'operazione verso destra.
```

`````{tab} Elementare
In una cucina la velocità con cui escono i piatti dipende da due cose: dalla
bravura dei cuochi e dalla rapidità con cui arrivano gli ingredienti dal
magazzino. I cuochi sono le unità di calcolo e il magazzino è la memoria grande
della scheda; i piatti escono alla velocità del più lento dei due.

Una ricetta che richiede pochissima preparazione e moltissimi ingredienti, come
aprire mille scatolette e svuotarle in una ciotola, lascia i cuochi fermi ad
aspettare il carico successivo. In questo caso il limite è il magazzino, e si
dice *memory-bound*. Un brodo che sobbolle per ore, invece, richiede ore di
lavoro su pochi ingredienti: quelli che ci sono bastano ampiamente, e conta
soltanto la bravura dei cuochi, cioè si è *compute-bound*.

Il roofline è il grafico che indica, per ogni ricetta, quale delle due parti ti
blocca, e per leggerlo basta una misura: quanti conti fai per ogni byte che ti
sei fatto portare.

Prendi due lunghe liste di numeri da sommare. Per ogni somma il fattorino porta
i due addendi e riporta indietro il risultato, cioè tre numeri da quattro byte
ciascuno: dodici byte per *un* conto. Si fa un dodicesimo di conto per ogni
byte, e il limite è interamente il magazzino.

Ora i numeri da moltiplicare sono due tabelloni quadrati, con quattromila numeri
per lato. Il fattorino deve spostare tre tabelloni: porta i due da moltiplicare
e riporta indietro quello del risultato, in tutto 48 milioni di numeri, cioè
192 milioni di byte.
Per ciascuna delle 16 milioni di caselle del risultato i cuochi fanno
quattromila moltiplicazioni e altrettante somme, per un totale di 128 miliardi
di conti. Dividendo i conti per i byte si ottengono quasi settecento conti per
ogni byte portato, e il magazzino smette di essere il problema.

Quel settecento, però, presuppone che ogni ingrediente entri in cucina una volta
sola, cioè che tutti gli ingredienti stiano sul tavolo accanto ai cuochi mentre
lavorano. Tabelloni di quelle dimensioni non stanno sul tavolo, e si devono
fare altri viaggi: settecento è il massimo a cui si può sperare di
arrivare. Se la moltiplicazione si fa nel modo più ingenuo, una casella alla
volta, resta lontanissima da quel massimo; quanto la cucina vera vi si avvicini
dipende da come organizza il lavoro, ed è il tema della sezione sulla
moltiplicazione fra matrici.

Fra i due casi c'è il punto di pareggio, il ginocchio, che su una scheda di
qualche anno fa si trova intorno ai dieci conti per byte: sotto il ginocchio
comanda il magazzino, sopra comandano i cuochi. Questo numero non è fisso, e si
sposta sempre nella stessa direzione, verso l'alto. Se accendi i *tensor core*,
le unità costruite apposta per moltiplicare due tabelloni, il pareggio sale
oltre i centocinquanta conti per byte, perché i cuochi sono diventati sedici
volte più veloci mentre il magazzino consegna alla stessa velocità di prima. Per
chi sta sotto il ginocchio il rimedio è [fare più conti con gli stessi
ingredienti prima di rimandarli indietro]{.pt-matita}.
`````

`````{tab} Superiore
Formalizziamo il modello. Siano $I$ l'intensità aritmetica in FLOP/byte, $B$ la
banda di memoria in byte/s e $P_\text{picco}$ il picco di calcolo in FLOP/s. La
prestazione raggiungibile è

$$
P(I) = \min\big(P_\text{picco},\; B \cdot I\big),
$$

dove il primo termine è il **tetto di calcolo**, orizzontale perché nessun
programma può superare il picco di FLOP dell'hardware. Il secondo è il **tetto
di banda**, inclinato perché con banda $B$ un programma che sposta molti byte
per poche operazioni non può andare più veloce di $B \cdot I$. I due tetti si
incontrano nel ginocchio

$$
I^\star = \frac{P_\text{picco}}{B},
$$

che è l'intensità di pareggio. A sinistra del ginocchio ($I < I^\star$) domina
la banda, e si è memory-bound; a destra ($I > I^\star$) domina il calcolo, e si
è compute-bound.

Dietro il $\min$ c'è un modello del tempo di esecuzione,
$t = \max(F / P_\text{picco},\; Q / B)$ per $F$ FLOP e $Q$ byte spostati, con
$I = F/Q$, che si regge su tre ipotesi. La prima è che calcolo e trasferimento
si sovrappongano del tutto: senza sovrapposizione il tempo è la somma dei due, e
per $I = I^\star$ la prestazione si dimezza. La seconda è che gli accessi in
volo siano abbastanza numerosi da saturare la banda, come richiede la legge di
Little vista nella sezione sull'architettura. La terza è che $Q$ sia contato su
un solo livello della piramide: ogni livello, infatti, ha il suo roofline, e
lo stesso kernel può essere compute-bound rispetto alla HBM e memory-bound
rispetto alla shared memory {cite}`williams2009roofline`.

Nell'articolo di Williams e colleghi il ginocchio si chiama *ridge point* e
l'intensità *operational intensity*. Gli autori la calcolano sui soli byte che
arrivano alla DRAM dopo il filtro delle cache, e scelgono quel nome per
distinguerla dall’*arithmetic intensity*, che contava il traffico fra il
processore e le cache. Nella letteratura sulle GPU il termine corrente è invece
*arithmetic intensity*, calcolata sul livello di memoria che interessa.

I tetti sono valori nominali. La banda che un kernel sostiene in pratica è
inferiore a quella dichiarata dal costruttore, quindi i tempi ricavati dalle
schede tecniche (come i millisecondi del GEMM nella sezione dedicata) sono
ottimistici, e il roofline di un kernel reale si misura con uno strumento di
profilazione, come Nsight Compute per le schede NVIDIA.

Il ginocchio non è unico: dipende dalle unità di calcolo che si usano, e sulla
stessa scheda ce n'è più d'uno. Su una A100 80 GB PCIe (architettura del
2020, banda $1{,}935$ TB/s), ad esempio, con i CUDA core in `float32` il
ginocchio è a $19{,}5/1{,}935 \approx 10$ FLOP/byte, mentre con i tensor core in
`float16` è a $312/1{,}935 \approx 161$; su una H100 SXM (architettura del 2022,
banda $3{,}35$ TB/s) si passa da $67/3{,}35 = 20$ a $989/3{,}35 \approx 295$.

Un calcolo a destra del primo ginocchio può stare ben a sinistra del secondo,
e con la mezza precisione il ginocchio che conta è il secondo. In `float16`,
però, anche i byte da spostare si dimezzano: l'intensità del programma
raddoppia e si avvicina anch'essa al ginocchio. Tenendo conto dei due
spostamenti, il divario che resta è la metà di quello che il rapporto fra i
due ginocchi farebbe pensare.

Consideriamo due esempi concreti, con dati in `float32` (4 byte):

- **Somma elemento-per-elemento** $z = x + y$. Per ogni elemento di uscita si
  esegue 1 FLOP (la somma) e si spostano $3 \times 4 = 12$ byte, perché si
  leggono $x$ e $y$ e si scrive $z$. L'intensità è $I = 1/12 \approx 0{,}08$
  FLOP/byte, molto bassa, e l'operazione è nettamente memory-bound: con un
  ginocchio a 10 FLOP/byte usa meno dell’1% del picco di calcolo.
- **GEMM grande** $\mathbf{C} = \mathbf{A}\mathbf{B}$ con matrici $n \times n$.
  Servono circa $2n^3$ FLOP e, *con riuso perfetto*, $3 n^2 \times 4 = 12 n^2$
  byte, per un'intensità $I = n/6$ FLOP/byte che cresce con $n$: per $n = 4096$
  vale circa 680 FLOP/byte, e l'operazione è nettamente compute-bound. Per
  «riuso perfetto» s'intende che ogni elemento di $\mathbf{A}$ e $\mathbf{B}$ si
  legge *una volta sola*, e questo richiede di tenere in memoria veloce almeno
  una delle due matrici per intero, più una riga dell'altra. Per $n = 4096$ in
  `float32` ogni matrice occupa 64 MiB, mentre l'unico banco on-chip a cui
  può accedere qualsiasi tessera è la cache L2, che su una H100 è di 50 MB.
  Shared memory e registri, infatti, sono ripartiti per SM e per blocco, e
  sommarli al totale darebbe una capienza che nessun calcolo può usare.
  Quell’$n/6$ è quindi un limite ideale, non un traguardo. La {doc}`sezione sul
  GEMM <gemm-e-tensor-core>` riprenderà questo calcolo per mostrare fin dove si
  arriva in pratica, e perché non serve arrivare al limite.

Ne segue *perché* la kernel fusion conviene: [fondere tre operazioni
elemento-per-elemento in un solo kernel significa leggere gli input una volta e
scrivere l'output una volta invece di tre]{.pt-matita}, cioè spostare meno byte
a parità di FLOP, con un'intensità $I$ più alta. Sul roofline l'operazione si
sposta verso destra, dal tetto di banda verso il tetto di calcolo. I tensor
core, d'altra parte, alzano $P_\text{picco}$ di un ordine di grandezza, e così
spostano il ginocchio a destra e rendono *ancora più* facile ritrovarsi
memory-bound. Per questo, con i tensor core, le prestazioni dipendono sempre più
dai byte spostati e sempre meno dai FLOP.
`````

Ogni tecnica di ottimizzazione che segue si interpreta sul roofline. Il tiling
del prodotto fra matrici alza l'intensità aritmetica, cioè sposta verso
destra il punto che rappresenta il calcolo. La stessa idea è alla base di
FlashAttention {cite}`dao2022flashattention`, che la applica all'attenzione, il
meccanismo con cui i modelli linguistici confrontano ogni parola di un testo con
tutte le altre: FlashAttention riorganizza il calcolo in modo da non scrivere
mai in memoria la tabella di quei confronti. Le tecniche hanno nomi diversi, ma
la domanda da porsi è sempre la stessa: quante operazioni si eseguono per ogni
byte spostato?

## Portare il calcolo dove stanno i dati

Le tecniche viste finora modificano il programma perché esegua più operazioni
per ogni byte portato. L'approccio opposto lascia il programma com'è e modifica
l'hardware: le unità di calcolo si collocano dentro la memoria, o subito
accanto, così che i dati non debbano più attraversare il collegamento fra la
memoria e il processore che esegue i calcoli. Questo approccio si chiama
**elaborazione in memoria** (*processing-in-memory*, PIM). Nella forma più
spinta, a calcolare sono le celle stesse che conservano i bit; nella forma più
diffusa, il calcolo *vicino* alla memoria (*near-memory computing*), le unità di
calcolo stanno su una piastrina di silicio unita a quelle della memoria.

Un esempio del secondo tipo, progettato per le reti neurali, è il Neurocube
{cite}`kim2016neurocube`, rappresentato nella {numref}`fig-neurocube-pila`. Il
Neurocube era integrato in una memoria costruita a piani, l’*Hybrid Memory
Cube*, oggi fuori produzione (il meccanismo è passato ad altre memorie). Questa
memoria è formata da più piastrine di memoria, i *die*, impilate una sull'altra
e attraversate da collegamenti verticali; sotto di esse si trova uno strato di
circuiti che le governa, detto strato logico. La pila è divisa in colonne
indipendenti, i *vault*, e nello strato alla base il Neurocube colloca un
elemento di calcolo per ogni colonna.

```{figure} ../figures/neurocube-pila.svg
:name: fig-neurocube-pila
:alt: Vista di fianco di una pila di memoria Hybrid Memory Cube con il Neurocube. Quattro die di DRAM sono impilati uno sopra l'altro e divisi in colonne verticali, i vault, dei sedici ne sono disegnati quattro; uno è evidenziato. Vie verticali attraverso il silicio (TSV) collegano ogni colonna allo strato logico alla base, dove sta un elemento di calcolo (PE) per ciascun vault. A sinistra, fuori dalla pila, il processore è collegato allo strato logico da un collegamento, che porta la configurazione di ogni strato ma non i dati di ogni conto.
:width: 85%

Il Neurocube nello strato logico di un Hybrid Memory Cube: sopra, i die di
DRAM divisi in vault; sotto, un elemento di calcolo per vault, che legge la
propria colonna senza passare dal processore. Dal processore arriva solo la
configurazione, una volta per ogni strato della rete neurale.
```

`````{tab} Elementare

Con la ricetta delle mille scatolette i cuochi restavano fermi ad aspettare il
fattorino. Invece di riscrivere la ricetta perché faccia più conti con gli
stessi ingredienti, si possono mandare alcuni aiutanti a lavorare dentro il
magazzino. Il magazzino è un palazzo di quattro piani, e ogni corsia è una
colonna di scaffali che attraversa tutti i piani, con il suo montacarichi. Al
piano terra, alla base di ogni colonna, lavora un aiutante con un piccolo banco:
apre le scatolette lì dove si trovano, e manda in cucina, cioè al processore,
soltanto il risultato.

In questo modo il fattorino fa molti meno viaggi, e le corsie lavorano in
parallelo, ciascuna con il suo aiutante. Tutte insieme, però, le corsie non
aprono più scatolette al minuto di quante il fattorino ne porterebbe in cucina:
[il guadagno sta nella strada che ogni scatoletta non deve più percorrere, e
nella fatica che quella strada richiedeva]{.pt-matita}, cioè nell'energia che il
viaggio consuma. Intanto i cuochi restano liberi per il resto del lavoro.

Gli aiutanti del magazzino, però, non sono cuochi come quelli della cucina.
Hanno banchi piccoli e attrezzi semplici, e soprattutto non devono scaldare
l'ambiente, perché il magazzino è una cella frigorifera: se la temperatura sale,
gli alimenti si deteriorano prima e vanno controllati più spesso, e questo
lavoro toglie tempo a tutto il resto. Per questo nel magazzino si fanno soltanto
lavori semplici e ripetitivi, mentre i piatti elaborati restano in cucina.

Ogni aiutante deve trovare nella propria corsia quello che gli serve: se deve
andare a prendere le scatolette in un'altra corsia, si torna a camminare.
Questo modo di lavorare, poi, non conviene per tutte le ricette. Per il brodo
che sobbolle su pochi ingredienti gli aiutanti non servono, perché lì il collo
di bottiglia erano già i cuochi, e sui banchi piccoli del magazzino quel lavoro
anzi sarebbe più lento.

Cambia, infine, anche il modo in cui si danno gli ordini. In cucina ogni
ingrediente arriva perché qualcuno lo ha chiesto; nel magazzino, invece,
l'aiutante riceve la ricetta una volta sola e sa già quale scaffale aprire dopo,
senza aspettare un ordine per ogni scatoletta, che richiederebbe ogni volta un
viaggio dalla cucina.

`````

`````{tab} Superiore

Nell’*Hybrid Memory Cube* (HMC) le vie verticali attraverso il silicio
(*through-silicon via*, TSV) collegano i die di DRAM allo strato logico. La
memoria è divisa in sedici *vault*, colonne verticali della pila, ciascuna con
il proprio controllore nello strato logico. A ogni vault è collegato un elemento
di calcolo che, nel progetto valutato, è composto da sedici unità di
moltiplicazione e accumulo in virgola fissa a 16 bit. I dati di ogni operazione
non attraversano più i collegamenti seriali verso il processore, e i sedici
vault si leggono in parallelo.

Il meccanismo su cui si regge il Neurocube è il *programmable neurosequence
generator*: l'host scrive la descrizione della rete nei registri di
configurazione una volta per ogni strato, e da quel momento è l'hardware a
generare la sequenza degli indirizzi, senza un'istruzione per ogni accesso. Gli
autori chiamano questo modo di operare calcolo *memory-centric*, perché a
guidarlo è la memoria e non un programma.

Sul roofline il calcolo in memoria può alzare il tratto inclinato, perché cambia
il collegamento sul quale si contano i byte: se molte unità leggono in
parallelo, ciascuna dal proprio banco, la banda complessiva cresce con il loro
numero.

Nel Neurocube, però, questo non accade. I sedici vault, a 10 GB/s ciascuno,
forniscono in tutto 160 GB/s, e i collegamenti esterni ne trasportano fino a 320
(il valore si ricava dalla Tabella I del lavoro moltiplicando la banda per
canale per il numero di canali; il sistema valutato ha quattro canali, che
portano 160 GB/s).
[Il guadagno, quindi, è in energia e non in banda]{.pt-matita}: nella stessa
tabella un bit che sale lungo le TSV costa 3,7 pJ, uno che esce dai collegamenti
esterni 10, e la potenza è il vincolo di tutta la pila. Il vantaggio sta nel non
far viaggiare ogni dato fino al processore, che resta libero e riceve solo la
configurazione.

Per un kernel a sinistra del ginocchio, come un prodotto matrice-vettore o
un'operazione elemento per elemento, il calcolo in memoria è la soluzione
adatta; per un GEMM grande, già limitato dal calcolo, non serve, e anzi le unità
semplici della memoria lo rallenterebbero. Questa conclusione è un'inferenza dal
modello, ma è coerente con le misure su un sistema commerciale dello stesso
genere, con i processori sul die della DRAM (UPMEM): lì i carichi per cui il
calcolo in memoria conviene sono quelli limitati dalla memoria, con aritmetica
semplice e poca comunicazione fra le unità {cite}`gomezluna2021benchmarking`.

I limiti di questo approccio sono di due tipi, fisici e di programmazione. La
logica sotto la pila riscalda la DRAM, che a temperatura più alta trattiene la
carica per meno tempo e va rinfrescata più spesso: è quindi il bilancio termico
a stabilire quanta logica si possa integrare. Lo strato logico ha poi a
disposizione un'area e una potenza limitate, e per questo usa unità semplici.

Sul piano della programmazione, i dati vanno distribuiti fra i vault in modo che
ciascuno lavori su ciò che contiene: spostarli da un vault all'altro richiede
infatti di attraversare la rete sul die logico, e nell'articolo questo traffico
laterale fa perdere fino a un sesto della velocità sugli strati densi. Gli
autori lo evitano duplicando in ogni vault i dati di confine, a scapito della
capacità di memoria.

`````

Il calcolo in memoria è particolarmente interessante per uno strato lineare
applicato a pochi vettori alla volta. Uno strato lineare, il mattone delle reti,
moltiplica un vettore, cioè una lista di numeri, per una matrice di pesi.
Pochi vettori alla volta attraversano lo strato quando un modello di linguaggio
genera il testo una parola dopo l'altra, dove ogni parola è un vettore. Con un
vettore solo, ogni peso arriva dalla memoria, serve per una moltiplicazione e
una somma, e poi non serve più: l'operazione finisce sul fondo del roofline. Con
molti vettori insieme, invece, ogni peso arrivato serve molte volte.

In simboli, per $\mathbf{Y} = \mathbf{X}\mathbf{W}$ con $\mathbf{X} \in
\mathbb{R}^{b \times n}$ e $\mathbf{W} \in \mathbb{R}^{n \times n}$, le
operazioni sono $2bn^2$ e i byte, a due byte per numero, sono $2(n^2 + 2nb)$.
L'intensità è quindi $I(b) = bn/(n + 2b)$, dove $n$ è la larghezza dello strato
e $b$ il numero di vettori che passano insieme; vale circa 1 per $b = 1$ e non
supera mai $n/2$. Ecco come cresce con $b$, in `float16`, rispetto al ginocchio
di una scheda NVIDIA A100 con i tensor core accesi, che vale poco più di 161
operazioni per byte.

```python
from math import ceil

n = 4096                              # uno strato lineare con una matrice di pesi n x n
ginocchio = 312e12 / 1.935e12         # A100 80 GB PCIe, tensor core in float16
for b in (1, 8, 64, 512):             # quanti vettori passano insieme per lo strato
    flop = 2 * n * n * b              # una moltiplicazione e una somma per peso e vettore
    byte = 2 * (n * n + 2 * n * b)    # pesi, vettori in ingresso e in uscita, 2 byte l'uno
    intensita = flop / byte
    print(f"b = {b:3}: {intensita:6.1f} FLOP per byte, "
          f"{min(1, intensita / ginocchio):6.1%} del picco di calcolo al massimo")
# il pareggio: I(b) = b n / (n + 2 b) raggiunge il ginocchio per b = g n / (n - 2 g)
print(f"ginocchio a {ginocchio:.0f} FLOP per byte: lo si supera da b = "
      f"{ceil(ginocchio * n / (n - 2 * ginocchio))} vettori in su")
```

```text
b =   1:    1.0 FLOP per byte,   0.6% del picco di calcolo al massimo
b =   8:    8.0 FLOP per byte,   4.9% del picco di calcolo al massimo
b =  64:   62.1 FLOP per byte,  38.5% del picco di calcolo al massimo
b = 512:  409.6 FLOP per byte, 100.0% del picco di calcolo al massimo
ginocchio a 161 FLOP per byte: lo si supera da b = 176 vettori in su
```

Con un vettore solo l'intensità è di un'operazione per byte, e al massimo si usa
lo $0{,}6\%$ del picco; l'intensità supera il ginocchio solo da centosettantasei
vettori insieme in su. Il vettore singolo è quindi il caso in cui portare il
calcolo dentro la memoria è più vantaggioso. L'alternativa, per chi offre un
modello di linguaggio come servizio, è raccogliere in lotti le richieste di
molti utenti, così che ogni peso arrivato serva a molti vettori. La
sezione {doc}`«Starci non è rispondere» </Efficienza/far-rispondere-in-fretta>`
del capitolo sull'efficienza riprende questo calcolo per un modello che scrive
una parola alla volta.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il collo di bottiglia di una GPU, più spesso dei calcoli, è il trasporto dei
  numeri. Tenere al lavoro molti gruppi nasconde le attese (la latenza), ma non
  fa arrivare i dati più in fretta: il numero di dati che la memoria consegna in
  un secondo (la banda) è un limite che non si può alzare. Le due misure vanno
  tenute distinte, perché la prima si può coprire e la seconda no.
- La memoria è come una scrivania: la penna in mano (i *registri*, personali e
  minuscoli), i fogli sul ripiano (la *shared memory*, il tavolo
  della squadra), il cassetto grande (la *cache L2*), l'armadio dall'altra parte
  della stanza (la memoria grande della scheda, la *HBM*, che nelle altre scene
  è «il magazzino» o «la dispensa») e il deposito in un altro edificio (la
  memoria del computer, dove si va con `.to(device)`). Fra la penna e il
  deposito la distanza non è il doppio, ma migliaia di volte tanto.
- Non conta solo dove stanno i dati, ma anche come si chiedono. Trentadue pacchi
  a indirizzi consecutivi si consegnano in quattro giri con il furgone pieno;
  gli stessi trentadue pacchi sparsi per la città richiedono trentadue viaggi
  quasi vuoti, cioè otto volte il tempo per lo stesso lavoro. Per questo
  conviene disporre i dati in modo che lavoratori vicini leggano posti vicini:
  ad esempio un elenco per ogni campo, invece di schede con tutti i campi uno
  accanto all'altro.
- Un'altra tecnica che risparmia viaggi è portare il manuale sul tavolo comune
  una volta sola e lasciare che tutti lo consultino lì. Ripetuta su blocchetti
  di dati, le *tessere*, rende veloce la moltiplicazione fra matrici, ed è la
  ragione per cui la shared memory esiste.
- Ogni calcolo è bloccato o dal magazzino o dai cuochi, e il grafico che indica
  quale dei due si chiama *roofline*: per leggerlo si guarda quanti conti si
  fanno per ogni byte portato. Poche operazioni su tanti dati, come sommare due
  liste di numeri, sono bloccate dal magazzino; tanti conti su pochi dati, come
  una grande moltiplicazione fra matrici, sono bloccati dai cuochi.
- Più i «cuochi» diventano veloci di generazione in generazione, più è facile
  ritrovarsi bloccati dal magazzino: per questo, su una GPU, contano più i byte
  che i conti.
- Si può anche portare il lavoro dentro il magazzino, con aiutanti che hanno
  banchi piccoli, uno per corsia, e fanno i lavori semplici là dove stanno le
  scatolette. Conviene per le ricette bloccate dal magazzino, non per quelle
  bloccate dai cuochi, e solo se ogni aiutante trova nella sua corsia i dati
  che gli servono.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Su una GPU il collo di bottiglia è spesso il movimento dei dati, non il
  calcolo: i warp nascondono la *latenza*, ma la banda resta limitata, ed è il
  cosiddetto «muro della banda».
- La memoria è una piramide: registri (per-thread, immediati) → shared
  memory e cache L1, lo stesso banco di SRAM ripartito da un parametro
  (per-blocco, on-chip) → cache L2 → memoria globale HBM (decine di GB,
  centinaia di cicli di latenza) → memoria host, oltre il PCIe. Salendo cresce
  la velocità, mentre la capienza diminuisce *per unità che ne dispone*, non in
  assoluto (su A100 il register file di uno SM è più grande della sua
  L1+shared).
- La coalescenza degli accessi è spesso decisiva: se i 32 thread di un warp
  leggono indirizzi contigui, l'hardware fonde gli accessi in poche transazioni
  piene da 32 byte; se gli indirizzi sono sparsi, la banda si spreca (fino a
  $8\times$ nell'esempio; un *array of structures* a tre campi lascia
  un'efficienza del 33%, mentre una *structure of arrays* torna al 100%).
  L'analogo un livello più in alto sono i bank conflict della shared memory,
  divisa in 32 banchi: gli accessi a due parole diverse dello stesso banco si
  serializzano, con un rallentamento fino a $32\times$.
- Caricare un blocco *una volta* in shared memory e farlo riusare a tutti i
  thread (il tiling) risparmia letture dalla HBM, ed è il motore di un GEMM
  efficiente.
- Il roofline mette in relazione l'intensità aritmetica (FLOP/byte) con la
  prestazione {cite}`williams2009roofline`: a sinistra del ginocchio si è
  memory-bound, a destra compute-bound. La somma vettoriale ($1/12$) è
  memory-bound; un GEMM grande è compute-bound. Nell'articolo il ginocchio è il
  *ridge point* e l'intensità è l’*operational intensity*, calcolata sulla DRAM;
  i tetti delle schede tecniche sono nominali, e i tempi che se ne ricavano sono
  ottimistici.
- La kernel fusion è utile perché alza l'intensità aritmetica; i tensor core
  alzano il picco di calcolo e spostano il ginocchio a destra (da $\approx 10$
  FLOP/byte con i CUDA core a $\approx 160$ su A100 in `float16`), e rendono
  così la banda ancora più decisiva.
- Il calcolo in memoria (PIM; il Neurocube lo colloca nello strato logico di un
  HMC) toglie dal conteggio dei byte il collegamento verso il processore: è
  utile per i kernel memory-bound con aritmetica semplice e dati ripartiti fra
  le unità, non per un GEMM grande.
```
`````
