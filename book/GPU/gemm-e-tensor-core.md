---
titolo_ricerca: "GEMM e tensor core: il prodotto di matrici"
descrizione: "Come la GPU esegue il prodotto di matrici: il costo della versione
  ingenua, il tiling, i tensor core e le scelte pratiche su forme e mezza
  precisione."
---
# GEMM: la moltiplicazione di matrici sull'hardware

Prendi l'addestramento di una rete neurale qualunque e misuralo con un
*profiler*, cioè uno strumento che cronometra il programma parte per parte e
indica quanto tempo occupa ciascuna. In cima all'elenco troverai quasi sempre
la stessa voce: la moltiplicazione fra due matrici.

Nelle librerie di calcolo questa operazione ha da decenni una sigla,
**GEMM**, da *GEneral Matrix Multiply*. La sigla viene dalle BLAS, le librerie
che dal 1979 stabiliscono i nomi delle operazioni di algebra lineare; le
operazioni fra matrici vi sono entrate nel 1990. L'aggettivo «generale» si
riferisce alle matrici e non all'operazione: indica che le due matrici possono
essere qualsiasi.

Per i casi speciali, nei quali si può risparmiare, esistono altre sigle. Su
una matrice triangolare (nulla da una parte della diagonale), ad esempio, le
operazioni si dimezzano; su una matrice simmetrica si dimezzano i dati da
leggere; su una matrice a banda (diversa da zero solo vicino alla diagonale)
il risparmio è molto maggiore.

Il GEMM è uno dei kernel più ottimizzati che esistano: a ogni generazione di
schede i produttori lo riscrivono per sfruttare la scheda fino in fondo. Lo
sforzo è giustificato perché, come si è visto nella
{doc}`sezione sulle prestazioni </PyTorch/prestazioni>`, il calcolo di una
rete neurale è fatto quasi soltanto di moltiplicazioni fra matrici. Sono di
questo tipo quasi tutte le operazioni delle reti composte di strati densi, come
i perceptron multistrato e i Transformer, e lo stesso vale per le convoluzioni,
le operazioni delle reti per le immagini, che le librerie spesso riconducono a
prodotti fra matrici.

Il tempo, però, si distribuisce in un'altra proporzione. In un passo di
addestramento di BERT, un modello linguistico del 2018, i prodotti fra matrici
rappresentavano il 99,8% delle operazioni ma il 61% del tempo. Le operazioni
con bassa intensità aritmetica, cioè con pochi calcoli per ogni byte letto,
richiedono infatti molto più tempo di quanto il loro numero lascerebbe pensare
{cite}`ivanov2021data`.

La {doc}`sezione sulla memoria <gerarchia-memoria>` ha presentato il tiling,
la tecnica che rende veloce la moltiplicazione fra matrici, ma ne ha rinviato
la descrizione completa. Per capire che cosa risolve bisogna partire dal costo
della versione ingenua.

## Il conto, e il problema della versione ingenua

Moltiplicare due matrici vuol dire calcolare una matrice di risultati, in cui
ogni elemento è una somma di prodotti: si prende una riga della prima matrice
e una colonna della seconda, si moltiplicano gli elementi corrispondenti e si
sommano i prodotti. In simboli, il prodotto
$\mathbf{C} = \mathbf{A}\,\mathbf{B}$ di una matrice $\mathbf{A}$ di forma
$(M, K)$, cioè con $M$ righe e $K$ colonne, per una matrice $\mathbf{B}$ di
forma $(K, N)$ è una matrice $\mathbf{C}$ di forma $(M, N)$.

Le operazioni da eseguire si contano così: per ogni elemento del risultato e
per ogni posizione lungo la dimensione comune alle due matrici servono una
moltiplicazione e una somma. Con due matrici quadrate di lato mille, ad
esempio, le operazioni sono due miliardi. Come accade spesso su una GPU,
però, [il problema della versione ingenua sta meno nelle operazioni da
eseguire che nei byte da spostare per eseguirle]{.pt-matita}.

`````{tab} Elementare
Per riempire una casella del risultato si moltiplica una riga per una colonna
e si sommano i prodotti, e il conto in sé è facile. Supponi però di riempire
le caselle *una alla volta*, e di andare ogni volta a prendere la riga e la
colonna che ti servono nella dispensa in fondo al corridoio, cioè nella
memoria globale della scheda. Due caselle vicine sulla stessa riga usano la
*stessa* riga della prima tabella, eppure, lavorando alla cieca, torni a
prenderla per ciascuna delle due. È come cucinare cento piatti identici
correndo in dispensa cento volte a prendere gli stessi ingredienti.

I conti da fare sono tantissimi, ed è per questo che il tempo di un
addestramento si concentra qui. Eppure, come ha mostrato la sezione sulla
memoria, a decidere se un calcolo è veloce non è il numero totale dei conti, ma
il loro rapporto con i byte trasportati: quanti conti si fanno per ogni byte
portato dalla dispensa.

Eseguita una casella alla volta, senza riusare niente, la moltiplicazione fra
matrici fa pochissimi conti per ogni byte, molti meno dei quasi settecento che
la stessa sezione aveva calcolato per il riuso perfetto. Usa così tutti i byte
al secondo che la memoria riesce a consegnare, e lascia le unità di calcolo per
lo più ferme. Nemmeno ingrandire le tabelle migliora le cose: se raddoppi i
lati, i conti e i viaggi crescono nella stessa misura, e il loro rapporto resta
quello di prima.

Un aiuto arriva, ma soltanto per caso: fra la dispensa e le cucine c'è un
cassetto in comune a tutte le squadre, dove gli ingredienti appena passati
restano per un po’ (i tecnici lo chiamano cache L2). A volte la riga che ti
serve è ancora lì, e la trovi a due passi invece che in fondo al corridoio.
Così risparmi qualche viaggio e il calcolo accelera un po’, ma si tratta di un
colpo di fortuna che nessuno ha organizzato. Il tiling farà di meglio, perché
otterrà quel risparmio in modo garantito, invece di sperarlo.
`````

`````{tab} Superiore
Il prodotto costa circa $2 M N K$ operazioni in virgola mobile: ciascuno degli
$M \times N$ elementi di $\mathbf{C}$ è una somma di $K$ prodotti, e richiede
quindi $K$ moltiplicazioni e $K$ addizioni. Consideriamo la versione ingenua,
che assegna un thread a ogni elemento di uscita. Per calcolare
$C_{ij} = \sum_{k} A_{ik} B_{kj}$, ciascun thread legge dalla memoria globale
un'intera riga di $\mathbf{A}$ ($K$ valori) e un'intera colonna di
$\mathbf{B}$ ($K$ valori). Sommando su tutti gli elementi di uscita si
ottengono $2 M N K$ letture di elementi, a fronte di $2 M N K$ FLOP. In
`float32`, con 4 byte per elemento, l’intensità aritmetica vale quindi

$$
I_\text{naive} = \frac{2 M N K}{4 \cdot 2 M N K} = \frac{1}{4} \ \text{FLOP/byte},
$$

*indipendente dalla dimensione delle matrici*. Il calcolo adotta il modello
più semplice, quello senza cache, in cui ogni lettura richiesta viene servita
dalla HBM. Nella realtà la L1, la L2 e il broadcast all'interno del warp
recuperano una parte del riuso, e il kernel ingenuo ottiene un'intensità un
po’ migliore di $\tfrac14$. Si tratta però di un riuso *sperato*, affidato
alla cache, mentre il tiling lo rende *garantito* dal programma. Sul roofline
della sezione sulla memoria il kernel ingenuo resta comunque un punto in basso
a sinistra, cioè profondamente memory-bound.

Lo spreco nasce dalla rilettura: la stessa riga di $\mathbf{A}$ viene letta
dalla HBM una volta per ciascuna delle $N$ colonne di $\mathbf{C}$, e la
stessa colonna di $\mathbf{B}$ una volta per ciascuna delle $M$ righe.
`````

## Tiling: il prodotto a tessere

Il rimedio è quello già anticipato nella
{doc}`sezione sulla gerarchia della memoria </GPU/gerarchia-memoria>`:
caricare ogni dato una volta sola e riusarlo per molti calcoli. Invece di
calcolare $\mathbf{C}$ un elemento alla volta, la si suddivide in **tessere**
(*tile*). Per ogni tessera si portano nella shared memory i blocchi
corrispondenti di $\mathbf{A}$ e di $\mathbf{B}$ *una sola volta*, e da lì
alimentano tutti i prodotti della tessera ({numref}`fig-gemm-tiling`).

```{figure} ../figures/gemm-tiling.svg
:name: fig-gemm-tiling
:alt: La matrice A sta a sinistra della matrice C e ne condivide le righe; la matrice B sta sopra C e ne condivide le colonne. Una tessera di C è evidenziata; nasce dal prodotto della banda-riga di A che le sta a sinistra per la banda-colonna di B che le sta sopra. Le bande si scorrono a blocchi lungo la dimensione K; un blocco di A e uno di B, in ocra, rappresentano i dati caricati una volta nella shared memory e riusati per tutta la tessera, con frecce che li collegano alla tessera di C.
:width: 90%

Il tiling del GEMM: una tessera del risultato nasce dalla striscia di righe che
ha a sinistra per la striscia di colonne che ha sopra. Le strisce si scorrono a
blocchi; ogni blocco, portato una volta in shared memory, vicino alle unità di
calcolo (in ocra), serve tutti i prodotti della tessera prima di essere
scartato.
```

`````{tab} Elementare
Ripensa ai cento piatti identici, con la dispensa in fondo al corridoio. Chi
va a prendere gli ingredienti piatto per piatto passa la giornata nel
corridoio; chi all'inizio riempie una cassetta e cucina con quella l'intera
infornata fa il viaggio una volta sola.

Nella moltiplicazione la cassetta è un blocchetto della prima tabella e uno
della seconda, portati sul ripiano accanto ai fornelli (la shared memory) e
tenuti lì finché non sono serviti a tutti i prodotti della tessera che la
squadra sta calcolando. Così ogni numero arriva una volta sola e viene usato
molte volte prima di essere scartato.

Più la cassetta è grande, più lavoro si fa con ogni viaggio. I numeri da
portare, infatti, crescono come il quadrato del lato della tessera, mentre le
operazioni che se ne ricavano crescono come il cubo del lato: [ogni volta che
il lato raddoppia, ogni numero portato serve al doppio dei conti]{.pt-matita}.

Prendi, per esempio, una tessera di 32 caselle di lato. Ogni viaggio porta
$2\,048$ numeri, cioè due blocchetti di 32 per 32, e da quei numeri si
ricavano $32\,768$ moltiplicazioni e altrettante somme, in tutto $65\,536$
conti: 32 per ogni numero portato. Poiché ogni numero occupa quattro byte, i
conti sono otto per ogni byte portato dalla dispensa.

Otto conti per byte, però, non bastano. Il pareggio fra dispensa e cuochi,
stabilito nella sezione sulla memoria, sta a dieci, e con otto i cuochi
restano in parte fermi ad aspettare. Basta qualche casella in più per colmare
la differenza: con 41 caselle di lato si arriva al pareggio, e una cassetta
da 144 caselle di lato arriva a 36 conti per byte, tre volte e mezzo il
pareggio.

La soglia del pareggio, poi, non è fissa. Le unità costruite apposta per
moltiplicare tabelloni lavorano con numeri corti, che occupano due byte invece
di quattro. Ogni byte porta allora il doppio dei conti, ma il pareggio da
raggiungere sale oltre i centocinquanta conti per byte. Con due byte per
numero la cassetta da 32 arriva a 16 conti per byte, quella da 128 dei
programmi veri arriva a 64, e nemmeno la più grande immaginabile, di 256
caselle di lato, raggiunge il pareggio: si ferma a 128.

A fermare la crescita della cassetta non è lo spazio sul ripiano. I risultati
parziali della tessera, uno per casella, restano in mano ai cuochi per tutto
il lavoro, e le mani sono poche. Inoltre i risultati crescono in fretta,
perché la tessera è un quadrato: per fare il doppio dei conti su ogni byte
bisogna raddoppiare il lato, e le caselle da tenere in mano diventano quattro
volte tante.

Come mai, allora, le moltiplicazioni delle librerie vere sono così veloci? In
fondo al corridoio si va molto meno spesso di quanto farebbe pensare la sola
cassetta. Le squadre che lavorano fianco a fianco hanno bisogno delle stesse
cassette, e chi organizza il lavoro le fa partire insieme apposta. Così la
prima squadra che chiede una cassetta la lascia nel cassetto comune, e le
altre la trovano lì, a due passi. Questa volta il cassetto non aiuta per caso,
perché il lavoro è disposto in modo da riempirlo con gli ingredienti giusti.

I due risparmi si combinano: la cassetta sul ripiano stabilisce quanti
ingredienti la squadra chiede fuori dalla cucina, e il cassetto comune quanti
di questi devono arrivare davvero dalla dispensa. In una moltiplicazione
grande, con tabelle di ottomila caselle di lato, è il cassetto a fare la
differenza. Se ogni cassetta arrivasse dalla dispensa, il trasporto
richiederebbe due volte e mezzo il tempo della cottura; se il cassetto bastasse
a servire tutto, il trasporto scenderebbe sotto un decimo della cottura.

Il secondo caso è il migliore che si possa sperare, e non si raggiunge, perché
nel cassetto le due tabelle intere non entrano: il trasporto vero sta fra i due
estremi. Se resta più breve della cottura, sono i cuochi a fissare il ritmo;
altrimenti è la dispensa. Le moltiplicazioni grandi delle librerie vere stanno
dalla parte dei cuochi, e per questo sono veloci.

Dentro la cassetta grande i programmi veri ne mettono una seconda, piccola.
Ogni cuoco prende dal ripiano sedici numeri, otto di una tabella e otto
dell'altra, e moltiplicando ciascuno dei primi otto per ciascuno degli altri
otto ricava sessantaquattro prodotti senza tornare al ripiano nemmeno una
volta. Quei sedici numeri non fanno risparmiare nessun viaggio in dispensa,
perché i viaggi dipendono soltanto dalla cassetta grande.

I sedici numeri servono invece a ridurre un'altra attesa, la fila al ripiano.
Al ripiano attingono tutte le mani della squadra, e se ognuna ci torna per
ogni singolo prodotto si forma la fila. La piccola cassetta di un cuoco solo,
però, non basta ad accorciarla quanto serve: il cuoco dovrebbe tenere in mano
molti più risultati di quanti le sue mani possano reggere.

I cuochi della squadra, quindi, lavorano a plotoni, cioè a gruppi che ricevono
l'ordine tutti insieme: il plotone va al ripiano una volta sola per tutti, si
divide i numeri presi, e ogni cuoco tiene in mano la sua parte dei risultati.
Messi insieme, quei risultati coprono un pezzo di tessera molto più grande di
quello che potrebbe tenere un cuoco da solo.
`````

`````{tab} Superiore
Suddividiamo $\mathbf{C}$ in tessere $T \times T$. Per calcolare una tessera si
percorre la dimensione $K$ a blocchi: a ogni passo si caricano *una volta*
nella shared memory un blocco $T \times T$ di $\mathbf{A}$ e uno di
$\mathbf{B}$, e i $T^3$ prodotti generati da quei due blocchi si accumulano
nella tessera, distribuiti sui $T^2$ accumulatori; poi si passa al blocco
successivo lungo $K$.

In questo modo [ogni valore caricato entra in $T$ moltiplicazioni invece che
in una]{.pt-matita}, cioè il fattore di riuso, la grandezza definita nella
sezione sulla memoria, vale $T$. Le letture dalla HBM scendono da $2 M N K$ a
circa $2 M N K / T$ elementi e, poiché ogni moltiplicazione consuma due valori
caricati, uno per matrice, l'intensità aritmetica sale da $\tfrac14$ a

$$
I_\text{tiled} \approx \frac{T}{4} \ \text{FLOP/byte}.
$$

Con $T = 32$, ad esempio, si ottengono $8$ FLOP/byte, trentadue volte
l'intensità della versione ingenua, e sul roofline il kernel si sposta molto
verso destra.

Otto FLOP/byte, però, non bastano ancora. Su A100 il ginocchio del roofline
sta a $\approx 10$ con i CUDA core in `float32` e a $\approx 161$ con i tensor
core in `float16`. Il confronto va fatto a parità di formato: in `float16` la
stessa tessera fa 16 FLOP/byte, non 8, e resta comunque a sinistra del
secondo ginocchio, quindi memory-bound. Da solo, il tiling supera il primo
ginocchio, perché basta $T \ge 41$, ma non il secondo, perché in `float16`
(dove $I \approx T/2$) servirebbe $T \ge 323$.

A limitare la tessera non è la shared memory. Consideriamo una tessera
rettangolare $B_M \times B_N$ di $\mathbf{C}$ e un passo $B_K$ lungo $K$: a
ogni passo entrano $(B_M + B_N)\,B_K$ elementi e si eseguono $2B_MB_NB_K$
FLOP, per cui $I = 2B_MB_N / \big((B_M+B_N)\,s\big)$, dove $s$ è il numero di
byte per elemento. Il passo $B_K$ si semplifica, e lo si tiene piccolo (32 o
64) perché la tessera in shared memory occupi pochi KB.

Il limite viene invece dagli accumulatori, che non si possono ridurre allo
stesso modo: sono $B_MB_N$ valori in `float32`, che restano nei registri del
blocco per tutto il ciclo su $K$. Con $T = 323$ occuperebbero oltre 400 KB,
contro un register file da 256 KB per SM. Anche dedicando agli accumulatori
l'intero register file, cosa che nessun kernel può fare, la tessera
$256 \times 256$ darebbe $I = 128$, mentre quella $128 \times 128$ dei GEMM
industriali si ferma a 64. In definitiva, nessuna tessera arriva a 161.

Quei GEMM, tuttavia, sono veloci, e il merito è della cache L2, un livello più
in basso nella gerarchia. Il modello usato finora, in cui ogni lettura che
esce dall'SM arriva fino alla HBM, è infatti lo stesso modello senza cache del
kernel ingenuo, e sbaglia allo stesso modo: blocchi diversi portano in shared
memory *le stesse* tessere di $\mathbf{A}$ e di $\mathbf{B}$, e a servirle è
la L2, senza coinvolgere la HBM.

Consideriamo i numeri di un GEMM $8192 \times 8192 \times 8192$ in `float16`
con tessere $128 \times 128$. Nel modello senza cache dalla HBM escono
$2MNK/T$ elementi, cioè circa 17 GB, che a $1{,}935$ TB/s richiedono
$8{,}9$ ms, contro i $3{,}5$ ms di calcolo dei tensor core. All'estremo
opposto, se $\mathbf{A}$ e $\mathbf{B}$ uscissero dalla HBM una volta sola e
$\mathbf{C}$ vi rientrasse una volta sola, il traffico sarebbe di circa
400 MB, cioè $0{,}21$ ms.

Questo secondo valore è un limite inferiore, non una misura: perché le due
matrici escano una volta sola, almeno una delle due dovrebbe stare tutta
on-chip, e in `float16` ciascuna occupa 128 MiB, contro i 40 MB di L2 di una
A100. Il traffico reale sta fra i due estremi, e conta in quale punto: finché
dalla HBM escono più dei circa 7 GB che la banda riesce a trasferire in quei
$3{,}5$ ms, il kernel è limitato dalla memoria; sotto quella soglia il limite
diventa il calcolo dei tensor core.

Le librerie cercano di stare sotto quella soglia, e non lo affidano al caso:
lanciano i blocchi in un ordine scelto in modo che quelli eseguiti insieme
riusino le stesse tessere dalla L2 (è il raggruppamento del tutorial di Triton
sul prodotto fra matrici, e la *threadblock rasterization* di CUTLASS). La
guida di NVIDIA sulle prestazioni del GEMM classifica il caso $8192^3$ fra
quelli limitati dal calcolo, e avverte che il confronto fra intensità e
ginocchio è una regola pratica.

Le implementazioni industriali del GEMM aggiungono sotto il primo un secondo
livello di tessere, tenute nei registri. Questo livello non sposta il punto
sul roofline della HBM, perché il traffico verso la HBM dipende soltanto dalla
tessera in shared memory, e la **micro-tessera** nei registri non lo modifica
affatto. Risolve invece un problema diverso e altrettanto reale, un livello
più in alto: la banda della shared memory.

Ogni SM fornisce quella banda con 32 banchi da 4 byte per colpo di clock, cioè
128 byte per ciclo; sui 108 SM di una A100, a $1{,}41$ GHz, sono circa 19 TB/s
aggregati, la stessa cifra che l'articolo di FlashAttention attribuisce alla
SRAM on-chip. Per alimentare i 312 TFLOP/s dei tensor core servono dunque 16
FLOP per ogni byte letto dalla shared memory. Un thread che legge da sé i due
operandi di ogni singolo prodotto ne ottiene $0{,}5$, cioè due FLOP ogni
quattro byte in `float16`.

Con una micro-tessera $R \times R$ tenuta nei registri, invece, ogni thread
legge $2R$ valori e ne ricava $R^2$ prodotti, cioè $R/2$ FLOP per byte. Per
arrivare a 16, però, servirebbe $R = 32$, cioè 1024 accumulatori per thread,
quattro volte il limite di 255 registri per thread.

Il riuso necessario si ottiene un gradino più in alto, a livello del warp. Con
i tensor core il frammento $W \times W$ di $\mathbf{C}$ è distribuito nei
registri dei 32 thread del warp ($W^2/32$ accumulatori ciascuno); a ogni passo
il warp legge dalla shared memory $2W$ valori e ne ricava $W^2$ prodotti, e
l'intensità vale di nuovo $W/2$. Per esempio, la tessera di warp
$64 \times 64$ tipica dei GEMM su Ampere dà 32 FLOP per byte con 128
accumulatori per thread.

Si tratta della stessa aritmetica del tiling, con la shared memory al posto
della HBM e i registri al posto della shared memory: il riuso si recupera un
livello più in alto, grazie al register file, che, come si è visto nella
sezione sulla memoria, è il banco on-chip più capiente di uno SM. In generale
esiste un roofline per ogni livello della piramide, ciascuno con la propria
banda e il proprio ginocchio, e ogni livello di tiling serve a superare il
suo.

Quanto al limite superiore, l’$n/6$ del roofline (dove $n$ è il lato di due
matrici quadrate) è un valore *ideale*, che richiederebbe di tenere on-chip
per intero almeno una fra $\mathbf{A}$ e $\mathbf{B}$. Per fortuna non serve
raggiungerlo, perché oltre il ginocchio il limite è il calcolo, e un riuso
maggiore non accelera più il kernel. L'intensità realmente raggiungibile, del
resto, non cresce con $n$, ma con la radice quadrata della memoria veloce
disponibile. È il risultato classico di Hong e Kung sulla complessità di I/O
{cite}`hongkung1981io`: servono
$\Omega(n^3/\sqrt{M_\text{chip}})$ trasferimenti, e quindi
$I = O(\sqrt{M_\text{chip}})$, dove $M_\text{chip}$ è la memoria veloce
disponibile (da non confondere con le $M$ righe di $\mathbf{A}$).

Il risultato vale sotto due ipotesi: l'algoritmo esegue tutti gli $n^3$
prodotti (non vale quindi per quelli alla Strassen, che ne eseguono meno), e
una memoria veloce di $M_\text{chip}$ elementi è affiancata a una memoria lenta
illimitata. Il limite è raggiungibile: se si tengono in memoria veloce tre
tessere $T \times T$, una per matrice, con $T \approx \sqrt{M_\text{chip}/3}$,
i trasferimenti sono $2n^3/T = O(n^3 / \sqrt{M_\text{chip}})$.

Nella documentazione di CUTLASS i livelli di tessere dei GEMM reali hanno
questi nomi: la *threadblock tile* (per esempio $128 \times 128$), la *warp
tile* ($64 \times 64$) e, all'ultimo livello, la forma dell'istruzione `mma`
dei tensor core ($16 \times 8 \times 16$ su Ampere in `float16`).
`````

La struttura del tiling si può scrivere per esteso anche senza GPU, in NumPy
puro. Il codice non è veloce, né deve esserlo, perché NumPy esegue già i
prodotti veri meglio di così. Serve a rendere visibile *il nido di cicli*: tre
cicli, uno dentro l'altro, percorrono il risultato a tessere e, per ogni
tessera, sommano i contributi dei blocchi lungo $K$. In particolare ogni `a` e
ogni `b` rappresenta un blocco «caricato in shared memory», e `a @ b` è il
calcolo che lo riusa. Alla fine il risultato coincide con la moltiplicazione
diretta `A @ B`.

```python
import numpy as np

def matmul_a_blocchi(A, B, T=32):
    """Moltiplica A (M,K) per B (K,N) lavorando a tessere T×T.
    Stesso risultato di A @ B, ma esplicita il riuso: ogni blocco di A
    e di B, caricato una volta, serve tutti i prodotti della tessera."""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N))
    for i in range(0, M, T):              # scorre le tessere di righe di C
        for j in range(0, N, T):          # scorre le tessere di colonne di C
            acc = np.zeros((min(T, M - i), min(T, N - j)))
            for k in range(0, K, T):      # somma sui blocchi lungo K
                a = A[i:i+T, k:k+T]       # blocco di A -> "shared memory"
                b = B[k:k+T, j:j+T]       # blocco di B -> "shared memory"
                acc += a @ b              # riuso: un blocco, molti prodotti
            C[i:i+T, j:j+T] = acc
    return C

A = np.random.randn(96, 80)
B = np.random.randn(80, 64)
print(np.allclose(matmul_a_blocchi(A, B), A @ B))
```

```text
True
```

Il triplo ciclo sulle tessere è lo schema di base di una moltiplicazione fra
matrici veloce, sulla CPU come sulla GPU. Le librerie ottimizzate ne annidano
cinque o sei e, prima di usare un blocco, lo ricopiano in un'area di memoria
contigua, così che lo si possa leggere in sequenza: questo passaggio si chiama
**impacchettamento** (*packing*). Da una macchina all'altra cambiano soltanto
due cose: chi esegue i calcoli di una tessera (su una GPU, i thread di uno
stesso blocco) e dove la tessera viene tenuta mentre la si usa (la shared
memory del blocco).

## I tensor core: un intero prodotto in un colpo

Il tiling risolve il problema dei byte, ma le operazioni restano: anche quando
la banda è sfruttata al massimo, qualche unità deve comunque eseguire ogni
moltiplicazione. Dal 2017 questa unità non è più il CUDA core
generico, ma un'unità costruita apposta per il prodotto fra matrici, il tensor
core.

`````{tab} Elementare
Un ragioniere compila a mano una tabellina di quattro righe per quattro
colonne. Riempirla cella per cella è un lavoro noioso: le celle sono sedici, e
ognuna è una somma di quattro prodotti, quindi le moltiplicazioni sono
sessantaquattro in tutto. Un giorno gli arriva un timbro speciale, che riempie
l'intera tabellina in un colpo solo: il ragioniere lo appoggia sul foglio,
preme, e la tabellina è compilata. Il timbro non cancella i numeri già scritti
ma ci somma i propri, così che il totale continui a crescere tabellina dopo
tabellina.

Il tensor core è quel timbro. Una postazione di calcolo normale esegue una
moltiplicazione a ogni battito del metronomo del chip (il clock, che batte più
di un miliardo di volte al secondo); il tensor core, nello stesso battito, ne
esegue sessantaquattro.

Sull'intera scheda, però, il guadagno non è di sessantaquattro volte. Sulla
scheda che ha introdotto i timbri ce n'era uno ogni otto postazioni normali:
otto postazioni fanno otto conti a battito, mentre il timbro che ne occupa il
posto ne fa sessantaquattro, cioè otto volte tanto. Sulle schede di oggi il
rapporto è salito a quindici o sedici, perché i timbri sono diventati più
grandi e a ogni battito fanno più conti.

Il timbro è così veloce anche grazie a un altro accorgimento: per le
moltiplicazioni usa numeri «arrotondati», scritti nella metà dello spazio, cioè
due byte invece di quattro, con meno cifre e più veloci da leggere. Sono i
numeri della *mezza precisione*, incontrata nella
{doc}`sezione sulle prestazioni </PyTorch/prestazioni>`. Per il totale che
accumula, invece, usa il formato lungo, per non perdere per strada le cifre
che contano. Si comporta come chi pesa gli ingredienti a occhio, dato che un
grammo non cambia il piatto, ma tiene i conti della spesa fino all'ultimo
centesimo, perché lì gli errori si sommano.

Un timbro così veloce, però, sposta il problema senza risolverlo. La dispensa
consegna alla velocità di sempre, e [chi timbra quindici volte più in fretta
deve ricavare quindici volte più conti da ogni cassetta che gli
arriva]{.pt-matita}. Più il timbro è veloce, quindi, più è importante portare
sul ripiano pochi ingredienti e usarli fino in fondo: cassetta e timbro vanno
insieme.

Chi scrive il programma, infine, non usa direttamente il timbro: lo usano le
librerie che PyTorch chiama ogni volta che esegue una rete, a patto che i
numeri siano quelli corti.
`````

`````{tab} Superiore
I tensor core, introdotti con l'architettura **Volta** (la GPU V100, 2017),
calcolano in un solo colpo di clock un piccolo prodotto fra matrici con
accumulo, della forma

$$
\mathbf{D} = \mathbf{A} \, \mathbf{B} + \mathbf{C},
$$

su tessere $4 \times 4$, cioè 64 moltiplicazioni-accumulo per colpo di clock
per ogni unità (l'operazione è esposta al programmatore a livello di warp, su
tessere $16 \times 16$). Si noti che qui $\mathbf{C}$ non è il risultato del
prodotto, che è $\mathbf{D}$, ma il valore già accumulato a cui il prodotto si
somma, secondo la convenzione con cui NVIDIA espone l'istruzione. Le forme
indicate sono quelle di Volta, e le generazioni successive ne usano di più
grandi. Su Hopper un gruppo di quattro warp emette l'istruzione più veloce
(`wgmma`); su Blackwell per datacenter la più veloce (`tcgen05.mma`) è emessa
da un solo thread, e l'accumulatore sta in una memoria dedicata invece che nei
registri.

L'elemento centrale è la precisione mista {cite}`micikevicius2018mixed`: gli
ingressi $\mathbf{A}$ e $\mathbf{B}$ sono a 16 bit (`float16` sulla V100, e da
Ampere anche `bfloat16`), mentre l'accumulo di $\mathbf{C}$ e $\mathbf{D}$ può
restare a `float32`. È la modalità dell'addestramento in precisione mista, in
cui la somma di molti prodotti non perde accuratezza; l'hardware offre
comunque anche l'accumulo a 16 bit, usato talvolta in inferenza.

L'operazione dei tensor core è il GEMM delle BLAS realizzato direttamente nel
silicio. In generale, il GEMM calcola
$\mathbf{C} \leftarrow \alpha \mathbf{A}\mathbf{B} + \beta \mathbf{C}$, dove
$\alpha$ e $\beta$ sono due coefficienti che pesano rispettivamente il
prodotto nuovo e il valore già accumulato; i tensor core ne realizzano il caso
$\alpha = \beta = 1$, cioè moltiplicano *e* accumulano, e lasciano i pesi
generali al codice che li circonda.

Rispetto ai CUDA core normali, il throughput dei prodotti fra matrici cresce
di circa un ordine di grandezza: di un fattore 8 sulla V100, 16 sull'A100 e 15
sulla H100. È l'aumento di $P_\text{picco}$ che, come mostrava il roofline,
[sposta il ginocchio verso destra e rende la banda ancora più
decisiva]{.pt-matita}.

Tutti i picchi citati sono *densi*. Le schede tecniche NVIDIA mettono in
evidenza anche il valore con sparsità strutturata 2:4, che è doppio (624
TFLOP/s in `float16` su A100, 1979 su H100 SXM) ma vale solo per matrici con
due valori nulli in ogni gruppo di quattro; usato per calcolare il ginocchio,
lo raddoppierebbe.

Non sei tu a programmare direttamente i tensor core: cuBLAS e cuDNN li usano in
modo trasparente ogni volta che una `nn.Linear` o una convoluzione vengono
eseguite su una GPU recente in mezza precisione.

Da Ampere esiste anche un terzo formato per gli ingressi, il `tf32`: i valori
`float32` vengono troncati a 10 bit di mantissa, e l'accumulo resta a 32 bit.
Su una A100 questo formato raggiunge 156 TFLOP/s, contro i 19,5 dei CUDA core,
e porta quindi il ginocchio a un valore intermedio, circa 81 FLOP/byte. In
PyTorch il `tf32` è attivo per default nelle convoluzioni di cuDNN e
disattivato nelle moltiplicazioni fra matrici, dove lo attiva
`torch.set_float32_matmul_precision("high")`.
`````

## L'altra strada: far scorrere i dati invece dei conti

Il tiling e i tensor core sono il modo in cui la GPU risponde a una domanda
precisa: come moltiplicare due matrici spostando il meno possibile. Alla
stessa domanda si può rispondere anche in un modo completamente diverso.

`````{tab} Elementare
In un capannone i banchi sono disposti a scacchiera, e su ogni banco, prima che
il turno cominci, viene consegnato un numero solo. Sono i numeri di una delle
due tabelle, uno per banco, e resteranno fermi lì fino alla fine. In una GPU
sono i dati a stare fermi in memoria, e chi calcola va a prenderli: il tiling
accorcia quei viaggi, ma non li elimina. Nel capannone succede il contrario:
chi calcola resta al suo banco, e sono gli altri numeri a passargli davanti.

In ogni fila entra da sinistra un carrello con i numeri dell'altra tabella,
che scorre lungo la fila da un capo all'altro. Dall'alto, intanto, scende di
banco in banco un foglio con un totale ancora incompleto. Ogni postazione sa
fare una sola operazione: prende il numero che le passa davanti, lo moltiplica
per il proprio, aggiunge il risultato al foglio che sta scendendo e passa il
foglio al banco di sotto. In fondo alla colonna il foglio esce compilato, e il
suo totale è una casella del risultato.

Chi progetta il capannone decide che cosa resti fermo sul banco, e la scelta
cambia la macchina che ne risulta. In un altro capannone a restare fermo è il
totale che si va accumulando, mentre gli passano davanti i numeri di tutte e
due le tabelle. Ha avuto più successo il primo capannone, quello con il numero
fermo sul banco: è la scelta degli **acceleratori** più noti, cioè dei chip
costruiti per fare un solo lavoro invece di tutti.

[Il guadagno sta tutto in quel passaggio da un banco al vicino]{.pt-matita}.
Un numero prelevato una sola volta dal magazzino attraversa un'intera fila di
banchi e li serve tutti, senza che nessuno debba tornare a prenderlo; il
totale, intanto, si costruisce scendendo lungo la colonna, come un pezzo su una
catena di montaggio.

Una macchina fatta così si chiama **array sistolico**, dove *array* indica la
schiera dei banchi. Chi la inventò, alla Carnegie Mellon alla fine degli anni
Settanta, prese il resto del nome dal cuore: i dati attraversano la scacchiera
a ondate regolari, come il sangue spinto dalla sistole.

Capannoni di questo tipo esistono davvero: diversi chip progettati apposta per
l'intelligenza artificiale sono fatti così. La **TPU** di Google
(*Tensor Processing Unit*, l'unità che elabora tensori), ad esempio, ha una
scacchiera di 256 banchi per 256. Il guadagno maggiore si vede sul contatore
della luce: mandare un numero da un capo all'altro del chip vuol dire caricare
e scaricare un filo lungo qualche millimetro, e questo consuma più corrente di
una moltiplicazione. Nel capannone, invece, i numeri si spostano soltanto da un
banco a quello vicino.

Il paragone con una GPU, però, ha un limite. Il capannone che ha reso famosa
l'idea, quello da 256 banchi per lato, lavorava con numeri interi corti e
serviva soltanto a far rispondere un modello già addestrato, non ad
addestrarlo. Le generazioni successive servono anche ad addestrare, ma
confrontare quel primo capannone con una scheda che addestra resta un
confronto fra lavori diversi.

Il difetto del capannone, poi, è la rigidità, che si vede appena il lavoro
cambia. Se la tabella da moltiplicare è più piccola della scacchiera, molti
banchi passano il turno a moltiplicare zeri; se il lavoro da fare non è una
moltiplicazione fra tabelle, il capannone non serve, e bisogna farlo altrove.

Nelle moltiplicazioni fra tabelle una GPU è più lenta del capannone, ma sa
fare tutto il resto. È la stessa scelta che separava la lepre dal formicaio,
spostata di un livello: qui la lepre, attrezzata per ogni imprevisto, è la
GPU, e il formicaio, che sa fare un solo lavoro, è il capannone.
`````

`````{tab} Superiore

Un **array sistolico** {cite}`kung1982why` è una griglia di elementi di
elaborazione identici, ciascuno collegato soltanto ai vicini immediati e
capace di una sola operazione: moltiplicare due ingressi, sommare il prodotto
a un valore ricevuto e propagare ai vicini al ciclo successivo. Non ci sono
memoria condivisa, arbitraggio o file di registri da indirizzare: il movimento
dei dati è fissato una volta per tutte dalla topologia dei collegamenti.

Che cosa stia fermo e che cosa scorra, però, è una scelta di progetto, detta
**dataflow**, e cambia la macchina. I nomi che oggi si danno a queste scelte
vengono dalla tassonomia di Chen, Emer e Sze {cite}`chen2016eyeriss`, non dai
lavori originali sugli array sistolici. Per le convoluzioni, in particolare, i
tre autori ne propongono un'altra, la *row stationary*, che la
{doc}`sezione sulle reti convoluzionali </DeepLearning/reti-convoluzionali>`
descrive accanto all'algoritmo di Winograd.

Nella variante **output stationary** è il totale a restare nell'elemento, in
un accumulatore interno, mentre entrambi gli operandi scorrono. Nella variante
**weight stationary**, adottata dagli acceleratori più noti, l'elemento
conserva invece un peso, precaricato e fermo. Le attivazioni entrano da
sinistra e attraversano le righe; le somme parziali scendono di riga in riga
raccogliendo un prodotto alla volta, e i totali completi escono in fondo
all'array, in una memoria di accumulatori posta sotto di esso.

In entrambi i casi ogni valore letto una volta dalla memoria esterna viene
riusato lungo un'intera dimensione dell'array, e il riuso è ottenuto dalla
geometria, non affidato a una cache e soltanto *sperato*.

La prima TPU di Google {cite}`jouppi2017datacenter` è la realizzazione più
nota della variante weight stationary. È un array $256 \times 256$, cioè
$65\,536$ moltiplicazioni-accumulo per ciclo di clock in una sola unità (le
generazioni dalla seconda alla quinta usano più unità $128 \times 128$, e
dalla sesta si torna a $256 \times 256$). I pesi sono precaricati dall'alto, i
dati entrano da sinistra, e sotto l'array ci sono 4 MiB di accumulatori a
32 bit, che raccolgono una somma parziale da 256 elementi per ciclo.

Quell'unità, però, moltiplica interi a 8 bit e serve solo per l'inferenza,
quindi il confronto con una GPU che addestra in mezza precisione non è alla
pari. In ogni caso [il confronto non riguarda chi calcola di più, ma chi
sposta meno dati]{.pt-matita}, e per questo gli acceleratori dedicati
guadagnano soprattutto in energia per operazione, la voce di consumo descritta
nella {doc}`sezione sul conto in energia </MLOps/energia-e-impronta>`.

Il limite della specializzazione è la rigidità: un array sistolico sa fare
bene un solo lavoro. Se la matrice è più piccola dell'array, gran parte degli
elementi calcola zeri; se l'operazione non è un GEMM (una convoluzione sparsa,
un gather irregolare, un'operazione elemento per elemento), la struttura non
serve e bisogna eseguire il calcolo fuori dall'array.

La GPU, con la sua gerarchia di memoria programmabile e i suoi CUDA core
generici, perde in efficienza di picco ma ha la meglio in tutto il resto. È lo
stesso compromesso fra specializzazione e generalità che distingue una GPU da
una CPU, spostato di un livello.

`````

## In pratica: forme «tonde» e mezza precisione

Quasi certamente non scriverai mai a mano una moltiplicazione fra matrici:
esistono librerie che la eseguono meglio di qualunque versione si possa
ragionevolmente scrivere da sé, sfruttando tessere a più livelli e tensor core
in modi che cambiano a ogni generazione di schede. Sono le librerie di NVIDIA
che PyTorch chiama ogni volta che esegue una rete, cuBLAS per le matrici e
cuDNN per le convoluzioni. A queste si aggiungono due strumenti che generano
quel codice invece di offrirlo già pronto: **CUTLASS**, la raccolta di modelli
(*template*) in C++ di NVIDIA con cui si compongono i propri GEMM, e Triton
{cite}`tillet2019triton`.

Perché, allora, capire il tiling? Perché spiega due regole pratiche che
cambiano davvero i tempi di esecuzione, e che altrimenti sembrerebbero
inspiegabili:

- Dai alle matrici forme «tonde», cioè dimensioni multiple di numeri come 8, 16
  o 64 invece di valori qualsiasi. Se le dimensioni sono multiple della tessera
  (e dei blocchetti che i tensor core elaborano), le tessere si riempiono senza
  avanzi, e nessun thread resta a lavorare su un bordo incompleto. Per questo
  conviene arrotondare al multiplo di 8 successivo la *dimensione nascosta* di
  un modello, cioè quanti numeri usa per rappresentare al suo interno una
  parola o un'immagine, o la *dimensione del vocabolario*, cioè quante parole
  diverse conosce. Si arrotonda per eccesso, perché per difetto si
  perderebbero delle righe, ed è un guadagno spesso gratuito. Una forma
  «storta», al contrario, lascia i tensor core mezzi vuoti.
- Usa la mezza precisione (`float16` o `bfloat16`, 16 bit per numero invece di
  32). I byte da spostare si dimezzano, e i tensor core raggiungono il loro
  picco con i formati a 16 bit e con altri ancora più corti, come FP8. Con i
  `float32`, invece, per default PyTorch esegue le moltiplicazioni fra matrici
  sulle unità normali, che su una A100 arrivano a un sedicesimo di quel picco.
  Il gestore di contesto `torch.autocast`, visto nella sezione sulle
  prestazioni, è l'interruttore che manda le moltiplicazioni sui tensor core,
  e serve su qualunque scheda recente, non solo su quelle per datacenter.

Entrambe le regole promettono un guadagno quasi gratuito, ma a volte non
arriva. Le ragioni sono due, e nessuna delle due riguarda la
tessera, a cui di solito si dà la colpa.

`````{tab} Elementare
Può capitare di arrotondare le misure delle tabelle e di non vedere nessun
miglioramento. La prima ragione è che non conta soltanto *quante* caselle ha
una riga, ma anche il punto della memoria in cui la riga comincia.

Torniamo al furgone della sezione sulla memoria, che consegna soltanto pacchi
già ordinati per via: le consegne piene possono partire solo dall'inizio di
una via, mai da metà. Una tabella con le misure giuste, ma con il primo numero
a metà di una via, costringe a spezzare ogni consegna in due, e così,
nonostante le misure giuste, nessuna consegna parte piena. Succede più spesso
di quanto si pensi, per esempio quando si lavora su un ritaglio di una tabella
più grande invece che sulla tabella intera.

La seconda ragione non riguarda né la forma delle tessere né il punto in cui
comincia la riga, ma quante cucine restano ferme all'ultimo giro, quando il
lavoro non si divide in parti uguali. Le cucine sono gli Streaming
Multiprocessor, le unità in cui è divisa la GPU (su una A100 sono 108).

Il lavoro si distribuisce a giri: ogni cucina riceve una tessera e, quando ha
finito, ne riceve un'altra. Se le tessere necessarie a coprire la tabella
sono, poniamo, centodieci, le prime centootto riempiono un giro, e le due
rimaste ne occupano un secondo tutto per loro, mentre le altre centosei
cucine restano ferme. Servono così due giri per fare poco più del
lavoro di uno, e il tempo quasi raddoppia. Per questo [certe misure «tonde»
vanno peggio di misure vicine]{.pt-matita}, e chi non conosce questo secondo
effetto dà la colpa alla tessera, che non c'entra.
`````

`````{tab} Superiore
La prima precisazione riguarda il requisito effettivo, che non si applica alle
dimensioni logiche ma all’**allineamento in byte** (multipli di 16 byte sulla
dimensione principale). Di conseguenza, una matrice con $M$, $N$ e $K$
multipli di 8 ma con un *passo di riga* non allineato non può comunque usare
il percorso veloce. Il passo di riga (*stride*) è la distanza in memoria fra
l'inizio di una riga e l'inizio della successiva, e in una vista o in una
fetta non coincide con la larghezza.

La seconda precisazione è che, accanto alla quantizzazione delle tessere (le
tessere incomplete sul bordo della matrice), ne esiste una gemella, la
**wave quantization**, che non dipende dalla tessera ma dal numero
di SM. Se il numero di tessere da calcolare supera di poco un multiplo degli
SM disponibili (108 su A100, con un blocco per SM alla volta; se ogni SM ne
ospita di più, il multiplo è quello dei blocchi che la scheda esegue
contemporaneamente), l'ultima ondata di blocchi impegna pochissimi SM, e tutti
gli altri restano fermi. Con un'ondata piena più una tessera (109 tessere su
108 SM) il tempo quasi raddoppia, e con $w$ ondate piene più una tessera
cresce di circa $1/w$. Per questo motivo [certe dimensioni di batch «tonde»
vanno peggio di dimensioni vicine]{.pt-matita}, e chi non conosce questo
secondo effetto lo attribuisce alla tessera, che non c'entra.
`````

Il tiling, in sintesi, riusa i dati che ha già in shared memory e così riduce
i byte da spostare: l'intensità aritmetica sale, e sul roofline della sezione
sulla memoria il kernel si sposta verso destra, dal limite della memoria verso
quello del calcolo. Da solo, però, non basta a tenere occupati i tensor core,
e lo completano il riuso fra blocchi nella cache L2 e quello nei registri.

La stessa idea, cioè riorganizzare un calcolo per non rileggere mai dalla
memoria lontana ciò che si può tenere vicino, applicata ai confronti fra le
parole di un testo dà origine alla
{doc}`FlashAttention </GPU/flash-attention>` {cite}`dao2022flashattention`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Quasi tutto il calcolo di una rete neurale è fatto di moltiplicazioni fra
  tabelle di numeri, ma il tempo non si divide nella stessa proporzione: le
  operazioni che fanno pochi conti per ogni numero letto richiedono più tempo
  di quanto la loro quantità farebbe pensare. La moltiplicazione fra tabelle
  ha un nome che si incontra ovunque, GEMM, e a ogni generazione di schede i
  produttori la riscrivono per sfruttare la scheda fino in fondo.
- Eseguirla nel modo ovvio, una casella del risultato alla volta, vuol dire
  correre in dispensa a riprendere gli stessi ingredienti centinaia di volte.
  A ogni viaggio si fanno pochi conti e i viaggi sono tantissimi, quindi a
  fissare il ritmo è la dispensa.
- Il rimedio è il tiling: si porta sul ripiano un blocchetto di ciascuna
  tabella e lo si usa per tutti i prodotti a cui può servire prima di
  scartarlo, così che basti un viaggio invece di cento. Più il blocchetto è
  grande, meglio è, ma le mani che tengono i risultati a metà sono poche. I
  programmi veri, inoltre, applicano il tiling due volte, a due scale:
  blocchetti grandi sul ripiano, che riducono i viaggi in dispensa, e
  blocchetti piccolissimi in mano a ciascun cuoco, che non tolgono nemmeno un
  viaggio ma sciolgono la fila al ripiano.
- Il tiling, però, da solo non basta. Supera il pareggio delle unità di
  calcolo ordinarie, ma nessuna tessera arriva a quello molto più alto
  richiesto dalle unità costruite per moltiplicare tabelloni, perché i
  risultati parziali restano in mano ai cuochi e le mani sono poche. A rendere
  veloci le moltiplicazioni vere è il cassetto comune fra le squadre (la
  *cache L2*): chi organizza il lavoro fa partire insieme le squadre che
  chiedono le stesse cassette, e tutte le altre ritrovano lì la cassetta
  chiesta dalla prima.
- I tensor core sono il timbro che compila un'intera tabellina in un colpo
  solo, sessantaquattro moltiplicazioni per battito, con i numeri arrotondati
  ma il totale tenuto preciso. Sono la parte più veloce di una GPU, e si
  attivano chiedendo a PyTorch di usare la mezza precisione.
- Il problema si può affrontare anche dalla parte opposta: invece di andare a
  prendere i dati, li si fa scorrere fra postazioni vicine, come su una catena
  di montaggio, e il totale scende lungo la colonna raccogliendo un prodotto a
  ogni postazione. Questa macchina si chiama array sistolico
  {cite}`kung1982why` ed è la scelta della TPU di Google
  {cite}`jouppi2017datacenter`, bravissima nelle moltiplicazioni fra tabelle e
  inadatta a tutto il resto. Il confronto con una GPU, però, ha una riserva:
  il primo di quei capannoni lavorava con numeri interi corti e serviva a far
  rispondere un modello già addestrato, non ad addestrarlo.
- Restano due regole pratiche, che valgono anche per chi non scriverà mai un
  programma per GPU: dare alle tabelle misure tonde (multipli di 8 o 16) e
  usare la mezza precisione, cioè i numeri scritti nella metà dello spazio.
  Sono guadagni quasi gratuiti, ma a volte non arrivano, e la colpa non è della
  tessera: o la tabella comincia nel punto sbagliato della memoria, o l'ultimo
  giro di lavoro lascia ferme quasi tutte le cucine.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il GEMM (*GEneral Matrix Multiply*) concentra quasi tutti i FLOP di una
  rete, ma non tutto il tempo: in un passo di addestramento di BERT, il 99,8%
  dei FLOP e il 61% del tempo {cite}`ivanov2021data`. Il prodotto
  $\mathbf{C} = \mathbf{A}\mathbf{B}$, con $\mathbf{A}$ di forma $(M,K)$ e
  $\mathbf{B}$ di forma $(K,N)$, costa circa $2 M N K$ FLOP.
- La versione ingenua rilegge continuamente dalla HBM le stesse righe e
  colonne: nel modello senza cache l'intensità aritmetica resta ferma a
  $\tfrac14$ FLOP/byte, indipendentemente dalla dimensione delle matrici
  (nella realtà la L1, la L2 e il broadcast all'interno del warp recuperano
  qualcosa, ma si tratta di un riuso *sperato*, non garantito dal programma).
  In ogni caso il kernel resta profondamente memory-bound.
- Il tiling suddivide $\mathbf{C}$ in tessere e carica in shared memory una
  volta sola i blocchi di $\mathbf{A}$ e $\mathbf{B}$, per poi riusarli: con
  tessere $T \times T$ l'intensità sale a circa $T/4$ FLOP/byte. Con $T = 32$
  vale 8 in `float32` e 16 in `float16` (dove $I \approx T/2$). Il tiling
  supera il primo ginocchio, 10 con i CUDA core, ma non il secondo, 161 con i
  tensor core su A100. Con tessere $B_M \times B_N$ l'intensità è
  $2B_MB_N/((B_M+B_N)s)$, e a limitarla sono gli accumulatori nei registri (256
  KB per SM), non la shared memory: la tessera $256 \times 256$ darebbe 128, la
  $128 \times 128$ dei GEMM industriali dà 64. A tenere i GEMM reali lontani
  dal limite della HBM è la cache L2, che serve le tessere richieste da più
  blocchi, e le librerie ordinano di proposito il lancio dei blocchi perché
  questo accada. Su un GEMM $8192^3$ in `float16` il traffico nel modello
  senza cache è di 17 GB, cioè $8{,}9$ ms contro $3{,}5$ ms di calcolo; il
  limite inferiore, con riuso perfetto, è di 400 MB, cioè $0{,}21$ ms, e il
  traffico reale sta in mezzo. Il secondo livello di tessere, quello nei
  registri, risolve un problema diverso: per alimentare i tensor core dalla
  shared memory servono 16 FLOP per byte letto, e un thread che legge da sé i
  due operandi di ogni prodotto ne ottiene mezzo. Esiste un roofline per ogni
  livello della piramide, e ogni livello di tiling supera il proprio
  ginocchio. L’$n/6$ è un limite ideale; per l'algoritmo che esegue tutti gli
  $n^3$ prodotti l'intensità raggiungibile cresce come $\sqrt{M_\text{chip}}$,
  non come $n$ {cite}`hongkung1981io`.
- I tensor core (dal 2017, con Volta) eseguono a ogni colpo di clock un
  piccolo prodotto fra matrici con accumulo,
  $\mathbf{D} = \mathbf{A}\mathbf{B} + \mathbf{C}$ (64 FMA per unità, su
  tessere $4\times4$ nella forma Volta), in precisione mista
  {cite}`micikevicius2018mixed`, con ingressi a 16 bit e accumulo a 32 bit. Il
  throughput cresce di circa un ordine di grandezza, considerando i picchi
  densi (le schede tecniche mostrano anche il doppio, con sparsità 2:4).
  `cuBLAS`/`cuDNN` li usano al posto tuo.
- L’array sistolico {cite}`kung1982why` affronta lo stesso problema dalla
  parte opposta: invece di andare a prendere i dati, li fa scorrere fra unità
  adiacenti, e il riuso è ottenuto dalla geometria invece che da una cache. La
  TPU {cite}`jouppi2017datacenter` usa la variante *weight stationary*: i pesi
  sono precaricati e fermi, le attivazioni entrano da sinistra, e le somme
  parziali scendono verso gli accumulatori posti sotto l'array. Ne risultano
  la massima efficienza sul GEMM e la rigidità su tutto il resto; il confronto
  con una GPU, inoltre, ha una riserva, perché quell'array moltiplica interi a
  8 bit e serve solo per l'inferenza.
- Raramente scriverai un GEMM a mano, ma il tiling spiega perché le forme
  «tonde» (allineamento a 16 byte, più che multipli logici di 8/16) e la mezza
  precisione rendono il calcolo più veloce, e perché esiste una *wave
  quantization*, legata al numero di SM, che le forme tonde non risolvono.
- Lo stesso schema, cioè riuso in shared memory e tensor core, si ritrova
  applicato all'attenzione in FlashAttention {cite}`dao2022flashattention`.
```
`````
