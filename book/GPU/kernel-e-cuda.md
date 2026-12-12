---
titolo_ricerca: "Kernel GPU: Triton, fusione e torch.compile"
descrizione: "Che cos'è un kernel e come si scrive per la GPU: un programma per
  migliaia di thread, un esempio in Triton, il costo dei lanci, la fusione e
  torch.compile."
---
# Kernel: dare ordini a migliaia di thread

Quando scrivi `c = a + b` su due tensori PyTorch che si trovano sulla GPU,
l'operazione sembra la più semplice possibile: è la stessa somma che faresti
su due numeri. Se però `a` e `b` contengono un milione di elementi ciascuno,
quella riga fa partire un piccolo programma, lanciato in un colpo solo su un
milione di minuscoli esecutori: ognuno somma la propria coppia di numeri, e
lavorano tutti in parallelo. Un programma di questo tipo si chiama
**kernel**.

Il kernel è l'unità di lavoro che la GPU esegue. La stessa parola ha anche
un altro significato, incontrato con il {doc}`kernel trick
</MachineLearning/svm-kernel>`: lì il kernel è una regola che assegna un
numero a ogni coppia di punti. I due kernel hanno in comune soltanto il nome,
che in inglese significa «nocciolo».

La {doc}`sezione sull'architettura <architettura-gpu>` ha mostrato *chi*
esegue il lavoro (gli Streaming Multiprocessor, i warp da 32 thread), e quella
{doc}`sulla memoria <gerarchia-memoria>` *da dove* arrivano i dati. Resta da
vedere *che cosa* eseguono, cioè il kernel, e come lo si scrive.

## Un programma solo, un milione di esecutori

Al primo incontro sorprende che un kernel non descriva il lavoro intero:
descrive quello di *un solo* esecutore, un thread, su una piccola porzione
dei dati.

Per semplicità consideriamo un kernel che lavora su un array a una dimensione
(in PyTorch, un tensore a una dimensione): in questo caso il thread numero 7
si occupa dell'elemento in posizione 7, e così via.

[Il kernel, dunque, si scrive per un solo esecutore e si lancia su
tutti]{.pt-matita}. «Lanciare» è qui il verbo tecnico, e significa consegnare
il programma alla GPU indicandole su quanti esecutori farlo partire. L'insieme
di questi esecutori è la griglia (*grid*), già incontrata nella sezione
sull'architettura: è formata da tutti i blocchi. Tutti eseguono lo stesso
codice su dati diversi e, per sapere *su quali*, ciascuno come prima cosa
ricava il proprio numero.

`````{tab} Elementare

Devi consegnare a mano un milione di volantini, uno per ogni cassetta della
posta, e hai a disposizione un esercito. Non scrivi un milione di ordini
diversi, ma uno solo, valido per tutti i soldati: «ricava il tuo numero da ciò
che hai cucito sulla divisa, va’ alla cassetta con quel numero e infilaci il
volantino». Poi leggi l'ordine ad alta voce una volta, e l'intero esercito
parte.

Il soldato numero 0 va alla cassetta 0 e il soldato numero 999.999 alla
cassetta 999.999, tutti insieme. L'ordine è identico per tutti;
cambia soltanto il numero, che ciascun soldato ricava da sé per sapere di
quale cassetta occuparsi.

Sulla divisa, però, non c'è scritto «999.999»: come in un esercito vero, c'è
scritto a quale squadra il soldato appartiene e che posto occupa nella fila.
Le squadre hanno tutte la stessa dimensione, e ogni soldato sa quanto sono
grandi. Con queste tre informazioni il calcolo è immediato: il soldato
moltiplica il numero di squadre che ha davanti per il numero di soldati di una
squadra, e aggiunge il posto che occupa nella propria.

Ad esempio, con squadre da quattro soldati e contando da zero, chi occupa il
posto 2 della squadra 1 ha davanti una squadra intera, cioè quattro cassette;
da lì conta altri due posti, e la sua cassetta è quindi la 6. La
{numref}`fig-kernel-indice` mostra questo calcolo.

Un kernel è proprio quell'ordine unico: poche righe, scritte pensando a *un
solo* esecutore, che la GPU fa eseguire in parallelo a tutto l'esercito. La
riga «calcola il tuo numero» è la più importante di tutte, perché senza di
essa i soldati si accalcherebbero tutti davanti alla stessa cassetta.

All'ordine manca però ancora una riga. Serve perché le squadre hanno tutte la
stessa dimensione, mentre il numero delle cassette non è sempre un multiplo di
quella dimensione. Con dieci cassette e squadre da quattro, due
squadre coprono otto cassette e per le ultime due ne serve una terza: partono
così dodici soldati per dieci cassette.

I due soldati in più andrebbero a cercare la cassetta 10 e la cassetta 11,
che nel palazzo non esistono. Chi non trova la propria cassetta, però, lascia
comunque il volantino da qualche parte, sotto una porta o nella buca del
vicino, cioè dove non doveva andare. Per questo l'ordine termina così: «se il
tuo numero supera l'ultima cassetta, fermati e non consegnare».

`````

`````{tab} Superiore

Questo stile di programmazione si chiama **SPMD**, *Single Program, Multiple
Data*: un unico programma, eseguito in molte copie, ciascuna su una porzione
diversa dei dati. Sull'hardware NVIDIA si realizza nel modello SIMT, già
descritto nella sezione sull'architettura: i 32 thread di un warp ricevono la
stessa istruzione nello stesso momento, e l'hardware raggruppa per l'emissione
i thread che si trovano allo stesso punto del programma. Dal 2017, tuttavia,
ciascun thread dispone di un proprio program counter, e l'avanzamento in
blocco del warp non è quindi più garantito per costruzione.

Nel modello CUDA {cite}`nickolls2008scalable` il kernel è una funzione
(marcata `__global__` nel C per GPU) che riceve implicitamente le coordinate
del thread che la sta eseguendo, all'interno della gerarchia griglia → blocco
→ thread già introdotta. Per orientarsi bastano tre variabili predefinite:

- `threadIdx`, la posizione del thread *dentro* il suo blocco;
- `blockIdx`, la posizione del blocco *dentro* la griglia;
- `blockDim`, quanti thread ha ogni blocco.

A partire da queste variabili, la prima riga di quasi ogni kernel calcola
l’**indice globale** del thread, cioè il numero che lo identifica in modo
univoco nell'intera griglia:

$$
i = \text{blockIdx} \cdot \text{blockDim} + \text{threadIdx},
$$

dove $i$ è l'indice dell'elemento di cui si occupa *questo* thread
({numref}`fig-kernel-indice`). Le tre variabili sono in realtà terne, con le
componenti `.x`, `.y` e `.z`, perché griglia e blocchi si possono disporre su
una, due o tre dimensioni. Su un array a una dimensione si usa soltanto la
componente `x`, e l'indice diventa `blockIdx.x * blockDim.x + threadIdx.x`.

Con blocchi da 4 thread, ad esempio, il thread `threadIdx=2` del blocco
`blockIdx=1` lavora sull'elemento $1 \cdot 4 + 2 = 6$. Calcolato l'indice, il
resto del kernel è codice ordinario: legge `x[i]`, esegue il calcolo e scrive
`y[i]`. L'unica cautela riguarda l'ultimo blocco, che si estende oltre la fine
dell'array se la lunghezza non è un multiplo della dimensione del blocco; in
quel caso serve un controllo `i < n`, perché i thread in eccesso non scrivano
fuori dai bordi.

Nel C per GPU un kernel completo occupa poche righe. Questo kernel calcola
$\mathbf{y} = \max(0,\, a\mathbf{x} + b)$, la stessa operazione che fra poco
scriveremo in Triton:

```{code-block} cuda
:class: pt-non-eseguibile

__global__ void fused_kernel(const float* x, float* out, float a, float b,
                             int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // indice globale
    if (i < n) out[i] = fmaxf(a * x[i] + b, 0.0f);  // un elemento per thread
}

// lancio: blocchi da 256 thread, tanti quanti ne servono per n elementi
fused_kernel<<<(n + 255) / 256, 256>>>(x, out, a, b, n);
```

Fra le parentesi angolari si indicano il numero di blocchi della griglia e il
numero di thread per blocco. L'espressione $(n + 255)/256$ calcola la
divisione arrotondata per eccesso, ed è scritta in questa forma perché in C
la divisione fra interi tronca il risultato. In questo modo, quando $n$ non è
un multiplo di 256, si lancia un blocco in più, e la guardia `i < n` ferma gli
ultimi thread di quel blocco, che cadrebbero oltre la fine dell'array.

`````

```{figure} ../figures/kernel-griglia-indice.svg
:name: fig-kernel-indice
:alt: "Un array di otto elementi indicizzati da 0 a 7; sotto, otto thread raggruppati in due blocchi da quattro, ciascuno collegato da una freccia all'elemento dell'array di cui si occupa. Il thread con threadIdx 2 del blocco 1 è evidenziato in terracotta: la formula i = blockIdx per blockDim più threadIdx dà 1 per 4 più 2, cioè 6, l'elemento anch'esso evidenziato."
:width: 90%

Il calcolo dell'indice globale. Ogni thread conosce due cose, il blocco a cui
appartiene e il posto che occupa dentro il blocco, e da queste due ricava il
proprio numero, unico in tutta la griglia. Nella figura il terzo thread del
secondo blocco (i blocchi sono da quattro thread, e si conta da zero) ottiene
$1 \cdot 4 + 2 = 6$, e si occupa quindi dell'elemento numero 6. La riga che
calcola l'indice è l'unica che distingue un esecutore dall'altro; il resto
del kernel è identico per tutti.
```

## Un kernel in Python: Triton

Storicamente un kernel si scrive in C, il linguaggio di programmazione che si
usa quando si vuole controllare ogni dettaglio della macchina. È un linguaggio
potente ma faticoso: chi lo usa deve calcolare gli indici a mano, decidere in
quale memoria collocare ogni numero e tenere conto delle caratteristiche della
scheda che ha davanti.

Nel 2019 Philippe Tillet ha proposto un'alternativa, **Triton**
{cite}`tillet2019triton`, che ha cambiato il modo di scrivere i kernel: è un
linguaggio in cui si ragiona per *tessere*, cioè per riquadri di dati di forma
fissa, invece che per singolo esecutore. Quella prima versione era però
ancora un dialetto del C. La versione scritta *dentro* Python, quella con cui
i kernel Triton si scrivono oggi, arriva nel 2021, quando Tillet la pubblica
presso OpenAI {cite}`tillet2021triton`.

Triton interessa da vicino anche chi non scrive kernel a mano. Nella
sezione {doc}`«Prestazioni e scala» </PyTorch/prestazioni>` la riga
`torch.compile` chiedeva a PyTorch di riscrivere il programma in una forma più
efficiente, e il linguaggio in cui PyTorch lo riscrive è proprio Triton.
Guardare un kernel Triton, quindi, vuol dire vedere che cosa produce quella
riga.

Scriviamo ora un kernel che calcola in un solo passaggio $\mathbf{y} =
\max(0,\; a \mathbf{x} + b)$. In altre parole, il kernel prende ogni numero
del tensore, lo moltiplica per $a$, aggiunge $b$ e, se il risultato è
negativo, lo sostituisce con uno zero. Con $a = 2$ e $b = 1$, ad esempio, da
$3$ si ottiene $7$, mentre da $-4$ si otterrebbe $-7$, che diventa $0$.

L'ultimo passaggio («se è sotto zero, metti zero») è la ReLU, incontrata fra
le {doc}`funzioni di attivazione </RetiNeurali/funzioni-attivazione>` delle
reti neurali, dove la sequenza di moltiplicazione, somma e ReLU ricorre di
continuo. Nel codice, il kernel vero e proprio è formato dalle
sette righe di calcolo della funzione `fused_kernel`; il resto serve a
lanciarlo.

```python
import os
import torch
if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"   # senza GPU, Triton interpreta il kernel sulla CPU
import triton
import triton.language as tl

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

@triton.jit
def fused_kernel(x_ptr, out_ptr, a, b,
                 n_elementi, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)                    # indice del blocco di programma
    inizio = pid * BLOCK_SIZE
    offsets = inizio + tl.arange(0, BLOCK_SIZE)    # gli indici che questo blocco elabora
    mask = offsets < n_elementi                    # non uscire dal bordo dell'array
    x = tl.load(x_ptr + offsets, mask=mask)        # UNA lettura dalla memoria
    y = tl.maximum(a * x + b, 0.0)                  # a*x + b e poi ReLU, tutto insieme
    tl.store(out_ptr + offsets, y, mask=mask)      # UNA scrittura in memoria


def fused_relu(x, a, b):
    out = torch.empty_like(x)
    n = out.numel()
    # quanti blocchi di programma servono per coprire tutti gli elementi
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    fused_kernel[grid](x, out, a, b, n, BLOCK_SIZE=1024)
    return out


x = torch.tensor([3.0, -4.0], device=dispositivo)  # sulla GPU, se c'è
print(fused_relu(x, a=2.0, b=1.0).cpu())
```

```text
tensor([7., 0.])
```

`````{tab} Elementare

Rispetto all'esercito di prima cambia chi riceve l'ordine.
Con CUDA (il sistema per programmare le GPU introdotto da NVIDIA) l'ordine si
dà al singolo soldato, che si occupa di una cassetta sola; in Triton lo si dà
a un'intera squadra: «voi della seconda squadra, occupatevi delle cassette
dalla 1024 alla 2047».

Il lotto assegnato a ogni squadra è di 1024 cassette, molte più delle quattro
dell'esempio di prima, e corrisponde alla riga `BLOCK_SIZE=1024` del codice.
Quanti soldati abbia la squadra, invece, l'ordine non lo dice: se non lo
indichi tu lo decide Triton. In ogni caso i soldati sono meno delle cassette,
e ognuno si occupa di parecchie cassette.

La dimensione del lotto non si sceglie a piacere: deve essere una potenza di
due, come 256, 512 o 1024. Lo richiede il programma che traduce l'ordine in
istruzioni per la macchina, detto **compilatore**: sa dividere in parti
uguali soltanto le dimensioni che si possono dimezzare fino in fondo, e
davanti a una dimensione come 96 si ferma con un errore.

Conviene anche che il lotto sia un multiplo di 32, per un'altra ragione: i
soldati marciano in plotoni da 32, e un lotto più piccolo lascerebbe un
plotone con dei posti vuoti. Ogni potenza di due da 32 in su soddisfa tutte e
due le condizioni.

Quale potenza di due convenga, invece, non si può stabilire a tavolino:
dipende dalla scheda e dal calcolo richiesto, e per trovarla se ne provano
alcune e si misura il tempo di ciascuna. Il numero scelto va scritto
nell'ordine prima che l'esercito parta, perché il compilatore deve conoscerlo
in anticipo e prepara istruzioni pensate apposta per lotti di quella
dimensione.

A questo punto si conta quanti lotti servono, e anche qui qualcosa avanza.
Dividendo un milione di cassette in lotti da 1024 si ottengono 976 lotti pieni
e un resto di 576 cassette: partono quindi 977 squadre, e l'ultima riceve un
lotto in cui 448 cassette non esistono. Per queste vale la regola di prima,
cioè chi supera l'ultima cassetta si ferma. Nel codice se ne occupa la riga
`mask`, che indica quali indici sono validi.

Come i soldati della squadra si dividano poi il lotto non lo decidi tu: lo
decide Triton, che quasi sempre tiene occupati i soldati come farebbe un
esperto scrivendo il kernel a mano. [Tu ragioni per lotti, e ai dettagli
pensa il compilatore]{.pt-matita}. Per questo un kernel Triton si scrive in
un Python leggibile, senza occuparsi né dell'indice del singolo esecutore né
della memoria in cui collocare i numeri.

Non tutti gli ordini, però, si possono eseguire lavorando ciascuno per conto
proprio. Se alla squadra si chiede quanti volantini restano in tutto, i
numeri dei singoli soldati vanno sommati, e passarli di mano in mano, uno
dopo l'altro, richiederebbe trentuno passaggi in un plotone di trentadue. I
soldati sommano invece i numeri a coppie, poi sommano a coppie i risultati, e
così via: in cinque turni il plotone ha il suo totale, e lo stesso
procedimento si ripete poi fra i plotoni della squadra.

Quando i numeri hanno la virgola, ogni somma arrotonda il risultato, per cui
l'ordine in cui si eseguono le somme influisce sull'ultima cifra: due squadre
organizzate in modo diverso possono ottenere totali che differiscono proprio
in quella cifra.

`````

`````{tab} Superiore

Leggiamo il codice riga per riga. Il decoratore `@triton.jit` indica a Triton
di compilare la funzione in un kernel per GPU. La chiamata
`tl.program_id(axis=0)` è l'analogo del `blockIdx` di CUDA, e restituisce
il numero che identifica *questa* istanza del programma. A partire da esso,
`offsets` costruisce con `tl.arange` l'elenco degli indici di cui l'istanza
si occupa, e `mask` seleziona quelli validi (gli altri, oltre la fine
dell'array, verranno ignorati). Infine `tl.load` legge dalla memoria le sole
posizioni valide, `tl.maximum(a * x + b, 0.0)` esegue tutti i calcoli *sui
dati appena caricati* e `tl.store` scrive il risultato.

La funzione `fused_relu` esegue il **lancio**: alloca l'uscita, calcola
quante istanze servono (`triton.cdiv`, la divisione arrotondata per eccesso)
e invoca il kernel con la sintassi `fused_kernel[grid](...)`.

Rispetto a CUDA il livello di astrazione sale nettamente: un'istanza di
programma di Triton (*program instance*, identificata da un `pid`) non è un
thread, ma elabora un intero blocco di `BLOCK_SIZE` elementi. Il
programmatore lavora su vettori e tessere (`offsets` è un vettore di indici,
`x` un vettore di valori), mentre [il compilatore Triton distribuisce quel
lavoro sui thread e sui warp dell'SM]{.pt-matita}, sceglie la disposizione
dei dati (*layout*) e genera gli accessi coalescenti descritti nella sezione
sulla memoria. Triton si colloca così un livello sopra CUDA, dove si scrive
esplicitamente che cosa fa *un* thread, e un livello sotto PyTorch.

`BLOCK_SIZE` è un `tl.constexpr`, cioè una costante nota al momento della
compilazione, che Triton usa per generare codice specializzato (per srotolare i
cicli e dimensionare i registri). Deve essere una potenza di due, perché
`tl.arange` accetta solo intervalli di quell'ampiezza. È inoltre uno dei
parametri di cui l’*autotuning* cerca il valore migliore: ne prova diversi al
primo lancio e tiene il più veloce.

Il kernel dell'esempio si può eseguire davvero, e per vederlo lavorare non
serve nemmeno una GPU: con la variabile d'ambiente `TRITON_INTERPRET=1`
Triton esegue il kernel in un interprete sulla CPU, un'istanza di programma
alla volta. Con $a = 2$ e $b = 1$, da $3$ si ottiene $7$ e da $-4$ si ottiene
$0$, cioè i valori calcolati a mano prima del codice.

Per vedere in che cosa il compilatore trasforma il kernel si usa
`triton.compile`, che lo traduce in **PTX** per un'architettura indicata
esplicitamente, come `sm_90`, anche se sulla macchina quell'architettura
non è presente. Il PTX è il linguaggio intermedio con cui NVIDIA descrive un
programma per GPU, e il driver lo traduce poi nelle istruzioni della scheda
effettivamente installata.

Nel PTX la moltiplicazione e la somma non compaiono come due istruzioni
separate: al loro posto c'è un'unica `fma.rn.f32` (*fused multiply-add*).
Anche questa è una fusione, ma di genere diverso da quella del kernel
dell'esempio: invece di riunire più operazioni in un solo kernel, avviene
dentro una singola istruzione. Non risparmia né un lancio né un accesso
alla memoria, ma arrotonda una volta sola invece di due, e il risultato non
coincide quindi bit per bit con quello di una moltiplicazione seguita da una
somma. Per questo l'interprete sulla CPU, che esegue le due operazioni con
due arrotondamenti, può differire dalla GPU nell'ultima cifra. La GPU vera
serve dunque a misurare la velocità, mentre il risultato del kernel si può
verificare anche sulla CPU, a meno di quell'ultima cifra.

Non tutte le operazioni agiscono elemento per elemento. Una **riduzione**
(*reduction*), come la somma o il massimo di $K$ valori, si esegue in due
tempi: prima ogni thread accumula in sequenza la propria parte dei valori,
poi i risultati parziali si combinano ad albero, in un numero di passi pari
al logaritmo in base due del numero di thread coinvolti. Dentro un warp i 32
valori si combinano con le istruzioni che scambiano registri fra i thread
(`__shfl_down_sync` in CUDA), mentre fra i warp di uno stesso blocco i valori
passano dalla shared memory. In Triton basta invece `tl.sum` applicata a una
tessera, perché l'albero lo costruisce il compilatore. La riduzione è
l'operazione di base della softmax e delle normalizzazioni.

Poiché la somma in virgola mobile non è associativa, l'ordine in cui l'albero
combina i valori influisce sull'ultima cifra: due esecuzioni che dividono la
somma fra un numero diverso di blocchi possono differire in quella cifra.

`````

## Ogni lancio si paga: perché fondere

Ci si può chiedere perché scrivere un kernel fuso come quello di Triton, che
esegue tre operazioni in un solo passaggio, invece di usare in PyTorch la
semplice riga `y = torch.relu(a * x + b)`. La ragione è che, nel modo di
esecuzione predefinito, ciascuna delle tre operazioni di quella riga
(moltiplicare, sommare, azzerare i negativi) diventa un kernel distinto. I tre
kernel vengono lanciati uno dopo l'altro, e ogni lancio ha un costo. Questo
modo di esecuzione si chiama *eager*, «impaziente», perché esegue ogni
operazione appena la incontra, senza aspettare di aver letto il resto del
programma.

`````{tab} Elementare

Lanciare un kernel è come telefonare a un fornitore per fare un ordine: c'è
un costo fisso, il tempo per comporre il numero e spiegarsi, che resta lo
stesso per un ordine grande come per uno minuscolo. Scrivere
`relu(a * x + b)` nel modo più diretto vuol dire quindi fare tre telefonate:
una per la moltiplicazione, una per la somma e una per la ReLU.

Più delle telefonate, però, pesa un altro costo: a ogni telefonata parte
anche un camion, che si paga in proporzione alla merce trasportata. L'intero
array viene caricato dalla memoria, gli si applica un solo piccolo calcolo e
lo si rispedisce indietro, per poi caricarlo di nuovo alla telefonata
successiva. In tutto sono tre viaggi di andata e ritorno con un milione di
numeri, quando sarebbe bastato un viaggio solo.

**Fondere** i kernel vuol dire fare una telefonata sola e
mandare un camion solo: i dati arrivano una volta, si eseguono tutte e tre le
operazioni mentre sono a portata di mano, e il risultato si riscrive in
memoria una volta.

Il guadagno dipende dal rapporto fra il tempo del trasporto e quello del
lavoro, e in questo caso il trasporto prevale nettamente: su ogni numero
bisogna eseguire una moltiplicazione, una somma e un confronto con lo zero,
tre passi che durano molto meno del viaggio che ha portato il numero a
destinazione. Se i viaggi scendono da tre a uno, quindi, anche il tempo
scende quasi nella stessa proporzione.

Se invece su ogni numero ci fosse mezz'ora di calcoli da fare, il tempo delle
telefonate e dei viaggi sarebbe trascurabile, e fondere non produrrebbe
nessuna differenza misurabile. In generale, [la fusione fa guadagnare tempo
dove il trasporto pesa più del calcolo]{.pt-matita}, come accade in quasi
tutte le operazioni che una rete esegue sui numeri uno per uno.

Il vantaggio della fusione ha però un limite. Togliendo un viaggio dopo
l'altro si arriva al punto in cui il trasporto smette di rallentare il lavoro
e il tempo comincia a dipendere dal calcolo: da lì in poi, fondere altre
operazioni non fa guadagnare più niente.

`````

`````{tab} Superiore

I costi sono due, e ogni kernel li comporta entrambi. Il primo è il
**costo di lancio** (*launch overhead*): ogni invocazione di un kernel
richiede alla CPU di preparare il lancio e inviarlo alla GPU. È un costo
dell'ordine dei microsecondi, che diventa visibile quando si moltiplica per
una catena di molte operazioni leggere.

Il secondo costo, più pesante, è il traffico di memoria. Le operazioni
*elemento per elemento*, in particolare, hanno un'intensità aritmetica
bassissima: come si è calcolato con il roofline nella {doc}`sezione sulla
memoria <gerarchia-memoria>`, una somma vettoriale esegue circa $1$ FLOP ogni
$12$ byte spostati, ed è quindi fortemente *memory-bound*. Tre operazioni
separate leggono e riscrivono l'array tre volte, mentre il kernel fuso lo fa
una volta sola. A parità di FLOP, [ridurre i byte spostati alza l'intensità
aritmetica e sposta l'operazione verso destra sul roofline]{.pt-matita}, dal
tetto di banda verso quello di calcolo.

È ciò che fa la kernel fusion di `torch.compile`, descritta in «Prestazioni e
scala»: TorchInductor riconosce le catene di operazioni che si possono
fondere e genera per ciascuna un unico kernel Triton, in modo che la memoria
venga letta e scritta una volta invece di $k$, quante sono le operazioni
della catena. Il guadagno è tanto maggiore quanto più il calcolo è
memory-bound, ed è quindi considerevole per gran
parte delle operazioni diverse dai prodotti fra matrici.

`````

## Da PyTorch al kernel: `eager` contro `compile`

A questo punto si capisce che cosa succede dietro ogni riga di PyTorch, e
perché `torch.compile` cambia i tempi di esecuzione. PyTorch può passare dal
codice ai kernel per due strade.

`````{tab} Elementare

Le telefonate di prima descrivono il modo in cui PyTorch lavora normalmente,
detto *eager*: il programma viene eseguito un'operazione alla volta, e ogni
operazione è una telefonata. È un modo molto comodo, perché vedi il risultato
di ogni passo appena lo scrivi e, se qualcosa va storto, capisci subito quale
riga ha causato il problema. Il prezzo è quello appena visto: una telefonata
e un viaggio in memoria per ogni operazione.

La seconda strada si attiva con la riga `torch.compile`: invece di telefonare
un ordine alla volta, consegni la lista intera. PyTorch la legge tutta
*prima* di cominciare, riconosce le voci che si possono ordinare insieme e le
riscrive da sé come un ordine unico. In questo modo fonde le telefonate al
posto tuo, senza che tu debba scrivere niente.

Le richieste più impegnative restano affidate a specialisti, cioè a kernel
scritti a mano dal costruttore della GPU, mentre tutte le operazioni piccole
che le circondano vengono accorpate. [Ne risultano meno telefonate, meno
viaggi e lo stesso risultato, a meno dell'ultima cifra]{.pt-matita}. L'ultima
cifra può cambiare perché dentro un solo kernel il compilatore può anche
fondere una moltiplicazione e una somma in un'unica operazione, che arrotonda
una volta sola, e in virgola mobile ogni arrotondamento influisce sul
risultato.

`````

`````{tab} Superiore

In modalità **eager**, quella predefinita, ogni operazione tensoriale viene
smistata (*dispatch*) al kernel già compilato che le corrisponde, un'operazione
alla volta, nell'ordine in cui la scrivi. PyTorch delega le moltiplicazioni
fra matrici e le convoluzioni a librerie specializzate di NVIDIA, **cuBLAS** e
**cuDNN**, i cui kernel sono scritti e ottimizzati a mano dal produttore
dell'hardware (il GEMM a tessere su cui si basano è il tema della
{doc}`sezione sul GEMM <gemm-e-tensor-core>`). Per tutte le altre operazioni
(somme, ReLU, softmax, normalizzazioni) usa kernel CUDA propri, uno per
operazione. La modalità eager è flessibile e comoda per il debug, ma per ogni
operazione comporta un lancio, e una lettura e una scrittura dell'intero
tensore in memoria.

In modalità **compile** la catena cambia forma. Come descritto in
«Prestazioni e scala», TorchDynamo cattura la sequenza di operazioni in un
grafo e TorchInductor la ricompila. Le operazioni pesanti restano affidate a
cuBLAS e cuDNN, mentre le lunghe catene di operazioni elemento per elemento
che le circondano, che in eager sarebbero state dieci kernel e dieci passaggi
in memoria, vengono fuse in pochi kernel Triton generati al momento. Ne
risultano [meno lanci, meno traffico sulla HBM e una GPU sfruttata
meglio]{.pt-matita}. Dietro la riga `model = torch.compile(model)` si mette
quindi in moto un generatore di kernel fusi.

`````

La fusione, però, non riunisce tutto: molte operazioni restano kernel separati
(le moltiplicazioni fra matrici affidate alle librerie del costruttore,
l'attenzione, le normalizzazioni che stanno in mezzo), e ciascuno di questi
kernel richiede ancora un lancio.

Quando i kernel rimasti sono molti e ciascuno svolge poco lavoro, è il costo
dei lanci a determinare il tempo di esecuzione. È il caso tipico di un
modello linguistico non troppo grande che genera una parola alla volta per
poche persone contemporaneamente. Il tema è trattato per esteso nella
{doc}`sezione sui grandi modelli linguistici </Transformers/llm>` e in quella
su {doc}`LLMOps </MLOps/llmops>`, cioè sulla gestione dei modelli linguistici
in produzione. In questo regime la soluzione sono i **CUDA Graphs** (*graph*,
qui, è il grafo, cioè la rete delle operazioni con i loro collegamenti, e non
un grafico).

`````{tab} Elementare

Se da un fornitore compri ogni giorno la stessa lista di merci, telefonare
una voce alla volta, come si faceva prima, è tempo sprecato. La lista si detta
invece una volta sola, tutta intera, e il fornitore la registra come ordine
ricorrente: da quel momento basta una telefonata di tre secondi, «il solito»,
e parte tutto. Registrare la lista corrisponde a catturare il grafo, e «il
solito» è il CUDA Graph.

Il guadagno dipende da quanto pesa la telefonata rispetto alla merce. Se ogni
voce è un camion di mattoni, il viaggio dei camion dura molto più della
telefonata, e l'ordine ricorrente fa risparmiare poco. Se invece la lista è
fatta di trecento voci da una scatoletta ciascuna, chi deve lavorare la merce
resta con le mani in mano fra una scatoletta e l'altra, in attesa della
telefonata successiva: è in questo caso che «il solito» cambia tutto.

Un modello non troppo grande che genera una parola alla volta per poche
persone è una lista del secondo tipo: per ogni parola esegue centinaia di
operazioni piccole, e la scheda passa il tempo ad aspettare il processore che
gliele detta.

L'ordine ricorrente, però, si ripete sempre identico: le quantità sono quelle
registrate, e così pure il magazzino da cui i camion caricano la merce e in
cui la riportano (nella scheda, le posizioni della memoria in cui stanno i
dati). Per questo la merce nuova, prima di dire «il solito», va messa in quel
magazzino: i camion andranno a prenderla lì e non altrove.

Se un giorno servono nove pezzi di ogni voce invece di otto (per un modello,
nove persone da servire insieme invece di otto), «il solito» non va più bene.
Si registrano allora alcuni ordini ricorrenti di dimensioni diverse, per
quattro, per otto, per sedici, e ogni volta si chiede quello appena più
grande del necessario, accettando di ricevere qualche pezzo in più. Una lista
che cambia ogni volta, come quella per leggere testi sempre di lunghezza
diversa, si continua invece a dettare voce per voce.

«Il solito», infine, non elimina i camion: toglie le telefonate che
la fusione ha lasciato, ma non i viaggi in memoria. Per ridurre quelli serve
la fusione, e i due rimedi si sommano.

`````

`````{tab} Superiore

Il costo di lancio si osserva in un profilo temporale (`torch.profiler`, o
Nsight Systems di NVIDIA) sotto forma di intervalli vuoti fra un kernel e
l'altro sulla linea della GPU. Un carico si dice **launch-bound** quando la
CPU impiega a preparare e accodare i lanci più tempo di quanto la GPU impieghi
a eseguirli. È il regime della generazione autoregressiva con batch piccolo.

Consideriamo un passo di un Transformer con $n_\ell$ strati. Con i kernel
fusi di un motore di serving il passo esegue almeno una decina di kernel per
strato; eseguito operazione per operazione, ne esegue alcune decine. Se la
preparazione di un lancio richiede qualche microsecondo (un ordine di
grandezza, che dipende dal framework, dalla CPU e dal driver), un modello da
un miliardo di parametri con $n_\ell = 16$ impegna la sola CPU per circa
mezzo millisecondo a passo con i kernel fusi. Eseguito operazione per
operazione, la impegna da uno a due millisecondi.

In 16 bit lo stesso modello ha 2 GB di pesi, che legge a ogni passo: circa
0,6 ms su una scheda da 3,35 TB/s. Con i kernel fusi, quindi, i due
tempi si equivalgono, mentre operazione per operazione il collo di bottiglia è
la CPU. Con otto miliardi di parametri e $n_\ell = 32$, invece, i lanci
restano intorno al millisecondo, ma i pesi da leggere diventano 16 GB, cioè
quasi 5 ms, e il limite torna a essere la memoria.

Un CUDA Graph registra una volta sola la sequenza di kernel, con i loro
argomenti e gli indirizzi di memoria (**cattura**, *capture*), e la riesegue
con un solo lancio dalla CPU (**replay**). Poiché le dipendenze fra i nodi del
grafo sono note in anticipo, il driver le soddisfa senza tornare alla CPU fra
un kernel e l'altro.

Il limite del meccanismo è la staticità: il grafo fissa le forme dei tensori,
gli indirizzi e il flusso di controllo. Un ramo che dipende dai dati o una
dimensione che cambia richiedono quindi un grafo diverso, e prima di ogni
replay i dati nuovi vanno copiati nei tensori su cui il grafo è stato
catturato. Ogni grafo, inoltre, tiene riservata la memoria di quei tensori, e
durante la cattura non possono avvenire sincronizzazioni con la CPU (un
`.item()`, per esempio).

In PyTorch, `torch.compile(mode="reduce-overhead")` esegue la cattura e il
replay, e registra un grafo nuovo per ogni forma nuova che incontra. I motori
di serving vanno oltre: catturano una serie di grafi, uno per ciascuna
dimensione del batch prevista, fino a qualche centinaio di sequenze, ed
eseguono ogni passo di generazione con il grafo della dimensione uguale o
immediatamente superiore a quella richiesta, riempiendo i posti vuoti. La
lettura iniziale di un prompt lungo resta fuori dai grafi, oppure vi entra
solo in parte, con l'attenzione eseguita fuori dal grafo. Si noti, infine,
che il meccanismo è indipendente dalla fusione: il grafo riduce il costo dei
lanci, la fusione il traffico di memoria.

`````

Ora che è chiaro che cosa la GPU esegue e come lo si scrive, resta da
esaminare il kernel più importante di tutti, il prodotto fra matrici, a cui è
dedicata la {doc}`sezione sul GEMM <gemm-e-tensor-core>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il rilevatore del censimento, il soldato con il numero sulla divisa e il
  lavoratore alla scrivania sono lo stesso oggetto, un thread; la dispensa
  e il magazzino sono la memoria grande della scheda.
- Un kernel è il piccolo programma che la GPU esegue. Non descrive il lavoro
  intero, ma quello di un solo esecutore su una piccola parte dei dati, e la
  GPU lo fa eseguire identico a un'intera folla di esecutori.
- La riga più importante di un kernel è quella in cui ogni esecutore ricava il
  proprio numero e capisce di quale parte dei dati occuparsi, come i soldati
  che consegnano i volantini ricavano il numero dalla divisa. Senza quella
  riga si accalcherebbero tutti sulla stessa cassetta.
- Triton {cite}`tillet2019triton`, che dal 2021 si scrive dentro Python, dà
  l'ordine a una squadra invece che al singolo esecutore. È anche il
  linguaggio in cui PyTorch, quando gli si chiede di ottimizzare, scrive i
  propri kernel per la GPU.
- Ogni volta che si lancia un kernel si paga una telefonata, cioè un costo
  fisso, uguale per un ordine grande e per uno minuscolo. A ogni telefonata,
  inoltre, i dati fanno un viaggio di andata e ritorno dalla memoria.
- Fondere più operazioni in un kernel solo vuol dire fare una telefonata al
  posto di tre e un viaggio al posto di tre, e impiegare molto meno tempo. Si
  guadagna però solo dove il trasporto pesa più del calcolo: se su ogni numero
  ci fosse molto da calcolare, fondere non cambierebbe niente. La fusione è la
  parte principale del lavoro che svolge la riga `torch.compile` vista nella
  sezione {doc}`«Prestazioni e scala» </PyTorch/prestazioni>`.
- Le telefonate che la fusione lascia si eliminano con l'ordine ricorrente,
  «il solito»: si registra una volta la lista dei lanci e la si fa ripartire
  con una chiamata sola. Funziona solo per liste sempre uguali, e per questo
  si registra in poche dimensioni diverse; toglie le telefonate, ma non i
  viaggi.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un kernel è il programma che la GPU esegue: descrive che cosa fa *un*
  thread su una porzione dei dati, e la GPU lo replica su un'intera griglia di
  thread (stile SPMD/SIMT). Ogni thread calcola il proprio indice globale
  $i = \text{blockIdx} \cdot \text{blockDim} + \text{threadIdx}$ per scegliere
  il dato su cui lavorare, e la guardia $i < n$ ferma i thread in eccesso
  dell'ultimo blocco {cite}`nickolls2008scalable`. In CUDA il kernel è una
  funzione `__global__`, lanciata con `<<<blocchi, thread>>>`.
- Triton {cite}`tillet2019triton`, che dal 2021 si scrive in Python, permette
  di ragionare per *tessere* di dati invece che per singoli thread: è il
  linguaggio in cui `torch.compile` (attraverso TorchInductor) genera i suoi
  kernel fusi per GPU, mentre per CPU Inductor genera codice C++.
- Ogni lancio di kernel ha un costo fisso, e ogni operazione elemento per
  elemento rilegge e riscrive l'intero array: una catena di operazioni diventa
  quindi tanti kernel e altrettanti passaggi in memoria (*memory-bound*).
- La kernel fusion unisce più operazioni in un kernel solo (una lettura,
  una scrittura): alza l'intensità aritmetica e sposta l'operazione verso il
  tetto di calcolo del roofline.
- In eager ogni operazione è un kernel a sé (cuBLAS/cuDNN per matmul e
  convoluzioni, kernel CUDA propri di PyTorch per il resto, softmax e
  normalizzazioni comprese); con `torch.compile` le catene di operazioni
  elemento per elemento vengono fuse in kernel Triton, riducendo lanci e
  traffico di memoria.
- Le riduzioni (somme, massimi) si eseguono prima in sequenza dentro ogni
  thread e poi ad albero, in un numero logaritmico di passi: dentro il warp
  con gli scambi fra registri, fra i warp attraverso la shared memory. Poiché
  la somma in virgola mobile non è associativa, l'ordine in cui l'albero
  combina i valori cambia l'ultima cifra.
- Un carico è launch-bound quando la CPU impiega più tempo a preparare i
  lanci di quanto la GPU ne impieghi a eseguirli. È il caso della generazione
  autoregressiva con batch piccolo: su un modello da un miliardo di parametri
  i lanci costano almeno quanto la lettura dei pesi, su uno da otto miliardi
  no. Un CUDA Graph cattura la sequenza di kernel una volta e la riesegue con
  un lancio solo, a forme, indirizzi e flusso di controllo fissati.
  `mode="reduce-overhead"` registra un grafo per ogni forma nuova; i motori di
  serving catturano una serie di dimensioni del batch e riempiono i posti
  vuoti.
```
`````
