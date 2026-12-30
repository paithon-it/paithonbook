---
titolo_ricerca: "Reti profonde: inizializzazione, dropout, Adam"
descrizione: "Come si addestra bene una rete profonda: gradiente che svanisce,
  inizializzazione, batch normalization, dropout, label smoothing, ottimizzatori
  e grokking."
---
# Far funzionare le reti profonde

Per molto tempo le reti con molti strati sono rimaste più un'idea che una
tecnica di uso pratico. Negli anni Novanta e nei primi anni Duemila aggiungere
strati a una rete spesso ne *peggiorava* il comportamento: la loss, cioè il
numero che misura quanto la rete sbaglia, smetteva di scendere, e
l'addestramento si arrestava dopo poche passate sui dati. La causa non era
soltanto la scarsa potenza di calcolo: mancavano gli accorgimenti che rendono
stabile l'apprendimento quando la rete è profonda.

Questi accorgimenti sono arrivati fra il 2010 e il 2015, e sono pochi:
inizializzazioni dei pesi più accurate, la *batch normalization*
{cite}`ioffe2015batch`, il *dropout* {cite}`srivastava2014dropout` e gli
ottimizzatori adattivi come Adam {cite}`kingma2015adam`. Messi insieme, hanno
trasformato le reti profonde, fino ad allora una promessa fragile, in uno
strumento affidabile.

Gli accorgimenti non risolvono tutti lo stesso problema. Alcuni servono a far
arrivare dall'uscita fino ai primi strati un gradiente ancora utilizzabile: ne
fanno parte l'inizializzazione, la scelta della funzione di attivazione e la
batch normalization. Altri stabiliscono come spostare i pesi una volta
calcolato il gradiente: sono gli ottimizzatori e la regola con cui varia la
lunghezza del passo. Altri ancora impediscono alla rete di imparare troppo bene
gli esempi su cui si addestra: il dropout, il weight decay e il bersaglio
ammorbidito. Li esaminiamo uno alla volta, presentando per ciascuno prima il
problema e poi i rimedi. In chiusura descriviamo il grokking, un fenomeno che
mostra che cosa può accadere quando l'addestramento prosegue ben oltre il punto
in cui sembra concluso.

## Quando il gradiente svanisce (o esplode)

Una rete impara per correzioni successive: produce una risposta, riceve la
misura di quanto ha sbagliato e modifica i propri pesi. La correzione è data
dal gradiente della loss, $\nabla_\theta\mathcal{L}$, che ha una componente
per ogni peso: ciascuna componente dice di quanto aumenta la loss quando quel
peso aumenta di poco. Ogni peso si sposta quindi nel verso opposto, con un
passo proporzionale al learning rate $\eta$. Il gradiente si calcola con la
retropropagazione (*backpropagation*), che parte dall'uscita della rete e
risale verso l'ingresso, uno strato alla volta.

A ogni strato che attraversa all'indietro, il gradiente viene moltiplicato per
i pesi dello strato e per le derivate delle funzioni di attivazione. La
derivata dell'attivazione dice di quanto cambia l'uscita di un neurone quando
il suo ingresso varia di poco. Nei tratti in cui la funzione è quasi piatta la
derivata è piccola, perché lì una variazione dell'ingresso non cambia quasi
l'uscita. [Il problema nasce quando si moltiplica il gradiente molte volte per
numeri piccoli]{.pt-matita}.

```{figure} ../figures/gradiente-svanisce.svg
:name: fig-gradiente-svanisce
:alt: "Animazione: due file di barre, sigmoide e ReLU. Risalendo dall'uscita verso l'ingresso le barre della sigmoide si accorciano di un fattore quattro per strato, quelle della ReLU restano intere."
:width: 90%

La frazione del gradiente che sopravvive al passaggio attraverso ciascuno
strato, con due funzioni di attivazione diverse. La sigmoide è la curva a S che
comprime qualunque numero nell'intervallo fra 0 e 1; la ReLU lascia passare
invariati i numeri positivi e azzera quelli negativi. Con la sigmoide ogni
strato moltiplica il gradiente per un numero che non supera mai $0{,}25$, cioè
lo divide almeno per quattro: dal sesto strato al primo i passaggi sono
cinque, e del gradiente di partenza resta meno di un millesimo
($0{,}25^5 = 0{,}00098$, l'ultima barra). Con la ReLU quel numero vale $1$
dove il neurone è acceso, cioè dove il suo ingresso è positivo, e il prodotto
non si riduce. *(Le barre sono disegnate in scala logaritmica: la lunghezza
aumenta di un tratto uguale ogni volta che il valore si moltiplica per dieci, e
il disegno copre quattro di questi tratti. In scala lineare le ultime barre non
si vedrebbero.)*
```

I numeri della {numref}`fig-gradiente-svanisce` rappresentano il caso più
favorevole per la sigmoide. Il valore $0{,}25$ è infatti il massimo della sua
derivata, e la derivata lo raggiunge in un solo punto, quello in cui l'ingresso
del neurone vale zero. Altrove la derivata è più piccola, e lontano da zero
molto più piccola, quindi il gradiente diminuisce ancora più in fretta.

Adottare la ReLU, però, non basta, perché le derivate sono soltanto uno dei
fattori. L'altro sono i pesi dello strato, che all'inizio non sono ancora stati
corretti dall'addestramento. Per questo diventa decisiva un'altra scelta: la
scala dei pesi prima del primo passo.

`````{tab} Elementare

Prendi un foglio scritto a matita e fotocopialo. Poi fotocopia la fotocopia, e
poi la copia di quella. A ogni copia il grigio della scrittura sbiadisce. Se a
ogni passaggio ne resta un decimo, dopo dieci copie del testo originale resta
un decimo di miliardesimo: il foglio è bianco.

Lo stesso accade al gradiente, il segnale di correzione che deve tornare
dall'uscita della rete fino ai primi strati: attraversando molti strati si
indebolisce fino a sparire. Gli strati vicini all'ingresso, allora, non
ricevono quasi nessuna indicazione su come cambiare, e di fatto smettono di
imparare. Può succedere anche il contrario: se ogni passaggio *ingrandisce* il
segnale invece di sbiadirlo, dopo poche copie il segnale esplode, cioè i suoi
numeri diventano enormi, e l'addestramento va fuori controllo.

Quanto grigio sopravvive a un passaggio dipende da com'è fatto il neurone che
il segnale attraversa, e il primo rimedio è cambiare il neurone. La curva a S
non restituisce mai più di un quarto del grigio, nemmeno nel suo punto
migliore, e dopo cinque passaggi ne resta già meno di un millesimo. La ReLU,
che lascia passare i numeri positivi così come sono, lo restituisce tutto dove
il neurone è acceso, e lì il grigio non sbiadisce. Contro il difetto opposto si
fissa un limite massimo: il segnale che lo supera viene riportato al limite
prima di proseguire.

`````

`````{tab} Superiore

Il gradiente rispetto ai pesi di uno strato lontano dall'uscita è un prodotto
di molti fattori. Chiamiamo $\mathbf{z}_k$ gli ingressi dei neuroni dello
strato $k$ prima dell'attivazione, e $\boldsymbol{\delta}_k =
\partial\mathcal{L}/\partial \mathbf{z}_k$ il gradiente della loss rispetto a
quegli ingressi. La retropropagazione è la ricorsione
$\boldsymbol{\delta}_{k-1} =
\operatorname{diag}\!\big(g'(\mathbf{z}_{k-1})\big)\,\mathbf{W}_k^\top
\boldsymbol{\delta}_k$, e svolgendola dalla cima fino allo strato $\ell$ in una
rete di $L$ strati si ottiene

$$
\boldsymbol{\delta}_\ell = \left[\;\prod_{k=\ell+1}^{L}
\operatorname{diag}\!\big(g'(\mathbf{z}_{k-1})\big)\,
\mathbf{W}_k^\top \right] \boldsymbol{\delta}_L ,
$$

dove $\mathbf{W}_k$ è la matrice dei pesi dello strato $k$ e
$g'(\mathbf{z}_{k-1})$ è la derivata della funzione di attivazione $g$,
calcolata negli ingressi dello strato precedente. La lettera $g$ è quella usata
nel {doc}`capitolo sulle reti neurali </RetiNeurali/overview>`; la sigmoide,
che è un caso particolare di questa funzione, non riceve un simbolo a sé e
si chiama sempre per nome. Il prodotto è
ordinato: i fattori si scrivono da sinistra a destra per $k$ crescente e non si
possono scambiare, perché il prodotto di matrici non è commutativo.

Poiché la norma di un prodotto non supera il prodotto delle norme, se le norme
spettrali dei fattori restano tutte sotto una stessa costante $\lambda<1$, il
prodotto tende a $0$ esponenzialmente nel numero degli strati attraversati. È
il fenomeno del gradiente che svanisce (**vanishing gradient**), e la
condizione appena enunciata è sufficiente a produrlo. Perché il gradiente
diverga (**exploding gradient**) è invece necessario che qualche norma superi
$1$, ma non è sufficiente, perché conta anche il modo in cui i fattori si
allineano {cite}`pascanu2013difficulty`.

La sigmoide aggrava il primo caso: la sua derivata non supera $0{,}25$ in
nessun punto, quindi il solo fattore dovuto all'attivazione riduce il gradiente
di almeno quattro volte a ogni strato. I rimedi sono complementari. Contro lo
svanimento si usano attivazioni non saturanti come la ReLU ($g'=1$ per ingressi
positivi). Contro l'esplosione si usa il **gradient clipping**: quando la norma
del gradiente supera una soglia fissata, il clipping lo riscala fino a quella
soglia, e ne cambia la lunghezza ma non la direzione
{cite}`pascanu2013difficulty` (in PyTorch `torch.nn.utils.clip_grad_norm_`).
Infine occorre scegliere con cura la scala iniziale dei pesi.

`````

## Partire col piede giusto: l'inizializzazione

Il gradiente svanisce o esplode a seconda dei fattori per cui viene
moltiplicato, e i pesi sono fra questi fattori: per questo il punto di partenza
è importante, e lo è tanto di più quanto più la rete è profonda. La sezione
{doc}`«Prestazioni e scala» </PyTorch/prestazioni>` ha già nominato le due
inizializzazioni classiche con cui si sceglie la scala iniziale dei pesi,
Xavier e He, e ha osservato che il default di PyTorch non usa nessuna delle
due.

Parlando della scala dei pesi si usa spesso la parola «attivazione», che indica
due cose diverse: la *funzione* che ogni neurone applica al suo risultato (la
ReLU, la sigmoide) e i *numeri* che escono da uno strato dopo l'applicazione di
quella funzione. Nell'espressione «la derivata dell'attivazione» la parola
indica la funzione; in «normalizzare le attivazioni» indica i numeri.

```{figure} ../figures/inizializzazione-pesi.svg
:name: fig-inizializzazione
:alt: "Grafico della varianza del segnale strato dopo strato, con tre curve. Con pesi iniziali troppo grandi la varianza cresce di strato in strato ed esplode; con pesi troppo piccoli collassa verso lo zero; con la scala calibrata resta costante lungo tutta la profondità della rete."
:width: 92%

Tre inizializzazioni dei pesi, tre esiti diversi, prima di qualunque
addestramento. Sull'asse verticale c'è la varianza del segnale, cioè quanto
sono dispersi i numeri che escono da uno strato. Se la varianza è grande, i
valori sono ampi e lontani fra loro; se è vicina a zero, sono tutti addossati
e il segnale si è ormai spento. L'obiettivo è la curva piatta, perché
l'ampiezza del segnale deve attraversare la rete senza crescere né spegnersi, e
la si ottiene con la scala calibrata sull'attivazione: Xavier per la tanh e He
per la ReLU.
```

Le tre curve della {numref}`fig-inizializzazione` si separano *prima* del primo
aggiornamento dei pesi, ed è questo che fa dell'inizializzazione un problema a
sé. Con la scala sbagliata, infatti, [in una rete profonda il gradiente è già
svanito o esploso al primo passo, prima che l'addestramento possa correggere
qualcosa]{.pt-matita}.

`````{tab} Elementare

In una fila di stanze, ogni stanza ospita cento persone. Ciascuna ripete ad
alta voce la frase che ha sentito dalla stanza precedente, e dall'ultima stanza
torna indietro un grido: giusto, oppure sbagliato. Il volume deve restare
costante lungo la fila: se ogni stanza lo alza un poco, in fondo si urla; se
ogni stanza lo abbassa un poco, in fondo c'è silenzio. Quel volume corrisponde
a quanto i numeri di uno strato sono ampi e dispersi, e si chiama varianza.

Chi ascolta cento voci e le ripete tutte insieme ne fa uscire cento
sovrapposte, e cento voci hanno cento volte il volume di una. Perché dalla sua
bocca esca il volume di una voce sola, ogni voce gli deve arrivare ridotta a un
centesimo. La regola è quindi dare in partenza a ogni voce un volume pari a uno
diviso il numero delle voci che arrivano.

Da questa regola nascono le due inizializzazioni più usate. Glorot (o Xavier,
dal nome di battesimo dell'autore) osserva che nella fila il segnale viaggia in
due versi: il messaggio scende, il grido di correzione risale. Se si tiene
costante il volume all'andata, lo si sbaglia al ritorno, e per questo Glorot
divide per la media fra il numero delle voci che una persona ascolta e quello
delle persone a cui parla. La regola vale nelle stanze in cui tutte le voci
ripartono, nessuna esclusa, ed è il caso della *tanh*, la curva a S della
sigmoide spostata fra $-1$ e $+1$.

Kaiming He considera invece stanze in cui metà delle voci non riparte, come
accade con la ReLU, che zittisce tutto ciò che sta sotto zero. Delle cento voci
ne ripartono cinquanta, quindi chi parla si regola su cinquanta e comincia con
il doppio del volume. La regola di He non tiene conto di quante persone lo
ascoltano.

Uno strato creato in PyTorch senza specificare l'inizializzazione non segue
nessuna delle due regole. Con la regola predefinita di PyTorch la stanza parte
con un volume sei volte più basso di quello di He: nessuno è muto, ma tutti
parlano piano. Il bias, il numero fisso che ogni neurone aggiunge al segnale
che riceve, all'inizio dovrebbe valere zero, perché non c'è ancora nessuna
ragione di preferire un verso; PyTorch invece lo estrae a caso, come i pesi.

La differenza si sente presto, e cresce con la lunghezza della fila. Con
cinque stanze, ad esempio, il grido che torna alla prima stanza con i pesi di
PyTorch è già mille volte più debole che con i pesi di He. Con quaranta stanze
il grido, con i pesi di He, non si è indebolito: vale ancora quasi mezzo, come
con cinque stanze. Con i pesi di PyTorch, invece, il suo valore comincia con
diciassette zeri dopo la virgola, cioè è decine di milioni di miliardi di volte
più debole. Con sessanta stanze gli zeri dopo la virgola
diventano venticinque, e il grido non lo sentirebbe più nessuno.

Se qualcosa arriva ancora, il merito è anche del brusio dei bias estratti a
caso, che ogni stanza aggiunge comunque, anche quando non sente niente: è
l'unica cosa che tiene vivo il messaggio mentre i pesi lo spengono. Per questo
il volume di partenza lo deve scegliere chi costruisce la rete, prima che la
rete faccia un solo passo.

`````

`````{tab} Superiore

Vogliamo che la varianza delle attivazioni (e dei gradienti) si conservi da uno
strato all'altro. Il calcolo occupa due righe e richiede tre ipotesi: pesi
indipendenti, a media nulla e indipendenti dagli ingressi; pre-attivazioni
simmetriche attorno a zero; bias nulli. Per la pre-attivazione di un'unità,
$z = \sum_{j=1}^{n_{\text{in}}} w_j h_j$, l'indipendenza dà

$$
\operatorname{Var}(z) = n_{\text{in}}\,\operatorname{Var}(w)\,\mathbb{E}[h^2].
$$

In particolare, con la ReLU e con la pre-attivazione dello strato precedente,
$z'$, simmetrica attorno a zero, si ha
$\mathbb{E}[h^2] = \mathbb{E}[\max(0,z')^2] = \tfrac{1}{2}\operatorname{Var}(z')$;
la varianza resta quindi costante di strato in strato se e solo se
$n_{\text{in}}\operatorname{Var}(w)/2 = 1$. Con un'attivazione che vicino a
zero coincide con l'identità, come la tanh, il fattore $\tfrac{1}{2}$ scompare
e la condizione diventa $n_{\text{in}}\operatorname{Var}(w) = 1$. La stessa
richiesta imposta ai gradienti, che all'indietro attraversano la matrice
trasposta, dà invece $n_{\text{out}}\operatorname{Var}(w) = 1$.
L'inizializzazione di Glorot {cite}`glorot2010understanding` prende la media
fra le due condizioni e campiona i pesi con varianza

$$
\operatorname{Var}(w) = \frac{2}{n_{\text{in}} + n_{\text{out}}},
$$

adatta ad attivazioni simmetriche attorno a zero (tanh). Per la ReLU, che
azzera metà degli ingressi, He {cite}`he2015delving` raddoppia la varianza, e
quindi moltiplica la deviazione standard per $\sqrt{2}$, usando il solo
fan-in:

$$
\operatorname{Var}(w) = \frac{2}{n_{\text{in}}}.
$$

In entrambi i casi $w$ si estrae da una normale (o da una uniforme con
supporto equivalente) e i bias si pongono a $0$. In pratica si usa
l'inizializzazione di He con la ReLU e le sue varianti, quella di Glorot con la
tanh. Con la sigmoide il calcolo non vale, perché la funzione non è simmetrica
attorno a zero (in zero vale $1/2$); Glorot e Bengio stessi la sconsigliano
nelle reti profonde inizializzate a caso, perché porta in saturazione gli
ultimi strati nascosti {cite}`glorot2010understanding`.

Nessuna delle due inizializzazioni è il comportamento predefinito di PyTorch,
anche se è facile crederlo. `nn.Linear` e `nn.Conv2d` inizializzano i pesi con
`kaiming_uniform_(a=math.sqrt(5))`, che, nonostante il nome, produce una
varianza

$$
\operatorname{Var}(w) = \frac{1}{3\,n_{\text{in}}},
$$

cioè un sesto di quella di He. Su `nn.Linear(100, 100)`, ad esempio, vale
$1/300 \approx 3{,}3\times10^{-3}$, contro i $2/100 = 2{,}00\times10^{-2}$ di
He. Inoltre i bias non sono nulli: PyTorch estrae anche questi da una uniforme
su $\pm 1/\sqrt{n_{\text{in}}}$, la stessa scala dei pesi.

Su una pila di blocchi `Linear(100, 100)` + ReLU la differenza si può misurare,
e cresce con la profondità. Perché la misura si possa ripetere, ne fissiamo il
protocollo: l'ingresso è una matrice $64\times100$ estratta da una normale
standard, la loss è l'errore quadratico medio dell'uscita rispetto a zero, e si
legge la norma del gradiente sui pesi del primo strato, prendendo la mediana su
cinque semi.

Con He e con Glorot i bias sono azzerati, come prescrivono le due
inizializzazioni; con il default restano come li inizializza PyTorch. La riga
`default, bias 0` li azzera anche nel caso del default, per misurare quanto
contino. La norma,
infine, si calcola in `float64`, per una ragione che diventa evidente a
sessanta blocchi.

```python
import statistics
import torch
from torch import nn

torch.set_num_threads(1)

def norma_primo_strato(ricetta, blocchi, seme):
    torch.manual_seed(seme)
    strati = []
    for _ in range(blocchi):
        lineare = nn.Linear(100, 100)
        if ricetta == "He":
            nn.init.kaiming_normal_(lineare.weight, nonlinearity="relu")
            nn.init.zeros_(lineare.bias)
        elif ricetta == "Glorot":
            nn.init.xavier_normal_(lineare.weight)
            nn.init.zeros_(lineare.bias)
        elif ricetta == "default, bias 0":
            nn.init.zeros_(lineare.bias)
        strati += [lineare, nn.ReLU()]
    rete = nn.Sequential(*strati)
    (rete(torch.randn(64, 100)) ** 2).mean().backward()
    # norma in float64: in float32 i quadrati di numeri cosi' piccoli si perdono
    return rete[0].weight.grad.double().norm().item()

for blocchi in (5, 10, 40, 60):
    for ricetta in ("He", "Glorot", "default", "default, bias 0"):
        norme = [norma_primo_strato(ricetta, blocchi, s) for s in range(5)]
        mediana = statistics.median(norme)
        print(f"{blocchi:2d} blocchi, {ricetta:<15} mediana {mediana:.1e}"
              f"   (da {min(norme):.1e} a {max(norme):.1e})")
```

```text
 5 blocchi, He              mediana 4.6e-01   (da 4.3e-01 a 6.7e-01)
 5 blocchi, Glorot          mediana 2.0e-02   (da 1.9e-02 a 3.0e-02)
 5 blocchi, default         mediana 4.2e-04   (da 3.3e-04 a 4.6e-04)
 5 blocchi, default, bias 0 mediana 1.9e-04   (da 1.5e-04 a 2.0e-04)
10 blocchi, He              mediana 5.4e-01   (da 4.5e-01 a 7.8e-01)
10 blocchi, Glorot          mediana 7.5e-04   (da 6.2e-04 a 1.1e-03)
10 blocchi, default         mediana 3.7e-06   (da 3.0e-06 a 5.8e-06)
10 blocchi, default, bias 0 mediana 3.2e-08   (da 2.4e-08 a 3.6e-08)
40 blocchi, He              mediana 4.7e-01   (da 8.2e-02 a 9.7e-01)
40 blocchi, Glorot          mediana 6.1e-13   (da 1.1e-13 a 1.3e-12)
40 blocchi, default         mediana 9.6e-18   (da 2.2e-18 a 1.5e-17)
40 blocchi, default, bias 0 mediana 1.0e-31   (da 1.3e-32 a 3.4e-31)
60 blocchi, He              mediana 1.7e-01   (da 4.6e-02 a 1.2e+00)
60 blocchi, Glorot          mediana 2.1e-19   (da 5.7e-20 a 1.4e-18)
60 blocchi, default         mediana 9.4e-26   (da 2.2e-26 a 1.7e-25)
60 blocchi, default, bias 0 mediana 0.0e+00   (da 0.0e+00 a 0.0e+00)
```

A quaranta blocchi la mediana vale $4{,}7\times10^{-1}$ con l'inizializzazione
di He, $6{,}1\times10^{-13}$ con quella di Glorot e $9{,}6\times10^{-18}$ con
il default di PyTorch: fra la prima e l'ultima ci sono più di sedici ordini di
grandezza, e l'addestramento non è ancora cominciato. La dispersione fra i semi
è ampia (con He il valore del singolo seme va da $8{,}2\times10^{-2}$ a
$9{,}7\times10^{-1}$), ma resta molto inferiore alla differenza fra le tre
inizializzazioni.

La differenza è presente già con pochi strati. A cinque blocchi, con il
default, il gradiente arriva al primo strato mille volte più piccolo che con He
($4{,}2\times10^{-4}$ contro $4{,}6\times10^{-1}$); a dieci blocchi, più di
centomila volte più piccolo ($3{,}7\times10^{-6}$ contro
$5{,}4\times10^{-1}$). Con la discesa del gradiente semplice, che non riscala
il gradiente, l'aggiornamento del primo strato rallenta dello stesso fattore.

Anche i bias del default contano: azzerandoli, a quaranta blocchi la norma
scende da $9{,}6\times10^{-18}$ a $1{,}0\times10^{-31}$. Sono i bias a
mantenere l'uscita lontana da zero mentre i pesi la riducono, ed è dall'uscita
che riparte il gradiente.

A sessanta blocchi il default scende a $9{,}4\times10^{-26}$, un numero che il
formato `float32` sa ancora rappresentare (il più piccolo valore normale è
circa $10^{-38}$). La norma calcolata in `float32`, però, lo perde, perché
eleva al quadrato le componenti, che sono dell'ordine di $10^{-27}$. Il
risultato, $10^{-54}$, è al di sotto anche del più piccolo numero che
`float32` sappia rappresentare (circa $1{,}4\times10^{-45}$): la somma dei
quadrati vale zero, e la norma pure, anche se il gradiente non è nullo. Per
questo la norma si calcola in `float64`.

Lo zero della riga `default, bias 0` a sessanta blocchi, invece, è uno zero
vero. Senza il contributo dei bias l'uscita della rete è dell'ordine di
$10^{-23}$, il gradiente che riparte dall'uscita è ancora più piccolo, e il
loro prodotto, cioè il gradiente sui pesi, scende sotto il minimo
rappresentabile già durante il calcolo.

Le librerie stesse mostrano che il problema è noto. La ResNet di
`torchvision`, ad esempio, non usa il default e reinizializza ogni convoluzione
con `nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")`.

`````

## Normalizzare mentre si impara: la batch normalization

Una buona inizializzazione fissa la scala giusta all'inizio, ma dopo qualche
aggiornamento dei pesi la scala delle attivazioni di ogni strato cambia di
nuovo. La **batch normalization** {cite}`ioffe2015batch` normalizza le
attivazioni di ogni strato con la media e la varianza calcolate sul gruppo di
esempi che si sta elaborando, e permette di addestrare reti profonde con un
passo più lungo e con meno cura nell'inizializzazione.

```{figure} ../figures/batch-normalization-2015.svg
:name: fig-batch-norm
:alt: "Tre riquadri affiancati. Nel primo, tre distribuzioni delle attivazioni provenienti da batch diversi, spostate l'una rispetto all'altra e di larghezza diversa. Una freccia marcata BN porta al secondo riquadro, dove resta una sola curva centrata sullo zero, di media zero e varianza uno: le tre sono diventate indistinguibili. Una seconda freccia, marcata gamma e beta, porta al terzo riquadro, dove la curva è di nuovo spostata e di ampiezza diversa, stavolta come decide la rete."
:width: 96%

La normalizzazione porta tre distribuzioni diverse a una sola. Una
distribuzione si disegna come una curva che è alta dove i numeri si addensano,
bassa dove sono rari, e che sta più a destra o più a sinistra a seconda di dove
si trova la maggior parte dei valori. Nel riquadro centrale le tre curve, che
differivano solo per posizione e larghezza, coincidono, perché la
normalizzazione fissa la media e la varianza, ma non la forma; per questo se ne
disegna una sola. Il terzo riquadro mostra l'ultima fase dell'operazione: due
parametri, $\gamma$ (gamma) e $\beta$ (beta), restituiscono alla rete la
libertà che la normalizzazione le ha appena tolto, il primo allargando o
restringendo i numeri, il secondo spostandoli tutti in su o in giù.
```

L'ultimo riquadro della {numref}`fig-batch-norm` mostra la parte
dell'operazione che spesso si trascura, ma che è importante. Normalizzare senza
riscalare, infatti, imporrebbe a ogni strato un'ampiezza decisa da chi progetta
la rete. La rete, invece, impara i parametri $\gamma$ e $\beta$ come tutti gli
altri, e con essi può riallargare e spostare il risultato quando le è utile,
anziché subire una scala scelta in anticipo.

`````{tab} Elementare

Le reti non si addestrano un esempio alla volta. Si prende un piccolo gruppo di
esempi, di solito da qualche decina a qualche centinaio, si misura quanto la
rete sbaglia su tutti insieme e si fa un'unica correzione. Quel gruppo si
chiama mini-batch (o batch, per brevità), ed è l'unità con cui procede
l'addestramento.

A ogni strato la batch normalization prende i numeri che ne escono, li sposta
perché abbiano media zero e li riscala perché abbiano ampiezza uno. La media e
l'ampiezza le misura sul mini-batch corrente.

Ad esempio, se i numeri sono tre, 2, 4 e 6, la media è 4, e sottraendola
restano $-2$, 0 e 2. L'ampiezza è la deviazione standard, cioè la radice della
media dei quadrati di questi scarti, e vale $\sqrt{8/3}$, circa 1,63. Divisi per
questo valore, i tre numeri diventano circa $-1{,}22$, 0 e $1{,}22$.

In questo modo i numeri tornano alla stessa scala a ogni passo, e nessuno
strato deve adattarsi a ingressi la cui scala cambia di continuo. In pratica la
batch normalization accelera molto l'addestramento e permette passi di
correzione più ampi. Ha anche un lieve effetto di regolarizzazione, cioè frena
la tendenza della rete a imparare a memoria: ogni mini-batch ha una media e
un'ampiezza un po’ diverse da quelle del precedente, e questa variabilità
funziona come un rumore utile.

Quando l'addestramento è finito e la rete comincia a essere usata, però, il
mini-batch non c'è più: le domande arrivano una alla volta, e una media
calcolata su un solo esempio non ha senso. Per questo, durante l'addestramento,
la rete conserva una media e un'ampiezza che aggiorna a ogni passo, dando un
peso piccolo al mini-batch appena visto e un peso grande a tutti quelli
precedenti. Quando la rete viene usata, normalizza con questi valori, sempre gli
stessi, e la risposta a una domanda non dipende più dagli altri esempi che le
capitano accanto.

`````

`````{tab} Superiore

Sul mini-batch $\mathcal{B}$ si calcolano la media $\mu_{\mathcal{B}}$ e la
varianza $\sigma_{\mathcal{B}}^2$; quindi si normalizza e si riscala con due
parametri appresi, $\gamma$ (scala) e $\beta$ (traslazione, *shift*):

$$
\hat{x} = \frac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}},
\qquad
y = \gamma\,\hat{x} + \beta.
$$

Il termine $\epsilon$ evita la divisione per zero.

L'insieme su cui si calcolano queste statistiche dipende dal tipo di dato, e
determina quanti parametri ha lo strato. In una rete densa si ha una coppia
$(\gamma,\beta)$ per ogni unità. In una rete convoluzionale, invece, non
avrebbe senso trattare i pixel come feature distinte, perché la mappa è
prodotta dallo stesso filtro in ogni punto. Media e varianza si calcolano
quindi per canale, su tutte le posizioni e su tutti gli esempi del batch
insieme (gli assi $(N,H,W)$), e la coppia $(\gamma,\beta)$ è una per canale.
Per questo `nn.BatchNorm2d(16)` ha $32$ parametri appresi e non $2\,C\,H\,W$:
sedici $\gamma$ e sedici $\beta$, indipendentemente dalla risoluzione delle
mappe.

Si afferma spesso che $\gamma$ e $\beta$ possano annullare la normalizzazione e
restituire l'identità, ma l'affermazione è vera solo in parte. In inferenza,
con le statistiche fisse, è vera: con $\gamma=\sqrt{\sigma^2+ \epsilon}$ e
$\beta=\mu$ lo strato coincide con l'identità. Sui singoli batch
dell'addestramento, invece, è falsa, perché $(\gamma,\beta)$ sono due costanti
apprese, mentre $(\mu_{\mathcal{B}},\sigma_{\mathcal{B}})$ cambiano a ogni
batch, e nessuna coppia di costanti può annullare una normalizzazione che
varia.

In inferenza, infatti, le statistiche del batch non si usano. Al loro posto si
usa una **media mobile esponenziale** aggiornata durante l'addestramento,
$\hat{\mu} \leftarrow (1-m)\,\hat{\mu} + m\,\mu_{\mathcal{B}}$, e non la media
di tutti i valori osservati. Il parametro `momentum` di `nn.BatchNorm2d`
(default $0{,}1$) è il peso del dato nuovo, cioè il contrario del $\beta_1$ di
Adam (l'ottimizzatore descritto più avanti), dove $0{,}9$ è il peso dei valori
passati.

Quale delle due statistiche si usi dipende dallo stato del modulo. Dopo
`model.train()` lo strato normalizza con
$(\mu_{\mathcal{B}}, \sigma^2_{\mathcal{B}})$ e aggiorna le medie mobili; dopo
`model.eval()` usa le medie mobili e non le modifica più. Dimenticare `eval()`
in valutazione è un errore frequente con questo strato, e fa dipendere la
predizione di un esempio dagli altri esempi del batch.

In addestramento PyTorch normalizza con la varianza distorta, cioè divisa per
il numero di valori che entrano nella stima ($|\mathcal{B}|$ in una rete densa,
$N\,H\,W$ per canale in una convoluzionale), e aggiorna la media mobile con la
varianza corretta, divisa per quel numero meno uno. Inoltre il gradiente
attraversa anche $\mu_{\mathcal{B}}$ e $\sigma_{\mathcal{B}}$, che dipendono da
tutti gli esempi del batch, quindi il gradiente che riceve ciascun esempio
dipende dagli altri. Con batch di pochi esempi le stime sono così rumorose che
lo strato peggiora l'addestramento; per questo in altre architetture si
normalizza sul singolo esempio, come fa la layer normalization dei Transformer.

`````

Che cosa faccia la batch normalization è chiaro: sottrae la media, divide per
la deviazione standard e lascia alla rete due parametri, $\gamma$ e $\beta$,
con cui ripristinare scala e posizione. [Perché funzioni così bene, invece,
nessuno lo sa ancora con certezza]{.pt-matita}.

Ioffe e Szegedy la introdussero per ridurre l’**internal covariate shift**,
cioè la variazione della distribuzione degli ingressi di uno strato che si
produce mentre gli strati precedenti si aggiornano. Santurkar e colleghi
{cite}`santurkar2018batchnorm` hanno però mostrato che la riduzione di questo
spostamento non spiega il beneficio. Se infatti si aggiunge di proposito un
rumore *dopo* la normalizzazione, con media e varianza che cambiano a ogni
passo, la distribuzione si sposta più di prima, eppure l'addestramento resta
rapido quasi quanto con la batch normalization senza rumore. La spiegazione che
hanno proposto, cioè che la superficie della loss diventi più liscia e quindi
più facile da percorrere, è a sua volta un'ipotesi.

Questa incertezza invita a diffidare delle spiegazioni troppo semplici, ma non
a rinunciare alla tecnica: nel deep learning capita spesso che un metodo sia
affidabilissimo nella pratica e ancora privo di una teoria che lo spieghi.

## Spegnere neuroni a caso: il dropout

La batch normalization frena un po’ la tendenza a imparare a memoria, ma solo
come effetto collaterale. Il dropout, invece, nasce con questo scopo, ed è uno
dei modi più semplici per combattere l’*overfitting*, cioè la situazione in cui
la rete impara a memoria gli esempi che le sono stati mostrati e sbaglia su
quelli nuovi.

```{figure} ../figures/dropout.svg
:name: fig-dropout
:alt: "Animazione: una rete con due strati nascosti; a ogni mini-batch si spegne un sottoinsieme diverso dei neuroni nascosti, estratto a caso e in media grande la metà, insieme alle sue connessioni, mentre input e output restano sempre attivi."
:width: 90%

Quattro mini-batch consecutivi con $p = 0{,}5$: a ogni mini-batch si addestra
una rete diversa. Ogni neurone nascosto decide se spegnersi lanciando una
moneta, indipendentemente dagli altri, e per questo il numero dei neuroni
spenti cambia da un passo all'altro. I neuroni di input e di output non si
spengono mai.
```

`````{tab} Elementare

Durante l'addestramento, a ogni passo, si spegne a caso una parte dei neuroni.
La rete non può quindi affidarsi a un singolo neurone "specialista", perché
quel neurone potrebbe mancare al passo successivo, e deve distribuire ciò che
impara su molti neuroni. È come allenare ogni volta una squadra leggermente
diversa: il risultato è un modello più robusto, che generalizza meglio ai dati
nuovi. Quando poi la rete viene usata, cioè quando risponde alle domande invece
di allenarsi (questa fase si chiama *inferenza*), tutti i neuroni tornano
attivi.

Viene da chiedersi se a quel punto i numeri non raddoppino, dato che
raddoppiano i neuroni che li producono. Non succede, perché la differenza è già
stata compensata durante l'addestramento: quando metà dei neuroni è spenta, i
valori dei neuroni rimasti accesi vengono raddoppiati, e così la somma che esce
dallo strato ha fin da subito la grandezza giusta. Con la rete completa, quindi,
non c'è niente da correggere.

Il dropout e la batch normalization non funzionano bene insieme sullo stesso
strato, e la ragione sta nel modo in cui il dropout cambia i numeri. Durante
l'addestramento la batch normalization misura media e ampiezza su una rete a cui
manca ogni volta metà dei neuroni, e il continuo accendersi e spegnersi dei
neuroni, da solo, rende i numeri più dispersi.

Quando la rete viene usata, invece, i neuroni ci sono tutti e quella
variabilità sparisce: i numeri arrivano meno dispersi di quanto fossero durante
l'addestramento, mentre la media e l'ampiezza conservate dalla batch
normalization sono rimaste quelle misurate allora, più larghe. La rete risponde
quindi peggio di quanto farebbe con una sola tecnica, e per questo di solito se
ne sceglie una.

`````

`````{tab} Superiore

Sia $p$ la probabilità di spegnimento, secondo la convenzione di
`nn.Dropout(p)` in PyTorch. Alle attivazioni si applica una maschera binaria
$\mathbf{m} \sim \text{Bernoulli}(1-p)$:

$$
\tilde{\mathbf{h}} = \frac{1}{1-p}\,(\mathbf{m} \odot \mathbf{h}),
$$

dove $\odot$ è il prodotto elemento per elemento. Il fattore $1/(1-p)$
(**inverted dropout**) mantiene invariato il valore atteso di ciascuna
attivazione, e in inferenza si usa direttamente la rete completa, senza
riscalature. L'uscita della rete completa, tuttavia, non coincide con la media
dell'ensemble delle sotto-reti, perché il passaggio attraverso una
non-linearità non conserva il valore atteso. Ne è un'approssimazione, e
precisamente della media geometrica delle distribuzioni predette.
L'approssimazione è esatta solo per modelli privi di unità nascoste non
lineari; negli altri casi la giustificano soltanto i risultati empirici, che
però sono schiaccianti. I valori tipici sono
$p \in [0{,}2,\ 0{,}5]$.

Su un modello lineare con loss quadratica si può dimostrare in forma chiusa
perché il dropout regolarizzi. Con
$\tilde{\mathbf{x}} = (\mathbf{m}\odot\mathbf{x})/(1-p)$ ogni componente ha
media $x_j$ e varianza $x_j^2\,p/(1-p)$, e con maschere indipendenti si ottiene

$$
\mathbb{E}_{\mathbf{m}}\big[(y - \mathbf{w}^\top\tilde{\mathbf{x}})^2\big]
= (y - \mathbf{w}^\top\mathbf{x})^2 + \frac{p}{1-p}\sum_j w_j^2\,x_j^2 ,
$$

cioè, in media, la loss senza dropout più una penalità $L_2$ che agisce su ogni
peso in proporzione al quadrato del suo ingresso. Si tratta quindi di una
regolarizzazione che si adatta ai dati {cite}`srivastava2014dropout`.

La stessa varianza spiega perché il dropout non si combina bene con una batch
normalization posta dopo di esso sullo stesso strato. Per un'attivazione $h$ a
media nulla, $\tilde h$ ha varianza $\operatorname{Var}(h)/(1-p)$ in
addestramento e $\operatorname{Var}(h)$ in inferenza. Le statistiche che la
normalizzazione accumula in addestramento sovrastimano quindi la varianza di
inferenza di un fattore $1/(1-p)$ (il doppio, con $p = 0{,}5$). Secondo Li e
colleghi {cite}`li2019understanding` è questo spostamento della varianza
(**variance shift**) la causa dell'incompatibilità, e per questo sullo stesso
strato si sceglie spesso l'una o l'altro.

`````

Il dropout si descrive spesso come un *ensemble* implicito, cioè come un
insieme di molte reti che lavora al posto di una sola, e la ragione sta nel
numero delle reti possibili. I neuroni che si possono spegnere sono quelli
nascosti, cioè quelli degli strati intermedi, che non ricevono i dati e non
producono la risposta finale. Se i neuroni nascosti sono $n$, le combinazioni
possibili di neuroni accesi e spenti sono $2^n$: già con dieci neuroni le reti
diverse sono 1024, e con venti più di un milione. Ogni passo di addestramento ne
allena una, scelta a caso.

Queste reti, però, non hanno pesi propri, perché sono tutte ricavate dallo
stesso insieme di pesi: un peso aggiornato per la sotto-rete di un passo assume
il nuovo valore in tutte le sotto-reti che lo contengono. In altri termini, [le
sotto-reti non si allenano una alla volta, ma tutte insieme, un poco per
volta]{.pt-matita}.

## Bersagli meno netti: il label smoothing

Il dropout agisce sulla rete; il **label smoothing** («etichette lisciate»)
agisce invece sul bersaglio, cioè sulle risposte giuste con cui si corregge la
rete.

In classificazione l'etichetta di un esempio è un vettore *one-hot*, con un uno
sulla classe vera e zero sulle altre (gatto 1, lince 0, cane 0, camion 0, sedia
0). La rete risponde invece con una softmax, che trasforma i punteggi grezzi
dell'ultimo strato in probabilità. Le probabilità prodotte dalla softmax sono
tutte strettamente comprese fra zero e uno, quindi nessun valore finito dei
punteggi le porta a uno sulla classe vera e a zero sulle altre. Con il
bersaglio one-hot, di conseguenza, la loss non ha un minimo che dei punteggi
finiti possano raggiungere.

`````{tab} Elementare

Il professore di scienze propone un gioco alla classe. Mostra la foto di un
animale, e ogni studente, invece di scrivere una sola risposta, deve
distribuire dieci gettoni fra le cinque risposte dell'elenco: gatto, lince,
cane, camion, sedia. Più gettoni ci sono sulla risposta giusta, più punti si
ottengono.

I gettoni, però, non si posano a mano. Accanto a ogni risposta si scrive un
numero, e i gettoni si distribuiscono in base a quei numeri: la risposta con il
numero più alto riceve la parte più grande. È il funzionamento della softmax,
che trasforma i punteggi grezzi in percentuali. La sua regola ha una proprietà
che qui conta più di tutte: per quanto basso sia il numero scritto accanto a
una risposta, la sua parte diventa piccola ma non si annulla mai.
Non si può nemmeno lasciare una risposta senza numero: tutte e cinque ne hanno
uno.

Secondo il regolamento la risposta perfetta è dieci gettoni sul gatto e zero su
tutto il resto, ed è qui che nasce il problema, perché quello zero non si può
ottenere. Per dare zero gettoni al camion bisognerebbe scrivergli accanto un
numero più basso di qualunque altro numero, e un numero così non esiste. Si
può soltanto scrivere accanto al gatto un numero sempre più alto, e osservare
la briciola del camion che diventa più piccola senza sparire. Un numero più
alto, però, esiste sempre, e quindi chi prende alla lettera quel regolamento
non finisce mai.

Perché allora cambiare il regolamento? Le ragioni sono due, e il desiderio di
finire non è fra queste. La prima è che chi passa i turni ad alzare il numero
accanto a una risposta che conosce già non impara niente di nuovo: impara
soltanto a memoria quelle particolari foto. La seconda è che chi si assegna il
$99{,}99\%$ su ogni foglio non comunica più quanto è sicuro della risposta, e
il grado di sicurezza è ciò che serve per decidere se fidarsi della
risposta o far guardare la foto a una persona.

C'è poi un altro effetto: chi scrive numeri enormi fa fatica a cambiarli. La
correzione che il professore segna è la differenza fra la parte di gettoni
ottenuta e quella desiderata, cioè fra due percentuali. Per questo, quando il
numero del gatto supera già di dodici quello delle altre risposte (e la sua
parte è quasi il 100%), la correzione è così piccola che non lo sposta quasi
più.

`````

`````{tab} Superiore

Con $K$ classi, l'etichetta di un esempio è la distribuzione degenere
$q(k) = \delta_{k,y}$, che vale 1 sulla classe vera $y$ e 0 altrove, e la loss
è l'entropia incrociata

$$
H(q, p) = -\sum_{k=1}^{K} q(k) \log p(k) = -\log p(y),
\qquad p = \mathrm{softmax}(\mathbf{z}),
$$

dove $\mathbf{z} \in \mathbb{R}^K$ sono i logit dell'ultimo strato e $p(k)$ è
la probabilità che il modello assegna alla classe $k$ (questo $p$ è la
distribuzione predetta, e non ha niente a che vedere con la $p$ scalare del
dropout, che era la probabilità di spegnimento). Il minimo si raggiunge per
$p(y) = 1$, e nessun $\mathbf{z}$ finito lo realizza: per avvicinarvisi occorre
che $z_y - z_k \to \infty$ per ogni $k \ne y$.

Il gradiente rispetto ai logit vale $\partial H / \partial z_k = p(k) - q(k)$ e
resta diverso da zero per quanto a lungo prosegua l'addestramento, quindi i
logit continuano a crescere, e con essi i pesi che li producono. Ciò vale però
in un regime preciso, quello in cui la rete riesce a separare gli esempi di
addestramento. Se infatti gli stessi ingressi compaiono con etichette diverse,
il bersaglio che la rete vede in aggregato cade all'interno del simplesso, e il
distacco fra i logit converge da sé, senza bisogno di alcun ammorbidimento.

Quel gradiente è anche limitato in modulo da 1, e quando il distacco è già
enorme le correzioni possibili diventano minuscole rispetto a esso. Szegedy e
colleghi interpretano in questo modo la perdita di adattabilità di un modello
troppo sicuro. Il weight decay penalizza la crescita dei pesi; il label
smoothing, invece, elimina la ragione stessa della crescita.

`````

Il rimedio consiste nel cambiare il bersaglio: invece di chiedere che tutta la
probabilità vada alla classe giusta, se ne cede una frazione fissa, divisa in
parti uguali fra tutte le classi, compresa quella giusta.

`````{tab} Elementare

Basta cambiare una riga del regolamento. Al posto di «dieci sul gatto», il
bersaglio diventa nove gettoni sul gatto più il decimo gettone diviso in parti
uguali fra tutte e cinque le risposte, gatto compreso: due decimi di gettone a
testa. In tutto il gatto riceve nove gettoni e due decimi, e ciascuna delle
altre quattro risposte due decimi.

Sembra una concessione, e invece è una richiesta in più. La richiesta di prima,
«metti i gettoni sul gatto», adesso conta per nove decimi; accanto a essa ne
compare una nuova, «non lasciare nessuna risposta del tutto senza gettoni», che
conta per il decimo restante e spinge nella direzione opposta. È questa spinta
contraria a fermare la corsa verso numeri sempre più alti.

[Adesso il traguardo esiste, e si può calcolare prima di
cominciare]{.pt-matita}: il gatto deve ricevere nove gettoni e due decimi,
contro i due decimi di ciascuna altra risposta, cioè quarantasei volte tanto.

Per sapere dove fermarsi serve la regola con cui si distribuiscono i gettoni:
alzare di uno il numero scritto accanto a una risposta moltiplica la sua parte,
rispetto a quella di ciascuna delle altre, sempre per lo stesso fattore, circa
$2{,}7$. Per moltiplicarla per quarantasei occorrono quindi poco meno di
quattro punti di **distacco**, cioè di differenza fra il numero del gatto e
quello delle altre risposte. Con la calcolatrice si trova il valore preciso,
$3{,}83$ (quattro punti interi darebbero già più di cinquanta). Raggiunto quel
distacco si smette di alzare il numero, perché alzarlo ancora abbasserebbe il
voto invece di migliorarlo.

Il limite del metodo sta nella stessa riga che ha prodotto il vantaggio. Il
decimo gettone si divide in parti uguali, e la lince ne riceve quanto il
camion. La lince, però, era una risposta quasi giusta, mentre il camion era
assurdo, e il bersaglio nuovo cancella quel «quasi». Finché si tratta soltanto
di indovinare l'animale, non si perde niente. La perdita si sente quando
qualcuno impara dai fogli di un compagno più bravo invece che dal foglio delle
soluzioni: è la {doc}`distillazione </Efficienza/un-modello-piccolo-che-imita>`,
quella del maestro che scrive «7, ma per un soffio», e in quel caso il «quasi»
era proprio l'informazione da trasmettere.

Il vantaggio, infine, non è garantito: con il regolamento nuovo gli studenti a
volte ottengono voti migliori e a volte no, e nessuno sa dire in quali casi. Il
bersaglio morbido si adotta perché raramente fa danni, più che perché si sappia
quando è utile.

`````

`````{tab} Superiore

Szegedy e colleghi {cite}`szegedy2016rethinking`, lavorando su Inception-v2,
sostituiscono il bersaglio con una miscela di $q$ e di una distribuzione fissa
$u$, indipendente dall'esempio, con un peso regolato dal parametro $\epsilon$:

$$
q'(k) = (1-\epsilon)\,\delta_{k,y} + \epsilon\, u(k),
\qquad u(k) = \frac{1}{K},
$$

dove $\epsilon$ è la frazione di massa ceduta ($0{,}1$ nell'articolo, con
$K = 1000$) e $u$ è la distribuzione uniforme su tutte le $K$ classi, compresa
quella vera. Il bersaglio sulla classe corretta è quindi
$1-\epsilon+\epsilon/K$, e non $1-\epsilon$: la differenza è piccola, ma in
letteratura si trovano entrambe le convenzioni.

Questo $\epsilon$ vale un decimo ed è una frazione di probabilità, mentre
l’$\epsilon$ della batch normalization e quello degli ottimizzatori adattivi
sono numeri minuscoli che evitano una divisione per zero. In PyTorch i
parametri di questi ultimi due si chiamano `eps`, mentre il primo si chiama
`label_smoothing`. La lettera $\epsilon$ si mantiene perché è quella usata da
Szegedy e colleghi, e quindi quella con cui il parametro si cerca in
letteratura.

Rispetto al nuovo bersaglio, l'entropia incrociata si scompone in due termini:

$$
H(q', p) = (1-\epsilon)\,H(q, p) + \epsilon\,H(u, p),
$$

cioè la loss di prima più una penalità che misura quanto $p$ si allontana dalla
distribuzione uniforme, con peso relativo $\epsilon/(1-\epsilon)$. Poiché
$H(u,p) = D_{\mathrm{KL}}(u \,\|\, p) + H(u)$, con $H(u)$ costante, la
penalità è una divergenza di Kullback-Leibler a meno di un termine che non
dipende dai parametri.

[Il vantaggio è che l'ottimo diventa raggiungibile]{.pt-matita}. Minimizzando
$H(q', p)$ rispetto a $p$ su tutte le distribuzioni (il vincolo
$\sum_k p(k) = 1$ è necessario, perché senza di esso l'entropia incrociata non
ha minimo), la disuguaglianza di Gibbs dà $p^\star = q'$, e quindi un distacco
fra i logit finito e calcolabile in anticipo:

$$
z_y - z_k = \log \frac{1-\epsilon+\epsilon/K}{\epsilon/K}
= \log \frac{K(1-\epsilon)+\epsilon}{\epsilon}.
$$

Con $K = 5$ e $\epsilon = 0{,}1$, ad esempio, il distacco vale
$\log 46 \approx 3{,}83$; con $K = 1000$ e lo stesso $\epsilon$ vale
$\log 9001 \approx 9{,}10$. Esiste quindi un punto in cui i logit smettono di
crescere.

Il calcolo vale per un singolo esempio con i logit liberi. In una rete, invece,
i logit sono prodotti da parametri condivisi fra tutti gli esempi, e Müller e
colleghi osservano in che modo la rete si avvicina all'ottimo: le
rappresentazioni del penultimo strato si raccolgono in gruppi compatti, uno per
classe, ciascuno vicino al vettore dei pesi della propria classe nell'ultimo
strato e alla stessa distanza dai vettori delle altre classi.

Il limite del metodo sta nella scelta di una $u$ uniforme, che tratta come
ugualmente sbagliate tutte le classi diverse da quella vera. Müller, Kornblith
e Hinton {cite}`muller2019when` misurano due effetti, e li tengono separati.

Il primo effetto riguarda i gruppi compatti del penultimo strato: con
questo collasso scompare dai logit l'informazione su quanto una classe somigli
a un'altra. Una rete addestrata in
questo modo è quindi una cattiva maestra nella {doc}`distillazione
</Efficienza/un-modello-piccolo-che-imita>`, dove all'allievo si trasmette
l'intera graduatoria delle classi e non la sola risposta giusta (il loro
esperimento riguarda le immagini; per la traduzione dichiarano di non sapere
quale delle due scelte convenga).

Il secondo effetto va nella direzione opposta: le probabilità dichiarate dal
modello si avvicinano alle frequenze con cui il modello indovina. Gli autori
presentano questo risultato come sorprendente alla luce del collasso, e non
come una sua conseguenza.

La distribuzione uniforme, d'altra parte, non è obbligatoria: l'articolo di
Szegedy propone come $u$ la distribuzione a priori delle classi, e usa
l'uniforme solo negli esperimenti.

In PyTorch il label smoothing è un argomento della loss,
`nn.CrossEntropyLoss(label_smoothing=0.1)`, e la convenzione implementata è
quella di Szegedy, con $\epsilon$ ripartito su tutte le $K$ classi.

Il miglioramento dell'accuratezza è piccolo e non costante, tanto che su alcuni
compiti Müller e colleghi non ne misurano affatto. Il label smoothing resta
quindi un accorgimento che si adotta perché raramente danneggia, più che perché
si sappia quando aiuta. Il titolo del loro articolo è una domanda, e
nell'abstract la conclusione è che il label smoothing «è ancora poco capito».
Il calcolo del distacco fra i logit spiega perché l'addestramento smetta di far
crescere i logit, ma non perché la rete generalizzi meglio. Le due domande sono
distinte, e la seconda resta aperta, come quella sulla batch normalization.

`````

La crescita del distacco si può osservare direttamente. Bastano cinque
punteggi grezzi liberi, senza alcuna rete, corretti un poco alla volta verso i
due bersagli, quello netto e quello morbido. La correzione è il gradiente della
loss rispetto ai punteggi, cioè la probabilità prodotta meno quella desiderata,
$p - q$.

```python
import math

import numpy as np

K, eps, passo = 5, 0.1, 0.5

netto = np.zeros(K)
netto[0] = 1.0                   # gatto sì, tutto il resto no
morbido = np.full(K, eps / K)
morbido[0] += 1 - eps            # nove e due decimi al gatto, due decimi agli altri

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def scendi(q, tappe):
    """Discesa del gradiente sui soli punteggi grezzi: la correzione vale p - q."""
    z = np.zeros(K)
    for t in range(1, max(tappe) + 1):
        z -= passo * (softmax(z) - q)
        if t in tappe:
            p = softmax(z)
            yield t, z[0] - z[1], p[0]

tappe = (10**3, 10**4, 10**5)
for (t, dn, pn), (_, dm, pm) in zip(scendi(netto, tappe), scendi(morbido, tappe)):
    print(f"{t:>6} passi | netto: distacco {dn:5.2f}, al gatto il {pn:8.4%}"
          f" | morbido: distacco {dm:4.2f}, al gatto il {pm:.4%}")

print("distacco previsto per il morbido:",
      round(math.log((K * (1 - eps) + eps) / eps), 2))
```

```text
  1000 passi | netto: distacco  7.82, al gatto il 99.8388% | morbido: distacco 3.83, al gatto il 92.0000%
 10000 passi | netto: distacco 10.13, al gatto il 99.9840% | morbido: distacco 3.83, al gatto il 92.0000%
100000 passi | netto: distacco 12.43, al gatto il 99.9984% | morbido: distacco 3.83, al gatto il 92.0000%
distacco previsto per il morbido: 3.83
```

Con il bersaglio netto il distacco vale $7{,}82$, poi $10{,}13$, poi $12{,}43$.
Ogni volta che il numero dei passi si moltiplica per dieci il distacco aumenta
di circa $2{,}3$, e non accenna a fermarsi, per quanto lontano si sia arrivati.

Con il bersaglio morbido, invece, il distacco si ferma su $3{,}83$ già alla
prima misura, e lì rimane. Questo valore è $\log 46$, il logaritmo del
rapporto fra la probabilità che il bersaglio morbido richiede per la classe
vera, $0{,}92$, e quella che richiede per ciascuna delle altre classi, $0{,}02$.
La percentuale stampata, $92{,}0000\%$, corrisponde a questo $0{,}92$.

La risposta scelta è la stessa nei due casi. Cambiano le probabilità che la
rete dichiara accanto alla risposta, e soltanto con il bersaglio morbido
l'addestramento ha un punto di arrivo.


## Scendere bene: gli ottimizzatori moderni

Gli accorgimenti visti finora agiscono sul gradiente, sulla rete o sul
bersaglio; resta da decidere *come* spostare i pesi una volta calcolato il
gradiente.

Per ogni possibile scelta dei pesi si può rappresentare quanto la rete sbaglia
con quei pesi. Si ottiene una superficie, con rilievi dove la rete sbaglia molto
e conche dove sbaglia poco, che prende il nome di **panorama della loss**
(*loss landscape*). Addestrare la rete significa muoversi su questa superficie
cercando il fondo di una conca, e il gradiente è la pendenza nel punto in cui
ci si trova: indica la direzione di salita, e si scende nel verso opposto. La
rete, però, si muove alla cieca, perché conosce la pendenza nel punto in cui si
trova ma non sa niente del resto della superficie.

Gli algoritmi che stabiliscono come compiere il passo si chiamano ottimizzatori
(*optimizer*). La discesa del gradiente pura compie un passo proporzionale alla
pendenza, e nient'altro. In una valle stretta e allungata, però, la pendenza
più forte punta verso la parete opposta e non lungo la valle: chi la segue
attraversa la valle, risale dall'altra parte, e lungo il fondovalle avanza
pochissimo. Il rimedio consiste nell'aggiungere un po’ di inerzia, e si chiama
**momentum** ({numref}`fig-momentum`).

```{figure} ../figures/discesa-momentum.svg
:name: fig-momentum
:alt: Due traiettorie di discesa in una valle stretta ed allungata; senza momentum la traiettoria oscilla da parete a parete, con momentum procede più diretta verso il minimo.
:width: 85%

In una valle stretta la discesa del gradiente senza momentum (terracotta)
oscilla fra le pareti ripide. Con il momentum (teal) la discesa accumula
velocità lungo la direzione utile e smorza le oscillazioni, e arriva al minimo
per una via più diretta.
```

`````{tab} Elementare

Con il momentum la discesa si comporta come una pallina che rotola in una
valle: accumula velocità nella direzione giusta e si lascia alle spalle i
rimbalzi laterali.

Un'altra famiglia di ottimizzatori modifica invece la lunghezza del passo, e la
modifica separatamente per ciascun numero della rete. Ne fa parte Adagrad, che
assegna a ogni parametro (i pesi e i bias, cioè tutti i
numeri che la rete regola) un passo su misura: più corto dove il terreno è
ripido, più lungo dove è piatto. Per farlo Adagrad tiene conto di tutta la
strada già percorsa, parametro per parametro: i parametri corretti di continuo
rallentano, mentre quelli corretti di rado conservano passi ampi.

Capita più spesso di quanto sembri che un parametro venga corretto di rado.
Quando una rete elabora un testo, ad esempio, ogni parola del vocabolario viene
trasformata in una fila di numeri, e quei numeri sono parametri come gli altri:
la rete li corregge solo quando la parola compare. Se la parola compare in una
pagina su mille, i suoi numeri ricevono una correzione una volta su mille, ed è
quindi ragionevole che quella correzione, quando arriva, sia grande.

Il difetto di Adagrad è che la sua memoria del passato non si azzera mai: a
ogni iterazione il passo si accorcia un po’, finché la discesa si ferma.
RMSProp rimedia tenendo conto solo del passato recente invece che dell'intera
storia, e così il passo non si annulla mai del tutto. Adam, infine, [riunisce
le due idee, il passo su misura di RMSProp e l'inerzia del
momentum]{.pt-matita}, e per questo oggi è la scelta predefinita per gran
parte delle reti.

`````

`````{tab} Superiore

Con il momentum si accumula una media mobile dei gradienti $\mathbf{g}_t$, che
sono vettori con una componente per parametro e per questo si scrivono in
grassetto ($\theta$ resta in tondo, come tutte le lettere greche che indicano
parametri):

$$
\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + (1-\beta)\,\mathbf{g}_t,
\qquad
\theta_t = \theta_{t-1} - \eta\,\mathbf{v}_t,
$$

dove $\eta$ è il learning rate, cioè la lunghezza del passo, e tipicamente
$\beta = 0{,}9$.[^momentum-pytorch] **Adagrad** {cite}`duchi2011adaptive`
normalizza il passo secondo la scala di ciascun parametro, sommando i quadrati
di tutti i gradienti osservati fino a quel momento:

$$
\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,
\qquad
\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon}\,\mathbf{g}_t,
$$

dove le operazioni sono elemento per elemento, per cui ogni parametro riceve un
learning rate effettivo tutto suo, $\eta/(\sqrt{\mathbf{s}_t}+\epsilon)$. La
normalizzazione favorisce le feature sparse, perché i parametri aggiornati di
rado conservano passi ampi; tuttavia $\mathbf{s}_t$ cresce monotonicamente,
quindi il passo effettivo tende a zero e prima o poi l'addestramento si
arresta. **RMSProp** {cite}`tieleman2012rmsprop` rimedia sostituendo la somma
con una media mobile esponenziale, che dimentica il passato remoto:

$$
\mathbf{s}_t = \rho\,\mathbf{s}_{t-1} + (1-\rho)\,\mathbf{g}_t^2,
\qquad
\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\mathbf{s}_t}+\epsilon}\,\mathbf{g}_t,
$$

dove $\rho \in (0,1)$ è il coefficiente della media mobile. Quanto più il
coefficiente è vicino a uno, tanto più lungo è il passato di cui
$\mathbf{s}_t$ tiene conto, e tanto più lentamente il passo si adatta. La
formulazione originale usa $0{,}9$; `torch.optim.RMSprop` chiama questo
coefficiente `alpha` e gli assegna per default $0{,}99$.

Sulla stessa idea si basa Adadelta {cite}`zeiler2012adadelta`, che mantiene una
media mobile anche degli aggiornamenti e così elimina, di fatto, la scelta di
$\eta$. **Adam** [unisce momentum e passo adattivo con due medie mobili
elemento per elemento]{.pt-matita},

$$
\mathbf{v}_t = \beta_1\,\mathbf{v}_{t-1} + (1-\beta_1)\,\mathbf{g}_t, \qquad
\mathbf{s}_t = \beta_2\,\mathbf{s}_{t-1} + (1-\beta_2)\,\mathbf{g}_t \odot \mathbf{g}_t,
$$

che partono da $\mathbf{v}_0 = \mathbf{s}_0 = \mathbf{0}$, e per effetto di
questa partenza sono distorte verso il basso. Svolgendo la ricorrenza si ha
$\mathbf{s}_t =
(1-\beta_2)\sum_{\tau=1}^{t}\beta_2^{\,t-\tau}\,\mathbf{g}_\tau\odot\mathbf{g}_\tau$;
se i gradienti hanno momento secondo costante si ottiene
$\mathbb{E}[\mathbf{s}_t] =
(1-\beta_2^{\,t})\,\mathbb{E}[\mathbf{g}\odot\mathbf{g}]$, e analogamente per
$\mathbf{v}_t$ con $\beta_1$. Da qui nasce la **correzione del bias**,
$\hat{\mathbf{v}}_t = \mathbf{v}_t/(1-\beta_1^t)$ e $\hat{\mathbf{s}}_t =
\mathbf{s}_t/(1-\beta_2^t)$, che ha effetto per centinaia di passi.

Senza la correzione, con i valori di default e un gradiente costante, il
rapporto $\mathbf{v}_t/\sqrt{\mathbf{s}_t}$ vale
$(1-\beta_1^t)/\sqrt{1-\beta_2^t}$ volte il segno del gradiente:
$0{,}1/\sqrt{0{,}001} \approx 3{,}16$ al primo passo, circa $6{,}6$ attorno al
dodicesimo e ancora $1{,}26$ al millesimo. I passi sarebbero quindi più lunghi
del dovuto proprio quando le stime sono meno affidabili, e lo resterebbero per
tutto il tempo richiesto dalla media con coefficiente $\beta_2$.
L'aggiornamento è:

$$
\theta_t = \theta_{t-1}
- \eta\,\frac{\hat{\mathbf{v}}_t}{\sqrt{\hat{\mathbf{s}}_t}+\epsilon}.
$$

I valori di default $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\epsilon=10^{-8}$
funzionano in un'enorme varietà di casi.[^adam-convergenza]

`````

Gli ottimizzatori e la lotta contro l'overfitting si incontrano in un punto
preciso: il parametro `weight_decay` di `torch.optim`, che serve a mantenere
piccoli i pesi. L'idea è che una rete costretta a lavorare con pesi di valore
modesto non può affidarsi a pochi valori enormi per imparare a memoria. Il
nome del parametro, però, promette un comportamento che il codice non ha, e da
questo equivoco è nato AdamW.

`````{tab} Elementare

I pesi si possono tenere piccoli in due modi, che sembrano equivalenti e non lo
sono. Il primo consiste nell'aggiungere alla misura dell'errore una **multa**
proporzionale alla grandezza dei pesi: la rete, cercando di pagare una multa
più bassa, li mantiene piccoli. Il secondo è più diretto: a ogni passo si
riducono di poco tutti i pesi.

Con la discesa più semplice, quella senza inerzia, i due modi producono lo
stesso effetto. Se però si aggiunge l'inerzia (il *momentum*, la pallina che
rotola), i due modi si separano: la multa entra nella spinta accumulata e
continua a farsi sentire nei passi successivi, invece di esaurirsi nel passo in
cui è stata data. E nella pratica l'inerzia c'è quasi sempre.

La differenza si vede già con un solo peso. Prendi un peso che vale $1$ e
mettilo in un punto dove il terreno è perfettamente piatto, così che l'unica
cosa a muoverlo sia la multa; poi fagli fare quaranta passi, con una multa che
ogni volta gli toglie mezzo centesimo del suo valore. Senza inerzia i due modi
lo portano nello stesso punto: $0{,}995$ moltiplicato per sé stesso quaranta
volte, cioè $0{,}818$.

Con l'inerzia il secondo modo resta a $0{,}818$, perché la riduzione dei pesi
non passa dalla pallina. Il primo, invece, porta il peso a $0{,}061$, un valore
tredici volte più piccolo: ogni multa entra nella spinta, la spinta la porta
con sé nei passi successivi, e ciascuno di questi toglie più del suo mezzo
centesimo. L'importo della multa non è cambiato; è cambiato soltanto il fatto
che adesso la multa si accumula.

Con Adam la differenza è di un altro tipo ancora. Adam ridimensiona ogni
correzione in base a quanto quel peso è stato corretto di recente, e insieme
alla correzione ridimensiona anche la multa: di conseguenza la multa arriva
forte su certi pesi e debole su altri, senza che nessuno l'abbia deciso.
**AdamW** tiene separate le due cose e riduce i pesi a parte, senza passare dal
ridimensionamento di Adam; per questo è diventato la scelta abituale.

`````

`````{tab} Superiore

Il parametro `weight_decay` di `torch.optim` (in `SGD` come in `Adam`) non
implementa il decadimento dei pesi, ma aggiunge al gradiente il termine
$\lambda\theta$, cioè la regolarizzazione L2 (una penalità nella loss
proporzionale al quadrato dei pesi). Nell'SGD semplice, a gradiente nullo,
l'aggiornamento diventa $\theta \leftarrow \theta(1-\eta\lambda)$: il peso si
riduce, ma la riduzione dipende dal learning rate.

Questa forma coincide con il decadimento vero soltanto nel caso più semplice,
la discesa senza momentum. Con il momentum le due forme divergono, perché il
termine $\lambda\theta$ entra nel buffer della velocità e si accumula come
qualunque altro gradiente. In altri termini, la penalità non agisce più una
volta per passo: a ogni passo agisce anche la parte accumulata nei passi
precedenti.

Consideriamo un solo parametro che parte da $\theta_0 = 1$, con gradiente
identicamente nullo, in modo che a muovere il peso resti soltanto la penalità,
e poniamo $\eta = 0{,}1$, $\lambda = 0{,}05$ e quaranta passi.

```python
import torch

def dopo_40_passi(momentum, weight_decay=0.0, a_mano=False):
    p = torch.nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.1, momentum=momentum, weight_decay=weight_decay)
    for _ in range(40):
        opt.zero_grad(); p.grad = torch.zeros_like(p)   # gradiente nullo
        opt.step()
        if a_mano:                # il decadimento vero, fuori dall'ottimizzatore
            with torch.no_grad(): p.mul_(1 - 0.1 * 0.05)    # 1 - eta*lambda
    return p.item()

print(f"weight_decay, senza momentum: {dopo_40_passi(0.0, weight_decay=0.05):.4f}")
print(f"a mano,       senza momentum: {dopo_40_passi(0.0, a_mano=True):.4f}")
print(f"a mano,       momentum 0,9:   {dopo_40_passi(0.9, a_mano=True):.4f}")
print(f"weight_decay, momentum 0,9:   {dopo_40_passi(0.9, weight_decay=0.05):.4f}")
```

```text
weight_decay, senza momentum: 0.8183
a mano,       senza momentum: 0.8183
a mano,       momentum 0,9:   0.8183
weight_decay, momentum 0,9:   0.0606
```

Senza momentum le due forme danno lo stesso valore, $0{,}8183$, che è
esattamente $(1-\eta\lambda)^{40}$. Con il momentum il decadimento applicato a
mano non cambia neppure di una cifra, mentre `weight_decay` porta il peso a
$0{,}0606$, un valore tredici volte e mezzo più piccolo, senza che $\lambda$ sia
cambiato. La differenza è rilevante, perché l'SGD usato in pratica è quello con
il momentum.

Con i passi adattivi di Adam la questione cambia natura. Il termine
$\lambda\theta$ finisce dentro la normalizzazione, quindi i parametri con
gradienti tipicamente grandi sono regolarizzati meno, e quelli con gradienti
piccoli di più: il difetto è che la regolarizzazione non è omogenea, e non che
è debole. **AdamW** {cite}`loshchilov2019decoupled` *disaccoppia* il
decadimento dall'aggiornamento adattivo, applicandolo direttamente ai pesi.

La descrizione che circola, però, attribuisce all'articolo più di quanto dica
su *da che cosa* AdamW disaccoppi il decadimento. Nell'Algoritmo 2 il
decadimento è
$\theta \leftarrow \theta(1-\eta_t\lambda)$, dove $\eta_t$ è il moltiplicatore
dello schedule e non il learning rate $\alpha$: il decadimento è quindi
sganciato da $\alpha$, ma non da ogni fattore esterno. `torch.optim.AdamW`
esegue `param.mul_(1 - lr * weight_decay)`, cioè applica esattamente lo stesso
fattore dell'L2 di SGD. Verifichiamolo con $\eta=0{,}5$, $\lambda=0{,}1$ e
gradiente nullo.

```python
import torch

for Opt in (torch.optim.SGD, torch.optim.AdamW, torch.optim.Adam):
    p = torch.nn.Parameter(torch.tensor([1.0]))
    opt = Opt([p], lr=0.5, weight_decay=0.1)
    opt.zero_grad(); p.grad = torch.zeros_like(p); opt.step()
    print(f"{Opt.__name__:5s} dopo un passo: {p.item():.2f}")
```

```text
SGD   dopo un passo: 0.95
AdamW dopo un passo: 0.95
Adam  dopo un passo: 0.50
```

Dopo un passo il peso vale $0{,}95$ sia con `SGD` sia con `AdamW`, e $0{,}50$
con `Adam`. AdamW, quindi, lascia la scala del decadimento uguale a quella di
SGD, e corregge soltanto il fatto che in Adam il decadimento passi attraverso
il ridimensionamento adattivo.

`````

Oggi AdamW è la scelta abituale per addestrare i Transformer, la famiglia di
reti descritta nel {doc}`capitolo che porta il loro nome
</Transformers/overview>`, e in PyTorch si usa come Adam:
`optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)`.

## Regolare il passo nel tempo

Un ultimo aspetto, spesso decisivo, riguarda il learning rate $\eta$, cioè la
lunghezza del passo con cui si correggono i pesi: durante l'addestramento non
deve restare costante.

```{figure} ../figures/learning-rate.svg
:name: fig-learning-rate
:alt: "Animazione: tre parabole affiancate con lo stesso punto di partenza. Con un passo piccolo il punto striscia lungo il fianco senza arrivare al minimo; con quello giusto ci arriva in pochi passi; con quello troppo grande rimbalza da una parete all'altra allontanandosi."
:width: 90%

Sei passi di discesa lungo la parabola $f(x)=x^2$, sempre a partire dallo
stesso punto, con tre lunghezze di passo diverse. Nelle scritte la lettera
greca $\eta$ («eta») indica la lunghezza del passo e $f'(x)$ la pendenza del
terreno nel punto in cui ci si trova. La lunghezza del passo decide l'esito: se
è troppo corta non si arriva al minimo, se è troppo lunga ci si allontana.
```

Il comportamento del terzo pannello si ricava con un passaggio di algebra di
una riga. Sulla parabola del disegno, $f(x) = x^2$, la pendenza nel punto $x$
vale $2x$, cioè il doppio della distanza dal minimo. Il passo sottrae a $x$ la
pendenza moltiplicata per $\eta$, cioè $2\eta x$, e resta $x(1-2\eta)$: ogni
passo, in altri termini, moltiplica la distanza dal minimo per $1-2\eta$.

Con $\eta = 0{,}4$, ad esempio, il fattore vale $0{,}2$: a ogni passo la
distanza si riduce a un quinto, e dopo sei passi non ne resta quasi niente. Con
$\eta = 1{,}05$ il fattore vale $-1{,}1$. Il segno meno indica soltanto che si
finisce dall'altra parte del minimo; ciò che conta è che il valore assoluto sia
maggiore di uno, perché allora a ogni passo si arriva più lontano dal minimo di
dove si era partiti. [Oltre una certa lunghezza il passo non rallenta la
discesa, ma la fa allontanare dal minimo]{.pt-matita}.

La lunghezza critica dipende da quanto la conca è ripida e stretta, e le conche
non sono tutte uguali. Durante l'addestramento la rete passa da una zona del
panorama della loss a un'altra, e il passo adatto alla prima zona può essere
sbagliato per la seconda: il panorama non cambia, ma la rete ne attraversa una
parte nuova.

`````{tab} Elementare

All'inizio è utile un passo grande, perché la rete è lontana da qualunque
soluzione accettabile e deve percorrere molta strada. Alla fine è utile un
passo piccolo, perché la direzione che la rete segue a ogni passo è calcolata su
un piccolo gruppo di esempi e non su tutti, e quindi trema un poco. Con passi
lunghi questo tremito porta la rete a scavalcare il punto in cui dovrebbe
fermarsi, una volta da una parte e una volta dall'altra. Succede lo stesso a
chi cerca di infilare la chiave nella toppa con la mano che trema e la muove
dieci centimetri alla volta: accorciando i movimenti, il tremito conta sempre
meno.

La regola con cui il passo cambia mentre l'addestramento procede si chiama
**schedule** (in inglese, "programma"). Ne esistono diverse, tutte simili fra
loro: ridurre il passo un po’ a ogni passata sui dati, dimezzarlo a gradini a
intervalli fissi, oppure farlo scendere lungo una curva morbida che all'inizio è
quasi piatta, a metà strada cala in fretta e alla fine torna quasi piatta.
Quest'ultima curva è il coseno, la scelta oggi più comune.

`````

`````{tab} Superiore

Su $f(x)=x^2$ l'aggiornamento è $x \leftarrow x(1-2\eta)$, quindi
$x_k = x_0\,(1-2\eta)^k$, e la successione converge se e solo se
$|1-2\eta| < 1$, cioè $0 < \eta < 1$. Il terzo pannello usa $\eta = 1{,}05$,
con fattore $-1{,}1$, e ogni passo oltrepassa il minimo atterrando più lontano
del precedente.

In generale la soglia dipende dalla curvatura. Se il gradiente è
$L$-lipschitziano (qui $L$ è la costante di Lipschitz, non il numero di
strati), il lemma di discesa garantisce che un passo fisso $\eta < 2/L$
diminuisce la loss a ogni iterazione. Sulla parabola $L = 2$, quindi $2/L = 1$
è la soglia appena trovata (la derivazione è nella {doc}`sezione sulla discesa
del gradiente </Matematica/analisi-ottimizzazione>`). Uno schedule adatta il
passo a questa soglia mentre la curvatura cambia.

Esiste poi una seconda ragione per ridurre il passo, che con il gradiente
esatto non ci sarebbe. Con gradienti stocastici, calcolati su un mini-batch, a
passo costante le iterate non si fermano sul minimo ma continuano a oscillare
in un suo intorno, di ampiezza crescente con $\eta$. Per questo un passo
grande è utile all'inizio, quando esplora in fretta, mentre verso la fine va
accorciato. Le condizioni classiche sono quelle di Robbins e Monro,
$\sum_t\eta_t=\infty$ e $\sum_t\eta_t^2<\infty$; il decadimento inverso
$\eta_t = \eta_0/(1+\kappa t)$, dove $\kappa$ regola la velocità con cui il
passo cala, le soddisfa. In pratica si usano anche i gradini e l'andamento a
coseno.

`````

In PyTorch gli *scheduler* sono oggetti associati all'ottimizzatore, che si
aggiornano all'interno del ciclo di addestramento. Oltre a quelli che seguono
una curva decisa in partenza, esiste un tipo di scheduler che controlla
l'errore su un gruppo di esempi tenuti da parte (l'insieme di validazione, che
serve a misurare la rete su dati non usati per l'apprendimento) e dimezza il
passo quando quell'errore smette di diminuire.

```{code-block} python
:class: pt-non-eseguibile

from torch import nn, optim

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)   # passo iniziale

# dimezza il learning rate quando la loss di validazione smette di scendere
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                 factor=0.5, patience=3)

for epoca in range(50):        # un'«epoca» è una passata su tutti i dati
    addestra_una_epoca(model, train_loader, criterion, optimizer)
    loss_val = valuta(model, val_loader, criterion)   # loss di validazione
    scheduler.step(loss_val)                          # decide se ridurre il passo
```

Una parte dello schedule, però, riguarda l'inizio dell'addestramento e non la
fine, e si incontra in ogni procedura di addestramento moderna: il
**warmup**. Invece di partire subito da $\eta_0$, il learning rate sale da
(quasi) zero fino a $\eta_0$ nell'arco delle prime centinaia o migliaia di
passi, e solo dopo comincia a decrescere.

`````{tab} Elementare

Partire piano può sembrare un capriccio, ma ha una ragione precisa. Gli
ottimizzatori moderni non usano il gradiente così com'è: lo confrontano con una
media dei gradienti visti fino a quel momento, per capire quanto sia affidabile
e quanto lungo debba essere il passo. All'inizio quella media è calcolata su due
o tre numeri soltanto, quindi è rumorosa, e la stima può essere molto
sbagliata.

I primi passi sono anche i più pericolosi, perché la rete è ancora disordinata:
un passo troppo lungo nella direzione sbagliata può portarla in una zona da cui
non si riprende più. In una zona così i neuroni finiscono tutti nel tratto
piatto della loro curva e non reagiscono più a niente, oppure i pesi diventano
enormi. Partire piano evita le decisioni importanti quando le informazioni sono
ancora scarse: si fanno passi piccoli finché le medie non si stabilizzano, e
poi si accelera.

Questa ragione, però, non basta a spiegare tutto. Il warmup è utile anche
all'ottimizzatore che non ha il passo su misura, cioè alla pallina che si
limita a rotolare con la sua inerzia: in quel caso non c'è nessuna media da
attendere, eppure il vantaggio si vede lo stesso. Che cosa il warmup corregga è
ancora in discussione; che convenga usarlo, invece, nessuno lo mette in dubbio.

`````

`````{tab} Superiore

Adam normalizza il gradiente per la radice della stima del secondo momento,
che nella notazione adottata per gli ottimizzatori è $\hat{\mathbf{s}}_t$
(Kingma e Ba, e con loro buona parte della letteratura, chiamano $\mathbf{m}_t$
il primo momento e $\mathbf{v}_t$ il secondo). Nei primi passi questa stima è
calcolata su pochissimi campioni ed è ad alta varianza, quindi il rapporto
$\hat{\mathbf{v}}_t/\sqrt{\hat{\mathbf{s}}_t}$ può assumere valori molto più
grandi del previsto, e di conseguenza il passo effettivo è enormemente più
variabile di $\eta$.

La correzione del bias di Adam corregge la media della stima, ma non la sua
varianza. È questa la diagnosi proposta da Liu e colleghi {cite}`liu2020radam`,
che interpretano il warmup come un modo di ridurre la varianza nella fase
iniziale. La diagnosi, però, non è definitiva: Ma e Yarats
{cite}`ma2021adequacy` la contestano e riconducono il fenomeno alla dimensione
del passo. Il fatto che il warmup sia utile anche a SGD con momentum, che non
ha stime adattive, indica inoltre che la spiegazione non è una sola.

A queste ragioni si aggiungono due fattori che agiscono nella stessa
direzione. Con batch grandi il learning rate si scala verso l'alto (la regola
lineare di {cite}`goyal2017accurate`), e quel valore alto è ciò che
all'inizio si vuole evitare. Nei Transformer *post-LN*, poi, la
normalizzazione si trova dopo il blocco residuo, e questa posizione produce
gradienti molto grandi negli strati alti all'inizio dell'addestramento
{cite}`xiong2020layer`. Per questo la configurazione originale prevedeva un
warmup obbligatorio, e per lo stesso motivo l'adozione del *pre-LN* lo ha reso
meno critico, ma non inutile.

La forma standard è una crescita lineare per $T_w$ passi, seguita da una
discesa a coseno:

$$
\eta_t = \begin{cases}
\eta_0 \dfrac{t}{T_w}, & t \le T_w,\\[2ex]
\eta_{\min} + \dfrac{\eta_0-\eta_{\min}}{2}
\left(1 + \cos\dfrac{\pi (t-T_w)}{T-T_w}\right), & t > T_w,
\end{cases}
$$

dove $t$ è il passo di addestramento, $T$ il numero totale di passi previsti,
$T_w$ la durata del warmup, $\eta_0$ il learning rate di picco (raggiunto alla
fine del warmup) ed $\eta_{\min}$ il valore finale a cui scende il coseno,
spesso zero. I due rami si raccordano senza salti: in $t = T_w$ il primo dà
$\eta_0$, e così il secondo, perché $\cos 0 = 1$; in $t = T$ resta
$\eta_{\min}$, perché $\cos \pi = -1$. Questa forma si ritrova, con nomi
diversi, in quasi ogni configurazione di addestramento su larga scala.

`````

## Quando la generalizzazione arriva tardi: il grokking

Il weight decay agisce da freno: mantiene piccoli i pesi, e così la rete impara
un po’ meno a memoria. Esiste però un regime in cui produce un effetto più
interessante, e per osservarlo bisogna ignorare la regola che consiglia di
fermare l'addestramento quando l'errore di validazione smette di diminuire.

Power e colleghi {cite}`power2022grokking` addestrano reti piccole su compiti
di aritmetica modulare, come le somme calcolate su un orologio che ha un
numero primo di ore. L'errore di addestramento si annulla presto, come
previsto, perché la rete ha memorizzato le somme che ha visto. Per moltissimi
passi successivi, però, l'accuratezza sulle somme mai viste resta pari a quella
di una risposta data a caso. Poi, molto oltre il punto in cui chiunque avrebbe
interrotto l'addestramento, l'accuratezza sale bruscamente, finché la rete non
sbaglia quasi più.

Il fenomeno ha preso il nome di **grokking**, da *to grok*, il verbo che Robert
Heinlein inventò nel 1961 per un romanzo di fantascienza e che significa
capire a fondo, per intuizione. La spiegazione del meccanismo è arrivata più
tardi {cite}`nanda2023progress`.

```{figure} ../figures/grokking-tarda.svg
:name: fig-grokking
:alt: "Due curve di accuratezza contro i passi di addestramento di una rete che impara l'addizione modulo 97. La curva delle somme già mostrate sale al cento per cento nei primissimi passi e ci resta. Quella delle somme mai viste resta appiattita sullo zero per più di metà del grafico, poi sale ripidamente e raggiunge il cento per cento verso la fine. Un cartiglio sotto il grafico segue l'avanzamento e riporta, a ogni scatto, il numero di passi e le due accuratezze."
:width: 100%

Ventiseimila passi di addestramento di una rete piccola, che deve sommare
numeri su un orologio a novantasette ore. La rete conosce tutte le somme che ha
visto dopo poche centinaia di passi; su quelle che non ha mai visto resta sotto
il livello di una risposta data a caso per quasi dodicimila passi, e solo allora
l'accuratezza comincia a salire. Chi avesse interrotto l'addestramento a metà
avrebbe concluso che non c'era altro da imparare.
```

La parte sorprendente della {numref}`fig-grokking` è il tratto piatto, durante
il quale le due curve, osservate dall'esterno, non rivelano niente di ciò che
accade dentro la rete.

`````{tab} Elementare

Uno studente deve imparare a sommare le ore su un orologio strano, che invece
di dodici ore ne ha novantasette. Gli mostrano alcune somme già svolte, e lui
deve imparare a rispondere anche a quelle che non ha visto.

Lo studente comincia nel modo più naturale: scrive un bigliettino con le
risposte che gli hanno mostrato. Il bigliettino funziona benissimo per quelle
somme e non serve a niente per tutte le altre, e da fuori lo si vede: le
risposte alle domande già viste sono tutte giuste, quelle alle altre quasi tutte
sbagliate.

Intanto, però, senza che si veda, lo studente sta capendo come funziona il
quadrante: sommare su quell'orologio vuol dire far girare la lancetta, e il
punto in cui la lancetta si ferma non dipende da quanti giri completi ha fatto.
Nessuno se ne accorge, perché a rispondere, finché c'è, è il bigliettino, e
da fuori le risposte restano le stesse. Chi potesse guardare
nella sua testa vedrebbe il quadrante diventare nitido un poco alla volta,
senza alcun salto.

Un solo quadrante, però, non gli basterebbe: due risposte vicine cadono quasi
nello stesso punto, e a occhio non si distinguono. Gli servono alcuni
quadranti, con lancette che girano a velocità diverse: una lancetta compie un
giro mentre le ore vanno da zero a novantasei, un'altra ne compie due, un'altra
ancora tre. Due risposte che sul primo quadrante cadono vicine, sul secondo o
sul terzo cadono lontane.

A questo punto entra in gioco la multa, che fa pagare ogni appunto conservato,
in proporzione a quanto è ingombrante. Il bigliettino è enorme, migliaia di
righe, una per somma; la regola, invece, sta in una frase. Finché la regola era
incompleta il bigliettino era utile, e la multa si pagava volentieri. Appena la
regola funziona da sola, invece, conservare il bigliettino vuol dire pagare la
multa senza ricevere niente in cambio, e lo studente lo butta.

Visto da fuori, quello è il momento in cui lo studente «di colpo ha capito». In
realtà [aveva già capito da tempo, e di colpo ha soltanto buttato via il
bigliettino]{.pt-matita}.

Si capisce anche che cosa accelera l'intero episodio. Se conservare appunti
costa una multa, prima o poi conviene buttare il bigliettino; se è gratis, il
bigliettino può restare lì molto più a lungo, e il quadrante impiega molto più
tempo a venire allo scoperto. La multa non è indispensabile (la curva più
famosa di questo fenomeno è stata ottenuta senza multa, lasciando proseguire
l'addestramento per un milione di passi), ma è ciò che anticipa di più il
momento della svolta.

Per chi addestra una rete ne viene una conseguenza pratica. Mandare a casa lo
studente il giorno in cui il bigliettino era completo, perché da fuori non
migliorava più, avrebbe voluto dire fermarlo nel momento peggiore possibile.
L'orologio a novantasette ore, però, è un esercizio costruito apposta, con una
regola esatta nascosta da scoprire, e non tutti i problemi ne hanno una.

`````

`````{tab} Superiore

L'addestramento si divide in tre fasi, e la seconda è invisibile dall'esterno,
perché non sposta nessuna delle due curve.

Nella **memorizzazione** la loss di addestramento scende a zero grazie a un
circuito che associa le coppie viste alle loro risposte. Nella **formazione del
circuito** la rete costruisce, in parallelo e gradualmente, un meccanismo che
generalizza: sui compiti di addizione modulare, in particolare, calcola una
trasformata di Fourier discreta e usa le identità trigonometriche per
trasformare la somma in una rotazione sul cerchio. Nella **pulizia** la rete
elimina le componenti che memorizzano; nell'impianto di Nanda e colleghi è il
weight decay a guidare questa fase, perché il circuito completo risolve il
compito con una norma dei pesi più bassa di quella del circuito che memorizza.

Ne segue la conclusione del lavoro di Nanda e colleghi: [la transizione
osservata coincide con la scomparsa del circuito che memorizza, mentre quello
che generalizza esisteva già da tempo, e cresceva]{.pt-matita}. In altri
termini, sotto una curva che presenta un salto esistono misure di progresso
continue, ricavate esaminando l'interno del modello, che crescono regolarmente
per tutta la fase invisibile.

Per chi addestra, la conseguenza riguarda l'arresto anticipato, che decide
quando fermarsi osservando una curva di validazione: in questo regime si
fermerebbe durante la fase in cui il meccanismo si sta formando, cioè nel
momento peggiore possibile. Questo non
rende obsoleto l'arresto anticipato, che resta la scelta giusta quasi ovunque;
mostra però che la sua ipotesi implicita, cioè che una validazione ferma
indichi che non c'è altro da imparare, è un'ipotesi e non un teorema.

Il fenomeno è documentato soprattutto su dataset algoritmici piccoli e
costruiti artificialmente, dove il compito ha una struttura esatta da scoprire;
su dati reali è stato indotto, e non osservato spontaneamente. Liu, Michaud e
Tegmark, in particolare, lo ottengono su immagini (MNIST), recensioni di film e
molecole riducendo il campione e aumentando la scala dei pesi iniziali; lo
trovano meno marcato che sui compiti algoritmici, e lo attribuiscono a un
disaccordo fra il panorama della loss di addestramento e quello della loss di
prova, in funzione della norma dei pesi {cite}`liu2023omnigrok`.

`````

Di ciò che accade mentre le curve restano ferme si può verificare a mano la
parte aritmetica, cioè che poche *frequenze* bastino a scrivere la tavola
dell'addizione modulare. Una frequenza $k$ corrisponde a un quadrante su cui la
lancetta compie $k$ giri mentre le ore vanno da zero a $p - 1$, dove $p = 97$ è
il numero di ore (qui $p$ non è né la probabilità di spegnimento né la
distribuzione predetta).

Per ogni coppia di addendi $a, b$ e ogni risposta possibile $c$, si misura su
ciascun quadrante quanto la lancetta di $a + b$ cade vicino a quella di $c$: il
coseno dell'angolo fra le due lancette vale $1$ quando coincidono, e diminuisce
quando si allontanano. Sommando i contributi dei quadranti si ottiene il
punteggio $s(c) = \sum_k \cos\!\big(2\pi k (a+b-c)/p\big)$. Il calcolo verifica
due cose: se per tutte le coppie il punteggio più alto cade sulla risposta
giusta, e di quanto supera il secondo punteggio.

```python
import numpy as np

p = 97                       # le somme si fanno a orologio, su 97 ore
tavola = np.arange(p)[:, None] + np.arange(p)[None, :]      # a + b
vero = tavola % p

coppie = p * p
viste = int(0.3 * coppie)    # se ne mostra il 30% e si chiede il resto
print(f"coppie in tutto: {coppie}, viste: {viste}, mai viste: {coppie - viste}")
print(f"tirando a caso si indovina una volta su {p}: {100 / p:.2f}%")

def punteggi(frequenze):
    "s(c) = somma su k di cos(2 pi k (a + b - c) / p)"
    diff = (tavola[:, :, None] - np.arange(p)[None, None, :]) % p
    return sum(np.cos(2 * np.pi * k * diff / p) for k in frequenze)

for frequenze in ([1], [1, 2, 3, 4, 5]):
    s = punteggi(frequenze)
    ordinati = np.sort(s, axis=2)
    print(f"frequenze usate: {len(frequenze)}  ->  "
          f"{(s.argmax(axis=2) == vero).sum()}/{coppie} somme esatte, "
          f"margine minimo {(ordinati[..., -1] - ordinati[..., -2]).min():.4f}")
```

```text
coppie in tutto: 9409, viste: 2822, mai viste: 6587
tirando a caso si indovina una volta su 97: 1.03%
frequenze usate: 1  ->  9409/9409 somme esatte, margine minimo 0.0021
frequenze usate: 5  ->  9409/9409 somme esatte, margine minimo 0.1147
```

In questo esperimento la generalizzazione si misura sulle $6587$ coppie mai
viste. Su queste coppie una tabella delle sole coppie viste, per quanto
completa, indovina nell’$1{,}03\%$ dei casi, come un dado a novantasette
facce.

Il margine spiega perché una sola frequenza non basterebbe. Con una sola
frequenza tutte e $9409$ le somme sono già giuste, ma la risposta corretta
supera la risposta sbagliata più vicina di appena $0{,}0021$, un margine che
qualunque rumore cancella. Con cinque frequenze il margine sale a $0{,}1147$,
più di cinquanta volte tanto, e il meccanismo diventa affidabile. Questo non
significa però che cinque frequenze bastino, perché il margine continua a
crescere aggiungendone altre.

In definitiva, l'inizializzazione, la scelta dell'attivazione e la batch
normalization fanno arrivare fino ai primi strati un gradiente utilizzabile;
gli ottimizzatori e lo schedule del passo decidono come muoversi nel panorama
della loss; il dropout, il weight decay e il bersaglio ammorbidito impediscono
alla rete di imparare *troppo* bene i dati su cui si addestra. Queste ultime
tecniche compaiono accanto alle altre perché nella pratica si inseriscono nello
stesso punto, all'interno dello stesso ciclo di addestramento.

Il grokking non è una tecnica: mostra il weight decay all'opera su una scala di
tempi che nessuna delle altre tecniche lascia immaginare. Ricorda anche che le
due curve che si osservano per decidere quando fermarsi non dicono tutto su ciò
che la rete sta imparando.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il gradiente, il segnale di correzione che torna indietro attraverso la rete,
  si indebolisce o esplode perché, attraversando gli strati, viene moltiplicato
  molte volte: se ogni strato lo riduce di quattro volte, dopo cinque strati ne
  resta un millesimo.
- Tre accorgimenti rendono l'addestramento stabile e la rete meno incline a
  imparare a memoria: partire con pesi della scala giusta, riportare in scala i
  numeri a ogni strato (batch normalization) e spegnere neuroni a caso
  (dropout). La scala giusta non è quella che la libreria sceglie per default:
  con quella, già con pochi strati il grido che arriva ai primi è mille volte
  più debole, e con molti strati si spegne.
- Il bersaglio si può ammorbidire (label smoothing): invece di
  «tutto al gatto, zero al resto», nove decimi al gatto e il decimo restante
  diviso in parti uguali fra tutte le risposte (con cinque risposte, il $92\%$
  al gatto e il $2\%$ a ciascuna delle altre). Con il bersaglio netto la rete
  continua ad alzare i propri numeri senza fine, perché lo zero non lo può
  ottenere; con quello morbido c'è un punto in cui si ferma. Il limite è che la
  briciola è uguale per tutte le risposte, e così si perde l'informazione che la
  lince era quasi giusta e il camion no. Che, su un singolo esempio, la rete
  smetta di alzare i numeri è dimostrato; che impari meglio lo si misura solo in
  alcuni casi, e nessuno sa perché.
- Adam è il punto di partenza ragionevole: unisce l'inerzia della pallina che
  rotola e un passo su misura per ogni peso. Se si vogliono anche tenere piccoli
  i pesi, si usa AdamW.
- La lunghezza del passo non resta la stessa per tutto l'addestramento. Prima
  sale da quasi zero: è il *warmup*, che fa passi piccoli finché la rete è
  ancora disordinata (che convenga non lo discute nessuno; che cosa corregga,
  invece, è discusso). Poi cala man mano che la rete si avvicina alla soluzione,
  di solito lungo la curva del coseno.
- La multa sui pesi grandi fa di più che tenere piccoli i numeri. Su certi
  compiti di aritmetica la rete prima impara a memoria, poi trova la regola vera
  senza che da fuori si veda niente, e alla fine butta via la parte imparata a
  memoria, perché la multa rende svantaggioso conservarla: è quello il momento
  in cui sembra che la rete «abbia capito di colpo». Succede molto dopo il punto
  in cui chiunque avrebbe interrotto l'addestramento.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- I gradienti svaniscono o esplodono perché la backpropagation moltiplica molti
  fattori, uno per strato: con norme spettrali sotto uno il prodotto svanisce, e
  perché esploda serve almeno una norma sopra uno. Le cause sono la profondità,
  le attivazioni saturanti e i pesi con la scala sbagliata.
- L'inizializzazione giusta (He per la ReLU, Glorot per la tanh) va scelta
  esplicitamente, perché il default di PyTorch ha un sesto della varianza di He
  e bias non nulli. Con questa inizializzazione, con la batch normalization
  (che in una CNN normalizza per canale) e con il dropout l'addestramento
  diventa stabile e il modello generalizza meglio; perché la batch
  normalization funzioni resta però una questione aperta.
- Il label smoothing sostituisce il bersaglio $\delta_{k,y}$ con
  $(1-\epsilon)\delta_{k,y} + \epsilon/K$, cioè aggiunge alla loss una penalità
  verso la distribuzione uniforme, di peso relativo $\epsilon/(1-\epsilon)$
  rispetto alla loss originaria. Su un esempio con logit liberi l'ottimo
  diventa raggiungibile, con distacco
  $\log\big((K(1-\epsilon)+\epsilon)/\epsilon\big)$. D'altra parte l'uniforme
  appiattisce le somiglianze fra le classi, e sulle immagini un modello
  addestrato in questo modo è un maestro peggiore nella distillazione. Che con i
  logit liberi l'addestramento si arresti è dimostrato; che la rete generalizzi
  meglio è misurato, ma non spiegato.
- Adam (momentum + passo adattivo) è il punto di partenza ragionevole, AdamW se
  si usa il weight decay. In `SGD` e `Adam` di `torch.optim` il weight decay è
  una penalità L2, che coincide con il decadimento vero solo per l'SGD senza
  momentum. Uno schedule del learning rate che decresce nel tempo rifinisce la
  convergenza.
- Lo schedule, però, comincia salendo: il warmup porta il learning rate da
  quasi zero a $\eta_0$ nei primi passi, che sono i più fragili. La diagnosi più
  citata è la varianza altissima del passo effettivo di Adam, i cui momenti
  all'inizio sono stimati su pochissimi campioni; questa diagnosi è però
  contestata, e il warmup giova anche a SGD con momentum, che non ha stime
  adattive. Dopo il warmup il learning rate decresce, di norma a coseno.
- Il grokking divide l'addestramento in memorizzazione, formazione del circuito
  e pulizia, e la seconda fase non si vede nelle curve. Il weight decay anticipa
  la pulizia (non è indispensabile, ma la rende molto più rapida), perché il
  circuito che generalizza ha una norma dei pesi più bassa di quella del
  circuito che memorizza. Ne segue che l'ipotesi implicita dell'arresto
  anticipato, cioè che una validazione ferma voglia dire che non c'è altro da
  imparare, è un'ipotesi. Il fenomeno è documentato su dataset
  algoritmici piccoli; su dati reali è stato indotto, in forma meno marcata, con
  un campione ridotto e pesi iniziali più grandi.
```
`````

Con questi accorgimenti alcune reti si sono imposte, una dopo l'altra: sono le
{doc}`architetture che hanno fatto la storia <architetture-storiche>`.

[^momentum-pytorch]: Nel passare dalla formula al codice occorre attenzione:
`torch.optim.SGD` usa la convenzione classica
$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t$, senza il fattore
$(1-\beta)$. La sua $\mathbf{v}_t$ è quindi $1/(1-\beta)$ volte la nostra, e le
due forme producono la stessa traiettoria solo se si passa a `lr` il valore
$\eta\,(1-\beta)$, cioè se si divide il learning rate per $10$ quando
$\beta=0{,}9$. A parità di learning rate, di conseguenza, il passo di PyTorch è
dieci volte più lungo. Qui si adotta la media mobile esponenziale perché è la
stessa che si ritrova in Adam.

[^adam-convergenza]: Che i valori di default funzionino, però, non è un
    teorema. La dimostrazione di convergenza dell'articolo originale di Adam è
    errata: Reddi, Kale e Kumar {cite}`reddi2018convergence` costruiscono un
    problema convesso in una sola variabile su cui Adam converge al punto
    peggiore del dominio invece che all'ottimo. Il rimedio che propongono,
    AMSGrad, conserva il massimo storico del secondo momento ed è disponibile
    come `torch.optim.Adam(amsgrad=True)`. Nella pratica, però, Adam resta il
    default: funziona, anche se non si sa dimostrare che debba funzionare.
