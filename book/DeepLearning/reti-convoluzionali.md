---
titolo_ricerca: "Reti convoluzionali: filtri che scorrono"
descrizione: "Come funziona una rete convoluzionale (CNN): il filtro che scorre
  sull'immagine, i pesi condivisi, il pooling e l'architettura tipica."
---
# Reti convoluzionali (CNN)

Per un computer una fotografia è una tabella di numeri: uno per ogni pixel, o
tre se la foto è a colori. Prendi la foto di un gatto e spostala di dieci pixel
a destra. Per te è ancora lo stesso gatto; nella tabella, invece, quasi nessun
numero è rimasto al suo posto, e una rete costruita come quelle del
{doc}`capitolo sulle reti neurali </RetiNeurali/overview>` riceve un ingresso
del tutto nuovo.

Lo stesso accade alla rete con cui il {doc}`capitolo su PyTorch
</PyTorch/moduli>` riconosceva le cifre scritte a mano. Quella rete srotolava
la griglia di 28 per 28 pixel in una fila di 784 numeri e la passava a strati
densi: per quella rete, una cifra spostata di due pixel diventa una fila di
numeri diversa.

Le **reti convoluzionali** (Convolutional Neural Networks, CNN) sono nate
proprio per colmare questa distanza fra come *noi* vediamo un'immagine e come
la vede una rete neurale ordinaria. L'idea parte dagli esperimenti di Hubel e
Wiesel sulla corteccia del gatto, e prende forma nel *Neocognitron* di
Fukushima {cite}`fukushima1980neocognitron`, una rete a strati che imita la
catena di neuroni rivelatori trovata in quegli esperimenti. Arriva a
maturazione con la LeNet-5 di Yann LeCun e colleghi (1998)
{cite}`lecun1998gradient`, il programma che riconosceva le cifre scritte a
mano in un sistema di lettura degli assegni bancari.

## Perché uno strato denso non basta

Lo strato che conosciamo già è quello in cui ogni neurone riceve tutti i numeri
prodotti dallo strato precedente. Si chiama strato **denso**
(*fully-connected*), e così erano fatte tutte le reti del capitolo sulle reti
neurali. Sulle immagini, però, funziona male, e tanto peggio quanto più
numerosi sono i pixel. Le ragioni sono due: il numero di pesi da imparare
cresce con i pixel fino a diventare ingestibile, e lo strato tratta la stessa
forma come due cose diverse a seconda di *dove* si trova nell'immagine.

`````{tab} Elementare

Uno strato denso collega *ogni* pixel a *ogni* neurone, e su una foto questo è
uno spreco. Una foto a colori di 256×256 pixel, ad esempio, non contiene 65.536
numeri ma il triplo, perché ogni pixel ne porta tre, uno per il rosso, uno per
il verde e uno per il blu: $256 \times 256 \times 3$ fa 196.608, quasi 200.000.
Uno strato denso con 1000 neuroni ha un peso per ogni coppia formata da un
numero in ingresso e da un neurone, cioè $196.608 \times 1000$ pesi: quasi 200
milioni di numeri da imparare, soltanto per il primo strato.

Sono troppi, perché con tanti numeri da regolare la rete può imparare a memoria
le foto che le mostri, invece dei tratti che hanno in comune: sulle foto già
viste va benissimo, e alla prima foto nuova sbaglia.

C'è poi un secondo problema, più profondo. Se la rete impara a riconoscere un
occhio quando compare in alto a sinistra, non sa nulla dello stesso occhio in
basso a destra: per lei sono due cose diverse, perché occupano posizioni
diverse e quindi passano per pesi diversi. [Le manca l'idea che *un motivo è lo
stesso ovunque appaia*]{.pt-matita}.

`````

`````{tab} Superiore

Uno strato *fully-connected* con $h$ unità, applicato a un input
$\mathbf{x}\in\mathbb{R}^{D}$, richiede $h\cdot D$ pesi. Per un'immagine RGB
$256\times256$ si ha $D = 256\cdot256\cdot3 \approx 1{,}97\times10^{5}$, e con
$h=1000$ servono circa $2\times10^{8}$ parametri, un numero che espone il
modello all’*overfitting*.

Soprattutto, lo strato denso non è **equivariante alla traslazione**: un
pattern spostato di un vettore $\boldsymbol{\Delta}$ attiva pesi diversi,
perché cambia l'indice della componente in cui si trova. [Le CNN recuperano
l'equivarianza grazie alla sola condivisione dei pesi]{.pt-matita}: se l'input
si sposta, l'attivazione si sposta con lui.

L'equivarianza vale all'interno dell'immagine, con due riserve. La prima
riguarda il bordo: il *padding* di zeri la rompe, perché lì il motivo perde i
contributi che cadono fuori dall'immagine. La seconda riguarda il passo del
filtro (lo *stride*): con un passo maggiore di uno, l'equivarianza vale solo
per gli spostamenti multipli del passo.

La condivisione dei pesi è uno dei due vincoli della convoluzione. L'altro, la
connettività locale, da solo non garantisce né l'equivarianza né il numero
ridotto di parametri. Uno strato *locally connected*, che guarda una finestra
piccola ma con pesi diversi in ogni posizione, non è equivariante, e i suoi
parametri crescono con il numero delle posizioni. Il numero di parametri
indipendente dalla risoluzione deriva quindi dalla condivisione dei pesi.

L'equivarianza, infine, non va confusa con l'invarianza, una proprietà diversa
(la risposta non cambia affatto) che la convoluzione non possiede. Semmai è la
testa della rete a introdurla, con il *global average pooling* di Network in
Network, descritto nelle {doc}`Architetture storiche <architetture-storiche>`.

`````

## La convoluzione: un filtro che scorre

Il cuore della rete è la **convoluzione**, un'operazione in cui un piccolo
filtro (o *kernel*), di solito $3\times3$, scorre su tutta l'immagine. In ogni
posizione il filtro si sovrappone alla porzione di immagine sottostante: i
valori si moltiplicano a due a due e i prodotti si sommano in *un* numero solo,
che è il prodotto scalare fra la porzione e il filtro. Quel numero è alto dove
la porzione ha la forma del **motivo** che il filtro codifica, ad esempio un
bordo verticale, una macchia di colore o una trama.

Nessuno scrive a mano i nove numeri di un filtro $3\times3$: sono pesi come
tutti gli altri della rete, e i loro valori si fissano durante l'addestramento.

```{figure} ../figures/convoluzione.svg
:name: fig-convoluzione
:alt: Un filtro 3x3 evidenziato su una porzione di una griglia di ingresso 5x5; una freccia collega la regione alla singola casella corrispondente della mappa dei risultati.
:width: 85%

Il filtro (o *kernel*) di $3\times3$ copre nove caselle dell'immagine per
volta: ciascuno dei nove valori si moltiplica per il peso corrispondente, i
prodotti si sommano, e il totale diventa una casella della mappa dei risultati,
la *feature map*. Facendo scorrere la finestra si riempie l'intera mappa.
```

Come mostra la {numref}`fig-convoluzione`, il filtro guarda una sola finestra
per volta, ma è lo *stesso* filtro a visitare ogni angolo dell'immagine.

`````{tab} Elementare

Uno stampino traforato con nove caselle scorre su una pagina a quadretti. Ogni
quadretto della pagina contiene un numero, e accanto a ogni casella dello
stampino ne è scritto un altro. In ogni punto guardi i nove quadretti che si
vedono attraverso le caselle, moltiplichi il numero di ciascuno per quello
scritto accanto alla sua casella e sommi i nove prodotti. Ottieni così un
totale solo, e lo scrivi su un foglio nuovo.

Dai nove numeri dello stampino dipende che cosa trova, e la rete li impara.
All'inizio sono presi a caso e lo stampino non trova niente; con gli esempi,
però, diventa un rivelatore di bordi o di macchie.

Mentre scorre, lo stampino non cambia mai: i suoi numeri sono gli stessi in
tutti i punti della pagina. Per questo, [se sa trovare un bordo, lo trova
ovunque nell'immagine, in alto come in basso]{.pt-matita}. Inoltre ogni totale
finisce sul foglio nuovo nel punto corrispondente: se sposti il bordo di due
quadretti, si sposta di due quadretti anche il segno che lo indica. È proprio
questo che mancava allo strato denso.

`````

`````{tab} Superiore

In due dimensioni, con input $I$ e kernel $K$, l'operazione (tecnicamente una
*cross-correlazione*, secondo la convenzione delle librerie di deep learning) è

$$
S(i,j) = \sum_{m}\sum_{n} I(i+m,\, j+n)\; K(m,n).
$$

In questa formula $S(i,j)$ è il valore della mappa di uscita in posizione
$(i,j)$, e gli indici $m,n$ percorrono le celle del kernel. Si noti che $K$
*non dipende da $(i,j)$*: il filtro è lo stesso in ogni posizione, e
l'equivarianza deriva interamente da questo fatto.

La dimostrazione richiede un solo passaggio. Sia $T_{\boldsymbol{\Delta}}$ la
traslazione di $\boldsymbol{\Delta} = (\Delta_1, \Delta_2)$, definita da
$(T_{\boldsymbol{\Delta}} I)(i,j) = I(i-\Delta_1,\, j-\Delta_2)$; allora

$$
\begin{aligned}
\sum_{m}\sum_{n} (T_{\boldsymbol{\Delta}} I)(i+m,\, j+n)\,K(m,n)
&= \sum_{m}\sum_{n} I(i-\Delta_1+m,\, j-\Delta_2+n)\,K(m,n)\\
&= S(i-\Delta_1,\, j-\Delta_2),
\end{aligned}
$$

cioè [filtrare l'immagine traslata dà la mappa traslata]{.pt-matita}. Il
passaggio usa due fatti: $K$ è lo stesso in $(i,j)$ e in $(i-\Delta_1,
j-\Delta_2)$, e la somma corre su tutto il piano. Su un'immagine finita,
quindi, l'uguaglianza vale lontano dal bordo, e con uno stride $s$ vale solo
per gli spostamenti multipli di $s$.

La convoluzione in senso stretto, $\sum_m\sum_n I(i-m,\,j-n)\,K(m,n)$,
differisce dalla cross-correlazione solo perché il kernel è ribaltato; poiché
la rete impara $K$, la differenza è ininfluente. Con più canali in ingresso (ad
esempio RGB), $F$ filtri, un bias per filtro e una funzione di attivazione $g$
(di solito la ReLU), la formula diventa

$$
a_{f,i,j} = g\!\left( b_f + \sum_{c}\sum_{m}\sum_{n}
K_{f,c,m,n}\; I_{c,\,i+m,\,j+n} \right).
$$

Nella formula l'indice $f$ numera i filtri, e quindi le mappe in uscita, e $c$
i canali d'ingresso; $K_{f,c,m,n}$ è il peso del filtro $f$ per il canale $c$
e la posizione $(m,n)$, e $a_{f,i,j}$ è l'attivazione risultante. Il kernel ha
dunque quattro indici. Il numero $C$ dei canali d'ingresso di uno strato
coincide con l’$F$ dello strato precedente, perché ogni filtro legge tutte le
mappe che arrivano, non una sola.

`````

```{figure} ../figures/convoluzione.gif
:name: fig-convoluzione-animata
:alt: "Animazione: una finestra 3x3 scorre sulle nove posizioni di un'immagine 5x5 che contiene una barra verticale; a ogni posizione si riempie la cella corrispondente della mappa 3x3, con valori -3 sulla colonna di sinistra, 0 al centro e +3 a destra."
:width: 90%

La stessa operazione in movimento, con un filtro che cerca bordi verticali e
un'immagine con una barra verticale spessa un pixel. Sotto i tre riquadri c'è
la regola scritta in simboli: moltiplica i nove valori sotto la finestra per i
nove pesi del filtro, e somma tutto.
```

I calcoli della {numref}`fig-convoluzione-animata` si possono verificare a
mano. Il filtro è formato da tre righe uguali, ciascuna con i pesi $1$, $0$,
$-1$; la barra vale $1$ e lo sfondo $0$. Quando la barra si trova sotto la
colonna destra del filtro, ogni riga contribuisce con $-1$ e le tre righe
insieme danno $-3$; quando si trova sotto la colonna sinistra, danno $+3$.
Quando è al centro, il peso che la moltiplica è $0$ e le altre due colonne
vedono solo sfondo.

Il filtro, quindi, non misura quanto la barra è chiara: misura il contrasto fra
il lato sinistro e il lato destro della propria finestra, e il segno del
risultato indica da che parte sta il chiaro. È già un abbozzo di ciò che
imparano i primi strati di una CNN.

## Campi recettivi locali e pesi condivisi

La convoluzione poggia su due principi. Il primo è il
**campo recettivo locale**: ogni casella della mappa dei risultati guarda una
finestra piccola, e non l'immagine intera. Ciascuna è infatti un neurone come
quelli del capitolo sulle reti neurali, ma con pochissimi ingressi. Il
secondo è la
**condivisione dei pesi**: lo stesso filtro si usa in ogni posizione, quindi i
pochi numeri che lo compongono vengono riutilizzati migliaia di volte.

`````{tab} Elementare

Un filtro $3\times3$ su un'immagine a colori guarda nove caselle, e di ogni
casella legge i tre numeri del colore, ciascuno con il suo peso: in tutto
$3\times3\times3 = 27$ pesi.

A questi si aggiunge un ultimo numero, sempre lo stesso, che si somma al
risultato in ogni posizione. Alza o abbassa l'intera mappa, e serve a stabilire
quanto debba essere forte la somiglianza perché il filtro dica «l'ho trovato».
Se vale $-2$, ad esempio, una finestra la cui somma fa 1 scende sotto zero, e
non produce più un risultato positivo. Si chiama *bias*, e con lui i numeri da
imparare diventano $27+1 = 28$ per filtro.

Uno stampino trova un solo motivo, quindi se ne usano tanti, tutti della stessa
forma ma con numeri diversi: uno ha imparato i bordi verticali, un altro le
macchie chiare, un altro ancora una trama.

Con 32 stampini i pesi sono $28 \times 32 = 896$, meno di mille, contro i
milioni dello strato denso; e con così pochi numeri da regolare resta molto
meno spazio per imparare le foto a memoria. Inoltre [i pesi restano 896 anche
su una foto con quattro volte i pixel]{.pt-matita}, perché lo stampino non si
allarga ma si posa in più punti; lo strato denso, invece, avrebbe richiesto
quattro volte i pesi.

Da 32 stampini escono 32 fogli, ed è così che gli strati si impilano. Lo
stampino del secondo strato non scorre su un foglio solo, ma su tutti e 32
insieme, e di ogni casella legge i 32 numeri, come quello del primo leggeva i
tre del colore. Per questo trova cose che il primo non poteva trovare: ad
esempio combina un bordo verticale e uno orizzontale, e ne ricava un angolo.

La rete impara *cosa* cercare e non *dove* perché lo stampino non cambia mai
mentre scorre. Il numero ridotto dei pesi è un secondo vantaggio, e viene dalle
due cose insieme: la finestra piccola e lo stampino che resta lo stesso.

`````

`````{tab} Superiore

Uno strato convoluzionale con $F$ filtri, kernel $k\times k$ e $C$ canali in
ingresso ha $F\,(k^2 C + 1)$ parametri, e in questa espressione la risoluzione
dell'immagine non compare: [su una foto con quattro volte i pixel le operazioni
quadruplicano, ma i pesi da imparare restano gli stessi]{.pt-matita}.

Il risparmio sui parametri, però, non si estende al calcolo. Le moltiplicazioni
sono $o^2 F k^2 C$, dove $o$ è il lato della mappa d'uscita, quindi la
risoluzione incide per intero. La riduzione di cinque ordini di grandezza
rispetto allo strato denso (da circa $2\times10^{8}$ a $896$ parametri, con
$F=32$, $k=3$ e $C=3$) riguarda i pesi; sul calcolo il vantaggio è molto più
modesto, e per questo le CNN restano costose da addestrare.

La stessa formula spiega lo schema con cui crescono le reti profonde: dimezzare
$o$ raddoppiando sia $F$ sia $C$ mantiene costanti le moltiplicazioni,
$(o/2)^2\,(2F)\,k^2\,(2C) = o^2 F k^2 C$, e ogni blocco richiede le stesse
operazioni del precedente. La condivisione dei pesi (*parameter sharing*),
infine, impone l'equivarianza traslazionale come *prior* strutturale, e così
riduce drasticamente lo spazio delle ipotesi e il rischio di overfitting.

`````

L'uscita di un filtro è una feature map, cioè una mappa che segna, punto per
punto, *dove* nell'immagine è presente il motivo cercato. Uno strato
convoluzionale produce quindi una pila di feature map, una per filtro, e lo
strato successivo le riceve come *canali* d'ingresso, nello stesso modo in cui
il primo riceve i tre colori di una foto. I primi strati imparano motivi
elementari, come bordi e angoli, mentre i più profondi li combinano in parti
sempre più astratte, come occhi, ruote e volti.

Dalla pila dipende anche la forma di un filtro: la {numref}`fig-filtro-mazzo` lo
disegna come un mazzo di griglie, una per ogni mappa che gli arriva.

```{figure} ../figures/filtro-alto-quanto-le-mappe.svg
:name: fig-filtro-mazzo
:alt: "Due pannelli affiancati mostrano lo stesso percorso a due strati diversi. A sinistra, il primo strato: tre mappe quadrate sfalsate in un mazzo, ciascuna divisa in venticinque celle, con la stessa finestra da tre per tre evidenziata nello stesso punto di tutte e tre. Una freccia porta a un mazzo di tre griglie da nove, che è il filtro, poi a un cerchio col simbolo di somma, poi a una mappa in uscita in cui una sola casella è colorata. Sotto, il conto: una griglia per ogni mappa che arriva, tre per tre per tre fa ventisette pesi, ventotto col bias, e con trentadue filtri escono trentadue mappe e trentadue per ventotto fa ottocentonovantasei pesi. A destra, lo strato dopo: identico, ma le mappe in ingresso sono trentadue, disegnate come quattro mappe più dei puntini di continuazione, e il mazzo del filtro è alto trentadue allo stesso modo; l'uscita resta una casella sola."
:width: 100%

La stessa operazione, a due strati diversi. La finestra si affaccia su tutte le
mappe che arrivano, nello stesso punto di ognuna, e i prodotti si sommano
tutti insieme in un numero solo: quindi un filtro è un mazzo di griglie alto
quanto le mappe che arrivano, tre al primo strato e trentadue al secondo.
```

## Il pooling: mappe più piccole, e cosa si guadagna

Nelle architetture classiche la convoluzione è seguita quasi sempre dal
**pooling**, che rimpicciolisce le feature map riassumendo ogni zona in un
numero solo. Molte reti recenti, invece, le rimpiccioliscono con una
convoluzione che avanza di due pixel per volta.

Il tipo più comune è il **max pooling**, che di ogni finestra, di solito
$2\times2$, conserva il valore massimo. Ad esempio, da una finestra che
contiene $1$, $7$, $3$ e $2$ esce $7$, e gli altri tre numeri si perdono.
L'alternativa è calcolare la media; la variante che fa la media dell'intera
mappa, invece che di una singola finestra, è descritta in
{doc}`Architetture storiche <architetture-storiche>`.

`````{tab} Elementare

Il max pooling è come chiedere, per ogni quadratino $2\times2$: "il motivo qui
intorno c'è?", e rispondere con il valore più forte che contiene. Non ci sono
pesi da imparare, perché la regola è una sola: «tieni il più grande».

In questo modo la mappa si dimezza in larghezza e in altezza, quindi tutti gli
strati seguenti lavorano su un quarto dei numeri. Inoltre ogni casella rimasta
ne riassume quattro, due in larghezza e due in altezza: il filtro dello strato
successivo, pur restando di nove caselle, copre quindi una porzione di
immagine larga il doppio. Fin qui i guadagni sono sicuri.

Ce n'è un altro, ma è più piccolo di quanto sembri. Se il motivo si
sposta di un pixel e resta dentro lo stesso quadratino, il massimo di quel
quadratino non cambia, e dopo il pooling la mappa è identica: lo spostamento è
stato assorbito. Se invece il motivo scavalca il confine fra due quadratini, la
mappa cambia, e anche di molto.

Su una mappa piena di valori diversi, uno spostamento di un solo pixel altera
quasi sempre il risultato. Per assorbire una parte degli spostamenti che
scavalcano il confine si può sfumare un poco la mappa prima di riassumerla, in
modo che un valore forte si spanda anche sui vicini.

[Il pooling è dunque uno scambio, e non un regalo]{.pt-matita}: si guadagnano
leggerezza e un po’ di tolleranza, e si perde precisione su dove stanno le
cose.

`````

`````{tab} Superiore

Per una regione $\mathcal{R}_{i,j}$ della feature map,

$$
y_{i,j} = \max_{(m,n)\,\in\,\mathcal{R}_{i,j}} x_{m,n}.
$$

Il pooling non ha parametri da apprendere e, poiché sottocampiona, allarga il
campo recettivo degli strati successivi. [Non si tratta però di un'aggiunta
gratuita, ma di un compromesso]{.pt-matita}: il pooling rinuncia
all'equivarianza esatta, che con finestre prese a passo 2 sopravvive solo per
gli spostamenti pari, e in cambio offre una modesta tolleranza alle
traslazioni di un pixel. Su un picco isolato spostato di un pixel, infatti, la
mappa risultante resta identica circa una volta su due, e su feature map dense
di valori diversi quasi mai.

La causa è l’*aliasing*: sottocampionare senza aver prima tolto le frequenze
alte con un filtro passa-basso ignora il teorema del campionamento, e una
traslazione di un pixel può cambiare molto l'uscita. Il fenomeno riguarda il
max pooling, il pooling medio e la convoluzione a passo due, e filtrare prima
di sottocampionare restituisce parte della tolleranza {cite}`zhang2019making`.

`````

La tolleranza agli spostamenti si può misurare, e il risultato è più modesto di
quanto si racconti di solito. Si prende una mappa, la si legge due volte, la
seconda sfalsata di un pixel, e si conta quante volte il pooling restituisce la
stessa uscita, valore per valore.

```python
import torch
from torch.nn.functional import max_pool2d

def dopo_lo_spostamento(mappa):
    """La stessa mappa letta due volte, sfalsata di un pixel, dopo il pooling."""
    return max_pool2d(mappa[..., :-1], 2), max_pool2d(mappa[..., 1:], 2)

lato = 16
uguali = 0
for riga in range(lato):                 # un picco isolato, una posizione per volta
    for colonna in range(lato):
        m = torch.zeros(1, 1, lato, lato + 1)
        m[0, 0, riga, colonna] = 1.0
        a, b = dopo_lo_spostamento(m)
        uguali += int(torch.equal(a, b))
print(f"picco isolato: identica {uguali} volte su {lato * lato}")

g = torch.Generator().manual_seed(0)     # una mappa fitta di valori tutti diversi
uguali = sum(int(torch.equal(*dopo_lo_spostamento(
                 torch.rand(1, 1, lato, lato + 1, generator=g))))
             for _ in range(200))
print(f"mappa densa:   identica {uguali} volte su 200")
```

```text
picco isolato: identica 128 volte su 256
mappa densa:   identica 0 volte su 200
```

Su un picco isolato la mappa resta identica metà delle volte, su una mappa
piena mai. Il picco, infatti, lascia la mappa invariata se lo spostamento non
gli fa scavalcare il confine fra due finestre, mentre su una mappa fitta basta
che una sola finestra cambi il suo massimo perché la mappa risultante sia
diversa.

## L'architettura tipica

Lo schema classico alterna blocchi conv → ReLU → pool, ripetuti alcune volte, e
si chiude con uno o più strati densi che trasformano le feature astratte in una
decisione, cioè nella classe dell'immagine: gatto, cane, tazza da caffè.

La ReLU sta fra il filtro e il pooling, ed è ciò che impedisce a due strati
impilati di ridursi a uno solo. Una convoluzione, infatti, è fatta di
moltiplicazioni e somme, e applicarne una al risultato di un'altra, senza
niente in mezzo, darebbe ancora moltiplicazioni e somme, cioè una convoluzione
sola, un po’ più larga. Azzerando i valori negativi, invece, [la ReLU fa sì che
il secondo strato veda qualcosa che il primo non poteva produrre]{.pt-matita}.

Lo scorrimento del filtro dipende poi da due iperparametri: lo **stride**,
cioè di quanti pixel salta la finestra a ogni passo, e il **padding**, la
cornice di zeri aggiunta ai bordi per non perdere i pixel di frontiera. Insieme
alla larghezza della finestra, e alla dilatazione quando c'è, determinano la
dimensione della mappa in uscita.

`````{tab} Elementare

Quanto è grande la mappa che esce? Se la finestra avanza di un pixel per volta
(stride 1) e attorno all'immagine si aggiunge una cornice spessa uno (padding
1), un filtro $3\times3$ restituisce una mappa grande quanto l'immagine di
partenza: da $28\times28$ pixel escono $28\times28$ risultati.

Senza la cornice ne uscirebbero $26\times26$, e il conto si fa a mente. La
finestra è larga 3, può cominciare dal primo pixel e deve finire entro il
ventottesimo, quindi le posizioni possibili sono $28 - 3 + 1 = 26$: una in meno
su ciascun lato, due in tutto. Se invece si tiene la cornice e si porta il
passo a 2, la finestra salta una posizione ogni volta e la mappa esce
dimezzata, $14\times14$.

Col passo a 2, però, la finestra non sempre arriva esattamente in fondo, e
allora bisogna scegliere. Su una striscia larga 61 quadretti, ad esempio, una
finestra da 2 come quella del pooling, che avanza di 2, ne copre 60 e ne lascia
fuori uno. A quel punto si può scartare l'ultima colonna, e i risultati sono
30, oppure tenerla con la finestra mezza fuori dal foglio, e i risultati
sono 31. Così due persone che scelgono in modo diverso si ritrovano con mappe
di dimensione diversa, convinte di aver costruito la stessa rete.

C'è anche un modo di allargare la finestra senza aggiungere caselle: le nove
caselle che legge si distanziano, una ogni due quadretti invece che attaccate.
La finestra legge sempre nove numeri, ma la porzione che copre è larga cinque
quadretti invece di tre; con la solita cornice da uno, quindi, la mappa esce
$26\times26$ invece di $28\times28$. La finestra, in altre parole, guarda più
lontano e perde più bordo. Questo accorgimento si chiama **dilatazione**.

`````

`````{tab} Superiore

La dimensione di uscita lungo un asse è

$$
o = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1,
$$

dove $n$ è la dimensione d'ingresso, $k$ quella del kernel, $p$ il padding
(uguale sui due lati; se non lo è, il $2p$ va letto come
$p_{\text{sx}} + p_{\text{dx}}$), $s$ lo stride e $\lfloor \cdot \rfloor$ la
parte intera inferiore.

Consideriamo ad esempio una rete che lavora su immagini $28\times28$, con
ingresso $n=28$, kernel $k=3$, padding $p=1$ e stride $s=1$. Si ha
$o = \lfloor(28 + 2 - 3)/1\rfloor + 1 = 28$, e la risoluzione non cambia.
L'opzione `padding="same"` sceglie appunto $p$ in modo che $o=n$, e vale a
stride 1: con uno stride maggiore PyTorch non accetta l'opzione e solleva un
errore (TensorFlow invece prende $o = \lceil n/s \rceil$, che è un'altra
convenzione).

La formula, così come è scritta, nasconde due ipotesi, e la prima riguarda la
parte intera. A stride 1 la parte intera non serve, perché dividere per uno dà
sempre un intero; conta da stride 2 in su, dove le posizioni in cui la
finestra sporgerebbe dal bordo semplicemente non si contano. Arrotondare per
difetto, però, è una convenzione, e non l'unica possibile:
`nn.MaxPool2d(..., ceil_mode=True)` arrotonda per eccesso, e tiene anche
l'ultima finestra incompleta. Con $n=61$ e $k=s=2$ la prima convenzione dà
$30$ e la seconda $31$, e due reti che sembrano uguali si ritrovano con mappe
di dimensione diversa.

La seconda ipotesi è una dilatazione pari a 1, cioè un filtro i cui pesi
guardano pixel adiacenti. Con dilatazione $d$ i pesi si distanziano fra loro e
il filtro copre $d(k-1)+1$ pixel invece di $k$, quindi

$$
o = \left\lfloor \frac{n + 2p - d(k-1) - 1}{s} \right\rfloor + 1 .
$$

Con $n=28$, $k=3$, $p=1$, $s=1$ e $d=2$ l'uscita è $26$ e non $28$, perché un
filtro $3\times3$ dilatato di due è largo cinque pixel, e sui bordi perde
quanto un filtro $5\times5$.

`````

In PyTorch l'intera architettura si scrive in poche righe.

```python
import torch
from torch import nn

model = nn.Sequential(
    # blocco 1: 32 filtri 3x3, mappe grandi come l'input
    nn.Conv2d(1, 32, 3, padding="same"), nn.ReLU(),
    nn.MaxPool2d(2),
    # blocco 2: più filtri man mano che le mappe rimpiccioliscono.
    # Il primo numero è 32: ogni filtro di questo strato legge tutte
    # e 32 le mappe che escono dal blocco di sopra.
    nn.Conv2d(32, 64, 3, padding="same"), nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),                  # srotola la pila in una fila di numeri
    nn.Linear(64 * 7 * 7, 10),     # 10 classi (logit)
)

# quattro immagini in scala di grigi da 28x28: (immagini, canali, righe, colonne)
x = torch.zeros(4, 1, 28, 28)
for strato in model:
    x = strato(x)
    print(f"{strato.__class__.__name__:10s} -> {tuple(x.shape)}")
```

```text
Conv2d     -> (4, 32, 28, 28)
ReLU       -> (4, 32, 28, 28)
MaxPool2d  -> (4, 32, 14, 14)
Conv2d     -> (4, 64, 14, 14)
ReLU       -> (4, 64, 14, 14)
MaxPool2d  -> (4, 64, 7, 7)
Flatten    -> (4, 3136)
Linear     -> (4, 10)
```

Le mappe si restringono (28 → 14 → 7), mentre il numero di filtri cresce
(32 → 64). La rete rinuncia così a sapere con precisione *dove* stanno le cose
e, in cambio, tiene traccia di più tipi di motivi, fino a quando le poche
posizioni rimaste bastano allo strato denso per decidere.

Questa scelta ha anche una ragione di calcolo: le moltiplicazioni di uno strato
crescono con l'area della mappa in uscita, con il numero dei filtri e con
quello dei canali in ingresso. Nelle reti più profonde, dove a ogni
dimezzamento del lato raddoppiano sia i filtri sia i canali, l'area si divide
per quattro e il prodotto fra filtri e canali si moltiplica per quattro, quindi
ogni blocco costa quanto il precedente.

Un dettaglio proprio di PyTorch: `nn.Flatten()` srotola la pila di mappe in
un'unica fila di numeri, e lo strato denso finale, che in PyTorch si chiama
`nn.Linear`, deve sapere quanti numeri riceve (qui $64 \cdot 7 \cdot 7 = 3136$,
la penultima riga dell'uscita). Quel calcolo spetta a chi progetta la rete, a
meno di usare `nn.LazyLinear`, che ricava il numero degli ingressi dalla prima
chiamata.

## Lo stesso calcolo con meno moltiplicazioni

Il numero di moltiplicazioni di una convoluzione $3\times3$ sembra fissato:
nove per ogni casella della mappa, per ogni filtro e per ogni canale. Per i
filtri piccoli, però, le librerie che eseguono le convoluzioni su una
{doc}`GPU </GPU/overview>` possono usare l’**algoritmo di Winograd**, che
ottiene lo stesso risultato, a parte gli arrotondamenti, con meno
moltiplicazioni e qualche somma in più. L'idea viene dagli algoritmi di
*filtraggio minimo* che Shmuel Winograd descrisse nel 1980
{cite}`winograd1980arithmetic`, e Andrew Lavin e Scott Gray la portarono nelle
reti convoluzionali nel 2016 {cite}`lavin2016fast`.

`````{tab} Elementare

Il trucco si vede già su una riga sola. Lo stampino di tre caselle, su una
striscia di quattro quadretti, trova posto in due punti, e con il metodo
normale servono sei moltiplicazioni, tre per posizione. Ad esempio, con i
quadretti $1, 2, 3, 4$ e i pesi $1, 2, 3$ escono $1 + 4 + 9 = 14$ e
$2 + 6 + 12 = 20$.

Le moltiplicazioni possono scendere a quattro, una per quadretto della
striscia, e meno di così non si può. Prima si preparano quattro miscele dello
stampino: il primo peso da solo, $1$; metà della somma dei tre pesi,
$(1 + 2 + 3)/2 = 3$; metà della stessa somma con il secondo peso tolto invece
che aggiunto, $(1 - 2 + 3)/2 = 1$; e l'ultimo peso da solo, $3$. Poi si
preparano quattro miscele della striscia, fatte di sole somme e differenze: il
primo quadretto meno il terzo, il secondo più il terzo, il terzo meno il
secondo e il secondo meno il quarto, cioè $-2, 5, 1, -2$.

A questo punto si fanno le moltiplicazioni: ogni miscela della striscia per la
sua miscela dello stampino, quattro in tutto, e i prodotti sono $-2, 15, 1, -6$.
Infine i risultati si ricompongono, di nuovo con somme e differenze. Il primo
risultato è la somma dei primi tre prodotti, $-2 + 15 + 1 = 14$; il secondo è
il secondo prodotto meno il terzo e meno il quarto, $15 - 1 - (-6) = 20$. Il
conto torna con qualunque striscia e qualunque stampino.

Il trucco sta nei quadretti che le due posizioni hanno in comune, il secondo e
il terzo. Il metodo normale li moltiplica due volte, una per posizione; le
miscele, invece, li sommano e li sottraggono prima di moltiplicare, e così
bastano quattro moltiplicazioni in tutto, una per quadretto della striscia.

Se si contano tutte le operazioni, però, sono aumentate: prima erano sei
moltiplicazioni e quattro somme (due per posizione), adesso sono quattro
moltiplicazioni e otto somme (quattro per le miscele della striscia, quattro
per ricomporre), senza contare le miscele dello stampino. [Il guadagno arriva
in una rete vera, dove le miscele si preparano una volta e servono molte
volte]{.pt-matita}. Le miscele di uno stampino si fanno una volta sola,
divisioni comprese, perché lo stampino non cambia mentre scorre; quelle di un
pezzo d'immagine servono a tutti gli stampini che ci passano sopra, uno per
ogni foglio che esce.

Anche l'ultimo passo, la ricomposizione che dai quattro prodotti ricava 14 e
20, si può rimandare. Uno stampino del secondo strato legge insieme i 32 fogli
usciti dallo strato precedente: invece di ricomporre 32 volte, si sommano
prima, posto per posto, i prodotti di tutti i fogli, e si ricompone una volta
sola il totale. Alla fine restano quasi soltanto le moltiplicazioni, che nei
chip costano più delle somme.

Sull'immagine lo stesso procedimento si applica lungo le righe e lungo le
colonne. Un pezzo di quattro quadretti per quattro dà i quattro risultati di un
quadratino di due per due, e invece di nove moltiplicazioni per ciascuno dei
quattro risultati, trentasei in tutto, ne bastano sedici, di nuovo una per
quadretto del pezzo. Con pezzi più grandi il risparmio cresce ancora.

In cambio si perde precisione, perché un computer tiene di ogni numero un
numero fisso di cifre e arrotonda il resto. Con le nostre metà tutto torna
esatto, ma le miscele dei pezzi più grandi (quattro risultati consecutivi, che
con uno stampino da tre richiedono sei quadretti) usano numeri come $8$ e un
ventiquattresimo. Quando le cifre sono poche, un arrotondamento di un millesimo
su una miscela moltiplicata per $8$ torna nel risultato come otto millesimi.
Per questo i pezzi restano piccoli; un'altra ragione è che le miscele di un
pezzo grande richiedono così tante somme da consumare il risparmio.

Il trucco, inoltre, richiede uno stampino piccolo che avanza di un quadretto
alla volta, perché se salta di due le posizioni vicine hanno meno quadretti in
comune. Quando i passi sono lunghi o gli stampini grandi, il calcolo si spezza
prima in pezzi di quel tipo; per gli stampini grandi, in alternativa, si usa
un altro trucco, che scompone immagine e stampino in onde.

`````

`````{tab} Superiore

Sia $F(m, r)$ il calcolo di $m$ uscite consecutive di un filtro a $r$
coefficienti (è il $k$ della formula delle dimensioni; $r$ è la lettera di
Lavin e Gray), che in modo diretto richiede $mr$ moltiplicazioni. Winograd
dimostrò che ne bastano $m + r - 1$, una per ciascun valore d'ingresso che le
$m$ uscite leggono, e che non si può fare con meno
{cite}`winograd1980arithmetic`.

La costruzione passa per la moltiplicazione di polinomi. L'algoritmo di Toom e
Cook moltiplica un polinomio di grado $m - 1$ per il filtro, letto come
polinomio di grado $r - 1$: valuta i due polinomi in $m + r - 1$ punti,
moltiplica i valori e torna ai coefficienti per interpolazione. Il calcolo
$F(m, r)$ ne è la trasposta {cite}`lavin2016fast`, e i ruoli si scambiano: il
filtro si valuta nei punti ($\mathbf{G}$), l'ingresso passa per la trasposta
dell'interpolazione ($\mathbf{B}^\top$) e l'uscita per la trasposta della
valutazione ($\mathbf{A}^\top$). Le tre matrici sono fissate a meno di un
fattore costante per ciascun punto, che si può spostare da una matrice
all'altra.

Per $F(2,3)$, ad esempio, i punti sono $0$, $1$, $-1$ e $\infty$. In forma
matriciale, con $\mathbf{d} \in \mathbb{R}^{4}$ il pezzo d'ingresso,
$\mathbf{g} \in \mathbb{R}^{3}$ il filtro e $\mathbf{y} \in \mathbb{R}^{2}$ le
due uscite,

$$
\begin{gathered}
\mathbf{y} = \mathbf{A}^\top\big[(\mathbf{G}\mathbf{g}) \odot (\mathbf{B}^\top \mathbf{d})\big],
\\[6pt]
\mathbf{B}^\top = \begin{pmatrix} 1 & 0 & -1 & 0\\ 0 & 1 & 1 & 0\\ 0 & -1 & 1 & 0\\ 0 & 1 & 0 & -1 \end{pmatrix},\;
\mathbf{G} = \begin{pmatrix} 1 & 0 & 0\\ \tfrac12 & \tfrac12 & \tfrac12\\ \tfrac12 & -\tfrac12 & \tfrac12\\ 0 & 0 & 1 \end{pmatrix},\;
\mathbf{A}^\top = \begin{pmatrix} 1 & 1 & 1 & 0\\ 0 & 1 & -1 & -1 \end{pmatrix},
\end{gathered}
$$

dove $\odot$ è il prodotto elemento per elemento, l'unico punto in cui dati e
pesi si moltiplicano fra loro. Le trasformazioni, infatti, moltiplicano
soltanto per costanti note: $\tfrac12$ e, per tessere (*tile*) più grandi, $4$,
$-5$, $8$. Il teorema, invece, riguarda il prodotto fra dato e peso.

In due dimensioni lo schema si annida. Siano $\mathbf{K}$ il filtro $r\times r$
e $\mathbf{D}$ il pezzo d'ingresso $(m+r-1)\times(m+r-1)$; la tessera d'uscita
$m\times m$ è
$\mathbf{Y} = \mathbf{A}^\top\big[(\mathbf{G}\mathbf{K}\mathbf{G}^\top) \odot
(\mathbf{B}^\top\mathbf{D}\mathbf{B})\big]\mathbf{A}$, e il calcolo
$F(m\times m, r\times r)$ richiede $(m + r - 1)^2$ moltiplicazioni invece di
$m^2 r^2$: $16$ contro $36$ per $F(2\times2, 3\times3)$, cioè un fattore
$2{,}25$, e $36$ contro $144$ per $F(4\times4, 3\times3)$, cioè un fattore $4$.

[Il guadagno resta anche con molti canali, perché le trasformazioni si
ammortizzano]{.pt-matita}. Sia $\mathbf{U}_{f,c} =
\mathbf{G}\mathbf{K}_{f,c}\mathbf{G}^\top$, calcolata una volta per filtro, e
sia $\mathbf{V}_{c,p} = \mathbf{B}^\top\mathbf{D}_{c,p}\mathbf{B}$, calcolata
una volta per tessera $p$ e canale e condivisa da tutti i filtri. La somma sui
canali si fa allora nel dominio trasformato, $\mathbf{Y}_{f,p} =
\mathbf{A}^\top\big[\sum_c
\mathbf{U}_{f,c}\odot\mathbf{V}_{c,p}\big]\mathbf{A}$, e la trasformazione
all'indietro si esegue una volta per filtro e tessera.

In particolare, per ciascuna delle $(m+r-1)^2$ posizioni $\xi$ della tessera
trasformata, la somma $\sum_c U^{(\xi)}_{f,c} V^{(\xi)}_{c,p}$ è un prodotto
fra una matrice $F\times C$ e una $C\times P$; qui $F$, senza argomenti, è il
numero di filtri, come nella formula dei parametri, e $P$ il numero di tessere
di tutte le immagini del batch (la $p$ che le numera non è il padding). Di
conseguenza la convoluzione diventa $(m+r-1)^2$ moltiplicazioni fra matrici
indipendenti {cite}`lavin2016fast`, cioè il
{doc}`GEMM </GPU/gemm-e-tensor-core>` che una GPU sa fare meglio di ogni altra
cosa.

I limiti derivano dalla costruzione stessa, e il primo è la precisione. Per
$F(4,3)$ i punti di interpolazione diventano $0, \pm1, \pm2, \infty$, nelle
matrici compaiono $8$ e $1/24$, e l'errore di arrotondamento delle
trasformazioni cresce con $m$, tanto più quando i numeri hanno poche cifre. C'è
poi il costo: le somme e i prodotti per costante delle trasformazioni crescono
col quadrato della tessera, e per tessere grandi erodono il risparmio sulle
moltiplicazioni {cite}`lavin2016fast`. Per queste due ragioni le tessere
restano piccole.

Anche il passo pone un vincolo. La costruzione presuppone uscite consecutive,
cioè stride $1$, perché il risparmio nasce dal fatto che le finestre di due
uscite vicine si sovrappongono per $r - 1$ valori. Uno stride $s > 1$ si
riconduce al caso base separando ingresso e filtro secondo il resto dell'indice
modulo $s$, in convoluzioni a stride $1$ con filtri più corti, e il risparmio
si riduce {cite}`huang2020dwm`.

Infine conta la dimensione del filtro. Con $r = 1$ non c'è niente da
risparmiare, perché $m + r - 1 = mr$, mentre per filtri grandi le tessere
trasformate diventano grandi e mal condizionate; conviene allora spezzare il
filtro in pezzi piccoli, nello stesso modo, o passare alla convoluzione tramite
trasformata di Fourier {cite}`mathieu2014fast`.

`````

La {numref}`fig-miscele-di-winograd` ripercorre in quattro tempi l'esempio
della striscia.

```{figure} ../figures/miscele-di-winograd.svg
:name: fig-miscele-di-winograd
:alt: "Animazione in quattro tempi. In alto una striscia di quattro caselle teal con 1, 2, 3, 4 e uno stampino di tre caselle terracotta con 1, 2, 3. Poi compaiono quattro coppie di caselle: le miscele della striscia, meno 2, 5, 1 e meno 2, fatte di sole somme e differenze, accanto alle miscele dello stampino, 1, 3, 1 e 3. Poi, sotto ogni coppia, un cerchio ocra con il prodotto: meno 2, 15, 1 e meno 6, e la scritta quattro moltiplicazioni, il conto diretto ne fa sei. Infine le due uscite: meno 2 più 15 più 1 fa 14, e 15 meno 1 meno meno 6 fa 20."
:width: 92%

Due uscite di un filtro da tre pesi su una striscia di quattro valori. Le
miscele del filtro si preparano una volta sola, quelle della striscia sono fatte
di sole somme e differenze, e le moltiplicazioni sono quattro; la
ricomposizione dà $14$ e $20$, come il metodo diretto con sei moltiplicazioni.
```

Il programma ripete prima i calcoli della striscia. Poi applica un filtro
$3\times3$ a un'immagine di $64$ canali in quattro modi: due diretti, che
differiscono solo per l'ordine in cui sommano i prodotti, e due alla Winograd,
a pezzi (le *tessere*) di quattro e di sei valori per lato. Il primo dei due
modi alla Winograd si scrive $F(2\times2, 3\times3)$, che si legge «uscite a
quadrati di due per due, filtro di tre per tre», e il secondo
$F(4\times4, 3\times3)$.

Di ogni modo si misura l'errore. Tutti i numeri in gioco, cioè i dati, le
*trasformazioni* (le miscele della figura) e le somme, si rappresentano prima
con 32 bit e poi con 16 bit (`float32` e `float16`, con circa sette e circa tre
cifre significative), e il risultato si confronta con lo stesso calcolo fatto
a 64 bit. L'errore è relativo: lo scarto più grande diviso per il valore più
grande.

L'ordine delle somme conta, perché in virgola mobile l'addizione {doc}`non è
associativa </Matematica/analisi-numerica>`. A 16 bit, ad esempio, oltre
$2048$ i numeri rappresentabili vanno di due in due, quindi $2048 + 1 + 1$
calcolato da sinistra resta $2048$ ($2049$ non si può scrivere, e
l'arrotondamento lo riporta a $2048$), mentre $1 + 1 + 2048$ fa $2050$. Per
questo il programma somma in un ordine fissato, un'operazione elemento per
elemento alla volta, e gli arrotondamenti sono gli stessi su qualunque
processore.

```python
import numpy as np

# F(2,3): due uscite di un filtro da tre pesi con quattro moltiplicazioni
BT2 = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]])
G2 = np.array([[1, 0, 0], [1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [0, 0, 1]])
AT2 = np.array([[1, 1, 1, 0], [0, 1, -1, -1]])
# F(4,3): quattro uscite con sei moltiplicazioni (le matrici di Lavin e Gray)
BT4 = np.array([[4, 0, -5, 0, 1, 0], [0, -4, -4, 1, 1, 0], [0, 4, -4, -1, 1, 0],
                [0, -2, -1, 2, 1, 0], [0, 2, -1, -2, 1, 0], [0, 4, 0, -5, 0, 1]])
G4 = np.array([[1/4, 0, 0], [-1/6, -1/6, -1/6], [-1/6, 1/6, -1/6],
               [1/24, 1/12, 1/6], [1/24, -1/12, 1/6], [0, 0, 1]])
AT4 = np.array([[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0],
                [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1]])

d, g = np.array([1., 2, 3, 4]), np.array([1., 2, 3])
print("diretta :", [float(d[i:i + 3] @ g) for i in range(2)], "con 6 moltiplicazioni")
print("Winograd:", [float(v) for v in AT2 @ ((G2 @ g) * (BT2 @ d))], "con 4 moltiplicazioni")
h = np.float16  # a 16 bit, oltre 2048 i numeri vanno di due in due
print("a 16 bit: 2048 + 1 + 1 =", float(h(2048) + h(1) + h(1)),
      "  1 + 1 + 2048 =", float(h(1) + h(1) + h(2048)))

# Da qui in poi solo operazioni elemento per elemento, in un ordine fissato:
# gli errori di arrotondamento non dipendono dal processore che fa i conti.
def per(M, X):
    """M @ X lungo il penultimo asse di X, sommando nell'ordine degli indici."""
    righe = []
    for i in range(M.shape[0]):
        somma = M[i, 0] * X[..., 0, :]
        for j in range(1, M.shape[1]):
            somma = somma + M[i, j] * X[..., j, :]
        righe.append(somma)
    return np.stack(righe, axis=-2)

def trasforma(M, X):                                  # M X M^T sugli ultimi due assi
    return np.swapaxes(per(M, np.swapaxes(per(M, X), -1, -2)), -1, -2)

def diretta(img, filt, tipo, per_canale=False):
    """Nove prodotti per canale; di default li somma tutti in una catena sola,
    con per_canale=True somma prima i nove di ogni canale e poi i canali."""
    img, filt = img.astype(tipo), filt.astype(tipo)
    C, H, W = img.shape
    uscita = np.zeros((H - 2, W - 2), tipo)
    for c in range(C):
        parziale = np.zeros((H - 2, W - 2), tipo) if per_canale else uscita
        for a in range(3):
            for b in range(3):
                parziale = parziale + img[c, a:a + H - 2, b:b + W - 2] * filt[c, a, b]
        uscita = uscita + parziale if per_canale else parziale
    return uscita

def winograd(img, filt, BT, G, AT, tipo):
    """Convoluzione 3x3 a tessere m x m: filtro e tessere trasformati, prodotto
    elemento per elemento sommato sui canali, trasformazione all'indietro."""
    BT, G, AT = BT.astype(tipo), G.astype(tipo), AT.astype(tipo)
    img, filt = img.astype(tipo), filt.astype(tipo)
    C, H, W = img.shape
    m, t = AT.shape[0], BT.shape[0]
    n = (H - 2) // m                                   # tessere per lato
    tessere = np.stack([np.stack([img[:, i * m:i * m + t, j * m:j * m + t]
                                  for j in range(n)], axis=1) for i in range(n)], axis=1)
    U = trasforma(G, filt)                             # una volta per filtro
    V = trasforma(BT, tessere)                         # una volta per tessera
    somma = U[0][None, None] * V[0]
    for c in range(1, C):                              # la somma sui canali
        somma = somma + U[c][None, None] * V[c]
    Y = trasforma(AT, somma)                           # n x n tessere di m x m uscite
    return Y.transpose(0, 2, 1, 3).reshape(n * m, n * m)

rng = np.random.default_rng(0)
img, filt = rng.normal(size=(64, 26, 26)), rng.normal(size=(64, 3, 3))  # 64 canali
esatta = diretta(img, filt, np.float64)
print(f"\n{'':14}{'moltipl. per uscita':>21}{'errore float32':>16}{'errore float16':>16}")
for nome, per_uscita, calcolo in [
        ("diretta", 9, lambda tipo: diretta(img, filt, tipo)),
        ("per canale", 9, lambda tipo: diretta(img, filt, tipo, per_canale=True)),
        ("F(2x2, 3x3)", 16 / 4, lambda tipo: winograd(img, filt, BT2, G2, AT2, tipo)),
        ("F(4x4, 3x3)", 36 / 16, lambda tipo: winograd(img, filt, BT4, G4, AT4, tipo))]:
    errori = [np.abs(calcolo(tipo) - esatta).max() / np.abs(esatta).max()
              for tipo in (np.float32, np.float16)]
    print(f"{nome:14}{per_uscita:21.2f}{errori[0]:16.1e}{errori[1]:16.1e}")
```

```text
diretta : [14.0, 20.0] con 6 moltiplicazioni
Winograd: [14.0, 20.0] con 4 moltiplicazioni
a 16 bit: 2048 + 1 + 1 = 2048.0   1 + 1 + 2048 = 2050.0

                moltipl. per uscita  errore float32  errore float16
diretta                        9.00         6.4e-07         6.2e-03
per canale                     9.00         2.4e-07         1.9e-03
F(2x2, 3x3)                    4.00         3.2e-07         2.5e-03
F(4x4, 3x3)                    2.25         2.9e-06         2.9e-02
```

Nella tabella `6.4e-07` si legge $6{,}4\cdot10^{-7}$, cioè $6{,}4$ diviso dieci
milioni, e `2.9e-02` vale quasi il $3\,\%$. Le moltiplicazioni per casella
scendono da $9$ a $4$ e a $2{,}25$, e l'errore cresce con la dimensione della
tessera: sia in `float32` sia in `float16`, $F(4\times4, 3\times3)$ sbaglia
circa dieci volte più di $F(2\times2, 3\times3)$.

Le due versioni dirette, invece, mostrano l'effetto dell'ordine delle somme.
Quella che somma tutti i $576$ prodotti ($64$ canali per $9$ pesi) in una
catena sola sbaglia più di $F(2\times2, 3\times3)$, come nelle misure di Lavin
e Gray in `float32`; sommando prima i nove prodotti di ogni canale e poi i $64$
canali, la stessa convoluzione diretta torna a essere la più precisa della
tabella, di poco davanti a $F(2\times2, 3\times3)$.

In tutti e due i casi le somme sono $575$, ma nella catena unica il primo
prodotto le attraversa tutte, mentre sommando per canale ne attraversa al più
$8 + 63 = 71$, e ogni somma aggiunge il suo arrotondamento. Per la stessa
ragione la {doc}`precisione mista </GPU/gemm-e-tensor-core>` tiene gli
ingressi a 16 bit e l’*accumulo*, cioè il totale che raccoglie i prodotti uno
dopo l'altro, a 32 bit.

L'errore di Winograd, quindi, dipende da dove si arrotonda. Se anche le
trasformazioni sono a 16 bit, come nel programma, le tessere grandi sbagliano
di più; Lavin e Gray, con i soli dati a 16 bit e le operazioni a 32 bit,
trovano invece tutti gli algoritmi alla pari, perché lì domina l'arrotondamento
dei dati, e le trasformazioni non lo peggiorano {cite}`lavin2016fast`.

## Lo stesso calcolo con meno spostamenti

L'algoritmo di Winograd riduce le moltiplicazioni. Su un chip costruito per le
reti, però, il costo maggiore è lo spostamento dei numeri, che consuma più
energia della loro moltiplicazione, come si è visto per gli
{doc}`array sistolici </GPU/gemm-e-tensor-core>`. In un array sistolico ogni
elemento di calcolo tiene fermo un peso o un totale e lo riusa: per un prodotto
fra matrici questo basta.

Una convoluzione offre più occasioni di riuso: lo stesso peso serve in tutte le
posizioni dell'immagine, lo stesso pixel sta sotto più posizioni del filtro, e
la stessa casella d'uscita raccoglie prodotti da più righe del filtro e da più
canali. Eyeriss, un chip costruito apposta per le reti convoluzionali da Chen,
Emer e Sze {cite}`chen2016eyeriss`, sfrutta tutti questi riusi insieme con un
modo di far scorrere i dati che i suoi autori chiamano **row stationary**, «a
riga ferma»: ogni elemento di calcolo tiene ferma una riga del filtro, come
nella {numref}`fig-row-stationary`.

```{figure} ../figures/row-stationary.svg
:name: fig-row-stationary
:alt: Una matrice di tre righe per quattro colonne di elementi di calcolo. Ogni riga della matrice riceve da sinistra una riga del filtro, che la attraversa tutta: la prima riga del filtro serve i quattro elementi della prima riga, e così via. Ogni elemento riceve anche una riga dell'immagine, e la stessa riga dell'immagine arriva a tutti gli elementi di una diagonale: la terza riga, per esempio, va all'elemento in alto nella terza colonna, a quello di mezzo nella seconda e a quello in basso nella prima. Le somme parziali scendono lungo ogni colonna, e in fondo alla colonna j esce la riga j della mappa d'uscita.
:width: 85%

Il flusso row stationary con un filtro di tre righe e una mappa d'uscita di
quattro righe: ogni elemento tiene la riga del filtro della propria fila e
riceve una riga dell'immagine, scalata di uno da una colonna all'altra. Le righe
del filtro scorrono lungo la propria fila, quelle dell'immagine si ripetono
lungo le diagonali, le somme parziali scendono per colonna, e in fondo esce una
riga della mappa d'uscita.
```

`````{tab} Elementare

Lo stampino di tre righe si può smontare nelle sue righe, e la pagina a
quadretti nelle sue. Una riga di stampino che scorre su una riga di pagina è
l'esempio della striscia visto con Winograd: dà una fila di totali, uno per
posizione. Una riga intera del foglio dei risultati, quindi, è la somma di tre
di queste file. Per la prima riga dei risultati sono la prima riga dello
stampino sulla prima riga della pagina, la seconda sulla seconda e la terza
sulla terza; per la riga successiva si scende di una riga sulla pagina.

Nel capannone degli array sistolici, con i banchi disposti a scacchiera, si dà
allora a ogni banco una riga dello stampino, e il banco la tiene per tutto il
turno: nella prima fila di banchi tutti hanno la prima riga, nella seconda fila
la seconda, nella terza la terza.

A ogni banco arriva anche una riga della pagina, scalata di uno da una colonna
all'altra, in modo che i tre banchi di una colonna vedano tre righe
consecutive. Le loro tre file di totali, sommate mentre scendono, formano una
riga del risultato, e la colonna accanto forma quella successiva. Se le pagine
sono tante, o gli stampini più d'uno, lo stesso banco tiene a portata di mano
più righe, di pagine o di stampini diversi, e le alterna.

In questo modo [ogni numero lavora molte volte senza tornare in
magazzino]{.pt-matita}: la riga di stampino serve tutta la sua fila, la riga di
pagina tutti i banchi di una diagonale, e i totali si completano passando al
banco di sotto.

Quello che conta, infatti, è la distanza da cui arriva un numero. Nelle misure
di chi ha progettato il chip, prendere un numero dal magazzino costa in energia
quanto duecento moltiplicazioni, prenderlo dal tavolo comune del chip quanto
sei, dal banco accanto quanto due e da sopra il banco stesso quanto una.

In cambio il capannone va ridisegnato per ogni strato. Uno stampino più alto
della colonna, o un numero di righe di risultato maggiore delle colonne di
banchi, va diviso in turni; i collegamenti che portano la stessa riga a più
banchi insieme vanno costruiti apposta; e lo spazio per tenere le righe sul
banco occupa una parte del chip che non fa moltiplicazioni.

`````

`````{tab} Superiore

Siano $R$ le righe del filtro ed $E$ quelle della mappa d'uscita (i nomi sono
quelli di Chen, Emer e Sze). Con passo unitario, per un canale e un filtro, la
riga $e$ dell'uscita è

$$
\mathbf{o}_e = \sum_{r=1}^{R} \mathbf{k}_r \star \mathbf{x}_{r+e-1},
$$

dove $\mathbf{k}_r$ è la riga $r$ del filtro (qui $r$ è un indice, non la
lunghezza del filtro di Winograd), $\mathbf{x}_h$ la riga $h$ della mappa
d'ingresso e $\star$ la correlazione in una dimensione, che dà una riga
d'uscita in cui ogni valore somma tanti prodotti quante sono le colonne del
filtro.

La matrice logica degli elementi ha $R$ righe ed $E$ colonne: l'elemento
$(r, e)$ tiene $\mathbf{k}_r$ nel suo register file, riceve
$\mathbf{x}_{r+e-1}$ e produce il termine $r$ della somma, che scende lungo la
colonna. Di conseguenza le righe del filtro si riusano in orizzontale, quelle
d'ingresso in diagonale ($r + e$ costante), e le somme parziali si accumulano
in verticale: è il riuso che il lavoro chiama *convolutional reuse*. Gli altri
due, il *filter reuse* (lo stesso filtro su più immagini del batch) e
l’*ifmap reuse* (la stessa mappa sotto più filtri), si ottengono intrecciando
nel register file righe di immagini, filtri e canali diversi.

Il flusso è scelto con un criterio energetico. In un processo a 65 nm, i costi
per accesso, normalizzati a una moltiplicazione-accumulo, valgono 1 per il
register file, 2 per la rete fra elementi, 6 per il buffer globale e 200 per la
DRAM. Con questi costi [il flusso minimizza l'energia complessiva del
movimento dei dati]{.pt-matita}, anziché tenere fermo un solo tipo di dato,
come fanno *weight stationary* e *output stationary*, o nessuno, come
*no local reuse*.

Sugli strati convoluzionali di AlexNet, a parità di area e di numero di
elementi, questo flusso risulta da $1{,}4$ a $2{,}5$ volte più efficiente degli
altri, e almeno $1{,}3$ volte sugli strati densi, con batch di almeno sedici
immagini.

Il chip {cite}`chen2017eyeriss` ha 168 elementi in una matrice $12 \times 14$ e
108 kB di buffer globale. Adatta la matrice logica a quella fisica,
spezzandola quando è troppo grande e replicandola quando è piccola, e la sua
rete porta la stessa riga a più elementi in multicast. I limiti sono la
mappatura, che va ricalcolata per ogni forma di strato, e l'area dei register
file e della rete, che non esegue moltiplicazioni.

`````

Il programma scompone una convoluzione con un filtro $3 \times 3$ su
un'immagine $6 \times 6$ nelle convoluzioni fra righe, la ricompone per colonne
come fa la matrice di elementi, e conta da quanti elementi è usata ogni riga.

```python
import numpy as np

rng = np.random.default_rng(0)
R, H = 3, 6                                 # filtro R x R, immagine H x H
filtro = rng.integers(-2, 3, (R, R))
immagine = rng.integers(0, 5, (H, H))
E = H - R + 1                               # righe (e colonne) della mappa d'uscita

def riga_per_riga(riga_filtro, riga_immagine):
    """Convoluzione 1D: la riga del filtro scorre sulla riga dell'immagine."""
    return np.array([riga_filtro @ riga_immagine[x:x + R] for x in range(E)])

# il banco (i, j), contando da zero, tiene la riga i del filtro e riceve la riga
# i + j dell'immagine;
# la colonna j somma i suoi R risultati e dà la riga j dell'uscita
banchi = {(i, j): riga_per_riga(filtro[i], immagine[i + j]) for i in range(R) for j in range(E)}
uscita = np.array([sum(banchi[i, j] for i in range(R)) for j in range(E)])

diretta = np.array([[(filtro * immagine[y:y + R, x:x + R]).sum() for x in range(E)]
                    for y in range(E)])
print("uguale alla convoluzione diretta:", np.array_equal(uscita, diretta))

# chi usa che cosa: ogni riga del filtro, ogni riga dell'immagine, ogni riga dell'uscita
usi_filtro = [sum(1 for (i, j) in banchi if i == r) for r in range(R)]
usi_immagine = [sum(1 for (i, j) in banchi if i + j == h) for h in range(H)]
print(f"{R} x {E} banchi; ogni riga del filtro serve {usi_filtro} banchi,"
      f" le righe dell'immagine {usi_immagine}, ogni riga d'uscita somma {R} banchi")
moltiplicazioni = E * E * R * R
print(f"{moltiplicazioni} moltiplicazioni; letture se ogni numero arriva a ogni conto:"
      f" {2 * moltiplicazioni}, se ognuno arriva una volta sola: {R * R + H * H}")
```

```text
uguale alla convoluzione diretta: True
3 x 4 banchi; ogni riga del filtro serve [4, 4, 4] banchi, le righe dell'immagine [1, 2, 3, 3, 2, 1], ogni riga d'uscita somma 3 banchi
144 moltiplicazioni; letture se ogni numero arriva a ogni conto: 288, se ognuno arriva una volta sola: 45
```

La ricomposizione coincide con la convoluzione diretta. Ogni riga del filtro
serve i quattro elementi della sua fila, e ogni riga dell'immagine ne serve da
uno a tre, tanti quante sono le posizioni del filtro che la coprono. Se ogni
numero arriva dal buffer una volta sola, e la rete del chip lo porta in
multicast a tutti gli elementi che lo usano, le 144 moltiplicazioni leggono 45
numeri invece di 288. Il conteggio considera solo pesi e ingressi, perché nel
flusso i totali parziali scendono di elemento in elemento dentro la colonna.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Uno strato denso sull'immagine intera ha troppi pesi da imparare: con foto a
  colori da 256 per 256 e mille neuroni sono quasi 200 milioni, e solo per il
  primo strato. Inoltre non ha nessuna idea che *un motivo sia lo stesso
  ovunque appaia*.
- La convoluzione fa scorrere sull'immagine un filtro piccolo e scrive su un
  foglio nuovo, punto per punto, quanto è presente il suo motivo: quel foglio
  si chiama *feature map*.
- I pesi sono pochi e si riusano in ogni punto: la rete impara cosa cercare,
  non dove. Se il motivo si sposta, si sposta con lui anche il segnale che lo
  indica.
- La dimensione della mappa che esce dipende dalla larghezza della finestra,
  da quanto salta a ogni passo (lo stride), dalla cornice attorno all'immagine
  (il padding) e, quando c'è, dalla dilatazione. Col passo a 1 e la cornice da
  uno, un filtro $3\times3$ lascia la mappa grande quanto l'immagine; col passo
  a 2 la dimezza, e quando la finestra non arriva esattamente in fondo due
  persone che scelgono in modo diverso si ritrovano con mappe diverse.
- Il max pooling tiene, di ogni quadratino, solo il valore più forte:
  rimpicciolisce le mappe e dà un po’ di tolleranza agli spostamenti minimi, in
  cambio della precisione su dove stanno le cose. L'architettura tipica alterna
  convoluzione e pooling, e si chiude con gli strati densi che decidono la
  classe.
- Lo stesso calcolo si può fare con meno moltiplicazioni (l'algoritmo di
  Winograd): mescolando prima lo stampino e il pezzo d'immagine, due risultati
  di uno stampino da tre richiedono quattro moltiplicazioni invece di sei. In
  cambio si perde precisione, e il metodo vale per stampini piccoli che
  avanzano di un quadretto.
- Anche gli spostamenti dei numeri si possono ridurre: un chip che dà a
  ogni banco una riga dello stampino fa lavorare ogni numero molte volte prima
  di rimandarlo in magazzino, da dove prenderlo costa quanto duecento
  moltiplicazioni. In cambio il capannone va ridisegnato per ogni strato.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Gli strati densi funzionano male sulle immagini, e tanto peggio quanto più
  queste sono grandi: i parametri crescono con il numero di pixel, e lo strato
  non è equivariante alla traslazione.
- La convoluzione fa scorrere un piccolo kernel che evidenzia un motivo ovunque
  compaia, e la sua uscita è una feature map.
- Con il campo recettivo locale ogni uscita dipende da una finestra piccola;
  la condivisione dei pesi dà pochi parametri, indipendenti dalla risoluzione,
  e una risposta equivariante: il motivo è riconosciuto ovunque compaia, e
  l'attivazione si sposta insieme a lui. L'invarianza è un'altra proprietà, e
  semmai è la testa della rete a introdurla (pooling globale), non la
  convoluzione.
- La dimensione d'uscita è $o = \lfloor (n + 2p - k)/s \rfloor + 1$, e con
  dilatazione $d$ il kernel copre $d(k-1)+1$ pixel invece di $k$.
  L'arrotondamento per difetto è una convenzione, non l'unica possibile
  (`ceil_mode=True` arrotonda per eccesso): con $n=61$ e $k=s=2$ le due scelte
  danno 30 e 31.
- Il max pooling riduce la risoluzione e rinuncia all'equivarianza esatta in
  cambio di una tolleranza modesta ai piccoli spostamenti (su un picco isolato
  la mappa resta identica metà delle volte, su una mappa fitta di valori
  diversi mai). L'architettura tipica alterna conv e pool e si chiude con
  strati densi.
- L'algoritmo di Winograd calcola $F(m, r)$ con $m + r - 1$ moltiplicazioni
  invece di $mr$, e $F(m\times m, 3\times3)$ con $(m+2)^2$ invece di $9m^2$
  (cioè $2{,}25$ volte meno moltiplicazioni per $m = 2$ e $4$ volte meno per
  $m = 4$); nel dominio trasformato la somma sui canali diventa un GEMM per
  posizione. L'errore e il costo delle trasformazioni crescono con $m$; la
  costruzione vale a stride $1$ e per filtri piccoli, e il resto va prima
  spezzato in convoluzioni di quel tipo.
- Il flusso row stationary di Eyeriss scompone la convoluzione in
  correlazioni fra righe: la riga del filtro resta ferma nel register file, le
  righe d'ingresso si riusano in diagonale e le somme parziali si accumulano
  in verticale. Il flusso minimizza l'energia del movimento dei dati sulla
  gerarchia DRAM (200), buffer (6), rete (2), register file (1), ma la
  mappatura va ricalcolata per ogni forma di strato.
```
`````

I due vincoli della convoluzione, una finestra sola per ogni neurone e lo
stesso filtro in ogni posizione, sono scritti nell'architettura invece di
essere lasciati all'addestramento. Riducono la flessibilità della rete, ma in
cambio per imparare servono molti meno esempi.
