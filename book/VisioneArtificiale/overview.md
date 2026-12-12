---
titolo_ricerca: "Visione artificiale: come una macchina vede"
descrizione: "Come una macchina vede le immagini: la griglia di numeri, la
  distanza fra pixel e significato, i compiti della visione e il peso dei grandi
  dataset."
---
# Visione artificiale: far vedere le macchine

```{image} ../figures/aperture/visione-artificiale.png
:class: pt-apertura only-light
:width: 100%
:alt: Una telecamera degli anni Sessanta su un treppiede, puntata su un blocco di legno.
```

```{image} ../figures/aperture/visione-artificiale-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una telecamera degli anni Sessanta su un treppiede, puntata su un blocco di legno.
```

Il *Summer Vision Project*, il piano che Seymour Papert scrisse al MIT nel
1966, prevedeva un'estate di lavoro. In quei pochi mesi un gruppo di studenti
avrebbe dovuto costruire un sistema capace di separare gli oggetti dallo sfondo
di un'immagine e di riconoscerli. Allo stesso anno risale un aneddoto più
famoso, ma meno documentato. Marvin Minsky avrebbe chiesto a un suo studente,
Gerald Sussman, di passare l'estate a collegare una telecamera a un computer e
a fargli descrivere le immagini che vedeva {cite}`szeliski2022computer`.

In tutte e due le storie l'idea di fondo era la stessa: un problema così
naturale per noi, che vediamo di continuo e senza sforzo, si poteva risolvere
in poche settimane. Mezzo secolo dopo la visione artificiale è ancora un campo
di ricerca vivo e aperto. La difficoltà era stata sottovalutata perché vedere
ci *sembra* facile: il cervello lo fa in una frazione di secondo, senza che ce
ne accorgiamo.

In questo capitolo partiamo proprio da qui, cioè da che cosa significa
«vedere» per una macchina. Poi raccontiamo una scoperta che si è affermata
davvero solo dopo il 2010: per insegnare a una macchina a vedere, il modo
migliore non è scriverle delle regole, ma mostrarle milioni di esempi. Il
modello che apprende in questo modo è la {doc}`rete convoluzionale
</DeepLearning/reti-convoluzionali>`, che nel capitolo sul deep learning ha
imparato a dire che cosa c'è in una foto. Qui la prendiamo già addestrata e la
adattiamo agli altri compiti della visione: riconoscere una categoria da pochi
esempi, dire dove si trova un oggetto, ritagliarne il contorno, ricostruire la
profondità della scena.

## Un'immagine è una griglia di numeri

Per un computer non esistono "gatti", "cieli" o "volti", ma soltanto numeri.
Prima di qualunque elaborazione, quindi, un'immagine va tradotta in una forma
che la macchina possa manipolare, e questa forma è una griglia di numeri.

`````{tab} Elementare

Una foto, per il computer, è un enorme foglio a quadretti. Ogni quadretto è un
pixel e contiene un numero, che dice quanto è chiaro o scuro quel puntino: $0$
è il nero pieno, $255$ il bianco pieno, e i valori intermedi sono le sfumature
di grigio.

Il valore massimo, $255$, dipende dal modo in cui il computer conta: a gruppi
di otto interruttori, ciascuno acceso o spento. Ogni interruttore in più
raddoppia le combinazioni possibili, quindi otto interruttori ne danno
$2 \times 2 \times 2 \times 2 \times 2 \times 2 \times 2 \times 2 = 2^8 = 256$.
Poiché si parte da zero, i valori vanno da $0$ a $255$. Una foto in bianco e
nero, dunque, non è altro che una tabella di numeri compresi fra $0$ e $255$.

In una foto a colori ogni quadretto contiene tre numeri: quanto rosso, quanto
verde e quanto blu c'è in quel punto. È la codifica **RGB**, dalle iniziali
inglesi di *red*, *green* e *blue*, e mescolando questi colori in proporzioni
diverse si ottiene qualunque tinta.

La scala da $0$ a $255$ funziona come un'unità di misura, al pari dei gradi o
dei centimetri, e si può cambiare senza modificare la foto. Dividendo ogni
numero per $255$, ad esempio, gli stessi quadretti assumono valori fra $0$ e
$1$, e il grigio di mezzo, $128$, diventa poco più di $0{,}5$.

Questo cambio di scala si fa quasi sempre prima di passare le immagini a una
rete. I suoi pesi, infatti, all'inizio hanno valori piccoli, scelti pensando a
ingressi che valgono più o meno uno: con ingressi fino a $255$, le prime somme
sarebbero centinaia di volte più grandi del previsto.

Il foglio, però, è grande: una foto di $224$ quadretti per lato, la dimensione
con cui si lavora di solito, ne contiene $224 \times 224 = 50\,176$. A colori i
numeri sono tre per quadretto, cioè $150\,528$ in tutto, per un'immagine che
sullo schermo occupa quanto un francobollo.

Viene allora la tentazione di mettere tutti questi numeri in una sola riga,
uno dopo l'altro, come in una lunghissima lista. Il danno si vede subito: nella
riga, un quadretto e quello che gli sta sotto finiscono a centinaia di posti di
distanza. [I numeri ci sono ancora tutti, ma non si sa più quale quadretto
stava accanto a quale]{.pt-matita}. Ed era l'unica informazione che li teneva
insieme: due quadretti vicini appartengono probabilmente allo stesso bordo,
allo stesso pelo, allo stesso occhio.

Il compito della visione artificiale è trovare, dentro questa griglia, le
regolarità che corrispondono a ciò che noi chiamiamo "un gatto".

`````

`````{tab} Superiore

Un'immagine si rappresenta come un tensore
$\mathbf{X} \in \mathbb{R}^{C \times H \times W}$, con gli assi nell'ordine
*channels-first* di PyTorch: canali, altezza, larghezza. Il numero di canali è
$C=1$ per le immagini in scala di grigi e $C=3$ per quelle RGB. L'elemento
$X_{c,i,j}$ è l'intensità del canale $c$ nel pixel di riga $i$ e colonna $j$;
tipicamente è un intero in $\{0,\dots,255\}$, che durante l'addestramento si
normalizza in $[0,1]$ oppure si standardizza a media nulla e varianza unitaria.

Il numero di componenti cresce rapidamente con la risoluzione: già un'immagine
modesta di formato $3 \times 224 \times 224$ (quello classico in ingresso alle
reti addestrate su ImageNet) ne contiene $150\,528$. Appiattirla in un vettore,
ignorando che i pixel vicini sono correlati, è l'errore che le {doc}`reti
convoluzionali </DeepLearning/reti-convoluzionali>`, introdotte nel capitolo
sul deep learning, evitano per costruzione.

`````

## Perché è difficile: la distanza fra pixel e significato

Fra la griglia di numeri e la parola «gatto» c'è un salto. Prima di provare a
superarlo bisogna capire in che cosa consiste, perché ogni tecnica della
visione artificiale ne affronta un aspetto preciso.

`````{tab} Elementare

Sulla vetrina del bar è appeso l'avviso di un gatto siamese smarrito, con la
sua foto e un recapito da chiamare. Nel pomeriggio sul telefono della padrona
arrivano sette foto di gatti avvistati nei dintorni, mandate da chi ha letto
l'avviso. Per il telefono ogni foto è una griglia di numeri, e la quantità di
numeri non crea difficoltà, perché un computer li elabora in pochissimo tempo.
[Il problema è che lo stesso gatto produce griglie completamente diverse da una
foto all'altra, e due gatti diversi possono produrne di molto
simili]{.pt-matita}.

Uno scatto ha un punto di vista diverso: è preso dal balcone e mostra schiena e
coda, mentre sull'avviso il gatto è ritratto di fronte. Le due griglie non
hanno un quadretto in comune.

In un altro cambia la scala: l'animale è in fondo alla strada e occupa una
manciata di quadretti; sull'avviso ne riempie migliaia.

Un terzo mostra una deformazione: il gatto è accucciato sotto una macchina. Un
animale morbido, in salto o disteso, resta lo stesso animale anche se cambia
forma.

In uno c'è un'occlusione: metà del gatto sta dietro un divano, e bisogna
riconoscerlo comunque.

Un altro è preso in controluce, con un'illuminazione diversa: i valori dei
quadretti si ribaltano. Se la foto fosse stata scattata al tramonto, invece, i
quadretti sarebbero diventati tutti più arancioni.

In un altro ancora lo sfondo è confuso: un gatto tigrato sta su un tappeto a
righe, e i confini che noi vediamo senza pensarci vanno indovinati numero per
numero.

L'ultimo mostra la variazione dentro la stessa classe: ritrae un persiano
bianco, che con il siamese dell'avviso ha in comune l'etichetta e quasi
nient'altro.

Dentro il telefono nessuno guarda le foto: ci sono solo i numeri. Per
confrontare due foto si sovrappongono i loro fogli a quadretti e si calcola,
quadretto per quadretto, la differenza fra i numeri corrispondenti. Ogni
differenza si eleva al quadrato, perché un quadretto più chiaro e uno più scuro
non si cancellino a vicenda, e alla fine si somma tutto. Il risultato è un
numero che dice quanto le due foto sono lontane.

Il telefono contiene anche un album di foto già etichettate, e la regola più
semplice è cercare la foto più vicina a quella nuova e copiarne l'etichetta.
Sui numeri grezzi questa regola sbaglia in tutti e due i sensi: due foto dello
stesso gatto, una in controluce e una al sole, risultano lontanissime, mentre
un gatto e un cane fotografati nella stessa stanza e con la stessa luce
risultano vicini. Quel calcolo, infatti, misura le luci e gli sfondi, e non i
soggetti.

Fra le sette foto manca la variazione più elementare di tutte: *dove* si trova
il gatto nell'inquadratura. Manca perché di questa variazione si occupa già la
struttura della rete convoluzionale, cioè la sua architettura. L'architettura
fa scorrere sul foglio a quadretti una piccola lente, sempre la stessa, un
quadretto alla volta, dall'angolo in alto a sinistra fino in fondo: è la
convoluzione, e la lente si chiama filtro. La lente non sa in quale punto del
foglio si trova, quindi un disegno imparato in un angolo viene riconosciuto
anche in un altro, e già questo risolve molto.

Fra uno strato e l'altro, però, la rete produce una copia più piccola del
foglio: lo divide in quadratini di pochi quadretti, e di ciascuno conserva
soltanto il numero più alto, scartando gli altri. Finché il gatto si sposta
restando dentro lo stesso quadratino, il numero più alto resta quello e la copia
non cambia. Appena il gatto oltrepassa il confine del quadratino, invece, la
copia cambia davvero, e con essa possono cambiare tutte le copie degli strati
successivi.

Così, anche se la lente è la stessa in ogni punto del foglio, la risposta della
rete può cambiare quando il gatto si sposta. Sulle foto reali basta spostare di
poco l'inquadratura perché anche una grande rete convoluzionale cambi risposta,
e succede non di rado: circa una volta su dieci.

Chi addestra la rete può leggere le sette foto come una lista di cose da fare.
Ha poche foto del gatto, e ne ricava centinaia modificandole: le ritaglia,
contro i cambi di scala; ne copre a caso un rettangolo, contro l'occlusione; le
schiarisce e le scurisce, contro i cambi di illuminazione. Moltiplicare le foto
trasformandole in questo modo si chiama *data augmentation*. Ogni trasformazione
corrisponde a una voce della lista, e tutte insieme indicano alla rete quali
cambiamenti non devono modificare la sua risposta.

Una delle voci della lista, però, resta fuori dalla portata di qualunque
trasformazione: il punto di vista. Ruotare la foto imita una fotocamera tenuta
storta, ma da uno scatto fatto di fronte nessuna trasformazione può ricavare la
schiena e la coda.

La stessa idea permette perfino di imparare da foto che nessuno ha etichettato.
Si ritagliano due pezzi dello stesso scatto, come la testa e una zampa, e si
chiede alla rete di dare la stessa descrizione a tutti e due, senza mai dirle
che cosa raffigurano. Così chi sceglie quali cambiamenti non devono contare
sceglie anche, nello stesso momento, che cosa la rete imparerà a guardare.

`````

`````{tab} Superiore

Questo salto prende il nome di **divario semantico** (*semantic gap*)
{cite}`smeulders2000content`. Fra la rappresentazione numerica
$\mathbf{X} \in \mathbb{R}^{C\times H\times W}$ e la categoria semantica non
esiste alcuna relazione semplice, e in particolare nessuna relazione che si
possa scrivere esaminando i valori dei pixel uno per uno.

Più precisamente, il compito consiste nell'apprendere una funzione
$f: \mathbb{R}^{C\times H\times W} \to \{1,\dots,K\}$ che sia **invariante**
rispetto a una famiglia di trasformazioni di disturbo (*nuisance*):
traslazione, scala, rotazione limitata, cambi fotometrici, occlusioni parziali.
La funzione deve essere, allo stesso tempo, discriminativa rispetto alle
differenze fra classi, che nella metrica dei pixel sono spesso molto più piccole
delle variazioni da ignorare. [Due immagini della stessa classe possono quindi
avere distanza euclidea maggiore di due immagini di classi
diverse]{.pt-matita}. Per questo motivo un classificatore a vicini più prossimi
applicato ai pixel grezzi funziona male, e il primo tentativo di rimediare
furono i filtri disegnati a mano.

Le invarianze si ottengono in tre modi.

**Per architettura.** La condivisione dei pesi rende la convoluzione
equivariante alla traslazione, e il pooling aggiunge una tolleranza locale alle
piccole traslazioni. Questa tolleranza, però, è un'intenzione di progetto più
che una proprietà garantita. Come si è visto a proposito del pooling nella
sezione sulle reti convoluzionali, il sottocampionamento ignora il teorema del
campionamento. A causa dell'aliasing che ne deriva, una CNN moderna resta
sorprendentemente sensibile a uno spostamento di pochi pixel. Su ImageNet, ad
esempio, una ResNet-50 assegna la stessa classe a due copie della stessa
immagine traslate a caso nell’$89{,}2\%$ dei casi {cite}`zhang2019making`.

**Per dati.** La *data augmentation* espone il modello alle trasformazioni che
deve ignorare, e induce così un'invarianza senza imporla attraverso
l'architettura.

**Per addestramento.** I metodi auto-supervisionati che confrontano due
versioni trasformate della stessa immagine costruiscono il compito a partire da
una scelta: quali trasformazioni devono lasciare invariata la rappresentazione.
Per questi metodi la scelta delle trasformazioni coincide con la definizione
stessa del problema.

`````

## I compiti della visione

Rappresentare l'immagine come una griglia di numeri è solo il primo passo:
bisogna poi decidere che cosa chiedere alla rete di produrre. A seconda della
risposta richiesta si distinguono quattro compiti fondamentali, che si possono
ordinare per dettaglio crescente ({numref}`fig-compiti-visione`).

```{figure} ../figures/compiti-visione.svg
:name: fig-compiti-visione
:alt: Quattro pannelli mostrano la stessa scena con due gatti e una palla. Classificazione assegna una sola etichetta all'intera immagine; il rilevamento disegna un riquadro attorno a ogni oggetto; la segmentazione semantica colora i pixel per categoria, con i due gatti dello stesso colore; la segmentazione di istanza dà a ciascun oggetto un colore diverso.
:width: 90%

I quattro compiti classici della visione a confronto sulla stessa scena. Si va
dall'etichetta unica per l'immagine (classificazione) fino a distinguere ogni
singolo oggetto pixel per pixel (segmentazione di istanza).
```

`````{tab} Elementare

- **Classificazione**: "che cosa c'è in questa foto?". Il modello risponde con
  una sola parola per l'intera immagine (*gatto*), senza dire dove si trova
  l'oggetto.
- **Rilevamento** (*detection*): "che cosa c'è, e *dove*?". Il modello disegna
  un riquadro attorno a ogni oggetto e gli assegna un'etichetta: due riquadri
  "gatto" e uno "palla".
- **Segmentazione semantica**: "a quale categoria appartiene *ogni singolo
  pixel*?". L'immagine si colora come una cartina geografica: tutti i pixel dei
  gatti di un colore, quelli della palla di un altro. I due gatti hanno lo
  stesso colore, perché appartengono alla stessa *categoria*.
- **Segmentazione di istanza**: come nella segmentazione semantica, ma i due
  gatti diventano due oggetti distinti, con colori diversi. È il compito più
  dettagliato: separa le categorie e anche i singoli individui.

Il riquadro del rilevamento non coincide mai, pixel per pixel, con quello
corretto. Per giudicare se è buono si confrontano quindi due rettangoli, quello
disegnato dalla macchina e quello disegnato da una persona: si misura l'area
della parte in comune e la si divide per l'area coperta complessivamente da
entrambi.

Con rettangoli identici la divisione dà $1$, con rettangoli che non si toccano
dà $0$. Se ad
esempio il riquadro della macchina copre metà di quello giusto e sporge fuori
per un'area uguale, in comune c'è mezzo riquadro e l'area coperta in tutto è un
riquadro e mezzo. Il rapporto è $0{,}5$ diviso $1{,}5$, cioè un terzo.
Sotto una soglia fissata in partenza, il riquadro conta come sbagliato.

[Più la risposta è dettagliata, più lavoro richiede a chi prepara gli
esempi]{.pt-matita}. Scrivere "gatto" sotto una foto è questione di pochi
secondi; ritagliarne la sagoma esatta, pixel per pixel, richiede minuti per
ogni foto. Per questo le foto con una parola sotto si contano a milioni, e le
sagome ritagliate sono molte meno.

`````

`````{tab} Superiore

Dal punto di vista formale, i quattro compiti si distinguono per la forma
dell'output.

- **Classificazione**:
  $\hat{y} = \arg\max_{k \in \{1,\dots,K\}} f_k(\mathbf{X})$, una sola
  etichetta, scelta fra $K$ classi, per l'intera immagine; $f_k(\mathbf{X})$ è
  il punteggio che il modello assegna alla classe $k$.
- **Rilevamento**: l'output è un insieme di terne $\{(\hat{c}_i,\ s_i,\
  \mathbf{b}_i)\}_{i=1}^{N}$, con $N$ variabile da un'immagine all'altra. In
  ciascuna terna $\hat{c}_i$ è la classe, $s_i \in [0,1]$ la confidenza e
  $\mathbf{b}_i = (x, y, w, h)$ il *bounding box*, descritto da centro,
  larghezza e altezza. La qualità di un singolo riquadro si misura con la
  *Intersection over Union* $\mathrm{IoU} = \frac{|A \cap B|}{|A \cup B|}$ fra
  il riquadro predetto e quello reale; la qualità del rilevatore nel suo
  insieme si misura con la *mean Average Precision* (mAP), che esamina le
  predizioni in ordine di $s_i$ decrescente.
- **Segmentazione semantica**: una predizione per ogni pixel,
  $\hat{y}_{i,j} \in \{1,\dots,K\}$; due istanze della stessa classe ricevono
  la stessa etichetta.
- **Segmentazione di istanza**: a ogni pixel si associano una classe *e*
  un'identità di istanza, in modo da distinguere gatto-1 da gatto-2.

[Il costo di annotazione cresce nello stesso ordine: etichettare un'immagine è
questione di secondi, tracciare una maschera precisa al pixel richiede
minuti]{.pt-matita}.

`````

I quattro compiti rispondono a domande sul contenuto dell'immagine. Anche
quando indicano dove si trova un oggetto, lo indicano nel piano della foto: il
riquadro di un rilevatore, ad esempio, ne dà la posizione in pixel, non in
metri.

Esiste però una seconda famiglia di domande: dove si trovano gli oggetti nello
spazio, quanto sono lontani, come si muovono, che forma hanno. Per rispondere
servono strumenti diversi, perché non basta osservare meglio una singola
fotografia. Nel momento dello scatto la profondità si perde: un pixel dice in
quale direzione si trova un oggetto, ma non a quale distanza. La profondità va
quindi ricostruita da più viste, oppure stimata con un modello di come è fatto
il mondo.

## Dai filtri disegnati a mano alle feature imparate

Per decenni la strategia fu tanto ovvia quanto faticosa: chi voleva trovare un
bordo in un'immagine scriveva a mano la regola che lo individuava.

`````{tab} Elementare

Il {doc}`capitolo sul deep learning </DeepLearning/overview>` racconta questa
storia in generale; sulle immagini è andata così. Un esperto progettava a mano
dei "rilevatori": una formula per trovare i bordi (dove il colore cambia
bruscamente, è probabile che ci sia un contorno), un'altra per le forme,
un'altra per gli angoli. Anche la formula più semplice richiedeva esperienza:
prima di cercare i salti di colore bisognava sfocare leggermente la foto,
altrimenti ogni granello di rumore sembrava un bordo.

Quei rilevatori, però, non decidevano niente da soli. Passavano la foto al
setaccio e ne ricavavano una scheda di misure (tanti bordi verticali in un
punto, tanti obliqui in un altro); a dire "gatto" oppure "non gatto" era poi un
secondo programma, addestrato su esempi già etichettati. L'apprendimento dagli
esempi, quindi, c'era già, ma riguardava soltanto l'ultimo passo: il setaccio
restava quello costruito a mano dall'esperto.

Il metodo funzionava, ma solo fino a un certo punto: ogni problema nuovo
richiedeva nuove regole scritte a mano, e la realtà, con le sue luci, le sue
ombre e le sue angolazioni, è troppo varia per essere racchiusa in istruzioni
fisse.

[La svolta è stata spostare il confine fra ciò che si scrive a mano e ciò che
si impara, perché anche il setaccio si può imparare]{.pt-matita}. Invece di
dire alla macchina *come* riconoscere un gatto, le mostriamo migliaia di gatti
e lasciamo che costruisca da sola i rilevatori adatti.

`````

`````{tab} Superiore

Il periodo delle *feature* disegnate a mano ha lasciato strumenti ancora oggi
eleganti: il rilevatore di bordi di **Canny** (1986); i descrittori **SIFT** di
Lowe (1999, nella forma canonica del 2004), invarianti rispetto a scala e
rotazione; l'istogramma dei gradienti orientati **HOG** di Dalal e Triggs, a
lungo lo standard per il rilevamento dei pedoni {cite}`dalal2005histograms`.

Il rilevatore di Canny, per esempio, smussa l'immagine con un filtro gaussiano
prima di derivarla, perché la derivata amplifica il rumore che varia da un pixel
all'altro. Conserva poi, lungo la direzione del gradiente, soltanto i massimi
locali, e decide con due soglie collegate per isteresi quali di essi sono bordi
{cite}`canny1986computational`. Tutte queste feature erano *fisse*: le seguiva
un classificatore addestrabile, spesso una SVM.

La rottura con questo schema viene dalle reti convoluzionali. Già nel 1998
LeCun e colleghi mostrano, con LeNet-5, che una CNN può imparare i propri filtri
da immagini di cifre scritte a mano. Lo spartiacque arriva però nel 2012, con
la vittoria di AlexNet (Krizhevsky, Sutskever, Hinton) alla competizione di
ImageNet {cite}`krizhevsky2012imagenet`, descritta in dettaglio fra le
{doc}`architetture storiche </DeepLearning/architetture-storiche>`. [Da allora,
nel riconoscimento, le feature non si disegnano più: si *imparano* direttamente
dai pixel, strato dopo strato]{.pt-matita}. Le feature disegnate a mano
sopravvivono invece nella geometria, dove SIFT resta il punto di partenza di
molte pipeline di ricostruzione tridimensionale.

`````

## Il carburante: i grandi dataset

Le reti convoluzionali non si sarebbero imposte senza enormi quantità di dati
su cui addestrarsi. Il progetto ImageNet, guidato da Fei-Fei Li, viene
presentato nel 2009 con 3,2 milioni di immagini etichettate, e in seguito cresce
fino a superare i quattordici milioni. La sua gara annuale, la *ImageNet Large
Scale Visual Recognition Challenge*, usa un sottoinsieme di mille categorie. Su
questo banco di prova, nel 2012, AlexNet ottiene il risultato che apre la
strada alle reti convoluzionali profonde.

Poco dopo arriva **COCO** (*Common Objects in Context*, 2014), con centinaia di
migliaia di immagini annotate non solo con l'etichetta, ma anche con i riquadri
e le maschere (le sagome ritagliate pixel per pixel) di circa ottanta categorie
di oggetti comuni. Proprio per queste annotazioni COCO è il riferimento
naturale per il rilevamento e la segmentazione. [La lezione vale per tutto il
deep learning: un'architettura rende quanto le permettono i dati con cui la si
addestra]{.pt-matita}.

## Dalla classificazione alla geometria

La {doc}`sezione sulle reti convoluzionali
</DeepLearning/reti-convoluzionali>` del capitolo sul deep learning ha
introdotto l'operazione fondamentale, la convoluzione, e le reti che si basano
su di essa; lo stesso capitolo ha poi presentato le architetture che hanno
fatto scuola. Qui le diamo per acquisite e le applichiamo ai problemi della
visione.

Si comincia dai dati, e per prima cosa si riusano reti che qualcun altro ha già
addestrato su milioni di immagini: è il *transfer learning*. Poi si ottengono
le foto che mancano trasformando quelle disponibili, con la *data
augmentation*. Infine si fa a meno delle etichette con l'apprendimento
*auto-supervisionato*: la risposta giusta si ricava dalle immagini stesse,
inventando un compito la cui soluzione è già contenuta nei dati. Affrontati i
dati, si chiede alla rete una risposta via via più precisa, che passa dal
riquadro attorno all'oggetto alla sua sagoma esatta: sono il rilevamento e la
segmentazione.

Due sezioni escono dal piano dell'immagine ed entrano nello spazio
tridimensionale: {doc}`Geometria e profondità
</VisioneArtificiale/geometria-e-profondita>` e {doc}`NeRF e splatting
</VisioneArtificiale/rendering-neurale>`. La prima tratta la geometria che lega
una fotografia alla scena da cui proviene, e che permette di ricavare la
profondità da due viste o dal movimento. È la parte più antica della visione
artificiale: il modello di fotocamera che useremo è la prospettiva dei pittori
del Quattrocento. Le reti neurali non l'hanno sostituita, ma vi si sono
appoggiate.

La seconda presenta un modo nuovo di rappresentare una scena. Invece di
ricostruire un oggetto solido, si addestra una funzione che associa un colore e
una densità a ogni punto dello spazio, osservato da ogni direzione. La funzione
può essere una piccola rete neurale oppure una nuvola di milioni di granelli
sfumati (gaussiane tridimensionali). Funzioni di questo tipo si chiamano
**campi di radianza** (*radiance fields*), dal nome che la fisica dà alla luce
che parte da un punto in una certa direzione.

Un'ultima applicazione è il trasferimento di stile, che di una fotografia
conserva il soggetto e ne cambia la pennellata.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Per un computer un'immagine è un foglio a quadretti pieno di numeri: ogni
  quadretto (un pixel) dice quanto è chiaro o scuro quel puntino, oppure quanto
  rosso, verde e blu contiene. Nella griglia non ci sono gatti né cieli, ma solo
  numeri, e la visione artificiale deve trovarvi delle regolarità.
- I quattro compiti classici (classificazione, rilevamento, segmentazione
  semantica e di istanza) chiedono risposte via via più precise: una parola per
  tutta la foto, un riquadro attorno a ogni oggetto, un colore per ogni pixel
  secondo la categoria, fino a distinguere un gatto dall'altro.
- Nel riconoscimento degli oggetti c'è stata una svolta: prima erano gli
  esperti a scrivere a mano le regole per trovare bordi, angoli e forme; poi si
  è lasciato che fosse la rete a costruirsi i propri rilevatori, guardando
  milioni di esempi. Il momento simbolo è la vittoria di AlexNet alla gara di
  ImageNet, nel 2012.
- Le grandi raccolte di immagini già etichettate, come ImageNet e COCO, sono
  state il carburante di questa svolta: senza esempi in quella quantità, le
  reti profonde non avrebbero avuto materiale da cui imparare.
- A quei compiti se ne aggiunge una famiglia diversa, che chiede dove si
  trovano gli oggetti nello spazio e a quale distanza, e non solo che cosa
  sono. Qui la difficoltà è di natura opposta: la risposta non si trova
  guardando meglio la foto, perché la distanza è stata cancellata dallo scatto.
  La si recupera confrontando più immagini, oppure affidandosi a ciò che il
  modello ha imparato su come è fatto il mondo.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Per un computer un'immagine è un tensore
  $\mathbf{X} \in \mathbb{R}^{C \times H \times W}$: una griglia di numeri, non
  di oggetti.
- I quattro compiti classici (classificazione, rilevamento, segmentazione
  semantica e di istanza) si distinguono per la forma dell'output, che va
  dall'etichetta unica alla maschera di ogni singolo oggetto.
- Nel riconoscimento si è passati dalle feature disegnate a mano (Canny, SIFT,
  HOG) a quelle apprese dalle CNN, con la svolta di AlexNet su ImageNet (2012);
  nella geometria le feature disegnate a mano restano in uso.
- Senza grandi dataset etichettati, come ImageNet e COCO, le CNN profonde non
  avrebbero avuto dati su cui addestrarsi.
- Accanto ai quattro compiti c'è la visione geometrica, che stima posizioni e
  distanze anziché categorie. Poiché la proiezione prospettica non è
  invertibile (un pixel determina una direzione, non un punto), la profondità
  si ricostruisce da più viste con vincoli esatti, oppure si stima da una vista
  sola con un prior appreso.
```

`````
