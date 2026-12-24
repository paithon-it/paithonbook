---
titolo_ricerca: "Dataset e DataLoader personalizzati in PyTorch"
descrizione: "Come caricare i propri dati in PyTorch: scrivere un Dataset a
  mano, trasformazioni, DataLoader e collate_fn per esempi di forma diversa."
---
# Dati su misura: `Dataset`, `DataLoader` e trasformazioni

Negli esempi dei manuali il dataset arriva sempre pronto all'uso. MNIST, la
raccolta di cifre scritte a mano su cui hai addestrato la tua prima rete, si
scarica con una sola riga di codice, e le sue immagini sono già quadrate, già
etichettate e già divise in una parte per l'addestramento e una per il test.

Nei progetti reali il primo giorno somiglia piuttosto a questo: una cartella
con quattromila fotografie, i nomi dei file scritti da tre persone diverse, due
immagini corrotte, una classe con dodici esempi e un'altra con duemila. Prima di
definire un `nn.Module` bisogna quindi scrivere la parte del programma che legge
quei file e li consegna alla rete, e in PyTorch questa parte si costruisce con
due soli componenti, sempre gli stessi.

Li hai già incontrati brevemente nella sezione
[sull'addestramento](addestramento.md): il `Dataset` sa consegnare l'esempio
numero $i$, e il `DataLoader` raccoglie gli esempi e li impila in mini-batch.
Adesso li costruisci tu, partendo dai tuoi dati.

## La convenzione delle cartelle

Per le immagini esiste una convenzione che semplifica il lavoro: [si crea una
cartella per ogni classe, e il nome della cartella è l'etichetta]{.pt-matita}.

```text
dati/
├── addestramento/
│   ├── pizza/      img_001.jpg  img_002.jpg  ...
│   ├── bistecca/   img_331.jpg  ...
│   └── sushi/      img_780.jpg  ...
└── test/
    ├── pizza/      ...
    ├── bistecca/   ...
    └── sushi/      ...
```

Con i file disposti in questo modo, `torchvision` si occupa di tutto il resto:

```python
from torchvision import datasets, transforms

preparazione = transforms.Compose([
    transforms.Resize(256),          # il lato corto a 256, proporzioni intatte
    transforms.CenterCrop(224),      # poi il quadrato che serve alla rete
    transforms.ToTensor(),           # da immagine a tensore (un canale per
                                     # colore, poi altezza e larghezza) con i
                                     # valori portati fra 0 e 1
])

dati_train = datasets.ImageFolder(root="dati/addestramento", transform=preparazione)
dati_test = datasets.ImageFolder(root="dati/test", transform=preparazione)

print(dati_train.classes)         # ['bistecca', 'pizza', 'sushi']  (ordine alfabetico)
print(dati_train.class_to_idx)    # {'bistecca': 0, 'pizza': 1, 'sushi': 2}
print(len(dati_train))            # quante immagini in tutto
immagine, etichetta = dati_train[0]
print(immagine.shape, etichetta)  # torch.Size([3, 224, 224]) 0
```

Gli indici delle classi seguono l'ordine dei nomi delle cartelle, confrontati
secondo il codice dei loro caratteri (il numero con cui il computer registra
ogni lettera), e non l'ordine che hai in mente. Per questo le maiuscole vengono
prima di tutte le minuscole, e le lettere accentate finiscono in fondo, dopo la
zeta. Per tradurre una predizione nel nome della classe si usa quindi
`dati_train.classes[indice]`, l'unico modo che rispetta quell'ordine senza
riscriverlo. Se invece si scrive a mano una lista di nomi in un ordine diverso,
il modello sembra sbagliare tutto anche quando funziona benissimo.

## Scrivere un `Dataset` a mano

`ImageFolder` risolve il caso più favorevole. Quando i dati stanno in un file
CSV, in un database o in file audio con le etichette in un foglio a parte,
oppure quando serve più informazione della sola classe, bisogna scrivere una
classe propria. Il lavoro è minore di quanto sembri, perché i metodi da scrivere
sono tre: il costruttore `__init__`, più `__len__` e `__getitem__`, che
rispondono alle due domande che PyTorch rivolgerà alla classe.

```{figure} ../figures/ereditarieta-polimorfismo.svg
:name: fig-ereditarieta-dataset
:alt: "Gerarchia di classi: in cima Dataset, con i due metodi __len__ e __getitem__; sotto, tre sottoclassi che li scrivono ciascuna a modo proprio, una che apre file .jpg, una che legge una riga di CSV, una che apre file .wav. In basso il DataLoader, collegato a tutte e tre, che chiede sempre le stesse due cose senza sapere quale delle tre ha davanti."
:width: 92%

Una classe base e tre sottoclassi specializzate. Chi usa i dati non sa da dove
vengano: chiede sempre le stesse due cose, e ognuna delle tre sottoclassi
risponde a modo suo, leggendo immagini, un foglio di calcolo o dei file audio.
```

La {numref}`fig-ereditarieta-dataset` mostra il meccanismo che permette al
`DataLoader` di funzionare con qualunque `Dataset`. È l'ereditarietà, già
incontrata nella sezione sui [moduli](moduli.md), che qui serve a un altro
scopo. In cima c'è la classe base `Dataset`, che non contiene quasi niente:
stabilisce soltanto le due domande che le si possono rivolgere. Sotto ci sono
le classi che scrivi tu, una per ogni tipo di dato, e ciascuna risponde a
quelle domande a modo suo.

[Il vantaggio è che il `DataLoader` non deve conoscere queste classi: gli basta
che l'oggetto risponda alle due domande]{.pt-matita}, e per questo funziona
perfino con una lista Python, che sa già rispondere a entrambe. Finché la tua
classe fa altrettanto, per il resto di PyTorch è indistinguibile da
`ImageFolder`, anche se legge un tipo di dato che gli autori della libreria non
avevano previsto.

```python
import pathlib
import torch
from torch.utils.data import Dataset
from PIL import Image

class DatasetImmagini(Dataset):
    """Legge le immagini da cartelle-classe, come ImageFolder, ma è nostro.

    La `transform` non è davvero facoltativa: senza, `__getitem__` restituisce
    una PIL.Image, e il collate di default non sa impilarla in un batch.
    """

    def __init__(self, radice: str, transform=None):
        # solo .jpg: ImageFolder invece accetta tutte le estensioni note
        self.percorsi = sorted(pathlib.Path(radice).glob("*/*.jpg"))
        self.classi = sorted({p.parent.name for p in self.percorsi})
        self.classe_a_indice = {c: i for i, c in enumerate(self.classi)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.percorsi)

    def __getitem__(self, indice: int):
        percorso = self.percorsi[indice]
        immagine = Image.open(percorso).convert("RGB")     # 3 canali sempre, anche
                                                           # da un bianco e nero
        etichetta = self.classe_a_indice[percorso.parent.name]
        if self.transform is not None:
            immagine = self.transform(immagine)
        return immagine, etichetta
```

`````{tab} Elementare
I metodi sono tre, ma le domande sono due, come mostra la
{numref}`fig-ereditarieta-dataset`, e il `DataLoader` le farà per tutto
l'addestramento: *quanti esempi hai?* (`__len__`) e *dammi il numero 137*
(`__getitem__`). Per rispondere alla seconda basta il lavoro di un esempio
solo, cioè aprire il suo file e prepararlo, ma questo codice verrà eseguito
milioni di volte. Il terzo metodo, `__init__`, non risponde a nessuna domanda:
è la tua preparazione, che avviene una volta sola prima di cominciare.

La seconda domanda indica un esempio preciso, e questo permette di chiedere gli
esempi in qualunque ordine. Un magazzino con gli scaffali numerati consegna il
pezzo 137 senza toccare i centotrentasei che vengono prima; allo stesso modo il
`DataLoader` può chiedere gli esempi in un ordine casuale, estratto di nuovo a
ogni epoca, ed è così che i dati vengono mescolati.

Certi dati, però, non stanno su uno scaffale: arrivano su un nastro che scorre,
e dal nastro si può prendere soltanto il pezzo che sta passando. In questo caso
chiedere il 137 non ha senso, perché per arrivarci bisogna lasciar passare
tutti i pezzi che lo precedono. Chi lavora così mescola come può: mette da parte
in un cesto qualche centinaio di pezzi e pesca a caso lì dentro, così almeno
all'interno del cesto l'ordine si mescola. Se poi a prendere dal nastro sono due
aiutanti, il nastro va diviso fra loro, perché altrimenti ciascuno consegna
tutti i pezzi, e ogni pezzo arriva due volte.

Per dividere il lavoro fra i tre metodi c'è una regola pratica. In `__init__`
va ciò che vale per tutto l'insieme e si fa una volta sola, come elencare i file
o leggere il foglio delle etichette. In `__getitem__` va ciò che riguarda un
esempio solo, come aprire il suo file e applicare le trasformazioni, e niente
che sia uguale per tutti gli esempi.

Ad esempio, se in `__init__` carichi in memoria tutte le immagini, con un
dataset da 200 GB il programma non riesce nemmeno a partire; se invece in
`__getitem__` riapri un file CSV di 300 MB per leggerne una sola riga,
l'addestramento diventa lentissimo, e la GPU resta ferma ad aspettare i dati.

C'è però una cosa che in `__init__` non va messa in nessun caso: un file già
aperto, o un collegamento già avviato con un archivio di dati che sta su un
altro computer. Il motivo è che della preparazione si occupa una persona sola,
mentre le richieste vengono poi distribuite fra più aiutanti, cioè fra più
processi che leggono i dati in parallelo. È il `DataLoader` ad avviarli, e un
suo argomento, `num_workers`, ne stabilisce il numero.

Ogni aiutante riceve una copia di tutti gli oggetti messi da parte durante la
preparazione. Copiare un collegamento già avviato, però, è come passare una
telefonata in corso a quattro persone insieme: parlano tutte sulla stessa linea,
e nessuno capisce più niente. Il programma si interrompe allora con un errore
che sembra venire da tutt'altra parte. Per questo il collegamento si apre alla
prima richiesta, e lo apre l'aiutante che sta rispondendo a quella richiesta.
`````

`````{tab} Superiore
Un `Dataset` che definisce `__getitem__` segue il protocollo **map-style**: è
una mappa da indice a esempio, e per questo consente il campionamento casuale e
quindi `shuffle`. Nella classe base è obbligatorio soltanto `__getitem__`;
`__len__` è facoltativo, ma lo richiedono il `DataLoader` con il campionamento
predefinito e quasi tutti i *sampler*, per cui in pratica i metodi da definire
sono due.

L'alternativa è `IterableDataset`, che definisce `__iter__` ed è pensato per
gli stream: file compressi letti in sequenza, code di messaggi, dataset che non
stanno su disco. Su uno stream il campionamento casuale non è possibile, e lo
shuffling si approssima con un buffer. Con `num_workers > 0` ogni worker riceve
una copia dello stream, e se `__iter__` non divide il lavoro in base a
`torch.utils.data.get_worker_info()`, ogni esempio compare tante volte quanti
sono i worker. Con due worker, ad esempio, uno stream di otto esempi ne
consegna sedici.

```{code-block} python
:class: pt-non-eseguibile

from torch.utils.data import IterableDataset, get_worker_info

class Flusso(IterableDataset):
    def __iter__(self):
        info = get_worker_info()                # None senza worker
        for i in range(8):
            if info is None or i % info.num_workers == info.id:
                yield i                         # ogni worker prende i suoi
```

Con `num_workers > 0` il metodo `__getitem__` viene eseguito nei **processi
worker** e non nel processo principale; con il valore predefinito,
`num_workers=0`, tutto resta nel processo principale. Ai worker viene passato
l'oggetto `Dataset` stesso. Dove i worker nascono per *spawn* o *forkserver*
(Windows e macOS, e da Python 3.14 anche Linux), l'oggetto deve quindi essere
serializzabile con `pickle`. Un handle già aperto in `__init__` e usato in
`__getitem__`, come un connettore a un database o un file HDF5, è la causa
tipica dei crash con `num_workers > 0`, qualunque sia il metodo di avvio.
Per questo lo si apre in modo *pigro* (*lazy*), al primo accesso, all'interno
del worker.

Infine `__getitem__` deve restituire tensori, o tipi che la funzione di
*collate* predefinita sa impilare. La funzione predefinita gestisce tensori,
numeri, stringhe, dizionari e tuple annidate, ma richiede che tutti gli
elementi del batch abbiano la stessa forma.
`````

## Le trasformazioni: preparare, e moltiplicare

Una `transform` è una funzione che riceve un esempio e ne restituisce una
versione modificata. Le trasformazioni servono a due scopi diversi, che non
vanno confusi. Il primo è **preparare** i dati, cioè portarli tutti alla stessa
misura e allo stesso intervallo di valori. Il secondo è **moltiplicare** gli
esempi, cioè generarne varianti plausibili per rendere il modello più robusto:
è la *data augmentation*, trattata per esteso nella
[sezione sulla data augmentation](../VisioneArtificiale/data-augmentation.md).

```python
from torchvision import transforms

# ADDESTRAMENTO: prepara e moltiplica
train_tf = transforms.Compose([
    transforms.Resize(256),                        # stessa geometria della valutazione
    transforms.RandomCrop(224),                    # ritaglio casuale
    transforms.RandomHorizontalFlip(p=0.5),        # specchiatura casuale
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],   # statistiche di ImageNet
                         std=[0.229, 0.224, 0.225]),
])

# VALUTAZIONE: solo prepara. Nessuna casualità.
test_tf = transforms.Compose([
    transforms.Resize(256),                        # il lato corto a 256, senza
                                                   # schiacciare le proporzioni
    transforms.CenterCrop(224),                    # ritaglio sempre al centro
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
```

`````{tab} Elementare
Il modello studia durante l'addestramento e sostiene l'esame nella valutazione.
Specchiare le fotografie, schiarirle e ritagliarle ogni volta in un punto
diverso serve mentre si studia, e insegna al modello che un gatto rivolto a
sinistra è lo stesso gatto rivolto a destra. All'esame, invece, le domande sono
uguali per tutti: deformare le foto anche lì vorrebbe dire estrarre a sorte
domande diverse per ogni studente, e un voto ottenuto così non si può
confrontare con niente, né con quello di ieri né con quello di un compagno.

Prima di tutto, però, le foto vanno portate alla stessa misura, perché la rete
le riceve a mazzetti, e i fogli di un mazzetto si impilano bene solo se hanno
tutti le stesse dimensioni. Il modo più sbrigativo è schiacciare ogni foto
dentro un quadrato, ma in una foto più larga che alta questo trasforma una
pizza tonda in un ovale.

Il modo giusto procede in due passi. Il primo porta il lato più corto a 256
pixel (i puntini di cui è fatta un'immagine) e adatta l'altro nella stessa
proporzione: una foto di 400 per 300, ad esempio, diventa di circa 341 per 256.
Il secondo ritaglia il quadrato di 224 pixel che la rete si aspetta. Si perde
un po’ di bordo, ma le proporzioni restano quelle vere. Il primo passo è
identico durante lo studio e all'esame. Il secondo no: mentre si studia il
quadrato si ritaglia ogni volta in un punto diverso, e il margine fra 256 e 224
gli lascia lo spazio per spostarsi; all'esame si ritaglia sempre al centro.

[Chi studia su pizze ovali e poi alla prova le trova tonde ha imparato a
riconoscere una forma che all'esame non c'è]{.pt-matita}. Né basta schiacciare
le foto in tutte e due le occasioni, quando si parte da un modello che ha già
studiato altrove, come succede quasi sempre: quel modello ha visto pizze tonde.

Data a tutte le foto la stessa misura, restano da portare su una scala comune i
numeri dei colori. Un professore che racconta com'è andata una verifica non
elenca ventidue voti, ma dice di ciascuno studente «due sopra la media» o «uno
sotto». Così i numeri diventano piccoli, e
la differenza fra uno studente e l'altro si vede subito, invece di restare
nascosta in cifre che si somigliano tutte. `Normalize` fa la stessa cosa con i
colori.

Togliere la media, però, non basta, e lo mostrano due materie. In italiano i
voti stanno quasi tutti fra 5 e 7, in matematica vanno dal 2 al 10, e un 8 in
italiano non ha lo stesso valore di un 8 in matematica. Per questo la distanza
dalla media si divide per quanto quei voti sono sparpagliati di solito, e questa
misura dello sparpagliamento si chiama deviazione standard. Con media 6 e
deviazione standard 1, l’8, che sta due punti sopra la media, diventa 2; con
media 6 e deviazione standard 4 diventa 0,5, cioè quei due punti divisi per
quattro.

Le materie di `Normalize` sono i colori: il rosso, il verde e il blu. Per
ciascun colore questa trasformazione tiene una media e una deviazione standard,
ed è per questo che nella riga di codice i numeri sono sei, due per colore. Il
rosso più acceso, che dopo la conversione in numeri vale 1, diventa circa 2,2:
gli si toglie la media, 0,485, e si divide il risultato per la deviazione
standard, 0,229. Il nero, che vale 0, con la stessa media e la stessa
deviazione standard diventa circa 2,1 sotto zero. Prima il rosso andava da 0 a
1, e adesso va da 2,1 sotto zero a 2,2 sopra.

Un professore fa la media dei voti, non dei compiti: un compito, finché
è un foglio, si può ricopiare, accorciare o riscrivere, ma non se ne può fare la
media. Allo stesso modo, ruotare, ritagliare e schiarire si possono fare sia
sulla fotografia sia sui numeri che se ne ricavano, mentre togliere una media e
dividere per un numero si possono fare soltanto sui numeri. Per questo l'ordine
è quello del codice: prima le operazioni sulla foto, poi la conversione in
numeri, e solo alla fine la sottrazione della media. Scambiando le ultime due,
il programma si ferma.

I sei numeri vengono da **ImageNet**, la grande raccolta pubblica di fotografie
etichettate su cui, dal 2012 in poi, si sono misurati i metodi di visione
artificiale. La scala di ImageNet si usa anche su foto di pizze perché quasi
nessuno parte da zero: di solito si prende un modello che ha già studiato su
ImageNet, e quel modello si aspetta i numeri su quella scala. È come uno
studente abituato ai voti in decimi, che davanti a un giudizio espresso in
lettere non saprebbe più dire quanto è andato bene. Chi invece parte davvero da
zero calcola i sei numeri sulle proprie foto, la prima volta che le scorre
tutte.
`````

`````{tab} Superiore
`ToTensor()` converte una `PIL.Image` in un tensore `float32` con layout
$(C, H, W)$ e valori riscalati in $[0,1]$. `Normalize`, date la media $\mu$ e
la deviazione standard $\sigma$, applica canale per canale la trasformazione
$x' = (x - \mu)/\sigma$. La normalizzazione serve all'ottimizzazione: se gli
ingressi sono centrati e hanno la stessa scala, un passo di gradiente di una
data ampiezza sposta allo stesso modo i pesi collegati a ciascun canale. Se le
scale sono diverse, invece, lo stesso passo è enorme per un canale e
trascurabile per un altro, e la discesa procede a zig-zag in una valle mal
condizionata {cite}`lecun1998efficient`.

Conta anche l'ordine delle trasformazioni. La normalizzazione opera su tensori
e va quindi applicata dopo `ToTensor()`, mentre le trasformazioni geometriche e
fotometriche operano tradizionalmente su immagini PIL e vanno applicate prima.

Con un intero come argomento, `Resize(256)` scala l'immagine in modo che il lato
corto misuri 256 pixel, e ne conserva il rapporto d'aspetto; con una coppia,
`Resize((256, 256))` impone la risoluzione e deforma ogni immagine non quadrata.
Il ritaglio successivo, `CenterCrop` in valutazione e `RandomCrop` in
addestramento, porta l'immagine al quadrato che la rete si aspetta e ne scarta
una fascia di bordo, più larga nella direzione del lato lungo.

`RandomResizedCrop` funziona in modo diverso. Sceglie a caso, sull'immagine
originale, un ritaglio con area compresa fra l’8% e il 100% di quella
dell'immagine e rapporto d'aspetto compreso fra 3/4 e 4/3, e lo riporta alla
misura richiesta. Esegue cioè ridimensionamento e ritaglio in un solo passo, e
si usa al posto di entrambi, non dopo un `Resize`. La deformazione delle
proporzioni che introduce è casuale e cambia verso da un ritaglio all'altro.
L'ingrandimento, invece, in media non si compensa: un ritaglio piccolo,
riportato a 224, mostra gli oggetti più grandi di quanto li mostri la pipeline
di valutazione, e solo i ritagli che coprono quasi tutta l'immagine li
mostrano più piccoli. Secondo il calcolo di Touvron e colleghi,
con i valori predefiniti un oggetto visto in valutazione ha in media una
dimensione apparente pari all’80% di quella che ha in addestramento, e per
questo valutare a una risoluzione più alta recupera accuratezza
{cite}`touvron2019fixing`.

[Le due pipeline devono quindi condividere la geometria, oppure si deve sapere
in quali punti non la condividono]{.pt-matita}. Una deformazione presente
soltanto in addestramento introduce infatti uno spostamento sistematico fra la
distribuzione su cui si addestra e quella su cui si valuta, e a introdurlo è
chi prepara i dati. Anche una deformazione simmetrica, presente in entrambe le
pipeline, non è innocua quando si parte da pesi pre-addestrati, che hanno visto
le proporzioni vere: in quel caso lo stesso spostamento si colloca fra i dati
del pre-addestramento e i propri.

Le statistiche da usare sono quelle del dataset su cui il modello è stato
addestrato. In particolare, nel transfer learning da pesi ImageNet si usano le
statistiche di ImageNet, e il modo più sicuro di ottenerle è ricavarle
direttamente dai pesi. Ad esempio,
`torchvision.models.EfficientNet_B0_Weights.DEFAULT.transforms()` restituisce
la pipeline di valutazione con cui quei pesi sono stati misurati (lato corto a
256 con interpolazione bicubica, ritaglio centrale a 224, statistiche di
ImageNet), ed è questa la pipeline da replicare quando li si usa.

Dalla versione 0.15 di `torchvision` esiste `torchvision.transforms.v2`, che
accetta insieme all'immagine anche box, maschere e video, ed è più veloce sui
batch. La prima proprietà è necessaria per la detection e la segmentazione,
dove la trasformazione geometrica va applicata *coerentemente* all'immagine e
all'etichetta. L'API è retrocompatibile.
`````

## Il `DataLoader` sul serio

Una volta scritto il `Dataset`, il `DataLoader` aggiunge tutto il resto: la
formazione dei batch, il mescolamento e il caricamento in parallelo.

```python
import os
from torch.utils.data import DataLoader

train_loader = DataLoader(
    dati_train,
    batch_size=32,
    shuffle=True,             # rimescola a ogni epoca: solo in addestramento
    num_workers=os.cpu_count(),   # processi che preparano i batch in parallelo:
                                  # è un punto di partenza, poi si misura
    pin_memory=True,          # memoria "bloccata": trasferimento più rapido alla GPU
    drop_last=True,           # scarta l'ultimo batch se incompleto
    persistent_workers=True,  # non li ricrea a ogni epoca
)

test_loader = DataLoader(dati_test, batch_size=64, shuffle=False,
                         num_workers=os.cpu_count(), pin_memory=True)
```

Ognuno di questi argomenti incide sul tempo richiesto dal caricamento dei dati,
e con modelli piccoli o medi questo tempo occupa spesso la parte maggiore
dell'addestramento.

`````{tab} Elementare
Durante l'addestramento la scheda grafica cucina il contenuto di un vassoio
(un batch di esempi), e intanto qualcuno dovrebbe preparare il vassoio
successivo. Se a preparare i
vassoi è soltanto il processo principale, la scheda finisce, aspetta, riceve il
vassoio nuovo, lo finisce e aspetta di nuovo. In questo modo la parte più
costosa del computer resta ferma per metà del tempo.

Il rimedio è assumere degli aiutanti che preparino i vassoi in anticipo, e
`num_workers` stabilisce quanti assumerne: con quattro o otto aiutanti
i vassoi successivi sono già pronti quando servono. Oltre un certo numero,
però, aggiungere aiutanti non serve più, perché ogni aiutante è un processo
vero, con la sua memoria, e quando gli aiutanti sono più dei core del computer
si contendono i core invece di lavorare. Il numero giusto si trova misurando.

Se non si indica altro, ogni aiutante tiene pronti due vassoi, e il numero si
regola con `prefetch_factor`. Con otto aiutanti ci sono sedici vassoi pronti
sparsi per la cucina, più quello in uso, e se i vassoi sono grandi il piano di
lavoro si riempie prima che la scheda li chieda. Il computer resta allora senza
memoria per una ragione che non ha niente a che fare con la scheda grafica.

Anche il passaggio dei vassoi alla scheda ha il suo collo di bottiglia, il
passavivande. Mettere i dati su un piano d'appoggio accanto al passavivande,
che è ciò che fa `pin_memory`, permette alla scheda di prenderli senza passaggi
intermedi. È la condizione perché il programma vada avanti mentre il passaggio è
in corso, ma da sola non basta: bisogna chiederlo con un secondo argomento, nel
momento in cui i dati si passano alla scheda grafica. Perché anche la scheda
continui a cucinare durante il passaggio serve un accorgimento in più, spiegato
nella sezione sulle [prestazioni](prestazioni.md).

Alla fine di ogni epoca l'ultimo vassoio può restare mezzo vuoto: con duemila
esempi e vassoi da 32, l'ultimo ne contiene 16. Di solito questo non crea
problemi. Alcuni strati della rete, però, riportano i numeri su una scala
comune usando le medie calcolate sul vassoio: è la batch norm della sezione sul
[training loop](addestramento.md). Su mezzo vassoio quelle medie restano giuste,
e diventano soltanto più variabili da un vassoio all'altro.

Con 2049 esempi, invece, dopo sessantaquattro vassoi pieni l'ultimo ne
conterrebbe uno solo. Su un numero solo si può calcolare la media, ma non
quanto i numeri sono sparpagliati. Se quegli strati ricevono dal vassoio un
solo numero per ogni esempio, un vassoio con un esempio solo li ferma con un
errore. Con le fotografie questo non succede, perché lì i numeri su cui
calcolano sono i pixel, che restano tanti anche con una foto sola. Per evitare
il problema si scarta l'ultimo vassoio quando è incompleto, ed è ciò che fa
`drop_last`.

Fra un'epoca e l'altra, inoltre, gli aiutanti vengono licenziati e subito
riassunti. Se hanno bisogno di qualche secondo per prepararsi, quei secondi si
perdono a ogni epoca; `persistent_workers` invece li tiene in servizio.

Prima di ogni epoca il mazzo degli esempi si mescola, così la rete non impara
il loro ordine (`shuffle=True`). Chi preferisce pescare con un criterio suo, ad
esempio dando più probabilità agli esempi rari, passa quel criterio e toglie
`shuffle`: si usa l'uno o l'altro, e chiedendoli tutti e due si ottiene
subito un errore.

Resta un'insidia, che riguarda i sistemi in cui ogni aiutante appena assunto
rilegge da capo il foglio delle istruzioni (il file del programma): Windows
e macOS, e da Python 3.14 anche Linux. Se sul foglio, in mezzo alle altre
righe, c'è scritto «assumi otto aiutanti», ogni nuovo aiutante proverebbe ad
assumerne altri otto, e la catena non finirebbe più. Python se ne accorge non
appena l'aiutante entra, e ferma tutto con un errore.

Il rimedio è mettere le righe che avviano il lavoro sotto
`if __name__ == "__main__":`, che in Python vuol dire «esegui queste righe solo
se sei tu ad aver lanciato il programma, e non un aiutante arrivato dopo».
`````

`````{tab} Superiore
`num_workers=k` avvia $k$ processi che eseguono in parallelo `__getitem__` e la
funzione di *collate* e riempiono una coda, da cui il processo principale
preleva i batch. Si usano processi e non thread perché il GIL, descritto fra le
{doc}`basi di Python </Python/basi>`, serializzerebbe l'esecuzione del codice
Python puro del *preprocessing*, cioè proprio il lavoro da parallelizzare.

`prefetch_factor`, che vale 2 per impostazione predefinita, stabilisce quanti
batch ciascun worker tiene pronti in anticipo. La memoria occupata cresce
quindi come $k \times \text{prefetch\_factor} \times \text{dimensione batch}$,
e sulle macchine con poca RAM questa è la causa più frequente degli errori di
*out of memory* che non riguardano la GPU.

`persistent_workers=True` evita il costo di riavviare i worker a ogni epoca.
Il costo evitato non è quello di `__init__`, che viene eseguito una volta sola
nel processo principale e arriva ai worker già completato. È l'avvio dei
processi e, dove i worker nascono per *spawn* o *forkserver*, il re-import del
modulo e la deserializzazione dell'oggetto `Dataset`, che cresce con la sua
dimensione.

`pin_memory=True` alloca i batch in memoria *page-locked*, che consente il
trasferimento DMA (*direct memory access*) asincrono verso la GPU: con
`tensore.to(device, non_blocking=True)` il processo principale non aspetta la
fine della copia e accoda subito il lavoro successivo. Perché la copia si svolga
anche mentre la GPU calcola, deve inoltre stare in una coda di operazioni (uno
*stream* CUDA) diversa da quella dei calcoli, come spiega la sezione sulle
[prestazioni](prestazioni.md).

Su Windows e macOS i worker nascono per *spawn*; su Linux, da Python 3.14, il
metodo di avvio predefinito di `multiprocessing` non è più *fork* ma
*forkserver*. In tutti questi casi il codice che avvia i worker deve stare sotto
`if __name__ == "__main__":`. Altrimenti ogni worker, rileggendo il modulo
principale, prova a far ripartire il programma, e Python lo interrompe subito
con un `RuntimeError`.

`drop_last=True` scarta l'ultimo batch quando non è completo. Su un batch corto
la media per canale calcolata dalla `BatchNorm` resta non distorta e diventa
soltanto più dispersa. Per la varianza non è così. In addestramento la
normalizzazione usa lo stimatore distorto, che divide per il numero $n$ di
valori per canale e non per $n-1$: il suo valore atteso è
$\frac{n-1}{n}\sigma^2$. In una `BatchNorm1d` applicata a vettori, $n$ coincide
con la dimensione del batch $B$: il valore atteso è il $6\%$ sotto quello vero
con $16$ esempi, e il $3\%$ sotto con $32$.

Poiché l'uscita di ogni batch viene normalizzata in modo da avere varianza
distorta $1$, la sua varianza non distorta vale $n/(n-1)$, e quindi l'ultimo
batch, più corto, esce un po’ più disperso degli altri. In una `BatchNorm2d`,
invece, $n$ è il prodotto della dimensione del batch per $H\,W$, perché ogni
esempio fornisce un valore per pixel, e la distorsione diventa trascurabile
rispetto al rumore.

Il caso estremo è il batch di un solo elemento, su cui la varianza campionaria
non è definita: in modalità `train()` una `nn.BatchNorm1d` solleva allora
`ValueError: Expected more than 1 value per channel`. Con $m$ esempi e batch di
dimensione $B$ questo accade quando $m \bmod B = 1$, un caso meno raro di
quanto sembri.

Infine, `shuffle=True` e l'argomento `sampler` si escludono a vicenda, perché
`shuffle` equivale in pratica a passare un `RandomSampler`. Chi fornisce un
sampler personalizzato deve quindi togliere `shuffle`.
`````

## Quando gli esempi non hanno la stessa forma: `collate_fn`

La funzione che impila gli esempi in un batch richiede che abbiano tutti la
stessa forma. Si chiama **collate**, un verbo inglese che indica l'atto di
«mettere in ordine dei fogli sciolti», e nel codice compare come `collate_fn`.
Le immagini hanno tutte la stessa forma, perché il ridimensionamento le porta
alla stessa misura. Il testo, l'audio e le serie temporali invece quasi mai:
una frase può essere lunga sette parole e la successiva quarantatré. In questi
casi si sostituisce la funzione predefinita con una scritta apposta.

```python
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class DatasetSequenze(Dataset):
    """Frasi già tradotte in numeri, di lunghezza diversa fra loro."""

    def __init__(self, n=100):
        lunghezze = torch.randint(5, 40, (n,))
        self.esempi = [(torch.randint(1, 50, (int(l),)), int(l) % 2)
                       for l in lunghezze]

    def __len__(self):
        return len(self.esempi)

    def __getitem__(self, indice):
        return self.esempi[indice]

def raggruppa(batch):
    """Riceve una lista di (sequenza, etichetta); restituisce un batch imbottito."""
    sequenze, etichette = zip(*batch)
    lunghezze = torch.tensor([len(s) for s in sequenze])          # (B,)
    imbottite = pad_sequence(sequenze, batch_first=True,          # (B, L_max)
                             padding_value=0)
    return imbottite, lunghezze, torch.tensor(etichette)

torch.manual_seed(0)   # frasi e mescolamento sorteggiati sempre uguali
dati = DatasetSequenze()
loader = DataLoader(dati, batch_size=32, shuffle=True, collate_fn=raggruppa)

imbottite, lunghezze, etichette = next(iter(loader))
print(imbottite.shape, lunghezze.shape, etichette.shape)
# le lunghezze vere sono una per frase, la larghezza del batch è la massima:
print(lunghezze[:8].tolist(), "-> larghezza", imbottite.shape[1])
```

```text
torch.Size([32, 37]) torch.Size([32]) torch.Size([32])
[37, 10, 7, 14, 8, 30, 5, 31] -> larghezza 37
```

I numeri cambiano da un batch all'altro, perché le frasi sono estratte a caso,
e con loro cambia la larghezza del batch, cioè la lunghezza della frase più
lunga che vi è capitata dentro. La prima dimensione, invece, è la stessa
nelle tre uscite: trentadue righe, trentadue lunghezze, trentadue etichette.

In questo batch la frase più lunga ha trentasette elementi, e tutte le altre
vengono portate alla stessa larghezza; accanto ci sono le trentadue lunghezze
vere, una per frase, di cui la stampa mostra le prime otto. La frase che ne
aveva cinque, ad esempio, è arrivata a trentasette con trentadue zeri in coda.
Gli zeri aggiunti si chiamano **imbottitura** (in inglese *padding*).

Le lunghezze vanno restituite insieme ai dati perché dopo l'imbottitura tutte
le frasi del batch hanno la stessa larghezza, e [gli zeri aggiunti in coda, se
nessuno li esclude, entrano nei calcoli come se fossero parole
vere]{.pt-matita}. Una rete ricorrente o una media sulle posizioni, se non
sapessero dove finisce ogni frase, elaborerebbero gli zeri come il resto, e il
modello passerebbe metà del suo tempo a studiare l'imbottitura.

Le lunghezze sono l'informazione che permette di dire al modello «da qui in poi
non guardare», e si usano in due modi. Nella {doc}`sezione
sull'etichettare le sequenze
</NaturalLanguageProcessing/etichettare-sequenze>` le posizioni di imbottitura
si marcano perché non contribuiscano all'errore: è lo stesso lavoro, fatto
sulle etichette invece che sui dati. Nei
{doc}`Transformer </Transformers/architettura>` la stessa separazione fra le
posizioni da considerare e quelle da ignorare diventa un componente
dell'architettura e prende il nome di *maschera*. La maschera serve anche a
impedire a una parola di guardare quelle che vengono dopo.
Per ora basta che il batch porti con sé le lunghezze.

## Classi sbilanciate: campionare con criterio

Se una classe ha duemila esempi e un'altra dodici, con il mescolamento uniforme
il modello vede la classe rara di rado, e [tende a ignorarla, perché rispondere
sempre con la classe frequente è la scelta che abbassa di più la loss
media]{.pt-matita}. Un rimedio consiste nel cambiare il modo in cui si
estraggono gli esempi.

```python
from torch.utils.data import WeightedRandomSampler

# Le etichette si leggono dall'indice, senza aprire una sola immagine:
# ImageFolder le tiene in .targets. Iterare il dataset le otterrebbe
# ugualmente, ma caricando tutti i file da disco, inutilmente.
etichette = torch.tensor(dati_train.targets)               # una per esempio
conteggi = torch.bincount(etichette)                       # esempi per classe
peso_per_classe = 1.0 / conteggi.float()                   # la classe rara pesa di più
# indicizzare con un elenco: per ogni etichetta va a prendere il peso della sua
# classe, quindi da 3 pesi (uno per classe) se ne ottiene uno per esempio
pesi = peso_per_classe[etichette]                          # un peso per esempio

campionatore = WeightedRandomSampler(weights=pesi,
                                     num_samples=len(pesi),
                                     replacement=True)

# Attenzione: con un sampler NON si passa shuffle.
loader = DataLoader(dati_train, batch_size=32, sampler=campionatore)
```

Il **campionamento pesato** agisce sui dati, ed è l'ultimo dei quattro rimedi
contro lo sbilanciamento. Prima vengono la metrica, la soglia e il peso delle
classi (`weight` in `CrossEntropyLoss`), e la {doc}`sezione sulle classi
sbilanciate </MachineLearning/metriche>` li ordina dal meno al più invasivo.

La stessa sezione spiega perché, con classi così sbilanciate, l'accuratezza
diventa ingannevole. Se su duemila foto millenovecento sono pizze, un modello
che risponde «pizza» qualunque immagine riceva ottiene novantacinque risposte
giuste su cento, e non ha imparato niente. Servono quindi misure che tengano
conto anche delle classi rare: la precisione, il richiamo e l'F1.

## Dividere i dati senza barare

Dividere i dati fra addestramento e test sembra un passaggio meccanico, ma è il
punto in cui nasce la **fuga di informazione dal test** (*data leakage*): un
difetto che non produce nessun messaggio d'errore e fa sembrare il modello
migliore di quanto sia.

```python
import torch
from torch.utils.data import random_split

n_val = int(0.1 * len(dati_train))
n_train = len(dati_train) - n_val
generatore = torch.Generator().manual_seed(42)    # divisione riproducibile
sotto_train, sotto_val = random_split(dati_train, [n_train, n_val],
                                      generator=generatore)
```

`````{tab} Elementare
Dividere a caso funziona solo se gli esempi sono davvero indipendenti fra loro.
Non lo sono, ad esempio, se il dataset contiene dieci fotografie dello stesso
paziente, o dieci fotogrammi consecutivi dello stesso video. Con una divisione
a caso alcune di quelle foto finiscono nell'addestramento e altre nel test, e
il modello impara a riconoscere il paziente invece della malattia. Il voto
d'esame risulta splendido, fino al giorno in cui arriva un paziente nuovo.

Per questo [si divide per gruppo, non per singolo esempio]{.pt-matita}: tutti i
dati di un paziente finiscono o nell'addestramento o nel test. Se i dati hanno
una data, si divide per data, cioè si addestra sul passato e si valuta sul
futuro, come accadrà quando il modello sarà in uso.

Conta anche come si ricava la parte dei dati riservata alle prove, cioè alle
verifiche fatte durante lo studio. Se la si prende dalla stessa pila di foto
che per lo studio vengono specchiate e schiarite, si porta dietro quelle
deformazioni, e le prove smettono di somigliare all'esame. Va quindi ricavata
dalle stesse foto, ma preparate come all'esame.

Le foto d'esame si possono sbirciare anche in un altro modo, più difficile da
vedere perché non sposta nemmeno una fotografia. Prima di passare i numeri alla
rete si misura com'è fatta la collezione (quanto è chiara in media, quanto
variano i colori), per riportare tutto sulla stessa scala.

Se per calcolare quelle misure si usano anche le foto d'esame, qualcosa di
quelle foto è già entrato nelle decisioni prese prima dell'esame. Il vantaggio
che ci si concede è piccolo, ma basta a far sembrare migliore un metodo che non
lo è. La regola è quindi calcolare le misure sulle sole foto d'addestramento e
applicarle tali e quali alle altre.
`````

`````{tab} Superiore
La prima insidia è la *data leakage* dovuta alla correlazione all'interno dei
gruppi: [la divisione casuale presuppone esempi i.i.d., un'ipotesi violata da
qualunque struttura gerarchica dei dati (paziente, sessione, utente,
documento)]{.pt-matita}. La contromisura è la **divisione per gruppi**:
`GroupShuffleSplit` di scikit-learn ne calcola gli indici, che si passano poi a
`torch.utils.data.Subset`.

```python
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Subset

gruppi = [0, 0, 0, 1, 1, 2, 2, 2, 3, 3]   # il paziente di ogni esempio
esempi = list(range(10))                  # al posto del Dataset vero
div = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
idx_train, idx_test = next(div.split(esempi, groups=gruppi))
sotto_train, sotto_test = Subset(esempi, idx_train), Subset(esempi, idx_test)
print({gruppi[i] for i in idx_train}, {gruppi[i] for i in idx_test})
```

```text
{0, 2, 3} {1}
```

Nessun paziente compare in entrambe le parti. Per i dati temporali la tecnica
analoga è la validazione a {doc}`origine mobile
</SerieTemporali/validazione-e-feature>`, nota anche come *walk-forward* o
*forward chaining*.

La seconda insidia è più sottile. Le statistiche di normalizzazione, e in
generale ogni parametro del preprocessing, vanno calcolate soltanto sul
training set e poi applicate agli altri insiemi: calcolare media e deviazione
standard sull'intero dataset prima di dividerlo fa filtrare informazione dal
test. L'errore gonfia i risultati di poco, ma abbastanza da falsare un
confronto.

La terza insidia riguarda il codice. `random_split` restituisce due
sottoinsiemi dello *stesso* dataset, che hanno quindi la stessa `transform`: se
questa comprende la moltiplicazione dei dati (ritagli e specchiature casuali),
anche la validazione viene deformata come l'addestramento. Per avere
trasformazioni diverse si estraggono gli indici una volta sola e si applicano a
due `ImageFolder` costruiti sulla stessa cartella.

```python
generatore = torch.Generator().manual_seed(42)
indici = torch.randperm(len(dati_train), generator=generatore).tolist()
n_val = int(0.1 * len(indici))
per_studio = datasets.ImageFolder("dati/addestramento", transform=train_tf)
per_prove = datasets.ImageFolder("dati/addestramento", transform=test_tf)
sotto_train = Subset(per_studio, indici[n_val:])
sotto_val = Subset(per_prove, indici[:n_val])
```
`````

## Il collo di bottiglia è spesso il caricamento dei dati

Quando un addestramento è lento, viene spontaneo dare la colpa al modello. [Con
modelli piccoli o medi, però, la causa è spesso il caricamento dei
dati]{.pt-matita}: la GPU finisce un mini-batch e resta ferma ad aspettare il
successivo.

Se il computer ha una scheda grafica, per capire quale dei due casi si presenta
si controlla quanto è occupata mentre l'addestramento è in corso, lanciando il
comando `nvidia-smi` in un'altra finestra del terminale. Se l'occupazione resta
stabile al cento per cento, il collo di bottiglia è il calcolo. Se invece passa
di continuo da cento a zero e di nuovo a cento, la scheda sta aspettando i
dati, e ogni ottimizzazione del modello sarà tempo perso.

Chi lavora soltanto sulla CPU non ha questo indicatore, e deve misurare i tempi
a mano: prima un'epoca intera, poi un'epoca in cui il modello non fa niente e
si scorrono soltanto i dati. Se i due tempi sono simili, la lentezza non
dipende dal modello.

```python
import time

t0 = time.perf_counter()
for X, y in train_loader:      # un'epoca in cui il modello non fa niente
    pass
print(f"solo dati: {time.perf_counter() - t0:.1f} s")   # da confrontare
```

Il numero stampato è un tempo, e va confrontato con la durata di un'epoca
completa misurata sulla stessa macchina e nello stesso momento.

`````{tab} Elementare
I rimedi si provano di solito in quest'ordine.

Il primo è aumentare gli aiutanti, cioè alzare `num_workers`, ed è il rimedio
giusto quando nessuno prepara i vassoi mentre la scheda cucina.

Il secondo è ridimensionare le foto una volta sola. Se a ogni epoca il
programma riduce quattromila fotografie da dodici megapixel a 224 pixel per
lato, rifà lo stesso lavoro decine di volte. Conviene farlo una volta e salvare
su disco le immagini già ridotte: richiede un pomeriggio, e il tempo speso si
recupera in un'ora di addestramento.

Il terzo rimedio sorprende, perché elimina un costo a cui di solito non si
pensa: usare meno file, ma più grandi. Con milioni di file
piccoli, soprattutto se stanno su un disco raggiunto attraverso la rete, il
tempo se ne va nell’aprirli più che nel *leggerli*. Aprire un file è come
chiedere al bibliotecario di andare a prendere un volume: a richiedere tempo è
il tragitto, non la lettura, e per un milione di volumi servono un milione di
tragitti. Raccogliere le immagini in pochi archivi grandi, letti dall'inizio
alla fine, equivale a chiedere al bibliotecario un intero scaffale in una volta
sola.

Se i file stanno su un disco locale e non sono troppo piccoli, il vantaggio è
modesto, perché lì pesa di più il lavoro di trasformare ogni foto in numeri; se
invece i file stanno in rete, la differenza è enorme.

L'ultimo rimedio è spostare le trasformazioni più pesanti sulla scheda grafica,
che le esegue più in fretta della CPU.
`````

`````{tab} Superiore
La diagnosi si fa osservando `nvidia-smi` oppure, in modo più preciso, con il
profiler `torch.profiler`, che separa il tempo trascorso nel `DataLoader` da
quello trascorso nei kernel.

In ordine di efficacia, i rimedi sono: aumentare `num_workers`; ridimensionare
le immagini una volta sola su disco invece che a ogni epoca; usare formati che
si leggono in blocco (`.npy`, WebDataset, LMDB) al posto di milioni di file
piccoli; spostare le trasformazioni pesanti sulla GPU, dato che
`torchvision.transforms.v2` opera su batch di tensori, e quindi anche sul
device.

Raccogliere i file in archivi è efficace dove il costo dominante è l'apertura,
cioè su uno storage di rete o con milioni di file piccoli. Ogni `open()`
comporta infatti una chiamata di sistema e un accesso ai metadati del
filesystem. Un milione di file produce quindi un milione di accessi minuscoli e
sparsi, lo schema di accesso peggiore per qualunque disco, e quando il disco è
in rete ciascun accesso aggiunge la propria latenza. Leggere in sequenza pochi
archivi è invece lo schema di accesso in cui l'hardware è veloce.

Su un disco locale domina invece, di solito, la decodifica: decodificare un JPEG
richiede molto più tempo che leggerne i byte. In questo caso si interviene con
`num_workers`, ridimensionando le immagini una volta sola su disco o spostando
le trasformazioni sulla GPU.
`````

Raccogliere i file in archivi, un lavoro che si fa una volta sola e serve per
sempre, ha anche un secondo vantaggio. Per riscrivere la collezione bisogna
leggerla tutta, e quindi calcolare nel frattempo la media e la deviazione
standard di ogni colore non allunga i tempi. Sono i sei numeri che servono a
`Normalize`, e che finora erano stati presi in prestito da ImageNet. Chi
addestra da zero li calcola sui propri dati, e i numeri così ottenuti
descrivono quelle foto meglio di quelli di ImageNet.

Anche qui vale la regola della divisione dei dati: i sei numeri si calcolano
sulle sole foto di addestramento, perché calcolarli su tutte farebbe entrare le
foto di test nelle decisioni prese prima della valutazione. È una fuga di
informazione dal test, della stessa famiglia di quella che nasce dividendo a
caso esempi che si somigliano (si veda la {doc}`sezione su overfitting e
validazione </MachineLearning/overfitting-validazione>`).

Quando si parte da un modello già addestrato da altri, infine, i sei numeri non
si calcolano affatto: si usano quelli con cui quel modello è stato addestrato.
Un modello che riceve immagini normalizzate in modo diverso da quelle su cui è
stato addestrato risponde peggio, senza segnalare nessun errore, e per questo
le librerie conservano i sei numeri insieme ai pesi.

Con il `Dataset`, le trasformazioni e il `DataLoader`, la parte del programma
che porta i file fino alla rete è completa. Quando qualcosa in questa parte o
nel modello non funziona, i messaggi d'errore sono pochi, e si impara a
riconoscerli: è l'argomento della sezione sui {doc}`tre errori più comuni
<errori-comuni>`. La sezione sulle [prestazioni](prestazioni.md) riprenderà poi
il discorso sulla velocità dal lato del calcolo.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un `Dataset` si scrive con tre metodi. Il primo è la preparazione, che
  avviene una volta sola e raccoglie ciò che vale per tutto l'insieme
  (l'elenco dei file, le etichette); gli altri due rispondono alle domande del
  `DataLoader`, *quanti esempi hai?* e *dammi il numero 137*. La seconda
  domanda arriverà milioni di volte, e ogni volta il metodo fa soltanto il
  lavoro di quell'esempio.
- Se le foto stanno in una cartella per classe, `ImageFolder` fa tutto il
  lavoro. Assegna gli indici alle classi nell'ordine dei nomi delle cartelle,
  che non è sempre quello alfabetico, e i nomi vanno letti da lui, mai
  riscritti a mano in un altro ordine.
- Le trasformazioni hanno due scopi: preparare le foto (stessa misura, stessa
  scala di numeri) e moltiplicarle (specchiarle, schiarirle, ritagliarle in un
  punto a caso). Si moltiplica soltanto in addestramento, mai all'esame.
- Per dare a tutte le foto la stessa misura si porta il lato corto alla
  lunghezza giusta, allo stesso modo durante lo studio e all'esame, e poi si
  ritaglia un quadrato senza schiacciare l'immagine: in un punto a caso mentre
  si studia, al centro all'esame.
- Il `DataLoader` si regola con pochi argomenti, e il primo è il numero di
  aiutanti che preparano i vassoi in parallelo. Si può mescolare a caso oppure
  passare un modo di pescare personale, ma non tutte e due le cose. Su Windows e
  macOS, e da Python 3.14 anche su Linux, le righe che avviano il lavoro vanno
  sotto `if __name__ == "__main__":`.
- I sei numeri di `Normalize` si calcolano sulle sole foto di addestramento,
  mai su tutte; se si parte da un modello già addestrato da altri non si
  calcolano affatto, e si usano quelli del modello.
- Se gli esempi hanno lunghezze diverse (frasi, suoni), si portano tutti alla
  stessa lunghezza aggiungendo degli zeri, e si restituiscono anche le
  lunghezze vere: senza di esse il modello studia l'imbottitura.
- Si divide per gruppo (tutte le foto dello stesso paziente da una parte sola)
  o per data, mai a caso su esempi che si somigliano: è il modo più comune di
  darsi un bel voto senza meritarlo. La parte riservata alle prove si prepara
  come all'esame, senza deformazioni.
- Se l'addestramento è lento, controlla i dati prima del modello.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un `Dataset` definisce tre metodi, due dei quali formano il protocollo:
  `__init__` prepara una volta sola ciò che vale per tutto l'insieme (indice
  dei file, etichette); `__len__` e `__getitem__` rispondono alle richieste del
  `DataLoader`, e `__getitem__` svolge soltanto il lavoro di un esempio
  (lettura, decodifica, trasformazioni), cioè il lavoro che `num_workers`
  parallelizza.
- `ImageFolder` copre il caso "una cartella per classe"; l'indice delle classi
  segue l'ordine dei nomi per codice dei caratteri, non sempre quello
  alfabetico, e va letto da `.classes`, mai riscritto a mano.
- Le trasformazioni preparano i dati (resize, `ToTensor`, `Normalize`) e li
  moltiplicano (augmentation); la moltiplicazione si applica soltanto in
  addestramento, mai in valutazione.
- `Resize(256)` conserva il rapporto d'aspetto, `Resize((256, 256))` deforma
  l'immagine. Addestramento e valutazione devono condividere la geometria,
  altrimenti la deformazione diventa uno spostamento sistematico fra le due
  distribuzioni. `RandomResizedCrop` la condivide solo in parte, perché in
  addestramento mostra gli oggetti in media più grandi.
- Nel `DataLoader` contano `num_workers`, `pin_memory`, `drop_last` e
  `persistent_workers`; `shuffle` e `sampler` si escludono a vicenda. Dove i
  worker nascono per *spawn* o *forkserver* (Windows, macOS, Linux da Python
  3.14), il `Dataset` deve essere serializzabile e l'avvio va protetto con
  `if __name__ == "__main__":`; un `IterableDataset` deve dividere lo stream
  fra i worker.
- Con esempi di lunghezza diversa serve un `collate_fn` che applichi
  l'imbottitura e restituisca anche le lunghezze vere.
- Si divide per gruppo (paziente, video, utente) o per data, mai a caso su
  esempi correlati: è la forma più comune di *data leakage*. I due sottoinsiemi
  di `random_split` condividono la `transform`, e per una validazione senza
  augmentation servono due dataset costruiti sugli stessi indici.
- Se l'addestramento è lento, controlla il caricamento dei dati prima del
  modello: su un disco locale pesa di solito la decodifica, in rete l'apertura
  dei file.
```
`````
