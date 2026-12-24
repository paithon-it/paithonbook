---
titolo_ricerca: "Errori comuni in PyTorch: forma, tipo e dispositivo"
descrizione: "I tre errori che incontra chiunque scriva PyTorch, forma, tipo e
  dispositivo che non tornano, e il metodo per leggere il messaggio e
  correggerli."
---
# I tre errori più comuni

Chiunque abbia scritto codice PyTorch, dal primo esercizio al laboratorio di
ricerca, conosce questa scena: un `RuntimeError` lungo venti righe, un
messaggio che sembra scritto in una lingua straniera e mezz'ora passata a
spostare `.to(device)` da una riga all'altra, nella speranza che l'errore
scompaia. Per fortuna quel messaggio quasi mai è nuovo: dietro la varietà
apparente, gran parte degli errori riguarda tre cose, cioè la forma dei dati,
il loro tipo e il dispositivo su cui si trovano.

Il motivo è che, quando due tensori partecipano alla stessa operazione, PyTorch
controlla tre loro attributi: la forma (`shape`), il tipo dei numeri (`dtype`)
e il dispositivo (`device`). Se una regola lo consente, la libreria adatta i
due tensori l'uno all'altro: allarga una forma con il *broadcasting*, oppure
porta due tipi diversi a un tipo comune. Se nessuna regola lo consente, si
ferma con un errore, che quasi sempre nasce da uno dei tre attributi. Per
questo chi conosce queste regole riconosce l'errore a colpo d'occhio, e smette
di cercarlo per tentativi. Restano fuori da
questo schema gli errori sui valori, come un'etichetta che indica una classe
inesistente (`IndexError: Target 10 is out of bounds`), e quelli di risorse,
come l'esaurimento della memoria della scheda grafica (`CUDA out of memory`).

```python
import torch

x = torch.randn(32, 3, 224, 224)
print(x.shape)    # torch.Size([32, 3, 224, 224])  -> la forma
print(x.dtype)    # torch.float32                   -> il tipo
print(x.device)   # cpu                             -> dove abita
```

Quando qualcosa non va, la prima cosa da stampare è questa terna di attributi.

## 1. La forma non torna

```text
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (32x784 and 128x10)
```

È un errore che si incontra presto, e il messaggio, una volta imparato a
leggerlo, contiene già tutta la diagnosi. PyTorch ha provato a moltiplicare una
matrice $32 \times 784$ per una matrice $128 \times 10$, e l'operazione non è
definita, perché il numero di colonne della prima ($784$) non coincide con il
numero di righe della seconda ($128$). È la regola del prodotto fra matrici
vista nella {doc}`sezione di algebra lineare </Matematica/algebra-lineare>`. La
regola esiste perché nel prodotto ogni riga della prima matrice viene accoppiata
a una colonna della seconda, numero per numero: se la riga e la colonna non
hanno la stessa lunghezza, alcuni numeri restano senza il loro corrispondente.

La parola `addmm` è il nome della funzione con cui uno strato `nn.Linear`
moltiplica gli ingressi per i pesi e somma il bias; se lo strato non ha il bias,
o con l'operatore `@`, al suo posto compare `mm`. Nelle versioni di PyTorch
precedenti alla 2.15 il messaggio comincia direttamente da `mat1`.

I numeri del messaggio dicono anche *dove* è nato l'errore. Il $32$ è il numero
di esempi nel mini-batch (nel codice, *batch*), e il $784$ è il numero di pixel
di un'immagine MNIST, $28 \times 28$, srotolata in un'unica fila. Il
$128$ e il $10$ sono le dimensioni della seconda matrice, cioè dello strato
d'uscita del percettrone multistrato per MNIST, che riceve 128 numeri e ne
produce 10, uno per ciascuna cifra. Ne segue che [32 immagini appiattite sono
arrivate direttamente allo strato finale, perché in mezzo manca lo strato
nascosto]{.pt-matita}, che avrebbe dovuto portarle da $784$ a $128$ numeri.

`````{tab} Elementare
Ogni tensore porta scritte su di sé le proprie dimensioni, che dicono quanti
numeri contiene e come sono disposti. Ad esempio, $(3, 224, 224)$ è
un'immagine: tre tavole di $224 \times 224$ numeri, una per ciascun colore
(rosso, verde e blu). Puoi pensare al tensore come a un blocco, di cui ogni
dimensione misura un lato. Due blocchi si agganciano quando le loro dimensioni
coincidono sul lato giusto, come due tubi che si avvitano quando hanno lo stesso
diametro. C'è però una differenza importante: due tubi di diametro diverso
semplicemente non si avvitano, mentre due tensori con le dimensioni sbagliate a
volte si agganciano lo stesso, senza alcun avviso, e producono un risultato
privo di significato. Le cause più frequenti di un errore di forma hanno
ciascuna un nome.

**Manca l'appiattimento.** Uno strato `nn.Linear` guarda una sola delle
dimensioni, l'ultima, e tratta tutto ciò che la precede come un elenco di esempi
da elaborare uno per uno. Davanti a $(3, 224, 224)$ guarda quindi il $224$
finale. Se lo strato si aspettava un numero diverso, si ferma con un errore. Se
invece si aspettava proprio $224$, il risultato è perfino peggiore, perché lo
strato esegue il calcolo senza che nessuno protesti: tratta ogni riga di pixel
di ciascun colore come un esempio a sé, e di un'immagine sola fa
$3 \times 224 = 672$ risposte scollegate, invece di una.

Il rimedio è inserire prima dello strato un `nn.Flatten()`, che srotola ogni
immagine in un'unica fila di $3 \times 224 \times 224 = 150\,528$ numeri. Il
mazzetto di immagini resta com'è, perché ognuna viene srotolata per conto suo,
senza mescolarsi con le altre. Lo strato successivo va quindi costruito per
riceverne $150\,528$.

**Due strati non combaciano.** L'uscita di uno strato è l'ingresso del
successivo: se il primo produce $128$ numeri, il secondo deve aspettarsene
$128$, e non $256$. Se quel numero è scritto a mano nel codice, si tratta di un
refuso, e lo si corregge guardando la riga sopra. Spesso però il numero non è
noto in anticipo, perché è il risultato di una catena di passaggi che lo
modificano un po’ ciascuno. In questo caso si può usare `nn.LazyLinear`, che
alla prima chiamata misura il diametro del tubo che riceve e su quella misura
costruisce il pezzo. È comodo finché si fanno prove, ma nella versione
definitiva del codice è meglio scrivere il numero esplicitamente.

**Manca il lato del mazzetto.** Il modello si aspetta un mazzetto di
esempi, anche quando l'esempio è uno solo. Un'immagine singola va quindi portata
da $(3, 224, 224)$ a $(1, 3, 224, 224)$ con `x.unsqueeze(dim=0)`, che la
trasforma in "un mazzetto che contiene un'immagine". È l'errore tipico del
momento in cui si prova il modello su una foto qualsiasi, scaricata per
l'occasione.

L'operazione inversa nasconde un'insidia. Se non si indica quale lato togliere,
`x.squeeze()` toglie tutti i lati che valgono uno. Su un mazzetto con un
esempio solo sparisce quindi anche il lato del mazzetto, e l'immagine torna
com'era prima, senza il lato che il modello richiede. Per questo il lato va
indicato sempre, con `x.squeeze(dim=...)`, e il lato del mazzetto resta al suo
posto.

Per trovare il punto in cui la catena dei pezzi si interrompe non serve tirare
a indovinare: basta stampare le dimensioni dopo ogni passaggio, e la prima
coppia di pezzi che non combacia è quella da correggere.
`````

`````{tab} Superiore
La diagnosi richiede di seguire le dimensioni del tensore strato per strato, e
le cause più frequenti di un errore di forma sono tre.

**Appiattimento.** `nn.Linear(d_in, d_out)` opera sull’ultima dimensione e
lascia intatte le precedenti: applicato a un tensore di forma $(B, C, H, W)$,
fallisce a meno che $W = d_{\text{in}}$. Un MLP su immagini richiede quindi uno
strato `nn.Flatten()`, che per default appiattisce a partire da `start_dim=1` e
preserva così la dimensione del batch; lo strato lineare successivo deve avere
$d_{\text{in}} = C \cdot H \cdot W$.

**Composizione.** In una `nn.Sequential` il valore `out_features` di ciascuno
strato deve coincidere con il valore `in_features` dello strato successivo.
Talvolta, però, la dimensione si ottiene da un calcolo: è il caso degli strati
che fanno scorrere un filtro sull'immagine, nei quali `stride` e `padding`
modificano la forma dell'uscita (si veda la {doc}`sezione sulle reti
convoluzionali </DeepLearning/reti-convoluzionali>`). Consideriamo un filtro di
lato $k$ (`kernel_size`), con passo $s$ (`stride`) e riempimento $p$
(`padding`), applicato lungo un asse di lunghezza $n$. Con la dilatazione di
default (`dilation=1`), la lunghezza dell'uscita lungo quell'asse è
$\lfloor (n + 2p - k)/s \rfloor + 1$; ad esempio, con $n = 10$, $k = 3$,
$s = 2$, $p = 1$ si ottiene $5$. Il calcolo si può eseguire a mano, oppure lo
si può affidare alla libreria: `nn.LazyLinear(d_out)` deduce la dimensione
d'ingresso dal primo tensore che riceve, e materializza i pesi alla prima
chiamata. È una soluzione comoda in fase esplorativa, ma nel codice definitivo
è preferibile fissare il numero.

**Dimensione di batch.** Quasi tutti i moduli adottano la convenzione
*batch-first*, con forma $(B, \dots)$. L'eccezione è insidiosa perché non
solleva errori: `nn.RNN`, `nn.LSTM`, `nn.GRU`, `nn.MultiheadAttention` e i
moduli `nn.Transformer*` hanno `batch_first=False` di default, cioè si
aspettano un ingresso di forma $(L, B, \dots)$, dove $L$ è la lunghezza della
sequenza. Per aggiungere la dimensione di batch a un esempio singolo si usa
quindi `unsqueeze(0)` nel caso comune e `unsqueeze(1)` in questi moduli, che
tuttavia accettano anche un ingresso senza batch, di forma
$(L, d_{\text{in}})$. Per l'operazione inversa, `squeeze()` senza argomento
elimina tutte le dimensioni unitarie e, su un batch di un elemento, elimina
anche quella del batch; per questo si passa sempre l'argomento `dim` in modo
esplicito.

Per la diagnosi esiste il pacchetto `torchinfo`, da installare a parte
(`pip install torchinfo`). Dopo `from torchinfo import summary`, la chiamata
`summary(modello, input_size=(32, 3, 224, 224), col_names=("input_size",
"output_size", "num_params"))` stampa, per ogni strato, la forma in ingresso,
la forma in uscita e il numero di parametri, e mostra a colpo d'occhio il punto
in cui la catena si interrompe. Senza l'argomento `col_names` la forma in
ingresso non compare.

Senza dipendenze esterne, la catena delle forme si può verificare sul
dispositivo `meta`, sul quale i tensori hanno una forma e un tipo ma nessun
valore, e quindi non occupano memoria:

```python
from torch import nn

with torch.device("meta"):                   # forme e tipi, nessun numero
    rete = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 128), nn.ReLU(),
                         nn.Linear(128, 10))
    print(rete(torch.empty(32, 1, 28, 28)).shape)
```

```text
torch.Size([32, 10])
```

In alternativa basta inserire un `print(x.shape)` dopo ogni riga del `forward`:
è una soluzione poco elegante, ma sempre efficace.
`````

## 2. Il tipo non torna

```text
RuntimeError: mat1 and mat2 must have the same dtype, but got Byte and Float
RuntimeError: expected target dtype to be Long or Byte, but got Float
```

Il secondo errore riguarda il `dtype`, cioè il tipo dei numeri contenuti nel
tensore: numeri interi (come $3$) oppure decimali (come $3{,}0$). Quando somma
o moltiplica due tensori elemento per elemento, PyTorch li converte a un tipo
comune: un intero e un decimale, ad esempio, diventano due decimali, anche a
costo di perdere qualche cifra (`int64` e `float32` danno `float32`). Nel
prodotto fra matrici e dentro gli strati `nn`, che sono i casi dei due
messaggi, [la libreria richiede invece un tipo preciso, e preferisce fermarsi
piuttosto che indovinare quale tipo volevamo]{.pt-matita}.

I due messaggi si leggono in modo diverso. Nel primo, i due tipi sono quelli dei
due operandi, nell'ordine: prima il tensore che abbiamo passato, poi i pesi del
modello. Non vanno quindi letti come il tipo "atteso" e il tipo "trovato".
`Byte` è il nome interno di `uint8`, il tipo degli interi da $0$ a $255$, che è
quello di un'immagine appena letta da un file; `Float` è il tipo dei pesi. Il
messaggio dice dunque che un operando intero e un operando decimale si sono
incontrati in un prodotto fra matrici.

Il secondo messaggio riguarda invece le etichette, e in questo caso i nomi sono
quelli dei tipi ammessi (`Long`, cioè `int64`, gli interi lunghi), seguiti da
quello del tipo ricevuto.

Lo stesso problema produce messaggi diversi a seconda dell'operazione in cui si
presenta. Uno strato lineare scrive `mat1 and mat2 must have the same dtype`.
Uno strato convoluzionale, che fa scorrere un piccolo filtro sull'immagine (lo
descrive la {doc}`sezione sulle reti convoluzionali
</DeepLearning/reti-convoluzionali>`), scrive `Input type (unsigned char) and
bias type (float) should be the same` se ha il bias, e `expected scalar type
Byte but found Float` se non lo ha. Sono tre modi di dire la stessa cosa, e
saper riconoscere il problema comune è più utile che impararli a memoria.

`````{tab} Elementare
Un'immagine appena letta da un file è fatta di numeri interi da $0$ a $255$: è
il tipo `uint8`, il "Byte" del messaggio. Una rete neurale lavora invece con
numeri decimali, e in ingresso li vuole su una scala piccola, di solito fra $0$
e $1$. In una somma PyTorch converte i numeri da sé, ma dentro la rete non lo
fa: ogni strato si aspetta un tipo preciso, e la conversione tocca a noi.

Della conversione si occupa la trasformazione `ToTensor()`, che cambia il tipo
*e* divide per $255$, portando i valori nell'intervallo giusto. Chi la fa a mano
deve scrivere tutti e due i passaggi, `.float() / 255`. Il secondo si dimentica
spesso, e allora la rete riceve numeri $255$ volte più grandi di quelli che si
aspetta.

Esiste anche una seconda coppia di tipi che dentro la rete non si possono
combinare, e stavolta i due tipi sono entrambi decimali. I numeri con la
virgola si possono scrivere in due formati, uno lungo e uno corto, cioè con più
o con meno cifre, e strumenti diversi non scelgono lo stesso formato. Ad
esempio, una tabella di dati letta con NumPy, la libreria di Python per il
calcolo numerico, arriva nel formato lungo, mentre i pesi della rete sono
scritti in quello corto. Uno strato non accetta i due formati insieme, e la
libreria si ferma anche se i numeri sono giusti e sono decimali tutti e due.

Il messaggio chiama i due formati con i loro nomi inglesi: `Double` quello lungo
e `Float` quello corto. È il caso che fa perdere più tempo, perché la riga da
correggere sta fuori da PyTorch, molte righe più su, nel punto in cui i dati
sono stati letti. Il rimedio è lo stesso comando di prima, `.float()`, scritto
subito dopo la lettura.

Il secondo messaggio descrive il caso opposto, e riguarda le etichette. Alla
`CrossEntropyLoss` le classi vere vanno passate come numeri interi (la classe
$3$, non $3{,}0$), perché sono nomi, e non quantità: passare $3{,}0$ produce
quell'errore. Alla `BCEWithLogitsLoss`, invece, servono numeri
decimali, perché lì l'etichetta è un numero fra zero e uno. Quasi sempre è uno
dei due estremi, «no» oppure «sì», ma sono ammessi anche i valori intermedi,
che servono quando l'etichetta è incerta.

La regola pratica è convertire una volta sola e il più presto possibile, cioè
quando i dati entrano nel programma, e non a metà del training loop.
`````

`````{tab} Superiore
Il tipo decimale di default di PyTorch è `float32`, quello di NumPy è
`float64`. La funzione `torch.from_numpy(array)` conserva il `float64` e
produce un tensore che non può essere moltiplicato per i pesi `float32` del
modello: il messaggio è
`mat1 and mat2 must have the same dtype, but got Double and Float`, dove
`Double` indica `float64`. È la sorgente più insidiosa di errori di tipo,
perché ha origine fuori da PyTorch. La conversione esplicita,
`torch.from_numpy(a).float()` oppure `.to(torch.float32)`, va quindi eseguita
al confine fra le due librerie.

Quanto alla promozione dei tipi elemento per elemento (*type promotion*), si
legge spesso che PyTorch segue «le stesse regole di NumPy», ma è vero solo in
parte. Le due librerie hanno in comune otto tipi numerici di uso quotidiano:
`uint8`, i quattro interi con segno e i tre decimali, escluso il `bfloat16`,
che in NumPy non esiste. Le coppie possibili sono quindi $8^2 = 64$. Se si
confronta `torch.result_type` con `np.result_type` su ciascuna di esse, dieci
coppie danno risultati diversi, e sono tutte formate da un intero e da un
decimale: a differenza di NumPy, in PyTorch un intero non porta mai un decimale
a una precisione più alta.

Ad esempio, `int64 + float32` dà `float32` in PyTorch e `float64` in NumPy;
analogamente, `torch.tensor([1,2,3]) * 2.5` dà `float32`, mentre
`np.array([1,2,3]) * 2.5` dà `float64`. Questa differenza fra le regole delle
due librerie rende ancora più insidioso il `float64` che arriva da NumPy: lo
stesso calcolo, eseguito da una parte o dall'altra del confine, produce tipi
diversi.

Il quadro completo dei tipi che si incontrano è il seguente:

| Contenuto | dtype atteso | Note |
|---|---|---|
| Immagini, feature, attivazioni | `torch.float32` | il default dei pesi |
| Etichette per `CrossEntropyLoss` | `torch.int64` (`long`) | indici di classe, shape $(B,)$; oppure `float32` di shape $(B,K)$, cioè probabilità |
| Etichette per `BCEWithLogitsLoss` | `torch.float32` | shape uguale ai logit |
| Maschere booleane | `torch.bool` | per `masked_fill` e le maschere di attenzione |
| Immagini appena lette | `torch.uint8` | da convertire, e da scalare in $[0,1]$ |

La riga della `CrossEntropyLoss` spiega anche perché il suo messaggio parla di
«target dtype» e non di «scalar type». Da PyTorch 1.10, infatti, questa loss
accetta *anche* target `float`, purché abbiano la stessa shape dei logit, e li
interpreta come probabilità di classe: è la forma che serve per il *mixup* e
per la distillazione. Un target `float` di shape $(B,)$ ha quindi un tipo
sbagliato e non una forma sbagliata, ed è per questo che l'errore parla di
tipi.

Anche `float16` e `bfloat16` seguono queste regole. La precisione mista,
trattata in [prestazioni](prestazioni.md), non si ottiene convertendo i tensori
a mano, ma affidando le conversioni a `torch.autocast`, che sa quali operazioni
si possono eseguire a precisione ridotta e quali no.
`````

## 3. Il dispositivo non torna

```text
RuntimeError: Expected all tensors to be on the same device,
but found at least two devices, cuda:0 and cpu!
```

Il terzo errore è il più semplice da diagnosticare e il più fastidioso da
prevenire: due tensori che devono partecipare alla stessa operazione si trovano
in due memorie diverse.

`````{tab} Elementare
La CPU ha la sua memoria e la GPU ha la sua: sono come due stanze separate, e
da una non si vede che cosa c'è nell'altra. Un'operazione richiede che entrambi
i tensori su cui lavora stiano nella stessa stanza, e il trasloco da una stanza
all'altra va chiesto esplicitamente con `.to(device)`.

Il caso più tipico è quello in cui si sposta il modello e ci si dimentica dei
dati:

```{code-block} python
:class: pt-non-eseguibile

device = "cuda" if torch.cuda.is_available() else "cpu"
modello = modello.to(device)               # il modello trasloca...

for X, y in loader:
    X, y = X.to(device), y.to(device)      # ...e i dati devono seguirlo
    ...
```

Fra le due righe c'è una differenza sottile, che riguarda il segno `=`. Nella
prima, quella del modello, il `=` si potrebbe togliere: anche senza
assegnazione, `modello.to(device)` sposta il modello sul posto, e dopo quella
riga il modello si trova nell'altra stanza. Nella seconda, quella dei dati, il
segno invece è indispensabile.

La chiamata `X.to(device)`, infatti, non modifica `X`: crea una copia di `X`
nell'altra stanza e restituisce quella copia (a meno che `X` non si trovi già
lì, nel qual caso restituisce `X` stesso). Se non la si salva, la copia va
persa, ed è per questo che nella riga dei dati si scrive `X = X.to(device)`.
Senza il `=` la riga sembra funzionare ma non fa nulla, e nessun errore compare
finché il tensore non arriva al modello.

Un altro caso, che sfugge quasi sempre, riguarda un tensore creato dentro il
modello mentre lavora. Una riga come `torch.ones(...)` crea il tensore nella
stanza della CPU, perché nessuno le ha detto dove crearlo, e il modello, che si
trova nell'altra stanza, se lo ritrova davanti come qualcuno entrato dalla
porta sbagliata. [Il rimedio è guardare in quale stanza si trova un dato che si
ha già a disposizione, invece di scrivere il nome della stanza dentro il
modello]{.pt-matita}: `torch.ones(..., device=x.device)` crea il tensore dove
serve, qualunque sia la stanza.

I dati che appartengono al modello (una tabella di riferimento, una media da
sottrarre) vanno dichiarati come suoi con
`self.register_buffer("nome", tensore)`. In questo modo traslocano insieme al
modello e, quando lo si salva su disco, finiscono nel file con lui. Un tensore
conservato come una variabile qualsiasi resta indietro in tutti
e due i casi, e l'errore compare il giorno in cui si passa alla GPU.

Anche il ritorno richiede un trasloco. Un risultato calcolato nella stanza della
GPU porta con sé la catena delle operazioni che lo hanno prodotto, che la
libreria conserva perché le servirà per correggere i pesi; per questo, così
com'è, non lo si passa agli strumenti che disegnano i grafici. Prima lo si
stacca da quella catena, poi lo si riporta nella stanza della CPU, infine lo si
consegna a NumPy, e a quel punto è un numero come gli altri. Nel codice sono i
tre passaggi di `tensore.detach().cpu().numpy()`.
`````

`````{tab} Superiore
Il metodo `nn.Module.to()` opera in-place sui parametri e sui *buffer*
registrati e restituisce `self`; `Tensor.to()`, invece, è una funzione pura,
che restituisce un nuovo tensore (o lo stesso oggetto, se si trova già sul
dispositivo giusto). Ne segue che il risultato del secondo va sempre assegnato,
mentre per il primo l'assegnazione è facoltativa.

Il caso che sfugge quasi sempre è quello di un tensore creato dentro il
`forward`:

```{code-block} python
:class: pt-non-eseguibile

def forward(self, x):
    maschera = torch.ones(x.shape[-1])            # nasce su CPU: errore
    maschera = torch.ones(x.shape[-1], device=x.device)   # corretto
```

[Dentro un modulo il dispositivo si deduce da un tensore già disponibile
(`x.device`) oppure dai parametri del modulo stesso
(`next(self.parameters()).device`)]{.pt-matita}, e mai da una variabile globale
`device`.

Per le costanti che appartengono al modello, come una tabella di codifiche
posizionali o una media di normalizzazione, la soluzione corretta è
`self.register_buffer("nome", tensore)`. I **buffer** non sono parametri,
cioè non ricevono gradiente, ma seguono il modulo nelle chiamate a `.to()`,
finiscono nello `state_dict` e si salvano insieme a lui.

Infine, un tensore ancora collegato al grafo di autograd non si passa a NumPy.
La sequenza completa è `tensore.detach().cpu().numpy()`: `detach` lo stacca dal
grafo, `cpu` lo riporta nella memoria della CPU e `numpy` lo converte.
`````

## Un metodo, non un rimedio

[I tre errori si risolvono in trenta secondi, *se* si legge il
messaggio]{.pt-matita}. Il metodo con cui si risolvono, però, funziona anche
sugli errori che nessun elenco contiene, compresi quelli che compariranno il
mese prossimo.

1. **Leggi il traceback dal basso verso l'alto.** Quando un programma Python si
   ferma, non stampa una frase ma un elenco: è il *traceback*, la catena delle
   chiamate che hanno portato all'errore, dalla prima riga eseguita (in cima)
   fino al punto in cui il programma si è interrotto (in fondo). L'ultima riga
   dice *che cosa* è successo. Risalendo l'elenco si trova la prima riga di
   codice *tuo*, che è il punto da esaminare, e non le venti righe interne di
   PyTorch che le stanno sotto.
2. **Stampa la terna.** Scrivi `print(x.shape, x.dtype, x.device)` subito prima
   della riga che produce l'errore, e fai lo stesso per l'altro operando. Quasi
   sempre, a quel punto, l'errore diventa evidente.
3. **Riduci il problema.** Usa un batch solo, un esempio solo, un modello di due
   strati. Un errore che resta anche dopo la riduzione si trova in un minuto.
4. **Fai una prova a vuoto prima di addestrare.** Un `forward` su un tensore
   finto della forma giusta (`torch.randn(2, 3, 224, 224)`) verifica in un
   istante l'intera catena di strati, senza aspettare che il `DataLoader`
   cominci a fornire i dati.

## Gli altri classici

I tre errori principali si presentano con un messaggio. [Gli altri sono
peggiori, perché non danno nessun messaggio d'errore]{.pt-matita}: il codice
gira, le curve della loss dicono poco o dicono il falso, e sullo schermo non
c'è niente di rosso da leggere.

```{figure} ../figures/overfitting-memoria.svg
:name: fig-curva-nervosa
:alt: "Una decina di punti disposti lungo una tendenza crescente, attraversati da due curve. La prima è quasi una retta e coglie la tendenza generale, lasciando i punti un po’ sopra e un po’ sotto. La seconda è nervosa, sale e scende fra un punto e l'altro e passa esattamente per ognuno."
:width: 92%

La curva che passa per tutti i punti non ha capito meglio: ha memorizzato. Sul
training set il suo errore è zero, e questo deve insospettire.
```

La {numref}`fig-curva-nervosa` mostra un errore silenzioso frequente, e ne fa
vedere la causa più che il sintomo: una curva che passa per ogni punto invece di
seguire la tendenza dei dati. Il sintomo si vede invece sulle due loss: quella
di addestramento scende benissimo, mentre quella di validazione risale. Il
codice funziona e in PyTorch non c'è niente da correggere: per questo l'errore
si scopre tardi. È l'overfitting, già descritto nella {doc}`sezione su
overfitting e validazione </MachineLearning/overfitting-validazione>`. Il
paragrafo «Quando fermarsi» della {doc}`sezione sul training loop
<addestramento>` mostra come interrompere l'addestramento in tempo, con
l'arresto anticipato.

- **`optimizer.zero_grad()` dimenticato.** Senza quella riga i gradienti si
  sommano invece di sostituirsi, e all'iterazione $t$ l'aggiornamento usa la
  somma dei $t$ gradienti calcolati fino a quel momento, cioè circa $t$ volte la
  correzione media. L'effetto visibile dipende dall'ottimizzatore e dal passo, e
  non va nel verso che ci si aspetterebbe: con SGD e un passo corto, all'inizio
  la loss può perfino scendere più in fretta; con un passo lungo esplode; con
  Adam e il passo di default l'esito dipende dal problema. In nessun caso
  compare un messaggio, e la curva della loss, anche quando esplode, non ne
  indica la causa.
- **Predizione e target di forma diversa.** Se le predizioni formano una colonna
  di otto numeri e le etichette una riga di otto, `nn.MSELoss` e `nn.L1Loss` non
  si fermano. Allineano le due forme allargandole (è il *broadcasting* già visto
  sui tensori) e confrontano ogni predizione con ogni etichetta, cioè
  sessantaquattro coppie invece di otto. Il numero che ne risulta è una media di
  errori incrociati, priva di significato, e non sbaglia in un verso preciso: a
  seconda degli esempi può risultare più basso o più alto del valore giusto, e
  quindi guardandolo non ci si accorge di nulla. Un avviso nomina il problema
  (*«Using a target size that is different to the input size»*), ma è un
  `UserWarning`, che Python stampa una sola volta per ogni messaggio distinto:
  compare alla prima chiamata della loss e poi non si ripete (se l'ultimo batch
  è più corto, i messaggi diventano due). Il modello passa la notte a
  ottimizzare l'obiettivo sbagliato, mentre l'unica traccia del problema è
  scorsa via sullo schermo all'inizio.

  La `BCEWithLogitsLoss` fa eccezione: rifiuta le due forme e lo segnala con un
  `ValueError` (`Target size (...) must be the same as input size (...)`, con
  le due forme fra parentesi), invece del solito `RuntimeError`. Il rimedio è
  una riga sola, da scrivere prima delle loss che confrontano due tensori della
  stessa forma (`MSELoss`, `L1Loss`, `BCEWithLogitsLoss`):
  `assert pred.shape == target.shape`. Con la `CrossEntropyLoss` e le classi
  date come numeri interi, invece, le forme sono diverse per costruzione, perché
  il modello produce un punteggio per ogni classe, mentre l'etichetta indica una
  sola classe per esempio, e l'asserzione fallirebbe sempre.
- **`optimizer.step()` dimenticato.** Il programma calcola i gradienti ma non
  aggiorna mai i pesi: la loss resta piatta, identica, epoca dopo epoca.
- **Softmax applicata due volte.** Se l'ultimo strato del modello è già una
  `nn.Softmax` e si usa `nn.CrossEntropyLoss`, che vuole i logit, la
  trasformazione viene applicata due volte: il modello impara comunque
  qualcosa, ma molto peggio. Il paragrafo sulle funzioni di perdita della
  sezione sui {doc}`moduli <moduli>` spiega il perché, e mostra anche il valore
  minimo sotto cui, con una softmax di troppo, la loss non riesce a scendere.
- **`model.eval()` dimenticato in valutazione.** Il modello resta in modalità
  di addestramento, cioè si comporta come quando impara: il dropout continua a
  spegnere neuroni a caso, e la batch norm continua a normalizzare con le
  statistiche del batch che sta elaborando, invece che con quelle raccolte
  durante l'addestramento. Sono gli strati che cambiano comportamento fra
  addestramento e valutazione, descritti nella sezione su
  [studiare e dare l'esame](addestramento.md). Le metriche cambiano a ogni
  esecuzione, e non sono per forza peggiori: con la sola batch norm possono
  perfino risultare migliori. C'è poi un altro danno: in modalità di
  addestramento la batch norm aggiorna le proprie statistiche sui dati di
  validazione, e quindi il modello esce modificato da una valutazione fatta
  male.
- **Memoria che cresce a ogni epoca.** Il tensore `perdita` contiene un numero
  *più* la catena di operazioni che lo ha prodotto, e l'accumulo
  `totale += perdita` mantiene in memoria la catena di ogni batch, una dopo
  l'altra. In addestramento la `backward()` ha già liberato i valori intermedi e
  restano soltanto i nodi della catena, per cui la memoria cresce lentamente, ma
  senza fermarsi. In valutazione senza `torch.no_grad()`, invece, nessuna
  `backward()` libera la memoria, e per ogni batch restano anche i valori
  intermedi: dopo qualche centinaio di iterazioni la memoria si esaurisce (*out
  of memory*). In tutti e due i casi il rimedio è `perdita.item()`, che estrae
  il numero e libera la catena.
- **`shuffle=True` sul `DataLoader` di test.** Di per sé non è un errore, ma
  impedisce di confrontare le predizioni con le etichette in un ordine stabile.
  L'accuratezza invece non cambia: con `model.eval()` è identica cifra per cifra
  con il mescolamento attivo e disattivo, perché gli esempi
  sono gli stessi, in un ordine diverso. L'unico numero che cambia è la media
  delle medie calcolate per batch: l'ultimo batch, più piccolo degli altri,
  contiene ogni volta esempi diversi, e nella media pesa quanto gli altri. È un
  errore di calcolo a sé, spiegato in
  [dal notebook agli script](dal-notebook-agli-script.md), che ne descrive anche
  la correzione.
- **La loss diventa `nan`.** La sigla `nan` sta per *not a number* ed è il
  valore che i computer usano per dire "questo calcolo non ha un risultato". Si
  ottiene dividendo zero per zero, oppure sottraendo fra loro due infiniti
  (l'infinito è il valore che assume un numero cresciuto oltre il limite
  rappresentabile). Quando compare al posto della loss, il primo sospettato è
  un learning rate troppo alto, che ha fatto divergere i pesi. Altrimenti la
  causa va cercata nel calcolo. Può essere un denominatore che si annulla da
  qualche parte, e il caso più frequente è la divisione per una deviazione
  standard nulla, cioè calcolata su un gruppo di numeri tutti uguali. Oppure
  può essere il logaritmo di una probabilità esattamente pari a $0$, che non è
  una divisione per zero: vale meno infinito, e diventa un `nan` appena
  quell'infinito viene moltiplicato per zero o sommato a un infinito di segno
  opposto.

  I rimedi sono meccanici: dividere il learning rate per tre o per
  dieci, e sommare al denominatore un numero minuscolo, perché non possa mai
  annullarsi. Quel numero si indica con $\varepsilon$ (epsilon) e vale $10^{-5}$
  negli strati che normalizzano, $10^{-8}$ dentro Adam.

Per sapere *dove* nasce un `nan` si usa il **rilevatore di anomalie** di
autograd (*anomaly detection*), `torch.autograd.set_detect_anomaly(True)`.
Quando è attivo, ferma la `backward()` sulla prima operazione che restituisce
un `nan` e stampa la riga della passata in avanti che l'ha creata.
Poiché rallenta molto il calcolo, lo si attiva solo mentre si cerca l'errore.
Vediamolo all'opera su un logaritmo di zero moltiplicato per zero:

```python
w = torch.zeros(3, requires_grad=True)
with torch.autograd.set_detect_anomaly(True):
    try:
        (torch.log(w) * 0).sum().backward()   # log(0) = -inf; -inf * 0 = nan
    except RuntimeError as e:
        print(e)
```

```text
Function 'LogBackward0' returned nan values in its 0th output.
```

Se invece i gradienti esplodono prima di arrivare al `nan`, se ne può limitare
la norma con `torch.nn.utils.clip_grad_norm_(modello.parameters(), 1.0)`, una
chiamata da scrivere fra `backward()` e `step()`.

Il caso dello `zero_grad` dimenticato nasconde un meccanismo preciso, che spiega
perché la diagnosi cambia a seconda dell'ottimizzatore.

`````{tab} Elementare
Dimenticare quella riga è come lasciare sempre sul tavolo il foglio delle
correzioni, senza mai cambiarlo. Al primo giro sul foglio c'è scritta una
correzione, al secondo due, al decimo dieci, e ogni volta ti correggi seguendo
l'intero foglio. All'inizio sembra andare meglio, perché le correzioni spingono
tutte nella stessa direzione, e ti avvicini alla risposta giusta più in fretta
di chi cambia foglio a ogni giro.

Quando arrivi alla risposta, però, non ti fermi, perché sul foglio c'è ancora
la spinta di tutti i giri precedenti: la superi, torni indietro e la superi di
nuovo. Con passi piccoli continui a oscillarle intorno per sempre; con passi
grandi le oscillazioni crescono a ogni giro, e l'errore esplode.

Adam, l'ottimizzatore che si prova per primo, divide ogni volta la spinta per la
sua grandezza abituale. In questo modo, con il passo normale, evita
l'esplosione, ma la spinta dei giri precedenti resta: a seconda del problema
arriva comunque alla risposta giusta, oppure si blocca a metà strada. È il caso
peggiore, perché la curva dell'errore non mostra niente di strano; e se il
passo è grande, esplode anche Adam.
`````

`````{tab} Superiore
Con SGD il bug ha un nome preciso. Se nessuno azzera `p.grad`, l'aggiornamento
diventa $\theta_{t+1} = \theta_t - \eta \sum_{s \le t} \mathbf{g}_s$. È la
discesa con momento della {doc}`sezione sull'ottimizzazione
</Matematica/analisi-ottimizzazione>`, con coefficiente $1$ e nessuno
smorzamento, e percorre cifra per cifra lo stesso cammino di
`optim.SGD(params, lr=eta, momentum=1.0)` eseguito con il ciclo corretto. Un
momento senza attrito accelera all'inizio, e per qualche centinaio di passi la
loss può restare perfino *sotto* quella del ciclo corretto; il moto, però, non
si ferma mai.

Consideriamo una loss quadratica di curvatura $\lambda$. Su di essa l'iterazione
diventa $\theta_{t+1} = (2 - \eta\lambda)\,\theta_t - \theta_{t-1}$, una
ricorrenza lineare le cui radici caratteristiche hanno modulo $1$ per
$0 < \eta\lambda < 4$. In quell'intervallo il parametro oscilla attorno al
minimo con ampiezza costante; oltre la soglia l'ampiezza cresce a ogni
iterazione, e la loss esplode.

Con Adam e il passo di default la loss non esplode, per una ragione strutturale.
Adam non usa il gradiente così com'è, ma lo divide per una stima della sua
grandezza tipica: un fattore *costante* che moltiplica il gradiente compare
quindi al numeratore e al denominatore, si semplifica, e la lunghezza del passo
non cambia. Qui però il fattore non è costante, perché cresce con $t$. Le due
medie di Adam, quella dei gradienti al numeratore e quella dei loro quadrati al
denominatore (come le scrive la {doc}`sezione sul training loop
<addestramento>`), hanno memorie diverse: la prima è corta e segue rapidamente
i cambiamenti, la seconda è lunga e reagisce in ritardo. Di conseguenza il
passo effettivo cresce, lentamente.

Con un passo grande questa crescita basta a far divergere anche Adam, mentre
con il passo di default l'esito dipende dal problema. La normalizzazione
elimina la scala, ma non la memoria: la direzione del passo resta quella della
somma di tutti i gradienti osservati, cioè quella di un momento senza attrito,
che in prossimità del minimo lo scavalca invece di fermarvisi. Su un batch
costruito apposta per essere memorizzato, la loss con il bug può arrivare a zero
come quella del ciclo corretto; su una regressione con una rete piccola,
invece, può restare bloccata molto più in alto. In nessuno dei due casi si
osserva una divergenza o compare un messaggio: la curva non rivela il bug, e il
caso peggiore è quindi quello dell'ottimizzatore che si prova per primo.
`````

## Il grafico è il messaggio d'errore

Gli errori che si annunciano lasciano un traceback. Per quelli silenziosi lo
strumento diagnostico più usato è un grafico: le due curve della loss, di
addestramento e di validazione, epoca per epoca.

[Il grafico va guardato dall'epoca uno, e non alla fine]{.pt-matita}. Chi
aspetta il termine dell'addestramento per tracciare le curve, su un modello di
dimensioni reali, scopre dopo sei ore un difetto che si poteva leggere già dopo
due epoche. Stampare due numeri a fine epoca e disegnarli è immediato; non
farlo può far perdere una notte di GPU.

```{figure} ../figures/curve-di-addestramento.svg
:name: fig-curve-diagnosi
:alt: "Quattro grafici della loss per epoca, ciascuno con la curva di addestramento e quella di validazione: nel primo restano entrambe alte e piatte, nel secondo scendono insieme con un divario stabile, nel terzo quella di addestramento continua a scendere mentre quella di validazione risale dopo un minimo segnato, nel quarto oscillano entrambe senza una tendenza chiara."
:width: 95%

Quattro forme e quattro diagnosi. La forma della coppia di curve dice più del
valore finale della loss, e per questo va disegnata mentre l'addestramento
gira.
```

Le quattro forme della {numref}`fig-curve-diagnosi` coprono i casi più
frequenti.

**Non impara.** Le curve restano alte e piatte, ma occorre distinguere. Se la
loss è identica epoca dopo epoca, il problema non riguarda l'apprendimento: è un
bug, e i sospetti sono pochi (manca `optimizer.step()`, il learning rate è zero,
i parametri sono congelati da un `requires_grad=False` di troppo, oppure la loss
su cui si esegue la retropropagazione non è collegata all'uscita del modello).
Se invece la loss scende pochissimo, ma scende, si tratta di *underfitting*: il
modello non ha abbastanza capacità, oppure il passo è troppo corto, oppure le
feature non contengono l'informazione necessaria.

**Sano.** Entrambe le curve scendono, quella di validazione sta un po’ sopra
l'altra, e il divario fra le due resta più o meno costante. Un divario c'è quasi
sempre e non indica un problema: ciò che va sorvegliato è se si allarga.

**Overfitting.** La curva di addestramento continua a scendere, mentre quella di
validazione tocca un minimo e poi risale. Il rimedio, l'arresto anticipato, è
descritto in [quando fermarsi](addestramento.md). Soprattutto nei modelli con
molti più parametri che esempi da imparare, però, la risalita può non essere
definitiva: se si continua ad addestrare, la validazione può tornare a scendere
una seconda volta. È il fenomeno della *doppia discesa* (*double descent*), che
la {doc}`sezione su overfitting e validazione
</MachineLearning/overfitting-validazione>` descrive in tutte e due le sue
forme, quella che dipende dal numero di parametri e quella che dipende dalle
epoche.

In pratica l'arresto anticipato resta la regola, ma chi ha tempo a disposizione
può continuare oltre il primo minimo, conservando la copia migliore del modello,
e osservare se la seconda discesa arriva.

**Passo troppo lungo.** Le curve oscillano vistosamente, a volte con una
tendenza generale alla discesa, che però i salti nascondono. In questo caso
l'ottimizzatore scavalca il minimo a ogni passo, oppure il gradiente è così
rumoroso da non indicare più una direzione stabile.

`````{tab} Elementare

Per ogni forma della curva c'è una regola pratica.

Se la curva è piatta come un tavolo, c'è un errore nel codice, e va cercato nel
ciclo di addestramento prima di modificare qualunque impostazione. Se scende
appena, allunga il passo: moltiplicalo per tre, invece di aumentarlo del dieci
per cento, perché la misura giusta può trovarsi mille volte più in là. Se non
basta, ingrandisci il modello.

Se la curva cala in fretta all'inizio e poi si ferma su un valore mediocre, il
passo è troppo lungo per raggiungere il punto più basso, e va accorciato. Se il
divario fra le due curve si allarga, servono dei freni, cioè qualcosa che renda
più difficile al modello imparare a memoria (deformare un po’ gli esempi a ogni
giro, spegnere a caso qualche neurone), oppure, più semplicemente, fermarsi
prima.

La curva che salta, invece, ha due cause che producono lo stesso sintomo ma
richiedono rimedi diversi. O il passo è troppo lungo, e il modello scavalca il
punto più basso a ogni giro; oppure i mazzetti sono troppo piccoli, e con pochi
esempi alla volta la direzione che il modello ricava è una media imprecisa, che
cambia molto da un giro all'altro.

Per distinguerle basta una prova: quadruplica il mazzetto, lasciando il passo
com'è, e guarda di nuovo le curve. Se il tremolio si calma, la causa era la
media imprecisa; se invece le curve saltano come prima, la colpa è del passo, e
ingrandire i mazzetti non serve a niente, perché richiede più calcolo senza
alcun vantaggio. Si quadruplica il mazzetto, invece di raddoppiarlo, perché il
tremolio diminuisce con la radice quadrata del numero di esempi a ogni giro, e
la radice di quattro è due. Quadruplicando gli esempi il tremolio si dimezza,
mentre raddoppiandoli se ne toglie meno di un terzo, e a occhio la differenza
non si vede.

Prima di lanciare l'addestramento vero si fa il collaudo dei dieci esempi,
quello del {doc}`flusso di lavoro <flusso-di-lavoro>`: si prende un solo
mazzetto di esempi, una decina, senza freni e con un passo normale, e si
addestra il modello finché la loss non arriva quasi a zero. Se la rete, che ha
più pesi che esempi, non ci riesce, quasi sempre qualcosa si è rotto lungo la
catena, e i guasti possibili sono pochi: le etichette non corrispondono più agli
esempi a cui erano associate; una trasformazione ha rovinato i dati lungo il
percorso; la loss si calcola su una grandezza sbagliata; oppure la correzione
non arriva fino a tutti i pesi.

`````

`````{tab} Superiore

Il learning rate lascia sulle curve una traccia riconoscibile, che conviene
imparare a leggere, perché è l'iperparametro a cui l'addestramento è più
sensibile {cite}`goodfellow2016deep`. Se il learning rate è troppo alto, la loss
esplode oppure resta alta e irregolare, e nel caso estremo diventa `nan`. Se è
alto, la loss cala in fretta nelle prime iterazioni e poi si assesta su un
valore mediocre, perché il passo è troppo lungo per scendere nel fondo del
minimo. Se è troppo basso, la loss scende in modo quasi lineare e molto
lentamente, senza mai piegare. Se è giusto, cala rapidamente e continua a
migliorare. Poiché la scala giusta cambia di ordini di grandezza da un problema
all'altro, la si esplora moltiplicando o dividendo per tre, e non con
aggiustamenti percentuali.

Il rumore delle curve ha due sorgenti diverse, che si riconoscono dal
comportamento dell'oscillazione. Un passo troppo lungo produce oscillazioni che
non si riducono aumentando la dimensione del batch. Il rumore del gradiente,
invece, è proporzionale a $1/\sqrt{B}$, dove $B$ è la dimensione del batch, e
quindi quadruplicando il batch la sua ampiezza si dimezza. La prova va fatta
quadruplicando e non raddoppiando, perché raddoppiare il batch riduce il rumore
solo del 29%, una differenza che su curve rumorose a occhio non si distingue.
Se con $B$ quadruplicato le curve si calmano visibilmente, l'oscillazione era
dovuta al rumore di campionamento; se non cambia nulla, la causa è il passo. La
prova si esegue a learning rate invariato, in modo che il passo medio resti lo
stesso e cambi soltanto il rumore.

Il collaudo canonico prima di ogni addestramento vero e proprio consiste nel
sovradattare di proposito un batch solo: si prendono otto o dieci esempi, si
disattiva ogni regolarizzazione e si addestra il modello su quegli esempi per
qualche centinaio di iterazioni. Un modello sano arriva a una loss praticamente
nulla, perché memorizzare dieci esempi è alla portata di qualunque rete che non
sia minuscola. Per un modello minuscolo, invece, il fallimento è atteso: una
regressione lineare con sei parametri, ad esempio, non ci riesce. Il solo
numero dei parametri, però, non basta a dire se un modello è in grado di farlo.

Se il modello non ci riesce con un learning rate ordinario (per Adam,
$10^{-3}$) e senza regolarizzazione, il difetto è quasi sempre nella catena di
elaborazione: etichette disallineate rispetto agli ingressi, una trasformazione
che distrugge il segnale, una loss calcolata su una grandezza sbagliata, oppure
un gradiente che non arriva a tutti i parametri.

`````

### Quando la validazione va meglio dell'addestramento

Una forma delle curve confonde chiunque la incontri per la prima volta: la
curva di validazione sta sotto quella di addestramento. Sembra impossibile,
perché il modello ha visto i dati di addestramento e non quelli di validazione.
[Quasi sempre, però, non c'è nulla di rotto]{.pt-matita}, e le spiegazioni
possibili sono quattro.

1. Si stanno confrontando due misure prese in momenti diversi. La loss di
   addestramento che si stampa è di solito la media su tutti i batch
   dell'epoca, calcolata *mentre* i pesi cambiavano, e quindi risente anche dei
   pesi peggiori di inizio epoca. La loss di validazione, invece, si calcola
   alla fine dell'epoca, con i pesi migliori. Nelle prime epoche, quando il
   miglioramento all'interno di una singola epoca è grande, questa differenza
   basta a invertire l'ordine delle due curve.
2. La regolarizzazione è attiva solo in addestramento. Il dropout spegne
   neuroni e la data augmentation deforma gli esempi durante il training, ma
   non in valutazione: la rete che produce la loss di addestramento è quindi
   una rete indebolita, mentre quella che produce la loss di validazione non lo
   è.
3. Il set di validazione è più facile. Può succedere per caso, con insiemi di
   validazione piccoli, oppure in modo sistematico, se la separazione non è
   stata casuale e i casi difficili sono finiti tutti da una parte sola.
4. L'addestramento è durato poco. Nelle prime epoche il modello non ha ancora
   memorizzato niente, e quindi sui dati che ha già visto non ha alcun
   vantaggio.

Le prime due spiegazioni, in particolare, si verificano in un minuto: si
ricalcola la loss di addestramento a fine epoca, con `model.eval()` e senza
augmentation, sugli stessi pesi con cui si misura la validazione.
L'augmentation va tolta a mano, perché sta nella `transform` del `Dataset` ed
`eval()` non la tocca. Se il paradosso sparisce, vuol dire che non c'era.

```{code-block} python
:class: pt-non-eseguibile

# Registrare la storia costa due liste, e senza storia non c'è diagnosi.
storia = {"train": [], "val": []}

for epoca in range(n_epoche):
    modello.train()
    somma, n = 0.0, 0
    for X, y in loader_train:
        ...                                   # i cinque passi soliti
        somma += perdita.item() * X.size(0)   # .item(): niente grafo in memoria
        n += X.size(0)
    storia["train"].append(somma / n)

    modello.eval()                            # niente dropout (non l'augmentation)
    with torch.no_grad():
        somma, n = 0.0, 0
        for X, y in loader_val:
            somma += loss_fn(modello(X), y).item() * X.size(0)
            n += X.size(0)
    storia["val"].append(somma / n)

    # stampare a ogni epoca, non alla fine: è tutto il punto
    print(f"epoca {epoca:3d}  train {storia['train'][-1]:.4f}  val {storia['val'][-1]:.4f}")

import matplotlib.pyplot as plt
plt.plot(storia["train"], label="addestramento")
plt.plot(storia["val"], label="validazione", linestyle="--")
plt.xlabel("epoche"); plt.ylabel("loss"); plt.legend()
```

Gli errori incontrati sono dodici: tre che si annunciano con un messaggio,
otto silenziosi e l'overfitting, che si riconosce dalle curve.
Per tutti vale lo stesso metodo: leggere il messaggio dal basso, stampare la
terna, ridurre il problema, fare una prova a vuoto e, per gli errori
silenziosi, disegnare le due curve dalla prima epoca.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un tensore ha una forma, un tipo e un dispositivo: quasi ogni messaggio
  d'errore di PyTorch riguarda uno di questi tre attributi, e la prima cosa da
  fare è stamparli tutti e tre, per il tuo dato e per l'altro operando.
- Forma: manca lo strato che srotola l'immagine, due strati consecutivi non
  combaciano, oppure all'esempio singolo manca il lato del mazzetto.
- Tipo: numeri decimali per i dati, numeri interi per le etichette quando la
  risposta è una categoria fra tante. Le immagini appena lette sono fatte di
  interi da 0 a 255, e vanno convertite una volta sola, appena entrano nel
  programma.
- Dispositivo: `modello.to(device)` sposta il modello sul posto, mentre
  spostare un dato produce una *copia*, e se non la riassegni è come non averlo
  spostato.
- Il metodo vale più dei singoli rimedi: leggi l'errore dall'ultima riga in su,
  stampa forma, tipo e dispositivo, riduci il problema a un esempio solo e prova
  la catena con un dato finto prima di lanciare l'addestramento vero.
- Gli errori peggiori sono quelli silenziosi, che non producono nessun
  messaggio: le correzioni del giro precedente non azzerate, la softmax
  applicata due volte, la modalità di studio lasciata attiva durante l'esame, la
  perdita accumulata per intero invece che ridotta al suo numero, e la
  predizione confrontata con un'etichetta di forma diversa, che si aggancia lo
  stesso e produce un numero senza senso.
- Per gli errori silenziosi il messaggio d'errore è la coppia di curve, che va
  disegnata dalla prima epoca. Se la curva è piatta come un tavolo, c'è un
  errore nel codice; se scende appena, il passo è corto o il modello è piccolo;
  se salta, il passo è lungo o i mazzetti sono troppo piccoli; se la distanza
  fra le due curve si allarga, servono i freni.
- Far imparare a memoria dieci esempi, con un passo normale e senza freni, è il
  collaudo più economico che esista: se il modello non ci riesce, quasi sempre
  il difetto sta nel codice.
- Una curva di validazione sotto quella di addestramento di solito è normale:
  il numero dell'addestramento è una media calcolata mentre il modello stava
  ancora cambiando, e i freni che si usano solo durante lo studio penalizzano
  soltanto l'addestramento.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un tensore è caratterizzato da forma, tipo e dispositivo: quasi ogni
  `RuntimeError` di PyTorch riguarda uno di questi tre attributi.
- Forma: manca `nn.Flatten()`, due strati consecutivi non combaciano, oppure
  manca la dimensione del batch (`unsqueeze(0)`). `torchinfo.summary` mostra
  la forma strato per strato.
- Tipo: `float32` per i dati, `int64` per le etichette della
  `CrossEntropyLoss`, `float32` per quelle della `BCEWithLogitsLoss`. NumPy
  produce `float64`, che va convertito al confine fra le due librerie.
- Dispositivo: `modello.to(device)` modifica il modello sul posto, mentre
  `x.to(device)` restituisce una copia da riassegnare. I tensori creati nel
  `forward` vanno creati con `device=x.device`, e le costanti del modello vanno
  registrate con `register_buffer`.
- Il metodo vale più dei singoli rimedi: leggere il traceback dal basso,
  stampare la terna, ridurre il problema, fare una prova a vuoto con un tensore
  finto.
- Gli errori peggiori sono quelli silenziosi: lo `zero_grad` mancante (con SGD
  e passo corto la loss all'inizio può perfino scendere più in fretta, con
  passo lungo esplode; con Adam e il passo di default l'esito dipende dal
  problema e la curva non rivela il bug, che è il caso peggiore; con un passo
  grande diverge anche Adam), la softmax doppia, l’`eval()` dimenticato, il
  `.item()` dimenticato nell'accumulo (e in valutazione senza
  `torch.no_grad()` la memoria si esaurisce), e le forme di predizione e target
  che si allineano per broadcasting (`assert pred.shape == target.shape` prima
  delle loss che confrontano forme uguali: MSE, L1, BCE).
- Per gli errori silenziosi il messaggio d'errore è la coppia di curve, che va
  disegnata dall'epoca uno. Una loss perfettamente piatta indica un bug; una
  che scende appena, un passo corto o un modello piccolo; una che oscilla, un
  passo lungo o un batch piccolo. Un divario che si allarga richiede
  regolarizzazione o arresto anticipato.
- Sovradattare di proposito un batch da dieci esempi è il collaudo più
  economico che esista: se il modello non ci riesce con un learning rate
  ordinario e senza regolarizzazione, il difetto è quasi sempre nella catena.
- Una loss di validazione inferiore a quella di addestramento di solito non è
  un errore: la loss di training è una media calcolata mentre i pesi
  cambiavano, e dropout e augmentation penalizzano solo il training.
```
`````

Il codice degli esempi è codice da notebook, e il notebook, per esplorare, è lo
strumento giusto. Quando però lo stesso codice deve durare più di un
pomeriggio, ed essere rieseguito da altri, o da te fra un mese, deve cambiare
forma: è il passaggio {doc}`dal notebook agli script
<dal-notebook-agli-script>`.
