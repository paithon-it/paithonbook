---
titolo_ricerca: "Training loop in PyTorch: addestrare un modello"
descrizione: "Il ciclo di addestramento in PyTorch passo per passo: Dataset e
  DataLoader, MNIST da cima a fondo, train ed eval, e la validazione per
  fermarsi."
---
# Il training loop: addestrare un modello

Le cinque righe del ciclo mostrato in fondo alla {doc}`sezione sulla
backpropagation </RetiNeurali/backpropagation>` si ritrovano identiche in ogni
progetto PyTorch, dal tutorial per principianti al codice che addestra i grandi
modelli linguistici. Formano il **training loop**, il ciclo di addestramento, e
si scrivono *a mano* per una scelta precisa della libreria. Altri framework
nascondono l'addestramento dietro un unico comando; PyTorch preferisce che ogni
passo (previsione, errore, gradiente, correzione) resti visibile e
modificabile. Il codice da scrivere è di più, ma è *tuo*, e quando vorrai
cambiare qualcosa nel modo in cui il modello apprende saprai già in quale punto
intervenire.

## Il training loop: i cinque passi

Riprendiamo le cinque righe una alla volta, e poi le applichiamo a un problema
reale, il riconoscimento delle cifre scritte a mano. Prima richiamiamo il
significato di due termini che nel codice compaiono senza spiegazione:
l'ottimizzatore e il learning rate.

L’ottimizzatore è l'oggetto che, a ogni iterazione del ciclo, corregge i pesi
del modello usando il gradiente. Il suo iperparametro principale è il learning
rate, indicato con $\eta$ nelle formule e chiamato in italiano anche passo. È
il fattore per cui si moltiplica il gradiente prima di sottrarlo dai pesi: il
gradiente indica la direzione in cui la loss cresce, e sottraendolo ci si
muove nella direzione opposta. Se il learning rate è troppo piccolo, la loss
scende lentamente e nel tempo a disposizione può non arrivare al minimo; se è
troppo grande, la discesa oltrepassa il minimo, oscilla o diverge.

Esistono molti ottimizzatori, ma per ora ne bastano due. Il più semplice è
quello del ciclo visto con la backpropagation, la discesa stocastica del
gradiente (SGD, dall'inglese *stochastic gradient descent*). Si chiama
«stocastica» perché a ogni iterazione il gradiente si calcola su un mini-batch
di esempi estratti a caso, anziché su tutti gli esempi. SGD usa lo stesso passo
per tutti i pesi. Adam, invece, adatta il passo di ciascun peso in base a due
medie mobili dei gradienti di quel peso, ed è di solito il primo ottimizzatore
che si prova ({numref}`fig-adam-passo-per-peso`). Il nome Adam non è quello di
una persona, ma l'abbreviazione di *adaptive moment estimation*.

```{figure} ../figures/adam-ottimizzatore.svg
:name: fig-adam-passo-per-peso
:alt: "Confronto fra due ottimizzatori sugli stessi pesi. Con SGD il passo di un parametro è proporzionale al suo gradiente, quindi chi ha il gradiente grande fa un salto grande. Con Adam ogni peso ha il passo suo, tarato sul rapporto fra la direzione media dei suoi gradienti e la loro grandezza tipica: chi viene spinto sempre dalla stessa parte avanza a passo pieno, chi sbanda avanti e indietro rallenta."
:width: 96%

Adam non cerca un learning rate migliore per tutti i parametri: ne assegna uno
diverso a ciascuno, in base a quanto è costante la direzione in cui quel
parametro viene spinto.
```

In pratica, con SGD il learning rate va scelto con cura, perché è uno solo per
tutti i pesi. Adam è meno sensibile alla scala dei gradienti, dato che riscala
il passo di ciascun peso; anche per Adam, però, $\eta$ resta l'iperparametro
più importante.

Nel codice i componenti hanno nomi inglesi. `criterion` (cioè «criterio») è la
funzione di perdita, la *loss*: criterio, funzione di perdita e loss sono tre
nomi dello stesso oggetto. `dataloader` è l'oggetto che fornisce gli esempi un
mini-batch alla volta, uno per iterazione, e `optimizer` è l'ottimizzatore.

```{code-block} python
:class: pt-non-eseguibile

for X_batch, y_batch in dataloader:
    y_pred = model(X_batch)             # 1. forward: la previsione
    loss = criterion(y_pred, y_batch)   # 2. loss: quanto abbiamo sbagliato
    optimizer.zero_grad()               # 3. via i gradienti precedenti
    loss.backward()                     # 4. backward: calcola i gradienti
    optimizer.step()                    # 5. aggiorna i pesi
```

Il terzo passo azzera i gradienti dell'iterazione precedente. Serve perché
`backward()` non sostituisce i gradienti che trova in `p.grad`, ma vi aggiunge
quelli nuovi: è la somma già vista con autograd, che dava $16$ al posto
dell’$8$. Senza `zero_grad()` l'aggiornamento della seconda iterazione userebbe
anche il gradiente della prima. La somma diventa utile quando è voluta: ad
esempio, chi ha una macchina piccola accumula i gradienti di più mini-batch
prima di eseguire un solo aggiornamento, e così simula un batch più grande. La
sezione su [replicare un paper](replicare-un-paper.md) riprende questa tecnica.

Quanto alla posizione, `zero_grad()` va chiamato dopo lo `step()`
dell'iterazione precedente e prima del `backward()` di quella in corso.
Chiamarlo all'inizio dell'iterazione, come fa il training loop, o subito dopo
lo `step()` dà lo stesso risultato.

Le cinque righe stabiliscono l'ordine dei passi, ma non mostrano che cosa
succede mentre vengono eseguite. Per questo la {numref}`fig-ciclo-addestramento`
le esegue tre volte, cioè su tre mini-batch uno dopo l'altro, e a ogni passo
mostra che cosa cambia dentro il modello.

```{figure} ../figures/ciclo-addestramento.svg
:name: fig-ciclo-addestramento
:alt: "I cinque passi del ciclo di addestramento in fila, con una freccia che dal quinto torna al primo. Sotto, lo stato del modello: le barre dei gradienti di sei pesi e la posizione di quei sei pesi rispetto al valore di partenza. Il quarto passo, backward, riempie le barre dei gradienti; il quinto, step, sposta i pesi; le barre restano piene fino allo zero_grad dell'iterazione successiva, che le riporta a zero. A destra la loss delle tre iterazioni, che scende: 2,35 poi 2,29 poi 2,25."
:width: 96%

Tre iterazioni dello stesso ciclo, su una piccola rete presa come esempio. I
gradienti compaiono quando `backward()` li calcola e restano finché lo
`zero_grad()` dell'iterazione successiva non li elimina; nel frattempo `step()`
sposta i pesi. A destra, la loss delle tre iterazioni parte da $2{,}35$, poco
sopra il $2{,}30$ di un modello che risponde a caso fra dieci cifre, e a ogni
iterazione scende un poco.
```

`````{tab} Elementare
Il ciclo funziona come lo studio con le flashcard, le carte per memorizzare.
Prendi un mazzetto di carte. Per ciascuna guardi la domanda e provi a
rispondere (passo 1, la previsione). Girando la carta confronti la tua risposta
con quella giusta, e vedi quanto eri lontano (passo 2, l'errore). Butti via gli
appunti del giro precedente, cioè le correzioni che ti eri segnato con il
mazzetto di prima (passo 3). Capisci poi *in che direzione* hai sbagliato, se
la tua risposta era troppo alta o troppo bassa (passo 4), e correggi di
conseguenza il tuo modo di rispondere, un poco alla volta (passo 5).

A quel punto passi al mazzetto successivo, e quando hai ripassato una volta
l'intero mazzo hai completato quella che si chiama un’epoca. Ripetuto per
migliaia di carte e di epoche, questo giro è tutto ciò che serve a una rete per
imparare.

Il terzo passo, a guardarlo da vicino, non cancella gli appunti riga per riga:
toglie dal tavolo l'intero foglio, e un foglio nuovo arriva soltanto quando si
torna a scrivere. Chi vuole controllare gli appunti di un giro, ad esempio per
vedere se una carta ha lasciato traccia, deve quindi guardarli subito dopo
averli scritti. Dopo il terzo passo, infatti, sul tavolo non c'è niente,
nemmeno un foglio bianco. E dove il foglio manca non si corregge niente: un
peso su cui in quel giro non hai preso appunti resta com'era.

[Il foglio si cambia a ogni giro, tranne quando si vogliono sommare gli appunti
di proposito]{.pt-matita}. Il caso tipico è quello del tavolo piccolo: ci
stanno otto carte per volta, ma tu vuoi decidere la correzione guardandone
trentadue, perché con più carte si sbaglia di meno. Allora prepari quattro
mazzetti da otto e scrivi gli appunti di tutti e quattro sullo stesso foglio,
uno sotto l'altro. Alla fine dividi la somma per quattro e correggi una volta
sola; soltanto a quel punto cambi foglio.

Se anche in questo caso cambi foglio a ogni mazzetto, ti correggi su otto carte
credendo di averne guardate trentadue, e il ripasso prosegue come se niente
fosse, senza alcun avviso.
`````

`````{tab} Superiore
Ogni iterazione del ciclo esegue un passo di discesa del gradiente su un
mini-batch. Indichiamo con $\mathcal{L}$ la loss media sul batch e con $\theta$
i parametri; l'aggiornamento è

$$
\theta \leftarrow \theta - \eta \, \nabla_{\theta} \mathcal{L},
$$

dove $\eta$ è il *learning rate*. Il metodo `loss.backward()` calcola
$\nabla_{\theta}\mathcal{L}$ tramite autograd e lo memorizza in `p.grad` per
ogni parametro; `optimizer.step()` applica l'aggiornamento, la cui formula
esatta dipende dall'ottimizzatore. Per `optim.SGD` è la discesa semplice;
`optim.Adam` {cite}`kingma2015adam` usa invece stime adattive dei momenti.
Adam è fra gli ottimizzatori più usati, anche se nessun ottimizzatore è il
migliore in generale {cite}`goodfellow2016deep`.

[`zero_grad()` è necessario perché autograd accumula i gradienti a ogni
`backward()`]{.pt-matita}; senza di esso, ogni passo userebbe la somma di tutti
i gradienti precedenti. Il nome `zero_grad()`, però, non dice tutto ciò che il
metodo fa: da PyTorch 2.0 il default è `set_to_none=True`, quindi `p.grad` non
diventa un tensore di zeri, ma `None`.

Questa scelta è un risparmio: nessuna memoria resta occupata da gradienti che
non esistono, e per ogni parametro si esegue un'operazione in meno. È però
anche una trappola per chi controlla i gradienti nel punto sbagliato del
ciclo: un `assert p.grad is not None` scritto dopo l'azzeramento fallisce su
tutti i parametri, e per questo va messo subito dopo il `backward()`.

La differenza si vede anche sui pesi. Un parametro con `p.grad` uguale a
`None` viene saltato da `step()`, mentre con un gradiente nullo un
ottimizzatore che ha uno stato (il momento di SGD, le medie di Adam) lo sposta
comunque, per inerzia. Il caso riguarda i parametri che in un'iterazione non
partecipano al calcolo, come quelli di un ramo di `if` non eseguito o di uno
strato congelato a metà addestramento.

L'ordine di `forward`, `backward` e `step` è fisso per costruzione, e
`zero_grad()` va collocato fra uno `step()` e il `backward()` successivo. Tutto
il resto è normale codice Python, ma le aggiunte hanno un posto preciso. Il
*gradient clipping* (`torch.nn.utils.clip_grad_norm_`) va fra `backward()` e
`step()`. Lo *scheduler* del learning rate si fa avanzare dopo
`optimizer.step()`, e se l'ordine è invertito PyTorch emette un avviso. Con la
*mixed precision* le chiamate diventano `scaler.scale(loss).backward()`,
`scaler.unscale_(optimizer)` prima del clipping, `scaler.step(optimizer)` e
`scaler.update()`.

All'ordine c'è una sola eccezione, l’**accumulo dei gradienti**, cioè la
tecnica per simulare un batch grande su una macchina piccola descritta in
[replicare un paper](replicare-un-paper.md). Nell'accumulo si eseguono $k$
`backward()` e un solo `step()`, quindi l'azzeramento non avviene più a ogni
iterazione, ma una volta ogni $k$ micro-batch. Rispettare l'ordine consueto,
in questo caso, è proprio l'errore: un accumulo con lo `zero_grad()` a ogni
micro-batch conserva soltanto il gradiente dell'ultimo micro-batch, e il codice
gira senza alcun messaggio d'errore, ma calcola un'altra cosa.

L'accumulo coincide con un vero batch grande a meno dell'arrotondamento in
virgola mobile, a patto che valgano tre condizioni. Primo, ogni loss va divisa
per $k$ prima del `backward()`: con `reduction="mean"` ogni micro-batch
restituisce già una media, e la somma di $k$ medie dà $k$ volte il gradiente.
Secondo, tutti i micro-batch devono avere lo stesso denominatore della media,
cioè la stessa dimensione e, con `weight` o `ignore_index`, la stessa somma di
pesi o di target validi; altrimenti si somma con `reduction="sum"` e si divide
per il totale. Terzo, il modello non deve contenere strati che calcolano
statistiche sul batch, come la batch norm, che continuerebbe a vedere il
singolo micro-batch.
`````

## `Dataset` e `DataLoader`: la catena di rifornimento

Di norma il gradiente non si calcola né sull'intero dataset né su un esempio
solo, ma su un mini-batch, cioè su un gruppo di esempi, da qualche decina a
qualche migliaio a seconda del problema. Della preparazione dei mini-batch si
occupano due classi di `torch.utils.data`.

```python
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# MNIST scaricato e trasformato in tensori con valori in [0, 1]
train_data = datasets.MNIST(root="data", train=True, download=True,
                            transform=transforms.ToTensor())
test_data = datasets.MNIST(root="data", train=False, download=True,
                           transform=transforms.ToTensor())

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
# in valutazione niente shuffle, e batch più grandi
test_loader = DataLoader(test_data, batch_size=256)
```

I due `DataLoader` sono configurati in modo diverso per una sola ragione: in
valutazione nessun peso viene aggiornato. In addestramento il rimescolamento
serve perché i mini-batch siano campioni diversi a ogni epoca e il modello non
si abitui a un ordine fisso; in valutazione l'ordine non conta.

Per la stessa ragione cambia la dimensione del mini-batch. In addestramento la
dimensione stabilisce anche ogni quanto si aggiornano i pesi: con 64 si
corregge una volta ogni 64 immagini. In valutazione non c'è niente da
correggere, quindi la dimensione si sceglie soltanto in base alla memoria, e un
batch più grande rende solo il calcolo più veloce.

`````{tab} Elementare
Il `Dataset` è la dispensa: sa quanti esempi contiene e ti consegna l'esempio
numero $i$ quando glielo chiedi. Non deve saper fare altro, e per questo la
dispensa può essere quasi qualunque cosa: una cartella di fotografie, un foglio
di calcolo, un archivio su un altro computer. Il `DataLoader` è l'aiutante di
cucina. Prende gli esempi dalla dispensa, ne mescola l'ordine a ogni epoca e li
porta ai fornelli su vassoi da 64 esempi alla volta. Il rimescolamento impedisce
alla rete di imparare a memoria la sequenza, come farebbe uno studente che
ripassa le carte sempre nello stesso ordine. Se un aiutante solo non tiene il
passo dei fornelli, se ne aggiungono altri.

I vassoi servono perché portare un esempio alla volta è uno spreco, dato che la
GPU resta ferma ad aspettare, e portarli tutti insieme non si può: non entrano
in memoria. Il mini-batch è la via di mezzo, e tiene i fornelli sempre
occupati.

Un vassoio, inoltre, dà quasi la stessa informazione del dataset intero.
Assaggiando un cucchiaio, ad esempio, si capisce quanto sale c'è in tutta la
pentola: in media la risposta è giusta, con un po’ di differenza da un
cucchiaio all'altro. Allo stesso modo [sessantaquattro esempi indicano la
direzione in cui correggersi quasi come la indicherebbero tutti e
sessantamila]{.pt-matita}, ma da un giro all'altro la indicano con qualche
piccola oscillazione. Questa oscillazione riduce la precisione; in compenso
scuote la discesa quanto basta perché non resti ferma dove il terreno è quasi
piatto.
`````

`````{tab} Superiore
Un `Dataset` (nella variante *map-style*) è definito da un protocollo minimo,
formato dai metodi `__len__` e `__getitem__`. Qualunque classe li implementi,
che rappresenti un file CSV, una cartella di immagini o un database, diventa
una sorgente per il `DataLoader`. Quest'ultimo vi aggiunge il campionamento
(`shuffle=True` rimescola gli indici a ogni epoca), il *batching*, che impila
gli esempi lungo il primo asse (qui in tensori $(64, 1, 28, 28)$), e il
caricamento parallelo (`num_workers`) con memoria *page-locked*
(`pin_memory=True`). Si noti che questa memoria rende possibile il
trasferimento asincrono verso la GPU, ma non lo attiva: l'asincronia richiede
anche `non_blocking=True` nel `.to()`, come spiega la sezione sulle
[prestazioni](prestazioni.md).

La `transform` `ToTensor()` converte le immagini PIL in tensori `float32` con
valori in $[0, 1]$ e layout channels-first $(C, H, W)$. Per MNIST si può
aggiungere `transforms.Normalize((0.1307,), (0.3081,))`, i cui argomenti sono
la media e la deviazione standard di tutti i pixel del dataset insieme. È la
standardizzazione delle feature della {doc}`sezione sulle SVM
</MachineLearning/svm-kernel>`, fatta con un'unica media e un'unica scala
invece che pixel per pixel, e porta comunque gli ingressi vicino allo zero e su
una scala unitaria. Su ingressi non centrati, infatti, la discesa del gradiente
trova una valle più stretta e procede a zigzag. Per le fotografie l'operazione
è descritta nella sezione sui {doc}`dati su misura <dati-su-misura>`.

Dal punto di vista statistico, se gli esempi sono estratti in modo uniforme, il
gradiente su un mini-batch di $B$ esempi è una stima non distorta del gradiente
sull'intero insieme di $m$ esempi, con covarianza $\boldsymbol{\Sigma}/B$, dove
$\boldsymbol{\Sigma}$ è la covarianza dei gradienti dei singoli esempi. Quando
si estrae senza reimmissione, come fa `shuffle=True` all'interno di un'epoca,
la covarianza va moltiplicata per $(m-B)/(m-1)$. [Il rumore scende quindi come
$1/\sqrt{B}$]{.pt-matita}: ad esempio, quadruplicando il batch si dimezza.
Questo rumore è il limite della discesa *stocastica*, e in parte anche la
ragione per cui funziona.
`````

## MNIST da cima a fondo

Mettiamo ora insieme gli strumenti visti finora: tensori, modello, loss e dati.
Il risultato è un programma completo, che scarica MNIST, addestra il
percettrone multistrato della sezione sui [moduli](moduli.md) e lo valuta su
immagini mai viste, una volta prima di cominciare e poi alla fine di ogni
epoca.

Il programma contiene due chiamate nuove, `model.train()` e `model.eval()`, che
mettono il modello in **modalità di addestramento** o in **modalità di
valutazione**: gli dicono, cioè, se sta imparando o se deve soltanto
rispondere. C'è poi il blocco `torch.no_grad()`, già incontrato nella sezione
sui tensori, che sospende la costruzione del grafo. Di queste chiamate si
occupa per esteso il paragrafo «Studiare e dare l'esame».

```python
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(0)                     # stessi numeri a ogni esecuzione
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- dati ---
train_data = datasets.MNIST(root="data", train=True, download=True,
                            transform=transforms.ToTensor())
test_data = datasets.MNIST(root="data", train=False, download=True,
                           transform=transforms.ToTensor())
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=256)

# --- modello, loss, ottimizzatore ---
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)   # 1e-3 è 0,001

# --- valutazione: loss media e accuratezza sul test ---
def valuta():
    model.eval()                         # modalità valutazione
    perdita, corretti = 0.0, 0
    with torch.no_grad():                # niente gradienti: solo lettura
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            y_pred = model(X)
            perdita += criterion(y_pred, y).item() * len(y)  # da media a somma
            # per ogni immagine prendi il punteggio più alto -> la cifra scelta;
            # confrontala con quella vera; conta i sì
            corretti += (y_pred.argmax(dim=1) == y).sum().item()
    return perdita / len(test_data), corretti / len(test_data)

perdita, accuratezza = valuta()          # prima di cominciare: pesi casuali
print(f"epoca 0: loss sul test {perdita:.3f}, accuratezza {accuratezza:.3f}")

# --- addestramento ---
for epoca in range(5):
    model.train()                        # modalità addestramento
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        y_pred = model(X)
        loss = criterion(y_pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    perdita, accuratezza = valuta()      # a fine epoca
    print(f"epoca {epoca + 1}: loss sul test {perdita:.3f}, "
          f"accuratezza {accuratezza:.3f}")
```

La riga che conta le risposte giuste combina quattro operazioni. `y_pred` è una
tabella con una riga per immagine e dieci punteggi per riga. Il metodo
`argmax(dim=1)` scorre ciascuna riga e restituisce la posizione del punteggio
più alto, cioè la cifra che il modello ha scelto. L'argomento `dim` sta per
*dimension* e indica quale asse percorrere: `dim=1` è il secondo asse, quello
dei dieci punteggi, mentre il primo, `dim=0`, è quello delle immagini. Il
confronto `== y` affianca a ogni scelta la risposta vera e produce una colonna
di sì e di no, cioè di valori booleani. Infine `.sum()` conta i sì, che valgono
uno, e `.item()` estrae il conteggio come un normale numero Python, che si può
sommare al totale.

Dal conteggio dei sì si ricava l'accuratezza, cioè la quota di risposte
giuste: il numero dei sì diviso per il totale. La riga della loss esegue un
calcolo simile: moltiplica la media del batch per il numero delle sue immagini,
perché l'ultimo batch ne contiene meno degli altri e alla fine si vuole la
media su tutte le immagini. I passaggi per esteso sono nella sezione
{doc}`dal notebook agli script <dal-notebook-agli-script>`.

Prima di cominciare, con i pesi estratti a caso, la loss sul test vale circa
$2{,}3$, cioè il $\ln 10$ di un modello che risponde a caso fra dieci cifre, e
l'accuratezza è di circa un decimo. È il punto di partenza di cui parlava la
{doc}`sezione sui moduli <moduli>`. Dopo cinque epoche la loss è scesa sotto
$0{,}1$ e l'accuratezza è attorno al 97%: il modello legge correttamente
novantasette cifre su cento, con $101\,770$ numeri che prima dell'addestramento
erano casuali.

La durata dell'addestramento dipende dalla macchina. Con un modello di poco più
di centomila parametri gran parte del tempo trascorre nel `DataLoader`, che a
ogni epoca converte in tensori sessantamila immagini: anche su un normale
processore servono alcune decine di secondi. Il vantaggio di una scheda grafica
cresce con la dimensione del modello, e la sezione sulle
[prestazioni](prestazioni.md) ne spiega l'origine.

## Studiare e dare l'esame: `train()` ed `eval()`

Riprendiamo ora le due chiamate che cambiano il comportamento della rete,
`model.train()` e `model.eval()`, insieme al blocco `torch.no_grad()`.

`````{tab} Elementare
La rete, come uno studente, ha due modalità. Quando studia (`model.train()`)
può usare trucchi che servono solo a imparare meglio, ad esempio coprire a caso
qualche appunto per non adagiarsi: è il *dropout*, che vedremo nel [capitolo
sul deep learning](../DeepLearning/ottimizzazione-regolarizzazione.md). Quando
dà l'esame (`model.eval()`) quel trucco si spegne, e la rete si limita a
rispondere al meglio di ciò che sa.

Non tutto, però, si spegne. Alcuni componenti della rete devono sapere quanto
sono grandi di solito i numeri che ricevono, per riportarli in scala prima di
passarli avanti: è la *batch norm*, di cui parla lo stesso capitolo. Quando la
rete studia, questi componenti prendono la misura sul mazzetto che hanno
davanti; all'esame usano la media che si sono annotati durante il ripasso. In
tutti e due i casi riportano i numeri in scala, e cambia soltanto da dove viene
il metro.

Per questo all'esame basta anche una carta sola, perché il metro è già
annotato. Durante lo studio, invece, la stessa carta blocca tutto: da un'unica
carta si ricava una media, ma non quanto le carte si scostano da quella media,
e il programma si ferma segnalando il problema, anziché proseguire con un
valore inventato.

Il blocco `torch.no_grad()`, infine, spegne il registratore dei gradienti.
Durante l'esame non si prendono appunti per migliorare, si risponde soltanto, e
con il registratore spento tutto è più veloce e occupa meno memoria.

[I due interruttori sono distinti, e nessuno dei due sostituisce
l'altro]{.pt-matita}: spegnere il registratore lascia attivi i trucchi dello
studio, e dichiarare l'esame lascia acceso il registratore. Chi ne aziona uno
solo, quindi, o riempie fogli che nessuno leggerà, o dà l'esame con qualche
appunto ancora coperto.
`````

`````{tab} Superiore
I metodi `train()` ed `eval()` commutano un flag che cambia il comportamento
dei moduli con due modalità di funzionamento. I due casi principali sono
`nn.Dropout`, attivo solo in training, e le `nn.BatchNorm1d/2d/3d`, che in
training usano le statistiche del batch e in valutazione le medie mobili. Il
capitolo sul deep learning spiega in [ottimizzazione e
regolarizzazione](../DeepLearning/ottimizzazione-regolarizzazione.md) che cosa
facciano questi moduli e perché siano utili; qui basta sapere che hanno due
comportamenti e che il flag che li seleziona è questo.

Si noti che la formulazione sbrigativa («`eval()` spegne dropout e batch norm»)
è falsa per la seconda. In `eval()` il dropout diventa l'identità, mentre la
batch norm continua a normalizzare, con la sola differenza che usa le medie
mobili accumulate al posto delle statistiche del batch corrente. Ad esempio,
una `nn.BatchNorm1d(3)` che in `train()` ha visto cento mini-batch con media
attorno a $10$ restituisce in `eval()` uscite con media vicina a zero (con
`momentum=0.1` le medie mobili si stabilizzano in alcune decine di passi):

```python
torch.manual_seed(0)
bn = nn.BatchNorm1d(3)
for _ in range(100):
    bn(torch.randn(32, 3) + 10)          # train(): aggiorna le medie mobili
bn.eval()
x = torch.randn(256, 3) + 10
print(f"ingresso {x.mean().item():.1f}, uscita {bn(x).mean().item():.1f}")
```

```text
ingresso 10.0, uscita 0.0
```

La distinzione ha conseguenze pratiche. Chi crede che `eval()` disattivi la
batch norm non capisce perché un modello valutato con un batch di un solo
esempio funzioni benissimo in `eval()`, dove le medie mobili non dipendono dal
batch, e in `train()` invece non parta affatto. In questo caso l'esecuzione non
si interrompe con un `nan`, come si legge spesso, ma con un'eccezione
esplicita, `ValueError: Expected more than 1 value per channel when training`,
che una `nn.BatchNorm1d(3)` solleva su un ingresso di forma $(1, 3)$.

Il comportamento reale è più utile di quello descritto dalla credenza diffusa:
chi incontra il messaggio riconosce il caso senza doverlo dedurre. Con un
esempio solo la varianza per canale non si può stimare, e la libreria
preferisce fermarsi piuttosto che normalizzare con una quantità che non ha
calcolato. Quando invece i valori per canale sono più di uno, il calcolo viene
eseguito e non produce `nan`. Un ingresso $(1, 3, 5)$, o l'immagine
$(1, 3, 4, 4)$ di una `nn.BatchNorm2d`, passano senza errori; su un ingresso
costante l'uscita è zero, o un residuo minuscolo di arrotondamento, e non
`nan`, perché l’$\varepsilon$ sommato al denominatore impedisce di dividere
zero per zero.

Il blocco `torch.no_grad()` è un context manager che sospende la costruzione
del grafo autograd: non vengono salvati i valori intermedi per un `backward()`
che non arriverà mai. Il risparmio di memoria cresce con la profondità della
rete, e l'esecuzione accelera nella fase in cui il modello si limita a
rispondere, senza più imparare niente. Questa fase si chiama **inferenza**
(*inference*): il termine viene dalla statistica, ma qui indica soltanto l'uso
di un modello già addestrato, senza che il modello compia alcun ragionamento.

[`eval()` e `no_grad()` sono due meccanismi indipendenti, e servono
entrambi]{.pt-matita}: `eval()` senza `no_grad()` dà predizioni corrette ma
spreca memoria, mentre `no_grad()` senza `eval()` lascia attivo il dropout e
falsa le predizioni. Il percettrone multistrato del programma su MNIST non ha
né dropout né batch norm, quindi lì `eval()` è tecnicamente superfluo;
scriverlo sempre, però, è un'abitudine che evita bug sottili quando il modello
cresce.

Quando si fa soltanto inferenza si può usare una forma più restrittiva di
`no_grad()`, `torch.inference_mode()`, che oltre a non registrare le
operazioni rinuncia anche al *version counter* e al tracciamento delle viste.
È leggermente più veloce, ma i tensori che produce non possono essere salvati
per un `backward()` né ricevere `requires_grad`.
`````

## Quando fermarsi: la validazione

Il numero stampato alla fine di ogni epoca dice se il modello generalizza, cioè
se risponde bene su immagini che non ha mai visto, oppure se sta imparando a
memoria quelle di addestramento. Usare questo numero per prendere decisioni,
però, crea un problema. Nel programma su MNIST gli insiemi di dati sono due,
addestramento e test, e a ogni epoca abbiamo misurato le prestazioni sul test.
Se in base a quel numero decidiamo quando fermarci o che cosa cambiare, le
immagini di test hanno partecipato alle nostre decisioni, e il numero che
producono non stima più l'errore su dati mai visti.

Per questo in un progetto reale gli insiemi sono tre, come nella {doc}`sezione
su overfitting e validazione </MachineLearning/overfitting-validazione>`.
L'insieme di addestramento è quello su cui il modello impara. L'insieme di
validazione si consulta a ogni epoca per prendere le decisioni (gli
iperparametri, il momento di fermarsi), e queste decisioni lo consumano un
poco: ogni scelta fatta guardandolo lo avvicina a un insieme di
addestramento. [L'insieme di test si usa una volta sola, alla fine, e dà la
stima onesta]{.pt-matita}. Nel programma su MNIST ne abbiamo usati due per non
appesantire il codice, una semplificazione comune negli esempi; in un lavoro
vero il terzo insieme si ottiene mettendo da parte una porzione dei dati
di addestramento.

```{figure} ../figures/curve-overfitting-validazione.svg
:name: fig-curve-overfitting
:alt: Due curve di perdita in funzione delle epoche. La curva di addestramento scende con continuità; quella di validazione scende, tocca un minimo e poi risale. Una linea tratteggiata verticale segna il punto di arresto anticipato in corrispondenza del minimo della validazione.
:width: 85%

La perdita di addestramento scende sempre, mentre quella di validazione tocca
un minimo e poi risale: da quel punto in poi il modello memorizza il rumore. La
linea dell'arresto anticipato segna il momento giusto per fermarsi.
```

`````{tab} Elementare
Guarda le due curve della {numref}`fig-curve-overfitting`. Fai attenzione al
verso: sull'asse verticale c'è l’errore, quindi una curva che *scende* indica
un miglioramento. La curva dell'addestramento è come i compiti fatti a casa:
l'errore cala sempre, perché il modello rivede gli stessi esercizi. La curva
della validazione è la simulazione d'esame, con domande nuove.

All'inizio le curve scendono insieme, segno che il modello sta imparando. Poi
la curva della validazione tocca il fondo e ricomincia a salire, mentre quella
dell'addestramento continua a scendere: da quel momento il modello non sta più
imparando, sta imparando a memoria. È l’overfitting, incontrato nel capitolo
sul machine learning. Conviene fermarsi nel punto più basso della curva di
validazione, e conservare la copia del modello salvata in quel momento.

Il segnale da tenere d'occhio è la distanza fra le due curve: finché resta
piccola il ripasso è utile, e quando si allarga il modello sta lavorando per i
compiti a casa e non per l'esame. Il rimedio più immediato è fermarsi. L'altro
rimedio è rendergli lo studio un po’ più difficile mentre impara, e lo descrive
il capitolo sul deep learning.

Il programma su MNIST non contiene niente di tutto questo: si ferma dopo cinque
epoche, perché cinque epoche non bastano a imparare a memoria sessantamila
immagini. Aggiungere questo controllo, però, richiede soltanto un `if`. A ogni
epoca si guarda il numero della validazione: se è il migliore ottenuto finora
si salva una copia del modello, e se non migliora per un po’ di epoche
consecutive si esce dal ciclo. Per salvare quella copia basta una riga sola, ma
è importante scegliere che cosa metterci dentro.
`````

`````{tab} Superiore
Con un ciclo scritto esplicitamente la diagnosi è immediata. Si ritaglia un
insieme di validazione, ad esempio con
`torch.utils.data.random_split(train_data, [55000, 5000])`, e alla fine di ogni
epoca si misura $\mathcal{L}_{\text{val}}$. L’*early stopping* si riduce allora
a un `if`: se la loss di validazione non migliora per un numero fissato di
epoche, la cosiddetta *patience*, si esce dal ciclo e si ricaricano i pesi
dell'epoca migliore, salvati man mano con `torch.save`.

```{code-block} python
:class: pt-non-eseguibile

migliore, pazienza, da_quanto = float("inf"), 3, 0
for epoca in range(100):
    model.train()
    for X, y in train_loader:
        optimizer.zero_grad()
        criterion(model(X), y).backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        # media pesata sugli esempi: l'ultimo batch è più corto
        perdita_val = sum(criterion(model(X), y).item() * len(y)
                          for X, y in val_loader) / len(val_loader.dataset)
    if perdita_val < migliore:           # nuovo minimo: si salva
        migliore, da_quanto = perdita_val, 0
        torch.save(model.state_dict(), "migliore.pt")
    else:
        da_quanto += 1
        if da_quanto == pazienza:        # tre epoche senza migliorare
            break

model.load_state_dict(torch.load("migliore.pt"))   # i pesi dell'epoca migliore
```

In PyTorch servono una decina di righe di controllo di flusso per ciò che
Keras offre come callback già pronte. In compenso non ci sono vincoli, e
fermarsi su una metrica composta o salvare solo a condizioni particolari
diventano semplici varianti dello stesso `if`. Per riprendere da un
checkpoint, invece, serve
un'accortezza in più: bisogna salvare anche lo stato dell'ottimizzatore.

La grandezza da sorvegliare resta il divario
$\mathcal{L}_{\text{val}} - \mathcal{L}_{\text{train}}$: se si allarga, serve
la regolarizzazione, che approfondiremo in [ottimizzazione e
regolarizzazione](../DeepLearning/ottimizzazione-regolarizzazione.md). Ne sono
esempi `nn.Dropout` e il *weight decay*; in `optim.Adam` il weight decay si
attiva con `weight_decay` ed è una penalità L2 aggiunta al gradiente, diversa
dal decadimento disaccoppiato di `optim.AdamW`.
`````

## Salvare il lavoro: lo `state_dict`

Un modello addestrato va conservato. In PyTorch non si salva l'oggetto modello,
ma il suo **`state_dict`**, cioè l'elenco di tutti i suoi numeri, ciascuno
accompagnato dal nome del componente a cui appartiene. In Python un elenco di
questo tipo, in cui a ogni nome corrisponde un valore, si chiama *dizionario*.

Al suo interno ci sono i pesi imparati e anche i **buffer**, cioè numeri che
fanno parte dello stato del modello senza essere parametri: non hanno un
gradiente e l'ottimizzatore non li modifica. Il caso tipico sono le medie della
batch norm, che si misurano sui dati invece di essere ricavate dall'errore; le
incontreremo nella {doc}`sezione sulla normalizzazione
</DeepLearning/ottimizzazione-regolarizzazione>`. Sono buffer anche le costanti
che il modello porta con sé, come una maschera, e nel file finiscono anche
loro.

L'oggetto intero non si salva per una ragione pratica. Salvarlo vuol dire
affidarlo a `pickle`, il modulo di Python che trasforma oggetti in byte, e
`pickle` non scrive nel file il codice della classe: scrive il suo nome e il
modulo in cui si trova, più i valori dei suoi attributi.

Al momento del ricaricamento, Python cerca quella classe per nome nel tuo
codice, che nel frattempo può essere cambiato. Se il file che contiene la
classe è stato spostato o rinominato, il modello non si ricostruisce; se la
classe ha ora un `forward` diverso, si ricostruisce un modello diverso.
Salvando solo i numeri, il file resta leggibile finché sai ricostruire
l'architettura, e l'architettura è scritta nel codice, dove si può leggere e
correggere.

C'è poi una ragione di sicurezza. Un file di `pickle` non contiene soltanto
dati, ma anche le istruzioni per ricostruire gli oggetti. Chi lo prepara può
inserirvi qualunque comando, che verrà eseguito sul computer di chi apre il
file nel momento in cui lo ricarica. Per questo da PyTorch 2.6 `torch.load`
accetta di default solo tensori, numeri, stringhe e contenitori di questi
(`weights_only=True`), e il ricaricamento di un modello salvato intero si
interrompe con un errore.

```python
torch.save(model.state_dict(), "mnist_mlp.pt")     # salva i numeri

model2 = nn.Sequential(                            # stessa architettura...
    nn.Flatten(), nn.Linear(28 * 28, 128), nn.ReLU(), nn.Linear(128, 10)
)
model2.load_state_dict(torch.load("mnist_mlp.pt")) # ...numeri ricaricati
model2.eval()                                      # pronto per l'uso
```

È il codice a definire l'architettura, mentre il file `.pt` contiene solo i
numeri: il modello è codice, i pesi sono dati. I modelli pre-addestrati
circolano proprio come file di soli pesi, oppure in `safetensors`, un formato
di soli tensori che non passa da `pickle`. Li riutilizzeremo nella {doc}`sezione
sul transfer learning </VisioneArtificiale/classificazione-transfer>`, quando
un modello nato per un compito verrà rifinito (*fine-tuning*) su un altro.

Occorre però distinguere subito due operazioni, **salvare per usare** e
**salvare per riprendere**: tenerne conto richiede una riga di codice, mentre
ignorare la differenza fa perdere giorni.

`````{tab} Elementare
Il file con i soli pesi serve a usare il modello: lo ricarichi, gli dai
un'immagine e il modello ti risponde. [Non serve però a riprendere
l'addestramento dal punto in cui l'avevi interrotto]{.pt-matita}.

La ragione è che Adam, mentre corregge i pesi, si costruisce una memoria di
come si sono mossi fino a quel momento. Grazie a questa memoria dà a ciascun
peso il passo giusto, e in particolare lo accorcia man mano che ci si avvicina
al fondo. SGD nella sua forma semplice non ha questa memoria, e in quel caso
la ripresa cambia poco.

Ricaricare i pesi e ripartire con un ottimizzatore appena creato è come
rimettere qualcuno alla guida nel punto in cui lo avevi lasciato, senza dirgli
che sta arrivando in curva: la posizione è giusta, ma la velocità è troppo
alta.

Di solito si può dire anche in quale verso si sbaglia. Dopo una ripresa fatta
così, il primo passo di ogni peso è lungo quanto indica il learning rate,
perché un ottimizzatore appena creato non ha ancora nessun motivo per
moderarsi. La corsa non interrotta, arrivata vicino al fondo, avrebbe fatto di
solito un passo molto più corto, perché lì le spinte diventano piccole e
cambiano verso: è l'auto che entra in curva troppo veloce. Non sempre, però:
un peso rimasto fermo a lungo, che riceve di colpo una spinta forte, con la
memoria intatta fa un passo anche più lungo. In ogni caso il passo dopo la
ripresa è diverso da quello che avrebbe fatto la corsa non interrotta.

Il rimedio richiede una riga: nel file si salva anche lo stato
dell'ottimizzatore, e alla ripresa lo si ricarica. Lo stesso vale per qualunque
altra parte del programma che conservi memoria di ciò che è successo fino a quel
momento. Un file per riprendere è quindi un fascicolo, che contiene più di un
documento.
`````

`````{tab} Superiore
Con SGD semplice la questione è marginale; [con `optim.Adam`, l'ottimizzatore
del programma su MNIST, i momenti fanno parte dello stato]{.pt-matita}. Si
tratta di due medie mobili mantenute per ogni peso,
$m \leftarrow \beta_1 m + (1-\beta_1)\,g$ per i gradienti e
$v \leftarrow \beta_2 v + (1-\beta_2)\,g^2$ per i loro
quadrati, dove $g$ è il gradiente. Qui $m$ è la notazione di Kingma e Ba per il
primo momento, e non il numero di esempi del paragrafo sul `DataLoader`. Di
default $\beta_1 = 0{,}9$ e $\beta_2 = 0{,}999$, valori che corrispondono a
memorie di circa dieci e mille passi.

Il passo di aggiornamento è $\eta\,\hat{m}/(\sqrt{\hat{v}}+\varepsilon)$, dove
$\hat{m}$ e $\hat{v}$ sono le due medie corrette per il bias ($m$ e $v$ divisi
per $1-\beta_1^t$ e $1-\beta_2^t$) ed $\varepsilon$ evita la divisione per
zero. Ripartendo senza queste medie non si segue la stessa traiettoria. In
particolare, su qualunque problema la correzione del bias riparte da $t = 1$,
dove dà $\hat{m} = g$ e $\hat{v} = g^2$. Il rapporto
$\hat{m}/(\sqrt{\hat{v}} + \varepsilon)$ vale quindi $\pm 1$ per costruzione, e
il primo aggiornamento sposta ogni coordinata di $\eta$, a meno del minuscolo
$\varepsilon$.

A regime, però, il rapporto non è limitato da $1$. Gli autori indicano come
caso estremo un gradiente grande dopo una lunga serie di gradienti nulli, che
con i valori di default dà $(1-\beta_1)/\sqrt{1-\beta_2} \approx 3{,}16$
{cite}`kingma2015adam`. Nemmeno questo valore, tuttavia, è un limite
superiore, se i passi sono abbastanza numerosi.

Ad esempio, con gradienti che crescono del $2\%$ a ogni passo il rapporto vale
$2{,}28$ dopo $200$ passi, $4{,}26$ dopo $1000$ e $4{,}99$ dopo $2000$, e
continua a salire. Un limite superiore esiste comunque: nessuna sequenza di
gradienti, per quanti passi duri, porta il rapporto oltre
$(1-\beta_1)\big/\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)} \approx 7{,}27$, come
segue dalla disuguaglianza di Cauchy-Schwarz applicata alle due medie. Ci si
avvicina a questo valore solo con gradienti che crescono di circa l’$11\%$ a
ogni passo per migliaia di passi.

```python
import math

def rapporto_adam(g, b1=0.9, b2=0.999):
    """Il rapporto m̂/√v̂ di Adam dopo la sequenza di gradienti g."""
    m = v = 0.0
    for t, gt in enumerate(g, 1):
        m = b1 * m + (1 - b1) * gt
        v = b2 * v + (1 - b2) * gt**2
    return (m / (1 - b1**t)) / math.sqrt(v / (1 - b2**t))

for passi in (200, 1000, 2000):
    g = [1.02**t for t in range(1, passi + 1)]   # +2% a ogni passo
    print(passi, round(rapporto_adam(g), 2))
print(round(0.1 / math.sqrt(0.001 * (1 - 0.9**2 / 0.999)), 2))   # il tetto
```

```text
200 2.28
1000 4.26
2000 4.99
7.27
```

Vicino a un minimo, con gradienti che si smorzano e cambiano segno, accade il
contrario: $|\hat{m}|$ diminuisce più rapidamente di $\sqrt{\hat{v}}$, e il
passo dell'addestramento non interrotto è più corto di $\eta$. Ricaricando lo
stato, invece, il passo coincide con quello della traiettoria mai interrotta.

Quanto sia più lungo il passo della ripresa senza stato dipende dal problema, e
per questo va misurato su un caso preciso. Consideriamo la quadratica
$\mathcal{L}(\theta) = \frac{1}{2}\|\theta\|^2$ con cento parametri
inizializzati da una normale standard, eseguiamo venti passi di Adam con
$\eta = 0{,}1$ e poi simuliamo la ripresa. Come misura prendiamo la media
quadratica dello spostamento al primo passo dopo la ripresa.

```python
import torch
from torch import nn, optim

def primo_passo_dopo_ripresa(ricarica: bool) -> float:
    torch.manual_seed(0)
    theta = nn.Parameter(torch.randn(100))          # L = ||theta||^2 / 2
    opt = optim.Adam([theta], lr=0.1)
    for _ in range(20):
        opt.zero_grad()
        (0.5 * theta.pow(2).sum()).backward()
        opt.step()
    nuovo = optim.Adam([theta], lr=0.1)              # la ripresa
    if ricarica:
        nuovo.load_state_dict(opt.state_dict())
    prima = theta.detach().clone()
    nuovo.zero_grad()
    (0.5 * theta.pow(2).sum()).backward()
    nuovo.step()
    return (theta.detach() - prima).pow(2).mean().sqrt().item()

print(f"senza stato: {primo_passo_dopo_ripresa(False):.4f}")
print(f"con lo stato: {primo_passo_dopo_ripresa(True):.4f}")
```

```text
senza stato: 0.1000
con lo stato: 0.0294
```

Senza lo stato il passo è $\eta$, come previsto; ricaricando lo stato è
$0{,}0294$, cioè $3{,}4$ volte più corto, e non compare alcun messaggio
d'errore, né con lo stato né senza. Il valore cambia con il seme, mentre il
verso della differenza resta lo stesso.

Lo stesso vale per tutto ciò che ha uno `state_dict` e che il ciclo modifica:
lo *scheduler* del learning rate e il `GradScaler` della precisione mista. Non
lo hanno, invece, il `DistributedSampler`, di cui si salva l'epoca per poi
richiamare `set_epoch`, né i generatori casuali, il cui stato
(`torch.get_rng_state()`) va salvato a parte se si vuole riprendere con la
stessa sequenza. Un checkpoint completo è dunque un dizionario, e non un
singolo tensore.

Al ricaricamento ci sono tre insidie. Di default ogni tensore torna sul
dispositivo da cui era partito, quindi un file salvato dalla GPU e aperto su
una macchina senza GPU solleva un errore, finché non si scrive
`torch.load(percorso, map_location="cpu")`. Inoltre le chiavi dello
`state_dict` portano il prefisso `module.` se il modello era avvolto in
`nn.DataParallel` o in `DistributedDataParallel`, e il prefisso `_orig_mod.` se
era passato da `torch.compile`. In questi casi `load_state_dict` solleva
`Missing key(s)` e `Unexpected key(s)` finché il prefisso non viene tolto, o
finché non si salva il modello interno (`model.module.state_dict()`). Infine,
`strict=False` ignora le chiavi in più o in meno senza segnalare errori, e va
usato solo quando la differenza è voluta.
`````

Ecco il checkpoint per riprendere, nella forma che si scrive una volta e si
riusa in ogni progetto, applicato al modello e all'ottimizzatore del programma
su MNIST:

```python
# checkpoint per RIPRENDERE: i pesi da soli non bastano
torch.save({"epoca": 5,
            "modello": model.state_dict(),
            "ottimizzatore": optimizer.state_dict()}, "checkpoint.pt")

stato = torch.load("checkpoint.pt")
model.load_state_dict(stato["modello"])
optimizer.load_state_dict(stato["ottimizzatore"])   # la riga che si dimentica
print(f"ripresa dall'epoca {stato['epoca']}; l'ottimizzatore ricorda "
      f"{len(stato['ottimizzatore']['state'])} tensori di parametri")
```

```text
ripresa dall'epoca 5; l'ottimizzatore ricorda 4 tensori di parametri
```

Il numero stampato indica che cosa c'era da salvare. Lo `state_dict`
dell'ottimizzatore ha due chiavi: in `state` c'è la memoria accumulata su
ciascuno dei quattro tensori di parametri (i pesi e i bias dei due strati),
mentre in `param_groups` ci sono le impostazioni, a cominciare dal learning
rate. Un ottimizzatore appena creato ha `state` vuoto, quindi salvarne uno
equivarrebbe a ripartire senza memoria.

Questo dizionario, con i pesi, lo stato dell'ottimizzatore e l'epoca, è la
forma minima del checkpoint. La sezione [dal notebook agli
script](dal-notebook-agli-script.md) vi aggiunge le altre due informazioni che
servono a rileggerlo dopo sei mesi, cioè i nomi delle classi e la
configurazione dell'esperimento. Prima, però, gli strumenti visti fin qui vanno
messi in ordine nel {doc}`flusso di lavoro <flusso-di-lavoro>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il giro di addestramento ha cinque passi fissi, sempre nello stesso
  ordine: prevedi, misura l'errore, butta gli appunti del giro precedente,
  capisci in che direzione hai sbagliato, correggi. Il terzo passo serve
  perché altrimenti gli appunti dei vari giri si sommano.
- Gli esempi arrivano a gruppi, i mini-batch: la dispensa (`Dataset`) li
  consegna uno per uno, e l'aiutante (`DataLoader`) li mescola e li porta ai
  fornelli su vassoi.
- Quando il modello dà l'esame si chiama `model.eval()` e si aggiunge
  `torch.no_grad()`, per non prendere appunti inutili. Sono due interruttori
  diversi, e servono tutti e due.
- Le due curve, quella dell'addestramento e quella della simulazione d'esame,
  indicano quando fermarsi: nel momento in cui la seconda smette di
  migliorare.
- Del modello si salvano i numeri, non l'oggetto, perché l'architettura è
  scritta nel codice. Per riprendere l'addestramento dal punto in cui si era
  interrotto, oltre ai pesi serve anche la memoria dell'ottimizzatore.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il training loop ha cinque passi fissi: forward → loss → `zero_grad()` →
  `backward()` → `step()`; il clipping va fra `backward()` e `step()`, lo
  scheduler dopo `step()`. Il terzo passo serve perché i gradienti si
  accumulano, e non li azzera ma li elimina (`p.grad` torna a `None`, e
  `step()` salta i parametri che il `backward()` successivo non raggiunge).
  Nell'accumulo dei gradienti, unica eccezione all'ordine, l'azzeramento si
  fa una volta ogni $k$ micro-batch.
- `Dataset` consegna gli esempi, `DataLoader` li rimescola e li impila in
  mini-batch. Il gradiente sul batch è una stima non distorta di quello vero,
  rumorosa ma rapida da calcolare.
- In valutazione `model.eval()` disattiva il dropout e fa passare la batch
  norm alle medie mobili, senza disattivarla: la batch norm continua a
  normalizzare. `torch.no_grad()` sospende autograd. Servono entrambi.
- Le curve di training e di validazione permettono di diagnosticare
  l’overfitting; in PyTorch l'early stopping è un semplice `if` nel ciclo.
- Si salva lo `state_dict` (`torch.save`/`load_state_dict`), che contiene
  parametri e buffer, e non l'oggetto, di cui `pickle` salverebbe solo un
  riferimento alla classe. Per *riprendere* servono anche
  `ottimizzatore.state_dict()` e l'epoca; senza, con Adam il primo passo dopo
  la ripresa è quello di un ottimizzatore appena creato. Al ricaricamento
  contano `map_location`, i prefissi `module.` e `_orig_mod.`, e
  `strict=False`, da usare solo se la differenza è voluta.
```
`````
