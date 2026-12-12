---
titolo_ricerca: "nn.Module in PyTorch: costruire il modello"
descrizione: "Come si costruisce una rete in PyTorch: nn.Module, nn.Sequential,
  il conteggio dei parametri e le funzioni di perdita per misurare l'errore del
  modello."
---
# Moduli: costruire il modello

Verso la metà degli anni Novanta, Yann LeCun e i suoi colleghi dei Bell Labs
presero decine di migliaia di cifre scritte a mano, che venivano da formulari
cartacei compilati da impiegati dell'ufficio del censimento statunitense e da
studenti delle scuole superiori. Le normalizzarono e le centrarono in riquadri
di $28\times 28$ pixel. Ne nacque **MNIST** (*Modified NIST*), una raccolta di
70.000 immagini in scala di grigi, ciascuna con una cifra da $0$ a $9$, divise
in 60.000 esempi di addestramento e 10.000 di test {cite}`lecun1998gradient`.

Da allora MNIST è il "*Hello, world!*" del deep learning. La raccolta è
abbastanza piccola perché l'addestramento duri pochi secondi, e abbastanza
ricca da far vedere per intero il lavoro che serve per costruire, addestrare e
valutare un modello. Ora costruiamo il modello che leggerà quelle cifre;
l'addestramento viene subito dopo.

## `nn.Module`: il mattone di ogni rete

In PyTorch ogni componente di una rete, che sia un singolo strato, un blocco di
strati o il modello intero, è un **modulo**, cioè una classe che eredita da
`nn.Module`. È la scelta di progetto più caratteristica di PyTorch: il modello
non si descrive in un elenco separato da consegnare alla libreria, ma si
*scrive* come una normale classe Python. Il prefisso `nn`, che nel codice delle
reti compare quasi a ogni riga, sta per *neural networks* (reti neurali) e
indica la parte di PyTorch che raccoglie i componenti con cui si costruiscono
le reti.

Abbiamo incontrato le classi e l'ereditarietà nella {doc}`sezione sulle basi di
Python </Python/basi>`, che le spiegava con l'immagine dello stampo per
biscotti: la classe è lo stampo, l'oggetto è il biscotto, ed *ereditare* vuol
dire partire da uno stampo che esiste già e aggiungergli qualcosa. Nel codice
l'ereditarietà si indica scrivendo fra parentesi il nome della classe di
partenza, come in `class MLP(nn.Module):`.

Il metodo `__init__` è il costruttore, cioè il metodo che Python esegue quando
l'oggetto viene creato. Nel modello il costruttore crea i componenti della rete
e li assegna ad attributi dell'oggetto. La sua prima riga è
`super().__init__()`, che prepara gli elenchi interni di `nn.Module` in cui
verranno registrati i componenti. Senza questa chiamata il programma si ferma
con un `AttributeError` alla prima assegnazione di uno strato, e per questo la
stessa riga si ritrova, identica, in ogni modello.

Ereditando da `nn.Module`, il modello sa già fare molte cose: registra tutti i
pesi sparsi nella rete, li sposta tutti insieme sulla scheda grafica, li salva
su un file e li consegna all'ottimizzatore. Dei gradienti si occupa
autograd: i pesi sono `nn.Parameter`, cioè tensori con `requires_grad=True`, e
autograd li traccia senza bisogno di altro codice.

Ecco il modello completo per MNIST, in cui le righe essenziali sono quelle dei
due metodi.

```python
import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()          # da griglia 28x28 a vettore 784
        self.hidden = nn.Linear(28 * 28, 128)  # ogni ingresso collegato a ogni neurone
        self.out = nn.Linear(128, 10)        # 10 uscite: una per cifra 0-9

    def forward(self, x):
        x = self.flatten(x)
        x = torch.relu(self.hidden(x))       # ReLU: i numeri negativi diventano zero
        return self.out(x)                   # punteggi grezzi, non probabilità

model = MLP()
print(model)          # elenca i pezzi che compongono il modello
# MLP(
#   (flatten): Flatten(start_dim=1, end_dim=-1)
#   (hidden): Linear(in_features=784, out_features=128, bias=True)
#   (out): Linear(in_features=128, out_features=10, bias=True)
# )
```

`````{tab} Elementare
I due metodi rispondono a due domande: di quali pezzi è fatta la rete, e quale
strada fanno i dati al suo interno. Alla prima risponde `__init__`: in questo
modello i pezzi sono uno strato che srotola l'immagine, uno strato nascosto da
128 neuroni e uno strato d'uscita da 10.

I numeri in ingresso e in uscita sono imposti dal problema: i 784 in ingresso
corrispondono ai pixel dell'immagine ($28 \times 28$), i 10 in uscita alle
cifre da 0 a 9. Il 128 nel mezzo, invece, è una scelta nostra. Con un valore
più grande la rete diventa più capiente, cioè capace di imparare di più, ma
anche più lenta; con uno più piccolo succede il contrario. Il valore adatto si
trova provando, e la sezione sul [flusso di lavoro](flusso-di-lavoro.md)
spiega come sceglierlo.

[Un pezzo assegnato a `self.qualcosa` entra nell'inventario della
rete]{.pt-matita}. L'addestramento regolerà proprio i pezzi di questo
inventario, e basta una sola riga per salvarlo tutto su un file o per
spostarlo tutto insieme sulla scheda grafica.

Se invece i pezzi si mettono in una normale lista di Python, ad esempio
`self.strati = [nn.Linear(784, 128), nn.Linear(128, 10)]`, i dati li
attraversano senza problemi, ma nell'inventario quei pezzi non compaiono. Di
conseguenza nessuno li addestra e nessuno li salva, e restano com'erano al
momento della creazione.

Il difetto non dà alcun segno finché non sposti la rete sulla scheda grafica. A
quel punto quei pezzi restano indietro, perché la riga che sposta l'inventario
non li comprende: i dati arrivano sulla scheda, ma i pezzi sono rimasti sul
processore, e il calcolo non si può fare con numeri che stanno in due posti
diversi: il programma si ferma con un errore. Per una fila di pezzi esiste una
lista apposita, `nn.ModuleList`, che li inserisce nell'inventario uno per uno.

Alla seconda domanda risponde `forward`, che dice quale strada fanno i dati:
l'immagine entra, viene srotolata, attraversa lo strato nascosto e poi la ReLU,
ed esce sotto forma di 10 punteggi, uno per cifra. La ReLU è un filtro molto
semplice: lascia passare i numeri positivi e porta a zero quelli negativi.

Il calcolo che avviene dentro lo strato non ha niente di misterioso: ogni
neurone riceve tutti i numeri in arrivo, moltiplica ciascuno per un numero suo,
somma i prodotti e al totale aggiunge un altro numero. Il filtro, però, non fa
parte dello strato: si applica a parte, ai numeri che escono dallo strato, e
per questo chi scrive la rete deve ricordarsi di inserirlo.

Al resto pensano altri: `nn.Module` registra i pesi, li sposta e li salva, e il
registratore di autograd, già acceso su ciascun peso, ne calcola i gradienti.
Poiché `forward` è normale codice Python, puoi inserirci un `print` per
guardare i numeri a metà percorso, o un `if` per far prendere ai dati una
strada diversa. Il modello, quindi, è codice che viene eseguito, non una
descrizione da consegnare a qualcun altro.

Il metodo `forward`, però, non si chiama mai per nome. Per mettere in moto la
rete si scrive `model(x)`, con le parentesi subito dopo l'oggetto, come per una
funzione, e non `model.forward(x)`. Le due righe sembrano equivalenti e danno
lo stesso risultato, ma la seconda salta i ganci che altri strumenti collegano
al passaggio dei dati: ad esempio quelli che stampano la forma dei numeri a
ogni strato, o quelli che spengono una parte dei pesi per alleggerire la rete.
Quegli strumenti smettono così di funzionare, e il programma non segnala
nessun errore.
`````

`````{tab} Superiore
`nn.Module` tiene il registro dei parametri del modello. In particolare, [ogni
attributo che sia a sua volta un modulo (o un `nn.Parameter`) viene registrato
automaticamente]{.pt-matita}, e `model.parameters()` restituisce un iteratore
su tutti i parametri registrati, compresi quelli con `requires_grad=False`. È
questo iteratore che passeremo all'ottimizzatore.

Ciò che si trova invece in una lista Python ordinaria non viene registrato: il
`forward` lo usa comunque, ma resta escluso da `parameters()` e dallo
`state_dict()`. Per una sequenza di moduli di lunghezza variabile si usa
`nn.ModuleList` (oppure `nn.ModuleDict` se servono i nomi, e
`nn.ParameterList` per i parametri), che registra gli elementi contenuti. Di
conseguenza i loro parametri compaiono in `parameters()`, e le chiavi dello
`state_dict` portano l'indice (`strati.0.weight`). Infine, un tensore che fa
parte dello stato del modulo ma non dei suoi parametri si registra con
`register_buffer`, e con `persistent=False` resta escluso dallo `state_dict`.

`nn.Linear(d, u)` realizza la trasformazione affine

$$
\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{b},
$$

dove $\mathbf{x}$ è il vettore dei $d$ valori in ingresso e $\mathbf{h}$
quello dei $u$ valori in uscita, entrambi scritti come colonne,
$\mathbf{W} \in \mathbb{R}^{u \times d}$ è la matrice dei pesi e
$\mathbf{b} \in \mathbb{R}^{u}$ è il vettore dei bias. Pesi e bias sono
`nn.Parameter`, che per default hanno `requires_grad=True`; con `bias=False` il
termine $\mathbf{b}$ è assente.

I valori iniziali dei pesi e dei bias si estraggono a caso con distribuzione
uniforme nell'intervallo $\left[-1/\sqrt{d},\, 1/\sqrt{d}\right]$. Nel codice
sorgente compare `kaiming_uniform_` con `a=math.sqrt(5)`, che nonostante il
nome è un'inizializzazione diversa da quella di He: la sua varianza è $1/(3d)$,
cioè un sesto di quella di He. `nn.Conv2d` segue la stessa regola con
$d = C_{\text{in}} k^2$, il numero di valori che ogni filtro legge. La
{doc}`sezione sull'inizializzazione
</DeepLearning/ottimizzazione-regolarizzazione>` spiega perché questa scelta
conti e che cosa usare al suo posto.

Su un batch la libreria dispone gli esempi per righe: data
$\mathbf{X} \in \mathbb{R}^{B \times d}$, dove $B$ è il numero di esempi nel
batch, calcola $\mathbf{X}\mathbf{W}^\top + \mathbf{b}$, cioè la stessa
trasformazione scritta in forma trasposta. L'attributo `.weight` conserva
comunque la forma $u \times d$.

A differenza di quanto accade in altre librerie, la funzione di attivazione non
fa parte dello strato: è una funzione (`torch.relu`) o un modulo (`nn.ReLU`)
che si applica esplicitamente in `forward`, ed è coerente con la scelta di
scrivere il modello come codice Python.

La chiamata `model(x)` invoca `forward` attraverso il metodo `__call__`, che
esegue anche gli **hook** registrati sul modulo (`register_forward_pre_hook`,
`register_forward_hook`, `register_full_backward_hook`). Su questi hook si
basano strumenti come `torchinfo`, che con un *forward hook* legge la forma di
ogni strato, e la potatura di `torch.nn.utils.prune`, che con un *pre-hook*
applica la maschera ai pesi prima di ogni passata. Poiché `model.forward(x)` li
salta tutti senza segnalare alcun errore, `forward` non si chiama mai
direttamente.

```python
mm = nn.Linear(2, 2)
chiamate = []
mm.register_forward_hook(lambda modulo, ingresso, uscita: chiamate.append(1))
mm(torch.randn(1, 2))           # passa da __call__: l'hook scatta
mm.forward(torch.randn(1, 2))   # chiamata diretta: l'hook no
print(len(chiamate))
```

```text
1
```
`````

## La scorciatoia: `nn.Sequential`

Quando la rete è una semplice catena, in cui l'uscita di ogni strato entra nel
successivo senza diramazioni, si può fare a meno della classe:

```python
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)
```

`````{tab} Elementare
In un autolavaggio a tunnel l'auto entra da un capo, passa per il prelavaggio,
le spazzole, il risciacquo, la cera e l'asciugatura, sempre in quest'ordine, ed
esce dall'altro capo. `nn.Sequential` descrive la rete allo stesso modo:
elenchi i passaggi nell'ordine in cui il dato li attraversa, e non serve dire
come sono collegati, perché ciascuno consegna il risultato al successivo.

Nell'elenco anche la ReLU diventa un passaggio del tunnel,
`nn.ReLU()`, come l'asciugatura, che non lava niente ma senza la quale il
risultato sarebbe diverso. È la stessa ReLU di prima in un'altra forma:
`torch.relu` è una funzione da chiamare dentro `forward`, mentre `nn.ReLU()` è
un pezzo da inserire nell'elenco.

[Questa scrittura va bene finché la rete è una fila di passaggi]{.pt-matita}.
Quando la fila non basta più, cioè quando il dato deve dividersi in due strade
e poi ricongiungersi, o saltare un passaggio, si torna alla classe. Un tunnel a
corsia unica non lo permette, e un elenco non lo sa descrivere, mentre in
`forward` si può, perché lì i risultati intermedi sono normali variabili Python.
`````

`````{tab} Superiore
`nn.Sequential` rappresenta una funzione composta
$f = f_L \circ \dots \circ f_2 \circ f_1$, in cui l'ordine della lista fissa
l'ordine di composizione. È adatta alle topologie *lineari*, con un ingresso,
un'uscita e nessuna ramificazione. Per più ingressi, per le skip connection o
per i rami paralleli, come nelle ResNet che incontreremo nel capitolo sul deep
learning, si torna a `nn.Module` con un `forward` esplicito, in cui le
ramificazioni sono semplici variabili Python.

In questo, PyTorch differisce da Keras, che per descrivere un grafo con rami
affianca all'API `Sequential` un'API funzionale separata: in PyTorch una
seconda API non serve, perché la composizione arbitraria si scrive già in
Python. [Il limite di `nn.Sequential` è preciso: da un modulo al successivo
passa un solo tensore]{.pt-matita}, e un modulo che ne richiede due solleva un
`TypeError`. Per MNIST basta la pila lineare.
`````

## Quanti parametri ha questa rete?

I parametri sono i numeri che il modello impara, cioè i pesi e i bias che
l'addestramento regolerà. Non tutti i componenti della rete ne hanno: lo strato
che srotola l'immagine, ad esempio, sposta i numeri senza cambiarli, e quindi
non ha parametri.

[Contare i parametri è il primo controllo da fare su qualunque modello, prima
ancora di addestrarlo]{.pt-matita}: se il numero non coincide con quello
atteso, la rete costruita non è quella che si aveva in mente.

`````{tab} Elementare
Ogni collegamento fra un ingresso e un neurone ha il suo peso, e ogni neurone
ha in più un piccolo termine di aggiustamento, il *bias*. Lo strato nascosto
collega 784 ingressi a 128 neuroni, quindi ha
$784 \times 128 + 128 = 100\,480$ numeri da imparare. Lo strato d'uscita ne ha
$128 \times 10 + 10 = 1\,290$. In totale, l'addestramento dovrà regolare
$101\,770$ numeri. Sono tanti, ma una rete moderna ne ha miliardi, e al
confronto MNIST è una palestra in miniatura.
`````

`````{tab} Superiore
Per `nn.Linear(d, u)` il numero di parametri è $u \cdot d + u$. Verifichiamolo
sul modello:

```python
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(n_params)   # 101770
```

`p.numel()` conta gli elementi di ciascun tensore, e il filtro su
`requires_grad`, utile nel *transfer learning*, esclude le eventuali parti
congelate, che l'addestramento non modifica. La pila per MNIST è
riassunta nella {numref}`fig-mlp-mnist`: lo strato nascosto ha
$784 \cdot 128 + 128 = 100\,480$ parametri, lo strato d'uscita
$128 \cdot 10 + 10 = 1\,290$.
`````

```{figure} ../figures/mlp-mnist.svg
:name: fig-mlp-mnist
:alt: "Pila verticale di cinque blocchi collegati da frecce: l'immagine 28 per 28 in ingresso, Flatten verso 784, Linear 784-128 con ReLU, Linear 128-10 che produce i logit, e in fondo la softmax. Una graffa laterale marca come nn.Sequential soltanto i tre blocchi centrali: l'ingresso e la softmax restano fuori dal modello."
:width: 70%

Il percettrone multistrato per MNIST: l'immagine viene srotolata in 784
numeri, compressa a 128, infine proiettata su 10 punteggi grezzi, uno per
cifra. La trasformazione di quei punteggi in probabilità (si chiama *softmax*)
non sta nel modello, ma dentro la funzione di perdita, che li riceve grezzi.
```

## Misurare l'errore: le funzioni di perdita

Il modello ora esiste, ma non ha ancora imparato niente, perché i suoi pesi
sono numeri casuali. Per addestrarlo serve prima di tutto un modo di misurare
*quanto sbaglia*, cioè la funzione di perdita, o loss.

Anche le loss sono moduli di `torch.nn`: non fanno parte della rete, ma si
costruiscono, si spostano su un dispositivo e si chiamano come gli strati. Le
due che useremo più spesso coprono i due casi principali, cioè quando la
risposta giusta è un numero e quando è una scelta fra categorie.

```python
loss_regressione = nn.MSELoss()            # per predire numeri continui
loss_classi = nn.CrossEntropyLoss()        # per scegliere tra classi

# esempio: 2 immagini finte date in pasto al modello non ancora addestrato.
# (2, 1, 28, 28) = 2 immagini, 1 canale (MNIST è in scala di grigi), 28x28 pixel
logits = model(torch.randn(2, 1, 28, 28))  # shape (2, 10): 10 punteggi per immagine
target = torch.tensor([3, 7])              # le cifre vere sono un 3 e un 7
errore = loss_classi(logits, target)       # un numero solo: la loss media
print(errore.item())                       # circa 2,3 (con due sole immagini balla)
```

Il numero stampato cambia a ogni esecuzione, perché sia i pesi sia le due
immagini sono estratti a caso. Con due sole immagini oscilla parecchio, fra
$1{,}8$ e $2{,}9$.

Il valore attorno a cui oscilla è $2{,}3$, ed è il riferimento con cui si
leggono tutte le loss di un classificatore a dieci classi. Si tratta del
logaritmo naturale di dieci, $\ln 10 = 2{,}3026$, cioè del valore della
cross-entropy per un modello che assegna a ciascuna delle dieci cifre la
stessa probabilità, una su dieci.

Un modello appena creato parte vicino a questo valore, in media un poco sopra.
I pesi estratti a caso, infatti, gli fanno già preferire alcune cifre, e una
preferenza casuale fa perdere più di quanto faccia guadagnare: se alla cifra
giusta si toglie fiducia, la loss aumenta più di quanto diminuirebbe dandole
la stessa fiducia in più. Il programma su MNIST della {doc}`sezione
sull'addestramento <addestramento>` stampa il valore da cui parte il nostro
modello. [Un addestramento che funziona scende da questo valore; se la loss
resta lì, il modello non ha imparato niente]{.pt-matita}.

`````{tab} Elementare
Un perito visita due appartamenti in una mattina e sulla scheda di ciascuno
scrive tre numeri: il valore di mercato, le spese annue e i giorni che
serviranno per venderlo. Mesi dopo si conoscono i valori veri, e l'agenzia lo
multa per gli errori: per ogni numero sbagliato, la multa è il quadrato
dell'errore.

Ad esempio, un errore di $2$ comporta una multa di $4$, un errore di $10$ una
multa di $100$: un errore cinque volte più grande produce una multa venticinque
volte più grande. Questa misura è la **MSE** (*mean squared error*, errore
quadratico medio), e si usa quando la risposta è un numero, come il valore di
un immobile o la temperatura di domani.

Sulle due schede ci sono sei numeri, e quindi sei multe. Se il perito li ha
sbagliati tutti di $2$, le multe sono sei da $4$ ciascuna, e la loro media è
$4$: l'agenzia divide infatti per il numero delle multe, non per quello degli
appartamenti visitati.

Un altro ufficio, invece, somma le tre multe di ciascuna scheda, che fanno
dodici per scheda e ventiquattro in tutto, e divide il totale per le due
schede, ottenendo $12$. Con gli stessi identici errori il risultato è tre volte
più grande, cioè tante volte quanti sono i numeri chiesti per ogni
appartamento. Se ogni scheda avesse un numero solo, i due calcoli
coinciderebbero.

In tutti e due i casi il perito più bravo resta il più bravo; cambia
quanto pesa la multa, cioè quanto spinge il perito a correggersi, e una multa
tre volte più grande lo spinge tre volte di più. Di conseguenza, chi ha
regolato la lunghezza del passo dell'addestramento sul primo calcolo e poi
passa al secondo trova ogni passo tre volte più lungo.

Un piano più sotto, un'impiegata legge le cifre scritte a mano sui formulari.
Invece di puntare tutto su una cifra sola, distribuisce la propria fiducia su
tutte e dieci, e la sua multa dipende da quanta fiducia aveva dato alla cifra
vera. Se alla cifra vera aveva dato il 90%, la multa è $0{,}11$; se aveva dato
il 10%, cioè la stessa fiducia a tutte e dieci, come chi tira a indovinare, la
multa è $2{,}3$; se aveva dato l’1%, la multa è $4{,}6$.

Guarda gli ultimi due casi: dal 10% all’1% la fiducia si divide per dieci, e la
multa raddoppia esattamente. Infatti ogni volta che la fiducia data alla cifra
vera si divide per dieci, la multa cresce degli stessi $2{,}3$. Il primo dei
due casi è la fiducia piena divisa per dieci una volta, e la sua multa contiene
quell'aumento una volta; il secondo è la fiducia piena divisa per dieci due
volte, e la sua multa lo contiene due volte. Dare quasi tutta la fiducia alla
cifra vera, invece, non costa quasi niente.

Conta quindi il rapporto fra le fiducie, e non la loro differenza. E la multa
non ha un limite: ogni nuova divisione per dieci della fiducia nella cifra vera
aggiunge altri $2{,}3$.

Questa misura è la **cross-entropy**, e si usa quando la risposta è una scelta
fra categorie, come quale cifra o quale animale. C'è una multa per ogni
formulario, e con dieci formulari esaminati insieme il risultato è la media
delle dieci multe.

Sul foglio, però, l'impiegata non scrive percentuali: scrive un punteggio per
ogni cifra, alto per il $3$ che le sembra di vedere e basso per l’$8$ che le
pare improbabile. È l'agenzia a trasformare i punteggi in percentuali, nello
stesso momento in cui calcola la multa, e i due calcoli fatti insieme sono più
precisi che fatti uno dopo l'altro. Una percentuale piccolissima, scritta prima
di calcolarne la multa, perde precisione nel passaggio, e a volte arriva come
uno zero esatto.

Allo stesso modo `nn.CrossEntropyLoss` riceve i punteggi grezzi, che prima di
diventare probabilità si chiamano **logit**, ed esegue la trasformazione al suo
interno. Per questo la softmax non va inserita nel modello, e inserirla è un
errore che non produce nessun messaggio. Se allo sportello bisogna dire quanto
l'impiegata è sicura, le percentuali si ricavano dai punteggi con un passaggio
a parte, che serve a leggere il risultato e non ad addestrare.
`````

`````{tab} Superiore
Per la regressione, `nn.MSELoss` calcola

$$
\mathcal{L} = \frac{1}{B D} \sum_{i=1}^{B} \sum_{k=1}^{D}
              (\hat{y}_{ik} - y_{ik})^2,
$$

dove $i$ scorre i $B$ esempi del batch e $k$ le $D$ uscite di ciascun esempio.
Si noti che la media si calcola su tutti gli elementi del tensore, non sugli
esempi. Le due medie coincidono quando ogni esempio ha una sola uscita, mentre
nella regressione con più uscite differiscono: chi somma i quadrati di un
esempio e poi calcola la media sugli esempi ottiene un numero $D$ volte più
grande di quello restituito dal modulo. Il punto di minimo è lo stesso, ma la
scala del gradiente cambia, e con essa il learning rate necessario.

Per la classificazione a $K$ classi, `nn.CrossEntropyLoss` combina in un solo
modulo `LogSoftmax` e `NLLLoss`: dati i logit $z_1, \dots, z_K$ e la classe
vera $c$ di un singolo esempio,

$$
\ell = -\log \hat{y}_c,
\qquad
\hat{y}_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}} ,
$$

dove $k$ e $j$ scorrono qui le $K$ classi, e non gli esempi, e $\ell$ è la
perdita di una singola predizione, cioè il termine che la media sul batch somma
esempio per esempio.

Sul batch il modulo restituisce $\mathcal{L}$, cioè la media di questi termini
sui $B$ esempi (`reduction='mean'`, il default). È il "numero solo" stampato dal
codice, e in questo caso la media sugli elementi coincide con la media sugli
esempi, perché c'è un solo termine per esempio. Con pesi per classe
(`weight`), però, la media divide per la somma dei pesi delle classi vere, e
con `ignore_index` per il numero dei target non ignorati, anziché per $B$:

$$
\mathcal{L} = \frac{\sum_{i=1}^{B} w_{y_i}\,\ell_i}{\sum_{i=1}^{B} w_{y_i}},
$$

dove $y_i$ è la classe vera dell'esempio $i$ e $w_{y_i}$ il suo peso.

Se i logit sono indipendenti dall'etichetta e le classi sono equiprobabili,
come in un modello appena creato, la loss attesa è
$\log \sum_{k} e^{z_k} - \frac{1}{K} \sum_{k} z_k \ge \log K$. La
disuguaglianza discende da quella di Jensen: la media degli $e^{z_k}$ non è mai
minore dell'esponenziale della media degli $z_k$, e l'uguaglianza vale solo con
logit tutti uguali. Per questo un modello non addestrato parte in media poco
sopra $\ln 10$; su un insieme sbilanciato, o su un campione piccolo, un modello
particolare può partire poco sotto.

La cross-entropy si applica ai logit, e non a probabilità già normalizzate, per
due ragioni. La prima è numerica: il calcolo congiunto usa
$\log \sum_j e^{z_j} = z_{\max} + \log \sum_j e^{z_j - z_{\max}}$ (il
*log-sum-exp trick*), che non produce overflow per logit grandi e non passa mai
per un $\log 0$. La seconda riguarda il gradiente, che rispetto ai logit vale

$$
\frac{\partial \ell}{\partial z_k} = \hat{y}_k - \mathbb{1}[k = c],
$$

ed è limitato fra $-1$ e $1$; si annulla soltanto quando la predizione è
giusta e sicura, ed è quindi grande proprio dove il modello è sicuro e
sbagliato.

La MSE applicata alle probabilità si comporta diversamente: il suo gradiente
passa per la Jacobiana della softmax e diventa trascurabile dove
questa satura, anche quando la predizione è sbagliata. In classificazione si
sceglie la cross-entropy per questa ragione, e perché è la log-verosimiglianza
negativa di una distribuzione sulle classi {cite}`goodfellow2016deep`.

Una softmax in più nel modello compromette sia il calcolo congiunto sia questo
gradiente. La loss riceve probabilità in $[0, 1]$ e le tratta come logit,
quindi anche la predizione perfetta vale $-1 + \log(e + K - 1)$, cioè $1{,}46$
con $K = 10$, e la loss non può scendere sotto questo valore. Il gradiente,
inoltre, attraversa la Jacobiana della softmax aggiuntiva, che si annulla dove
il modello è sicuro. Per questo l'ultimo strato del modello non deve applicare
la softmax.

Se servono le probabilità, per leggere l'uscita e non per addestrare, si
applica `torch.softmax(logits, dim=1)` a valle del modello. Con etichette
intere il target ha forma $(B,)$ e dtype `int64`, e la codifica one-hot non
serve.
`````

Le due funzioni di perdita, la MSE e la cross-entropy, hanno anche una forma
che si può disegnare, e messe una accanto all'altra fanno vedere a colpo
d'occhio ciò che i numeri mostrano uno alla volta
({numref}`fig-mse-vs-crossentropy`).

I due grafici hanno sull'asse orizzontale due grandezze diverse, e non vanno
letti come due curve sovrapposte. In quello di sinistra l'asse orizzontale
riporta l'errore, cioè di quanto la predizione ha mancato il valore vero; in
quello di destra la probabilità che il modello ha assegnato alla risposta
giusta, da zero (il modello l'ha esclusa) a uno (ne era certo). L'asse
verticale riporta in tutti e due la penalità.

```{figure} ../figures/loss-function-cosa-ottimizziamo.svg
:name: fig-mse-vs-crossentropy
:alt: "Due grafici affiancati. A sinistra, la MSE: una parabola con il minimo nello zero, sull'asse orizzontale l'errore fra predizione e valore vero. A destra, la cross-entropy: una curva che scende da valori altissimi vicino allo zero fino a zero in uno, sull'asse orizzontale la probabilità assegnata alla classe vera."
:width: 96%

La parabola perdona gli errori piccoli; la cross-entropy non perdona la
sicurezza sbagliata, e cresce senza limite man mano che il modello esclude la
risposta giusta.
```

In classificazione si sceglie la cross-entropy per due ragioni. La prima è che
si tratta della log-verosimiglianza negativa di una distribuzione sulle classi,
come mostra la sezione {doc}`Da dove viene la loss
</RetiNeurali/da-dove-viene-la-loss>`: minimizzarla equivale a rendere la
risposta giusta il più probabile possibile, e la penalità senza limite della
figura ne è la conseguenza.

La seconda ragione è che la cross-entropy corregge di più dove serve: quando il
modello è sicuro e sbagliato, la sua spinta resta forte, mentre negli stessi
casi la spinta dell'errore quadratico sulle probabilità diventa quasi nulla.

A questo punto il modello esiste, e c'è un modo di misurare quanto sbaglia.
Manca ancora la parte che usa quella misura per correggerlo, ed è l'argomento
della {doc}`sezione sull'addestramento <addestramento>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Ogni pezzo di rete è un modulo: in `__init__` si elencano i componenti, in
  `forward` si dice quale strada fanno i dati. È normale codice Python, quindi
  si può inserire un `print` per guardare i numeri a metà percorso. I pezzi
  vanno assegnati a `self` (o messi in una `nn.ModuleList`), altrimenti nessuno
  li addestra.
- `nn.Sequential` è la scorciatoia per una rete fatta da una fila di passaggi;
  se il dato deve dividersi in più strade o saltare un passaggio, si torna a
  scrivere `forward` a mano.
- Uno strato che collega ogni ingresso a ogni neurone ha un peso per
  collegamento più un aggiustamento per neurone: in tutto, il numero degli
  ingressi moltiplicato per quello dei neuroni, più il numero dei neuroni.
  Contare questi numeri è il primo controllo da fare su qualunque modello, e
  richiede una moltiplicazione per strato.
- La funzione di perdita misura quanto il modello sbaglia: si usa
  `nn.MSELoss` quando la risposta è un numero, `nn.CrossEntropyLoss` quando è
  una scelta fra categorie. A quest'ultima si danno i punteggi grezzi, non le
  probabilità, perché la trasformazione la esegue lei al suo interno. Con dieci
  classi, chi tira a indovinare ottiene una perdita di 2,3, e un addestramento
  che funziona scende da quel valore.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Ogni parte di una rete è un `nn.Module`: `__init__` ne crea i
  sottomoduli, `forward` stabilisce il percorso dei dati, in normale Python
  ispezionabile riga per riga. I sottomoduli raccolti in una lista vanno in una
  `nn.ModuleList`; il modulo si chiama con `model(x)`, che esegue gli *hook*, e
  non con `model.forward(x)`.
- `nn.Sequential` è la scorciatoia per le catene semplici; per topologie
  con rami si scrive il `forward` a mano.
- `nn.Linear(d, u)` calcola $\mathbf{W}\mathbf{x}+\mathbf{b}$ e ha
  $u \cdot d + u$ parametri; `model.parameters()` li consegna
  all'ottimizzatore, il componente che nel training loop applicherà le
  correzioni.
- Le loss sono moduli: `nn.MSELoss` per la regressione, `nn.CrossEntropyLoss`
  per la classificazione. Quest'ultima è la log-verosimiglianza negativa, riceve
  i logit perché applica la softmax al suo interno, e su un modello non
  addestrato vale in media poco più di $\ln K$.
```
`````
