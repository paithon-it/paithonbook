---
titolo_ricerca: "Transfer learning: riusare una rete addestrata"
descrizione: "Come classificare immagini partendo da una rete già addestrata:
  base e testa, feature extraction contro fine-tuning, con un esempio in
  PyTorch."
---
# Classificazione e transfer learning

La vittoria di AlexNet a ImageNet, nel 2012, è raccontata fra le
{doc}`architetture storiche </DeepLearning/architetture-storiche>`. In quel
racconto compare, quasi di passaggio, un dettaglio che qui diventa l'argomento
principale: due delle sette reti da cui veniva il risultato vincente avevano
alle spalle un primo addestramento su quindici milioni di immagini. Avevano
imparato prima a distinguere ventiduemila categorie, e soltanto dopo erano
state rifinite sulle mille categorie della gara. Gli autori chiamano questo
secondo passaggio *fine-tuning*, e scrivono la parola fra virgolette
{cite}`krizhevsky2012imagenet`.

Quel risultato si reggeva comunque su 1,2 milioni di immagini etichettate a
mano. Ormai quasi nessuno deve ripetere una fatica simile, perché possiamo
*prendere in prestito* ciò che quelle reti hanno già imparato. La tecnica si
chiama **transfer learning**, ed è oggi il modo abituale di costruire un
classificatore di immagini.

## Dalla foto all'etichetta: base e testa

Una rete convoluzionale (CNN) che classifica un'immagine è composta da tre
parti disposte in sequenza. Una **base** di strati convoluzionali trasforma
l'immagine in una pila di *feature map*; un passaggio successivo le riassume in
una lista di numeri; infine una **testa** (*head*) calcola, a partire da quella
lista, una probabilità per ciascuna classe. Il transfer learning tratta queste
parti in modo diverso, e la prima differenza fra loro è il numero di parametri
che ciascuna contiene.

`````{tab} Elementare

L'immagine entra nella rete come una griglia di pixel e attraversa una pila di
strati convoluzionali, quelli della {doc}`sezione sulle reti convoluzionali
</DeepLearning/reti-convoluzionali>`. Ciascuno strato fa scorrere
sull'immagine una piccola lente, sempre la stessa, che in termini tecnici si
chiama *filtro*, e segna i punti in cui trova il disegno che la lente cerca. I
primi strati riconoscono elementi semplici, come bordi, angoli e macchie di
colore; quelli più profondi combinano questi elementi in forme via via più
complesse: la trama di un pelo, un occhio, un muso.

Alla fine la rete riassume in una lista di numeri tutto ciò che gli strati
hanno trovato, e un ultimo strato trasforma la lista in probabilità: `cane
0.82`, `gatto 0.11`, e così via per tutte le altre categorie. Sono percentuali
scritte come frazioni di uno, quindi `0.82` si legge «82 per cento», e la somma
di tutta la lista vale $1$. La risposta della rete è l'etichetta con il numero
più alto.

Come fa la rete ad avere le lenti giuste? Le si mostrano foto di cui si conosce
già l'etichetta, e nella lista delle probabilità si guarda una sola voce,
quella dell'etichetta vera. Se su quella voce la rete ha scritto `0.82`, riceve
una penalità piccola; se ha scritto `0.11`, una penalità grande. Dopo ogni foto
la rete corregge di pochissimo tutti i suoi pesi, dalla prima lente all'ultimo
strato, in modo da far salire quella voce. Questo procedimento, ripetuto su
milioni di foto, è l'addestramento.

I pesi della rete non sono distribuiti in modo uniforme fra le sue parti, e la
cosa conta perché, nel transfer learning, la testa è la parte che si
sostituisce. In una rete moderna la testa, cioè l'insieme degli strati che
vengono dopo le lenti, contiene pochi pesi; nelle prime reti di questo tipo
accadeva il contrario. In AlexNet, ad esempio, novantasei pesi su cento stavano
negli ultimi tre strati, e rifare quella testa voleva dire rifare quasi tutta
la rete. [Sostituire la testa, quindi, è un lavoro di proporzioni molto diverse
su una rete di allora e su una rete di oggi]{.pt-matita}.

`````

`````{tab} Superiore

L'ingresso è un tensore $\mathbf{X} \in \mathbb{R}^{C\times H\times W}$
(canali, altezza, larghezza: l'ordine *channels-first* di PyTorch). Una
successione di blocchi, ciascuno composto da convoluzione, batch normalization
e non linearità, lo trasforma in una *feature map* sempre più piccola nelle
dimensioni spaziali e sempre più ricca di canali. Nelle architetture della
prima generazione la riduzione spaziale è affidata al pooling, in quelle
attuali alle convoluzioni con passo maggiore di uno: in ResNet-18, ad esempio,
gli strati di pooling sono soltanto due, contro sette convoluzioni a passo due.

Al termine della base, un *global average pooling* riduce la mappa a un
vettore di caratteristiche $\mathbf{h}\in\mathbb{R}^d$, con $d = 512$ in
ResNet-18. Uno strato *fully-connected* seguito dalla softmax lo trasforma poi
in una distribuzione di probabilità sulle $K$ classi, e queste due operazioni
formano la testa di classificazione:

$$
\hat{y}_k = \frac{e^{\mathbf{w}_k^\top \mathbf{h}+b_k}}{\sum_{j=1}^{K} e^{\mathbf{w}_j^\top \mathbf{h}+b_j}} .
$$

Qui $\hat{y}_k$ è la probabilità stimata della classe $k$, $\mathbf{w}_k$ è la
riga di pesi associata a quella classe e $b_k$ è il suo termine costante. Su un
singolo esempio la loss è la *cross-entropy*
$\ell = -\sum_k y_k \log \hat{y}_k$, dove $y_k$ vale 1 sulla classe vera e 0
sulle altre; della somma resta quindi il solo termine
$-\log \hat{y}_{\text{vera}}$. L'addestramento minimizza la media
$\mathcal{L}$ di questa loss sull'insieme degli esempi, ottimizzando tutti
i parametri $\theta$ della rete.

Si noti che la softmax compare nella formula ma non nel codice, perché
`nn.CrossEntropyLoss` si aspetta in ingresso i logit e applica la softmax al
proprio interno. Per questo la testa scritta in PyTorch è una semplice
`nn.Linear`, senza softmax ({doc}`Moduli, strati, loss </PyTorch/moduli>`).

Le reti della prima generazione, AlexNet e VGG, appiattivano invece la mappa in
un vettore e lo passavano a tre strati densi. In AlexNet questi strati
contengono il 96% dei $60\,965\,224$ parametri della versione descritta
nell'articolo, [e per questo «sostituire la testa» è un'operazione di peso
molto diverso nelle due famiglie di reti]{.pt-matita}.

`````

## Perché partire da zero costa caro

Una CNN moderna ha da qualche milione a decine di milioni di parametri, cioè i
numeri interni che la rete regola mentre impara: ResNet-18, ad esempio, ne ha
più di undici milioni. Per regolare tanti parametri servono moltissimi esempi
etichettati e una grande potenza di calcolo.

Un progetto reale, però, dispone di poche migliaia di foto: le lastre di un
ambulatorio, i difetti su una linea di produzione, le specie di una guida
botanica. Con così pochi esempi una rete addestrata da zero va incontro
all'overfitting, cioè impara a memoria gli esempi che ha visto invece della
regola che li spiega. Sulle foto di addestramento l'errore scende quasi a zero,
mentre su quelle nuove resta alto. [Il collo di bottiglia, quasi sempre, sono
i dati e il tempo, non l'algoritmo]{.pt-matita}.

## Prendere in prestito: transfer learning

L'idea del transfer learning è semplice: invece di ripartire da zero,
prendiamo una rete già addestrata su un grande dataset (quasi sempre ImageNet)
e la adattiamo al nostro compito. Il metodo funziona perché ciò che una rete
impara nei primi strati serve anche a compiti diversi da quello per cui è stata
addestrata.

`````{tab} Elementare

Un cuoco ha passato anni a imparare le tecniche di base: tagliare, soffriggere,
montare, impastare. Se domani deve preparare un piatto che non ha mai
cucinato, non ricomincia da capo, perché quelle tecniche gli servono comunque:
deve solo imparare la ricetta nuova.

Una CNN funziona allo stesso modo. I suoi primi strati imparano le «tecniche di
base» della visione (riconoscere bordi, angoli, trame e colori), e queste
tecniche valgono per quasi qualunque immagine. Soltanto gli ultimi strati
imparano la «ricetta» specifica di ImageNet, come distinguere un pastore
tedesco da un labrador. Per questo riusiamo le tecniche di base e riscriviamo
la sola ricetta.

Se si visualizzano i filtri che una rete ha costruito durante l'addestramento,
nei primi strati compaiono quasi sempre le stesse figure: bordi orientati in
tutte le direzioni e macchie di colore. Succede anche in reti diverse,
addestrate su fotografie per compiti diversi. Andando in profondità, invece, i
disegni che ogni strato cerca diventano sempre più legati al problema per cui
la rete è stata addestrata, e quindi sempre meno riusabili altrove.

`````

`````{tab} Superiore

Che i primi strati di una CNN imparino filtri generici è un fatto osservato.
Visualizzando i pesi degli strati iniziali {cite}`zeiler2014visualizing` si
trovano rilevatori di bordi orientati e di macchie di colore, molto simili ai
filtri di Gabor, con cui si modellano i campi recettivi della corteccia visiva
primaria. Salendo verso gli strati più profondi, le unità rispondono a motivi
via via più astratti e più specifici del compito.

Yosinski e colleghi {cite}`yosinski2014transferable` hanno quantificato questa
*trasferibilità*. Le caratteristiche dei primi strati si trasferiscono quasi
senza perdita a compiti diversi, mentre quelle degli strati successivi
diventano sempre più specializzate, e meno riusabili, man mano che ci si
avvicina all'uscita. Il calo di prestazioni che accompagna il trasferimento,
tuttavia, non dipende soltanto dalla specializzazione. Contribuisce anche il
taglio fra gli strati trasferiti e quelli riaddestrati, perché separa neuroni
che si erano adattati l'uno all'altro. Un calo, infatti, si osserva anche
quando si trasferiscono gli strati sullo stesso compito per cui erano stati
addestrati, e in quel caso la specializzazione non può esserne la causa.

Ne segue una strategia: congelare gli strati bassi, che sono generici, e
riaddestrare sul nuovo dominio quelli alti, che sono specifici. Anche quando in
seguito si rifiniscono tutti gli strati, partire da pesi trasferiti conviene
quasi sempre.

`````

[Riusiamo dunque la base, che è la parte generica, e sostituiamo solo la
testa]{.pt-matita}.

```{figure} ../figures/transfer-learning.svg
:name: fig-transfer
:alt: Un'immagine entra in una base convoluzionale pre-addestrata su ImageNet con i pesi congelati, seguita da una testa di classificazione nuova e addestrabile che produce le probabilità delle classi.
:width: 90%

La rete pre-addestrata (in teal, il verde-azzurro) fa da estrattore di
caratteristiche: riduce l'immagine alla lista di numeri che la descrivono.
Sopra di essa montiamo una testa nuova (in terracotta) per il nostro compito.
```

Come mostra la {numref}`fig-transfer`, teniamo la base convoluzionale
addestrata su ImageNet, che in inglese si chiama *backbone* («spina dorsale»).
Sopra la base montiamo una testa nuova, con tante uscite quante sono le nostre
categorie: se ad esempio le nostre foto vanno divise in cinque categorie, la
testa ha cinque uscite invece delle mille di ImageNet.

```{figure} ../figures/pooling-e-gerarchie.svg
:name: fig-gerarchia-pooling
:alt: "Una rete convoluzionale attraversata da sinistra a destra: le griglie delle attivazioni si rimpiccioliscono a ogni stadio, da quattro per quattro a due per due a una casella sola. In parallelo, ciò che gli strati rilevano passa dai bordi e dalle linee orientate alle forme geometriche composte, fino all'oggetto intero, riconosciuto come «gatto»."
:width: 100%

Le griglie si rimpiccioliscono e il significato cresce. A ogni stadio il
pooling (il passaggio che riassume ogni piccolo blocco di caselle in un numero
solo) dimezza la griglia, e ogni casella finisce per rispondere a una porzione
d'immagine più grande: prima un bordo, poi una forma, infine l'oggetto intero.
```

La {numref}`fig-gerarchia-pooling` mostra due cambiamenti che avvengono
insieme: le griglie si rimpiccioliscono, e gli elementi riconosciuti dagli
strati diventano più grandi, dai bordi alle forme fino all'oggetto intero. Di
conseguenza, non tutti gli strati si riusano allo stesso modo. Bordi, trame e
forme si trovano in qualunque fotografia, e gli strati che li costruiscono
servono a qualunque compito di classificazione. Distinguere le mille categorie
di ImageNet, invece, serve solo per quel compito, e spetta alla testa.

Se però il compito richiede la posizione esatta dei pixel, come nella
segmentazione, perdere risoluzione è un danno: la {doc}`sezione sulla
segmentazione <detection-segmentazione>` mostra come recuperarla.

## Congelare o rifinire: feature extraction vs fine-tuning

`````{tab} Elementare

Per riusare la base ci sono due strade. Con la **feature extraction** blocchi,
o congeli, tutta la base: la usi solo per trasformare le immagini in liste di
numeri, e addestri da zero la sola testa. Poiché i pesi da regolare sono
soltanto quelli della testa, che sono pochissimi, bastano poche foto e pochi
minuti di calcolo.

Con il **fine-tuning** sblocchi anche gli *ultimi* strati della base e li
riaddestri insieme alla testa, in modo che la rete si adatti meglio al tuo
**dominio**, cioè al tipo di immagini di cui ti occupi: le tue lastre, le tue
foglie, i tuoi pezzi meccanici. Questa strada dà risultati migliori, ma
richiede più foto e va percorsa con cautela.

La cautela serve perché una rete non tiene il suo sapere in un cassetto
separato: tutto ciò che sa sta nei pesi, gli stessi che il riaddestramento
sposta. Se li sposti di poco, la rete si adatta al tuo dominio; se li sposti di
molto, cancelli il sapere precedente e, senza accorgertene, ricominci da capo.
Per questo il fine-tuning si fa con spostamenti cento volte più piccoli di
quelli con cui si addestra la testa.

Anche una base congelata, però, continua a cambiare, perché contiene strati di
*batch normalization*. Questi strati si comportano come una macchina
fotografica in automatico, che regola l'esposizione sulla media di ciò che
inquadra. Prima di passare i numeri allo strato successivo, li rimettono in
scala in base a quanto sono chiare e variegate le foto che stanno guardando.

Mentre la rete si addestra, quelle foto sono il gruppo che sta passando (il
*batch*). Intanto ciascuno di questi strati tiene un appunto con la media delle
foto viste fino a quel momento, e su quell'appunto regolerà i numeri quando la
rete, finito l'addestramento, verrà messa al lavoro. L'appunto non è uno dei
pesi della rete, e si aggiorna da solo: a ogni gruppo conserva nove decimi
della media vecchia e prende un decimo di quella del gruppo nuovo, anche quando
tutti i pesi sono bloccati.

Se blocchi i soli pesi e fai passare le tue lastre, ogni gruppo viene regolato
sulle lastre fin dal primo, e dopo qualche decina di gruppi anche l'appunto è
tarato sulle lastre invece che sulle foto di ImageNet. A ogni gruppo, infatti,
la parte dell'appunto che viene da ImageNet si riduce ai nove decimi, e dopo
venti gruppi ne resta poco più di un decimo. Così i numeri che la base
consegna alla testa continuano a cambiare, e la testa impara inseguendo un
bersaglio che si sposta.

[Perché la base resti ferma, bisogna dire a quegli strati di regolare i numeri
sull'appunto che hanno già e di smettere di aggiornarlo]{.pt-matita}. Lo si fa
anche quando si sbloccano gli ultimi strati con pochi esempi, perché una media
calcolata su un gruppo di poche foto salta da un gruppo all'altro.

Partire da una rete già addestrata, infine, conviene soprattutto quando le foto
sono poche: con moltissime foto e molto tempo, una rete partita da zero arriva
allo stesso punto, solo più tardi. Su immagini molto diverse dalle fotografie
di tutti i giorni, come le lastre, le tecniche di base imparate su ImageNet
servono meno di quanto si speri. Per sapere quanto servono nel tuo caso,
addestri la stessa rete nei due modi, da zero e a partire dai pesi di
ImageNet, sulle stesse foto, e confronti i risultati.

`````

`````{tab} Superiore

Nella **feature extraction** congeliamo l'intera base con
`requires_grad_(False)`: autograd smette di calcolarne i gradienti, i parametri
$\theta_{\text{base}}$ restano fissi e all'ottimizzatore passiamo solo i
parametri della testa, $\theta_{\text{head}}$.

Gli strati di *Batch Normalization* fanno eccezione. Le loro statistiche
correnti (media e varianza) sono **buffer**, non parametri. In modalità
`train()` lo strato normalizza con le statistiche del batch e aggiorna quelle
correnti a ogni forward, con o senza autograd, come media mobile delle
statistiche dei batch. Con il momento predefinito di PyTorch l'aggiornamento
della media è
$\hat{\mu} \leftarrow 0{,}9\,\hat{\mu} + 0{,}1\,\mu_{\mathcal{B}}$, e quello
della varianza ha la stessa forma. Una base «congelata» solo con
`requires_grad_(False)` continua quindi a spostarsi verso il nuovo dominio;
[per fermarla, i moduli BatchNorm vanno messi in modalità di valutazione
(`.eval()`)]{.pt-matita}, in cui normalizzano con le statistiche correnti e
non le aggiornano più.

Nel **fine-tuning** riattiviamo il gradiente sugli strati alti della base e
riprendiamo l'ottimizzazione con un learning rate molto basso (tipicamente
$10^{-5}$ contro $10^{-3}$), perché passi grandi sovrascriverebbero le
rappresentazioni utili. Non è necessario, inoltre, usare un unico passo: con i
*param group* dell'ottimizzatore ogni gruppo di strati riceve il proprio, tanto
più piccolo quanto più lo strato è basso. ULMFiT
{cite}`howard2018universal` ne fa una regola per un modello di linguaggio, il
*discriminative fine-tuning*, che pone $\eta_{l-1} = \eta_l / 2{,}6$. Il
fattore è empirico: su una CNN è quindi un punto di partenza, non una costante.

Ha importanza anche l'ordine in cui si addestrano le parti della rete. Una
testa appena inizializzata a caso produce all'inizio gradienti grandi e privi
di significato, che, propagandosi all'indietro nella base, ne deformano le
feature prima che la testa abbia imparato a usarle. Addestrare prima la sola
testa, e sbloccare la base soltanto dopo, protegge le feature da questo
effetto. Fuori dalla distribuzione di addestramento, questa procedura è anche
più efficace del fine-tuning diretto {cite}`kumar2022finetuning`.

I BatchNorm si lasciano in `.eval()` quando i batch del fine-tuning sono
piccoli, poiché le loro medie oscillerebbero da un batch all'altro; con batch
grandi e un dominio lontano da ImageNet, invece, aggiornarle sul nuovo dominio
può essere utile.

Il vantaggio del pre-addestramento dipende dai dati, e nessun teorema lo
garantisce: è massimo quando i dati del compito sono pochi, e si riduce quando
abbondano. Nel rilevamento su COCO, ad esempio, una rete inizializzata a caso
raggiunge, con un addestramento più lungo, la stessa accuratezza finale; il
pre-addestramento su ImageNet accelera la convergenza, ma non porta
necessariamente a un risultato migliore {cite}`he2019rethinking`.

Sulle immagini mediche il guadagno può essere piccolo, e modelli semplici e
leggeri ottengono prestazioni vicine a quelle delle architetture nate per
ImageNet {cite}`raghu2019transfusion`. Per stabilire se il pre-addestramento
serve, si confronta a parità di dati la stessa rete, una volta pre-addestrata e
una volta inizializzata a caso.

`````

## In pratica, con PyTorch

Il modulo `torchvision.models`, della libreria di visione che accompagna
PyTorch, contiene decine di reti già addestrate su ImageNet, pronte da
scaricare. Usiamo ResNet-18 {cite}`he2016deep`, un modello collaudato e il più
leggero della sua famiglia. In questa rete gli strati con pesi che
un'immagine attraversa in fila, dall'ingresso all'uscita, sono diciotto:
diciassette convoluzioni più la testa. Nel conteggio non entrano le tre
piccole convoluzioni che servono soltanto ad adattare le scorciatoie della rete
residua quando cambia la dimensione delle mappe.

Il compito è dividere le foto in cinque categorie, e iniziamo dalla feature
extraction.

```python
import torch
from torch import nn, optim
from torchvision import models

# 1. Rete pre-addestrata su ImageNet, con le sue trasformazioni
pesi = models.ResNet18_Weights.IMAGENET1K_V1
model = models.resnet18(weights=pesi)
preprocess = pesi.transforms()   # resize+crop a 224x224, normalizzazione ImageNet

# 2. Feature extraction: si congela tutta la base...
for p in model.parameters():
    p.requires_grad_(False)

# ...e anche i BatchNorm, che altrimenti continuerebbero a cambiare da soli:
# le statistiche sono buffer, non parametri. Da ripetere dopo model.train().
for m in model.modules():
    if isinstance(m, nn.BatchNorm2d):
        m.eval()

# ...e si sostituisce la testa: dalle 1000 classi ImageNet alle nostre 5
model.fc = nn.Linear(model.fc.in_features, 5)   # nuova, addestrabile

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)
```

La testa si addestra con il consueto {doc}`ciclo di addestramento
</PyTorch/addestramento>`: per ogni mini-batch si calcolano la loss e i
gradienti, e l'ottimizzatore sposta i parametri di un passo proporzionale al
tasso di apprendimento $\eta$ (il *learning rate*, `lr` nel codice). Quando la
testa smette di migliorare, si passa al fine-tuning degli ultimi strati, con un
$\eta$ cento volte più piccolo.

```python
# 3. Si scongela solo l'ultimo blocco della base
for p in model.layer4.parameters():
    p.requires_grad_(True)

# I BatchNorm vanno rimessi in valutazione: il training loop ha chiamato
# model.train(), che li ha riportati tutti in modalità di addestramento.
for m in model.modules():
    if isinstance(m, nn.BatchNorm2d):
        m.eval()

optimizer = optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-5,   # lr basso: cautela
)

addestrabili = sum(p.numel() for p in model.parameters() if p.requires_grad)
totali = sum(p.numel() for p in model.parameters())
print(f"addestrabili {addestrabili} su {totali}")
```

```text
addestrabili 8396293 su 11179077
```

Sbloccare «solo l'ultimo blocco» rende addestrabile una parte della rete più
grande di quanto sembri. La ResNet raggruppa i suoi strati in quattro stadi, da
`layer1` a `layer4`, e sbloccando il solo `layer4`, insieme alla testa,
diventano addestrabili tre quarti dei pesi. A ogni stadio, infatti, i canali
raddoppiano, e i pesi di una convoluzione crescono con il quadrato del numero
di canali: ogni stadio contiene quindi circa quattro volte i pesi del
precedente. Per questo la cautela sul passo è giustificata.

Il passo, inoltre, non deve essere per forza uguale per tutta la rete. Invece
di sbloccare solo l'ultimo stadio si possono sbloccare tutti, dando a
ciascuno un passo più corto di quello dello stadio sopra, in modo che i pesi
degli strati generici, vicini all'ingresso, si spostino appena. Applichiamo la
regola che il metodo ULMFiT ha proposto per un modello di linguaggio
{cite}`howard2018universal`: ogni stadio riceve il passo dello stadio
successivo diviso per $2{,}6$.

```python
# 4. Un passo per stadio, sempre più corto verso l'ingresso
stadi = {"fc": model.fc, "layer4": model.layer4, "layer3": model.layer3,
         "layer2": model.layer2, "layer1": model.layer1}
eta, gruppi = 1e-3, []
for nome, stadio in stadi.items():         # dalla testa verso l'ingresso
    for p in stadio.parameters():
        p.requires_grad_(True)
    gruppi.append({"params": list(stadio.parameters()), "lr": eta})
    print(f"{nome:7s} passo {eta:.2e}")
    eta /= 2.6                              # la regola di ULMFiT
optimizer = optim.Adam(gruppi)
```

```text
fc      passo 1.00e-03
layer4  passo 3.85e-04
layer3  passo 1.48e-04
layer2  passo 5.69e-05
layer1  passo 2.19e-05
```

Si noti che il primo strato convoluzionale, quello che precede `layer1`, resta
bloccato: è lo strato che riceve direttamente i pixel, e i bordi e le macchie
di colore che rileva valgono per qualunque fotografia.

Con poche centinaia di immagini per classe, una rete addestrata da zero sugli
stessi dati resta molto indietro rispetto a questa procedura, perché con così
pochi esempi impara a memoria prima di aver imparato a vedere.

Quanti dati servano a una rete partita da zero per raggiungere una rete
pre-addestrata è una domanda senza una risposta unica. Dipende da quanto le
nostre immagini somigliano a quelle su cui la base è stata addestrata, cioè
dallo stesso fattore che determina l'efficacia del transfer learning. Più il
dominio è lontano da ImageNet, come per le radiografie, le immagini
satellitari o quelle al microscopio, meno c'è da riusare e più c'è da
riaddestrare.

Se si sostituisce `resnet18` con `resnet50`, la struttura del codice non
cambia. Con una famiglia diversa, però, cambiano i nomi delle parti, che vanno
controllati prima di copiare il codice. In `efficientnet_b0`
{cite}`tan2019efficientnet`, ad esempio, la testa si chiama `classifier[1]` e
non `fc`, e gli strati alti stanno dentro `features` anziché in un `layer4`.

Una famiglia come i Vision Transformer, che usa la LayerNorm al posto della
batch normalization, non ha strati `BatchNorm2d`: il ciclo che li rimette in
`eval()` non trova niente da modificare, e non segnala alcun errore. Non è un
problema, perché la LayerNorm calcola le sue medie all'interno di ogni singola
immagine, senza mescolarla con le altre del batch, e non conserva statistiche
correnti che possano scivolare verso il nuovo dominio.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Una rete che classifica immagini lavora a strati: i primi riconoscono bordi e
  macchie di colore, gli ultimi forme e oggetti interi. Alla fine tutto si
  riduce a una lista di numeri, che l'ultimo passaggio trasforma in
  percentuali, una per classe, e la risposta è la classe con la percentuale più
  alta.
- Addestrare da zero una rete di questo tipo richiede troppe foto e troppo
  tempo. Il transfer learning è la scorciatoia: si prende una rete che qualcun
  altro ha già addestrato su milioni di immagini e se ne sostituisce la sola
  testa. Conviene soprattutto quando le foto sono poche.
- Il cuoco che sa già tagliare e soffriggere deve imparare solo la ricetta
  nuova. Allo stesso modo, i primi strati della rete (le tecniche di base)
  valgono per quasi qualunque fotografia, mentre gli ultimi (la ricetta) no, e
  sono quelli da rifare.
- I modi di procedere sono due. Il primo è bloccare tutta la base e addestrare
  solo la testa: è veloce e richiede poche foto, ma per bloccare la base
  bisogna fermare i pesi e dire anche agli strati di *batch normalization* di
  regolare i numeri sul loro appunto e di smettere di aggiornarlo. Il secondo
  è sbloccare anche gli ultimi strati della base e ritoccarli a passi
  piccolissimi: dà risultati migliori, ma richiede più foto e più cautela,
  perché a passi grandi la rete dimentica ciò che sapeva.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Una CNN classifica un'immagine estraendone caratteristiche via via più
  astratte e terminando con una softmax sulle classi.
- Addestrare da zero è spesso proibitivo, perché richiede troppi dati e troppo
  tempo. Il transfer learning riusa una base già addestrata su ImageNet. Il
  vantaggio è massimo con pochi dati; con molti dati e un addestramento
  abbastanza lungo, una rete inizializzata a caso raggiunge la stessa
  accuratezza.
- Nella feature extraction la base è congelata e si addestra solo la testa
  (veloce, pochi dati). Congelare la base richiede di disattivare i gradienti
  *e* di mettere i BatchNorm in `.eval()`, perché le loro statistiche sono
  buffer e in `train()` si sposterebbero comunque verso il nuovo dominio. Nel
  fine-tuning si scongelano gli strati alti con un learning rate piccolo (più
  preciso, ma richiede più dati), lasciando i BatchNorm in `.eval()` quando i
  batch sono piccoli.
```

`````
