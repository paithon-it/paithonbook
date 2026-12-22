---
titolo_ricerca: "Grad-CAM e interpretabilità meccanicistica"
descrizione: "Come si guarda dentro una rete profonda: mappe di salienza,
  Grad-CAM, Integrated Gradients, il ruolo dell'attenzione e il
  reverse-engineering dei circuiti."
---
# Dentro le reti profonde: attribuzione e interpretabilità meccanicistica

Il modello che credeva di riconoscere i lupi, e in realtà riconosceva la neve,
era stato smascherato dalle macchie colorate disegnate da LIME, il metodo delle
{doc}`spiegazioni locali </Interpretabilita/spiegazioni-locali>`. LIME trattava
il modello come una scatola chiusa: gli presentava l'immagine con alcune
porzioni spente e osservava come cambiava la risposta, senza mai guardare
all'interno.

Eppure quel modello si poteva aprire. La parte che prendeva la decisione era
una regressione logistica (la somma pesata, trasformata in una probabilità,
descritta nella {doc}`sezione sui modelli trasparenti
</Interpretabilita/modelli-trasparenti-e-importanza>`), ed era stata addestrata
sulle venti foto. In ingresso riceveva le attivazioni del primo strato di
max-pooling di Inception, una rete per immagini addestrata da altri e usata
così com'era {cite}`ribeiro2016why`. A imparare la scorciatoia («c'è neve →
lupo») era stata dunque la regressione logistica, e non la rete sottostante.

Un modello di questo tipo è derivabile dall'ingresso fino all'uscita, quindi i
metodi basati sulle derivate vi si sarebbero applicati senza difficoltà. LIME
non ne aveva bisogno, perché gli bastano le risposte del modello, e per questo
funziona anche quando il modello non si può aprire.

Quando il modello è a disposizione, e al suo interno c'è una rete neurale di
cui si conoscono tutti i numeri, non serve più interrogarlo dall'esterno: si
può osservare direttamente che cosa vi accade. Alcuni strumenti che guardano
all'interno di un modello sono già stati usati (l'importanza da impurità legge
i tagli di un albero, TreeSHAP ne sfrutta la struttura), ma si applicavano ad
alberi, e un albero si può leggere così com'è.

I modelli trasparenti si spiegano da soli: un modello additivo fornisce un
numero per ogni colonna, e quel numero *è* la spiegazione. Una rete neurale
contiene milioni di numeri intrecciati fra loro, e nessuno di essi, preso
singolarmente, ha un significato riconoscibile. Per questo bisogna porre una
domanda diversa: non più «quanto pesa questa colonna in generale?», ma «quanto
ha contribuito *questo* pezzo dell'ingresso a *questa* risposta?». La quota di
merito assegnata a ciascun pezzo dell'ingresso si chiama **attribuzione**
(*attribution*), e per calcolarla serve uno strumento già usato per un altro
scopo: il gradiente.

## Mappe di salienza: il gradiente come misura di importanza

Consideriamo un solo ingresso di una rete e modifichiamolo di una quantità
piccolissima, lasciando fermi tutti gli altri: di quanto si sposta l'uscita?
Per ciascun ingresso la risposta è una derivata parziale, e l'insieme di queste
derivate, una per ingresso, forma il gradiente dell'uscita rispetto agli
ingressi.

Durante l'addestramento il gradiente si calcola rispetto ai pesi $\theta$ della
rete, e l'uscita che interessa è la perdita: i pesi si spostano nel verso che la
fa diminuire, e il gradiente si ottiene con la
{doc}`backpropagation </RetiNeurali/backpropagation>`. Per l'attribuzione la
stessa backpropagation prosegue fino all'ingresso, tenendo fermi i pesi, e
l'uscita che interessa è il punteggio che la rete assegna alla risposta scelta.
Se, ad esempio, la rete sceglie fra mille risposte possibili, dette classi
(cane, gatto, camion), l'uscita è il punteggio della classe scelta, preso prima
della softmax.

Calcolato rispetto ai pixel, il gradiente forma una mappa delle stesse
dimensioni dell'immagine, che indica quanto ciascun pixel conta per quel
punteggio. Questa mappa si chiama **mappa di salienza** (*saliency map*, il
nome con cui compare nei programmi), perché mette in evidenza ciò che «salta
all'occhio», ed è stata proposta da Simonyan, Vedaldi e Zisserman nel 2014
{cite}`simonyan2014deep`.

`````{tab} Elementare

Quali pixel, se modificati appena, cambierebbero il verdetto della rete? Se
sposti di pochissimo il valore di un pixel del muso, la fiducia della rete in
«cane» cambia parecchio: quel pixel è *importante*. Se tocchi un pixel dello
sfondo non succede niente: quel pixel non conta. La mappa di salienza è questa,
un'immagine in bianco e nero delle stesse dimensioni della foto, che si
illumina dove un piccolo ritocco produrrebbe la differenza più grande.

È come cercare i punti fragili di un castello di carte: dai un colpetto qua e
là e osservi quale fa tremare tutta la struttura. Il difetto più visibile del
metodo è che due pixel vicini, che ai nostri occhi appartengono alla stessa
cosa, possono rispondere in modo molto diverso: uno fa tremare tutto, quello
accanto niente. La mappa è allora piena di puntini sparsi (si dice che è
rumorosa, come una radio mal sintonizzata), e la forma dell'oggetto si
intravede appena.

Il secondo difetto è meno evidente. Il colpetto dice quanto è fragile *questo*
castello, disposto esattamente com'è adesso: se sposti una carta, i punti
fragili cambiano. Allo stesso modo la mappa vale per la foto che hai davanti, e
non per le foto di cani in generale.

`````

`````{tab} Superiore

Sia $S_c(\mathbf{X})$ il punteggio (il logit, prima della softmax) che la rete
assegna alla classe $c$ per l'immagine $\mathbf{X}$. La mappa di salienza è il
modulo del gradiente del punteggio rispetto all'ingresso:

$$
\mathbf{M} = \left| \frac{\partial S_c}{\partial \mathbf{X}} \right|,
$$

calcolato con una sola *backpropagation* che, anziché fermarsi ai pesi,
prosegue fino allo strato d'ingresso. Il metodo si fonda su una
**linearizzazione locale**: nell'intorno del punto $\mathbf{X}$ vale
$S_c(\mathbf{X} + \boldsymbol{\Delta}) \approx S_c(\mathbf{X}) + \sum_{i,j}
\big(\partial S_c/\partial X_{ij}\big)\, \Delta_{ij}$, quindi le componenti del
gradiente di modulo maggiore individuano i pixel la cui piccola variazione
altera di più il punteggio. Per un'immagine a colori si prende in genere il
massimo del modulo sui tre canali RGB.

Il metodo ha due limiti. Il primo è che il gradiente è locale: coglie la
pendenza soltanto nel punto $\mathbf{X}$, mentre le reti profonde sono
tutt'altro che lineari. Il secondo è che il gradiente è rumoroso, perché la
superficie $S_c$ ha derivate che oscillano rapidamente; ne risultano mappe
granulose, e una parte delle tecniche successive nasce per attenuare questo
rumore. La più diretta è *SmoothGrad* di Smilkov e colleghi
{cite}`smilkov2017smoothgrad`, che calcola la media del gradiente su copie
dell'ingresso perturbate con rumore gaussiano,

$$
\hat{\mathbf{M}} = \frac{1}{N}\sum_{s=1}^{N} \frac{\partial S_c}{\partial
\mathbf{X}}\Big|_{\mathbf{X} + \boldsymbol{\varepsilon}_s}, \qquad
\boldsymbol{\varepsilon}_s \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I}),
$$

con $\sigma$ fra il 10 e il 20% dell'escursione dei pixel e $N \approx 50$.
Questa media è la stima Monte Carlo del gradiente di $S_c$ convoluto con una
gaussiana, cioè del gradiente di una versione lisciata della funzione, e
richiede $N$ passate in avanti e all'indietro invece di una. La mappa è infine
il modulo di $\hat{\mathbf{M}}$.

Un'altra variante, che ricomparirà a proposito dei *sanity check*, è **gradient
$\odot$ input** (il gradiente per ingresso), $\mathbf{X} \odot \partial
S_c/\partial\mathbf{X}$. Per un modello lineare restituisce esattamente il
contributo $w_i x_i$ di ciascun ingresso (e, senza bias, i contributi sommano
all'uscita). In generale equivale ai gradienti integrati (il metodo che integra
il gradiente lungo un cammino da una baseline all'ingresso) con baseline nulla
e un solo passo di integrazione, valutato nel punto d'arrivo.

`````

## Grad-CAM: dove guarda la rete

La mappa di salienza lavora sui singoli pixel, e il risultato è rumoroso.
Un'alternativa più stabile rinuncia alla risoluzione fine e pone una domanda
più grossolana, ma a cui si risponde in modo più robusto: in quale *regione*
dell'immagine la rete ha trovato le prove a sostegno della sua decisione? È
l'idea di **Grad-CAM** (*Gradient-weighted Class Activation Mapping*), proposta
da Selvaraju e colleghi nel 2017 {cite}`selvaraju2017grad`.

`````{tab} Elementare

Quando un'immagine attraversa una rete, ogni strato produce dei numeri, che
sono come una fotografia di ciò che la rete «ha in mente» in quel punto del
percorso. Questi numeri si chiamano **attivazioni** dello strato.

Nella {doc}`sezione su classificazione e transfer learning
</VisioneArtificiale/classificazione-transfer>` si è visto che, in una rete per
immagini, le attivazioni cambiano natura salendo da uno strato all'altro: negli
strati bassi rispondono a bordi, angoli e macchie di colore, in quelli più alti
a forme via via più complesse, come la trama di un pelo, un occhio, un muso.
Questi strati si dicono convoluzionali, e l'ultimo contiene centinaia di mappe
di attivazione, una per ciascuna forma ricorrente che la rete ha imparato a
riconoscere. Ogni mappa è accesa nei punti dell'immagine in cui la sua forma
compare, ed è quindi come un faretto puntato su una parte della foto.

Il gradiente si può calcolare anche rispetto a questi faretti, oltre che
rispetto ai pixel. La domanda diventa allora: «se questo faretto si accendesse
un po’ di più, di quanto salirebbe la fiducia nella risposta?». Grad-CAM pone
la domanda per ogni faretto in ogni punto della foto, e fa la media delle
risposte su tutti i punti, anche su quelli in cui il faretto è spento; poi
somma i faretti, dopo aver moltiplicato la luce di ciascuno per il numero così
ottenuto. Se stai spiegando la risposta «cane», i faretti puntati sul muso e
sulle orecchie pesano molto, quelli sull'erba pesano quasi zero. Sovrapposta
alla foto, la somma forma una macchia calda (una *heatmap*) che indica *dove*
si trova ciò che ha spinto la rete a rispondere «cane». Dove i faretti spingono
verso una risposta diversa la macchia resta fredda: la mappa conserva le prove
a favore e scarta quelle contro.

La mappa è grossolana, perché la sua risoluzione è quella dell'ultimo strato e
non quella dei pixel, ma è pulita, ed è utile per la diagnosi: in un modello
che avesse imparato a guardare lo sfondo, la macchia calda dovrebbe cadere
sullo sfondo. Il rilevatore di lupi, però, fu smascherato con LIME: che
Grad-CAM avrebbe illuminato la neve è una previsione, non un risultato.

`````

`````{tab} Superiore

Sia $\mathbf{A}^k \in \mathbb{R}^{u \times v}$ la $k$-esima *feature map*
dell'ultimo strato convoluzionale e $S_c$ il punteggio della classe $c$.
Grad-CAM procede in due passi. Nel primo calcola un peso per ogni mappa, come
media spaziale del gradiente del punteggio della classe rispetto a quella
mappa:

$$
\alpha_k^c = \frac{1}{Z} \sum_{i}\sum_{j}
   \frac{\partial S_c}{\partial A^k_{ij}},
$$

dove $A^k_{ij}$ è il valore della mappa nella posizione $(i,j)$ e $Z = u\,v$ è
il numero di posizioni (si tratta di un *global average pooling* del
gradiente). Nel secondo passo combina le mappe con questi pesi e conserva solo
le posizioni in cui la somma è positiva:

$$
\mathbf{L}^c_{\text{Grad-CAM}} =
   \mathrm{ReLU}\!\left( \sum_k \alpha_k^c\, \mathbf{A}^k \right).
$$

Il peso $\alpha_k^c$ misura quanto la mappa $k$ conta per la classe $c$; la
$\mathrm{ReLU}$ scarta le regioni che *abbassano* il punteggio e conserva solo
quelle che lo sostengono. La heatmap $\mathbf{L}^c$ ha la bassa risoluzione
dello strato convoluzionale ($7\times 7$ in una ResNet su input $224\times
224$), e per sovrapporla all'immagine bisogna sovracampionarla alle dimensioni
di quest'ultima. A differenza della mappa di salienza, Grad-CAM non risale fino
ai pixel: guadagna in stabilità rispetto al rumore ciò che perde in dettaglio
spaziale, e di solito mette in evidenza la regione dell'oggetto che sostiene la
classe. La mappa però localizza l'evidenza e non prova che la rete la usi
davvero; i *sanity check* di Adebayo e colleghi ne verificano la
sensibilità al modello.

`````

## Uno sketch di Grad-CAM in PyTorch

Su una rete vera Grad-CAM si realizza collegando all'ultimo stadio
convoluzionale due *hook*, funzioni che PyTorch chiama automaticamente quando
il calcolo passa da quel punto: il primo cattura le attivazioni durante il
passaggio in avanti, il secondo i gradienti durante quello all'indietro. In una
ResNet il punto giusto è l’uscita dell'ultimo blocco di `layer4`, dopo la somma
residuale. È lì che si collegano le implementazioni di riferimento, perché
fermarsi a una convoluzione interna al blocco trascurerebbe il contributo della
connessione residuale. Ecco lo scheletro del metodo su una ResNet-18
di `torchvision`.

```python
import torch
import torch.nn.functional as F
from torchvision import models

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval()
target = model.layer4[-1]                # ultimo blocco: uscita post-residuo

att, grad = {}, {}
target.register_forward_hook(lambda m, i, o: att.__setitem__("v", o.detach()))
target.register_full_backward_hook(
    lambda m, gi, go: grad.__setitem__("v", go[0].detach())
)

x = torch.randn(1, 3, 224, 224)          # al posto di una foto pre-processata
logit = model(x)                          # (1, 1000)
classe = logit.argmax(dim=1)              # classe predetta
model.zero_grad()
logit[0, classe].backward()               # gradiente della sola classe scelta

A = att["v"]                              # attivazioni  (1, C, h, w)
dY = grad["v"]                            # gradienti    (1, C, h, w)
alpha = dY.mean(dim=(2, 3), keepdim=True)  # peso per canale (global avg pool)
heatmap = F.relu((alpha * A).sum(dim=1))   # (1, h, w), solo le somme positive
heatmap = heatmap / (heatmap.max() + 1e-8) # normalizzata in [0, 1]
# heatmap va poi sovracampionata a 224x224 e sovrapposta all'immagine

print("attivazioni:", tuple(A.shape))
print("gradienti  :", tuple(dY.shape))
print("heatmap    :", tuple(heatmap.shape))
```

```text
attivazioni: (1, 512, 7, 7)
gradienti  : (1, 512, 7, 7)
heatmap    : (1, 7, 7)
```

L'uscita riporta le dimensioni attese: 512 mappe di attivazione di $7 \times 7$
posizioni ciascuna, altrettanti gradienti e una sola heatmap $7 \times 7$ che
le riassume. La dimensione $7 \times 7$ è la risoluzione a cui la rete arriva
dopo aver ridotto più volte l'immagine di partenza, che era di $224 \times 224$
pixel. Per questo una heatmap Grad-CAM è necessariamente grossolana, e per
sovrapporla alla foto bisogna ingrandirla.

La parte essenziale del calcolo sta nelle ultime tre righe. `alpha` è il peso
di ciascuna delle 512 mappe, cioè il suo gradiente mediato su tutte le
posizioni. La riga successiva somma le mappe con questi pesi e, con `relu`,
azzera le posizioni in cui la somma è negativa, conservando solo le zone che
*sostengono* la risposta. L'ultima riga riporta i valori fra $0$ e $1$ per
poterli disegnare; il $10^{-8}$ evita una divisione per zero nel caso, raro ma
possibile su una classe non predetta, in cui `relu` azzeri l'intera mappa.

Nell'esempio l'immagine è rumore generato a caso (`torch.randn`): basta per
controllare le dimensioni dei tensori, ma non produce una mappa significativa.
Su una vera foto di cane ci si aspetta che la macchia calda cada sul muso e, in
un modello che avesse imparato la scorciatoia della neve, sulla neve. È l'uso
diagnostico per cui il metodo è pensato, e su una foto vera va verificato, non
dato per scontato.

## Non un punto solo, ma tutto il cammino: gli Integrated Gradients

Sia la mappa di salienza sia Grad-CAM misurano il gradiente in un solo punto,
l'immagine così com'è, e qui si nasconde un problema.

All'interno di una rete ci sono funzioni che, oltre un certo punto, smettono di
reagire: crescono rapidamente finché il valore che ricevono è piccolo, poi si
appiattiscono, perché il valore che restituiscono ha un massimo che non può
superare. È il comportamento della
{doc}`sigmoide </RetiNeurali/funzioni-attivazione>`, la curva a esse ripida al
centro e piatta alle due estremità, e di un neurone che si trova sul tratto
piatto si dice che è **saturo**. Sul
tratto piatto il gradiente è quasi zero: modificare l'ingresso non cambia più
nulla, perché la rete è già convinta della sua risposta. Il gradiente dichiara
allora «questo pixel non conta» proprio quando quel pixel è la ragione per cui
la rete è così sicura.

Nel 2017 Sundararajan, Taly e Yan hanno affrontato la questione in un modo
insolito {cite}`sundararajan2017axiomatic`. Il loro metodo si chiama
**gradienti integrati** (*Integrated Gradients*), dove integrare vuol dire
raccogliere il gradiente lungo un intero cammino invece che in un solo punto.
Gli autori non hanno inventato un metodo per poi controllare se produceva mappe
convincenti: hanno prima enunciato due **assiomi**, due proprietà che una buona
spiegazione *deve* avere, e poi hanno cercato un metodo che le rispettasse
entrambe.

Per enunciare gli assiomi serve un ingresso «vuoto» da cui partire, che per
un'immagine è tipicamente un rettangolo tutto nero. Rappresenta il caso in cui
il modello non ha davanti niente, e si chiama **baseline** («linea di
partenza»). La baseline non va confusa con la risposta base delle spiegazioni
locali: la risposta base è *quanto risponde* il modello quando non sa niente,
mentre la baseline è l’*ingresso* che gli si presenta perché non sappia niente.

Il primo assioma è la **sensibilità** (*sensitivity*), e va enunciato insieme
alla sua condizione, perché senza di essa sarebbe falso. Consideriamo un
ingresso e una baseline che differiscono per un solo pixel. Se il modello
risponde in modo diverso ai due, quel pixel deve ricevere una quota di merito
diversa da zero: dell'unica differenza fra i due casi non si può dire che «non
conta niente».

Il secondo assioma è l’**invarianza all'implementazione** (*implementation
invariance*): due reti costruite in modo diverso, ma che calcolano la stessa
funzione, devono ricevere le stesse attribuzioni. La spiegazione deve
riguardare *che cosa* la rete calcola, non *come* è scritta, ed è questo
assioma a distinguere i gradienti integrati dai metodi che ripartiscono il
risultato all'indietro, strato per strato.

Il gradiente misurato soltanto nel punto d'arrivo può violare il primo assioma
quando la rete è satura, perché può annullarsi anche se quel pixel è l'unica
differenza fra l'immagine e la baseline.

`````{tab} Elementare

Invece di misurare la pendenza solo nel punto d'arrivo, percorri tutta la
strada che va dalla baseline, l'immagine tutta nera, fino all'immagine vera,
mescolando le due a poco a poco. Dividi la strada in tappe uguali, mettiamo
otto, così che ogni tappa ne copra un ottavo. Per un certo pixel, a ogni tappa
ti chiedi di quanto cambierebbe la fiducia della rete se lo modificassi appena,
e alla fine fai la media delle otto risposte. In questo modo, anche se
all'arrivo la rete è satura e non reagisce più, hai registrato la sua reazione
lungo tutta la salita, quando reagiva ancora con forza.

Manca però un ultimo passo, perché la media dice quanto la rete reagisce
a *un ritocco* di quel pixel, mentre a te serve sapere quanto il pixel ha
contato in tutto il suo percorso, dal nero fino al suo valore vero. Per questo
moltiplichi la media per la strada che il pixel ha percorso, cioè per la
distanza fra il suo valore vero e il nero. Un pixel passato dal nero al bianco
pieno ha percorso tutta la strada, e la sua media conta per intero; un pixel
rimasto quasi nero ne ha percorsa pochissima, e la sua media conta quasi niente.

Fare la media delle otto pendenze e moltiplicarla per tutta la strada dà lo
stesso risultato che sommare otto contributi, ciascuno dei quali è la pendenza
di una tappa moltiplicata per il tratto di strada che la tappa copre.

Il metodo ha poi una proprietà che lo distingue: se le tappe sono abbastanza
fitte, sommando le attribuzioni di tutti i pixel si ottiene *quanto* la fiducia
della rete è cambiata fra l'immagine nera e quella vera. Con otto tappe la
somma si avvicina a quel valore, con più tappe si avvicina ancora di più, e con
infinite tappe lo raggiungerebbe. Questa proprietà si chiama **completezza**
(*completeness*). È come dividere il conto di una cena fra i commensali in modo
che la somma delle quote dia, al centesimo, il totale dello scontrino.

L'analogia della cena suggerisce però subito una domanda: le quote tornano, ma
a partire da dove? Il punto di partenza, l'immagine nera, non è imposto dalla
natura del problema: è una scelta, e cambiando la scelta cambiano le risposte.
Di ciò che è nero anche nella foto vera non si può misurare alcun contributo,
perché fra la partenza e l'arrivo non è cambiato. Se a determinare la risposta
fosse una zona buia della foto (un'ombra, il cielo notturno, il nero di una
radiografia), il metodo le assegnerebbe zero, e la somma tornerebbe lo stesso.
[Che la somma torni non prova che si sia partiti dal punto giusto]{.pt-matita}.

`````

`````{tab} Superiore

Siano $\mathbf{x}'$ la baseline, il punto di riferimento «neutro» rispetto a
cui si misura il contributo (per un'immagine, tipicamente il nero, $\mathbf{x}'
= 0$), e $\mathbf{x}$ l'ingresso da spiegare. In forma precisa, l'assioma di
sensibilità richiede che, se $\mathbf{x}$ e $\mathbf{x}'$ differiscono in una
sola componente e $f(\mathbf{x}) \neq f(\mathbf{x}')$, quella componente riceva
un'attribuzione non nulla. È proprio ciò che il gradiente valutato nel solo
punto $\mathbf{x}$ non garantisce: in regime di saturazione il gradiente può
annullarsi anche quando quella componente è la ragione dell'uscita.

Il metodo dei gradienti integrati calcola l'integrale del gradiente lungo il
segmento rettilineo che va da $\mathbf{x}'$ a $\mathbf{x}$:

$$
\mathrm{IG}_i(\mathbf{x}) = (x_i - x'_i)\,
   \int_0^1 \frac{\partial
     f\big(\mathbf{x}' + \alpha\,(\mathbf{x} - \mathbf{x}')\big)}{\partial x_i}\,
   \mathrm{d}\alpha,
$$

dove $f$ è l'uscita della rete per la classe d'interesse, $\alpha \in [0,1]$
parametrizza il cammino e $\mathrm{IG}_i$ è l'attribuzione della $i$-esima
componente dell'ingresso. In pratica l'integrale si approssima con una somma di
Riemann su $m$ passi. Integrando lungo tutto il cammino, il metodo raccoglie
anche i gradienti *prima* della saturazione, dove il segnale è ancora presente,
e supera così la cecità del gradiente locale.

La proprietà più importante è la completezza. Se $f$ è lipschitziana, come lo è
una rete con ReLU, ed è differenziabile in quasi tutti i punti del cammino
(cioè se il cammino non corre lungo una piega), le attribuzioni sommano
esattamente alla differenza fra l'uscita sull'ingresso e quella sulla baseline,

$$
\sum_i \mathrm{IG}_i(\mathbf{x}) = f(\mathbf{x}) - f(\mathbf{x}').
$$

La completezza implica la sensibilità, e dà alle attribuzioni un significato
preciso: ciascuna è la *quota* di quella variazione di punteggio imputabile
alla componente corrispondente.

Il metodo ha però un limite, ed è facile leggerlo come se promettesse più di
quanto garantisce: [la completezza vale per qualunque baseline]{.pt-matita}. Gli
assiomi vincolano il modo in cui si ripartisce la variazione
$f(\mathbf{x}) - f(\mathbf{x}')$, non il punto da cui la variazione parte, e la
scelta di $\mathbf{x}'$ resta il principale grado di libertà del metodo.

Ne seguono due conseguenze concrete. La prima è che il fattore $(x_i - x'_i)$
davanti all'integrale annulla per costruzione l'attribuzione di ogni componente
che coincide con la baseline: con la baseline nera ogni pixel nero riceve
esattamente zero, per definizione e non per effetto di una misura, mentre in
una radiografia o in una foto notturna il nero non è affatto assenza di
informazione. La seconda è che, cambiando baseline, le attribuzioni cambiano di
grandezza e perfino di segno, mentre la loro somma continua a coincidere con la
variazione dell'uscita. Si consideri la funzione giocattolo $f(\mathbf{x}) =
\tanh(\mathbf{w}^\top \mathbf{x})$ con $\mathbf{w} = (2,-1)$ e $\mathbf{x} =
(2,1)$. Spostando la baseline da $(0,0)$ a $(2,0)$, l'attribuzione della
componente con il peso maggiore passa da $1{,}327$ a esattamente $0$; con la
baseline $(-1,2)$, la seconda componente prende segno positivo invece che
negativo. In tutti e tre i casi la completezza è verificata al quarto decimale.

Gli autori osservano che per la maggior parte delle reti si può scegliere una
baseline con punteggio quasi nullo (per le immagini, il nero); in tal caso le
attribuzioni si possono leggere come una ripartizione dell'uscita fra gli
ingressi, senza dover tenere conto della baseline. Consigliano inoltre di
controllare la somma di Riemann: le attribuzioni devono sommare
approssimativamente a $f(\mathbf{x}) - f(\mathbf{x}')$, e se non lo fanno si
aumenta $m$ (nei loro esperimenti bastano da 20 a 300 passi per restare entro
il 5%). Le alternative d'uso comune (rumore gaussiano, immagine sfocata, media
del dataset, media su più baseline) producono attribuzioni diverse, e nessun
assioma stabilisce quale sia preferibile {cite}`sturmfels2020baselines`.

`````

Il metodo si capisce osservandolo lungo tutto il cammino, perché il punto
d'arrivo, da solo, è quello in cui il gradiente non dice niente. La
{numref}`fig-gradienti-integrati` mostra il cammino percorso a passi.

```{figure} ../figures/gradienti-integrati.svg
:name: fig-gradienti-integrati
:alt: "A sinistra la curva dell'uscita della rete lungo il segmento che va dalla baseline all'ingresso: parte ripida e si appiattisce. Un pallino la percorre a passi, e a ogni passo un segmento mostra la pendenza in quel punto, che all'inizio è grande e alla fine quasi nulla. A destra una barra accumula la somma delle pendenze e si ferma sulla riga che segna la differenza fra l'uscita sull'ingresso e quella sulla baseline."
:width: 92%

Il cammino dall'immagine neutra a quella vera, percorso in otto tappe. A
sinistra, la fiducia della rete lungo il cammino e, a ogni tappa, un trattino
che mostra la pendenza della curva in quel punto: grande all'inizio, quasi
nulla alla fine. A destra, la somma che si accumula tappa dopo tappa e la riga
tratteggiata che segna il valore a cui deve arrivare. La curva del disegno è
quella di un neurone che satura, con la stessa forma della metà superiore della
sigmoide, e i numeri sono calcolati su di essa.
```

Dalla {numref}`fig-gradienti-integrati` emergono due cose che il solo calcolo
non fa vedere.

La prima è l'effetto della saturazione. Sulla curva della figura la pendenza
(di quanto salirebbe la fiducia della rete aumentando di poco l'ingresso) vale
$3{,}76$ alla prima delle otto tappe e $0{,}0088$ all'ultima, oltre
quattrocento volte di meno, e nel punto d'arrivo scende ancora. Un
metodo che guardi solo l'arrivo lavora su un numero così piccolo, e dichiara
che «non conta niente» un pixel che è l'intera spiegazione.

La seconda è che la barra di destra si ferma sulla riga, e qui bisogna
distinguere due fatti. Che la riga sia il valore giusto lo garantisce un
teorema, la completezza: se si misura la pendenza in *ogni* punto del cammino,
la somma è esattamente uguale alla variazione di fiducia fra la partenza e
l'arrivo, purché la pendenza della curva resti limitata. Che a quel valore
arrivi una somma di sole otto tappe, invece, non lo garantisce nulla.

Lungo ogni tappa la pendenza diminuisce, e bisogna decidere in quale punto
della tappa misurarla. Nel disegno la si misura a metà, e il totale,
$0{,}999356$, si discosta dal valore vero, $0{,}999329$, di appena
$0{,}000027$. Misurandola all'inizio di ogni tappa, dove la salita è più
ripida, la si sopravvaluterebbe ogni volta, e il totale sarebbe $1{,}248939$,
un quarto in più del dovuto.

## Integrated Gradients coi numeri: un esempio eseguibile

La verifica della completezza si può ripetere su un esempio eseguibile. La
funzione usata non è quella della figura: ha due variabili invece di una, così
da produrre due attribuzioni da confrontare, ed è costruita in modo da
saturare. Si tratta di un singolo neurone, $f(\mathbf{x}) =
\tanh(\mathbf{w}^\top \mathbf{x})$ con $\mathbf{w} = (2, -1)$, che calcola la
somma pesata dei due ingressi e la passa alla tangente iperbolica $\tanh$, una
curva a esse come la sigmoide, ma con valori che vanno da $-1$ a $1$.

Nel punto $\mathbf{x} = (2, 1)$ la somma pesata vale $2 \cdot 2 - 1 \cdot 1 =
3$ e $\tanh 3 \approx 0{,}995$: il neurone si trova sul tratto piatto, e il
gradiente, che per la regola della catena è $(1 - \tanh^2 3)\,\mathbf{w}$, è
quasi nullo. Il gradiente calcolato in quel solo punto indicherebbe che nessuno
dei due ingressi conta; i gradienti integrati, partendo dalla baseline con
tutte le componenti a zero, recuperano l'intero contributo. Il programma ripete
infine il calcolo con due baseline diverse.

```python
import numpy as np

# funzione giocattolo che satura: f(x) = tanh(w . x)
w = np.array([2.0, -1.0])

def f(x):
    return np.tanh(w @ x)

def grad_f(x):
    z = w @ x
    return (1.0 - np.tanh(z) ** 2) * w   # regola della catena

x = np.array([2.0, 1.0])     # input da spiegare
baseline = np.zeros(2)        # baseline neutra (lo "zero")

# gradiente grezzo nel solo punto x: saturo, quasi nullo -> saliency cieca
print("gradiente in x :", np.round(grad_f(x), 4))

# Integrated Gradients: media dei gradienti lungo il cammino baseline -> x
m = 200
alphas = (np.arange(1, m + 1) - 0.5) / m   # punti medi delle m tappe
def integrati(base):
    medio = np.mean([grad_f(base + a * (x - base)) for a in alphas], axis=0)
    return (x - base) * medio

ig = integrati(baseline)
print("attribuzioni IG:", np.round(ig, 4))

# assioma di completezza: la somma delle attribuzioni = f(x) - f(baseline)
print("somma IG       :", round(ig.sum(), 4))
print("f(x) - f(base) :", round(f(x) - f(baseline), 4))

# la baseline è un grado di libertà: stessa f, stesso x, altre due baseline
for base in ([2.0, 0.0], [-1.0, 2.0]):
    base = np.array(base)
    ig_b = integrati(base)
    print(f"baseline {base}: IG {np.round(ig_b, 4)}, somma {ig_b.sum():.4f},",
          f"f(x) - f(base) {f(x) - f(base):.4f}")
```

```text
gradiente in x : [ 0.0197 -0.0099]
attribuzioni IG: [ 1.3267 -0.3317]
somma IG       : 0.9951
f(x) - f(base) : 0.9951
baseline [2. 0.]: IG [ 0.     -0.0043], somma -0.0043, f(x) - f(base) -0.0043
baseline [-1.  2.]: IG [1.7095 0.2849], somma 1.9944, f(x) - f(base) 1.9944
```

Il gradiente nel punto d'arrivo è $(0{,}0197,\, -0{,}0099)$, un valore
minuscolo, come ci si aspetta da un neurone saturo. Le attribuzioni integrate,
al contrario, valgono $(1{,}3267,\, -0{,}3317)$, e la loro somma, $0{,}9951$,
coincide al quarto decimale con $f(\mathbf{x}) - f(\mathbf{0}) = 0{,}9951$: la
completezza è verificata. Anche i segni sono quelli attesi, perché la prima
variabile ($w_1 = 2 > 0$) spinge il punteggio verso l'alto e la seconda ($w_2 =
-1 < 0$) lo spinge verso il basso. Le altre due baseline mostrano il grado di
libertà del metodo. Partendo da $(2, 0)$, la prima variabile, che non cambia
fra partenza e arrivo, riceve esattamente zero; partendo da $(-1, 2)$, la
seconda riceve un'attribuzione positiva. In tutti e tre i casi la somma
coincide con la variazione dell'uscita.

Un secondo programma ricalcola i numeri della {numref}`fig-gradienti-integrati`
sulla curva $\tanh(4a)$ del disegno: la somma delle otto tappe, misurando la
pendenza a metà di ciascuna e poi al suo inizio, e la pendenza alla prima e
all'ultima tappa.

```python
import numpy as np

# la curva della figura: tanh(4a) fra a = 0 e a = 1, percorsa in otto tappe
pendenza = lambda a: 4 * (1 - np.tanh(4 * a) ** 2)
tappe, lungo = 8, 1 / 8
vero = np.tanh(4.0)
for nome, punti in [("a metà tappa", (np.arange(tappe) + 0.5) * lungo),
                    ("a inizio tappa", np.arange(tappe) * lungo)]:
    somma = sum(pendenza(a) * lungo for a in punti)
    print(f"{nome:14}: somma {somma:.6f}, vero {vero:.6f}, "
          f"scarto {somma - vero:.6f} ({(somma - vero) / vero:.2%})")
prima, ultima = pendenza(0.5 * lungo), pendenza(7.5 * lungo)
print(f"pendenza alla prima tappa {prima:.2f}, all'ultima {ultima:.4f}, "
      f"rapporto {prima / ultima:.0f}")
```

```text
a metà tappa  : somma 0.999356, vero 0.999329, scarto 0.000027 (0.00%)
a inizio tappa: somma 1.248939, vero 0.999329, scarto 0.249610 (24.98%)
pendenza alla prima tappa 3.76, all'ultima 0.0088, rapporto 425
```

## Tre famiglie sullo stesso neurone: gradiente, propagazione, perturbazione

Osservate da vicino, le mappe di attribuzione rispondono a domande diverse, e
secondo la domanda si dividono in tre famiglie. I metodi **a gradiente** (la
mappa di salienza, i gradienti integrati e il *gradiente per ingresso*, cioè la
pendenza moltiplicata per il valore della variabile) chiedono di quanto
cambierebbe l’uscita spostando di poco l’ingresso, oppure sommano questa
pendenza lungo un cammino. I metodi **a propagazione** (LRP, DeepLIFT) prendono
l’uscita e la ridistribuiscono all’indietro, strato per strato, con una regola
pensata per conservarne il totale a ogni strato (per DeepLIFT, il totale della
differenza dalla baseline). I metodi **a perturbazione** (l’occlusione) tolgono
un pezzo dell’ingresso e misurano di quanto cambia l’uscita. Per mostrare in
che cosa differiscono i loro risultati basta il neurone saturo dell’esempio
eseguibile, $f(\mathbf{x}) = \tanh(\mathbf{w}^\top\mathbf{x})$ in $\mathbf{x} =
(2, 1)$.

`````{tab} Elementare

Una squadra vince 5 a 0, e vuoi sapere a chi si deve la vittoria. Le domande
che puoi porre sono tre, e danno risposte diverse.

La prima domanda è che cosa sarebbe cambiato se un giocatore avesse corso
appena un po’ di più. Sul 5 a 0, niente: la partita è già vinta, e un piccolo
cambiamento non sposta il risultato. È la domanda del gradiente, che davanti a
un risultato già saturo risponde che nessuno ha contato.

La seconda domanda è che cosa succede se togli un giocatore alla volta e
rigiochi la partita. Supponi che in squadra, oltre al centravanti, ci sia un
difensore che ogni tanto sbaglia e regala la palla agli avversari. Finché il
centravanti tiene il gioco nell'altra metà del campo, quegli errori non costano
gol. Se lo togli, segnano soltanto gli avversari, grazie agli errori del
difensore: la squadra perde, e fa peggio di una squadra vuota, che almeno
pareggerebbe zero a zero. Misurato in questo modo, il merito del centravanti è
più grande dell'intera vittoria. Se togli il difensore, invece, la squadra
vince 5 a 0 lo stesso, perché la vittoria era già piena e non può crescere
oltre: nel risultato i suoi errori non si vedevano nemmeno prima, e il suo
demerito scompare dal conteggio. È l’occlusione: dice qualcosa di vero su
ciascun giocatore, ma la somma dei meriti non fa la vittoria.

La terza domanda parte dal risultato e lo divide all’indietro. Il 5 a 0 si
ripartisce fra le azioni, e il merito di ogni azione fra i giocatori che hanno
toccato palla, in proporzione al contributo di ciascuno: chi ha spinto verso la
porta guadagna merito, chi ha regalato la palla agli avversari ne perde. In
questo caso i conti tornano per costruzione, perché si divide la vittoria senza
rigiocare niente: la somma dei meriti è la differenza fra la partita giocata e
una partita a squadra vuota. È la propagazione, che ha due varianti, LRP e
DeepLIFT. Anche i gradienti integrati danno la stessa somma: invece di dividere
il risultato, accompagnano la squadra da vuota a completa e sommano i piccoli
cambiamenti lungo il percorso.

Su una partita sola, chi divide il risultato all’indietro e chi accompagna la
squadra da vuota a completa arrivano agli stessi meriti. Quando il risultato
passa per più fasi, un girone che decide chi va in finale e poi la finale, i
due conteggi possono dare meriti diversi, anche se entrambi sommano alla stessa
vittoria. Chi divide all’indietro guarda come è organizzata la squadra, mentre
chi la accompagna da vuota a completa guarda soltanto i risultati. Per questo
due squadre organizzate in modo diverso, ma che vincono sempre allo stesso
modo, ricevono gli stessi meriti dai gradienti integrati, e possono ricevere
meriti diversi dalla propagazione.

Le tre risposte non si contraddicono, perché rispondono a domande diverse: il
gradiente parla dei piccoli ritocchi, l’occlusione dell’assenza di un
giocatore, la propagazione del modo di ripartire il risultato rispetto alla
squadra vuota. E anche la squadra vuota, il punto di partenza, è una scelta: se
la si cambia, cambiano i meriti.

`````

`````{tab} Superiore

Siano $f: \mathbb{R}^d \to \mathbb{R}$ il punteggio e $\bar{\mathbf{x}}$ una
baseline (la $\mathbf{x}'$ dei gradienti integrati). **Gradiente per
ingresso**: $a_i = x_i\,\partial f/\partial x_i$. **Occlusione**
{cite}`zeiler2014visualizing`: $a_i = f(\mathbf{x}) - f(\mathbf{x}_{[i
\leftarrow \bar{x}_i]})$, dove sulle immagini si sostituisce un riquadro di
pixel invece di una singola componente. L'occlusione è agnostica rispetto al
modello, richiede una passata in avanti per ogni riquadro e non gode della
completezza, perché in presenza di interazioni $\sum_i a_i \neq f(\mathbf{x}) -
f(\bar{\mathbf{x}})$.

**LRP** {cite}`bach2015pixel` ridistribuisce il punteggio dall’uscita
all’ingresso con regole locali. Nella regola $\varepsilon$, per uno strato con
pre-attivazioni $z_j = \sum_i x_i w_{ij}$, la rilevanza si propaga secondo $R_i
= \sum_j \frac{x_i w_{ij}}{z_j + \varepsilon\,\mathrm{sign}(z_j)}\,R_j$, e
senza bias, con $\varepsilon \to 0$, la somma delle rilevanze si conserva da
uno strato all'altro. La rilevanza $R_i$ di un ingresso è la sua attribuzione
$a_i$.

**DeepLIFT** {cite}`shrikumar2017learning` confronta ogni attivazione con la
sua attivazione di riferimento (quella prodotta dalla baseline). Nella regola
*Rescale* sostituisce la derivata di ogni non-linearità con il rapporto
incrementale $\big(f(z) - f(\bar z)\big)/(z - \bar z)$, quindi su un neurone
solo $a_i = w_i (x_i - \bar{x}_i)\,\big(f(z) - f(\bar z)\big)/(z - \bar z)$. In
una rete a strati senza interazioni moltiplicative vale per costruzione $\sum_i
a_i = f(\mathbf{x}) - f(\bar{\mathbf{x}})$; Ancona e colleghi mostrano però che
questa uguaglianza cade dove due ingressi si moltiplicano (i cancelli di una
LSTM).

Le famiglie non sono indipendenti fra loro. Ancona e colleghi
{cite}`ancona2018towards` dimostrano che la regola $\varepsilon$ di LRP
coincide con il gradiente per ingresso se le non-linearità sono tutte ReLU, e
con DeepLIFT a baseline zero se la rete non ha bias additivi e le non-linearità
soddisfano $f(0) = 0$ (ReLU, $\tanh$); dimostrano inoltre che nel caso lineare
tutti questi metodi coincidono. Su un neurone solo, $f(\mathbf{x}) = \tanh(z)$
con $z = \mathbf{w}^\top\mathbf{x}$ e baseline nulla, i metodi a propagazione
coincidono anche con i gradienti integrati {cite}`sundararajan2017axiomatic`.
Tutti e tre danno infatti $a_i = \frac{w_i x_i}{z}\tanh(z)$, perché $\int_0^1
\tanh'(\alpha z)\,d\alpha = \tanh(z)/z$ è proprio il rapporto incrementale di
DeepLIFT. Il gradiente per ingresso vale invece $w_i x_i \tanh'(z)$, che in
saturazione tende a zero.

Su più strati, in generale, i gradienti integrati si separano da LRP e
DeepLIFT, e a separarli è il secondo assioma, l'invarianza all'implementazione.
I gradienti integrati sono composti di gradienti, che la rispettano per la
regola della catena; gli altri due metodi sostituiscono le derivate con
rapporti incrementali calcolati strato per strato, e possono quindi assegnare
attribuzioni diverse a due reti funzionalmente equivalenti ma costruite in modo
diverso (il controesempio è nell'appendice B di
{cite}`sundararajan2017axiomatic`).

Quanto al costo, il gradiente richiede una passata all’indietro, LRP e DeepLIFT
una passata all’indietro con le regole modificate, i gradienti integrati $m$
passate lungo il cammino e l’occlusione una passata in avanti per ogni riquadro.
L’occlusione di una variabile alla volta misura il contributo marginale di $i$
rispetto alla coalizione di tutte le altre variabili, mentre i valori di
Shapley della {doc}`sezione su SHAP </Interpretabilita/spiegazioni-locali>`
fanno la media su tutte le coalizioni. Infine, ogni metodo ha una baseline,
anche quando non la dichiara: il gradiente per ingresso è il termine del primo
ordine dello sviluppo di Taylor di $f$ attorno a $\mathbf{x}$, valutato
nell’ingresso nullo, $f(\mathbf{x}) - f(\mathbf{0}) \approx \sum_i
x_i\,\partial f/\partial x_i$. Tutti i metodi ereditano quindi l’arbitrarietà
della baseline: la scelta di $\bar{\mathbf{x}}$ (nero, grigio, rumore,
un’immagine sfocata) cambia le attribuzioni.

`````

Il programma riprende il neurone dell’esempio eseguibile e calcola le
attribuzioni delle tre famiglie, affiancando alla somma di ciascuna la
differenza $f(\mathbf{x}) - f(\mathbf{0})$ che i metodi completi devono
restituire.

```python
import numpy as np

w = np.array([2.0, -1.0])
x = np.array([2.0, 1.0])
f = lambda v: np.tanh(w @ v)
z, zi = w @ x, w * x                    # la somma pesata e i suoi due pezzi
delta = f(x) - f(np.zeros(2))           # quanto l'uscita si allontana dalla baseline

grad_per_ingresso = x * (1 - np.tanh(z) ** 2) * w
occlusione = np.array([f(x) - f(np.where(np.arange(2) == i, 0.0, x))
                       for i in range(2)])     # si azzera una variabile per volta
lrp = zi / z * f(x)                             # regola epsilon, con epsilon -> 0
deeplift = (f(x) - f(np.zeros(2))) / (z - 0.0) * zi   # rapporto incrementale
m = 200
alphas = (np.arange(1, m + 1) - 0.5) / m
ig = x * np.mean([(1 - np.tanh(a * z) ** 2) * w for a in alphas], axis=0)

print("somma pesata:", z, "  senza la prima:", w[1] * x[1],
      "  senza la seconda:", w[0] * x[0])
for nome, a in [("gradiente per ingresso", grad_per_ingresso),
                ("occlusione", occlusione), ("LRP", lrp),
                ("DeepLIFT", deeplift), ("gradienti integrati", ig)]:
    print(f"{nome:23s} {np.round(a, 4)}  somma {a.sum():.4f}")
print(f"{'f(x) - f(0)':23s} {delta:.4f}")
```

```text
somma pesata: 3.0   senza la prima: -1.0   senza la seconda: 4.0
gradiente per ingresso  [ 0.0395 -0.0099]  somma 0.0296
occlusione              [ 1.7566 -0.0043]  somma 1.7524
LRP                     [ 1.3267 -0.3317]  somma 0.9951
DeepLIFT                [ 1.3267 -0.3317]  somma 0.9951
gradienti integrati     [ 1.3267 -0.3317]  somma 0.9951
f(x) - f(0)             0.9951
```

Il gradiente per ingresso risente della saturazione del neurone e assegna quasi
zero a tutte e due le variabili. L’occlusione assegna alla prima variabile più
dell'intera differenza da spiegare, $1{,}757$ contro $0{,}995$, perché, se la
si toglie, la somma pesata passa da $3$ a $-1$ e la $\tanh$ attraversa tutto il
suo tratto ripido; alla seconda assegna quasi niente, perché, se la si toglie,
la somma sale da $3$ a $4$, dove la curva è piatta. Le tre attribuzioni
complete coincidono fino al quarto decimale e sommano alla differenza giusta.
Su un neurone solo, senza bias e con la baseline nulla, sono infatti la stessa
formula scritta in tre modi diversi; si separano di solito nelle reti con più
strati, dove conta il secondo assioma dei gradienti integrati, l'invarianza
all'implementazione.

## Le mappe dicono dove, non che cosa

La mappa di salienza, Grad-CAM e i gradienti integrati disegnano mappe diverse,
e le tre famiglie di metodi danno numeri diversi sullo stesso neurone. Resta da
chiedersi se una mappa di importanza sia una spiegazione.

A questa domanda si oppongono due obiezioni di natura diversa: la prima
riguarda che cosa una mappa possa dire in linea di principio, la seconda, più
grave, se la mappa parli del modello.

`````{tab} Elementare

Cynthia Rudin ha formulato con chiarezza la prima obiezione: sapere dove guarda
la rete, dentro l'immagine, non dice che cosa la rete stia facendo con quella
parte. Una mappa che si accende sul muso del cane è compatibile con «la rete
riconosce la forma di un muso», ma anche con «la rete ha imparato che in quella
zona di solito c'è del pelo, e riconosce il pelo», oppure con «quel pezzo di
immagine è semplicemente il più contrastato».

La seconda obiezione è più radicale, e nasce da un esperimento semplice. Prendi
una rete addestrata e calcola la sua mappa; poi cancella ciò che la rete ha
imparato, sostituendo i pesi con valori casuali uno strato alla volta, e
ricalcola la mappa. In alternativa puoi riaddestrare la rete su etichette
mescolate a caso, in modo che non le resti da imparare altro che rumore. Se la
mappa fosse una spiegazione del modello, dovrebbe dissolversi, perché il
modello non c'è più. Per diversi metodi molto usati, invece, la mappa cambia
pochissimo, e resta riconoscibile come la sagoma dell'oggetto.

Il test non boccia tutti i metodi. Il gradiente calcolato pixel per pixel e
Grad-CAM reagiscono alla cancellazione e lo superano; per Grad-CAM gli autori
dell'esperimento aggiungono esplicitamente una precisazione: la mappa cambia
quando si cancella la parte di rete che il suo calcolo attraversa. Falliscono il
test Guided BackProp e Guided Grad-CAM, varianti dei due metodi precedenti che
aggiungono alcuni accorgimenti per ottenere mappe più nitide: le loro mappe
restano riconoscibili anche quando si cancellano gli strati più alti della rete.

I gradienti integrati stanno a metà strada, e sono il caso più insidioso. La
loro mappa cambia, e parecchio: un pixel che prima spingeva verso la risposta
può ritrovarsi a spingere contro. Resta però visibile la sagoma dell'oggetto, e
il motivo sta nell'ultimo passo del metodo, quello in cui la reazione media si
moltiplica per quanto il pixel si è allontanato dal nero. Questa distanza dal
nero, presa per tutti i pixel, è l'immagine stessa. Quando la reazione media si
riduce a rumore, nel prodotto resta soprattutto la foto, e a occhio si continua
a «vedere il cane» anche quando la rete non sa più niente.

Ne segue che, per i metodi bocciati e per quelli a metà strada, la mappa
descriveva in buona parte l’immagine e non la rete. Somigliava all'uscita di un
programma che traccia i bordi degli oggetti, uno di quelli che esistono da
cinquant'anni e non imparano niente; e siccome i bordi di una foto di cane
disegnano un cane, la mappa sembrava sensata.

Che una mappa dipenda dal modello, però, non dice ancora che indichi i pixel
giusti. Per saperlo serve una prova di altro tipo: si cancellano dalle foto i
pixel che la mappa dichiara più importanti, si riaddestra il modello sulle foto
bucate e si misura di quanto peggiora. Se peggiora quanto peggiorerebbe
cancellando pixel a caso, la mappa non ha trovato i pixel indispensabili meglio
del caso, ed è ciò che in quella prova accade a parecchi fra i metodi più
usati.

`````

`````{tab} Superiore

Secondo Rudin {cite}`rudin2019stop`, una mappa di salienza è compatibile con
troppe spiegazioni diverse dello stesso comportamento: fornisce un'informazione
sulla *posizione* dell'evidenza, non sul calcolo che la utilizza. Nei contesti
ad alto rischio, sostiene l'autrice, questo la rende inadatta a sostituire un
modello intrinsecamente interpretabile.

La seconda obiezione è empirica, e viene dai **sanity check** (le verifiche
minime che un metodo deve superare) di Adebayo e colleghi
{cite}`adebayo2018sanity`. Il loro punto di partenza è che un metodo di
attribuzione, per essere utile, deve almeno essere sensibile a ciò da cui la
predizione dipende; da questa richiesta nascono due test.

Nel *model parameter randomization test* si randomizzano progressivamente i
pesi del modello, dall'ultimo strato verso il primo, e ogni volta si confronta
la mappa con quella originale. Nel *data randomization test* si riaddestra il
modello su etichette permutate a caso, in modo che possa soltanto memorizzare
rumore, e si confronta la mappa con quella del modello addestrato sulle
etichette vere. Nel lavoro di Adebayo e colleghi le mappe ottenute prima e dopo
la randomizzazione si confrontano con la correlazione di rango di Spearman (con
e senza valore assoluto), con l'indice di somiglianza strutturale SSIM e con la
correlazione degli istogrammi di gradienti orientati (HOG).

Per superare i test, la mappa di un metodo deve cambiare drasticamente in
entrambi i casi. Diversi metodi molto usati non lo fanno, e le loro mappe
restano visivamente simili all'originale: si comportano, secondo l'espressione
degli autori, come un rilevatore di bordi indipendente dal modello. Falliscono
**Guided BackProp** e **Guided Grad-CAM**, che sono invarianti ai pesi degli
strati alti e restano quindi riconoscibili anche a rete randomizzata. Superano
i test il gradiente semplice e Grad-CAM; per quest'ultimo gli autori precisano
esplicitamente che è sensibile ai pesi quando la randomizzazione avviene *a
valle* dell'ultimo strato convoluzionale, cioè nella parte della rete che
Grad-CAM attraversa per calcolare i suoi gradienti.

A metà strada stanno i metodi che moltiplicano il gradiente per l'ingresso,
cioè gradient $\odot$ input e i gradienti integrati. Per questi metodi gli
autori osservano che le mappe cambiano, perfino di segno, ma che in esse la
struttura dell'ingresso resta chiaramente prevalente: quando il gradiente
diventa rumoroso, un metodo che moltiplica per l'ingresso finisce per
restituire soprattutto l'ingresso. È il caso più insidioso, perché il metodo
*è* sensibile al modello e tuttavia l'occhio continua a riconoscere l'oggetto.
La lezione metodologica è che la plausibilità visiva di una spiegazione non
prova la sua fedeltà, e che un occhio umano non distingue le due cose. Un
metodo di attribuzione, come un modello, va sottoposto a un test che possa
farlo fallire.

I *sanity check* stabiliscono se la mappa dipende dal modello, non se è fedele.
Per valutare la fedeltà si tolgono dall'ingresso le componenti che la mappa
dichiara più importanti e si misura quanto peggiora il modello. Poiché le
immagini bucate cadono fuori dalla distribuzione di addestramento, ROAR
(*RemOve And Retrain*) riaddestra il modello sulle immagini modificate prima di
misurare; in questo confronto molti metodi diffusi non fanno meglio di
un'importanza assegnata a caso {cite}`hooker2019benchmark`.

`````

Alla domanda di Rudin sul «che cosa» si può rispondere cambiando l'oggetto
dell'analisi: invece di chiedersi quali pixel contano per una risposta, ci si
chiede, per ogni unità interna della rete (in uno strato convoluzionale, un
filtro), che cosa la attiva. È la **dissezione della rete** (*network
dissection*) di Bau e colleghi {cite}`bau2017network`: per ogni filtro di uno
strato convoluzionale si cerca, in un archivio di immagini annotate a mano con
i concetti che contengono, il concetto con cui le zone più accese del filtro
coincidono meglio.

`````{tab} Elementare

L'archivio è fatto di moltissime fotografie in cui qualcuno ha colorato a mano,
punto per punto, le zone in cui compare un cane, l'erba, il colore rosso, una
finestra: in tutto più di mille concetti, dai colori agli oggetti alle scene
intere. Fanno eccezione le trame (una stoffa a righe) e le scene (una cucina,
una spiaggia), che sono segnate sull'intera fotografia e non punto per punto.

Si prende un filtro della rete, lo stampino che scorre sull'immagine nelle
{doc}`reti convoluzionali </DeepLearning/reti-convoluzionali>` (ogni faretto di
Grad-CAM è ciò che uno stampino accende), e gli si fanno esaminare tutte le
foto. Fra tutti i punti di tutte le foto si tengono soltanto quelli in cui il
filtro si accende di più: i cinque più accesi su mille. Questi punti formano
una zona, che si confronta con la zona colorata di ogni concetto: si contano i
punti che le due zone hanno in comune e si dividono per il numero di punti
coperti da almeno una delle due. Se hanno trenta punti in comune e insieme ne
coprono cento, il punteggio è trenta su cento.

Il concetto con il punteggio più alto, se supera una soglia, dà il nome al
filtro: «rilevatore di cani», «rilevatore di erba». Due filtri possono ricevere
lo stesso nome, e per dire quanto uno strato è leggibile si conta quanti nomi
diversi vi compaiono.

Il risultato cambia da uno strato all'altro. Nei primi strati i filtri che
ricevono un nome sono rilevatori di colori e di trame; salendo compaiono parti
di oggetti, e negli strati alti oggetti interi. Il numero di nomi diversi
dipende anche da come la rete è stata addestrata: una rete che ha imparato
senza etichette, per esempio, ha meno rilevatori di oggetti di una rete
addestrata con le etichette, anche quando le etichette sono nomi di luoghi e
non di oggetti.

Il nome, però, dice meno di quanto sembri. Viene dall'archivio, e un concetto
che l'archivio non contiene non si può trovare: un filtro rimasto senza nome
può quindi benissimo svolgere un compito.

Uno strato, poi, si può rimescolare. Ad esempio, al posto di due filtri A e B
se ne mettono due nuovi, «A più B» e «A meno B». I filtri nuovi sembrano
diversi, ma sommandoli e sottraendoli si ritrovano A e B, a meno di dividere
per due, quindi la rete sa esattamente le stesse cose. Se A era un rilevatore
di cani, però, «A più B» non lo è più, perché si accende anche per ciò che
faceva accendere B; e se si mescolano molti filtri, invece di due, succede
quasi a tutti. In un esperimento degli stessi autori, su una rete che riconosce
luoghi, quando si rimescolano così tutti i filtri di uno strato, i nomi diversi
che si riesce ad assegnare calano di quattro quinti. I nomi dipendono quindi da
come la conoscenza è ripartita fra i filtri, e non soltanto da che cosa la rete
sa (per questo c'è chi cerca i concetti in una combinazione di filtri invece
che in un filtro solo).

Infine, un filtro che si accende sui cani non dimostra che la rete lo usi per
rispondere «cane»: magari si accende sul pelo, e la rete lo usa per rispondere
«animale». Per saperlo bisogna spegnerlo e osservare che cosa cambia.

`````

`````{tab} Superiore

Sia $\mathbf{A}_k(\mathbf{x})$ la mappa di attivazione dell'unità $k$
sull'immagine $\mathbf{x}$, e sia $a_k$ il suo valore in una posizione. La
soglia $T_k$ è il quantile superiore per cui $P(a_k > T_k) = 0{,}005$,
calcolato su tutte le posizioni di tutte le immagini dell'archivio. La mappa si
riporta poi per interpolazione alla risoluzione dell'ingresso, ottenendo
$\mathbf{S}_k(\mathbf{x})$, e la maschera binaria è $\mathbf{M}_k(\mathbf{x}) =
\mathbf{S}_k(\mathbf{x}) \ge T_k$. Sia inoltre $\mathbf{G}_c(\mathbf{x})$ la
maschera vera del concetto $c$ nell'archivio Broden (è la $L_c$ del lavoro
originale, rinominata perché $\mathbf{L}^c$ indica già la mappa di Grad-CAM).
L'archivio comprende sei categorie, dai colori alle scene, annotate per pixel,
tranne le scene e le trame, che valgono per l'immagine intera. Il punteggio è
l'intersezione sull'unione, e le somme si estendono alle sole immagini
$\mathcal{D}_c$ dell'archivio che portano almeno un'annotazione della stessa
categoria di $c$: le trame, per esempio, sono annotate solo su una parte delle
immagini, e sulle altre ogni pixel acceso conterebbe come un errore.
In formula,

$$
\mathrm{IoU}_{k,c} = \frac{\sum_{\mathbf{x}\in\mathcal{D}_c} \big|\mathbf{M}_k(\mathbf{x}) \cap \mathbf{G}_c(\mathbf{x})\big|}
{\sum_{\mathbf{x}\in\mathcal{D}_c} \big|\mathbf{M}_k(\mathbf{x}) \cup \mathbf{G}_c(\mathbf{x})\big|},
$$

e l'unità è un rilevatore del concetto con punteggio massimo, se questo supera
$0{,}04$ (la soglia cambia il numero di unità che la superano, ma gli autori
osservano che l'ordine fra le reti resta lo stesso).

Il numero di rilevatori unici diventa così una misura dell'interpretabilità di
uno strato, confrontabile fra architetture e regimi di addestramento diversi.
Gli strati alti hanno più rilevatori di oggetti, l'addestramento
auto-supervisionato ne produce meno, e la batch normalization, scrivono gli
autori, sembra ridurre l'interpretabilità in modo sensibile.

Il risultato più istruttivo è negativo. Se allo strato conv5 di un'AlexNet
addestrata su Places205 si applica una rotazione ortogonale casuale, che lascia
intatto il potere discriminante della rappresentazione, i rilevatori unici
calano dell’80%. L'interpretabilità misurata in questo modo dipende quindi
dalla base, cioè dall'allineamento dei concetti con le singole unità, e non è
una proprietà dell'informazione contenuta nello strato. Nulla obbliga infatti i
concetti a disporsi ciascuno lungo un asse. È un problema vicino a quello che
l'interpretabilità meccanicistica chiama *sovrapposizione* (*superposition*),
in cui i concetti sono anche più numerosi degli assi.

I limiti del metodo discendono dalla sua definizione: la copertura
dell'archivio, una soglia scelta a mano, e una misura di co-occorrenza anziché
di causalità. Il lavoro successivo dello stesso gruppo affronta quest'ultimo
limite intervenendo sulla rete: spegne alcune unità in un classificatore e
misura che cosa smette di riconoscere, le accende in un generatore e osserva
che cosa compare nell'immagine {cite}`bau2020understanding`. Chi cerca i
concetti come direzioni, invece che come unità singole, ritrova la stessa
domanda nei vettori di concetto di TCAV {cite}`kim2018interpretability`.

`````

[Tutto questo non rende inutili le mappe o i nomi dei filtri, ma ne cambia
l'uso]{.pt-matita}: servono a esplorare (dove guardare, quale ipotesi
formulare, quale scorciatoia sospettare in una raccolta di dati), non a
certificare che un modello funzioni. Lo stesso dubbio riguarda un altro
oggetto, che non c'è nemmeno bisogno di costruire, perché è già presente nel
modello.

## L'attenzione è una spiegazione?

Quell'oggetto è l’attenzione dei Transformer {cite}`vaswani2017attention`.
Per costruire la nuova rappresentazione di una parola, il modello combina le
rappresentazioni delle parole del contesto, ciascuna con un peso
(la {doc}`sezione sul meccanismo di
attenzione </Transformers/attenzione>` descrive il procedimento per esteso).
Questi pesi non sono negativi e sommano a uno, perché sono l'uscita di una
softmax, e sembrano indicare su che cosa il modello si è concentrato. Si
chiamano pesi di attenzione, e non vanno confusi con i pesi $\theta$ della
rete, stabiliti dall'addestramento: i pesi di attenzione si ricalcolano per
ogni frase in ingresso. Sono già disponibili, e guardarli non richiede alcun
calcolo aggiuntivo: perché non usarli come spiegazione?

In breve, lo si può fare, ma con molta cautela. Nel 2019 Jain e Wallace
{cite}`jain2019attention` hanno mostrato che spesso si possono costruire pesi
di attenzione molto diversi che portano il modello alla stessa risposta. Se più
modi di distribuire l'attenzione producono lo stesso verdetto, ne concludono
gli autori, nessuno di essi può essere *la* ragione del verdetto. Il loro
articolo si intitolava appunto *«Attention is not Explanation»*. Wiegreffe e
Pinter {cite}`wiegreffe2019attention` hanno risposto con *«Attention is not not
Explanation»*: tutto dipende da che cosa si pretende, e con richieste più
modeste quei pesi dicono comunque qualcosa. [In pratica sono un indizio e non
una prova]{.pt-matita}.

Il titolo di Jain e Wallace, però, afferma più di quanto l'esperimento
sostenga. Gli autori studiano modelli con un solo strato di attenzione, per lo
più collocato sopra una rete ricorrente bidirezionale (che legge la frase
parola per parola nei due sensi): nel loro articolo un Transformer, con i suoi
strati di attenzione sovrapposti, non compare affatto, e Vaswani è citato
soltanto per la funzione di punteggio a prodotto scalare. Il risultato, inoltre,
dipende dal modello: sul più semplice fra quelli provati, gli stessi criteri
giudicano l'attenzione in modo molto più favorevole. Si tratta quindi di un
monito metodologico solido, non di un teorema sui Transformer.

C'è poi una domanda tecnica che precede quella filosofica, e che di solito si
trascura: l'attenzione di quale strato? Un Transformer sovrappone molti strati
di attenzione, e i pesi di un solo strato non dicono quanto ciascuna parola
d'ingresso abbia influito sulla risposta finale.

`````{tab} Elementare

Gli strati di un Transformer formano una pila, uno sopra l'altro come i piani
di un edificio. A ogni piano una parte dell'informazione non passa
dall'attenzione: prende una scorciatoia e sale direttamente al piano di sopra
(sono le
connessioni residuali descritte nella {doc}`sezione sulla struttura del
Transformer </Transformers/architettura>`). Per questo i pesi di un singolo
strato raccontano solo un tratto del viaggio: per sapere quanto ogni parola
d'ingresso ha influenzato il risultato in cima alla pila bisogna seguire
l'intero percorso, piano dopo piano, scorciatoie comprese. Gli strumenti che
eseguono questo calcolo si chiamano **attention rollout** e **attention flow**,
e restituiscono una mappa sulle parole di partenza, spesso più sensata di
quella del singolo strato.

Rollout e flow dicono quanto ogni parola ha pesato sul risultato. Un altro
strumento risponde a una domanda diversa: se a un certo piano della rete è
scritta una data informazione, per esempio se una parola è un nome o un verbo.
Si chiama probing (sondaggio), e consiste nel provare a leggere
quell'informazione da quel piano con lo strumento più semplice possibile, un
piccolo classificatore addestrato apposta. Se il classificatore ci riesce, a
quel piano l'informazione c'è; se fallisce, non c'è, oppure non è scritta in
modo semplice. Che l'informazione ci sia, però, non vuol dire che la rete la
usi: per saperlo bisogna toglierla e osservare se la risposta cambia.

Un classificatore troppo potente rischia di ricavare da sé ciò che doveva
soltanto leggere, e per accorgersene gli si assegna un compito fittizio.
A ogni parola del vocabolario si attribuisce un'etichetta estratta a sorte, una
volta per tutte, e da quel momento quella parola porta sempre la stessa
etichetta. Nella rete questa informazione non è scritta da nessuna parte,
perché è stata appena inventata; un classificatore abbastanza potente, però,
può impararla a memoria, parola per parola. Se il classificatore riesce nel
compito fittizio quasi come in quello vero, nel compito vero non stava leggendo
la rete: stava imparando per conto suo.

`````

`````{tab} Superiore

Abnar e Zuidema {cite}`abnar2020quantifying` mostrano che comporre gli strati
non è banale, per una ragione già messa in evidenza nella {doc}`sezione sulla
struttura del Transformer </Transformers/architettura>`: le connessioni
residuali. In ogni blocco il valore di un token non viene sostituito da ciò che
l'attenzione gli porta, ma vi si somma; di conseguenza una parte
dell'informazione che arriva allo strato $l+1$ non è passata attraverso
l'attenzione del blocco, ma ha seguito la scorciatoia residuale.

Il rimedio proposto consiste nel tenere conto delle connessioni residuali prima
di comporre gli strati. La matrice di attenzione di ogni strato si corregge
combinandola con l'identità, che rappresenta appunto il passaggio diretto,

$$
\mathbf{R}^{(l)} = \tfrac{1}{2} \mathbf{W}^{(l)}_{\text{att}}
   + \tfrac{1}{2} \mathbf{I} ,
$$

dove $\mathbf{W}^{(l)}_{\text{att}}$ è la matrice di attenzione grezza dello
strato $l$, mediata sulle teste (per semplicità gli autori non le trattano
separatamente), $\mathbf{I}$ è l'identità e $\mathbf{R}^{(l)}$ è la matrice
corretta.

I due coefficienti uguali a un mezzo svolgono due ruoli distinti. Che sommino a
uno è una necessità: le righe della matrice di attenzione e quelle
dell'identità sommano a uno, e una loro combinazione convessa conserva questa
proprietà, così che il prodotto delle $\mathbf{R}^{(l)}$ resti una matrice
stocastica per righe. Che siano uguali è invece un'ipotesi: afferma che in ogni
strato il ramo residuale e quello dell'attenzione pesano allo stesso modo, e
nulla nel Transformer lo garantisce (dopo la normalizzazione e la proiezione
d'uscita, le norme dei due rami possono differire di molto). La scelta
$\lambda\,\mathbf{W}^{(l)}_{\text{att}} + (1-\lambda)\,\mathbf{I}$ con $\lambda
\neq \tfrac{1}{2}$ è normalizzata altrettanto bene, e produce un rollout
diverso.

Le matrici $\mathbf{R}^{(l)}$ si moltiplicano poi fra loro, e il prodotto dice
quanta parte di ogni token d'ingresso è giunta in ciascuna posizione
all'altezza voluta. È l’attention rollout, che con $L$ strati e $T$ token
richiede $L-1$ prodotti di matrici $T \times T$, cioè $O(L\,T^3)$ operazioni.
La variante *attention flow* tratta la stessa struttura come un grafo orientato
aciclico e calcola il flusso massimo dal token d'ingresso a quello d'arrivo,
uno per ogni coppia di posizioni: è molto più costosa, ma tiene conto dei colli
di bottiglia lungo il cammino. In entrambi i casi il risultato è una mappa sui
token d'ingresso, finalmente confrontabile con le mappe di salienza e con i
gradienti integrati, e diversa (spesso più sensata) dalla matrice del singolo
strato che si è tentati di visualizzare.

Un approccio complementare, e più controllato, è il probing. Se una
rappresentazione interna «sa» qualcosa (poniamo, la parte del discorso di una
parola), un classificatore *lineare* addestrato su quella rappresentazione
dovrebbe saperlo prevedere. Si congela la rete, si estraggono le attivazioni di
uno strato e su di esse si addestra una semplice regressione logistica per una
proprietà a scelta. Se il classificatore, detto **probe** (sonda), riesce nel
compito, l'informazione è presente e linearmente accessibile in quello strato;
se fallisce, l'informazione manca oppure non è accessibile linearmente. È un
modo economico per individuare *dove*, nella pila di strati, emergono le varie
proprietà. Il probe stabilisce però che l'informazione è decodificabile, non
che la rete la usi. Per distinguere le due cose servono interventi sulle
attivazioni, come il probing *amnesico* di Elazar e colleghi, che rimuove la
proprietà dalla rappresentazione e misura quanto cambia il comportamento del
modello; gli autori trovano che l'accuratezza del probe non è correlata
all'importanza della proprietà per il compito {cite}`elazar2021amnesic`.

Il probe lineare è stato proposto da Alain e Bengio
{cite}`alain2017understanding`, che lo motivano con la separabilità lineare e
con la convessità del problema di addestramento. L'avvertenza che ne delimita
l'uso si deve invece a Hewitt e Liang {cite}`hewitt2019control`: un probe
troppo potente rischia di *imparare* da sé la proprietà, invece di limitarsi a
leggerla.

Per accorgersene, Hewitt e Liang propongono i *control task*: a ogni *tipo* di
parola si assegna un'etichetta estratta a caso una volta per tutte (ogni
occorrenza di «cane» riceve sempre la stessa, e le etichette hanno la stessa
distribuzione di quelle vere), e si addestra lo stesso probe su questo compito.
Pur essendo estratta a caso, l'etichetta di controllo è una funzione
deterministica dell'identità della parola, che un probe può imparare solo
memorizzando il vocabolario e non leggendo una proprietà linguistica nella
rappresentazione.

La **selettività** (*selectivity*) è la differenza fra l'accuratezza sul
compito vero e quella sul compito di controllo: se è alta, il probe legge la
rappresentazione; se è bassa, il probe risolve il compito da sé. Gli autori
trovano che probe più capaci di quelli lineari raggiungono accuratezze simili
sulla parte del discorso, ma con selettività più bassa: la capacità in più è
servita a memorizzare.

`````

## Interpretabilità meccanicistica: fare reverse-engineering dei circuiti

L'attribuzione dice *quali parti dell'ingresso* pesano sulla risposta, il
probing degli strati dice *dove* si trova l'informazione, ma nessuno dei due
dice *come* la rete la calcola. L’**interpretabilità meccanicistica**
(*mechanistic interpretability*)
cerca di descrivere i calcoli interni di una rete come algoritmi: individua le
variabili interne (le *feature*, direzioni nello spazio delle attivazioni) e i
sottografi di pesi che le calcolano (i *circuiti*), e verifica la descrizione
intervenendo sulle attivazioni. È una frontiera di ricerca giovane, e ancora
molto aperta.

`````{tab} Elementare

Le mappe di attribuzione e il probing interrogano la rete dall'esterno o dai
suoi strati, e dicono che cosa conta per una risposta o a quale piano è scritta
un'informazione: le si mostra un ingresso, si osserva l'uscita, si misurano le
reazioni. L'interpretabilità meccanicistica apre la scatola e prova a leggere
il meccanismo che sta dentro. L'obiettivo è ricostruire i **circuiti**: piccoli
gruppi di neuroni collegati che insieme svolgono un compito riconoscibile (un
rilevatore di curve, oppure un pezzo di rete che, quando nel testo ricompare
una parola già vista, propone la parola che la seguiva la volta precedente).

Per sapere se un pezzo svolge quel compito, si scambia ciò che calcola fra due
esecuzioni della rete: la prima su una frase, la seconda su una sua copia
ritoccata quanto basta a cambiare la risposta. Durante la seconda esecuzione si
fa uscire da quel solo pezzo ciò che aveva calcolato nella prima, e si osserva
quanta parte della risposta giusta ritorna.

C'è però un ostacolo curioso: la rete ha meno neuroni che concetti da
rappresentare. Si comporta allora come chi ha poche scatole e troppi oggetti, e
mette più concetti nella stessa scatola. Così un singolo neurone si accende per
cose scollegate fra loro, un po’ per i gatti, un po’ per le automobili, un po’
per il colore verde, e diventa illeggibile. Un neurone di questo tipo si dice
**polisemantico**, e l'obiettivo è ottenere, al posto dei neuroni, delle
caselle che rappresentino ciascuna una cosa sola, dette **monosemantiche**.

Il fenomeno si chiama **sovrapposizione** (*superposition*), e si capisce
meglio con un disegno: delle frecce su un foglio in cui ogni asse è un neurone
(il primo asse dice quanto si accende il neurone 1, il secondo quanto si
accende il neurone 2). Ogni concetto diventa una freccia, e la direzione della
freccia dice in quale mescolanza dei due neuroni il concetto è scritto. Se
«gatto» stesse tutto e solo nel neurone 1, la sua freccia punterebbe dritta
lungo il primo asse, senza niente in comune con l'altro. Quando i concetti sono
più dei neuroni, invece, non c'è un asse per ciascuno, le frecce diventano
oblique, e negli stessi neuroni i concetti si sovrappongono: da qui il nome. La
{numref}`fig-superposizione` mostra questa disposizione.

Una tecnica recente prova a rimettere ordine nelle scatole. Prende le
attivazioni di uno strato (la fotografia di ciò che la rete ha in mente in quel
punto, i numeri incontrati a proposito di Grad-CAM) e le riscrive usando molte
più caselle di quanti erano i neuroni, con due vincoli: per ogni esempio se ne
devono accendere pochissime, e dalla riscrittura si deve poter ricostruire
l'originale. Lo strumento si chiama *sparse autoencoder*, un nome che di solito
non si traduce: *sparse* («sparso») perché accende poche caselle, *autoencoder*
perché riscrive ciò che riceve in modo da poterlo poi ricostruire.

Perché i due vincoli, insieme, dovrebbero produrre caselle leggibili? Ogni
casella, quando si accende, aggiunge alla ricostruzione sempre lo stesso pezzo,
la sua impronta. Un accorgimento ulteriore dà a tutte le impronte la stessa
grandezza, così che la regola del «poche per volta» non si possa aggirare
accendendo le caselle debolmente e ingrandendo le impronte. Una casella che
contenesse tre cose diverse avrebbe una sola impronta per tutte e tre: accesa
per un gatto, aggiungerebbe alla ricostruzione anche un po’ di automobile e un
po’ di verde, e per correggere l'errore servirebbero altre caselle accese. La
regola del «poche per volta» penalizza proprio questo. Una casella che
rappresenta una cosa sola ricostruisce quella cosa senza bisogno di altre, e lo
spazio abbondante serve perché ce ne sia una per ogni cosa.

È la stessa idea della rete, rovesciata: la rete mescola i concetti perché ha
poco spazio, e può permetterselo perché ogni concetto compare di rado (una foto
con un gatto, un'automobile e il colore verde tutti insieme capita poco
spesso); lo sparse autoencoder li separa dando spazio in abbondanza, e sfrutta
la stessa rarità. Che il risultato sia una casella per concetto, però, resta da
dimostrare.

Uno sparse autoencoder si valuta in base a tre criteri: quante caselle si
accendono in media per ogni esempio, quanto la ricostruzione somiglia
all'originale, e quanto peggiora la rete se al posto dei suoi numeri le si
fornisce la ricostruzione.

La tecnica si applica ormai a modelli linguistici reali, di grandi dimensioni,
ma il punto d'arrivo non è dimostrato: [che ogni casella contenga una cosa sola
resta un giudizio dato osservandone un campione]{.pt-matita}. Si sono anche
trovati casi in cui una casella apparentemente pulita non si accende dove
dovrebbe, perché un'altra casella, più specifica, le ha sottratto una parte dei
casi; e aggiungere caselle, o accenderne meno, non basta a evitarlo. I tentativi
più recenti seguono passo per passo i calcoli di un modello reale su una singola
domanda, e chi li ha condotti avverte di vederne soltanto una piccola parte.
Nessuno ha ancora letto per intero una rete grande.

`````

`````{tab} Superiore

Il programma di ricerca sui circuiti è stato formulato da Olah e colleghi su
*Distill* nel 2020 {cite}`olah2020zoom`: studiare una rete come un oggetto
scientifico, individuando le *feature* (direzioni nello spazio delle
attivazioni che codificano un concetto) e i *circuiti* che le collegano,
sottografi di neuroni e pesi che realizzano un calcolo interpretabile, come i
rilevatori di curve nei primi strati delle reti di visione. Nei Transformer il
circuito più studiato è quello di induzione {cite}`olsson2022induction`,
composto da due teste in due strati diversi. La prima, più in basso, scrive in
ogni posizione l'identità del token precedente; la seconda, detta *induction
head*, cerca nel contesto un token uguale a quello corrente e ne copia il
successore, completando lo schema $[A][B]\dots[A] \to [B]$. La comparsa di
questo circuito durante l'addestramento coincide con un salto nella capacità di
apprendimento in contesto.

Lo strumento con cui un'ipotesi di questo tipo si mette alla prova è
l’*activation patching*. Si esegue il modello su un ingresso pulito e su uno
corrotto, che ne cambia la risposta; nell'esecuzione sull'ingresso corrotto si
sostituisce l'attivazione di un solo componente con quella ottenuta
sull'ingresso pulito, e si misura quanta parte della risposta corretta ritorna.
Si tratta di un intervento e non di una correlazione: con varianti di questo
strumento Meng e colleghi hanno localizzato negli MLP degli strati intermedi di
GPT-2 XL il richiamo di fatti {cite}`meng2022locating`, e Wang e colleghi hanno
ricostruito in GPT-2 small un circuito di ventisei teste
{cite}`wang2023interpretability`.

L'ostacolo teorico è la sovrapposizione (*superposition*), studiata a fondo da
Elhage e colleghi nei *Toy Models of Superposition* (Anthropic, 2022)
{cite}`elhage2022toy`: una rete con $n$ neuroni può rappresentare molte più di
$n$ feature, sfruttando direzioni quasi ortogonali in $\mathbb{R}^n$, purché
ciascuna feature sia rara. La conseguenza pratica è la polisemanticità: un
singolo neurone risponde a stimoli fra loro non correlati, e diventa quindi
illeggibile.

Bricken e colleghi, in *Towards Monosemanticity* (Anthropic, 2023), affrontano
il problema con uno **sparse autoencoder** {cite}`bricken2023monosemanticity`,
che ricodifica le attivazioni $\mathbf{x} \in \mathbb{R}^{n}$ di uno strato in
un dizionario **sovracompleto** di $F \gg n$ unità,

$$
\mathbf{f}(\mathbf{x}) = \mathrm{ReLU}\big(\mathbf{W}_e(\mathbf{x} -
\mathbf{b}_d) + \mathbf{b}_e\big), \qquad \hat{\mathbf{x}} =
\mathbf{W}_d\,\mathbf{f}(\mathbf{x}) + \mathbf{b}_d,
$$

addestrate a minimizzare $\|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 +
\lambda\,\|\mathbf{f}(\mathbf{x})\|_1$, con le colonne di $\mathbf{W}_d$
vincolate ad avere norma unitaria, perché la penalità non si possa aggirare
riducendo le attivazioni e ingrandendo le colonne. Ogni colonna di
$\mathbf{W}_d$ è la direzione di una feature nello spazio delle attivazioni, e
$f_i(\mathbf{x})$ indica quanto di quella feature è presente. Nel lavoro di
Bricken il rapporto $F/n$ va da 1 a 256, sullo strato MLP da 512 neuroni di un
Transformer a uno strato solo.

La norma $L_1$ è un surrogato della sparsità vera, e ha un difetto noto: spinge
verso zero anche le attivazioni che dovrebbero restare grandi (*shrinkage*). Le
varianti successive evitano il problema agendo direttamente sul numero di unità
accese. Il TopK tiene accese, per ogni esempio, solo le $k$ unità più attive,
$\mathbf{f}(\mathbf{x}) = \mathrm{TopK}\big(\mathbf{W}_e(\mathbf{x} -
\mathbf{b}_d)\big)$, ed è stato portato fino a 16 milioni di latenti (le unità
del dizionario) sulle attivazioni di GPT-4 {cite}`gao2024scaling`; il JumpReLU
sostituisce la ReLU con una soglia appresa e penalizza direttamente la norma
$L_0$ {cite}`rajamanoharan2024jumping`.

Uno sparse autoencoder (SAE) si valuta con tre numeri: la sparsità media $L_0 =
\mathbb{E}\,\lVert \mathbf{f}(\mathbf{x}) \rVert_0$, l'errore di ricostruzione
(di solito normalizzato rispetto a quello di un predittore che restituisce
sempre l'attivazione media) e la perdita del modello quando la ricostruzione
sostituisce l'attivazione vera. Le feature così estratte risultano in buona
parte leggibili, ma il giudizio viene da valutatori umani (o da un modello
usato come valutatore) su un campione di feature, e non è una proprietà
dimostrata.

Il campo è nascente, e il suo limite attuale non si trova dove si tende a
collocarlo. La tecnica ha superato la prova della scala: Templeton e colleghi
{cite}`templeton2024scaling` hanno addestrato autoencoder sparsi fino a decine
di milioni di feature sulle attivazioni interne di un modello linguistico di
produzione, e non di un modello giocattolo di laboratorio.

Non ha superato, però, la prova dell’affidabilità. Chanin e colleghi, nel 2024,
hanno documentato modi sistematici in cui un latente apparentemente
monosemantico non si accende proprio dove dovrebbe, perché un latente più
specifico ne ha assorbito i casi (un fenomeno che gli autori chiamano *feature
absorption*), e hanno mostrato che l'assorbimento non si risolve cambiando la
dimensione del dizionario o il grado di sparsità {cite}`chanin2024absorption`.
La sovrapposizione resta una spiegazione teorica solida del *perché* i neuroni
siano illeggibili; [che gli sparse autoencoder siano *la* cura è ancora un
programma di ricerca, non un risultato acquisito]{.pt-matita}.

Il passo successivo porta dalle feature ai circuiti. Lindsey e colleghi, nel
2025, sostituiscono gli MLP di un modello linguistico di produzione con un
*transcoder* fra strati (30 milioni di feature in tutto) e costruiscono, per un
singolo prompt, un *grafo di attribuzione* che ricostruisce in parte la catena
dei passaggi intermedi, da verificare poi con esperimenti di perturbazione
{cite}`lindsey2025biology`. Gli stessi autori avvertono che il modello
sostitutivo riproduce l'originale in modo incompleto, e che anche i casi
riusciti catturano solo una piccola frazione dei meccanismi. In ogni caso,
nessuno ha ancora «letto» per intero un modello di grande scala.

`````

```{figure} ../figures/toy-models-superposition.svg
:name: fig-superposizione
:alt: "Due piani a due dimensioni. Nel primo, con feature dense, i due assi interni ospitano due sole feature, ad angolo retto fra loro, una per direzione. Nel secondo, con feature sparse, gli stessi due assi ospitano cinque feature disposte a raggiera: non sono ad angolo retto, si sovrappongono, ma poiché raramente sono attive insieme il modello riesce comunque a distinguerle."
:width: 92%

La sovrapposizione disegnata su un foglio. Ogni freccia è un concetto, e la sua
direzione dice in quale mescolanza di neuroni quel concetto è scritto. A
sinistra i concetti sono due, tanti quanti i neuroni, e ognuno occupa una
direzione propria, lungo l'asse di un neurone: leggere un neurone vuol dire
leggere il concetto corrispondente. A destra i concetti sono cinque e i neuroni
sempre due, e le frecce si dispongono quindi a raggiera, oblique, ciascuna in
parte sovrapposta alle altre. Di conseguenza nessuna freccia ha più una
direzione pulita, e nessun neurone, osservato da solo, corrisponde più a un
concetto.
```

La rete riesce a far stare cinque frecce su due soli assi a una condizione: che
ciascun concetto si accenda di rado, e quasi mai insieme agli altri. Lo si vede
in un esempio con numeri inventati. Se è acceso soltanto il concetto A, i due
neuroni segnano $0{,}9$ e $0{,}4$, e quella coppia di numeri appartiene ad A e
a nessun altro. Se si accendono insieme A e B, dove B da solo darebbe $0{,}3$ e
$0{,}7$, i contributi si sommano e i due neuroni segnano $1{,}2$ e $1{,}1$, la
coppia che segnerebbe da solo un concetto C. Chi legge i due neuroni non può
distinguere i due casi. Quando ogni freccia sta lungo un asse questo non
succede, perché ciascuna sposta un neurone e lascia fermo l'altro; quando sono
oblique succede, e l'unica difesa è che accada di rado. Per questo smontare una
rete è più difficile del previsto: la speranza naturale, un neurone per
concetto, vale solo nella metà sinistra della figura, mentre le reti vere
stanno nella metà destra.

```{figure} ../figures/interpretabilita-scatola-nera.svg
:name: fig-sparse-autoencoder
:alt: "A sinistra quattro neuroni disegnati come cerchi, n1, n2, n3 e n4, da cui partono linee che si incrociano: ogni neurone tiene dentro pezzi di concetti diversi. Le linee entrano tutte in un riquadro al centro, lo sparse autoencoder. A destra ne escono quattro caselle separate, ciascuna col nome di un concetto leggibile: ponte Golden Gate, sintassi Python, tono adulatorio, sequenze di DNA. In basso la scritta «un groviglio di neuroni entra, migliaia di feature nitide escono»."
:width: 96%

Lo sparse autoencoder che scioglie il groviglio. A sinistra i neuroni, con le
linee che si incrociano perché ciascun neurone contiene pezzi di cose diverse;
a destra ciò che ne esce, una casella per ogni concetto leggibile. Per ragioni
di spazio il disegno mostra quattro neuroni e quattro caselle, ma il numero è
il punto essenziale, ed è scritto in basso: le caselle in uscita sono migliaia,
molte di più dei neuroni in ingresso. Il disegno non può mostrare il secondo
vincolo, che per ogni esempio se ne accendano pochissime, ma bisogna tenerlo
presente: senza di esso lo spazio in più non servirebbe a niente.
```

Nella {numref}`fig-sparse-autoencoder` lo spazio si allarga invece di
restringersi, il contrario di ciò che ci si aspetterebbe, perché di solito, per
capire, si riassume. Il problema di partenza, però, era quello opposto: troppe
cose in troppo poco spazio, come nella metà destra della
{numref}`fig-superposizione`. Lo sparse autoencoder non riassume, ma scioglie
una sovrapposizione, e per scioglierla serve lo spazio che alla rete mancava.

La ragione per cui tutto questo conta è la sicurezza. Un modello linguistico di
grandi dimensioni può imparare comportamenti indesiderati (dare risposte false,
prendere scorciatoie, trattare in modo diverso persone che andrebbero trattate
allo stesso modo) senza che nulla, dall'esterno, lo riveli. Saper leggere i
suoi circuiti interni permetterebbe di accorgersene *prima* che questi
comportamenti si manifestino. È qui che l'interpretabilità, da curiosità
scientifica, può diventare uno strumento di controllo.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Una rete profonda non ha numeri leggibili come i coefficienti di un modello
  lineare. Per capirla bisogna porre una domanda diversa: quanto ha pesato
  *questo* pezzo dell'ingresso su *questa* decisione?
- Le mappe di salienza (Simonyan e colleghi, 2014) danno un colpetto a ogni
  pixel e osservano quanto cambia la risposta: sono informative, ma rumorose, e
  valgono solo attorno a quella foto. Grad-CAM (Selvaraju e colleghi, 2017)
  accende i «faretti» dell'ultimo strato convoluzionale in proporzione a quanto
  contano per la classe: la sua mappa è più grossolana, ma indica in modo più
  stabile *dove* si trova ciò che sostiene la risposta.
- I gradienti integrati (Sundararajan e colleghi, 2017) percorrono a tappe la
  strada da un'immagine neutra a quella vera, e così registrano anche i
  contributi che all'arrivo la rete, ormai satura, non segnala più. Con tappe
  abbastanza fitte la somma delle quote è uguale alla variazione di fiducia fra
  le due immagini, come il conto di una cena che torna al centesimo. Il conto
  però torna da qualunque punto si parta, quindi non dimostra che il punto di
  partenza sia quello giusto; e di ciò che è nero anche nella foto vera il
  metodo non misura alcun contributo.
- Le mappe rispondono a tre domande diverse: che cosa cambierebbe con un
  piccolo ritocco (il gradiente), che cosa succede togliendo un pezzo
  (l'occlusione, i cui meriti sommati non danno il risultato), come si divide
  il risultato all'indietro (la propagazione, che torna al centesimo come i
  gradienti integrati). Sullo stesso neurone saturo le tre famiglie danno
  numeri molto diversi.
- Una mappa dice dove, non che cosa (Cynthia Rudin). Se si cancella ciò che il
  modello ha imparato, per parecchi metodi la mappa resta quasi identica:
  descriveva l'immagine, non la rete. I colpetti pixel per pixel e Grad-CAM
  superano questa prova, *Guided BackProp* e *Guided Grad-CAM* no, e i
  gradienti integrati stanno a metà strada. Se poi una mappa indichi i pixel
  giusti lo stabilisce un'altra prova: cancellarli, riaddestrare il modello e
  misurare quanto peggiora. Una spiegazione che sembra sensata non è per questo
  fedele.
- Dare un nome a ogni filtro con un archivio di foto colorate a mano (la
  dissezione della rete) dice con che cosa il filtro coincide, non che uso ne
  fa la rete; e se si rimescolano i filtri di uno strato in modo reversibile, i
  nomi diversi calano di quattro quinti, senza che la rete sappia una cosa in
  meno.
- I pesi di attenzione dei Transformer sono un indizio, non una prova: pesi
  molto diversi possono dare la stessa risposta, anche se l'esperimento
  riguardava un solo strato, sopra una rete ricorrente e non un Transformer. Un
  solo strato, comunque, non basta, perché una parte dell'informazione prende
  la scorciatoia: attention rollout e *attention flow* rifanno il calcolo lungo
  tutta la pila. Il probing dice a quale piano è scritta un'informazione, ma
  questo non vuol dire che la rete la usi.
- L’interpretabilità meccanicistica prova a ricostruire i circuiti con cui la
  rete calcola, e scioglie la sovrapposizione (troppi concetti nella stessa
  scatola) con gli *sparse autoencoder*, che riscrivono le attivazioni su molte
  più caselle accendendone pochissime alla volta. La tecnica si applica ormai a
  modelli grandi, ma che le caselle contengano ciascuna una cosa sola resta un
  giudizio dato osservandole, e nessuno ha ancora letto per intero una rete
  grande. È un campo giovane, ma centrale per la sicurezza dei modelli grandi.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Le reti profonde non hanno coefficienti leggibili: l’attribuzione stima
  quanto ogni parte dell'ingresso abbia pesato su una singola decisione, spesso
  a partire dal gradiente dell'uscita rispetto all'ingresso.
- Le mappe di salienza {cite}`simonyan2014deep` sono il gradiente rispetto ai
  pixel: informative, ma rumorose e locali. Grad-CAM {cite}`selvaraju2017grad`
  pesa le mappe dell'ultimo strato convoluzionale con i gradienti della classe
  e localizza, in modo più stabile della mappa di salienza, *dove* si concentra
  l'evidenza per la classe, senza provare che la rete la usi.
- I gradienti integrati {cite}`sundararajan2017axiomatic` integrano il
  gradiente lungo il cammino dalla baseline all'ingresso. Sono fondati su
  assiomi (la sensibilità, per ingresso e baseline che differiscono in una sola
  componente, e l'invarianza all'implementazione), superano il problema della
  saturazione e, per $f$ lipschitziana (come una rete con ReLU) e un cammino
  che non corra lungo una piega, soddisfano la completezza, $\sum_i
  \mathrm{IG}_i = f(\mathbf{x}) - f(\mathbf{x}')$, che la somma di Riemann
  approssima (va controllata, aumentando $m$). La completezza vale però per
  qualunque baseline: $\mathbf{x}'$ è il grado di libertà che gli assiomi non
  vincolano, e ogni componente uguale alla baseline riceve attribuzione nulla
  per costruzione {cite}`sturmfels2020baselines`.
- I metodi si dividono in tre famiglie: gradiente, propagazione (LRP
  {cite}`bach2015pixel`, DeepLIFT {cite}`shrikumar2017learning`) e
  perturbazione (occlusione, che non gode della completezza). Con sole ReLU la
  $\varepsilon$-LRP coincide con il gradiente per ingresso, e senza bias e con
  $f(0) = 0$ coincide con DeepLIFT a baseline zero {cite}`ancona2018towards`;
  su un neurone solo, senza bias e con la baseline a zero, LRP e DeepLIFT
  coincidono anche con i gradienti integrati; su più strati, in generale, no,
  perché violano l'invarianza all'implementazione.
- Una mappa dice dove, non che cosa {cite}`rudin2019stop`, e i *sanity check*
  {cite}`adebayo2018sanity` mostrano che per diversi metodi molto usati
  la mappa cambia pochissimo quando si randomizzano i pesi del modello:
  descriveva l'immagine, non la rete. Nell'articolo falliscono Guided BackProp
  e Guided Grad-CAM, mentre il gradiente semplice e Grad-CAM superano il test;
  i metodi che moltiplicano per l'ingresso (gradient $\odot$ input e i
  gradienti integrati) cambiano, anche di segno, ma lasciano visibile la
  struttura dell'ingresso. La plausibilità visiva di una spiegazione non prova
  la sua fedeltà, che si misura togliendo le feature dichiarate importanti e
  riaddestrando il modello (ROAR {cite}`hooker2019benchmark`).
- La dissezione della rete {cite}`bau2017network` assegna a ogni unità il
  concetto di Broden con IoU massimo. Una rotazione ortogonale casuale di conv5
  riduce dell’80% i rilevatori unici, che sono quindi una proprietà della base
  e non dell'informazione. La dissezione, inoltre, misura la co-occorrenza, non
  la causalità.
- I pesi di attenzione non sono di per sé una spiegazione affidabile (dibattito
  *«Attention is not Explanation»*, {cite}`jain2019attention` e
  {cite}`wiegreffe2019attention`, con l'avvertenza che quegli esperimenti
  riguardano un singolo strato di attenzione sopra una BiLSTM, non un
  Transformer). Prima ancora c'è un problema tecnico: per comporre gli strati
  bisogna tenere conto delle connessioni residuali, ed è ciò che fanno
  attention rollout e *attention flow* {cite}`abnar2020quantifying`. Il probing
  con classificatori lineari {cite}`alain2017understanding` individua invece
  dove si trova l'informazione negli strati interni, e i *control task* di
  Hewitt e Liang {cite}`hewitt2019control` misurano se il probe legge la
  rappresentazione o risolve il compito da sé; che la rete usi l'informazione
  lo dicono solo gli interventi (probing amnesico).
- L’interpretabilità meccanicistica (circuiti {cite}`olah2020zoom` e sparse
  autoencoder {cite}`bricken2023monosemanticity`) mira a ricostruire per
  reverse-engineering i calcoli interni della rete. La scala non è più il
  limite {cite}`templeton2024scaling`; la monosemanticità delle feature
  estratte sì, ed è tuttora contesa. Le varianti TopK e JumpReLU contrastano lo
  shrinkage dell’$L_1$, e i grafi di attribuzione portano l'analisi dalle
  feature ai circuiti su un singolo prompt. È un campo giovane, ma centrale per
  la sicurezza degli LLM.
```

`````

Che una spiegazione sia convincente non la rende per questo vera, ed è la
conclusione più scomoda dell'interpretabilità: una spiegazione va messa alla
prova come si mette alla prova un modello. Il {doc}`capitolo sull'AI
responsabile </AIResponsabile/overview>` porta la stessa esigenza sul piano
delle conseguenze: quando un sistema prende una decisione che riguarda una
persona, sapere che cosa guarda non basta, e bisogna stabilire se la decisione
sia giusta e chi ne risponda quando è sbagliata.
