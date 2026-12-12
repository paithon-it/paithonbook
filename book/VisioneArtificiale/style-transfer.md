---
titolo_ricerca: "Neural style transfer: ottimizzare l'immagine"
descrizione: "Come si ridipinge una foto nello stile di un quadro: contenuto e
  stile come due misure, la loss composita, un esempio in PyTorch e le versioni
  veloci."
---
# Neural style transfer: la tua foto dipinta da van Gogh

Nell'estate del 2015 tre ricercatori dell'Università di Tubinga, Leon Gatys,
Alexander Ecker e Matthias Bethge, misero online una manciata di immagini
destinate a fare il giro del mondo. Mostravano la Neckarfront, la fila di case
lungo il fiume che è la cartolina della loro città, ridipinta nello stile della
*Notte stellata* di van Gogh, dell’*Urlo* di Munch, di una composizione di
Kandinsky {cite}`gatys2016image`. Per ottenerle erano bastate una rete
convoluzionale e la solita correzione a piccoli passi, senza nessun pittore e
senza filtri fotografici.

Il metodo era lento, perché richiedeva minuti di calcolo per una singola
immagine, ma l'idea era irresistibile, e l'anno dopo uscì dal laboratorio. Nel
giugno 2016 l'app **Prisma** la portò sul telefono di milioni di persone nel
giro di poche settimane, e per un'estate i social si riempirono di gatti
dipinti alla maniera di van Gogh.

Dietro quel gioco c'è una domanda seria: che cosa sono, per una rete neurale,
il *contenuto* di un'immagine e il suo *stile*, e si possono separare l'uno
dall'altro? Lo schema della risposta è riassunto nella
{numref}`fig-style-transfer`.

```{figure} ../figures/style-transfer.svg
:name: fig-style-transfer
:alt: "Tre riquadri affiancati: una scena semplice con casa e albero (il contenuto), un pannello di pennellate a spirale (lo stile) e, dopo una freccia, la stessa scena ridisegnata con quelle pennellate (il risultato)."
:width: 95%

Il neural style transfer combina il *contenuto* di una foto (cosa c'è) con lo
*stile* di un quadro (come è dipinto) in un'unica immagine nuova.
```

## L'idea capovolta: si ottimizza l'immagine, non la rete

Finora "addestrare" ha avuto un solo significato: si correggono a piccoli passi
i pesi della rete, cioè i numeri interni che ne determinano il comportamento,
finché le sue risposte non migliorano. Il neural style transfer rovescia questo
schema. Usa una rete già addestrata a riconoscere oggetti su ImageNet, il
grande archivio di foto etichettate: la VGG, che prende il nome dal laboratorio
di Oxford che la costruì {cite}`simonyan2015very`. Durante il procedimento la
rete non impara nulla, perché i suoi pesi restano congelati. [A muoversi, un
piccolo passo alla volta, sono i pixel dell'immagine]{.pt-matita}.

`````{tab} Elementare

C'è un critico d'arte infallibile, che però non cambia mai idea e sa soltanto
valutare. Gli mostri una tela e lui ti dice due cose: quanto la scena somiglia
ancora alla tua foto, e quanto la pennellata somiglia a quella del quadro che
vuoi imitare. Oltre ai due voti, per ogni puntino della tela sa dirti se, per
migliorarli, conviene schiarirlo o scurirlo, e di quanto. Tu ritocchi la tela
un poco in quella direzione e gliela mostri di nuovo; poi ritocchi ancora, e
così via per centinaia di volte. Alla fine sulla tela c'è la tua foto, ma
dipinta.

Da che cosa si parte, la prima volta? La scelta conta meno di quanto si potrebbe
credere. Se si parte dalla foto stessa, metà del lavoro è già fatta, e il
risultato pende un poco verso la disposizione della foto. Se si parte da una
tela di puntini a caso, il cosiddetto rumore, simile allo schermo di un
televisore senza segnale, servono più ritocchi. Alla fine le tele ottenute nei
due modi si somigliano, con una differenza: partendo sempre dalla stessa tela
si ottiene sempre lo stesso quadro, mentre da puntini diversi si ottengono
quadri diversi.

Il critico è la rete convoluzionale, che ha già imparato a "vedere" su milioni
di immagini e qui non deve imparare nient'altro. Ritocco dopo ritocco, cambia
soltanto l'immagine.

`````

`````{tab} Superiore

Dal punto di vista formale il problema di ottimizzazione è lo stesso, con i
ruoli delle variabili scambiati. L'addestramento classico cerca i parametri
migliori a dati fissati,

$$
\hat{\theta} = \arg\min_{\theta} \; \mathcal{L}(\theta;\, \mathbf{X}) ;
$$

nel neural style transfer cerchiamo invece l’immagine migliore a parametri
fissati:

$$
\hat{\mathbf{X}} = \arg\min_{\mathbf{X}} \; \mathcal{L}(\mathbf{X};\, \theta),
$$

dove $\mathbf{X}$ è il tensore dell'immagine che stiamo generando e $\theta$
sono i pesi della VGG, che restano congelati. Per autograd i due problemi non
sono diversi: basta dichiarare $\mathbf{X}$ come foglia con
`requires_grad_(True)`, e la backpropagation restituisce
$\partial \mathcal{L} / \partial \mathbf{X}$, il gradiente della loss
rispetto ai pixel. Lo stesso meccanismo rende possibili gli *esempi avversari*,
immagini ritoccate in modo impercettibile allo scopo di ingannare una rete; qui
lo si usa per un fine diverso.

`````

Serve una rete già addestrata perché i suoi strati formano una gerarchia, come
si è visto nel {doc}`capitolo sul Deep Learning </DeepLearning/overview>` e poi
nella sezione sul transfer learning. I canali dei primi strati rispondono a
bordi, colori e piccole trame, quelli degli strati profondi a parti di oggetti e
a oggetti interi. La ragione è che a ogni strato cresce il **campo recettivo**
(*receptive field*), cioè la porzione d'immagine che ciascun canale vede
{cite}`zeiler2014visualizing`.

Una pennellata e un campanile appartengono a scale molto diverse, e qui la
stessa rete deve giudicarli entrambi nello stesso momento: per questo la
gerarchia è necessaria. Il contenuto si legge in uno strato profondo, mentre
lo stile si legge in strati di ogni profondità, dai granelli di colore alle
volute larghe.

## Contenuto e stile: cosa c'è, come è dipinto

Gatys e colleghi scoprirono che dentro questa gerarchia contenuto e stile si
possono in buona parte separare e poi ricombinare. La separazione però non è
completa: di solito non esiste un'immagine che rispetti alla perfezione sia il
contenuto di una foto sia lo stile di un quadro, e per questo la loss sarà un
compromesso fra due termini.

`````{tab} Elementare

In un quadro ci sono due cose sovrapposte: il **soggetto** (una notte, un paese,
un cipresso) e la **mano del pittore** (la tavolozza dei colori, lo spessore e
la direzione delle pennellate, il ritmo delle trame). Un van Gogh, ad esempio,
si riconosce da tre centimetri quadrati di cielo, anche senza sapere che cosa
rappresenta il quadro, perché in quel frammento si vede già la mano del pittore.
Allo stesso modo riconosci la grafia di un amico qualunque parola scriva: la
grafia non dipende da *cosa* scrive ma da *come* scrive.

Nella rete succede la stessa cosa. Il "cosa c'è" si trova negli strati profondi,
quelli che si accendono sugli oggetti e sulla loro disposizione. In quegli
strati la rete registra che c'è una casa con un albero a destra, ma non il
colore di ogni singolo puntino. Per questo due tele possono avere un colore
diverso in ogni punto e accendere comunque allo stesso modo gli strati
profondi. Sul contenuto il critico si accontenta di questa somiglianza, e così
una foto si può ridipingere da cima a fondo senza che la scena vada perduta.

Per capire il "come è dipinto", invece, bisogna guardare dentro uno strato.
Prendi uno dei primi: contiene qualche decina o qualche centinaio di filtri,
piccole lenti che scorrono sull'immagine. Ogni filtro si accende su un motivo
diverso, uno sulle righe oblique, uno sul giallo acceso, uno sulle curve
strette, uno sul blu scuro. Sono i motivi elementari della rete. Nessuno li ha
scelti, perché la rete li ha costruiti da sé durante l'addestramento su
ImageNet, e restano gli stessi qualunque quadro le si mostri.

Lo stile si ricava da una domanda su questi motivi: *quali di questi filtri si
accendono insieme, negli stessi punti del quadro?* Nella *Notte stellata*
«curva stretta» e «blu scuro» si accendono quasi sempre nello stesso posto,
perché van Gogh disegna le spirali col blu, e lo stesso vale per «riga obliqua»
e «giallo». Si prendono allora tutte le coppie possibili di filtri e, per
ciascuna, si conta quanto spesso e con quanta forza i due filtri si accendono
insieme, senza annotare in quale punto.

I conteggi di tutte le coppie formano una tabella, e [questa tabella è la carta
d'identità della mano del pittore]{.pt-matita}: dice quali motivi compaiono
insieme, ma non dice niente su dove si trovino, e per questo si può applicare a
un'altra scena. Con la sola tabella, senza nessuna foto da rispettare, si può
perfino creare una superficie nuova dipinta dalla stessa mano, come una stoffa,
una corteccia o un cielo a spirali.

`````

`````{tab} Superiore

Il **contenuto** è codificato dalle attivazioni di uno strato profondo, che
nell'articolo originale è `conv4_2` della VGG-19. Due immagini con attivazioni
profonde simili mostrano gli stessi oggetti nella stessa disposizione, anche se
differiscono pixel per pixel.

Lo **stile** è codificato dalle correlazioni tra i canali di uno strato. Allo
strato $l$ la rete produce $N_l$ mappe di attivazione, una per canale, ciascuna
con $M_l$ posizioni, pari all'altezza per la larghezza della mappa. Disponendo
ogni mappa su una riga si ottiene la matrice
$\mathbf{F}^{(l)} \in \mathbb{R}^{N_l \times M_l}$, e la **matrice di Gram** è

$$
\mathbf{G}^{(l)} = \mathbf{F}^{(l)} \left( \mathbf{F}^{(l)} \right)^{\top}
\in \mathbb{R}^{N_l \times N_l},
$$

dove l'elemento $G^{(l)}_{ij}$ è il prodotto scalare tra il canale $i$ e il
canale $j$, e misura quanto i due filtri si attivano *insieme*, sommando su
tutte le posizioni spaziali. Osserviamo che [nella somma la geometria della
scena scompare, e resta solo la statistica delle co-occorrenze di texture e
colori, cioè lo stile]{.pt-matita}. Per questo il risultato conserva la
disposizione della foto ma non copia i cipressi di van Gogh: della *Notte
stellata* restano soltanto le correlazioni.

L'idea viene da un lavoro sulla sintesi di texture che gli stessi autori avevano
scritto pochi mesi prima. Lì una texture è descritta dalle matrici di Gram di
una rete convoluzionale, e se ne generano di nuove cercando un'immagine che
abbia le stesse matrici di Gram {cite}`gatys2015texture`. Nell'articolo sul
trasferimento di stile presentano il nuovo metodo come quella stessa sintesi
con un vincolo in più: il risultato deve conservare anche il contenuto di
un'altra immagine.

`````

## La loss composita: contenuto e stile in un solo numero

Per combinare contenuto e stile serve un numero che dica quanto l'immagine
generata è ancora lontana dal risultato, tenendo conto di entrambe le misure.
Questo numero è la loss, come in ogni addestramento: più è alta, più c'è da
correggere, e il gradiente serve proprio ad abbassarla. Qui la loss, indicata
con $\mathcal{L}$, è la somma di due termini, uno per ciascuna misura:

$$
\mathcal{L} = \alpha \, \mathcal{L}_{\text{contenuto}} + \beta \, \mathcal{L}_{\text{stile}},
$$

dove $\mathcal{L}_{\text{contenuto}}$ misura quanto l'immagine generata si è
allontanata dalla foto di contenuto, $\mathcal{L}_{\text{stile}}$ misura quanto
il suo stile differisce ancora da quello del quadro, e i coefficienti $\alpha$
e $\beta$ stabiliscono quanta importanza dare a ciascuno dei due termini.

`````{tab} Elementare

$\alpha$ e $\beta$ funzionano come due manopole, che decidono quanto pesa
ciascuno dei due voti del critico. Con $\alpha$ alto prevale il voto sul
contenuto, e la foto resta quasi intatta, con una leggera patina pittorica. Con
$\beta$ alto prevale il voto sullo stile: le pennellate prendono il sopravvento
e, oltre un certo punto, della casa non resta niente di riconoscibile.

Il voto sullo stile, inoltre, non nasce da un esame solo. Guardare una tela col
naso attaccato, a un passo o dall'altra parte della stanza sono esami diversi:
da vicino si vedono i granelli di colore, a un passo le singole pennellate, da
lontano le volute larghe che attraversano il cielo.

Si compila quindi una tabella di conteggi per ciascuna di queste distanze, si
confronta ognuna con la tabella corrispondente del quadro e si sommano le
differenze, dando a ogni distanza la sua importanza. Uno stile copiato a una
distanza sola si riconosce subito, perché o le pennellate sono giuste ma manca
il ritmo ampio del cielo, o il ritmo c'è ma la materia resta liscia come una
stampa.

I due voti, poi, hanno ordini di grandezza diversi. Uno confronta scene e
l'altro tabelle di conteggi, e i loro numeri stanno su scale lontane come i
metri e i chilometri, quindi le manopole servono prima di tutto a riportarli
alla pari. In pratica allo stile tocca il numero molto più grande, per esempio
$\alpha = 1$ contro $\beta = 1000$. Il voto sullo stile arriva minuscolo, e
moltiplicato per mille diventa confrontabile con l'altro. Trovato l'ordine di
grandezza, l'equilibrio fine è questione di gusto, letteralmente: si prova e si
guarda il risultato.

Quel mille, però, non vale sempre. Se cambia il modo in cui si calcolano i due
voti, cambia anche il rapporto che li mette alla pari: se il calcolo
restituisce un voto sullo stile più piccolo, serve un $\beta$ molto più grande
per arrivare allo stesso equilibrio. [Un numero del genere va sempre letto
insieme al modo di calcolo che lo accompagna, e mai copiato da
solo]{.pt-matita}.

`````

`````{tab} Superiore

Il termine di contenuto confronta, nello strato scelto $l$, le attivazioni
dell'immagine generata con quelle della foto:

$$
\mathcal{L}_{\text{contenuto}} = \frac{1}{2} \sum_{i,j} \left( F^{(l)}_{ij} - P^{(l)}_{ij} \right)^2 ,
$$

dove $\mathbf{F}^{(l)}$ e $\mathbf{P}^{(l)}$ sono le mappe di attivazione,
rispettivamente, dell'immagine generata e della foto di contenuto. Si noti che
qui $i$ è il canale e $j$ la posizione, mentre nella matrice di Gram tutti e due
gli indici erano canali. Il termine di stile confronta le matrici di Gram su più
strati, che nell'articolo originale sono il primo strato di ogni blocco
(`conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, `conv5_1`):

$$
\mathcal{L}_{\text{stile}} = \sum_{l} \frac{w_l}{4 N_l^2 M_l^2} \sum_{i,j} \left( G^{(l)}_{ij} - A^{(l)}_{ij} \right)^2 ,
$$

dove $\mathbf{G}^{(l)}$ e $\mathbf{A}^{(l)}$ sono le matrici di Gram
dell'immagine generata e del quadro di stile allo strato $l$, $w_l$ è il peso
dello strato (nell'articolo originale $1/5$ per ciascuno dei cinque) e il
fattore $1/(4 N_l^2 M_l^2)$ rende confrontabili strati di dimensioni diverse.
Ogni elemento della matrice di Gram, infatti, è una somma su $M_l$ posizioni,
quindi il suo scarto al quadrato cresce come $M_l^2$; e gli elementi su cui si
somma sono $N_l^2$.

La scelta della matrice di Gram ha un'interpretazione statistica precisa.
Consideriamo le $M_l$ colonne di $\mathbf{F}^{(l)}$ come campioni di una
distribuzione di feature: allora $\mathbf{G}^{(l)}/M_l$ è il momento secondo
non centrato di questa distribuzione. Se inoltre le due immagini hanno le
stesse dimensioni in pixel, il termine di stile di uno strato coincide, a meno
della costante $1/(4N_l^2)$, con il quadrato della *maximum mean discrepancy*
fra le feature dell'immagine generata e quelle del quadro, calcolata con il
nucleo polinomiale $k(\mathbf{a}, \mathbf{b}) = (\mathbf{a}^\top \mathbf{b})^2$
{cite}`li2017demystifying`. In questo senso lo stile è una distribuzione di
feature privata della posizione, e confrontata soltanto attraverso i momenti del
secondo ordine.

Usando più strati si cattura lo stile a più scale, dai granelli di colore alle
volute larghe. Nell'articolo originale il rapporto $\alpha/\beta$ è dell'ordine
di $10^{-3}$–$10^{-4}$, ma [questo valore dipende dalla normalizzazione scelta
per il termine di stile]{.pt-matita}. Un'implementazione che normalizza le
matrici di Gram in un altro modo richiede quindi un $\beta$ di ordine di
grandezza del tutto diverso.

`````

## In pratica, con PyTorch

L'implementazione richiede poche decine di righe: una VGG-19 congelata da cui
leggere le attivazioni, un'immagine dichiarata "ottimizzabile" e il solito
ciclo di addestramento, in cui l'ottimizzatore riceve i pixel al posto dei
pesi. Il contenuto e lo stile sono due fotografie incluse in scikit-learn, un
tempio e un fiore, ridotte a 128 pixel di lato perché l'esecuzione resti breve
anche senza una GPU.

```{code-block} python
:class: pt-lento

import torch
from torch import nn, optim
from torchvision import models
from torchvision.transforms import functional as TF
from sklearn.datasets import load_sample_images

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. VGG-19 pre-addestrata: solo la parte convoluzionale, congelata
#    (alla prima esecuzione scarica circa 550 MB di pesi)
vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
vgg = vgg.features.to(device).eval()
for p in vgg.parameters():
    p.requires_grad_(False)

STRATI_STILE = [1, 6, 11, 20, 29]   # conv1_1 ... conv5_1, dopo la loro ReLU
STRATO_CONTENUTO = 22               # conv4_2, dopo la sua ReLU

def attivazioni(x):
    stile, contenuto = [], None
    for i, strato in enumerate(vgg):
        x = strato(x)
        if i in STRATI_STILE:
            stile.append(x)
        elif i == STRATO_CONTENUTO:
            contenuto = x
        if i == STRATI_STILE[-1]:
            break                    # oltre la ReLU di conv5_1 non serve
    return stile, contenuto

def gram(f):
    _, c, h, w = f.shape             # f: (1, c, h, w)
    F = f.view(c, h * w)
    return F @ F.T / (c * h * w)     # Gram (c, c), normalizzata a modo nostro:
                                     # non e' la 1/(4 N^2 M^2) del paper, quindi
                                     # il beta qui sotto non e' quello del paper

# Due fotografie che scikit-learn porta con sé: un tempio fa da contenuto,
# un fiore da stile. Si riducono a 128x128 e si normalizzano come ImageNet.
def prepara(a, lato=128):
    x = torch.from_numpy(a.copy()).permute(2, 0, 1).float().div(255)[None]
    x = TF.resize(x, [lato, lato], antialias=True)
    media, dev = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    return TF.normalize(x, media, dev).to(device)

tempio, fiore = load_sample_images().images
img_contenuto, img_stile = prepara(tempio), prepara(fiore)

with torch.no_grad():
    stile_rif, _ = attivazioni(img_stile)
    _, contenuto_rif = attivazioni(img_contenuto)
    gram_rif = [gram(f) for f in stile_rif]

# 2. Si ottimizza l'IMMAGINE: parte dalla foto, il gradiente scende sui pixel
img = img_contenuto.clone().requires_grad_(True)
opt = optim.Adam([img], lr=0.02)
alpha, beta = 1.0, 1e5           # la taglia di beta dipende da come si
                                 # normalizza la gram() qui sopra: quella del
                                 # paper ne chiede un'altra

for passo in range(300):
    opt.zero_grad()
    stile_gen, contenuto_gen = attivazioni(img)
    l_contenuto = nn.functional.mse_loss(contenuto_gen, contenuto_rif)
    l_stile = sum(nn.functional.mse_loss(gram(f), g)
                  for f, g in zip(stile_gen, gram_rif))
    loss = alpha * l_contenuto + beta * l_stile
    loss.backward()
    opt.step()
    if passo % 100 == 0:
        print(passo, round(loss.item(), 1))
```

```text
0 44.4
100 17.4
200 15.8
```

Oltre alla normalizzazione della matrice di Gram, già segnalata nei commenti, il
codice si discosta dall'articolo originale di Gatys per quattro dettagli
pratici.

**Il punto di partenza.** Il codice parte dalla foto, mentre nell'articolo si
partiva da rumore casuale. In questo modo si arriva al risultato in meno passi e
l'esito si sposta leggermente verso la struttura della foto, ma non diventa «più
fedele» in generale: gli autori, infatti, osservano che il punto di partenza
incide poco sull'esito finale. Si rinuncia invece alla varietà, perché dalla
stessa partenza si ottiene sempre la stessa immagine, mentre dal rumore se ne
possono generare quante se ne vuole.

**L'ottimizzatore.** Ad aggiornare i pixel è un ottimizzatore, la parte del
codice che, calcolato l'errore, decide come modificarli. Gli autori usavano
L-BFGS, un metodo che oltre al gradiente stima anche la curvatura della loss. Su
un problema come questo L-BFGS arriva al risultato in meno passi, ma richiede
una chiamata particolare; qui usiamo invece Adam, lo stesso ottimizzatore del
{doc}`ciclo di addestramento </PyTorch/addestramento>`, che funziona benissimo.

**Il pooling.** Negli strati di pooling la VGG tiene solo il valore più grande
di ogni finestra, mentre gli autori preferivano tenerne la media, sostituendo
`MaxPool2d` con `nn.AvgPool2d(2, 2)`. A loro dire così i risultati sono
leggermente più gradevoli, e le immagini famose sono state ottenute in questo
modo. Qui usiamo la `vgg19` di torchvision così com'è, come fa anche il
tutorial ufficiale di PyTorch.

**La riscalatura dei pesi.** Gli autori riscalavano i pesi della VGG in modo che
l'attivazione media di ogni filtro, calcolata su immagini e posizioni, valesse
uno. In una rete che ha solo ReLU e nessuna normalizzazione questa operazione
non cambia l'uscita, ma cambia l'ordine di grandezza dei numeri da cui si
calcolano i due termini della loss {cite}`gatys2016image`. Qui la rete non è
riscalata, e anche per questo il rapporto fra $\alpha$ e $\beta$ non si può
copiare da un'implementazione all'altra.

## L'eredità: da minuti a millisecondi

Il limite del metodo di Gatys sta nella sua struttura: ogni immagine è un
problema di ottimizzazione a sé, che richiede ogni volta centinaia di passi di
gradiente. Johnson, Alahi e Fei-Fei {cite}`johnson2016perceptual` aggirarono il
limite usando la loss di Gatys in un altro modo: non per generare un'immagine,
ma per addestrare una rete che trasforma qualunque foto in quello stile. Una
rete di questo tipo, che produce il risultato con una passata sola e senza
iterazioni successive, si dice *feed-forward*.

[In questo modo l'ottimizzazione costosa si esegue una volta sola, durante
l'addestramento]{.pt-matita}. Dopo, applicare lo stile è circa mille volte più
rapido (tre ordini di grandezza), abbastanza per elaborare un video in tempo
reale. Questa famiglia di tecniche è quella che rende utilizzabili sul telefono
le app di stile, con un compromesso: bisogna addestrare una rete *per ciascuno
stile*.

Questo compromesso è durato poco: già nel 2016 esistevano reti capaci di più
stili. La soluzione rimasta in uso è quella di Huang e Belongie
{cite}`huang2017arbitrary`: per trasferire uno stile qualunque basta allineare,
canale per canale, la media e la deviazione standard delle attivazioni del
contenuto a quelle dello stile. In altri termini, dopo l'allineamento ogni
canale si accende sulla foto, in media, quanto sul quadro, e con la stessa
variabilità. L'operazione, detta AdaIN, si scrive così:

$$
\mathrm{AdaIN}(\mathbf{x}, \mathbf{s}) = \sigma(\mathbf{s})\,
\frac{\mathbf{x} - \mu(\mathbf{x})}{\sigma(\mathbf{x})} + \mu(\mathbf{s}),
$$

dove $\mu$ e $\sigma$ si calcolano per ciascun canale, sulle posizioni. In
questo modo una rete unica trasferisce lo stile di qualunque quadro, in una
passata.

Rispetto alla matrice di Gram, questo allineamento usa una statistica ridotta:
invece di misurare quanto ogni coppia di canali si accende insieme, confronta
soltanto la media e la deviazione standard di ciascun canale, e trascura le
correlazioni fra canali. È anche l'operazione che StyleGAN inserirà nel suo
generatore di volti, livello per livello, come racconta la {doc}`sezione sulle
evoluzioni delle GAN
</GAN/applicazioni-evoluzioni>` (GAN sta per *generative adversarial network*,
le «reti generative avversarie»).

La storia è poi proseguita in altre direzioni, e una di queste è imparare lo
stile di un pittore, per esempio Monet, da molti suoi quadri e non da uno
solo. Per insegnare a un programma a tradurre una foto in un quadro, il modo
più diretto sarebbe mostrargli molte coppie, ciascuna formata dalla stessa
identica scena fotografata e dipinta. Ma nessuno possiede coppie del genere,
perché Monet è morto e non può tornare a dipingere su commissione. CycleGAN
{cite}`zhu2017unpaired` ha risolto il problema imparando senza coppie, da due
raccolte separate e non corrispondenti: da una parte molte foto, dall'altra
molti quadri di Monet.

Oggi il trasferimento di stile è una delle tante capacità dei modelli di
diffusione, i generatori di immagini che partono dal rumore e lo ripuliscono un
passo alla volta {cite}`rombach2022high`. Quando ricevono una fotografia
insieme a un'istruzione scritta, questi modelli la ridipingono nello stile
richiesto
{cite}`brooks2023instructpix2pix`. La {doc}`sezione sulle evoluzioni delle GAN
</GAN/applicazioni-evoluzioni>` racconta CycleGAN e il passaggio dalle GAN ai
modelli di diffusione. L'idea di fondo, misurare contenuto e stile con due
grandezze diverse ricavate dalla stessa rete, nasce comunque con le immagini
della Neckarfront.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Qui non si addestra la rete: il critico d'arte (una rete che ha già imparato
  a vedere) non cambia mai idea, e a essere ritoccata centinaia di volte è la
  tela, cioè l'immagine stessa.
- Il contenuto (*cosa* c'è: la casa, il cipresso) si legge negli strati
  profondi della rete. Lo stile (*come* è dipinto) si riconosce da quali motivi
  elementari si accendono insieme, e con quanta forza: è la carta d'identità
  della mano del pittore, e non dipende da dove quei motivi si trovano
  nell'immagine.
- Il giudizio del critico, che i ritocchi devono migliorare, somma due voti, la
  fedeltà al soggetto e la fedeltà alla pennellata, pesati da due manopole:
  alzando quella dello stile le pennellate prendono il sopravvento, alzando
  quella del contenuto la foto resta quasi intatta. Di solito non esiste una
  tela che soddisfi alla perfezione entrambi i voti, e il risultato è un
  compromesso.
- La fatica si può fare una volta sola: invece di ritoccare la tela per ogni
  foto, si addestra una rete apposta per un solo stile, e da quel momento
  dipingere una foto qualunque richiede un istante, abbastanza per seguire
  anche un video. Nelle prime versioni serviva una rete per ogni stile; dal 2017
  ne basta una per qualunque quadro, perché del quadro prende soltanto, per
  ogni motivo, quanto si accende in media e con quanta variabilità.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Nel neural style transfer non si addestra la rete: i pesi della VGG restano
  congelati, e il gradiente della loss guida l'aggiornamento dei pixel
  dell'immagine.
- Il contenuto (*cosa* c'è) è codificato dalle attivazioni degli strati
  profondi; lo stile (*come* è dipinto) dalle correlazioni tra canali,
  riassunte dalla matrice di Gram $\mathbf{G} = \mathbf{F}\mathbf{F}^{\top}$,
  la stessa statistica usata nella sintesi di texture. I due si separano solo in
  parte, e per questo la loss è un compromesso.
- La loss è composita:
  $\mathcal{L} = \alpha\,\mathcal{L}_{\text{contenuto}} + \beta\,\mathcal{L}_{\text{stile}}$,
  con $\alpha$ e $\beta$ a bilanciare contenuto e stile.
- La versione veloce del metodo (*fast style transfer*) sposta il costo
  nell'addestramento di una rete feed-forward, che poi applica lo stile in una
  sola passata, in tempo reale. Con AdaIN basta una sola rete per qualunque
  stile, perché si allineano la media e la deviazione standard di ogni canale.
```

`````

In tutto il capitolo c'era sempre, da qualche parte, un bersaglio già scritto,
la risposta giusta con cui confrontare quella della rete: l'etichetta della
foto, il riquadro intorno all'oggetto, la maschera dei pixel, le fotografie
vere che una scena ricostruita doveva riprodurre. Nel trasferimento di stile il
bersaglio era perfino un quadro appeso in un museo. Quando il bersaglio
mancava, la rete se lo costruiva da sé, confrontando due viste della stessa
foto oppure nascondendone una parte e cercando di indovinarla. Nel capitolo su
{doc}`ricerca e pianificazione </Ricerca/overview>` il bersaglio sparisce del
tutto.
