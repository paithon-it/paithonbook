---
titolo_ricerca: "Data augmentation: più dati senza raccoglierli"
descrizione: "Che cos'è la data augmentation per le immagini: trasformazioni che
  cambiano i pixel e non l'etichetta, un esempio con torchvision e quando non
  aiuta."
---
# Data augmentation: moltiplicare i dati senza raccoglierli

Per insegnare a un bambino che cos'è una tazza non servono diecimila tazze: ne
basta una. Il bambino la gira fra le mani, la guarda dall'alto e di lato, la
vede al sole e in penombra, oppure mezza nascosta dietro la caffettiera. Ogni
sguardo gli mostra un'immagine diversa dello stesso oggetto, e da quelle poche
occhiate ricava un concetto di "tazza" molto solido.

Una rete neurale non ha mani, ma possiamo girare noi l'oggetto al posto suo:
prendiamo ogni fotografia del training set e gliela mostriamo specchiata,
ritagliata, un po’ ruotata, più chiara o più scura. Questa tecnica si chiama
**data augmentation** (letteralmente "aumento dei dati"), ed è il modo più
economico che esista per moltiplicare gli esempi senza raccoglierne di nuovi.

L'idea non è recente: già negli anni Novanta le immagini di cifre scritte a mano
si moltiplicavano spostandole, allungandole e inclinandole. La rete LeNet-5,
addestrata in questo modo, sbagliava lo 0,8% delle cifre di prova, contro lo
0,95% della stessa rete addestrata senza deformazioni {cite}`lecun1998gradient`.
Nel 2012 AlexNet, una delle {doc}`architetture
storiche del deep learning </DeepLearning/architetture-storiche>`, faceva largo
uso dell'augmentation, con ritagli casuali, riflessioni e perturbazioni di
colore. Le prime due trasformazioni, da sole, bastano a ricavare da ogni
immagine oltre duemila varianti possibili {cite}`krizhevsky2012imagenet`.

Quel numero nasce da una semplice moltiplicazione, che si può rifare a mano. Da
un'immagine di 256 pixel di lato se ne ritaglia una di 224. Il bordo sinistro
del ritaglio può coincidere con quello dell'immagine oppure spostarsi di
una, due, fino a $256 - 224 = 32$ colonne: le posizioni possibili sono 33, e
altrettante sono quelle del bordo alto. In tutto si ottengono
$33 \times 33 = 1089$ ritagli diversi, e lo specchio, che si può applicare o no
a ciascuno, li raddoppia a $2178$. Gli autori scrivono $2048$, cioè trentadue
per trentadue raddoppiato dallo specchio: contano trentadue posizioni per lato
invece di trentatré. Per il ragionamento la differenza non conta.

## Cambiare i pixel, non l'etichetta

Il metodo si regge su un vincolo: una trasformazione è ammessa solo se cambia
l'immagine senza cambiarne l'etichetta. In altri termini, le trasformazioni
corrette rispecchiano le *invarianze* del compito, cioè i modi in cui il mondo
può variare senza che vari la risposta giusta. Le invarianze cambiano da un
compito all'altro, e per questo nessuna trasformazione è innocua per qualunque
compito.

`````{tab} Elementare
Prendi la foto di un gatto e specchiala: quello che ottieni è ancora, senza
alcun dubbio, un gatto. In natura non c'è differenza fra i gatti "che guardano a
destra" e i gatti "che guardano a sinistra", e per questo lo specchio raddoppia
le foto di gatti senza bisogno di scattarne di nuove.

Prova invece a specchiare un cartello stradale: l'obbligo di svolta a destra
diventa un obbligo di svolta a *sinistra*, con la stessa grafica e il
significato opposto. Allo stesso modo, se capovolgi la cifra 6 ottieni un 9, e
una scritta ruotata di novanta gradi non si riesce più a leggere. La stessa
trasformazione che con i gatti aiuta la rete, con i cartelli o con le cifre le
insegna una cosa sbagliata: [la trasformazione giusta dipende dal *compito*, non
dall'immagine]{.pt-matita}.

Si può sbagliare anche in un secondo modo, in cui la risposta giusta non cambia
affatto. Una foto di strada scattata storta di cinque gradi è ancora una foto di
strada, e foto storte come questa capitano tutti i giorni. Girala ora di
novanta gradi: resta una strada e l'etichetta è ancora giusta, ma i pedoni
finiscono sdraiati sul marciapiede, e una telecamera montata su un palo non
riprenderà mai una scena simile. Allenare la rete su foto come questa vuol dire
farle studiare scene che nel mondo reale non capitano.

Prima di usare una trasformazione, quindi, ti devi fare due domande, una
sull'etichetta e una sul mondo: la risposta giusta cambia? La foto che ne esce
potrebbe capitare nel mondo reale?
`````

`````{tab} Superiore
Sia $(\mathbf{x}, y)$ una coppia formata da un'immagine e dalla sua etichetta.
Diciamo che una trasformazione $T$ è ammessa per il compito se la coppia
$(T(\mathbf{x}), y)$ è ancora un esempio plausibile della stessa distribuzione,
cioè se l'etichetta resta valida e l'immagine trasformata somiglia a qualcosa
che il modello potrà incontrare in produzione.

L'insieme delle trasformazioni ammesse rappresenta una conoscenza a priori sul
dominio, che trasmettiamo al modello. Ad esempio, il flip orizzontale
appartiene alle invarianze del compito "gatto contro cane", ma non a quelle del
riconoscimento di cifre né a quelle dei cartelli stradali. Un 3 specchiato non
corrisponde a nessuna cifra, e per le cifre nemmeno le rotazioni ampie sono
innocue, poiché il 6 capovolto è un 9; nei cartelli stradali, invece, il flip
inverte il significato.

Oltre al tipo di trasformazione conta la sua intensità: su una foto di strada
una rotazione di 5 gradi è realistica, mentre una di 90 gradi produce pedoni
sdraiati, che in produzione non esistono. [La scelta delle trasformazioni è una
decisione di progetto, e non un dettaglio tecnico]{.pt-matita}.

Quando l'uscita ha una struttura geometrica (riquadri, maschere, punti chiave),
la condizione cambia forma. Una trasformazione geometrica $T$ dell'immagine
richiede allora la trasformazione corrispondente $T'$ dell'etichetta, e
l'addestramento usa la coppia $(T(\mathbf{x}), T'(y))$. Se si specchia
orizzontalmente un'immagine larga $W$, il riquadro $(x_1, y_1, x_2, y_2)$
diventa $(W - x_2,\ y_1,\ W - x_1,\ y_2)$, e la maschera si specchia insieme
all'immagine. Questa richiesta prende il nome di **equivarianza**
(*equivariance*), e l'invarianza della classificazione ne è il caso particolare
in cui $T'$ è l'identità.

Le trasformazioni fotometriche (luce, contrasto, colore) lasciano invariata la
geometria, e quindi l'etichetta resta com'è; anche per loro, come sempre, è il
compito a stabilire se siano ammesse.

In torchvision è il modulo `transforms.v2` ad applicare la stessa $T$
all'immagine e ai riquadri o alle maschere passati insieme a essa, purché
riquadri e maschere siano oggetti di tipo `tv_tensors.BoundingBoxes` o
`tv_tensors.Mask`. Se riceve invece un tensore di tipo generico, il modulo lo
lascia com'è senza alcun avviso. Il modulo `transforms`, infine, trasforma
soltanto l'immagine.
`````

```{figure} ../figures/data-augmentation.svg
:name: fig-data-augmentation
:alt: La sagoma stilizzata di una foglia e cinque varianti, ottenute specchiandola, ruotandola, ritagliandola più da vicino, abbassandone la luminosità e spargendoci sopra dei grani di colore; da tutte e cinque parte una linea che converge su un'unica etichetta, «foglia sana».
:width: 95%

Da una sola immagine, cinque esempi "nuovi": i pixel cambiano, l'etichetta no.
```

Come mostra la {numref}`fig-data-augmentation`, da una sola fotografia se ne
ricavano molte: per la rete sono tutte immagini diverse, mentre per chi le
guarda mostrano tutte la stessa foglia sana.

## Ogni epoca un'immagine nuova, ma mai in valutazione

Nella pratica le trasformazioni non si applicano una volta per tutte: si
estraggono a caso, al momento, ogni volta che un'immagine viene caricata. In
questo modo la raccolta di foto sul disco non cresce di un solo byte, e la rete
non vede mai due volte la stessa identica immagine. Una passata completa su
tutte le foto si chiama epoca, e a ogni epoca le stesse foto tornano deformate
in modo diverso.

Per addestrare la rete e per valutarla, le foto sono divise in tre insiemi:
quelle su cui la rete si allena (il training set); quelle su cui controlliamo,
durante l'addestramento, come sta andando la rete, per correggere le nostre
scelte (il validation set); quelle che restano da parte fino alla fine, per il
giudizio conclusivo (il test set). Su questa divisione vale una regola che non
ammette eccezioni improvvisate: [l'augmentation si applica solo al primo
insieme]{.pt-matita}. Sugli altri due si eseguono soltanto operazioni che danno
sempre lo stesso risultato, cioè ridimensionare l'immagine, ritagliarne il
centro e normalizzarla.

Normalizzare, in questo contesto, vuol dire sottrarre a ogni canale di colore
una media e dividerlo per una deviazione standard. Media e deviazione standard
sono fissate una volta per tutte (di solito sono quelle di ImageNet), in modo
che i valori arrivino alla rete sulla stessa scala dei dati su cui è stata
addestrata.

Poiché l'operazione è la stessa per tutte le foto, la normalizzazione non
pareggia la luce: una foto scattata in controluce resta più scura di una
scattata al sole. In valore assoluto, anzi, la differenza fra le due aumenta.
Con i valori dei pixel espressi fra 0 e 1, infatti, si divide per un numero
minore di uno (circa 0,23), e questo equivale a moltiplicare per circa quattro e
mezzo. La stessa moltiplicazione, però, si applica a ogni altra differenza
dell'immagine, e in proporzione il divario di luce resta quello di prima.

`````{tab} Elementare
Fra le foto dell'addestramento e quelle della valutazione c'è la stessa
differenza che passa fra i compiti a casa e il compito in classe. A casa
l'insegnante ti dà ogni giorno lo stesso tipo di esercizio con i numeri
cambiati, e così impari il *metodo* e non un risultato a memoria. Il compito in
classe, invece, deve essere uguale per tutti e ripetibile: se ogni studente
ricevesse una versione deformata a caso, il voto non misurerebbe più niente.

Per il modello, il compito in classe è il test set: deve dirci come andrà sulle
foto vere, così come sono, e deve dare lo stesso risultato ogni volta che lo
ripetiamo. Il validation set sta a metà strada, ed è la simulazione che si fa
la settimana prima del compito. Serve a noi per decidere che cosa cambiare, e
per questo anche la simulazione deve restare sempre uguale: altrimenti, quando
il voto migliora, non si capisce se il merito sia del modello o del caso.

Al compito in classe si può fare un'eccezione, purché sia decisa prima.
L'insegnante prepara tre versioni della stessa prova, le annuncia, le fa
svolgere a tutta la classe e mette in pagella la media dei tre voti. La prova
resta ripetibile, perché le tre versioni sono sempre quelle, e resta equa,
perché nessuno studente ne riceve una diversa dagli altri. La media di tre
prove, inoltre, misura la preparazione un po’ meglio di una prova sola: la
differenza è di qualche decimo di voto. Richiede però il triplo del tempo, e un
voto ottenuto così si può confrontare solo con altri voti ottenuti nello stesso
modo.

Per una foto, le versioni possono essere ad esempio l'immagine intera, la
stessa immagine specchiata e alcuni ritagli fissi, presi agli angoli e al
centro: sempre gli stessi, per ogni foto e per ogni modello.
`````

`````{tab} Superiore
A ogni epoca, per ogni esempio, si campiona una trasformazione $T$ da una
distribuzione fissata (un flip con probabilità $0{,}5$, un ritaglio con scala
casuale, una perturbazione di colore) e si addestra il modello sulla coppia
$(T(\mathbf{x}), y)$. Il numero di varianti potenziali è quindi di fatto
illimitato, senza alcun costo in memoria. In valutazione la pipeline deve
essere deterministica, per due ragioni. La metrica deve riflettere la
distribuzione di *deployment*, cioè quella dei dati che il modello riceverà in
uso, dove le foto arrivano intere e non ritagliate a caso; e deve essere
riproducibile da un'esecuzione all'altra.

Esiste un'eccezione deliberata, la **test-time augmentation**, che calcola la
media delle predizioni su $m$ copie della stessa immagine, trasformate in modo
fissato, al costo di $m$ passaggi in avanti. AlexNet la usava già, con dieci
ritagli (i quattro angoli e il centro, più le loro versioni specchiate):
nell'articolo, la media sulle dieci predizioni abbassa l'errore top-5 su
ImageNet 2010 dal $18{,}3\%$ al $17{,}0\%$ {cite}`krizhevsky2012imagenet`. Si
tratta di una scelta di inferenza dichiarata, e non di un'augmentation lasciata
attiva per distrazione. Abbassa però l'errore, quindi un modello valutato con
la test-time augmentation va confrontato solo con modelli valutati allo stesso
modo.
`````

## In pratica, con torchvision

Nella sezione sul transfer learning era la rete stessa a fornire la catena di
operazioni da applicare a ogni immagine prima di passargliela
(`pesi.transforms()`). Per aggiungere l'augmentation la catena si scrive ora a
mano con `torchvision.transforms`, e le catene diventano due, una per
l'addestramento e una per la valutazione, da tenere rigorosamente separate.

```{code-block} python
:class: pt-non-eseguibile

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

media = (0.485, 0.456, 0.406)   # statistiche di ImageNet: le stesse
dev   = (0.229, 0.224, 0.225)   # usate dalla rete pre-addestrata

# Pipeline di TRAINING: trasformazioni casuali, diverse a ogni epoca
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),  # ritaglio casuale
    transforms.RandomHorizontalFlip(p=0.5),               # specchio nel 50% dei casi
    transforms.ColorJitter(brightness=0.2, contrast=0.2,  # luce, contrasto,
                           saturation=0.2),               # saturazione
    transforms.ToTensor(),
    transforms.Normalize(media, dev),
])

# Pipeline di TEST: deterministica. Niente casualità, mai.
test_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(media, dev),
])

train_ds = datasets.ImageFolder("dati/train", transform=train_tf)
test_ds  = datasets.ImageFolder("dati/test",  transform=test_tf)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
test_dl  = DataLoader(test_ds,  batch_size=32)
```

Tutto il resto (la rete e il ciclo che la addestra) è identico a quello della
{doc}`sezione su classificazione e transfer learning
</VisioneArtificiale/classificazione-transfer>`, perché l'augmentation si svolge
interamente dentro il `Dataset`, cioè nel punto in cui le immagini vengono
lette. Le trasformazioni, come sempre, si scelgono in base al compito: per un
classificatore di cifre o di cartelli stradali, ad esempio, il
`RandomHorizontalFlip` va tolto.

## Regolarizzazione sui dati: un altro modo di mettere il freno

Che una rete impari a memoria è un problema noto da tempo, e i
metodi già incontrati per impedirlo sono due: la regolarizzazione $\ell_2$, che
penalizza i modelli che si affidano troppo a pochi pesi molto grandi
({doc}`overfitting e validazione </MachineLearning/overfitting-validazione>`), e
il dropout, che a ogni passo disattiva a caso una parte della rete
({doc}`ottimizzazione e regolarizzazione
</DeepLearning/ottimizzazione-regolarizzazione>`) {cite}`srivastava2014dropout`.
[I metodi di questo genere si chiamano regolarizzazioni; l'augmentation è uno di
essi, ma agisce sui dati invece che sulla rete]{.pt-matita}.

`````{tab} Elementare
Torniamo ai compiti a casa, e chiediamoci perché l'insegnante cambi i numeri
ogni volta. Un esercizio ripetuto identico cento volte si impara a memoria; se
i numeri cambiano, memorizzare non serve più a niente, e l'unico modo di
rispondere bene è capire la regola. L'augmentation fa la stessa cosa con la
rete: le impedisce di "fotografare" il training set, perché il training set non
è mai due volte uguale. Quello che resta costante attraverso specchi, ritagli e
cambi di luce è l'idea di gatto, e non i pixel di *quel* gatto.

L'effetto di freno si vede nelle risposte della rete: se riceve la stessa foto
un po’ storta, un po’ più chiara o un po’ più stretta, le conviene dare sempre
la stessa risposta, cioè diventare poco sensibile a quei piccoli cambiamenti.
`````

`````{tab} Superiore
L'addestramento standard minimizza il rischio empirico
$\hat{R}(\theta) = \frac{1}{n}\sum_{i=1}^{n}
\ell\big(f_\theta(\mathbf{x}_i), y_i\big)$,
dove $\ell$ è il costo di una singola predizione, e la distribuzione empirica
corrispondente concentra tutta la massa sugli $n$ punti osservati.
L'augmentation sostituisce ciascun punto con una nuvola di sue varianti:

$$
\hat{R}_{\text{aug}}(\theta) \;=\; \frac{1}{n}\sum_{i=1}^{n}
\mathbb{E}_{T\sim\mathcal{T}}\Big[\ell\big(f_\theta(T(\mathbf{x}_i)),\, y_i\big)\Big],
$$

dove $\mathcal{T}$ è la distribuzione sulle trasformazioni ammesse.
L'augmentation allarga così il supporto della distribuzione empirica: invece di
richiedere la risposta giusta in $n$ punti isolati, la richiede su interi
intorni, e questo spinge $f_\theta$ verso funzioni *invarianti* rispetto alle
trasformazioni scelte.

Per trasformazioni piccole, l'equivalenza con un regolarizzatore si può
scrivere in modo esplicito. Sia $T$ lo spostamento dell'ingresso di
$\xi\,\mathbf{t}_i$ lungo la direzione $\mathbf{t}_i$ che la trasformazione ha
nel punto $\mathbf{x}_i$, con $\xi$ a media nulla e varianza $\sigma_\xi^2$, e
sia $\ell = \frac{1}{2}(\hat{y} - y)^2$, con uscita scalare
$\hat{y} = f_\theta(\mathbf{x}_i)$. Sviluppiamo
$f_\theta(\mathbf{x}_i + \xi\mathbf{t}_i)$ al secondo ordine in $\xi$,
eleviamo al quadrato e calcoliamo la media rispetto a $\xi$: i termini di primo
grado si annullano, perché lo spostamento ha media nulla, e restano quelli di
secondo grado,

$$
\mathbb{E}_\xi[\ell] \approx \ell + \frac{\sigma_\xi^2}{2}
\Big[\big(\nabla_{\mathbf{x}} f_\theta(\mathbf{x}_i)^\top \mathbf{t}_i\big)^2
+ \big(f_\theta(\mathbf{x}_i) - y_i\big)\,
\mathbf{t}_i^\top \mathbf{H}_i\, \mathbf{t}_i\Big],
$$

dove $\mathbf{H}_i$ è l'hessiana di $f_\theta$ rispetto all'ingresso, calcolata
in $\mathbf{x}_i$. Il secondo termine è proporzionale al residuo: si annulla nei
punti in cui il modello interpola i dati, e si annulla in media quando
$f_\theta$ è la media condizionata di $y$; negli altri casi, però, non è
trascurabile, e può anche prevalere sul primo.

Il primo termine, mediato sugli $n$ esempi, è la penalità
$\frac{\sigma_\xi^2}{2}\frac{1}{n}\sum_i(\nabla_{\mathbf{x}}
f_\theta(\mathbf{x}_i)^\top \mathbf{t}_i)^2$ sulla derivata dell'uscita lungo
la trasformazione, cioè la *tangent propagation* {cite}`simard1992tangent`. Se
al posto di $\xi\mathbf{t}_i$ si usa un rumore gaussiano isotropo di varianza
$\sigma^2$, la penalità diventa
$\frac{\sigma^2}{2}\lVert\nabla_{\mathbf{x}} f_\theta\rVert^2$, che è la
regolarizzazione di Tikhonov sul gradiente rispetto all'ingresso
{cite}`bishop1995training`. Con la cross-entropy, infine, il quadrato della
derivata è sostituito da $\mathbf{g}_i^\top\big(\mathrm{diag}(\mathbf{p}) -
\mathbf{p}\mathbf{p}^\top\big)\mathbf{g}_i$, dove $\mathbf{g}_i$ è la derivata
dei logit lungo $\mathbf{t}_i$ e la matrice è l'hessiana della perdita rispetto
ai logit. In questo caso il termine con le hessiane dei logit è pesato dalla
differenza $\mathbf{p} - \mathbf{y}$ fra le probabilità predette e l'etichetta
in codifica one-hot, che svolge il ruolo del residuo.

Sostituire ogni punto con una nuvola di varianti nei suoi dintorni è l'idea
della *vicinal risk minimization* (apprendere dai dintorni dei punti),
formulata da Chapelle, Weston, Bottou e Vapnik {cite}`chapelle2000vicinal` e
portata alle estreme conseguenze da mixup {cite}`zhang2018mixup`.
`````

## Mescolare, cancellare, imparare la policy

Le trasformazioni geometriche e quelle di colore non sono le sole possibili.
Le varianti più recenti mescolano due immagini, ne cancellano un rettangolo
oppure affidano la scelta delle trasformazioni a una ricerca automatica. In
questo modo producono immagini che nessuna macchina fotografica scatterebbe, ed
esercitano una regolarizzazione più forte.

`````{tab} Elementare
**Mixup** sovrappone due immagini come due diapositive proiettate sullo stesso
schermo, una al 70% e l'altra al 30% della luminosità: il risultato è
un'immagine che per sette decimi è un gatto e per tre decimi è un cane. Anche
la risposta richiesta alla rete si mescola nelle stesse proporzioni: "70% gatto,
30% cane".

Sembra un'idea assurda, eppure ha due effetti utili. Il primo riguarda lo spazio
fra un gatto e un cane, dove l'addestramento normale non dice niente: lì la rete
è costretta a passare dall'una all'altra risposta per gradi, invece di saltare
di colpo. Il secondo, misurato in seguito, è che la rete resta meno sicura di
sé nei casi che non ha capito. Una rete addestrata solo su risposte secche
(«questo è un gatto, punto») impara infatti a essere sempre sicurissima, perché
l'addestramento premia soltanto chi si sbilancia.

Le proporzioni non sono fisse: si estraggono a caso ogni volta, e una manopola
regola quanto mescolare. Di solito la si tiene bassa. Già il 70 contro 30 è una
mescolanza abbondante, e il più delle volte l'estrazione dà qualcosa di molto
più sbilanciato: una diapositiva quasi piena e l'altra appena visibile, come
un'ombra. Il mezzo e mezzo, che sarebbe la mescolanza massima, capita di rado.

**Cutout** è ancora più semplice: copre un rettangolo scelto a caso nella foto,
come se ci si attaccasse sopra un post-it. Se la rete riconosceva i gatti solo
dalle orecchie, quando il post-it copre le orecchie è costretta a imparare
anche le zampe e la coda.

Infine, invece di scegliere le trasformazioni a mano, si può affidare a un
algoritmo la ricerca della combinazione migliore per il tuo archivio di foto.
L'algoritmo prova molte combinazioni e per ciascuna addestra un modello; poi
guarda con quale combinazione il modello prende il voto più alto nella
simulazione del compito in classe, e tiene quella. È l'idea delle **policy
apprese**, dove una *policy* è semplicemente l'elenco delle trasformazioni
scelte, ciascuna con l'intensità con cui applicarla.

La prima versione di questa idea richiedeva moltissimo calcolo, con migliaia di
addestramenti per una sola ricerca. In seguito si è visto che bastano due
manopole, cioè quante trasformazioni estrarre a caso e con quale intensità
applicarle, e che provarne tutte le combinazioni è alla portata di chiunque.
`````

`````{tab} Superiore
**Mixup** {cite}`zhang2018mixup` costruisce esempi virtuali come combinazioni
convesse di coppie di esempi del training set:

$$
\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1-\lambda)\, \mathbf{x}_j,
\qquad
\tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1-\lambda)\, \mathbf{y}_j,
$$

dove $\mathbf{x}_i, \mathbf{x}_j$ sono due immagini, $\mathbf{y}_i,
\mathbf{y}_j$ le rispettive etichette in codifica one-hot, e $\lambda \in [0,1]$
è estratto da una distribuzione $\mathrm{Beta}(\alpha, \alpha)$.
L'iperparametro $\alpha$ regola l'intensità della mescolanza. Con $\alpha$
piccolo (su ImageNet l'articolo usa valori fra $0{,}1$ e $0{,}4$), $\lambda$ si
concentra vicino a $0$ o a $1$, e le miscele restano leggere. Con
$\alpha = 1$, il valore che l'articolo usa sui dataset più piccoli, $\lambda$ è
uniforme, e la miscela a metà capita spesso quanto qualunque altra.

Il modello viene così addestrato a produrre predizioni che interpolano
linearmente tra le classi. Questo regolarizza il suo comportamento *tra* gli
esempi, cioè nelle regioni su cui il rischio empirico non impone nulla.

La cross-entropy è lineare nel bersaglio, cioè $\ell(\hat{\mathbf{y}}, \lambda
\mathbf{y}_i + (1-\lambda)\mathbf{y}_j) = \lambda\, \ell(\hat{\mathbf{y}},
\mathbf{y}_i) + (1-\lambda)\, \ell(\hat{\mathbf{y}}, \mathbf{y}_j)$; per questo
nel codice non occorre costruire l'etichetta mescolata, e si mescolano
direttamente le due perdite.

Un effetto misurato dopo il lavoro originale è il miglioramento della
calibrazione, cioè probabilità meno sbilanciate verso la certezza
{cite}`thulasidasan2019mixup`.

**Cutout** {cite}`devries2017improved` azzera un riquadro casuale
dell'immagine, e così impedisce alla rete di dipendere da una singola regione
discriminante: in sostanza è un dropout applicato allo spazio dei pixel. Il
*random erasing*, un'idea quasi identica, riempie il riquadro di valori casuali
anziché di zeri. In torchvision si ottengono entrambi con
`transforms.RandomErasing`, da applicare dopo `ToTensor`. Il valore di
riempimento predefinito è zero, e il comportamento è quindi vicino a Cutout,
anche se area e proporzioni del riquadro si estraggono a caso; per il random
erasing serve `value="random"`.

**CutMix** {cite}`yun2019cutmix` mescola due immagini incollandone una parte
nell'altra, invece di sovrapporle in trasparenza. Data una maschera binaria
$\mathbf{M}$ che vale $0$ su un rettangolo casuale, si pone
$\tilde{\mathbf{x}}
= \mathbf{M} \odot \mathbf{x}_i + (\mathbf{1} - \mathbf{M}) \odot
\mathbf{x}_j$, e il $\lambda$ dell'etichetta è la frazione di area rimasta a
$\mathbf{x}_i$. L'immagine resta naturale in ogni sua parte e, a differenza di
Cutout, nessun pixel del rettangolo va sprecato: in quella regione la rete vede
un'altra classe e deve riconoscerla.

Infine **AutoAugment** {cite}`cubuk2019autoaugment` tratta la scelta delle
trasformazioni come un problema di ricerca: un controllore addestrato per
rinforzo compone la *policy* di augmentation che massimizza l'accuratezza sul
validation set. Il suo successore, RandAugment, ottiene risultati simili
riducendo la ricerca a due soli iperparametri, il numero e l'intensità delle
trasformazioni.
`````

## Quando aiuta, e quando no

L'augmentation è più utile dove i dati scarseggiano. Quando il modello impara a
memoria invece di generalizzare è il primo rimedio da provare, insieme al
transfer learning e non in alternativa a esso. Le varianti che produce, però,
portano *meno* informazione di altrettante foto nuove, perché mostrano sempre la
stessa scena.

Soprattutto, [l'augmentation non colma la distanza fra i dati su cui il modello
si è allenato e quelli che incontrerà in produzione]{.pt-matita}. Se il modello
è addestrato su foto diurne e in produzione arrivano riprese notturne, o se un
nuovo ospedale usa uno scanner diverso da quello del training set, i dati di
produzione non vengono più dalla stessa distribuzione. Questo fenomeno si
chiama **shift di dominio** (*domain shift*), ed è un caso del dataset shift
descritto nella sezione {doc}`quando i dati cambiano
</MachineLearning/dati-che-cambiano>`.

Le trasformazioni riducono lo shift solo nella misura in cui sanno imitarlo.
Ad esempio, una perturbazione di luce e di contrasto copre una parte della
differenza fra il giorno e la sera, e catene di trasformazioni costruite
appositamente rendono un modello più robusto a disturbi che non ha mai visto
{cite}`hendrycks2020augmix`. Nessuno specchio e nessun ritaglio, però, imita la
fisica di uno scanner nuovo o i pazienti di un'altra popolazione: in questi
casi servono dati rappresentativi del dominio reale.

Un'augmentation scelta male può addirittura peggiorare le cose, perché imporre
l'invarianza sbagliata significa insegnare alla rete qualcosa di falso sul
mondo. Una radiografia del torace specchiata, ad esempio, mostra il cuore a
destra, un'anatomia rarissima. Per un modello che deve dire dove si trova il
cuore, o da che parte passa un catetere, lo specchio va quindi escluso, mentre
per un modello che cerca una polmonite può essere una trasformazione legittima.
Le trasformazioni codificano le nostre ipotesi sul problema, e chi progetta il
modello ne risponde.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L'augmentation produce varianti di ogni foto (specchiata, ritagliata,
  ruotata, più chiara) e le tratta come esempi nuovi. Prima di usare una
  trasformazione ci si fanno due domande. La prima è se la risposta giusta resta
  la stessa: lo specchio va bene per i gatti e rovina i cartelli stradali, e
  anche capovolgere una cifra è un errore, perché un 6 capovolto diventa un 9.
  La seconda è se la foto che ne esce potrebbe capitare nel mondo reale.
- Si applica solo alle foto su cui la rete si allena, e cambia a ogni epoca.
  Sulle foto d'esame si fanno solo operazioni che danno sempre lo stesso
  risultato, altrimenti il voto non misura più niente.
- Serve a impedire alla rete di imparare a memoria: se l'esercizio non è mai
  identico due volte, memorizzarlo non conviene più, e l'unica strada che resta
  è capire la regola.
- Alcune varianti producono foto che nessuna macchina fotografica scatterebbe:
  mescolano due foto, e nelle stesse proporzioni mescolano anche la risposta;
  coprono un rettangolo a caso, come con un post-it; oppure lasciano a un
  algoritmo la ricerca della combinazione migliore.
- Le varianti non valgono quanto foto nuove, e non bastano se le foto vere sono
  di un altro tipo: coprono soltanto la parte della differenza che le
  deformazioni sanno imitare. Se la rete si è allenata su foto diurne e in
  produzione arrivano riprese notturne, servono anche foto nuove.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'augmentation genera varianti di ogni immagine con trasformazioni che
  preservano l'etichetta (o la trasformano insieme all'immagine, se l'etichetta
  è un riquadro o una maschera) e che restano plausibili nel dominio. Quali
  trasformazioni siano ammesse dipende dal compito (lo specchio va bene per i
  gatti, non per cartelli o cifre), e conta anche l'intensità: su una foto di
  strada 5 gradi di rotazione sono ammessi, 90 no.
- Si applica solo al training set, al volo e a ogni epoca; su validation set e
  test set si eseguono solo operazioni deterministiche (resize, crop centrale,
  normalize).
- È una forma di regolarizzazione: allarga il supporto della distribuzione
  empirica e contrasta l'overfitting, come il dropout e la penalità $\ell_2$.
  Per trasformazioni piccole equivale, a meno di un termine proporzionale al
  residuo, a una penalità sulla derivata dell'uscita lungo la trasformazione
  (*tangent propagation*).
- Fra le varianti moderne ci sono mixup (interpolazione di immagini ed
  etichette), Cutout e random erasing (occlusioni casuali) e le policy apprese
  (AutoAugment, RandAugment).
- Riduce lo shift di dominio solo nella misura in cui le trasformazioni sanno
  descriverlo (luce, rumore, sfocatura); per il resto servono dati del dominio
  nuovo.
```

`````
